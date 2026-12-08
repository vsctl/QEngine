// Looped Qwen4-35B-A3B adapter — device side: the six kernels and the upload, a faithful port of
// Strata engine/src/q4lite/q4_loop.cu (@ origin/main 209be8e61, MIT) so outputs stay comparable
// with Strata's q4lite engine. Weights: the Apache-2.0 add-on cited in loop_adapter.hpp (not
// redistributed). The host-side parse moved to loop_adapter.cpp; load() here takes the parsed file.
#include "loop_adapter.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace flash {
namespace {

constexpr int kTG = 256;

#define LP_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

// ---- kernels (verbatim from Strata's q4_loop.cu)

__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < (blockDim.x >> 5) ? sm[lane] : 0.0f;
    // [port-bug fix] restored verbatim from Strata's q4_loop.cu @ 209be8e61: the cross-warp phase must reduce with
    // __shfl_DOWN (lane i accumulates lane i+o), then broadcast lane 0's sum. The port had __shfl_sync(t, o) — an
    // absolute-lane read every thread adds — which double-counts warps (lane 0 ended with w0+w1+2w2+4w4 instead of
    // the full sum) and returned per-thread garbage, distorting every k_dual_norm rms and k_proj_a reduction.
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    t = __shfl_sync(0xffffffffu, t, 0);
    __syncthreads();
    return t;
}

// dn[t, k] = (m[t, k] - x[t, k]) * rsqrt(mean_k (m - x)^2 + eps) * w1[k]     grid (N)
// [loop-probe] probe [N] (nullable): when set, thread 0 of each row's block writes ‖m − x‖ (the δ-norm, sqrt of the
// summed square below) — the M1-viability measurement. It reads the same s the rms uses; no extra pass over the data.
__global__ void k_dual_norm(const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ w1, float* __restrict__ dn, int hd, float eps, float* __restrict__ probe) {
    __shared__ float sm[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * hd;
    float s = 0.0f;
    for (int k = threadIdx.x; k < hd; k += blockDim.x) { const float d = m[base + k] - x[base + k]; s += d * d; }
    s = block_sum(s, sm);
    if (probe != nullptr && threadIdx.x == 0) probe[blockIdx.x] = sqrtf(s);
    const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
    for (int k = threadIdx.x; k < hd; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

// tmp[t, r] = sum_k x[t, k] * A[r, k]     grid (rank, N)
__global__ void k_proj_a(const float* __restrict__ x, const float* __restrict__ a, float* __restrict__ tmp, int in_dim, int rank) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* xr = x + static_cast<size_t>(t) * in_dim;
    const float* ar = a + static_cast<size_t>(r) * in_dim;
    float s = 0.0f;
    for (int k = threadIdx.x; k < in_dim; k += blockDim.x) s += xr[k] * ar[k];
    s = block_sum(s, sm);
    if (threadIdx.x == 0) tmp[static_cast<size_t>(t) * rank + r] = s;
}

__global__ void k_silu(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = v[i]; v[i] = a / (1.0f + expf(-a)); }
}

// tmp[t, :] *= cd where flag[t] > 0.5     (the coda LoRA after </think>; the LoRA is linear in tmp)
__global__ void k_scale_flag(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag, float cd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * rank && flag[i / rank] > 0.5f) tmp[i] *= cd;
}

// y[t, o] += sum_r tmp[t, r] * B[o, r]     grid (ceil(out / 256), N)
__global__ void k_proj_b_add(const float* __restrict__ tmp, const float* __restrict__ b, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// [loop round 3b] k_proj_b_add on the load-time transposed B (bt[r * out + o] = b[o * rank + r]) with the
// rank loop unrolled 8. BITWISE identical to k_proj_b_add: same values, same ascending-r accumulation, same
// fma shape — only the operand address changes, so the warp's 32 lanes read 32 consecutive floats (one
// coalesced 128 B transaction) instead of 32 rows at stride rank * 4 (32 separate sectors per load), and
// the unroll batches eight independent loads ahead of the dependent fma chain. Same 1 MB of weights.
__global__ void k_proj_b_add_btu(const float* __restrict__ tmp, const float* __restrict__ bt, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    float acc = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) acc += tr[r] * bt[static_cast<size_t>(r) * out_dim + o];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// h[t, j] += g[j] * sum_r tmp[t, r] * B[j, r]     grid (ceil(hd / 256), N)
__global__ void k_mix_add(const float* __restrict__ tmp, const float* __restrict__ b, const float* __restrict__ g, float* __restrict__ h, int hd, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hd) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(j) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    h[static_cast<size_t>(t) * hd + j] += g[j] * acc;
}

}  // namespace

// ---- [loop-probe] Phase 0b instrumentation (QE_LOOP_PROBE; eager only). Probe-only: correctness over speed.

// Per-row router margin z8 − z9 (the 8th-vs-9th expert logit gap; M2's routing-stability lemma hinge). One block per
// row, NE threads; 9 rounds of block-wide argmax (ties: lower index, as k_topk_rows) extract the top-9 logits from
// rlog's expert columns. Dynamic shared memory holds the row's NE logits; wmax / warri are the per-warp argmax winners.
__global__ void k_probe_margin(const float* __restrict__ rlog, float* __restrict__ margin, int m, int RROWS, int NE) {
    const int t = blockIdx.x;
    if (t >= m) return;
    extern __shared__ float cur[];  // [NE]: the row's expert logits
    __shared__ float wmax[16];      // per-warp argmax value (NE <= 512 -> <= 16 warps)
    __shared__ int warri[16];
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    cur[e] = (e < NE) ? rlog[(size_t)t * RROWS + e] : -INFINITY;
    __syncthreads();
    float z8 = -INFINITY, z9 = -INFINITY;
    for (int k = 0; k < 9; k++) {
        float v = cur[e];
        int idx = e;
        for (int o = 16; o > 0; o >>= 1) {  // warp argmax: value, ties to the lower index
            const float ov = __shfl_down_sync(0xffffffffu, v, o);
            const int oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { wmax[warp] = v; warri[warp] = idx; }
        __syncthreads();
        if (e == 0) {
            float bm = wmax[0];
            int bi = warri[0];
            for (int w = 1; w < NE / 32; w++)
                if (wmax[w] > bm || (wmax[w] == bm && warri[w] < bi)) { bm = wmax[w]; bi = warri[w]; }
            if (k == 7) z8 = bm;
            if (k == 8) z9 = bm;
            cur[bi] = -INFINITY;  // remove this round's winner for the next
        }
        __syncthreads();
    }
    if (e == 0) margin[t] = z8 - z9;
}

// Per-row MoE divergence of the extra pass against pass 0: ‖y_B − y_A‖ (L2), ‖y_A‖, ‖y_B‖. One block per row; the
// three sums share block_sum's scratch (a barrier between them keeps the reuse safe).
__global__ void k_probe_div(const float* __restrict__ yB, const float* __restrict__ yA, float* __restrict__ div,
                            float* __restrict__ nA, float* __restrict__ nB, int m, int H) {
    const int t = blockIdx.x;
    if (t >= m) return;
    __shared__ float sm[8];
    const float* b = yB + (size_t)t * H;
    const float* a = yA + (size_t)t * H;
    float sd = 0.0f, sa = 0.0f, sb = 0.0f;
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        const float d = b[k] - a[k];
        sd += d * d;
        sa += a[k] * a[k];
        sb += b[k] * b[k];
    }
    sd = block_sum(sd, sm);
    __syncthreads();
    sa = block_sum(sa, sm);
    __syncthreads();
    sb = block_sum(sb, sm);
    if (threadIdx.x == 0) { div[t] = sqrtf(sd); nA[t] = sqrtf(sa); nB[t] = sqrtf(sb); }
}

// ---- [loop Phase 1] fused kernels (LOOPED_PERF_PLAN Track A), round 2. The round-1 fused kernels (one block per
// row, each thread walking a whole weight row serially) measured 10-15x SLOWER than the verbatim chains in
// tests/loop_kernels_bench.cu — they traded the verbatim's (rank, N) / (out/256, N) block parallelism for launch
// count. Round 2 fuses only the elementwise / preprocessing kernels into their GEMV neighbours and keeps the
// verbatim's grid shapes and accumulation orders, so every fused chain is BITWISE identical to the chain it
// replaces (the parity harness must report max_abs = 0):
//   mixer     k_dual_norm + k_proj_a + k_silu + k_mix_add        -> k_norm_proja + k_silu_mix_add   (4 -> 2 launches)
//   core LoRA     k_bf2f + k_proj_a + k_proj_b_add                -> k_proja_bf16 + k_proj_b_add     (3 -> 2)
//   coda LoRA     k_bf2f + k_proj_a + k_scale_flag + k_proj_b_add -> k_proja_bf16 + k_proj_b_add     (4 -> 2)
// The bitwise argument: every fused term is formed with the same IEEE single ops as the verbatim kernels (same
// stride-256 partials, same block_sum, same fma shapes, exact bf16 upcast, silu / scale formed identically), so
// the compiler emits the same code for the same expressions.

// dual-norm (recomputed per block) + proj_a: tmp[t, r] = sum_k dn[k] * A[r, k]     grid (rank, N). The row's rank
// blocks need the same dn, so k_dual_norm's rms is recomputed per block — the row's m / h data is L2-resident
// across the row's blocks, so the redundancy is cheap at decode's m, and proj_a's reduction keeps the verbatim's
// block shape (bitwise, not merely fp32-close). dn is formed exactly as k_dual_norm stores it: ((m - h) * inv) *
// w1[k], rounded, then fma'd with A[r, k].
__global__ void k_norm_proja(const float* __restrict__ h, const float* __restrict__ m, const float* __restrict__ w1,
                             const float* __restrict__ A, float* __restrict__ tmp, float* __restrict__ probe,
                             int hd, int rank, float eps) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t = blockIdx.y;
    const size_t base = static_cast<size_t>(t) * hd;
    const float* hr = h + base;
    const float* mr = m + base;
    float s = 0.0f;
    for (int k = threadIdx.x; k < hd; k += blockDim.x) { const float d = mr[k] - hr[k]; s += d * d; }
    s = block_sum(s, sm);
    const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
    if (probe != nullptr && r == 0 && threadIdx.x == 0) probe[t] = sqrtf(s);  // the delta-norm, as k_dual_norm's probe
    const float* ar = A + static_cast<size_t>(r) * hd;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < hd; k += blockDim.x) {
        const float d = mr[k] - hr[k];
        acc += (d * inv * w1[k]) * ar[k];
    }
    acc = block_sum(acc, sm);
    if (threadIdx.x == 0) tmp[static_cast<size_t>(t) * rank + r] = acc;
}

// silu + up-proj + gate + add into h     grid (ceil(hd / 256), N) — verbatim k_silu + k_mix_add in one launch.
// The silu is applied to tmp on the fly: a / (1 + expf(-a)) is formed exactly as k_silu stores it (same rounding),
// so the accumulation into h is the verbatim k_mix_add's fma chain, bitwise.
__global__ void k_silu_mix_add(const float* __restrict__ tmp, const float* __restrict__ b, const float* __restrict__ g,
                               float* __restrict__ h, int hd, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hd) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(j) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float a = tr[r];
        acc += (a / (1.0f + expf(-a))) * br[r];
    }
    h[static_cast<size_t>(t) * hd + j] += g[j] * acc;
}

// bf16 input upcast folded into the reduction + the coda scale flag     grid (rank, N) — verbatim k_bf2f +
// k_proj_a (+ k_scale_flag) in one launch. The upcast is exact (bf16 is a subset of fp32), so the reduction sees
// the same fp32 values k_bf2f would have stored into d_xf_; the flag scale is the same single multiply
// k_scale_flag applies to the row's tmp, applied before the store.
__global__ void k_proja_bf16(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a, float* __restrict__ tmp,
                             const float* __restrict__ flag, float cd, int coda, int in_dim, int rank) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t = blockIdx.y;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    const float* ar = a + static_cast<size_t>(r) * in_dim;
    float s = 0.0f;
    for (int k = threadIdx.x; k < in_dim; k += blockDim.x) s += __bfloat162float(xr[k]) * ar[k];
    s = block_sum(s, sm);
    if (coda && cd != 1.0f && flag[t] > 0.5f) s *= cd;
    if (threadIdx.x == 0) tmp[static_cast<size_t>(t) * rank + r] = s;
}

// [loop Phase 2 round 3] k_proja_bf16 + k_proj_b_add in ONE launch. Grid (ceil(out / 256), N), 256 threads —
// k_proj_b_add's verbatim grid. Phase 1 replicates k_proja_bf16 bitwise: the same stride-256 mapping (thread e owns
// k = e, e + 256, ...), the same fma chain (s += bf2f(x[k]) * a[j][k]), the same block_sum tree (warp shfl_down
// 16..1, cross-warp smem, lane-0 broadcast), the same single-multiply coda scale before the store — chunked over j
// (kLoopPairG per round so the partial sums stay in registers). Phase 2 is k_proj_b_add verbatim: one output o per
// thread, sequential rank loop, y[t * out + o] += acc; tmp is read from smem instead of the global d_tmp_ (the same
// fp32 values). The A-proj is recomputed per output block (out / 256 blocks per row); the redundant A reads are
// concurrent-block L2 hits (every block of a row reads the same weights at the same time). Round 1's k_lora_fused
// lost by trading block parallelism for launch count (one block per row, each thread walking whole weight rows);
// this keeps BOTH verbatim decompositions. Expectation: BITWISE identical to the round-2 chain (parity harness).
constexpr int kLoopPairG = 16;
__global__ void k_lora_pair(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a,
                            const float* __restrict__ b, float* __restrict__ y,
                            const float* __restrict__ flag, float cd, int coda,
                            int in_dim, int rank, int out_dim) {
    __shared__ float smw[8][kLoopPairG];   // block_sum's cross-warp scratch, per chunk
    __shared__ float smtmp[kLoopMaxRank];  // this row's tmp[rank] — phase 2 reads it
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    const bool sc = coda && cd != 1.0f && flag[t] > 0.5f;  // the verbatim per-block condition, hoisted (same value)
    for (int j0 = 0; j0 < rank; j0 += kLoopPairG) {
        const int ng = (rank - j0 < kLoopPairG) ? rank - j0 : kLoopPairG;
        float s[kLoopPairG];
#pragma unroll
        for (int g = 0; g < kLoopPairG; g++) {
            float acc = 0.0f;
            if (g < ng) {
                const float* ar = a + static_cast<size_t>(j0 + g) * in_dim;
                for (int k = threadIdx.x; k < in_dim; k += blockDim.x) acc += __bfloat162float(xr[k]) * ar[k];
            }
            s[g] = acc;
        }
        // block_sum phase 1: the warp tree (shfl_down 16..1); lane 0 ends with the warp's sum per g
#pragma unroll
        for (int g = 0; g < kLoopPairG; g++) {
            float v = s[g];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            s[g] = v;
        }
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < kLoopPairG; g++) smw[w][g] = s[g];
        }
        __syncthreads();
        // block_sum phase 2: lanes 0..7 read the 8 warp sums, the 32-lane tree, the lane-0 broadcast
        float tt[kLoopPairG];
#pragma unroll
        for (int g = 0; g < kLoopPairG; g++) {
            float v = (lane < 8) ? smw[lane][g] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            tt[g] = __shfl_sync(0xffffffffu, v, 0);
        }
        __syncthreads();  // orders smw for the next chunk (the verbatim block_sum's trailing sync)
        if (threadIdx.x < ng) {
            float v = tt[threadIdx.x];
            if (sc) v *= cd;  // the verbatim's single multiply, before the store
            smtmp[j0 + threadIdx.x] = v;
        }
    }
    __syncthreads();  // every smtmp store visible to phase 2
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += smtmp[r] * br[r];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

float* LoopAdapter::up(const std::vector<float>& v, std::string& err) {
    float* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(float)) != cudaSuccess) { err = "loop: cudaMalloc failed"; return nullptr; }
    allocs_.push_back(p);
    if (cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "loop: cudaMemcpy failed"; return nullptr; }
    return p;
}

void LoopAdapter::destroy() {
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    mix_.clear();
    core_.clear();
    coda_.clear();
    cd_.clear();
    cd_file_.clear();
    d_ns_ = d_tmp_ = d_flag_ = d_xf_ = nullptr;
    passes_ = 0;
}

bool LoopAdapter::load(const LoopAdapterFile& f, int max_tokens, int device, std::string& err) {
    destroy();
    if (f.passes < 2 || f.passes > 3) { err = "loop: passes must be 2 or 3 (the file holds core_lora.pass_1 and pass_2)"; return false; }
    if (max_tokens <= 0) { err = "loop: max_tokens must be positive"; return false; }
    passes_ = f.passes;
    D_ = f.D;
    hc_ = f.hc;
    n_layers_ = f.n_layers;
    core_start_ = f.core_start;
    core_end_ = f.core_end;
    coda_n_ = f.coda_n;
    rank_mix_ = f.rank_mix;
    max_tokens_ = max_tokens;
    device_ = device;
    cd_ = f.cd_omega;
    cd_file_ = f.cd_omega;
    summary_ = f.summary;
    LP_CK(cudaSetDevice(device), err);
    const int hd = hc_ * D_;

    mix_.resize(f.mix.size());
    for (size_t i = 0; i < f.mix.size(); ++i) {
        Mix& m = mix_[i];
        const LoopMixer& s = f.mix[i];
        m.norm1 = up(s.norm1, err);
        m.a = up(s.a, err);
        m.b = up(s.b, err);
        m.gate = up(s.gate, err);
        if (!m.norm1 || !m.a || !m.b || !m.gate) return false;
    }
    auto upload = [&](const LoopLora& s, Lora& d) -> bool {
        d.a = up(s.a, err);
        d.b = up(s.b, err);
        // bt[r * out + o] = b[o * rank + r]: the same weights transposed, so the fused chain's phase 2
        // (k_proj_b_add_btu) reads them warp-coalesced instead of 32 rows at stride rank * 4 bytes.
        // Bitwise-neutral: identical values, identical ascending-r accumulation order. +1 MB per pair.
        std::vector<float> bt(static_cast<size_t>(s.rank) * s.out);
        for (int r = 0; r < s.rank; r++)
            for (int o = 0; o < s.out; o++) bt[static_cast<size_t>(r) * s.out + o] = s.b[static_cast<size_t>(o) * s.rank + r];
        d.bt = up(bt, err);
        d.in = s.in;
        d.out = s.out;
        d.rank = s.rank;
        return d.a && d.b && d.bt;
    };
    core_.resize(f.core.size());
    for (size_t i = 0; i < f.core.size(); ++i)
        if (!upload(f.core[i], core_[i])) return false;
    coda_.resize(f.coda_lora.size());
    for (size_t i = 0; i < f.coda_lora.size(); ++i)
        if (!upload(f.coda_lora[i], coda_[i])) return false;

    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_ns_), static_cast<size_t>(max_tokens) * hd * sizeof(float)), err);
    allocs_.push_back(d_ns_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_tmp_), static_cast<size_t>(max_tokens) * kLoopMaxRank * sizeof(float)), err);
    allocs_.push_back(d_tmp_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_flag_), static_cast<size_t>(max_tokens) * sizeof(float)), err);
    allocs_.push_back(d_flag_);
    LP_CK(cudaMemset(d_flag_, 0, static_cast<size_t>(max_tokens) * sizeof(float)), err);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_xf_), static_cast<size_t>(max_tokens) * hd * sizeof(float)), err);
    allocs_.push_back(d_xf_);
    return true;
}

// [loop] the after-</think> flags (phase 2c; replaces Strata's host-side set_flags + sync): flag[t] = the token at
// position pos0 + t is at or after the sequence's first thinking-end token. *close holds that position (INT64_MAX:
// none yet; -1: a thinking-off request, which keeps every flag at 1). A new sequence or a rewind (pos0 <= *close)
// resets it. One thread scans at most PFM tokens — negligible next to the layers it precedes; graph-capturable
// (the tokens / positions / close are device state, the flags land in d_flag_ for k_scale_flag).
__global__ void k_loop_flags(const int* __restrict__ toks, const int* __restrict__ pos0d, float* __restrict__ flags,
                             long long* __restrict__ close, const int* __restrict__ think, int nthink, int m) {
    if (threadIdx.x != 0) return;
    const long long p0 = pos0d[0];
    if (p0 <= *close) *close = INT64_MAX;
    for (int t = 0; t < m; t++)
        for (int i = 0; i < nthink; i++)
            if (toks[t] == think[i] && p0 + t < *close) *close = p0 + t;
    for (int t = 0; t < m; t++) flags[t] = (p0 + t >= *close) ? 1.0f : 0.0f;
}

void LoopAdapter::flags(const int* toks, const int* pos0d, long long* close, const int* think, int nthink, int m, cudaStream_t s) {
    k_loop_flags<<<1, 32, 0, s>>>(toks, pos0d, d_flag_, close, think, nthink, m);
}

void LoopAdapter::set_omega(float om) {
    cd_ = cd_file_;
    if (om >= 0.f)
        for (float& v : cd_) v = om;
}

void LoopAdapter::mixer(int il, float* h, const float* mprev, int N, cudaStream_t s, float* probe) {
    const Mix& m = mix_[il - core_start_];
    const int hd = hc_ * D_;
    k_dual_norm<<<N, kTG, 0, s>>>(h, mprev, m.norm1, d_ns_, hd, 1e-6f, probe);
    k_proj_a<<<dim3(rank_mix_, N), kTG, 0, s>>>(d_ns_, m.a, d_tmp_, hd, rank_mix_);
    k_silu<<<(N * rank_mix_ + 255) / 256, 256, 0, s>>>(d_tmp_, N * rank_mix_);
    k_mix_add<<<dim3((hd + 255) / 256, N), 256, 0, s>>>(d_tmp_, m.b, m.gate, h, hd, rank_mix_);
}

void LoopAdapter::lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s) {
    const Lora* l = nullptr;
    float cd = 1.0f;
    bool coda = false;
    if (pass >= 1 && is_core(il)) l = &core_[static_cast<size_t>((pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind];
    else if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) { l = &coda_[static_cast<size_t>(il - core_end_) * 2 + kind]; coda = true; cd = cd_[il - core_end_]; }
    if (!l || !l->a) return;
    k_proj_a<<<dim3(l->rank, N), kTG, 0, s>>>(x, l->a, d_tmp_, l->in, l->rank);
    if (coda && cd != 1.0f) k_scale_flag<<<(N * l->rank + 255) / 256, 256, 0, s>>>(d_tmp_, l->rank, N, d_flag_, cd);
    k_proj_b_add<<<dim3((l->out + 255) / 256, N), 256, 0, s>>>(d_tmp_, l->b, y, l->out, l->rank);
}

// [loop 2c] bf16 -> fp32, exact (the engine's activations are bf16; the ported k_proj_a reads fp32)
__global__ void k_bf2f(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}
void LoopAdapter::lora_add_bf(int kind, int pass, int il, const __nv_bfloat16* x, float* y, int N, cudaStream_t s) {
    const size_t n = static_cast<size_t>(N) * D_;  // (the LoRA's in dim is validated against D at parse)
    k_bf2f<<<static_cast<int>((n + 255) / 256), 256, 0, s>>>(x, d_xf_, n);
    lora_add(kind, pass, il, d_xf_, y, N, s);
}

// [loop Phase 1] the fused replacements (round 2 — bitwise identical to mixer / lora_add, half the launches).
// Same weight selection; k_norm_proja writes the pre-silu tmp to d_tmp_ (as the verbatim k_proj_a does), so the
// engine-side scratch layout is unchanged.
void LoopAdapter::mixer_fused(int il, float* h, const float* mprev, int N, cudaStream_t s, float* probe) {
    const Mix& m = mix_[il - core_start_];
    const int hd = hc_ * D_;
    k_norm_proja<<<dim3(rank_mix_, N), kTG, 0, s>>>(h, mprev, m.norm1, m.a, d_tmp_, probe, hd, rank_mix_, 1e-6f);
    k_silu_mix_add<<<dim3((hd + 255) / 256, N), 256, 0, s>>>(d_tmp_, m.b, m.gate, h, hd, rank_mix_);
}

void LoopAdapter::lora_fused_bf(int kind, int pass, int il, const __nv_bfloat16* x, float* y, int N, cudaStream_t s) {
    const Lora* l = nullptr;
    float cd = 1.0f;
    bool coda = false;
    if (pass >= 1 && is_core(il)) l = &core_[static_cast<size_t>((pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind];
    else if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) { l = &coda_[static_cast<size_t>(il - core_end_) * 2 + kind]; coda = true; cd = cd_[il - core_end_]; }
    if (!l || !l->a) return;
    k_proja_bf16<<<dim3(l->rank, N), kTG, 0, s>>>(x, l->a, d_tmp_, d_flag_, cd, coda ? 1 : 0, l->in, l->rank);
    // [round 3b] phase 2 on the transposed B + unrolled rank loop — bitwise identical to k_proj_b_add,
    // coalesced loads (see the kernel comment). d_tmp_ is unchanged.
    k_proj_b_add_btu<<<dim3((l->out + 255) / 256, N), 256, 0, s>>>(d_tmp_, l->bt, y, l->out, l->rank);
}

// [loop Phase 2 round 3] the LoRA pair in one launch (k_lora_pair): bitwise-identical to lora_fused_bf's chain,
// one launch fewer per call and no d_tmp_ round-trip (tmp stays on-chip). Same weight selection. QE_LOOP_PAIR.
void LoopAdapter::lora_pair_bf(int kind, int pass, int il, const __nv_bfloat16* x, float* y, int N, cudaStream_t s) {
    const Lora* l = nullptr;
    float cd = 1.0f;
    bool coda = false;
    if (pass >= 1 && is_core(il)) l = &core_[static_cast<size_t>((pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind];
    else if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) { l = &coda_[static_cast<size_t>(il - core_end_) * 2 + kind]; coda = true; cd = cd_[il - core_end_]; }
    if (!l || !l->a) return;
    k_lora_pair<<<dim3((l->out + 255) / 256, N), 256, 0, s>>>(x, l->a, l->b, y, d_flag_, cd, coda ? 1 : 0, l->in, l->rank, l->out);
}

}  // namespace flash