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
    for (int o = 16; o > 0; o >>= 1) t += __shfl_sync(0xffffffffu, t, o);
    __syncthreads();
    return t;
}

// dn[t, k] = (m[t, k] - x[t, k]) * rsqrt(mean_k (m - x)^2 + eps) * w1[k]     grid (N)
__global__ void k_dual_norm(const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ w1, float* __restrict__ dn, int hd, float eps) {
    __shared__ float sm[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * hd;
    float s = 0.0f;
    for (int k = threadIdx.x; k < hd; k += blockDim.x) { const float d = m[base + k] - x[base + k]; s += d * d; }
    s = block_sum(s, sm);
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
        d.in = s.in;
        d.out = s.out;
        d.rank = s.rank;
        return d.a && d.b;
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

void LoopAdapter::mixer(int il, float* h, const float* mprev, int N, cudaStream_t s) {
    const Mix& m = mix_[il - core_start_];
    const int hd = hc_ * D_;
    k_dual_norm<<<N, kTG, 0, s>>>(h, mprev, m.norm1, d_ns_, hd, 1e-6f);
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

}  // namespace flash