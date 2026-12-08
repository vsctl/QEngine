// tests/loop_lora_decomp_bench.cu — Round 3b decomposition bench: where the LoRA pair's 157 us goes,
// and whether the fold (M = BA), B^T + unrolled phase 2, warp-local phase 1, or a cooperative
// grid-sync single launch beats the 18 us fused chain. Self-contained: synthetic weights at the real
// adapter dims (rank=128, in=2048, out=2048), no safetensors parse, no adapter link at runtime.
//
// Variants:
//   proja        k_proja_bf16 alone (grid (128,N))            — phase 1 of the production chain
//   projb        k_proj_b_add alone (grid (8,N), B row-major) — phase 2 of the production chain
//   projb_unr    same, rank loop #pragma unroll               — bitwise identical (same order)
//   projb_bt     same, B^T [rank,out] coalesced               — bitwise identical (same order/values)
//   projb_btu    B^T + unrolled                               — bitwise identical
//   fused        proja + projb (production baseline, ~18 us)
//   fused_fix    proja + projb_btu (candidate production chain)
//   pair         k_lora_pair verbatim (round-3 baseline, ~157 us)
//   pair_p1      pair phase 1 only, smtmp -> global (bisect)
//   pair_bt      pair phase 1 + coalesced B^T phase 2 (bitwise identical to pair)
//   fold         y += M x, M = BA folded on host (one launch, no intermediate)
//   pair2        one launch, warp-local phase 1 (no block_sum tree), B^T phase 2
//   coop         ONE launch via grid.sync(): phase-1 grid (128,N), then block r retargets to outputs
//                [16r,16r+16) — zero redundancy, still bitwise to the fused chain (same trees, same order)
//
// fold/pair2 are NOT bitwise to the chain (different association / reduction partition); the harness
// prints max_abs vs the chain so the arithmetic distance is explicit. projb_*, pair_bt and coop ARE
// bitwise (same values, same accumulation order) — they only move where the operands live.
//
// Needs a FREE GPU: a second CUDA context will not initialize while the loop server holds the card
// (cudaSetDevice OOMs at ~368 MiB free), so this runs from test/loop_parity_bench.sh after a stop.
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int IN = 2048, OUT = 2048, RANK = 128, TG = 256, MAXM = 16;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA err at %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---- verbatim from QEngine src/flash/loop_adapter.cu ----
__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < (blockDim.x >> 5) ? sm[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    t = __shfl_sync(0xffffffffu, t, 0);
    __syncthreads();
    return t;
}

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

__global__ void k_proj_b_add(const float* __restrict__ tmp, const float* __restrict__ b, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

constexpr int kLoopPairG = 16;
__global__ void k_lora_pair(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a,
                            const float* __restrict__ b, float* __restrict__ y,
                            const float* __restrict__ flag, float cd, int coda,
                            int in_dim, int rank, int out_dim) {
    __shared__ float smw[8][kLoopPairG];
    __shared__ float smtmp[kLoopPairG * 8];  // == kLoopMaxRank == 128
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    const bool sc = coda && cd != 1.0f && flag[t] > 0.5f;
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
        float tt[kLoopPairG];
#pragma unroll
        for (int g = 0; g < kLoopPairG; g++) {
            float v = (lane < 8) ? smw[lane][g] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            tt[g] = __shfl_sync(0xffffffffu, v, 0);
        }
        __syncthreads();
        if (threadIdx.x < ng) {
            float v = tt[threadIdx.x];
            if (sc) v *= cd;
            smtmp[j0 + threadIdx.x] = v;
        }
    }
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += smtmp[r] * br[r];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// ---- bitwise-safe layout variants of phase 2 (same arithmetic order and values as k_proj_b_add) ----
__global__ void k_proj_b_add_unroll(const float* __restrict__ tmp, const float* __restrict__ b, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}
__global__ void k_proj_b_add_bt(const float* __restrict__ tmp, const float* __restrict__ bt, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * bt[static_cast<size_t>(r) * out_dim + o];  // coalesced: lanes read consecutive o
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}
__global__ void k_proj_b_add_btu(const float* __restrict__ tmp, const float* __restrict__ bt, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    float acc = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) acc += tr[r] * bt[static_cast<size_t>(r) * out_dim + o];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// ---- pair bisect: phase 1 verbatim, smtmp flushed to global tmp ----
__global__ void k_pair_p1(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a, float* __restrict__ tmp,
                          const float* __restrict__ flag, float cd, int coda, int in_dim, int rank) {
    __shared__ float smw[8][kLoopPairG];
    __shared__ float smtmp[kLoopPairG * 8];
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    const bool sc = coda && cd != 1.0f && flag[t] > 0.5f;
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
        float tt[kLoopPairG];
#pragma unroll
        for (int g = 0; g < kLoopPairG; g++) {
            float v = (lane < 8) ? smw[lane][g] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            tt[g] = __shfl_sync(0xffffffffu, v, 0);
        }
        __syncthreads();
        if (threadIdx.x < ng) {
            float v = tt[threadIdx.x];
            if (sc) v *= cd;
            smtmp[j0 + threadIdx.x] = v;
        }
    }
    __syncthreads();
    for (int r = threadIdx.x; r < rank; r += blockDim.x) tmp[static_cast<size_t>(t) * rank + r] = smtmp[r];
}

// ---- pair with coalesced B^T phase 2 (phase 1 verbatim => bitwise identical to k_lora_pair) ----
__global__ void k_pair_bt(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a,
                          const float* __restrict__ bt, float* __restrict__ y,
                          const float* __restrict__ flag, float cd, int coda,
                          int in_dim, int rank, int out_dim) {
    __shared__ float smw[8][kLoopPairG];
    __shared__ float smtmp[kLoopPairG * 8];
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    const bool sc = coda && cd != 1.0f && flag[t] > 0.5f;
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
        float tt[kLoopPairG];
#pragma unroll
        for (int g = 0; g < kLoopPairG; g++) {
            float v = (lane < 8) ? smw[lane][g] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            tt[g] = __shfl_sync(0xffffffffu, v, 0);
        }
        __syncthreads();
        if (threadIdx.x < ng) {
            float v = tt[threadIdx.x];
            if (sc) v *= cd;
            smtmp[j0 + threadIdx.x] = v;
        }
    }
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += smtmp[r] * bt[static_cast<size_t>(r) * out_dim + o];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// ---- fold: y += M x with M = BA (folded host-side into MT[k][o] = sum_r A[r][k] B[o][r]) ----
// One launch, no intermediate, no redundancy. NOT bitwise to the chain (reassociation).
__global__ void k_fold(const __nv_bfloat16* __restrict__ x, const float* __restrict__ mt, float* __restrict__ y,
                       int in_dim, int out_dim) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    float acc = 0.0f;
#pragma unroll 8
    for (int k = 0; k < in_dim; ++k) acc += mt[static_cast<size_t>(k) * out_dim + o] * __bfloat162float(xr[k]);
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// ---- pair2: one launch, warp-local phase 1 (warp w owns ranks [16w, 16w+16), lane-strided-32
// partials + shfl tree — different partition than block_sum, so NOT bitwise), B^T phase 2. ----
__global__ void k_pair2(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a,
                        const float* __restrict__ bt, float* __restrict__ y,
                        const float* __restrict__ flag, float cd, int coda,
                        int in_dim, int rank, int out_dim) {
    __shared__ float smtmp[kLoopPairG * 8];
    const int t = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * in_dim;
    const bool sc = coda && cd != 1.0f && flag[t] > 0.5f;
    const int rper = rank / 8;  // 8 warps
    for (int g = 0; g < rper; g++) {
        const int r = w * rper + g;
        const float* ar = a + static_cast<size_t>(r) * in_dim;
        float acc = 0.0f;
        for (int k = lane; k < in_dim; k += 32) acc += __bfloat162float(xr[k]) * ar[k];
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            float v = acc;
            if (sc) v *= cd;
            smtmp[r] = v;
        }
    }
    __syncthreads();
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    float acc = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) acc += smtmp[r] * bt[static_cast<size_t>(r) * out_dim + o];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// ---- coop: ONE launch, zero redundancy, still bitwise to the fused chain. Grid (128, N) = phase 1's
// natural grid: block (r,t) computes tmp[t,r] with the verbatim block_sum tree; grid.sync(); then block r
// retargets to outputs [16r, 16r+16) with a sequential rank loop over global tmp (same order/values as
// k_proj_b_add) reading B^T. Requires the whole grid co-resident (one wave): 4090 has 128 SMs, so
// 128*m blocks must fit — m<=6 decodes fit (768 <= 128*6 if >=6 blocks/SM), m=16 does not (fallback).
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void k_lora_coop(const __nv_bfloat16* __restrict__ x, const float* __restrict__ a,
                            const float* __restrict__ bt, float* __restrict__ y,
                            const float* __restrict__ flag, float cd, int coda,
                            int in_dim, int rank, int out_dim, float* __restrict__ tmp) {
    cg::grid_group grid = cg::this_grid();
    {   // phase 1: verbatim k_proja_bf16 body, global tmp store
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
    grid.sync();
    {   // phase 2: block r -> outputs [16r, 16r+16), threads j<16, sequential rank loop (bitwise = k_proj_b_add)
        const int j = threadIdx.x;
        if (j < 16) {
            const int t = blockIdx.y, o = blockIdx.x * 16 + j;
            const float* tr = tmp + static_cast<size_t>(t) * rank;
            float acc = 0.0f;
#pragma unroll 8
            for (int rr = 0; rr < rank; ++rr) acc += tr[rr] * bt[static_cast<size_t>(rr) * out_dim + o];
            y[static_cast<size_t>(t) * out_dim + o] += acc;
        }
    }
}

static float* dalloc(size_t n) { float* p = nullptr; CK(cudaMalloc(&p, n * sizeof(float))); return p; }

int main() {
    CK(cudaSetDevice(0));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    // buffers
    __nv_bfloat16* xbf; CK(cudaMalloc(&xbf, (size_t)MAXM * IN * sizeof(__nv_bfloat16)));
    float *A = dalloc((size_t)RANK * IN), *B = dalloc((size_t)OUT * RANK), *BT = dalloc((size_t)RANK * OUT);
    float *MT = dalloc((size_t)IN * OUT);
    float *tmp = dalloc((size_t)MAXM * RANK), *flag = dalloc(MAXM);
    float *y1 = dalloc((size_t)MAXM * OUT), *y2 = dalloc((size_t)MAXM * OUT);

    // synthetic data: deterministic pseudo-random
    std::vector<float> ha((size_t)RANK * IN), hb((size_t)OUT * RANK), hx((size_t)MAXM * IN);
    srand(42);
    auto rnd = [] { return ((float)(rand() % 2001) - 1000.0f) / 1000.0f; };
    for (auto& v : ha) v = rnd() * 0.02f;
    for (auto& v : hb) v = rnd() * 0.02f;
    for (auto& v : hx) v = rnd();
    std::vector<__nv_bfloat16> hxb(hx.size());
    for (size_t i = 0; i < hx.size(); i++) hxb[i] = __float2bfloat16(hx[i]);
    // BT[r][o] = B[o][r]
    std::vector<float> hbt((size_t)RANK * OUT);
    for (int r = 0; r < RANK; r++) for (int o = 0; o < OUT; o++) hbt[(size_t)r * OUT + o] = hb[(size_t)o * RANK + r];
    // MT[k][o] = sum_r A[r][k] * B[o][r]   (host-side fold; ~0.5 GFLOP, one-off)
    std::vector<float> hmt((size_t)IN * OUT, 0.0f);
    for (int k = 0; k < IN; k++) {
        for (int o = 0; o < OUT; o++) {
            float acc = 0.0f;
            for (int r = 0; r < RANK; r++) acc += ha[(size_t)r * IN + k] * hb[(size_t)o * RANK + r];
            hmt[(size_t)k * OUT + o] = acc;
        }
    }
    std::vector<float> hflag(MAXM, 1.0f);
    CK(cudaMemcpy(A, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(B, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(BT, hbt.data(), hbt.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(MT, hmt.data(), hmt.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(xbf, hxb.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(flag, hflag.data(), MAXM * 4, cudaMemcpyHostToDevice));

    const float cd = 1.0f;  // scale path already parity-verified in production; timing runs coda=0

    // ---- correctness: chain vs each variant (single run, zeroed y) ----
    auto zero_y = [&] { CK(cudaMemsetAsync(y1, 0, (size_t)MAXM * OUT * 4, s)); CK(cudaMemsetAsync(y2, 0, (size_t)MAXM * OUT * 4, s)); };
    auto chain = [&](int m) {
        k_proja_bf16<<<dim3(RANK, m), TG, 0, s>>>(xbf, A, tmp, flag, cd, 0, IN, RANK);
        k_proj_b_add<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(tmp, B, y1, OUT, RANK);
    };
    const int mc = 6;
    zero_y(); chain(mc); CK(cudaStreamSynchronize(s));
    std::vector<float> yref((size_t)mc * OUT);
    CK(cudaMemcpy(yref.data(), y1, (size_t)mc * OUT * 4, cudaMemcpyDeviceToHost));

    auto cmp = [&](auto&& launch, const char* name) {
        zero_y(); launch(mc); CK(cudaStreamSynchronize(s));
        std::vector<float> b((size_t)mc * OUT);
        CK(cudaMemcpy(b.data(), y1, (size_t)mc * OUT * 4, cudaMemcpyDeviceToHost));
        float ma = 0, mr = 0;
        for (size_t i = 0; i < b.size(); i++) {
            float d = fabsf(yref[i] - b[i]);
            ma = std::max(ma, d); mr = std::max(mr, d / (fabsf(yref[i]) + 1e-6f));
        }
        printf("  %-12s vs chain: max_abs %.3e  max_rel %.3e%s\n", name, ma, mr, ma == 0.0f ? "  (bitwise)" : "");
    };
    // projb_* variants reuse the chain's tmp (still valid from the chain(mc) run above)
    cmp([&](int m) { k_proj_b_add_unroll<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(tmp, B, y1, OUT, RANK); }, "projb_unr");
    cmp([&](int m) { k_proj_b_add_bt<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(tmp, BT, y1, OUT, RANK); }, "projb_bt");
    cmp([&](int m) { k_proj_b_add_btu<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(tmp, BT, y1, OUT, RANK); }, "projb_btu");
    cmp([&](int m) { k_lora_pair<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(xbf, A, B, y1, flag, cd, 0, IN, RANK, OUT); }, "pair");
    cmp([&](int m) { k_pair_bt<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(xbf, A, BT, y1, flag, cd, 0, IN, RANK, OUT); }, "pair_bt");
    cmp([&](int m) { k_fold<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(xbf, MT, y1, IN, OUT); }, "fold");
    cmp([&](int m) { k_pair2<<<dim3((OUT + TG - 1) / TG, m), TG, 0, s>>>(xbf, A, BT, y1, flag, cd, 0, IN, RANK, OUT); }, "pair2");

    // ---- coop: occupancy, correctness (bitwise expected), launch-fit per m ----
    int nb = 0, nsm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_lora_coop, TG, 0));
    CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    printf("  coop occupancy: %d blocks/SM x %d SMs -> %d max co-resident (grid needs 128*m)\n", nb, nsm, nb * nsm);
    int in_d = IN, out_d = OUT, rank_d = RANK, coda0 = 0;
    auto coop = [&](int m) -> cudaError_t {
        void* args[] = { (void*)&xbf, (void*)&A, (void*)&BT, (void*)&y1, (void*)&flag, (void*)&cd,
                         (void*)&coda0, (void*)&in_d, (void*)&rank_d, (void*)&out_d, (void*)&tmp };
        return cudaLaunchCooperativeKernel((void*)k_lora_coop, dim3(RANK, m), dim3(TG), args, 0, s);
    };
    auto coop_cmp = [&](int m) {
        zero_y();
        cudaError_t e = coop(m);
        if (e != cudaSuccess) { printf("  coop m=%2d: LAUNCH FAILED (%s)\n", m, cudaGetErrorString(e)); return; }
        CK(cudaStreamSynchronize(s));
        std::vector<float> b((size_t)m * OUT);
        CK(cudaMemcpy(b.data(), y1, (size_t)m * OUT * 4, cudaMemcpyDeviceToHost));
        float ma = 0;
        for (size_t i = 0; i < (size_t)m * OUT; i++) ma = std::max(ma, fabsf(yref[i] - b[i]));
        printf("  coop m=%2d vs chain: max_abs %.3e%s\n", m, ma, ma == 0.0f ? "  (bitwise)" : "");
    };
    coop_cmp(1);
    coop_cmp(6);
    coop_cmp(16);

    // ---- timing ----
    auto tme = [&](auto&& fn, int m, int iters) -> double {
        fn(m);
        CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < iters; i++) fn(m);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return t * 1000.0 / iters;
    };
    const int iters = 500;
    printf("\n[timing] us/call (warmup + %d iters, CUDA events; server is up — treat as relative)\n", iters);
    for (int m : {1, 6}) {
        double p1 = tme([&](int mm) { k_proja_bf16<<<dim3(RANK, mm), TG, 0, s>>>(xbf, A, tmp, flag, cd, 0, IN, RANK); }, m, iters);
        double pb = tme([&](int mm) { k_proj_b_add<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(tmp, B, y1, OUT, RANK); }, m, iters);
        double pbu = tme([&](int mm) { k_proj_b_add_unroll<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(tmp, B, y1, OUT, RANK); }, m, iters);
        double pbt = tme([&](int mm) { k_proj_b_add_bt<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(tmp, BT, y1, OUT, RANK); }, m, iters);
        double pbtu = tme([&](int mm) { k_proj_b_add_btu<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(tmp, BT, y1, OUT, RANK); }, m, iters);
        double fus = tme([&](int mm) {
            k_proja_bf16<<<dim3(RANK, mm), TG, 0, s>>>(xbf, A, tmp, flag, cd, 0, IN, RANK);
            k_proj_b_add<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(tmp, B, y1, OUT, RANK);
        }, m, iters);
        double fusfix = tme([&](int mm) {
            k_proja_bf16<<<dim3(RANK, mm), TG, 0, s>>>(xbf, A, tmp, flag, cd, 0, IN, RANK);
            k_proj_b_add_btu<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(tmp, BT, y1, OUT, RANK);
        }, m, iters);
        double pair = tme([&](int mm) { k_lora_pair<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(xbf, A, B, y1, flag, cd, 0, IN, RANK, OUT); }, m, iters);
        double pairp1 = tme([&](int mm) { k_pair_p1<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(xbf, A, tmp, flag, cd, 0, IN, RANK); }, m, iters);
        double pairbt = tme([&](int mm) { k_pair_bt<<<dim3((OUT + TG -1) / TG, mm), TG, 0, s>>>(xbf, A, BT, y1, flag, cd, 0, IN, RANK, OUT); }, m, iters);
        double fold = tme([&](int mm) { k_fold<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(xbf, MT, y1, IN, OUT); }, m, iters);
        double pair2 = tme([&](int mm) { k_pair2<<<dim3((OUT + TG - 1) / TG, mm), TG, 0, s>>>(xbf, A, BT, y1, flag, cd, 0, IN, RANK, OUT); }, m, iters);
        double coopus = -1.0;
        {
            cudaError_t e = coop(m);
            if (e == cudaSuccess) coopus = tme([&](int mm) { coop(mm); }, m, iters);
            else printf("      coop m=%d: launch failed (%s)\n", m, cudaGetErrorString(e));
        }
        printf("m=%d: proja %6.2f | projb %6.2f | projb_unr %6.2f | projb_bt %6.2f | projb_btu %6.2f\n", m, p1, pb, pbu, pbt, pbtu);
        printf("      fused %6.2f | fused_fix(btu) %6.2f | pair %7.2f | pair_p1 %7.2f | pair_bt %7.2f | fold %6.2f | pair2 %6.2f | coop %6.2f\n",
               fus, fusfix, pair, pairp1, pairbt, fold, pair2, coopus);
    }
    printf("\nnote: fold/pair2/coop MT+BT stay L2-resident here (single pair, 16.8 MB); production cycles\n");
    printf("88 pairs through DRAM per step — fold needs 88 x 16.8 MB = 1.48 GB (fp32) / 739 MB (bf16) /\n");
    printf("369 MB (int8) vs ~368 MiB free on the live server: fp32/bf16 fold is VRAM-fatal, int8 is lossy.\n");
    printf("coop grid fits one wave iff 128*m <= blocks/SM x 128 SMs (decode m<=6); m=16 must fall back.\n");
    CK(cudaStreamDestroy(s));
    return 0;
}