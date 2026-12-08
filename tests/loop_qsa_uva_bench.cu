// tests/loop_qsa_uva_bench.cu — Phase 2 host-QSA measure-first: the effective read bandwidth of the per-pass
// host rows (pinned host RAM over UVA, the loop QSA path) vs the same reads from device memory, at the
// access granularity of k_qsa_dec's tile loads (each lane walks 128 B chunks of a row half with __ldg).
//
// Why: LOOPED_PERF_PLAN Phase 2 estimates the per-pass host-QSA reads at ~0.4 ms/step (~9 MB/pass/step).
// Before choosing between the designs (double-buffered DMA staging / loop-layer residency / FLASH_KV_BITS=4),
// measure the ceiling: bytes/s over UVA at this granularity, and the time a 9 MB pass-read actually takes.
// A staging prefetch moves the same PCIe bytes — this bench bounds what any of them can save.
//
//   podman run --rm --device nvidia.com/gpu=all localhost/qengine:loop /app/build/loop_qsa_uva_bench
//
// NOTE: needs a free-ish GPU (a CUDA context + a few hundred MB); run it in the same window as the parity bench.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "uva: CUDA %s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

// one thread walks its chunk: 8 x uint4 (128 B) sequential __ldg, then strides to the next chunk — the
// k_qsa_dec lane pattern (a lane reads one 128 B half-row slice per tile, rows are 4 KB contiguous)
__global__ void k_read(const uint4* __restrict__ src, float* __restrict__ out, size_t n_chunk) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x; c < n_chunk; c += stride) {
        const uint4* p = src + c * 8;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint4 v = __ldg(p + i);
            acc += (float)(v.x ^ v.y ^ v.z ^ v.w);
        }
    }
    if (acc == -1e30f) out[0] = acc;  // never true; keeps the loads live
}

static double bench(const void* src, size_t bytes, int iters) {
    const size_t n_chunk = bytes / 128;
    float* d_out;
    CK(cudaMalloc(&d_out, 4));
    const int grid = 1024, block = 256;
    k_read<<<grid, block>>>(reinterpret_cast<const uint4*>(src), d_out, n_chunk);  // warmup
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; i++) k_read<<<grid, block>>>(reinterpret_cast<const uint4*>(src), d_out, n_chunk);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float t = 0;
    CK(cudaEventElapsedTime(&t, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    CK(cudaFree(d_out));
    return (double)t * 1000.0 / iters;  // us per full-buffer read
}

int main(int argc, char** argv) {
    const size_t sizes[] = {2u << 20, 8u << 20, 9u << 20, 32u << 20, 64u << 20};  // 9 MB = one extra pass's rows
    const int iters = 50;
    printf("[uva] k_qsa_dec-granularity reads (128 B/lane __ldg chunks, 1024x256 grid, %d iters):\n", iters);
    printf("[uva]   %8s   host (UVA)      device        speedup\n", "size");
    for (size_t bytes : sizes) {
        void* h = nullptr;
        CK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        memset(h, 1, bytes);
        void* d = nullptr;
        CK(cudaHostGetDevicePointer(&d, h, 0));  // the UVA pointer the kernels hold
        void* dd = nullptr;
        CK(cudaMalloc(&dd, bytes));
        CK(cudaMemcpy(dd, h, bytes, cudaMemcpyHostToDevice));
        const double th = bench(d, bytes, iters);
        const double td = bench(dd, bytes, iters);
        printf("[uva]  %5.1f MB   %7.1f us (%6.1f GB/s)   %7.1f us (%6.1f GB/s)   %4.2fx\n",
               bytes / 1048576.0, th, bytes / th / 1000.0, td, bytes / td / 1000.0, th / td);
        CK(cudaFree(dd));
        CK(cudaFreeHost(h));
    }
    printf("[uva] done. 9 MB = one extra pass's per-pass rows (4 QSA layers x ~2.2 MB); compare against the\n"
           "       ~0.4 ms/step estimate in LOOPED_PERF_PLAN Phase 2 — the exposed (unhidden) share is the\n"
           "       engine-side question (ncu / instrumented step), the ceiling this bench bounds.\n");
    return 0;
}