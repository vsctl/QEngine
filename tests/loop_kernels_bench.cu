// tests/loop_kernels_bench.cu — Phase 0a microbenchmark of the looped adapter's device kernels.
//
// Loads the REAL adapter file (the same parse + upload the engine does at qe_create), then times the current
// kernel chains under CUDA events for each verify-row count m, and prints a per-component ms/step budget:
//   mixer chain      k_dual_norm + k_proj_a + k_silu + k_mix_add        (16 core layers × extra passes)
//   attn-LoRA chain  k_bf2f + k_proj_a + k_proj_b_add                   (16 core layers × extra passes)
//   mlp-LoRA chain   k_bf2f + k_proj_a + k_proj_b_add                   (16 core layers × extra passes)
//   coda-LoRA chain  k_bf2f + k_proj_a + k_scale_flag + k_proj_b_add    (12 coda layers × 2, after </think>)
// This is Track A's gate (LOOPED_PERF_PLAN Phase 0a): it turns the "~2.5 ms machinery" estimate into a measured
// per-component number, and is the baseline the Phase 1 fused kernels are checked against (parity: tests/
// loop_kernels_parity.cu). Standalone: it links loop_adapter + safetensors only, not the engine.
//
//   podman run --rm --device nvidia.com/gpu=all -v $HF_ROOT:/models localhost/qengine:loop \
//     /app/build/loop_kernels_bench /models/<...>/Qwen4-35B-A3B-Loop.safetensors 1 3 6 16
//
// NOTE: the GPU must be free (the server stopped) — the adapter is ~294 MiB + scratch + a CUDA context.
#include "flash/loop_adapter.hpp"
#include "flash/loop_adapter.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace flash;

#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "bench: CUDA %s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

// Qwen4-35B-A3B engine dims (parse_loop_adapter validates the file against these; the loop adapter is a
// Qwen4-35B add-on, so the bench is Qwen4-specific). hd = hc * D = 8192 = the mixer's residual width.
static constexpr int kD = 2048, kHC = 4, kLayers = 40;

static void fill(float* p, size_t n, unsigned seed) {  // small uniform values (no denormals / NaN in the timing)
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = ((int)(seed >> 8) % 2000 - 1000) / 1000.0f;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <adapter.safetensors> [passes] [m values...]\n"
                        "  passes: 2 (default) or 3; m values default 1 3 6 16\n", argv[0]);
        return 1;
    }
    const std::string path = argv[1];
    int passes = 2;
    std::vector<int> ms;
    for (int i = 2; i < argc; i++) {
        const int v = atoi(argv[i]);
        if (i == 2 && (v == 2 || v == 3)) passes = v;  // first arg may be the pass count
        else ms.push_back(v);
    }
    if (ms.empty()) ms = {1, 3, 6, 16};
    int maxm = 0;
    for (int m : ms) maxm = std::max(maxm, m);

    LoopAdapterFile f;
    std::string err;
    if (!parse_loop_adapter(path, "universal", passes, kD, kHC, kLayers, f, err)) {
        fprintf(stderr, "bench: parse failed: %s\n", err.c_str());
        return 1;
    }
    const int hd = kHC * kD;
    const int cs = f.core_start, ce = f.core_end;
    printf("[bench] adapter: %s\n[bench]   T=%d core=[%d,%d) (%d layers) coda=%d mixer rank=%d  D=%d hd=%d\n",
           path.c_str(), f.passes, cs, ce, ce - cs, f.coda_n, f.rank_mix, kD, hd);

    LoopAdapter ad;
    if (!ad.load(f, maxm, 0, err)) {
        fprintf(stderr, "bench: load failed: %s\n", err.c_str());
        return 1;
    }

    // device scratch: h / mprev [maxm, hd] (the mixer's residual + frozen m_prev), y [maxm, D] (the LoRA target),
    // xbf [maxm, D] bf16 (the LoRA input — the engine's activation is bf16, as lora_add_bf expects)
    float *h, *mprev, *y;
    __nv_bfloat16* xbf;
    CK(cudaMalloc(&h, (size_t)maxm * hd * 4));
    CK(cudaMalloc(&mprev, (size_t)maxm * hd * 4));
    CK(cudaMalloc(&y, (size_t)maxm * kD * 4));
    CK(cudaMalloc(&xbf, (size_t)maxm * kD * 2));
    std::vector<float> hb((size_t)maxm * hd), mb((size_t)maxm * hd), yb((size_t)maxm * kD);
    fill(hb.data(), hb.size(), 1);
    fill(mb.data(), mb.size(), 2);
    fill(yb.data(), yb.size(), 3);
    CK(cudaMemcpy(h, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mprev, mb.data(), mb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(y, yb.data(), yb.size() * 4, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> xb((size_t)maxm * kD);
    for (size_t i = 0; i < xb.size(); i++) xb[i] = __float2bfloat16(hb[i % hb.size()]);
    CK(cudaMemcpy(xbf, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));

    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    const int iters = 200;  // per chain: enough to average the ~us-scale launches

    // per-step launch counts (T=2: one extra pass of the 16 core layers; the coda runs once)
    const int n_core = ce - cs;
    const int n_extra = passes - 1;
    const int n_coda = f.coda_n * 2;

    // time one chain: warmup (the first launch loads the kernel module), then `iters` launches under CUDA events
    auto tme = [&](auto&& fn, int m) {
        fn(m);
        CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < iters; i++) fn(m);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return t * 1000.0 / iters;  // us/call
    };

    printf("[bench] current vs fused kernel chains (per call, averaged over %d iters):\n", iters);
    for (int m : ms) {
        auto run_mix = [&](int m_) { ad.mixer(cs, h, mprev, m_, s); };
        auto run_attn = [&](int m_) { ad.lora_add_bf(0, 1, cs, xbf, y, m_, s); };
        auto run_mlp = [&](int m_) { ad.lora_add_bf(1, 1, cs, xbf, y, m_, s); };
        auto run_coda = [&](int m_) { ad.lora_add_bf(0, 0, ce, xbf, y, m_, s); };
        auto run_mix_f = [&](int m_) { ad.mixer_fused(cs, h, mprev, m_, s); };
        auto run_attn_f = [&](int m_) { ad.lora_fused_bf(0, 1, cs, xbf, y, m_, s); };
        auto run_mlp_f = [&](int m_) { ad.lora_fused_bf(1, 1, cs, xbf, y, m_, s); };
        auto run_coda_f = [&](int m_) { ad.lora_fused_bf(0, 0, ce, xbf, y, m_, s); };
        // [round 3] the LoRA pair (k_lora_pair): proja + projb in one launch, no d_tmp_ round-trip
        auto run_attn_p = [&](int m_) { ad.lora_pair_bf(0, 1, cs, xbf, y, m_, s); };
        auto run_mlp_p = [&](int m_) { ad.lora_pair_bf(1, 1, cs, xbf, y, m_, s); };
        auto run_coda_p = [&](int m_) { ad.lora_pair_bf(0, 0, ce, xbf, y, m_, s); };
        const double mix = tme(run_mix, m), attn = tme(run_attn, m), mlp = tme(run_mlp, m), coda = tme(run_coda, m);
        const double mixf = tme(run_mix_f, m), attnf = tme(run_attn_f, m), mlpf = tme(run_mlp_f, m), codaf = tme(run_coda_f, m);
        const double attnp = tme(run_attn_p, m), mlpp = tme(run_mlp_p, m), codap = tme(run_coda_p, m);
        printf("  m=%2d  mixer      %7.2f us   fused %7.2f us\n", m, mix, mixf);
        printf("        attn-LoRA  %7.2f us   fused %7.2f us   pair %7.2f us\n", attn, attnf, attnp);
        printf("        mlp-LoRA   %7.2f us   fused %7.2f us   pair %7.2f us\n", mlp, mlpf, mlpp);
        printf("        coda-LoRA  %7.2f us   fused %7.2f us   pair %7.2f us\n", coda, codaf, codap);
        // per-step budget: the extra passes run the core's mixer + both LoRAs; the coda runs its 2 LoRAs once
        const double step_us = n_extra * n_core * (mix + attn + mlp) + n_coda * coda;
        const double stepf_us = n_extra * n_core * (mixf + attnf + mlpf) + n_coda * codaf;
        // [round 3] production config (QE_LOOP_FUSED=1 QE_LOOP_PAIR=1): fused mixer + paired LoRAs
        const double stepp_us = n_extra * n_core * (mixf + attnp + mlpp) + n_coda * codap;
        printf("        per-step (T=%d): current %8.1f us (~%.2f ms) | fused %8.1f us (~%.2f ms) | pair %8.1f us (~%.2f ms)\n",
               passes, step_us, step_us / 1000.0, stepf_us, stepf_us / 1000.0, stepp_us, stepp_us / 1000.0);
    }

    printf("[bench] done. (memcpy / anchor / m_prev snapshots and the host-QSA reads are engine-side, not adapter "
           "kernels; LOOPED_PERF_PLAN counts them separately.)\n");
    CK(cudaStreamDestroy(s));
    return 0;
}