// tests/loop_kernels_parity.cu — Phase 1 parity gate (LOOPED_PERF_PLAN "Parity and verification").
//
// The fused loop kernels (round 2: k_norm_proja + k_silu_mix_add, k_proja_bf16 + k_proj_b_add) against the verbatim
// Strata chains they replace, on the REAL adapter file, for m ∈ {1..6} verify rows: max-abs and max-relative error
// per chain. Round 2 keeps the verbatim's grid shapes and accumulation orders (only the elementwise / preprocessing
// kernels are folded into their GEMV neighbours), so every fused chain must be BITWISE identical — the expected
// result is max_abs = 0.000e+00 on every line. Any nonzero number is a real bug (a wrong weight, a wrong index, a
// missing silu, or a reduction-order drift), not rounding. The 1e-3 relative gate stays as a backstop. Every core
// layer's mixer + both LoRAs, and every coda layer's LoRA, are exercised; the reported number is the worst over
// layers. Round 3 (phase 2) adds the LoRA pair: k_proja_bf16 + k_proj_b_add in ONE launch (k_lora_pair), compared
// against the same verbatim chain — bitwise expectation on its own lines (lora-pair / coda-pair).
//
//   podman run --rm --device nvidia.com/gpu=all -v $HF_ROOT:/models localhost/qengine:loop \
//     /app/build/loop_kernels_parity /models/<...>/Qwen4-35B-A3B-Loop.safetensors
//
// NOTE: the GPU must be free (the server stopped). Standalone: links loop_adapter + safetensors, not the engine.
#include "flash/loop_adapter.hpp"
#include "flash/loop_adapter.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace flash;

#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "parity: CUDA %s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

static constexpr int kD = 2048, kHC = 4, kLayers = 40;
// the gate: a relative error at the fp32-accumulation level. 8192-element dot products in a different order reach
// ~1e-5; 1e-3 is a generous ceiling that catches a real bug (wrong weight, wrong index, missing silu) not rounding.
static constexpr double kRelGate = 1e-3;

static void fill(float* p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = ((int)(seed >> 8) % 2000 - 1000) / 1000.0f;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <adapter.safetensors> [passes]\n", argv[0]);
        return 1;
    }
    const std::string path = argv[1];
    const int passes = argc > 2 ? atoi(argv[2]) : 2;
    LoopAdapterFile f;
    std::string err;
    if (!parse_loop_adapter(path, "universal", passes, kD, kHC, kLayers, f, err)) {
        fprintf(stderr, "parity: parse failed: %s\n", err.c_str());
        return 1;
    }
    const int hd = kHC * kD, cs = f.core_start, ce = f.core_end, core = ce - cs;
    printf("[parity] adapter: T=%d core=[%d,%d) (%d) coda=%d mixer rank=%d D=%d hd=%d\n",
           f.passes, cs, ce, core, f.coda_n, f.rank_mix, kD, hd);
    LoopAdapter ad;
    if (!ad.load(f, 6, 0, err)) {
        fprintf(stderr, "parity: load failed: %s\n", err.c_str());
        return 1;
    }

    const int maxm = 6;
    float *h0, *mprev0, *y0, *h_v, *h_f, *y_v, *y_f, *y_p;
    __nv_bfloat16* xbf;
    CK(cudaMalloc(&h0, (size_t)maxm * hd * 4));
    CK(cudaMalloc(&mprev0, (size_t)maxm * hd * 4));
    CK(cudaMalloc(&y0, (size_t)maxm * kD * 4));
    CK(cudaMalloc(&h_v, (size_t)maxm * hd * 4));
    CK(cudaMalloc(&h_f, (size_t)maxm * hd * 4));
    CK(cudaMalloc(&y_v, (size_t)maxm * kD * 4));
    CK(cudaMalloc(&y_f, (size_t)maxm * kD * 4));
    CK(cudaMalloc(&y_p, (size_t)maxm * kD * 4));
    CK(cudaMalloc(&xbf, (size_t)maxm * kD * 2));
    std::vector<float> hb((size_t)maxm * hd), mb((size_t)maxm * hd), yb((size_t)maxm * kD);
    fill(hb.data(), hb.size(), 11);
    fill(mb.data(), mb.size(), 22);
    fill(yb.data(), yb.size(), 33);
    CK(cudaMemcpy(h0, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(mprev0, mb.data(), mb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(y0, yb.data(), yb.size() * 4, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> xb((size_t)maxm * kD);
    for (size_t i = 0; i < xb.size(); i++) xb[i] = __float2bfloat16(hb[i % hb.size()]);
    CK(cudaMemcpy(xbf, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));

    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    // compare two device buffers over n floats: worst max-abs + max-relative (relative only where the magnitude is
    // not ~0, so a near-zero element's rounding does not dominate)
    auto cmp = [&](const float* a, const float* b, int n, double& ma, double& mr) {
        std::vector<float> ha(n), hbb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hbb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ma = mr = 0.0;
        for (int i = 0; i < n; i++) {
            const double d = std::fabs((double)ha[i] - (double)hbb[i]);
            const double den = std::max(std::fabs((double)ha[i]), std::fabs((double)hbb[i]));
            ma = std::max(ma, d);
            if (den > 1e-6) mr = std::max(mr, d / den);
        }
    };

    bool ok = true;
    for (int m : {1, 3, 6}) {
        double mix_a = 0, mix_r = 0, attn_a = 0, attn_r = 0, mlp_a = 0, mlp_r = 0, coda_a = 0, coda_r = 0;
        double pair_a = 0, pair_r = 0, cpair_a = 0, cpair_r = 0;  // [round 3] the LoRA pair (k_lora_pair) vs verbatim
        for (int i = 0; i < core; i++) {
            const int il = cs + i;
            // mixer: verbatim vs fused on the same (h, mprev), each in place; h_v / h_f both start from the device h0
            CK(cudaMemcpy(h_v, h0, (size_t)m * hd * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(h_f, h0, (size_t)m * hd * 4, cudaMemcpyDeviceToDevice));
            ad.mixer(il, h_v, mprev0, m, s);
            ad.mixer_fused(il, h_f, mprev0, m, s);
            CK(cudaStreamSynchronize(s));
            double ma, mr;
            cmp(h_v, h_f, m * hd, ma, mr);
            mix_a = std::max(mix_a, ma); mix_r = std::max(mix_r, mr);
            // attn + mlp LoRA (core, pass 1): y_v / y_f / y_p all start from the device y0
            for (int kind = 0; kind < 2; kind++) {
                CK(cudaMemcpy(y_v, y0, (size_t)m * kD * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(y_f, y0, (size_t)m * kD * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(y_p, y0, (size_t)m * kD * 4, cudaMemcpyDeviceToDevice));
                ad.lora_add_bf(kind, 1, il, xbf, y_v, m, s);
                ad.lora_fused_bf(kind, 1, il, xbf, y_f, m, s);
                ad.lora_pair_bf(kind, 1, il, xbf, y_p, m, s);  // [round 3] the pair: proja+projb in one launch
                CK(cudaStreamSynchronize(s));
                cmp(y_v, y_f, m * kD, ma, mr);
                if (kind == 0) { attn_a = std::max(attn_a, ma); attn_r = std::max(attn_r, mr); }
                else { mlp_a = std::max(mlp_a, ma); mlp_r = std::max(mlp_r, mr); }
                double pa, pr;
                cmp(y_v, y_p, m * kD, pa, pr);
                pair_a = std::max(pair_a, pa); pair_r = std::max(pair_r, pr);
            }
        }
        for (int j = 0; j < f.coda_n; j++) {
            const int il = ce + j;
            for (int kind = 0; kind < 2; kind++) {  // the coda LoRA carries the cd_omega scale_flag
                CK(cudaMemcpy(y_v, y0, (size_t)m * kD * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(y_f, y0, (size_t)m * kD * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(y_p, y0, (size_t)m * kD * 4, cudaMemcpyDeviceToDevice));
                ad.lora_add_bf(kind, 0, il, xbf, y_v, m, s);
                ad.lora_fused_bf(kind, 0, il, xbf, y_f, m, s);
                ad.lora_pair_bf(kind, 0, il, xbf, y_p, m, s);  // [round 3] the pair, with the coda scale
                CK(cudaStreamSynchronize(s));
                double ma, mr;
                cmp(y_v, y_f, m * kD, ma, mr);
                coda_a = std::max(coda_a, ma); coda_r = std::max(coda_r, mr);
                double pa, pr;
                cmp(y_v, y_p, m * kD, pa, pr);
                cpair_a = std::max(cpair_a, pa); cpair_r = std::max(cpair_r, pr);
            }
        }
        auto line = [&](const char* name, double ma, double mr) {
            const bool pass = mr <= kRelGate;
            ok = ok && pass;
            printf("  m=%d  %-12s max_abs %.3e  max_rel %.3e  %s\n", m, name, ma, mr, pass ? "PASS" : "FAIL");
        };
        line("mixer", mix_a, mix_r);
        line("attn-LoRA", attn_a, attn_r);
        line("mlp-LoRA", mlp_a, mlp_r);
        line("coda-LoRA", coda_a, coda_r);
        line("lora-pair", pair_a, pair_r);    // [round 3] core attn+mlp, one-launch pair vs verbatim
        line("coda-pair", cpair_a, cpair_r);  // [round 3] coda, with the cd_omega scale
    }
    printf("[parity] %s (gate: max_rel <= %.0e)\n", ok ? "ALL PASS" : "FAILURES", kRelGate);
    CK(cudaStreamDestroy(s));
    return ok ? 0 : 2;
}