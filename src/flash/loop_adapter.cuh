#pragma once
// Looped Qwen4-35B-A3B adapter — device side. See loop_adapter.hpp for the provenance of the port
// (Strata engine/src/q4lite/q4_loop.{cu,hpp} @ origin/main 209be8e61) and of the weights
// (Apache-2.0 add-on, cited there; not redistributed). The device math is a faithful port so
// outputs stay comparable with Strata's q4lite engine; the host-side parse moved to
// loop_adapter.cpp (pure C++, unit-tested).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "loop_adapter.hpp"

namespace flash {

class LoopAdapter {
public:
    ~LoopAdapter() { destroy(); }
    // Upload one parsed file: the fp32 device copies (~294 MiB for T = 2) + the scratch buffers
    // (d_ns_, d_tmp_, d_flag_, max_tokens rows each). The caller can drop the LoopAdapterFile after.
    bool load(const LoopAdapterFile& f, int max_tokens, int device, std::string& err);
    void destroy();

    int passes() const { return passes_; }
    int core_start() const { return core_start_; }
    int core_end() const { return core_end_; }
    bool is_core(int il) const { return il >= core_start_ && il < core_end_; }
    const std::string& summary() const { return summary_; }

    // The after-</think> flags of the m tokens at positions pos0d[0] ..: one launch per forward
    // (before the layers), graph-capturable — no host sync (phase 2c replaces Strata's host-side
    // set_flags): the kernel scans toks for the first think id, keeps *close at the first </think>'s
    // position (rewind / a new sequence, pos0d[0] <= *close, resets it), and writes flag[t] =
    // (pos0d[0] + t >= *close) into flags_dev(). close is the slot's live position (the worker's
    // per-slot state); think / nthink the thinking-end ids (default: the tokenizer's </think>).
    void flags(const int* toks, const int* pos0d, long long* close, const int* think, int nthink, int m, cudaStream_t s);
    float* flags_dev() const { return d_flag_; }
    // h [N, hd] += sigmoid(gate) * up(silu(down(rms(m_prev - h) * (1 + norm)))) of core layer il
    // (norm/gate arrive pre-folded: norm1 = norm + 1, gate = sigmoid(gate_raw))
    void mixer(int il, float* h, const float* mprev, int N, cudaStream_t s);
    // y [N, D] += B(A x) of the (pass, il, kind) LoRA when there is one (B arrives pre-scaled by
    // 0.25); kind 0 = attn (token mixer), 1 = mlp (MoE block). The coda's delta carries
    // cd_omega[il - core_end] on the tokens from the first </think> on.
    void lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s);
    // lora_add with the engine's bf16 activation as x (the trunk's x_ is bf16; the ported k_proj_a reads
    // fp32): the upcast to the d_xf_ scratch is exact — bf16 is a lossless subset of fp32 — so the math is
    // the ported one. x is [N, D]; the LoRA's in dim is validated against D at parse.
    void lora_add_bf(int kind, int pass, int il, const __nv_bfloat16* x, float* y, int N, cudaStream_t s);
    // The coda LoRA strength of every layer: -1 restores the file's per-layer meta.cd_omega, a value
    // replaces all of them (the request's loop_cd_omega). Host-side; the graphs key on it (the value
    // reaches k_scale_flag as a kernel argument).
    void set_omega(float om);

private:
    struct Mix { float *norm1 = nullptr, *a = nullptr, *b = nullptr, *gate = nullptr; };
    struct Lora { float *a = nullptr, *b = nullptr; int in = 0, out = 0, rank = 0; };

    std::vector<void*> allocs_;
    std::vector<Mix> mix_;    // [core layer]
    std::vector<Lora> core_;  // [(pass-1) * core_len + il] * 2 + kind
    std::vector<Lora> coda_;  // [coda layer] * 2 + kind
    std::vector<float> cd_;     // per coda layer (clamped at parse; the live values, set_omega may replace them)
    std::vector<float> cd_file_;  // the file's meta.cd_omega (set_omega(-1) restores these)
    float *d_ns_ = nullptr, *d_tmp_ = nullptr, *d_flag_ = nullptr, *d_xf_ = nullptr;
    int passes_ = 0, D_ = 0, hc_ = 0, n_layers_ = 0, max_tokens_ = 0, device_ = 0, rank_mix_ = 0;
    int core_start_ = 12, core_end_ = 28, coda_n_ = 12;
    std::string summary_;
    float* up(const std::vector<float>& v, std::string& err);
};

}  // namespace flash