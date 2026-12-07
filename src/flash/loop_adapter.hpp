#pragma once
// Looped Qwen4-35B-A3B adapter — CPU-side file parse (no CUDA; the device side is
// loop_adapter.cuh/.cu). Ported from Strata.
//
// Source of the port: Strata engine/src/q4lite/q4_loop.{cu,hpp}
//   (https://github.com/Niko1221/Strata, origin/main @ 209be8e61; Strata engine code is MIT).
// Adapter weights (NOT redistributed here — point --loop-adapter at the file):
//   https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/main/Qwen4-35B-A3B-Loop.safetensors
//   (Apache-2.0, sha256 072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2)
// The weights were trained by Strata's owner (trainer 03_train_dual_coda_loop.py,
// forward_looped; not public). Recurrent-core lineage: jasontitus/loopedqwen (MIT);
// the Flash-Next looped integration: alesha-pro. Credits as in Strata's
// docs/LOOPED_ADAPTER.md.
//
// Math contract (Strata's q4_loop.hpp): pass 0 runs the stock layers 0..core_end; the anchor is
// the residual entering the core, m_prev the residual after the core's last layer; extra passes
// p = 1..T-1 re-run the core layers from the anchor with the mixer delta + the per-pass LoRA;
// the coda runs once with the cd_omega-gated LoRA from the first </think> on.
//
// Differences from Strata's file (all host-side; the device math is faithful):
//   - the parse is split out (loop_adapter.cpp) and uses QEngine's SafeTensors + json readers;
//   - the load-time folds (norm += 1, gate = sigmoid, B *= 0.25, cd_omega clamp) happen at parse,
//     so they are CPU-unit-testable (tests/loop_adapter_unit.cpp) and the device side only uploads;
//   - set_flags keeps Strata's host sync for parity; the CUDA-graph path replaces it (phase 2).
#include <cstdint>
#include <string>
#include <vector>

namespace flash {

constexpr int kLoopMaxRank = 128;     // Strata's kMaxRank: mixer and LoRA rank cap
constexpr float kLoopLoraScale = 0.25f;  // Strata's kLoraScale: y += 0.25 * B (A x)

// bf16 -> fp32 by bit shift (the adapter's tensors are BF16; the kernels are fp32)
void bf16_to_f32(const uint16_t* src, float* dst, size_t n);

struct LoopMixer {
    std::vector<float> norm1;  // [hd] = norm + 1.0 (folded at parse: rms over (m_prev - h) with (1 + norm))
    std::vector<float> a;      // [rank_mix, hd]
    std::vector<float> b;      // [hd, rank_mix]
    std::vector<float> gate;   // [hc, hd] = sigmoid(gate_raw) (folded at parse)
};

struct LoopLora {
    std::vector<float> a;  // [rank, in]
    std::vector<float> b;  // [out, rank] = B * 0.25 (folded at parse)
    int in = 0, out = 0, rank = 0;
};

struct LoopAdapterFile {
    int passes = 0;      // T (2 or 3; the file holds core_lora.pass_1 and pass_2)
    int D = 0, hc = 0;   // the engine's build dims (validated against the file)
    int n_layers = 0;
    int core_start = 0;  // from metadata core_layers "c0..c1"
    int core_end = 0;    // c1 + 1 (exclusive)
    int coda_n = 0;      // coda_layers span
    std::string coda;    // "universal" | "compact"
    int rank_mix = 0;
    std::vector<LoopMixer> mix;             // [core layer]
    std::vector<LoopLora> core;             // [(pass-1) * core_len + il] * 2 + kind (0 attn, 1 mlp)
    std::vector<LoopLora> coda_lora;        // [coda layer] * 2 + kind
    std::vector<float> cd_omega;            // per coda layer, clamped to [0, 1]
    std::string summary;
};

// Parse + validate one adapter file. D / hc / n_layers are the engine's build dims; the file's
// geometry must fit them. err gets the first failure. On success the host buffers can be dropped
// after LoopAdapter::load has uploaded them (~294 MiB fp32 for T = 2).
bool parse_loop_adapter(const std::string& path, const std::string& coda, int passes,
                        int D, int hc, int n_layers, LoopAdapterFile& out, std::string& err);

}  // namespace flash