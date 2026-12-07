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
//   - the flags are a device kernel (k_loop_flags, phase 2c) instead of Strata's host-side set_flags +
//     sync: graph-capturable, and it sees the verify steps' device-side draft tokens too.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace flash {

constexpr int kLoopMaxRank = 128;     // Strata's kMaxRank: mixer and LoRA rank cap
constexpr float kLoopLoraScale = 0.25f;  // Strata's kLoraScale: y += 0.25 * B (A x)

// ---- the loop config key (prefix reuse; the steer_key pattern of flash_capi.cpp): the effective config of a
// conversation's next start, packed into a long long. -1: no adapter loaded (every conversation shares). Bypass
// (passes 1) is the stock computation, so its omega and the coda gate take fixed values: every bypass shares.
// Layout: [62:60] passes (1..7), [59] thinking gate, [31:0] the omega float's bits (0xffffffff: the file default).
inline long long loop_pack_key(int passes, float omega, int thinking) {
    uint32_t ob = 0xffffffffu;
    if (omega >= 0.f) memcpy(&ob, &omega, 4);
    return ((long long)(passes & 7) << 60) | ((long long)(thinking & 1) << 59) | (long long)ob;
}
inline void loop_unkey(long long k, int& passes, float& omega, int& thinking) {
    if (k < 0) {
        passes = 1;
        omega = -1.f;
        thinking = 1;
        return;
    }
    passes = (int)((k >> 60) & 7);
    thinking = (int)((k >> 59) & 1);
    const uint32_t ob = (uint32_t)(k & 0xffffffffu);
    float om = 0.f;
    memcpy(&om, &ob, 4);
    omega = ob == 0xffffffffu ? -1.f : om;
}
// the key as the disk cache's file tag (Meta.steer carries it after the steering id; "": no adapter, as before)
inline std::string loop_key_tag(long long k) {
    if (k < 0) return "";
    int p = 0, th = 0;
    float om = 0.f;
    loop_unkey(k, p, om, th);
    uint32_t ob = 0;
    if (om >= 0.f) memcpy(&ob, &om, 4);
    char b[64];
    std::snprintf(b, sizeof b, "|loop:%d:%08x:%d", p, ob, th);
    return b;
}

// [loop 2c-4] the looped CUDA graph's key: the family + the standard shape parts + the loop config the capture
// bakes — T (the trunk's host-side pass loop), omega (k_scale_flag's kernel argument; < 0: the file's per-layer
// meta.cd_omega, packed as 0xffffffff like loop_pack_key) and nthink (k_loop_flags' kernel argument). The think
// ids themselves are device state (loop_think_d_'s contents follow the bind), so they need no key part; their
// count is baked and does. Families: 0 decode (rows = m, extra unused), 1 spec (rows = k, extra = lookup),
// 2 spec-dfl (rows = kv, extra = (mode << 7) | kd). Layout: [31:0] omega bits, [38:32] nthink, [41:39] T,
// [49:42] extra, [55:50] rows, [56] sel_on, [57] sampling, [59:58] family. Always >= 0.
inline long long loop_graph_key(int family, bool sampling, bool sel_on, int rows, int extra, int T, float omega, int nthink) {
    uint32_t ob = 0xffffffffu;
    if (omega >= 0.f) memcpy(&ob, &omega, 4);
    return ((long long)(uint32_t)ob) |
           ((long long)(nthink & 0x7f) << 32) |
           ((long long)(T & 7) << 39) |
           ((long long)(extra & 0xff) << 42) |
           ((long long)(rows & 63) << 50) |
           ((long long)(sel_on ? 1 : 0) << 56) |
           ((long long)(sampling ? 1 : 0) << 57) |
           ((long long)(family & 3) << 58);
}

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
    bool bypass_effort_off = false;  // metadata: a request with thinking off bypasses the whole loop (the server
                                     // maps it to passes 1, as Strata's host does; qe_loop_info reports it)
    std::string summary;
};

// Parse + validate one adapter file. D / hc / n_layers are the engine's build dims; the file's
// geometry must fit them. err gets the first failure. On success the host buffers can be dropped
// after LoopAdapter::load has uploaded them (~294 MiB fp32 for T = 2).
bool parse_loop_adapter(const std::string& path, const std::string& coda, int passes,
                        int D, int hc, int n_layers, LoopAdapterFile& out, std::string& err);

}  // namespace flash