// Looped Qwen4-35B-A3B adapter — CPU-side parse. See loop_adapter.hpp for the provenance of the
// port (Strata engine/src/q4lite/q4_loop.cu @ origin/main 209be8e61) and of the weights.
//
// Mirrors Strata's load() validation and folds exactly; the only structural change is that the
// parse is plain C++ (QEngine's SafeTensors mmap + json header reader) so tests/loop_adapter_unit.cpp
// covers it without a GPU, and the device side (loop_adapter.cu) only uploads.
#include "loop_adapter.hpp"

#include "../json.h"
#include "../safetensors.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace flash {
namespace {

// The safetensors header's __metadata__ (SafeTensors indexes tensors only and skips it)
bool read_metadata(const std::string& path, std::map<std::string, std::string>& meta, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop: cannot open " + path; return false; }
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) { err = "loop: bad safetensors header length"; return false; }
    std::string h(static_cast<size_t>(n), '\0');
    f.read(&h[0], static_cast<std::streamsize>(n));
    if (!f) { err = "loop: truncated header"; return false; }
    Json j;
    try {
        j = Json::parse(h);
    } catch (const std::exception& e) {
        err = std::string("loop: header parse: ") + e.what();
        return false;
    }
    if (!j.has("__metadata__")) return true;  // a missing format then fails the check below, as in Strata
    const Json& m = j["__metadata__"];
    for (const auto& kv : m.obj)
        if (kv.second.type == Json::Str) meta[kv.first] = kv.second.str;
    return true;
}

// One tensor: BF16 of the expected element count, upcast to fp32 (Strata's get())
bool get_tensor(SafeTensors& st, const std::string& name, std::vector<float>& out,
                std::vector<long long>* shape, std::string& err) {
    if (!st.has(name)) { err = "loop: missing tensor " + name; return false; }
    const TensorInfo& t = st.get(name);
    size_t n = 1;
    for (long long d : t.shape) n *= static_cast<size_t>(d);
    if (t.dtype != "BF16" || t.nbytes != n * 2) { err = "loop: tensor " + name + " is not BF16 of the expected size"; return false; }
    out.resize(n);
    bf16_to_f32(reinterpret_cast<const uint16_t*>(t.data), out.data(), n);
    if (shape) *shape = t.shape;
    return true;
}

}  // namespace

void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t w = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(&dst[i], &w, 4);
    }
}

bool parse_loop_adapter(const std::string& path, const std::string& coda, int passes,
                        int D, int hc, int n_layers, LoopAdapterFile& out, std::string& err) {
    out = LoopAdapterFile();
    if (passes < 2 || passes > 3) { err = "loop: passes must be 2 or 3 (the file holds core_lora.pass_1 and pass_2)"; return false; }
    if (coda != "universal" && coda != "compact") { err = "loop: coda must be universal or compact"; return false; }
    if (D <= 0 || hc <= 0 || n_layers <= 0) { err = "loop: engine dims must be positive"; return false; }
    std::map<std::string, std::string> meta;
    if (!read_metadata(path, meta, err)) return false;
    auto mit = meta.find("format");
    if (mit == meta.end() || mit->second != "strata_dual_coda_loop_v1") { err = "loop: " + path + " is not a strata_dual_coda_loop_v1 file"; return false; }
    int c0 = 0, c1 = 0, d0 = 0, d1 = 0;
    auto cit = meta.find("core_layers");
    auto dit = meta.find("coda_layers");
    if (cit == meta.end() || dit == meta.end()
        || std::sscanf(cit->second.c_str(), "%d..%d", &c0, &c1) != 2
        || std::sscanf(dit->second.c_str(), "%d..%d", &d0, &d1) != 2
        || d0 != c1 + 1) {
        err = "loop: the file's core_layers / coda_layers are missing or not adjacent";
        return false;
    }
    out.passes = passes;
    out.D = D;
    out.hc = hc;
    out.n_layers = n_layers;
    out.core_start = c0;
    out.core_end = c1 + 1;  // exclusive, as Strata's core_end_
    out.coda_n = d1 - d0 + 1;
    out.coda = coda;
    auto bit = meta.find("bypass_effort_off");
    out.bypass_effort_off = bit != meta.end() && (bit->second == "true" || bit->second == "1");
    if (out.core_start < 0 || out.core_end + out.coda_n != n_layers) {
        err = "loop: the file's layer ranges do not fit this model's " + std::to_string(n_layers) + " layers";
        return false;
    }

    SafeTensors st;
    try {
        st.open(path);
    } catch (const std::exception& e) {
        err = std::string("loop: ") + e.what();
        return false;
    }

    const int hd = hc * D;
    const int core_len = out.core_end - out.core_start;
    out.mix.resize(static_cast<size_t>(core_len));
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(out.core_start + i) + ".";
        LoopMixer& m = out.mix[static_cast<size_t>(i)];
        std::vector<long long> sa;
        if (!get_tensor(st, p + "norm.weight", m.norm1, nullptr, err)
            || !get_tensor(st, p + "mix_a.weight", m.a, &sa, err)
            || !get_tensor(st, p + "mix_b.weight", m.b, nullptr, err)
            || !get_tensor(st, p + "gate.weight", m.gate, nullptr, err)) return false;
        if (static_cast<int>(m.norm1.size()) != hd || sa.size() != 2 || sa[1] != hd
            || static_cast<int>(m.gate.size()) != hd) {
            err = "loop: mixer shape mismatch at layer " + std::to_string(out.core_start + i);
            return false;
        }
        out.rank_mix = static_cast<int>(sa[0]);
        if (out.rank_mix <= 0 || out.rank_mix > kLoopMaxRank) { err = "loop: mixer rank out of range"; return false; }
        if (static_cast<int>(m.b.size()) != hd * out.rank_mix) { err = "loop: mixer mix_b shape mismatch at layer " + std::to_string(out.core_start + i); return false; }
        for (float& v : m.norm1) v += 1.0f;                        // rms_norm_f32(delta, 1 + norm)
        for (float& v : m.gate) v = 1.0f / (1.0f + std::exp(-v));  // g = sigmoid(gate)
    }
    auto pair = [&](const std::string& base, LoopLora& dst) -> bool {
        std::vector<long long> sa, sb;
        if (!get_tensor(st, base + "_a.weight", dst.a, &sa, err) || !get_tensor(st, base + "_b.weight", dst.b, &sb, err)) return false;
        if (sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] <= 0 || sa[0] > kLoopMaxRank || sa[1] != D || sb[0] != D) {
            err = "loop: bad LoRA shapes for " + base;
            return false;
        }
        for (float& v : dst.b) v *= kLoopLoraScale;
        dst.in = static_cast<int>(sa[1]);
        dst.out = static_cast<int>(sb[0]);
        dst.rank = static_cast<int>(sa[0]);
        return true;
    };
    const char* kinds[2] = {"attn", "mlp"};
    out.core.resize(static_cast<size_t>(passes - 1) * core_len * 2);
    for (int p = 1; p < passes; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k)
                if (!pair("core_lora.pass_" + std::to_string(p) + "." + std::to_string(out.core_start + i) + "." + kinds[k],
                          out.core[static_cast<size_t>((p - 1) * core_len + i) * 2 + k])) return false;
    out.coda_lora.resize(static_cast<size_t>(out.coda_n) * 2);
    for (int j = 0; j < out.coda_n; ++j)
        for (int k = 0; k < 2; ++k)
            if (!pair("coda_lora." + coda + "." + std::to_string(out.core_end + j) + "." + kinds[k],
                      out.coda_lora[static_cast<size_t>(j) * 2 + k])) return false;
    if (!get_tensor(st, "meta.cd_omega", out.cd_omega, nullptr, err)) return false;
    if (static_cast<int>(out.cd_omega.size()) < out.coda_n) { err = "loop: meta.cd_omega is shorter than the coda"; return false; }
    for (float& v : out.cd_omega) v = std::min(1.0f, std::max(0.0f, v));

    char b[200];
    std::snprintf(b, sizeof b, "loop T=%d core=[%d,%d) coda=%d (%s) mixer rank %d, %zu LoRA pairs",
                  passes, out.core_start, out.core_end, out.coda_n, coda.c_str(), out.rank_mix,
                  out.core.size() / 2 + out.coda_lora.size() / 2);
    out.summary = b;
    return true;
}

}  // namespace flash