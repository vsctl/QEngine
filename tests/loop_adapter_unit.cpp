// CPU unit test of the looped-adapter parse (src/flash/loop_adapter.cpp): the synthetic file covers
// the load-time folds (norm += 1, gate = sigmoid, B *= 0.25, cd_omega clamp), the geometry checks and
// the error paths, all without a GPU. With LOOP_ADAPTER_FILE set, the real Strata add-on is parsed
// too (shape/range validation only; the file is cited in loop_adapter.hpp, never vendored here). ctest
#include "flash/loop_adapter.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

static int fails = 0;
#define EXPECT(c)                                                       \
    do {                                                                \
        if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } \
    } while (0)

using flash::LoopAdapterFile;
using flash::parse_loop_adapter;

// ---- synthetic file writer

struct ST {
    std::string name;
    std::string dtype = "BF16";
    std::vector<long long> shape;
    std::vector<uint16_t> bf;  // little-endian bf16 payloads
};

static uint16_t f32_to_bf16(float v) {
    uint32_t w;
    std::memcpy(&w, &v, 4);
    return static_cast<uint16_t>(w >> 16);  // truncation: the test values are exactly bf16-representable
}

// fill(n, base)[i] = base + (i % 7) - 0.75  (exactly bf16-representable)
static std::vector<uint16_t> fill(size_t n, float base) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; i++) v[i] = f32_to_bf16(base + (float)(int)(i % 7) - 0.75f);
    return v;
}
static float fill_at(float base, size_t i) { return base + (float)(int)(i % 7) - 0.75f; }

struct Writer {
    std::map<std::string, ST> tensors;  // map: stable header order
    std::map<std::string, std::string> meta;

    void add(const std::string& name, std::vector<long long> shape, std::vector<uint16_t> bf) {
        ST t;
        t.name = name;
        t.shape = std::move(shape);
        t.bf = std::move(bf);
        tensors[name] = std::move(t);
    }
    size_t nelem(const ST& t) const {
        size_t n = 1;
        for (long long d : t.shape) n *= (size_t)d;
        return n;
    }
    void write(const std::string& path) const {
        std::vector<std::pair<size_t, size_t>> offs;
        size_t off = 0;
        for (auto& [name, t] : tensors) {
            size_t n = nelem(t) * (t.dtype == "BF16" ? 2 : 4);
            offs.push_back({off, off + n});
            off += n;
        }
        std::string out = "{";
        auto it = tensors.begin();
        size_t oi = 0;
        for (; it != tensors.end(); ++it, ++oi) {
            const ST& t = it->second;
            out += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
            for (size_t i = 0; i < t.shape.size(); i++) out += (i ? "," : "") + std::to_string(t.shape[i]);
            out += "],\"data_offsets\":[" + std::to_string(offs[oi].first) + "," + std::to_string(offs[oi].second) + "]},";
        }
        out += "\"__metadata__\":{";  // read by loop_adapter.cpp's read_metadata
        bool first = true;
        for (auto& [k, v] : meta) { out += first ? "" : ","; out += "\"" + k + "\":\"" + v + "\""; first = false; }
        out += "}}";
        while ((out.size() + 8) % 8) out += ' ';
        uint64_t hn = out.size();
        std::vector<char> data(off);
        oi = 0;
        for (auto& [name, t] : tensors) {
            std::memcpy(data.data() + offs[oi].first, t.bf.data(), t.bf.size() * 2);
            oi++;
        }
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) { perror("open"); exit(2); }
        if (::write(fd, &hn, 8) != 8 || ::write(fd, out.data(), (ssize_t)hn) != (ssize_t)hn ||
            ::write(fd, data.data(), (ssize_t)off) != (ssize_t)off) { perror("write"); exit(2); }
        ::close(fd);
    }
};

// the synthetic model: D=32, hc=2 (hd=64), 8 layers, core 2..5, coda 6..7
static const int kD = 32, kHc = 2, kHd = kD * kHc, kNL = 8, kCS = 2, kCE = 6, kCN = 2, kRM = 8, kR = 4;

static Writer make_ok() {
    Writer w;
    w.meta = {{"format", "strata_dual_coda_loop_v1"}, {"core_layers", "2..5"}, {"coda_layers", "6..7"}};
    for (int il = kCS; il < kCE; il++) {
        std::string p = "mixers." + std::to_string(il) + ".";
        w.add(p + "norm.weight", {kHd}, fill(kHd, 0.5f));
        w.add(p + "mix_a.weight", {kRM, kHd}, fill((size_t)kRM * kHd, 0.25f));
        w.add(p + "mix_b.weight", {kHd, kRM}, fill((size_t)kHd * kRM, 0.125f));
        w.add(p + "gate.weight", {kHc, kD}, std::vector<uint16_t>(kHd, 0));  // sigmoid(0) = 0.5 exactly
    }
    for (int p = 1; p <= 2; p++)
        for (int il = kCS; il < kCE; il++)
            for (const char* kind : {"attn", "mlp"}) {
                std::string b = "core_lora.pass_" + std::to_string(p) + "." + std::to_string(il) + "." + kind;
                w.add(b + "_a.weight", {kR, kD}, fill((size_t)kR * kD, 0.5f));
                w.add(b + "_b.weight", {kD, kR}, fill((size_t)kD * kR, 2.0f));  // folded: 2.0 * 0.25 = 0.5
            }
    for (int il = kCE; il < kCE + kCN; il++)
        for (const char* kind : {"attn", "mlp"}) {
            std::string b = "coda_lora.universal." + std::to_string(il) + "." + kind;
            w.add(b + "_a.weight", {kR, kD}, fill((size_t)kR * kD, 0.5f));
            w.add(b + "_b.weight", {kD, kR}, fill((size_t)kD * kR, 2.0f));
        }
    w.add("meta.cd_omega", {3}, {f32_to_bf16(0.5f), f32_to_bf16(-0.3f), f32_to_bf16(1.7f)});
    return w;
}

static std::vector<std::string> g_tmpfiles;  // namespace scope: destroyed after the atexit handler below runs
static void rm_tmpfiles() {  // (atexit: the synthetic files never stay in the working dir, failure or not)
    for (const std::string& p : g_tmpfiles) ::remove(p.c_str());
}

static std::string tmpfile(const char* tag) {
    std::string path = std::string("qe_loop_") + tag + "_XXXXXX";
    std::vector<char> buf(path.begin(), path.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd < 0) { perror("mkstemp"); exit(2); }
    ::close(fd);
    g_tmpfiles.push_back(std::string(buf.data()));
    return std::string(buf.data());
}

static bool parse_ok(const std::string& path, int passes, LoopAdapterFile& out, std::string& err) {
    return parse_loop_adapter(path, "universal", passes, kD, kHc, kNL, out, err);
}

int main() {
    std::atexit(rm_tmpfiles);
    // ---- bf16 -> fp32 (bit shift; exact values only)
    {
        uint16_t src[] = {0x3F80, 0xC000, 0x0000, 0x4000};  // bf16 of 1.0, -2.0, 0, 2.0
        float dst[4];
        flash::bf16_to_f32(src, dst, 4);
        EXPECT(dst[0] == 1.0f);
        EXPECT(dst[1] == -2.0f);
        EXPECT(dst[2] == 0.0f);
        EXPECT(dst[3] == 2.0f);
    }

    const std::string ok_path = tmpfile("ok");
    make_ok().write(ok_path);

    // ---- happy path: T=2, folds and geometry
    {
        LoopAdapterFile f;
        std::string err;
        EXPECT(parse_ok(ok_path, 2, f, err));
        EXPECT(err.empty());
        EXPECT(f.passes == 2 && f.D == kD && f.hc == kHc && f.n_layers == kNL);
        EXPECT(f.core_start == kCS && f.core_end == kCE && f.coda_n == kCN && f.coda == "universal");
        EXPECT(f.rank_mix == kRM);
        EXPECT(f.mix.size() == 4);
        EXPECT(f.core.size() == (size_t)(2 - 1) * 4 * 2);   // (passes-1) * core_len * 2 kinds
        EXPECT(f.coda_lora.size() == (size_t)kCN * 2);
        EXPECT(!f.summary.empty());
        // folds: norm += 1, gate = sigmoid, B *= 0.25, cd_omega clamped to [0,1]
        const flash::LoopMixer& m = f.mix[0];
        EXPECT(m.norm1[0] == fill_at(0.5f, 0) + 1.0f);
        EXPECT(m.norm1[3] == fill_at(0.5f, 3) + 1.0f);
        EXPECT(m.gate[0] == 0.5f);                          // sigmoid(0)
        EXPECT(f.core[0].b[0] == fill_at(2.0f, 0) * 0.25f);
        EXPECT(f.core[0].a[0] == fill_at(0.5f, 0));
        EXPECT(f.core[0].in == kD && f.core[0].out == kD && f.core[0].rank == kR);
        EXPECT(f.cd_omega.size() == 3);
        EXPECT(f.cd_omega[0] == 0.5f && f.cd_omega[1] == 0.0f && f.cd_omega[2] == 1.0f);
        EXPECT(!f.bypass_effort_off);  // the synthetic file does not carry the key
    }

    // ---- bypass_effort_off from metadata ("true" / "1"; absent: false)
    {
        Writer w = make_ok();
        w.meta["bypass_effort_off"] = "true";
        std::string path = tmpfile("bypass");
        w.write(path);
        LoopAdapterFile f;
        std::string err;
        EXPECT(parse_ok(path, 2, f, err));
        EXPECT(f.bypass_effort_off);
        Writer w2 = make_ok();
        w2.meta["bypass_effort_off"] = "1";
        std::string path2 = tmpfile("bypass1");
        w2.write(path2);
        LoopAdapterFile f2;
        EXPECT(parse_ok(path2, 2, f2, err));
        EXPECT(f2.bypass_effort_off);
    }

    // ---- the loop config key: pack / unkey round-trip, distinctness, tags
    {
        int p, th;
        float om;
        flash::loop_unkey(-1, p, om, th);
        EXPECT(p == 1 && om == -1.f && th == 1);  // no adapter: the stock computation
        const long long k1 = flash::loop_pack_key(2, 0.5f, 1);
        const long long k2 = flash::loop_pack_key(2, 0.5f, 0);
        const long long k3 = flash::loop_pack_key(3, -1.f, 1);
        const long long k4 = flash::loop_pack_key(2, 0.0f, 1);
        EXPECT(k1 != k2 && k1 != k3 && k1 != k4 && k2 != k3);
        EXPECT(k1 > 0 && k2 > 0 && k3 > 0 && k4 > 0);  // never the -1 sentinel
        flash::loop_unkey(k1, p, om, th);
        EXPECT(p == 2 && th == 1 && om == 0.5f);
        flash::loop_unkey(k2, p, om, th);
        EXPECT(p == 2 && th == 0 && om == 0.5f);
        flash::loop_unkey(k3, p, om, th);
        EXPECT(p == 3 && th == 1 && om == -1.f);
        flash::loop_unkey(k4, p, om, th);
        EXPECT(p == 2 && th == 1 && om == 0.0f);
        EXPECT(flash::loop_key_tag(-1).empty());
        EXPECT(!flash::loop_key_tag(k1).empty());
        EXPECT(flash::loop_key_tag(k1) == flash::loop_key_tag(k1));
        EXPECT(flash::loop_key_tag(k1) != flash::loop_key_tag(k2));
    }

    // ---- [loop 2c-4] loop_graph_key: the looped graph cache's key — every part the capture bakes changes it
    {
        const long long d0 = flash::loop_graph_key(0, false, false, 1, 0, 2, -1.f, 1);
        EXPECT(d0 > 0);  // never the -1 sentinel family
        EXPECT(d0 == flash::loop_graph_key(0, false, false, 1, 0, 2, -2.5f, 1));  // any omega < 0: the file's default
        EXPECT(d0 != flash::loop_graph_key(0, false, false, 1, 0, 3, -1.f, 1));  // T
        EXPECT(d0 != flash::loop_graph_key(0, false, false, 1, 0, 2, 0.5f, 1));  // omega
        EXPECT(d0 != flash::loop_graph_key(0, false, false, 1, 0, 2, -1.f, 2));  // think-id count
        EXPECT(d0 != flash::loop_graph_key(0, false, false, 2, 0, 2, -1.f, 1));  // rows
        EXPECT(d0 != flash::loop_graph_key(0, true, false, 1, 0, 2, -1.f, 1));   // sampling
        EXPECT(d0 != flash::loop_graph_key(0, false, true, 1, 0, 2, -1.f, 1));   // selection
        EXPECT(d0 != flash::loop_graph_key(1, false, false, 1, 0, 2, -1.f, 1));  // family: spec
        EXPECT(d0 != flash::loop_graph_key(2, false, false, 1, 1, 2, -1.f, 1));  // family: spec-dfl, extra
        // the spec / dfl extra parts (lookup; mode + kd) stay apart too
        EXPECT(flash::loop_graph_key(1, false, false, 3, 1, 2, -1.f, 1) != flash::loop_graph_key(1, false, false, 3, 0, 2, -1.f, 1));
        EXPECT(flash::loop_graph_key(2, false, false, 5, (1 << 7) | 4, 2, -1.f, 1) != flash::loop_graph_key(2, false, false, 5, 4, 2, -1.f, 1));
        // every key of the space stays a positive long long (the graph caches key on it)
        for (int fam = 0; fam < 3; fam++)
            for (int T = 2; T <= 3; T++)
                for (int n = 1; n <= 64; n++)
                    EXPECT(flash::loop_graph_key(fam, n & 1, (n >> 1) & 1, n % 33, (n >> 3) & 0xff, T, (n % 3) ? 0.25f * n : -1.f, n) > 0);
    }

    // ---- T=3 parses the same file (it carries pass_1 and pass_2)
    {
        LoopAdapterFile f;
        std::string err;
        EXPECT(parse_ok(ok_path, 3, f, err));
        EXPECT(f.passes == 3);
        EXPECT(f.core.size() == (size_t)(3 - 1) * 4 * 2);
    }

    // ---- error paths
    auto run = [&](const char* tag, std::function<void(Writer&)> mut, int passes, const char* coda, int nl) {
        Writer w = make_ok();
        mut(w);
        std::string path = tmpfile(tag);
        w.write(path);
        LoopAdapterFile f;
        std::string err;
        bool ok = parse_loop_adapter(path, coda, passes, kD, kHc, nl, f, err);
        EXPECT(!ok);
        EXPECT(!err.empty());
        fprintf(stderr, "  %s -> %s\n", tag, err.c_str());
    };
    run("passes1", [](Writer&) {}, 1, "universal", kNL);
    run("passes4", [](Writer&) {}, 4, "universal", kNL);
    run("codabad", [](Writer&) {}, 2, "foo", kNL);
    run("fmtbad", [](Writer& w) { w.meta["format"] = "something_else"; }, 2, "universal", kNL);
    run("fmtmissing", [](Writer& w) { w.meta.erase("format"); }, 2, "universal", kNL);
    run("notadjacent", [](Writer& w) { w.meta["coda_layers"] = "7..8"; }, 2, "universal", kNL);
    run("nolayers", [](Writer& w) { w.meta.erase("core_layers"); }, 2, "universal", kNL);
    run("dimfit", [](Writer&) {}, 2, "universal", kNL - 1);  // core_end + coda_n != n_layers
    run("missing", [](Writer& w) { w.tensors.erase("mixers.3.gate.weight"); }, 2, "universal", kNL);
    run("dtype", [](Writer& w) { w.tensors["mixers.2.norm.weight"].dtype = "F32"; }, 2, "universal", kNL);
    run("mixshape", [](Writer& w) {
        w.tensors["mixers.4.mix_a.weight"].shape = {kRM, kHd + 1};
        w.tensors["mixers.4.mix_a.weight"].bf.resize((size_t)kRM * (kHd + 1));
    }, 2, "universal", kNL);
    run("rankbig", [](Writer& w) {
        w.tensors["mixers.5.mix_a.weight"].shape = {200, kHd};
        w.tensors["mixers.5.mix_a.weight"].bf.resize((size_t)200 * kHd);
        w.tensors["mixers.5.mix_b.weight"].shape = {kHd, 200};
        w.tensors["mixers.5.mix_b.weight"].bf.resize((size_t)kHd * 200);
    }, 2, "universal", kNL);
    run("loraout", [](Writer& w) {
        w.tensors["core_lora.pass_1.2.attn_b.weight"].shape = {kD + 1, kR};
        w.tensors["core_lora.pass_1.2.attn_b.weight"].bf.resize((size_t)(kD + 1) * kR);
    }, 2, "universal", kNL);
    run("omega_short", [](Writer& w) {
        w.tensors["meta.cd_omega"].shape = {1};
        w.tensors["meta.cd_omega"].bf.resize(1);
    }, 2, "universal", kNL);

    // ---- the real Strata add-on (optional; LOOP_ADAPTER_FILE=/path/to/Qwen4-35B-A3B-Loop.safetensors)
    if (const char* real = std::getenv("LOOP_ADAPTER_FILE"); real && *real) {
        LoopAdapterFile f;
        std::string err;
        // the engine's build dims (src/flash/flash.h QE_Q35): D=2048, hc=4, 40 layers
        bool ok = parse_loop_adapter(real, "universal", 2, 2048, 4, 40, f, err);
        EXPECT(ok);
        if (ok) {
            EXPECT(f.core_start == 12 && f.core_end == 28 && f.coda_n == 12);
            EXPECT(f.rank_mix == 56);
            EXPECT(f.mix.size() == 16);
            EXPECT(f.core.size() == (size_t)16 * 2);
            EXPECT(f.coda_lora.size() == (size_t)12 * 2);
            EXPECT(f.cd_omega.size() >= 12);
            for (float v : f.cd_omega) EXPECT(v >= 0.0f && v <= 1.0f);
            EXPECT(f.bypass_effort_off);  // the file's metadata: a thinking-off request bypasses the loop
            fprintf(stderr, "  real file: %s\n", f.summary.c_str());
        } else {
            fprintf(stderr, "  real file FAILED: %s\n", err.c_str());
        }
    } else {
        fprintf(stderr, "LOOP_ADAPTER_FILE not set: real-file parse skipped\n");
    }

    if (fails) { fprintf(stderr, "loop_adapter_unit: %d FAILURES\n", fails); return 1; }
    printf("loop_adapter_unit: OK\n");
    return 0;
}