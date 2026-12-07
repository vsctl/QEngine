// CPU unit test of the looped-adapter state arithmetic ([loop 2c-5]): the indexer tail ring's position-indexed
// rollback (a verify forward's rejected rows, interleaved slots) and the owned-row mapping of the per-pass QSA
// host rows. Models the device arithmetic of src/flash/flash_kernels.cuh (own_row, k_idx_prep's ring + pooling)
// and src/flash/flash_seq.cu (kv_rows); the constants mirror src/flash/flash.h (its static_assert enforces the
// ring bound at compile time). No GPU.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

static int fails = 0;
#define EXPECT(c)                                                       \
    do {                                                                \
        if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); fails++; } \
    } while (0)

// constants mirrored from src/flash/flash.h (QE_Q35 dims; keep in sync)
constexpr int IDX_TAIL = 32, MAXP = 17;
constexpr int NKV = 2, HD = 256;

// own_row (k_qsa_prep / kv_rowp): the owned row of a position, -1 when the position owns none
static int own_row(int period, int own0, int own, int pos) {
    const int r = pos % period - own0;
    if (r < 0 || r >= own) return -1;
    return pos / period * own + r;
}
// kv_rows (flash_seq.cu): the owned rows of the positions [0, ntok)
static int kv_rows(int period, int own0, int own, int ntok) {
    if (ntok <= 0) return 0;
    const int full = ntok / period, rem = ntok % period - own0;
    return full * own + std::max(0, std::min(own, rem));
}

// a ring of the IDX_TAIL slots, each holding the stamp of the last position written to it: stamp(slot, pos) is
// unique per (slot, position), so a read that returns another stamp is a clobber
static int64_t stamp(int slot, int pos) { return (int64_t)slot * 1000000 + pos; }

struct Ring {
    std::vector<int64_t> v;
    Ring() : v(static_cast<size_t>(IDX_TAIL), -1) {}
    void write(int slot, int pos) { v[pos & (IDX_TAIL - 1)] = stamp(slot, pos); }
    // the pooling of k_idx_prep at a block-closing position: the last 4 raw keys, in order
    bool pool_ok(int slot, int pos) const {
        for (int i = 0; i < 4; i++)
            if (v[(pos - i) & (IDX_TAIL - 1)] != stamp(slot, pos - i)) return false;
        return true;
    }
};

// ---- 1. one sequence: decode steps and verify steps with rejections never clobber a pooled key
// (the ring must cover the pooling window plus a verify forward's rows: a rejected row's write lands at a slot
// no later pooling reads until the sequence's own next write replaces it — the offset of a clobbering pair is
// < MAXP + 4 < IDX_TAIL, so it can never be a multiple of the ring size)
static void test_verify_rollback() {
    Ring ring;
    int pos = 0;                       // the sequence's position (the accepted end)
    int bad = 0;
    for (int step = 0; step < 500; step++) {
        const bool verify = step % 7 == 6;
        const int rows = verify ? MAXP : 1;                 // a verify forward writes 1 + drafts (up to MAXP rows)
        const int acc = verify ? 1 + (step / 7 % 5) : 1;    // accepted rows (the rest are rejected drafts)
        for (int t = 0; t < rows; t++) {
            ring.write(0, pos + t);
            if (((pos + t) & 3) == 3 && !ring.pool_ok(0, pos + t)) bad++;  // a block closes inside the forward
        }
        pos += acc;
    }
    EXPECT(bad == 0);
}

// ---- 2. interleaved slots: a SHARED ring clobbers (the hazard the per-slot rings remove); per-slot rings do not.
// Two sequences step alternately (the server interleaves conversations; the step order is A write, A pool, B
// write). A clobber needs B's write before A's pool to land in A's window (the last 4 positions, mod IDX_TAIL)
// and be newer than A's write of that position: B's step-t-1 write is position pa_t-1+d, so the hazard is
// d in {-2, -1, 0} (B level with or 1..2 behind A; d = 1 is safe because A rewrites the slot in step t).
// Per-slot rings cannot clobber at any d.
static int interleave(int d, bool shared) {
    Ring ra, rb;  // shared: B writes ra too; per-slot: B writes rb
    int pa = 1000, pb = 1000 + d;
    int bad = 0;
    for (int step = 0; step < 400; step++) {
        ra.write(0, pa);
        if (((pa & 3) == 3) && !ra.pool_ok(0, pa)) bad++;
        (shared ? ra : rb).write(1, pb);
        pa++; pb++;
    }
    return bad;
}
static void test_interleaved() {
    for (int d = -5; d <= 5; d++) {
        const int dm = ((d % 32) + 32) % 32;
        const bool hazard = dm == 0 || dm >= IDX_TAIL - 2;  // d in {-2, -1, 0}: B level with or behind A
        EXPECT(interleave(d, false) == 0);                  // per-slot rings: never clobbered, any d
        EXPECT((interleave(d, true) > 0) == hazard);        // shared: clobbers exactly on the hazard offsets
    }
}

// ---- 3. the owned-row mapping: the positions [0, n) own exactly the rows [0, kv_rows(n)), and a verify
// overshoot [n, n + MAXP) maps to rows >= kv_rows(n) or none — a rejected draft never overwrites an accepted row
static void test_row_mapping() {
    const int period = 1536, own0 = 0, own = 512;  // the Plan defaults (flash.h)
    const std::vector<int> ns = {1, 100, 511, 512, 513, 1024, 1535, 1536, 1537, 2048, 4095, 4096, 10000, 65536};
    for (int n : ns) {
        const int rows = kv_rows(period, own0, own, n);
        std::vector<int> seen(rows, 0);
        for (int pos = 0; pos < n; pos++) {
            const int r = own_row(period, own0, own, pos);
            const int q = pos % period - own0;
            const bool owns = q >= 0 && q < own;  // only some positions own rows (the Plan's sparse scheme)
            EXPECT(owns == (r >= 0));
            if (r >= 0) { EXPECT(r < rows); seen[r]++; }
        }
        for (int r = 0; r < rows; r++) EXPECT(seen[r] == 1);  // the owned positions are a bijection onto [0, kv_rows(n))
        for (int t = 0; t < MAXP; t++) {  // the overshoot sits at or above the accepted end
            const int r = own_row(period, own0, own, n + t);
            EXPECT(r < 0 || r >= rows);
        }
        // kv_rows grows by exactly one row per owned position
        EXPECT(kv_rows(period, own0, own, n + 1) - rows == (own_row(period, own0, own, n) >= 0 ? 1 : 0));
    }
    // an own0 > 0 plan maps the same way (the region start shifts, the bijection holds)
    const int rows = kv_rows(1536, 100, 512, 3000);
    EXPECT(rows > 0 && rows <= 3000 / 1536 * 512 + 512);
}

// ---- 4. the per-row host layout the loop QSA rows allocate (alloc_state) and the kernels write: per row,
// NKV * kv_hb bytes of K + the same of V, and the scale arrays hold exactly the bytes k_qsa_prep writes into
// them (FP8: one float per (row, head); K4: eight fp16 group scales = four floats per (row, head))
static void test_row_layout() {
    const int rows = 262144;  // a full pool's rows
    auto k_b = [](int kv_hb) { return NKV * kv_hb; };            // K (or V) bytes per row
    auto sf_b = [](int kv_sf) { return (size_t)rows * NKV * 4 * kv_sf; };  // the alloc_state formula, bytes
    auto sf_w = [](int kv_sf) {                                   // the kernel's furthest scale write, bytes
        const size_t g = rows - 1;
        return kv_sf == 1 ? ((g * NKV + NKV - 1) + 1) * 4            // float at (g * NKV + kvh)
                          : ((g * NKV + NKV - 1) * 8 + 8) * 2;       // eight ushorts per (row, head)
    };
    EXPECT(2 * (k_b(HD) + NKV * 4) == 1040);      // FP8 row: K + V + their scales (the plan's ~1040 B / row)
    EXPECT(2 * (k_b(HD / 2) + NKV * 16) == 576);  // K4 row: nibbles + group scales
    EXPECT(sf_b(1) == sf_w(1));                   // the allocation covers exactly the FP8 writes
    EXPECT(sf_b(4) == sf_w(4));                   // ... and the K4 writes (the stray * 4 would over-allocate)
}

int main() {
    test_verify_rollback();
    test_interleaved();
    test_row_mapping();
    test_row_layout();
    if (fails) { fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    printf("loop_state_unit: ok\n");
    return 0;
}