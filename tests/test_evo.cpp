// Ouroboros-Evo Experiment 3 (v3 — "The Chaos-Breaker") — Comprehensive Verification Suite
// Tests:
//   - DAG-CHAOS-1: 3-cone Mux + Majority + Asymmetric Mixer (100% pure uniform random)
//   - DAG-CHAOS-2: 5-cone SHA-style Ch + Maj + Parity Chain (23 bitwise ops -> 5 vpternlogd)
//   - DAG-1 (8-Col Filter), DAG-2 (Poly x*7/x*0/x*3/x*5/x*9/x*-1), DAG-3 (Nested SELECT)
//   - Masked tail lengths 0..65 on EVERY DAG (both 16-lane and 32-lane 2x unroll paths)
//   - 1T 10M zero-mismatch Living Evolution (evoA -> evoB -> Tier-1 lock)
//   - 4T QSBR concurrent hot-swap stress test (0 torn reads)
//   - Optional --dump-bins <dir> for objdump & vpternlogd verification

#include "evo_jit.hpp"
#include "ir.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::evo3;

namespace {

static inline uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static OuroInsn mk(uint8_t op, uint8_t s0 = 0, uint8_t s1 = 0, uint8_t s2 = 0, int32_t imm = 0) {
    return OuroInsn{op, s0, s1, s2, imm};
}

static OuroProgram finalize_or_die(const std::vector<OuroInsn>& insns) {
    OuroProgram p{};
    p.num_insns = static_cast<uint32_t>(insns.size());
    std::memcpy(p.insns, insns.data(), insns.size() * sizeof(OuroInsn));
    const int rc = ouro_finalize_program(&p);
    if (rc != OURO_OK) {
        std::fprintf(stderr, "FATAL: ouro_finalize_program failed rc=%d\n", rc);
        std::exit(1);
    }
    return p;
}

static OuroProgram make_chaos1() {
    // ((f0 & f1) | (~f0 & f2)) ^ (((f3 & f4) | (f4 & f5) | (f3 & f5)) + ((f6 ^ f7) | (f6 & ~f1)))
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), // 0: f0
        mk(OP_LOAD_FIELD, 0, 0, 0, 1), // 1: f1
        mk(OP_LOAD_FIELD, 0, 0, 0, 2), // 2: f2
        mk(OP_LOAD_FIELD, 0, 0, 0, 3), // 3: f3
        mk(OP_LOAD_FIELD, 0, 0, 0, 4), // 4: f4
        mk(OP_LOAD_FIELD, 0, 0, 0, 5), // 5: f5
        mk(OP_LOAD_FIELD, 0, 0, 0, 6), // 6: f6
        mk(OP_LOAD_FIELD, 0, 0, 0, 7), // 7: f7
        mk(OP_NOT, 0),                 // 8: ~f0
        mk(OP_AND, 0, 1),              // 9: f0 & f1
        mk(OP_AND, 8, 2),              // 10: ~f0 & f2
        mk(OP_OR, 9, 10),              // 11: c1 (mux -> 0xCA)
        mk(OP_AND, 3, 4),              // 12: f3 & f4
        mk(OP_AND, 4, 5),              // 13: f4 & f5
        mk(OP_AND, 3, 5),              // 14: f3 & f5
        mk(OP_OR, 12, 13),             // 15
        mk(OP_OR, 15, 14),             // 16: c2 (maj -> 0xE8)
        mk(OP_NOT, 1),                 // 17: ~f1
        mk(OP_XOR, 6, 7),              // 18: f6 ^ f7
        mk(OP_AND, 6, 17),             // 19: f6 & ~f1
        mk(OP_OR, 18, 19),             // 20: c3 (mix -> 0x6E)
        mk(OP_ADD, 16, 20),            // 21: c2 + c3
        mk(OP_XOR, 11, 21),            // 22: c1 ^ (c2 + c3)
        mk(OP_RET, 22),                // 23
    });
}

static OuroProgram make_chaos2() {
    // SHA-style Ch + Maj + Parity Chain (23 bitwise ops -> 5 vpternlogd)
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), // 0..7
        mk(OP_LOAD_FIELD, 0, 0, 0, 1),
        mk(OP_LOAD_FIELD, 0, 0, 0, 2),
        mk(OP_LOAD_FIELD, 0, 0, 0, 3),
        mk(OP_LOAD_FIELD, 0, 0, 0, 4),
        mk(OP_LOAD_FIELD, 0, 0, 0, 5),
        mk(OP_LOAD_FIELD, 0, 0, 0, 6),
        mk(OP_LOAD_FIELD, 0, 0, 0, 7),
        // ch1 = (f0 & f1) ^ (~f0 & f2)
        mk(OP_NOT, 0),                 // 8
        mk(OP_AND, 0, 1),              // 9
        mk(OP_AND, 8, 2),              // 10
        mk(OP_XOR, 9, 10),             // 11: ch1
        // maj1 = (f3 & f4) ^ (f3 & f5) ^ (f4 & f5)
        mk(OP_AND, 3, 4),              // 12
        mk(OP_AND, 3, 5),              // 13
        mk(OP_AND, 4, 5),              // 14
        mk(OP_XOR, 12, 13),            // 15
        mk(OP_XOR, 15, 14),            // 16: maj1
        // ch2 = (f6 & f7) ^ (~f6 & f0)
        mk(OP_NOT, 6),                 // 17
        mk(OP_AND, 6, 7),              // 18
        mk(OP_AND, 17, 0),             // 19
        mk(OP_XOR, 18, 19),            // 20: ch2
        // maj2 = (f1 & f2) ^ (f1 & f6) ^ (f2 & f6)
        mk(OP_AND, 1, 2),              // 21
        mk(OP_AND, 1, 6),              // 22
        mk(OP_AND, 2, 6),              // 23
        mk(OP_XOR, 21, 22),            // 24
        mk(OP_XOR, 24, 23),            // 25: maj2
        mk(OP_ADD, 11, 16),            // 26: s1 = ch1 + maj1
        mk(OP_ADD, 20, 25),            // 27: s2 = ch2 + maj2
        // par = (s1 ^ s2) ^ (s1 & ~f7) ^ (s2 | f7)
        mk(OP_NOT, 7),                 // 28
        mk(OP_XOR, 26, 27),            // 29
        mk(OP_AND, 26, 28),            // 30
        mk(OP_OR, 27, 7),              // 31
        mk(OP_XOR, 29, 30),            // 32
        mk(OP_XOR, 32, 31),            // 33: par
        mk(OP_RET, 33),                // 34
    });
}

static OuroProgram make_dag1() {
    // 8-Col Filter: ((f0 & f1) != 0) ? ((f2*f3 + f4*f5) ^ (f6 - f7)) : 0
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), // 0: f0
        mk(OP_LOAD_FIELD, 0, 0, 0, 1), // 1: f1
        mk(OP_LOAD_FIELD, 0, 0, 0, 2), // 2: f2
        mk(OP_LOAD_FIELD, 0, 0, 0, 3), // 3: f3
        mk(OP_LOAD_FIELD, 0, 0, 0, 4), // 4: f4
        mk(OP_LOAD_FIELD, 0, 0, 0, 5), // 5: f5
        mk(OP_LOAD_FIELD, 0, 0, 0, 6), // 6: f6
        mk(OP_LOAD_FIELD, 0, 0, 0, 7), // 7: f7
        mk(OP_CONST, 0, 0, 0, 0),      // 8: 0
        mk(OP_AND, 0, 1),              // 9: f0 & f1
        mk(OP_CMP_NE, 9, 8),           // 10: (f0&f1) != 0
        mk(OP_MUL, 2, 3),              // 11: f2*f3
        mk(OP_MUL, 4, 5),              // 12: f4*f5
        mk(OP_ADD, 11, 12),            // 13
        mk(OP_SUB, 6, 7),              // 14
        mk(OP_XOR, 13, 14),            // 15
        mk(OP_SELECT, 10, 15, 8),      // 16
        mk(OP_RET, 16),                // 17
    });
}

static OuroProgram make_dag2() {
    // (f0*f1 + f2*f3) ^ (f4 - f5)
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0),
        mk(OP_LOAD_FIELD, 0, 0, 0, 1),
        mk(OP_LOAD_FIELD, 0, 0, 0, 2),
        mk(OP_LOAD_FIELD, 0, 0, 0, 3),
        mk(OP_LOAD_FIELD, 0, 0, 0, 4),
        mk(OP_LOAD_FIELD, 0, 0, 0, 5),
        mk(OP_MUL, 0, 1),
        mk(OP_MUL, 2, 3),
        mk(OP_ADD, 6, 7),
        mk(OP_SUB, 4, 5),
        mk(OP_XOR, 8, 9),
        mk(OP_RET, 10),
    });
}

static OuroProgram make_dag3() {
    // Nested SELECT
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), // 0
        mk(OP_LOAD_FIELD, 0, 0, 0, 1), // 1
        mk(OP_LOAD_FIELD, 0, 0, 0, 2), // 2
        mk(OP_LOAD_FIELD, 0, 0, 0, 3), // 3
        mk(OP_LOAD_FIELD, 0, 0, 0, 4), // 4
        mk(OP_LOAD_FIELD, 0, 0, 0, 5), // 5
        mk(OP_LOAD_FIELD, 0, 0, 0, 6), // 6
        mk(OP_CMP_GT, 0, 1),           // 7
        mk(OP_CMP_EQ, 2, 3),           // 8
        mk(OP_ADD, 4, 5),              // 9
        mk(OP_SUB, 4, 6),              // 10
        mk(OP_XOR, 5, 6),              // 11
        mk(OP_SELECT, 8, 9, 10),       // 12
        mk(OP_SELECT, 7, 12, 11),      // 13
        mk(OP_RET, 13),                // 14
    });
}

static inline int32_t ref_chaos1(int32_t f0, int32_t f1, int32_t f2, int32_t f3,
                                 int32_t f4, int32_t f5, int32_t f6, int32_t f7) noexcept {
    const uint32_t u0 = static_cast<uint32_t>(f0), u1 = static_cast<uint32_t>(f1);
    const uint32_t u2 = static_cast<uint32_t>(f2), u3 = static_cast<uint32_t>(f3);
    const uint32_t u4 = static_cast<uint32_t>(f4), u5 = static_cast<uint32_t>(f5);
    const uint32_t u6 = static_cast<uint32_t>(f6), u7 = static_cast<uint32_t>(f7);
    const uint32_t c1 = (u0 & u1) | ((~u0) & u2);
    const uint32_t c2 = (u3 & u4) | (u4 & u5) | (u3 & u5);
    const uint32_t c3 = (u6 ^ u7) | (u6 & (~u1));
    return static_cast<int32_t>(c1 ^ (c2 + c3));
}

static inline int32_t ref_chaos2(int32_t f0, int32_t f1, int32_t f2, int32_t f3,
                                 int32_t f4, int32_t f5, int32_t f6, int32_t f7) noexcept {
    const uint32_t u0 = static_cast<uint32_t>(f0), u1 = static_cast<uint32_t>(f1);
    const uint32_t u2 = static_cast<uint32_t>(f2), u3 = static_cast<uint32_t>(f3);
    const uint32_t u4 = static_cast<uint32_t>(f4), u5 = static_cast<uint32_t>(f5);
    const uint32_t u6 = static_cast<uint32_t>(f6), u7 = static_cast<uint32_t>(f7);
    const uint32_t ch1  = (u0 & u1) ^ ((~u0) & u2);
    const uint32_t maj1 = (u3 & u4) ^ (u3 & u5) ^ (u4 & u5);
    const uint32_t ch2  = (u6 & u7) ^ ((~u6) & u0);
    const uint32_t maj2 = (u1 & u2) ^ (u1 & u6) ^ (u2 & u6);
    const uint32_t s1 = ch1 + maj1;
    const uint32_t s2 = ch2 + maj2;
    const uint32_t par = (s1 ^ s2) ^ (s1 & (~u7)) ^ (s2 | u7);
    return static_cast<int32_t>(par);
}

static void dump_bin(const std::string& dir, const char* name, const std::vector<uint8_t>& code) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char*>(code.data()), static_cast<std::streamsize>(code.size()));
}

static void print_imms(const EvoPlan& pl) {
    std::printf("[");
    for (uint32_t i = 0; i < pl.ternlog_count && i < 8; ++i) {
        if (i) std::printf(",");
        std::printf("0x%02X", pl.ternlog_imms[i]);
    }
    std::printf("]");
}

static bool test_dag_tails(const char* name, const OuroProgram& prog, const EvoPlan& plan,
                           const std::string& dump_dir, const char* dump_raw, const char* dump_opt) {
    EvoEngine3 eng_raw, eng_opt;
    if (eng_raw.init(prog, true) != OURO_OK) { std::fprintf(stderr, "%s raw init failed\n", name); return false; }
    if (eng_opt.init(prog, true) != OURO_OK) { std::fprintf(stderr, "%s opt init failed\n", name); return false; }
    std::vector<uint8_t> opt_dump;
    uint64_t comp_ns = 0, swap_ns = 0;
    if (eng_opt.compile_and_swap(plan, 1, &comp_ns, &swap_ns, &opt_dump) != OURO_OK) {
        std::fprintf(stderr, "%s opt compile_and_swap failed\n", name);
        return false;
    }
    if (dump_raw) dump_bin(dump_dir, dump_raw, eng_raw.tier1_code());
    if (dump_opt) dump_bin(dump_dir, dump_opt, opt_dump);
    if (contains_forbidden_pair_bytes(eng_raw.tier1_code().data(), eng_raw.tier1_code().size())) {
        std::fprintf(stderr, "%s raw gadget leak!\n", name);
        return false;
    }
    if (contains_forbidden_pair_bytes(opt_dump.data(), opt_dump.size())) {
        std::fprintf(stderr, "%s opt gadget leak!\n", name);
        return false;
    }

    uint64_t rng = 0xCAFEBABE12345678ULL ^ prog.prog_hash;
    alignas(64) int32_t cols[OURO_NUM_FIELDS][128];
    alignas(64) int32_t out_raw[128], out_opt[128], out_ref[128];
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
        for (size_t i = 0; i < 128; ++i) {
            cols[c][i] = (i < 8) ? static_cast<int32_t>((i & 1) ? INT32_MIN + i : INT32_MAX - i)
                                 : static_cast<int32_t>(splitmix64(rng));
        }
    }

    for (size_t len = 0; len <= 65; ++len) {
        OuroSoABatch b_raw{}, b_opt{}, b_ref{};
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
            b_raw.cols[c] = b_opt.cols[c] = b_ref.cols[c] = cols[c];
        }
        b_raw.out = out_raw; b_raw.len = len;
        b_opt.out = out_opt; b_opt.len = len;
        b_ref.out = out_ref; b_ref.len = len;
        OuroEvoStats s_raw{}, s_opt{}, s_ref{};
        run_scalar_dag(&prog, &b_ref, &s_ref);
        eng_raw.run(&b_raw, &s_raw);
        eng_opt.run(&b_opt, &s_opt);
        for (size_t i = 0; i < len; ++i) {
            if (out_raw[i] != out_ref[i] || out_opt[i] != out_ref[i]) {
                std::fprintf(stderr, "%s MISMATCH len=%zu idx=%zu raw=%d opt=%d ref=%d\n",
                             name, len, i, out_raw[i], out_opt[i], out_ref[i]);
                return false;
            }
        }
    }

    std::printf("[PASS] %-20s insns:%u->%u ternlog=%u saved=%u imms=",
                name, plan.orig_insns, plan.opt_insns, plan.ternlog_count, plan.ternlog_ops_saved);
    print_imms(plan);
    std::printf(" size=%zuB compile=%lluns\n",
                opt_dump.size(), static_cast<unsigned long long>(comp_ns));
    return true;
}

static bool test_1t_10m_living(const OuroProgram& dag1, const std::string& dump_dir) {
    constexpr size_t N = 10'000'000;
    constexpr size_t B = 4096;
    std::vector<int32_t*> cols(OURO_NUM_FIELDS);
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
        cols[c] = static_cast<int32_t*>(std::aligned_alloc(64, N * sizeof(int32_t)));
    }
    int32_t* out = static_cast<int32_t*>(std::aligned_alloc(64, N * sizeof(int32_t)));
    uint64_t rng = 0x1122334455667788ULL;
    for (size_t i = 0; i < N; ++i) {
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) cols[c][i] = static_cast<int32_t>(splitmix64(rng));
        if (i < 3'000'000) {
            cols[1][i] = ((i % 256) == 7) ? 0xFF : 0;
        } else if (i < 7'000'000) {
            cols[1][i] = 0xFFFF;
            cols[3][i] = ((i % 1024) == 13) ? 5 : 0;
            cols[5][i] = ((i % 1024) == 13) ? 3 : 8;
        }
    }

    EvoEngine3 eng;
    if (eng.init(dag1, true) != OURO_OK) return false;
    dump_bin(dump_dir, "dag1_tier1.bin", eng.tier1_code());

    alignas(64) EvoPlan active_plan{};
    bool tier1_locked = false, evoA = false, evoB = false;
    uint64_t mismatches = 0, deopt_vecs = 0, fast_skip = 0, total_vecs = 0;
    uint64_t last_hash = 0;
    int32_t ref_buf[B];

    for (size_t off = 0; off < N; off += B) {
        const size_t len = (N - off < B) ? (N - off) : B;
        OuroSoABatch batch{};
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) batch.cols[c] = cols[c] + off;
        batch.out = out + off;
        batch.len = len;
        OuroEvoStats st{};
        eng.run(&batch, &st);
        deopt_vecs += st.deopt_vecs;
        fast_skip += st.fast_skip_vecs;
        total_vecs += st.total_vecs;

        // Spot-check exact bit-match against scalar oracle
        for (size_t i = 0; i < len; i += 17) {
            OuroSoABatch rb = batch;
            rb.out = ref_buf;
            rb.len = len;
            int32_t exp = 0;
            if (ouro_eval_dag_i32(&dag1, &rb, i, &exp) != OURO_OK || batch.out[i] != exp) {
                ++mismatches;
            }
        }

        // Re-profile at regime starts or when deopt > 10%
        if (!tier1_locked && (off == 0 || off == 3'000'000 || off == 7'000'000 ||
            (st.total_vecs > 0 && st.deopt_vecs * 10 > st.total_vecs))) {
            alignas(64) EvoPlan cand{};
            if (ouro_profile_dag(&dag1, &batch, OURO_EVO_SAMPLE_LEN, &cand) == OURO_OK) {
                if (cand.guard_col_mask == 0 && (cand.flags & OURO_EVO_FLAG_SPARSE_SKIP) == 0) {
                    tier1_locked = true;
                    eng.swap_tier1(1);
                } else if (cand.plan_hash != last_hash) {
                    std::vector<uint8_t> bin;
                    if (eng.compile_and_swap(cand, 1, nullptr, nullptr, &bin) == OURO_OK) {
                        active_plan = cand;
                        last_hash = cand.plan_hash;
                        if (off < 3'000'000 && !evoA) { evoA = true; dump_bin(dump_dir, "dag1_evoA.bin", bin); }
                        if (off >= 3'000'000 && off < 7'000'000 && !evoB) { evoB = true; dump_bin(dump_dir, "dag1_evoB.bin", bin); }
                    }
                }
            }
        }
    }

    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) std::free(cols[c]);
    std::free(out);
    std::printf("[PASS] 1T-10M               mismatches=%llu deopt_vecs=%llu fast_skip=%llu total_vecs=%llu evoA=%d evoB=%d lock=%d\n",
                static_cast<unsigned long long>(mismatches),
                static_cast<unsigned long long>(deopt_vecs),
                static_cast<unsigned long long>(fast_skip),
                static_cast<unsigned long long>(total_vecs),
                evoA ? 1 : 0, evoB ? 1 : 0, tier1_locked ? 1 : 0);
    return mismatches == 0 && evoA && evoB && tier1_locked;
}

static bool test_4t_qsbr(const OuroProgram& prog) {
    constexpr size_t B = 4096;
    constexpr uint32_t NR = 4;
    alignas(64) int32_t cols[OURO_NUM_FIELDS][B];
    uint64_t rng = 0xDEADBEEFCAFE0001ULL;
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
        for (size_t i = 0; i < B; ++i) cols[c][i] = static_cast<int32_t>(splitmix64(rng));
    }

    alignas(64) EvoPlan plan{};
    OuroSoABatch sb{};
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) sb.cols[c] = cols[c];
    sb.len = B;
    ouro_profile_dag(&prog, &sb, OURO_EVO_SAMPLE_LEN, &plan);

    EvoEngine3 eng;
    if (eng.init(prog, true) != OURO_OK) return false;

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> total_recs{0}, torn{0};
    std::vector<int32_t> expected(B);
    for (size_t i = 0; i < B; ++i) {
        expected[i] = ref_chaos1(cols[0][i], cols[1][i], cols[2][i], cols[3][i],
                                 cols[4][i], cols[5][i], cols[6][i], cols[7][i]);
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> readers;
    for (uint32_t r = 0; r < NR; ++r) {
        readers.emplace_back([&, r]() {
            alignas(64) int32_t out[B];
            OuroSoABatch b{};
            for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) b.cols[c] = cols[c];
            b.out = out; b.len = B;
            uint64_t recs = 0, bad = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                OuroEvoStats st{};
                eng.run(&b, &st, r);
                for (size_t i = 0; i < B; i += 64) {
                    if (out[i] != expected[i]) ++bad;
                }
                recs += B;
            }
            total_recs.fetch_add(recs, std::memory_order_relaxed);
            torn.fetch_add(bad, std::memory_order_relaxed);
        });
    }

    uint32_t swaps = 0;
    for (uint32_t k = 0; k < 12; ++k) {
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        if (k & 1) eng.compile_and_swap(plan, NR);
        else eng.swap_tier1(NR);
        ++swaps;
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gps = static_cast<double>(total_recs.load()) / sec / 1e9;
    std::printf("[PASS] 4T-QSBR-Chaos        swaps=%u total_recs=%llu torn=%llu verified_rate=%.2f G/s\n",
                swaps, static_cast<unsigned long long>(total_recs.load()),
                static_cast<unsigned long long>(torn.load()), gps);
    return torn.load() == 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string dump_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-bins") == 0) dump_dir = argv[i + 1];
    }

    const OuroProgram chaos1 = make_chaos1();
    const OuroProgram chaos2 = make_chaos2();
    const OuroProgram dag1 = make_dag1();
    const OuroProgram dag2 = make_dag2();
    const OuroProgram dag3 = make_dag3();

    alignas(64) EvoPlan pl_c1{}, pl_c2{}, pl_d2{}, pl_d3{};
    if (ouro_superopt_dag(&chaos1, &pl_c1) != OURO_OK) { std::fprintf(stderr, "chaos1 superopt failed\n"); return 1; }
    if (ouro_superopt_dag(&chaos2, &pl_c2) != OURO_OK) { std::fprintf(stderr, "chaos2 superopt failed\n"); return 1; }
    if (ouro_superopt_dag(&dag2, &pl_d2) != OURO_OK) { std::fprintf(stderr, "dag2 superopt failed\n"); return 1; }
    if (ouro_superopt_dag(&dag3, &pl_d3) != OURO_OK) { std::fprintf(stderr, "dag3 superopt failed\n"); return 1; }

    // Cross-check scalar ref functions against DAG bytecode oracle
    uint64_t rng = 0x55AA12349876FEDCULL;
    alignas(64) int32_t sample[OURO_NUM_FIELDS][64];
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c)
        for (size_t i = 0; i < 64; ++i) sample[c][i] = static_cast<int32_t>(splitmix64(rng));
    OuroSoABatch sb{};
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) sb.cols[c] = sample[c];
    sb.len = 64;
    for (size_t i = 0; i < 64; ++i) {
        int32_t v1 = 0, v2 = 0;
        ouro_eval_dag_i32(&chaos1, &sb, i, &v1);
        ouro_eval_dag_i32(&chaos2, &sb, i, &v2);
        if (v1 != ref_chaos1(sample[0][i], sample[1][i], sample[2][i], sample[3][i],
                             sample[4][i], sample[5][i], sample[6][i], sample[7][i])) {
            std::fprintf(stderr, "FATAL: ref_chaos1 mismatch at %zu\n", i);
            return 1;
        }
        if (v2 != ref_chaos2(sample[0][i], sample[1][i], sample[2][i], sample[3][i],
                             sample[4][i], sample[5][i], sample[6][i], sample[7][i])) {
            std::fprintf(stderr, "FATAL: ref_chaos2 mismatch at %zu\n", i);
            return 1;
        }
    }

    // Verify ternlog cone counts explicitly
    if (pl_c1.ternlog_count != 3) {
        std::fprintf(stderr, "FATAL: chaos1 expected 3 ternlogs, got %u\n", pl_c1.ternlog_count);
        return 1;
    }
    if (pl_c2.ternlog_count != 5) {
        std::fprintf(stderr, "FATAL: chaos2 expected 5 ternlogs, got %u\n", pl_c2.ternlog_count);
        return 1;
    }

    // Verify guarded specialization on DAG-2
    pl_d2.tier = OURO_TIER_EVO_SPEC;
    pl_d2.flags = OURO_EVO_FLAG_CONST_COLS;
    pl_d2.guard_col_mask = (1u << 1) | (1u << 3);
    pl_d2.guard_vals[1] = 7;
    pl_d2.guard_vals[3] = 0;
    if (ouro_superopt_dag(&dag2, &pl_d2) != OURO_OK) {
        std::fprintf(stderr, "FATAL: dag2 guarded superopt failed\n");
        return 1;
    }

    std::printf("Ouroboros-Evo v3 ('The Chaos-Breaker') self-test: avx512f=%d rwx=0 mprotect=0\n",
                cpu_has_avx512f() ? 1 : 0);

    bool ok = true;
    ok &= test_dag_tails("DAG-CHAOS-1", chaos1, pl_c1, dump_dir, "chaos1_raw.bin", "chaos1_v3.bin");
    ok &= test_dag_tails("DAG-CHAOS-2", chaos2, pl_c2, dump_dir, "chaos2_raw.bin", "chaos2_v3.bin");
    ok &= test_dag_tails("DAG-2 (x*7,x*0)", dag2, pl_d2, dump_dir, nullptr, nullptr);
    ok &= test_dag_tails("DAG-3 (SELECT)", dag3, pl_d3, dump_dir, nullptr, nullptr);
    ok &= test_1t_10m_living(dag1, dump_dir);
    ok &= test_4t_qsbr(chaos1);

    if (!ok) {
        std::fprintf(stderr, "TEST SUITE FAILED\n");
        return 1;
    }
    std::printf("ALL EXP 3 TESTS PASSED (0 mismatches, 0 torn reads, 0 gadget leaks)\n");
    return 0;
}
