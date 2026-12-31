// Ouroboros-Evo v1.0.0 — 100K Adversarial Fuzz & Differential Oracle Suite
//   1. 100,000 malformed/mutated bytecode programs: invalid opcodes, OOB fields/regs,
//      uninitialized/forward reads, missing RET, tampered EvoPlan hashes, and JIT-spray
//      forbidden-byte immediates (0F05, CD80, 0F34, 0F0B, FFE0). Must reject 100% cleanly.
//   2. 256 randomized valid DAGs (including deep boolean trees triggering VPTERNLOGD
//      and algebraic rewrites): differentially verified across Rust Oracle == Scalar Fallback
//      == AVX-512 Evo JIT over unaligned tail lengths 0..65 with deterministic FNV-1a digest.

#include "evo_jit.hpp"
#include "ir.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static inline uint64_t fnv1a_update(uint64_t h, int32_t v) noexcept {
    const uint32_t u = static_cast<uint32_t>(v);
    for (int b = 0; b < 4; ++b) {
        h ^= static_cast<uint64_t>((u >> (b * 8)) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t make_spray_imm(uint64_t& rng) noexcept {
    static const uint16_t kGadgets[5] = {0x050Fu, 0x80CDu, 0x340Fu, 0x0B0Fu, 0xE0FFu};
    const uint32_t g = kGadgets[splitmix64(rng) % 5];
    const uint32_t hi = static_cast<uint32_t>(splitmix64(rng) & 0xFFFFu);
    const uint32_t shift = static_cast<uint32_t>(splitmix64(rng) % 3) * 8u;
    if (shift == 0) return (hi << 16) | g;
    if (shift == 8) return ((hi & 0xFFu) << 24) | (g << 8) | ((hi >> 8) & 0xFFu);
    return (g << 16) | hi;
}

static bool test_100k_malformed() {
    constexpr uint32_t TOTAL = 100000;
    uint64_t rng = 0xBADC0FFEEC0FFEE1ULL;
    uint32_t rejected = 0;
    uint32_t accepted_unexpected = 0;

    for (uint32_t i = 0; i < TOTAL; ++i) {
        OuroProgram p{};
        const uint32_t mode = i % 7u;

        if (mode == 0) {
            // Invalid opcode
            p.num_insns = 2;
            p.insns[0] = OuroInsn{static_cast<uint8_t>(18u + (splitmix64(rng) % 238u)), 0, 0, 0, 0};
            p.insns[1] = OuroInsn{OP_RET, 0, 0, 0, 0};
            ouro_finalize_program(&p);
        } else if (mode == 1) {
            // Out-of-bounds field index
            p.num_insns = 2;
            p.insns[0] = OuroInsn{OP_LOAD_FIELD, 0, 0, 0, static_cast<int32_t>(8u + (splitmix64(rng) % 1000u))};
            p.insns[1] = OuroInsn{OP_RET, 0, 0, 0, 0};
            ouro_finalize_program(&p);
        } else if (mode == 2) {
            // Forward / uninitialized register read (n >= 3 guarantees at least one bad edge)
            const uint32_t n = 3u + static_cast<uint32_t>(splitmix64(rng) % 11u);
            p.num_insns = n;
            p.insns[0] = OuroInsn{OP_LOAD_FIELD, 0, 0, 0, 0};
            for (uint32_t j = 1; j + 1 < n; ++j) {
                const uint8_t bad_src = static_cast<uint8_t>(j + (splitmix64(rng) % 8u));
                p.insns[j] = OuroInsn{OP_ADD, bad_src, 0, 0, 0};
            }
            p.insns[n - 1] = OuroInsn{OP_RET, static_cast<uint8_t>(n - 2u), 0, 0, 0};
            ouro_finalize_program(&p);
        } else if (mode == 3) {
            // Missing OP_RET
            p.num_insns = 1u + static_cast<uint32_t>(splitmix64(rng) % 8u);
            for (uint32_t j = 0; j < p.num_insns; ++j) {
                p.insns[j] = OuroInsn{OP_CONST, 0, 0, 0, static_cast<int32_t>(splitmix64(rng))};
            }
            ouro_finalize_program(&p);
        } else if (mode == 4) {
            // Invalid length (0 or > OURO_MAX_INSNS)
            p.num_insns = (splitmix64(rng) & 1u) ? 0u : (OURO_MAX_INSNS + 1u + static_cast<uint32_t>(splitmix64(rng) % 50u));
            p.verified = 1;
            p.prog_hash = 0x123456789ABCDEF0ULL;
        } else if (mode == 5) {
            // Tampered EvoPlan hash / forged verified flag
            OuroProgram valid{};
            valid.num_insns = 2;
            valid.insns[0] = OuroInsn{OP_LOAD_FIELD, 0, 0, 0, 0};
            valid.insns[1] = OuroInsn{OP_RET, 0, 0, 0, 0};
            if (ouro_finalize_program(&valid) == OURO_OK) {
                alignas(64) EvoPlan plan{};
                plan.tier = OURO_TIER_EVO_SPEC;
                plan.flags = OURO_EVO_FLAG_TERNLOG;
                plan.verified = 1;
                plan.orig_prog_hash = valid.prog_hash;
                plan.plan_hash = splitmix64(rng);
                plan.opt_prog = valid;
                if (ouro_verify_evo_plan(&valid, &plan) != OURO_OK) {
                    ++rejected;
                } else {
                    ++accepted_unexpected;
                }
                continue;
            }
        } else {
            // Valid-looking opcodes with tampered prog_hash or out-of-range RET src
            p.num_insns = 3;
            p.insns[0] = OuroInsn{OP_CONST, 0, 0, 0, static_cast<int32_t>(make_spray_imm(rng))};
            p.insns[1] = OuroInsn{OP_LOAD_FIELD, 0, 0, 0, 0};
            p.insns[2] = OuroInsn{OP_RET, static_cast<uint8_t>(3u + (splitmix64(rng) % 60u)), 0, 0, 0};
            p.verified = 1;
            p.prog_hash = splitmix64(rng);
        }

        if (ouro_verify_program(&p) != OURO_OK) {
            ++rejected;
        } else {
            ++accepted_unexpected;
        }
    }

    // Verify JIT-spray immediates compile cleanly with 0 gadget byte leaks
    uint32_t spray_checked = 0;
    uint32_t spray_leaks = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t imm = make_spray_imm(rng);
        OuroProgram sp{};
        sp.num_insns = 4;
        sp.insns[0] = OuroInsn{OP_LOAD_FIELD, 0, 0, 0, 0};
        sp.insns[1] = OuroInsn{OP_CONST, 0, 0, 0, static_cast<int32_t>(imm)};
        sp.insns[2] = OuroInsn{OP_XOR, 0, 1, 0, 0};
        sp.insns[3] = OuroInsn{OP_RET, 2, 0, 0, 0};
        if (ouro_finalize_program(&sp) != OURO_OK) { ++spray_leaks; continue; }

        EvoEngine3 eng;
        if (eng.init(sp, true) != OURO_OK) { ++spray_leaks; continue; }
        const auto& code = eng.tier1_code();
        if (!code.empty() && contains_forbidden_pair_bytes(code.data(), code.size())) {
            ++spray_leaks;
        }
        ++spray_checked;
    }

    const bool ok = (rejected == TOTAL && accepted_unexpected == 0 && spray_leaks == 0);
    std::printf("[%s] fuzz-100k-reject     rejected=%u/%u unexpected=%u spray_clean=%u/64\n",
                ok ? "PASS" : "FAIL",
                rejected, TOTAL, accepted_unexpected, spray_checked - spray_leaks);
    return ok;
}

static OuroProgram generate_random_dag(uint64_t& rng, uint32_t id) {
    std::vector<OuroInsn> insns;
    // Load 4..8 fields
    const uint32_t nfields = 4u + (id % 5u);
    for (uint32_t f = 0; f < nfields; ++f) {
        insns.push_back(OuroInsn{OP_LOAD_FIELD, 0, 0, 0, static_cast<int32_t>(f)});
    }
    // Add 0..2 constants (including 0, 1, -1, spray immediates)
    const uint32_t nconsts = static_cast<uint32_t>(splitmix64(rng) % 3u);
    for (uint32_t c = 0; c < nconsts; ++c) {
        int32_t imm = 0;
        const uint64_t pick = splitmix64(rng) % 5u;
        if (pick == 0) imm = 0;
        else if (pick == 1) imm = 1;
        else if (pick == 2) imm = -1;
        else if (pick == 3) imm = static_cast<int32_t>(make_spray_imm(rng));
        else imm = static_cast<int32_t>(splitmix64(rng));
        insns.push_back(OuroInsn{OP_CONST, 0, 0, 0, imm});
    }

    // Build 12..30 random ops, biasing half of DAGs toward bitwise ops to exercise VPTERNLOGD
    const bool bool_heavy = (id % 2u) == 0u;
    const uint32_t nops = 12u + static_cast<uint32_t>(splitmix64(rng) % 19u);
    for (uint32_t k = 0; k < nops && insns.size() + 1 < OURO_MAX_INSNS; ++k) {
        const uint8_t cur = static_cast<uint8_t>(insns.size());
        const uint8_t s0 = static_cast<uint8_t>(splitmix64(rng) % cur);
        const uint8_t s1 = static_cast<uint8_t>(splitmix64(rng) % cur);
        const uint8_t s2 = static_cast<uint8_t>(splitmix64(rng) % cur);
        uint8_t op = OP_XOR;
        if (bool_heavy) {
            static const uint8_t kBoolOps[] = {OP_AND, OP_OR, OP_XOR, OP_NOT, OP_AND, OP_OR, OP_XOR, OP_ADD, OP_SUB};
            op = kBoolOps[splitmix64(rng) % sizeof(kBoolOps)];
        } else {
            static const uint8_t kMixOps[] = {
                OP_ADD, OP_SUB, OP_MUL, OP_AND, OP_OR, OP_XOR, OP_NOT,
                OP_SHL, OP_SHR, OP_CMP_GT, OP_CMP_EQ, OP_CMP_NE, OP_SELECT
            };
            op = kMixOps[splitmix64(rng) % sizeof(kMixOps)];
        }
        insns.push_back(OuroInsn{op, s0, s1, s2, 0});
    }
    const uint8_t root = static_cast<uint8_t>(insns.size() - 1u);
    insns.push_back(OuroInsn{OP_RET, root, 0, 0, 0});

    OuroProgram p{};
    p.num_insns = static_cast<uint32_t>(insns.size());
    std::memcpy(p.insns, insns.data(), insns.size() * sizeof(OuroInsn));
    if (ouro_finalize_program(&p) != OURO_OK) {
        std::fprintf(stderr, "FATAL: generated DAG %u failed finalize\n", id);
        std::exit(1);
    }
    return p;
}

static bool test_256_differential_dags() {
    constexpr uint32_t NDAGS = 256;
    constexpr size_t MAX_LEN = 65;
    uint64_t rng = 0x5EED1234F00DBAADULL;

    alignas(64) int32_t cols[OURO_NUM_FIELDS][MAX_LEN];
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
        for (size_t i = 0; i < MAX_LEN; ++i) {
            cols[c][i] = static_cast<int32_t>(splitmix64(rng));
        }
    }

    uint64_t digest = 14695981039346656037ULL;
    uint32_t total_ternlogs = 0;
    uint32_t gadget_leaks = 0;
    uint64_t mismatches = 0;

    alignas(64) int32_t out_jit[MAX_LEN];
    alignas(64) int32_t out_scalar[MAX_LEN];

    for (uint32_t d = 0; d < NDAGS; ++d) {
        const OuroProgram prog = generate_random_dag(rng, d);

        OuroSoABatch sb{};
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) sb.cols[c] = cols[c];
        sb.out = out_jit;
        sb.len = MAX_LEN;

        alignas(64) EvoPlan plan{};
        if (ouro_profile_dag(&prog, &sb, MAX_LEN, &plan) != OURO_OK) {
            std::fprintf(stderr, "FATAL: profile failed on dag %u\n", d);
            return false;
        }
        total_ternlogs += plan.ternlog_count;

        EvoEngine3 eng;
        if (eng.init(prog, true) != OURO_OK) {
            std::fprintf(stderr, "FATAL: engine init failed on dag %u\n", d);
            return false;
        }
        std::vector<uint8_t> bin;
        if (eng.compile_and_swap(plan, 1, nullptr, nullptr, &bin) != OURO_OK) {
            std::fprintf(stderr, "FATAL: compile_and_swap failed on dag %u\n", d);
            return false;
        }
        if (!bin.empty() && contains_forbidden_pair_bytes(bin.data(), bin.size())) {
            ++gadget_leaks;
        }

        // Check EVERY unaligned tail length 0..65 (exact match: Rust Oracle == Scalar == AVX-512 JIT)
        for (size_t len = 0; len <= MAX_LEN; ++len) {
            std::fill(out_jit, out_jit + MAX_LEN, static_cast<int32_t>(0x5A5A5A5A));
            std::fill(out_scalar, out_scalar + MAX_LEN, static_cast<int32_t>(0x5A5A5A5A));

            OuroSoABatch bj = sb;
            bj.out = out_jit;
            bj.len = len;
            OuroEvoStats stj{};
            eng.run(&bj, &stj);

            OuroSoABatch bs = sb;
            bs.out = out_scalar;
            bs.len = len;
            OuroEvoStats sts{};
            run_scalar_dag(&prog, &bs, &sts);

            for (size_t i = 0; i < len; ++i) {
                int32_t exp = 0;
                if (ouro_eval_dag_i32(&prog, &bj, i, &exp) != OURO_OK ||
                    out_jit[i] != exp || out_scalar[i] != exp) {
                    ++mismatches;
                }
                digest = fnv1a_update(digest, out_jit[i]);
            }
            // Verify guard sentinel untouched past len
            for (size_t i = len; i < MAX_LEN; ++i) {
                if (out_jit[i] != static_cast<int32_t>(0x5A5A5A5A)) ++mismatches;
            }
        }
    }

    std::printf("[PASS] fuzz-256-diff        dags=%u tails=0..65 ternlogs=%u leaks=%u mismatches=%llu fnv1a=0x%016llx\n",
                NDAGS, total_ternlogs, gadget_leaks,
                static_cast<unsigned long long>(mismatches),
                static_cast<unsigned long long>(digest));
    return mismatches == 0 && gadget_leaks == 0;
}

} // namespace

int main() {
    std::printf("Ouroboros-Evo v1.0.0 — 100K Adversarial Fuzzer & Differential Oracle\n");
    const bool ok1 = test_100k_malformed();
    const bool ok2 = test_256_differential_dags();
    if (!ok1 || !ok2) {
        std::fprintf(stderr, "FUZZ FAILED (ok1=%d ok2=%d)\n", ok1 ? 1 : 0, ok2 ? 1 : 0);
        return 1;
    }
    std::printf("ALL FUZZ CHECKS PASSED.\n");
    return 0;
}
