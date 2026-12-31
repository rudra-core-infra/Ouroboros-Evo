// Ouroboros-Evo v1.0.0 — Interactive Expression Superoptimizer & EVEX JIT CLI
// Usage: ./build/ouro_cli --expr "<C-style expr over f0..f7>" [--dump-hex] [--bench]

#include "evo_jit.hpp"
#include "expr_dsl.hpp"
#include "ir.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --expr \"<expression>\" [--dump-hex] [--bench]\n"
        "Supported tokens: f0..f7, int32/0x hex, ~ - +, * + - << >> > == != & ^ |, ?: , (...)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    const char* expr = nullptr;
    bool dump_hex = false;
    bool do_bench = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expr") == 0 && i + 1 < argc) {
            expr = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-hex") == 0) {
            dump_hex = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!expr) {
        print_usage(argv[0]);
        return 1;
    }

    const auto parsed = dsl::parse_expr(expr);
    if (!parsed.ok) {
        std::fprintf(stderr, "Parse error at byte %zu: %s\n", parsed.error_pos, parsed.error.c_str());
        return 2;
    }

    constexpr size_t VERIFY_N = 4096;
    std::array<std::vector<int32_t>, OURO_NUM_FIELDS> cols;
    std::vector<int32_t> out(VERIFY_N, 0);
    uint64_t rng = 0x4F55524F434C4931ULL;
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
        cols[c].resize(VERIFY_N);
        for (size_t i = 0; i < VERIFY_N; ++i) {
            cols[c][i] = static_cast<int32_t>(splitmix64(rng));
        }
    }

    OuroSoABatch batch{};
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) batch.cols[c] = cols[c].data();
    batch.out = out.data();
    batch.len = VERIFY_N;

    alignas(64) EvoPlan plan{};
    const int prc = ouro_profile_dag(&parsed.prog, &batch, OURO_EVO_SAMPLE_LEN, &plan);
    if (prc != OURO_OK) {
        std::fprintf(stderr, "FATAL: ouro_profile_dag failed rc=%d\n", prc);
        return 3;
    }

    EvoEngine3 eng;
    const int irc = eng.init(parsed.prog, true);
    if (irc != OURO_OK) {
        std::fprintf(stderr, "FATAL: engine init failed rc=%d\n", irc);
        return 4;
    }

    uint64_t compile_ns = 0;
    uint64_t swap_ns = 0;
    std::vector<uint8_t> code;
    const int crc = eng.compile_and_swap(plan, 1, &compile_ns, &swap_ns, &code);
    if (crc != OURO_OK) {
        std::fprintf(stderr, "FATAL: compile_and_swap failed rc=%d\n", crc);
        return 5;
    }
    if (code.empty() && eng.backend() == OURO_BACKEND_AVX512) {
        code = eng.tier1_code();
    }

    OuroEvoStats stats{};
    eng.run(&batch, &stats);

    uint64_t mismatches = 0;
    for (size_t i = 0; i < VERIFY_N; ++i) {
        int32_t exp = 0;
        const int erc = ouro_eval_dag_i32(&parsed.prog, &batch, i, &exp);
        if (erc != OURO_OK || out[i] != exp) ++mismatches;
    }

    const bool gadget_free = code.empty() ? true : !contains_forbidden_pair_bytes(code.data(), code.size());

    std::printf("Ouroboros-Evo v1.0.0 CLI\n");
    std::printf("  expression    : %s\n", expr);
    std::printf("  backend       : %s\n", eng.backend() == OURO_BACKEND_AVX512 ? "AVX-512F EVEX (memfd dual-map)" : "Portable Scalar Fallback");
    std::printf("  seals         : 0x%x\n", eng.seals());
    std::printf("  dag insns     : %u -> %u\n", plan.orig_insns, plan.opt_insns);
    std::printf("  vpternlogd    : %u (ops collapsed: %u)", plan.ternlog_count, plan.ternlog_ops_saved);
    if (plan.ternlog_count > 0) {
        std::printf(" [");
        const uint32_t shown = std::min<uint32_t>(plan.ternlog_count, 8u);
        for (uint32_t i = 0; i < shown; ++i) {
            std::printf("%s0x%02X", i ? ", " : "", plan.ternlog_imms[i]);
        }
        if (plan.ternlog_count > 8u) std::printf(", ...");
        std::printf("]");
    }
    std::printf("\n");
    std::printf("  code size     : %zu bytes\n", code.size());
    std::printf("  compile time  : %llu ns (swap: %llu ns)\n",
                static_cast<unsigned long long>(compile_ns),
                static_cast<unsigned long long>(swap_ns));
    std::printf("  gadget scan   : %s (0F05/CD80/0F34/0F0B/FFE0)\n", gadget_free ? "PASS (0 leaks)" : "FAIL");
    std::printf("  oracle check  : %s (%zu/%zu bit-exact)\n",
                mismatches == 0 ? "PASS" : "FAIL", VERIFY_N - mismatches, VERIFY_N);

    if (dump_hex && !code.empty()) {
        std::printf("  machine code  :\n");
        for (size_t i = 0; i < code.size(); i += 16) {
            std::printf("    %04zx: ", i);
            const size_t n = std::min<size_t>(16, code.size() - i);
            for (size_t j = 0; j < n; ++j) std::printf("%02x ", code[i + j]);
            std::printf("\n");
        }
    }

    if (do_bench) {
        constexpr size_t SLAB = 65536;
        constexpr size_t ITERS = 306; // ~20.05M records (L3-resident)
        std::array<int32_t*, OURO_NUM_FIELDS> bcols{};
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
            bcols[c] = static_cast<int32_t*>(std::aligned_alloc(64, SLAB * sizeof(int32_t)));
            for (size_t i = 0; i < SLAB; ++i) bcols[c][i] = static_cast<int32_t>(splitmix64(rng));
        }
        int32_t* bout = static_cast<int32_t*>(std::aligned_alloc(64, SLAB * sizeof(int32_t)));
        OuroSoABatch bb{};
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) bb.cols[c] = bcols[c];
        bb.out = bout;
        bb.len = SLAB;

        OuroEvoStats bst{};
        for (size_t w = 0; w < 16; ++w) eng.run(&bb, &bst);

        std::array<double, 5> samples{};
        volatile int32_t sink = 0;
        for (size_t r = 0; r < 5; ++r) {
            const uint64_t t0 = EvoEngine3::now_ns();
            for (size_t it = 0; it < ITERS; ++it) {
                eng.run(&bb, &bst);
            }
            const uint64_t t1 = EvoEngine3::now_ns();
            sink = sink ^ bout[r * 17];
            samples[r] = static_cast<double>(t1 - t0) / static_cast<double>(SLAB * ITERS);
        }
        std::sort(samples.begin(), samples.end());
        const double ns_per_rec = samples[2];
        const double gevals = (ns_per_rec > 0.0) ? (1.0 / ns_per_rec) : 0.0;
        std::printf("  L3 benchmark  : %.3f ns/rec (%.2f Gevals/s, 64K slab x %zu iters, median of 5)\n",
                    ns_per_rec, gevals, ITERS);

        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) std::free(bcols[c]);
        std::free(bout);
    }

    return (mismatches == 0 && gadget_free) ? 0 : 6;
}
