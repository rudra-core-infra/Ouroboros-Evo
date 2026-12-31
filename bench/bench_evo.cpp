// Ouroboros-Evo v1.0.0 — Dual Roofline Benchmark Suite
//
// Part A — L3-Resident Roofline (64K slab x 306 iters = ~20.05M total recs, warmup + median of 5):
//   1T & 4T across Sparse R1, Shock R2, Chaos R3, DAG-CHAOS-2 (5 vpternlogd)
//
// Part B — 720 MB DDR5 DRAM Roofline (20M unique recs, warmup + median of 5):
//   1T & 4T across DAG-CHAOS-1, DAG-CHAOS-2, Sparse R1, Shock R2, Chaos R3
//
// Outputs Markdown tables to stdout and structured JSON to bench_results.json.

#include "evo_jit.hpp"
#include "ir.h"

#include <algorithm>
#include <array>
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

static volatile uint64_t g_sink = 0;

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
    if (ouro_finalize_program(&p) != OURO_OK) std::exit(1);
    return p;
}

static OuroProgram make_chaos1() {
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), mk(OP_LOAD_FIELD, 0, 0, 0, 1),
        mk(OP_LOAD_FIELD, 0, 0, 0, 2), mk(OP_LOAD_FIELD, 0, 0, 0, 3),
        mk(OP_LOAD_FIELD, 0, 0, 0, 4), mk(OP_LOAD_FIELD, 0, 0, 0, 5),
        mk(OP_LOAD_FIELD, 0, 0, 0, 6), mk(OP_LOAD_FIELD, 0, 0, 0, 7),
        mk(OP_NOT, 0), mk(OP_AND, 0, 1), mk(OP_AND, 8, 2), mk(OP_OR, 9, 10),
        mk(OP_AND, 3, 4), mk(OP_AND, 4, 5), mk(OP_AND, 3, 5), mk(OP_OR, 12, 13), mk(OP_OR, 15, 14),
        mk(OP_NOT, 1), mk(OP_XOR, 6, 7), mk(OP_AND, 6, 17), mk(OP_OR, 18, 19),
        mk(OP_ADD, 16, 20), mk(OP_XOR, 11, 21), mk(OP_RET, 22),
    });
}

static OuroProgram make_chaos2() {
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), mk(OP_LOAD_FIELD, 0, 0, 0, 1),
        mk(OP_LOAD_FIELD, 0, 0, 0, 2), mk(OP_LOAD_FIELD, 0, 0, 0, 3),
        mk(OP_LOAD_FIELD, 0, 0, 0, 4), mk(OP_LOAD_FIELD, 0, 0, 0, 5),
        mk(OP_LOAD_FIELD, 0, 0, 0, 6), mk(OP_LOAD_FIELD, 0, 0, 0, 7),
        mk(OP_NOT, 0), mk(OP_AND, 0, 1), mk(OP_AND, 8, 2), mk(OP_XOR, 9, 10),
        mk(OP_AND, 3, 4), mk(OP_AND, 3, 5), mk(OP_AND, 4, 5), mk(OP_XOR, 12, 13), mk(OP_XOR, 15, 14),
        mk(OP_NOT, 6), mk(OP_AND, 6, 7), mk(OP_AND, 17, 0), mk(OP_XOR, 18, 19),
        mk(OP_AND, 1, 2), mk(OP_AND, 1, 6), mk(OP_AND, 2, 6), mk(OP_XOR, 21, 22), mk(OP_XOR, 24, 23),
        mk(OP_ADD, 11, 16), mk(OP_ADD, 20, 25),
        mk(OP_NOT, 7), mk(OP_XOR, 26, 27), mk(OP_AND, 26, 28), mk(OP_OR, 27, 7),
        mk(OP_XOR, 29, 30), mk(OP_XOR, 32, 31), mk(OP_RET, 33),
    });
}

static OuroProgram make_dag1() {
    return finalize_or_die({
        mk(OP_LOAD_FIELD, 0, 0, 0, 0), mk(OP_LOAD_FIELD, 0, 0, 0, 1),
        mk(OP_LOAD_FIELD, 0, 0, 0, 2), mk(OP_LOAD_FIELD, 0, 0, 0, 3),
        mk(OP_LOAD_FIELD, 0, 0, 0, 4), mk(OP_LOAD_FIELD, 0, 0, 0, 5),
        mk(OP_LOAD_FIELD, 0, 0, 0, 6), mk(OP_LOAD_FIELD, 0, 0, 0, 7),
        mk(OP_CONST, 0, 0, 0, 0),
        mk(OP_AND, 0, 1), mk(OP_CMP_NE, 9, 8),
        mk(OP_MUL, 2, 3), mk(OP_MUL, 4, 5), mk(OP_ADD, 11, 12),
        mk(OP_SUB, 6, 7), mk(OP_XOR, 13, 14),
        mk(OP_SELECT, 10, 15, 8), mk(OP_RET, 16),
    });
}

static void __attribute__((noinline)) static_chaos1(
    const int32_t* __restrict__ f0, const int32_t* __restrict__ f1,
    const int32_t* __restrict__ f2, const int32_t* __restrict__ f3,
    const int32_t* __restrict__ f4, const int32_t* __restrict__ f5,
    const int32_t* __restrict__ f6, const int32_t* __restrict__ f7,
    int32_t* __restrict__ out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u0 = static_cast<uint32_t>(f0[i]), u1 = static_cast<uint32_t>(f1[i]);
        const uint32_t u2 = static_cast<uint32_t>(f2[i]), u3 = static_cast<uint32_t>(f3[i]);
        const uint32_t u4 = static_cast<uint32_t>(f4[i]), u5 = static_cast<uint32_t>(f5[i]);
        const uint32_t u6 = static_cast<uint32_t>(f6[i]), u7 = static_cast<uint32_t>(f7[i]);
        const uint32_t c1 = (u0 & u1) | ((~u0) & u2);
        const uint32_t c2 = (u3 & u4) | (u4 & u5) | (u3 & u5);
        const uint32_t c3 = (u6 ^ u7) | (u6 & (~u1));
        out[i] = static_cast<int32_t>(c1 ^ (c2 + c3));
    }
}

static void __attribute__((noinline)) static_chaos2(
    const int32_t* __restrict__ f0, const int32_t* __restrict__ f1,
    const int32_t* __restrict__ f2, const int32_t* __restrict__ f3,
    const int32_t* __restrict__ f4, const int32_t* __restrict__ f5,
    const int32_t* __restrict__ f6, const int32_t* __restrict__ f7,
    int32_t* __restrict__ out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u0 = static_cast<uint32_t>(f0[i]), u1 = static_cast<uint32_t>(f1[i]);
        const uint32_t u2 = static_cast<uint32_t>(f2[i]), u3 = static_cast<uint32_t>(f3[i]);
        const uint32_t u4 = static_cast<uint32_t>(f4[i]), u5 = static_cast<uint32_t>(f5[i]);
        const uint32_t u6 = static_cast<uint32_t>(f6[i]), u7 = static_cast<uint32_t>(f7[i]);
        const uint32_t ch1  = (u0 & u1) ^ ((~u0) & u2);
        const uint32_t maj1 = (u3 & u4) ^ (u3 & u5) ^ (u4 & u5);
        const uint32_t ch2  = (u6 & u7) ^ ((~u6) & u0);
        const uint32_t maj2 = (u1 & u2) ^ (u1 & u6) ^ (u2 & u6);
        const uint32_t s1 = ch1 + maj1;
        const uint32_t s2 = ch2 + maj2;
        const uint32_t par = (s1 ^ s2) ^ (s1 & (~u7)) ^ (s2 | u7);
        out[i] = static_cast<int32_t>(par);
    }
}

static void __attribute__((noinline)) static_dag1(
    const int32_t* __restrict__ f0, const int32_t* __restrict__ f1,
    const int32_t* __restrict__ f2, const int32_t* __restrict__ f3,
    const int32_t* __restrict__ f4, const int32_t* __restrict__ f5,
    const int32_t* __restrict__ f6, const int32_t* __restrict__ f7,
    int32_t* __restrict__ out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if ((f0[i] & f1[i]) != 0) {
            const uint32_t p0 = static_cast<uint32_t>(f2[i]) * static_cast<uint32_t>(f3[i]);
            const uint32_t p1 = static_cast<uint32_t>(f4[i]) * static_cast<uint32_t>(f5[i]);
            const uint32_t d  = static_cast<uint32_t>(f6[i]) - static_cast<uint32_t>(f7[i]);
            out[i] = static_cast<int32_t>((p0 + p1) ^ d);
        } else {
            out[i] = 0;
        }
    }
}

struct Dataset {
    std::array<int32_t*, OURO_NUM_FIELDS> cols{};
    int32_t* out = nullptr;
    size_t len = 0;

    explicit Dataset(size_t n) : len(n) {
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
            cols[c] = static_cast<int32_t*>(std::aligned_alloc(64, n * sizeof(int32_t)));
        }
        out = static_cast<int32_t*>(std::aligned_alloc(64, n * sizeof(int32_t)));
    }
    ~Dataset() {
        for (auto* p : cols) std::free(p);
        std::free(out);
    }

    void fill_chaos(uint64_t seed) {
        uint64_t rng = seed;
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
            for (size_t i = 0; i < len; ++i) cols[c][i] = static_cast<int32_t>(splitmix64(rng));
        }
    }
    void fill_r1(uint64_t seed) {
        fill_chaos(seed);
        for (size_t i = 0; i < len; ++i) cols[1][i] = ((i % 256) == 7) ? 0xFF : 0;
    }
    void fill_r2(uint64_t seed) {
        fill_chaos(seed);
        for (size_t i = 0; i < len; ++i) {
            cols[1][i] = 0xFFFF;
            cols[3][i] = ((i % 1024) == 13) ? 5 : 0;
            cols[5][i] = ((i % 1024) == 13) ? 3 : 8;
        }
    }
};

struct Row {
    std::string suite;
    std::string workload;
    uint32_t threads;
    double static_ns;
    double evo_ns;
    double speedup;
    uint32_t orig_insns;
    uint32_t opt_insns;
    uint32_t ternlogs;
    uint64_t compile_ns;
    uint64_t swap_ns;
};

static double median5(std::array<double, 5>& a) {
    std::sort(a.begin(), a.end());
    return a[2];
}

template <typename StaticFn>
static Row run_row(const char* suite, const char* name, Dataset& ds, size_t iters,
                   uint32_t threads, const OuroProgram& prog, StaticFn sfn) {
    constexpr size_t RUNS = 5;
    OuroSoABatch b{};
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) b.cols[c] = ds.cols[c];
    b.out = ds.out;
    b.len = ds.len;

    alignas(64) EvoPlan plan{};
    if (ouro_profile_dag(&prog, &b, OURO_EVO_SAMPLE_LEN, &plan) != OURO_OK) std::exit(1);

    EvoEngine3 eng;
    if (eng.init(prog, true) != OURO_OK) std::exit(1);
    uint64_t comp_ns = 0, swap_ns = 0;
    if (eng.compile_and_swap(plan, threads, &comp_ns, &swap_ns) != OURO_OK) std::exit(1);

    const double total_recs = static_cast<double>(ds.len) * static_cast<double>(iters) * static_cast<double>(threads);

    auto exec_static = [&]() {
        if (threads == 1) {
            for (size_t it = 0; it < iters; ++it) {
                sfn(ds.cols[0], ds.cols[1], ds.cols[2], ds.cols[3],
                    ds.cols[4], ds.cols[5], ds.cols[6], ds.cols[7], ds.out, ds.len);
            }
            g_sink = g_sink ^ static_cast<uint64_t>(ds.out[0]);
        } else {
            const size_t chunk = (ds.len / threads) & ~size_t{63};
            std::vector<std::thread> th;
            th.reserve(threads);
            for (uint32_t t = 0; t < threads; ++t) {
                const size_t off = (iters > 1) ? 0 : t * chunk;
                const size_t n = (iters > 1) ? ds.len : ((t + 1 == threads) ? (ds.len - off) : chunk);
                th.emplace_back([&, off, n]() {
                    for (size_t it = 0; it < iters; ++it) {
                        sfn(ds.cols[0] + off, ds.cols[1] + off, ds.cols[2] + off, ds.cols[3] + off,
                            ds.cols[4] + off, ds.cols[5] + off, ds.cols[6] + off, ds.cols[7] + off,
                            ds.out + off, n);
                    }
                    g_sink = g_sink ^ static_cast<uint64_t>(ds.out[off]);
                });
            }
            for (auto& x : th) x.join();
        }
    };

    auto exec_evo = [&]() {
        if (threads == 1) {
            OuroEvoStats st{};
            for (size_t it = 0; it < iters; ++it) {
                eng.run(&b, &st, 0);
            }
            g_sink = g_sink ^ static_cast<uint64_t>(ds.out[0]);
        } else {
            const size_t chunk = (ds.len / threads) & ~size_t{63};
            std::vector<std::thread> th;
            th.reserve(threads);
            for (uint32_t t = 0; t < threads; ++t) {
                const size_t off = (iters > 1) ? 0 : t * chunk;
                const size_t n = (iters > 1) ? ds.len : ((t + 1 == threads) ? (ds.len - off) : chunk);
                th.emplace_back([&, t, off, n]() {
                    OuroSoABatch tb{};
                    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) tb.cols[c] = ds.cols[c] + off;
                    tb.out = ds.out + off;
                    tb.len = n;
                    OuroEvoStats st{};
                    for (size_t it = 0; it < iters; ++it) {
                        eng.run(&tb, &st, t);
                    }
                    g_sink = g_sink ^ static_cast<uint64_t>(ds.out[off]);
                });
            }
            for (auto& x : th) x.join();
        }
    };

    // For DRAM 4T (iters==1), threads split the 20M buffer (total = ds.len).
    const double eff_total = (iters == 1) ? static_cast<double>(ds.len) : total_recs;

    // Warmup
    exec_static();
    exec_evo();

    std::array<double, RUNS> ts{}, te{};
    for (size_t r = 0; r < RUNS; ++r) {
        const uint64_t t0 = EvoEngine3::now_ns();
        exec_static();
        const uint64_t t1 = EvoEngine3::now_ns();
        ts[r] = static_cast<double>(t1 - t0) / eff_total;
    }
    for (size_t r = 0; r < RUNS; ++r) {
        const uint64_t t0 = EvoEngine3::now_ns();
        exec_evo();
        const uint64_t t1 = EvoEngine3::now_ns();
        te[r] = static_cast<double>(t1 - t0) / eff_total;
    }

    const double sn = median5(ts);
    const double en = median5(te);
    return Row{suite, name, threads, sn, en, sn / en,
               plan.orig_insns, plan.opt_insns, plan.ternlog_count, comp_ns, swap_ns};
}

static void print_row(const Row& r) {
    std::printf("| %-7s | %-12s | %uT | %6.3f ns (%5.2f G/s) | %6.3f ns (%5.2f G/s) | %5.2fx | %2u->%2u (%u tl) | %llu ns |\n",
                r.suite.c_str(), r.workload.c_str(), r.threads,
                r.static_ns, 1.0 / r.static_ns,
                r.evo_ns, 1.0 / r.evo_ns,
                r.speedup, r.orig_insns, r.opt_insns, r.ternlogs,
                static_cast<unsigned long long>(r.compile_ns));
}

} // namespace

int main() {
    if (!cpu_has_avx512f()) {
        std::fprintf(stderr, "NOTE: AVX-512F not detected — running portable scalar fallback benchmark.\n");
    }

    const OuroProgram chaos1 = make_chaos1();
    const OuroProgram chaos2 = make_chaos2();
    const OuroProgram dag1   = make_dag1();

    std::vector<Row> rows;

    std::printf("=== Ouroboros-Evo v1.0.0 — Dual Roofline Benchmark (Warmup + Median of 5) ===\n");
    std::printf("| Suite   | Workload     | T  | Static -O3 __restrict__| Ouroboros-Evo v1.0.0   | Ratio  | DAG (ternlog)  | Compile |\n");
    std::printf("|---------|--------------|----|------------------------|------------------------|--------|----------------|---------|\n");

    // Part A: L3-Resident Roofline (64K slab x 306 iters = ~20.05M recs/thread)
    {
        constexpr size_t SLAB = 65536;
        constexpr size_t ITERS = 306;
        Dataset l3(SLAB);

        l3.fill_r1(0x1111ULL);
        rows.push_back(run_row("L3-64K", "Sparse R1", l3, ITERS, 1, dag1, static_dag1));
        print_row(rows.back());
        rows.push_back(run_row("L3-64K", "Sparse R1", l3, ITERS, 4, dag1, static_dag1));
        print_row(rows.back());

        l3.fill_r2(0x2222ULL);
        rows.push_back(run_row("L3-64K", "Shock R2", l3, ITERS, 1, dag1, static_dag1));
        print_row(rows.back());
        rows.push_back(run_row("L3-64K", "Shock R2", l3, ITERS, 4, dag1, static_dag1));
        print_row(rows.back());

        l3.fill_chaos(0x3333ULL);
        rows.push_back(run_row("L3-64K", "Chaos R3", l3, ITERS, 1, dag1, static_dag1));
        print_row(rows.back());
        rows.push_back(run_row("L3-64K", "Chaos R3", l3, ITERS, 4, dag1, static_dag1));
        print_row(rows.back());

        l3.fill_chaos(0x4444ULL);
        rows.push_back(run_row("L3-64K", "DAG-CHAOS-2", l3, ITERS, 1, chaos2, static_chaos2));
        print_row(rows.back());
        rows.push_back(run_row("L3-64K", "DAG-CHAOS-2", l3, ITERS, 4, chaos2, static_chaos2));
        print_row(rows.back());
    }

    // Part B: 720 MB DRAM Roofline (20M unique recs = 9 * 80MB)
    {
        constexpr size_t N = 20'000'000;
        Dataset dram(N);

        dram.fill_chaos(0x5555ULL);
        rows.push_back(run_row("DRAM20M", "DAG-CHAOS-1", dram, 1, 1, chaos1, static_chaos1));
        print_row(rows.back());
        rows.push_back(run_row("DRAM20M", "DAG-CHAOS-1", dram, 1, 4, chaos1, static_chaos1));
        print_row(rows.back());

        dram.fill_chaos(0x6666ULL);
        rows.push_back(run_row("DRAM20M", "DAG-CHAOS-2", dram, 1, 1, chaos2, static_chaos2));
        print_row(rows.back());
        rows.push_back(run_row("DRAM20M", "DAG-CHAOS-2", dram, 1, 4, chaos2, static_chaos2));
        print_row(rows.back());

        dram.fill_r1(0x7777ULL);
        rows.push_back(run_row("DRAM20M", "Sparse R1", dram, 1, 1, dag1, static_dag1));
        print_row(rows.back());
        rows.push_back(run_row("DRAM20M", "Sparse R1", dram, 1, 4, dag1, static_dag1));
        print_row(rows.back());

        dram.fill_r2(0x8888ULL);
        rows.push_back(run_row("DRAM20M", "Shock R2", dram, 1, 1, dag1, static_dag1));
        print_row(rows.back());
        rows.push_back(run_row("DRAM20M", "Shock R2", dram, 1, 4, dag1, static_dag1));
        print_row(rows.back());

        dram.fill_chaos(0x9999ULL);
        rows.push_back(run_row("DRAM20M", "Chaos R3", dram, 1, 1, dag1, static_dag1));
        print_row(rows.back());
        rows.push_back(run_row("DRAM20M", "Chaos R3", dram, 1, 4, dag1, static_dag1));
        print_row(rows.back());
    }

    std::ofstream jf("bench_results.json");
    jf << "{\n  \"version\": \"1.0.0\",\n  \"avx512f\": " << (cpu_has_avx512f() ? "true" : "false") << ",\n  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"suite\": \"" << r.suite << "\", \"workload\": \"" << r.workload
           << "\", \"threads\": " << r.threads
           << ", \"static_ns\": " << r.static_ns
           << ", \"evo_ns\": " << r.evo_ns
           << ", \"speedup\": " << r.speedup
           << ", \"orig_insns\": " << r.orig_insns
           << ", \"opt_insns\": " << r.opt_insns
           << ", \"ternlogs\": " << r.ternlogs
           << ", \"compile_ns\": " << r.compile_ns
           << ", \"swap_ns\": " << r.swap_ns << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    std::printf("\nWrote bench_results.json (%zu rows).\n", rows.size());
    return 0;
}
