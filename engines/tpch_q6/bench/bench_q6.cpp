// Ouroboros-Evo v2.0 (Experiment 1 — TPC-H Q6) — Fair 3-Distribution 100M-Row Benchmark
//
// Compares head-to-head on 1T & 4T (default N = 100,000,000 rows, median of 3 runs after warmup):
//   1. Baseline 1: Naive Static C++20 -O3 (branchy loop)
//   2. Baseline 2: Hand-Tuned Branchless Static C++20 -O3 __restrict__ (best AOT AVX-512)
//   3. Ouroboros-Evo v2.0 (ZM OFF): Fused EVEX JIT + selectivity-ordered fast-skip
//   4. Ouroboros-Evo v2.0 (ZM ON):  Fused EVEX JIT + Zig morsel zone-map pruning
//
// Distributions:
//   Dist A — Unsorted Uniform Random (0 zone-map skips)
//   Dist B — Date-Sorted Warehouse (realistic ClickHouse/DuckDB/Parquet layout)
//   Dist C — Skewed Hot-Quarter (sparse 1.5% match rate)
//
// Usage: ./build/bench_q6 [--rows N]

#include "ir.h"
#include "q6_jit.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::q6;

namespace {

static inline uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int32_t encode_date_day(uint32_t day_idx) noexcept {
    const uint32_t yr = 1992u + (day_idx / 365u);
    const uint32_t doy = day_idx % 365u;
    static const uint32_t kMDays[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
    uint32_t rem = doy, m = 1;
    for (uint32_t i = 0; i < 12; ++i) {
        if (rem < kMDays[i]) { m = i + 1; break; }
        rem -= kMDays[i];
    }
    return static_cast<int32_t>(yr * 10000u + m * 100u + (rem + 1u));
}

struct Q6Table {
    int32_t* date = nullptr;
    int32_t* disc = nullptr;
    int32_t* qty  = nullptr;
    int32_t* price = nullptr;
    size_t len = 0;

    explicit Q6Table(size_t n) : len(n) {
        const size_t bytes = ((n * sizeof(int32_t)) + 63u) & ~size_t{63};
        date  = static_cast<int32_t*>(std::aligned_alloc(64, bytes));
        disc  = static_cast<int32_t*>(std::aligned_alloc(64, bytes));
        qty   = static_cast<int32_t*>(std::aligned_alloc(64, bytes));
        price = static_cast<int32_t*>(std::aligned_alloc(64, bytes));
        if (!date || !disc || !qty || !price) {
            std::fprintf(stderr, "FATAL: OOM allocating %zu rows\n", n);
            std::exit(1);
        }
    }
    ~Q6Table() {
        std::free(date); std::free(disc); std::free(qty); std::free(price);
    }
    Q6Batch batch() const noexcept {
        Q6Batch b{};
        b.l_shipdate = date; b.l_discount = disc;
        b.l_quantity = qty;  b.l_extendedprice = price;
        b.len = len;
        return b;
    }
    void fill(int dist, uint64_t seed) {
        const uint32_t span = 7u * 365u;
        // Parallel fill across 4 threads to keep 100M-row setup fast
        constexpr uint32_t NT = 4;
        const size_t chunk = (len + NT - 1u) / NT;
        std::vector<std::thread> th;
        th.reserve(NT);
        for (uint32_t t = 0; t < NT; ++t) {
            const size_t lo = static_cast<size_t>(t) * chunk;
            const size_t hi = std::min(lo + chunk, len);
            th.emplace_back([&, t, lo, hi]() {
                uint64_t rng = seed ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ULL);
                for (size_t i = lo; i < hi; ++i) {
                    if (dist == 0) {
                        date[i] = encode_date_day(static_cast<uint32_t>(splitmix64(rng) % span));
                        disc[i] = static_cast<int32_t>(splitmix64(rng) % 11u);
                        qty[i]  = 1 + static_cast<int32_t>(splitmix64(rng) % 50u);
                    } else if (dist == 1) {
                        const uint32_t day = static_cast<uint32_t>((static_cast<uint64_t>(i) * span) / len);
                        date[i] = encode_date_day(day);
                        disc[i] = static_cast<int32_t>(splitmix64(rng) % 11u);
                        qty[i]  = 1 + static_cast<int32_t>(splitmix64(rng) % 50u);
                    } else {
                        const uint64_t r = splitmix64(rng) % 1000u;
                        if (r < 15u) {
                            date[i] = encode_date_day(2u * 365u + static_cast<uint32_t>(splitmix64(rng) % 90u));
                            disc[i] = 5 + static_cast<int32_t>(splitmix64(rng) % 3u);
                            qty[i]  = 1 + static_cast<int32_t>(splitmix64(rng) % 23u);
                        } else {
                            date[i] = encode_date_day(static_cast<uint32_t>(splitmix64(rng) % 365u) + ((r & 1u) ? 0u : 5u * 365u));
                            disc[i] = static_cast<int32_t>(splitmix64(rng) % 11u);
                            qty[i]  = 24 + static_cast<int32_t>(splitmix64(rng) % 27u);
                        }
                    }
                    price[i] = 10000 + static_cast<int32_t>(splitmix64(rng) % 990001u);
                }
            });
        }
        for (auto& w : th) w.join();
    }
};

// Baseline 1: Naive branchy C++20
static void __attribute__((noinline)) q6_naive(
    const int32_t* d, const int32_t* c, const int32_t* q, const int32_t* p,
    size_t n, int64_t& out_rev, uint64_t& out_cnt) noexcept {
    int64_t rev = 0;
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        if (d[i] >= 19940101 && d[i] < 19950101 &&
            c[i] >= 5 && c[i] <= 7 &&
            q[i] < 24) {
            rev += static_cast<int64_t>(p[i]) * static_cast<int64_t>(c[i]);
            ++cnt;
        }
    }
    out_rev = rev;
    out_cnt = cnt;
}

// Baseline 2: Hand-tuned branchless static C++20 __restrict__
static void __attribute__((noinline)) q6_branchless(
    const int32_t* __restrict__ d, const int32_t* __restrict__ c,
    const int32_t* __restrict__ q, const int32_t* __restrict__ p,
    size_t n, int64_t& out_rev, uint64_t& out_cnt) noexcept {
    int64_t rev = 0;
    uint64_t cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t m =
            static_cast<uint32_t>(d[i] >= 19940101) &
            static_cast<uint32_t>(d[i] < 19950101) &
            static_cast<uint32_t>(c[i] >= 5) &
            static_cast<uint32_t>(c[i] <= 7) &
            static_cast<uint32_t>(q[i] < 24);
        const int64_t mask = -static_cast<int64_t>(m);
        rev += (static_cast<int64_t>(p[i]) * static_cast<int64_t>(c[i])) & mask;
        cnt += m;
    }
    out_rev = rev;
    out_cnt = cnt;
}

template <typename Fn>
static void run_static_mt(const Q6Table& tbl, uint32_t threads, Fn fn, int64_t& out_rev, uint64_t& out_cnt) {
    if (threads <= 1u) {
        fn(tbl.date, tbl.disc, tbl.qty, tbl.price, tbl.len, out_rev, out_cnt);
        return;
    }
    struct alignas(64) Acc { int64_t rev = 0; uint64_t cnt = 0; };
    std::vector<Acc> acc(threads);
    const size_t chunk = (tbl.len + threads - 1u) / threads;
    std::vector<std::thread> th;
    th.reserve(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        const size_t lo = static_cast<size_t>(t) * chunk;
        const size_t hi = std::min(lo + chunk, tbl.len);
        th.emplace_back([&, t, lo, hi]() {
            if (lo < hi) {
                fn(tbl.date + lo, tbl.disc + lo, tbl.qty + lo, tbl.price + lo, hi - lo, acc[t].rev, acc[t].cnt);
            }
        });
    }
    for (auto& w : th) w.join();
    out_rev = 0; out_cnt = 0;
    for (uint32_t t = 0; t < threads; ++t) {
        out_rev += acc[t].rev;
        out_cnt += acc[t].cnt;
    }
}

static double median3(std::array<double, 3>& a) {
    std::sort(a.begin(), a.end());
    return a[1];
}

struct BenchRow {
    std::string dist;
    uint32_t threads;
    std::string backend;
    double ms;
    double mrows_s;
    double gbs;
    uint64_t matches;
    int64_t revenue;
    uint64_t pruned;
    uint64_t total_morsels;
    double fast_skip_pct;
};

} // namespace

int main(int argc, char** argv) {
    size_t N = 100'000'000ULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0) {
            N = static_cast<size_t>(std::strtoull(argv[i + 1], nullptr, 10));
        }
    }
    const double total_gb = (static_cast<double>(N) * 16.0) / 1e9;
    const size_t num_morsels = (N + OURO_MORSEL_ROWS - 1u) / OURO_MORSEL_ROWS;

    std::printf("=== Ouroboros-Evo v2.0 — TPC-H Q6 (%zu rows, %.2f GB logical scan, median of 3 after warmup) ===\n",
                N, total_gb);
    std::printf("Backend: %s\n", cpu_has_avx512f_and_popcnt() ? "AVX-512F EVEX JIT" : "Portable Scalar Fallback");

    Q6Table tbl(N);
    zig_arena_reset_epoch();
    Q6ZoneMap* zm = zig_q6_zonemap_alloc(num_morsels);
    if (!zm) { std::fprintf(stderr, "FATAL: zig_q6_zonemap_alloc failed\n"); return 1; }

    std::vector<BenchRow> rows;
    static const char* kDistNames[3] = {"DistA-Uniform", "DistB-DateSorted", "DistC-Skewed1.5%"};

    std::printf("\n| Distribution     | T  | Backend                  | Time (ms) | Mrows/s | Eff. GB/s | Pruned   | Skip%% |\n");
    std::printf("|------------------|----|--------------------------|-----------|---------|-----------|----------|-------|\n");

    for (int dist = 0; dist < 3; ++dist) {
        tbl.fill(dist, 0x10000001ULL + static_cast<uint64_t>(dist) * 0x5555ULL);
        if (zig_q6_build_zonemaps(tbl.date, tbl.disc, tbl.qty, N, zm, num_morsels) != 0) return 1;

        alignas(64) Q6Batch b = tbl.batch();
        alignas(64) Q6Plan plan{};
        if (ouro_q6_profile_and_plan(&b, 19940101, 19950101, 5, 7, 24, 1, 1, &plan) != OURO_OK) return 1;

        Q6Engine eng;
        if (eng.init(plan) != OURO_OK) return 1;

        std::printf("  [%s] pred_order=[%u,%u,%u] sel=(%.1f%%, %.1f%%, %.1f%%) code=%zuB\n",
                    kDistNames[dist], plan.pred_order[0], plan.pred_order[1], plan.pred_order[2],
                    plan.sel_date_x10000 / 100.0, plan.sel_disc_x10000 / 100.0, plan.sel_qty_x10000 / 100.0,
                    eng.code_size());

        // Reference parity via naive 1T run
        int64_t ref_rev = 0; uint64_t ref_cnt = 0;
        q6_naive(tbl.date, tbl.disc, tbl.qty, tbl.price, N, ref_rev, ref_cnt);

        for (uint32_t thr : {1u, 4u}) {
            auto bench_case = [&](const char* label, auto&& fn, uint64_t& out_pruned, double& out_skip_pct) {
                int64_t rev = 0; uint64_t cnt = 0;
                fn(rev, cnt, out_pruned, out_skip_pct); // warmup
                if (rev != ref_rev || cnt != ref_cnt) {
                    std::fprintf(stderr, "MISMATCH %s %s %uT: exp=(%lld,%llu) got=(%lld,%llu)\n",
                                 kDistNames[dist], label, thr,
                                 static_cast<long long>(ref_rev), static_cast<unsigned long long>(ref_cnt),
                                 static_cast<long long>(rev), static_cast<unsigned long long>(cnt));
                    std::exit(2);
                }
                std::array<double, 3> times{};
                for (int r = 0; r < 3; ++r) {
                    const uint64_t t0 = Q6Engine::now_ns();
                    fn(rev, cnt, out_pruned, out_skip_pct);
                    const uint64_t t1 = Q6Engine::now_ns();
                    times[r] = static_cast<double>(t1 - t0) / 1e6;
                }
                const double ms = median3(times);
                const double mrows = (static_cast<double>(N) / 1e6) / (ms / 1000.0);
                const double gbs = total_gb / (ms / 1000.0);
                rows.push_back(BenchRow{kDistNames[dist], thr, label, ms, mrows, gbs,
                                        cnt, rev, out_pruned, num_morsels, out_skip_pct});
                std::printf("| %-16s | %uT | %-24s | %9.2f | %7.0f | %9.2f | %4llu/%-4zu| %4.1f%% |\n",
                            kDistNames[dist], thr, label, ms, mrows, gbs,
                            static_cast<unsigned long long>(out_pruned), num_morsels, out_skip_pct);
            };

            uint64_t pr = 0; double sk = 0.0;
            bench_case("Naive Static -O3", [&](int64_t& r, uint64_t& c, uint64_t& p, double& s) {
                run_static_mt(tbl, thr, q6_naive, r, c); p = 0; s = 0.0;
            }, pr, sk);

            bench_case("Branchless -O3 __restr__", [&](int64_t& r, uint64_t& c, uint64_t& p, double& s) {
                run_static_mt(tbl, thr, q6_branchless, r, c); p = 0; s = 0.0;
            }, pr, sk);

            bench_case("Ouro-Evo v2 Q6 (ZM OFF)", [&](int64_t& r, uint64_t& c, uint64_t& p, double& s) {
                alignas(64) Q6Result res{};
                eng.execute_morsels(b, zm, num_morsels, thr, false, res);
                r = res.revenue; c = res.match_count; p = res.morsels_pruned;
                s = res.total_vecs ? (100.0 * static_cast<double>(res.skip_vecs) / static_cast<double>(res.total_vecs)) : 0.0;
            }, pr, sk);

            bench_case("Ouro-Evo v2 Q6 (ZM ON)", [&](int64_t& r, uint64_t& c, uint64_t& p, double& s) {
                alignas(64) Q6Result res{};
                eng.execute_morsels(b, zm, num_morsels, thr, true, res);
                r = res.revenue; c = res.match_count; p = res.morsels_pruned;
                s = res.total_vecs ? (100.0 * static_cast<double>(res.skip_vecs) / static_cast<double>(res.total_vecs)) : 0.0;
            }, pr, sk);
        }
    }

    std::ofstream jf("bench_q6.json");
    jf << "{\n  \"version\": \"2.0.0-exp1-tpchq6\",\n  \"rows_n\": " << N
       << ",\n  \"avx512f\": " << (cpu_has_avx512f_and_popcnt() ? "true" : "false")
       << ",\n  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"dist\": \"" << r.dist << "\", \"threads\": " << r.threads
           << ", \"backend\": \"" << r.backend << "\", \"ms\": " << r.ms
           << ", \"mrows_s\": " << r.mrows_s << ", \"gbs\": " << r.gbs
           << ", \"matches\": " << r.matches << ", \"revenue\": " << r.revenue
           << ", \"pruned\": " << r.pruned << ", \"total_morsels\": " << r.total_morsels
           << ", \"fast_skip_pct\": " << r.fast_skip_pct << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    std::printf("\nWrote bench_q6.json (%zu rows, 0 mismatches).\n", rows.size());
    return 0;
}
