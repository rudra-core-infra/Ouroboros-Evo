// Ouroboros-Evo v2.0 (Experiment 2 — TPC-H Q1) — Fair 100M-Row Benchmark
//
// Compares head-to-head on 1T & 4T (default N = 100,000,000 rows, 2.20 GB logical scan,
// median of 3 runs after warmup, exact 128-bit sum_charge verification across all 6 groups):
//   1. Baseline 1: Naive Static C++20 -O3
//   2. Baseline 2: Hand-Tuned Static C++20 -O3 __restrict__
//   3. Ouroboros-Evo v2.0 Q1 (ZM OFF): Fused AVX-512F EVEX JIT (Filtered kernel)
//   4. Ouroboros-Evo v2.0 Q1 (ZM ON):  Fused AVX-512F EVEX JIT + Zig zone-map ALL_PASS dispatch
//
// Distributions:
//   DistA-Unsorted97%   — Realistic TPC-H Q1 unsorted (97% rows pass l_shipdate <= 19980902)
//   DistB-DateSorted97% — Date-sorted warehouse (~97% morsels marked ALL_PASS -> skips l_shipdate load!)
//
// Usage: ./build/bench_q1 [--rows N]

#include "ir.h"
#include "q1_jit.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::q1;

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

struct Q1Table {
    int32_t* date = nullptr;
    uint8_t* rf   = nullptr;
    uint8_t* ls   = nullptr;
    int32_t* qty  = nullptr;
    int32_t* price = nullptr;
    int32_t* disc = nullptr;
    int32_t* tax  = nullptr;
    size_t len = 0;

    explicit Q1Table(size_t n) : len(n) {
        const size_t a4 = ((n * 4u) + 63u) & ~size_t{63};
        const size_t a1 = (n + 63u) & ~size_t{63};
        date  = static_cast<int32_t*>(std::aligned_alloc(64, a4));
        rf    = static_cast<uint8_t*>(std::aligned_alloc(64, a1));
        ls    = static_cast<uint8_t*>(std::aligned_alloc(64, a1));
        qty   = static_cast<int32_t*>(std::aligned_alloc(64, a4));
        price = static_cast<int32_t*>(std::aligned_alloc(64, a4));
        disc  = static_cast<int32_t*>(std::aligned_alloc(64, a4));
        tax   = static_cast<int32_t*>(std::aligned_alloc(64, a4));
        if (!date || !rf || !ls || !qty || !price || !disc || !tax) {
            std::fprintf(stderr, "FATAL: OOM allocating %zu rows (22 B/row)\n", n);
            std::exit(1);
        }
    }
    ~Q1Table() {
        std::free(date); std::free(rf); std::free(ls);
        std::free(qty); std::free(price); std::free(disc); std::free(tax);
    }
    Q1Batch batch() const noexcept {
        Q1Batch b{};
        b.l_shipdate = date; b.l_returnflag = rf; b.l_linestatus = ls;
        b.l_quantity = qty; b.l_extendedprice = price; b.l_discount = disc; b.l_tax = tax;
        b.len = len;
        return b;
    }

    void fill(int dist, uint64_t seed) {
        // Real TPC-H Q1: ~97% pass (days 0..2435 -> 1992-01-01..1998-09-02), ~3% fail (days 2436..2511)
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
                    const uint64_t r = splitmix64(rng);
                    if (dist == 0) {
                        // Unsorted: 97% <= 19980902, 3% > 19980902
                        date[i] = ((r % 100u) < 97u)
                            ? encode_date_day(static_cast<uint32_t>(r % 2435u))
                            : encode_date_day(2437u + static_cast<uint32_t>(r % 110u));
                    } else {
                        // Date-sorted: first 97% rows pass, last 3% fail
                        const uint32_t day = static_cast<uint32_t>((static_cast<uint64_t>(i) * 2512ULL) / len);
                        date[i] = encode_date_day(day);
                    }
                    // Realistic 4 active TPC-H groups: A-F(0), N-F(2), N-O(3), R-O(5)
                    const uint32_t gsel = static_cast<uint32_t>((r >> 16) % 4u);
                    if (gsel == 0)      { rf[i] = 0; ls[i] = 0; }
                    else if (gsel == 1) { rf[i] = 1; ls[i] = 0; }
                    else if (gsel == 2) { rf[i] = 1; ls[i] = 1; }
                    else                { rf[i] = 2; ls[i] = 1; }

                    qty[i]   = 1 + static_cast<int32_t>((r >> 20) % 50u);
                    price[i] = 10000 + static_cast<int32_t>((r >> 28) % 990001u);
                    disc[i]  = static_cast<int32_t>((r >> 48) % 11u);
                    tax[i]   = static_cast<int32_t>((r >> 54) % 9u);
                }
            });
        }
        for (auto& w : th) w.join();
    }
};

// Baseline 1: Naive Static C++20 -O3
static void q1_naive_range(const Q1Batch& b, int32_t shipdate_hi, size_t lo, size_t hi, Q1Result& out) noexcept {
    for (size_t i = lo; i < hi; ++i) {
        if (b.l_shipdate[i] <= shipdate_hi) {
            const uint32_t gid = (static_cast<uint32_t>(b.l_returnflag[i]) << 1) |
                                  static_cast<uint32_t>(b.l_linestatus[i]);
            if (gid < 6u) {
                const int64_t q = b.l_quantity[i];
                const int64_t p = b.l_extendedprice[i];
                const int64_t dp = p * (100LL - static_cast<int64_t>(b.l_discount[i]));
                const int64_t ch = dp * (100LL + static_cast<int64_t>(b.l_tax[i]));
                Q1GroupSlot& g = out.groups[gid];
                ++g.count_order;
                g.sum_qty += q;
                g.sum_base_price += p;
                g.sum_disc_price += dp;
                add_i128_slot(g, ch);
            }
        }
    }
}

// Baseline 2: Hand-tuned Static C++20 -O3 __restrict__ (local stack accumulators + exact 128-bit)
static void q1_tuned_range(const int32_t* __restrict__ date,
                           const uint8_t* __restrict__ rf,
                           const uint8_t* __restrict__ ls,
                           const int32_t* __restrict__ qty,
                           const int32_t* __restrict__ price,
                           const int32_t* __restrict__ disc,
                           const int32_t* __restrict__ tax,
                           int32_t shipdate_hi, size_t lo, size_t hi, Q1Result& out) noexcept {
    int64_t cnt[6]{}, sq[6]{}, sp[6]{}, sdp[6]{};
    uint64_t sch_lo[6]{};
    int64_t sch_hi[6]{};
    for (size_t i = lo; i < hi; ++i) {
        const int64_t pass = (date[i] <= shipdate_hi) ? 1LL : 0LL;
        const uint32_t gid = ((static_cast<uint32_t>(rf[i]) << 1) | static_cast<uint32_t>(ls[i])) % 6u;
        const int64_t q = qty[i] * pass;
        const int64_t p = price[i] * pass;
        const int64_t dp = p * (100LL - static_cast<int64_t>(disc[i]));
        const int64_t ch = dp * (100LL + static_cast<int64_t>(tax[i]));
        cnt[gid] += pass;
        sq[gid]  += q;
        sp[gid]  += p;
        sdp[gid] += dp;
        const uint64_t u = static_cast<uint64_t>(ch);
        const uint64_t old = sch_lo[gid];
        sch_lo[gid] = old + u;
        sch_hi[gid] += ((ch < 0) ? -1LL : 0LL) + ((sch_lo[gid] < old) ? 1LL : 0LL);
    }
    for (int g = 0; g < 6; ++g) {
        out.groups[g].count_order    += cnt[g];
        out.groups[g].sum_qty        += sq[g];
        out.groups[g].sum_base_price += sp[g];
        out.groups[g].sum_disc_price += sdp[g];
        add_i128_slot_parts(out.groups[g], sch_lo[g], sch_hi[g]);
    }
}

template <typename Fn>
static void run_parallel(size_t len, uint32_t nt, Fn&& range_fn, Q1Result& total) {
    std::memset(&total, 0, sizeof(total));
    if (nt <= 1u) {
        range_fn(0u, len, total);
        return;
    }
    std::vector<Q1Result> locals(nt);
    const size_t chunk = (len + nt - 1u) / nt;
    std::vector<std::thread> th;
    th.reserve(nt);
    for (uint32_t t = 0; t < nt; ++t) {
        const size_t lo = static_cast<size_t>(t) * chunk;
        const size_t hi = std::min(lo + chunk, len);
        th.emplace_back([&, t, lo, hi]() {
            if (lo < hi) range_fn(lo, hi, locals[t]);
        });
    }
    for (auto& w : th) w.join();
    for (uint32_t t = 0; t < nt; ++t) merge_q1_results(total, locals[t]);
}

static bool same_groups(const Q1Result& a, const Q1Result& b) noexcept {
    for (int g = 0; g < 6; ++g) {
        if (a.groups[g].count_order != b.groups[g].count_order ||
            a.groups[g].sum_qty != b.groups[g].sum_qty ||
            a.groups[g].sum_base_price != b.groups[g].sum_base_price ||
            a.groups[g].sum_disc_price != b.groups[g].sum_disc_price ||
            a.groups[g].sum_charge_lo != b.groups[g].sum_charge_lo ||
            a.groups[g].sum_charge_hi != b.groups[g].sum_charge_hi) return false;
    }
    return true;
}

template <typename Fn>
static double bench_median_ms(Fn&& fn, Q1Result& last) {
    fn(last); // warmup
    double t[3]{};
    for (int i = 0; i < 3; ++i) {
        const auto s = std::chrono::steady_clock::now();
        fn(last);
        const auto e = std::chrono::steady_clock::now();
        t[i] = std::chrono::duration<double, std::milli>(e - s).count();
    }
    std::sort(t, t + 3);
    return t[1];
}

struct Row {
    std::string dist;
    uint32_t threads;
    std::string backend;
    double ms;
    double mrows_s;
    double gbs;
    uint64_t allpass;
    uint64_t filtered;
    uint64_t pruned;
    uint64_t total_morsels;
};

} // namespace

int main(int argc, char** argv) {
    size_t rows_n = 100000000ULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--rows") rows_n = std::strtoull(argv[i + 1], nullptr, 10);
    }
    if (zig_q1_arena_init(16u * 1024u * 1024u) != OURO_OK) {
        std::fprintf(stderr, "FATAL: zig_q1_arena_init\n");
        return 1;
    }

    const double logical_gb = (static_cast<double>(rows_n) * 22.0) / 1e9;
    std::printf("=== Ouroboros-Evo v2.0 — TPC-H Q1 (%zu rows, %.2f GB logical scan, median of 3 after warmup) ===\n",
                rows_n, logical_gb);
    std::printf("Backend: %s\n", cpu_has_avx512f() ? "AVX-512F EVEX JIT" : "Portable Scalar Fallback");
    std::printf("| %-19s | %-2s | %-24s | %9s | %7s | %9s | %11s |\n",
                "Distribution", "T", "Backend", "Time (ms)", "Mrows/s", "Eff. GB/s", "AP/Flt/Prn");
    std::printf("|---------------------|----|--------------------------|-----------|---------|-----------|-------------|\n");

    Q1Table tbl(rows_n);
    const size_t max_m = (rows_n + OURO_MORSEL_ROWS - 1u) / OURO_MORSEL_ROWS;
    std::vector<Q1ZoneMap> zms(max_m);
    std::vector<Row> rows;

    const char* dist_names[2] = {"DistA-Unsorted97%", "DistB-DateSorted97%"};
    uint64_t mismatches = 0;

    for (int d = 0; d < 2; ++d) {
        tbl.fill(d, 0x20261231ULL + static_cast<uint64_t>(d) * 997ULL);
        const Q1Batch b = tbl.batch();
        const size_t nm = zig_q1_build_zone_maps(tbl.date, rows_n, OURO_Q1_SHIPDATE_HI, zms.data(), max_m);

        alignas(64) Q1Plan plan{};
        ouro_q1_profile_and_plan(&b, OURO_Q1_SHIPDATE_HI, 1, &plan);
        Q1Engine eng;
        eng.init(plan);

        std::printf("  [%s] pass=%.1f%% trans=%.3f fast_skip=%u prefer_allpass=%u code=%zuB/%zuB\n",
                    dist_names[d], plan.sampled_pass_rate * 100.0, plan.sampled_transition_rate,
                    plan.enable_fast_skip, plan.prefer_allpass_kernel,
                    eng.allpass_bytes(), eng.filtered_bytes());

        alignas(64) Q1Result ref{};
        for (uint32_t nt : {1u, 4u}) {
            auto emit = [&](const char* name, double ms, const Q1Result& r, bool is_ref) {
                if (is_ref) ref = r;
                else if (!same_groups(ref, r)) {
                    ++mismatches;
                    std::fprintf(stderr, "MISMATCH %s %uT %s\n", dist_names[d], nt, name);
                }
                const double mrows = (static_cast<double>(rows_n) / 1e6) / (ms / 1e3);
                const double gbs   = logical_gb / (ms / 1e3);
                char mstr[32];
                std::snprintf(mstr, sizeof(mstr), "%" PRIu64 "/%" PRIu64 "/%" PRIu64,
                              r.morsels_all_pass, r.morsels_filtered, r.morsels_pruned);
                std::printf("| %-19s | %uT | %-24s | %9.2f | %7.0f | %9.2f | %11s |\n",
                            dist_names[d], nt, name, ms, mrows, gbs, mstr);
                rows.push_back({dist_names[d], nt, name, ms, mrows, gbs,
                                r.morsels_all_pass, r.morsels_filtered, r.morsels_pruned, nm});
            };

            alignas(64) Q1Result res{};
            const double t_naive = bench_median_ms([&](Q1Result& out) {
                run_parallel(rows_n, nt, [&](size_t lo, size_t hi, Q1Result& acc) {
                    q1_naive_range(b, OURO_Q1_SHIPDATE_HI, lo, hi, acc);
                }, out);
            }, res);
            emit("Naive Static -O3", t_naive, res, nt == 1u);

            const double t_tuned = bench_median_ms([&](Q1Result& out) {
                run_parallel(rows_n, nt, [&](size_t lo, size_t hi, Q1Result& acc) {
                    q1_tuned_range(tbl.date, tbl.rf, tbl.ls, tbl.qty, tbl.price, tbl.disc, tbl.tax,
                                   OURO_Q1_SHIPDATE_HI, lo, hi, acc);
                }, out);
            }, res);
            emit("Tuned -O3 __restrict__", t_tuned, res, false);

            const double t_off = bench_median_ms([&](Q1Result& out) {
                eng.run_table(b, zms.data(), nm, false, nt, out);
            }, res);
            emit("Ouro-Evo v2 Q1 (ZM OFF)", t_off, res, false);

            const double t_on = bench_median_ms([&](Q1Result& out) {
                eng.run_table(b, zms.data(), nm, true, nt, out);
            }, res);
            emit("Ouro-Evo v2 Q1 (ZM ON)", t_on, res, false);
        }
    }

    // Write bench_q1.json
    std::ofstream jf("bench_q1.json");
    jf << "{\n  \"version\": \"2.0.0-exp2-tpchq1\",\n  \"rows_n\": " << rows_n
       << ",\n  \"avx512f\": " << (cpu_has_avx512f() ? "true" : "false")
       << ",\n  \"mismatches\": " << mismatches
       << ",\n  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"dist\": \"" << r.dist << "\", \"threads\": " << r.threads
           << ", \"backend\": \"" << r.backend << "\", \"ms\": " << r.ms
           << ", \"mrows_s\": " << r.mrows_s << ", \"gbs\": " << r.gbs
           << ", \"all_pass\": " << r.allpass << ", \"filtered\": " << r.filtered
           << ", \"pruned\": " << r.pruned << ", \"total_morsels\": " << r.total_morsels << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    std::printf("Wrote bench_q1.json (%zu rows, %" PRIu64 " mismatches).\n", rows.size(), mismatches);

    zig_q1_arena_deinit();
    return mismatches == 0 ? 0 : 1;
}
