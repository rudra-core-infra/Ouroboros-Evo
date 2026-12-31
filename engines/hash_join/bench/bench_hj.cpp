#include "hj_jit.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::hj;

namespace {

using Clock = std::chrono::steady_clock;

template <typename T>
T* alloc64(size_t n) {
    void* p = nullptr;
    size_t bytes = std::max<size_t>(64, n * sizeof(T));
    if (posix_memalign(&p, 64, bytes) != 0 || !p) std::abort();
    return static_cast<T*>(p);
}

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Baseline 1: Naive Static -O3 unpartitioned open-addressing hash join
HJResult naive_static_hj(const HJTableView& ht, const HJProbeBatch& batch,
                         int32_t date_lo, int32_t date_hi, bool apply_date,
                         size_t start, size_t end) {
    const uint64_t* __restrict__ slots = ht.slots;
    const uint32_t mask = ht.mask;
    const uint32_t shift = ht.shift;
    const uint32_t mult = ht.hash_mult;
    int64_t promo = 0, total = 0;
    uint64_t matched = 0;
    for (size_t i = start; i < end; ++i) {
        if (apply_date) {
            int32_t d = batch.l_shipdate[i];
            if (d < date_lo || d >= date_hi) continue;
        }
        int32_t key = batch.l_partkey[i];
        uint32_t uk = static_cast<uint32_t>(key);
        uint32_t idx = (uk * mult) >> shift;
        while (true) {
            uint64_t slot = slots[idx];
            uint32_t sk = static_cast<uint32_t>(slot);
            if (sk == 0) break;
            if (sk == uk) {
                int64_t dp = static_cast<int64_t>(batch.l_extendedprice[i]) *
                             static_cast<int64_t>(100 - batch.l_discount[i]);
                total += dp;
                if ((slot >> 32) == 1u) promo += dp;
                ++matched;
                break;
            }
            idx = (idx + 1u) & mask;
        }
    }
    HJResult r{};
    r.promo_rev = promo;
    r.total_rev = total;
    r.matched_rows = matched;
    return r;
}

HJResult run_naive_parallel(const HJTableView& ht, const HJProbeBatch& batch,
                            int32_t date_lo, int32_t date_hi, bool apply_date,
                            size_t threads) {
    if (threads <= 1) return naive_static_hj(ht, batch, date_lo, date_hi, apply_date, 0, batch.len);
    std::vector<HJResult> outs(threads);
    std::vector<std::thread> pool;
    size_t chunk = (batch.len + threads - 1) / threads;
    for (size_t t = 0; t < threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(batch.len, s + chunk);
        pool.emplace_back([&, t, s, e]() {
            if (s < e) outs[t] = naive_static_hj(ht, batch, date_lo, date_hi, apply_date, s, e);
        });
    }
    for (auto& th : pool) th.join();
    return HJEngine::merge_results(outs);
}

// Baseline 2: Tuned -O3 __restrict__ radix-partitioned C++20 hash join (no JIT)
HJResult tuned_radix_hj(const RadixHT& rht, const HJProbeBatch& batch,
                        int32_t date_lo, int32_t date_hi, bool apply_date,
                        size_t start, size_t end) {
    static constexpr size_t STAGE_CAP = 1024;
    const uint32_t np = rht.num_parts;
    const uint32_t mult = rht.hash_mult;
    const uint32_t rshift = 32u - rht.radix_bits;

    struct alignas(64) StageBuf {
        int32_t keys[STAGE_CAP];
        int32_t prices[STAGE_CAP];
        int32_t discs[STAGE_CAP];
        size_t  len = 0;
    };
    std::vector<StageBuf> stage(np);

    int64_t promo = 0, total = 0;
    uint64_t matched = 0;

    auto flush = [&](uint32_t pid) {
        StageBuf& s = stage[pid];
        const size_t n = s.len;
        if (n == 0) return;
        const uint64_t* __restrict__ slots = rht.parts[pid].slots;
        const uint32_t mask = rht.parts[pid].mask;
        const uint32_t shift = rht.parts[pid].shift;
        const uint32_t imult = rht.parts[pid].hash_mult;
        const int32_t* __restrict__ kp = s.keys;
        const int32_t* __restrict__ pp = s.prices;
        const int32_t* __restrict__ dp = s.discs;
        for (size_t i = 0; i < n; ++i) {
            uint32_t uk = static_cast<uint32_t>(kp[i]);
            uint32_t idx = (uk * imult) >> shift;
            while (true) {
                uint64_t slot = slots[idx];
                uint32_t sk = static_cast<uint32_t>(slot);
                if (sk == 0) break;
                if (sk == uk) {
                    int64_t rev = static_cast<int64_t>(pp[i]) * static_cast<int64_t>(100 - dp[i]);
                    total += rev;
                    if ((slot >> 32) == 1u) promo += rev;
                    ++matched;
                    break;
                }
                idx = (idx + 1u) & mask;
            }
        }
        s.len = 0;
    };

    const int32_t* __restrict__ keys = batch.l_partkey;
    const int32_t* __restrict__ dates = batch.l_shipdate;
    const int32_t* __restrict__ prices = batch.l_extendedprice;
    const int32_t* __restrict__ discs = batch.l_discount;

    for (size_t i = start; i < end; ++i) {
        if (apply_date) {
            int32_t d = dates[i];
            if (d < date_lo || d >= date_hi) continue;
        }
        int32_t k = keys[i];
        uint32_t pid = (static_cast<uint32_t>(k) * mult) >> rshift;
        StageBuf& s = stage[pid];
        s.keys[s.len] = k;
        s.prices[s.len] = prices[i];
        s.discs[s.len] = discs[i];
        if (++s.len == STAGE_CAP) flush(pid);
    }
    for (uint32_t pid = 0; pid < np; ++pid) flush(pid);

    HJResult r{};
    r.promo_rev = promo;
    r.total_rev = total;
    r.matched_rows = matched;
    return r;
}

HJResult run_tuned_parallel(const RadixHT& rht, const HJProbeBatch& batch,
                            int32_t date_lo, int32_t date_hi, bool apply_date,
                            size_t threads) {
    if (threads <= 1) return tuned_radix_hj(rht, batch, date_lo, date_hi, apply_date, 0, batch.len);
    std::vector<HJResult> outs(threads);
    std::vector<std::thread> pool;
    size_t chunk = (batch.len + threads - 1) / threads;
    for (size_t t = 0; t < threads; ++t) {
        size_t s = t * chunk;
        size_t e = std::min(batch.len, s + chunk);
        pool.emplace_back([&, t, s, e]() {
            if (s < e) outs[t] = tuned_radix_hj(rht, batch, date_lo, date_hi, apply_date, s, e);
        });
    }
    for (auto& th : pool) th.join();
    return HJEngine::merge_results(outs);
}

template <typename Fn>
double median_ms(Fn&& fn, HJResult& last_out) {
    last_out = fn(); // warmup
    double times[3];
    for (int i = 0; i < 3; ++i) {
        auto t0 = Clock::now();
        last_out = fn();
        auto t1 = Clock::now();
        times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(times, times + 3);
    return times[1];
}

struct BenchRow {
    std::string dist;
    size_t      build_rows = 0;
    size_t      threads = 1;
    uint32_t    radix_bits = 0;
    double      naive_ms = 0.0;
    double      tuned_ms = 0.0;
    double      evo_ms = 0.0;
    uint64_t    matched = 0;
    uint64_t    pruned = 0;
    uint64_t    mismatches = 0;
};

void fill_build(size_t build_n, std::vector<int32_t>& bkeys, std::vector<uint8_t>& bpromo) {
    bkeys.resize(build_n);
    bpromo.resize(build_n);
    uint64_t seed = 0xB01D0000ULL ^ build_n;
    for (size_t i = 0; i < build_n; ++i) {
        bkeys[i] = static_cast<int32_t>(i + 1);
        bpromo[i] = ((splitmix64(seed) % 100u) < 15u) ? 1u : 0u;
    }
}

void fill_probe_inplace(HJProbeBatch& batch, size_t n, size_t build_n, bool date_sorted) {
    uint64_t seed = 0x9E3779B9ULL ^ (n << 1) ^ (date_sorted ? 7ULL : 3ULL);
    int32_t* pk = const_cast<int32_t*>(batch.l_partkey);
    int32_t* sd = const_cast<int32_t*>(batch.l_shipdate);
    int32_t* pr = const_cast<int32_t*>(batch.l_extendedprice);
    int32_t* dc = const_cast<int32_t*>(batch.l_discount);

    // Date-sorted 1995-01..1996-12 (~5% inside [19950901, 19951001))
    for (size_t i = 0; i < n; ++i) {
        uint64_t r = splitmix64(seed);
        pk[i] = static_cast<int32_t>((r % build_n) + 1);
        if (date_sorted) {
            // Map row index monotonically across 20 buckets; bucket 10 = Sep 1995 (5%)
            size_t b = (i * 20) / n;
            if (b == 10) sd[i] = 19950901 + static_cast<int32_t>(r % 29);
            else if (b < 10) sd[i] = 19950101 + static_cast<int32_t>(b * 10 + (r % 20));
            else sd[i] = 19951001 + static_cast<int32_t>((b - 10) * 100 + (r % 20));
        } else {
            sd[i] = 19950915;
        }
        pr[i] = 1000 + static_cast<int32_t>((r >> 20) % 50000);
        dc[i] = static_cast<int32_t>((r >> 40) % 11);
    }
}

bool same_res(const HJResult& a, const HJResult& b) {
    return a.promo_rev == b.promo_rev &&
           a.total_rev == b.total_rev &&
           a.matched_rows == b.matched_rows;
}

} // namespace

int main(int argc, char** argv) {
    size_t probe_rows = 100000000ULL;
    std::string json_out = "bench_hj.json";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0) probe_rows = std::strtoull(argv[i + 1], nullptr, 10);
        else if (std::strcmp(argv[i], "--json") == 0) json_out = argv[i + 1];
    }

    HJEngine eng;
    if (eng.init() != OURO_OK) {
        std::fprintf(stderr, "HJEngine init failed\n");
        return 1;
    }

    std::printf("Ouroboros-Evo v2.0 Exp 3 Hash Join Benchmark (probe_rows=%zu, %.2f GB logical, AVX-512F=%d)\n",
                probe_rows, (static_cast<double>(probe_rows) * 16.0) / 1e9,
                eng.caps.usable_avx512() ? 1 : 0);

    // Single reusable 64B-aligned probe allocation (1.60 GB at 100M rows -> keeps RSS minimal!)
    int32_t* pk = alloc64<int32_t>(probe_rows);
    int32_t* sd = alloc64<int32_t>(probe_rows);
    int32_t* pr = alloc64<int32_t>(probe_rows);
    int32_t* dc = alloc64<int32_t>(probe_rows);
    HJProbeBatch batch{pk, sd, pr, dc, probe_rows, {0, 0, 0}};

    const size_t max_m = (probe_rows + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    std::vector<HJZoneMap> zms(max_m);

    struct DistCfg {
        const char* name;
        size_t build_rows;
        bool date_sorted;
        bool apply_date;
    };
    const DistCfg dists[] = {
        {"DistA-1M-FullProbe",     1000000, false, false},
        {"DistB-4M-FullProbe",     4000000, false, false},
        {"DistC-4M-Q14DateFilter", 4000000, true,  true},
    };

    std::vector<BenchRow> rows;
    size_t total_mismatches = 0;

    for (const auto& dc_cfg : dists) {
        std::vector<int32_t> bkeys;
        std::vector<uint8_t> bpromo;
        fill_build(dc_cfg.build_rows, bkeys, bpromo);

        CompactHT flat_ht;
        flat_ht.allocate_for(dc_cfg.build_rows);
        for (size_t i = 0; i < dc_cfg.build_rows; ++i) flat_ht.insert(bkeys[i], bpromo[i]);

        HJPlan plan{};
        ouro_hj_default_plan(static_cast<uint32_t>(dc_cfg.build_rows),
                             OURO_HJ_DATE_LO, OURO_HJ_DATE_HI,
                             dc_cfg.apply_date ? 1 : 0, &plan);

        RadixHT rht;
        rht.build(bkeys.data(), bpromo.data(), dc_cfg.build_rows, plan.radix_bits ? plan.radix_bits : 6);

        fill_probe_inplace(batch, probe_rows, dc_cfg.build_rows, dc_cfg.date_sorted);
        const size_t num_m = zig_hj_build_zone_maps(sd, probe_rows, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, zms.data(), max_m);

        for (size_t threads : {size_t{1}, size_t{4}}) {
            HJResult r_naive{}, r_tuned{}, r_evo{};
            double t_naive = median_ms([&]() {
                return run_naive_parallel(flat_ht.view(), batch, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, dc_cfg.apply_date, threads);
            }, r_naive);
            double t_tuned = median_ms([&]() {
                return run_tuned_parallel(rht, batch, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, dc_cfg.apply_date, threads);
            }, r_tuned);
            double t_evo = median_ms([&]() {
                return eng.run_parallel_radix(rht, batch, zms.data(), num_m, plan, dc_cfg.apply_date, threads);
            }, r_evo);

            uint64_t mm = (!same_res(r_naive, r_tuned) || !same_res(r_naive, r_evo)) ? 1 : 0;
            total_mismatches += mm;

            double gbps_evo = (static_cast<double>(probe_rows) * 16.0 / 1e9) / (t_evo / 1e3);
            std::printf("%-24s %zuT | Naive=%7.2f ms | Tuned=%7.2f ms | Evo=%7.2f ms (%.2fx vs Naive, %.2fx vs Tuned, %6.2f GB/s) | pruned=%llu mm=%llu\n",
                        dc_cfg.name, threads, t_naive, t_tuned, t_evo,
                        t_naive / t_evo, t_tuned / t_evo, gbps_evo,
                        (unsigned long long)r_evo.morsels_pruned,
                        (unsigned long long)mm);

            rows.push_back(BenchRow{
                dc_cfg.name, dc_cfg.build_rows, threads, plan.radix_bits,
                t_naive, t_tuned, t_evo, r_evo.matched_rows, r_evo.morsels_pruned, mm
            });
        }
    }

    std::ofstream jf(json_out);
    jf << "{\n  \"probe_rows\": " << probe_rows << ",\n"
       << "  \"logical_gb\": " << (static_cast<double>(probe_rows) * 16.0 / 1e9) << ",\n"
       << "  \"avx512f\": " << (eng.caps.usable_avx512() ? "true" : "false") << ",\n"
       << "  \"total_mismatches\": " << total_mismatches << ",\n"
       << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        jf << "    {\"dist\": \"" << r.dist << "\", \"build_rows\": " << r.build_rows
           << ", \"threads\": " << r.threads << ", \"radix_bits\": " << r.radix_bits
           << ", \"naive_ms\": " << r.naive_ms << ", \"tuned_ms\": " << r.tuned_ms
           << ", \"evo_ms\": " << r.evo_ms
           << ", \"speedup_vs_naive\": " << (r.naive_ms / r.evo_ms)
           << ", \"speedup_vs_tuned\": " << (r.tuned_ms / r.evo_ms)
           << ", \"gbps_evo\": " << ((static_cast<double>(probe_rows) * 16.0 / 1e9) / (r.evo_ms / 1e3))
           << ", \"matched\": " << r.matched
           << ", \"pruned\": " << r.pruned
           << ", \"mismatches\": " << r.mismatches << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";

    std::free(pk); std::free(sd); std::free(pr); std::free(dc);
    return total_mismatches == 0 ? 0 : 1;
}
