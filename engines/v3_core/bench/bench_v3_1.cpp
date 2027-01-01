#include "v3_ir.h"
#include "v3_jit.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::v31;

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

template <typename Fn>
static double bench_median_ms(Fn&& fn, int runs = 3) {
    std::vector<double> ts;
    ts.reserve(runs);
    // 1 warmup
    fn();
    for (int i = 0; i < runs; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[runs / 2];
}

static uint64_t popcount_bitset(const uint64_t* bs, size_t n) {
    uint64_t cnt = 0;
    const size_t full = n / 64;
    for (size_t i = 0; i < full; ++i) cnt += static_cast<uint64_t>(__builtin_popcountll(bs[i]));
    const size_t rem = n & 63;
    if (rem) cnt += static_cast<uint64_t>(__builtin_popcountll(bs[full] & ((1ULL << rem) - 1ULL)));
    return cnt;
}

static V3ColDesc desc_of(const V3Column& c) {
    V3ColDesc d{};
    d.base_i64 = c.base_i64;
    d.min_i64 = c.col_min_i64;
    d.max_i64 = c.col_max_i64;
    d.min_f64 = c.col_min_f64;
    d.max_f64 = c.col_max_f64;
    d.col_type = c.col_type;
    d.bit_width = c.bit_width;
    d.alp_e = c.alp_e;
    d.alp_f = c.alp_f;
    d.has_null = c.has_any_null;
    d.has_exc = c.has_any_exc;
    return d;
}

int main(int argc, char** argv) {
    size_t N = 100'000'000ULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0) {
            N = static_cast<size_t>(std::strtoull(argv[i + 1], nullptr, 10));
        }
    }

    V3Engine eng{};
    if (eng.init() != OURO_V3_OK) {
        std::fprintf(stderr, "engine init failed\n");
        return 1;
    }

    // Mixed-type schema: date(i32,12b), category(i32,4b), qty(i32,6b), price(ALP f64,2dec), discount(ALP f64,2dec), 5% NULLs
    const double raw_bytes = static_cast<double>(N) * (4.0 + 4.0 + 4.0 + 8.0 + 8.0) + static_cast<double>((N + 63) / 64 * 8);
    std::printf("Ouroboros-Evo v3.1 Benchmark | rows=%zu | raw=%.2f GB | AVX-512F+DQ=%d | ZM=OFF\n",
                N, raw_bytes / 1e9, eng.caps.usable_avx512() ? 1 : 0);

    // Filter: date in [DATE_BASE+256, DATE_BASE+1791] AND category == 3 AND qty < 24 AND discount BETWEEN 0.03 AND 0.08
    // Notice: price has 5% NULLs (null_bitmap != nullptr), so NULL price excluded from SUM_PROD(price * discount)
    const int32_t DATE_BASE = 19920101;
    const int32_t DATE_LO   = DATE_BASE + 256;
    const int32_t DATE_HI   = DATE_BASE + 1791;
    const int32_t CAT_EQ    = 3;
    const int32_t QTY_LT    = 24;
    const double  DISC_LO   = 0.03;
    const double  DISC_HI   = 0.08;

    // Step 1: Allocate & populate raw columns (RAM-safe: free right after packing!)
    std::vector<int32_t> raw_date(N), raw_cat(N), raw_qty(N);
    std::vector<double>  raw_price(N), raw_disc(N);
    const size_t nwords = (N + 63) / 64;
    std::vector<uint64_t> raw_null(nwords, ~0ULL);

    const size_t gen_threads = std::max<size_t>(1, std::min<size_t>(4, N / 100000 + 1));
    {
        std::vector<std::thread> pool;
        for (size_t t = 0; t < gen_threads; ++t) {
            const size_t rs = (N * t) / gen_threads;
            const size_t re = (N * (t + 1)) / gen_threads;
            pool.emplace_back([&, t, rs, re]() {
                uint64_t s = 0x123456789ABCDEF0ULL ^ (t * 0x9e3779b97f4a7c15ULL);
                for (size_t i = rs; i < re; ++i) {
                    const uint64_t r = splitmix64(s);
                    raw_date[i]  = DATE_BASE + static_cast<int32_t>(r & 0x7FFu); // 2048 values -> 11/12b
                    if ((r & 0xFFFu) > 3000) raw_date[i] = DATE_BASE + 2555;
                    raw_cat[i]   = static_cast<int32_t>((r >> 12) & 0xFu);       // 4b
                    raw_qty[i]   = static_cast<int32_t>(((r >> 16) % 50u) + 1u); // 6b
                    raw_price[i] = static_cast<double>(((r >> 24) % 9000u) + 100u) / 100.0; // 1.00..90.99 (ALP 2dec)
                    raw_disc[i]  = static_cast<double>((r >> 40) % 11u) / 100.0;           // 0.00..0.10 (ALP 2dec)
                }
            });
        }
        for (auto& th : pool) th.join();
        // Set 5% NULLs on price bitmap serially to avoid bit-word contention
        uint64_t ns = 0xF0E1D2C3B4A59687ULL;
        for (size_t i = 0; i < N; ++i) {
            if ((splitmix64(ns) % 20u) == 0u) raw_null[i >> 6] &= ~(1ULL << (i & 63));
        }
    }

    // Step 2: Uncompressed -O3 Baselines (1T & 4T)
    auto uncomp_agg = [&](size_t nt, uint64_t& out_cnt, double& out_sum_prod) {
        std::vector<uint64_t> lcnt(nt, 0);
        std::vector<double>   lprod(nt, 0.0);
        auto worker = [&](size_t t) {
            const size_t rs = (N * t) / nt;
            const size_t re = (N * (t + 1)) / nt;
            uint64_t c = 0;
            double sp = 0.0;
            for (size_t i = rs; i < re; ++i) {
                const bool pass = (raw_date[i] >= DATE_LO && raw_date[i] <= DATE_HI) &&
                                  (raw_cat[i] == CAT_EQ) &&
                                  (raw_qty[i] < QTY_LT) &&
                                  (raw_disc[i] >= DISC_LO && raw_disc[i] <= DISC_HI);
                if (pass) {
                    c += 1;
                    if ((raw_null[i >> 6] >> (i & 63)) & 1ULL) {
                        sp += raw_price[i] * raw_disc[i];
                    }
                }
            }
            lcnt[t] = c;
            lprod[t] = sp;
        };
        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> pool;
            for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
        out_cnt = 0; out_sum_prod = 0.0;
        for (size_t t = 0; t < nt; ++t) { out_cnt += lcnt[t]; out_sum_prod += lprod[t]; }
    };

    std::vector<uint64_t> bs_buf(nwords, 0);
    auto uncomp_bitset = [&](size_t nt, uint64_t& out_pop) {
        auto worker = [&](size_t t) {
            const size_t w0 = (nwords * t) / nt;
            const size_t w1 = (nwords * (t + 1)) / nt;
            for (size_t w = w0; w < w1; ++w) {
                uint64_t mask = 0;
                const size_t base = w * 64;
                const size_t lim = std::min<size_t>(64, N - base);
                for (size_t k = 0; k < lim; ++k) {
                    const size_t i = base + k;
                    const bool pass = (raw_date[i] >= DATE_LO && raw_date[i] <= DATE_HI) &&
                                      (raw_cat[i] == CAT_EQ) &&
                                      (raw_qty[i] < QTY_LT) &&
                                      (raw_disc[i] >= DISC_LO && raw_disc[i] <= DISC_HI);
                    mask |= static_cast<uint64_t>(pass) << k;
                }
                bs_buf[w] = mask;
            }
        };
        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> pool;
            for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
        out_pop = popcount_bitset(bs_buf.data(), N);
    };

    uint64_t ref_cnt = 0, ref_pop = 0;
    double ref_prod = 0.0;
    const double u_agg_1t = bench_median_ms([&]() { uncomp_agg(1, ref_cnt, ref_prod); });
    const double u_agg_4t = bench_median_ms([&]() { uncomp_agg(4, ref_cnt, ref_prod); });
    const double u_bs_1t  = bench_median_ms([&]() { uncomp_bitset(1, ref_pop); });
    const double u_bs_4t  = bench_median_ms([&]() { uncomp_bitset(4, ref_pop); });

    // Step 3: Pack ONE column at a time & FREE raw immediately (stays <= ~3.05 GB in 3.4 GiB sandbox!)
    V3Table tbl{};
    tbl.num_cols = 5;
    tbl.num_rows = N;
    tbl.num_blocks = (N + OURO_V3_BLOCK_ROWS - 1) / OURO_V3_BLOCK_ROWS;

    auto t_pk0 = std::chrono::steady_clock::now();
    if (ouro_v3_pack_i32(raw_date.data(), nullptr, N, &tbl.cols[0]) != OURO_V3_OK) return 2;
    std::vector<int32_t>().swap(raw_date);

    if (ouro_v3_pack_i32(raw_cat.data(), nullptr, N, &tbl.cols[1]) != OURO_V3_OK) return 2;
    std::vector<int32_t>().swap(raw_cat);

    if (ouro_v3_pack_i32(raw_qty.data(), nullptr, N, &tbl.cols[2]) != OURO_V3_OK) return 2;
    std::vector<int32_t>().swap(raw_qty);

    if (ouro_v3_pack_f64_alp(raw_price.data(), raw_null.data(), N, &tbl.cols[3]) != OURO_V3_OK) return 2;
    std::vector<double>().swap(raw_price);
    std::vector<uint64_t>().swap(raw_null);

    if (ouro_v3_pack_f64_alp(raw_disc.data(), nullptr, N, &tbl.cols[4]) != OURO_V3_OK) return 2;
    std::vector<double>().swap(raw_disc);
    const double pack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pk0).count();

    size_t packed_bytes = 0;
    for (int c = 0; c < 5; ++c) packed_bytes += tbl.cols[c].data_bytes + tbl.cols[c].null_bytes;
    const double ratio = raw_bytes / static_cast<double>(packed_bytes);
    std::printf("Packed: %.2f MB (ratio=%.2fx, pack_ms=%.1f ms) | widths=[%u,%u,%u,%u,%u]\n",
                static_cast<double>(packed_bytes) / 1e6, ratio, pack_ms,
                tbl.cols[0].bit_width, tbl.cols[1].bit_width, tbl.cols[2].bit_width,
                tbl.cols[3].bit_width, tbl.cols[4].bit_width);

    // Step 4: Compile plans (Rust planner + Direct-to-EVEX micro-JIT)
    auto make_filter_spec = [&](uint8_t mode, uint8_t agg) {
        V3ExprSpec s{};
        s.num_cols = 5;
        for (int c = 0; c < 5; ++c) s.cols[c] = desc_of(tbl.cols[c]);
        s.num_preds = 4;
        s.preds[0].col_idx = 0; s.preds[0].op = OURO_V3_OP_BETWEEN; s.preds[0].lo_i64 = DATE_LO; s.preds[0].hi_i64 = DATE_HI;
        s.preds[1].col_idx = 1; s.preds[1].op = OURO_V3_OP_EQ;      s.preds[1].lo_i64 = CAT_EQ;
        s.preds[2].col_idx = 2; s.preds[2].op = OURO_V3_OP_LT;      s.preds[2].lo_i64 = QTY_LT;
        s.preds[3].col_idx = 4; s.preds[3].op = OURO_V3_OP_BETWEEN; s.preds[3].is_f64 = 1; s.preds[3].lo_f64 = DISC_LO; s.preds[3].hi_f64 = DISC_HI;
        s.num_nodes = 7;
        s.nodes[0] = {OURO_V3_NODE_LEAF, 0, 0, 0};
        s.nodes[1] = {OURO_V3_NODE_LEAF, 1, 0, 0};
        s.nodes[2] = {OURO_V3_NODE_LEAF, 2, 0, 0};
        s.nodes[3] = {OURO_V3_NODE_LEAF, 3, 0, 0};
        s.nodes[4] = {OURO_V3_NODE_AND, 0, 1, 0};
        s.nodes[5] = {OURO_V3_NODE_AND, 2, 3, 0};
        s.nodes[6] = {OURO_V3_NODE_AND, 4, 5, 0};
        s.root_node = 6;
        s.mode_flags = mode;
        s.agg_flags = agg;
        s.prod_col_a = 3;
        s.prod_col_b = 4;
        s.enable_zm = 0; // NO ZM pruning
        return s;
    };

    V3ExprSpec s_agg = make_filter_spec(OURO_V3_MODE_AGG, OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM_PROD);
    V3ExprSpec s_bs  = make_filter_spec(OURO_V3_MODE_EMIT_BITSET, 0);

    V3ExprPlan p_agg{}, p_bs{};
    if (ouro_v3_compile_plan(&s_agg, &p_agg) != OURO_V3_OK) return 3;
    if (ouro_v3_compile_plan(&s_bs, &p_bs) != OURO_V3_OK) return 3;

    // Benchmark 1: Multi-predicate filter + SUM_PROD(price * discount) + COUNT
    if (eng.compile_and_publish(p_agg) != OURO_V3_OK) return 4;
    const double compile_agg_us = eng.last_compile_us;
    V3AggResult r1{}, r4{};
    const double j_agg_1t = bench_median_ms([&]() { r1 = eng.execute(tbl, p_agg, nullptr, 1, false); });
    const double j_agg_4t = bench_median_ms([&]() { r4 = eng.execute(tbl, p_agg, nullptr, 4, false); });

    const bool ok_agg = (r1.count == ref_cnt) && (r4.count == ref_cnt) &&
                        (std::fabs(r1.sum_prod_f64 - ref_prod) <= 1e-6 * std::max(1.0, std::fabs(ref_prod))) &&
                        (std::fabs(r4.sum_prod_f64 - ref_prod) <= 1e-6 * std::max(1.0, std::fabs(ref_prod)));

    // Benchmark 2: EMIT_BITSET (100M rows -> 12.5 MB bitset)
    if (eng.compile_and_publish(p_bs) != OURO_V3_OK) return 4;
    const double compile_bs_us = eng.last_compile_us;
    uint64_t j_pop1 = 0, j_pop4 = 0;
    const double j_bs_1t = bench_median_ms([&]() { eng.execute(tbl, p_bs, bs_buf.data(), 1, false); j_pop1 = popcount_bitset(bs_buf.data(), N); });
    const double j_bs_4t = bench_median_ms([&]() { eng.execute(tbl, p_bs, bs_buf.data(), 4, false); j_pop4 = popcount_bitset(bs_buf.data(), N); });
    const bool ok_bs = (j_pop1 == ref_pop) && (j_pop4 == ref_pop) && (ref_pop == ref_cnt);

    std::printf("\n--- Benchmark 1: Filter + SUM_PROD(price*disc) + COUNT (ZM=OFF, compile=%.1f us) ---\n", compile_agg_us);
    std::printf("  1T Uncompressed -O3 : %7.2f ms | eff %5.2f GB/s\n", u_agg_1t, (raw_bytes / 1e9) / (u_agg_1t / 1e3));
    std::printf("  1T Evo v3.1 JIT     : %7.2f ms | eff %5.2f GB/s | speedup %.2fx | mm=%d\n",
                j_agg_1t, (raw_bytes / 1e9) / (j_agg_1t / 1e3), u_agg_1t / j_agg_1t, ok_agg ? 0 : 1);
    std::printf("  4T Uncompressed -O3 : %7.2f ms | eff %5.2f GB/s\n", u_agg_4t, (raw_bytes / 1e9) / (u_agg_4t / 1e3));
    std::printf("  4T Evo v3.1 JIT     : %7.2f ms | eff %5.2f GB/s | speedup %.2fx | mm=%d\n",
                j_agg_4t, (raw_bytes / 1e9) / (j_agg_4t / 1e3), u_agg_4t / j_agg_4t, ok_agg ? 0 : 1);
    std::printf("  ref_cnt=%llu  ref_sum_prod=%.4f  jit_sum_prod=%.4f\n",
                (unsigned long long)ref_cnt, ref_prod, r4.sum_prod_f64);

    std::printf("\n--- Benchmark 2: EMIT_BITSET (100M -> 12.5 MB, ZM=OFF, compile=%.1f us) ---\n", compile_bs_us);
    std::printf("  1T Uncompressed -O3 : %7.2f ms | eff %5.2f GB/s\n", u_bs_1t, (raw_bytes / 1e9) / (u_bs_1t / 1e3));
    std::printf("  1T Evo v3.1 JIT     : %7.2f ms | eff %5.2f GB/s | speedup %.2fx | mm=%d\n",
                j_bs_1t, (raw_bytes / 1e9) / (j_bs_1t / 1e3), u_bs_1t / j_bs_1t, ok_bs ? 0 : 1);
    std::printf("  4T Uncompressed -O3 : %7.2f ms | eff %5.2f GB/s\n", u_bs_4t, (raw_bytes / 1e9) / (u_bs_4t / 1e3));
    std::printf("  4T Evo v3.1 JIT     : %7.2f ms | eff %5.2f GB/s | speedup %.2fx | mm=%d\n",
                j_bs_4t, (raw_bytes / 1e9) / (j_bs_4t / 1e3), u_bs_4t / j_bs_4t, ok_bs ? 0 : 1);

    for (int c = 0; c < 5; ++c) ouro_v3_free_column(&tbl.cols[c]);
    return (ok_agg && ok_bs) ? 0 : 5;
}
