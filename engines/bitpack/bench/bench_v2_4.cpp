#include "ir.h"
#include "bitpack_jit.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace ouro::v24;
using Clock = std::chrono::steady_clock;

namespace {

constexpr size_t N_ROWS = 100'000'000ULL;

double median3(double a, double b, double c) {
    double v[3] = {a, b, c};
    std::sort(v, v + 3);
    return v[1];
}

BPColumn pack_col_timed(const int32_t* src, size_t n, int32_t base_i32, uint8_t bw, double& pack_ms) {
    BPColumn col{};
    col.base_i32 = base_i32;
    col.bit_width = bw;
    col.num_rows = n;
    col.num_blocks = (n + OURO_BP_BLOCK_ROWS - 1) / OURO_BP_BLOCK_ROWS;
    col.byte_size = ouro_zig_bitpack_calc_bytes(n, bw);
    col.data = static_cast<uint32_t*>(ouro_zig_alloc_64(col.byte_size));
    if (!col.data) { std::fprintf(stderr, "OOM packing col\n"); std::abort(); }
    auto t0 = Clock::now();
    int32_t rc = ouro_zig_bitpack_encode_i32(src, n, base_i32, bw, col.data, col.byte_size / sizeof(uint32_t));
    auto t1 = Clock::now();
    if (rc != OURO_OK) { std::fprintf(stderr, "pack fail %d\n", rc); std::abort(); }
    pack_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return col;
}

void free_col(BPColumn& c) {
    if (c.data) { ouro_zig_free_64(c.data, c.byte_size); c.data = nullptr; }
    c.byte_size = 0;
}

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

Q6Result uncomp_q6_o3(const int32_t* date, const int32_t* disc, const int32_t* qty,
                      const int32_t* price, size_t n, const BPQ6Params& p, size_t threads) {
    auto run_slice = [&](size_t s, size_t e) -> Q6Result {
        int64_t rev = 0;
        uint64_t m = 0;
        for (size_t i = s; i < e; ++i) {
            const bool ok = (date[i] >= p.date_lo) & (date[i] < p.date_hi) &
                            (disc[i] >= p.disc_lo) & (disc[i] <= p.disc_hi) &
                            (qty[i] < p.qty_hi);
            if (ok) {
                rev += static_cast<int64_t>(price[i]) * static_cast<int64_t>(disc[i]);
                ++m;
            }
        }
        return Q6Result{rev, m, 0, 0, {}};
    };
    if (threads == 1) return run_slice(0, n);
    std::vector<Q6Result> res(threads);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t) {
        size_t s = (n * t) / threads;
        size_t e = (n * (t + 1)) / threads;
        pool.emplace_back([&, t, s, e]() { res[t] = run_slice(s, e); });
    }
    for (auto& th : pool) th.join();
    Q6Result tot{};
    for (const auto& r : res) { tot.revenue += r.revenue; tot.matched_rows += r.matched_rows; }
    return tot;
}

Q1Result uncomp_q1_o3(const int32_t* date, const int32_t* qty, const int32_t* price,
                      const int32_t* disc, const int32_t* tax, const uint8_t* gid,
                      size_t n, const BPQ1Params& p, size_t threads) {
    auto run_slice = [&](size_t s, size_t e) -> Q1Result {
        Q1Result r{};
        __extension__ using ouro_i128 = __int128;
        ouro_i128 ch[OURO_Q1_NUM_GROUPS] = {};
        for (size_t i = s; i < e; ++i) {
            if (date[i] > p.date_hi_incl) continue;
            const size_t g = gid[i];
            const int64_t q = qty[i];
            const int64_t pr = price[i];
            const int64_t fd = 100 - disc[i];
            const int64_t ft = 100 + tax[i];
            r.sum_qty[g] += q;
            r.sum_base_price[g] += pr;
            r.sum_disc_price[g] += pr * fd;
            ch[g] += static_cast<ouro_i128>(pr) * static_cast<ouro_i128>(fd) * static_cast<ouro_i128>(ft);
            r.count[g] += 1;
        }
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
            r.sum_charge[g].lo = static_cast<uint64_t>(ch[g]);
            r.sum_charge[g].hi = static_cast<int64_t>(ch[g] >> 64);
        }
        return r;
    };
    if (threads == 1) return run_slice(0, n);
    std::vector<Q1Result> locals(threads);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t) {
        size_t s = (n * t) / threads;
        size_t e = (n * (t + 1)) / threads;
        pool.emplace_back([&, t, s, e]() { locals[t] = run_slice(s, e); });
    }
    for (auto& th : pool) th.join();
    Q1Result tot{};
    for (const auto& l : locals) merge_q1(tot, l);
    return tot;
}

void bench_q6(const BitPackEngine& eng_const) {
    BitPackEngine& eng = const_cast<BitPackEngine&>(eng_const);
    std::printf("\n--- Benchmark 1: Q6-Uniform-100M (100,000,000 rows, no ZM pruning) ---\n");
    std::vector<int32_t> date(N_ROWS), disc(N_ROWS), qty(N_ROWS), price(N_ROWS);

    // Parallel deterministic generation
    const size_t gen_t = 4;
    {
        std::vector<std::thread> pool;
        for (size_t t = 0; t < gen_t; ++t) {
            size_t s = (N_ROWS * t) / gen_t, e = (N_ROWS * (t + 1)) / gen_t;
            pool.emplace_back([&, t, s, e]() {
                uint64_t st = 0x123456789ABCDEFULL + t * 1000003ULL;
                for (size_t i = s; i < e; ++i) {
                    uint64_t r = splitmix64(st);
                    date[i]  = 19920101 + static_cast<int32_t>(r % 2557);
                    disc[i]  = static_cast<int32_t>((r >> 12) % 11);
                    qty[i]   = 1 + static_cast<int32_t>((r >> 16) % 50);
                    price[i] = 90000 + static_cast<int32_t>((r >> 22) % 1000000);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // 19920101 + [0..2556] day-offset domain: 365-day window [730..1095) = 14.3% date pass (~1.8% total Q6)
    BPQ6Params qp{19920831, 19921196, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, 0, 0, {}};
    const BPColMeta meta[4] = {
        {19920101, 12, {0,0,0}, 19920101, 19922657},
        {0,         4, {0,0,0}, 0,        10},
        {1,         6, {0,0,0}, 1,        50},
        {90000,    20, {0,0,0}, 90000,    1089999},
    };
    BPQ6Plan plan{};
    ouro_bp_plan_q6_from_meta(meta, &qp, &plan);
    if (eng.compile_q6(plan) != OURO_OK) { std::fprintf(stderr, "compile_q6 failed\n"); std::abort(); }

    double pack_ms = 0.0;
    BPQ6Batch batch{};
    batch.date  = pack_col_timed(date.data(),  N_ROWS, meta[0].base_i32, meta[0].bit_width, pack_ms);
    batch.disc  = pack_col_timed(disc.data(),  N_ROWS, meta[1].base_i32, meta[1].bit_width, pack_ms);
    batch.qty   = pack_col_timed(qty.data(),   N_ROWS, meta[2].base_i32, meta[2].bit_width, pack_ms);
    batch.price = pack_col_timed(price.data(), N_ROWS, meta[3].base_i32, meta[3].bit_width, pack_ms);
    batch.num_rows = N_ROWS;
    batch.num_blocks = batch.date.num_blocks;

    const double raw_gb = static_cast<double>(N_ROWS * 16ULL) / 1e9;
    const double pk_bytes = static_cast<double>(batch.date.byte_size + batch.disc.byte_size +
                                                batch.qty.byte_size + batch.price.byte_size);
    const double pk_gb = pk_bytes / 1e9;
    std::printf("Q6 Footprint: raw=%.3f GB  packed=%.3f GB (%.2f MB)  ratio=%.2fx  Zig pack=%.1f ms\n",
                raw_gb, pk_gb, pk_bytes / (1024.0 * 1024.0), raw_gb / pk_gb, pack_ms);

    Q6Result ref{};
    for (size_t threads : {size_t{1}, size_t{4}}) {
        // Warmup + 3 timed runs (uncompressed -O3)
        ref = uncomp_q6_o3(date.data(), disc.data(), qty.data(), price.data(), N_ROWS, qp, threads);
        double u_ms[3];
        for (int k = 0; k < 3; ++k) {
            auto t0 = Clock::now();
            auto r = uncomp_q6_o3(date.data(), disc.data(), qty.data(), price.data(), N_ROWS, qp, threads);
            auto t1 = Clock::now();
            if (r.revenue != ref.revenue) std::abort();
            u_ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double u_med = median3(u_ms[0], u_ms[1], u_ms[2]);

        // Bit-packed AVX-512F JIT
        auto jr0 = eng.run_q6(batch, plan, threads, false);
        if (jr0.revenue != ref.revenue || jr0.matched_rows != ref.matched_rows) {
            std::fprintf(stderr, "Q6 MISMATCH!\n"); std::abort();
        }
        double p_ms[3];
        for (int k = 0; k < 3; ++k) {
            auto t0 = Clock::now();
            auto r = eng.run_q6(batch, plan, threads, false);
            auto t1 = Clock::now();
            if (r.revenue != ref.revenue) std::abort();
            p_ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double p_med = median3(p_ms[0], p_ms[1], p_ms[2]);

        std::printf("  %zuT  Uncomp -O3: %6.2f ms (%5.1f GB/s)  |  BitPack JIT: %6.2f ms (%5.1f GB/s eff, %5.1f GB/s raw_pk)  |  %.2fx speedup  mm=0\n",
                    threads, u_med, raw_gb / (u_med / 1e3),
                    p_med, raw_gb / (p_med / 1e3), pk_gb / (p_med / 1e3), u_med / p_med);
    }

    free_col(batch.date); free_col(batch.disc);
    free_col(batch.qty);  free_col(batch.price);
}

void bench_q1(const BitPackEngine& eng_const) {
    BitPackEngine& eng = const_cast<BitPackEngine&>(eng_const);
    std::printf("\n--- Benchmark 2: Q1-Unsorted97%%-100M (100,000,000 rows, no ZM pruning) ---\n");
    std::vector<int32_t> date(N_ROWS), qty(N_ROWS), price(N_ROWS), disc(N_ROWS), tax(N_ROWS);
    std::vector<uint8_t> gid_u8(N_ROWS);

    const size_t gen_t = 4;
    {
        std::vector<std::thread> pool;
        for (size_t t = 0; t < gen_t; ++t) {
            size_t s = (N_ROWS * t) / gen_t, e = (N_ROWS * (t + 1)) / gen_t;
            pool.emplace_back([&, t, s, e]() {
                uint64_t st = 0xCAFEBABE1234567ULL + t * 999983ULL;
                for (size_t i = s; i < e; ++i) {
                    uint64_t r = splitmix64(st);
                    // ~97% pass date <= 19980902 (approx offset 2436 / 2510)
                    date[i]  = 19920101 + static_cast<int32_t>(r % 2510);
                    qty[i]   = 1 + static_cast<int32_t>((r >> 12) % 50);
                    price[i] = 90000 + static_cast<int32_t>((r >> 18) % 1000000);
                    disc[i]  = static_cast<int32_t>((r >> 38) % 11);
                    tax[i]   = static_cast<int32_t>((r >> 44) % 9);
                    gid_u8[i]= static_cast<uint8_t>((r >> 50) % 6);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    BPQ1Params p1{19922536, 0, {}}; // ~97% selectivity within [19920101, 19922610]
    const BPColMeta meta[6] = {
        {19920101, 12, {0,0,0}, 19920101, 19922610},
        {1,         6, {0,0,0}, 1,        50},
        {90000,    20, {0,0,0}, 90000,    1089999},
        {0,         4, {0,0,0}, 0,        10},
        {0,         4, {0,0,0}, 0,        8},
        {0,         3, {0,0,0}, 0,        5},
    };
    BPQ1Plan plan{};
    ouro_bp_plan_q1_from_meta(meta, &p1, &plan);
    if (eng.compile_q1(plan) != OURO_OK) { std::fprintf(stderr, "compile_q1 failed\n"); std::abort(); }

    double pack_ms = 0.0;
    BPQ1Batch batch{};
    batch.date  = pack_col_timed(date.data(),  N_ROWS, meta[0].base_i32, meta[0].bit_width, pack_ms);
    batch.qty   = pack_col_timed(qty.data(),   N_ROWS, meta[1].base_i32, meta[1].bit_width, pack_ms);
    batch.price = pack_col_timed(price.data(), N_ROWS, meta[2].base_i32, meta[2].bit_width, pack_ms);
    batch.disc  = pack_col_timed(disc.data(),  N_ROWS, meta[3].base_i32, meta[3].bit_width, pack_ms);
    batch.tax   = pack_col_timed(tax.data(),   N_ROWS, meta[4].base_i32, meta[4].bit_width, pack_ms);
    // Pack uint8_t gid directly into 3-bit vertical stream in chunks (zero extra 400 MB buffer)
    {
        batch.gid.base_i32 = 0;
        batch.gid.bit_width = 3;
        batch.gid.num_rows = N_ROWS;
        batch.gid.num_blocks = (N_ROWS + OURO_BP_BLOCK_ROWS - 1) / OURO_BP_BLOCK_ROWS;
        batch.gid.byte_size = ouro_zig_bitpack_calc_bytes(N_ROWS, 3);
        batch.gid.data = static_cast<uint32_t*>(ouro_zig_alloc_64(batch.gid.byte_size));
        auto t0 = Clock::now();
        std::vector<int32_t> chunk(OURO_BP_BLOCK_ROWS * 64);
        for (size_t off = 0; off < N_ROWS; off += chunk.size()) {
            size_t cnt = std::min(chunk.size(), N_ROWS - off);
            for (size_t i = 0; i < cnt; ++i) chunk[i] = gid_u8[off + i];
            size_t blk_off = (off / OURO_BP_BLOCK_ROWS) * 3 * OURO_BP_LANES;
            ouro_zig_bitpack_encode_i32(chunk.data(), cnt, 0, 3,
                                        batch.gid.data + blk_off,
                                        batch.gid.byte_size / sizeof(uint32_t) - blk_off);
        }
        auto t1 = Clock::now();
        pack_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    batch.num_rows = N_ROWS;
    batch.num_blocks = batch.date.num_blocks;

    // 5 x i32 + 2 x i8 (rf, ls) = 22 B/row = 2.20 GB raw logical TPC-H Q1 footprint
    const double raw_gb = static_cast<double>(N_ROWS * 22ULL) / 1e9;
    const double pk_bytes = static_cast<double>(batch.date.byte_size + batch.qty.byte_size +
                                                batch.price.byte_size + batch.disc.byte_size +
                                                batch.tax.byte_size + batch.gid.byte_size);
    const double pk_gb = pk_bytes / 1e9;
    std::printf("Q1 Footprint: raw=%.3f GB  packed=%.3f GB (%.2f MB)  ratio=%.2fx  Zig pack=%.1f ms\n",
                raw_gb, pk_gb, pk_bytes / (1024.0 * 1024.0), raw_gb / pk_gb, pack_ms);

    for (size_t threads : {size_t{1}, size_t{4}}) {
        Q1Result ref = uncomp_q1_o3(date.data(), qty.data(), price.data(), disc.data(), tax.data(),
                                    gid_u8.data(), N_ROWS, p1, threads);
        double u_ms[3];
        for (int k = 0; k < 3; ++k) {
            auto t0 = Clock::now();
            auto r = uncomp_q1_o3(date.data(), qty.data(), price.data(), disc.data(), tax.data(),
                                  gid_u8.data(), N_ROWS, p1, threads);
            auto t1 = Clock::now();
            for (int g = 0; g < 6; ++g) if (r.count[g] != ref.count[g]) std::abort();
            u_ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double u_med = median3(u_ms[0], u_ms[1], u_ms[2]);

        auto jr0 = eng.run_q1(batch, plan, threads, false);
        for (int g = 0; g < 6; ++g) {
            if (jr0.count[g] != ref.count[g] || jr0.sum_qty[g] != ref.sum_qty[g] ||
                jr0.sum_base_price[g] != ref.sum_base_price[g] ||
                jr0.sum_disc_price[g] != ref.sum_disc_price[g] ||
                jr0.sum_charge[g].lo != ref.sum_charge[g].lo ||
                jr0.sum_charge[g].hi != ref.sum_charge[g].hi) {
                std::fprintf(stderr, "Q1 MISMATCH group %d!\n", g);
                std::abort();
            }
        }
        double p_ms[3];
        for (int k = 0; k < 3; ++k) {
            auto t0 = Clock::now();
            auto r = eng.run_q1(batch, plan, threads, false);
            auto t1 = Clock::now();
            if (r.count[0] != ref.count[0]) std::abort();
            p_ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        double p_med = median3(p_ms[0], p_ms[1], p_ms[2]);

        std::printf("  %zuT  Uncomp -O3: %6.2f ms (%5.1f GB/s)  |  BitPack JIT: %6.2f ms (%5.1f GB/s eff, %5.1f GB/s raw_pk)  |  %.2fx speedup  mm=0\n",
                    threads, u_med, raw_gb / (u_med / 1e3),
                    p_med, raw_gb / (p_med / 1e3), pk_gb / (p_med / 1e3), u_med / p_med);
    }

    free_col(batch.date); free_col(batch.qty); free_col(batch.price);
    free_col(batch.disc); free_col(batch.tax); free_col(batch.gid);
}

} // namespace

int main() {
    BitPackEngine eng;
    if (eng.init() != OURO_OK) { std::fprintf(stderr, "init failed\n"); return 1; }
    std::printf("=== Ouroboros-Evo v2.4 100M-Row Benchmark (AVX-512F=%d) ===\n",
                eng.caps.usable_avx512() ? 1 : 0);
    bench_q6(eng);
    bench_q1(eng);
    return 0;
}
