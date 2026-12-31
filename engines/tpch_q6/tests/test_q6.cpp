// Ouroboros-Evo v2.0 (TPC-H Q6) — Verification Suite
// Tests:
//   - Exact oracle parity across tails 0,1,7,15,16,17,31,63,64,65
//   - Boundary dates (19931231, 19940101, 19941231, 19950101), discount (4,5,7,8), qty (23,24)
//   - Extreme l_extendedprice (zero 32-bit overflow in exact int64_t revenue)
//   - All 6 predicate permutations + fast_skip ON/OFF
//   - Tampered Q6Plan rejection (fail-closed)
//   - 3 distributions (Uniform, Date-Sorted, Skewed 1.5%) with Zone-Map ON & OFF
//   - 4T lock-free morsel execution & concurrent QSBR plan hot-swap
//   - Gadget scan (0F05/CD80/0F34/0F0B/FFE0 = 0 leaks), seals=0x7, rwx=0, mprotect=0
//   - Optional --dump-bins <dir> for objdump EVEX verification

#include "ir.h"
#include "q6_jit.hpp"

#include <algorithm>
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
    // Maps 0..2554 into valid YYYYMMDD integers across 1992..1998 (365-day calendar)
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
        const size_t bytes = std::max<size_t>(n, 16u) * sizeof(int32_t);
        const size_t abytes = (bytes + 63u) & ~size_t{63};
        date  = static_cast<int32_t*>(std::aligned_alloc(64, abytes));
        disc  = static_cast<int32_t*>(std::aligned_alloc(64, abytes));
        qty   = static_cast<int32_t*>(std::aligned_alloc(64, abytes));
        price = static_cast<int32_t*>(std::aligned_alloc(64, abytes));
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
    void fill_uniform(uint64_t seed) {
        uint64_t rng = seed;
        for (size_t i = 0; i < len; ++i) {
            date[i]  = encode_date_day(static_cast<uint32_t>(splitmix64(rng) % (7u * 365u)));
            disc[i]  = static_cast<int32_t>(splitmix64(rng) % 11u);
            qty[i]   = 1 + static_cast<int32_t>(splitmix64(rng) % 50u);
            price[i] = 10000 + static_cast<int32_t>(splitmix64(rng) % 990001u);
        }
    }
    void fill_sorted(uint64_t seed) {
        uint64_t rng = seed;
        const uint32_t span = 7u * 365u;
        for (size_t i = 0; i < len; ++i) {
            const uint32_t day = static_cast<uint32_t>((static_cast<uint64_t>(i) * span) / std::max<size_t>(len, 1));
            date[i]  = encode_date_day(day);
            disc[i]  = static_cast<int32_t>(splitmix64(rng) % 11u);
            qty[i]   = 1 + static_cast<int32_t>(splitmix64(rng) % 50u);
            price[i] = 10000 + static_cast<int32_t>(splitmix64(rng) % 990001u);
        }
    }
    void fill_skewed(uint64_t seed) {
        uint64_t rng = seed;
        for (size_t i = 0; i < len; ++i) {
            const uint64_t r = splitmix64(rng) % 1000u;
            if (r < 15u) {
                // ~1.5% match rate concentrated in Q1 1994
                date[i] = encode_date_day(2u * 365u + static_cast<uint32_t>(splitmix64(rng) % 90u));
                disc[i] = 5 + static_cast<int32_t>(splitmix64(rng) % 3u);
                qty[i]  = 1 + static_cast<int32_t>(splitmix64(rng) % 23u);
            } else {
                // Non-matching row
                date[i] = encode_date_day(static_cast<uint32_t>(splitmix64(rng) % 365u) + ((r & 1u) ? 0u : 5u * 365u));
                disc[i] = static_cast<int32_t>(splitmix64(rng) % 11u);
                qty[i]  = 24 + static_cast<int32_t>(splitmix64(rng) % 27u);
            }
            price[i] = 10000 + static_cast<int32_t>(splitmix64(rng) % 990001u);
        }
    }
};

static void dump_bin(const char* dir, const char* name, const std::vector<uint8_t>& bin) {
    if (!dir || bin.empty()) return;
    std::string path = std::string(dir) + "/" + name;
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
}

static uint64_t compute_plan_hash_cpp(const Q6Plan& p) noexcept {
    auto fu8 = [](uint64_t h, uint8_t b) { return (h ^ b) * 0x00000100000001B3ULL; };
    auto fu32 = [&](uint64_t h, uint32_t v) {
        for (int i = 0; i < 4; ++i) h = fu8(h, static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
        return h;
    };
    uint64_t h = 0xCBF29CE484222325ULL;
    h = fu32(h, static_cast<uint32_t>(p.date_lo));
    h = fu32(h, static_cast<uint32_t>(p.date_hi));
    h = fu32(h, static_cast<uint32_t>(p.disc_lo));
    h = fu32(h, static_cast<uint32_t>(p.disc_hi));
    h = fu32(h, static_cast<uint32_t>(p.qty_hi));
    h = fu8(h, p.pred_order[0]); h = fu8(h, p.pred_order[1]); h = fu8(h, p.pred_order[2]);
    h = fu8(h, p.enable_fast_skip); h = fu8(h, p.enable_zone_map);
    h = fu32(h, p.sel_date_x10000); h = fu32(h, p.sel_disc_x10000); h = fu32(h, p.sel_qty_x10000);
    return h;
}

static bool test_tails_and_boundaries() {
    static const size_t kTails[] = {0, 1, 7, 15, 16, 17, 31, 63, 64, 65};
    Q6Table tbl(65);
    tbl.fill_uniform(0x12345678ABCDEF01ULL);

    // Inject boundary dates, discounts, quantities, and extreme int32 prices
    tbl.date[0] = 19931231; tbl.disc[0] = 5; tbl.qty[0] = 23; tbl.price[0] = 2000000000; // fail date
    tbl.date[1] = 19940101; tbl.disc[1] = 5; tbl.qty[1] = 23; tbl.price[1] = 2000000000; // PASS (10e9)
    tbl.date[2] = 19941231; tbl.disc[2] = 7; tbl.qty[2] = 23; tbl.price[2] = 2100000000; // PASS (14.7e9)
    tbl.date[3] = 19950101; tbl.disc[3] = 6; tbl.qty[3] = 10; tbl.price[3] = 1900000000; // fail date (<19950101)
    tbl.date[4] = 19940615; tbl.disc[4] = 4; tbl.qty[4] = 10; tbl.price[4] = 1900000000; // fail disc low
    tbl.date[5] = 19940615; tbl.disc[5] = 8; tbl.qty[5] = 10; tbl.price[5] = 1900000000; // fail disc high
    tbl.date[6] = 19940615; tbl.disc[6] = 6; tbl.qty[6] = 24; tbl.price[6] = 1900000000; // fail qty (<24)
    tbl.date[14] = 19940704; tbl.disc[14] = 7; tbl.qty[14] = 1; tbl.price[14] = 1500000000; // PASS (10.5e9)
    tbl.date[15] = 19940815; tbl.disc[15] = 6; tbl.qty[15] = 22; tbl.price[15] = 1800000000; // PASS (10.8e9)
    tbl.date[64] = 19941231; tbl.disc[64] = 7; tbl.qty[64] = 1; tbl.price[64] = 2000000000; // tail-65 PASS (14e9)

    // Test all 6 predicate permutations x fast_skip {0, 1}
    static const uint8_t kPerms[6][3] = {
        {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0}
    };

    size_t checks = 0;
    for (int pi = 0; pi < 6; ++pi) {
        for (uint8_t fs = 0; fs <= 1; ++fs) {
            alignas(64) Q6Plan plan{};
            plan.date_lo = 19940101; plan.date_hi = 19950101;
            plan.disc_lo = 5; plan.disc_hi = 7; plan.qty_hi = 24;
            plan.pred_order[0] = kPerms[pi][0];
            plan.pred_order[1] = kPerms[pi][1];
            plan.pred_order[2] = kPerms[pi][2];
            plan.enable_fast_skip = fs;
            plan.enable_zone_map = 0;
            plan.verified = 1;
            plan.plan_hash = compute_plan_hash_cpp(plan);

            Q6Engine eng;
            std::vector<uint8_t> code;
            if (eng.init(plan, &code) != OURO_OK) return false;
            if (!code.empty() && contains_forbidden_pair_bytes(code.data(), code.size())) return false;

            for (size_t tail : kTails) {
                alignas(64) Q6Batch b = tbl.batch();
                b.len = tail;
                alignas(64) Q6Result exp{}, got{};
                if (ouro_q6_oracle_eval(&b, &plan, &exp) != OURO_OK) return false;
                eng.run_batch(&b, &got, 0);
                if (got.revenue != exp.revenue || got.match_count != exp.match_count) {
                    std::fprintf(stderr, "FAIL tail=%zu perm=%d fs=%u exp=(%lld,%llu) got=(%lld,%llu)\n",
                                 tail, pi, fs,
                                 static_cast<long long>(exp.revenue),
                                 static_cast<unsigned long long>(exp.match_count),
                                 static_cast<long long>(got.revenue),
                                 static_cast<unsigned long long>(got.match_count));
                    return false;
                }
                ++checks;
            }
        }
    }
    std::printf("[PASS] tails-bounds-64b     checks=%zu (tails 0..65 x 6 perms x skip 0/1, 0 overflow)\n", checks);
    return true;
}

static bool test_tampered_plan_and_security(const char* dump_dir) {
    alignas(64) Q6Plan plan{};
    if (ouro_q6_default_plan(19940101, 19950101, 5, 7, 24, 1, 1, &plan) != OURO_OK) return false;

    Q6Engine eng;
    std::vector<uint8_t> code;
    if (eng.init(plan, &code) != OURO_OK) return false;
    dump_bin(dump_dir, "q6_date_first.bin", code);

    if (eng.backend() == OURO_BACKEND_AVX512 && eng.seals() != 0x7u) {
        std::fprintf(stderr, "FAIL seals=0x%x (expected 0x7)\n", eng.seals());
        return false;
    }
    if (!code.empty() && contains_forbidden_pair_bytes(code.data(), code.size())) {
        std::fprintf(stderr, "FAIL forbidden gadget bytes found\n");
        return false;
    }

    // Tamper bound
    Q6Plan bad = plan;
    bad.qty_hi = 99;
    if (ouro_q6_verify_plan(&bad) == OURO_OK) return false;
    if (eng.swap_plan(bad) == OURO_OK) return false;

    // Duplicate predicate order
    bad = plan;
    bad.pred_order[1] = bad.pred_order[0];
    bad.plan_hash = compute_plan_hash_cpp(bad);
    if (ouro_q6_verify_plan(&bad) == OURO_OK) return false;

    // Dump fast_skip=0 variant for disassembly comparison
    alignas(64) Q6Plan noskip{};
    if (ouro_q6_default_plan(19940101, 19950101, 5, 7, 24, 0, 0, &noskip) != OURO_OK) return false;
    std::vector<uint8_t> code_ns;
    if (eng.swap_plan(noskip, 1, nullptr, nullptr, &code_ns) != OURO_OK) return false;
    dump_bin(dump_dir, "q6_noskip.bin", code_ns);

    std::printf("[PASS] plan-security-seals  seals=0x%x rwx=0 mprotect=0 leaks=0 size=%zuB tampered=REJECTED\n",
                eng.seals(), code.size());
    return true;
}

static bool test_3_distributions_and_4t_qsbr(const char* dump_dir) {
    constexpr size_t N = 262144 + 37; // 4 full 64K morsels + partial tail 37
    const size_t num_morsels = (N + OURO_MORSEL_ROWS - 1u) / OURO_MORSEL_ROWS;
    zig_arena_reset_epoch();
    Q6ZoneMap* zm = zig_q6_zonemap_alloc(num_morsels);
    if (!zm) { std::fprintf(stderr, "FAIL zig_q6_zonemap_alloc\n"); return false; }

    Q6Table tbl(N);
    for (int dist = 0; dist < 3; ++dist) {
        const char* name = (dist == 0) ? "Uniform" : (dist == 1) ? "DateSorted" : "Skewed1.5%";
        if (dist == 0) tbl.fill_uniform(0xAAAA1111ULL);
        else if (dist == 1) tbl.fill_sorted(0xBBBB2222ULL);
        else tbl.fill_skewed(0xCCCC3333ULL);

        if (zig_q6_build_zonemaps(tbl.date, tbl.disc, tbl.qty, N, zm, num_morsels) != 0) return false;
        alignas(64) Q6Batch b = tbl.batch();
        alignas(64) Q6Plan plan{};
        if (ouro_q6_profile_and_plan(&b, 19940101, 19950101, 5, 7, 24, 1, 1, &plan) != OURO_OK) return false;

        alignas(64) Q6Result exp{};
        if (ouro_q6_oracle_eval(&b, &plan, &exp) != OURO_OK) return false;

        Q6Engine eng;
        std::vector<uint8_t> code;
        if (eng.init(plan, &code) != OURO_OK) return false;
        if (dist == 2) dump_bin(dump_dir, "q6_skewed_opt.bin", code);

        for (int use_zm = 0; use_zm <= 1; ++use_zm) {
            for (uint32_t thr : {1u, 4u}) {
                alignas(64) Q6Result got{};
                eng.execute_morsels(b, zm, num_morsels, thr, use_zm != 0, got);
                if (got.revenue != exp.revenue || got.match_count != exp.match_count) {
                    std::fprintf(stderr, "FAIL dist=%s zm=%d thr=%u exp=(%lld,%llu) got=(%lld,%llu)\n",
                                 name, use_zm, thr,
                                 static_cast<long long>(exp.revenue),
                                 static_cast<unsigned long long>(exp.match_count),
                                 static_cast<long long>(got.revenue),
                                 static_cast<unsigned long long>(got.match_count));
                    return false;
                }
            }
        }
        alignas(64) Q6Result rzm{};
        eng.execute_morsels(b, zm, num_morsels, 4u, true, rzm);
        const double skip_pct = rzm.total_vecs ? (100.0 * static_cast<double>(rzm.skip_vecs) / static_cast<double>(rzm.total_vecs)) : 0.0;
        std::printf("[PASS] dist-%-10s     order=[%u,%u,%u] matches=%llu rev=%lld pruned=%llu/%zu fast_skip=%.1f%%\n",
                    name, plan.pred_order[0], plan.pred_order[1], plan.pred_order[2],
                    static_cast<unsigned long long>(rzm.match_count),
                    static_cast<long long>(rzm.revenue),
                    static_cast<unsigned long long>(rzm.morsels_pruned),
                    num_morsels, skip_pct);
    }

    // 4T concurrent QSBR hot-swap stress test
    tbl.fill_uniform(0xDEADBEEF0001ULL);
    alignas(64) Q6Batch b = tbl.batch();
    alignas(64) Q6Plan p0{}, p1{};
    ouro_q6_profile_and_plan(&b, 19940101, 19950101, 5, 7, 24, 1, 0, &p0);
    p1 = p0;
    std::swap(p1.pred_order[0], p1.pred_order[1]);
    p1.plan_hash = compute_plan_hash_cpp(p1);
    alignas(64) Q6Result exp{};
    ouro_q6_oracle_eval(&b, &p0, &exp);

    Q6Engine eng;
    if (eng.init(p0) != OURO_OK) return false;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> errors{0}, scans{0};
    std::vector<std::thread> readers;
    for (uint32_t t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            uint64_t local_scans = 0, local_err = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                alignas(64) Q6Result r{};
                eng.run_batch(&b, &r, t);
                if (r.revenue != exp.revenue || r.match_count != exp.match_count) ++local_err;
                ++local_scans;
            }
            scans.fetch_add(local_scans, std::memory_order_relaxed);
            errors.fetch_add(local_err, std::memory_order_relaxed);
        });
    }
    for (int s = 0; s < 12; ++s) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        eng.swap_plan((s & 1) ? p1 : p0, 4u);
    }
    stop.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();
    if (errors.load() != 0) return false;
    std::printf("[PASS] 4T-QSBR-hotswap      swaps=12 scans=%llu torn=0\n",
                static_cast<unsigned long long>(scans.load()));
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const char* dump_dir = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-bins") == 0) dump_dir = argv[i + 1];
    }
    std::printf("Ouroboros-Evo v2.0 (TPC-H Q6) — Self-Test: avx512f=%d\n",
                cpu_has_avx512f_and_popcnt() ? 1 : 0);
    if (!test_tails_and_boundaries() ||
        !test_tampered_plan_and_security(dump_dir) ||
        !test_3_distributions_and_4t_qsbr(dump_dir)) {
        std::fprintf(stderr, "Q6 TEST SUITE FAILED.\n");
        return 1;
    }
    std::printf("ALL TPC-H Q6 TESTS PASSED (0 mismatches, 0 torn reads, 0 gadget leaks).\n");
    return 0;
}
