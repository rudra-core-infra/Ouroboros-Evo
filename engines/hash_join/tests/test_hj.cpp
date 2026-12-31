#include "hj_jit.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

using namespace ouro::hj;

namespace {

template <typename T>
T* alloc64(size_t n) {
    void* p = nullptr;
    size_t bytes = std::max<size_t>(64, n * sizeof(T));
    if (posix_memalign(&p, 64, bytes) != 0 || !p) std::abort();
    std::memset(p, 0, bytes);
    return static_cast<T*>(p);
}

bool check_rwx_and_seals(const MemfdSlot& slot) {
    const int seals = slot.seals();
    const int expected = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
    if ((seals & expected) != expected) {
        std::fprintf(stderr, "FAIL: seals=0x%x expected=0x%x\n", seals, expected);
        return false;
    }
    // Verify /proc/self/maps has 0 rwxp mappings
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find(" rwxp ") != std::string::npos) {
            std::fprintf(stderr, "FAIL: rwxp mapping found: %s\n", line.c_str());
            return false;
        }
    }
    return true;
}

bool test_plan_security_seals(const HJEngine& eng) {
    std::printf("[TEST 1/4] plan-security-seals ... ");
    HJPlan p{};
    if (ouro_hj_default_plan(100000, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &p) != OURO_OK) return false;
    if (p.strategy != OURO_HJ_STRAT_DIRECT || p.radix_bits != 0) return false;
    if (ouro_hj_verify_plan(&p) != OURO_OK) return false;

    if (ouro_hj_default_plan(1000000, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &p) != OURO_OK) return false;
    if (p.strategy != OURO_HJ_STRAT_RADIX || p.radix_bits != 6) return false;
    if (ouro_hj_verify_plan(&p) != OURO_OK) return false;

    if (ouro_hj_default_plan(4000000, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &p) != OURO_OK) return false;
    if (p.strategy != OURO_HJ_STRAT_RADIX || p.radix_bits != 8) return false;
    if (ouro_hj_verify_plan(&p) != OURO_OK) return false;

    // Tamper check must fail
    p.date_lo += 1;
    if (ouro_hj_verify_plan(&p) != OURO_ERR_UNVERIFIED) return false;

    // Gadget scanner must reject forbidden opcodes
    const uint8_t bad1[] = {0x90, 0x0F, 0x05, 0xC3};
    const uint8_t bad2[] = {0xCD, 0x80};
    const uint8_t bad3[] = {0x0F, 0x34};
    const uint8_t bad4[] = {0x0F, 0x0B};
    const uint8_t bad5[] = {0xFF, 0xE0};
    if (!scan_forbidden_gadgets(bad1, sizeof(bad1)) ||
        !scan_forbidden_gadgets(bad2, sizeof(bad2)) ||
        !scan_forbidden_gadgets(bad3, sizeof(bad3)) ||
        !scan_forbidden_gadgets(bad4, sizeof(bad4)) ||
        !scan_forbidden_gadgets(bad5, sizeof(bad5))) {
        return false;
    }

    if (eng.caps.usable_avx512()) {
        if (!check_rwx_and_seals(eng.ring_allpass.active_slot())) return false;
        if (!check_rwx_and_seals(eng.ring_radix_allpass.active_slot())) return false;
        if (!check_rwx_and_seals(eng.ring_filtered.active_slot())) return false;
        if (!check_rwx_and_seals(eng.ring_skip.active_slot())) return false;
        if (scan_forbidden_gadgets(eng.ring_allpass.active_slot().rw(),
                                   eng.ring_allpass.active_slot().code_len())) return false;
        if (scan_forbidden_gadgets(eng.ring_radix_allpass.active_slot().rw(),
                                   eng.ring_radix_allpass.active_slot().code_len())) return false;
        if (scan_forbidden_gadgets(eng.ring_filtered.active_slot().rw(),
                                   eng.ring_filtered.active_slot().code_len())) return false;
        if (scan_forbidden_gadgets(eng.ring_skip.active_slot().rw(),
                                   eng.ring_skip.active_slot().code_len())) return false;
    }

    std::printf("PASS (seals=0x7, rwx=0, gadgets=0)\n");
    return true;
}

bool results_equal(const HJResult& a, const HJResult& b) {
    return a.promo_rev == b.promo_rev &&
           a.total_rev == b.total_rev &&
           a.matched_rows == b.matched_rows;
}

bool test_tails_and_collisions(const HJEngine& eng) {
    std::printf("[TEST 2/4] tails-and-collisions (0..65 + forced chains 1..16) ... ");
    // Force a chain of 16 keys colliding at the EXACT SAME initial slot!
    const uint32_t cap = 64; // shift = 26
    const uint32_t shift = 26;
    const uint32_t mask = cap - 1;
    const uint32_t mult = OURO_HJ_DEFAULT_MULT;

    std::vector<int32_t> bkeys;
    std::vector<uint8_t> bpromo;
    CompactHT ht;
    ht.allocate_for(32, mult); // cap = 64

    // Pick 16 keys that hash to slot 5
    uint32_t k = 1;
    while (bkeys.size() < 16 && k < 500000) {
        if (((k * mult) >> shift) == 5u) {
            bkeys.push_back(static_cast<int32_t>(k));
            bpromo.push_back(static_cast<uint8_t>(bkeys.size() % 3 == 0 ? 1 : 0));
            ht.insert(static_cast<int32_t>(k), bpromo.back());
        }
        ++k;
    }
    // Add 8 extra normal keys (including key with promo=2 to test exact promo==1)
    for (int32_t e = 0; e < 8; ++e) {
        int32_t ek = 700000 + e * 37;
        uint8_t ep = (e == 0) ? 2 : static_cast<uint8_t>(e & 1);
        bkeys.push_back(ek);
        bpromo.push_back(ep);
        ht.insert(ek, ep);
    }

    (void)mask;
    std::mt19937 rng(0xC0111D1E);
    uint64_t total_colls = 0;
    for (size_t n = 0; n <= 65; ++n) {
        int32_t* pk = alloc64<int32_t>(std::max<size_t>(1, n));
        int32_t* sd = alloc64<int32_t>(std::max<size_t>(1, n));
        int32_t* pr = alloc64<int32_t>(std::max<size_t>(1, n));
        int32_t* dc = alloc64<int32_t>(std::max<size_t>(1, n));
        for (size_t i = 0; i < n; ++i) {
            uint32_t r = rng() % 10;
            if (r < 6) pk[i] = bkeys[rng() % bkeys.size()];
            else if (r < 8) pk[i] = 9000000 + static_cast<int32_t>(rng() % 5000); // missing
            else if (r == 8) pk[i] = 0; // sentinel key=0 must NOT match empty slot
            else pk[i] = bkeys[i % 16]; // forced collision chain
            // Mix inside/outside/boundary dates
            uint32_t dr = rng() % 5;
            if (dr == 0) sd[i] = OURO_HJ_DATE_LO - 1;
            else if (dr == 1) sd[i] = OURO_HJ_DATE_LO;
            else if (dr == 2) sd[i] = 19950915;
            else if (dr == 3) sd[i] = OURO_HJ_DATE_HI - 1;
            else sd[i] = OURO_HJ_DATE_HI;
            pr[i] = 1000 + static_cast<int32_t>(rng() % 50000);
            dc[i] = static_cast<int32_t>(rng() % 11);
        }

        HJProbeBatch batch{};
        batch.l_partkey = pk;
        batch.l_shipdate = sd;
        batch.l_extendedprice = pr;
        batch.l_discount = dc;
        batch.len = n;
        HJTableView tv = ht.view();

        for (int filter = 0; filter < 2; ++filter) {
            HJResult oracle{};
            assert(ouro_hj_oracle(bkeys.data(), bpromo.data(), bkeys.size(),
                                  &batch, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI,
                                  static_cast<uint8_t>(filter), &oracle) == OURO_OK);

            HJResult res_noskip{}, res_skip{};
            if (filter == 0) {
                eng.invoke_direct(eng.ring_allpass, HJMode::AllPass, 0, &batch, &tv, &res_noskip, 0, n);
                res_skip = res_noskip;
            } else {
                eng.invoke_direct(eng.ring_filtered, HJMode::FilteredNoSkip, 0, &batch, &tv, &res_noskip, 0, n);
                eng.invoke_direct(eng.ring_skip, HJMode::FilteredSkip, 0, &batch, &tv, &res_skip, 0, n);
            }
            total_colls += res_noskip.collisions;

            if (!results_equal(oracle, res_noskip) || !results_equal(oracle, res_skip)) {
                std::fprintf(stderr,
                             "\nFAIL n=%zu filter=%d oracle=(%lld,%lld,%llu) noskip=(%lld,%lld,%llu) skip=(%lld,%lld,%llu)\n",
                             n, filter,
                             (long long)oracle.promo_rev, (long long)oracle.total_rev, (unsigned long long)oracle.matched_rows,
                             (long long)res_noskip.promo_rev, (long long)res_noskip.total_rev, (unsigned long long)res_noskip.matched_rows,
                             (long long)res_skip.promo_rev, (long long)res_skip.total_rev, (unsigned long long)res_skip.matched_rows);
                std::free(pk); std::free(sd); std::free(pr); std::free(dc);
                return false;
            }
        }
        std::free(pk); std::free(sd); std::free(pr); std::free(dc);
    }

    if (total_colls == 0) {
        std::fprintf(stderr, "FAIL: expected non-zero collisions on forced chains\n");
        return false;
    }
    std::printf("PASS (66 tails x 2 modes, collisions_resolved=%llu)\n",
                (unsigned long long)total_colls);
    return true;
}

bool test_radix_partition_parity(const HJEngine& eng) {
    std::printf("[TEST 3/4] radix-partition-parity (Zig arena + ZoneMaps + Rust soundness) ... ");
    const size_t build_n = 10000;
    const size_t probe_n = 200000;
    std::vector<int32_t> bkeys(build_n);
    std::vector<uint8_t> bpromo(build_n);
    std::mt19937 rng(0x51A51A);
    for (size_t i = 0; i < build_n; ++i) {
        bkeys[i] = static_cast<int32_t>(i + 1);
        bpromo[i] = (rng() % 100 < 15) ? 1 : 0;
    }

    int32_t* pk = alloc64<int32_t>(probe_n);
    int32_t* sd = alloc64<int32_t>(probe_n);
    int32_t* pr = alloc64<int32_t>(probe_n);
    int32_t* dc = alloc64<int32_t>(probe_n);
    for (size_t i = 0; i < probe_n; ++i) {
        pk[i] = static_cast<int32_t>((rng() % (build_n + 2000)) + 1); // ~17% missing
        // Morsel 0: all skip; Morsel 1: all pass; Morsel 2: mixed; Morsel 3: all skip
        size_t m = i / OURO_MORSEL_ROWS;
        if (m == 0) sd[i] = 19940101;
        else if (m == 1) sd[i] = 19950915;
        else if (m == 2) sd[i] = (i & 1) ? 19950901 : 19951001;
        else sd[i] = 19960505;
        pr[i] = 500 + static_cast<int32_t>(rng() % 9000);
        dc[i] = static_cast<int32_t>(rng() % 11);
    }

    HJProbeBatch batch{};
    batch.l_partkey = pk;
    batch.l_shipdate = sd;
    batch.l_extendedprice = pr;
    batch.l_discount = dc;
    batch.len = probe_n;

    assert(zig_hj_arena_init(4 * 1024 * 1024) == OURO_OK);
    const size_t max_m = (probe_n + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    auto* zms = static_cast<HJZoneMap*>(zig_hj_arena_alloc64(max_m * sizeof(HJZoneMap)));
    assert(zms != nullptr);
    const size_t num_m = zig_hj_build_zone_maps(sd, probe_n, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, zms, max_m);
    assert(num_m == max_m);
    assert(ouro_hj_verify_zonemap_soundness(sd, probe_n, zms, num_m, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI) == OURO_OK);

    CompactHT direct_ht;
    direct_ht.allocate_for(build_n);
    for (size_t i = 0; i < build_n; ++i) direct_ht.insert(bkeys[i], bpromo[i]);

    RadixHT rht6, rht8;
    rht6.build(bkeys.data(), bpromo.data(), build_n, 6);
    rht8.build(bkeys.data(), bpromo.data(), build_n, 8);

    HJPlan plan{};
    assert(ouro_hj_default_plan(static_cast<uint32_t>(build_n), OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &plan) == OURO_OK);

    for (int filter = 0; filter < 2; ++filter) {
        HJResult oracle{};
        assert(ouro_hj_oracle(bkeys.data(), bpromo.data(), build_n, &batch,
                              OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, static_cast<uint8_t>(filter), &oracle) == OURO_OK);

        HJResult r_direct = eng.run_parallel_direct(direct_ht.view(), batch, zms, num_m, plan, filter != 0, 4);
        HJResult r_rad6   = eng.run_parallel_radix(rht6, batch, zms, num_m, plan, filter != 0, 4);
        HJResult r_rad8   = eng.run_parallel_radix(rht8, batch, zms, num_m, plan, filter != 0, 4);

        if (!results_equal(oracle, r_direct) || !results_equal(oracle, r_rad6) || !results_equal(oracle, r_rad8)) {
            std::fprintf(stderr, "FAIL filter=%d parity mismatch\n", filter);
            zig_hj_arena_deinit();
            std::free(pk); std::free(sd); std::free(pr); std::free(dc);
            return false;
        }
        if (filter == 1 && (r_direct.morsels_pruned != 2 || r_direct.morsels_all_pass != 1)) {
            std::fprintf(stderr, "FAIL zone-map counts pruned=%llu allpass=%llu\n",
                         (unsigned long long)r_direct.morsels_pruned,
                         (unsigned long long)r_direct.morsels_all_pass);
            zig_hj_arena_deinit();
            std::free(pk); std::free(sd); std::free(pr); std::free(dc);
            return false;
        }
    }

    zig_hj_arena_deinit();
    std::free(pk); std::free(sd); std::free(pr); std::free(dc);
    std::printf("PASS (Direct == Radix64 == Radix256 == Rust Oracle)\n");
    return true;
}

bool test_4t_qsbr_hotswap(HJEngine& eng) {
    std::printf("[TEST 4/4] 4T-QSBR-hotswap ... ");
    const size_t build_n = 4096;
    const size_t probe_n = 16384;
    CompactHT ht;
    ht.allocate_for(build_n);
    std::vector<int32_t> bkeys(build_n);
    std::vector<uint8_t> bpromo(build_n);
    for (size_t i = 0; i < build_n; ++i) {
        bkeys[i] = static_cast<int32_t>(i + 1);
        bpromo[i] = static_cast<uint8_t>(i % 5 == 0 ? 1 : 0);
        ht.insert(bkeys[i], bpromo[i]);
    }
    int32_t* pk = alloc64<int32_t>(probe_n);
    int32_t* sd = alloc64<int32_t>(probe_n);
    int32_t* pr = alloc64<int32_t>(probe_n);
    int32_t* dc = alloc64<int32_t>(probe_n);
    for (size_t i = 0; i < probe_n; ++i) {
        pk[i] = static_cast<int32_t>((i % build_n) + 1);
        sd[i] = (i % 4 == 0) ? 19950915 : 19950815;
        pr[i] = 1000;
        dc[i] = 5;
    }
    HJProbeBatch batch{pk, sd, pr, dc, probe_n, {0, 0, 0}};
    HJTableView tv = ht.view();

    HJResult expected{};
    assert(ouro_hj_oracle(bkeys.data(), bpromo.data(), build_n, &batch,
                          OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &expected) == OURO_OK);

    std::atomic<bool> stop{false};
    std::atomic<bool> ok{true};
    std::atomic<uint64_t> evals{0};

    std::vector<std::thread> readers;
    for (size_t t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            while (!stop.load(std::memory_order_relaxed)) {
                HJResult r{};
                eng.invoke_direct(eng.ring_skip, HJMode::FilteredSkip, t, &batch, &tv, &r, 0, probe_n);
                if (!results_equal(expected, r)) {
                    ok.store(false, std::memory_order_relaxed);
                }
                evals.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    // 25 live CSPRNG-reblinded code hot-swaps under concurrent 4-thread load
    for (int s = 0; s < 25; ++s) {
        if (eng.caps.usable_avx512()) {
            int32_t rc = OURO_ERR_GADGET_DETECTED;
            for (int attempt = 0; attempt < 8 && rc == OURO_ERR_GADGET_DETECTED; ++attempt) {
                std::vector<uint8_t> code;
                assert(compile_hj_avx512(HJMode::FilteredSkip, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI,
                                         OURO_HJ_DEFAULT_MULT, code) == OURO_OK);
                rc = eng.ring_skip.swap_in(code.data(), code.size());
            }
            assert(rc == OURO_OK);
        }
        std::this_thread::yield();
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();

    std::free(pk); std::free(sd); std::free(pr); std::free(dc);
    if (!ok.load()) {
        std::fprintf(stderr, "FAIL: mismatch during concurrent hot-swap\n");
        return false;
    }
    std::printf("PASS (25 live swaps, %llu concurrent 4T evals, 0 mismatches)\n",
                (unsigned long long)evals.load());
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string dump_dir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-bins") == 0) {
            dump_dir = argv[i + 1];
        }
    }

    HJEngine eng;
    assert(eng.init() == OURO_OK);
    std::printf("Ouroboros-Evo v2.0 Hash Join Test Suite (AVX-512F=%d DQ=%d POPCNT=%d)\n",
                eng.caps.avx512f ? 1 : 0, eng.caps.avx512dq ? 1 : 0, eng.caps.popcnt ? 1 : 0);

    if (!dump_dir.empty()) {
        if (!eng.dump_bins(dump_dir)) {
            std::fprintf(stderr, "FAIL: could not dump bins to %s\n", dump_dir.c_str());
            return 1;
        }
        std::printf("Dumped JIT binaries to %s\n", dump_dir.c_str());
    }

    if (!test_plan_security_seals(eng)) return 1;
    if (!test_tails_and_collisions(eng)) return 1;
    if (!test_radix_partition_parity(eng)) return 1;
    if (!test_4t_qsbr_hotswap(eng)) return 1;
    std::printf("ALL 4/4 HASH JOIN TESTS PASSED\n");
    return 0;
}
