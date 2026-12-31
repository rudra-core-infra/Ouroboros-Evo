#include "ir.h"
#include "arrow_c_abi.h"
#include "ouroboros_capi.h"
#include "hj_dense_jit.hpp"
#include "q6_jit.hpp"
#include "topk_jit.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) && !defined(F_GET_SEALS)
#include <linux/fcntl.h>
#endif

static bool check_maps_rwx_zero() {
    std::ifstream f("/proc/self/maps");
    std::string line;
    while (std::getline(f, line)) {
        auto sp = line.find(' ');
        if (sp != std::string::npos && sp + 4 <= line.size()) {
            if (line[sp + 1] == 'r' && line[sp + 2] == 'w' && line[sp + 3] == 'x') return false;
        }
    }
    return true;
}

static void make_arrow(ArrowArray& arr, ArrowSchema& sch, const char* fmt,
                       const void* data, int64_t len, const void* bufs[2]) {
    bufs[0] = nullptr;
    bufs[1] = data;
    std::memset(&arr, 0, sizeof(arr));
    arr.length = len;
    arr.null_count = 0;
    arr.offset = 0;
    arr.n_buffers = 2;
    arr.buffers = bufs;

    std::memset(&sch, 0, sizeof(sch));
    sch.format = fmt;
}

static int test_security_seals() {
    ouro::v23::HJAdaptiveEngine hj;
    ouro::v23::Q6Engine q6;
    ouro::v23::TopKEngine tk;
    if (hj.init(1, 1024, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI) != OURO_OK) return 1;
    if (q6.init() != OURO_OK) return 1;
    if (tk.init() != OURO_OK) return 1;
    if (!check_maps_rwx_zero()) return 1;
    if (hj.caps.usable_avx512()) {
        int seals = hj.ring_dense_allpass.active_slot().seals();
        if ((seals & 0x7) != 0x7) return 1;
        if ((q6.ring_filtered.active_slot().seals() & 0x7) != 0x7) return 1;
        if ((tk.ring.active_slot().seals() & 0x7) != 0x7) return 1;
    }
    uint8_t bad_code[4] = {0x0F, 0x05, 0xC3, 0x90}; // syscall gadget
    if (!ouro::v23::scan_forbidden_gadgets(bad_code, sizeof(bad_code))) return 1;

    std::vector<int32_t> bkeys = {1, 2, 3, 4};
    alignas(64) HJPlan plan{};
    if (ouro_v23_plan_hj(bkeys.data(), bkeys.size(), 19950901, 19951001, 1, &plan) != OURO_OK) return 1;
    if (ouro_v23_verify_plan(&plan) != OURO_OK) return 1;
    plan.min_key = 999; // tamper
    if (ouro_v23_verify_plan(&plan) != OURO_ERR_UNVERIFIED) return 1;

    std::printf("[TEST 1/4] security-seals: PASS (seals=0x7, rwx=0, gadgets=0, tamper rejected)\n");
    return 0;
}

static int test_arrow_c_abi_adversarial() {
    std::mt19937 rng(2026);
    const size_t N = 70000;

    // --- Q6 Arrow zero-copy round-trip ---
    std::vector<int32_t> sd(N), di(N), qt(N), pr(N);
    for (size_t i = 0; i < N; ++i) {
        sd[i] = 19930101 + static_cast<int32_t>(rng() % 40000);
        di[i] = 1 + static_cast<int32_t>(rng() % 10);
        qt[i] = 1 + static_cast<int32_t>(rng() % 50);
        pr[i] = 100 + static_cast<int32_t>(rng() % 5000);
    }
    const void *b0[2], *b1[2], *b2[2], *b3[2];
    ArrowArray a0, a1, a2, a3;
    ArrowSchema s0, s1, s2, s3;
    make_arrow(a0, s0, "i", sd.data(), static_cast<int64_t>(N), b0);
    make_arrow(a1, s1, "i", di.data(), static_cast<int64_t>(N), b1);
    make_arrow(a2, s2, "i", qt.data(), static_cast<int64_t>(N), b2);
    make_arrow(a3, s3, "i", pr.data(), static_cast<int64_t>(N), b3);

    OuroQ6Out q6_raw{}, q6_arr{};
    if (ouro_q6_exec(sd.data(), di.data(), qt.data(), pr.data(), N,
                     19940101, 19950101, 5, 7, 24, 1, 2, &q6_raw) != OURO_OK) return 1;
    if (ouro_q6_arrow(&a0, &s0, &a1, &s1, &a2, &s2, &a3, &s3,
                      19940101, 19950101, 5, 7, 24, 1, 2, &q6_arr) != OURO_OK) return 1;
    alignas(64) Q6Batch q6b{sd.data(), di.data(), qt.data(), pr.data(), N, {0,0,0}};
    alignas(64) Q6Params q6p{19940101, 19950101, 5, 7, 24, 1, {0,0,0,0,0}};
    alignas(64) Q6Result q6o{};
    if (ouro_v23_q6_oracle(&q6b, &q6p, &q6o) != OURO_OK) return 1;
    if (q6_raw.revenue != q6o.revenue || q6_arr.revenue != q6o.revenue ||
        q6_raw.matched_rows != q6o.matched_rows || q6_arr.matched_rows != q6o.matched_rows) {
        std::fprintf(stderr, "Q6 mismatch!\n");
        return 1;
    }

    // --- HJ Arrow zero-copy round-trip (Dense + Radix) ---
    const size_t B = 2000;
    std::vector<int32_t> bk(B);
    std::vector<uint8_t> bp(B);
    for (size_t i = 0; i < B; ++i) {
        bk[i] = static_cast<int32_t>(i + 1);
        bp[i] = static_cast<uint8_t>(rng() & 1u);
    }
    std::vector<int32_t> pk(N), pd(N), pp(N), pc(N);
    for (size_t i = 0; i < N; ++i) {
        pk[i] = static_cast<int32_t>(1 + (rng() % (B + 500)));
        pd[i] = 19950901 + static_cast<int32_t>(rng() % 60);
        pp[i] = 500 + static_cast<int32_t>(rng() % 5000);
        pc[i] = static_cast<int32_t>(rng() % 11);
    }
    const void *bbk[2], *bbp[2], *bpk[2], *bpd[2], *bpp[2], *bpc[2];
    ArrowArray abk, abp, apk, apd, app, apc;
    ArrowSchema sbk, sbp, spk, spd, spp, spc;
    make_arrow(abk, sbk, "i", bk.data(), static_cast<int64_t>(B), bbk);
    make_arrow(abp, sbp, "C", bp.data(), static_cast<int64_t>(B), bbp);
    make_arrow(apk, spk, "i", pk.data(), static_cast<int64_t>(N), bpk);
    make_arrow(apd, spd, "i", pd.data(), static_cast<int64_t>(N), bpd);
    make_arrow(app, spp, "i", pp.data(), static_cast<int64_t>(N), bpp);
    make_arrow(apc, spc, "i", pc.data(), static_cast<int64_t>(N), bpc);

    OuroHJOut hj_arr{};
    if (ouro_hj_arrow(&abk, &sbk, &abp, &sbp, &apk, &spk, &apd, &spd, &app, &spp, &apc, &spc,
                      19950901, 19951001, 1, 2, &hj_arr) != OURO_OK) return 1;
    alignas(64) HJProbeBatch hjb{pk.data(), pd.data(), pp.data(), pc.data(), N, {0,0,0}};
    alignas(64) HJResult hjo{};
    if (ouro_v23_hj_oracle(bk.data(), bp.data(), B, &hjb, 19950901, 19951001, 1, &hjo) != OURO_OK) return 1;
    if (hj_arr.promo_rev != hjo.promo_rev || hj_arr.total_rev != hjo.total_rev ||
        hj_arr.matched_rows != hjo.matched_rows || hj_arr.plan_mode != HJ_MODE_DENSE_PERFECT) {
        std::fprintf(stderr, "HJ Arrow Dense mismatch!\n");
        return 1;
    }

    // --- Adversarial Arrow rejections ---
    ArrowArray bad = a0;
    ArrowSchema bad_s = s0;
    bad.null_count = 3;
    if (ouro_q6_arrow(&bad, &s0, &a1, &s1, &a2, &s2, &a3, &s3, 19940101, 19950101, 5, 7, 24, 1, 1, &q6_arr) != OURO_ERR_ARROW_NULL_COUNT) return 1;

    bad = a0; bad_s.format = "l"; // wrong dtype (int64 instead of int32)
    if (ouro_q6_arrow(&bad, &bad_s, &a1, &s1, &a2, &s2, &a3, &s3, 19940101, 19950101, 5, 7, 24, 1, 1, &q6_arr) != OURO_ERR_ARROW_FORMAT) return 1;

    bad = a0; bad.offset = 1;
    if (ouro_q6_arrow(&bad, &s0, &a1, &s1, &a2, &s2, &a3, &s3, 19940101, 19950101, 5, 7, 24, 1, 1, &q6_arr) != OURO_ERR_ARROW_OFFSET) return 1;

    bad = a0; bad.length = static_cast<int64_t>(N - 1);
    if (ouro_q6_arrow(&bad, &s0, &a1, &s1, &a2, &s2, &a3, &s3, 19940101, 19950101, 5, 7, 24, 1, 1, &q6_arr) != OURO_ERR_ARROW_LENGTH) return 1;

    const void* null_bufs[2] = {nullptr, nullptr};
    bad = a0; bad.buffers = null_bufs;
    if (ouro_q6_arrow(&bad, &s0, &a1, &s1, &a2, &s2, &a3, &s3, 19940101, 19950101, 5, 7, 24, 1, 1, &q6_arr) != OURO_ERR_ARROW_BUFFERS) return 1;

    if (ouro_q6_arrow(nullptr, &s0, &a1, &s1, &a2, &s2, &a3, &s3, 19940101, 19950101, 5, 7, 24, 1, 1, &q6_arr) != OURO_ERR_ARROW_NULL) return 1;

    // Top-K Arrow round-trip + invalid buffer
    std::vector<int32_t> ok(10), op(10);
    OuroTopKOut tks{};
    if (ouro_topk_arrow(&a0, &s0, &a1, &s1, 10, 2, 1, ok.data(), op.data(), &tks) != OURO_OK) return 1;
    if (tks.count != 10) return 1;
    bad_s.format = "C";
    if (ouro_topk_arrow(&bad, &bad_s, &a1, &s1, 10, 1, 1, ok.data(), op.data(), &tks) != OURO_ERR_ARROW_FORMAT) return 1;

    std::printf("[TEST 2/4] arrow-c-abi-adversarial: PASS (Q6+HJ+TopK zero-copy + 7 adversarial rejections)\n");
    return 0;
}

static int test_topk_zonemap_parity() {
    std::mt19937 rng(42);
    auto oracle = [](const std::vector<int32_t>& ks, const std::vector<int32_t>& ps, size_t k) {
        std::vector<TopKPair> all(ks.size());
        for (size_t i = 0; i < ks.size(); ++i) all[i] = {ks[i], ps[i]};
        std::sort(all.begin(), all.end(), ouro::v23::topk_better);
        if (all.size() > k) all.resize(k);
        return all;
    };

    // Tails 0..65
    for (size_t n = 0; n <= 65; ++n) {
        std::vector<int32_t> ks(n), ps(n);
        for (size_t i = 0; i < n; ++i) {
            ks[i] = static_cast<int32_t>(rng() % 20) - 10; // ties + negatives
            ps[i] = static_cast<int32_t>(i);
        }
        size_t k = 10;
        std::vector<int32_t> ok0(k), op0(k), ok1(k), op1(k);
        OuroTopKOut s0{}, s1{};
        if (ouro_topk_exec(ks.data(), ps.data(), n, k, 1, 0, nullptr, 0, ok0.data(), op0.data(), &s0) != OURO_OK) return 1;
        if (ouro_topk_exec(ks.data(), ps.data(), n, k, 1, 1, nullptr, 0, ok1.data(), op1.data(), &s1) != OURO_OK) return 1;
        auto exp = oracle(ks, ps, k);
        if (s0.count != exp.size() || s1.count != exp.size()) return 1;
        for (size_t i = 0; i < exp.size(); ++i) {
            if (ok0[i] != exp[i].key || op0[i] != exp[i].payload) return 1;
            if (ok1[i] != exp[i].key || op1[i] != exp[i].payload) return 1;
        }
    }

    // Clustered multi-morsel dataset verifying real zone-map pruning + exact tie-break
    const size_t N = 65536 * 12 + 37;
    std::vector<int32_t> ks(N), ps(N);
    for (size_t i = 0; i < N; ++i) {
        size_t m = i / OURO_MORSEL_ROWS;
        ks[i] = (m == 5 || m == 9) ? (1000000 + static_cast<int32_t>(rng() % 5))
                                   : (static_cast<int32_t>(m * 1000) - 50000 + static_cast<int32_t>(rng() % 500));
        ps[i] = static_cast<int32_t>(N - i); // reverse payload for strict tie-break stress
    }
    const size_t nm = (N + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    std::vector<int32_t> zm(nm);
    if (ouro_topk_build_zonemaps(ks.data(), N, zm.data(), nm) != nm) return 1;
    if (ouro_v23_verify_topk_zonemap_soundness(ks.data(), N, zm.data(), nm) != OURO_OK) return 1;

    for (size_t k : {1ul, 10ul, 100ul}) {
        auto exp = oracle(ks, ps, k);
        std::vector<int32_t> ok0(k), op0(k), ok1(k), op1(k);
        OuroTopKOut s0{}, s1{};
        if (ouro_topk_exec(ks.data(), ps.data(), N, k, 4, 0, nullptr, 0, ok0.data(), op0.data(), &s0) != OURO_OK) return 1;
        if (ouro_topk_exec(ks.data(), ps.data(), N, k, 4, 1, zm.data(), nm, ok1.data(), op1.data(), &s1) != OURO_OK) return 1;
        if (s0.count != k || s1.count != k) return 1;
        for (size_t i = 0; i < k; ++i) {
            if (ok0[i] != exp[i].key || op0[i] != exp[i].payload) return 1;
            if (ok1[i] != exp[i].key || op1[i] != exp[i].payload) return 1;
        }
    }

    std::printf("[TEST 3/4] topk-zonemap-parity: PASS (tails 0..65 + K=1,10,100 + ties + negatives + ZM soundness)\n");
    return 0;
}

static int test_4t_qsbr_hotswap() {
    ouro::v23::HJAdaptiveEngine eng;
    if (eng.init(1, 1024, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI) != OURO_OK) return 1;
    const size_t N = 20000;
    std::vector<uint8_t> dense(1028, 0);
    std::vector<int32_t> pk(N), pd(N), pp(N), pc(N);
    for (size_t i = 0; i < 1024; ++i) dense[i] = (i & 1) ? 2 : 1;
    for (size_t i = 0; i < N; ++i) {
        pk[i] = static_cast<int32_t>((i % 1024) + 1);
        pd[i] = 19950915;
        pp[i] = 1000;
        pc[i] = 5;
    }
    HJDenseView dv{dense.data(), 1, 1024, 1028, 0, {0,0,0,0,0}};
    HJProbeBatch batch{pk.data(), pd.data(), pp.data(), pc.data(), N, {0,0,0}};
    alignas(64) HJPlan plan{};
    plan.date_lo = OURO_HJ_DATE_LO; plan.date_hi = OURO_HJ_DATE_HI;
    plan.enable_zone_map = 0;
    HJResult ref = eng.run_dense(dv, batch, nullptr, 0, plan, false, 1);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> evals{0};
    std::atomic<uint64_t> mismatches{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                HJResult r = eng.run_dense(dv, batch, nullptr, 0, plan, false, 1);
                if (r.promo_rev != ref.promo_rev || r.total_rev != ref.total_rev || r.matched_rows != ref.matched_rows) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
                evals.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (int sw = 0; sw < 25; ++sw) {
        eng.recompile_dense(1, 1024, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI);
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();
    if (mismatches.load() != 0 || evals.load() == 0) return 1;
    std::printf("[TEST 4/4] 4T-QSBR-hotswap: PASS (25 swaps, %lu evals, version=%s, 0 torn reads)\n",
                static_cast<unsigned long>(evals.load()), ouro_version());
    return 0;
}

int main() {
    if (test_security_seals() != 0) return 1;
    if (test_arrow_c_abi_adversarial() != 0) return 1;
    if (test_topk_zonemap_parity() != 0) return 1;
    if (test_4t_qsbr_hotswap() != 0) return 1;
    std::printf("ALL 4/4 v2.3 TESTS PASSED!\n");
    return 0;
}
