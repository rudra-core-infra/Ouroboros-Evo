#include "ir.h"
#include "ouroboros_capi.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double median3(double a, double b, double c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

static uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static void bench_topk_suite(const char* label, const std::vector<int32_t>& keys,
                             const std::vector<int32_t>& payloads,
                             const std::vector<int32_t>& zm, size_t k, uint32_t threads) {
    const size_t N = keys.size();
    std::vector<int32_t> ok0(k), op0(k), ok1(k), op1(k);
    OuroTopKOut s0{}, s1{};

    auto run_one = [&](bool use_zm, std::vector<int32_t>& ok, std::vector<int32_t>& op, OuroTopKOut& st) {
        auto t0 = std::chrono::steady_clock::now();
        int32_t rc = ouro_topk_exec(keys.data(), payloads.data(), N, k, threads,
                                    use_zm ? 1 : 0,
                                    use_zm ? zm.data() : nullptr,
                                    use_zm ? zm.size() : 0,
                                    ok.data(), op.data(), &st);
        auto t1 = std::chrono::steady_clock::now();
        if (rc != OURO_OK) {
            std::fprintf(stderr, "ouro_topk_exec failed: %s\n", ouro_err_str(rc));
            std::exit(1);
        }
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Warmup
    run_one(false, ok0, op0, s0);
    run_one(true,  ok1, op1, s1);

    double ms0 = median3(run_one(false, ok0, op0, s0), run_one(false, ok0, op0, s0), run_one(false, ok0, op0, s0));
    double ms1 = median3(run_one(true,  ok1, op1, s1), run_one(true,  ok1, op1, s1), run_one(true,  ok1, op1, s1));

    int mm = 0;
    for (size_t i = 0; i < k; ++i) {
        if (ok0[i] != ok1[i] || op0[i] != op1[i]) ++mm;
    }

    const double key_gb = (static_cast<double>(N) * 4.0) / 1e9;
    const double eff_gbps_off = key_gb / (ms0 / 1e3);
    const double eff_gbps_on  = key_gb / (ms1 / 1e3);
    const double prune_pct = s1.morsels_total ? (100.0 * static_cast<double>(s1.morsels_pruned) / static_cast<double>(s1.morsels_total)) : 0.0;
    std::printf("%-26s %uT | ZM-OFF %6.2f ms (%6.2f GB/s) | ZM-ON %6.2f ms (%6.2f GB/s) | speedup %5.2fx | pruned %5.2f%% (%lu/%lu) | mm=%d\n",
                label, threads, ms0, eff_gbps_off, ms1, eff_gbps_on, ms0 / ms1, prune_pct,
                static_cast<unsigned long>(s1.morsels_pruned),
                static_cast<unsigned long>(s1.morsels_total), mm);
}

int main() {
    constexpr size_t N = 100000000ULL;
    const size_t nm = (N + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    std::printf("=== Ouroboros-Evo v2.3 C-ABI Benchmark (100,000,000 rows, libouroboros_evo.so v%s, avx512f=%d) ===\n",
                ouro_version(), ouro_has_avx512f());

    // Phase 1: Top-K (Clustered/Time-Correlated — realistic Parquet/telemetry distribution)
    {
        std::vector<int32_t> keys(N), payloads(N), zm(nm);
        uint64_t rng = 0xDEADBEEFCAFEBABEULL;
        for (size_t i = 0; i < N; ++i) {
            size_t m = i / OURO_MORSEL_ROWS;
            // First morsel has hot values so threshold rises immediately; late morsels also spike
            int32_t base = static_cast<int32_t>((nm - m) * 1000);
            keys[i] = base + static_cast<int32_t>(xorshift64(rng) & 0x3FFu);
            payloads[i] = static_cast<int32_t>(i);
        }
        auto tz0 = std::chrono::steady_clock::now();
        size_t got = ouro_topk_build_zonemaps(keys.data(), N, zm.data(), nm);
        auto tz1 = std::chrono::steady_clock::now();
        if (got != nm) { std::fprintf(stderr, "ZM build failed\n"); return 1; }
        std::printf("Zig Top-K max_key ZM build (100M -> %zu int32 = %.2f KB): %.2f ms\n",
                    nm, (static_cast<double>(nm) * 4.0) / 1024.0,
                    std::chrono::duration<double, std::milli>(tz1 - tz0).count());

        bench_topk_suite("TopK-100M-K10 [Clustered]",  keys, payloads, zm, 10,  1);
        bench_topk_suite("TopK-100M-K10 [Clustered]",  keys, payloads, zm, 10,  4);
        bench_topk_suite("TopK-100M-K100 [Clustered]", keys, payloads, zm, 100, 1);
        bench_topk_suite("TopK-100M-K100 [Clustered]", keys, payloads, zm, 100, 4);

        // Reuse buffers for uniform random chaos (0% regression check)
        for (size_t i = 0; i < N; ++i) {
            keys[i] = static_cast<int32_t>(xorshift64(rng) & 0x7FFFFFFFu);
        }
        ouro_topk_build_zonemaps(keys.data(), N, zm.data(), nm);
        bench_topk_suite("TopK-100M-K10 [Uniform]",    keys, payloads, zm, 10,  1);
        bench_topk_suite("TopK-100M-K10 [Uniform]",    keys, payloads, zm, 10,  4);
    }

    // Phase 2: Adaptive Dense Perfect-Hash Join (DistA-1M-FullProbe) via C-ABI
    {
        constexpr size_t B = 1000000ULL;
        std::vector<int32_t> bk(B);
        std::vector<uint8_t> bp(B);
        for (size_t i = 0; i < B; ++i) {
            bk[i] = static_cast<int32_t>(i + 1);
            bp[i] = static_cast<uint8_t>((i & 7) == 0 ? 1 : 0);
        }
        std::vector<int32_t> pk(N), pp(N), pc(N);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        for (size_t i = 0; i < N; ++i) {
            pk[i] = static_cast<int32_t>((xorshift64(rng) % B) + 1);
            pp[i] = 1000 + static_cast<int32_t>(xorshift64(rng) % 5000);
            pc[i] = static_cast<int32_t>(xorshift64(rng) % 10);
        }
        // Single-shot dummy date pointer not used when apply_date_filter=0
        int32_t dummy_date = 19950915;

        for (uint32_t threads : {1u, 4u}) {
            OuroHJOut out{};
            auto run_hj = [&]() {
                auto t0 = std::chrono::steady_clock::now();
                int32_t rc = ouro_hj_exec(bk.data(), bp.data(), B,
                                          pk.data(), &dummy_date, pp.data(), pc.data(), N,
                                          0, 99999999, 0, threads, &out);
                auto t1 = std::chrono::steady_clock::now();
                if (rc != OURO_OK) { std::fprintf(stderr, "HJ failed: %s\n", ouro_err_str(rc)); std::exit(1); }
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            run_hj();
            double ms = median3(run_hj(), run_hj(), run_hj());
            double gbps = (static_cast<double>(N) * 12.0 / 1e9) / (ms / 1e3);
            std::printf("%-26s %uT | C-ABI %7.2f ms (%5.2f GB/s) | mode=%u | matched=%lu\n",
                        "HJ-DistA-1M-FullProbe", threads, ms, gbps, out.plan_mode,
                        static_cast<unsigned long>(out.matched_rows));
        }
    }

    return 0;
}
