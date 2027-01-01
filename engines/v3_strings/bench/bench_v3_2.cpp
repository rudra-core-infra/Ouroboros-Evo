#include "v32_ir.h"
#include "v32_jit.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace {

inline bool bm_valid(const uint64_t* bm, size_t r) {
    return ((bm[r >> 6] >> (r & 63)) & 1ULL) != 0;
}

V32StrPredDesc make_str_pred(uint8_t op, const std::vector<std::string>& lits) {
    V32StrPredDesc d{};
    d.op = op;
    d.num_literals = static_cast<uint8_t>(lits.size());
    for (size_t i = 0; i < lits.size(); ++i) {
        d.lit_lens[i] = static_cast<uint16_t>(lits[i].size());
        std::memcpy(d.lits[i], lits[i].data(), lits[i].size());
    }
    return d;
}

/* Fast deterministic PRNG (xorshift64*) for reproducible 100M-row generation */
inline uint64_t xs64(uint64_t& s) {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

struct RawStringPool {
    std::vector<uint8_t> blob;
    std::vector<uint32_t> off;
    std::vector<uint32_t> len;
    explicit RawStringPool(const std::vector<std::string>& dict) {
        off.resize(dict.size());
        len.resize(dict.size());
        size_t total = 0;
        for (const auto& s : dict) total += s.size();
        blob.reserve(total);
        for (size_t i = 0; i < dict.size(); ++i) {
            off[i] = static_cast<uint32_t>(blob.size());
            len[i] = static_cast<uint32_t>(dict[i].size());
            blob.insert(blob.end(), dict[i].begin(), dict[i].end());
        }
    }
    bool starts_with(uint32_t id, const char* pfx, size_t plen) const {
        if (len[id] < plen) return false;
        return std::memcmp(blob.data() + off[id], pfx, plen) == 0;
    }
    bool eq(uint32_t id, const char* lit, size_t l) const {
        if (len[id] != l) return false;
        return std::memcmp(blob.data() + off[id], lit, l) == 0;
    }
};

double median_ms(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int compare_gb(const std::vector<V32GroupRow>& a, const std::vector<V32GroupRow>& b) {
    int mm = (a.size() != b.size()) ? 1 : 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i].key != b[i].key || a[i].count != b[i].count || a[i].sum_i64 != b[i].sum_i64) ++mm;
    }
    return mm;
}

int compare_tk(const std::vector<V32TopKItem>& a, const std::vector<V32TopKItem>& b) {
    int mm = (a.size() != b.size()) ? 1 : 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i].key != b[i].key || a[i].row_id != b[i].row_id) ++mm;
    }
    return mm;
}

} // namespace

int main(int argc, char** argv) {
    size_t rows = 100'000'000ULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0) rows = std::strtoull(argv[++i], nullptr, 10);
    }

    std::printf("=== Ouroboros-Evo v3.2 Benchmark (%zu rows, 5%% NULLs) ===\n", rows);

    // Realistic vocabularies: 500 URLs (~20% match https://api.prod/) + 64 regions
    std::vector<std::string> url_dict(500);
    for (size_t i = 0; i < url_dict.size(); ++i) {
        if (i < 100) url_dict[i] = "https://api.prod/v2/service-" + std::to_string(i) + "/orders";
        else if (i < 250) url_dict[i] = "https://api.staging/v1/service-" + std::to_string(i) + "/debug";
        else url_dict[i] = "https://cdn.static/assets/bundle-" + std::to_string(i) + ".min.js";
    }
    std::vector<std::string> reg_dict(64);
    const char* core_regs[3] = {"us-east", "eu-west", "ap-south"};
    for (size_t i = 0; i < 64; ++i) {
        if (i < 3) reg_dict[i] = core_regs[i];
        else reg_dict[i] = "edge-zone-" + std::to_string(i);
    }
    RawStringPool raw_url_pool(url_dict);
    RawStringPool raw_reg_pool(reg_dict);

    // Generate raw columns (~2.01 GB at 100M rows)
    const size_t bm_words = (rows + 63) / 64;
    std::vector<uint32_t> url_idx(rows), reg_idx(rows);
    std::vector<int32_t> group_id(rows), price(rows), score(rows);
    std::vector<uint64_t> null_bm(bm_words, 0ULL);

    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < rows; ++i) {
        const uint64_t r = xs64(seed);
        url_idx[i]  = static_cast<uint32_t>(r % 500);
        reg_idx[i]  = static_cast<uint32_t>((r >> 12) % 64);
        group_id[i] = static_cast<int32_t>((r >> 20) & 1023);
        price[i]    = static_cast<int32_t>((r >> 30) & 0xFFFFFu); // 20-bit
        score[i]    = static_cast<int32_t>((r >> 40) & 0xFFFFFu); // 20-bit
        if (((r >> 60) % 20) != 0) null_bm[i >> 6] |= (1ULL << (i & 63)); // 95% valid, 5% NULL
    }

    // Plant guaranteed high-score rows in late blocks only mildly to test real Zone-Map pruning fairly
    const char* PFX = "https://api.prod/";
    const size_t PFX_LEN = std::strlen(PFX);
    const size_t raw_bytes = rows * (sizeof(uint32_t) * 2 + sizeof(int32_t) * 3) + bm_words * sizeof(uint64_t);

    // Uncompressed -O3 Benchmark 1: GROUP BY (real byte-level memcmp string checks!)
    auto run_raw_gb = [&](size_t nt) -> std::pair<double, std::vector<V32GroupRow>> {
        std::vector<double> samples;
        std::vector<V32GroupRow> final_out;
        for (int it = 0; it < 3; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::vector<V32GroupRow>> locals(nt);
            auto work = [&](size_t tid, size_t lo, size_t hi) {
                auto& tab = locals[tid];
                tab.assign(1024, V32GroupRow{});
                for (size_t i = lo; i < hi; ++i) {
                    if (!bm_valid(null_bm.data(), i)) continue;
                    if (!raw_url_pool.starts_with(url_idx[i], PFX, PFX_LEN)) continue;
                    const uint32_t rg = reg_idx[i];
                    if (!raw_reg_pool.eq(rg, "us-east", 7) &&
                        !raw_reg_pool.eq(rg, "eu-west", 7) &&
                        !raw_reg_pool.eq(rg, "ap-south", 8)) continue;
                    const int32_t g = group_id[i];
                    auto& s = tab[static_cast<size_t>(g)];
                    if (!s.occupied) { s.key = g; s.occupied = 1; }
                    s.count += 1;
                    const int32_t v = price[i];
                    s.sum_i64 += v;
                    if (s.occupied == 1) { s.occupied = 2; s.min_i32 = v; s.max_i32 = v; }
                    else {
                        if (v < s.min_i32) s.min_i32 = v;
                        if (v > s.max_i32) s.max_i32 = v;
                    }
                }
            };
            if (nt == 1) work(0, 0, rows);
            else {
                std::vector<std::thread> pool;
                for (size_t t = 0; t < nt; ++t) {
                    pool.emplace_back([&, t]() { work(t, (rows * t) / nt, (rows * (t + 1)) / nt); });
                }
                for (auto& th : pool) th.join();
            }
            for (size_t t = 1; t < nt; ++t) {
                for (size_t g = 0; g < 1024; ++g) {
                    const auto& s = locals[t][g];
                    if (!s.occupied) continue;
                    auto& d = locals[0][g];
                    if (!d.occupied) d = s;
                    else {
                        d.count += s.count; d.sum_i64 += s.sum_i64;
                        if (s.min_i32 < d.min_i32) d.min_i32 = s.min_i32;
                        if (s.max_i32 > d.max_i32) d.max_i32 = s.max_i32;
                    }
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            samples.push_back(ms);
            if (it == 2) {
                for (const auto& s : locals[0]) if (s.occupied) final_out.push_back(s);
            }
        }
        return {median_ms(samples), std::move(final_out)};
    };

    // Uncompressed -O3 Benchmark 2: Filtered Top-K LIMIT 100
    auto run_raw_tk = [&](size_t nt) -> std::pair<double, std::vector<V32TopKItem>> {
        constexpr size_t K = 100;
        using Heap = std::priority_queue<V32TopKItem, std::vector<V32TopKItem>, ouro::v32::TopKWorstFirst>;
        std::vector<double> samples;
        std::vector<V32TopKItem> final_out;
        for (int it = 0; it < 3; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<Heap> heaps(nt);
            auto work = [&](size_t tid, size_t lo, size_t hi) {
                auto& hp = heaps[tid];
                for (size_t i = lo; i < hi; ++i) {
                    if (!bm_valid(null_bm.data(), i)) continue;
                    if (!raw_url_pool.starts_with(url_idx[i], PFX, PFX_LEN)) continue;
                    const V32TopKItem cand{score[i], 0, static_cast<uint64_t>(i)};
                    if (hp.size() < K) hp.push(cand);
                    else if (ouro::v32::topk_better(cand, hp.top())) { hp.pop(); hp.push(cand); }
                }
            };
            if (nt == 1) work(0, 0, rows);
            else {
                std::vector<std::thread> pool;
                for (size_t t = 0; t < nt; ++t) {
                    pool.emplace_back([&, t]() { work(t, (rows * t) / nt, (rows * (t + 1)) / nt); });
                }
                for (auto& th : pool) th.join();
            }
            Heap merged;
            for (size_t t = 0; t < nt; ++t) {
                while (!heaps[t].empty()) {
                    const auto it2 = heaps[t].top(); heaps[t].pop();
                    if (merged.size() < K) merged.push(it2);
                    else if (ouro::v32::topk_better(it2, merged.top())) { merged.pop(); merged.push(it2); }
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            samples.push_back(ms);
            if (it == 2) {
                while (!merged.empty()) { final_out.push_back(merged.top()); merged.pop(); }
                std::sort(final_out.begin(), final_out.end(), [](const V32TopKItem& a, const V32TopKItem& b) {
                    return (a.key != b.key) ? (a.key > b.key) : (a.row_id < b.row_id);
                });
            }
        }
        return {median_ms(samples), std::move(final_out)};
    };

    auto [raw_gb_1t_ms, ref_gb] = run_raw_gb(1);
    auto [raw_gb_4t_ms, ref_gb4] = run_raw_gb(4);
    auto [raw_tk_1t_ms, ref_tk] = run_raw_tk(1);
    auto [raw_tk_4t_ms, ref_tk4] = run_raw_tk(4);
    (void)ref_gb4; (void)ref_tk4;

    // Pack one column at a time and free raw buffer immediately (keeps peak RAM < ~2.3 GB!)
    V32StrCol c_url{}, c_reg{};
    V32ColI32 c_gid{}, c_price{}, c_score{};

    {
        std::vector<const uint8_t*> ptrs(rows);
        std::vector<uint32_t> lens(rows);
        for (size_t i = 0; i < rows; ++i) {
            const uint32_t id = url_idx[i];
            ptrs[i] = raw_url_pool.blob.data() + raw_url_pool.off[id];
            lens[i] = raw_url_pool.len[id];
        }
        std::vector<uint32_t>().swap(url_idx);
        ouro_v32_pack_str(ptrs.data(), lens.data(), null_bm.data(), rows, &c_url);
    }
    {
        std::vector<const uint8_t*> ptrs(rows);
        std::vector<uint32_t> lens(rows);
        for (size_t i = 0; i < rows; ++i) {
            const uint32_t id = reg_idx[i];
            ptrs[i] = raw_reg_pool.blob.data() + raw_reg_pool.off[id];
            lens[i] = raw_reg_pool.len[id];
        }
        std::vector<uint32_t>().swap(reg_idx);
        ouro_v32_pack_str(ptrs.data(), lens.data(), null_bm.data(), rows, &c_reg);
    }
    ouro_v32_pack_i32(group_id.data(), null_bm.data(), rows, &c_gid);
    std::vector<int32_t>().swap(group_id);
    ouro_v32_pack_i32(price.data(), null_bm.data(), rows, &c_price);
    std::vector<int32_t>().swap(price);
    ouro_v32_pack_i32(score.data(), null_bm.data(), rows, &c_score);
    std::vector<int32_t>().swap(score);
    std::vector<uint64_t>().swap(null_bm);

    const size_t comp_bytes =
        c_url.codes_bytes + c_url.null_bytes + c_url.dict_blob_bytes +
        c_reg.codes_bytes + c_reg.null_bytes + c_reg.dict_blob_bytes +
        c_gid.data_bytes + c_gid.null_bytes +
        c_price.data_bytes + c_price.null_bytes +
        c_score.data_bytes + c_score.null_bytes;
    const double raw_gb_sz = static_cast<double>(raw_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double comp_mb_sz = static_cast<double>(comp_bytes) / (1024.0 * 1024.0);
    const double comp_ratio = static_cast<double>(raw_bytes) / static_cast<double>(comp_bytes);

    std::printf("Footprint: raw=%.2f GB -> compressed=%.2f MB (ratio=%.2fx)\n", raw_gb_sz, comp_mb_sz, comp_ratio);
    std::printf("  url_prefix: W=%u dict=%zu fsst=%zuB/%zuB\n", c_url.bit_width, c_url.dict_size, c_url.dict_blob_bytes, c_url.dict_raw_bytes);
    std::printf("  region_code: W=%u dict=%zu fsst=%zuB/%zuB\n", c_reg.bit_width, c_reg.dict_size, c_reg.dict_blob_bytes, c_reg.dict_raw_bytes);
    std::printf("  group_id W=%u | price W=%u | score W=%u\n", c_gid.bit_width, c_price.bit_width, c_score.bit_width);

    ouro::v32::V32Engine eng;
    eng.init();

    // Benchmark 1: String Filter + GroupBy
    V32GroupBySpec gbs{};
    gbs.key_kind = OURO_V32_KEY_I32;
    gbs.use_str0 = 1;
    gbs.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
    gbs.use_str1 = 1;
    gbs.str_pred1 = make_str_pred(OURO_V32_STR_IN_SET, {"us-east", "eu-west", "ap-south"});
    V32GroupByPlan gbp{};
    ouro_v32_compile_gb_plan(&gbs, &c_url, &c_reg, nullptr, &c_gid, nullptr, &c_price, &gbp);
    eng.compile_gb(gbp);
    const double gb_compile_us = eng.last_compile_us;

    auto bench_gb = [&](size_t nt) {
        std::vector<double> samples;
        std::vector<V32GroupRow> out;
        V32ExecStats st{};
        for (int it = 0; it < 3; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            out = eng.execute_groupby(gbp, &c_url, &c_reg, nullptr, &c_gid, nullptr, &c_price, nt, false, &st);
            samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return std::tuple{median_ms(samples), out, st};
    };
    auto [gb_1t_ms, gb_1t_out, gb_1t_st] = bench_gb(1);
    auto [gb_4t_ms, gb_4t_out, gb_4t_st] = bench_gb(4);
    const int gb_mm1 = compare_gb(gb_1t_out, ref_gb);
    const int gb_mm4 = compare_gb(gb_4t_out, ref_gb);
    const double eff_gb1 = raw_gb_sz / (gb_1t_ms / 1000.0);
    const double eff_gb4 = raw_gb_sz / (gb_4t_ms / 1000.0);
    std::printf("\n[Bench 1] GROUP BY (url LIKE 'https://api.prod/%%' AND region IN (...), G=1024, ZM=OFF)\n");
    std::printf("  JIT compile: %.1f us | matched=%llu\n", gb_compile_us, static_cast<unsigned long long>(gb_1t_st.matched_rows));
    std::printf("  1T: raw=%.1f ms | evo=%.1f ms (%.2fx speedup, %.2f GB/s eff) mm=%d\n",
                raw_gb_1t_ms, gb_1t_ms, raw_gb_1t_ms / gb_1t_ms, eff_gb1, gb_mm1);
    std::printf("  4T: raw=%.1f ms | evo=%.1f ms (%.2fx speedup, %.2f GB/s eff) mm=%d\n",
                raw_gb_4t_ms, gb_4t_ms, raw_gb_4t_ms / gb_4t_ms, eff_gb4, gb_mm4);

    // Benchmark 2: Filtered Top-K LIMIT 100 (ZM=OFF & ZM=ON)
    int tk_mm_total = 0;
    std::printf("\n[Bench 2] Filtered Top-K LIMIT 100 (url LIKE 'https://api.prod/%%' ORDER BY score DESC)\n");
    for (uint8_t zm = 0; zm <= 1; ++zm) {
        V32TopKSpec tks{};
        tks.k = 100;
        tks.use_str0 = 1;
        tks.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
        tks.enable_zm = zm;
        V32TopKPlan tkp{};
        ouro_v32_compile_topk_plan(&tks, &c_url, nullptr, nullptr, &c_score, &tkp);
        eng.compile_tk(tkp);
        const double tk_compile_us = eng.last_compile_us;

        auto bench_tk = [&](size_t nt) {
            std::vector<double> samples;
            std::vector<V32TopKItem> out;
            V32ExecStats st{};
            for (int it = 0; it < 3; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                out = eng.execute_topk(tkp, &c_url, nullptr, nullptr, &c_score, nt, false, &st);
                samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            return std::tuple{median_ms(samples), out, st};
        };
        auto [tk_1t_ms, tk_1t_out, tk_1t_st] = bench_tk(1);
        auto [tk_4t_ms, tk_4t_out, tk_4t_st] = bench_tk(4);
        const int tk_mm1 = compare_tk(tk_1t_out, ref_tk);
        const int tk_mm4 = compare_tk(tk_4t_out, ref_tk);
        tk_mm_total += tk_mm1 + tk_mm4;
        const double eff_tk1 = raw_gb_sz / (tk_1t_ms / 1000.0);
        const double eff_tk4 = raw_gb_sz / (tk_4t_ms / 1000.0);
        std::printf("  ZM=%s (compile=%.1f us, zm_skip=%llu, fast_skip=%llu)\n",
                    zm ? "ON " : "OFF", tk_compile_us,
                    static_cast<unsigned long long>(tk_1t_st.zm_skipped_blocks),
                    static_cast<unsigned long long>(tk_1t_st.fast_skip_vecs));
        std::printf("    1T: raw=%.1f ms | evo=%.1f ms (%.2fx speedup, %.2f GB/s eff) mm=%d\n",
                    raw_tk_1t_ms, tk_1t_ms, raw_tk_1t_ms / tk_1t_ms, eff_tk1, tk_mm1);
        std::printf("    4T: raw=%.1f ms | evo=%.1f ms (%.2fx speedup, %.2f GB/s eff) mm=%d\n",
                    raw_tk_4t_ms, tk_4t_ms, raw_tk_4t_ms / tk_4t_ms, eff_tk4, tk_mm4);
    }

    ouro_v32_free_str(&c_url);
    ouro_v32_free_str(&c_reg);
    ouro_v32_free_i32(&c_gid);
    ouro_v32_free_i32(&c_price);
    ouro_v32_free_i32(&c_score);
    return (gb_mm1 == 0 && gb_mm4 == 0 && tk_mm_total == 0) ? 0 : 1;
}
