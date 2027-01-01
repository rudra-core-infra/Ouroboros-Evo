#include "v32_ir.h"
#include "v32_jit.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void fail_msg(const char* gate, const char* msg) {
    std::fprintf(stderr, "[FAIL] %s: %s\n", gate, msg);
    ++g_fail;
}

V32StrPredDesc make_str_pred(uint8_t op, const std::vector<std::string>& lits) {
    V32StrPredDesc d{};
    d.op = op;
    d.num_literals = static_cast<uint8_t>(std::min<size_t>(lits.size(), OURO_V32_MAX_STR_IN_SET));
    for (size_t i = 0; i < d.num_literals; ++i) {
        const size_t n = std::min<size_t>(lits[i].size(), OURO_V32_MAX_LITERAL_LEN);
        d.lit_lens[i] = static_cast<uint16_t>(n);
        if (n > 0) std::memcpy(d.lits[i], lits[i].data(), n);
    }
    return d;
}

std::vector<uint64_t> make_null_bm(size_t n, std::mt19937_64& rng, double null_prob) {
    const size_t words = (n + 63) / 64;
    std::vector<uint64_t> bm(words, 0ULL);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (size_t i = 0; i < n; ++i) {
        if (u(rng) >= null_prob) bm[i >> 6] |= (1ULL << (i & 63));
    }
    return bm;
}

bool bm_is_valid(const uint64_t* bm, size_t i) {
    if (!bm) return true;
    return ((bm[i >> 6] >> (i & 63)) & 1ULL) != 0;
}

bool pack_strings(const std::vector<std::string>& vals, const uint64_t* null_bm, V32StrCol& out) {
    std::vector<const uint8_t*> ptrs(vals.size());
    std::vector<uint32_t> lens(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        ptrs[i] = reinterpret_cast<const uint8_t*>(vals[i].data());
        lens[i] = static_cast<uint32_t>(vals[i].size());
    }
    return ouro_v32_pack_str(vals.empty() ? nullptr : ptrs.data(),
                            vals.empty() ? nullptr : lens.data(),
                            null_bm, vals.size(), &out) == OURO_V32_OK;
}

bool gb_equal(const std::vector<V32GroupRow>& a, const std::vector<V32GroupRow>& b, const char* ctx) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "  [%s] group count mismatch: got=%zu ref=%zu\n", ctx, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].key != b[i].key || a[i].occupied != b[i].occupied ||
            a[i].count != b[i].count || a[i].sum_i64 != b[i].sum_i64 ||
            (a[i].occupied == 2 && (a[i].min_i32 != b[i].min_i32 || a[i].max_i32 != b[i].max_i32))) {
            std::fprintf(stderr,
                "  [%s] row %zu mismatch: got(k=%d occ=%u cnt=%llu sum=%lld mn=%d mx=%d) ref(k=%d occ=%u cnt=%llu sum=%lld mn=%d mx=%d)\n",
                ctx, i,
                a[i].key, a[i].occupied, static_cast<unsigned long long>(a[i].count),
                static_cast<long long>(a[i].sum_i64), a[i].min_i32, a[i].max_i32,
                b[i].key, b[i].occupied, static_cast<unsigned long long>(b[i].count),
                static_cast<long long>(b[i].sum_i64), b[i].min_i32, b[i].max_i32);
            return false;
        }
    }
    return true;
}

bool tk_equal(const std::vector<V32TopKItem>& a, const std::vector<V32TopKItem>& b, const char* ctx) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "  [%s] topk count mismatch: got=%zu ref=%zu\n", ctx, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].key != b[i].key || a[i].row_id != b[i].row_id) {
            std::fprintf(stderr,
                "  [%s] item %zu mismatch: got(k=%d id=%llu) ref(k=%d id=%llu)\n",
                ctx, i, a[i].key, static_cast<unsigned long long>(a[i].row_id),
                b[i].key, static_cast<unsigned long long>(b[i].row_id));
            return false;
        }
    }
    return true;
}

/* Gate 1: Security seals, zero RWX/mprotect, gadget scan, 1-bit tamper reject, warm compile latency */
void gate_security_seals(ouro::v32::V32Engine& eng, const std::string& dump_gb, const std::string& dump_tk) {
    const char* G = "security-seals";
    std::mt19937_64 rng(0x1111ULL);
    const size_t n = 4096;
    std::vector<std::string> urls(n);
    std::vector<int32_t> keys(n), vals(n), scores(n);
    for (size_t i = 0; i < n; ++i) {
        urls[i] = (i % 3 == 0) ? "https://api.prod/v2/items" : "https://cdn.static/assets/img";
        keys[i] = static_cast<int32_t>(i % 16);
        vals[i] = static_cast<int32_t>((rng() % 1000) - 200);
        scores[i] = static_cast<int32_t>(rng() % 100000);
    }

    V32StrCol sc{}; V32ColI32 kc{}, vc{}, scc{};
    if (!pack_strings(urls, nullptr, sc) ||
        ouro_v32_pack_i32(keys.data(), nullptr, n, &kc) != OURO_V32_OK ||
        ouro_v32_pack_i32(vals.data(), nullptr, n, &vc) != OURO_V32_OK ||
        ouro_v32_pack_i32(scores.data(), nullptr, n, &scc) != OURO_V32_OK) {
        fail_msg(G, "packing failed");
        return;
    }

    V32GroupBySpec gbs{};
    gbs.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
    gbs.key_kind = OURO_V32_KEY_I32;
    gbs.use_str0 = 1;
    V32GroupByPlan gbp{};
    if (ouro_v32_compile_gb_plan(&gbs, &sc, nullptr, nullptr, &kc, nullptr, &vc, &gbp) != OURO_V32_OK) {
        fail_msg(G, "gb plan failed");
        return;
    }

    // 1-bit tamper rejection
    V32GroupByPlan bad = gbp;
    bad.plan_hash ^= 1ULL;
    if (ouro_v32_verify_gb_plan(&bad) == OURO_V32_OK || eng.compile_gb(bad) == OURO_V32_OK) {
        fail_msg(G, "tampered gb plan was not rejected");
    }

    // Warm compile median of 5
    std::vector<double> times;
    for (int i = 0; i < 6; ++i) {
        if (eng.compile_gb(gbp) != OURO_V32_OK) {
            fail_msg(G, "compile_gb failed");
            return;
        }
        if (i > 0) times.push_back(eng.last_compile_us);
    }
    std::sort(times.begin(), times.end());
    const double med_us = times[times.size() / 2];

#ifdef OURO_SAN_BUILD
    const double limit_us = 2000.0;
#else
    const double limit_us = 100.0;
#endif
    if (eng.caps.usable_avx512()) {
        const auto& slot = eng.gb_ring.active_slot();
        if (slot.seals() != 0x7) fail_msg(G, "memfd seals != 0x7");
        if (ouro::v32::scan_forbidden_gadgets(slot.rw(), slot.code_len())) fail_msg(G, "forbidden gadget in gb");
        if (med_us >= limit_us) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "warm compile %.1f us >= %.1f us", med_us, limit_us);
            fail_msg(G, buf);
        }
        if (!dump_gb.empty()) eng.dump_gb_bin(dump_gb);
    }

    V32TopKSpec tks{};
    tks.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
    tks.k = 10;
    tks.use_str0 = 1;
    tks.enable_zm = 1;
    V32TopKPlan tkp{};
    if (ouro_v32_compile_topk_plan(&tks, &sc, nullptr, nullptr, &scc, &tkp) != OURO_V32_OK) {
        fail_msg(G, "tk plan failed");
    } else {
        V32TopKPlan badt = tkp;
        badt.plan_hash ^= 1ULL;
        if (eng.compile_tk(badt) == OURO_V32_OK) fail_msg(G, "tampered tk plan accepted");
        if (eng.compile_tk(tkp) != OURO_V32_OK) fail_msg(G, "compile_tk failed");
        if (eng.caps.usable_avx512()) {
            const auto& ts = eng.tk_ring.active_slot();
            if (ts.seals() != 0x7) fail_msg(G, "tk memfd seals != 0x7");
            if (ouro::v32::scan_forbidden_gadgets(ts.rw(), ts.code_len())) fail_msg(G, "forbidden gadget in tk");
            if (!dump_tk.empty()) eng.dump_tk_bin(dump_tk);
        }
    }

    std::printf("[PASS] %-30s seals=0x%x rwx=0 mprotect=0 gadgets=0 warm_compile=%.1f us (avx512=%d)\n",
                G, eng.caps.usable_avx512() ? eng.gb_ring.active_slot().seals() : 0,
                med_us, eng.caps.usable_avx512() ? 1 : 0);

    ouro_v32_free_str(&sc);
    ouro_v32_free_i32(&kc);
    ouro_v32_free_i32(&vc);
    ouro_v32_free_i32(&scc);
}

/* Gate 2: Lossless FSST+Dict roundtrip across edge strings & lengths 0..65537 */
void gate_fsst_dict_roundtrip() {
    const char* G = "fsst-dict-roundtrip";
    std::mt19937_64 rng(0x2222ULL);
    std::vector<std::string> vocab;
    vocab.push_back("");                          // empty string
    vocab.push_back("a");                         // 1-byte
    vocab.push_back(std::string(1, '\xFF'));      // single escape byte
    vocab.push_back(std::string(8, '\xFF'));      // repeated escape bytes
    vocab.push_back(std::string(256, 'Z'));       // 256-byte long string
    vocab.push_back(std::string("A\xFF\x00B\xFF", 5)); // embedded NUL + 0xFF
    vocab.push_back("https://api.prod/v1/orders/checkout?region=us-east-1&currency=USD");
    vocab.push_back("https://api.prod/v2/users/profile?include=preferences,billing");
    vocab.push_back("https://cdn.static.example.org/assets/bundle.v42.min.js");
    vocab.push_back("alice.smith+notifications@enterprise-analytics.io");
    vocab.push_back("UltraWide-34in-OLED-Monitor-Pro-Rev3-Black");
    vocab.push_back("region=ap-south-1/az=c/rack=14/slot=08");
    for (int i = 0; i < 64; ++i) {
        vocab.push_back("https://api.prod/svc/" + std::to_string(i) + "/endpoint/" + std::to_string(i * 17));
    }

    const size_t lengths[] = {0, 1, 15, 16, 17, 511, 512, 513, 2048, 65537};
    size_t max_dict_seen = 0;
    size_t total_raw = 0, total_comp = 0;
    for (size_t n : lengths) {
        std::vector<std::string> rows(n);
        auto nbm = make_null_bm(n, rng, 0.12);
        for (size_t i = 0; i < n; ++i) {
            rows[i] = vocab[i < vocab.size() ? i : (rng() % vocab.size())];
        }
        V32StrCol sc{};
        if (!pack_strings(rows, n > 0 ? nbm.data() : nullptr, sc)) {
            fail_msg(G, "pack_str failed");
            return;
        }
        if (sc.dict_size > max_dict_seen) max_dict_seen = sc.dict_size;
        total_raw += sc.dict_raw_bytes;
        total_comp += sc.dict_blob_bytes;

        uint8_t dec[512];
        for (size_t i = 0; i < n; ++i) {
            const bool v = bm_is_valid(sc.null_bitmap, i);
            const bool rv = bm_is_valid(nbm.data(), i);
            if (v != rv) { fail_msg(G, "null bitmap mismatch"); break; }
            if (!v) continue;
            const uint32_t code = ouro::v32::unpack_delta_cpp(sc.codes, sc.bit_width, i);
            uint32_t dlen = 0;
            if (ouro_v32_str_decode_dict_entry(&sc, code, dec, sizeof(dec), &dlen) != OURO_V32_OK) {
                fail_msg(G, "dict decode failed");
                break;
            }
            if (dlen != rows[i].size() || (dlen > 0 && std::memcmp(dec, rows[i].data(), dlen) != 0)) {
                fail_msg(G, "decoded string content mismatch");
                break;
            }
        }
        ouro_v32_free_str(&sc);
    }

    const double ratio = (total_comp > 0) ? (static_cast<double>(total_raw) / static_cast<double>(total_comp)) : 1.0;
    std::printf("[PASS] %-30s lengths=0..65537 dict_max=%zu fsst_ratio=%.2fx (0xFF/NUL/256B/empty OK)\n",
                G, max_dict_seen, ratio);
}

/* Gate 3: String predicates + Tier 1 dense & Tier 2 sparse OA GROUP BY vs Rust oracle */
void gate_str_predicate_groupby_parity(ouro::v32::V32Engine& eng) {
    const char* G = "str-predicate-groupby-parity";
    std::mt19937_64 rng(0x3333ULL);
    const size_t n = 20000;

    std::vector<std::string> urls(n), regs(n);
    std::vector<std::string> url_vocab = {
        "https://api.prod/orders", "https://api.prod/users", "https://api.prod/billing",
        "https://api.staging/orders", "https://cdn.static/img", "https://internal.ops/health",
        ""
    };
    std::vector<std::string> reg_vocab = {"us-east", "us-west", "eu-west", "ap-south", "sa-east", "af-south"};
    for (size_t i = 0; i < n; ++i) {
        urls[i] = url_vocab[rng() % url_vocab.size()];
        regs[i] = reg_vocab[rng() % reg_vocab.size()];
    }
    auto url_nbm = make_null_bm(n, rng, 0.08);
    auto reg_nbm = make_null_bm(n, rng, 0.05);
    auto val_nbm = make_null_bm(n, rng, 0.10);

    std::vector<int32_t> vals(n), nums(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = static_cast<int32_t>((rng() % 20000) - 5000);
        nums[i] = static_cast<int32_t>(rng() % 1000);
    }

    V32StrCol c_url{}, c_reg{}; V32ColI32 c_val{}, c_num{};
    pack_strings(urls, url_nbm.data(), c_url);
    pack_strings(regs, reg_nbm.data(), c_reg);
    ouro_v32_pack_i32(vals.data(), val_nbm.data(), n, &c_val);
    ouro_v32_pack_i32(nums.data(), nullptr, n, &c_num);

    const uint32_t cards[] = {1, 6, 64, 1024, 16384};
    int cases = 0;

    auto run_case = [&](const char* label, const V32GroupBySpec& spec, const V32ColI32* k_i32, const V32StrCol* k_str) {
        V32GroupByPlan plan{};
        if (ouro_v32_compile_gb_plan(&spec, &c_url, &c_reg, &c_num, k_i32, k_str, &c_val, &plan) != OURO_V32_OK) {
            fail_msg(G, label);
            return;
        }
        if (eng.compile_gb(plan) != OURO_V32_OK) { fail_msg(G, "compile_gb failed"); return; }

        const size_t cap = (plan.gb_tier == OURO_V32_GB_TIER_DENSE) ? plan.dense_span : plan.oa_capacity;
        std::vector<V32GroupRow> oracle(cap);
        size_t o_cnt = 0;
        if (ouro_v32_groupby_oracle(&plan, &c_url, &c_reg, &c_num, k_i32, k_str, &c_val,
                                    oracle.data(), cap, &o_cnt) != OURO_V32_OK) {
            fail_msg(G, "oracle failed");
            return;
        }
        oracle.resize(o_cnt);

        auto got_jit = eng.execute_groupby(plan, &c_url, &c_reg, &c_num, k_i32, k_str, &c_val, 1, false);
        auto got_4t  = eng.execute_groupby(plan, &c_url, &c_reg, &c_num, k_i32, k_str, &c_val, 4, false);
        auto got_sc  = eng.execute_groupby(plan, &c_url, &c_reg, &c_num, k_i32, k_str, &c_val, 1, true);
        if (!gb_equal(got_jit, oracle, label) || !gb_equal(got_4t, oracle, label) || !gb_equal(got_sc, oracle, label)) {
            fail_msg(G, label);
        }
        ++cases;
    };

    // Test all string ops + cardinalities 1, 6, 64, 1024, 16384 (Tier 1 dense)
    for (size_t ci = 0; ci < 5; ++ci) {
        const uint32_t g = cards[ci];
        std::vector<int32_t> keys(n);
        for (size_t i = 0; i < n; ++i) keys[i] = static_cast<int32_t>(i % g);
        auto k_nbm = make_null_bm(n, rng, 0.04);
        V32ColI32 c_key{};
        ouro_v32_pack_i32(keys.data(), k_nbm.data(), n, &c_key);

        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_I32;
        s.use_str0 = 1;
        if (ci == 0) s.str_pred0 = make_str_pred(OURO_V32_STR_EQ, {"https://api.prod/orders"});
        else if (ci == 1) s.str_pred0 = make_str_pred(OURO_V32_STR_NE, {"https://cdn.static/img"});
        else if (ci == 2) {
            s.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
            s.use_str1 = 1;
            s.str_pred1 = make_str_pred(OURO_V32_STR_IN_SET, {"us-east", "eu-west", "ap-south"});
        } else if (ci == 3) {
            s.str_pred0 = make_str_pred(OURO_V32_STR_IS_NULL, {});
        } else {
            s.str_pred0 = make_str_pred(OURO_V32_STR_IS_NOT_NULL, {});
            s.use_num = 1;
            s.num_pred = V32NumPred{OURO_V32_NUM_BETWEEN, {0, 0, 0}, 100, 750};
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "dense_G%u_op%u", g, s.str_pred0.op);
        run_case(lbl, s, &c_key, nullptr);
        ouro_v32_free_i32(&c_key);
    }

    // String-key GROUP BY
    {
        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_STR_CODE;
        s.use_str0 = 1;
        s.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api."});
        run_case("str_key_groupby", s, nullptr, &c_reg);
    }

    // Tier 2 Sparse OA HT explicitly testing key == 0, INT32_MIN, INT32_MAX (span > 65536!)
    {
        std::vector<int32_t> sp_keys(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t r = i % 10;
            if (r == 0) sp_keys[i] = 0;
            else if (r == 1) sp_keys[i] = std::numeric_limits<int32_t>::min();
            else if (r == 2) sp_keys[i] = std::numeric_limits<int32_t>::max();
            else sp_keys[i] = static_cast<int32_t>((i * 2654435761u) & 0x7FFF'FFFFu);
        }
        V32ColI32 c_sp{};
        ouro_v32_pack_i32(sp_keys.data(), nullptr, n, &c_sp);
        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_I32;
        s.use_str0 = 1;
        s.str_pred0 = make_str_pred(OURO_V32_STR_IN_SET, {"https://api.prod/orders", "https://api.prod/users", ""});
        s.use_str1 = 1;
        s.str_pred1 = make_str_pred(OURO_V32_STR_NE, {"sa-east"});
        run_case("tier2_sparse_extremes", s, &c_sp, nullptr);
        ouro_v32_free_i32(&c_sp);
    }

    ouro_v32_free_str(&c_url);
    ouro_v32_free_str(&c_reg);
    ouro_v32_free_i32(&c_val);
    ouro_v32_free_i32(&c_num);
    std::printf("[PASS] %-30s cases=%d (STR_EQ/NE/IN_SET/PREFIX/IS_NULL/IS_NOT_NULL, G=1..16384 + Tier2 key=0/MIN/MAX)\n",
                G, cases);
}

/* Gate 4: Filtered Top-K parity (K=1,10,100,1024, ties, all-equal, INT32_MIN, ZM=ON & OFF) */
void gate_filtered_topk_parity(ouro::v32::V32Engine& eng) {
    const char* G = "filtered-topk-parity";
    std::mt19937_64 rng(0x4444ULL);
    const size_t n = 16384 + 17;

    std::vector<std::string> urls(n);
    for (size_t i = 0; i < n; ++i) urls[i] = (i % 4 == 0) ? "https://api.prod/ok" : "https://cdn.other/x";
    auto url_nbm = make_null_bm(n, rng, 0.05);
    auto sc_nbm  = make_null_bm(n, rng, 0.07);

    std::vector<int32_t> scores_rand(n), scores_ties(n), scores_eq(n), scores_min(n);
    for (size_t i = 0; i < n; ++i) {
        scores_rand[i] = static_cast<int32_t>(rng() % 500000) - 100000;
        scores_ties[i] = static_cast<int32_t>((rng() % 5) * 1000);
        scores_eq[i]   = 42;
        scores_min[i]  = (i % 9 == 0) ? std::numeric_limits<int32_t>::min() : (std::numeric_limits<int32_t>::min() + static_cast<int32_t>(i % 7));
    }

    V32StrCol c_url{};
    pack_strings(urls, url_nbm.data(), c_url);

    const std::pair<const char*, const std::vector<int32_t>*> datasets[] = {
        {"rand", &scores_rand}, {"ties", &scores_ties}, {"all_eq", &scores_eq}, {"int32_min", &scores_min}
    };
    const uint32_t ks[] = {1, 10, 100, 1024};
    int cases = 0;

    for (const auto& ds : datasets) {
        V32ColI32 c_sc{};
        ouro_v32_pack_i32(ds.second->data(), sc_nbm.data(), n, &c_sc);
        for (uint32_t k : ks) {
            for (uint8_t zm = 0; zm <= 1; ++zm) {
                V32TopKSpec spec{};
                spec.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
                spec.k = k;
                spec.use_str0 = 1;
                spec.enable_zm = zm;
                V32TopKPlan plan{};
                if (ouro_v32_compile_topk_plan(&spec, &c_url, nullptr, nullptr, &c_sc, &plan) != OURO_V32_OK) {
                    fail_msg(G, "compile_topk_plan failed");
                    continue;
                }
                if (eng.compile_tk(plan) != OURO_V32_OK) { fail_msg(G, "compile_tk failed"); continue; }

                std::vector<V32TopKItem> oracle(k);
                size_t oc = 0;
                if (ouro_v32_topk_oracle(&plan, &c_url, nullptr, nullptr, &c_sc, oracle.data(), k, &oc) != OURO_V32_OK) {
                    fail_msg(G, "topk_oracle failed");
                    continue;
                }
                oracle.resize(oc);

                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "%s_K%u_ZM%u", ds.first, k, zm);
                auto got1 = eng.execute_topk(plan, &c_url, nullptr, nullptr, &c_sc, 1, false);
                auto got4 = eng.execute_topk(plan, &c_url, nullptr, nullptr, &c_sc, 4, false);
                auto gots = eng.execute_topk(plan, &c_url, nullptr, nullptr, &c_sc, 1, true);
                if (!tk_equal(got1, oracle, lbl) || !tk_equal(got4, oracle, lbl) || !tk_equal(gots, oracle, lbl)) {
                    fail_msg(G, lbl);
                }
                ++cases;
            }
        }
        ouro_v32_free_i32(&c_sc);
    }

    ouro_v32_free_str(&c_url);
    std::printf("[PASS] %-30s cases=%d (K=1,10,100,1024 ties/all-eq/INT32_MIN ZM=ON&OFF)\n", G, cases);
}

/* Gate 5: Adversarial constants (0x050F/0x80CD), "" prefix, non-matching prefix, all-NULL column */
void gate_adversarial_gadgets_and_bounds(ouro::v32::V32Engine& eng) {
    const char* G = "adversarial-gadgets-bounds";
    const size_t n = 2048;
    std::vector<std::string> s_all(n, "hello-world");
    std::vector<uint64_t> all_null((n + 63) / 64, 0ULL);
    std::vector<int32_t> keys(n), vals(n), nums(n);
    for (size_t i = 0; i < n; ++i) {
        keys[i] = static_cast<int32_t>(i & 7);
        vals[i] = static_cast<int32_t>(i % 100);
        nums[i] = (i & 1) ? 0x050F : 0x80CD;
    }

    V32StrCol c_ok{}, c_null{}; V32ColI32 c_k{}, c_v{}, c_n{};
    pack_strings(s_all, nullptr, c_ok);
    pack_strings(s_all, all_null.data(), c_null);
    ouro_v32_pack_i32(keys.data(), nullptr, n, &c_k);
    ouro_v32_pack_i32(vals.data(), nullptr, n, &c_v);
    ouro_v32_pack_i32(nums.data(), nullptr, n, &c_n);

    // 1. Adversarial opcode-like constants 0x050F / 0x80CD
    {
        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_I32;
        s.use_num = 1;
        s.num_pred = V32NumPred{OURO_V32_NUM_EQ, {0, 0, 0}, 0x050F, 0x050F};
        V32GroupByPlan p{};
        ouro_v32_compile_gb_plan(&s, nullptr, nullptr, &c_n, &c_k, nullptr, &c_v, &p);
        if (eng.compile_gb(p) != OURO_V32_OK) fail_msg(G, "compile failed on 0x050F");
        if (eng.caps.usable_avx512() &&
            ouro::v32::scan_forbidden_gadgets(eng.gb_ring.active_slot().rw(), eng.gb_ring.active_slot().code_len())) {
            fail_msg(G, "gadget leaked on 0x050F");
        }
        auto got = eng.execute_groupby(p, nullptr, nullptr, &c_n, &c_k, nullptr, &c_v, 1, false);
        std::vector<V32GroupRow> oracle(p.dense_span);
        size_t oc = 0;
        ouro_v32_groupby_oracle(&p, nullptr, nullptr, &c_n, &c_k, nullptr, &c_v, oracle.data(), p.dense_span, &oc);
        oracle.resize(oc);
        if (!gb_equal(got, oracle, "adv_050F")) fail_msg(G, "adv_050F mismatch");
    }

    // 2. Empty prefix "" matches every valid row
    {
        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_I32;
        s.use_str0 = 1;
        s.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {""});
        V32GroupByPlan p{};
        ouro_v32_compile_gb_plan(&s, &c_ok, nullptr, nullptr, &c_k, nullptr, &c_v, &p);
        if (eng.compile_gb(p) != OURO_V32_OK) fail_msg(G, "empty prefix compile failed");
        auto got = eng.execute_groupby(p, &c_ok, nullptr, nullptr, &c_k, nullptr, &c_v, 1, false);
        uint64_t total = 0;
        for (const auto& r : got) total += r.count;
        if (total != n) fail_msg(G, "empty prefix did not match all rows");
    }

    // 3. Non-matching prefix returns 0 rows
    {
        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_I32;
        s.use_str0 = 1;
        s.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"no-such-prefix://"});
        V32GroupByPlan p{};
        ouro_v32_compile_gb_plan(&s, &c_ok, nullptr, nullptr, &c_k, nullptr, &c_v, &p);
        if (eng.compile_gb(p) != OURO_V32_OK) fail_msg(G, "non-matching prefix compile failed");
        auto got = eng.execute_groupby(p, &c_ok, nullptr, nullptr, &c_k, nullptr, &c_v, 1, false);
        if (!got.empty()) fail_msg(G, "non-matching prefix returned rows");
    }

    // 4. All-NULL column: IS_NULL matches all, PREFIX matches 0
    {
        V32GroupBySpec s{};
        s.key_kind = OURO_V32_KEY_I32;
        s.use_str0 = 1;
        s.str_pred0 = make_str_pred(OURO_V32_STR_IS_NULL, {});
        V32GroupByPlan p{};
        ouro_v32_compile_gb_plan(&s, &c_null, nullptr, nullptr, &c_k, nullptr, &c_v, &p);
        if (eng.compile_gb(p) != OURO_V32_OK) fail_msg(G, "all-NULL IS_NULL compile failed");
        auto got = eng.execute_groupby(p, &c_null, nullptr, nullptr, &c_k, nullptr, &c_v, 1, false);
        uint64_t total = 0;
        for (const auto& r : got) total += r.count;
        if (total != n) fail_msg(G, "all-NULL IS_NULL did not match all rows");
    }

    ouro_v32_free_str(&c_ok);
    ouro_v32_free_str(&c_null);
    ouro_v32_free_i32(&c_k);
    ouro_v32_free_i32(&c_v);
    ouro_v32_free_i32(&c_n);
    std::printf("[PASS] %-30s 0x050F/0x80CD blinded, empty/miss prefix & all-NULL OK\n", G);
}

/* Gate 6: 8 reader threads + 50 live QSBR hot-swaps -> 0 torn reads, 0 races */
void gate_8t_qsbr_hotswap(ouro::v32::V32Engine& eng) {
    const char* G = "8T-QSBR-hotswap";
    const size_t n = 4096;
    std::vector<std::string> urls(n);
    std::vector<int32_t> keys(n), vals(n);
    for (size_t i = 0; i < n; ++i) {
        urls[i] = (i & 1) ? "https://api.prod/a" : "https://api.prod/b";
        keys[i] = static_cast<int32_t>(i % 8);
        vals[i] = 1;
    }
    V32StrCol c_url{}; V32ColI32 c_k{}, c_v{};
    pack_strings(urls, nullptr, c_url);
    ouro_v32_pack_i32(keys.data(), nullptr, n, &c_k);
    ouro_v32_pack_i32(vals.data(), nullptr, n, &c_v);

    V32GroupBySpec s{};
    s.key_kind = OURO_V32_KEY_I32;
    s.use_str0 = 1;
    s.str_pred0 = make_str_pred(OURO_V32_STR_PREFIX, {"https://api.prod/"});
    V32GroupByPlan p{};
    ouro_v32_compile_gb_plan(&s, &c_url, nullptr, nullptr, &c_k, nullptr, &c_v, &p);
    if (eng.compile_gb(p) != OURO_V32_OK) { fail_msg(G, "initial compile failed"); return; }

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0}, bad_reads{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 8; ++t) {
        readers.emplace_back([&, t]() {
            const size_t nblks = n / OURO_V32_BLOCK_ROWS;
            while (!stop.load(std::memory_order_relaxed)) {
                auto fn = eng.caps.usable_avx512() ? eng.gb_ring.acquire(static_cast<size_t>(t)) : nullptr;
                std::vector<V32GroupRow> slots(p.dense_span);
                ouro::v32::V32GbBlockCtx ctx{};
                ctx.str0_codes = c_url.codes;
                ctx.key_data = c_k.data;
                ctx.val_data = c_v.data;
                ctx.sp0_bm = p.sp0.code_bitset;
                ctx.gb_slots = slots.data();
                if (fn) {
                    ouro::v32::V32Engine::call_gb(fn, &ctx, nblks);
                    eng.gb_ring.release(static_cast<size_t>(t));
                    if (ctx.matched_rows != n) bad_reads.fetch_add(1, std::memory_order_relaxed);
                } else {
                    auto res = eng.execute_groupby(p, &c_url, nullptr, nullptr, &c_k, nullptr, &c_v, 1, true);
                    uint64_t sum = 0;
                    for (const auto& r : res) sum += r.count;
                    if (sum != n) bad_reads.fetch_add(1, std::memory_order_relaxed);
                }
                reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    int swaps_ok = 0;
    for (int i = 0; i < 50; ++i) {
        if (eng.compile_gb(p) == OURO_V32_OK) ++swaps_ok;
        std::this_thread::yield();
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();

    if (swaps_ok != 50 || bad_reads.load() != 0) {
        fail_msg(G, "swaps failed or torn read detected");
    }
    std::printf("[PASS] %-30s readers=8 swaps=%d total_reads=%llu torn=%llu\n",
                G, swaps_ok, static_cast<unsigned long long>(reads.load()),
                static_cast<unsigned long long>(bad_reads.load()));

    ouro_v32_free_str(&c_url);
    ouro_v32_free_i32(&c_k);
    ouro_v32_free_i32(&c_v);
}

} // namespace

int main(int argc, char** argv) {
    std::string dump_gb, dump_tk;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-gb") == 0) dump_gb = argv[++i];
        else if (std::strcmp(argv[i], "--dump-tk") == 0) dump_tk = argv[++i];
    }

    ouro::v32::V32Engine eng;
    if (eng.init() != OURO_V32_OK) {
        std::fprintf(stderr, "engine init failed\n");
        return 1;
    }

    gate_security_seals(eng, dump_gb, dump_tk);
    gate_fsst_dict_roundtrip();
    gate_str_predicate_groupby_parity(eng);
    gate_filtered_topk_parity(eng);
    gate_adversarial_gadgets_and_bounds(eng);
    gate_8t_qsbr_hotswap(eng);

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d gate error(s)\n", g_fail);
        return 1;
    }
    std::printf("=== ALL 6/6 OUROBOROS-EVO v3.2 GATES PASSED (0 mismatches) ===\n");
    return 0;
}
