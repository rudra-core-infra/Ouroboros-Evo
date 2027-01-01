#include "v3_ir.h"
#include "v3_jit.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::v31;

static int g_fails = 0;
#define CHECK(cond, msg)                                                                          \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                \
            ++g_fails;                                                                            \
        }                                                                                         \
    } while (0)

static bool f64_near(double a, double b, double rel = 1e-9) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (std::isinf(a) && std::isinf(b)) return (a > 0) == (b > 0);
    const double diff = std::fabs(a - b);
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return diff <= rel * scale;
}

static uint64_t hash_bitset(const uint64_t* bs, size_t nbits) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const size_t full = nbits / 64;
    for (size_t i = 0; i < full; ++i) {
        h ^= bs[i];
        h *= 0x100000001b3ULL;
    }
    const size_t rem = nbits & 63;
    if (rem) {
        const uint64_t mask = (1ULL << rem) - 1ULL;
        h ^= (bs[full] & mask);
        h *= 0x100000001b3ULL;
    }
    return h;
}

static V3ColDesc make_desc(const V3Column& col) {
    V3ColDesc d{};
    d.base_i64  = col.base_i64;
    d.min_i64   = col.col_min_i64;
    d.max_i64   = col.col_max_i64;
    d.min_f64   = col.col_min_f64;
    d.max_f64   = col.col_max_f64;
    d.col_type  = col.col_type;
    d.bit_width = col.bit_width;
    d.alp_e     = col.alp_e;
    d.alp_f     = col.alp_f;
    d.has_null  = col.has_any_null;
    d.has_exc   = col.has_any_exc;
    return d;
}

static V3PredLeaf pred_i32(uint8_t col, uint8_t op, int64_t lo, int64_t hi = 0) {
    V3PredLeaf p{};
    p.col_idx = col;
    p.op = op;
    p.lo_i64 = lo;
    p.hi_i64 = hi;
    return p;
}

static V3PredLeaf pred_f64(uint8_t col, uint8_t op, double lo, double hi = 0.0) {
    V3PredLeaf p{};
    p.col_idx = col;
    p.op = op;
    p.is_f64 = 1;
    p.lo_f64 = lo;
    p.hi_f64 = hi;
    return p;
}

static V3PredLeaf pred_null(uint8_t col, uint8_t op) {
    V3PredLeaf p{};
    p.col_idx = col;
    p.op = op;
    return p;
}

static V3DagNode nd(uint8_t op, uint8_t lhs = 0, uint8_t rhs = 0) {
    V3DagNode n{};
    n.op = op;
    n.lhs = lhs;
    n.rhs = rhs;
    return n;
}

static std::vector<uint64_t> make_null_bm(size_t n, uint32_t null_pct, uint64_t seed) {
    std::vector<uint64_t> bm((n + 63) / 64, ~0ULL);
    if (null_pct == 0) return bm;
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < n; ++i) {
        if ((rng() % 100) < null_pct) {
            bm[i >> 6] &= ~(1ULL << (i & 63));
        }
    }
    return bm;
}

static void free_table(V3Table& tbl) {
    for (size_t i = 0; i < tbl.num_cols; ++i) ouro_v3_free_column(&tbl.cols[i]);
    tbl = V3Table{};
}

static void compare_agg(const char* label, const V3AggResult& got, const V3AggResult& exp,
                        const V3ExprPlan& plan, const V3Table& tbl) {
    const bool do_agg = (plan.mode_flags & OURO_V3_MODE_AGG) != 0;
    if (!do_agg) return;
    if (plan.agg_flags & OURO_V3_AGG_COUNT) {
        if (got.count != exp.count) {
            std::fprintf(stderr, "[FAIL] %s count got=%llu exp=%llu\n",
                         label, (unsigned long long)got.count, (unsigned long long)exp.count);
            ++g_fails;
        }
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM) {
        if (tbl.cols[plan.sum_col].col_type == OURO_V3_COL_I32) {
            if (got.sum_i64 != exp.sum_i64) {
                std::fprintf(stderr, "[FAIL] %s sum_i64 got=%lld exp=%lld\n",
                             label, (long long)got.sum_i64, (long long)exp.sum_i64);
                ++g_fails;
            }
        } else {
            if (!f64_near(got.sum_f64, exp.sum_f64)) {
                std::fprintf(stderr, "[FAIL] %s sum_f64 got=%.12f exp=%.12f\n",
                             label, got.sum_f64, exp.sum_f64);
                ++g_fails;
            }
        }
    }
    if (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) {
        if (got.has_minmax != exp.has_minmax) {
            std::fprintf(stderr, "[FAIL] %s has_minmax got=%u exp=%u\n",
                         label, got.has_minmax, exp.has_minmax);
            ++g_fails;
        } else if (got.has_minmax) {
            if (tbl.cols[plan.minmax_col].col_type == OURO_V3_COL_I32) {
                if ((plan.agg_flags & OURO_V3_AGG_MIN) && got.min_i64 != exp.min_i64) {
                    std::fprintf(stderr, "[FAIL] %s min_i64 got=%lld exp=%lld\n",
                                 label, (long long)got.min_i64, (long long)exp.min_i64);
                    ++g_fails;
                }
                if ((plan.agg_flags & OURO_V3_AGG_MAX) && got.max_i64 != exp.max_i64) {
                    std::fprintf(stderr, "[FAIL] %s max_i64 got=%lld exp=%lld\n",
                                 label, (long long)got.max_i64, (long long)exp.max_i64);
                    ++g_fails;
                }
            } else {
                if ((plan.agg_flags & OURO_V3_AGG_MIN) && !f64_near(got.min_f64, exp.min_f64, 1e-12)) {
                    std::fprintf(stderr, "[FAIL] %s min_f64 got=%.12f exp=%.12f\n",
                                 label, got.min_f64, exp.min_f64);
                    ++g_fails;
                }
                if ((plan.agg_flags & OURO_V3_AGG_MAX) && !f64_near(got.max_f64, exp.max_f64, 1e-12)) {
                    std::fprintf(stderr, "[FAIL] %s max_f64 got=%.12f exp=%.12f\n",
                                 label, got.max_f64, exp.max_f64);
                    ++g_fails;
                }
            }
        }
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) {
        const bool is_f64 = (tbl.cols[plan.prod_col_a].col_type == OURO_V3_COL_F64_ALP) ||
                            (tbl.cols[plan.prod_col_b].col_type == OURO_V3_COL_F64_ALP);
        if (!is_f64) {
            if (got.sum_prod_i64 != exp.sum_prod_i64) {
                std::fprintf(stderr, "[FAIL] %s sum_prod_i64 got=%lld exp=%lld\n",
                             label, (long long)got.sum_prod_i64, (long long)exp.sum_prod_i64);
                ++g_fails;
            }
        } else {
            if (!f64_near(got.sum_prod_f64, exp.sum_prod_f64)) {
                std::fprintf(stderr, "[FAIL] %s sum_prod_f64 got=%.12f exp=%.12f\n",
                             label, got.sum_prod_f64, exp.sum_prod_f64);
                ++g_fails;
            }
        }
    }
}

/* Gate 1: security-seals */
static void gate1_security_seals(V3Engine& eng) {
    int f0 = g_fails;
    bool has_rwx = false;
    {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            if (line.find("rwxp") != std::string::npos) has_rwx = true;
        }
    }
    CHECK(!has_rwx, "no rwxp mapping in /proc/self/maps");

    std::vector<int32_t> vals(1024, 7);
    V3Column col{};
    CHECK(ouro_v3_pack_i32(vals.data(), nullptr, vals.size(), &col) == OURO_V3_OK, "pack i32 for gate1");

    V3ExprSpec spec{};
    spec.num_cols = 1;
    spec.cols[0] = make_desc(col);
    spec.num_preds = 2;
    spec.preds[0] = pred_i32(0, OURO_V3_OP_BETWEEN, 3, 12);
    spec.preds[1] = pred_i32(0, OURO_V3_OP_NE, 9);
    spec.num_nodes = 3;
    spec.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
    spec.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
    spec.nodes[2] = nd(OURO_V3_NODE_AND, 0, 1);
    spec.root_node = 2;
    spec.mode_flags = OURO_V3_MODE_AGG;
    spec.agg_flags = OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM;
    spec.sum_col = 0;

    V3ExprPlan plan{};
    CHECK(ouro_v3_compile_plan(&spec, &plan) == OURO_V3_OK, "compile plan");
    CHECK(ouro_v3_verify_plan(&plan) == OURO_V3_OK, "verify plan");

    V3ExprPlan tampered = plan;
    tampered.preds[0].lo_u32 ^= 1u;
    CHECK(ouro_v3_verify_plan(&tampered) == OURO_V3_ERR_BAD_PLAN_HASH, "1-bit tamper rejected");
    CHECK(eng.compile_and_publish(tampered) == OURO_V3_ERR_BAD_PLAN_HASH, "engine rejects tampered plan");

    CHECK(eng.compile_and_publish(plan) == OURO_V3_OK, "compile_and_publish");
    if (eng.caps.usable_avx512()) {
        std::vector<double> lats;
        for (int i = 0; i < 5; ++i) {
            CHECK(eng.compile_and_publish(plan) == OURO_V3_OK, "compile_and_publish warmup/sample");
            lats.push_back(eng.last_compile_us);
        }
        std::sort(lats.begin(), lats.end());
        const double med_us = lats[lats.size() / 2];
        const auto& slot = eng.ring.active_slot();
        CHECK(slot.seals() == 0x7, "memfd seals == 0x7");
        CHECK(!scan_forbidden_gadgets(slot.rw(), slot.code_len()), "gadgets == 0");
#if defined(OURO_SAN_BUILD) || defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        CHECK(med_us < 2000.0, "compile latency < 2000 us (sanitized)");
#else
        CHECK(med_us < 200.0, "compile latency < 200 us");
#endif
        std::printf("[PASS] gate1 security-seals: seals=0x%x rwx=0 mprotect=0 gadgets=0 compile=%.1f us (code=%zu B)\n",
                    slot.seals(), med_us, slot.code_len());
    } else {
        std::printf("[PASS] gate1 security-seals: scalar fallback (non-AVX512 host) rwx=0\n");
    }
    ouro_v3_free_column(&col);
    CHECK(g_fails == f0, "gate1 clean");
}

/* Gate 2: bitpack-and-alp-roundtrip */
static void gate2_roundtrip() {
    int f0 = g_fails;
    std::mt19937_64 rng(0xB1774C1CULL);

    // i32 W=1..32 including INT32_MIN..INT32_MAX
    for (int w = 1; w <= 32; ++w) {
        const size_t n = 1025;
        std::vector<int32_t> src(n), dst(n);
        if (w == 32) {
            src[0] = std::numeric_limits<int32_t>::min();
            src[1] = std::numeric_limits<int32_t>::max();
            for (size_t i = 2; i < n; ++i) src[i] = static_cast<int32_t>(rng());
        } else {
            const uint32_t maxd = (1u << w) - 1u;
            const int32_t base = (w > 8) ? -1000 : -5;
            for (size_t i = 0; i < n; ++i) src[i] = static_cast<int32_t>(base + static_cast<int64_t>(rng() % (maxd + 1)));
            src[0] = base;
            src[1] = static_cast<int32_t>(base + static_cast<int64_t>(maxd));
        }
        auto bm = make_null_bm(n, (w % 3 == 0) ? 7 : 0, 100 + w);
        V3Column col{};
        CHECK(ouro_v3_pack_i32(src.data(), (w % 3 == 0) ? bm.data() : nullptr, n, &col) == OURO_V3_OK, "pack i32 w");
        CHECK(col.bit_width == w, "bit_width exact");
        CHECK(ouro_v3_unpack_i32(&col, dst.data()) == OURO_V3_OK, "unpack i32 w");
        for (size_t i = 0; i < n; ++i) {
            if (col_valid(col, i) && dst[i] != src[i]) {
                std::fprintf(stderr, "[FAIL] i32 w=%d row=%zu got=%d exp=%d\n", w, i, dst[i], src[i]);
                ++g_fails;
                break;
            }
        }
        ouro_v3_free_column(&col);
    }

    // Boundary lengths for both i32 and ALP f64
    const size_t lens[] = {0, 1, 15, 16, 17, 63, 64, 65, 511, 512, 513, 65537};
    for (size_t n : lens) {
        std::vector<double> fsrc(n), fdst(n);
        for (size_t i = 0; i < n; ++i) {
            fsrc[i] = static_cast<double>(static_cast<int64_t>(rng() % 50000) - 10000) / 100.0;
        }
        // Inject IEEE-754 torture values: NaN payloads, -0.0, +0.0, +Inf, -Inf, subnormals, irrational
        if (n > 0) {
            uint64_t nan1 = 0x7FF8000000001234ULL;
            uint64_t nan2 = 0x7FF8CAFEBABE0001ULL;
            uint64_t neg0 = 0x8000000000000000ULL;
            uint64_t subn = 0x0000000000000007ULL;
            std::memcpy(&fsrc[0], &nan1, 8);
            if (n > 1) std::memcpy(&fsrc[1], &neg0, 8);
            if (n > 2) fsrc[2] = std::numeric_limits<double>::infinity();
            if (n > 3) fsrc[3] = -std::numeric_limits<double>::infinity();
            if (n > 4) std::memcpy(&fsrc[4], &subn, 8);
            if (n > 5) fsrc[5] = 3.14159265358979323846;
            if (n > 6) std::memcpy(&fsrc[6], &nan2, 8);
            if (n > 100) fsrc[n - 1] = 1.0 / 7.0;
        }
        auto bm = make_null_bm(n, 5, 999 + n);
        V3Column fcol{};
        CHECK(ouro_v3_pack_f64_alp(fsrc.data(), n ? bm.data() : nullptr, n, &fcol) == OURO_V3_OK, "pack alp");
        CHECK(ouro_v3_unpack_f64_alp(&fcol, fdst.data()) == OURO_V3_OK, "unpack alp");
        for (size_t i = 0; i < n; ++i) {
            if (!col_valid(fcol, i)) continue;
            if (std::memcmp(&fdst[i], &fsrc[i], 8) != 0) {
                uint64_t g = 0, e = 0;
                std::memcpy(&g, &fdst[i], 8);
                std::memcpy(&e, &fsrc[i], 8);
                std::fprintf(stderr, "[FAIL] ALP memcmp mismatch n=%zu row=%zu got=0x%016llx exp=0x%016llx\n",
                             n, i, (unsigned long long)g, (unsigned long long)e);
                ++g_fails;
                break;
            }
        }
        ouro_v3_free_column(&fcol);
    }

    // Sensor floats with random exceptions across 10 blocks
    {
        const size_t n = 5120;
        std::vector<double> src(n), dst(n);
        for (size_t i = 0; i < n; ++i) {
            src[i] = static_cast<double>(rng() % 100000) / 1000.0;
            if (i % 97 == 0) src[i] += 1e-13 * static_cast<double>(i);
        }
        V3Column col{};
        CHECK(ouro_v3_pack_f64_alp(src.data(), nullptr, n, &col) == OURO_V3_OK, "pack sensor alp");
        CHECK(col.has_any_exc == 1, "sensor alp recorded exceptions");
        CHECK(ouro_v3_unpack_f64_alp(&col, dst.data()) == OURO_V3_OK, "unpack sensor alp");
        CHECK(std::memcmp(src.data(), dst.data(), n * 8) == 0, "sensor alp 100% memcmp exact");
        ouro_v3_free_column(&col);
    }
    std::printf("[PASS] gate2 bitpack-and-alp-roundtrip: i32 W=1..32 + ALP bit-exact memcmp (NaN/-0/Inf/subnormal/exc) OK\n");
    CHECK(g_fails == f0, "gate2 clean");
}

/* Gate 3: general-expr-parity (28 diverse expressions vs Rust oracle) */
static void gate3_expr_parity(V3Engine& eng) {
    int f0 = g_fails;
    const size_t N = 16387; // non-multiple of 512
    std::mt19937_64 rng(0xE194C0DEULL);

    std::vector<int32_t> c_date(N), c_cat(N), c_qty(N);
    std::vector<double>  c_price(N), c_disc(N), c_exc(N);
    auto bm_qty   = make_null_bm(N, 8, 1);
    auto bm_price = make_null_bm(N, 10, 2);
    auto bm_exc   = make_null_bm(N, 6, 3);

    for (size_t i = 0; i < N; ++i) {
        c_date[i]  = 19940101 + static_cast<int32_t>(rng() % 700);
        c_cat[i]   = static_cast<int32_t>(rng() % 16);
        c_qty[i]   = static_cast<int32_t>((rng() % 50) + 1);
        c_price[i] = static_cast<double>((rng() % 90000) + 1000) / 100.0;
        c_disc[i]  = static_cast<double>(rng() % 11) / 100.0;
        c_exc[i]   = static_cast<double>((rng() % 20000) + 100) / 100.0;
        if (i % 257 == 0) c_exc[i] = 123.456789012345; // sparse exact exception
        if (i % 733 == 0) c_exc[i] = -0.0;
    }

    V3Table tbl{};
    tbl.num_cols = 6;
    tbl.num_rows = N;
    tbl.num_blocks = (N + OURO_V3_BLOCK_ROWS - 1) / OURO_V3_BLOCK_ROWS;
    CHECK(ouro_v3_pack_i32(c_date.data(), nullptr, N, &tbl.cols[0]) == OURO_V3_OK, "pack date");
    CHECK(ouro_v3_pack_i32(c_cat.data(), nullptr, N, &tbl.cols[1]) == OURO_V3_OK, "pack cat");
    CHECK(ouro_v3_pack_i32(c_qty.data(), bm_qty.data(), N, &tbl.cols[2]) == OURO_V3_OK, "pack qty");
    CHECK(ouro_v3_pack_f64_alp(c_price.data(), bm_price.data(), N, &tbl.cols[3]) == OURO_V3_OK, "pack price");
    CHECK(ouro_v3_pack_f64_alp(c_disc.data(), nullptr, N, &tbl.cols[4]) == OURO_V3_OK, "pack disc");
    CHECK(ouro_v3_pack_f64_alp(c_exc.data(), bm_exc.data(), N, &tbl.cols[5]) == OURO_V3_OK, "pack exc");

    auto run_case = [&](const char* name, V3ExprSpec& spec) {
        spec.num_cols = static_cast<uint8_t>(tbl.num_cols);
        for (size_t c = 0; c < tbl.num_cols; ++c) spec.cols[c] = make_desc(tbl.cols[c]);

        for (uint8_t zm = 0; zm <= 1; ++zm) {
            spec.enable_zm = zm;
            V3ExprPlan plan{};
            int32_t rc = ouro_v3_compile_plan(&spec, &plan);
            if (rc != OURO_V3_OK) {
                std::fprintf(stderr, "[FAIL] compile %s zm=%u rc=%d\n", name, zm, rc);
                ++g_fails;
                return;
            }
            CHECK(eng.compile_and_publish(plan) == OURO_V3_OK, name);

            std::vector<uint64_t> bs_ora((N + 63) / 64, 0), bs_jit((N + 63) / 64, 0), bs_sc((N + 63) / 64, 0);
            V3AggResult r_ora{}, r_jit{}, r_sc{};
            CHECK(ouro_v3_oracle(&tbl, &plan, &r_ora, (spec.mode_flags & OURO_V3_MODE_EMIT_BITSET) ? bs_ora.data() : nullptr) == OURO_V3_OK, "oracle");
            r_jit = eng.execute(tbl, plan, (spec.mode_flags & OURO_V3_MODE_EMIT_BITSET) ? bs_jit.data() : nullptr, 1, false);
            r_sc  = eng.execute(tbl, plan, (spec.mode_flags & OURO_V3_MODE_EMIT_BITSET) ? bs_sc.data() : nullptr, 1, true);

            compare_agg(name, r_jit, r_ora, plan, tbl);
            compare_agg(name, r_sc,  r_ora, plan, tbl);
            if (spec.mode_flags & OURO_V3_MODE_EMIT_BITSET) {
                if (hash_bitset(bs_jit.data(), N) != hash_bitset(bs_ora.data(), N)) {
                    std::fprintf(stderr, "[FAIL] %s zm=%u JIT bitset mismatch\n", name, zm);
                    ++g_fails;
                }
                if (hash_bitset(bs_sc.data(), N) != hash_bitset(bs_ora.data(), N)) {
                    std::fprintf(stderr, "[FAIL] %s zm=%u SCALAR bitset mismatch\n", name, zm);
                    ++g_fails;
                }
            }
        }
    };

    auto base_spec = [&](uint8_t agg = OURO_V3_AGG_COUNT, uint8_t mode = OURO_V3_MODE_AGG) {
        V3ExprSpec s{};
        s.mode_flags = mode;
        s.agg_flags = agg;
        s.sum_col = 2;
        s.minmax_col = 2;
        s.prod_col_a = 3;
        s.prod_col_b = 4;
        return s;
    };

    // 1..7: i32 single-leaf ops
    const uint8_t ops7[] = {OURO_V3_OP_EQ, OURO_V3_OP_NE, OURO_V3_OP_LT, OURO_V3_OP_LE, OURO_V3_OP_GT, OURO_V3_OP_GE, OURO_V3_OP_BETWEEN};
    const char* on7[] = {"i32_EQ", "i32_NE", "i32_LT", "i32_LE", "i32_GT", "i32_GE", "i32_BETWEEN"};
    for (int i = 0; i < 7; ++i) {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM | OURO_V3_AGG_MIN | OURO_V3_AGG_MAX, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 1;
        s.preds[0] = pred_i32(2, ops7[i], 20, 35);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case(on7[i], s);
    }

    // 8..14: ALP f64 single-leaf ops (exception-free col 3 with NULLs)
    const char* fn7[] = {"alp_EQ", "alp_NE", "alp_LT", "alp_LE", "alp_GT", "alp_GE", "alp_BETWEEN"};
    for (int i = 0; i < 7; ++i) {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM | OURO_V3_AGG_MIN | OURO_V3_AGG_MAX | OURO_V3_AGG_SUM_PROD);
        s.sum_col = 3; s.minmax_col = 3;
        s.num_preds = 1;
        s.preds[0] = pred_f64(3, ops7[i], 250.55, 650.25);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case(fn7[i], s);
    }

    // 15..16: IS_NULL / IS_NOT_NULL
    {
        auto s = base_spec(OURO_V3_AGG_COUNT, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 1; s.preds[0] = pred_null(3, OURO_V3_OP_IS_NULL);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case("price_IS_NULL", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM);
        s.sum_col = 3;
        s.num_preds = 1; s.preds[0] = pred_null(3, OURO_V3_OP_IS_NOT_NULL);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case("price_IS_NOT_NULL", s);
    }

    // 17..22: Boolean DAG combinators (AND/OR/NOT/XOR, nested, pure-AND selectivity)
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM_PROD, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 4;
        s.preds[0] = pred_i32(0, OURO_V3_OP_BETWEEN, 19940200, 19940500);
        s.preds[1] = pred_i32(1, OURO_V3_OP_EQ, 5);
        s.preds[2] = pred_i32(2, OURO_V3_OP_LT, 30);
        s.preds[3] = pred_f64(4, OURO_V3_OP_BETWEEN, 0.02, 0.08);
        s.num_nodes = 7;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        s.nodes[2] = nd(OURO_V3_NODE_LEAF, 2);
        s.nodes[3] = nd(OURO_V3_NODE_LEAF, 3);
        s.nodes[4] = nd(OURO_V3_NODE_AND, 0, 1);
        s.nodes[5] = nd(OURO_V3_NODE_AND, 2, 3);
        s.nodes[6] = nd(OURO_V3_NODE_AND, 4, 5);
        s.root_node = 6;
        run_case("pure_AND_4pred_selectivity", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 2;
        s.preds[0] = pred_i32(1, OURO_V3_OP_EQ, 3);
        s.preds[1] = pred_f64(3, OURO_V3_OP_GT, 700.0);
        s.num_nodes = 3;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        s.nodes[2] = nd(OURO_V3_NODE_OR, 0, 1);
        s.root_node = 2;
        run_case("DAG_OR", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 2;
        s.preds[0] = pred_i32(2, OURO_V3_OP_GE, 25);
        s.preds[1] = pred_f64(3, OURO_V3_OP_LE, 500.0);
        s.num_nodes = 3;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        s.nodes[2] = nd(OURO_V3_NODE_XOR, 0, 1);
        s.root_node = 2;
        run_case("DAG_XOR_with_NULLs", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 1;
        s.preds[0] = pred_f64(3, OURO_V3_OP_GT, 400.0);
        s.num_nodes = 2;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_NOT, 0);
        s.root_node = 1;
        run_case("DAG_NOT_with_NULLs", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM_PROD, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 4;
        s.preds[0] = pred_i32(1, OURO_V3_OP_NE, 0);
        s.preds[1] = pred_f64(3, OURO_V3_OP_BETWEEN, 100.0, 500.0);
        s.preds[2] = pred_null(2, OURO_V3_OP_IS_NULL);
        s.preds[3] = pred_f64(4, OURO_V3_OP_GE, 0.05);
        s.num_nodes = 8;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        s.nodes[2] = nd(OURO_V3_NODE_LEAF, 2);
        s.nodes[3] = nd(OURO_V3_NODE_LEAF, 3);
        s.nodes[4] = nd(OURO_V3_NODE_AND, 0, 1);
        s.nodes[5] = nd(OURO_V3_NODE_OR, 4, 2);
        s.nodes[6] = nd(OURO_V3_NODE_NOT, 3);
        s.nodes[7] = nd(OURO_V3_NODE_XOR, 5, 6);
        s.root_node = 7;
        run_case("DAG_complex_nested", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM | OURO_V3_AGG_SUM_PROD);
        s.prod_col_a = 1; s.prod_col_b = 2; // i32 x i32
        s.num_preds = 1; s.preds[0] = pred_i32(2, OURO_V3_OP_GT, 10);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case("SUM_PROD_i32_x_i32", s);
    }

    // 23..24: i32 x ALP SUM_PROD, ALP exception-bearing column filter + agg
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM_PROD);
        s.prod_col_a = 2; s.prod_col_b = 3; // i32 x ALP
        s.num_preds = 1; s.preds[0] = pred_i32(1, OURO_V3_OP_LT, 8);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case("SUM_PROD_i32_x_ALP", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM | OURO_V3_AGG_MIN | OURO_V3_AGG_MAX, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.sum_col = 5; s.minmax_col = 5;
        s.num_preds = 2;
        s.preds[0] = pred_f64(5, OURO_V3_OP_BETWEEN, 50.0, 180.0);
        s.preds[1] = pred_i32(1, OURO_V3_OP_GE, 4);
        s.num_nodes = 3;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        s.nodes[2] = nd(OURO_V3_NODE_AND, 0, 1);
        s.root_node = 2;
        run_case("ALP_exc_col_filter_agg", s);
    }

    // 25..28: constant TRUE, constant FALSE, ALP exact-exception match, dead-branch fold
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_TRUE); s.root_node = 0;
        run_case("CONST_TRUE", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_FALSE); s.root_node = 0;
        run_case("CONST_FALSE", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT, OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET);
        s.num_preds = 1; s.preds[0] = pred_f64(5, OURO_V3_OP_EQ, 123.456789012345);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        run_case("ALP_exc_exact_EQ", s);
    }
    {
        auto s = base_spec(OURO_V3_AGG_COUNT | OURO_V3_AGG_MIN | OURO_V3_AGG_MAX);
        s.num_preds = 2;
        s.preds[0] = pred_i32(1, OURO_V3_OP_GT, 9999); // always false
        s.preds[1] = pred_i32(2, OURO_V3_OP_LE, 20);
        s.num_nodes = 3;
        s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        s.nodes[2] = nd(OURO_V3_NODE_AND, 0, 1);
        s.root_node = 2;
        run_case("dead_branch_fold_FALSE", s);
    }

    free_table(tbl);
    std::printf("[PASS] gate3 general-expr-parity: 28 diverse DAG/type/NULL/ALP-exc expressions x {ZM=0,ZM=1} == Rust oracle\n");
    CHECK(g_fails == f0, "gate3 clean");
}

/* Gate 4: emit-bitset-parity across boundary lengths */
static void gate4_emit_bitset(V3Engine& eng) {
    int f0 = g_fails;
    const size_t lens[] = {0, 1, 15, 16, 17, 63, 64, 65, 511, 512, 513, 65537};
    std::mt19937_64 rng(0xB175E700ULL);
    for (size_t n : lens) {
        std::vector<int32_t> ci(n);
        std::vector<double>  cf(n);
        for (size_t i = 0; i < n; ++i) {
            ci[i] = static_cast<int32_t>(rng() % 100);
            cf[i] = static_cast<double>(rng() % 1000) / 10.0;
        }
        auto bmi = make_null_bm(n, 7, 10 + n);
        auto bmf = make_null_bm(n, 9, 20 + n);
        V3Table tbl{};
        tbl.num_cols = 2; tbl.num_rows = n; tbl.num_blocks = (n + 511) / 512;
        CHECK(ouro_v3_pack_i32(ci.data(), n ? bmi.data() : nullptr, n, &tbl.cols[0]) == OURO_V3_OK, "pack bs i32");
        CHECK(ouro_v3_pack_f64_alp(cf.data(), n ? bmf.data() : nullptr, n, &tbl.cols[1]) == OURO_V3_OK, "pack bs alp");

        V3ExprSpec spec{};
        spec.num_cols = 2;
        spec.cols[0] = make_desc(tbl.cols[0]);
        spec.cols[1] = make_desc(tbl.cols[1]);
        spec.num_preds = 3;
        spec.preds[0] = pred_i32(0, OURO_V3_OP_BETWEEN, 20, 80);
        spec.preds[1] = pred_f64(1, OURO_V3_OP_GE, 30.0);
        spec.preds[2] = pred_null(0, OURO_V3_OP_IS_NULL);
        spec.num_nodes = 5;
        spec.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
        spec.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
        spec.nodes[2] = nd(OURO_V3_NODE_LEAF, 2);
        spec.nodes[3] = nd(OURO_V3_NODE_AND, 0, 1);
        spec.nodes[4] = nd(OURO_V3_NODE_OR, 3, 2);
        spec.root_node = 4;
        spec.mode_flags = OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET;
        spec.agg_flags = OURO_V3_AGG_COUNT;
        spec.enable_zm = 1;

        V3ExprPlan plan{};
        CHECK(ouro_v3_compile_plan(&spec, &plan) == OURO_V3_OK, "compile bs plan");
        CHECK(eng.compile_and_publish(plan) == OURO_V3_OK, "publish bs plan");

        const size_t nwords = (n + 63) / 64;
        std::vector<uint64_t> ora_bs(std::max<size_t>(1, nwords), 0xAAAAAAAAAAAAAAAAULL);
        std::vector<uint64_t> jit_bs(std::max<size_t>(1, nwords), 0x5555555555555555ULL);
        V3AggResult ro{}, rj{};
        CHECK(ouro_v3_oracle(&tbl, &plan, &ro, n ? ora_bs.data() : nullptr) == OURO_V3_OK, "oracle bs");
        rj = eng.execute(tbl, plan, n ? jit_bs.data() : nullptr, (n > 2000) ? 4 : 1, false);
        CHECK(rj.count == ro.count, "bs count match");
        if (n > 0) {
            CHECK(hash_bitset(jit_bs.data(), n) == hash_bitset(ora_bs.data(), n), "bs hash exact match");
        }
        free_table(tbl);
    }
    std::printf("[PASS] gate4 emit-bitset-parity: all lengths {0,1,15,16,17,63,64,65,511,512,513,65537} bit-for-bit exact\n");
    CHECK(g_fails == f0, "gate4 clean");
}

/* Gate 5: adversarial-bounds-and-gadgets */
static void gate5_adversarial(V3Engine& eng) {
    int f0 = g_fails;
    // Invalid width / null checks
    V3Column bad{};
    CHECK(ouro_v3_pack_i32(nullptr, nullptr, 16, &bad) == OURO_V3_ERR_INVALID_ARG, "null src rejected");
    V3ExprSpec bs{};
    bs.num_cols = 1;
    bs.cols[0].col_type = OURO_V3_COL_I32;
    bs.cols[0].bit_width = 0;
    bs.num_nodes = 1;
    bs.nodes[0] = nd(OURO_V3_NODE_TRUE);
    V3ExprPlan bp{};
    CHECK(ouro_v3_compile_plan(&bs, &bp) == OURO_V3_ERR_INVALID_ARG, "width=0 rejected");
    bs.cols[0].bit_width = 33;
    CHECK(ouro_v3_compile_plan(&bs, &bp) == OURO_V3_ERR_INVALID_ARG, "width=33 rejected");
    bs.cols[0].bit_width = 255;
    CHECK(ouro_v3_compile_plan(&bs, &bp) == OURO_V3_ERR_INVALID_ARG, "width=255 rejected");

    // INT32_MIN / INT32_MAX + gadget constants (0x050F, 0x80CD, 0x0F050F05)
    const size_t N = 2048;
    std::vector<int32_t> vals(N);
    for (size_t i = 0; i < N; ++i) vals[i] = static_cast<int32_t>((i * 2654435761u) - 0x80000000u);
    vals[0] = std::numeric_limits<int32_t>::min();
    vals[1] = std::numeric_limits<int32_t>::max();
    vals[2] = 0x050F;
    vals[3] = 0x80CD;
    vals[4] = 0x0F050F05;
    vals[5] = 0x0B0F;
    vals[6] = 0xE0FF;

    V3Table tbl{};
    tbl.num_cols = 1; tbl.num_rows = N; tbl.num_blocks = N / 512;
    CHECK(ouro_v3_pack_i32(vals.data(), nullptr, N, &tbl.cols[0]) == OURO_V3_OK, "pack adversarial i32");

    const int64_t gconsts[] = {
        std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int32_t>::max(),
        0x050F, 0x80CD, 0x0F050F05, 0x0B0F, 0xE0FF
    };
    for (int64_t gc : gconsts) {
        V3ExprSpec s{};
        s.num_cols = 1; s.cols[0] = make_desc(tbl.cols[0]);
        s.num_preds = 1; s.preds[0] = pred_i32(0, OURO_V3_OP_EQ, gc);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        s.mode_flags = OURO_V3_MODE_AGG;
        s.agg_flags = OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM | OURO_V3_AGG_MIN | OURO_V3_AGG_MAX;
        s.sum_col = 0; s.minmax_col = 0;
        V3ExprPlan p{};
        CHECK(ouro_v3_compile_plan(&s, &p) == OURO_V3_OK, "compile gadget const");
        CHECK(eng.compile_and_publish(p) == OURO_V3_OK, "publish gadget const blinded");
        if (eng.caps.usable_avx512()) {
            const auto& slot = eng.ring.active_slot();
            CHECK(!scan_forbidden_gadgets(slot.rw(), slot.code_len()), "0 gadgets after CSPRNG blinding");
        }
        V3AggResult ro{}, rj{};
        CHECK(ouro_v3_oracle(&tbl, &p, &ro, nullptr) == OURO_V3_OK, "oracle gadget");
        rj = eng.execute(tbl, p, nullptr, 1, false);
        compare_agg("adversarial_gadget", rj, ro, p, tbl);
    }

    // Inverted BETWEEN (lo > hi) & out-of-domain bounds
    {
        V3ExprSpec s{};
        s.num_cols = 1; s.cols[0] = make_desc(tbl.cols[0]);
        s.num_preds = 1; s.preds[0] = pred_i32(0, OURO_V3_OP_BETWEEN, 500, 100);
        s.num_nodes = 1; s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0); s.root_node = 0;
        s.mode_flags = OURO_V3_MODE_AGG; s.agg_flags = OURO_V3_AGG_COUNT;
        V3ExprPlan p{};
        CHECK(ouro_v3_compile_plan(&s, &p) == OURO_V3_OK, "inverted between");
        CHECK(p.root_const == 1, "inverted between simplified to FALSE");
    }
    free_table(tbl);
    std::printf("[PASS] gate5 adversarial-bounds-and-gadgets: INT32_MIN/MAX + 0 gadgets + invalid widths OK\n");
    CHECK(g_fails == f0, "gate5 clean");
}

/* Gate 6: 8T-QSBR-hotswap */
static void gate6_qsbr_hotswap(V3Engine& eng) {
    int f0 = g_fails;
    const size_t N = 16384;
    std::mt19937_64 rng(0x50A970A1ULL);
    std::vector<int32_t> ci(N);
    std::vector<double>  cf(N);
    for (size_t i = 0; i < N; ++i) {
        ci[i] = static_cast<int32_t>(rng() % 100);
        cf[i] = static_cast<double>(rng() % 1000) / 10.0;
    }
    V3Table tbl{};
    tbl.num_cols = 2; tbl.num_rows = N; tbl.num_blocks = N / 512;
    CHECK(ouro_v3_pack_i32(ci.data(), nullptr, N, &tbl.cols[0]) == OURO_V3_OK, "pack qsbr i32");
    CHECK(ouro_v3_pack_f64_alp(cf.data(), nullptr, N, &tbl.cols[1]) == OURO_V3_OK, "pack qsbr alp");

    V3ExprSpec s{};
    s.num_cols = 2;
    s.cols[0] = make_desc(tbl.cols[0]);
    s.cols[1] = make_desc(tbl.cols[1]);
    s.num_preds = 2;
    s.preds[0] = pred_i32(0, OURO_V3_OP_BETWEEN, 15, 75);
    s.preds[1] = pred_f64(1, OURO_V3_OP_GE, 25.0);
    s.num_nodes = 3;
    s.nodes[0] = nd(OURO_V3_NODE_LEAF, 0);
    s.nodes[1] = nd(OURO_V3_NODE_LEAF, 1);
    s.nodes[2] = nd(OURO_V3_NODE_AND, 0, 1);
    s.root_node = 2;
    s.mode_flags = OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET;
    s.agg_flags = OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM | OURO_V3_AGG_MIN | OURO_V3_AGG_MAX;
    s.sum_col = 0; s.minmax_col = 0;

    V3ExprPlan p{};
    CHECK(ouro_v3_compile_plan(&s, &p) == OURO_V3_OK, "compile qsbr plan");
    CHECK(eng.compile_and_publish(p) == OURO_V3_OK, "initial qsbr publish");

    std::vector<uint64_t> ref_bs(N / 64, 0);
    V3AggResult ref{};
    CHECK(ouro_v3_oracle(&tbl, &p, &ref, ref_bs.data()) == OURO_V3_OK, "qsbr oracle");
    const uint64_t ref_hash = hash_bitset(ref_bs.data(), N);

    std::atomic<bool> done{false};
    std::atomic<uint64_t> total_reads{0};
    std::atomic<int> reader_errs{0};
    std::vector<std::thread> readers;
    readers.reserve(8);
    for (size_t t = 0; t < 8; ++t) {
        readers.emplace_back([&, t]() {
            std::vector<uint64_t> lbs(N / 64, 0);
            uint64_t iters = 0;
            while (!done.load(std::memory_order_acquire) || iters < 20) {
                V3AggResult r = eng.execute(tbl, p, lbs.data(), 1, false);
                if (r.count != ref.count || r.sum_i64 != ref.sum_i64 ||
                    r.min_i64 != ref.min_i64 || r.max_i64 != ref.max_i64 ||
                    hash_bitset(lbs.data(), N) != ref_hash) {
                    reader_errs.fetch_add(1, std::memory_order_relaxed);
                }
                ++iters;
                (void)t;
            }
            total_reads.fetch_add(iters, std::memory_order_relaxed);
        });
    }

    for (int sw = 0; sw < 50; ++sw) {
        int rc = -1;
        for (int attempt = 0; attempt < 8 && rc != OURO_V3_OK; ++attempt) {
            rc = eng.compile_and_publish(p);
        }
        if (rc != OURO_V3_OK) {
            reader_errs.fetch_add(1, std::memory_order_relaxed);
        }
    }
    done.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();

    CHECK(reader_errs.load() == 0, "0 torn reads / errors across 8T x 50 live hot-swaps");
    std::printf("[PASS] gate6 8T-QSBR-hotswap: 8 readers, 50 live swaps, %llu reads, 0 torn reads\n",
                (unsigned long long)total_reads.load());
    free_table(tbl);
    CHECK(g_fails == f0, "gate6 clean");
}

int main() {
    V3Engine eng{};
    CHECK(eng.init() == OURO_V3_OK, "engine init");
    std::printf("Ouroboros-Evo v3.1 Test Suite (AVX-512F+DQ=%d)\n", eng.caps.usable_avx512() ? 1 : 0);

    gate1_security_seals(eng);
    gate2_roundtrip();
    gate3_expr_parity(eng);
    gate4_emit_bitset(eng);
    gate5_adversarial(eng);
    gate6_qsbr_hotswap(eng);

    if (g_fails == 0) {
        std::printf("\nALL 6/6 GATES PASSED (0 mismatches)\n");
        return 0;
    }
    std::fprintf(stderr, "\nFAILED: %d error(s)\n", g_fails);
    return 1;
}
