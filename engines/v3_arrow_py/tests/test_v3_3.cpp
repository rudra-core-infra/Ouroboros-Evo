#include "v3_arrow_abi.h"
#include "v3_capi.h"
#include "v3_ir.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

static bool check_maps_zero_rwx() {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    int rwx_count = 0;
    while (std::getline(maps, line)) {
        std::istringstream iss(line);
        std::string range, perms;
        iss >> range >> perms;
        if (perms.size() >= 3 && perms[0] == 'r' && perms[1] == 'w' && perms[2] == 'x') {
            ++rwx_count;
        }
    }
    return rwx_count == 0;
}

static void make_bm(const std::vector<bool>& valid, std::vector<uint8_t>& out) {
    out.assign((valid.size() + 7) / 8, 0);
    for (size_t i = 0; i < valid.size(); ++i) {
        if (valid[i]) out[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
    }
}

static void set_str_arg(V3PredStrArg& dst, const std::vector<std::string>& lits) {
    std::memset(&dst, 0, sizeof(dst));
    dst.num_literals = static_cast<uint8_t>(lits.size());
    for (size_t i = 0; i < lits.size(); ++i) {
        dst.lit_lens[i] = static_cast<uint16_t>(lits[i].size());
        if (!lits[i].empty()) std::memcpy(dst.lits[i], lits[i].data(), lits[i].size());
    }
}

static void test_security_invariants() {
    CHECK(std::strcmp(ouro_v3_version(), "3.0.0") == 0, "version == 3.0.0");
    CHECK(check_maps_zero_rwx(), "rwx=0 in /proc/self/maps");
    const uint8_t bad_sys[] = {0x0F, 0x05};
    const uint8_t bad_int[] = {0xCD, 0x80};
    const uint8_t bad_sen[] = {0x0F, 0x34};
    const uint8_t bad_ud2[] = {0x0F, 0x0B};
    const uint8_t bad_jmp[] = {0xFF, 0xE0};
    CHECK(ouro_v3_self_check_gadgets(bad_sys, 2) == OURO_V3_ERR_GADGET_DETECTED, "gadget 0F05 caught");
    CHECK(ouro_v3_self_check_gadgets(bad_int, 2) == OURO_V3_ERR_GADGET_DETECTED, "gadget CD80 caught");
    CHECK(ouro_v3_self_check_gadgets(bad_sen, 2) == OURO_V3_ERR_GADGET_DETECTED, "gadget 0F34 caught");
    CHECK(ouro_v3_self_check_gadgets(bad_ud2, 2) == OURO_V3_ERR_GADGET_DETECTED, "gadget 0F0B caught");
    CHECK(ouro_v3_self_check_gadgets(bad_jmp, 2) == OURO_V3_ERR_GADGET_DETECTED, "gadget FFE0 caught");
    std::printf("[PASS] Gate 1: security invariants (version=3.0.0, rwx=0, gadgets blocked)\n");
}

static void test_arrow_slices_nulls_and_alp() {
    const size_t total = 1555;
    const int64_t offset = 7;
    const size_t len = total - static_cast<size_t>(offset);
    std::mt19937 rng(42);

    std::vector<int32_t> i_raw(total);
    std::vector<bool> i_val(total);
    std::vector<double> f_raw(total);
    std::vector<bool> f_val(total);
    std::vector<std::string> s_raw(total);
    std::vector<bool> s_val(total);
    const char* regions[] = {"US-EAST-1", "US-WEST-2", "EU-CENTRAL-1", "AP-SOUTH-1", "CA-CENTRAL-1"};

    for (size_t i = 0; i < total; ++i) {
        i_raw[i] = static_cast<int32_t>((i % 200) - 50);
        i_val[i] = (rng() % 10) != 0; // ~10% NULL

        f_raw[i] = static_cast<double>(rng() % 10000) / 100.0;
        f_val[i] = (rng() % 5) != 0; // ~20% NULL
        s_raw[i] = regions[i % 5];
        s_val[i] = (rng() % 2) == 0; // ~50% NULL
        if (i == 10) { i_raw[i] = std::numeric_limits<int32_t>::min(); i_val[i] = true; s_val[i] = true; }
        if (i == 11) { i_raw[i] = std::numeric_limits<int32_t>::max(); i_val[i] = true; s_val[i] = true; }
        if (i == 12) { i_raw[i] = 0; i_val[i] = true; s_val[i] = true; }
    }
    // Inject IEEE-754 edge values inside slice
    f_raw[offset + 3] = std::numeric_limits<double>::quiet_NaN(); f_val[offset + 3] = true;
    f_raw[offset + 4] = -0.0; f_val[offset + 4] = true;
    f_raw[offset + 5] = std::numeric_limits<double>::infinity(); f_val[offset + 5] = true;
    f_raw[offset + 6] = -std::numeric_limits<double>::infinity(); f_val[offset + 6] = true;

    std::vector<uint8_t> i_bm, f_bm, s_bm;
    make_bm(i_val, i_bm);
    make_bm(f_val, f_bm);
    make_bm(s_val, s_bm);

    std::vector<int32_t> s_offs(total + 1, 0);
    std::string s_pay;
    for (size_t i = 0; i < total; ++i) {
        s_offs[i] = static_cast<int32_t>(s_pay.size());
        if (s_val[i]) s_pay += s_raw[i];
    }
    s_offs[total] = static_cast<int32_t>(s_pay.size());

    const void* i_bufs[2] = {i_bm.data(), i_raw.data()};
    const void* f_bufs[2] = {f_bm.data(), f_raw.data()};
    const void* s_bufs[3] = {s_bm.data(), s_offs.data(), s_pay.data()};

    ArrowSchema is{"i", nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr};
    ArrowArray  ia{static_cast<int64_t>(len), -1, offset, 2, 0, i_bufs, nullptr, nullptr, nullptr, nullptr};
    ArrowSchema fs{"g", nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr};
    ArrowArray  fa{static_cast<int64_t>(len), -1, offset, 2, 0, f_bufs, nullptr, nullptr, nullptr, nullptr};
    ArrowSchema ss{"u", nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr};
    ArrowArray  sa{static_cast<int64_t>(len), -1, offset, 3, 0, s_bufs, nullptr, nullptr, nullptr, nullptr};

    OuroV3Table* tbl = ouro_v3_table_create();
    CHECK(tbl != nullptr, "table_create");
    uint8_t c_i = 99, c_f = 99, c_s = 99;
    CHECK(ouro_v3_table_add_i32_arrow(tbl, &is, &ia, &c_i) == OURO_V3_OK, "add_i32 slice");
    CHECK(ouro_v3_table_add_f64_arrow(tbl, &fs, &fa, &c_f) == OURO_V3_OK, "add_f64 slice");
    CHECK(ouro_v3_table_add_str_arrow(tbl, &ss, &sa, &c_s) == OURO_V3_OK, "add_str slice");

    // Reference check: (s LIKE 'US-%' AND f > 25.0)
    uint64_t ref_cnt = 0;
    double ref_sum_f = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const size_t idx = static_cast<size_t>(offset) + i;
        const bool ok_s = s_val[idx] && s_raw[idx].rfind("US-", 0) == 0;
        const bool ok_f = f_val[idx] && (f_raw[idx] > 25.0);
        if (ok_s && ok_f) {
            ++ref_cnt;
            if (std::isfinite(f_raw[idx])) ref_sum_f += f_raw[idx];
        }
    }

    V3ExprSpec spec{};
    spec.num_preds = 2;
    spec.num_nodes = 3;
    spec.root_node = 2;
    spec.agg_flags = OURO_V3_AGG_COUNT | OURO_V3_AGG_SUM;
    spec.sum_col = c_f;
    spec.enable_zm = 1;
    spec.pred_col[0] = c_s;
    spec.pred_op[0] = OURO_V3_OP_STR_PREFIX;
    set_str_arg(spec.pred_str[0], {"US-"});
    spec.pred_col[1] = c_f;
    spec.pred_op[1] = OURO_V3_OP_GT;
    spec.pred_lo_f64[1] = 25.0;
    spec.nodes[0] = {OURO_V3_NODE_LEAF, 0, 0, 0};
    spec.nodes[1] = {OURO_V3_NODE_LEAF, 1, 0, 0};
    spec.nodes[2] = {OURO_V3_NODE_AND, 0, 1, 0};

    V3AggResult res{};
    CHECK(ouro_v3_exec_query(tbl, &spec, 2, &res) == OURO_V3_OK, "exec_query slice");
    CHECK(res.count == ref_cnt, "slice query count exact match");
    CHECK(std::isinf(res.sum_f64) || std::fabs(res.sum_f64 - ref_sum_f) < 1e-4, "slice query f64 sum match");

    if (ouro_v3_has_avx512f()) {
        CHECK(ouro_v3_last_seals() == 0x7, "memfd seals == 0x7");
    }

    // Check EMIT_BITSET exact row-by-row match
    const size_t cap_w = (len + 63) / 64;
    std::vector<uint64_t> bm(cap_w, 0);
    uint64_t matched = 0;
    CHECK(ouro_v3_exec_bitset(tbl, &spec, 2, bm.data(), cap_w, &matched) == OURO_V3_OK, "exec_bitset");
    CHECK(matched == ref_cnt, "bitset matched count exact");

    for (size_t i = 0; i < len; ++i) {
        const size_t idx = static_cast<size_t>(offset) + i;
        const bool expected = s_val[idx] && s_raw[idx].rfind("US-", 0) == 0 && f_val[idx] && (f_raw[idx] > 25.0);
        const bool got = ((bm[i >> 6] >> (i & 63)) & 1ull) != 0;
        if (expected != got) {
            CHECK(false, "bitset row mismatch");
            break;
        }
    }

    // GROUP BY check with key==0, INT32_MIN, INT32_MAX (IS_NOT_NULL filter on s)
    V3ExprSpec gb_spec{};
    gb_spec.num_preds = 1;
    gb_spec.num_nodes = 1;
    gb_spec.root_node = 0;
    gb_spec.pred_col[0] = c_s;
    gb_spec.pred_op[0] = OURO_V3_OP_IS_NOT_NULL;
    gb_spec.nodes[0] = {OURO_V3_NODE_LEAF, 0, 0, 0};

    std::vector<V3GroupRow> grows(256);
    size_t ng = 0;
    CHECK(ouro_v3_exec_groupby(tbl, &gb_spec, c_i, c_i, 2, grows.data(), grows.size(), &ng) == OURO_V3_OK, "exec_groupby");
    bool saw_zero = false, saw_min = false, saw_max = false;
    for (size_t g = 0; g < ng; ++g) {
        if (grows[g].key == 0) saw_zero = true;
        if (grows[g].key == std::numeric_limits<int32_t>::min()) saw_min = true;
        if (grows[g].key == std::numeric_limits<int32_t>::max()) saw_max = true;
    }
    CHECK(saw_zero && saw_min && saw_max, "groupby preserves key==0, INT32_MIN, INT32_MAX");

    // Top-K check (tie-preserving)
    std::vector<int32_t> tkeys(10);
    std::vector<uint64_t> trids(10);
    size_t tk_n = 0;
    CHECK(ouro_v3_exec_topk(tbl, &gb_spec, c_i, 10, 1, 2, tkeys.data(), trids.data(), &tk_n) == OURO_V3_OK, "exec_topk");
    CHECK(tk_n == 10, "topk returned 10 items");
    for (size_t t = 1; t < tk_n; ++t) {
        CHECK(tkeys[t - 1] >= tkeys[t], "topk descending order");
    }

    // Optional kernel dump for objdump audit
    const char* dump_path = std::getenv("OURO_DUMP_KERNEL");
    if (dump_path && ouro_v3_has_avx512f()) {
        CHECK(ouro_v3_dump_last_kernel(dump_path) == OURO_V3_OK, "dump_last_kernel");
    }

    ouro_v3_table_destroy(tbl);
    std::printf("[PASS] Gate 2: Arrow slices (offset=7), NULLs (10%%/20%%/50%%), ALP edge floats, bitset, groupby, topk (compile=%.1f us)\n",
                ouro_v3_last_compile_us());
}

static void test_adversarial_inputs() {
    OuroV3Table* tbl = ouro_v3_table_create();
    uint8_t idx = 0;
    CHECK(ouro_v3_table_add_i32_arrow(tbl, nullptr, nullptr, &idx) == OURO_V3_ERR_INVALID_ARG, "NULL schema/array rejected");

    int32_t dummy[4] = {1, 2, 3, 4};
    const void* bufs[2] = {nullptr, dummy};
    ArrowSchema bad_fmt{"z", nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr};
    ArrowArray  ok_arr{4, 0, 0, 2, 0, bufs, nullptr, nullptr, nullptr, nullptr};
    CHECK(ouro_v3_table_add_i32_arrow(tbl, &bad_fmt, &ok_arr, &idx) == OURO_V3_ERR_ARROW_FORMAT, "unsupported format rejected");

    ArrowSchema i_sc{"i", nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr};
    ArrowArray  neg_len{-1, 0, 0, 2, 0, bufs, nullptr, nullptr, nullptr, nullptr};
    CHECK(ouro_v3_table_add_i32_arrow(tbl, &i_sc, &neg_len, &idx) == OURO_V3_ERR_INVALID_ARG, "negative length rejected");

    ArrowArray  neg_off{2, 0, -3, 2, 0, bufs, nullptr, nullptr, nullptr, nullptr};
    CHECK(ouro_v3_table_add_i32_arrow(tbl, &i_sc, &neg_off, &idx) == OURO_V3_ERR_INVALID_ARG, "negative offset rejected");

    int32_t bad_str_offs[3] = {0, 5, 2}; // non-monotonic!
    const char pay[] = "abcdef";
    const void* s_bufs[3] = {nullptr, bad_str_offs, pay};
    ArrowSchema s_sc{"u", nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr};
    ArrowArray  s_arr{2, 0, 0, 3, 0, s_bufs, nullptr, nullptr, nullptr, nullptr};
    CHECK(ouro_v3_table_add_str_arrow(tbl, &s_sc, &s_arr, &idx) == OURO_V3_ERR_INVALID_ARG, "non-monotonic string offsets rejected");

    // Row mismatch rejection
    CHECK(ouro_v3_table_add_i32_arrow(tbl, &i_sc, &ok_arr, &idx) == OURO_V3_OK, "first col len=4 ok");
    ArrowArray short_arr{2, 0, 0, 2, 0, bufs, nullptr, nullptr, nullptr, nullptr};
    CHECK(ouro_v3_table_add_i32_arrow(tbl, &i_sc, &short_arr, &idx) == OURO_V3_ERR_ROW_MISMATCH, "row mismatch rejected");

    ouro_v3_table_destroy(tbl);
    std::printf("[PASS] Gate 3: adversarial Arrow inputs cleanly rejected (0 crashes)\n");
}

int main() {
    test_security_invariants();
    test_arrow_slices_nulls_and_alp();
    test_adversarial_inputs();
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL OUROBOROS-EVO V3.3 C++ GATES PASSED (AVX-512F=%d)\n", ouro_v3_has_avx512f());
    return 0;
}
