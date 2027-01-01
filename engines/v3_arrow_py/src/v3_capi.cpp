#include "v3_capi.h"
#include "v3_jit.hpp"

#include <cstring>
#include <new>

struct OuroV3Table {
    V3Column cols[OURO_V3_MAX_COLS]{};
    size_t   raw_bytes[OURO_V3_MAX_COLS]{};
    size_t   num_cols = 0;
    size_t   num_rows = 0;
    bool     has_rows = false;
};

namespace {

ouro::v3::V3Engine& g_engine() {
    static ouro::v3::V3Engine eng;
    return eng;
}

inline size_t col_compressed_bytes(const V3Column& c) {
    size_t total = c.data_bytes + c.null_bytes + c.num_blocks * sizeof(V3ZoneMap);
    total += c.exc_total * sizeof(V3AlpExc);
    if (c.col_type == OURO_V3_COL_STR_FSST) {
        if (c.fsst) total += sizeof(V3FsstTable);
        total += c.dict_blob_bytes;
        total += (c.dict_size + 1) * sizeof(uint32_t);
        total += c.dict_size * sizeof(uint32_t);
    }
    return total;
}

inline int32_t add_checked_col(OuroV3Table* table, const V3Column& tmp,
                               size_t raw_b, uint8_t* out_col_idx) {
    if (table->has_rows && tmp.num_rows != table->num_rows) {
        V3Column copy = tmp;
        ouro_v3_free_column(&copy);
        return OURO_V3_ERR_ROW_MISMATCH;
    }
    const size_t idx = table->num_cols;
    table->cols[idx] = tmp;
    table->raw_bytes[idx] = raw_b;
    table->num_cols = idx + 1;
    if (!table->has_rows) {
        table->num_rows = tmp.num_rows;
        table->has_rows = true;
    }
    if (out_col_idx) *out_col_idx = static_cast<uint8_t>(idx);
    return OURO_V3_OK;
}

} // namespace

extern "C" const char* ouro_v3_version(void) {
    return "3.0.0";
}

extern "C" int32_t ouro_v3_has_avx512f(void) {
    return g_engine().has_avx512f() ? 1 : 0;
}

extern "C" OuroV3Table* ouro_v3_table_create(void) {
    return new (std::nothrow) OuroV3Table();
}

extern "C" void ouro_v3_table_destroy(OuroV3Table* table) {
    if (!table) return;
    for (size_t i = 0; i < table->num_cols; ++i) {
        ouro_v3_free_column(&table->cols[i]);
    }
    delete table;
}

extern "C" int32_t ouro_v3_table_add_i32_arrow(OuroV3Table* table,
                                               const struct ArrowSchema* schema,
                                               const struct ArrowArray* array,
                                               uint8_t* out_col_idx) {
    if (!table || !schema || !array) return OURO_V3_ERR_INVALID_ARG;
    if (table->num_cols >= OURO_V3_MAX_COLS) return OURO_V3_ERR_COL_LIMIT;
    V3Column col{};
    size_t raw_b = 0;
    const int32_t rc = ouro_v3_arrow_import_i32(schema, array, &col, &raw_b);
    if (rc != OURO_V3_OK) return rc;
    return add_checked_col(table, col, raw_b, out_col_idx);
}

extern "C" int32_t ouro_v3_table_add_f64_arrow(OuroV3Table* table,
                                               const struct ArrowSchema* schema,
                                               const struct ArrowArray* array,
                                               uint8_t* out_col_idx) {
    if (!table || !schema || !array) return OURO_V3_ERR_INVALID_ARG;
    if (table->num_cols >= OURO_V3_MAX_COLS) return OURO_V3_ERR_COL_LIMIT;
    V3Column col{};
    size_t raw_b = 0;
    const int32_t rc = ouro_v3_arrow_import_f64(schema, array, &col, &raw_b);
    if (rc != OURO_V3_OK) return rc;
    return add_checked_col(table, col, raw_b, out_col_idx);
}

extern "C" int32_t ouro_v3_table_add_str_arrow(OuroV3Table* table,
                                               const struct ArrowSchema* schema,
                                               const struct ArrowArray* array,
                                               uint8_t* out_col_idx) {
    if (!table || !schema || !array) return OURO_V3_ERR_INVALID_ARG;
    if (table->num_cols >= OURO_V3_MAX_COLS) return OURO_V3_ERR_COL_LIMIT;
    V3Column col{};
    size_t raw_b = 0;
    const int32_t rc = ouro_v3_arrow_import_str(schema, array, &col, &raw_b);
    if (rc != OURO_V3_OK) return rc;
    return add_checked_col(table, col, raw_b, out_col_idx);
}

extern "C" int32_t ouro_v3_table_stats(const OuroV3Table* table, V3TableStats* out_stats) {
    if (!table || !out_stats) return OURO_V3_ERR_INVALID_ARG;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->num_cols = table->num_cols;
    out_stats->num_rows = table->num_rows;
    out_stats->num_blocks = (table->num_cols > 0) ? table->cols[0].num_blocks : 0;
    size_t raw_t = 0, cmp_t = 0;
    for (size_t i = 0; i < table->num_cols; ++i) {
        raw_t += table->raw_bytes[i];
        cmp_t += col_compressed_bytes(table->cols[i]);
    }
    out_stats->raw_bytes = raw_t;
    out_stats->compressed_bytes = cmp_t;
    out_stats->compression_ratio = (cmp_t > 0) ? (static_cast<double>(raw_t) / static_cast<double>(cmp_t)) : 1.0;
    return OURO_V3_OK;
}

extern "C" int32_t ouro_v3_exec_query(const OuroV3Table* table,
                                      const V3ExprSpec* spec,
                                      uint32_t threads,
                                      V3AggResult* out_result) {
    if (!table || !spec || !out_result || table->num_cols == 0) return OURO_V3_ERR_INVALID_ARG;
    V3ExprSpec local_spec{}; std::memcpy(&local_spec, reinterpret_cast<const void*>(spec), sizeof(local_spec));
    local_spec.mode_flags = OURO_V3_MODE_AGG;
    V3ExprPlan plan{};
    int32_t rc = ouro_v3_compile_plan(table->cols, table->num_cols, &local_spec, &plan);
    if (rc != OURO_V3_OK) return rc;
    V3AggResult tmp{};
    rc = g_engine().execute(table->cols, table->num_cols, plan, threads, &tmp, nullptr);
    if (rc == OURO_V3_OK) std::memcpy(reinterpret_cast<void*>(out_result), &tmp, sizeof(tmp));
    return rc;
}

extern "C" int32_t ouro_v3_exec_bitset(const OuroV3Table* table,
                                       const V3ExprSpec* spec,
                                       uint32_t threads,
                                       uint64_t* out_bitset_u64,
                                       size_t bitset_cap_u64,
                                       uint64_t* out_matched) {
    if (!table || !spec || table->num_cols == 0) return OURO_V3_ERR_INVALID_ARG;
    const size_t need = (table->num_rows + 63) / 64;
    if (need > bitset_cap_u64 || (need > 0 && !out_bitset_u64)) return OURO_V3_ERR_INVALID_ARG;
    V3ExprSpec local_spec{}; std::memcpy(&local_spec, reinterpret_cast<const void*>(spec), sizeof(local_spec));
    local_spec.mode_flags = OURO_V3_MODE_EMIT_BITSET;
    local_spec.agg_flags = OURO_V3_AGG_COUNT;
    V3ExprPlan plan{};
    int32_t rc = ouro_v3_compile_plan(table->cols, table->num_cols, &local_spec, &plan);
    if (rc != OURO_V3_OK) return rc;
    V3AggResult agg{};
    rc = g_engine().execute(table->cols, table->num_cols, plan, threads, &agg, out_bitset_u64);
    if (rc != OURO_V3_OK) return rc;
    if (out_matched) *out_matched = agg.count;
    return OURO_V3_OK;
}

extern "C" int32_t ouro_v3_exec_groupby(const OuroV3Table* table,
                                        const V3ExprSpec* spec,
                                        uint8_t group_col,
                                        uint8_t val_col,
                                        uint32_t threads,
                                        V3GroupRow* out_groups,
                                        size_t cap,
                                        size_t* out_num_groups) {
    if (!table || !spec || !out_num_groups || table->num_cols == 0) return OURO_V3_ERR_INVALID_ARG;
    V3ExprSpec local_spec{}; std::memcpy(&local_spec, reinterpret_cast<const void*>(spec), sizeof(local_spec));
    local_spec.mode_flags = OURO_V3_MODE_EMIT_BITSET;
    local_spec.agg_flags = OURO_V3_AGG_COUNT;
    V3ExprPlan plan{};
    int32_t rc = ouro_v3_compile_plan(table->cols, table->num_cols, &local_spec, &plan);
    if (rc != OURO_V3_OK) return rc;
    return g_engine().execute_groupby(table->cols, table->num_cols, plan,
                                      group_col, val_col, threads,
                                      out_groups, cap, out_num_groups);
}

extern "C" int32_t ouro_v3_exec_topk(const OuroV3Table* table,
                                     const V3ExprSpec* spec,
                                     uint8_t key_col,
                                     uint32_t k,
                                     uint8_t use_zonemap,
                                     uint32_t threads,
                                     int32_t* out_keys,
                                     uint64_t* out_rowids,
                                     size_t* out_count) {
    if (!table || !spec || !out_count || table->num_cols == 0) return OURO_V3_ERR_INVALID_ARG;
    V3ExprSpec local_spec{}; std::memcpy(&local_spec, reinterpret_cast<const void*>(spec), sizeof(local_spec));
    local_spec.mode_flags = OURO_V3_MODE_EMIT_BITSET;
    local_spec.agg_flags = OURO_V3_AGG_COUNT;
    V3ExprPlan plan{};
    int32_t rc = ouro_v3_compile_plan(table->cols, table->num_cols, &local_spec, &plan);
    if (rc != OURO_V3_OK) return rc;
    return g_engine().execute_topk(table->cols, table->num_cols, plan,
                                   key_col, k, use_zonemap, threads,
                                   out_keys, out_rowids, out_count);
}

extern "C" int32_t ouro_v3_last_seals(void) {
    return g_engine().last_seals();
}

extern "C" double ouro_v3_last_compile_us(void) {
    return g_engine().last_compile_us();
}

extern "C" int32_t ouro_v3_self_check_gadgets(const uint8_t* code, size_t len) {
    if (!code && len > 0) return OURO_V3_ERR_INVALID_ARG;
    return ouro::v3::scan_forbidden_gadgets(code, len) ? OURO_V3_ERR_GADGET_DETECTED : OURO_V3_OK;
}

extern "C" int32_t ouro_v3_dump_last_kernel(const char* path) {
    return g_engine().dump_last_kernel(path);
}
