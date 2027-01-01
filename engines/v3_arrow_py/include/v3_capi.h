#ifndef OUROBOROS_EVO_V3_3_CAPI_H
#define OUROBOROS_EVO_V3_3_CAPI_H

#include "v3_arrow_abi.h"
#include "v3_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OuroV3Table OuroV3Table;

const char* ouro_v3_version(void);
int32_t     ouro_v3_has_avx512f(void);

OuroV3Table* ouro_v3_table_create(void);
void         ouro_v3_table_destroy(OuroV3Table* table);

int32_t ouro_v3_table_add_i32_arrow(OuroV3Table* table,
                                    const struct ArrowSchema* schema,
                                    const struct ArrowArray* array,
                                    uint8_t* out_col_idx);

int32_t ouro_v3_table_add_f64_arrow(OuroV3Table* table,
                                    const struct ArrowSchema* schema,
                                    const struct ArrowArray* array,
                                    uint8_t* out_col_idx);

int32_t ouro_v3_table_add_str_arrow(OuroV3Table* table,
                                    const struct ArrowSchema* schema,
                                    const struct ArrowArray* array,
                                    uint8_t* out_col_idx);

int32_t ouro_v3_table_stats(const OuroV3Table* table, V3TableStats* out_stats);

int32_t ouro_v3_exec_query(const OuroV3Table* table,
                           const V3ExprSpec* spec,
                           uint32_t threads,
                           V3AggResult* out_result);

int32_t ouro_v3_exec_bitset(const OuroV3Table* table,
                            const V3ExprSpec* spec,
                            uint32_t threads,
                            uint64_t* out_bitset_u64,
                            size_t bitset_cap_u64,
                            uint64_t* out_matched);

int32_t ouro_v3_exec_groupby(const OuroV3Table* table,
                             const V3ExprSpec* spec,
                             uint8_t group_col,
                             uint8_t val_col,
                             uint32_t threads,
                             V3GroupRow* out_groups,
                             size_t cap,
                             size_t* out_num_groups);

int32_t ouro_v3_exec_topk(const OuroV3Table* table,
                          const V3ExprSpec* spec,
                          uint8_t key_col,
                          uint32_t k,
                          uint8_t use_zonemap,
                          uint32_t threads,
                          int32_t* out_keys,
                          uint64_t* out_rowids,
                          size_t* out_count);

/* Introspection helpers for tests/audits */
int32_t ouro_v3_last_seals(void);
double  ouro_v3_last_compile_us(void);
int32_t ouro_v3_self_check_gadgets(const uint8_t* code, size_t len);
int32_t ouro_v3_dump_last_kernel(const char* path);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V3_3_CAPI_H */
