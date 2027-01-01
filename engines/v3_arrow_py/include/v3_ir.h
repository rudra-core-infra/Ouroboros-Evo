#ifndef OUROBOROS_EVO_V3_3_IR_H
#define OUROBOROS_EVO_V3_3_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OURO_V3_OK                   0
#define OURO_V3_ERR_INVALID_ARG     (-1)
#define OURO_V3_ERR_MMAP_FAIL       (-2)
#define OURO_V3_ERR_SEAL_FAIL       (-3)
#define OURO_V3_ERR_RNG_FAIL        (-4)
#define OURO_V3_ERR_GADGET_DETECTED (-5)
#define OURO_V3_ERR_TOO_LARGE_CODE  (-6)
#define OURO_V3_ERR_BAD_PLAN_HASH   (-7)
#define OURO_V3_ERR_UNSUPPORTED_W   (-8)
#define OURO_V3_ERR_BAD_DAG         (-9)
#define OURO_V3_ERR_OOM             (-10)
#define OURO_V3_ERR_DICT_OVERFLOW   (-11)
#define OURO_V3_ERR_TOO_MANY_GROUPS (-12)
#define OURO_V3_ERR_ARROW_FORMAT    (-13)
#define OURO_V3_ERR_ROW_MISMATCH    (-14)
#define OURO_V3_ERR_COL_LIMIT       (-15)
#define OURO_V3_ERR_BAD_SCHEMA      (-16)

#define OURO_V3_NUM_SLOTS            4
#define OURO_V3_MAX_READERS          16
#define OURO_V3_SLOT_SIZE            (128 * 1024)
#define OURO_V3_GUARD_TAIL_BYTES     64

#define OURO_V3_BLOCK_ROWS           512
#define OURO_V3_LANES                16
#define OURO_V3_VECS_PER_BLOCK       32

#define OURO_V3_MAX_COLS             16
#define OURO_V3_MAX_PREDS            16
#define OURO_V3_MAX_DAG_NODES        32

#define OURO_V3_MAX_DICT_ENTRIES     65536
#define OURO_V3_DICT_BM_WORDS        (OURO_V3_MAX_DICT_ENTRIES / 64)
#define OURO_V3_FSST_MAX_SYMS        255
#define OURO_V3_FSST_ESC             0xFFu
#define OURO_V3_MAX_STR_IN_SET       16
#define OURO_V3_MAX_LITERAL_LEN      256
#define OURO_V3_MAX_GROUPS_DENSE     65536
#define OURO_V3_MAX_TOPK             1024

/* Column storage types */
#define OURO_V3_COL_I32              1u
#define OURO_V3_COL_F64_ALP          2u
#define OURO_V3_COL_STR_FSST         3u

/* Predicate leaf ops */
#define OURO_V3_OP_EQ                0u
#define OURO_V3_OP_NE                1u
#define OURO_V3_OP_LT                2u
#define OURO_V3_OP_LE                3u
#define OURO_V3_OP_GT                4u
#define OURO_V3_OP_GE                5u
#define OURO_V3_OP_BETWEEN           6u
#define OURO_V3_OP_IS_NULL           7u
#define OURO_V3_OP_IS_NOT_NULL       8u
#define OURO_V3_OP_STR_EQ            9u
#define OURO_V3_OP_STR_NE            10u
#define OURO_V3_OP_STR_IN_SET        11u
#define OURO_V3_OP_STR_PREFIX        12u

/* Lowered string match mode */
#define OURO_V3_SM_ALWAYS_FALSE      0u
#define OURO_V3_SM_ALWAYS_TRUE       1u
#define OURO_V3_SM_EQ_CODE           2u
#define OURO_V3_SM_NE_CODE           3u
#define OURO_V3_SM_BITSET            4u

/* Boolean DAG node ops */
#define OURO_V3_NODE_LEAF            0u
#define OURO_V3_NODE_AND             1u
#define OURO_V3_NODE_OR              2u
#define OURO_V3_NODE_NOT             3u
#define OURO_V3_NODE_XOR             4u
#define OURO_V3_NODE_TRUE            5u
#define OURO_V3_NODE_FALSE           6u

/* Output mode flags */
#define OURO_V3_MODE_AGG             1u
#define OURO_V3_MODE_EMIT_BITSET     2u

/* Aggregate flags */
#define OURO_V3_AGG_COUNT            1u
#define OURO_V3_AGG_SUM              2u
#define OURO_V3_AGG_MIN              4u
#define OURO_V3_AGG_MAX              8u
#define OURO_V3_AGG_SUM_PROD         16u

/* GROUP BY tier */
#define OURO_V3_GB_TIER_DENSE        1u
#define OURO_V3_GB_TIER_SPARSE_OA    2u

#if defined(__clang__) || defined(__GNUC__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("address", "undefined", "thread")))
#else
#define OURO_NO_SAN_FN
#endif

typedef struct V3AlpExc {
    uint16_t local_row;
    uint16_t pad0;
    uint32_t pad1;
    uint64_t raw_bits;
} V3AlpExc;

typedef struct __attribute__((aligned(64))) V3ZoneMap {
    int64_t  min_i64;
    int64_t  max_i64;
    double   min_f64;
    double   max_f64;
    uint8_t  has_null;
    uint8_t  all_null;
    uint8_t  has_exceptions;
    uint8_t  pad0[5];
    uint32_t exc_offset;
    uint32_t exc_count;
    uint8_t  pad1[16];
} V3ZoneMap;

typedef struct __attribute__((aligned(64))) V3FsstTable {
    uint8_t  sym_bytes[OURO_V3_FSST_MAX_SYMS][8];
    uint8_t  sym_lens[OURO_V3_FSST_MAX_SYMS];
    uint8_t  num_syms;
    uint8_t  pad[64];
} V3FsstTable;

typedef struct __attribute__((aligned(64))) V3Column {
    uint32_t*     data;          /* vertical 16-lane packed words (i32, ALP i64 deltas, or dict codes) */
    uint64_t*     null_bitmap;   /* 64B-aligned Arrow validity bitmap (1=valid, 0=NULL) or NULL */
    V3ZoneMap*    zone_maps;     /* per-512-row-block zone maps */
    V3AlpExc*     exc_entries;   /* sparse exact IEEE-754 exceptions (ALP only) */
    V3FsstTable*  fsst;          /* FSST symbol table (STR_FSST only) */
    uint8_t*      dict_blob;     /* FSST-compressed dictionary blob (STR_FSST only) */
    uint32_t*     dict_offsets;  /* dict_size + 1 offsets into dict_blob */
    uint32_t*     dict_raw_lens; /* uncompressed byte length per dict entry */
    size_t        dict_size;
    size_t        dict_blob_bytes;
    size_t        dict_raw_bytes;
    size_t        exc_total;
    size_t        num_rows;
    size_t        num_blocks;
    size_t        data_bytes;
    size_t        null_bytes;
    int64_t       base_i64;
    double        col_min_f64;
    double        col_max_f64;
    int64_t       col_min_i64;
    int64_t       col_max_i64;
    uint8_t       col_type;      /* OURO_V3_COL_* */
    uint8_t       bit_width;     /* W in 1..32 */
    uint8_t       alp_e;
    uint8_t       alp_f;
    uint8_t       has_any_null;
    uint8_t       has_any_exc;
    uint8_t       pad[10];
} V3Column;

typedef struct __attribute__((aligned(64))) V3ColDesc {
    int64_t base_i64;
    int64_t min_i64;
    int64_t max_i64;
    double  min_f64;
    double  max_f64;
    uint32_t dict_size;
    uint8_t col_type;
    uint8_t bit_width;
    uint8_t alp_e;
    uint8_t alp_f;
    uint8_t has_null;
    uint8_t has_exc;
    uint8_t pad[14];
} V3ColDesc;

typedef struct V3PredStrArg {
    uint8_t  num_literals;
    uint8_t  pad;
    uint16_t lit_lens[OURO_V3_MAX_STR_IN_SET];
    uint8_t  lits[OURO_V3_MAX_STR_IN_SET][OURO_V3_MAX_LITERAL_LEN];
} V3PredStrArg;

typedef struct V3PredLeaf {
    uint8_t  col_idx;
    uint8_t  op;
    uint8_t  is_f64;
    uint8_t  is_str;
    uint8_t  always_true;
    uint8_t  always_false;
    uint8_t  check_lo;
    uint8_t  check_hi;
    uint8_t  is_ne;
    uint8_t  str_match_mode;  /* OURO_V3_SM_* */
    uint8_t  pad0[2];
    uint32_t str_target_code;
    uint32_t str_match_count;
    uint32_t str_bm_words;
    int64_t  lo_i64;
    int64_t  hi_i64;
    double   lo_f64;
    double   hi_f64;
    uint32_t lo_u32;
    uint32_t hi_u32;
    uint32_t est_sel_ppm;
    uint32_t pad1;
    uint64_t str_code_bitset[OURO_V3_DICT_BM_WORDS]; /* 8 KB L1D bitset when is_str != 0 */
} V3PredLeaf;

typedef struct V3DagNode {
    uint8_t op;
    uint8_t lhs;
    uint8_t rhs;
    uint8_t pad;
} V3DagNode;

/* Compact C-ABI expression spec sent from Python/C++ callers */
typedef struct V3ExprSpec {
    uint8_t       num_preds;
    uint8_t       num_nodes;
    uint8_t       root_node;
    uint8_t       mode_flags;
    uint8_t       agg_flags;
    uint8_t       sum_col;
    uint8_t       minmax_col;
    uint8_t       prod_col_a;
    uint8_t       prod_col_b;
    uint8_t       enable_zm;
    uint8_t       pad[6];
    uint8_t       pred_col[OURO_V3_MAX_PREDS];
    uint8_t       pred_op[OURO_V3_MAX_PREDS];
    int64_t       pred_lo_i64[OURO_V3_MAX_PREDS];
    int64_t       pred_hi_i64[OURO_V3_MAX_PREDS];
    double        pred_lo_f64[OURO_V3_MAX_PREDS];
    double        pred_hi_f64[OURO_V3_MAX_PREDS];
    V3PredStrArg  pred_str[OURO_V3_MAX_PREDS];
    V3DagNode     nodes[OURO_V3_MAX_DAG_NODES];
} V3ExprSpec;

/* Full sealed internal execution plan */
typedef struct __attribute__((aligned(64))) V3ExprPlan {
    V3ColDesc  cols[OURO_V3_MAX_COLS];
    V3DagNode  nodes[OURO_V3_MAX_DAG_NODES];
    uint8_t    num_cols;
    uint8_t    num_preds;
    uint8_t    num_nodes;
    uint8_t    root_node;
    uint8_t    mode_flags;
    uint8_t    agg_flags;
    uint8_t    sum_col;
    uint8_t    minmax_col;
    uint8_t    prod_col_a;
    uint8_t    prod_col_b;
    uint8_t    enable_zm;
    uint8_t    root_const;       /* 0=normal, 1=false, 2=true */
    uint8_t    can_fast_int_agg;
    uint8_t    pad0[3];
    double     sum_scale;
    double     prod_scale;
    uint64_t   plan_hash;
    V3PredLeaf preds[OURO_V3_MAX_PREDS];
} V3ExprPlan;

typedef struct __attribute__((aligned(64))) V3AggResult {
    uint64_t count;
    int64_t  sum_i64;
    int64_t  min_i64;
    int64_t  max_i64;
    int64_t  sum_prod_i64;
    double   sum_f64;
    double   min_f64;
    double   max_f64;
    double   sum_prod_f64;
    uint64_t zm_skipped_blocks;
    uint64_t exc_blocks_run;
    uint64_t fast_skip_vecs;
    uint8_t  has_minmax;
    uint8_t  pad[31];
} V3AggResult;

typedef struct __attribute__((aligned(32))) V3GroupRow {
    int32_t  key;
    uint32_t occupied; /* 0=empty, 1=NULL-only group, 2=has valid min/max */
    uint64_t count;
    int64_t  sum_i64;
    int32_t  min_i32;
    int32_t  max_i32;
} V3GroupRow;

typedef struct V3TopKItem {
    int32_t  key;
    uint32_t pad;
    uint64_t row_id;
} V3TopKItem;

typedef struct V3TableStats {
    size_t num_cols;
    size_t num_rows;
    size_t num_blocks;
    size_t raw_bytes;
    size_t compressed_bytes;
    double compression_ratio;
} V3TableStats;

/* Zig 0.17.1 Compressed Columnar Layer */
void*   ouro_v3_alloc_64(size_t bytes);
void    ouro_v3_free_64(void* ptr, size_t bytes);
size_t  ouro_v3_calc_packed_bytes(size_t len, uint8_t bit_width);
size_t  ouro_v3_calc_bitmap_bytes(size_t len);

int32_t ouro_v3_pack_i32(const int32_t* src, const uint64_t* null_bitmap,
                         size_t len, V3Column* out_col);
int32_t ouro_v3_unpack_i32(const V3Column* col, int32_t* dst);

int32_t ouro_v3_pack_f64_alp(const double* src, const uint64_t* null_bitmap,
                             size_t len, V3Column* out_col);
int32_t ouro_v3_unpack_f64_alp(const V3Column* col, double* dst);

int32_t ouro_v3_pack_str(const uint8_t* const* ptrs, const uint32_t* lens,
                         const uint64_t* null_bitmap, size_t len, V3Column* out_col);
int32_t ouro_v3_str_decode_dict_entry(const V3Column* col, uint32_t code,
                                      uint8_t* out_buf, size_t out_cap, uint32_t* out_len);

void    ouro_v3_free_column(V3Column* col);

/* x86-64 System V Assembly cooperative fiber switch */
typedef struct __attribute__((aligned(64))) OuroFiberCtx {
    uint64_t rsp;
    uint64_t rbx;
    uint64_t rbp;
    uint64_t r12;
    uint64_t r13;
    uint64_t r14;
    uint64_t r15;
    uint64_t entry;
    void*    arg;
    void*    stack_top;
    uint64_t switches;
    uint64_t reserved[5];
} OuroFiberCtx;

void ouroboros_switch(OuroFiberCtx* from, const OuroFiberCtx* to);
void ouroboros_trampoline(void);

/* Rust 1.93.1 Unified Planner, String Pushdown, FNV-1a Seal & Oracle */
int32_t ouro_v3_compile_plan(const V3Column* cols, size_t num_cols,
                             const V3ExprSpec* spec, V3ExprPlan* out_plan);
int32_t ouro_v3_verify_plan(const V3ExprPlan* plan);
int32_t ouro_v3_oracle_eval(const V3Column* cols, size_t num_cols,
                            const V3ExprPlan* plan, V3AggResult* out_agg,
                            uint64_t* out_bitset);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V3_3_IR_H */
