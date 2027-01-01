#ifndef OUROBOROS_EVO_V3_1_IR_H
#define OUROBOROS_EVO_V3_1_IR_H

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

#define OURO_V3_NUM_SLOTS            4
#define OURO_V3_MAX_READERS          16
#define OURO_V3_SLOT_SIZE            (128 * 1024)
#define OURO_V3_GUARD_TAIL_BYTES     64

#define OURO_V3_BLOCK_ROWS           512
#define OURO_V3_LANES                16
#define OURO_V3_VECS_PER_BLOCK       32

#define OURO_V3_MAX_COLS             8
#define OURO_V3_MAX_PREDS            16
#define OURO_V3_MAX_DAG_NODES        32

/* Column storage types */
#define OURO_V3_COL_I32              1u
#define OURO_V3_COL_F64_ALP          2u

/* Predicate leaf ops */
#define OURO_V3_OP_EQ                0u
#define OURO_V3_OP_NE                1u
#define OURO_V3_OP_LT                2u
#define OURO_V3_OP_LE                3u
#define OURO_V3_OP_GT                4u
#define OURO_V3_OP_GE                5u
#define OURO_V3_OP_BETWEEN           6u /* inclusive: lo <= x <= hi */
#define OURO_V3_OP_IS_NULL           7u
#define OURO_V3_OP_IS_NOT_NULL       8u

/* Boolean DAG node ops */
#define OURO_V3_NODE_LEAF            0u
#define OURO_V3_NODE_AND             1u
#define OURO_V3_NODE_OR              2u
#define OURO_V3_NODE_NOT             3u
#define OURO_V3_NODE_XOR             4u
#define OURO_V3_NODE_TRUE            5u
#define OURO_V3_NODE_FALSE           6u

/* Output mode flags (bitmask) */
#define OURO_V3_MODE_AGG             1u
#define OURO_V3_MODE_EMIT_BITSET     2u

/* Aggregate flags (bitmask) */
#define OURO_V3_AGG_COUNT            1u
#define OURO_V3_AGG_SUM              2u
#define OURO_V3_AGG_MIN              4u
#define OURO_V3_AGG_MAX              8u
#define OURO_V3_AGG_SUM_PROD         16u

#if defined(__clang__) || defined(__GNUC__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("address", "undefined", "thread")))
#else
#define OURO_NO_SAN_FN
#endif

/* Sparse exact IEEE-754 exception entry for V3_COL_F64_ALP */
typedef struct V3AlpExc {
    uint16_t local_row; /* 0..511 within the 512-row mini-block */
    uint16_t pad0;
    uint32_t pad1;
    uint64_t raw_bits;  /* exact bit-pattern of IEEE-754 f64 (preserves NaN payloads, -0.0, Inf, subnormals) */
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
    uint32_t exc_offset; /* start index into column's exc_entries[] */
    uint32_t exc_count;  /* number of exceptions in this 512-row block */
    uint8_t  pad1[16];
} V3ZoneMap;

typedef struct __attribute__((aligned(64))) V3Column {
    uint32_t*   data;          /* 64B-aligned vertical 16-lane packed u32 words */
    uint64_t*   null_bitmap;   /* Optional 64B-aligned Arrow validity bitmap (1=valid, 0=NULL) or NULL */
    V3ZoneMap*  zone_maps;     /* Per-512-row-block zone maps (num_blocks entries) */
    V3AlpExc*   exc_entries;   /* Sparse exact f64 exception entries (ALP only, may be NULL) */
    size_t      exc_total;     /* Total exception entries across all blocks */
    size_t      num_rows;      /* Logical unpadded row count */
    size_t      num_blocks;    /* ceil(num_rows / 512) */
    size_t      data_bytes;    /* Allocated bytes of data */
    size_t      null_bytes;    /* Allocated bytes of null_bitmap */
    int64_t     base_i64;      /* FOR base (int32 for I32, encoded int64 for ALP) */
    double      col_min_f64;
    double      col_max_f64;
    int64_t     col_min_i64;
    int64_t     col_max_i64;
    uint8_t     col_type;      /* OURO_V3_COL_I32 or OURO_V3_COL_F64_ALP */
    uint8_t     bit_width;     /* W in 1..32 */
    uint8_t     alp_e;         /* ALP exponent e (0..14) */
    uint8_t     alp_f;         /* ALP factor f (0..14) */
    uint8_t     has_any_null;
    uint8_t     has_any_exc;
    uint8_t     pad[18];
} V3Column;

typedef struct __attribute__((aligned(64))) V3ColDesc {
    int64_t base_i64;
    int64_t min_i64;
    int64_t max_i64;
    double  min_f64;
    double  max_f64;
    uint8_t col_type;
    uint8_t bit_width;
    uint8_t alp_e;
    uint8_t alp_f;
    uint8_t has_null;
    uint8_t has_exc;
    uint8_t pad[18];
} V3ColDesc;

typedef struct __attribute__((aligned(64))) V3Table {
    V3Column cols[OURO_V3_MAX_COLS];
    size_t   num_cols;
    size_t   num_rows;
    size_t   num_blocks;
    uint8_t  pad[40];
} V3Table;

typedef struct V3PredLeaf {
    uint8_t  col_idx;
    uint8_t  op;
    uint8_t  is_f64;
    uint8_t  always_true;
    uint8_t  always_false;
    uint8_t  check_lo;
    uint8_t  check_hi;
    uint8_t  is_ne;
    int64_t  lo_i64;
    int64_t  hi_i64;
    double   lo_f64;
    double   hi_f64;
    /* Pre-shifted unsigned delta bounds for exception-free integer/ALP ZMM eval */
    uint32_t lo_u32;
    uint32_t hi_u32;
    uint32_t est_sel_ppm; /* Estimated selectivity in parts-per-million (0..1_000_000) */
    uint32_t pad0;
} V3PredLeaf;

typedef struct V3DagNode {
    uint8_t op;
    uint8_t lhs;     /* leaf idx for NODE_LEAF, or child node idx */
    uint8_t rhs;     /* child node idx for binary ops */
    uint8_t pad;
} V3DagNode;

typedef struct __attribute__((aligned(64))) V3ExprSpec {
    V3ColDesc  cols[OURO_V3_MAX_COLS];
    V3PredLeaf preds[OURO_V3_MAX_PREDS];
    V3DagNode  nodes[OURO_V3_MAX_DAG_NODES];
    uint8_t    num_cols;
    uint8_t    num_preds;
    uint8_t    num_nodes;
    uint8_t    root_node;
    uint8_t    mode_flags;     /* OURO_V3_MODE_AGG | OURO_V3_MODE_EMIT_BITSET */
    uint8_t    agg_flags;      /* OURO_V3_AGG_* */
    uint8_t    sum_col;
    uint8_t    minmax_col;
    uint8_t    prod_col_a;
    uint8_t    prod_col_b;
    uint8_t    enable_zm;
    uint8_t    pad[53];
} V3ExprSpec;

typedef struct __attribute__((aligned(64))) V3ExprPlan {
    V3ColDesc  cols[OURO_V3_MAX_COLS];
    V3PredLeaf preds[OURO_V3_MAX_PREDS];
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
    uint8_t    root_const;     /* 0=normal DAG, 1=always false, 2=always true */
    uint8_t    can_fast_int_agg; /* 1 if sum/prod safe in 64-bit integer lanes per 512-row block */
    uint8_t    pred_order[OURO_V3_MAX_PREDS];
    uint8_t    num_pred_order;
    uint8_t    pad0[2];
    double     sum_scale;
    double     prod_scale;
    uint64_t   plan_hash;
    uint8_t    pad1[16];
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

/* Rust 1.93.1 General Expression Compiler, Superoptimizer & Scalar Oracle */
int32_t ouro_v3_compile_plan(const V3ExprSpec* spec, V3ExprPlan* out_plan);
int32_t ouro_v3_verify_plan(const V3ExprPlan* plan);
int32_t ouro_v3_oracle(const V3Table* table, const V3ExprPlan* plan,
                       V3AggResult* out_agg, uint64_t* out_bitset);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V3_1_IR_H */
