#ifndef OUROBOROS_EVO_V3_2_IR_H
#define OUROBOROS_EVO_V3_2_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OURO_V32_OK                   0
#define OURO_V32_ERR_INVALID_ARG     (-1)
#define OURO_V32_ERR_MMAP_FAIL       (-2)
#define OURO_V32_ERR_SEAL_FAIL       (-3)
#define OURO_V32_ERR_RNG_FAIL        (-4)
#define OURO_V32_ERR_GADGET_DETECTED (-5)
#define OURO_V32_ERR_TOO_LARGE_CODE  (-6)
#define OURO_V32_ERR_BAD_PLAN_HASH   (-7)
#define OURO_V32_ERR_UNSUPPORTED_W   (-8)
#define OURO_V32_ERR_DICT_OVERFLOW   (-9)
#define OURO_V32_ERR_OOM             (-10)
#define OURO_V32_ERR_TOO_MANY_GROUPS (-11)

#define OURO_V32_NUM_SLOTS            4
#define OURO_V32_MAX_READERS          16
#define OURO_V32_SLOT_SIZE            (128 * 1024)
#define OURO_V32_GUARD_TAIL_BYTES     64

#define OURO_V32_BLOCK_ROWS           512
#define OURO_V32_LANES                16
#define OURO_V32_VECS_PER_BLOCK       32

#define OURO_V32_MAX_DICT_ENTRIES     65536
#define OURO_V32_DICT_BM_WORDS        (OURO_V32_MAX_DICT_ENTRIES / 64) /* 1024 u64 = 8 KB (L1D resident!) */
#define OURO_V32_FSST_MAX_SYMS        255
#define OURO_V32_FSST_ESC             0xFFu
#define OURO_V32_MAX_STR_IN_SET       16
#define OURO_V32_MAX_LITERAL_LEN      256
#define OURO_V32_MAX_GROUPS_DENSE     65536
#define OURO_V32_MAX_TOPK             1024

/* String predicate ops (resolved ONCE against dictionary into code bitset / target code) */
#define OURO_V32_STR_NONE             0u
#define OURO_V32_STR_EQ               1u
#define OURO_V32_STR_NE               2u
#define OURO_V32_STR_IN_SET           3u
#define OURO_V32_STR_PREFIX           4u
#define OURO_V32_STR_IS_NULL          5u
#define OURO_V32_STR_IS_NOT_NULL      6u

/* Numeric filter ops (optional secondary predicate) */
#define OURO_V32_NUM_NONE             0u
#define OURO_V32_NUM_EQ               1u
#define OURO_V32_NUM_NE               2u
#define OURO_V32_NUM_LT               3u
#define OURO_V32_NUM_LE               4u
#define OURO_V32_NUM_GT               5u
#define OURO_V32_NUM_GE               6u
#define OURO_V32_NUM_BETWEEN          7u

/* GROUP BY key source */
#define OURO_V32_KEY_I32              1u
#define OURO_V32_KEY_STR_CODE         2u

/* GROUP BY execution tier */
#define OURO_V32_GB_TIER_DENSE        1u /* Direct-indexed flat array (dense_span <= 65536) */
#define OURO_V32_GB_TIER_SPARSE_OA    2u /* Power-of-2 OA HT with explicit occupied flag (no zero sentinel!) */

/* String filter lowered mode */
#define OURO_V32_SM_ALWAYS_FALSE      0u
#define OURO_V32_SM_ALWAYS_TRUE       1u
#define OURO_V32_SM_EQ_CODE           2u
#define OURO_V32_SM_NE_CODE           3u
#define OURO_V32_SM_BITSET            4u

#if defined(__clang__) || defined(__GNUC__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("address", "undefined", "thread")))
#else
#define OURO_NO_SAN_FN
#endif

typedef struct __attribute__((aligned(64))) V32ZoneMap {
    int32_t  min_i32;
    int32_t  max_i32;
    uint8_t  has_null;
    uint8_t  all_null;
    uint8_t  pad[54];
} V32ZoneMap;

typedef struct __attribute__((aligned(64))) V32ColI32 {
    uint32_t*   data;         /* 64B-aligned vertical 16-lane packed u32 words */
    uint64_t*   null_bitmap;  /* Optional 64B-aligned Arrow validity bitmap (1=valid, 0=NULL) */
    V32ZoneMap* zone_maps;    /* Per-512-row-block zone maps */
    size_t      num_rows;
    size_t      num_blocks;
    size_t      data_bytes;
    size_t      null_bytes;
    int32_t     base_i32;
    int32_t     col_min_i32;
    int32_t     col_max_i32;
    uint8_t     bit_width;    /* W in 1..32 */
    uint8_t     has_any_null;
    uint8_t     pad[2];
} V32ColI32;

/* FSST-style 1..8 byte symbol table (<= 255 symbols + 0xFF escape byte) */
typedef struct __attribute__((aligned(64))) V32FsstTable {
    uint8_t  sym_bytes[OURO_V32_FSST_MAX_SYMS][8];
    uint8_t  sym_lens[OURO_V32_FSST_MAX_SYMS];
    uint8_t  num_syms;
    uint8_t  pad[64];
} V32FsstTable;

typedef struct __attribute__((aligned(64))) V32StrCol {
    uint32_t*     codes;        /* 64B-aligned vertical 16-lane packed dict codes (W = 1..16) */
    uint64_t*     null_bitmap;  /* Optional 64B-aligned Arrow validity bitmap (1=valid, 0=NULL) */
    V32ZoneMap*   zone_maps;    /* Per-512-row-block zone maps (over dict codes) */
    V32FsstTable* fsst;         /* FSST symbol table compressing dict_blob */
    uint8_t*      dict_blob;    /* FSST-compressed concatenated dictionary strings */
    uint32_t*     dict_offsets; /* dict_size + 1 offsets into dict_blob */
    uint32_t*     dict_raw_lens;/* Original uncompressed length of each dict entry */
    size_t        dict_size;    /* Number of distinct strings (0..65536) */
    size_t        dict_blob_bytes;
    size_t        dict_raw_bytes;
    size_t        num_rows;
    size_t        num_blocks;
    size_t        codes_bytes;
    size_t        null_bytes;
    uint8_t       bit_width;    /* W in 1..16 */
    uint8_t       has_any_null;
    uint8_t       pad[6];
} V32StrCol;

typedef struct V32StrPredDesc {
    uint8_t  op;                                             /* OURO_V32_STR_* */
    uint8_t  num_literals;                                   /* 1 for EQ/NE/PREFIX, 1..16 for IN_SET */
    uint16_t lit_lens[OURO_V32_MAX_STR_IN_SET];
    uint8_t  lits[OURO_V32_MAX_STR_IN_SET][OURO_V32_MAX_LITERAL_LEN];
} V32StrPredDesc;

typedef struct V32LoweredStrPred {
    uint8_t  op;
    uint8_t  match_mode;    /* OURO_V32_SM_* */
    uint8_t  has_null_bm;
    uint8_t  bit_width;
    uint32_t target_code;   /* for SM_EQ_CODE / SM_NE_CODE */
    uint32_t match_count;   /* number of matching dictionary entries */
    uint32_t bm_words;      /* ceil(dict_size / 64) */
    uint64_t code_bitset[OURO_V32_DICT_BM_WORDS]; /* L1D-resident 1-bit per dict code */
} V32LoweredStrPred;

typedef struct V32NumPred {
    uint8_t op;             /* OURO_V32_NUM_* */
    uint8_t pad[3];
    int32_t lo;
    int32_t hi;
} V32NumPred;

typedef struct V32GroupBySpec {
    V32StrPredDesc str_pred0;   /* primary string filter (on str0, required if op != NONE) */
    V32StrPredDesc str_pred1;   /* secondary string filter (on str1, optional) */
    V32NumPred     num_pred;    /* optional numeric filter on filter_i32 */
    uint8_t        key_kind;    /* OURO_V32_KEY_I32 or OURO_V32_KEY_STR_CODE */
    uint8_t        use_str0;
    uint8_t        use_str1;
    uint8_t        use_num;
    uint8_t        pad[4];
} V32GroupBySpec;

typedef struct __attribute__((aligned(64))) V32GroupByPlan {
    V32LoweredStrPred sp0;
    V32LoweredStrPred sp1;
    V32NumPred        num_pred;
    uint32_t          num_lo_u32;
    uint32_t          num_hi_u32;
    int32_t           num_base_i32;
    uint8_t           num_bw;
    uint8_t           num_check_lo;
    uint8_t           num_check_hi;
    uint8_t           num_is_ne;
    uint8_t           num_always_false;
    uint8_t           num_always_true;
    uint8_t           num_has_null;
    uint8_t           use_str0;
    uint8_t           use_str1;
    uint8_t           use_num;
    uint8_t           key_kind;
    uint8_t           key_bw;
    uint8_t           key_has_null;
    uint8_t           val_bw;
    uint8_t           val_has_null;
    uint8_t           gb_tier;      /* OURO_V32_GB_TIER_DENSE or OURO_V32_GB_TIER_SPARSE_OA */
    int32_t           key_base_i32;
    int32_t           val_base_i32;
    int32_t           dense_base;
    uint32_t          dense_span;   /* 1..65536 when TIER_DENSE */
    uint32_t          oa_capacity;  /* power-of-2 capacity when TIER_SPARSE_OA */
    uint64_t          plan_hash;
} V32GroupByPlan;

typedef struct __attribute__((aligned(32))) V32GroupRow {
    int32_t  key;
    uint32_t occupied;
    uint64_t count;
    int64_t  sum_i64;
    int32_t  min_i32;
    int32_t  max_i32;
} V32GroupRow;

typedef struct V32TopKSpec {
    V32StrPredDesc str_pred0;
    V32StrPredDesc str_pred1;
    V32NumPred     num_pred;
    uint32_t       k;
    uint8_t        use_str0;
    uint8_t        use_str1;
    uint8_t        use_num;
    uint8_t        enable_zm;
} V32TopKSpec;

typedef struct __attribute__((aligned(64))) V32TopKPlan {
    V32LoweredStrPred sp0;
    V32LoweredStrPred sp1;
    V32NumPred        num_pred;
    uint32_t          k;
    uint32_t          num_lo_u32;
    uint32_t          num_hi_u32;
    int32_t           num_base_i32;
    uint8_t           num_bw;
    uint8_t           num_check_lo;
    uint8_t           num_check_hi;
    uint8_t           num_is_ne;
    uint8_t           num_always_false;
    uint8_t           num_always_true;
    uint8_t           num_has_null;
    uint8_t           score_bw;
    uint8_t           score_has_null;
    uint8_t           use_str0;
    uint8_t           use_str1;
    uint8_t           use_num;
    uint8_t           enable_zm;
    uint8_t           pad[3];
    int32_t           score_base_i32;
    uint64_t          plan_hash;
} V32TopKPlan;

typedef struct V32TopKItem {
    int32_t  key;     /* DESC order */
    uint32_t pad;
    uint64_t row_id;  /* ASC tie-breaker */
} V32TopKItem;

typedef struct V32ExecStats {
    uint64_t zm_skipped_blocks;
    uint64_t fast_skip_vecs;
    uint64_t matched_rows;
    double   compile_us;
} V32ExecStats;

/* Zig 0.17.1 Compressed Column & FSST+Dict String Layer */
void*   ouro_v32_alloc_64(size_t bytes);
void    ouro_v32_free_64(void* ptr, size_t bytes);
size_t  ouro_v32_calc_packed_bytes(size_t len, uint8_t bit_width);
size_t  ouro_v32_calc_bitmap_bytes(size_t len);

int32_t ouro_v32_pack_i32(const int32_t* src, const uint64_t* null_bitmap,
                          size_t len, V32ColI32* out_col);
int32_t ouro_v32_unpack_i32(const V32ColI32* col, int32_t* dst);
void    ouro_v32_free_i32(V32ColI32* col);

/* Dict+FSST String Column: ptrs[i] has length lens[i] (ignored if null_bitmap marks NULL) */
int32_t ouro_v32_pack_str(const uint8_t* const* ptrs, const uint32_t* lens,
                          const uint64_t* null_bitmap, size_t len, V32StrCol* out_col);
int32_t ouro_v32_str_decode_dict_entry(const V32StrCol* col, uint32_t code,
                                       uint8_t* out_buf, size_t out_cap, uint32_t* out_len);
void    ouro_v32_free_str(V32StrCol* col);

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

/* Rust 1.93.1 String Predicate Pushdown, Planner, Seal & Exact Scalar Oracles */
int32_t ouro_v32_compile_gb_plan(const V32GroupBySpec* spec,
                                 const V32StrCol* str0, const V32StrCol* str1,
                                 const V32ColI32* num_col,
                                 const V32ColI32* key_i32, const V32StrCol* key_str,
                                 const V32ColI32* val_col,
                                 V32GroupByPlan* out_plan);
int32_t ouro_v32_verify_gb_plan(const V32GroupByPlan* plan);

int32_t ouro_v32_compile_topk_plan(const V32TopKSpec* spec,
                                   const V32StrCol* str0, const V32StrCol* str1,
                                   const V32ColI32* num_col, const V32ColI32* score_col,
                                   V32TopKPlan* out_plan);
int32_t ouro_v32_verify_topk_plan(const V32TopKPlan* plan);

int32_t ouro_v32_groupby_oracle(const V32GroupByPlan* plan,
                                const V32StrCol* str0, const V32StrCol* str1,
                                const V32ColI32* num_col,
                                const V32ColI32* key_i32, const V32StrCol* key_str,
                                const V32ColI32* val_col,
                                V32GroupRow* out_rows, size_t out_cap, size_t* out_count);

int32_t ouro_v32_topk_oracle(const V32TopKPlan* plan,
                             const V32StrCol* str0, const V32StrCol* str1,
                             const V32ColI32* num_col, const V32ColI32* score_col,
                             V32TopKItem* out_items, size_t out_cap, size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V3_2_IR_H */
