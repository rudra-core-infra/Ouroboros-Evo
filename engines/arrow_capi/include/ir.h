#ifndef OUROBOROS_EVO_V2_3_IR_H
#define OUROBOROS_EVO_V2_3_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__clang__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("function")))
#else
#define OURO_NO_SAN_FN
#endif

enum {
    OURO_MORSEL_ROWS          = 65536,
    OURO_HJ_SAMPLE_ROWS       = 65536,
    OURO_HJ_DATE_LO           = 19950901,
    OURO_HJ_DATE_HI           = 19951001,
    OURO_Q6_DATE_LO           = 19940101,
    OURO_Q6_DATE_HI           = 19950101,
    OURO_Q6_DISC_LO           = 5,
    OURO_Q6_DISC_HI           = 7,
    OURO_Q6_QTY_HI            = 24,
    OURO_HJ_MAX_PARTS         = 256,
    OURO_HJ_L3_DIRECT_LIMIT   = 262144,
    OURO_HJ_DENSE_MAX_SPAN    = 2097152, /* <= 2 MB dense array (L2/L3 resident) */
    OURO_HJ_DEFAULT_MULT      = 0x9E3779B1U,
    OURO_HJ_INNER_MULT_VAL    = 0x85EBCA6BU,
    OURO_TOPK_MAX_K           = 1024,
    OURO_MAX_READERS          = 4,
    OURO_NUM_SLOTS            = 4,
    OURO_SLOT_SIZE            = 4096,
    OURO_GUARD_TAIL_BYTES     = 16,
    OURO_HJ_ZM_MIXED          = 0,
    OURO_HJ_ZM_ALL_PASS       = 1,
    OURO_HJ_ZM_ALL_SKIP       = 2
};

/* Adaptive Hash Join Modes */
enum {
    HJ_MODE_DENSE_PERFECT = 0,
    HJ_MODE_DIRECT_OA     = 1,
    HJ_MODE_RADIX_OA      = 2
};

#define OURO_HJ_PLAN_MAGIC 0x484A5F5632335F33ULL

enum {
    OURO_OK                   = 0,
    OURO_ERR_NULL_PTR         = 1,
    OURO_ERR_INVALID_PLAN     = 2,
    OURO_ERR_MMAP_FAIL        = 10,
    OURO_ERR_SEAL_FAIL        = 11,
    OURO_ERR_RNG_FAIL         = 12,
    OURO_ERR_TOO_LARGE_CODE   = 13,
    OURO_ERR_MISALIGNED       = 14,
    OURO_ERR_GADGET_DETECTED  = 15,
    OURO_ERR_INVALID_ARG      = 16,
    OURO_ERR_UNVERIFIED       = 17,
    OURO_ERR_ARROW_NULL       = 20,
    OURO_ERR_ARROW_FORMAT     = 21,
    OURO_ERR_ARROW_NULL_COUNT = 22,
    OURO_ERR_ARROW_OFFSET     = 23,
    OURO_ERR_ARROW_BUFFERS    = 24,
    OURO_ERR_ARROW_LENGTH     = 25
};

typedef struct HJZoneMap {
    int32_t  min_date;
    int32_t  max_date;
    uint32_t row_count;
    uint32_t flags;
} HJZoneMap;

typedef struct __attribute__((aligned(64))) Q6Batch {
    const int32_t* l_shipdate;
    const int32_t* l_discount;
    const int32_t* l_quantity;
    const int32_t* l_extendedprice;
    size_t         len;
    uint64_t       reserved[3];
} Q6Batch;

typedef struct __attribute__((aligned(64))) Q6Params {
    int32_t  date_lo;
    int32_t  date_hi;
    int32_t  disc_lo;
    int32_t  disc_hi;
    int32_t  qty_hi;
    uint32_t enable_zone_map;
    uint64_t reserved[5];
} Q6Params;

typedef struct __attribute__((aligned(64))) Q6Result {
    int64_t  revenue;
    uint64_t matched_rows;
    uint64_t morsels_all_pass;
    uint64_t morsels_filtered;
    uint64_t morsels_pruned;
    uint64_t fast_skip_vecs;
    uint64_t reserved[2];
} Q6Result;

/* Dense Perfect-Hash table descriptor: uint8_t dense[span + 4], 0=miss, 1=match(promo=0), 2=match(promo=1) */
typedef struct __attribute__((aligned(64))) HJDenseView {
    const uint8_t* dense;
    int32_t        min_key;
    uint32_t       span;
    uint32_t       padded_len;
    uint32_t       pad0;
    uint64_t       reserved[5];
} HJDenseView;

/* Open-addressing HT descriptor (packed uint64_t: low32=key, high32=promo) */
typedef struct __attribute__((aligned(64))) HJTableView {
    const uint64_t* slots;
    uint32_t        mask;
    uint32_t        shift;
    uint32_t        hash_mult;
    uint32_t        capacity;
    uint64_t        reserved[5];
} HJTableView;

typedef struct __attribute__((aligned(64))) HJProbeBatch {
    const int32_t* l_partkey;
    const int32_t* l_shipdate;
    const int32_t* l_extendedprice;
    const int32_t* l_discount;
    size_t         len;
    uint64_t       reserved[3];
} HJProbeBatch;

typedef struct __attribute__((aligned(64))) HJResult {
    int64_t  promo_rev;
    int64_t  total_rev;
    uint64_t matched_rows;
    uint64_t morsels_all_pass;
    uint64_t morsels_filtered;
    uint64_t morsels_pruned;
    uint64_t fast_skip_vecs;
    uint64_t collisions;
} HJResult;

/* Hash-sealed adaptive hash join plan produced & verified by Rust */
typedef struct __attribute__((aligned(64))) HJPlan {
    uint64_t magic;
    uint64_t plan_hash;
    int32_t  min_key;
    int32_t  max_key;
    uint32_t span;
    uint32_t build_rows;
    int32_t  date_lo;
    int32_t  date_hi;
    uint32_t hash_mult;
    uint32_t radix_bits;
    uint8_t  mode;
    uint8_t  enable_zone_map;
    uint8_t  enable_fast_skip;
    uint8_t  reserved_u8;
    double   sampled_pass_rate;
    uint64_t reserved[7];
} HJPlan;

/* Deterministic Top-K pair (ORDER BY key DESC, payload ASC) */
typedef struct TopKPair {
    int32_t key;
    int32_t payload;
} TopKPair;

typedef struct __attribute__((aligned(64))) TopKStats {
    uint64_t count;
    uint64_t morsels_total;
    uint64_t morsels_pruned;
    uint64_t skipped_vecs;
    uint64_t reserved[4];
} TopKStats;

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

typedef struct OuroV23SupCtrl OuroV23SupCtrl;
typedef void (*OuroV23YieldFn)(OuroV23SupCtrl* ctrl);

struct __attribute__((aligned(64))) OuroV23SupCtrl {
    OuroFiberCtx*  host_ctx;
    OuroFiberCtx*  sup_ctx;
    OuroV23YieldFn yield_cb;
    const int32_t* build_keys;
    size_t         build_rows;
    int32_t        date_lo;
    int32_t        date_hi;
    uint8_t        enable_zone_map;
    uint8_t        request_replan;
    uint8_t        stop_requested;
    uint8_t        pad0;
    uint32_t       pad1;
    HJPlan         active_plan;
    HJPlan         candidate_plan;
};

#ifdef __cplusplus
static_assert(sizeof(HJZoneMap) == 16, "HJZoneMap size");
static_assert(sizeof(Q6Batch) == 64, "Q6Batch size");
static_assert(sizeof(Q6Params) == 64, "Q6Params size");
static_assert(sizeof(Q6Result) == 64, "Q6Result size");
static_assert(sizeof(HJDenseView) == 64, "HJDenseView size");
static_assert(sizeof(HJTableView) == 64, "HJTableView size");
static_assert(sizeof(HJProbeBatch) == 64, "HJProbeBatch size");
static_assert(sizeof(HJResult) == 64, "HJResult size");
static_assert(sizeof(HJPlan) == 128, "HJPlan size");
static_assert(sizeof(TopKPair) == 8, "TopKPair size");
static_assert(sizeof(TopKStats) == 64, "TopKStats size");
static_assert(sizeof(OuroFiberCtx) == 128, "OuroFiberCtx size");
static_assert(sizeof(OuroV23SupCtrl) == 320, "OuroV23SupCtrl size");
static_assert(offsetof(OuroV23SupCtrl, active_plan) == 64, "active_plan offset");
static_assert(offsetof(OuroV23SupCtrl, candidate_plan) == 192, "candidate_plan offset");
#else
_Static_assert(sizeof(HJZoneMap) == 16, "HJZoneMap size");
_Static_assert(sizeof(Q6Batch) == 64, "Q6Batch size");
_Static_assert(sizeof(Q6Params) == 64, "Q6Params size");
_Static_assert(sizeof(Q6Result) == 64, "Q6Result size");
_Static_assert(sizeof(HJDenseView) == 64, "HJDenseView size");
_Static_assert(sizeof(HJTableView) == 64, "HJTableView size");
_Static_assert(sizeof(HJProbeBatch) == 64, "HJProbeBatch size");
_Static_assert(sizeof(HJResult) == 64, "HJResult size");
_Static_assert(sizeof(HJPlan) == 128, "HJPlan size");
_Static_assert(sizeof(TopKPair) == 8, "TopKPair size");
_Static_assert(sizeof(TopKStats) == 64, "TopKStats size");
#endif

/* Zig 0.17.1 exports (src/arena.zig) */
int32_t  zig_v23_arena_init(size_t capacity_bytes);
void*    zig_v23_arena_alloc64(size_t bytes);
void     zig_v23_arena_reset(void);
void     zig_v23_arena_deinit(void);
int32_t  zig_v23_build_dense(const int32_t* p_partkey, const uint8_t* p_promo,
                             size_t build_len, int32_t min_key, uint32_t span,
                             uint8_t* out_dense_padded);
size_t   zig_v23_build_zone_maps(const int32_t* dates, size_t len,
                                 int32_t date_lo, int32_t date_hi,
                                 HJZoneMap* out_maps, size_t max_maps);
uint32_t zig_v23_morsel_classify(const HJZoneMap* zm, int32_t date_lo, int32_t date_hi);
size_t   zig_v23_build_topk_zonemaps(const int32_t* keys, size_t len,
                                     int32_t* out_max_keys, size_t max_morsels);
void     zig_v23_radix_hist(const int32_t* keys, size_t len,
                            uint32_t hash_mult, uint32_t radix_bits,
                            uint32_t* out_counts);

/* Rust 1.93.1 exports (src/planner.rs & src/supervisor.rs) */
int32_t ouro_v23_plan_hj(const int32_t* p_partkey, size_t build_len,
                         int32_t date_lo, int32_t date_hi,
                         uint8_t enable_zone_map, HJPlan* out_plan);
int32_t ouro_v23_verify_plan(const HJPlan* plan);
int32_t ouro_v23_hj_oracle(const int32_t* p_partkey, const uint8_t* p_promo, size_t build_len,
                           const HJProbeBatch* probe, int32_t date_lo, int32_t date_hi,
                           uint8_t apply_date_filter, HJResult* out_result);
int32_t ouro_v23_q6_oracle(const Q6Batch* batch, const Q6Params* params, Q6Result* out_result);
int32_t ouro_v23_verify_zonemap_soundness(const int32_t* dates, size_t len,
                                          const HJZoneMap* maps, size_t num_maps,
                                          int32_t date_lo, int32_t date_hi);
int32_t ouro_v23_verify_topk_zonemap_soundness(const int32_t* keys, size_t len,
                                               const int32_t* max_keys, size_t num_morsels);
void    ouro_v23_supervisor_entry(void* arg);

/* Assembly exports (src/switch.S) */
void ouroboros_switch(OuroFiberCtx* from, const OuroFiberCtx* to);
void ouroboros_trampoline(void);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V2_3_IR_H */
