#ifndef OUROBOROS_EVO_V2_HJ_IR_H
#define OUROBOROS_EVO_V2_HJ_IR_H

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
    OURO_MORSEL_ROWS         = 65536,
    OURO_HJ_SAMPLE_ROWS      = 65536,
    OURO_HJ_DATE_LO          = 19950901,
    OURO_HJ_DATE_HI          = 19951001,
    OURO_HJ_MAX_PARTS        = 256,
    OURO_HJ_L3_DIRECT_LIMIT  = 262144, /* <= 262,144 build keys -> direct L3-resident HT */
    OURO_HJ_DEFAULT_MULT     = 0x9E3779B1U,
    OURO_MAX_READERS         = 4,
    OURO_NUM_SLOTS           = 4,
    OURO_SLOT_SIZE           = 4096,
    OURO_GUARD_TAIL_BYTES    = 16,
    OURO_HJ_ZM_MIXED         = 0,
    OURO_HJ_ZM_ALL_PASS      = 1,
    OURO_HJ_ZM_ALL_SKIP      = 2,
    OURO_HJ_STRAT_DIRECT     = 0,
    OURO_HJ_STRAT_RADIX      = 1
};

#define OURO_HJ_PLAN_MAGIC 0x484A5F4F55524F32ULL

enum {
    OURO_OK                  = 0,
    OURO_ERR_NULL_PTR        = 1,
    OURO_ERR_INVALID_PLAN    = 2,
    OURO_ERR_MMAP_FAIL       = 10,
    OURO_ERR_SEAL_FAIL       = 11,
    OURO_ERR_RNG_FAIL        = 12,
    OURO_ERR_TOO_LARGE_CODE  = 13,
    OURO_ERR_MISALIGNED      = 14,
    OURO_ERR_GADGET_DETECTED = 15,
    OURO_ERR_UNVERIFIED      = 17
};

enum {
    OURO_BACKEND_SCALAR = 0,
    OURO_BACKEND_AVX512 = 1
};

typedef struct HJZoneMap {
    int32_t  min_date;
    int32_t  max_date;
    uint32_t row_count;
    uint32_t flags; /* OURO_HJ_ZM_MIXED / ALL_PASS / ALL_SKIP */
} HJZoneMap;

/* Build-side compact open-addressing HT descriptor (packed uint64_t: low32=key, high32=promo) */
typedef struct __attribute__((aligned(64))) HJTableView {
    const uint64_t* slots;
    uint32_t        mask;     /* capacity - 1 (capacity is power of 2, load factor <= 50%) */
    uint32_t        shift;    /* 32 - log2(capacity) */
    uint32_t        hash_mult;
    uint32_t        capacity;
    uint64_t        reserved[5];
} HJTableView;

/* 64B-aligned SoA probe batch (TPC-H Q14-style lineitem columns) */
typedef struct __attribute__((aligned(64))) HJProbeBatch {
    const int32_t* l_partkey;
    const int32_t* l_shipdate;
    const int32_t* l_extendedprice;
    const int32_t* l_discount;
    size_t         len;
    uint64_t       reserved[3];
} HJProbeBatch;

/* 64B-aligned aggregate output */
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
    int32_t  date_lo;
    int32_t  date_hi;
    uint32_t hash_mult;
    uint32_t radix_bits;      /* 0 for direct, 6 (64 parts) or 8 (256 parts) for radix */
    uint8_t  strategy;        /* OURO_HJ_STRAT_DIRECT or OURO_HJ_STRAT_RADIX */
    uint8_t  enable_zone_map;
    uint8_t  enable_fast_skip;
    uint8_t  reserved_u8;
    uint32_t build_rows;
    double   sampled_pass_rate;
    double   sampled_transition_rate;
    uint64_t sample_count;
    uint64_t reserved[8];
} HJPlan;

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

typedef struct OuroHJSupCtrl OuroHJSupCtrl;
typedef void (*OuroHJYieldFn)(OuroHJSupCtrl* ctrl);

struct __attribute__((aligned(64))) OuroHJSupCtrl {
    OuroFiberCtx*       host_ctx;
    OuroFiberCtx*       sup_ctx;
    OuroHJYieldFn       yield_cb;
    const HJProbeBatch* sample_batch;
    uint32_t            build_rows;
    int32_t             date_lo;
    int32_t             date_hi;
    uint8_t             enable_zone_map;
    uint8_t             request_replan;
    uint8_t             stop_requested;
    uint8_t             pad0;
    uint64_t            total_replans;
    uint64_t            pad1;
    HJPlan              active_plan;
    HJPlan              candidate_plan;
};

#ifdef __cplusplus
static_assert(sizeof(HJZoneMap) == 16, "HJZoneMap size mismatch");
static_assert(sizeof(HJTableView) == 64, "HJTableView size mismatch");
static_assert(sizeof(HJProbeBatch) == 64, "HJProbeBatch size mismatch");
static_assert(sizeof(HJResult) == 64, "HJResult size mismatch");
static_assert(sizeof(HJPlan) == 128, "HJPlan size mismatch");
static_assert(sizeof(OuroFiberCtx) == 128, "OuroFiberCtx size mismatch");
static_assert(sizeof(OuroHJSupCtrl) == 320, "OuroHJSupCtrl size mismatch");
static_assert(offsetof(OuroHJSupCtrl, active_plan) == 64, "active_plan offset mismatch");
static_assert(offsetof(OuroHJSupCtrl, candidate_plan) == 192, "candidate_plan offset mismatch");
#else
_Static_assert(sizeof(HJZoneMap) == 16, "HJZoneMap size mismatch");
_Static_assert(sizeof(HJTableView) == 64, "HJTableView size mismatch");
_Static_assert(sizeof(HJProbeBatch) == 64, "HJProbeBatch size mismatch");
_Static_assert(sizeof(HJResult) == 64, "HJResult size mismatch");
_Static_assert(sizeof(HJPlan) == 128, "HJPlan size mismatch");
#endif

/* Zig 0.17.1 exports (src/arena.zig) */
int32_t  zig_hj_arena_init(size_t capacity_bytes);
void*    zig_hj_arena_alloc64(size_t bytes);
void     zig_hj_arena_reset(void);
void     zig_hj_arena_deinit(void);
size_t   zig_hj_build_zone_maps(const int32_t* l_shipdate, size_t len,
                                int32_t date_lo, int32_t date_hi,
                                HJZoneMap* out_maps, size_t max_maps);
uint32_t zig_hj_morsel_classify(const HJZoneMap* zm, int32_t date_lo, int32_t date_hi);
void     zig_hj_radix_hist(const int32_t* keys, size_t len,
                           uint32_t hash_mult, uint32_t radix_bits,
                           uint32_t* out_counts);

/* Rust 1.93.1 exports (src/hj_planner.rs & src/supervisor.rs) */
int32_t ouro_hj_default_plan(uint32_t build_rows, int32_t date_lo, int32_t date_hi,
                             uint8_t enable_zone_map, HJPlan* out_plan);
int32_t ouro_hj_plan(const HJProbeBatch* sample, uint32_t build_rows,
                     int32_t date_lo, int32_t date_hi,
                     uint8_t enable_zone_map, HJPlan* out_plan);
int32_t ouro_hj_verify_plan(const HJPlan* plan);
int32_t ouro_hj_oracle(const int32_t* p_partkey, const uint8_t* p_promo, size_t build_len,
                       const HJProbeBatch* probe, int32_t date_lo, int32_t date_hi,
                       uint8_t apply_date_filter, HJResult* out_result);
int32_t ouro_hj_verify_zonemap_soundness(const int32_t* l_shipdate, size_t len,
                                         const HJZoneMap* maps, size_t num_maps,
                                         int32_t date_lo, int32_t date_hi);
void    ouro_hj_supervisor_entry(void* arg);

/* Assembly exports (src/switch.S) */
void ouroboros_switch(OuroFiberCtx* from, const OuroFiberCtx* to);
void ouroboros_trampoline(void);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V2_HJ_IR_H */
