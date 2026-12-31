#ifndef OUROBOROS_EVO_V2_Q1_IR_H
#define OUROBOROS_EVO_V2_Q1_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Toolchain / sanitizer compatibility guard for raw executable JIT pages */
#if defined(__clang__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("function")))
#else
#define OURO_NO_SAN_FN
#endif

/* Shared Ouroboros-Evo v2.0 (TPC-H Q1) ABI constants */
enum {
    OURO_Q1_NUM_GROUPS       = 6,     /* group_id = (l_returnflag << 1) | l_linestatus */
    OURO_MORSEL_ROWS         = 65536, /* rows per morsel for zone-map & parallel work stealing */
    OURO_Q1_SAMPLE_ROWS      = 65536, /* max rows stride-sampled by Rust live planner */
    OURO_Q1_SHIPDATE_HI      = 19980902,
    OURO_MAX_READERS         = 4,
    OURO_NUM_SLOTS           = 4,
    OURO_SLOT_SIZE           = 4096,
    OURO_GUARD_TAIL_BYTES    = 16,
    OURO_Q1_ZM_MIXED         = 0,
    OURO_Q1_ZM_ALL_PASS      = 1,
    OURO_Q1_ZM_ALL_SKIP      = 2
};

#define OURO_Q1_PLAN_MAGIC 0x51315F4F55524F32ULL

/* Status codes */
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

/* Execution backend IDs */
enum {
    OURO_BACKEND_SCALAR = 0,
    OURO_BACKEND_AVX512 = 1
};

/* Per-morsel (65,536-row) zone map metadata built by Zig 0.17.1 */
typedef struct Q1ZoneMap {
    int32_t  min_date;
    int32_t  max_date;
    uint32_t row_count;
    uint32_t flags; /* OURO_Q1_ZM_MIXED / ALL_PASS / ALL_SKIP */
} Q1ZoneMap;

/* 64B-aligned SoA input column batch */
typedef struct __attribute__((aligned(64))) Q1Batch {
    const int32_t* l_shipdate;
    const uint8_t* l_returnflag;
    const uint8_t* l_linestatus;
    const int32_t* l_quantity;
    const int32_t* l_extendedprice;
    const int32_t* l_discount;
    const int32_t* l_tax;
    size_t         len;
} Q1Batch;

/* 64B cache-line-isolated per-group accumulator (exact 128-bit sum_charge) */
typedef struct __attribute__((aligned(64))) Q1GroupSlot {
    int64_t  count_order;
    int64_t  sum_qty;
    int64_t  sum_base_price;
    int64_t  sum_disc_price;
    uint64_t sum_charge_lo;
    int64_t  sum_charge_hi;
    uint64_t pad0;
    uint64_t pad1;
} Q1GroupSlot;

/* 64B-aligned complete Q1 output table (6 groups + counters) */
typedef struct __attribute__((aligned(64))) Q1Result {
    Q1GroupSlot groups[OURO_Q1_NUM_GROUPS];
    uint64_t    morsels_all_pass;
    uint64_t    morsels_filtered;
    uint64_t    morsels_pruned;
    uint64_t    fast_skip_vecs;
    uint64_t    total_vecs;
    uint64_t    pad[3];
} Q1Result;

/* Hash-sealed Q1 execution plan produced & verified by Rust */
typedef struct __attribute__((aligned(64))) Q1Plan {
    uint64_t magic;
    uint64_t plan_hash;
    int32_t  shipdate_hi;
    uint8_t  enable_fast_skip;
    uint8_t  enable_zone_map;
    uint8_t  prefer_allpass_kernel;
    uint8_t  adaptive_skip_decision;
    double   sampled_pass_rate;
    double   sampled_transition_rate;
    uint64_t sample_count;
    uint64_t reserved[10];
} Q1Plan;

/* Cooperative fiber context (matches src/switch.S & src/supervisor.rs) */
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

typedef struct OuroQ1SupCtrl OuroQ1SupCtrl;
typedef void (*OuroQ1YieldFn)(OuroQ1SupCtrl* ctrl);

struct __attribute__((aligned(64))) OuroQ1SupCtrl {
    OuroFiberCtx*  host_ctx;
    OuroFiberCtx*  sup_ctx;
    OuroQ1YieldFn  yield_cb;
    const Q1Batch* sample_batch;
    int32_t        shipdate_hi;
    uint8_t        enable_zone_map;
    uint8_t        request_replan;
    uint8_t        stop_requested;
    uint8_t        pad0;
    uint64_t       total_replans;
    uint64_t       pad1[2];
    Q1Plan         active_plan;
    Q1Plan         candidate_plan;
};

#ifdef __cplusplus
static_assert(sizeof(Q1ZoneMap) == 16, "Q1ZoneMap size mismatch");
static_assert(sizeof(Q1Batch) == 64, "Q1Batch size mismatch");
static_assert(sizeof(Q1GroupSlot) == 64, "Q1GroupSlot size mismatch");
static_assert(sizeof(Q1Result) == 448, "Q1Result size mismatch");
static_assert(sizeof(Q1Plan) == 128, "Q1Plan size mismatch");
static_assert(sizeof(OuroFiberCtx) == 128, "OuroFiberCtx size mismatch");
static_assert(sizeof(OuroQ1SupCtrl) == 320, "OuroQ1SupCtrl size mismatch");
static_assert(offsetof(OuroQ1SupCtrl, active_plan) == 64, "active_plan offset mismatch");
static_assert(offsetof(OuroQ1SupCtrl, candidate_plan) == 192, "candidate_plan offset mismatch");
#else
_Static_assert(sizeof(Q1ZoneMap) == 16, "Q1ZoneMap size mismatch");
_Static_assert(sizeof(Q1Batch) == 64, "Q1Batch size mismatch");
_Static_assert(sizeof(Q1GroupSlot) == 64, "Q1GroupSlot size mismatch");
_Static_assert(sizeof(Q1Result) == 448, "Q1Result size mismatch");
_Static_assert(sizeof(Q1Plan) == 128, "Q1Plan size mismatch");
#endif

/* Zig 0.17.1 exports (src/arena.zig) */
int32_t  zig_q1_arena_init(size_t capacity_bytes);
void*    zig_q1_arena_alloc64(size_t bytes);
void     zig_q1_arena_reset(void);
void     zig_q1_arena_deinit(void);
size_t   zig_q1_build_zone_maps(const int32_t* l_shipdate, size_t len,
                                int32_t shipdate_hi,
                                Q1ZoneMap* out_maps, size_t max_maps);
uint32_t zig_q1_morsel_classify(const Q1ZoneMap* zm, int32_t shipdate_hi);
Q1GroupSlot* zig_q1_alloc_group_table(void);

/* Rust 1.93.1 exports (src/q1_planner.rs & src/supervisor.rs) */
int32_t ouro_q1_default_plan(int32_t shipdate_hi, uint8_t enable_zone_map,
                             Q1Plan* out_plan);
int32_t ouro_q1_profile_and_plan(const Q1Batch* sample, int32_t shipdate_hi,
                                 uint8_t enable_zone_map, Q1Plan* out_plan);
int32_t ouro_q1_verify_plan(const Q1Plan* plan);
int32_t ouro_q1_eval_oracle(const Q1Batch* batch, int32_t shipdate_hi,
                            Q1Result* out_result);
int32_t ouro_q1_verify_zonemap_soundness(const int32_t* l_shipdate, size_t len,
                                         const Q1ZoneMap* maps, size_t num_maps,
                                         int32_t shipdate_hi);
void    ouro_q1_supervisor_entry(void* arg);

/* Assembly exports (src/switch.S) */
void ouroboros_switch(OuroFiberCtx* from, const OuroFiberCtx* to);
void ouroboros_trampoline(void);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V2_Q1_IR_H */
