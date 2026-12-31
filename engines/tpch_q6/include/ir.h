/*
 * Ouroboros-Evo v2.0 (Experiment 1 — TPC-H Q6) — 4-Language ABI Contract
 * Fused Vectorized Scan + Filter + Aggregate Engine
 * Languages: C11 / C++20 (Clang 21.1.8) · Rust (1.93.1) · Zig (0.17.1) · x86-64 SysV Asm
 * Target triple: x86_64-unknown-linux-gnu (0 linker warnings with Rust)
 */
#ifndef OUROBOROS_EVO2_Q6_IR_H
#define OUROBOROS_EVO2_Q6_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum OuroQ6Limits {
    OURO_MORSEL_ROWS      = 65536u,
    OURO_NUM_SLOTS        = 4u,      /* 4-slot 64B-isolated QSBR ring */
    OURO_SLOT_SIZE        = 32768u,  /* 32 KiB per slot */
    OURO_GUARD_TAIL_BYTES = 64u,
    OURO_MAX_BLIND_RETRY  = 128u,
    OURO_FIBER_STACK_SIZE = 65536u,
    OURO_MAX_READERS      = 16u,
    OURO_Q6_SAMPLE_ROWS   = 65536u
};

enum OuroStatus {
    OURO_OK                 = 0,
    OURO_ERR_NULL_PTR       = 1,
    OURO_ERR_INVALID_PLAN   = 2,
    OURO_ERR_TOO_LARGE_CODE = 11,
    OURO_ERR_MMAP_FAIL      = 12,
    OURO_ERR_RNG_FAIL       = 13,
    OURO_ERR_MISALIGNED     = 14,
    OURO_ERR_SEAL_FAIL      = 15,
    OURO_ERR_UNVERIFIED     = 17
};

enum OuroBackend {
    OURO_BACKEND_SCALAR = 0,
    OURO_BACKEND_AVX512 = 1
};

enum OuroQ6Pred {
    OURO_PRED_DATE = 0u, /* l_shipdate >= date_lo && l_shipdate < date_hi */
    OURO_PRED_DISC = 1u, /* l_discount >= disc_lo && l_discount <= disc_hi */
    OURO_PRED_QTY  = 2u  /* l_quantity < qty_hi */
};

/* Per-morsel (65,536 rows) zone-map metadata (32 bytes, align 8) */
struct Q6ZoneMap {
    int32_t  min_date;
    int32_t  max_date;
    int32_t  min_disc;
    int32_t  max_disc;
    int32_t  min_qty;
    int32_t  max_qty;
    uint32_t row_count;
    uint32_t flags;
};

/* 4-column SoA TPC-H Q6 input batch (64 bytes, align 64) */
#if defined(__cplusplus)
struct alignas(64) Q6Batch {
#else
struct Q6Batch {
#endif
    const int32_t* l_shipdate;      /* +0  */
    const int32_t* l_discount;      /* +8  */
    const int32_t* l_quantity;      /* +16 */
    const int32_t* l_extendedprice; /* +24 */
    size_t         len;             /* +32 */
    uint64_t       reserved[3];     /* +40..+63 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

/* Exact fixed-point aggregate output & telemetry (64 bytes, align 64) */
#if defined(__cplusplus)
struct alignas(64) Q6Result {
#else
struct Q6Result {
#endif
    int64_t  revenue;         /* +0  exact SUM((int64_t)price * (int64_t)disc) */
    uint64_t match_count;     /* +8  exact COUNT(*) */
    uint64_t skip_vecs;       /* +16 vectors fast-skipped before loading price */
    uint64_t total_vecs;      /* +24 total 16-lane vectors evaluated */
    uint64_t morsels_pruned;  /* +32 morsels skipped via zone maps */
    uint64_t morsels_scanned; /* +40 morsels executed by JIT/fallback */
    uint64_t reserved[2];     /* +48..+63 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

typedef void (*OuroQ6KernelFn)(const struct Q6Batch* batch, struct Q6Result* out_result);

/* Hash-sealed live TPC-H Q6 execution plan (128 bytes, align 64) */
#if defined(__cplusplus)
struct alignas(64) Q6Plan {
#else
struct Q6Plan {
#endif
    int32_t  date_lo;          /* +0  inclusive (>=) */
    int32_t  date_hi;          /* +4  exclusive (<)  */
    int32_t  disc_lo;          /* +8  inclusive (>=) */
    int32_t  disc_hi;          /* +12 inclusive (<=) */
    int32_t  qty_hi;           /* +16 exclusive (<)  */
    uint8_t  pred_order[3];    /* +20..+22 lowest pass-rate first permutation of {0,1,2} */
    uint8_t  enable_fast_skip; /* +23 1 = emit kortestw + jz before price load */
    uint8_t  enable_zone_map;  /* +24 1 = prune morsels using Q6ZoneMap bounds */
    uint8_t  pad[3];           /* +25..+27 */
    uint32_t sel_date_x10000;  /* +28 sampled pass rate * 10000 */
    uint32_t sel_disc_x10000;  /* +32 sampled pass rate * 10000 */
    uint32_t sel_qty_x10000;   /* +36 sampled pass rate * 10000 */
    uint32_t verified;         /* +40 1 iff Rust planner verified invariants */
    uint32_t reserved;         /* +44 */
    uint64_t plan_hash;        /* +48 FNV-1a integrity digest */
    uint64_t reserved2[9];     /* +56..+127 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

struct OuroArenaStats {
    uint64_t capacity_bytes;
    uint64_t used_bytes;
    uint64_t epoch;
    uint64_t alloc_count;
    uint64_t oom_count;
    uint64_t base_addr;
    uint64_t alignment;
    uint64_t reserved;
};

#if defined(__cplusplus)
struct alignas(64) OuroFiberCtx {
#else
struct OuroFiberCtx {
#endif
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
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

struct OuroQ6SupCtrl;
typedef void (*OuroQ6YieldFn)(struct OuroQ6SupCtrl* ctrl);

#if defined(__cplusplus)
struct alignas(64) OuroQ6SupCtrl {
#else
struct OuroQ6SupCtrl {
#endif
    struct OuroFiberCtx*  host_ctx;       /* +0 */
    struct OuroFiberCtx*  sup_ctx;        /* +8 */
    OuroQ6YieldFn         yield_cb;       /* +16 */
    const struct Q6Batch* sample_batch;   /* +24 */
    int32_t               date_lo;        /* +32 */
    int32_t               date_hi;        /* +36 */
    int32_t               disc_lo;        /* +40 */
    int32_t               disc_hi;        /* +44 */
    int32_t               qty_hi;         /* +48 */
    uint8_t               enable_fast_skip; /* +52 */
    uint8_t               enable_zone_map;  /* +53 */
    uint8_t               request_replan;   /* +54 */
    uint8_t               stop_requested;   /* +55 */
    uint64_t              total_replans;    /* +56 */
    struct Q6Plan         active_plan;      /* +64..+191 */
    struct Q6Plan         candidate_plan;   /* +192..+319 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

#ifdef __cplusplus
#define OURO_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define OURO_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

OURO_ASSERT(sizeof(struct Q6ZoneMap) == 32, "Q6ZoneMap == 32B");
OURO_ASSERT(offsetof(struct Q6ZoneMap, row_count) == 24, "zm.row_count == 24");
OURO_ASSERT(sizeof(struct Q6Batch) == 64, "Q6Batch == 64B");
OURO_ASSERT(alignof(struct Q6Batch) == 64, "Q6Batch align 64");
OURO_ASSERT(offsetof(struct Q6Batch, l_extendedprice) == 24, "batch.price == 24");
OURO_ASSERT(offsetof(struct Q6Batch, len) == 32, "batch.len == 32");
OURO_ASSERT(sizeof(struct Q6Result) == 64, "Q6Result == 64B");
OURO_ASSERT(alignof(struct Q6Result) == 64, "Q6Result align 64");
OURO_ASSERT(offsetof(struct Q6Result, revenue) == 0, "res.revenue == 0");
OURO_ASSERT(offsetof(struct Q6Result, match_count) == 8, "res.match_count == 8");
OURO_ASSERT(offsetof(struct Q6Result, skip_vecs) == 16, "res.skip_vecs == 16");
OURO_ASSERT(offsetof(struct Q6Result, total_vecs) == 24, "res.total_vecs == 24");
OURO_ASSERT(sizeof(struct Q6Plan) == 128, "Q6Plan == 128B");
OURO_ASSERT(alignof(struct Q6Plan) == 64, "Q6Plan align 64");
OURO_ASSERT(offsetof(struct Q6Plan, pred_order) == 20, "plan.pred_order == 20");
OURO_ASSERT(offsetof(struct Q6Plan, plan_hash) == 48, "plan.plan_hash == 48");
OURO_ASSERT(sizeof(struct OuroArenaStats) == 64, "OuroArenaStats == 64B");
OURO_ASSERT(sizeof(struct OuroFiberCtx) == 128, "OuroFiberCtx == 128B");
OURO_ASSERT(sizeof(struct OuroQ6SupCtrl) == 320, "OuroQ6SupCtrl == 320B");
OURO_ASSERT(offsetof(struct OuroQ6SupCtrl, active_plan) == 64, "ctrl.active_plan == 64");
OURO_ASSERT(offsetof(struct OuroQ6SupCtrl, candidate_plan) == 192, "ctrl.candidate_plan == 192");

#undef OURO_ASSERT

/* Zig 0.17.1 Lock-Free 64B Epoch Arena & Morsel Zone-Map Allocator */
uint8_t*          zig_arena_alloc64(size_t size);
uint64_t          zig_arena_reset_epoch(void);
int32_t           zig_arena_stats(struct OuroArenaStats* out);
size_t            zig_arena_capacity(void);
struct Q6ZoneMap* zig_q6_zonemap_alloc(size_t morsel_count);
int32_t           zig_q6_build_zonemaps(
    const int32_t* l_shipdate,
    const int32_t* l_discount,
    const int32_t* l_quantity,
    size_t         total_rows,
    struct Q6ZoneMap* out_maps,
    size_t         max_maps
);
int32_t           zig_q6_morsel_can_skip(
    const struct Q6ZoneMap* map,
    int32_t date_lo,
    int32_t date_hi,
    int32_t disc_lo,
    int32_t disc_hi,
    int32_t qty_hi
);

/* Raw x86-64 System V Assembly Cooperative Fiber Switch */
void ouroboros_switch(struct OuroFiberCtx* from, const struct OuroFiberCtx* to);
void ouroboros_trampoline(void);

/* Rust 1.93.1 Live TPC-H Q6 Selectivity Planner, Verifier & Exact Oracle */
int32_t ouro_q6_default_plan(
    int32_t date_lo,
    int32_t date_hi,
    int32_t disc_lo,
    int32_t disc_hi,
    int32_t qty_hi,
    uint8_t enable_fast_skip,
    uint8_t enable_zone_map,
    struct Q6Plan* out_plan
);
int32_t ouro_q6_profile_and_plan(
    const struct Q6Batch* sample,
    int32_t date_lo,
    int32_t date_hi,
    int32_t disc_lo,
    int32_t disc_hi,
    int32_t qty_hi,
    uint8_t enable_fast_skip,
    uint8_t enable_zone_map,
    struct Q6Plan* out_plan
);
int32_t ouro_q6_verify_plan(const struct Q6Plan* plan);
int32_t ouro_q6_oracle_eval(
    const struct Q6Batch* batch,
    const struct Q6Plan* plan,
    struct Q6Result* out_result
);
int32_t ouro_q6_morsel_can_skip(
    const struct Q6ZoneMap* map,
    const struct Q6Plan* plan
);
void ouro_q6_supervisor_entry(void* arg);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO2_Q6_IR_H */
