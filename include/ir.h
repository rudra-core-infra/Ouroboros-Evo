/*
 * Ouroboros-Evo Experiment 3 (v3 — "The Chaos-Breaker") — 4-Language ABI Contract
 * Languages: C11 / C++20 (Clang 21.1.8) · Rust (1.93.1) · Zig (0.17.1) · x86-64 SysV Asm
 * Target triple: x86_64-unknown-linux-gnu (0 linker warnings with Rust)
 *
 * New in Exp 3:
 *   - OP_NOT (16): bitwise ~src0
 *   - OP_TERNLOG (17): 3-input AVX-512 VPTERNLOGD truth-table op (imm & 0xFF)
 *   - OURO_EVO_FLAG_TERNLOG (1 << 2): guardless exact truth-table collapse applied
 *   - EvoPlan metadata slots (inside prior reserved bytes, 0 size/offset drift):
 *       ternlog_count, ternlog_ops_saved, ternlog_imms[8]
 */
#ifndef OUROBOROS_EVO3_IR_H
#define OUROBOROS_EVO3_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum OuroLimits {
    OURO_NUM_FIELDS       = 8u,
    OURO_MAX_INSNS        = 64u,
    OURO_NUM_SLOTS        = 4u,      /* 4-slot 64B-isolated QSBR ring */
    OURO_SLOT_SIZE        = 32768u,  /* 32 KiB per slot */
    OURO_GUARD_TAIL_BYTES = 64u,
    OURO_MAX_BLIND_RETRY  = 128u,
    OURO_FIBER_STACK_SIZE = 65536u,
    OURO_MAX_READERS      = 16u,
    OURO_EVO_SAMPLE_LEN   = 256u
};

enum OuroStatus {
    OURO_OK                 = 0,
    OURO_ERR_NULL_PTR       = 1,
    OURO_ERR_INVALID_DAG    = 2,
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

enum OuroOp {
    OP_NOP        = 0u,
    OP_LOAD_FIELD = 1u,  /* dst = col[imm] (imm in 0..7) */
    OP_CONST      = 2u,  /* dst = imm (i32) */
    OP_ADD        = 3u,  /* dst = src0 + src1 */
    OP_SUB        = 4u,  /* dst = src0 - src1 */
    OP_MUL        = 5u,  /* dst = src0 * src1 */
    OP_AND        = 6u,  /* dst = src0 & src1 */
    OP_OR         = 7u,  /* dst = src0 | src1 */
    OP_XOR        = 8u,  /* dst = src0 ^ src1 */
    OP_SHL        = 9u,  /* dst = src0 << (src1 & 31) */
    OP_SHR        = 10u, /* dst = (uint32_t)src0 >> (src1 & 31) */
    OP_CMP_GT     = 11u, /* dst = (int32_t)src0 > (int32_t)src1 ? 1 : 0 */
    OP_CMP_EQ     = 12u, /* dst = src0 == src1 ? 1 : 0 */
    OP_CMP_NE     = 13u, /* dst = src0 != src1 ? 1 : 0 */
    OP_SELECT     = 14u, /* dst = (src0 != 0) ? src1 : src2 */
    OP_RET        = 15u, /* return src0 */
    OP_NOT        = 16u, /* dst = ~src0 */
    OP_TERNLOG    = 17u  /* dst = ternlog(src0, src1, src2, imm & 0xFF) */
};

enum OuroEvoTier {
    OURO_TIER_GENERIC  = 1u,
    OURO_TIER_EVO_SPEC = 2u
};

enum OuroEvoFlags {
    OURO_EVO_FLAG_NONE        = 0u,
    OURO_EVO_FLAG_SPARSE_SKIP = 1u << 0, /* Root is SELECT(cond, then_val, 0) & cond==0 on >=95% */
    OURO_EVO_FLAG_CONST_COLS  = 1u << 1, /* >=1 column constant == K on >=95% */
    OURO_EVO_FLAG_TERNLOG     = 1u << 2  /* Exact guardless VPTERNLOGD truth-table collapse */
};

enum OuroEvoAction {
    OURO_ACTION_KEEP       = 0u,
    OURO_ACTION_SPECIALIZE = 1u,
    OURO_ACTION_REPROFILE  = 2u,
    OURO_ACTION_LOCK_TIER1 = 3u
};

/* 8-byte compact SSA bytecode instruction */
struct OuroInsn {
    uint8_t op;
    uint8_t src0;
    uint8_t src1;
    uint8_t src2;
    int32_t imm;
};

/* Verified DAG Program (576 bytes, align 64) */
#if defined(__cplusplus)
struct alignas(64) OuroProgram {
#else
struct OuroProgram {
#endif
    struct OuroInsn insns[OURO_MAX_INSNS]; /* +0..+511  */
    uint32_t        num_insns;             /* +512 */
    uint32_t        live_col_mask;         /* +516 */
    uint64_t        prog_hash;             /* +520 */
    uint32_t        verified;              /* +528 */
    uint32_t        reserved[11];          /* +532..+575 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

/* 8-Column SoA Batch (128 bytes, align 64) */
#if defined(__cplusplus)
struct alignas(64) OuroSoABatch {
#else
struct OuroSoABatch {
#endif
    const int32_t* cols[OURO_NUM_FIELDS]; /* +0..+63  */
    int32_t*       out;                   /* +64..+71 */
    size_t         len;                   /* +72..+79 */
    uint64_t       reserved[6];           /* +80..+127 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

/* Live per-batch telemetry read/written directly by EVEX JIT kernels (64B) */
#if defined(__cplusplus)
struct alignas(64) OuroEvoStats {
#else
struct OuroEvoStats {
#endif
    uint64_t deopt_vecs;      /* +0  */
    uint64_t fast_skip_vecs;  /* +8  */
    uint64_t total_vecs;      /* +16 */
    uint64_t reserved[5];     /* +24..+63 */
#if defined(__cplusplus)
};
#else
} __attribute__((aligned(64)));
#endif

typedef void (*OuroEvoKernelFn)(const struct OuroSoABatch* batch, struct OuroEvoStats* stats);

/* Verified General Superoptimized Plan (704 bytes, align 64) */
#if defined(__cplusplus)
struct alignas(64) EvoPlan {
#else
struct EvoPlan {
#endif
    uint32_t           tier;                  /* +0  */
    uint32_t           flags;                 /* +4  */
    uint32_t           guard_col_mask;        /* +8  bitmask of guarded constant cols */
    uint32_t           sparse_pred_col_mask;  /* +12 cols referenced by sparse root predicate */
    int32_t            guard_vals[OURO_NUM_FIELDS]; /* +16..+47 speculated constant per col */
    uint32_t           sparse_pct_x100;       /* +48 */
    uint32_t           orig_live_mask;        /* +52 */
    uint32_t           opt_live_mask;         /* +56 */
    uint32_t           orig_insns;            /* +60 */
    uint32_t           opt_insns;             /* +64 */
    uint32_t           verified;              /* +68 */
    uint64_t           orig_prog_hash;        /* +72 */
    uint64_t           plan_hash;             /* +80 */
    uint32_t           ternlog_count;         /* +88  number of OP_TERNLOG ops synthesized */
    uint32_t           ternlog_ops_saved;     /* +92  total bitwise ops collapsed */
    uint8_t            ternlog_imms[8];       /* +96..+103 first 8 synthesized imm8 bytes */
    uint32_t           reserved[6];           /* +104..+127 */
    struct OuroProgram opt_prog;              /* +128..+703 */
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

struct OuroEvoCtrl;
typedef void (*OuroEvoYieldFn)(struct OuroEvoCtrl* ctrl);

#if defined(__cplusplus)
struct alignas(64) OuroEvoCtrl {
#else
struct OuroEvoCtrl {
#endif
    struct OuroFiberCtx*       host_ctx;         /* +0 */
    struct OuroFiberCtx*       sup_ctx;          /* +8 */
    OuroEvoYieldFn             yield_cb;         /* +16 */
    const struct OuroSoABatch* sample_batch;     /* +24 */
    const struct OuroProgram*  base_prog;        /* +32 */
    uint64_t                   last_deopts;      /* +40 */
    uint64_t                   last_vecs;        /* +48 */
    uint64_t                   total_evolutions; /* +56 */
    uint64_t                   total_reprofiles; /* +64 */
    uint64_t                   total_fallbacks;  /* +72 */
    uint32_t                   action;           /* +80 */
    uint32_t                   request_profile;  /* +84 */
    uint32_t                   tier1_locked;     /* +88 */
    uint32_t                   chaos_strikes;    /* +92 */
    uint32_t                   stop_requested;   /* +96 */
    uint32_t                   reserved[7];      /* +100..+127 */
    struct EvoPlan             active_plan;      /* +128..+831 */
    struct EvoPlan             candidate_plan;   /* +832..+1535 */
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

OURO_ASSERT(sizeof(struct OuroInsn) == 8, "OuroInsn == 8B");
OURO_ASSERT(sizeof(struct OuroProgram) == 576, "OuroProgram == 576B");
OURO_ASSERT(alignof(struct OuroProgram) == 64, "OuroProgram align 64");
OURO_ASSERT(offsetof(struct OuroProgram, num_insns) == 512, "prog.num_insns == 512");
OURO_ASSERT(offsetof(struct OuroProgram, prog_hash) == 520, "prog.prog_hash == 520");
OURO_ASSERT(sizeof(struct OuroSoABatch) == 128, "OuroSoABatch == 128B");
OURO_ASSERT(offsetof(struct OuroSoABatch, out) == 64, "batch.out == 64");
OURO_ASSERT(offsetof(struct OuroSoABatch, len) == 72, "batch.len == 72");
OURO_ASSERT(sizeof(struct OuroEvoStats) == 64, "OuroEvoStats == 64B");
OURO_ASSERT(offsetof(struct OuroEvoStats, deopt_vecs) == 0, "stats.deopt == 0");
OURO_ASSERT(offsetof(struct OuroEvoStats, fast_skip_vecs) == 8, "stats.skip == 8");
OURO_ASSERT(offsetof(struct OuroEvoStats, total_vecs) == 16, "stats.total == 16");
OURO_ASSERT(sizeof(struct EvoPlan) == 704, "EvoPlan == 704B");
OURO_ASSERT(alignof(struct EvoPlan) == 64, "EvoPlan align 64");
OURO_ASSERT(offsetof(struct EvoPlan, guard_vals) == 16, "plan.guard_vals == 16");
OURO_ASSERT(offsetof(struct EvoPlan, plan_hash) == 80, "plan.plan_hash == 80");
OURO_ASSERT(offsetof(struct EvoPlan, ternlog_count) == 88, "plan.ternlog_count == 88");
OURO_ASSERT(offsetof(struct EvoPlan, ternlog_ops_saved) == 92, "plan.ternlog_ops_saved == 92");
OURO_ASSERT(offsetof(struct EvoPlan, ternlog_imms) == 96, "plan.ternlog_imms == 96");
OURO_ASSERT(offsetof(struct EvoPlan, opt_prog) == 128, "plan.opt_prog == 128");
OURO_ASSERT(sizeof(struct OuroArenaStats) == 64, "OuroArenaStats == 64B");
OURO_ASSERT(sizeof(struct OuroFiberCtx) == 128, "OuroFiberCtx == 128B");
OURO_ASSERT(sizeof(struct OuroEvoCtrl) == 1536, "OuroEvoCtrl == 1536B");
OURO_ASSERT(offsetof(struct OuroEvoCtrl, active_plan) == 128, "ctrl.active_plan == 128");
OURO_ASSERT(offsetof(struct OuroEvoCtrl, candidate_plan) == 832, "ctrl.candidate_plan == 832");

#undef OURO_ASSERT

/* Exact scalar VPTERNLOGD evaluator matching Intel/AMD SDM bit convention:
 * bit ((a<<2)|(b<<1)|c) of imm8 selects the output bit for each of the 32 lanes. */
static inline int32_t ouro_eval_ternlog_i32(int32_t a, int32_t b, int32_t c, uint8_t imm8) {
    uint32_t ua = (uint32_t)a;
    uint32_t ub = (uint32_t)b;
    uint32_t uc = (uint32_t)c;
    uint32_t out = 0u;
    if (imm8 & 0x01u) out |= (~ua) & (~ub) & (~uc);
    if (imm8 & 0x02u) out |= (~ua) & (~ub) &   uc;
    if (imm8 & 0x04u) out |= (~ua) &   ub  & (~uc);
    if (imm8 & 0x08u) out |= (~ua) &   ub  &   uc;
    if (imm8 & 0x10u) out |=   ua  & (~ub) & (~uc);
    if (imm8 & 0x20u) out |=   ua  & (~ub) &   uc;
    if (imm8 & 0x40u) out |=   ua  &   ub  & (~uc);
    if (imm8 & 0x80u) out |=   ua  &   ub  &   uc;
    return (int32_t)out;
}

/* Zig 0.17.1 Lock-Free 64B Epoch Arena */
uint8_t* zig_arena_alloc64(size_t size);
uint64_t zig_arena_reset_epoch(void);
int32_t  zig_arena_stats(struct OuroArenaStats* out);
size_t   zig_arena_capacity(void);

/* Raw x86-64 System V Assembly Cooperative Fiber Switch */
void ouroboros_switch(struct OuroFiberCtx* from, const struct OuroFiberCtx* to);
void ouroboros_trampoline(void);

/* Rust 1.93.1 Bytecode Profiler, VPTERNLOGD Truth-Table Superoptimizer & Equivalence Gate */
int32_t ouro_verify_program(const struct OuroProgram* prog);
int32_t ouro_finalize_program(struct OuroProgram* prog);
int32_t ouro_eval_dag_i32(
    const struct OuroProgram* prog,
    const struct OuroSoABatch* batch,
    size_t idx,
    int32_t* out_value
);
int32_t ouro_profile_dag(
    const struct OuroProgram* prog,
    const struct OuroSoABatch* batch,
    size_t sample_count,
    struct EvoPlan* out_plan
);
int32_t ouro_superopt_dag(
    const struct OuroProgram* prog,
    struct EvoPlan* in_out_plan
);
int32_t ouro_verify_evo_plan(
    const struct OuroProgram* orig_prog,
    const struct EvoPlan* plan
);
uint32_t ouro_evo_hysteresis_check(
    struct OuroEvoCtrl* ctrl,
    uint64_t deopts,
    uint64_t vecs
);
void ouro_evo_supervisor_entry(void* arg);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO3_IR_H */
