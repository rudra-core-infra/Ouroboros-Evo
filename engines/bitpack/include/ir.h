#ifndef OUROBOROS_EVO_V2_4_IR_H
#define OUROBOROS_EVO_V2_4_IR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OURO_OK                    0
#define OURO_ERR_INVALID_ARG      (-1)
#define OURO_ERR_MMAP_FAIL        (-2)
#define OURO_ERR_SEAL_FAIL        (-3)
#define OURO_ERR_RNG_FAIL         (-4)
#define OURO_ERR_GADGET_DETECTED  (-5)
#define OURO_ERR_TOO_LARGE_CODE   (-6)
#define OURO_ERR_BAD_PLAN_HASH    (-7)
#define OURO_ERR_OVERFLOW_RISK    (-8)
#define OURO_ERR_UNSUPPORTED_W    (-9)

#define OURO_NUM_SLOTS            4
#define OURO_MAX_READERS          16
#define OURO_SLOT_SIZE            (64 * 1024)
#define OURO_GUARD_TAIL_BYTES     64

#define OURO_BP_BLOCK_ROWS        512
#define OURO_BP_LANES             16
#define OURO_BP_VECS_PER_BLOCK    32
#define OURO_Q1_NUM_GROUPS        6

/* Default TPC-H Q6 predicates (scaled: disc in integer pct 0..10, price in cents) */
#define OURO_Q6_DATE_LO           19940101
#define OURO_Q6_DATE_HI           19950101
#define OURO_Q6_DISC_LO           5
#define OURO_Q6_DISC_HI           7
#define OURO_Q6_QTY_HI            24

/* Default TPC-H Q1 predicate (l_shipdate <= 19980902, equivalent to < 19980903) */
#define OURO_Q1_DATE_HI_INCL      19980902

#define OURO_Q1_MODE_FAST_BLOCK   0u /* Safe to flush sum_charge every 512-row mini-block */
#define OURO_Q1_MODE_SAFE_SCALAR  1u /* Extreme int32 values: use exact 128-bit scalar oracle */

#if defined(__clang__) || defined(__GNUC__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("address", "undefined", "thread")))
#else
#define OURO_NO_SAN_FN
#endif

typedef struct __attribute__((aligned(64))) BPColumn {
    uint32_t* data;       /* 64B-aligned vertical packed buffer: num_blocks * bit_width * 16 u32 */
    int32_t   base_i32;   /* Frame-of-reference base value */
    uint8_t   bit_width;  /* W in 1..32 */
    uint8_t   pad0[3];
    size_t    num_rows;   /* Logical row count (unpadded) */
    size_t    num_blocks; /* ceil(num_rows / 512) */
    size_t    byte_size;  /* Allocated packed byte size (num_blocks * W * 64) */
    uint8_t   pad1[24];
} BPColumn;

typedef struct __attribute__((aligned(64))) BPColMeta {
    int32_t  base_i32;
    uint8_t  bit_width;
    uint8_t  pad[3];
    int32_t  min_val;
    int32_t  max_val;
} BPColMeta;

typedef struct __attribute__((aligned(64))) BPZoneMap {
    int32_t min_date;
    int32_t max_date;
    size_t  start_block;
    size_t  num_blocks;
} BPZoneMap;

typedef struct __attribute__((aligned(64))) BPQ6Batch {
    BPColumn date;
    BPColumn disc;
    BPColumn qty;
    BPColumn price;
    size_t   num_rows;
    size_t   num_blocks;
    uint8_t  pad[48];
} BPQ6Batch;

typedef struct __attribute__((aligned(64))) BPQ1Batch {
    BPColumn date;
    BPColumn qty;
    BPColumn price;
    BPColumn disc;
    BPColumn tax;
    BPColumn gid;
    size_t   num_rows;
    size_t   num_blocks;
    uint8_t  pad[48];
} BPQ1Batch;

typedef struct __attribute__((aligned(64))) BPQ6Params {
    int32_t date_lo;
    int32_t date_hi;      /* exclusive: date < date_hi */
    int32_t disc_lo;
    int32_t disc_hi;      /* inclusive: disc <= disc_hi */
    int32_t qty_hi;       /* exclusive: qty < qty_hi */
    uint8_t fast_skip;    /* 1 = kortestw; jz skip price unpack, 0 = branchless masked */
    uint8_t enable_zm;    /* 1 = zone-map block pruning, 0 = scan all blocks */
    uint8_t pad[42];
} BPQ6Params;

typedef struct __attribute__((aligned(64))) BPQ1Params {
    int32_t date_hi_incl; /* inclusive: date <= date_hi_incl */
    uint8_t enable_zm;
    uint8_t pad[59];
} BPQ1Params;

typedef struct __attribute__((aligned(64))) BPQ6Plan {
    BPColMeta cols[4];    /* 0=date, 1=disc, 2=qty, 3=price */
    int32_t   date_lo;
    int32_t   date_hi;
    int32_t   disc_lo;
    int32_t   disc_hi;
    int32_t   qty_hi;
    uint8_t   fast_skip;
    uint8_t   date_always_pass;
    uint8_t   always_empty;
    uint8_t   pad0;
    uint64_t  plan_hash;
    uint8_t   pad1[32];
} BPQ6Plan;

typedef struct __attribute__((aligned(64))) BPQ1Plan {
    BPColMeta cols[6];    /* 0=date, 1=qty, 2=price, 3=disc, 4=tax, 5=gid */
    int32_t   date_hi_incl;
    uint8_t   date_always_pass;
    uint8_t   always_empty;
    uint8_t   safe_mode;  /* OURO_Q1_MODE_FAST_BLOCK or OURO_Q1_MODE_SAFE_SCALAR */
    uint8_t   pad0;
    uint64_t  plan_hash;
    uint8_t   pad1[16];
} BPQ1Plan;

typedef struct __attribute__((aligned(64))) Q6Result {
    int64_t  revenue;
    uint64_t matched_rows;
    uint64_t fast_skip_vecs;
    uint64_t zm_skipped_blocks;
    uint8_t  pad[32];
} Q6Result;

typedef struct Q1Int128 {
    uint64_t lo;
    int64_t  hi;
} Q1Int128;

typedef struct __attribute__((aligned(64))) Q1Result {
    int64_t  sum_qty[OURO_Q1_NUM_GROUPS];
    int64_t  sum_base_price[OURO_Q1_NUM_GROUPS];
    int64_t  sum_disc_price[OURO_Q1_NUM_GROUPS];
    Q1Int128 sum_charge[OURO_Q1_NUM_GROUPS];
    uint64_t count[OURO_Q1_NUM_GROUPS];
    uint64_t fast_skip_vecs;
    uint64_t zm_skipped_blocks;
    uint8_t  pad[48];
} Q1Result;

/* Zig 0.17.1 freestanding vertical bit-packer & 64B-aligned slab arena */
void*   ouro_zig_alloc_64(size_t bytes);
void    ouro_zig_free_64(void* ptr, size_t bytes);
int32_t ouro_zig_bitpack_encode_i32(const int32_t* src, size_t len,
                                    int32_t base_i32, uint8_t bit_width,
                                    uint32_t* dst, size_t dst_u32_cap);
int32_t ouro_zig_bitpack_decode_i32(const uint32_t* src, size_t len,
                                    int32_t base_i32, uint8_t bit_width,
                                    int32_t* dst);
size_t  ouro_zig_bitpack_calc_bytes(size_t len, uint8_t bit_width);
void    ouro_zig_build_zonemaps(const int32_t* dates, size_t len,
                                size_t blocks_per_zm,
                                BPZoneMap* out_zms, size_t zm_cap);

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

/* Rust 1.93.1 live planner, FNV-1a plan sealer, and exact scalar oracles */
int32_t ouro_bp_plan_q6(const int32_t* dates, const int32_t* discs,
                        const int32_t* qtys, const int32_t* prices,
                        size_t len, const BPQ6Params* params,
                        BPQ6Plan* out_plan);
int32_t ouro_bp_plan_q6_from_meta(const BPColMeta cols[4],
                                  const BPQ6Params* params,
                                  BPQ6Plan* out_plan);
int32_t ouro_bp_verify_q6_plan(const BPQ6Plan* plan);

int32_t ouro_bp_plan_q1(const int32_t* dates, const int32_t* qtys,
                        const int32_t* prices, const int32_t* discs,
                        const int32_t* taxes, const int32_t* gids,
                        size_t len, const BPQ1Params* params,
                        BPQ1Plan* out_plan);
int32_t ouro_bp_plan_q1_from_meta(const BPColMeta cols[6],
                                  const BPQ1Params* params,
                                  BPQ1Plan* out_plan);
int32_t ouro_bp_verify_q1_plan(const BPQ1Plan* plan);

void    ouro_q6_oracle(const int32_t* dates, const int32_t* discs,
                       const int32_t* qtys, const int32_t* prices,
                       size_t len, const BPQ6Params* params,
                       Q6Result* out);
void    ouro_q1_oracle(const int32_t* dates, const int32_t* qtys,
                       const int32_t* prices, const int32_t* discs,
                       const int32_t* taxes, const int32_t* gids,
                       size_t len, const BPQ1Params* params,
                       Q1Result* out);

/* Rust cooperative supervisor */
struct OuroV24SupCtrl;
typedef void (*OuroV24YieldFn)(struct OuroV24SupCtrl* ctrl);

typedef struct __attribute__((aligned(64))) OuroV24SupCtrl {
    OuroFiberCtx*  host_ctx;
    OuroFiberCtx*  sup_ctx;
    OuroV24YieldFn yield_cb;
    uint8_t        request_replan;
    uint8_t        stop_requested;
    uint8_t        pad0[6];
    BPColMeta      q6_meta[4];
    BPQ6Params     q6_params;
    BPQ6Plan       active_q6_plan;
    BPQ6Plan       candidate_q6_plan;
} OuroV24SupCtrl;

void ouro_v24_supervisor_entry(void* arg);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V2_4_IR_H */
