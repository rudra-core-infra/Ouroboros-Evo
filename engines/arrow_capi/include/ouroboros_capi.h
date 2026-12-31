#ifndef OUROBOROS_EVO_CAPI_H
#define OUROBOROS_EVO_CAPI_H

#include <stddef.h>
#include <stdint.h>

#include "arrow_c_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OuroQ6Out {
    int64_t  revenue;
    uint64_t matched_rows;
    uint64_t morsels_all_pass;
    uint64_t morsels_filtered;
    uint64_t morsels_pruned;
    uint64_t fast_skip_vecs;
} OuroQ6Out;

typedef struct OuroHJOut {
    int64_t  promo_rev;
    int64_t  total_rev;
    uint64_t matched_rows;
    uint64_t morsels_all_pass;
    uint64_t morsels_filtered;
    uint64_t morsels_pruned;
    uint64_t fast_skip_vecs;
    uint64_t collisions;
    uint32_t plan_mode;
    uint32_t reserved0;
} OuroHJOut;

typedef struct OuroTopKOut {
    uint64_t count;
    uint64_t morsels_total;
    uint64_t morsels_pruned;
    uint64_t skipped_vecs;
} OuroTopKOut;

/* Runtime info & error formatting */
const char* ouro_version(void);
int32_t     ouro_has_avx512f(void);
const char* ouro_err_str(int32_t code);

/* ========================================================================
 * TPC-H Q6: Fused Vectorized Filter + Aggregate (Zig ZM + AVX-512F EVEX)
 * ======================================================================== */
int32_t ouro_q6_exec(const int32_t* shipdate,
                     const int32_t* discount,
                     const int32_t* quantity,
                     const int32_t* price,
                     size_t         len,
                     int32_t        date_lo,
                     int32_t        date_hi,
                     int32_t        disc_lo,
                     int32_t        disc_hi,
                     int32_t        qty_hi,
                     int32_t        enable_zonemap,
                     uint32_t       threads,
                     OuroQ6Out*     out);

int32_t ouro_q6_arrow(const struct ArrowArray*  shipdate_arr,
                      const struct ArrowSchema* shipdate_sch,
                      const struct ArrowArray*  discount_arr,
                      const struct ArrowSchema* discount_sch,
                      const struct ArrowArray*  quantity_arr,
                      const struct ArrowSchema* quantity_sch,
                      const struct ArrowArray*  price_arr,
                      const struct ArrowSchema* price_sch,
                      int32_t                   date_lo,
                      int32_t                   date_hi,
                      int32_t                   disc_lo,
                      int32_t                   disc_hi,
                      int32_t                   qty_hi,
                      int32_t                   enable_zonemap,
                      uint32_t                  threads,
                      OuroQ6Out*                out);

/* ========================================================================
 * Adaptive Hash Join: Dense Perfect-Hash vpgatherdd vs Direct vs Radix OA
 * ======================================================================== */
int32_t ouro_hj_exec(const int32_t* build_key,
                     const uint8_t* build_promo,
                     size_t         build_len,
                     const int32_t* probe_key,
                     const int32_t* probe_date,
                     const int32_t* probe_price,
                     const int32_t* probe_disc,
                     size_t         probe_len,
                     int32_t        date_lo,
                     int32_t        date_hi,
                     int32_t        apply_date_filter,
                     uint32_t       threads,
                     OuroHJOut*     out);

int32_t ouro_hj_arrow(const struct ArrowArray*  build_key_arr,
                      const struct ArrowSchema* build_key_sch,
                      const struct ArrowArray*  build_promo_arr,
                      const struct ArrowSchema* build_promo_sch,
                      const struct ArrowArray*  probe_key_arr,
                      const struct ArrowSchema* probe_key_sch,
                      const struct ArrowArray*  probe_date_arr,
                      const struct ArrowSchema* probe_date_sch,
                      const struct ArrowArray*  probe_price_arr,
                      const struct ArrowSchema* probe_price_sch,
                      const struct ArrowArray*  probe_disc_arr,
                      const struct ArrowSchema* probe_disc_sch,
                      int32_t                   date_lo,
                      int32_t                   date_hi,
                      int32_t                   apply_date_filter,
                      uint32_t                  threads,
                      OuroHJOut*                out);

/* ========================================================================
 * Top-K: ORDER BY key DESC, payload ASC LIMIT K
 * With optional Zig per-morsel max_key Zone-Map pruning + AVX-512F JIT
 * ======================================================================== */
int32_t ouro_topk_exec(const int32_t* keys,
                       const int32_t* payloads,
                       size_t         len,
                       size_t         k,
                       uint32_t       threads,
                       int32_t        use_zonemap,
                       const int32_t* prebuilt_max_keys,
                       size_t         prebuilt_morsels,
                       int32_t*       out_keys,
                       int32_t*       out_payloads,
                       OuroTopKOut*   out_stats);

int32_t ouro_topk_arrow(const struct ArrowArray*  keys_arr,
                        const struct ArrowSchema* keys_sch,
                        const struct ArrowArray*  payloads_arr,
                        const struct ArrowSchema* payloads_sch,
                        size_t                    k,
                        uint32_t                  threads,
                        int32_t                   use_zonemap,
                        int32_t*                  out_keys,
                        int32_t*                  out_payloads,
                        OuroTopKOut*              out_stats);

/* Build reusable per-65536-row max_key zone maps via Zig */
size_t ouro_topk_build_zonemaps(const int32_t* keys,
                                size_t         len,
                                int32_t*       out_max_keys,
                                size_t         max_morsels);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_CAPI_H */
