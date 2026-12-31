#include "ir.h"
#include "arrow_c_abi.h"
#include "ouroboros_capi.h"

#include <cstring>

extern "C" {

int32_t ouro_arrow_validate_primitive(const struct ArrowArray*  array,
                                      const struct ArrowSchema* schema,
                                      const char*               expected_format,
                                      const void**              out_data,
                                      size_t*                   out_len) {
    if (!array || !schema || !expected_format || !out_data || !out_len) {
        return OURO_ERR_ARROW_NULL;
    }
    if (!schema->format || std::strcmp(schema->format, expected_format) != 0) {
        return OURO_ERR_ARROW_FORMAT;
    }
    if (array->length < 0) {
        return OURO_ERR_ARROW_LENGTH;
    }
    if (array->null_count != 0) {
        return OURO_ERR_ARROW_NULL_COUNT;
    }
    if (array->offset != 0) {
        return OURO_ERR_ARROW_OFFSET;
    }
    if (array->n_buffers < 2 || !array->buffers) {
        return OURO_ERR_ARROW_BUFFERS;
    }
    if (!array->buffers[1]) {
        return OURO_ERR_ARROW_BUFFERS;
    }
    *out_data = array->buffers[1];
    *out_len  = static_cast<size_t>(array->length);
    return OURO_OK;
}

int32_t ouro_arrow_validate_i32(const struct ArrowArray*  array,
                                const struct ArrowSchema* schema,
                                const int32_t**           out_data,
                                size_t*                   out_len) {
    const void* raw = nullptr;
    int32_t rc = ouro_arrow_validate_primitive(array, schema, "i", &raw, out_len);
    if (rc != OURO_OK) return rc;
    *out_data = static_cast<const int32_t*>(raw);
    return OURO_OK;
}

int32_t ouro_arrow_validate_u8(const struct ArrowArray*  array,
                               const struct ArrowSchema* schema,
                               const uint8_t**           out_data,
                               size_t*                   out_len) {
    const void* raw = nullptr;
    int32_t rc = ouro_arrow_validate_primitive(array, schema, "C", &raw, out_len);
    if (rc != OURO_OK) return rc;
    *out_data = static_cast<const uint8_t*>(raw);
    return OURO_OK;
}

int32_t ouro_arrow_validate_i64(const struct ArrowArray*  array,
                                const struct ArrowSchema* schema,
                                const int64_t**           out_data,
                                size_t*                   out_len) {
    const void* raw = nullptr;
    int32_t rc = ouro_arrow_validate_primitive(array, schema, "l", &raw, out_len);
    if (rc != OURO_OK) return rc;
    *out_data = static_cast<const int64_t*>(raw);
    return OURO_OK;
}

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
                      OuroQ6Out*                out) {
    if (!out) return OURO_ERR_NULL_PTR;
    const int32_t *sd = nullptr, *di = nullptr, *qt = nullptr, *pr = nullptr;
    size_t n_sd = 0, n_di = 0, n_qt = 0, n_pr = 0;

    int32_t rc = ouro_arrow_validate_i32(shipdate_arr, shipdate_sch, &sd, &n_sd);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(discount_arr, discount_sch, &di, &n_di);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(quantity_arr, quantity_sch, &qt, &n_qt);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(price_arr, price_sch, &pr, &n_pr);
    if (rc != OURO_OK) return rc;

    if (n_sd != n_di || n_sd != n_qt || n_sd != n_pr) {
        return OURO_ERR_ARROW_LENGTH;
    }

    return ouro_q6_exec(sd, di, qt, pr, n_sd,
                        date_lo, date_hi, disc_lo, disc_hi, qty_hi,
                        enable_zonemap, threads, out);
}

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
                      OuroHJOut*                out) {
    if (!out) return OURO_ERR_NULL_PTR;
    const int32_t *bk = nullptr, *pk = nullptr, *pd = nullptr, *pp = nullptr, *pc = nullptr;
    const uint8_t* bp = nullptr;
    size_t n_bk = 0, n_bp = 0, n_pk = 0, n_pd = 0, n_pp = 0, n_pc = 0;

    int32_t rc = ouro_arrow_validate_i32(build_key_arr, build_key_sch, &bk, &n_bk);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_u8(build_promo_arr, build_promo_sch, &bp, &n_bp);
    if (rc != OURO_OK) return rc;
    if (n_bk != n_bp) return OURO_ERR_ARROW_LENGTH;

    rc = ouro_arrow_validate_i32(probe_key_arr, probe_key_sch, &pk, &n_pk);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(probe_date_arr, probe_date_sch, &pd, &n_pd);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(probe_price_arr, probe_price_sch, &pp, &n_pp);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(probe_disc_arr, probe_disc_sch, &pc, &n_pc);
    if (rc != OURO_OK) return rc;

    if (n_pk != n_pd || n_pk != n_pp || n_pk != n_pc) {
        return OURO_ERR_ARROW_LENGTH;
    }

    return ouro_hj_exec(bk, bp, n_bk, pk, pd, pp, pc, n_pk,
                        date_lo, date_hi, apply_date_filter, threads, out);
}

int32_t ouro_topk_arrow(const struct ArrowArray*  keys_arr,
                        const struct ArrowSchema* keys_sch,
                        const struct ArrowArray*  payloads_arr,
                        const struct ArrowSchema* payloads_sch,
                        size_t                    k,
                        uint32_t                  threads,
                        int32_t                   use_zonemap,
                        int32_t*                  out_keys,
                        int32_t*                  out_payloads,
                        OuroTopKOut*              out_stats) {
    const int32_t *ks = nullptr, *ps = nullptr;
    size_t n_k = 0, n_p = 0;

    int32_t rc = ouro_arrow_validate_i32(keys_arr, keys_sch, &ks, &n_k);
    if (rc != OURO_OK) return rc;
    rc = ouro_arrow_validate_i32(payloads_arr, payloads_sch, &ps, &n_p);
    if (rc != OURO_OK) return rc;
    if (n_k != n_p) return OURO_ERR_ARROW_LENGTH;

    return ouro_topk_exec(ks, ps, n_k, k, threads, use_zonemap,
                          nullptr, 0, out_keys, out_payloads, out_stats);
}

} // extern "C"
