#include "ir.h"
#include "ouroboros_capi.h"
#include "hj_dense_jit.hpp"
#include "q6_jit.hpp"
#include "topk_jit.hpp"

#include <mutex>
#include <vector>

namespace {

struct EngineState {
    std::mutex             init_mu;
    std::mutex             q6_mu;
    std::mutex             hj_mu;
    bool                   initialized = false;
    ouro::v23::HJAdaptiveEngine hj;
    ouro::v23::Q6Engine         q6;
    ouro::v23::TopKEngine       topk;
};

EngineState& state() {
    static EngineState s;
    return s;
}

int32_t ensure_init() {
    EngineState& s = state();
    std::lock_guard<std::mutex> lk(s.init_mu);
    if (s.initialized) return OURO_OK;
    int32_t rc = s.hj.init(1, 1000000, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI);
    if (rc != OURO_OK) return rc;
    rc = s.q6.init();
    if (rc != OURO_OK) return rc;
    rc = s.topk.init();
    if (rc != OURO_OK) return rc;
    s.initialized = true;
    return OURO_OK;
}

} // namespace

extern "C" {

const char* ouro_version(void) {
    return "2.3.0";
}

int32_t ouro_has_avx512f(void) {
    return ouro::v23::detect_caps().usable_avx512() ? 1 : 0;
}

const char* ouro_err_str(int32_t code) {
    switch (code) {
        case OURO_OK:                   return "OK";
        case OURO_ERR_NULL_PTR:         return "Null pointer argument";
        case OURO_ERR_INVALID_PLAN:     return "Invalid execution plan";
        case OURO_ERR_MMAP_FAIL:        return "memfd_create/mmap failure";
        case OURO_ERR_SEAL_FAIL:        return "memfd seal failure";
        case OURO_ERR_RNG_FAIL:         return "CSPRNG getrandom failure";
        case OURO_ERR_TOO_LARGE_CODE:   return "JIT code exceeds sealed slot";
        case OURO_ERR_MISALIGNED:       return "Misaligned struct pointer";
        case OURO_ERR_GADGET_DETECTED:  return "Forbidden opcode gadget detected";
        case OURO_ERR_INVALID_ARG:      return "Invalid argument value";
        case OURO_ERR_UNVERIFIED:       return "Verification gate rejected input";
        case OURO_ERR_ARROW_NULL:       return "Arrow array/schema pointer is null";
        case OURO_ERR_ARROW_FORMAT:     return "Arrow schema format mismatch";
        case OURO_ERR_ARROW_NULL_COUNT: return "Arrow array contains nulls (null_count != 0)";
        case OURO_ERR_ARROW_OFFSET:     return "Arrow array has non-zero offset";
        case OURO_ERR_ARROW_BUFFERS:    return "Arrow array missing valid data buffer";
        case OURO_ERR_ARROW_LENGTH:     return "Arrow array length invalid or mismatched";
        default:                        return "Unknown error";
    }
}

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
                     OuroQ6Out*     out) {
    if (!out) return OURO_ERR_NULL_PTR;
    *out = OuroQ6Out{};
    if (len == 0) return OURO_OK;
    if (!shipdate || !discount || !quantity || !price) return OURO_ERR_NULL_PTR;
    int32_t rc = ensure_init();
    if (rc != OURO_OK) return rc;

    Q6Batch batch{shipdate, discount, quantity, price, len, {0,0,0}};
    Q6Params params{date_lo, date_hi, disc_lo, disc_hi, qty_hi,
                    enable_zonemap ? 1u : 0u, {0,0,0,0,0}};

    std::lock_guard<std::mutex> lk(state().q6_mu);
    Q6Result r = state().q6.run(batch, params, threads == 0 ? 1u : threads);
    out->revenue          = r.revenue;
    out->matched_rows     = r.matched_rows;
    out->morsels_all_pass = r.morsels_all_pass;
    out->morsels_filtered = r.morsels_filtered;
    out->morsels_pruned   = r.morsels_pruned;
    out->fast_skip_vecs   = r.fast_skip_vecs;
    return OURO_OK;
}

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
                     OuroHJOut*     out) {
    if (!out) return OURO_ERR_NULL_PTR;
    *out = OuroHJOut{};
    if (build_len == 0 || probe_len == 0) return OURO_OK;
    if (!build_key || !build_promo || !probe_key || !probe_price || !probe_disc) return OURO_ERR_NULL_PTR;
    if (apply_date_filter && !probe_date) return OURO_ERR_NULL_PTR;

    int32_t rc = ensure_init();
    if (rc != OURO_OK) return rc;

    HJPlan plan{};
    rc = ouro_v23_plan_hj(build_key, build_len, date_lo, date_hi, apply_date_filter ? 1u : 0u, &plan);
    if (rc != OURO_OK) return rc;
    rc = ouro_v23_verify_plan(&plan);
    if (rc != OURO_OK) return rc;

    HJProbeBatch batch{probe_key, probe_date, probe_price, probe_disc, probe_len, {0,0,0}};
    std::vector<HJZoneMap> zms;
    size_t num_zms = 0;
    if (apply_date_filter && probe_date) {
        size_t total_m = (probe_len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
        zms.resize(total_m);
        num_zms = zig_v23_build_zone_maps(probe_date, probe_len, date_lo, date_hi, zms.data(), total_m);
    }

    HJResult res{};
    if (plan.mode == HJ_MODE_DENSE_PERFECT) {
        {
            std::lock_guard<std::mutex> lk(state().hj_mu);
            rc = state().hj.recompile_dense(plan.min_key, plan.span, date_lo, date_hi);
        }
        if (rc != OURO_OK) return rc;
        std::vector<uint8_t> dense(static_cast<size_t>(plan.span) + 4, 0);
        rc = zig_v23_build_dense(build_key, build_promo, build_len, plan.min_key, plan.span, dense.data());
        if (rc != OURO_OK) return rc;
        HJDenseView dv{dense.data(), plan.min_key, plan.span, plan.span + 4, 0, {0,0,0,0,0}};
        res = state().hj.run_dense(dv, batch, zms.empty() ? nullptr : zms.data(), num_zms,
                                   plan, apply_date_filter != 0, threads == 0 ? 1u : threads);
    } else if (plan.mode == HJ_MODE_DIRECT_OA) {
        ouro::v23::CompactHT ht;
        ht.allocate_for(build_len, plan.hash_mult);
        for (size_t i = 0; i < build_len; ++i) ht.insert(build_key[i], build_promo[i]);
        res = state().hj.run_direct(ht, batch, zms.empty() ? nullptr : zms.data(), num_zms,
                                    plan, apply_date_filter != 0, threads == 0 ? 1u : threads);
    } else {
        ouro::v23::RadixHT rht;
        rht.build(build_key, build_promo, build_len, plan.radix_bits == 0 ? 8u : plan.radix_bits);
        res = state().hj.run_radix(rht, batch, zms.empty() ? nullptr : zms.data(), num_zms,
                                   plan, apply_date_filter != 0, threads == 0 ? 1u : threads);
    }

    out->promo_rev        = res.promo_rev;
    out->total_rev        = res.total_rev;
    out->matched_rows     = res.matched_rows;
    out->morsels_all_pass = res.morsels_all_pass;
    out->morsels_filtered = res.morsels_filtered;
    out->morsels_pruned   = res.morsels_pruned;
    out->fast_skip_vecs   = res.fast_skip_vecs;
    out->collisions       = res.collisions;
    out->plan_mode        = plan.mode;
    out->reserved0        = 0;
    return OURO_OK;
}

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
                       OuroTopKOut*   out_stats) {
    if (k == 0 || k > OURO_TOPK_MAX_K) return OURO_ERR_INVALID_ARG;
    if (!out_keys || !out_payloads) return OURO_ERR_NULL_PTR;
    if (len > 0 && (!keys || !payloads)) return OURO_ERR_NULL_PTR;
    if (len == 0) {
        if (out_stats) *out_stats = OuroTopKOut{};
        return OURO_OK;
    }

    int32_t rc = ensure_init();
    if (rc != OURO_OK) return rc;

    std::vector<TopKPair> pairs(k);
    TopKStats st{};
    rc = state().topk.run(keys, payloads, len, k, threads == 0 ? 1u : threads,
                          use_zonemap != 0, prebuilt_max_keys, prebuilt_morsels,
                          pairs.data(), &st);
    if (rc != OURO_OK) return rc;
    for (size_t i = 0; i < st.count; ++i) {
        out_keys[i]     = pairs[i].key;
        out_payloads[i] = pairs[i].payload;
    }
    if (out_stats) {
        out_stats->count          = st.count;
        out_stats->morsels_total  = st.morsels_total;
        out_stats->morsels_pruned = st.morsels_pruned;
        out_stats->skipped_vecs   = st.skipped_vecs;
    }
    return OURO_OK;
}

size_t ouro_topk_build_zonemaps(const int32_t* keys,
                                size_t         len,
                                int32_t*       out_max_keys,
                                size_t         max_morsels) {
    return zig_v23_build_topk_zonemaps(keys, len, out_max_keys, max_morsels);
}

} // extern "C"
