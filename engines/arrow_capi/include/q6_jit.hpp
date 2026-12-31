#ifndef OUROBOROS_EVO_V2_3_Q6_JIT_HPP
#define OUROBOROS_EVO_V2_3_Q6_JIT_HPP

#include "hj_dense_jit.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ouro::v23 {

using Q6KernelFn = void (*)(
    const Q6Batch*  batch,
    const Q6Params* params,
    Q6Result*       out,
    size_t          start,
    size_t          count);

inline int32_t compile_q6_avx512(bool date_all_pass, const Q6Params& p,
                                 std::vector<uint8_t>& out_code) {
    uint32_t k_dlo = 0, k_dhi = 0, k_clo = 0, k_chi = 0, k_qhi = 0;
    if (csprng_u32(k_dlo) != OURO_OK || csprng_u32(k_dhi) != OURO_OK ||
        csprng_u32(k_clo) != OURO_OK || csprng_u32(k_chi) != OURO_OK ||
        csprng_u32(k_qhi) != OURO_OK) {
        return OURO_ERR_RNG_FAIL;
    }

    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, 128);

    // Prologue-only hoists (0 inner-loop [rdi reloads)
    a.load_m64(12, 7, 0);   // r12 = l_shipdate
    a.load_m64(10, 7, 8);   // r10 = l_discount
    a.load_m64(13, 7, 16);  // r13 = l_quantity
    a.load_m64(14, 7, 24);  // r14 = l_extendedprice
    a.mov_rr64(15, 2);      // r15 = out
    a.mov_rr64(9, 1);       // r9  = i = start
    a.add_rr64(8, 1);       // r8  = end = start + count
    a.xor_rr32(11, 11);     // r11 = matched_rows = 0
    a.xor_rr32(3, 3);       // rbx = fast_skip_vecs = 0

    a.vpxorq_z(24, 24, 24); // zmm24 = revenue accumulator (8 x int64)

    a.mov_ri32(0, static_cast<uint32_t>(p.date_lo) ^ k_dlo); a.xor_ri32(0, k_dlo); a.vpbroadcastd_zr(26, 0);
    a.mov_ri32(0, static_cast<uint32_t>(p.date_hi) ^ k_dhi); a.xor_ri32(0, k_dhi); a.vpbroadcastd_zr(27, 0);
    a.mov_ri32(0, static_cast<uint32_t>(p.disc_lo) ^ k_clo); a.xor_ri32(0, k_clo); a.vpbroadcastd_zr(28, 0);
    a.mov_ri32(0, static_cast<uint32_t>(p.disc_hi) ^ k_chi); a.xor_ri32(0, k_chi); a.vpbroadcastd_zr(29, 0);
    a.mov_ri32(0, static_cast<uint32_t>(p.qty_hi)  ^ k_qhi); a.xor_ri32(0, k_qhi); a.vpbroadcastd_zr(30, 0);

    const size_t lbl_loop = a.pos();
    a.cmp_rr64(9, 8);
    const size_t jge_done = a.jcc_rel32(0x0D);

    // Tail mask k1 (16 lanes)
    a.mov_rr64(0, 8); a.sub_rr64(0, 9); a.cmp_ri32(0, 16);
    const size_t jge_full = a.jcc_rel32(0x0D);
    a.mov_rr64(1, 0); a.mov_ri32(0, 1); a.u8(0xD3); a.u8(0xE0); a.sub_ri64(0, 1); a.kmovw_kr(1, 0);
    const size_t jmp_mask = a.jmp_rel32();
    a.patch_rel32(jge_full, a.pos());
    a.mov_ri32(0, 0xFFFFu); a.kmovw_kr(1, 0);
    a.patch_rel32(jmp_mask, a.pos());

    size_t jz_skip1 = 0;
    if (!date_all_pass) {
        a.vmovdqu32_load_z(0, 12, 9, 4, 1, 1);
        a.vpcmpd_k(4, 0, 26, 5, 1); // date >= date_lo
        a.vpcmpd_k(1, 0, 27, 1, 4); // date <  date_hi
        a.kortestw(1, 1);
        jz_skip1 = a.jcc_rel32(4);
    }

    a.vmovdqu32_load_z(1, 10, 9, 4, 1, 1); // discount
    a.vpcmpd_k(4, 1, 28, 5, 1); // disc >= disc_lo
    a.vpcmpd_k(1, 1, 29, 2, 4); // disc <= disc_hi
    a.kortestw(1, 1);
    const size_t jz_skip2 = a.jcc_rel32(4);

    a.vmovdqu32_load_z(0, 13, 9, 4, 1, 1); // quantity
    a.vpcmpd_k(1, 0, 30, 1, 1); // qty < qty_hi
    a.kortestw(1, 1);
    const size_t jz_skip3 = a.jcc_rel32(4);

    // Load price only for passing lanes
    a.vmovdqu32_load_z(2, 14, 9, 4, 1, 1);

    a.kmovw_rk(0, 1); a.popcnt_rr32(0, 0); a.add_rr64(11, 0);

    // Low 8 lanes: exact 64-bit price * discount
    a.vpmovsxdq_zy(4, 2);
    a.vpmovsxdq_zy(5, 1);
    a.vpmuldq_z(4, 4, 5);
    a.vpaddq_z(24, 24, 4, 1);

    // High 8 lanes
    a.kshiftrw(2, 1, 8);
    a.vextracti32x8_yz(2, 2, 1);
    a.vextracti32x8_yz(1, 1, 1);
    a.vpmovsxdq_zy(4, 2);
    a.vpmovsxdq_zy(5, 1);
    a.vpmuldq_z(4, 4, 5);
    a.vpaddq_z(24, 24, 4, 2);

    const size_t jmp_adv = a.jmp_rel32();

    const size_t lbl_skip = a.pos();
    if (!date_all_pass) a.patch_rel32(jz_skip1, lbl_skip);
    a.patch_rel32(jz_skip2, lbl_skip);
    a.patch_rel32(jz_skip3, lbl_skip);
    a.add_ri64(3, 1); // fast_skip_vecs++

    const size_t lbl_adv = a.pos();
    a.patch_rel32(jmp_adv, lbl_adv);
    a.add_ri64(9, 16);
    const size_t jmp_back = a.jmp_rel32();
    a.patch_rel32(jmp_back, lbl_loop);

    a.patch_rel32(jge_done, a.pos());
    a.vmovdqa64_store_rsp64(0, 24);
    a.vzeroupper();

    a.xor_rr32(0, 0);
    for (int lane = 0; lane < 8; ++lane) {
        a.load_m64(2, 4, lane * 8);
        a.add_rr64(0, 2);
    }
    a.add_m64_r(15, 0, 0);  // out->revenue
    a.add_m64_r(15, 8, 11); // out->matched_rows
    a.add_m64_r(15, 40, 3); // out->fast_skip_vecs

    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    out_code = std::move(a.buf);
    return OURO_OK;
}

inline void scalar_q6(const Q6Batch* batch, const Q6Params* p, Q6Result* out,
                      size_t start, size_t count, bool date_all_pass) {
    int64_t rev = 0;
    uint64_t matched = 0;
    const size_t end = start + count;
    for (size_t i = start; i < end; ++i) {
        if (!date_all_pass) {
            int32_t d = batch->l_shipdate[i];
            if (d < p->date_lo || d >= p->date_hi) continue;
        }
        int32_t disc = batch->l_discount[i];
        if (disc < p->disc_lo || disc > p->disc_hi) continue;
        if (batch->l_quantity[i] >= p->qty_hi) continue;
        rev += static_cast<int64_t>(batch->l_extendedprice[i]) * static_cast<int64_t>(disc);
        ++matched;
    }
    out->revenue += rev;
    out->matched_rows += matched;
}

class Q6Engine {
public:
    RuntimeCaps caps{};
    QsbrRing<Q6KernelFn> ring_allpass{};
    QsbrRing<Q6KernelFn> ring_filtered{};

    int32_t init() {
        caps = detect_caps();
        if (!caps.usable_avx512()) return OURO_OK;
        int32_t rc = ring_allpass.init(); if (rc) return rc;
        rc = ring_filtered.init(); if (rc) return rc;
        Q6Params def{OURO_Q6_DATE_LO, OURO_Q6_DATE_HI, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, 1, {0,0,0,0,0}};
        return recompile(def);
    }

    int32_t recompile(const Q6Params& p) {
        if (!caps.usable_avx512()) return OURO_OK;
        auto publish_retry = [&](bool all_pass, auto& ring) -> int32_t {
            std::vector<uint8_t> code;
            for (int attempt = 0; attempt < 8; ++attempt) {
                int32_t rc = compile_q6_avx512(all_pass, p, code);
                if (rc != OURO_OK) return rc;
                rc = ring.swap_in(code.data(), code.size());
                if (rc != OURO_ERR_GADGET_DETECTED) return rc;
            }
            return OURO_ERR_GADGET_DETECTED;
        };
        int32_t rc = publish_retry(true, ring_allpass);
        if (rc) return rc;
        return publish_retry(false, ring_filtered);
    }

    OURO_NO_SAN_FN static void call_q6(Q6KernelFn fn, const Q6Batch* b, const Q6Params* p,
                                       Q6Result* o, size_t s, size_t n) {
        fn(b, p, o, s, n);
    }

    bool dump_bin(const std::string& path) const {
        if (!caps.usable_avx512()) return false;
        std::ofstream f(path, std::ios::binary);
        const auto& s = ring_filtered.active_slot();
        f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
        return f.good();
    }

    Q6Result run(const Q6Batch& batch, const Q6Params& params, size_t threads) {
        if (batch.len == 0) return Q6Result{};
        // Recompile blinded constants if params changed from default/last
        if (caps.usable_avx512() &&
            (last_p_.date_lo != params.date_lo || last_p_.date_hi != params.date_hi ||
             last_p_.disc_lo != params.disc_lo || last_p_.disc_hi != params.disc_hi ||
             last_p_.qty_hi  != params.qty_hi)) {
            if (recompile(params) == OURO_OK) last_p_ = params;
        }
        const size_t total_m = std::max<size_t>(1, (batch.len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS);
        std::vector<HJZoneMap> zms;
        if (params.enable_zone_map) {
            zms.resize(total_m);
            zig_v23_build_zone_maps(batch.l_shipdate, batch.len, params.date_lo, params.date_hi,
                                    zms.data(), total_m);
        }

        const size_t nt = (threads <= 1 || batch.len < OURO_MORSEL_ROWS)
                              ? 1 : std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t per_t = (total_m + nt - 1) / nt;
        std::vector<Q6Result> outs(nt);
        auto worker = [&](size_t t) {
            const size_t s = t * per_t * OURO_MORSEL_ROWS;
            const size_t e = std::min(batch.len, (t + 1) * per_t * OURO_MORSEL_ROWS);
            if (s >= e) return;
            Q6Result& out = outs[t];
            const bool avx = caps.usable_avx512();
            Q6KernelFn fn_ap = avx ? ring_allpass.acquire(t) : nullptr;
            Q6KernelFn fn_fl = avx ? ring_filtered.acquire(t) : nullptr;
            const size_t fm = s / OURO_MORSEL_ROWS, lm = (e - 1) / OURO_MORSEL_ROWS;
            for (size_t m = fm; m <= lm; ++m) {
                const size_t ms = std::max(s, m * OURO_MORSEL_ROWS);
                const size_t me = std::min(e, (m + 1) * OURO_MORSEL_ROWS);
                uint32_t cls = params.enable_zone_map
                                   ? zig_v23_morsel_classify(&zms[m], params.date_lo, params.date_hi)
                                   : OURO_HJ_ZM_MIXED;
                if (cls == OURO_HJ_ZM_ALL_SKIP) {
                    ++out.morsels_pruned;
                } else if (cls == OURO_HJ_ZM_ALL_PASS) {
                    ++out.morsels_all_pass;
                    if (avx) call_q6(fn_ap, &batch, &params, &out, ms, me - ms);
                    else scalar_q6(&batch, &params, &out, ms, me - ms, true);
                } else {
                    ++out.morsels_filtered;
                    if (avx) call_q6(fn_fl, &batch, &params, &out, ms, me - ms);
                    else scalar_q6(&batch, &params, &out, ms, me - ms, false);
                }
            }
            if (avx) {
                ring_allpass.release(t);
                ring_filtered.release(t);
            }
        };
        if (nt == 1) { worker(0); return outs[0]; }
        std::vector<std::thread> pool; pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
        Q6Result tot{};
        for (const auto& o : outs) {
            tot.revenue += o.revenue;
            tot.matched_rows += o.matched_rows;
            tot.morsels_all_pass += o.morsels_all_pass;
            tot.morsels_filtered += o.morsels_filtered;
            tot.morsels_pruned += o.morsels_pruned;
            tot.fast_skip_vecs += o.fast_skip_vecs;
        }
        return tot;
    }

private:
    Q6Params last_p_{OURO_Q6_DATE_LO, OURO_Q6_DATE_HI, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, 1, {0,0,0,0,0}};
};

} // namespace ouro::v23

#endif // OUROBOROS_EVO_V2_3_Q6_JIT_HPP
