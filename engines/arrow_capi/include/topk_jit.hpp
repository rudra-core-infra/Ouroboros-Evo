#ifndef OUROBOROS_EVO_V2_3_TOPK_JIT_HPP
#define OUROBOROS_EVO_V2_3_TOPK_JIT_HPP

#include "hj_dense_jit.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace ouro::v23 {

/*
 * Deterministic ordering for Top-K (ORDER BY key DESC, payload ASC):
 * A is strictly better than B iff (A.key > B.key) || (A.key == B.key && A.payload < B.payload).
 */
inline bool topk_better(const TopKPair& a, const TopKPair& b) {
    return (a.key > b.key) || (a.key == b.key && a.payload < b.payload);
}

/* Thread-local min-heap (root = WORST item currently in Top-K) */
struct TopKHeap {
    TopKPair* data = nullptr;
    size_t    size = 0;
    size_t    cap = 0;
    int32_t   threshold = std::numeric_limits<int32_t>::min();
    int32_t   floor_thresh = std::numeric_limits<int32_t>::min();
    int32_t   effective_threshold = std::numeric_limits<int32_t>::min();

    std::vector<TopKPair> storage;

    explicit TopKHeap(size_t k) : cap(k), storage(k) {
        data = storage.data();
    }

    void reset() {
        size = 0;
        threshold = std::numeric_limits<int32_t>::min();
        floor_thresh = std::numeric_limits<int32_t>::min();
        effective_threshold = std::numeric_limits<int32_t>::min();
    }

    void set_floor(int32_t g) {
        if (g > floor_thresh) floor_thresh = g;
        effective_threshold = (threshold > floor_thresh) ? threshold : floor_thresh;
    }

    void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) / 2;
            if (topk_better(data[idx], data[parent])) break;
            std::swap(data[idx], data[parent]);
            idx = parent;
        }
    }

    void sift_down(size_t idx) {
        while (true) {
            size_t l = idx * 2 + 1;
            size_t r = l + 1;
            size_t worst = idx;
            if (l < size && topk_better(data[worst], data[l])) worst = l;
            if (r < size && topk_better(data[worst], data[r])) worst = r;
            if (worst == idx) break;
            std::swap(data[idx], data[worst]);
            idx = worst;
        }
    }

    void push(int32_t key, int32_t payload) {
        TopKPair cand{key, payload};
        if (size < cap) {
            data[size] = cand;
            sift_up(size);
            ++size;
            if (size == cap) {
                threshold = data[0].key;
                effective_threshold = (threshold > floor_thresh) ? threshold : floor_thresh;
            }
            return;
        }
        if (topk_better(cand, data[0])) {
            data[0] = cand;
            sift_down(0);
            threshold = data[0].key;
            effective_threshold = (threshold > floor_thresh) ? threshold : floor_thresh;
        }
    }

    static void on_hit_cb(void* ctx, int32_t key, int32_t payload) {
        static_cast<TopKHeap*>(ctx)->push(key, payload);
    }
};

using TopKScanFn = void (*)(
    const int32_t* keys,
    const int32_t* payloads,
    size_t         len,
    const int32_t* threshold_ptr,
    void*          heap_ctx,
    void (*on_hit)(void*, int32_t, int32_t),
    uint64_t*      out_skipped);

/*
 * AVX-512F Dynamic Threshold-Pruning Top-K JIT Kernel
 * Fast-skip loop (vpcmpd + kortestw + jz): skips >99.9% of 16-lane vectors
 * in 2 SIMD instructions, with live threshold re-broadcast on rare hits.
 */
inline int32_t compile_topk_avx512(std::vector<uint8_t>& out_code) {
    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, 128);

    a.mov_rr64(12, 7);          // r12 = keys
    a.mov_rr64(13, 6);          // r13 = payloads
    a.mov_rr64(14, 2);          // r14 = len
    a.mov_rr64(15, 1);          // r15 = threshold_ptr
    a.mov_rr64(3,  8);          // rbx = heap_ctx
    a.store_m64(4, 0, 9);       // [rsp+0] = on_hit
    a.load_m64(0, 5, 16);       // rax = out_skipped
    a.store_m64(4, 8, 0);       // [rsp+8] = out_skipped

    a.mov_rr64(8, 14);
    a.and_ri64(8, -16);
    a.xor_rr32(10, 10);
    a.xor_rr32(11, 11);

    a.load_m32(0, 15, 0);
    a.vpbroadcastd_zr(20, 0);

    const size_t lbl_loop = a.pos();
    a.cmp_rr64(10, 8);
    const size_t jge_tail = a.jcc_rel32(0x0D);

    a.vmovdqu32_load_z(0, 12, 10, 4, 0, 0);
    a.vpcmpd_k(1, 0, 20, 5, 0); // keys >= threshold
    a.kortestw(1, 1);
    const size_t jz_skip = a.jcc_rel32(4);

    a.kmovw_rk(0, 1);
    a.store_m32(4, 24, 0);
    a.store_m64(4, 32, 10);
    a.store_m64(4, 40, 11);
    a.store_m64(4, 48, 8);

    const size_t lbl_hit = a.pos();
    a.load_m32(0, 4, 24);
    a.bsf_rr32(2, 0);
    a.btr_rr32(0, 2);
    a.store_m32(4, 24, 0);

    a.load_m64(8, 4, 32);
    a.add_rr64(8, 2);
    a.mov_rr64(7, 3);
    a.load_sib_m32(6, 12, 8, 4, 0);
    a.load_sib_m32(2, 13, 8, 4, 0);
    a.vzeroupper();
    a.call_m64(4, 0);

    a.load_m32(0, 4, 24);
    a.test_rr32(0, 0);
    const size_t jnz_hit = a.jcc_rel32(5);
    a.patch_rel32(jnz_hit, lbl_hit);

    a.load_m64(10, 4, 32);
    a.load_m64(11, 4, 40);
    a.load_m64(8,  4, 48);
    a.load_m32(0, 15, 0);
    a.vpbroadcastd_zr(20, 0);
    const size_t jmp_adv = a.jmp_rel32();

    const size_t lbl_skip = a.pos();
    a.patch_rel32(jz_skip, lbl_skip);
    a.add_ri64(11, 1);

    const size_t lbl_adv = a.pos();
    a.patch_rel32(jmp_adv, lbl_adv);
    a.add_ri64(10, 16);
    const size_t jmp_loop = a.jmp_rel32();
    a.patch_rel32(jmp_loop, lbl_loop);

    const size_t lbl_tail = a.pos();
    a.patch_rel32(jge_tail, lbl_tail);
    a.vzeroupper();
    const size_t lbl_tail_loop = a.pos();
    a.cmp_rr64(10, 14);
    const size_t jge_done = a.jcc_rel32(0x0D);
    a.load_sib_m32(6, 12, 10, 4, 0);
    a.load_m32(0, 15, 0);
    a.cmp_rr32(6, 0);
    const size_t jl_next = a.jcc_rel32(0x0C);
    a.store_m64(4, 32, 10);
    a.store_m64(4, 40, 11);
    a.mov_rr64(7, 3);
    a.load_sib_m32(2, 13, 10, 4, 0);
    a.call_m64(4, 0);
    a.load_m64(10, 4, 32);
    a.load_m64(11, 4, 40);
    a.patch_rel32(jl_next, a.pos());
    a.add_ri64(10, 1);
    const size_t jmp_t = a.jmp_rel32();
    a.patch_rel32(jmp_t, lbl_tail_loop);

    const size_t lbl_done = a.pos();
    a.patch_rel32(jge_done, lbl_done);
    a.load_m64(0, 4, 8);
    a.store_m64(0, 0, 11);

    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    out_code = std::move(a.buf);
    return OURO_OK;
}

inline void scalar_topk_scan(const int32_t* keys, const int32_t* payloads, size_t len,
                             TopKHeap& heap, uint64_t& skipped_vecs) {
    skipped_vecs = 0;
    for (size_t i = 0; i < len; ++i) {
        int32_t k = keys[i];
        if (k >= heap.effective_threshold) heap.push(k, payloads[i]);
    }
}

class TopKEngine {
public:
    RuntimeCaps caps{};
    QsbrRing<TopKScanFn> ring{};

    int32_t init() {
        caps = detect_caps();
        if (!caps.usable_avx512()) return OURO_OK;
        int32_t rc = ring.init();
        if (rc != OURO_OK) return rc;
        std::vector<uint8_t> code;
        rc = compile_topk_avx512(code);
        if (rc != OURO_OK) return rc;
        return ring.swap_in(code.data(), code.size());
    }

    bool dump_bin(const std::string& path) const {
        if (!caps.usable_avx512()) return false;
        std::ofstream f(path, std::ios::binary);
        const auto& s = ring.active_slot();
        f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
        return f.good();
    }

    OURO_NO_SAN_FN static void call_scan(TopKScanFn fn, const int32_t* k, const int32_t* p,
                                         size_t n, const int32_t* thresh, void* ctx,
                                         void (*cb)(void*, int32_t, int32_t), uint64_t* skip) {
        fn(k, p, n, thresh, ctx, cb, skip);
    }

    int32_t run(const int32_t* keys, const int32_t* payloads, size_t len,
                size_t k, size_t threads, bool use_zonemap,
                const int32_t* prebuilt_max_keys, size_t prebuilt_morsels,
                TopKPair* out_pairs, TopKStats* out_stats) const {
        if (!out_pairs || k == 0 || k > OURO_TOPK_MAX_K) return OURO_ERR_INVALID_ARG;
        if (len > 0 && (!keys || !payloads)) return OURO_ERR_NULL_PTR;
        if (len == 0) {
            if (out_stats) *out_stats = TopKStats{};
            return OURO_OK;
        }

        const size_t total_m = (len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
        std::vector<int32_t> built_zm;
        const int32_t* max_keys = nullptr;
        if (use_zonemap) {
            if (prebuilt_max_keys && prebuilt_morsels == total_m) {
                max_keys = prebuilt_max_keys;
            } else {
                built_zm.resize(total_m);
                size_t nm = zig_v23_build_topk_zonemaps(keys, len, built_zm.data(), total_m);
                if (nm == total_m) max_keys = built_zm.data();
            }
        }

        const size_t nt = (threads <= 1 || len < OURO_MORSEL_ROWS)
                              ? 1 : std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t per_t = (total_m + nt - 1) / nt;

        std::vector<TopKHeap> heaps;
        heaps.reserve(nt);
        for (size_t t = 0; t < nt; ++t) heaps.emplace_back(k);
        std::vector<uint64_t> skips(nt, 0);
        std::vector<uint64_t> pruned(nt, 0);
        std::atomic<int32_t> global_thresh{std::numeric_limits<int32_t>::min()};

        auto publish_thresh = [&](int32_t val) {
            int32_t cur = global_thresh.load(std::memory_order_relaxed);
            while (val > cur && !global_thresh.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
        };

        auto worker = [&](size_t t) {
            const size_t fm = t * per_t;
            const size_t lm = std::min(total_m, (t + 1) * per_t);
            if (fm >= lm) return;
            TopKHeap& h = heaps[t];
            const bool avx = caps.usable_avx512();
            TopKScanFn fn = avx ? ring.acquire(t) : nullptr;

            if (use_zonemap && max_keys) {
                for (size_t m = fm; m < lm; ++m) {
                    const int32_t g = global_thresh.load(std::memory_order_relaxed);
                    if (g > h.floor_thresh) h.set_floor(g);
                    // Sound strict-inequality prune: skip morsel if max_key < threshold_T
                    if (max_keys[m] < h.effective_threshold) {
                        ++pruned[t];
                        continue;
                    }
                    const size_t ms = m * OURO_MORSEL_ROWS;
                    const size_t me = std::min(len, ms + OURO_MORSEL_ROWS);
                    uint64_t mskip = 0;
                    if (avx) {
                        call_scan(fn, keys + ms, payloads + ms, me - ms,
                                  &h.effective_threshold, &h, &TopKHeap::on_hit_cb, &mskip);
                    } else {
                        scalar_topk_scan(keys + ms, payloads + ms, me - ms, h, mskip);
                    }
                    skips[t] += mskip;
                    if (h.size == h.cap && h.threshold > g) publish_thresh(h.threshold);
                }
            } else {
                const size_t s = fm * OURO_MORSEL_ROWS;
                const size_t e = std::min(len, lm * OURO_MORSEL_ROWS);
                if (avx) {
                    call_scan(fn, keys + s, payloads + s, e - s,
                              &h.effective_threshold, &h, &TopKHeap::on_hit_cb, &skips[t]);
                } else {
                    scalar_topk_scan(keys + s, payloads + s, e - s, h, skips[t]);
                }
            }
            if (avx) ring.release(t);
        };

        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> pool; pool.reserve(nt);
            for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }

        // Deterministic merge of per-thread heaps
        TopKHeap merged(k);
        uint64_t total_skip = 0, total_pruned = 0;
        for (size_t t = 0; t < nt; ++t) {
            total_skip += skips[t];
            total_pruned += pruned[t];
            for (size_t i = 0; i < heaps[t].size; ++i) {
                merged.push(heaps[t].data[i].key, heaps[t].data[i].payload);
            }
        }
        std::sort(merged.data, merged.data + merged.size, topk_better);
        std::memcpy(out_pairs, merged.data, merged.size * sizeof(TopKPair));
        if (out_stats) {
            *out_stats = TopKStats{merged.size, total_m, total_pruned, total_skip, {0,0,0,0}};
        }
        return OURO_OK;
    }
};

} // namespace ouro::v23

#endif // OUROBOROS_EVO_V2_3_TOPK_JIT_HPP
