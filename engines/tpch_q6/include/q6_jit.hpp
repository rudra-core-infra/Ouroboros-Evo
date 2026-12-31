// Ouroboros-Evo v2.0 (Experiment 1 — TPC-H Q6)
// Fused AVX-512F EVEX Scan + Selectivity-Ordered Fast-Skip Filter + Exact int64_t Aggregate JIT
//
// Guarantees carried forward from Ouroboros-Evo v1.0.0:
//   - Sealed dual-mapped memfd_create (MFD_CLOEXEC | MFD_ALLOW_SEALING, seals=0x7)
//   - rwx=0, mprotect=0, CSPRNG constant blinding, F-12 rel32 gadget-free scan
//   - 0F05 / CD80 / 0F34 / 0F0B / FFE0 = 0 leaks
//   - OURO_NO_SAN_FN on raw RX entry calls (Clang 21 UBSan -fsanitize=function safe)
//   - 4-slot 64B-isolated lock-free QSBR ring + runtime CPUID+XGETBV scalar fallback
//   - ZERO materialized output buffer; pure in-register zmm int64_t accumulation + popcnt
//   - Exact 64-bit revenue via vpmuldq + vpsrlq + vpaddq (zero 32-bit overflow!)

#ifndef OUROBOROS_EVO2_Q6_JIT_HPP
#define OUROBOROS_EVO2_Q6_JIT_HPP

#include "ir.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <unistd.h>

#if defined(__clang__)
#define OURO_NO_SAN_FN __attribute__((no_sanitize("function")))
#else
#define OURO_NO_SAN_FN
#endif

#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#ifndef MFD_ALLOW_SEALING
#define MFD_ALLOW_SEALING 0x0002U
#endif
#ifndef F_ADD_SEALS
#define F_ADD_SEALS 1033
#endif
#ifndef F_GET_SEALS
#define F_GET_SEALS 1034
#endif
#ifndef F_SEAL_SEAL
#define F_SEAL_SEAL 0x0001
#endif
#ifndef F_SEAL_SHRINK
#define F_SEAL_SHRINK 0x0002
#endif
#ifndef F_SEAL_GROW
#define F_SEAL_GROW 0x0004
#endif

namespace ouro::q6 {

static constexpr uint64_t OURO_REQUIRED_SEALS =
    static_cast<uint64_t>(F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW);

inline bool contains_forbidden_pair_bytes(const uint8_t* data, size_t n) noexcept {
    if (!data || n < 2) return false;
    for (size_t i = 0; i + 1 < n; ++i) {
        const uint8_t a = data[i];
        const uint8_t b = data[i + 1];
        if ((a == 0x0F && b == 0x05) || (a == 0xCD && b == 0x80) ||
            (a == 0x0F && b == 0x34) || (a == 0x0F && b == 0x0B) ||
            (a == 0xFF && b == 0xE0)) {
            return true;
        }
    }
    return false;
}

inline bool is_rel32_gadget_free(uint8_t prev_opcode_byte, int32_t disp) noexcept {
    uint8_t win[5];
    win[0] = prev_opcode_byte;
    std::memcpy(win + 1, &disp, 4);
    return !contains_forbidden_pair_bytes(win, sizeof(win));
}

inline bool is_u32_gadget_free(uint32_t v) noexcept {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    return !contains_forbidden_pair_bytes(b, sizeof(b));
}

inline bool cpu_has_avx512f_and_popcnt() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    if ((ecx & (1u << 23)) == 0) return false; // POPCNT
    if ((ecx & (1u << 27)) == 0) return false; // OSXSAVE
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
    if (eax < 7) return false;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
    // AVX-512F (bit 16), BW (bit 30), VL (bit 31)
    return ((ebx & (1u << 16)) != 0) && ((ebx & (1u << 30)) != 0) && ((ebx & (1u << 31)) != 0);
#else
    return false;
#endif
}

inline bool random_u32(uint32_t& out) noexcept {
    uint8_t* dst = reinterpret_cast<uint8_t*>(&out);
    size_t got = 0;
    while (got < sizeof(out)) {
        const ssize_t r = ::getrandom(dst + got, sizeof(out) - got, 0);
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

inline bool draw_blinded_u32(uint32_t value, uint32_t& out_mask, uint32_t& out_masked) noexcept {
    for (uint32_t i = 0; i < OURO_MAX_BLIND_RETRY; ++i) {
        uint32_t mask = 0;
        if (!random_u32(mask)) return false;
        const uint32_t masked = value ^ mask;
        if (is_u32_gadget_free(mask) && is_u32_gadget_free(masked)) {
            out_mask = mask;
            out_masked = masked;
            return true;
        }
    }
    return false;
}

inline void run_scalar_q6(const Q6Batch* batch, const Q6Plan* plan, Q6Result* out) noexcept {
    if (!batch || !plan || !out) return;
    int64_t rev = 0;
    uint64_t cnt = 0;
    const size_t n = batch->len;
    const int32_t dlo = plan->date_lo, dhi = plan->date_hi;
    const int32_t clo = plan->disc_lo, chi = plan->disc_hi;
    const int32_t qhi = plan->qty_hi;
    for (size_t i = 0; i < n; ++i) {
        const int32_t d = batch->l_shipdate[i];
        const int32_t c = batch->l_discount[i];
        const int32_t q = batch->l_quantity[i];
        if (d >= dlo && d < dhi && c >= clo && c <= chi && q < qhi) {
            rev += static_cast<int64_t>(batch->l_extendedprice[i]) * static_cast<int64_t>(c);
            ++cnt;
        }
    }
    out->revenue = rev;
    out->match_count = cnt;
    out->skip_vecs = 0;
    out->total_vecs = static_cast<uint64_t>((n + 15u) / 16u);
    out->morsels_pruned = 0;
    out->morsels_scanned = 1;
}

class DualMappedCache {
public:
    DualMappedCache() noexcept = default;
    ~DualMappedCache() noexcept { release(); }
    DualMappedCache(const DualMappedCache&) = delete;
    DualMappedCache& operator=(const DualMappedCache&) = delete;

    int init() noexcept {
        release();
        const size_t total = static_cast<size_t>(OURO_NUM_SLOTS) * OURO_SLOT_SIZE;
        fd_ = ::memfd_create("ouro_evo2_q6", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd_ < 0) return OURO_ERR_MMAP_FAIL;
        if (::ftruncate(fd_, static_cast<off_t>(total)) != 0) { release(); return OURO_ERR_MMAP_FAIL; }
        if (::fcntl(fd_, F_ADD_SEALS, static_cast<int>(F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)) != 0) {
            release();
            return OURO_ERR_SEAL_FAIL;
        }
        const int seals = ::fcntl(fd_, F_GET_SEALS);
        if (seals < 0 || (static_cast<uint64_t>(seals) & OURO_REQUIRED_SEALS) != OURO_REQUIRED_SEALS) {
            release();
            return OURO_ERR_SEAL_FAIL;
        }
        seals_ = static_cast<uint32_t>(seals);
        rw_base_ = static_cast<uint8_t*>(::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (rw_base_ == MAP_FAILED) { rw_base_ = nullptr; release(); return OURO_ERR_MMAP_FAIL; }
        rx_base_ = static_cast<uint8_t*>(::mmap(nullptr, total, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0));
        if (rx_base_ == MAP_FAILED) { rx_base_ = nullptr; release(); return OURO_ERR_MMAP_FAIL; }
        total_bytes_ = total;
        std::memset(rw_base_, 0xCC, total_bytes_);
        return OURO_OK;
    }

    void release() noexcept {
        if (rx_base_) { ::munmap(rx_base_, total_bytes_); rx_base_ = nullptr; }
        if (rw_base_) { ::munmap(rw_base_, total_bytes_); rw_base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        total_bytes_ = 0;
        seals_ = 0;
    }

    bool ready() const noexcept { return rw_base_ && rx_base_; }
    uint32_t seals() const noexcept { return seals_; }

    int write_slot(uint32_t slot, const uint8_t* code, size_t len) noexcept {
        if (!ready() || !code) return OURO_ERR_NULL_PTR;
        if (len == 0 || len + OURO_GUARD_TAIL_BYTES > OURO_SLOT_SIZE) return OURO_ERR_TOO_LARGE_CODE;
        if (contains_forbidden_pair_bytes(code, len)) return OURO_ERR_UNVERIFIED;
        uint8_t* dst = rw_base_ + static_cast<size_t>(slot % OURO_NUM_SLOTS) * OURO_SLOT_SIZE;
        std::memcpy(dst, code, len);
        std::memset(dst + len, 0xCC, OURO_SLOT_SIZE - len);
        std::atomic_thread_fence(std::memory_order_release);
        return OURO_OK;
    }

    OuroQ6KernelFn fn_ptr(uint32_t slot) const noexcept {
        uint8_t* rx = rx_base_ + static_cast<size_t>(slot % OURO_NUM_SLOTS) * OURO_SLOT_SIZE;
        return reinterpret_cast<OuroQ6KernelFn>(rx);
    }

private:
    int fd_ = -1;
    uint8_t* rw_base_ = nullptr;
    uint8_t* rx_base_ = nullptr;
    size_t total_bytes_ = 0;
    uint32_t seals_ = 0;
};

struct alignas(64) QsbrReaderSlot {
    std::atomic<uint64_t> epoch{0};
    uint64_t pad[7]{};
};

class QsbrRegistry {
public:
    uint64_t active_epoch() const noexcept { return global_epoch_.load(std::memory_order_acquire); }

    void reader_enter(uint32_t reader_id) noexcept {
        auto& r = readers_[reader_id % OURO_MAX_READERS];
        for (;;) {
            const uint64_t e1 = global_epoch_.load(std::memory_order_seq_cst);
            r.epoch.store(e1, std::memory_order_seq_cst);
            const uint64_t e2 = global_epoch_.load(std::memory_order_seq_cst);
            if (e1 == e2) return;
        }
    }

    void reader_exit(uint32_t reader_id) noexcept {
        readers_[reader_id % OURO_MAX_READERS].epoch.store(0, std::memory_order_release);
    }

    void publish_and_wait(uint64_t new_epoch, uint32_t active_readers) noexcept {
        global_epoch_.store(new_epoch, std::memory_order_seq_cst);
        const uint32_t n = (active_readers <= static_cast<uint32_t>(OURO_MAX_READERS))
            ? active_readers : static_cast<uint32_t>(OURO_MAX_READERS);
        for (uint32_t i = 0; i < n; ++i) {
            while (readers_[i].epoch.load(std::memory_order_acquire) != 0 &&
                   readers_[i].epoch.load(std::memory_order_acquire) < new_epoch) {
                __asm__ __volatile__("pause" ::: "memory");
            }
        }
    }

private:
    std::atomic<uint64_t> global_epoch_{1};
    QsbrReaderSlot readers_[OURO_MAX_READERS]{};
};

class EvexEmitter {
public:
    struct FwdJmp { size_t disp_off; uint8_t prev_op; };

    EvexEmitter() noexcept { buf_.reserve(1024); }
    void emit_u8(uint8_t b) noexcept { if (buf_.size() < OURO_SLOT_SIZE - OURO_GUARD_TAIL_BYTES) buf_.push_back(b); else ok_ = false; }
    void emit(std::initializer_list<uint8_t> bs) noexcept { for (uint8_t b : bs) emit_u8(b); }
    void emit_u32(uint32_t v) noexcept {
        uint8_t b[4]; std::memcpy(b, &v, 4);
        for (uint8_t x : b) emit_u8(x);
    }
    size_t size() const noexcept { return buf_.size(); }
    const uint8_t* data() const noexcept { return buf_.data(); }
    bool ok() const noexcept { return ok_; }

    // EVEX prefix helper for memory operands (idx_reg encodes SIB index X bit).
    void emit_evex(uint8_t mm, uint8_t pp, uint8_t W,
                   uint32_t reg, uint32_t vreg, uint32_t rm,
                   uint8_t aaa = 0, uint8_t z = 0, uint32_t idx_reg = 0) noexcept {
        const uint8_t R  = ((reg >> 3) & 1u) ? 0u : 1u;
        const uint8_t R2 = ((reg >> 4) & 1u) ? 0u : 1u;
        const uint8_t X  = ((idx_reg >> 3) & 1u) ? 0u : 1u;
        const uint8_t B  = ((rm >> 3) & 1u) ? 0u : 1u;
        const uint8_t v4 = (~vreg) & 0x0Fu;
        const uint8_t V2 = ((vreg >> 4) & 1u) ? 0u : 1u;

        const uint8_t p0 = static_cast<uint8_t>((R << 7) | (X << 6) | (B << 5) | (R2 << 4) | (mm & 3u));
        const uint8_t p1 = static_cast<uint8_t>(((W & 1u) << 7) | (v4 << 3) | (1u << 2) | (pp & 3u));
        const uint8_t p2 = static_cast<uint8_t>(((z & 1u) << 7) | (2u << 5) | (V2 << 3) | (aaa & 7u));
        emit({0x62, p0, p1, p2});
    }

    // EVEX prefix helper for register-register operands: EVEX.X encodes inverted rm[4] (zmm16..31).
    void emit_evex_rr(uint8_t mm, uint8_t pp, uint8_t W,
                      uint32_t reg, uint32_t vreg, uint32_t rm,
                      uint8_t aaa = 0, uint8_t z = 0) noexcept {
        const uint8_t X_src = ((rm >> 4) & 1u) ? 8u : 0u;
        emit_evex(mm, pp, W, reg, vreg, rm, aaa, z, X_src);
    }

    static uint8_t modrm_rr(uint32_t reg, uint32_t rm) noexcept {
        return static_cast<uint8_t>(0xC0u | ((reg & 7u) << 3) | (rm & 7u));
    }

    // vpxorq zmm, zmm, zmm (zero 512-bit accumulator)
    void emit_vpxorq(uint32_t dst, uint32_t s1, uint32_t s2) noexcept {
        emit_evex_rr(1, 1, 1, dst, s1, s2);
        emit({0xEF, modrm_rr(dst, s2)});
    }

    // vpaddq zmm, zmm, zmm (8 x int64_t add)
    void emit_vpaddq(uint32_t dst, uint32_t s1, uint32_t s2) noexcept {
        emit_evex_rr(1, 1, 1, dst, s1, s2);
        emit({0xD4, modrm_rr(dst, s2)});
    }

    // vpmuldq zmm, zmm, zmm (signed even 32x32->64 multiply)
    void emit_vpmuldq(uint32_t dst, uint32_t s1, uint32_t s2) noexcept {
        emit_evex_rr(2, 1, 1, dst, s1, s2);
        emit({0x28, modrm_rr(dst, s2)});
    }

    // vpsrlq zmm_dst, zmm_src, imm8 (EVEX.512.66.0F.W1 73 /2 ib)
    void emit_vpsrlq_imm(uint32_t dst, uint32_t src, uint8_t imm8) noexcept {
        emit_evex_rr(1, 1, 1, 2, dst, src);
        emit({0x73, modrm_rr(2, src), imm8});
    }

    // vpbroadcastd zmm_dst, eax (reg=dst, rm=0)
    void emit_vpbroadcastd_eax(uint32_t dst) noexcept {
        emit_evex_rr(2, 1, 0, dst, 0, 0);
        emit({0x7C, modrm_rr(dst, 0)});
    }

    // CSPRNG XOR-blinded constant broadcast into zmm_dst (clobbers eax, ecx)
    bool emit_blinded_broadcast(int32_t val, uint32_t zmm_dst) noexcept {
        const uint32_t uv = static_cast<uint32_t>(val);
        uint32_t mask = 0, masked = 0;
        if (!draw_blinded_u32(uv, mask, masked)) return false;
        emit_u8(0xB8); emit_u32(masked); // mov eax, masked
        emit_u8(0xB9); emit_u32(mask);   // mov ecx, mask
        emit({0x31, 0xC8});              // xor eax, ecx
        emit_vpbroadcastd_eax(zmm_dst);
        return true;
    }

    // vmovdqu32 zmm_dst{k}{z}, [base_gpr + r9*4]
    // Handles SIB encoding cleanly for rbx(3), r12(12), r13(13, disp8=0), r14(14).
    void emit_load_col_r9x4(uint32_t z_dst, uint32_t base_gpr, uint8_t k_mask = 0, uint8_t zeroing = 0) noexcept {
        emit_evex(1, 2, 0, z_dst, 0, base_gpr, k_mask, zeroing, 9u);
        emit_u8(0x6F);
        const bool need_disp8 = ((base_gpr & 7u) == 5u);
        const uint8_t mod = need_disp8 ? 1u : 0u;
        const uint8_t modrm = static_cast<uint8_t>((mod << 6) | ((z_dst & 7u) << 3) | 4u);
        const uint8_t sib = static_cast<uint8_t>((2u << 6) | (1u << 3) | (base_gpr & 7u));
        emit({modrm, sib});
        if (need_disp8) emit_u8(0x00);
    }

    // vmovdqu64 [rsp], zmm_src (64B-aligned stack slot for epilogue horizontal sum)
    void emit_store_rsp_zmm(uint32_t z_src) noexcept {
        emit_evex(1, 2, 1, z_src, 0, 4u);
        emit({0x7F, static_cast<uint8_t>((0u << 6) | ((z_src & 7u) << 3) | 4u), 0x24});
    }

    // vpcmpd k_dst{k_mask}, z_a, z_b, imm8
    // Signed imm8: 0=EQ, 1=LT, 2=LE, 5=NLT(>=), 6=NLE(>)
    void emit_vpcmpd(uint8_t k_dst, uint32_t z_a, uint32_t z_b, uint8_t imm8, uint8_t k_mask = 0) noexcept {
        emit_evex_rr(3, 1, 0, k_dst, z_a, z_b, k_mask, 0);
        emit({0x1F, modrm_rr(k_dst, z_b), imm8});
    }

    // kortestw k1, k1
    void emit_kortestw_k1() noexcept { emit({0xC5, 0xF8, 0x98, 0xC9}); }

    // kmovw eax, k1
    void emit_kmovw_eax_k1() noexcept { emit({0xC5, 0xF8, 0x93, 0xC1}); }

    // kmovw k2, eax
    void emit_kmovw_k2_eax() noexcept { emit({0xC5, 0xF8, 0x92, 0xD0}); }

    // popcnt eax, eax
    void emit_popcnt_eax() noexcept { emit({0xF3, 0x0F, 0xB8, 0xC0}); }

    FwdJmp emit_jcc_fwd(uint8_t op2) noexcept {
        emit({0x0F, op2});
        const size_t disp_off = buf_.size();
        emit_u32(0);
        return FwdJmp{disp_off, op2};
    }

    FwdJmp emit_jmp_fwd() noexcept {
        emit_u8(0xE9);
        const size_t disp_off = buf_.size();
        emit_u32(0);
        return FwdJmp{disp_off, 0xE9};
    }

    void bind_fwd(FwdJmp j) noexcept {
        const int32_t disp = static_cast<int32_t>(buf_.size() - (j.disp_off + 4));
        if (!is_rel32_gadget_free(j.prev_op, disp)) {
            emit({0x90, 0x90, 0x90, 0x90});
            const int32_t disp2 = static_cast<int32_t>(buf_.size() - (j.disp_off + 4));
            if (!is_rel32_gadget_free(j.prev_op, disp2)) ok_ = false;
            std::memcpy(buf_.data() + j.disp_off, &disp2, 4);
            return;
        }
        std::memcpy(buf_.data() + j.disp_off, &disp, 4);
    }

    void emit_jcc_back(uint8_t op2, size_t target) noexcept {
        const int32_t disp = static_cast<int32_t>(target - (buf_.size() + 6));
        if (!is_rel32_gadget_free(op2, disp)) {
            emit({0x90, 0x90});
            const int32_t disp2 = static_cast<int32_t>(target - (buf_.size() + 6));
            if (!is_rel32_gadget_free(op2, disp2)) ok_ = false;
            emit({0x0F, op2});
            emit_u32(static_cast<uint32_t>(disp2));
            return;
        }
        emit({0x0F, op2});
        emit_u32(static_cast<uint32_t>(disp));
    }

private:
    std::vector<uint8_t> buf_;
    bool ok_ = true;
};

// Emits predicate check for pred_id (0=DATE, 1=DISC, 2=QTY)
// Uses zmm0 (date), zmm1 (disc), zmm2 (qty) and hoisted bounds zmm20..zmm24.
inline void emit_predicate_stage(EvexEmitter& e, uint8_t pred_id, bool is_first, uint8_t base_k) noexcept {
    const uint8_t km = is_first ? base_k : 1u;
    if (pred_id == OURO_PRED_DATE) {
        // rbx = l_shipdate -> zmm0; zmm20 = date_lo, zmm21 = date_hi
        e.emit_load_col_r9x4(0u, 3u, base_k, base_k ? 1u : 0u);
        e.emit_vpcmpd(1u, 0u, 20u, 5u, km); // >= date_lo
        e.emit_vpcmpd(1u, 0u, 21u, 1u, 1u); // <  date_hi
    } else if (pred_id == OURO_PRED_DISC) {
        // r12 = l_discount -> zmm1; zmm22 = disc_lo, zmm23 = disc_hi
        e.emit_load_col_r9x4(1u, 12u, base_k, base_k ? 1u : 0u);
        e.emit_vpcmpd(1u, 1u, 22u, 5u, km); // >= disc_lo
        e.emit_vpcmpd(1u, 1u, 23u, 2u, 1u); // <= disc_hi
    } else {
        // r13 = l_quantity -> zmm2; zmm24 = qty_hi
        e.emit_load_col_r9x4(2u, 13u, base_k, base_k ? 1u : 0u);
        e.emit_vpcmpd(1u, 2u, 24u, 1u, km); // <  qty_hi
    }
}

// Emits fused exact int64_t revenue accumulate:
//   zmm3 = l_extendedprice[r9..r9+15] {k1}{z}
//   zmm28 += signed64(even(zmm3)) * signed64(even(zmm1))
//   zmm29 += signed64(odd(zmm3))  * signed64(odd(zmm1))
inline void emit_fused_accumulate(EvexEmitter& e) noexcept {
    e.emit_kmovw_eax_k1();
    e.emit_popcnt_eax();
    e.emit({0x49, 0x01, 0xC2});             // add r10, rax (match_count += popcnt(k1))
    e.emit_load_col_r9x4(3u, 14u, 1u, 1u);  // vmovdqu32 zmm3{k1}{z}, [r14 + r9*4]
    e.emit_vpmuldq(4u, 3u, 1u);             // even 32x32->64
    e.emit_vpaddq(28u, 28u, 4u);            // acc0 += even
    e.emit_vpsrlq_imm(5u, 3u, 32u);         // odd prices -> low32
    e.emit_vpsrlq_imm(6u, 1u, 32u);         // odd discounts -> low32
    e.emit_vpmuldq(7u, 5u, 6u);             // odd 32x32->64
    e.emit_vpaddq(29u, 29u, 7u);            // acc1 += odd
}

inline int compile_q6_avx512(const Q6Plan& plan, EvexEmitter& e) noexcept {
    if (ouro_q6_verify_plan(&plan) != OURO_OK) return OURO_ERR_UNVERIFIED;

    // Prologue: save callee-saved GPRs + establish 64B-aligned stack scratch at [rsp]
    e.emit({0x53});                   // push rbx
    e.emit({0x55});                   // push rbp
    e.emit({0x48, 0x89, 0xE5});       // mov rbp, rsp
    e.emit({0x41, 0x54});             // push r12
    e.emit({0x41, 0x55});             // push r13
    e.emit({0x41, 0x56});             // push r14
    e.emit({0x41, 0x57});             // push r15
    e.emit({0x48, 0x83, 0xEC, 0x40}); // sub rsp, 64
    e.emit({0x48, 0x83, 0xE4, 0xC0}); // and rsp, -64

    // Hoist batch pointers & len ONCE in prologue (0 [rdi reloads in loop!)
    e.emit({0x49, 0x89, 0xF7});       // mov r15, rsi         (out_result*)
    e.emit({0x48, 0x8B, 0x1F});       // mov rbx, [rdi+0]     (l_shipdate)
    e.emit({0x4C, 0x8B, 0x67, 0x08}); // mov r12, [rdi+8]     (l_discount)
    e.emit({0x4C, 0x8B, 0x6F, 0x10}); // mov r13, [rdi+16]    (l_quantity)
    e.emit({0x4C, 0x8B, 0x77, 0x18}); // mov r14, [rdi+24]    (l_extendedprice)
    e.emit({0x4C, 0x8B, 0x47, 0x20}); // mov r8,  [rdi+32]    (len)
    e.emit({0x4D, 0x31, 0xC9});       // xor r9,  r9          (i = 0)
    e.emit({0x4D, 0x31, 0xD2});       // xor r10, r10         (match_count = 0)
    e.emit({0x4D, 0x31, 0xDB});       // xor r11, r11         (skip_vecs = 0)

    // Zero 64-bit accumulators zmm28, zmm29
    e.emit_vpxorq(28u, 28u, 28u);
    e.emit_vpxorq(29u, 29u, 29u);

    // Check len == 0
    e.emit({0x4D, 0x85, 0xC0});       // test r8, r8
    const auto j_zero = e.emit_jcc_fwd(0x84);

    // CSPRNG-blinded predicate bound broadcasts into zmm20..zmm24
    if (!e.emit_blinded_broadcast(plan.date_lo, 20u) ||
        !e.emit_blinded_broadcast(plan.date_hi, 21u) ||
        !e.emit_blinded_broadcast(plan.disc_lo, 22u) ||
        !e.emit_blinded_broadcast(plan.disc_hi, 23u) ||
        !e.emit_blinded_broadcast(plan.qty_hi,  24u)) {
        return OURO_ERR_RNG_FAIL;
    }

    // Full 16-lane vector loop check
    e.emit({0x49, 0x83, 0xF8, 0x10}); // cmp r8, 16
    const auto j_tail = e.emit_jcc_fwd(0x82); // jb .tail

    const size_t loop_top = e.size();
    EvexEmitter::FwdJmp skip_jmps[3] = {{0, 0}, {0, 0}, {0, 0}};
    uint32_t num_skips = 0;

    for (uint32_t s = 0; s < 3; ++s) {
        emit_predicate_stage(e, plan.pred_order[s], s == 0, 0u);
        if (plan.enable_fast_skip) {
            e.emit_kortestw_k1();
            skip_jmps[num_skips++] = e.emit_jcc_fwd(0x84); // jz .skip
        }
    }

    if (!plan.enable_fast_skip) {
        // Still guard against empty mask on non-skip path? No, vmovdqu32{k1}{z} handles k1==0
        // cleanly and compares the non-skip baseline directly.
        emit_fused_accumulate(e);
    } else {
        emit_fused_accumulate(e);
    }

    const auto j_next = e.emit_jmp_fwd();

    // .skip:
    if (num_skips > 0) {
        for (uint32_t k = 0; k < num_skips; ++k) e.bind_fwd(skip_jmps[k]);
        e.emit({0x49, 0xFF, 0xC3}); // inc r11 (skip_vecs++)
    }
    e.bind_fwd(j_next);

    e.emit({0x49, 0x83, 0xC1, 0x10}); // add r9, 16
    e.emit({0x49, 0x8D, 0x41, 0x10}); // lea rax, [r9+16]
    e.emit({0x4C, 0x39, 0xC0});       // cmp rax, r8
    e.emit_jcc_back(0x86, loop_top);  // jbe .loop_top

    // .tail: handle 0..15 remaining lanes with exact k2 mask
    e.bind_fwd(j_tail);
    e.emit({0x4D, 0x39, 0xC1});       // cmp r9, r8
    const auto j_done_tail = e.emit_jcc_fwd(0x83); // jae .done

    e.emit({0x4C, 0x89, 0xC1});       // mov rcx, r8
    e.emit({0x4C, 0x29, 0xC9});       // sub rcx, r9 (1..15)
    e.emit({0xB8, 0x01, 0x00, 0x00, 0x00});
    e.emit({0xD3, 0xE0});             // shl eax, cl
    e.emit({0x83, 0xE8, 0x01});       // sub eax, 1
    e.emit_kmovw_k2_eax();            // kmovw k2, eax

    for (uint32_t s = 0; s < 3; ++s) {
        emit_predicate_stage(e, plan.pred_order[s], s == 0, 2u);
    }
    e.emit_kortestw_k1();
    const auto j_tail_skip = e.emit_jcc_fwd(0x84);
    emit_fused_accumulate(e);
    const auto j_tail_done = e.emit_jmp_fwd();

    e.bind_fwd(j_tail_skip);
    e.emit({0x49, 0xFF, 0xC3});       // inc r11 (skip_vecs++)
    e.bind_fwd(j_tail_done);

    // .done: horizontal reduction of zmm28 + zmm29 via 64B-aligned [rsp]
    e.bind_fwd(j_zero);
    e.bind_fwd(j_done_tail);
    e.emit_vpaddq(28u, 28u, 29u);
    e.emit_store_rsp_zmm(28u);
    e.emit({0x48, 0x8B, 0x04, 0x24});       // mov rax, [rsp+0]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x08}); // add rax, [rsp+8]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x10}); // add rax, [rsp+16]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x18}); // add rax, [rsp+24]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x20}); // add rax, [rsp+32]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x28}); // add rax, [rsp+40]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x30}); // add rax, [rsp+48]
    e.emit({0x48, 0x03, 0x44, 0x24, 0x38}); // add rax, [rsp+56]

    // Write Q6Result fields once at end of morsel (0 memory traffic in hot loop!)
    e.emit({0x49, 0x89, 0x07});             // mov [r15+0],  rax (revenue)
    e.emit({0x4D, 0x89, 0x57, 0x08});       // mov [r15+8],  r10 (match_count)
    e.emit({0x4D, 0x89, 0x5F, 0x10});       // mov [r15+16], r11 (skip_vecs)
    e.emit({0x49, 0x8D, 0x40, 0x0F});       // lea rax, [r8+15]
    e.emit({0x48, 0xC1, 0xE8, 0x04});       // shr rax, 4
    e.emit({0x49, 0x89, 0x47, 0x18});       // mov [r15+24], rax (total_vecs)

    e.emit({0xC5, 0xF8, 0x77});             // vzeroupper
    e.emit({0x48, 0x8D, 0x65, 0xE0});       // lea rsp, [rbp-32]
    e.emit({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3});
    return e.ok() ? OURO_OK : OURO_ERR_TOO_LARGE_CODE;
}

class Q6Engine {
public:
    Q6Engine() noexcept = default;

    int init(const Q6Plan& plan, std::vector<uint8_t>* out_dump = nullptr) noexcept {
        if (ouro_q6_verify_plan(&plan) != OURO_OK) return OURO_ERR_UNVERIFIED;
        active_plan_ = plan;
        has_avx512_ = cpu_has_avx512f_and_popcnt();
        if (!has_avx512_) {
            backend_ = OURO_BACKEND_SCALAR;
            return OURO_OK;
        }
        const int rc = cache_.init();
        if (rc != OURO_OK) return rc;
        backend_ = OURO_BACKEND_AVX512;
        EvexEmitter e;
        const int crc = compile_q6_avx512(plan, e);
        if (crc != OURO_OK) return crc;
        const int wrc = cache_.write_slot(0, e.data(), e.size());
        if (wrc != OURO_OK) return wrc;
        active_slot_.store(0, std::memory_order_release);
        if (out_dump) out_dump->assign(e.data(), e.data() + e.size());
        code_size_ = e.size();
        return OURO_OK;
    }

    int swap_plan(const Q6Plan& plan, uint32_t active_readers = 1,
                  uint64_t* out_compile_ns = nullptr,
                  uint64_t* out_swap_ns = nullptr,
                  std::vector<uint8_t>* out_dump = nullptr) noexcept {
        if (ouro_q6_verify_plan(&plan) != OURO_OK) return OURO_ERR_UNVERIFIED;
        if (!has_avx512_) {
            active_plan_ = plan;
            return OURO_OK;
        }
        const uint64_t t0 = now_ns();
        EvexEmitter e;
        const int crc = compile_q6_avx512(plan, e);
        if (crc != OURO_OK) return crc;
        const uint64_t t1 = now_ns();
        const uint32_t next_slot = (active_slot_.load(std::memory_order_relaxed) + 1u) % OURO_NUM_SLOTS;
        const int wrc = cache_.write_slot(next_slot, e.data(), e.size());
        if (wrc != OURO_OK) return wrc;
        const uint64_t new_epoch = qsbr_.active_epoch() + 1u;
        active_slot_.store(next_slot, std::memory_order_release);
        qsbr_.publish_and_wait(new_epoch, active_readers);
        const uint64_t t2 = now_ns();
        active_plan_ = plan;
        code_size_ = e.size();
        if (out_compile_ns) *out_compile_ns = t1 - t0;
        if (out_swap_ns) *out_swap_ns = t2 - t1;
        if (out_dump) out_dump->assign(e.data(), e.data() + e.size());
        return OURO_OK;
    }

    OURO_NO_SAN_FN void run_batch(const Q6Batch* batch, Q6Result* out, uint32_t reader_id = 0) const noexcept {
        if (!has_avx512_) {
            run_scalar_q6(batch, &active_plan_, out);
            return;
        }
        qsbr_.reader_enter(reader_id);
        const uint32_t slot = active_slot_.load(std::memory_order_acquire);
        cache_.fn_ptr(slot)(batch, out);
        qsbr_.reader_exit(reader_id);
    }

    // Lock-free morsel-driven multi-core executor (0 mutexes, 0 false sharing, TSan-clean)
    void execute_morsels(const Q6Batch& full_batch,
                         const Q6ZoneMap* zone_maps,
                         size_t num_morsels,
                         uint32_t num_threads,
                         bool use_zone_map,
                         Q6Result& out_total) const noexcept {
        out_total = Q6Result{};
        if (full_batch.len == 0) return;
        const size_t total_morsels = (full_batch.len + OURO_MORSEL_ROWS - 1u) / OURO_MORSEL_ROWS;
        const bool zm_active = use_zone_map && active_plan_.enable_zone_map && zone_maps && num_morsels >= total_morsels;

        if (num_threads <= 1u || total_morsels <= 1u) {
            for (size_t m = 0; m < total_morsels; ++m) {
                if (zm_active && zig_q6_morsel_can_skip(&zone_maps[m],
                        active_plan_.date_lo, active_plan_.date_hi,
                        active_plan_.disc_lo, active_plan_.disc_hi,
                        active_plan_.qty_hi)) {
                    ++out_total.morsels_pruned;
                    continue;
                }
                const size_t off = m * OURO_MORSEL_ROWS;
                const size_t len = (full_batch.len - off < static_cast<size_t>(OURO_MORSEL_ROWS))
                    ? (full_batch.len - off) : static_cast<size_t>(OURO_MORSEL_ROWS);
                alignas(64) Q6Batch mb{};
                mb.l_shipdate = full_batch.l_shipdate + off;
                mb.l_discount = full_batch.l_discount + off;
                mb.l_quantity = full_batch.l_quantity + off;
                mb.l_extendedprice = full_batch.l_extendedprice + off;
                mb.len = len;
                alignas(64) Q6Result mr{};
                run_batch(&mb, &mr, 0);
                out_total.revenue += mr.revenue;
                out_total.match_count += mr.match_count;
                out_total.skip_vecs += mr.skip_vecs;
                out_total.total_vecs += mr.total_vecs;
                ++out_total.morsels_scanned;
            }
            return;
        }

        const uint32_t nt = (num_threads <= static_cast<uint32_t>(OURO_MAX_READERS))
            ? num_threads : static_cast<uint32_t>(OURO_MAX_READERS);
        std::atomic<size_t> cursor{0};
        struct alignas(64) AlignedRes { Q6Result r{}; };
        std::vector<AlignedRes> locals(nt);
        std::vector<std::thread> workers;
        workers.reserve(nt);

        for (uint32_t t = 0; t < nt; ++t) {
            workers.emplace_back([&, t]() {
                Q6Result acc{};
                for (;;) {
                    const size_t m = cursor.fetch_add(1u, std::memory_order_relaxed);
                    if (m >= total_morsels) break;
                    if (zm_active && zig_q6_morsel_can_skip(&zone_maps[m],
                            active_plan_.date_lo, active_plan_.date_hi,
                            active_plan_.disc_lo, active_plan_.disc_hi,
                            active_plan_.qty_hi)) {
                        ++acc.morsels_pruned;
                        continue;
                    }
                    const size_t off = m * OURO_MORSEL_ROWS;
                    const size_t len = (full_batch.len - off < static_cast<size_t>(OURO_MORSEL_ROWS))
                        ? (full_batch.len - off) : static_cast<size_t>(OURO_MORSEL_ROWS);
                    alignas(64) Q6Batch mb{};
                    mb.l_shipdate = full_batch.l_shipdate + off;
                    mb.l_discount = full_batch.l_discount + off;
                    mb.l_quantity = full_batch.l_quantity + off;
                    mb.l_extendedprice = full_batch.l_extendedprice + off;
                    mb.len = len;
                    alignas(64) Q6Result mr{};
                    run_batch(&mb, &mr, t);
                    acc.revenue += mr.revenue;
                    acc.match_count += mr.match_count;
                    acc.skip_vecs += mr.skip_vecs;
                    acc.total_vecs += mr.total_vecs;
                    ++acc.morsels_scanned;
                }
                locals[t].r = acc;
            });
        }
        for (auto& w : workers) w.join();
        for (uint32_t t = 0; t < nt; ++t) {
            out_total.revenue += locals[t].r.revenue;
            out_total.match_count += locals[t].r.match_count;
            out_total.skip_vecs += locals[t].r.skip_vecs;
            out_total.total_vecs += locals[t].r.total_vecs;
            out_total.morsels_pruned += locals[t].r.morsels_pruned;
            out_total.morsels_scanned += locals[t].r.morsels_scanned;
        }
    }

    uint32_t backend() const noexcept { return backend_; }
    uint32_t seals() const noexcept { return cache_.seals(); }
    size_t code_size() const noexcept { return code_size_; }
    const Q6Plan& active_plan() const noexcept { return active_plan_; }

    static uint64_t now_ns() noexcept {
        struct timespec ts{};
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }

private:
    Q6Plan active_plan_{};
    bool has_avx512_ = false;
    uint32_t backend_ = OURO_BACKEND_SCALAR;
    size_t code_size_ = 0;
    DualMappedCache cache_{};
    mutable QsbrRegistry qsbr_{};
    std::atomic<uint32_t> active_slot_{0};
};

} // namespace ouro::q6

#endif // OUROBOROS_EVO2_Q6_JIT_HPP
