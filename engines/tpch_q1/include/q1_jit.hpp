#ifndef OUROBOROS_EVO_V2_Q1_JIT_HPP
#define OUROBOROS_EVO_V2_Q1_JIT_HPP

#include "ir.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#ifndef MFD_ALLOW_SEALING
#define MFD_ALLOW_SEALING 0x0002U
#endif
#ifndef F_ADD_SEALS
#define F_ADD_SEALS 1033
#define F_GET_SEALS 1034
#define F_SEAL_SEAL 0x0001
#define F_SEAL_SHRINK 0x0002
#define F_SEAL_GROW 0x0004
#endif

namespace ouro::q1 {

using Q1KernelFn = void (*)(const Q1Batch* batch, Q1Result* out);

enum class Q1KernelMode : uint8_t {
    AllPass        = 0,
    FilteredNoSkip = 1,
    FilteredSkip   = 2
};

inline bool cpu_has_avx512f() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    const bool has_osxsave = ((ecx >> 27) & 1u) != 0;
    const bool has_avx     = ((ecx >> 28) & 1u) != 0;
    if (!has_osxsave || !has_avx) return false;
    uint32_t xlo = 0, xhi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 0xE6u) != 0xE6u) return false;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
    return ((ebx >> 16) & 1u) != 0;
#else
    return false;
#endif
}

inline int csprng_bytes(void* dst, size_t n) noexcept {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const long r = syscall(SYS_getrandom, p + got, n - got, 0);
        if (r > 0) {
            got += static_cast<size_t>(r);
            continue;
        }
        const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        if (fd < 0) return -1;
        while (got < n) {
            const ssize_t k = ::read(fd, p + got, n - got);
            if (k <= 0) { ::close(fd); return -1; }
            got += static_cast<size_t>(k);
        }
        ::close(fd);
    }
    return 0;
}

inline bool is_forbidden_pair(uint8_t a, uint8_t b) noexcept {
    return (a == 0x0F && b == 0x05) || // syscall
           (a == 0xCD && b == 0x80) || // int 0x80
           (a == 0x0F && b == 0x34) || // sysenter
           (a == 0x0F && b == 0x0B) || // ud2
           (a == 0xFF && b == 0xE0);   // jmp rax
}

inline size_t scan_gadgets(const uint8_t* code, size_t len) noexcept {
    size_t leaks = 0;
    for (size_t i = 0; i + 1 < len; ++i) {
        if (is_forbidden_pair(code[i], code[i + 1])) ++leaks;
    }
    return leaks;
}

inline bool is_rel32_gadget_free(uint8_t prev_op, int32_t disp) noexcept {
    uint8_t b[4];
    std::memcpy(b, &disp, 4);
    if (is_forbidden_pair(prev_op, b[0])) return false;
    for (int i = 0; i < 3; ++i) {
        if (is_forbidden_pair(b[i], b[i + 1])) return false;
    }
    return true;
}

inline bool draw_blinded_u32(uint32_t val, uint32_t& out_mask, uint32_t& out_masked) noexcept {
    for (int tries = 0; tries < 64; ++tries) {
        uint32_t mask = 0;
        if (csprng_bytes(&mask, sizeof(mask)) != 0) return false;
        const uint32_t masked = val ^ mask;
        if (is_rel32_gadget_free(0xB8, static_cast<int32_t>(masked)) &&
            is_rel32_gadget_free(0xB9, static_cast<int32_t>(mask))) {
            out_mask = mask;
            out_masked = masked;
            return true;
        }
    }
    return false;
}

// Sealed dual-mapped memfd_create executable cache (rwx=0, mprotect=0, seals=0x7)
class SealedDualMapCache {
public:
    SealedDualMapCache() noexcept = default;
    ~SealedDualMapCache() { destroy(); }
    SealedDualMapCache(const SealedDualMapCache&) = delete;
    SealedDualMapCache& operator=(const SealedDualMapCache&) = delete;

    int init() noexcept {
        if (rw_ != nullptr && rx_ != nullptr) return OURO_OK;
        const size_t total = static_cast<size_t>(OURO_NUM_SLOTS) * OURO_SLOT_SIZE;
        fd_ = static_cast<int>(syscall(SYS_memfd_create, "ouro_evo_v2_q1", MFD_CLOEXEC | MFD_ALLOW_SEALING));
        if (fd_ < 0) return OURO_ERR_MMAP_FAIL;
        if (::ftruncate(fd_, static_cast<off_t>(total)) != 0) { destroy(); return OURO_ERR_MMAP_FAIL; }
        const int want = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
        if (::fcntl(fd_, F_ADD_SEALS, want) != 0) { destroy(); return OURO_ERR_SEAL_FAIL; }
        seals_ = ::fcntl(fd_, F_GET_SEALS);
        if ((seals_ & want) != want) { destroy(); return OURO_ERR_SEAL_FAIL; }

        void* rw = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (rw == MAP_FAILED) { destroy(); return OURO_ERR_MMAP_FAIL; }
        void* rx = ::mmap(nullptr, total, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0);
        if (rx == MAP_FAILED) { ::munmap(rw, total); destroy(); return OURO_ERR_MMAP_FAIL; }
        rw_ = static_cast<uint8_t*>(rw);
        rx_ = static_cast<const uint8_t*>(rx);
        total_ = total;
        std::memset(rw_, 0xCC, total_);
        return OURO_OK;
    }

    int publish(uint32_t slot, const uint8_t* code, size_t len) noexcept {
        if (!rw_ || !rx_ || slot >= OURO_NUM_SLOTS) return OURO_ERR_MMAP_FAIL;
        if (len == 0 || len > OURO_SLOT_SIZE - OURO_GUARD_TAIL_BYTES) return OURO_ERR_TOO_LARGE_CODE;
        if (scan_gadgets(code, len) != 0) return OURO_ERR_GADGET_DETECTED;
        uint8_t* dst = rw_ + static_cast<size_t>(slot) * OURO_SLOT_SIZE;
        std::memcpy(dst, code, len);
        std::memset(dst + len, 0xCC, OURO_SLOT_SIZE - len);
        __builtin___clear_cache(reinterpret_cast<char*>(dst), reinterpret_cast<char*>(dst + OURO_SLOT_SIZE));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return OURO_OK;
    }

    Q1KernelFn slot_fn(uint32_t slot) const noexcept {
        if (!rx_ || slot >= OURO_NUM_SLOTS) return nullptr;
        return reinterpret_cast<Q1KernelFn>(const_cast<uint8_t*>(rx_ + static_cast<size_t>(slot) * OURO_SLOT_SIZE));
    }

    int seals() const noexcept { return seals_; }

    void destroy() noexcept {
        if (rx_ && total_) ::munmap(const_cast<uint8_t*>(rx_), total_);
        if (rw_ && total_) ::munmap(rw_, total_);
        if (fd_ >= 0) ::close(fd_);
        rx_ = nullptr; rw_ = nullptr; fd_ = -1; total_ = 0; seals_ = 0;
    }

private:
    int fd_ = -1;
    int seals_ = 0;
    uint8_t* rw_ = nullptr;
    const uint8_t* rx_ = nullptr;
    size_t total_ = 0;
};

struct alignas(64) QsbrReaderSlot {
    std::atomic<uint64_t> epoch{0};
    uint8_t pad[56]{};
};

class QsbrRing {
public:
    uint64_t reader_enter(uint32_t reader_id) noexcept {
        const uint64_t e = global_epoch_.load(std::memory_order_acquire);
        readers_[reader_id % OURO_MAX_READERS].epoch.store(e, std::memory_order_seq_cst);
        return e;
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

// Pure ISO C++20 exact signed 128-bit accumulator helpers (zero -Wpedantic warnings)
inline void add_i128_slot_parts(Q1GroupSlot& g, uint64_t lo, int64_t hi) noexcept {
    const uint64_t old_lo = g.sum_charge_lo;
    const uint64_t new_lo = old_lo + lo;
    const int64_t carry = (new_lo < old_lo) ? 1LL : 0LL;
    g.sum_charge_lo = new_lo;
    g.sum_charge_hi = g.sum_charge_hi + hi + carry;
}

inline void add_i128_slot(Q1GroupSlot& g, int64_t charge) noexcept {
    add_i128_slot_parts(g, static_cast<uint64_t>(charge), (charge < 0) ? -1LL : 0LL);
}

inline void merge_q1_results(Q1Result& dst, const Q1Result& src) noexcept {
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        dst.groups[g].count_order    += src.groups[g].count_order;
        dst.groups[g].sum_qty        += src.groups[g].sum_qty;
        dst.groups[g].sum_base_price += src.groups[g].sum_base_price;
        dst.groups[g].sum_disc_price += src.groups[g].sum_disc_price;
        add_i128_slot_parts(dst.groups[g], src.groups[g].sum_charge_lo, src.groups[g].sum_charge_hi);
    }
    dst.morsels_all_pass += src.morsels_all_pass;
    dst.morsels_filtered += src.morsels_filtered;
    dst.morsels_pruned   += src.morsels_pruned;
    dst.fast_skip_vecs   += src.fast_skip_vecs;
    dst.total_vecs       += src.total_vecs;
}

// Portable scalar fallback (exact 128-bit parity with AVX-512 JIT)
inline void eval_q1_scalar_range(const Q1Batch* batch, int32_t shipdate_hi,
                                 bool all_pass, Q1Result* out) noexcept {
    if (!batch || !out || batch->len == 0) return;
    const size_t n = batch->len;
    if (all_pass) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t gid = (static_cast<uint32_t>(batch->l_returnflag[i]) << 1) |
                                  static_cast<uint32_t>(batch->l_linestatus[i]);
            if (gid < static_cast<uint32_t>(OURO_Q1_NUM_GROUPS)) {
                const int64_t q = batch->l_quantity[i];
                const int64_t p = batch->l_extendedprice[i];
                const int64_t om_d = 100LL - static_cast<int64_t>(batch->l_discount[i]);
                const int64_t op_t = 100LL + static_cast<int64_t>(batch->l_tax[i]);
                const int64_t dp = p * om_d;
                const int64_t ch = dp * op_t;
                Q1GroupSlot& g = out->groups[gid];
                ++g.count_order;
                g.sum_qty += q;
                g.sum_base_price += p;
                g.sum_disc_price += dp;
                add_i128_slot(g, ch);
            }
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (batch->l_shipdate[i] <= shipdate_hi) {
                const uint32_t gid = (static_cast<uint32_t>(batch->l_returnflag[i]) << 1) |
                                      static_cast<uint32_t>(batch->l_linestatus[i]);
                if (gid < static_cast<uint32_t>(OURO_Q1_NUM_GROUPS)) {
                    const int64_t q = batch->l_quantity[i];
                    const int64_t p = batch->l_extendedprice[i];
                    const int64_t om_d = 100LL - static_cast<int64_t>(batch->l_discount[i]);
                    const int64_t op_t = 100LL + static_cast<int64_t>(batch->l_tax[i]);
                    const int64_t dp = p * om_d;
                    const int64_t ch = dp * op_t;
                    Q1GroupSlot& g = out->groups[gid];
                    ++g.count_order;
                    g.sum_qty += q;
                    g.sum_base_price += p;
                    g.sum_disc_price += dp;
                    add_i128_slot(g, ch);
                }
            }
        }
    }
    out->total_vecs += (n + 15u) >> 4;
}

class EvexEmitter {
public:
    struct FwdJmp { size_t disp_off; uint8_t prev_op; };

    EvexEmitter() noexcept { buf_.reserve(2048); }
    void emit_u8(uint8_t b) noexcept {
        if (buf_.size() < OURO_SLOT_SIZE - OURO_GUARD_TAIL_BYTES) buf_.push_back(b);
        else ok_ = false;
    }
    void emit(std::initializer_list<uint8_t> bs) noexcept { for (uint8_t b : bs) emit_u8(b); }
    void emit_u32(uint32_t v) noexcept {
        uint8_t b[4]; std::memcpy(b, &v, 4);
        for (uint8_t x : b) emit_u8(x);
    }
    size_t size() const noexcept { return buf_.size(); }
    const uint8_t* data() const noexcept { return buf_.data(); }
    bool ok() const noexcept { return ok_; }

    // EVEX prefix helper for memory operands (idx_reg encodes SIB index X bit)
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

    // EVEX prefix helper for register-register operands: EVEX.X encodes inverted rm[4] (zmm16..31)
    void emit_evex_rr(uint8_t mm, uint8_t pp, uint8_t W,
                      uint32_t reg, uint32_t vreg, uint32_t rm,
                      uint8_t aaa = 0, uint8_t z = 0) noexcept {
        const uint8_t X_src = ((rm >> 4) & 1u) ? 8u : 0u;
        emit_evex(mm, pp, W, reg, vreg, rm, aaa, z, X_src);
    }

    static uint8_t modrm_rr(uint32_t reg, uint32_t rm) noexcept {
        return static_cast<uint8_t>(0xC0u | ((reg & 7u) << 3) | (rm & 7u));
    }

    void emit_vpbroadcastd_eax(uint32_t dst) noexcept {
        emit_evex_rr(2, 1, 0, dst, 0, 0);
        emit({0x7C, modrm_rr(dst, 0)});
    }

    bool emit_blinded_broadcast(int32_t val, uint32_t zmm_dst) noexcept {
        uint32_t mask = 0, masked = 0;
        if (!draw_blinded_u32(static_cast<uint32_t>(val), mask, masked)) return false;
        emit_u8(0xB8); emit_u32(masked);
        emit_u8(0xB9); emit_u32(mask);
        emit({0x31, 0xC8}); // xor eax, ecx
        emit_vpbroadcastd_eax(zmm_dst);
        return true;
    }

    // vmovdqu32 zmm_dst{k}{z}, [base_gpr + r9*4]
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

    // vmovdqu64 [rsp + disp32], zmm_src (EVEX.512.F3.0F.W1 7F /r)
    void emit_store_rsp_disp(uint32_t z_src, uint32_t disp) noexcept {
        emit_evex(1, 2, 1, z_src, 0, 4u);
        emit({0x7F, static_cast<uint8_t>((2u << 6) | ((z_src & 7u) << 3) | 4u), 0x24});
        emit_u32(disp);
    }

    // vmovdqu64 zmm_dst, [rsp + disp32] (EVEX.512.F3.0F.W1 6F /r)
    void emit_load_rsp_disp(uint32_t z_dst, uint32_t disp) noexcept {
        emit_evex(1, 2, 1, z_dst, 0, 4u);
        emit({0x6F, static_cast<uint8_t>((2u << 6) | ((z_dst & 7u) << 3) | 4u), 0x24});
        emit_u32(disp);
    }

    // vpmovzxbd zmm_dst{k}{z}, [base_gpr + r9*1] (EVEX.512.66.0F38.W0 31 /r)
    void emit_load_u8_to_u32_r9(uint32_t z_dst, uint32_t base_gpr, uint8_t k_mask = 0, uint8_t zeroing = 0) noexcept {
        emit_evex(2, 1, 0, z_dst, 0, base_gpr, k_mask, zeroing, 9u);
        const uint8_t modrm = static_cast<uint8_t>(((z_dst & 7u) << 3) | 4u);
        const uint8_t sib   = static_cast<uint8_t>((0u << 6) | (1u << 3) | (base_gpr & 7u));
        emit({0x31, modrm, sib});
    }

    void emit_vpxord(uint32_t dst, uint32_t a, uint32_t b) noexcept {
        emit_evex_rr(1, 1, 0, dst, a, b);
        emit({0xEF, modrm_rr(dst, b)});
    }

    void emit_vpord(uint32_t dst, uint32_t a, uint32_t b) noexcept {
        emit_evex_rr(1, 1, 0, dst, a, b);
        emit({0xEB, modrm_rr(dst, b)});
    }

    void emit_vpslld_imm(uint32_t dst, uint32_t src, uint8_t imm8) noexcept {
        emit_evex_rr(1, 1, 0, 6u, dst, src);
        emit({0x72, modrm_rr(6u, src), imm8});
    }

    void emit_vpsllq_imm(uint32_t dst, uint32_t src, uint8_t imm8) noexcept {
        emit_evex_rr(1, 1, 1, 6u, dst, src);
        emit({0x73, modrm_rr(6u, src), imm8});
    }

    void emit_vpsraq_imm(uint32_t dst, uint32_t src, uint8_t imm8) noexcept {
        emit_evex_rr(1, 1, 1, 4u, dst, src);
        emit({0x72, modrm_rr(4u, src), imm8});
    }

    void emit_vpaddq_masked(uint32_t dst, uint32_t a, uint32_t b, uint8_t k_mask) noexcept {
        emit_evex_rr(1, 1, 1, dst, a, b, k_mask, 0);
        emit({0xD4, modrm_rr(dst, b)});
    }

    // vpcmpd k_dst{k_mask}, z_a, z_b, imm8 (2=LE)
    void emit_vpcmpd(uint8_t k_dst, uint32_t z_a, uint32_t z_b, uint8_t imm8, uint8_t k_mask = 0) noexcept {
        emit_evex_rr(3, 1, 0, k_dst, z_a, z_b, k_mask, 0);
        emit({0x1F, modrm_rr(k_dst, z_b), imm8});
    }

    // vpsubd z_dst, z_a, z_b
    void emit_vpsubd(uint32_t dst, uint32_t a, uint32_t b) noexcept {
        emit_evex_rr(1, 1, 0, dst, a, b);
        emit({0xFA, modrm_rr(dst, b)});
    }

    // vpaddd z_dst, z_a, z_b
    void emit_vpaddd(uint32_t dst, uint32_t a, uint32_t b) noexcept {
        emit_evex_rr(1, 1, 0, dst, a, b);
        emit({0xFE, modrm_rr(dst, b)});
    }

    // vpmulld z_dst, z_a, z_b (EVEX.512.66.0F38.W0 40 /r)
    void emit_vpmulld(uint32_t dst, uint32_t a, uint32_t b) noexcept {
        emit_evex_rr(2, 1, 0, dst, a, b);
        emit({0x40, modrm_rr(dst, b)});
    }

    // vpmuldq z_dst, z_a, z_b (EVEX.512.66.0F38.W1 28 /r)
    void emit_vpmuldq(uint32_t dst, uint32_t a, uint32_t b) noexcept {
        emit_evex_rr(2, 1, 1, dst, a, b);
        emit({0x28, modrm_rr(dst, b)});
    }

    // vpsrlq z_dst, z_src, imm8 (EVEX.512.66.0F.W1 73 /2 ib)
    void emit_vpsrlq_imm(uint32_t dst, uint32_t src, uint8_t imm8) noexcept {
        emit_evex_rr(1, 1, 1, 2, dst, src);
        emit({0x73, modrm_rr(2, src), imm8});
    }

    void emit_kortestw_k1() noexcept { emit({0xC5, 0xF8, 0x98, 0xC9}); }
    void emit_kmovw_esi_k1() noexcept { emit({0xC5, 0xF8, 0x93, 0xF1}); }
    void emit_kmovw_k2_eax() noexcept { emit({0xC5, 0xF8, 0x92, 0xD0}); }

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

// Emits Zero-Spill AVX-512F compute + k-mask 6-group vector reduction for one 16-lane vector.
// Register contract on entry:
//   r8=len, r9=i, r10=l_returnflag, r11=l_linestatus, r12=l_quantity, r13=l_extendedprice,
//   r14=l_discount, r15=out->groups, edi=0x5555, esi=0xAAAA,
//   [rsp+1536]=l_shipdate, [rsp+1544]=l_tax, [rsp+1552]=fast_skip_vecs,
//   zmm20=shipdate_hi, zmm21=100, zmm22..zmm27=group IDs 0..5.
//   [rsp + g*256 + {0,64,128,192}] = 8x i64 accumulators for (qty, price, dp, charge) of group g.
inline void emit_q1_vec_step(EvexEmitter& e, Q1KernelMode mode, bool is_tail) noexcept {
    const uint8_t k_load = (mode == Q1KernelMode::AllPass) ? (is_tail ? 2u : 0u) : 1u;
    const uint8_t z_load = k_load ? 1u : 0u;
    const uint8_t k_act  = (mode == Q1KernelMode::AllPass) ? (is_tail ? 2u : 0u) : 1u;

    EvexEmitter::FwdJmp j_skip{0, 0};
    bool has_skip = false;

    if (mode != Q1KernelMode::AllPass) {
        e.emit({0x48, 0x8B, 0x9C, 0x24}); e.emit_u32(1536u); // mov rbx, [rsp+1536] (l_shipdate)
        const uint8_t k_base = is_tail ? 2u : 0u;
        e.emit_load_col_r9x4(0u, 3u, k_base, k_base ? 1u : 0u);
        e.emit_vpcmpd(1u, 0u, 20u, 2u, k_base); // k1{k_base} = (date <= shipdate_hi)

        if (mode == Q1KernelMode::FilteredSkip || is_tail) {
            e.emit_kortestw_k1();
            j_skip = e.emit_jcc_fwd(0x84); // jz .skip
            has_skip = true;
        }
    }

    // Load l_quantity(z1), l_extendedprice(z2), l_discount(z3), l_tax(z4)
    e.emit_load_col_r9x4(1u, 12u, k_load, z_load);
    e.emit_load_col_r9x4(2u, 13u, k_load, z_load);
    e.emit_load_col_r9x4(3u, 14u, k_load, z_load);
    e.emit({0x48, 0x8B, 0x9C, 0x24}); e.emit_u32(1544u); // mov rbx, [rsp+1544] (l_tax)
    e.emit_load_col_r9x4(4u, 3u, k_load, z_load);

    // z5 = 100 - disc; z6 = 100 + tax; z7 = z5 * z6
    e.emit_vpsubd(5u, 21u, 3u);
    e.emit_vpaddd(6u, 21u, 4u);
    e.emit_vpmulld(7u, 5u, 6u);

    // Exact 64-bit disc_price: even->z8, odd->z9
    e.emit_vpmuldq(8u, 2u, 5u);
    e.emit_vpsrlq_imm(12u, 2u, 32u);
    e.emit_vpsrlq_imm(13u, 5u, 32u);
    e.emit_vpmuldq(9u, 12u, 13u);

    // Exact 64-bit charge: even->z10, odd->z11
    e.emit_vpmuldq(10u, 2u, 7u);
    e.emit_vpsrlq_imm(14u, 7u, 32u);
    e.emit_vpmuldq(11u, 12u, 14u);

    // Sign-extend qty(z1) & price(z2) into even/odd 64-bit lanes:
    //   qty_odd->z3, qty_even->z1; price_odd->z4, price_even->z2
    e.emit_vpsraq_imm(3u, 1u, 32u);
    e.emit_vpsllq_imm(1u, 1u, 32u);
    e.emit_vpsraq_imm(1u, 1u, 32u);

    e.emit_vpsraq_imm(4u, 2u, 32u);
    e.emit_vpsllq_imm(2u, 2u, 32u);
    e.emit_vpsraq_imm(2u, 2u, 32u);

    // Load 16x uint8 returnflag & linestatus -> gid_vec = (rf << 1) | ls in z0
    e.emit_load_u8_to_u32_r9(0u, 10u, k_load, z_load);
    e.emit_load_u8_to_u32_r9(12u, 11u, k_load, z_load);
    e.emit_vpslld_imm(0u, 0u, 1u);
    e.emit_vpord(0u, 0u, 12u);

    // Pure SIMD k-mask accumulation across the 6 TPC-H Q1 groups (zero scalar scatter!)
    for (uint32_t g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        e.emit_vpcmpd(5u, 0u, 22u + g, 0u, k_act); // vpcmpeqd k5{k_act}, z0, z_{22+g}
        e.emit({0xC5, 0xF8, 0x93, 0xC5});          // kmovw eax, k5
        e.emit({0x85, 0xC0});                      // test eax, eax
        const auto j_next_g = e.emit_jcc_fwd(0x84);// jz .next_g

        e.emit({0xF3, 0x0F, 0xB8, 0xC8});          // popcnt ecx, eax
        if (g == 0u) {
            e.emit({0x49, 0x01, 0x0F});            // add [r15], rcx
        } else {
            e.emit({0x49, 0x01, 0x8F}); e.emit_u32(g * 64u); // add [r15 + g*64], rcx
        }

        // Split 16-bit group mask into 8-bit even(k3) & odd(k4) lane masks via BMI2 pext
        e.emit({0xC4, 0xE2, 0x7A, 0xF5, 0xCF});    // pext ecx, eax, edi (0x5555)
        e.emit({0xC5, 0xF8, 0x92, 0xD9});          // kmovw k3, ecx
        e.emit({0xC4, 0xE2, 0x7A, 0xF5, 0xCE});    // pext ecx, eax, esi (0xAAAA)
        e.emit({0xC5, 0xF8, 0x92, 0xE1});          // kmovw k4, ecx

        const uint32_t base = g * 256u;
        // qty (even=z1, odd=z3)
        e.emit_load_rsp_disp(15u, base + 0u);
        e.emit_vpaddq_masked(15u, 15u, 1u, 3u);
        e.emit_vpaddq_masked(15u, 15u, 3u, 4u);
        e.emit_store_rsp_disp(15u, base + 0u);
        // price (even=z2, odd=z4)
        e.emit_load_rsp_disp(15u, base + 64u);
        e.emit_vpaddq_masked(15u, 15u, 2u, 3u);
        e.emit_vpaddq_masked(15u, 15u, 4u, 4u);
        e.emit_store_rsp_disp(15u, base + 64u);
        // disc_price (even=z8, odd=z9)
        e.emit_load_rsp_disp(15u, base + 128u);
        e.emit_vpaddq_masked(15u, 15u, 8u, 3u);
        e.emit_vpaddq_masked(15u, 15u, 9u, 4u);
        e.emit_store_rsp_disp(15u, base + 128u);
        // charge (even=z10, odd=z11)
        e.emit_load_rsp_disp(15u, base + 192u);
        e.emit_vpaddq_masked(15u, 15u, 10u, 3u);
        e.emit_vpaddq_masked(15u, 15u, 11u, 4u);
        e.emit_store_rsp_disp(15u, base + 192u);

        e.bind_fwd(j_next_g);
    }

    if (has_skip) {
        const auto j_after_vec = e.emit_jmp_fwd();
        e.bind_fwd(j_skip);
        e.emit({0x48, 0xFF, 0x84, 0x24}); e.emit_u32(1552u); // inc qword ptr [rsp+1552]
        e.bind_fwd(j_after_vec);
    }
}

inline int compile_q1_avx512(const Q1Plan& plan, Q1KernelMode mode, EvexEmitter& e) noexcept {
    if (ouro_q1_verify_plan(&plan) != OURO_OK) return OURO_ERR_UNVERIFIED;

    // Prologue: save callee-saved GPRs and align rsp to 64B boundary (1664B frame)
    e.emit({0x53});                               // push rbx
    e.emit({0x55});                               // push rbp
    e.emit({0x48, 0x89, 0xE5});                   // mov rbp, rsp
    e.emit({0x41, 0x54});                         // push r12
    e.emit({0x41, 0x55});                         // push r13
    e.emit({0x41, 0x56});                         // push r14
    e.emit({0x41, 0x57});                         // push r15
    e.emit({0x48, 0x81, 0xEC}); e.emit_u32(1664u);// sub rsp, 1664
    e.emit({0x48, 0x83, 0xE4, 0xC0});             // and rsp, -64

    // Hoist ALL batch pointers & len ONCE in prologue (0 [rdi reloads in loop!)
    e.emit({0x49, 0x89, 0xF7});                   // mov r15, rsi         (out*)
    e.emit({0x48, 0x8B, 0x07});                   // mov rax, [rdi+0]     (l_shipdate)
    e.emit({0x48, 0x89, 0x84, 0x24}); e.emit_u32(1536u);
    e.emit({0x4C, 0x8B, 0x57, 0x08});             // mov r10, [rdi+8]     (l_returnflag)
    e.emit({0x4C, 0x8B, 0x5F, 0x10});             // mov r11, [rdi+16]    (l_linestatus)
    e.emit({0x4C, 0x8B, 0x67, 0x18});             // mov r12, [rdi+24]    (l_quantity)
    e.emit({0x4C, 0x8B, 0x6F, 0x20});             // mov r13, [rdi+32]    (l_extendedprice)
    e.emit({0x4C, 0x8B, 0x77, 0x28});             // mov r14, [rdi+40]    (l_discount)
    e.emit({0x48, 0x8B, 0x47, 0x30});             // mov rax, [rdi+48]    (l_tax)
    e.emit({0x48, 0x89, 0x84, 0x24}); e.emit_u32(1544u);
    e.emit({0x4C, 0x8B, 0x47, 0x38});             // mov r8,  [rdi+56]    (len)

    e.emit({0x48, 0xC7, 0x84, 0x24}); e.emit_u32(1552u); e.emit_u32(0u); // fast_skip_vecs = 0
    e.emit({0x4D, 0x31, 0xC9});                   // xor r9, r9           (i = 0)

    e.emit({0x4D, 0x85, 0xC0});                   // test r8, r8
    const auto j_zero = e.emit_jcc_fwd(0x84);

    // Zero the 6x4 = 24 L1-hot ZMM accumulators [rsp+0..1535]
    e.emit_vpxord(0u, 0u, 0u);
    for (uint32_t off = 0; off < 1536u; off += 64u) {
        e.emit_store_rsp_disp(0u, off);
    }

    // CSPRNG-blinded predicate bound, constant 100, and group IDs 0..5 in zmm22..zmm27
    if (mode != Q1KernelMode::AllPass) {
        if (!e.emit_blinded_broadcast(plan.shipdate_hi, 20u)) return OURO_ERR_RNG_FAIL;
    }
    if (!e.emit_blinded_broadcast(100, 21u)) return OURO_ERR_RNG_FAIL;
    for (uint32_t g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        e.emit_u8(0xB8); e.emit_u32(g);           // mov eax, g
        e.emit_vpbroadcastd_eax(22u + g);
    }

    // Hoist BMI2 pext lane masks into rdi / rsi (free after prologue!)
    e.emit({0xBF, 0x55, 0x55, 0x00, 0x00});       // mov edi, 0x5555
    e.emit({0xBE, 0xAA, 0xAA, 0x00, 0x00});       // mov esi, 0xAAAA

    // Full 16-lane vector loop
    e.emit({0x49, 0x83, 0xF8, 0x10});             // cmp r8, 16
    const auto j_tail = e.emit_jcc_fwd(0x82);     // jb .tail

    const size_t loop_top = e.size();
    emit_q1_vec_step(e, mode, false);
    e.emit({0x49, 0x83, 0xC1, 0x10});             // add r9, 16
    e.emit({0x49, 0x8D, 0x41, 0x10});             // lea rax, [r9+16]
    e.emit({0x4C, 0x39, 0xC0});                   // cmp rax, r8
    e.emit_jcc_back(0x86, loop_top);              // jbe .loop_top

    // Masked tail (0..15 remaining rows)
    e.bind_fwd(j_tail);
    e.emit({0x4D, 0x39, 0xC1});                   // cmp r9, r8
    const auto j_done_tail = e.emit_jcc_fwd(0x83);// jae .reduce

    e.emit({0x4C, 0x89, 0xC1});                   // mov rcx, r8
    e.emit({0x4C, 0x29, 0xC9});                   // sub rcx, r9 (1..15)
    e.emit({0xB8, 0x01, 0x00, 0x00, 0x00});       // mov eax, 1
    e.emit({0xD3, 0xE0});                         // shl eax, cl
    e.emit({0x83, 0xE8, 0x01});                   // sub eax, 1
    e.emit_kmovw_k2_eax();                        // kmovw k2, eax
    emit_q1_vec_step(e, mode, true);

    // Epilogue horizontal reduction: reduce 6x4x8 i64 lanes into exact Q1GroupSlot (128-bit sum_charge)
    e.bind_fwd(j_done_tail);
    e.emit({0x48, 0x89, 0xE6});                   // mov rsi, rsp       (src ptr)
    e.emit({0x4C, 0x89, 0xFF});                   // mov rdi, r15       (dst Q1GroupSlot*)
    e.emit({0xB9, 0x06, 0x00, 0x00, 0x00});       // mov ecx, 6         (group counter)

    const size_t red_top = e.size();
    // Sum 8 lanes for qty(+0 -> +8), price(+64 -> +16), dp(+128 -> +24)
    for (uint32_t m = 0; m < 3u; ++m) {
        const uint32_t src_base = m * 64u;
        const uint8_t  dst_off  = static_cast<uint8_t>(8u + m * 8u);
        e.emit({0x48, 0x8B, 0x86}); e.emit_u32(src_base); // mov rax, [rsi + src_base]
        for (uint32_t j = 1; j < 8u; ++j) {
            e.emit({0x48, 0x03, 0x86}); e.emit_u32(src_base + j * 8u); // add rax, [rsi + src_base + j*8]
        }
        e.emit({0x48, 0x01, 0x47, dst_off});      // add [rdi + dst_off], rax
    }
    // Exact 128-bit signed sum_charge from 8 lanes at [rsi + 192..248] -> [rdi+32] (lo) & [rdi+40] (hi)
    for (uint32_t j = 0; j < 8u; ++j) {
        e.emit({0x48, 0x8B, 0x86}); e.emit_u32(192u + j * 8u); // mov rax, [rsi + 192 + j*8]
        e.emit({0x48, 0x99});                                  // cqo
        e.emit({0x48, 0x01, 0x47, 0x20});                      // add [rdi+32], rax
        e.emit({0x48, 0x11, 0x57, 0x28});                      // adc [rdi+40], rdx
    }
    e.emit({0x48, 0x81, 0xC6}); e.emit_u32(256u); // add rsi, 256
    e.emit({0x48, 0x83, 0xC7, 0x40});             // add rdi, 64
    e.emit({0xFF, 0xC9});                         // dec ecx
    e.emit_jcc_back(0x85, red_top);               // jnz .red_top

    e.bind_fwd(j_zero);

    // Update fast_skip_vecs (offset 408) & total_vecs (offset 416) in Q1Result
    e.emit({0x48, 0x8B, 0x84, 0x24}); e.emit_u32(1552u);
    e.emit({0x49, 0x01, 0x87}); e.emit_u32(408u); // add [r15+408], rax
    e.emit({0x49, 0x8D, 0x40, 0x0F});             // lea rax, [r8+15]
    e.emit({0x48, 0xC1, 0xE8, 0x04});             // shr rax, 4
    e.emit({0x49, 0x01, 0x87}); e.emit_u32(416u); // add [r15+416], rax

    e.emit({0xC5, 0xF8, 0x77});                   // vzeroupper
    e.emit({0x48, 0x8D, 0x65, 0xE0});             // lea rsp, [rbp-32]
    e.emit({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3});
    return e.ok() ? OURO_OK : OURO_ERR_TOO_LARGE_CODE;
}

class Q1Engine {
public:
    Q1Engine() noexcept = default;

    int init(const Q1Plan& plan,
             std::vector<uint8_t>* dump_allpass = nullptr,
             std::vector<uint8_t>* dump_filtered = nullptr,
             std::vector<uint8_t>* dump_filtered_skip = nullptr) noexcept {
        if (ouro_q1_verify_plan(&plan) != OURO_OK) return OURO_ERR_UNVERIFIED;
        active_plan_ = plan;
        has_avx512_ = cpu_has_avx512f();
        if (!has_avx512_) {
            backend_ = OURO_BACKEND_SCALAR;
            return OURO_OK;
        }
        const int rc = cache_.init();
        if (rc != OURO_OK) return rc;
        backend_ = OURO_BACKEND_AVX512;

        // Publish AllPass (slot 0) and Filtered (slot 1; respects adaptive skip policy)
        EvexEmitter e0, e1, e2;
        if (compile_q1_avx512(plan, Q1KernelMode::AllPass, e0) != OURO_OK) return OURO_ERR_TOO_LARGE_CODE;
        if (compile_q1_avx512(plan, Q1KernelMode::FilteredNoSkip, e1) != OURO_OK) return OURO_ERR_TOO_LARGE_CODE;
        if (compile_q1_avx512(plan, Q1KernelMode::FilteredSkip, e2) != OURO_OK) return OURO_ERR_TOO_LARGE_CODE;

        if (cache_.publish(0, e0.data(), e0.size()) != OURO_OK) return OURO_ERR_GADGET_DETECTED;
        if (cache_.publish(1, e1.data(), e1.size()) != OURO_OK) return OURO_ERR_GADGET_DETECTED;
        if (cache_.publish(2, e2.data(), e2.size()) != OURO_OK) return OURO_ERR_GADGET_DETECTED;

        allpass_bytes_  = e0.size();
        filtered_bytes_ = plan.enable_fast_skip ? e2.size() : e1.size();
        if (dump_allpass) dump_allpass->assign(e0.data(), e0.data() + e0.size());
        if (dump_filtered) dump_filtered->assign(e1.data(), e1.data() + e1.size());
        if (dump_filtered_skip) dump_filtered_skip->assign(e2.data(), e2.data() + e2.size());

        allpass_fn_.store(cache_.slot_fn(0), std::memory_order_release);
        filtered_fn_.store(cache_.slot_fn(plan.enable_fast_skip ? 2u : 1u), std::memory_order_release);
        epoch_.store(1, std::memory_order_release);
        return OURO_OK;
    }

    int hot_swap(const Q1Plan& next_plan, uint32_t active_readers = OURO_MAX_READERS) noexcept {
        if (ouro_q1_verify_plan(&next_plan) != OURO_OK) return OURO_ERR_UNVERIFIED;
        if (!has_avx512_) {
            active_plan_ = next_plan;
            return OURO_OK;
        }
        const uint64_t next_ep = epoch_.load(std::memory_order_relaxed) + 1;
        const uint32_t slot = (next_ep & 1u) ? 1u : 3u;
        const Q1KernelMode fmode = next_plan.enable_fast_skip ? Q1KernelMode::FilteredSkip : Q1KernelMode::FilteredNoSkip;
        EvexEmitter ef;
        if (compile_q1_avx512(next_plan, fmode, ef) != OURO_OK) return OURO_ERR_TOO_LARGE_CODE;
        if (cache_.publish(slot, ef.data(), ef.size()) != OURO_OK) return OURO_ERR_GADGET_DETECTED;
        filtered_fn_.store(cache_.slot_fn(slot), std::memory_order_release);
        epoch_.store(next_ep, std::memory_order_release);
        qsbr_.publish_and_wait(next_ep, active_readers);
        active_plan_ = next_plan;
        return OURO_OK;
    }

    OURO_NO_SAN_FN void run_morsel(const Q1Batch* batch, bool all_pass,
                                   Q1Result* out, uint32_t reader_id = 0) const noexcept {
        if (!batch || !out || batch->len == 0) return;
        if (backend_ == OURO_BACKEND_SCALAR) {
            eval_q1_scalar_range(batch, active_plan_.shipdate_hi, all_pass, out);
            if (all_pass) ++out->morsels_all_pass;
            else ++out->morsels_filtered;
            return;
        }
        qsbr_.reader_enter(reader_id);
        Q1KernelFn fn = all_pass
            ? allpass_fn_.load(std::memory_order_acquire)
            : filtered_fn_.load(std::memory_order_acquire);
        fn(batch, out);
        qsbr_.reader_exit(reader_id);
        if (all_pass) ++out->morsels_all_pass;
        else ++out->morsels_filtered;
    }

    void run_table(const Q1Batch& full_batch, const Q1ZoneMap* zone_maps, size_t num_maps,
                   bool use_zone_map, uint32_t num_threads, Q1Result& out_total) const noexcept {
        std::memset(&out_total, 0, sizeof(out_total));
        if (full_batch.len == 0) return;
        const size_t total_morsels = (full_batch.len + OURO_MORSEL_ROWS - 1u) / OURO_MORSEL_ROWS;
        const bool zm_active = use_zone_map && zone_maps != nullptr && num_maps == total_morsels;

        auto exec_one = [&](size_t m, Q1Result& acc, uint32_t tid) {
            bool all_pass = false;
            if (zm_active) {
                const uint32_t cls = zig_q1_morsel_classify(&zone_maps[m], active_plan_.shipdate_hi);
                if (cls == OURO_Q1_ZM_ALL_SKIP) {
                    ++acc.morsels_pruned;
                    return;
                }
                all_pass = (cls == OURO_Q1_ZM_ALL_PASS);
            }
            const size_t off = m * OURO_MORSEL_ROWS;
            const size_t len = (full_batch.len - off < static_cast<size_t>(OURO_MORSEL_ROWS))
                ? (full_batch.len - off) : static_cast<size_t>(OURO_MORSEL_ROWS);
            alignas(64) Q1Batch mb{};
            mb.l_shipdate      = full_batch.l_shipdate + off;
            mb.l_returnflag    = full_batch.l_returnflag + off;
            mb.l_linestatus    = full_batch.l_linestatus + off;
            mb.l_quantity      = full_batch.l_quantity + off;
            mb.l_extendedprice = full_batch.l_extendedprice + off;
            mb.l_discount      = full_batch.l_discount + off;
            mb.l_tax           = full_batch.l_tax + off;
            mb.len             = len;
            run_morsel(&mb, all_pass, &acc, tid);
        };

        if (num_threads <= 1u || total_morsels <= 1u) {
            for (size_t m = 0; m < total_morsels; ++m) exec_one(m, out_total, 0u);
            return;
        }

        const uint32_t nt = (num_threads <= static_cast<uint32_t>(OURO_MAX_READERS))
            ? num_threads : static_cast<uint32_t>(OURO_MAX_READERS);
        std::atomic<size_t> cursor{0};
        std::vector<Q1Result> locals(nt);
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (uint32_t t = 0; t < nt; ++t) {
            workers.emplace_back([&, t]() {
                Q1Result acc{};
                for (;;) {
                    const size_t m = cursor.fetch_add(1u, std::memory_order_relaxed);
                    if (m >= total_morsels) break;
                    exec_one(m, acc, t);
                }
                locals[t] = acc;
            });
        }
        for (auto& w : workers) w.join();
        for (uint32_t t = 0; t < nt; ++t) merge_q1_results(out_total, locals[t]);
    }

    int backend() const noexcept { return backend_; }
    int seals() const noexcept { return cache_.seals(); }
    size_t allpass_bytes() const noexcept { return allpass_bytes_; }
    size_t filtered_bytes() const noexcept { return filtered_bytes_; }
    const Q1Plan& active_plan() const noexcept { return active_plan_; }

private:
    mutable QsbrRing qsbr_{};
    SealedDualMapCache cache_{};
    std::atomic<Q1KernelFn> allpass_fn_{nullptr};
    std::atomic<Q1KernelFn> filtered_fn_{nullptr};
    std::atomic<uint64_t> epoch_{0};
    Q1Plan active_plan_{};
    bool has_avx512_ = false;
    int backend_ = OURO_BACKEND_SCALAR;
    size_t allpass_bytes_ = 0;
    size_t filtered_bytes_ = 0;
};

} // namespace ouro::q1

#endif // OUROBOROS_EVO_V2_Q1_JIT_HPP
