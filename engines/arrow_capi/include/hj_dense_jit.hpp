#ifndef OUROBOROS_EVO_V2_3_HJ_DENSE_JIT_HPP
#define OUROBOROS_EVO_V2_3_HJ_DENSE_JIT_HPP

#include "ir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <unistd.h>

#if defined(__linux__) && !defined(F_ADD_SEALS)
#include <linux/fcntl.h>
#endif

namespace ouro::v23 {

using HJDenseKernelFn = void (*)(
    const HJProbeBatch* batch,
    const HJDenseView*  dense,
    HJResult*           out,
    size_t              start,
    size_t              count);

using HJRadixKernelFn = void (*)(
    const HJProbeBatch* batch,
    const HJTableView*  ht,
    HJResult*           out,
    size_t              start,
    size_t              count);

enum class HJFilterMode : uint8_t {
    AllPass        = 0,
    FilteredNoSkip = 1,
    FilteredSkip   = 2,
};

struct RuntimeCaps {
    bool avx512f  = false;
    bool avx512dq = false;
    bool popcnt   = false;
    bool usable_avx512() const { return avx512f && avx512dq && popcnt; }
};

inline RuntimeCaps detect_caps() {
    RuntimeCaps c{};
#if defined(__x86_64__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    auto cpuid = [](unsigned int leaf, unsigned int sub,
                    unsigned int& a, unsigned int& b,
                    unsigned int& cc, unsigned int& d) {
        __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(cc), "=d"(d) : "a"(leaf), "c"(sub));
    };
    cpuid(0, 0, eax, ebx, ecx, edx);
    if (eax < 7) return c;
    cpuid(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1u << 27)) != 0;
    c.popcnt = (ecx & (1u << 23)) != 0;
    if (!osxsave) return c;
    unsigned int xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 0xE6u) != 0xE6u) return c;
    cpuid(7, 0, eax, ebx, ecx, edx);
    c.avx512f  = (ebx & (1u << 16)) != 0;
    c.avx512dq = (ebx & (1u << 17)) != 0;
#endif
    return c;
}

inline int32_t csprng_u32(uint32_t& out) {
    uint32_t val = 0;
    size_t got = 0;
    auto* dst = reinterpret_cast<uint8_t*>(&val);
    while (got < sizeof(val)) {
        ssize_t n = getrandom(dst + got, sizeof(val) - got, 0);
        if (n <= 0) return OURO_ERR_RNG_FAIL;
        got += static_cast<size_t>(n);
    }
    out = val;
    return OURO_OK;
}

inline bool scan_forbidden_gadgets(const uint8_t* code, size_t len) {
    for (size_t i = 0; i + 1 < len; ++i) {
        const uint8_t a = code[i];
        const uint8_t b = code[i + 1];
        if (a == 0x0F && b == 0x05) return true; // syscall
        if (a == 0xCD && b == 0x80) return true; // int 0x80
        if (a == 0x0F && b == 0x34) return true; // sysenter
        if (a == 0x0F && b == 0x0B) return true; // ud2
        if (a == 0xFF && b == 0xE0) return true; // jmp rax
    }
    return false;
}

class MemfdSlot {
public:
    MemfdSlot() = default;
    ~MemfdSlot() { release(); }
    MemfdSlot(const MemfdSlot&) = delete;
    MemfdSlot& operator=(const MemfdSlot&) = delete;

    int32_t init(size_t size_bytes = OURO_SLOT_SIZE) {
        release();
        size_ = size_bytes;
        fd_ = memfd_create("ouro_v23_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd_ < 0) return OURO_ERR_MMAP_FAIL;
        if (ftruncate(fd_, static_cast<off_t>(size_)) != 0) { release(); return OURO_ERR_MMAP_FAIL; }
        if (fcntl(fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0) {
            release(); return OURO_ERR_SEAL_FAIL;
        }
        rw_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (rw_ == MAP_FAILED) { rw_ = nullptr; release(); return OURO_ERR_MMAP_FAIL; }
        rx_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0));
        if (rx_ == MAP_FAILED) { rx_ = nullptr; release(); return OURO_ERR_MMAP_FAIL; }
        return OURO_OK;
    }

    int32_t publish(const uint8_t* code, size_t len) {
        if (!rw_ || !rx_) return OURO_ERR_MMAP_FAIL;
        if (len + OURO_GUARD_TAIL_BYTES > size_) return OURO_ERR_TOO_LARGE_CODE;
        if (scan_forbidden_gadgets(code, len)) return OURO_ERR_GADGET_DETECTED;
        std::memset(rw_, 0xCC, size_);
        std::memcpy(rw_, code, len);
        std::atomic_thread_fence(std::memory_order_release);
        code_len_ = len;
        return OURO_OK;
    }

    const uint8_t* rw() const { return rw_; }
    const uint8_t* rx() const { return rx_; }
    size_t code_len() const { return code_len_; }
    int seals() const { return (fd_ < 0) ? -1 : fcntl(fd_, F_GET_SEALS); }

    void release() {
        if (rx_) { munmap(rx_, size_); rx_ = nullptr; }
        if (rw_) { munmap(rw_, size_); rw_ = nullptr; }
        if (fd_ >= 0) { close(fd_); fd_ = -1; }
        size_ = 0; code_len_ = 0;
    }

private:
    int      fd_ = -1;
    uint8_t* rw_ = nullptr;
    uint8_t* rx_ = nullptr;
    size_t   size_ = 0;
    size_t   code_len_ = 0;
};

template <typename FnPtr>
class QsbrRing {
public:
    int32_t init() {
        for (size_t i = 0; i < OURO_NUM_SLOTS; ++i) {
            int32_t rc = slots_[i].init(OURO_SLOT_SIZE);
            if (rc != OURO_OK) return rc;
            epochs_[i].store(0, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < OURO_MAX_READERS; ++i) {
            readers_[i].epoch.store(0, std::memory_order_relaxed);
        }
        active_idx_.store(0, std::memory_order_relaxed);
        next_idx_ = 1;
        global_epoch_.store(1, std::memory_order_relaxed);
        return OURO_OK;
    }

    int32_t swap_in(const uint8_t* code, size_t len) {
        const size_t target = next_idx_ % OURO_NUM_SLOTS;
        next_idx_ = (target + 1) % OURO_NUM_SLOTS;
        const uint64_t retire_ep = epochs_[target].load(std::memory_order_acquire);
        if (retire_ep != 0) {
            for (size_t r = 0; r < OURO_MAX_READERS; ++r) {
                while (true) {
                    const uint64_t rep = readers_[r].epoch.load(std::memory_order_acquire);
                    if (rep == 0 || rep > retire_ep) break;
                    std::this_thread::yield();
                }
            }
        }
        int32_t rc = slots_[target].publish(code, len);
        if (rc != OURO_OK) return rc;
        const uint64_t new_ep = global_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        epochs_[target].store(new_ep, std::memory_order_release);
        active_idx_.store(target, std::memory_order_release);
        return OURO_OK;
    }

    FnPtr acquire(size_t reader_id) const {
        const size_t rid = reader_id % OURO_MAX_READERS;
        const uint64_t ep = global_epoch_.load(std::memory_order_acquire);
        readers_[rid].epoch.store(ep, std::memory_order_release);
        const size_t idx = active_idx_.load(std::memory_order_acquire);
        return reinterpret_cast<FnPtr>(const_cast<uint8_t*>(slots_[idx].rx()));
    }

    void release(size_t reader_id) const {
        readers_[reader_id % OURO_MAX_READERS].epoch.store(0, std::memory_order_release);
    }

    const MemfdSlot& active_slot() const {
        return slots_[active_idx_.load(std::memory_order_acquire)];
    }

private:
    struct alignas(64) ReaderSlot { std::atomic<uint64_t> epoch{0}; };
    std::array<MemfdSlot, OURO_NUM_SLOTS> slots_{};
    std::array<std::atomic<uint64_t>, OURO_NUM_SLOTS> epochs_{};
    mutable std::array<ReaderSlot, OURO_MAX_READERS> readers_{};
    std::atomic<size_t>   active_idx_{0};
    size_t                next_idx_{1};
    std::atomic<uint64_t> global_epoch_{1};
};

/* Shared x86-64 + VEX + EVEX Assembler */
class AsmBuf {
public:
    std::vector<uint8_t> buf;
    AsmBuf() { buf.reserve(2048); }

    void u8(uint8_t v) { buf.push_back(v); }
    void u32(uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v));
        buf.push_back(static_cast<uint8_t>(v >> 8));
        buf.push_back(static_cast<uint8_t>(v >> 16));
        buf.push_back(static_cast<uint8_t>(v >> 24));
    }
    size_t pos() const { return buf.size(); }

    void patch_rel32(size_t disp_pos, size_t target_pos) {
        int32_t rel = static_cast<int32_t>(static_cast<ptrdiff_t>(target_pos) -
                                           static_cast<ptrdiff_t>(disp_pos + 4));
        uint32_t u = 0; std::memcpy(&u, &rel, 4);
        buf[disp_pos + 0] = static_cast<uint8_t>(u);
        buf[disp_pos + 1] = static_cast<uint8_t>(u >> 8);
        buf[disp_pos + 2] = static_cast<uint8_t>(u >> 16);
        buf[disp_pos + 3] = static_cast<uint8_t>(u >> 24);
    }

    size_t jcc_rel32(uint8_t cc) { u8(0x0F); u8(static_cast<uint8_t>(0x80 | cc)); size_t p = pos(); u32(0); return p; }
    size_t jmp_rel32() { u8(0xE9); size_t p = pos(); u32(0); return p; }

    void rex(bool w, int reg, int idx, int rm) {
        uint8_t r = static_cast<uint8_t>(0x40 | (w ? 8 : 0) | ((reg >> 3) << 2) | ((idx >> 3) << 1) | (rm >> 3));
        if (r != 0x40) u8(r);
    }
    void modrm_disp(int reg, int base, int32_t disp) {
        if (disp == 0 && (base & 7) != 5) {
            u8(static_cast<uint8_t>(((reg & 7) << 3) | (base & 7)));
            if ((base & 7) == 4) u8(0x24);
        } else if (disp >= -128 && disp <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((reg & 7) << 3) | (base & 7)));
            if ((base & 7) == 4) u8(0x24);
            u8(static_cast<uint8_t>(disp));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((reg & 7) << 3) | (base & 7)));
            if ((base & 7) == 4) u8(0x24);
            u32(static_cast<uint32_t>(disp));
        }
    }
    void modrm_sib(int reg, int base, int idx, uint8_t scale, int32_t disp = 0) {
        uint8_t ss = (scale == 8) ? 3 : (scale == 4) ? 2 : (scale == 2) ? 1 : 0;
        if (disp == 0 && (base & 7) != 5) {
            u8(static_cast<uint8_t>(((reg & 7) << 3) | 4));
            u8(static_cast<uint8_t>((ss << 6) | ((idx & 7) << 3) | (base & 7)));
        } else if (disp >= -128 && disp <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((reg & 7) << 3) | 4));
            u8(static_cast<uint8_t>((ss << 6) | ((idx & 7) << 3) | (base & 7)));
            u8(static_cast<uint8_t>(disp));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((reg & 7) << 3) | 4));
            u8(static_cast<uint8_t>((ss << 6) | ((idx & 7) << 3) | (base & 7)));
            u32(static_cast<uint32_t>(disp));
        }
    }

    void push_r(int r) { if (r >= 8) u8(0x41); u8(static_cast<uint8_t>(0x50 | (r & 7))); }
    void pop_r(int r)  { if (r >= 8) u8(0x41); u8(static_cast<uint8_t>(0x58 | (r & 7))); }
    void mov_rr64(int d, int s) { rex(true, s, 0, d); u8(0x89); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void mov_ri32(int d, uint32_t imm) { if (d >= 8) u8(0x41); u8(static_cast<uint8_t>(0xB8 | (d & 7))); u32(imm); }
    void xor_rr32(int d, int s) { rex(false, s, 0, d); u8(0x31); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void xor_ri32(int d, uint32_t imm) { rex(false, 0, 0, d); u8(0x81); u8(static_cast<uint8_t>(0xF0 | (d & 7))); u32(imm); }
    void add_rr64(int d, int s) { rex(true, s, 0, d); u8(0x01); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void sub_rr64(int d, int s) { rex(true, s, 0, d); u8(0x29); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void add_ri64(int d, int32_t imm) {
        rex(true, 0, 0, d);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xC0 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xC0 | (d & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void sub_ri64(int d, int32_t imm) {
        rex(true, 0, 0, d);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void and_ri64(int d, int8_t imm) { rex(true, 0, 0, d); u8(0x83); u8(static_cast<uint8_t>(0xE0 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
    void and_eax_u32(uint32_t imm) { u8(0x25); u32(imm); }
    void cmp_rr64(int a, int b) { rex(true, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_rr32(int a, int b) { rex(false, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_ri32(int a, int32_t imm) {
        rex(false, 0, 0, a);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xF8 | (a & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xF8 | (a & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void test_rr32(int a, int b) { rex(false, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void shr_ri64(int d, uint8_t imm) { rex(true, 0, 0, d); u8(0xC1); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u8(imm); }
    void bsf_rr32(int d, int s) { rex(false, d, 0, s); u8(0x0F); u8(0xBC); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void btr_rr32(int d, int b) { rex(false, b, 0, d); u8(0x0F); u8(0xB3); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (d & 7))); }
    void popcnt_rr32(int d, int s) { u8(0xF3); rex(false, d, 0, s); u8(0x0F); u8(0xB8); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void load_m64(int d, int b, int32_t disp) { rex(true, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void load_m32(int d, int b, int32_t disp) { rex(false, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void store_m64(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void store_m32(int b, int32_t disp, int s) { rex(false, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void add_m64_r(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x01); modrm_disp(s, b, disp); }
    void and_r32_m(int d, int b, int32_t disp) { rex(false, d, 0, b); u8(0x23); modrm_disp(d, b, disp); }
    void load_sib_m64(int d, int b, int i, uint8_t sc, int32_t disp = 0) { rex(true, d, i, b); u8(0x8B); modrm_sib(d, b, i, sc, disp); }
    void load_sib_m32(int d, int b, int i, uint8_t sc, int32_t disp = 0) { rex(false, d, i, b); u8(0x8B); modrm_sib(d, b, i, sc, disp); }
    void lea_disp64(int d, int b, int32_t disp) { rex(true, d, 0, b); u8(0x8D); modrm_disp(d, b, disp); }
    void call_m64(int b, int32_t disp) { rex(false, 0, 0, b); u8(0xFF); modrm_disp(2, b, disp); }

    // VEX k-mask ops (VEX.R = 1 -> 0x80 on byte 1)
    void kmovw_kr(int k, int gpr) { u8(0xC5); u8(0xF8); u8(0x92); u8(static_cast<uint8_t>(0xC0 | ((k & 7) << 3) | (gpr & 7))); }
    void kmovw_rk(int gpr, int k) { u8(0xC5); u8(0xF8); u8(0x93); u8(static_cast<uint8_t>(0xC0 | ((gpr & 7) << 3) | (k & 7))); }
    void kmovw_kk(int d, int s)   { u8(0xC5); u8(0xF8); u8(0x90); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void kortestw(int a, int b)   { u8(0xC5); u8(0xF8); u8(0x98); u8(static_cast<uint8_t>(0xC0 | ((a & 7) << 3) | (b & 7))); }
    void korw(int d, int a, int b) { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x45); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void kandnw(int d, int a, int b) { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x42); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void kshiftrw(int d, int s, uint8_t imm) { u8(0xC4); u8(0xE3); u8(0xF9); u8(0x30); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); u8(imm); }

    // EVEX prefix emitters
    void evex_rr(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll, int reg, int vvvv, int rm, uint8_t k = 0, uint8_t z = 0) {
        u8(0x62);
        u8(static_cast<uint8_t>(((((reg >> 3) & 1) ^ 1) << 7) | ((((rm >> 4) & 1) ^ 1) << 6) | ((((rm >> 3) & 1) ^ 1) << 5) | ((((reg >> 4) & 1) ^ 1) << 4) | (mm & 3)));
        u8(static_cast<uint8_t>(((w & 1) << 7) | (((~vvvv) & 0xF) << 3) | 0x04 | (pp & 3)));
        u8(static_cast<uint8_t>(((z & 1) << 7) | ((ll & 3) << 5) | ((((vvvv >> 4) & 1) ^ 1) << 3) | (k & 7)));
    }
    void evex_sib(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll, int reg, int vvvv, int base, int idx, uint8_t k = 0, uint8_t z = 0) {
        u8(0x62);
        u8(static_cast<uint8_t>(((((reg >> 3) & 1) ^ 1) << 7) | ((((idx >> 3) & 1) ^ 1) << 6) | ((((base >> 3) & 1) ^ 1) << 5) | ((((reg >> 4) & 1) ^ 1) << 4) | (mm & 3)));
        u8(static_cast<uint8_t>(((w & 1) << 7) | (((~vvvv) & 0xF) << 3) | 0x04 | (pp & 3)));
        u8(static_cast<uint8_t>(((z & 1) << 7) | ((ll & 3) << 5) | ((((idx >> 4) & 1) ^ 1) << 3) | (k & 7)));
    }
    void evex_mem(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll, int reg, int vvvv, int base, uint8_t k = 0, uint8_t z = 0) {
        u8(0x62);
        u8(static_cast<uint8_t>(((((reg >> 3) & 1) ^ 1) << 7) | (1u << 6) | ((((base >> 3) & 1) ^ 1) << 5) | ((((reg >> 4) & 1) ^ 1) << 4) | (mm & 3)));
        u8(static_cast<uint8_t>(((w & 1) << 7) | (((~vvvv) & 0xF) << 3) | 0x04 | (pp & 3)));
        u8(static_cast<uint8_t>(((z & 1) << 7) | ((ll & 3) << 5) | ((((vvvv >> 4) & 1) ^ 1) << 3) | (k & 7)));
    }

    void vpxorq_z(int d, int a, int b) { evex_rr(1, 1, 1, 2, d, a, b); u8(0xEF); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpbroadcastd_zr(int zd, int gpr) { evex_rr(2, 1, 0, 2, zd, 0, gpr); u8(0x7C); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (gpr & 7))); }
    void vpbroadcastq_zr(int zd, int gpr) { evex_rr(2, 1, 1, 2, zd, 0, gpr); u8(0x7C); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (gpr & 7))); }
    void vmovd_xr(int xd, int gpr32) {
        uint8_t r = static_cast<uint8_t>((((xd >> 3) & 1) ^ 1) << 7);
        uint8_t b = static_cast<uint8_t>((((gpr32 >> 3) & 1) ^ 1) << 5);
        u8(0xC4); u8(static_cast<uint8_t>(r | 0x40 | b | 1)); u8(0x79); u8(0x6E);
        u8(static_cast<uint8_t>(0xC0 | ((xd & 7) << 3) | (gpr32 & 7)));
    }
    void vmovdqu32_load_z(int zd, int base, int idx, uint8_t scale, uint8_t k = 0, uint8_t z = 0) {
        evex_sib(1, 2, 0, 2, zd, 0, base, idx, k, z); u8(0x6F); modrm_sib(zd, base, idx, scale, 0);
    }
    void vmovdqa64_store_rsp64(int32_t byte_off, int zs) {
        evex_mem(1, 1, 1, 2, zs, 0, 4); u8(0x7F);
        if (byte_off == 0) { u8(static_cast<uint8_t>(((zs & 7) << 3) | 4)); u8(0x24); }
        else { u8(static_cast<uint8_t>(0x40 | ((zs & 7) << 3) | 4)); u8(0x24); u8(static_cast<uint8_t>(byte_off / 64)); }
    }
    void vmovdqa_store_ymm_rsp(int32_t byte_off, int ys) {
        u8(0xC5); u8(0xFD); u8(0x7F);
        if (byte_off == 0) { u8(static_cast<uint8_t>(((ys & 7) << 3) | 4)); u8(0x24); }
        else if (byte_off >= -128 && byte_off <= 127) { u8(static_cast<uint8_t>(0x40 | ((ys & 7) << 3) | 4)); u8(0x24); u8(static_cast<uint8_t>(byte_off)); }
        else { u8(static_cast<uint8_t>(0x80 | ((ys & 7) << 3) | 4)); u8(0x24); u32(static_cast<uint32_t>(byte_off)); }
    }
    void vpmulld_z(int d, int a, int b) { evex_rr(2, 1, 0, 2, d, a, b); u8(0x40); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpsrld_zx(int d, int s, int xc) { evex_rr(1, 1, 0, 2, d, s, xc); u8(0xD2); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (xc & 7))); }
    void vpsrlq_zi(int d, int s, uint8_t imm) { evex_rr(1, 1, 1, 2, 2, d, s); u8(0x73); u8(static_cast<uint8_t>(0xC0 | (2 << 3) | (s & 7))); u8(imm); }
    void vpsubd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xFA); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpandd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xDB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpandq_z(int d, int a, int b) { evex_rr(1, 1, 1, 2, d, a, b); u8(0xDB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpaddq_z(int d, int a, int b, uint8_t k = 0) { evex_rr(1, 1, 1, 2, d, a, b, k, 0); u8(0xD4); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpmovsxdq_zy(int zd, int ys) { evex_rr(2, 1, 0, 2, zd, 0, ys); u8(0x25); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (ys & 7))); }
    void vpmovzxdq_zy(int zd, int ys) { evex_rr(2, 1, 0, 2, zd, 0, ys); u8(0x35); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (ys & 7))); }
    void vpmuldq_z(int d, int a, int b) { evex_rr(2, 1, 1, 2, d, a, b); u8(0x28); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vextracti32x8_yz(int yd, int zs, uint8_t imm) { evex_rr(3, 1, 0, 2, zs, 0, yd); u8(0x3B); u8(static_cast<uint8_t>(0xC0 | ((zs & 7) << 3) | (yd & 7))); u8(imm); }
    void vpgatherdd_z(int zd, uint8_t k, int base, int zi) {
        evex_sib(2, 1, 0, 2, zd, 0, base, zi, k, 0); u8(0x90); modrm_sib(zd, base, zi, 1, 0);
    }
    void vpgatherdq_z(int zd, uint8_t k, int base, int yi) {
        evex_sib(2, 1, 1, 2, zd, 0, base, yi, k, 0); u8(0x90); modrm_sib(zd, base, yi, 8, 0);
    }
    void vpcmpd_k(int kd, int a, int b, uint8_t imm, uint8_t km = 0) { evex_rr(3, 1, 0, 2, kd, a, b, km, 0); u8(0x1F); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); u8(imm); }
    void vpcmpud_k(int kd, int a, int b, uint8_t imm, uint8_t km = 0) { evex_rr(3, 1, 0, 2, kd, a, b, km, 0); u8(0x1E); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); u8(imm); }
    void vpcmpeqq_k(int kd, int a, int b, uint8_t km = 0) { evex_rr(2, 1, 1, 2, kd, a, b, km, 0); u8(0x29); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); }
    void vptestmd_k(int kd, int a, int b, uint8_t km = 0) { evex_rr(2, 1, 0, 2, kd, a, b, km, 0); u8(0x27); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); }
    void vptestmq_k(int kd, int a, int b, uint8_t km = 0) { evex_rr(2, 1, 1, 2, kd, a, b, km, 0); u8(0x27); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); }
    void vzeroupper() { u8(0xC5); u8(0xF8); u8(0x77); }
};

inline int32_t compile_hj_dense_avx512(HJFilterMode mode, int32_t min_key, uint32_t span,
                                       int32_t date_lo, int32_t date_hi,
                                       std::vector<uint8_t>& out_code) {
    uint32_t k_min = 0, k_span = 0, k_100 = 0, k_lo = 0, k_hi = 0;
    if (csprng_u32(k_min) != OURO_OK || csprng_u32(k_span) != OURO_OK ||
        csprng_u32(k_100) != OURO_OK || csprng_u32(k_lo) != OURO_OK || csprng_u32(k_hi) != OURO_OK) {
        return OURO_ERR_RNG_FAIL;
    }

    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, 256);

    a.load_m64(12, 7, 0);   // r12 = batch->l_partkey
    a.load_m64(10, 7, 8);   // r10 = batch->l_shipdate
    a.load_m64(13, 7, 16);  // r13 = batch->l_extendedprice
    a.load_m64(3,  7, 24);  // rbx = batch->l_discount
    a.load_m64(14, 6, 0);   // r14 = dense_view->dense
    a.mov_rr64(15, 2);      // r15 = out
    a.mov_rr64(9, 1);       // r9  = i = start
    a.add_rr64(8, 1);       // r8  = end = start + count
    a.xor_rr32(11, 11);     // r11 = matched_rows = 0
    a.xor_rr32(6, 6);       // rsi = fast_skip_vecs = 0

    a.vpxorq_z(24, 24, 24);
    a.vpxorq_z(25, 25, 25);

    a.mov_ri32(0, 100u ^ k_100); a.xor_ri32(0, k_100); a.vpbroadcastd_zr(26, 0);
    a.mov_ri32(0, static_cast<uint32_t>(min_key) ^ k_min); a.xor_ri32(0, k_min); a.vpbroadcastd_zr(27, 0);
    a.mov_ri32(0, span ^ k_span); a.xor_ri32(0, k_span); a.vpbroadcastd_zr(28, 0);
    a.mov_ri32(0, 0xFFu); a.vpbroadcastd_zr(31, 0);
    a.mov_ri32(0, 2u); a.vpbroadcastd_zr(14, 0);

    if (mode != HJFilterMode::AllPass) {
        a.mov_ri32(0, static_cast<uint32_t>(date_lo) ^ k_lo); a.xor_ri32(0, k_lo); a.vpbroadcastd_zr(29, 0);
        a.mov_ri32(0, static_cast<uint32_t>(date_hi) ^ k_hi); a.xor_ri32(0, k_hi); a.vpbroadcastd_zr(30, 0);
    }

    const size_t lbl_loop = a.pos();
    a.cmp_rr64(9, 8);
    const size_t jge_done = a.jcc_rel32(0x0D);

    a.mov_rr64(0, 8); a.sub_rr64(0, 9); a.cmp_ri32(0, 16);
    const size_t jge_full = a.jcc_rel32(0x0D);
    a.mov_rr64(1, 0); a.mov_ri32(0, 1); a.u8(0xD3); a.u8(0xE0); a.sub_ri64(0, 1); a.kmovw_kr(1, 0);
    const size_t jmp_mask = a.jmp_rel32();

    a.patch_rel32(jge_full, a.pos());
    a.mov_ri32(0, 0xFFFFu); a.kmovw_kr(1, 0);
    a.patch_rel32(jmp_mask, a.pos());

    size_t jz_skip = 0;
    if (mode != HJFilterMode::AllPass) {
        a.vmovdqu32_load_z(0, 10, 9, 4, 1, 1);
        a.vpcmpd_k(4, 0, 29, 5, 1);
        a.vpcmpd_k(1, 0, 30, 1, 4);
        if (mode == HJFilterMode::FilteredSkip) {
            a.kortestw(1, 1);
            jz_skip = a.jcc_rel32(4);
        }
    }

    a.vmovdqu32_load_z(0, 12, 9, 4, 1, 1);
    a.vpsubd_z(0, 0, 27);
    a.vpcmpud_k(1, 0, 28, 1, 1);
    a.kmovw_kk(2, 1);
    a.vpgatherdd_z(1, 2, 14, 0);
    a.vpandd_z(1, 1, 31);

    a.vptestmd_k(3, 1, 1, 1);
    a.kortestw(3, 3);
    const size_t jz_no_match = a.jcc_rel32(4);

    a.vpcmpd_k(4, 1, 14, 0, 3);
    a.kmovw_rk(0, 3); a.popcnt_rr32(0, 0); a.add_rr64(11, 0);

    a.vmovdqu32_load_z(2, 13, 9, 4, 3, 1);
    a.vmovdqu32_load_z(3, 3,  9, 4, 3, 1);
    a.vpsubd_z(3, 26, 3);

    a.vpmovsxdq_zy(4, 2); a.vpmovsxdq_zy(5, 3); a.vpmuldq_z(4, 4, 5);
    a.vpaddq_z(25, 25, 4, 3); a.vpaddq_z(24, 24, 4, 4);

    a.kshiftrw(5, 3, 8); a.kshiftrw(6, 4, 8);
    a.vextracti32x8_yz(2, 2, 1); a.vextracti32x8_yz(3, 3, 1);
    a.vpmovsxdq_zy(4, 2); a.vpmovsxdq_zy(5, 3); a.vpmuldq_z(4, 4, 5);
    a.vpaddq_z(25, 25, 4, 5); a.vpaddq_z(24, 24, 4, 6);

    const size_t jmp_adv = a.jmp_rel32();
    if (mode == HJFilterMode::FilteredSkip) {
        a.patch_rel32(jz_skip, a.pos());
        a.add_ri64(6, 1);
    }

    const size_t lbl_adv = a.pos();
    a.patch_rel32(jz_no_match, lbl_adv);
    a.patch_rel32(jmp_adv, lbl_adv);
    a.add_ri64(9, 16);
    const size_t jmp_back = a.jmp_rel32();
    a.patch_rel32(jmp_back, lbl_loop);

    a.patch_rel32(jge_done, a.pos());
    a.vmovdqa64_store_rsp64(0, 24);
    a.vmovdqa64_store_rsp64(64, 25);
    a.vzeroupper();

    a.xor_rr32(0, 0); a.xor_rr32(1, 1);
    for (int lane = 0; lane < 8; ++lane) {
        a.load_m64(2, 4, lane * 8); a.add_rr64(0, 2);
        a.load_m64(2, 4, 64 + lane * 8); a.add_rr64(1, 2);
    }
    a.add_m64_r(15, 0, 0);
    a.add_m64_r(15, 8, 1);
    a.add_m64_r(15, 16, 11);
    a.add_m64_r(15, 48, 6);

    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    out_code = std::move(a.buf);
    return OURO_OK;
}

inline void emit_radix_half(AsmBuf& a, bool is_hi) {
    const int y_k = is_hi ? 4 : 0, y_i = is_hi ? 5 : 1, y_p = is_hi ? 6 : 2, y_d = is_hi ? 7 : 3;
    if (is_hi) {
        a.vextracti32x8_yz(y_k, 0, 1); a.vextracti32x8_yz(y_i, 1, 1);
        a.vextracti32x8_yz(y_p, 2, 1); a.vextracti32x8_yz(y_d, 3, 1);
    }
    a.vpmovsxdq_zy(8, y_p); a.vpmovsxdq_zy(9, y_d); a.vpmuldq_z(8, 8, 9);
    a.vpmovzxdq_zy(9, y_k);
    a.vptestmq_k(4, 9, 9, 4);
    a.kmovw_kk(2, 4);
    a.vpgatherdq_z(10, 2, 14, y_i);
    a.vpandq_z(11, 10, 31);
    a.vpsrlq_zi(12, 10, 32);
    a.vpcmpeqq_k(3, 11, 9, 4);
    a.vpcmpeqq_k(5, 11, 13, 4);
    a.vpaddq_z(25, 25, 8, 3);
    a.vpcmpeqq_k(6, 12, 14, 3);
    a.vpaddq_z(24, 24, 8, 6);
    a.kmovw_rk(0, 3); a.popcnt_rr32(0, 0); a.add_rr64(11, 0);
    a.korw(5, 3, 5); a.kandnw(5, 5, 4);
    a.kmovw_rk(0, 5); a.test_rr32(0, 0);
    const size_t jz_nc = a.jcc_rel32(4);

    a.vmovdqa64_store_rsp64(0, 9);
    a.vmovdqa64_store_rsp64(64, 8);
    a.vmovdqa_store_ymm_rsp(128, y_i);

    const size_t lbl_lane = a.pos();
    a.bsf_rr32(2, 0); a.btr_rr32(0, 2); a.store_m32(4, 240, 0); a.add_ri64(6, 1);
    a.rex(false, 7, 2, 4); a.u8(0x8B); a.modrm_sib(7, 4, 2, 4, 128);
    a.rex(false, 1, 2, 4); a.u8(0x8B); a.modrm_sib(1, 4, 2, 8, 0);
    const size_t lbl_step = a.pos();
    a.add_ri64(7, 1); a.and_r32_m(7, 4, 256);
    a.load_sib_m64(0, 14, 7, 8, 0);
    a.test_rr32(0, 0);
    const size_t jz_pd = a.jcc_rel32(4);
    a.cmp_rr32(0, 1);
    const size_t jne_step = a.jcc_rel32(5); a.patch_rel32(jne_step, lbl_step);
    a.shr_ri64(0, 32);
    a.rex(true, 7, 2, 4); a.u8(0x8B); a.modrm_sib(7, 4, 2, 8, 64);
    a.add_m64_r(15, 8, 7); a.add_ri64(11, 1);
    a.cmp_ri32(0, 1);
    const size_t jne_pd = a.jcc_rel32(5);
    a.add_m64_r(15, 0, 7);
    const size_t lbl_pd = a.pos();
    a.patch_rel32(jz_pd, lbl_pd); a.patch_rel32(jne_pd, lbl_pd);
    a.load_m32(0, 4, 240); a.test_rr32(0, 0);
    const size_t jnz_lane = a.jcc_rel32(5); a.patch_rel32(jnz_lane, lbl_lane);
    a.patch_rel32(jz_nc, a.pos());
}

inline int32_t compile_hj_radix_avx512(uint32_t hash_mult, std::vector<uint8_t>& out_code) {
    uint32_t k_mult = 0, k_100 = 0;
    if (csprng_u32(k_mult) != OURO_OK || csprng_u32(k_100) != OURO_OK) return OURO_ERR_RNG_FAIL;
    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64); a.sub_ri64(4, 512);
    a.load_m64(12, 7, 0); a.load_m64(10, 7, 8); a.load_m64(13, 7, 16); a.load_m64(3, 7, 24);
    a.load_m64(14, 6, 0); a.load_m32(0, 6, 8); a.store_m64(4, 256, 0);
    a.load_m32(0, 6, 12); a.vmovd_xr(15, 0);
    a.mov_rr64(15, 2); a.mov_rr64(9, 1); a.add_rr64(8, 1);
    a.xor_rr32(11, 11); a.xor_rr32(6, 6);
    a.vpxorq_z(24, 24, 24); a.vpxorq_z(25, 25, 25); a.vpxorq_z(13, 13, 13);
    a.mov_ri32(0, 1); a.vpbroadcastq_zr(14, 0);
    a.mov_ri32(0, 0xFFFFFFFFu); a.vpbroadcastq_zr(31, 0);
    a.mov_ri32(0, 100u ^ k_100); a.xor_ri32(0, k_100); a.vpbroadcastd_zr(26, 0);
    a.mov_ri32(0, hash_mult ^ k_mult); a.xor_ri32(0, k_mult); a.vpbroadcastd_zr(27, 0);

    const size_t lbl_loop = a.pos();
    a.cmp_rr64(9, 8);
    const size_t jge_done = a.jcc_rel32(0x0D);
    a.mov_rr64(0, 8); a.sub_rr64(0, 9); a.cmp_ri32(0, 16);
    const size_t jge_full = a.jcc_rel32(0x0D);
    a.mov_rr64(1, 0); a.mov_ri32(0, 1); a.u8(0xD3); a.u8(0xE0); a.sub_ri64(0, 1); a.kmovw_kr(1, 0);
    const size_t jmp_m = a.jmp_rel32();
    a.patch_rel32(jge_full, a.pos()); a.mov_ri32(0, 0xFFFFu); a.kmovw_kr(1, 0);
    a.patch_rel32(jmp_m, a.pos());

    a.vmovdqu32_load_z(0, 12, 9, 4, 1, 1);
    a.vpmulld_z(1, 0, 27); a.vpsrld_zx(1, 1, 15);
    a.vmovdqu32_load_z(2, 13, 9, 4, 1, 1);
    a.vmovdqu32_load_z(3, 3, 9, 4, 1, 1);
    a.vpsubd_z(3, 26, 3);

    a.kmovw_rk(0, 1); a.and_eax_u32(0xFFu); a.test_rr32(0, 0);
    const size_t jz_lo = a.jcc_rel32(4);
    a.kmovw_kr(4, 0); emit_radix_half(a, false);
    a.patch_rel32(jz_lo, a.pos());

    a.kshiftrw(4, 1, 8); a.kmovw_rk(0, 4); a.test_rr32(0, 0);
    const size_t jz_hi = a.jcc_rel32(4);
    emit_radix_half(a, true);
    a.patch_rel32(jz_hi, a.pos());

    a.add_ri64(9, 16);
    const size_t jmp_b = a.jmp_rel32(); a.patch_rel32(jmp_b, lbl_loop);

    a.patch_rel32(jge_done, a.pos());
    a.vmovdqa64_store_rsp64(0, 24); a.vmovdqa64_store_rsp64(64, 25); a.vzeroupper();
    a.xor_rr32(0, 0); a.xor_rr32(1, 1);
    for (int lane = 0; lane < 8; ++lane) {
        a.load_m64(2, 4, lane * 8); a.add_rr64(0, 2);
        a.load_m64(2, 4, 64 + lane * 8); a.add_rr64(1, 2);
    }
    a.add_m64_r(15, 0, 0); a.add_m64_r(15, 8, 1); a.add_m64_r(15, 16, 11); a.add_m64_r(15, 56, 6);
    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5); a.u8(0xC3);
    out_code = std::move(a.buf);
    return OURO_OK;
}

inline void scalar_hj_dense(const HJProbeBatch* batch, const HJDenseView* dv, HJResult* out,
                            size_t start, size_t count, int32_t date_lo, int32_t date_hi, bool apply_date) {
    const uint8_t* dense = dv->dense;
    const int32_t min_k = dv->min_key;
    const uint32_t span = dv->span;
    int64_t promo = 0, total = 0;
    uint64_t matched = 0;
    const size_t end = start + count;
    for (size_t i = start; i < end; ++i) {
        if (apply_date) {
            int32_t d = batch->l_shipdate[i];
            if (d < date_lo || d >= date_hi) continue;
        }
        uint32_t idx = static_cast<uint32_t>(batch->l_partkey[i]) - static_cast<uint32_t>(min_k);
        if (idx >= span) continue;
        uint8_t v = dense[idx];
        if (v != 0) {
            int64_t dp = static_cast<int64_t>(batch->l_extendedprice[i]) * static_cast<int64_t>(100 - batch->l_discount[i]);
            total += dp;
            if (v == 2) promo += dp;
            ++matched;
        }
    }
    out->promo_rev += promo; out->total_rev += total; out->matched_rows += matched;
}

inline void scalar_hj_oa(const HJProbeBatch* batch, const HJTableView* ht, HJResult* out,
                         size_t start, size_t count, int32_t date_lo, int32_t date_hi, bool apply_date) {
    const uint64_t* slots = ht->slots;
    const uint32_t mask = ht->mask, shift = ht->shift, mult = ht->hash_mult;
    int64_t promo = 0, total = 0; uint64_t matched = 0, colls = 0;
    const size_t end = start + count;
    for (size_t i = start; i < end; ++i) {
        if (apply_date) { int32_t d = batch->l_shipdate[i]; if (d < date_lo || d >= date_hi) continue; }
        int32_t key = batch->l_partkey[i]; if (key == 0) continue;
        uint32_t uk = static_cast<uint32_t>(key), idx = (uk * mult) >> shift;
        while (true) {
            uint64_t s = slots[idx]; uint32_t sk = static_cast<uint32_t>(s);
            if (sk == 0) break;
            if (sk == uk) {
                int64_t dp = static_cast<int64_t>(batch->l_extendedprice[i]) * static_cast<int64_t>(100 - batch->l_discount[i]);
                total += dp; if ((s >> 32) == 1u) promo += dp; ++matched; break;
            }
            idx = (idx + 1u) & mask; ++colls;
        }
    }
    out->promo_rev += promo; out->total_rev += total; out->matched_rows += matched; out->collisions += colls;
}

struct CompactHT {
    uint64_t* slots = nullptr;
    uint32_t capacity = 0, mask = 0, shift = 0, hash_mult = OURO_HJ_DEFAULT_MULT;
    CompactHT() = default;
    ~CompactHT() { free_mem(); }
    CompactHT(const CompactHT&) = delete;
    CompactHT& operator=(const CompactHT&) = delete;
    CompactHT(CompactHT&& o) noexcept : slots(o.slots), capacity(o.capacity), mask(o.mask), shift(o.shift), hash_mult(o.hash_mult) { o.slots = nullptr; }
    CompactHT& operator=(CompactHT&& o) noexcept {
        if (this != &o) { free_mem(); slots = o.slots; capacity = o.capacity; mask = o.mask; shift = o.shift; hash_mult = o.hash_mult; o.slots = nullptr; }
        return *this;
    }
    void free_mem() { if (slots) { std::free(slots); slots = nullptr; } }
    void allocate_for(size_t count, uint32_t mult = OURO_HJ_DEFAULT_MULT) {
        free_mem(); hash_mult = mult;
        size_t cap = 16; while (cap < count * 2) cap <<= 1;
        capacity = static_cast<uint32_t>(cap); mask = capacity - 1u;
        uint32_t log2c = 0; for (uint32_t t = capacity; t > 1; t >>= 1) ++log2c;
        shift = 32u - log2c;
        void* p = nullptr; if (posix_memalign(&p, 64, cap * sizeof(uint64_t)) != 0 || !p) std::abort();
        slots = static_cast<uint64_t*>(p); std::memset(slots, 0, cap * sizeof(uint64_t));
    }
    void insert(int32_t key, uint8_t promo) {
        if (key == 0) return;
        uint32_t uk = static_cast<uint32_t>(key), idx = (uk * hash_mult) >> shift;
        uint64_t packed = (static_cast<uint64_t>(promo) << 32) | static_cast<uint64_t>(uk);
        while (true) {
            uint64_t s = slots[idx];
            if (static_cast<uint32_t>(s) == 0 || static_cast<uint32_t>(s) == uk) { slots[idx] = packed; return; }
            idx = (idx + 1u) & mask;
        }
    }
    HJTableView view() const { return HJTableView{slots, mask, shift, hash_mult, capacity, {0,0,0,0,0}}; }
};

struct RadixHT {
    uint32_t radix_bits = 8, num_parts = 256;
    uint32_t hash_mult = OURO_HJ_DEFAULT_MULT, inner_mult = OURO_HJ_INNER_MULT_VAL;
    std::vector<CompactHT> parts;
    void build(const int32_t* p_partkey, const uint8_t* p_promo, size_t n, uint32_t bits) {
        radix_bits = bits; num_parts = 1u << bits;
        const uint32_t rshift = 32u - bits;
        std::vector<uint32_t> counts(num_parts, 0);
        zig_v23_radix_hist(p_partkey, n, hash_mult, bits, counts.data());
        parts.clear(); parts.resize(num_parts);
        for (uint32_t p = 0; p < num_parts; ++p) parts[p].allocate_for(counts[p], inner_mult);
        for (size_t i = 0; i < n; ++i) {
            uint32_t pid = (static_cast<uint32_t>(p_partkey[i]) * hash_mult) >> rshift;
            parts[pid].insert(p_partkey[i], p_promo[i]);
        }
    }
};

class HJAdaptiveEngine {
public:
    RuntimeCaps caps{};
    QsbrRing<HJDenseKernelFn> ring_dense_allpass{};
    QsbrRing<HJDenseKernelFn> ring_dense_filtered{};
    QsbrRing<HJDenseKernelFn> ring_dense_skip{};
    QsbrRing<HJRadixKernelFn> ring_radix_allpass{};
    QsbrRing<HJRadixKernelFn> ring_direct_allpass{};

    int32_t init(int32_t min_key = 1, uint32_t span = 1000000,
                 int32_t date_lo = OURO_HJ_DATE_LO, int32_t date_hi = OURO_HJ_DATE_HI) {
        caps = detect_caps();
        min_key_ = min_key; span_ = span; date_lo_ = date_lo; date_hi_ = date_hi;
        if (!caps.usable_avx512()) return OURO_OK;
        int32_t rc = ring_dense_allpass.init(); if (rc) return rc;
        rc = ring_dense_filtered.init(); if (rc) return rc;
        rc = ring_dense_skip.init(); if (rc) return rc;
        rc = ring_radix_allpass.init(); if (rc) return rc;
        rc = ring_direct_allpass.init(); if (rc) return rc;
        return recompile_dense(min_key, span, date_lo, date_hi);
    }

    int32_t recompile_dense(int32_t min_key, uint32_t span, int32_t date_lo, int32_t date_hi) {
        min_key_ = min_key; span_ = span; date_lo_ = date_lo; date_hi_ = date_hi;
        if (!caps.usable_avx512()) return OURO_OK;
        auto publish_retry = [&](auto&& emit_fn, auto& ring) -> int32_t {
            std::vector<uint8_t> code;
            for (int attempt = 0; attempt < 8; ++attempt) {
                int32_t rc = emit_fn(code);
                if (rc != OURO_OK) return rc;
                rc = ring.swap_in(code.data(), code.size());
                if (rc != OURO_ERR_GADGET_DETECTED) return rc;
            }
            return OURO_ERR_GADGET_DETECTED;
        };
        int32_t rc = publish_retry([&](auto& c) { return compile_hj_dense_avx512(HJFilterMode::AllPass, min_key, span, date_lo, date_hi, c); }, ring_dense_allpass);
        if (rc) return rc;
        rc = publish_retry([&](auto& c) { return compile_hj_dense_avx512(HJFilterMode::FilteredNoSkip, min_key, span, date_lo, date_hi, c); }, ring_dense_filtered);
        if (rc) return rc;
        rc = publish_retry([&](auto& c) { return compile_hj_dense_avx512(HJFilterMode::FilteredSkip, min_key, span, date_lo, date_hi, c); }, ring_dense_skip);
        if (rc) return rc;
        rc = publish_retry([&](auto& c) { return compile_hj_radix_avx512(OURO_HJ_INNER_MULT_VAL, c); }, ring_radix_allpass);
        if (rc) return rc;
        return publish_retry([&](auto& c) { return compile_hj_radix_avx512(OURO_HJ_DEFAULT_MULT, c); }, ring_direct_allpass);
    }

    bool dump_bins(const std::string& dir) const {
        if (!caps.usable_avx512()) return false;
        std::filesystem::create_directories(dir);
        auto dump = [&](const MemfdSlot& s, const char* name) {
            std::ofstream f(dir + "/" + name, std::ios::binary);
            f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
            return f.good();
        };
        return dump(ring_dense_allpass.active_slot(), "hj_dense_allpass.bin") &&
               dump(ring_dense_skip.active_slot(), "hj_dense_skip.bin") &&
               dump(ring_radix_allpass.active_slot(), "hj_radix_allpass.bin");
    }

    OURO_NO_SAN_FN static void call_dense(HJDenseKernelFn fn, const HJProbeBatch* b,
                                          const HJDenseView* d, HJResult* o, size_t s, size_t n) {
        fn(b, d, o, s, n);
    }
    OURO_NO_SAN_FN static void call_radix(HJRadixKernelFn fn, const HJProbeBatch* b,
                                          const HJTableView* h, HJResult* o, size_t s, size_t n) {
        fn(b, h, o, s, n);
    }

    static HJResult merge_results(const std::vector<HJResult>& parts) {
        HJResult t{};
        for (const auto& p : parts) {
            t.promo_rev += p.promo_rev; t.total_rev += p.total_rev;
            t.matched_rows += p.matched_rows; t.morsels_all_pass += p.morsels_all_pass;
            t.morsels_filtered += p.morsels_filtered; t.morsels_pruned += p.morsels_pruned;
            t.fast_skip_vecs += p.fast_skip_vecs; t.collisions += p.collisions;
        }
        return t;
    }

    HJResult run_dense(const HJDenseView& dv, const HJProbeBatch& batch,
                       const HJZoneMap* zms, size_t num_zms,
                       const HJPlan& plan, bool apply_date, size_t threads) const {
        const size_t nt = (threads <= 1 || batch.len < OURO_MORSEL_ROWS)
                              ? 1 : std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t total_m = std::max<size_t>(1, (batch.len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS);
        const size_t per_t = (total_m + nt - 1) / nt;
        std::vector<HJResult> outs(nt);
        auto worker = [&](size_t t) {
            const size_t s = t * per_t * OURO_MORSEL_ROWS;
            const size_t e = std::min(batch.len, (t + 1) * per_t * OURO_MORSEL_ROWS);
            if (s >= e) return;
            HJResult& out = outs[t];
            if (!caps.usable_avx512()) {
                scalar_hj_dense(&batch, &dv, &out, s, e - s, plan.date_lo, plan.date_hi, apply_date);
                return;
            }
            HJDenseKernelFn fn_ap = ring_dense_allpass.acquire(t);
            HJDenseKernelFn fn_sk = ring_dense_skip.acquire(t);
            const size_t fm = s / OURO_MORSEL_ROWS, lm = (e - 1) / OURO_MORSEL_ROWS;
            for (size_t m = fm; m <= lm && (num_zms == 0 || m < num_zms); ++m) {
                const size_t ms = std::max(s, m * OURO_MORSEL_ROWS);
                const size_t me = std::min(e, (m + 1) * OURO_MORSEL_ROWS);
                if (!apply_date) {
                    ++out.morsels_all_pass;
                    call_dense(fn_ap, &batch, &dv, &out, ms, me - ms);
                } else {
                    uint32_t cls = (plan.enable_zone_map && zms)
                                       ? zig_v23_morsel_classify(&zms[m], plan.date_lo, plan.date_hi)
                                       : OURO_HJ_ZM_MIXED;
                    if (cls == OURO_HJ_ZM_ALL_SKIP) ++out.morsels_pruned;
                    else if (cls == OURO_HJ_ZM_ALL_PASS) { ++out.morsels_all_pass; call_dense(fn_ap, &batch, &dv, &out, ms, me - ms); }
                    else { ++out.morsels_filtered; call_dense(fn_sk, &batch, &dv, &out, ms, me - ms); }
                }
            }
            ring_dense_allpass.release(t);
            ring_dense_skip.release(t);
        };
        if (nt == 1) { worker(0); return outs[0]; }
        std::vector<std::thread> pool; pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
        return merge_results(outs);
    }

    HJResult run_direct(const CompactHT& ht, const HJProbeBatch& batch,
                        const HJZoneMap* zms, size_t num_zms,
                        const HJPlan& plan, bool apply_date, size_t threads) const {
        const size_t nt = (threads <= 1 || batch.len < OURO_MORSEL_ROWS)
                              ? 1 : std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t total_m = std::max<size_t>(1, (batch.len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS);
        const size_t per_t = (total_m + nt - 1) / nt;
        std::vector<HJResult> outs(nt);
        const HJTableView tv = ht.view();
        auto worker = [&](size_t t) {
            const size_t s = t * per_t * OURO_MORSEL_ROWS;
            const size_t e = std::min(batch.len, (t + 1) * per_t * OURO_MORSEL_ROWS);
            if (s >= e) return;
            HJResult& out = outs[t];
            if (!caps.usable_avx512()) {
                scalar_hj_oa(&batch, &tv, &out, s, e - s, plan.date_lo, plan.date_hi, apply_date);
                return;
            }
            HJRadixKernelFn fn = ring_direct_allpass.acquire(t);
            const size_t fm = s / OURO_MORSEL_ROWS, lm = (e - 1) / OURO_MORSEL_ROWS;
            for (size_t m = fm; m <= lm && (num_zms == 0 || m < num_zms); ++m) {
                const size_t ms = std::max(s, m * OURO_MORSEL_ROWS);
                const size_t me = std::min(e, (m + 1) * OURO_MORSEL_ROWS);
                if (!apply_date) {
                    ++out.morsels_all_pass;
                    call_radix(fn, &batch, &tv, &out, ms, me - ms);
                } else {
                    uint32_t cls = (plan.enable_zone_map && zms)
                                       ? zig_v23_morsel_classify(&zms[m], plan.date_lo, plan.date_hi)
                                       : OURO_HJ_ZM_MIXED;
                    if (cls == OURO_HJ_ZM_ALL_SKIP) ++out.morsels_pruned;
                    else if (cls == OURO_HJ_ZM_ALL_PASS) { ++out.morsels_all_pass; call_radix(fn, &batch, &tv, &out, ms, me - ms); }
                    else { ++out.morsels_filtered; scalar_hj_oa(&batch, &tv, &out, ms, me - ms, plan.date_lo, plan.date_hi, true); }
                }
            }
            ring_direct_allpass.release(t);
        };
        if (nt == 1) { worker(0); return outs[0]; }
        std::vector<std::thread> pool; pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
        return merge_results(outs);
    }

    HJResult run_radix(const RadixHT& rht, const HJProbeBatch& batch,
                       const HJZoneMap* zms, size_t num_zms,
                       const HJPlan& plan, bool apply_date, size_t threads) const {
        const size_t nt = (threads <= 1 || batch.len < OURO_MORSEL_ROWS)
                              ? 1 : std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t total_m = std::max<size_t>(1, (batch.len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS);
        const size_t per_t = (total_m + nt - 1) / nt;
        std::vector<HJResult> outs(nt);
        auto worker = [&](size_t t) {
            const size_t s = t * per_t * OURO_MORSEL_ROWS;
            const size_t e = std::min(batch.len, (t + 1) * per_t * OURO_MORSEL_ROWS);
            if (s >= e) return;
            static constexpr size_t STAGE_CAP = 512;
            const uint32_t np = rht.num_parts, mult = rht.hash_mult, rshift = 32u - rht.radix_bits;
            struct alignas(64) StageBuf { int32_t keys[STAGE_CAP], prices[STAGE_CAP], discs[STAGE_CAP]; size_t len = 0; };
            std::vector<StageBuf> stage(np);
            HJResult& out = outs[t];
            const bool avx = caps.usable_avx512();
            HJRadixKernelFn fn = avx ? ring_radix_allpass.acquire(t) : nullptr;
            auto flush = [&](uint32_t pid) {
                StageBuf& sb = stage[pid]; if (sb.len == 0) return;
                HJProbeBatch b{sb.keys, nullptr, sb.prices, sb.discs, sb.len, {0,0,0}};
                HJTableView tv = rht.parts[pid].view();
                if (avx) call_radix(fn, &b, &tv, &out, 0, sb.len);
                else scalar_hj_oa(&b, &tv, &out, 0, sb.len, plan.date_lo, plan.date_hi, false);
                sb.len = 0;
            };
            const size_t fm = s / OURO_MORSEL_ROWS, lm = (e - 1) / OURO_MORSEL_ROWS;
            for (size_t m = fm; m <= lm && (num_zms == 0 || m < num_zms); ++m) {
                const size_t ms = std::max(s, m * OURO_MORSEL_ROWS);
                const size_t me = std::min(e, (m + 1) * OURO_MORSEL_ROWS);
                uint32_t cls = apply_date && plan.enable_zone_map && zms
                                   ? zig_v23_morsel_classify(&zms[m], plan.date_lo, plan.date_hi)
                                   : (apply_date ? OURO_HJ_ZM_MIXED : OURO_HJ_ZM_ALL_PASS);
                if (cls == OURO_HJ_ZM_ALL_SKIP) { ++out.morsels_pruned; continue; }
                for (size_t i = ms; i < me; ++i) {
                    if (cls == OURO_HJ_ZM_MIXED) {
                        int32_t d = batch.l_shipdate[i];
                        if (d < plan.date_lo || d >= plan.date_hi) continue;
                    }
                    int32_t k = batch.l_partkey[i];
                    uint32_t pid = (static_cast<uint32_t>(k) * mult) >> rshift;
                    StageBuf& sb = stage[pid];
                    sb.keys[sb.len] = k; sb.prices[sb.len] = batch.l_extendedprice[i]; sb.discs[sb.len] = batch.l_discount[i];
                    if (++sb.len == STAGE_CAP) flush(pid);
                }
            }
            for (uint32_t pid = 0; pid < np; ++pid) flush(pid);
            if (avx) ring_radix_allpass.release(t);
        };
        if (nt == 1) { worker(0); return outs[0]; }
        std::vector<std::thread> pool; pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
        return merge_results(outs);
    }

private:
    int32_t  min_key_ = 1;
    uint32_t span_ = 1000000;
    int32_t  date_lo_ = OURO_HJ_DATE_LO;
    int32_t  date_hi_ = OURO_HJ_DATE_HI;
};

} // namespace ouro::v23

#endif // OUROBOROS_EVO_V2_3_HJ_DENSE_JIT_HPP
