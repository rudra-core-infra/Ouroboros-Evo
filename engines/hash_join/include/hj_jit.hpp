#ifndef OUROBOROS_EVO_V2_HJ_JIT_HPP
#define OUROBOROS_EVO_V2_HJ_JIT_HPP

#include "ir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <unistd.h>

#if defined(__linux__) && !defined(F_ADD_SEALS)
#include <linux/fcntl.h>
#endif

namespace ouro::hj {

using HJKernelFn = void (*)(
    const HJProbeBatch* batch,
    const HJTableView*  ht,
    HJResult*           out,
    size_t              start,
    size_t              count);

enum class HJMode : uint8_t {
    AllPass        = 0,
    FilteredNoSkip = 1,
    FilteredSkip   = 2,
};

struct RuntimeCaps {
    bool avx512f = false;
    bool avx512dq = false;
    bool avx512bw = false;
    bool avx512vl = false;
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
    const bool os_avx512 = (xlo & 0xE6u) == 0xE6u;
    if (!os_avx512) return c;
    cpuid(7, 0, eax, ebx, ecx, edx);
    c.avx512f  = (ebx & (1u << 16)) != 0;
    c.avx512dq = (ebx & (1u << 17)) != 0;
    c.avx512bw = (ebx & (1u << 30)) != 0;
    c.avx512vl = (ebx & (1u << 31)) != 0;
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

/* Sealed dual-mapped RW/RX memfd slot (mprotect=0, rwx=0, seals=0x7) */
class MemfdSlot {
public:
    MemfdSlot() = default;
    ~MemfdSlot() { release(); }

    MemfdSlot(const MemfdSlot&) = delete;
    MemfdSlot& operator=(const MemfdSlot&) = delete;

    int32_t init(size_t size_bytes = OURO_SLOT_SIZE) {
        release();
        size_ = size_bytes;
        fd_ = memfd_create("ouro_hj_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd_ < 0) return OURO_ERR_MMAP_FAIL;
        if (ftruncate(fd_, static_cast<off_t>(size_)) != 0) {
            release();
            return OURO_ERR_MMAP_FAIL;
        }
        if (fcntl(fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0) {
            release();
            return OURO_ERR_SEAL_FAIL;
        }
        rw_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (rw_ == MAP_FAILED) {
            rw_ = nullptr;
            release();
            return OURO_ERR_MMAP_FAIL;
        }
        rx_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0));
        if (rx_ == MAP_FAILED) {
            rx_ = nullptr;
            release();
            return OURO_ERR_MMAP_FAIL;
        }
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

    HJKernelFn fn() const { return reinterpret_cast<HJKernelFn>(rx_); }
    const uint8_t* rw() const { return rw_; }
    const uint8_t* rx() const { return rx_; }
    size_t code_len() const { return code_len_; }
    int fd() const { return fd_; }

    int seals() const {
        if (fd_ < 0) return -1;
        return fcntl(fd_, F_GET_SEALS);
    }

    void release() {
        if (rx_) {
            munmap(rx_, size_);
            rx_ = nullptr;
        }
        if (rw_) {
            munmap(rw_, size_);
            rw_ = nullptr;
        }
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
        size_ = 0;
        code_len_ = 0;
    }

private:
    int      fd_ = -1;
    uint8_t* rw_ = nullptr;
    uint8_t* rx_ = nullptr;
    size_t   size_ = 0;
    size_t   code_len_ = 0;
};

/* Lock-free 4-slot 64B-isolated QSBR code ring */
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

        // Wait until no reader holds the target slot's epoch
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

    HJKernelFn acquire(size_t reader_id) const {
        const size_t rid = reader_id % OURO_MAX_READERS;
        const uint64_t ep = global_epoch_.load(std::memory_order_acquire);
        readers_[rid].epoch.store(ep, std::memory_order_release);
        const size_t idx = active_idx_.load(std::memory_order_acquire);
        return slots_[idx].fn();
    }

    void release(size_t reader_id) const {
        const size_t rid = reader_id % OURO_MAX_READERS;
        readers_[rid].epoch.store(0, std::memory_order_release);
    }

    const MemfdSlot& active_slot() const {
        return slots_[active_idx_.load(std::memory_order_acquire)];
    }

private:
    struct alignas(64) ReaderSlot {
        std::atomic<uint64_t> epoch{0};
    };

    std::array<MemfdSlot, OURO_NUM_SLOTS>   slots_{};
    std::array<std::atomic<uint64_t>, OURO_NUM_SLOTS> epochs_{};
    mutable std::array<ReaderSlot, OURO_MAX_READERS>  readers_{};
    std::atomic<size_t>   active_idx_{0};
    size_t                next_idx_{1};
    std::atomic<uint64_t> global_epoch_{1};
};

/* Compact x86-64 + VEX + EVEX Assembler */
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
    void u64(uint64_t v) {
        u32(static_cast<uint32_t>(v));
        u32(static_cast<uint32_t>(v >> 32));
    }
    size_t pos() const { return buf.size(); }

    void patch_rel32(size_t disp_pos, size_t target_pos) {
        int32_t rel = static_cast<int32_t>(static_cast<ptrdiff_t>(target_pos) -
                                           static_cast<ptrdiff_t>(disp_pos + 4));
        uint32_t u = 0;
        std::memcpy(&u, &rel, 4);
        buf[disp_pos + 0] = static_cast<uint8_t>(u);
        buf[disp_pos + 1] = static_cast<uint8_t>(u >> 8);
        buf[disp_pos + 2] = static_cast<uint8_t>(u >> 16);
        buf[disp_pos + 3] = static_cast<uint8_t>(u >> 24);
    }

    size_t jcc_rel32(uint8_t cc) {
        u8(0x0F); u8(static_cast<uint8_t>(0x80 | cc));
        size_t p = pos(); u32(0); return p;
    }
    size_t jmp_rel32() {
        u8(0xE9);
        size_t p = pos(); u32(0); return p;
    }

    // GPR numbering: rax=0, rcx=1, rdx=2, rbx=3, rsp=4, rbp=5, rsi=6, rdi=7, r8=8..r15=15
    void rex(bool w, int reg, int idx, int rm) {
        uint8_t r = static_cast<uint8_t>(0x40 | (w ? 8 : 0) |
                                         ((reg >> 3) << 2) |
                                         ((idx >> 3) << 1) |
                                         (rm >> 3));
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

    void mov_rr64(int dst, int src) { rex(true, src, 0, dst); u8(0x89); u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7))); }
    void mov_ri32(int dst, uint32_t imm) { if (dst >= 8) u8(0x41); u8(static_cast<uint8_t>(0xB8 | (dst & 7))); u32(imm); }
    void xor_rr32(int dst, int src) { rex(false, src, 0, dst); u8(0x31); u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7))); }
    void xor_ri32(int dst, uint32_t imm) { rex(false, 0, 0, dst); u8(0x81); u8(static_cast<uint8_t>(0xF0 | (dst & 7))); u32(imm); }
    void add_rr64(int dst, int src) { rex(true, src, 0, dst); u8(0x01); u8(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7))); }
    void add_ri64(int dst, int32_t imm) {
        rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xC0 | (dst & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xC0 | (dst & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void sub_ri64(int dst, int32_t imm) {
        rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xE8 | (dst & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xE8 | (dst & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void and_ri64(int dst, int8_t imm) { rex(true, 0, 0, dst); u8(0x83); u8(static_cast<uint8_t>(0xE0 | (dst & 7))); u8(static_cast<uint8_t>(imm)); }
    void cmp_rr64(int a, int b) { rex(true, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_rr32(int a, int b) { rex(false, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_ri32(int a, int32_t imm) {
        rex(false, 0, 0, a);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xF8 | (a & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xF8 | (a & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void test_rr32(int a, int b) { rex(false, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void shr_ri64(int dst, uint8_t imm) { rex(true, 0, 0, dst); u8(0xC1); u8(static_cast<uint8_t>(0xE8 | (dst & 7))); u8(imm); }
    void bsf_rr32(int dst, int src) { rex(false, dst, 0, src); u8(0x0F); u8(0xBC); u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7))); }
    void btr_rr32(int dst, int bit) { rex(false, bit, 0, dst); u8(0x0F); u8(0xB3); u8(static_cast<uint8_t>(0xC0 | ((bit & 7) << 3) | (dst & 7))); }
    void popcnt_rr32(int dst, int src) { u8(0xF3); rex(false, dst, 0, src); u8(0x0F); u8(0xB8); u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7))); }

    void load_m64(int dst, int base, int32_t disp) { rex(true, dst, 0, base); u8(0x8B); modrm_disp(dst, base, disp); }
    void load_m32(int dst, int base, int32_t disp) { rex(false, dst, 0, base); u8(0x8B); modrm_disp(dst, base, disp); }
    void store_m64(int base, int32_t disp, int src) { rex(true, src, 0, base); u8(0x89); modrm_disp(src, base, disp); }
    void store_m32(int base, int32_t disp, int src) { rex(false, src, 0, base); u8(0x89); modrm_disp(src, base, disp); }
    void add_m64_r(int base, int32_t disp, int src) { rex(true, src, 0, base); u8(0x01); modrm_disp(src, base, disp); }
    void and_r32_m(int dst, int base, int32_t disp) { rex(false, dst, 0, base); u8(0x23); modrm_disp(dst, base, disp); }
    void load_sib_m64(int dst, int base, int idx, uint8_t scale, int32_t disp = 0) {
        rex(true, dst, idx, base); u8(0x8B); modrm_sib(dst, base, idx, scale, disp);
    }
    void load_sib_m32(int dst, int base, int idx, uint8_t scale, int32_t disp = 0) {
        rex(false, dst, idx, base); u8(0x8B); modrm_sib(dst, base, idx, scale, disp);
    }
    void lea_disp64(int dst, int base, int32_t disp) { rex(true, dst, 0, base); u8(0x8D); modrm_disp(dst, base, disp); }

    // VEX k-mask helpers
    void kmovw_kr(int k, int gpr) {
        u8(0xC5); u8(0xF8); u8(0x92);
        u8(static_cast<uint8_t>(0xC0 | ((k & 7) << 3) | (gpr & 7)));
    }
    void kmovw_rk(int gpr, int k) {
        u8(0xC5); u8(0xF8); u8(0x93);
        u8(static_cast<uint8_t>(0xC0 | ((gpr & 7) << 3) | (k & 7)));
    }
    void kmovw_kk(int dst, int src) {
        u8(0xC5); u8(0xF8); u8(0x90);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7)));
    }
    void korw(int dst, int a, int b) {
        u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x45);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void kandnw(int dst, int a, int b) {
        u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x42);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void kshiftrw(int dst, int src, uint8_t imm) {
        u8(0xC4); u8(0xE3); u8(0xF9); u8(0x30);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (src & 7)));
        u8(imm);
    }

    // EVEX prefix emitters
    // Reg-reg: EVEX.X encodes ~rm[4] (Intel SDM Vol. 2A 2.6.1)
    void evex_rr(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll,
                 int reg, int vvvv, int rm, uint8_t k = 0, uint8_t z = 0) {
        uint8_t p0 = static_cast<uint8_t>(
            ((((reg >> 3) & 1) ^ 1) << 7) |
            ((((rm  >> 4) & 1) ^ 1) << 6) |
            ((((rm  >> 3) & 1) ^ 1) << 5) |
            ((((reg >> 4) & 1) ^ 1) << 4) |
            (mm & 3));
        uint8_t p1 = static_cast<uint8_t>(
            ((w & 1) << 7) |
            (((~vvvv) & 0xF) << 3) |
            0x04 |
            (pp & 3));
        uint8_t p2 = static_cast<uint8_t>(
            ((z & 1) << 7) |
            ((ll & 3) << 5) |
            ((((vvvv >> 4) & 1) ^ 1) << 3) |
            (k & 7));
        u8(0x62); u8(p0); u8(p1); u8(p2);
    }

    // SIB memory addressing (including VSIB gather)
    void evex_sib(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll,
                  int reg, int vvvv, int base, int idx, uint8_t k = 0, uint8_t z = 0) {
        uint8_t p0 = static_cast<uint8_t>(
            ((((reg  >> 3) & 1) ^ 1) << 7) |
            ((((idx  >> 3) & 1) ^ 1) << 6) |
            ((((base >> 3) & 1) ^ 1) << 5) |
            ((((reg  >> 4) & 1) ^ 1) << 4) |
            (mm & 3));
        uint8_t p1 = static_cast<uint8_t>(
            ((w & 1) << 7) |
            (((~vvvv) & 0xF) << 3) |
            0x04 |
            (pp & 3));
        uint8_t p2 = static_cast<uint8_t>(
            ((z & 1) << 7) |
            ((ll & 3) << 5) |
            ((((idx >> 4) & 1) ^ 1) << 3) |
            (k & 7));
        u8(0x62); u8(p0); u8(p1); u8(p2);
    }

    // [base + disp] memory addressing (non-SIB)
    void evex_mem(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll,
                  int reg, int vvvv, int base, uint8_t k = 0, uint8_t z = 0) {
        uint8_t p0 = static_cast<uint8_t>(
            ((((reg  >> 3) & 1) ^ 1) << 7) |
            (1u << 6) |
            ((((base >> 3) & 1) ^ 1) << 5) |
            ((((reg  >> 4) & 1) ^ 1) << 4) |
            (mm & 3));
        uint8_t p1 = static_cast<uint8_t>(
            ((w & 1) << 7) |
            (((~vvvv) & 0xF) << 3) |
            0x04 |
            (pp & 3));
        uint8_t p2 = static_cast<uint8_t>(
            ((z & 1) << 7) |
            ((ll & 3) << 5) |
            ((((vvvv >> 4) & 1) ^ 1) << 3) |
            (k & 7));
        u8(0x62); u8(p0); u8(p1); u8(p2);
    }

    // AVX-512F/DQ instructions
    void vpxorq_z(int dst, int a, int b) {
        evex_rr(1, 1, 1, 2, dst, a, b); u8(0xEF);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void vpbroadcastd_zr(int z_dst, int gpr) {
        evex_rr(2, 1, 0, 2, z_dst, 0, gpr); u8(0x7C);
        u8(static_cast<uint8_t>(0xC0 | ((z_dst & 7) << 3) | (gpr & 7)));
    }
    void vpbroadcastq_zr(int z_dst, int gpr) {
        evex_rr(2, 1, 1, 2, z_dst, 0, gpr); u8(0x7C);
        u8(static_cast<uint8_t>(0xC0 | ((z_dst & 7) << 3) | (gpr & 7)));
    }
    void vmovd_xr(int xmm_dst, int gpr32) {
        u8(0xC5);
        // VEX.128.66.0F.W0 6E /r (use 3-byte VEX for xmm8..xmm15 / r8..r15)
        uint8_t r = static_cast<uint8_t>((((xmm_dst >> 3) & 1) ^ 1) << 7);
        uint8_t b = static_cast<uint8_t>((((gpr32 >> 3) & 1) ^ 1) << 5);
        buf.pop_back(); // replace C5 with C4
        u8(0xC4); u8(static_cast<uint8_t>(r | 0x40 | b | 1)); u8(0x79); u8(0x6E);
        u8(static_cast<uint8_t>(0xC0 | ((xmm_dst & 7) << 3) | (gpr32 & 7)));
    }
    void vmovdqu32_load_z(int z_dst, int base, int idx, uint8_t scale, uint8_t k = 0, uint8_t z = 0) {
        evex_sib(1, 2, 0, 2, z_dst, 0, base, idx, k, z); u8(0x6F);
        modrm_sib(z_dst, base, idx, scale, 0);
    }
    void vmovdqa64_store_rsp(int32_t disp, int z_src) {
        evex_mem(1, 1, 1, 2, z_src, 0, 4); u8(0x7F);
        modrm_disp(z_src, 4, disp); // EVEX disp8*64 handled below: use 0 or disp8*64!
    }
    // Note: EVEX compressed displacement for 512-bit = disp / 64 when aligned!
    void vmovdqa64_store_rsp64(int32_t byte_off, int z_src) {
        evex_mem(1, 1, 1, 2, z_src, 0, 4); u8(0x7F);
        if (byte_off == 0) {
            u8(static_cast<uint8_t>(((z_src & 7) << 3) | 4)); u8(0x24);
        } else {
            u8(static_cast<uint8_t>(0x40 | ((z_src & 7) << 3) | 4)); u8(0x24);
            u8(static_cast<uint8_t>(byte_off / 64));
        }
    }
    void vmovdqa_store_ymm_rsp(int32_t byte_off, int y_src) {
        // VEX.256.66.0F 7F /r (supports ymm0..ymm7 directly via 2-byte VEX)
        u8(0xC5); u8(0xFD); u8(0x7F);
        if (byte_off == 0) {
            u8(static_cast<uint8_t>(((y_src & 7) << 3) | 4)); u8(0x24);
        } else if (byte_off >= -128 && byte_off <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((y_src & 7) << 3) | 4)); u8(0x24);
            u8(static_cast<uint8_t>(byte_off));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((y_src & 7) << 3) | 4)); u8(0x24);
            u32(static_cast<uint32_t>(byte_off));
        }
    }
    void vmovdqa64_load_rsp64(int z_dst, int32_t byte_off) {
        evex_mem(1, 1, 1, 2, z_dst, 0, 4); u8(0x6F);
        if (byte_off == 0) {
            u8(static_cast<uint8_t>(((z_dst & 7) << 3) | 4)); u8(0x24);
        } else {
            u8(static_cast<uint8_t>(0x40 | ((z_dst & 7) << 3) | 4)); u8(0x24);
            u8(static_cast<uint8_t>(byte_off / 64));
        }
    }
    void vpmulld_z(int dst, int a, int b) {
        evex_rr(2, 1, 0, 2, dst, a, b); u8(0x40);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void vpsrld_zx(int dst, int src, int xmm_cnt) {
        evex_rr(1, 1, 0, 2, dst, src, xmm_cnt); u8(0xD2);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (xmm_cnt & 7)));
    }
    void vpsrlq_zi(int dst, int src, uint8_t imm) {
        evex_rr(1, 1, 1, 2, 2, dst, src); u8(0x73);
        u8(static_cast<uint8_t>(0xC0 | (2 << 3) | (src & 7))); u8(imm);
    }
    void vpsubd_z(int dst, int a, int b) {
        evex_rr(1, 1, 0, 2, dst, a, b); u8(0xFA);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void vpandq_z(int dst, int a, int b) {
        evex_rr(1, 1, 1, 2, dst, a, b); u8(0xDB);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void vpaddq_z(int dst, int a, int b, uint8_t k = 0) {
        evex_rr(1, 1, 1, 2, dst, a, b, k, 0); u8(0xD4);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void vpmovsxdq_zy(int z_dst, int y_src) {
        evex_rr(2, 1, 0, 2, z_dst, 0, y_src); u8(0x25);
        u8(static_cast<uint8_t>(0xC0 | ((z_dst & 7) << 3) | (y_src & 7)));
    }
    void vpmovzxdq_zy(int z_dst, int y_src) {
        evex_rr(2, 1, 0, 2, z_dst, 0, y_src); u8(0x35);
        u8(static_cast<uint8_t>(0xC0 | ((z_dst & 7) << 3) | (y_src & 7)));
    }
    void vpmuldq_z(int dst, int a, int b) {
        evex_rr(2, 1, 1, 2, dst, a, b); u8(0x28);
        u8(static_cast<uint8_t>(0xC0 | ((dst & 7) << 3) | (b & 7)));
    }
    void vextracti32x8_yz(int y_dst, int z_src, uint8_t imm) {
        // EVEX.512.66.0F3A.W0 3B /r ib (dst is rm!)
        evex_rr(3, 1, 0, 2, z_src, 0, y_dst); u8(0x3B);
        u8(static_cast<uint8_t>(0xC0 | ((z_src & 7) << 3) | (y_dst & 7))); u8(imm);
    }
    void vpgatherdq_z(int z_dst, uint8_t k, int base, int y_idx) {
        // EVEX.512.66.0F38.W1 90 /vsib (k != 0, z = 0, z_dst != y_idx)
        evex_sib(2, 1, 1, 2, z_dst, 0, base, y_idx, k, 0); u8(0x90);
        modrm_sib(z_dst, base, y_idx, 8, 0);
    }
    void vpcmpd_k(int k_dst, int a, int b, uint8_t imm, uint8_t k_mask = 0) {
        evex_rr(3, 1, 0, 2, k_dst, a, b, k_mask, 0); u8(0x1F);
        u8(static_cast<uint8_t>(0xC0 | ((k_dst & 7) << 3) | (b & 7))); u8(imm);
    }
    void vpcmpeqq_k(int k_dst, int a, int b, uint8_t k_mask = 0) {
        evex_rr(2, 1, 1, 2, k_dst, a, b, k_mask, 0); u8(0x29);
        u8(static_cast<uint8_t>(0xC0 | ((k_dst & 7) << 3) | (b & 7)));
    }
    void vptestmq_k(int k_dst, int a, int b, uint8_t k_mask = 0) {
        evex_rr(2, 1, 1, 2, k_dst, a, b, k_mask, 0); u8(0x27);
        u8(static_cast<uint8_t>(0xC0 | ((k_dst & 7) << 3) | (b & 7)));
    }
    void vzeroupper() { u8(0xC5); u8(0xF8); u8(0x77); }
};

/*
 * Emit one 8-lane half of the TPC-H Q14 vpgatherdq probe + fused revenue aggregate.
 * Registers preserved across call: r8..r15, rbx, rbp, zmm0..zmm3, zmm24..zmm31, xmm15, k1.
 * Inputs:
 *   is_hi = false: ymm0=keys, ymm1=idx, ymm2=prices, ymm3=(100-disc)
 *   is_hi = true : extracted from upper 256b of zmm0..zmm3 into ymm4..ymm7
 *   k4           : active lane mask (bits 0..7)
 */
inline void emit_half_probe(AsmBuf& a, bool is_hi) {
    const int y_k = is_hi ? 4 : 0;
    const int y_i = is_hi ? 5 : 1;
    const int y_p = is_hi ? 6 : 2;
    const int y_d = is_hi ? 7 : 3;

    if (is_hi) {
        a.vextracti32x8_yz(y_k, 0, 1);
        a.vextracti32x8_yz(y_i, 1, 1);
        a.vextracti32x8_yz(y_p, 2, 1);
        a.vextracti32x8_yz(y_d, 3, 1);
    }

    // zmm8 = (int64)price * (int64)(100 - disc)
    a.vpmovsxdq_zy(8, y_p);
    a.vpmovsxdq_zy(9, y_d);
    a.vpmuldq_z(8, 8, 9);

    // zmm9 = (uint64)key
    a.vpmovzxdq_zy(9, y_k);

    // Exclude sentinel key == 0 from active mask k4
    a.vptestmq_k(4, 9, 9, 4);

    // k2 = k4; gather 8 x uint64 slots from ht_slots (r14)
    a.kmovw_kk(2, 4);
    a.vpgatherdq_z(10, 2, 14, y_i);

    // slot_key = zmm10 & 0xFFFFFFFFULL; slot_promo = zmm10 >> 32
    a.vpandq_z(11, 10, 31);
    a.vpsrlq_zi(12, 10, 32);

    // k3 = active && slot_key == key; k5 = active && slot_key == 0 (empty)
    a.vpcmpeqq_k(3, 11, 9, 4);
    a.vpcmpeqq_k(5, 11, 13, 4);

    // Fast-path SIMD revenue aggregation (ZERO stack spill!)
    a.vpaddq_z(25, 25, 8, 3);  // total_rev += dp for matched hits
    a.vpcmpeqq_k(6, 12, 14, 3); // k6 = matched && slot_promo == 1
    a.vpaddq_z(24, 24, 8, 6);  // promo_rev += dp for promo hits

    // matched_rows += popcnt(k3)
    a.kmovw_rk(0, 3);
    a.popcnt_rr32(0, 0);
    a.add_rr64(11, 0);

    // k5 = active & ~(hit | empty)  (collision lanes requiring linear probing)
    a.korw(5, 3, 5);
    a.kandnw(5, 5, 4);
    a.kmovw_rk(0, 5);
    a.test_rr32(0, 0);
    const size_t jz_no_coll = a.jcc_rel32(4); // jz .no_coll

    // === Rare Collision Fallback (registers used: rax, rcx, rdx, rdi, rsi, r11, r14, r15) ===
    a.vmovdqa64_store_rsp64(0, 9);          // [rsp + 0]   = 8 x uint64 key
    a.vmovdqa64_store_rsp64(64, 8);         // [rsp + 64]  = 8 x int64  dp
    a.vmovdqa_store_ymm_rsp(128, y_i);      // [rsp + 128] = 8 x uint32 idx

    const size_t lbl_coll_lane = a.pos();
    a.bsf_rr32(2, 0);                       // rdx = lane index (0..7)
    a.btr_rr32(0, 2);                       // clear lane bit in eax
    a.store_m32(4, 240, 0);                 // save remaining lane mask
    a.add_ri64(6, 1);                       // collisions (rsi) += 1

    // edi = idx[rdx]; ecx = key[rdx]
    // [rsp + 128 + rdx*4]
    a.rex(false, 7, 2, 4); a.u8(0x8B);
    a.modrm_sib(7, 4, 2, 4, 128);
    // [rsp + 0 + rdx*8]
    a.rex(false, 1, 2, 4); a.u8(0x8B);
    a.modrm_sib(1, 4, 2, 8, 0);

    const size_t lbl_probe_step = a.pos();
    a.add_ri64(7, 1);                       // edi = (edi + 1) (zero-extends rdi)
    a.and_r32_m(7, 4, 256);                 // edi &= ht_mask (zero-extends rdi)
    a.load_sib_m64(0, 14, 7, 8, 0);         // rax = ht_slots[rdi]
    a.test_rr32(0, 0);                      // empty slot?
    const size_t jz_probe_done = a.jcc_rel32(4);
    a.cmp_rr32(0, 1);                       // slot_key == key?
    const size_t jne_probe_step = a.jcc_rel32(5);
    a.patch_rel32(jne_probe_step, lbl_probe_step);

    // Match! promo = rax >> 32; rdi = dp[rdx]
    a.shr_ri64(0, 32);
    a.rex(true, 7, 2, 4); a.u8(0x8B);
    a.modrm_sib(7, 4, 2, 8, 64);            // rdi = [rsp + 64 + rdx*8]
    a.add_m64_r(15, 8, 7);                  // out->total_rev += dp
    a.add_ri64(11, 1);                      // matched_rows += 1
    a.cmp_ri32(0, 1);                       // promo == 1?
    const size_t jne_probe_done = a.jcc_rel32(5);
    a.add_m64_r(15, 0, 7);                  // out->promo_rev += dp

    const size_t lbl_probe_done = a.pos();
    a.patch_rel32(jz_probe_done, lbl_probe_done);
    a.patch_rel32(jne_probe_done, lbl_probe_done);

    a.load_m32(0, 4, 240);                  // reload remaining lane mask
    a.test_rr32(0, 0);
    const size_t jnz_coll_lane = a.jcc_rel32(5);
    a.patch_rel32(jnz_coll_lane, lbl_coll_lane);

    const size_t lbl_no_coll = a.pos();
    a.patch_rel32(jz_no_coll, lbl_no_coll);
}

/* Compile AVX-512F vpgatherdq kernel with CSPRNG constant blinding */
inline int32_t compile_hj_avx512(HJMode mode, int32_t date_lo, int32_t date_hi,
                                 uint32_t hash_mult, std::vector<uint8_t>& out_code) {
    uint32_t k_lo = 0, k_hi = 0, k_mult = 0, k_100 = 0;
    if (csprng_u32(k_lo) != OURO_OK || csprng_u32(k_hi) != OURO_OK ||
        csprng_u32(k_mult) != OURO_OK || csprng_u32(k_100) != OURO_OK) {
        return OURO_ERR_RNG_FAIL;
    }

    AsmBuf a;
    // Frame setup (64B-aligned rsp for fast spill-free layout on rare collision path)
    a.push_r(5);                  // push rbp
    a.mov_rr64(5, 4);             // mov rbp, rsp
    a.push_r(3);                  // push rbx
    a.push_r(12);                 // push r12
    a.push_r(13);                 // push r13
    a.push_r(14);                 // push r14
    a.push_r(15);                 // push r15
    a.and_ri64(4, -64);           // and rsp, -64
    a.sub_ri64(4, 512);           // sub rsp, 512

    // Hoist ALL batch/table/out pointers ONCE in prologue (ZERO inner-loop [rdi reloads!)
    a.load_m64(12, 7, 0);         // r12 = batch->l_partkey
    a.load_m64(10, 7, 8);         // r10 = batch->l_shipdate
    a.load_m64(13, 7, 16);        // r13 = batch->l_extendedprice
    a.load_m64(3,  7, 24);        // rbx = batch->l_discount
    a.load_m64(14, 6, 0);         // r14 = ht->slots
    a.load_m32(0,  6, 8);         // eax = ht->mask
    a.store_m64(4, 256, 0);       // [rsp+256] = ht_mask
    a.load_m32(0,  6, 12);        // eax = ht->shift
    a.vmovd_xr(15, 0);            // xmm15 = ht->shift (dynamic per-partition shift!)
    a.mov_rr64(15, 2);            // r15 = out
    a.mov_rr64(9, 1);             // r9  = i = start
    a.add_rr64(8, 1);             // r8  = end = start + count
    a.xor_rr32(11, 11);           // r11 = matched_rows = 0
    a.xor_rr32(6, 6);             // rsi = collisions = 0
    a.store_m64(4, 264, 6);       // [rsp+264] = fast_skip_vecs = 0

    // Zero accumulators & constant vectors
    a.vpxorq_z(24, 24, 24);       // zmm24 = promo_rev accum (8 x int64)
    a.vpxorq_z(25, 25, 25);       // zmm25 = total_rev accum (8 x int64)
    a.vpxorq_z(13, 13, 13);       // zmm13 = 0 (empty slot sentinel)

    a.mov_ri32(0, 1);
    a.vpbroadcastq_zr(14, 0);     // zmm14 = 1 (promo == 1 constant)

    a.mov_ri32(0, 0xFFFFFFFFu);
    a.vpbroadcastq_zr(31, 0);     // zmm31 = 0x00000000FFFFFFFFULL

    // CSPRNG constant blinding (no literal query constants in code bytes)
    a.mov_ri32(0, 100u ^ k_100);
    a.xor_ri32(0, k_100);
    a.vpbroadcastd_zr(26, 0);     // zmm26 = 100

    a.mov_ri32(0, hash_mult ^ k_mult);
    a.xor_ri32(0, k_mult);
    a.vpbroadcastd_zr(27, 0);     // zmm27 = hash_mult

    if (mode != HJMode::AllPass) {
        uint32_t u_lo = static_cast<uint32_t>(date_lo);
        uint32_t u_hi = static_cast<uint32_t>(date_hi);
        a.mov_ri32(0, u_lo ^ k_lo);
        a.xor_ri32(0, k_lo);
        a.vpbroadcastd_zr(29, 0); // zmm29 = date_lo

        a.mov_ri32(0, u_hi ^ k_hi);
        a.xor_ri32(0, k_hi);
        a.vpbroadcastd_zr(30, 0); // zmm30 = date_hi
    }

    // === Main 16-lane Loop ===
    const size_t lbl_loop = a.pos();
    a.cmp_rr64(9, 8);
    const size_t jge_done = a.jcc_rel32(0x0D); // jge .done

    // Compute tail mask k1 (16 bits): rax = end - i
    a.mov_rr64(0, 8);
    a.rex(true, 9, 0, 0); a.u8(0x29); a.u8(0xC8); // sub rax, r9
    a.cmp_ri32(0, 16);
    const size_t jge_full = a.jcc_rel32(0x0D);    // jge .full16

    // Tail mask: eax = (1u << cl) - 1
    a.mov_rr64(1, 0);             // rcx = rem (1..15)
    a.mov_ri32(0, 1);
    a.u8(0xD3); a.u8(0xE0);       // shl eax, cl
    a.sub_ri64(0, 1);             // eax -= 1
    a.kmovw_kr(1, 0);             // k1 = tail mask
    const size_t jmp_got_mask = a.jmp_rel32();

    const size_t lbl_full = a.pos();
    a.patch_rel32(jge_full, lbl_full);
    a.mov_ri32(0, 0xFFFFu);
    a.kmovw_kr(1, 0);             // k1 = 0xFFFF

    const size_t lbl_got_mask = a.pos();
    a.patch_rel32(jmp_got_mask, lbl_got_mask);

    size_t jz_fast_skip = 0;
    if (mode != HJMode::AllPass) {
        // Load l_shipdate[i..i+15] with k1{z}
        a.vmovdqu32_load_z(0, 10, 9, 4, 1, 1);
        a.vpcmpd_k(4, 0, 29, 5, 1); // k4 = (date >= date_lo) & k1
        a.vpcmpd_k(1, 0, 30, 1, 4); // k1 = (date <  date_hi) & k4
        if (mode == HJMode::FilteredSkip) {
            a.kmovw_rk(0, 1);
            a.test_rr32(0, 0);
            jz_fast_skip = a.jcc_rel32(4); // jz .fast_skip
        }
    }

    // Load 16 keys, compute 16 hash indices in 2 EVEX instructions!
    a.vmovdqu32_load_z(0, 12, 9, 4, 1, 1); // zmm0 = keys[0..15]
    a.vpmulld_z(1, 0, 27);                  // zmm1 = keys * hash_mult
    a.vpsrld_zx(1, 1, 15);                  // zmm1 = (keys * hash_mult) >> shift

    // Load 16 prices & 16 discounts, compute (100 - discount)
    a.vmovdqu32_load_z(2, 13, 9, 4, 1, 1); // zmm2 = prices[0..15]
    a.vmovdqu32_load_z(3, 3,  9, 4, 1, 1); // zmm3 = discounts[0..15]
    a.vpsubd_z(3, 26, 3);                   // zmm3 = 100 - discounts

    // Low 8 lanes (k4 = k1 & 0xFF)
    a.kmovw_rk(0, 1);
    a.u8(0x25); a.u32(0xFFu);               // and eax, 0xFF
    a.test_rr32(0, 0);
    const size_t jz_skip_lo = a.jcc_rel32(4);
    a.kmovw_kr(4, 0);
    emit_half_probe(a, false);
    const size_t lbl_skip_lo = a.pos();
    a.patch_rel32(jz_skip_lo, lbl_skip_lo);

    // High 8 lanes (k4 = k1 >> 8)
    a.kshiftrw(4, 1, 8);
    a.kmovw_rk(0, 4);
    a.test_rr32(0, 0);
    const size_t jz_skip_hi = a.jcc_rel32(4);
    emit_half_probe(a, true);
    const size_t lbl_skip_hi = a.pos();
    a.patch_rel32(jz_skip_hi, lbl_skip_hi);

    const size_t jmp_advance = a.jmp_rel32();

    if (mode == HJMode::FilteredSkip) {
        const size_t lbl_fast_skip = a.pos();
        a.patch_rel32(jz_fast_skip, lbl_fast_skip);
        a.load_m64(0, 4, 264);
        a.add_ri64(0, 1);
        a.store_m64(4, 264, 0);
    }

    const size_t lbl_advance = a.pos();
    a.patch_rel32(jmp_advance, lbl_advance);
    a.add_ri64(9, 16);
    const size_t jmp_loop = a.jmp_rel32();
    a.patch_rel32(jmp_loop, lbl_loop);

    // === Epilogue: horizontal reduce zmm24 & zmm25 into out ===
    const size_t lbl_done = a.pos();
    a.patch_rel32(jge_done, lbl_done);

    a.vmovdqa64_store_rsp64(0, 24);  // promo_rev[8]
    a.vmovdqa64_store_rsp64(64, 25); // total_rev[8]
    a.vzeroupper();

    a.xor_rr32(0, 0); // rax = sum promo
    a.xor_rr32(1, 1); // rcx = sum total
    for (int lane = 0; lane < 8; ++lane) {
        a.load_m64(2, 4, lane * 8);
        a.add_rr64(0, 2);
        a.load_m64(2, 4, 64 + lane * 8);
        a.add_rr64(1, 2);
    }
    a.add_m64_r(15, 0, 0);           // out->promo_rev += sum_promo
    a.add_m64_r(15, 8, 1);           // out->total_rev += sum_total
    a.add_m64_r(15, 16, 11);         // out->matched_rows += r11
    a.load_m64(0, 4, 264);
    a.add_m64_r(15, 48, 0);          // out->fast_skip_vecs += fast_skip_vecs
    a.add_m64_r(15, 56, 6);          // out->collisions += rsi

    // Restore callee-saved registers & frame
    a.lea_disp64(4, 5, -40);
    a.pop_r(15);
    a.pop_r(14);
    a.pop_r(13);
    a.pop_r(12);
    a.pop_r(3);
    a.pop_r(5);
    a.u8(0xC3); // ret

    out_code = std::move(a.buf);
    return OURO_OK;
}

/* Portable scalar fallback (CPUID+XGETBV safe on non-AVX-512 CPUs) */
inline void scalar_hj_kernel(const HJProbeBatch* batch, const HJTableView* ht,
                             HJResult* out, size_t start, size_t count,
                             int32_t date_lo, int32_t date_hi, bool apply_date) {
    const uint64_t* slots = ht->slots;
    const uint32_t mask = ht->mask;
    const uint32_t shift = ht->shift;
    const uint32_t mult = ht->hash_mult;
    int64_t promo = 0, total = 0;
    uint64_t matched = 0, colls = 0;
    const size_t end = start + count;
    for (size_t i = start; i < end; ++i) {
        if (apply_date) {
            int32_t d = batch->l_shipdate[i];
            if (d < date_lo || d >= date_hi) continue;
        }
        int32_t key = batch->l_partkey[i];
        if (key == 0) continue;
        uint32_t uk = static_cast<uint32_t>(key);
        uint32_t idx = (uk * mult) >> shift;
        while (true) {
            uint64_t slot = slots[idx];
            uint32_t sk = static_cast<uint32_t>(slot);
            if (sk == 0) break;
            if (sk == uk) {
                int64_t dp = static_cast<int64_t>(batch->l_extendedprice[i]) *
                             static_cast<int64_t>(100 - batch->l_discount[i]);
                total += dp;
                if ((slot >> 32) == 1u) promo += dp;
                ++matched;
                break;
            }
            idx = (idx + 1u) & mask;
            ++colls;
        }
    }
    out->promo_rev += promo;
    out->total_rev += total;
    out->matched_rows += matched;
    out->collisions += colls;
}

/* Open-addressing power-of-2 Hash Table (packed uint64_t: low32=key, high32=promo) */
struct CompactHT {
    uint64_t* slots = nullptr;
    uint32_t  capacity = 0;
    uint32_t  mask = 0;
    uint32_t  shift = 0;
    uint32_t  hash_mult = OURO_HJ_DEFAULT_MULT;

    CompactHT() = default;
    ~CompactHT() { free_mem(); }
    CompactHT(const CompactHT&) = delete;
    CompactHT& operator=(const CompactHT&) = delete;
    CompactHT(CompactHT&& o) noexcept
        : slots(o.slots), capacity(o.capacity), mask(o.mask),
          shift(o.shift), hash_mult(o.hash_mult) { o.slots = nullptr; }
    CompactHT& operator=(CompactHT&& o) noexcept {
        if (this != &o) {
            free_mem();
            slots = o.slots; capacity = o.capacity; mask = o.mask;
            shift = o.shift; hash_mult = o.hash_mult; o.slots = nullptr;
        }
        return *this;
    }

    void free_mem() {
        if (slots) { std::free(slots); slots = nullptr; }
    }

    void allocate_for(size_t count, uint32_t mult = OURO_HJ_DEFAULT_MULT) {
        free_mem();
        hash_mult = mult;
        size_t cap = 16;
        while (cap < count * 2) cap <<= 1; // load factor <= 50%
        capacity = static_cast<uint32_t>(cap);
        mask = capacity - 1u;
        uint32_t log2c = 0;
        for (uint32_t t = capacity; t > 1; t >>= 1) ++log2c;
        shift = 32u - log2c;
        void* p = nullptr;
        if (posix_memalign(&p, 64, cap * sizeof(uint64_t)) != 0 || !p) std::abort();
        slots = static_cast<uint64_t*>(p);
        std::memset(slots, 0, cap * sizeof(uint64_t));
    }

    void insert(int32_t key, uint8_t promo) {
        if (key == 0) return;
        uint32_t uk = static_cast<uint32_t>(key);
        uint32_t idx = (uk * hash_mult) >> shift;
        uint64_t packed = (static_cast<uint64_t>(promo) << 32) | static_cast<uint64_t>(uk);
        while (true) {
            uint64_t s = slots[idx];
            if (static_cast<uint32_t>(s) == 0 || static_cast<uint32_t>(s) == uk) {
                slots[idx] = packed;
                return;
            }
            idx = (idx + 1u) & mask;
        }
    }

    HJTableView view() const {
        HJTableView v{};
        v.slots = slots;
        v.mask = mask;
        v.shift = shift;
        v.hash_mult = hash_mult;
        v.capacity = capacity;
        return v;
    }
};

/* Radix-Partitioned Build Table (64 or 256 L2-resident sub-tables) */
static constexpr uint32_t OURO_HJ_INNER_MULT = 0x85EBCA6BU;

struct RadixHT {
    uint32_t radix_bits = 8;
    uint32_t num_parts  = 256;
    uint32_t hash_mult  = OURO_HJ_DEFAULT_MULT;
    uint32_t inner_mult = OURO_HJ_INNER_MULT;
    std::vector<CompactHT> parts;

    void build(const int32_t* p_partkey, const uint8_t* p_promo, size_t n,
               uint32_t bits, uint32_t mult = OURO_HJ_DEFAULT_MULT,
               uint32_t imult = OURO_HJ_INNER_MULT) {
        radix_bits = bits;
        num_parts = 1u << bits;
        hash_mult = mult;
        inner_mult = imult;
        const uint32_t rshift = 32u - bits;

        std::vector<uint32_t> counts(num_parts, 0);
        zig_hj_radix_hist(p_partkey, n, mult, bits, counts.data());

        parts.clear();
        parts.resize(num_parts);
        for (uint32_t p = 0; p < num_parts; ++p) {
            parts[p].allocate_for(counts[p], inner_mult);
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t uk = static_cast<uint32_t>(p_partkey[i]);
            uint32_t pid = (uk * mult) >> rshift;
            parts[pid].insert(p_partkey[i], p_promo[i]);
        }
    }
};

/* Main Execution Engine holding dual-mapped QSBR rings for all 3 modes + radix inner mult */
class HJEngine {
public:
    RuntimeCaps caps{};
    QsbrRing    ring_allpass{};
    QsbrRing    ring_radix_allpass{};
    QsbrRing    ring_filtered{};
    QsbrRing    ring_skip{};

    int32_t init(int32_t date_lo = OURO_HJ_DATE_LO,
                 int32_t date_hi = OURO_HJ_DATE_HI,
                 uint32_t hash_mult = OURO_HJ_DEFAULT_MULT) {
        caps = detect_caps();
        date_lo_ = date_lo;
        date_hi_ = date_hi;
        hash_mult_ = hash_mult;
        if (!caps.usable_avx512()) return OURO_OK;
        int32_t rc = ring_allpass.init();
        if (rc != OURO_OK) return rc;
        rc = ring_radix_allpass.init();
        if (rc != OURO_OK) return rc;
        rc = ring_filtered.init();
        if (rc != OURO_OK) return rc;
        rc = ring_skip.init();
        if (rc != OURO_OK) return rc;
        return recompile(date_lo, date_hi, hash_mult);
    }

    int32_t recompile(int32_t date_lo, int32_t date_hi, uint32_t hash_mult) {
        date_lo_ = date_lo;
        date_hi_ = date_hi;
        hash_mult_ = hash_mult;
        if (!caps.usable_avx512()) return OURO_OK;
        std::vector<uint8_t> code;
        int32_t rc = compile_hj_avx512(HJMode::AllPass, date_lo, date_hi, hash_mult, code);
        if (rc != OURO_OK) return rc;
        rc = ring_allpass.swap_in(code.data(), code.size());
        if (rc != OURO_OK) return rc;

        rc = compile_hj_avx512(HJMode::AllPass, date_lo, date_hi, OURO_HJ_INNER_MULT, code);
        if (rc != OURO_OK) return rc;
        rc = ring_radix_allpass.swap_in(code.data(), code.size());
        if (rc != OURO_OK) return rc;

        rc = compile_hj_avx512(HJMode::FilteredNoSkip, date_lo, date_hi, hash_mult, code);
        if (rc != OURO_OK) return rc;
        rc = ring_filtered.swap_in(code.data(), code.size());
        if (rc != OURO_OK) return rc;

        rc = compile_hj_avx512(HJMode::FilteredSkip, date_lo, date_hi, hash_mult, code);
        if (rc != OURO_OK) return rc;
        return ring_skip.swap_in(code.data(), code.size());
    }

    bool dump_bins(const std::string& dir) const {
        if (!caps.usable_avx512()) return false;
        std::filesystem::create_directories(dir);
        auto dump = [&](const MemfdSlot& s, const char* name) {
            std::ofstream f(dir + "/" + name, std::ios::binary);
            f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
            return f.good();
        };
        return dump(ring_allpass.active_slot(), "hj_allpass.bin") &&
               dump(ring_filtered.active_slot(), "hj_filtered.bin") &&
               dump(ring_skip.active_slot(), "hj_skip.bin");
    }

    OURO_NO_SAN_FN static void invoke_raw(HJKernelFn fn, const HJProbeBatch* batch,
                                          const HJTableView* ht, HJResult* out,
                                          size_t start, size_t count) {
        fn(batch, ht, out, start, count);
    }

    OURO_NO_SAN_FN void invoke_direct(const QsbrRing& ring, HJMode mode, size_t reader_id,
                                      const HJProbeBatch* batch, const HJTableView* ht,
                                      HJResult* out, size_t start, size_t count) const {
        if (!caps.usable_avx512()) {
            scalar_hj_kernel(batch, ht, out, start, count, date_lo_, date_hi_,
                             mode != HJMode::AllPass);
            return;
        }
        HJKernelFn fn = ring.acquire(reader_id);
        fn(batch, ht, out, start, count);
        ring.release(reader_id);
    }

    /* Direct L3 execution with optional zone-map morsel pruning */
    void execute_direct(const HJTableView& ht, const HJProbeBatch& batch,
                        const HJZoneMap* zms, size_t num_zms,
                        const HJPlan& plan, bool apply_date,
                        size_t start, size_t end, size_t reader_id,
                        HJResult& out) const {
        const size_t first_m = start / OURO_MORSEL_ROWS;
        const size_t last_m = (end > start) ? ((end - 1) / OURO_MORSEL_ROWS) : first_m;
        for (size_t m = first_m; m <= last_m && m < num_zms; ++m) {
            const size_t ms = std::max(start, m * OURO_MORSEL_ROWS);
            const size_t me = std::min(end, std::min(batch.len, (m + 1) * OURO_MORSEL_ROWS));
            if (me <= ms) continue;
            if (!apply_date) {
                ++out.morsels_all_pass;
                invoke_direct(ring_allpass, HJMode::AllPass, reader_id,
                              &batch, &ht, &out, ms, me - ms);
                continue;
            }
            uint32_t cls = (plan.enable_zone_map && zms)
                               ? zig_hj_morsel_classify(&zms[m], plan.date_lo, plan.date_hi)
                               : OURO_HJ_ZM_MIXED;
            if (cls == OURO_HJ_ZM_ALL_SKIP) {
                ++out.morsels_pruned;
            } else if (cls == OURO_HJ_ZM_ALL_PASS) {
                ++out.morsels_all_pass;
                invoke_direct(ring_allpass, HJMode::AllPass, reader_id,
                              &batch, &ht, &out, ms, me - ms);
            } else {
                ++out.morsels_filtered;
                if (plan.enable_fast_skip) {
                    invoke_direct(ring_skip, HJMode::FilteredSkip, reader_id,
                                  &batch, &ht, &out, ms, me - ms);
                } else {
                    invoke_direct(ring_filtered, HJMode::FilteredNoSkip, reader_id,
                                  &batch, &ht, &out, ms, me - ms);
                }
            }
        }
    }

    /*
     * Zero-Bloat Radix Staging Executor:
     * Streams probe rows into per-thread L2-friendly staging buffers (1,024 rows x 256 parts)
     * and flushes each full partition directly through the vpgatherdq AVX-512F JIT against
     * that partition's L2-hot hash table. Avoids copying 1.60 GB of lineitem!
     */
    void execute_radix(const RadixHT& rht, const HJProbeBatch& batch,
                       const HJZoneMap* zms, size_t num_zms,
                       const HJPlan& plan, bool apply_date,
                       size_t start, size_t end, size_t reader_id,
                       HJResult& out) const {
        static constexpr size_t STAGE_CAP = 512;
        const uint32_t np = rht.num_parts;
        const uint32_t mult = rht.hash_mult;
        const uint32_t rshift = 32u - rht.radix_bits;

        struct alignas(64) StageBuf {
            int32_t keys[STAGE_CAP];
            int32_t prices[STAGE_CAP];
            int32_t discs[STAGE_CAP];
            size_t  len = 0;
        };
        std::vector<StageBuf> stage(np);

        // Hoist QSBR acquire ONCE per morsel batch (eliminates thousands of atomic fences!)
        const bool use_avx512 = caps.usable_avx512();
        HJKernelFn jit_fn = use_avx512 ? ring_radix_allpass.acquire(reader_id) : nullptr;

        auto flush = [&](uint32_t pid) {
            StageBuf& s = stage[pid];
            if (s.len == 0) return;
            HJProbeBatch sb{};
            sb.l_partkey = s.keys;
            sb.l_shipdate = nullptr;
            sb.l_extendedprice = s.prices;
            sb.l_discount = s.discs;
            sb.len = s.len;
            HJTableView tv = rht.parts[pid].view();
            if (use_avx512) {
                invoke_raw(jit_fn, &sb, &tv, &out, 0, s.len);
            } else {
                scalar_hj_kernel(&sb, &tv, &out, 0, s.len, date_lo_, date_hi_, false);
            }
            s.len = 0;
        };

        const size_t first_m = start / OURO_MORSEL_ROWS;
        const size_t last_m = (end > start) ? ((end - 1) / OURO_MORSEL_ROWS) : first_m;
        for (size_t m = first_m; m <= last_m && m < num_zms; ++m) {
            const size_t ms = std::max(start, m * OURO_MORSEL_ROWS);
            const size_t me = std::min(end, std::min(batch.len, (m + 1) * OURO_MORSEL_ROWS));
            if (me <= ms) continue;

            uint32_t cls = OURO_HJ_ZM_ALL_PASS;
            if (apply_date) {
                cls = (plan.enable_zone_map && zms)
                          ? zig_hj_morsel_classify(&zms[m], plan.date_lo, plan.date_hi)
                          : OURO_HJ_ZM_MIXED;
            }
            if (cls == OURO_HJ_ZM_ALL_SKIP) {
                ++out.morsels_pruned;
                continue;
            }
            if (cls == OURO_HJ_ZM_ALL_PASS) {
                ++out.morsels_all_pass;
                for (size_t i = ms; i < me; ++i) {
                    const int32_t k = batch.l_partkey[i];
                    const uint32_t pid = (static_cast<uint32_t>(k) * mult) >> rshift;
                    StageBuf& s = stage[pid];
                    s.keys[s.len] = k;
                    s.prices[s.len] = batch.l_extendedprice[i];
                    s.discs[s.len] = batch.l_discount[i];
                    if (++s.len == STAGE_CAP) flush(pid);
                }
            } else {
                ++out.morsels_filtered;
                const int32_t dlo = plan.date_lo;
                const int32_t dhi = plan.date_hi;
                for (size_t i = ms; i < me; ++i) {
                    const int32_t d = batch.l_shipdate[i];
                    if (d < dlo || d >= dhi) continue;
                    const int32_t k = batch.l_partkey[i];
                    const uint32_t pid = (static_cast<uint32_t>(k) * mult) >> rshift;
                    StageBuf& s = stage[pid];
                    s.keys[s.len] = k;
                    s.prices[s.len] = batch.l_extendedprice[i];
                    s.discs[s.len] = batch.l_discount[i];
                    if (++s.len == STAGE_CAP) flush(pid);
                }
            }
        }
        for (uint32_t pid = 0; pid < np; ++pid) flush(pid);
        if (use_avx512) ring_radix_allpass.release(reader_id);
    }

    static HJResult merge_results(const std::vector<HJResult>& parts) {
        HJResult total{};
        for (const auto& p : parts) {
            total.promo_rev += p.promo_rev;
            total.total_rev += p.total_rev;
            total.matched_rows += p.matched_rows;
            total.morsels_all_pass += p.morsels_all_pass;
            total.morsels_filtered += p.morsels_filtered;
            total.morsels_pruned += p.morsels_pruned;
            total.fast_skip_vecs += p.fast_skip_vecs;
            total.collisions += p.collisions;
        }
        return total;
    }

    HJResult run_parallel_direct(const HJTableView& ht, const HJProbeBatch& batch,
                                 const HJZoneMap* zms, size_t num_zms,
                                 const HJPlan& plan, bool apply_date,
                                 size_t threads) const {
        if (threads <= 1 || batch.len < OURO_MORSEL_ROWS) {
            HJResult r{};
            execute_direct(ht, batch, zms, num_zms, plan, apply_date, 0, batch.len, 0, r);
            return r;
        }
        const size_t nt = std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t total_m = (batch.len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
        const size_t per_t = (total_m + nt - 1) / nt;
        std::vector<HJResult> outs(nt);
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            size_t s = t * per_t * OURO_MORSEL_ROWS;
            size_t e = std::min(batch.len, (t + 1) * per_t * OURO_MORSEL_ROWS);
            pool.emplace_back([&, t, s, e]() {
                if (s < e) execute_direct(ht, batch, zms, num_zms, plan, apply_date, s, e, t, outs[t]);
            });
        }
        for (auto& th : pool) th.join();
        return merge_results(outs);
    }

    HJResult run_parallel_radix(const RadixHT& rht, const HJProbeBatch& batch,
                                const HJZoneMap* zms, size_t num_zms,
                                const HJPlan& plan, bool apply_date,
                                size_t threads) const {
        if (threads <= 1 || batch.len < OURO_MORSEL_ROWS) {
            HJResult r{};
            execute_radix(rht, batch, zms, num_zms, plan, apply_date, 0, batch.len, 0, r);
            return r;
        }
        const size_t nt = std::min(threads, static_cast<size_t>(OURO_MAX_READERS));
        const size_t total_m = (batch.len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
        const size_t per_t = (total_m + nt - 1) / nt;
        std::vector<HJResult> outs(nt);
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            size_t s = t * per_t * OURO_MORSEL_ROWS;
            size_t e = std::min(batch.len, (t + 1) * per_t * OURO_MORSEL_ROWS);
            pool.emplace_back([&, t, s, e]() {
                if (s < e) execute_radix(rht, batch, zms, num_zms, plan, apply_date, s, e, t, outs[t]);
            });
        }
        for (auto& th : pool) th.join();
        return merge_results(outs);
    }

private:
    int32_t  date_lo_ = OURO_HJ_DATE_LO;
    int32_t  date_hi_ = OURO_HJ_DATE_HI;
    uint32_t hash_mult_ = OURO_HJ_DEFAULT_MULT;
};

} // namespace ouro::hj

#endif // OUROBOROS_EVO_V2_HJ_JIT_HPP
