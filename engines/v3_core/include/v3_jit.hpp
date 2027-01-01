#ifndef OUROBOROS_EVO_V3_1_JIT_HPP
#define OUROBOROS_EVO_V3_1_JIT_HPP

#include "v3_ir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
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

namespace ouro::v31 {

static constexpr double kPow10[19] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18,
};

struct alignas(64) V3BlockCtx {
    const uint32_t* data[OURO_V3_MAX_COLS];
    const uint64_t* null_bm[OURO_V3_MAX_COLS];
    uint64_t*       out_bitset;
    uint64_t        pad[7];
};

using V3BlockKernelFn = void (*)(
    const V3BlockCtx* ctx,
    V3AggResult*      out,
    size_t            num_blocks);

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
        if (n <= 0) return OURO_V3_ERR_RNG_FAIL;
        got += static_cast<size_t>(n);
    }
    out = val;
    return OURO_V3_OK;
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

    int32_t init(size_t size_bytes = OURO_V3_SLOT_SIZE) {
        release();
        size_ = size_bytes;
        fd_ = memfd_create("ouro_v31_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd_ < 0) return OURO_V3_ERR_MMAP_FAIL;
        if (ftruncate(fd_, static_cast<off_t>(size_)) != 0) { release(); return OURO_V3_ERR_MMAP_FAIL; }
        if (fcntl(fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0) {
            release(); return OURO_V3_ERR_SEAL_FAIL;
        }
        rw_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (rw_ == MAP_FAILED) { rw_ = nullptr; release(); return OURO_V3_ERR_MMAP_FAIL; }
        rx_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0));
        if (rx_ == MAP_FAILED) { rx_ = nullptr; release(); return OURO_V3_ERR_MMAP_FAIL; }
        std::memset(rw_, 0xCC, size_); // pre-fault pages with INT3 trap at startup
        code_len_ = 0;
        return OURO_V3_OK;
    }

    int32_t publish(const uint8_t* code, size_t len) {
        if (!rw_ || !rx_) return OURO_V3_ERR_MMAP_FAIL;
        if (len + OURO_V3_GUARD_TAIL_BYTES > size_) return OURO_V3_ERR_TOO_LARGE_CODE;
        if (scan_forbidden_gadgets(code, len)) return OURO_V3_ERR_GADGET_DETECTED;
        std::memcpy(rw_, code, len);
        const size_t wipe_end = std::min(size_, std::max(code_len_, len + OURO_V3_GUARD_TAIL_BYTES));
        if (wipe_end > len) std::memset(rw_ + len, 0xCC, wipe_end - len);
        std::atomic_thread_fence(std::memory_order_release);
        code_len_ = len;
        return OURO_V3_OK;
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
        for (size_t i = 0; i < OURO_V3_NUM_SLOTS; ++i) {
            int32_t rc = slots_[i].init(OURO_V3_SLOT_SIZE);
            if (rc != OURO_V3_OK) return rc;
            epochs_[i].store(0, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < OURO_V3_MAX_READERS; ++i) {
            readers_[i].epoch.store(0, std::memory_order_relaxed);
        }
        active_idx_.store(0, std::memory_order_relaxed);
        next_idx_ = 1;
        global_epoch_.store(1, std::memory_order_relaxed);
        return OURO_V3_OK;
    }

    int32_t swap_in(const uint8_t* code, size_t len) {
        const size_t target = next_idx_ % OURO_V3_NUM_SLOTS;
        next_idx_ = (target + 1) % OURO_V3_NUM_SLOTS;
        const uint64_t retire_ep = epochs_[target].load(std::memory_order_acquire);
        if (retire_ep != 0) {
            for (size_t r = 0; r < OURO_V3_MAX_READERS; ++r) {
                while (true) {
                    const uint64_t rep = readers_[r].epoch.load(std::memory_order_acquire);
                    if (rep == 0 || rep > retire_ep) break;
                    std::this_thread::yield();
                }
            }
        }
        int32_t rc = slots_[target].publish(code, len);
        if (rc != OURO_V3_OK) return rc;
        const uint64_t new_ep = global_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        epochs_[target].store(new_ep, std::memory_order_release);
        active_idx_.store(target, std::memory_order_release);
        return OURO_V3_OK;
    }

    FnPtr acquire(size_t reader_id) const {
        const size_t rid = reader_id % OURO_V3_MAX_READERS;
        const uint64_t ep = global_epoch_.load(std::memory_order_acquire);
        readers_[rid].epoch.store(ep, std::memory_order_release);
        const size_t idx = active_idx_.load(std::memory_order_acquire);
        return reinterpret_cast<FnPtr>(const_cast<uint8_t*>(slots_[idx].rx()));
    }

    void release(size_t reader_id) const {
        readers_[reader_id % OURO_V3_MAX_READERS].epoch.store(0, std::memory_order_release);
    }

    const MemfdSlot& active_slot() const {
        return slots_[active_idx_.load(std::memory_order_acquire)];
    }

private:
    struct alignas(64) ReaderSlot { std::atomic<uint64_t> epoch{0}; };
    std::array<MemfdSlot, OURO_V3_NUM_SLOTS> slots_{};
    std::array<std::atomic<uint64_t>, OURO_V3_NUM_SLOTS> epochs_{};
    mutable std::array<ReaderSlot, OURO_V3_MAX_READERS> readers_{};
    std::atomic<size_t>   active_idx_{0};
    size_t                next_idx_{1};
    std::atomic<uint64_t> global_epoch_{1};
};

/* Direct-to-EVEX x86-64 Assembler */
class AsmBuf {
public:
    std::vector<uint8_t> buf;
    AsmBuf() { buf.reserve(32768); }

    void u8(uint8_t v) { buf.push_back(v); }
    void u16(uint16_t v) { u8(static_cast<uint8_t>(v)); u8(static_cast<uint8_t>(v >> 8)); }
    void u32(uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v));
        buf.push_back(static_cast<uint8_t>(v >> 8));
        buf.push_back(static_cast<uint8_t>(v >> 16));
        buf.push_back(static_cast<uint8_t>(v >> 24));
    }
    void u64(uint64_t v) { u32(static_cast<uint32_t>(v)); u32(static_cast<uint32_t>(v >> 32)); }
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

    void push_r(int r) { if (r >= 8) u8(0x41); u8(static_cast<uint8_t>(0x50 | (r & 7))); }
    void pop_r(int r)  { if (r >= 8) u8(0x41); u8(static_cast<uint8_t>(0x58 | (r & 7))); }
    void mov_rr64(int d, int s) { rex(true, s, 0, d); u8(0x89); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void mov_ri32(int d, uint32_t imm) { if (d >= 8) u8(0x41); u8(static_cast<uint8_t>(0xB8 | (d & 7))); u32(imm); }
    void mov_ri64(int d, uint64_t imm) { rex(true, 0, 0, d); u8(static_cast<uint8_t>(0xB8 | (d & 7))); u64(imm); }
    void xor_rr32(int d, int s) { rex(false, s, 0, d); u8(0x31); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void xor_ri32(int d, uint32_t imm) { rex(false, 0, 0, d); u8(0x81); u8(static_cast<uint8_t>(0xF0 | (d & 7))); u32(imm); }
    void add_rr64(int d, int s) { rex(true, s, 0, d); u8(0x01); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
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
    void test_rr64(int a, int b) { rex(true, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_rr32(int a, int b)  { rex(false, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmovb_rr32(int d, int s){ rex(false, d, 0, s); u8(0x0F); u8(0x42); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void cmova_rr32(int d, int s){ rex(false, d, 0, s); u8(0x0F); u8(0x47); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void popcnt_rr32(int d, int s) { u8(0xF3); rex(false, d, 0, s); u8(0x0F); u8(0xB8); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void load_m64(int d, int b, int32_t disp)  { rex(true, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void load_m32(int d, int b, int32_t disp)  { rex(false, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void load_zx_m16(int d, int b, int32_t disp) { rex(false, d, 0, b); u8(0x0F); u8(0xB7); modrm_disp(d, b, disp); }
    void store_m64(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void store_m16(int b, int32_t disp, int s) { u8(0x66); rex(false, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void store_m16_zero(int b, int32_t disp)   { u8(0x66); rex(false, 0, 0, b); u8(0xC7); modrm_disp(0, b, disp); u16(0); }
    void add_m64_r(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x01); modrm_disp(s, b, disp); }
    void add_m64_i(int b, int32_t disp, int32_t imm) {
        rex(true, 0, 0, b);
        if (imm >= -128 && imm <= 127) { u8(0x83); modrm_disp(0, b, disp); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); modrm_disp(0, b, disp); u32(static_cast<uint32_t>(imm)); }
    }
    void lea_disp64(int d, int b, int32_t disp) { rex(true, d, 0, b); u8(0x8D); modrm_disp(d, b, disp); }

    // VEX k-mask ops
    void kmovw_kr(int k, int gpr) { u8(0xC5); u8(0xF8); u8(0x92); u8(static_cast<uint8_t>(0xC0 | ((k & 7) << 3) | (gpr & 7))); }
    void kmovw_rk(int gpr, int k) { u8(0xC5); u8(0xF8); u8(0x93); u8(static_cast<uint8_t>(0xC0 | ((gpr & 7) << 3) | (k & 7))); }
    void kmovw_kk(int d, int s)   { u8(0xC5); u8(0xF8); u8(0x90); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void kortestw(int a, int b)   { u8(0xC5); u8(0xF8); u8(0x98); u8(static_cast<uint8_t>(0xC0 | ((a & 7) << 3) | (b & 7))); }
    void kandw(int d, int a, int b)  { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x41); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void korw(int d, int a, int b)   { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x45); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void kxorw(int d, int a, int b)  { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x47); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void kandnw(int d, int a, int b) { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x42); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void knotw(int d, int s)         { u8(0xC5); u8(0xF8); u8(0x44); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void kshiftrw(int d, int s, uint8_t imm) { u8(0xC4); u8(0xE3); u8(0xF9); u8(0x30); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); u8(imm); }

    // EVEX prefix emitters
    void evex_rr(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll, int reg, int vvvv, int rm, uint8_t k = 0, uint8_t z = 0) {
        u8(0x62);
        u8(static_cast<uint8_t>(((((reg >> 3) & 1) ^ 1) << 7) | ((((rm >> 4) & 1) ^ 1) << 6) | ((((rm >> 3) & 1) ^ 1) << 5) | ((((reg >> 4) & 1) ^ 1) << 4) | (mm & 3)));
        u8(static_cast<uint8_t>(((w & 1) << 7) | (((~vvvv) & 0xF) << 3) | 0x04 | (pp & 3)));
        u8(static_cast<uint8_t>(((z & 1) << 7) | ((ll & 3) << 5) | ((((vvvv >> 4) & 1) ^ 1) << 3) | (k & 7)));
    }
    void evex_mem(uint8_t mm, uint8_t pp, uint8_t w, uint8_t ll, int reg, int vvvv, int base, uint8_t k = 0, uint8_t z = 0) {
        u8(0x62);
        u8(static_cast<uint8_t>(((((reg >> 3) & 1) ^ 1) << 7) | (1u << 6) | ((((base >> 3) & 1) ^ 1) << 5) | ((((reg >> 4) & 1) ^ 1) << 4) | (mm & 3)));
        u8(static_cast<uint8_t>(((w & 1) << 7) | (((~vvvv) & 0xF) << 3) | 0x04 | (pp & 3)));
        u8(static_cast<uint8_t>(((z & 1) << 7) | ((ll & 3) << 5) | ((((vvvv >> 4) & 1) ^ 1) << 3) | (k & 7)));
    }

    void vmovdqa32_load_z(int zd, int base, int32_t disp_bytes, uint8_t k = 0, uint8_t z = 0) {
        evex_mem(1, 1, 0, 2, zd, 0, base, k, z);
        u8(0x6F);
        if (disp_bytes == 0 && (base & 7) != 5) {
            u8(static_cast<uint8_t>(((zd & 7) << 3) | (base & 7)));
            if ((base & 7) == 4) u8(0x24);
        } else if ((disp_bytes & 63) == 0 && (disp_bytes / 64) >= -128 && (disp_bytes / 64) <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((zd & 7) << 3) | (base & 7)));
            if ((base & 7) == 4) u8(0x24);
            u8(static_cast<uint8_t>(disp_bytes / 64));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((zd & 7) << 3) | (base & 7)));
            if ((base & 7) == 4) u8(0x24);
            u32(static_cast<uint32_t>(disp_bytes));
        }
    }
    void vmovdqa64_store_rsp64(int32_t byte_off, int zs) {
        evex_mem(1, 1, 1, 2, zs, 0, 4); u8(0x7F);
        if (byte_off == 0) { u8(static_cast<uint8_t>(((zs & 7) << 3) | 4)); u8(0x24); }
        else if ((byte_off & 63) == 0 && (byte_off / 64) >= -128 && (byte_off / 64) <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((zs & 7) << 3) | 4)); u8(0x24); u8(static_cast<uint8_t>(byte_off / 64));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((zs & 7) << 3) | 4)); u8(0x24); u32(static_cast<uint32_t>(byte_off));
        }
    }
    void vpxorq_z(int d, int a, int b) { evex_rr(1, 1, 1, 2, d, a, b); u8(0xEF); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpbroadcastd_zr(int zd, int gpr) { evex_rr(2, 1, 0, 2, zd, 0, gpr); u8(0x7C); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (gpr & 7))); }
    void vpsrld_zi(int zd, int zs, uint8_t imm) { evex_rr(1, 1, 0, 2, 2, zd, zs); u8(0x72); u8(static_cast<uint8_t>(0xC0 | (2 << 3) | (zs & 7))); u8(imm); }
    void vpslld_zi(int zd, int zs, uint8_t imm) { evex_rr(1, 1, 0, 2, 6, zd, zs); u8(0x72); u8(static_cast<uint8_t>(0xC0 | (6 << 3) | (zs & 7))); u8(imm); }
    void vpandd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xDB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpord_z(int d, int a, int b)  { evex_rr(1, 1, 0, 2, d, a, b); u8(0xEB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpaddd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xFE); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpaddq_z(int d, int a, int b, uint8_t k = 0) { evex_rr(1, 1, 1, 2, d, a, b, k, 0); u8(0xD4); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpminud_z(int d, int a, int b, uint8_t k = 0){ evex_rr(2, 1, 0, 2, d, a, b, k, 0); u8(0x3B); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpmaxud_z(int d, int a, int b, uint8_t k = 0){ evex_rr(2, 1, 0, 2, d, a, b, k, 0); u8(0x3F); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpmovsxdq_zy(int zd, int ys) { evex_rr(2, 1, 0, 2, zd, 0, ys); u8(0x25); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (ys & 7))); }
    void vpmovzxdq_zy(int zd, int ys) { evex_rr(2, 1, 0, 2, zd, 0, ys); u8(0x35); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (ys & 7))); }
    void vpmuldq_z(int d, int a, int b) { evex_rr(2, 1, 1, 2, d, a, b); u8(0x28); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vextracti32x8_yz(int yd, int zs, uint8_t imm) { evex_rr(3, 1, 0, 2, zs, 0, yd); u8(0x3B); u8(static_cast<uint8_t>(0xC0 | ((zs & 7) << 3) | (yd & 7))); u8(imm); }
    void vpcmpud_k(int kd, int a, int b, uint8_t imm, uint8_t km = 0) { evex_rr(3, 1, 0, 2, kd, a, b, km, 0); u8(0x1E); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); u8(imm); }
    void vzeroupper() { u8(0xC5); u8(0xF8); u8(0x77); }
};

inline uint32_t v3_mask(uint8_t w) {
    return (w >= 32) ? 0xFFFF'FFFFu : ((1u << w) - 1u);
}

inline void emit_unpack_vec(AsmBuf& a, int z_dst, int z_tmp, int base_gpr,
                            uint8_t w, int v, int scratch_gpr = 0) {
    const int bit_off = v * static_cast<int>(w);
    const int word_idx = bit_off >> 5;
    const uint8_t bit_pos = static_cast<uint8_t>(bit_off & 31);
    const bool crosses = (bit_pos != 0) && (static_cast<int>(bit_pos) + static_cast<int>(w) > 32);

    a.vmovdqa32_load_z(z_dst, base_gpr, word_idx * 64);
    if (bit_pos != 0) a.vpsrld_zi(z_dst, z_dst, bit_pos);
    if (crosses) {
        a.vmovdqa32_load_z(z_tmp, base_gpr, (word_idx + 1) * 64);
        a.vpslld_zi(z_tmp, z_tmp, static_cast<uint8_t>(32 - bit_pos));
        a.vpord_z(z_dst, z_dst, z_tmp);
    }
    if (w < 32 && (static_cast<int>(bit_pos) + static_cast<int>(w) != 32)) {
        a.mov_ri32(scratch_gpr, v3_mask(w));
        a.vpbroadcastd_zr(z_tmp, scratch_gpr);
        a.vpandd_z(z_dst, z_dst, z_tmp);
    }
}

/* Stack frame offsets (all 64B-aligned at top) */
static constexpr int32_t OFF_ZMM_DUMP0  = 0;    // 64B dump slot 0 (sum / min)
static constexpr int32_t OFF_ZMM_DUMP1  = 64;   // 64B dump slot 1 (prod / max)
static constexpr int32_t OFF_DATA_PTRS  = 128;  // 8 x 8 = 64B
static constexpr int32_t OFF_NULL_PTRS  = 192;  // 8 x 8 = 64B
static constexpr int32_t OFF_NODE_MASK  = 256;  // 32 x 2 = 64B
static constexpr int32_t OFF_COUNT      = 320;  // 8B
static constexpr int32_t OFF_SUM_CNT    = 328;  // 8B (for ALP base_i64 * valid_count)
static constexpr int32_t OFF_MM_CNT     = 336;  // 8B (for min/max validity)
static constexpr int32_t OFF_SKIP_VECS  = 344;  // 8B
static constexpr int32_t FRAME_SIZE     = 384;

inline bool is_pure_and_dag(const V3ExprPlan& plan, std::vector<uint8_t>& conj_leaves) {
    conj_leaves.clear();
    if (plan.root_const != 0) return false;
    std::array<uint8_t, OURO_V3_MAX_PREDS> used{};
    auto walk = [&](auto&& self, uint8_t idx) -> bool {
        if (idx >= plan.num_nodes) return false;
        const auto& n = plan.nodes[idx];
        if (n.op == OURO_V3_NODE_TRUE) return true;
        if (n.op == OURO_V3_NODE_LEAF) {
            if (n.lhs < plan.num_preds) used[n.lhs] = 1;
            return true;
        }
        if (n.op == OURO_V3_NODE_AND) return self(self, n.lhs) && self(self, n.rhs);
        return false;
    };
    if (!walk(walk, plan.root_node)) return false;
    // Emit in selectivity-sorted order
    for (int i = 0; i < plan.num_pred_order; ++i) {
        const uint8_t p = plan.pred_order[i];
        if (p < OURO_V3_MAX_PREDS && used[p]) conj_leaves.push_back(p);
    }
    return true;
}

inline int32_t compile_v3_expr_avx512(const V3ExprPlan& plan, std::vector<uint8_t>& out_code) {
    if (ouro_v3_verify_plan(&plan) != OURO_V3_OK) return OURO_V3_ERR_BAD_PLAN_HASH;

    // Generate per-predicate CSPRNG blinding keys
    uint32_t k_lo[OURO_V3_MAX_PREDS] = {};
    uint32_t k_hi[OURO_V3_MAX_PREDS] = {};
    for (int i = 0; i < plan.num_preds; ++i) {
        if (csprng_u32(k_lo[i]) != OURO_V3_OK || csprng_u32(k_hi[i]) != OURO_V3_OK) {
            return OURO_V3_ERR_RNG_FAIL;
        }
    }

    const bool do_agg = (plan.mode_flags & OURO_V3_MODE_AGG) != 0;
    const bool do_bs  = (plan.mode_flags & OURO_V3_MODE_EMIT_BITSET) != 0;
    const bool agg_cnt  = do_agg && ((plan.agg_flags & OURO_V3_AGG_COUNT) != 0);
    const bool agg_sum  = do_agg && ((plan.agg_flags & OURO_V3_AGG_SUM) != 0);
    const bool agg_min  = do_agg && ((plan.agg_flags & OURO_V3_AGG_MIN) != 0);
    const bool agg_max  = do_agg && ((plan.agg_flags & OURO_V3_AGG_MAX) != 0);
    const bool agg_prod = do_agg && ((plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0);

    std::vector<uint8_t> conj_leaves;
    const bool pure_and = is_pure_and_dag(plan, conj_leaves);

    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, FRAME_SIZE);

    if (plan.root_const == 1) {
        // Always FALSE: if emit_bitset, zero out nblks * 64 bytes
        if (do_bs) {
            a.load_m64(10, 7, static_cast<int32_t>(offsetof(V3BlockCtx, out_bitset)));
            a.vpxorq_z(0, 0, 0);
            const size_t lbl_z = a.pos();
            a.test_rr64(2, 2);
            const size_t jz_zd = a.jcc_rel32(4);
            // store 64B zero at [r10] (unaligned vmovdqu64 safe for any user bitset alignment)
            a.evex_mem(1, 2, 1, 2, 0, 0, 10); a.u8(0x7F); a.u8(0x02);
            a.add_ri64(10, 64);
            a.sub_ri64(2, 1);
            const size_t jmp_zb = a.jmp_rel32();
            a.patch_rel32(jmp_zb, lbl_z);
            a.patch_rel32(jz_zd, a.pos());
            a.vzeroupper();
        }
        a.lea_disp64(4, 5, -40);
        a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
        a.u8(0xC3);
        out_code = std::move(a.buf);
        return OURO_V3_OK;
    }

    // Prologue-only copy of all V3BlockCtx pointers into stack frame (0 inner-loop [rdi reloads!)
    // Incoming: rdi=ctx, rsi=out, rdx=num_blocks
    for (int c = 0; c < plan.num_cols; ++c) {
        a.load_m64(0, 7, static_cast<int32_t>(offsetof(V3BlockCtx, data)) + c * 8);
        a.store_m64(4, OFF_DATA_PTRS + c * 8, 0);
        a.load_m64(0, 7, static_cast<int32_t>(offsetof(V3BlockCtx, null_bm)) + c * 8);
        a.store_m64(4, OFF_NULL_PTRS + c * 8, 0);
    }
    a.load_m64(10, 7, static_cast<int32_t>(offsetof(V3BlockCtx, out_bitset))); // r10 = out_bitset
    a.mov_rr64(11, 6); // r11 = out (V3AggResult*)
    a.mov_rr64(9, 2);  // r9  = blocks_left

    a.test_rr64(9, 9);
    const size_t jz_early = a.jcc_rel32(4);

    // Zero accumulators
    a.xor_rr32(0, 0);
    a.store_m64(4, OFF_COUNT, 0);
    a.store_m64(4, OFF_SUM_CNT, 0);
    a.store_m64(4, OFF_MM_CNT, 0);
    a.store_m64(4, OFF_SKIP_VECS, 0);
    if (agg_sum)  a.vpxorq_z(24, 24, 24);
    if (agg_prod) a.vpxorq_z(25, 25, 25);
    if (agg_min)  { a.mov_ri32(0, 0xFFFFFFFFu); a.vpbroadcastd_zr(26, 0); }
    if (agg_max)  { a.vpxorq_z(27, 27, 27); }

    auto load_col_ptr = [&](int dst_gpr, uint8_t c) {
        a.load_m64(dst_gpr, 4, OFF_DATA_PTRS + static_cast<int32_t>(c) * 8);
    };
    auto emit_load_valid = [&](int k_dst, uint8_t c, int v) {
        if (plan.cols[c].has_null) {
            a.load_m64(1, 4, OFF_NULL_PTRS + static_cast<int32_t>(c) * 8);
            a.load_zx_m16(0, 1, v * 2);
            a.kmovw_kr(k_dst, 0);
        } else {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(k_dst, 0);
        }
    };
    auto emit_blind_bcast = [&](int zd, uint32_t val, uint32_t key) {
        a.mov_ri32(0, val ^ key);
        a.xor_ri32(0, key);
        a.vpbroadcastd_zr(zd, 0);
    };

    // Evaluate one predicate leaf `p_idx` into `k_dst` (clobbers rax, rcx, zmm0, zmm1, zmm6)
    auto emit_eval_leaf = [&](uint8_t p_idx, int k_dst, int v) {
        const auto& pr = plan.preds[p_idx];
        const uint8_t c = pr.col_idx;
        const auto& cd = plan.cols[c];
        if (pr.op == OURO_V3_OP_IS_NULL) {
            if (!cd.has_null) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); }
            else { emit_load_valid(k_dst, c, v); a.knotw(k_dst, k_dst); }
            return;
        }
        if (pr.op == OURO_V3_OP_IS_NOT_NULL) {
            emit_load_valid(k_dst, c, v);
            return;
        }
        emit_load_valid(k_dst, c, v);
        if (pr.always_false) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return; }
        if (pr.always_true)  return;
        if (!pr.is_ne && pr.check_lo && pr.check_hi && pr.lo_u32 > pr.hi_u32) {
            a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return;
        }
        if (!pr.check_lo && !pr.check_hi) return;

        load_col_ptr(12, c);
        emit_unpack_vec(a, 0, 6, 12, cd.bit_width, v, 0);
        if (pr.is_ne) {
            if (pr.lo_u32 == pr.hi_u32) {
                emit_blind_bcast(1, pr.lo_u32, k_lo[p_idx]);
                a.vpcmpud_k(k_dst, 0, 1, 4, static_cast<uint8_t>(k_dst)); // NEQ
            } else {
                emit_blind_bcast(1, pr.lo_u32, k_lo[p_idx]);
                a.vpcmpud_k(5, 0, 1, 5, 0); // >= lo
                emit_blind_bcast(1, pr.hi_u32, k_hi[p_idx]);
                a.vpcmpud_k(5, 0, 1, 2, 5); // <= hi
                a.kandnw(k_dst, 5, k_dst);  // k_dst &= ~k5
            }
        } else {
            if (pr.check_lo && pr.check_hi && pr.lo_u32 == pr.hi_u32) {
                emit_blind_bcast(1, pr.lo_u32, k_lo[p_idx]);
                a.vpcmpud_k(k_dst, 0, 1, 0, static_cast<uint8_t>(k_dst)); // EQ
            } else {
                if (pr.check_lo) {
                    emit_blind_bcast(1, pr.lo_u32, k_lo[p_idx]);
                    a.vpcmpud_k(k_dst, 0, 1, 5, static_cast<uint8_t>(k_dst)); // >= lo
                }
                if (pr.check_hi) {
                    emit_blind_bcast(1, pr.hi_u32, k_hi[p_idx]);
                    a.vpcmpud_k(k_dst, 0, 1, 2, static_cast<uint8_t>(k_dst)); // <= hi
                }
            }
        }
    };

    const size_t lbl_block = a.pos();

    // Unrolled 32-vector (512-row) vertical bit-packed loop
    std::vector<size_t> early_skips;
    early_skips.reserve(OURO_V3_MAX_PREDS);
    for (int v = 0; v < OURO_V3_VECS_PER_BLOCK; ++v) {
        size_t jz_skip = 0;
        early_skips.clear();

        if (plan.root_const == 2) {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(1, 0);
        } else if (pure_and) {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(1, 0);
            for (uint8_t p_idx : conj_leaves) {
                emit_eval_leaf(p_idx, 2, v);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                early_skips.push_back(a.jcc_rel32(4));
            }
        } else {
            for (int ni = 0; ni < plan.num_nodes; ++ni) {
                const auto& n = plan.nodes[ni];
                switch (n.op) {
                    case OURO_V3_NODE_TRUE:
                        a.mov_ri32(0, 0xFFFFu);
                        a.store_m16(4, OFF_NODE_MASK + ni * 2, 0);
                        break;
                    case OURO_V3_NODE_FALSE:
                        a.store_m16_zero(4, OFF_NODE_MASK + ni * 2);
                        break;
                    case OURO_V3_NODE_LEAF:
                        emit_eval_leaf(n.lhs, 2, v);
                        a.kmovw_rk(0, 2);
                        a.store_m16(4, OFF_NODE_MASK + ni * 2, 0);
                        break;
                    case OURO_V3_NODE_NOT:
                        a.load_zx_m16(0, 4, OFF_NODE_MASK + n.lhs * 2);
                        a.kmovw_kr(2, 0);
                        a.knotw(2, 2);
                        a.kmovw_rk(0, 2);
                        a.store_m16(4, OFF_NODE_MASK + ni * 2, 0);
                        break;
                    case OURO_V3_NODE_AND:
                    case OURO_V3_NODE_OR:
                    case OURO_V3_NODE_XOR:
                        a.load_zx_m16(0, 4, OFF_NODE_MASK + n.lhs * 2);
                        a.kmovw_kr(2, 0);
                        a.load_zx_m16(0, 4, OFF_NODE_MASK + n.rhs * 2);
                        a.kmovw_kr(3, 0);
                        if (n.op == OURO_V3_NODE_AND) a.kandw(2, 2, 3);
                        else if (n.op == OURO_V3_NODE_OR) a.korw(2, 2, 3);
                        else a.kxorw(2, 2, 3);
                        a.kmovw_rk(0, 2);
                        a.store_m16(4, OFF_NODE_MASK + ni * 2, 0);
                        break;
                    default: break;
                }
            }
            a.load_zx_m16(0, 4, OFF_NODE_MASK + plan.root_node * 2);
            a.kmovw_kr(1, 0);
            a.kortestw(1, 1);
            jz_skip = a.jcc_rel32(4);
        }

        // Vector has >= 1 passing lane in k1
        if (do_bs) {
            a.kmovw_rk(0, 1);
            a.store_m16(10, v * 2, 0);
        }
        if (agg_cnt) {
            a.kmovw_rk(0, 1);
            a.popcnt_rr32(0, 0);
            a.add_m64_r(4, OFF_COUNT, 0);
        }
        if (agg_sum) {
            const uint8_t sc = plan.sum_col;
            const auto& cd = plan.cols[sc];
            if (cd.has_null) {
                emit_load_valid(3, sc, v);
                a.kandw(3, 1, 3);
            } else {
                a.kmovw_kk(3, 1);
            }
            load_col_ptr(12, sc);
            emit_unpack_vec(a, 1, 6, 12, cd.bit_width, v, 0);
            if (cd.col_type == OURO_V3_COL_I32) {
                if (cd.base_i64 != 0) {
                    a.mov_ri32(0, static_cast<uint32_t>(static_cast<int32_t>(cd.base_i64)));
                    a.vpbroadcastd_zr(6, 0);
                    a.vpaddd_z(1, 1, 6);
                }
                a.vpmovsxdq_zy(4, 1);
                a.vpaddq_z(24, 24, 4, 3);
                a.kshiftrw(4, 3, 8);
                a.vextracti32x8_yz(1, 1, 1);
                a.vpmovsxdq_zy(4, 1);
                a.vpaddq_z(24, 24, 4, 4);
            } else {
                // ALP integer-domain: sum unsigned 32-bit deltas into zmm24, add valid_cnt * base_i64 in epilogue
                a.kmovw_rk(0, 3);
                a.popcnt_rr32(0, 0);
                a.add_m64_r(4, OFF_SUM_CNT, 0);
                a.vpmovzxdq_zy(4, 1);
                a.vpaddq_z(24, 24, 4, 3);
                a.kshiftrw(4, 3, 8);
                a.vextracti32x8_yz(1, 1, 1);
                a.vpmovzxdq_zy(4, 1);
                a.vpaddq_z(24, 24, 4, 4);
            }
        }
        if (agg_min || agg_max) {
            const uint8_t mc = plan.minmax_col;
            const auto& cd = plan.cols[mc];
            if (cd.has_null) {
                emit_load_valid(3, mc, v);
                a.kandw(3, 1, 3);
            } else {
                a.kmovw_kk(3, 1);
            }
            a.kmovw_rk(0, 3);
            a.popcnt_rr32(0, 0);
            a.add_m64_r(4, OFF_MM_CNT, 0);
            load_col_ptr(12, mc);
            emit_unpack_vec(a, 1, 6, 12, cd.bit_width, v, 0);
            if (agg_min) a.vpminud_z(26, 26, 1, 3);
            if (agg_max) a.vpmaxud_z(27, 27, 1, 3);
        }
        if (agg_prod && plan.can_fast_int_agg) {
            const uint8_t ca = plan.prod_col_a;
            const uint8_t cb = plan.prod_col_b;
            const auto& da = plan.cols[ca];
            const auto& db = plan.cols[cb];
            a.kmovw_kk(3, 1);
            if (da.has_null) { emit_load_valid(4, ca, v); a.kandw(3, 3, 4); }
            if (db.has_null) { emit_load_valid(4, cb, v); a.kandw(3, 3, 4); }

            load_col_ptr(12, ca);
            emit_unpack_vec(a, 1, 6, 12, da.bit_width, v, 0);
            if (da.base_i64 != 0) {
                a.mov_ri32(0, static_cast<uint32_t>(static_cast<int32_t>(da.base_i64)));
                a.vpbroadcastd_zr(6, 0);
                a.vpaddd_z(1, 1, 6);
            }
            load_col_ptr(13, cb);
            emit_unpack_vec(a, 2, 6, 13, db.bit_width, v, 0);
            if (db.base_i64 != 0) {
                a.mov_ri32(0, static_cast<uint32_t>(static_cast<int32_t>(db.base_i64)));
                a.vpbroadcastd_zr(6, 0);
                a.vpaddd_z(2, 2, 6);
            }
            a.vpmovsxdq_zy(4, 1);
            a.vpmovsxdq_zy(5, 2);
            a.vpmuldq_z(4, 4, 5);
            a.vpaddq_z(25, 25, 4, 3);

            a.kshiftrw(4, 3, 8);
            a.vextracti32x8_yz(1, 1, 1);
            a.vextracti32x8_yz(2, 2, 1);
            a.vpmovsxdq_zy(4, 1);
            a.vpmovsxdq_zy(5, 2);
            a.vpmuldq_z(4, 4, 5);
            a.vpaddq_z(25, 25, 4, 4);
        }

        if (jz_skip || !early_skips.empty()) {
            const size_t jmp_next = a.jmp_rel32();
            const size_t lbl_sk = a.pos();
            if (jz_skip) a.patch_rel32(jz_skip, lbl_sk);
            for (size_t jp : early_skips) a.patch_rel32(jp, lbl_sk);
            if (do_bs) a.store_m16_zero(10, v * 2);
            a.add_m64_i(4, OFF_SKIP_VECS, 1);
            a.patch_rel32(jmp_next, a.pos());
        }
    }

    // Advance all column data pointers, null bitmaps, and bitset pointer by 1 mini-block
    for (int c = 0; c < plan.num_cols; ++c) {
        a.add_m64_i(4, OFF_DATA_PTRS + c * 8, static_cast<int32_t>(plan.cols[c].bit_width) * 64);
        if (plan.cols[c].has_null) a.add_m64_i(4, OFF_NULL_PTRS + c * 8, 64);
    }
    if (do_bs) a.add_ri64(10, 64);
    a.sub_ri64(9, 1);
    const size_t jnz_blk = a.jcc_rel32(5);
    a.patch_rel32(jnz_blk, lbl_block);

    // Epilogue: flush vector accumulators into V3AggResult* (r11)
    if (agg_sum)  a.vmovdqa64_store_rsp64(OFF_ZMM_DUMP0, 24);
    if (agg_prod) a.vmovdqa64_store_rsp64(OFF_ZMM_DUMP1, 25);
    if (agg_sum) {
        a.xor_rr32(0, 0);
        for (int lane = 0; lane < 8; ++lane) { a.load_m64(2, 4, OFF_ZMM_DUMP0 + lane * 8); a.add_rr64(0, 2); }
        a.add_m64_r(11, static_cast<int32_t>(offsetof(V3AggResult, sum_i64)), 0);
        if (plan.cols[plan.sum_col].col_type == OURO_V3_COL_F64_ALP) {
            a.load_m64(0, 4, OFF_SUM_CNT);
            a.add_m64_r(11, static_cast<int32_t>(offsetof(V3AggResult, exc_blocks_run)), 0); // temp carrier merged in host
        }
    }
    if (agg_prod && plan.can_fast_int_agg) {
        a.xor_rr32(0, 0);
        for (int lane = 0; lane < 8; ++lane) { a.load_m64(2, 4, OFF_ZMM_DUMP1 + lane * 8); a.add_rr64(0, 2); }
        a.add_m64_r(11, static_cast<int32_t>(offsetof(V3AggResult, sum_prod_i64)), 0);
    }
    if (agg_min || agg_max) {
        if (agg_min) a.vmovdqa64_store_rsp64(OFF_ZMM_DUMP0, 26);
        if (agg_max) a.vmovdqa64_store_rsp64(OFF_ZMM_DUMP1, 27);
        a.load_m64(0, 4, OFF_MM_CNT);
        a.test_rr64(0, 0);
        const size_t jz_nomm = a.jcc_rel32(4);
        // Track exact unsigned delta min/max into out->min_i64/max_i64 (host adds base_i64)
        a.mov_ri32(1, 0xFFFFFFFFu); // rcx = block min_delta
        a.xor_rr32(2, 2);           // rdx = block max_delta
        for (int lane = 0; lane < 16; ++lane) {
            if (agg_min) { a.load_m32(0, 4, OFF_ZMM_DUMP0 + lane * 4); a.cmp_rr32(0, 1); a.cmovb_rr32(1, 0); }
            if (agg_max) { a.load_m32(0, 4, OFF_ZMM_DUMP1 + lane * 4); a.cmp_rr32(0, 2); a.cmova_rr32(2, 0); }
        }
        // Check out->has_minmax
        a.load_zx_m16(0, 11, static_cast<int32_t>(offsetof(V3AggResult, has_minmax)));
        a.test_rr64(0, 0);
        const size_t jnz_hasmm = a.jcc_rel32(5);
        a.store_m64(11, static_cast<int32_t>(offsetof(V3AggResult, min_i64)), 1);
        a.store_m64(11, static_cast<int32_t>(offsetof(V3AggResult, max_i64)), 2);
        a.mov_ri32(0, 1);
        a.store_m16(11, static_cast<int32_t>(offsetof(V3AggResult, has_minmax)), 0);
        const size_t jmp_mmdone = a.jmp_rel32();
        a.patch_rel32(jnz_hasmm, a.pos());
        if (agg_min) {
            a.load_m32(0, 11, static_cast<int32_t>(offsetof(V3AggResult, min_i64)));
            a.cmp_rr32(1, 0); a.cmovb_rr32(0, 1);
            a.store_m64(11, static_cast<int32_t>(offsetof(V3AggResult, min_i64)), 0);
        }
        if (agg_max) {
            a.load_m32(0, 11, static_cast<int32_t>(offsetof(V3AggResult, max_i64)));
            a.cmp_rr32(2, 0); a.cmova_rr32(0, 2);
            a.store_m64(11, static_cast<int32_t>(offsetof(V3AggResult, max_i64)), 0);
        }
        a.patch_rel32(jmp_mmdone, a.pos());
        a.patch_rel32(jz_nomm, a.pos());
    }

    a.vzeroupper();
    if (agg_cnt) {
        a.load_m64(0, 4, OFF_COUNT);
        a.add_m64_r(11, static_cast<int32_t>(offsetof(V3AggResult, count)), 0);
    }
    a.load_m64(0, 4, OFF_SKIP_VECS);
    a.add_m64_r(11, static_cast<int32_t>(offsetof(V3AggResult, fast_skip_vecs)), 0);

    a.patch_rel32(jz_early, a.pos());
    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    out_code = std::move(a.buf);
    return OURO_V3_OK;
}

/* ============================================================================
 *  Portable Scalar & Exception-Block Helpers (Bit-Exact IEEE-754 & NULLs)
 * ============================================================================ */
inline bool col_valid(const V3Column& col, size_t row) {
    if (!col.null_bitmap) return true;
    return ((col.null_bitmap[row >> 6] >> (row & 63)) & 1ULL) != 0;
}

inline uint32_t col_delta(const V3Column& col, size_t row) {
    const size_t w = col.bit_width;
    const size_t b = row / OURO_V3_BLOCK_ROWS;
    const size_t rem = row - b * OURO_V3_BLOCK_ROWS;
    const size_t v = rem / OURO_V3_LANES;
    const size_t lane = rem - v * OURO_V3_LANES;
    const size_t bo = v * w;
    const size_t wi = bo >> 5;
    const uint32_t bp = static_cast<uint32_t>(bo & 31);
    const uint32_t* blk = col.data + b * w * OURO_V3_LANES;
    uint32_t d = blk[wi * OURO_V3_LANES + lane] >> bp;
    if (bp != 0 && bp + w > 32) d |= blk[(wi + 1) * OURO_V3_LANES + lane] << (32u - bp);
    return d & v3_mask(col.bit_width);
}

inline int32_t col_i32(const V3Column& col, size_t row) {
    return static_cast<int32_t>(col_delta(col, row) + static_cast<uint32_t>(static_cast<int32_t>(col.base_i64)));
}

inline double col_f64(const V3Column& col, size_t row) {
    const size_t b = row / OURO_V3_BLOCK_ROWS;
    const uint16_t lr = static_cast<uint16_t>(row - b * OURO_V3_BLOCK_ROWS);
    const auto& zm = col.zone_maps[b];
    if (zm.has_exceptions && col.exc_entries) {
        for (uint32_t ei = 0; ei < zm.exc_count; ++ei) {
            const auto& ex = col.exc_entries[zm.exc_offset + ei];
            if (ex.local_row == lr) {
                double val = 0.0;
                std::memcpy(&val, &ex.raw_bits, 8);
                return val;
            }
        }
    }
    const int64_t enc = col.base_i64 + static_cast<int64_t>(col_delta(col, row));
    return (static_cast<double>(enc) * kPow10[col.alp_f]) / kPow10[col.alp_e];
}

enum class ZmTri : uint8_t { False = 0, Maybe = 1, True = 2 };

inline ZmTri eval_leaf_zm(const V3PredLeaf& pr, const V3Table& tbl, size_t blk) {
    const auto& col = tbl.cols[pr.col_idx];
    const auto& zm = col.zone_maps[blk];
    if (pr.op == OURO_V3_OP_IS_NULL) {
        if (!zm.has_null) return ZmTri::False;
        if (zm.all_null)  return ZmTri::True;
        return ZmTri::Maybe;
    }
    if (pr.op == OURO_V3_OP_IS_NOT_NULL) {
        if (!zm.has_null) return ZmTri::True;
        if (zm.all_null)  return ZmTri::False;
        return ZmTri::Maybe;
    }
    if (zm.all_null) return ZmTri::False;
    if (pr.always_false) return ZmTri::False;
    if (zm.has_exceptions) return ZmTri::Maybe;
    if (col.col_type == OURO_V3_COL_I32) {
        const int64_t mn = zm.min_i64, mx = zm.max_i64;
        switch (pr.op) {
            case OURO_V3_OP_EQ: return (pr.lo_i64 < mn || pr.lo_i64 > mx) ? ZmTri::False : ZmTri::Maybe;
            case OURO_V3_OP_NE: return (mn == mx && mn == pr.lo_i64) ? ZmTri::False : ZmTri::Maybe;
            case OURO_V3_OP_LT: return (mn >= pr.lo_i64) ? ZmTri::False : ZmTri::Maybe;
            case OURO_V3_OP_LE: return (mn >  pr.lo_i64) ? ZmTri::False : ZmTri::Maybe;
            case OURO_V3_OP_GT: return (mx <= pr.lo_i64) ? ZmTri::False : ZmTri::Maybe;
            case OURO_V3_OP_GE: return (mx <  pr.lo_i64) ? ZmTri::False : ZmTri::Maybe;
            case OURO_V3_OP_BETWEEN: return (mx < pr.lo_i64 || mn > pr.hi_i64) ? ZmTri::False : ZmTri::Maybe;
            default: return ZmTri::Maybe;
        }
    }
    if (std::isnan(zm.min_f64) || std::isnan(zm.max_f64)) return ZmTri::Maybe;
    const double mn = zm.min_f64, mx = zm.max_f64;
    switch (pr.op) {
        case OURO_V3_OP_EQ: return (pr.lo_f64 < mn || pr.lo_f64 > mx) ? ZmTri::False : ZmTri::Maybe;
        case OURO_V3_OP_LT: return (mn >= pr.lo_f64) ? ZmTri::False : ZmTri::Maybe;
        case OURO_V3_OP_LE: return (mn >  pr.lo_f64) ? ZmTri::False : ZmTri::Maybe;
        case OURO_V3_OP_GT: return (mx <= pr.lo_f64) ? ZmTri::False : ZmTri::Maybe;
        case OURO_V3_OP_GE: return (mx <  pr.lo_f64) ? ZmTri::False : ZmTri::Maybe;
        case OURO_V3_OP_BETWEEN: return (mx < pr.lo_f64 || mn > pr.hi_f64) ? ZmTri::False : ZmTri::Maybe;
        default: return ZmTri::Maybe;
    }
}

inline ZmTri eval_block_zm(const V3ExprPlan& plan, const V3Table& tbl, size_t blk) {
    if (plan.root_const == 1) return ZmTri::False;
    if (plan.root_const == 2) return ZmTri::True;
    ZmTri vals[OURO_V3_MAX_DAG_NODES] = {};
    for (int i = 0; i < plan.num_nodes; ++i) {
        const auto& n = plan.nodes[i];
        switch (n.op) {
            case OURO_V3_NODE_TRUE:  vals[i] = ZmTri::True; break;
            case OURO_V3_NODE_FALSE: vals[i] = ZmTri::False; break;
            case OURO_V3_NODE_LEAF:  vals[i] = eval_leaf_zm(plan.preds[n.lhs], tbl, blk); break;
            case OURO_V3_NODE_NOT:
                vals[i] = (vals[n.lhs] == ZmTri::True) ? ZmTri::False
                        : (vals[n.lhs] == ZmTri::False) ? ZmTri::True : ZmTri::Maybe;
                break;
            case OURO_V3_NODE_AND:
                if (vals[n.lhs] == ZmTri::False || vals[n.rhs] == ZmTri::False) vals[i] = ZmTri::False;
                else if (vals[n.lhs] == ZmTri::True && vals[n.rhs] == ZmTri::True) vals[i] = ZmTri::True;
                else vals[i] = ZmTri::Maybe;
                break;
            case OURO_V3_NODE_OR:
                if (vals[n.lhs] == ZmTri::True || vals[n.rhs] == ZmTri::True) vals[i] = ZmTri::True;
                else if (vals[n.lhs] == ZmTri::False && vals[n.rhs] == ZmTri::False) vals[i] = ZmTri::False;
                else vals[i] = ZmTri::Maybe;
                break;
            case OURO_V3_NODE_XOR:
                if (vals[n.lhs] != ZmTri::Maybe && vals[n.rhs] != ZmTri::Maybe)
                    vals[i] = (vals[n.lhs] != vals[n.rhs]) ? ZmTri::True : ZmTri::False;
                else vals[i] = ZmTri::Maybe;
                break;
            default: vals[i] = ZmTri::Maybe; break;
        }
    }
    return vals[plan.root_node];
}

inline bool eval_leaf_row_cpp(const V3PredLeaf& pr, const V3Table& tbl, size_t row) {
    const auto& col = tbl.cols[pr.col_idx];
    const bool valid = col_valid(col, row);
    if (pr.op == OURO_V3_OP_IS_NULL) return !valid;
    if (pr.op == OURO_V3_OP_IS_NOT_NULL) return valid;
    if (!valid) return false;
    if (col.col_type == OURO_V3_COL_I32) {
        const int64_t v = col_i32(col, row);
        switch (pr.op) {
            case OURO_V3_OP_EQ: return v == pr.lo_i64;
            case OURO_V3_OP_NE: return v != pr.lo_i64;
            case OURO_V3_OP_LT: return v <  pr.lo_i64;
            case OURO_V3_OP_LE: return v <= pr.lo_i64;
            case OURO_V3_OP_GT: return v >  pr.lo_i64;
            case OURO_V3_OP_GE: return v >= pr.lo_i64;
            case OURO_V3_OP_BETWEEN: return v >= pr.lo_i64 && v <= pr.hi_i64;
            default: return false;
        }
    }
    const double v = col_f64(col, row);
    switch (pr.op) {
        case OURO_V3_OP_EQ: return v == pr.lo_f64;
        case OURO_V3_OP_NE: return v != pr.lo_f64;
        case OURO_V3_OP_LT: return v <  pr.lo_f64;
        case OURO_V3_OP_LE: return v <= pr.lo_f64;
        case OURO_V3_OP_GT: return v >  pr.lo_f64;
        case OURO_V3_OP_GE: return v >= pr.lo_f64;
        case OURO_V3_OP_BETWEEN: return v >= pr.lo_f64 && v <= pr.hi_f64;
        default: return false;
    }
}

inline void scalar_eval_rows(const V3Table& tbl, const V3ExprPlan& plan,
                             size_t rstart, size_t rend,
                             V3AggResult& out, uint64_t* out_bitset,
                             bool force_f64_sum, bool force_f64_prod) {
    const bool do_agg = (plan.mode_flags & OURO_V3_MODE_AGG) != 0;
    const bool do_bs  = (plan.mode_flags & OURO_V3_MODE_EMIT_BITSET) != 0 && (out_bitset != nullptr);
    const bool agg_cnt  = do_agg && ((plan.agg_flags & OURO_V3_AGG_COUNT) != 0);
    const bool agg_sum  = do_agg && ((plan.agg_flags & OURO_V3_AGG_SUM) != 0);
    const bool agg_min  = do_agg && ((plan.agg_flags & OURO_V3_AGG_MIN) != 0);
    const bool agg_max  = do_agg && ((plan.agg_flags & OURO_V3_AGG_MAX) != 0);
    const bool agg_prod = do_agg && ((plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0);

    bool nval[OURO_V3_MAX_DAG_NODES] = {};
    for (size_t r = rstart; r < rend; ++r) {
        bool pass = false;
        if (plan.root_const == 1) pass = false;
        else if (plan.root_const == 2) pass = true;
        else {
            for (int ni = 0; ni < plan.num_nodes; ++ni) {
                const auto& n = plan.nodes[ni];
                switch (n.op) {
                    case OURO_V3_NODE_TRUE:  nval[ni] = true; break;
                    case OURO_V3_NODE_FALSE: nval[ni] = false; break;
                    case OURO_V3_NODE_LEAF:  nval[ni] = eval_leaf_row_cpp(plan.preds[n.lhs], tbl, r); break;
                    case OURO_V3_NODE_NOT:   nval[ni] = !nval[n.lhs]; break;
                    case OURO_V3_NODE_AND:   nval[ni] = nval[n.lhs] && nval[n.rhs]; break;
                    case OURO_V3_NODE_OR:    nval[ni] = nval[n.lhs] || nval[n.rhs]; break;
                    case OURO_V3_NODE_XOR:   nval[ni] = nval[n.lhs] ^ nval[n.rhs]; break;
                    default: nval[ni] = false; break;
                }
            }
            pass = nval[plan.root_node];
        }
        if (do_bs) {
            if (pass) out_bitset[r >> 6] |= (1ULL << (r & 63));
            else      out_bitset[r >> 6] &= ~(1ULL << (r & 63));
        }
        if (!pass) continue;
        if (agg_cnt) out.count += 1;
        if (agg_sum) {
            const auto& c = tbl.cols[plan.sum_col];
            if (col_valid(c, r)) {
                if (c.col_type == OURO_V3_COL_I32) out.sum_i64 += col_i32(c, r);
                else if (force_f64_sum) out.sum_f64 += col_f64(c, r);
                else { out.sum_i64 += static_cast<int64_t>(col_delta(c, r)); out.exc_blocks_run += 1; }
            }
        }
        if (agg_min || agg_max) {
            const auto& c = tbl.cols[plan.minmax_col];
            if (col_valid(c, r)) {
                if (c.col_type == OURO_V3_COL_I32) {
                    const int64_t v = col_i32(c, r);
                    if (!out.has_minmax) { out.min_i64 = out.max_i64 = v; out.has_minmax = 1; }
                    else { if (v < out.min_i64) out.min_i64 = v; if (v > out.max_i64) out.max_i64 = v; }
                } else {
                    const double v = col_f64(c, r);
                    if (!std::isnan(v)) {
                        if (!out.has_minmax) { out.min_f64 = out.max_f64 = v; out.has_minmax = 1; }
                        else { if (v < out.min_f64) out.min_f64 = v; if (v > out.max_f64) out.max_f64 = v; }
                    }
                }
            }
        }
        if (agg_prod) {
            const auto& ca = tbl.cols[plan.prod_col_a];
            const auto& cb = tbl.cols[plan.prod_col_b];
            if (col_valid(ca, r) && col_valid(cb, r)) {
                if (ca.col_type == OURO_V3_COL_I32 && cb.col_type == OURO_V3_COL_I32) {
                    out.sum_prod_i64 += static_cast<int64_t>(col_i32(ca, r)) * static_cast<int64_t>(col_i32(cb, r));
                } else if (force_f64_prod) {
                    const double va = (ca.col_type == OURO_V3_COL_I32) ? static_cast<double>(col_i32(ca, r)) : col_f64(ca, r);
                    const double vb = (cb.col_type == OURO_V3_COL_I32) ? static_cast<double>(col_i32(cb, r)) : col_f64(cb, r);
                    out.sum_prod_f64 += va * vb;
                } else {
                    const int64_t ea = (ca.col_type == OURO_V3_COL_I32) ? col_i32(ca, r) : (ca.base_i64 + static_cast<int64_t>(col_delta(ca, r)));
                    const int64_t eb = (cb.col_type == OURO_V3_COL_I32) ? col_i32(cb, r) : (cb.base_i64 + static_cast<int64_t>(col_delta(cb, r)));
                    out.sum_prod_i64 += ea * eb;
                }
            }
        }
    }
}

class V3Engine {
public:
    RuntimeCaps caps{};
    QsbrRing<V3BlockKernelFn> ring{};
    double last_compile_us = 0.0;

    int32_t init() {
        caps = detect_caps();
        if (!caps.usable_avx512()) return OURO_V3_OK;
        return ring.init();
    }

    int32_t compile_and_publish(const V3ExprPlan& plan) {
        if (ouro_v3_verify_plan(&plan) != OURO_V3_OK) return OURO_V3_ERR_BAD_PLAN_HASH;
        if (!caps.usable_avx512()) { last_compile_us = 0.0; return OURO_V3_OK; }
        auto t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> code;
        for (int attempt = 0; attempt < 8; ++attempt) {
            int32_t rc = compile_v3_expr_avx512(plan, code);
            if (rc != OURO_V3_OK) return rc;
            rc = ring.swap_in(code.data(), code.size());
            if (rc != OURO_V3_ERR_GADGET_DETECTED) {
                auto t1 = std::chrono::steady_clock::now();
                last_compile_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                return rc;
            }
        }
        return OURO_V3_ERR_GADGET_DETECTED;
    }

    OURO_NO_SAN_FN static void call_kernel(V3BlockKernelFn fn, const V3BlockCtx* ctx,
                                           V3AggResult* out, size_t nblks) {
        fn(ctx, out, nblks);
    }

    V3AggResult execute(const V3Table& tbl, const V3ExprPlan& plan,
                        uint64_t* out_bitset = nullptr, size_t threads = 1,
                        bool force_scalar = false) const {
        V3AggResult total{};
        if (tbl.num_rows == 0) return total;

        const bool do_sum  = (plan.mode_flags & OURO_V3_MODE_AGG) && (plan.agg_flags & OURO_V3_AGG_SUM);
        const bool do_mm   = (plan.mode_flags & OURO_V3_MODE_AGG) && (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX));
        const bool do_prod = (plan.mode_flags & OURO_V3_MODE_AGG) && (plan.agg_flags & OURO_V3_AGG_SUM_PROD);
        const bool do_bs   = (plan.mode_flags & OURO_V3_MODE_EMIT_BITSET) && (out_bitset != nullptr);

        // Determine if any referenced column has exceptions (forces exact f64 path on those blocks)
        bool any_sum_exc = do_sum && tbl.cols[plan.sum_col].has_any_exc != 0;
        bool any_prod_exc = do_prod && (tbl.cols[plan.prod_col_a].has_any_exc != 0 ||
                                        tbl.cols[plan.prod_col_b].has_any_exc != 0);
        const bool force_f64_sum  = any_sum_exc || !plan.can_fast_int_agg;
        const bool force_f64_prod = any_prod_exc || !plan.can_fast_int_agg;
        const bool mm_is_f64 = do_mm && tbl.cols[plan.minmax_col].col_type == OURO_V3_COL_F64_ALP;

        // If force_scalar or non-AVX512 or ALP-exc aggregate across whole column, run exact scalar
        const bool can_jit_global = caps.usable_avx512() && !force_scalar &&
                                    !(do_sum && tbl.cols[plan.sum_col].col_type == OURO_V3_COL_F64_ALP && force_f64_sum) &&
                                    !(do_prod && (tbl.cols[plan.prod_col_a].col_type == OURO_V3_COL_F64_ALP ||
                                                  tbl.cols[plan.prod_col_b].col_type == OURO_V3_COL_F64_ALP) && force_f64_prod) &&
                                    !(do_mm && mm_is_f64 && tbl.cols[plan.minmax_col].has_any_exc != 0);

        const size_t total_blocks = tbl.num_blocks;
        const size_t full_blocks = tbl.num_rows / OURO_V3_BLOCK_ROWS;
        const size_t nt = std::max<size_t>(1, std::min(threads, std::max<size_t>(1, total_blocks)));

        auto block_has_exc = [&](size_t b) -> bool {
            for (int i = 0; i < plan.num_preds; ++i) {
                const auto& c = tbl.cols[plan.preds[i].col_idx];
                if (c.has_any_exc && c.zone_maps[b].has_exceptions) return true;
            }
            if (do_sum && tbl.cols[plan.sum_col].has_any_exc && tbl.cols[plan.sum_col].zone_maps[b].has_exceptions) return true;
            if (do_mm && tbl.cols[plan.minmax_col].has_any_exc && tbl.cols[plan.minmax_col].zone_maps[b].has_exceptions) return true;
            if (do_prod && ((tbl.cols[plan.prod_col_a].has_any_exc && tbl.cols[plan.prod_col_a].zone_maps[b].has_exceptions) ||
                            (tbl.cols[plan.prod_col_b].has_any_exc && tbl.cols[plan.prod_col_b].zone_maps[b].has_exceptions))) return true;
            return false;
        };

        auto run_worker = [&](size_t tid, size_t b_start, size_t b_end, V3AggResult& local) {
            V3BlockCtx ctx{};
            V3BlockKernelFn fn = can_jit_global ? ring.acquire(tid) : nullptr;
            size_t b = b_start;
            while (b < b_end) {
                if (plan.enable_zm && eval_block_zm(plan, tbl, b) == ZmTri::False) {
                    local.zm_skipped_blocks += 1;
                    if (do_bs) {
                        const size_t words = (b < full_blocks) ? 8 : ((tbl.num_rows - b * OURO_V3_BLOCK_ROWS + 63) / 64);
                        std::memset(out_bitset + b * 8, 0, words * 8);
                    }
                    ++b;
                    continue;
                }
                const bool is_tail = (b >= full_blocks);
                if (!can_jit_global || is_tail || block_has_exc(b)) {
                    const size_t rs = b * OURO_V3_BLOCK_ROWS;
                    const size_t re = std::min(tbl.num_rows, rs + OURO_V3_BLOCK_ROWS);
                    V3AggResult blk_r{};
                    scalar_eval_rows(tbl, plan, rs, re, blk_r, out_bitset, force_f64_sum, force_f64_prod);
                    // Adjust scalar min_i64/max_i64 to delta space if combining with JIT (or keep directly when non-JIT)
                    if (do_mm && blk_r.has_minmax && can_jit_global && !mm_is_f64) {
                        const uint32_t bu = static_cast<uint32_t>(static_cast<int32_t>(tbl.cols[plan.minmax_col].base_i64));
                        blk_r.min_i64 = static_cast<uint32_t>(static_cast<int32_t>(blk_r.min_i64)) - bu;
                        blk_r.max_i64 = static_cast<uint32_t>(static_cast<int32_t>(blk_r.max_i64)) - bu;
                    }
                    if (do_mm && blk_r.has_minmax && can_jit_global && mm_is_f64) {
                        const int64_t bi = tbl.cols[plan.minmax_col].base_i64;
                        blk_r.min_i64 = static_cast<uint32_t>(std::llround((blk_r.min_f64 * kPow10[tbl.cols[plan.minmax_col].alp_e]) / kPow10[tbl.cols[plan.minmax_col].alp_f]) - bi);
                        blk_r.max_i64 = static_cast<uint32_t>(std::llround((blk_r.max_f64 * kPow10[tbl.cols[plan.minmax_col].alp_e]) / kPow10[tbl.cols[plan.minmax_col].alp_f]) - bi);
                    }
                    local.count += blk_r.count;
                    local.sum_i64 += blk_r.sum_i64;
                    local.sum_f64 += blk_r.sum_f64;
                    local.sum_prod_i64 += blk_r.sum_prod_i64;
                    local.sum_prod_f64 += blk_r.sum_prod_f64;
                    local.exc_blocks_run += blk_r.exc_blocks_run; // valid_cnt for ALP sum_base
                    if (blk_r.has_minmax) {
                        if (!local.has_minmax) {
                            local.min_i64 = blk_r.min_i64; local.max_i64 = blk_r.max_i64;
                            local.min_f64 = blk_r.min_f64; local.max_f64 = blk_r.max_f64;
                            local.has_minmax = 1;
                        } else {
                            if (can_jit_global || !mm_is_f64) {
                                if (can_jit_global) {
                                    if (static_cast<uint32_t>(blk_r.min_i64) < static_cast<uint32_t>(local.min_i64)) local.min_i64 = blk_r.min_i64;
                                    if (static_cast<uint32_t>(blk_r.max_i64) > static_cast<uint32_t>(local.max_i64)) local.max_i64 = blk_r.max_i64;
                                } else {
                                    if (blk_r.min_i64 < local.min_i64) local.min_i64 = blk_r.min_i64;
                                    if (blk_r.max_i64 > local.max_i64) local.max_i64 = blk_r.max_i64;
                                }
                            } else {
                                if (blk_r.min_f64 < local.min_f64) local.min_f64 = blk_r.min_f64;
                                if (blk_r.max_f64 > local.max_f64) local.max_f64 = blk_r.max_f64;
                            }
                        }
                    }
                    ++b;
                    continue;
                }

                // Batch contiguous JIT-eligible full blocks into ONE kernel call
                size_t run_end = b + 1;
                while (run_end < b_end && run_end < full_blocks &&
                       !block_has_exc(run_end) &&
                       (!plan.enable_zm || eval_block_zm(plan, tbl, run_end) != ZmTri::False)) {
                    ++run_end;
                }
                for (int c = 0; c < plan.num_cols; ++c) {
                    const auto& col = tbl.cols[c];
                    ctx.data[c] = col.data + b * col.bit_width * OURO_V3_LANES;
                    ctx.null_bm[c] = col.null_bitmap ? (col.null_bitmap + b * 8) : nullptr;
                }
                ctx.out_bitset = do_bs ? (out_bitset + b * 8) : nullptr;
                call_kernel(fn, &ctx, &local, run_end - b);
                b = run_end;
            }
            if (fn) ring.release(tid);
        };

        if (nt == 1) {
            run_worker(0, 0, total_blocks, total);
        } else {
            std::vector<V3AggResult> locals(nt);
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (size_t t = 0; t < nt; ++t) {
                const size_t bs = (total_blocks * t) / nt;
                const size_t be = (total_blocks * (t + 1)) / nt;
                pool.emplace_back([&, t, bs, be]() { run_worker(t, bs, be, locals[t]); });
            }
            for (auto& th : pool) th.join();
            for (const auto& l : locals) {
                total.count += l.count;
                total.sum_i64 += l.sum_i64;
                total.sum_f64 += l.sum_f64;
                total.sum_prod_i64 += l.sum_prod_i64;
                total.sum_prod_f64 += l.sum_prod_f64;
                total.zm_skipped_blocks += l.zm_skipped_blocks;
                total.exc_blocks_run += l.exc_blocks_run;
                total.fast_skip_vecs += l.fast_skip_vecs;
                if (l.has_minmax) {
                    if (!total.has_minmax) {
                        total.min_i64 = l.min_i64; total.max_i64 = l.max_i64;
                        total.min_f64 = l.min_f64; total.max_f64 = l.max_f64;
                        total.has_minmax = 1;
                    } else if (can_jit_global) {
                        if (static_cast<uint32_t>(l.min_i64) < static_cast<uint32_t>(total.min_i64)) total.min_i64 = l.min_i64;
                        if (static_cast<uint32_t>(l.max_i64) > static_cast<uint32_t>(total.max_i64)) total.max_i64 = l.max_i64;
                    } else if (!mm_is_f64) {
                        if (l.min_i64 < total.min_i64) total.min_i64 = l.min_i64;
                        if (l.max_i64 > total.max_i64) total.max_i64 = l.max_i64;
                    } else {
                        if (l.min_f64 < total.min_f64) total.min_f64 = l.min_f64;
                        if (l.max_f64 > total.max_f64) total.max_f64 = l.max_f64;
                    }
                }
            }
        }

        // Finalize scaled ALP sums & delta-space MIN/MAX
        if (do_sum && tbl.cols[plan.sum_col].col_type == OURO_V3_COL_F64_ALP && !force_f64_sum) {
            __extension__ using ouro_i128 = __int128;
            ouro_i128 full_enc = static_cast<ouro_i128>(total.sum_i64) +
                                 static_cast<ouro_i128>(total.exc_blocks_run) *
                                 static_cast<ouro_i128>(tbl.cols[plan.sum_col].base_i64);
            total.sum_f64 = static_cast<double>(full_enc) * plan.sum_scale;
            total.sum_i64 = 0;
        }
        if (do_prod && (tbl.cols[plan.prod_col_a].col_type == OURO_V3_COL_F64_ALP ||
                        tbl.cols[plan.prod_col_b].col_type == OURO_V3_COL_F64_ALP) && !force_f64_prod) {
            total.sum_prod_f64 = static_cast<double>(total.sum_prod_i64) * plan.prod_scale;
        }
        if (do_mm && total.has_minmax && can_jit_global) {
            const auto& mc = tbl.cols[plan.minmax_col];
            if (mc.col_type == OURO_V3_COL_I32) {
                const uint32_t bu = static_cast<uint32_t>(static_cast<int32_t>(mc.base_i64));
                total.min_i64 = static_cast<int32_t>(static_cast<uint32_t>(total.min_i64) + bu);
                total.max_i64 = static_cast<int32_t>(static_cast<uint32_t>(total.max_i64) + bu);
            } else {
                const int64_t enc_mn = mc.base_i64 + static_cast<int64_t>(static_cast<uint32_t>(total.min_i64));
                const int64_t enc_mx = mc.base_i64 + static_cast<int64_t>(static_cast<uint32_t>(total.max_i64));
                total.min_f64 = (static_cast<double>(enc_mn) * kPow10[mc.alp_f]) / kPow10[mc.alp_e];
                total.max_f64 = (static_cast<double>(enc_mx) * kPow10[mc.alp_f]) / kPow10[mc.alp_e];
            }
        }
        // Clear internal ALP base_cnt carrier
        total.exc_blocks_run = 0;
        return total;
    }

    bool dump_bin(const std::string& path) const {
        if (!caps.usable_avx512()) return false;
        std::ofstream f(path, std::ios::binary);
        const auto& s = ring.active_slot();
        f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
        return f.good();
    }
};

} // namespace ouro::v31

#endif /* OUROBOROS_EVO_V3_1_JIT_HPP */
