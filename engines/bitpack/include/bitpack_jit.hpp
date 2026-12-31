#ifndef OUROBOROS_EVO_V2_4_BITPACK_JIT_HPP
#define OUROBOROS_EVO_V2_4_BITPACK_JIT_HPP

#include "ir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

namespace ouro::v24 {

using BPQ6KernelFn = void (*)(
    const BPQ6Batch* batch,
    const BPQ6Plan*  plan,
    Q6Result*        out,
    size_t           start_block,
    size_t           num_full_blocks);

using BPQ1KernelFn = void (*)(
    const BPQ1Batch* batch,
    const BPQ1Plan*  plan,
    Q1Result*        out,
    size_t           start_block,
    size_t           num_full_blocks);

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
        fd_ = memfd_create("ouro_v24_bp_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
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

/* x86-64 + VEX + EVEX Assembler with 64B-aligned vertical bit-pack primitives */
class AsmBuf {
public:
    std::vector<uint8_t> buf;
    AsmBuf() { buf.reserve(16384); }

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

    void push_r(int r) { if (r >= 8) u8(0x41); u8(static_cast<uint8_t>(0x50 | (r & 7))); }
    void pop_r(int r)  { if (r >= 8) u8(0x41); u8(static_cast<uint8_t>(0x58 | (r & 7))); }
    void mov_rr64(int d, int s) { rex(true, s, 0, d); u8(0x89); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void mov_ri32(int d, uint32_t imm) { if (d >= 8) u8(0x41); u8(static_cast<uint8_t>(0xB8 | (d & 7))); u32(imm); }
    void xor_rr32(int d, int s) { rex(false, s, 0, d); u8(0x31); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void xor_ri32(int d, uint32_t imm) { rex(false, 0, 0, d); u8(0x81); u8(static_cast<uint8_t>(0xF0 | (d & 7))); u32(imm); }
    void add_rr64(int d, int s) { rex(true, s, 0, d); u8(0x01); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void adc_rr64(int d, int s) { rex(true, s, 0, d); u8(0x11); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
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
    void imul_rri64(int d, int s, int32_t imm) {
        rex(true, d, 0, s);
        if (imm >= -128 && imm <= 127) { u8(0x6B); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x69); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void test_rr64(int a, int b) { rex(true, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cqo() { u8(0x48); u8(0x99); }
    void popcnt_rr32(int d, int s) { u8(0xF3); rex(false, d, 0, s); u8(0x0F); u8(0xB8); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void load_m64(int d, int b, int32_t disp) { rex(true, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void store_m64(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void add_m64_r(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x01); modrm_disp(s, b, disp); }
    void lea_disp64(int d, int b, int32_t disp) { rex(true, d, 0, b); u8(0x8D); modrm_disp(d, b, disp); }

    // VEX k-mask ops
    void kmovw_rk(int gpr, int k) { u8(0xC5); u8(0xF8); u8(0x93); u8(static_cast<uint8_t>(0xC0 | ((gpr & 7) << 3) | (k & 7))); }
    void kmovw_kr(int k, int gpr) { u8(0xC5); u8(0xF8); u8(0x92); u8(static_cast<uint8_t>(0xC0 | ((k & 7) << 3) | (gpr & 7))); }
    void kortestw(int a, int b)   { u8(0xC5); u8(0xF8); u8(0x98); u8(static_cast<uint8_t>(0xC0 | ((a & 7) << 3) | (b & 7))); }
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

    // 64B-aligned vertical bit-pack load: VMOVDQA32 zd {k}{z}, [base + disp_bytes]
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
    void vmovdqa32_reg_z(int zd, int zs) { evex_rr(1, 1, 0, 2, zd, 0, zs); u8(0x6F); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (zs & 7))); }
    void vmovdqa64_store_rsp64(int32_t byte_off, int zs) {
        evex_mem(1, 1, 1, 2, zs, 0, 4); u8(0x7F);
        if (byte_off == 0) { u8(static_cast<uint8_t>(((zs & 7) << 3) | 4)); u8(0x24); }
        else { u8(static_cast<uint8_t>(0x40 | ((zs & 7) << 3) | 4)); u8(0x24); u8(static_cast<uint8_t>(byte_off / 64)); }
    }
    void vpxorq_z(int d, int a, int b) { evex_rr(1, 1, 1, 2, d, a, b); u8(0xEF); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpbroadcastd_zr(int zd, int gpr) { evex_rr(2, 1, 0, 2, zd, 0, gpr); u8(0x7C); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (gpr & 7))); }
    void vpsrld_zi(int zd, int zs, uint8_t imm) { evex_rr(1, 1, 0, 2, 2, zd, zs); u8(0x72); u8(static_cast<uint8_t>(0xC0 | (2 << 3) | (zs & 7))); u8(imm); }
    void vpslld_zi(int zd, int zs, uint8_t imm) { evex_rr(1, 1, 0, 2, 6, zd, zs); u8(0x72); u8(static_cast<uint8_t>(0xC0 | (6 << 3) | (zs & 7))); u8(imm); }
    void vpandd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xDB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpord_z(int d, int a, int b)  { evex_rr(1, 1, 0, 2, d, a, b); u8(0xEB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpaddd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xFE); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpsubd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xFA); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpmulld_z(int d, int a, int b) { evex_rr(2, 1, 0, 2, d, a, b); u8(0x40); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpaddq_z(int d, int a, int b, uint8_t k = 0) { evex_rr(1, 1, 1, 2, d, a, b, k, 0); u8(0xD4); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpmovsxdq_zy(int zd, int ys) { evex_rr(2, 1, 0, 2, zd, 0, ys); u8(0x25); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (ys & 7))); }
    void vpmuldq_z(int d, int a, int b) { evex_rr(2, 1, 1, 2, d, a, b); u8(0x28); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vextracti32x8_yz(int yd, int zs, uint8_t imm) { evex_rr(3, 1, 0, 2, zs, 0, yd); u8(0x3B); u8(static_cast<uint8_t>(0xC0 | ((zs & 7) << 3) | (yd & 7))); u8(imm); }
    void vpcmpd_k(int kd, int a, int b, uint8_t imm, uint8_t km = 0)  { evex_rr(3, 1, 0, 2, kd, a, b, km, 0); u8(0x1F); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); u8(imm); }
    void vpcmpud_k(int kd, int a, int b, uint8_t imm, uint8_t km = 0) { evex_rr(3, 1, 0, 2, kd, a, b, km, 0); u8(0x1E); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); u8(imm); }
    void vzeroupper() { u8(0xC5); u8(0xF8); u8(0x77); }
};

inline uint32_t bp_mask(uint8_t w) {
    return (w >= 32) ? 0xFFFF'FFFFu : ((1u << w) - 1u);
}

/* Pre-shift signed inclusive range [lo_i32, hi_i32] into unsigned delta range [lo_u, hi_u] */
struct ShiftedRange {
    bool always_true  = false;
    bool always_false = false;
    bool check_lo     = false;
    bool check_hi     = false;
    uint32_t lo_u     = 0;
    uint32_t hi_u     = 0;
};

inline ShiftedRange compute_shifted_range(int32_t lo_i32, int32_t hi_i32,
                                          int32_t base_i32, uint8_t w) {
    ShiftedRange r{};
    if (lo_i32 > hi_i32) { r.always_false = true; return r; }
    const int64_t max_d = static_cast<int64_t>(bp_mask(w));
    const int64_t lo_s = static_cast<int64_t>(lo_i32) - static_cast<int64_t>(base_i32);
    const int64_t hi_s = static_cast<int64_t>(hi_i32) - static_cast<int64_t>(base_i32);
    if (lo_s > max_d || hi_s < 0) { r.always_false = true; return r; }
    r.check_lo = (lo_s > 0);
    r.check_hi = (hi_s < max_d);
    r.lo_u = r.check_lo ? static_cast<uint32_t>(lo_s) : 0u;
    r.hi_u = r.check_hi ? static_cast<uint32_t>(hi_s) : static_cast<uint32_t>(max_d);
    r.always_true = (!r.check_lo && !r.check_hi);
    return r;
}

/* Emit vertical 16-lane bit-unpack of vector `v` (0..31) directly from 64B-aligned [base_gpr + word*64] */
inline void emit_unpack_vec(AsmBuf& a, int z_dst, int z_tmp, int base_gpr,
                            uint8_t w, int v, int z_mask_reg, bool mask_in_reg,
                            int scratch_gpr = 0) {
    const int bit_off  = v * static_cast<int>(w);
    const int word_idx = bit_off >> 5;
    const uint8_t bit_pos = static_cast<uint8_t>(bit_off & 31);
    const bool crosses = (bit_pos != 0) && (static_cast<int>(bit_pos) + static_cast<int>(w) > 32);

    a.vmovdqa32_load_z(z_dst, base_gpr, word_idx * 64);
    if (bit_pos != 0) {
        a.vpsrld_zi(z_dst, z_dst, bit_pos);
    }
    if (crosses) {
        a.vmovdqa32_load_z(z_tmp, base_gpr, (word_idx + 1) * 64);
        a.vpslld_zi(z_tmp, z_tmp, static_cast<uint8_t>(32 - bit_pos));
        a.vpord_z(z_dst, z_dst, z_tmp);
    }
    const bool needs_mask = (w < 32) && (static_cast<int>(bit_pos) + static_cast<int>(w) != 32);
    if (needs_mask) {
        if (mask_in_reg) {
            a.vpandd_z(z_dst, z_dst, z_mask_reg);
        } else {
            a.mov_ri32(scratch_gpr, bp_mask(w));
            a.vpbroadcastd_zr(z_tmp, scratch_gpr);
            a.vpandd_z(z_dst, z_dst, z_tmp);
        }
    }
}

/* ============================================================================
 *  Fused Bit-Packed TPC-H Q6 AVX-512F JIT Compiler (512-row mini-blocks)
 *  Zero decompression to RAM, zero vpgather, 0 inner-loop [rdi reloads
 * ============================================================================ */
inline int32_t compile_bp_q6_avx512(const BPQ6Plan& plan, std::vector<uint8_t>& out_code) {
    uint32_t k_dlo = 0, k_dhi = 0, k_clo = 0, k_chi = 0, k_qhi = 0;
    if (csprng_u32(k_dlo) || csprng_u32(k_dhi) || csprng_u32(k_clo) ||
        csprng_u32(k_chi) || csprng_u32(k_qhi)) {
        return OURO_ERR_RNG_FAIL;
    }

    const uint8_t w_date  = plan.cols[0].bit_width;
    const uint8_t w_disc  = plan.cols[1].bit_width;
    const uint8_t w_qty   = plan.cols[2].bit_width;
    const uint8_t w_price = plan.cols[3].bit_width;

    const bool hi_empty = (plan.date_hi == INT32_MIN) || (plan.qty_hi == INT32_MIN);
    const ShiftedRange r_date = hi_empty ? ShiftedRange{false, true, false, false, 0, 0}
        : compute_shifted_range(plan.date_lo, plan.date_hi - 1, plan.cols[0].base_i32, w_date);
    const ShiftedRange r_disc = compute_shifted_range(plan.disc_lo, plan.disc_hi, plan.cols[1].base_i32, w_disc);
    const ShiftedRange r_qty  = hi_empty ? ShiftedRange{false, true, false, false, 0, 0}
        : compute_shifted_range(INT32_MIN, plan.qty_hi - 1, plan.cols[2].base_i32, w_qty);

    const bool always_empty = hi_empty || (plan.always_empty != 0) ||
                              r_date.always_false || r_disc.always_false || r_qty.always_false;

    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, 128);

    if (always_empty) {
        a.lea_disp64(4, 5, -40);
        a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
        a.u8(0xC3);
        out_code = std::move(a.buf);
        return OURO_OK;
    }

    // Prologue-only hoists: rdi = BPQ6Batch*, rsi = BPQ6Plan*, rdx = out, rcx = start_block, r8 = num_blocks
    a.load_m64(12, 7, static_cast<int32_t>(offsetof(BPQ6Batch, date.data)));
    a.load_m64(13, 7, static_cast<int32_t>(offsetof(BPQ6Batch, disc.data)));
    a.load_m64(14, 7, static_cast<int32_t>(offsetof(BPQ6Batch, qty.data)));
    a.load_m64(15, 7, static_cast<int32_t>(offsetof(BPQ6Batch, price.data)));
    a.mov_rr64(3, 2);   // rbx = out
    a.mov_rr64(9, 8);   // r9  = blocks_left
    a.xor_rr32(10, 10); // r10 = matched_rows = 0
    a.xor_rr32(11, 11); // r11 = fast_skip_vecs = 0

    // Advance column pointers by start_block * W * 64
    a.test_rr64(1, 1);
    const size_t jz_start0 = a.jcc_rel32(4);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_date) * 64);  a.add_rr64(12, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_disc) * 64);  a.add_rr64(13, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_qty) * 64);   a.add_rr64(14, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_price) * 64); a.add_rr64(15, 0);
    a.patch_rel32(jz_start0, a.pos());

    a.test_rr64(9, 9);
    const size_t jz_done_early = a.jcc_rel32(4);

    // Pre-broadcast CSPRNG-blinded shifted bounds, masks, and bases (zmm16..zmm27)
    auto bcast_blind = [&](int zd, uint32_t val, uint32_t key) {
        a.mov_ri32(0, val ^ key);
        a.xor_ri32(0, key);
        a.vpbroadcastd_zr(zd, 0);
    };
    auto bcast_plain = [&](int zd, uint32_t val) {
        a.mov_ri32(0, val);
        a.vpbroadcastd_zr(zd, 0);
    };

    a.vpxorq_z(24, 24, 24); // zmm24 = revenue accumulator (8 x int64)
    if (r_date.check_lo) bcast_blind(16, r_date.lo_u, k_dlo);
    if (r_date.check_hi) bcast_blind(17, r_date.hi_u, k_dhi);
    if (r_disc.check_lo) bcast_blind(18, r_disc.lo_u, k_clo);
    if (r_disc.check_hi) bcast_blind(19, r_disc.hi_u, k_chi);
    if (r_qty.check_hi)  bcast_blind(20, r_qty.hi_u,  k_qhi);

    bcast_plain(21, bp_mask(w_date));
    bcast_plain(22, bp_mask(w_disc));
    bcast_plain(23, bp_mask(w_qty));
    bcast_plain(25, bp_mask(w_price));
    if (plan.cols[1].base_i32 != 0) bcast_plain(26, static_cast<uint32_t>(plan.cols[1].base_i32));
    if (plan.cols[3].base_i32 != 0) bcast_plain(27, static_cast<uint32_t>(plan.cols[3].base_i32));

    const bool use_skip = (plan.fast_skip != 0);
    const size_t lbl_block = a.pos();

    // Unrolled 32-vector (512-row) vertical bit-packed loop
    for (int v = 0; v < OURO_BP_VECS_PER_BLOCK; ++v) {
        bool have_mask = false;
        size_t jz_skip_d = 0, jz_skip_c = 0, jz_skip_q = 0;

        if (!r_date.always_true) {
            emit_unpack_vec(a, 0, 6, 12, w_date, v, 21, true);
            if (r_date.check_lo) {
                a.vpcmpud_k(1, 0, 16, 5, 0); // >= lo_u
                have_mask = true;
            }
            if (r_date.check_hi) {
                a.vpcmpud_k(1, 0, 17, 2, have_mask ? 1 : 0); // <= hi_u
                have_mask = true;
            }
            if (use_skip && have_mask) {
                a.kortestw(1, 1);
                jz_skip_d = a.jcc_rel32(4);
            }
        }

        // Unpack discount (always needed for revenue multiplication)
        emit_unpack_vec(a, 1, 6, 13, w_disc, v, 22, true);
        if (!r_disc.always_true) {
            if (r_disc.check_lo) {
                a.vpcmpud_k(1, 1, 18, 5, have_mask ? 1 : 0);
                have_mask = true;
            }
            if (r_disc.check_hi) {
                a.vpcmpud_k(1, 1, 19, 2, have_mask ? 1 : 0);
                have_mask = true;
            }
            if (use_skip && have_mask) {
                a.kortestw(1, 1);
                jz_skip_c = a.jcc_rel32(4);
            }
        }

        if (!r_qty.always_true) {
            emit_unpack_vec(a, 0, 6, 14, w_qty, v, 23, true);
            if (r_qty.check_hi) {
                a.vpcmpud_k(1, 0, 20, 2, have_mask ? 1 : 0);
                have_mask = true;
            }
            if (use_skip && have_mask) {
                a.kortestw(1, 1);
                jz_skip_q = a.jcc_rel32(4);
            }
        }

        if (!have_mask) {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(1, 0);
        }

        // Lazy-unpack price only when at least one lane passed (if fast_skip=1)
        emit_unpack_vec(a, 2, 6, 15, w_price, v, 25, true);
        if (plan.cols[1].base_i32 != 0) a.vpaddd_z(1, 1, 26); // disc = delta + base_disc
        if (plan.cols[3].base_i32 != 0) a.vpaddd_z(2, 2, 27); // price = delta + base_price

        a.kmovw_rk(0, 1);
        a.popcnt_rr32(0, 0);
        a.add_rr64(10, 0);

        // Exact 64-bit price * disc (low 8 then high 8)
        a.vpmovsxdq_zy(4, 2);
        a.vpmovsxdq_zy(5, 1);
        a.vpmuldq_z(4, 4, 5);
        a.vpaddq_z(24, 24, 4, 1);

        a.kshiftrw(2, 1, 8);
        a.vextracti32x8_yz(2, 2, 1);
        a.vextracti32x8_yz(1, 1, 1);
        a.vpmovsxdq_zy(4, 2);
        a.vpmovsxdq_zy(5, 1);
        a.vpmuldq_z(4, 4, 5);
        a.vpaddq_z(24, 24, 4, 2);

        if (use_skip && (jz_skip_d || jz_skip_c || jz_skip_q)) {
            const size_t jmp_next = a.jmp_rel32();
            const size_t lbl_sk = a.pos();
            if (jz_skip_d) a.patch_rel32(jz_skip_d, lbl_sk);
            if (jz_skip_c) a.patch_rel32(jz_skip_c, lbl_sk);
            if (jz_skip_q) a.patch_rel32(jz_skip_q, lbl_sk);
            a.add_ri64(11, 1);
            a.patch_rel32(jmp_next, a.pos());
        }
    }

    // Advance all 4 column pointers to next 512-row mini-block
    a.add_ri64(12, static_cast<int32_t>(w_date) * 64);
    a.add_ri64(13, static_cast<int32_t>(w_disc) * 64);
    a.add_ri64(14, static_cast<int32_t>(w_qty) * 64);
    a.add_ri64(15, static_cast<int32_t>(w_price) * 64);
    a.sub_ri64(9, 1);
    const size_t jnz_blk = a.jcc_rel32(5);
    a.patch_rel32(jnz_blk, lbl_block);

    // Horizontal reduction of zmm24
    a.vmovdqa64_store_rsp64(0, 24);
    a.vzeroupper();
    a.xor_rr32(0, 0);
    for (int lane = 0; lane < 8; ++lane) {
        a.load_m64(2, 4, lane * 8);
        a.add_rr64(0, 2);
    }
    a.add_m64_r(3, static_cast<int32_t>(offsetof(Q6Result, revenue)), 0);
    a.add_m64_r(3, static_cast<int32_t>(offsetof(Q6Result, matched_rows)), 10);
    a.add_m64_r(3, static_cast<int32_t>(offsetof(Q6Result, fast_skip_vecs)), 11);

    a.patch_rel32(jz_done_early, a.pos());
    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    out_code = std::move(a.buf);
    return OURO_OK;
}

/* ============================================================================
 *  Fused Bit-Packed TPC-H Q1 32-ZMM 6-Group AVX-512F JIT Compiler
 *  zmm0..7   : scratch (8)
 *  zmm8..13  : sum_qty[0..5] (6)
 *  zmm14..19 : sum_base_price[0..5] (6)
 *  zmm20..25 : sum_disc_price[0..5] (6)
 *  zmm26..31 : sum_charge[0..5] (6) -> flushed to 128-bit every 512-row block
 * ============================================================================ */
inline int32_t compile_bp_q1_avx512(const BPQ1Plan& plan, std::vector<uint8_t>& out_code) {
    uint32_t k_dhi = 0, k_100 = 0;
    if (csprng_u32(k_dhi) || csprng_u32(k_100)) return OURO_ERR_RNG_FAIL;

    const uint8_t w_date  = plan.cols[0].bit_width;
    const uint8_t w_qty   = plan.cols[1].bit_width;
    const uint8_t w_price = plan.cols[2].bit_width;
    const uint8_t w_disc  = plan.cols[3].bit_width;
    const uint8_t w_tax   = plan.cols[4].bit_width;
    const uint8_t w_gid   = plan.cols[5].bit_width;

    const ShiftedRange r_date = compute_shifted_range(INT32_MIN, plan.date_hi_incl, plan.cols[0].base_i32, w_date);
    const bool always_empty = (plan.always_empty != 0) || r_date.always_false;

    AsmBuf a;
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    // Stack layout (64B aligned):
    // [rsp + 0..383]   : 6 x 64B zmm dump slots for mini-block 128-bit charge flush
    // [rsp + 384..431] : 6 x uint64 count[0..5]
    a.sub_ri64(4, 448);

    if (always_empty) {
        a.lea_disp64(4, 5, -40);
        a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
        a.u8(0xC3);
        out_code = std::move(a.buf);
        return OURO_OK;
    }

    // Prologue-only hoists (all 6 column pointers live in GPRs for the entire kernel!)
    // Incoming: rdi=batch, rsi=plan, rdx=out, rcx=start_block, r8=num_blocks
    a.load_m64(12, 7, static_cast<int32_t>(offsetof(BPQ1Batch, date.data)));
    a.load_m64(13, 7, static_cast<int32_t>(offsetof(BPQ1Batch, qty.data)));
    a.load_m64(14, 7, static_cast<int32_t>(offsetof(BPQ1Batch, price.data)));
    a.load_m64(15, 7, static_cast<int32_t>(offsetof(BPQ1Batch, disc.data)));
    a.load_m64(3,  7, static_cast<int32_t>(offsetof(BPQ1Batch, tax.data)));
    a.load_m64(10, 7, static_cast<int32_t>(offsetof(BPQ1Batch, gid.data)));
    a.mov_rr64(6, 2);   // rsi = out
    a.mov_rr64(9, 8);   // r9  = blocks_left
    a.xor_rr32(11, 11); // r11 = fast_skip_vecs = 0

    // Advance all 6 column pointers by start_block * W * 64
    a.test_rr64(1, 1);
    const size_t jz_s0 = a.jcc_rel32(4);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_date) * 64);  a.add_rr64(12, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_qty) * 64);   a.add_rr64(13, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_price) * 64); a.add_rr64(14, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_disc) * 64);  a.add_rr64(15, 0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_tax) * 64);   a.add_rr64(3,  0);
    a.imul_rri64(0, 1, static_cast<int32_t>(w_gid) * 64);   a.add_rr64(10, 0);
    a.patch_rel32(jz_s0, a.pos());

    a.test_rr64(9, 9);
    const size_t jz_done_early = a.jcc_rel32(4);

    // Zero all 24 ZMM accumulators (zmm8..zmm31) + 6 stack counts
    for (int z = 8; z < 32; ++z) a.vpxorq_z(z, z, z);
    a.xor_rr32(0, 0);
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.store_m64(4, 384 + g * 8, 0);

    // Save r10 (gid ptr) to stack? No, keep r10 free? r10 IS gid ptr! r8 is blocks_left!
    // Actually r9=blocks_left, r10=gid_ptr, r11=fast_skip_vecs, rax/rcx/rdx/rdi/r8 = scratch!
    const size_t lbl_block = a.pos();

    // Unrolled 32-vector mini-block (zero spills, 32 ZMMs active)
    for (int v = 0; v < OURO_BP_VECS_PER_BLOCK; ++v) {
        size_t jz_skip = 0;
        if (!r_date.always_true && r_date.check_hi) {
            emit_unpack_vec(a, 0, 6, 12, w_date, v, 0, false, 0);
            a.mov_ri32(0, r_date.hi_u ^ k_dhi);
            a.xor_ri32(0, k_dhi);
            a.vpbroadcastd_zr(6, 0);
            a.vpcmpud_k(1, 0, 6, 2, 0); // date_delta <= hi_u
            a.kortestw(1, 1);
            jz_skip = a.jcc_rel32(4);
        } else {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(1, 0);
        }

        // Unpack gid -> zmm4, qty -> zmm0, price -> zmm1, disc -> zmm2, tax -> zmm3
        emit_unpack_vec(a, 4, 6, 10, w_gid, v, 0, false, 0);
        if (plan.cols[5].base_i32 != 0) {
            a.mov_ri32(0, static_cast<uint32_t>(plan.cols[5].base_i32));
            a.vpbroadcastd_zr(6, 0);
            a.vpaddd_z(4, 4, 6);
        }

        emit_unpack_vec(a, 0, 6, 13, w_qty, v, 0, false, 0);
        if (plan.cols[1].base_i32 != 0) {
            a.mov_ri32(0, static_cast<uint32_t>(plan.cols[1].base_i32));
            a.vpbroadcastd_zr(6, 0);
            a.vpaddd_z(0, 0, 6);
        }

        emit_unpack_vec(a, 1, 6, 14, w_price, v, 0, false, 0);
        if (plan.cols[2].base_i32 != 0) {
            a.mov_ri32(0, static_cast<uint32_t>(plan.cols[2].base_i32));
            a.vpbroadcastd_zr(6, 0);
            a.vpaddd_z(1, 1, 6);
        }

        emit_unpack_vec(a, 2, 6, 15, w_disc, v, 0, false, 0);
        if (plan.cols[3].base_i32 != 0) {
            a.mov_ri32(0, static_cast<uint32_t>(plan.cols[3].base_i32));
            a.vpbroadcastd_zr(6, 0);
            a.vpaddd_z(2, 2, 6);
        }
        // zmm2 = 100 - disc (CSPRNG-blinded 100)
        a.mov_ri32(0, 100u ^ k_100);
        a.xor_ri32(0, k_100);
        a.vpbroadcastd_zr(7, 0);
        a.vpsubd_z(2, 7, 2);

        emit_unpack_vec(a, 3, 6, 3, w_tax, v, 0, false, 0);
        if (plan.cols[4].base_i32 != 0) {
            a.mov_ri32(0, static_cast<uint32_t>(plan.cols[4].base_i32));
            a.vpbroadcastd_zr(6, 0);
            a.vpaddd_z(3, 3, 6);
        }
        // zmm3 = (100 - disc) * (100 + tax) (guaranteed in signed int32 by Rust planner)
        a.vpaddd_z(3, 7, 3);
        a.vpmulld_z(3, 2, 3);

        // Compute per-group masks k2..k7 (all 16 lanes) and update stack count[0..5]
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
            if (g == 0) a.xor_rr32(0, 0);
            else a.mov_ri32(0, static_cast<uint32_t>(g));
            a.vpbroadcastd_zr(7, 0);
            a.vpcmpd_k(2 + g, 4, 7, 0, 1);
            a.kmovw_rk(0, 2 + g);
            a.popcnt_rr32(0, 0);
            a.add_m64_r(4, 384 + g * 8, 0);
        }

        // Low 8 lanes reduction across 6 groups (zero spills)
        a.vpmovsxdq_zy(5, 0);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(8 + g, 8 + g, 5, static_cast<uint8_t>(2 + g));

        a.vpmovsxdq_zy(6, 1);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(14 + g, 14 + g, 6, static_cast<uint8_t>(2 + g));

        a.vpmovsxdq_zy(5, 2);
        a.vpmuldq_z(5, 6, 5);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(20 + g, 20 + g, 5, static_cast<uint8_t>(2 + g));

        a.vpmovsxdq_zy(5, 3);
        a.vpmuldq_z(5, 6, 5);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(26 + g, 26 + g, 5, static_cast<uint8_t>(2 + g));

        // High 8 lanes
        a.vextracti32x8_yz(0, 0, 1);
        a.vextracti32x8_yz(1, 1, 1);
        a.vextracti32x8_yz(2, 2, 1);
        a.vextracti32x8_yz(3, 3, 1);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.kshiftrw(2 + g, 2 + g, 8);

        a.vpmovsxdq_zy(5, 0);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(8 + g, 8 + g, 5, static_cast<uint8_t>(2 + g));

        a.vpmovsxdq_zy(6, 1);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(14 + g, 14 + g, 6, static_cast<uint8_t>(2 + g));

        a.vpmovsxdq_zy(5, 2);
        a.vpmuldq_z(5, 6, 5);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(20 + g, 20 + g, 5, static_cast<uint8_t>(2 + g));

        a.vpmovsxdq_zy(5, 3);
        a.vpmuldq_z(5, 6, 5);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vpaddq_z(26 + g, 26 + g, 5, static_cast<uint8_t>(2 + g));

        if (jz_skip) {
            const size_t jmp_next = a.jmp_rel32();
            a.patch_rel32(jz_skip, a.pos());
            a.add_ri64(11, 1);
            a.patch_rel32(jmp_next, a.pos());
        }
    }

    // Flush sum_charge[0..5] (zmm26..zmm31) into exact 128-bit out->sum_charge[0..5] after every 512-row mini-block
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        a.vmovdqa64_store_rsp64(g * 64, 26 + g);
        a.vpxorq_z(26 + g, 26 + g, 26 + g);
    }
    const int32_t charge_base = static_cast<int32_t>(offsetof(Q1Result, sum_charge));
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        a.load_m64(1, 6, charge_base + g * 16 + 0); // rcx = lo
        a.load_m64(7, 6, charge_base + g * 16 + 8); // rdi = hi
        for (int lane = 0; lane < 8; ++lane) {
            a.load_m64(0, 4, g * 64 + lane * 8);    // rax = signed 64-bit lane
            a.cqo();                                // rdx = sign extension of rax
            a.add_rr64(1, 0);                       // lo += rax
            a.adc_rr64(7, 2);                       // hi += rdx + CF
        }
        a.store_m64(6, charge_base + g * 16 + 0, 1);
        a.store_m64(6, charge_base + g * 16 + 8, 7);
    }

    // Advance all 6 column pointers to next 512-row mini-block
    a.add_ri64(12, static_cast<int32_t>(w_date) * 64);
    a.add_ri64(13, static_cast<int32_t>(w_qty) * 64);
    a.add_ri64(14, static_cast<int32_t>(w_price) * 64);
    a.add_ri64(15, static_cast<int32_t>(w_disc) * 64);
    a.add_ri64(3,  static_cast<int32_t>(w_tax) * 64);
    a.add_ri64(10, static_cast<int32_t>(w_gid) * 64);
    a.sub_ri64(9, 1);
    const size_t jnz_blk = a.jcc_rel32(5);
    a.patch_rel32(jnz_blk, lbl_block);

    // Epilogue: flush sum_qty, sum_base_price, sum_disc_price (zmm8..25) and count[0..5]
    auto flush_i64_group = [&](int z_base, int32_t out_off) {
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) a.vmovdqa64_store_rsp64(g * 64, z_base + g);
        for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
            a.xor_rr32(0, 0);
            for (int lane = 0; lane < 8; ++lane) {
                a.load_m64(2, 4, g * 64 + lane * 8);
                a.add_rr64(0, 2);
            }
            a.add_m64_r(6, out_off + g * 8, 0);
        }
    };
    flush_i64_group(8,  static_cast<int32_t>(offsetof(Q1Result, sum_qty)));
    flush_i64_group(14, static_cast<int32_t>(offsetof(Q1Result, sum_base_price)));
    flush_i64_group(20, static_cast<int32_t>(offsetof(Q1Result, sum_disc_price)));
    a.vzeroupper();

    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        a.load_m64(0, 4, 384 + g * 8);
        a.add_m64_r(6, static_cast<int32_t>(offsetof(Q1Result, count)) + g * 8, 0);
    }
    a.add_m64_r(6, static_cast<int32_t>(offsetof(Q1Result, fast_skip_vecs)), 11);

    a.patch_rel32(jz_done_early, a.pos());
    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    out_code = std::move(a.buf);
    return OURO_OK;
}

/* Portable scalar bit-packed reader for tails (<512 rows) and non-AVX-512 CPUs */
inline int32_t bp_read_one(const BPColumn& col, size_t row) {
    const size_t w = col.bit_width;
    const size_t b = row / OURO_BP_BLOCK_ROWS;
    const size_t rem = row - b * OURO_BP_BLOCK_ROWS;
    const size_t v = rem / OURO_BP_LANES;
    const size_t lane = rem - v * OURO_BP_LANES;
    const size_t bit_off = v * w;
    const size_t word_idx = bit_off >> 5;
    const uint32_t bit_pos = static_cast<uint32_t>(bit_off & 31);
    const uint32_t* blk = col.data + b * w * OURO_BP_LANES;
    uint32_t delta = blk[word_idx * OURO_BP_LANES + lane] >> bit_pos;
    if (bit_pos != 0 && bit_pos + w > 32) {
        delta |= blk[(word_idx + 1) * OURO_BP_LANES + lane] << (32u - bit_pos);
    }
    delta &= bp_mask(col.bit_width);
    return static_cast<int32_t>(delta + static_cast<uint32_t>(col.base_i32));
}

inline void scalar_bp_q6_range(const BPQ6Batch& batch, const BPQ6Plan& plan,
                               size_t row_start, size_t row_end, Q6Result& out) {
    int64_t rev = 0;
    uint64_t matched = 0;
    for (size_t r = row_start; r < row_end; ++r) {
        const int32_t d = bp_read_one(batch.date, r);
        if (d < plan.date_lo || d >= plan.date_hi) continue;
        const int32_t disc = bp_read_one(batch.disc, r);
        if (disc < plan.disc_lo || disc > plan.disc_hi) continue;
        const int32_t q = bp_read_one(batch.qty, r);
        if (q >= plan.qty_hi) continue;
        const int32_t pr = bp_read_one(batch.price, r);
        rev += static_cast<int64_t>(pr) * static_cast<int64_t>(disc);
        ++matched;
    }
    out.revenue += rev;
    out.matched_rows += matched;
}

inline void scalar_bp_q1_range(const BPQ1Batch& batch, const BPQ1Plan& plan,
                               size_t row_start, size_t row_end, Q1Result& out) {
    __extension__ using ouro_i128 = __int128;
    ouro_i128 ch_acc[OURO_Q1_NUM_GROUPS] = {};
    for (size_t r = row_start; r < row_end; ++r) {
        if (bp_read_one(batch.date, r) > plan.date_hi_incl) continue;
        const int32_t g = bp_read_one(batch.gid, r);
        if (g < 0 || g >= OURO_Q1_NUM_GROUPS) continue;
        const int64_t q  = bp_read_one(batch.qty, r);
        const int64_t pr = bp_read_one(batch.price, r);
        const int64_t fd = 100 - static_cast<int64_t>(bp_read_one(batch.disc, r));
        const int64_t ft = 100 + static_cast<int64_t>(bp_read_one(batch.tax, r));
        out.sum_qty[g] += q;
        out.sum_base_price[g] += pr;
        out.sum_disc_price[g] += pr * fd;
        ch_acc[g] += static_cast<ouro_i128>(pr) * static_cast<ouro_i128>(fd) * static_cast<ouro_i128>(ft);
        out.count[g] += 1;
    }
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        ouro_i128 prev = static_cast<ouro_i128>(out.sum_charge[g].lo) |
                         (static_cast<ouro_i128>(out.sum_charge[g].hi) << 64);
        ouro_i128 next = prev + ch_acc[g];
        out.sum_charge[g].lo = static_cast<uint64_t>(next);
        out.sum_charge[g].hi = static_cast<int64_t>(next >> 64);
    }
}

inline void merge_q1(Q1Result& dst, const Q1Result& src) {
    __extension__ using ouro_i128 = __int128;
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        dst.sum_qty[g] += src.sum_qty[g];
        dst.sum_base_price[g] += src.sum_base_price[g];
        dst.sum_disc_price[g] += src.sum_disc_price[g];
        dst.count[g] += src.count[g];
        ouro_i128 a = static_cast<ouro_i128>(dst.sum_charge[g].lo) |
                      (static_cast<ouro_i128>(dst.sum_charge[g].hi) << 64);
        ouro_i128 b = static_cast<ouro_i128>(src.sum_charge[g].lo) |
                      (static_cast<ouro_i128>(src.sum_charge[g].hi) << 64);
        ouro_i128 s = a + b;
        dst.sum_charge[g].lo = static_cast<uint64_t>(s);
        dst.sum_charge[g].hi = static_cast<int64_t>(s >> 64);
    }
    dst.fast_skip_vecs += src.fast_skip_vecs;
    dst.zm_skipped_blocks += src.zm_skipped_blocks;
}

class BitPackEngine {
public:
    RuntimeCaps caps{};
    QsbrRing<BPQ6KernelFn> q6_ring{};
    QsbrRing<BPQ1KernelFn> q1_ring{};

    int32_t init() {
        caps = detect_caps();
        if (!caps.usable_avx512()) return OURO_OK;
        int32_t rc = q6_ring.init(); if (rc != OURO_OK) return rc;
        return q1_ring.init();
    }

    int32_t compile_q6(const BPQ6Plan& plan) {
        if (ouro_bp_verify_q6_plan(&plan) != OURO_OK) return OURO_ERR_BAD_PLAN_HASH;
        if (!caps.usable_avx512()) return OURO_OK;
        std::vector<uint8_t> code;
        for (int attempt = 0; attempt < 8; ++attempt) {
            int32_t rc = compile_bp_q6_avx512(plan, code);
            if (rc != OURO_OK) return rc;
            rc = q6_ring.swap_in(code.data(), code.size());
            if (rc != OURO_ERR_GADGET_DETECTED) return rc;
        }
        return OURO_ERR_GADGET_DETECTED;
    }

    int32_t compile_q1(const BPQ1Plan& plan) {
        if (ouro_bp_verify_q1_plan(&plan) != OURO_OK) return OURO_ERR_BAD_PLAN_HASH;
        if (!caps.usable_avx512()) return OURO_OK;
        if (plan.safe_mode == OURO_Q1_MODE_SAFE_SCALAR) return OURO_OK;
        std::vector<uint8_t> code;
        for (int attempt = 0; attempt < 8; ++attempt) {
            int32_t rc = compile_bp_q1_avx512(plan, code);
            if (rc != OURO_OK) return rc;
            rc = q1_ring.swap_in(code.data(), code.size());
            if (rc != OURO_ERR_GADGET_DETECTED) return rc;
        }
        return OURO_ERR_GADGET_DETECTED;
    }

    OURO_NO_SAN_FN static void call_q6(BPQ6KernelFn fn, const BPQ6Batch* b,
                                       const BPQ6Plan* p, Q6Result* o,
                                       size_t sblk, size_t nblk) {
        fn(b, p, o, sblk, nblk);
    }

    OURO_NO_SAN_FN static void call_q1(BPQ1KernelFn fn, const BPQ1Batch* b,
                                       const BPQ1Plan* p, Q1Result* o,
                                       size_t sblk, size_t nblk) {
        fn(b, p, o, sblk, nblk);
    }

    Q6Result run_q6(const BPQ6Batch& batch, const BPQ6Plan& plan, size_t threads,
                    bool force_scalar = false) const {
        Q6Result total{};
        if (batch.num_rows == 0 || plan.always_empty) return total;
        const size_t full_blocks = batch.num_rows / OURO_BP_BLOCK_ROWS;
        const size_t tail_start  = full_blocks * OURO_BP_BLOCK_ROWS;
        const bool use_jit = caps.usable_avx512() && !force_scalar;

        if (full_blocks > 0) {
            const size_t nt = std::max<size_t>(1, std::min(threads, full_blocks));
            if (nt == 1) {
                if (use_jit) {
                    auto fn = q6_ring.acquire(0);
                    call_q6(fn, &batch, &plan, &total, 0, full_blocks);
                    q6_ring.release(0);
                } else {
                    scalar_bp_q6_range(batch, plan, 0, tail_start, total);
                }
            } else {
                std::vector<Q6Result> locals(nt);
                std::vector<std::thread> pool;
                pool.reserve(nt);
                for (size_t t = 0; t < nt; ++t) {
                    const size_t sblk = (full_blocks * t) / nt;
                    const size_t eblk = (full_blocks * (t + 1)) / nt;
                    pool.emplace_back([&, t, sblk, eblk]() {
                        if (use_jit) {
                            auto fn = q6_ring.acquire(t);
                            call_q6(fn, &batch, &plan, &locals[t], sblk, eblk - sblk);
                            q6_ring.release(t);
                        } else {
                            scalar_bp_q6_range(batch, plan, sblk * OURO_BP_BLOCK_ROWS,
                                               eblk * OURO_BP_BLOCK_ROWS, locals[t]);
                        }
                    });
                }
                for (auto& th : pool) th.join();
                for (const auto& l : locals) {
                    total.revenue += l.revenue;
                    total.matched_rows += l.matched_rows;
                    total.fast_skip_vecs += l.fast_skip_vecs;
                }
            }
        }
        if (tail_start < batch.num_rows) {
            scalar_bp_q6_range(batch, plan, tail_start, batch.num_rows, total);
        }
        return total;
    }

    Q1Result run_q1(const BPQ1Batch& batch, const BPQ1Plan& plan, size_t threads,
                    bool force_scalar = false) const {
        Q1Result total{};
        if (batch.num_rows == 0 || plan.always_empty) return total;
        const size_t full_blocks = batch.num_rows / OURO_BP_BLOCK_ROWS;
        const size_t tail_start  = full_blocks * OURO_BP_BLOCK_ROWS;
        const bool use_jit = caps.usable_avx512() && !force_scalar &&
                             (plan.safe_mode == OURO_Q1_MODE_FAST_BLOCK);

        if (full_blocks > 0) {
            const size_t nt = std::max<size_t>(1, std::min(threads, full_blocks));
            if (nt == 1) {
                if (use_jit) {
                    auto fn = q1_ring.acquire(0);
                    call_q1(fn, &batch, &plan, &total, 0, full_blocks);
                    q1_ring.release(0);
                } else {
                    scalar_bp_q1_range(batch, plan, 0, tail_start, total);
                }
            } else {
                std::vector<Q1Result> locals(nt);
                std::vector<std::thread> pool;
                pool.reserve(nt);
                for (size_t t = 0; t < nt; ++t) {
                    const size_t sblk = (full_blocks * t) / nt;
                    const size_t eblk = (full_blocks * (t + 1)) / nt;
                    pool.emplace_back([&, t, sblk, eblk]() {
                        if (use_jit) {
                            auto fn = q1_ring.acquire(t);
                            call_q1(fn, &batch, &plan, &locals[t], sblk, eblk - sblk);
                            q1_ring.release(t);
                        } else {
                            scalar_bp_q1_range(batch, plan, sblk * OURO_BP_BLOCK_ROWS,
                                               eblk * OURO_BP_BLOCK_ROWS, locals[t]);
                        }
                    });
                }
                for (auto& th : pool) th.join();
                for (const auto& l : locals) merge_q1(total, l);
            }
        }
        if (tail_start < batch.num_rows) {
            scalar_bp_q1_range(batch, plan, tail_start, batch.num_rows, total);
        }
        return total;
    }

    bool dump_bins(const std::string& dir) const {
        if (!caps.usable_avx512()) return false;
        auto save = [](const std::string& path, const MemfdSlot& s) {
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
            return f.good();
        };
        return save(dir + "/bp_q6_jit.bin", q6_ring.active_slot()) &&
               save(dir + "/bp_q1_jit.bin", q1_ring.active_slot());
    }
};

} // namespace ouro::v24

#endif /* OUROBOROS_EVO_V2_4_BITPACK_JIT_HPP */
