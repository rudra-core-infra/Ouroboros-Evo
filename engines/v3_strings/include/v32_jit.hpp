#ifndef OUROBOROS_EVO_V3_2_JIT_HPP
#define OUROBOROS_EVO_V3_2_JIT_HPP

#include "v32_ir.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <unistd.h>

#if defined(__linux__) && !defined(F_ADD_SEALS)
#include <linux/fcntl.h>
#endif

namespace ouro::v32 {

struct alignas(64) V32GbBlockCtx {
    const uint32_t* str0_codes;
    const uint64_t* str0_null;
    const uint32_t* str1_codes;
    const uint64_t* str1_null;
    const uint32_t* num_data;
    const uint64_t* num_null;
    const uint32_t* key_data;
    const uint64_t* key_null;
    const uint32_t* val_data;
    const uint64_t* val_null;
    const uint64_t* sp0_bm;
    const uint64_t* sp1_bm;
    V32GroupRow*    gb_slots;
    uint64_t        oa_mask;
    uint64_t        fast_skip_vecs;
    uint64_t        matched_rows;
};

struct alignas(64) V32TkBlockCtx {
    const uint32_t* str0_codes;
    const uint64_t* str0_null;
    const uint32_t* str1_codes;
    const uint64_t* str1_null;
    const uint32_t* num_data;
    const uint64_t* num_null;
    const uint32_t* score_data;
    const uint64_t* score_null;
    const uint64_t* sp0_bm;
    const uint64_t* sp1_bm;
    uint64_t        row_base;
    int32_t         has_threshold;
    uint32_t        threshold_u32;
    uint32_t        cand_count;
    uint32_t        cand_cap;
    V32TopKItem*    cand_buf;
    uint64_t        fast_skip_vecs;
    uint64_t        matched_rows;
};

using V32GbKernelFn = void (*)(V32GbBlockCtx* ctx, size_t num_blocks);
using V32TkKernelFn = void (*)(V32TkBlockCtx* ctx, size_t num_blocks);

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

inline int32_t csprng_bytes(void* out, size_t bytes) {
    size_t got = 0;
    auto* dst = static_cast<uint8_t*>(out);
    while (got < bytes) {
        ssize_t n = getrandom(dst + got, bytes - got, 0);
        if (n <= 0) return OURO_V32_ERR_RNG_FAIL;
        got += static_cast<size_t>(n);
    }
    return OURO_V32_OK;
}

inline int32_t csprng_u32(uint32_t& out) { return csprng_bytes(&out, sizeof(out)); }

inline bool scan_forbidden_gadgets(const uint8_t* code, size_t len) {
    for (size_t i = 0; i + 1 < len; ++i) {
        const uint8_t a = code[i];
        if (a != 0x0F && a != 0xCD && a != 0xFF) continue;
        const uint8_t b = code[i + 1];
        if (a == 0x0F && (b == 0x05 || b == 0x34 || b == 0x0B)) return true; // syscall / sysenter / ud2
        if (a == 0xCD && b == 0x80) return true; // int 0x80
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

    int32_t init(size_t size_bytes = OURO_V32_SLOT_SIZE) {
        release();
        size_ = size_bytes;
        fd_ = memfd_create("ouro_v32_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd_ < 0) return OURO_V32_ERR_MMAP_FAIL;
        if (ftruncate(fd_, static_cast<off_t>(size_)) != 0) { release(); return OURO_V32_ERR_MMAP_FAIL; }
        if (fcntl(fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0) {
            release(); return OURO_V32_ERR_SEAL_FAIL;
        }
        rw_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (rw_ == MAP_FAILED) { rw_ = nullptr; release(); return OURO_V32_ERR_MMAP_FAIL; }
        rx_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0));
        if (rx_ == MAP_FAILED) { rx_ = nullptr; release(); return OURO_V32_ERR_MMAP_FAIL; }
        std::memset(rw_, 0xCC, size_); // pre-fault pages with INT3 once at startup
        code_len_ = 0;
        return OURO_V32_OK;
    }

    int32_t publish(const uint8_t* code, size_t len) {
        if (!rw_ || !rx_) return OURO_V32_ERR_MMAP_FAIL;
        if (len + OURO_V32_GUARD_TAIL_BYTES > size_) return OURO_V32_ERR_TOO_LARGE_CODE;
        if (scan_forbidden_gadgets(code, len)) return OURO_V32_ERR_GADGET_DETECTED;
        std::memcpy(rw_, code, len);
        const size_t wipe_end = std::min(size_, std::max(code_len_, len + OURO_V32_GUARD_TAIL_BYTES));
        if (wipe_end > len) std::memset(rw_ + len, 0xCC, wipe_end - len);
        std::atomic_thread_fence(std::memory_order_release);
        code_len_ = len;
        return OURO_V32_OK;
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
        for (size_t i = 0; i < OURO_V32_NUM_SLOTS; ++i) {
            int32_t rc = slots_[i].init(OURO_V32_SLOT_SIZE);
            if (rc != OURO_V32_OK) return rc;
            epochs_[i].store(0, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < OURO_V32_MAX_READERS; ++i) {
            readers_[i].epoch.store(0, std::memory_order_relaxed);
        }
        active_idx_.store(0, std::memory_order_relaxed);
        next_idx_ = 1;
        global_epoch_.store(1, std::memory_order_relaxed);
        return OURO_V32_OK;
    }

    int32_t swap_in(const uint8_t* code, size_t len) {
        const size_t target = next_idx_ % OURO_V32_NUM_SLOTS;
        next_idx_ = (target + 1) % OURO_V32_NUM_SLOTS;
        const uint64_t retire_ep = epochs_[target].load(std::memory_order_acquire);
        if (retire_ep != 0) {
            for (size_t r = 0; r < OURO_V32_MAX_READERS; ++r) {
                while (true) {
                    const uint64_t rep = readers_[r].epoch.load(std::memory_order_acquire);
                    if (rep == 0 || rep > retire_ep) break;
                    std::this_thread::yield();
                }
            }
        }
        int32_t rc = slots_[target].publish(code, len);
        if (rc != OURO_V32_OK) return rc;
        const uint64_t new_ep = global_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        epochs_[target].store(new_ep, std::memory_order_release);
        active_idx_.store(target, std::memory_order_release);
        return OURO_V32_OK;
    }

    FnPtr acquire(size_t reader_id) const {
        const size_t rid = reader_id % OURO_V32_MAX_READERS;
        const uint64_t ep = global_epoch_.load(std::memory_order_acquire);
        readers_[rid].epoch.store(ep, std::memory_order_release);
        const size_t idx = active_idx_.load(std::memory_order_acquire);
        return reinterpret_cast<FnPtr>(const_cast<uint8_t*>(slots_[idx].rx()));
    }

    void release(size_t reader_id) const {
        readers_[reader_id % OURO_V32_MAX_READERS].epoch.store(0, std::memory_order_release);
    }

    const MemfdSlot& active_slot() const {
        return slots_[active_idx_.load(std::memory_order_acquire)];
    }

private:
    struct alignas(64) ReaderSlot { std::atomic<uint64_t> epoch{0}; };
    std::array<MemfdSlot, OURO_V32_NUM_SLOTS> slots_{};
    std::array<std::atomic<uint64_t>, OURO_V32_NUM_SLOTS> epochs_{};
    mutable std::array<ReaderSlot, OURO_V32_MAX_READERS> readers_{};
    std::atomic<size_t>   active_idx_{0};
    size_t                next_idx_{1};
    std::atomic<uint64_t> global_epoch_{1};
};

inline uint32_t v32_mask(uint8_t w) {
    return (w >= 32) ? 0xFFFF'FFFFu : ((1u << w) - 1u);
}

/* Direct-to-EVEX x86-64 Assembler (pointer cursor into pre-allocated buffer) */
class AsmBuf {
public:
    std::vector<uint8_t>& backing;
    uint8_t* base = nullptr;
    size_t   len  = 0;
    size_t   cap  = 0;
    bool     overflow = false;

    explicit AsmBuf(std::vector<uint8_t>& out_buf) : backing(out_buf) {
        if (backing.size() < 65536) backing.resize(65536);
        base = backing.data();
        cap  = backing.size();
        len  = 0;
    }

    void ensure(size_t extra) {
        if (len + extra <= cap) return;
        size_t ncap = std::max(cap * 2, len + extra + 4096);
        backing.resize(ncap);
        base = backing.data();
        cap  = ncap;
    }
    void finalize() { backing.resize(len); }
    void u8(uint8_t v) {
        if (len + 16 > cap) ensure(64);
        base[len++] = v;
    }
    void u32(uint32_t v) {
        if (len + 16 > cap) ensure(64);
        std::memcpy(base + len, &v, 4);
        len += 4;
    }
    void u64(uint64_t v) {
        if (len + 16 > cap) ensure(64);
        std::memcpy(base + len, &v, 8);
        len += 8;
    }
    size_t pos() const { return len; }

    void patch_rel32(size_t disp_pos, size_t target_pos) {
        int32_t rel = static_cast<int32_t>(static_cast<ptrdiff_t>(target_pos) -
                                           static_cast<ptrdiff_t>(disp_pos + 4));
        std::memcpy(base + disp_pos, &rel, 4);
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
    void mov_rr32(int d, int s) { rex(false, s, 0, d); u8(0x89); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void movsxd_rr(int d, int s) { rex(true, d, 0, s); u8(0x63); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void mov_ri32(int d, uint32_t imm) { if (d >= 8) u8(0x41); u8(static_cast<uint8_t>(0xB8 | (d & 7))); u32(imm); }
    void xor_rr32(int d, int s) { rex(false, s, 0, d); u8(0x31); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void xor_ri32(int d, uint32_t imm) { rex(false, 0, 0, d); u8(0x81); u8(static_cast<uint8_t>(0xF0 | (d & 7))); u32(imm); }
    void or_rr32(int d, int s) { rex(false, s, 0, d); u8(0x09); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void and_rr32(int d, int s) { rex(false, s, 0, d); u8(0x21); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void and_rr64(int d, int s) { rex(true, s, 0, d); u8(0x21); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void and_ri64(int d, int8_t imm) { rex(true, 0, 0, d); u8(0x83); u8(static_cast<uint8_t>(0xE0 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
    void and_ri32(int d, uint32_t imm) { rex(false, 0, 0, d); u8(0x81); u8(static_cast<uint8_t>(0xE0 | (d & 7))); u32(imm); }
    void add_rr64(int d, int s) { rex(true, s, 0, d); u8(0x01); u8(static_cast<uint8_t>(0xC0 | ((s & 7) << 3) | (d & 7))); }
    void add_ri64(int d, int32_t imm) {
        rex(true, 0, 0, d);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xC0 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xC0 | (d & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void add_ri32(int d, int32_t imm) {
        rex(false, 0, 0, d);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xC0 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xC0 | (d & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void sub_ri64(int d, int32_t imm) {
        rex(true, 0, 0, d);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void sub_ri32(int d, int32_t imm) {
        rex(false, 0, 0, d);
        if (imm >= -128 && imm <= 127) { u8(0x83); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u32(static_cast<uint32_t>(imm)); }
    }
    void shl_ri64(int d, uint8_t imm) { rex(true, 0, 0, d); u8(0xC1); u8(static_cast<uint8_t>(0xE0 | (d & 7))); u8(imm); }
    void shr_ri32(int d, uint8_t imm) { rex(false, 0, 0, d); u8(0xC1); u8(static_cast<uint8_t>(0xE8 | (d & 7))); u8(imm); }
    void imul_rri32(int d, int s, uint32_t imm) { rex(false, d, 0, s); u8(0x69); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); u32(imm); }
    void test_rr64(int a, int b) { rex(true, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void test_rr32(int a, int b) { rex(false, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_rr32(int a, int b)  { rex(false, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_m32_i(int b, int32_t disp, int32_t imm) {
        rex(false, 0, 0, b);
        if (imm >= -128 && imm <= 127) { u8(0x83); modrm_disp(7, b, disp); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); modrm_disp(7, b, disp); u32(static_cast<uint32_t>(imm)); }
    }
    void cmp_m32_r(int b, int32_t disp, int s) { rex(false, s, 0, b); u8(0x39); modrm_disp(s, b, disp); }
    void bsf_rr32(int d, int s) { rex(false, d, 0, s); u8(0x0F); u8(0xBC); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void bt_m64_r(int b, int idx, int scale, int bit_r) {
        // bt [b + idx*scale], bit_r (64-bit memory offset handled by caller: idx = word_idx, bit_r = bit 0..63)
        const uint8_t sc = (scale == 8) ? 3 : (scale == 4) ? 2 : 0;
        const bool need_disp0 = ((b & 7) == 5);
        rex(true, bit_r, idx, b); u8(0x0F); u8(0xA3);
        u8(static_cast<uint8_t>((need_disp0 ? 0x44 : 0x04) | ((bit_r & 7) << 3)));
        u8(static_cast<uint8_t>((sc << 6) | ((idx & 7) << 3) | (b & 7)));
        if (need_disp0) u8(0x00);
    }
    void bts_rr32(int d, int bit_r) { rex(false, bit_r, 0, d); u8(0x0F); u8(0xAB); u8(static_cast<uint8_t>(0xC0 | ((bit_r & 7) << 3) | (d & 7))); }
    void load_m64(int d, int b, int32_t disp)  { rex(true, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void load_m32(int d, int b, int32_t disp)  { rex(false, d, 0, b); u8(0x8B); modrm_disp(d, b, disp); }
    void load_m32_idx(int d, int b, int idx, int scale) {
        const uint8_t sc = (scale == 4) ? 2 : 0;
        const bool need_disp0 = ((b & 7) == 5);
        rex(false, d, idx, b); u8(0x8B);
        u8(static_cast<uint8_t>((need_disp0 ? 0x44 : 0x04) | ((d & 7) << 3)));
        u8(static_cast<uint8_t>((sc << 6) | ((idx & 7) << 3) | (b & 7)));
        if (need_disp0) u8(0x00);
    }
    void load_zx_m16(int d, int b, int32_t disp) { rex(false, d, 0, b); u8(0x0F); u8(0xB7); modrm_disp(d, b, disp); }
    void store_m64(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void store_m32(int b, int32_t disp, int s) { rex(false, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
    void store_m32_i(int b, int32_t disp, uint32_t imm) { rex(false, 0, 0, b); u8(0xC7); modrm_disp(0, b, disp); u32(imm); }
    void add_m64_r(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x01); modrm_disp(s, b, disp); }
    void add_m64_i(int b, int32_t disp, int32_t imm) {
        rex(true, 0, 0, b);
        if (imm >= -128 && imm <= 127) { u8(0x83); modrm_disp(0, b, disp); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); modrm_disp(0, b, disp); u32(static_cast<uint32_t>(imm)); }
    }
    void add_m32_i(int b, int32_t disp, int32_t imm) {
        rex(false, 0, 0, b);
        if (imm >= -128 && imm <= 127) { u8(0x83); modrm_disp(0, b, disp); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); modrm_disp(0, b, disp); u32(static_cast<uint32_t>(imm)); }
    }
    void lea_disp64(int d, int b, int32_t disp) { rex(true, d, 0, b); u8(0x8D); modrm_disp(d, b, disp); }
    void lea_idx_base(int d, int b, int idx, int scale) {
        const uint8_t sc = (scale == 8) ? 3 : (scale == 4) ? 2 : 0;
        const bool need_disp0 = ((b & 7) == 5);
        rex(true, d, idx, b); u8(0x8D);
        u8(static_cast<uint8_t>((need_disp0 ? 0x44 : 0x04) | ((d & 7) << 3)));
        u8(static_cast<uint8_t>((sc << 6) | ((idx & 7) << 3) | (b & 7)));
        if (need_disp0) u8(0x00);
    }

    // VEX k-mask ops (use 3-byte VEX when gpr >= 8 to encode VEX.B)
    void kmovw_kr(int k, int gpr) {
        if (gpr >= 8) {
            u8(0xC4); u8(0xC1); u8(0x78); u8(0x92);
            u8(static_cast<uint8_t>(0xC0 | ((k & 7) << 3) | (gpr & 7)));
        } else {
            u8(0xC5); u8(0xF8); u8(0x92);
            u8(static_cast<uint8_t>(0xC0 | ((k & 7) << 3) | (gpr & 7)));
        }
    }
    void kmovw_rk(int gpr, int k) {
        if (gpr >= 8) {
            u8(0xC4); u8(0x61); u8(0x78); u8(0x93);
            u8(static_cast<uint8_t>(0xC0 | ((gpr & 7) << 3) | (k & 7)));
        } else {
            u8(0xC5); u8(0xF8); u8(0x93);
            u8(static_cast<uint8_t>(0xC0 | ((gpr & 7) << 3) | (k & 7)));
        }
    }
    void kmovw_kk(int d, int s)   { u8(0xC5); u8(0xF8); u8(0x90); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void kortestw(int a, int b)   { u8(0xC5); u8(0xF8); u8(0x98); u8(static_cast<uint8_t>(0xC0 | ((a & 7) << 3) | (b & 7))); }
    void kandw(int d, int a, int b)  { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x41); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void korw(int d, int a, int b)   { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x45); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void kandnw(int d, int a, int b) { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x42); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void knotw(int d, int s)         { u8(0xC5); u8(0xF8); u8(0x44); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }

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
        evex_mem(1, 1, 0, 2, zd, 0, base, k, z); u8(0x6F);
        if (disp_bytes == 0 && (base & 7) != 5) {
            u8(static_cast<uint8_t>(((zd & 7) << 3) | (base & 7))); if ((base & 7) == 4) u8(0x24);
        } else if ((disp_bytes & 63) == 0 && (disp_bytes / 64) >= -128 && (disp_bytes / 64) <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((zd & 7) << 3) | (base & 7))); if ((base & 7) == 4) u8(0x24);
            u8(static_cast<uint8_t>(disp_bytes / 64));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((zd & 7) << 3) | (base & 7))); if ((base & 7) == 4) u8(0x24);
            u32(static_cast<uint32_t>(disp_bytes));
        }
    }
    void vmovdqa32_store_rsp(int32_t byte_off, int zs) {
        evex_mem(1, 1, 0, 2, zs, 0, 4); u8(0x7F);
        if (byte_off == 0) { u8(static_cast<uint8_t>(((zs & 7) << 3) | 4)); u8(0x24); }
        else if ((byte_off & 63) == 0 && (byte_off / 64) >= -128 && (byte_off / 64) <= 127) {
            u8(static_cast<uint8_t>(0x40 | ((zs & 7) << 3) | 4)); u8(0x24); u8(static_cast<uint8_t>(byte_off / 64));
        } else {
            u8(static_cast<uint8_t>(0x80 | ((zs & 7) << 3) | 4)); u8(0x24); u32(static_cast<uint32_t>(byte_off));
        }
    }
    void vpbroadcastd_zr(int zd, int gpr) { evex_rr(2, 1, 0, 2, zd, 0, gpr); u8(0x7C); u8(static_cast<uint8_t>(0xC0 | ((zd & 7) << 3) | (gpr & 7))); }
    void vpsrld_zi(int zd, int zs, uint8_t imm) { evex_rr(1, 1, 0, 2, 2, zd, zs); u8(0x72); u8(static_cast<uint8_t>(0xC0 | (2 << 3) | (zs & 7))); u8(imm); }
    void vpslld_zi(int zd, int zs, uint8_t imm) { evex_rr(1, 1, 0, 2, 6, zd, zs); u8(0x72); u8(static_cast<uint8_t>(0xC0 | (6 << 3) | (zs & 7))); u8(imm); }
    void vpandd_z(int d, int a, int b) { evex_rr(1, 1, 0, 2, d, a, b); u8(0xDB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpord_z(int d, int a, int b)  { evex_rr(1, 1, 0, 2, d, a, b); u8(0xEB); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
    void vpcmpud_k(int kd, int a, int b, uint8_t imm, uint8_t km = 0) { evex_rr(3, 1, 0, 2, kd, a, b, km, 0); u8(0x1E); u8(static_cast<uint8_t>(0xC0 | ((kd & 7) << 3) | (b & 7))); u8(imm); }
    void vzeroupper() { u8(0xC5); u8(0xF8); u8(0x77); }
};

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
        a.mov_ri32(scratch_gpr, v32_mask(w));
        a.vpbroadcastd_zr(z_tmp, scratch_gpr);
        a.vpandd_z(z_dst, z_dst, z_tmp);
    }
}

/* Emit L1D code-bitset filter over active lanes in k_io using zmm0 (unpacked codes).
 * Clobbers rax, rcx, rdx, r8, r12, r13, r14, k_io. */
inline void emit_bitset_filter_safe(AsmBuf& a, int32_t scratch_off, int32_t bm_ptr_off, int k_io) {
    a.vmovdqa32_store_rsp(scratch_off, 0);
    a.load_m64(13, 4, bm_ptr_off);       // r13 = sp_bm
    a.lea_disp64(12, 4, scratch_off);    // r12 = &scratch[0]
    a.kmovw_rk(0, k_io);                 // eax = in_mask
    a.xor_rr32(8, 8);                    // r8d = out_mask
    a.test_rr32(0, 0);
    const size_t jz_done = a.jcc_rel32(4);
    const size_t lbl_lp = a.pos();
    a.bsf_rr32(1, 0);                    // ecx = lane (0..15)
    a.load_m32_idx(2, 12, 1, 4);         // edx = codes[lane]
    // Compute word index in r14 (wait: r14 may hold ctx/blocks? Caller guarantees scratch regs r12,r13,r14 free!)
    // Use mov rdx -> r14 = edx >> 6, ecx_bit = edx & 63
    a.mov_rr32(14, 2);
    a.shr_ri32(14, 6);                   // r14 = word idx
    a.and_ri32(2, 63);                   // rdx = bit (0..63)
    a.bt_m64_r(13, 14, 8, 2);            // CF = bitset[word] >> bit
    const size_t jnc_skip = a.jcc_rel32(3); // jnc
    a.bts_rr32(8, 1);                    // out_mask |= (1 << lane)
    a.patch_rel32(jnc_skip, a.pos());
    // Clear lowest set bit of eax: rdx = eax - 1; eax &= edx
    a.mov_rr32(2, 0);
    a.sub_ri32(2, 1);
    a.and_rr32(0, 2);
    const size_t jnz_lp = a.jcc_rel32(5);
    a.patch_rel32(jnz_lp, lbl_lp);
    a.patch_rel32(jz_done, a.pos());
    a.kmovw_kr(k_io, 8);
}

/* Inspect lowered dictionary bitset for pure-AVX-512 code-comparison fast paths. */
struct StrBitsetShape {
    bool     is_small_set = false;
    uint32_t set_count    = 0;
    uint32_t set_codes[4] = {};
    bool     is_range     = false;
    uint32_t range_lo     = 0;
    uint32_t range_hi     = 0;
};

inline StrBitsetShape classify_bitset(const V32LoweredStrPred& sp) {
    StrBitsetShape sh{};
    const size_t nw = std::min<size_t>(sp.bm_words, OURO_V32_DICT_BM_WORDS);
    uint32_t total = 0, mn = 0xFFFF'FFFFu, mx = 0;
    for (size_t w = 0; w < nw; ++w) {
        uint64_t x = sp.code_bitset[w];
        while (x) {
            const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(x));
            const uint32_t code = static_cast<uint32_t>(w * 64 + bit);
            if (total < 4) sh.set_codes[total] = code;
            if (code < mn) mn = code;
            if (code > mx) mx = code;
            ++total;
            x &= (x - 1);
        }
    }
    if (total >= 1 && total <= 4) {
        sh.is_small_set = true;
        sh.set_count = total;
    } else if (total >= 2 && (mx - mn + 1) == total) {
        sh.is_range = true;
        sh.range_lo = mn;
        sh.range_hi = mx;
    }
    return sh;
}

inline void emit_str_pred_eval(AsmBuf& a, const V32LoweredStrPred& sp,
                               int32_t codes_off, int32_t null_off,
                               int32_t bm_off, int32_t scratch_off,
                               int v, uint32_t blind_key, int k_dst,
                               int k_in_mask = -1) {
    auto load_valid = [&](int k_out) {
        if (sp.has_null_bm) {
            a.load_m64(1, 4, null_off);
            a.load_zx_m16(0, 1, v * 2);
            a.kmovw_kr(k_out, 0);
            if (k_in_mask >= 0) a.kandw(k_out, k_out, k_in_mask);
        } else if (k_in_mask >= 0) {
            a.kmovw_kk(k_out, k_in_mask);
        } else {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(k_out, 0);
        }
    };
    if (sp.op == OURO_V32_STR_IS_NULL) {
        if (!sp.has_null_bm) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); }
        else {
            a.load_m64(1, 4, null_off);
            a.load_zx_m16(0, 1, v * 2);
            a.kmovw_kr(k_dst, 0);
            a.knotw(k_dst, k_dst);
            if (k_in_mask >= 0) a.kandw(k_dst, k_dst, k_in_mask);
        }
        return;
    }
    if (sp.op == OURO_V32_STR_IS_NOT_NULL) { load_valid(k_dst); return; }
    if (sp.match_mode == OURO_V32_SM_ALWAYS_FALSE) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return; }
    load_valid(k_dst);
    if (sp.match_mode == OURO_V32_SM_ALWAYS_TRUE) return;

    a.load_m64(12, 4, codes_off);
    emit_unpack_vec(a, 0, 6, 12, sp.bit_width, v, 0);
    if (sp.match_mode == OURO_V32_SM_EQ_CODE || sp.match_mode == OURO_V32_SM_NE_CODE) {
        a.mov_ri32(0, sp.target_code ^ blind_key);
        a.xor_ri32(0, blind_key);
        a.vpbroadcastd_zr(1, 0);
        const uint8_t cc = (sp.match_mode == OURO_V32_SM_EQ_CODE) ? 0 : 4;
        a.vpcmpud_k(k_dst, 0, 1, cc, static_cast<uint8_t>(k_dst));
    } else {
        const StrBitsetShape sh = classify_bitset(sp);
        if (sh.is_small_set) {
            // Pure-AVX-512 small-set compare (<=4 codes): zero stack spill, zero branches!
            for (uint32_t i = 0; i < sh.set_count; ++i) {
                const uint32_t bk = blind_key ^ (i * 0x9E3779B1u);
                a.mov_ri32(0, sh.set_codes[i] ^ bk);
                a.xor_ri32(0, bk);
                a.vpbroadcastd_zr(1, 0);
                if (i == 0) a.vpcmpud_k(4, 0, 1, 0, static_cast<uint8_t>(k_dst));
                else {
                    a.vpcmpud_k(5, 0, 1, 0, static_cast<uint8_t>(k_dst));
                    a.korw(4, 4, 5);
                }
            }
            a.kmovw_kk(k_dst, 4);
        } else if (sh.is_range) {
            // Pure-AVX-512 contiguous dictionary-code range check
            a.mov_ri32(0, sh.range_lo ^ blind_key);
            a.xor_ri32(0, blind_key);
            a.vpbroadcastd_zr(1, 0);
            a.vpcmpud_k(k_dst, 0, 1, 5, static_cast<uint8_t>(k_dst));
            const uint32_t bk2 = blind_key ^ 0x85EBCA6Bu;
            a.mov_ri32(0, sh.range_hi ^ bk2);
            a.xor_ri32(0, bk2);
            a.vpbroadcastd_zr(1, 0);
            a.vpcmpud_k(k_dst, 0, 1, 2, static_cast<uint8_t>(k_dst));
        } else {
            emit_bitset_filter_safe(a, scratch_off, bm_off, k_dst);
        }
    }
}

inline void emit_num_pred_eval(AsmBuf& a, const V32GroupByPlan* gb, const V32TopKPlan* tk,
                               int32_t data_off, int32_t null_off, int v,
                               uint32_t bk_lo, uint32_t bk_hi, int k_dst) {
    const bool has_null = gb ? (gb->num_has_null != 0) : (tk->num_has_null != 0);
    const bool af = gb ? (gb->num_always_false != 0) : (tk->num_always_false != 0);
    const bool at = gb ? (gb->num_always_true != 0) : (tk->num_always_true != 0);
    const bool is_ne = gb ? (gb->num_is_ne != 0) : (tk->num_is_ne != 0);
    const bool chk_lo = gb ? (gb->num_check_lo != 0) : (tk->num_check_lo != 0);
    const bool chk_hi = gb ? (gb->num_check_hi != 0) : (tk->num_check_hi != 0);
    const uint32_t lo_u = gb ? gb->num_lo_u32 : tk->num_lo_u32;
    const uint32_t hi_u = gb ? gb->num_hi_u32 : tk->num_hi_u32;
    const uint8_t bw = gb ? gb->num_bw : tk->num_bw;

    if (has_null) {
        a.load_m64(1, 4, null_off);
        a.load_zx_m16(0, 1, v * 2);
        a.kmovw_kr(k_dst, 0);
    } else {
        a.mov_ri32(0, 0xFFFFu);
        a.kmovw_kr(k_dst, 0);
    }
    if (af) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return; }
    if (at) return;

    a.load_m64(12, 4, data_off);
    emit_unpack_vec(a, 0, 6, 12, bw, v, 0);
    if (is_ne) {
        a.mov_ri32(0, lo_u ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
        if (lo_u == hi_u) {
            a.vpcmpud_k(k_dst, 0, 1, 4, static_cast<uint8_t>(k_dst));
        } else {
            a.vpcmpud_k(5, 0, 1, 5, 0);
            a.mov_ri32(0, hi_u ^ bk_hi); a.xor_ri32(0, bk_hi); a.vpbroadcastd_zr(1, 0);
            a.vpcmpud_k(5, 0, 1, 2, 5);
            a.kandnw(k_dst, 5, k_dst);
        }
    } else {
        if (chk_lo && chk_hi && lo_u == hi_u) {
            a.mov_ri32(0, lo_u ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
            a.vpcmpud_k(k_dst, 0, 1, 0, static_cast<uint8_t>(k_dst));
        } else {
            if (chk_lo) {
                a.mov_ri32(0, lo_u ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
                a.vpcmpud_k(k_dst, 0, 1, 5, static_cast<uint8_t>(k_dst));
            }
            if (chk_hi) {
                a.mov_ri32(0, hi_u ^ bk_hi); a.xor_ri32(0, bk_hi); a.vpbroadcastd_zr(1, 0);
                a.vpcmpud_k(k_dst, 0, 1, 2, static_cast<uint8_t>(k_dst));
            }
        }
    }
}

/* Kernel 1: Direct-to-EVEX String Filter + General GROUP BY (Tier 1 Dense + Tier 2 Sparse OA) */
inline int32_t compile_str_filter_groupby_avx512(const V32GroupByPlan& plan, std::vector<uint8_t>& out_code) {
    if (ouro_v32_verify_gb_plan(&plan) != OURO_V32_OK) return OURO_V32_ERR_BAD_PLAN_HASH;

    uint32_t bk[4] = {};
    if (csprng_bytes(bk, sizeof(bk)) != OURO_V32_OK) return OURO_V32_ERR_RNG_FAIL;
    const uint32_t bk0 = bk[0], bk1 = bk[1], bkn_lo = bk[2], bkn_hi = bk[3];

    // Stack frame (64B aligned)
    enum : int32_t {
        OFF_KEY_VEC  = 0,    // 64B
        OFF_VAL_VEC  = 64,   // 64B
        OFF_SCRATCH  = 128,  // 64B
        OFF_STR0_C   = 192,
        OFF_STR0_N   = 200,
        OFF_STR1_C   = 208,
        OFF_STR1_N   = 216,
        OFF_NUM_D    = 224,
        OFF_NUM_N    = 232,
        OFF_KEY_D    = 240,
        OFF_KEY_N    = 248,
        OFF_VAL_D    = 256,
        OFF_VAL_N    = 264,
        OFF_SP0_BM   = 272,
        OFF_SP1_BM   = 280,
        OFF_GB_SLOTS = 288,
        OFF_OA_MASK  = 296,
        OFF_VAL_MASK = 304,  // uint32_t valid mask for current vec
        OFF_SKIP     = 312,
        OFF_MATCHED  = 320,
        OFF_BLOCKS   = 328,
        OFF_CTX_SAV  = 336,
        FRAME_SZ     = 384
    };

    AsmBuf a(out_code);
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, FRAME_SZ);

    // Prologue-only load of V32GbBlockCtx fields (0 inner-loop [rdi reloads!)
    a.store_m64(4, OFF_CTX_SAV, 7);
    a.store_m64(4, OFF_BLOCKS, 6); // rsi = num_blocks
    a.xor_rr32(0, 0);
    a.store_m64(4, OFF_SKIP, 0);
    a.store_m64(4, OFF_MATCHED, 0);

    auto cp_ptr = [&](int32_t src_off, int32_t dst_off) {
        a.load_m64(0, 7, src_off); a.store_m64(4, dst_off, 0);
    };
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, str0_codes)), OFF_STR0_C);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, str0_null)),  OFF_STR0_N);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, str1_codes)), OFF_STR1_C);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, str1_null)),  OFF_STR1_N);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, num_data)),   OFF_NUM_D);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, num_null)),   OFF_NUM_N);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, key_data)),   OFF_KEY_D);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, key_null)),   OFF_KEY_N);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, val_data)),   OFF_VAL_D);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, val_null)),   OFF_VAL_N);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, sp0_bm)),     OFF_SP0_BM);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, sp1_bm)),     OFF_SP1_BM);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, gb_slots)),   OFF_GB_SLOTS);
    cp_ptr(static_cast<int32_t>(offsetof(V32GbBlockCtx, oa_mask)),    OFF_OA_MASK);

    a.load_m64(0, 4, OFF_BLOCKS);
    a.test_rr64(0, 0);
    const size_t jz_early = a.jcc_rel32(4);

    const bool const_false = (plan.use_str0 && plan.sp0.op != OURO_V32_STR_IS_NULL && plan.sp0.op != OURO_V32_STR_IS_NOT_NULL && plan.sp0.match_mode == OURO_V32_SM_ALWAYS_FALSE) ||
                             (plan.use_str0 && plan.sp0.op == OURO_V32_STR_IS_NULL && !plan.sp0.has_null_bm) ||
                             (plan.use_str1 && plan.sp1.op != OURO_V32_STR_IS_NULL && plan.sp1.op != OURO_V32_STR_IS_NOT_NULL && plan.sp1.match_mode == OURO_V32_SM_ALWAYS_FALSE) ||
                             (plan.use_str1 && plan.sp1.op == OURO_V32_STR_IS_NULL && !plan.sp1.has_null_bm) ||
                             (plan.use_num && plan.num_always_false);

    if (!const_false) {
        const size_t lbl_blk = a.pos();
        std::vector<size_t> skips;
        skips.reserve(4);
        for (int v = 0; v < OURO_V32_VECS_PER_BLOCK; ++v) {
            skips.clear();
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(1, 0);

            // Evaluate the cheaper/more-selective string predicate first so kortestw skips expensive bitsets!
            const auto sp0_sh = plan.use_str0 ? classify_bitset(plan.sp0) : StrBitsetShape{};
            const auto sp1_sh = plan.use_str1 ? classify_bitset(plan.sp1) : StrBitsetShape{};
            const bool sp0_fast = plan.sp0.match_mode != OURO_V32_SM_BITSET || sp0_sh.is_small_set || sp0_sh.is_range;
            const bool sp1_fast = plan.sp1.match_mode != OURO_V32_SM_BITSET || sp1_sh.is_small_set || sp1_sh.is_range;
            const bool flip_str = plan.use_str0 && plan.use_str1 &&
                                  ((sp1_fast && !sp0_fast) || (sp1_fast == sp0_fast && plan.sp1.match_count < plan.sp0.match_count));

            auto eval_s0 = [&]() {
                if (!plan.use_str0) return;
                emit_str_pred_eval(a, plan.sp0, OFF_STR0_C, OFF_STR0_N, OFF_SP0_BM, OFF_SCRATCH, v, bk0, 2, 1);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            };
            auto eval_s1 = [&]() {
                if (!plan.use_str1) return;
                emit_str_pred_eval(a, plan.sp1, OFF_STR1_C, OFF_STR1_N, OFF_SP1_BM, OFF_SCRATCH, v, bk1, 2, 1);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            };

            if (flip_str) { eval_s1(); eval_s0(); }
            else { eval_s0(); eval_s1(); }
            if (plan.use_num) {
                emit_num_pred_eval(a, &plan, nullptr, OFF_NUM_D, OFF_NUM_N, v, bkn_lo, bkn_hi, 2);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            }
            if (plan.key_has_null) {
                a.load_m64(1, 4, OFF_KEY_N);
                a.load_zx_m16(0, 1, v * 2);
                a.kmovw_kr(2, 0);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            }

            // Lazy unpack of key & val only for vectors with >= 1 surviving row!
            a.load_m64(12, 4, OFF_KEY_D);
            emit_unpack_vec(a, 0, 6, 12, plan.key_bw, v, 0);
            a.vmovdqa32_store_rsp(OFF_KEY_VEC, 0);

            a.load_m64(12, 4, OFF_VAL_D);
            emit_unpack_vec(a, 0, 6, 12, plan.val_bw, v, 0);
            a.vmovdqa32_store_rsp(OFF_VAL_VEC, 0);

            if (plan.val_has_null) {
                a.load_m64(1, 4, OFF_VAL_N);
                a.load_zx_m16(0, 1, v * 2);
                a.store_m32(4, OFF_VAL_MASK, 0);
            } else {
                a.store_m32_i(4, OFF_VAL_MASK, 0xFFFFu);
            }

            // Inline scatter loop over surviving set bits in k1 -> Tier 1 Dense OR Tier 2 Sparse OA
            a.kmovw_rk(3, 1);                    // ebx = pass_mask
            a.load_m64(15, 4, OFF_GB_SLOTS);     // r15 = gb_slots
            a.lea_disp64(12, 4, OFF_KEY_VEC);    // r12 = &key_vec[0]
            a.lea_disp64(13, 4, OFF_VAL_VEC);    // r13 = &val_vec[0]

            const size_t lbl_lane = a.pos();
            a.bsf_rr32(1, 3);                    // ecx = lane (0..15)
            a.load_m32_idx(8, 12, 1, 4);         // r8d = key_delta
            if (plan.key_base_i32 != 0) a.add_ri32(8, plan.key_base_i32); // r8d = real key (i32)

            if (plan.gb_tier == OURO_V32_GB_TIER_DENSE) {
                a.mov_rr32(9, 8);
                if (plan.dense_base != 0) a.sub_ri32(9, plan.dense_base); // r9d = unsigned idx
                // Zero-extend already guaranteed by 32-bit write to r9d!
                a.shl_ri64(9, 5);                // r9 = idx * 32 (sizeof(V32GroupRow))
                a.add_rr64(9, 15);               // r9 = &gb_slots[idx]
                a.cmp_m32_i(9, 4, 0);
                const size_t jnz_occ = a.jcc_rel32(5);
                a.store_m32(9, 0, 8);            // slot.key = key
                a.store_m32_i(9, 4, 1);          // slot.occupied = 1
                a.patch_rel32(jnz_occ, a.pos());
            } else {
                // Tier 2 Sparse OA: explicit occupied flag, NEVER key == 0 sentinel!
                a.load_m64(10, 4, OFF_OA_MASK);  // r10 = oa_mask
                a.imul_rri32(11, 8, 0x9E3779B1u); // r11d = Knuth hash
                a.and_rr64(11, 10);              // r11 = slot_idx
                const size_t lbl_probe = a.pos();
                a.mov_rr64(9, 11);
                a.shl_ri64(9, 5);
                a.add_rr64(9, 15);               // r9 = &gb_slots[slot_idx]
                a.load_m32(0, 9, 4);             // eax = occupied
                a.test_rr32(0, 0);
                const size_t jz_claim = a.jcc_rel32(4);
                a.cmp_m32_r(9, 0, 8);            // slot.key == key?
                const size_t je_found = a.jcc_rel32(4);
                a.add_ri64(11, 1);
                a.and_rr64(11, 10);
                const size_t jmp_probe = a.jmp_rel32();
                a.patch_rel32(jmp_probe, lbl_probe);
                a.patch_rel32(jz_claim, a.pos());
                a.store_m32(9, 0, 8);            // slot.key = key
                a.store_m32_i(9, 4, 1);          // slot.occupied = 1
                a.patch_rel32(je_found, a.pos());
            }

            // Update count, matched_rows, and (if val valid) sum/min/max
            a.add_m64_i(9, 8, 1);                // slot.count += 1
            a.add_m64_i(4, OFF_MATCHED, 1);
            a.load_m32(0, 4, OFF_VAL_MASK);
            // Check bit `ecx` of eax
            a.mov_ri32(2, 1);
            // shift eax right by cl -> test al, 1
            a.u8(0xD3); a.u8(0xE8);              // shr eax, cl
            a.and_rr32(0, 2);
            const size_t jz_vnull = a.jcc_rel32(4);

            a.load_m32_idx(8, 13, 1, 4);         // r8d = val_delta
            if (plan.val_base_i32 != 0) a.add_ri32(8, plan.val_base_i32); // r8d = real val (i32)
            a.movsxd_rr(0, 8);                   // rax = (int64_t)val
            a.add_m64_r(9, 16, 0);               // slot.sum_i64 += val
            a.cmp_m32_i(9, 4, 2);                // occupied == 2?
            const size_t je_mm = a.jcc_rel32(4);
            a.store_m32_i(9, 4, 2);              // occupied = 2
            a.store_m32(9, 24, 8);               // min = val
            a.store_m32(9, 28, 8);               // max = val
            const size_t jmp_mmd = a.jmp_rel32();
            a.patch_rel32(je_mm, a.pos());
            a.cmp_m32_r(9, 24, 8);               // cmp min, val
            const size_t jle_mn = a.jcc_rel32(14); // jle (min <= val)
            a.store_m32(9, 24, 8);
            a.patch_rel32(jle_mn, a.pos());
            a.cmp_m32_r(9, 28, 8);               // cmp max, val
            const size_t jge_mx = a.jcc_rel32(13); // jge (max >= val)
            a.store_m32(9, 28, 8);
            a.patch_rel32(jge_mx, a.pos());
            a.patch_rel32(jmp_mmd, a.pos());
            a.patch_rel32(jz_vnull, a.pos());

            // Clear lowest set bit of ebx (pass_mask)
            a.mov_rr32(2, 3);
            a.sub_ri32(2, 1);
            a.and_rr32(3, 2);
            const size_t jnz_lane = a.jcc_rel32(5);
            a.patch_rel32(jnz_lane, lbl_lane);

            if (!skips.empty()) {
                const size_t jmp_nxt = a.jmp_rel32();
                const size_t lbl_sk = a.pos();
                for (size_t jp : skips) a.patch_rel32(jp, lbl_sk);
                a.add_m64_i(4, OFF_SKIP, 1);
                a.patch_rel32(jmp_nxt, a.pos());
            }
        }

        // Advance column pointers by 1 mini-block
        if (plan.use_str0) {
            a.add_m64_i(4, OFF_STR0_C, static_cast<int32_t>(plan.sp0.bit_width) * 64);
            if (plan.sp0.has_null_bm) a.add_m64_i(4, OFF_STR0_N, 64);
        }
        if (plan.use_str1) {
            a.add_m64_i(4, OFF_STR1_C, static_cast<int32_t>(plan.sp1.bit_width) * 64);
            if (plan.sp1.has_null_bm) a.add_m64_i(4, OFF_STR1_N, 64);
        }
        if (plan.use_num) {
            a.add_m64_i(4, OFF_NUM_D, static_cast<int32_t>(plan.num_bw) * 64);
            if (plan.num_has_null) a.add_m64_i(4, OFF_NUM_N, 64);
        }
        a.add_m64_i(4, OFF_KEY_D, static_cast<int32_t>(plan.key_bw) * 64);
        if (plan.key_has_null) a.add_m64_i(4, OFF_KEY_N, 64);
        a.add_m64_i(4, OFF_VAL_D, static_cast<int32_t>(plan.val_bw) * 64);
        if (plan.val_has_null) a.add_m64_i(4, OFF_VAL_N, 64);

        a.load_m64(0, 4, OFF_BLOCKS);
        a.sub_ri64(0, 1);
        a.store_m64(4, OFF_BLOCKS, 0);
        const size_t jnz_blk = a.jcc_rel32(5);
        a.patch_rel32(jnz_blk, lbl_blk);
    }

    a.vzeroupper();
    a.load_m64(7, 4, OFF_CTX_SAV);
    a.load_m64(0, 4, OFF_SKIP);
    a.add_m64_r(7, static_cast<int32_t>(offsetof(V32GbBlockCtx, fast_skip_vecs)), 0);
    a.load_m64(0, 4, OFF_MATCHED);
    a.add_m64_r(7, static_cast<int32_t>(offsetof(V32GbBlockCtx, matched_rows)), 0);

    a.patch_rel32(jz_early, a.pos());
    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    a.finalize();
    return OURO_V32_OK;
}

/* Kernel 2: Direct-to-EVEX Filtered Compressed Top-K (AVX-512F threshold pruning) */
inline int32_t compile_filtered_topk_avx512(const V32TopKPlan& plan, std::vector<uint8_t>& out_code) {
    if (ouro_v32_verify_topk_plan(&plan) != OURO_V32_OK) return OURO_V32_ERR_BAD_PLAN_HASH;

    uint32_t bk[4] = {};
    if (csprng_bytes(bk, sizeof(bk)) != OURO_V32_OK) return OURO_V32_ERR_RNG_FAIL;
    const uint32_t bk0 = bk[0], bk1 = bk[1], bkn_lo = bk[2], bkn_hi = bk[3];

    enum : int32_t {
        OFF_SCORE_VEC = 0,   // 64B
        OFF_SCRATCH   = 64,  // 64B
        OFF_STR0_C    = 128,
        OFF_STR0_N    = 136,
        OFF_STR1_C    = 144,
        OFF_STR1_N    = 152,
        OFF_NUM_D     = 160,
        OFF_NUM_N     = 168,
        OFF_SCORE_D   = 176,
        OFF_SCORE_N   = 184,
        OFF_SP0_BM    = 192,
        OFF_SP1_BM    = 200,
        OFF_ROW_BASE  = 208,
        OFF_HAS_THR   = 216,
        OFF_THR_U32   = 220,
        OFF_CAND_CNT  = 224,
        OFF_CAND_CAP  = 228,
        OFF_CAND_BUF  = 232,
        OFF_SKIP      = 240,
        OFF_MATCHED   = 248,
        OFF_BLOCKS    = 256,
        OFF_CTX_SAV   = 264,
        FRAME_SZ      = 320
    };

    AsmBuf a(out_code);
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, FRAME_SZ);

    a.store_m64(4, OFF_CTX_SAV, 7);
    a.store_m64(4, OFF_BLOCKS, 6);
    a.xor_rr32(0, 0);
    a.store_m64(4, OFF_SKIP, 0);
    a.store_m64(4, OFF_MATCHED, 0);

    auto cp64 = [&](int32_t s, int32_t d) { a.load_m64(0, 7, s); a.store_m64(4, d, 0); };
    auto cp32 = [&](int32_t s, int32_t d) { a.load_m32(0, 7, s); a.store_m32(4, d, 0); };
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, str0_codes)), OFF_STR0_C);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, str0_null)),  OFF_STR0_N);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, str1_codes)), OFF_STR1_C);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, str1_null)),  OFF_STR1_N);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, num_data)),   OFF_NUM_D);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, num_null)),   OFF_NUM_N);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, score_data)), OFF_SCORE_D);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, score_null)), OFF_SCORE_N);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, sp0_bm)),     OFF_SP0_BM);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, sp1_bm)),     OFF_SP1_BM);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, row_base)),   OFF_ROW_BASE);
    cp32(static_cast<int32_t>(offsetof(V32TkBlockCtx, has_threshold)), OFF_HAS_THR);
    cp32(static_cast<int32_t>(offsetof(V32TkBlockCtx, threshold_u32)), OFF_THR_U32);
    cp32(static_cast<int32_t>(offsetof(V32TkBlockCtx, cand_count)), OFF_CAND_CNT);
    cp32(static_cast<int32_t>(offsetof(V32TkBlockCtx, cand_cap)),   OFF_CAND_CAP);
    cp64(static_cast<int32_t>(offsetof(V32TkBlockCtx, cand_buf)),   OFF_CAND_BUF);

    a.load_m64(0, 4, OFF_BLOCKS);
    a.test_rr64(0, 0);
    const size_t jz_early = a.jcc_rel32(4);

    const bool const_false = (plan.use_str0 && plan.sp0.op != OURO_V32_STR_IS_NULL && plan.sp0.op != OURO_V32_STR_IS_NOT_NULL && plan.sp0.match_mode == OURO_V32_SM_ALWAYS_FALSE) ||
                             (plan.use_str0 && plan.sp0.op == OURO_V32_STR_IS_NULL && !plan.sp0.has_null_bm) ||
                             (plan.use_str1 && plan.sp1.op != OURO_V32_STR_IS_NULL && plan.sp1.op != OURO_V32_STR_IS_NOT_NULL && plan.sp1.match_mode == OURO_V32_SM_ALWAYS_FALSE) ||
                             (plan.use_str1 && plan.sp1.op == OURO_V32_STR_IS_NULL && !plan.sp1.has_null_bm) ||
                             (plan.use_num && plan.num_always_false);

    if (!const_false) {
        // Broadcast threshold_u32 into zmm23 once before the loop
        a.load_m32(0, 4, OFF_THR_U32);
        a.vpbroadcastd_zr(23, 0);

        const size_t lbl_blk = a.pos();
        std::vector<size_t> skips;
        skips.reserve(6);
        for (int v = 0; v < OURO_V32_VECS_PER_BLOCK; ++v) {
            skips.clear();
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(1, 0);

            // Check score >= threshold_u32 FIRST when threshold is active (skips 99%+ of string filters!)
            if (plan.score_has_null) {
                a.load_m64(1, 4, OFF_SCORE_N);
                a.load_zx_m16(0, 1, v * 2);
                a.kmovw_kr(2, 0);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            }
            a.load_m64(12, 4, OFF_SCORE_D);
            emit_unpack_vec(a, 0, 6, 12, plan.score_bw, v, 0);
            a.vmovdqa32_store_rsp(OFF_SCORE_VEC, 0);

            a.load_m32(0, 4, OFF_HAS_THR);
            a.test_rr32(0, 0);
            const size_t jz_nothr = a.jcc_rel32(4);
            a.vpcmpud_k(1, 0, 23, 5, 1); // k1 &= (score_delta >= threshold_u32) (keep ties!)
            a.kortestw(1, 1);
            skips.push_back(a.jcc_rel32(4));
            a.patch_rel32(jz_nothr, a.pos());

            if (plan.use_str0) {
                emit_str_pred_eval(a, plan.sp0, OFF_STR0_C, OFF_STR0_N, OFF_SP0_BM, OFF_SCRATCH, v, bk0, 2, 1);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            }
            if (plan.use_str1) {
                emit_str_pred_eval(a, plan.sp1, OFF_STR1_C, OFF_STR1_N, OFF_SP1_BM, OFF_SCRATCH, v, bk1, 2, 1);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            }
            if (plan.use_num) {
                emit_num_pred_eval(a, nullptr, &plan, OFF_NUM_D, OFF_NUM_N, v, bkn_lo, bkn_hi, 2);
                a.kandw(1, 1, 2);
                a.kortestw(1, 1);
                skips.push_back(a.jcc_rel32(4));
            }

            // Surviving candidates in k1 -> emit into cand_buf[]
            a.kmovw_rk(3, 1);
            a.lea_disp64(12, 4, OFF_SCORE_VEC);
            a.load_m64(15, 4, OFF_CAND_BUF);
            a.load_m32(14, 4, OFF_CAND_CAP);

            const size_t lbl_l = a.pos();
            a.load_m32(9, 4, OFF_CAND_CNT); // r9d = cand_count
            a.cmp_rr32(9, 14);
            const size_t jae_full = a.jcc_rel32(3); // jae -> skip write if buffer full
            a.bsf_rr32(1, 3);               // ecx = lane
            a.load_m32_idx(8, 12, 1, 4);    // r8d = score_delta
            if (plan.score_base_i32 != 0) a.add_ri32(8, plan.score_base_i32);
            // slot = cand_buf + cand_count * 16 (sizeof(V32TopKItem))
            a.mov_rr64(10, 9);
            a.u8(0x49); a.u8(0xC1); a.u8(0xE2); a.u8(4); // shl r10, 4
            a.add_rr64(10, 15);
            a.store_m32(10, 0, 8);          // item.key = score
            a.store_m32_i(10, 4, 0);        // item.pad = 0
            a.load_m64(0, 4, OFF_ROW_BASE); // rax = row_base
            a.add_ri64(0, v * OURO_V32_LANES);
            a.add_rr64(0, 1);               // rax = row_id
            a.store_m64(10, 8, 0);          // item.row_id
            a.add_m32_i(4, OFF_CAND_CNT, 1);
            a.add_m64_i(4, OFF_MATCHED, 1);
            a.patch_rel32(jae_full, a.pos());

            a.mov_rr32(2, 3);
            a.sub_ri32(2, 1);
            a.and_rr32(3, 2);
            const size_t jnz_l = a.jcc_rel32(5);
            a.patch_rel32(jnz_l, lbl_l);

            if (!skips.empty()) {
                const size_t jmp_n = a.jmp_rel32();
                const size_t lbl_s = a.pos();
                for (size_t jp : skips) a.patch_rel32(jp, lbl_s);
                a.add_m64_i(4, OFF_SKIP, 1);
                a.patch_rel32(jmp_n, a.pos());
            }
        }

        if (plan.use_str0) {
            a.add_m64_i(4, OFF_STR0_C, static_cast<int32_t>(plan.sp0.bit_width) * 64);
            if (plan.sp0.has_null_bm) a.add_m64_i(4, OFF_STR0_N, 64);
        }
        if (plan.use_str1) {
            a.add_m64_i(4, OFF_STR1_C, static_cast<int32_t>(plan.sp1.bit_width) * 64);
            if (plan.sp1.has_null_bm) a.add_m64_i(4, OFF_STR1_N, 64);
        }
        if (plan.use_num) {
            a.add_m64_i(4, OFF_NUM_D, static_cast<int32_t>(plan.num_bw) * 64);
            if (plan.num_has_null) a.add_m64_i(4, OFF_NUM_N, 64);
        }
        a.add_m64_i(4, OFF_SCORE_D, static_cast<int32_t>(plan.score_bw) * 64);
        if (plan.score_has_null) a.add_m64_i(4, OFF_SCORE_N, 64);
        a.add_m64_i(4, OFF_ROW_BASE, OURO_V32_BLOCK_ROWS);

        a.load_m64(0, 4, OFF_BLOCKS);
        a.sub_ri64(0, 1);
        a.store_m64(4, OFF_BLOCKS, 0);
        const size_t jnz_b = a.jcc_rel32(5);
        a.patch_rel32(jnz_b, lbl_blk);
    }

    a.vzeroupper();
    a.load_m64(7, 4, OFF_CTX_SAV);
    a.load_m32(0, 4, OFF_CAND_CNT);
    a.store_m32(7, static_cast<int32_t>(offsetof(V32TkBlockCtx, cand_count)), 0);
    a.load_m64(0, 4, OFF_SKIP);
    a.add_m64_r(7, static_cast<int32_t>(offsetof(V32TkBlockCtx, fast_skip_vecs)), 0);
    a.load_m64(0, 4, OFF_MATCHED);
    a.add_m64_r(7, static_cast<int32_t>(offsetof(V32TkBlockCtx, matched_rows)), 0);

    a.patch_rel32(jz_early, a.pos());
    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    a.finalize();
    return OURO_V32_OK;
}

/* ============================================================================
 *  Portable Scalar Helpers & Exact Min-Heap for Top-K
 * ============================================================================ */
inline bool bm_valid_cpp(const uint64_t* bm, size_t r) {
    if (!bm) return true;
    return ((bm[r >> 6] >> (r & 63)) & 1ULL) != 0;
}

inline uint32_t unpack_delta_cpp(const uint32_t* data, uint8_t bw, size_t row) {
    const size_t w = bw;
    const size_t b = row / OURO_V32_BLOCK_ROWS;
    const size_t rem = row - b * OURO_V32_BLOCK_ROWS;
    const size_t v = rem / OURO_V32_LANES;
    const size_t lane = rem - v * OURO_V32_LANES;
    const size_t bo = v * w;
    const size_t wi = bo >> 5;
    const uint32_t bp = static_cast<uint32_t>(bo & 31);
    const uint32_t* blk = data + b * w * OURO_V32_LANES;
    uint32_t d = blk[wi * OURO_V32_LANES + lane] >> bp;
    if (bp != 0 && bp + w > 32) d |= blk[(wi + 1) * OURO_V32_LANES + lane] << (32u - bp);
    return d & v32_mask(bw);
}

inline bool eval_sp_cpp(const V32LoweredStrPred& sp, const V32StrCol* col, size_t r) {
    const bool valid = bm_valid_cpp(col->null_bitmap, r);
    if (sp.op == OURO_V32_STR_IS_NULL) return !valid;
    if (sp.op == OURO_V32_STR_IS_NOT_NULL) return valid;
    if (!valid) return false;
    switch (sp.match_mode) {
        case OURO_V32_SM_ALWAYS_FALSE: return false;
        case OURO_V32_SM_ALWAYS_TRUE:  return true;
        case OURO_V32_SM_EQ_CODE:      return unpack_delta_cpp(col->codes, col->bit_width, r) == sp.target_code;
        case OURO_V32_SM_NE_CODE:      return unpack_delta_cpp(col->codes, col->bit_width, r) != sp.target_code;
        case OURO_V32_SM_BITSET: {
            const uint32_t c = unpack_delta_cpp(col->codes, col->bit_width, r);
            return ((sp.code_bitset[c >> 6] >> (c & 63)) & 1ULL) != 0;
        }
        default: return false;
    }
}

inline bool eval_num_cpp(const V32NumPred& np, const V32ColI32* col, size_t r) {
    if (np.op == OURO_V32_NUM_NONE) return true;
    if (!bm_valid_cpp(col->null_bitmap, r)) return false;
    const int32_t v = static_cast<int32_t>(unpack_delta_cpp(col->data, col->bit_width, r) + static_cast<uint32_t>(col->base_i32));
    switch (np.op) {
        case OURO_V32_NUM_EQ: return v == np.lo;
        case OURO_V32_NUM_NE: return v != np.lo;
        case OURO_V32_NUM_LT: return v < np.lo;
        case OURO_V32_NUM_LE: return v <= np.lo;
        case OURO_V32_NUM_GT: return v > np.lo;
        case OURO_V32_NUM_GE: return v >= np.lo;
        case OURO_V32_NUM_BETWEEN: return v >= np.lo && v <= np.hi;
        default: return false;
    }
}

inline void gb_insert_row(const V32GroupByPlan& plan, std::vector<V32GroupRow>& slots,
                          int32_t key, bool val_valid, int32_t val) {
    V32GroupRow* slot = nullptr;
    if (plan.gb_tier == OURO_V32_GB_TIER_DENSE) {
        const uint32_t idx = static_cast<uint32_t>(key) - static_cast<uint32_t>(plan.dense_base);
        slot = &slots[idx];
        if (!slot->occupied) { slot->key = key; slot->occupied = 1; }
    } else {
        const uint64_t mask = slots.size() - 1;
        uint64_t idx = (static_cast<uint32_t>(key) * 0x9E3779B1u) & mask;
        while (true) {
            if (!slots[idx].occupied) {
                slots[idx].key = key; slots[idx].occupied = 1;
                slot = &slots[idx];
                break;
            }
            if (slots[idx].key == key) { slot = &slots[idx]; break; }
            idx = (idx + 1) & mask;
        }
    }
    slot->count += 1;
    if (val_valid) {
        slot->sum_i64 += val;
        if (slot->occupied == 1) {
            slot->occupied = 2; slot->min_i32 = val; slot->max_i32 = val;
        } else {
            if (val < slot->min_i32) slot->min_i32 = val;
            if (val > slot->max_i32) slot->max_i32 = val;
        }
    }
}

inline void gb_merge_slot(const V32GroupByPlan& plan, std::vector<V32GroupRow>& dst_slots, const V32GroupRow& src) {
    if (!src.occupied) return;
    V32GroupRow* dst = nullptr;
    if (plan.gb_tier == OURO_V32_GB_TIER_DENSE) {
        const uint32_t idx = static_cast<uint32_t>(src.key) - static_cast<uint32_t>(plan.dense_base);
        dst = &dst_slots[idx];
        if (!dst->occupied) { *dst = src; return; }
    } else {
        const uint64_t mask = dst_slots.size() - 1;
        uint64_t idx = (static_cast<uint32_t>(src.key) * 0x9E3779B1u) & mask;
        while (true) {
            if (!dst_slots[idx].occupied) { dst_slots[idx] = src; return; }
            if (dst_slots[idx].key == src.key) { dst = &dst_slots[idx]; break; }
            idx = (idx + 1) & mask;
        }
    }
    dst->count += src.count;
    dst->sum_i64 += src.sum_i64;
    if (src.occupied == 2) {
        if (dst->occupied == 1) {
            dst->occupied = 2; dst->min_i32 = src.min_i32; dst->max_i32 = src.max_i32;
        } else {
            if (src.min_i32 < dst->min_i32) dst->min_i32 = src.min_i32;
            if (src.max_i32 > dst->max_i32) dst->max_i32 = src.max_i32;
        }
    }
}

/* Top-K min-heap comparator: worst element (smallest key, or largest row_id on tie) at top() */
struct TopKWorstFirst {
    bool operator()(const V32TopKItem& a, const V32TopKItem& b) const {
        if (a.key != b.key) return a.key > b.key;
        return a.row_id < b.row_id;
    }
};

inline bool topk_better(const V32TopKItem& cand, const V32TopKItem& cur) {
    if (cand.key != cur.key) return cand.key > cur.key;
    return cand.row_id < cur.row_id;
}

class V32Engine {
public:
    RuntimeCaps caps{};
    QsbrRing<V32GbKernelFn> gb_ring{};
    QsbrRing<V32TkKernelFn> tk_ring{};
    double last_compile_us = 0.0;

    int32_t init() {
        caps = detect_caps();
        if (!caps.usable_avx512()) return OURO_V32_OK;
        int32_t rc = gb_ring.init();
        if (rc != OURO_V32_OK) return rc;
        return tk_ring.init();
    }

    std::vector<uint8_t> code_scratch_{};

    int32_t compile_gb(const V32GroupByPlan& plan) {
        if (ouro_v32_verify_gb_plan(&plan) != OURO_V32_OK) return OURO_V32_ERR_BAD_PLAN_HASH;
        if (!caps.usable_avx512()) { last_compile_us = 0.0; return OURO_V32_OK; }
        auto t0 = std::chrono::steady_clock::now();
        for (int attempt = 0; attempt < 8; ++attempt) {
            int32_t rc = compile_str_filter_groupby_avx512(plan, code_scratch_);
            if (rc != OURO_V32_OK) return rc;
            rc = gb_ring.swap_in(code_scratch_.data(), code_scratch_.size());
            if (rc != OURO_V32_ERR_GADGET_DETECTED) {
                last_compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                return rc;
            }
        }
        return OURO_V32_ERR_GADGET_DETECTED;
    }

    int32_t compile_tk(const V32TopKPlan& plan) {
        if (ouro_v32_verify_topk_plan(&plan) != OURO_V32_OK) return OURO_V32_ERR_BAD_PLAN_HASH;
        if (!caps.usable_avx512()) { last_compile_us = 0.0; return OURO_V32_OK; }
        auto t0 = std::chrono::steady_clock::now();
        for (int attempt = 0; attempt < 8; ++attempt) {
            int32_t rc = compile_filtered_topk_avx512(plan, code_scratch_);
            if (rc != OURO_V32_OK) return rc;
            rc = tk_ring.swap_in(code_scratch_.data(), code_scratch_.size());
            if (rc != OURO_V32_ERR_GADGET_DETECTED) {
                last_compile_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                return rc;
            }
        }
        return OURO_V32_ERR_GADGET_DETECTED;
    }

    OURO_NO_SAN_FN static void call_gb(V32GbKernelFn fn, V32GbBlockCtx* ctx, size_t nblks) { fn(ctx, nblks); }
    OURO_NO_SAN_FN static void call_tk(V32TkKernelFn fn, V32TkBlockCtx* ctx, size_t nblks) { fn(ctx, nblks); }

    std::vector<V32GroupRow> execute_groupby(const V32GroupByPlan& plan,
                                             const V32StrCol* str0, const V32StrCol* str1,
                                             const V32ColI32* num_col,
                                             const V32ColI32* key_i32, const V32StrCol* key_str,
                                             const V32ColI32* val_col,
                                             size_t threads = 1, bool force_scalar = false,
                                             V32ExecStats* stats = nullptr) const {
        const size_t nrows = val_col ? val_col->num_rows : 0;
        if (nrows == 0) return {};
        const size_t nblks = (nrows + OURO_V32_BLOCK_ROWS - 1) / OURO_V32_BLOCK_ROWS;
        const size_t full_blks = nrows / OURO_V32_BLOCK_ROWS;
        const size_t slot_cap = (plan.gb_tier == OURO_V32_GB_TIER_DENSE) ? plan.dense_span : plan.oa_capacity;
        const size_t nt = std::max<size_t>(1, std::min(threads, nblks));
        const bool use_jit = caps.usable_avx512() && !force_scalar;

        std::vector<std::vector<V32GroupRow>> local_tables(nt);
        std::vector<uint64_t> lskip(nt, 0), lmatch(nt, 0);

        auto worker = [&](size_t tid, size_t b0, size_t b1) {
            auto& tbl = local_tables[tid];
            tbl.assign(slot_cap, V32GroupRow{});
            V32GbKernelFn fn = use_jit ? gb_ring.acquire(tid) : nullptr;
            V32GbBlockCtx ctx{};
            ctx.sp0_bm = plan.sp0.code_bitset;
            ctx.sp1_bm = plan.sp1.code_bitset;
            ctx.gb_slots = tbl.data();
            ctx.oa_mask = (plan.gb_tier == OURO_V32_GB_TIER_SPARSE_OA) ? (slot_cap - 1) : 0;

            size_t b = b0;
            while (b < b1) {
                const bool is_tail = (b >= full_blks);
                if (!use_jit || is_tail) {
                    const size_t rs = b * OURO_V32_BLOCK_ROWS;
                    const size_t re = std::min(nrows, rs + OURO_V32_BLOCK_ROWS);
                    for (size_t r = rs; r < re; ++r) {
                        if (plan.use_str0 && !eval_sp_cpp(plan.sp0, str0, r)) continue;
                        if (plan.use_str1 && !eval_sp_cpp(plan.sp1, str1, r)) continue;
                        if (plan.use_num && !eval_num_cpp(plan.num_pred, num_col, r)) continue;
                        int32_t k = 0;
                        if (plan.key_kind == OURO_V32_KEY_I32) {
                            if (!bm_valid_cpp(key_i32->null_bitmap, r)) continue;
                            k = static_cast<int32_t>(unpack_delta_cpp(key_i32->data, key_i32->bit_width, r) + static_cast<uint32_t>(key_i32->base_i32));
                        } else {
                            if (!bm_valid_cpp(key_str->null_bitmap, r)) continue;
                            k = static_cast<int32_t>(unpack_delta_cpp(key_str->codes, key_str->bit_width, r));
                        }
                        const bool vv = bm_valid_cpp(val_col->null_bitmap, r);
                        const int32_t v = vv ? static_cast<int32_t>(unpack_delta_cpp(val_col->data, val_col->bit_width, r) + static_cast<uint32_t>(val_col->base_i32)) : 0;
                        gb_insert_row(plan, tbl, k, vv, v);
                        lmatch[tid] += 1;
                    }
                    ++b;
                    continue;
                }
                const size_t run_end = std::min(b1, full_blks);
                if (plan.use_str0) {
                    ctx.str0_codes = str0->codes + b * str0->bit_width * OURO_V32_LANES;
                    ctx.str0_null  = str0->null_bitmap ? (str0->null_bitmap + b * 8) : nullptr;
                }
                if (plan.use_str1) {
                    ctx.str1_codes = str1->codes + b * str1->bit_width * OURO_V32_LANES;
                    ctx.str1_null  = str1->null_bitmap ? (str1->null_bitmap + b * 8) : nullptr;
                }
                if (plan.use_num) {
                    ctx.num_data = num_col->data + b * num_col->bit_width * OURO_V32_LANES;
                    ctx.num_null = num_col->null_bitmap ? (num_col->null_bitmap + b * 8) : nullptr;
                }
                if (plan.key_kind == OURO_V32_KEY_I32) {
                    ctx.key_data = key_i32->data + b * key_i32->bit_width * OURO_V32_LANES;
                    ctx.key_null = key_i32->null_bitmap ? (key_i32->null_bitmap + b * 8) : nullptr;
                } else {
                    ctx.key_data = key_str->codes + b * key_str->bit_width * OURO_V32_LANES;
                    ctx.key_null = key_str->null_bitmap ? (key_str->null_bitmap + b * 8) : nullptr;
                }
                ctx.val_data = val_col->data + b * val_col->bit_width * OURO_V32_LANES;
                ctx.val_null = val_col->null_bitmap ? (val_col->null_bitmap + b * 8) : nullptr;
                ctx.fast_skip_vecs = 0;
                ctx.matched_rows = 0;
                call_gb(fn, &ctx, run_end - b);
                lskip[tid] += ctx.fast_skip_vecs;
                lmatch[tid] += ctx.matched_rows;
                b = run_end;
            }
            if (fn) gb_ring.release(tid);
        };

        if (nt == 1) worker(0, 0, nblks);
        else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (size_t t = 0; t < nt; ++t) {
                pool.emplace_back([&, t]() { worker(t, (nblks * t) / nt, (nblks * (t + 1)) / nt); });
            }
            for (auto& th : pool) th.join();
        }

        auto& merged = local_tables[0];
        uint64_t ts = lskip[0], tm = lmatch[0];
        for (size_t t = 1; t < nt; ++t) {
            ts += lskip[t]; tm += lmatch[t];
            for (const auto& s : local_tables[t]) {
                if (s.occupied) gb_merge_slot(plan, merged, s);
            }
        }
        if (stats) { stats->fast_skip_vecs = ts; stats->matched_rows = tm; stats->compile_us = last_compile_us; }

        std::vector<V32GroupRow> out;
        out.reserve(slot_cap);
        for (const auto& s : merged) {
            if (s.occupied) out.push_back(s);
        }
        std::sort(out.begin(), out.end(), [](const V32GroupRow& a, const V32GroupRow& b) { return a.key < b.key; });
        return out;
    }

    std::vector<V32TopKItem> execute_topk(const V32TopKPlan& plan,
                                          const V32StrCol* str0, const V32StrCol* str1,
                                          const V32ColI32* num_col, const V32ColI32* score_col,
                                          size_t threads = 1, bool force_scalar = false,
                                          V32ExecStats* stats = nullptr) const {
        const size_t nrows = score_col ? score_col->num_rows : 0;
        const size_t K = plan.k;
        if (nrows == 0 || K == 0) return {};
        const size_t nblks = (nrows + OURO_V32_BLOCK_ROWS - 1) / OURO_V32_BLOCK_ROWS;
        const size_t full_blks = nrows / OURO_V32_BLOCK_ROWS;
        const size_t nt = std::max<size_t>(1, std::min(threads, nblks));
        const bool use_jit = caps.usable_avx512() && !force_scalar;
        constexpr size_t BATCH_BLKS = 64; // update K-th threshold every 32K rows!

        using Heap = std::priority_queue<V32TopKItem, std::vector<V32TopKItem>, TopKWorstFirst>;
        std::vector<Heap> heaps(nt);
        std::vector<uint64_t> lzm(nt, 0), lskip(nt, 0), lmatch(nt, 0);

        auto worker = [&](size_t tid, size_t b0, size_t b1) {
            Heap& hp = heaps[tid];
            std::vector<V32TopKItem> cands(BATCH_BLKS * OURO_V32_BLOCK_ROWS);
            V32TkKernelFn fn = use_jit ? tk_ring.acquire(tid) : nullptr;
            V32TkBlockCtx ctx{};
            ctx.sp0_bm = plan.sp0.code_bitset;
            ctx.sp1_bm = plan.sp1.code_bitset;
            ctx.cand_buf = cands.data();
            ctx.cand_cap = static_cast<uint32_t>(cands.size());

            auto push_item = [&](const V32TopKItem& it) {
                if (hp.size() < K) hp.push(it);
                else if (topk_better(it, hp.top())) { hp.pop(); hp.push(it); }
            };

            size_t b = b0;
            while (b < b1) {
                if (plan.enable_zm) {
                    const auto& zm = score_col->zone_maps[b];
                    if (zm.all_null || (hp.size() == K && zm.max_i32 < hp.top().key)) {
                        lzm[tid] += 1;
                        ++b;
                        continue;
                    }
                }
                const bool is_tail = (b >= full_blks);
                if (!use_jit || is_tail) {
                    const size_t rs = b * OURO_V32_BLOCK_ROWS;
                    const size_t re = std::min(nrows, rs + OURO_V32_BLOCK_ROWS);
                    for (size_t r = rs; r < re; ++r) {
                        if (plan.use_str0 && !eval_sp_cpp(plan.sp0, str0, r)) continue;
                        if (plan.use_str1 && !eval_sp_cpp(plan.sp1, str1, r)) continue;
                        if (plan.use_num && !eval_num_cpp(plan.num_pred, num_col, r)) continue;
                        if (!bm_valid_cpp(score_col->null_bitmap, r)) continue;
                        const int32_t v = static_cast<int32_t>(unpack_delta_cpp(score_col->data, score_col->bit_width, r) + static_cast<uint32_t>(score_col->base_i32));
                        push_item(V32TopKItem{v, 0, static_cast<uint64_t>(r)});
                        lmatch[tid] += 1;
                    }
                    ++b;
                    continue;
                }
                size_t run_end = b + 1;
                const size_t max_end = std::min(b1, std::min(full_blks, b + BATCH_BLKS));
                while (run_end < max_end) {
                    if (plan.enable_zm) {
                        const auto& zm = score_col->zone_maps[run_end];
                        if (zm.all_null || (hp.size() == K && zm.max_i32 < hp.top().key)) break;
                    }
                    ++run_end;
                }
                if (plan.use_str0) {
                    ctx.str0_codes = str0->codes + b * str0->bit_width * OURO_V32_LANES;
                    ctx.str0_null  = str0->null_bitmap ? (str0->null_bitmap + b * 8) : nullptr;
                }
                if (plan.use_str1) {
                    ctx.str1_codes = str1->codes + b * str1->bit_width * OURO_V32_LANES;
                    ctx.str1_null  = str1->null_bitmap ? (str1->null_bitmap + b * 8) : nullptr;
                }
                if (plan.use_num) {
                    ctx.num_data = num_col->data + b * num_col->bit_width * OURO_V32_LANES;
                    ctx.num_null = num_col->null_bitmap ? (num_col->null_bitmap + b * 8) : nullptr;
                }
                ctx.score_data = score_col->data + b * score_col->bit_width * OURO_V32_LANES;
                ctx.score_null = score_col->null_bitmap ? (score_col->null_bitmap + b * 8) : nullptr;
                ctx.row_base = static_cast<uint64_t>(b * OURO_V32_BLOCK_ROWS);
                if (hp.size() == K) {
                    ctx.has_threshold = 1;
                    ctx.threshold_u32 = static_cast<uint32_t>(hp.top().key) - static_cast<uint32_t>(score_col->base_i32);
                } else {
                    ctx.has_threshold = 0;
                    ctx.threshold_u32 = 0;
                }
                ctx.cand_count = 0;
                ctx.fast_skip_vecs = 0;
                ctx.matched_rows = 0;
                call_tk(fn, &ctx, run_end - b);
                for (uint32_t i = 0; i < ctx.cand_count; ++i) push_item(cands[i]);
                lskip[tid] += ctx.fast_skip_vecs;
                lmatch[tid] += ctx.matched_rows;
                b = run_end;
            }
            if (fn) tk_ring.release(tid);
        };

        if (nt == 1) worker(0, 0, nblks);
        else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (size_t t = 0; t < nt; ++t) {
                pool.emplace_back([&, t]() { worker(t, (nblks * t) / nt, (nblks * (t + 1)) / nt); });
            }
            for (auto& th : pool) th.join();
        }

        Heap final_hp;
        uint64_t tz = 0, ts = 0, tm = 0;
        for (size_t t = 0; t < nt; ++t) {
            tz += lzm[t]; ts += lskip[t]; tm += lmatch[t];
            while (!heaps[t].empty()) {
                const auto it = heaps[t].top(); heaps[t].pop();
                if (final_hp.size() < K) final_hp.push(it);
                else if (topk_better(it, final_hp.top())) { final_hp.pop(); final_hp.push(it); }
            }
        }
        if (stats) { stats->zm_skipped_blocks = tz; stats->fast_skip_vecs = ts; stats->matched_rows = tm; stats->compile_us = last_compile_us; }

        std::vector<V32TopKItem> out;
        out.reserve(final_hp.size());
        while (!final_hp.empty()) { out.push_back(final_hp.top()); final_hp.pop(); }
        std::sort(out.begin(), out.end(), [](const V32TopKItem& a, const V32TopKItem& b) {
            if (a.key != b.key) return a.key > b.key;
            return a.row_id < b.row_id;
        });
        return out;
    }

    bool dump_gb_bin(const std::string& path) const {
        if (!caps.usable_avx512()) return false;
        std::ofstream f(path, std::ios::binary);
        const auto& s = gb_ring.active_slot();
        f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
        return f.good();
    }
    bool dump_tk_bin(const std::string& path) const {
        if (!caps.usable_avx512()) return false;
        std::ofstream f(path, std::ios::binary);
        const auto& s = tk_ring.active_slot();
        f.write(reinterpret_cast<const char*>(s.rw()), static_cast<std::streamsize>(s.code_len()));
        return f.good();
    }
};

} // namespace ouro::v32

#endif /* OUROBOROS_EVO_V3_2_JIT_HPP */
