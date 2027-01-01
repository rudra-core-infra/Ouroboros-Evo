#ifndef OUROBOROS_EVO_V3_3_JIT_HPP
#define OUROBOROS_EVO_V3_3_JIT_HPP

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
#include <mutex>
#include <queue>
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

namespace ouro::v3 {

static constexpr double kPow10[19] = {
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18,
};

inline uint32_t bp_mask(uint8_t w) {
    return (w >= 32) ? 0xFFFF'FFFFu : ((1u << w) - 1u);
}

inline bool bm_is_valid(const uint64_t* bm, size_t row) {
    return !bm || (((bm[row >> 6] >> (row & 63)) & 1ull) != 0);
}

inline uint32_t unpack_scalar_delta(const uint32_t* data, uint8_t bw, size_t row) {
    const size_t w = bw;
    const size_t b = row / OURO_V3_BLOCK_ROWS;
    const size_t rem = row - b * OURO_V3_BLOCK_ROWS;
    const size_t v = rem / OURO_V3_LANES;
    const size_t lane = rem - v * OURO_V3_LANES;
    const size_t bo = v * w;
    const size_t wi = bo >> 5;
    const uint32_t bp = static_cast<uint32_t>(bo & 31);
    const uint32_t* blk = data + b * w * OURO_V3_LANES;
    uint32_t d = blk[wi * OURO_V3_LANES + lane] >> bp;
    if (bp != 0 && static_cast<size_t>(bp) + w > 32) {
        d |= blk[(wi + 1) * OURO_V3_LANES + lane] << (32 - bp);
    }
    return d & bp_mask(bw);
}

inline int32_t read_scalar_i32(const V3Column& col, size_t row) {
    const uint32_t d = unpack_scalar_delta(col.data, col.bit_width, row);
    return static_cast<int32_t>(d + static_cast<uint32_t>(static_cast<int32_t>(col.base_i64)));
}

inline double read_scalar_f64(const V3Column& col, size_t row) {
    const size_t blk = row / OURO_V3_BLOCK_ROWS;
    const uint16_t lr = static_cast<uint16_t>(row - blk * OURO_V3_BLOCK_ROWS);
    const V3ZoneMap& zm = col.zone_maps[blk];
    if (zm.has_exceptions && col.exc_entries) {
        for (uint32_t ei = 0; ei < zm.exc_count; ++ei) {
            const V3AlpExc& ex = col.exc_entries[zm.exc_offset + ei];
            if (ex.local_row == lr) {
                double val = 0.0;
                std::memcpy(&val, &ex.raw_bits, sizeof(double));
                return val;
            }
        }
    }
    const int64_t enc = col.base_i64 + static_cast<int64_t>(unpack_scalar_delta(col.data, col.bit_width, row));
    return (static_cast<double>(enc) * kPow10[col.alp_f]) / kPow10[col.alp_e];
}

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
        if (n <= 0) return OURO_V3_ERR_RNG_FAIL;
        got += static_cast<size_t>(n);
    }
    return OURO_V3_OK;
}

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

    int32_t init(size_t size_bytes = OURO_V3_SLOT_SIZE) {
        release();
        size_ = size_bytes;
        fd_ = memfd_create("ouro_v3_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd_ < 0) return OURO_V3_ERR_MMAP_FAIL;
        if (ftruncate(fd_, static_cast<off_t>(size_)) != 0) { release(); return OURO_V3_ERR_MMAP_FAIL; }
        if (fcntl(fd_, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0) {
            release(); return OURO_V3_ERR_SEAL_FAIL;
        }
        rw_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0));
        if (rw_ == MAP_FAILED) { rw_ = nullptr; release(); return OURO_V3_ERR_MMAP_FAIL; }
        rx_ = static_cast<uint8_t*>(mmap(nullptr, size_, PROT_READ | PROT_EXEC, MAP_SHARED, fd_, 0));
        if (rx_ == MAP_FAILED) { rx_ = nullptr; release(); return OURO_V3_ERR_MMAP_FAIL; }
        std::memset(rw_, 0xCC, size_); // pre-fault with INT3 once at startup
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

/* Direct-to-EVEX x86-64 Assembler (pointer cursor into reusable backing buffer) */
class AsmBuf {
public:
    std::vector<uint8_t>& backing;
    uint8_t* base = nullptr;
    size_t   len  = 0;
    size_t   cap  = 0;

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
    void u8(uint8_t v) { if (len + 16 > cap) ensure(64); base[len++] = v; }
    void u32(uint32_t v) { if (len + 16 > cap) ensure(64); std::memcpy(base + len, &v, 4); len += 4; }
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
    void imul_rr64(int d, int s) { rex(true, d, 0, s); u8(0x0F); u8(0xAF); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void test_rr64(int a, int b) { rex(true, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void test_rr32(int a, int b) { rex(false, b, 0, a); u8(0x85); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_rr32(int a, int b)  { rex(false, b, 0, a); u8(0x39); u8(static_cast<uint8_t>(0xC0 | ((b & 7) << 3) | (a & 7))); }
    void cmp_m32_i(int b, int32_t disp, int32_t imm) {
        rex(false, 0, 0, b);
        if (imm >= -128 && imm <= 127) { u8(0x83); modrm_disp(7, b, disp); u8(static_cast<uint8_t>(imm)); }
        else { u8(0x81); modrm_disp(7, b, disp); u32(static_cast<uint32_t>(imm)); }
    }
    void cmp_m32_r(int b, int32_t disp, int s) { rex(false, s, 0, b); u8(0x39); modrm_disp(s, b, disp); }
    void cmp_m64_r(int b, int32_t disp, int s) { rex(true, s, 0, b); u8(0x39); modrm_disp(s, b, disp); }
    void popcnt_rr32(int d, int s) { u8(0xF3); rex(false, d, 0, s); u8(0x0F); u8(0xB8); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void bsf_rr32(int d, int s) { rex(false, d, 0, s); u8(0x0F); u8(0xBC); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s & 7))); }
    void bt_m64_r(int b, int idx, int scale, int bit_r) {
        const uint8_t sc = (scale == 8) ? 3 : (scale == 4) ? 2 : 0;
        const bool need_disp0 = ((b & 7) == 5); // SIB mod=00 + r13/rbp encodes [disp32]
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
    void store_m16(int b, int32_t disp, int s) { u8(0x66); rex(false, s, 0, b); u8(0x89); modrm_disp(s, b, disp); }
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

    // VEX k-mask ops (3-byte VEX required when gpr >= 8 to encode VEX.B / VEX.R)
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
    void kxorw(int d, int a, int b)  { u8(0xC5); u8(static_cast<uint8_t>(0x80 | ((~a & 0xF) << 3) | 4)); u8(0x47); u8(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (b & 7))); }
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
        a.mov_ri32(scratch_gpr, bp_mask(w));
        a.vpbroadcastd_zr(z_tmp, scratch_gpr);
        a.vpandd_z(z_dst, z_dst, z_tmp);
    }
}

struct StrBitsetShape {
    bool     is_small_set = false;
    uint32_t set_count    = 0;
    uint32_t set_codes[4] = {};
    bool     is_range     = false;
    uint32_t range_lo     = 0;
    uint32_t range_hi     = 0;
};

inline StrBitsetShape classify_bitset(const V3PredLeaf& sp) {
    StrBitsetShape sh{};
    const size_t nw = std::min<size_t>(sp.str_bm_words, OURO_V3_DICT_BM_WORDS);
    uint32_t total = 0, mn = 0xFFFF'FFFFu, mx = 0;
    for (size_t w = 0; w < nw; ++w) {
        uint64_t x = sp.str_code_bitset[w];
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

/* L1D code-bitset filter over active lanes in k_io using zmm0 (unpacked codes).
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
    a.mov_rr32(14, 2);
    a.shr_ri32(14, 6);                   // r14 = word_idx
    a.and_ri32(2, 63);                   // edx = bit (0..63)
    a.bt_m64_r(13, 14, 8, 2);
    const size_t jnc_skip = a.jcc_rel32(3);
    a.bts_rr32(8, 1);
    a.patch_rel32(jnc_skip, a.pos());
    a.mov_rr32(2, 0);
    a.sub_ri32(2, 1);
    a.and_rr32(0, 2);
    const size_t jnz_lp = a.jcc_rel32(5);
    a.patch_rel32(jnz_lp, lbl_lp);
    a.patch_rel32(jz_done, a.pos());
    a.kmovw_kr(k_io, 8);
}

/* Single-block runtime context passed to compiled filter/agg/bitset JIT kernel */
struct alignas(64) V3BlockCtx {
    const uint32_t* col_data[OURO_V3_MAX_COLS];
    const uint64_t* col_null[OURO_V3_MAX_COLS];
    const uint64_t* pred_bm[OURO_V3_MAX_PREDS];
    uint64_t*       out_bitset;
    uint64_t        count;
    int64_t         sum_i64;
    int64_t         min_i64;
    int64_t         max_i64;
    int64_t         sum_prod_i64;
    uint64_t        has_minmax;
    uint64_t        fast_skip_vecs;
};

using V3BlockKernelFn = void (*)(V3BlockCtx* ctx);

/* Direct-to-EVEX JIT Compiler for ONE 512-row mini-block (masks partial block tail accurately via valid_mask!) */
inline int32_t compile_expr_block_avx512(const V3ExprPlan& plan, std::vector<uint8_t>& out_code) {
    if (ouro_v3_verify_plan(&plan) != OURO_V3_OK) return OURO_V3_ERR_BAD_PLAN_HASH;

    uint32_t bkeys[OURO_V3_MAX_PREDS * 2] = {};
    if (csprng_bytes(bkeys, sizeof(bkeys)) != OURO_V3_OK) return OURO_V3_ERR_RNG_FAIL;

    // Frame layout (64B aligned)
    enum : int32_t {
        OFF_SCRATCH   = 0,    // 64B
        OFF_VEC_A     = 64,   // 64B (sum / minmax / prod_a)
        OFF_VEC_B     = 128,  // 64B (prod_b)
        OFF_COL_DATA  = 192,  // 16 * 8 = 128B
        OFF_COL_NULL  = 320,  // 16 * 8 = 128B
        OFF_PRED_BM   = 448,  // 16 * 8 = 128B
        OFF_OUT_BM    = 576,
        OFF_COUNT     = 584,
        OFF_SUM       = 592,
        OFF_MIN       = 600,
        OFF_MAX       = 608,
        OFF_SUM_PROD  = 616,
        OFF_HAS_MM    = 624,
        OFF_SKIP      = 632,
        OFF_CTX_SAV   = 640,
        OFF_CUR_MASK  = 648,
        OFF_NODE_MASKS = 656, // 32 * 4 = 128B
        FRAME_SZ      = 832
    };

    AsmBuf a(out_code);
    a.push_r(5); a.mov_rr64(5, 4);
    a.push_r(3); a.push_r(12); a.push_r(13); a.push_r(14); a.push_r(15);
    a.and_ri64(4, -64);
    a.sub_ri64(4, FRAME_SZ);

    // Prologue-only load from rdi (zero inner-loop rdi reloads!)
    a.store_m64(4, OFF_CTX_SAV, 7);
    a.xor_rr32(0, 0);
    a.store_m64(4, OFF_COUNT, 0);
    a.store_m64(4, OFF_SUM, 0);
    a.store_m64(4, OFF_MIN, 0);
    a.store_m64(4, OFF_MAX, 0);
    a.store_m64(4, OFF_SUM_PROD, 0);
    a.store_m64(4, OFF_HAS_MM, 0);
    a.store_m64(4, OFF_SKIP, 0);

    for (uint8_t c = 0; c < plan.num_cols; ++c) {
        a.load_m64(0, 7, static_cast<int32_t>(offsetof(V3BlockCtx, col_data) + c * 8));
        a.store_m64(4, OFF_COL_DATA + c * 8, 0);
        a.load_m64(0, 7, static_cast<int32_t>(offsetof(V3BlockCtx, col_null) + c * 8));
        a.store_m64(4, OFF_COL_NULL + c * 8, 0);
    }
    for (uint8_t p = 0; p < plan.num_preds; ++p) {
        a.load_m64(0, 7, static_cast<int32_t>(offsetof(V3BlockCtx, pred_bm) + p * 8));
        a.store_m64(4, OFF_PRED_BM + p * 8, 0);
    }
    a.load_m64(0, 7, static_cast<int32_t>(offsetof(V3BlockCtx, out_bitset)));
    a.store_m64(4, OFF_OUT_BM, 0);

    const bool do_bitset = (plan.mode_flags & OURO_V3_MODE_EMIT_BITSET) != 0;
    const bool do_sum    = (plan.agg_flags & OURO_V3_AGG_SUM) != 0;
    const bool do_mm     = (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) != 0;
    const bool do_sp     = (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0;

    auto emit_leaf_into_k = [&](uint8_t pi, int v, int k_dst) {
        const V3PredLeaf& leaf = plan.preds[pi];
        const V3ColDesc& col = plan.cols[leaf.col_idx];
        const int32_t d_off = OFF_COL_DATA + leaf.col_idx * 8;
        const int32_t n_off = OFF_COL_NULL + leaf.col_idx * 8;
        const uint32_t bk_lo = bkeys[pi * 2];
        const uint32_t bk_hi = bkeys[pi * 2 + 1];

        if (leaf.op == OURO_V3_OP_IS_NULL) {
            if (!col.has_null) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); }
            else {
                a.load_m64(1, 4, n_off);
                a.load_zx_m16(0, 1, v * 2);
                a.kmovw_kr(k_dst, 0);
                a.knotw(k_dst, k_dst);
            }
            return;
        }
        if (leaf.op == OURO_V3_OP_IS_NOT_NULL) {
            if (!col.has_null) { a.mov_ri32(0, 0xFFFFu); a.kmovw_kr(k_dst, 0); }
            else {
                a.load_m64(1, 4, n_off);
                a.load_zx_m16(0, 1, v * 2);
                a.kmovw_kr(k_dst, 0);
            }
            return;
        }

        if (leaf.always_false) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return; }
        if (col.has_null) {
            a.load_m64(1, 4, n_off);
            a.load_zx_m16(0, 1, v * 2);
            a.kmovw_kr(k_dst, 0);
        } else {
            a.mov_ri32(0, 0xFFFFu);
            a.kmovw_kr(k_dst, 0);
        }
        if (leaf.always_true) return;

        a.load_m64(12, 4, d_off);
        emit_unpack_vec(a, 0, 6, 12, col.bit_width, v, 0);

        if (leaf.is_str) {
            if (leaf.str_match_mode == OURO_V3_SM_ALWAYS_FALSE) { a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return; }
            if (leaf.str_match_mode == OURO_V3_SM_ALWAYS_TRUE) return;
            if (leaf.str_match_mode == OURO_V3_SM_EQ_CODE || leaf.str_match_mode == OURO_V3_SM_NE_CODE) {
                a.mov_ri32(0, leaf.str_target_code ^ bk_lo);
                a.xor_ri32(0, bk_lo);
                a.vpbroadcastd_zr(1, 0);
                const uint8_t cc = (leaf.str_match_mode == OURO_V3_SM_EQ_CODE) ? 0 : 4;
                a.vpcmpud_k(k_dst, 0, 1, cc, static_cast<uint8_t>(k_dst));
            } else {
                const StrBitsetShape sh = classify_bitset(leaf);
                if (sh.is_small_set) {
                    for (uint32_t i = 0; i < sh.set_count; ++i) {
                        const uint32_t bk = bk_lo ^ (i * 0x9E3779B1u);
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
                    a.mov_ri32(0, sh.range_lo ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
                    a.vpcmpud_k(k_dst, 0, 1, 5, static_cast<uint8_t>(k_dst));
                    a.mov_ri32(0, sh.range_hi ^ bk_hi); a.xor_ri32(0, bk_hi); a.vpbroadcastd_zr(1, 0);
                    a.vpcmpud_k(k_dst, 0, 1, 2, static_cast<uint8_t>(k_dst));
                } else {
                    emit_bitset_filter_safe(a, OFF_SCRATCH, OFF_PRED_BM + pi * 8, k_dst);
                }
            }
            return;
        }

        // Integer or non-exception ALP f64 lowered delta range
        if (leaf.is_ne) {
            if (!leaf.check_lo && !leaf.check_hi) return;
            a.mov_ri32(0, leaf.lo_u32 ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
            if (leaf.lo_u32 == leaf.hi_u32) {
                a.vpcmpud_k(k_dst, 0, 1, 4, static_cast<uint8_t>(k_dst));
            } else {
                a.vpcmpud_k(5, 0, 1, 5, 0);
                a.mov_ri32(0, leaf.hi_u32 ^ bk_hi); a.xor_ri32(0, bk_hi); a.vpbroadcastd_zr(1, 0);
                a.vpcmpud_k(5, 0, 1, 2, 5);
                a.kandnw(k_dst, 5, k_dst);
            }
        } else {
            if (leaf.check_lo && leaf.check_hi && leaf.lo_u32 > leaf.hi_u32) {
                a.xor_rr32(0, 0); a.kmovw_kr(k_dst, 0); return;
            }
            if (leaf.check_lo && leaf.check_hi && leaf.lo_u32 == leaf.hi_u32) {
                a.mov_ri32(0, leaf.lo_u32 ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
                a.vpcmpud_k(k_dst, 0, 1, 0, static_cast<uint8_t>(k_dst));
            } else {
                if (leaf.check_lo) {
                    a.mov_ri32(0, leaf.lo_u32 ^ bk_lo); a.xor_ri32(0, bk_lo); a.vpbroadcastd_zr(1, 0);
                    a.vpcmpud_k(k_dst, 0, 1, 5, static_cast<uint8_t>(k_dst));
                }
                if (leaf.check_hi) {
                    a.mov_ri32(0, leaf.hi_u32 ^ bk_hi); a.xor_ri32(0, bk_hi); a.vpbroadcastd_zr(1, 0);
                    a.vpcmpud_k(k_dst, 0, 1, 2, static_cast<uint8_t>(k_dst));
                }
            }
        }
    };

    if (plan.root_const != 1) {
        for (int v = 0; v < OURO_V3_VECS_PER_BLOCK; ++v) {
            if (plan.root_const == 2) {
                a.mov_ri32(0, 0xFFFFu);
                a.kmovw_kr(1, 0);
            } else {
                for (uint8_t ni = 0; ni < plan.num_nodes; ++ni) {
                    const V3DagNode& n = plan.nodes[ni];
                    switch (n.op) {
                        case OURO_V3_NODE_FALSE:
                            a.xor_rr32(0, 0);
                            break;
                        case OURO_V3_NODE_TRUE:
                            a.mov_ri32(0, 0xFFFFu);
                            break;
                        case OURO_V3_NODE_LEAF:
                            emit_leaf_into_k(n.lhs, v, 2);
                            a.kmovw_rk(0, 2);
                            break;
                        case OURO_V3_NODE_NOT:
                            a.load_m32(0, 4, OFF_NODE_MASKS + n.lhs * 4);
                            a.kmovw_kr(2, 0);
                            a.knotw(2, 2);
                            a.kmovw_rk(0, 2);
                            break;
                        case OURO_V3_NODE_AND:
                        case OURO_V3_NODE_OR:
                        case OURO_V3_NODE_XOR:
                            a.load_m32(0, 4, OFF_NODE_MASKS + n.lhs * 4);
                            a.kmovw_kr(2, 0);
                            a.load_m32(0, 4, OFF_NODE_MASKS + n.rhs * 4);
                            a.kmovw_kr(3, 0);
                            if (n.op == OURO_V3_NODE_AND) a.kandw(2, 2, 3);
                            else if (n.op == OURO_V3_NODE_OR) a.korw(2, 2, 3);
                            else a.kxorw(2, 2, 3);
                            a.kmovw_rk(0, 2);
                            break;
                        default:
                            a.xor_rr32(0, 0);
                            break;
                    }
                    a.store_m32(4, OFF_NODE_MASKS + ni * 4, 0);
                }
                a.load_m32(0, 4, OFF_NODE_MASKS + plan.root_node * 4);
                a.and_ri32(0, 0xFFFFu);
                a.kmovw_kr(1, 0);
            }

            if (do_bitset) {
                a.load_m64(12, 4, OFF_OUT_BM);
                a.kmovw_rk(0, 1);
                a.store_m16(12, v * 2, 0);
            }

            a.kortestw(1, 1);
            const size_t jz_skip = a.jcc_rel32(4);

            // Count surviving rows in eax
            a.kmovw_rk(0, 1);
            a.popcnt_rr32(2, 0);
            a.add_m64_r(4, OFF_COUNT, 2);

            if (do_sum || do_mm || do_sp) {
                a.store_m32(4, OFF_CUR_MASK, 0);

                if (do_sum) {
                    const V3ColDesc& sc = plan.cols[plan.sum_col];
                    a.load_m64(12, 4, OFF_COL_DATA + plan.sum_col * 8);
                    emit_unpack_vec(a, 0, 6, 12, sc.bit_width, v, 0);
                    a.vmovdqa32_store_rsp(OFF_VEC_A, 0);
                    a.load_m32(3, 4, OFF_CUR_MASK);
                    if (sc.has_null) {
                        a.load_m64(1, 4, OFF_COL_NULL + plan.sum_col * 8);
                        a.load_zx_m16(0, 1, v * 2);
                        a.and_rr32(3, 0);
                    }
                    a.test_rr32(3, 3);
                    const size_t jz_s = a.jcc_rel32(4);
                    a.lea_disp64(12, 4, OFF_VEC_A);
                    const size_t lp_s = a.pos();
                    a.bsf_rr32(1, 3);
                    a.load_m32_idx(8, 12, 1, 4);
                    if (sc.base_i64 != 0) a.add_ri32(8, static_cast<int32_t>(sc.base_i64));
                    a.movsxd_rr(0, 8);
                    a.add_m64_r(4, OFF_SUM, 0);
                    a.mov_rr32(2, 3); a.sub_ri32(2, 1); a.and_rr32(3, 2);
                    const size_t jnz_s = a.jcc_rel32(5);
                    a.patch_rel32(jnz_s, lp_s);
                    a.patch_rel32(jz_s, a.pos());
                }

                if (do_mm) {
                    const V3ColDesc& mc = plan.cols[plan.minmax_col];
                    a.load_m64(12, 4, OFF_COL_DATA + plan.minmax_col * 8);
                    emit_unpack_vec(a, 0, 6, 12, mc.bit_width, v, 0);
                    a.vmovdqa32_store_rsp(OFF_VEC_A, 0);
                    a.load_m32(3, 4, OFF_CUR_MASK);
                    if (mc.has_null) {
                        a.load_m64(1, 4, OFF_COL_NULL + plan.minmax_col * 8);
                        a.load_zx_m16(0, 1, v * 2);
                        a.and_rr32(3, 0);
                    }
                    a.test_rr32(3, 3);
                    const size_t jz_m = a.jcc_rel32(4);
                    a.lea_disp64(12, 4, OFF_VEC_A);
                    const size_t lp_m = a.pos();
                    a.bsf_rr32(1, 3);
                    a.load_m32_idx(8, 12, 1, 4);
                    if (mc.base_i64 != 0) a.add_ri32(8, static_cast<int32_t>(mc.base_i64));
                    a.movsxd_rr(0, 8);
                    a.cmp_m32_i(4, OFF_HAS_MM, 0);
                    const size_t jne_hm = a.jcc_rel32(5);
                    a.store_m64(4, OFF_MIN, 0);
                    a.store_m64(4, OFF_MAX, 0);
                    a.store_m32_i(4, OFF_HAS_MM, 1);
                    const size_t jmp_md = a.jmp_rel32();
                    a.patch_rel32(jne_hm, a.pos());
                    a.cmp_m64_r(4, OFF_MIN, 0);
                    const size_t jle_mn = a.jcc_rel32(14);
                    a.store_m64(4, OFF_MIN, 0);
                    a.patch_rel32(jle_mn, a.pos());
                    a.cmp_m64_r(4, OFF_MAX, 0);
                    const size_t jge_mx = a.jcc_rel32(13);
                    a.store_m64(4, OFF_MAX, 0);
                    a.patch_rel32(jge_mx, a.pos());
                    a.patch_rel32(jmp_md, a.pos());
                    a.mov_rr32(2, 3); a.sub_ri32(2, 1); a.and_rr32(3, 2);
                    const size_t jnz_m = a.jcc_rel32(5);
                    a.patch_rel32(jnz_m, lp_m);
                    a.patch_rel32(jz_m, a.pos());
                }

                if (do_sp) {
                    const V3ColDesc& pa = plan.cols[plan.prod_col_a];
                    const V3ColDesc& pb = plan.cols[plan.prod_col_b];
                    a.load_m64(12, 4, OFF_COL_DATA + plan.prod_col_a * 8);
                    emit_unpack_vec(a, 0, 6, 12, pa.bit_width, v, 0);
                    a.vmovdqa32_store_rsp(OFF_VEC_A, 0);
                    a.load_m64(12, 4, OFF_COL_DATA + plan.prod_col_b * 8);
                    emit_unpack_vec(a, 0, 6, 12, pb.bit_width, v, 0);
                    a.vmovdqa32_store_rsp(OFF_VEC_B, 0);
                    a.load_m32(3, 4, OFF_CUR_MASK);
                    if (pa.has_null) {
                        a.load_m64(1, 4, OFF_COL_NULL + plan.prod_col_a * 8);
                        a.load_zx_m16(0, 1, v * 2);
                        a.and_rr32(3, 0);
                    }
                    if (pb.has_null) {
                        a.load_m64(1, 4, OFF_COL_NULL + plan.prod_col_b * 8);
                        a.load_zx_m16(0, 1, v * 2);
                        a.and_rr32(3, 0);
                    }
                    a.test_rr32(3, 3);
                    const size_t jz_p = a.jcc_rel32(4);
                    a.lea_disp64(12, 4, OFF_VEC_A);
                    a.lea_disp64(13, 4, OFF_VEC_B);
                    const size_t lp_p = a.pos();
                    a.bsf_rr32(1, 3);
                    a.load_m32_idx(8, 12, 1, 4);
                    if (pa.base_i64 != 0) a.add_ri32(8, static_cast<int32_t>(pa.base_i64));
                    a.movsxd_rr(0, 8);
                    a.load_m32_idx(9, 13, 1, 4);
                    if (pb.base_i64 != 0) a.add_ri32(9, static_cast<int32_t>(pb.base_i64));
                    a.movsxd_rr(9, 9);
                    a.imul_rr64(0, 9);
                    a.add_m64_r(4, OFF_SUM_PROD, 0);
                    a.mov_rr32(2, 3); a.sub_ri32(2, 1); a.and_rr32(3, 2);
                    const size_t jnz_p = a.jcc_rel32(5);
                    a.patch_rel32(jnz_p, lp_p);
                    a.patch_rel32(jz_p, a.pos());
                }
            }

            const size_t jmp_nxt = a.jmp_rel32();
            a.patch_rel32(jz_skip, a.pos());
            a.add_m64_i(4, OFF_SKIP, 1);
            a.patch_rel32(jmp_nxt, a.pos());
        }
    }

    a.vzeroupper();
    a.load_m64(7, 4, OFF_CTX_SAV);
    a.load_m64(0, 4, OFF_COUNT);    a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, count)), 0);
    a.load_m64(0, 4, OFF_SUM);      a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, sum_i64)), 0);
    a.load_m64(0, 4, OFF_MIN);      a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, min_i64)), 0);
    a.load_m64(0, 4, OFF_MAX);      a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, max_i64)), 0);
    a.load_m64(0, 4, OFF_SUM_PROD); a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, sum_prod_i64)), 0);
    a.load_m64(0, 4, OFF_HAS_MM);   a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, has_minmax)), 0);
    a.load_m64(0, 4, OFF_SKIP);     a.store_m64(7, static_cast<int32_t>(offsetof(V3BlockCtx, fast_skip_vecs)), 0);

    a.lea_disp64(4, 5, -40);
    a.pop_r(15); a.pop_r(14); a.pop_r(13); a.pop_r(12); a.pop_r(3); a.pop_r(5);
    a.u8(0xC3);

    a.finalize();
    return OURO_V3_OK;
}

/* Check whether a block contains any ALP exception in referenced columns */
inline bool block_has_alp_exc(const V3Column* cols, const V3ExprPlan& plan, size_t b) {
    for (uint8_t p = 0; p < plan.num_preds; ++p) {
        const uint8_t ci = plan.preds[p].col_idx;
        if (cols[ci].col_type == OURO_V3_COL_F64_ALP && cols[ci].zone_maps[b].has_exceptions) return true;
    }
    if ((plan.agg_flags & OURO_V3_AGG_SUM) && cols[plan.sum_col].col_type == OURO_V3_COL_F64_ALP &&
        cols[plan.sum_col].zone_maps[b].has_exceptions) return true;
    if ((plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) &&
        cols[plan.minmax_col].col_type == OURO_V3_COL_F64_ALP &&
        cols[plan.minmax_col].zone_maps[b].has_exceptions) return true;
    if ((plan.agg_flags & OURO_V3_AGG_SUM_PROD) &&
        ((cols[plan.prod_col_a].col_type == OURO_V3_COL_F64_ALP && cols[plan.prod_col_a].zone_maps[b].has_exceptions) ||
         (cols[plan.prod_col_b].col_type == OURO_V3_COL_F64_ALP && cols[plan.prod_col_b].zone_maps[b].has_exceptions)))
        return true;
    return false;
}

inline bool can_use_jit_for_plan(const V3Column* cols, const V3ExprPlan& plan) {
    if (plan.num_cols > OURO_V3_MAX_COLS || plan.num_preds > OURO_V3_MAX_PREDS) return false;
    for (uint8_t c = 0; c < plan.num_cols; ++c) {
        if (cols[c].col_type == OURO_V3_COL_F64_ALP) {
            if (cols[c].base_i64 < std::numeric_limits<int32_t>::min() ||
                cols[c].base_i64 > std::numeric_limits<int32_t>::max()) {
                return false;
            }
        }
    }
    return true;
}

/* Exact scalar evaluator for a row range [rstart, rend) (used for partial tail block, exception blocks, or non-AVX512 CPUs) */
inline bool eval_leaf_scalar(const V3Column& col, const V3PredLeaf& leaf, size_t r) {
    const bool valid = bm_is_valid(col.null_bitmap, r);
    if (leaf.op == OURO_V3_OP_IS_NULL) return !valid;
    if (leaf.op == OURO_V3_OP_IS_NOT_NULL) return valid;
    if (!valid) return false;
    if (col.col_type == OURO_V3_COL_STR_FSST) {
        switch (leaf.str_match_mode) {
            case OURO_V3_SM_ALWAYS_FALSE: return false;
            case OURO_V3_SM_ALWAYS_TRUE:  return true;
            case OURO_V3_SM_EQ_CODE:      return unpack_scalar_delta(col.data, col.bit_width, r) == leaf.str_target_code;
            case OURO_V3_SM_NE_CODE:      return unpack_scalar_delta(col.data, col.bit_width, r) != leaf.str_target_code;
            case OURO_V3_SM_BITSET: {
                const uint32_t c = unpack_scalar_delta(col.data, col.bit_width, r);
                return ((leaf.str_code_bitset[c >> 6] >> (c & 63)) & 1ull) != 0;
            }
            default: return false;
        }
    }
    if (col.col_type == OURO_V3_COL_I32) {
        const int64_t v = read_scalar_i32(col, r);
        switch (leaf.op) {
            case OURO_V3_OP_EQ: return v == leaf.lo_i64;
            case OURO_V3_OP_NE: return v != leaf.lo_i64;
            case OURO_V3_OP_LT: return v <  leaf.lo_i64;
            case OURO_V3_OP_LE: return v <= leaf.lo_i64;
            case OURO_V3_OP_GT: return v >  leaf.lo_i64;
            case OURO_V3_OP_GE: return v >= leaf.lo_i64;
            case OURO_V3_OP_BETWEEN: return v >= leaf.lo_i64 && v <= leaf.hi_i64;
            default: return false;
        }
    }
    const double v = read_scalar_f64(col, r);
    switch (leaf.op) {
        case OURO_V3_OP_EQ: return v == leaf.lo_f64;
        case OURO_V3_OP_NE: return v != leaf.lo_f64;
        case OURO_V3_OP_LT: return v <  leaf.lo_f64;
        case OURO_V3_OP_LE: return v <= leaf.lo_f64;
        case OURO_V3_OP_GT: return v >  leaf.lo_f64;
        case OURO_V3_OP_GE: return v >= leaf.lo_f64;
        case OURO_V3_OP_BETWEEN: return v >= leaf.lo_f64 && v <= leaf.hi_f64;
        default: return false;
    }
}

inline bool eval_dag_scalar(const V3Column* cols, const V3ExprPlan& plan, size_t r) {
    if (plan.root_const == 1) return false;
    if (plan.root_const == 2) return true;
    bool vals[OURO_V3_MAX_DAG_NODES] = {};
    for (uint8_t ni = 0; ni < plan.num_nodes; ++ni) {
        const V3DagNode& n = plan.nodes[ni];
        switch (n.op) {
            case OURO_V3_NODE_FALSE: vals[ni] = false; break;
            case OURO_V3_NODE_TRUE:  vals[ni] = true; break;
            case OURO_V3_NODE_LEAF: {
                const V3PredLeaf& l = plan.preds[n.lhs];
                vals[ni] = eval_leaf_scalar(cols[l.col_idx], l, r);
                break;
            }
            case OURO_V3_NODE_NOT: vals[ni] = !vals[n.lhs]; break;
            case OURO_V3_NODE_AND: vals[ni] = vals[n.lhs] && vals[n.rhs]; break;
            case OURO_V3_NODE_OR:  vals[ni] = vals[n.lhs] || vals[n.rhs]; break;
            case OURO_V3_NODE_XOR: vals[ni] = vals[n.lhs] != vals[n.rhs]; break;
            default: vals[ni] = false; break;
        }
    }
    return vals[plan.root_node];
}

inline void merge_agg(V3AggResult& dst, const V3AggResult& src, const V3Column* cols, const V3ExprPlan& plan) {
    dst.count += src.count;
    dst.sum_i64 += src.sum_i64;
    dst.sum_prod_i64 += src.sum_prod_i64;
    dst.sum_f64 += src.sum_f64;
    dst.sum_prod_f64 += src.sum_prod_f64;
    dst.zm_skipped_blocks += src.zm_skipped_blocks;
    dst.exc_blocks_run += src.exc_blocks_run;
    dst.fast_skip_vecs += src.fast_skip_vecs;
    if (src.has_minmax) {
        const bool is_f = (cols[plan.minmax_col].col_type == OURO_V3_COL_F64_ALP);
        if (!dst.has_minmax) {
            dst.has_minmax = 1;
            dst.min_i64 = src.min_i64; dst.max_i64 = src.max_i64;
            dst.min_f64 = src.min_f64; dst.max_f64 = src.max_f64;
        } else if (is_f) {
            if (src.min_f64 < dst.min_f64) dst.min_f64 = src.min_f64;
            if (src.max_f64 > dst.max_f64) dst.max_f64 = src.max_f64;
        } else {
            if (src.min_i64 < dst.min_i64) dst.min_i64 = src.min_i64;
            if (src.max_i64 > dst.max_i64) dst.max_i64 = src.max_i64;
        }
    }
}

inline void eval_block_scalar(const V3Column* cols, const V3ExprPlan& plan,
                              size_t b, size_t nrows, V3AggResult& out,
                              uint64_t* out_bitset) {
    const size_t rstart = b * OURO_V3_BLOCK_ROWS;
    const size_t rend = std::min(rstart + OURO_V3_BLOCK_ROWS, nrows);
    const V3Column& sc = cols[plan.sum_col];
    const V3Column& mc = cols[plan.minmax_col];
    const V3Column& pa = cols[plan.prod_col_a];
    const V3Column& pb = cols[plan.prod_col_b];
    const bool do_sum = (plan.agg_flags & OURO_V3_AGG_SUM) != 0;
    const bool do_mm  = (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) != 0;
    const bool do_sp  = (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0;

    for (size_t r = rstart; r < rend; ++r) {
        if (!eval_dag_scalar(cols, plan, r)) continue;
        out.count += 1;
        if (out_bitset) out_bitset[r >> 6] |= (1ull << (r & 63));
        if (do_sum && bm_is_valid(sc.null_bitmap, r)) {
            if (sc.col_type == OURO_V3_COL_F64_ALP) out.sum_f64 += read_scalar_f64(sc, r);
            else out.sum_i64 += read_scalar_i32(sc, r);
        }
        if (do_mm && bm_is_valid(mc.null_bitmap, r)) {
            if (mc.col_type == OURO_V3_COL_F64_ALP) {
                const double v = read_scalar_f64(mc, r);
                if (!out.has_minmax) { out.min_f64 = v; out.max_f64 = v; out.has_minmax = 1; }
                else { if (v < out.min_f64) out.min_f64 = v; if (v > out.max_f64) out.max_f64 = v; }
            } else {
                const int64_t v = read_scalar_i32(mc, r);
                if (!out.has_minmax) { out.min_i64 = v; out.max_i64 = v; out.has_minmax = 1; }
                else { if (v < out.min_i64) out.min_i64 = v; if (v > out.max_i64) out.max_i64 = v; }
            }
        }
        if (do_sp && bm_is_valid(pa.null_bitmap, r) && bm_is_valid(pb.null_bitmap, r)) {
            if (pa.col_type == OURO_V3_COL_F64_ALP || pb.col_type == OURO_V3_COL_F64_ALP) {
                const double va = (pa.col_type == OURO_V3_COL_F64_ALP) ? read_scalar_f64(pa, r) : static_cast<double>(read_scalar_i32(pa, r));
                const double vb = (pb.col_type == OURO_V3_COL_F64_ALP) ? read_scalar_f64(pb, r) : static_cast<double>(read_scalar_i32(pb, r));
                out.sum_prod_f64 += va * vb;
            } else {
                out.sum_prod_i64 += static_cast<int64_t>(read_scalar_i32(pa, r)) * static_cast<int64_t>(read_scalar_i32(pb, r));
            }
        }
    }
}

class V3Engine {
public:
    V3Engine() : caps_(detect_caps()) {}

    int32_t init() {
        if (inited_) return OURO_V3_OK;
        int32_t rc = ring_.init();
        if (rc != OURO_V3_OK) return rc;
        inited_ = true;
        return OURO_V3_OK;
    }

    bool has_avx512f() const { return caps_.usable_avx512(); }
    int32_t last_seals() const { return last_seals_; }
    double last_compile_us() const { return last_compile_us_; }

    int32_t dump_last_kernel(const char* path) const {
        if (!path || last_kernel_.empty()) return OURO_V3_ERR_INVALID_ARG;
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) return OURO_V3_ERR_INVALID_ARG;
        ofs.write(reinterpret_cast<const char*>(last_kernel_.data()),
                  static_cast<std::streamsize>(last_kernel_.size()));
        return ofs.good() ? OURO_V3_OK : OURO_V3_ERR_INVALID_ARG;
    }

    int32_t compile_and_publish(const V3ExprPlan& plan) {
        if (!inited_) { int32_t rc = init(); if (rc != OURO_V3_OK) return rc; }
        const auto t0 = std::chrono::steady_clock::now();
        int32_t rc = OURO_V3_ERR_GADGET_DETECTED;
        for (int attempt = 0; attempt < 8; ++attempt) {
            rc = compile_expr_block_avx512(plan, code_buf_);
            if (rc != OURO_V3_OK) return rc;
            rc = ring_.swap_in(code_buf_.data(), code_buf_.size());
            if (rc == OURO_V3_OK) break;
            if (rc != OURO_V3_ERR_GADGET_DETECTED) return rc;
        }
        if (rc != OURO_V3_OK) return rc;
        const auto t1 = std::chrono::steady_clock::now();
        last_compile_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
        last_seals_ = ring_.active_slot().seals();
        last_kernel_ = code_buf_;
        return OURO_V3_OK;
    }

    OURO_NO_SAN_FN static void call_block_jit(V3BlockKernelFn fn, V3BlockCtx* ctx) {
        fn(ctx);
    }

    int32_t execute(const V3Column* cols, size_t num_cols, const V3ExprPlan& plan,
                    uint32_t threads, V3AggResult* out_agg, uint64_t* out_bitset) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!cols || num_cols == 0 || num_cols > OURO_V3_MAX_COLS) return OURO_V3_ERR_INVALID_ARG;
        if (ouro_v3_verify_plan(&plan) != OURO_V3_OK) return OURO_V3_ERR_BAD_PLAN_HASH;

        const size_t nrows = cols[0].num_rows;
        const size_t nblocks = cols[0].num_blocks;
        const size_t nwords_bm = (nrows + 63) / 64;
        if (out_bitset && nwords_bm > 0) std::memset(out_bitset, 0, nwords_bm * sizeof(uint64_t));

        V3AggResult total{};
        if (nrows == 0 || plan.root_const == 1) {
            if (out_agg) std::memcpy(out_agg, &total, sizeof(total));
            return OURO_V3_OK;
        }

        const bool use_jit = caps_.usable_avx512() && can_use_jit_for_plan(cols, plan);
        V3BlockKernelFn fn = nullptr;
        if (use_jit) {
            int32_t rc = compile_and_publish(plan);
            if (rc != OURO_V3_OK) return rc;
            fn = ring_.acquire(0);
        }

        const uint32_t nt = std::max<uint32_t>(1, std::min<uint32_t>(threads, static_cast<uint32_t>(std::max<size_t>(1, nblocks))));
        std::vector<V3AggResult> locals(nt);

        auto worker = [&](uint32_t tid) {
            V3AggResult& loc = locals[tid];
            const size_t b0 = (nblocks * tid) / nt;
            const size_t b1 = (nblocks * (tid + 1)) / nt;
            const bool is_f_sum = (cols[plan.sum_col].col_type == OURO_V3_COL_F64_ALP);
            const bool is_f_mm  = (cols[plan.minmax_col].col_type == OURO_V3_COL_F64_ALP);
            const bool is_f_sp  = (cols[plan.prod_col_a].col_type == OURO_V3_COL_F64_ALP) ||
                                  (cols[plan.prod_col_b].col_type == OURO_V3_COL_F64_ALP);

            V3BlockCtx ctx{};
            for (uint8_t p = 0; p < plan.num_preds; ++p) {
                ctx.pred_bm[p] = plan.preds[p].str_code_bitset;
            }

            for (size_t b = b0; b < b1; ++b) {
                const bool is_full = (b + 1) * OURO_V3_BLOCK_ROWS <= nrows;
                const bool has_exc = block_has_alp_exc(cols, plan, b);
                if (!use_jit || !is_full || has_exc) {
                    if (has_exc) loc.exc_blocks_run += 1;
                    eval_block_scalar(cols, plan, b, nrows, loc, out_bitset);
                    continue;
                }
                for (uint8_t c = 0; c < plan.num_cols; ++c) {
                    ctx.col_data[c] = cols[c].data + b * static_cast<size_t>(cols[c].bit_width) * OURO_V3_LANES;
                    ctx.col_null[c] = cols[c].null_bitmap ? (cols[c].null_bitmap + b * 8) : nullptr;
                }
                ctx.out_bitset = out_bitset ? (out_bitset + b * 8) : nullptr;
                call_block_jit(fn, &ctx);

                loc.count += ctx.count;
                loc.fast_skip_vecs += ctx.fast_skip_vecs;
                if (plan.agg_flags & OURO_V3_AGG_SUM) {
                    if (is_f_sum) loc.sum_f64 += static_cast<double>(ctx.sum_i64) * plan.sum_scale;
                    else loc.sum_i64 += ctx.sum_i64;
                }
                if ((plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) && ctx.has_minmax) {
                    if (is_f_mm) {
                        const double mn = static_cast<double>(ctx.min_i64) * (kPow10[cols[plan.minmax_col].alp_f] / kPow10[cols[plan.minmax_col].alp_e]);
                        const double mx = static_cast<double>(ctx.max_i64) * (kPow10[cols[plan.minmax_col].alp_f] / kPow10[cols[plan.minmax_col].alp_e]);
                        if (!loc.has_minmax) { loc.min_f64 = mn; loc.max_f64 = mx; loc.has_minmax = 1; }
                        else { if (mn < loc.min_f64) loc.min_f64 = mn; if (mx > loc.max_f64) loc.max_f64 = mx; }
                    } else {
                        if (!loc.has_minmax) { loc.min_i64 = ctx.min_i64; loc.max_i64 = ctx.max_i64; loc.has_minmax = 1; }
                        else { if (ctx.min_i64 < loc.min_i64) loc.min_i64 = ctx.min_i64; if (ctx.max_i64 > loc.max_i64) loc.max_i64 = ctx.max_i64; }
                    }
                }
                if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) {
                    if (is_f_sp) loc.sum_prod_f64 += static_cast<double>(ctx.sum_prod_i64) * plan.prod_scale;
                    else loc.sum_prod_i64 += ctx.sum_prod_i64;
                }
            }
        };

        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
        if (use_jit) ring_.release(0);

        for (uint32_t t = 0; t < nt; ++t) merge_agg(total, locals[t], cols, plan);
        if ((plan.agg_flags & OURO_V3_AGG_SUM) && cols[plan.sum_col].col_type != OURO_V3_COL_F64_ALP) {
            total.sum_f64 = static_cast<double>(total.sum_i64);
        }
        if ((plan.agg_flags & OURO_V3_AGG_SUM_PROD) &&
            cols[plan.prod_col_a].col_type != OURO_V3_COL_F64_ALP &&
            cols[plan.prod_col_b].col_type != OURO_V3_COL_F64_ALP) {
            total.sum_prod_f64 = static_cast<double>(total.sum_prod_i64);
        }
        if (out_agg) std::memcpy(out_agg, &total, sizeof(total));
        return OURO_V3_OK;
    }

    int32_t execute_groupby(const V3Column* cols, size_t num_cols, const V3ExprPlan& plan,
                            uint8_t group_col, uint8_t val_col, uint32_t threads,
                            V3GroupRow* out_groups, size_t cap, size_t* out_num_groups) {
        if (!cols || !out_num_groups || group_col >= num_cols || val_col >= num_cols) {
            return OURO_V3_ERR_INVALID_ARG;
        }
        const V3Column& kc = cols[group_col];
        const V3Column& vc = cols[val_col];
        if (vc.col_type != OURO_V3_COL_I32 ||
            (kc.col_type != OURO_V3_COL_I32 && kc.col_type != OURO_V3_COL_STR_FSST)) {
            return OURO_V3_ERR_INVALID_ARG;
        }
        const size_t nrows = kc.num_rows;
        const size_t nblocks = kc.num_blocks;
        if (nrows == 0 || plan.root_const == 1) {
            *out_num_groups = 0;
            return OURO_V3_OK;
        }

        // Execute sealed AVX-512F+DQ filter per 512-row block directly into L1D bitset
        const bool use_jit = caps_.usable_avx512() && can_use_jit_for_plan(cols, plan);
        V3BlockKernelFn fn = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (use_jit) {
                int32_t rc = compile_and_publish(plan);
                if (rc != OURO_V3_OK) return rc;
                fn = ring_.acquire(0);
            }
        }

        const bool is_dense = (kc.col_type == OURO_V3_COL_STR_FSST) ||
                              ((kc.col_max_i64 - kc.col_min_i64 + 1) >= 1 &&
                               (kc.col_max_i64 - kc.col_min_i64 + 1) <= OURO_V3_MAX_GROUPS_DENSE);
        const int32_t dense_base = (kc.col_type == OURO_V3_COL_STR_FSST) ? 0 : static_cast<int32_t>(kc.col_min_i64);
        const size_t table_cap = is_dense
            ? ((kc.col_type == OURO_V3_COL_STR_FSST) ? std::max<size_t>(1, kc.dict_size)
                                                     : static_cast<size_t>(kc.col_max_i64 - kc.col_min_i64 + 1))
            : 131072; // 2^17 sparse OA with explicit occupied != 0
        const uint64_t oa_mask = static_cast<uint64_t>(table_cap - 1);

        const uint32_t nt = std::max<uint32_t>(1, std::min<uint32_t>(threads, static_cast<uint32_t>(std::max<size_t>(1, nblocks))));
        std::vector<std::vector<V3GroupRow>> locals(nt, std::vector<V3GroupRow>(table_cap));

        auto insert_row = [&](std::vector<V3GroupRow>& tab, int32_t key, bool vvalid, int32_t val) {
            V3GroupRow* slot = nullptr;
            if (is_dense) {
                const uint32_t idx = static_cast<uint32_t>(key) - static_cast<uint32_t>(dense_base);
                slot = &tab[idx];
                if (slot->occupied == 0) { slot->key = key; slot->occupied = 1; }
            } else {
                uint64_t h = (static_cast<uint32_t>(key) * 0x9E3779B1u) & oa_mask;
                while (true) {
                    V3GroupRow& cand = tab[h];
                    if (cand.occupied == 0) { cand.key = key; cand.occupied = 1; slot = &cand; break; }
                    if (cand.key == key) { slot = &cand; break; }
                    h = (h + 1) & oa_mask;
                }
            }
            slot->count += 1;
            if (vvalid) {
                slot->sum_i64 += val;
                if (slot->occupied == 1) {
                    slot->min_i32 = val; slot->max_i32 = val; slot->occupied = 2;
                } else {
                    if (val < slot->min_i32) slot->min_i32 = val;
                    if (val > slot->max_i32) slot->max_i32 = val;
                }
            }
        };

        auto worker = [&](uint32_t tid) {
            auto& tab = locals[tid];
            const size_t b0 = (nblocks * tid) / nt;
            const size_t b1 = (nblocks * (tid + 1)) / nt;
            uint64_t blk_bm[8] = {};
            V3BlockCtx ctx{};
            for (uint8_t p = 0; p < plan.num_preds; ++p) ctx.pred_bm[p] = plan.preds[p].str_code_bitset;

            for (size_t b = b0; b < b1; ++b) {
                const size_t rstart = b * OURO_V3_BLOCK_ROWS;
                const size_t rend = std::min(rstart + OURO_V3_BLOCK_ROWS, nrows);
                const bool is_full = (rend - rstart) == OURO_V3_BLOCK_ROWS;
                const bool has_exc = block_has_alp_exc(cols, plan, b);

                if (use_jit && is_full && !has_exc && (plan.mode_flags & OURO_V3_MODE_EMIT_BITSET)) {
                    for (uint8_t c = 0; c < plan.num_cols; ++c) {
                        ctx.col_data[c] = cols[c].data + b * static_cast<size_t>(cols[c].bit_width) * OURO_V3_LANES;
                        ctx.col_null[c] = cols[c].null_bitmap ? (cols[c].null_bitmap + b * 8) : nullptr;
                    }
                    ctx.out_bitset = blk_bm;
                    call_block_jit(fn, &ctx);
                    for (size_t w = 0; w < 8; ++w) {
                        uint64_t m = blk_bm[w];
                        while (m) {
                            const unsigned bit = static_cast<unsigned>(__builtin_ctzll(m));
                            m &= (m - 1);
                            const size_t r = rstart + w * 64 + bit;
                            if (!bm_is_valid(kc.null_bitmap, r)) continue;
                            const int32_t key = (kc.col_type == OURO_V3_COL_STR_FSST)
                                ? static_cast<int32_t>(unpack_scalar_delta(kc.data, kc.bit_width, r))
                                : read_scalar_i32(kc, r);
                            const bool vv = bm_is_valid(vc.null_bitmap, r);
                            const int32_t val = vv ? read_scalar_i32(vc, r) : 0;
                            insert_row(tab, key, vv, val);
                        }
                    }
                } else {
                    for (size_t r = rstart; r < rend; ++r) {
                        if (!eval_dag_scalar(cols, plan, r)) continue;
                        if (!bm_is_valid(kc.null_bitmap, r)) continue;
                        const int32_t key = (kc.col_type == OURO_V3_COL_STR_FSST)
                            ? static_cast<int32_t>(unpack_scalar_delta(kc.data, kc.bit_width, r))
                            : read_scalar_i32(kc, r);
                        const bool vv = bm_is_valid(vc.null_bitmap, r);
                        const int32_t val = vv ? read_scalar_i32(vc, r) : 0;
                        insert_row(tab, key, vv, val);
                    }
                }
            }
        };

        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
        if (use_jit) { std::lock_guard<std::mutex> lk(mu_); ring_.release(0); }

        // Merge thread-local tables into locals[0]
        auto& merged = locals[0];
        for (uint32_t t = 1; t < nt; ++t) {
            for (const auto& r : locals[t]) {
                if (r.occupied == 0) continue;
                V3GroupRow* dst = nullptr;
                if (is_dense) {
                    const uint32_t idx = static_cast<uint32_t>(r.key) - static_cast<uint32_t>(dense_base);
                    dst = &merged[idx];
                    if (dst->occupied == 0) { dst->key = r.key; dst->occupied = r.occupied; dst->count = r.count; dst->sum_i64 = r.sum_i64; dst->min_i32 = r.min_i32; dst->max_i32 = r.max_i32; continue; }
                } else {
                    uint64_t h = (static_cast<uint32_t>(r.key) * 0x9E3779B1u) & oa_mask;
                    while (true) {
                        auto& cand = merged[h];
                        if (cand.occupied == 0) { cand = r; break; }
                        if (cand.key == r.key) { dst = &cand; break; }
                        h = (h + 1) & oa_mask;
                    }
                    if (!dst) continue;
                }
                dst->count += r.count;
                dst->sum_i64 += r.sum_i64;
                if (r.occupied == 2) {
                    if (dst->occupied == 1) { dst->min_i32 = r.min_i32; dst->max_i32 = r.max_i32; dst->occupied = 2; }
                    else { if (r.min_i32 < dst->min_i32) dst->min_i32 = r.min_i32; if (r.max_i32 > dst->max_i32) dst->max_i32 = r.max_i32; }
                }
            }
        }

        std::vector<V3GroupRow> out_vec;
        out_vec.reserve(std::min<size_t>(table_cap, 4096));
        for (const auto& r : merged) {
            if (r.occupied != 0) out_vec.push_back(r);
        }
        std::sort(out_vec.begin(), out_vec.end(), [](const V3GroupRow& a, const V3GroupRow& b) {
            return a.key < b.key;
        });

        *out_num_groups = out_vec.size();
        if (out_vec.size() > cap) return OURO_V3_ERR_TOO_MANY_GROUPS;
        if (out_groups && !out_vec.empty()) {
            std::memcpy(out_groups, out_vec.data(), out_vec.size() * sizeof(V3GroupRow));
        }
        return OURO_V3_OK;
    }

    int32_t execute_topk(const V3Column* cols, size_t num_cols, const V3ExprPlan& plan,
                         uint8_t key_col, uint32_t k, uint8_t use_zonemap, uint32_t threads,
                         int32_t* out_keys, uint64_t* out_rowids, size_t* out_count) {
        if (!cols || !out_count || key_col >= num_cols || k == 0 || k > OURO_V3_MAX_TOPK) {
            return OURO_V3_ERR_INVALID_ARG;
        }
        const V3Column& kc = cols[key_col];
        if (kc.col_type != OURO_V3_COL_I32) return OURO_V3_ERR_INVALID_ARG;
        const size_t nrows = kc.num_rows;
        const size_t nblocks = kc.num_blocks;
        if (nrows == 0 || plan.root_const == 1) { *out_count = 0; return OURO_V3_OK; }

        // Sort blocks descending by max_i64 so ZoneMap threshold tightens immediately!
        std::vector<size_t> order(nblocks);
        for (size_t i = 0; i < nblocks; ++i) order[i] = i;
        if (use_zonemap) {
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (kc.zone_maps[a].all_null != kc.zone_maps[b].all_null) return kc.zone_maps[a].all_null < kc.zone_maps[b].all_null;
                return kc.zone_maps[a].max_i64 > kc.zone_maps[b].max_i64;
            });
        }

        struct MinCmp {
            bool operator()(const V3TopKItem& a, const V3TopKItem& b) const {
                if (a.key != b.key) return a.key > b.key;
                return a.row_id < b.row_id;
            }
        };

        std::atomic<int32_t> global_thresh{std::numeric_limits<int32_t>::min()};
        std::atomic<uint32_t> global_filled{0};
        const uint32_t nt = std::max<uint32_t>(1, std::min<uint32_t>(threads, static_cast<uint32_t>(std::max<size_t>(1, nblocks))));
        std::vector<std::vector<V3TopKItem>> locals(nt);

        auto worker = [&](uint32_t tid) {
            std::priority_queue<V3TopKItem, std::vector<V3TopKItem>, MinCmp> heap;
            for (size_t idx = tid; idx < nblocks; idx += nt) {
                const size_t b = order[idx];
                const V3ZoneMap& zm = kc.zone_maps[b];
                if (use_zonemap) {
                    if (zm.all_null) continue;
                    if (global_filled.load(std::memory_order_relaxed) >= k &&
                        zm.max_i64 < static_cast<int64_t>(global_thresh.load(std::memory_order_relaxed))) {
                        continue;
                    }
                    if (heap.size() >= k && zm.max_i64 < static_cast<int64_t>(heap.top().key)) {
                        continue;
                    }
                }
                const size_t rstart = b * OURO_V3_BLOCK_ROWS;
                const size_t rend = std::min(rstart + OURO_V3_BLOCK_ROWS, nrows);
                for (size_t r = rstart; r < rend; ++r) {
                    if (!bm_is_valid(kc.null_bitmap, r)) continue;
                    const int32_t key = read_scalar_i32(kc, r);
                    if (heap.size() >= k && key < heap.top().key) continue; // tie-preserving >=
                    if (!eval_dag_scalar(cols, plan, r)) continue;
                    if (heap.size() < k) {
                        heap.push(V3TopKItem{key, 0, static_cast<uint64_t>(r)});
                        if (heap.size() == k) {
                            global_filled.store(k, std::memory_order_relaxed);
                            int32_t cur = global_thresh.load(std::memory_order_relaxed);
                            while (heap.top().key > cur && !global_thresh.compare_exchange_weak(cur, heap.top().key)) {}
                        }
                    } else if (key > heap.top().key || (key == heap.top().key && r < heap.top().row_id)) {
                        heap.pop();
                        heap.push(V3TopKItem{key, 0, static_cast<uint64_t>(r)});
                        int32_t cur = global_thresh.load(std::memory_order_relaxed);
                        while (heap.top().key > cur && !global_thresh.compare_exchange_weak(cur, heap.top().key)) {}
                    }
                }
            }
            auto& out = locals[tid];
            out.reserve(heap.size());
            while (!heap.empty()) { out.push_back(heap.top()); heap.pop(); }
        };

        if (nt == 1) worker(0);
        else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }

        std::vector<V3TopKItem> all;
        for (auto& v : locals) all.insert(all.end(), v.begin(), v.end());
        std::sort(all.begin(), all.end(), [](const V3TopKItem& a, const V3TopKItem& b) {
            if (a.key != b.key) return a.key > b.key;
            return a.row_id < b.row_id;
        });
        const size_t take = std::min<size_t>(k, all.size());
        *out_count = take;
        for (size_t i = 0; i < take; ++i) {
            if (out_keys) out_keys[i] = all[i].key;
            if (out_rowids) out_rowids[i] = all[i].row_id;
        }
        return OURO_V3_OK;
    }

private:
    RuntimeCaps          caps_{};
    QsbrRing<V3BlockKernelFn> ring_{};
    std::vector<uint8_t> code_buf_{};
    std::vector<uint8_t> last_kernel_{};
    std::mutex           mu_{};
    bool                 inited_ = false;
    int32_t              last_seals_ = 0;
    double               last_compile_us_ = 0.0;
};

} // namespace ouro::v3

#endif /* OUROBOROS_EVO_V3_3_JIT_HPP */
