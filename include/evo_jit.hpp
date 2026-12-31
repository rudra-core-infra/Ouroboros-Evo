// Ouroboros-Evo Exp 3 (v3 — "The Chaos-Breaker")
// Register-Hoisted, VPTERNLOGD-Superoptimized, 2x Unrolled 32-Lane EVEX Micro-JIT
//
// Key upgrades over Experiment 2:
//   - Hand-verified EVEX VPTERNLOGD (62 ... 0F3A.W0.66 25 /r ib) with gadget-safe
//     operand-swap permutation & OP_NOT single-cycle encoding.
//   - 2x Unrolled 32-Lane Dual-Accumulator lockstep EVEX inner loop:
//     bank A (zmm0..zmm7, +0B) interleaved with bank B (zmm8..zmm15, +64B EVEX disp8*64),
//     followed by 16-lane cleanup and k2 masked tail (0..65).
//   - Lazy load sinking so 8-column DAGs keep peak register pressure minimal inside each bank.
//   - Hoisted blinded non-zero constants before loops (zero inner-loop broadcasts).
//   - Preserves ALL Exp 2 guarantees: sealed dual-mapped memfd_create (rwx=0, mprotect=0,
//     seals=0x7), 4-slot 64B QSBR ring (TSan-clean), prologue-only GPR hoisting,
//     CSPRNG blinding, F-12 safe-rel32 NOP padding, OURO_NO_SAN_FN, CPUID+XGETBV fallback.

#ifndef OUROBOROS_EVO3_JIT_HPP
#define OUROBOROS_EVO3_JIT_HPP

#include "ir.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <initializer_list>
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

namespace ouro::evo3 {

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

inline bool cpu_has_avx512f() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    if ((ecx & (1u << 27)) == 0) return false;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return false;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
    if (eax < 7) return false;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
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

// Portable exact scalar DAG batch fallback (supports OP_NOT and OP_TERNLOG).
inline void run_scalar_dag(const OuroProgram* prog, const OuroSoABatch* batch, OuroEvoStats* stats) noexcept {
    if (!prog || !batch || !stats || !batch->out) return;
    const uint32_t n_ins = prog->num_insns;
    int32_t vals[OURO_MAX_INSNS] = {};
    for (size_t idx = 0; idx < batch->len; ++idx) {
        for (uint32_t i = 0; i < n_ins; ++i) {
            const OuroInsn& ins = prog->insns[i];
            const int32_t a = vals[ins.src0];
            const int32_t b = vals[ins.src1];
            const int32_t c = vals[ins.src2];
            switch (ins.op) {
                case OP_LOAD_FIELD: vals[i] = batch->cols[ins.imm & 7][idx]; break;
                case OP_CONST:      vals[i] = ins.imm; break;
                case OP_ADD:        vals[i] = static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b)); break;
                case OP_SUB:        vals[i] = static_cast<int32_t>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b)); break;
                case OP_MUL:        vals[i] = static_cast<int32_t>(static_cast<uint32_t>(a) * static_cast<uint32_t>(b)); break;
                case OP_AND:        vals[i] = a & b; break;
                case OP_OR:         vals[i] = a | b; break;
                case OP_XOR:        vals[i] = a ^ b; break;
                case OP_NOT:        vals[i] = ~a; break;
                case OP_TERNLOG:    vals[i] = ouro_eval_ternlog_i32(a, b, c, static_cast<uint8_t>(static_cast<uint32_t>(ins.imm) & 0xFFu)); break;
                case OP_SHL:        vals[i] = static_cast<int32_t>(static_cast<uint32_t>(a) << (static_cast<uint32_t>(b) & 31u)); break;
                case OP_SHR:        vals[i] = static_cast<int32_t>(static_cast<uint32_t>(a) >> (static_cast<uint32_t>(b) & 31u)); break;
                case OP_CMP_GT:     vals[i] = (a > b) ? 1 : 0; break;
                case OP_CMP_EQ:     vals[i] = (a == b) ? 1 : 0; break;
                case OP_CMP_NE:     vals[i] = (a != b) ? 1 : 0; break;
                case OP_SELECT:     vals[i] = (a != 0) ? b : c; break;
                case OP_RET:        batch->out[idx] = a; break;
                default:            vals[i] = 0; break;
            }
        }
    }
    stats->total_vecs += static_cast<uint64_t>((batch->len + 15u) / 16u);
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
        fd_ = ::memfd_create("ouro_evo3_jit", MFD_CLOEXEC | MFD_ALLOW_SEALING);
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

    OuroEvoKernelFn fn_ptr(uint32_t slot) const noexcept {
        uint8_t* rx = rx_base_ + static_cast<size_t>(slot % OURO_NUM_SLOTS) * OURO_SLOT_SIZE;
        return reinterpret_cast<OuroEvoKernelFn>(rx);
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
        const uint32_t max_r = static_cast<uint32_t>(OURO_MAX_READERS);
        const uint32_t count = active_readers > max_r ? max_r : active_readers;
        for (uint32_t i = 0; i < count; ++i) {
            for (;;) {
                const uint64_t seen = readers_[i].epoch.load(std::memory_order_seq_cst);
                if (seen == 0 || seen >= new_epoch) break;
                __asm__ __volatile__("pause" ::: "memory");
            }
        }
    }

private:
    alignas(64) std::atomic<uint64_t> global_epoch_{1};
    QsbrReaderSlot readers_[OURO_MAX_READERS]{};
};

// Hoisted GPR mapping for SoA columns 0..7 (x86-64 encodings 0..15):
//   col0=rbx(3), col1=rbp(5), col2=r12(12), col3=r13(13),
//   col4=r14(14), col5=r15(15), col6=r8(8), col7=rdx(2)
static constexpr uint8_t COL_GPR[OURO_NUM_FIELDS] = {3, 5, 12, 13, 14, 15, 8, 2};

class EvexEmitter {
public:
    EvexEmitter() { buf_.reserve(8192); }
    const uint8_t* data() const noexcept { return buf_.data(); }
    size_t size() const noexcept { return buf_.size(); }
    bool ok() const noexcept { return ok_; }

    void b(uint8_t x) {
        if (buf_.size() + 1 > OURO_SLOT_SIZE - OURO_GUARD_TAIL_BYTES) { ok_ = false; return; }
        buf_.push_back(x);
    }

    void emit(std::initializer_list<uint8_t> bytes) {
        if (buf_.size() + bytes.size() > OURO_SLOT_SIZE - OURO_GUARD_TAIL_BYTES) { ok_ = false; return; }
        buf_.insert(buf_.end(), bytes.begin(), bytes.end());
    }

    void emit_u32(uint32_t v) {
        if (buf_.size() + 4 > OURO_SLOT_SIZE - OURO_GUARD_TAIL_BYTES) { ok_ = false; return; }
        uint8_t tmp[4]; std::memcpy(tmp, &v, 4);
        buf_.insert(buf_.end(), tmp, tmp + 4);
    }

    void emit_i32(int32_t v) { emit_u32(static_cast<uint32_t>(v)); }

    // Mechanical Intel SDM EVEX 3-operand ZMM reg-reg encoder.
    void evex_rr(uint8_t mm, uint8_t pp, uint8_t W, uint8_t op,
                 uint32_t dst, uint32_t src1, uint32_t src2,
                 uint8_t aaa = 0, uint8_t z = 0) {
        const uint8_t p0 = static_cast<uint8_t>(
            ((!((dst >> 3) & 1u)) << 7) |  // EVEX.R  = ~dst[3]
            ((!((src2 >> 4) & 1u)) << 6) | // EVEX.X  = ~src2[4]
            ((!((src2 >> 3) & 1u)) << 5) | // EVEX.B  = ~src2[3]
            ((!((dst >> 4) & 1u)) << 4) |  // EVEX.R' = ~dst[4]
            (mm & 0x3u));
        const uint8_t p1 = static_cast<uint8_t>(
            ((W & 1u) << 7) |
            (((~src1) & 0xFu) << 3) |
            0x04u |
            (pp & 0x3u));
        const uint8_t p2 = static_cast<uint8_t>(
            ((z & 1u) << 7) |
            0x40u | // L'L = 10 (512-bit ZMM)
            ((!((src1 >> 4) & 1u)) << 3) |
            (aaa & 0x7u));
        const uint8_t modrm = static_cast<uint8_t>(0xC0u | ((dst & 7u) << 3) | (src2 & 7u));
        emit({0x62, p0, p1, p2, op, modrm});
    }

    void emit_vpxord(uint32_t d, uint32_t a, uint32_t b) { evex_rr(1, 1, 0, 0xEF, d, a, b); }
    void emit_vpaddd(uint32_t d, uint32_t a, uint32_t b) { evex_rr(1, 1, 0, 0xFE, d, a, b); }
    void emit_vpsubd(uint32_t d, uint32_t a, uint32_t b) { evex_rr(1, 1, 0, 0xFA, d, a, b); }
    void emit_vpmulld(uint32_t d, uint32_t a, uint32_t b) { evex_rr(2, 1, 0, 0x40, d, a, b); }
    void emit_vpandd(uint32_t d, uint32_t a, uint32_t b) { evex_rr(1, 1, 0, 0xDB, d, a, b); }
    void emit_vpord(uint32_t d, uint32_t a, uint32_t b)  { evex_rr(1, 1, 0, 0xEB, d, a, b); }
    void emit_vpsllvd(uint32_t d, uint32_t a, uint32_t b) { evex_rr(2, 1, 0, 0x47, d, a, b); }
    void emit_vpsrlvd(uint32_t d, uint32_t a, uint32_t b) { evex_rr(2, 1, 0, 0x45, d, a, b); }
    void emit_vmovdqa32(uint32_t d, uint32_t s, uint8_t aaa = 0, uint8_t z = 0) {
        evex_rr(1, 1, 0, 0x6F, d, 0, s, aaa, z);
    }

    // Intel SDM Vol 2C: EVEX.512.66.0F3A.W0 25 /r ib — VPTERNLOGD zmm_dst, zmm_b, zmm_c, imm8
    // Bit ((a<<2)|(b<<1)|c) of imm8 selects the output bit where a=dst, b=src1, c=src2.
    // Includes automatic gadget-free operand permutation if {ModRM, imm8} ever hits 0xCD80 / 0xFFE0.
    void emit_vpternlogd(uint32_t dst, uint32_t src_b, uint32_t src_c, uint8_t imm8) {
        auto is_bad = [](uint32_t d, uint32_t c, uint8_t im) -> bool {
            const uint8_t modrm = static_cast<uint8_t>(0xC0u | ((d & 7u) << 3) | (c & 7u));
            const uint8_t pair[2] = {modrm, im};
            return contains_forbidden_pair_bytes(pair, 2);
        };
        uint32_t rb = src_b;
        uint32_t rc = src_c;
        uint8_t im = imm8;
        if (is_bad(dst, rc, im)) {
            // Swap (b, c) and permute truth table bits (001<->010, 101<->110)
            std::swap(rb, rc);
            im = static_cast<uint8_t>((im & 0x99u) | ((im & 0x22u) << 1) | ((im & 0x44u) >> 1));
            if (is_bad(dst, rc, im)) {
                // Fallback: copy src_c into gadget-free scratch zmm21 (21 & 7 == 5 -> wait zmm22 has &7==6)
                emit_vmovdqa32(22u, rc);
                rc = 22u;
            }
        }
        evex_rr(3, 1, 0, 0x25, dst, rb, rc);
        this->b(im);
    }

    void emit_vpnotd(uint32_t dst, uint32_t src) {
        if (dst != src) emit_vmovdqa32(dst, src);
        emit_vpternlogd(dst, dst, dst, 0x0Fu);
    }

    void emit_vpslld_imm(uint32_t d, uint32_t s, uint8_t imm) {
        evex_rr(1, 1, 0, 0x72, 6, d, s);
        this->b(imm & 31u);
    }
    void emit_vpsrld_imm(uint32_t d, uint32_t s, uint8_t imm) {
        evex_rr(1, 1, 0, 0x72, 2, d, s);
        this->b(imm & 31u);
    }

    void emit_vpcmpd(uint32_t kdst, uint32_t a, uint32_t b, uint8_t imm) {
        evex_rr(3, 1, 0, 0x1F, kdst, a, b);
        this->b(imm);
    }
    void emit_vpcmpeqd_k(uint32_t kdst, uint32_t a, uint32_t b) {
        evex_rr(1, 1, 0, 0x76, kdst, a, b);
    }
    void emit_vptestmd(uint32_t kdst, uint32_t a, uint32_t b) {
        evex_rr(2, 1, 0, 0x27, kdst, a, b);
    }
    void emit_vpblendmd(uint32_t d, uint32_t ksrc, uint32_t if_zero, uint32_t if_one) {
        evex_rr(2, 1, 0, 0x64, d, if_zero, if_one, static_cast<uint8_t>(ksrc), 0);
    }

    void emit_vpbroadcastd_eax(uint32_t dst) {
        evex_rr(2, 1, 0, 0x7C, dst, 0, 0);
    }

    // Hoisted load: mov dst_gpr, [rdi + col*8]
    void emit_hoist_col_ptr(uint32_t col) {
        const uint8_t gpr = COL_GPR[col];
        const uint8_t rex = static_cast<uint8_t>(0x48u | (((gpr >> 3) & 1u) << 2));
        if (col == 0) {
            emit({rex, 0x8B, static_cast<uint8_t>((gpr & 7u) << 3 | 7u)});
        } else {
            emit({rex, 0x8B, static_cast<uint8_t>(0x40u | ((gpr & 7u) << 3) | 7u), static_cast<uint8_t>(col * 8u)});
        }
    }

    // Load 16x i32 from hoisted base GPR: vmovdqu32 zmm_dst[{k2}{z}], [COL_GPR[col] + r9*4 + disp_vec*64]
    // Uses EVEX compressed disp8*64 so lane B (+64B) is a single byte 0x01.
    void emit_load_col_hoisted(uint32_t dst_zmm, uint32_t col, bool masked_k2z, uint8_t disp_vec = 0) {
        const uint8_t base = COL_GPR[col];
        const uint8_t p0 = static_cast<uint8_t>(
            ((!((dst_zmm >> 3) & 1u)) << 7) | // EVEX.R  = ~dst[3]
            (0u << 6) |                        // r9 index has bit3=1 -> X=0
            ((!((base >> 3) & 1u)) << 5) |     // EVEX.B  = ~base[3]
            ((!((dst_zmm >> 4) & 1u)) << 4) |  // EVEX.R' = ~dst[4]
            1u);
        const uint8_t p1 = 0x7Eu; // W=0, vvvv=1111, 1, pp=2 (0xF3)
        const uint8_t p2 = masked_k2z ? 0xCAu : 0x48u;
        const bool need_disp = (disp_vec != 0) || ((base & 7u) == 5u); // disp8*64 or rbp/r13
        const uint8_t modrm = static_cast<uint8_t>((need_disp ? 0x44u : 0x04u) | ((dst_zmm & 7u) << 3));
        const uint8_t sib = static_cast<uint8_t>(0x88u | (base & 7u));
        if (need_disp) emit({0x62, p0, p1, p2, 0x6F, modrm, sib, disp_vec});
        else emit({0x62, p0, p1, p2, 0x6F, modrm, sib});
    }

    // Store 16x i32 to [r11 + r9*4 + disp_vec*64]
    void emit_store_out(uint32_t src_zmm, bool masked_k2, uint8_t disp_vec = 0) {
        const uint8_t p0 = static_cast<uint8_t>(
            ((!((src_zmm >> 3) & 1u)) << 7) | // EVEX.R  = ~src[3]
            (0u << 6) |                        // r9 index bit3=1 -> X=0
            (0u << 5) |                        // r11 base bit3=1 -> B=0
            ((!((src_zmm >> 4) & 1u)) << 4) |  // EVEX.R' = ~src[4]
            1u);
        const uint8_t p1 = 0x7Eu;
        const uint8_t p2 = masked_k2 ? 0x4Au : 0x48u;
        const bool need_disp = (disp_vec != 0);
        const uint8_t modrm = static_cast<uint8_t>((need_disp ? 0x44u : 0x04u) | ((src_zmm & 7u) << 3));
        if (need_disp) emit({0x62, p0, p1, p2, 0x7F, modrm, 0x8B, disp_vec});
        else emit({0x62, p0, p1, p2, 0x7F, modrm, 0x8B});
    }

    bool emit_blinded_broadcast(int32_t value, uint32_t dst_zmm) {
        uint32_t mask = 0, masked = 0;
        if (!draw_blinded_u32(static_cast<uint32_t>(value), mask, masked)) {
            ok_ = false;
            return false;
        }
        b(0xB8); emit_u32(mask);
        emit_vpbroadcastd_eax(18u);
        b(0xB8); emit_u32(masked);
        emit_vpbroadcastd_eax(dst_zmm);
        emit_vpxord(dst_zmm, dst_zmm, 18u);
        return true;
    }

    void emit_inc_deopt()         { emit({0x49, 0x83, 0x02, 0x01}); }
    void emit_inc_fast_skip()     { emit({0x49, 0x83, 0x42, 0x08, 0x01}); }
    void emit_inc_total_vec()     { emit({0x49, 0x83, 0x42, 0x10, 0x01}); }
    void emit_add_total_vec(uint8_t n) { emit({0x49, 0x83, 0x42, 0x10, n}); }

    struct FwdJmp { size_t disp_off; uint8_t prev_op; };

    FwdJmp emit_jcc_fwd(uint8_t cc2) {
        emit({0x0F, cc2});
        const size_t off = buf_.size();
        emit_i32(0);
        return {off, cc2};
    }

    FwdJmp emit_jmp_fwd() {
        b(0xE9);
        const size_t off = buf_.size();
        emit_i32(0);
        return {off, 0xE9};
    }

    void bind_fwd_list(std::initializer_list<FwdJmp> jmps) {
        for (uint32_t pad = 0; pad < 64u; ++pad) {
            const size_t target = buf_.size();
            bool clean = true;
            for (const auto& j : jmps) {
                if (j.disp_off == SIZE_MAX) continue;
                const int32_t disp = static_cast<int32_t>(target - (j.disp_off + 4u));
                if (!is_rel32_gadget_free(j.prev_op, disp)) { clean = false; break; }
            }
            if (clean) {
                for (const auto& j : jmps) {
                    if (j.disp_off == SIZE_MAX) continue;
                    const int32_t disp = static_cast<int32_t>(target - (j.disp_off + 4u));
                    std::memcpy(buf_.data() + j.disp_off, &disp, 4);
                }
                return;
            }
            b(0x90);
        }
        ok_ = false;
    }

    void bind_fwd(FwdJmp j) { bind_fwd_list({j}); }

    void emit_jcc_back(uint8_t cc2, size_t target) {
        for (uint32_t pad = 0; pad < 64u; ++pad) {
            const size_t end_off = buf_.size() + 6u;
            const int32_t disp = static_cast<int32_t>(target) - static_cast<int32_t>(end_off);
            if (is_rel32_gadget_free(cc2, disp)) {
                emit({0x0F, cc2});
                emit_i32(disp);
                return;
            }
            b(0x90);
        }
        ok_ = false;
    }

private:
    std::vector<uint8_t> buf_;
    bool ok_ = true;
};

namespace detail {

inline bool prog_needs_one(const OuroProgram& p) noexcept {
    for (uint32_t i = 0; i < p.num_insns; ++i) {
        const uint8_t op = p.insns[i].op;
        if (op == OP_CMP_GT || op == OP_CMP_EQ || op == OP_CMP_NE) return true;
    }
    return false;
}

inline bool prog_needs_shift_mask(const OuroProgram& p) noexcept {
    for (uint32_t i = 0; i < p.num_insns; ++i) {
        const uint8_t op = p.insns[i].op;
        if ((op == OP_SHL || op == OP_SHR) && p.insns[p.insns[i].src1].op != OP_CONST) return true;
    }
    return false;
}

inline void mark_reachable(const OuroProgram& p, uint32_t root, bool reach[OURO_MAX_INSNS]) noexcept {
    reach[root] = true;
    for (int i = static_cast<int>(root); i >= 0; --i) {
        if (!reach[i]) continue;
        const auto& ins = p.insns[i];
        switch (ins.op) {
            case OP_NOT: case OP_RET:
                reach[ins.src0] = true;
                break;
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: case OP_CMP_GT: case OP_CMP_EQ: case OP_CMP_NE:
                reach[ins.src0] = true;
                reach[ins.src1] = true;
                break;
            case OP_SELECT: case OP_TERNLOG:
                reach[ins.src0] = true;
                reach[ins.src1] = true;
                reach[ins.src2] = true;
                break;
            default: break;
        }
    }
}

struct HoistedConsts {
    int32_t vals[4]{};
    uint32_t regs[4]{28u, 29u, 30u, 31u};
    uint32_t count = 0;

    int find(int32_t v) const noexcept {
        if (v == 0) return 16;
        for (uint32_t i = 0; i < count; ++i) {
            if (vals[i] == v) return static_cast<int>(regs[i]);
        }
        return -1;
    }
};

inline bool hoist_program_consts(EvexEmitter& e, const OuroProgram& p, bool has_guards, HoistedConsts& hc) noexcept {
    hc.count = 0;
    if (has_guards) return true; // zmm24..zmm31 reserved for column guards
    // Note: zmm28..zmm31 are reserved for up to 4 hoisted non-zero constants.
    for (uint32_t i = 0; i < p.num_insns; ++i) {
        const auto& ins = p.insns[i];
        if (ins.op != OP_CONST || ins.imm == 0) continue;
        // Skip shift counts directly consumed as immediate OP_SHL/OP_SHR? Still safe to skip if only used as shift imm.
        bool only_shift_imm = true;
        bool used = false;
        for (uint32_t j = i + 1; j < p.num_insns; ++j) {
            const auto& u = p.insns[j];
            if (u.op == OP_RET && u.src0 == i) { used = true; only_shift_imm = false; }
            else if ((u.op == OP_SHL || u.op == OP_SHR) && u.src1 == i && u.src0 != i) { used = true; }
            else if (u.op == OP_NOT && u.src0 == i) { used = true; only_shift_imm = false; }
            else if ((u.op == OP_ADD || u.op == OP_SUB || u.op == OP_MUL || u.op == OP_AND ||
                      u.op == OP_OR || u.op == OP_XOR || u.op == OP_CMP_GT || u.op == OP_CMP_EQ ||
                      u.op == OP_CMP_NE || u.op == OP_SHL || u.op == OP_SHR) &&
                     (u.src0 == i || u.src1 == i)) { used = true; only_shift_imm = false; }
            else if ((u.op == OP_SELECT || u.op == OP_TERNLOG) &&
                     (u.src0 == i || u.src1 == i || u.src2 == i)) { used = true; only_shift_imm = false; }
        }
        if (!used || only_shift_imm) continue;
        if (hc.find(ins.imm) >= 0) continue;
        if (hc.count >= 4u) break;
        const uint32_t r = hc.regs[hc.count];
        if (!e.emit_blinded_broadcast(ins.imm, r)) return false;
        hc.vals[hc.count++] = ins.imm;
    }
    return true;
}

inline void emit_op_for_regs(
    EvexEmitter& e,
    const OuroProgram& p,
    uint32_t node_idx,
    uint32_t rd,
    uint32_t ra,
    uint32_t rb,
    uint32_t rc,
    uint8_t kcmp) noexcept {

    const auto& ins = p.insns[node_idx];
    switch (ins.op) {
        case OP_ADD: e.emit_vpaddd(rd, ra, rb); break;
        case OP_SUB: e.emit_vpsubd(rd, ra, rb); break;
        case OP_MUL: e.emit_vpmulld(rd, ra, rb); break;
        case OP_AND: e.emit_vpandd(rd, ra, rb); break;
        case OP_OR:  e.emit_vpord(rd, ra, rb); break;
        case OP_XOR: e.emit_vpxord(rd, ra, rb); break;
        case OP_NOT: e.emit_vpnotd(rd, ra); break;
        case OP_TERNLOG: {
            const uint8_t imm8 = static_cast<uint8_t>(static_cast<uint32_t>(ins.imm) & 0xFFu);
            if (rd != ra) e.emit_vmovdqa32(rd, ra);
            e.emit_vpternlogd(rd, rb, rc, imm8);
            break;
        }
        case OP_SHL:
            if (p.insns[ins.src1].op == OP_CONST) {
                e.emit_vpslld_imm(rd, ra, static_cast<uint8_t>(p.insns[ins.src1].imm & 31));
            } else {
                e.emit_vpandd(21u, rb, 20u); // zmm20 = 31 (hoisted)
                e.emit_vpsllvd(rd, ra, 21u);
            }
            break;
        case OP_SHR:
            if (p.insns[ins.src1].op == OP_CONST) {
                e.emit_vpsrld_imm(rd, ra, static_cast<uint8_t>(p.insns[ins.src1].imm & 31));
            } else {
                e.emit_vpandd(21u, rb, 20u);
                e.emit_vpsrlvd(rd, ra, 21u);
            }
            break;
        case OP_CMP_GT:
            e.emit_vpcmpd(kcmp, ra, rb, 6);
            e.emit_vmovdqa32(rd, 17, kcmp, 1);
            break;
        case OP_CMP_EQ:
            e.emit_vpcmpd(kcmp, ra, rb, 0);
            e.emit_vmovdqa32(rd, 17, kcmp, 1);
            break;
        case OP_CMP_NE:
            e.emit_vpcmpd(kcmp, ra, rb, 4);
            e.emit_vmovdqa32(rd, 17, kcmp, 1);
            break;
        case OP_SELECT:
            e.emit_vptestmd(kcmp, ra, ra);
            e.emit_vpblendmd(rd, kcmp, rc, rb); // cond ? rb : rc
            break;
        default:
            break;
    }
}

// Compute last-use indices for a reachable DAG subset.
inline void compute_last_uses(
    const OuroProgram& p,
    uint32_t target_node,
    const bool reach[OURO_MAX_INSNS],
    int last_use[OURO_MAX_INSNS]) noexcept {

    for (uint32_t i = 0; i < OURO_MAX_INSNS; ++i) last_use[i] = -1;
    for (uint32_t i = 0; i <= target_node; ++i) {
        if (!reach[i]) continue;
        const auto& ins = p.insns[i];
        auto touch = [&](uint32_t s) { if (static_cast<int>(i) > last_use[s]) last_use[s] = static_cast<int>(i); };
        switch (ins.op) {
            case OP_NOT: case OP_RET:
                touch(ins.src0); break;
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_CMP_GT: case OP_CMP_EQ: case OP_CMP_NE:
                touch(ins.src0); touch(ins.src1); break;
            case OP_SHL: case OP_SHR:
                touch(ins.src0);
                if (p.insns[ins.src1].op != OP_CONST) touch(ins.src1);
                break;
            case OP_SELECT: case OP_TERNLOG:
                touch(ins.src0); touch(ins.src1); touch(ins.src2); break;
            default: break;
        }
    }
}

// Compile a selected subset (16-lane) into EVEX AVX-512F using lazy OP_LOAD_FIELD sinking.
inline int emit_dag_subset(
    EvexEmitter& e,
    const OuroProgram& p,
    uint32_t target_node,
    bool masked_k2z,
    int preloaded_col_zmm[OURO_NUM_FIELDS],
    uint32_t pinned_mask,
    const HoistedConsts& hc,
    uint32_t& out_reg) noexcept {

    bool reach[OURO_MAX_INSNS] = {};
    mark_reachable(p, target_node, reach);
    int last_use[OURO_MAX_INSNS];
    compute_last_uses(p, target_node, reach, last_use);

    uint32_t busy = pinned_mask;
    int node_reg[OURO_MAX_INSNS];
    for (uint32_t i = 0; i < OURO_MAX_INSNS; ++i) node_reg[i] = -1;

    auto alloc_reg = [&]() -> int {
        for (uint32_t r = 0; r < 16u; ++r) {
            if ((busy & (1u << r)) == 0) { busy |= (1u << r); return static_cast<int>(r); }
        }
        return -1;
    };

    auto ensure_loaded = [&](uint32_t idx) -> int {
        if (node_reg[idx] >= 0) return node_reg[idx];
        const auto& ins = p.insns[idx];
        if (ins.op == OP_LOAD_FIELD) {
            const uint32_t col = static_cast<uint32_t>(ins.imm) & 7u;
            if (preloaded_col_zmm[col] >= 0) {
                node_reg[idx] = preloaded_col_zmm[col];
                return node_reg[idx];
            }
            const int r = alloc_reg();
            if (r < 0) return -1;
            e.emit_load_col_hoisted(static_cast<uint32_t>(r), col, masked_k2z, 0);
            node_reg[idx] = r;
            return r;
        }
        if (ins.op == OP_CONST) {
            const int h = hc.find(ins.imm);
            if (h >= 0) { node_reg[idx] = h; return h; }
            const int r = alloc_reg();
            if (r < 0) return -1;
            if (!e.emit_blinded_broadcast(ins.imm, static_cast<uint32_t>(r))) return -2;
            node_reg[idx] = r;
            return r;
        }
        return node_reg[idx];
    };

    auto free_if_dead = [&](uint32_t idx) {
        for (uint32_t j = 0; j < idx; ++j) {
            if (node_reg[j] >= 0 && last_use[j] == static_cast<int>(idx)) {
                const uint32_t r = static_cast<uint32_t>(node_reg[j]);
                if (r < 16u && (pinned_mask & (1u << r)) == 0) busy &= ~(1u << r);
            }
        }
    };

    for (uint32_t i = 0; i <= target_node; ++i) {
        if (!reach[i]) continue;
        const auto& ins = p.insns[i];
        if (ins.op == OP_LOAD_FIELD || ins.op == OP_CONST || ins.op == OP_NOP) continue;
        if (ins.op == OP_RET) {
            const int rv = ensure_loaded(ins.src0);
            if (rv < 0) return (rv == -2) ? OURO_ERR_RNG_FAIL : OURO_ERR_TOO_LARGE_CODE;
            out_reg = static_cast<uint32_t>(rv);
            return OURO_OK;
        }

        const int ia = ensure_loaded(ins.src0);
        if (ia < 0) return (ia == -2) ? OURO_ERR_RNG_FAIL : OURO_ERR_TOO_LARGE_CODE;
        int ib = 0, ic = 0;
        if (ins.op != OP_NOT && !((ins.op == OP_SHL || ins.op == OP_SHR) && p.insns[ins.src1].op == OP_CONST)) {
            ib = ensure_loaded(ins.src1);
            if (ib < 0) return (ib == -2) ? OURO_ERR_RNG_FAIL : OURO_ERR_TOO_LARGE_CODE;
        }
        if (ins.op == OP_SELECT || ins.op == OP_TERNLOG) {
            ic = ensure_loaded(ins.src2);
            if (ic < 0) return (ic == -2) ? OURO_ERR_RNG_FAIL : OURO_ERR_TOO_LARGE_CODE;
        }

        const uint32_t ra = static_cast<uint32_t>(ia);
        const uint32_t rb = static_cast<uint32_t>(ib);
        const uint32_t rc = static_cast<uint32_t>(ic);

        int dst = -1;
        if (ins.op == OP_TERNLOG) {
            // Safe in-place reuse ONLY when src0 dies at i and is not pinned and not equal to src1/src2
            if (ra < 16u && last_use[ins.src0] == static_cast<int>(i) && (pinned_mask & (1u << ra)) == 0) {
                dst = static_cast<int>(ra);
            }
        } else if (ins.op == OP_NOT) {
            if (ra < 16u && last_use[ins.src0] == static_cast<int>(i) && (pinned_mask & (1u << ra)) == 0) {
                dst = static_cast<int>(ra);
            }
        } else if (ins.op != OP_SELECT) {
            if (ra < 16u && last_use[ins.src0] == static_cast<int>(i) && (pinned_mask & (1u << ra)) == 0) {
                dst = static_cast<int>(ra);
            } else if (rb < 16u && last_use[ins.src1] == static_cast<int>(i) && (pinned_mask & (1u << rb)) == 0 &&
                       ins.op != OP_SUB && ins.op != OP_SHL && ins.op != OP_SHR && ins.op != OP_CMP_GT) {
                dst = static_cast<int>(rb);
            }
        }
        if (dst < 0) dst = alloc_reg();
        if (dst < 0) return OURO_ERR_TOO_LARGE_CODE;
        const uint32_t rd = static_cast<uint32_t>(dst);

        // If reusing rb for commutative binary op, pass (rb, ra) instead of (ra, rb)
        if (ins.op != OP_TERNLOG && ins.op != OP_SELECT && ins.op != OP_NOT && rd == rb && rd != ra) {
            emit_op_for_regs(e, p, i, rd, rb, ra, rc, 3);
        } else {
            emit_op_for_regs(e, p, i, rd, ra, rb, rc, 3);
        }
        node_reg[i] = dst;
        free_if_dead(i);
        if (last_use[i] > static_cast<int>(i)) busy |= (1u << rd);
    }

    out_reg = static_cast<uint32_t>(node_reg[target_node]);
    return e.ok() ? OURO_OK : OURO_ERR_TOO_LARGE_CODE;
}

// 2x Unrolled 32-Lane Dual-Accumulator Lockstep Emitter.
// Interleaves group A (zmm0..zmm7 + overflow zmm23..25, disp=0B) and
// group B (zmm8..zmm15 + overflow zmm26..27, disp=+64B) node-by-node for max ILP.
inline int emit_dag_dual_unroll(
    EvexEmitter& e,
    const OuroProgram& p,
    const HoistedConsts& hc,
    uint32_t& out_reg_a,
    uint32_t& out_reg_b) noexcept {

    const uint32_t target_node = p.num_insns - 1;
    bool reach[OURO_MAX_INSNS] = {};
    mark_reachable(p, target_node, reach);
    int last_use[OURO_MAX_INSNS];
    compute_last_uses(p, target_node, reach, last_use);

    static constexpr uint32_t BANK_A[] = {0, 1, 2, 3, 4, 5, 6, 7, 23, 24, 25};
    static constexpr uint32_t BANK_B[] = {8, 9, 10, 11, 12, 13, 14, 15, 26, 27};
    static constexpr size_t NA = sizeof(BANK_A) / sizeof(BANK_A[0]);
    static constexpr size_t NB = sizeof(BANK_B) / sizeof(BANK_B[0]);

    uint64_t busy_a = 0, busy_b = 0;
    int reg_a[OURO_MAX_INSNS], reg_b[OURO_MAX_INSNS];
    for (uint32_t i = 0; i < OURO_MAX_INSNS; ++i) { reg_a[i] = -1; reg_b[i] = -1; }

    auto in_bank = [](uint32_t r, const uint32_t* bank, size_t len) -> bool {
        for (size_t k = 0; k < len; ++k) if (bank[k] == r) return true;
        return false;
    };

    auto alloc_bank = [](uint64_t& busy, const uint32_t* bank, size_t len) -> int {
        for (size_t k = 0; k < len; ++k) {
            const uint32_t r = bank[k];
            if ((busy & (1ULL << r)) == 0) { busy |= (1ULL << r); return static_cast<int>(r); }
        }
        return -1;
    };

    auto ensure_loaded_dual = [&](uint32_t idx) -> int {
        if (reg_a[idx] >= 0 && reg_b[idx] >= 0) return OURO_OK;
        const auto& ins = p.insns[idx];
        if (ins.op == OP_LOAD_FIELD) {
            const uint32_t col = static_cast<uint32_t>(ins.imm) & 7u;
            const int ra = alloc_bank(busy_a, BANK_A, NA);
            const int rb = alloc_bank(busy_b, BANK_B, NB);
            if (ra < 0 || rb < 0) return OURO_ERR_TOO_LARGE_CODE;
            // Interleaved A/B loads!
            e.emit_load_col_hoisted(static_cast<uint32_t>(ra), col, false, 0);
            e.emit_load_col_hoisted(static_cast<uint32_t>(rb), col, false, 1);
            reg_a[idx] = ra;
            reg_b[idx] = rb;
            return OURO_OK;
        }
        if (ins.op == OP_CONST) {
            const int h = hc.find(ins.imm);
            if (h >= 0) { reg_a[idx] = h; reg_b[idx] = h; return OURO_OK; }
            return OURO_ERR_TOO_LARGE_CODE; // trigger graceful 16-lane fallback if >4 constants
        }
        return OURO_OK;
    };

    auto free_if_dead = [&](uint32_t idx) {
        for (uint32_t j = 0; j < idx; ++j) {
            if (last_use[j] == static_cast<int>(idx)) {
                if (reg_a[j] >= 0 && in_bank(static_cast<uint32_t>(reg_a[j]), BANK_A, NA)) {
                    busy_a &= ~(1ULL << static_cast<uint32_t>(reg_a[j]));
                }
                if (reg_b[j] >= 0 && in_bank(static_cast<uint32_t>(reg_b[j]), BANK_B, NB)) {
                    busy_b &= ~(1ULL << static_cast<uint32_t>(reg_b[j]));
                }
            }
        }
    };

    for (uint32_t i = 0; i <= target_node; ++i) {
        if (!reach[i]) continue;
        const auto& ins = p.insns[i];
        if (ins.op == OP_LOAD_FIELD || ins.op == OP_CONST || ins.op == OP_NOP) continue;
        if (ins.op == OP_RET) {
            const int rc = ensure_loaded_dual(ins.src0);
            if (rc != OURO_OK) return rc;
            out_reg_a = static_cast<uint32_t>(reg_a[ins.src0]);
            out_reg_b = static_cast<uint32_t>(reg_b[ins.src0]);
            return e.ok() ? OURO_OK : OURO_ERR_TOO_LARGE_CODE;
        }

        int rc = ensure_loaded_dual(ins.src0);
        if (rc != OURO_OK) return rc;
        if (ins.op != OP_NOT && !((ins.op == OP_SHL || ins.op == OP_SHR) && p.insns[ins.src1].op == OP_CONST)) {
            rc = ensure_loaded_dual(ins.src1);
            if (rc != OURO_OK) return rc;
        }
        if (ins.op == OP_SELECT || ins.op == OP_TERNLOG) {
            rc = ensure_loaded_dual(ins.src2);
            if (rc != OURO_OK) return rc;
        }

        const uint32_t a0 = static_cast<uint32_t>(reg_a[ins.src0]);
        const uint32_t a1 = static_cast<uint32_t>(reg_a[ins.src1] >= 0 ? reg_a[ins.src1] : 0);
        const uint32_t a2 = static_cast<uint32_t>(reg_a[ins.src2] >= 0 ? reg_a[ins.src2] : 0);
        const uint32_t b0 = static_cast<uint32_t>(reg_b[ins.src0]);
        const uint32_t b1 = static_cast<uint32_t>(reg_b[ins.src1] >= 0 ? reg_b[ins.src1] : 0);
        const uint32_t b2 = static_cast<uint32_t>(reg_b[ins.src2] >= 0 ? reg_b[ins.src2] : 0);

        auto pick_dst = [&](uint64_t& busy, const uint32_t* bank, size_t blen,
                            uint32_t r0, uint32_t r1, bool& swapped) -> int {
            swapped = false;
            const bool dead0 = (last_use[ins.src0] == static_cast<int>(i)) && in_bank(r0, bank, blen);
            const bool dead1 = (ins.op != OP_NOT && ins.op != OP_TERNLOG && ins.op != OP_SELECT &&
                                ins.op != OP_SUB && ins.op != OP_SHL && ins.op != OP_SHR && ins.op != OP_CMP_GT &&
                                last_use[ins.src1] == static_cast<int>(i)) && in_bank(r1, bank, blen);
            if (ins.op != OP_SELECT && dead0) return static_cast<int>(r0);
            if (dead1) { swapped = true; return static_cast<int>(r1); }
            return alloc_bank(busy, bank, blen);
        };

        bool swap_a = false, swap_b = false;
        const int da = pick_dst(busy_a, BANK_A, NA, a0, a1, swap_a);
        const int db = pick_dst(busy_b, BANK_B, NB, b0, b1, swap_b);
        if (da < 0 || db < 0) return OURO_ERR_TOO_LARGE_CODE;

        // Lockstep interleaved emission: A then B!
        if (swap_a) emit_op_for_regs(e, p, i, static_cast<uint32_t>(da), a1, a0, a2, 3);
        else        emit_op_for_regs(e, p, i, static_cast<uint32_t>(da), a0, a1, a2, 3);

        if (swap_b) emit_op_for_regs(e, p, i, static_cast<uint32_t>(db), b1, b0, b2, 4);
        else        emit_op_for_regs(e, p, i, static_cast<uint32_t>(db), b0, b1, b2, 4);

        reg_a[i] = da;
        reg_b[i] = db;
        free_if_dead(i);
        if (last_use[i] > static_cast<int>(i)) {
            busy_a |= (1ULL << static_cast<uint32_t>(da));
            busy_b |= (1ULL << static_cast<uint32_t>(db));
        }
    }

    return OURO_ERR_INVALID_DAG;
}

} // namespace detail

inline int compile_program_avx512(
    const OuroProgram& orig_prog,
    const EvoPlan* evo_plan,
    EvexEmitter& e,
    bool enable_unroll_2x = true) noexcept {

    if (ouro_verify_program(&orig_prog) != OURO_OK) return OURO_ERR_INVALID_DAG;
    const bool use_evo = evo_plan && evo_plan->tier == OURO_TIER_EVO_SPEC && evo_plan->flags != 0;
    if (use_evo && ouro_verify_evo_plan(&orig_prog, evo_plan) != OURO_OK) {
        return OURO_ERR_UNVERIFIED;
    }

    const OuroProgram& opt_prog = use_evo ? evo_plan->opt_prog : orig_prog;
    const bool has_sparse = use_evo && ((evo_plan->flags & OURO_EVO_FLAG_SPARSE_SKIP) != 0);
    const bool has_guards = use_evo && ((evo_plan->flags & OURO_EVO_FLAG_CONST_COLS) != 0) && (evo_plan->guard_col_mask != 0);
    const bool is_guardless = !has_sparse && !has_guards;

    // Callee-saved GPR prologue (6 pushes = 48B + 8B ret = 56B; sub rsp,8 -> 16B aligned)
    e.emit({0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57});
    e.emit({0x48, 0x83, 0xEC, 0x08});
    e.emit({0x49, 0x89, 0xF2});       // mov r10, rsi (stats*)
    e.emit({0x48, 0x8B, 0x77, 0x48}); // mov rsi, [rdi+72] (len)
    e.emit({0x4C, 0x8B, 0x5F, 0x40}); // mov r11, [rdi+64] (out*)
    e.emit({0x4D, 0x31, 0xC9});       // xor r9, r9 (idx = 0)
    e.emit({0x48, 0x85, 0xF6});       // test rsi, rsi
    const auto j_zero = e.emit_jcc_fwd(0x84); // jz .done

    // Hoist ONLY live column base pointers into callee-saved/free GPRs before the loop
    const uint32_t hoist_mask = (is_guardless ? opt_prog.live_col_mask :
        (orig_prog.live_col_mask | opt_prog.live_col_mask | evo_plan->guard_col_mask | evo_plan->sparse_pred_col_mask));
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
        if ((hoist_mask & (1u << c)) != 0) e.emit_hoist_col_ptr(c);
    }

    // Hoist invariant constants (0 in zmm16, 1 in zmm17, 31 in zmm20, up to 4 non-zero in zmm28..31)
    e.emit_vpxord(16, 16, 16);
    if (detail::prog_needs_one(orig_prog) || detail::prog_needs_one(opt_prog)) {
        if (!e.emit_blinded_broadcast(1, 17)) return OURO_ERR_RNG_FAIL;
    }
    if (detail::prog_needs_shift_mask(orig_prog) || detail::prog_needs_shift_mask(opt_prog)) {
        if (!e.emit_blinded_broadcast(31, 20)) return OURO_ERR_RNG_FAIL;
    }

    detail::HoistedConsts hc{};
    if (!detail::hoist_program_consts(e, opt_prog, has_guards, hc)) return OURO_ERR_RNG_FAIL;

    if (has_guards) {
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
            if ((evo_plan->guard_col_mask & (1u << c)) != 0) {
                if (!e.emit_blinded_broadcast(evo_plan->guard_vals[c], 24u + c)) {
                    return OURO_ERR_RNG_FAIL;
                }
            }
        }
    }

    if (is_guardless && enable_unroll_2x) {
        // Test whether 2x unrolled dual-accumulator body fits in register banks
        EvexEmitter probe;
        uint32_t pa = 0, pb = 0;
        const int prc = detail::emit_dag_dual_unroll(probe, opt_prog, hc, pa, pb);
        if (prc == OURO_OK && probe.ok()) {
            // Precompute 32-lane aligned bound: rcx = rsi & ~31
            e.emit({0x48, 0x89, 0xF1});             // mov rcx, rsi
            e.emit({0x48, 0x83, 0xE1, 0xE0});       // and rcx, -32
            e.emit({0x48, 0x85, 0xC9});             // test rcx, rcx
            const auto j_skip32 = e.emit_jcc_fwd(0x84); // jz .check16

            const size_t loop32_top = e.size();
            uint32_t ra = 0, rb = 0;
            const int drc = detail::emit_dag_dual_unroll(e, opt_prog, hc, ra, rb);
            if (drc != OURO_OK) return drc;
            e.emit_store_out(ra, false, 0);
            e.emit_store_out(rb, false, 1);
            e.emit({0x49, 0x83, 0xC1, 0x20});       // add r9, 32
            e.emit({0x49, 0x39, 0xC9});             // cmp r9, rcx
            e.emit_jcc_back(0x82, loop32_top);      // jb .loop32

            // 16-lane single-vector cleanup if rsi - r9 >= 16
            e.bind_fwd(j_skip32);
            e.emit({0x49, 0x8D, 0x41, 0x10});       // lea rax, [r9+16]
            e.emit({0x48, 0x39, 0xF0});             // cmp rax, rsi
            const auto j_tail_u = e.emit_jcc_fwd(0x87); // ja .tail
            int pre16[OURO_NUM_FIELDS];
            for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) pre16[c] = -1;
            uint32_t r16 = 0;
            const int rc16 = detail::emit_dag_subset(e, opt_prog, opt_prog.num_insns - 1, false, pre16, 0, hc, r16);
            if (rc16 != OURO_OK) return rc16;
            e.emit_store_out(r16, false, 0);
            e.emit({0x49, 0x83, 0xC1, 0x10});       // add r9, 16

            // k2 masked tail (1..15)
            e.bind_fwd(j_tail_u);
            e.emit({0x49, 0x39, 0xF1});             // cmp r9, rsi
            const auto j_done_u = e.emit_jcc_fwd(0x83); // jae .done
            e.emit({0x48, 0x89, 0xF1});             // mov rcx, rsi
            e.emit({0x4C, 0x29, 0xC9});             // sub rcx, r9
            e.emit({0xB8, 0x01, 0x00, 0x00, 0x00});
            e.emit({0xD3, 0xE0});                   // shl eax, cl
            e.emit({0x83, 0xE8, 0x01});             // sub eax, 1
            e.emit({0xC5, 0xF8, 0x92, 0xD0});       // kmovw k2, eax
            int tpre[OURO_NUM_FIELDS];
            for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) tpre[c] = -1;
            uint32_t treg = 0;
            const int trc = detail::emit_dag_subset(e, opt_prog, opt_prog.num_insns - 1, true, tpre, 0, hc, treg);
            if (trc != OURO_OK) return trc;
            e.emit_store_out(treg, true, 0);

            e.bind_fwd_list({j_zero, j_done_u});
            // Exact epilogue total_vecs += (rsi + 15) >> 4 (0 memory RMWs in hot loop!)
            e.emit({0x48, 0x8D, 0x46, 0x0F});       // lea rax, [rsi+15]
            e.emit({0x48, 0xC1, 0xE8, 0x04});       // shr rax, 4
            e.emit({0x49, 0x01, 0x42, 0x10});       // add [r10+16], rax
            e.emit({0xC5, 0xF8, 0x77});             // vzeroupper
            e.emit({0x48, 0x83, 0xC4, 0x08});
            e.emit({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3});
            return e.ok() ? OURO_OK : OURO_ERR_TOO_LARGE_CODE;
        }
    }

    // 16-lane path (Tier-2 guarded / sparse-skip kernels, or unroll fallback)
    e.emit({0x48, 0x83, 0xFE, 0x10}); // cmp rsi, 16
    const auto j_tail = e.emit_jcc_fwd(0x82); // jb .tail

    const size_t loop_top = e.size();
    int preloaded[OURO_NUM_FIELDS];
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) preloaded[c] = -1;
    uint32_t pinned_mask = 0;

    EvexEmitter::FwdJmp j_fast_done{SIZE_MAX, 0};
    bool emitted_sparse = false;

    if (has_sparse && opt_prog.num_insns >= 2) {
        const uint32_t root_id = opt_prog.insns[opt_prog.num_insns - 1].src0;
        const auto& root_ins = opt_prog.insns[root_id];
        if (root_ins.op == OP_SELECT && opt_prog.insns[root_ins.src2].op == OP_CONST && opt_prog.insns[root_ins.src2].imm == 0) {
            emitted_sparse = true;
            uint32_t cond_reg = 0;
            uint32_t r_pin = 0;
            for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
                if ((evo_plan->sparse_pred_col_mask & (1u << c)) != 0 && preloaded[c] < 0) {
                    const uint32_t r = r_pin++;
                    e.emit_load_col_hoisted(r, c, false, 0);
                    preloaded[c] = static_cast<int>(r);
                    pinned_mask |= (1u << r);
                }
            }
            int rc = detail::emit_dag_subset(e, opt_prog, root_ins.src0, false, preloaded, pinned_mask, hc, cond_reg);
            if (rc != OURO_OK) return rc;
            e.emit_vptestmd(1, cond_reg, cond_reg);
            e.emit({0xC5, 0xF8, 0x98, 0xC9}); // kortestw k1, k1
            const auto j_active = e.emit_jcc_fwd(0x85); // jnz .active
            e.emit_store_out(16, false, 0);
            e.emit_inc_fast_skip();
            j_fast_done = e.emit_jmp_fwd();
            e.bind_fwd(j_active);
            if (!has_guards) {
                e.emit_inc_deopt();
                uint32_t res_reg = 0;
                rc = detail::emit_dag_subset(e, orig_prog, orig_prog.num_insns - 1, false, preloaded, pinned_mask, hc, res_reg);
                if (rc != OURO_OK) return rc;
                e.emit_store_out(res_reg, false, 0);
            }
        }
    }

    if (has_guards) {
        uint32_t next_pin = 0;
        for (uint32_t b = 0; b < 16u; ++b) {
            if ((pinned_mask & (1u << b)) == 0) { next_pin = b; break; }
        }
        bool first_guard = true;
        for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) {
            if ((evo_plan->guard_col_mask & (1u << c)) == 0) continue;
            if (preloaded[c] < 0) {
                while (next_pin < 16u && (pinned_mask & (1u << next_pin)) != 0) ++next_pin;
                if (next_pin >= 16u) return OURO_ERR_TOO_LARGE_CODE;
                e.emit_load_col_hoisted(next_pin, c, false, 0);
                preloaded[c] = static_cast<int>(next_pin);
                pinned_mask |= (1u << next_pin);
            }
            if (first_guard) {
                e.emit_vpcmpeqd_k(4, static_cast<uint32_t>(preloaded[c]), 24u + c);
                first_guard = false;
            } else {
                e.emit_vpcmpeqd_k(5, static_cast<uint32_t>(preloaded[c]), 24u + c);
                e.emit({0xC5, 0xDC, 0x41, 0xE5}); // kandw k4, k4, k5
            }
        }
        e.emit({0xC5, 0xF8, 0x93, 0xC4});       // kmovw eax, k4
        e.emit({0x3D, 0xFF, 0xFF, 0x00, 0x00}); // cmp eax, 0xFFFF
        const auto j_deopt = e.emit_jcc_fwd(0x85); // jne .deopt

        uint32_t fast_reg = 0;
        int rc = detail::emit_dag_subset(e, opt_prog, opt_prog.num_insns - 1, false, preloaded, pinned_mask, hc, fast_reg);
        if (rc != OURO_OK) return rc;
        e.emit_store_out(fast_reg, false, 0);
        if (opt_prog.num_insns == 2 && opt_prog.insns[0].op == OP_CONST && opt_prog.insns[0].imm == 0) {
            e.emit_inc_fast_skip();
        }
        const auto j_spec_done = e.emit_jmp_fwd();

        e.bind_fwd(j_deopt);
        e.emit_inc_deopt();
        uint32_t deopt_reg = 0;
        rc = detail::emit_dag_subset(e, orig_prog, orig_prog.num_insns - 1, false, preloaded, pinned_mask, hc, deopt_reg);
        if (rc != OURO_OK) return rc;
        e.emit_store_out(deopt_reg, false, 0);
        e.bind_fwd(j_spec_done);
    } else if (!emitted_sparse) {
        uint32_t res_reg = 0;
        const int rc = detail::emit_dag_subset(e, opt_prog, opt_prog.num_insns - 1, false, preloaded, 0, hc, res_reg);
        if (rc != OURO_OK) return rc;
        e.emit_store_out(res_reg, false, 0);
    }

    if (emitted_sparse) e.bind_fwd(j_fast_done);
    e.emit({0x49, 0x83, 0xC1, 0x10}); // add r9, 16
    e.emit({0x49, 0x8D, 0x41, 0x10}); // lea rax, [r9+16]
    e.emit({0x48, 0x39, 0xF0});       // cmp rax, rsi
    e.emit_jcc_back(0x86, loop_top);

    e.bind_fwd(j_tail);
    e.emit({0x49, 0x39, 0xF1});       // cmp r9, rsi
    const auto j_done_tail = e.emit_jcc_fwd(0x83);
    e.emit({0x48, 0x89, 0xF1});       // mov rcx, rsi
    e.emit({0x4C, 0x29, 0xC9});       // sub rcx, r9
    e.emit({0xB8, 0x01, 0x00, 0x00, 0x00});
    e.emit({0xD3, 0xE0});             // shl eax, cl
    e.emit({0x83, 0xE8, 0x01});       // sub eax, 1
    e.emit({0xC5, 0xF8, 0x92, 0xD0}); // kmovw k2, eax

    const OuroProgram& tail_prog = is_guardless ? opt_prog : orig_prog;
    int tail_pre[OURO_NUM_FIELDS];
    for (uint32_t c = 0; c < OURO_NUM_FIELDS; ++c) tail_pre[c] = -1;
    uint32_t tail_reg = 0;
    const int trc = detail::emit_dag_subset(e, tail_prog, tail_prog.num_insns - 1, true, tail_pre, 0, hc, tail_reg);
    if (trc != OURO_OK) return trc;
    e.emit_store_out(tail_reg, true, 0);

    e.bind_fwd_list({j_zero, j_done_tail});
    e.emit({0x48, 0x8D, 0x46, 0x0F}); // lea rax, [rsi+15]
    e.emit({0x48, 0xC1, 0xE8, 0x04}); // shr rax, 4
    e.emit({0x49, 0x01, 0x42, 0x10}); // add [r10+16], rax
    e.emit({0xC5, 0xF8, 0x77});       // vzeroupper
    e.emit({0x48, 0x83, 0xC4, 0x08});
    e.emit({0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3});
    return e.ok() ? OURO_OK : OURO_ERR_TOO_LARGE_CODE;
}

class EvoEngine3 {
public:
    EvoEngine3() noexcept = default;

    int init(const OuroProgram& base_prog, bool enable_unroll_2x = true) noexcept {
        if (ouro_verify_program(&base_prog) != OURO_OK) return OURO_ERR_INVALID_DAG;
        base_prog_ = base_prog;
        unroll_2x_ = enable_unroll_2x;
        has_avx512_ = cpu_has_avx512f();
        if (!has_avx512_) {
            backend_ = OURO_BACKEND_SCALAR;
            return OURO_OK;
        }
        const int rc = cache_.init();
        if (rc != OURO_OK) return rc;
        backend_ = OURO_BACKEND_AVX512;
        EvexEmitter e;
        const int crc = compile_program_avx512(base_prog_, nullptr, e, unroll_2x_);
        if (crc != OURO_OK) return crc;
        const int wrc = cache_.write_slot(0, e.data(), e.size());
        if (wrc != OURO_OK) return wrc;
        active_slot_.store(0, std::memory_order_release);
        tier1_code_.assign(e.data(), e.data() + e.size());
        return OURO_OK;
    }

    int compile_and_swap(const EvoPlan& plan, uint32_t active_readers = 1,
                         uint64_t* out_compile_ns = nullptr,
                         uint64_t* out_swap_ns = nullptr,
                         std::vector<uint8_t>* out_dump = nullptr) noexcept {
        if (ouro_verify_evo_plan(&base_prog_, &plan) != OURO_OK) return OURO_ERR_UNVERIFIED;
        if (!has_avx512_) {
            active_plan_ = plan;
            return OURO_OK;
        }
        const uint64_t t0 = now_ns();
        EvexEmitter e;
        const EvoPlan* ptr = (plan.tier == OURO_TIER_EVO_SPEC && plan.flags != 0) ? &plan : nullptr;
        const int crc = compile_program_avx512(base_prog_, ptr, e, unroll_2x_);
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
        if (out_compile_ns) *out_compile_ns = t1 - t0;
        if (out_swap_ns) *out_swap_ns = t2 - t1;
        if (out_dump) out_dump->assign(e.data(), e.data() + e.size());
        return OURO_OK;
    }

    int swap_tier1(uint32_t active_readers = 1, uint64_t* out_swap_ns = nullptr) noexcept {
        if (!has_avx512_) return OURO_OK;
        const uint64_t t0 = now_ns();
        EvexEmitter e;
        const int crc = compile_program_avx512(base_prog_, nullptr, e, unroll_2x_);
        if (crc != OURO_OK) return crc;
        const uint32_t next_slot = (active_slot_.load(std::memory_order_relaxed) + 1u) % OURO_NUM_SLOTS;
        const int wrc = cache_.write_slot(next_slot, e.data(), e.size());
        if (wrc != OURO_OK) return wrc;
        const uint64_t new_epoch = qsbr_.active_epoch() + 1u;
        active_slot_.store(next_slot, std::memory_order_release);
        qsbr_.publish_and_wait(new_epoch, active_readers);
        const uint64_t t1 = now_ns();
        if (out_swap_ns) *out_swap_ns = t1 - t0;
        return OURO_OK;
    }

    OURO_NO_SAN_FN void run(const OuroSoABatch* batch, OuroEvoStats* stats, uint32_t reader_id = 0) const noexcept {
        if (!has_avx512_) {
            run_scalar_dag(&base_prog_, batch, stats);
            return;
        }
        qsbr_.reader_enter(reader_id);
        const uint32_t slot = active_slot_.load(std::memory_order_acquire);
        cache_.fn_ptr(slot)(batch, stats);
        qsbr_.reader_exit(reader_id);
    }

    uint32_t backend() const noexcept { return backend_; }
    uint32_t seals() const noexcept { return cache_.seals(); }
    const std::vector<uint8_t>& tier1_code() const noexcept { return tier1_code_; }

    static uint64_t now_ns() noexcept {
        struct timespec ts{};
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }

private:
    OuroProgram base_prog_{};
    bool has_avx512_ = false;
    bool unroll_2x_ = true;
    uint32_t backend_ = OURO_BACKEND_SCALAR;
    DualMappedCache cache_{};
    mutable QsbrRegistry qsbr_{};
    std::atomic<uint32_t> active_slot_{0};
    EvoPlan active_plan_{};
    std::vector<uint8_t> tier1_code_{};
};

} // namespace ouro::evo3

#endif // OUROBOROS_EVO3_JIT_HPP
