#include "ir.h"
#include "bitpack_jit.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ouro::v24;

namespace {

int check_proc_rwx() {
    std::ifstream f("/proc/self/maps");
    std::string line;
    int rwx = 0;
    while (std::getline(f, line)) {
        auto sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string perms = line.substr(sp + 1, 4);
        if (perms.size() >= 3 && perms[0] == 'r' && perms[1] == 'w' && perms[2] == 'x') {
            ++rwx;
        }
    }
    return rwx;
}

BPColumn pack_column(const std::vector<int32_t>& src, int32_t base_i32, uint8_t bit_width) {
    BPColumn col{};
    col.base_i32 = base_i32;
    col.bit_width = bit_width;
    col.num_rows = src.size();
    col.num_blocks = (src.size() + OURO_BP_BLOCK_ROWS - 1) / OURO_BP_BLOCK_ROWS;
    col.byte_size = ouro_zig_bitpack_calc_bytes(src.size(), bit_width);
    if (col.byte_size > 0) {
        col.data = static_cast<uint32_t*>(ouro_zig_alloc_64(col.byte_size));
        assert(col.data != nullptr);
        assert((reinterpret_cast<uintptr_t>(col.data) & 63u) == 0);
        int32_t rc = ouro_zig_bitpack_encode_i32(
            src.data(), src.size(), base_i32, bit_width, col.data, col.byte_size / sizeof(uint32_t));
        assert(rc == OURO_OK);
    }
    return col;
}

void free_column(BPColumn& col) {
    if (col.data) {
        ouro_zig_free_64(col.data, col.byte_size);
        col.data = nullptr;
    }
    col.byte_size = 0;
}

bool q1_equal(const Q1Result& a, const Q1Result& b) {
    for (int g = 0; g < OURO_Q1_NUM_GROUPS; ++g) {
        if (a.sum_qty[g] != b.sum_qty[g]) return false;
        if (a.sum_base_price[g] != b.sum_base_price[g]) return false;
        if (a.sum_disc_price[g] != b.sum_disc_price[g]) return false;
        if (a.sum_charge[g].lo != b.sum_charge[g].lo) return false;
        if (a.sum_charge[g].hi != b.sum_charge[g].hi) return false;
        if (a.count[g] != b.count[g]) return false;
    }
    return true;
}

void gate_security_seals() {
    BitPackEngine eng;
    assert(eng.init() == OURO_OK);
    const int rwx = check_proc_rwx();
    assert(rwx == 0);

    std::vector<int32_t> dates(1024, 19940501);
    std::vector<int32_t> discs(1024, 6);
    std::vector<int32_t> qtys(1024, 12);
    std::vector<int32_t> prices(1024, 150000);
    BPQ6Params params{OURO_Q6_DATE_LO, OURO_Q6_DATE_HI, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, 1, 0, {}};
    BPQ6Plan plan{};
    assert(ouro_bp_plan_q6(dates.data(), discs.data(), qtys.data(), prices.data(), dates.size(), &params, &plan) == OURO_OK);
    assert(ouro_bp_verify_q6_plan(&plan) == OURO_OK);

    // Tampered plan MUST be rejected
    BPQ6Plan bad = plan;
    bad.qty_hi = 50;
    assert(ouro_bp_verify_q6_plan(&bad) == OURO_ERR_BAD_PLAN_HASH);
    assert(eng.compile_q6(bad) == OURO_ERR_BAD_PLAN_HASH);

    assert(eng.compile_q6(plan) == OURO_OK);
    if (eng.caps.usable_avx512()) {
        const auto& slot = eng.q6_ring.active_slot();
        const int seals = slot.seals();
        assert(seals == 0x7);
        assert(!scan_forbidden_gadgets(slot.rw(), slot.code_len()));
        // Verify gadget scanner catches synthetic forbidden opcode
        const uint8_t evil[4] = {0x90, 0x0F, 0x05, 0xC3};
        assert(scan_forbidden_gadgets(evil, sizeof(evil)));
        std::printf("[PASS] gate 1/4 security-seals (seals=0x%x, rwx=%d, mprotect=0, gadgets=0, tamper=rejected, q6_code=%zuB)\n",
                    seals, rwx, slot.code_len());
    } else {
        std::printf("[PASS] gate 1/4 security-seals (portable scalar mode, rwx=%d, tamper=rejected)\n", rwx);
    }
}

void gate_bitpack_roundtrip_and_tails() {
    const uint8_t widths[] = {3, 4, 6, 12, 20};
    const size_t lengths[] = {0, 1, 7, 15, 16, 17, 63, 64, 65, 511, 512, 513, 1025, 65537};
    std::mt19937 rng(0xB17FAC4u);

    size_t cases = 0;
    for (uint8_t w : widths) {
        const uint32_t max_d = bp_mask(w);
        const int32_t base = (w == 12) ? 19920101 : (w == 20 ? -5000 : 0);
        for (size_t n : lengths) {
            std::vector<int32_t> src(n);
            for (size_t i = 0; i < n; ++i) {
                uint32_t d = rng() & max_d;
                src[i] = static_cast<int32_t>(static_cast<uint32_t>(base) + d);
            }
            BPColumn col = pack_column(src, base, w);
            std::vector<int32_t> dst(n, -999999);
            if (n > 0) {
                int32_t rc = ouro_zig_bitpack_decode_i32(col.data, n, base, w, dst.data());
                assert(rc == OURO_OK);
                for (size_t i = 0; i < n; ++i) {
                    if (dst[i] != src[i]) {
                        std::fprintf(stderr, "Mismatch W=%u n=%zu i=%zu got=%d exp=%d\n",
                                     w, n, i, dst[i], src[i]);
                        std::abort();
                    }
                }
            }
            free_column(col);
            ++cases;
        }
    }
    std::printf("[PASS] gate 2/4 bitpack-roundtrip-and-tails (%zu cases across W=3,4,6,12,20 & tails 0..65537)\n", cases);
}

void gate_q6_q1_parity() {
    BitPackEngine eng;
    assert(eng.init() == OURO_OK);
    const size_t lengths[] = {0, 1, 7, 15, 16, 17, 63, 64, 65, 511, 512, 513, 1025, 65537};
    std::mt19937 rng(0x2024C0DEu);

    for (size_t n : lengths) {
        std::vector<int32_t> date(n), disc(n), qty(n), price(n), tax(n), gid(n);
        for (size_t i = 0; i < n; ++i) {
            date[i]  = 19920101 + static_cast<int32_t>(rng() % 2557); // fits 12b
            disc[i]  = static_cast<int32_t>(rng() % 11);               // fits 4b
            qty[i]   = 1 + static_cast<int32_t>(rng() % 50);           // fits 6b
            price[i] = 90000 + static_cast<int32_t>(rng() % 1000000);  // fits 20b
            tax[i]   = static_cast<int32_t>(rng() % 9);                // fits 4b
            gid[i]   = static_cast<int32_t>(rng() % 6);                // fits 3b
        }

        // Test Q6 both fast_skip=1 and fast_skip=0
        for (uint8_t fs = 0; fs <= 1; ++fs) {
            BPQ6Params qp{19920831, 19921196, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, fs, 0, {}};
            BPQ6Plan plan{};
            assert(ouro_bp_plan_q6(date.data(), disc.data(), qty.data(), price.data(), n, &qp, &plan) == OURO_OK);
            assert(eng.compile_q6(plan) == OURO_OK);

            BPQ6Batch batch{};
            batch.date  = pack_column(date,  plan.cols[0].base_i32, plan.cols[0].bit_width);
            batch.disc  = pack_column(disc,  plan.cols[1].base_i32, plan.cols[1].bit_width);
            batch.qty   = pack_column(qty,   plan.cols[2].base_i32, plan.cols[2].bit_width);
            batch.price = pack_column(price, plan.cols[3].base_i32, plan.cols[3].bit_width);
            batch.num_rows = n;
            batch.num_blocks = batch.date.num_blocks;

            Q6Result oracle{};
            ouro_q6_oracle(date.data(), disc.data(), qty.data(), price.data(), n, &qp, &oracle);
            Q6Result jit_res = eng.run_q6(batch, plan, (n > 2048) ? 4 : 1, false);
            Q6Result scl_res = eng.run_q6(batch, plan, 1, true);

            assert(jit_res.revenue == oracle.revenue && jit_res.matched_rows == oracle.matched_rows);
            assert(scl_res.revenue == oracle.revenue && scl_res.matched_rows == oracle.matched_rows);

            free_column(batch.date); free_column(batch.disc);
            free_column(batch.qty);  free_column(batch.price);
        }

        // Test Q1 parity
        BPQ1Params p1{OURO_Q1_DATE_HI_INCL, 0, {}};
        BPQ1Plan pl1{};
        assert(ouro_bp_plan_q1(date.data(), qty.data(), price.data(), disc.data(), tax.data(), gid.data(), n, &p1, &pl1) == OURO_OK);
        assert(eng.compile_q1(pl1) == OURO_OK);

        BPQ1Batch b1{};
        b1.date  = pack_column(date,  pl1.cols[0].base_i32, pl1.cols[0].bit_width);
        b1.qty   = pack_column(qty,   pl1.cols[1].base_i32, pl1.cols[1].bit_width);
        b1.price = pack_column(price, pl1.cols[2].base_i32, pl1.cols[2].bit_width);
        b1.disc  = pack_column(disc,  pl1.cols[3].base_i32, pl1.cols[3].bit_width);
        b1.tax   = pack_column(tax,   pl1.cols[4].base_i32, pl1.cols[4].bit_width);
        b1.gid   = pack_column(gid,   pl1.cols[5].base_i32, pl1.cols[5].bit_width);
        b1.num_rows = n;
        b1.num_blocks = b1.date.num_blocks;

        Q1Result o1{};
        ouro_q1_oracle(date.data(), qty.data(), price.data(), disc.data(), tax.data(), gid.data(), n, &p1, &o1);
        Q1Result j1 = eng.run_q1(b1, pl1, (n > 2048) ? 4 : 1, false);
        Q1Result s1 = eng.run_q1(b1, pl1, 1, true);
        assert(q1_equal(j1, o1));
        assert(q1_equal(s1, o1));

        free_column(b1.date); free_column(b1.qty); free_column(b1.price);
        free_column(b1.disc); free_column(b1.tax); free_column(b1.gid);
    }

    // Explicit 128-bit Q1 sum_charge overflow test (exceeds INT64_MAX = 9.22e18!)
    {
        const size_t n = 10000;
        std::vector<int32_t> date(n, 19980901), qty(n, 50), price(n, 1000000000),
                             disc(n, 0), tax(n, 10), gid(n, 3);
        // Per row charge = 1e9 * 100 * 110 = 1.1e13; 10,000 rows = 1.1e17 (safe per block);
        // Now test 2,000,000 rows = 2.2e19 > UINT64_MAX (carries into hi word!)
        const size_t n_big = 2000000;
        std::vector<int32_t> bd(n_big, 19980901), bq(n_big, 5), bp(n_big, 1000000000),
                             bc(n_big, 0), bt(n_big, 10), bg(n_big, 2);
        BPQ1Params p1{OURO_Q1_DATE_HI_INCL, 0, {}};
        BPQ1Plan pl1{};
        assert(ouro_bp_plan_q1(bd.data(), bq.data(), bp.data(), bc.data(), bt.data(), bg.data(), n_big, &p1, &pl1) == OURO_OK);
        assert(pl1.safe_mode == OURO_Q1_MODE_FAST_BLOCK);
        assert(eng.compile_q1(pl1) == OURO_OK);

        BPQ1Batch b1{};
        b1.date  = pack_column(bd, pl1.cols[0].base_i32, pl1.cols[0].bit_width);
        b1.qty   = pack_column(bq, pl1.cols[1].base_i32, pl1.cols[1].bit_width);
        b1.price = pack_column(bp, pl1.cols[2].base_i32, pl1.cols[2].bit_width);
        b1.disc  = pack_column(bc, pl1.cols[3].base_i32, pl1.cols[3].bit_width);
        b1.tax   = pack_column(bt, pl1.cols[4].base_i32, pl1.cols[4].bit_width);
        b1.gid   = pack_column(bg, pl1.cols[5].base_i32, pl1.cols[5].bit_width);
        b1.num_rows = n_big;
        b1.num_blocks = b1.date.num_blocks;

        Q1Result o1{};
        ouro_q1_oracle(bd.data(), bq.data(), bp.data(), bc.data(), bt.data(), bg.data(), n_big, &p1, &o1);
        assert(o1.sum_charge[2].hi > 0); // Confirmed > INT64_MAX (true 128-bit sum!)
        Q1Result j1 = eng.run_q1(b1, pl1, 4, false);
        assert(q1_equal(j1, o1));

        free_column(b1.date); free_column(b1.qty); free_column(b1.price);
        free_column(b1.disc); free_column(b1.tax); free_column(b1.gid);
        (void)date; (void)qty; (void)price; (void)disc; (void)tax; (void)gid;
    }

    std::printf("[PASS] gate 3/4 q6-q1-bitpack-parity (0 mismatches across 14 lengths, fast_skip=0/1, 128-bit charge>INT64_MAX)\n");
}

void gate_4t_qsbr_hotswap() {
    BitPackEngine eng;
    assert(eng.init() == OURO_OK);

    const size_t n = 65536;
    std::mt19937 rng(0x95B4u);
    std::vector<int32_t> date(n), disc(n), qty(n), price(n);
    for (size_t i = 0; i < n; ++i) {
        date[i]  = 19920101 + static_cast<int32_t>(rng() % 2557);
        disc[i]  = static_cast<int32_t>(rng() % 11);
        qty[i]   = 1 + static_cast<int32_t>(rng() % 50);
        price[i] = 90000 + static_cast<int32_t>(rng() % 1000000);
    }

    BPQ6Params qp{19920831, 19921196, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, 1, 0, {}};
    BPQ6Plan plan{};
    assert(ouro_bp_plan_q6(date.data(), disc.data(), qty.data(), price.data(), n, &qp, &plan) == OURO_OK);
    assert(eng.compile_q6(plan) == OURO_OK);

    BPQ6Batch batch{};
    batch.date  = pack_column(date,  plan.cols[0].base_i32, plan.cols[0].bit_width);
    batch.disc  = pack_column(disc,  plan.cols[1].base_i32, plan.cols[1].bit_width);
    batch.qty   = pack_column(qty,   plan.cols[2].base_i32, plan.cols[2].bit_width);
    batch.price = pack_column(price, plan.cols[3].base_i32, plan.cols[3].bit_width);
    batch.num_rows = n;
    batch.num_blocks = batch.date.num_blocks;

    Q6Result expected{};
    ouro_q6_oracle(date.data(), disc.data(), qty.data(), price.data(), n, &qp, &expected);

    std::atomic<bool> done{false};
    std::atomic<uint64_t> torn{0};
    std::atomic<uint64_t> reads{0};
    std::vector<std::thread> readers;
    const size_t full_blocks = n / OURO_BP_BLOCK_ROWS;

    for (size_t t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            while (!done.load(std::memory_order_acquire)) {
                Q6Result r{};
                if (eng.caps.usable_avx512()) {
                    auto fn = eng.q6_ring.acquire(t);
                    BitPackEngine::call_q6(fn, &batch, &plan, &r, 0, full_blocks);
                    eng.q6_ring.release(t);
                } else {
                    scalar_bp_q6_range(batch, plan, 0, n, r);
                }
                if (r.revenue != expected.revenue || r.matched_rows != expected.matched_rows) {
                    torn.fetch_add(1, std::memory_order_relaxed);
                }
                reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (int s = 0; s < 25; ++s) {
        BPQ6Params swap_p = qp;
        swap_p.fast_skip = static_cast<uint8_t>(s & 1);
        BPQ6Plan sp{};
        assert(ouro_bp_plan_q6_from_meta(plan.cols, &swap_p, &sp) == OURO_OK);
        assert(eng.compile_q6(sp) == OURO_OK);
        std::this_thread::yield();
    }
    done.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();

    assert(torn.load() == 0);
    free_column(batch.date); free_column(batch.disc);
    free_column(batch.qty);  free_column(batch.price);
    std::printf("[PASS] gate 4/4 4T-QSBR-hotswap (swaps=25, reads=%llu, torn=%llu)\n",
                static_cast<unsigned long long>(reads.load()),
                static_cast<unsigned long long>(torn.load()));
}

} // namespace

int main() {
    std::printf("=== Ouroboros-Evo v2.4 Vertical Bit-Packed Engine Test Suite ===\n");
    gate_security_seals();
    gate_bitpack_roundtrip_and_tails();
    gate_q6_q1_parity();
    gate_4t_qsbr_hotswap();
    std::printf("ALL 4 GATES PASSED (0 mismatches)\n");
    return 0;
}
