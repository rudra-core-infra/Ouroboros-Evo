# Ouroboros-Evo v2.0 — Experiment 2: Fused Vectorized TPC-H Q1 (100M Rows)

A 4-language (**C++20 / Rust 1.93.1 / Zig 0.17.1 / x86-64 System V Assembly**) fused vectorized **filter + multi-key group-by aggregation** micro-JIT executing exact fixed-point **TPC-H Query 1** over **100,000,000** 64B-aligned SoA rows (**2.20 GB** logical scan) with exact **128-bit (`__int128`)** `sum_charge` accumulation, zero hash-table collisions, zero mutexes, `rwx=0`, `mprotect=0`, and sealed dual-mapped `memfd_create` (`seals=0x7`).

## Architecture
- **`include/ir.h`**: Shared 4-language ABI contract (`Q1ZoneMap`, `Q1Batch`, `Q1GroupSlot`, `Q1Result`, `Q1Plan`, `OuroQ1SupCtrl`) with `static_assert`/`_Static_assert` layout parity.
- **`src/arena.zig`**: Zig 0.17.1 64B cache-aligned bump arena, thread-local `Q1GroupSlot[6]` slab allocator, and per-morsel (`65,536` rows) `(min_date, max_date)` zone-map builder/classifier (`ALL_PASS`, `ALL_SKIP`, `MIXED`).
- **`src/q1_planner.rs` + `src/supervisor.rs`**: Rust live adaptive branch-entropy planner (disables dead fast-skip branches on dense ~97% pass TPC-H Q1 while enabling fast-skip on sparse/clustered streams), hash-sealed `Q1Plan` verifier, exact `i128` reference oracle, zone-map soundness checker, and cooperative supervisor fiber.
- **`src/switch.S`**: Sub-10ns x86-64 System V cooperative fiber context switcher (`-Wl,-z,noexecstack`).
- **`include/q1_jit.hpp`**: Dual-path fused AVX-512F EVEX JIT (`Q1-AllPass` skips the `l_shipdate` load and compare entirely on `ALL_PASS` morsels; `Q1-Filtered` masks with `k1` and exact `k2` tails `0..65`). Computes `(100 - disc) * (100 + tax)` first via `vpmulld` (fits in 14 bits), then exact 64-bit `disc_price` and `charge` via `vpmuldq`, and accumulates `sum_charge` with exact signed 128-bit `cqo; add; adc` carry propagation into 64B-isolated per-group slots.
- **`tests/test_q1.cpp`**: Verifies exact 128-bit parity across tails `0..65`, all 6 `(returnflag, linestatus)` groups, boundary dates `19980902`/`19980903`, signed 128-bit overflow past `INT64_MAX`, tampered `Q1Plan` rejection, 4T QSBR hot-swap (`0` torn), `seals=0x7`, `rwx=0`, `mprotect=0`, and gadget scan (`0` leaks).
- **`bench/bench_q1.cpp`**: Fair 100M-row benchmark (1T & 4T, median of 3 after warmup) comparing Naive Static `-O3`, Hand-Tuned Static `-O3 __restrict__`, and Ouroboros-Evo v2.0 Q1 (`ZM OFF` & `ZM ON`) across Dist A (Unsorted 97% pass) and Dist B (Date-Sorted Warehouse, ~97% `ALL_PASS` morsels).

## Build & Verify (Ryzen 5 8600G Zen 4 WSL2)
```bash
sha256sum -c SHA256SUMS.txt
make rust-test
make test
make disasm
make san
make tsan
make bench
```

Portable non-AVX-512 CI build:
```bash
make test MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
```
