# Ouroboros-Evo v2.4 — SIMD Vertical Bit-Packed Compressed Column Engine

4-language Cross-LTO analytical execution engine (C++20 / Rust 1.93.1 / Zig 0.17.1 / x86-64 System V Assembly) breaking the DDR5 bandwidth wall via **register-only 16-lane vertical (FastLanes-style) bit-unpacking fused into AVX-512F Q6 & Q1 JIT kernels**.

## Highlights
- **Zero Decompression to RAM:** 512-row mini-blocks (32 vectors × 16 lanes) store each lane's W-bit delta stream vertically across `W` 64-byte aligned words (`vmovdqa32`, zero `vpgather`, zero cross-lane permutes).
- **Compression Ratios:**
  - TPC-H Q6 (`1.60 GB` → `~525 MB`, **`3.05x`**): `date(12b)`, `discount(4b)`, `quantity(6b)`, `price(20b)`.
  - TPC-H Q1 (`2.20 GB` → `~612.5 MB`, **`3.59x`**): `date(12b)`, `quantity(6b)`, `price(20b)`, `discount(4b)`, `tax(4b)`, fused `gid(3b)`.
- **Pre-shifted Predicate Bounds:** Subtract `base_i32` once in the JIT prologue (CSPRNG-blinded); zero `vpaddd base` inside filter chains.
- **32-ZMM Zero-Spill Q1 Kernel:** `zmm0..7` scratch, `zmm8..31` hold all 6 groups × 4 accumulators (`sum_qty`, `sum_base_price`, `sum_disc_price`, `sum_charge`), flushing `sum_charge` into exact 128-bit integers after every 512-row mini-block.
- **Security & Portability:** `memfd_create` (`seals=0x7`), `rwx=0`, `mprotect=0`, 8-attempt CSPRNG constant-blinding retry loop, forbidden-gadget scan (`0F05/CD80/0F34/0F0B/FFE0`), 4-slot lock-free QSBR ring, FNV-1a sealed plans, and runtime `CPUID+XGETBV` scalar fallback.

## Build & Verify (Ryzen 5 8600G Zen 4 WSL2)
```bash
make rust-test
make test
make disasm
make san
make tsan
make bench
```
Portable CI build override:
```bash
make MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3 test
```
