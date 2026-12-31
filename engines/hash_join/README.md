# Ouroboros-Evo v2.0 — Experiment 3: Radix-Partitioned AVX-512F Hash Join

A 4-language (**C++20 / Rust 1.93.1 / Zig 0.17.1 / x86-64 System V Assembly**) fused **TPC-H Q14-style Hash Join + Revenue Aggregation** micro-JIT featuring:
- **Zero-Spill `vpgatherdq` Fast-Path:** Computes 16 Fibonacci hash indices simultaneously (`vpmulld` + `vpsrld` + `vpandd`), executes paired 8×64-bit **`vpgatherdq`** gathers over packed `uint64_t` `(low32=key, high32=promo)` slots, and accumulates `total_rev` & `promo_rev` directly in `zmm24..zmm27` via masked `vpaddq` with **zero stack spills** on non-colliding vectors.
- **Collision-Only Linear Probe Fallback:** Only lanes where `gathered_key != 0 && gathered_key != probe_key` enter the compact `bsf` linear-probe fallback loop.
- **Zero-Bloat L2-Resident Radix Staging:** For build tables spilling L3 (e.g., `4M` keys = `64 MB` HT), partitions into `256` L2-hot `256 KB` sub-tables using per-thread `1,024`-row staging buffers (~`8 MB`/thread instead of materializing a second `1.60 GB` copy of `lineitem`!).
- **Zig Zone-Map Pruning:** Skips ~95% of probe morsels on date-sorted Q14 month filters before touching keys, prices, discounts, or radix staging buffers.
- **Security & Portability:** Sealed dual-mapped `memfd_create` (`seals=0x7`, `rwx=0`, `mprotect=0`), CSPRNG constant blinding (`date_lo`, `date_hi`, `hash_mult`), gadget scan (`0` leaks), 4-slot 64B-isolated lock-free QSBR ring, and runtime `CPUID+XGETBV` scalar fallback.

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
