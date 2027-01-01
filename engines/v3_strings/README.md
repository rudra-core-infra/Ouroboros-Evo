# Ouroboros-Evo v3.2 — Compressed String (Dict+FSST), General GROUP BY (1..64K) & Filtered Top-K Micro-JIT

Standalone, self-contained 4-language (`C++20` / `Clang 21` + `Rust 1.93.1` + `Zig 0.17.1` + `x86-64 System V Assembly`) compressed query execution engine featuring:

- **Zig 0.17.1 (`src/v32_pack.zig`)**: 64B-aligned vertical 16-lane FOR bit-packing (`W = 1..32`, `INT32_MIN..MAX`), per-512-row-block `V32ZoneMap`, Arrow `NULL` validity bitmaps, and `V32StrCol` combining dictionary encoding (`<= 65,536` distinct strings) with an FSST-style 1..8B symbol table (`<= 255` symbols + `0xFF` escape) and vertical bit-packed codes (`W = 1..16`).
- **Rust 1.93.1 (`src/v32_planner.rs`, `#![forbid(unsafe_op_in_unsafe_fn)]`)**: Zero-decode string predicate pushdown (`STR_EQ`, `STR_NE`, `STR_IN_SET`, `STR_PREFIX`, `IS_NULL`, `IS_NOT_NULL`) resolved once against the FSST-compressed dictionary into an L1D-resident `uint64_t` code bitset or single `target_code`; Tier 1 dense direct-indexed `GROUP BY` (`<= 65,536`) and Tier 2 sparse power-of-2 open-addressing HT with explicit `occupied != 0` state (`0`=empty, `1`=NULL-only group, `2`=valid min/max, supporting `key == 0`, `INT32_MIN`, `INT32_MAX`); FNV-1a plan sealing; and exact scalar oracles.
- **C++20 / Clang 21 (`include/v32_ir.h`, `include/v32_jit.hpp`)**: Dual-mapped sealed `memfd_create` (`seals=0x7`, `rwx=0`, `mprotect=0`, pre-faulted with `0xCC`), CSPRNG constant blinding with 8-attempt gadget retry (`0F05/CD80/0F34/0F0B/FFE0`), 4-slot lock-free QSBR ring (`OURO_MAX_READERS=16`), runtime `CPUID+XGETBV` dispatch (`AVX-512F+DQ` -> portable scalar fallback), and two Direct-to-EVEX kernels:
  1. `compile_str_filter_groupby_avx512` (zero-decode string/numeric filter + NULL `kandw` + inline Tier 1/Tier 2 scatter, `vpgather=0`).
  2. `compile_filtered_topk_avx512` (register-only vertical unpack + filter + `vpcmpud_k >= threshold` tie-preserving pruning + per-block `max_i32` Zone-Map skip, `K <= 1024`).
- **x86-64 System V Assembly (`src/switch.S`)**: Cooperative fiber context switch (`.note.GNU-stack`).

## Quick Start (Ryzen 5 8600G Zen 4 WSL2)

```bash
make test
make disasm
make bench
make rust-test
make san
make tsan
```

For portable x86-64-v3 CI builds:

```bash
make MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3 test
```
