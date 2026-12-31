# Ouroboros-Evo v2.0 — Experiment 1: TPC-H Q6 Fused Vectorized Engine

**Ouroboros-Evo v2.0 (Experiment 1)** fuses a **Zig 0.17.1 morsel zone-map arena**, a **Rust 1.93.1 live selectivity query planner**, **x86-64 System V cooperative fibers**, and a **hand-verified AVX-512F EVEX scan + filter + aggregate micro-JIT** to execute exact `int64_t` fixed-point **TPC-H Query 6** over 100,000,000 rows (`1.60 GB` logical scan).

## Architecture

| Language | File(s) | Role |
| :--- | :--- | :--- |
| **C++20** (`clang++-21`, LLVM 21.1.8) | `include/ir.h`, `include/q6_jit.hpp` | Sealed dual-mapped `memfd_create` cache (`seals=0x7`, `rwx=0`, `mprotect=0`), prologue-only GPR hoisting, CSPRNG blinding, selectivity-ordered EVEX codegen, `kortestw k1,k1; jz` early fast-skip, exact `vpmuldq + vpsrlq + vpaddq` `int64_t` revenue accumulation, lock-free morsel executor |
| **Rust** (`rustc 1.93.1`, `--edition=2021`) | `src/q6_planner.rs`, `src/supervisor.rs` | `#![forbid(unsafe_op_in_unsafe_fn)]` stride-sampling selectivity optimizer (`lowest pass-rate first`), hash-sealed `Q6Plan` verifier, exact `i64`/`u64` reference oracle, zone-map soundness gate |
| **Zig** (`zig 0.17.1`, `-fPIC`) | `src/arena.zig` | Lock-free 64-byte epoch arena + 65,536-row morsel `(min/max date, disc, qty)` zone-map builder & pruner (`comptime` layout assertions) |
| **x86-64 SysV Assembly** | `src/switch.S` | Cooperative fiber switcher (C++ ↔ Rust supervisor) |

## Exact TPC-H Q6 Semantics

```sql
SELECT
    SUM(CAST(l_extendedprice AS BIGINT) * CAST(l_discount AS BIGINT)) AS revenue,
    COUNT(*) AS match_count
FROM lineitem
WHERE l_shipdate >= 19940101 AND l_shipdate < 19950101
  AND l_discount >= 5 AND l_discount <= 7
  AND l_quantity < 24;
```

Zero floating-point drift, zero 32-bit overflow, zero materialized output buffer — surviving lanes accumulate directly in `zmm28`/`zmm29` (`int64_t`) and `r10` (`popcnt(k1)`), and `l_extendedprice` is never loaded for skipped 16-lane vectors.

## Build & Verify

```bash
# Native AMD Ryzen 5 8600G Zen 4 WSL2
sha256sum -c SHA256SUMS.txt
make rust-test
make test
make disasm
make san
make tsan
make bench              # 100M rows, 3 distributions, 1T & 4T -> bench_q6.json

# Portable non-AVX-512 CI / x86-64-v3 override
make test MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
```

## License

MIT — Copyright (c) 2026 Roshan Kumar / rudra-core-infra.
