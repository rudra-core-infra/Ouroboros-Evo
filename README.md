# Ouroboros-Evo v2.0.0

[[https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml/badge.svg]](https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml)
[[https://img.shields.io/badge/License-AGPL_v3-blue.svg]](https://www.gnu.org/licenses/agpl-3.0)
[[https://img.shields.io/badge/Stack-Zig_0.17_%7C_ASM_%7C_Rust_1.93_%7C_Clang_21-orange.svg]](#architecture)
[[https://img.shields.io/badge/JIT_Security-RWX=0_%7C_mprotect=0_%7C_seals=0x7-brightgreen.svg]](#security-model)

**4-Language Self-Specializing AVX-512F Micro-JIT & In-Memory OLAP Analytical Engine** — fusing **Zig `0.17.1`**, **x86-64 System V Assembly**, **Rust `1.93.1`**, and **C++20 (`clang++-21` / `ld.lld-21` ThinLTO)** into sealed, zero-RWX (`memfd_create` `seals=0x7`, `mprotect=0`), lock-free QSBR hot-swapping native binaries.

---

## What's Inside v2.0.0

1. **v1.0 Flagship Expression DSL & `VPTERNLOGD` Superoptimizer** (root `include/`, `src/`, `cli/`):
   - Exact 3-input AVX-512F `VPTERNLOGD` truth-table synthesizer + algebraic/bitwise fixpoint superoptimizer + live QSBR regime hot-swapping.
   - Beats static `clang++-21 -O3 -march=znver4` by **`1.12x–3.53x`** on L3 workloads and up to **`1.92x`** on 20M-row (720 MB) DRAM workloads.
2. **v2.0 Pillar 1 — 100M-Row TPC-H Q6 (`engines/tpch_q6/`)**:
   - Adaptive Branch-Entropy Fast-Skip planner in Rust + Zig zone-map pruning + CSPRNG-blinded EVEX JIT.
3. **v2.0 Pillar 2 — 100M-Row TPC-H Q1 (`engines/tpch_q1/`)**:
   - Zero-Spill AVX-512F `k`-Mask 6-Group Vector Reduction (`vpmovzxbd`, `vpcmpeqd`, `popcnt`, BMI2 `pext 0x5555/0xAAAA`, merge-masked `vpaddq`) with exact 128-bit `sum_charge` overflow parity.
4. **v2.0 Pillar 3 — 100M-Row High-Cardinality Radix-Partitioned Hash Join (`engines/hash_join/`)**:
   - L2-resident radix partitioning (`64`/`256` partitions) + vectorized `vpgatherdq` 8-way hash probe + collision-only `bsf` fallback + date zone-map pruning (`TPC-H Q14`-style).

---

## Verified Ryzen 5 8600G (Zen 4) Benchmarks

Hardware: **AMD Ryzen 5 8600G (Zen 4, AVX-512F)**, Ubuntu WSL2, `clang++-21` (`21.1.8`), `ld.lld-21`, `rustc 1.93.1`, `zig 0.17.1`, `DuckDB 2.0.1`. All runs verified with **0 mismatches**, **ASan+UBSan PASS**, **TSan PASS**, **`bad=0` objdump**, and **`seals=0x7` / `rwx=0`**.

### v2.0 OLAP Trilogy (100,000,000 Rows, Median of 3 After Warmup)

| Pillar (100M Rows) | Threads | `clang++-21 -O3` | `DuckDB 2.0.1` | `Ouroboros-Evo v2.0` | vs `-O3` | vs `DuckDB 2.0.1` |
|---|---|---|---|---|---|---|
| **P1: TPC-H Q6** (`Uniform`, 1.60 GB) | 1T / 4T | 29.96 / 27.14 ms | 285.03 / 70.30 ms | **29.42 / 26.66 ms** | **1.02x / 1.02x** | **9.69x / 2.64x** |
| **P1: TPC-H Q6** (`DateSorted`, ZM) | 1T / 4T | 30.56 / 26.81 ms | 31.32 / 9.95 ms | **4.09 / 4.08 ms** | **7.47x / 6.57x** | **7.66x / 2.44x** |
| **P2: TPC-H Q1** (`Unsorted97%`, 2.20 GB) | 1T / 4T | 178.96 / 48.55 ms | 1177.63 / 359.92 ms | **91.63 / 36.76 ms** | **1.95x / 1.32x** | **12.85x / 9.79x** |
| **P2: TPC-H Q1** (`DateSorted97%`, ZM) | 1T / 4T | 166.78 / 53.44 ms | 986.74 / 269.25 ms | **80.07 / 29.49 ms** | **2.08x / 1.81x** | **12.32x / 9.13x** |
| **P3: Hash Join** (`4M FullProbe`, 64 MB HT) | 1T / 4T | 1265.20 / 406.42 ms | 4306.39 / 1297.17 ms | **1056.80 / 387.17 ms** | **1.20x / 1.05x** | **4.08x / 3.35x** |
| **P3: Hash Join** (`4M Q14 Filter`, ZM) | 1T / 4T | 118.52 / 86.14 ms | 304.81 / 103.83 ms | **60.03 / 52.33 ms** | **1.97x / 1.65x** | **5.08x / 1.98x** |

*Honest Benchmark Note:* `DuckDB 2.0.1` is a full-featured SQL database engine (SQL parser, optimizer, buffer manager, general vector framing) compared against Ouroboros-Evo's specialized 64B-aligned in-memory SoA micro-JIT kernels. On `1M` contiguous build keys (`DistA-1M-FullProbe`), DuckDB activates a dense L2-resident perfect-hash array (`630.29 ms` 1T / `206.86 ms` 4T) vs Ouroboros-Evo's general 16 MB open-addressing hash table (`803.64 ms` 1T / `260.26 ms` 4T); at `4M` keys (`64 MB` L3 spill), Ouroboros-Evo's L2-resident radix-partitioned `vpgatherdq` JIT wins by `3.35x–4.08x`.

### v1.0 Expression DSL & `VPTERNLOGD` Superoptimizer (Zen 4)

| Workload | `clang++-21 -O3` | `Ouroboros-Evo v1.0` | Speedup |
|---|---|---|---|
| L3-64K 1T Sparse R1 (99.6%) | 0.294 ns/rec (3.40 G/s) | **0.083 ns/rec (12.00 G/s)** | **3.53x** |
| L3-64K 4T `DAG-CHAOS-2` (5 `vpternlogd`) | 0.137 ns/rec (7.31 G/s) | **0.120 ns/rec (8.32 G/s)** | **1.14x** |
| DRAM 20M (720 MB) Sparse R1 (4T) | 0.804 ns/rec (1.24 G/s) | **0.419 ns/rec (2.39 G/s)** | **1.92x** |

---

## Architecture

```mermaid
flowchart LR
    Z[Zig 0.17.1<br/>64B Arena & Zone Maps] --> C[C++20 / Clang 21<br/>Sealed memfd EVEX JIT]
    R[Rust 1.93.1<br/>Verifier, Superopt & Live Planners] --> C
    A[x86-64 SysV ASM<br/>Sub-7ns Fiber Switch] --> C
    C --> Q[4-Slot Lock-Free QSBR Ring<br/>RWX=0, mprotect=0, seals=0x7]
    Q --> E1[v1 Expression DSL<br/>VPTERNLOGD]
    Q --> E2[v2 TPC-H Q6<br/>Branch-Entropy Skip]
    Q --> E3[v2 TPC-H Q1<br/>Zero-Spill k-Mask]
    Q --> E4[v2 Hash Join<br/>Radix + vpgatherdq]
```

## Security Model

- **Zero `RWX` pages & zero `mprotect` transitions** (`memfd_create` with `MFD_CLOEXEC | MFD_ALLOW_SEALING`, sealed with `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL = 0x7`, mapped separately as `PROT_READ|PROT_WRITE` and `PROT_READ|PROT_EXEC`).
- **CSPRNG constant blinding** on all JIT immediate bounds/multipliers + **post-emit gadget scan** rejecting `0F 05` (`syscall`), `CD 80`, `0F 34`, `0F 0B`, `FF E0`.
- **Tamper-evident FNV-1a plan sealing** verified by Rust (`#![forbid(unsafe_op_in_unsafe_fn)]`) before code emission.

## Quick Start

```bash
# Verify release integrity
sha256sum -c SHA256SUMS.txt

# Run v1.0 Expression DSL tests, 100K fuzzer, sanitizers
make test && make fuzz && make san && make tsan && make rust-test

# Run all 3 v2.0 OLAP Pillars (TPC-H Q6, TPC-H Q1, Hash Join)
make test-v2 && make san-v2 && make tsan-v2 && make rust-test-v2

# Run 100M-row benchmarks (Zen 4 AVX-512F)
make bench-v2

# Portable non-AVX-512 build (e.g. x86-64-v3 CI)
make test test-v2 MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3

# Reproduce DuckDB 2.0.1 head-to-head
python3 benchmarks/duckdb_head_to_head.py
```

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE). Commercial dual-licensing is available for proprietary deployments; contact the repository maintainer.
