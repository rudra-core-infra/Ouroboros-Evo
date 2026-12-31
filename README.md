# Ouroboros-Evo v2.3.0

[[https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml/badge.svg]](https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml)
[[https://img.shields.io/badge/License-AGPL_v3-blue.svg]](https://www.gnu.org/licenses/agpl-3.0)
[[https://img.shields.io/badge/Stack-Zig_0.17_%7C_ASM_%7C_Rust_1.93_%7C_Clang_21-orange.svg]](#architecture)
[[https://img.shields.io/badge/Ecosystem-Arrow_C_ABI_%7C_NumPy_%7C_PyArrow-purple.svg]](#python--zero-copy-arrow-quick-start)
[[https://img.shields.io/badge/JIT_Security-RWX=0_%7C_mprotect=0_%7C_seals=0x7-brightgreen.svg]](#security-model)

**4-Language Self-Specializing AVX-512F Micro-JIT & Zero-Copy Arrow Analytical Execution Engine** — fusing **Zig `0.17.1`**, **x86-64 System V Assembly**, **Rust `1.93.1`**, and **C++20 (`clang++-21` / `lld-21`)** into sealed, zero-RWX (`memfd_create` `seals=0x7`, `mprotect=0`), lock-free QSBR hot-swapping native binaries and `libouroboros_evo.so`.

---

## What's Inside v2.3.0

1. **v1.0 Flagship Expression DSL & `VPTERNLOGD` Superoptimizer** (root `include/`, `src/`, `cli/`):
   - Exact 3-input AVX-512F `VPTERNLOGD` truth-table synthesizer + algebraic/bitwise fixpoint superoptimizer + live QSBR regime hot-swapping (`1.12x–3.53x` vs `clang++-21 -O3`).
2. **v2.0 OLAP Trilogy (`engines/tpch_q6/`, `engines/tpch_q1/`, `engines/hash_join/`)**:
   - **TPC-H Q6:** Adaptive Branch-Entropy Fast-Skip planner + Zig zone-map pruning.
   - **TPC-H Q1:** Zero-Spill AVX-512F `k`-Mask 6-Group Vector Reduction (`vpmovzxbd`, `vpcmpeqd`, `popcnt`, BMI2 `pext`, merge-masked `vpaddq`, exact 128-bit `sum_charge`).
   - **Hash Join:** L2-resident Radix-Partitioned `vpgatherdq` probe + collision-only `bsf` fallback (`TPC-H Q14`-style).
3. **v2.3 Unified C-ABI, Zero-Copy Apache Arrow & Python Package (`engines/arrow_capi/`)**:
   - **`libouroboros_evo.so`:** Unified shared library exporting raw C-ABI + zero-dependency **Apache Arrow C Data Interface** (`ArrowArray` / `ArrowSchema`, `_export_to_c`).
   - **Adaptive Dense Perfect-Hash Join (`vpgatherdd`):** Automatically activates on dense build key spans (`<= 2M`), closing the final DuckDB gap (`6.53x–7.23x` faster than DuckDB 2.0.1).
   - **AVX-512F Threshold-Pruning `Top-K` + Zig `max_key` Zone-Map Pruning:** `0.33 ms` (1T) / `0.68 ms` (4T) on 100M uniform random rows (`96%` pruned, `3.22x–12.85x` faster than DuckDB 2.0.1).
   - **Zero-Copy Python Package (`engines/arrow_capi/python/ouroboros_evo/`):** Works directly on **PyArrow**, **NumPy**, and stdlib `array.array` with strict adversarial input guards.

---

## Verified Ryzen 5 8600G (Zen 4) Benchmarks — 16/16 Undefeated vs DuckDB 2.0.1

Hardware: **AMD Ryzen 5 8600G (Zen 4, AVX-512F)**, Ubuntu WSL2, `clang++-21` (`21.1.8`), `ld.lld-21`, `rustc 1.93.1`, `zig 0.17.1`, `DuckDB 2.0.1`. All runs verified with **0 mismatches**, **ASan+UBSan PASS**, **TSan PASS**, **`bad=0` objdump**, and **`seals=0x7` / `rwx=0`**.

| Operator / Workload (100,000,000 Rows) | Threads | `clang++-21 -O3` | `DuckDB 2.0.1` | `Ouroboros-Evo v2.3` | vs `-O3` | vs `DuckDB 2.0.1` |
|---|---|---|---|---|---|---|
| **TPC-H Q6** (`Uniform`, 1.60 GB) | 1T / 4T | 29.96 / 27.14 ms | 285.03 / 70.30 ms | **29.42 / 26.66 ms** | **1.02x / 1.02x** | **9.69x / 2.64x** |
| **TPC-H Q6** (`DateSorted`, ZM) | 1T / 4T | 30.56 / 26.81 ms | 31.32 / 9.95 ms | **4.09 / 4.08 ms** | **7.47x / 6.57x** | **7.66x / 2.44x** |
| **TPC-H Q1** (`Unsorted97%`, 2.20 GB) | 1T / 4T | 178.96 / 48.55 ms | 1177.63 / 359.92 ms | **91.63 / 36.76 ms** | **1.95x / 1.32x** | **12.85x / 9.79x** |
| **TPC-H Q1** (`DateSorted97%`, ZM) | 1T / 4T | 166.78 / 53.44 ms | 986.74 / 269.25 ms | **80.07 / 29.49 ms** | **2.08x / 1.81x** | **12.32x / 9.13x** |
| **Hash Join** (`1M Dense FullProbe`) | 1T / 4T | 210.95 / 43.87 ms | 630.29 / 206.86 ms | **88.32 / 28.60 ms** | **2.39x / 1.53x** | **7.14x / 7.23x** |
| **Hash Join** (`4M Radix FullProbe`, 64 MB) | 1T / 4T | 1265.20 / 406.42 ms | 4306.39 / 1297.17 ms | **1056.80 / 387.17 ms** | **1.20x / 1.05x** | **4.08x / 3.35x** |
| **Hash Join** (`4M Q14 Filter`, ZM) | 1T / 4T | 118.52 / 86.14 ms | 304.81 / 103.83 ms | **60.03 / 52.33 ms** | **1.97x / 1.65x** | **5.08x / 1.98x** |
| **Top-K `K=10`** (`Uniform`, ZM-ON) | 1T / 4T | 20.99 / 11.40 ms | 4.24 / 2.19 ms | **0.33 / 0.68 ms** | **63.6x / 16.8x** | **12.85x / 3.22x** |
| **Top-K `K=100`** (`Uniform`, ZM-OFF) | 1T / 4T | 21.51 / 10.24 ms | 37.16 / 11.35 ms | **8.68 / 6.89 ms** | **2.48x / 1.49x** | **4.28x / 1.65x** |

*Honest Benchmark Note:* `DuckDB 2.0.1` is a full-featured SQL database engine (SQL parser, optimizer, buffer manager, general vector framing) compared against Ouroboros-Evo's specialized 64B-aligned in-memory SoA & Arrow C-ABI micro-JIT kernels.

---

## Python & Zero-Copy Arrow Quick Start

```python
import pyarrow as pa
import ouroboros_evo as oe

# Zero-copy PyArrow _export_to_c execution (0 bytes copied!)
keys = pa.array([10, 500, 42, 999, 7], type=pa.int32())
payloads = pa.array([0, 1, 2, 3, 4], type=pa.int32())
top_keys, top_payloads = oe.topk(keys, payloads, k=3, threads=4, use_zonemap=True)
```

## Build & Verify

```bash
# Verify release integrity
sha256sum -c SHA256SUMS.txt

# v1.0 Expression DSL + v2.0 OLAP Trilogy + v2.3 Arrow C-ABI & Python Suite
make test test-v2 test-v23 py-test-v23

# Full Sanitizers (ASan+UBSan, TSan) & Rust Unit Tests
make san tsan rust-test san-v2 tsan-v2 rust-test-v2 san-v23 tsan-v23 rust-test-v23

# Portable non-AVX-512 build (x86-64-v3)
make test test-v2 test-v23 py-test-v23 MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
```

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE). Commercial dual-licensing is available for proprietary deployments; contact the repository maintainer.
