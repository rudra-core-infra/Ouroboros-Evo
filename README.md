# Ouroboros-Evo v2.4.0

[[https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml/badge.svg]](https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml)
[[https://img.shields.io/pypi/v/ouroboros-evo?color=blue&label=PyPI]](https://pypi.org/project/ouroboros-evo/)
[[https://img.shields.io/badge/License-AGPL_v3-blue.svg]](https://www.gnu.org/licenses/agpl-3.0)
[[https://img.shields.io/badge/Stack-Zig_0.17_%7C_ASM_%7C_Rust_1.93_%7C_Clang_21-orange.svg]](#ouroboros-evo-v300--general-compressed-expression-micro-jit--apache-arrow-engine)
[[https://img.shields.io/badge/Ecosystem-Arrow_C_ABI_%7C_NumPy_%7C_PyArrow-purple.svg]](#quick-start-pip-install-ouroboros-evo)
[[https://img.shields.io/badge/JIT_Security-RWX=0_%7C_mprotect=0_%7C_seals=0x7-brightgreen.svg]](#build--verify)

**4-Language Self-Specializing AVX-512F Micro-JIT, Zero-Copy Arrow Engine & Vertical Bit-Packed Compressed Analytical Accelerator** — fusing **Zig `0.17.1`**, **x86-64 System V Assembly**, **Rust `1.93.1`**, and **C++20 (`clang++-21` / `lld-21`)** into sealed, zero-RWX (`memfd_create` `seals=0x7`, `mprotect=0`), lock-free QSBR hot-swapping native binaries and `libouroboros_evo.so`.

---


## Ouroboros-Evo v3.0.0 — General Compressed Expression Micro-JIT & Apache Arrow Engine

**Ouroboros-Evo v3.0.0** upgrades the engine from hand-tuned OLAP kernels into a **general compressed columnar execution engine** with a `<10–40 µs` Zero-RWX direct-to-EVEX micro-JIT (`seals=0x7`, `rwxp=0`, `mprotect=0`, CSPRNG constant blinding, 4-slot QSBR hot-swap):

- **Compressed Columnar Execution:** Vertical `int32` Bit-Packing (`W=0..32`), lossless **ALP `float64`** with exact IEEE-754 exception handling (`NaN`, `-0.0`, `±Inf`, subnormals), and **Dict + FSST** compressed strings (`pa.string()` and `pa.large_string()`).
- **Native Apache Arrow C Data Interface:** Zero-copy ingest with full validity (`NULL`) bitmap support and bit-unaligned non-zero slice offsets (`offset != 0`).
- **General Analytical Operators:** Arbitrary filter DAGs (`AND` / `OR` / `NOT`, `==`, `!=`, `<`, `<=`, `>`, `>=`, prefix `LIKE 'foo%'`, `IN (...)`), `COUNT` / `SUM` / `MIN` / `MAX` / `SUM_PROD`, arbitrary-cardinality **`GROUP BY` (1..64K)**, Zone-Map **Filtered `Top-K`**, and **`EMIT_BITSET`** (1-bit/row mask output for late materialization & hybrid vector ANNS).

### Quick Start (`pip install ouroboros-evo`)

```python
import pyarrow as pa
import ouroboros_evo_v3 as evo

tbl = evo.pack(pa_table)  # packs int32 BitPack + ALP float64 + Dict+FSST strings + NULL bitmaps
res = tbl.query(where="qty >= 20 AND disc <= 0.15", aggs=["COUNT", "SUM_PROD(price, disc)"], threads=4)
words, matched = tbl.filter_bitset(where="qty >= 20 AND disc <= 0.15", threads=4)
groups = tbl.groupby("group_id", "qty", where="url LIKE '[https://api.prod/](https://api.prod/)%'", threads=4)
top100 = tbl.topk("score", k=100, where="url LIKE '[https://api.prod/](https://api.prod/)%'", threads=4, use_zonemap=True)
tbl.close()
```

### Apples-to-Apples Benchmarks vs DuckDB 2.0.1 & PyArrow (AMD Ryzen 5 8600G Zen 4, AVX-512F)

**Dataset:** `10,000,000` mixed rows (`int32` + `ALP float64` + `Dict+FSST` strings, `5% NULLs`, `724.30 MB` Arrow raw). Median of 7 warm runs after 2 warmup runs; **`mm=0` exact cross-engine parity asserted on every query** (`bench/bench_v3_apples_to_apples.py`).

- **One-Time Ingest / Pack Cost (Reported Transparently):** Ouroboros-Evo `pack(pa_tbl)` takes **`735.2 ms`** compressing `724.30 MB -> 101.35 MB` (**`7.15x`** compression); DuckDB `2.0.1` `CREATE TABLE t_native AS SELECT * FROM pa_tbl` (4T) takes **`268.7 ms`**. Packing amortizes in ~7–16 repeated analytical queries and is ideal for read-heavy in-memory analytics, dashboards, and hybrid vector filtering.

| Workload (10M Mixed Rows, 5% NULLs, `mm=0`) | Threads | Ouroboros-Evo v3.0 | DuckDB 2.0.1 Native Table | DuckDB 2.0.1 Arrow Scan | Speedup vs DuckDB Native |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Q1:** Filter + `SUM(price*disc)` + `COUNT` (`ZM=OFF`) | 1T | **15.06 ms** (`47.0 GB/s`) | 39.60 ms | 37.94 ms | **2.63x** |
| **Q1:** Filter + `SUM(price*disc)` + `COUNT` (`ZM=OFF`) | 4T | **4.81 ms** (`147.1 GB/s`) | 10.49 ms | 10.60 ms | **2.18x** |
| **Q2:** `EMIT_BITSET` (`10M -> 1.25 MB`) vs PyArrow SIMD | 1T | **13.51 ms** (`52.4 GB/s`) | 28.52 ms *(PyArrow)* | — | **2.11x** |
| **Q2:** `EMIT_BITSET` (`10M -> 1.25 MB`) vs PyArrow SIMD | 4T | **10.49 ms** (`67.4 GB/s`) | 28.48 ms *(PyArrow)* | — | **2.71x** |
| **Q3:** FSST `LIKE` + `IN` + `GROUP BY 1,024` | 1T | **27.39 ms** (`25.8 GB/s`) | 137.91 ms | 173.35 ms | **5.03x** |
| **Q3:** FSST `LIKE` + `IN` + `GROUP BY 1,024` | 4T | **9.38 ms** (`75.4 GB/s`) | 38.34 ms | 47.17 ms | **4.09x** |
| **Q4:** Filtered `Top-K 100` (`ZM=OFF`, full scan) | 1T | **26.00 ms** | 115.04 ms | 106.62 ms | **4.42x** |
| **Q4:** Filtered `Top-K 100` (`ZM=OFF`, full scan) | 4T | **8.55 ms** | 32.84 ms | 31.12 ms | **3.84x** |
| **Q4:** Filtered `Top-K 100` (`ZM=ON`, Zone-Map skip) | 1T | **2.24 ms** | 115.04 ms | 106.62 ms | **51.43x** |
| **Q4:** Filtered `Top-K 100` (`ZM=ON`, Zone-Map skip) | 4T | **2.92 ms** | 32.84 ms | 31.12 ms | **11.27x** |

**100M-Row Native C++20 Zen 4 Throughput (`mm=0`, 4T):** Filter + `SUM_PROD` **`99.25 GB/s`** (`28.34 ms`, `3.37x` vs `-O3`), `EMIT_BITSET` **`117.50 GB/s`** (`23.94 ms`, `5.18x` vs `-O3`), Dict+FSST `GROUP BY 1,024` **`63.67 GB/s`** (`29.4 ms`, `5.04x` vs `-O3`), Zone-Map Filtered `Top-K 100` **`843.52 GB/s`** (`2.2 ms`, `63.14x` vs `-O3`).

**Red-Team Verification (`tests/test_v3_brutal_raid.py` — 10/10 PASS in 0.33s):** All 32 bit-widths `W=1..32` + `INT32_MIN/MAX` + `W=0`; ALP `NaN`/`-0.0`/`+0.0`/`±Inf`/subnormals/100%-exception blocks; Dict+FSST `"" != NULL`, 280B strings, UTF-8, `pa.string()` & `pa.large_string()`; bit-unaligned Arrow slices (`offset=1..127`, `len=0..65537`); `EMIT_BITSET` tail-bit zeroing; `GROUP BY key==0`, negative keys, NULLs, 4,096 groups; `Top-K` ties & NULLs; `rwxp=0`; 8-thread concurrent storm; `+0.00 MB` RSS delta across 1,500 pack/query/close cycles. Full `ASan+UBSan+LSan` and `TSan` suites pass with zero leaks and zero races.

*Scope notes:* String `LIKE` currently supports prefix patterns (`'prefix%'`); equality in `where` uses `==`; `v2.4` APIs remain available under `import ouroboros_evo`.

## Complete Standalone Architecture (`v1.0` → `v2.4.0`)

1. **v1.0 Expression DSL & `VPTERNLOGD` Superoptimizer** (root `include/`, `src/`, `cli/`):
   - Exact 3-input AVX-512F `VPTERNLOGD` truth-table synthesizer + algebraic/bitwise fixpoint superoptimizer + live QSBR regime hot-swapping (`1.12x–3.53x` vs `clang++-21 -O3`).
2. **v2.0 Uncompressed OLAP Trilogy (`engines/tpch_q6/`, `engines/tpch_q1/`, `engines/hash_join/`)**:
   - **TPC-H Q6:** Adaptive Branch-Entropy Fast-Skip planner + Zig zone-map pruning.
   - **TPC-H Q1:** Zero-Spill AVX-512F `k`-Mask 6-Group Vector Reduction (exact 128-bit `sum_charge`).
   - **Hash Join:** L2-resident Radix-Partitioned `vpgatherdq` probe + collision-only `bsf` fallback.
3. **v2.3 Unified C-ABI, Zero-Copy Apache Arrow & Python Package (`engines/arrow_capi/`)**:
   - `libouroboros_evo.so` exporting raw C-ABI + zero-dependency **Apache Arrow C Data Interface** (`ArrowArray`/`ArrowSchema`, `_export_to_c`), **Adaptive Dense Perfect-Hash Join (`vpgatherdd`)**, **AVX-512F Threshold-Pruning + Zone-Map `Top-K`**, and **Python `ouroboros_evo`** (`PyArrow`, `NumPy`, `array.array`).
4. **v2.4 Vertical Bit-Packed Compressed Engine (`engines/bitpack/`) — Breaking the 60 GB/s DDR5 Wall**:
   - **16-Lane Vertical (FastLanes-style) Bit-Packing** in Zig `0.17.1` (`3.05x` Q6 compression `1.60 GB → 525 MB`; `3.59x` Q1 compression `2.20 GB → 613 MB`) + **register-only AVX-512F unpack-filter-aggregate JIT** (zero decompression to RAM, pre-shifted predicate bounds, `vpgather=0`).
   - Sustains **`178.1 GB/s` effective throughput (`8.99 ms`, `58.4 GB/s` raw DDR5 saturation)** on **100M Uniform Q6** with **zero zone-map pruning** — **`5.13x` faster than `clang++-21 -O3`** and **`7.82x` faster than `DuckDB 2.0.1`**.

---

## Verified Ryzen 5 8600G (Zen 4) Benchmarks — 100,000,000 Rows

Hardware: **AMD Ryzen 5 8600G (Zen 4, AVX-512F, ~60 GB/s DDR5)**, Ubuntu WSL2, `clang++-21` (`21.1.8`), `ld.lld-21`, `rustc 1.93.1`, `zig 0.17.1`, `DuckDB 2.0.1`. All runs verified with **0 mismatches**, **ASan+UBSan PASS**, **TSan PASS**, **`bad=0` objdump**, and **`seals=0x7` / `rwx=0`**.

### v2.4 Vertical Bit-Packed Compressed Scans (NO Zone-Map Pruning — Breaking the 60 GB/s DDR5 Wall)

| Workload (100M Rows, Zero ZM Pruning) | Footprint | Threads | Uncomp `clang++-21 -O3` | `DuckDB 2.0.1` | `Ouroboros-Evo v2.4 BitPack` | Eff. GB/s | vs `-O3` | vs `DuckDB` |
|---|---|---|---|---|---|---|---|---|
| **TPC-H Q6** (`Uniform`, `3.05x` packed) | 1.60 → 0.525 GB | 1T / 4T | 34.28 / 46.10 ms | 285.03 / 70.30 ms | **20.21 / 8.99 ms** | **79.2 / 178.1 GB/s** | **1.70x / 5.13x** | **14.10x / 7.82x** |
| **TPC-H Q1** (`Unsorted97%`, `3.59x` packed) | 2.20 → 0.613 GB | 1T / 4T | 170.99 / 63.43 ms | 1177.63 / 359.92 ms | **89.78 / 24.83 ms** | **24.5 / 88.6 GB/s** | **1.90x / 2.55x** | **13.12x / 14.49x** |

### v2.0 / v2.3 Uncompressed OLAP, Hash Join & Top-K (16/16 Undefeated vs DuckDB 2.0.1)

| Operator / Workload (100M Rows) | Threads | `clang++-21 -O3` | `DuckDB 2.0.1` | `Ouroboros-Evo v2.3` | vs `-O3` | vs `DuckDB 2.0.1` |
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

*Honest Benchmark Note:* `DuckDB 2.0.1` is a full-featured SQL database engine (SQL parser, optimizer, buffer manager, general vector framing) compared against Ouroboros-Evo's specialized 64B-aligned in-memory SoA, Arrow C-ABI, and vertical bit-packed micro-JIT kernels.

---

## Python & Zero-Copy Arrow Quick Start

```python
import pyarrow as pa
import ouroboros_evo as oe

keys = pa.array([10, 500, 42, 999, 7], type=pa.int32())
payloads = pa.array([0, 1, 2, 3, 4], type=pa.int32())
top_keys, top_payloads = oe.topk(keys, payloads, k=3, threads=4, use_zonemap=True)
```

## Build & Verify

```bash
sha256sum -c SHA256SUMS.txt
make test test-v2 test-v23 py-test-v23 test-v24
make san tsan rust-test san-v2 tsan-v2 rust-test-v2 san-v23 tsan-v23 rust-test-v23 san-v24 tsan-v24 rust-test-v24
```

## License

Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE). Commercial dual-licensing is available for proprietary deployments; contact the repository maintainer.
