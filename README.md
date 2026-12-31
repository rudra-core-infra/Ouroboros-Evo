# Ouroboros-Evo v1.0.0

[[https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml/badge.svg]](https://github.com/rudra-core-infra/Ouroboros-Evo/actions/workflows/ci.yml)
[https://img.shields.io/badge/License-AGPL%203.0-blue.svg]
[https://img.shields.io/badge/Forensic%20Audit-F--01..F--15%20Closed-brightgreen.svg]
[https://img.shields.io/badge/LLVM-21.1.8%20%7C%20Rust%201.93.1%20%7C%20Zig%200.17.1-orange.svg]

**Ouroboros-Evo** is a **zero-pause, 4-language vectorized micro-JIT and live-patching SIMD compute/filter runtime** (not a general-purpose full-language VM). It compiles verified 64-instruction SSA DAG expressions over 8 `int32_t` SoA columns (`f0..f7`) directly into sealed, dual-mapped **AVX-512F EVEX** machine code with live **data-invariant specialization**, exact **`VPTERNLOGD` 3-input boolean truth-table superoptimization**, and a **lock-free 4-slot QSBR hot-swap ring**.

On AMD Ryzen 5 8600G (Zen 4) and AVX-512F CPUs it emits 2x-unrolled 32-lane dual-accumulator loops with `k2`-masked tails (`0..65`). On non-AVX-512 CPUs (including `x86-64-v3` CI runners) it falls back cleanly via runtime `CPUID + XGETBV` detection to an exact portable scalar DAG evaluator.

## Architecture (4-Language Symbiosis)

```mermaid
flowchart LR
    DSL["C-Style Expression DSL<br/>(expr_dsl.hpp)"] --> RUST["Rust 1.93.1 Verifier<br/>& VPTERNLOGD Superoptimizer"]
    RUST -->|"Verified EvoPlan<br/>(hash-sealed)"| JIT["C++20 EVEX Emitter<br/>(Sealed memfd W^X, 0x7)"]
    JIT -->|"Atomic Release"| QSBR["4-Slot Lock-Free QSBR Ring<br/>(0 Mutexes, mprotect=0)"]
    QSBR <-->|"6.68 ns Fiber Switch<br/>(switch.S)"| SUP["Rust Live Profiler<br/>& Hysteresis Supervisor"]
    ZIG["Zig 0.17.1 Epoch Arena<br/>(64B-aligned, -fPIC)"] -.->|"Slabs & Stacks"| JIT
    ZIG -.-> SUP
```

| Language | File(s) | Role |
| :--- | :--- | :--- |
| **C++20** (`clang++-21`, LLVM 21.1.8) | `include/ir.h`, `include/evo_jit.hpp`, `include/expr_dsl.hpp`, `src/ouro_cli.cpp` | Sealed dual-mapped `memfd_create` cache, 2x-unrolled EVEX codegen, `VPTERNLOGD` emitter, CSPRNG constant blinding, QSBR registry, C-style expression DSL parser & CLI |
| **Rust** (`rustc 1.93.1`, `--edition=2021`) | `src/evo_superopt.rs`, `src/ternlog_superopt.rs`, `src/supervisor.rs` | `#![forbid(unsafe_op_in_unsafe_fn)]` bytecode verifier, algebraic/bitwise fixpoint superoptimizer + DCE, exact 3-input `VPTERNLOGD` truth-table synthesizer, formal equivalence gate, hysteresis supervisor |
| **Zig** (`zig 0.17.1`, `-fPIC`) | `src/arena.zig` | Lock-free 64-byte-aligned epoch arena (`callconv(.c)`) |
| **x86-64 SysV Assembly** | `src/switch.S` | Deterministic cooperative fiber context switcher (C++ ↔ Rust supervisor) |

## Why Not Just Use `clang -O3`, LLVM JIT, or eBPF?

| Dimension | Static `clang -O3` | LLVM / Full-IR JIT | Linux eBPF | **Ouroboros-Evo v1.0.0** |
| :--- | :--- | :--- | :--- | :--- |
| **Compile Latency** | Offline (AOT) | ~50–200 ms | Kernel verifier | **~10–45 µs** (live EVEX emit) |
| **Live Data Specialization** | Worst-case only | Rare / slow tier-up | No | **Per-vector guard + 6.68 ns fiber deopt (`3.53×` vs `-O3`)** |
| **User-Space AVX-512 `VPTERNLOGD`** | Static patterns | Static patterns | Kernel-bound | **Live 3-input truth-table synthesis (`35 → 16 insns`)** |
| **Live Hot-Swap & W^X** | Requires redeploy | Usually `mprotect` | BPF map/prog swap | **Sealed dual-map `memfd` (`0x7`), `mprotect=0`, 4-slot QSBR** |

## Real Silicon Proof: Synthesized `VPTERNLOGD` Disassembly

Live `objdump -D -b binary -m i386:x86-64 -M intel build/bins/chaos1_v3.bin` emitted by Ouroboros-Evo on Ryzen 5 8600G — 2×-unrolled across `zmm0..zmm15` with zero inner-loop `[rdi` reloads:

```asm
88:  62 f3 75 48 25 c2 ca    vpternlogd zmm0,zmm1,zmm2,0xca    ; Mux cone collapsed
8f:  62 53 35 48 25 c2 ca    vpternlogd zmm8,zmm9,zmm10,0xca
c4:  62 f3 65 48 25 d4 e8    vpternlogd zmm2,zmm3,zmm4,0xe8    ; Majority cone collapsed
cb:  62 53 25 48 25 d4 e8    vpternlogd zmm10,zmm11,zmm12,0xe8
f0:  62 f3 65 48 25 cc 6e    vpternlogd zmm1,zmm3,zmm4,0x6e    ; Asymmetric mixer collapsed
f7:  62 53 25 48 25 cc 6e    vpternlogd zmm9,zmm11,zmm12,0x6e
```

## Verified Bare-Metal Zen 4 Benchmarks (AMD Ryzen 5 8600G)

Measured with `make bench` (warmup + median of 5 runs) on **Triple LLVM `21.1.8`** (`clang++-21 -O3 -march=znver4 -flto=thin` + `ld.lld-21` + `rustc 1.93.1`) and **`zig 0.17.1`**, against a `__restrict__` static C++20 `-O3` baseline:

| Suite | Workload | Threads | Static `clang++-21 -O3` | **Ouroboros-Evo v1.0.0** | Speedup | DAG (`VPTERNLOGD`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **L3-64K** | Sparse R1 (99.6%) | 1T | 0.294 ns (3.40 G/s) | **0.083 ns (12.00 G/s)** | **3.53×** | `18 → 2` |
| **L3-64K** | Shock R2 (`f3=0, f5=8`) | 4T | 0.127 ns (7.86 G/s) | **0.109 ns (9.18 G/s)** | **1.17×** | `18 → 14` |
| **L3-64K** | `DAG-CHAOS-2` (Pure Chaos) | 4T | 0.137 ns (7.31 G/s) | **0.120 ns (8.32 G/s)** | **1.14×** | `35 → 16` (`5 vpternlogd`) |
| **L3-64K** | Chaos R3 (Pure Chaos) | 4T | 0.128 ns (7.83 G/s) | **0.114 ns (8.74 G/s)** | **1.12×** | `18 → 18` |
| **DRAM 20M (720 MB)** | Sparse R1 (99.6%) | 1T | 1.004 ns (1.00 G/s) | **0.525 ns (1.91 G/s)** | **1.91×** | `18 → 2` |
| **DRAM 20M (720 MB)** | Sparse R1 (99.6%) | 4T | 0.803 ns (1.24 G/s) | **0.419 ns (2.39 G/s)** | **1.92×** | `18 → 2` |
| **DRAM 20M (720 MB)** | `DAG-CHAOS-1` (Pure Chaos) | 1T | 1.184 ns (0.84 G/s) | **1.163 ns (0.86 G/s)** | **1.02×** | `24 → 14` (`3 vpternlogd`) |
| **DRAM 20M (720 MB)** | `DAG-CHAOS-2` (Pure Chaos) | 1T | 1.117 ns (0.90 G/s) | **1.096 ns (0.91 G/s)** | **1.02×** | `35 → 16` (`5 vpternlogd`) |

All verification gates pass with **0 compiler/linker warnings** across all 4 toolchains: `100,000/100,000` adversarial fuzz rejections, `64/64` JIT-spray clean, `256/256` differential DAGs across tails `0..65` (`134` live `vpternlogd`, `0` mismatches, `0` gadget leaks), `626M+` concurrent 4-thread QSBR records (`0` torn reads), ASan+UBSan, ThreadSanitizer (`0` data races), and Rust unit tests (`4/4`).

## Interactive Expression DSL CLI (`ouro_cli`)

```text
$ ./build/ouro_cli --expr "((f0 & f1) | (~f0 & f2)) ^ (((f3 & f4) | (f4 & f5) | (f3 & f5)) + ((f6 ^ f7) | (f6 & ~f1)))" --bench
Ouroboros-Evo v1.0.0 CLI
  backend       : AVX-512F EVEX (memfd dual-map)
  seals         : 0x7
  dag insns     : 24 -> 14
  vpternlogd    : 3 (ops collapsed: 10) [0xCA, 0xE8, 0x6E]
  code size     : 578 bytes
  compile time  : 32392 ns (swap: 1170 ns)
  gadget scan   : PASS (0 leaks) (0F05/CD80/0F34/0F0B/FFE0)
  oracle check  : PASS (4096/4096 bit-exact)
  L3 benchmark  : 0.322 ns/rec (3.10 Gevals/s, 64K slab x 306 iters, median of 5)
```

Supports `f0..f7`, decimal & `0x` hex `int32_t` literals, unary `~`/`-`/`+`, binary `* + - << >> > == != & ^ |`, ternary `cond ? a : b`, and nested `(...)` with standard C operator precedence. Add `--dump-hex` to print the raw emitted machine code.

## Quick Start

```bash
# Native Zen 4 / WSL2 (clang++-21, ld.lld-21, rustc 1.93.1, zig 0.17.1)
sha256sum -c SHA256SUMS.txt
make rust-test && make test && make fuzz && make disasm && make san && make tsan && make cli && make bench

# Portable non-AVX-512 CI build (x86-64-v3)
make test fuzz cli san tsan rust-test MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
```

## Security Model

- **Strict `W^X`:** Dual-mapped `memfd_create` (`MFD_CLOEXEC | MFD_ALLOW_SEALING`) sealed with `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` (`0x7`). Zero `PROT_READ|PROT_WRITE|PROT_EXEC` pages and zero runtime `mprotect` transitions.
- **Gadget-Free Codegen:** CSPRNG (`getrandom`) XOR constant blinding, branch-displacement NOP padding (`F-12`), and full-buffer scan rejecting `0F 05`, `CD 80`, `0F 34`, `0F 0B`, and `FF E0`.
- **Verified Plans:** Every `EvoPlan` is hash-sealed and re-verified by `ouro_verify_evo_plan()` before code emission.
- **Two-Pass Forensic Audit:** See [`AUDIT.md`](AUDIT.md) for `F-01`–`F-15`.

## Roadmap (`v2.0`)

- Fused vectorized Scan + Filter + Aggregation (`SUM`/`COUNT`/`MIN`/`MAX` + lock-free AVX-512 Hash Group-By) targeting live **100M-row TPC-H Q6 & Q1** benchmarks against DuckDB and static `-O3`.
- Zero-copy Apache Arrow C-Data Interface and continuous background stochastic superoptimization.

## License

**GNU AGPL v3.0** — Copyright (c) 2026 Roshan Kumar / `rudra-core-infra`. See `LICENSE`. Commercial dual-licensing for closed-source / SaaS deployments is available upon inquiry via GitHub.
