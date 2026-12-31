# Ouroboros-Evo v1.0.0

**Ouroboros-Evo** is a **vectorized micro-JIT and live-patching SIMD compute/filter runtime** (not a general-purpose full-language VM). It compiles verified 64-instruction SSA DAG expressions over 8 `int32_t` SoA columns (`f0..f7`) directly into sealed, dual-mapped **AVX-512F EVEX** machine code with live **data-invariant specialization**, exact **`VPTERNLOGD` 3-input boolean truth-table superoptimization**, and a **lock-free 4-slot QSBR hot-swap ring**.

On AMD Ryzen 5 8600G (Zen 4) and AVX-512F CPUs it emits 2x-unrolled 32-lane dual-accumulator loops with `k2`-masked tails (`0..65`). On non-AVX-512 CPUs (including `x86-64-v3` CI runners) it falls back cleanly via runtime `CPUID + XGETBV` detection to an exact portable scalar DAG evaluator.

## 4-Language Architecture

| Language | File(s) | Role |
| :--- | :--- | :--- |
| **C++20** (`clang++-21`, LLVM 21.1.8) | `include/ir.h`, `include/evo_jit.hpp`, `include/expr_dsl.hpp`, `src/ouro_cli.cpp` | Sealed dual-mapped `memfd_create` cache, 2x-unrolled EVEX codegen, `VPTERNLOGD` emitter, CSPRNG constant blinding, QSBR registry, C-style expression DSL parser & CLI |
| **Rust** (`rustc 1.93.1`, `--edition=2021`) | `src/evo_superopt.rs`, `src/ternlog_superopt.rs`, `src/supervisor.rs` | `#![forbid(unsafe_op_in_unsafe_fn)]` bytecode verifier, algebraic/bitwise fixpoint superoptimizer + DCE, exact 3-input `VPTERNLOGD` truth-table synthesizer, formal equivalence gate, hysteresis supervisor |
| **Zig** (`zig 0.17.1`, `-fPIC`) | `src/arena.zig` | Lock-free 64-byte-aligned epoch arena (`callconv(.c)`) |
| **x86-64 SysV Assembly** | `src/switch.S` | Deterministic cooperative fiber context switcher (C++ ↔ Rust supervisor) |

## Quick Start

### Native Zen 4 / WSL2 (`clang++-21`, `ld.lld-21`, `rustc 1.93.1`, `zig 0.17.1`)

```bash
sha256sum -c SHA256SUMS.txt
make rust-test
make test
make fuzz
make disasm
make san
make tsan
make cli
make bench
```

### Portable Non-AVX-512 Build (e.g., CI / `x86-64-v3`)

```bash
make test MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
make fuzz MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
make cli  MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
```

## Expression DSL CLI (`ouro_cli`)

Supports `f0..f7`, decimal & `0x` hex `int32_t` literals, unary `~`/`-`/`+`, binary `* + - << >> > == != & ^ |`, ternary `cond ? a : b`, and nested `(...)` with standard C operator precedence:

```bash
# Exact 3-cone VPTERNLOGD chaos mixer + L3 benchmark
./build/ouro_cli --expr "((f0 & f1) | (~f0 & f2)) ^ (((f3 & f4) | (f4 & f5) | (f3 & f5)) + ((f6 ^ f7) | (f6 & ~f1)))" --bench

# Sparse guarded filter with machine-code hex dump
./build/ouro_cli --expr "(f0 & f1) != 0 ? ((f2 * f3 + f4 * f5) ^ (f6 - f7)) : 0" --dump-hex
```

## Dual Roofline Benchmarks (`make bench`)

`bench/bench_evo.cpp` writes `bench_results.json` with warmup + median of 5 runs:

- **Part A — L3-Resident Roofline**: 64K-element slab × 306 iterations (~20.05M records/thread), 1T & 4T across Sparse R1, Shock R2, Chaos R3, and `DAG-CHAOS-2`.
- **Part B — 720 MB DRAM Roofline**: 20M unique records (9 × 80 MB), 1T & 4T across `DAG-CHAOS-1`, `DAG-CHAOS-2`, Sparse R1, Shock R2, and Chaos R3.

> Note: Benchmark numbers generated inside shared cloud containers reflect sandbox `g++ 12.2.0` + AVX-512F vCPU contention. Run `make bench` natively on bare-metal / WSL2 Zen 4 (`clang++-21` ThinLTO) for canonical hardware measurements.

## Security Model

- **Strict `W^X`:** Dual-mapped `memfd_create` (`MFD_CLOEXEC | MFD_ALLOW_SEALING`) sealed with `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` (`0x7`). Zero `PROT_READ|PROT_WRITE|PROT_EXEC` pages and zero runtime `mprotect` transitions.
- **Gadget-Free Codegen:** CSPRNG (`getrandom`) XOR constant blinding, branch-displacement NOP padding (`F-12`), and full-buffer scan rejecting `0F 05`, `CD 80`, `0F 34`, `0F 0B`, and `FF E0`.
- **Verified Plans:** Every `EvoPlan` is hash-sealed and re-verified by `ouro_verify_evo_plan()` before code emission.
- **Two-Pass Forensic Audit:** See [`AUDIT.md`](AUDIT.md) for `F-01`–`F-15`.

## License

AGPL-3.0 — Copyright (c) 2026 Roshan Kumar / rudra-core-infra. See [`LICENSE`](LICENSE).
