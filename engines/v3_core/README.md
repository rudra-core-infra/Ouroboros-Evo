# Ouroboros-Evo v3.1 — General Compressed Expression Micro-JIT Engine

A standalone, self-contained 4-language **General Compressed Expression Micro-JIT** that compiles arbitrary user-defined filter DAGs and multi-aggregates directly into sealed AVX-512F+DQ EVEX machine code in microseconds (zero LLVM cold-start) over a multi-type compressed columnar table (`i32` vertical FOR bit-packing + bit-exact `ALP f64` + Apache Arrow `NULL` validity bitmaps).

## Architecture (4 Languages)
1. **Zig `0.17.1`** (`src/v3_pack.zig`): 64B-aligned slab allocator, 512-row vertical 16-lane FOR bit-packer (`W=1..32`), Adaptive Lossless Floating-Point (`ALP f64`) encoder with sparse bit-exact `memcmp` exception lists (`NaN` payloads, `-0.0`, `±Inf`, subnormals), Apache Arrow validity bitmaps, and per-block `V3ZoneMap`.
2. **x86-64 System V Assembly** (`src/switch.S`): Sub-7ns cooperative fiber context switch (`.note.GNU-stack`).
3. **Rust `1.93.1`** (`src/v3_planner.rs`, `#![forbid(unsafe_op_in_unsafe_fn)]`): Fixed-size C-ABI DAG compiler (`V3ExprPlan`), exact ALP integer-domain pushdown, algebraic simplification, selectivity-ordered short-circuiting, FNV-1a plan sealing (`ouro_v3_verify_plan`), and exact scalar oracle (`ouro_v3_oracle`).
4. **C++20 / Clang `21`** (`include/v3_ir.h`, `include/v3_jit.hpp`): Direct-to-EVEX assembler (`memfd_create` `seals=0x7`, `rwx=0`, `mprotect=0`, CSPRNG constant blinding + 8-attempt gadget retry), 4-slot lock-free QSBR ring (`OURO_MAX_READERS=16`), portable `x86-64-v3` scalar fallback via `CPUID+XGETBV`, `EMIT_BITSET`, and multi-aggregate epilogues (`COUNT`, `SUM`, `MIN`, `MAX`, `SUM_PROD`).

## Build & Verify (AMD Ryzen 5 8600G Zen 4 WSL2)
```bash
sha256sum -c SHA256SUMS.txt
make clean
make rust-test
make test
make san
make tsan
make bench
make disasm
```

For portable x86-64-v3 CI environments:
```bash
make MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3 test rust-test
```

## Security Invariants
- Dual-mapped `memfd_create` (`MFD_CLOEXEC | MFD_ALLOW_SEALING`, `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` = `0x7`), `rwx=0`, `mprotect=0`.
- CSPRNG per-predicate constant blinding with forbidden-gadget scan (`0F05`, `CD80`, `0F34`, `0F0B`, `FFE0`) and 8-attempt re-blinding retry.
- FNV-1a plan seal verified before every JIT compilation and oracle invocation.
