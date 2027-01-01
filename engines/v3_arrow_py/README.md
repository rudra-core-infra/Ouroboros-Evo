# Ouroboros-Evo v3.3 — Unified C-ABI Shared Library, Zero-Copy Apache Arrow Bridge & Python Package

Version: `3.0.0` | License: `AGPL-3.0-only`

Ouroboros-Evo v3.3 fuses four languages into a single position-independent shared library (`build/libouroboros_v3.so`):

1. **Zig 0.17.1** (`src/v3_pack.zig`): 16-lane vertical FastLanes bit-packer (`i32`), lossless ALP `f64` encoder with sparse IEEE-754 exceptions (`NaN`, `-0.0`, `±Inf`), and Dictionary + FSST string encoder (`<= 65,536` entries, `<= 255` symbols + `0xFF` escape). Uses `@splat(0)` everywhere and lowercase `callconv(.c)`.
2. **x86-64 System V Assembly** (`src/switch.S`): sub-7ns cooperative fiber switch with `.note.GNU-stack`.
3. **Rust 1.93.1** (`src/v3_planner.rs`): `#![forbid(unsafe_op_in_unsafe_fn)]` expression planner, zero-decode string predicate lowering (`EQ`, `NE`, `IN_SET`, `PREFIX`), boolean DAG constant folding, FNV-1a plan sealing, and exact scalar oracle.
4. **C++20 / Clang 21** (`include/v3_jit.hpp`, `src/v3_arrow_bridge.cpp`, `src/v3_capi.cpp`): Zero-dependency Apache Arrow C Data Interface (`ArrowSchema`/`ArrowArray`) supporting `"i"`, `"g"`, `"u"`, `"U"`, native `NULL` validity bitmap shifting, and non-zero `offset` slices; sealed `memfd_create` (`seals=0x7`, `rwx=0`, `mprotect=0`, 8-attempt CSPRNG gadget retry) AVX-512F+DQ EVEX micro-JIT with portable `x86-64-v3` scalar fallback.

## Quick Build (Ryzen 5 8600G Zen 4)

```bash
make lib test py-test
make bench-py
make san tsan rust-test disasm
```

Portable CI override:
```bash
make lib test py-test MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3
```

## Python Drop-In API

```python
import ouroboros_evo_v3 as oe

with oe.pack(pa_table) as tbl:
    res = tbl.query(
        where="region LIKE 'US-%' & cat IN ('ELECTRONICS', 'BOOKS') & qty >= 20",
        aggs=["COUNT", "SUM_PROD(qty, disc)"],
        threads=4,
    )
    bm, matched = tbl.filter_bitset("price >= 10.0 & region IS NOT NULL", threads=4)
    groups = tbl.groupby("grp", value="qty", where="region LIKE 'US-%'", threads=4)
    top = tbl.topk("qty", k=100, where="cat == 'BOOKS'", threads=4, use_zonemap=True)
```
