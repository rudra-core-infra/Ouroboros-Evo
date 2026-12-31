# Ouroboros-Evo v2.3 — Ecosystem Layer

Zero-copy **Apache Arrow C Data Interface**, zero-dependency **Python package (`ouroboros-evo`)**, and **Zig per-morsel `max_key` Zone-Map `Top-K` pruning** fused into a 4-language shared library (`build/libouroboros_evo.so`).

## What's New in v2.3
- **Zero-Dependency Apache Arrow C Data Interface (`include/arrow_c_abi.h`, `src/arrow_bridge.cpp`):** Exact official `ArrowSchema` and `ArrowArray` C structs with strict zero-copy validation (`null_count == 0`, `offset == 0`, `n_buffers >= 2`, exact format string `"i"` / `"C"` / `"l"`, length checks).
- **Unified Raw + Arrow C-ABI (`include/ouroboros_capi.h`):**
  - `ouro_q6_exec` / `ouro_q6_arrow` — AVX-512F TPC-H Q6 Filter-Agg + Zig date zone maps + `kortestw` fast-skip
  - `ouro_hj_exec` / `ouro_hj_arrow` — Adaptive Dense Perfect-Hash (`vpgatherdd`) vs Direct vs Radix (`vpgatherdq`)
  - `ouro_topk_exec` / `ouro_topk_arrow` — AVX-512F `vpcmpd`/`kortestw` JIT + **Zig per-morsel `max_key` Zone-Map pruning**
- **Python Package (`python/ouroboros_evo/`):** Pure `ctypes` + Arrow C-ABI wrapper supporting **0-byte copy NumPy `ndarray`**, **PyArrow `pa.Array` (`_export_to_c`)**, and stdlib `array.array` with strict adversarial input guards.

## Build & Verify (AMD Ryzen 5 8600G Zen 4 WSL2)
```bash
make lib test py-test rust-test
make bench
make disasm
make san
make tsan
```

## Portable CI Build (`x86-64-v3`)
```bash
make MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3 lib test py-test
```

## Python Quickstart
```python
import numpy as np
import ouroboros_evo as oe

print(oe.version(), oe.has_avx512f())
keys = np.random.randint(-100000, 100000, size=1_000_000, dtype=np.int32)
payloads = np.arange(1_000_000, dtype=np.int32)
top_k, top_p = oe.topk(keys, payloads, k=10, threads=4, use_zonemap=True)
```
