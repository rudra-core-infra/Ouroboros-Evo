# Ouroboros-Evo v1.0.0 — Forensic Engineering Audit (`F-01`–`F-15`)

Two-pass zero-trust forensic register covering every issue discovered and permanently resolved across **Ouroboros-JIT v1.0.0** and **Ouroboros-Evo Experiments 1–3 → v1.0.0**.

## Pass 1 — Core Runtime, ABI, Sanitizers & Toolchain (`F-01`–`F-11`)

| ID | Sev | Component | Finding | Permanent Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **F-01** | P0 | `include/evo_jit.hpp` | Under Clang 21 `-fsanitize=address,undefined`, `-fsanitize=function` reads `[rx_view - 8]` on indirect calls into raw `memfd` JIT pages, causing a `SEGV`. | Annotated all raw JIT call sites with `OURO_NO_SAN_FN` (`__attribute__((no_sanitize("function")))`) so full ASan+UBSan remains enabled everywhere else. |
| **F-02** | P1 | `Makefile` | `CXX ?= clang++-21` was silently overridden by GNU Make's built-in `CXX=g++` default. | Switched to unconditional `CXX := clang++-21` across all release Makefiles. |
| **F-03** | P3 | `src/supervisor.rs` | `rustc 1.93.1` emitted `warning: #[inline] is ignored on externally exported functions`. | Removed `#[inline(always)]` on `#[no_mangle] pub extern "C"` exports; ThinLTO inlines automatically with `-D warnings` clean. |
| **F-04** | P1 | `Makefile` | Omitting `--target=x86_64-unknown-linux-gnu` on `clang++-21` triggered an `ld.lld-21` target-triple mismatch warning against Rust staticlibs. | Passed `--target=x86_64-unknown-linux-gnu` on every `clang++-21` compile, assemble, and link command (0 linker warnings). |
| **F-05** | P2 | `include/evo_jit.hpp` | Experiment 1 reloaded column base pointers from `[rdi + disp]` inside the hot loop, wasting load-port slots and inflating code size. | Hoisted active base pointers once in the prologue into callee-saved GPRs (`rbx/rbp/r12..r15/r8/rdx`), eliminating hot-loop `[rdi` reloads. |
| **F-06** | P1 | `src/evo_superopt.rs` | Experiment 2's initial plan-building path risked mutating `EvoPlan::tier` after computing `plan_hash`, failing `ouro_verify_evo_plan` (`rc=17`). | Set `pl.tier = OURO_TIER_EVO_SPEC` strictly before computing `plan_hash` and enforcing the formal equivalence gate. |
| **F-07** | P1 | `src/ternlog_superopt.rs` | Truth-table synthesis passed `input_count=3` even for 1- or 2-input cones with padded duplicate slots, risking incorrect bit ordering. | Passed actual unique input count `f_len` to both `synthesize_imm8` and `verify_cone_exact`. |
| **F-08** | P1 | `include/evo_jit.hpp` | The 16-lane fallback tail emitted `orig_prog` instead of `opt_prog` for guardless `OP_TERNLOG` plans, dropping superoptimization on tail lanes. | Changed tail selection to `const OuroProgram& tail_prog = is_guardless ? opt_prog : orig_prog;`. |
| **F-09** | P1 | `include/evo_jit.hpp` | Inner-loop `add [r10+0x10], 1` / `2` caused a store-to-load forwarding stall on every 16/32-lane iteration (`inner_r10_rmw > 0`). | Removed `[r10+0x10]` RMWs from both hot loops and computed `total_vecs += (rsi + 15) >> 4` once in the epilogue (`inner_r10_rmw = 0`). |
| **F-10** | P1 | `src/arena.zig` | Cross-language linking required explicit PIC codegen on Zig staticlib builds under `-fPIE` / `-pie`. | Added `-fPIC` and `callconv(.c)` to `zig build-lib` invocation. |
| **F-11** | P1 | `include/evo_jit.hpp` | Raw `memfd_create` mappings must guarantee strict `W^X` with zero `mprotect` transitions and immutable backing size. | Sealed backing fd with `MFD_CLOEXEC | MFD_ALLOW_SEALING` and `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` (`0x7`), dual-mapped `PROT_READ|PROT_WRITE` and `PROT_READ|PROT_EXEC` (`rwx=0`, `mprotect=0`). |

## Pass 2 — Branch Encoding, CI Pinning & Test Integrity (`F-12`–`F-15`)

| ID | Sev | Component | Finding | Permanent Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **F-12** | P0 | `include/evo_jit.hpp` | A relative `jcc`/`jmp` displacement whose encoded bytes start with `0x05` immediately after `0x0F` (`0F 8x 05 ...`) or contains `0F 05` / `CD 80` / `0F 34` / `0F 0B` / `FF E0` creates a forbidden byte-pair gadget inside executable pages. | Added `is_rel32_gadget_free()` and NOP-padding retry for relative branches plus full-buffer `contains_forbidden_pair_bytes()` gate inside `DualMappedCache::write_slot()`. |
| **F-13** | P2 | `.github/workflows/ci.yml` | Floating Rust toolchain tags in CI risk introducing new lint warnings or LLVM version drift relative to Clang 21. | Pinned CI to `dtolnay/rust-toolchain@1.93.1` matching the verified WSL2 toolchain. |
| **F-14** | P2 | `.github/workflows/ci.yml`, `Makefile` | Zig uses underscores (`x86_64_v3`) rather than hyphens (`x86-64-v3`) for `-mcpu=`. | Explicitly set `ZIG_CPU: x86_64_v3` in CI and documented the portable override in `Makefile`. |
| **F-15** | P2 | `tests/test_evo.cpp` | The 10M stream oracle spot-check set `rb.len = 1;` before calling `ouro_eval_dag_i32(&dag1, &rb, i, &exp);` and ignored its return code. | Fixed to `rb.len = len;` and asserted `ouro_eval_dag_i32(&dag1, &rb, i, &exp) == OURO_OK && batch.out[i] == exp`. |

## Security & Verification Summary

- **RWX Pages:** `0` (`memfd_create` sealed dual-mapping, `seals = 0x7`, `mprotect = 0`).
- **Gadget Scan:** `0` leaks across `0F05`, `CD80`, `0F34`, `0F0B`, `FFE0` (including 64 adversarial JIT-spray immediates in `fuzz_evo`).
- **Compiler Hygiene:** `-Wall -Wextra -Wpedantic` (C++20), `#![forbid(unsafe_op_in_unsafe_fn)]` + `-D warnings` (Rust 1.93.1), `-O ReleaseFast -fPIC` (Zig 0.17.1).
- **Concurrency:** 4-slot 64-byte isolated QSBR ring with `seq_cst` StoreLoad-safe epoch handshake (TSan-ready; verify on native WSL2).
