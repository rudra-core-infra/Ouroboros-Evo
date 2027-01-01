# Ouroboros-Evo v1.0.0 — Unified 4-Language Flagship Build System
# Permanent guarantees:
#   - CXX := clang++-21 (overrides GNU Make default g++)
#   - --target=x86_64-unknown-linux-gnu on ALL clang++-21 calls (0 ld.lld target-triple warnings vs Rust)
#   - 0 warnings across C++20, Rust 1.93.1 (-D warnings), Zig 0.17.1, and x86-64 SysV Assembly

CXX      := clang++-21
RUSTC    := rustc
ZIG      := zig
AS       := clang++-21
TARGET   := x86_64-unknown-linux-gnu

MARCH    ?= znver4
RUST_CPU ?= znver4
ZIG_CPU  ?= znver4
# Portable non-AVX-512 CI override:
#   make test MARCH=x86-64-v3 RUST_CPU=x86-64-v3 ZIG_CPU=x86_64_v3

CXXFLAGS  := --target=$(TARGET) -std=c++20 -O3 -march=$(MARCH) -flto=thin -fPIE -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS   := --target=$(TARGET) -fuse-ld=lld-21 -flto=thin -pie -pthread -Wl,-z,noexecstack
SANFLAGS  := --target=$(TARGET) -std=c++20 -O1 -g -march=$(MARCH) -fPIE -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Iinclude
TSANFLAGS := --target=$(TARGET) -std=c++20 -O1 -g -march=$(MARCH) -fPIE -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Iinclude

BUILD_DIR := build
LIB_ZIG   := $(BUILD_DIR)/libzig_arena.a
LIB_RUST  := $(BUILD_DIR)/libouro_evo.a
OBJ_SW    := $(BUILD_DIR)/switch.o

.PHONY: all test fuzz cli bench disasm san tsan rust-test clean zip

all: $(BUILD_DIR)/test_evo $(BUILD_DIR)/fuzz_evo $(BUILD_DIR)/ouro_cli $(BUILD_DIR)/bench_evo

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB_ZIG): src/arena.zig | $(BUILD_DIR)
	$(ZIG) build-lib src/arena.zig -O ReleaseFast -mcpu=$(ZIG_CPU) -fPIC -femit-bin=$(LIB_ZIG)

$(LIB_RUST): src/evo_superopt.rs src/ternlog_superopt.rs src/supervisor.rs | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C linker-plugin-lto -C panic=abort -D warnings src/evo_superopt.rs -o $(LIB_RUST)

$(OBJ_SW): src/switch.S | $(BUILD_DIR)
	$(AS) --target=$(TARGET) -c -fPIE src/switch.S -o $(OBJ_SW)

$(BUILD_DIR)/test_evo: tests/test_evo.cpp include/evo_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) tests/test_evo.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

$(BUILD_DIR)/fuzz_evo: tests/fuzz_evo.cpp include/evo_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) tests/fuzz_evo.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

$(BUILD_DIR)/ouro_cli: src/ouro_cli.cpp include/expr_dsl.hpp include/evo_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) src/ouro_cli.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_evo: bench/bench_evo.cpp include/evo_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) bench/bench_evo.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

test: $(BUILD_DIR)/test_evo
	./$(BUILD_DIR)/test_evo

fuzz: $(BUILD_DIR)/fuzz_evo
	./$(BUILD_DIR)/fuzz_evo

cli: $(BUILD_DIR)/ouro_cli
	./$(BUILD_DIR)/ouro_cli --expr "((f0 & f1) | (~f0 & f2)) ^ (((f3 & f4) | (f4 & f5) | (f3 & f5)) + ((f6 ^ f7) | (f6 & ~f1)))" --bench

bench: $(BUILD_DIR)/bench_evo
	./$(BUILD_DIR)/bench_evo

rust-test: | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --test -O -C target-cpu=$(RUST_CPU) -D warnings src/evo_superopt.rs -o $(BUILD_DIR)/rust_tests
	./$(BUILD_DIR)/rust_tests

san: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/evo_superopt.rs -o $(BUILD_DIR)/libouro_evo_san.a
	$(CXX) $(SANFLAGS) tests/test_evo.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_evo_san.a $(LIB_ZIG) -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_evo_san
	$(CXX) $(SANFLAGS) tests/fuzz_evo.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_evo_san.a $(LIB_ZIG) -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/fuzz_evo_san
	./$(BUILD_DIR)/test_evo_san
	./$(BUILD_DIR)/fuzz_evo_san

tsan: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/evo_superopt.rs -o $(BUILD_DIR)/libouro_evo_tsan.a
	$(CXX) $(TSANFLAGS) tests/test_evo.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_evo_tsan.a $(LIB_ZIG) -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_evo_tsan
	./$(BUILD_DIR)/test_evo_tsan

disasm: $(BUILD_DIR)/test_evo
	@mkdir -p $(BUILD_DIR)/bins
	./$(BUILD_DIR)/test_evo --dump-bins $(BUILD_DIR)/bins
	@for f in chaos1_v3.bin chaos2_v3.bin dag1_tier1.bin dag1_evoA.bin dag1_evoB.bin; do \
	  echo "=== $$f ==="; \
	  objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | head -n 65; \
	done
	@echo "=== VPTERNLOGD VERIFICATION ==="
	@c1=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/chaos1_v3.bin | grep -c vpternlogd || true); \
	 c2=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/chaos2_v3.bin | grep -c vpternlogd || true); \
	 echo "chaos1_v3.bin vpternlogd count: $$c1"; \
	 echo "chaos2_v3.bin vpternlogd count: $$c2"; \
	 test "$$c1" -ge 3 && test "$$c2" -ge 5

clean:
	rm -rf $(BUILD_DIR) bench_results.json

zip: clean
	cd .. && zip -r ouroboros-evo-v1.0.0.zip ouroboros-evo-v1.0.0 -x "*/build/*" "*.o" "*.a" "*.json"

# --- Ouroboros-Evo v2.0 OLAP Pillars (TPC-H Q6, TPC-H Q1, Radix Hash Join) ---
V2_DIRS := engines/tpch_q6 engines/tpch_q1 engines/hash_join
V2_ARGS := MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

.PHONY: test-v2 bench-v2 san-v2 tsan-v2 rust-test-v2 clean-v2

rust-test-v2:
	@for d in $(V2_DIRS); do echo "=== [rust-test] $$d ==="; $(MAKE) -C $$d rust-test RUST_CPU=$(RUST_CPU) || exit 1; done

test-v2:
	@for d in $(V2_DIRS); do echo "=== [test] $$d ==="; $(MAKE) -C $$d test $(V2_ARGS) || exit 1; done

bench-v2:
	@for d in $(V2_DIRS); do echo "=== [bench] $$d ==="; $(MAKE) -C $$d bench $(V2_ARGS) || exit 1; done

san-v2:
	@for d in $(V2_DIRS); do echo "=== [san] $$d ==="; $(MAKE) -C $$d san $(V2_ARGS) || exit 1; done

tsan-v2:
	@for d in $(V2_DIRS); do echo "=== [tsan] $$d ==="; $(MAKE) -C $$d tsan $(V2_ARGS) || exit 1; done

clean-v2:
	@for d in $(V2_DIRS); do $(MAKE) -C $$d clean || exit 1; done

# --- Ouroboros-Evo v2.3 Unified C-ABI, Arrow C Data Interface & Python Package ---
.PHONY: test-v23 san-v23 tsan-v23 rust-test-v23 py-test-v23 clean-v23

test-v23:
	$(MAKE) -C engines/arrow_capi lib test MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

san-v23:
	$(MAKE) -C engines/arrow_capi san MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

tsan-v23:
	$(MAKE) -C engines/arrow_capi tsan MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

rust-test-v23:
	$(MAKE) -C engines/arrow_capi rust-test RUST_CPU=$(RUST_CPU)

py-test-v23:
	PYTHONPATH=engines/arrow_capi/python LD_LIBRARY_PATH=engines/arrow_capi/build python3 engines/arrow_capi/tests/test_python.py

clean-v23:
	$(MAKE) -C engines/arrow_capi clean

# --- Ouroboros-Evo v2.4 Vertical Bit-Packed Compressed Column Engine ---
.PHONY: test-v24 bench-v24 san-v24 tsan-v24 rust-test-v24 clean-v24

test-v24:
	$(MAKE) -C engines/bitpack test MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

bench-v24:
	$(MAKE) -C engines/bitpack bench MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

san-v24:
	$(MAKE) -C engines/bitpack san MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

tsan-v24:
	$(MAKE) -C engines/bitpack tsan MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

rust-test-v24:
	$(MAKE) -C engines/bitpack rust-test RUST_CPU=$(RUST_CPU)

clean-v24:
	$(MAKE) -C engines/bitpack clean

# --- Ouroboros-Evo v3.0 General Compressed Expression Micro-JIT & Arrow Engine ---
.PHONY: test-v3 san-v3 tsan-v3 rust-test-v3 py-test-v3 clean-v3

test-v3:
	$(MAKE) -C engines/v3_core test MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	$(MAKE) -C engines/v3_strings test MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	$(MAKE) -C engines/v3_arrow_py test MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

san-v3:
	$(MAKE) -C engines/v3_core san MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	$(MAKE) -C engines/v3_strings san MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	$(MAKE) -C engines/v3_arrow_py san MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

tsan-v3:
	$(MAKE) -C engines/v3_core tsan MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	$(MAKE) -C engines/v3_strings tsan MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	$(MAKE) -C engines/v3_arrow_py tsan MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)

rust-test-v3:
	$(MAKE) -C engines/v3_core rust-test RUST_CPU=$(RUST_CPU)
	$(MAKE) -C engines/v3_strings rust-test RUST_CPU=$(RUST_CPU)
	$(MAKE) -C engines/v3_arrow_py rust-test RUST_CPU=$(RUST_CPU)

py-test-v3:
	$(MAKE) -C engines/v3_arrow_py lib MARCH=$(MARCH) RUST_CPU=$(RUST_CPU) ZIG_CPU=$(ZIG_CPU)
	OURO_V3_LIB=$(CURDIR)/engines/v3_arrow_py/build/libouroboros_v3.so PYTHONPATH=$(CURDIR)/engines/v3_arrow_py/python python3 engines/v3_arrow_py/tests/test_python_v3.py

clean-v3:
	$(MAKE) -C engines/v3_core clean
	$(MAKE) -C engines/v3_strings clean
	$(MAKE) -C engines/v3_arrow_py clean
