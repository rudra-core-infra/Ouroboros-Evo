# Ouroboros-Evo v2.0 (Experiment 3 — Radix-Partitioned AVX-512F Hash Join)
# Permanent guarantees:
#   - CXX := clang++-21 (overrides GNU Make default g++)
#   - --target=x86_64-unknown-linux-gnu on ALL clang++-21 calls (0 ld.lld warnings)
#   - 0 warnings across C++20, Rust 1.93.1 (-D warnings), Zig 0.17.1, and x86-64 SysV Assembly

CXX      := clang++-21
RUSTC    := rustc
ZIG      := zig
AS       := clang++-21
TARGET   := x86_64-unknown-linux-gnu

MARCH    ?= znver4
RUST_CPU ?= znver4
ZIG_CPU  ?= znver4

CXXFLAGS  := --target=$(TARGET) -std=c++20 -O3 -march=$(MARCH) -flto=thin -fPIE -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS   := --target=$(TARGET) -fuse-ld=lld-21 -flto=thin -pie -pthread -Wl,-z,noexecstack
SANFLAGS  := --target=$(TARGET) -std=c++20 -O1 -g -march=$(MARCH) -fPIE -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Iinclude
TSANFLAGS := --target=$(TARGET) -std=c++20 -O1 -g -march=$(MARCH) -fPIE -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Iinclude

BUILD_DIR := build
LIB_ZIG   := $(BUILD_DIR)/libzig_arena.a
LIB_RUST  := $(BUILD_DIR)/libouro_hj.a
OBJ_SW    := $(BUILD_DIR)/switch.o

.PHONY: all test bench disasm san tsan rust-test clean zip

all: $(BUILD_DIR)/test_hj $(BUILD_DIR)/bench_hj

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB_ZIG): src/arena.zig | $(BUILD_DIR)
	$(ZIG) build-lib src/arena.zig -O ReleaseFast -mcpu=$(ZIG_CPU) -fPIC -femit-bin=$(LIB_ZIG)

$(LIB_RUST): src/hj_planner.rs src/supervisor.rs | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C linker-plugin-lto -C panic=abort -D warnings src/hj_planner.rs -o $(LIB_RUST)

$(OBJ_SW): src/switch.S | $(BUILD_DIR)
	$(AS) --target=$(TARGET) -c -fPIE src/switch.S -o $(OBJ_SW)

$(BUILD_DIR)/test_hj: tests/test_hj.cpp include/hj_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) tests/test_hj.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_hj: bench/bench_hj.cpp include/hj_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) bench/bench_hj.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

test: $(BUILD_DIR)/test_hj
	./$(BUILD_DIR)/test_hj

bench: $(BUILD_DIR)/bench_hj
	./$(BUILD_DIR)/bench_hj

rust-test: | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --test -O -C target-cpu=$(RUST_CPU) -D warnings src/hj_planner.rs -o $(BUILD_DIR)/rust_hj_tests
	./$(BUILD_DIR)/rust_hj_tests

san: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/hj_planner.rs -o $(BUILD_DIR)/libouro_hj_san.a
	$(CXX) $(SANFLAGS) tests/test_hj.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_hj_san.a $(LIB_ZIG) -fuse-ld=lld-21 -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_hj_san
	./$(BUILD_DIR)/test_hj_san

tsan: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/hj_planner.rs -o $(BUILD_DIR)/libouro_hj_tsan.a
	$(CXX) $(TSANFLAGS) tests/test_hj.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_hj_tsan.a $(LIB_ZIG) -fuse-ld=lld-21 -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_hj_tsan
	./$(BUILD_DIR)/test_hj_tsan

disasm: $(BUILD_DIR)/test_hj
	@mkdir -p $(BUILD_DIR)/bins
	./$(BUILD_DIR)/test_hj --dump-bins $(BUILD_DIR)/bins
	@for f in hj_allpass.bin hj_filtered.bin; do \
	  echo "=== $$f ==="; \
	  objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | head -n 95; \
	done
	@echo "=== EVEX VPGATHERDQ VERIFICATION ==="
	@for f in hj_allpass.bin hj_filtered.bin; do \
	  bad=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c "(bad)" || true); \
	  gth=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c vpgatherdq || true); \
	  rdi=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c "\[rdi" || true); \
	  echo "$$f: bad=$$bad vpgatherdq=$$gth rdi_loads=$$rdi"; \
	  test "$$bad" -eq 0 && test "$$gth" -ge 2; \
	done

clean:
	rm -rf $(BUILD_DIR) bench_hj.json

zip: clean
	cd .. && zip -r ouroboros-evo-v2-hashjoin.zip ouroboros-evo-v2-hashjoin -x "*/build/*" "*.o" "*.a" "*.json"
