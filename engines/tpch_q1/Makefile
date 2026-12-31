# Ouroboros-Evo v2.0 (Experiment 2 — 100M-Row TPC-H Q1 Group-By Kernel)
# Permanent guarantees:
#   - CXX := clang++-21 (overrides GNU Make default g++)
#   - --target=x86_64-unknown-linux-gnu on ALL clang++-21 calls (0 ld.lld target-triple warnings)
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
LIB_RUST  := $(BUILD_DIR)/libouro_q1.a
OBJ_SW    := $(BUILD_DIR)/switch.o

.PHONY: all test bench disasm san tsan rust-test clean zip

all: $(BUILD_DIR)/test_q1 $(BUILD_DIR)/bench_q1

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB_ZIG): src/arena.zig | $(BUILD_DIR)
	$(ZIG) build-lib src/arena.zig -O ReleaseFast -mcpu=$(ZIG_CPU) -fPIC -femit-bin=$(LIB_ZIG)

$(LIB_RUST): src/q1_planner.rs src/supervisor.rs | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C linker-plugin-lto -C panic=abort -D warnings src/q1_planner.rs -o $(LIB_RUST)

$(OBJ_SW): src/switch.S | $(BUILD_DIR)
	$(AS) --target=$(TARGET) -c -fPIE src/switch.S -o $(OBJ_SW)

$(BUILD_DIR)/test_q1: tests/test_q1.cpp include/q1_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) tests/test_q1.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_q1: bench/bench_q1.cpp include/q1_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) bench/bench_q1.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

test: $(BUILD_DIR)/test_q1
	./$(BUILD_DIR)/test_q1

bench: $(BUILD_DIR)/bench_q1
	./$(BUILD_DIR)/bench_q1

rust-test: | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --test -O -C target-cpu=$(RUST_CPU) -D warnings src/q1_planner.rs -o $(BUILD_DIR)/rust_q1_tests
	./$(BUILD_DIR)/rust_q1_tests

san: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/q1_planner.rs -o $(BUILD_DIR)/libouro_q1_san.a
	$(CXX) $(SANFLAGS) tests/test_q1.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_q1_san.a $(LIB_ZIG) -fuse-ld=lld-21 -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_q1_san
	./$(BUILD_DIR)/test_q1_san

tsan: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/q1_planner.rs -o $(BUILD_DIR)/libouro_q1_tsan.a
	$(CXX) $(TSANFLAGS) tests/test_q1.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_q1_tsan.a $(LIB_ZIG) -fuse-ld=lld-21 -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_q1_tsan
	./$(BUILD_DIR)/test_q1_tsan

disasm: $(BUILD_DIR)/test_q1
	@mkdir -p $(BUILD_DIR)/bins
	./$(BUILD_DIR)/test_q1 --dump-bins $(BUILD_DIR)/bins
	@for f in q1_allpass.bin q1_filtered_noskip.bin q1_filtered_skip.bin; do \
	  echo "=== $$f ==="; \
	  objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | head -n 90; \
	done
	@echo "=== EVEX VERIFICATION ==="
	@for f in q1_allpass.bin q1_filtered_noskip.bin q1_filtered_skip.bin; do \
	  bad=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c "(bad)" || true); \
	  mul=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c vpmuldq || true); \
	  ml=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c vpmulld || true); \
	  rdi=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c "\[rdi" || true); \
	  echo "$$f: bad=$$bad vpmuldq=$$mul vpmulld=$$ml rdi_loads=$$rdi"; \
	  test "$$bad" -eq 0 && test "$$mul" -ge 4 && test "$$ml" -ge 1; \
	done

clean:
	rm -rf $(BUILD_DIR) bench_q1.json

zip: clean
	cd .. && zip -r ouroboros-evo-v2-tpchq1.zip ouroboros-evo-v2-tpchq1 -x "*/build/*" "*.o" "*.a" "*.json"
