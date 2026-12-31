# Ouroboros-Evo v2.0 (Experiment 1 — 100M-Row TPC-H Q6 Fused Execution Kernel)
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
LIB_RUST  := $(BUILD_DIR)/libouro_q6.a
OBJ_SW    := $(BUILD_DIR)/switch.o

.PHONY: all test bench disasm san tsan rust-test clean zip

all: $(BUILD_DIR)/test_q6 $(BUILD_DIR)/bench_q6

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB_ZIG): src/arena.zig | $(BUILD_DIR)
	$(ZIG) build-lib src/arena.zig -O ReleaseFast -mcpu=$(ZIG_CPU) -fPIC -femit-bin=$(LIB_ZIG)

$(LIB_RUST): src/q6_planner.rs src/supervisor.rs | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C linker-plugin-lto -C panic=abort -D warnings src/q6_planner.rs -o $(LIB_RUST)

$(OBJ_SW): src/switch.S | $(BUILD_DIR)
	$(AS) --target=$(TARGET) -c -fPIE src/switch.S -o $(OBJ_SW)

$(BUILD_DIR)/test_q6: tests/test_q6.cpp include/q6_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) tests/test_q6.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_q6: bench/bench_q6.cpp include/q6_jit.hpp include/ir.h $(LIB_ZIG) $(LIB_RUST) $(OBJ_SW)
	$(CXX) $(CXXFLAGS) bench/bench_q6.cpp $(OBJ_SW) $(LIB_RUST) $(LIB_ZIG) $(LDFLAGS) -o $@

test: $(BUILD_DIR)/test_q6
	./$(BUILD_DIR)/test_q6

bench: $(BUILD_DIR)/bench_q6
	./$(BUILD_DIR)/bench_q6

rust-test: | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --test -O -C target-cpu=$(RUST_CPU) -D warnings src/q6_planner.rs -o $(BUILD_DIR)/rust_q6_tests
	./$(BUILD_DIR)/rust_q6_tests

san: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/q6_planner.rs -o $(BUILD_DIR)/libouro_q6_san.a
	$(CXX) $(SANFLAGS) tests/test_q6.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_q6_san.a $(LIB_ZIG) -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_q6_san
	./$(BUILD_DIR)/test_q6_san

tsan: $(LIB_ZIG) $(OBJ_SW) | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C target-cpu=$(RUST_CPU) \
	  -C panic=abort -D warnings src/q6_planner.rs -o $(BUILD_DIR)/libouro_q6_tsan.a
	$(CXX) $(TSANFLAGS) tests/test_q6.cpp $(OBJ_SW) $(BUILD_DIR)/libouro_q6_tsan.a $(LIB_ZIG) -pie -pthread -Wl,-z,noexecstack -o $(BUILD_DIR)/test_q6_tsan
	./$(BUILD_DIR)/test_q6_tsan

disasm: $(BUILD_DIR)/test_q6
	@mkdir -p $(BUILD_DIR)/bins
	./$(BUILD_DIR)/test_q6 --dump-bins $(BUILD_DIR)/bins
	@for f in q6_date_first.bin q6_noskip.bin q6_skewed_opt.bin; do \
	  echo "=== $$f ==="; \
	  objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | head -n 90; \
	done
	@echo "=== EVEX VERIFICATION ==="
	@for f in q6_date_first.bin q6_skewed_opt.bin; do \
	  bad=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c "(bad)" || true); \
	  mul=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c vpmuldq || true); \
	  kt=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c kortestw || true); \
	  pc=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/bins/$$f | grep -c popcnt || true); \
	  echo "$$f: bad=$$bad vpmuldq=$$mul kortestw=$$kt popcnt=$$pc"; \
	  test "$$bad" -eq 0 && test "$$mul" -ge 2 && test "$$kt" -ge 3 && test "$$pc" -ge 1; \
	done

clean:
	rm -rf $(BUILD_DIR) bench_q6.json

zip: clean
	cd .. && zip -r ouroboros-evo-v2-tpchq6.zip ouroboros-evo-v2-tpchq6 -x "*/build/*" "*.o" "*.a" "*.json"
