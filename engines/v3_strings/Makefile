# Ouroboros-Evo v3.2: Compressed String (Dict+FSST), General GROUP BY (1..64K) & Filtered Top-K Micro-JIT
# 4-Language Cross-LTO Build (C++20 / Clang 21 + Rust 1.93.1 + Zig 0.17.1 + x86-64 System V Assembly)

CXX        := clang++-21
RUSTC      ?= rustc
ZIG        ?= zig
TARGET     ?= x86_64-unknown-linux-gnu
MARCH      ?= znver4
RUST_CPU   ?= znver4
ZIG_CPU    ?= znver4

CXXFLAGS_BASE := --target=$(TARGET) -fuse-ld=lld-21 -std=c++20 -O3 -march=$(MARCH) \
                 -fPIC -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread
RUSTFLAGS     := --edition=2021 -O -C panic=abort -C target-cpu=$(RUST_CPU) -D warnings
ZIGFLAGS      := -O ReleaseFast -fPIC -mcpu=$(ZIG_CPU)

BUILD_DIR     := build
PACK_OBJ      := $(BUILD_DIR)/v32_pack.o
SWITCH_OBJ    := $(BUILD_DIR)/switch.o
PLANNER_LIB   := $(BUILD_DIR)/libv32_planner.a
LIB_SO        := $(BUILD_DIR)/libouroboros_v32.so
TEST_BIN      := $(BUILD_DIR)/test_v3_2
BENCH_BIN     := $(BUILD_DIR)/bench_v3_2
SAN_BIN       := $(BUILD_DIR)/test_v3_2_san
TSAN_BIN      := $(BUILD_DIR)/test_v3_2_tsan
RUST_TEST_BIN := $(BUILD_DIR)/v32_planner_test

.PHONY: all lib test bench disasm san tsan rust-test clean zip

all: lib $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(PACK_OBJ): src/v32_pack.zig include/v32_ir.h | $(BUILD_DIR)
	$(ZIG) build-obj $(ZIGFLAGS) src/v32_pack.zig -femit-bin=$(PACK_OBJ)

$(SWITCH_OBJ): src/switch.S | $(BUILD_DIR)
	$(CXX) --target=$(TARGET) -c -fPIC -Wall -Wextra -Werror src/switch.S -o $(SWITCH_OBJ)

$(PLANNER_LIB): src/v32_planner.rs | $(BUILD_DIR)
	$(RUSTC) $(RUSTFLAGS) --crate-type=staticlib src/v32_planner.rs -o $(PLANNER_LIB)

lib: $(LIB_SO)

$(LIB_SO): $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) include/v32_ir.h include/v32_jit.hpp
	$(CXX) $(CXXFLAGS_BASE) -shared -Wl,--whole-archive $(PLANNER_LIB) -Wl,--no-whole-archive \
	       $(PACK_OBJ) $(SWITCH_OBJ) -x c++ /dev/null -o $(LIB_SO)

$(TEST_BIN): tests/test_v3_2.cpp $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) include/v32_ir.h include/v32_jit.hpp
	$(CXX) $(CXXFLAGS_BASE) tests/test_v3_2.cpp $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) -o $(TEST_BIN)

$(BENCH_BIN): bench/bench_v3_2.cpp $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) include/v32_ir.h include/v32_jit.hpp
	$(CXX) $(CXXFLAGS_BASE) bench/bench_v3_2.cpp $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) -o $(BENCH_BIN)

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN) --rows 100000000

disasm: $(TEST_BIN)
	./$(TEST_BIN) --dump-gb $(BUILD_DIR)/v32_gb.bin --dump-tk $(BUILD_DIR)/v32_tk.bin
	@echo "=== GroupBy Kernel Disassembly Audit ==="
	@objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/v32_gb.bin > $(BUILD_DIR)/v32_gb.asm
	@grep -cE '^\s+[0-9a-f]+:' $(BUILD_DIR)/v32_gb.asm | xargs -I{} echo "gb_insns={}"
	@grep -c '(bad)' $(BUILD_DIR)/v32_gb.asm | xargs -I{} echo "gb_bad={}" || true
	@grep -c 'vpgather' $(BUILD_DIR)/v32_gb.asm | xargs -I{} echo "gb_vpgather={}" || true
	@echo "=== Top-K Kernel Disassembly Audit ==="
	@objdump -D -b binary -m i386:x86-64 -M intel $(BUILD_DIR)/v32_tk.bin > $(BUILD_DIR)/v32_tk.asm
	@grep -cE '^\s+[0-9a-f]+:' $(BUILD_DIR)/v32_tk.asm | xargs -I{} echo "tk_insns={}"
	@grep -c '(bad)' $(BUILD_DIR)/v32_tk.asm | xargs -I{} echo "tk_bad={}" || true
	@grep -c 'vpgather' $(BUILD_DIR)/v32_tk.asm | xargs -I{} echo "tk_vpgather={}" || true

san: $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) tests/test_v3_2.cpp include/v32_ir.h include/v32_jit.hpp
	$(CXX) --target=$(TARGET) -fuse-ld=lld-21 -std=c++20 -O1 -g -march=$(MARCH) \
	       -fsanitize=address,undefined -fno-omit-frame-pointer -DOURO_SAN_BUILD=1 \
	       -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread \
	       tests/test_v3_2.cpp $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) -o $(SAN_BIN)
	./$(SAN_BIN)

tsan: $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) tests/test_v3_2.cpp include/v32_ir.h include/v32_jit.hpp
	$(CXX) --target=$(TARGET) -fuse-ld=lld-21 -std=c++20 -O2 -g -march=$(MARCH) \
	       -fsanitize=thread -fno-omit-frame-pointer -DOURO_SAN_BUILD=1 \
	       -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread \
	       tests/test_v3_2.cpp $(PACK_OBJ) $(SWITCH_OBJ) $(PLANNER_LIB) -o $(TSAN_BIN)
	./$(TSAN_BIN)

rust-test: src/v32_planner.rs
	@mkdir -p $(BUILD_DIR)
	$(RUSTC) --edition=2021 -O -C target-cpu=$(RUST_CPU) -D warnings --test src/v32_planner.rs -o $(RUST_TEST_BIN)
	./$(RUST_TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)

zip:
	sha256sum include/v32_ir.h include/v32_jit.hpp src/v32_pack.zig src/v32_planner.rs src/switch.S \
	          tests/test_v3_2.cpp bench/bench_v3_2.cpp Makefile README.md .github/workflows/ci.yml LICENSE > SHA256SUMS.txt
	zip -9 -r ../ouroboros-evo-v3.2-strings-groupby.zip . -x 'build/*' '*.zip'
