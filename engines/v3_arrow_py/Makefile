CXX      := clang++-21
LLD      ?= lld-21
RUSTC    ?= rustc
ZIG      ?= zig
PYTHON   ?= python3

MARCH    ?= znver4
RUST_CPU ?= znver4
ZIG_CPU  ?= znver4

TARGET   := --target=x86_64-unknown-linux-gnu
CXXFLAGS := $(TARGET) -std=c++20 -O3 -march=$(MARCH) -fPIC -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread
LDFLAGS  := -fuse-ld=$(LLD) -pthread

BUILD_DIR := build
LIB_SO    := $(BUILD_DIR)/libouroboros_v3.so
ZIG_OBJ   := $(BUILD_DIR)/v3_pack.o
ASM_OBJ   := $(BUILD_DIR)/switch.o
RUST_LIB  := $(BUILD_DIR)/libv3_planner.a
BRIDGE_O  := $(BUILD_DIR)/v3_arrow_bridge.o
CAPI_O    := $(BUILD_DIR)/v3_capi.o

ZIP_NAME  := ouroboros-evo-v3.3-arrow-py.zip

.PHONY: all lib test py-test bench-py san tsan rust-test disasm clean zip

all: lib test

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(ZIG_OBJ): src/v3_pack.zig | $(BUILD_DIR)
	$(ZIG) build-obj src/v3_pack.zig -O ReleaseFast -fPIC -mcpu=$(ZIG_CPU) -target x86_64-linux-gnu -femit-bin=$(ZIG_OBJ)

$(ASM_OBJ): src/switch.S | $(BUILD_DIR)
	$(CXX) $(TARGET) -c -fPIC src/switch.S -o $(ASM_OBJ)

$(RUST_LIB): src/v3_planner.rs | $(BUILD_DIR)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O -C panic=abort -C target-cpu=$(RUST_CPU) -D warnings src/v3_planner.rs -o $(RUST_LIB)

$(BRIDGE_O): src/v3_arrow_bridge.cpp include/v3_arrow_abi.h include/v3_ir.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/v3_arrow_bridge.cpp -o $(BRIDGE_O)

$(CAPI_O): src/v3_capi.cpp include/v3_capi.h include/v3_jit.hpp include/v3_ir.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/v3_capi.cpp -o $(CAPI_O)

lib: $(ZIG_OBJ) $(ASM_OBJ) $(RUST_LIB) $(BRIDGE_O) $(CAPI_O)
	$(CXX) $(TARGET) -shared -fPIC $(LDFLAGS) -o $(LIB_SO) $(BRIDGE_O) $(CAPI_O) $(ZIG_OBJ) $(ASM_OBJ) $(RUST_LIB) -ldl -lm

test: lib
	$(CXX) $(CXXFLAGS) $(LDFLAGS) tests/test_v3_3.cpp $(LIB_SO) -Wl,-rpath,'$$ORIGIN' -o $(BUILD_DIR)/test_v3_3
	./$(BUILD_DIR)/test_v3_3

py-test: lib
	OURO_V3_LIB=$(CURDIR)/$(LIB_SO) $(PYTHON) tests/test_python_v3.py

bench-py: lib
	OURO_V3_LIB=$(CURDIR)/$(LIB_SO) $(PYTHON) bench/bench_v3_vs_duckdb.py --rows 10000000 --threads 4

san: $(ZIG_OBJ) $(ASM_OBJ) $(RUST_LIB)
	$(CXX) $(TARGET) -std=c++20 -O2 -g -march=$(MARCH) -fPIC -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread \
		-fsanitize=address,undefined -fno-omit-frame-pointer -DOURO_SAN_BUILD=1 $(LDFLAGS) \
		src/v3_arrow_bridge.cpp src/v3_capi.cpp tests/test_v3_3.cpp $(ZIG_OBJ) $(ASM_OBJ) $(RUST_LIB) -ldl -lm \
		-o $(BUILD_DIR)/test_v3_3_san
	ASAN_OPTIONS=detect_leaks=1 ./$(BUILD_DIR)/test_v3_3_san

tsan: $(ZIG_OBJ) $(ASM_OBJ) $(RUST_LIB)
	$(CXX) $(TARGET) -std=c++20 -O2 -g -march=$(MARCH) -fPIC -Wall -Wextra -Wpedantic -Werror -Iinclude -pthread \
		-fsanitize=thread -fno-omit-frame-pointer -DOURO_SAN_BUILD=1 $(LDFLAGS) \
		src/v3_arrow_bridge.cpp src/v3_capi.cpp tests/test_v3_3.cpp $(ZIG_OBJ) $(ASM_OBJ) $(RUST_LIB) -ldl -lm \
		-o $(BUILD_DIR)/test_v3_3_tsan
	./$(BUILD_DIR)/test_v3_3_tsan

rust-test:
	@mkdir -p build
	$(RUSTC) --edition=2021 --test -D warnings src/v3_planner.rs -o $(BUILD_DIR)/rust_planner_tests
	./$(BUILD_DIR)/rust_planner_tests

disasm: lib
	$(CXX) $(CXXFLAGS) $(LDFLAGS) tests/test_v3_3.cpp $(LIB_SO) -Wl,-rpath,'$$ORIGIN' -o $(BUILD_DIR)/test_v3_3
	OURO_DUMP_KERNEL=$(BUILD_DIR)/v33_kernel.bin ./$(BUILD_DIR)/test_v3_3
	objdump -D -b binary -m i386:x86-64 $(BUILD_DIR)/v33_kernel.bin > $(BUILD_DIR)/v33_kernel.asm
	@echo "Disassembly written to $(BUILD_DIR)/v33_kernel.asm"

clean:
	rm -rf $(BUILD_DIR)

zip: clean
	sha256sum include/* src/* python/pyproject.toml python/ouroboros_evo_v3/* tests/* bench/* Makefile README.md LICENSE .github/workflows/ci.yml > SHA256SUMS.txt
	zip -r $(ZIP_NAME) include src python tests bench Makefile README.md LICENSE .github SHA256SUMS.txt
