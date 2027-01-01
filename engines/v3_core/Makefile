# Ouroboros-Evo v3.1 — General Compressed Expression Micro-JIT Engine
# Strict 4-Language Architecture: C++20 (Clang 21) + Rust 1.93.1 + Zig 0.17.1 + x86-64 System V Asm

CXX      := clang++-21
RUSTC    := rustc
ZIG      := zig
OBJDUMP  := objdump

MARCH    ?= znver4
RUST_CPU ?= znver4
ZIG_CPU  ?= znver4

TARGET   := --target=x86_64-unknown-linux-gnu
CXXFLAGS := $(TARGET) -fuse-ld=lld-21 -std=c++20 -O3 -march=$(MARCH) -fPIC \
            -Iinclude -Wall -Wextra -Wpedantic -Werror -pthread
RUSTFLAGS := --edition=2021 --crate-type=staticlib -O -C panic=abort -C target-cpu=$(RUST_CPU) \
             -C opt-level=3 -D warnings
ZIGFLAGS  := -O ReleaseFast -fPIC -mcpu=$(ZIG_CPU)

LIB_ZIG  := build/libv3_pack.a
LIB_RS   := build/libv3_planner.a
OBJ_ASM  := build/switch.o
SO_OUT   := build/libouroboros_evo_v3_1.so
TEST_BIN := build/test_v3_1
BENCH_BIN := build/bench_v3_1
SAN_BIN  := build/test_v3_1_san
TSAN_BIN := build/test_v3_1_tsan

.PHONY: all lib test bench disasm san tsan rust-test clean zip

all: $(TEST_BIN) $(BENCH_BIN)

build:
	@mkdir -p build

$(LIB_ZIG): src/v3_pack.zig | build
	$(ZIG) build-lib src/v3_pack.zig -femit-bin=$@ $(ZIGFLAGS)

$(LIB_RS): src/v3_planner.rs | build
	$(RUSTC) src/v3_planner.rs -o $@ $(RUSTFLAGS)

$(OBJ_ASM): src/switch.S | build
	$(CXX) $(TARGET) -c src/switch.S -o $@ -fPIC

lib: $(LIB_ZIG) $(LIB_RS) $(OBJ_ASM)
	$(CXX) $(TARGET) -fuse-ld=lld-21 -shared -fPIC -Wl,-z,noexecstack \
		$(OBJ_ASM) -Wl,--whole-archive $(LIB_ZIG) $(LIB_RS) -Wl,--no-whole-archive \
		-lpthread -ldl -lm -o $(SO_OUT)

$(TEST_BIN): tests/test_v3_1.cpp include/v3_ir.h include/v3_jit.hpp $(LIB_ZIG) $(LIB_RS) $(OBJ_ASM)
	$(CXX) $(CXXFLAGS) -Wl,-z,noexecstack tests/test_v3_1.cpp \
		$(OBJ_ASM) $(LIB_ZIG) $(LIB_RS) -ldl -lm -o $@

$(BENCH_BIN): bench/bench_v3_1.cpp include/v3_ir.h include/v3_jit.hpp $(LIB_ZIG) $(LIB_RS) $(OBJ_ASM)
	$(CXX) $(CXXFLAGS) -Wl,-z,noexecstack bench/bench_v3_1.cpp \
		$(OBJ_ASM) $(LIB_ZIG) $(LIB_RS) -ldl -lm -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

rust-test:
	@mkdir -p build
	$(RUSTC) --edition=2021 --test -O -D warnings src/v3_planner.rs -o build/rust_unit_v3_1
	./build/rust_unit_v3_1

san: $(LIB_ZIG) $(LIB_RS) $(OBJ_ASM)
	$(CXX) $(TARGET) -fuse-ld=lld-21 -std=c++20 -O1 -g -march=$(MARCH) -fPIC \
		-fsanitize=address,undefined -fno-omit-frame-pointer -DOURO_SAN_BUILD=1 \
		-Iinclude -Wall -Wextra -Wpedantic -Werror -pthread -Wl,-z,noexecstack \
		tests/test_v3_1.cpp $(OBJ_ASM) $(LIB_ZIG) $(LIB_RS) -ldl -lm -o $(SAN_BIN)
	./$(SAN_BIN)

tsan: $(LIB_ZIG) $(LIB_RS) $(OBJ_ASM)
	$(CXX) $(TARGET) -fuse-ld=lld-21 -std=c++20 -O1 -g -march=$(MARCH) -fPIC \
		-fsanitize=thread -fno-omit-frame-pointer -DOURO_SAN_BUILD=1 \
		-Iinclude -Wall -Wextra -Wpedantic -Werror -pthread -Wl,-z,noexecstack \
		tests/test_v3_1.cpp $(OBJ_ASM) $(LIB_ZIG) $(LIB_RS) -ldl -lm -o $(TSAN_BIN)
	./$(TSAN_BIN)

disasm: $(TEST_BIN)
	@mkdir -p build
	$(OBJDUMP) -d -M intel $(TEST_BIN) | head -n 120 > build/disasm_v3_1.txt
	@echo "Wrote build/disasm_v3_1.txt"

clean:
	rm -rf build

zip: clean
	sha256sum include/v3_ir.h include/v3_jit.hpp src/v3_pack.zig src/v3_planner.rs src/switch.S \
		tests/test_v3_1.cpp bench/bench_v3_1.cpp Makefile README.md LICENSE .github/workflows/ci.yml > SHA256SUMS.txt
	zip -r ../ouroboros-evo-v3.1-general-jit.zip . -x "build/*"
