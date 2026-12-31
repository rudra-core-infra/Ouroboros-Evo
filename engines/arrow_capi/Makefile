# Ouroboros-Evo v2.3 Ecosystem Layer (4-Language Cross-LTO Shared Library + Arrow C-ABI + Python)
CXX      := clang++-21
LLD      := lld-21
RUSTC    := rustc
ZIG      := zig
PYTHON   := python3

TARGET   := x86_64-unknown-linux-gnu
MARCH    ?= znver4
RUST_CPU ?= znver4
ZIG_CPU  ?= znver4

BUILD    := build
LIB_SO   := $(BUILD)/libouroboros_evo.so
PY_PKG   := python/ouroboros_evo

CXXFLAGS := --target=$(TARGET) -std=c++20 -O3 -march=$(MARCH) -fPIC \
            -Wall -Wextra -Wpedantic -Werror -Iinclude
LDFLAGS  := --target=$(TARGET) -fuse-ld=$(LLD) -Wl,-rpath,'$$ORIGIN' -pthread

.PHONY: all lib test py-test bench disasm san tsan rust-test clean zip

all: lib test py-test

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/arena.o: src/arena.zig | $(BUILD)
	$(ZIG) build-obj src/arena.zig -O ReleaseFast -fPIC -mcpu=$(ZIG_CPU) \
	    -target x86_64-linux-gnu -femit-bin=$@

$(BUILD)/switch.o: src/switch.S | $(BUILD)
	$(CXX) --target=$(TARGET) -fPIC -c src/switch.S -o $@

$(BUILD)/planner.a: src/planner.rs src/supervisor.rs | $(BUILD)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O \
	    -C target-cpu=$(RUST_CPU) -C panic=abort -C relro-level=full \
	    -C relocation-model=pic -D warnings \
	    src/planner.rs -o $@

$(BUILD)/capi.o: src/capi.cpp include/ir.h include/ouroboros_capi.h \
                 include/hj_dense_jit.hpp include/q6_jit.hpp include/topk_jit.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/capi.cpp -o $@

$(BUILD)/arrow_bridge.o: src/arrow_bridge.cpp include/ir.h include/arrow_c_abi.h include/ouroboros_capi.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c src/arrow_bridge.cpp -o $@

lib: $(BUILD)/capi.o $(BUILD)/arrow_bridge.o $(BUILD)/arena.o $(BUILD)/switch.o $(BUILD)/planner.a
	$(CXX) --target=$(TARGET) -fuse-ld=$(LLD) -shared -fPIC \
	    -Wl,-soname,libouroboros_evo.so \
	    $(BUILD)/capi.o $(BUILD)/arrow_bridge.o $(BUILD)/arena.o $(BUILD)/switch.o \
	    $(BUILD)/planner.a -pthread -ldl -lm -o $(LIB_SO)
	cp $(LIB_SO) $(PY_PKG)/libouroboros_evo.so

test: lib
	$(CXX) $(CXXFLAGS) tests/test_v2_3.cpp -L$(BUILD) -louroboros_evo $(LDFLAGS) -o $(BUILD)/test_v2_3
	LD_LIBRARY_PATH=$(BUILD) ./$(BUILD)/test_v2_3

py-test: lib
	OUROBOROS_LIB_PATH=$(CURDIR)/$(LIB_SO) $(PYTHON) tests/test_python.py

bench: lib
	$(CXX) $(CXXFLAGS) bench/bench_v2_3.cpp -L$(BUILD) -louroboros_evo $(LDFLAGS) -o $(BUILD)/bench_v2_3
	LD_LIBRARY_PATH=$(BUILD) ./$(BUILD)/bench_v2_3

disasm: lib
	@mkdir -p $(BUILD)/bins
	$(CXX) $(CXXFLAGS) -x c++ - -L$(BUILD) -louroboros_evo $(LDFLAGS) -o $(BUILD)/dump_bins << 'EOF'
	#include "include/hj_dense_jit.hpp"
	#include "include/q6_jit.hpp"
	#include "include/topk_jit.hpp"
	int main() {
	    ouro::v23::HJAdaptiveEngine hj; hj.init(); hj.dump_bins("build/bins");
	    ouro::v23::Q6Engine q6; q6.init(); q6.dump_bin("build/bins/q6_filtered.bin");
	    ouro::v23::TopKEngine tk; tk.init(); tk.dump_bin("build/bins/topk_prune.bin");
	    return 0;
	}
	EOF
	LD_LIBRARY_PATH=$(BUILD) ./$(BUILD)/dump_bins
	objdump -D -b binary -m i386:x86-64 -M intel $(BUILD)/bins/q6_filtered.bin | head -n 55
	objdump -D -b binary -m i386:x86-64 -M intel $(BUILD)/bins/topk_prune.bin | head -n 55

san: $(BUILD)/arena.o $(BUILD)/switch.o $(BUILD)/planner.a
	$(CXX) $(CXXFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer \
	    src/capi.cpp src/arrow_bridge.cpp tests/test_v2_3.cpp \
	    $(BUILD)/arena.o $(BUILD)/switch.o $(BUILD)/planner.a \
	    --target=$(TARGET) -fuse-ld=$(LLD) -pthread -ldl -lm -o $(BUILD)/test_v2_3_san
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_v2_3_san

tsan: $(BUILD)/arena.o $(BUILD)/switch.o $(BUILD)/planner.a
	$(CXX) $(CXXFLAGS) -fsanitize=thread -fno-omit-frame-pointer \
	    src/capi.cpp src/arrow_bridge.cpp tests/test_v2_3.cpp \
	    $(BUILD)/arena.o $(BUILD)/switch.o $(BUILD)/planner.a \
	    --target=$(TARGET) -fuse-ld=$(LLD) -pthread -ldl -lm -o $(BUILD)/test_v2_3_tsan
	./$(BUILD)/test_v2_3_tsan

rust-test:
	@mkdir -p build
	$(RUSTC) --edition=2021 --test -D warnings src/planner.rs -o $(BUILD)/rust_tests
	./$(BUILD)/rust_tests

clean:
	rm -rf $(BUILD) $(PY_PKG)/libouroboros_evo.so

zip: clean
	sha256sum include/*.h include/*.hpp src/* python/pyproject.toml python/ouroboros_evo/*.py \
	    tests/* bench/* Makefile README.md LICENSE .github/workflows/ci.yml > SHA256SUMS.txt
	zip -r ../ouroboros-evo-v2.3-arrow-py.zip . -x "build/*" ".git/*" "*.pyc" "__pycache__/*"
