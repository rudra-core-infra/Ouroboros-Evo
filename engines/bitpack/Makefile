# Ouroboros-Evo v2.4 — SIMD Vertical Bit-Packed Compressed Column Engine
# 4-Language Cross-LTO Build (clang++-21 + lld-21 + rustc 1.93.1 + zig 0.17.1)
CXX      := clang++-21
RUSTC    := rustc
ZIG      := zig

TARGET   := x86_64-unknown-linux-gnu
MARCH    ?= znver4
RUST_CPU ?= znver4
ZIG_CPU  ?= znver4

BUILD    := build

CXXFLAGS := --target=$(TARGET) -std=c++20 -O3 -march=$(MARCH) -fPIC \
            -Wall -Wextra -Wpedantic -Werror -Iinclude
# CRITICAL: always pass -fuse-ld=lld-21 (NOT -fuse-ld=ld.lld-21)
LDFLAGS  := --target=$(TARGET) -fuse-ld=lld-21 -pthread -ldl -lm

.PHONY: all objs test bench disasm san tsan rust-test clean zip

all: test

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/bitpack.o: src/bitpack.zig | $(BUILD)
	$(ZIG) build-obj src/bitpack.zig -O ReleaseFast -fPIC -mcpu=$(ZIG_CPU) \
	    -target x86_64-linux-gnu -femit-bin=$@

$(BUILD)/switch.o: src/switch.S | $(BUILD)
	$(CXX) --target=$(TARGET) -fPIC -c src/switch.S -o $@

$(BUILD)/bp_planner.a: src/bp_planner.rs src/supervisor.rs | $(BUILD)
	$(RUSTC) --edition=2021 --crate-type=staticlib -O \
	    -C target-cpu=$(RUST_CPU) -C panic=abort -C relro-level=full \
	    -C relocation-model=pic -D warnings \
	    src/bp_planner.rs -o $@

objs: $(BUILD)/bitpack.o $(BUILD)/switch.o $(BUILD)/bp_planner.a

test: objs
	$(CXX) $(CXXFLAGS) tests/test_v2_4.cpp \
	    $(BUILD)/bitpack.o $(BUILD)/switch.o $(BUILD)/bp_planner.a \
	    $(LDFLAGS) -o $(BUILD)/test_v2_4
	./$(BUILD)/test_v2_4

bench: objs
	$(CXX) $(CXXFLAGS) bench/bench_v2_4.cpp \
	    $(BUILD)/bitpack.o $(BUILD)/switch.o $(BUILD)/bp_planner.a \
	    $(LDFLAGS) -o $(BUILD)/bench_v2_4
	./$(BUILD)/bench_v2_4

disasm: objs
	@mkdir -p $(BUILD)/bins
	$(CXX) $(CXXFLAGS) -x c++ - $(BUILD)/bitpack.o $(BUILD)/switch.o $(BUILD)/bp_planner.a \
	    $(LDFLAGS) -o $(BUILD)/dump_bins << 'EOF'
	#include "ir.h"
	#include "bitpack_jit.hpp"
	#include <cstdio>
	int main() {
	    ouro::v24::BitPackEngine eng; eng.init();
	    const ouro::v24::BPColMeta m6[4] = {
	        {19920101, 12, {0,0,0}, 19920101, 19922657},
	        {0, 4, {0,0,0}, 0, 10}, {1, 6, {0,0,0}, 1, 50}, {90000, 20, {0,0,0}, 90000, 1089999}
	    };
	    ouro::v24::BPQ6Params p6{19920831, 19921196, OURO_Q6_DISC_LO, OURO_Q6_DISC_HI, OURO_Q6_QTY_HI, 1, 0, {}};
	    ouro::v24::BPQ6Plan pl6{};
	    ouro_bp_plan_q6_from_meta(m6, &p6, &pl6);
	    eng.compile_q6(pl6);
	    const ouro::v24::BPColMeta m1[6] = {
	        {19920101, 12, {0,0,0}, 19920101, 19922610}, {1, 6, {0,0,0}, 1, 50},
	        {90000, 20, {0,0,0}, 90000, 1089999}, {0, 4, {0,0,0}, 0, 10},
	        {0, 4, {0,0,0}, 0, 8}, {0, 3, {0,0,0}, 0, 5}
	    };
	    ouro::v24::BPQ1Params p1{19922536, 0, {}};
	    ouro::v24::BPQ1Plan pl1{};
	    ouro_bp_plan_q1_from_meta(m1, &p1, &pl1);
	    eng.compile_q1(pl1);
	    eng.dump_bins("build/bins");
	    std::printf("Q6_bytes=%zu Q1_bytes=%zu\n",
	                eng.q6_ring.active_slot().code_len(),
	                eng.q1_ring.active_slot().code_len());
	    return 0;
	}
	EOF
	./$(BUILD)/dump_bins
	@for f in bp_q6_jit.bin bp_q1_jit.bin; do \
	    bad=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD)/bins/$$f | grep -c "(bad)" || true); \
	    rdi=$$(objdump -D -b binary -m i386:x86-64 -M intel $(BUILD)/bins/$$f | tail -n +12 | grep -c "\[rdi" || true); \
	    echo "$$f: bad=$$bad inner_rdi=$$rdi"; \
	done
	objdump -D -b binary -m i386:x86-64 -M intel $(BUILD)/bins/bp_q6_jit.bin | head -n 55
	objdump -D -b binary -m i386:x86-64 -M intel $(BUILD)/bins/bp_q1_jit.bin | head -n 55

san: objs
	$(CXX) $(CXXFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer \
	    tests/test_v2_4.cpp $(BUILD)/bitpack.o $(BUILD)/switch.o $(BUILD)/bp_planner.a \
	    $(LDFLAGS) -o $(BUILD)/test_v2_4_san
	ASAN_OPTIONS=detect_leaks=0 ./$(BUILD)/test_v2_4_san

tsan: objs
	$(CXX) $(CXXFLAGS) -fsanitize=thread -fno-omit-frame-pointer \
	    tests/test_v2_4.cpp $(BUILD)/bitpack.o $(BUILD)/switch.o $(BUILD)/bp_planner.a \
	    $(LDFLAGS) -o $(BUILD)/test_v2_4_tsan
	./$(BUILD)/test_v2_4_tsan

rust-test:
	@mkdir -p build
	@mkdir -p $(BUILD)
	$(RUSTC) --edition=2021 --test -D warnings src/bp_planner.rs -o $(BUILD)/rust_tests
	./$(BUILD)/rust_tests

clean:
	rm -rf $(BUILD)

zip: clean
	sha256sum include/*.h include/*.hpp src/* tests/* bench/* Makefile README.md LICENSE .github/workflows/ci.yml > SHA256SUMS.txt
	zip -r ../ouroboros-evo-v2.4-bitpack.zip . -x "build/*" ".git/*"
