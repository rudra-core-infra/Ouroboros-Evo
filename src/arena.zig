// Ouroboros-Evo Exp 3 — Lock-Free 64-Byte Cache-Aligned Epoch Arena (Zig 0.17.1)
//   zig build-lib src/arena.zig -O ReleaseFast -mcpu=znver4 -fPIC -femit-bin=build/libzig_arena.a

pub const ARENA_CAPACITY: usize = 8 * 1024 * 1024;
pub const ARENA_ALIGN: usize = 64;

pub const OuroArenaStats = extern struct {
    capacity_bytes: u64,
    used_bytes: u64,
    epoch: u64,
    alloc_count: u64,
    oom_count: u64,
    base_addr: u64,
    alignment: u64,
    reserved: u64,
};

comptime {
    if (@sizeOf(OuroArenaStats) != 64 or @alignOf(OuroArenaStats) != 8) {
        @compileError("OuroArenaStats size/align mismatch");
    }
    if (@offsetOf(OuroArenaStats, "capacity_bytes") != 0 or
        @offsetOf(OuroArenaStats, "used_bytes") != 8 or
        @offsetOf(OuroArenaStats, "epoch") != 16 or
        @offsetOf(OuroArenaStats, "alloc_count") != 24 or
        @offsetOf(OuroArenaStats, "oom_count") != 32 or
        @offsetOf(OuroArenaStats, "base_addr") != 40 or
        @offsetOf(OuroArenaStats, "alignment") != 48 or
        @offsetOf(OuroArenaStats, "reserved") != 56)
    {
        @compileError("OuroArenaStats field offsets must match include/ir.h");
    }
}

var g_pool: [ARENA_CAPACITY]u8 align(ARENA_ALIGN) = undefined;
var g_offset: usize align(ARENA_ALIGN) = 0;
var g_epoch: u64 align(ARENA_ALIGN) = 1;
var g_alloc_count: u64 align(ARENA_ALIGN) = 0;
var g_oom_count: u64 align(ARENA_ALIGN) = 0;

fn roundUp64(size: usize) ?usize {
    if (size == 0 or size > ARENA_CAPACITY) return null;
    const rem = size & (ARENA_ALIGN - 1);
    if (rem == 0) return size;
    const add = ARENA_ALIGN - rem;
    if (size > ARENA_CAPACITY - add) return null;
    return size + add;
}

export fn zig_arena_alloc64(size: usize) callconv(.c) ?[*]u8 {
    const aligned = roundUp64(size) orelse {
        _ = @atomicRmw(u64, &g_oom_count, .Add, 1, .monotonic);
        return null;
    };
    var cur = @atomicLoad(usize, &g_offset, .monotonic);
    while (true) {
        if (cur > ARENA_CAPACITY or aligned > ARENA_CAPACITY - cur) {
            _ = @atomicRmw(u64, &g_oom_count, .Add, 1, .monotonic);
            return null;
        }
        const next = cur + aligned;
        if (@cmpxchgWeak(usize, &g_offset, cur, next, .acq_rel, .monotonic)) |observed| {
            cur = observed;
            continue;
        }
        _ = @atomicRmw(u64, &g_alloc_count, .Add, 1, .monotonic);
        return @ptrCast(&g_pool[cur]);
    }
}

export fn zig_arena_reset_epoch() callconv(.c) u64 {
    @atomicStore(usize, &g_offset, 0, .release);
    @atomicStore(u64, &g_alloc_count, 0, .release);
    return @atomicRmw(u64, &g_epoch, .Add, 1, .acq_rel) + 1;
}

export fn zig_arena_stats(out: ?*OuroArenaStats) callconv(.c) i32 {
    const dst = out orelse return -1;
    if ((@intFromPtr(dst) & (@alignOf(OuroArenaStats) - 1)) != 0) return -2;
    dst.* = OuroArenaStats{
        .capacity_bytes = ARENA_CAPACITY,
        .used_bytes = @atomicLoad(usize, &g_offset, .acquire),
        .epoch = @atomicLoad(u64, &g_epoch, .acquire),
        .alloc_count = @atomicLoad(u64, &g_alloc_count, .acquire),
        .oom_count = @atomicLoad(u64, &g_oom_count, .acquire),
        .base_addr = @intFromPtr(&g_pool[0]),
        .alignment = ARENA_ALIGN,
        .reserved = 0,
    };
    return 0;
}

export fn zig_arena_capacity() callconv(.c) usize {
    return ARENA_CAPACITY;
}
