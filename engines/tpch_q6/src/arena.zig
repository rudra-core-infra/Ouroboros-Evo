// Ouroboros-Evo v2.0 (TPC-H Q6) — Lock-Free 64B Epoch Arena & Morsel Zone-Map Allocator (Zig 0.17.1)
//   zig build-lib src/arena.zig -O ReleaseFast -mcpu=znver4 -fPIC -femit-bin=build/libzig_arena.a

pub const ARENA_CAPACITY: usize = 16 * 1024 * 1024;
pub const ARENA_ALIGN: usize = 64;
pub const OURO_MORSEL_ROWS: usize = 65536;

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

pub const Q6ZoneMap = extern struct {
    min_date: i32,
    max_date: i32,
    min_disc: i32,
    max_disc: i32,
    min_qty: i32,
    max_qty: i32,
    row_count: u32,
    flags: u32,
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
    if (@sizeOf(Q6ZoneMap) != 32 or @alignOf(Q6ZoneMap) != 4) {
        @compileError("Q6ZoneMap size/align mismatch");
    }
    if (@offsetOf(Q6ZoneMap, "min_date") != 0 or
        @offsetOf(Q6ZoneMap, "max_date") != 4 or
        @offsetOf(Q6ZoneMap, "min_disc") != 8 or
        @offsetOf(Q6ZoneMap, "max_disc") != 12 or
        @offsetOf(Q6ZoneMap, "min_qty") != 16 or
        @offsetOf(Q6ZoneMap, "max_qty") != 20 or
        @offsetOf(Q6ZoneMap, "row_count") != 24 or
        @offsetOf(Q6ZoneMap, "flags") != 28)
    {
        @compileError("Q6ZoneMap field offsets must match include/ir.h");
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

export fn zig_q6_zonemap_alloc(morsel_count: usize) callconv(.c) ?[*]Q6ZoneMap {
    if (morsel_count == 0 or morsel_count > ARENA_CAPACITY / @sizeOf(Q6ZoneMap)) return null;
    const raw = zig_arena_alloc64(morsel_count * @sizeOf(Q6ZoneMap)) orelse return null;
    return @ptrCast(@alignCast(raw));
}

export fn zig_q6_build_zonemaps(
    l_shipdate: ?[*]const i32,
    l_discount: ?[*]const i32,
    l_quantity: ?[*]const i32,
    total_rows: usize,
    out_maps: ?[*]Q6ZoneMap,
    max_maps: usize,
) callconv(.c) i32 {
    const d_col = l_shipdate orelse return 1;
    const c_col = l_discount orelse return 1;
    const q_col = l_quantity orelse return 1;
    const maps = out_maps orelse return 1;

    if (total_rows == 0) return 0;
    const num_morsels = (total_rows + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    if (num_morsels > max_maps) return 2;

    var m: usize = 0;
    while (m < num_morsels) : (m += 1) {
        const start = m * OURO_MORSEL_ROWS;
        const end = @min(start + OURO_MORSEL_ROWS, total_rows);

        var min_d: i32 = d_col[start];
        var max_d: i32 = d_col[start];
        var min_c: i32 = c_col[start];
        var max_c: i32 = c_col[start];
        var min_q: i32 = q_col[start];
        var max_q: i32 = q_col[start];

        var i: usize = start + 1;
        while (i < end) : (i += 1) {
            const dv = d_col[i];
            const cv = c_col[i];
            const qv = q_col[i];
            if (dv < min_d) min_d = dv;
            if (dv > max_d) max_d = dv;
            if (cv < min_c) min_c = cv;
            if (cv > max_c) max_c = cv;
            if (qv < min_q) min_q = qv;
            if (qv > max_q) max_q = qv;
        }

        maps[m] = Q6ZoneMap{
            .min_date = min_d,
            .max_date = max_d,
            .min_disc = min_c,
            .max_disc = max_c,
            .min_qty = min_q,
            .max_qty = max_q,
            .row_count = @intCast(end - start),
            .flags = 1,
        };
    }
    return 0;
}

export fn zig_q6_morsel_can_skip(
    map: ?*const Q6ZoneMap,
    date_lo: i32,
    date_hi: i32,
    disc_lo: i32,
    disc_hi: i32,
    qty_hi: i32,
) callconv(.c) i32 {
    const zm = map orelse return 0;
    if (zm.row_count == 0) return 1;
    if (zm.max_date < date_lo or zm.min_date >= date_hi) return 1;
    if (zm.max_disc < disc_lo or zm.min_disc > disc_hi) return 1;
    if (zm.min_qty >= qty_hi) return 1;
    return 0;
}
