//! Ouroboros-Evo v2.0 (Experiment 2 — TPC-H Q1)
//! 64B Cache-Aligned Bump Arena, Thread-Local Group-Table Slabs & Morsel Zone-Map Builder
//! (Zig 0.17.1, -O ReleaseFast -fPIC, callconv(.c))

const std = @import("std");

pub const OURO_MORSEL_ROWS: usize = 65536;
pub const OURO_Q1_NUM_GROUPS: usize = 6;
pub const OURO_OK: i32 = 0;
pub const OURO_ERR_NULL_PTR: i32 = 1;

pub const OURO_Q1_ZM_MIXED: u32 = 0;
pub const OURO_Q1_ZM_ALL_PASS: u32 = 1;
pub const OURO_Q1_ZM_ALL_SKIP: u32 = 2;

pub const Q1ZoneMap = extern struct {
    min_date: i32,
    max_date: i32,
    row_count: u32,
    flags: u32,
};

pub const Q1GroupSlot = extern struct {
    count_order: i64,
    sum_qty: i64,
    sum_base_price: i64,
    sum_disc_price: i64,
    sum_charge_lo: u64,
    sum_charge_hi: i64,
    pad0: u64,
    pad1: u64,
};

comptime {
    if (@sizeOf(Q1ZoneMap) != 16) @compileError("Q1ZoneMap size mismatch");
    if (@offsetOf(Q1ZoneMap, "min_date") != 0) @compileError("min_date offset mismatch");
    if (@offsetOf(Q1ZoneMap, "max_date") != 4) @compileError("max_date offset mismatch");
    if (@offsetOf(Q1ZoneMap, "row_count") != 8) @compileError("row_count offset mismatch");
    if (@offsetOf(Q1ZoneMap, "flags") != 12) @compileError("flags offset mismatch");
    if (@sizeOf(Q1GroupSlot) != 64) @compileError("Q1GroupSlot size mismatch");
    if (@offsetOf(Q1GroupSlot, "sum_charge_lo") != 32) @compileError("sum_charge_lo offset mismatch");
    if (@offsetOf(Q1GroupSlot, "sum_charge_hi") != 40) @compileError("sum_charge_hi offset mismatch");
}

const DEFAULT_CAP: usize = 16 * 1024 * 1024;
var g_buf: ?[]align(64) u8 = null;
var g_off: usize = 0;

export fn zig_q1_arena_init(capacity_bytes: usize) callconv(.c) i32 {
    const cap = if (capacity_bytes == 0) DEFAULT_CAP else ((capacity_bytes + 63) & ~@as(usize, 63));
    if (g_buf) |old| {
        if (old.len >= cap) {
            g_off = 0;
            return OURO_OK;
        }
        std.heap.page_allocator.free(old);
        g_buf = null;
    }
    const mem = std.heap.page_allocator.alignedAlloc(u8, .@"64", cap) catch return OURO_ERR_NULL_PTR;
    g_buf = mem;
    g_off = 0;
    return OURO_OK;
}

export fn zig_q1_arena_alloc64(bytes: usize) callconv(.c) ?*anyopaque {
    const buf = g_buf orelse return null;
    const aligned = (bytes + 63) & ~@as(usize, 63);
    if (aligned == 0 or g_off + aligned > buf.len) return null;
    const ptr = buf.ptr + g_off;
    g_off += aligned;
    return @ptrCast(ptr);
}

export fn zig_q1_arena_reset() callconv(.c) void {
    g_off = 0;
}

export fn zig_q1_arena_deinit() callconv(.c) void {
    if (g_buf) |old| {
        std.heap.page_allocator.free(old);
        g_buf = null;
    }
    g_off = 0;
}

export fn zig_q1_alloc_group_table() callconv(.c) ?*Q1GroupSlot {
    const raw = zig_q1_arena_alloc64(@sizeOf(Q1GroupSlot) * OURO_Q1_NUM_GROUPS) orelse return null;
    const dst: [*]u8 = @ptrCast(raw);
    @memset(dst[0 .. @sizeOf(Q1GroupSlot) * OURO_Q1_NUM_GROUPS], 0);
    return @ptrCast(@alignCast(raw));
}

export fn zig_q1_build_zone_maps(
    l_shipdate: ?[*]const i32,
    len: usize,
    shipdate_hi: i32,
    out_maps: ?[*]Q1ZoneMap,
    max_maps: usize,
) callconv(.c) usize {
    const dates = l_shipdate orelse return 0;
    const maps = out_maps orelse return 0;
    if (len == 0) return 0;

    const total_morsels = (len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    if (total_morsels > max_maps) return 0;

    var m: usize = 0;
    while (m < total_morsels) : (m += 1) {
        const start = m * OURO_MORSEL_ROWS;
        const end = @min(start + OURO_MORSEL_ROWS, len);
        var min_d: i32 = dates[start];
        var max_d: i32 = dates[start];

        var i: usize = start + 1;
        while (i < end) : (i += 1) {
            const d = dates[i];
            if (d < min_d) min_d = d;
            if (d > max_d) max_d = d;
        }

        const flag: u32 = if (max_d <= shipdate_hi)
            OURO_Q1_ZM_ALL_PASS
        else if (min_d > shipdate_hi)
            OURO_Q1_ZM_ALL_SKIP
        else
            OURO_Q1_ZM_MIXED;

        maps[m] = Q1ZoneMap{
            .min_date = min_d,
            .max_date = max_d,
            .row_count = @intCast(end - start),
            .flags = flag,
        };
    }
    return total_morsels;
}

export fn zig_q1_morsel_classify(zm: ?*const Q1ZoneMap, shipdate_hi: i32) callconv(.c) u32 {
    const p = zm orelse return OURO_Q1_ZM_MIXED;
    if (p.row_count == 0 or p.min_date > shipdate_hi) return OURO_Q1_ZM_ALL_SKIP;
    if (p.max_date <= shipdate_hi) return OURO_Q1_ZM_ALL_PASS;
    return OURO_Q1_ZM_MIXED;
}
