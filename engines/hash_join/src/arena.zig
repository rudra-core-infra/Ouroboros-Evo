//! Ouroboros-Evo v2.0 (Experiment 3 — Radix-Partitioned AVX-512F Hash Join)
//! Freestanding 64B Partition Slab Allocator, Radix Histogram & Probe Zone-Map Builder
//! (Zig 0.17.1, -O ReleaseFast -fPIC, callconv(.c))

const std = @import("std");

pub const OURO_MORSEL_ROWS: usize = 65536;
pub const OURO_OK: i32 = 0;
pub const OURO_ERR_NULL_PTR: i32 = 1;

pub const OURO_HJ_ZM_MIXED: u32 = 0;
pub const OURO_HJ_ZM_ALL_PASS: u32 = 1;
pub const OURO_HJ_ZM_ALL_SKIP: u32 = 2;

pub const HJZoneMap = extern struct {
    min_date: i32,
    max_date: i32,
    row_count: u32,
    flags: u32,
};

comptime {
    if (@sizeOf(HJZoneMap) != 16) @compileError("HJZoneMap size mismatch");
    if (@offsetOf(HJZoneMap, "min_date") != 0) @compileError("min_date offset mismatch");
    if (@offsetOf(HJZoneMap, "max_date") != 4) @compileError("max_date offset mismatch");
    if (@offsetOf(HJZoneMap, "row_count") != 8) @compileError("row_count offset mismatch");
    if (@offsetOf(HJZoneMap, "flags") != 12) @compileError("flags offset mismatch");
}

const DEFAULT_CAP: usize = 64 * 1024 * 1024;
var g_buf: ?[]align(64) u8 = null;
var g_off: usize = 0;

export fn zig_hj_arena_init(capacity_bytes: usize) callconv(.c) i32 {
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

export fn zig_hj_arena_alloc64(bytes: usize) callconv(.c) ?*anyopaque {
    const buf = g_buf orelse return null;
    const aligned = (bytes + 63) & ~@as(usize, 63);
    if (aligned == 0 or g_off + aligned > buf.len) return null;
    const ptr = buf.ptr + g_off;
    g_off += aligned;
    return @ptrCast(ptr);
}

export fn zig_hj_arena_reset() callconv(.c) void {
    g_off = 0;
}

export fn zig_hj_arena_deinit() callconv(.c) void {
    if (g_buf) |old| {
        std.heap.page_allocator.free(old);
        g_buf = null;
    }
    g_off = 0;
}

export fn zig_hj_build_zone_maps(
    l_shipdate: ?[*]const i32,
    len: usize,
    date_lo: i32,
    date_hi: i32,
    out_maps: ?[*]HJZoneMap,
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
        var mn: i32 = dates[start];
        var mx: i32 = dates[start];
        var i: usize = start + 1;
        while (i < end) : (i += 1) {
            const d = dates[i];
            if (d < mn) mn = d;
            if (d > mx) mx = d;
        }
        const flag: u32 = if (mx < date_lo or mn >= date_hi)
            OURO_HJ_ZM_ALL_SKIP
        else if (mn >= date_lo and mx < date_hi)
            OURO_HJ_ZM_ALL_PASS
        else
            OURO_HJ_ZM_MIXED;
        maps[m] = HJZoneMap{
            .min_date = mn,
            .max_date = mx,
            .row_count = @intCast(end - start),
            .flags = flag,
        };
    }
    return total_morsels;
}

export fn zig_hj_morsel_classify(zm: ?*const HJZoneMap, date_lo: i32, date_hi: i32) callconv(.c) u32 {
    const p = zm orelse return OURO_HJ_ZM_MIXED;
    if (p.row_count == 0 or p.max_date < date_lo or p.min_date >= date_hi) return OURO_HJ_ZM_ALL_SKIP;
    if (p.min_date >= date_lo and p.max_date < date_hi) return OURO_HJ_ZM_ALL_PASS;
    return OURO_HJ_ZM_MIXED;
}

export fn zig_hj_radix_hist(
    keys: ?[*]const i32,
    len: usize,
    hash_mult: u32,
    radix_bits: u32,
    out_counts: ?[*]u32,
) callconv(.c) void {
    const ks = keys orelse return;
    const cnt = out_counts orelse return;
    if (radix_bits == 0 or radix_bits > 8) return;
    const nparts: usize = @as(usize, 1) << @intCast(radix_bits);
    const shift: u5 = @intCast(32 - radix_bits);
    @memset(cnt[0..nparts], 0);
    var i: usize = 0;
    while (i < len) : (i += 1) {
        const uk: u32 = @bitCast(ks[i]);
        const h: u32 = uk *% hash_mult;
        const pid: usize = @intCast(h >> shift);
        cnt[pid] += 1;
    }
}
