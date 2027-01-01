//! Ouroboros-Evo v3.3 — Zig 0.17.1 Unified Multi-Type Compressed Columnar Layer
//! Supports:
//!   - OURO_V3_COL_I32:      16-lane vertical (FastLanes) FOR bit-packing (W = 1..32, INT32_MIN..MAX)
//!   - OURO_V3_COL_F64_ALP:  Adaptive Lossless Floating-Point (bit-exact IEEE-754 via sparse exceptions)
//!   - OURO_V3_COL_STR_FSST: Dict (<=65,536) + FSST (<=255 syms + 0xFF esc) + vertical bit-packed codes
//!   - Apache Arrow NULL validity bitmaps (1=valid, 0=NULL, 64B-aligned)
//!   - Per-512-row-block V3ZoneMap
//!
//! Zig 0.17.1 rule: always initialize fixed arrays with `@splat(0)`, never `[_]T{0} ** N`.

const std = @import("std");

const BLOCK_ROWS: usize = 512;
const LANES: usize = 16;
const VECS_PER_BLOCK: usize = 32;

const OURO_V3_OK: i32 = 0;
const OURO_V3_ERR_INVALID_ARG: i32 = -1;
const OURO_V3_ERR_UNSUPPORTED_W: i32 = -8;
const OURO_V3_ERR_OOM: i32 = -10;
const OURO_V3_ERR_DICT_OVERFLOW: i32 = -11;

const OURO_V3_COL_I32: u8 = 1;
const OURO_V3_COL_F64_ALP: u8 = 2;
const OURO_V3_COL_STR_FSST: u8 = 3;

const MAX_DICT_ENTRIES: usize = 65536;
const FSST_MAX_SYMS: usize = 255;
const FSST_ESC: u8 = 0xFF;

const POW10: [19]f64 = .{
    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,
    1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18,
};

pub const V3AlpExc = extern struct {
    local_row: u16,
    pad0: u16,
    pad1: u32,
    raw_bits: u64,
};

pub const V3ZoneMap = extern struct {
    min_i64: i64,
    max_i64: i64,
    min_f64: f64,
    max_f64: f64,
    has_null: u8,
    all_null: u8,
    has_exceptions: u8,
    pad0: [5]u8,
    exc_offset: u32,
    exc_count: u32,
    pad1: [16]u8,
};

pub const V3FsstTable = extern struct {
    sym_bytes: [FSST_MAX_SYMS][8]u8,
    sym_lens: [FSST_MAX_SYMS]u8,
    num_syms: u8,
    pad: [64]u8,
};

pub const V3Column = extern struct {
    data: ?[*]u32,
    null_bitmap: ?[*]u64,
    zone_maps: ?[*]V3ZoneMap,
    exc_entries: ?[*]V3AlpExc,
    fsst: ?*V3FsstTable,
    dict_blob: ?[*]u8,
    dict_offsets: ?[*]u32,
    dict_raw_lens: ?[*]u32,
    dict_size: usize,
    dict_blob_bytes: usize,
    dict_raw_bytes: usize,
    exc_total: usize,
    num_rows: usize,
    num_blocks: usize,
    data_bytes: usize,
    null_bytes: usize,
    base_i64: i64,
    col_min_f64: f64,
    col_max_f64: f64,
    col_min_i64: i64,
    col_max_i64: i64,
    col_type: u8,
    bit_width: u8,
    alp_e: u8,
    alp_f: u8,
    has_any_null: u8,
    has_any_exc: u8,
    pad: [10]u8,
};

export fn ouro_v3_alloc_64(bytes: usize) callconv(.c) ?*anyopaque {
    if (bytes == 0) return null;
    const aligned = std.mem.alignForward(usize, bytes, 64);
    const slice = std.heap.page_allocator.alignedAlloc(u8, .@"64", aligned) catch return null;
    @memset(slice, 0);
    return @ptrCast(slice.ptr);
}

export fn ouro_v3_free_64(ptr: ?*anyopaque, bytes: usize) callconv(.c) void {
    const p = ptr orelse return;
    if (bytes == 0) return;
    const aligned = std.mem.alignForward(usize, bytes, 64);
    const byte_ptr: [*]align(64) u8 = @ptrCast(@alignCast(p));
    std.heap.page_allocator.free(byte_ptr[0..aligned]);
}

export fn ouro_v3_calc_packed_bytes(len: usize, bit_width: u8) callconv(.c) usize {
    if (len == 0 or bit_width == 0 or bit_width > 32) return 0;
    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    return num_blocks * @as(usize, bit_width) * LANES * @sizeOf(u32);
}

export fn ouro_v3_calc_bitmap_bytes(len: usize) callconv(.c) usize {
    if (len == 0) return 0;
    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    return num_blocks * 64;
}

inline fn isValid(bm: ?[*]const u64, row: usize) bool {
    const ptr = bm orelse return true;
    return ((ptr[row >> 6] >> @intCast(row & 63)) & 1) != 0;
}

inline fn minBitWidthU64(span: u64) u8 {
    if (span == 0) return 1;
    if (span > 0xFFFF_FFFF) return 32;
    return @intCast(32 - @clz(@as(u32, @intCast(span))));
}

inline fn packBlockVertical(
    deltas: *const [BLOCK_ROWS]u32,
    valid_rows: usize,
    bit_width: u8,
    blk_dst: [*]u32,
) void {
    const w: usize = @intCast(bit_width);
    @memset(blk_dst[0 .. w * LANES], 0);
    const mask: u32 = if (bit_width == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(bit_width)) - 1;

    var v: usize = 0;
    while (v < VECS_PER_BLOCK) : (v += 1) {
        const vrow = v * LANES;
        if (vrow >= valid_rows) break;
        const bit_off = v * w;
        const word_idx = bit_off >> 5;
        const bit_pos: u5 = @intCast(bit_off & 31);
        const crosses = (bit_pos != 0) and (@as(usize, bit_pos) + w > 32);
        const nlanes = @min(LANES, valid_rows - vrow);
        var lane: usize = 0;
        while (lane < nlanes) : (lane += 1) {
            const d = deltas[vrow + lane] & mask;
            blk_dst[word_idx * LANES + lane] |= d << bit_pos;
            if (crosses) {
                const rshift: u5 = @intCast(32 - @as(usize, bit_pos));
                blk_dst[(word_idx + 1) * LANES + lane] |= d >> rshift;
            }
        }
    }
}

inline fn unpackVecVertical(
    blk_src: [*]const u32,
    bit_width: u8,
    v: usize,
    out_vec: *[LANES]u32,
) void {
    const w: usize = @intCast(bit_width);
    const mask: u32 = if (bit_width == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(bit_width)) - 1;
    const bit_off = v * w;
    const word_idx = bit_off >> 5;
    const bit_pos: u5 = @intCast(bit_off & 31);
    const crosses = (bit_pos != 0) and (@as(usize, bit_pos) + w > 32);

    var lane: usize = 0;
    while (lane < LANES) : (lane += 1) {
        var d = blk_src[word_idx * LANES + lane] >> bit_pos;
        if (crosses) {
            const lshift: u5 = @intCast(32 - @as(usize, bit_pos));
            d |= blk_src[(word_idx + 1) * LANES + lane] << lshift;
        }
        out_vec[lane] = d & mask;
    }
}

fn copyNullBitmap(src_opt: ?[*]const u64, len: usize) ?[*]u64 {
    const src = src_opt orelse return null;
    if (len == 0) return null;
    const nb = ouro_v3_calc_bitmap_bytes(len);
    const raw = ouro_v3_alloc_64(nb) orelse return null;
    const dst: [*]u64 = @ptrCast(@alignCast(raw));
    const nwords = (len + 63) / 64;
    @memcpy(dst[0..nwords], src[0..nwords]);
    const rem = len & 63;
    if (rem != 0) {
        const tail_mask: u64 = (@as(u64, 1) << @intCast(rem)) - 1;
        dst[nwords - 1] &= tail_mask;
    }
    return dst;
}

export fn ouro_v3_free_column(col_opt: ?*V3Column) callconv(.c) void {
    const col = col_opt orelse return;
    if (col.data) |p| ouro_v3_free_64(@ptrCast(p), col.data_bytes);
    if (col.null_bitmap) |p| ouro_v3_free_64(@ptrCast(p), col.null_bytes);
    if (col.zone_maps) |p| ouro_v3_free_64(@ptrCast(p), col.num_blocks * @sizeOf(V3ZoneMap));
    if (col.exc_entries) |p| ouro_v3_free_64(@ptrCast(p), col.exc_total * @sizeOf(V3AlpExc));
    if (col.fsst) |p| ouro_v3_free_64(@ptrCast(p), @sizeOf(V3FsstTable));
    if (col.dict_blob) |p| ouro_v3_free_64(@ptrCast(p), col.dict_blob_bytes);
    if (col.dict_offsets) |p| ouro_v3_free_64(@ptrCast(p), (col.dict_size + 1) * @sizeOf(u32));
    if (col.dict_raw_lens) |p| ouro_v3_free_64(@ptrCast(p), col.dict_size * @sizeOf(u32));
    col.* = std.mem.zeroes(V3Column);
}

export fn ouro_v3_pack_i32(
    src_opt: ?[*]const i32,
    null_bm: ?[*]const u64,
    len: usize,
    out_opt: ?*V3Column,
) callconv(.c) i32 {
    const out = out_opt orelse return OURO_V3_ERR_INVALID_ARG;
    out.* = std.mem.zeroes(V3Column);
    out.col_type = OURO_V3_COL_I32;
    out.bit_width = 1;
    out.num_rows = len;
    if (len == 0) return OURO_V3_OK;
    const src = src_opt orelse return OURO_V3_ERR_INVALID_ARG;

    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    out.num_blocks = num_blocks;

    var mn: i32 = std.math.maxInt(i32);
    var mx: i32 = std.math.minInt(i32);
    var any_valid = false;
    var any_null = false;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        if (isValid(null_bm, i)) {
            const v = src[i];
            if (!any_valid) {
                mn = v;
                mx = v;
                any_valid = true;
            } else {
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        } else {
            any_null = true;
        }
    }
    if (!any_valid) {
        mn = 0;
        mx = 0;
    }
    const span_u64: u64 = @intCast(@as(i64, mx) - @as(i64, mn));
    const bw: u8 = minBitWidthU64(span_u64);
    out.base_i64 = mn;
    out.col_min_i64 = mn;
    out.col_max_i64 = mx;
    out.col_min_f64 = @floatFromInt(mn);
    out.col_max_f64 = @floatFromInt(mx);
    out.bit_width = bw;
    out.has_any_null = if (any_null) 1 else 0;

    const data_bytes = ouro_v3_calc_packed_bytes(len, bw);
    const data_raw = ouro_v3_alloc_64(data_bytes) orelse return OURO_V3_ERR_OOM;
    const data_ptr: [*]u32 = @ptrCast(@alignCast(data_raw));
    out.data = data_ptr;
    out.data_bytes = data_bytes;

    const zm_bytes = num_blocks * @sizeOf(V3ZoneMap);
    const zm_raw = ouro_v3_alloc_64(zm_bytes) orelse {
        ouro_v3_free_column(out);
        return OURO_V3_ERR_OOM;
    };
    const zm_ptr: [*]V3ZoneMap = @ptrCast(@alignCast(zm_raw));
    out.zone_maps = zm_ptr;

    if (any_null and null_bm != null) {
        out.null_bitmap = copyNullBitmap(null_bm, len) orelse {
            ouro_v3_free_column(out);
            return OURO_V3_ERR_OOM;
        };
        out.null_bytes = ouro_v3_calc_bitmap_bytes(len);
    }

    const base_u: u32 = @bitCast(mn);
    var deltas: [BLOCK_ROWS]u32 = @splat(0);
    const w: usize = @intCast(bw);

    var b: usize = 0;
    while (b < num_blocks) : (b += 1) {
        const rstart = b * BLOCK_ROWS;
        const rcount = @min(BLOCK_ROWS, len - rstart);
        var bmin: i32 = std.math.maxInt(i32);
        var bmax: i32 = std.math.minInt(i32);
        var b_valid = false;
        var b_null = false;

        var lr: usize = 0;
        while (lr < rcount) : (lr += 1) {
            const val = src[rstart + lr];
            const raw_u: u32 = @bitCast(val);
            deltas[lr] = raw_u -% base_u;
            if (isValid(null_bm, rstart + lr)) {
                if (!b_valid) {
                    bmin = val;
                    bmax = val;
                    b_valid = true;
                } else {
                    if (val < bmin) bmin = val;
                    if (val > bmax) bmax = val;
                }
            } else {
                b_null = true;
            }
        }
        packBlockVertical(&deltas, rcount, bw, data_ptr + b * w * LANES);
        zm_ptr[b] = V3ZoneMap{
            .min_i64 = if (b_valid) bmin else 0,
            .max_i64 = if (b_valid) bmax else 0,
            .min_f64 = if (b_valid) @floatFromInt(bmin) else 0.0,
            .max_f64 = if (b_valid) @floatFromInt(bmax) else 0.0,
            .has_null = if (b_null) 1 else 0,
            .all_null = if (!b_valid) 1 else 0,
            .has_exceptions = 0,
            .pad0 = @splat(0),
            .exc_offset = 0,
            .exc_count = 0,
            .pad1 = @splat(0),
        };
    }
    return OURO_V3_OK;
}

export fn ouro_v3_unpack_i32(col_opt: ?*const V3Column, dst_opt: ?[*]i32) callconv(.c) i32 {
    const col = col_opt orelse return OURO_V3_ERR_INVALID_ARG;
    if (col.col_type != OURO_V3_COL_I32) return OURO_V3_ERR_INVALID_ARG;
    if (col.bit_width == 0 or col.bit_width > 32) return OURO_V3_ERR_UNSUPPORTED_W;
    if (col.num_rows == 0) return OURO_V3_OK;
    const dst = dst_opt orelse return OURO_V3_ERR_INVALID_ARG;
    const data = col.data orelse return OURO_V3_ERR_INVALID_ARG;

    const w: usize = @intCast(col.bit_width);
    const base_u: u32 = @bitCast(@as(i32, @truncate(col.base_i64)));
    var vec: [LANES]u32 = @splat(0);

    var b: usize = 0;
    while (b < col.num_blocks) : (b += 1) {
        const blk = data + b * w * LANES;
        const rbase = b * BLOCK_ROWS;
        var v: usize = 0;
        while (v < VECS_PER_BLOCK) : (v += 1) {
            const vrow = rbase + v * LANES;
            if (vrow >= col.num_rows) break;
            unpackVecVertical(blk, col.bit_width, v, &vec);
            const nlanes = @min(LANES, col.num_rows - vrow);
            var lane: usize = 0;
            while (lane < nlanes) : (lane += 1) {
                dst[vrow + lane] = @bitCast(vec[lane] +% base_u);
            }
        }
    }
    return OURO_V3_OK;
}

inline fn alpEncodeOne(val: f64, e: u8, f: u8) ?i64 {
    if (!std.math.isFinite(val)) return null;
    const scaled = (val * POW10[e]) / POW10[f];
    if (!std.math.isFinite(scaled)) return null;
    const lim: f64 = 4.5e15;
    if (scaled < -lim or scaled > lim) return null;
    const enc: i64 = @intFromFloat(@round(scaled));
    const dec: f64 = (@as(f64, @floatFromInt(enc)) * POW10[f]) / POW10[e];
    if (@as(u64, @bitCast(dec)) == @as(u64, @bitCast(val))) {
        return enc;
    }
    return null;
}

export fn ouro_v3_pack_f64_alp(
    src_opt: ?[*]const f64,
    null_bm: ?[*]const u64,
    len: usize,
    out_opt: ?*V3Column,
) callconv(.c) i32 {
    const out = out_opt orelse return OURO_V3_ERR_INVALID_ARG;
    out.* = std.mem.zeroes(V3Column);
    out.col_type = OURO_V3_COL_F64_ALP;
    out.bit_width = 1;
    out.num_rows = len;
    if (len == 0) return OURO_V3_OK;
    const src = src_opt orelse return OURO_V3_ERR_INVALID_ARG;

    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    out.num_blocks = num_blocks;

    var samples: [256]f64 = @splat(0.0);
    var n_samp: usize = 0;
    const stride: usize = @max(1, len / 256);
    var si: usize = 0;
    while (si < len and n_samp < 256) : (si += stride) {
        if (isValid(null_bm, si)) {
            samples[n_samp] = src[si];
            n_samp += 1;
        }
    }

    var best_e: u8 = 0;
    var best_f: u8 = 0;
    var best_hits: usize = 0;
    var best_bw: u8 = 32;
    var best_base: i64 = 0;

    var e: u8 = 0;
    while (e <= 12) : (e += 1) {
        var f: u8 = 0;
        while (f <= e) : (f += 1) {
            var hits: usize = 0;
            var mn: i64 = std.math.maxInt(i64);
            var mx: i64 = std.math.minInt(i64);
            var k: usize = 0;
            while (k < n_samp) : (k += 1) {
                if (alpEncodeOne(samples[k], e, f)) |enc| {
                    if (hits == 0) {
                        mn = enc;
                        mx = enc;
                    } else {
                        if (enc < mn) mn = enc;
                        if (enc > mx) mx = enc;
                    }
                    hits += 1;
                }
            }
            if (hits == 0) continue;
            const span_i128: i128 = @as(i128, mx) - @as(i128, mn);
            if (span_i128 < 0 or span_i128 > 0xFFFF_FFFF) continue;
            const bw = minBitWidthU64(@intCast(span_i128));
            if (hits > best_hits or (hits == best_hits and bw < best_bw)) {
                best_hits = hits;
                best_e = e;
                best_f = f;
                best_bw = bw;
                best_base = mn;
            }
        }
    }

    var g_min_enc: i64 = best_base;
    var g_max_enc: i64 = best_base;
    var has_enc = false;
    var col_min_f: f64 = 0.0;
    var col_max_f: f64 = 0.0;
    var has_finite = false;
    var has_any_null = false;
    var total_exc: usize = 0;

    const window_lo: i128 = @as(i128, best_base) - (1 << 29);
    const window_hi: i128 = @as(i128, best_base) + (@as(i128, 0xFFFF_FFFF) - (1 << 29));

    var r: usize = 0;
    while (r < len) : (r += 1) {
        const val = src[r];
        if (!isValid(null_bm, r)) {
            has_any_null = true;
            continue;
        }
        if (std.math.isNan(val)) {
            total_exc += 1;
            continue;
        }
        if (!has_finite) {
            col_min_f = val;
            col_max_f = val;
            has_finite = true;
        } else {
            if (val < col_min_f) col_min_f = val;
            if (val > col_max_f) col_max_f = val;
        }
        if (alpEncodeOne(val, best_e, best_f)) |enc| {
            const ei: i128 = enc;
            if (best_hits == 0) {
                total_exc += 1;
            } else if (ei >= window_lo and ei <= window_hi) {
                if (!has_enc) {
                    g_min_enc = enc;
                    g_max_enc = enc;
                    has_enc = true;
                } else {
                    if (enc < g_min_enc) g_min_enc = enc;
                    if (enc > g_max_enc) g_max_enc = enc;
                }
            } else {
                total_exc += 1;
            }
        } else {
            total_exc += 1;
        }
    }

    if (!has_enc) {
        g_min_enc = 0;
        g_max_enc = 0;
    }
    const final_span: u64 = @intCast(@as(i128, g_max_enc) - @as(i128, g_min_enc));
    const final_bw: u8 = minBitWidthU64(final_span);

    out.base_i64 = g_min_enc;
    out.col_min_i64 = g_min_enc;
    out.col_max_i64 = g_max_enc;
    out.col_min_f64 = if (has_finite) col_min_f else 0.0;
    out.col_max_f64 = if (has_finite) col_max_f else 0.0;
    out.bit_width = final_bw;
    out.alp_e = best_e;
    out.alp_f = best_f;
    out.has_any_null = if (has_any_null) 1 else 0;
    out.has_any_exc = if (total_exc > 0) 1 else 0;
    out.exc_total = total_exc;

    const data_bytes = ouro_v3_calc_packed_bytes(len, final_bw);
    const data_raw = ouro_v3_alloc_64(data_bytes) orelse return OURO_V3_ERR_OOM;
    const data_ptr: [*]u32 = @ptrCast(@alignCast(data_raw));
    out.data = data_ptr;
    out.data_bytes = data_bytes;

    const zm_bytes = num_blocks * @sizeOf(V3ZoneMap);
    const zm_raw = ouro_v3_alloc_64(zm_bytes) orelse {
        ouro_v3_free_column(out);
        return OURO_V3_ERR_OOM;
    };
    const zm_ptr: [*]V3ZoneMap = @ptrCast(@alignCast(zm_raw));
    out.zone_maps = zm_ptr;

    if (has_any_null and null_bm != null) {
        out.null_bitmap = copyNullBitmap(null_bm, len) orelse {
            ouro_v3_free_column(out);
            return OURO_V3_ERR_OOM;
        };
        out.null_bytes = ouro_v3_calc_bitmap_bytes(len);
    }

    var exc_ptr: ?[*]V3AlpExc = null;
    if (total_exc > 0) {
        const eb = total_exc * @sizeOf(V3AlpExc);
        const eraw = ouro_v3_alloc_64(eb) orelse {
            ouro_v3_free_column(out);
            return OURO_V3_ERR_OOM;
        };
        exc_ptr = @ptrCast(@alignCast(eraw));
        out.exc_entries = exc_ptr;
    }

    var exc_cursor: usize = 0;
    var deltas: [BLOCK_ROWS]u32 = @splat(0);
    const w: usize = @intCast(final_bw);

    var b: usize = 0;
    while (b < num_blocks) : (b += 1) {
        const rstart = b * BLOCK_ROWS;
        const rcount = @min(BLOCK_ROWS, len - rstart);
        const blk_exc_start = exc_cursor;

        var b_min_i: i64 = std.math.maxInt(i64);
        var b_max_i: i64 = std.math.minInt(i64);
        var b_min_f: f64 = 0.0;
        var b_max_f: f64 = 0.0;
        var b_valid = false;
        var b_has_f = false;
        var b_has_nan = false;
        var b_null = false;

        var lr: usize = 0;
        while (lr < rcount) : (lr += 1) {
            const val = src[rstart + lr];
            const valid = isValid(null_bm, rstart + lr);
            if (!valid) {
                b_null = true;
                deltas[lr] = 0;
                continue;
            }
            if (std.math.isNan(val)) {
                b_has_nan = true;
                b_valid = true;
                deltas[lr] = 0;
                if (exc_ptr) |ep| {
                    ep[exc_cursor] = V3AlpExc{
                        .local_row = @intCast(lr),
                        .pad0 = 0,
                        .pad1 = 0,
                        .raw_bits = @bitCast(val),
                    };
                    exc_cursor += 1;
                }
                continue;
            }
            b_valid = true;
            if (!b_has_f) {
                b_min_f = val;
                b_max_f = val;
                b_has_f = true;
            } else {
                if (val < b_min_f) b_min_f = val;
                if (val > b_max_f) b_max_f = val;
            }

            var encoded = false;
            if (best_hits > 0 and has_enc) {
                if (alpEncodeOne(val, best_e, best_f)) |enc| {
                    if (enc >= g_min_enc and enc <= g_max_enc) {
                        const d: u32 = @intCast(@as(u64, @intCast(enc - g_min_enc)));
                        deltas[lr] = d;
                        if (b_min_i > enc) b_min_i = enc;
                        if (b_max_i < enc) b_max_i = enc;
                        encoded = true;
                    }
                }
            }
            if (!encoded) {
                deltas[lr] = 0;
                if (exc_ptr) |ep| {
                    ep[exc_cursor] = V3AlpExc{
                        .local_row = @intCast(lr),
                        .pad0 = 0,
                        .pad1 = 0,
                        .raw_bits = @bitCast(val),
                    };
                    exc_cursor += 1;
                }
            }
        }
        packBlockVertical(&deltas, rcount, final_bw, data_ptr + b * w * LANES);
        const blk_exc_cnt = exc_cursor - blk_exc_start;
        zm_ptr[b] = V3ZoneMap{
            .min_i64 = if (b_min_i <= b_max_i) b_min_i else 0,
            .max_i64 = if (b_min_i <= b_max_i) b_max_i else 0,
            .min_f64 = if (b_has_nan) std.math.nan(f64) else if (b_has_f) b_min_f else 0.0,
            .max_f64 = if (b_has_nan) std.math.nan(f64) else if (b_has_f) b_max_f else 0.0,
            .has_null = if (b_null) 1 else 0,
            .all_null = if (!b_valid) 1 else 0,
            .has_exceptions = if (blk_exc_cnt > 0) 1 else 0,
            .pad0 = @splat(0),
            .exc_offset = @intCast(blk_exc_start),
            .exc_count = @intCast(blk_exc_cnt),
            .pad1 = @splat(0),
        };
    }
    return OURO_V3_OK;
}

export fn ouro_v3_unpack_f64_alp(col_opt: ?*const V3Column, dst_opt: ?[*]f64) callconv(.c) i32 {
    const col = col_opt orelse return OURO_V3_ERR_INVALID_ARG;
    if (col.col_type != OURO_V3_COL_F64_ALP) return OURO_V3_ERR_INVALID_ARG;
    if (col.bit_width == 0 or col.bit_width > 32) return OURO_V3_ERR_UNSUPPORTED_W;
    if (col.num_rows == 0) return OURO_V3_OK;
    const dst = dst_opt orelse return OURO_V3_ERR_INVALID_ARG;
    const data = col.data orelse return OURO_V3_ERR_INVALID_ARG;
    const zms = col.zone_maps orelse return OURO_V3_ERR_INVALID_ARG;

    const w: usize = @intCast(col.bit_width);
    const e = col.alp_e;
    const f = col.alp_f;
    const base_i = col.base_i64;
    var vec: [LANES]u32 = @splat(0);

    var b: usize = 0;
    while (b < col.num_blocks) : (b += 1) {
        const blk = data + b * w * LANES;
        const rbase = b * BLOCK_ROWS;
        var v: usize = 0;
        while (v < VECS_PER_BLOCK) : (v += 1) {
            const vrow = rbase + v * LANES;
            if (vrow >= col.num_rows) break;
            unpackVecVertical(blk, col.bit_width, v, &vec);
            const nlanes = @min(LANES, col.num_rows - vrow);
            var lane: usize = 0;
            while (lane < nlanes) : (lane += 1) {
                const enc: i64 = base_i + @as(i64, vec[lane]);
                dst[vrow + lane] = (@as(f64, @floatFromInt(enc)) * POW10[f]) / POW10[e];
            }
        }
        const zm = zms[b];
        if (zm.has_exceptions != 0) {
            if (col.exc_entries) |ep| {
                var ei: usize = 0;
                while (ei < zm.exc_count) : (ei += 1) {
                    const ex = ep[zm.exc_offset + ei];
                    dst[rbase + ex.local_row] = @bitCast(ex.raw_bits);
                }
            }
        }
    }
    return OURO_V3_OK;
}

fn fsstTrain(
    alloc: std.mem.Allocator,
    raw_strs: []const []const u8,
    tbl: *V3FsstTable,
) void {
    tbl.* = std.mem.zeroes(V3FsstTable);
    var counts = std.StringHashMap(u32).init(alloc);
    defer counts.deinit();

    const max_sample = @min(raw_strs.len, 2048);
    for (raw_strs[0..max_sample]) |s| {
        const cap = @min(s.len, 96);
        var pos: usize = 0;
        while (pos + 2 <= cap) : (pos += 1) {
            const max_l = @min(@as(usize, 8), cap - pos);
            var l: usize = 2;
            while (l <= max_l) : (l += 1) {
                const sub = s[pos .. pos + l];
                const gop = counts.getOrPut(sub) catch break;
                if (gop.found_existing) {
                    gop.value_ptr.* +|= 1;
                } else {
                    gop.value_ptr.* = 1;
                }
            }
        }
    }

    const Cand = struct { sub: []const u8, gain: u64 };
    var cands: std.ArrayListUnmanaged(Cand) = .empty;
    defer cands.deinit(alloc);

    var it = counts.iterator();
    while (it.next()) |entry| {
        const cnt: u64 = entry.value_ptr.*;
        const l: u64 = entry.key_ptr.len;
        if (cnt >= 2 and l >= 2) {
            cands.append(alloc, .{ .sub = entry.key_ptr.*, .gain = cnt * (l - 1) }) catch break;
        }
    }

    std.sort.block(Cand, cands.items, {}, struct {
        fn less(_: void, a: Cand, b: Cand) bool {
            if (a.gain != b.gain) return a.gain > b.gain;
            return a.sub.len > b.sub.len;
        }
    }.less);

    var n: usize = 0;
    for (cands.items) |c| {
        if (n >= FSST_MAX_SYMS) break;
        @memcpy(tbl.sym_bytes[n][0..c.sub.len], c.sub);
        tbl.sym_lens[n] = @intCast(c.sub.len);
        n += 1;
    }
    tbl.num_syms = @intCast(n);
}

fn fsstEncodeOne(
    tbl: *const V3FsstTable,
    src: []const u8,
    out: *std.ArrayListUnmanaged(u8),
    alloc: std.mem.Allocator,
) bool {
    var pos: usize = 0;
    const nsyms: usize = tbl.num_syms;
    while (pos < src.len) {
        var best_idx: usize = nsyms;
        var best_len: usize = 0;
        var s: usize = 0;
        while (s < nsyms) : (s += 1) {
            const sl: usize = tbl.sym_lens[s];
            if (sl > best_len and pos + sl <= src.len) {
                if (std.mem.eql(u8, src[pos .. pos + sl], tbl.sym_bytes[s][0..sl])) {
                    best_idx = s;
                    best_len = sl;
                    if (best_len == 8) break;
                }
            }
        }
        if (best_idx < nsyms) {
            out.append(alloc, @intCast(best_idx)) catch return false;
            pos += best_len;
        } else {
            out.append(alloc, FSST_ESC) catch return false;
            out.append(alloc, src[pos]) catch return false;
            pos += 1;
        }
    }
    return true;
}

export fn ouro_v3_pack_str(
    ptrs_opt: ?[*]const ?[*]const u8,
    lens_opt: ?[*]const u32,
    null_bm: ?[*]const u64,
    len: usize,
    out_opt: ?*V3Column,
) callconv(.c) i32 {
    const out = out_opt orelse return OURO_V3_ERR_INVALID_ARG;
    out.* = std.mem.zeroes(V3Column);
    out.col_type = OURO_V3_COL_STR_FSST;
    out.bit_width = 1;
    out.num_rows = len;
    if (len == 0) return OURO_V3_OK;
    const ptrs = ptrs_opt orelse return OURO_V3_ERR_INVALID_ARG;
    const lens = lens_opt orelse return OURO_V3_ERR_INVALID_ARG;

    const alloc = std.heap.page_allocator;
    var map = std.StringHashMap(u32).init(alloc);
    defer map.deinit();
    var dict_strs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (dict_strs.items) |s| alloc.free(s);
        dict_strs.deinit(alloc);
    }

    const row_codes = alloc.alloc(u32, len) catch return OURO_V3_ERR_OOM;
    defer alloc.free(row_codes);

    var any_null = false;
    var raw_total: usize = 0;

    var i: usize = 0;
    while (i < len) : (i += 1) {
        if (!isValid(null_bm, i)) {
            any_null = true;
            row_codes[i] = 0;
            continue;
        }
        const sl: usize = lens[i];
        const slice: []const u8 = if (sl == 0) &[_]u8{} else (ptrs[i] orelse return OURO_V3_ERR_INVALID_ARG)[0..sl];
        if (map.get(slice)) |code| {
            row_codes[i] = code;
        } else {
            if (dict_strs.items.len >= MAX_DICT_ENTRIES) return OURO_V3_ERR_DICT_OVERFLOW;
            const dup = alloc.alloc(u8, sl) catch return OURO_V3_ERR_OOM;
            if (sl > 0) @memcpy(dup, slice);
            const code: u32 = @intCast(dict_strs.items.len);
            dict_strs.append(alloc, dup) catch {
                alloc.free(dup);
                return OURO_V3_ERR_OOM;
            };
            map.put(dup, code) catch return OURO_V3_ERR_OOM;
            row_codes[i] = code;
            raw_total += sl;
        }
    }

    const dict_size = dict_strs.items.len;
    const max_code: u64 = if (dict_size <= 1) 0 else dict_size - 1;
    const bw: u8 = minBitWidthU64(max_code);
    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;

    out.dict_size = dict_size;
    out.dict_raw_bytes = raw_total;
    out.num_blocks = num_blocks;
    out.bit_width = bw;
    out.base_i64 = 0;
    out.col_min_i64 = 0;
    out.col_max_i64 = @intCast(max_code);
    out.col_min_f64 = 0.0;
    out.col_max_f64 = @floatFromInt(max_code);
    out.has_any_null = if (any_null) 1 else 0;

    const fsst_raw = ouro_v3_alloc_64(@sizeOf(V3FsstTable)) orelse return OURO_V3_ERR_OOM;
    const fsst_ptr: *V3FsstTable = @ptrCast(@alignCast(fsst_raw));
    out.fsst = fsst_ptr;

    const ro_strs = alloc.alloc([]const u8, dict_size) catch {
        ouro_v3_free_column(out);
        return OURO_V3_ERR_OOM;
    };
    defer alloc.free(ro_strs);
    for (dict_strs.items, 0..) |s, idx| ro_strs[idx] = s;
    fsstTrain(alloc, ro_strs, fsst_ptr);

    var blob: std.ArrayListUnmanaged(u8) = .empty;
    defer blob.deinit(alloc);

    const off_bytes = (dict_size + 1) * @sizeOf(u32);
    const off_raw = ouro_v3_alloc_64(off_bytes) orelse {
        ouro_v3_free_column(out);
        return OURO_V3_ERR_OOM;
    };
    const off_ptr: [*]u32 = @ptrCast(@alignCast(off_raw));
    out.dict_offsets = off_ptr;

    if (dict_size > 0) {
        const len_bytes = dict_size * @sizeOf(u32);
        const len_raw = ouro_v3_alloc_64(len_bytes) orelse {
            ouro_v3_free_column(out);
            return OURO_V3_ERR_OOM;
        };
        const len_ptr: [*]u32 = @ptrCast(@alignCast(len_raw));
        out.dict_raw_lens = len_ptr;

        for (dict_strs.items, 0..) |s, idx| {
            off_ptr[idx] = @intCast(blob.items.len);
            len_ptr[idx] = @intCast(s.len);
            if (!fsstEncodeOne(fsst_ptr, s, &blob, alloc)) {
                ouro_v3_free_column(out);
                return OURO_V3_ERR_OOM;
            }
        }
    }
    off_ptr[dict_size] = @intCast(blob.items.len);

    if (blob.items.len > 0) {
        const b_raw = ouro_v3_alloc_64(blob.items.len) orelse {
            ouro_v3_free_column(out);
            return OURO_V3_ERR_OOM;
        };
        const b_ptr: [*]u8 = @ptrCast(@alignCast(b_raw));
        @memcpy(b_ptr[0..blob.items.len], blob.items);
        out.dict_blob = b_ptr;
        out.dict_blob_bytes = blob.items.len;
    }

    const data_bytes = ouro_v3_calc_packed_bytes(len, bw);
    const c_raw = ouro_v3_alloc_64(data_bytes) orelse {
        ouro_v3_free_column(out);
        return OURO_V3_ERR_OOM;
    };
    const c_ptr: [*]u32 = @ptrCast(@alignCast(c_raw));
    out.data = c_ptr;
    out.data_bytes = data_bytes;

    const zm_bytes = num_blocks * @sizeOf(V3ZoneMap);
    const zm_raw = ouro_v3_alloc_64(zm_bytes) orelse {
        ouro_v3_free_column(out);
        return OURO_V3_ERR_OOM;
    };
    const zm_ptr: [*]V3ZoneMap = @ptrCast(@alignCast(zm_raw));
    out.zone_maps = zm_ptr;

    if (any_null and null_bm != null) {
        out.null_bitmap = copyNullBitmap(null_bm, len) orelse {
            ouro_v3_free_column(out);
            return OURO_V3_ERR_OOM;
        };
        out.null_bytes = ouro_v3_calc_bitmap_bytes(len);
    }

    var deltas: [BLOCK_ROWS]u32 = @splat(0);
    const w: usize = @intCast(bw);
    var b: usize = 0;
    while (b < num_blocks) : (b += 1) {
        const rstart = b * BLOCK_ROWS;
        const rcount = @min(BLOCK_ROWS, len - rstart);
        var bmin: i64 = std.math.maxInt(i64);
        var bmax: i64 = std.math.minInt(i64);
        var b_valid = false;
        var b_null = false;

        var lr: usize = 0;
        while (lr < rcount) : (lr += 1) {
            const c = row_codes[rstart + lr];
            deltas[lr] = c;
            if (isValid(null_bm, rstart + lr)) {
                const ci: i64 = @intCast(c);
                if (!b_valid) {
                    bmin = ci;
                    bmax = ci;
                    b_valid = true;
                } else {
                    if (ci < bmin) bmin = ci;
                    if (ci > bmax) bmax = ci;
                }
            } else {
                b_null = true;
            }
        }
        packBlockVertical(&deltas, rcount, bw, c_ptr + b * w * LANES);
        zm_ptr[b] = V3ZoneMap{
            .min_i64 = if (b_valid) bmin else 0,
            .max_i64 = if (b_valid) bmax else 0,
            .min_f64 = if (b_valid) @floatFromInt(bmin) else 0.0,
            .max_f64 = if (b_valid) @floatFromInt(bmax) else 0.0,
            .has_null = if (b_null) 1 else 0,
            .all_null = if (!b_valid) 1 else 0,
            .has_exceptions = 0,
            .pad0 = @splat(0),
            .exc_offset = 0,
            .exc_count = 0,
            .pad1 = @splat(0),
        };
    }
    return OURO_V3_OK;
}

export fn ouro_v3_str_decode_dict_entry(
    col_opt: ?*const V3Column,
    code: u32,
    out_buf_opt: ?[*]u8,
    out_cap: usize,
    out_len_opt: ?*u32,
) callconv(.c) i32 {
    const col = col_opt orelse return OURO_V3_ERR_INVALID_ARG;
    const out_len = out_len_opt orelse return OURO_V3_ERR_INVALID_ARG;
    if (col.col_type != OURO_V3_COL_STR_FSST) return OURO_V3_ERR_INVALID_ARG;
    if (code >= col.dict_size) return OURO_V3_ERR_INVALID_ARG;
    const raw_lens = col.dict_raw_lens orelse return OURO_V3_ERR_INVALID_ARG;
    const offsets = col.dict_offsets orelse return OURO_V3_ERR_INVALID_ARG;
    const fsst = col.fsst orelse return OURO_V3_ERR_INVALID_ARG;

    const rlen: usize = raw_lens[code];
    out_len.* = @intCast(rlen);
    if (rlen == 0) return OURO_V3_OK;
    if (out_cap < rlen) return OURO_V3_ERR_INVALID_ARG;
    const out_buf = out_buf_opt orelse return OURO_V3_ERR_INVALID_ARG;
    const blob = col.dict_blob orelse return OURO_V3_ERR_INVALID_ARG;

    const start: usize = offsets[code];
    const end: usize = offsets[code + 1];
    var p: usize = start;
    var wp: usize = 0;
    while (p < end) {
        const tag = blob[p];
        p += 1;
        if (tag == FSST_ESC) {
            if (p >= end or wp >= out_cap) return OURO_V3_ERR_INVALID_ARG;
            out_buf[wp] = blob[p];
            p += 1;
            wp += 1;
        } else {
            if (tag >= fsst.num_syms) return OURO_V3_ERR_INVALID_ARG;
            const sl: usize = fsst.sym_lens[tag];
            if (wp + sl > out_cap) return OURO_V3_ERR_INVALID_ARG;
            @memcpy(out_buf[wp .. wp + sl], fsst.sym_bytes[tag][0..sl]);
            wp += sl;
        }
    }
    out_len.* = @intCast(wp);
    return OURO_V3_OK;
}
