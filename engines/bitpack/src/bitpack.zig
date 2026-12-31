//! Ouroboros-Evo v2.4 — Freestanding 16-Lane Vertical (FastLanes-style) Bit-Packer & FOR Encoder
//! Zig 0.17.1 (-O ReleaseFast -fPIC -mcpu=$(ZIG_CPU), lowercase callconv(.c))

const std = @import("std");

const BLOCK_ROWS: usize = 512;
const LANES: usize = 16;
const VECS_PER_BLOCK: usize = 32;

const OURO_OK: i32 = 0;
const OURO_ERR_INVALID_ARG: i32 = -1;
const OURO_ERR_UNSUPPORTED_W: i32 = -9;

pub const BPZoneMap = extern struct {
    min_date: i32,
    max_date: i32,
    start_block: usize,
    num_blocks: usize,
};

export fn ouro_zig_alloc_64(bytes: usize) callconv(.c) ?*anyopaque {
    if (bytes == 0) return null;
    const aligned = std.mem.alignForward(usize, bytes, 64);
    const slice = std.heap.page_allocator.alignedAlloc(u8, .@"64", aligned) catch return null;
    @memset(slice, 0);
    return @ptrCast(slice.ptr);
}

export fn ouro_zig_free_64(ptr: ?*anyopaque, bytes: usize) callconv(.c) void {
    const p = ptr orelse return;
    if (bytes == 0) return;
    const aligned = std.mem.alignForward(usize, bytes, 64);
    const byte_ptr: [*]align(64) u8 = @ptrCast(@alignCast(p));
    std.heap.page_allocator.free(byte_ptr[0..aligned]);
}

export fn ouro_zig_bitpack_calc_bytes(len: usize, bit_width: u8) callconv(.c) usize {
    if (len == 0 or bit_width == 0 or bit_width > 32) return 0;
    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    return num_blocks * @as(usize, bit_width) * LANES * @sizeOf(u32);
}

/// Encodes `len` signed i32 values into 512-row vertical 16-lane bit-packed mini-blocks.
/// Within each mini-block (32 vectors x 16 lanes), lane L stores its 32 W-bit deltas
/// consecutively across W 64-byte words (`words[0..W-1]`, 16 x u32 per word).
/// Tail rows beyond `len` in the final mini-block are zero-padded.
export fn ouro_zig_bitpack_encode_i32(
    src_opt: ?[*]const i32,
    len: usize,
    base_i32: i32,
    bit_width: u8,
    dst_opt: ?[*]u32,
    dst_u32_cap: usize,
) callconv(.c) i32 {
    if (bit_width == 0 or bit_width > 32) return OURO_ERR_UNSUPPORTED_W;
    if (len == 0) return OURO_OK;
    const src = src_opt orelse return OURO_ERR_INVALID_ARG;
    const dst = dst_opt orelse return OURO_ERR_INVALID_ARG;

    const w: usize = @intCast(bit_width);
    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    const needed_u32 = num_blocks * w * LANES;
    if (dst_u32_cap < needed_u32) return OURO_ERR_INVALID_ARG;

    const mask: u32 = if (bit_width == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(bit_width)) - 1;
    const base_u: u32 = @bitCast(base_i32);

    var b: usize = 0;
    while (b < num_blocks) : (b += 1) {
        const blk_dst = dst[b * w * LANES .. (b + 1) * w * LANES];
        @memset(blk_dst, 0);

        const row_base = b * BLOCK_ROWS;
        var v: usize = 0;
        while (v < VECS_PER_BLOCK) : (v += 1) {
            const vec_row = row_base + v * LANES;
            if (vec_row >= len) break;

            const bit_off = v * w;
            const word_idx = bit_off >> 5;
            const bit_pos: u5 = @intCast(bit_off & 31);
            const crosses = (bit_pos != 0) and (@as(usize, bit_pos) + w > 32);

            const valid_lanes: usize = @min(LANES, len - vec_row);
            var lane: usize = 0;
            while (lane < valid_lanes) : (lane += 1) {
                const raw_u: u32 = @bitCast(src[vec_row + lane]);
                const delta: u32 = (raw_u -% base_u) & mask;
                blk_dst[word_idx * LANES + lane] |= (delta << bit_pos);
                if (crosses) {
                    const rshift: u5 = @intCast(32 - @as(usize, bit_pos));
                    blk_dst[(word_idx + 1) * LANES + lane] |= (delta >> rshift);
                }
            }
        }
    }
    return OURO_OK;
}

/// Losslessly decodes `len` i32 values from vertical 16-lane bit-packed mini-blocks.
export fn ouro_zig_bitpack_decode_i32(
    src_opt: ?[*]const u32,
    len: usize,
    base_i32: i32,
    bit_width: u8,
    dst_opt: ?[*]i32,
) callconv(.c) i32 {
    if (bit_width == 0 or bit_width > 32) return OURO_ERR_UNSUPPORTED_W;
    if (len == 0) return OURO_OK;
    const src = src_opt orelse return OURO_ERR_INVALID_ARG;
    const dst = dst_opt orelse return OURO_ERR_INVALID_ARG;

    const w: usize = @intCast(bit_width);
    const num_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    const mask: u32 = if (bit_width == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(bit_width)) - 1;
    const base_u: u32 = @bitCast(base_i32);

    var b: usize = 0;
    while (b < num_blocks) : (b += 1) {
        const blk_src = src[b * w * LANES .. (b + 1) * w * LANES];
        const row_base = b * BLOCK_ROWS;
        var v: usize = 0;
        while (v < VECS_PER_BLOCK) : (v += 1) {
            const vec_row = row_base + v * LANES;
            if (vec_row >= len) break;

            const bit_off = v * w;
            const word_idx = bit_off >> 5;
            const bit_pos: u5 = @intCast(bit_off & 31);
            const crosses = (bit_pos != 0) and (@as(usize, bit_pos) + w > 32);

            const valid_lanes: usize = @min(LANES, len - vec_row);
            var lane: usize = 0;
            while (lane < valid_lanes) : (lane += 1) {
                var delta: u32 = blk_src[word_idx * LANES + lane] >> bit_pos;
                if (crosses) {
                    const lshift: u5 = @intCast(32 - @as(usize, bit_pos));
                    delta |= blk_src[(word_idx + 1) * LANES + lane] << lshift;
                }
                delta &= mask;
                dst[vec_row + lane] = @bitCast(delta +% base_u);
            }
        }
    }
    return OURO_OK;
}

export fn ouro_zig_build_zonemaps(
    dates_opt: ?[*]const i32,
    len: usize,
    blocks_per_zm: usize,
    out_opt: ?[*]BPZoneMap,
    zm_cap: usize,
) callconv(.c) void {
    if (len == 0 or blocks_per_zm == 0 or zm_cap == 0) return;
    const dates = dates_opt orelse return;
    const out = out_opt orelse return;

    const total_blocks = (len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    var zm_idx: usize = 0;
    var blk_start: usize = 0;
    while (blk_start < total_blocks and zm_idx < zm_cap) : ({
        blk_start += blocks_per_zm;
        zm_idx += 1;
    }) {
        const blk_count = @min(blocks_per_zm, total_blocks - blk_start);
        const row_start = blk_start * BLOCK_ROWS;
        const row_end = @min(len, (blk_start + blk_count) * BLOCK_ROWS);
        var mn: i32 = dates[row_start];
        var mx: i32 = mn;
        var r = row_start + 1;
        while (r < row_end) : (r += 1) {
            const val = dates[r];
            if (val < mn) mn = val;
            if (val > mx) mx = val;
        }
        out[zm_idx] = BPZoneMap{
            .min_date = mn,
            .max_date = mx,
            .start_block = blk_start,
            .num_blocks = blk_count,
        };
    }
}
