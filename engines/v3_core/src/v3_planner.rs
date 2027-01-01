//! Ouroboros-Evo v3.1 — Rust 1.93.1 General Expression Compiler, Superoptimizer & Scalar Oracle
//! (--edition=2021 --crate-type=staticlib -O -C panic=abort -D warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

use core::slice;

pub const OURO_V3_OK: i32 = 0;
pub const OURO_V3_ERR_INVALID_ARG: i32 = -1;
pub const OURO_V3_ERR_BAD_PLAN_HASH: i32 = -7;
pub const OURO_V3_ERR_BAD_DAG: i32 = -9;

pub const OURO_V3_BLOCK_ROWS: usize = 512;
pub const OURO_V3_LANES: usize = 16;
pub const OURO_V3_VECS_PER_BLOCK: usize = 32;

pub const OURO_V3_MAX_COLS: usize = 8;
pub const OURO_V3_MAX_PREDS: usize = 16;
pub const OURO_V3_MAX_DAG_NODES: usize = 32;

pub const OURO_V3_COL_I32: u8 = 1;
pub const OURO_V3_COL_F64_ALP: u8 = 2;

pub const OURO_V3_OP_EQ: u8 = 0;
pub const OURO_V3_OP_NE: u8 = 1;
pub const OURO_V3_OP_LT: u8 = 2;
pub const OURO_V3_OP_LE: u8 = 3;
pub const OURO_V3_OP_GT: u8 = 4;
pub const OURO_V3_OP_GE: u8 = 5;
pub const OURO_V3_OP_BETWEEN: u8 = 6;
pub const OURO_V3_OP_IS_NULL: u8 = 7;
pub const OURO_V3_OP_IS_NOT_NULL: u8 = 8;

pub const OURO_V3_NODE_LEAF: u8 = 0;
pub const OURO_V3_NODE_AND: u8 = 1;
pub const OURO_V3_NODE_OR: u8 = 2;
pub const OURO_V3_NODE_NOT: u8 = 3;
pub const OURO_V3_NODE_XOR: u8 = 4;
pub const OURO_V3_NODE_TRUE: u8 = 5;
pub const OURO_V3_NODE_FALSE: u8 = 6;

pub const OURO_V3_MODE_AGG: u8 = 1;
pub const OURO_V3_MODE_EMIT_BITSET: u8 = 2;

pub const OURO_V3_AGG_COUNT: u8 = 1;
pub const OURO_V3_AGG_SUM: u8 = 2;
pub const OURO_V3_AGG_MIN: u8 = 4;
pub const OURO_V3_AGG_MAX: u8 = 8;
pub const OURO_V3_AGG_SUM_PROD: u8 = 16;

const POW10: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline(always)]
fn fnv_u8(mut h: u64, v: u8) -> u64 {
    h ^= v as u64;
    h.wrapping_mul(FNV_PRIME)
}
#[inline(always)]
fn fnv_u32(mut h: u64, v: u32) -> u64 {
    for b in v.to_le_bytes() {
        h = fnv_u8(h, b);
    }
    h
}
#[inline(always)]
fn fnv_i64(mut h: u64, v: i64) -> u64 {
    for b in v.to_le_bytes() {
        h = fnv_u8(h, b);
    }
    h
}
#[inline(always)]
fn fnv_f64(h: u64, v: f64) -> u64 {
    fnv_i64(h, v.to_bits() as i64)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V3AlpExc {
    pub local_row: u16,
    pub pad0: u16,
    pub pad1: u32,
    pub raw_bits: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct V3ZoneMap {
    pub min_i64: i64,
    pub max_i64: i64,
    pub min_f64: f64,
    pub max_f64: f64,
    pub has_null: u8,
    pub all_null: u8,
    pub has_exceptions: u8,
    pub pad0: [u8; 5],
    pub exc_offset: u32,
    pub exc_count: u32,
    pub pad1: [u8; 16],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V3Column {
    pub data: *mut u32,
    pub null_bitmap: *mut u64,
    pub zone_maps: *mut V3ZoneMap,
    pub exc_entries: *mut V3AlpExc,
    pub exc_total: usize,
    pub num_rows: usize,
    pub num_blocks: usize,
    pub data_bytes: usize,
    pub null_bytes: usize,
    pub base_i64: i64,
    pub col_min_f64: f64,
    pub col_max_f64: f64,
    pub col_min_i64: i64,
    pub col_max_i64: i64,
    pub col_type: u8,
    pub bit_width: u8,
    pub alp_e: u8,
    pub alp_f: u8,
    pub has_any_null: u8,
    pub has_any_exc: u8,
    pub pad: [u8; 18],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct V3ColDesc {
    pub base_i64: i64,
    pub min_i64: i64,
    pub max_i64: i64,
    pub min_f64: f64,
    pub max_f64: f64,
    pub col_type: u8,
    pub bit_width: u8,
    pub alp_e: u8,
    pub alp_f: u8,
    pub has_null: u8,
    pub has_exc: u8,
    pub pad: [u8; 18],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V3Table {
    pub cols: [V3Column; OURO_V3_MAX_COLS],
    pub num_cols: usize,
    pub num_rows: usize,
    pub num_blocks: usize,
    pub pad: [u8; 40],
}

impl Default for V3Table {
    fn default() -> Self {
        let zero_col = V3Column {
            data: core::ptr::null_mut(),
            null_bitmap: core::ptr::null_mut(),
            zone_maps: core::ptr::null_mut(),
            exc_entries: core::ptr::null_mut(),
            exc_total: 0,
            num_rows: 0,
            num_blocks: 0,
            data_bytes: 0,
            null_bytes: 0,
            base_i64: 0,
            col_min_f64: 0.0,
            col_max_f64: 0.0,
            col_min_i64: 0,
            col_max_i64: 0,
            col_type: 0,
            bit_width: 0,
            alp_e: 0,
            alp_f: 0,
            has_any_null: 0,
            has_any_exc: 0,
            pad: [0; 18],
        };
        Self {
            cols: [zero_col; OURO_V3_MAX_COLS],
            num_cols: 0,
            num_rows: 0,
            num_blocks: 0,
            pad: [0; 40],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V3PredLeaf {
    pub col_idx: u8,
    pub op: u8,
    pub is_f64: u8,
    pub always_true: u8,
    pub always_false: u8,
    pub check_lo: u8,
    pub check_hi: u8,
    pub is_ne: u8,
    pub lo_i64: i64,
    pub hi_i64: i64,
    pub lo_f64: f64,
    pub hi_f64: f64,
    pub lo_u32: u32,
    pub hi_u32: u32,
    pub est_sel_ppm: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V3DagNode {
    pub op: u8,
    pub lhs: u8,
    pub rhs: u8,
    pub pad: u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V3ExprSpec {
    pub cols: [V3ColDesc; OURO_V3_MAX_COLS],
    pub preds: [V3PredLeaf; OURO_V3_MAX_PREDS],
    pub nodes: [V3DagNode; OURO_V3_MAX_DAG_NODES],
    pub num_cols: u8,
    pub num_preds: u8,
    pub num_nodes: u8,
    pub root_node: u8,
    pub mode_flags: u8,
    pub agg_flags: u8,
    pub sum_col: u8,
    pub minmax_col: u8,
    pub prod_col_a: u8,
    pub prod_col_b: u8,
    pub enable_zm: u8,
    pub pad: [u8; 53],
}

impl Default for V3ExprSpec {
    fn default() -> Self {
        Self {
            cols: [V3ColDesc::default(); OURO_V3_MAX_COLS],
            preds: [V3PredLeaf::default(); OURO_V3_MAX_PREDS],
            nodes: [V3DagNode::default(); OURO_V3_MAX_DAG_NODES],
            num_cols: 0,
            num_preds: 0,
            num_nodes: 0,
            root_node: 0,
            mode_flags: 0,
            agg_flags: 0,
            sum_col: 0,
            minmax_col: 0,
            prod_col_a: 0,
            prod_col_b: 0,
            enable_zm: 0,
            pad: [0; 53],
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V3ExprPlan {
    pub cols: [V3ColDesc; OURO_V3_MAX_COLS],
    pub preds: [V3PredLeaf; OURO_V3_MAX_PREDS],
    pub nodes: [V3DagNode; OURO_V3_MAX_DAG_NODES],
    pub num_cols: u8,
    pub num_preds: u8,
    pub num_nodes: u8,
    pub root_node: u8,
    pub mode_flags: u8,
    pub agg_flags: u8,
    pub sum_col: u8,
    pub minmax_col: u8,
    pub prod_col_a: u8,
    pub prod_col_b: u8,
    pub enable_zm: u8,
    pub root_const: u8,
    pub can_fast_int_agg: u8,
    pub pred_order: [u8; OURO_V3_MAX_PREDS],
    pub num_pred_order: u8,
    pub pad0: [u8; 2],
    pub sum_scale: f64,
    pub prod_scale: f64,
    pub plan_hash: u64,
    pub pad1: [u8; 16],
}

impl Default for V3ExprPlan {
    fn default() -> Self {
        Self {
            cols: [V3ColDesc::default(); OURO_V3_MAX_COLS],
            preds: [V3PredLeaf::default(); OURO_V3_MAX_PREDS],
            nodes: [V3DagNode::default(); OURO_V3_MAX_DAG_NODES],
            num_cols: 0,
            num_preds: 0,
            num_nodes: 0,
            root_node: 0,
            mode_flags: 0,
            agg_flags: 0,
            sum_col: 0,
            minmax_col: 0,
            prod_col_a: 0,
            prod_col_b: 0,
            enable_zm: 0,
            root_const: 0,
            can_fast_int_agg: 0,
            pred_order: [0; OURO_V3_MAX_PREDS],
            num_pred_order: 0,
            pad0: [0; 2],
            sum_scale: 1.0,
            prod_scale: 1.0,
            plan_hash: 0,
            pad1: [0; 16],
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct V3AggResult {
    pub count: u64,
    pub sum_i64: i64,
    pub min_i64: i64,
    pub max_i64: i64,
    pub sum_prod_i64: i64,
    pub sum_f64: f64,
    pub min_f64: f64,
    pub max_f64: f64,
    pub sum_prod_f64: f64,
    pub zm_skipped_blocks: u64,
    pub exc_blocks_run: u64,
    pub fast_skip_vecs: u64,
    pub has_minmax: u8,
    pub pad: [u8; 31],
}

#[inline(always)]
fn bp_mask(w: u8) -> u32 {
    if w >= 32 {
        u32::MAX
    } else {
        (1u32 << w) - 1
    }
}

#[inline(always)]
fn alp_decode(enc: i64, e: u8, f: u8) -> f64 {
    ((enc as f64) * POW10[f as usize]) / POW10[e as usize]
}

fn hash_plan(p: &V3ExprPlan) -> u64 {
    let mut h = fnv_u8(FNV_OFFSET, 0x31); // domain tag v3.1
    h = fnv_u8(h, p.num_cols);
    h = fnv_u8(h, p.num_preds);
    h = fnv_u8(h, p.num_nodes);
    h = fnv_u8(h, p.root_node);
    h = fnv_u8(h, p.mode_flags);
    h = fnv_u8(h, p.agg_flags);
    h = fnv_u8(h, p.sum_col);
    h = fnv_u8(h, p.minmax_col);
    h = fnv_u8(h, p.prod_col_a);
    h = fnv_u8(h, p.prod_col_b);
    h = fnv_u8(h, p.enable_zm);
    h = fnv_u8(h, p.root_const);
    h = fnv_u8(h, p.can_fast_int_agg);
    h = fnv_f64(h, p.sum_scale);
    h = fnv_f64(h, p.prod_scale);
    for i in 0..(p.num_cols as usize).min(OURO_V3_MAX_COLS) {
        let c = &p.cols[i];
        h = fnv_i64(h, c.base_i64);
        h = fnv_u8(h, c.col_type);
        h = fnv_u8(h, c.bit_width);
        h = fnv_u8(h, c.alp_e);
        h = fnv_u8(h, c.alp_f);
        h = fnv_u8(h, c.has_null);
        h = fnv_u8(h, c.has_exc);
    }
    for i in 0..(p.num_preds as usize).min(OURO_V3_MAX_PREDS) {
        let pr = &p.preds[i];
        h = fnv_u8(h, pr.col_idx);
        h = fnv_u8(h, pr.op);
        h = fnv_u8(h, pr.is_f64);
        h = fnv_u8(h, pr.always_true);
        h = fnv_u8(h, pr.always_false);
        h = fnv_u8(h, pr.check_lo);
        h = fnv_u8(h, pr.check_hi);
        h = fnv_u8(h, pr.is_ne);
        h = fnv_i64(h, pr.lo_i64);
        h = fnv_i64(h, pr.hi_i64);
        h = fnv_f64(h, pr.lo_f64);
        h = fnv_f64(h, pr.hi_f64);
        h = fnv_u32(h, pr.lo_u32);
        h = fnv_u32(h, pr.hi_u32);
    }
    for i in 0..(p.num_nodes as usize).min(OURO_V3_MAX_DAG_NODES) {
        let n = &p.nodes[i];
        h = fnv_u8(h, n.op);
        h = fnv_u8(h, n.lhs);
        h = fnv_u8(h, n.rhs);
    }
    h
}

/// Exact integer-domain predicate pushdown for both V3_COL_I32 and exception-free V3_COL_F64_ALP
fn lower_pred_leaf(leaf: &mut V3PredLeaf, col: &V3ColDesc) -> i32 {
    leaf.always_true = 0;
    leaf.always_false = 0;
    leaf.check_lo = 0;
    leaf.check_hi = 0;
    leaf.is_ne = 0;
    leaf.lo_u32 = 0;
    leaf.hi_u32 = bp_mask(col.bit_width);
    leaf.est_sel_ppm = 500_000;

    match leaf.op {
        OURO_V3_OP_IS_NULL => {
            if col.has_null == 0 {
                leaf.always_false = 1;
                leaf.est_sel_ppm = 0;
            } else {
                leaf.est_sel_ppm = 50_000;
            }
            return OURO_V3_OK;
        }
        OURO_V3_OP_IS_NOT_NULL => {
            if col.has_null == 0 {
                leaf.always_true = 1;
                leaf.est_sel_ppm = 1_000_000;
            } else {
                leaf.est_sel_ppm = 950_000;
            }
            return OURO_V3_OK;
        }
        OURO_V3_OP_EQ | OURO_V3_OP_NE | OURO_V3_OP_LT | OURO_V3_OP_LE | OURO_V3_OP_GT
        | OURO_V3_OP_GE | OURO_V3_OP_BETWEEN => {}
        _ => return OURO_V3_ERR_INVALID_ARG,
    }

    let max_d = bp_mask(col.bit_width) as i128;

    if col.col_type == OURO_V3_COL_I32 {
        let lo_raw = leaf.lo_i64;
        let hi_raw = leaf.hi_i64;
        let (inc_lo, inc_hi) = match leaf.op {
            OURO_V3_OP_EQ => (lo_raw as i128, lo_raw as i128),
            OURO_V3_OP_NE => {
                leaf.is_ne = 1;
                (lo_raw as i128, lo_raw as i128)
            }
            OURO_V3_OP_LT => (i128::MIN, (lo_raw as i128) - 1),
            OURO_V3_OP_LE => (i128::MIN, lo_raw as i128),
            OURO_V3_OP_GT => ((lo_raw as i128) + 1, i128::MAX),
            OURO_V3_OP_GE => (lo_raw as i128, i128::MAX),
            OURO_V3_OP_BETWEEN => (lo_raw as i128, hi_raw as i128),
            _ => unreachable!(),
        };
        if inc_lo > inc_hi {
            if leaf.is_ne != 0 {
                leaf.always_true = 1;
            } else {
                leaf.always_false = 1;
            }
            return OURO_V3_OK;
        }
        let lo_s = inc_lo.saturating_sub(col.base_i64 as i128);
        let hi_s = inc_hi.saturating_sub(col.base_i64 as i128);
        if leaf.is_ne != 0 {
            if lo_s > max_d || hi_s < 0 {
                leaf.always_true = if col.has_null == 0 { 1 } else { 0 };
                leaf.check_lo = 0;
                leaf.check_hi = 0;
                leaf.est_sel_ppm = 999_000;
            } else {
                leaf.check_lo = 1;
                leaf.lo_u32 = lo_s as u32;
                leaf.hi_u32 = lo_s as u32;
                leaf.est_sel_ppm = 900_000;
            }
            return OURO_V3_OK;
        }
        if lo_s > max_d || hi_s < 0 {
            leaf.always_false = 1;
            leaf.est_sel_ppm = 0;
            return OURO_V3_OK;
        }
        let c_lo = lo_s > 0;
        let c_hi = hi_s < max_d;
        leaf.check_lo = c_lo as u8;
        leaf.check_hi = c_hi as u8;
        leaf.lo_u32 = if c_lo { lo_s as u32 } else { 0 };
        leaf.hi_u32 = if c_hi { hi_s as u32 } else { max_d as u32 };
        if !c_lo && !c_hi && col.has_null == 0 {
            leaf.always_true = 1;
            leaf.est_sel_ppm = 1_000_000;
        } else {
            let dom = (col.max_i64 as i128 - col.min_i64 as i128 + 1).max(1) as f64;
            let hit = (leaf.hi_u32 as i128 - leaf.lo_u32 as i128 + 1).max(0) as f64;
            leaf.est_sel_ppm = ((hit / dom).clamp(0.0, 1.0) * 1_000_000.0) as u32;
        }
        return OURO_V3_OK;
    }

    // V3_COL_F64_ALP: exact integer-domain pushdown for exception-free blocks
    if col.col_type == OURO_V3_COL_F64_ALP {
        let e = col.alp_e;
        let f = col.alp_f;
        let b_lo = leaf.lo_f64;
        let b_hi = leaf.hi_f64;

        // NaN literal: all comparisons except NE are always FALSE; NE is TRUE for non-NULL
        if b_lo.is_nan() || (leaf.op == OURO_V3_OP_BETWEEN && b_hi.is_nan()) {
            if leaf.op == OURO_V3_OP_NE {
                leaf.is_ne = 1;
                leaf.check_lo = 0;
                leaf.check_hi = 0;
                leaf.always_true = if col.has_null == 0 && col.has_exc == 0 { 1 } else { 0 };
            } else {
                leaf.always_false = 1;
                leaf.est_sel_ppm = 0;
            }
            return OURO_V3_OK;
        }

        let min_enc = col.base_i64;
        let max_enc = col.base_i64 + max_d as i64;

        let find_ge = |bound: f64, strict: bool| -> i128 {
            if bound.is_infinite() {
                return if bound.is_sign_negative() {
                    min_enc as i128
                } else {
                    max_enc as i128 + 1
                };
            }
            let approx = (bound * POW10[e as usize]) / POW10[f as usize];
            if !approx.is_finite() {
                return max_enc as i128 + 1;
            }
            if approx < (min_enc as f64) - 4.0 {
                return min_enc as i128;
            }
            if approx > (max_enc as f64) + 4.0 {
                return max_enc as i128 + 1;
            }
            let mut k = (approx.floor() as i64).saturating_sub(2);
            let mut best = max_enc as i128 + 1;
            for _ in 0..8 {
                let d = alp_decode(k, e, f);
                let ok = if strict { d > bound } else { d >= bound };
                if ok {
                    best = k as i128;
                    break;
                }
                k = k.saturating_add(1);
            }
            best
        };

        let find_le = |bound: f64, strict: bool| -> i128 {
            if bound.is_infinite() {
                return if bound.is_sign_positive() {
                    max_enc as i128
                } else {
                    min_enc as i128 - 1
                };
            }
            let approx = (bound * POW10[e as usize]) / POW10[f as usize];
            if !approx.is_finite() {
                return min_enc as i128 - 1;
            }
            if approx > (max_enc as f64) + 4.0 {
                return max_enc as i128;
            }
            if approx < (min_enc as f64) - 4.0 {
                return min_enc as i128 - 1;
            }
            let mut k = (approx.ceil() as i64).saturating_add(2);
            let mut best = min_enc as i128 - 1;
            for _ in 0..8 {
                let d = alp_decode(k, e, f);
                let ok = if strict { d < bound } else { d <= bound };
                if ok {
                    best = k as i128;
                    break;
                }
                k = k.saturating_sub(1);
            }
            best
        };

        let (inc_lo, inc_hi) = match leaf.op {
            OURO_V3_OP_EQ => {
                let lo = find_ge(b_lo, false);
                let hi = find_le(b_lo, false);
                (lo, hi)
            }
            OURO_V3_OP_NE => {
                leaf.is_ne = 1;
                let lo = find_ge(b_lo, false);
                let hi = find_le(b_lo, false);
                if lo > hi {
                    // Literal does not match any ALP-encoded integer
                    leaf.check_lo = 0;
                    leaf.check_hi = 0;
                    leaf.always_true = if col.has_null == 0 && col.has_exc == 0 { 1 } else { 0 };
                    return OURO_V3_OK;
                }
                (lo, hi)
            }
            OURO_V3_OP_LT => (min_enc as i128, find_le(b_lo, true)),
            OURO_V3_OP_LE => (min_enc as i128, find_le(b_lo, false)),
            OURO_V3_OP_GT => (find_ge(b_lo, true), max_enc as i128),
            OURO_V3_OP_GE => (find_ge(b_lo, false), max_enc as i128),
            OURO_V3_OP_BETWEEN => (find_ge(b_lo, false), find_le(b_hi, false)),
            _ => unreachable!(),
        };

        if leaf.is_ne != 0 {
            let lo_s = inc_lo - col.base_i64 as i128;
            let hi_s = inc_hi - col.base_i64 as i128;
            if lo_s > max_d || hi_s < 0 {
                leaf.check_lo = 0;
                leaf.check_hi = 0;
                leaf.always_true = if col.has_null == 0 && col.has_exc == 0 { 1 } else { 0 };
            } else {
                leaf.check_lo = 1;
                leaf.lo_u32 = lo_s.max(0) as u32;
                leaf.hi_u32 = hi_s.min(max_d) as u32;
                leaf.est_sel_ppm = 900_000;
            }
            return OURO_V3_OK;
        }

        if inc_lo > inc_hi {
            leaf.always_false = if col.has_exc == 0 { 1 } else { 0 };
            leaf.check_lo = 1;
            leaf.check_hi = 1;
            leaf.lo_u32 = 1;
            leaf.hi_u32 = 0;
            leaf.est_sel_ppm = 0;
            return OURO_V3_OK;
        }
        let lo_s = inc_lo - col.base_i64 as i128;
        let hi_s = inc_hi - col.base_i64 as i128;
        if lo_s > max_d || hi_s < 0 {
            leaf.always_false = if col.has_exc == 0 { 1 } else { 0 };
            leaf.check_lo = 1;
            leaf.check_hi = 1;
            leaf.lo_u32 = 1;
            leaf.hi_u32 = 0;
            leaf.est_sel_ppm = 0;
            return OURO_V3_OK;
        }
        let c_lo = lo_s > 0;
        let c_hi = hi_s < max_d;
        leaf.check_lo = c_lo as u8;
        leaf.check_hi = c_hi as u8;
        leaf.lo_u32 = if c_lo { lo_s as u32 } else { 0 };
        leaf.hi_u32 = if c_hi { hi_s as u32 } else { max_d as u32 };
        if !c_lo && !c_hi && col.has_null == 0 && col.has_exc == 0 {
            leaf.always_true = 1;
            leaf.est_sel_ppm = 1_000_000;
        } else {
            let dom = (max_d + 1) as f64;
            let hit = (leaf.hi_u32 as i128 - leaf.lo_u32 as i128 + 1).max(0) as f64;
            leaf.est_sel_ppm = ((hit / dom).clamp(0.0, 1.0) * 1_000_000.0) as u32;
        }
        return OURO_V3_OK;
    }

    OURO_V3_ERR_INVALID_ARG
}

/// Algebraic simplification + dead-predicate elimination on DAG nodes
fn simplify_dag(plan: &mut V3ExprPlan) -> i32 {
    if plan.num_nodes == 0 || (plan.num_nodes as usize) > OURO_V3_MAX_DAG_NODES {
        return OURO_V3_ERR_BAD_DAG;
    }
    if plan.root_node >= plan.num_nodes {
        return OURO_V3_ERR_BAD_DAG;
    }
    for i in 0..(plan.num_nodes as usize) {
        let mut node = plan.nodes[i];
        match node.op {
            OURO_V3_NODE_LEAF => {
                if node.lhs >= plan.num_preds {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let pr = plan.preds[node.lhs as usize];
                if pr.always_true != 0 {
                    node.op = OURO_V3_NODE_TRUE;
                } else if pr.always_false != 0 {
                    node.op = OURO_V3_NODE_FALSE;
                }
            }
            OURO_V3_NODE_NOT => {
                if node.lhs as usize >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let l = plan.nodes[node.lhs as usize].op;
                if l == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if l == OURO_V3_NODE_FALSE {
                    node.op = OURO_V3_NODE_TRUE;
                }
            }
            OURO_V3_NODE_AND => {
                if node.lhs as usize >= i || node.rhs as usize >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let l = plan.nodes[node.lhs as usize].op;
                let r = plan.nodes[node.rhs as usize].op;
                if l == OURO_V3_NODE_FALSE || r == OURO_V3_NODE_FALSE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if l == OURO_V3_NODE_TRUE {
                    node = plan.nodes[node.rhs as usize];
                } else if r == OURO_V3_NODE_TRUE {
                    node = plan.nodes[node.lhs as usize];
                }
            }
            OURO_V3_NODE_OR => {
                if node.lhs as usize >= i || node.rhs as usize >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let l = plan.nodes[node.lhs as usize].op;
                let r = plan.nodes[node.rhs as usize].op;
                if l == OURO_V3_NODE_TRUE || r == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_TRUE;
                } else if l == OURO_V3_NODE_FALSE {
                    node = plan.nodes[node.rhs as usize];
                } else if r == OURO_V3_NODE_FALSE {
                    node = plan.nodes[node.lhs as usize];
                }
            }
            OURO_V3_NODE_XOR => {
                if node.lhs as usize >= i || node.rhs as usize >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let l = plan.nodes[node.lhs as usize].op;
                let r = plan.nodes[node.rhs as usize].op;
                if l == OURO_V3_NODE_FALSE {
                    node = plan.nodes[node.rhs as usize];
                } else if r == OURO_V3_NODE_FALSE {
                    node = plan.nodes[node.lhs as usize];
                } else if l == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_NOT;
                    node.lhs = node.rhs;
                } else if r == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_NOT;
                }
            }
            OURO_V3_NODE_TRUE | OURO_V3_NODE_FALSE => {}
            _ => return OURO_V3_ERR_BAD_DAG,
        }
        plan.nodes[i] = node;
    }

    let rop = plan.nodes[plan.root_node as usize].op;
    plan.root_const = if rop == OURO_V3_NODE_FALSE {
        1
    } else if rop == OURO_V3_NODE_TRUE {
        2
    } else {
        0
    };
    OURO_V3_OK
}

#[no_mangle]
pub extern "C" fn ouro_v3_compile_plan(
    spec_ptr: *const V3ExprSpec,
    out_ptr: *mut V3ExprPlan,
) -> i32 {
    if spec_ptr.is_null() || out_ptr.is_null() {
        return OURO_V3_ERR_INVALID_ARG;
    }
    let s = unsafe { &*spec_ptr };
    if (s.num_cols as usize) > OURO_V3_MAX_COLS
        || (s.num_preds as usize) > OURO_V3_MAX_PREDS
        || s.num_nodes == 0
        || (s.num_nodes as usize) > OURO_V3_MAX_DAG_NODES
    {
        return OURO_V3_ERR_INVALID_ARG;
    }

    let mut plan = V3ExprPlan {
        cols: s.cols,
        preds: s.preds,
        nodes: s.nodes,
        num_cols: s.num_cols,
        num_preds: s.num_preds,
        num_nodes: s.num_nodes,
        root_node: s.root_node,
        mode_flags: s.mode_flags,
        agg_flags: s.agg_flags,
        sum_col: s.sum_col,
        minmax_col: s.minmax_col,
        prod_col_a: s.prod_col_a,
        prod_col_b: s.prod_col_b,
        enable_zm: s.enable_zm,
        root_const: 0,
        can_fast_int_agg: 1,
        pred_order: [0; OURO_V3_MAX_PREDS],
        num_pred_order: 0,
        pad0: [0; 2],
        sum_scale: 1.0,
        prod_scale: 1.0,
        plan_hash: 0,
        pad1: [0; 16],
    };

    for i in 0..(plan.num_cols as usize) {
        let bw = plan.cols[i].bit_width;
        if bw == 0 || bw > 32 {
            return OURO_V3_ERR_INVALID_ARG;
        }
    }

    for i in 0..(plan.num_preds as usize) {
        let cidx = plan.preds[i].col_idx as usize;
        if cidx >= plan.num_cols as usize {
            return OURO_V3_ERR_INVALID_ARG;
        }
        let col = plan.cols[cidx];
        let rc = lower_pred_leaf(&mut plan.preds[i], &col);
        if rc != OURO_V3_OK {
            return rc;
        }
    }

    // Build selectivity-sorted predicate evaluation order
    let mut order: [u8; OURO_V3_MAX_PREDS] = [0; OURO_V3_MAX_PREDS];
    let np = plan.num_preds as usize;
    for i in 0..np {
        order[i] = i as u8;
    }
    for i in 1..np {
        let key = order[i];
        let key_sel = plan.preds[key as usize].est_sel_ppm;
        let mut j = i;
        while j > 0 && plan.preds[order[j - 1] as usize].est_sel_ppm > key_sel {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = key;
    }
    plan.pred_order = order;
    plan.num_pred_order = plan.num_preds;

    // Validate aggregate column indices & compute ALP integer scaling factors
    if (plan.mode_flags & OURO_V3_MODE_AGG) != 0 {
        if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 {
            if (plan.sum_col as usize) >= plan.num_cols as usize {
                return OURO_V3_ERR_INVALID_ARG;
            }
            let c = plan.cols[plan.sum_col as usize];
            if c.col_type == OURO_V3_COL_F64_ALP {
                plan.sum_scale = POW10[c.alp_f as usize] / POW10[c.alp_e as usize];
            }
        }
        if (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) != 0
            && (plan.minmax_col as usize) >= plan.num_cols as usize
        {
            return OURO_V3_ERR_INVALID_ARG;
        }
        if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0 {
            if (plan.prod_col_a as usize) >= plan.num_cols as usize
                || (plan.prod_col_b as usize) >= plan.num_cols as usize
            {
                return OURO_V3_ERR_INVALID_ARG;
            }
            let ca = plan.cols[plan.prod_col_a as usize];
            let cb = plan.cols[plan.prod_col_b as usize];
            let sa = if ca.col_type == OURO_V3_COL_F64_ALP {
                POW10[ca.alp_f as usize] / POW10[ca.alp_e as usize]
            } else {
                1.0
            };
            let sb = if cb.col_type == OURO_V3_COL_F64_ALP {
                POW10[cb.alp_f as usize] / POW10[cb.alp_e as usize]
            } else {
                1.0
            };
            plan.prod_scale = sa * sb;

            let max_a = (ca.min_i64 as i128).abs().max((ca.max_i64 as i128).abs());
            let max_b = (cb.min_i64 as i128).abs().max((cb.max_i64 as i128).abs());
            if max_a > (i32::MAX as i128)
                || max_b > (i32::MAX as i128)
                || max_a * max_b > (i64::MAX as i128) / 64
            {
                plan.can_fast_int_agg = 0;
            }
        }
    }

    let rc = simplify_dag(&mut plan);
    if rc != OURO_V3_OK {
        return rc;
    }
    plan.plan_hash = hash_plan(&plan);
    unsafe {
        *out_ptr = plan;
    }
    OURO_V3_OK
}

#[no_mangle]
pub extern "C" fn ouro_v3_verify_plan(plan_ptr: *const V3ExprPlan) -> i32 {
    if plan_ptr.is_null() {
        return OURO_V3_ERR_INVALID_ARG;
    }
    let p = unsafe { &*plan_ptr };
    if p.plan_hash != hash_plan(p) {
        return OURO_V3_ERR_BAD_PLAN_HASH;
    }
    OURO_V3_OK
}

#[inline(always)]
fn read_valid(col: &V3Column, row: usize) -> bool {
    if col.null_bitmap.is_null() {
        return true;
    }
    unsafe { ((*col.null_bitmap.add(row >> 6) >> (row & 63)) & 1) != 0 }
}

#[inline(always)]
fn read_delta_u32(col: &V3Column, row: usize) -> u32 {
    let w = col.bit_width as usize;
    let b = row / OURO_V3_BLOCK_ROWS;
    let rem = row - b * OURO_V3_BLOCK_ROWS;
    let v = rem / OURO_V3_LANES;
    let lane = rem - v * OURO_V3_LANES;
    let bo = v * w;
    let wi = bo >> 5;
    let bp = (bo & 31) as u32;
    let blk = unsafe { col.data.add(b * w * OURO_V3_LANES) };
    let mut d = unsafe { *blk.add(wi * OURO_V3_LANES + lane) >> bp };
    if bp != 0 && (bp as usize) + w > 32 {
        d |= unsafe { *blk.add((wi + 1) * OURO_V3_LANES + lane) << (32 - bp) };
    }
    d & bp_mask(col.bit_width)
}

#[inline(always)]
fn read_i32_val(col: &V3Column, row: usize) -> i32 {
    let d = read_delta_u32(col, row);
    (d.wrapping_add(col.base_i64 as i32 as u32)) as i32
}

#[inline(always)]
fn read_f64_val(col: &V3Column, row: usize) -> f64 {
    let b = row / OURO_V3_BLOCK_ROWS;
    let lr = (row - b * OURO_V3_BLOCK_ROWS) as u16;
    let zm = unsafe { &*col.zone_maps.add(b) };
    if zm.has_exceptions != 0 && !col.exc_entries.is_null() {
        let off = zm.exc_offset as usize;
        let cnt = zm.exc_count as usize;
        for ei in 0..cnt {
            let ex = unsafe { &*col.exc_entries.add(off + ei) };
            if ex.local_row == lr {
                return f64::from_bits(ex.raw_bits);
            }
        }
    }
    let enc = col.base_i64 + (read_delta_u32(col, row) as i64);
    alp_decode(enc, col.alp_e, col.alp_f)
}

fn eval_leaf_row(pred: &V3PredLeaf, table: &V3Table, row: usize) -> bool {
    let col = &table.cols[pred.col_idx as usize];
    let valid = read_valid(col, row);
    match pred.op {
        OURO_V3_OP_IS_NULL => return !valid,
        OURO_V3_OP_IS_NOT_NULL => return valid,
        _ => {}
    }
    if !valid {
        return false; // NULL comparison is always FALSE
    }
    if col.col_type == OURO_V3_COL_I32 {
        let v = read_i32_val(col, row) as i64;
        match pred.op {
            OURO_V3_OP_EQ => v == pred.lo_i64,
            OURO_V3_OP_NE => v != pred.lo_i64,
            OURO_V3_OP_LT => v < pred.lo_i64,
            OURO_V3_OP_LE => v <= pred.lo_i64,
            OURO_V3_OP_GT => v > pred.lo_i64,
            OURO_V3_OP_GE => v >= pred.lo_i64,
            OURO_V3_OP_BETWEEN => v >= pred.lo_i64 && v <= pred.hi_i64,
            _ => false,
        }
    } else {
        let v = read_f64_val(col, row);
        match pred.op {
            OURO_V3_OP_EQ => v == pred.lo_f64,
            OURO_V3_OP_NE => v != pred.lo_f64,
            OURO_V3_OP_LT => v < pred.lo_f64,
            OURO_V3_OP_LE => v <= pred.lo_f64,
            OURO_V3_OP_GT => v > pred.lo_f64,
            OURO_V3_OP_GE => v >= pred.lo_f64,
            OURO_V3_OP_BETWEEN => v >= pred.lo_f64 && v <= pred.hi_f64,
            _ => false,
        }
    }
}

fn eval_dag_row(plan: &V3ExprPlan, table: &V3Table, row: usize) -> bool {
    if plan.root_const == 1 {
        return false;
    }
    if plan.root_const == 2 {
        return true;
    }
    let mut vals = [false; OURO_V3_MAX_DAG_NODES];
    for i in 0..(plan.num_nodes as usize) {
        let n = &plan.nodes[i];
        vals[i] = match n.op {
            OURO_V3_NODE_LEAF => eval_leaf_row(&plan.preds[n.lhs as usize], table, row),
            OURO_V3_NODE_AND => vals[n.lhs as usize] && vals[n.rhs as usize],
            OURO_V3_NODE_OR => vals[n.lhs as usize] || vals[n.rhs as usize],
            OURO_V3_NODE_XOR => vals[n.lhs as usize] ^ vals[n.rhs as usize],
            OURO_V3_NODE_NOT => !vals[n.lhs as usize],
            OURO_V3_NODE_TRUE => true,
            OURO_V3_NODE_FALSE => false,
            _ => false,
        };
    }
    vals[plan.root_node as usize]
}

#[no_mangle]
pub extern "C" fn ouro_v3_oracle(
    table_ptr: *const V3Table,
    plan_ptr: *const V3ExprPlan,
    out_agg_ptr: *mut V3AggResult,
    out_bitset_ptr: *mut u64,
) -> i32 {
    if table_ptr.is_null() || plan_ptr.is_null() {
        return OURO_V3_ERR_INVALID_ARG;
    }
    let table = unsafe { &*table_ptr };
    let plan = unsafe { &*plan_ptr };
    if ouro_v3_verify_plan(plan_ptr) != OURO_V3_OK {
        return OURO_V3_ERR_BAD_PLAN_HASH;
    }

    let mut agg = V3AggResult::default();
    let emit_bs = (plan.mode_flags & OURO_V3_MODE_EMIT_BITSET) != 0 && !out_bitset_ptr.is_null();
    let do_agg = (plan.mode_flags & OURO_V3_MODE_AGG) != 0;
    let nwords = (table.num_rows + 63) / 64;
    if emit_bs && nwords > 0 {
        let bs = unsafe { slice::from_raw_parts_mut(out_bitset_ptr, nwords) };
        bs.fill(0);
    }

    let mut sum_i: i64 = 0;
    let mut sum_f_int: i128 = 0;
    let mut sum_f_exc: f64 = 0.0;
    let mut prod_i: i128 = 0;
    let mut prod_f_exc: f64 = 0.0;
    let mut min_i: i64 = i64::MAX;
    let mut max_i: i64 = i64::MIN;
    let mut min_f: f64 = f64::INFINITY;
    let mut max_f: f64 = f64::NEG_INFINITY;
    let mut has_mm = false;

    let any_sum_exc = (plan.agg_flags & OURO_V3_AGG_SUM) != 0
        && table.cols[plan.sum_col as usize].has_any_exc != 0;
    let any_prod_exc = (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0
        && (table.cols[plan.prod_col_a as usize].has_any_exc != 0
            || table.cols[plan.prod_col_b as usize].has_any_exc != 0);

    for r in 0..table.num_rows {
        if !eval_dag_row(plan, table, r) {
            continue;
        }
        agg.count += 1;
        if emit_bs {
            unsafe {
                *out_bitset_ptr.add(r >> 6) |= 1u64 << (r & 63);
            }
        }
        if do_agg {
            if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 {
                let c = &table.cols[plan.sum_col as usize];
                if read_valid(c, r) {
                    if c.col_type == OURO_V3_COL_I32 {
                        sum_i = sum_i.wrapping_add(read_i32_val(c, r) as i64);
                    } else if any_sum_exc || plan.can_fast_int_agg == 0 {
                        sum_f_exc += read_f64_val(c, r);
                    } else {
                        sum_f_int += (c.base_i64 + read_delta_u32(c, r) as i64) as i128;
                    }
                }
            }
            if (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) != 0 {
                let c = &table.cols[plan.minmax_col as usize];
                if read_valid(c, r) {
                    if c.col_type == OURO_V3_COL_I32 {
                        let v = read_i32_val(c, r) as i64;
                        if !has_mm {
                            min_i = v;
                            max_i = v;
                            has_mm = true;
                        } else {
                            if v < min_i {
                                min_i = v;
                            }
                            if v > max_i {
                                max_i = v;
                            }
                        }
                    } else {
                        let v = read_f64_val(c, r);
                        if !v.is_nan() {
                            if !has_mm {
                                min_f = v;
                                max_f = v;
                                has_mm = true;
                            } else {
                                if v < min_f {
                                    min_f = v;
                                }
                                if v > max_f {
                                    max_f = v;
                                }
                            }
                        }
                    }
                }
            }
            if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0 {
                let ca = &table.cols[plan.prod_col_a as usize];
                let cb = &table.cols[plan.prod_col_b as usize];
                if read_valid(ca, r) && read_valid(cb, r) {
                    if ca.col_type == OURO_V3_COL_I32 && cb.col_type == OURO_V3_COL_I32 {
                        let va = read_i32_val(ca, r) as i64;
                        let vb = read_i32_val(cb, r) as i64;
                        prod_i += (va as i128) * (vb as i128);
                    } else if any_prod_exc || plan.can_fast_int_agg == 0 {
                        let va = if ca.col_type == OURO_V3_COL_I32 {
                            read_i32_val(ca, r) as f64
                        } else {
                            read_f64_val(ca, r)
                        };
                        let vb = if cb.col_type == OURO_V3_COL_I32 {
                            read_i32_val(cb, r) as f64
                        } else {
                            read_f64_val(cb, r)
                        };
                        prod_f_exc += va * vb;
                    } else {
                        let ea = if ca.col_type == OURO_V3_COL_I32 {
                            read_i32_val(ca, r) as i64
                        } else {
                            ca.base_i64 + read_delta_u32(ca, r) as i64
                        };
                        let eb = if cb.col_type == OURO_V3_COL_I32 {
                            read_i32_val(cb, r) as i64
                        } else {
                            cb.base_i64 + read_delta_u32(cb, r) as i64
                        };
                        prod_i += (ea as i128) * (eb as i128);
                    }
                }
            }
        }
    }

    agg.sum_i64 = sum_i;
    agg.sum_prod_i64 = prod_i as i64;
    if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 {
        let c = &table.cols[plan.sum_col as usize];
        if c.col_type == OURO_V3_COL_F64_ALP {
            agg.sum_f64 = if any_sum_exc || plan.can_fast_int_agg == 0 {
                sum_f_exc
            } else {
                (sum_f_int as f64) * plan.sum_scale
            };
        }
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0 {
        let ca = &table.cols[plan.prod_col_a as usize];
        let cb = &table.cols[plan.prod_col_b as usize];
        if ca.col_type == OURO_V3_COL_F64_ALP || cb.col_type == OURO_V3_COL_F64_ALP {
            agg.sum_prod_f64 = if any_prod_exc || plan.can_fast_int_agg == 0 {
                prod_f_exc
            } else {
                (prod_i as f64) * plan.prod_scale
            };
        }
    }
    agg.has_minmax = has_mm as u8;
    if has_mm {
        let c = &table.cols[plan.minmax_col as usize];
        if c.col_type == OURO_V3_COL_I32 {
            agg.min_i64 = min_i;
            agg.max_i64 = max_i;
        } else {
            agg.min_f64 = min_f;
            agg.max_f64 = max_f;
        }
    }

    if !out_agg_ptr.is_null() {
        unsafe {
            *out_agg_ptr = agg;
        }
    }
    OURO_V3_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_alp_pushdown_and_seal() {
        let mut spec = V3ExprSpec::default();
        spec.num_cols = 1;
        spec.cols[0] = V3ColDesc {
            base_i64: 0,
            min_i64: 0,
            max_i64: 1000,
            min_f64: 0.0,
            max_f64: 10.0,
            col_type: OURO_V3_COL_F64_ALP,
            bit_width: 10,
            alp_e: 2,
            alp_f: 0,
            has_null: 0,
            has_exc: 0,
            pad: [0; 18],
        };
        spec.num_preds = 1;
        spec.preds[0].col_idx = 0;
        spec.preds[0].op = OURO_V3_OP_BETWEEN;
        spec.preds[0].lo_f64 = 1.25;
        spec.preds[0].hi_f64 = 5.75;
        spec.num_nodes = 1;
        spec.nodes[0] = V3DagNode { op: OURO_V3_NODE_LEAF, lhs: 0, rhs: 0, pad: 0 };
        spec.root_node = 0;
        spec.mode_flags = OURO_V3_MODE_AGG;
        spec.agg_flags = OURO_V3_AGG_COUNT;

        let mut plan = V3ExprPlan::default();
        assert_eq!(ouro_v3_compile_plan(&spec, &mut plan), OURO_V3_OK);
        assert_eq!(plan.preds[0].lo_u32, 125);
        assert_eq!(plan.preds[0].hi_u32, 575);
        assert_eq!(ouro_v3_verify_plan(&plan), OURO_V3_OK);
        plan.preds[0].hi_u32 = 999;
        assert_eq!(ouro_v3_verify_plan(&plan), OURO_V3_ERR_BAD_PLAN_HASH);
    }

    #[test]
    fn test_dag_algebraic_simplify() {
        let mut spec = V3ExprSpec::default();
        spec.num_cols = 1;
        spec.cols[0] = V3ColDesc {
            base_i64: 0,
            min_i64: 0,
            max_i64: 10,
            min_f64: 0.0,
            max_f64: 10.0,
            col_type: OURO_V3_COL_I32,
            bit_width: 4,
            alp_e: 0,
            alp_f: 0,
            has_null: 0,
            has_exc: 0,
            pad: [0; 18],
        };
        spec.num_preds = 2;
        spec.preds[0].col_idx = 0;
        spec.preds[0].op = OURO_V3_OP_GT;
        spec.preds[0].lo_i64 = 99; // always false
        spec.preds[1].col_idx = 0;
        spec.preds[1].op = OURO_V3_OP_LE;
        spec.preds[1].lo_i64 = 5;
        spec.num_nodes = 3;
        spec.nodes[0] = V3DagNode { op: OURO_V3_NODE_LEAF, lhs: 0, rhs: 0, pad: 0 };
        spec.nodes[1] = V3DagNode { op: OURO_V3_NODE_LEAF, lhs: 1, rhs: 0, pad: 0 };
        spec.nodes[2] = V3DagNode { op: OURO_V3_NODE_AND, lhs: 0, rhs: 1, pad: 0 };
        spec.root_node = 2;

        let mut plan = V3ExprPlan::default();
        assert_eq!(ouro_v3_compile_plan(&spec, &mut plan), OURO_V3_OK);
        assert_eq!(plan.root_const, 1); // simplified to ALWAYS FALSE
    }
}
