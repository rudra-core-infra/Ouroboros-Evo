//! Ouroboros-Evo v3.3 — Rust 1.93.1 Unified Expression Planner, Zero-Decode String Pushdown,
//! Boolean DAG Constant Folding, FNV-1a Plan Seal & Exact Scalar Oracle
//! (--edition=2021 --crate-type=staticlib -O -C panic=abort -D warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

pub const OURO_V3_OK: i32 = 0;
pub const OURO_V3_ERR_INVALID_ARG: i32 = -1;
pub const OURO_V3_ERR_BAD_PLAN_HASH: i32 = -7;
pub const OURO_V3_ERR_BAD_DAG: i32 = -9;

pub const OURO_V3_BLOCK_ROWS: usize = 512;
pub const OURO_V3_LANES: usize = 16;

pub const OURO_V3_MAX_COLS: usize = 16;
pub const OURO_V3_MAX_PREDS: usize = 16;
pub const OURO_V3_MAX_DAG_NODES: usize = 32;

pub const OURO_V3_MAX_DICT_ENTRIES: usize = 65536;
pub const OURO_V3_DICT_BM_WORDS: usize = OURO_V3_MAX_DICT_ENTRIES / 64;
pub const OURO_V3_FSST_MAX_SYMS: usize = 255;
pub const OURO_V3_MAX_STR_IN_SET: usize = 16;
pub const OURO_V3_MAX_LITERAL_LEN: usize = 256;

pub const OURO_V3_COL_I32: u8 = 1;
pub const OURO_V3_COL_F64_ALP: u8 = 2;
pub const OURO_V3_COL_STR_FSST: u8 = 3;

pub const OURO_V3_OP_EQ: u8 = 0;
pub const OURO_V3_OP_NE: u8 = 1;
pub const OURO_V3_OP_LT: u8 = 2;
pub const OURO_V3_OP_LE: u8 = 3;
pub const OURO_V3_OP_GT: u8 = 4;
pub const OURO_V3_OP_GE: u8 = 5;
pub const OURO_V3_OP_BETWEEN: u8 = 6;
pub const OURO_V3_OP_IS_NULL: u8 = 7;
pub const OURO_V3_OP_IS_NOT_NULL: u8 = 8;
pub const OURO_V3_OP_STR_EQ: u8 = 9;
pub const OURO_V3_OP_STR_NE: u8 = 10;
pub const OURO_V3_OP_STR_IN_SET: u8 = 11;
pub const OURO_V3_OP_STR_PREFIX: u8 = 12;

pub const OURO_V3_SM_ALWAYS_FALSE: u8 = 0;
pub const OURO_V3_SM_ALWAYS_TRUE: u8 = 1;
pub const OURO_V3_SM_EQ_CODE: u8 = 2;
pub const OURO_V3_SM_NE_CODE: u8 = 3;
pub const OURO_V3_SM_BITSET: u8 = 4;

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
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h = fnv_u8(h, b);
    }
    h
}

#[inline(always)]
fn bp_mask(w: u8) -> u32 {
    if w >= 32 {
        0xFFFF_FFFF
    } else {
        (1u32 << w) - 1
    }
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
pub struct V3FsstTable {
    pub sym_bytes: [[u8; 8]; OURO_V3_FSST_MAX_SYMS],
    pub sym_lens: [u8; OURO_V3_FSST_MAX_SYMS],
    pub num_syms: u8,
    pub pad: [u8; 64],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V3Column {
    pub data: *mut u32,
    pub null_bitmap: *mut u64,
    pub zone_maps: *mut V3ZoneMap,
    pub exc_entries: *mut V3AlpExc,
    pub fsst: *mut V3FsstTable,
    pub dict_blob: *mut u8,
    pub dict_offsets: *mut u32,
    pub dict_raw_lens: *mut u32,
    pub dict_size: usize,
    pub dict_blob_bytes: usize,
    pub dict_raw_bytes: usize,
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
    pub pad: [u8; 10],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct V3ColDesc {
    pub base_i64: i64,
    pub min_i64: i64,
    pub max_i64: i64,
    pub min_f64: f64,
    pub max_f64: f64,
    pub dict_size: u32,
    pub col_type: u8,
    pub bit_width: u8,
    pub alp_e: u8,
    pub alp_f: u8,
    pub has_null: u8,
    pub has_exc: u8,
    pub pad: [u8; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct V3PredStrArg {
    pub num_literals: u8,
    pub pad: u8,
    pub lit_lens: [u16; OURO_V3_MAX_STR_IN_SET],
    pub lits: [[u8; OURO_V3_MAX_LITERAL_LEN]; OURO_V3_MAX_STR_IN_SET],
}

impl Default for V3PredStrArg {
    fn default() -> Self {
        Self {
            num_literals: 0,
            pad: 0,
            lit_lens: [0; OURO_V3_MAX_STR_IN_SET],
            lits: [[0; OURO_V3_MAX_LITERAL_LEN]; OURO_V3_MAX_STR_IN_SET],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct V3PredLeaf {
    pub col_idx: u8,
    pub op: u8,
    pub is_f64: u8,
    pub is_str: u8,
    pub always_true: u8,
    pub always_false: u8,
    pub check_lo: u8,
    pub check_hi: u8,
    pub is_ne: u8,
    pub str_match_mode: u8,
    pub pad0: [u8; 2],
    pub str_target_code: u32,
    pub str_match_count: u32,
    pub str_bm_words: u32,
    pub lo_i64: i64,
    pub hi_i64: i64,
    pub lo_f64: f64,
    pub hi_f64: f64,
    pub lo_u32: u32,
    pub hi_u32: u32,
    pub est_sel_ppm: u32,
    pub pad1: u32,
    pub str_code_bitset: [u64; OURO_V3_DICT_BM_WORDS],
}

impl Default for V3PredLeaf {
    fn default() -> Self {
        Self {
            col_idx: 0,
            op: 0,
            is_f64: 0,
            is_str: 0,
            always_true: 0,
            always_false: 0,
            check_lo: 0,
            check_hi: 0,
            is_ne: 0,
            str_match_mode: OURO_V3_SM_ALWAYS_FALSE,
            pad0: [0; 2],
            str_target_code: 0,
            str_match_count: 0,
            str_bm_words: 0,
            lo_i64: 0,
            hi_i64: 0,
            lo_f64: 0.0,
            hi_f64: 0.0,
            lo_u32: 0,
            hi_u32: 0,
            est_sel_ppm: 500_000,
            pad1: 0,
            str_code_bitset: [0; OURO_V3_DICT_BM_WORDS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V3DagNode {
    pub op: u8,
    pub lhs: u8,
    pub rhs: u8,
    pub pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct V3ExprSpec {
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
    pub pad: [u8; 6],
    pub pred_col: [u8; OURO_V3_MAX_PREDS],
    pub pred_op: [u8; OURO_V3_MAX_PREDS],
    pub pred_lo_i64: [i64; OURO_V3_MAX_PREDS],
    pub pred_hi_i64: [i64; OURO_V3_MAX_PREDS],
    pub pred_lo_f64: [f64; OURO_V3_MAX_PREDS],
    pub pred_hi_f64: [f64; OURO_V3_MAX_PREDS],
    pub pred_str: [V3PredStrArg; OURO_V3_MAX_PREDS],
    pub nodes: [V3DagNode; OURO_V3_MAX_DAG_NODES],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V3ExprPlan {
    pub cols: [V3ColDesc; OURO_V3_MAX_COLS],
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
    pub pad0: [u8; 3],
    pub sum_scale: f64,
    pub prod_scale: f64,
    pub plan_hash: u64,
    pub preds: [V3PredLeaf; OURO_V3_MAX_PREDS],
}

impl Default for V3ExprPlan {
    fn default() -> Self {
        Self {
            cols: [V3ColDesc::default(); OURO_V3_MAX_COLS],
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
            enable_zm: 1,
            root_const: 0,
            can_fast_int_agg: 1,
            pad0: [0; 3],
            sum_scale: 1.0,
            prod_scale: 1.0,
            plan_hash: 0,
            preds: [V3PredLeaf::default(); OURO_V3_MAX_PREDS],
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

extern "C" {
    fn ouro_v3_str_decode_dict_entry(
        col: *const V3Column,
        code: u32,
        out_buf: *mut u8,
        out_cap: usize,
        out_len: *mut u32,
    ) -> i32;
}

fn decode_entry_vec(col: &V3Column, code: u32) -> Option<Vec<u8>> {
    if (code as usize) >= col.dict_size || col.dict_raw_lens.is_null() {
        return None;
    }
    let raw_len = unsafe { *col.dict_raw_lens.add(code as usize) } as usize;
    let mut buf = vec![0u8; raw_len.max(1)];
    let mut got_len: u32 = 0;
    let rc = unsafe {
        ouro_v3_str_decode_dict_entry(col, code, buf.as_mut_ptr(), buf.len(), &mut got_len)
    };
    if rc != OURO_V3_OK {
        return None;
    }
    buf.truncate(got_len as usize);
    Some(buf)
}

#[inline(always)]
fn scale_for_col(c: &V3ColDesc) -> f64 {
    if c.col_type == OURO_V3_COL_F64_ALP {
        POW10[c.alp_f as usize] / POW10[c.alp_e as usize]
    } else {
        1.0
    }
}

fn lower_str_leaf(col: &V3Column, col_idx: u8, op: u8, arg: &V3PredStrArg, leaf: &mut V3PredLeaf) -> i32 {
    *leaf = V3PredLeaf::default();
    leaf.col_idx = col_idx;
    leaf.op = op;
    leaf.is_str = 1;
    leaf.str_bm_words = ((col.dict_size + 63) / 64) as u32;

    if op == OURO_V3_OP_IS_NULL {
        leaf.str_match_mode = if col.has_any_null != 0 {
            OURO_V3_SM_ALWAYS_TRUE
        } else {
            OURO_V3_SM_ALWAYS_FALSE
        };
        leaf.always_false = u8::from(col.has_any_null == 0);
        return OURO_V3_OK;
    }
    if op == OURO_V3_OP_IS_NOT_NULL {
        leaf.str_match_mode = OURO_V3_SM_ALWAYS_TRUE;
        leaf.always_true = u8::from(col.has_any_null == 0);
        return OURO_V3_OK;
    }

    if col.dict_size == 0 {
        leaf.str_match_mode = OURO_V3_SM_ALWAYS_FALSE;
        leaf.always_false = 1;
        return OURO_V3_OK;
    }

    let nlit = arg.num_literals as usize;
    if nlit == 0 || nlit > OURO_V3_MAX_STR_IN_SET {
        return OURO_V3_ERR_INVALID_ARG;
    }
    for i in 0..nlit {
        if (arg.lit_lens[i] as usize) > OURO_V3_MAX_LITERAL_LEN {
            return OURO_V3_ERR_INVALID_ARG;
        }
    }

    let mut matches: u32 = 0;
    let mut first_match: u32 = 0;
    for code in 0..(col.dict_size as u32) {
        let entry = match decode_entry_vec(col, code) {
            Some(v) => v,
            None => return OURO_V3_ERR_INVALID_ARG,
        };
        let hit = match op {
            OURO_V3_OP_STR_EQ => {
                let l = arg.lit_lens[0] as usize;
                entry.as_slice() == &arg.lits[0][..l]
            }
            OURO_V3_OP_STR_NE => {
                let l = arg.lit_lens[0] as usize;
                entry.as_slice() != &arg.lits[0][..l]
            }
            OURO_V3_OP_STR_PREFIX => {
                let l = arg.lit_lens[0] as usize;
                entry.len() >= l && &entry[..l] == &arg.lits[0][..l]
            }
            OURO_V3_OP_STR_IN_SET => {
                let mut found = false;
                for li in 0..nlit {
                    let l = arg.lit_lens[li] as usize;
                    if entry.as_slice() == &arg.lits[li][..l] {
                        found = true;
                        break;
                    }
                }
                found
            }
            _ => return OURO_V3_ERR_INVALID_ARG,
        };
        if hit {
            if matches == 0 {
                first_match = code;
            }
            matches += 1;
            let ci = code as usize;
            leaf.str_code_bitset[ci >> 6] |= 1u64 << (ci & 63);
        }
    }

    leaf.str_match_count = matches;
    leaf.est_sel_ppm = ((matches as u64 * 1_000_000) / col.dict_size.max(1) as u64) as u32;
    if matches == 0 {
        leaf.str_match_mode = OURO_V3_SM_ALWAYS_FALSE;
        leaf.always_false = 1;
    } else if matches == col.dict_size as u32 {
        leaf.str_match_mode = OURO_V3_SM_ALWAYS_TRUE;
        if col.has_any_null == 0 {
            leaf.always_true = 1;
        }
    } else if matches == 1 {
        leaf.str_match_mode = OURO_V3_SM_EQ_CODE;
        leaf.str_target_code = first_match;
    } else if op == OURO_V3_OP_STR_NE && matches + 1 == col.dict_size as u32 {
        let mut exc: u32 = 0;
        for code in 0..(col.dict_size as u32) {
            let ci = code as usize;
            if ((leaf.str_code_bitset[ci >> 6] >> (ci & 63)) & 1) == 0 {
                exc = code;
                break;
            }
        }
        leaf.str_match_mode = OURO_V3_SM_NE_CODE;
        leaf.str_target_code = exc;
    } else {
        leaf.str_match_mode = OURO_V3_SM_BITSET;
    }
    OURO_V3_OK
}

fn lower_num_leaf(
    desc: &V3ColDesc,
    col_idx: u8,
    op: u8,
    lo_i: i64,
    hi_i: i64,
    lo_f: f64,
    hi_f: f64,
    leaf: &mut V3PredLeaf,
) -> i32 {
    *leaf = V3PredLeaf::default();
    leaf.col_idx = col_idx;
    leaf.op = op;
    leaf.is_f64 = u8::from(desc.col_type == OURO_V3_COL_F64_ALP);
    leaf.lo_i64 = lo_i;
    leaf.hi_i64 = hi_i;
    leaf.lo_f64 = lo_f;
    leaf.hi_f64 = hi_f;

    if op == OURO_V3_OP_IS_NULL {
        leaf.always_false = u8::from(desc.has_null == 0);
        return OURO_V3_OK;
    }
    if op == OURO_V3_OP_IS_NOT_NULL {
        leaf.always_true = u8::from(desc.has_null == 0);
        return OURO_V3_OK;
    }

    if desc.col_type == OURO_V3_COL_I32 {
        let dom_lo = desc.base_i64;
        let dom_hi = dom_lo + (bp_mask(desc.bit_width) as i64);
        let mut set_range = |lo: i64, hi: i64, ne: bool| {
            if ne {
                if hi < dom_lo || lo > dom_hi {
                    if desc.has_null == 0 {
                        leaf.always_true = 1;
                    }
                    return;
                }
                let clo = lo.max(dom_lo);
                let chi = hi.min(dom_hi);
                leaf.is_ne = 1;
                leaf.check_lo = 1;
                leaf.check_hi = 1;
                leaf.lo_u32 = (clo - dom_lo) as u32;
                leaf.hi_u32 = (chi - dom_lo) as u32;
                return;
            }
            if lo > hi || hi < dom_lo || lo > dom_hi {
                leaf.always_false = 1;
                return;
            }
            let clo = lo.max(dom_lo);
            let chi = hi.min(dom_hi);
            leaf.check_lo = u8::from(clo > dom_lo);
            leaf.check_hi = u8::from(chi < dom_hi);
            leaf.lo_u32 = (clo - dom_lo) as u32;
            leaf.hi_u32 = (chi - dom_lo) as u32;
            if leaf.check_lo == 0 && leaf.check_hi == 0 && desc.has_null == 0 {
                leaf.always_true = 1;
            }
        };
        match op {
            OURO_V3_OP_EQ => set_range(lo_i, lo_i, false),
            OURO_V3_OP_NE => set_range(lo_i, lo_i, true),
            OURO_V3_OP_LT => set_range(dom_lo, lo_i.saturating_sub(1), false),
            OURO_V3_OP_LE => set_range(dom_lo, lo_i, false),
            OURO_V3_OP_GT => set_range(lo_i.saturating_add(1), dom_hi, false),
            OURO_V3_OP_GE => set_range(lo_i, dom_hi, false),
            OURO_V3_OP_BETWEEN => set_range(lo_i, hi_i, false),
            _ => return OURO_V3_ERR_INVALID_ARG,
        }
        return OURO_V3_OK;
    }

    // ALP f64 domain lowering (exact integer deltas for non-exception blocks!)
    let scale = POW10[desc.alp_e as usize] / POW10[desc.alp_f as usize];
    let inv = POW10[desc.alp_f as usize] / POW10[desc.alp_e as usize];
    let base_i = desc.base_i64;
    let max_i = base_i + (bp_mask(desc.bit_width) as i64);

    if lo_f.is_nan() || (op == OURO_V3_OP_BETWEEN && hi_f.is_nan()) {
        if op == OURO_V3_OP_NE && desc.has_null == 0 {
            leaf.always_true = 1;
        } else {
            leaf.always_false = 1;
        }
        return OURO_V3_OK;
    }

    let mut set_alp_range = |mut lo_enc: i64, mut hi_enc: i64, ne: bool| {
        if lo_enc > hi_enc {
            if ne {
                if desc.has_null == 0 && desc.has_exc == 0 {
                    leaf.always_true = 1;
                }
            } else if desc.has_exc == 0 {
                leaf.always_false = 1;
            }
            leaf.check_lo = 1;
            leaf.check_hi = 1;
            leaf.lo_u32 = 1;
            leaf.hi_u32 = 0;
            return;
        }
        if ne {
            leaf.is_ne = 1;
            if hi_enc < base_i || lo_enc > max_i {
                if desc.has_null == 0 && desc.has_exc == 0 {
                    leaf.always_true = 1;
                }
                leaf.check_lo = 0;
                leaf.check_hi = 0;
                return;
            }
            lo_enc = lo_enc.max(base_i);
            hi_enc = hi_enc.min(max_i);
            leaf.check_lo = 1;
            leaf.check_hi = 1;
            leaf.lo_u32 = (lo_enc - base_i) as u32;
            leaf.hi_u32 = (hi_enc - base_i) as u32;
            return;
        }
        if hi_enc < base_i || lo_enc > max_i {
            if desc.has_exc == 0 {
                leaf.always_false = 1;
            }
            leaf.check_lo = 1;
            leaf.check_hi = 1;
            leaf.lo_u32 = 1;
            leaf.hi_u32 = 0;
            return;
        }
        let clo = lo_enc.max(base_i);
        let chi = hi_enc.min(max_i);
        leaf.check_lo = u8::from(clo > base_i);
        leaf.check_hi = u8::from(chi < max_i);
        leaf.lo_u32 = (clo - base_i) as u32;
        leaf.hi_u32 = (chi - base_i) as u32;
        if leaf.check_lo == 0 && leaf.check_hi == 0 && desc.has_null == 0 && desc.has_exc == 0 {
            leaf.always_true = 1;
        }
    };

    let exact_enc = |x: f64| -> Option<i64> {
        if !x.is_finite() {
            return None;
        }
        let sc = x * scale;
        if !sc.is_finite() || sc < -4.5e15 || sc > 4.5e15 {
            return None;
        }
        let e = sc.round() as i64;
        if ((e as f64) * inv) == x {
            Some(e)
        } else {
            None
        }
    };
    let ceil_enc = |x: f64, strict_gt: bool| -> i64 {
        if x.is_infinite() && x.is_sign_negative() {
            return base_i;
        }
        if x.is_infinite() && x.is_sign_positive() {
            return max_i.saturating_add(1);
        }
        let sc = (x * scale).clamp(-4.5e15, 4.5e15);
        let mut e = sc.ceil() as i64;
        while e > base_i && {
            let v = ((e - 1) as f64) * inv;
            if strict_gt { v > x } else { v >= x }
        } {
            e -= 1;
        }
        while e <= max_i && {
            let v = (e as f64) * inv;
            if strict_gt { v <= x } else { v < x }
        } {
            e += 1;
        }
        e
    };
    let floor_enc = |x: f64, strict_lt: bool| -> i64 {
        if x.is_infinite() && x.is_sign_positive() {
            return max_i;
        }
        if x.is_infinite() && x.is_sign_negative() {
            return base_i.saturating_sub(1);
        }
        let sc = (x * scale).clamp(-4.5e15, 4.5e15);
        let mut e = sc.floor() as i64;
        while e < max_i && {
            let v = ((e + 1) as f64) * inv;
            if strict_lt { v < x } else { v <= x }
        } {
            e += 1;
        }
        while e >= base_i && {
            let v = (e as f64) * inv;
            if strict_lt { v >= x } else { v > x }
        } {
            e -= 1;
        }
        e
    };

    match op {
        OURO_V3_OP_EQ => {
            if let Some(e) = exact_enc(lo_f) {
                set_alp_range(e, e, false);
            } else {
                set_alp_range(1, 0, false);
            }
        }
        OURO_V3_OP_NE => {
            if let Some(e) = exact_enc(lo_f) {
                set_alp_range(e, e, true);
            } else if desc.has_null == 0 && desc.has_exc == 0 {
                leaf.always_true = 1;
            }
        }
        OURO_V3_OP_LT => set_alp_range(base_i, floor_enc(lo_f, true), false),
        OURO_V3_OP_LE => set_alp_range(base_i, floor_enc(lo_f, false), false),
        OURO_V3_OP_GT => set_alp_range(ceil_enc(lo_f, true), max_i, false),
        OURO_V3_OP_GE => set_alp_range(ceil_enc(lo_f, false), max_i, false),
        OURO_V3_OP_BETWEEN => set_alp_range(ceil_enc(lo_f, false), floor_enc(hi_f, false), false),
        _ => return OURO_V3_ERR_INVALID_ARG,
    }
    OURO_V3_OK
}

fn fold_dag(plan: &mut V3ExprPlan) -> i32 {
    if plan.num_nodes == 0 || (plan.num_nodes as usize) > OURO_V3_MAX_DAG_NODES {
        return OURO_V3_ERR_BAD_DAG;
    }
    if plan.root_node >= plan.num_nodes {
        return OURO_V3_ERR_BAD_DAG;
    }
    let nn = plan.num_nodes as usize;
    for i in 0..nn {
        let mut node = plan.nodes[i];
        match node.op {
            OURO_V3_NODE_LEAF => {
                let li = node.lhs as usize;
                if li >= plan.num_preds as usize {
                    return OURO_V3_ERR_BAD_DAG;
                }
                if plan.preds[li].always_true != 0 {
                    node.op = OURO_V3_NODE_TRUE;
                } else if plan.preds[li].always_false != 0 {
                    node.op = OURO_V3_NODE_FALSE;
                }
            }
            OURO_V3_NODE_NOT => {
                if (node.lhs as usize) >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let lo = plan.nodes[node.lhs as usize].op;
                if lo == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if lo == OURO_V3_NODE_FALSE {
                    node.op = OURO_V3_NODE_TRUE;
                }
            }
            OURO_V3_NODE_AND => {
                if (node.lhs as usize) >= i || (node.rhs as usize) >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let lo = plan.nodes[node.lhs as usize].op;
                let ro = plan.nodes[node.rhs as usize].op;
                if lo == OURO_V3_NODE_FALSE || ro == OURO_V3_NODE_FALSE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if lo == OURO_V3_NODE_TRUE && ro == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_TRUE;
                } else if lo == OURO_V3_NODE_TRUE {
                    node = plan.nodes[node.rhs as usize];
                } else if ro == OURO_V3_NODE_TRUE {
                    node = plan.nodes[node.lhs as usize];
                }
            }
            OURO_V3_NODE_OR => {
                if (node.lhs as usize) >= i || (node.rhs as usize) >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let lo = plan.nodes[node.lhs as usize].op;
                let ro = plan.nodes[node.rhs as usize].op;
                if lo == OURO_V3_NODE_TRUE || ro == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_TRUE;
                } else if lo == OURO_V3_NODE_FALSE && ro == OURO_V3_NODE_FALSE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if lo == OURO_V3_NODE_FALSE {
                    node = plan.nodes[node.rhs as usize];
                } else if ro == OURO_V3_NODE_FALSE {
                    node = plan.nodes[node.lhs as usize];
                }
            }
            OURO_V3_NODE_XOR => {
                if (node.lhs as usize) >= i || (node.rhs as usize) >= i {
                    return OURO_V3_ERR_BAD_DAG;
                }
                let lo = plan.nodes[node.lhs as usize].op;
                let ro = plan.nodes[node.rhs as usize].op;
                if lo == OURO_V3_NODE_TRUE && ro == OURO_V3_NODE_TRUE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if lo == OURO_V3_NODE_FALSE && ro == OURO_V3_NODE_FALSE {
                    node.op = OURO_V3_NODE_FALSE;
                } else if (lo == OURO_V3_NODE_TRUE && ro == OURO_V3_NODE_FALSE)
                    || (lo == OURO_V3_NODE_FALSE && ro == OURO_V3_NODE_TRUE)
                {
                    node.op = OURO_V3_NODE_TRUE;
                }
            }
            OURO_V3_NODE_TRUE | OURO_V3_NODE_FALSE => {}
            _ => return OURO_V3_ERR_BAD_DAG,
        }
        plan.nodes[i] = node;
    }
    let root_op = plan.nodes[plan.root_node as usize].op;
    plan.root_const = match root_op {
        OURO_V3_NODE_FALSE => 1,
        OURO_V3_NODE_TRUE => 2,
        _ => 0,
    };
    OURO_V3_OK
}

fn hash_plan(p: &V3ExprPlan) -> u64 {
    let mut h = FNV_OFFSET;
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
    for i in 0..(p.num_cols as usize).min(OURO_V3_MAX_COLS) {
        let c = &p.cols[i];
        h = fnv_u8(h, c.col_type);
        h = fnv_u8(h, c.bit_width);
        h = fnv_u8(h, c.alp_e);
        h = fnv_u8(h, c.alp_f);
        h = fnv_u8(h, c.has_null);
        h = fnv_u8(h, c.has_exc);
        h = fnv_u32(h, c.dict_size);
        h = fnv_u64(h, c.base_i64 as u64);
    }
    for i in 0..(p.num_nodes as usize).min(OURO_V3_MAX_DAG_NODES) {
        let n = &p.nodes[i];
        h = fnv_u8(h, n.op);
        h = fnv_u8(h, n.lhs);
        h = fnv_u8(h, n.rhs);
    }
    for i in 0..(p.num_preds as usize).min(OURO_V3_MAX_PREDS) {
        let l = &p.preds[i];
        h = fnv_u8(h, l.col_idx);
        h = fnv_u8(h, l.op);
        h = fnv_u8(h, l.is_f64);
        h = fnv_u8(h, l.is_str);
        h = fnv_u8(h, l.str_match_mode);
        h = fnv_u32(h, l.str_target_code);
        h = fnv_u32(h, l.lo_u32);
        h = fnv_u32(h, l.hi_u32);
        h = fnv_u64(h, l.lo_i64 as u64);
        h = fnv_u64(h, l.hi_i64 as u64);
        h = fnv_u64(h, l.lo_f64.to_bits());
        h = fnv_u64(h, l.hi_f64.to_bits());
        if l.is_str != 0 && l.str_match_mode == OURO_V3_SM_BITSET {
            for w in 0..(l.str_bm_words as usize).min(OURO_V3_DICT_BM_WORDS) {
                h = fnv_u64(h, l.str_code_bitset[w]);
            }
        }
    }
    h
}

#[no_mangle]
pub extern "C" fn ouro_v3_compile_plan(
    cols_ptr: *const V3Column,
    num_cols: usize,
    spec_ptr: *const V3ExprSpec,
    out_ptr: *mut V3ExprPlan,
) -> i32 {
    if cols_ptr.is_null() || spec_ptr.is_null() || out_ptr.is_null() {
        return OURO_V3_ERR_INVALID_ARG;
    }
    if num_cols == 0 || num_cols > OURO_V3_MAX_COLS {
        return OURO_V3_ERR_INVALID_ARG;
    }
    let cols = unsafe { core::slice::from_raw_parts(cols_ptr, num_cols) };
    let spec = unsafe { &*spec_ptr };
    if (spec.num_preds as usize) > OURO_V3_MAX_PREDS
        || spec.num_nodes == 0
        || (spec.num_nodes as usize) > OURO_V3_MAX_DAG_NODES
    {
        return OURO_V3_ERR_BAD_DAG;
    }

    let mut plan = V3ExprPlan::default();
    plan.num_cols = num_cols as u8;
    plan.num_preds = spec.num_preds;
    plan.num_nodes = spec.num_nodes;
    plan.root_node = spec.root_node;
    plan.mode_flags = spec.mode_flags;
    plan.agg_flags = spec.agg_flags;
    plan.sum_col = spec.sum_col;
    plan.minmax_col = spec.minmax_col;
    plan.prod_col_a = spec.prod_col_a;
    plan.prod_col_b = spec.prod_col_b;
    plan.enable_zm = spec.enable_zm;

    for (i, c) in cols.iter().enumerate() {
        plan.cols[i] = V3ColDesc {
            base_i64: c.base_i64,
            min_i64: c.col_min_i64,
            max_i64: c.col_max_i64,
            min_f64: c.col_min_f64,
            max_f64: c.col_max_f64,
            dict_size: c.dict_size as u32,
            col_type: c.col_type,
            bit_width: c.bit_width.max(1),
            alp_e: c.alp_e,
            alp_f: c.alp_f,
            has_null: c.has_any_null,
            has_exc: c.has_any_exc,
            pad: [0; 14],
        };
    }

    for i in 0..(spec.num_preds as usize) {
        let ci = spec.pred_col[i] as usize;
        if ci >= num_cols {
            return OURO_V3_ERR_INVALID_ARG;
        }
        let op = spec.pred_op[i];
        let rc = if cols[ci].col_type == OURO_V3_COL_STR_FSST {
            lower_str_leaf(&cols[ci], ci as u8, op, &spec.pred_str[i], &mut plan.preds[i])
        } else {
            lower_num_leaf(
                &plan.cols[ci],
                ci as u8,
                op,
                spec.pred_lo_i64[i],
                spec.pred_hi_i64[i],
                spec.pred_lo_f64[i],
                spec.pred_hi_f64[i],
                &mut plan.preds[i],
            )
        };
        if rc != OURO_V3_OK {
            return rc;
        }
    }

    plan.nodes.copy_from_slice(&spec.nodes);
    let rc = fold_dag(&mut plan);
    if rc != OURO_V3_OK {
        return rc;
    }

    // Validate aggregation target columns
    if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 && (plan.sum_col as usize) >= num_cols {
        return OURO_V3_ERR_INVALID_ARG;
    }
    if (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) != 0
        && (plan.minmax_col as usize) >= num_cols
    {
        return OURO_V3_ERR_INVALID_ARG;
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0
        && ((plan.prod_col_a as usize) >= num_cols || (plan.prod_col_b as usize) >= num_cols)
    {
        return OURO_V3_ERR_INVALID_ARG;
    }

    plan.sum_scale = if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 {
        scale_for_col(&plan.cols[plan.sum_col as usize])
    } else {
        1.0
    };
    plan.prod_scale = if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0 {
        scale_for_col(&plan.cols[plan.prod_col_a as usize])
            * scale_for_col(&plan.cols[plan.prod_col_b as usize])
    } else {
        1.0
    };

    plan.can_fast_int_agg = 1;
    if (plan.agg_flags & OURO_V3_AGG_SUM) != 0
        && plan.cols[plan.sum_col as usize].col_type == OURO_V3_COL_F64_ALP
        && plan.cols[plan.sum_col as usize].has_exc != 0
    {
        plan.can_fast_int_agg = 0;
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0 {
        let a = &plan.cols[plan.prod_col_a as usize];
        let b = &plan.cols[plan.prod_col_b as usize];
        if (a.col_type == OURO_V3_COL_F64_ALP && a.has_exc != 0)
            || (b.col_type == OURO_V3_COL_F64_ALP && b.has_exc != 0)
        {
            plan.can_fast_int_agg = 0;
        }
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
fn bm_valid(bm: *const u64, row: usize) -> bool {
    if bm.is_null() {
        return true;
    }
    unsafe { ((*bm.add(row >> 6) >> (row & 63)) & 1) != 0 }
}

#[inline(always)]
fn unpack_delta(data: *const u32, bw: u8, row: usize) -> u32 {
    let w = bw as usize;
    let b = row / OURO_V3_BLOCK_ROWS;
    let rem = row - b * OURO_V3_BLOCK_ROWS;
    let v = rem / OURO_V3_LANES;
    let lane = rem - v * OURO_V3_LANES;
    let bo = v * w;
    let wi = bo >> 5;
    let bp = (bo & 31) as u32;
    let blk = unsafe { data.add(b * w * OURO_V3_LANES) };
    let mut d = unsafe { *blk.add(wi * OURO_V3_LANES + lane) >> bp };
    if bp != 0 && (bp as usize) + w > 32 {
        d |= unsafe { *blk.add((wi + 1) * OURO_V3_LANES + lane) << (32 - bp) };
    }
    d & bp_mask(bw)
}

fn read_f64_row(col: &V3Column, row: usize) -> f64 {
    let blk = row / OURO_V3_BLOCK_ROWS;
    let lr = (row - blk * OURO_V3_BLOCK_ROWS) as u16;
    let zm = unsafe { &*col.zone_maps.add(blk) };
    if zm.has_exceptions != 0 && !col.exc_entries.is_null() {
        for ei in 0..(zm.exc_count as usize) {
            let ex = unsafe { *col.exc_entries.add(zm.exc_offset as usize + ei) };
            if ex.local_row == lr {
                return f64::from_bits(ex.raw_bits);
            }
        }
    }
    let d = unpack_delta(col.data, col.bit_width, row);
    let enc = col.base_i64 + (d as i64);
    ((enc as f64) * POW10[col.alp_f as usize]) / POW10[col.alp_e as usize]
}

fn read_i32_row(col: &V3Column, row: usize) -> i32 {
    (unpack_delta(col.data, col.bit_width, row).wrapping_add(col.base_i64 as u32)) as i32
}

fn eval_leaf_row(col: &V3Column, leaf: &V3PredLeaf, row: usize) -> bool {
    let valid = bm_valid(col.null_bitmap, row);
    if leaf.op == OURO_V3_OP_IS_NULL {
        return !valid;
    }
    if leaf.op == OURO_V3_OP_IS_NOT_NULL {
        return valid;
    }
    if !valid {
        return false;
    }
    if col.col_type == OURO_V3_COL_STR_FSST {
        return match leaf.str_match_mode {
            OURO_V3_SM_ALWAYS_FALSE => false,
            OURO_V3_SM_ALWAYS_TRUE => true,
            OURO_V3_SM_EQ_CODE => unpack_delta(col.data, col.bit_width, row) == leaf.str_target_code,
            OURO_V3_SM_NE_CODE => unpack_delta(col.data, col.bit_width, row) != leaf.str_target_code,
            OURO_V3_SM_BITSET => {
                let c = unpack_delta(col.data, col.bit_width, row) as usize;
                ((leaf.str_code_bitset[c >> 6] >> (c & 63)) & 1) != 0
            }
            _ => false,
        };
    }
    if col.col_type == OURO_V3_COL_I32 {
        let v = read_i32_row(col, row) as i64;
        return match leaf.op {
            OURO_V3_OP_EQ => v == leaf.lo_i64,
            OURO_V3_OP_NE => v != leaf.lo_i64,
            OURO_V3_OP_LT => v < leaf.lo_i64,
            OURO_V3_OP_LE => v <= leaf.lo_i64,
            OURO_V3_OP_GT => v > leaf.lo_i64,
            OURO_V3_OP_GE => v >= leaf.lo_i64,
            OURO_V3_OP_BETWEEN => v >= leaf.lo_i64 && v <= leaf.hi_i64,
            _ => false,
        };
    }
    let v = read_f64_row(col, row);
    match leaf.op {
        OURO_V3_OP_EQ => v == leaf.lo_f64,
        OURO_V3_OP_NE => v != leaf.lo_f64,
        OURO_V3_OP_LT => v < leaf.lo_f64,
        OURO_V3_OP_LE => v <= leaf.lo_f64,
        OURO_V3_OP_GT => v > leaf.lo_f64,
        OURO_V3_OP_GE => v >= leaf.lo_f64,
        OURO_V3_OP_BETWEEN => v >= leaf.lo_f64 && v <= leaf.hi_f64,
        _ => false,
    }
}

#[no_mangle]
pub extern "C" fn ouro_v3_oracle_eval(
    cols_ptr: *const V3Column,
    num_cols: usize,
    plan_ptr: *const V3ExprPlan,
    out_agg_ptr: *mut V3AggResult,
    out_bitset_ptr: *mut u64,
) -> i32 {
    if cols_ptr.is_null() || plan_ptr.is_null() {
        return OURO_V3_ERR_INVALID_ARG;
    }
    if ouro_v3_verify_plan(plan_ptr) != OURO_V3_OK {
        return OURO_V3_ERR_BAD_PLAN_HASH;
    }
    let cols = unsafe { core::slice::from_raw_parts(cols_ptr, num_cols) };
    let plan = unsafe { &*plan_ptr };
    let nrows = cols[0].num_rows;

    let mut agg = V3AggResult::default();
    let mut vals = [false; OURO_V3_MAX_DAG_NODES];
    let nn = plan.num_nodes as usize;
    let sc = &cols[plan.sum_col as usize];
    let mc = &cols[plan.minmax_col as usize];
    let pa = &cols[plan.prod_col_a as usize];
    let pb = &cols[plan.prod_col_b as usize];

    for r in 0..nrows {
        for ni in 0..nn {
            let n = &plan.nodes[ni];
            vals[ni] = match n.op {
                OURO_V3_NODE_FALSE => false,
                OURO_V3_NODE_TRUE => true,
                OURO_V3_NODE_LEAF => {
                    let l = &plan.preds[n.lhs as usize];
                    eval_leaf_row(&cols[l.col_idx as usize], l, r)
                }
                OURO_V3_NODE_NOT => !vals[n.lhs as usize],
                OURO_V3_NODE_AND => vals[n.lhs as usize] && vals[n.rhs as usize],
                OURO_V3_NODE_OR => vals[n.lhs as usize] || vals[n.rhs as usize],
                OURO_V3_NODE_XOR => vals[n.lhs as usize] ^ vals[n.rhs as usize],
                _ => false,
            };
        }
        if !vals[plan.root_node as usize] {
            continue;
        }
        agg.count += 1;
        if !out_bitset_ptr.is_null() {
            unsafe {
                *out_bitset_ptr.add(r >> 6) |= 1u64 << (r & 63);
            }
        }
        if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 && bm_valid(sc.null_bitmap, r) {
            if sc.col_type == OURO_V3_COL_F64_ALP {
                agg.sum_f64 += read_f64_row(sc, r);
            } else {
                agg.sum_i64 += read_i32_row(sc, r) as i64;
            }
        }
        if (plan.agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX)) != 0
            && bm_valid(mc.null_bitmap, r)
        {
            if mc.col_type == OURO_V3_COL_F64_ALP {
                let v = read_f64_row(mc, r);
                if agg.has_minmax == 0 {
                    agg.min_f64 = v;
                    agg.max_f64 = v;
                    agg.has_minmax = 1;
                } else {
                    if v < agg.min_f64 {
                        agg.min_f64 = v;
                    }
                    if v > agg.max_f64 {
                        agg.max_f64 = v;
                    }
                }
            } else {
                let v = read_i32_row(mc, r) as i64;
                if agg.has_minmax == 0 {
                    agg.min_i64 = v;
                    agg.max_i64 = v;
                    agg.has_minmax = 1;
                } else {
                    if v < agg.min_i64 {
                        agg.min_i64 = v;
                    }
                    if v > agg.max_i64 {
                        agg.max_i64 = v;
                    }
                }
            }
        }
        if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0
            && bm_valid(pa.null_bitmap, r)
            && bm_valid(pb.null_bitmap, r)
        {
            if pa.col_type == OURO_V3_COL_F64_ALP || pb.col_type == OURO_V3_COL_F64_ALP {
                let va = if pa.col_type == OURO_V3_COL_F64_ALP {
                    read_f64_row(pa, r)
                } else {
                    read_i32_row(pa, r) as f64
                };
                let vb = if pb.col_type == OURO_V3_COL_F64_ALP {
                    read_f64_row(pb, r)
                } else {
                    read_i32_row(pb, r) as f64
                };
                agg.sum_prod_f64 += va * vb;
            } else {
                agg.sum_prod_i64 += (read_i32_row(pa, r) as i64) * (read_i32_row(pb, r) as i64);
            }
        }
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM) != 0 && sc.col_type != OURO_V3_COL_F64_ALP {
        agg.sum_f64 = agg.sum_i64 as f64;
    }
    if (plan.agg_flags & OURO_V3_AGG_SUM_PROD) != 0
        && pa.col_type != OURO_V3_COL_F64_ALP
        && pb.col_type != OURO_V3_COL_F64_ALP
    {
        agg.sum_prod_f64 = agg.sum_prod_i64 as f64;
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
    fn test_plan_tamper_rejected() {
        let p = V3ExprPlan::default();
        assert_eq!(ouro_v3_verify_plan(&p), OURO_V3_ERR_BAD_PLAN_HASH);
    }

    #[test]
    fn test_fold_dag_constants() {
        let mut p = V3ExprPlan::default();
        p.num_preds = 1;
        p.preds[0].always_false = 1;
        p.num_nodes = 2;
        p.nodes[0] = V3DagNode { op: OURO_V3_NODE_LEAF, lhs: 0, rhs: 0, pad: 0 };
        p.nodes[1] = V3DagNode { op: OURO_V3_NODE_NOT, lhs: 0, rhs: 0, pad: 0 };
        p.root_node = 1;
        assert_eq!(fold_dag(&mut p), OURO_V3_OK);
        assert_eq!(p.root_const, 2);
    }

    #[test]
    fn test_alp_nan_leaf_lowering() {
        let desc = V3ColDesc {
            col_type: OURO_V3_COL_F64_ALP,
            bit_width: 8,
            alp_e: 2,
            alp_f: 0,
            ..Default::default()
        };
        let mut leaf = V3PredLeaf::default();
        assert_eq!(
            lower_num_leaf(&desc, 0, OURO_V3_OP_GT, 0, 0, f64::NAN, 0.0, &mut leaf),
            OURO_V3_OK
        );
        assert_eq!(leaf.always_false, 1);
    }
}
