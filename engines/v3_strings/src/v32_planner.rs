//! Ouroboros-Evo v3.2 — Rust 1.93.1 Zero-Decode String Predicate Pushdown,
//! Adaptive GROUP BY Planner (Tier 1 Dense + Tier 2 Sparse OA), FNV-1a Sealing & Scalar Oracles
//! (--edition=2021 --crate-type=staticlib -O -C panic=abort -D warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

pub const OURO_V32_OK: i32 = 0;
pub const OURO_V32_ERR_INVALID_ARG: i32 = -1;
pub const OURO_V32_ERR_BAD_PLAN_HASH: i32 = -7;
pub const OURO_V32_ERR_TOO_MANY_GROUPS: i32 = -11;

pub const OURO_V32_BLOCK_ROWS: usize = 512;
pub const OURO_V32_LANES: usize = 16;
pub const OURO_V32_VECS_PER_BLOCK: usize = 32;

pub const OURO_V32_MAX_DICT_ENTRIES: usize = 65536;
pub const OURO_V32_DICT_BM_WORDS: usize = OURO_V32_MAX_DICT_ENTRIES / 64;
pub const OURO_V32_FSST_MAX_SYMS: usize = 255;
pub const OURO_V32_FSST_ESC: u8 = 0xFF;
pub const OURO_V32_MAX_STR_IN_SET: usize = 16;
pub const OURO_V32_MAX_LITERAL_LEN: usize = 256;
pub const OURO_V32_MAX_GROUPS_DENSE: usize = 65536;
pub const OURO_V32_MAX_TOPK: usize = 1024;

pub const OURO_V32_STR_NONE: u8 = 0;
pub const OURO_V32_STR_EQ: u8 = 1;
pub const OURO_V32_STR_NE: u8 = 2;
pub const OURO_V32_STR_IN_SET: u8 = 3;
pub const OURO_V32_STR_PREFIX: u8 = 4;
pub const OURO_V32_STR_IS_NULL: u8 = 5;
pub const OURO_V32_STR_IS_NOT_NULL: u8 = 6;

pub const OURO_V32_NUM_NONE: u8 = 0;
pub const OURO_V32_NUM_EQ: u8 = 1;
pub const OURO_V32_NUM_NE: u8 = 2;
pub const OURO_V32_NUM_LT: u8 = 3;
pub const OURO_V32_NUM_LE: u8 = 4;
pub const OURO_V32_NUM_GT: u8 = 5;
pub const OURO_V32_NUM_GE: u8 = 6;
pub const OURO_V32_NUM_BETWEEN: u8 = 7;

pub const OURO_V32_KEY_I32: u8 = 1;
pub const OURO_V32_KEY_STR_CODE: u8 = 2;

pub const OURO_V32_GB_TIER_DENSE: u8 = 1;
pub const OURO_V32_GB_TIER_SPARSE_OA: u8 = 2;

pub const OURO_V32_SM_ALWAYS_FALSE: u8 = 0;
pub const OURO_V32_SM_ALWAYS_TRUE: u8 = 1;
pub const OURO_V32_SM_EQ_CODE: u8 = 2;
pub const OURO_V32_SM_NE_CODE: u8 = 3;
pub const OURO_V32_SM_BITSET: u8 = 4;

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

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V32ZoneMap {
    pub min_i32: i32,
    pub max_i32: i32,
    pub has_null: u8,
    pub all_null: u8,
    pub pad: [u8; 54],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V32ColI32 {
    pub data: *mut u32,
    pub null_bitmap: *mut u64,
    pub zone_maps: *mut V32ZoneMap,
    pub num_rows: usize,
    pub num_blocks: usize,
    pub data_bytes: usize,
    pub null_bytes: usize,
    pub base_i32: i32,
    pub col_min_i32: i32,
    pub col_max_i32: i32,
    pub bit_width: u8,
    pub has_any_null: u8,
    pub pad: [u8; 2],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V32FsstTable {
    pub sym_bytes: [[u8; 8]; OURO_V32_FSST_MAX_SYMS],
    pub sym_lens: [u8; OURO_V32_FSST_MAX_SYMS],
    pub num_syms: u8,
    pub pad: [u8; 64],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct V32StrCol {
    pub codes: *mut u32,
    pub null_bitmap: *mut u64,
    pub zone_maps: *mut V32ZoneMap,
    pub fsst: *mut V32FsstTable,
    pub dict_blob: *mut u8,
    pub dict_offsets: *mut u32,
    pub dict_raw_lens: *mut u32,
    pub dict_size: usize,
    pub dict_blob_bytes: usize,
    pub dict_raw_bytes: usize,
    pub num_rows: usize,
    pub num_blocks: usize,
    pub codes_bytes: usize,
    pub null_bytes: usize,
    pub bit_width: u8,
    pub has_any_null: u8,
    pub pad: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct V32StrPredDesc {
    pub op: u8,
    pub num_literals: u8,
    pub lit_lens: [u16; OURO_V32_MAX_STR_IN_SET],
    pub lits: [[u8; OURO_V32_MAX_LITERAL_LEN]; OURO_V32_MAX_STR_IN_SET],
}

impl Default for V32StrPredDesc {
    fn default() -> Self {
        Self {
            op: OURO_V32_STR_NONE,
            num_literals: 0,
            lit_lens: [0; OURO_V32_MAX_STR_IN_SET],
            lits: [[0; OURO_V32_MAX_LITERAL_LEN]; OURO_V32_MAX_STR_IN_SET],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct V32LoweredStrPred {
    pub op: u8,
    pub match_mode: u8,
    pub has_null_bm: u8,
    pub bit_width: u8,
    pub target_code: u32,
    pub match_count: u32,
    pub bm_words: u32,
    pub code_bitset: [u64; OURO_V32_DICT_BM_WORDS],
}

impl Default for V32LoweredStrPred {
    fn default() -> Self {
        Self {
            op: OURO_V32_STR_NONE,
            match_mode: OURO_V32_SM_ALWAYS_TRUE,
            has_null_bm: 0,
            bit_width: 1,
            target_code: 0,
            match_count: 0,
            bm_words: 0,
            code_bitset: [0; OURO_V32_DICT_BM_WORDS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V32NumPred {
    pub op: u8,
    pub pad: [u8; 3],
    pub lo: i32,
    pub hi: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V32GroupBySpec {
    pub str_pred0: V32StrPredDesc,
    pub str_pred1: V32StrPredDesc,
    pub num_pred: V32NumPred,
    pub key_kind: u8,
    pub use_str0: u8,
    pub use_str1: u8,
    pub use_num: u8,
    pub pad: [u8; 4],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct V32GroupByPlan {
    pub sp0: V32LoweredStrPred,
    pub sp1: V32LoweredStrPred,
    pub num_pred: V32NumPred,
    pub num_lo_u32: u32,
    pub num_hi_u32: u32,
    pub num_base_i32: i32,
    pub num_bw: u8,
    pub num_check_lo: u8,
    pub num_check_hi: u8,
    pub num_is_ne: u8,
    pub num_always_false: u8,
    pub num_always_true: u8,
    pub num_has_null: u8,
    pub use_str0: u8,
    pub use_str1: u8,
    pub use_num: u8,
    pub key_kind: u8,
    pub key_bw: u8,
    pub key_has_null: u8,
    pub val_bw: u8,
    pub val_has_null: u8,
    pub gb_tier: u8,
    pub key_base_i32: i32,
    pub val_base_i32: i32,
    pub dense_base: i32,
    pub dense_span: u32,
    pub oa_capacity: u32,
    pub plan_hash: u64,
}

#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
pub struct V32GroupRow {
    pub key: i32,
    pub occupied: u32,
    pub count: u64,
    pub sum_i64: i64,
    pub min_i32: i32,
    pub max_i32: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V32TopKSpec {
    pub str_pred0: V32StrPredDesc,
    pub str_pred1: V32StrPredDesc,
    pub num_pred: V32NumPred,
    pub k: u32,
    pub use_str0: u8,
    pub use_str1: u8,
    pub use_num: u8,
    pub enable_zm: u8,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub struct V32TopKPlan {
    pub sp0: V32LoweredStrPred,
    pub sp1: V32LoweredStrPred,
    pub num_pred: V32NumPred,
    pub k: u32,
    pub num_lo_u32: u32,
    pub num_hi_u32: u32,
    pub num_base_i32: i32,
    pub num_bw: u8,
    pub num_check_lo: u8,
    pub num_check_hi: u8,
    pub num_is_ne: u8,
    pub num_always_false: u8,
    pub num_always_true: u8,
    pub num_has_null: u8,
    pub score_bw: u8,
    pub score_has_null: u8,
    pub use_str0: u8,
    pub use_str1: u8,
    pub use_num: u8,
    pub enable_zm: u8,
    pub pad: [u8; 3],
    pub score_base_i32: i32,
    pub plan_hash: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V32TopKItem {
    pub key: i32,
    pub pad: u32,
    pub row_id: u64,
}

extern "C" {
    fn ouro_v32_str_decode_dict_entry(
        col: *const V32StrCol,
        code: u32,
        out_buf: *mut u8,
        out_cap: usize,
        out_len: *mut u32,
    ) -> i32;
}

fn decode_entry_vec(col: &V32StrCol, code: u32) -> Option<Vec<u8>> {
    if (code as usize) >= col.dict_size || col.dict_raw_lens.is_null() {
        return None;
    }
    let raw_len = unsafe { *col.dict_raw_lens.add(code as usize) } as usize;
    let mut buf = vec![0u8; raw_len.max(1)];
    let mut got_len: u32 = 0;
    let rc = unsafe {
        ouro_v32_str_decode_dict_entry(col, code, buf.as_mut_ptr(), buf.len(), &mut got_len)
    };
    if rc != OURO_V32_OK {
        return None;
    }
    buf.truncate(got_len as usize);
    Some(buf)
}

fn lower_str_pred(desc: &V32StrPredDesc, col: &V32StrCol, out: &mut V32LoweredStrPred) -> i32 {
    *out = V32LoweredStrPred::default();
    out.op = desc.op;
    out.has_null_bm = col.has_any_null;
    out.bit_width = col.bit_width.max(1);
    out.bm_words = ((col.dict_size + 63) / 64) as u32;

    match desc.op {
        OURO_V32_STR_NONE => {
            out.match_mode = OURO_V32_SM_ALWAYS_TRUE;
            return OURO_V32_OK;
        }
        OURO_V32_STR_IS_NULL => {
            out.match_mode = if col.has_any_null != 0 {
                OURO_V32_SM_ALWAYS_TRUE
            } else {
                OURO_V32_SM_ALWAYS_FALSE
            };
            return OURO_V32_OK;
        }
        OURO_V32_STR_IS_NOT_NULL => {
            out.match_mode = OURO_V32_SM_ALWAYS_TRUE;
            return OURO_V32_OK;
        }
        _ => {}
    }

    if col.dict_size == 0 {
        out.match_mode = OURO_V32_SM_ALWAYS_FALSE;
        return OURO_V32_OK;
    }

    let nlit = desc.num_literals as usize;
    if nlit == 0 || nlit > OURO_V32_MAX_STR_IN_SET {
        return OURO_V32_ERR_INVALID_ARG;
    }
    for i in 0..nlit {
        if (desc.lit_lens[i] as usize) > OURO_V32_MAX_LITERAL_LEN {
            return OURO_V32_ERR_INVALID_ARG;
        }
    }

    // Resolve ONCE against the FSST-compressed dictionary
    let mut matches: u32 = 0;
    let mut first_match: u32 = 0;
    for code in 0..(col.dict_size as u32) {
        let entry = match decode_entry_vec(col, code) {
            Some(v) => v,
            None => return OURO_V32_ERR_INVALID_ARG,
        };
        let is_hit = match desc.op {
            OURO_V32_STR_EQ => {
                let l = desc.lit_lens[0] as usize;
                entry.as_slice() == &desc.lits[0][..l]
            }
            OURO_V32_STR_NE => {
                let l = desc.lit_lens[0] as usize;
                entry.as_slice() != &desc.lits[0][..l]
            }
            OURO_V32_STR_PREFIX => {
                let l = desc.lit_lens[0] as usize;
                entry.len() >= l && &entry[..l] == &desc.lits[0][..l]
            }
            OURO_V32_STR_IN_SET => {
                let mut found = false;
                for li in 0..nlit {
                    let l = desc.lit_lens[li] as usize;
                    if entry.as_slice() == &desc.lits[li][..l] {
                        found = true;
                        break;
                    }
                }
                found
            }
            _ => return OURO_V32_ERR_INVALID_ARG,
        };
        if is_hit {
            if matches == 0 {
                first_match = code;
            }
            matches += 1;
            let ci = code as usize;
            out.code_bitset[ci >> 6] |= 1u64 << (ci & 63);
        }
    }

    out.match_count = matches;
    if matches == 0 {
        out.match_mode = OURO_V32_SM_ALWAYS_FALSE;
    } else if matches == col.dict_size as u32 {
        out.match_mode = OURO_V32_SM_ALWAYS_TRUE;
    } else if matches == 1 {
        out.match_mode = OURO_V32_SM_EQ_CODE;
        out.target_code = first_match;
    } else if desc.op == OURO_V32_STR_NE && matches + 1 == col.dict_size as u32 {
        // Find the single excluded code for a 1-instruction vpcmpeqd/vpcmpeqd(NEQ) fast path!
        let mut exc: u32 = 0;
        for code in 0..(col.dict_size as u32) {
            let ci = code as usize;
            if ((out.code_bitset[ci >> 6] >> (ci & 63)) & 1) == 0 {
                exc = code;
                break;
            }
        }
        out.match_mode = OURO_V32_SM_NE_CODE;
        out.target_code = exc;
    } else {
        out.match_mode = OURO_V32_SM_BITSET;
    }
    OURO_V32_OK
}

fn lower_num_pred(
    np: &V32NumPred,
    col: &V32ColI32,
    lo_u32: &mut u32,
    hi_u32: &mut u32,
    check_lo: &mut u8,
    check_hi: &mut u8,
    is_ne: &mut u8,
    always_false: &mut u8,
    always_true: &mut u8,
) -> i32 {
    *lo_u32 = 0;
    *hi_u32 = 0;
    *check_lo = 0;
    *check_hi = 0;
    *is_ne = 0;
    *always_false = 0;
    *always_true = 0;
    if np.op == OURO_V32_NUM_NONE {
        *always_true = 1;
        return OURO_V32_OK;
    }
    let dom_lo = col.base_i32 as i64;
    let dom_hi = dom_lo + (bp_mask(col.bit_width) as i64);
    let mut set_range = |lo: i64, hi: i64, ne: bool| {
        if ne {
            if hi < dom_lo || lo > dom_hi {
                *always_true = 1;
                return;
            }
            let clo = lo.max(dom_lo);
            let chi = hi.min(dom_hi);
            *is_ne = 1;
            *check_lo = 1;
            *check_hi = 1;
            *lo_u32 = (clo - dom_lo) as u32;
            *hi_u32 = (chi - dom_lo) as u32;
            return;
        }
        if lo > hi || hi < dom_lo || lo > dom_hi {
            *always_false = 1;
            return;
        }
        let clo = lo.max(dom_lo);
        let chi = hi.min(dom_hi);
        *check_lo = u8::from(clo > dom_lo);
        *check_hi = u8::from(chi < dom_hi);
        *lo_u32 = (clo - dom_lo) as u32;
        *hi_u32 = (chi - dom_lo) as u32;
        if *check_lo == 0 && *check_hi == 0 {
            *always_true = 1;
        }
    };
    match np.op {
        OURO_V32_NUM_EQ => set_range(np.lo as i64, np.lo as i64, false),
        OURO_V32_NUM_NE => set_range(np.lo as i64, np.lo as i64, true),
        OURO_V32_NUM_LT => set_range(dom_lo, (np.lo as i64) - 1, false),
        OURO_V32_NUM_LE => set_range(dom_lo, np.lo as i64, false),
        OURO_V32_NUM_GT => set_range((np.lo as i64) + 1, dom_hi, false),
        OURO_V32_NUM_GE => set_range(np.lo as i64, dom_hi, false),
        OURO_V32_NUM_BETWEEN => set_range(np.lo as i64, np.hi as i64, false),
        _ => return OURO_V32_ERR_INVALID_ARG,
    }
    OURO_V32_OK
}

fn hash_sp(mut h: u64, sp: &V32LoweredStrPred) -> u64 {
    h = fnv_u8(h, sp.op);
    h = fnv_u8(h, sp.match_mode);
    h = fnv_u8(h, sp.has_null_bm);
    h = fnv_u8(h, sp.bit_width);
    h = fnv_u32(h, sp.target_code);
    h = fnv_u32(h, sp.match_count);
    h = fnv_u32(h, sp.bm_words);
    for w in 0..(sp.bm_words as usize).min(OURO_V32_DICT_BM_WORDS) {
        h = fnv_u64(h, sp.code_bitset[w]);
    }
    h
}

fn hash_gb_plan(p: &V32GroupByPlan) -> u64 {
    let mut h = FNV_OFFSET;
    h = hash_sp(h, &p.sp0);
    h = hash_sp(h, &p.sp1);
    h = fnv_u8(h, p.num_pred.op);
    h = fnv_u32(h, p.num_lo_u32);
    h = fnv_u32(h, p.num_hi_u32);
    h = fnv_u32(h, p.num_base_i32 as u32);
    h = fnv_u8(h, p.use_str0);
    h = fnv_u8(h, p.use_str1);
    h = fnv_u8(h, p.use_num);
    h = fnv_u8(h, p.key_kind);
    h = fnv_u8(h, p.key_bw);
    h = fnv_u8(h, p.val_bw);
    h = fnv_u8(h, p.gb_tier);
    h = fnv_u32(h, p.key_base_i32 as u32);
    h = fnv_u32(h, p.val_base_i32 as u32);
    h = fnv_u32(h, p.dense_base as u32);
    h = fnv_u32(h, p.dense_span);
    h = fnv_u32(h, p.oa_capacity);
    h
}

fn hash_topk_plan(p: &V32TopKPlan) -> u64 {
    let mut h = FNV_OFFSET;
    h = hash_sp(h, &p.sp0);
    h = hash_sp(h, &p.sp1);
    h = fnv_u32(h, p.k);
    h = fnv_u8(h, p.num_pred.op);
    h = fnv_u32(h, p.num_lo_u32);
    h = fnv_u32(h, p.num_hi_u32);
    h = fnv_u32(h, p.score_base_i32 as u32);
    h = fnv_u8(h, p.score_bw);
    h = fnv_u8(h, p.use_str0);
    h = fnv_u8(h, p.use_str1);
    h = fnv_u8(h, p.use_num);
    h = fnv_u8(h, p.enable_zm);
    h
}

#[no_mangle]
pub extern "C" fn ouro_v32_compile_gb_plan(
    spec_ptr: *const V32GroupBySpec,
    str0_ptr: *const V32StrCol,
    str1_ptr: *const V32StrCol,
    num_ptr: *const V32ColI32,
    key_i32_ptr: *const V32ColI32,
    key_str_ptr: *const V32StrCol,
    val_ptr: *const V32ColI32,
    out_ptr: *mut V32GroupByPlan,
) -> i32 {
    if spec_ptr.is_null() || val_ptr.is_null() || out_ptr.is_null() {
        return OURO_V32_ERR_INVALID_ARG;
    }
    let spec = unsafe { &*spec_ptr };
    let val_col = unsafe { &*val_ptr };
    let mut plan = V32GroupByPlan::default();
    plan.use_str0 = spec.use_str0;
    plan.use_str1 = spec.use_str1;
    plan.use_num = spec.use_num;
    plan.key_kind = spec.key_kind;
    plan.num_pred = spec.num_pred;
    plan.val_bw = val_col.bit_width;
    plan.val_has_null = val_col.has_any_null;
    plan.val_base_i32 = val_col.base_i32;

    if spec.use_str0 != 0 {
        if str0_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let rc = lower_str_pred(&spec.str_pred0, unsafe { &*str0_ptr }, &mut plan.sp0);
        if rc != OURO_V32_OK {
            return rc;
        }
    }
    if spec.use_str1 != 0 {
        if str1_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let rc = lower_str_pred(&spec.str_pred1, unsafe { &*str1_ptr }, &mut plan.sp1);
        if rc != OURO_V32_OK {
            return rc;
        }
    }
    if spec.use_num != 0 {
        if num_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let nc = unsafe { &*num_ptr };
        plan.num_bw = nc.bit_width;
        plan.num_base_i32 = nc.base_i32;
        plan.num_has_null = nc.has_any_null;
        let rc = lower_num_pred(
            &spec.num_pred,
            nc,
            &mut plan.num_lo_u32,
            &mut plan.num_hi_u32,
            &mut plan.num_check_lo,
            &mut plan.num_check_hi,
            &mut plan.num_is_ne,
            &mut plan.num_always_false,
            &mut plan.num_always_true,
        );
        if rc != OURO_V32_OK {
            return rc;
        }
    }

    if spec.key_kind == OURO_V32_KEY_I32 {
        if key_i32_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let kc = unsafe { &*key_i32_ptr };
        plan.key_bw = kc.bit_width;
        plan.key_has_null = kc.has_any_null;
        plan.key_base_i32 = kc.base_i32;
        let span = (kc.col_max_i32 as i64) - (kc.col_min_i32 as i64) + 1;
        if span >= 1 && (span as usize) <= OURO_V32_MAX_GROUPS_DENSE {
            plan.gb_tier = OURO_V32_GB_TIER_DENSE;
            plan.dense_base = kc.col_min_i32;
            plan.dense_span = span as u32;
            plan.oa_capacity = 0;
        } else {
            plan.gb_tier = OURO_V32_GB_TIER_SPARSE_OA;
            plan.dense_base = 0;
            plan.dense_span = 0;
            plan.oa_capacity = 131072; // 2^17 -> >= 50% load factor for 65,536 distinct sparse keys
        }
    } else if spec.key_kind == OURO_V32_KEY_STR_CODE {
        if key_str_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let ks = unsafe { &*key_str_ptr };
        plan.key_bw = ks.bit_width;
        plan.key_has_null = ks.has_any_null;
        plan.key_base_i32 = 0;
        plan.gb_tier = OURO_V32_GB_TIER_DENSE;
        plan.dense_base = 0;
        plan.dense_span = (ks.dict_size.max(1)) as u32;
        plan.oa_capacity = 0;
    } else {
        return OURO_V32_ERR_INVALID_ARG;
    }

    plan.plan_hash = hash_gb_plan(&plan);
    unsafe {
        *out_ptr = plan;
    }
    OURO_V32_OK
}

#[no_mangle]
pub extern "C" fn ouro_v32_verify_gb_plan(plan_ptr: *const V32GroupByPlan) -> i32 {
    if plan_ptr.is_null() {
        return OURO_V32_ERR_INVALID_ARG;
    }
    let p = unsafe { &*plan_ptr };
    if p.plan_hash != hash_gb_plan(p) {
        return OURO_V32_ERR_BAD_PLAN_HASH;
    }
    OURO_V32_OK
}

#[no_mangle]
pub extern "C" fn ouro_v32_compile_topk_plan(
    spec_ptr: *const V32TopKSpec,
    str0_ptr: *const V32StrCol,
    str1_ptr: *const V32StrCol,
    num_ptr: *const V32ColI32,
    score_ptr: *const V32ColI32,
    out_ptr: *mut V32TopKPlan,
) -> i32 {
    if spec_ptr.is_null() || score_ptr.is_null() || out_ptr.is_null() {
        return OURO_V32_ERR_INVALID_ARG;
    }
    let spec = unsafe { &*spec_ptr };
    let sc = unsafe { &*score_ptr };
    if spec.k == 0 || (spec.k as usize) > OURO_V32_MAX_TOPK {
        return OURO_V32_ERR_INVALID_ARG;
    }
    let mut plan = V32TopKPlan::default();
    plan.k = spec.k;
    plan.use_str0 = spec.use_str0;
    plan.use_str1 = spec.use_str1;
    plan.use_num = spec.use_num;
    plan.enable_zm = spec.enable_zm;
    plan.num_pred = spec.num_pred;
    plan.score_bw = sc.bit_width;
    plan.score_has_null = sc.has_any_null;
    plan.score_base_i32 = sc.base_i32;

    if spec.use_str0 != 0 {
        if str0_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let rc = lower_str_pred(&spec.str_pred0, unsafe { &*str0_ptr }, &mut plan.sp0);
        if rc != OURO_V32_OK {
            return rc;
        }
    }
    if spec.use_str1 != 0 {
        if str1_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let rc = lower_str_pred(&spec.str_pred1, unsafe { &*str1_ptr }, &mut plan.sp1);
        if rc != OURO_V32_OK {
            return rc;
        }
    }
    if spec.use_num != 0 {
        if num_ptr.is_null() {
            return OURO_V32_ERR_INVALID_ARG;
        }
        let nc = unsafe { &*num_ptr };
        plan.num_bw = nc.bit_width;
        plan.num_base_i32 = nc.base_i32;
        plan.num_has_null = nc.has_any_null;
        let rc = lower_num_pred(
            &spec.num_pred,
            nc,
            &mut plan.num_lo_u32,
            &mut plan.num_hi_u32,
            &mut plan.num_check_lo,
            &mut plan.num_check_hi,
            &mut plan.num_is_ne,
            &mut plan.num_always_false,
            &mut plan.num_always_true,
        );
        if rc != OURO_V32_OK {
            return rc;
        }
    }

    plan.plan_hash = hash_topk_plan(&plan);
    unsafe {
        *out_ptr = plan;
    }
    OURO_V32_OK
}

#[no_mangle]
pub extern "C" fn ouro_v32_verify_topk_plan(plan_ptr: *const V32TopKPlan) -> i32 {
    if plan_ptr.is_null() {
        return OURO_V32_ERR_INVALID_ARG;
    }
    let p = unsafe { &*plan_ptr };
    if p.plan_hash != hash_topk_plan(p) {
        return OURO_V32_ERR_BAD_PLAN_HASH;
    }
    OURO_V32_OK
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
    let b = row / OURO_V32_BLOCK_ROWS;
    let rem = row - b * OURO_V32_BLOCK_ROWS;
    let v = rem / OURO_V32_LANES;
    let lane = rem - v * OURO_V32_LANES;
    let bo = v * w;
    let wi = bo >> 5;
    let bp = (bo & 31) as u32;
    let blk = unsafe { data.add(b * w * OURO_V32_LANES) };
    let mut d = unsafe { *blk.add(wi * OURO_V32_LANES + lane) >> bp };
    if bp != 0 && (bp as usize) + w > 32 {
        d |= unsafe { *blk.add((wi + 1) * OURO_V32_LANES + lane) << (32 - bp) };
    }
    d & bp_mask(bw)
}

#[inline(always)]
fn eval_sp_row(sp: &V32LoweredStrPred, col: &V32StrCol, row: usize) -> bool {
    let valid = bm_valid(col.null_bitmap, row);
    if sp.op == OURO_V32_STR_IS_NULL {
        return !valid;
    }
    if sp.op == OURO_V32_STR_IS_NOT_NULL {
        return valid;
    }
    if !valid {
        return false;
    }
    match sp.match_mode {
        OURO_V32_SM_ALWAYS_FALSE => false,
        OURO_V32_SM_ALWAYS_TRUE => true,
        OURO_V32_SM_EQ_CODE => unpack_delta(col.codes, col.bit_width, row) == sp.target_code,
        OURO_V32_SM_NE_CODE => unpack_delta(col.codes, col.bit_width, row) != sp.target_code,
        OURO_V32_SM_BITSET => {
            let c = unpack_delta(col.codes, col.bit_width, row) as usize;
            ((sp.code_bitset[c >> 6] >> (c & 63)) & 1) != 0
        }
        _ => false,
    }
}

#[inline(always)]
fn eval_num_row(np: &V32NumPred, col: &V32ColI32, row: usize) -> bool {
    if np.op == OURO_V32_NUM_NONE {
        return true;
    }
    if !bm_valid(col.null_bitmap, row) {
        return false;
    }
    let v = (unpack_delta(col.data, col.bit_width, row).wrapping_add(col.base_i32 as u32)) as i32;
    match np.op {
        OURO_V32_NUM_EQ => v == np.lo,
        OURO_V32_NUM_NE => v != np.lo,
        OURO_V32_NUM_LT => v < np.lo,
        OURO_V32_NUM_LE => v <= np.lo,
        OURO_V32_NUM_GT => v > np.lo,
        OURO_V32_NUM_GE => v >= np.lo,
        OURO_V32_NUM_BETWEEN => v >= np.lo && v <= np.hi,
        _ => false,
    }
}

#[no_mangle]
pub extern "C" fn ouro_v32_groupby_oracle(
    plan_ptr: *const V32GroupByPlan,
    str0_ptr: *const V32StrCol,
    str1_ptr: *const V32StrCol,
    num_ptr: *const V32ColI32,
    key_i32_ptr: *const V32ColI32,
    key_str_ptr: *const V32StrCol,
    val_ptr: *const V32ColI32,
    out_rows_ptr: *mut V32GroupRow,
    out_cap: usize,
    out_count_ptr: *mut usize,
) -> i32 {
    if plan_ptr.is_null() || val_ptr.is_null() || out_count_ptr.is_null() {
        return OURO_V32_ERR_INVALID_ARG;
    }
    if ouro_v32_verify_gb_plan(plan_ptr) != OURO_V32_OK {
        return OURO_V32_ERR_BAD_PLAN_HASH;
    }
    let plan = unsafe { &*plan_ptr };
    let val_col = unsafe { &*val_ptr };
    let nrows = val_col.num_rows;

    let mut map: std::collections::BTreeMap<i32, V32GroupRow> = std::collections::BTreeMap::new();
    for r in 0..nrows {
        if plan.use_str0 != 0 && !eval_sp_row(&plan.sp0, unsafe { &*str0_ptr }, r) {
            continue;
        }
        if plan.use_str1 != 0 && !eval_sp_row(&plan.sp1, unsafe { &*str1_ptr }, r) {
            continue;
        }
        if plan.use_num != 0 && !eval_num_row(&plan.num_pred, unsafe { &*num_ptr }, r) {
            continue;
        }
        let key: i32 = if plan.key_kind == OURO_V32_KEY_I32 {
            let kc = unsafe { &*key_i32_ptr };
            if !bm_valid(kc.null_bitmap, r) {
                continue;
            }
            (unpack_delta(kc.data, kc.bit_width, r).wrapping_add(kc.base_i32 as u32)) as i32
        } else {
            let ks = unsafe { &*key_str_ptr };
            if !bm_valid(ks.null_bitmap, r) {
                continue;
            }
            unpack_delta(ks.codes, ks.bit_width, r) as i32
        };

        let entry = map.entry(key).or_insert(V32GroupRow {
            key,
            occupied: 1,
            count: 0,
            sum_i64: 0,
            min_i32: 0,
            max_i32: 0,
        });
        entry.count += 1;
        if bm_valid(val_col.null_bitmap, r) {
            let v = (unpack_delta(val_col.data, val_col.bit_width, r)
                .wrapping_add(val_col.base_i32 as u32)) as i32;
            entry.sum_i64 += v as i64;
            if entry.occupied == 1 {
                entry.min_i32 = v;
                entry.max_i32 = v;
                entry.occupied = 2;
            } else {
                if v < entry.min_i32 {
                    entry.min_i32 = v;
                }
                if v > entry.max_i32 {
                    entry.max_i32 = v;
                }
            }
        }
    }

    unsafe {
        *out_count_ptr = map.len();
    }
    if map.len() > out_cap {
        return OURO_V32_ERR_TOO_MANY_GROUPS;
    }
    if !out_rows_ptr.is_null() {
        for (i, (_, row)) in map.into_iter().enumerate() {
            unsafe {
                *out_rows_ptr.add(i) = row;
            }
        }
    }
    OURO_V32_OK
}

#[no_mangle]
pub extern "C" fn ouro_v32_topk_oracle(
    plan_ptr: *const V32TopKPlan,
    str0_ptr: *const V32StrCol,
    str1_ptr: *const V32StrCol,
    num_ptr: *const V32ColI32,
    score_ptr: *const V32ColI32,
    out_items_ptr: *mut V32TopKItem,
    out_cap: usize,
    out_count_ptr: *mut usize,
) -> i32 {
    if plan_ptr.is_null() || score_ptr.is_null() || out_count_ptr.is_null() {
        return OURO_V32_ERR_INVALID_ARG;
    }
    if ouro_v32_verify_topk_plan(plan_ptr) != OURO_V32_OK {
        return OURO_V32_ERR_BAD_PLAN_HASH;
    }
    let plan = unsafe { &*plan_ptr };
    let sc = unsafe { &*score_ptr };
    let k = plan.k as usize;
    let mut items: Vec<V32TopKItem> = Vec::new();
    for r in 0..sc.num_rows {
        if plan.use_str0 != 0 && !eval_sp_row(&plan.sp0, unsafe { &*str0_ptr }, r) {
            continue;
        }
        if plan.use_str1 != 0 && !eval_sp_row(&plan.sp1, unsafe { &*str1_ptr }, r) {
            continue;
        }
        if plan.use_num != 0 && !eval_num_row(&plan.num_pred, unsafe { &*num_ptr }, r) {
            continue;
        }
        if !bm_valid(sc.null_bitmap, r) {
            continue;
        }
        let v = (unpack_delta(sc.data, sc.bit_width, r).wrapping_add(sc.base_i32 as u32)) as i32;
        items.push(V32TopKItem {
            key: v,
            pad: 0,
            row_id: r as u64,
        });
    }
    items.sort_by(|a, b| b.key.cmp(&a.key).then_with(|| a.row_id.cmp(&b.row_id)));
    let take = items.len().min(k);
    unsafe {
        *out_count_ptr = take;
    }
    if take > out_cap {
        return OURO_V32_ERR_INVALID_ARG;
    }
    if !out_items_ptr.is_null() {
        for (i, item) in items.into_iter().take(take).enumerate() {
            unsafe {
                *out_items_ptr.add(i) = item;
            }
        }
    }
    OURO_V32_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_row_size_and_plan_hash() {
        assert_eq!(core::mem::size_of::<V32GroupRow>(), 32);
        let p = V32GroupByPlan::default();
        assert_eq!(ouro_v32_verify_gb_plan(&p), OURO_V32_ERR_BAD_PLAN_HASH);
    }

    #[test]
    fn test_num_pred_bounds_i32_extremes() {
        let col = V32ColI32 {
            data: core::ptr::null_mut(),
            null_bitmap: core::ptr::null_mut(),
            zone_maps: core::ptr::null_mut(),
            num_rows: 2,
            num_blocks: 1,
            data_bytes: 0,
            null_bytes: 0,
            base_i32: i32::MIN,
            col_min_i32: i32::MIN,
            col_max_i32: i32::MAX,
            bit_width: 32,
            has_any_null: 0,
            pad: [0; 2],
        };
        let np = V32NumPred {
            op: OURO_V32_NUM_EQ,
            pad: [0; 3],
            lo: 0,
            hi: 0,
        };
        let (mut lo, mut hi, mut cl, mut ch, mut ne, mut af, mut at) = (0, 0, 0, 0, 0, 0, 0);
        assert_eq!(
            lower_num_pred(&np, &col, &mut lo, &mut hi, &mut cl, &mut ch, &mut ne, &mut af, &mut at),
            OURO_V32_OK
        );
        assert_eq!(lo, 0x8000_0000);
        assert_eq!(hi, 0x8000_0000);
        assert_eq!(af, 0);
    }
}
