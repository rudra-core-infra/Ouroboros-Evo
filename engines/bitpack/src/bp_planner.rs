//! Ouroboros-Evo v2.4 — Rust Live Bit-Pack Planner, FNV-1a Plan Sealer & Exact Scalar Oracles
//! rustc 1.93.1 (--edition=2021 -C panic=abort -D warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

mod supervisor;
pub use supervisor::{ouro_v24_supervisor_entry, OuroFiberCtx, OuroV24SupCtrl, OuroV24YieldFn};

use core::slice;

pub const OURO_OK: i32 = 0;
pub const OURO_ERR_INVALID_ARG: i32 = -1;
pub const OURO_ERR_BAD_PLAN_HASH: i32 = -7;

pub const OURO_Q1_NUM_GROUPS: usize = 6;
pub const OURO_Q1_MODE_FAST_BLOCK: u8 = 0;
pub const OURO_Q1_MODE_SAFE_SCALAR: u8 = 1;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline(always)]
fn fnv_u8(mut h: u64, v: u8) -> u64 {
    h ^= v as u64;
    h.wrapping_mul(FNV_PRIME)
}

#[inline(always)]
fn fnv_i32(mut h: u64, v: i32) -> u64 {
    for b in v.to_le_bytes() {
        h = fnv_u8(h, b);
    }
    h
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct BPColMeta {
    pub base_i32: i32,
    pub bit_width: u8,
    pub pad: [u8; 3],
    pub min_val: i32,
    pub max_val: i32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BPQ6Params {
    pub date_lo: i32,
    pub date_hi: i32,
    pub disc_lo: i32,
    pub disc_hi: i32,
    pub qty_hi: i32,
    pub fast_skip: u8,
    pub enable_zm: u8,
    pub pad: [u8; 42],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BPQ1Params {
    pub date_hi_incl: i32,
    pub enable_zm: u8,
    pub pad: [u8; 59],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default, Debug)]
pub struct BPQ6Plan {
    pub cols: [BPColMeta; 4],
    pub date_lo: i32,
    pub date_hi: i32,
    pub disc_lo: i32,
    pub disc_hi: i32,
    pub qty_hi: i32,
    pub fast_skip: u8,
    pub date_always_pass: u8,
    pub always_empty: u8,
    pub pad0: u8,
    pub plan_hash: u64,
    pub pad1: [u8; 32],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default, Debug)]
pub struct BPQ1Plan {
    pub cols: [BPColMeta; 6],
    pub date_hi_incl: i32,
    pub date_always_pass: u8,
    pub always_empty: u8,
    pub safe_mode: u8,
    pub pad0: u8,
    pub plan_hash: u64,
    pub pad1: [u8; 16],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Q6Result {
    pub revenue: i64,
    pub matched_rows: u64,
    pub fast_skip_vecs: u64,
    pub zm_skipped_blocks: u64,
    pub pad: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Q1Int128 {
    pub lo: u64,
    pub hi: i64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q1Result {
    pub sum_qty: [i64; OURO_Q1_NUM_GROUPS],
    pub sum_base_price: [i64; OURO_Q1_NUM_GROUPS],
    pub sum_disc_price: [i64; OURO_Q1_NUM_GROUPS],
    pub sum_charge: [Q1Int128; OURO_Q1_NUM_GROUPS],
    pub count: [u64; OURO_Q1_NUM_GROUPS],
    pub fast_skip_vecs: u64,
    pub zm_skipped_blocks: u64,
    pub pad: [u8; 48],
}


impl Default for BPQ6Params {
    fn default() -> Self {
        Self { date_lo: 0, date_hi: 0, disc_lo: 0, disc_hi: 0, qty_hi: 0, fast_skip: 0, enable_zm: 0, pad: [0; 42] }
    }
}
impl Default for BPQ1Params {
    fn default() -> Self {
        Self { date_hi_incl: 0, enable_zm: 0, pad: [0; 59] }
    }
}
impl Default for Q1Result {
    fn default() -> Self {
        Self {
            sum_qty: [0; OURO_Q1_NUM_GROUPS],
            sum_base_price: [0; OURO_Q1_NUM_GROUPS],
            sum_disc_price: [0; OURO_Q1_NUM_GROUPS],
            sum_charge: [Q1Int128::default(); OURO_Q1_NUM_GROUPS],
            count: [0; OURO_Q1_NUM_GROUPS],
            fast_skip_vecs: 0,
            zm_skipped_blocks: 0,
            pad: [0; 48],
        }
    }
}

const _: () = assert!(core::mem::size_of::<Q1Int128>() == 16);

fn minimal_bit_width(min_val: i32, max_val: i32) -> u8 {
    let span: u32 = (max_val as i64 - min_val as i64) as u32;
    if span == 0 {
        return 1;
    }
    (32 - span.leading_zeros()) as u8
}

fn analyze_col(data: &[i32]) -> BPColMeta {
    if data.is_empty() {
        return BPColMeta {
            base_i32: 0,
            bit_width: 1,
            pad: [0; 3],
            min_val: 0,
            max_val: 0,
        };
    }
    let mut mn = data[0];
    let mut mx = data[0];
    for &v in &data[1..] {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let span = (mx as i64) - (mn as i64);
    let bw = if span < 0 || span > (u32::MAX as i64) {
        32u8
    } else {
        minimal_bit_width(mn, mx)
    };
    BPColMeta {
        base_i32: mn,
        bit_width: bw,
        pad: [0; 3],
        min_val: mn,
        max_val: mx,
    }
}

fn hash_q6_plan(p: &BPQ6Plan) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u8(h, 0x64); // domain tag v2.4 Q6
    for c in &p.cols {
        h = fnv_i32(h, c.base_i32);
        h = fnv_u8(h, c.bit_width);
        h = fnv_i32(h, c.min_val);
        h = fnv_i32(h, c.max_val);
    }
    h = fnv_i32(h, p.date_lo);
    h = fnv_i32(h, p.date_hi);
    h = fnv_i32(h, p.disc_lo);
    h = fnv_i32(h, p.disc_hi);
    h = fnv_i32(h, p.qty_hi);
    h = fnv_u8(h, p.fast_skip);
    h = fnv_u8(h, p.date_always_pass);
    h = fnv_u8(h, p.always_empty);
    h
}

fn hash_q1_plan(p: &BPQ1Plan) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u8(h, 0x14); // domain tag v2.4 Q1
    for c in &p.cols {
        h = fnv_i32(h, c.base_i32);
        h = fnv_u8(h, c.bit_width);
        h = fnv_i32(h, c.min_val);
        h = fnv_i32(h, c.max_val);
    }
    h = fnv_i32(h, p.date_hi_incl);
    h = fnv_u8(h, p.date_always_pass);
    h = fnv_u8(h, p.always_empty);
    h = fnv_u8(h, p.safe_mode);
    h
}

#[no_mangle]
pub extern "C" fn ouro_bp_plan_q6_from_meta(
    cols_ptr: *const BPColMeta,
    params_ptr: *const BPQ6Params,
    out_ptr: *mut BPQ6Plan,
) -> i32 {
    if cols_ptr.is_null() || params_ptr.is_null() || out_ptr.is_null() {
        return OURO_ERR_INVALID_ARG;
    }
    let cols = unsafe { *(cols_ptr as *const [BPColMeta; 4]) };
    let params = unsafe { &*params_ptr };
    for c in &cols {
        if c.bit_width == 0 || c.bit_width > 32 {
            return OURO_ERR_INVALID_ARG;
        }
    }
    let date_always_pass = (cols[0].min_val >= params.date_lo && cols[0].max_val < params.date_hi) as u8;
    let always_empty = (cols[0].max_val < params.date_lo
        || cols[0].min_val >= params.date_hi
        || cols[1].max_val < params.disc_lo
        || cols[1].min_val > params.disc_hi
        || cols[2].min_val >= params.qty_hi
        || params.date_lo >= params.date_hi
        || params.disc_lo > params.disc_hi) as u8;

    let mut plan = BPQ6Plan {
        cols,
        date_lo: params.date_lo,
        date_hi: params.date_hi,
        disc_lo: params.disc_lo,
        disc_hi: params.disc_hi,
        qty_hi: params.qty_hi,
        fast_skip: params.fast_skip,
        date_always_pass,
        always_empty,
        pad0: 0,
        plan_hash: 0,
        pad1: [0; 32],
    };
    plan.plan_hash = hash_q6_plan(&plan);
    unsafe { *out_ptr = plan; }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_bp_plan_q6(
    dates_ptr: *const i32,
    discs_ptr: *const i32,
    qtys_ptr: *const i32,
    prices_ptr: *const i32,
    len: usize,
    params_ptr: *const BPQ6Params,
    out_ptr: *mut BPQ6Plan,
) -> i32 {
    if params_ptr.is_null() || out_ptr.is_null() {
        return OURO_ERR_INVALID_ARG;
    }
    if len > 0 && (dates_ptr.is_null() || discs_ptr.is_null() || qtys_ptr.is_null() || prices_ptr.is_null()) {
        return OURO_ERR_INVALID_ARG;
    }
    let cols = if len == 0 {
        [BPColMeta { base_i32: 0, bit_width: 1, pad: [0; 3], min_val: 0, max_val: 0 }; 4]
    } else {
        let d = unsafe { slice::from_raw_parts(dates_ptr, len) };
        let c = unsafe { slice::from_raw_parts(discs_ptr, len) };
        let q = unsafe { slice::from_raw_parts(qtys_ptr, len) };
        let p = unsafe { slice::from_raw_parts(prices_ptr, len) };
        [analyze_col(d), analyze_col(c), analyze_col(q), analyze_col(p)]
    };
    ouro_bp_plan_q6_from_meta(cols.as_ptr(), params_ptr, out_ptr)
}

#[no_mangle]
pub extern "C" fn ouro_bp_verify_q6_plan(plan_ptr: *const BPQ6Plan) -> i32 {
    if plan_ptr.is_null() {
        return OURO_ERR_INVALID_ARG;
    }
    let p = unsafe { &*plan_ptr };
    if p.plan_hash != hash_q6_plan(p) {
        return OURO_ERR_BAD_PLAN_HASH;
    }
    OURO_OK
}

fn compute_q1_safe_mode(cols: &[BPColMeta; 6]) -> u8 {
    // vpmulld computes (100 - disc) * (100 + tax) in 32-bit signed arithmetic
    // and each 64-bit lane accumulates up to 64 rows inside a 512-row mini-block.
    let d_max = (100i128 - cols[3].min_val as i128).abs().max((100i128 - cols[3].max_val as i128).abs());
    let t_max = (100i128 + cols[4].min_val as i128).abs().max((100i128 + cols[4].max_val as i128).abs());
    let p_max = (cols[2].min_val as i128).abs().max((cols[2].max_val as i128).abs());
    let q_max = (cols[1].min_val as i128).abs().max((cols[1].max_val as i128).abs());
    let factor_max = d_max * t_max;
    if factor_max > (i32::MAX as i128) || p_max > (i32::MAX as i128) || q_max > (i32::MAX as i128) {
        return OURO_Q1_MODE_SAFE_SCALAR;
    }
    let max_charge_row = p_max * factor_max;
    let max_disc_price_row = p_max * d_max;
    let max_sum_64_rows = (i64::MAX as i128) / 64;
    if max_charge_row > max_sum_64_rows || max_disc_price_row > max_sum_64_rows {
        return OURO_Q1_MODE_SAFE_SCALAR;
    }
    // Check gid range fits inside 0..5
    if cols[5].min_val < 0 || cols[5].max_val >= (OURO_Q1_NUM_GROUPS as i32) {
        return OURO_Q1_MODE_SAFE_SCALAR;
    }
    OURO_Q1_MODE_FAST_BLOCK
}

#[no_mangle]
pub extern "C" fn ouro_bp_plan_q1_from_meta(
    cols_ptr: *const BPColMeta,
    params_ptr: *const BPQ1Params,
    out_ptr: *mut BPQ1Plan,
) -> i32 {
    if cols_ptr.is_null() || params_ptr.is_null() || out_ptr.is_null() {
        return OURO_ERR_INVALID_ARG;
    }
    let cols = unsafe { *(cols_ptr as *const [BPColMeta; 6]) };
    let params = unsafe { &*params_ptr };
    for c in &cols {
        if c.bit_width == 0 || c.bit_width > 32 {
            return OURO_ERR_INVALID_ARG;
        }
    }
    let date_always_pass = (cols[0].max_val <= params.date_hi_incl) as u8;
    let always_empty = (cols[0].min_val > params.date_hi_incl) as u8;
    let safe_mode = compute_q1_safe_mode(&cols);

    let mut plan = BPQ1Plan {
        cols,
        date_hi_incl: params.date_hi_incl,
        date_always_pass,
        always_empty,
        safe_mode,
        pad0: 0,
        plan_hash: 0,
        pad1: [0; 16],
    };
    plan.plan_hash = hash_q1_plan(&plan);
    unsafe { *out_ptr = plan; }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_bp_plan_q1(
    dates_ptr: *const i32,
    qtys_ptr: *const i32,
    prices_ptr: *const i32,
    discs_ptr: *const i32,
    taxes_ptr: *const i32,
    gids_ptr: *const i32,
    len: usize,
    params_ptr: *const BPQ1Params,
    out_ptr: *mut BPQ1Plan,
) -> i32 {
    if params_ptr.is_null() || out_ptr.is_null() {
        return OURO_ERR_INVALID_ARG;
    }
    if len > 0
        && (dates_ptr.is_null()
            || qtys_ptr.is_null()
            || prices_ptr.is_null()
            || discs_ptr.is_null()
            || taxes_ptr.is_null()
            || gids_ptr.is_null())
    {
        return OURO_ERR_INVALID_ARG;
    }
    let cols = if len == 0 {
        [BPColMeta { base_i32: 0, bit_width: 1, pad: [0; 3], min_val: 0, max_val: 0 }; 6]
    } else {
        let d = unsafe { slice::from_raw_parts(dates_ptr, len) };
        let q = unsafe { slice::from_raw_parts(qtys_ptr, len) };
        let p = unsafe { slice::from_raw_parts(prices_ptr, len) };
        let c = unsafe { slice::from_raw_parts(discs_ptr, len) };
        let t = unsafe { slice::from_raw_parts(taxes_ptr, len) };
        let g = unsafe { slice::from_raw_parts(gids_ptr, len) };
        [
            analyze_col(d),
            analyze_col(q),
            analyze_col(p),
            analyze_col(c),
            analyze_col(t),
            analyze_col(g),
        ]
    };
    ouro_bp_plan_q1_from_meta(cols.as_ptr(), params_ptr, out_ptr)
}

#[no_mangle]
pub extern "C" fn ouro_bp_verify_q1_plan(plan_ptr: *const BPQ1Plan) -> i32 {
    if plan_ptr.is_null() {
        return OURO_ERR_INVALID_ARG;
    }
    let p = unsafe { &*plan_ptr };
    if p.plan_hash != hash_q1_plan(p) {
        return OURO_ERR_BAD_PLAN_HASH;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q6_oracle(
    dates_ptr: *const i32,
    discs_ptr: *const i32,
    qtys_ptr: *const i32,
    prices_ptr: *const i32,
    len: usize,
    params_ptr: *const BPQ6Params,
    out_ptr: *mut Q6Result,
) {
    if out_ptr.is_null() || params_ptr.is_null() {
        return;
    }
    let mut res = Q6Result::default();
    if len == 0 || dates_ptr.is_null() || discs_ptr.is_null() || qtys_ptr.is_null() || prices_ptr.is_null() {
        unsafe { *out_ptr = res; }
        return;
    }
    let dates = unsafe { slice::from_raw_parts(dates_ptr, len) };
    let discs = unsafe { slice::from_raw_parts(discs_ptr, len) };
    let qtys = unsafe { slice::from_raw_parts(qtys_ptr, len) };
    let prices = unsafe { slice::from_raw_parts(prices_ptr, len) };
    let p = unsafe { &*params_ptr };

    for i in 0..len {
        let d = dates[i];
        let disc = discs[i];
        let q = qtys[i];
        if d >= p.date_lo && d < p.date_hi && disc >= p.disc_lo && disc <= p.disc_hi && q < p.qty_hi {
            res.revenue = res.revenue.wrapping_add((prices[i] as i64).wrapping_mul(disc as i64));
            res.matched_rows += 1;
        }
    }
    unsafe { *out_ptr = res; }
}

#[no_mangle]
pub extern "C" fn ouro_q1_oracle(
    dates_ptr: *const i32,
    qtys_ptr: *const i32,
    prices_ptr: *const i32,
    discs_ptr: *const i32,
    taxes_ptr: *const i32,
    gids_ptr: *const i32,
    len: usize,
    params_ptr: *const BPQ1Params,
    out_ptr: *mut Q1Result,
) {
    if out_ptr.is_null() || params_ptr.is_null() {
        return;
    }
    let mut res = Q1Result::default();
    if len == 0
        || dates_ptr.is_null()
        || qtys_ptr.is_null()
        || prices_ptr.is_null()
        || discs_ptr.is_null()
        || taxes_ptr.is_null()
        || gids_ptr.is_null()
    {
        unsafe { *out_ptr = res; }
        return;
    }
    let dates = unsafe { slice::from_raw_parts(dates_ptr, len) };
    let qtys = unsafe { slice::from_raw_parts(qtys_ptr, len) };
    let prices = unsafe { slice::from_raw_parts(prices_ptr, len) };
    let discs = unsafe { slice::from_raw_parts(discs_ptr, len) };
    let taxes = unsafe { slice::from_raw_parts(taxes_ptr, len) };
    let gids = unsafe { slice::from_raw_parts(gids_ptr, len) };
    let p = unsafe { &*params_ptr };

    let mut charge_acc = [0i128; OURO_Q1_NUM_GROUPS];
    for i in 0..len {
        if dates[i] <= p.date_hi_incl {
            let g = gids[i] as usize;
            if g < OURO_Q1_NUM_GROUPS {
                let q = qtys[i] as i64;
                let pr = prices[i] as i64;
                let factor_d = 100i64 - (discs[i] as i64);
                let factor_t = 100i64 + (taxes[i] as i64);
                let dp = pr * factor_d;
                let ch = (pr as i128) * (factor_d as i128) * (factor_t as i128);
                res.sum_qty[g] += q;
                res.sum_base_price[g] += pr;
                res.sum_disc_price[g] += dp;
                charge_acc[g] += ch;
                res.count[g] += 1;
            }
        }
    }
    for g in 0..OURO_Q1_NUM_GROUPS {
        res.sum_charge[g] = Q1Int128 {
            lo: charge_acc[g] as u64,
            hi: (charge_acc[g] >> 64) as i64,
        };
    }
    unsafe { *out_ptr = res; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_widths_and_q6_seal() {
        assert_eq!(minimal_bit_width(19920101, 19922650), 12);
        assert_eq!(minimal_bit_width(0, 10), 4);
        assert_eq!(minimal_bit_width(1, 50), 6);
        assert_eq!(minimal_bit_width(90000, 1090000), 20);
        assert_eq!(minimal_bit_width(0, 5), 3);

        let dates = [19940101, 19940615, 19950101, 19931231];
        let discs = [5, 7, 6, 6];
        let qtys = [10, 23, 24, 15];
        let prices = [100_000, 200_000, 300_000, 400_000];
        let params = BPQ6Params {
            date_lo: 19940101,
            date_hi: 19950101,
            disc_lo: 5,
            disc_hi: 7,
            qty_hi: 24,
            fast_skip: 1,
            enable_zm: 0,
            pad: [0; 42],
        };
        let mut plan = BPQ6Plan::default();
        assert_eq!(
            ouro_bp_plan_q6(
                dates.as_ptr(),
                discs.as_ptr(),
                qtys.as_ptr(),
                prices.as_ptr(),
                dates.len(),
                &params,
                &mut plan
            ),
            OURO_OK
        );
        assert_eq!(ouro_bp_verify_q6_plan(&plan), OURO_OK);
        plan.qty_hi = 99;
        assert_eq!(ouro_bp_verify_q6_plan(&plan), OURO_ERR_BAD_PLAN_HASH);

        let mut out = Q6Result::default();
        ouro_q6_oracle(
            dates.as_ptr(),
            discs.as_ptr(),
            qtys.as_ptr(),
            prices.as_ptr(),
            dates.len(),
            &params,
            &mut out,
        );
        assert_eq!(out.matched_rows, 2);
        assert_eq!(out.revenue, 100_000 * 5 + 200_000 * 7);
    }

    #[test]
    fn test_q1_128bit_overflow_and_safe_mode() {
        let dates = [19980901, 19980902];
        let qtys = [10, 20];
        let prices = [1_000_000_000i32, 1_000_000_000i32];
        let discs = [0, 0];
        let taxes = [10, 10];
        let gids = [0, 0];
        let params = BPQ1Params {
            date_hi_incl: 19980902,
            enable_zm: 0,
            pad: [0; 59],
        };
        let mut plan = BPQ1Plan::default();
        assert_eq!(
            ouro_bp_plan_q1(
                dates.as_ptr(),
                qtys.as_ptr(),
                prices.as_ptr(),
                discs.as_ptr(),
                taxes.as_ptr(),
                gids.as_ptr(),
                dates.len(),
                &params,
                &mut plan
            ),
            OURO_OK
        );
        assert_eq!(ouro_bp_verify_q1_plan(&plan), OURO_OK);
        assert_eq!(plan.safe_mode, OURO_Q1_MODE_FAST_BLOCK);

        let mut out = Q1Result::default();
        ouro_q1_oracle(
            dates.as_ptr(),
            qtys.as_ptr(),
            prices.as_ptr(),
            discs.as_ptr(),
            taxes.as_ptr(),
            gids.as_ptr(),
            dates.len(),
            &params,
            &mut out,
        );
        assert_eq!(out.count[0], 2);
        let got: i128 = ((out.sum_charge[0].hi as i128) << 64) | (out.sum_charge[0].lo as i128);
        assert_eq!(got, 2i128 * 1_000_000_000i128 * 100i128 * 110i128);
    }
}
