//! Ouroboros-Evo v2.0 (Experiment 1 — TPC-H Q6)
//! Live Query Planner, Predicate Selectivity Optimizer, Plan Integrity Verifier & Exact Oracle
//! (Rust 1.93.1, --edition=2021, #![forbid(unsafe_op_in_unsafe_fn)], 0 warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

use core::mem::{align_of, offset_of, size_of};
use core::slice;

#[path = "supervisor.rs"]
pub mod supervisor;
pub use supervisor::*;

pub const OURO_MORSEL_ROWS: usize = 65536;
pub const OURO_Q6_SAMPLE_ROWS: usize = 65536;

pub const OURO_OK: i32 = 0;
pub const OURO_ERR_NULL_PTR: i32 = 1;
pub const OURO_ERR_INVALID_PLAN: i32 = 2;
pub const OURO_ERR_MISALIGNED: i32 = 14;
pub const OURO_ERR_UNVERIFIED: i32 = 17;

pub const OURO_PRED_DATE: u8 = 0;
pub const OURO_PRED_DISC: u8 = 1;
pub const OURO_PRED_QTY: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q6ZoneMap {
    pub min_date: i32,
    pub max_date: i32,
    pub min_disc: i32,
    pub max_disc: i32,
    pub min_qty: i32,
    pub max_qty: i32,
    pub row_count: u32,
    pub flags: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Q6Batch {
    pub l_shipdate: *const i32,
    pub l_discount: *const i32,
    pub l_quantity: *const i32,
    pub l_extendedprice: *const i32,
    pub len: usize,
    pub reserved: [u64; 3],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q6Result {
    pub revenue: i64,
    pub match_count: u64,
    pub skip_vecs: u64,
    pub total_vecs: u64,
    pub morsels_pruned: u64,
    pub morsels_scanned: u64,
    pub reserved: [u64; 2],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Q6Plan {
    pub date_lo: i32,
    pub date_hi: i32,
    pub disc_lo: i32,
    pub disc_hi: i32,
    pub qty_hi: i32,
    pub pred_order: [u8; 3],
    pub enable_fast_skip: u8,
    pub enable_zone_map: u8,
    pub pad: [u8; 3],
    pub sel_date_x10000: u32,
    pub sel_disc_x10000: u32,
    pub sel_qty_x10000: u32,
    pub verified: u32,
    pub reserved: u32,
    pub plan_hash: u64,
    pub reserved2: [u64; 9],
}

const _: () = assert!(size_of::<Q6ZoneMap>() == 32);
const _: () = assert!(offset_of!(Q6ZoneMap, row_count) == 24);
const _: () = assert!(size_of::<Q6Batch>() == 64);
const _: () = assert!(align_of::<Q6Batch>() == 64);
const _: () = assert!(offset_of!(Q6Batch, l_extendedprice) == 24);
const _: () = assert!(offset_of!(Q6Batch, len) == 32);
const _: () = assert!(size_of::<Q6Result>() == 64);
const _: () = assert!(align_of::<Q6Result>() == 64);
const _: () = assert!(offset_of!(Q6Result, skip_vecs) == 16);
const _: () = assert!(offset_of!(Q6Result, total_vecs) == 24);
const _: () = assert!(size_of::<Q6Plan>() == 128);
const _: () = assert!(align_of::<Q6Plan>() == 64);
const _: () = assert!(offset_of!(Q6Plan, pred_order) == 20);
const _: () = assert!(offset_of!(Q6Plan, plan_hash) == 48);

impl Default for Q6Plan {
    fn default() -> Self {
        Self {
            date_lo: 19940101,
            date_hi: 19950101,
            disc_lo: 5,
            disc_hi: 7,
            qty_hi: 24,
            pred_order: [OURO_PRED_DATE, OURO_PRED_DISC, OURO_PRED_QTY],
            enable_fast_skip: 1,
            enable_zone_map: 1,
            pad: [0; 3],
            sel_date_x10000: 0,
            sel_disc_x10000: 0,
            sel_qty_x10000: 0,
            verified: 0,
            reserved: 0,
            plan_hash: 0,
            reserved2: [0; 9],
        }
    }
}

#[inline(always)]
fn fnv_u8(mut h: u64, b: u8) -> u64 {
    h ^= b as u64;
    h.wrapping_mul(0x0000_0100_0000_01B3u64)
}

#[inline(always)]
fn fnv_u32(mut h: u64, v: u32) -> u64 {
    for b in v.to_le_bytes() {
        h = fnv_u8(h, b);
    }
    h
}

pub fn compute_q6_plan_hash(p: &Q6Plan) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv_u32(h, p.date_lo as u32);
    h = fnv_u32(h, p.date_hi as u32);
    h = fnv_u32(h, p.disc_lo as u32);
    h = fnv_u32(h, p.disc_hi as u32);
    h = fnv_u32(h, p.qty_hi as u32);
    h = fnv_u8(h, p.pred_order[0]);
    h = fnv_u8(h, p.pred_order[1]);
    h = fnv_u8(h, p.pred_order[2]);
    h = fnv_u8(h, p.enable_fast_skip);
    h = fnv_u8(h, p.enable_zone_map);
    h = fnv_u32(h, p.sel_date_x10000);
    h = fnv_u32(h, p.sel_disc_x10000);
    h = fnv_u32(h, p.sel_qty_x10000);
    h
}

pub fn is_valid_pred_order(order: [u8; 3]) -> bool {
    let mut seen = [false; 3];
    for &p in &order {
        if p >= 3 || seen[p as usize] {
            return false;
        }
        seen[p as usize] = true;
    }
    true
}

pub fn verify_q6_plan_inner(p: &Q6Plan) -> i32 {
    if p.verified != 1 {
        return OURO_ERR_UNVERIFIED;
    }
    if p.date_lo >= p.date_hi || p.disc_lo > p.disc_hi {
        return OURO_ERR_INVALID_PLAN;
    }
    if p.enable_fast_skip > 1 || p.enable_zone_map > 1 {
        return OURO_ERR_INVALID_PLAN;
    }
    if !is_valid_pred_order(p.pred_order) {
        return OURO_ERR_INVALID_PLAN;
    }
    if p.plan_hash != compute_q6_plan_hash(p) {
        return OURO_ERR_UNVERIFIED;
    }
    OURO_OK
}

/// Sorts predicates from MOST selective (lowest pass-rate) to LEAST selective.
/// Deterministic tie-breaking prefers DATE -> DISC -> QTY.
pub fn order_predicates_by_selectivity(sel_date: u32, sel_disc: u32, sel_qty: u32) -> [u8; 3] {
    let mut items = [
        (sel_date, OURO_PRED_DATE),
        (sel_disc, OURO_PRED_DISC),
        (sel_qty, OURO_PRED_QTY),
    ];
    // 3-element sorting network (stable on equal selectivity)
    if items[1].0 < items[0].0 || (items[1].0 == items[0].0 && items[1].1 < items[0].1) {
        items.swap(0, 1);
    }
    if items[2].0 < items[1].0 || (items[2].0 == items[1].0 && items[2].1 < items[1].1) {
        items.swap(1, 2);
    }
    if items[1].0 < items[0].0 || (items[1].0 == items[0].0 && items[1].1 < items[0].1) {
        items.swap(0, 1);
    }
    [items[0].1, items[1].1, items[2].1]
}

pub fn build_sealed_plan(
    date_lo: i32,
    date_hi: i32,
    disc_lo: i32,
    disc_hi: i32,
    qty_hi: i32,
    enable_fast_skip: u8,
    enable_zone_map: u8,
    sel_date_x10000: u32,
    sel_disc_x10000: u32,
    sel_qty_x10000: u32,
) -> Option<Q6Plan> {
    if date_lo >= date_hi || disc_lo > disc_hi || enable_fast_skip > 1 || enable_zone_map > 1 {
        return None;
    }
    let pred_order = order_predicates_by_selectivity(sel_date_x10000, sel_disc_x10000, sel_qty_x10000);
    let mut p = Q6Plan {
        date_lo,
        date_hi,
        disc_lo,
        disc_hi,
        qty_hi,
        pred_order,
        enable_fast_skip,
        enable_zone_map,
        pad: [0; 3],
        sel_date_x10000,
        sel_disc_x10000,
        sel_qty_x10000,
        verified: 1,
        reserved: 0,
        plan_hash: 0,
        reserved2: [0; 9],
    };
    p.plan_hash = compute_q6_plan_hash(&p);
    if verify_q6_plan_inner(&p) == OURO_OK { Some(p) } else { None }
}

pub fn morsel_can_skip_inner(map: &Q6ZoneMap, plan: &Q6Plan) -> bool {
    if map.row_count == 0 {
        return true;
    }
    if map.max_date < plan.date_lo || map.min_date >= plan.date_hi {
        return true;
    }
    if map.max_disc < plan.disc_lo || map.min_disc > plan.disc_hi {
        return true;
    }
    if map.min_qty >= plan.qty_hi {
        return true;
    }
    false
}

#[no_mangle]
pub extern "C" fn ouro_q6_default_plan(
    date_lo: i32,
    date_hi: i32,
    disc_lo: i32,
    disc_hi: i32,
    qty_hi: i32,
    enable_fast_skip: u8,
    enable_zone_map: u8,
    out_plan: *mut Q6Plan,
) -> i32 {
    if out_plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if (out_plan as usize) % align_of::<Q6Plan>() != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let Some(pl) = build_sealed_plan(
        date_lo,
        date_hi,
        disc_lo,
        disc_hi,
        qty_hi,
        enable_fast_skip,
        enable_zone_map,
        1428, // typical ~1/7 year selectivity
        2727, // typical ~3/11 discount selectivity
        4600, // typical ~23/50 quantity selectivity
    ) else {
        return OURO_ERR_INVALID_PLAN;
    };
    unsafe { *out_plan = pl };
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q6_profile_and_plan(
    sample: *const Q6Batch,
    date_lo: i32,
    date_hi: i32,
    disc_lo: i32,
    disc_hi: i32,
    qty_hi: i32,
    enable_fast_skip: u8,
    enable_zone_map: u8,
    out_plan: *mut Q6Plan,
) -> i32 {
    if sample.is_null() || out_plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if (sample as usize) % align_of::<Q6Batch>() != 0
        || (out_plan as usize) % align_of::<Q6Plan>() != 0
    {
        return OURO_ERR_MISALIGNED;
    }
    let b = unsafe { &*sample };
    if b.len == 0 {
        return ouro_q6_default_plan(
            date_lo,
            date_hi,
            disc_lo,
            disc_hi,
            qty_hi,
            enable_fast_skip,
            enable_zone_map,
            out_plan,
        );
    }
    if b.l_shipdate.is_null() || b.l_discount.is_null() || b.l_quantity.is_null() {
        return OURO_ERR_NULL_PTR;
    }

    // Stride-sample up to OURO_Q6_SAMPLE_ROWS evenly across the input batch so sorted
    // tables still yield realistic global selectivities rather than just row 0..64K.
    let target = b.len.min(OURO_Q6_SAMPLE_ROWS);
    let step = (b.len / target).max(1);
    let dates = unsafe { slice::from_raw_parts(b.l_shipdate, b.len) };
    let discs = unsafe { slice::from_raw_parts(b.l_discount, b.len) };
    let qtys = unsafe { slice::from_raw_parts(b.l_quantity, b.len) };

    let mut pass_date: u64 = 0;
    let mut pass_disc: u64 = 0;
    let mut pass_qty: u64 = 0;
    let mut seen: u64 = 0;

    let mut i = 0usize;
    while i < b.len && (seen as usize) < target {
        let d = dates[i];
        let c = discs[i];
        let q = qtys[i];
        if d >= date_lo && d < date_hi {
            pass_date += 1;
        }
        if c >= disc_lo && c <= disc_hi {
            pass_disc += 1;
        }
        if q < qty_hi {
            pass_qty += 1;
        }
        seen += 1;
        i += step;
    }

    let denom = seen.max(1);
    let sel_d = ((pass_date * 10000) / denom) as u32;
    let sel_c = ((pass_disc * 10000) / denom) as u32;
    let sel_q = ((pass_qty * 10000) / denom) as u32;

    // Adaptive Fast-Skip: only enable branched `kortestw; je skip` when the sample
    // is clustered/sorted (predictable branches) or ultra-sparse (< 0.5% pass rate).
    let mut transitions = 0usize;
    let mut prev_in = false;
    for k in 0..seen {
        let idx = ((k as usize) * step).min(b.len - 1);
        let d = unsafe { *b.l_shipdate.add(idx) };
        let cur_in = d >= date_lo && d < date_hi;
        if k > 0 && cur_in != prev_in {
            transitions += 1;
        }
        prev_in = cur_in;
    }
    let adaptive_skip = if enable_fast_skip == 1 && (transitions <= 16 || sel_d <= 50) {
        1u8
    } else {
        0u8
    };

    let Some(pl) = build_sealed_plan(
        date_lo,
        date_hi,
        disc_lo,
        disc_hi,
        qty_hi,
        adaptive_skip,
        enable_zone_map,
        sel_d,
        sel_c,
        sel_q,
    ) else {
        return OURO_ERR_INVALID_PLAN;
    };
    unsafe { *out_plan = pl };
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q6_verify_plan(plan: *const Q6Plan) -> i32 {
    if plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if (plan as usize) % align_of::<Q6Plan>() != 0 {
        return OURO_ERR_MISALIGNED;
    }
    verify_q6_plan_inner(unsafe { &*plan })
}

#[no_mangle]
pub extern "C" fn ouro_q6_oracle_eval(
    batch: *const Q6Batch,
    plan: *const Q6Plan,
    out_result: *mut Q6Result,
) -> i32 {
    if batch.is_null() || plan.is_null() || out_result.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if (batch as usize) % align_of::<Q6Batch>() != 0
        || (plan as usize) % align_of::<Q6Plan>() != 0
        || (out_result as usize) % align_of::<Q6Result>() != 0
    {
        return OURO_ERR_MISALIGNED;
    }
    let p = unsafe { &*plan };
    if verify_q6_plan_inner(p) != OURO_OK {
        return OURO_ERR_UNVERIFIED;
    }
    let b = unsafe { &*batch };
    if b.len == 0 {
        unsafe { *out_result = Q6Result::default() };
        return OURO_OK;
    }
    if b.l_shipdate.is_null()
        || b.l_discount.is_null()
        || b.l_quantity.is_null()
        || b.l_extendedprice.is_null()
    {
        return OURO_ERR_NULL_PTR;
    }

    let dates = unsafe { slice::from_raw_parts(b.l_shipdate, b.len) };
    let discs = unsafe { slice::from_raw_parts(b.l_discount, b.len) };
    let qtys = unsafe { slice::from_raw_parts(b.l_quantity, b.len) };
    let prices = unsafe { slice::from_raw_parts(b.l_extendedprice, b.len) };

    let mut rev: i64 = 0;
    let mut cnt: u64 = 0;
    for i in 0..b.len {
        let d = dates[i];
        let c = discs[i];
        let q = qtys[i];
        if d >= p.date_lo && d < p.date_hi && c >= p.disc_lo && c <= p.disc_hi && q < p.qty_hi {
            rev = rev.wrapping_add((prices[i] as i64).wrapping_mul(c as i64));
            cnt += 1;
        }
    }

    unsafe {
        *out_result = Q6Result {
            revenue: rev,
            match_count: cnt,
            skip_vecs: 0,
            total_vecs: ((b.len + 15) / 16) as u64,
            morsels_pruned: 0,
            morsels_scanned: 1,
            reserved: [0; 2],
        };
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q6_morsel_can_skip(map: *const Q6ZoneMap, plan: *const Q6Plan) -> i32 {
    if map.is_null() || plan.is_null() {
        return 0;
    }
    let m = unsafe { &*map };
    let p = unsafe { &*plan };
    if verify_q6_plan_inner(p) != OURO_OK {
        return 0;
    }
    if morsel_can_skip_inner(m, p) { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_predicates_lowest_pass_rate_first() {
        assert_eq!(
            order_predicates_by_selectivity(1400, 2700, 4600),
            [OURO_PRED_DATE, OURO_PRED_DISC, OURO_PRED_QTY]
        );
        assert_eq!(
            order_predicates_by_selectivity(8000, 200, 3500),
            [OURO_PRED_DISC, OURO_PRED_QTY, OURO_PRED_DATE]
        );
        assert_eq!(
            order_predicates_by_selectivity(5000, 4000, 100),
            [OURO_PRED_QTY, OURO_PRED_DISC, OURO_PRED_DATE]
        );
    }

    #[test]
    fn rejects_tampered_or_invalid_plan() {
        let mut p = build_sealed_plan(19940101, 19950101, 5, 7, 24, 1, 1, 1000, 2000, 4000).unwrap();
        assert_eq!(verify_q6_plan_inner(&p), OURO_OK);
        p.qty_hi = 25;
        assert_eq!(verify_q6_plan_inner(&p), OURO_ERR_UNVERIFIED);
        let bad_bounds = build_sealed_plan(19950101, 19940101, 5, 7, 24, 1, 1, 1000, 2000, 4000);
        assert!(bad_bounds.is_none());
    }

    #[test]
    fn oracle_handles_boundaries_and_64bit_revenue() {
        let dates = [19931231i32, 19940101, 19941231, 19950101];
        let discs = [5i32, 7, 5, 6];
        let qtys = [23i32, 23, 24, 10];
        let prices = [1_000_000_000i32, 2_000_000_000, 500_000_000, 500_000_000];
        let batch = Q6Batch {
            l_shipdate: dates.as_ptr(),
            l_discount: discs.as_ptr(),
            l_quantity: qtys.as_ptr(),
            l_extendedprice: prices.as_ptr(),
            len: 4,
            reserved: [0; 3],
        };
        let plan = build_sealed_plan(19940101, 19950101, 5, 7, 24, 1, 1, 5000, 10000, 7500).unwrap();
        let mut res = Q6Result::default();
        assert_eq!(ouro_q6_oracle_eval(&batch, &plan, &mut res), OURO_OK);
        assert_eq!(res.match_count, 1);
        assert_eq!(res.revenue, 14_000_000_000i64);
    }

    #[test]
    fn zonemap_pruning_soundness() {
        let plan = build_sealed_plan(19940101, 19950101, 5, 7, 24, 1, 1, 1000, 2000, 4000).unwrap();
        let skip_date = Q6ZoneMap { min_date: 19920101, max_date: 19931231, min_disc: 0, max_disc: 10, min_qty: 1, max_qty: 50, row_count: 65536, flags: 1 };
        let keep_edge = Q6ZoneMap { min_date: 19941231, max_date: 19960101, min_disc: 7, max_disc: 9, min_qty: 23, max_qty: 40, row_count: 65536, flags: 1 };
        let skip_excl = Q6ZoneMap { min_date: 19950101, max_date: 19951231, min_disc: 5, max_disc: 7, min_qty: 1, max_qty: 10, row_count: 65536, flags: 1 };
        let skip_qty  = Q6ZoneMap { min_date: 19940101, max_date: 19941231, min_disc: 5, max_disc: 7, min_qty: 24, max_qty: 50, row_count: 65536, flags: 1 };
        assert!(morsel_can_skip_inner(&skip_date, &plan));
        assert!(!morsel_can_skip_inner(&keep_edge, &plan));
        assert!(morsel_can_skip_inner(&skip_excl, &plan));
        assert!(morsel_can_skip_inner(&skip_qty, &plan));
    }
}
