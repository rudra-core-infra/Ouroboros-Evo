//! Ouroboros-Evo v2.3 Ecosystem Layer
//! Live Adaptive Planner (Dense Perfect-Hash / Direct OA / Radix OA),
//! FNV-1a Plan Sealer/Verifier, Zone-Map Soundness Gates & Exact Oracles
//! (Rust 1.93.1, --edition=2021, #![forbid(unsafe_op_in_unsafe_fn)], 0 warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

use core::mem::{align_of, offset_of, size_of};
use core::slice;
use std::collections::HashMap;

#[path = "supervisor.rs"]
pub mod supervisor;
pub use supervisor::*;

pub const OURO_MORSEL_ROWS: usize = 65536;
pub const OURO_HJ_L3_DIRECT_LIMIT: u32 = 262144;
pub const OURO_HJ_DENSE_MAX_SPAN: u64 = 2_097_152;
pub const OURO_HJ_DEFAULT_MULT: u32 = 0x9E37_79B1;
pub const OURO_HJ_PLAN_MAGIC: u64 = 0x484A_5F56_3233_5F33;

pub const HJ_MODE_DENSE_PERFECT: u8 = 0;
pub const HJ_MODE_DIRECT_OA: u8 = 1;
pub const HJ_MODE_RADIX_OA: u8 = 2;

pub const OURO_HJ_ZM_MIXED: u32 = 0;
pub const OURO_HJ_ZM_ALL_PASS: u32 = 1;
pub const OURO_HJ_ZM_ALL_SKIP: u32 = 2;

pub const OURO_OK: i32 = 0;
pub const OURO_ERR_NULL_PTR: i32 = 1;
pub const OURO_ERR_INVALID_PLAN: i32 = 2;
pub const OURO_ERR_MISALIGNED: i32 = 14;
pub const OURO_ERR_UNVERIFIED: i32 = 17;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HJZoneMap {
    pub min_date: i32,
    pub max_date: i32,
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
#[derive(Clone, Copy, Debug, Default)]
pub struct Q6Params {
    pub date_lo: i32,
    pub date_hi: i32,
    pub disc_lo: i32,
    pub disc_hi: i32,
    pub qty_hi: i32,
    pub enable_zone_map: u32,
    pub reserved: [u64; 5],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q6Result {
    pub revenue: i64,
    pub matched_rows: u64,
    pub morsels_all_pass: u64,
    pub morsels_filtered: u64,
    pub morsels_pruned: u64,
    pub fast_skip_vecs: u64,
    pub reserved: [u64; 2],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct HJProbeBatch {
    pub l_partkey: *const i32,
    pub l_shipdate: *const i32,
    pub l_extendedprice: *const i32,
    pub l_discount: *const i32,
    pub len: usize,
    pub reserved: [u64; 3],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HJResult {
    pub promo_rev: i64,
    pub total_rev: i64,
    pub matched_rows: u64,
    pub morsels_all_pass: u64,
    pub morsels_filtered: u64,
    pub morsels_pruned: u64,
    pub fast_skip_vecs: u64,
    pub collisions: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct HJPlan {
    pub magic: u64,
    pub plan_hash: u64,
    pub min_key: i32,
    pub max_key: i32,
    pub span: u32,
    pub build_rows: u32,
    pub date_lo: i32,
    pub date_hi: i32,
    pub hash_mult: u32,
    pub radix_bits: u32,
    pub mode: u8,
    pub enable_zone_map: u8,
    pub enable_fast_skip: u8,
    pub reserved_u8: u8,
    pub sampled_pass_rate: f64,
    pub reserved: [u64; 7],
}

const _: () = assert!(size_of::<HJZoneMap>() == 16);
const _: () = assert!(size_of::<Q6Batch>() == 64);
const _: () = assert!(size_of::<Q6Params>() == 64);
const _: () = assert!(size_of::<Q6Result>() == 64);
const _: () = assert!(size_of::<HJProbeBatch>() == 64);
const _: () = assert!(size_of::<HJResult>() == 64);
const _: () = assert!(size_of::<HJPlan>() == 128);
const _: () = assert!(offset_of!(HJPlan, min_key) == 16);
const _: () = assert!(offset_of!(HJPlan, mode) == 48);
const _: () = assert!(offset_of!(HJPlan, sampled_pass_rate) == 56);

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

#[inline(always)]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

pub fn compute_plan_hash(plan: &HJPlan) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    h = fnv_u64(h, plan.magic);
    h = fnv_u64(h, plan.min_key as u32 as u64);
    h = fnv_u64(h, plan.max_key as u32 as u64);
    h = fnv_u64(h, plan.span as u64);
    h = fnv_u64(h, plan.build_rows as u64);
    h = fnv_u64(h, plan.date_lo as u32 as u64);
    h = fnv_u64(h, plan.date_hi as u32 as u64);
    h = fnv_u64(h, plan.hash_mult as u64);
    h = fnv_u64(h, plan.radix_bits as u64);
    h = fnv_u64(h, plan.mode as u64);
    h = fnv_u64(h, plan.enable_zone_map as u64);
    h = fnv_u64(h, plan.enable_fast_skip as u64);
    h = fnv_u64(h, plan.sampled_pass_rate.to_bits());
    for r in plan.reserved.iter() {
        h = fnv_u64(h, *r);
    }
    h
}

fn seal_plan(plan: &mut HJPlan) {
    plan.magic = OURO_HJ_PLAN_MAGIC;
    plan.reserved_u8 = 0;
    plan.reserved = [0u64; 7];
    plan.plan_hash = compute_plan_hash(plan);
}

#[no_mangle]
pub extern "C" fn ouro_v23_plan_hj(
    p_partkey: *const i32,
    build_len: usize,
    date_lo: i32,
    date_hi: i32,
    enable_zone_map: u8,
    out_plan: *mut HJPlan,
) -> i32 {
    if out_plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if ((out_plan as usize) & (align_of::<HJPlan>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    if build_len > 0 && p_partkey.is_null() {
        return OURO_ERR_NULL_PTR;
    }

    let (min_key, max_key, span_u64): (i32, i32, u64) = if build_len == 0 {
        (0, 0, 0)
    } else {
        let keys = unsafe { slice::from_raw_parts(p_partkey, build_len) };
        let mut mn = keys[0];
        let mut mx = keys[0];
        for &k in &keys[1..] {
            if k < mn { mn = k; }
            if k > mx { mx = k; }
        }
        let s = (mx as i64 - mn as i64).saturating_add(1);
        (mn, mx, if s > 0 { s as u64 } else { u64::MAX })
    };

    let b64 = build_len as u64;
    let use_dense = build_len > 0
        && min_key >= 0
        && span_u64 <= b64.saturating_mul(2)
        && span_u64 <= OURO_HJ_DENSE_MAX_SPAN;

    let (mode, radix_bits, span_u32) = if use_dense {
        (HJ_MODE_DENSE_PERFECT, 0u32, span_u64 as u32)
    } else if build_len <= OURO_HJ_L3_DIRECT_LIMIT as usize {
        (HJ_MODE_DIRECT_OA, 0u32, 0u32)
    } else if build_len <= 1_500_000 {
        (HJ_MODE_RADIX_OA, 6u32, 0u32)
    } else {
        (HJ_MODE_RADIX_OA, 8u32, 0u32)
    };

    let mut plan = HJPlan {
        magic: OURO_HJ_PLAN_MAGIC,
        plan_hash: 0,
        min_key,
        max_key,
        span: span_u32,
        build_rows: build_len.min(u32::MAX as usize) as u32,
        date_lo,
        date_hi,
        hash_mult: OURO_HJ_DEFAULT_MULT,
        radix_bits,
        mode,
        enable_zone_map: if enable_zone_map != 0 { 1 } else { 0 },
        enable_fast_skip: 1,
        reserved_u8: 0,
        sampled_pass_rate: 1.0,
        reserved: [0u64; 7],
    };
    seal_plan(&mut plan);
    unsafe { *out_plan = plan; }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_v23_verify_plan(plan: *const HJPlan) -> i32 {
    if plan.is_null() { return OURO_ERR_NULL_PTR; }
    if !is_aligned_64(plan) { return OURO_ERR_MISALIGNED; }
    let p = unsafe { &*plan };
    if p.magic != OURO_HJ_PLAN_MAGIC { return OURO_ERR_INVALID_PLAN; }
    if p.mode > HJ_MODE_RADIX_OA || p.radix_bits > 8 || (p.hash_mult & 1) == 0 {
        return OURO_ERR_INVALID_PLAN;
    }
    if p.mode == HJ_MODE_DENSE_PERFECT
        && (p.min_key < 0 || (p.span as u64) > OURO_HJ_DENSE_MAX_SPAN)
    {
        return OURO_ERR_INVALID_PLAN;
    }
    if compute_plan_hash(p) != p.plan_hash { return OURO_ERR_UNVERIFIED; }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_v23_hj_oracle(
    p_partkey: *const i32,
    p_promo: *const u8,
    build_len: usize,
    probe: *const HJProbeBatch,
    date_lo: i32,
    date_hi: i32,
    apply_date_filter: u8,
    out_result: *mut HJResult,
) -> i32 {
    if probe.is_null() || out_result.is_null() { return OURO_ERR_NULL_PTR; }
    if build_len > 0 && (p_partkey.is_null() || p_promo.is_null()) { return OURO_ERR_NULL_PTR; }
    if !is_aligned_64(probe) || ((out_result as usize) & (align_of::<HJResult>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let pb = unsafe { &*probe };
    let mut res = HJResult::default();
    if pb.len == 0 || build_len == 0 {
        unsafe { *out_result = res; }
        return OURO_OK;
    }
    if pb.l_partkey.is_null() || pb.l_extendedprice.is_null() || pb.l_discount.is_null()
        || (apply_date_filter != 0 && pb.l_shipdate.is_null())
    {
        return OURO_ERR_NULL_PTR;
    }
    let bkeys = unsafe { slice::from_raw_parts(p_partkey, build_len) };
    let bpromo = unsafe { slice::from_raw_parts(p_promo, build_len) };
    let mut map: HashMap<i32, u8> = HashMap::with_capacity(build_len);
    for i in 0..build_len { map.insert(bkeys[i], bpromo[i]); }
    let n = pb.len;
    let pkeys = unsafe { slice::from_raw_parts(pb.l_partkey, n) };
    let prices = unsafe { slice::from_raw_parts(pb.l_extendedprice, n) };
    let discs = unsafe { slice::from_raw_parts(pb.l_discount, n) };
    let dates_opt = if apply_date_filter != 0 {
        Some(unsafe { slice::from_raw_parts(pb.l_shipdate, n) })
    } else { None };
    for i in 0..n {
        if let Some(dates) = dates_opt {
            if dates[i] < date_lo || dates[i] >= date_hi { continue; }
        }
        if let Some(&promo) = map.get(&pkeys[i]) {
            let rev = (prices[i] as i64).wrapping_mul(100i64 - (discs[i] as i64));
            res.total_rev = res.total_rev.wrapping_add(rev);
            if promo == 1 { res.promo_rev = res.promo_rev.wrapping_add(rev); }
            res.matched_rows = res.matched_rows.wrapping_add(1);
        }
    }
    unsafe { *out_result = res; }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_v23_q6_oracle(
    batch: *const Q6Batch,
    params: *const Q6Params,
    out_result: *mut Q6Result,
) -> i32 {
    if batch.is_null() || params.is_null() || out_result.is_null() { return OURO_ERR_NULL_PTR; }
    if !is_aligned_64(batch) || !is_aligned_64(params) || ((out_result as usize) & (align_of::<Q6Result>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let b = unsafe { &*batch };
    let p = unsafe { &*params };
    let mut res = Q6Result::default();
    if b.len == 0 {
        unsafe { *out_result = res; }
        return OURO_OK;
    }
    if b.l_shipdate.is_null() || b.l_discount.is_null() || b.l_quantity.is_null() || b.l_extendedprice.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    let dates = unsafe { slice::from_raw_parts(b.l_shipdate, b.len) };
    let discs = unsafe { slice::from_raw_parts(b.l_discount, b.len) };
    let qtys  = unsafe { slice::from_raw_parts(b.l_quantity, b.len) };
    let prices = unsafe { slice::from_raw_parts(b.l_extendedprice, b.len) };
    for i in 0..b.len {
        if dates[i] >= p.date_lo && dates[i] < p.date_hi
            && discs[i] >= p.disc_lo && discs[i] <= p.disc_hi
            && qtys[i] < p.qty_hi
        {
            res.revenue = res.revenue.wrapping_add((prices[i] as i64).wrapping_mul(discs[i] as i64));
            res.matched_rows = res.matched_rows.wrapping_add(1);
        }
    }
    unsafe { *out_result = res; }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_v23_verify_zonemap_soundness(
    dates_ptr: *const i32,
    len: usize,
    maps: *const HJZoneMap,
    num_maps: usize,
    date_lo: i32,
    date_hi: i32,
) -> i32 {
    if len == 0 { return OURO_OK; }
    if dates_ptr.is_null() || maps.is_null() { return OURO_ERR_NULL_PTR; }
    let exp = (len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    if num_maps != exp { return OURO_ERR_INVALID_PLAN; }
    let dates = unsafe { slice::from_raw_parts(dates_ptr, len) };
    let zms = unsafe { slice::from_raw_parts(maps, num_maps) };
    for (m, zm) in zms.iter().enumerate() {
        let start = m * OURO_MORSEL_ROWS;
        let end = (start + OURO_MORSEL_ROWS).min(len);
        if zm.row_count as usize != end - start { return OURO_ERR_UNVERIFIED; }
        let mut mn = dates[start];
        let mut mx = dates[start];
        for &d in &dates[start + 1..end] {
            if d < mn { mn = d; }
            if d > mx { mx = d; }
        }
        if zm.min_date > mn || zm.max_date < mx { return OURO_ERR_UNVERIFIED; }
        if zm.flags == OURO_HJ_ZM_ALL_PASS && (mn < date_lo || mx >= date_hi) { return OURO_ERR_UNVERIFIED; }
        if zm.flags == OURO_HJ_ZM_ALL_SKIP && !(mx < date_lo || mn >= date_hi) { return OURO_ERR_UNVERIFIED; }
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_v23_verify_topk_zonemap_soundness(
    keys_ptr: *const i32,
    len: usize,
    max_keys_ptr: *const i32,
    num_morsels: usize,
) -> i32 {
    if len == 0 { return OURO_OK; }
    if keys_ptr.is_null() || max_keys_ptr.is_null() { return OURO_ERR_NULL_PTR; }
    let exp = (len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    if num_morsels != exp { return OURO_ERR_INVALID_PLAN; }
    let keys = unsafe { slice::from_raw_parts(keys_ptr, len) };
    let max_keys = unsafe { slice::from_raw_parts(max_keys_ptr, num_morsels) };
    for (m, &reported) in max_keys.iter().enumerate() {
        let start = m * OURO_MORSEL_ROWS;
        let end = (start + OURO_MORSEL_ROWS).min(len);
        let mut mx = keys[start];
        for &k in &keys[start + 1..end] {
            if k > mx { mx = k; }
        }
        if reported < mx { return OURO_ERR_UNVERIFIED; }
    }
    OURO_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_direct_radix_selection() {
        let dense_keys: Vec<i32> = (1..=1000).collect();
        let mut p = HJPlan::default();
        assert_eq!(ouro_v23_plan_hj(dense_keys.as_ptr(), dense_keys.len(), 19950901, 19951001, 1, &mut p), OURO_OK);
        assert_eq!(p.mode, HJ_MODE_DENSE_PERFECT);
        assert_eq!(p.span, 1000);
        assert_eq!(ouro_v23_verify_plan(&p), OURO_OK);
        p.min_key = 2;
        assert_eq!(ouro_v23_verify_plan(&p), OURO_ERR_UNVERIFIED);

        let sparse_keys = [10i32, 100_000, 9_000_000];
        assert_eq!(ouro_v23_plan_hj(sparse_keys.as_ptr(), sparse_keys.len(), 19950901, 19951001, 1, &mut p), OURO_OK);
        assert_eq!(p.mode, HJ_MODE_DIRECT_OA);

        let huge_span: Vec<i32> = (1..=300_000).map(|i| i * 100).collect();
        assert_eq!(ouro_v23_plan_hj(huge_span.as_ptr(), huge_span.len(), 19950901, 19951001, 1, &mut p), OURO_OK);
        assert_eq!(p.mode, HJ_MODE_RADIX_OA);
        assert_eq!(p.radix_bits, 6);
    }

    #[test]
    fn test_q6_oracle_and_topk_zm_soundness() {
        let sd = [19940101i32, 19940601, 19950101, 19931231];
        let di = [5i32, 7, 6, 5];
        let qt = [20i32, 24, 10, 10];
        let pr = [1000i32, 2000, 3000, 4000];
        let batch = Q6Batch {
            l_shipdate: sd.as_ptr(), l_discount: di.as_ptr(),
            l_quantity: qt.as_ptr(), l_extendedprice: pr.as_ptr(),
            len: 4, reserved: [0; 3],
        };
        let params = Q6Params {
            date_lo: 19940101, date_hi: 19950101,
            disc_lo: 5, disc_hi: 7, qty_hi: 24,
            enable_zone_map: 1, reserved: [0; 5],
        };
        let mut res = Q6Result::default();
        assert_eq!(ouro_v23_q6_oracle(&batch, &params, &mut res), OURO_OK);
        assert_eq!(res.matched_rows, 1);
        assert_eq!(res.revenue, 5000);

        let keys = [1i32, 42, -5, 19];
        let max_k = [42i32];
        assert_eq!(ouro_v23_verify_topk_zonemap_soundness(keys.as_ptr(), keys.len(), max_k.as_ptr(), 1), OURO_OK);
        let bad_k = [41i32];
        assert_eq!(ouro_v23_verify_topk_zonemap_soundness(keys.as_ptr(), keys.len(), bad_k.as_ptr(), 1), OURO_ERR_UNVERIFIED);
    }
}
