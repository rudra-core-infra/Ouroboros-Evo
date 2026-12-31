//! Ouroboros-Evo v2.0 (Experiment 3 — Radix-Partitioned AVX-512F Hash Join)
//! Live Adaptive Planner, FNV-1a Plan Sealer/Verifier, Zone-Map Soundness Gate & Exact Oracle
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
pub const OURO_HJ_SAMPLE_ROWS: usize = 65536;
pub const OURO_HJ_DATE_LO: i32 = 19950901;
pub const OURO_HJ_DATE_HI: i32 = 19951001;
pub const OURO_HJ_L3_DIRECT_LIMIT: u32 = 262144;
pub const OURO_HJ_DEFAULT_MULT: u32 = 0x9E37_79B1;
pub const OURO_HJ_PLAN_MAGIC: u64 = 0x484A_5F4F_5552_4F32;

pub const OURO_HJ_ZM_MIXED: u32 = 0;
pub const OURO_HJ_ZM_ALL_PASS: u32 = 1;
pub const OURO_HJ_ZM_ALL_SKIP: u32 = 2;

pub const OURO_HJ_STRAT_DIRECT: u8 = 0;
pub const OURO_HJ_STRAT_RADIX: u8 = 1;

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
    pub date_lo: i32,
    pub date_hi: i32,
    pub hash_mult: u32,
    pub radix_bits: u32,
    pub strategy: u8,
    pub enable_zone_map: u8,
    pub enable_fast_skip: u8,
    pub reserved_u8: u8,
    pub build_rows: u32,
    pub sampled_pass_rate: f64,
    pub sampled_transition_rate: f64,
    pub sample_count: u64,
    pub reserved: [u64; 8],
}

const _: () = assert!(size_of::<HJZoneMap>() == 16);
const _: () = assert!(size_of::<HJProbeBatch>() == 64);
const _: () = assert!(size_of::<HJResult>() == 64);
const _: () = assert!(size_of::<HJPlan>() == 128);
const _: () = assert!(offset_of!(HJPlan, date_lo) == 16);
const _: () = assert!(offset_of!(HJPlan, hash_mult) == 24);
const _: () = assert!(offset_of!(HJPlan, radix_bits) == 28);
const _: () = assert!(offset_of!(HJPlan, sampled_pass_rate) == 40);

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

// 64-bit FNV-1a plan seal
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
    h = fnv_u64(h, plan.date_lo as u32 as u64);
    h = fnv_u64(h, plan.date_hi as u32 as u64);
    h = fnv_u64(h, plan.hash_mult as u64);
    h = fnv_u64(h, plan.radix_bits as u64);
    h = fnv_u64(h, plan.strategy as u64);
    h = fnv_u64(h, plan.enable_zone_map as u64);
    h = fnv_u64(h, plan.enable_fast_skip as u64);
    h = fnv_u64(h, plan.build_rows as u64);
    h = fnv_u64(h, plan.sampled_pass_rate.to_bits());
    h = fnv_u64(h, plan.sampled_transition_rate.to_bits());
    h = fnv_u64(h, plan.sample_count);
    for r in plan.reserved.iter() {
        h = fnv_u64(h, *r);
    }
    h
}

fn choose_strategy(build_rows: u32) -> (u8, u32) {
    if build_rows <= OURO_HJ_L3_DIRECT_LIMIT {
        (OURO_HJ_STRAT_DIRECT, 0)
    } else if build_rows <= 1_500_000 {
        // 64 partitions: 1M * 2 * 8B = 16MB -> 256 KB per partition (fits in 1MB Zen 4 L2!)
        (OURO_HJ_STRAT_RADIX, 6)
    } else {
        // 256 partitions: 4M * 2 * 8B = 64MB -> 256 KB per partition (fits in 1MB Zen 4 L2!)
        (OURO_HJ_STRAT_RADIX, 8)
    }
}

fn seal_plan(plan: &mut HJPlan) {
    plan.magic = OURO_HJ_PLAN_MAGIC;
    plan.reserved_u8 = 0;
    plan.reserved = [0u64; 8];
    plan.plan_hash = compute_plan_hash(plan);
}

#[no_mangle]
pub extern "C" fn ouro_hj_default_plan(
    build_rows: u32,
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
    let (strategy, radix_bits) = choose_strategy(build_rows);
    let mut plan = HJPlan {
        magic: OURO_HJ_PLAN_MAGIC,
        plan_hash: 0,
        date_lo,
        date_hi,
        hash_mult: OURO_HJ_DEFAULT_MULT,
        radix_bits,
        strategy,
        enable_zone_map: if enable_zone_map != 0 { 1 } else { 0 },
        enable_fast_skip: 1,
        reserved_u8: 0,
        build_rows,
        sampled_pass_rate: 1.0,
        sampled_transition_rate: 0.0,
        sample_count: 0,
        reserved: [0u64; 8],
    };
    seal_plan(&mut plan);
    unsafe {
        *out_plan = plan;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_hj_plan(
    sample: *const HJProbeBatch,
    build_rows: u32,
    date_lo: i32,
    date_hi: i32,
    enable_zone_map: u8,
    out_plan: *mut HJPlan,
) -> i32 {
    if sample.is_null() || out_plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if !is_aligned_64(sample) || ((out_plan as usize) & (align_of::<HJPlan>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let b = unsafe { &*sample };
    if b.len == 0 || b.l_shipdate.is_null() {
        return ouro_hj_default_plan(build_rows, date_lo, date_hi, enable_zone_map, out_plan);
    }

    let n = b.len;
    let take = n.min(OURO_HJ_SAMPLE_ROWS);
    let stride = (n / take).max(1);
    let dates = unsafe { slice::from_raw_parts(b.l_shipdate, n) };

    let mut passed: u64 = 0;
    let mut trans: u64 = 0;
    let mut sampled: u64 = 0;
    let mut prev: Option<bool> = None;

    let mut i = 0usize;
    while i < n && sampled < (OURO_HJ_SAMPLE_ROWS as u64) {
        let p = dates[i] >= date_lo && dates[i] < date_hi;
        if p {
            passed += 1;
        }
        if let Some(pp) = prev {
            if pp != p {
                trans += 1;
            }
        }
        prev = Some(p);
        sampled += 1;
        i = i.saturating_add(stride);
    }

    let pass_rate = if sampled > 0 {
        (passed as f64) / (sampled as f64)
    } else {
        1.0
    };
    let trans_rate = if sampled > 1 {
        (trans as f64) / ((sampled - 1) as f64)
    } else {
        0.0
    };
    let (strategy, radix_bits) = choose_strategy(build_rows);
    let fast_skip: u8 = if pass_rate < 0.25 || (trans_rate < 0.02 && pass_rate < 0.90) {
        1
    } else {
        0
    };

    let mut plan = HJPlan {
        magic: OURO_HJ_PLAN_MAGIC,
        plan_hash: 0,
        date_lo,
        date_hi,
        hash_mult: OURO_HJ_DEFAULT_MULT,
        radix_bits,
        strategy,
        enable_zone_map: if enable_zone_map != 0 { 1 } else { 0 },
        enable_fast_skip: fast_skip,
        reserved_u8: 0,
        build_rows,
        sampled_pass_rate: pass_rate,
        sampled_transition_rate: trans_rate,
        sample_count: sampled,
        reserved: [0u64; 8],
    };
    seal_plan(&mut plan);
    unsafe {
        *out_plan = plan;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_hj_verify_plan(plan: *const HJPlan) -> i32 {
    if plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if !is_aligned_64(plan) {
        return OURO_ERR_MISALIGNED;
    }
    let p = unsafe { &*plan };
    if p.magic != OURO_HJ_PLAN_MAGIC {
        return OURO_ERR_INVALID_PLAN;
    }
    if (p.hash_mult & 1) == 0 || p.radix_bits > 8 {
        return OURO_ERR_INVALID_PLAN;
    }
    if p.strategy > 1 || p.enable_zone_map > 1 || p.enable_fast_skip > 1 {
        return OURO_ERR_INVALID_PLAN;
    }
    if p.sampled_pass_rate.is_nan()
        || p.sampled_transition_rate.is_nan()
        || p.sampled_pass_rate < 0.0
        || p.sampled_pass_rate > 1.0
        || p.sampled_transition_rate < 0.0
        || p.sampled_transition_rate > 1.0
    {
        return OURO_ERR_INVALID_PLAN;
    }
    if compute_plan_hash(p) != p.plan_hash {
        return OURO_ERR_UNVERIFIED;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_hj_oracle(
    p_partkey: *const i32,
    p_promo: *const u8,
    build_len: usize,
    probe: *const HJProbeBatch,
    date_lo: i32,
    date_hi: i32,
    apply_date_filter: u8,
    out_result: *mut HJResult,
) -> i32 {
    if probe.is_null() || out_result.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if build_len > 0 && (p_partkey.is_null() || p_promo.is_null()) {
        return OURO_ERR_NULL_PTR;
    }
    if !is_aligned_64(probe) || ((out_result as usize) & (align_of::<HJResult>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let pb = unsafe { &*probe };
    let mut res = HJResult::default();
    if pb.len == 0 || build_len == 0 {
        unsafe {
            *out_result = res;
        }
        return OURO_OK;
    }
    if pb.l_partkey.is_null()
        || pb.l_extendedprice.is_null()
        || pb.l_discount.is_null()
        || (apply_date_filter != 0 && pb.l_shipdate.is_null())
    {
        return OURO_ERR_NULL_PTR;
    }

    let bkeys = unsafe { slice::from_raw_parts(p_partkey, build_len) };
    let bpromo = unsafe { slice::from_raw_parts(p_promo, build_len) };
    let mut map: HashMap<i32, u8> = HashMap::with_capacity(build_len);
    for i in 0..build_len {
        map.insert(bkeys[i], bpromo[i]);
    }

    let n = pb.len;
    let pkeys = unsafe { slice::from_raw_parts(pb.l_partkey, n) };
    let prices = unsafe { slice::from_raw_parts(pb.l_extendedprice, n) };
    let discs = unsafe { slice::from_raw_parts(pb.l_discount, n) };
    let dates_opt = if apply_date_filter != 0 {
        Some(unsafe { slice::from_raw_parts(pb.l_shipdate, n) })
    } else {
        None
    };

    for i in 0..n {
        if let Some(dates) = dates_opt {
            if dates[i] < date_lo || dates[i] >= date_hi {
                continue;
            }
        }
        if let Some(&promo) = map.get(&pkeys[i]) {
            let rev = (prices[i] as i64).wrapping_mul(100i64 - (discs[i] as i64));
            res.total_rev = res.total_rev.wrapping_add(rev);
            if promo == 1 {
                res.promo_rev = res.promo_rev.wrapping_add(rev);
            }
            res.matched_rows = res.matched_rows.wrapping_add(1);
        }
    }

    unsafe {
        *out_result = res;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_hj_verify_zonemap_soundness(
    l_shipdate: *const i32,
    len: usize,
    maps: *const HJZoneMap,
    num_maps: usize,
    date_lo: i32,
    date_hi: i32,
) -> i32 {
    if len == 0 {
        return OURO_OK;
    }
    if l_shipdate.is_null() || maps.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    let exp = (len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    if num_maps != exp {
        return OURO_ERR_INVALID_PLAN;
    }
    let dates = unsafe { slice::from_raw_parts(l_shipdate, len) };
    let zms = unsafe { slice::from_raw_parts(maps, num_maps) };
    for (m, zm) in zms.iter().enumerate() {
        let start = m * OURO_MORSEL_ROWS;
        let end = (start + OURO_MORSEL_ROWS).min(len);
        if zm.row_count as usize != end - start {
            return OURO_ERR_UNVERIFIED;
        }
        let mut mn = dates[start];
        let mut mx = dates[start];
        for &d in &dates[start + 1..end] {
            if d < mn {
                mn = d;
            }
            if d > mx {
                mx = d;
            }
        }
        if zm.min_date > mn || zm.max_date < mx {
            return OURO_ERR_UNVERIFIED;
        }
        if zm.flags == OURO_HJ_ZM_ALL_PASS && (mn < date_lo || mx >= date_hi) {
            return OURO_ERR_UNVERIFIED;
        }
        if zm.flags == OURO_HJ_ZM_ALL_SKIP && !(mx < date_lo || mn >= date_hi) {
            return OURO_ERR_UNVERIFIED;
        }
    }
    OURO_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_adaptive_and_tamper() {
        let mut p = HJPlan::default();
        assert_eq!(ouro_hj_default_plan(100_000, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &mut p), OURO_OK);
        assert_eq!(p.strategy, OURO_HJ_STRAT_DIRECT);
        assert_eq!(p.radix_bits, 0);
        assert_eq!(ouro_hj_verify_plan(&p), OURO_OK);

        assert_eq!(ouro_hj_default_plan(4_000_000, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &mut p), OURO_OK);
        assert_eq!(p.strategy, OURO_HJ_STRAT_RADIX);
        assert_eq!(p.radix_bits, 8);
        assert_eq!(ouro_hj_verify_plan(&p), OURO_OK);

        p.radix_bits = 6;
        assert_eq!(ouro_hj_verify_plan(&p), OURO_ERR_UNVERIFIED);
    }

    #[test]
    fn test_oracle_exact_q14() {
        let bkeys = [10i32, 20, 30];
        let bpromo = [1u8, 0, 1];
        let pkeys = [10i32, 20, 99, 30, 10];
        let dates = [19950901i32, 19950915, 19950910, 19951001, 19950831];
        let prices = [1000i32, 2000, 3000, 4000, 5000];
        let discs = [5i32, 10, 0, 0, 0];
        let probe = HJProbeBatch {
            l_partkey: pkeys.as_ptr(),
            l_shipdate: dates.as_ptr(),
            l_extendedprice: prices.as_ptr(),
            l_discount: discs.as_ptr(),
            len: pkeys.len(),
            reserved: [0; 3],
        };
        let mut res = HJResult::default();
        assert_eq!(ouro_hj_oracle(bkeys.as_ptr(), bpromo.as_ptr(), bkeys.len(), &probe, OURO_HJ_DATE_LO, OURO_HJ_DATE_HI, 1, &mut res), OURO_OK);
        assert_eq!(res.matched_rows, 2);
        assert_eq!(res.promo_rev, 95_000);
        assert_eq!(res.total_rev, 95_000 + 180_000);
    }
}
