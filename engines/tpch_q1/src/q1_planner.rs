//! Ouroboros-Evo v2.0 (Experiment 2 — TPC-H Q1)
//! Live Adaptive Planner, Plan Integrity Verifier, Zone-Map Soundness Gate & Exact i128 Oracle
//! (Rust 1.93.1, --edition=2021, #![forbid(unsafe_op_in_unsafe_fn)], 0 warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

use core::mem::{align_of, offset_of, size_of};
use core::slice;

#[path = "supervisor.rs"]
pub mod supervisor;
pub use supervisor::*;

pub const OURO_Q1_NUM_GROUPS: usize = 6;
pub const OURO_MORSEL_ROWS: usize = 65536;
pub const OURO_Q1_SAMPLE_ROWS: usize = 65536;
pub const OURO_Q1_SHIPDATE_HI: i32 = 19980902;
pub const OURO_Q1_PLAN_MAGIC: u64 = 0x5131_5F4F_5552_4F32;

pub const OURO_Q1_ZM_MIXED: u32 = 0;
pub const OURO_Q1_ZM_ALL_PASS: u32 = 1;
pub const OURO_Q1_ZM_ALL_SKIP: u32 = 2;

pub const OURO_OK: i32 = 0;
pub const OURO_ERR_NULL_PTR: i32 = 1;
pub const OURO_ERR_INVALID_PLAN: i32 = 2;
pub const OURO_ERR_MISALIGNED: i32 = 14;
pub const OURO_ERR_UNVERIFIED: i32 = 17;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q1ZoneMap {
    pub min_date: i32,
    pub max_date: i32,
    pub row_count: u32,
    pub flags: u32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct Q1Batch {
    pub l_shipdate: *const i32,
    pub l_returnflag: *const u8,
    pub l_linestatus: *const u8,
    pub l_quantity: *const i32,
    pub l_extendedprice: *const i32,
    pub l_discount: *const i32,
    pub l_tax: *const i32,
    pub len: usize,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q1GroupSlot {
    pub count_order: i64,
    pub sum_qty: i64,
    pub sum_base_price: i64,
    pub sum_disc_price: i64,
    pub sum_charge_lo: u64,
    pub sum_charge_hi: i64,
    pub pad0: u64,
    pub pad1: u64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q1Result {
    pub groups: [Q1GroupSlot; OURO_Q1_NUM_GROUPS],
    pub morsels_all_pass: u64,
    pub morsels_filtered: u64,
    pub morsels_pruned: u64,
    pub fast_skip_vecs: u64,
    pub total_vecs: u64,
    pub pad: [u64; 3],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q1Plan {
    pub magic: u64,
    pub plan_hash: u64,
    pub shipdate_hi: i32,
    pub enable_fast_skip: u8,
    pub enable_zone_map: u8,
    pub prefer_allpass_kernel: u8,
    pub adaptive_skip_decision: u8,
    pub sampled_pass_rate: f64,
    pub sampled_transition_rate: f64,
    pub sample_count: u64,
    pub reserved: [u64; 10],
}

const _: () = assert!(size_of::<Q1ZoneMap>() == 16);
const _: () = assert!(size_of::<Q1Batch>() == 64);
const _: () = assert!(size_of::<Q1GroupSlot>() == 64);
const _: () = assert!(offset_of!(Q1GroupSlot, sum_charge_lo) == 32);
const _: () = assert!(offset_of!(Q1GroupSlot, sum_charge_hi) == 40);
const _: () = assert!(size_of::<Q1Result>() == 448);
const _: () = assert!(size_of::<Q1Plan>() == 128);
const _: () = assert!(offset_of!(Q1Plan, shipdate_hi) == 16);
const _: () = assert!(offset_of!(Q1Plan, sampled_pass_rate) == 24);
const _: () = assert!(offset_of!(Q1Plan, sampled_transition_rate) == 32);

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn compute_plan_hash(plan: &Q1Plan) -> u64 {
    let mut h = OURO_Q1_PLAN_MAGIC;
    h = mix64(h ^ (plan.shipdate_hi as u32 as u64));
    h = mix64(h ^ ((plan.enable_fast_skip as u64) << 0));
    h = mix64(h ^ ((plan.enable_zone_map as u64) << 8));
    h = mix64(h ^ ((plan.prefer_allpass_kernel as u64) << 16));
    h = mix64(h ^ ((plan.adaptive_skip_decision as u64) << 24));
    h = mix64(h ^ plan.sampled_pass_rate.to_bits());
    h = mix64(h ^ plan.sampled_transition_rate.to_bits());
    h = mix64(h ^ plan.sample_count);
    for r in plan.reserved.iter() {
        h = mix64(h ^ *r);
    }
    h
}

fn seal_plan(plan: &mut Q1Plan) {
    plan.magic = OURO_Q1_PLAN_MAGIC;
    plan.reserved = [0u64; 10];
    plan.plan_hash = compute_plan_hash(plan);
}

#[inline(always)]
pub fn add_i128_to_slot(slot: &mut Q1GroupSlot, charge: i128) {
    let cur = ((slot.sum_charge_hi as i128) << 64) | (slot.sum_charge_lo as u128 as i128);
    let next = cur.wrapping_add(charge);
    slot.sum_charge_lo = next as u64;
    slot.sum_charge_hi = (next >> 64) as i64;
}

#[inline(always)]
pub fn slot_charge_i128(slot: &Q1GroupSlot) -> i128 {
    ((slot.sum_charge_hi as i128) << 64) | (slot.sum_charge_lo as u128 as i128)
}

#[no_mangle]
pub extern "C" fn ouro_q1_default_plan(
    shipdate_hi: i32,
    enable_zone_map: u8,
    out_plan: *mut Q1Plan,
) -> i32 {
    if out_plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if ((out_plan as usize) & (align_of::<Q1Plan>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let mut plan = Q1Plan {
        magic: OURO_Q1_PLAN_MAGIC,
        plan_hash: 0,
        shipdate_hi,
        enable_fast_skip: 0,
        enable_zone_map: if enable_zone_map != 0 { 1 } else { 0 },
        prefer_allpass_kernel: 1,
        adaptive_skip_decision: 0,
        sampled_pass_rate: 0.97,
        sampled_transition_rate: 0.06,
        sample_count: 0,
        reserved: [0u64; 10],
    };
    seal_plan(&mut plan);
    unsafe {
        *out_plan = plan;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q1_profile_and_plan(
    sample: *const Q1Batch,
    shipdate_hi: i32,
    enable_zone_map: u8,
    out_plan: *mut Q1Plan,
) -> i32 {
    if sample.is_null() || out_plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if !is_aligned_64(sample) || ((out_plan as usize) & (align_of::<Q1Plan>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let batch = unsafe { &*sample };
    if batch.len == 0 || batch.l_shipdate.is_null() {
        return ouro_q1_default_plan(shipdate_hi, enable_zone_map, out_plan);
    }

    let n = batch.len;
    let take = n.min(OURO_Q1_SAMPLE_ROWS);
    let stride = (n / take).max(1);
    let dates = unsafe { slice::from_raw_parts(batch.l_shipdate, n) };

    let mut passed: u64 = 0;
    let mut transitions: u64 = 0;
    let mut sampled: u64 = 0;
    let mut prev_pass: Option<bool> = None;

    let mut idx = 0usize;
    while idx < n && sampled < (OURO_Q1_SAMPLE_ROWS as u64) {
        let p = dates[idx] <= shipdate_hi;
        if p {
            passed += 1;
        }
        if let Some(prev) = prev_pass {
            if prev != p {
                transitions += 1;
            }
        }
        prev_pass = Some(p);
        sampled += 1;
        idx = idx.saturating_add(stride);
    }

    let pass_rate = if sampled > 0 {
        (passed as f64) / (sampled as f64)
    } else {
        1.0
    };
    let trans_rate = if sampled > 1 {
        (transitions as f64) / ((sampled - 1) as f64)
    } else {
        0.0
    };

    // Adaptive Branch-Entropy rule:
    // Enable fast-skip ONLY when pass rate is ultra-sparse (<15%) or data is strongly clustered
    // (transition rate < 0.02 and pass rate < 90%). On dense TPC-H Q1 (~97% pass), disabling
    // vector fast-skip avoids dead kortestw/jz branches.
    let adaptive_skip: u8 = if pass_rate < 0.15 || (trans_rate < 0.02 && pass_rate < 0.90) {
        1
    } else {
        0
    };
    let prefer_allpass: u8 = if pass_rate >= 0.85 { 1 } else { 0 };

    let mut plan = Q1Plan {
        magic: OURO_Q1_PLAN_MAGIC,
        plan_hash: 0,
        shipdate_hi,
        enable_fast_skip: adaptive_skip,
        enable_zone_map: if enable_zone_map != 0 { 1 } else { 0 },
        prefer_allpass_kernel: prefer_allpass,
        adaptive_skip_decision: adaptive_skip,
        sampled_pass_rate: pass_rate,
        sampled_transition_rate: trans_rate,
        sample_count: sampled,
        reserved: [0u64; 10],
    };
    seal_plan(&mut plan);
    unsafe {
        *out_plan = plan;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q1_verify_plan(plan: *const Q1Plan) -> i32 {
    if plan.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if !is_aligned_64(plan) {
        return OURO_ERR_MISALIGNED;
    }
    let p = unsafe { &*plan };
    if p.magic != OURO_Q1_PLAN_MAGIC {
        return OURO_ERR_INVALID_PLAN;
    }
    if p.enable_fast_skip > 1
        || p.enable_zone_map > 1
        || p.prefer_allpass_kernel > 1
        || p.adaptive_skip_decision > 1
    {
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
pub extern "C" fn ouro_q1_eval_oracle(
    batch: *const Q1Batch,
    shipdate_hi: i32,
    out_result: *mut Q1Result,
) -> i32 {
    if batch.is_null() || out_result.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    if !is_aligned_64(batch) || ((out_result as usize) & (align_of::<Q1Result>() - 1)) != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let b = unsafe { &*batch };
    let mut res = Q1Result::default();
    if b.len == 0 {
        unsafe {
            *out_result = res;
        }
        return OURO_OK;
    }
    if b.l_shipdate.is_null()
        || b.l_returnflag.is_null()
        || b.l_linestatus.is_null()
        || b.l_quantity.is_null()
        || b.l_extendedprice.is_null()
        || b.l_discount.is_null()
        || b.l_tax.is_null()
    {
        return OURO_ERR_NULL_PTR;
    }

    let n = b.len;
    let dates = unsafe { slice::from_raw_parts(b.l_shipdate, n) };
    let rfs = unsafe { slice::from_raw_parts(b.l_returnflag, n) };
    let lss = unsafe { slice::from_raw_parts(b.l_linestatus, n) };
    let qtys = unsafe { slice::from_raw_parts(b.l_quantity, n) };
    let prices = unsafe { slice::from_raw_parts(b.l_extendedprice, n) };
    let discs = unsafe { slice::from_raw_parts(b.l_discount, n) };
    let taxes = unsafe { slice::from_raw_parts(b.l_tax, n) };

    for i in 0..n {
        if dates[i] <= shipdate_hi {
            let rf = rfs[i] as usize;
            let ls = lss[i] as usize;
            let gid = (rf << 1) | ls;
            if gid < OURO_Q1_NUM_GROUPS {
                let q = qtys[i] as i64;
                let p = prices[i] as i64;
                let one_minus_d = 100i64 - (discs[i] as i64);
                let one_plus_t = 100i64 + (taxes[i] as i64);
                let disc_price = p.wrapping_mul(one_minus_d);
                let charge = (disc_price as i128).wrapping_mul(one_plus_t as i128);

                let g = &mut res.groups[gid];
                g.count_order = g.count_order.wrapping_add(1);
                g.sum_qty = g.sum_qty.wrapping_add(q);
                g.sum_base_price = g.sum_base_price.wrapping_add(p);
                g.sum_disc_price = g.sum_disc_price.wrapping_add(disc_price);
                add_i128_to_slot(g, charge);
            }
        }
    }
    res.total_vecs = ((n + 15) / 16) as u64;
    unsafe {
        *out_result = res;
    }
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_q1_verify_zonemap_soundness(
    l_shipdate: *const i32,
    len: usize,
    maps: *const Q1ZoneMap,
    num_maps: usize,
    shipdate_hi: i32,
) -> i32 {
    if len == 0 {
        return OURO_OK;
    }
    if l_shipdate.is_null() || maps.is_null() {
        return OURO_ERR_NULL_PTR;
    }
    let expected_maps = (len + OURO_MORSEL_ROWS - 1) / OURO_MORSEL_ROWS;
    if num_maps != expected_maps {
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
        if zm.flags == OURO_Q1_ZM_ALL_PASS && mx > shipdate_hi {
            return OURO_ERR_UNVERIFIED;
        }
        if zm.flags == OURO_Q1_ZM_ALL_SKIP && mn <= shipdate_hi {
            return OURO_ERR_UNVERIFIED;
        }
    }
    OURO_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_seal_and_tamper_reject() {
        let mut plan = Q1Plan::default();
        assert_eq!(ouro_q1_default_plan(OURO_Q1_SHIPDATE_HI, 1, &mut plan), OURO_OK);
        assert_eq!(ouro_q1_verify_plan(&plan), OURO_OK);
        plan.shipdate_hi += 1;
        assert_eq!(ouro_q1_verify_plan(&plan), OURO_ERR_UNVERIFIED);
    }

    #[test]
    fn test_oracle_all_six_groups_and_i128_carry() {
        let n = 6usize;
        let dates = [19980902i32; 6];
        let rfs = [0u8, 0, 1, 1, 2, 2];
        let lss = [0u8, 1, 0, 1, 0, 1];
        let qtys = [10i32, 20, 30, 40, 50, 1];
        let prices = [2_000_000_000i32; 6];
        let discs = [0i32; 6];
        let taxes = [8i32; 6];

        let batch = Q1Batch {
            l_shipdate: dates.as_ptr(),
            l_returnflag: rfs.as_ptr(),
            l_linestatus: lss.as_ptr(),
            l_quantity: qtys.as_ptr(),
            l_extendedprice: prices.as_ptr(),
            l_discount: discs.as_ptr(),
            l_tax: taxes.as_ptr(),
            len: n,
        };
        let mut res = Q1Result::default();
        assert_eq!(ouro_q1_eval_oracle(&batch, OURO_Q1_SHIPDATE_HI, &mut res), OURO_OK);
        for g in 0..6 {
            assert_eq!(res.groups[g].count_order, 1);
            assert_eq!(res.groups[g].sum_qty, qtys[g] as i64);
            let exp_charge = 2_000_000_000i128 * 100i128 * 108i128;
            assert_eq!(slot_charge_i128(&res.groups[g]), exp_charge);
        }

        // Verify signed 128-bit overflow carry beyond INT64_MAX
        let mut slot = Q1GroupSlot::default();
        let big = 5_000_000_000_000_000_000i128;
        add_i128_to_slot(&mut slot, big);
        add_i128_to_slot(&mut slot, big);
        assert_eq!(slot_charge_i128(&slot), 10_000_000_000_000_000_000i128);
        assert_eq!(slot.sum_charge_hi, 0);
        add_i128_to_slot(&mut slot, big);
        add_i128_to_slot(&mut slot, big);
        assert_eq!(slot_charge_i128(&slot), 20_000_000_000_000_000_000i128);
        assert_eq!(slot.sum_charge_hi, 1);
    }

    #[test]
    fn test_adaptive_skip_policy() {
        let dense = [19950101i32; 256];
        let mut plan = Q1Plan::default();
        let b_dense = Q1Batch {
            l_shipdate: dense.as_ptr(),
            l_returnflag: core::ptr::null(),
            l_linestatus: core::ptr::null(),
            l_quantity: core::ptr::null(),
            l_extendedprice: core::ptr::null(),
            l_discount: core::ptr::null(),
            l_tax: core::ptr::null(),
            len: dense.len(),
        };
        assert_eq!(ouro_q1_profile_and_plan(&b_dense, OURO_Q1_SHIPDATE_HI, 1, &mut plan), OURO_OK);
        assert_eq!(plan.enable_fast_skip, 0);
        assert_eq!(plan.prefer_allpass_kernel, 1);

        let sparse = [19990101i32; 256];
        let b_sparse = Q1Batch { l_shipdate: sparse.as_ptr(), len: sparse.len(), ..b_dense };
        assert_eq!(ouro_q1_profile_and_plan(&b_sparse, OURO_Q1_SHIPDATE_HI, 1, &mut plan), OURO_OK);
        assert_eq!(plan.enable_fast_skip, 1);
        assert_eq!(plan.prefer_allpass_kernel, 0);
    }
}
