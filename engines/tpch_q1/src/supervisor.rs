//! Ouroboros-Evo v2.0 (TPC-H Q1) — Rust Cooperative Supervisor Fiber

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};

use crate::{ouro_q1_default_plan, ouro_q1_profile_and_plan, Q1Batch, Q1Plan, OURO_OK};

#[repr(C, align(64))]
pub struct OuroFiberCtx {
    pub rsp: u64,
    pub rbx: u64,
    pub rbp: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub entry: u64,
    pub arg: *mut c_void,
    pub stack_top: *mut c_void,
    pub switches: u64,
    pub reserved: [u64; 5],
}

pub type OuroQ1YieldFn = extern "C" fn(ctrl: *mut OuroQ1SupCtrl);

#[repr(C, align(64))]
pub struct OuroQ1SupCtrl {
    pub host_ctx: *mut OuroFiberCtx,
    pub sup_ctx: *mut OuroFiberCtx,
    pub yield_cb: Option<OuroQ1YieldFn>,
    pub sample_batch: *const Q1Batch,
    pub shipdate_hi: i32,
    pub enable_zone_map: u8,
    pub request_replan: u8,
    pub stop_requested: u8,
    pub pad0: u8,
    pub total_replans: u64,
    pub pad1: [u64; 2],
    pub active_plan: Q1Plan,
    pub candidate_plan: Q1Plan,
}

const _: () = assert!(size_of::<OuroFiberCtx>() == 128);
const _: () = assert!(size_of::<OuroQ1SupCtrl>() == 320);
const _: () = assert!(offset_of!(OuroQ1SupCtrl, active_plan) == 64);
const _: () = assert!(offset_of!(OuroQ1SupCtrl, candidate_plan) == 192);

extern "C" {
    fn ouroboros_switch(from: *mut OuroFiberCtx, to: *const OuroFiberCtx);
}

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

fn sup_step(ctrl: &mut OuroQ1SupCtrl) {
    if ctrl.stop_requested != 0 || ctrl.request_replan == 0 {
        return;
    }
    ctrl.request_replan = 0;
    let mut next = Q1Plan::default();
    let rc = if is_aligned_64(ctrl.sample_batch) {
        ouro_q1_profile_and_plan(
            ctrl.sample_batch,
            ctrl.shipdate_hi,
            ctrl.enable_zone_map,
            &mut next,
        )
    } else {
        ouro_q1_default_plan(ctrl.shipdate_hi, ctrl.enable_zone_map, &mut next)
    };
    if rc == OURO_OK {
        ctrl.candidate_plan = next;
        ctrl.total_replans = ctrl.total_replans.wrapping_add(1);
    }
}

#[no_mangle]
pub extern "C" fn ouro_q1_supervisor_entry(arg: *mut c_void) {
    if !is_aligned_64(arg as *const OuroQ1SupCtrl) {
        return;
    }
    loop {
        let yield_fn = unsafe {
            let ctrl = &mut *(arg as *mut OuroQ1SupCtrl);
            sup_step(ctrl);
            ctrl.yield_cb
        };
        if let Some(cb) = yield_fn {
            cb(arg as *mut OuroQ1SupCtrl);
        } else {
            let (sup, host) = unsafe {
                let ctrl = &*(arg as *const OuroQ1SupCtrl);
                (ctrl.sup_ctx, ctrl.host_ctx)
            };
            if !is_aligned_64(sup) || !is_aligned_64(host) {
                return;
            }
            unsafe {
                ouroboros_switch(sup, host);
            }
        }
    }
}
