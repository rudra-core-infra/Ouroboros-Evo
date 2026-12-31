//! Ouroboros-Evo v2.0 (TPC-H Q6) — Rust Cooperative Supervisor Fiber

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};

use crate::{ouro_q6_default_plan, ouro_q6_profile_and_plan, Q6Batch, Q6Plan, OURO_OK};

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

pub type OuroQ6YieldFn = extern "C" fn(ctrl: *mut OuroQ6SupCtrl);

#[repr(C, align(64))]
pub struct OuroQ6SupCtrl {
    pub host_ctx: *mut OuroFiberCtx,
    pub sup_ctx: *mut OuroFiberCtx,
    pub yield_cb: Option<OuroQ6YieldFn>,
    pub sample_batch: *const Q6Batch,
    pub date_lo: i32,
    pub date_hi: i32,
    pub disc_lo: i32,
    pub disc_hi: i32,
    pub qty_hi: i32,
    pub enable_fast_skip: u8,
    pub enable_zone_map: u8,
    pub request_replan: u8,
    pub stop_requested: u8,
    pub total_replans: u64,
    pub active_plan: Q6Plan,
    pub candidate_plan: Q6Plan,
}

const _: () = assert!(size_of::<OuroFiberCtx>() == 128);
const _: () = assert!(size_of::<OuroQ6SupCtrl>() == 320);
const _: () = assert!(offset_of!(OuroQ6SupCtrl, active_plan) == 64);
const _: () = assert!(offset_of!(OuroQ6SupCtrl, candidate_plan) == 192);

extern "C" {
    fn ouroboros_switch(from: *mut OuroFiberCtx, to: *const OuroFiberCtx);
}

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

fn sup_step(ctrl: &mut OuroQ6SupCtrl) {
    if ctrl.stop_requested != 0 || ctrl.request_replan == 0 {
        return;
    }
    ctrl.request_replan = 0;
    let mut next = Q6Plan::default();
    let rc = if is_aligned_64(ctrl.sample_batch) {
        ouro_q6_profile_and_plan(
            ctrl.sample_batch,
            ctrl.date_lo,
            ctrl.date_hi,
            ctrl.disc_lo,
            ctrl.disc_hi,
            ctrl.qty_hi,
            ctrl.enable_fast_skip,
            ctrl.enable_zone_map,
            &mut next,
        )
    } else {
        ouro_q6_default_plan(
            ctrl.date_lo,
            ctrl.date_hi,
            ctrl.disc_lo,
            ctrl.disc_hi,
            ctrl.qty_hi,
            ctrl.enable_fast_skip,
            ctrl.enable_zone_map,
            &mut next,
        )
    };
    if rc == OURO_OK {
        ctrl.candidate_plan = next;
        ctrl.total_replans = ctrl.total_replans.wrapping_add(1);
    }
}

#[no_mangle]
pub extern "C" fn ouro_q6_supervisor_entry(arg: *mut c_void) {
    if !is_aligned_64(arg as *const OuroQ6SupCtrl) {
        return;
    }
    loop {
        let yield_fn = unsafe {
            let ctrl = &mut *(arg as *mut OuroQ6SupCtrl);
            sup_step(ctrl);
            ctrl.yield_cb
        };
        if let Some(cb) = yield_fn {
            cb(arg as *mut OuroQ6SupCtrl);
        } else {
            let (sup, host) = unsafe {
                let ctrl = &*(arg as *const OuroQ6SupCtrl);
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
