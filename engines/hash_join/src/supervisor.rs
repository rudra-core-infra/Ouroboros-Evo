//! Ouroboros-Evo v2.0 (Experiment 3 — Hash Join) — Rust Cooperative Supervisor Fiber

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};

use crate::{ouro_hj_default_plan, ouro_hj_plan, HJPlan, HJProbeBatch, OURO_OK};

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

pub type OuroHJYieldFn = extern "C" fn(ctrl: *mut OuroHJSupCtrl);

#[repr(C, align(64))]
pub struct OuroHJSupCtrl {
    pub host_ctx: *mut OuroFiberCtx,
    pub sup_ctx: *mut OuroFiberCtx,
    pub yield_cb: Option<OuroHJYieldFn>,
    pub sample_batch: *const HJProbeBatch,
    pub build_rows: u32,
    pub date_lo: i32,
    pub date_hi: i32,
    pub enable_zone_map: u8,
    pub request_replan: u8,
    pub stop_requested: u8,
    pub pad0: u8,
    pub total_replans: u64,
    pub pad1: u64,
    pub active_plan: HJPlan,
    pub candidate_plan: HJPlan,
}

const _: () = assert!(size_of::<OuroFiberCtx>() == 128);
const _: () = assert!(size_of::<OuroHJSupCtrl>() == 320);
const _: () = assert!(offset_of!(OuroHJSupCtrl, active_plan) == 64);
const _: () = assert!(offset_of!(OuroHJSupCtrl, candidate_plan) == 192);

extern "C" {
    fn ouroboros_switch(from: *mut OuroFiberCtx, to: *const OuroFiberCtx);
}

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

fn sup_step(ctrl: &mut OuroHJSupCtrl) {
    if ctrl.stop_requested != 0 || ctrl.request_replan == 0 {
        return;
    }
    ctrl.request_replan = 0;
    let mut next = HJPlan::default();
    let rc = if is_aligned_64(ctrl.sample_batch) {
        ouro_hj_plan(
            ctrl.sample_batch,
            ctrl.build_rows,
            ctrl.date_lo,
            ctrl.date_hi,
            ctrl.enable_zone_map,
            &mut next,
        )
    } else {
        ouro_hj_default_plan(
            ctrl.build_rows,
            ctrl.date_lo,
            ctrl.date_hi,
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
pub extern "C" fn ouro_hj_supervisor_entry(arg: *mut c_void) {
    if !is_aligned_64(arg as *const OuroHJSupCtrl) {
        return;
    }
    loop {
        let yield_fn = unsafe {
            let ctrl = &mut *(arg as *mut OuroHJSupCtrl);
            sup_step(ctrl);
            ctrl.yield_cb
        };
        if let Some(cb) = yield_fn {
            cb(arg as *mut OuroHJSupCtrl);
        } else {
            let (sup, host) = unsafe {
                let ctrl = &*(arg as *const OuroHJSupCtrl);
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
