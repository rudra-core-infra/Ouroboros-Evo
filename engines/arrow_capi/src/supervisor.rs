//! Ouroboros-Evo v2.3 Ecosystem Layer — Rust Cooperative Supervisor Fiber

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};

use crate::{ouro_v23_plan_hj, HJPlan, OURO_OK};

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

pub type OuroV23YieldFn = extern "C" fn(ctrl: *mut OuroV23SupCtrl);

#[repr(C, align(64))]
pub struct OuroV23SupCtrl {
    pub host_ctx: *mut OuroFiberCtx,
    pub sup_ctx: *mut OuroFiberCtx,
    pub yield_cb: Option<OuroV23YieldFn>,
    pub build_keys: *const i32,
    pub build_rows: usize,
    pub date_lo: i32,
    pub date_hi: i32,
    pub enable_zone_map: u8,
    pub request_replan: u8,
    pub stop_requested: u8,
    pub pad0: u8,
    pub pad1: u32,
    pub active_plan: HJPlan,
    pub candidate_plan: HJPlan,
}

const _: () = assert!(size_of::<OuroFiberCtx>() == 128);
const _: () = assert!(size_of::<OuroV23SupCtrl>() == 320);
const _: () = assert!(offset_of!(OuroV23SupCtrl, active_plan) == 64);
const _: () = assert!(offset_of!(OuroV23SupCtrl, candidate_plan) == 192);

extern "C" {
    fn ouroboros_switch(from: *mut OuroFiberCtx, to: *const OuroFiberCtx);
}

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

fn sup_step(ctrl: &mut OuroV23SupCtrl) {
    if ctrl.stop_requested != 0 || ctrl.request_replan == 0 {
        return;
    }
    ctrl.request_replan = 0;
    let mut next = HJPlan::default();
    if ouro_v23_plan_hj(
        ctrl.build_keys,
        ctrl.build_rows,
        ctrl.date_lo,
        ctrl.date_hi,
        ctrl.enable_zone_map,
        &mut next,
    ) == OURO_OK
    {
        ctrl.candidate_plan = next;
    }
}

#[no_mangle]
pub extern "C" fn ouro_v23_supervisor_entry(arg: *mut c_void) {
    if !is_aligned_64(arg as *const OuroV23SupCtrl) {
        return;
    }
    loop {
        let yield_fn = unsafe {
            let ctrl = &mut *(arg as *mut OuroV23SupCtrl);
            sup_step(ctrl);
            ctrl.yield_cb
        };
        if let Some(cb) = yield_fn {
            cb(arg as *mut OuroV23SupCtrl);
        } else {
            let (sup, host) = unsafe {
                let ctrl = &*(arg as *const OuroV23SupCtrl);
                (ctrl.sup_ctx, ctrl.host_ctx)
            };
            if !is_aligned_64(sup) || !is_aligned_64(host) {
                return;
            }
            unsafe { ouroboros_switch(sup, host); }
        }
    }
}
