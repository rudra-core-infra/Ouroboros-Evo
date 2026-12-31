//! Ouroboros-Evo v2.4 — Rust Cooperative Supervisor Fiber

use core::ffi::c_void;
use core::mem::align_of;

use crate::{ouro_bp_plan_q6_from_meta, BPColMeta, BPQ6Params, BPQ6Plan, OURO_OK};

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

pub type OuroV24YieldFn = extern "C" fn(ctrl: *mut OuroV24SupCtrl);

#[repr(C, align(64))]
pub struct OuroV24SupCtrl {
    pub host_ctx: *mut OuroFiberCtx,
    pub sup_ctx: *mut OuroFiberCtx,
    pub yield_cb: Option<OuroV24YieldFn>,
    pub request_replan: u8,
    pub stop_requested: u8,
    pub pad0: [u8; 6],
    pub q6_meta: [BPColMeta; 4],
    pub q6_params: BPQ6Params,
    pub active_q6_plan: BPQ6Plan,
    pub candidate_q6_plan: BPQ6Plan,
}

extern "C" {
    fn ouroboros_switch(from: *mut OuroFiberCtx, to: *const OuroFiberCtx);
}

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

fn sup_step(ctrl: &mut OuroV24SupCtrl) {
    if ctrl.stop_requested != 0 || ctrl.request_replan == 0 {
        return;
    }
    ctrl.request_replan = 0;
    let mut next = BPQ6Plan::default();
    if ouro_bp_plan_q6_from_meta(ctrl.q6_meta.as_ptr(), &ctrl.q6_params, &mut next) == OURO_OK {
        ctrl.candidate_q6_plan = next;
    }
}

#[no_mangle]
pub extern "C" fn ouro_v24_supervisor_entry(arg: *mut c_void) {
    if !is_aligned_64(arg as *const OuroV24SupCtrl) {
        return;
    }
    loop {
        let yield_fn = unsafe {
            let ctrl = &mut *(arg as *mut OuroV24SupCtrl);
            sup_step(ctrl);
            ctrl.yield_cb
        };
        if let Some(cb) = yield_fn {
            cb(arg as *mut OuroV24SupCtrl);
        } else {
            let (sup, host) = unsafe {
                let ctrl = &*(arg as *const OuroV24SupCtrl);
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
