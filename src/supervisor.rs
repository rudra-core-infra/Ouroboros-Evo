//! Ouroboros-Evo Exp 3 — Rust Cooperative Supervisor & Hysteresis Controller

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};

use crate::{
    make_generic_plan, profile_and_build_plan, EvoPlan, OuroProgram, OuroSoABatch,
    OURO_EVO_FLAG_CONST_COLS, OURO_EVO_FLAG_SPARSE_SKIP, OURO_EVO_SAMPLE_LEN, OURO_TIER_GENERIC,
};

pub const OURO_ACTION_KEEP: u32 = 0;
pub const OURO_ACTION_SPECIALIZE: u32 = 1;
pub const OURO_ACTION_REPROFILE: u32 = 2;
pub const OURO_ACTION_LOCK_TIER1: u32 = 3;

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

pub type OuroEvoYieldFn = extern "C" fn(ctrl: *mut OuroEvoCtrl);

#[repr(C, align(64))]
pub struct OuroEvoCtrl {
    pub host_ctx: *mut OuroFiberCtx,
    pub sup_ctx: *mut OuroFiberCtx,
    pub yield_cb: Option<OuroEvoYieldFn>,
    pub sample_batch: *const OuroSoABatch,
    pub base_prog: *const OuroProgram,
    pub last_deopts: u64,
    pub last_vecs: u64,
    pub total_evolutions: u64,
    pub total_reprofiles: u64,
    pub total_fallbacks: u64,
    pub action: u32,
    pub request_profile: u32,
    pub tier1_locked: u32,
    pub chaos_strikes: u32,
    pub stop_requested: u32,
    pub reserved: [u32; 7],
    pub active_plan: EvoPlan,
    pub candidate_plan: EvoPlan,
}

const _: () = assert!(size_of::<OuroFiberCtx>() == 128);
const _: () = assert!(size_of::<OuroEvoCtrl>() == 1536);
const _: () = assert!(offset_of!(OuroEvoCtrl, active_plan) == 128);
const _: () = assert!(offset_of!(OuroEvoCtrl, candidate_plan) == 832);

extern "C" {
    fn ouroboros_switch(from: *mut OuroFiberCtx, to: *const OuroFiberCtx);
}

#[inline(always)]
fn is_aligned_64<T>(p: *const T) -> bool {
    !p.is_null() && ((p as usize) & (align_of::<T>() - 1)) == 0
}

#[no_mangle]
pub extern "C" fn ouro_evo_hysteresis_check(
    ctrl: *mut OuroEvoCtrl,
    deopts: u64,
    vecs: u64,
) -> u32 {
    if !is_aligned_64(ctrl) || vecs == 0 {
        return OURO_ACTION_KEEP;
    }
    let c = unsafe { &mut *ctrl };
    c.last_deopts = deopts;
    c.last_vecs = vecs;
    let guarded_flags = OURO_EVO_FLAG_SPARSE_SKIP | OURO_EVO_FLAG_CONST_COLS;
    if c.active_plan.tier == OURO_TIER_GENERIC || (c.active_plan.flags & guarded_flags) == 0 {
        return OURO_ACTION_KEEP;
    }
    if deopts.saturating_mul(10) > vecs {
        return OURO_ACTION_REPROFILE;
    }
    OURO_ACTION_KEEP
}

fn evo_supervisor_step(ctrl: &mut OuroEvoCtrl) {
    if ctrl.stop_requested != 0 {
        return;
    }
    ctrl.action = OURO_ACTION_KEEP;
    if ctrl.request_profile == 0 {
        return;
    }
    ctrl.request_profile = 0;
    ctrl.total_reprofiles = ctrl.total_reprofiles.wrapping_add(1);

    if !is_aligned_64(ctrl.base_prog) {
        ctrl.action = OURO_ACTION_KEEP;
        return;
    }
    let orig = unsafe { &*ctrl.base_prog };
    let plan = if is_aligned_64(ctrl.sample_batch) {
        let batch = unsafe { &*ctrl.sample_batch };
        profile_and_build_plan(orig, batch, OURO_EVO_SAMPLE_LEN)
    } else {
        make_generic_plan(orig)
    };

    ctrl.candidate_plan = plan;
    let guarded_flags = OURO_EVO_FLAG_SPARSE_SKIP | OURO_EVO_FLAG_CONST_COLS;
    if plan.tier == OURO_TIER_GENERIC || (plan.flags & guarded_flags) == 0 {
        ctrl.chaos_strikes = ctrl.chaos_strikes.saturating_add(1);
        ctrl.tier1_locked = 1;
        ctrl.total_fallbacks = ctrl.total_fallbacks.wrapping_add(1);
        ctrl.action = OURO_ACTION_LOCK_TIER1;
    } else {
        ctrl.chaos_strikes = 0;
        ctrl.tier1_locked = 0;
        ctrl.total_evolutions = ctrl.total_evolutions.wrapping_add(1);
        ctrl.action = OURO_ACTION_SPECIALIZE;
    }
}

#[no_mangle]
pub extern "C" fn ouro_evo_supervisor_entry(arg: *mut c_void) {
    if !is_aligned_64(arg as *const OuroEvoCtrl) {
        return;
    }
    loop {
        let yield_fn = unsafe {
            let ctrl = &mut *(arg as *mut OuroEvoCtrl);
            evo_supervisor_step(ctrl);
            ctrl.yield_cb
        };
        if let Some(cb) = yield_fn {
            cb(arg as *mut OuroEvoCtrl);
        } else {
            let (sup, host) = unsafe {
                let ctrl = &*(arg as *const OuroEvoCtrl);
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
