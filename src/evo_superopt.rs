//! Ouroboros-Evo Exp 3 (v3 — "The Chaos-Breaker")
//! General-Purpose Live Bytecode Profiler, Fixpoint Superoptimizer,
//! Exact VPTERNLOGD Truth-Table Cone Collapser & Formal Equivalence Gate
//! (Rust 1.93.1, #![forbid(unsafe_op_in_unsafe_fn)], 0 warnings)

#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

use core::mem::{align_of, offset_of, size_of};
use core::slice;

#[path = "supervisor.rs"]
pub mod supervisor;
pub use supervisor::*;

#[path = "ternlog_superopt.rs"]
pub mod ternlog_superopt;
pub use ternlog_superopt::{collapse_ternlog_cones, eval_ternlog_u32, TernlogSummary};

pub const OURO_NUM_FIELDS: usize = 8;
pub const OURO_MAX_INSNS: usize = 64;
pub const OURO_EVO_SAMPLE_LEN: usize = 256;

pub const OURO_OK: i32 = 0;
pub const OURO_ERR_NULL_PTR: i32 = 1;
pub const OURO_ERR_INVALID_DAG: i32 = 2;
pub const OURO_ERR_MISALIGNED: i32 = 14;
pub const OURO_ERR_UNVERIFIED: i32 = 17;

pub const OP_NOP: u8 = 0;
pub const OP_LOAD_FIELD: u8 = 1;
pub const OP_CONST: u8 = 2;
pub const OP_ADD: u8 = 3;
pub const OP_SUB: u8 = 4;
pub const OP_MUL: u8 = 5;
pub const OP_AND: u8 = 6;
pub const OP_OR: u8 = 7;
pub const OP_XOR: u8 = 8;
pub const OP_SHL: u8 = 9;
pub const OP_SHR: u8 = 10;
pub const OP_CMP_GT: u8 = 11;
pub const OP_CMP_EQ: u8 = 12;
pub const OP_CMP_NE: u8 = 13;
pub const OP_SELECT: u8 = 14;
pub const OP_RET: u8 = 15;
pub const OP_NOT: u8 = 16;
pub const OP_TERNLOG: u8 = 17;

pub const OURO_TIER_GENERIC: u32 = 1;
pub const OURO_TIER_EVO_SPEC: u32 = 2;

pub const OURO_EVO_FLAG_NONE: u32 = 0;
pub const OURO_EVO_FLAG_SPARSE_SKIP: u32 = 1 << 0;
pub const OURO_EVO_FLAG_CONST_COLS: u32 = 1 << 1;
pub const OURO_EVO_FLAG_TERNLOG: u32 = 1 << 2;

pub const INV_THRESHOLD_PCT_X100: u32 = 9500; // 95.00%

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OuroInsn {
    pub op: u8,
    pub src0: u8,
    pub src1: u8,
    pub src2: u8,
    pub imm: i32,
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct OuroProgram {
    pub insns: [OuroInsn; OURO_MAX_INSNS],
    pub num_insns: u32,
    pub live_col_mask: u32,
    pub prog_hash: u64,
    pub verified: u32,
    pub reserved: [u32; 11],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct OuroSoABatch {
    pub cols: [*const i32; OURO_NUM_FIELDS],
    pub out: *mut i32,
    pub len: usize,
    pub reserved: [u64; 6],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct OuroEvoStats {
    pub deopt_vecs: u64,
    pub fast_skip_vecs: u64,
    pub total_vecs: u64,
    pub reserved: [u64; 5],
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct EvoPlan {
    pub tier: u32,
    pub flags: u32,
    pub guard_col_mask: u32,
    pub sparse_pred_col_mask: u32,
    pub guard_vals: [i32; OURO_NUM_FIELDS],
    pub sparse_pct_x100: u32,
    pub orig_live_mask: u32,
    pub opt_live_mask: u32,
    pub orig_insns: u32,
    pub opt_insns: u32,
    pub verified: u32,
    pub orig_prog_hash: u64,
    pub plan_hash: u64,
    pub ternlog_count: u32,
    pub ternlog_ops_saved: u32,
    pub ternlog_imms: [u8; 8],
    pub reserved: [u32; 6],
    pub opt_prog: OuroProgram,
}

const _: () = assert!(size_of::<OuroInsn>() == 8);
const _: () = assert!(size_of::<OuroProgram>() == 576);
const _: () = assert!(align_of::<OuroProgram>() == 64);
const _: () = assert!(offset_of!(OuroProgram, num_insns) == 512);
const _: () = assert!(offset_of!(OuroProgram, prog_hash) == 520);
const _: () = assert!(size_of::<OuroSoABatch>() == 128);
const _: () = assert!(offset_of!(OuroSoABatch, out) == 64);
const _: () = assert!(offset_of!(OuroSoABatch, len) == 72);
const _: () = assert!(size_of::<OuroEvoStats>() == 64);
const _: () = assert!(offset_of!(OuroEvoStats, total_vecs) == 16);
const _: () = assert!(size_of::<EvoPlan>() == 704);
const _: () = assert!(align_of::<EvoPlan>() == 64);
const _: () = assert!(offset_of!(EvoPlan, guard_vals) == 16);
const _: () = assert!(offset_of!(EvoPlan, plan_hash) == 80);
const _: () = assert!(offset_of!(EvoPlan, ternlog_count) == 88);
const _: () = assert!(offset_of!(EvoPlan, ternlog_ops_saved) == 92);
const _: () = assert!(offset_of!(EvoPlan, ternlog_imms) == 96);
const _: () = assert!(offset_of!(EvoPlan, opt_prog) == 128);

impl Default for OuroProgram {
    fn default() -> Self {
        Self {
            insns: [OuroInsn::default(); OURO_MAX_INSNS],
            num_insns: 0,
            live_col_mask: 0,
            prog_hash: 0,
            verified: 0,
            reserved: [0; 11],
        }
    }
}

impl Default for EvoPlan {
    fn default() -> Self {
        Self {
            tier: OURO_TIER_GENERIC,
            flags: OURO_EVO_FLAG_NONE,
            guard_col_mask: 0,
            sparse_pred_col_mask: 0,
            guard_vals: [0; OURO_NUM_FIELDS],
            sparse_pct_x100: 0,
            orig_live_mask: 0,
            opt_live_mask: 0,
            orig_insns: 0,
            opt_insns: 0,
            verified: 0,
            orig_prog_hash: 0,
            plan_hash: 0,
            ternlog_count: 0,
            ternlog_ops_saved: 0,
            ternlog_imms: [0; 8],
            reserved: [0; 6],
            opt_prog: OuroProgram::default(),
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

#[inline(always)]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h = fnv_u8(h, b);
    }
    h
}

pub fn compute_prog_hash(p: &OuroProgram) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let n = (p.num_insns as usize).min(OURO_MAX_INSNS);
    h = fnv_u32(h, p.num_insns);
    for i in 0..n {
        let ins = p.insns[i];
        h = fnv_u8(h, ins.op);
        h = fnv_u8(h, ins.src0);
        h = fnv_u8(h, ins.src1);
        h = fnv_u8(h, ins.src2);
        h = fnv_u32(h, ins.imm as u32);
    }
    h
}

pub fn compute_live_col_mask(p: &OuroProgram) -> u32 {
    let n = (p.num_insns as usize).min(OURO_MAX_INSNS);
    let mut mask = 0u32;
    for i in 0..n {
        let ins = p.insns[i];
        if ins.op == OP_LOAD_FIELD && ins.imm >= 0 && (ins.imm as usize) < OURO_NUM_FIELDS {
            mask |= 1u32 << (ins.imm as u32);
        }
    }
    mask
}

pub fn compute_plan_hash(pl: &EvoPlan) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv_u32(h, pl.tier);
    h = fnv_u32(h, pl.flags);
    h = fnv_u32(h, pl.guard_col_mask);
    h = fnv_u32(h, pl.sparse_pred_col_mask);
    for &v in &pl.guard_vals {
        h = fnv_u32(h, v as u32);
    }
    h = fnv_u32(h, pl.orig_insns);
    h = fnv_u32(h, pl.opt_insns);
    h = fnv_u32(h, pl.ternlog_count);
    h = fnv_u32(h, pl.ternlog_ops_saved);
    for &im in &pl.ternlog_imms {
        h = fnv_u8(h, im);
    }
    h = fnv_u64(h, pl.orig_prog_hash);
    h = fnv_u64(h, compute_prog_hash(&pl.opt_prog));
    h
}

pub fn verify_program_inner(p: &OuroProgram) -> i32 {
    let n = p.num_insns as usize;
    if n == 0 || n > OURO_MAX_INSNS {
        return OURO_ERR_INVALID_DAG;
    }
    let mut seen_ret = false;
    for i in 0..n {
        let ins = p.insns[i];
        if seen_ret {
            return OURO_ERR_INVALID_DAG;
        }
        match ins.op {
            OP_NOP | OP_CONST => {}
            OP_LOAD_FIELD => {
                if ins.imm < 0 || (ins.imm as usize) >= OURO_NUM_FIELDS {
                    return OURO_ERR_INVALID_DAG;
                }
            }
            OP_NOT => {
                if (ins.src0 as usize) >= i {
                    return OURO_ERR_INVALID_DAG;
                }
            }
            OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_SHR | OP_CMP_GT
            | OP_CMP_EQ | OP_CMP_NE => {
                if (ins.src0 as usize) >= i || (ins.src1 as usize) >= i {
                    return OURO_ERR_INVALID_DAG;
                }
            }
            OP_SELECT | OP_TERNLOG => {
                if (ins.src0 as usize) >= i
                    || (ins.src1 as usize) >= i
                    || (ins.src2 as usize) >= i
                {
                    return OURO_ERR_INVALID_DAG;
                }
            }
            OP_RET => {
                if (ins.src0 as usize) >= i {
                    return OURO_ERR_INVALID_DAG;
                }
                seen_ret = true;
            }
            _ => return OURO_ERR_INVALID_DAG,
        }
    }
    if !seen_ret || p.insns[n - 1].op != OP_RET {
        return OURO_ERR_INVALID_DAG;
    }
    OURO_OK
}

pub fn eval_dag_values(p: &OuroProgram, cols: &[i32; OURO_NUM_FIELDS]) -> i32 {
    let mut vals = [0i32; OURO_MAX_INSNS];
    let n = (p.num_insns as usize).min(OURO_MAX_INSNS);
    for i in 0..n {
        let ins = p.insns[i];
        let a = vals[ins.src0 as usize];
        let b = vals[ins.src1 as usize];
        let c = vals[ins.src2 as usize];
        vals[i] = match ins.op {
            OP_LOAD_FIELD => cols[(ins.imm as usize) & 7],
            OP_CONST => ins.imm,
            OP_ADD => a.wrapping_add(b),
            OP_SUB => a.wrapping_sub(b),
            OP_MUL => a.wrapping_mul(b),
            OP_AND => a & b,
            OP_OR => a | b,
            OP_XOR => a ^ b,
            OP_NOT => !a,
            OP_TERNLOG => eval_ternlog_u32(a as u32, b as u32, c as u32, (ins.imm as u32 & 0xFF) as u8) as i32,
            OP_SHL => a.wrapping_shl((b as u32) & 31),
            OP_SHR => ((a as u32).wrapping_shr((b as u32) & 31)) as i32,
            OP_CMP_GT => if a > b { 1 } else { 0 },
            OP_CMP_EQ => if a == b { 1 } else { 0 },
            OP_CMP_NE => if a != b { 1 } else { 0 },
            OP_SELECT => if a != 0 { b } else { c },
            OP_RET => return a,
            _ => 0,
        };
    }
    0
}

fn eval_node_value(p: &OuroProgram, target: usize, cols: &[i32; OURO_NUM_FIELDS]) -> i32 {
    let mut vals = [0i32; OURO_MAX_INSNS];
    let lim = (target + 1).min((p.num_insns as usize).min(OURO_MAX_INSNS));
    for i in 0..lim {
        let ins = p.insns[i];
        let a = vals[ins.src0 as usize];
        let b = vals[ins.src1 as usize];
        let c = vals[ins.src2 as usize];
        vals[i] = match ins.op {
            OP_LOAD_FIELD => cols[(ins.imm as usize) & 7],
            OP_CONST => ins.imm,
            OP_ADD => a.wrapping_add(b),
            OP_SUB => a.wrapping_sub(b),
            OP_MUL => a.wrapping_mul(b),
            OP_AND => a & b,
            OP_OR => a | b,
            OP_XOR => a ^ b,
            OP_NOT => !a,
            OP_TERNLOG => eval_ternlog_u32(a as u32, b as u32, c as u32, (ins.imm as u32 & 0xFF) as u8) as i32,
            OP_SHL => a.wrapping_shl((b as u32) & 31),
            OP_SHR => ((a as u32).wrapping_shr((b as u32) & 31)) as i32,
            OP_CMP_GT => if a > b { 1 } else { 0 },
            OP_CMP_EQ => if a == b { 1 } else { 0 },
            OP_CMP_NE => if a != b { 1 } else { 0 },
            OP_SELECT => if a != 0 { b } else { c },
            _ => 0,
        };
    }
    vals[target]
}

fn node_col_deps(p: &OuroProgram, target: usize) -> u32 {
    let mut reach = [false; OURO_MAX_INSNS];
    reach[target] = true;
    let mut mask = 0u32;
    for i in (0..=target).rev() {
        if !reach[i] {
            continue;
        }
        let ins = p.insns[i];
        match ins.op {
            OP_LOAD_FIELD => mask |= 1u32 << (ins.imm as u32),
            OP_NOT | OP_RET => reach[ins.src0 as usize] = true,
            OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_SHR | OP_CMP_GT
            | OP_CMP_EQ | OP_CMP_NE => {
                reach[ins.src0 as usize] = true;
                reach[ins.src1 as usize] = true;
            }
            OP_SELECT | OP_TERNLOG => {
                reach[ins.src0 as usize] = true;
                reach[ins.src1 as usize] = true;
                reach[ins.src2 as usize] = true;
            }
            _ => {}
        }
    }
    mask
}

fn find_dominant_const(vals: &[i32]) -> (i32, u32) {
    if vals.is_empty() {
        return (0, 0);
    }
    let mut cand = vals[0];
    let mut count: usize = 1;
    for &v in &vals[1..] {
        if v == cand {
            count += 1;
        } else if count == 0 {
            cand = v;
            count = 1;
        } else {
            count -= 1;
        }
    }
    let mut hits: usize = 0;
    for &v in vals {
        if v == cand {
            hits += 1;
        }
    }
    let pct_x100 = ((hits as u64) * 10000u64 / (vals.len() as u64)) as u32;
    (cand, pct_x100)
}

#[derive(Clone, Copy)]
struct DagBuilder {
    insns: [OuroInsn; OURO_MAX_INSNS],
    len: usize,
    overflow: bool,
}

impl DagBuilder {
    fn new() -> Self {
        Self {
            insns: [OuroInsn::default(); OURO_MAX_INSNS],
            len: 0,
            overflow: false,
        }
    }

    fn emit(&mut self, mut ins: OuroInsn) -> usize {
        let comm = matches!(
            ins.op,
            OP_ADD | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_CMP_EQ | OP_CMP_NE
        );
        if comm && ins.src0 > ins.src1 {
            core::mem::swap(&mut ins.src0, &mut ins.src1);
        }
        if ins.op != OP_RET && ins.op != OP_NOP {
            for i in 0..self.len {
                if self.insns[i] == ins {
                    return i;
                }
            }
        }
        if self.len >= OURO_MAX_INSNS {
            self.overflow = true;
            return 0;
        }
        let id = self.len;
        self.insns[id] = ins;
        self.len += 1;
        id
    }

    fn c(&mut self, v: i32) -> usize {
        self.emit(OuroInsn { op: OP_CONST, src0: 0, src1: 0, src2: 0, imm: v })
    }

    fn un(&mut self, op: u8, a: usize) -> usize {
        self.emit(OuroInsn { op, src0: a as u8, src1: 0, src2: 0, imm: 0 })
    }

    fn bin(&mut self, op: u8, a: usize, b: usize) -> usize {
        self.emit(OuroInsn { op, src0: a as u8, src1: b as u8, src2: 0, imm: 0 })
    }

    fn sel(&mut self, cond: usize, a: usize, b: usize) -> usize {
        self.emit(OuroInsn { op: OP_SELECT, src0: cond as u8, src1: a as u8, src2: b as u8, imm: 0 })
    }

    fn tern(&mut self, a: usize, b: usize, c: usize, imm8: u8) -> usize {
        self.emit(OuroInsn {
            op: OP_TERNLOG,
            src0: a as u8,
            src1: b as u8,
            src2: c as u8,
            imm: imm8 as i32,
        })
    }

    fn to_program(&self) -> Option<OuroProgram> {
        if self.overflow || self.len == 0 || self.insns[self.len - 1].op != OP_RET {
            return None;
        }
        let mut p = OuroProgram::default();
        p.insns[..self.len].copy_from_slice(&self.insns[..self.len]);
        p.num_insns = self.len as u32;
        p.live_col_mask = compute_live_col_mask(&p);
        p.prog_hash = compute_prog_hash(&p);
        p.verified = if verify_program_inner(&p) == OURO_OK { 1 } else { 0 };
        if p.verified == 1 { Some(p) } else { None }
    }
}

fn as_const(b: &DagBuilder, id: usize) -> Option<i32> {
    if b.insns[id].op == OP_CONST { Some(b.insns[id].imm) } else { None }
}

pub fn dce_compact(p: &OuroProgram) -> Option<OuroProgram> {
    let n = p.num_insns as usize;
    if n == 0 || p.insns[n - 1].op != OP_RET {
        return None;
    }
    let mut live = [false; OURO_MAX_INSNS];
    live[n - 1] = true;
    for i in (0..n).rev() {
        if !live[i] {
            continue;
        }
        let ins = p.insns[i];
        match ins.op {
            OP_NOT | OP_RET => live[ins.src0 as usize] = true,
            OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_SHR | OP_CMP_GT
            | OP_CMP_EQ | OP_CMP_NE => {
                live[ins.src0 as usize] = true;
                live[ins.src1 as usize] = true;
            }
            OP_SELECT | OP_TERNLOG => {
                live[ins.src0 as usize] = true;
                live[ins.src1 as usize] = true;
                live[ins.src2 as usize] = true;
            }
            _ => {}
        }
    }
    let mut map = [0u8; OURO_MAX_INSNS];
    let mut out = DagBuilder::new();
    for i in 0..n {
        if !live[i] {
            continue;
        }
        let mut ins = p.insns[i];
        match ins.op {
            OP_NOT | OP_RET => ins.src0 = map[ins.src0 as usize],
            OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_SHR | OP_CMP_GT
            | OP_CMP_EQ | OP_CMP_NE => {
                ins.src0 = map[ins.src0 as usize];
                ins.src1 = map[ins.src1 as usize];
            }
            OP_SELECT | OP_TERNLOG => {
                ins.src0 = map[ins.src0 as usize];
                ins.src1 = map[ins.src1 as usize];
                ins.src2 = map[ins.src2 as usize];
            }
            _ => {}
        }
        map[i] = out.emit(ins) as u8;
    }
    out.to_program()
}

fn rewrite_once(p: &OuroProgram, guard_mask: u32, guard_vals: &[i32; OURO_NUM_FIELDS]) -> Option<OuroProgram> {
    let n = p.num_insns as usize;
    let mut b = DagBuilder::new();
    let mut map = [0usize; OURO_MAX_INSNS];
    let mut expanded_mul = false;

    for i in 0..n {
        let ins = p.insns[i];
        let id = match ins.op {
            OP_LOAD_FIELD => {
                let c = (ins.imm as usize) & 7;
                if (guard_mask & (1u32 << (c as u32))) != 0 {
                    b.c(guard_vals[c])
                } else {
                    b.emit(ins)
                }
            }
            OP_CONST => b.c(ins.imm),
            OP_NOT => {
                let a = map[ins.src0 as usize];
                if let Some(ca) = as_const(&b, a) {
                    b.c(!ca)
                } else if b.insns[a].op == OP_NOT {
                    b.insns[a].src0 as usize
                } else {
                    b.un(OP_NOT, a)
                }
            }
            OP_TERNLOG => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                let c = map[ins.src2 as usize];
                let imm8 = (ins.imm as u32 & 0xFF) as u8;
                match (as_const(&b, a), as_const(&b, r), as_const(&b, c)) {
                    (Some(ca), Some(cr), Some(cc)) => {
                        b.c(eval_ternlog_u32(ca as u32, cr as u32, cc as u32, imm8) as i32)
                    }
                    _ => b.tern(a, r, c, imm8),
                }
            }
            OP_ADD => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                match (as_const(&b, a), as_const(&b, r)) {
                    (Some(ca), Some(cr)) => b.c(ca.wrapping_add(cr)),
                    (Some(0), _) => r,
                    (_, Some(0)) => a,
                    _ => b.bin(OP_ADD, a, r),
                }
            }
            OP_SUB => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    b.c(0)
                } else {
                    match (as_const(&b, a), as_const(&b, r)) {
                        (Some(ca), Some(cr)) => b.c(ca.wrapping_sub(cr)),
                        (_, Some(0)) => a,
                        _ => b.bin(OP_SUB, a, r),
                    }
                }
            }
            OP_MUL => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                match (as_const(&b, a), as_const(&b, r)) {
                    (Some(ca), Some(cr)) => b.c(ca.wrapping_mul(cr)),
                    (Some(0), _) | (_, Some(0)) => b.c(0),
                    (Some(1), _) => r,
                    (_, Some(1)) => a,
                    (Some(k), _) | (_, Some(k)) => {
                        let x = if as_const(&b, a).is_some() { r } else { a };
                        if k == -1 && b.len + 2 <= OURO_MAX_INSNS - (n - i) {
                            let z = b.c(0);
                            expanded_mul = true;
                            b.bin(OP_SUB, z, x)
                        } else if k > 1 && (k as u32).is_power_of_two() && b.len + 2 <= OURO_MAX_INSNS - (n - i) {
                            let sh = b.c((k as u32).trailing_zeros() as i32);
                            expanded_mul = true;
                            b.bin(OP_SHL, x, sh)
                        } else if k == 3 && !expanded_mul && b.len + 3 <= OURO_MAX_INSNS - (n - i) {
                            let sh = b.c(1);
                            let t = b.bin(OP_SHL, x, sh);
                            b.bin(OP_ADD, t, x)
                        } else if k == 5 && !expanded_mul && b.len + 3 <= OURO_MAX_INSNS - (n - i) {
                            let sh = b.c(2);
                            let t = b.bin(OP_SHL, x, sh);
                            b.bin(OP_ADD, t, x)
                        } else if k == 7 && !expanded_mul && b.len + 3 <= OURO_MAX_INSNS - (n - i) {
                            let sh = b.c(3);
                            let t = b.bin(OP_SHL, x, sh);
                            b.bin(OP_SUB, t, x)
                        } else if k == 9 && !expanded_mul && b.len + 3 <= OURO_MAX_INSNS - (n - i) {
                            let sh = b.c(3);
                            let t = b.bin(OP_SHL, x, sh);
                            b.bin(OP_ADD, t, x)
                        } else {
                            b.bin(OP_MUL, a, r)
                        }
                    }
                    _ => b.bin(OP_MUL, a, r),
                }
            }
            OP_AND => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    a
                } else {
                    match (as_const(&b, a), as_const(&b, r)) {
                        (Some(ca), Some(cr)) => b.c(ca & cr),
                        (Some(0), _) | (_, Some(0)) => b.c(0),
                        (Some(-1), _) => r,
                        (_, Some(-1)) => a,
                        _ => b.bin(OP_AND, a, r),
                    }
                }
            }
            OP_OR => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    a
                } else {
                    match (as_const(&b, a), as_const(&b, r)) {
                        (Some(ca), Some(cr)) => b.c(ca | cr),
                        (Some(0), _) => r,
                        (_, Some(0)) => a,
                        (Some(-1), _) | (_, Some(-1)) => b.c(-1),
                        _ => b.bin(OP_OR, a, r),
                    }
                }
            }
            OP_XOR => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    b.c(0)
                } else {
                    match (as_const(&b, a), as_const(&b, r)) {
                        (Some(ca), Some(cr)) => b.c(ca ^ cr),
                        (Some(0), _) => r,
                        (_, Some(0)) => a,
                        _ => b.bin(OP_XOR, a, r),
                    }
                }
            }
            OP_SHL => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                match (as_const(&b, a), as_const(&b, r)) {
                    (Some(ca), Some(cr)) => b.c(ca.wrapping_shl((cr as u32) & 31)),
                    (Some(0), _) => b.c(0),
                    (_, Some(cr)) if (cr & 31) == 0 => a,
                    _ => b.bin(OP_SHL, a, r),
                }
            }
            OP_SHR => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                match (as_const(&b, a), as_const(&b, r)) {
                    (Some(ca), Some(cr)) => b.c(((ca as u32).wrapping_shr((cr as u32) & 31)) as i32),
                    (Some(0), _) => b.c(0),
                    (_, Some(cr)) if (cr & 31) == 0 => a,
                    _ => b.bin(OP_SHR, a, r),
                }
            }
            OP_CMP_GT => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    b.c(0)
                } else if let (Some(ca), Some(cr)) = (as_const(&b, a), as_const(&b, r)) {
                    b.c(if ca > cr { 1 } else { 0 })
                } else {
                    b.bin(OP_CMP_GT, a, r)
                }
            }
            OP_CMP_EQ => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    b.c(1)
                } else if let (Some(ca), Some(cr)) = (as_const(&b, a), as_const(&b, r)) {
                    b.c(if ca == cr { 1 } else { 0 })
                } else {
                    b.bin(OP_CMP_EQ, a, r)
                }
            }
            OP_CMP_NE => {
                let a = map[ins.src0 as usize];
                let r = map[ins.src1 as usize];
                if a == r {
                    b.c(0)
                } else if let (Some(ca), Some(cr)) = (as_const(&b, a), as_const(&b, r)) {
                    b.c(if ca != cr { 1 } else { 0 })
                } else {
                    b.bin(OP_CMP_NE, a, r)
                }
            }
            OP_SELECT => {
                let cnd = map[ins.src0 as usize];
                let a = map[ins.src1 as usize];
                let r = map[ins.src2 as usize];
                if a == r {
                    a
                } else if let Some(cc) = as_const(&b, cnd) {
                    if cc != 0 { a } else { r }
                } else {
                    b.sel(cnd, a, r)
                }
            }
            OP_RET => b.emit(OuroInsn { op: OP_RET, src0: map[ins.src0 as usize] as u8, src1: 0, src2: 0, imm: 0 }),
            _ => b.emit(ins),
        };
        map[i] = id;
    }
    let tmp = b.to_program()?;
    dce_compact(&tmp)
}

pub fn superopt_to_fixpoint_ex(
    orig: &OuroProgram,
    guard_mask: u32,
    guard_vals: &[i32; OURO_NUM_FIELDS],
) -> (OuroProgram, TernlogSummary) {
    let mut cur = *orig;
    let mut cur_hash = compute_prog_hash(&cur);
    for _ in 0..8 {
        let Some(next) = rewrite_once(&cur, guard_mask, guard_vals) else {
            break;
        };
        let next_hash = compute_prog_hash(&next);
        if next_hash == cur_hash {
            break;
        }
        cur = next;
        cur_hash = next_hash;
    }
    // Now run the live exact VPTERNLOGD truth-table cone collapser!
    let (collapsed, tl_sum) = collapse_ternlog_cones(&cur);
    (collapsed, tl_sum)
}

pub fn superopt_to_fixpoint(
    orig: &OuroProgram,
    guard_mask: u32,
    guard_vals: &[i32; OURO_NUM_FIELDS],
) -> OuroProgram {
    superopt_to_fixpoint_ex(orig, guard_mask, guard_vals).0
}

pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15u64);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
    z ^ (z >> 31)
}

/// Formal Equivalence Gate: checks 8 boundary + 256 randomized 32-bit vectors
/// satisfying the discovered constant-column guard.
pub fn verify_evo_plan_inner(orig: &OuroProgram, plan: &EvoPlan) -> i32 {
    if verify_program_inner(orig) != OURO_OK || verify_program_inner(&plan.opt_prog) != OURO_OK {
        return OURO_ERR_UNVERIFIED;
    }
    if plan.tier != OURO_TIER_GENERIC && plan.tier != OURO_TIER_EVO_SPEC {
        return OURO_ERR_UNVERIFIED;
    }
    if plan.verified != 1 || plan.orig_prog_hash != compute_prog_hash(orig) {
        return OURO_ERR_UNVERIFIED;
    }
    if plan.plan_hash != compute_plan_hash(plan) {
        return OURO_ERR_UNVERIFIED;
    }
    const EDGES: [i32; 8] = [0, 1, -1, 7, -42, 0x5555_5555, i32::MAX, i32::MIN];
    let mut rng = plan.plan_hash ^ 0xA5A5_5A5A_1234_5678u64;
    for s in 0..264usize {
        let mut cols = [0i32; OURO_NUM_FIELDS];
        for c in 0..OURO_NUM_FIELDS {
            if (plan.guard_col_mask & (1u32 << (c as u32))) != 0 {
                cols[c] = plan.guard_vals[c];
            } else if s < 8 {
                cols[c] = EDGES[(s + c) & 7];
            } else {
                cols[c] = splitmix64(&mut rng) as i32;
            }
        }
        let expected = eval_dag_values(orig, &cols);
        let actual = eval_dag_values(&plan.opt_prog, &cols);
        if expected != actual {
            return OURO_ERR_UNVERIFIED;
        }
    }
    OURO_OK
}

pub fn make_generic_plan(orig: &OuroProgram) -> EvoPlan {
    let mut clean = *orig;
    clean.live_col_mask = compute_live_col_mask(&clean);
    clean.prog_hash = compute_prog_hash(&clean);
    clean.verified = if verify_program_inner(&clean) == OURO_OK { 1 } else { 0 };

    // Always try guardless exact VPTERNLOGD collapse even on pure chaos!
    let guard_vals = [0i32; OURO_NUM_FIELDS];
    let (opt_prog, tl_sum) = if clean.verified == 1 {
        superopt_to_fixpoint_ex(&clean, 0, &guard_vals)
    } else {
        (clean, TernlogSummary::default())
    };
    let use_tl = tl_sum.count > 0 && opt_prog.num_insns < clean.num_insns;
    let final_opt = if use_tl { opt_prog } else { clean };
    let flags = if use_tl { OURO_EVO_FLAG_TERNLOG } else { OURO_EVO_FLAG_NONE };

    let mut pl = EvoPlan::default();
    pl.tier = if use_tl { OURO_TIER_EVO_SPEC } else { OURO_TIER_GENERIC };
    pl.flags = flags;
    pl.orig_live_mask = clean.live_col_mask;
    pl.opt_live_mask = final_opt.live_col_mask;
    pl.orig_insns = clean.num_insns;
    pl.opt_insns = final_opt.num_insns;
    pl.orig_prog_hash = clean.prog_hash;
    pl.ternlog_count = if use_tl { tl_sum.count } else { 0 };
    pl.ternlog_ops_saved = if use_tl { tl_sum.ops_saved } else { 0 };
    pl.ternlog_imms = if use_tl { tl_sum.imms } else { [0; 8] };
    pl.opt_prog = final_opt;
    pl.verified = final_opt.verified;
    pl.plan_hash = compute_plan_hash(&pl);
    pl
}

pub fn profile_and_build_plan(orig: &OuroProgram, batch: &OuroSoABatch, sample_count: usize) -> EvoPlan {
    if verify_program_inner(orig) != OURO_OK {
        return EvoPlan::default();
    }
    let live_mask = compute_live_col_mask(orig);
    let n = sample_count.min(batch.len).min(OURO_EVO_SAMPLE_LEN);
    if n == 0 {
        return make_generic_plan(orig);
    }

    let mut guard_col_mask = 0u32;
    let mut guard_vals = [0i32; OURO_NUM_FIELDS];
    for c in 0..OURO_NUM_FIELDS {
        if (live_mask & (1u32 << (c as u32))) == 0 || batch.cols[c].is_null() {
            continue;
        }
        let col_slice = unsafe { slice::from_raw_parts(batch.cols[c], n) };
        let (k, pct) = find_dominant_const(col_slice);
        if pct >= INV_THRESHOLD_PCT_X100 {
            guard_col_mask |= 1u32 << (c as u32);
            guard_vals[c] = k;
        }
    }

    // Automatic sparse root predicate detection: root is SELECT(cond, then_val, CONST(0))
    let mut flags = OURO_EVO_FLAG_NONE;
    let mut sparse_pred_col_mask = 0u32;
    let mut sparse_pct_x100 = 0u32;
    let rn = orig.num_insns as usize;
    if rn >= 2 && orig.insns[rn - 1].op == OP_RET {
        let root_id = orig.insns[rn - 1].src0 as usize;
        let root_ins = orig.insns[root_id];
        if root_ins.op == OP_SELECT && orig.insns[root_ins.src2 as usize].op == OP_CONST && orig.insns[root_ins.src2 as usize].imm == 0 {
            let cond_id = root_ins.src0 as usize;
            let pred_cols = node_col_deps(orig, cond_id);
            let mut all_valid = true;
            for c in 0..OURO_NUM_FIELDS {
                if (pred_cols & (1u32 << (c as u32))) != 0 && batch.cols[c].is_null() {
                    all_valid = false;
                }
            }
            if all_valid {
                let mut zero_hits = 0usize;
                for i in 0..n {
                    let mut row = [0i32; OURO_NUM_FIELDS];
                    for c in 0..OURO_NUM_FIELDS {
                        if (pred_cols & (1u32 << (c as u32))) != 0 {
                            row[c] = unsafe { *batch.cols[c].add(i) };
                        }
                    }
                    if eval_node_value(orig, cond_id, &row) == 0 {
                        zero_hits += 1;
                    }
                }
                sparse_pct_x100 = ((zero_hits as u64) * 10000u64 / (n as u64)) as u32;
                if sparse_pct_x100 >= INV_THRESHOLD_PCT_X100 {
                    flags |= OURO_EVO_FLAG_SPARSE_SKIP;
                    sparse_pred_col_mask = pred_cols;
                }
            }
        }
    }

    if guard_col_mask != 0 {
        flags |= OURO_EVO_FLAG_CONST_COLS;
    }

    let (opt_prog, tl_sum) = superopt_to_fixpoint_ex(orig, guard_col_mask, &guard_vals);
    if tl_sum.count > 0 {
        flags |= OURO_EVO_FLAG_TERNLOG;
    }

    let mut pl = EvoPlan {
        tier: if flags != 0 || opt_prog.num_insns < orig.num_insns {
            OURO_TIER_EVO_SPEC
        } else {
            OURO_TIER_GENERIC
        },
        flags,
        guard_col_mask,
        sparse_pred_col_mask,
        guard_vals,
        sparse_pct_x100,
        orig_live_mask: live_mask,
        opt_live_mask: opt_prog.live_col_mask,
        orig_insns: orig.num_insns,
        opt_insns: opt_prog.num_insns,
        verified: 1,
        orig_prog_hash: compute_prog_hash(orig),
        plan_hash: 0,
        ternlog_count: tl_sum.count,
        ternlog_ops_saved: tl_sum.ops_saved,
        ternlog_imms: tl_sum.imms,
        reserved: [0; 6],
        opt_prog,
    };
    pl.plan_hash = compute_plan_hash(&pl);
    if verify_evo_plan_inner(orig, &pl) != OURO_OK {
        return make_generic_plan(orig);
    }
    pl
}

#[no_mangle]
pub extern "C" fn ouro_verify_program(prog: *const OuroProgram) -> i32 {
    if prog.is_null() { return OURO_ERR_NULL_PTR; }
    if (prog as usize) % align_of::<OuroProgram>() != 0 { return OURO_ERR_MISALIGNED; }
    verify_program_inner(unsafe { &*prog })
}

#[no_mangle]
pub extern "C" fn ouro_finalize_program(prog: *mut OuroProgram) -> i32 {
    if prog.is_null() { return OURO_ERR_NULL_PTR; }
    if (prog as usize) % align_of::<OuroProgram>() != 0 { return OURO_ERR_MISALIGNED; }
    let p = unsafe { &mut *prog };
    if verify_program_inner(p) != OURO_OK {
        p.verified = 0;
        return OURO_ERR_INVALID_DAG;
    }
    p.live_col_mask = compute_live_col_mask(p);
    p.prog_hash = compute_prog_hash(p);
    p.verified = 1;
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_eval_dag_i32(
    prog: *const OuroProgram,
    batch: *const OuroSoABatch,
    idx: usize,
    out_value: *mut i32,
) -> i32 {
    if prog.is_null() || batch.is_null() || out_value.is_null() { return OURO_ERR_NULL_PTR; }
    if (prog as usize) % align_of::<OuroProgram>() != 0 || (batch as usize) % align_of::<OuroSoABatch>() != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let p = unsafe { &*prog };
    let b = unsafe { &*batch };
    if idx >= b.len || verify_program_inner(p) != OURO_OK { return OURO_ERR_INVALID_DAG; }
    let live = compute_live_col_mask(p);
    let mut row = [0i32; OURO_NUM_FIELDS];
    for c in 0..OURO_NUM_FIELDS {
        if (live & (1u32 << (c as u32))) != 0 {
            if b.cols[c].is_null() { return OURO_ERR_NULL_PTR; }
            row[c] = unsafe { *b.cols[c].add(idx) };
        }
    }
    unsafe { *out_value = eval_dag_values(p, &row) };
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_profile_dag(
    prog: *const OuroProgram,
    batch: *const OuroSoABatch,
    sample_count: usize,
    out_plan: *mut EvoPlan,
) -> i32 {
    if prog.is_null() || batch.is_null() || out_plan.is_null() { return OURO_ERR_NULL_PTR; }
    if (prog as usize) % align_of::<OuroProgram>() != 0
        || (batch as usize) % align_of::<OuroSoABatch>() != 0
        || (out_plan as usize) % align_of::<EvoPlan>() != 0
    {
        return OURO_ERR_MISALIGNED;
    }
    let pl = profile_and_build_plan(unsafe { &*prog }, unsafe { &*batch }, sample_count);
    unsafe { *out_plan = pl };
    OURO_OK
}

#[no_mangle]
pub extern "C" fn ouro_superopt_dag(
    prog: *const OuroProgram,
    in_out_plan: *mut EvoPlan,
) -> i32 {
    if prog.is_null() || in_out_plan.is_null() { return OURO_ERR_NULL_PTR; }
    if (prog as usize) % align_of::<OuroProgram>() != 0 || (in_out_plan as usize) % align_of::<EvoPlan>() != 0 {
        return OURO_ERR_MISALIGNED;
    }
    let orig = unsafe { &*prog };
    let pl = unsafe { &mut *in_out_plan };
    if verify_program_inner(orig) != OURO_OK { return OURO_ERR_INVALID_DAG; }
    let (opt, tl_sum) = superopt_to_fixpoint_ex(orig, pl.guard_col_mask, &pl.guard_vals);
    if tl_sum.count > 0 {
        pl.flags |= OURO_EVO_FLAG_TERNLOG;
        pl.tier = OURO_TIER_EVO_SPEC;
    } else if pl.tier == 0 {
        pl.tier = OURO_TIER_GENERIC;
    }
    pl.orig_live_mask = compute_live_col_mask(orig);
    pl.opt_live_mask = opt.live_col_mask;
    pl.orig_insns = orig.num_insns;
    pl.opt_insns = opt.num_insns;
    pl.orig_prog_hash = compute_prog_hash(orig);
    pl.ternlog_count = tl_sum.count;
    pl.ternlog_ops_saved = tl_sum.ops_saved;
    pl.ternlog_imms = tl_sum.imms;
    pl.opt_prog = opt;
    pl.verified = 1;
    pl.plan_hash = compute_plan_hash(pl);
    verify_evo_plan_inner(orig, pl)
}

#[no_mangle]
pub extern "C" fn ouro_verify_evo_plan(
    orig_prog: *const OuroProgram,
    plan: *const EvoPlan,
) -> i32 {
    if orig_prog.is_null() || plan.is_null() { return OURO_ERR_NULL_PTR; }
    if (orig_prog as usize) % align_of::<OuroProgram>() != 0 || (plan as usize) % align_of::<EvoPlan>() != 0 {
        return OURO_ERR_MISALIGNED;
    }
    verify_evo_plan_inner(unsafe { &*orig_prog }, unsafe { &*plan })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_dag2() -> OuroProgram {
        let mut b = DagBuilder::new();
        let f0 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 0, ..Default::default() });
        let f1 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 1, ..Default::default() });
        let f2 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 2, ..Default::default() });
        let f3 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 3, ..Default::default() });
        let f4 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 4, ..Default::default() });
        let f5 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 5, ..Default::default() });
        let m0 = b.bin(OP_MUL, f0, f1);
        let m1 = b.bin(OP_MUL, f2, f3);
        let s  = b.bin(OP_ADD, m0, m1);
        let d  = b.bin(OP_SUB, f4, f5);
        let x  = b.bin(OP_XOR, s, d);
        b.emit(OuroInsn { op: OP_RET, src0: x as u8, ..Default::default() });
        b.to_program().unwrap()
    }

    fn mk_chaos1() -> OuroProgram {
        // ((f0 & f1) | (~f0 & f2)) ^ (((f3 & f4) | (f4 & f5) | (f3 & f5)) + ((f6 ^ f7) | (f6 & ~f1)))
        let mut b = DagBuilder::new();
        let f0 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 0, ..Default::default() });
        let f1 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 1, ..Default::default() });
        let f2 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 2, ..Default::default() });
        let f3 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 3, ..Default::default() });
        let f4 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 4, ..Default::default() });
        let f5 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 5, ..Default::default() });
        let f6 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 6, ..Default::default() });
        let f7 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 7, ..Default::default() });
        let nf0 = b.un(OP_NOT, f0);
        let c1a = b.bin(OP_AND, f0, f1);
        let c1b = b.bin(OP_AND, nf0, f2);
        let c1  = b.bin(OP_OR, c1a, c1b);
        let c2a = b.bin(OP_AND, f3, f4);
        let c2b = b.bin(OP_AND, f4, f5);
        let c2c = b.bin(OP_AND, f3, f5);
        let c2d = b.bin(OP_OR, c2a, c2b);
        let c2  = b.bin(OP_OR, c2d, c2c);
        let nf1 = b.un(OP_NOT, f1);
        let c3a = b.bin(OP_XOR, f6, f7);
        let c3b = b.bin(OP_AND, f6, nf1);
        let c3  = b.bin(OP_OR, c3a, c3b);
        let sum = b.bin(OP_ADD, c2, c3);
        let out = b.bin(OP_XOR, c1, sum);
        b.emit(OuroInsn { op: OP_RET, src0: out as u8, ..Default::default() });
        b.to_program().unwrap()
    }

    fn mk_chaos2() -> OuroProgram {
        // Deep SHA-style Ch + Maj + Parity Chain (5 bitwise cones, 23 bitwise ops -> 5 ternlogs!)
        let mut b = DagBuilder::new();
        let f0 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 0, ..Default::default() });
        let f1 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 1, ..Default::default() });
        let f2 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 2, ..Default::default() });
        let f3 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 3, ..Default::default() });
        let f4 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 4, ..Default::default() });
        let f5 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 5, ..Default::default() });
        let f6 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 6, ..Default::default() });
        let f7 = b.emit(OuroInsn { op: OP_LOAD_FIELD, imm: 7, ..Default::default() });
        // ch1 = (f0 & f1) ^ (~f0 & f2)
        let nf0 = b.un(OP_NOT, f0);
        let t1 = b.bin(OP_AND, f0, f1);
        let t2 = b.bin(OP_AND, nf0, f2);
        let ch1 = b.bin(OP_XOR, t1, t2);
        // maj1 = (f3 & f4) ^ (f3 & f5) ^ (f4 & f5)
        let m1a = b.bin(OP_AND, f3, f4);
        let m1b = b.bin(OP_AND, f3, f5);
        let m1c = b.bin(OP_AND, f4, f5);
        let m1d = b.bin(OP_XOR, m1a, m1b);
        let maj1 = b.bin(OP_XOR, m1d, m1c);
        // ch2 = (f6 & f7) ^ (~f6 & f0)
        let nf6 = b.un(OP_NOT, f6);
        let t3 = b.bin(OP_AND, f6, f7);
        let t4 = b.bin(OP_AND, nf6, f0);
        let ch2 = b.bin(OP_XOR, t3, t4);
        // maj2 = (f1 & f2) ^ (f1 & f6) ^ (f2 & f6)
        let m2a = b.bin(OP_AND, f1, f2);
        let m2b = b.bin(OP_AND, f1, f6);
        let m2c = b.bin(OP_AND, f2, f6);
        let m2d = b.bin(OP_XOR, m2a, m2b);
        let maj2 = b.bin(OP_XOR, m2d, m2c);
        let s1 = b.bin(OP_ADD, ch1, maj1);
        let s2 = b.bin(OP_ADD, ch2, maj2);
        // par = (s1 ^ s2) ^ (s1 & ~f7) ^ (s2 | f7)
        let nf7 = b.un(OP_NOT, f7);
        let p1 = b.bin(OP_XOR, s1, s2);
        let p2 = b.bin(OP_AND, s1, nf7);
        let p3 = b.bin(OP_OR, s2, f7);
        let p4 = b.bin(OP_XOR, p1, p2);
        let par = b.bin(OP_XOR, p4, p3);
        b.emit(OuroInsn { op: OP_RET, src0: par as u8, ..Default::default() });
        b.to_program().unwrap()
    }

    #[test]
    fn superopts_dag2_strength_reduce_and_dce() {
        let orig = mk_dag2();
        let mut vals = [0i32; OURO_NUM_FIELDS];
        vals[1] = 7;
        vals[3] = 0;
        let mask = (1u32 << 1) | (1u32 << 3);
        let opt = superopt_to_fixpoint(&orig, mask, &vals);
        assert_eq!(opt.live_col_mask & (1u32 << 2), 0, "f2 must be dead-load eliminated");
        let mut pl = make_generic_plan(&orig);
        pl.tier = OURO_TIER_EVO_SPEC;
        pl.flags = OURO_EVO_FLAG_CONST_COLS;
        pl.guard_col_mask = mask;
        pl.guard_vals = vals;
        pl.opt_prog = opt;
        pl.opt_live_mask = opt.live_col_mask;
        pl.opt_insns = opt.num_insns;
        pl.plan_hash = compute_plan_hash(&pl);
        assert_eq!(verify_evo_plan_inner(&orig, &pl), OURO_OK);
    }

    #[test]
    fn collapses_chaos1_into_three_vpternlogd() {
        let orig = mk_chaos1();
        let pl = make_generic_plan(&orig);
        assert_eq!(pl.ternlog_count, 3, "expected 3 VPTERNLOGD cones");
        assert_eq!(pl.ternlog_imms[0], 0xCA, "mux imm8 must be 0xCA");
        assert_eq!(pl.ternlog_imms[1], 0xE8, "maj imm8 must be 0xE8");
        assert_eq!(pl.ternlog_imms[2], 0x6E, "mix imm8 (f1,f6,f7) must be 0x6E");
        assert!(pl.opt_insns < pl.orig_insns);
        assert_eq!(pl.guard_col_mask, 0);
        assert_eq!(verify_evo_plan_inner(&orig, &pl), OURO_OK);
    }

    #[test]
    fn collapses_chaos2_into_five_vpternlogd() {
        let orig = mk_chaos2();
        let pl = make_generic_plan(&orig);
        assert_eq!(pl.ternlog_count, 5, "expected 5 VPTERNLOGD cones");
        assert!(pl.ternlog_ops_saved >= 16);
        assert_eq!(verify_evo_plan_inner(&orig, &pl), OURO_OK);
    }

    #[test]
    fn rejects_tampered_plan() {
        let orig = mk_dag2();
        let mut pl = make_generic_plan(&orig);
        pl.opt_prog.insns[0].imm = 5;
        assert_eq!(verify_evo_plan_inner(&orig, &pl), OURO_ERR_UNVERIFIED);
    }
}
