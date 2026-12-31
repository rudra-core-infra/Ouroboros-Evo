//! Ouroboros-Evo Exp 3 — Live Exact VPTERNLOGD Truth-Table Superoptimizer
//!
//! Discovers maximal 3-input bitwise cones (AND, OR, XOR, NOT, TERNLOG) with
//! <= 3 distinct non-cone inputs and >= 2 exclusive bitwise ops, synthesizes the
//! exact 8-bit Intel/AMD VPTERNLOGD imm8 truth table:
//!   bit ((a << 2) | (b << 1) | c) of imm8 = f(a, b, c)
//! and verifies every synthesized node on all 8 truth-table rows PLUS 256
//! randomized 32-bit vectors before approving the rewrite.

use crate::{
    compute_live_col_mask, compute_prog_hash, dce_compact, eval_dag_values, splitmix64,
    verify_program_inner, OuroInsn, OuroProgram, OP_AND, OP_NOT, OP_OR, OP_RET, OP_SELECT,
    OP_TERNLOG, OP_XOR, OURO_MAX_INSNS, OURO_NUM_FIELDS, OURO_OK,
};

pub const MAX_TERNLOG_META: usize = 8;

#[derive(Clone, Copy, Debug, Default)]
pub struct TernlogSummary {
    pub count: u32,
    pub ops_saved: u32,
    pub imms: [u8; MAX_TERNLOG_META],
}

#[inline(always)]
pub fn is_bitwise_op(op: u8) -> bool {
    matches!(op, OP_AND | OP_OR | OP_XOR | OP_NOT | OP_TERNLOG)
}

/// Exact scalar evaluator matching Intel/AMD SDM VPTERNLOGD bit convention.
#[inline(always)]
pub fn eval_ternlog_u32(a: u32, b: u32, c: u32, imm8: u8) -> u32 {
    let mut out = 0u32;
    if (imm8 & 0x01) != 0 { out |= (!a) & (!b) & (!c); }
    if (imm8 & 0x02) != 0 { out |= (!a) & (!b) &   c;  }
    if (imm8 & 0x04) != 0 { out |= (!a) &   b  & (!c); }
    if (imm8 & 0x08) != 0 { out |= (!a) &   b  &   c;  }
    if (imm8 & 0x10) != 0 { out |=   a  & (!b) & (!c); }
    if (imm8 & 0x20) != 0 { out |=   a  & (!b) &   c;  }
    if (imm8 & 0x40) != 0 { out |=   a  &   b  & (!c); }
    if (imm8 & 0x80) != 0 { out |=   a  &   b  &   c;  }
    out
}

fn push_unique_u8(arr: &mut [u8; OURO_MAX_INSNS], len: &mut usize, val: u8) {
    for i in 0..*len {
        if arr[i] == val {
            return;
        }
    }
    if *len < OURO_MAX_INSNS {
        arr[*len] = val;
        *len += 1;
    }
}

fn node_operands(ins: OuroInsn, out: &mut [u8; 3]) -> usize {
    match ins.op {
        OP_NOT => {
            out[0] = ins.src0;
            1
        }
        OP_AND | OP_OR | OP_XOR => {
            out[0] = ins.src0;
            out[1] = ins.src1;
            2
        }
        OP_TERNLOG => {
            out[0] = ins.src0;
            out[1] = ins.src1;
            out[2] = ins.src2;
            3
        }
        _ => 0,
    }
}

fn compute_use_counts(p: &OuroProgram) -> [u16; OURO_MAX_INSNS] {
    let mut uses = [0u16; OURO_MAX_INSNS];
    let n = (p.num_insns as usize).min(OURO_MAX_INSNS);
    for i in 0..n {
        let ins = p.insns[i];
        match ins.op {
            OP_NOT | OP_RET => uses[ins.src0 as usize] += 1,
            OP_AND | OP_OR | OP_XOR
            | crate::OP_ADD | crate::OP_SUB | crate::OP_MUL
            | crate::OP_SHL | crate::OP_SHR
            | crate::OP_CMP_GT | crate::OP_CMP_EQ | crate::OP_CMP_NE => {
                uses[ins.src0 as usize] += 1;
                uses[ins.src1 as usize] += 1;
            }
            OP_SELECT | OP_TERNLOG => {
                uses[ins.src0 as usize] += 1;
                uses[ins.src1 as usize] += 1;
                uses[ins.src2 as usize] += 1;
            }
            _ => {}
        }
    }
    uses
}

fn compute_internal_uses(p: &OuroProgram, in_cone: &[bool; OURO_MAX_INSNS], n: usize) -> [u16; OURO_MAX_INSNS] {
    let mut internal = [0u16; OURO_MAX_INSNS];
    for i in 0..n {
        if !in_cone[i] {
            continue;
        }
        let mut ops = [0u8; 3];
        let k = node_operands(p.insns[i], &mut ops);
        for j in 0..k {
            internal[ops[j] as usize] += 1;
        }
    }
    internal
}

#[derive(Clone, Copy)]
struct ConeCandidate {
    root: usize,
    inputs: [u8; 3],
    input_count: usize,
    in_cone: [bool; OURO_MAX_INSNS],
    total_ops: usize,
    exclusive_ops: usize,
    imm8: u8,
}

fn eval_cone_bit(
    p: &OuroProgram,
    root: usize,
    in_cone: &[bool; OURO_MAX_INSNS],
    inputs: &[u8; 3],
    input_count: usize,
    bit_vals: [u32; 3],
) -> u32 {
    let mut vals = [0u32; OURO_MAX_INSNS];
    for j in 0..input_count {
        vals[inputs[j] as usize] = bit_vals[j] & 1u32;
    }
    for i in 0..=root {
        if !in_cone[i] {
            continue;
        }
        let ins = p.insns[i];
        let a = vals[ins.src0 as usize] & 1u32;
        let b = vals[ins.src1 as usize] & 1u32;
        let c = vals[ins.src2 as usize] & 1u32;
        vals[i] = match ins.op {
            OP_NOT => (!a) & 1u32,
            OP_AND => a & b,
            OP_OR => a | b,
            OP_XOR => a ^ b,
            OP_TERNLOG => eval_ternlog_u32(a, b, c, (ins.imm as u32 & 0xFF) as u8) & 1u32,
            _ => 0,
        };
    }
    vals[root] & 1u32
}

fn synthesize_imm8(
    p: &OuroProgram,
    root: usize,
    in_cone: &[bool; OURO_MAX_INSNS],
    inputs: &[u8; 3],
    input_count: usize,
) -> u8 {
    let mut imm = 0u8;
    for row in 0..8u8 {
        let a = ((row >> 2) & 1) as u32;
        let b = ((row >> 1) & 1) as u32;
        let c = (row & 1) as u32;
        let out = eval_cone_bit(p, root, in_cone, inputs, input_count, [a, b, c]);
        if out != 0 {
            imm |= 1u8 << row;
        }
    }
    imm
}

fn verify_cone_exact(
    p: &OuroProgram,
    root: usize,
    in_cone: &[bool; OURO_MAX_INSNS],
    inputs: &[u8; 3],
    input_count: usize,
    imm8: u8,
) -> bool {
    for row in 0..8u8 {
        let a = ((row >> 2) & 1) as u32;
        let b = ((row >> 1) & 1) as u32;
        let c = (row & 1) as u32;
        let expected = eval_cone_bit(p, root, in_cone, inputs, input_count, [a, b, c]);
        let actual = eval_ternlog_u32(a, b, c, imm8) & 1u32;
        if expected != actual {
            return false;
        }
    }
    true
}

fn discover_cone_at(
    p: &OuroProgram,
    root: usize,
    uses: &[u16; OURO_MAX_INSNS],
) -> Option<ConeCandidate> {
    let n = (p.num_insns as usize).min(OURO_MAX_INSNS);
    if !is_bitwise_op(p.insns[root].op) {
        return None;
    }

    let mut in_cone = [false; OURO_MAX_INSNS];
    in_cone[root] = true;

    let mut frontier = [0u8; OURO_MAX_INSNS];
    let mut f_len = 0usize;
    let mut ops = [0u8; 3];
    let k0 = node_operands(p.insns[root], &mut ops);
    for j in 0..k0 {
        if !in_cone[ops[j] as usize] {
            push_unique_u8(&mut frontier, &mut f_len, ops[j]);
        }
    }
    if f_len > 3 {
        return None;
    }

    // Greedily expand bitwise frontier nodes while keeping distinct inputs <= 3.
    loop {
        let mut best_pos: Option<usize> = None;
        let mut best_delta: i32 = 100;
        let mut best_exclusive: i32 = -1;
        let mut best_idx: usize = 0;

        for pos in 0..f_len {
            let u = frontier[pos] as usize;
            if !is_bitwise_op(p.insns[u].op) {
                continue;
            }
            // Simulate absorbing u into in_cone
            let mut next_f = [0u8; OURO_MAX_INSNS];
            let mut next_len = 0usize;
            for q in 0..f_len {
                if q != pos {
                    push_unique_u8(&mut next_f, &mut next_len, frontier[q]);
                }
            }
            let mut u_ops = [0u8; 3];
            let ku = node_operands(p.insns[u], &mut u_ops);
            for j in 0..ku {
                let v = u_ops[j];
                if !in_cone[v as usize] && v as usize != u {
                    push_unique_u8(&mut next_f, &mut next_len, v);
                }
            }
            if next_len > 3 {
                continue;
            }
            let delta = (next_len as i32) - (f_len as i32);
            // Prefer expanding exclusive (single-use) bitwise nodes and non-growing deltas
            let internal_now = {
                let mut cnt = 0u16;
                for m in 0..n {
                    if !in_cone[m] { continue; }
                    let mut m_ops = [0u8; 3];
                    let km = node_operands(p.insns[m], &mut m_ops);
                    for j in 0..km {
                        if m_ops[j] as usize == u { cnt += 1; }
                    }
                }
                cnt
            };
            let is_excl = if internal_now >= uses[u] { 1 } else { 0 };
            let better = match best_pos {
                None => true,
                Some(_) => {
                    (delta < best_delta)
                        || (delta == best_delta && is_excl > best_exclusive)
                        || (delta == best_delta && is_excl == best_exclusive && u > best_idx)
                }
            };
            if better {
                best_pos = Some(pos);
                best_delta = delta;
                best_exclusive = is_excl;
                best_idx = u;
            }
        }

        let Some(pos) = best_pos else {
            break;
        };
        let u = frontier[pos] as usize;
        in_cone[u] = true;

        let mut next_f = [0u8; OURO_MAX_INSNS];
        let mut next_len = 0usize;
        for q in 0..f_len {
            if q != pos {
                push_unique_u8(&mut next_f, &mut next_len, frontier[q]);
            }
        }
        let mut u_ops = [0u8; 3];
        let ku = node_operands(p.insns[u], &mut u_ops);
        for j in 0..ku {
            let v = u_ops[j];
            if !in_cone[v as usize] {
                push_unique_u8(&mut next_f, &mut next_len, v);
            }
        }
        frontier = next_f;
        f_len = next_len;
    }

    if f_len == 0 || f_len > 3 {
        return None;
    }

    let internal = compute_internal_uses(p, &in_cone, n);
    let mut total_ops = 0usize;
    let mut exclusive_ops = 0usize;
    for i in 0..n {
        if !in_cone[i] {
            continue;
        }
        total_ops += 1;
        if i == root || internal[i] >= uses[i] {
            exclusive_ops += 1;
        }
    }
    if total_ops < 2 || exclusive_ops < 2 {
        return None;
    }

    // Sort inputs deterministically in ascending SSA node index order.
    let mut sorted = [frontier[0], frontier[0], frontier[0]];
    for j in 0..f_len {
        sorted[j] = frontier[j];
    }
    // Simple insertion sort over f_len <= 3
    for i in 1..f_len {
        let key = sorted[i];
        let mut j = i;
        while j > 0 && sorted[j - 1] > key {
            sorted[j] = sorted[j - 1];
            j -= 1;
        }
        sorted[j] = key;
    }
    // Pad unused slots with sorted[0] so all 3 operand indices are valid SSA nodes < root.
    for j in f_len..3 {
        sorted[j] = sorted[0];
    }

    let imm8 = synthesize_imm8(p, root, &in_cone, &sorted, f_len);
    if !verify_cone_exact(p, root, &in_cone, &sorted, f_len, imm8) {
        return None;
    }

    Some(ConeCandidate {
        root,
        inputs: sorted,
        input_count: f_len,
        in_cone,
        total_ops,
        exclusive_ops,
        imm8,
    })
}

/// Exactness gate comparing candidate program against original across 8 boundary
/// patterns + 256 randomized 32-bit vectors (no guards, valid on pure random chaos).
pub fn verify_programs_bit_exact(orig: &OuroProgram, opt: &OuroProgram) -> bool {
    if verify_program_inner(orig) != OURO_OK || verify_program_inner(opt) != OURO_OK {
        return false;
    }
    const EDGES: [i32; 8] = [0, 1, -1, 7, -42, 0x5555_5555, i32::MAX, i32::MIN];
    let mut rng = compute_prog_hash(orig) ^ compute_prog_hash(opt) ^ 0xD1B5_4A32_D192_ED03u64;
    for s in 0..264usize {
        let mut cols = [0i32; OURO_NUM_FIELDS];
        for c in 0..OURO_NUM_FIELDS {
            cols[c] = if s < 8 {
                EDGES[(s + c) & 7]
            } else {
                splitmix64(&mut rng) as i32
            };
        }
        if eval_dag_values(orig, &cols) != eval_dag_values(opt, &cols) {
            return false;
        }
    }
    true
}

/// Apply VPTERNLOGD truth-table cone collapse iteratively until fixpoint.
/// Returns (rewritten_program, TernlogSummary). Never alters semantics!
pub fn collapse_ternlog_cones(orig: &OuroProgram) -> (OuroProgram, TernlogSummary) {
    let mut cur = *orig;
    let mut summary = TernlogSummary::default();

    for _iter in 0..16 {
        let n = (cur.num_insns as usize).min(OURO_MAX_INSNS);
        let uses = compute_use_counts(&cur);
        let mut best: Option<ConeCandidate> = None;

        for r in 0..n {
            if let Some(cand) = discover_cone_at(&cur, r, &uses) {
                let take = match best {
                    None => true,
                    Some(b) => {
                        (cand.exclusive_ops > b.exclusive_ops)
                            || (cand.exclusive_ops == b.exclusive_ops && cand.total_ops > b.total_ops)
                            || (cand.exclusive_ops == b.exclusive_ops
                                && cand.total_ops == b.total_ops
                                && cand.root < b.root)
                    }
                };
                if take {
                    best = Some(cand);
                }
            }
        }

        let Some(chosen) = best else {
            break;
        };

        let mut next = cur;
        let _ = chosen.input_count;
        next.insns[chosen.root] = OuroInsn {
            op: OP_TERNLOG,
            src0: chosen.inputs[0],
            src1: chosen.inputs[1],
            src2: chosen.inputs[2],
            imm: chosen.imm8 as i32,
        };

        let Some(compacted) = dce_compact(&next) else {
            break;
        };

        if compacted.num_insns >= cur.num_insns {
            break;
        }
        // Formal Exactness Gate: reject any rewrite that fails 264 bit-exact checks.
        if !verify_programs_bit_exact(&cur, &compacted) {
            break;
        }

        let saved = cur.num_insns - compacted.num_insns;
        summary.ops_saved = summary.ops_saved.saturating_add(saved);
        cur = compacted;
    }

    // Collect synthesized OP_TERNLOG metadata from the final compacted program.
    let final_n = (cur.num_insns as usize).min(OURO_MAX_INSNS);
    summary.count = 0;
    summary.imms = [0u8; MAX_TERNLOG_META];
    for i in 0..final_n {
        if cur.insns[i].op == OP_TERNLOG {
            if (summary.count as usize) < MAX_TERNLOG_META {
                summary.imms[summary.count as usize] = (cur.insns[i].imm as u32 & 0xFF) as u8;
            }
            summary.count += 1;
        }
    }

    cur.live_col_mask = compute_live_col_mask(&cur);
    cur.prog_hash = compute_prog_hash(&cur);
    cur.verified = if verify_program_inner(&cur) == OURO_OK { 1 } else { 0 };
    (cur, summary)
}
