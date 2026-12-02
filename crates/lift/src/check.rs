//! Structural post-condition (spec 10 §4, SPIR-V 1.6 §2.11), run after every structurisation. Constructs are
//! computed from structural dominance (header → merge / continue edges included): a header's construct is every reachable block it dominates that its merge (and, for a
//! loop, its continue target) does not. The first failing rule is reported as [`LiftError::StructureCheck`].
//!
//! - R1 every header has exactly one merge instruction, and it fits its terminator (selection: conditional branch or
//!   switch; loop: branch or conditional branch).
//! - R2 a block is the merge of at most one header; a merge or continue target is never its header's own block.
//! - R3 loops: the header dominates the continue target, the continue target is the only back-edge source (and, when
//!   reachable, has one), merge ≠ continue; every header strictly dominates its reachable merge block.
//! - R4 every block of a construct is dominated by its header and entered only from inside the construct.
//! - R5 edges leaving a construct go to its merge, its continue target (loops), or the innermost loop's merge (break)
//!   or continue target.
//! - R6 a conditional branch with two distinct targets outside a header is a loop break or continue.
//! - R7 every back edge targets a loop header.

use crate::cfg::{self, DomTree};
use crate::config::LiftError;
use crate::ir::{Function, Merge, Terminator};

fn fail(rule: u8, block: usize) -> LiftError {
    LiftError::StructureCheck { rule, block: block as u32 }
}

struct Construct {
    header: usize,
    merge: usize,
    cont: Option<usize>,
    blocks: Vec<bool>,
    size: usize,
}

fn constructs(func: &Function, dom: &DomTree) -> Vec<Construct> {
    let n = func.blocks.len();
    let mut out = Vec::new();
    for (h, b) in func.blocks.iter().enumerate() {
        let Some(m) = b.merge else { continue };
        let (merge, cont) = match m {
            Merge::Selection(x) => (x.index(), None),
            Merge::Loop { merge, cont } => (merge.index(), Some(cont.index())),
        };
        let blocks: Vec<bool> = (0..n)
            .map(|x| {
                dom.dominates(h, x) && !dom.dominates(merge, x) && cont.is_none_or(|c| c == h || !dom.dominates(c, x))
            })
            .collect();
        let size = blocks.iter().filter(|x| **x).count();
        out.push(Construct { header: h, merge, cont, blocks, size });
    }
    out
}

/// Validates rules R1–R7 on a structured function.
pub fn check(func: &Function) -> Result<(), LiftError> {
    let n = func.blocks.len();
    let (succs, preds) = (func.succs(), func.preds());
    if let Some(b) = func.blocks.iter().flat_map(|b| b.term.succs()).find(|s| s.index() >= n) {
        return Err(fail(5, b.index()));
    }
    // Structural dominance (SPIR-V 1.6 §2.2.5): every header also has edges to its merge block and continue target.
    let mut ssuccs = succs.clone();
    for (h, b) in func.blocks.iter().enumerate() {
        match b.merge {
            Some(Merge::Selection(m)) if m.index() < n => ssuccs[h].push(m.index()),
            Some(Merge::Loop { merge, cont }) if merge.index() < n && cont.index() < n => {
                ssuccs[h].extend([merge.index(), cont.index()]);
            }
            _ => {}
        }
        ssuccs[h].sort_unstable();
        ssuccs[h].dedup();
    }
    let mut spreds = vec![Vec::new(); n];
    for (b, ss) in ssuccs.iter().enumerate() {
        for &s in ss {
            spreds[s].push(b);
        }
    }
    let dom = cfg::dominators(&ssuccs, &spreds);
    // R1
    for (h, b) in func.blocks.iter().enumerate() {
        let ok = matches!(
            (b.merge, &b.term),
            (None, _)
                | (Some(Merge::Selection(_)), Terminator::CondBranch { .. } | Terminator::Switch { .. })
                | (Some(Merge::Loop { .. }), Terminator::Branch(_) | Terminator::CondBranch { .. })
        );
        let in_range = match b.merge {
            Some(Merge::Selection(m)) => m.index() < n,
            Some(Merge::Loop { merge, cont }) => merge.index() < n && cont.index() < n,
            None => true,
        };
        if !ok || !in_range {
            return Err(fail(1, h));
        }
    }
    // R2
    let mut merged = vec![0u32; n];
    for (h, b) in func.blocks.iter().enumerate() {
        let (m, c) = match b.merge {
            Some(Merge::Selection(m)) => (m.index(), None),
            Some(Merge::Loop { merge, cont }) => (merge.index(), Some(cont.index())),
            None => continue,
        };
        merged[m] += 1;
        if merged[m] > 1 {
            return Err(fail(2, m));
        }
        if m == h || c == Some(h) {
            return Err(fail(2, h));
        }
    }
    // R3
    for (h, b) in func.blocks.iter().enumerate() {
        let Some(Merge::Loop { merge, cont }) = b.merge else {
            continue;
        };
        let (m, c) = (merge.index(), cont.index());
        if m == c || (dom.reachable(c) && !dom.dominates(h, c)) {
            return Err(fail(3, h));
        }
        if let Some(&p) = preds[h].iter().find(|&&p| dom.dominates(h, p) && p != c) {
            return Err(fail(3, p));
        }
        if dom.reachable(c) && !preds[h].contains(&c) {
            return Err(fail(3, c));
        }
    }
    for (h, b) in func.blocks.iter().enumerate() {
        let m = match b.merge {
            Some(Merge::Selection(m) | Merge::Loop { merge: m, .. }) => m.index(),
            None => continue,
        };
        if dom.reachable(m) && (m == h || !dom.dominates(h, m)) {
            return Err(fail(3, h));
        }
    }
    let cons = constructs(func, &dom);
    // Innermost loop construct of each block.
    let mut innermost: Vec<Option<usize>> = vec![None; n];
    for b in 0..n {
        innermost[b] = cons
            .iter()
            .enumerate()
            .filter(|(_, c)| c.cont.is_some() && c.blocks[b])
            .min_by_key(|(_, c)| c.size)
            .map(|(i, _)| i);
    }
    let loop_exit = |b: usize, s: usize| innermost[b].is_some_and(|i| s == cons[i].merge || Some(s) == cons[i].cont);
    // R4
    for c in &cons {
        for b in (0..n).filter(|&b| c.blocks[b] && b != c.header) {
            if let Some(_p) = preds[b].iter().find(|&&p| dom.reachable(p) && !c.blocks[p]) {
                return Err(fail(4, b));
            }
        }
    }
    // R5
    for c in &cons {
        for b in (0..n).filter(|&b| c.blocks[b]) {
            for &s in &succs[b] {
                let ok = c.blocks[s] || s == c.merge || Some(s) == c.cont || loop_exit(b, s);
                if !ok {
                    return Err(fail(5, b));
                }
            }
        }
    }
    // R6
    for (b, block) in func.blocks.iter().enumerate() {
        if block.merge.is_some() || !dom.reachable(b) {
            continue;
        }
        let mut targets = block.term.succs();
        targets.sort();
        targets.dedup();
        if targets.len() > 1 && !targets.iter().any(|t| loop_exit(b, t.index())) {
            return Err(fail(6, b));
        }
    }
    // R7
    for b in (0..n).filter(|&b| dom.reachable(b)) {
        for &s in &succs[b] {
            if dom.dominates(s, b) && !matches!(func.blocks[s].merge, Some(Merge::Loop { .. })) {
                return Err(fail(7, s));
            }
        }
    }
    Ok(())
}
