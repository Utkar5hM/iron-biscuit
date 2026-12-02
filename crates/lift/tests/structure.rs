//! Structurizer fixtures: divergent EXEC if/else, nested multi-exit loops, irreducible dispatchers and the budget,
//! plus planted R1–R7 violations for the mandatory post-checker. Every lifted module goes through `spirv-val`.

mod common;

use biscuit_lift::ir::{Block, BlockId, Builtin, Function, IntCmp, IrOp, Merge, Terminator, Ty};
use biscuit_lift::{LiftError, MAX_SCC_ENTRIES, Module, WaveStrategy, check_structure, compile_ir};
use common::{Fx, R, cfg, lift_ok};

fn bid(b: usize) -> BlockId {
    BlockId(b as u32)
}

fn blocks(f: &mut Function, n: usize) -> Vec<usize> {
    (0..n).map(|_| f.add_block().index()).collect()
}

/// `s_and_saveexec` / `s_cbranch_execz` if / else over a lane predicate, then EXEC restore.
fn divergent(wave64: bool) -> Function {
    let mut x = Fx::new(wave64);
    let (v, saved) = (x.vgpr(1), x.f.new_var(x.mask, true, biscuit_lift::ir::VarKind::Sgpr(10)));
    let [then, els, els2, join] = blocks(&mut x.f, 4)[..] else { return x.f };
    let lid = x.builtin(0, Builtin::GuestLaneId);
    let act = x.active(0);
    let (exec, mask, mint) = (x.exec, x.mask, x.mint);
    let mut b = x.f.at(Function::ENTRY);
    let zero = b.u32(0);
    b.store(v, zero);
    let five = b.u32(5);
    let c = b.icmp(IntCmp::ULt, lid, five);
    let p = b.op(IrOp::LogicalAnd, &[c, act], Ty::Bool);
    let m = b.op(IrOp::Ballot, &[p], mask);
    let e = b.load(exec);
    b.store(saved, e);
    b.store(exec, m);
    let nz = x.exec_nz(0);
    x.f.at(Function::ENTRY).term(Terminator::CondBranch { cond: nz, t: bid(then), f: bid(els) });
    let act = x.active(then);
    let mut b = x.f.at(bid(then));
    let (one, old) = (b.u32(1), b.load(v));
    let s = b.select(act, one, old);
    b.store(v, s);
    b.term(Terminator::Branch(bid(els)));
    let mut b = x.f.at(bid(els));
    let (sv, mm) = (b.load(saved), b.op(IrOp::Bitcast, &[m], mint));
    let si = b.op(IrOp::Bitcast, &[sv], mint);
    let nm = b.op(IrOp::Not, &[mm], mint);
    let r = b.bin(IrOp::And, si, nm);
    let r = b.op(IrOp::Bitcast, &[r], mask);
    b.store(exec, r);
    let nz = x.exec_nz(els);
    x.f.at(bid(els)).term(Terminator::CondBranch { cond: nz, t: bid(els2), f: bid(join) });
    let act = x.active(els2);
    let mut b = x.f.at(bid(els2));
    let (two, old) = (b.u32(2), b.load(v));
    let s = b.select(act, two, old);
    b.store(v, s);
    b.term(Terminator::Branch(bid(join)));
    let mut b = x.f.at(bid(join));
    let sv = b.load(saved);
    b.store(exec, sv);
    let val = b.load(v);
    x.store_out(join, lid, val);
    x.f
}

#[test]
fn divergent_exec_if_else() -> R {
    lift_ok("divergent32", divergent(false), &cfg(false, WaveStrategy::Native32, 64))?;
    lift_ok("divergent64", divergent(true), &cfg(true, WaveStrategy::Native64, 64))?;
    lift_ok("divergent_paired", divergent(true), &cfg(true, WaveStrategy::Paired64, 64))?;
    Ok(())
}

/// Nested uniform loops with `continue`, a two-level `break` to a second exit, and a plain exit.
#[test]
fn nested_loops_multi_exit() -> R {
    let mut x = Fx::new(false);
    let (i, j, acc) = (x.sgpr(0), x.sgpr(1), x.sgpr(2));
    let [h1, init2, h2, body, body2, body3, cont2, latch1, exit, exit2] = blocks(&mut x.f, 10)[..] else {
        return Err("blocks".into());
    };
    let lid = x.builtin(0, Builtin::GuestLaneId);
    let mut b = x.f.at(Function::ENTRY);
    let z = b.u32(0);
    b.store(i, z);
    b.store(acc, z);
    b.term(Terminator::Branch(bid(h1)));
    let step = |x: &mut Fx, at: usize, var, k: u32, next: usize| {
        let mut b = x.f.at(bid(at));
        let (v, c) = (b.load(var), b.u32(k));
        let s = b.bin(IrOp::IAdd, v, c);
        b.store(var, s);
        b.term(Terminator::Branch(bid(next)));
    };
    let mut b = x.f.at(bid(h1));
    let (iv, four) = (b.load(i), b.u32(4));
    let c = b.icmp(IntCmp::ULt, iv, four);
    b.term(Terminator::CondBranch { cond: c, t: bid(init2), f: bid(exit) });
    let mut b = x.f.at(bid(init2));
    let z = b.u32(0);
    b.store(j, z);
    b.term(Terminator::Branch(bid(h2)));
    let mut b = x.f.at(bid(h2));
    let (jv, iv) = (b.load(j), b.load(i));
    let c = b.icmp(IntCmp::ULt, jv, iv);
    b.term(Terminator::CondBranch { cond: c, t: bid(body), f: bid(latch1) });
    let mut b = x.f.at(bid(body));
    let (iv, jv) = (b.load(i), b.load(j));
    let t = b.bin(IrOp::IMul, iv, jv);
    let six = b.u32(6);
    let c = b.icmp(IntCmp::Eq, t, six);
    b.term(Terminator::CondBranch { cond: c, t: bid(exit2), f: bid(body2) });
    let mut b = x.f.at(bid(body2));
    let (jv, one) = (b.load(j), b.u32(1));
    let c = b.icmp(IntCmp::Eq, jv, one);
    b.term(Terminator::CondBranch { cond: c, t: bid(cont2), f: bid(body3) });
    let mut b = x.f.at(bid(body3));
    let (iv, jv, a) = (b.load(i), b.load(j), b.load(acc));
    let t = b.bin(IrOp::IMul, iv, jv);
    let s = b.bin(IrOp::IAdd, a, t);
    b.store(acc, s);
    b.term(Terminator::Branch(bid(cont2)));
    step(&mut x, cont2, j, 1, h2);
    step(&mut x, latch1, i, 1, h1);
    let a = x.f.at(bid(exit)).load(acc);
    x.store_out(exit, lid, a);
    let mut b = x.f.at(bid(exit2));
    let (a, k) = (b.load(acc), b.u32(100));
    let a = b.bin(IrOp::IAdd, a, k);
    x.store_out(exit2, lid, a);
    lift_ok("nested_loops", x.f.clone(), &cfg(false, WaveStrategy::Native32, 32))?;
    lift_ok("nested_loops_paired", x.f, &cfg(true, WaveStrategy::Paired64, 64))?;
    Ok(())
}

/// Audit CFG `0->1/3, 1->2/4, 2->1/5, 3->4/5, 4->5` (and `3->4`): the loop exit `2->5` crosses the join 4, whose
/// store must stay guarded after the loop (execution equivalence: `structurize` unit test).
#[test]
fn crossing_exit_cfg() -> R {
    for (three_exits, wave64) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut x = Fx::new(wave64);
        let c = x.sgpr(0);
        let lid = x.builtin(0, Builtin::GuestLaneId);
        let bs = blocks(&mut x.f, 5);
        let edges = [(1, 3), (2, 4), (1, 5), (4, 5)];
        for blk in 0..6usize {
            let at = if blk == 0 { 0 } else { bs[blk - 1] };
            let tgt = |k: usize| bid(bs[k - 1]);
            let mut b = x.f.at(bid(at));
            let (one, k) = (b.u32(1), b.op(IrOp::PushLoad(72 + 4 * blk as u32), &[], Ty::U32));
            let cond = match blk {
                0 => {
                    let z = b.u32(0);
                    b.store(c, z);
                    b.icmp(IntCmp::Eq, k, one)
                }
                1 | 2 => {
                    let mut cv = b.load(c);
                    if blk == 2 {
                        cv = b.bin(IrOp::IAdd, cv, one);
                        b.store(c, cv);
                    }
                    let lim = b.bin(IrOp::IAdd, k, one);
                    b.icmp(IntCmp::ULt, cv, lim)
                }
                _ => b.icmp(IntCmp::Eq, k, one),
            };
            if blk >= 4 {
                let tag = b.u32(blk as u32);
                x.store_out(at, lid, tag);
            }
            let mut b = x.f.at(bid(at));
            b.term(match (blk, edges.get(blk)) {
                (3, _) if !three_exits => Terminator::Branch(tgt(4)),
                (4, _) => Terminator::Branch(tgt(5)),
                (_, Some(&(t, e))) => Terminator::CondBranch { cond, t: tgt(t), f: tgt(e) },
                _ => Terminator::Return,
            });
        }
        let strategy = if wave64 { WaveStrategy::Paired64 } else { WaveStrategy::Native32 };
        lift_ok(&format!("crossing_exit_{three_exits}_{strategy:?}"), x.f, &cfg(wave64, strategy, 64))?;
    }
    Ok(())
}

/// Irreducible region whose `entries` blocks form a ring, each entered from a dispatch chain off the entry block.
fn ring(entries: usize) -> Function {
    let mut x = Fx::new(false);
    let k = x.sgpr(3);
    let chain = blocks(&mut x.f, entries.saturating_sub(1));
    let ring = blocks(&mut x.f, entries);
    let [exit] = blocks(&mut x.f, 1)[..] else { return x.f };
    let lid = x.builtin(0, Builtin::GuestLaneId);
    let mut b = x.f.at(Function::ENTRY);
    let n = b.op(IrOp::PushLoad(72), &[], Ty::U32);
    let z = b.u32(0);
    b.store(k, z);
    let mut heads = vec![0];
    heads.extend(&chain);
    for (d, &at) in heads.iter().enumerate() {
        let mut b = x.f.at(bid(at));
        let c = b.u32(d as u32);
        let take = b.icmp(IntCmp::Eq, n, c);
        let other = if d + 1 < entries { heads.get(d + 1).copied().unwrap_or(exit) } else { ring[d] };
        let t = if d + 1 < entries {
            Terminator::CondBranch { cond: take, t: bid(ring[d]), f: bid(other) }
        } else {
            Terminator::Branch(bid(ring[d]))
        };
        b.term(t);
    }
    for (r, &at) in ring.iter().enumerate() {
        let mut b = x.f.at(bid(at));
        let (kv, inc, lim) = (b.load(k), b.u32(r as u32 + 1), b.u32(40));
        let s = b.bin(IrOp::IAdd, kv, inc);
        b.store(k, s);
        let go = b.icmp(IntCmp::ULt, s, lim);
        b.term(Terminator::CondBranch { cond: go, t: bid(ring[(r + 1) % entries]), f: bid(exit) });
    }
    let kv = x.f.at(bid(exit)).load(k);
    x.store_out(exit, lid, kv);
    x.f
}

#[test]
fn irreducible_dispatcher() -> R {
    lift_ok("irreducible2", ring(2), &cfg(false, WaveStrategy::Native32, 32))?;
    lift_ok("irreducible3", ring(3), &cfg(false, WaveStrategy::Native32, 32))?;
    lift_ok("irreducible3_paired", ring(3), &cfg(true, WaveStrategy::Paired64, 64))?;
    lift_ok("irreducible32", ring(MAX_SCC_ENTRIES), &cfg(false, WaveStrategy::Native32, 32))?;
    Ok(())
}

#[test]
fn irreducible_budget_rejected() {
    let e = compile_ir(&Module { func: ring(MAX_SCC_ENTRIES + 1) }, &cfg(false, WaveStrategy::Native32, 32));
    assert!(
        matches!(e, Err(LiftError::IrreducibleCfg { entries, .. }) if entries == MAX_SCC_ENTRIES as u32 + 1),
        "{e:?}"
    );
}

/// Hand-structured function: `terms[i]` / `merges[i]` per block, with a Bool constant for conditions.
fn planted(terms: &[(Option<usize>, usize, Option<Merge>)]) -> Function {
    let mut f = Function::new();
    while f.blocks.len() < terms.len() {
        f.add_block();
    }
    let c = f.at(Function::ENTRY).op(IrOp::PushLoad(72), &[], Ty::U32);
    let mut b = f.at(Function::ENTRY);
    let z = b.u32(0);
    let cond = b.icmp(IntCmp::Eq, c, z);
    for (i, &(t, e, m)) in terms.iter().enumerate() {
        let term = match t {
            None if e == usize::MAX => Terminator::Return,
            None => Terminator::Branch(bid(e)),
            Some(t) => Terminator::CondBranch { cond, t: bid(t), f: bid(e) },
        };
        f.blocks[i] = Block { insts: std::mem::take(&mut f.blocks[i].insts), term, merge: m };
    }
    f
}

fn rule(f: Function) -> Option<u8> {
    match check_structure(&Module { func: f }) {
        Err(LiftError::StructureCheck { rule, .. }) => Some(rule),
        _ => None,
    }
}

const RET: usize = usize::MAX;

#[test]
fn checker_rules_r1_to_r7() {
    let sel = |m| Some(Merge::Selection(bid(m)));
    let lp = |m, c| Some(Merge::Loop { merge: bid(m), cont: bid(c) });
    // Well-formed: selection 0 -> {1, 2}, merge 2; then a loop 2 (body 3, continue 4, merge 5).
    let ok = planted(&[
        (Some(1), 2, sel(2)),
        (None, 2, None),
        (None, 3, lp(5, 4)),
        (Some(4), 5, None),
        (None, 2, None),
        (None, RET, None),
    ]);
    assert_eq!(rule(ok), None);
    // R1: selection merge on an unconditional branch.
    assert_eq!(rule(planted(&[(None, 1, sel(1)), (None, RET, None)])), Some(1));
    // R2: two headers share one merge block.
    assert_eq!(
        rule(planted(&[(Some(1), 3, sel(3)), (Some(2), 3, sel(3)), (None, 3, None), (None, RET, None)])),
        Some(2)
    );
    // R3: continue target not reachable from (dominated by) the loop header.
    assert_eq!(
        rule(planted(&[(None, 1, None), (Some(2), 3, lp(3, 4)), (None, 1, None), (None, RET, None), (None, 1, None)])),
        Some(3)
    );
    // R3: a reachable continue target that never branches back to its header.
    assert_eq!(rule(planted(&[(None, 1, None), (Some(2), 3, lp(3, 2)), (None, 3, None), (None, RET, None)])), Some(3));
    // R3: merge block 2 of header 1 is also entered from block 0, so 1 does not dominate it.
    assert_eq!(
        rule(planted(&[
            (Some(1), 2, sel(4)),
            (Some(3), 2, sel(2)),
            (None, 4, None),
            (None, 2, None),
            (None, RET, None)
        ])),
        Some(3)
    );
    // R4: a merge block jumps back into the middle of its own construct.
    assert_eq!(rule(planted(&[(Some(1), 2, sel(2)), (None, 2, None), (Some(1), 3, None), (None, RET, None)])), Some(4));
    // R5: inner selection breaks straight to the outer merge.
    assert_eq!(
        rule(planted(&[
            (Some(1), 4, sel(4)),
            (Some(2), 3, sel(3)),
            (None, 4, None),
            (None, 4, None),
            (None, RET, None)
        ])),
        Some(5)
    );
    // R6: two-way branch with no header that is neither a break nor a continue.
    assert_eq!(rule(planted(&[(Some(1), 2, None), (None, RET, None), (None, RET, None)])), Some(6));
    // R7: back edge to a block that is not a loop header.
    assert_eq!(rule(planted(&[(None, 1, None), (None, 2, None), (None, 1, None)])), Some(7));
}
