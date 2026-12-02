//! Graph analyses over block-index successor lists (spec 10 §4): DFS order with successors visited by ascending block
//! index (= ascending guest offset), Cooper–Harvey–Kennedy iterative (post-)dominators and Tarjan SCCs.

/// Reverse postorder from `entry`, visiting successors in ascending index order. Unreachable nodes are absent.
pub fn rpo(succs: &[Vec<usize>], entry: usize) -> Vec<usize> {
    let n = succs.len();
    let mut seen = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let sorted: Vec<Vec<usize>> = succs
        .iter()
        .map(|s| {
            let mut s = s.clone();
            s.sort_unstable();
            s.dedup();
            s
        })
        .collect();
    let mut stack: Vec<(usize, usize)> = vec![(entry, 0)];
    seen[entry] = true;
    while let Some(top) = stack.last_mut() {
        let (node, next) = *top;
        if let Some(&s) = sorted[node].get(next) {
            top.1 += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(node);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Immediate dominators (CHK). `idom[entry] = Some(entry)`; unreachable nodes are `None`.
pub fn idoms(preds: &[Vec<usize>], order: &[usize]) -> Vec<Option<usize>> {
    let n = preds.len();
    let mut index = vec![usize::MAX; n];
    for (i, b) in order.iter().enumerate() {
        index[*b] = i;
    }
    let mut idom = vec![None; n];
    let Some(&entry) = order.first() else {
        return idom;
    };
    idom[entry] = Some(entry);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new = Some(match new {
                    None => p,
                    Some(mut a) => {
                        let mut c = p;
                        while a != c {
                            while index[a] > index[c] {
                                a = idom[a].unwrap_or(entry);
                            }
                            while index[c] > index[a] {
                                c = idom[c].unwrap_or(entry);
                            }
                        }
                        a
                    }
                });
            }
            if new.is_some() && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Dominator tree with O(1) dominance queries (DFS interval numbering).
#[derive(Debug, Clone)]
pub struct DomTree {
    /// Children in ascending order.
    pub children: Vec<Vec<usize>>,
    pre: Vec<u32>,
    post: Vec<u32>,
}

impl DomTree {
    /// Builds the tree from an idom table rooted at `root`.
    pub fn new(idom: Vec<Option<usize>>, root: usize) -> Self {
        let n = idom.len();
        let mut children = vec![Vec::new(); n];
        for (b, d) in idom.iter().enumerate() {
            if let Some(d) = *d {
                if d != b {
                    children[d].push(b);
                }
            }
        }
        let (mut pre, mut post) = (vec![u32::MAX; n], vec![0; n]);
        let mut clock = 0;
        let mut stack = vec![(root, 0usize)];
        if root < n {
            pre[root] = 0;
        }
        while let Some(top) = stack.last_mut() {
            let (node, next) = *top;
            if let Some(&c) = children[node].get(next) {
                top.1 += 1;
                clock += 1;
                pre[c] = clock;
                stack.push((c, 0));
            } else {
                clock += 1;
                post[node] = clock;
                stack.pop();
            }
        }
        Self { children, pre, post }
    }

    /// True when `a` dominates `b` (reflexive). False if either is unreachable.
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        self.pre[a] != u32::MAX && self.pre[b] != u32::MAX && self.pre[a] <= self.pre[b] && self.post[b] <= self.post[a]
    }

    /// True when `b` is in the tree.
    pub fn reachable(&self, b: usize) -> bool {
        self.pre[b] != u32::MAX
    }
}

/// Dominator tree of a CFG rooted at block 0.
pub fn dominators(succs: &[Vec<usize>], preds: &[Vec<usize>]) -> DomTree {
    let order = rpo(succs, 0);
    DomTree::new(idoms(preds, &order), 0)
}

/// Post-dominator tree with a virtual exit (index `n`) joining every block in `exits`. Blocks that cannot reach an
/// exit are absent from the tree.
pub fn post_dominators(succs: &[Vec<usize>], preds: &[Vec<usize>], exits: &[usize]) -> DomTree {
    let n = succs.len();
    let mut rsuccs: Vec<Vec<usize>> = preds.to_vec();
    rsuccs.push(exits.to_vec());
    let mut rpreds: Vec<Vec<usize>> = succs.to_vec();
    for &e in exits {
        rpreds[e].push(n);
    }
    rpreds.push(Vec::new());
    let order = rpo(&rsuccs, n);
    DomTree::new(idoms(&rpreds, &order), n)
}

/// Strongly connected components of the subgraph induced by `nodes` (edges into `cut` are ignored), in a
/// deterministic order. Only components that contain a cycle are returned, each sorted ascending.
pub fn cyclic_sccs(succs: &[Vec<usize>], nodes: &[usize], cut: Option<usize>) -> Vec<Vec<usize>> {
    let n = succs.len();
    let mut member = vec![false; n];
    for &b in nodes {
        member[b] = true;
    }
    let edge_ok = |s: usize| member[s] && Some(s) != cut;
    let (mut index, mut low, mut on) = (vec![u32::MAX; n], vec![0u32; n], vec![false; n]);
    let mut stack = Vec::new();
    let mut out = Vec::new();
    let mut counter = 0u32;
    let mut sorted_nodes = nodes.to_vec();
    sorted_nodes.sort_unstable();
    for &root in &sorted_nodes {
        if index[root] != u32::MAX {
            continue;
        }
        let mut work: Vec<(usize, usize)> = vec![(root, 0)];
        index[root] = counter;
        low[root] = counter;
        counter += 1;
        stack.push(root);
        on[root] = true;
        while let Some(&mut (v, ref mut next)) = work.last_mut() {
            let succ = succs[v].get(*next).copied();
            if let Some(w) = succ {
                *next += 1;
                if !edge_ok(w) {
                    continue;
                }
                if index[w] == u32::MAX {
                    index[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    stack.push(w);
                    on[w] = true;
                    work.push((w, 0));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                work.pop();
                if let Some(&(parent, _)) = work.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = stack.pop() {
                        on[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    let cyclic = comp.len() > 1 || succs[v].iter().any(|&s| s == v && edge_ok(s));
                    if cyclic {
                        comp.sort_unstable();
                        out.push(comp);
                    }
                }
            }
        }
    }
    out.sort();
    out
}
