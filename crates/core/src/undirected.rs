//! A weighted undirected view of a [`Csr`] export, the input of community detection.
//!
//! * [`RelWeights`]: a numeric relationship property as `f64`, one array per type in the
//!   order of its outgoing adjacency. Missing and `null` values weigh 1.0.
//! * [`UndirectedGraph`]: one row per node of the export. A row lists each neighbour once,
//!   sorted by index, with the summed weight of every relationship between the two (of
//!   the chosen types, in either direction).
//! * A self-loop is one entry in its node's row and counts twice in the node's strength.
//! * Communities of a view collapse into the nodes of a smaller view
//!   ([`Kernels::aggregate_communities`](crate::Kernels::aggregate_communities)).
//! * [`CommunityWeights`]: per community of an assignment of the nodes, the weight inside
//!   it, its nodes' strengths and the weight leaving it, with its modularity and conductance.

use std::ops::Range;

use crate::{CpuKernels, Csr, CsrAdjacency, Direction, Error, GraphStore, RelId, Result, Value, format_float};

// ---------------------------------------------------------------------------------------
// Relationship weights
// ---------------------------------------------------------------------------------------

/// A numeric property of the relationships of some types of a [`Csr`], as `f64`: per type,
/// one weight per entry of its outgoing adjacency, in the same order.
#[derive(Clone, Debug, PartialEq)]
pub struct RelWeights {
    csr: u64,
    /// By type id; `None` for the types not read.
    types: Vec<Option<Vec<f64>>>,
}

impl RelWeights {
    /// Reads property `key` of the relationships of `types` (type ids of `csr`) from
    /// `store`, the state `csr` was built from. Missing and `null` values weigh 1.0;
    /// integers and floats become `f64`. Any other value, or a NaN, infinite or negative
    /// number, is a type error.
    pub fn build<S: GraphStore + ?Sized>(store: &S, csr: &Csr, types: &[u32], key: &str) -> Result<RelWeights> {
        let mut weights: Vec<Option<Vec<f64>>> = vec![None; csr.types().len()];
        for t in distinct(types) {
            let rels = csr.adjacency(t, Direction::Outgoing).rels();
            let mut w = Vec::with_capacity(rels.len());
            for &rel in rels {
                w.push(weight(store.relationship_property(rel, key)?, key, rel)?);
            }
            weights[t as usize] = Some(w);
        }
        Ok(RelWeights { csr: csr.id(), types: weights })
    }

    /// The weights of type `ty`, in the order of its outgoing adjacency, or `None` if they
    /// were not read.
    pub fn of(&self, ty: u32) -> Option<&[f64]> {
        self.types.get(ty as usize)?.as_deref()
    }

    /// The [`Csr::id`] of the export the weights were read for.
    pub fn csr_id(&self) -> u64 {
        self.csr
    }

    /// Approximate heap memory, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.types.iter().map(|w| 24 + w.as_ref().map_or(0, |w| w.len() * 8)).sum()
    }
}

/// The weight of relationship `rel`, whose property `key` is `v`.
fn weight(v: Option<Value>, key: &str, rel: RelId) -> Result<f64> {
    let bad = |what: String| {
        Error::Type(format!(
            "a relationship weight must be a finite number of at least 0, but `{key}` of relationship {} is {what}",
            rel.0
        ))
    };
    match v {
        None | Some(Value::Null) => Ok(1.0),
        Some(Value::Int(i)) if i >= 0 => Ok(i as f64),
        // `abs` turns -0.0 into 0.0.
        Some(Value::Float(f)) if f.is_finite() && f >= 0.0 => Ok(f.abs()),
        Some(Value::Int(i)) => Err(bad(i.to_string())),
        Some(Value::Float(f)) => Err(bad(format_float(f))),
        Some(v) => Err(bad(v.type_name().to_string())),
    }
}

// ---------------------------------------------------------------------------------------
// The undirected view
// ---------------------------------------------------------------------------------------

/// The relationships of some types of a [`Csr`] as a weighted undirected graph, in
/// compressed sparse row form over the export's node indexes.
///
/// * Row `i` lists every neighbour of node `i` once, ascending, with the sum of the
///   weights of all relationships between the two.
/// * The weights are added in relationship-id order, so rows `u` and `v` hold the same
///   weight for `{u, v}`, bit for bit.
/// * A self-loop is the entry for `i` in its own row. Skipping it gives the simple
///   undirected graph.
/// * Each view has its own [`id`](Self::id) (a clone keeps it), so that a backend can keep
///   a copy of it on a device.
#[derive(Clone, Debug)]
pub struct UndirectedGraph {
    id: u64,
    csr: u64,
    /// The entries of node `i` are `offsets[i]..offsets[i + 1]`.
    offsets: Vec<usize>,
    targets: Vec<u32>,
    weights: Vec<f64>,
    strengths: Vec<f64>,
    total: f64,
}

impl UndirectedGraph {
    /// The view of the relationships of `types` (type ids of `csr`), each weighing its
    /// value in `weights` (read for `csr` and these types), or 1.0 without them. Rows are
    /// built on `cpu`'s threads; the result does not depend on their number.
    ///
    /// Panics if `weights` were read for another export, or not for one of `types`.
    pub fn build(csr: &Csr, types: &[u32], weights: Option<&RelWeights>, cpu: &CpuKernels) -> UndirectedGraph {
        if let Some(w) = weights {
            assert_eq!(w.csr, csr.id(), "relationship weights read for another export");
        }
        let layouts: Vec<Layout<'_>> = distinct(types)
            .into_iter()
            .map(|t| Layout {
                out: csr.adjacency(t, Direction::Outgoing),
                inc: csr.adjacency(t, Direction::Incoming),
                weights: weights
                    .map(|w| w.of(t).unwrap_or_else(|| panic!("no relationship weights read for type {t}"))),
            })
            .collect();
        let n = csr.node_count();
        assemble(csr.id(), n, cpu.split(n, |r| rows(&layouts, r)))
    }

    /// The graph of the communities of `community` (per node, its community 0, 1, 2, …,
    /// every one used): node `c` stands for community `c`.
    ///
    /// * Two communities' entry holds the weight of the entries between their nodes.
    /// * A community's self-loop holds the weight inside it, each pair and self-loop once,
    ///   so its strength is the sum of its nodes' strengths.
    /// * Each entry adds its pairs' weights in (lower node, higher node) order, so both
    ///   rows of a pair hold the same weight, bit for bit.
    ///
    /// Rows are built on `cpu`'s threads; the result does not depend on their number.
    /// Panics if `community` does not hold one entry per node.
    pub(crate) fn aggregate(&self, community: &[u32], cpu: &CpuKernels) -> UndirectedGraph {
        let n = self.node_count();
        assert_eq!(community.len(), n, "one community entry per node");
        let count = community.iter().max().map_or(0, |&c| c as usize + 1);
        // The members of each community, by index: community c's are at starts[c]..starts[c + 1].
        let mut starts = vec![0usize; count + 1];
        for &c in community {
            starts[c as usize + 1] += 1;
        }
        for c in 0..count {
            starts[c + 1] += starts[c];
        }
        let mut members = vec![0u32; n];
        let mut next = starts.clone();
        for (u, &c) in community.iter().enumerate() {
            members[next[c as usize]] = u as u32;
            next[c as usize] += 1;
        }
        let entries = |c: usize| members[starts[c]..starts[c + 1]].iter().map(|&u| self.neighbors(u).len()).sum::<usize>();
        let parts = cpu.split_by_work(count, entries, |range| {
            let mut rows = Rows::default();
            // (community, lower node, higher node, weight) of one community's pairs.
            let mut pairs: Vec<(u32, u32, u32, f64)> = Vec::new();
            for c in range {
                pairs.clear();
                for &u in &members[starts[c]..starts[c + 1]] {
                    for (&v, &w) in self.neighbors(u).iter().zip(self.weights(u)) {
                        let d = community[v as usize];
                        // A pair inside the community once, at its lower node.
                        if d as usize != c || v >= u {
                            pairs.push((d, u.min(v), u.max(v), w));
                        }
                    }
                }
                pairs.sort_unstable_by_key(|&(d, a, b, _)| (d, a, b));
                for run in pairs.chunk_by(|x, y| x.0 == y.0) {
                    rows.targets.push(run[0].0);
                    rows.weights.push(run.iter().fold(0.0, |s, p| s + p.3));
                }
                rows.end_row(c as u32);
            }
            rows
        });
        assemble(self.csr, count, parts)
    }

    /// Nodes in the view: every node of the export.
    pub fn node_count(&self) -> usize {
        self.strengths.len()
    }

    /// The [`Csr::id`] of the export the view was built from.
    pub fn csr_id(&self) -> u64 {
        self.csr
    }

    /// An id of this view, distinct from every other view's in the process.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Where each row starts in [`targets`](Self::targets) and
    /// [`all_weights`](Self::all_weights), with the end of the last one: `node_count() + 1`
    /// entries.
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Every row's neighbours, row after row.
    pub fn targets(&self) -> &[u32] {
        &self.targets
    }

    /// Every row's weights, in the order of [`targets`](Self::targets).
    pub fn all_weights(&self) -> &[f64] {
        &self.weights
    }

    /// The neighbours of node index `i`, ascending; `i` itself if it has a self-loop.
    pub fn neighbors(&self, i: u32) -> &[u32] {
        &self.targets[self.range(i)]
    }

    /// The weights of node index `i`'s entries, in the order of
    /// [`neighbors`](Self::neighbors).
    pub fn weights(&self, i: u32) -> &[f64] {
        &self.weights[self.range(i)]
    }

    /// The weighted degree of node index `i`: the sum of its row's weights, with its
    /// self-loop counted twice.
    pub fn strength(&self, i: u32) -> f64 {
        self.strengths[i as usize]
    }

    /// The sum of the relationship weights, each relationship once. The strengths add up
    /// to twice this, exactly for integer weights whose sums stay below 2^53.
    pub fn total_weight(&self) -> f64 {
        self.total
    }

    /// Approximate heap memory, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.offsets.len() * size_of::<usize>()
            + self.targets.len() * 4
            + (self.weights.len() + self.strengths.len()) * 8
    }

    fn range(&self, i: u32) -> Range<usize> {
        self.offsets[i as usize]..self.offsets[i as usize + 1]
    }
}

/// One chosen type: its two layouts, and its weights if any.
struct Layout<'a> {
    out: &'a CsrAdjacency,
    inc: &'a CsrAdjacency,
    weights: Option<&'a [f64]>,
}

/// The rows of a range of node indexes.
#[derive(Default)]
struct Rows {
    /// Where each row ends in `targets`.
    ends: Vec<usize>,
    targets: Vec<u32>,
    weights: Vec<f64>,
    strengths: Vec<f64>,
    /// Per node, the weights of its entries for itself and higher neighbours: summed over
    /// all nodes, every relationship once.
    upper: Vec<f64>,
}

fn rows(layouts: &[Layout<'_>], range: Range<usize>) -> Rows {
    let mut rows = Rows::default();
    // The relationships of one row: (neighbour, relationship, weight).
    let mut rels: Vec<(u32, RelId, f64)> = Vec::new();
    for u in range {
        let u = u as u32;
        rels.clear();
        for l in layouts {
            for k in l.out.range(u) {
                rels.push((l.out.targets()[k], l.out.rels()[k], l.weights.map_or(1.0, |w| w[k])));
            }
            // Relationships v -> u, by v, then id. Their weights are in v's outgoing row,
            // at its entries for u, in the same order.
            let k = l.inc.range(u);
            let (sources, ids) = (&l.inc.targets()[k.clone()], &l.inc.rels()[k]);
            let mut at = 0;
            for run in sources.chunk_by(|a, b| a == b) {
                let (v, from_v) = (run[0], &ids[at..at + run.len()]);
                at += run.len();
                if v == u {
                    continue; // a self-loop, already in from the outgoing side
                }
                match l.weights {
                    None => rels.extend(from_v.iter().map(|&rel| (v, rel, 1.0))),
                    Some(w) => {
                        let row = l.out.range(v);
                        let first = row.start + l.out.targets()[row].partition_point(|&x| x < u);
                        for (j, &rel) in from_v.iter().enumerate() {
                            debug_assert_eq!(l.out.rels()[first + j], rel);
                            rels.push((v, rel, w[first + j]));
                        }
                    }
                }
            }
        }
        // By neighbour, then id. The stable sort merges the runs, which are sorted already.
        rels.sort_by_key(|&(v, rel, _)| (v, rel));
        for run in rels.chunk_by(|a, b| a.0 == b.0) {
            rows.targets.push(run[0].0);
            rows.weights.push(run.iter().fold(0.0, |s, r| s + r.2));
        }
        rows.end_row(u);
    }
    rows
}

impl Rows {
    /// Ends row `u`, whose entries were pushed since the last row ended: its end, its
    /// strength and its weight to itself and higher neighbours, each added in entry order.
    fn end_row(&mut self, u: u32) {
        let start = self.ends.last().copied().unwrap_or(0);
        let (mut strength, mut upper) = (0.0, 0.0);
        for (&v, &w) in self.targets[start..].iter().zip(&self.weights[start..]) {
            strength += if v == u { 2.0 * w } else { w };
            if v >= u {
                upper += w;
            }
        }
        self.ends.push(self.targets.len());
        self.strengths.push(strength);
        self.upper.push(upper);
    }
}

/// The graph of `n` rows built in `parts`, in node order, for export `csr`.
fn assemble(csr: u64, n: usize, parts: Vec<Rows>) -> UndirectedGraph {
    let entries = parts.iter().map(|p| p.targets.len()).sum();
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let mut g = UndirectedGraph {
        id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        csr,
        offsets: Vec::with_capacity(n + 1),
        targets: Vec::with_capacity(entries),
        weights: Vec::with_capacity(entries),
        strengths: Vec::with_capacity(n),
        total: 0.0,
    };
    g.offsets.push(0);
    // In node order, so the total is the same however the nodes were split.
    for p in parts {
        let base = g.targets.len();
        g.offsets.extend(p.ends.iter().map(|e| base + e));
        g.targets.extend_from_slice(&p.targets);
        g.weights.extend_from_slice(&p.weights);
        g.strengths.extend_from_slice(&p.strengths);
        g.total = p.upper.iter().fold(g.total, |s, w| s + w);
    }
    g
}

/// `types` ascending, without repeats.
fn distinct(types: &[u32]) -> Vec<u32> {
    let mut t = types.to_vec();
    t.sort_unstable();
    t.dedup();
    t
}

// ---------------------------------------------------------------------------------------
// Community quality
// ---------------------------------------------------------------------------------------

/// The weights of the communities of an [`UndirectedGraph`] whose nodes are assigned to
/// communities, and the modularity and conductance they give.
///
/// For each community C, in [`ids`](Self::ids) order:
/// * [`internal`](Self::internal): L_C, the weight of the relationships with both ends in
///   C, each once (a self-loop once);
/// * [`strength`](Self::strength): d_C, the sum of the strengths of C's nodes;
/// * [`cut`](Self::cut): the weight of the relationships with exactly one end in C.
///
/// Sums run in a fixed order, per node over its row, then per community over its nodes by
/// index, so the result does not depend on the number of threads. With integer weights
/// they are exact while they stay below 2^53.
#[derive(Clone, Debug, PartialEq)]
pub struct CommunityWeights {
    ids: Vec<u64>,
    internal: Vec<f64>,
    strength: Vec<f64>,
    cut: Vec<f64>,
    total: f64,
}

impl CommunityWeights {
    /// The communities of `graph` that `community` assigns: per node index, the id of the
    /// node's community, or `None` for a node in none. Such a node adds to no community,
    /// but its relationships still count in the total weight, in its neighbours' strengths
    /// and in their communities' cuts. Rows are read on `cpu`'s threads.
    ///
    /// Panics if `community` does not hold one entry per node of `graph`.
    pub fn build(graph: &UndirectedGraph, community: &[Option<u64>], cpu: &CpuKernels) -> CommunityWeights {
        let n = graph.node_count();
        assert_eq!(community.len(), n, "one community entry per node");
        let per_node: Vec<(f64, f64)> = cpu
            .split_by_work(
                n,
                |i| graph.neighbors(i as u32).len(),
                |r| r.map(|u| node_weights(graph, community, u as u32)).collect::<Vec<_>>(),
            )
            .concat();
        // By community, then node index.
        let mut members: Vec<(u64, u32)> =
            community.iter().enumerate().filter_map(|(i, c)| c.map(|c| (c, i as u32))).collect();
        members.sort_unstable();
        let mut w = CommunityWeights {
            ids: Vec::new(),
            internal: Vec::new(),
            strength: Vec::new(),
            cut: Vec::new(),
            total: graph.total_weight(),
        };
        for group in members.chunk_by(|a, b| a.0 == b.0) {
            let (mut internal, mut strength, mut cut) = (0.0, 0.0, 0.0);
            for &(_, u) in group {
                let (inside, outside) = per_node[u as usize];
                internal += inside;
                strength += graph.strength(u);
                cut += outside;
            }
            w.ids.push(group[0].0);
            w.internal.push(internal);
            w.strength.push(strength);
            w.cut.push(cut);
        }
        w
    }

    /// The community ids, ascending: those of at least one node.
    pub fn ids(&self) -> &[u64] {
        &self.ids
    }

    /// Per community, L_C: the weight of the relationships with both ends in it, each once.
    pub fn internal(&self) -> &[f64] {
        &self.internal
    }

    /// Per community, d_C: the sum of its nodes' strengths, self-loops counted twice.
    pub fn strength(&self) -> &[f64] {
        &self.strength
    }

    /// Per community: the weight of the relationships with exactly one end in it.
    pub fn cut(&self) -> &[f64] {
        &self.cut
    }

    /// m: the weight of all relationships of the graph, each once.
    pub fn total_weight(&self) -> f64 {
        self.total
    }

    /// Per community C, its share of the graph's modularity: L_C / m - (d_C / 2m)^2
    /// (resolution 1). The shares add up to the modularity of the assignment.
    ///
    /// * Computed as (4 m L_C - d_C^2) / (4 m^2): with integer weights and 4 m^2 below
    ///   2^53, the exact value rounded once.
    /// * If m is 0, every community has 0.
    pub fn modularity(&self) -> Vec<f64> {
        self.modularity_at(1.0)
    }

    /// [`modularity`](Self::modularity) at resolution `gamma`: L_C / m - gamma (d_C / 2m)^2,
    /// computed as (4 m L_C - gamma d_C^2) / (4 m^2). At 1 it is the same, bit for bit.
    pub fn modularity_at(&self, gamma: f64) -> Vec<f64> {
        let m = self.total;
        self.internal
            .iter()
            .zip(&self.strength)
            .map(|(&l, &d)| if m == 0.0 { 0.0 } else { (4.0 * m * l - gamma * (d * d)) / (4.0 * m * m) })
            .collect()
    }

    /// Per community: cut_C / d_C, the share of its nodes' relationship weight that leaves
    /// it, from 0 to 1. `None` where d_C is 0: its nodes have no relationships, or only
    /// ones weighing 0.
    pub fn conductance(&self) -> Vec<Option<f64>> {
        self.cut.iter().zip(&self.strength).map(|(&cut, &d)| (d > 0.0).then(|| cut / d)).collect()
    }
}

/// Node `u`'s share of its community's weights: its relationships with both ends in the
/// community, counted at the lower end so each counts once (its self-loop included), and
/// those with the other end outside it. Zero for a node in no community.
fn node_weights(graph: &UndirectedGraph, community: &[Option<u64>], u: u32) -> (f64, f64) {
    let Some(c) = community[u as usize] else { return (0.0, 0.0) };
    let (mut inside, mut outside) = (0.0, 0.0);
    for (&v, &w) in graph.neighbors(u).iter().zip(graph.weights(u)) {
        if community[v as usize] != Some(c) {
            outside += w;
        } else if v >= u {
            inside += w;
        }
    }
    (inside, outside)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MemoryGraph, NodeId, PersistentGraph, PersistentOptions};
    use std::collections::BTreeMap;

    /// A relationship: start, end, type and its property `w` (`None`: not set).
    type Rel = (usize, usize, &'static str, Option<Value>);

    fn w(v: impl Into<Value>) -> Option<Value> {
        Some(v.into())
    }

    /// Creates `nodes` nodes, then `rels` among them, in order.
    fn fill(g: &mut dyn GraphStore, nodes: usize, rels: &[Rel]) -> Vec<NodeId> {
        let n: Vec<NodeId> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        for (a, b, t, prop) in rels {
            let props = prop.iter().map(|v| ("w".to_string(), v.clone())).collect();
            g.create_relationship(n[*a], n[*b], t, props).unwrap();
        }
        n
    }

    fn type_ids(csr: &Csr, names: &[&str]) -> Vec<u32> {
        csr.type_ids(&names.iter().map(|t| t.to_string()).collect::<Vec<_>>())
    }

    /// The view of the relationships of `types`, weighted by `w` or not.
    fn view(g: &dyn GraphStore, types: &[&str], weighted: bool) -> UndirectedGraph {
        let csr = Csr::build(g).unwrap();
        let types = type_ids(&csr, types);
        let weights = weighted.then(|| RelWeights::build(g, &csr, &types, "w").unwrap());
        UndirectedGraph::build(&csr, &types, weights.as_ref(), &CpuKernels::new())
    }

    /// Every row, as (neighbour, weight) pairs.
    fn rows(g: &UndirectedGraph) -> Vec<Vec<(u32, f64)>> {
        (0..g.node_count() as u32)
            .map(|i| g.neighbors(i).iter().copied().zip(g.weights(i).iter().copied()).collect())
            .collect()
    }

    fn strengths(g: &UndirectedGraph) -> Vec<f64> {
        (0..g.node_count() as u32).map(|i| g.strength(i)).collect()
    }

    /// Rows of (neighbour, weight as bits).
    type RowBits = Vec<Vec<(u32, u64)>>;

    fn row_bits(rows: Vec<Vec<(u32, f64)>>) -> RowBits {
        rows.into_iter().map(|r| r.into_iter().map(|(v, w)| (v, w.to_bits())).collect()).collect()
    }

    /// The rows, strengths and total weight, as bits.
    fn bits(g: &UndirectedGraph) -> (RowBits, Vec<u64>, u64) {
        (row_bits(rows(g)), strengths(g).into_iter().map(f64::to_bits).collect(), g.total_weight().to_bits())
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// `count` relationships of types A, B and C among `nodes` nodes, with self-loops,
    /// parallel and two-way relationships, a few hubs, and weights missing, integer or
    /// float (only whole numbers with `integers`).
    fn random_rels(seed: u64, nodes: usize, count: usize, integers: bool) -> Vec<Rel> {
        let mut rng = Rng(seed);
        let mut last = (0, 0);
        (0..count)
            .map(|_| {
                let a = rng.below(nodes as u64) as usize;
                let (a, b) = match rng.below(10) {
                    0 => (a, a),
                    1 => (last.1, last.0),
                    2 => last,
                    3 => (a, rng.below(8) as usize),
                    _ => (a, rng.below(nodes as u64) as usize),
                };
                last = (a, b);
                let t = ["A", "B", "C"][rng.below(3) as usize];
                let prop = match rng.below(10) {
                    0 => None,
                    1 | 2 => w(rng.below(1000) as i64),
                    _ if integers => w(rng.below(1000) as f64),
                    _ => w(rng.below(1 << 40) as f64 / 3e6),
                };
                (a, b, t, prop)
            })
            .collect()
    }

    /// The rows `rels` should give (no node deleted): per pair, the weights of its
    /// relationships of `types` added in creation order, which is id order.
    fn expected(nodes: usize, rels: &[Rel], types: &[&str]) -> Vec<Vec<(u32, f64)>> {
        let mut pairs: BTreeMap<(u32, u32), f64> = BTreeMap::new();
        for (a, b, t, prop) in rels {
            if types.contains(t) {
                let (a, b) = (*a.min(b) as u32, *a.max(b) as u32);
                *pairs.entry((a, b)).or_insert(0.0) += weight(prop.clone(), "w", RelId(0)).unwrap();
            }
        }
        let mut rows = vec![Vec::new(); nodes];
        for (&(a, b), &x) in &pairs {
            rows[a as usize].push((b, x));
            if a != b {
                rows[b as usize].push((a, x));
            }
        }
        for r in &mut rows {
            r.sort_by_key(|e| e.0);
        }
        rows
    }

    #[test]
    fn parallel_relationships_merge() {
        let mut g = MemoryGraph::new();
        fill(
            &mut g,
            3,
            &[
                (0, 1, "A", w(1)),
                (1, 0, "A", w(2.5)),
                (0, 1, "B", w(4)),
                (1, 0, "B", None),
                (1, 2, "A", w(0.5)),
                (2, 1, "B", w(3)),
            ],
        );
        let v = view(&g, &["A", "B"], true);
        assert_eq!(rows(&v), [vec![(1, 8.5)], vec![(0, 8.5), (2, 3.5)], vec![(1, 3.5)]]);
        assert_eq!(strengths(&v), [8.5, 12.0, 3.5]);
        assert_eq!(v.total_weight(), 12.0);
        // Unweighted, every relationship weighs 1.
        let v = view(&g, &["A", "B"], false);
        assert_eq!(rows(&v), [vec![(1, 4.0)], vec![(0, 4.0), (2, 2.0)], vec![(1, 2.0)]]);
        assert_eq!((strengths(&v), v.total_weight()), (vec![4.0, 6.0, 2.0], 6.0));
    }

    #[test]
    fn self_loops_count_once_in_the_row_and_twice_in_the_strength() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 2, &[(0, 0, "A", w(2)), (0, 1, "A", w(1)), (0, 0, "B", w(3)), (1, 1, "B", None)]);
        let v = view(&g, &["A", "B"], true);
        assert_eq!(rows(&v), [vec![(0, 5.0), (1, 1.0)], vec![(0, 1.0), (1, 1.0)]]);
        assert_eq!(strengths(&v), [11.0, 3.0]);
        assert_eq!(v.total_weight(), 7.0);
        let v = view(&g, &["A", "B"], false);
        assert_eq!(rows(&v), [vec![(0, 2.0), (1, 1.0)], vec![(0, 1.0), (1, 1.0)]]);
        assert_eq!((strengths(&v), v.total_weight()), (vec![5.0, 3.0], 4.0));
    }

    #[test]
    fn missing_weights_count_as_one() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 3, &[(0, 1, "A", None), (1, 2, "A", w(2)), (2, 0, "A", None)]);
        let csr = Csr::build(&g).unwrap();
        let all = csr.type_ids(&[]);
        let weights = RelWeights::build(&g, &csr, &all, "w").unwrap();
        assert_eq!(weights.of(0), Some(&[1.0, 2.0, 1.0][..]));
        assert_eq!(weight(Some(Value::Null), "w", RelId(0)), Ok(1.0));
        // A property no relationship has: the same as no weights.
        let nothing = RelWeights::build(&g, &csr, &all, "nothing").unwrap();
        let cpu = CpuKernels::new();
        let a = UndirectedGraph::build(&csr, &all, Some(&nothing), &cpu);
        let b = UndirectedGraph::build(&csr, &all, None, &cpu);
        assert_eq!(bits(&a), bits(&b));
        assert_eq!(rows(&a), [vec![(1, 1.0), (2, 1.0)], vec![(0, 1.0), (2, 1.0)], vec![(0, 1.0), (1, 1.0)]]);
    }

    #[test]
    fn integer_and_float_weights() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 2, &[(0, 1, "A", w(3)), (0, 1, "A", w(0.25)), (1, 0, "A", w(1i64 << 40)), (1, 1, "A", w(0))]);
        let csr = Csr::build(&g).unwrap();
        let weights = RelWeights::build(&g, &csr, &[0], "w").unwrap();
        assert_eq!(weights.of(0), Some(&[3.0, 0.25, 2f64.powi(40), 0.0][..]));
        let v = UndirectedGraph::build(&csr, &[0], Some(&weights), &CpuKernels::new());
        let pair = 3.25 + 2f64.powi(40);
        assert_eq!(rows(&v), [vec![(1, pair)], vec![(0, pair), (1, 0.0)]]);
        assert_eq!(v.total_weight(), pair);
    }

    #[test]
    fn invalid_weights_are_type_errors() {
        let cases = [
            (Value::from("1"), "STRING"),
            (Value::list(vec![Value::Int(1)]), "LIST"),
            (Value::Bool(true), "BOOLEAN"),
            (Value::Float(f64::NAN), "NaN"),
            (Value::Float(f64::INFINITY), "Infinity"),
            (Value::Float(f64::NEG_INFINITY), "-Infinity"),
            (Value::Int(-1), "-1"),
            (Value::Float(-0.5), "-0.5"),
        ];
        for (bad, shown) in cases {
            let mut g = MemoryGraph::new();
            fill(&mut g, 2, &[(0, 1, "A", w(1)), (1, 0, "B", Some(bad.clone()))]);
            let csr = Csr::build(&g).unwrap();
            let Error::Type(msg) = RelWeights::build(&g, &csr, &csr.type_ids(&[]), "w").unwrap_err() else {
                panic!("{bad:?}: not a type error");
            };
            assert!(msg.contains("`w` of relationship") && msg.ends_with(&format!(" is {shown}")), "{msg}");
            // Types not chosen are not read.
            assert!(RelWeights::build(&g, &csr, &type_ids(&csr, &["A"]), "w").is_ok());
        }
        // -0.0 is not negative: it weighs 0.
        let mut g = MemoryGraph::new();
        fill(&mut g, 2, &[(0, 1, "A", w(-0.0))]);
        let csr = Csr::build(&g).unwrap();
        let weights = RelWeights::build(&g, &csr, &[0], "w").unwrap();
        assert_eq!(weights.of(0).unwrap()[0].to_bits(), 0f64.to_bits());
    }

    #[test]
    fn isolated_and_deleted_nodes() {
        let mut g = MemoryGraph::new();
        let n = fill(&mut g, 6, &[(0, 2, "A", w(2)), (2, 5, "A", w(3)), (1, 3, "A", w(1))]);
        g.delete_node(n[1], true).unwrap();
        g.delete_node(n[3], false).unwrap();
        // Nodes 0, 2, 4 and 5 are left, as indexes 0 to 3; 4 (index 2) has no relationships.
        let v = view(&g, &["A"], true);
        assert_eq!(v.node_count(), 4);
        assert_eq!(rows(&v), [vec![(1, 2.0)], vec![(0, 2.0), (3, 3.0)], vec![], vec![(1, 3.0)]]);
        assert_eq!(strengths(&v), [2.0, 5.0, 0.0, 3.0]);
        assert_eq!(v.strength(2).to_bits(), 0f64.to_bits());
        assert_eq!(v.total_weight(), 5.0);
        // A store without relationships.
        let mut g = MemoryGraph::new();
        fill(&mut g, 3, &[]);
        let v = view(&g, &["A"], true);
        assert_eq!((rows(&v), v.total_weight()), (vec![vec![]; 3], 0.0));
        let v = view(&MemoryGraph::new(), &[], false);
        assert_eq!((v.node_count(), v.total_weight()), (0, 0.0));
    }

    #[test]
    fn only_the_chosen_types() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 3, &[(0, 1, "A", w(1)), (0, 1, "B", w(10)), (1, 2, "C", w(100)), (2, 2, "B", w(5))]);
        let csr = Csr::build(&g).unwrap();
        let types = type_ids(&csr, &["C", "A"]);
        let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
        let b = csr.type_id("B").unwrap();
        assert!(weights.of(b).is_none() && types.iter().all(|&t| weights.of(t).is_some()));
        let cpu = CpuKernels::new();
        let v = UndirectedGraph::build(&csr, &types, Some(&weights), &cpu);
        assert_eq!(rows(&v), [vec![(1, 1.0)], vec![(0, 1.0), (2, 100.0)], vec![(1, 100.0)]]);
        assert_eq!(v.total_weight(), 101.0);
        // Type ids repeated and out of order are the same set.
        let mixed: Vec<u32> = types.iter().rev().chain(&types).copied().collect();
        assert_eq!(bits(&UndirectedGraph::build(&csr, &mixed, Some(&weights), &cpu)), bits(&v));
        // No types: no relationships.
        let none = UndirectedGraph::build(&csr, &[], None, &cpu);
        assert_eq!((rows(&none), none.total_weight()), (vec![vec![]; 3], 0.0));
    }

    #[test]
    #[should_panic(expected = "relationship weights read for another export")]
    fn weights_belong_to_their_export() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 2, &[(0, 1, "A", w(1))]);
        let (one, other) = (Csr::build(&g).unwrap(), Csr::build(&g).unwrap());
        let weights = RelWeights::build(&g, &one, &[0], "w").unwrap();
        UndirectedGraph::build(&other, &[0], Some(&weights), &CpuKernels::new());
    }

    #[test]
    fn rows_hold_the_same_weight_bit_for_bit() {
        // These weights add up to different floats in different orders.
        assert_ne!((0.3 + 0.1) + 0.2, (0.3 + 0.2) + 0.1);
        let mut g = MemoryGraph::new();
        fill(&mut g, 2, &[(1, 0, "A", w(0.3)), (0, 1, "B", w(0.2)), (1, 0, "B", w(0.1))]);
        let v = view(&g, &["A", "B"], true);
        let in_id_order: f64 = (0.3 + 0.2) + 0.1;
        assert_eq!(v.weights(0)[0].to_bits(), in_id_order.to_bits());
        assert_eq!(v.weights(1)[0].to_bits(), in_id_order.to_bits());
    }

    #[test]
    fn strengths_add_up_to_twice_the_total_weight() {
        let (nodes, types) = (300, ["A", "B", "C"]);
        let rels = random_rels(7, nodes, 3000, true);
        let mut g = MemoryGraph::new();
        fill(&mut g, nodes, &rels);
        let v = view(&g, &types, true);
        let sum: i64 = rels.iter().map(|r| weight(r.3.clone(), "w", RelId(0)).unwrap() as i64).sum();
        assert_eq!(v.total_weight(), sum as f64);
        assert_eq!(strengths(&v).iter().sum::<f64>(), 2.0 * v.total_weight());
        let sub = view(&g, &types[..2], true);
        assert_eq!(strengths(&sub).iter().sum::<f64>(), 2.0 * sub.total_weight());
        assert!(sub.total_weight() < v.total_weight());
    }

    #[test]
    fn the_same_on_any_number_of_threads() {
        // Enough nodes to be split eight ways.
        let nodes = 40_000;
        let rels = random_rels(11, nodes, 100_000, false);
        let mut g = MemoryGraph::new();
        fill(&mut g, nodes, &rels);
        let csr = Csr::build(&g).unwrap();
        for names in [&["A", "B", "C"][..], &["B"]] {
            let types = type_ids(&csr, names);
            let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
            let one = UndirectedGraph::build(&csr, &types, Some(&weights), &CpuKernels::with_threads(1));
            let eight = UndirectedGraph::build(&csr, &types, Some(&weights), &CpuKernels::with_threads(8));
            assert_eq!(bits(&one), bits(&eight));
            assert_eq!(one.csr_id(), csr.id());
            // Against the rows summed pair by pair.
            let want = expected(nodes, &rels, names);
            let strength =
                |i: usize| want[i].iter().fold(0.0, |s, &(v, w)| s + if v == i as u32 { 2.0 * w } else { w });
            assert!((0..nodes).all(|i| one.strength(i as u32).to_bits() == strength(i).to_bits()));
            assert_eq!(bits(&one).0, row_bits(want));
            assert!(one.memory_bytes() >= one.weights.len() * 12);
        }
    }

    #[test]
    fn weights_from_a_persistent_store() {
        struct Dir(std::path::PathBuf);
        impl Drop for Dir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = Dir(std::env::temp_dir().join(format!("graphbuff-undirected-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&dir.0);

        let (nodes, types) = (200, ["A", "C"]);
        let rels = random_rels(5, nodes, 2000, false);
        let mut memory = MemoryGraph::new();
        fill(&mut memory, nodes, &rels);
        // A low dense threshold, so the hubs keep their relationships grouped by type.
        let mut disk = PersistentGraph::open(PersistentOptions::new(&dir.0).dense_threshold(8)).unwrap();
        disk.begin().unwrap();
        fill(&mut disk, nodes, &rels);
        disk.commit().unwrap();
        let snapshot = disk.snapshot().unwrap();

        let read = |g: &dyn GraphStore| {
            let csr = Csr::build(g).unwrap();
            let ids = type_ids(&csr, &types);
            let weights = RelWeights::build(g, &csr, &ids, "w").unwrap();
            let by_name: Vec<Vec<f64>> =
                types.iter().map(|t| weights.of(csr.type_id(t).unwrap()).unwrap().to_vec()).collect();
            (by_name, bits(&UndirectedGraph::build(&csr, &ids, Some(&weights), &CpuKernels::new())))
        };
        let (from_memory, from_disk) = (read(&memory), read(&*snapshot));
        assert_eq!(from_disk, from_memory);
        assert_eq!(from_disk.1.0, row_bits(expected(nodes, &rels, &types)));
    }

    /// Ids, internal weights, strengths and cuts.
    type Sums = (Vec<u64>, Vec<f64>, Vec<f64>, Vec<f64>);

    fn sums(c: &CommunityWeights) -> Sums {
        (c.ids().to_vec(), c.internal().to_vec(), c.strength().to_vec(), c.cut().to_vec())
    }

    #[test]
    fn community_weights_by_hand() {
        let mut g = MemoryGraph::new();
        fill(
            &mut g,
            6,
            &[
                (0, 1, "A", w(2)),
                (1, 0, "A", w(1)),
                (1, 2, "A", w(4)),
                (2, 2, "A", w(5)),
                (2, 3, "A", w(1)),
                (3, 4, "A", w(2.0)),
                (4, 5, "A", None),
                (5, 5, "A", None),
            ],
        );
        // Node 3 is in no community; 2 and 4 are in one without being neighbours.
        let community = [Some(7), Some(7), Some(3), None, Some(3), Some(9)];
        let cpu = CpuKernels::new();
        let c = CommunityWeights::build(&view(&g, &["A"], true), &community, &cpu);
        assert_eq!(sums(&c), (vec![3, 7, 9], vec![5.0, 3.0, 1.0], vec![18.0, 10.0, 3.0], vec![8.0, 4.0, 1.0]));
        assert_eq!(c.total_weight(), 17.0);
        // (4 m L - d^2) / 4 m^2, each rounded once.
        assert_eq!(c.modularity(), [16.0 / 1156.0, 104.0 / 1156.0, 59.0 / 1156.0]);
        assert_eq!(c.conductance(), [Some(8.0 / 18.0), Some(0.4), Some(1.0 / 3.0)]);
        // Unweighted: the two relationships between 0 and 1 count 2, each self-loop 1.
        let c = CommunityWeights::build(&view(&g, &["A"], false), &community, &cpu);
        assert_eq!(sums(&c), (vec![3, 7, 9], vec![1.0, 2.0, 1.0], vec![6.0, 5.0, 3.0], vec![4.0, 1.0, 1.0]));
        assert_eq!(c.modularity(), [-4.0 / 256.0, 39.0 / 256.0, 23.0 / 256.0]);
        assert_eq!(c.conductance(), [Some(4.0 / 6.0), Some(0.2), Some(1.0 / 3.0)]);
        // In every community: d = 2 L + cut.
        for i in 0..3 {
            assert_eq!(c.strength()[i], 2.0 * c.internal()[i] + c.cut()[i]);
        }
    }

    #[test]
    fn communities_without_relationships() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 5, &[(0, 1, "A", w(2)), (1, 0, "B", w(0))]);
        let community = [Some(u64::MAX >> 1), Some(u64::MAX >> 1), Some(4), Some(4), Some(0)];
        let cpu = CpuKernels::new();
        // One community holds every relationship: no share of modularity, no cut. The
        // others have none: no share either, and no conductance.
        let c = CommunityWeights::build(&view(&g, &["A", "B"], true), &community, &cpu);
        assert_eq!(c.ids(), [0, 4, u64::MAX >> 1]);
        assert_eq!((c.modularity(), c.conductance()), (vec![0.0; 3], vec![None, None, Some(0.0)]));
        assert!(c.modularity().iter().all(|q| q.is_sign_positive()));
        // Relationships weighing 0: m is 0, and every share 0.
        let c = CommunityWeights::build(&view(&g, &["B"], true), &community, &cpu);
        assert_eq!((c.total_weight(), c.strength()), (0.0, &[0.0; 3][..]));
        assert_eq!((c.modularity(), c.conductance()), (vec![0.0; 3], vec![None; 3]));
        // No relationships of the types.
        let c = CommunityWeights::build(&view(&g, &["C"], false), &community, &cpu);
        assert_eq!((c.modularity(), c.conductance()), (vec![0.0; 3], vec![None; 3]));
        // No community at all, and no nodes.
        let c = CommunityWeights::build(&view(&g, &["A"], false), &[None; 5], &cpu);
        assert_eq!((c.ids(), c.total_weight()), (&[][..], 1.0));
        assert!(c.modularity().is_empty() && c.conductance().is_empty());
        let c = CommunityWeights::build(&view(&MemoryGraph::new(), &[], false), &[], &cpu);
        assert_eq!(sums(&c), (vec![], vec![], vec![], vec![]));
    }

    #[test]
    #[should_panic(expected = "one community entry per node")]
    fn one_community_entry_per_node() {
        let mut g = MemoryGraph::new();
        fill(&mut g, 2, &[(0, 1, "A", None)]);
        CommunityWeights::build(&view(&g, &["A"], false), &[Some(0)], &CpuKernels::new());
    }
}
