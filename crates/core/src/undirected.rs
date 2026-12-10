//! A weighted undirected view of a [`Csr`] export, the input of community detection.
//!
//! * [`RelWeights`]: a numeric relationship property as `f64`, one array per type in the
//!   order of its outgoing adjacency. Missing and `null` values weigh 1.0.
//! * [`UndirectedGraph`]: one row per node of the export. A row lists each neighbour once,
//!   sorted by index, with the summed weight of every relationship between the two (of
//!   the chosen types, in either direction).
//! * A self-loop is one entry in its node's row and counts twice in the node's strength.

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
#[derive(Clone, Debug)]
pub struct UndirectedGraph {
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
        let parts = cpu.split(n, |r| rows(&layouts, r));
        let entries = parts.iter().map(|p| p.targets.len()).sum();
        let mut g = UndirectedGraph {
            csr: csr.id(),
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

    /// Nodes in the view: every node of the export.
    pub fn node_count(&self) -> usize {
        self.strengths.len()
    }

    /// The [`Csr::id`] of the export the view was built from.
    pub fn csr_id(&self) -> u64 {
        self.csr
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
        let start = rows.targets.len();
        for run in rels.chunk_by(|a, b| a.0 == b.0) {
            rows.targets.push(run[0].0);
            rows.weights.push(run.iter().fold(0.0, |s, r| s + r.2));
        }
        let (mut strength, mut upper) = (0.0, 0.0);
        for (&v, &w) in rows.targets[start..].iter().zip(&rows.weights[start..]) {
            strength += if v == u { 2.0 * w } else { w };
            if v >= u {
                upper += w;
            }
        }
        rows.ends.push(rows.targets.len());
        rows.strengths.push(strength);
        rows.upper.push(upper);
    }
    rows
}

/// `types` ascending, without repeats.
fn distinct(types: &[u32]) -> Vec<u32> {
    let mut t = types.to_vec();
    t.sort_unstable();
    t.dedup();
    t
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
}
