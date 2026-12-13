//! Speaker–listener label propagation (SLLPA): overlapping communities over an
//! [`UndirectedGraph`].
//!
//! * [`sllpa`]: the iterations, then the labels each node keeps.
//! * [`LabelMemory`]: per node, the labels it has heard and how often.
//! * [`Kernels::sllpa_listen`]: the label each node hears in one iteration: every node
//!   speaks one label to all its neighbours ([`spoken_label`]), then hears the label with
//!   the most weight ([`heard_label`]).
//! * [`node_stream`]: the random numbers of one node in one iteration.
//! * Each iteration reads the memories as they were before it, and each node draws from a
//!   stream of its own, so results are the same on every run and on any number of threads.

use crate::rng::SplitMix64;
use crate::{Kernels, Result, UndirectedGraph};

/// The settings of [`sllpa`].
#[derive(Clone, Debug, PartialEq)]
pub struct SllpaSettings {
    /// Iterations, at least 1.
    pub max_iterations: u32,
    /// The smallest share of a node's memory a label needs to be kept, in `0..=1`.
    pub min_association_strength: f64,
    /// The seed of every [`node_stream`].
    pub random_seed: u64,
}

impl Default for SllpaSettings {
    /// 20 iterations, strength 0.2 (Neo4j GDS's default), seed 0.
    fn default() -> Self {
        SllpaSettings { max_iterations: 20, min_association_strength: 0.2, random_seed: 0 }
    }
}

/// Runs `settings.max_iterations` iterations of [`Kernels::sllpa_listen`] over `graph`,
/// then returns per node the labels it keeps ([`LabelMemory::associations`]). A label is
/// the index of the node it started at. `interrupt` is called between iterations; its
/// error ends the call.
pub fn sllpa(
    kernels: &dyn Kernels,
    graph: &UndirectedGraph,
    settings: &SllpaSettings,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Vec<Vec<u32>>> {
    let mut memory = LabelMemory::new(graph.node_count());
    for _ in 0..settings.max_iterations {
        let heard = kernels.sllpa_listen(graph, &memory, settings.random_seed);
        memory.remember(&heard);
        interrupt()?;
    }
    Ok(memory.associations(settings.min_association_strength))
}

/// Per node, the labels it has heard, with how often.
///
/// * Every node starts with its own index once.
/// * Each iteration adds one label to every node, so all nodes hold [`size`](Self::size)
///   labels, counted with repeats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelMemory {
    /// Per node, `(label, count)` by label ascending.
    rows: Vec<Vec<(u32, u32)>>,
    size: u32,
}

impl LabelMemory {
    /// The memories of `n` nodes, each holding its own index once.
    pub fn new(n: usize) -> LabelMemory {
        LabelMemory { rows: (0..n as u32).map(|v| vec![(v, 1)]).collect(), size: 1 }
    }

    pub fn node_count(&self) -> usize {
        self.rows.len()
    }

    /// The labels each node holds, with repeats: 1 plus the iterations remembered.
    pub fn size(&self) -> u32 {
        self.size
    }

    /// Node `v`'s labels and their counts, by label ascending. The counts add up to
    /// [`size`](Self::size).
    pub fn labels(&self, v: u32) -> &[(u32, u32)] {
        &self.rows[v as usize]
    }

    /// A label of node `v`, each with probability count / size: for `r` the next number
    /// of `rng` below the size, the label at which the counts, added by label, pass `r`.
    pub fn speak(&self, v: u32, rng: &mut SplitMix64) -> u32 {
        let mut r = rng.below(self.size as usize) as u32;
        for &(label, count) in &self.rows[v as usize] {
            if r < count {
                return label;
            }
            r -= count;
        }
        unreachable!("the counts add up to the size")
    }

    /// Adds `heard[v]` to the memory of each node `v`. Panics unless there is one label
    /// per node.
    pub fn remember(&mut self, heard: &[u32]) {
        assert_eq!(heard.len(), self.rows.len(), "one heard label per node");
        for (row, &label) in self.rows.iter_mut().zip(heard) {
            match row.binary_search_by_key(&label, |&(l, _)| l) {
                Ok(at) => row[at].1 += 1,
                Err(at) => row.insert(at, (label, 1)),
            }
        }
        self.size += 1;
    }

    /// Per node, ascending, the labels whose share of its memory (count / size) is at
    /// least `min_strength`. A node without such a label keeps its most frequent one, on
    /// a tie the smallest.
    pub fn associations(&self, min_strength: f64) -> Vec<Vec<u32>> {
        let size = f64::from(self.size);
        self.rows
            .iter()
            .map(|row| {
                let kept: Vec<u32> =
                    row.iter().filter(|&&(_, count)| f64::from(count) / size >= min_strength).map(|&(l, _)| l).collect();
                if !kept.is_empty() {
                    return kept;
                }
                // `max_by_key` keeps the last of equal counts; reversed, that is the smallest label.
                row.iter().rev().max_by_key(|&&(_, count)| count).map(|&(l, _)| vec![l]).unwrap_or_default()
            })
            .collect()
    }
}

/// The random numbers of node `v` in iteration `iteration` (from 0) for `seed`:
/// `SplitMix64::new(seed).stream(iteration).stream(v)`. The first picks the label `v`
/// speaks ([`LabelMemory::speak`]), the second breaks a tie in what it hears.
pub fn node_stream(seed: u64, iteration: u32, v: u32) -> SplitMix64 {
    SplitMix64::new(seed).stream(u64::from(iteration)).stream(u64::from(v))
}

/// The label node `v` speaks in the iteration `memory` is at (`memory.size() - 1`), to all
/// its neighbours: drawn from its memory with the first number of its [`node_stream`].
pub fn spoken_label(memory: &LabelMemory, v: u32, seed: u64) -> u32 {
    memory.speak(v, &mut node_stream(seed, memory.size() - 1, v))
}

/// The label node `v` of `graph` hears in [`Kernels::sllpa_listen`], its neighbours having
/// spoken `spoken` ([`spoken_label`]) in the iteration `memory` is at. `votes` is scratch
/// space.
///
/// * Each neighbour's label votes with the weight of the pair. Self-loops and entries of
///   weight 0 do not vote.
/// * The node hears the label with the largest summed weight, each label's weights added
///   in neighbour order. On a tie, the second number of the node's [`node_stream`] below
///   the number of tied labels picks one, counted by label ascending.
/// * A node without votes hears the label it spoke itself.
pub fn heard_label(
    graph: &UndirectedGraph,
    memory: &LabelMemory,
    spoken: &[u32],
    v: u32,
    seed: u64,
    votes: &mut Vec<(u32, f64)>,
) -> u32 {
    votes.clear();
    for (&u, &w) in graph.neighbors(v).iter().zip(graph.weights(v)) {
        if u != v && w > 0.0 {
            votes.push((spoken[u as usize], w));
        }
    }
    if votes.is_empty() {
        return spoken[v as usize];
    }
    // A stable sort: each label's weights stay in neighbour order.
    votes.sort_by_key(|&(label, _)| label);
    let sums = || votes.chunk_by(|a, b| a.0 == b.0).map(|run| (run[0].0, run.iter().fold(0.0, |s, &(_, w)| s + w)));
    let (mut most, mut tied) = (0.0, 0);
    for (_, sum) in sums() {
        if sum > most {
            (most, tied) = (sum, 1);
        } else if sum == most {
            tied += 1;
        }
    }
    let pick = if tied > 1 {
        let mut rng = node_stream(seed, memory.size() - 1, v);
        rng.next_u64();
        rng.below(tied)
    } else {
        0
    };
    sums().filter(|&(_, sum)| sum == most).nth(pick).map(|(label, _)| label).expect("a tied label")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Csr, CpuKernels, GraphStore, MemoryGraph, RelWeights, Value};
    use std::collections::BTreeMap;

    #[test]
    fn speaking_follows_the_counts() {
        let mut m = LabelMemory::new(3);
        m.remember(&[2, 2, 2]);
        m.remember(&[2, 0, 1]);
        assert_eq!((m.size(), m.labels(0), m.labels(1), m.labels(2)), (3, &[(0, 1), (2, 2)][..], &[(0, 1), (1, 1), (2, 1)][..], &[(1, 1), (2, 2)][..]));
        // Number r below 3 picks the label whose counts pass it: 0, 2, 2 for node 0.
        for seed in 0..50 {
            let r = SplitMix64::new(seed).below(3);
            assert_eq!(m.speak(0, &mut SplitMix64::new(seed)), [0, 2, 2][r]);
            assert_eq!(m.speak(2, &mut SplitMix64::new(seed)), [1, 2, 2][r]);
        }
    }

    #[test]
    fn associations_keep_strong_labels() {
        let mut m = LabelMemory::new(2);
        for heard in [[1, 0], [1, 0], [0, 1], [1, 0]] {
            m.remember(&heard);
        }
        // Node 0: label 0 twice, 1 three times; node 1: 0 three times, 1 twice. Size 5.
        assert_eq!(m.associations(0.4), [vec![0, 1], vec![0, 1]]);
        assert_eq!(m.associations(0.5), [vec![1], vec![0]]);
        assert_eq!(m.associations(0.6), [vec![1], vec![0]]);
        assert_eq!(m.associations(0.0), [vec![0, 1], vec![0, 1]]);
        // Without a strong label, the most frequent, on a tie the smallest.
        let mut m = LabelMemory::new(1);
        m.remember(&[5]);
        assert_eq!(m.associations(0.9), [vec![0]]);
    }

    /// The undirected view of `edges` over nodes 0..n, weighted by `weights` or not.
    fn graph(n: usize, edges: &[(usize, usize)], weights: Option<&[f64]>) -> UndirectedGraph {
        let mut g = MemoryGraph::new();
        let ids: Vec<_> = (0..n).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        for (k, &(a, b)) in edges.iter().enumerate() {
            let props = weights.map(|w| ("w".to_string(), Value::Float(w[k]))).into_iter().collect();
            g.create_relationship(ids[a], ids[b], "R", props).unwrap();
        }
        let csr = Csr::build(&g).unwrap();
        let types = csr.type_ids(&[]);
        let w = weights.map(|_| RelWeights::build(&g, &csr, &types, "w").unwrap());
        UndirectedGraph::build(&csr, &types, w.as_ref(), &CpuKernels::new())
    }

    #[test]
    fn neighbours_vote_with_their_weights() {
        // 0 – 1 with weight 3, 0 – 2 and 0 – 3 with weight 1; node 4 alone.
        let g = graph(5, &[(0, 1), (0, 2), (0, 3)], Some(&[3.0, 1.0, 1.0]));
        let m = LabelMemory::new(5);
        let mut votes = Vec::new();
        for seed in 0..20 {
            // Every node spoke its own label, the only one it has.
            let spoken: Vec<u32> = (0..5).map(|v| spoken_label(&m, v, seed)).collect();
            assert_eq!(spoken, [0, 1, 2, 3, 4]);
            assert_eq!(heard_label(&g, &m, &spoken, 0, seed, &mut votes), 1);
            // A node without votes hears itself.
            assert_eq!(heard_label(&g, &m, &spoken, 4, seed, &mut votes), 4);
        }
        // 1 speaks 9, 2 and 3 speak 7: weight 3 against 2, but one vote against two.
        assert_eq!(heard_label(&g, &m, &[0, 9, 7, 7, 4], 0, 0, &mut votes), 9);
        let g = graph(5, &[(0, 1), (0, 2), (0, 3)], None);
        assert_eq!(heard_label(&g, &m, &[0, 9, 7, 7, 4], 0, 0, &mut votes), 7);
        // Unweighted, three labels tie: the second number of the node's stream picks one.
        for seed in 0..20 {
            let mut rng = node_stream(seed, 0, 0);
            rng.next_u64();
            assert_eq!(heard_label(&g, &m, &[0, 1, 2, 3, 4], 0, seed, &mut votes), [1, 2, 3][rng.below(3)]);
        }
    }

    #[test]
    fn a_node_speaks_from_its_own_stream() {
        let mut m = LabelMemory::new(3);
        m.remember(&[1, 0, 0]);
        m.remember(&[2, 0, 1]);
        for seed in 0..20 {
            for v in 0..3 {
                assert_eq!(spoken_label(&m, v, seed), m.speak(v, &mut node_stream(seed, 2, v)));
            }
        }
    }

    #[test]
    fn the_same_on_any_number_of_threads() {
        let mut rng = SplitMix64::new(0x5117);
        let n = 30_000;
        let edges: Vec<(usize, usize)> = (0..90_000)
            .map(|k| {
                let a = rng.below(n);
                let b = if k % 10 == 0 { rng.below(n) } else { a / 15 * 15 + rng.below(15) };
                (a, b)
            })
            .collect();
        let g = graph(n, &edges, None);
        let settings = SllpaSettings { max_iterations: 8, ..SllpaSettings::default() };
        let ok = || Ok(());
        let want = sllpa(&CpuKernels::with_threads(1), &g, &settings, &ok).unwrap();
        assert!(want.iter().filter(|l| l.len() > 1).count() > 100, "some nodes overlap");
        for threads in [2, 3, 8] {
            assert!(sllpa(&CpuKernels::with_threads(threads), &g, &settings, &ok).unwrap() == want, "{threads} threads");
        }
        let other = SllpaSettings { random_seed: 1, ..settings.clone() };
        assert!(sllpa(&CpuKernels::with_threads(1), &g, &other, &ok).unwrap() != want, "another seed");
    }

    #[test]
    fn interrupts_end_the_run() {
        let g = graph(3, &[(0, 1), (1, 2)], None);
        let calls = std::cell::Cell::new(0);
        let stop = || {
            calls.set(calls.get() + 1);
            if calls.get() == 2 { Err(crate::Error::Unsupported("stop".into())) } else { Ok(()) }
        };
        assert!(sllpa(&CpuKernels::new(), &g, &SllpaSettings::default(), &stop).is_err());
        assert_eq!(calls.get(), 2);
    }
}
