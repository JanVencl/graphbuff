//! Leiden community detection over an [`UndirectedGraph`] (Traag, Waltman and van Eck,
//! 2019).
//!
//! * [`leiden()`]: the levels. Each runs Louvain's local moving
//!   ([`Kernels::louvain_local_moving`]), splits its communities by refinement
//!   ([`Kernels::leiden_refinement`]), and collapses the refined communities into the nodes
//!   of the next level's graph ([`Kernels::aggregate_communities`]).
//! * [`LeidenSettings`]: Louvain's settings, the refinement's randomness `theta` and the
//!   random seed.
//! * Every refined community is connected, so every result community is too.
//! * Every step runs in a fixed order and draws from [`SplitMix64`], so results are the
//!   same on every run with the same seed and on any number of threads.

use crate::louvain::{Levels, gain_factor, join_gain, levels, modularity};
use crate::rng::SplitMix64;
use crate::{CpuKernels, Kernels, LouvainSettings, Result, UndirectedGraph};

/// The settings of [`leiden()`].
#[derive(Clone, Debug, PartialEq)]
pub struct LeidenSettings {
    /// Resolution, tolerance and the pass and level limits, as for Louvain.
    pub louvain: LouvainSettings,
    /// The refinement's randomness, above 0: a merge of gain `g` (in weight units) is drawn
    /// with probability ∝ `exp(g / theta)`. Smaller is closer to always taking the largest
    /// gain.
    pub theta: f64,
    /// Level `l`'s refinement draws from `SplitMix64::new(random_seed + l)`.
    pub random_seed: u64,
}

impl Default for LeidenSettings {
    /// Neo4j GDS's defaults (Louvain's, `theta` 0.01), with seed 0.
    fn default() -> Self {
        LeidenSettings { louvain: LouvainSettings::default(), theta: 0.01, random_seed: 0 }
    }
}

/// What one level's refinement did.
#[derive(Clone, Debug, PartialEq)]
pub struct Refinement {
    /// Per node, a node index standing for its refined community.
    pub refined: Vec<u32>,
    /// Nodes that joined another refined community.
    pub merges: usize,
    /// The modularity of the refined communities, at the settings' resolution: the sum of
    /// [`CommunityWeights::modularity_at`](crate::CommunityWeights::modularity_at), by
    /// ascending community.
    pub modularity: f64,
}

/// Leiden communities of `graph`, starting from `start` (per node, a node index that
/// stands for its community), on `kernels`. `interrupt` is called between kernel calls and
/// between passes; its error ends the run.
///
/// * A level runs [`Kernels::louvain_local_moving`] from its start, then
///   [`Kernels::leiden_refinement`] of the result with seed `random_seed + level`. The
///   level's communities are the refined ones.
/// * A level whose refinement leaves every node of its graph alone changes nothing: the
///   run stops, and the level is kept only if it is the first.
/// * Otherwise the refined communities become the nodes of the next level's graph
///   ([`Kernels::aggregate_communities`]), up to `max_levels` levels. The next level
///   starts with the refined communities of one local moving community together.
///
/// Panics if `start` does not hold one node index per node.
pub fn leiden(
    kernels: &dyn Kernels,
    graph: &UndirectedGraph,
    start: &[u32],
    settings: &LeidenSettings,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Levels> {
    let refine = |g: &UndirectedGraph, community: &[u32], level: u32| {
        let seed = settings.random_seed.wrapping_add(u64::from(level));
        let r = kernels.leiden_refinement(g, community, settings, seed);
        Ok((r.refined, r.modularity))
    };
    levels(kernels, graph, start, &settings.louvain, Some(&refine), interrupt)
}

/// A uniform draw in [0, 1) from the top 53 bits of the next number.
fn uniform(rng: &mut SplitMix64) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Whether a part of a community is well connected to the rest: its weight to the rest
/// `ext` is at least `gamma * total * (whole - total) / 2m`, with `total` the strengths of
/// its nodes and `whole` those of the community's.
fn well_connected(ext: f64, total: f64, whole: f64, gamma: f64, m: f64) -> bool {
    ext >= gain_factor(gamma, total, m) * (whole - total)
}

/// The CPU implementation of [`Kernels::leiden_refinement`], on the calling thread (rows
/// of the final modularity on `cpu`'s threads).
pub(crate) fn refinement(
    cpu: &CpuKernels,
    graph: &UndirectedGraph,
    community: &[u32],
    settings: &LeidenSettings,
    seed: u64,
) -> Refinement {
    let n = graph.node_count();
    assert_eq!(community.len(), n, "one community entry per node");
    assert!(community.iter().all(|&c| (c as usize) < n), "communities are node indexes");
    let (gamma, theta) = (settings.louvain.gamma, settings.theta);
    let m = graph.total_weight();
    let mut refined: Vec<u32> = (0..n as u32).collect();
    let mut merges = 0;
    if m > 0.0 {
        // Per community, its nodes' strengths, added by node index.
        let mut whole = vec![0.0; n];
        for (i, &c) in community.iter().enumerate() {
            whole[c as usize] += graph.strength(i as u32);
        }
        // Per refined community: its nodes' strengths, its weight to the rest of its
        // community, and its size. At the start each node is one, its weight to the rest
        // added in neighbour order.
        let mut total: Vec<f64> = (0..n as u32).map(|i| graph.strength(i)).collect();
        let mut ext: Vec<f64> = (0..n as u32)
            .map(|i| {
                let c = community[i as usize];
                let row = graph.neighbors(i).iter().zip(graph.weights(i));
                row.filter(|&(&v, &w)| v != i && w > 0.0 && community[v as usize] == c).fold(0.0, |s, (_, &w)| s + w)
            })
            .collect();
        let mut size = vec![1u32; n];
        let mut rng = SplitMix64::new(seed);
        // Per refined community, the node's weight to it; the ones reached; and the
        // candidates (gain, refined community).
        let mut weight_to = vec![0.0; n];
        let mut reached: Vec<u32> = Vec::new();
        let mut candidates: Vec<(f64, u32)> = Vec::new();
        for i in 0..n as u32 {
            let c = community[i as usize];
            let (k, s) = (graph.strength(i), whole[c as usize]);
            if size[i as usize] != 1 || refined[i as usize] != i || !well_connected(ext[i as usize], k, s, gamma, m) {
                continue;
            }
            for (&v, &w) in graph.neighbors(i).iter().zip(graph.weights(i)) {
                if v != i && w > 0.0 && community[v as usize] == c {
                    let r = refined[v as usize];
                    // Weights are positive: a sum of 0 is a refined community not yet reached.
                    if weight_to[r as usize] == 0.0 {
                        reached.push(r);
                    }
                    weight_to[r as usize] += w;
                }
            }
            reached.sort_unstable();
            let factor = gain_factor(gamma, k, m);
            for &r in &reached {
                let gain = join_gain(weight_to[r as usize], total[r as usize], factor);
                if gain >= 0.0 && well_connected(ext[r as usize], total[r as usize], s, gamma, m) {
                    candidates.push((gain, r));
                }
            }
            if !candidates.is_empty() {
                // Staying alone gains 0. Weights relative to the largest gain, added in
                // order: staying, then the candidates by refined community.
                let top = candidates.iter().fold(0.0, |t: f64, &(g, _)| t.max(g));
                let stay = (-top / theta).exp();
                let sum = candidates.iter().fold(stay, |t, &(g, _)| t + ((g - top) / theta).exp());
                let x = uniform(&mut rng) * sum;
                let mut acc = stay;
                let mut chosen = None;
                if x >= acc {
                    // The last candidate if rounding leaves x past the sum.
                    chosen = candidates.last().map(|&(_, r)| r);
                    for &(g, r) in &candidates {
                        acc += ((g - top) / theta).exp();
                        if x < acc {
                            chosen = Some(r);
                            break;
                        }
                    }
                }
                if let Some(r) = chosen {
                    let r = r as usize;
                    ext[r] += ext[i as usize] - 2.0 * weight_to[r];
                    total[r] += k;
                    size[r] += 1;
                    size[i as usize] = 0;
                    refined[i as usize] = r as u32;
                    merges += 1;
                }
            }
            for &r in &reached {
                weight_to[r as usize] = 0.0;
            }
            reached.clear();
            candidates.clear();
        }
    }
    let modularity = modularity(cpu, graph, &refined, settings.louvain.gamma);
    Refinement { refined, merges, modularity }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::{Csr, Error, GraphStore, MemoryGraph, RelWeights, Value, dense_communities, louvain};
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    /// The weighted view of `nodes` nodes and `rels` (start, end, weight).
    fn view(nodes: usize, rels: &[(usize, usize, f64)]) -> UndirectedGraph {
        let mut g = MemoryGraph::new();
        let ids: Vec<_> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        for &(a, b, w) in rels {
            g.create_relationship(ids[a], ids[b], "R", BTreeMap::from([("w".to_string(), Value::Float(w))])).unwrap();
        }
        let csr = Csr::build(&g).unwrap();
        let types = csr.type_ids(&[]);
        let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
        UndirectedGraph::build(&csr, &types, Some(&weights), &CpuKernels::new())
    }

    /// `rels` relationships among `nodes` nodes, mostly within blocks of 8, some
    /// self-loops, weights fractional.
    fn random(rng: &mut SplitMix64, nodes: usize, rels: usize) -> UndirectedGraph {
        let rels: Vec<(usize, usize, f64)> = (0..rels)
            .map(|k| {
                let a = rng.below(nodes);
                let b = match k % 10 {
                    0 => a,
                    1 | 2 => rng.below(nodes),
                    _ => (a / 8 * 8 + rng.below(8)).min(nodes - 1),
                };
                (a, b, rng.below(5) as f64 / 3.0 + 0.1)
            })
            .collect();
        view(nodes, &rels)
    }

    fn no_interrupt() -> Result<()> {
        Ok(())
    }

    /// Whether every community of `community` is connected in `g` over entries of weight
    /// above 0.
    fn connected(g: &UndirectedGraph, community: &[u32]) -> bool {
        let n = g.node_count();
        let mut seen = vec![false; n];
        let mut starts = BTreeSet::new();
        for i in 0..n {
            if seen[i] {
                continue;
            }
            if !starts.insert(community[i]) {
                return false;
            }
            seen[i] = true;
            let mut queue = VecDeque::from([i as u32]);
            while let Some(u) = queue.pop_front() {
                for (&v, &w) in g.neighbors(u).iter().zip(g.weights(u)) {
                    if w > 0.0 && !seen[v as usize] && community[v as usize] == community[u as usize] {
                        seen[v as usize] = true;
                        queue.push_back(v);
                    }
                }
            }
        }
        true
    }

    /// Refined communities lie inside the local moving ones, are connected, and keep
    /// their nodes; the result's modularity is that of the refined communities.
    #[test]
    fn refinement_splits_into_connected_parts() {
        let mut rng = SplitMix64::new(0x1E1D);
        let cpu = CpuKernels::new();
        for (nodes, rels) in [(1, 1), (12, 30), (90, 260), (600, 1400)] {
            let g = random(&mut rng, nodes, rels);
            let mut community: Vec<u32> = (0..nodes as u32).collect();
            cpu.louvain_local_moving(
                &g,
                &crate::louvain::move_classes(&CpuKernels::new(), &g),
                &mut community,
                &LouvainSettings::default(),
                &no_interrupt,
            )
            .unwrap();
            // Also a start that joins unconnected nodes: refinement splits them.
            let blocks: Vec<u32> = (0..nodes as u32).map(|i| i / 50 * 50).collect();
            for part in [community, blocks] {
                for seed in 0..4 {
                    let s = LeidenSettings::default();
                    let r = cpu.leiden_refinement(&g, &part, &s, seed);
                    for i in 0..nodes {
                        assert_eq!(part[r.refined[i] as usize], part[i], "{nodes}: inside its community");
                    }
                    assert!(connected(&g, &r.refined), "{nodes}, seed {seed}");
                    let moved = r.refined.iter().enumerate().filter(|&(i, &c)| c as usize != i).count();
                    assert_eq!(moved, r.merges);
                    assert_eq!(r.modularity, modularity(&cpu, &g, &r.refined, 1.0));
                }
            }
        }
    }

    /// Node 0 is tied to 1 by weight 2 and to 2 by weight 1, inside one community with 1
    /// and 2 tied by 0.5. A tiny theta always joins 1, a large one either; nothing joins
    /// when every gain is below 0.
    #[test]
    fn theta_sets_the_randomness() {
        let cpu = CpuKernels::new();
        let g = view(3, &[(0, 1, 2.0), (0, 2, 1.0), (1, 2, 0.5)]);
        let together = [0, 0, 0];
        let joined = |theta: f64| -> BTreeSet<u32> {
            let s = LeidenSettings { theta, ..LeidenSettings::default() };
            (0..64).map(|seed| cpu.leiden_refinement(&g, &together, &s, seed).refined[0]).collect()
        };
        assert_eq!(joined(1e-9), BTreeSet::from([1]));
        assert_eq!(joined(1e9), BTreeSet::from([0, 1, 2]));
        // At gamma 50 node 0 is not well connected, nor are 1 and 2: nothing merges.
        let s = LeidenSettings {
            louvain: LouvainSettings { gamma: 50.0, ..LouvainSettings::default() },
            ..Default::default()
        };
        assert_eq!(cpu.leiden_refinement(&g, &together, &s, 0).merges, 0);
    }

    /// Every gain is 0 (no relationships): nothing merges. Without weight, modularity 0.
    #[test]
    fn refinement_of_nodes_without_weight() {
        let cpu = CpuKernels::new();
        let g = view(3, &[(0, 1, 0.0), (2, 2, 1.0)]);
        let r = cpu.leiden_refinement(&g, &[0, 0, 0], &LeidenSettings::default(), 0);
        assert_eq!((r.refined, r.merges), (vec![0, 1, 2], 0));
        let g = view(2, &[]);
        let r = cpu.leiden_refinement(&g, &[0, 0], &LeidenSettings::default(), 0);
        assert_eq!((r.refined, r.modularity), (vec![0, 1], 0.0));
    }

    /// Nodes 3 and 4, tied by weight 2, start in one community (m = 4, strength 2 each):
    /// at gamma 4 joining gains 2 - 2 * (4 * 2 / 8) = 0, and each is just well connected
    /// (2 >= 1 * (4 - 2)), so staying alone stays possible. Over seeds, 3 joins 4, 4 joins
    /// 3, or both stay alone.
    #[test]
    fn staying_alone_is_possible_when_every_gain_is_zero() {
        let cpu = CpuKernels::new();
        let g = view(5, &[(0, 2, 1.0), (2, 1, 1.0), (3, 4, 1.0), (3, 4, 1.0)]);
        let s = LeidenSettings {
            louvain: LouvainSettings { gamma: 4.0, ..LouvainSettings::default() },
            ..Default::default()
        };
        let outcomes: BTreeSet<(u32, u32)> = (0..200)
            .map(|seed| {
                let r = cpu.leiden_refinement(&g, &[0, 0, 0, 3, 3], &s, seed).refined;
                (r[3], r[4])
            })
            .collect();
        assert_eq!(outcomes, BTreeSet::from([(3, 3), (3, 4), (4, 4)]));
        // At gamma 1 joining gains 1.5: they always join.
        let s = LeidenSettings::default();
        let pairs: BTreeSet<u32> =
            (0..200).map(|seed| cpu.leiden_refinement(&g, &[0, 0, 0, 3, 3], &s, seed).refined[3]).collect();
        assert_eq!(pairs, BTreeSet::from([4]));
    }

    /// Levels join whole refined communities of the level before, end connected, and
    /// gain modularity; the same seed gives the same result; an interruption ends the run.
    #[test]
    fn levels_are_connected() {
        let mut rng = SplitMix64::new(0x1E7D);
        let cpu = CpuKernels::new();
        let g = random(&mut rng, 600, 1400);
        let start: Vec<u32> = (0..600).collect();
        let r = leiden(&cpu, &g, &start, &LeidenSettings::default(), &no_interrupt).unwrap();
        assert!(r.levels.len() > 1 && r.levels.len() == r.modularities.len());
        for l in 0..r.levels.len() {
            assert!(connected(&g, &r.levels[l]), "level {l}");
            if l > 0 {
                let mut joined: BTreeMap<u32, u32> = BTreeMap::new();
                for i in 0..600 {
                    assert_eq!(*joined.entry(r.levels[l - 1][i]).or_insert(r.levels[l][i]), r.levels[l][i]);
                }
            }
            assert!((r.modularities[l] - modularity(&cpu, &g, &r.levels[l], 1.0)).abs() < 1e-12);
        }
        let lv = louvain(&cpu, &g, &start, &LouvainSettings::default(), &no_interrupt).unwrap();
        assert!(r.modularity() > lv.modularity() - 0.02, "Leiden {} Louvain {}", r.modularity(), lv.modularity());
        assert_eq!(r, leiden(&cpu, &g, &start, &LeidenSettings::default(), &no_interrupt).unwrap());
        for seed in 1..4 {
            let s = LeidenSettings { random_seed: seed, ..LeidenSettings::default() };
            let other = leiden(&cpu, &g, &start, &s, &no_interrupt).unwrap();
            assert!(connected(&g, other.communities()));
        }
        // Seeded starts that join unconnected nodes end split.
        let blocks: Vec<u32> = (0..600).map(|i| i / 100 * 100).collect();
        let r = leiden(&cpu, &g, &blocks, &LeidenSettings::default(), &no_interrupt).unwrap();
        assert!(r.levels.iter().all(|l| connected(&g, l)));
        let mut c = r.communities().to_vec();
        assert_eq!(dense_communities(&mut c), r.communities().iter().collect::<BTreeSet<_>>().len());
        // A run that merges nothing keeps its first level.
        let alone = view(3, &[(0, 0, 1.0)]);
        let r = leiden(&cpu, &alone, &[0, 0, 0], &LeidenSettings::default(), &no_interrupt).unwrap();
        assert_eq!(r.levels, [vec![0, 1, 2]]);
        let r = leiden(&cpu, &view(0, &[]), &[], &LeidenSettings::default(), &no_interrupt).unwrap();
        assert_eq!((r.levels.len(), r.communities(), r.modularity()), (1, &[][..], 0.0));
        // Interrupted after the first local moving.
        let calls = std::cell::Cell::new(0);
        let stop = || {
            calls.set(calls.get() + 1);
            if calls.get() > 1 { Err(Error::Timeout("stopped".into())) } else { Ok(()) }
        };
        assert!(matches!(leiden(&cpu, &g, &start, &LeidenSettings::default(), &stop), Err(Error::Timeout(_))));
    }
}
