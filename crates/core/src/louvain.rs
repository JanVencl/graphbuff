//! Louvain community detection over an [`UndirectedGraph`].
//!
//! * [`louvain`]: the levels. Each moves nodes between communities by colour class
//!   ([`move_classes`], [`Kernels::louvain_local_moving`]), then collapses the communities
//!   into the nodes of the next level's graph ([`Kernels::aggregate_communities`]).
//! * [`local_moving_with`]: local moving, shared by the backends; [`propose`] makes a
//!   class's [`Proposal`]s on the CPU.
//! * [`LouvainSettings`]: resolution, tolerance and the pass and level limits.
//! * [`Levels`]: the communities and modularity of each level.
//! * [`dense_communities`]: renumbers communities 0, 1, 2, … in order of their first node.
//! * Every step runs in a fixed order, so results are the same on every run and on any
//!   number of threads.

use crate::{CommunityWeights, CpuKernels, Kernels, Result, UndirectedGraph, color_classes};

/// The settings of [`louvain`].
#[derive(Clone, Debug, PartialEq)]
pub struct LouvainSettings {
    /// The resolution: above 0; higher gives more, smaller communities.
    pub gamma: f64,
    /// A pass gaining less modularity than this ends the level's local moving.
    pub tolerance: f64,
    /// Local moving passes per level, at least 1.
    pub max_iterations: u32,
    /// Levels, at least 1.
    pub max_levels: u32,
}

impl Default for LouvainSettings {
    /// Neo4j GDS's defaults: resolution 1, tolerance 0.0001, 10 passes, 10 levels.
    fn default() -> Self {
        LouvainSettings { gamma: 1.0, tolerance: 0.0001, max_iterations: 10, max_levels: 10 }
    }
}

/// What one level's local moving did.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalMoving {
    /// Passes run.
    pub passes: u32,
    /// Moves made, over all passes.
    pub moves: usize,
    /// The modularity the moves gained, at the settings' resolution.
    pub gain: f64,
    /// The modularity of the communities at the end, at the settings' resolution: the sum
    /// of [`CommunityWeights::modularity_at`], by ascending community.
    pub modularity: f64,
}

/// The result of [`louvain`] and [`leiden`](crate::leiden()).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Levels {
    /// Per level, per node of the input graph: its community, 0, 1, 2, … in the order of
    /// each community's smallest node index. The last level is the result.
    pub levels: Vec<Vec<u32>>,
    /// Per level, the modularity of its communities at the settings' resolution.
    pub modularities: Vec<f64>,
    /// Whether the run stopped at a level that merged nothing, rather than at
    /// `max_levels`.
    pub converged: bool,
}

impl Levels {
    /// The communities of the last level.
    pub fn communities(&self) -> &[u32] {
        self.levels.last().map_or(&[], Vec::as_slice)
    }

    /// The modularity of the last level; 0 for an empty graph.
    pub fn modularity(&self) -> f64 {
        self.modularities.last().copied().unwrap_or(0.0)
    }
}

/// Louvain communities of `graph`, starting from `start` (per node, a node index that
/// stands for its community), on `kernels`. `interrupt` is called between kernel calls and
/// between passes; its error ends the run.
///
/// * A level runs [`Kernels::louvain_local_moving`] over its [`move_classes`], then
///   renumbers the communities with
///   [`dense_communities`]. The first level starts from `start`, later ones with every
///   node of the aggregated graph alone.
/// * A level that leaves every node of its graph alone changes nothing: the run stops, and
///   the level is kept only if it is the first.
/// * Otherwise its communities become the nodes of the next level's graph
///   ([`Kernels::aggregate_communities`]), up to `max_levels` levels.
///
/// Panics if `start` does not hold one node index per node.
pub fn louvain(
    kernels: &dyn Kernels,
    graph: &UndirectedGraph,
    start: &[u32],
    settings: &LouvainSettings,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Levels> {
    levels(kernels, graph, start, settings, None, interrupt)
}

/// A level's split of its local moving communities, for [`levels`]: called with the
/// level's graph, its communities after local moving and the level's number, it returns
/// the level's communities (per node, a node index standing for its community, each
/// inside one local moving community) and their modularity.
pub(crate) type Refine<'a> = &'a dyn Fn(&UndirectedGraph, &[u32], u32) -> Result<(Vec<u32>, f64)>;

/// The levels of [`louvain`], or of [`leiden`](crate::leiden()) with `refine`.
///
/// * A level runs [`Kernels::louvain_local_moving`] over its [`move_classes`] from its
///   start. Its communities are
///   those of local moving, or with `refine` those `refine` returns.
/// * A level whose communities leave every node of its graph alone changes nothing: the
///   run stops, and the level is kept only if it is the first.
/// * Otherwise its communities become the nodes of the next level's graph
///   ([`Kernels::aggregate_communities`]), up to `max_levels` levels. The next level
///   starts with the nodes of one local moving community together.
pub(crate) fn levels(
    kernels: &dyn Kernels,
    graph: &UndirectedGraph,
    start: &[u32],
    settings: &LouvainSettings,
    refine: Option<Refine<'_>>,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Levels> {
    let n = graph.node_count();
    assert_eq!(start.len(), n, "one start community per node");
    assert!(start.iter().all(|&c| (c as usize) < n), "start communities are node indexes");
    // Per node of `graph`, its node in the current level's graph.
    let mut node: Vec<u32> = (0..n as u32).collect();
    let mut aggregated: Option<UndirectedGraph> = None;
    let mut next_start = start.to_vec();
    let mut out = Levels::default();
    for level in 0..settings.max_levels.max(1) {
        let g = aggregated.as_ref().unwrap_or(graph);
        let mut community = std::mem::take(&mut next_start);
        let classes = move_classes(kernels, g);
        interrupt()?;
        let moved = kernels.louvain_local_moving(g, &classes, &mut community, settings, interrupt)?;
        interrupt()?;
        let (mut part, modularity) = match refine {
            None => (community.clone(), moved.modularity),
            Some(refine) => {
                let r = refine(g, &community, level)?;
                interrupt()?;
                r
            }
        };
        let count = dense_communities(&mut part);
        let merged = count < g.node_count();
        if level == 0 || merged {
            for x in &mut node {
                *x = part[*x as usize];
            }
            out.levels.push(node.clone());
            out.modularities.push(modularity);
        }
        if !merged || level + 1 >= settings.max_levels {
            out.converged = !merged;
            break;
        }
        // Per node of the next graph, the first of them in its local moving community.
        let mut first = vec![u32::MAX; g.node_count()];
        next_start = vec![0; count];
        for (&c, &p) in part.iter().zip(&community) {
            let f = &mut first[p as usize];
            if *f == u32::MAX {
                *f = c;
            }
            next_start[c as usize] = *f;
        }
        let next = kernels.aggregate_communities(g, &part);
        aggregated = Some(next);
        interrupt()?;
    }
    Ok(out)
}

/// The classes a level of [`louvain`] and [`leiden`](crate::leiden()) moves its nodes by:
/// the [`color_classes`] of `graph`'s [`Kernels::k1_coloring`] with seed 0.
pub fn move_classes(kernels: &dyn Kernels, graph: &UndirectedGraph) -> Vec<Vec<u32>> {
    color_classes(&kernels.k1_coloring(graph, 0))
}

/// Renumbers `community` (per node, a node index standing for its community) 0, 1, 2, …
/// in the order of each community's first node. Returns the number of communities.
pub fn dense_communities(community: &mut [u32]) -> usize {
    let mut id = vec![u32::MAX; community.len()];
    let mut count = 0;
    for c in community.iter_mut() {
        let slot = &mut id[*c as usize];
        if *slot == u32::MAX {
            *slot = count;
            count += 1;
        }
        *c = *slot;
    }
    count as usize
}

/// The gain, in weight units, of adding a node to a community, at a node's `factor`
/// (resolution × its strength / 2m, from [`gain_factor`]): its weight to the community's
/// nodes, less the community's total strength without it times `factor`. Two such gains
/// differ by m times the change in modularity between the two choices.
pub fn join_gain(weight_to: f64, total: f64, factor: f64) -> f64 {
    weight_to - total * factor
}

/// A node's factor for [`join_gain`]: `gamma` × its strength `k` / 2m.
pub fn gain_factor(gamma: f64, k: f64, m: f64) -> f64 {
    gamma * k / (2.0 * m)
}

/// A node's choice in a colour class of [`Kernels::louvain_local_moving`]: the community
/// it would join, from the state before the class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Proposal {
    /// The node.
    pub node: u32,
    /// The community it would join.
    pub to: u32,
    /// Its weight to `to`, added in neighbour order.
    pub weight_to: f64,
    /// Its weight to its own community without itself, added in neighbour order.
    pub weight_own: f64,
}

/// The [`Proposal`]s of `nodes` (none of them neighbours of another), from `community`
/// and the community `totals`, in the order of `nodes`, on `cpu`'s threads. `m` is the
/// graph's total weight, above 0.
///
/// A node proposes the other community it has weight to (self-loop and entries of weight 0
/// aside) of the largest [`join_gain`], on a tie the smallest, if that gain is above the
/// gain of staying.
pub fn propose(
    cpu: &CpuKernels,
    graph: &UndirectedGraph,
    nodes: &[u32],
    community: &[u32],
    totals: &[f64],
    gamma: f64,
) -> Vec<Proposal> {
    let m = graph.total_weight();
    let parts = cpu.split_by_work(
        nodes.len(),
        |p| graph.neighbors(nodes[p]).len(),
        |r| {
            // Per neighbour with weight: (its community, the weight). Sorted stably, each
            // community's weights stay in neighbour order.
            let mut row: Vec<(u32, f64)> = Vec::new();
            let mut out = Vec::new();
            for &i in &nodes[r] {
                row.clear();
                for (&v, &w) in graph.neighbors(i).iter().zip(graph.weights(i)) {
                    if v != i && w > 0.0 {
                        row.push((community[v as usize], w));
                    }
                }
                row.sort_by_key(|&(c, _)| c);
                let own = community[i as usize];
                let k = graph.strength(i);
                let factor = gain_factor(gamma, k, m);
                let mut weight_own = 0.0;
                // The best other community: (gain, community, weight); on a tie the smallest.
                let mut best: Option<(f64, u32, f64)> = None;
                for run in row.chunk_by(|a, b| a.0 == b.0) {
                    let (c, w) = (run[0].0, run.iter().fold(0.0, |s, &(_, w)| s + w));
                    if c == own {
                        weight_own = w;
                    } else {
                        let gain = join_gain(w, totals[c as usize], factor);
                        if best.is_none_or(|(g, ..)| gain > g) {
                            best = Some((gain, c, w));
                        }
                    }
                }
                if let Some((gain, to, weight_to)) = best
                    && gain > join_gain(weight_own, totals[own as usize] - k, factor)
                {
                    out.push(Proposal { node: i, to, weight_to, weight_own });
                }
            }
            out
        },
    );
    parts.into_iter().flatten().collect()
}

/// A class's [`Proposal`]s for [`local_moving_with`], in node order: called with the
/// class's index and nodes, the communities and community totals before it, and the nodes
/// that moved in the class before; `None` leaves them to [`propose`].
pub type Decide<'a> = &'a mut dyn FnMut(usize, &[u32], &[u32], &[f64], &[u32]) -> Option<Vec<Proposal>>;

/// The CPU implementation of [`Kernels::louvain_local_moving`] (proposals on `cpu`'s
/// threads, moves on the calling thread), with each class's proposals from `decide` where
/// it gives them. Backends share it, so that moves, totals and gains are the same.
pub fn local_moving_with(
    cpu: &CpuKernels,
    graph: &UndirectedGraph,
    classes: &[Vec<u32>],
    community: &mut [u32],
    settings: &LouvainSettings,
    interrupt: &dyn Fn() -> Result<()>,
    decide: Decide<'_>,
) -> Result<LocalMoving> {
    let n = graph.node_count();
    assert_eq!(community.len(), n, "one community entry per node");
    assert!(community.iter().all(|&c| (c as usize) < n), "communities are node indexes");
    assert!(classes.iter().flatten().all(|&v| (v as usize) < n), "classes hold node indexes");
    let m = graph.total_weight();
    let mut out = LocalMoving { passes: 0, moves: 0, gain: 0.0, modularity: 0.0 };
    if m > 0.0 {
        // Per community, the strengths of its nodes, added by node index, then updated move
        // by move.
        let mut totals = vec![0.0; n];
        for (i, &c) in community.iter().enumerate() {
            totals[c as usize] += graph.strength(i as u32);
        }
        let mut moved: Vec<u32> = Vec::new();
        for pass in 0..settings.max_iterations.max(1) {
            if pass > 0 {
                interrupt()?;
            }
            let (mut moves, mut gained) = (0, 0.0);
            for (c, class) in classes.iter().enumerate() {
                let proposals = decide(c, class, community, &totals, &moved)
                    .unwrap_or_else(|| propose(cpu, graph, class, community, &totals, settings.gamma));
                moved.clear();
                // In node order, each against the totals the class's earlier moves left.
                for p in proposals {
                    let (i, to) = (p.node, p.to);
                    let own = community[i as usize];
                    let k = graph.strength(i);
                    let factor = gain_factor(settings.gamma, k, m);
                    let gain = join_gain(p.weight_to, totals[to as usize], factor);
                    let stay = join_gain(p.weight_own, totals[own as usize] - k, factor);
                    if gain > stay {
                        totals[own as usize] -= k;
                        totals[to as usize] += k;
                        community[i as usize] = to;
                        moved.push(i);
                        moves += 1;
                        gained += gain - stay;
                    }
                }
            }
            let gain = gained / m;
            out.passes += 1;
            out.moves += moves;
            out.gain += gain;
            if moves == 0 || gain < settings.tolerance {
                break;
            }
        }
    }
    out.modularity = modularity(cpu, graph, community, settings.gamma);
    Ok(out)
}

/// The modularity of `community` (per node, a number standing for its community) on
/// `graph` at resolution `gamma`: the sum of [`CommunityWeights::modularity_at`], by
/// ascending community.
pub(crate) fn modularity(cpu: &CpuKernels, graph: &UndirectedGraph, community: &[u32], gamma: f64) -> f64 {
    let ids: Vec<Option<u64>> = community.iter().map(|&c| Some(u64::from(c))).collect();
    CommunityWeights::build(graph, &ids, cpu).modularity_at(gamma).iter().fold(0.0, |s, q| s + q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::{Csr, Error, GraphStore, MemoryGraph, RelWeights, Value};
    use std::collections::BTreeMap;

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

    /// `rels` relationships among `nodes` nodes, mostly within blocks of 8, with
    /// self-loops; weights whole (with `whole`) or fractional.
    fn random(rng: &mut SplitMix64, nodes: usize, rels: usize, whole: bool) -> UndirectedGraph {
        let below = |rng: &mut SplitMix64, n: usize| (rng.next_u64() % n as u64) as usize;
        let rels: Vec<(usize, usize, f64)> = (0..rels)
            .map(|k| {
                let a = below(rng, nodes);
                let b = match k % 10 {
                    0 => a,
                    1 => below(rng, nodes),
                    _ => (a / 8 * 8 + below(rng, 8)).min(nodes - 1),
                };
                let w = below(rng, 5) as f64;
                (a, b, if whole { w } else { w / 3.0 + 0.1 })
            })
            .collect();
        view(nodes, &rels)
    }

    /// The modularity of `community` on `graph` at resolution `gamma`.
    fn modularity(graph: &UndirectedGraph, community: &[u32], gamma: f64) -> f64 {
        let ids: Vec<Option<u64>> = community.iter().map(|&c| Some(u64::from(c))).collect();
        CommunityWeights::build(graph, &ids, &CpuKernels::new()).modularity_at(gamma).iter().sum()
    }

    fn no_interrupt() -> Result<()> {
        Ok(())
    }

    #[test]
    fn dense_communities_number_by_first_node() {
        let mut c = vec![4, 4, 0, 7, 0, 2, 7, 2];
        assert_eq!(dense_communities(&mut c), 4);
        assert_eq!(c, [0, 0, 1, 2, 1, 3, 2, 3]);
        assert_eq!(dense_communities(&mut []), 0);
    }

    /// Local moving's gain is the change in modularity, and it ends at a local optimum: no
    /// single move to a community with weight gains modularity.
    #[test]
    fn local_moving_gains_modularity_up_to_a_local_optimum() {
        let mut rng = SplitMix64::new(0x10CA1);
        let cpu = CpuKernels::new();
        for (nodes, rels, whole) in [(1, 2, true), (12, 30, true), (60, 200, false), (90, 260, true)] {
            let g = random(&mut rng, nodes, rels, whole);
            for gamma in [1.0, 0.4, 2.5] {
                let what = format!("{nodes} nodes, gamma {gamma}");
                let settings = LouvainSettings { gamma, tolerance: 0.0, max_iterations: 1000, max_levels: 1 };
                let mut community: Vec<u32> = (0..nodes as u32).collect();
                let before = modularity(&g, &community, gamma);
                let moved = cpu
                    .louvain_local_moving(
                        &g,
                        &crate::louvain::move_classes(&CpuKernels::new(), &g),
                        &mut community,
                        &settings,
                        &no_interrupt,
                    )
                    .unwrap();
                let after = modularity(&g, &community, gamma);
                assert_eq!(moved.modularity, after, "{what}");
                assert!(
                    (moved.gain - (after - before)).abs() < 1e-12,
                    "{what}: gain {} vs {}",
                    moved.gain,
                    after - before
                );
                assert!(moved.passes < 1000 && (moved.moves > 0) == (nodes > 1), "{what}: {moved:?}");
                for i in 0..nodes as u32 {
                    for &v in g.neighbors(i) {
                        let mut other = community.clone();
                        other[i as usize] = community[v as usize];
                        let q = modularity(&g, &other, gamma);
                        assert!(q <= after + 1e-12, "{what}: moving {i} to {v}'s community gains {}", q - after);
                    }
                }
            }
        }
    }

    /// One pass from singletons over a star: the centre goes to the smallest of its equal
    /// leaves, and later passes stop when nothing moves.
    #[test]
    fn local_moving_breaks_ties_by_the_smallest_community() {
        let g = view(4, &[(0, 3, 1.0), (0, 2, 1.0), (0, 1, 1.0)]);
        let one = LouvainSettings { max_iterations: 1, ..LouvainSettings::default() };
        let mut c = vec![0, 1, 2, 3];
        let moved = CpuKernels::new()
            .louvain_local_moving(
                &g,
                &crate::louvain::move_classes(&CpuKernels::new(), &g),
                &mut c,
                &one,
                &no_interrupt,
            )
            .unwrap();
        assert_eq!((c[0], moved.passes), (1, 1));
        // 0 and 3 start together and stay so.
        let mut c = vec![0, 1, 2, 0];
        let moved = CpuKernels::new()
            .louvain_local_moving(
                &g,
                &crate::louvain::move_classes(&CpuKernels::new(), &g),
                &mut c,
                &LouvainSettings::default(),
                &no_interrupt,
            )
            .unwrap();
        assert_eq!(c[0], c[3]);
        assert!(moved.passes >= 1);
        // No weight: nothing moves, modularity 0.
        let g = view(3, &[(0, 1, 0.0), (2, 2, 0.0)]);
        let mut c = vec![0, 1, 2];
        let moved = CpuKernels::new()
            .louvain_local_moving(
                &g,
                &crate::louvain::move_classes(&CpuKernels::new(), &g),
                &mut c,
                &LouvainSettings::default(),
                &no_interrupt,
            )
            .unwrap();
        assert_eq!((c, moved.passes, moved.modularity), (vec![0, 1, 2], 0, 0.0));
    }

    /// A backend's proposals go through the same moves as the CPU's: given the CPU's own,
    /// the result is the CPU's; a proposal that does not gain with the class's totals is
    /// not applied.
    #[test]
    fn proposals_apply_in_node_order_if_they_still_gain() {
        let mut rng = SplitMix64::new(0xC1A55);
        let cpu = CpuKernels::new();
        let g = random(&mut rng, 200, 700, true);
        let classes = move_classes(&cpu, &g);
        let settings = LouvainSettings::default();
        let start: Vec<u32> = (0..200).collect();
        let (mut a, mut b) = (start.clone(), start.clone());
        let want = cpu.louvain_local_moving(&g, &classes, &mut a, &settings, &no_interrupt).unwrap();
        let mut calls = 0;
        let got =
            local_moving_with(&cpu, &g, &classes, &mut b, &settings, &no_interrupt, &mut |c, class, com, tot, _| {
                calls += 1;
                assert_eq!(class, &classes[c][..]);
                Some(propose(&cpu, &g, class, com, tot, settings.gamma))
            })
            .unwrap();
        assert_eq!(calls, classes.len() * want.passes as usize);
        assert_eq!((a, want), (b, got));
        // Two triangles joined by one edge: node 0 joining 3's community gains nothing.
        let g = view(6, &[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 3, 1.0), (2, 3, 1.0)]);
        let mut c = vec![0, 0, 0, 3, 3, 3];
        let bad = Proposal { node: 0, to: 3, weight_to: 0.0, weight_own: 2.0 };
        let one = LouvainSettings { max_iterations: 1, ..settings };
        let moved =
            local_moving_with(&cpu, &g, &[vec![0]], &mut c, &one, &no_interrupt, &mut |_, _, _, _, _| Some(vec![bad]))
                .unwrap();
        assert_eq!((c, moved.moves), (vec![0, 0, 0, 3, 3, 3], 0));
    }

    /// The aggregated graph keeps strengths, the total weight and the modularity of the
    /// communities, and both rows of a pair hold the same weight.
    #[test]
    fn aggregation_keeps_strengths_and_modularity() {
        let mut rng = SplitMix64::new(0xA66);
        let cpu = CpuKernels::new();
        for (nodes, rels, whole) in [(0, 0, true), (5, 9, true), (70, 260, true), (400, 1500, false)] {
            let g = random(&mut rng, nodes, rels, whole);
            let mut community: Vec<u32> = (0..nodes).map(|i| (i / 6 * 6) as u32).collect();
            if nodes > 3 {
                community[3] = 0;
            }
            let count = dense_communities(&mut community);
            let a = cpu.aggregate_communities(&g, &community);
            assert_eq!(a.node_count(), count);
            let close = |x: f64, y: f64| if whole { x == y } else { (x - y).abs() <= 1e-9 * y.abs().max(1.0) };
            assert!(close(a.total_weight(), g.total_weight()), "{nodes}: total");
            for c in 0..count as u32 {
                let members = (0..nodes as u32).filter(|&i| community[i as usize] == c);
                let d: f64 = members.map(|i| g.strength(i)).sum();
                assert!(close(a.strength(c), d), "{nodes}: strength of {c}");
                for (&e, &w) in a.neighbors(c).iter().zip(a.weights(c)) {
                    let back = a.neighbors(e).binary_search(&c).unwrap();
                    assert_eq!(a.weights(e)[back].to_bits(), w.to_bits(), "{nodes}: {c} and {e}");
                }
            }
            let singletons: Vec<u32> = (0..count as u32).collect();
            for gamma in [1.0, 2.0] {
                let (q, qa) = (modularity(&g, &community, gamma), modularity(&a, &singletons, gamma));
                assert!(close(q, qa), "{nodes}: modularity {q} and {qa}");
            }
        }
    }

    /// Levels join whole communities of the level before and gain modularity; an
    /// interruption ends the run.
    #[test]
    fn levels_join_communities() {
        let mut rng = SplitMix64::new(0x1E7);
        let cpu = CpuKernels::new();
        let g = random(&mut rng, 600, 1400, false);
        let start: Vec<u32> = (0..600).collect();
        let r = louvain(&cpu, &g, &start, &LouvainSettings::default(), &no_interrupt).unwrap();
        assert!(r.levels.len() > 1 && r.levels.len() == r.modularities.len());
        for l in 1..r.levels.len() {
            let mut joined: BTreeMap<u32, u32> = BTreeMap::new();
            for i in 0..600 {
                assert_eq!(*joined.entry(r.levels[l - 1][i]).or_insert(r.levels[l][i]), r.levels[l][i]);
            }
            assert!(r.modularities[l] > r.modularities[l - 1]);
        }
        assert!((r.modularity() - modularity(&g, r.communities(), 1.0)).abs() < 1e-12);
        let one =
            louvain(&cpu, &g, &start, &LouvainSettings { max_levels: 1, ..LouvainSettings::default() }, &no_interrupt)
                .unwrap();
        assert_eq!(one.levels, r.levels[..1]);
        // A run that merges nothing keeps its first level.
        let alone = view(3, &[(0, 0, 1.0)]);
        let r = louvain(&cpu, &alone, &[0, 1, 2], &LouvainSettings::default(), &no_interrupt).unwrap();
        assert_eq!(r.levels, [vec![0, 1, 2]]);
        let r = louvain(&cpu, &view(0, &[]), &[], &LouvainSettings::default(), &no_interrupt).unwrap();
        assert_eq!((r.levels.len(), r.communities(), r.modularity()), (1, &[][..], 0.0));
        // Interrupted after the first local moving.
        let calls = std::cell::Cell::new(0);
        let stop = || {
            calls.set(calls.get() + 1);
            if calls.get() > 1 { Err(Error::Timeout("stopped".into())) } else { Ok(()) }
        };
        assert!(matches!(louvain(&cpu, &g, &start, &LouvainSettings::default(), &stop), Err(Error::Timeout(_))));
    }
}
