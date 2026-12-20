//! `WgpuKernels` against `CpuKernels`: every GPU kernel must give the CPU's result exactly
//! (PageRank bit for bit). Skipped, with a note, on machines without a usable GPU.

use std::collections::BTreeMap;

use graphbuff_core::{
    Bits, CpuKernels, Csr, Direction, GraphStore, Hop, KMeansMetric, Kernels, LeidenSettings, LouvainSettings, MemoryGraph, NodeId,
    RelWeights, UndirectedGraph, Value, VectorRows, VectorSimilarity, color_classes, dense_communities, leiden, louvain,
    move_classes,
};
use graphbuff_gpu::{DEFAULT_MIN_WORK, KCORE_SWEEPS, LP_NARROW, LP_ROW, SCC_SWEEPS, WgpuKernels};

fn gpu() -> Option<WgpuKernels> {
    match WgpuKernels::new() {
        Ok(k) => {
            eprintln!("GPU: {} (f64: {})", k.adapter(), k.has_f64());
            Some(k.with_min_work(0))
        }
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// `nodes` nodes and `rels` relationships of three types, skewed towards low node ids
/// (so some nodes are dense), with self-loops, parallel and two-way relationships, and
/// some deleted nodes (gaps in the ids).
fn graph(seed: u64, nodes: usize, rels: usize) -> Csr {
    let mut rng = Rng(seed);
    let mut g = MemoryGraph::new();
    let ids: Vec<NodeId> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    let pick = |rng: &mut Rng| {
        let a = rng.below(nodes as u64);
        let b = rng.below(nodes as u64);
        (if rng.below(4) == 0 { a.min(b) / 8 } else { a }) as usize
    };
    for k in 0..rels {
        let a = pick(&mut rng);
        let b = match rng.below(20) {
            0 => a,
            _ => pick(&mut rng),
        };
        let ty = ["A", "B", "C"][rng.below(3) as usize];
        g.create_relationship(ids[a], ids[b], ty, BTreeMap::new()).unwrap();
        if k % 50 == 0 {
            g.create_relationship(ids[a], ids[b], ty, BTreeMap::new()).unwrap();
            g.create_relationship(ids[b], ids[a], ty, BTreeMap::new()).unwrap();
        }
    }
    for k in (nodes / 3..nodes).step_by(97) {
        g.delete_node(ids[k], true).unwrap();
    }
    Csr::build(&g).unwrap()
}

fn type_sets(csr: &Csr) -> Vec<Vec<u32>> {
    let all = csr.type_ids(&[]);
    let k = all.len().min(1);
    vec![all.clone(), all[..k].to_vec(), all[k..].to_vec(), vec![]]
}

const DIRS: [Direction; 3] = [Direction::Outgoing, Direction::Incoming, Direction::Both];

/// Every graph kernel over `csr` on the CPU and the GPU, for each set of types and
/// direction.
fn compare_graph_kernels(cpu: &CpuKernels, gpu: &WgpuKernels, csr: &Csr, rng: &mut Rng) {
    let n = csr.node_count();
    for types in type_sets(csr) {
        for dir in DIRS {
            // Walk counts over three hops, from all nodes and from some.
            for start in [vec![1u64; n], (0..n).map(|_| rng.below(3)).collect()] {
                let (mut a, mut b) = (start.clone(), start);
                for _ in 0..3 {
                    a = cpu.propagate(csr, &a, dir, &types).unwrap();
                    b = gpu.propagate(csr, &b, dir, &types).unwrap();
                    assert_eq!(a, b, "propagate {dir:?} {types:?} on {n} nodes");
                }
            }
            // Several hops at once, with masks between them.
            let masks: Vec<Bits> = (0..3)
                .map(|_| {
                    let mut m = Bits::new(n);
                    for x in 0..n as u32 {
                        m.set(x, rng.below(4) != 0);
                    }
                    m
                })
                .collect();
            let start: Vec<u64> = (0..n).map(|_| rng.below(2)).collect();
            let hops: Vec<Hop> = [Direction::Outgoing, dir, Direction::Both]
                .iter()
                .zip(&masks)
                .enumerate()
                .map(|(h, (&dir, m))| Hop { dir, types: &types, mask: (h != 1).then_some(m) })
                .collect();
            assert_eq!(cpu.walk(csr, &start, &hops).unwrap(), gpu.walk(csr, &start, &hops).unwrap(), "walk");
            let sources: Vec<u32> = (0..3.min(n)).map(|_| rng.below(n as u64) as u32).collect();
            for depth in [0, 1, 3, u32::MAX] {
                assert_eq!(
                    cpu.bfs(csr, &sources, dir, &types, depth),
                    gpu.bfs(csr, &sources, dir, &types, depth),
                    "bfs {dir:?} {types:?} depth {depth}"
                );
            }
            for (damping, iterations, tolerance) in [(0.85, 20, 1e-7), (0.5, 3, 0.0)] {
                let (a, ia, ca) = cpu.page_rank(csr, &types, dir, damping, iterations, tolerance);
                let (b, ib, cb) = gpu.page_rank(csr, &types, dir, damping, iterations, tolerance);
                assert_eq!((ia, ca), (ib, cb), "page rank iterations {dir:?} {types:?}");
                let (a, b): (Vec<u64>, Vec<u64>) =
                    (a.iter().map(|x| x.to_bits()).collect(), b.iter().map(|x| x.to_bits()).collect());
                assert!(a == b, "page rank scores {dir:?} {types:?} on {n} nodes");
            }
        }
        assert_eq!(cpu.wcc(csr, &types), gpu.wcc(csr, &types), "wcc {types:?}");
        assert_eq!(cpu.triangles(csr, &types), gpu.triangles(csr, &types), "triangles {types:?}");
        let view = UndirectedGraph::build(csr, &types, None, cpu);
        assert_eq!(cpu.k1_coloring(&view, 7), gpu.k1_coloring(&view, 7), "k1_coloring {types:?}");
        assert_eq!(cpu.k_core(&view), gpu.k_core(&view), "k_core {types:?}");
        for dir in DIRS {
            assert_eq!(cpu.scc(csr, &types, dir), gpu.scc(csr, &types, dir), "scc {dir:?} {types:?}");
        }
        let classes = color_classes(&cpu.k1_coloring(&view, 0));
        let (mut a, mut b): (Vec<u32>, Vec<u32>) = ((0..n as u32).collect(), (0..n as u32).collect());
        for step in 0..3 {
            let ca = cpu.label_propagation_step(&view, &classes, &mut a, 5);
            let cb = gpu.label_propagation_step(&view, &classes, &mut b, 5);
            assert_eq!((ca, &a), (cb, &b), "label_propagation_step {step} {types:?}");
        }
        let settings = LouvainSettings::default();
        let (mut a, mut b): (Vec<u32>, Vec<u32>) = ((0..n as u32).collect(), (0..n as u32).collect());
        let classes = move_classes(cpu, &view);
        let ma = cpu.louvain_local_moving(&view, &classes, &mut a, &settings, &|| Ok(())).unwrap();
        let mb = gpu.louvain_local_moving(&view, &classes, &mut b, &settings, &|| Ok(())).unwrap();
        assert_eq!((&a, ma.passes, ma.moves), (&b, mb.passes, mb.moves), "louvain_local_moving {types:?}");
        assert_eq!((ma.gain.to_bits(), ma.modularity.to_bits()), (mb.gain.to_bits(), mb.modularity.to_bits()));
        dense_communities(&mut a);
        let (ga, gb) = (cpu.aggregate_communities(&view, &a), gpu.aggregate_communities(&view, &a));
        assert_eq!(ga.node_count(), gb.node_count(), "aggregate_communities {types:?}");
        for c in 0..ga.node_count() as u32 {
            assert_eq!(ga.neighbors(c), gb.neighbors(c), "aggregate_communities {types:?}");
            let bits = |g: &UndirectedGraph| g.weights(c).iter().map(|w| w.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&ga), bits(&gb), "aggregate_communities {types:?}");
        }
        let start: Vec<u32> = (0..n as u32).collect();
        let ra = louvain(cpu, &view, &start, &settings, &|| Ok(())).unwrap();
        let rb = louvain(gpu, &view, &start, &settings, &|| Ok(())).unwrap();
        assert_eq!(ra.levels, rb.levels, "louvain {types:?}");
        assert_eq!(ra.modularity().to_bits(), rb.modularity().to_bits(), "louvain {types:?}");
        let settings = LeidenSettings { theta: 0.3, random_seed: 5, ..LeidenSettings::default() };
        let mut community = start.clone();
        cpu.louvain_local_moving(&view, &classes, &mut community, &settings.louvain, &|| Ok(())).unwrap();
        let (fa, fb) = (
            cpu.leiden_refinement(&view, &community, &settings, 8),
            gpu.leiden_refinement(&view, &community, &settings, 8),
        );
        assert_eq!((&fa.refined, fa.merges), (&fb.refined, fb.merges), "leiden_refinement {types:?}");
        assert_eq!(fa.modularity.to_bits(), fb.modularity.to_bits(), "leiden_refinement {types:?}");
        let ra = leiden(cpu, &view, &start, &settings, &|| Ok(())).unwrap();
        let rb = leiden(gpu, &view, &start, &settings, &|| Ok(())).unwrap();
        assert_eq!(ra.levels, rb.levels, "leiden {types:?}");
        assert_eq!(ra.modularity().to_bits(), rb.modularity().to_bits(), "leiden {types:?}");
    }
}

#[test]
fn graph_kernels_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    for (seed, nodes, rels) in [(1, 1, 0), (2, 7, 30), (3, 2_000, 9_000), (4, 70_000, 400_000)] {
        compare_graph_kernels(&cpu, &gpu, &graph(seed, nodes, rels), &mut Rng(seed * 31 + 7));
    }
    assert!(gpu.gpu_runs() > 100, "kernels ran on the GPU: {}", gpu.gpu_runs());
    assert_eq!(gpu.error(), None);
}

/// An induced subgraph of an export (`Csr::induced`, as `nodeLabels` makes) is an export
/// of its own: about three quarters of the nodes, all but the dense low ids, and none.
#[test]
fn induced_subgraph_kernels_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let csr = graph(7, 3_000, 15_000);
    let n = csr.node_count();
    let mut rng = Rng(7 * 31 + 7);
    let mut keeps = [Bits::new(n), Bits::new(n), Bits::new(n)];
    for x in 0..n as u32 {
        keeps[0].set(x, rng.below(4) != 0);
        keeps[1].set(x, x as usize >= n / 8);
    }
    for keep in &keeps {
        let sub = csr.induced(keep);
        assert_eq!(sub.node_count(), keep.count_ones());
        let before = gpu.gpu_runs();
        compare_graph_kernels(&cpu, &gpu, &sub, &mut rng);
        assert!(gpu.gpu_runs() > before, "kernels ran on the GPU");
    }
    assert_eq!(gpu.error(), None);
}

#[test]
fn walk_count_overflow_is_unsupported() {
    let Some(gpu) = gpu() else { return };
    let csr = graph(5, 50, 400);
    let all = csr.type_ids(&[]);
    let mut counts = vec![0u64; csr.node_count()];
    // A node reached from two others with counts that add up past 2^64.
    let (j, a) = (0..csr.node_count() as u32)
        .find_map(|j| {
            let nb = csr.adjacency(all[0], Direction::Incoming).neighbors(j);
            (nb.len() >= 2 && nb[0] != j && nb[1] != j && nb[0] != nb[1]).then(|| (j, [nb[0], nb[1]]))
        })
        .expect("a node with two distinct in-neighbours");
    let _ = j;
    counts[a[0] as usize] = u64::MAX / 2 + 1;
    counts[a[1] as usize] = u64::MAX / 2 + 1;
    assert!(CpuKernels::new().propagate(&csr, &counts, Direction::Outgoing, &all[..1]).is_err());
    assert!(gpu.propagate(&csr, &counts, Direction::Outgoing, &all[..1]).is_err());
    // Carries between the halves, without overflow.
    counts[a[0] as usize] = u64::from(u32::MAX);
    counts[a[1] as usize] = 1 << 40;
    assert_eq!(
        CpuKernels::new().propagate(&csr, &counts, Direction::Outgoing, &all[..1]).unwrap(),
        gpu.propagate(&csr, &counts, Direction::Outgoing, &all[..1]).unwrap()
    );
}

#[test]
fn small_work_stays_on_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.with_min_work(1_000_000);
    let csr = graph(6, 100, 500);
    let all = csr.type_ids(&[]);
    gpu.wcc(&csr, &all);
    gpu.propagate(&csr, &vec![1; csr.node_count()], Direction::Both, &all).unwrap();
    assert_eq!(gpu.gpu_runs(), 0);
}

/// Random rows of `dims` values in [-1, 1) (unit length with `unit`).
fn vector_rows(rng: &mut Rng, n: usize, dims: usize, unit: bool, scale: f64) -> (VectorRows, Vec<Vec<f64>>) {
    let mut exact = Vec::new();
    let mut data = Vec::new();
    for _ in 0..n {
        let mut v: Vec<f64> = (0..dims).map(|_| (rng.below(2001) as f64 / 1000.0 - 1.0) * scale).collect();
        if unit {
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-9);
            v.iter_mut().for_each(|x| *x /= norm);
        }
        data.extend(v.iter().map(|x| *x as f32));
        exact.push(v);
    }
    (VectorRows::new(dims, data), exact)
}

#[test]
fn vector_scores_are_within_their_bound() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    for (dims, scale) in [(3, 1.0), (64, 1.0), (768, 1.0), (128, 1000.0)] {
        for similarity in [VectorSimilarity::Cosine, VectorSimilarity::Euclidean] {
            let unit = similarity == VectorSimilarity::Cosine;
            let (rows, exact) = vector_rows(&mut rng, 3000, dims, unit, scale);
            let (_, q) = vector_rows(&mut rng, 1, dims, unit, scale);
            let q = &q[0];
            let qn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let before = gpu.gpu_runs();
            let on_gpu = gpu.vector_scores(&rows, q, similarity);
            assert_eq!(gpu.gpu_runs(), before + 1, "ran on the GPU");
            assert_eq!(on_gpu.f32_terms, dims as u32);
            let on_cpu = cpu.vector_scores(&rows, q, similarity);
            assert_eq!(on_cpu.f32_terms, 0);
            let (gb, cb) = (
                on_gpu.error_bound(similarity, rows.max_norm(), qn),
                on_cpu.error_bound(similarity, rows.max_norm(), qn),
            );
            for (i, row) in exact.iter().enumerate() {
                // In exact arithmetic, on the unrounded vectors.
                let truth: f64 = match similarity {
                    VectorSimilarity::Cosine => row.iter().zip(q).map(|(a, b)| a * b).sum(),
                    VectorSimilarity::Euclidean => row.iter().zip(q).map(|(a, b)| (a - b).powi(2)).sum(),
                };
                let what = format!("{similarity:?}, {dims} dims, scale {scale}, row {i}");
                assert!((on_gpu.values[i] - truth).abs() <= gb, "{what}: GPU {} vs {truth} (bound {gb})", on_gpu.values[i]);
                assert!((on_cpu.values[i] - truth).abs() <= cb, "{what}: CPU {} vs {truth} (bound {cb})", on_cpu.values[i]);
            }
        }
    }
    // Squared distances that f32 cannot hold stay on the CPU.
    let (rows, _) = vector_rows(&mut rng, 10, 4, false, 1e20);
    let before = gpu.gpu_runs();
    assert_eq!(gpu.vector_scores(&rows, &[0.0; 4], VectorSimilarity::Euclidean).f32_terms, 0);
    assert_eq!(gpu.gpu_runs(), before);
}

/// A patched value's device copy (made from the copy of an earlier value) scores as the
/// rows are now: after one patch, and after two with no scoring in between.
#[test]
fn patched_vector_rows_score_as_they_are() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x2545f4914f6cdd1d);
    let dims = 24;
    let (mut rows, _) = vector_rows(&mut rng, 500, dims, false, 1.0);
    let (_, q) = vector_rows(&mut rng, 1, dims, false, 1.0);
    let q = &q[0];
    let check = |rows: &VectorRows, what: &str| {
        let qn = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        let before = gpu.gpu_runs();
        let on_gpu = gpu.vector_scores(rows, q, VectorSimilarity::Euclidean);
        assert_eq!(gpu.gpu_runs(), before + 1, "{what}: ran on the GPU");
        let on_cpu = cpu.vector_scores(rows, q, VectorSimilarity::Euclidean);
        let bound = on_gpu.error_bound(VectorSimilarity::Euclidean, rows.max_norm(), qn);
        for (i, (g, c)) in on_gpu.values.iter().zip(&on_cpu.values).enumerate() {
            assert!((g - c).abs() <= bound, "{what}, row {i}: GPU {g} vs CPU {c}");
        }
    };
    check(&rows, "first");
    let mut patch = |rows: &mut VectorRows, at: &[u32]| {
        let (fresh, _) = vector_rows(&mut rng, at.len(), dims, false, 3.0);
        rows.patch(at, fresh.data());
    };
    patch(&mut rows, &[0, 17, 499]);
    check(&rows, "one patch");
    patch(&mut rows, &[3, 17]);
    patch(&mut rows, &[250]);
    check(&rows, "two patches");
}

/// k-means assignments with the GPU backend: the same clusters and distances, bit for bit.
#[test]
fn kmeans_assignments_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x6B6D);
    for (n, d, k) in [(1, 3, 1), (500, 7, 9), (20_000, 32, 16)] {
        for (metric, unit) in [(KMeansMetric::Euclidean, false), (KMeansMetric::Cosine, true)] {
            let (rows, _) = vector_rows(&mut rng, n, d, unit, 10.0);
            let v = rows.data();
            let centroids: Vec<f32> = v.chunks_exact(d).step_by((n / k).max(1)).take(k).flatten().copied().collect();
            let (ca, da) = cpu.kmeans_assign(v, d, &centroids, metric);
            let (cb, db) = gpu.kmeans_assign(v, d, &centroids, metric);
            let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!((ca, bits(&da)), (cb, bits(&db)), "{n} vectors, {metric:?}");
        }
    }
    assert_eq!(gpu.error(), None);
}

/// `graphbuff_ann::knn::top_k` with the GPU scoring: the same neighbours and similarities,
/// bit for bit, also where many pairs tie or nearly tie.
#[test]
fn knn_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x6B6E6E);
    for (n, d, scale) in [(2, 3, 1.0), (400, 5, 1.0), (1_500, 48, 1000.0)] {
        for similarity in [VectorSimilarity::Euclidean, VectorSimilarity::Cosine] {
            let unit = similarity == VectorSimilarity::Cosine;
            let (rows, _) = vector_rows(&mut rng, n, d, unit, scale);
            // Near ties: copies of a few rows, moved by a unit in the last place or not at all.
            let mut data = rows.data().to_vec();
            for i in (0..n).step_by(7).skip(1) {
                let from = (i / 21) * d;
                for j in 0..d {
                    let x = data[from + j];
                    data[i * d + j] = f32::from_bits(x.to_bits().wrapping_add(rng.below(3) as u32));
                }
            }
            let rows = VectorRows::new(d, data);
            for (k, cutoff) in [(1, 0.0), (10, 0.0), (10, 0.6), (n + 1, 0.0)] {
                let top = |k_: &dyn Kernels| graphbuff_ann::knn::top_k(k_, &rows, similarity, k, cutoff, 4, &|| Ok(())).unwrap();
                let before = gpu.gpu_runs();
                let (a, b) = (top(&cpu), top(&gpu));
                assert!(gpu.gpu_runs() > before, "ran on the GPU");
                for i in 0..n {
                    let bits = |x: &[graphbuff_ann::knn::Neighbour]| x.iter().map(|x| (x.index, x.similarity.to_bits())).collect::<Vec<_>>();
                    assert_eq!(bits(a.of(i)), bits(b.of(i)), "{n} × {d}, {similarity:?}, k {k}, cutoff {cutoff}, vector {i}");
                }
            }
        }
    }
    assert_eq!(gpu.error(), None);
}

/// A graph for the undirected kernels: `nodes` nodes, `rels` relationships of two types
/// between random nodes, `hubs` nodes joined to `hub_size` random others each, a
/// self-loop on every 13th node, every 7th relationship twice (parallel), the last tenth
/// of the nodes isolated. Each relationship has weight `w` from `weight`.
fn undirected_store(
    seed: u64,
    nodes: usize,
    rels: usize,
    hubs: usize,
    hub_size: usize,
    weight: &dyn Fn(&mut Rng) -> Value,
) -> (MemoryGraph, Csr) {
    let mut rng = Rng(seed);
    let mut g = MemoryGraph::new();
    let ids: Vec<NodeId> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    let linked = (nodes - nodes / 10) as u64;
    let link = |g: &mut MemoryGraph, rng: &mut Rng, a: usize, b: usize, ty: &str| {
        let props = BTreeMap::from([("w".to_string(), weight(rng))]);
        g.create_relationship(ids[a], ids[b], ty, props).unwrap();
    };
    for k in 0..rels {
        let (a, b) = (rng.below(linked) as usize, rng.below(linked) as usize);
        let ty = ["A", "B"][rng.below(2) as usize];
        link(&mut g, &mut rng, a, b, ty);
        if k % 7 == 0 {
            link(&mut g, &mut rng, b, a, ty);
        }
    }
    for h in 0..hubs.min(nodes) {
        for _ in 0..hub_size {
            let b = rng.below(linked) as usize;
            link(&mut g, &mut rng, h, b, "A");
        }
    }
    for a in (0..linked as usize).step_by(13) {
        link(&mut g, &mut rng, a, a, "B");
    }
    let csr = Csr::build(&g).unwrap();
    (g, csr)
}

fn unweighted(_: &mut Rng) -> Value {
    Value::Null
}

/// The undirected views of `csr` over all types, and over the first, unweighted.
fn views(csr: &Csr, cpu: &CpuKernels) -> Vec<UndirectedGraph> {
    let all = csr.type_ids(&[]);
    let first = all[..all.len().min(1)].to_vec();
    vec![UndirectedGraph::build(csr, &all, None, cpu), UndirectedGraph::build(csr, &first, None, cpu)]
}

/// Graphs from empty to above the default threshold, with isolated nodes, self-loops,
/// parallel relationships and hubs.
fn undirected_cases() -> Vec<(MemoryGraph, Csr)> {
    let cases = [(1, 0, 0, 0, 0), (2, 1, 0, 0, 0), (3, 2, 1, 0, 0), (4, 9, 20, 1, 5), (5, 300, 900, 2, 200)];
    let large = [(6, 5_000, 20_000, 5, 400), (7, 60_000, 200_000, 20, 1_000)];
    cases
        .into_iter()
        .chain(large)
        .map(|(seed, nodes, rels, hubs, hub_size)| undirected_store(seed, nodes, rels, hubs, hub_size, &unweighted))
        .collect()
}

#[test]
fn k1_coloring_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    for (_, csr) in undirected_cases() {
        for view in views(&csr, &cpu) {
            for seed in [0, 1, 7, u64::MAX] {
                let before = gpu.gpu_runs();
                let colors = gpu.k1_coloring(&view, seed);
                assert_eq!(cpu.k1_coloring(&view, seed), colors, "seed {seed} on {} nodes", view.node_count());
                assert_eq!(gpu.gpu_runs(), before + 1, "ran on the GPU");
            }
        }
    }
    assert_eq!(gpu.error(), None);
}

#[test]
fn k_core_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    for (_, csr) in undirected_cases() {
        for view in views(&csr, &cpu) {
            let before = gpu.gpu_runs();
            assert_eq!(cpu.k_core(&view), gpu.k_core(&view), "{} nodes", view.node_count());
            assert_eq!(gpu.gpu_runs(), before + 1, "ran on the GPU");
        }
    }
    assert_eq!(gpu.error(), None);
}

/// A clique of 5 with every pair twice and each node on a self-loop, a path hanging off it,
/// and an isolated node with a self-loop: self-loops and parallel relationships count as
/// on the CPU (not at all, and once).
#[test]
fn k_core_counts_self_loops_and_parallel_relationships_as_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut g = MemoryGraph::new();
    let ids: Vec<NodeId> = (0..9).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    let mut rel = |a: usize, b: usize| {
        g.create_relationship(ids[a], ids[b], "R", BTreeMap::new()).unwrap();
    };
    for a in 0..5 {
        rel(a, a);
        rel(a, a);
        for b in a + 1..5 {
            rel(a, b);
            rel(b, a);
        }
    }
    for a in 4..7 {
        rel(a, a + 1);
        rel(a + 1, a);
    }
    rel(8, 8);
    let csr = Csr::build(&g).unwrap();
    let view = UndirectedGraph::build(&csr, &csr.type_ids(&[]), None, &cpu);
    let want = vec![4, 4, 4, 4, 4, 1, 1, 1, 0];
    assert_eq!(cpu.k_core(&view), want);
    let before = gpu.gpu_runs();
    assert_eq!(gpu.k_core(&view), want);
    assert_eq!(gpu.gpu_runs(), before + 1, "ran on the GPU");
    assert_eq!(gpu.k1_coloring(&view, 3), cpu.k1_coloring(&view, 3));
}

/// A path converges about one node per sweep from each end; past [`KCORE_SWEEPS`] sweeps
/// the CPU's peeling gives the result. The nodes are in random order along the path.
#[test]
fn k_core_of_a_long_path_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0xc0e);
    for len in [200, 16 * KCORE_SWEEPS as usize] {
        let mut g = MemoryGraph::new();
        let mut ids: Vec<NodeId> = (0..len).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        for i in (1..len).rev() {
            ids.swap(i, rng.below(i as u64 + 1) as usize);
        }
        for w in ids.windows(2) {
            g.create_relationship(w[0], w[1], "R", BTreeMap::new()).unwrap();
        }
        let csr = Csr::build(&g).unwrap();
        let view = UndirectedGraph::build(&csr, &csr.type_ids(&[]), None, &cpu);
        let before = gpu.gpu_runs();
        assert_eq!(gpu.k_core(&view), cpu.k_core(&view), "a path of {len}");
        if len < KCORE_SWEEPS as usize {
            assert_eq!(gpu.gpu_runs(), before + 1, "a path of {len} ran on the GPU");
        }
    }
    assert_eq!(gpu.error(), None);
}

/// A graph of `nodes` nodes and the relationships `rels` (from, to, type), with the nodes
/// created in a random order, so that indexes do not follow the relationships.
fn directed(seed: u64, nodes: usize, rels: &[(usize, usize, &str)]) -> Csr {
    let mut rng = Rng(seed);
    let mut g = MemoryGraph::new();
    let mut ids: Vec<NodeId> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for i in (1..nodes).rev() {
        ids.swap(i, rng.below(i as u64 + 1) as usize);
    }
    for &(a, b, ty) in rels {
        g.create_relationship(ids[a], ids[b], ty, BTreeMap::new()).unwrap();
    }
    Csr::build(&g).unwrap()
}

/// `nodes` nodes in blocks of `block`: mostly forward inside a block, some back, some
/// to random nodes, so that there are components of many sizes; self-loops and parallel
/// relationships of two types.
fn blocks(seed: u64, nodes: usize, rels: usize, block: usize) -> Csr {
    let mut rng = Rng(seed);
    let mut list = Vec::with_capacity(rels + rels / 15);
    for k in 0..rels {
        let a = rng.below(nodes as u64) as usize;
        let b = match k % 20 {
            0 => a,
            1 => rng.below(nodes as u64) as usize,
            2..=5 => a / block * block + rng.below(block as u64) as usize,
            _ => a + 1 + rng.below(3) as usize,
        }
        .min(nodes - 1);
        let ty = ["A", "B"][k % 2];
        list.push((a, b, ty));
        if k % 15 == 0 {
            list.push((a, b, ty));
        }
    }
    directed(seed, nodes, &list)
}

/// `scc` on both backends, for every set of types and direction: the GPU's run on it.
fn compare_scc(cpu: &CpuKernels, gpu: &WgpuKernels, csr: &Csr, what: &str) {
    for types in type_sets(csr) {
        for dir in DIRS {
            let before = gpu.gpu_runs();
            assert_eq!(cpu.scc(csr, &types, dir), gpu.scc(csr, &types, dir), "{what}: {dir:?} {types:?}");
            assert_eq!(gpu.gpu_runs(), before + 1, "{what}: {dir:?} {types:?} ran on the GPU");
        }
    }
}

#[test]
fn scc_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    for (seed, nodes, rels, block) in [(1, 2, 3, 2), (2, 40, 80, 5), (3, 3_000, 4_500, 30), (4, 50_000, 120_000, 200)] {
        compare_scc(&cpu, &gpu, &blocks(seed, nodes, rels, block), &format!("blocks of {block} in {nodes}"));
    }
    for (seed, nodes, rels) in [(5, 2_000, 9_000), (6, 70_000, 400_000)] {
        compare_scc(&cpu, &gpu, &graph(seed, nodes, rels), &format!("{nodes} nodes"));
    }
    assert_eq!(gpu.error(), None);
}

/// The empty graph, nodes without relationships, self-loops, parallel relationships, one
/// big cycle, many singletons and two cycles joined one way.
#[test]
fn scc_edge_cases_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let n = 5_000;
    let cycle: Vec<_> = (0..n).map(|i| (i, (i + 1) % n, "R")).collect();
    // A DAG: every node points at some later ones.
    let dag: Vec<_> = (0..n).flat_map(|i| [(i, (i * 7 + 1).min(n - 1), "R"), (i, (i + 3).min(n - 1), "S")]).collect();
    // Self-loops on every node, parallel pairs, a two-way pair, a node on its own.
    let loops = [(0, 0, "R"), (0, 0, "R"), (1, 1, "S"), (2, 3, "R"), (2, 3, "R"), (3, 4, "R"), (4, 3, "S")];
    // Two cycles of 1,000 with one relationship between them, a type each, the last one
    // the other way round.
    let mut joined: Vec<_> = (0..1_000).map(|i| (i, (i + 1) % 1_000, "A")).collect();
    joined.extend((0..1_000).map(|i| (1_000 + (i + 1) % 1_000, 1_000 + i, "B")));
    joined.push((5, 1_500, "C"));
    let cases = [
        ("the empty graph", directed(1, 0, &[])),
        ("one node", directed(2, 1, &[])),
        ("nodes without relationships", directed(3, 300, &[])),
        ("self-loops and parallel relationships", directed(4, 6, &loops)),
        ("one cycle", directed(5, n, &cycle)),
        ("a DAG", directed(6, n, &dag)),
        ("two cycles", directed(7, 2_000, &joined)),
    ];
    for (what, csr) in &cases {
        compare_scc(&cpu, &gpu, csr, what);
    }
    // The cycle is one component, the DAG a component per node.
    let all = cases[4].1.type_ids(&[]);
    assert!(gpu.scc(&cases[4].1, &all, Direction::Outgoing).iter().all(|&c| c == 0));
    let all = cases[5].1.type_ids(&[]);
    assert_eq!(gpu.scc(&cases[5].1, &all, Direction::Incoming), (0..n as u32).collect::<Vec<_>>());
    assert_eq!(gpu.error(), None);
}

/// A path is trimmed about one node per sweep from each end; past [`SCC_SWEEPS`] sweeps
/// the CPU finds the components of the nodes left. With a relationship back to the start
/// it is one component, found in a few sweeps.
#[test]
fn scc_of_a_long_path_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    for len in [200, 4 * SCC_SWEEPS as usize, 200_000] {
        let mut rels: Vec<_> = (1..len).map(|i| (i - 1, i, "P")).collect();
        rels.push((len - 1, 0, "C"));
        compare_scc(&cpu, &gpu, &directed(len as u64, len, &rels), &format!("a path of {len}"));
    }
    assert_eq!(gpu.error(), None);
}

/// The GPU's result, and the CPU's part of it after [`SCC_SWEEPS`], on 1, 2 and 8 threads.
#[test]
fn scc_is_the_same_on_any_number_of_threads() {
    let cpu = CpuKernels::with_threads(1);
    let path: Vec<_> = (1..5 * SCC_SWEEPS as usize).map(|i| (i - 1, i, "P")).collect();
    let cases = [blocks(11, 20_000, 40_000, 50), directed(12, 5 * SCC_SWEEPS as usize, &path)];
    for threads in [1, 2, 8] {
        let Some(gpu) = gpu_with(threads) else { return };
        for csr in &cases {
            compare_scc(&cpu, &gpu, csr, &format!("{threads} threads"));
        }
    }
}

/// Three steps of label propagation from `start`, on both backends, with seeds whose
/// two halves differ.
fn compare_label_propagation(cpu: &CpuKernels, gpu: &WgpuKernels, view: &UndirectedGraph, start: &[u32], on_gpu: bool) {
    let classes = color_classes(&cpu.k1_coloring(view, 0));
    for seed in [0, 0x1234_5678_9ABC_DEF0, u64::MAX] {
        let (mut a, mut b) = (start.to_vec(), start.to_vec());
        for step in 0..3 {
            let before = gpu.gpu_runs();
            let ca = cpu.label_propagation_step(view, &classes, &mut a, seed);
            let cb = gpu.label_propagation_step(view, &classes, &mut b, seed);
            assert_eq!((ca, &a), (cb, &b), "seed {seed}, step {step} on {} nodes", view.node_count());
            assert_eq!(gpu.gpu_runs(), before + u64::from(on_gpu), "step {step}: ran on the GPU: {on_gpu}");
        }
    }
}

#[test]
fn label_propagation_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x1abe1);
    for (_, csr) in undirected_cases() {
        let n = csr.node_count();
        for view in views(&csr, &cpu) {
            // From every node on its own, and from a few labels (many ties).
            compare_label_propagation(&cpu, &gpu, &view, &(0..n as u32).collect::<Vec<_>>(), true);
            let few: Vec<u32> = (0..n).map(|_| rng.below(4) as u32 * 1000).collect();
            compare_label_propagation(&cpu, &gpu, &view, &few, true);
        }
    }
    assert_eq!(gpu.error(), None);
}

/// Row lengths around the GPU's limits: an invocation each up to `LP_NARROW` entries, a
/// workgroup each up to `LP_ROW`, the CPU above.
const LIMITS: [usize; 10] = [1, LP_NARROW - 1, LP_NARROW, LP_NARROW + 1, 255, 256, 257, LP_ROW - 1, LP_ROW, LP_ROW + 1];

/// 3,000 nodes, hub `h` with exactly `lengths[h]` distinct neighbours and a self-loop,
/// the rest linked at random; weights 1 to 3 in `w`.
fn limit_rows(lengths: &[usize]) -> (MemoryGraph, Csr) {
    let nodes = 3_000;
    let mut rng = Rng(0x11a1);
    let mut g = MemoryGraph::new();
    let ids: Vec<NodeId> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    let hubs = lengths.len();
    for (h, &len) in lengths.iter().enumerate() {
        // Distinct neighbours: a run of the others from a random start, with a self-loop.
        let first = rng.below((nodes - hubs - len) as u64) as usize;
        for k in 0..len {
            let w = BTreeMap::from([("w".to_string(), Value::Int(1 + rng.below(3) as i64))]);
            g.create_relationship(ids[h], ids[hubs + first + k], ["A", "B"][k % 2], w).unwrap();
        }
        g.create_relationship(ids[h], ids[h], "A", BTreeMap::new()).unwrap();
    }
    for _ in 0..6_000 {
        let (a, b) = (hubs + rng.below((nodes - hubs) as u64) as usize, hubs + rng.below((nodes - hubs) as u64) as usize);
        let w = BTreeMap::from([("w".to_string(), Value::Int(1 + rng.below(3) as i64))]);
        g.create_relationship(ids[a], ids[b], "A", w).unwrap();
    }
    let csr = Csr::build(&g).unwrap();
    (g, csr)
}

/// Rows at the lengths where the vote changes hands: an invocation each up to `LP_NARROW`
/// entries, a workgroup each up to `LP_ROW`, the CPU above. Hub `h` has exactly
/// `LIMITS[h]` distinct neighbours, among nodes with few labels (many ties).
#[test]
fn label_propagation_rows_at_the_limits_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let (g, csr) = limit_rows(&LIMITS);
    let types = csr.type_ids(&[]);
    let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
    let mut rng = Rng(0x11a2);
    for view in [
        UndirectedGraph::build(&csr, &types, None, &cpu),
        UndirectedGraph::build(&csr, &types, Some(&weights), &cpu),
    ] {
        for (h, &len) in LIMITS.iter().enumerate() {
            assert_eq!(view.neighbors(h as u32).len(), len + 1, "hub {h}: its neighbours and itself");
        }
        let n = view.node_count() as u32;
        compare_label_propagation(&cpu, &gpu, &view, &(0..n).collect::<Vec<_>>(), true);
        for labels in [2, 3, 7] {
            let few: Vec<u32> = (0..n).map(|_| rng.below(labels) as u32 * 1000).collect();
            compare_label_propagation(&cpu, &gpu, &view, &few, true);
        }
    }
    assert_eq!(gpu.error(), None);
}

/// Weighted views run on the GPU when their weights are whole multiples of one power of
/// two that add up to less than 2^32 units per node, and on the CPU otherwise.
#[test]
fn weighted_label_propagation_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let integers = |rng: &mut Rng| Value::Int(rng.below(5) as i64);
    let halves = |rng: &mut Rng| Value::Float(rng.below(9) as f64 * 0.25 + 0.5);
    let large = |rng: &mut Rng| Value::Int((1 << 30) + rng.below(3) as i64);
    let tenths = |rng: &mut Rng| Value::Float(rng.below(9) as f64 * 0.1);
    let tiny = |rng: &mut Rng| Value::Float(2f64.powi(-70) * (1 + rng.below(3)) as f64);
    type Weight<'a> = &'a dyn Fn(&mut Rng) -> Value;
    let cases: [(&str, Weight, bool); 5] = [
        ("integers, with zeros", &integers, true),
        ("quarters", &halves, true),
        ("sums past 2^32", &large, false),
        ("tenths", &tenths, false),
        ("units below 2^-60", &tiny, false),
    ];
    for (what, weight, on_gpu) in cases {
        for (seed, nodes, rels, hubs) in [(11, 40, 120, 1), (12, 3_000, 12_000, 4)] {
            let (g, csr) = undirected_store(seed, nodes, rels, hubs, 3 * LP_ROW, weight);
            let types = csr.type_ids(&[]);
            let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
            let view = UndirectedGraph::build(&csr, &types, Some(&weights), &cpu);
            let start: Vec<u32> = (0..csr.node_count() as u32).map(|i| i % 50).collect();
            eprintln!("{what}, {nodes} nodes");
            compare_label_propagation(&cpu, &gpu, &view, &start, on_gpu);
        }
    }
    assert_eq!(gpu.error(), None);
}

/// Louvain's local moving from `start` at each of `gammas`, then whole Louvain and Leiden
/// runs, on both backends: the same communities, passes, moves and modularity bits.
/// `on_gpu`: whether local moving runs on the GPU.
fn compare_louvain(
    cpu: &CpuKernels,
    gpu: &WgpuKernels,
    view: &UndirectedGraph,
    start: &[u32],
    gammas: &[f64],
    on_gpu: bool,
) {
    let classes = move_classes(cpu, view);
    let what = format!("{} nodes", view.node_count());
    for &gamma in gammas {
        let settings = LouvainSettings { gamma, tolerance: 0.0, max_iterations: 20, max_levels: 10 };
        let (mut a, mut b) = (start.to_vec(), start.to_vec());
        let before = gpu.gpu_runs();
        let ma = cpu.louvain_local_moving(view, &classes, &mut a, &settings, &|| Ok(())).unwrap();
        let mb = gpu.louvain_local_moving(view, &classes, &mut b, &settings, &|| Ok(())).unwrap();
        let ran = gpu.gpu_runs() - before;
        assert_eq!(ran, u64::from(on_gpu), "{what}, gamma {gamma}: ran on the GPU: {on_gpu}");
        assert_eq!((&a, ma.passes, ma.moves), (&b, mb.passes, mb.moves), "{what}, gamma {gamma}");
        assert_eq!((ma.gain.to_bits(), ma.modularity.to_bits()), (mb.gain.to_bits(), mb.modularity.to_bits()));
        let ra = louvain(cpu, view, start, &settings, &|| Ok(())).unwrap();
        let rb = louvain(gpu, view, start, &settings, &|| Ok(())).unwrap();
        assert_eq!(ra.levels, rb.levels, "{what}, gamma {gamma}: louvain");
        let bits = |q: &[f64]| q.iter().map(|q| q.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&ra.modularities), bits(&rb.modularities), "{what}, gamma {gamma}: louvain");
        let settings = LeidenSettings { louvain: settings, theta: 0.05, random_seed: 3 };
        let ra = leiden(cpu, view, start, &settings, &|| Ok(())).unwrap();
        let rb = leiden(gpu, view, start, &settings, &|| Ok(())).unwrap();
        assert_eq!(ra.levels, rb.levels, "{what}, gamma {gamma}: leiden");
        assert_eq!(ra.modularity().to_bits(), rb.modularity().to_bits(), "{what}, gamma {gamma}: leiden");
    }
}

#[test]
fn louvain_local_moving_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x10ca1);
    for (_, csr) in undirected_cases() {
        let n = csr.node_count();
        for view in views(&csr, &cpu) {
            // Without weight (no relationships) local moving does nothing on either.
            let on_gpu = view.total_weight() > 0.0;
            compare_louvain(&cpu, &gpu, &view, &(0..n as u32).collect::<Vec<_>>(), &[1.0, 0.3, 2.5], on_gpu);
            // From a few communities: large totals, many near ties.
            let few: Vec<u32> = (0..n).map(|_| rng.below(4.min(n as u64)) as u32).collect();
            compare_louvain(&cpu, &gpu, &view, &few, &[1.0], on_gpu);
        }
    }
    assert_eq!(gpu.error(), None);
}

/// Rows of every length class: an invocation, a workgroup, the CPU.
#[test]
fn louvain_rows_at_the_limits_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let (g, csr) = limit_rows(&LIMITS);
    let types = csr.type_ids(&[]);
    let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
    let mut rng = Rng(0x10ca2);
    for view in [
        UndirectedGraph::build(&csr, &types, None, &cpu),
        UndirectedGraph::build(&csr, &types, Some(&weights), &cpu),
    ] {
        let n = view.node_count() as u32;
        compare_louvain(&cpu, &gpu, &view, &(0..n).collect::<Vec<_>>(), &[1.0, 0.1], true);
        let few: Vec<u32> = (0..n).map(|_| rng.below(3) as u32 * 1000).collect();
        compare_louvain(&cpu, &gpu, &view, &few, &[1.0], true);
    }
    assert_eq!(gpu.error(), None);
}

/// Weighted views move on the GPU when their weights are whole multiples of one power of
/// two below 2^32 units in all, and on the CPU otherwise.
#[test]
fn weighted_louvain_matches_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let integers = |rng: &mut Rng| Value::Int(rng.below(5) as i64);
    let quarters = |rng: &mut Rng| Value::Float(rng.below(9) as f64 * 0.25 + 0.5);
    let large = |rng: &mut Rng| Value::Int((1 << 22) + rng.below(3) as i64);
    let tenths = |rng: &mut Rng| Value::Float(rng.below(9) as f64 * 0.1);
    type Weight<'a> = &'a dyn Fn(&mut Rng) -> Value;
    let cases: [(&str, Weight, bool); 4] = [
        ("integers, with zeros", &integers, true),
        ("quarters", &quarters, true),
        ("a total past 2^32", &large, false),
        ("tenths", &tenths, false),
    ];
    for (what, weight, on_gpu) in cases {
        for (seed, nodes, rels, hubs) in [(11, 40, 120, 1), (12, 3_000, 12_000, 4)] {
            let (g, csr) = undirected_store(seed, nodes, rels, hubs, 3 * LP_ROW, weight);
            let types = csr.type_ids(&[]);
            let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
            let view = UndirectedGraph::build(&csr, &types, Some(&weights), &cpu);
            eprintln!("{what}, {nodes} nodes");
            let start: Vec<u32> = (0..csr.node_count() as u32).collect();
            compare_louvain(&cpu, &gpu, &view, &start, &[1.0, 0.7], on_gpu);
        }
    }
    assert_eq!(gpu.error(), None);
}

/// The CPU's thread count does not change the GPU backend's results (long rows and k-means
/// re-checks run on it).
#[test]
fn undirected_kernels_are_the_same_on_any_number_of_threads() {
    if gpu().is_none() {
        return;
    }
    let cpu = CpuKernels::with_threads(1);
    let (_, csr) = undirected_store(21, 4_000, 16_000, 6, 2 * LP_ROW, &unweighted);
    let view = UndirectedGraph::build(&csr, &csr.type_ids(&[]), None, &cpu);
    let mut rng = Rng(21);
    let (rows, _) = vector_rows(&mut rng, 30_000, 5, false, 3.0);
    let v = rows.data();
    let centroids: Vec<f32> = v[..5 * 12].to_vec();
    for threads in [1, 2, 8] {
        let Some(gpu) = gpu_with(threads) else { return };
        compare_label_propagation(&cpu, &gpu, &view, &(0..csr.node_count() as u32).collect::<Vec<_>>(), true);
        compare_louvain(&cpu, &gpu, &view, &(0..csr.node_count() as u32).collect::<Vec<_>>(), &[1.0], true);
        assert_eq!(cpu.k1_coloring(&view, 4), gpu.k1_coloring(&view, 4));
        assert_eq!(cpu.k_core(&view), gpu.k_core(&view));
        for metric in [KMeansMetric::Euclidean, KMeansMetric::Cosine] {
            assert_kmeans_equal(&cpu, &gpu, v, 5, &centroids, metric, &format!("{threads} threads"));
        }
    }
}

/// `gpu()` with a CPU backend of `threads` threads.
fn gpu_with(threads: usize) -> Option<WgpuKernels> {
    WgpuKernels::new().ok().map(|k| k.with_min_work(0).with_cpu(CpuKernels::with_threads(threads)))
}

/// Above the default threshold the undirected kernels run on the GPU, below it on the CPU.
#[test]
fn undirected_kernels_use_the_default_threshold() {
    let Some(gpu) = WgpuKernels::new().ok() else { return };
    let cpu = CpuKernels::new();
    for (nodes, rels, on_gpu) in [(2_000, 8_000, false), (100_000, 300_000, true)] {
        let (_, csr) = undirected_store(31, nodes, rels, 3, 300, &unweighted);
        let view = UndirectedGraph::build(&csr, &csr.type_ids(&[]), None, &cpu);
        assert_eq!(view.targets().len() >= DEFAULT_MIN_WORK, on_gpu);
        let before = gpu.gpu_runs();
        assert_eq!(cpu.k1_coloring(&view, 0), gpu.k1_coloring(&view, 0));
        assert_eq!(cpu.k_core(&view), gpu.k_core(&view));
        let start: Vec<u32> = (0..csr.node_count() as u32).collect();
        let classes = color_classes(&cpu.k1_coloring(&view, 0));
        let (mut a, mut b) = (start.clone(), start);
        let changed = cpu.label_propagation_step(&view, &classes, &mut a, 0);
        assert_eq!(changed, gpu.label_propagation_step(&view, &classes, &mut b, 0));
        assert_eq!(a, b);
        assert_eq!(gpu.gpu_runs(), before + if on_gpu { 3 } else { 0 }, "{nodes} nodes");
    }
}

fn assert_kmeans_equal(
    cpu: &CpuKernels,
    gpu: &WgpuKernels,
    v: &[f32],
    d: usize,
    centroids: &[f32],
    metric: KMeansMetric,
    what: &str,
) {
    let (ca, da) = cpu.kmeans_assign(v, d, centroids, metric);
    let (cb, db) = gpu.kmeans_assign(v, d, centroids, metric);
    assert_eq!(ca.len(), cb.len(), "{what}");
    for i in 0..ca.len() {
        assert_eq!((ca[i], da[i].to_bits()), (cb[i], db[i].to_bits()), "{what}, {metric:?}, vector {i}");
    }
}

/// `n` vectors of `d` values near `centroids`, many of them on purpose about as near to two
/// centroids: midpoints of pairs (exact ties in exact arithmetic), and midpoints moved by
/// one or a few units in the last place, by 1e-7 or by 1e-5 of the scale.
fn near_ties(rng: &mut Rng, n: usize, d: usize, centroids: &[f32], unit: bool) -> Vec<f32> {
    let k = centroids.len() / d;
    let c = |j: usize| &centroids[j * d..(j + 1) * d];
    let mut out = Vec::with_capacity(n * d);
    for i in 0..n {
        let (a, b) = (rng.below(k as u64) as usize, rng.below(k as u64) as usize);
        let mut v: Vec<f32> = match i % 5 {
            0 => c(a).iter().map(|x| x + (rng.below(2001) as f32 / 1000.0 - 1.0) * 0.3).collect(),
            _ => c(a).iter().zip(c(b)).map(|(x, y)| (x + y) / 2.0).collect(),
        };
        let shift = [0.0, 0.0, 1e-7, 1e-5, 0.0][i % 5];
        for x in &mut v {
            match i % 5 {
                1 => *x = f32::from_bits(x.to_bits().wrapping_add(rng.below(3) as u32)),
                2 | 3 => *x += shift * (rng.below(3) as f32 - 1.0),
                _ => {}
            }
        }
        if unit {
            let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            if norm > 0.0 {
                v.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
            }
        }
        out.extend(v);
    }
    out
}

#[test]
fn kmeans_near_ties_match_the_cpu() {
    let Some(gpu) = gpu() else { return };
    let cpu = CpuKernels::new();
    let mut rng = Rng(0x7135);
    let sizes = [(0, 3, 2), (1, 1, 2), (17, 2, 3), (2_000, 3, 7), (5_000, 5, 16), (3_000, 13, 9), (60_000, 33, 12)];
    for (n, d, k) in sizes.into_iter().chain([(4_000, 64, 5)]) {
        for (metric, unit) in [(KMeansMetric::Euclidean, false), (KMeansMetric::Cosine, true)] {
            for scale in [1.0, 1000.0] {
                let scale = if unit { 1.0 } else { scale };
                let (rows, _) = vector_rows(&mut rng, k, d, unit, scale);
                let mut centroids = rows.data().to_vec();
                // Two equal centroids: every vector nearest to them ties.
                if k > 2 {
                    let first = centroids[..d].to_vec();
                    centroids[d..2 * d].copy_from_slice(&first);
                }
                let v = near_ties(&mut rng, n, d, &centroids, unit);
                let before = gpu.gpu_runs();
                assert_kmeans_equal(&cpu, &gpu, &v, d, &centroids, metric, &format!("{n} × {d}, k {k}, scale {scale}"));
                assert_eq!(gpu.gpu_runs(), before + 1, "ran on the GPU");
            }
        }
    }
    // One centroid, and values whose squares f32 cannot hold, stay on the CPU.
    let (rows, _) = vector_rows(&mut rng, 100, 3, false, 1.0);
    let before = gpu.gpu_runs();
    assert_kmeans_equal(&cpu, &gpu, rows.data(), 3, &rows.data()[..3], KMeansMetric::Euclidean, "one centroid");
    let (big, _) = vector_rows(&mut rng, 100, 3, false, 1e16);
    assert_kmeans_equal(&cpu, &gpu, big.data(), 3, &big.data()[..6], KMeansMetric::Euclidean, "large values");
    let mut nan = rows.data().to_vec();
    nan[4] = f32::NAN;
    assert_kmeans_equal(&cpu, &gpu, &nan, 3, &rows.data()[..6], KMeansMetric::Euclidean, "a NaN");
    assert_eq!(gpu.gpu_runs(), before);
    assert_eq!(gpu.error(), None);
}
