//! Kernels over the CSR export give the same answers as the Cypher engine.

use std::collections::{BTreeMap, BTreeSet};

use graphbuff::{
    Aggregates, CmpOp, Column, CpuKernels, Csr, Database, Direction, GraphStore, KMeansMetric, Kernels, LeidenSettings,
    LouvainSettings, Mask, MemoryGraph, NodeId, ResultValue, UndirectedGraph, Value, color_classes, dense_communities,
    label_mask, leiden, louvain, move_classes,
};

const NODES: usize = 20_000;

fn rng(seed: &mut u64, m: u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed % m
}

/// Nodes with `id`, an integer or float (or no) `x`, an integer `y` and label `L` on some;
/// `:A` relationships without self-loops, `:B` with them.
fn graph() -> Database<MemoryGraph> {
    let mut g = MemoryGraph::new();
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    g.begin().unwrap();
    let mut nodes = Vec::with_capacity(NODES);
    for i in 0..NODES {
        let mut props = BTreeMap::from([("id".to_string(), Value::Int(i as i64))]);
        match rng(&mut seed, 5) {
            0 => {}
            1 | 2 => {
                props.insert("x".into(), Value::Int(rng(&mut seed, 200) as i64 - 100));
            }
            _ => {
                props.insert("x".into(), Value::Float(rng(&mut seed, 2000) as f64 / 7.0 - 140.0));
            }
        }
        props.insert("y".into(), Value::Int(rng(&mut seed, 1000) as i64));
        let labels: Vec<String> = if rng(&mut seed, 3) == 0 { vec!["L".into()] } else { vec![] };
        nodes.push(g.create_node(&labels, props).unwrap());
    }
    for _ in 0..3 * NODES {
        let a = nodes[rng(&mut seed, NODES as u64) as usize];
        let mut b = nodes[rng(&mut seed, NODES as u64) as usize];
        if b == a {
            b = nodes[(a.0 as usize + 1) % NODES];
        }
        g.create_relationship(a, b, "A", BTreeMap::new()).unwrap();
        if rng(&mut seed, 4) == 0 {
            let b = if rng(&mut seed, 5) == 0 { a } else { b };
            g.create_relationship(b, a, "B", BTreeMap::new()).unwrap();
        }
    }
    g.commit().unwrap();
    Database::with_store(g)
}

fn rows(db: &Database<MemoryGraph>, q: &str) -> Vec<Vec<ResultValue>> {
    db.execute(q).unwrap_or_else(|e| panic!("{q}: {e}")).rows
}

fn value(v: &Value) -> ResultValue {
    match *v {
        Value::Null => ResultValue::Null,
        Value::Int(i) => ResultValue::Int(i),
        Value::Float(f) => ResultValue::Float(f),
        ref o => panic!("unexpected aggregate {o:?}"),
    }
}

fn aggregates(a: &Aggregates) -> Vec<ResultValue> {
    vec![ResultValue::Int(a.rows), ResultValue::Int(a.count), value(&a.sum), value(&a.avg), value(&a.min), value(&a.max)]
}

fn op_text(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "=",
        CmpOp::Ne => "<>",
        CmpOp::Lt => "<",
        CmpOp::Le => "<=",
        CmpOp::Gt => ">",
        CmpOp::Ge => ">=",
    }
}

struct Fixture {
    db: Database<MemoryGraph>,
    csr: std::sync::Arc<Csr>,
    x: Column,
    y: Column,
    all: Vec<u32>,
}

fn fixture() -> Fixture {
    let db = graph();
    let csr = db.csr().unwrap();
    let (x, y) = db.read(|s| (Column::build(s, &csr, "x").unwrap(), Column::build(s, &csr, "y").unwrap()));
    let all = (0..csr.node_count() as u32).collect();
    Fixture { db, csr, x, y, all }
}

#[test]
fn expand_matches_the_export() {
    let f = fixture();
    for k in [CpuKernels::with_threads(1), CpuKernels::with_threads(4)] {
        for dir in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
            for types in [vec![], vec!["A".to_string()], vec!["B".to_string(), "C".to_string()]] {
                let ids = f.csr.type_ids(&types);
                // Every node, then a shuffled batch with repeats.
                let mut sources = f.all.clone();
                sources.extend((0..5000u32).map(|i| i.wrapping_mul(7919) % NODES as u32));
                let batch = k.expand(&f.csr, &sources, dir, &ids);
                let mut want = Vec::new();
                for (row, &s) in sources.iter().enumerate() {
                    for e in f.csr.expand(f.csr.node_id(s), dir, &types) {
                        want.push((row as u32, f.csr.node_index(e.other).unwrap(), e.rel));
                    }
                }
                let got: Vec<_> =
                    (0..batch.len()).map(|i| (batch.rows[i], batch.targets[i], batch.rels[i])).collect();
                assert_eq!(got, want, "{dir:?} {types:?}");
            }
        }
    }
}

#[test]
fn filter_and_aggregate_match_cypher() {
    let f = fixture();
    let k = CpuKernels::with_threads(4);
    let label = Mask::from_bits(f.db.read(|s| label_mask(s, &f.csr, "L")).unwrap());
    let consts = [Value::Int(0), Value::Int(-100), Value::Float(3.5), Value::Float(-0.0), Value::from("a")];
    let ops = [CmpOp::Eq, CmpOp::Ne, CmpOp::Lt, CmpOp::Le, CmpOp::Gt, CmpOp::Ge];
    for c in &consts {
        let lit = match c {
            Value::String(s) => format!("'{s}'"),
            v => v.to_string(),
        };
        for op in ops {
            let m = k.filter(&f.x, op, c);
            let o = op_text(op);
            let cases = [
                (format!("MATCH (n) WHERE n.x {o} {lit}"), m.clone()),
                (format!("MATCH (n) WHERE NOT (n.x {o} {lit})"), m.not()),
                (format!("MATCH (n:L) WHERE n.x {o} {lit}"), label.and(&m)),
                (format!("MATCH (n) WHERE n.x {o} {lit} OR n.y < 100"), m.or(&k.filter(&f.y, CmpOp::Lt, &Value::Int(100)))),
            ];
            for (q, mask) in cases {
                let selected: Vec<u32> = k.select(&f.all, &mask).iter().map(|&p| f.all[p as usize]).collect();
                for col in ["x", "y"] {
                    let q = format!(
                        "{q} RETURN count(*), count(n.{col}), sum(n.{col}), avg(n.{col}), min(n.{col}), max(n.{col})"
                    );
                    let column = if col == "x" { &f.x } else { &f.y };
                    assert_eq!(rows(&f.db, &q)[0], aggregates(&k.aggregate(column, &selected)), "{q}");
                }
            }
        }
    }
}

#[test]
fn walk_counts_match_two_hop_cypher() {
    let f = fixture();
    let k = CpuKernels::with_threads(4);
    let a = f.csr.type_ids(&["A".to_string()]);
    // `:A` has no self-loops, so two-hop walks and paths are the same.
    for (dir, pattern) in [
        (Direction::Outgoing, "(s)-[:A]->()-[:A]->(n)"),
        (Direction::Incoming, "(s)<-[:A]-()<-[:A]-(n)"),
    ] {
        let one = k.propagate(&f.csr, &vec![1; NODES], dir, &a).unwrap();
        let two = k.propagate(&f.csr, &one, dir, &a).unwrap();
        let got = k.aggregate_counts(&f.y, &two).unwrap();
        let q = format!("MATCH {pattern} RETURN count(*), count(n.y), sum(n.y), avg(n.y), min(n.y), max(n.y)");
        let want = &rows(&f.db, &q)[0];
        let mut exact = aggregates(&got);
        // `avg` multiplies instead of adding row by row: compare it approximately.
        let (ResultValue::Float(x), ResultValue::Float(y)) = (&exact[3], &want[3]) else { panic!("avg") };
        assert!((x - y).abs() < 1e-9 * y.abs(), "{x} vs {y}");
        exact[3] = want[3].clone();
        assert_eq!(&exact, want, "{q}");
        // The same through row batches: expand twice, then aggregate the end nodes.
        let b1 = k.expand(&f.csr, &f.all, dir, &a);
        let b2 = k.expand(&f.csr, &b1.targets, dir, &a);
        let rows_form = k.aggregate(&f.y, &b2.targets);
        assert_eq!((rows_form.rows, &rows_form.sum, &rows_form.min, &rows_form.max), (got.rows, &got.sum, &got.min, &got.max));
    }
}

#[test]
fn top_n_matches_order_by_limit() {
    let f = fixture();
    let k = CpuKernels::new();
    for (desc, n) in [(false, 1), (false, 37), (true, 37), (true, 5000), (false, NODES + 1)] {
        let q = format!("MATCH (n) RETURN n.id ORDER BY n.x {} LIMIT {n}", if desc { "DESC" } else { "" });
        let want: Vec<i64> = rows(&f.db, &q)
            .iter()
            .map(|r| match r[0] {
                ResultValue::Int(i) => i,
                ref v => panic!("{v:?}"),
            })
            .collect();
        let got: Vec<i64> = k
            .top_n(&f.x, &f.all, n, desc)
            .into_iter()
            .map(|p| f.db.read(|s| s.node_property(f.csr.node_id(f.all[p]), "id").unwrap().unwrap()))
            .map(|v| v.as_int().unwrap())
            .collect();
        assert_eq!(got, want, "{q}");
    }
}

#[test]
fn coloring_is_the_same_on_any_number_of_threads() {
    let f = fixture();
    // The relationships between two nodes, by index, with their types.
    let index = |v: &ResultValue| match *v {
        ResultValue::Int(i) => f.csr.node_index(NodeId(i as u64)).unwrap(),
        ref v => panic!("{v:?}"),
    };
    let rels: Vec<(u32, u32, String)> = rows(&f.db, "MATCH (a)-[r]->(b) WHERE a <> b RETURN id(a), id(b), type(r)")
        .iter()
        .map(|r| match &r[2] {
            ResultValue::String(t) => (index(&r[0]), index(&r[1]), t.to_string()),
            v => panic!("{v:?}"),
        })
        .collect();
    for types in [vec![], vec!["A".to_string()], vec!["B".to_string()]] {
        let ids = f.csr.type_ids(&types);
        let one = CpuKernels::with_threads(1);
        let view = UndirectedGraph::build(&f.csr, &ids, None, &one);
        for seed in [0, 9] {
            let want = one.k1_coloring(&view, seed);
            for threads in [2, 3, 4, 8] {
                let k = CpuKernels::with_threads(threads);
                let got = k.k1_coloring(&UndirectedGraph::build(&f.csr, &ids, None, &k), seed);
                assert!(got == want, "{types:?}, seed {seed}: {threads} threads and one differ");
            }
            // The two ends of every relationship of the types have different colours.
            for (a, b, t) in &rels {
                if types.is_empty() || types.contains(t) {
                    assert_ne!(want[*a as usize], want[*b as usize], "{types:?}, seed {seed}: {a} and {b}");
                }
            }
        }
    }
}

#[test]
fn core_values_are_the_same_on_any_number_of_threads() {
    let f = fixture();
    for types in [vec![], vec!["A".to_string()], vec!["B".to_string()]] {
        let ids = f.csr.type_ids(&types);
        let one = CpuKernels::with_threads(1);
        let view = UndirectedGraph::build(&f.csr, &ids, None, &one);
        let want = one.k_core(&view);
        for threads in [2, 3, 4, 8] {
            let k = CpuKernels::with_threads(threads);
            let got = k.k_core(&UndirectedGraph::build(&f.csr, &ids, None, &k));
            assert!(got == want, "{types:?}: {threads} threads and one differ");
        }
        // A node with core value c has at least c neighbours with c or more, and fewer than
        // c + 1 with c + 1 or more.
        for i in 0..view.node_count() as u32 {
            let c = want[i as usize];
            let at_least = |k: u32| view.neighbors(i).iter().filter(|&&j| j != i && want[j as usize] >= k).count();
            assert!(at_least(c) >= c as usize && at_least(c + 1) <= c as usize, "{types:?}: node {i}, core {c}");
        }
        assert!(want.iter().max() > Some(&1), "{types:?}");
    }
}

#[test]
fn strong_components_are_the_same_on_any_number_of_threads() {
    let f = fixture();
    let n = f.csr.node_count();
    for types in [vec![], vec!["A".to_string()], vec!["B".to_string()]] {
        let ids = f.csr.type_ids(&types);
        let one = CpuKernels::with_threads(1);
        let want = one.scc(&f.csr, &ids, Direction::Outgoing);
        for threads in [2, 3, 4, 8] {
            let k = CpuKernels::with_threads(threads);
            for dir in [Direction::Outgoing, Direction::Incoming] {
                assert!(k.scc(&f.csr, &ids, dir) == want, "{types:?} {dir:?}: {threads} threads and one differ");
            }
            assert!(k.scc(&f.csr, &ids, Direction::Both) == one.wcc(&f.csr, &ids), "{types:?}: {threads} threads");
        }
        // Each component's smallest node reaches all its members and is reached by them.
        let leaders: BTreeSet<u32> = want.iter().copied().collect();
        for &c in &leaders {
            let members: Vec<usize> = (0..n).filter(|&i| want[i] == c).collect();
            assert_eq!(members[0], c as usize, "{types:?}: component {c}");
            if members.len() > 1 {
                for dir in [Direction::Outgoing, Direction::Incoming] {
                    let depth = one.bfs(&f.csr, &[c], dir, &ids, u32::MAX - 1);
                    assert!(members.iter().all(|&i| depth[i] != u32::MAX), "{types:?} {dir:?}: component {c}");
                }
            }
        }
        // No cycle joins two components: the components in order of removal of those
        // without relationships from components left.
        let mut indegree = vec![0usize; n];
        let mut edges = Vec::new();
        for &t in &ids {
            let a = f.csr.adjacency(t, Direction::Outgoing);
            for i in 0..n as u32 {
                for &j in a.neighbors(i) {
                    let (ci, cj) = (want[i as usize], want[j as usize]);
                    if ci != cj {
                        edges.push((ci, cj));
                        indegree[cj as usize] += 1;
                    }
                }
            }
        }
        edges.sort_unstable();
        let mut free: Vec<u32> = leaders.iter().copied().filter(|&c| indegree[c as usize] == 0).collect();
        let mut removed = 0;
        while let Some(c) = free.pop() {
            removed += 1;
            for &(_, d) in &edges[edges.partition_point(|e| e.0 < c)..edges.partition_point(|e| e.0 <= c)] {
                indegree[d as usize] -= 1;
                if indegree[d as usize] == 0 {
                    free.push(d);
                }
            }
        }
        assert_eq!(removed, leaders.len(), "{types:?}: components on a cycle");
        // `:B`, at under one relationship a node, has no cycle but its self-loops.
        let joined = types != ["B"];
        assert!(leaders.len() > 1 && (leaders.len() < n) == joined, "{types:?}: {} components", leaders.len());
    }
}

#[test]
fn label_propagation_is_the_same_on_any_number_of_threads() {
    let f = fixture();
    let n = f.csr.node_count();
    for types in [vec![], vec!["A".to_string()], vec!["B".to_string()]] {
        let ids = f.csr.type_ids(&types);
        let one = CpuKernels::with_threads(1);
        let view = UndirectedGraph::build(&f.csr, &ids, None, &one);
        let classes = color_classes(&one.k1_coloring(&view, 0));
        // Labels and changes after each iteration, up to a fixed point.
        let run = |k: &CpuKernels| {
            let mut labels: Vec<u32> = (0..n as u32).collect();
            let mut steps = Vec::new();
            for _ in 0..50 {
                let changed = k.label_propagation_step(&view, &classes, &mut labels, 0);
                steps.push((changed, labels.clone()));
                if changed == 0 {
                    break;
                }
            }
            steps
        };
        let want = run(&one);
        for threads in [2, 3, 4, 8] {
            assert!(run(&CpuKernels::with_threads(threads)) == want, "{types:?}: {threads} threads and one differ");
        }
        let (changed, labels) = want.last().unwrap();
        assert_eq!(*changed, 0, "{types:?}: no fixed point in {} iterations", want.len());
        let linked = (0..n as u32).filter(|&v| view.neighbors(v).iter().any(|&u| u != v)).count();
        assert!(want[0].0 > linked / 2, "{types:?}: {} of {linked} changed in the first iteration", want[0].0);
        // At the fixed point every node has a label that most of its neighbours' weight
        // votes for.
        for v in 0..n as u32 {
            let mut votes: BTreeMap<u32, f64> = BTreeMap::new();
            for (&u, &w) in view.neighbors(v).iter().zip(view.weights(v)) {
                if u != v {
                    *votes.entry(labels[u as usize]).or_default() += w;
                }
            }
            let most = votes.values().copied().fold(0.0, f64::max);
            assert!(votes.is_empty() || votes.get(&labels[v as usize]) == Some(&most), "{types:?}: node {v}");
        }
        let communities: BTreeSet<u32> = labels.iter().copied().collect();
        let alone = n - linked;
        assert!(communities.len() > 1 && communities.len() < alone + linked / 2, "{types:?}: {} communities", communities.len());
    }
}

#[test]
fn louvain_is_the_same_on_any_number_of_threads() {
    let f = fixture();
    let n = f.csr.node_count();
    let start: Vec<u32> = (0..n as u32).collect();
    for types in [vec![], vec!["A".to_string()], vec!["B".to_string()]] {
        let ids = f.csr.type_ids(&types);
        // The levels and their modularities as bits, and the first level's local moving
        // and aggregated graph.
        let run = |k: &CpuKernels| {
            let view = UndirectedGraph::build(&f.csr, &ids, None, k);
            let r = louvain::louvain(k, &view, &start, &LouvainSettings::default(), &|| Ok(())).unwrap();
            let mut community = start.clone();
            let classes = move_classes(k, &view);
            let moved =
                k.louvain_local_moving(&view, &classes, &mut community, &LouvainSettings::default(), &|| Ok(())).unwrap();
            dense_communities(&mut community);
            let g = k.aggregate_communities(&view, &community);
            let rows: Vec<(Vec<u32>, Vec<u64>, u64)> = (0..g.node_count() as u32)
                .map(|c| (g.neighbors(c).to_vec(), g.weights(c).iter().map(|w| w.to_bits()).collect(), g.strength(c).to_bits()))
                .collect();
            let q: Vec<u64> = r.modularities.iter().map(|q| q.to_bits()).collect();
            let moved = (moved.passes, moved.moves, moved.gain.to_bits(), moved.modularity.to_bits());
            (r.levels, q, moved, rows, g.total_weight().to_bits())
        };
        let want = run(&CpuKernels::with_threads(1));
        for threads in [2, 3, 4, 8] {
            assert!(run(&CpuKernels::with_threads(threads)) == want, "{types:?}: {threads} threads and one differ");
        }
        // Each level joins whole communities of the one before, and gains modularity.
        let (levels, q, ..) = &want;
        for l in 1..levels.len() {
            let mut joined: BTreeMap<u32, u32> = BTreeMap::new();
            for i in 0..n {
                assert_eq!(*joined.entry(levels[l - 1][i]).or_insert(levels[l][i]), levels[l][i], "{types:?}: level {l}");
            }
            assert!(f64::from_bits(q[l]) > f64::from_bits(q[l - 1]), "{types:?}: level {l}");
        }
        let communities: BTreeSet<u32> = levels.last().unwrap().iter().copied().collect();
        let modularity = f64::from_bits(*q.last().unwrap());
        let what = format!("{types:?}: {} communities, modularity {modularity}", communities.len());
        assert!(levels.len() > 1 && communities.len() > 1 && modularity > 0.3, "{what}");
    }
}

#[test]
fn leiden_is_the_same_on_any_number_of_threads() {
    let f = fixture();
    let n = f.csr.node_count();
    let start: Vec<u32> = (0..n as u32).collect();
    for types in [vec![], vec!["A".to_string()], vec!["B".to_string()]] {
        let ids = f.csr.type_ids(&types);
        // The levels and their modularities as bits, and the first level's refinement.
        let run = |k: &CpuKernels| {
            let view = UndirectedGraph::build(&f.csr, &ids, None, k);
            let settings = LeidenSettings { theta: 0.2, random_seed: 11, ..LeidenSettings::default() };
            let r = leiden::leiden(k, &view, &start, &settings, &|| Ok(())).unwrap();
            let mut community = start.clone();
            let classes = move_classes(k, &view);
            k.louvain_local_moving(&view, &classes, &mut community, &settings.louvain, &|| Ok(())).unwrap();
            let refined = k.leiden_refinement(&view, &community, &settings, 4);
            let q: Vec<u64> = r.modularities.iter().map(|q| q.to_bits()).collect();
            (r.levels, q, refined.refined, refined.merges, refined.modularity.to_bits())
        };
        let want = run(&CpuKernels::with_threads(1));
        for threads in [2, 3, 4, 8] {
            assert!(run(&CpuKernels::with_threads(threads)) == want, "{types:?}: {threads} threads and one differ");
        }
        // Each level joins whole communities of the one before.
        let (levels, q, _, merges, _) = &want;
        for l in 1..levels.len() {
            let mut joined: BTreeMap<u32, u32> = BTreeMap::new();
            for i in 0..n {
                assert_eq!(
                    *joined.entry(levels[l - 1][i]).or_insert(levels[l][i]),
                    levels[l][i],
                    "{types:?}: level {l}"
                );
            }
        }
        let communities: BTreeSet<u32> = levels.last().unwrap().iter().copied().collect();
        let modularity = f64::from_bits(*q.last().unwrap());
        let what = format!("{types:?}: {} communities, modularity {modularity}, {merges} merges", communities.len());
        assert!(levels.len() > 1 && communities.len() > 1 && modularity > 0.3 && *merges > 0, "{what}");
    }
}

/// k-means assignments of a vector per node (its `id`, `x` and `y`), the nearest of 80
/// centroids: the same on any number of threads, and the nearest by a scan of every
/// centroid in f64.
#[test]
fn kmeans_assignment_is_the_same_on_any_number_of_threads() {
    let f = fixture();
    let n = f.csr.node_count();
    let num = |c: &Column, i: u32| c.get(i).map_or(0.0, |v| match v {
        graphbuff::Num::Int(i) => i as f64,
        graphbuff::Num::Float(x) => x,
    });
    let vectors: Vec<f32> = (0..n as u32)
        .flat_map(|i| [(i % 97) as f32, num(&f.x, i) as f32, num(&f.y, i) as f32 / 3.0])
        .collect();
    let mut units = vectors.clone();
    for u in units.as_chunks_mut::<3>().0 {
        let norm = u.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        u.iter_mut().for_each(|x| *x = if norm > 0.0 { (f64::from(*x) / norm) as f32 } else { 1.0 });
    }
    for (v, metric) in [(&vectors, KMeansMetric::Euclidean), (&units, KMeansMetric::Cosine)] {
        let centroids: Vec<f32> = v.as_chunks::<3>().0.iter().step_by(n / 80).take(80).flatten().copied().collect();
        assert_eq!(centroids.len(), 240);
        let want = CpuKernels::with_threads(1).kmeans_assign(v, 3, &centroids, metric);
        for threads in [2, 3, 4, 8] {
            let got = CpuKernels::with_threads(threads).kmeans_assign(v, 3, &centroids, metric);
            assert!(got == want, "{metric:?}: {threads} threads and one differ");
        }
        if metric == KMeansMetric::Euclidean {
            for (i, x) in v.as_chunks::<3>().0.iter().enumerate() {
                let d = |c: &[f32]| c.iter().zip(x).map(|(c, x)| (f64::from(*x) - f64::from(*c)).powi(2)).sum::<f64>();
                let best = centroids.as_chunks::<3>().0.iter().map(|c| d(c)).fold(f64::INFINITY, f64::min);
                let first = centroids.as_chunks::<3>().0.iter().position(|c| d(c) == best).unwrap();
                assert_eq!((want.0[i] as usize, want.1[i]), (first, best), "node {i}");
            }
        }
    }
}

#[test]
fn bfs_matches_variable_length_reach() {
    let f = fixture();
    let k = CpuKernels::new();
    let both = f.csr.type_ids(&[]);
    for (start, dir, arrow) in [(0u32, Direction::Outgoing, "->"), (17, Direction::Both, "-")] {
        let depth = k.bfs(&f.csr, &[start], dir, &both, 3);
        let got: BTreeSet<NodeId> = (0..NODES as u32)
            .filter(|&i| i != start && depth[i as usize] <= 3)
            .map(|i| f.csr.node_id(i))
            .collect();
        let q = format!(
            "MATCH (s)-[*1..3]{}(m) WHERE id(s) = {} AND m <> s RETURN DISTINCT id(m)",
            arrow,
            f.csr.node_id(start).0
        );
        let want: BTreeSet<NodeId> = rows(&f.db, &q)
            .iter()
            .map(|r| match r[0] {
                ResultValue::Int(i) => NodeId(i as u64),
                ref v => panic!("{v:?}"),
            })
            .collect();
        assert_eq!(got, want, "{q}");
    }
}
