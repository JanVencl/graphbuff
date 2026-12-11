//! Graph algorithm procedures against reference implementations over the edge
//! list Cypher returns, and against Cypher itself where it can say the same thing.

use std::cmp::Reverse;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use graphbuff::{BoxedStore, CpuKernels, Database, Error, GraphStore, MemoryGraph, NodeId, ResultValue, StorageMode};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "graphbuff-algotest-{}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rows<S: GraphStore>(db: &Database<S>, q: &str) -> Vec<Vec<ResultValue>> {
    db.execute(q).unwrap_or_else(|e| panic!("{q}: {e}")).rows
}

fn int(v: &ResultValue) -> i64 {
    match v {
        ResultValue::Int(i) => *i,
        v => panic!("not an integer: {v:?}"),
    }
}

fn float(v: &ResultValue) -> f64 {
    match v {
        ResultValue::Float(f) => *f,
        v => panic!("not a float: {v:?}"),
    }
}

/// Relationships: start id, end id, type.
type Rels = [(i64, i64, String)];

/// Several components, self-loops, parallel and two-way relationships, two types, a few
/// isolated nodes, some deletes. Every node is an `N`; even `id`s are also `X`, multiples
/// of 3 also `Y`.
fn load<S: GraphStore>(db: &Database<S>) {
    rows(db, "UNWIND range(0, 199) AS i CREATE (:N {id: i})");
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let mut rels = Vec::new();
    for _ in 0..500 {
        // Mostly inside blocks of 40 ids, so there are several components.
        let a = next(190);
        let b = match next(12) {
            0 => a,
            1 => next(190),
            _ => a / 40 * 40 + next(40).min(189 - a / 40 * 40),
        };
        let t = if next(3) == 0 { "B" } else { "A" };
        rels.push(format!("[{a},{b},'{t}']"));
    }
    for t in ["A", "B"] {
        rows(
            db,
            &format!(
                "UNWIND [{}] AS r WITH r WHERE r[2] = '{t}' \
                 MATCH (a:N {{id: r[0]}}), (b:N {{id: r[1]}}) CREATE (a)-[:{t}]->(b)",
                rels.join(",")
            ),
        );
    }
    rows(db, "MATCH (n:N) WHERE n.id % 23 = 4 DETACH DELETE n");
    rows(db, "MATCH (n:N) WHERE n.id % 2 = 0 SET n:X");
    rows(db, "MATCH (n:N) WHERE n.id % 3 = 0 SET n:Y");
}

/// Nodes (by id) and relationships (start, end, type), from Cypher.
fn edges<S: GraphStore>(db: &Database<S>) -> (Vec<i64>, Vec<(i64, i64, String)>) {
    let nodes = rows(db, "MATCH (n) RETURN id(n) ORDER BY id(n)").iter().map(|r| int(&r[0])).collect();
    let rels = rows(db, "MATCH (a)-[r]->(b) RETURN id(a), id(b), type(r)")
        .iter()
        .map(|r| {
            let ResultValue::String(t) = &r[2] else { panic!() };
            (int(&r[0]), int(&r[1]), t.to_string())
        })
        .collect();
    (nodes, rels)
}

/// The labels of every node, by id, from Cypher.
fn labels<S: GraphStore>(db: &Database<S>) -> BTreeMap<i64, Vec<String>> {
    rows(db, "MATCH (n) RETURN id(n), labels(n)")
        .iter()
        .map(|r| {
            let ResultValue::List(labels) = &r[1] else { panic!() };
            let labels = labels.iter().map(|l| if let ResultValue::String(l) = l { l.to_string() } else { panic!() });
            (int(&r[0]), labels.collect())
        })
        .collect()
}

/// The subgraph induced by `keep`: its nodes, and the relationships with both ends in it.
fn induced(nodes: &[i64], rels: &Rels, keep: &BTreeSet<i64>) -> (Vec<i64>, Vec<(i64, i64, String)>) {
    (
        nodes.iter().copied().filter(|n| keep.contains(n)).collect(),
        rels.iter().filter(|(a, b, _)| keep.contains(a) && keep.contains(b)).cloned().collect(),
    )
}

/// node id → value, from `CALL proc YIELD node, <field>`.
fn per_node<S: GraphStore>(db: &Database<S>, call: &str, field: &str) -> BTreeMap<i64, ResultValue> {
    rows(db, &format!("{call} YIELD node, {field} RETURN id(node), {field}"))
        .into_iter()
        .map(|mut r| (int(&r[0]), r.remove(1)))
        .collect()
}

/// node id → integer, from `CALL proc YIELD node, <field>`.
fn per_node_int<S: GraphStore>(db: &Database<S>, call: &str, field: &str) -> BTreeMap<i64, i64> {
    per_node(db, call, field).iter().map(|(n, v)| (*n, int(v))).collect()
}

/// Hops from each node: (from, to) pairs for `orientation` and `types` (empty = all).
fn hops(rels: &Rels, types: &[&str], orientation: &str) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for (a, b, t) in rels {
        if !types.is_empty() && !types.contains(&t.as_str()) {
            continue;
        }
        match orientation {
            "NATURAL" => out.push((*a, *b)),
            "REVERSE" => out.push((*b, *a)),
            _ => {
                out.push((*a, *b));
                if a != b {
                    out.push((*b, *a));
                }
            }
        }
    }
    out
}

/// PageRank, the formula iterated over `hops`.
fn page_rank_ref(nodes: &[i64], hops: &[(i64, i64)], damping: f64, max: usize) -> HashMap<i64, f64> {
    let mut degree: HashMap<i64, f64> = HashMap::new();
    for (a, _) in hops {
        *degree.entry(*a).or_default() += 1.0;
    }
    let mut score: HashMap<i64, f64> = nodes.iter().map(|n| (*n, 1.0 - damping)).collect();
    for _ in 0..max {
        let mut next: HashMap<i64, f64> = nodes.iter().map(|n| (*n, 0.0)).collect();
        for (a, b) in hops {
            *next.get_mut(b).unwrap() += score[a] / degree[a];
        }
        let moved = nodes.iter().map(|n| ((1.0 - damping + damping * next[n]) - score[n]).abs()).fold(0.0, f64::max);
        for n in nodes {
            score.insert(*n, 1.0 - damping + damping * next[n]);
        }
        if moved <= 1e-7 {
            break;
        }
    }
    score
}

/// Weakly connected components: per node, the smallest id it reaches over `types` in
/// either direction.
fn wcc_ref(nodes: &[i64], rels: &Rels, types: &[&str]) -> BTreeMap<i64, i64> {
    let mut adj: HashMap<i64, Vec<i64>> = HashMap::new();
    for (a, b) in hops(rels, types, "UNDIRECTED") {
        adj.entry(a).or_default().push(b);
    }
    let reach = |n: i64| {
        let mut seen = BTreeSet::from([n]);
        let mut queue = VecDeque::from([n]);
        while let Some(x) = queue.pop_front() {
            for &y in adj.get(&x).into_iter().flatten() {
                if seen.insert(y) {
                    queue.push_back(y);
                }
            }
        }
        *seen.first().unwrap()
    };
    nodes.iter().map(|&n| (n, reach(n))).collect()
}

/// Triangles through each node, as an undirected simple graph.
fn triangles_ref(nodes: &[i64], rels: &Rels) -> BTreeMap<i64, i64> {
    let mut adj: HashMap<i64, BTreeSet<i64>> = HashMap::new();
    for (a, b) in hops(rels, &[], "UNDIRECTED") {
        if a != b {
            adj.entry(a).or_default().insert(b);
        }
    }
    let mut count: BTreeMap<i64, i64> = nodes.iter().map(|n| (*n, 0)).collect();
    for (&a, na) in &adj {
        for &b in na.range(a + 1..) {
            for &c in adj[&b].range(b + 1..) {
                if na.contains(&c) {
                    for x in [a, b, c] {
                        *count.get_mut(&x).unwrap() += 1;
                    }
                }
            }
        }
    }
    count
}

/// Breadth-first search from `sources` over `hops`, up to `max_depth`: (node, depth),
/// nearest first, then by id.
fn bfs_ref(sources: &[i64], hops: &[(i64, i64)], max_depth: i64) -> Vec<(i64, i64)> {
    let mut adj: HashMap<i64, Vec<i64>> = HashMap::new();
    for (a, b) in hops {
        adj.entry(*a).or_default().push(*b);
    }
    let mut depth: BTreeMap<i64, i64> = sources.iter().map(|s| (*s, 0)).collect();
    let mut frontier: Vec<i64> = depth.keys().copied().collect();
    let mut d = 0;
    while !frontier.is_empty() && d < max_depth {
        d += 1;
        let mut next = Vec::new();
        for x in frontier {
            for &y in adj.get(&x).into_iter().flatten() {
                if let Entry::Vacant(e) = depth.entry(y) {
                    e.insert(d);
                    next.push(y);
                }
            }
        }
        frontier = next;
    }
    let mut out: Vec<(i64, i64)> = depth.into_iter().collect();
    out.sort_by_key(|&(n, d)| (d, n));
    out
}

/// The undirected simple graph over `types` (empty = all): every node's neighbours, itself
/// left out.
fn simple_graph(nodes: &[i64], rels: &Rels, types: &[&str]) -> BTreeMap<i64, BTreeSet<i64>> {
    let mut adj: BTreeMap<i64, BTreeSet<i64>> = nodes.iter().map(|n| (*n, BTreeSet::new())).collect();
    for (a, b) in hops(rels, types, "UNDIRECTED") {
        if a != b {
            adj.get_mut(&a).unwrap().insert(b);
        }
    }
    adj
}

/// The local clustering coefficient of each node of the simple graph over `types`: the
/// share of its pairs of neighbours that are neighbours too, 0 with fewer than two.
fn clustering_ref(nodes: &[i64], rels: &Rels, types: &[&str]) -> BTreeMap<i64, f64> {
    let adj = simple_graph(nodes, rels, types);
    let coefficient = |n: &i64| {
        let nb = &adj[n];
        let d = nb.len() as u64;
        let linked = nb.iter().map(|b| nb.range(b + 1..).filter(|c| adj[b].contains(c)).count() as u64).sum::<u64>();
        if d < 2 { 0.0 } else { (2 * linked) as f64 / (d * (d - 1)) as f64 }
    };
    nodes.iter().map(|n| (*n, coefficient(n))).collect()
}

/// node id → local clustering coefficient, from `algo.localClusteringCoefficient(cfg)`.
fn clustering<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, f64> {
    let call = format!("CALL algo.localClusteringCoefficient({cfg})");
    per_node(db, &call, "localClusteringCoefficient").into_iter().map(|(n, c)| (n, float(&c))).collect()
}

/// The core value of each node of the simple graph over `types`, by peeling: a node of the
/// smallest degree left goes, its core value the largest such degree so far.
fn kcore_ref(nodes: &[i64], rels: &Rels, types: &[&str]) -> BTreeMap<i64, i64> {
    let mut adj = simple_graph(nodes, rels, types);
    let mut left: BTreeSet<(usize, i64)> = adj.iter().map(|(n, nb)| (nb.len(), *n)).collect();
    let (mut core, mut k) = (BTreeMap::new(), 0);
    while let Some((d, v)) = left.pop_first() {
        k = k.max(d as i64);
        core.insert(v, k);
        for u in adj.remove(&v).unwrap() {
            let nb = adj.get_mut(&u).unwrap();
            left.remove(&(nb.len(), u));
            nb.remove(&v);
            left.insert((nb.len(), u));
        }
    }
    core
}

/// node id → core value, from `algo.kcore(cfg)`.
fn kcore<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, i64> {
    per_node_int(db, &format!("CALL algo.kcore({cfg})"), "coreValue")
}

/// The next number of SplitMix64 (Vigna's `splitmix64.c`) from `state`.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Greedy colouring of the simple graph over `types`, one node at a time: by degree,
/// highest first, then by a SplitMix64 draw from `seed` (one per node, in id order),
/// highest first, then by id. Each node takes the smallest colour its neighbours coloured
/// before it do not have.
fn coloring_ref(nodes: &[i64], rels: &Rels, types: &[&str], seed: i64) -> BTreeMap<i64, i64> {
    let adj = simple_graph(nodes, rels, types);
    let mut state = seed as u64;
    let draws: HashMap<i64, u64> = nodes.iter().map(|&n| (n, splitmix64(&mut state))).collect();
    let mut order = nodes.to_vec();
    order.sort_by_key(|n| (Reverse((adj[n].len(), draws[n])), *n));
    let mut color = BTreeMap::new();
    for n in order {
        let taken: BTreeSet<i64> = adj[&n].iter().filter_map(|m| color.get(m).copied()).collect();
        color.insert(n, (0..).find(|c| !taken.contains(c)).unwrap());
    }
    color
}

/// Checks that `color` colours every node of the simple graph over `types`, differently
/// from each neighbour, with colours 0..k (no gaps), k at most the largest degree + 1.
/// Returns k.
fn check_coloring(what: &str, nodes: &[i64], rels: &Rels, types: &[&str], color: &BTreeMap<i64, i64>) -> i64 {
    let adj = simple_graph(nodes, rels, types);
    assert!(color.keys().eq(nodes), "{what}: one colour per node");
    for (a, neighbours) in &adj {
        for b in neighbours {
            assert_ne!(color[a], color[b], "{what}: neighbours {a} and {b} have the same colour");
        }
    }
    let used: BTreeSet<i64> = color.values().copied().collect();
    let k = used.len() as i64;
    assert!(used.iter().copied().eq(0..k), "{what}: gaps in the colours {used:?}");
    let max_degree = adj.values().map(BTreeSet::len).max().unwrap_or(0) as i64;
    assert!(k <= max_degree + 1, "{what}: {k} colours, largest degree {max_degree}");
    k
}

fn check<S: GraphStore>(db: &Database<S>) {
    gpu_backend(db);
    load(db);
    let (nodes, rels) = edges(db);

    // PageRank, against the formula iterated over the edge list.
    for (types, orientation, cfg) in [
        (vec![], "NATURAL", "{}".to_string()),
        (vec!["A"], "REVERSE", "{relationshipTypes: 'A', orientation: 'REVERSE', maxIterations: 30}".to_string()),
        (vec!["A", "B"], "UNDIRECTED", "{relationshipTypes: ['A', 'B'], orientation: 'undirected', dampingFactor: 0.5}".to_string()),
    ] {
        let damping = if orientation == "UNDIRECTED" { 0.5 } else { 0.85 };
        let max = if orientation == "REVERSE" { 30 } else { 20 };
        let score = page_rank_ref(&nodes, &hops(&rels, &types, orientation), damping, max);
        let got = per_node(db, &format!("CALL algo.pageRank({cfg})"), "score");
        assert_eq!(got.len(), nodes.len());
        for (n, s) in &got {
            assert!((float(s) - score[n]).abs() < 1e-9, "{cfg}: node {n}: {s:?} vs {}", score[n]);
        }
    }

    // Weakly connected components: the smallest id reachable over any relationship.
    for (types, cfg) in [(vec![], ""), (vec!["B"], "{relationshipTypes: ['B']}")] {
        let got = per_node_int(db, &format!("CALL algo.wcc({cfg})"), "componentId");
        assert_eq!(got, wcc_ref(&nodes, &rels, &types), "{cfg}");
        let components = rows(db, &format!("CALL algo.wcc({cfg}) YIELD componentId RETURN count(DISTINCT componentId)"));
        assert!(int(&components[0][0]) > 4, "{cfg}: {components:?}");
    }

    // Triangles, against Cypher (distinct node triples, any direction, no self-loops) and
    // the reference.
    let cypher: BTreeMap<i64, i64> = rows(
        db,
        "MATCH (a)--(b)--(c)--(a) WHERE id(a) < id(b) AND id(b) < id(c) \
         WITH DISTINCT a, b, c UNWIND [a, b, c] AS n RETURN id(n), count(*)",
    )
    .iter()
    .map(|r| (int(&r[0]), int(&r[1])))
    .collect();
    let got = per_node_int(db, "CALL algo.triangleCount()", "triangleCount");
    let reference = triangles_ref(&nodes, &rels);
    for &n in &nodes {
        assert_eq!(got[&n], cypher.get(&n).copied().unwrap_or(0), "triangles at {n}");
        assert_eq!(reference[&n], got[&n], "reference triangles at {n}");
    }
    assert!(cypher.values().sum::<i64>() > 30);

    // Local clustering coefficients: 2T / (d(d-1)) from the triangle counts above and
    // Cypher's count of distinct neighbours, and the reference over the edge list.
    let degree: BTreeMap<i64, i64> =
        rows(db, "MATCH (n) OPTIONAL MATCH (n)--(m) WHERE m <> n RETURN id(n), count(DISTINCT m)")
            .iter()
            .map(|r| (int(&r[0]), int(&r[1])))
            .collect();
    let got = clustering(db, "");
    assert_eq!(got.len(), nodes.len());
    for &n in &nodes {
        let (t, d) = (cypher.get(&n).copied().unwrap_or(0), degree[&n]);
        let want = if d < 2 { 0.0 } else { (2 * t) as f64 / (d * (d - 1)) as f64 };
        assert_eq!(got[&n], want, "clustering at {n}: {t} triangles, {d} neighbours");
    }
    assert!(got.values().filter(|c| **c > 0.0 && **c < 1.0).count() > 10, "{got:?}");
    assert_eq!(got, clustering_ref(&nodes, &rels, &[]));
    for (types, cfg) in [
        (vec!["A"], "{relationshipTypes: 'A', orientation: 'REVERSE'}"),
        (vec!["B", "A"], "{relationshipTypes: ['B', 'A', 'B'], orientation: 'NATURAL'}"),
        (vec!["B"], "{relationshipTypes: 'B'}"),
        (vec!["Missing"], "{relationshipTypes: 'Missing', orientation: 'UNDIRECTED'}"),
    ] {
        assert_eq!(clustering(db, cfg), clustering_ref(&nodes, &rels, &types), "{cfg}");
    }

    // Core values, against the reference over the edge list, in any orientation.
    let got = kcore(db, "");
    assert_eq!(got.len(), nodes.len());
    assert_eq!(got, kcore_ref(&nodes, &rels, &[]));
    let values: BTreeSet<i64> = got.values().copied().collect();
    assert!(values.len() > 3 && values.contains(&0), "{values:?}");
    for (types, cfg) in [
        (vec!["A"], "{relationshipTypes: 'A', orientation: 'REVERSE'}"),
        (vec!["B", "A"], "{relationshipTypes: ['B', 'A', 'B'], orientation: 'NATURAL'}"),
        (vec!["B"], "{relationshipTypes: 'B', orientation: 'UNDIRECTED'}"),
        (vec!["Missing"], "{relationshipTypes: 'Missing'}"),
    ] {
        assert_eq!(kcore(db, cfg), kcore_ref(&nodes, &rels, &types), "{cfg}");
    }

    // BFS: hop distances, against shortestPath and the reference.
    let start = nodes[1];
    let got = rows(db, &format!("MATCH (s) WHERE id(s) = {start} CALL algo.bfs(s, {{maxDepth: 3}}) YIELD node, depth RETURN id(node), depth"));
    let want = rows(
        db,
        &format!(
            "MATCH (s), (m) WHERE id(s) = {start} AND m <> s MATCH p = shortestPath((s)-[*..3]->(m)) \
             RETURN id(m), length(p) ORDER BY length(p), id(m)"
        ),
    );
    assert_eq!(got[0], [ResultValue::Int(start), ResultValue::Int(0)]);
    assert_eq!(&got[1..], &want[..]);
    assert!(want.len() > 5);
    let reference = bfs_ref(&[start], &hops(&rels, &[], "NATURAL"), 3);
    assert_eq!(got.iter().map(|r| (int(&r[0]), int(&r[1]))).collect::<Vec<_>>(), reference);
    let undirected = rows(db, &format!("MATCH (s) WHERE id(s) IN [{start}, {}] WITH collect(s) AS s CALL algo.bfs(s, {{orientation: 'UNDIRECTED', relationshipTypes: 'A'}}) YIELD depth RETURN max(depth), count(*)", nodes[2]));
    assert!(int(&undirected[0][1]) > want.len() as i64);

    check_k1coloring(db, &nodes, &rels);
    check_node_labels(db, &nodes, &rels);
    check_consecutive_ids(db);
    check_quality(db);
}

/// `algo.k1coloring`: the reference colouring of the chosen types with the chosen seed, the
/// same on a second run, whatever the orientation.
fn check_k1coloring<S: GraphStore>(db: &Database<S>, nodes: &[i64], rels: &Rels) {
    let mut by_seed = BTreeMap::new();
    for (types, seed, cfg) in [
        (vec![], 0, ""),
        (vec![], 0, "{randomSeed: 0, orientation: 'REVERSE'}"),
        (vec!["A"], 0, "{relationshipTypes: 'A', orientation: 'NATURAL'}"),
        (vec!["A", "B"], 42, "{relationshipTypes: ['B', 'A'], randomSeed: 42}"),
        (vec!["B"], -7, "{relationshipTypes: 'B', randomSeed: -7, orientation: 'UNDIRECTED'}"),
        (vec!["Missing"], 3, "{relationshipTypes: 'Missing', randomSeed: 3}"),
        (vec![], 1, "{randomSeed: 1}"),
        (vec![], -1, "{randomSeed: -1}"),
        (vec![], i64::MAX, "{randomSeed: 9223372036854775807}"),
    ] {
        let call = format!("CALL algo.k1coloring({cfg})");
        let got = per_node_int(db, &call, "color");
        assert_eq!(got, coloring_ref(nodes, rels, &types, seed), "{cfg}");
        let colours = check_coloring(cfg, nodes, rels, &types, &got);
        assert_eq!(per_node_int(db, &call, "color"), got, "{cfg}: a second run");
        if types.is_empty() {
            // The graph has triangles.
            assert!(colours >= 3, "{cfg}: {colours} colours");
            by_seed.insert(seed, got);
        }
    }
    // Each seed colours the graph its own way.
    let distinct: BTreeSet<&BTreeMap<i64, i64>> = by_seed.values().collect();
    assert_eq!(distinct.len(), by_seed.len(), "seeds {:?}", by_seed.keys());
}

/// `nodeLabels`: each algorithm on the subgraph induced by the nodes with any of the
/// labels, against the references over the induced edge list.
fn check_node_labels<S: GraphStore>(db: &Database<S>, nodes: &[i64], rels: &Rels) {
    let labels = labels(db);
    // BFS sources by `id`: 1 is only an N, 2 an X, 3 a Y, 6 both.
    let ids: BTreeMap<i64, i64> = rows(db, "MATCH (n:N) RETURN n.id, id(n)").iter().map(|r| (int(&r[0]), int(&r[1]))).collect();
    let sources: Vec<i64> = [1, 2, 3, 6].iter().map(|i| ids[i]).collect();
    let (mut triangles, mut left_out) = (0, 0);
    for (want, cfg) in [
        (vec!["X"], "nodeLabels: 'X'"),
        (vec!["X", "Y"], "nodeLabels: ['Y', 'X', 'Y']"),
        (vec!["N"], "nodeLabels: 'N'"),
        (vec![], "nodeLabels: '*'"),
        (vec![], "nodeLabels: ['X', '*']"),
        (vec![], "nodeLabels: []"),
        (vec![], "nodeLabels: null"),
        (vec!["Missing"], "nodeLabels: 'Missing'"),
        (vec!["Missing", "Y"], "nodeLabels: ['Missing', 'Y']"),
    ] {
        let keep: BTreeSet<i64> =
            nodes.iter().copied().filter(|n| want.is_empty() || labels[n].iter().any(|l| want.contains(&l.as_str()))).collect();
        let (sub, sub_rels) = induced(nodes, rels, &keep);

        let score = page_rank_ref(&sub, &hops(&sub_rels, &[], "NATURAL"), 0.85, 20);
        let got = per_node(db, &format!("CALL algo.pageRank({{{cfg}}})"), "score");
        assert_eq!(got.len(), sub.len(), "{cfg}: PageRank");
        for (n, s) in &got {
            assert!((float(s) - score[n]).abs() < 1e-9, "{cfg}: PageRank of node {n}: {s:?} vs {}", score[n]);
        }

        let got = per_node_int(db, &format!("CALL algo.wcc({{{cfg}, relationshipTypes: 'A'}})"), "componentId");
        assert_eq!(got, wcc_ref(&sub, &sub_rels, &["A"]), "{cfg}: components");

        let got = per_node_int(db, &format!("CALL algo.triangleCount({{{cfg}}})"), "triangleCount");
        assert_eq!(got, triangles_ref(&sub, &sub_rels), "{cfg}: triangles");
        triangles += got.values().sum::<i64>();

        let got = clustering(db, &format!("{{{cfg}}}"));
        assert_eq!(got, clustering_ref(&sub, &sub_rels, &[]), "{cfg}: clustering");
        let got = clustering(db, &format!("{{{cfg}, relationshipTypes: 'A'}}"));
        assert_eq!(got, clustering_ref(&sub, &sub_rels, &["A"]), "{cfg}: clustering of A");

        let got = per_node_int(db, &format!("CALL algo.k1coloring({{{cfg}, relationshipTypes: 'A', randomSeed: 5}})"), "color");
        assert_eq!(got, coloring_ref(&sub, &sub_rels, &["A"], 5), "{cfg}: colouring");

        assert_eq!(kcore(db, &format!("{{{cfg}}}")), kcore_ref(&sub, &sub_rels, &[]), "{cfg}: core values");
        assert_eq!(kcore(db, &format!("{{{cfg}, relationshipTypes: 'B'}}")), kcore_ref(&sub, &sub_rels, &["B"]), "{cfg}: core values of B");

        // Sources outside the subgraph are left out.
        let inside: Vec<i64> = sources.iter().copied().filter(|s| keep.contains(s)).collect();
        left_out += sources.len() - inside.len();
        let got: Vec<(i64, i64)> = rows(
            db,
            &format!(
                "MATCH (s) WHERE id(s) IN {sources:?} WITH collect(s) AS s \
                 CALL algo.bfs(s, {{{cfg}, orientation: 'UNDIRECTED', maxDepth: 4}}) \
                 YIELD node, depth RETURN id(node), depth"
            ),
        )
        .iter()
        .map(|r| (int(&r[0]), int(&r[1])))
        .collect();
        assert_eq!(got, bfs_ref(&inside, &hops(&sub_rels, &[], "UNDIRECTED"), 4), "{cfg}: BFS");
        assert!(got.len() > inside.len() || inside.is_empty(), "{cfg}: BFS reached {got:?}");
    }
    assert!(triangles > 0 && left_out > 0, "{triangles} triangles, {left_out} sources left out");
}

/// Relationships with a weight: start id, end id, type, weight (`None`: no value).
type WeightedRels = [(i64, i64, String, Option<f64>)];

/// Relationships with their property `key` as weight, from Cypher.
fn weighted_edges<S: GraphStore>(db: &Database<S>, key: &str) -> Vec<(i64, i64, String, Option<f64>)> {
    rows(db, &format!("MATCH (a)-[r]->(b) RETURN id(a), id(b), type(r), r.{key}"))
        .iter()
        .map(|r| {
            let ResultValue::String(t) = &r[2] else { panic!() };
            let w = match r[3] {
                ResultValue::Null => None,
                ResultValue::Int(i) => Some(i as f64),
                ref v => Some(float(v)),
            };
            (int(&r[0]), int(&r[1]), t.to_string(), w)
        })
        .collect()
}

/// Node id → property `key`, for the nodes where it is an integer, from Cypher.
fn int_property<S: GraphStore>(db: &Database<S>, key: &str) -> BTreeMap<i64, i64> {
    rows(db, &format!("MATCH (n) RETURN id(n), n.{key}"))
        .iter()
        .filter_map(|r| match r[1] {
            ResultValue::Int(c) => Some((int(&r[0]), c)),
            _ => None,
        })
        .collect()
}

/// Per community id: the weight of the relationships with both ends in it (L), the sum of
/// its nodes' strengths (d) and the weight of those with one end in it (cut).
type CommunitySums = BTreeMap<i64, [f64; 3]>;

/// The sums for `community` (node id → community; negative, or no entry: none) over `rels`
/// of `types` (empty = all), each weighing its weight (1 without one, or without
/// `weighted`), and the total weight m.
fn quality_ref(community: &BTreeMap<i64, i64>, rels: &WeightedRels, types: &[&str], weighted: bool) -> (CommunitySums, f64) {
    let mut sums: CommunitySums = community.values().filter(|c| **c >= 0).map(|c| (*c, [0.0; 3])).collect();
    let of = |n: &i64| community.get(n).copied().filter(|c| *c >= 0);
    let mut m = 0.0;
    for (a, b, t, w) in rels {
        if !types.is_empty() && !types.contains(&t.as_str()) {
            continue;
        }
        let w = if weighted { w.unwrap_or(1.0) } else { 1.0 };
        m += w;
        let ends = [of(a), of(b)];
        for c in ends.iter().flatten() {
            sums.get_mut(c).unwrap()[1] += w;
        }
        match ends {
            // Both ends in one community; a self-loop once.
            [Some(x), Some(y)] if x == y => sums.get_mut(&x).unwrap()[0] += w,
            _ => {
                for c in ends.iter().flatten() {
                    sums.get_mut(c).unwrap()[2] += w;
                }
            }
        }
    }
    (sums, m)
}

/// L/m - (d/2m)^2 as (4 m L - d^2) / 4 m^2, from whole numbers: the exact value rounded
/// once. 0 if m is 0.
fn exact_modularity(l: f64, d: f64, m: f64) -> f64 {
    assert!([l, d, m].iter().all(|x| x.fract() == 0.0 && *x < 1e6), "{l}, {d}, {m}");
    let (l, d, m) = (l as i128, d as i128, m as i128);
    if m == 0 { 0.0 } else { (4 * m * l - d * d) as f64 / (4 * m * m) as f64 }
}

/// (communityId, modularity) of `algo.modularity(cfg)`, in its order.
fn modularity_rows<S: GraphStore>(db: &Database<S>, cfg: &str) -> Vec<(i64, f64)> {
    rows(db, &format!("CALL algo.modularity({cfg}) YIELD communityId, modularity RETURN communityId, modularity"))
        .iter()
        .map(|r| (int(&r[0]), float(&r[1])))
        .collect()
}

/// (community, conductance) of `algo.conductance(cfg)`, in its order; `None` for null.
fn conductance_rows<S: GraphStore>(db: &Database<S>, cfg: &str) -> Vec<(i64, Option<f64>)> {
    rows(db, &format!("CALL algo.conductance({cfg}) YIELD community, conductance RETURN community, conductance"))
        .iter()
        .map(|r| (int(&r[0]), if r[1] == ResultValue::Null { None } else { Some(float(&r[1])) }))
        .collect()
}

/// Checks both procedures with `cfg` against the reference `want`: one row per community,
/// ascending. With `exact` (whole-number weights), modularity is the exact value rounded
/// once and conductance cut / d, bit for bit; otherwise both to 1e-12.
fn check_quality_rows<S: GraphStore>(db: &Database<S>, cfg: &str, want: &(CommunitySums, f64), exact: bool) {
    let (sums, m) = want;
    let ids: Vec<i64> = sums.keys().copied().collect();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    let q = modularity_rows(db, cfg);
    assert_eq!(q.iter().map(|r| r.0).collect::<Vec<_>>(), ids, "{cfg}: modularity rows");
    for ((id, got), [l, d, _]) in q.iter().zip(sums.values()) {
        if exact {
            assert_eq!(got.to_bits(), exact_modularity(*l, *d, *m).to_bits(), "{cfg}: modularity of {id}: {got}");
        } else {
            assert!(close(*got, l / m - (d / (2.0 * m)).powi(2)), "{cfg}: modularity of {id}: {got}");
        }
    }
    // The rows add up to the modularity of the whole assignment.
    let total: f64 = q.iter().map(|r| r.1).sum();
    let whole: f64 = sums.values().map(|[l, d, _]| l / m - (d / (2.0 * m)).powi(2)).sum();
    assert!(close(total, if *m == 0.0 { 0.0 } else { whole }), "{cfg}: total {total} vs {whole}");
    let c = conductance_rows(db, cfg);
    assert_eq!(c.iter().map(|r| r.0).collect::<Vec<_>>(), ids, "{cfg}: conductance rows");
    for ((id, got), [_, d, cut]) in c.iter().zip(sums.values()) {
        let want = (*d > 0.0).then(|| cut / d);
        match (got, want) {
            (Some(g), Some(w)) if !exact => assert!(close(*g, w), "{cfg}: conductance of {id}: {g} vs {w}"),
            _ => assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{cfg}: conductance of {id}: {got:?}"),
        }
    }
}

/// `algo.modularity` and `algo.conductance` against the sums over the edge list: blocks of
/// 40 ids as communities, nodes in none (a negative id, no value, a null), a community
/// without relationships, whole and fractional weights with some missing, labelled
/// subgraphs; then the components of `algo.wcc` as communities.
fn check_quality<S: GraphStore>(db: &Database<S>) {
    rows(db, "MATCH (n:N) SET n.community = n.id / 40");
    rows(db, "MATCH (n:N) WHERE n.id % 17 = 3 SET n.community = -1 - n.id % 3");
    rows(db, "MATCH (n:N) WHERE n.id % 13 = 6 REMOVE n.community");
    rows(db, "MATCH (n:N) WHERE n.id % 29 = 11 SET n.community = null");
    // Nodes 190 to 199 have no relationships.
    rows(db, "MATCH (n:N) WHERE n.id >= 195 SET n.community = 1000");
    rows(db, "MATCH ()-[r]->() WHERE id(r) % 5 <> 0 SET r.weight = id(r) % 4");
    rows(db, "MATCH ()-[r]->() WHERE id(r) % 3 <> 0 SET r.share = toFloat(id(r) % 7) / 3.0");
    let labels = labels(db);
    let community = int_property(db, "community");
    let ids: BTreeSet<i64> = community.values().copied().filter(|c| *c >= 0).collect();
    assert_eq!(ids, BTreeSet::from([0, 1, 2, 3, 4, 1000]));
    assert!(community.values().any(|c| *c < 0) && community.len() < labels.len());
    for (want, types, weight, cfg) in [
        (vec![], vec![], None, "{communityProperty: 'community'}"),
        (vec![], vec![], Some("weight"), "{communityProperty: 'community', relationshipWeightProperty: 'weight'}"),
        (
            vec![],
            vec!["A"],
            Some("weight"),
            "{communityProperty: 'community', relationshipTypes: 'A', relationshipWeightProperty: 'weight', \
             orientation: 'REVERSE'}",
        ),
        (vec![], vec!["B"], None, "{communityProperty: 'community', relationshipTypes: ['B'], relationshipWeightProperty: null}"),
        (vec!["X"], vec![], None, "{communityProperty: 'community', nodeLabels: 'X'}"),
        (
            vec!["X", "Y"],
            vec!["A"],
            Some("weight"),
            "{communityProperty: 'community', nodeLabels: ['Y', 'X'], relationshipTypes: 'A', relationshipWeightProperty: 'weight'}",
        ),
        (vec![], vec![], Some("share"), "{communityProperty: 'community', relationshipWeightProperty: 'share'}"),
        (
            vec!["Y"],
            vec!["A", "B"],
            Some("share"),
            "{communityProperty: 'community', nodeLabels: 'Y', relationshipTypes: ['A', 'B'], relationshipWeightProperty: 'share'}",
        ),
        (vec!["Missing"], vec![], None, "{communityProperty: 'community', nodeLabels: 'Missing'}"),
    ] {
        let keep: BTreeSet<i64> =
            labels.iter().filter(|(_, l)| want.is_empty() || l.iter().any(|l| want.contains(&l.as_str()))).map(|(n, _)| *n).collect();
        let rels: Vec<_> =
            weighted_edges(db, weight.unwrap_or("weight")).into_iter().filter(|r| keep.contains(&r.0) && keep.contains(&r.1)).collect();
        let sub: BTreeMap<i64, i64> = community.iter().filter(|(n, _)| keep.contains(n)).map(|(n, c)| (*n, *c)).collect();
        let reference = quality_ref(&sub, &rels, &types, weight.is_some());
        check_quality_rows(db, cfg, &reference, weight != Some("share"));
        if want.is_empty() && types.is_empty() {
            // Community 1000 has no relationships: no share of modularity, no conductance.
            assert!(modularity_rows(db, cfg).contains(&(1000, 0.0)), "{cfg}");
            assert_eq!(conductance_rows(db, cfg).last(), Some(&(1000, None)), "{cfg}");
        }
    }
    // Components as communities: nothing leaves them.
    rows(db, "CALL algo.wcc() YIELD node, componentId SET node.community = componentId");
    let component = int_property(db, "community");
    let (nodes, rels) = edges(db);
    assert_eq!(component, wcc_ref(&nodes, &rels, &[]));
    let reference = quality_ref(&component, &weighted_edges(db, "weight"), &[], true);
    let cfg = "{communityProperty: 'community', relationshipWeightProperty: 'weight'}";
    check_quality_rows(db, cfg, &reference, true);
    let conductance = conductance_rows(db, cfg);
    assert!(conductance.iter().all(|(_, c)| c.is_none_or(|c| c == 0.0)), "{conductance:?}");
    assert!(conductance.iter().any(|(_, c)| c.is_none()) && conductance.iter().any(|(_, c)| c.is_some()));
}

/// `consecutiveIds`: 0, 1, 2, … in the order of each component's smallest node id.
fn check_consecutive_ids<S: GraphStore>(db: &Database<S>) {
    for cfg in ["relationshipTypes: 'B'", "nodeLabels: ['X', 'Y'], relationshipTypes: 'A'"] {
        let plain = per_node_int(db, &format!("CALL algo.wcc({{{cfg}}})"), "componentId");
        let off = per_node_int(db, &format!("CALL algo.wcc({{{cfg}, consecutiveIds: false}})"), "componentId");
        let on = per_node_int(db, &format!("CALL algo.wcc({{{cfg}, consecutiveIds: true}})"), "componentId");
        assert_eq!(off, plain, "{cfg}");
        let smallest: Vec<i64> = plain.values().copied().collect::<BTreeSet<_>>().into_iter().collect();
        assert!(smallest.len() > 4, "{cfg}: {} components", smallest.len());
        let want: BTreeMap<i64, i64> =
            plain.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect();
        assert_eq!(on, want, "{cfg}");
    }
}

#[test]
fn memory_store() {
    check(&Database::open(StorageMode::InMemory).unwrap());
}

#[test]
fn persistent_store() {
    let dir = TempDir::new("persistent");
    check(&Database::<BoxedStore>::open(StorageMode::persistent(&dir.0)).unwrap());
}

#[test]
fn composes_errors_and_transactions() {
    let db = Database::in_memory();
    rows(&db, "CREATE (a:P {n: 'a'})-[:L]->(b:P {n: 'b'})-[:L]->(c:P {n: 'c'})-[:L]->(a), (b)-[:L]->(:P {n: 'd'})");
    let top = rows(&db, "CALL algo.pageRank() YIELD node, score RETURN node.n ORDER BY score DESC LIMIT 2");
    // b gets all of a's score, a all of c's, c and d half of b's each.
    assert_eq!(top, [[ResultValue::String("b".into())], [ResultValue::String("a".into())]]);
    let listed = rows(&db, "CALL dbms.procedures() YIELD name WHERE name STARTS WITH 'algo.' RETURN collect(name)");
    assert_eq!(
        listed[0][0],
        ResultValue::List(
            [
                "algo.bfs",
                "algo.conductance",
                "algo.k1coloring",
                "algo.kcore",
                "algo.localClusteringCoefficient",
                "algo.modularity",
                "algo.pageRank",
                "algo.triangleCount",
                "algo.wcc",
            ]
                .map(|s| ResultValue::String(s.into()))
                .to_vec()
        )
    );
    for (q, msg) in [
        ("CALL algo.wcc({colour: 1})", "unknown setting `colour` (known: nodeLabels, relationshipTypes, orientation, consecutiveIds)"),
        ("CALL algo.pageRank({orientation: 'SIDEWAYS'})", "orientation must be"),
        ("CALL algo.pageRank({dampingFactor: 1.5})", "dampingFactor"),
        ("CALL algo.bfs(1)", "sourceNode must be a node"),
        ("CALL algo.wcc(5)", "algo.wcc: the configuration must be a map, not INTEGER"),
        // Settings of the wrong type.
        ("CALL algo.pageRank({maxIterations: 'many'})", "algo.pageRank: `maxIterations` must be an integer, not STRING"),
        ("CALL algo.pageRank({maxIterations: 2.5})", "`maxIterations` must be an integer, not FLOAT"),
        ("CALL algo.pageRank({dampingFactor: '0.5'})", "`dampingFactor` must be a number, not STRING"),
        ("CALL algo.pageRank({orientation: 1})", "`orientation` must be a string, not INTEGER"),
        ("CALL algo.bfs(null, {maxDepth: true})", "algo.bfs: `maxDepth` must be an integer, not BOOLEAN"),
        ("CALL algo.wcc({consecutiveIds: 1})", "algo.wcc: `consecutiveIds` must be a boolean, not INTEGER"),
        ("CALL algo.wcc({consecutiveIds: 'true'})", "`consecutiveIds` must be a boolean, not STRING"),
        ("CALL algo.triangleCount({consecutiveIds: true})", "unknown setting `consecutiveIds`"),
        ("CALL algo.triangleCount({nodeLabels: 1})", "`nodeLabels` must be a string or a list of strings, not INTEGER"),
        ("CALL algo.bfs(null, {nodeLabels: ['P', 1]})", "algo.bfs: `nodeLabels` holds INTEGER, not a string"),
        ("CALL algo.wcc({relationshipTypes: {a: 1}})", "`relationshipTypes` must be a string or a list of strings, not MAP"),
        (
            "CALL algo.k1coloring({colour: 1})",
            "algo.k1coloring: unknown setting `colour` (known: nodeLabels, relationshipTypes, orientation, randomSeed)",
        ),
        ("CALL algo.k1coloring({maxIterations: 10})", "unknown setting `maxIterations`"),
        ("CALL algo.wcc({randomSeed: 1})", "unknown setting `randomSeed`"),
        ("CALL algo.k1coloring({randomSeed: 1.5})", "algo.k1coloring: `randomSeed` must be an integer, not FLOAT"),
        ("CALL algo.k1coloring({randomSeed: '7'})", "`randomSeed` must be an integer, not STRING"),
        ("CALL algo.k1coloring({orientation: 'SIDEWAYS'})", "orientation must be"),
        ("CALL algo.k1coloring({nodeLabels: ['P', 1]})", "algo.k1coloring: `nodeLabels` holds INTEGER, not a string"),
        ("CALL algo.k1coloring('P')", "algo.k1coloring: the configuration must be a map, not STRING"),
        (
            "CALL algo.localClusteringCoefficient({triangleCountProperty: 't'})",
            "algo.localClusteringCoefficient: unknown setting `triangleCountProperty` (known: nodeLabels, \
             relationshipTypes, orientation)",
        ),
        ("CALL algo.localClusteringCoefficient({randomSeed: 1})", "unknown setting `randomSeed`"),
        ("CALL algo.localClusteringCoefficient({orientation: 'SIDEWAYS'})", "orientation must be"),
        (
            "CALL algo.localClusteringCoefficient({relationshipTypes: 1})",
            "algo.localClusteringCoefficient: `relationshipTypes` must be a string or a list of strings, not INTEGER",
        ),
        ("CALL algo.localClusteringCoefficient(1)", "the configuration must be a map, not INTEGER"),
        (
            "CALL algo.kcore({degeneracy: 3})",
            "algo.kcore: unknown setting `degeneracy` (known: nodeLabels, relationshipTypes, orientation)",
        ),
        ("CALL algo.kcore({randomSeed: 1})", "unknown setting `randomSeed`"),
        ("CALL algo.kcore({relationshipWeightProperty: 'w'})", "unknown setting `relationshipWeightProperty`"),
        ("CALL algo.kcore({orientation: 'SIDEWAYS'})", "orientation must be"),
        ("CALL algo.kcore({nodeLabels: 1})", "algo.kcore: `nodeLabels` must be a string or a list of strings, not INTEGER"),
        ("CALL algo.kcore({relationshipTypes: ['L', 2]})", "algo.kcore: `relationshipTypes` holds INTEGER, not a string"),
        ("CALL algo.kcore('L')", "algo.kcore: the configuration must be a map, not STRING"),
    ] {
        let e = db.execute(q).unwrap_err();
        assert!(e.to_string().contains(msg), "{q}: {e}");
    }
    // Inside a transaction, the algorithms see its own changes.
    let mut tx = db.begin().unwrap();
    tx.execute("CREATE (:P {n: 'e'})-[:L]->(:Q {n: 'f'})").unwrap();
    let r = tx.execute("CALL algo.wcc() YIELD componentId RETURN count(DISTINCT componentId)").unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(2));
    // Without f, e is a component of its own.
    let r = tx.execute("CALL algo.wcc({nodeLabels: 'P'}) YIELD componentId RETURN count(DISTINCT componentId)").unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(2));
    let r = tx.execute("CALL algo.wcc({nodeLabels: 'Q', consecutiveIds: true}) YIELD node, componentId RETURN node.n, componentId").unwrap();
    assert_eq!(r.rows, [[ResultValue::String("f".into()), ResultValue::Int(0)]]);
    // The triangle a, b, c takes three colours, and e and f two.
    let colours = "CALL algo.k1coloring() YIELD color RETURN count(*), max(color)";
    assert_eq!(tx.execute(colours).unwrap().rows[0], [ResultValue::Int(6), ResultValue::Int(2)]);
    let r = tx.execute("CALL algo.k1coloring() YIELD node, color WHERE node.n IN ['e', 'f'] RETURN count(DISTINCT color)").unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(2));
    // Core values: 2 in the triangle a, b, c, 1 at d and at e and f; e alone without f.
    let cores = |cfg: &str| format!("CALL algo.kcore({cfg}) YIELD node, coreValue RETURN node.n + coreValue ORDER BY node.n");
    let named = |names: &[&str]| names.iter().map(|n| vec![ResultValue::String((*n).into())]).collect::<Vec<_>>();
    assert_eq!(tx.execute(&cores("")).unwrap().rows, named(&["a2", "b2", "c2", "d1", "e1", "f1"]));
    assert_eq!(tx.execute(&cores("{nodeLabels: 'P'}")).unwrap().rows, named(&["a2", "b2", "c2", "d1", "e0"]));
    tx.rollback();
    assert_eq!(rows(&db, &cores("")), named(&["a2", "b2", "c2", "d1"]));
    assert_eq!(rows(&db, colours)[0], [ResultValue::Int(4), ResultValue::Int(2)]);
    assert_eq!(rows(&db, "CALL algo.wcc() YIELD componentId RETURN count(DISTINCT componentId)")[0][0], ResultValue::Int(1));
    // The labelled subgraph of the committed state follows commits.
    let labelled = "CALL algo.wcc({nodeLabels: 'Q'}) YIELD node RETURN count(*)";
    assert_eq!(rows(&db, labelled)[0][0], ResultValue::Int(0));
    rows(&db, "MATCH (d:P {n: 'd'}) CREATE (d)-[:L]->(:Q {n: 'g'})");
    assert_eq!(rows(&db, labelled)[0][0], ResultValue::Int(1));
    let all = "CALL algo.wcc({nodeLabels: ['P', 'Q']}) YIELD componentId RETURN count(*), count(DISTINCT componentId)";
    assert_eq!(rows(&db, all)[0], [ResultValue::Int(5), ResultValue::Int(1)]);
    // An expired time limit stops the call.
    let opts = graphbuff::QueryOptions::default().with_timeout(std::time::Duration::ZERO);
    for q in [
        "CALL algo.triangleCount()",
        "CALL algo.localClusteringCoefficient()",
        "CALL algo.k1coloring()",
        "CALL algo.kcore()",
        "CALL algo.modularity({communityProperty: 'n'})",
        "CALL algo.conductance({communityProperty: 'n'})",
    ] {
        let e = db.execute_with_options(q, &Default::default(), &opts).unwrap_err();
        assert!(matches!(e, Error::Timeout(_)), "{q}: {e}");
    }
}

/// `algo.k1coloring` where every order gives the same number of colours: a complete graph
/// takes one per node, a star or a complete bipartite graph two, an odd cycle three, and
/// nodes without relationships one. Self-loops and parallel or two-way relationships
/// change nothing.
#[test]
fn k1coloring_known_answers() {
    let nodes = |n: i64| format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i}})", n - 1);
    let cases: [(&str, Vec<String>, i64); 7] = [
        (
            "K6",
            vec![
                nodes(6),
                "MATCH (a:V), (b:V) WHERE a.i < b.i CREATE (a)-[:E]->(b)".into(),
                "MATCH (a:V {i: 0}), (b:V {i: 1}) CREATE (b)-[:E]->(a), (a)-[:F]->(b), (a)-[:E]->(a)".into(),
            ],
            6,
        ),
        (
            "a star",
            vec![
                "CREATE (h:V {i: 0}) WITH h UNWIND range(1, 9) AS i CREATE (h)-[:E]->(:V {i: i})".into(),
                "MATCH (h:V {i: 0}), (l:V {i: 3}) CREATE (l)-[:E]->(h), (l)-[:F]->(l)".into(),
            ],
            2,
        ),
        ("K3,5", vec![nodes(8), "MATCH (a:V), (b:V) WHERE a.i < 3 AND b.i >= 3 CREATE (b)-[:E]->(a)".into()], 2),
        ("K4,4", vec![nodes(8), "MATCH (a:V), (b:V) WHERE a.i < 4 AND b.i >= 4 CREATE (a)-[:E]->(b)".into()], 2),
        (
            "a cycle of 9",
            vec![
                nodes(9),
                "MATCH (a:V), (b:V) WHERE b.i = (a.i + 1) % 9 CREATE (a)-[:E]->(b)".into(),
                "MATCH (a:V {i: 4}), (b:V {i: 5}) CREATE (b)-[:F]->(a), (a)-[:E]->(b)".into(),
            ],
            3,
        ),
        ("no relationships", vec![nodes(5)], 1),
        ("only self-loops", vec![nodes(3), "MATCH (v:V) CREATE (v)-[:E]->(v), (v)-[:E]->(v)".into()], 1),
    ];
    for (what, statements, want) in cases {
        let db = Database::in_memory();
        for s in &statements {
            rows(&db, s);
        }
        let (nodes, rels) = edges(&db);
        for seed in [0, 1, 2, -3, 12345, i64::MAX] {
            let what = format!("{what}, seed {seed}");
            let got = per_node_int(&db, &format!("CALL algo.k1coloring({{randomSeed: {seed}}})"), "color");
            assert_eq!(check_coloring(&what, &nodes, &rels, &[], &got), want, "{what}: {got:?}");
            assert_eq!(got, coloring_ref(&nodes, &rels, &[], seed), "{what}");
            if what.starts_with("a star") {
                // The centre has the most neighbours: it comes first.
                assert_eq!(got[&nodes[0]], 0, "{what}");
            }
        }
    }
    assert!(rows(&Database::in_memory(), "CALL algo.k1coloring() YIELD node RETURN node").is_empty());
}

/// `algo.k1coloring` gives the same colouring on any number of CPU threads, on a graph
/// large enough for its rounds to be split over them.
#[test]
fn k1coloring_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..50_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..30_000 {
        let a = ids[splitmix64(&mut state) as usize % ids.len()];
        let b = if k % 20 == 0 { a } else { ids[splitmix64(&mut state) as usize % ids.len()] };
        let t = ["A", "B", "C"][k % 3];
        g.create_relationship(a, b, t, BTreeMap::new()).unwrap();
        if k % 10 == 0 {
            g.create_relationship(b, a, t, BTreeMap::new()).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, rels) = edges(&db);
    for (types, seed, cfg) in [(vec![], 0, ""), (vec!["A", "C"], -9, "{relationshipTypes: ['A', 'C'], randomSeed: -9}")] {
        let call = format!("CALL algo.k1coloring({cfg})");
        let want = coloring_ref(&nodes, &rels, &types, seed);
        check_coloring(cfg, &nodes, &rels, &types, &want);
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(per_node_int(&db, &call, "color") == want, "{cfg}: {threads} threads");
        }
    }
}

/// With the `gpu` feature, the kernels run on the GPU when there is one, at every size.
fn gpu_backend<S: GraphStore>(db: &Database<S>) {
    #[cfg(feature = "gpu")]
    match graphbuff::WgpuKernels::new() {
        Ok(k) => {
            eprintln!("kernels on {}", k.adapter());
            db.set_kernels(std::sync::Arc::new(k.with_min_work(0)));
        }
        Err(e) => eprintln!("GPU kernels skipped: {e}"),
    }
    let _ = db;
}

/// The example of the Neo4j GDS documentation for `gds.modularity.stream` and
/// `gds.conductance.stream`: GDS's values, each the exact one rounded once.
#[test]
fn quality_of_the_gds_example() {
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (alice:User {name: 'Alice', community: 3}), (bridget:User {name: 'Bridget', community: 2}), \
         (charles:User {name: 'Charles', community: 2}), (doug:User {name: 'Doug', community: 3}), \
         (mark:User {name: 'Mark', community: 5}), (michael:User {name: 'Michael', community: 5}), \
         (alice)-[:LINK {weight: 1}]->(bridget), (alice)-[:LINK {weight: 1}]->(charles), \
         (charles)-[:LINK {weight: 1}]->(bridget), (alice)-[:LINK {weight: 5}]->(doug), \
         (mark)-[:LINK {weight: 1}]->(doug), (mark)-[:LINK {weight: 1}]->(michael), \
         (michael)-[:LINK {weight: 1}]->(mark)",
    );
    let cfg = "{communityProperty: 'community', relationshipWeightProperty: 'weight'}";
    let q = modularity_rows(&db, cfg);
    assert_eq!(q, [(2, 7.0 / 121.0), (3, 51.0 / 484.0), (5, 63.0 / 484.0)]);
    let shown: Vec<String> = q.iter().map(|(_, x)| format!("{x:.15}")).collect();
    assert_eq!(shown, ["0.057851239669421", "0.105371900826446", "0.130165289256198"]);
    let total = rows(&db, &format!("CALL algo.modularity({cfg}) YIELD modularity RETURN sum(modularity)"));
    assert_eq!(format!("{:.15}", float(&total[0][0])), "0.293388429752066");
    assert_eq!(conductance_rows(&db, cfg), [(2, Some(0.5)), (3, Some(3.0 / 13.0)), (5, Some(0.2))]);
    // Unweighted, m = 7.
    let cfg = "{communityProperty: 'community'}";
    assert_eq!(modularity_rows(&db, cfg), [(2, 12.0 / 196.0), (3, 3.0 / 196.0), (5, 31.0 / 196.0)]);
    assert_eq!(conductance_rows(&db, cfg), [(2, Some(0.5)), (3, Some(0.6)), (5, Some(0.2))]);
    // The same as the reference over Cypher's edge list.
    let reference = quality_ref(&int_property(&db, "community"), &weighted_edges(&db, "weight"), &[], true);
    check_quality_rows(&db, "{communityProperty: 'community', relationshipWeightProperty: 'weight'}", &reference, true);
}

/// Rings of r cliques of s nodes, each clique joined to the next by one relationship: per
/// clique L = s(s-1)/2, cut = 2 and d = s(s-1) + 2, and m = r (s(s-1)/2 + 1). Each
/// clique's share of modularity is L/m - 1/r^2 and its conductance 2/d.
#[test]
fn quality_of_rings_of_cliques() {
    for (r, s) in [(3, 3), (4, 5), (12, 4), (30, 7)] {
        let db = Database::in_memory();
        rows(&db, &format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i, clique: i / {s}}})", r * s - 1));
        rows(&db, "MATCH (a:V), (b:V) WHERE a.clique = b.clique AND a.i < b.i CREATE (a)-[:IN]->(b)");
        rows(
            &db,
            &format!("MATCH (a:V), (b:V) WHERE a.i % {s} = {s} - 1 AND b.i = (a.i + 1) % {} CREATE (a)-[:NEXT]->(b)", r * s),
        );
        let what = format!("{r} cliques of {s}");
        let (l, d, m) = (s * (s - 1) / 2, s * (s - 1) + 2, r * (s * (s - 1) / 2 + 1));
        // L/m - 1/r^2 as one fraction of whole numbers, rounded once.
        let share = (l * r * r - m) as f64 / (m * r * r) as f64;
        let q = modularity_rows(&db, "{communityProperty: 'clique'}");
        assert_eq!(q, (0..r).map(|c| (c, share)).collect::<Vec<_>>(), "{what}");
        let total: f64 = q.iter().map(|x| x.1).sum();
        assert!((total - ((r * l) as f64 / m as f64 - 1.0 / r as f64)).abs() < 1e-12, "{what}: {total}");
        let c = conductance_rows(&db, "{communityProperty: 'clique'}");
        assert_eq!(c, (0..r).map(|c| (c, Some(2.0 / d as f64))).collect::<Vec<_>>(), "{what}");
        // Without the joins the cliques are apart: (r - 1) / r^2 each, nothing leaves them.
        let apart = "{communityProperty: 'clique', relationshipTypes: 'IN'}";
        let share = (r - 1) as f64 / (r * r) as f64;
        assert_eq!(modularity_rows(&db, apart), (0..r).map(|c| (c, share)).collect::<Vec<_>>(), "{what}");
        assert_eq!(conductance_rows(&db, apart), (0..r).map(|c| (c, Some(0.0))).collect::<Vec<_>>(), "{what}");
    }
}

/// Zachary's karate club: its 78 friendships among 34 members numbered from 1.
const KARATE: [(i64, i64); 78] = [
    (2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 1), (6, 1), (7, 1), (7, 5), (7, 6), (8, 1), (8, 2),
    (8, 3), (8, 4), (9, 1), (9, 3), (10, 3), (11, 1), (11, 5), (11, 6), (12, 1), (13, 1), (13, 4), (14, 1),
    (14, 2), (14, 3), (14, 4), (17, 6), (17, 7), (18, 1), (18, 2), (20, 1), (20, 2), (22, 1), (22, 2),
    (26, 24), (26, 25), (28, 3), (28, 24), (28, 25), (29, 3), (30, 24), (30, 27), (31, 2), (31, 9), (32, 1),
    (32, 25), (32, 26), (32, 29), (33, 3), (33, 9), (33, 15), (33, 16), (33, 19), (33, 21), (33, 23),
    (33, 24), (33, 30), (33, 31), (33, 32), (34, 9), (34, 10), (34, 14), (34, 15), (34, 16), (34, 19),
    (34, 20), (34, 21), (34, 23), (34, 24), (34, 27), (34, 28), (34, 29), (34, 30), (34, 31), (34, 32),
    (34, 33),
];

/// The karate club in `db`: `Member` nodes with `id` 1 to 34, `faction` 1 for the officer's
/// side and 0 for the instructor's, joined by `FRIEND` relationships.
fn load_karate<S: GraphStore>(db: &Database<S>) {
    // The officer's faction; the others side with the instructor.
    const OFFICER: [i64; 18] = [9, 10, 15, 16, 19, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34];
    rows(db, &format!("UNWIND range(1, 34) AS i CREATE (:Member {{id: i, faction: CASE WHEN i IN {OFFICER:?} THEN 1 ELSE 0 END}})"));
    let pairs: Vec<String> = KARATE.iter().map(|(a, b)| format!("[{a}, {b}]")).collect();
    rows(
        db,
        &format!(
            "UNWIND [{}] AS p MATCH (a:Member {{id: p[0]}}), (b:Member {{id: p[1]}}) CREATE (a)-[:FRIEND]->(b)",
            pairs.join(", ")
        ),
    );
}

/// The karate club split into its two factions: modularity 0.3715 to four places.
#[test]
fn quality_of_the_karate_club() {
    let db = Database::in_memory();
    load_karate(&db);
    let cfg = "{communityProperty: 'faction'}";
    // m = 78; L = 33 and 35, d = 76 and 80: (4 m L - d^2) / 4 m^2 = 565/3042 for both.
    let q = modularity_rows(&db, cfg);
    assert_eq!(q, [(0, 565.0 / 3042.0), (1, 565.0 / 3042.0)]);
    let total = rows(&db, &format!("CALL algo.modularity({cfg}) YIELD modularity RETURN sum(modularity)"));
    assert_eq!(format!("{:.4}", float(&total[0][0])), "0.3715");
    // 10 friendships cross the split.
    assert_eq!(conductance_rows(&db, cfg), [(0, Some(10.0 / 76.0)), (1, Some(10.0 / 80.0))]);
    let reference = quality_ref(&int_property(&db, "faction"), &weighted_edges(&db, "none"), &[], false);
    check_quality_rows(&db, cfg, &reference, true);
}

/// Self-loops, parallel and two-way relationships, weights given and missing, nodes in no
/// community, a community without relationships, restrictions, a transaction's own
/// changes, an empty graph, and the errors.
#[test]
fn quality_edge_cases() {
    let db = Database::in_memory();
    // Communities 1 (a, b, c), 2 (d) and i64::MAX (g, alone). e has a negative id and f a
    // null (not stored), so they are in none, but their relationships count.
    rows(
        &db,
        "CREATE (a:P {n: 'a', c: 1}), (b:P {n: 'b', c: 1}), (c:P {n: 'c', c: 1}), (d:P {n: 'd', c: 2}), \
         (e:P {n: 'e', c: -4}), (f:Q {n: 'f', c: null}), (g:Q {n: 'g', c: 9223372036854775807}), \
         (a)-[:L {w: 2}]->(b), (b)-[:L {w: 3}]->(a), (b)-[:L]->(c), (c)-[:L {w: 0.5}]->(c), \
         (a)-[:L {w: 4}]->(d), (d)-[:M {w: 1}]->(e), (e)-[:L {w: 2, x: -1}]->(f), (c)-[:M {w: 7}]->(f), \
         (d)-[:L {w: 1}]->(d)",
    );
    let max = i64::MAX;
    // Every relationship weighs 1, m = 9: L = 4, 1, 0; d = 10, 4, 0; cut = 2, 2, 0.
    let cfg = "{communityProperty: 'c'}";
    assert_eq!(modularity_rows(&db, cfg), [(1, 44.0 / 324.0), (2, 20.0 / 324.0), (max, 0.0)]);
    assert_eq!(conductance_rows(&db, cfg), [(1, Some(0.2)), (2, Some(0.5)), (max, None)]);
    // By `w` (1 where missing), m = 21.5: L = 6.5, 1, 0; d = 24, 7, 0; cut = 11, 5, 0.
    let cfg = "{communityProperty: 'c', relationshipWeightProperty: 'w'}";
    assert_eq!(modularity_rows(&db, cfg), [(1, -17.0 / 1849.0), (2, 37.0 / 1849.0), (max, 0.0)]);
    assert_eq!(conductance_rows(&db, cfg), [(1, Some(11.0 / 24.0)), (2, Some(5.0 / 7.0)), (max, None)]);
    // Only M, m = 2: L = 0, 0, 0; d = 1, 1, 0; cut = 1, 1, 0. Orientation is ignored.
    for orientation in ["NATURAL", "REVERSE", "UNDIRECTED"] {
        let cfg = format!("{{communityProperty: 'c', relationshipTypes: 'M', orientation: '{orientation}'}}");
        assert_eq!(modularity_rows(&db, &cfg), [(1, -1.0 / 16.0), (2, -1.0 / 16.0), (max, 0.0)]);
        assert_eq!(conductance_rows(&db, &cfg), [(1, Some(1.0)), (2, Some(1.0)), (max, None)]);
    }
    // Only the P nodes, m = 7: L = 4, 1; d = 9, 4; cut = 1, 2.
    let cfg = "{communityProperty: 'c', nodeLabels: 'P'}";
    assert_eq!(modularity_rows(&db, cfg), [(1, 31.0 / 196.0), (2, 12.0 / 196.0)]);
    assert_eq!(conductance_rows(&db, cfg), [(1, Some(1.0 / 9.0)), (2, Some(0.5))]);
    // A property no node has: no communities.
    assert!(modularity_rows(&db, "{communityProperty: 'nothing'}").is_empty());
    assert!(conductance_rows(&db, "{communityProperty: 'nothing', relationshipWeightProperty: 'w'}").is_empty());
    // Only the relationships of the chosen types are weighed: x is -1 on an L.
    assert_eq!(modularity_rows(&db, "{communityProperty: 'c', relationshipTypes: 'M', relationshipWeightProperty: 'x'}").len(), 3);

    // Inside a transaction, the procedures see its changes: d joins community 1.
    let mut tx = db.begin().unwrap();
    tx.execute("MATCH (d {n: 'd'}) SET d.c = 1").unwrap();
    for (weight, want) in [("null", 1.0 / 13.0), ("'w'", 1.0 / 24.0)] {
        let q = format!(
            "CALL algo.conductance({{communityProperty: 'c', nodeLabels: 'P', relationshipWeightProperty: {weight}}}) \
             YIELD community, conductance RETURN community, conductance"
        );
        assert_eq!(tx.execute(&q).unwrap().rows, [[ResultValue::Int(1), ResultValue::Float(want)]], "{weight}");
    }
    tx.rollback();
    assert_eq!(conductance_rows(&db, "{communityProperty: 'c', nodeLabels: 'P'}"), [(1, Some(1.0 / 9.0)), (2, Some(0.5))]);

    for (q, msg) in [
        ("CALL algo.modularity()", "algo.modularity: `communityProperty` is required"),
        ("CALL algo.conductance({relationshipWeightProperty: 'w'})", "algo.conductance: `communityProperty` is required"),
        ("CALL algo.modularity({communityProperty: null})", "`communityProperty` is required"),
        ("CALL algo.modularity({communityProperty: 1})", "algo.modularity: `communityProperty` must be a string, not INTEGER"),
        (
            "CALL algo.conductance({communityProperty: 'c', relationshipWeightProperty: true})",
            "algo.conductance: `relationshipWeightProperty` must be a string, not BOOLEAN",
        ),
        (
            "CALL algo.modularity({communityProperty: 'c', randomSeed: 1})",
            "algo.modularity: unknown setting `randomSeed` (known: nodeLabels, relationshipTypes, orientation, \
             communityProperty, relationshipWeightProperty)",
        ),
        ("CALL algo.conductance({communityProperty: 'c', orientation: 'SIDEWAYS'})", "orientation must be"),
        ("CALL algo.conductance({communityProperty: 'c', nodeLabels: 2})", "`nodeLabels` must be a string or a list of strings"),
        ("CALL algo.modularity('c')", "algo.modularity: the configuration must be a map, not STRING"),
        (
            "CALL algo.modularity({communityProperty: 'c', relationshipWeightProperty: 'x'})",
            "algo.modularity: a relationship weight must be a finite number of at least 0, but `x` of relationship",
        ),
    ] {
        let e = db.execute(q).unwrap_err();
        assert!(e.to_string().contains(msg), "{q}: {e}");
    }
    // A value that is not an integer fails, naming the node and its type; outside
    // `nodeLabels` it is not read.
    let h = int(&rows(&db, "CREATE (h:R {n: 'h'}) RETURN id(h)")[0][0]);
    for (value, shown) in [("1.5", "FLOAT"), ("2.0", "FLOAT"), ("'2'", "STRING"), ("true", "BOOLEAN"), ("[1]", "LIST")] {
        rows(&db, &format!("MATCH (h:R) SET h.c = {value}"));
        for name in ["algo.modularity", "algo.conductance"] {
            let e = db.execute(&format!("CALL {name}({{communityProperty: 'c'}})")).unwrap_err();
            let msg = format!("{name}: a community id must be an integer, but `c` of node {h} is {shown}");
            assert!(matches!(e, Error::Type(_)) && e.to_string().contains(&msg), "{value}: {e}");
        }
        assert_eq!(modularity_rows(&db, "{communityProperty: 'c', nodeLabels: ['P', 'Q']}").len(), 3, "{value}");
        // The same inside a transaction, where a failing statement ends it.
        let mut tx = db.begin().unwrap();
        assert!(tx.execute("CALL algo.conductance({communityProperty: 'c', nodeLabels: 'P'})").is_ok(), "{value}");
        let e = tx.execute("CALL algo.conductance({communityProperty: 'c'})").unwrap_err();
        assert!(e.to_string().contains(&format!("`c` of node {h} is {shown}")), "{value}: {e}");
        tx.rollback();
    }

    // No nodes: no rows.
    let empty = Database::in_memory();
    assert!(modularity_rows(&empty, "{communityProperty: 'c'}").is_empty());
    assert!(conductance_rows(&empty, "{communityProperty: 'c', relationshipWeightProperty: 'w'}").is_empty());
}

/// name → local clustering coefficient, from `algo.localClusteringCoefficient(cfg)` on
/// nodes with a `name`.
fn clustering_by_name<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<String, f64> {
    rows(db, &format!("CALL algo.localClusteringCoefficient({cfg}) YIELD node, localClusteringCoefficient RETURN node.name, localClusteringCoefficient"))
        .iter()
        .map(|r| {
            let ResultValue::String(name) = &r[0] else { panic!("{r:?}") };
            (name.to_string(), float(&r[1]))
        })
        .collect()
}

/// The example of the Neo4j GDS documentation for `gds.localClusteringCoefficient.stream`:
/// GDS's values.
#[test]
fn clustering_of_the_gds_example() {
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (alice:Person {name: 'Alice'}), (michael:Person {name: 'Michael'}), \
         (karin:Person {name: 'Karin'}), (chris:Person {name: 'Chris'}), (will:Person {name: 'Will'}), \
         (mark:Person {name: 'Mark'}), \
         (michael)-[:KNOWS]->(karin), (michael)-[:KNOWS]->(chris), (will)-[:KNOWS]->(michael), \
         (mark)-[:KNOWS]->(michael), (mark)-[:KNOWS]->(will), (alice)-[:KNOWS]->(michael), \
         (will)-[:KNOWS]->(chris), (chris)-[:KNOWS]->(karin)",
    );
    let got = clustering_by_name(&db, "");
    let want = [
        ("Alice", 0.0),
        ("Chris", 0.6666666666666666),
        ("Karin", 1.0),
        ("Mark", 1.0),
        ("Michael", 0.3),
        ("Will", 0.6666666666666666),
    ];
    assert_eq!(got, want.map(|(n, c)| (n.to_string(), c)).into_iter().collect());
    let avg = rows(&db, "CALL algo.localClusteringCoefficient() YIELD localClusteringCoefficient RETURN avg(localClusteringCoefficient)");
    assert_eq!(float(&avg[0][0]), 0.6055555555555555);
    // As GDS's undirected projection of KNOWS, in any orientation.
    for orientation in ["NATURAL", "REVERSE", "UNDIRECTED"] {
        let cfg = format!("{{nodeLabels: 'Person', relationshipTypes: 'KNOWS', orientation: '{orientation}'}}");
        assert_eq!(clustering_by_name(&db, &cfg), got, "{orientation}");
    }
    let (nodes, rels) = edges(&db);
    assert_eq!(clustering(&db, ""), clustering_ref(&nodes, &rels, &[]));
}

/// Graphs whose coefficients are known: 1 in a complete graph and a lone triangle, 0 in a
/// star and in cycles of 4 or more.
#[test]
fn clustering_known_answers() {
    let nodes = |n: i64| format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i}})", n - 1);
    let cycle = |n: i64| {
        vec![nodes(n), format!("MATCH (a:V), (b:V) WHERE b.i = (a.i + 1) % {n} CREATE (a)-[:E]->(b)")]
    };
    let cases: Vec<(&str, Vec<String>, f64)> = vec![
        ("K2", vec![nodes(2), "MATCH (a:V {i: 0}), (b:V {i: 1}) CREATE (a)-[:E]->(b)".into()], 0.0),
        ("a triangle", cycle(3), 1.0),
        ("K5", vec![nodes(5), "MATCH (a:V), (b:V) WHERE a.i < b.i CREATE (a)-[:E]->(b)".into()], 1.0),
        ("K8", vec![nodes(8), "MATCH (a:V), (b:V) WHERE a.i <> b.i CREATE (a)-[:E]->(b)".into()], 1.0),
        ("a star", vec!["CREATE (h:V {i: 0}) WITH h UNWIND range(1, 7) AS i CREATE (h)-[:E]->(:V {i: i})".into()], 0.0),
        ("a cycle of 4", cycle(4), 0.0),
        ("a cycle of 5", cycle(5), 0.0),
        ("a cycle of 12", cycle(12), 0.0),
    ];
    for (what, statements, want) in cases {
        let db = Database::in_memory();
        for s in &statements {
            rows(&db, s);
        }
        let got = clustering(&db, "");
        assert!(!got.is_empty() && got.values().all(|c| *c == want), "{what}: {got:?}");
        let (nodes, rels) = edges(&db);
        assert_eq!(got, clustering_ref(&nodes, &rels, &[]), "{what}");
    }
    assert!(clustering(&Database::in_memory(), "").is_empty());
}

/// Zachary's karate club: average coefficient 0.5706 to four places, as networkx's
/// `average_clustering` (0.5706384782076823).
#[test]
fn clustering_of_the_karate_club() {
    let db = Database::in_memory();
    load_karate(&db);
    let got = clustering(&db, "{relationshipTypes: 'FRIEND'}");
    assert_eq!(got.len(), 34);
    let avg = rows(&db, "CALL algo.localClusteringCoefficient() YIELD localClusteringCoefficient RETURN avg(localClusteringCoefficient)");
    let avg = float(&avg[0][0]);
    assert_eq!(format!("{avg:.4}"), "0.5706");
    assert!((avg - 0.5706384782076823).abs() < 1e-12, "{avg}");
    let (nodes, rels) = edges(&db);
    assert_eq!(got, clustering_ref(&nodes, &rels, &[]));
}

/// Self-loops, parallel and two-way relationships, nodes without neighbours or with one,
/// `nodeLabels` and `relationshipTypes`, and a transaction's own changes.
#[test]
fn clustering_edge_cases() {
    let db = Database::in_memory();
    // The simple graph: a {b, c, d}, b {a, c, g}, c {a, b, g}, d {a}, e and f none, g {b, c};
    // triangles a b c and b c g.
    rows(
        &db,
        "CREATE (a:P {name: 'a'}), (b:P {name: 'b'}), (c:P {name: 'c'}), (d:P {name: 'd'}), \
         (e:P {name: 'e'}), (f:P {name: 'f'}), (g:Q {name: 'g'}), \
         (a)-[:L]->(b), (b)-[:L]->(a), (b)-[:L]->(c), (b)-[:L]->(c), (c)-[:L]->(a), (a)-[:L]->(a), \
         (a)-[:L]->(d), (f)-[:L]->(f), (f)-[:L]->(f), \
         (g)-[:M]->(b), (c)-[:M]->(g), (g)-[:M]->(g), (b)-[:M]->(c)",
    );
    let (nodes, rels) = edges(&db);
    let third = 1.0 / 3.0;
    let two_thirds = 2.0 / 3.0;
    for (cfg, types, want) in [
        ("", vec![], vec![("a", third), ("b", two_thirds), ("c", two_thirds), ("d", 0.0), ("e", 0.0), ("f", 0.0), ("g", 1.0)]),
        (
            "{relationshipTypes: 'L', orientation: 'REVERSE'}",
            vec!["L"],
            vec![("a", third), ("b", 1.0), ("c", 1.0), ("d", 0.0), ("e", 0.0), ("f", 0.0), ("g", 0.0)],
        ),
        (
            "{relationshipTypes: ['M']}",
            vec!["M"],
            vec![("a", 0.0), ("b", 1.0), ("c", 1.0), ("d", 0.0), ("e", 0.0), ("f", 0.0), ("g", 1.0)],
        ),
        (
            "{relationshipTypes: '*', orientation: 'UNDIRECTED'}",
            vec![],
            vec![("a", third), ("b", two_thirds), ("c", two_thirds), ("d", 0.0), ("e", 0.0), ("f", 0.0), ("g", 1.0)],
        ),
    ] {
        let want: BTreeMap<String, f64> = want.into_iter().map(|(n, c)| (n.to_string(), c)).collect();
        assert_eq!(clustering_by_name(&db, cfg), want, "{cfg}");
        assert_eq!(clustering(&db, cfg), clustering_ref(&nodes, &rels, &types), "{cfg}");
    }
    // Without g, b and c lose a triangle and a neighbour each.
    let want = [("a", third), ("b", 1.0), ("c", 1.0), ("d", 0.0), ("e", 0.0), ("f", 0.0)];
    assert_eq!(clustering_by_name(&db, "{nodeLabels: 'P'}"), want.map(|(n, c)| (n.to_string(), c)).into_iter().collect());
    assert!(clustering_by_name(&db, "{nodeLabels: 'Missing'}").is_empty());
    let want = [("g", 0.0)];
    assert_eq!(clustering_by_name(&db, "{nodeLabels: 'Q'}"), want.map(|(n, c)| (n.to_string(), c)).into_iter().collect());

    // Inside a transaction, the procedure sees its changes: h joins a, b and c, so a has the
    // triangles a b c, a b h, a c h among four neighbours.
    let q = "CALL algo.localClusteringCoefficient({nodeLabels: 'P'}) YIELD node, localClusteringCoefficient \
             WHERE node.name IN ['a', 'h'] RETURN node.name, localClusteringCoefficient ORDER BY node.name";
    let mut tx = db.begin().unwrap();
    tx.execute("MATCH (a {name: 'a'}), (b {name: 'b'}), (c {name: 'c'}) CREATE (h:P {name: 'h'}), (h)-[:L]->(a), (b)-[:L]->(h), (h)-[:M]->(c)")
        .unwrap();
    let got = tx.execute(q).unwrap().rows;
    assert_eq!(
        got,
        [
            [ResultValue::String("a".into()), ResultValue::Float(0.5)],
            [ResultValue::String("h".into()), ResultValue::Float(1.0)],
        ]
    );
    tx.rollback();
    assert_eq!(rows(&db, q), [[ResultValue::String("a".into()), ResultValue::Float(third)]]);
}

/// `algo.localClusteringCoefficient` gives the same coefficients on any number of CPU
/// threads, on a graph large enough for the triangle count and the undirected view to be
/// split over them.
#[test]
fn clustering_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0x6a09_e667_f3bc_c908u64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..40_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..80_000 {
        // Mostly inside blocks of 6 nodes, so there are triangles; some self-loops, some
        // parallel or two-way relationships.
        let a = splitmix64(&mut state) as usize % ids.len();
        let b = match k % 25 {
            0 => a,
            1 => splitmix64(&mut state) as usize % ids.len(),
            _ => (a / 6 * 6 + splitmix64(&mut state) as usize % 6).min(ids.len() - 1),
        };
        let t = ["A", "B"][k % 2];
        g.create_relationship(ids[a], ids[b], t, BTreeMap::new()).unwrap();
        if k % 10 == 0 {
            g.create_relationship(ids[b], ids[a], t, BTreeMap::new()).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, rels) = edges(&db);
    for (types, cfg) in [(vec![], ""), (vec!["B"], "{relationshipTypes: 'B'}")] {
        let want = clustering_ref(&nodes, &rels, &types);
        assert!(want.values().filter(|c| **c > 0.0 && **c < 1.0).count() > 1000, "{cfg}");
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(clustering(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}

/// name → core value, from `algo.kcore(cfg)` on nodes with a `name`.
fn kcore_by_name<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<String, i64> {
    rows(db, &format!("CALL algo.kcore({cfg}) YIELD node, coreValue RETURN node.name, coreValue"))
        .iter()
        .map(|r| {
            let ResultValue::String(name) = &r[0] else { panic!("{r:?}") };
            (name.to_string(), int(&r[1]))
        })
        .collect()
}

/// The example of the Neo4j GDS documentation for `gds.kcore.stream`: GDS's values, and
/// degeneracy 3.
#[test]
fn kcore_of_the_gds_example() {
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (alice:User {name: 'Alice'}), (bridget:User {name: 'Bridget'}), \
         (charles:User {name: 'Charles'}), (doug:User {name: 'Doug'}), (eli:User {name: 'Eli'}), \
         (filip:User {name: 'Filip'}), (greg:User {name: 'Greg'}), (harry:User {name: 'Harry'}), \
         (ian:User {name: 'Ian'}), (james:User {name: 'James'}), \
         (alice)-[:FRIEND]->(bridget), (bridget)-[:FRIEND]->(charles), (charles)-[:FRIEND]->(doug), \
         (charles)-[:FRIEND]->(harry), (doug)-[:FRIEND]->(eli), (doug)-[:FRIEND]->(filip), \
         (doug)-[:FRIEND]->(greg), (eli)-[:FRIEND]->(filip), (eli)-[:FRIEND]->(greg), \
         (filip)-[:FRIEND]->(greg), (greg)-[:FRIEND]->(harry), (ian)-[:FRIEND]->(james)",
    );
    let got = kcore_by_name(&db, "");
    let want = [
        ("Alice", 1),
        ("Bridget", 1),
        ("Charles", 2),
        ("Doug", 3),
        ("Eli", 3),
        ("Filip", 3),
        ("Greg", 3),
        ("Harry", 2),
        ("Ian", 1),
        ("James", 1),
    ];
    assert_eq!(got, want.map(|(n, c)| (n.to_string(), c)).into_iter().collect());
    let degeneracy = rows(&db, "CALL algo.kcore() YIELD coreValue RETURN max(coreValue)");
    assert_eq!(degeneracy, [[ResultValue::Int(3)]]);
    // As GDS's undirected projection of FRIEND, in any orientation.
    for orientation in ["NATURAL", "REVERSE", "UNDIRECTED"] {
        let cfg = format!("{{nodeLabels: 'User', relationshipTypes: 'FRIEND', orientation: '{orientation}'}}");
        assert_eq!(kcore_by_name(&db, &cfg), got, "{orientation}");
    }
    let (nodes, rels) = edges(&db);
    assert_eq!(kcore(&db, ""), kcore_ref(&nodes, &rels, &[]));
}

/// Graphs whose core values are known: n - 1 in K_n, 1 in a tree, 2 in a cycle, 0 without
/// relationships.
#[test]
fn kcore_known_answers() {
    let nodes = |n: i64| format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i}})", n - 1);
    let complete = |n: i64| vec![nodes(n), "MATCH (a:V), (b:V) WHERE a.i < b.i CREATE (a)-[:E]->(b)".into()];
    let cycle = |n: i64| vec![nodes(n), format!("MATCH (a:V), (b:V) WHERE b.i = (a.i + 1) % {n} CREATE (a)-[:E]->(b)")];
    let mut cases: Vec<(String, Vec<String>, i64)> = (2..=7).map(|n| (format!("K{n}"), complete(n), n - 1)).collect();
    cases.extend([
        ("K2 one way".to_string(), vec![nodes(2), "MATCH (a:V {i: 1}), (b:V {i: 0}) CREATE (a)-[:E]->(b)".into()], 1),
        ("K9 both ways".to_string(), vec![nodes(9), "MATCH (a:V), (b:V) WHERE a.i <> b.i CREATE (a)-[:E]->(b)".into()], 8),
        (
            "a star".to_string(),
            vec!["CREATE (h:V {i: 0}) WITH h UNWIND range(1, 9) AS i CREATE (h)<-[:E]-(:V {i: i})".into()],
            1,
        ),
        ("a path".to_string(), vec![nodes(10), "MATCH (a:V), (b:V) WHERE b.i = a.i + 1 CREATE (a)-[:E]->(b)".into()], 1),
        (
            "a binary tree".to_string(),
            vec![nodes(31), "MATCH (a:V), (b:V) WHERE b.i = 2 * a.i + 1 OR b.i = 2 * a.i + 2 CREATE (a)-[:E]->(b)".into()],
            1,
        ),
        ("a triangle".to_string(), cycle(3), 2),
        ("a cycle of 4".to_string(), cycle(4), 2),
        ("a cycle of 11".to_string(), cycle(11), 2),
        ("a node".to_string(), vec![nodes(1)], 0),
        ("no relationships".to_string(), vec![nodes(6)], 0),
    ]);
    for (what, statements, want) in cases {
        let db = Database::in_memory();
        for s in &statements {
            rows(&db, s);
        }
        let got = kcore(&db, "");
        assert!(!got.is_empty() && got.values().all(|c| *c == want), "{what}: {got:?}");
        let (nodes, rels) = edges(&db);
        assert_eq!(got, kcore_ref(&nodes, &rels, &[]), "{what}");
    }
    assert!(kcore(&Database::in_memory(), "").is_empty());
}

/// Self-loops, parallel and two-way relationships, nodes without neighbours,
/// `nodeLabels` and `relationshipTypes`, and a transaction's own changes.
#[test]
fn kcore_edge_cases() {
    let db = Database::in_memory();
    // L: the complete graph on a, b, c, d, with two-way and parallel relationships and
    // self-loops at a and f. M: the triangle b, c, g, with a two-way pair, parallel
    // relationships and a self-loop at g, and e joined to a, with a self-loop at e.
    rows(
        &db,
        "CREATE (a:P {name: 'a'}), (b:P {name: 'b'}), (c:P {name: 'c'}), (d:P {name: 'd'}), \
         (e:P {name: 'e'}), (f:P {name: 'f'}), (g:Q {name: 'g'}), \
         (a)-[:L]->(b), (b)-[:L]->(a), (a)-[:L]->(c), (c)-[:L]->(a), (c)-[:L]->(a), (a)-[:L]->(d), \
         (b)-[:L]->(c), (b)-[:L]->(c), (b)-[:L]->(d), (d)-[:L]->(c), (a)-[:L]->(a), (f)-[:L]->(f), \
         (f)-[:L]->(f), \
         (b)-[:M]->(c), (c)-[:M]->(b), (g)-[:M]->(b), (g)-[:M]->(b), (c)-[:M]->(g), (g)-[:M]->(g), \
         (e)-[:M]->(a), (e)-[:M]->(e)",
    );
    let (nodes, rels) = edges(&db);
    for (cfg, types, want) in [
        ("", vec![], [("a", 3), ("b", 3), ("c", 3), ("d", 3), ("e", 1), ("f", 0), ("g", 2)]),
        (
            "{relationshipTypes: 'L', orientation: 'REVERSE'}",
            vec!["L"],
            [("a", 3), ("b", 3), ("c", 3), ("d", 3), ("e", 0), ("f", 0), ("g", 0)],
        ),
        ("{relationshipTypes: ['M']}", vec!["M"], [("a", 1), ("b", 2), ("c", 2), ("d", 0), ("e", 1), ("f", 0), ("g", 2)]),
        (
            "{relationshipTypes: '*', orientation: 'UNDIRECTED'}",
            vec![],
            [("a", 3), ("b", 3), ("c", 3), ("d", 3), ("e", 1), ("f", 0), ("g", 2)],
        ),
        (
            "{relationshipTypes: ['M', 'L'], orientation: 'NATURAL'}",
            vec!["L", "M"],
            [("a", 3), ("b", 3), ("c", 3), ("d", 3), ("e", 1), ("f", 0), ("g", 2)],
        ),
    ] {
        let want: BTreeMap<String, i64> = want.into_iter().map(|(n, c)| (n.to_string(), c)).collect();
        assert_eq!(kcore_by_name(&db, cfg), want, "{cfg}");
        assert_eq!(kcore(&db, cfg), kcore_ref(&nodes, &rels, &types), "{cfg}");
    }
    // Without g, only the complete graph and e's relationship are left.
    let want = [("a", 3), ("b", 3), ("c", 3), ("d", 3), ("e", 1), ("f", 0)];
    assert_eq!(kcore_by_name(&db, "{nodeLabels: 'P'}"), want.map(|(n, c)| (n.to_string(), c)).into_iter().collect());
    let both = "{nodeLabels: ['Q', 'P'], relationshipTypes: 'M'}";
    assert_eq!(kcore_by_name(&db, both), kcore_by_name(&db, "{relationshipTypes: 'M'}"));
    assert_eq!(kcore_by_name(&db, "{nodeLabels: 'Q'}"), [("g".to_string(), 0)].into_iter().collect());
    assert!(kcore_by_name(&db, "{nodeLabels: 'Missing'}").is_empty());

    // Inside a transaction, the procedure sees its changes: h joins a, b, c and d, which
    // makes the complete graph on five nodes.
    let q = "CALL algo.kcore({nodeLabels: 'P'}) YIELD node, coreValue \
             WHERE node.name IN ['a', 'h'] RETURN node.name, coreValue ORDER BY node.name";
    let mut tx = db.begin().unwrap();
    tx.execute(
        "MATCH (a {name: 'a'}), (b {name: 'b'}), (c {name: 'c'}), (d {name: 'd'}) \
         CREATE (h:P {name: 'h'}), (h)-[:L]->(a), (b)-[:L]->(h), (h)-[:M]->(c), (d)-[:M]->(h), (h)-[:M]->(h)",
    )
    .unwrap();
    let got = tx.execute(q).unwrap().rows;
    assert_eq!(
        got,
        [[ResultValue::String("a".into()), ResultValue::Int(4)], [ResultValue::String("h".into()), ResultValue::Int(4)]]
    );
    tx.rollback();
    assert_eq!(rows(&db, q), [[ResultValue::String("a".into()), ResultValue::Int(3)]]);
}

/// `algo.kcore` gives the same core values on any number of CPU threads, on a graph large
/// enough for the undirected view to be split over them.
#[test]
fn kcore_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0xbb67_ae85_84ca_a73bu64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..40_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..90_000 {
        // Mostly inside blocks of 12 nodes, the lower blocks far denser than the higher, so
        // core values range widely; some self-loops, some parallel or two-way relationships.
        let mut uniform = || splitmix64(&mut state) as usize % ids.len();
        let a = uniform() * uniform() / ids.len() * uniform() / ids.len();
        let b = match k % 25 {
            0 => a,
            1 => uniform(),
            _ => (a / 12 * 12 + uniform() % 12).min(ids.len() - 1),
        };
        let t = ["A", "B"][k % 2];
        g.create_relationship(ids[a], ids[b], t, BTreeMap::new()).unwrap();
        if k % 10 == 0 {
            g.create_relationship(ids[b], ids[a], t, BTreeMap::new()).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, rels) = edges(&db);
    for (types, cfg) in [(vec![], ""), (vec!["B"], "{relationshipTypes: 'B'}")] {
        let want = kcore_ref(&nodes, &rels, &types);
        let values: BTreeSet<i64> = want.values().copied().collect();
        assert!(values.len() > 8, "{cfg}: {values:?}");
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(kcore(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}
