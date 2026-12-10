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

        let got = per_node_int(db, &format!("CALL algo.k1coloring({{{cfg}, relationshipTypes: 'A', randomSeed: 5}})"), "color");
        assert_eq!(got, coloring_ref(&sub, &sub_rels, &["A"], 5), "{cfg}: colouring");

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
            ["algo.bfs", "algo.k1coloring", "algo.pageRank", "algo.triangleCount", "algo.wcc"]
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
    tx.rollback();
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
    for q in ["CALL algo.triangleCount()", "CALL algo.k1coloring()"] {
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
