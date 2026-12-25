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

/// Seeded weakly connected components: groups of nodes joined by relationships of `types`
/// or by a shared seed in `seeds` (node id → seed; a negative one: none). A group's id is
/// its smallest seed, or without one the largest seed + 1 + its smallest node id.
fn wcc_seeded_ref(nodes: &[i64], rels: &Rels, types: &[&str], seeds: &BTreeMap<i64, i64>) -> BTreeMap<i64, i64> {
    let seed = |n: &i64| seeds.get(n).copied().filter(|s| *s >= 0);
    let mut adj: HashMap<i64, Vec<i64>> = HashMap::new();
    for (a, b) in hops(rels, types, "UNDIRECTED") {
        adj.entry(a).or_default().push(b);
    }
    let mut by_seed: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for n in nodes {
        if let Some(s) = seed(n) {
            by_seed.entry(s).or_default().push(*n);
        }
    }
    for group in by_seed.values() {
        for pair in group.windows(2) {
            adj.entry(pair[0]).or_default().push(pair[1]);
            adj.entry(pair[1]).or_default().push(pair[0]);
        }
    }
    let base = by_seed.keys().last().map_or(0, |s| s + 1);
    let mut out = BTreeMap::new();
    for &n in nodes {
        if out.contains_key(&n) {
            continue;
        }
        let mut seen = BTreeSet::from([n]);
        let mut queue = VecDeque::from([n]);
        while let Some(x) = queue.pop_front() {
            for &y in adj.get(&x).into_iter().flatten() {
                if seen.insert(y) {
                    queue.push_back(y);
                }
            }
        }
        let id = seen.iter().filter_map(seed).min().unwrap_or_else(|| base + seen.first().unwrap());
        out.extend(seen.into_iter().map(|m| (m, id)));
    }
    out
}

/// Strongly connected components by mutual reachability: per node, the smallest id that it
/// reaches over `types` (in their direction) and that reaches it.
fn scc_ref(nodes: &[i64], rels: &Rels, types: &[&str]) -> BTreeMap<i64, i64> {
    let index: HashMap<i64, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    let mut adj = vec![Vec::new(); nodes.len()];
    for (a, b) in hops(rels, types, "NATURAL") {
        adj[index[&a]].push(index[&b]);
    }
    let reach: Vec<Vec<bool>> = (0..nodes.len())
        .map(|n| {
            let mut seen = vec![false; nodes.len()];
            seen[n] = true;
            let mut queue = VecDeque::from([n]);
            while let Some(x) = queue.pop_front() {
                for &y in &adj[x] {
                    if !seen[y] {
                        seen[y] = true;
                        queue.push_back(y);
                    }
                }
            }
            seen
        })
        .collect();
    let smallest = |i: usize| (0..nodes.len()).find(|&j| reach[i][j] && reach[j][i]).unwrap();
    (0..nodes.len()).map(|i| (nodes[i], nodes[smallest(i)])).collect()
}

/// Config map `cfg` (empty: none) with `setting` added.
fn with_setting(cfg: &str, setting: &str) -> String {
    match cfg.strip_suffix('}') {
        Some(head) if head != "{" => format!("{head}, {setting}}}"),
        _ => format!("{{{setting}}}"),
    }
}

/// node id → component id, from `algo.scc(cfg)`.
fn scc<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, i64> {
    per_node_int(db, &format!("CALL algo.scc({cfg})"), "componentId")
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

/// Label propagation as `algo.labelPropagation` runs it, over `rels` (by id) of `types`
/// (empty = all), each weighing its weight (1 without one, or without `weighted`):
///
/// * every node starts with its own label, or with that of the smallest node with the same
///   seed in `seeds` (node id → seed; a negative one or none: its own);
/// * an iteration takes the colours of `coloring_ref` with seed 0 in order, and the nodes of
///   a colour all at once take the label most of their neighbours' weight votes for (each
///   pair's weights added by relationship id, a label's votes by neighbour id; self-loops
///   and pairs of weight 0 do not vote), on a tie their own if tied, else the tied label of
///   highest `tie_rank` for `seed`;
/// * it stops after an iteration that changes nothing, or after `max`.
///
/// Returns node id → community id, the smallest node id with its label.
fn label_propagation_ref(
    nodes: &[i64],
    rels: &WeightedRels,
    types: &[&str],
    weighted: bool,
    seeds: &BTreeMap<i64, i64>,
    max: usize,
    seed: u64,
) -> BTreeMap<i64, i64> {
    // Nodes and labels (the node a label started at) by position in id order.
    let index: BTreeMap<i64, u32> = nodes.iter().enumerate().map(|(i, n)| (*n, i as u32)).collect();
    let plain: Vec<(i64, i64, String)> = rels.iter().map(|(a, b, t, _)| (*a, *b, t.clone())).collect();
    let color = coloring_ref(nodes, &plain, types, 0);
    let mut by_color: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for (n, c) in &color {
        by_color.entry(*c).or_default().push(*n);
    }
    let mut adj: BTreeMap<i64, BTreeMap<i64, f64>> = nodes.iter().map(|n| (*n, BTreeMap::new())).collect();
    for (a, b, t, w) in rels {
        if a != b && (types.is_empty() || types.contains(&t.as_str())) {
            let w = if weighted { w.unwrap_or(1.0) } else { 1.0 };
            *adj.get_mut(a).unwrap().entry(*b).or_default() += w;
            *adj.get_mut(b).unwrap().entry(*a).or_default() += w;
        }
    }
    let mut first: BTreeMap<i64, i64> = BTreeMap::new();
    let mut label: BTreeMap<i64, i64> = BTreeMap::new();
    for &n in nodes {
        let start = match seeds.get(&n) {
            Some(&seed) if seed >= 0 => *first.entry(seed).or_insert(n),
            _ => n,
        };
        label.insert(n, start);
    }
    for _ in 0..max {
        let mut changed = false;
        for class in by_color.values() {
            let mut moves = Vec::new();
            for n in class {
                let mut votes: BTreeMap<i64, f64> = BTreeMap::new();
                for (m, w) in &adj[n] {
                    if *w > 0.0 {
                        *votes.entry(label[m]).or_default() += w;
                    }
                }
                let most = votes.values().copied().fold(0.0, f64::max);
                let own = label[n];
                let new = if votes.is_empty() || votes.get(&own) == Some(&most) {
                    own
                } else {
                    let tied = votes.iter().filter(|(_, v)| **v == most).map(|(l, _)| *l);
                    tied.max_by_key(|l| tie_rank(seed, index[n], index[l])).unwrap()
                };
                if new != own {
                    moves.push((*n, new));
                }
            }
            changed |= !moves.is_empty();
            label.extend(moves);
        }
        if !changed {
            break;
        }
    }
    let mut smallest: BTreeMap<i64, i64> = BTreeMap::new();
    for (n, l) in &label {
        smallest.entry(*l).or_insert(*n);
    }
    label.iter().map(|(n, l)| (*n, smallest[l])).collect()
}

/// lowbias32 (Wellons): every input bit mixed into every output bit, a bijection.
fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// How label propagation with `seed` ranks label `label` at node `v` (both positions in
/// node-id order) on a tie: `seed` folded to 32 bits, then mixed with the node, then with
/// the label.
fn tie_rank(seed: u64, v: u32, label: u32) -> u32 {
    let key = mix32(seed as u32 ^ mix32((seed >> 32) as u32));
    mix32(label ^ mix32(v ^ key))
}

/// node id → community id, from `algo.labelPropagation(cfg)`.
fn lpa<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, i64> {
    per_node_int(db, &format!("CALL algo.labelPropagation({cfg})"), "communityId")
}

/// Community id → its node ids, ascending.
fn members(community: &BTreeMap<i64, i64>) -> BTreeMap<i64, Vec<i64>> {
    let mut out: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for (n, c) in community {
        out.entry(*c).or_default().push(*n);
    }
    out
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

    // Strongly connected components: mutual reachability, the same in either direction;
    // undirected, the weakly connected components.
    for (types, cfg) in [
        (vec![], "".to_string()),
        (vec!["A"], "{relationshipTypes: 'A'}".to_string()),
        (vec!["B", "A"], "{relationshipTypes: ['B', 'A', 'B'], orientation: 'NATURAL'}".to_string()),
        (vec!["B"], "{relationshipTypes: 'B'}".to_string()),
        (vec!["Missing"], "{relationshipTypes: 'Missing'}".to_string()),
    ] {
        let want = scc_ref(&nodes, &rels, &types);
        assert_eq!(scc(db, &cfg), want, "{cfg}");
        assert_eq!(scc(db, &with_setting(&cfg, "orientation: 'REVERSE'")), want, "{cfg}, reversed");
        let undirected = with_setting(&cfg, "orientation: 'undirected'");
        assert_eq!(scc(db, &undirected), wcc_ref(&nodes, &rels, &types), "{cfg}, undirected");
        if types.is_empty() {
            let sizes: BTreeMap<i64, usize> = want.values().fold(BTreeMap::new(), |mut m, c| {
                *m.entry(*c).or_default() += 1;
                m
            });
            let joined = sizes.values().filter(|s| **s > 1).count();
            assert!(joined > 1 && sizes.len() > joined + 10, "{} components, {joined} of several nodes", sizes.len());
        }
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
    check_label_propagation(db);
    check_sllpa(db);
    check_wcc_seeds(db);
    check_louvain(db);
    check_leiden(db);
    check_quality(db);
    check_kmeans(db);
}

/// `algo.kmeans` against the reference on the nodes of `load`, each with a vector, and with
/// a vector index on them.
fn check_kmeans<S: GraphStore>(db: &Database<S>) {
    rows(db, "MATCH (n:N) SET n.v = [n.id % 13 + n.id / 1000.0, (n.id * 7) % 11 - 5, toFloat(n.id % 3)]");
    let cases = [
        ("", vec![], KMEANS),
        (
            "k: 6, initialSampler: 'kmeans++', computeSilhouette: true",
            vec![],
            KMeansRef { k: 6, plus_plus: true, ..KMEANS },
        ),
        ("k: 4, similarity: 'COSINE', nodeLabels: 'X'", vec!["X"], KMeansRef { k: 4, cosine: true, ..KMEANS }),
        ("k: 5, numberOfRestarts: 3, nodeLabels: ['X', 'Y']", vec!["X", "Y"], KMeansRef { k: 5, restarts: 3, ..KMEANS }),
    ];
    let mut results = Vec::new();
    for (cfg, labels, s) in &cases {
        results.push(kmeans_checked(db, cfg, labels, *s, None));
    }
    rows(
        db,
        "CREATE VECTOR INDEX kv FOR (n:N) ON n.v \
         OPTIONS {indexConfig: {`vector.dimensions`: 3, `vector.similarity_function`: 'euclidean'}}",
    );
    for ((cfg, labels, s), want) in cases.iter().zip(&results) {
        assert_eq!(kmeans_checked(db, cfg, labels, *s, None), *want, "{cfg}, with an index");
    }
    rows(db, "DROP INDEX kv");
}

/// `algo.labelPropagation` against the reference: weights whole, fractional, 0 and missing;
/// seeds, some negative or null; relationship types, labelled subgraphs and
/// `maxIterations`. `orientation` changes nothing.
fn check_label_propagation<S: GraphStore>(db: &Database<S>) {
    rows(db, "MATCH ()-[r]->() WHERE id(r) % 4 <> 0 SET r.strength = toFloat(id(r) % 9) / 4.0");
    rows(db, "MATCH ()-[r]->() WHERE id(r) % 3 <> 0 SET r.count = id(r) % 5");
    rows(db, "MATCH (n:N) WHERE n.id % 5 = 0 SET n.seed = n.id % 3");
    rows(db, "MATCH (n:N) WHERE n.id % 35 = 10 SET n.seed = -1 - n.id % 2");
    rows(db, "MATCH (n:N) WHERE n.id % 7 = 5 SET n.seed = null");
    let labels = labels(db);
    let seeds = int_property(db, "seed");
    assert!(seeds.values().any(|s| *s < 0) && seeds.values().filter(|s| **s == 2).count() > 5, "{seeds:?}");
    let none = BTreeMap::new();
    type Case<'a> = (Vec<&'a str>, Vec<&'a str>, Option<&'a str>, bool, usize, u64, &'a str);
    let cases: [Case; 12] = [
        (vec![], vec![], None, false, 10, 0, ""),
        (vec![], vec![], None, false, 10, 0, "{orientation: 'REVERSE', maxIterations: 10}"),
        (vec![], vec![], Some("count"), false, 10, 0, "{relationshipWeightProperty: 'count'}"),
        (vec![], vec![], Some("strength"), false, 10, 0, "{relationshipWeightProperty: 'strength'}"),
        (
            vec![],
            vec!["A"],
            Some("strength"),
            true,
            10,
            0,
            "{relationshipTypes: 'A', relationshipWeightProperty: 'strength', seedProperty: 'seed'}",
        ),
        (vec![], vec!["B"], None, false, 10, 0, "{relationshipTypes: ['B'], relationshipWeightProperty: null}"),
        (vec![], vec![], None, true, 2, 0, "{seedProperty: 'seed', maxIterations: 2, orientation: 'UNDIRECTED'}"),
        (vec!["X"], vec![], None, false, 10, 0, "{nodeLabels: 'X'}"),
        (
            vec!["X", "Y"],
            vec!["A"],
            Some("count"),
            true,
            1,
            0,
            "{nodeLabels: ['Y', 'X'], relationshipTypes: 'A', relationshipWeightProperty: 'count', \
             seedProperty: 'seed', maxIterations: 1}",
        ),
        (vec!["Missing"], vec![], None, false, 10, 0, "{nodeLabels: 'Missing'}"),
        (vec![], vec![], None, false, 10, 7, "{randomSeed: 7}"),
        (
            vec!["X"],
            vec![],
            Some("count"),
            true,
            10,
            u64::MAX,
            "{nodeLabels: 'X', relationshipWeightProperty: 'count', seedProperty: 'seed', randomSeed: -1}",
        ),
    ];
    for (want, types, weight, seeded, max, seed, cfg) in cases {
        let keep: BTreeSet<i64> =
            labels.iter().filter(|(_, l)| want.is_empty() || l.iter().any(|l| want.contains(&l.as_str()))).map(|(n, _)| *n).collect();
        let nodes: Vec<i64> = keep.iter().copied().collect();
        let rels: Vec<_> =
            weighted_edges(db, weight.unwrap_or("count")).into_iter().filter(|r| keep.contains(&r.0) && keep.contains(&r.1)).collect();
        let reference =
            label_propagation_ref(&nodes, &rels, &types, weight.is_some(), if seeded { &seeds } else { &none }, max, seed);
        let got = lpa(db, cfg);
        assert_eq!(got, reference, "{cfg}");
        if want.is_empty() && types.is_empty() && !seeded {
            let groups = members(&got);
            let joined = groups.values().filter(|m| m.len() > 2).count();
            assert!(joined > 4 && groups.len() > joined, "{cfg}: {} communities, {joined} of three or more", groups.len());
        }
    }
    // Weights change the result here, and so do seeds and the random seed.
    assert_ne!(lpa(db, ""), lpa(db, "{relationshipWeightProperty: 'strength'}"));
    assert_ne!(lpa(db, ""), lpa(db, "{seedProperty: 'seed'}"));
    assert_ne!(lpa(db, ""), lpa(db, "{randomSeed: 7}"));
    assert_eq!(lpa(db, ""), lpa(db, "{randomSeed: 0}"));
}

/// `algo.wcc` with `seedProperty`: the seeds of label propagation (some negative or null),
/// with relationship types and labelled subgraphs; then its own written ids as seeds.
fn check_wcc_seeds<S: GraphStore>(db: &Database<S>) {
    let (nodes, rels) = edges(db);
    let labels = labels(db);
    let seeds = int_property(db, "seed");
    for (want, types, cfg) in [
        (vec![], vec![], "{seedProperty: 'seed'}"),
        (vec![], vec!["B"], "{seedProperty: 'seed', relationshipTypes: 'B', orientation: 'REVERSE'}"),
        (vec!["X", "Y"], vec!["A"], "{seedProperty: 'seed', nodeLabels: ['X', 'Y'], relationshipTypes: 'A'}"),
        (vec!["Missing"], vec![], "{seedProperty: 'seed', nodeLabels: 'Missing'}"),
    ] {
        let keep: BTreeSet<i64> = nodes
            .iter()
            .copied()
            .filter(|n| want.is_empty() || labels[n].iter().any(|l| want.contains(&l.as_str())))
            .collect();
        let (sub, sub_rels) = induced(&nodes, &rels, &keep);
        let got = per_node_int(db, &format!("CALL algo.wcc({cfg})"), "componentId");
        assert_eq!(got, wcc_seeded_ref(&sub, &sub_rels, &types, &seeds), "{cfg}");
        if want.is_empty() {
            // Seeds 0, 1 and 2 join components, and others have no seed.
            let ids: BTreeSet<i64> = got.values().copied().collect();
            assert!(ids.contains(&0) && ids.iter().filter(|c| **c > 2).count() > 2, "{cfg}: {ids:?}");
        }
    }
    // Without any seed, the ids are those without seedProperty.
    assert_eq!(per_node_int(db, "CALL algo.wcc({seedProperty: 'noSuchKey'})", "componentId"), wcc_ref(&nodes, &rels, &[]));
    // Written ids as seeds give the same ids again.
    for types in ["'A'", "'B'"] {
        let plain = per_node_int(db, &format!("CALL algo.wcc({{relationshipTypes: {types}}})"), "componentId");
        rows(db, &format!("CALL algo.wcc.write({{relationshipTypes: {types}, writeProperty: 'wcc'}})"));
        let cfg = format!("CALL algo.wcc({{relationshipTypes: {types}, seedProperty: 'wcc'}})");
        assert_eq!(per_node_int(db, &cfg, "componentId"), plain, "{types}");
    }
    rows(db, "MATCH (n) REMOVE n.wcc");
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

        assert_eq!(scc(db, &format!("{{{cfg}}}")), scc_ref(&sub, &sub_rels, &[]), "{cfg}: strong components");
        let got = scc(db, &format!("{{{cfg}, relationshipTypes: 'A', orientation: 'REVERSE'}}"));
        assert_eq!(got, scc_ref(&sub, &sub_rels, &["A"]), "{cfg}: strong components of A");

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

/// Relationships with their property `key` as weight, by id, from Cypher.
fn weighted_edges<S: GraphStore>(db: &Database<S>, key: &str) -> Vec<(i64, i64, String, Option<f64>)> {
    rows(db, &format!("MATCH (a)-[r]->(b) RETURN id(a), id(b), type(r), r.{key} ORDER BY id(r)"))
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
    let procedures = [
        ("algo.wcc", "componentId"),
        ("algo.scc", "componentId"),
        ("algo.labelPropagation", "communityId"),
        ("algo.louvain", "communityId"),
        ("algo.leiden", "communityId"),
    ];
    for (name, field) in procedures {
        let cfgs = ["relationshipTypes: 'B'", "nodeLabels: ['X', 'Y'], relationshipTypes: 'A'", "orientation: 'REVERSE'"];
        for cfg in cfgs {
            let plain = per_node_int(db, &format!("CALL {name}({{{cfg}}})"), field);
            let off = per_node_int(db, &format!("CALL {name}({{{cfg}, consecutiveIds: false}})"), field);
            let on = per_node_int(db, &format!("CALL {name}({{{cfg}, consecutiveIds: true}})"), field);
            assert_eq!(off, plain, "{name} {cfg}");
            let smallest: Vec<i64> = plain.values().copied().collect::<BTreeSet<_>>().into_iter().collect();
            assert!(smallest.len() > 4, "{name} {cfg}: {} components", smallest.len());
            let want: BTreeMap<i64, i64> =
                plain.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect();
            assert_eq!(on, want, "{name} {cfg}");
        }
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
                "algo.correlate",
                "algo.correlate.stats",
                "algo.correlate.write",
                "algo.hdbscan",
                "algo.hdbscan.stats",
                "algo.hdbscan.write",
                "algo.k1coloring",
                "algo.k1coloring.stats",
                "algo.k1coloring.write",
                "algo.kcore",
                "algo.kcore.stats",
                "algo.kcore.write",
                "algo.kmeans",
                "algo.kmeans.stats",
                "algo.kmeans.write",
                "algo.knn",
                "algo.knn.stats",
                "algo.knn.write",
                "algo.labelPropagation",
                "algo.labelPropagation.stats",
                "algo.labelPropagation.write",
                "algo.leiden",
                "algo.leiden.stats",
                "algo.leiden.write",
                "algo.localClusteringCoefficient",
                "algo.localClusteringCoefficient.stats",
                "algo.localClusteringCoefficient.write",
                "algo.louvain",
                "algo.louvain.stats",
                "algo.louvain.write",
                "algo.modularity",
                "algo.pageRank",
                "algo.pageRank.stats",
                "algo.pageRank.write",
                "algo.scc",
                "algo.scc.stats",
                "algo.scc.write",
                "algo.sllpa",
                "algo.sllpa.stats",
                "algo.sllpa.write",
                "algo.triangleCount",
                "algo.triangleCount.stats",
                "algo.triangleCount.write",
                "algo.wcc",
                "algo.wcc.stats",
                "algo.wcc.write",
            ]
                .map(|s| ResultValue::String(s.into()))
                .to_vec()
        )
    );
    for (q, msg) in [
        (
            "CALL algo.wcc({colour: 1})",
            "unknown setting `colour` (known: nodeLabels, relationshipTypes, orientation, seedProperty, consecutiveIds)",
        ),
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
        (
            "CALL algo.scc({maxIterations: 3})",
            "algo.scc: unknown setting `maxIterations` (known: nodeLabels, relationshipTypes, orientation, \
             consecutiveIds)",
        ),
        ("CALL algo.scc({randomSeed: 1})", "unknown setting `randomSeed`"),
        ("CALL algo.scc({seedProperty: 'n'})", "unknown setting `seedProperty`"),
        ("CALL algo.scc({orientation: 'SIDEWAYS'})", "orientation must be"),
        ("CALL algo.scc({orientation: true})", "algo.scc: `orientation` must be a string, not BOOLEAN"),
        ("CALL algo.scc({consecutiveIds: 'yes'})", "algo.scc: `consecutiveIds` must be a boolean, not STRING"),
        ("CALL algo.scc({nodeLabels: 1})", "algo.scc: `nodeLabels` must be a string or a list of strings, not INTEGER"),
        ("CALL algo.scc({relationshipTypes: ['L', 2]})", "algo.scc: `relationshipTypes` holds INTEGER, not a string"),
        ("CALL algo.scc(true)", "algo.scc: the configuration must be a map, not BOOLEAN"),
        (
            "CALL algo.labelPropagation({minCommunitySize: 2})",
            "algo.labelPropagation: unknown setting `minCommunitySize` (known: nodeLabels, relationshipTypes, \
             orientation, relationshipWeightProperty, seedProperty, maxIterations, randomSeed, consecutiveIds)",
        ),
        ("CALL algo.labelPropagation({nodeWeightProperty: 'w'})", "unknown setting `nodeWeightProperty`"),
        ("CALL algo.labelPropagation({randomSeed: 1.5})", "algo.labelPropagation: `randomSeed` must be an integer, not FLOAT"),
        ("CALL algo.labelPropagation({communityProperty: 'n'})", "unknown setting `communityProperty`"),
        ("CALL algo.labelPropagation({maxIterations: 0})", "algo.labelPropagation: `maxIterations` must be at least 1, not 0"),
        ("CALL algo.labelPropagation({maxIterations: -3})", "`maxIterations` must be at least 1, not -3"),
        ("CALL algo.labelPropagation({maxIterations: 2.5})", "algo.labelPropagation: `maxIterations` must be an integer, not FLOAT"),
        ("CALL algo.labelPropagation({maxIterations: '5'})", "`maxIterations` must be an integer, not STRING"),
        ("CALL algo.labelPropagation({seedProperty: 1})", "algo.labelPropagation: `seedProperty` must be a string, not INTEGER"),
        ("CALL algo.labelPropagation({relationshipWeightProperty: ['w']})", "`relationshipWeightProperty` must be a string, not LIST"),
        ("CALL algo.labelPropagation({consecutiveIds: 'no'})", "algo.labelPropagation: `consecutiveIds` must be a boolean, not STRING"),
        ("CALL algo.labelPropagation({orientation: 'SIDEWAYS'})", "orientation must be"),
        (
            "CALL algo.labelPropagation({nodeLabels: 1})",
            "algo.labelPropagation: `nodeLabels` must be a string or a list of strings, not INTEGER",
        ),
        ("CALL algo.labelPropagation({relationshipTypes: ['L', 2]})", "`relationshipTypes` holds INTEGER, not a string"),
        ("CALL algo.labelPropagation(3)", "algo.labelPropagation: the configuration must be a map, not INTEGER"),
        (
            "CALL algo.labelPropagation({seedProperty: 'n'})",
            "algo.labelPropagation: a seed must be an integer, but `n` of node",
        ),
        (
            "CALL algo.louvain({minCommunitySize: 2})",
            "algo.louvain: unknown setting `minCommunitySize` (known: nodeLabels, relationshipTypes, orientation, \
             relationshipWeightProperty, seedProperty, maxLevels, maxIterations, tolerance, gamma, \
             includeIntermediateCommunities, consecutiveIds)",
        ),
        ("CALL algo.louvain({theta: 0.01})", "unknown setting `theta`"),
        ("CALL algo.louvain({randomSeed: 1})", "unknown setting `randomSeed`"),
        ("CALL algo.louvain({maxLevels: 0})", "algo.louvain: `maxLevels` must be at least 1, not 0"),
        ("CALL algo.louvain({maxLevels: -1})", "`maxLevels` must be at least 1, not -1"),
        ("CALL algo.louvain({maxLevels: 1.5})", "algo.louvain: `maxLevels` must be an integer, not FLOAT"),
        ("CALL algo.louvain({maxIterations: 0})", "algo.louvain: `maxIterations` must be at least 1, not 0"),
        ("CALL algo.louvain({maxIterations: '10'})", "algo.louvain: `maxIterations` must be an integer, not STRING"),
        ("CALL algo.louvain({tolerance: -0.1})", "algo.louvain: `tolerance` must be at least 0, not -0.1"),
        ("CALL algo.louvain({tolerance: 0.0 / 0.0})", "algo.louvain: `tolerance` must be at least 0, not NaN"),
        ("CALL algo.louvain({tolerance: 'low'})", "algo.louvain: `tolerance` must be a number, not STRING"),
        ("CALL algo.louvain({gamma: 0})", "algo.louvain: `gamma` must be a finite number above 0, not 0"),
        ("CALL algo.louvain({gamma: -1.0})", "`gamma` must be a finite number above 0, not -1"),
        ("CALL algo.louvain({gamma: 1.0 / 0.0})", "`gamma` must be a finite number above 0, not inf"),
        ("CALL algo.louvain({gamma: true})", "algo.louvain: `gamma` must be a number, not BOOLEAN"),
        (
            "CALL algo.louvain({includeIntermediateCommunities: 1})",
            "algo.louvain: `includeIntermediateCommunities` must be a boolean, not INTEGER",
        ),
        ("CALL algo.louvain({consecutiveIds: 'yes'})", "algo.louvain: `consecutiveIds` must be a boolean, not STRING"),
        (
            "CALL algo.louvain({consecutiveIds: true, includeIntermediateCommunities: true})",
            "algo.louvain: `consecutiveIds` cannot be combined with `includeIntermediateCommunities`",
        ),
        ("CALL algo.louvain({seedProperty: 2})", "algo.louvain: `seedProperty` must be a string, not INTEGER"),
        ("CALL algo.louvain({relationshipWeightProperty: 1})", "`relationshipWeightProperty` must be a string, not INTEGER"),
        ("CALL algo.louvain({orientation: 'SIDEWAYS'})", "orientation must be"),
        ("CALL algo.louvain({nodeLabels: 1})", "algo.louvain: `nodeLabels` must be a string or a list of strings, not INTEGER"),
        ("CALL algo.louvain({relationshipTypes: ['L', 2]})", "algo.louvain: `relationshipTypes` holds INTEGER, not a string"),
        ("CALL algo.louvain([])", "algo.louvain: the configuration must be a map, not LIST"),
        ("CALL algo.louvain({seedProperty: 'n'})", "algo.louvain: a seed must be an integer, but `n` of node"),
        (
            "CALL algo.leiden({minCommunitySize: 2})",
            "algo.leiden: unknown setting `minCommunitySize` (known: nodeLabels, relationshipTypes, orientation, \
             relationshipWeightProperty, seedProperty, maxLevels, maxIterations, tolerance, gamma, theta, randomSeed, \
             includeIntermediateCommunities, consecutiveIds)",
        ),
        ("CALL algo.leiden({quality: 'CPM'})", "algo.leiden: unknown setting `quality`"),
        ("CALL algo.leiden({theta: 0})", "algo.leiden: `theta` must be a finite number above 0, not 0"),
        ("CALL algo.leiden({theta: -0.5})", "algo.leiden: `theta` must be a finite number above 0, not -0.5"),
        ("CALL algo.leiden({theta: 1.0 / 0.0})", "algo.leiden: `theta` must be a finite number above 0, not inf"),
        ("CALL algo.leiden({theta: 0.0 / 0.0})", "algo.leiden: `theta` must be a finite number above 0, not NaN"),
        ("CALL algo.leiden({theta: '0.01'})", "algo.leiden: `theta` must be a number, not STRING"),
        ("CALL algo.leiden({randomSeed: -1})", "algo.leiden: `randomSeed` must be at least 0, not -1"),
        ("CALL algo.leiden({randomSeed: 1.5})", "algo.leiden: `randomSeed` must be an integer, not FLOAT"),
        ("CALL algo.leiden({randomSeed: 'seven'})", "algo.leiden: `randomSeed` must be an integer, not STRING"),
        ("CALL algo.leiden({maxLevels: 0})", "algo.leiden: `maxLevels` must be at least 1, not 0"),
        ("CALL algo.leiden({maxIterations: 0})", "algo.leiden: `maxIterations` must be at least 1, not 0"),
        ("CALL algo.leiden({tolerance: -1})", "algo.leiden: `tolerance` must be at least 0, not -1"),
        ("CALL algo.leiden({gamma: 0})", "algo.leiden: `gamma` must be a finite number above 0, not 0"),
        ("CALL algo.leiden({gamma: 'high'})", "algo.leiden: `gamma` must be a number, not STRING"),
        (
            "CALL algo.leiden({includeIntermediateCommunities: 'yes'})",
            "algo.leiden: `includeIntermediateCommunities` must be a boolean, not STRING",
        ),
        (
            "CALL algo.leiden({consecutiveIds: true, includeIntermediateCommunities: true})",
            "algo.leiden: `consecutiveIds` cannot be combined with `includeIntermediateCommunities`",
        ),
        ("CALL algo.leiden({seedProperty: 2})", "algo.leiden: `seedProperty` must be a string, not INTEGER"),
        (
            "CALL algo.leiden({relationshipWeightProperty: true})",
            "`relationshipWeightProperty` must be a string, not BOOLEAN",
        ),
        ("CALL algo.leiden({orientation: 'SIDEWAYS'})", "orientation must be"),
        (
            "CALL algo.leiden({nodeLabels: 1})",
            "algo.leiden: `nodeLabels` must be a string or a list of strings, not INTEGER",
        ),
        ("CALL algo.leiden({relationshipTypes: [2]})", "algo.leiden: `relationshipTypes` holds INTEGER, not a string"),
        ("CALL algo.leiden('x')", "algo.leiden: the configuration must be a map, not STRING"),
        ("CALL algo.leiden({seedProperty: 'n'})", "algo.leiden: a seed must be an integer, but `n` of node"),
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
    // Strong components: the cycle a, b, c, and d, e and f each alone.
    let strong =
        "CALL algo.scc({consecutiveIds: true}) YIELD node, componentId RETURN node.n + componentId ORDER BY node.n";
    assert_eq!(tx.execute(strong).unwrap().rows, named(&["a0", "b0", "c0", "d1", "e2", "f3"]));
    // Label propagation: the cycle a, b, c with d, and e with f.
    let communities = "CALL algo.labelPropagation({consecutiveIds: true}) YIELD node, communityId \
                       RETURN node.n + communityId ORDER BY node.n";
    assert_eq!(tx.execute(communities).unwrap().rows, named(&["a0", "b0", "c0", "d0", "e1", "f1"]));
    let r = tx.execute("CALL algo.labelPropagation({nodeLabels: 'Q'}) YIELD node, communityId RETURN node.n, communityId = id(node)");
    assert_eq!(r.unwrap().rows, [[ResultValue::String("f".into()), ResultValue::Bool(true)]]);
    // Louvain: the triangle a, b, c with d, and e with f. Without f (m = 4), b joins d
    // rather than a and c, which a joined first (gain 1 - 1 * 3/8 against 2 - 4 * 3/8), and
    // no move gains from there.
    let louvain = |cfg: &str| {
        format!("CALL algo.louvain({cfg}) YIELD node, communityId RETURN node.n + communityId ORDER BY node.n")
    };
    assert_eq!(tx.execute(&louvain("{consecutiveIds: true}")).unwrap().rows, named(&["a0", "b0", "c0", "d0", "e1", "f1"]));
    let p = tx.execute(&louvain("{consecutiveIds: true, nodeLabels: 'P'}")).unwrap().rows;
    assert_eq!(p, named(&["a0", "b1", "c0", "d1", "e2"]));
    let levels = "CALL algo.louvain({includeIntermediateCommunities: true}) YIELD node, communityId, intermediateCommunityIds \
                  WHERE node.n = 'f' RETURN intermediateCommunityIds[-1] = communityId, communityId = id(node)";
    assert_eq!(tx.execute(levels).unwrap().rows, [[ResultValue::Bool(true), ResultValue::Bool(false)]]);
    // Leiden: the same communities here.
    let leiden = |cfg: &str| {
        format!("CALL algo.leiden({cfg}) YIELD node, communityId RETURN node.n + communityId ORDER BY node.n")
    };
    assert_eq!(
        tx.execute(&leiden("{consecutiveIds: true}")).unwrap().rows,
        named(&["a0", "b0", "c0", "d0", "e1", "f1"])
    );
    let p = tx.execute(&leiden("{consecutiveIds: true, nodeLabels: 'P', randomSeed: 3}")).unwrap().rows;
    assert_eq!(p, named(&["a0", "b1", "c0", "d1", "e2"]));
    tx.rollback();
    assert_eq!(rows(&db, &leiden("{consecutiveIds: true}")), named(&["a0", "b1", "c0", "d1"]));
    assert_eq!(rows(&db, &louvain("{consecutiveIds: true}")), named(&["a0", "b1", "c0", "d1"]));
    assert_eq!(rows(&db, communities), named(&["a0", "b0", "c0", "d0"]));
    assert_eq!(rows(&db, strong), named(&["a0", "b0", "c0", "d1"]));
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
        "CALL algo.scc()",
        "CALL algo.labelPropagation()",
        "CALL algo.louvain()",
        "CALL algo.leiden()",
        "CALL algo.kmeans({nodeProperty: 'n'})",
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

/// `algo.wcc` component ids by node name.
fn wcc_by_name<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<String, i64> {
    rows(db, &format!("CALL algo.wcc({cfg}) YIELD node, componentId RETURN node.name, componentId"))
        .iter()
        .map(|r| {
            let ResultValue::String(name) = &r[0] else { panic!("{r:?}") };
            (name.to_string(), int(&r[1]))
        })
        .collect()
}

/// `seedProperty`: written ids stay stable across changes, seeded components that join
/// take the smallest seed, and a component without one gets an id above the largest seed.
#[test]
fn wcc_seed_property() {
    let db = Database::in_memory();
    rows(&db, "CREATE (:P {name: 'a'})-[:L]->(:P {name: 'b'}), (:P {name: 'c'})-[:L]->(:P {name: 'd'}), (:P {name: 'e'})");
    rows(&db, "CREATE (:P {name: 'f'})-[:L]->(:P {name: 'g'})");
    let id = ids_by_name(&db);
    let named = |pairs: &[(&str, i64)]| pairs.iter().map(|(n, c)| (n.to_string(), *c)).collect::<BTreeMap<_, _>>();

    // The write form stores the ids the stream form yields.
    let r = rows(&db, "CALL algo.wcc.write({writeProperty: 'comp'}) YIELD componentCount, nodePropertiesWritten");
    assert_eq!(r[0], [ResultValue::Int(4), ResultValue::Int(7)]);
    let first = wcc_by_name(&db, "");
    let written = rows(&db, "MATCH (n) RETURN n.name, n.comp ORDER BY n.name");
    assert_eq!(written.iter().map(|r| int(&r[1])).collect::<Vec<_>>(), first.values().copied().collect::<Vec<_>>());
    // Seeded with them, the same ids.
    assert_eq!(wcc_by_name(&db, "{seedProperty: 'comp'}"), first);

    // A new node, and an edge that joins e to c and d: the old ids stay, and h gets one
    // above the largest seed (f's id).
    rows(&db, "CREATE (:P {name: 'h'})");
    rows(&db, "MATCH (d {name: 'd'}), (e {name: 'e'}) CREATE (d)-[:L]->(e)");
    let id = {
        let mut all = id;
        all.extend(ids_by_name(&db));
        all
    };
    let h = id["f"] + 1 + id["h"];
    let want = named(&[
        ("a", id["a"]),
        ("b", id["a"]),
        ("c", id["c"]),
        ("d", id["c"]),
        ("e", id["c"]),
        ("f", id["f"]),
        ("g", id["f"]),
        ("h", h),
    ]);
    assert_eq!(wcc_by_name(&db, "{seedProperty: 'comp'}"), want);
    // Written back and run again, every id stays.
    let r = rows(&db, "CALL algo.wcc.write({seedProperty: 'comp', writeProperty: 'comp'}) YIELD componentCount, nodePropertiesWritten");
    assert_eq!(r[0], [ResultValue::Int(4), ResultValue::Int(8)]);
    assert_eq!(rows(&db, "MATCH (n {name: 'h'}) RETURN n.comp")[0][0], ResultValue::Int(h));
    assert_eq!(wcc_by_name(&db, "{seedProperty: 'comp'}"), want);
    // Without seeds, the ids are the smallest node ids again.
    assert_eq!(wcc_by_name(&db, "")["h"], id["h"]);

    // Two seeded components joined: both take the smaller seed.
    rows(&db, "MATCH (b {name: 'b'}), (g {name: 'g'}) CREATE (b)-[:L]->(g)");
    let got = wcc_by_name(&db, "{seedProperty: 'comp'}");
    for n in ["a", "b", "f", "g"] {
        assert_eq!(got[n], id["a"].min(id["f"]), "{n}");
    }
    let r = rows(&db, "CALL algo.wcc.stats({seedProperty: 'comp'}) YIELD componentCount");
    assert_eq!(r[0][0], ResultValue::Int(3));

    // Seeds of their own: the smallest in a component wins, whatever the node order.
    rows(&db, "MATCH (n) SET n.s = CASE n.name WHEN 'a' THEN 70 WHEN 'g' THEN 30 WHEN 'd' THEN 500 WHEN 'e' THEN -4 END");
    let got = wcc_by_name(&db, "{seedProperty: 's'}");
    assert_eq!((got["a"], got["b"], got["f"], got["g"]), (30, 30, 30, 30));
    assert_eq!((got["c"], got["d"], got["e"]), (500, 500, 500));
    // h has no seed (null), so it gets the largest seed + 1 + its id.
    assert_eq!(got["h"], 501 + id["h"]);
    // The same seed in two components joins them, as if related.
    rows(&db, "MATCH (h {name: 'h'}) SET h.s = 500");
    let got = wcc_by_name(&db, "{seedProperty: 's'}");
    assert_eq!((got["c"], got["h"]), (500, 500));
    assert_eq!(rows(&db, "CALL algo.wcc.stats({seedProperty: 's'}) YIELD componentCount")[0][0], ResultValue::Int(2));

    // nodeLabels: only the covered nodes' seeds count, the largest among them too.
    rows(&db, "MATCH (n) WHERE n.name IN ['c', 'h'] SET n:Q");
    rows(&db, "MATCH (n {name: 'h'}) SET n.s = null");
    let got = wcc_by_name(&db, "{seedProperty: 's', nodeLabels: 'Q'}");
    assert_eq!(got, named(&[("c", id["c"]), ("h", id["h"])]));
    rows(&db, "MATCH (n {name: 'c'}) SET n.s = 9");
    let got = wcc_by_name(&db, "{seedProperty: 's', nodeLabels: 'Q'}");
    assert_eq!(got, named(&[("c", 9), ("h", 10 + id["h"])]));

    // An unseeded component's id must fit in an integer; a seeded one may be the largest.
    rows(&db, "MATCH (n {name: 'c'}), (d {name: 'd'}) SET n.s = 9223372036854775807, d.s = null");
    let e = db.execute("CALL algo.wcc({seedProperty: 's'})").unwrap_err().to_string();
    let over = i64::MAX as u128 + 1 + id["h"] as u128;
    assert!(e.contains(&format!("algo.wcc: a component without a seed would get id {over}")), "{e}");
    rows(&db, "MATCH (n {name: 'h'}) SET n.s = 1");
    let got = wcc_by_name(&db, "{seedProperty: 's'}");
    assert_eq!((got["c"], got["d"], got["e"], got["h"]), (i64::MAX, i64::MAX, i64::MAX, 1));

    // A seed that is not an integer names the node and the property.
    for (value, kind) in [("1.5", "FLOAT"), ("'x'", "STRING"), ("[1]", "LIST")] {
        rows(&db, &format!("MATCH (n {{name: 'e'}}) SET n.s = {value}"));
        for form in ["algo.wcc", "algo.wcc.stats"] {
            let e = db.execute(&format!("CALL {form}({{seedProperty: 's'}})")).unwrap_err().to_string();
            let want = format!("algo.wcc: a seed must be an integer, but `s` of node {} is {kind}", id["e"]);
            assert!(e.contains(&want), "{form} {value}: {e}");
        }
    }
    let e = db.execute("CALL algo.wcc.write({seedProperty: 's', writeProperty: 'out'})").unwrap_err().to_string();
    assert!(e.contains("a seed must be an integer, but `s` of node"), "{e}");
    assert_eq!(rows(&db, "MATCH (n) WHERE n.out IS NOT NULL RETURN count(*)")[0][0], ResultValue::Int(0));

    // consecutiveIds is not for seeds; seedProperty must name a property.
    for (q, msg) in [
        ("CALL algo.wcc({seedProperty: 'comp', consecutiveIds: true})", "algo.wcc: `consecutiveIds` cannot be combined with `seedProperty`"),
        ("CALL algo.wcc.stats({seedProperty: 'comp', consecutiveIds: true})", "cannot be combined with `seedProperty`"),
        ("CALL algo.wcc({seedProperty: 1})", "algo.wcc: `seedProperty` must be a string, not INTEGER"),
    ] {
        let e = db.execute(q).unwrap_err().to_string();
        assert!(e.contains(msg), "{q}: {e}");
    }
    // consecutiveIds false, or seedProperty null, is left out.
    assert_eq!(wcc_by_name(&db, "{seedProperty: 'comp', consecutiveIds: false}"), wcc_by_name(&db, "{seedProperty: 'comp'}"));
    assert_eq!(wcc_by_name(&db, "{seedProperty: null, consecutiveIds: true}").values().max(), Some(&2));
}

/// The components of `algo.scc(cfg)` on nodes with a `name`: each as its names, sorted,
/// with its component id.
fn scc_by_name<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<Vec<String>, i64> {
    let mut by_id: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    for r in rows(db, &format!("CALL algo.scc({cfg}) YIELD node, componentId RETURN node.name, componentId")) {
        let ResultValue::String(name) = &r[0] else { panic!("{r:?}") };
        by_id.entry(int(&r[1])).or_default().push(name.to_string());
    }
    by_id
        .into_iter()
        .map(|(id, mut names)| {
            names.sort();
            (names, id)
        })
        .collect()
}

/// Node id by `name`, from Cypher.
fn ids_by_name<S: GraphStore>(db: &Database<S>) -> BTreeMap<String, i64> {
    rows(db, "MATCH (n) RETURN n.name, id(n)")
        .iter()
        .map(|r| {
            let ResultValue::String(name) = &r[0] else { panic!("{r:?}") };
            (name.to_string(), int(&r[1]))
        })
        .collect()
}

/// `groups` with their ids: the smallest node id in each, or 0, 1, 2, … in that order.
fn named_components(ids: &BTreeMap<String, i64>, groups: &[&[&str]], consecutive: bool) -> BTreeMap<Vec<String>, i64> {
    let mut out: Vec<(Vec<String>, i64)> = groups
        .iter()
        .map(|g| {
            let mut names: Vec<String> = g.iter().map(|n| n.to_string()).collect();
            names.sort();
            let smallest = names.iter().map(|n| ids[n]).min().unwrap();
            (names, smallest)
        })
        .collect();
    out.sort_by_key(|(_, id)| *id);
    out.into_iter().enumerate().map(|(i, (names, id))| (names, if consecutive { i as i64 } else { id })).collect()
}

/// The example of the Neo4j GDS documentation for `gds.scc.stream`: GDS's grouping, with
/// the ids of this procedure.
#[test]
fn scc_of_the_gds_example() {
    let db = Database::in_memory();
    gpu_backend(&db);
    rows(
        &db,
        "CREATE (alice:User {name: 'Alice'}), (bridget:User {name: 'Bridget'}), \
         (charles:User {name: 'Charles'}), (doug:User {name: 'Doug'}), (mark:User {name: 'Mark'}), \
         (michael:User {name: 'Michael'}), \
         (alice)-[:FOLLOW]->(bridget), (alice)-[:FOLLOW]->(charles), (mark)-[:FOLLOW]->(doug), \
         (mark)-[:FOLLOW]->(michael), (bridget)-[:FOLLOW]->(michael), (doug)-[:FOLLOW]->(mark), \
         (michael)-[:FOLLOW]->(alice), (alice)-[:FOLLOW]->(michael), (bridget)-[:FOLLOW]->(alice), \
         (michael)-[:FOLLOW]->(bridget)",
    );
    let ids = ids_by_name(&db);
    let groups: [&[&str]; 3] = [&["Alice", "Bridget", "Michael"], &["Charles"], &["Doug", "Mark"]];
    let got = scc_by_name(&db, "");
    assert_eq!(got, named_components(&ids, &groups, false));
    assert_eq!(got.len(), 3);
    for orientation in ["NATURAL", "REVERSE"] {
        let cfg = format!("{{nodeLabels: 'User', relationshipTypes: 'FOLLOW', orientation: '{orientation}'}}");
        assert_eq!(scc_by_name(&db, &cfg), got, "{orientation}");
    }
    assert_eq!(scc_by_name(&db, "{consecutiveIds: true}"), named_components(&ids, &groups, true));
    // Undirected, all six are one component, as algo.wcc says.
    let all: [&[&str]; 1] = [&["Alice", "Bridget", "Charles", "Doug", "Mark", "Michael"]];
    assert_eq!(scc_by_name(&db, "{orientation: 'UNDIRECTED'}"), named_components(&ids, &all, false));
    let (nodes, rels) = edges(&db);
    assert_eq!(scc(&db, "{orientation: 'UNDIRECTED'}"), wcc_ref(&nodes, &rels, &[]));
    assert_eq!(scc(&db, ""), scc_ref(&nodes, &rels, &[]));
}

/// Graphs whose strong components are known: a cycle is one, a path or a DAG gives one per
/// node, two cycles joined one way stay two. Self-loops change nothing.
#[test]
fn scc_known_answers() {
    let nodes = |n: i64| format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i}})", n - 1);
    let link = |cond: &str| format!("MATCH (a:V), (b:V) WHERE {cond} CREATE (a)-[:E]->(b)");
    // 0 → 1 → 2 → 0 and 3 → 4 → 5 → 6 → 3.
    let two_cycles = || link("(a.i < 3 AND b.i = (a.i + 1) % 3) OR (a.i >= 3 AND b.i = 3 + (a.i - 2) % 4)");
    // Each case: its statements, then the components as lists of `i`.
    type Case = (&'static str, Vec<String>, Vec<Vec<i64>>);
    let cases: Vec<Case> = vec![
        ("a cycle of 2", vec![nodes(2), link("a.i <> b.i")], vec![vec![0, 1]]),
        ("a cycle of 7", vec![nodes(7), link("b.i = (a.i + 1) % 7")], vec![(0..7).collect()]),
        ("a cycle against id order", vec![nodes(7), link("b.i = (a.i + 6) % 7")], vec![(0..7).collect()]),
        ("a path", vec![nodes(8), link("b.i = a.i + 1")], (0..8).map(|i| vec![i]).collect()),
        ("a path against id order", vec![nodes(8), link("b.i = a.i - 1")], (0..8).map(|i| vec![i]).collect()),
        ("a DAG", vec![nodes(10), link("a.i < b.i AND (b.i - a.i) % 3 <> 0")], (0..10).map(|i| vec![i]).collect()),
        (
            "two cycles joined one way",
            vec![nodes(7), two_cycles(), link("a.i = 1 AND b.i = 5")],
            vec![vec![0, 1, 2], vec![3, 4, 5, 6]],
        ),
        (
            "two cycles joined the other way",
            vec![nodes(7), two_cycles(), link("a.i = 6 AND b.i = 0")],
            vec![vec![0, 1, 2], vec![3, 4, 5, 6]],
        ),
        (
            "a cycle with a tail in and a tail out",
            vec![
                nodes(6),
                link("(a.i IN [0, 1, 2, 3] AND b.i = a.i + 1) OR (a.i = 4 AND b.i = 2) OR (a.i = 3 AND b.i = 5)"),
            ],
            vec![vec![0], vec![1], vec![2, 3, 4], vec![5]],
        ),
        ("no relationships", vec![nodes(4)], (0..4).map(|i| vec![i]).collect()),
    ];
    for (what, statements, want) in cases {
        for loops in [false, true] {
            let db = Database::in_memory();
            gpu_backend(&db);
            for s in &statements {
                rows(&db, s);
            }
            if loops {
                rows(&db, "MATCH (v:V) WHERE v.i % 2 = 0 CREATE (v)-[:E]->(v), (v)-[:E]->(v)");
            }
            let what = format!("{what}{}", if loops { ", with self-loops" } else { "" });
            let mut got: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
            for r in rows(&db, "CALL algo.scc() YIELD node, componentId RETURN componentId, node.i ORDER BY node.i") {
                got.entry(int(&r[0])).or_default().push(int(&r[1]));
            }
            let mut got: Vec<Vec<i64>> = got.into_values().collect();
            got.sort();
            assert_eq!(got, want, "{what}");
            let (nodes, rels) = edges(&db);
            let want = scc_ref(&nodes, &rels, &[]);
            assert_eq!(scc(&db, ""), want, "{what}");
            assert_eq!(scc(&db, "{orientation: 'REVERSE'}"), want, "{what}, reversed");
        }
    }
    assert!(scc(&Database::in_memory(), "").is_empty());
}

/// Parallel and two-way relationships, `nodeLabels`, `relationshipTypes` and
/// `consecutiveIds`, and a transaction's own changes.
#[test]
fn scc_edge_cases() {
    let db = Database::in_memory();
    gpu_backend(&db);
    // L: a → b → c → a, the first twice, with b ⇄ d two ways; e → a. M: c → e, which joins
    // e to the cycle, and f → g twice, g ⇄ h. g is a Q.
    rows(
        &db,
        "CREATE (a:P {name: 'a'}), (b:P {name: 'b'}), (c:P {name: 'c'}), (d:P {name: 'd'}), \
         (e:P {name: 'e'}), (f:P {name: 'f'}), (g:Q {name: 'g'}), (h:P {name: 'h'}), \
         (a)-[:L]->(b), (a)-[:L]->(b), (b)-[:L]->(c), (c)-[:L]->(a), (b)-[:L]->(d), (d)-[:L]->(b), \
         (e)-[:L]->(a), (c)-[:M]->(e), (f)-[:M]->(g), (f)-[:M]->(g), (g)-[:M]->(h), (h)-[:M]->(g)",
    );
    let ids = ids_by_name(&db);
    let (nodes, rels) = edges(&db);
    // Each case: the config, its types, then the components by name.
    type Case<'a> = (&'a str, Vec<&'a str>, &'a [&'a [&'a str]]);
    let cases: [Case; 6] = [
        ("", vec![], &[&["a", "b", "c", "d", "e"], &["f"], &["g", "h"]]),
        ("{relationshipTypes: 'L'}", vec!["L"], &[&["a", "b", "c", "d"], &["e"], &["f"], &["g"], &["h"]]),
        (
            "{relationshipTypes: ['M'], orientation: 'REVERSE'}",
            vec!["M"],
            &[&["a"], &["b"], &["c"], &["d"], &["e"], &["f"], &["g", "h"]],
        ),
        ("{relationshipTypes: ['M', 'L', 'M']}", vec!["L", "M"], &[&["a", "b", "c", "d", "e"], &["f"], &["g", "h"]]),
        ("{relationshipTypes: '*', orientation: 'NATURAL'}", vec![], &[&["a", "b", "c", "d", "e"], &["f"], &["g", "h"]]),
        (
            "{relationshipTypes: 'Missing'}",
            vec!["Missing"],
            &[&["a"], &["b"], &["c"], &["d"], &["e"], &["f"], &["g"], &["h"]],
        ),
    ];
    for (cfg, types, groups) in cases {
        assert_eq!(scc_by_name(&db, cfg), named_components(&ids, groups, false), "{cfg}");
        assert_eq!(scc(&db, cfg), scc_ref(&nodes, &rels, &types), "{cfg}");
        let consecutive = with_setting(cfg, "consecutiveIds: true");
        assert_eq!(scc_by_name(&db, &consecutive), named_components(&ids, groups, true), "{consecutive}");
    }
    // Without g, the cycle g, h is gone; f and h are alone.
    let p: &[&[&str]] = &[&["a", "b", "c", "d", "e"], &["f"], &["h"]];
    assert_eq!(scc_by_name(&db, "{nodeLabels: 'P'}"), named_components(&ids, p, false));
    assert_eq!(scc_by_name(&db, "{nodeLabels: 'P', consecutiveIds: true}"), named_components(&ids, p, true));
    let q: &[&[&str]] = &[&["g"]];
    assert_eq!(scc_by_name(&db, "{nodeLabels: ['Q'], consecutiveIds: true}"), named_components(&ids, q, true));
    assert_eq!(scc_by_name(&db, "{nodeLabels: ['Q', 'P']}"), scc_by_name(&db, ""));
    assert!(scc_by_name(&db, "{nodeLabels: 'Missing'}").is_empty());
    // Undirected: the weakly connected components.
    let weak: &[&[&str]] = &[&["a", "b", "c", "d", "e"], &["f", "g", "h"]];
    assert_eq!(scc_by_name(&db, "{orientation: 'UNDIRECTED'}"), named_components(&ids, weak, false));
    assert_eq!(scc(&db, "{orientation: 'UNDIRECTED', relationshipTypes: 'M'}"), wcc_ref(&nodes, &rels, &["M"]));

    // Inside a transaction, the procedure sees its changes: h → f closes f, g, h.
    let q = "CALL algo.scc({consecutiveIds: true}) YIELD node, componentId RETURN count(DISTINCT componentId)";
    let mut tx = db.begin().unwrap();
    tx.execute("MATCH (h {name: 'h'}), (f {name: 'f'}) CREATE (h)-[:L]->(f)").unwrap();
    assert_eq!(tx.execute(q).unwrap().rows, [[ResultValue::Int(2)]]);
    tx.rollback();
    assert_eq!(rows(&db, q), [[ResultValue::Int(3)]]);
}

/// A path and a cycle of a million nodes: no recursion, so no stack overflow.
#[test]
fn scc_of_a_long_path() {
    const N: usize = 1_000_000;
    let mut g = MemoryGraph::new();
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..N).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for w in ids.windows(2) {
        g.create_relationship(w[0], w[1], "P", BTreeMap::new()).unwrap();
    }
    g.create_relationship(ids[N - 1], ids[0], "C", BTreeMap::new()).unwrap();
    g.commit().unwrap();
    let db = Database::with_store(g);
    gpu_backend(&db);
    let q = |cfg: &str| {
        let q = format!(
            "CALL algo.scc({cfg}) YIELD componentId RETURN count(*), count(DISTINCT componentId), max(componentId)"
        );
        rows(&db, &q).remove(0).iter().map(int).collect::<Vec<_>>()
    };
    let (n, first, last) = (N as i64, ids[0].0 as i64, ids[N - 1].0 as i64);
    // The path alone: a component per node.
    assert_eq!(q("{relationshipTypes: 'P'}"), [n, n, last]);
    // With the relationship back to the start: one component, the first node's.
    assert_eq!(q("{orientation: 'REVERSE'}"), [n, 1, first]);
    assert_eq!(q("{relationshipTypes: 'P', orientation: 'UNDIRECTED', consecutiveIds: true}"), [n, 1, 0]);
}

/// `algo.scc` gives the same components on any number of CPU threads.
#[test]
fn scc_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0x3c6e_f372_fe94_f82bu64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..3_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..4_500 {
        // Mostly forward inside blocks of 30 nodes, some back, so there are components of
        // many sizes; some self-loops and parallel relationships.
        let mut uniform = || splitmix64(&mut state) as usize % ids.len();
        let a = uniform();
        let b = match k % 20 {
            0 => a,
            1 => uniform(),
            2..=5 => a / 30 * 30 + uniform() % 30,
            _ => (a + 1 + uniform() % 3).min(ids.len() - 1),
        };
        let t = ["A", "B"][k % 2];
        g.create_relationship(ids[a], ids[b], t, BTreeMap::new()).unwrap();
        if k % 15 == 0 {
            g.create_relationship(ids[a], ids[b], t, BTreeMap::new()).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, rels) = edges(&db);
    for (types, cfg) in [(vec![], ""), (vec!["B"], "{relationshipTypes: 'B', orientation: 'REVERSE'}")] {
        let want = scc_ref(&nodes, &rels, &types);
        let sizes = want.values().fold(BTreeMap::<i64, usize>::new(), |mut m, c| {
            *m.entry(*c).or_default() += 1;
            m
        });
        let distinct: BTreeSet<usize> = sizes.values().copied().collect();
        assert!(distinct.len() > 3 && sizes.len() > 100, "{cfg}: sizes {distinct:?}");
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(scc(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}

/// `algo.labelPropagation` with every relationship of `types` (empty = all) weighing its
/// `weight` property, or 1 without `weighted`, against the reference; with seeds from
/// node property `seed` if `seeded`. Returns the result.
fn lpa_checked<S: GraphStore>(
    db: &Database<S>,
    cfg: &str,
    types: &[&str],
    weighted: bool,
    seeded: bool,
    max: usize,
) -> BTreeMap<i64, i64> {
    lpa_checked_with(db, cfg, types, weighted, seeded, max, 0)
}

/// As `lpa_checked`, for `cfg` with `randomSeed` `seed`.
fn lpa_checked_with<S: GraphStore>(
    db: &Database<S>,
    cfg: &str,
    types: &[&str],
    weighted: bool,
    seeded: bool,
    max: usize,
    seed: u64,
) -> BTreeMap<i64, i64> {
    let (nodes, _) = edges(db);
    let seeds = if seeded { int_property(db, "seed") } else { BTreeMap::new() };
    let want = label_propagation_ref(&nodes, &weighted_edges(db, "weight"), types, weighted, &seeds, max, seed);
    let got = lpa(db, cfg);
    assert_eq!(got, want, "{cfg}");
    got
}

/// Rings of r cliques of s nodes, each clique joined to the next by one relationship: each
/// clique in one community, of better modularity than every node alone, and for the sizes
/// in `apart` one community per clique. Two cliques joined by one relationship, separate
/// components, nodes without relationships and nodes with only self-loops.
#[test]
fn label_propagation_known_answers() {
    // One community per clique for every random seed tried. In some rings of cliques of 4
    // or 6, two neighbouring cliques end up as one community for some seeds.
    let apart = [(3, 5), (3, 6), (4, 5), (4, 7), (8, 7)];
    let sizes = (3..=6).flat_map(|r| (4..=7).map(move |s| (r, s)));
    for (r, s) in sizes.chain([(8, 7), (12, 4), (30, 6)]) {
        let db = Database::in_memory();
        rows(&db, &format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i, clique: i / {s}}})", r * s - 1));
        rows(&db, "MATCH (a:V), (b:V) WHERE a.clique = b.clique AND a.i < b.i CREATE (a)-[:IN]->(b)");
        rows(
            &db,
            &format!("MATCH (a:V), (b:V) WHERE a.i % {s} = {s} - 1 AND b.i = (a.i + 1) % {} CREATE (a)-[:NEXT]->(b)", r * s),
        );
        let what = format!("{r} cliques of {s}");
        let got = lpa_checked(&db, "", &[], false, false, 10);
        let cliques = members(&int_property(&db, "clique"));
        for m in cliques.values() {
            assert!(m.iter().all(|n| got[n] == got[&m[0]]), "{what}: clique {m:?} split");
        }
        if apart.contains(&(r, s)) {
            assert_eq!(members(&got).len(), r as usize, "{what}");
            for seed in 1..8 {
                assert_eq!(members(&lpa(&db, &format!("{{randomSeed: {seed}}}"))).len(), r as usize, "{what}, seed {seed}");
            }
        }
        rows(&db, "CALL algo.labelPropagation() YIELD node, communityId SET node.community = communityId");
        let total = |key: &str| {
            let q = format!("CALL algo.modularity({{communityProperty: '{key}'}}) YIELD modularity RETURN sum(modularity)");
            float(&rows(&db, &q)[0][0])
        };
        let (found, alone) = (total("community"), total("i"));
        assert!(found > 0.0 && found > alone, "{what}: modularity {found}, every node alone {alone}");
    }

    // Two cliques of five joined by one relationship, a triangle, a path, a star and nodes
    // without relationships or with only self-loops, each a component.
    let db = Database::in_memory();
    rows(&db, "UNWIND range(0, 29) AS i CREATE (:V {i: i})");
    let link = |cond: &str| rows(&db, &format!("MATCH (a:V), (b:V) WHERE {cond} CREATE (a)-[:E]->(b)"));
    link("a.i < b.i AND (b.i < 5 OR (a.i >= 5 AND b.i < 10))");
    link("a.i = 4 AND b.i = 5");
    link("a.i >= 10 AND a.i < b.i AND b.i < 13");
    link("a.i >= 13 AND a.i < 17 AND b.i = a.i + 1");
    link("a.i = 18 AND b.i > 18 AND b.i < 24");
    link("a.i >= 27 AND b.i = a.i");
    rows(&db, "MATCH (v:V {i: 28}) CREATE (v)-[:E]->(v)");
    let ids: BTreeMap<i64, i64> = rows(&db, "MATCH (v:V) RETURN v.i, id(v)").iter().map(|r| (int(&r[0]), int(&r[1]))).collect();
    let (nodes, rels) = edges(&db);
    for loops in [false, true] {
        if loops {
            rows(&db, "MATCH (v:V) WHERE v.i % 4 = 1 CREATE (v)-[:E]->(v)");
        }
        let got = lpa_checked(&db, "", &[], false, false, 10);
        let by_i = |c: &BTreeMap<i64, i64>| -> Vec<Vec<i64>> {
            let back: BTreeMap<i64, i64> = ids.iter().map(|(i, n)| (*n, *i)).collect();
            members(c).into_values().map(|m| m.iter().map(|n| back[n]).collect()).collect()
        };
        let groups = by_i(&got);
        let what = if loops { "with more self-loops" } else { "" };
        assert!(groups.contains(&(0..5).collect()) && groups.contains(&(5..10).collect()), "{what}: {groups:?}");
        assert!(groups.contains(&vec![10, 11, 12]) && groups.contains(&(18..24).collect()), "{what}: {groups:?}");
        for i in 24..30 {
            assert!(groups.contains(&vec![i]), "{what}: {i} not alone in {groups:?}");
        }
        // No community spans two components.
        let component = wcc_ref(&nodes, &rels, &[]);
        for m in members(&got).values() {
            assert!(m.iter().all(|n| component[n] == component[&m[0]]), "{what}: {m:?} spans components");
        }
        let others = groups.iter().filter(|g| !g.iter().any(|i| (13..17).contains(i))).count();
        assert_eq!(others, 2 + 1 + 1 + 6, "{what}: {groups:?}");
    }
    assert!(lpa(&Database::in_memory(), "").is_empty());
}

/// Zachary's karate club: the reference's communities, with positive modularity; one
/// iteration gives other ones.
#[test]
fn label_propagation_of_the_karate_club() {
    let db = Database::in_memory();
    load_karate(&db);
    let got = lpa_checked(&db, "", &[], false, false, 10);
    let groups = members(&got);
    assert!(groups.len() > 1 && groups.len() < 10, "{groups:?}");
    rows(&db, "CALL algo.labelPropagation() YIELD node, communityId SET node.community = communityId");
    let q = "CALL algo.modularity({communityProperty: 'community'}) YIELD modularity RETURN sum(modularity)";
    let modularity = float(&rows(&db, q)[0][0]);
    eprintln!("karate club: {} communities, modularity {modularity:.4}", groups.len());
    assert!(modularity > 0.0, "{modularity}");
    let once = lpa_checked(&db, "{maxIterations: 1}", &[], false, false, 1);
    assert_ne!(once, got);
    for max in [2, 3, 50] {
        lpa_checked(&db, &format!("{{maxIterations: {max}}}"), &[], false, false, max);
    }
    for seed in [1, 42, 1 << 40] {
        lpa_checked_with(&db, &format!("{{randomSeed: {seed}}}"), &[], false, false, 10, seed);
    }
    let consecutive = lpa(&db, "{consecutiveIds: true}");
    let smallest: Vec<i64> = groups.keys().copied().collect();
    assert_eq!(consecutive, got.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect());
}

/// Weights, seeds, `maxIterations`, `consecutiveIds`, `nodeLabels` and
/// `relationshipTypes` on a small graph, and the errors they give.
#[test]
fn label_propagation_settings() {
    let db = Database::in_memory();
    // Triangles a, b, c and d, e, f, which `side` seeds apart. x is tied to b and c by
    // weight 1 each, and to d, e and f by 0.5 each; y to a by weight 0. g and h have no
    // relationships; i is a Q.
    rows(
        &db,
        "CREATE (a:P {name: 'a', side: 1}), (b:P {name: 'b', side: 1}), (c:P {name: 'c', side: 1}), \
         (d:P {name: 'd', side: 2}), (e:P {name: 'e', side: 2}), (f:P {name: 'f', side: 2}), \
         (x:P {name: 'x'}), (y:P {name: 'y'}), (g:P {name: 'g'}), (h:P {name: 'h'}), (i:Q {name: 'i'}), \
         (a)-[:T]->(b), (b)-[:T]->(c), (c)-[:T]->(a), (d)-[:T]->(e), (e)-[:T]->(f), (f)-[:T]->(d), \
         (x)-[:L]->(b), (x)-[:L {weight: 1}]->(c), (d)-[:L {weight: 0.5}]->(x), (x)-[:L {weight: 0.5}]->(e), \
         (f)-[:L {weight: 0.5}]->(x), (y)-[:L {weight: 0}]->(a), (i)-[:T]->(f)",
    );
    rows(&db, "MATCH (n) SET n.seed = n.side");
    let ids = ids_by_name(&db);
    let names = |c: &BTreeMap<i64, i64>| -> Vec<Vec<String>> {
        let back: BTreeMap<i64, String> = ids.iter().map(|(n, i)| (*i, n.clone())).collect();
        let mut out: Vec<Vec<String>> = members(c).into_values().map(|m| m.iter().map(|n| back[n].clone()).collect()).collect();
        for m in &mut out {
            m.sort();
        }
        out.sort();
        out
    };
    let want = |groups: &[&str]| -> Vec<Vec<String>> {
        let mut out: Vec<Vec<String>> = groups.iter().map(|g| g.split(' ').map(String::from).collect()).collect();
        out.sort();
        out
    };
    let plain = lpa_checked(&db, "", &[], false, false, 10);
    assert!(names(&plain).contains(&vec!["g".to_string()]) && names(&plain).contains(&vec!["h".to_string()]));
    lpa_checked(&db, "{relationshipWeightProperty: 'weight'}", &[], true, false, 10);
    // With the triangles seeded apart: unweighted, x goes with d, e and f (3 votes to 2);
    // weighted, with b and c (2 to 1.5). y follows a only unweighted.
    let sides = lpa_checked(&db, "{seedProperty: 'side'}", &[], false, true, 10);
    assert_eq!(names(&sides), want(&["a b c y", "d e f i x", "g", "h"]));
    let cfg = "{seedProperty: 'side', relationshipWeightProperty: 'weight'}";
    let weighted = lpa_checked(&db, cfg, &[], true, true, 10);
    assert_eq!(names(&weighted), want(&["a b c x", "d e f i", "g", "h", "y"]));
    // Types: without L, x and y are alone.
    let t = lpa_checked(&db, "{relationshipTypes: 'T', seedProperty: 'side'}", &["T"], false, true, 10);
    assert_eq!(names(&t), want(&["a b c", "d e f i", "g", "h", "x", "y"]));
    lpa_checked(&db, "{relationshipTypes: ['L'], relationshipWeightProperty: 'weight'}", &["L"], true, false, 10);
    lpa_checked(&db, "{relationshipTypes: ['L', 'T', 'L'], orientation: 'REVERSE'}", &["L", "T"], false, false, 10);
    // Labels: without i, and i alone.
    let p = lpa(&db, "{nodeLabels: 'P', seedProperty: 'side', relationshipWeightProperty: 'weight'}");
    assert_eq!(names(&p), want(&["a b c x", "d e f", "g", "h", "y"]));
    let q = lpa(&db, "{nodeLabels: ['Q'], consecutiveIds: true}");
    assert_eq!(q, BTreeMap::from([(ids["i"], 0)]));
    assert_eq!(lpa(&db, "{nodeLabels: ['Q', 'P']}"), plain);
    assert!(lpa(&db, "{nodeLabels: 'Missing'}").is_empty());
    // consecutiveIds: 0, 1, 2, … in the order of the smallest ids.
    let smallest: Vec<i64> = members(&weighted).into_keys().collect();
    let consecutive = lpa(&db, &with_setting(cfg, "consecutiveIds: true"));
    assert_eq!(consecutive, weighted.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect());

    // Seeds: one seed joins the triangles, x and i, and g with h though they have no
    // relationships. A missing, null or negative seed leaves a node to itself: y, whose
    // relationship weighs 0.
    rows(&db, "MATCH (n) WHERE n.name IN ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] SET n.seed = 7");
    rows(&db, "MATCH (n {name: 'y'}) SET n.seed = -7");
    rows(&db, "MATCH (n {name: 'x'}) SET n.seed = null");
    let cfg = "{seedProperty: 'seed', relationshipWeightProperty: 'weight'}";
    let seeded = lpa_checked(&db, cfg, &[], true, true, 10);
    assert_eq!(names(&seeded), want(&["a b c d e f g h i x", "y"]));
    assert_eq!(seeded[&ids["g"]], ids["a"], "the smallest node id, not the seed");
    rows(&db, "MATCH (n) WHERE n.name IN ['g', 'h'] SET n.seed = 3");
    rows(&db, "MATCH (n) WHERE n.name IN ['d', 'e', 'f'] SET n.seed = 0");
    let seeded = lpa_checked(&db, cfg, &[], true, true, 10);
    assert_eq!(names(&seeded), want(&["a b c x", "d e f i", "g h", "y"]));
    lpa_checked(&db, "{seedProperty: 'seed', maxIterations: 1}", &[], false, true, 1);
    assert_eq!(lpa(&db, "{seedProperty: 'missing'}"), plain);
    for (q, msg) in [
        ("MATCH (n {name: 'h'}) SET n.seed = 1.5", "a seed must be an integer, but `seed` of node {h} is FLOAT"),
        ("MATCH (n {name: 'h'}) SET n.seed = 'one'", "a seed must be an integer, but `seed` of node {h} is STRING"),
        ("MATCH (n {name: 'h'}) SET n.seed = [1]", "a seed must be an integer, but `seed` of node {h} is LIST"),
    ] {
        rows(&db, q);
        let e = db.execute("CALL algo.labelPropagation({seedProperty: 'seed'})").unwrap_err();
        let msg = format!("algo.labelPropagation: {}", msg.replace("{h}", &ids["h"].to_string()));
        assert!(e.to_string().contains(&msg), "{q}: {e}");
        // Outside the subgraph, the value is not read.
        assert!(db.execute("CALL algo.labelPropagation({seedProperty: 'seed', nodeLabels: 'Q'})").is_ok(), "{q}");
    }
    rows(&db, "MATCH (n {name: 'h'}) SET n.seed = 3");
    // Bad weights.
    for (value, what) in [("-1", "-1"), ("'heavy'", "STRING")] {
        rows(&db, &format!("MATCH (:P {{name: 'x'}})-[r]->(:P {{name: 'e'}}) SET r.weight = {value}"));
        let e = db.execute("CALL algo.labelPropagation({relationshipWeightProperty: 'weight'})").unwrap_err();
        assert!(matches!(e, Error::Type(_)), "{e}");
        let msg = "algo.labelPropagation: a relationship weight must be a finite number of at least 0, but `weight`";
        assert!(e.to_string().contains(msg) && e.to_string().ends_with(what), "{e}");
    }
}

/// `algo.labelPropagation` gives the same communities on any number of CPU threads, on a
/// graph large enough for its colour classes to be split over them.
#[test]
fn label_propagation_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0xa54f_f53a_5f1d_36f1u64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..40_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..120_000 {
        // Mostly inside blocks of 20 nodes, some across; some self-loops, some parallel or
        // two-way relationships; weights whole and fractional, some missing.
        let mut uniform = || splitmix64(&mut state) as usize % ids.len();
        let a = uniform();
        let b = match k % 20 {
            0 => a,
            1 | 2 => uniform(),
            _ => a / 20 * 20 + uniform() % 20,
        };
        let w = match k % 4 {
            0 => None,
            1 => Some(graphbuff::Value::Int((k % 7) as i64)),
            _ => Some(graphbuff::Value::Float((k % 13) as f64 / 3.0)),
        };
        let props: BTreeMap<String, graphbuff::Value> = w.map(|w| ("weight".to_string(), w)).into_iter().collect();
        let t = ["A", "B"][k % 2];
        g.create_relationship(ids[a], ids[b], t, props.clone()).unwrap();
        if k % 10 == 0 {
            g.create_relationship(ids[b], ids[a], t, props).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, _) = edges(&db);
    let rels = weighted_edges(&db, "weight");
    let none = BTreeMap::new();
    for (types, weighted, cfg) in [
        (vec![], false, ""),
        (vec![], true, "{relationshipWeightProperty: 'weight'}"),
        (vec!["B"], true, "{relationshipTypes: 'B', relationshipWeightProperty: 'weight'}"),
    ] {
        let want = label_propagation_ref(&nodes, &rels, &types, weighted, &none, 10, 0);
        let groups = members(&want);
        let large = groups.values().filter(|m| m.len() > 5).count();
        assert!(groups.len() > 1_000 && large > 500, "{cfg}: {} communities, {large} of more than 5", groups.len());
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(lpa(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}

/// A weighted undirected graph over nodes 0, 1, 2, …, summed as `UndirectedGraph` sums:
/// per node its neighbours ascending with each pair's weight (a self-loop as its own
/// entry), its strength (the self-loop twice) and the total weight, each added in entry
/// order, the total by node.
struct RefGraph {
    rows: Vec<Vec<(usize, f64)>>,
    strength: Vec<f64>,
    total: f64,
}

impl RefGraph {
    fn new(rows: Vec<Vec<(usize, f64)>>) -> RefGraph {
        let (mut strength, mut total) = (Vec::new(), 0.0);
        for (u, row) in rows.iter().enumerate() {
            let (mut s, mut upper) = (0.0, 0.0);
            for &(v, w) in row {
                s += if v == u { 2.0 * w } else { w };
                if v >= u {
                    upper += w;
                }
            }
            strength.push(s);
            total += upper;
        }
        RefGraph { rows, strength, total }
    }

    /// The graph of `nodes` (ascending ids) over `rels` of `types` (empty = all), each
    /// weighing its weight (1 without one, or without `weighted`), added by relationship id.
    fn of(nodes: &[i64], rels: &WeightedRels, types: &[&str], weighted: bool) -> RefGraph {
        let index: BTreeMap<i64, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nodes.len()];
        for (a, b, t, w) in rels {
            if types.is_empty() || types.contains(&t.as_str()) {
                let w = if weighted { w.unwrap_or(1.0) } else { 1.0 };
                let (a, b) = (index[a], index[b]);
                *rows[a].entry(b).or_default() += w;
                if a != b {
                    *rows[b].entry(a).or_default() += w;
                }
            }
        }
        RefGraph::new(rows.into_iter().map(|r| r.into_iter().collect()).collect())
    }
}

/// The settings of `louvain_ref`.
#[derive(Clone, Copy)]
struct LouvainRef {
    gamma: f64,
    tolerance: f64,
    max_iterations: usize,
    max_levels: usize,
}

const LOUVAIN: LouvainRef = LouvainRef { gamma: 1.0, tolerance: 0.0001, max_iterations: 10, max_levels: 10 };

/// The classes of `local_moving_ref`: the greedy colouring of `g` (self-loops left out),
/// one node at a time by degree, highest first, then by a SplitMix64 draw from seed 0 (one
/// per node, in order), highest first, then by index; each node takes the smallest colour
/// its neighbours coloured before it do not have. Per colour, its nodes ascending.
fn classes_ref(g: &RefGraph) -> Vec<Vec<usize>> {
    let n = g.rows.len();
    let neighbours = |i: usize| g.rows[i].iter().map(|&(v, _)| v).filter(move |&v| v != i);
    let mut state = 0u64;
    let draws: Vec<u64> = (0..n).map(|_| splitmix64(&mut state)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (Reverse((neighbours(i).count(), draws[i])), i));
    let mut color: Vec<Option<usize>> = vec![None; n];
    for i in order {
        let taken: BTreeSet<usize> = neighbours(i).filter_map(|v| color[v]).collect();
        color[i] = (0..).find(|c| !taken.contains(c));
    }
    let mut classes: Vec<Vec<usize>> = Vec::new();
    for (i, c) in color.into_iter().enumerate() {
        let c = c.unwrap();
        if classes.len() <= c {
            classes.resize(c + 1, Vec::new());
        }
        classes[c].push(i);
    }
    classes
}

/// One level's local moving over `g`, changing `community` (per node, a node standing for
/// its community): passes over the classes of `classes_ref`. In a class, each node picks,
/// from the state before the class, the community it has weight to (not counting its
/// self-loop or weights of 0) with the largest gain `k_C - d_C * gamma * k / 2m`, the
/// smallest on a tie, if that beats staying. Then the picks apply in node order, each if
/// it still beats staying with the totals the earlier ones left. Returns the modularity at
/// the end (`modularity_ref`).
fn local_moving_ref(g: &RefGraph, community: &mut [usize], s: LouvainRef) -> f64 {
    let (n, m) = (g.rows.len(), g.total);
    if m > 0.0 {
        let classes = classes_ref(g);
        let mut totals = vec![0.0; n];
        for i in 0..n {
            totals[community[i]] += g.strength[i];
        }
        for _ in 0..s.max_iterations {
            let (mut moves, mut gained) = (0, 0.0);
            for class in &classes {
                // (node, community, weight to it, weight to its own)
                let mut picks: Vec<(usize, usize, f64, f64)> = Vec::new();
                for &i in class {
                    let mut to: BTreeMap<usize, f64> = BTreeMap::new();
                    for &(v, w) in &g.rows[i] {
                        if v != i && w > 0.0 {
                            *to.entry(community[v]).or_default() += w;
                        }
                    }
                    let (own, k) = (community[i], g.strength[i]);
                    let factor = s.gamma * k / (2.0 * m);
                    let own_w = to.get(&own).copied().unwrap_or(0.0);
                    let stay = own_w - (totals[own] - k) * factor;
                    let mut best: Option<(f64, usize)> = None;
                    for (&c, &w) in &to {
                        let gain = w - totals[c] * factor;
                        if c != own && best.is_none_or(|(b, _)| gain > b) {
                            best = Some((gain, c));
                        }
                    }
                    if let Some((gain, c)) = best
                        && gain > stay
                    {
                        picks.push((i, c, to[&c], own_w));
                    }
                }
                for (i, c, w, own_w) in picks {
                    let (own, k) = (community[i], g.strength[i]);
                    let factor = s.gamma * k / (2.0 * m);
                    let (gain, stay) = (w - totals[c] * factor, own_w - (totals[own] - k) * factor);
                    if gain > stay {
                        totals[own] -= k;
                        totals[c] += k;
                        community[i] = c;
                        moves += 1;
                        gained += gain - stay;
                    }
                }
            }
            if moves == 0 || gained / m < s.tolerance {
                break;
            }
        }
    }
    modularity_ref(g, community, s.gamma)
}

/// The modularity of `community` on `g` at resolution `gamma`: its communities' shares
/// (4 m L - gamma d^2) / 4 m^2 added by community.
fn modularity_ref(g: &RefGraph, community: &[usize], gamma: f64) -> f64 {
    let m = g.total;
    // L (pairs inside once, at their lower node) and d, by community, node by node.
    let mut sums: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for u in 0..g.rows.len() {
        let inside = g.rows[u].iter().filter(|(v, _)| community[*v] == community[u] && *v >= u).fold(0.0, |s, x| s + x.1);
        let e = sums.entry(community[u]).or_default();
        e.0 += inside;
        e.1 += g.strength[u];
    }
    let share = |(l, d): (f64, f64)| if m == 0.0 { 0.0 } else { (4.0 * m * l - gamma * (d * d)) / (4.0 * m * m) };
    sums.into_values().fold(0.0, |q, x| q + share(x))
}

/// The graph of the communities of `community` (0, 1, 2, …): per community, its nodes'
/// entries to each other community, and those inside it once as a self-loop, each pair's
/// weight added in (lower, higher) node order.
fn aggregate_ref(g: &RefGraph, community: &[usize], count: usize) -> RefGraph {
    let mut rows = Vec::new();
    for c in 0..count {
        let mut pairs: Vec<(usize, usize, usize, f64)> = Vec::new();
        for u in (0..g.rows.len()).filter(|&u| community[u] == c) {
            for &(v, w) in &g.rows[u] {
                if community[v] != c || v >= u {
                    pairs.push((community[v], u.min(v), u.max(v), w));
                }
            }
        }
        pairs.sort_by_key(|p| (p.0, p.1, p.2));
        let mut row: Vec<(usize, f64)> = Vec::new();
        for (d, _, _, w) in pairs {
            match row.last_mut() {
                Some((last, sum)) if *last == d => *sum += w,
                _ => row.push((d, w)),
            }
        }
        rows.push(row);
    }
    RefGraph::new(rows)
}

/// Renumbers `community` 0, 1, 2, … in order of first appearance; returns the count.
fn dense_ref(community: &mut [usize]) -> usize {
    let mut id: BTreeMap<usize, usize> = BTreeMap::new();
    for c in community.iter_mut() {
        let next = id.len();
        *c = *id.entry(*c).or_insert(next);
    }
    id.len()
}

/// Louvain over the relationships of `types` (empty = all) among `nodes`, each weighing its
/// weight (1 without one, or without `weighted`): every node starts in the community of
/// the smallest node with its seed in `seeds` (a negative one or none: alone); a level
/// runs `local_moving_ref`, then collapses its communities into the nodes of the next
/// level, until a level merges nothing (kept only if it is the first) or `max_levels`.
///
/// Returns per level node id → community id (the smallest node id in it), and per level
/// its modularity.
fn louvain_ref(
    nodes: &[i64],
    rels: &WeightedRels,
    types: &[&str],
    weighted: bool,
    seeds: &BTreeMap<i64, i64>,
    s: LouvainRef,
) -> (Vec<BTreeMap<i64, i64>>, Vec<f64>) {
    let mut g = RefGraph::of(nodes, rels, types, weighted);
    let mut first: BTreeMap<i64, usize> = BTreeMap::new();
    let start: Vec<usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| match seeds.get(n) {
            Some(&seed) if seed >= 0 => *first.entry(seed).or_insert(i),
            _ => i,
        })
        .collect();
    let mut node: Vec<usize> = (0..nodes.len()).collect();
    let (mut levels, mut modularities) = (Vec::new(), Vec::new());
    for level in 0..s.max_levels {
        let mut community = if level == 0 { start.clone() } else { (0..g.rows.len()).collect() };
        let q = local_moving_ref(&g, &mut community, s);
        let count = dense_ref(&mut community);
        let merged = count < g.rows.len();
        if level == 0 || merged {
            for x in &mut node {
                *x = community[*x];
            }
            let mut smallest: BTreeMap<usize, i64> = BTreeMap::new();
            for (i, c) in node.iter().enumerate() {
                smallest.entry(*c).or_insert(nodes[i]);
            }
            levels.push(nodes.iter().zip(&node).map(|(n, c)| (*n, smallest[c])).collect());
            modularities.push(q);
        }
        if !merged {
            break;
        }
        g = aggregate_ref(&g, &community, count);
    }
    (levels, modularities)
}

/// Per node id: `communityId` and `intermediateCommunityIds` (`None` for null) of
/// `algo.louvain(cfg)`.
type LouvainRows = BTreeMap<i64, (i64, Option<Vec<i64>>)>;

fn louvain_rows<S: GraphStore>(db: &Database<S>, cfg: &str) -> LouvainRows {
    let q = format!(
        "CALL algo.louvain({cfg}) YIELD node, communityId, intermediateCommunityIds \
         RETURN id(node), communityId, intermediateCommunityIds"
    );
    rows(db, &q)
        .iter()
        .map(|r| {
            let levels = match &r[2] {
                ResultValue::Null => None,
                ResultValue::List(l) => Some(l.iter().map(int).collect()),
                v => panic!("{v:?}"),
            };
            (int(&r[0]), (int(&r[1]), levels))
        })
        .collect()
}

/// node id → community id, from `algo.louvain(cfg)`.
fn louvain<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, i64> {
    per_node_int(db, &format!("CALL algo.louvain({cfg})"), "communityId")
}

/// `algo.louvain(cfg)`, and with `includeIntermediateCommunities: true`, against
/// `louvain_ref` over the nodes of `db` with labels in `labels` (empty = all) and the
/// relationships of `types` weighing property `weight` (or 1), with seeds from node property
/// `seed` if `seeded`. Returns the communities and the reference's modularity.
#[allow(clippy::too_many_arguments)]
fn louvain_checked<S: GraphStore>(
    db: &Database<S>,
    cfg: &str,
    labels: &[&str],
    types: &[&str],
    weight: Option<&str>,
    seeded: bool,
    s: LouvainRef,
) -> (BTreeMap<i64, i64>, f64) {
    let all = self::labels(db);
    let keep: BTreeSet<i64> =
        all.iter().filter(|(_, l)| labels.is_empty() || l.iter().any(|l| labels.contains(&l.as_str()))).map(|(n, _)| *n).collect();
    let nodes: Vec<i64> = keep.iter().copied().collect();
    let rels: Vec<_> =
        weighted_edges(db, weight.unwrap_or("weight")).into_iter().filter(|r| keep.contains(&r.0) && keep.contains(&r.1)).collect();
    let seeds = if seeded { int_property(db, "seed") } else { BTreeMap::new() };
    let (levels, modularities) = louvain_ref(&nodes, &rels, types, weight.is_some(), &seeds, s);
    let got = louvain_rows(db, cfg);
    let want: LouvainRows = levels.last().unwrap().iter().map(|(n, c)| (*n, (*c, None))).collect();
    assert_eq!(got, want, "{cfg}");
    let with = louvain_rows(db, &with_setting(cfg, "includeIntermediateCommunities: true"));
    let want: LouvainRows =
        want.iter().map(|(n, (c, _))| (*n, (*c, Some(levels.iter().map(|l| l[n]).collect())))).collect();
    assert_eq!(with, want, "{cfg}, with intermediate communities");
    (got.into_iter().map(|(n, (c, _))| (n, c)).collect(), *modularities.last().unwrap())
}

/// The sum of `algo.modularity`'s rows for the communities in node property `key`.
fn total_modularity<S: GraphStore>(db: &Database<S>, cfg: &str) -> f64 {
    let q = format!("CALL algo.modularity({cfg}) YIELD modularity RETURN sum(modularity)");
    match &rows(db, &q)[0][0] {
        ResultValue::Null => 0.0,
        v => float(v),
    }
}

/// `algo.louvain` against the reference on the graph of `load`: weights whole, fractional,
/// 0 and missing; seeds, some negative or null; types; labelled subgraphs; every setting.
/// `orientation` changes nothing.
fn check_louvain<S: GraphStore>(db: &Database<S>) {
    rows(db, "MATCH ()-[r]->() WHERE id(r) % 4 <> 0 SET r.strength = toFloat(id(r) % 9) / 4.0");
    rows(db, "MATCH ()-[r]->() WHERE id(r) % 3 <> 0 SET r.count = id(r) % 5");
    rows(db, "MATCH (n:N) WHERE n.id % 5 = 0 SET n.seed = n.id % 3");
    rows(db, "MATCH (n:N) WHERE n.id % 35 = 10 SET n.seed = -1 - n.id % 2");
    rows(db, "MATCH (n:N) WHERE n.id % 7 = 5 SET n.seed = null");
    let l = LOUVAIN;
    type Case<'a> = (Vec<&'a str>, Vec<&'a str>, Option<&'a str>, bool, LouvainRef, &'a str);
    let cases: [Case; 14] = [
        (vec![], vec![], None, false, l, ""),
        (vec![], vec![], None, false, l, "{orientation: 'REVERSE', maxLevels: 10, tolerance: 0.0001, gamma: 1}"),
        (vec![], vec![], Some("count"), false, l, "{relationshipWeightProperty: 'count'}"),
        (vec![], vec![], Some("strength"), false, l, "{relationshipWeightProperty: 'strength'}"),
        (
            vec![],
            vec!["A"],
            Some("strength"),
            true,
            l,
            "{relationshipTypes: 'A', relationshipWeightProperty: 'strength', seedProperty: 'seed'}",
        ),
        (vec![], vec!["B"], None, false, l, "{relationshipTypes: ['B'], relationshipWeightProperty: null}"),
        (vec![], vec![], None, true, l, "{seedProperty: 'seed', orientation: 'UNDIRECTED'}"),
        (vec!["X"], vec![], None, false, l, "{nodeLabels: 'X'}"),
        (
            vec!["X", "Y"],
            vec!["A"],
            Some("count"),
            true,
            LouvainRef { max_iterations: 1, ..l },
            "{nodeLabels: ['Y', 'X'], relationshipTypes: 'A', relationshipWeightProperty: 'count', \
             seedProperty: 'seed', maxIterations: 1}",
        ),
        (vec![], vec![], None, false, LouvainRef { max_levels: 1, ..l }, "{maxLevels: 1}"),
        (
            vec![],
            vec![],
            Some("strength"),
            false,
            LouvainRef { tolerance: 0.05, ..l },
            "{relationshipWeightProperty: 'strength', tolerance: 0.05}",
        ),
        (vec![], vec![], None, false, LouvainRef { tolerance: 0.0, max_iterations: 50, ..l }, "{tolerance: 0, maxIterations: 50}"),
        (vec![], vec![], Some("count"), false, LouvainRef { gamma: 2.5, ..l }, "{relationshipWeightProperty: 'count', gamma: 2.5}"),
        (vec!["Missing"], vec![], None, false, l, "{nodeLabels: 'Missing'}"),
    ];
    for (labels, types, weight, seeded, s, cfg) in cases {
        let (got, q) = louvain_checked(db, cfg, &labels, &types, weight, seeded, s);
        if labels.is_empty() && types.is_empty() && !seeded && cfg.is_empty() {
            let groups = members(&got);
            let joined = groups.values().filter(|m| m.len() > 2).count();
            assert!(joined > 4 && groups.len() > joined, "{cfg}: {} communities, {joined} of three or more", groups.len());
            assert!(q > 0.5, "{cfg}: modularity {q}");
        }
    }
    // Weights, seeds and gamma change the result here.
    let plain = louvain(db, "");
    assert_ne!(plain, louvain(db, "{relationshipWeightProperty: 'strength'}"));
    assert_ne!(plain, louvain(db, "{seedProperty: 'seed'}"));
    let count = |cfg: &str| members(&louvain(db, cfg)).len();
    assert!(count("{gamma: 0.01}") < count("") && count("") < count("{gamma: 3}"));
}

/// Node name → community name sets: the members of each community, by `name`, sorted.
fn named_communities<S: GraphStore>(db: &Database<S>, community: &BTreeMap<i64, i64>) -> Vec<Vec<String>> {
    let back: BTreeMap<i64, String> = ids_by_name(db).into_iter().map(|(n, i)| (i, n)).collect();
    let mut out: Vec<Vec<String>> = members(community).into_values().map(|m| m.iter().map(|n| back[n].clone()).collect()).collect();
    for m in &mut out {
        m.sort();
    }
    out.sort();
    out
}

/// `groups` as `named_communities` gives them: space-separated names.
fn groups(groups: &[&str]) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = groups.iter().map(|g| g.split(' ').map(String::from).collect()).collect();
    for m in &mut out {
        m.sort();
    }
    out.sort();
    out
}

/// A ring of r cliques of s nodes `V` with `i` and `clique`, each clique joined to the next
/// by one relationship.
fn ring_of_cliques(r: i64, s: i64) -> Database<MemoryGraph> {
    let db = Database::in_memory();
    rows(&db, &format!("UNWIND range(0, {}) AS i CREATE (:V {{i: i, clique: i / {s}}})", r * s - 1));
    rows(&db, "MATCH (a:V), (b:V) WHERE a.clique = b.clique AND a.i < b.i CREATE (a)-[:IN]->(b)");
    rows(&db, &format!("MATCH (a:V), (b:V) WHERE a.i % {s} = {s} - 1 AND b.i = (a.i + 1) % {} CREATE (a)-[:NEXT]->(b)", r * s));
    db
}

/// Rings of cliques, two cliques joined by one relationship, separate components, nodes
/// without relationships and nodes with only self-loops.
#[test]
fn louvain_known_answers() {
    // A ring of r cliques of s: joining two neighbouring cliques gains 1/m - gamma d^2/2m^2
    // (d = s(s-1) + 2, m = r d / 2), above 0 where r > gamma d. Below that every clique is
    // a community; above it Louvain merges neighbouring cliques.
    let sizes = (3..=6).flat_map(|r| (3..=7).map(move |s| (r, s)));
    for (r, s) in sizes.chain([(12, 4), (20, 4), (30, 5), (40, 3)]) {
        let db = ring_of_cliques(r, s);
        let d = s * (s - 1) + 2;
        let cliques = members(&int_property(&db, "clique"));
        for gamma in [1.0, 2.0, 0.5] {
            let what = format!("{r} cliques of {s}, gamma {gamma}");
            let cfg = format!("{{gamma: {gamma:?}}}");
            let (got, q) = louvain_checked(&db, &cfg, &[], &[], None, false, LouvainRef { gamma, ..LOUVAIN });
            for m in cliques.values() {
                assert!(m.iter().all(|n| got[n] == got[&m[0]]), "{what}: clique {m:?} split");
            }
            let found = members(&got).len() as i64;
            if r as f64 <= gamma * d as f64 {
                assert_eq!(found, r, "{what}");
            } else {
                assert!(found < r, "{what}: {found} communities");
            }
            if gamma == 1.0 {
                rows(&db, "CALL algo.louvain() YIELD node, communityId SET node.community = communityId");
                let found = total_modularity(&db, "{communityProperty: 'community'}");
                let cliques = total_modularity(&db, "{communityProperty: 'clique'}");
                assert!((found - q).abs() < 1e-12 && found >= cliques, "{what}: modularity {found}, {q}, cliques {cliques}");
            }
        }
    }

    // Two cliques of s joined by one relationship.
    for s in 3..=8 {
        let db = ring_of_cliques(2, s);
        rows(&db, "MATCH (a:V {i: 0})-[r:NEXT]-() DELETE r");
        let (got, _) = louvain_checked(&db, "", &[], &[], None, false, LOUVAIN);
        let cliques: Vec<Vec<i64>> = members(&int_property(&db, "clique")).into_values().collect();
        assert_eq!(members(&got).into_values().collect::<Vec<_>>(), cliques, "two cliques of {s}");
    }

    // Separate components, nodes without relationships and nodes with only self-loops.
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (a:P {name: 'a'})-[:T]->(b:P {name: 'b'})-[:T]->(c:P {name: 'c'})-[:T]->(a), \
         (d:P {name: 'd'})-[:T]->(e:P {name: 'e'})-[:T]->(f:P {name: 'f'})-[:T]->(d), \
         (g:P {name: 'g'})-[:T]->(h:P {name: 'h'}), (i:P {name: 'i'}), (j:P {name: 'j'}), \
         (k:P {name: 'k'})-[:T {weight: 5}]->(k), (l:P {name: 'l'})-[:T]->(l), (l)-[:T]->(l), \
         (z:P {name: 'z'})-[:T {weight: 0}]->(a)",
    );
    let want = groups(&["a b c", "d e f", "g h", "i", "j", "k", "l", "z"]);
    for (cfg, weight) in [("", None), ("{relationshipWeightProperty: 'weight'}", Some("weight")), ("{gamma: 0.1}", None)] {
        let s = LouvainRef { gamma: if cfg.contains("gamma") { 0.1 } else { 1.0 }, ..LOUVAIN };
        let (got, _) = louvain_checked(&db, cfg, &[], &[], weight, false, s);
        // Unweighted, z's relationship to a weighs 1 and z joins a, b and c.
        let mut want = want.clone();
        if weight.is_none() {
            want = groups(&["a b c z", "d e f", "g h", "i", "j", "k", "l"]);
        }
        assert_eq!(named_communities(&db, &got), want, "{cfg}");
    }
    // A graph of only self-loops, and one without relationships or nodes.
    let (got, q) = louvain_checked(&db, "{relationshipTypes: 'T', nodeLabels: 'Q'}", &["Q"], &["T"], None, false, LOUVAIN);
    assert!(got.is_empty() && q == 0.0);
    rows(&db, "MATCH (n) WHERE NOT n.name IN ['k', 'l'] DETACH DELETE n");
    let (got, q) = louvain_checked(&db, "{relationshipWeightProperty: 'weight'}", &[], &[], Some("weight"), false, LOUVAIN);
    // m = 7: k holds 5 of it, l 2, so each node's share is (4 m L - d^2) / 4 m^2 = 40/196.
    assert_eq!((named_communities(&db, &got), q), (groups(&["k", "l"]), 80.0 / 196.0));
    rows(&db, "MATCH (n) DETACH DELETE n");
    assert!(louvain(&db, "").is_empty());
}

/// The examples of the Neo4j GDS documentation for `gds.louvain.stream`: the same
/// communities (GDS's ids differ).
#[test]
fn louvain_of_the_gds_example() {
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (nAlice:User {name: 'Alice', seed: 42}), (nBridget:User {name: 'Bridget', seed: 42}), \
         (nCharles:User {name: 'Charles', seed: 42}), (nDoug:User {name: 'Doug'}), \
         (nMark:User {name: 'Mark'}), (nMichael:User {name: 'Michael'}), \
         (nAlice)-[:LINK {weight: 1}]->(nBridget), (nAlice)-[:LINK {weight: 1}]->(nCharles), \
         (nCharles)-[:LINK {weight: 1}]->(nBridget), (nAlice)-[:LINK {weight: 5}]->(nDoug), \
         (nMark)-[:LINK {weight: 1}]->(nDoug), (nMark)-[:LINK {weight: 1}]->(nMichael), \
         (nMichael)-[:LINK {weight: 1}]->(nMark)",
    );
    let (got, q) = louvain_checked(&db, "", &[], &[], None, false, LOUVAIN);
    assert_eq!(named_communities(&db, &got), groups(&["Alice Bridget Charles", "Doug Mark Michael"]));
    // GDS's modularity, 0.3571428571428571 = 5/14.
    assert_eq!(format!("{q:.15}"), "0.357142857142857");
    let (got, _) = louvain_checked(&db, "{relationshipWeightProperty: 'weight'}", &[], &[], Some("weight"), false, LOUVAIN);
    assert_eq!(named_communities(&db, &got), groups(&["Alice Doug", "Bridget Charles", "Mark Michael"]));
    let (got, _) = louvain_checked(&db, "{seedProperty: 'seed'}", &[], &[], None, true, LOUVAIN);
    assert_eq!(named_communities(&db, &got), groups(&["Alice Bridget Charles", "Doug Mark Michael"]));

    // The multi-level example: three communities after the first level, two after the
    // second. GDS's documentation shows four and three (modularity 0.3816 against 0.3768
    // here): its nodes move in another order.
    let db = Database::in_memory();
    rows(&db, "UNWIND ['a','b','c','d','e','f','g','h','i','j','k','l','m','n','x'] AS name CREATE (:Node {name: name})");
    let pairs = "ab ad af bd bx bg be cx cf dk ex ef eh fg gh hi hj ik jk jm jn km kl ln mn";
    for p in pairs.split(' ') {
        let (a, b) = (&p[..1], &p[1..]);
        rows(&db, &format!("MATCH (a:Node {{name: '{a}'}}), (b:Node {{name: '{b}'}}) CREATE (a)-[:TYPE]->(b)"));
    }
    let (got, _) = louvain_checked(&db, "", &[], &[], None, false, LOUVAIN);
    assert_eq!(named_communities(&db, &got), groups(&["a b c d e f g x", "h i j k l m n"]));
    let levels = louvain_rows(&db, "{includeIntermediateCommunities: true}");
    let first: BTreeMap<i64, i64> = levels.iter().map(|(n, (_, l))| (*n, l.as_ref().unwrap()[0])).collect();
    assert_eq!(named_communities(&db, &first), groups(&["a b d g", "c e f x", "h i j k l m n"]));
    assert!(levels.values().all(|(c, l)| l.as_ref().is_some_and(|l| l.len() == 2 && l[1] == *c)));
}

/// Zachary's karate club: the reference's communities, of modularity above 0.41 (about
/// 0.4198 at best), equal to `algo.modularity` on them and to Louvain's own value.
#[test]
fn louvain_of_the_karate_club() {
    let db = Database::in_memory();
    load_karate(&db);
    let (got, q) = louvain_checked(&db, "", &[], &[], None, false, LOUVAIN);
    let groups = members(&got);
    eprintln!("karate club: {} communities, modularity {q:.4}", groups.len());
    assert!(q > 0.41, "modularity {q}");
    rows(&db, "CALL algo.louvain() YIELD node, communityId SET node.community = communityId");
    let by_algo = total_modularity(&db, "{communityProperty: 'community'}");
    assert!((by_algo - q).abs() < 1e-12, "algo.modularity {by_algo}, Louvain {q}");
    // Louvain's own value, from the kernels.
    let csr = db.csr().unwrap();
    let cpu = CpuKernels::new();
    let view = graphbuff::UndirectedGraph::build(&csr, &csr.type_ids(&[]), None, &cpu);
    let start: Vec<u32> = (0..view.node_count() as u32).collect();
    let own = graphbuff::louvain::louvain(&cpu, &view, &start, &graphbuff::LouvainSettings::default(), &|| Ok(())).unwrap();
    assert_eq!(own.modularity().to_bits(), q.to_bits());
    assert!((by_algo - own.modularity()).abs() < 1e-12);
    let nodes: BTreeMap<i64, i64> =
        own.communities().iter().enumerate().map(|(i, c)| (csr.node_id(i as u32).0 as i64, i64::from(*c))).collect();
    assert_eq!(members(&nodes).into_values().collect::<Vec<_>>(), groups.values().cloned().collect::<Vec<_>>());
    // The two factions are known; no community mixes the two by more than one member.
    let faction = int_property(&db, "faction");
    for m in groups.values() {
        let officer = m.iter().filter(|n| faction[n] == 1).count();
        assert!(officer <= 1 || officer + 1 >= m.len(), "{m:?}");
    }
    for cfg in ["{maxIterations: 1}", "{maxLevels: 1}", "{tolerance: 0.01}", "{gamma: 0.5}", "{gamma: 2.0}"] {
        let s = match cfg {
            "{maxIterations: 1}" => LouvainRef { max_iterations: 1, ..LOUVAIN },
            "{maxLevels: 1}" => LouvainRef { max_levels: 1, ..LOUVAIN },
            "{tolerance: 0.01}" => LouvainRef { tolerance: 0.01, ..LOUVAIN },
            "{gamma: 0.5}" => LouvainRef { gamma: 0.5, ..LOUVAIN },
            _ => LouvainRef { gamma: 2.0, ..LOUVAIN },
        };
        louvain_checked(&db, cfg, &[], &[], None, false, s);
    }
    let consecutive = louvain(&db, "{consecutiveIds: true}");
    let smallest: Vec<i64> = groups.keys().copied().collect();
    assert_eq!(consecutive, got.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect());
}

/// Seeds, `maxLevels`, `maxIterations`, `tolerance`, `gamma`,
/// `includeIntermediateCommunities`, `consecutiveIds`, `nodeLabels` and
/// `relationshipTypes` on small graphs, and the errors they give.
#[test]
fn louvain_settings() {
    let db = Database::in_memory();
    // Triangles a, b, c and d, e, f. x is tied to b and c by weight 1 each, and to d, e and
    // f by 0.5 each; y to a by weight 0. g and h have no relationships; i is a Q.
    rows(
        &db,
        "CREATE (a:P {name: 'a', side: 1}), (b:P {name: 'b', side: 1}), (c:P {name: 'c', side: 1}), \
         (d:P {name: 'd', side: 2}), (e:P {name: 'e', side: 2}), (f:P {name: 'f', side: 2}), \
         (x:P {name: 'x'}), (y:P {name: 'y'}), (g:P {name: 'g'}), (h:P {name: 'h'}), (i:Q {name: 'i'}), \
         (a)-[:T]->(b), (b)-[:T]->(c), (c)-[:T]->(a), (d)-[:T]->(e), (e)-[:T]->(f), (f)-[:T]->(d), \
         (x)-[:L]->(b), (x)-[:L {weight: 1}]->(c), (d)-[:L {weight: 0.5}]->(x), (x)-[:L {weight: 0.5}]->(e), \
         (f)-[:L {weight: 0.5}]->(x), (y)-[:L {weight: 0}]->(a), (i)-[:T]->(f)",
    );
    let ids = ids_by_name(&db);
    let l = LOUVAIN;
    let checked = |cfg: &str, labels: &[&str], types: &[&str], weight: Option<&str>, seeded: bool| {
        named_communities(&db, &louvain_checked(&db, cfg, labels, types, weight, seeded, l).0)
    };
    // Unweighted, x has three relationships to d, e and f and two to b and c; weighted, 2
    // to b and c and 1.5 to the others. y follows a only unweighted.
    assert_eq!(checked("", &[], &[], None, false), groups(&["a b c y", "d e f i x", "g", "h"]));
    let weighted = checked("{relationshipWeightProperty: 'weight'}", &[], &[], Some("weight"), false);
    assert_eq!(weighted, groups(&["a b c x", "d e f i", "g", "h", "y"]));
    // Types: without L, x and y are alone; labels: without i, and i alone.
    assert_eq!(checked("{relationshipTypes: 'T'}", &[], &["T"], None, false), groups(&["a b c", "d e f i", "g", "h", "x", "y"]));
    checked("{relationshipTypes: ['L'], relationshipWeightProperty: 'weight'}", &[], &["L"], Some("weight"), false);
    checked("{relationshipTypes: ['L', 'T', 'L'], orientation: 'REVERSE'}", &[], &["L", "T"], None, false);
    let p = checked("{nodeLabels: 'P', relationshipWeightProperty: 'weight'}", &["P"], &[], Some("weight"), false);
    assert_eq!(p, groups(&["a b c x", "d e f", "g", "h", "y"]));
    assert_eq!(louvain(&db, "{nodeLabels: ['Q'], consecutiveIds: true}"), BTreeMap::from([(ids["i"], 0)]));
    assert_eq!(louvain(&db, "{nodeLabels: ['Q', 'P']}"), louvain(&db, ""));
    assert!(louvain(&db, "{nodeLabels: 'Missing'}").is_empty());

    // Seeds: one seed starts the triangles, g and h together. A missing (i), null (x) or
    // negative (y) seed starts alone.
    rows(&db, "MATCH (n) WHERE n.name IN ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] SET n.seed = 7");
    rows(&db, "MATCH (n {name: 'y'}) SET n.seed = -7");
    rows(&db, "MATCH (n {name: 'x'}) SET n.seed = null");
    let cfg = "{seedProperty: 'seed', relationshipWeightProperty: 'weight'}";
    let seeded = louvain_checked(&db, cfg, &[], &[], Some("weight"), true, l).0;
    // Seed 7 starts both triangles together. x, in the first colour class, joins them, and
    // then no node has weight to another community: one community, of modularity 0.
    assert_eq!(named_communities(&db, &seeded), groups(&["a b c d e f g h i x", "y"]));
    assert_eq!(seeded[&ids["g"]], ids["a"], "the smallest node id, not the seed");
    rows(&db, "MATCH (n) WHERE n.name IN ['g', 'h'] SET n.seed = 3");
    rows(&db, "MATCH (n) WHERE n.name IN ['d', 'e', 'f'] SET n.seed = 0");
    let seeded = named_communities(&db, &louvain_checked(&db, cfg, &[], &[], Some("weight"), true, l).0);
    assert_eq!(seeded, groups(&["a b c x", "d e f i", "g h", "y"]));
    louvain_checked(&db, "{seedProperty: 'seed', maxIterations: 1}", &[], &[], None, true, LouvainRef { max_iterations: 1, ..l });
    assert_eq!(louvain(&db, "{seedProperty: 'missing'}"), louvain(&db, ""));
    for (q, msg) in [
        ("MATCH (n {name: 'h'}) SET n.seed = 1.5", "a seed must be an integer, but `seed` of node {h} is FLOAT"),
        ("MATCH (n {name: 'h'}) SET n.seed = 'one'", "a seed must be an integer, but `seed` of node {h} is STRING"),
        ("MATCH (n {name: 'h'}) SET n.seed = [1]", "a seed must be an integer, but `seed` of node {h} is LIST"),
    ] {
        rows(&db, q);
        let e = db.execute("CALL algo.louvain({seedProperty: 'seed'})").unwrap_err();
        let msg = format!("algo.louvain: {}", msg.replace("{h}", &ids["h"].to_string()));
        assert!(e.to_string().contains(&msg), "{q}: {e}");
        // Outside the subgraph, the value is not read.
        assert!(db.execute("CALL algo.louvain({seedProperty: 'seed', nodeLabels: 'Q'})").is_ok(), "{q}");
    }
    rows(&db, "MATCH (n {name: 'h'}) SET n.seed = 3");
    // Bad weights.
    for (value, what) in [("-1", "-1"), ("'heavy'", "STRING")] {
        rows(&db, &format!("MATCH (:P {{name: 'x'}})-[r]->(:P {{name: 'e'}}) SET r.weight = {value}"));
        let e = db.execute("CALL algo.louvain({relationshipWeightProperty: 'weight'})").unwrap_err();
        assert!(matches!(e, Error::Type(_)), "{e}");
        let msg = "algo.louvain: a relationship weight must be a finite number of at least 0, but `weight`";
        assert!(e.to_string().contains(msg) && e.to_string().ends_with(what), "{e}");
    }

    // Levels: in a ring of 30 cliques of 5 the first level finds the cliques, the second
    // joins neighbouring ones (see `louvain_known_answers`).
    let db = ring_of_cliques(30, 5);
    let cliques = members(&int_property(&db, "clique")).into_values().collect::<Vec<_>>();
    let levels = louvain_rows(&db, "{includeIntermediateCommunities: true}");
    let level = |k: usize| -> BTreeMap<i64, i64> { levels.iter().map(|(n, (_, l))| (*n, l.as_ref().unwrap()[k])).collect() };
    let depth = levels.values().next().unwrap().1.as_ref().unwrap().len();
    assert!(depth >= 2, "{depth} levels");
    assert_eq!(members(&level(0)).into_values().collect::<Vec<_>>(), cliques);
    // Each entry is a level's communityId; the last is the result.
    let last = level(depth - 1);
    assert!(levels.iter().all(|(n, (c, _))| last[n] == *c));
    assert!(members(&last).len() < 30);
    let one = louvain_checked(&db, "{maxLevels: 1}", &[], &[], None, false, LouvainRef { max_levels: 1, ..l }).0;
    assert_eq!(one, level(0));
    let two = louvain_checked(&db, "{maxLevels: 2}", &[], &[], None, false, LouvainRef { max_levels: 2, ..l }).0;
    assert_eq!(two, level(1));
    assert_eq!(louvain(&db, "{maxLevels: 1000}"), last);
    // Without intermediates, the list is null.
    assert!(louvain_rows(&db, "{includeIntermediateCommunities: false}").values().all(|(_, l)| l.is_none()));
    // consecutiveIds: 0, 1, 2, … in the order of the smallest ids.
    let smallest: Vec<i64> = members(&last).into_keys().collect();
    let consecutive = louvain(&db, "{consecutiveIds: true}");
    assert_eq!(consecutive, last.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect());

    // Passes: in the karate club at gamma 1.5 one pass a level gives other communities. A
    // tolerance of 1 stops after the first pass of each level, as maxIterations 1 does.
    let db = Database::in_memory();
    load_karate(&db);
    let s = LouvainRef { gamma: 1.5, max_iterations: 1, ..l };
    let once = louvain_checked(&db, "{gamma: 1.5, maxIterations: 1}", &[], &[], None, false, s).0;
    assert_ne!(once, louvain(&db, "{gamma: 1.5}"));
    assert_eq!(louvain(&db, "{gamma: 1.5, tolerance: 1}"), once);
    assert_eq!(louvain(&db, "{gamma: 1.5, tolerance: 1.0e100, maxIterations: 1000}"), once);
    let s = LouvainRef { gamma: 1.5, tolerance: 1.0, ..l };
    louvain_checked(&db, "{gamma: 1.5, tolerance: 1}", &[], &[], None, false, s);
    // gamma: more communities as it grows.
    let count = |gamma: f64| members(&louvain(&db, &format!("{{gamma: {gamma:?}}}"))).len();
    let counts: Vec<usize> = [0.1, 0.5, 1.0, 2.0, 5.0, 100.0].map(count).to_vec();
    assert!(counts.is_sorted() && counts[0] == 1 && counts[5] == 34 && counts[2] == 4, "{counts:?}");
}

/// `algo.louvain` gives the same communities on any number of CPU threads, on a graph large
/// enough for its rows to be split over them.
#[test]
fn louvain_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0x0c0f_fee0_1234_5678u64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..40_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..120_000 {
        // Mostly inside blocks of 50 nodes, some across; some self-loops, some parallel or
        // two-way relationships; weights whole and fractional, some missing.
        let mut uniform = || splitmix64(&mut state) as usize % ids.len();
        let a = uniform();
        let b = match k % 20 {
            0 => a,
            1 | 2 => uniform(),
            _ => a / 50 * 50 + uniform() % 50,
        };
        let w = match k % 4 {
            0 => None,
            1 => Some(graphbuff::Value::Int((k % 7) as i64)),
            _ => Some(graphbuff::Value::Float((k % 13) as f64 / 3.0)),
        };
        let props: BTreeMap<String, graphbuff::Value> = w.map(|w| ("weight".to_string(), w)).into_iter().collect();
        let t = ["A", "B"][k % 2];
        g.create_relationship(ids[a], ids[b], t, props.clone()).unwrap();
        if k % 10 == 0 {
            g.create_relationship(ids[b], ids[a], t, props).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, _) = edges(&db);
    let rels = weighted_edges(&db, "weight");
    let none = BTreeMap::new();
    for (types, weighted, cfg) in [
        (vec![], false, "{includeIntermediateCommunities: true}"),
        (vec![], true, "{relationshipWeightProperty: 'weight', includeIntermediateCommunities: true}"),
        (vec!["B"], true, "{relationshipTypes: 'B', relationshipWeightProperty: 'weight', includeIntermediateCommunities: true}"),
    ] {
        let (levels, _) = louvain_ref(&nodes, &rels, &types, weighted, &none, LOUVAIN);
        let last = levels.last().unwrap();
        let want: LouvainRows = last.iter().map(|(n, c)| (*n, (*c, Some(levels.iter().map(|l| l[n]).collect())))).collect();
        let groups = members(last);
        let large = groups.values().filter(|m| m.len() > 20).count();
        let what = format!("{cfg}: {} levels, {} communities, {large} of more than 20", levels.len(), groups.len());
        assert!(levels.len() > 1 && large > 100, "{what}");
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(louvain_rows(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}

/// A planted partition of 100,000 nodes in 100 groups of 1,000: about 20 relationships a
/// node inside its group and 1 to other groups. Louvain finds the groups exactly.
#[test]
fn louvain_finds_a_planted_partition() {
    const NODES: usize = 100_000;
    const GROUP: usize = 1_000;
    let mut g = MemoryGraph::new();
    let mut state = 0x91a3_7c55_0d2e_4b19u64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..NODES).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..NODES * 21 / 2 {
        let a = splitmix64(&mut state) as usize % NODES;
        let b = if k % 21 == 0 {
            splitmix64(&mut state) as usize % NODES
        } else {
            a / GROUP * GROUP + splitmix64(&mut state) as usize % GROUP
        };
        g.create_relationship(ids[a], ids[b], "R", BTreeMap::new()).unwrap();
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let started = std::time::Instant::now();
    let got = rows(&db, "CALL algo.louvain() YIELD node, communityId RETURN id(node), communityId");
    eprintln!("planted partition: {} nodes in {:?}", got.len(), started.elapsed());
    // Node ids follow creation order, so a node's group is its id / GROUP.
    let mut found: BTreeMap<i64, BTreeSet<i64>> = BTreeMap::new();
    for r in &got {
        found.entry(int(&r[1])).or_default().insert(int(&r[0]) / GROUP as i64);
    }
    assert_eq!(got.len(), NODES);
    assert_eq!(found.len(), NODES / GROUP);
    assert!(found.values().all(|groups| groups.len() == 1), "a community spans groups");
}

/// The settings of `leiden_ref`: Louvain's, the refinement's `theta` and the seed.
#[derive(Clone, Copy)]
struct LeidenRef {
    louvain: LouvainRef,
    theta: f64,
    seed: u64,
}

const LEIDEN: LeidenRef = LeidenRef { louvain: LOUVAIN, theta: 0.01, seed: 0 };

/// A uniform draw in [0, 1) from the top 53 bits of the next SplitMix64 number.
fn uniform_ref(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// One level's refinement of `community` (per node, a node standing for its community)
/// over `g`, drawing from SplitMix64 at state `seed`: every node starts alone; in node order,
/// a node still alone and well connected to its community S (weight to the rest of S at
/// least `gamma * k * (d_S - k) / 2m`) draws among staying (gain 0) and the refined
/// communities of S it has weight to that are well connected to S and gain at least 0,
/// with weights `exp((gain - top) / theta)` added in that order, `top` the largest gain.
/// Returns per node a node standing for its refined community.
fn refine_ref(g: &RefGraph, community: &[usize], gamma: f64, theta: f64, seed: u64) -> Vec<usize> {
    let (n, m) = (g.rows.len(), g.total);
    let mut refined: Vec<usize> = (0..n).collect();
    if m == 0.0 {
        return refined;
    }
    let mut whole: BTreeMap<usize, f64> = BTreeMap::new();
    for i in 0..n {
        *whole.entry(community[i]).or_default() += g.strength[i];
    }
    let to_rest = |i: usize| {
        g.rows[i].iter().filter(|&&(v, w)| v != i && w > 0.0 && community[v] == community[i]).fold(0.0, |s, x| s + x.1)
    };
    let mut ext: Vec<f64> = (0..n).map(to_rest).collect();
    let mut total = g.strength.clone();
    let mut size = vec![1; n];
    let well = |ext: f64, total: f64, s: f64| ext >= gamma * total / (2.0 * m) * (s - total);
    let mut state = seed;
    for i in 0..n {
        let (k, s) = (g.strength[i], whole[&community[i]]);
        if size[i] != 1 || refined[i] != i || !well(ext[i], k, s) {
            continue;
        }
        let mut to: BTreeMap<usize, f64> = BTreeMap::new();
        for &(v, w) in &g.rows[i] {
            if v != i && w > 0.0 && community[v] == community[i] {
                *to.entry(refined[v]).or_default() += w;
            }
        }
        let factor = gamma * k / (2.0 * m);
        let candidates: Vec<(f64, usize)> = to
            .iter()
            .map(|(&r, &w)| (w - total[r] * factor, r))
            .filter(|&(gain, r)| gain >= 0.0 && well(ext[r], total[r], s))
            .collect();
        if candidates.is_empty() {
            continue;
        }
        let top = candidates.iter().fold(0.0, |t: f64, c| t.max(c.0));
        let weights: Vec<f64> = std::iter::once((-top / theta).exp())
            .chain(candidates.iter().map(|c| ((c.0 - top) / theta).exp()))
            .collect();
        let x = uniform_ref(&mut state) * weights.iter().fold(0.0, |t, w| t + w);
        let mut acc = 0.0;
        let pick = weights.iter().position(|w| {
            acc += w;
            x < acc
        });
        if let Some(r) = match pick {
            Some(0) => None,
            Some(p) => Some(candidates[p - 1].1),
            None => Some(candidates.last().unwrap().1),
        } {
            ext[r] += ext[i] - 2.0 * to[&r];
            total[r] += k;
            size[r] += 1;
            size[i] = 0;
            refined[i] = r;
        }
    }
    refined
}

/// Leiden over the relationships of `types` (empty = all) among `nodes`, each weighing its
/// weight (1 without one, or without `weighted`), starting from `seeds` as `louvain_ref`
/// does. A level runs `local_moving_ref`, then `refine_ref` with seed `seed + level`; its
/// communities are the refined ones. A level whose refinement merges nothing ends the run
/// (kept only if it is the first); otherwise the refined communities become the nodes of
/// the next level, starting together by local moving community, up to `max_levels`.
///
/// Returns per level node id → community id (the smallest node id in it), and per level
/// the modularity of its communities.
fn leiden_ref(
    nodes: &[i64],
    rels: &WeightedRels,
    types: &[&str],
    weighted: bool,
    seeds: &BTreeMap<i64, i64>,
    s: LeidenRef,
) -> (Vec<BTreeMap<i64, i64>>, Vec<f64>) {
    let mut g = RefGraph::of(nodes, rels, types, weighted);
    let mut first: BTreeMap<i64, usize> = BTreeMap::new();
    let mut start: Vec<usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| match seeds.get(n) {
            Some(&seed) if seed >= 0 => *first.entry(seed).or_insert(i),
            _ => i,
        })
        .collect();
    let mut node: Vec<usize> = (0..nodes.len()).collect();
    let (mut levels, mut modularities) = (Vec::new(), Vec::new());
    for level in 0..s.louvain.max_levels {
        let mut community = start.clone();
        local_moving_ref(&g, &mut community, s.louvain);
        let mut refined = refine_ref(&g, &community, s.louvain.gamma, s.theta, s.seed.wrapping_add(level as u64));
        let q = modularity_ref(&g, &refined, s.louvain.gamma);
        let count = dense_ref(&mut refined);
        let merged = count < g.rows.len();
        if level == 0 || merged {
            for x in &mut node {
                *x = refined[*x];
            }
            let mut smallest: BTreeMap<usize, i64> = BTreeMap::new();
            for (i, c) in node.iter().enumerate() {
                smallest.entry(*c).or_insert(nodes[i]);
            }
            levels.push(nodes.iter().zip(&node).map(|(n, c)| (*n, smallest[c])).collect());
            modularities.push(q);
        }
        if !merged {
            break;
        }
        // Each refined community starts with the first one of its local moving community.
        let mut first: BTreeMap<usize, usize> = BTreeMap::new();
        start = vec![0; count];
        for i in 0..g.rows.len() {
            start[refined[i]] = *first.entry(community[i]).or_insert(refined[i]);
        }
        g = aggregate_ref(&g, &refined, count);
    }
    (levels, modularities)
}

/// node id → community id, from `algo.leiden(cfg)`.
fn leiden<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, i64> {
    per_node_int(db, &format!("CALL algo.leiden({cfg})"), "communityId")
}

/// Per node id: `communityId` and `intermediateCommunityIds` of `algo.leiden(cfg)`.
fn leiden_rows<S: GraphStore>(db: &Database<S>, cfg: &str) -> LouvainRows {
    let q = format!(
        "CALL algo.leiden({cfg}) YIELD node, communityId, intermediateCommunityIds \
         RETURN id(node), communityId, intermediateCommunityIds"
    );
    rows(db, &q)
        .iter()
        .map(|r| {
            let levels = match &r[2] {
                ResultValue::Null => None,
                ResultValue::List(l) => Some(l.iter().map(int).collect()),
                v => panic!("{v:?}"),
            };
            (int(&r[0]), (int(&r[1]), levels))
        })
        .collect()
}

/// Whether every community of `community` (node id → id) induces a connected subgraph:
/// a breadth-first search inside each community over `rels` of `types` (empty = all) in
/// either direction, of weight above 0 with `weighted` (1 where missing), reaches all of it.
fn all_connected(community: &BTreeMap<i64, i64>, rels: &WeightedRels, types: &[&str], weighted: bool) -> bool {
    let mut adjacent: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for (a, b, t, w) in rels {
        let counts = !weighted || w.unwrap_or(1.0) > 0.0;
        if counts
            && (types.is_empty() || types.contains(&t.as_str()))
            && community.contains_key(a)
            && community.contains_key(b)
        {
            adjacent.entry(*a).or_default().push(*b);
            adjacent.entry(*b).or_default().push(*a);
        }
    }
    members(community).values().all(|m| {
        let mut seen = BTreeSet::from([m[0]]);
        let mut queue = VecDeque::from([m[0]]);
        while let Some(u) = queue.pop_front() {
            for v in adjacent.get(&u).into_iter().flatten() {
                if community[v] == community[&u] && seen.insert(*v) {
                    queue.push_back(*v);
                }
            }
        }
        seen.len() == m.len()
    })
}

/// `algo.leiden(cfg)`, and with `includeIntermediateCommunities: true`, against
/// `leiden_ref` over the nodes of `db` with labels in `labels` (empty = all) and the
/// relationships of `types` weighing property `weight` (or 1), with seeds from node property
/// `seed` if `seeded`. Every level's communities are connected. Returns the communities and
/// the reference's modularity.
#[allow(clippy::too_many_arguments)]
fn leiden_checked<S: GraphStore>(
    db: &Database<S>,
    cfg: &str,
    labels: &[&str],
    types: &[&str],
    weight: Option<&str>,
    seeded: bool,
    s: LeidenRef,
) -> (BTreeMap<i64, i64>, f64) {
    let all = self::labels(db);
    let keep: BTreeSet<i64> = all
        .iter()
        .filter(|(_, l)| labels.is_empty() || l.iter().any(|l| labels.contains(&l.as_str())))
        .map(|(n, _)| *n)
        .collect();
    let nodes: Vec<i64> = keep.iter().copied().collect();
    let rels: Vec<_> = weighted_edges(db, weight.unwrap_or("weight"))
        .into_iter()
        .filter(|r| keep.contains(&r.0) && keep.contains(&r.1))
        .collect();
    let seeds = if seeded { int_property(db, "seed") } else { BTreeMap::new() };
    let (levels, modularities) = leiden_ref(&nodes, &rels, types, weight.is_some(), &seeds, s);
    for (l, level) in levels.iter().enumerate() {
        assert!(all_connected(level, &rels, types, weight.is_some()), "{cfg}: level {l} has a disconnected community");
    }
    let got = leiden_rows(db, cfg);
    let want: LouvainRows = levels.last().unwrap().iter().map(|(n, c)| (*n, (*c, None))).collect();
    assert_eq!(got, want, "{cfg}");
    let with = leiden_rows(db, &with_setting(cfg, "includeIntermediateCommunities: true"));
    let want: LouvainRows =
        want.iter().map(|(n, (c, _))| (*n, (*c, Some(levels.iter().map(|l| l[n]).collect())))).collect();
    assert_eq!(with, want, "{cfg}, with intermediate communities");
    (got.into_iter().map(|(n, (c, _))| (n, c)).collect(), *modularities.last().unwrap())
}

/// `algo.leiden` against the reference on the graph of `load` (after `check_louvain` set
/// its weights and seeds): weights, seeds, types, labelled subgraphs, every setting.
fn check_leiden<S: GraphStore>(db: &Database<S>) {
    let l = LEIDEN;
    let lv = |f: fn(&mut LouvainRef)| {
        let mut s = LEIDEN;
        f(&mut s.louvain);
        s
    };
    type Case<'a> = (Vec<&'a str>, Vec<&'a str>, Option<&'a str>, bool, LeidenRef, &'a str);
    let cases: [Case; 17] = [
        (vec![], vec![], None, false, l, ""),
        (vec![], vec![], None, false, l, "{orientation: 'REVERSE', maxLevels: 10, theta: 0.01, randomSeed: 0}"),
        (vec![], vec![], Some("count"), false, l, "{relationshipWeightProperty: 'count'}"),
        (vec![], vec![], Some("strength"), false, l, "{relationshipWeightProperty: 'strength'}"),
        (
            vec![],
            vec!["A"],
            Some("strength"),
            true,
            l,
            "{relationshipTypes: 'A', relationshipWeightProperty: 'strength', seedProperty: 'seed'}",
        ),
        (vec![], vec!["B"], None, false, l, "{relationshipTypes: ['B']}"),
        (vec![], vec![], None, true, l, "{seedProperty: 'seed', orientation: 'UNDIRECTED'}"),
        (vec!["X"], vec![], None, false, l, "{nodeLabels: 'X'}"),
        (
            vec!["X", "Y"],
            vec!["A"],
            Some("count"),
            true,
            lv(|s| s.max_iterations = 1),
            "{nodeLabels: ['Y', 'X'], relationshipTypes: 'A', relationshipWeightProperty: 'count', \
             seedProperty: 'seed', maxIterations: 1}",
        ),
        (vec![], vec![], None, false, lv(|s| s.max_levels = 1), "{maxLevels: 1}"),
        (
            vec![],
            vec![],
            Some("strength"),
            false,
            lv(|s| s.tolerance = 0.05),
            "{relationshipWeightProperty: 'strength', tolerance: 0.05}",
        ),
        (
            vec![],
            vec![],
            Some("count"),
            false,
            lv(|s| s.gamma = 2.5),
            "{relationshipWeightProperty: 'count', gamma: 2.5}",
        ),
        (vec![], vec![], None, false, LeidenRef { seed: 12345, ..l }, "{randomSeed: 12345}"),
        (vec![], vec![], None, false, LeidenRef { theta: 1e-9, ..l }, "{theta: 1.0e-9}"),
        (
            vec![],
            vec![],
            Some("strength"),
            false,
            LeidenRef { theta: 5.0, seed: 3, ..l },
            "{relationshipWeightProperty: 'strength', theta: 5.0, randomSeed: 3}",
        ),
        (vec![], vec![], None, false, LeidenRef { seed: u64::MAX >> 1, ..l }, "{randomSeed: 9223372036854775807}"),
        (vec!["Missing"], vec![], None, false, l, "{nodeLabels: 'Missing'}"),
    ];
    for (labels, types, weight, seeded, s, cfg) in cases {
        let (got, q) = leiden_checked(db, cfg, &labels, &types, weight, seeded, s);
        if labels.is_empty() && types.is_empty() && !seeded && cfg.is_empty() {
            let groups = members(&got);
            let joined = groups.values().filter(|m| m.len() > 2).count();
            assert!(
                joined > 4 && groups.len() > joined,
                "{cfg}: {} communities, {joined} of three or more",
                groups.len()
            );
            assert!(q > 0.5, "{cfg}: modularity {q}");
        }
    }
    let plain = leiden(db, "");
    assert_ne!(plain, leiden(db, "{relationshipWeightProperty: 'strength'}"));
    assert_ne!(plain, leiden(db, "{seedProperty: 'seed'}"));
    let count = |cfg: &str| members(&leiden(db, cfg)).len();
    assert!(count("{gamma: 0.01}") < count("") && count("") < count("{gamma: 3}"));
}

/// Rings of cliques, two cliques joined by one relationship, separate components, nodes
/// without relationships and nodes with only self-loops.
#[test]
fn leiden_known_answers() {
    // As for Louvain: every clique is a community until the ring has more cliques than
    // gamma times a clique's weighted degree; then neighbouring cliques join.
    let sizes = (3..=6).flat_map(|r| (3..=7).map(move |s| (r, s)));
    for (r, s) in sizes.chain([(12, 4), (20, 4), (30, 5), (40, 3)]) {
        let db = ring_of_cliques(r, s);
        let d = s * (s - 1) + 2;
        let cliques = members(&int_property(&db, "clique"));
        for gamma in [1.0, 2.0, 0.5] {
            let what = format!("{r} cliques of {s}, gamma {gamma}");
            let cfg = format!("{{gamma: {gamma:?}}}");
            let s = LeidenRef { louvain: LouvainRef { gamma, ..LOUVAIN }, ..LEIDEN };
            let (got, q) = leiden_checked(&db, &cfg, &[], &[], None, false, s);
            for m in cliques.values() {
                assert!(m.iter().all(|n| got[n] == got[&m[0]]), "{what}: clique {m:?} split");
            }
            let found = members(&got).len() as i64;
            if r as f64 <= gamma * d as f64 {
                assert_eq!(found, r, "{what}");
            } else {
                assert!(found < r, "{what}: {found} communities");
            }
            if gamma == 1.0 {
                rows(&db, "CALL algo.leiden() YIELD node, communityId SET node.community = communityId");
                let found = total_modularity(&db, "{communityProperty: 'community'}");
                let cliques = total_modularity(&db, "{communityProperty: 'clique'}");
                assert!(
                    (found - q).abs() < 1e-12 && found >= cliques,
                    "{what}: modularity {found}, {q}, cliques {cliques}"
                );
            }
        }
    }

    // Two cliques of s joined by one relationship.
    for s in 3..=8 {
        let db = ring_of_cliques(2, s);
        rows(&db, "MATCH (a:V {i: 0})-[r:NEXT]-() DELETE r");
        let (got, _) = leiden_checked(&db, "", &[], &[], None, false, LEIDEN);
        let cliques: Vec<Vec<i64>> = members(&int_property(&db, "clique")).into_values().collect();
        assert_eq!(members(&got).into_values().collect::<Vec<_>>(), cliques, "two cliques of {s}");
    }

    // Separate components never share a community; nodes without relationships or with
    // only self-loops stay alone, even when seeded together.
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (a:P {name: 'a', seed: 1})-[:T]->(b:P {name: 'b', seed: 1})-[:T]->(c:P {name: 'c'})-[:T]->(a), \
         (d:P {name: 'd', seed: 1})-[:T]->(e:P {name: 'e'})-[:T]->(f:P {name: 'f'})-[:T]->(d), \
         (g:P {name: 'g', seed: 2})-[:T]->(h:P {name: 'h'}), (i:P {name: 'i', seed: 2}), (j:P {name: 'j', seed: 2}), \
         (k:P {name: 'k', seed: 2})-[:T {weight: 5}]->(k), (l:P {name: 'l'})-[:T]->(l), (l)-[:T]->(l), \
         (z:P {name: 'z'})-[:T {weight: 0}]->(a)",
    );
    for (cfg, weight, seeded) in [
        ("", None, false),
        ("{relationshipWeightProperty: 'weight'}", Some("weight"), false),
        ("{gamma: 0.1}", None, false),
        ("{seedProperty: 'seed'}", None, true),
        ("{seedProperty: 'seed', relationshipWeightProperty: 'weight', maxLevels: 1}", Some("weight"), true),
    ] {
        let mut s = LEIDEN;
        if cfg.contains("gamma") {
            s.louvain.gamma = 0.1;
        }
        if cfg.contains("maxLevels") {
            s.louvain.max_levels = 1;
        }
        let (got, _) = leiden_checked(&db, cfg, &[], &[], weight, seeded, s);
        // Unweighted, z's relationship to a weighs 1 and z joins a, b and c.
        let want = if weight.is_none() {
            groups(&["a b c z", "d e f", "g h", "i", "j", "k", "l"])
        } else {
            groups(&["a b c", "d e f", "g h", "i", "j", "k", "l", "z"])
        };
        assert_eq!(named_communities(&db, &got), want, "{cfg}");
    }
    rows(&db, "MATCH (n) WHERE NOT n.name IN ['k', 'l'] DETACH DELETE n");
    let (got, q) =
        leiden_checked(&db, "{relationshipWeightProperty: 'weight'}", &[], &[], Some("weight"), false, LEIDEN);
    assert_eq!((named_communities(&db, &got), q), (groups(&["k", "l"]), 80.0 / 196.0));
    rows(&db, "MATCH (n) DETACH DELETE n");
    assert!(leiden(&db, "").is_empty());
}

/// 21 nodes on which `algo.louvain` returns a disconnected community: {3, 5} and
/// {4, 16, 18} end in one community, tied to each other only through 14, which is in
/// another. Leiden's refinement splits them.
#[test]
fn leiden_fixes_louvains_disconnected_community() {
    const PAIRS: [(i64, i64); 40] = [
        (0, 8),
        (0, 11),
        (0, 14),
        (0, 17),
        (1, 3),
        (1, 9),
        (1, 14),
        (1, 15),
        (1, 16),
        (1, 19),
        (2, 8),
        (2, 11),
        (2, 14),
        (2, 17),
        (3, 5),
        (3, 14),
        (4, 14),
        (4, 16),
        (4, 19),
        (6, 9),
        (6, 11),
        (6, 12),
        (6, 13),
        (6, 15),
        (7, 13),
        (8, 11),
        (8, 14),
        (8, 17),
        (9, 12),
        (10, 11),
        (10, 13),
        (11, 20),
        (12, 15),
        (12, 19),
        (14, 17),
        (14, 19),
        (14, 20),
        (15, 19),
        (16, 18),
        (17, 20),
    ];
    let db = Database::in_memory();
    rows(&db, "UNWIND range(0, 20) AS i CREATE (:V {i: i})");
    for (a, b) in PAIRS {
        rows(&db, &format!("MATCH (a:V {{i: {a}}}), (b:V {{i: {b}}}) CREATE (a)-[:R]->(b)"));
    }
    let by_i: BTreeMap<i64, i64> =
        rows(&db, "MATCH (n:V) RETURN id(n), n.i").iter().map(|r| (int(&r[0]), int(&r[1]))).collect();
    let rels = weighted_edges(&db, "weight");
    let named = |c: &BTreeMap<i64, i64>| -> Vec<Vec<i64>> {
        let mut out: Vec<Vec<i64>> = members(c).into_values().map(|m| m.iter().map(|n| by_i[n]).collect()).collect();
        out.sort();
        out
    };
    let louvain = louvain_checked(&db, "", &[], &[], None, false, LOUVAIN).0;
    assert!(!all_connected(&louvain, &rels, &[], false));
    assert!(named(&louvain).contains(&vec![3, 4, 5, 16, 18]), "{:?}", named(&louvain));
    let (got, q) = leiden_checked(&db, "", &[], &[], None, false, LEIDEN);
    assert!(all_connected(&got, &rels, &[], false));
    assert!(named(&got).contains(&vec![3, 5]) && named(&got).contains(&vec![4, 16, 18]), "{:?}", named(&got));
    rows(&db, "CALL algo.louvain() YIELD node, communityId SET node.louvain = communityId");
    let louvain_q = total_modularity(&db, "{communityProperty: 'louvain'}");
    eprintln!("Louvain's flaw: Louvain modularity {louvain_q:.4}, Leiden {q:.4}");
    for seed in 0..20 {
        let cfg = format!("{{randomSeed: {seed}}}");
        leiden_checked(&db, &cfg, &[], &[], None, false, LeidenRef { seed, ..LEIDEN });
    }
}

/// The graphs of the Neo4j GDS documentation's Louvain examples, with every level
/// connected: Leiden finds Louvain's communities on the first, and on the second splits
/// Louvain's h i j k l m n in two.
#[test]
fn leiden_of_the_gds_example() {
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (nAlice:User {name: 'Alice', seed: 42}), (nBridget:User {name: 'Bridget', seed: 42}), \
         (nCharles:User {name: 'Charles', seed: 42}), (nDoug:User {name: 'Doug'}), \
         (nMark:User {name: 'Mark'}), (nMichael:User {name: 'Michael'}), \
         (nAlice)-[:LINK {weight: 1}]->(nBridget), (nAlice)-[:LINK {weight: 1}]->(nCharles), \
         (nCharles)-[:LINK {weight: 1}]->(nBridget), (nAlice)-[:LINK {weight: 5}]->(nDoug), \
         (nMark)-[:LINK {weight: 1}]->(nDoug), (nMark)-[:LINK {weight: 1}]->(nMichael), \
         (nMichael)-[:LINK {weight: 1}]->(nMark)",
    );
    let (got, q) = leiden_checked(&db, "", &[], &[], None, false, LEIDEN);
    assert_eq!(named_communities(&db, &got), groups(&["Alice Bridget Charles", "Doug Mark Michael"]));
    assert_eq!(format!("{q:.15}"), "0.357142857142857");
    let (got, _) =
        leiden_checked(&db, "{relationshipWeightProperty: 'weight'}", &[], &[], Some("weight"), false, LEIDEN);
    assert_eq!(named_communities(&db, &got), groups(&["Alice Doug", "Bridget Charles", "Mark Michael"]));
    let (got, _) = leiden_checked(&db, "{seedProperty: 'seed'}", &[], &[], None, true, LEIDEN);
    assert_eq!(named_communities(&db, &got), groups(&["Alice Bridget Charles", "Doug Mark Michael"]));

    let db = Database::in_memory();
    rows(
        &db,
        "UNWIND ['a','b','c','d','e','f','g','h','i','j','k','l','m','n','x'] AS name CREATE (:Node {name: name})",
    );
    let pairs = "ab ad af bd bx bg be cx cf dk ex ef eh fg gh hi hj ik jk jm jn km kl ln mn";
    for p in pairs.split(' ') {
        let (a, b) = (&p[..1], &p[1..]);
        rows(&db, &format!("MATCH (a:Node {{name: '{a}'}}), (b:Node {{name: '{b}'}}) CREATE (a)-[:TYPE]->(b)"));
    }
    let (got, _) = leiden_checked(&db, "", &[], &[], None, false, LEIDEN);
    assert_eq!(named_communities(&db, &got), groups(&["a b c d e f g x", "h i", "j k l m n"]));
    // The first level is the refined partition, finer than Louvain's first level (a b d g,
    // c e f x, h i j k l m n): refinement moves single nodes only, so the pairs c x and
    // e f join at the next level, and so do j k m and l n.
    let levels = leiden_rows(&db, "{includeIntermediateCommunities: true}");
    let first: BTreeMap<i64, i64> = levels.iter().map(|(n, (_, l))| (*n, l.as_ref().unwrap()[0])).collect();
    assert_eq!(named_communities(&db, &first), groups(&["a b d g", "c x", "e f", "h i", "j k m", "l n"]));
    assert!(levels.values().all(|(c, l)| l.as_ref().is_some_and(|l| l.len() >= 2 && l[l.len() - 1] == *c)));
}

/// Zachary's karate club: modularity above 0.41, equal to `algo.modularity` on the result
/// and to Leiden's own value, and at least Louvain's.
#[test]
fn leiden_of_the_karate_club() {
    let db = Database::in_memory();
    load_karate(&db);
    let (got, q) = leiden_checked(&db, "", &[], &[], None, false, LEIDEN);
    let groups = members(&got);
    rows(&db, "CALL algo.leiden() YIELD node, communityId SET node.community = communityId");
    let by_algo = total_modularity(&db, "{communityProperty: 'community'}");
    rows(&db, "CALL algo.louvain() YIELD node, communityId SET node.louvain = communityId");
    let louvain = total_modularity(&db, "{communityProperty: 'louvain'}");
    eprintln!("karate club: {} communities, modularity {q:.4} (Louvain {louvain:.4})", groups.len());
    assert!(q >= 0.41, "modularity {q}");
    assert!((by_algo - q).abs() < 1e-12, "algo.modularity {by_algo}, Leiden {q}");
    assert!(q >= louvain - 1e-12, "Leiden {q}, Louvain {louvain}");
    // Leiden's own value, from the kernels.
    let csr = db.csr().unwrap();
    let cpu = CpuKernels::new();
    let view = graphbuff::UndirectedGraph::build(&csr, &csr.type_ids(&[]), None, &cpu);
    let start: Vec<u32> = (0..view.node_count() as u32).collect();
    let own =
        graphbuff::leiden::leiden(&cpu, &view, &start, &graphbuff::LeidenSettings::default(), &|| Ok(())).unwrap();
    assert_eq!(own.modularity().to_bits(), q.to_bits());
    for seed in 0..30 {
        let (other, q) = leiden_checked(
            &db,
            &format!("{{randomSeed: {seed}}}"),
            &[],
            &[],
            None,
            false,
            LeidenRef { seed, ..LEIDEN },
        );
        assert!(q > 0.40, "seed {seed}: modularity {q}, {} communities", members(&other).len());
    }
    for (cfg, f) in [
        ("{maxIterations: 1}", (|s: &mut LouvainRef| s.max_iterations = 1) as fn(&mut LouvainRef)),
        ("{maxLevels: 1}", |s| s.max_levels = 1),
        ("{tolerance: 0.01}", |s| s.tolerance = 0.01),
        ("{gamma: 0.5}", |s| s.gamma = 0.5),
        ("{gamma: 2.0}", |s| s.gamma = 2.0),
    ] {
        let mut s = LEIDEN;
        f(&mut s.louvain);
        leiden_checked(&db, cfg, &[], &[], None, false, s);
    }
    let consecutive = leiden(&db, "{consecutiveIds: true}");
    let smallest: Vec<i64> = groups.keys().copied().collect();
    assert_eq!(consecutive, got.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect());
}

/// `randomSeed`, `theta`, `gamma`, weights, seeds, `maxLevels`,
/// `includeIntermediateCommunities`, `consecutiveIds`, `nodeLabels` and
/// `relationshipTypes` on small graphs.
#[test]
fn leiden_settings() {
    // The karate club with a distinct fractional weight on every relationship, so that no
    // two gains tie.
    let db = Database::in_memory();
    load_karate(&db);
    rows(&db, "MATCH ()-[r]->() SET r.weight = 1.0 + toFloat(id(r) * 37 % 101) / 97.0");
    let rels = weighted_edges(&db, "weight");
    let w = Some("weight");
    // The same seed, the same result; other seeds valid and connected.
    let one = leiden(&db, "{randomSeed: 5, theta: 1.0}");
    assert_eq!(one, leiden(&db, "{randomSeed: 5, theta: 1.0}"));
    let mut results = BTreeSet::new();
    for seed in 0..12 {
        let cfg = format!("{{relationshipWeightProperty: 'weight', randomSeed: {seed}, theta: 1.0}}");
        let (got, _) = leiden_checked(&db, &cfg, &[], &[], w, false, LeidenRef { theta: 1.0, seed, ..LEIDEN });
        assert!(all_connected(&got, &rels, &[], true));
        results.insert(named_ids(&got));
    }
    // Default: randomSeed 0, so repeated calls agree.
    assert_eq!(leiden(&db, ""), leiden(&db, "{randomSeed: 0}"));
    // theta: tiny, the refinement takes the largest gain and the seed does not matter;
    // large, merges are near uniform among the gains of at least 0 and the seeds' levels
    // differ (their last levels can agree).
    let all_levels = |theta: &str, seed: u64| {
        let cfg = format!(
            "{{relationshipWeightProperty: 'weight', theta: {theta}, randomSeed: {seed}, \
             includeIntermediateCommunities: true}}"
        );
        leiden_rows(&db, &cfg)
    };
    let tiny: BTreeSet<_> = (0..8).map(|seed| all_levels("1.0e-9", seed)).collect();
    assert_eq!(tiny.len(), 1);
    let large: BTreeSet<_> = (0..8).map(|seed| all_levels("1.0e6", seed)).collect();
    assert!(large.len() > 1, "theta 1e6: {} results", large.len());
    leiden_checked(
        &db,
        "{relationshipWeightProperty: 'weight', theta: 1.0e6, randomSeed: 2}",
        &[],
        &[],
        w,
        false,
        LeidenRef { theta: 1.0e6, seed: 2, ..LEIDEN },
    );
    // gamma: more communities as it grows.
    let count = |gamma: f64| members(&leiden(&db, &format!("{{gamma: {gamma:?}}}"))).len();
    let counts: Vec<usize> = [0.1, 0.5, 1.0, 2.0, 5.0, 100.0].map(count).to_vec();
    assert!(counts.is_sorted() && counts[0] < counts[2] && counts[5] == 34, "{counts:?}");
    // Weights change the result here.
    assert_ne!(leiden(&db, ""), leiden(&db, "{relationshipWeightProperty: 'weight'}"));

    // The small graph of `louvain_settings`.
    let db = Database::in_memory();
    rows(
        &db,
        "CREATE (a:P {name: 'a'}), (b:P {name: 'b'}), (c:P {name: 'c'}), \
         (d:P {name: 'd'}), (e:P {name: 'e'}), (f:P {name: 'f'}), \
         (x:P {name: 'x'}), (y:P {name: 'y'}), (g:P {name: 'g'}), (h:P {name: 'h'}), (i:Q {name: 'i'}), \
         (a)-[:T]->(b), (b)-[:T]->(c), (c)-[:T]->(a), (d)-[:T]->(e), (e)-[:T]->(f), (f)-[:T]->(d), \
         (x)-[:L]->(b), (x)-[:L {weight: 1}]->(c), (d)-[:L {weight: 0.5}]->(x), (x)-[:L {weight: 0.5}]->(e), \
         (f)-[:L {weight: 0.5}]->(x), (y)-[:L {weight: 0}]->(a), (i)-[:T]->(f)",
    );
    let ids = ids_by_name(&db);
    let checked = |cfg: &str, labels: &[&str], types: &[&str], weight: Option<&str>, seeded: bool| {
        named_communities(&db, &leiden_checked(&db, cfg, labels, types, weight, seeded, LEIDEN).0)
    };
    assert_eq!(checked("", &[], &[], None, false), groups(&["a b c y", "d e f i x", "g", "h"]));
    assert_eq!(
        checked("{relationshipWeightProperty: 'weight'}", &[], &[], w, false),
        groups(&["a b c x", "d e f i", "g", "h", "y"])
    );
    assert_eq!(
        checked("{relationshipTypes: 'T'}", &[], &["T"], None, false),
        groups(&["a b c", "d e f i", "g", "h", "x", "y"])
    );
    checked("{relationshipTypes: ['L'], relationshipWeightProperty: 'weight'}", &[], &["L"], w, false);
    let p = checked("{nodeLabels: 'P', relationshipWeightProperty: 'weight'}", &["P"], &[], w, false);
    assert_eq!(p, groups(&["a b c x", "d e f", "g", "h", "y"]));
    assert_eq!(leiden(&db, "{nodeLabels: ['Q'], consecutiveIds: true}"), BTreeMap::from([(ids["i"], 0)]));
    assert_eq!(leiden(&db, "{nodeLabels: ['Q', 'P']}"), leiden(&db, ""));
    // Seeds: local moving keeps everything but y in the community of seed 7, as for
    // Louvain; the refinement splits it into connected pairs, and g and h stay alone.
    rows(&db, "MATCH (n) WHERE n.name IN ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] SET n.seed = 7");
    rows(&db, "MATCH (n {name: 'y'}) SET n.seed = -7");
    let seeded = checked("{seedProperty: 'seed', relationshipWeightProperty: 'weight'}", &[], &[], w, true);
    assert_eq!(seeded, groups(&["a c", "b x", "d e", "f i", "g", "h", "y"]));
    assert_eq!(leiden(&db, "{seedProperty: 'missing'}"), leiden(&db, ""));

    // Levels: in a ring of 30 cliques of 5 the first level finds the cliques, later ones
    // join neighbouring ones; the last entry of the list is communityId.
    let db = ring_of_cliques(30, 5);
    let cliques = members(&int_property(&db, "clique")).into_values().collect::<Vec<_>>();
    let levels = leiden_rows(&db, "{includeIntermediateCommunities: true}");
    let level =
        |k: usize| -> BTreeMap<i64, i64> { levels.iter().map(|(n, (_, l))| (*n, l.as_ref().unwrap()[k])).collect() };
    let depth = levels.values().next().unwrap().1.as_ref().unwrap().len();
    assert!(depth >= 2, "{depth} levels");
    assert_eq!(members(&level(0)).into_values().collect::<Vec<_>>(), cliques);
    let last = level(depth - 1);
    assert!(levels.iter().all(|(n, (c, _))| last[n] == *c));
    let one = leiden_checked(
        &db,
        "{maxLevels: 1}",
        &[],
        &[],
        None,
        false,
        LeidenRef { louvain: LouvainRef { max_levels: 1, ..LOUVAIN }, ..LEIDEN },
    )
    .0;
    assert_eq!(one, level(0));
    assert_eq!(leiden(&db, "{maxLevels: 2}"), level(1));
    assert_eq!(leiden(&db, "{maxLevels: 1000}"), last);
    assert!(leiden_rows(&db, "{includeIntermediateCommunities: false}").values().all(|(_, l)| l.is_none()));
    let smallest: Vec<i64> = members(&last).into_keys().collect();
    let consecutive = leiden(&db, "{consecutiveIds: true}");
    assert_eq!(consecutive, last.iter().map(|(n, c)| (*n, smallest.binary_search(c).unwrap() as i64)).collect());
}

/// The communities of `community` as sorted lists of node ids.
fn named_ids(community: &BTreeMap<i64, i64>) -> Vec<Vec<i64>> {
    let mut out: Vec<Vec<i64>> = members(community).into_values().collect();
    out.sort();
    out
}

/// `algo.leiden` gives the same communities on any number of CPU threads, on a graph large
/// enough for its rows to be split over them.
#[test]
fn leiden_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0x1e1d_e400_9876_5432u64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..40_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..120_000 {
        let mut uniform = || splitmix64(&mut state) as usize % ids.len();
        let a = uniform();
        let b = match k % 20 {
            0 => a,
            1 | 2 => uniform(),
            _ => a / 50 * 50 + uniform() % 50,
        };
        let w = match k % 4 {
            0 => None,
            1 => Some(graphbuff::Value::Int((k % 7) as i64)),
            _ => Some(graphbuff::Value::Float((k % 13) as f64 / 3.0)),
        };
        let props: BTreeMap<String, graphbuff::Value> = w.map(|w| ("weight".to_string(), w)).into_iter().collect();
        let t = ["A", "B"][k % 2];
        g.create_relationship(ids[a], ids[b], t, props.clone()).unwrap();
        if k % 10 == 0 {
            g.create_relationship(ids[b], ids[a], t, props).unwrap();
        }
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let (nodes, _) = edges(&db);
    let rels = weighted_edges(&db, "weight");
    let none = BTreeMap::new();
    for (types, weighted, s, cfg) in [
        (vec![], false, LEIDEN, "{includeIntermediateCommunities: true}"),
        (
            vec![],
            true,
            LeidenRef { theta: 0.5, seed: 77, ..LEIDEN },
            "{relationshipWeightProperty: 'weight', theta: 0.5, randomSeed: 77, includeIntermediateCommunities: true}",
        ),
        (
            vec!["B"],
            true,
            LEIDEN,
            "{relationshipTypes: 'B', relationshipWeightProperty: 'weight', includeIntermediateCommunities: true}",
        ),
    ] {
        let (levels, _) = leiden_ref(&nodes, &rels, &types, weighted, &none, s);
        let last = levels.last().unwrap();
        assert!(all_connected(last, &rels, &types, weighted), "{cfg}");
        let want: LouvainRows =
            last.iter().map(|(n, c)| (*n, (*c, Some(levels.iter().map(|l| l[n]).collect())))).collect();
        let groups = members(last);
        let large = groups.values().filter(|m| m.len() > 20).count();
        let what = format!("{cfg}: {} levels, {} communities, {large} of more than 20", levels.len(), groups.len());
        assert!(levels.len() > 1 && large > 100, "{what}");
        for threads in [1, 2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(leiden_rows(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}

/// A planted partition of 100,000 nodes in 100 groups of 1,000: about 20 relationships a
/// node inside its group and 1 to other groups. Leiden finds the groups exactly.
#[test]
fn leiden_finds_a_planted_partition() {
    const NODES: usize = 100_000;
    const GROUP: usize = 1_000;
    let mut g = MemoryGraph::new();
    let mut state = 0x91a3_7c55_0d2e_4b19u64;
    g.begin().unwrap();
    let ids: Vec<NodeId> = (0..NODES).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..NODES * 21 / 2 {
        let a = splitmix64(&mut state) as usize % NODES;
        let b = if k % 21 == 0 {
            splitmix64(&mut state) as usize % NODES
        } else {
            a / GROUP * GROUP + splitmix64(&mut state) as usize % GROUP
        };
        g.create_relationship(ids[a], ids[b], "R", BTreeMap::new()).unwrap();
    }
    g.commit().unwrap();
    let db = Database::with_store(g);
    let started = std::time::Instant::now();
    let got = rows(&db, "CALL algo.leiden() YIELD node, communityId RETURN id(node), communityId");
    eprintln!("planted partition: {} nodes in {:?}", got.len(), started.elapsed());
    let mut found: BTreeMap<i64, BTreeSet<i64>> = BTreeMap::new();
    for r in &got {
        found.entry(int(&r[1])).or_default().insert(int(&r[0]) / GROUP as i64);
    }
    assert_eq!(got.len(), NODES);
    assert_eq!(found.len(), NODES / GROUP);
    assert!(found.values().all(|groups| groups.len() == 1), "a community spans groups");
}

// ---------------------------------------------------------------------------------------
// k-means
// ---------------------------------------------------------------------------------------

/// The settings of `algo.kmeans` that the reference takes.
#[derive(Clone, Copy, Debug)]
struct KMeansRef {
    k: usize,
    max_iterations: usize,
    delta: f64,
    restarts: usize,
    plus_plus: bool,
    cosine: bool,
    seed: u64,
}

const KMEANS: KMeansRef =
    KMeansRef { k: 10, max_iterations: 10, delta: 0.05, restarts: 1, plus_plus: false, cosine: false, seed: 0 };

/// Node id → `communityId`, `distanceFromCentroid` and `silhouette`.
type KMeansRows = BTreeMap<i64, (i64, f64, Option<f64>)>;

fn kmeans_rows<S: GraphStore>(db: &Database<S>, cfg: &str) -> KMeansRows {
    let q = format!(
        "CALL algo.kmeans({cfg}) YIELD node, communityId, distanceFromCentroid, silhouette \
         RETURN id(node), communityId, distanceFromCentroid, silhouette"
    );
    rows(db, &q)
        .iter()
        .map(|r| {
            let silhouette = if r[3] == ResultValue::Null { None } else { Some(float(&r[3])) };
            (int(&r[0]), (int(&r[1]), float(&r[2]), silhouette))
        })
        .collect()
}

/// A number of a list Cypher returns.
fn number(v: &ResultValue) -> f64 {
    match v {
        ResultValue::Int(i) => *i as f64,
        v => float(v),
    }
}

/// Node id → vector property `v`, in id order, of the nodes with one of `labels` (all if
/// empty).
fn node_vectors<S: GraphStore>(db: &Database<S>, labels: &[&str]) -> Vec<(i64, Vec<f64>)> {
    let filter = if labels.is_empty() {
        String::new()
    } else {
        let list: Vec<String> = labels.iter().map(|l| format!("'{l}'")).collect();
        format!("WHERE any(l IN labels(n) WHERE l IN [{}])", list.join(", "))
    };
    rows(db, &format!("MATCH (n) {filter} RETURN id(n), n.v ORDER BY id(n)"))
        .iter()
        .map(|r| match &r[1] {
            ResultValue::List(l) => (int(&r[0]), l.iter().map(number).collect()),
            v => panic!("{v:?}"),
        })
        .collect()
}

/// A vector as the procedure keeps it: rounded to f32, for cosine after scaling to unit
/// length in f64.
fn f32_row(v: &[f64], cosine: bool) -> Vec<f32> {
    let scale = if cosine { 1.0 / v.iter().map(|x| x * x).sum::<f64>().sqrt() } else { 1.0 };
    v.iter().map(|x| (x * scale) as f32).collect()
}

/// The f32 dot product of the kernels: four sums side by side, then the tail.
fn dot32_ref(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 4];
    let full = a.len() / 4 * 4;
    for i in 0..full {
        s[i % 4] += a[i] * b[i];
    }
    let tail: f32 = a[full..].iter().zip(&b[full..]).map(|(x, y)| x * y).sum();
    s[0] + s[1] + s[2] + s[3] + tail
}

/// k-means' distance: squared Euclidean in f64, or `2 - 2·dot` in f32 for cosine.
fn sq_ref(cosine: bool, c: &[f32], v: &[f32]) -> f64 {
    if cosine {
        f64::from(2.0f32 - 2.0 * dot32_ref(c, v)).max(0.0)
    } else {
        c.iter().zip(v).map(|(c, x)| (f64::from(*x) - f64::from(*c)).powi(2)).sum()
    }
}

/// The nearest centroid (the lowest on a tie) and the distance to it.
fn nearest_ref(cosine: bool, centroids: &[Vec<f32>], v: &[f32]) -> (usize, f64) {
    if cosine {
        let mut best = (0, f32::NEG_INFINITY);
        for (c, row) in centroids.iter().enumerate() {
            let s = dot32_ref(row, v);
            if s > best.1 {
                best = (c, s);
            }
        }
        (best.0, f64::from(2.0f32 - 2.0 * best.1).max(0.0))
    } else {
        let mut best = (0, f64::INFINITY);
        for (c, row) in centroids.iter().enumerate() {
            let s = sq_ref(false, row, v);
            if s < best.1 {
                best = (c, s);
            }
        }
        best
    }
}

/// The reported distance: Euclidean, or `1 - cos` in f64.
fn distance_ref(cosine: bool, a: &[f32], b: &[f32]) -> f64 {
    if cosine {
        (1.0 - a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>()).clamp(0.0, 2.0)
    } else {
        a.iter().zip(b).map(|(x, y)| (f64::from(*y) - f64::from(*x)).powi(2)).sum::<f64>().sqrt()
    }
}

/// The first centroids: `k` distinct vectors by a partial Fisher–Yates shuffle, or
/// k-means++ (each next one drawn with odds its distance to the nearest so far).
fn seed_ref(v: &[Vec<f32>], s: KMeansRef, state: &mut u64) -> Vec<Vec<f32>> {
    let n = v.len();
    let k = s.k.min(n);
    let below = |state: &mut u64, m: usize| (splitmix64(state) % m as u64) as usize;
    if !s.plus_plus {
        let mut order: Vec<usize> = (0..n).collect();
        return (0..k)
            .map(|i| {
                let j = i + below(state, n - i);
                order.swap(i, j);
                v[order[i]].clone()
            })
            .collect();
    }
    let mut c = vec![v[below(state, n)].clone()];
    let mut far = vec![f64::INFINITY; n];
    for picked in 1..=k {
        let last = c[picked - 1].clone();
        for (f, x) in far.iter_mut().zip(v) {
            *f = f.min(sq_ref(s.cosine, &last, x));
        }
        if picked == k {
            break;
        }
        let total: f64 = far.iter().sum();
        if total <= 0.0 {
            break;
        }
        let mut at = uniform_ref(state) * total;
        let i = far
            .iter()
            .position(|f| {
                at -= f;
                at < 0.0
            })
            .unwrap_or(n - 1);
        c.push(v[i].clone());
    }
    c
}

/// Lloyd's iterations from `c`: per vector its centroid, and the centroids. An empty
/// centroid takes the vector farthest from its centroid (the lowest on a tie, each at most
/// once, none at distance 0).
fn lloyd_ref(v: &[Vec<f32>], mut c: Vec<Vec<f32>>, s: KMeansRef) -> (Vec<usize>, Vec<Vec<f32>>) {
    let (n, d) = (v.len(), v[0].len());
    let mut of: Vec<usize> = Vec::new();
    for it in 0..s.max_iterations {
        let (now, dist): (Vec<usize>, Vec<f64>) = v.iter().map(|x| nearest_ref(s.cosine, &c, x)).unzip();
        let changed = if it == 0 { n } else { now.iter().zip(&of).filter(|(a, b)| a != b).count() };
        of = now;
        let k = c.len();
        let mut sums = vec![vec![0f64; d]; k];
        let mut sizes = vec![0usize; k];
        for (x, &cl) in v.iter().zip(&of) {
            sizes[cl] += 1;
            for (sum, y) in sums[cl].iter_mut().zip(x) {
                *sum += f64::from(*y);
            }
        }
        let mut empty = Vec::new();
        for cl in 0..k {
            if sizes[cl] == 0 {
                empty.push(cl);
            } else if s.cosine {
                let row: Vec<f32> = sums[cl].iter().map(|x| *x as f32).collect();
                let norm = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                if norm != 0.0 {
                    c[cl] = row.iter().map(|x| (f64::from(*x) / norm) as f32).collect();
                }
            } else {
                c[cl] = sums[cl].iter().map(|x| (x / sizes[cl] as f64) as f32).collect();
            }
        }
        let mut taken = vec![false; n];
        for cl in empty {
            let mut best: Option<(usize, f64)> = None;
            for i in 0..n {
                if !taken[i] && dist[i] > 0.0 && best.is_none_or(|(_, b)| dist[i] > b) {
                    best = Some((i, dist[i]));
                }
            }
            if let Some((i, _)) = best {
                taken[i] = true;
                c[cl] = v[i].clone();
            }
        }
        if changed as f64 / n as f64 <= s.delta {
            break;
        }
    }
    (of, c)
}

/// `algo.kmeans` over `vectors` (node id order): node id → community (smallest node id),
/// distance to its centroid. The restart of smallest total distance wins, the first on a
/// tie; restarts draw on from the same generator.
fn kmeans_ref(vectors: &[(i64, Vec<f64>)], s: KMeansRef, seeds: Option<&[Vec<f64>]>) -> BTreeMap<i64, (i64, f64)> {
    if vectors.is_empty() {
        return BTreeMap::new();
    }
    let v: Vec<Vec<f32>> = vectors.iter().map(|(_, x)| f32_row(x, s.cosine)).collect();
    let mut state = s.seed;
    let mut best: Option<(f64, Vec<usize>, Vec<f64>)> = None;
    for _ in 0..s.restarts {
        let start = match seeds {
            Some(seeds) => seeds.iter().map(|x| f32_row(x, s.cosine)).collect(),
            None => seed_ref(&v, s, &mut state),
        };
        let (of, c) = lloyd_ref(&v, start, s);
        let dist: Vec<f64> = v.iter().zip(&of).map(|(x, &cl)| distance_ref(s.cosine, &c[cl], x)).collect();
        let total: f64 = dist.iter().sum();
        if best.as_ref().is_none_or(|b| total < b.0) {
            best = Some((total, of, dist));
        }
    }
    let (_, of, dist) = best.unwrap();
    let mut smallest: BTreeMap<usize, i64> = BTreeMap::new();
    for ((id, _), &cl) in vectors.iter().zip(&of) {
        smallest.entry(cl).or_insert(*id);
    }
    vectors.iter().zip(of.iter().zip(dist)).map(|((id, _), (&cl, d))| (*id, (smallest[&cl], d))).collect()
}

/// The exact silhouette of each node under `community` (node id → community), over the
/// vectors of `vectors`: `(b - a) / max(a, b)`, 0 when alone in its community.
fn silhouette_ref(vectors: &[(i64, Vec<f64>)], community: &BTreeMap<i64, i64>, cosine: bool) -> BTreeMap<i64, f64> {
    let v: Vec<Vec<f32>> = vectors.iter().map(|(_, x)| f32_row(x, cosine)).collect();
    let of: Vec<i64> = vectors.iter().map(|(id, _)| community[id]).collect();
    let mut sizes: BTreeMap<i64, usize> = BTreeMap::new();
    for c in &of {
        *sizes.entry(*c).or_default() += 1;
    }
    let mut out = BTreeMap::new();
    for i in 0..v.len() {
        let mut sums: BTreeMap<i64, f64> = sizes.keys().map(|c| (*c, 0.0)).collect();
        for j in 0..v.len() {
            if j != i {
                *sums.get_mut(&of[j]).unwrap() += distance_ref(cosine, &v[i], &v[j]);
            }
        }
        let own = of[i];
        let s = if sizes[&own] < 2 {
            0.0
        } else {
            let a = sums[&own] / (sizes[&own] - 1) as f64;
            match sums.iter().filter(|(c, _)| **c != own).map(|(c, s)| s / sizes[c] as f64).reduce(f64::min) {
                Some(b) if a.max(b) > 0.0 => (b - a) / a.max(b),
                _ => 0.0,
            }
        };
        out.insert(vectors[i].0, s);
    }
    out
}

/// `algo.kmeans({nodeProperty: 'v', cfg})`, checked against the reference node by node
/// (distances bit for bit), with the silhouettes too when `computeSilhouette` is set.
fn kmeans_checked<S: GraphStore>(
    db: &Database<S>,
    cfg: &str,
    labels: &[&str],
    s: KMeansRef,
    seeds: Option<&[Vec<f64>]>,
) -> BTreeMap<i64, i64> {
    let call = if cfg.is_empty() { "{nodeProperty: 'v'}".to_string() } else { format!("{{nodeProperty: 'v', {cfg}}}") };
    let got = kmeans_rows(db, &call);
    let vectors = node_vectors(db, labels);
    let want = kmeans_ref(&vectors, s, seeds);
    assert_eq!(got.len(), want.len(), "{cfg}");
    for (n, (c, d, _)) in &got {
        let (wc, wd) = want[n];
        assert!(*c == wc && d.to_bits() == wd.to_bits(), "{cfg}: node {n} is ({c}, {d}), expected ({wc}, {wd})");
    }
    let community: BTreeMap<i64, i64> = got.iter().map(|(n, (c, _, _))| (*n, *c)).collect();
    if cfg.contains("computeSilhouette: true") {
        let want = silhouette_ref(&vectors, &community, s.cosine);
        for (n, (_, _, sil)) in &got {
            let sil = sil.unwrap_or_else(|| panic!("{cfg}: node {n} has no silhouette"));
            assert!(sil.to_bits() == want[n].to_bits(), "{cfg}: node {n} silhouette {sil}, expected {}", want[n]);
        }
    } else {
        assert!(got.values().all(|(_, _, s)| s.is_none()), "{cfg}: silhouettes");
    }
    community
}

/// A normal draw (Box–Muller) from SplitMix64.
fn normal_ref(state: &mut u64) -> f64 {
    let u1 = 1.0 - uniform_ref(state);
    let u2 = uniform_ref(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// A database with a node `:P {v, group}` per vector of `points` (vector, group), in that
/// order; nodes whose index is a multiple of 3 are also `:X`.
fn vector_db(points: &[(Vec<f64>, i64)]) -> Database<MemoryGraph> {
    let mut g = MemoryGraph::new();
    g.begin().unwrap();
    for (i, (v, group)) in points.iter().enumerate() {
        let list = graphbuff::Value::list(v.iter().map(|x| graphbuff::Value::Float(*x)).collect());
        let props = BTreeMap::from([("v".to_string(), list), ("group".to_string(), graphbuff::Value::Int(*group))]);
        let labels: Vec<String> = if i % 3 == 0 { vec!["P".into(), "X".into()] } else { vec!["P".into()] };
        g.create_node(&labels, props).unwrap();
    }
    g.commit().unwrap();
    Database::with_store(g)
}

/// `per` points of `d` dimensions around each of `groups` random centres in [-spread,
/// spread], normal with standard deviation `sd`; interleaved (point `i` in group `i %
/// groups`).
fn gaussian_points(groups: usize, per: usize, d: usize, spread: f64, sd: f64, seed: u64) -> Vec<(Vec<f64>, i64)> {
    let mut state = seed;
    let centres: Vec<Vec<f64>> =
        (0..groups).map(|_| (0..d).map(|_| (uniform_ref(&mut state) * 2.0 - 1.0) * spread).collect()).collect();
    (0..groups * per)
        .map(|i| {
            let g = i % groups;
            (centres[g].iter().map(|c| c + sd * normal_ref(&mut state)).collect(), g as i64)
        })
        .collect()
}

/// Well-separated Gaussian blobs with k equal to their number: every blob is one community.
#[test]
fn kmeans_recovers_gaussian_blobs() {
    // Five blobs on the axes (distinct directions too), 40 points each, sd 0.5 at
    // distance 10.
    let centres = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [-10.0, 0.0, 0.0], [0.0, -10.0, 0.0]];
    let mut state = 0xB10B_5EEDu64;
    let points: Vec<(Vec<f64>, i64)> = (0..200)
        .map(|i| (centres[i % 5].iter().map(|c| c + 0.5 * normal_ref(&mut state)).collect(), (i % 5) as i64))
        .collect();
    let db = vector_db(&points);
    let groups = members(&int_property(&db, "group"));
    for (cfg, s) in [
        ("k: 5, initialSampler: 'kmeans++'", KMeansRef { k: 5, plus_plus: true, ..KMEANS }),
        ("k: 5, numberOfRestarts: 10", KMeansRef { k: 5, restarts: 10, ..KMEANS }),
        (
            "k: 5, similarity: 'COSINE', initialSampler: 'kmeans++'",
            KMeansRef { k: 5, plus_plus: true, cosine: true, ..KMEANS },
        ),
        (
            "k: 5, initialSampler: 'kmeans++', randomSeed: 99, computeSilhouette: true",
            KMeansRef { k: 5, plus_plus: true, seed: 99, ..KMEANS },
        ),
    ] {
        let got = kmeans_checked(&db, cfg, &[], s, None);
        assert_eq!(members(&got), groups, "{cfg}");
    }
    // Silhouettes near 1 for blobs this far apart.
    let rows = kmeans_rows(&db, "{nodeProperty: 'v', k: 5, initialSampler: 'kmeans++', computeSilhouette: true}");
    assert!(rows.values().all(|(_, _, s)| s.unwrap() > 0.8));
    // Eight blobs in 16 dimensions, 400 nodes.
    let db = vector_db(&gaussian_points(8, 50, 16, 20.0, 0.3, 0x5EED));
    let got = kmeans_checked(&db, "k: 8, initialSampler: 'kmeans++'", &[], KMeansRef { k: 8, plus_plus: true, ..KMEANS }, None);
    assert_eq!(members(&got), members(&int_property(&db, "group")));
}

/// The procedure against the reference on overlapping groups, setting by setting.
#[test]
fn kmeans_matches_a_reference() {
    let db = vector_db(&gaussian_points(7, 37, 5, 4.0, 1.5, 0x0C1A));
    let n = 7 * 37;
    let k = |k: usize| KMeansRef { k, ..KMEANS };
    let cases: Vec<(String, KMeansRef)> = vec![
        (String::new(), KMEANS),
        ("initialSampler: 'kmeans++'".into(), KMeansRef { plus_plus: true, ..KMEANS }),
        ("initialSampler: 'uniform', similarity: 'euclidean'".into(), KMEANS),
        ("similarity: 'COSINE'".into(), KMeansRef { cosine: true, ..KMEANS }),
        (
            "similarity: 'cosine', initialSampler: 'KMEANS++', k: 4".into(),
            KMeansRef { k: 4, plus_plus: true, cosine: true, ..KMEANS },
        ),
        ("maxIterations: 1".into(), KMeansRef { max_iterations: 1, ..KMEANS }),
        ("maxIterations: 2, k: 3".into(), KMeansRef { max_iterations: 2, k: 3, ..KMEANS }),
        ("deltaThreshold: 0.0, maxIterations: 100".into(), KMeansRef { delta: 0.0, max_iterations: 100, ..KMEANS }),
        ("deltaThreshold: 0.3".into(), KMeansRef { delta: 0.3, ..KMEANS }),
        ("deltaThreshold: 1".into(), KMeansRef { delta: 1.0, ..KMEANS }),
        ("numberOfRestarts: 5".into(), KMeansRef { restarts: 5, ..KMEANS }),
        (
            "numberOfRestarts: 3, initialSampler: 'kmeans++', similarity: 'COSINE', k: 6".into(),
            KMeansRef { restarts: 3, plus_plus: true, cosine: true, k: 6, ..KMEANS },
        ),
        ("randomSeed: 12345".into(), KMeansRef { seed: 12345, ..KMEANS }),
        ("randomSeed: 9223372036854775807".into(), KMeansRef { seed: i64::MAX as u64, ..KMEANS }),
        ("k: 1".into(), k(1)),
        (format!("k: {n}"), k(n)),
        ("k: 1000".into(), k(1000)),
        ("k: 1000, initialSampler: 'kmeans++'".into(), KMeansRef { k: 1000, plus_plus: true, ..KMEANS }),
        ("computeSilhouette: true, k: 7".into(), k(7)),
        ("computeSilhouette: true, k: 7, similarity: 'COSINE'".into(), KMeansRef { k: 7, cosine: true, ..KMEANS }),
        ("computeSilhouette: false".into(), KMEANS),
    ];
    for (cfg, s) in &cases {
        let got = kmeans_checked(&db, cfg, &[], *s, None);
        let count = members(&got).len();
        if s.k <= n && s.max_iterations > 0 {
            assert!(count <= s.k, "{cfg}: {count} communities");
        }
    }
    // k = 1: one community, its id the smallest node id; k >= n: every node alone, at
    // distance 0, the same for any k from n up.
    let one = kmeans_rows(&db, "{nodeProperty: 'v', k: 1}");
    let smallest = *one.keys().next().unwrap();
    assert!(one.values().all(|(c, _, _)| *c == smallest));
    let all = kmeans_rows(&db, &format!("{{nodeProperty: 'v', k: {n}}}"));
    assert!(all.iter().all(|(node, (c, d, _))| c == node && *d == 0.0));
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v', k: 100000}"), all);
    // Restarts keep the best run: the first of them is the single run.
    let total = |cfg: &str| kmeans_rows(&db, cfg).values().map(|(_, d, _)| d).sum::<f64>();
    let single = total("{nodeProperty: 'v', k: 7}");
    let best = total("{nodeProperty: 'v', k: 7, numberOfRestarts: 8}");
    assert!(best <= single, "{best} > {single}");
    let runs: Vec<f64> = (1..=8).map(|r| total(&format!("{{nodeProperty: 'v', k: 7, numberOfRestarts: {r}}}"))).collect();
    assert!(runs.windows(2).all(|w| w[1] <= w[0]) && runs[7] < runs[0], "{runs:?}");
    // deltaThreshold 1 stops after the first iteration, as maxIterations 1 does.
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v', deltaThreshold: 1.0}"), kmeans_rows(&db, "{nodeProperty: 'v', maxIterations: 1}"));
    // The same call, the same result; another seed, another one here.
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v'}"), kmeans_rows(&db, "{nodeProperty: 'v', randomSeed: 0}"));
    assert_ne!(kmeans_rows(&db, "{nodeProperty: 'v'}"), kmeans_rows(&db, "{nodeProperty: 'v', randomSeed: 1}"));
    // nodeLabels: only the nodes with the label are clustered.
    for (cfg, s) in [
        ("nodeLabels: 'X'", KMEANS),
        ("nodeLabels: ['X'], k: 3, similarity: 'COSINE', computeSilhouette: true", KMeansRef { k: 3, cosine: true, ..KMEANS }),
    ] {
        let got = kmeans_checked(&db, cfg, &["X"], s, None);
        assert_eq!(got.len(), n.div_ceil(3), "{cfg}");
    }
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v', nodeLabels: ['P', 'X']}"), kmeans_rows(&db, "{nodeProperty: 'v'}"));
    assert!(kmeans_rows(&db, "{nodeProperty: 'v', nodeLabels: 'Missing'}").is_empty());
    // consecutiveIds: 0, 1, 2, … in the order of the smallest node ids.
    for cfg in ["{nodeProperty: 'v'}", "{nodeProperty: 'v', nodeLabels: 'X', k: 4}"] {
        let plain = kmeans_rows(&db, cfg);
        let smallest: Vec<i64> = members(&plain.iter().map(|(n, (c, _, _))| (*n, *c)).collect()).into_keys().collect();
        let consecutive = kmeans_rows(&db, &cfg.replace('}', ", consecutiveIds: true}"));
        for (n, (c, d, s)) in &plain {
            assert_eq!(consecutive[n], (smallest.binary_search(c).unwrap() as i64, *d, *s), "{cfg}");
        }
    }
}

/// Given centroids give a known result, and the reference's.
#[test]
fn kmeans_seed_centroids() {
    let db = vector_db(&[0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0].map(|x| (vec![x], 0)));
    let ids: Vec<i64> = node_vectors(&db, &[]).iter().map(|(id, _)| *id).collect();
    // 0, 1, 2 nearest 0; 10, 11, 12 nearest 5; 20, 21 nearest 20. Then the centroids move to
    // 1, 11 and 20.5, and nothing changes.
    let seeds = vec![vec![0.0], vec![5.0], vec![20.0]];
    let cfg = "k: 3, seedCentroids: [[0], [5.0], [20]]";
    let got = kmeans_checked(&db, cfg, &[], KMeansRef { k: 3, ..KMEANS }, Some(&seeds));
    let want: BTreeMap<i64, i64> = ids.iter().enumerate().map(|(i, id)| (*id, ids[[0, 0, 0, 3, 3, 3, 6, 6][i]])).collect();
    assert_eq!(got, want);
    let distances: Vec<f64> = kmeans_rows(&db, &format!("{{nodeProperty: 'v', {cfg}}}")).values().map(|r| r.1).collect();
    assert_eq!(distances, [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5]);
    let stats = rows(&db, &format!("CALL algo.kmeans.stats({{nodeProperty: 'v', {cfg}}}) YIELD centroids RETURN centroids"));
    let f = |x: f64| ResultValue::List(vec![ResultValue::Float(x)]);
    assert_eq!(stats[0][0], ResultValue::List(vec![f(1.0), f(11.0), f(20.5)]));
    // Other seeds: 0 and 1 apart, everything else with 2; then 2 moves to 12.67 and takes
    // nothing back, so 2 stays with 1.
    let seeds = vec![vec![0.0], vec![1.0], vec![2.0]];
    let got = kmeans_checked(&db, "k: 3, seedCentroids: [[0], [1], [2]], maxIterations: 20", &[], KMeansRef { k: 3, max_iterations: 20, ..KMEANS }, Some(&seeds));
    assert_eq!(members(&got).len(), 3);
    // More seeds than nodes: the extra centroids stay empty.
    let seeds: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64 * 3.0]).collect();
    let list: Vec<String> = seeds.iter().map(|s| format!("[{:?}]", s[0])).collect();
    let cfg = format!("k: 10, seedCentroids: [{}]", list.join(", "));
    kmeans_checked(&db, &cfg, &[], KMeansRef { k: 10, ..KMEANS }, Some(&seeds));
    // COSINE: the seeds are scaled to unit length too.
    let db = vector_db(&[[1.0, 0.1], [2.0, 0.0], [0.1, 1.0], [0.0, 3.0], [-1.0, -1.0]].map(|v| (v.to_vec(), 0)));
    let seeds = vec![vec![5.0, 0.0], vec![0.0, 0.5]];
    let got = kmeans_checked(&db, "k: 2, similarity: 'COSINE', seedCentroids: [[5, 0], [0, 0.5]]", &[], KMeansRef { k: 2, cosine: true, ..KMEANS }, Some(&seeds));
    assert_eq!(members(&got).len(), 2);
}

/// Cosine groups by direction, Euclidean by position: they differ on vectors of the same
/// directions and different lengths.
#[test]
fn kmeans_cosine_and_euclidean_differ() {
    // a, c, e point along x; b, d, f along y; a and b are short.
    let points = [[1.0, 0.0], [0.0, 1.0], [100.0, 0.0], [0.0, 100.0], [100.0, 1.0], [1.0, 100.0]];
    let db = vector_db(&points.map(|v| (v.to_vec(), 0)));
    let ids: Vec<i64> = node_vectors(&db, &[]).iter().map(|(id, _)| *id).collect();
    let by_direction = vec![vec![ids[0], ids[2], ids[4]], vec![ids[1], ids[3], ids[5]]];
    let groups = |c: &BTreeMap<i64, i64>| members(c).into_values().collect::<Vec<_>>();
    for seed in 0..5 {
        let cosine = kmeans_checked(
            &db,
            &format!("k: 2, similarity: 'COSINE', numberOfRestarts: 4, randomSeed: {seed}"),
            &[],
            KMeansRef { k: 2, cosine: true, restarts: 4, seed, ..KMEANS },
            None,
        );
        assert_eq!(groups(&cosine), by_direction, "seed {seed}");
        let euclidean = kmeans_checked(
            &db,
            &format!("k: 2, numberOfRestarts: 4, randomSeed: {seed}"),
            &[],
            KMeansRef { k: 2, restarts: 4, seed, ..KMEANS },
            None,
        );
        assert_ne!(groups(&euclidean), by_direction, "seed {seed}");
    }
    // Lengths do not matter to cosine: scaled vectors, the same clusters and distances.
    let rows = kmeans_rows(&db, "{nodeProperty: 'v', k: 2, similarity: 'COSINE'}");
    rows_of(&db, "MATCH (n) SET n.v = [x IN n.v | x * 7.5]");
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v', k: 2, similarity: 'COSINE'}").len(), rows.len());
    let scaled = kmeans_rows(&db, "{nodeProperty: 'v', k: 2, similarity: 'COSINE'}");
    for (n, (c, d, _)) in &rows {
        assert_eq!(scaled[n].0, *c);
        assert!((scaled[n].1 - d).abs() < 1e-6);
    }
}

fn rows_of<S: GraphStore>(db: &Database<S>, q: &str) {
    rows(db, q);
}

/// With a vector index that covers the label and property (same similarity), vectors come
/// from it: the results are those of the property values.
#[test]
fn kmeans_reads_vector_indexes() {
    let mut points = gaussian_points(5, 30, 4, 3.0, 1.0, 0x1DE);
    // Integers, and numbers that f32 rounds.
    points[3].0 = vec![1.0, 2.0, 3.0, 4.0];
    points[7].0 = vec![0.1, 1.0 / 3.0, 1e-9, 123456.789];
    let db = vector_db(&points);
    rows(&db, "MATCH (n:P) WHERE n.group = 4 SET n.v = [x IN n.v | toInteger(x * 10)]");
    let configs = [
        "{nodeProperty: 'v', k: 5}",
        "{nodeProperty: 'v', k: 5, initialSampler: 'kmeans++', computeSilhouette: true}",
        "{nodeProperty: 'v', k: 4, similarity: 'COSINE'}",
        "{nodeProperty: 'v', k: 3, similarity: 'COSINE', nodeLabels: 'X', initialSampler: 'kmeans++'}",
        "{nodeProperty: 'v', nodeLabels: 'P', k: 6, numberOfRestarts: 3}",
    ];
    let all = |db: &Database<MemoryGraph>| configs.iter().map(|c| kmeans_rows(db, c)).collect::<Vec<_>>();
    let without = all(&db);
    // The reference reads the property values.
    kmeans_checked(&db, "k: 5", &[], KMeansRef { k: 5, ..KMEANS }, None);
    for index in [
        "CREATE VECTOR INDEX e FOR (n:P) ON n.v OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'euclidean'}}",
        "CREATE VECTOR INDEX c FOR (n:P) ON n.v OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'cosine'}}",
        "CREATE VECTOR INDEX x FOR (n:X) ON n.v \
         OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'cosine', `vector.hnsw.enabled`: true}}",
        "CREATE VECTOR INDEX h FOR (n:P) ON n.v \
         OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'euclidean', `vector.hnsw.enabled`: true}}",
    ] {
        rows(&db, index);
        assert!(all(&db) == without, "{index}");
        // After a change, the index follows.
        rows(&db, "MATCH (n:P) WHERE n.group = 2 SET n.v = [x IN n.v | x + 2.5]");
        let changed = all(&db);
        assert!(changed != without);
        let name = index.split(' ').nth(3).unwrap();
        rows(&db, &format!("DROP INDEX {name}"));
        assert!(all(&db) == changed, "{index}");
        rows(&db, "MATCH (n:P) WHERE n.group = 2 SET n.v = [x IN n.v | x - 2.5]");
        assert!(all(&db) == without, "{index}");
    }
    rows(&db, "MATCH (n:P) WHERE n.group = 2 SET n.v = [x IN n.v | x + 2.5]");
    let changed = all(&db);
    // Inside a transaction, vectors come from the properties as it sees them.
    rows(&db, "CREATE VECTOR INDEX e FOR (n:P) ON n.v OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'euclidean'}}");
    let mut tx = db.begin().unwrap();
    for (cfg, want) in configs.iter().zip(&changed) {
        let q = format!(
            "CALL algo.kmeans({cfg}) YIELD node, communityId, distanceFromCentroid, silhouette \
             RETURN id(node), communityId, distanceFromCentroid, silhouette"
        );
        let got: KMeansRows = tx
            .execute(&q)
            .unwrap()
            .rows
            .iter()
            .map(|r| {
                let s = if r[3] == ResultValue::Null { None } else { Some(float(&r[3])) };
                (int(&r[0]), (int(&r[1]), float(&r[2]), s))
            })
            .collect();
        assert!(got == *want, "{cfg} in a transaction");
    }
    tx.rollback();
    // Nodes the index leaves out (another dimension, a value out of f32's range) fail as
    // without it.
    let errors = |db: &Database<MemoryGraph>| {
        ["{nodeProperty: 'v'}", "{nodeProperty: 'v', similarity: 'COSINE'}"].map(|c| match db.execute(&format!("CALL algo.kmeans({c})")) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{c} should fail"),
        })
    };
    for change in ["MATCH (n:P) WHERE n.group = 1 WITH n LIMIT 1 SET n.v = [1, 2, 3]", "MATCH (n:P) WHERE n.group = 1 WITH n SKIP 1 LIMIT 1 SET n.v = [1, 2, 3, 1.0e300]"] {
        let in_tx: Vec<String> = ["{nodeProperty: 'v'}", "{nodeProperty: 'v', similarity: 'COSINE'}"]
            .iter()
            .map(|c| {
                let mut tx = db.begin().unwrap();
                tx.execute(change).unwrap();
                let e = tx.execute(&format!("CALL algo.kmeans({c})")).unwrap_err().to_string();
                tx.rollback();
                e
            })
            .collect();
        rows(&db, change);
        let indexed = errors(&db);
        rows(&db, "DROP INDEX e");
        assert_eq!(indexed, errors(&db), "{change}");
        assert_eq!(in_tx, indexed, "{change}");
        rows(&db, "CREATE VECTOR INDEX e FOR (n:P) ON n.v OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'euclidean'}}");
    }
}

/// Duplicate vectors, a single node, nodes without vectors in scope, and no nodes.
#[test]
fn kmeans_edge_cases() {
    // Ten nodes, two distinct vectors: at most two communities, whatever k.
    let points: Vec<(Vec<f64>, i64)> = (0..10).map(|i| (vec![(i % 2) as f64 * 4.0, 1.0], (i % 2) as i64)).collect();
    let db = vector_db(&points);
    for (cfg, s) in [
        ("k: 5", KMeansRef { k: 5, ..KMEANS }),
        ("k: 5, initialSampler: 'kmeans++'", KMeansRef { k: 5, plus_plus: true, ..KMEANS }),
        ("k: 10, computeSilhouette: true", KMeansRef { k: 10, ..KMEANS }),
        ("k: 2, similarity: 'COSINE', computeSilhouette: true", KMeansRef { k: 2, cosine: true, ..KMEANS }),
        ("k: 1, computeSilhouette: true", KMeansRef { k: 1, ..KMEANS }),
    ] {
        let got = kmeans_checked(&db, cfg, &[], s, None);
        let count = members(&got).len();
        assert!(count <= 2 && (s.k == 1 || count == 2), "{cfg}: {count}");
    }
    // Duplicates are at distance 0, with silhouette 1 when the clusters are pure, 0 with one
    // cluster.
    let r = kmeans_rows(&db, "{nodeProperty: 'v', k: 2, computeSilhouette: true}");
    assert!(r.values().all(|(_, d, s)| *d == 0.0 && *s == Some(1.0)), "{r:?}");
    let r = kmeans_rows(&db, "{nodeProperty: 'v', k: 1, computeSilhouette: true}");
    assert!(r.values().all(|(_, _, s)| *s == Some(0.0)), "{r:?}");
    // One node.
    let db = vector_db(&[(vec![3.0, 4.0], 0)]);
    for cfg in ["{nodeProperty: 'v'}", "{nodeProperty: 'v', k: 1, computeSilhouette: true, similarity: 'COSINE'}"] {
        let r = kmeans_rows(&db, cfg);
        assert_eq!(r.len(), 1);
        let (node, (c, d, _)) = r.into_iter().next().unwrap();
        assert_eq!((c, d), (node, 0.0), "{cfg}");
    }
    // No nodes in scope: no rows, and the stats of nothing.
    let db = Database::in_memory();
    assert!(kmeans_rows(&db, "{nodeProperty: 'v'}").is_empty());
    let stats = db.execute("CALL algo.kmeans.stats({nodeProperty: 'v', computeSilhouette: true})").unwrap();
    assert_eq!(stats.rows[0][1..4], [ResultValue::List(Vec::new()), ResultValue::Null, ResultValue::Null]);
    // Nodes outside nodeLabels need no vector.
    rows(&db, "CREATE (:A {v: [1, 2]}), (:A {v: [2, 2]}), (:B), (:B {v: 'text'})");
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v', nodeLabels: 'A', k: 2}").len(), 2);
}

#[test]
fn kmeans_errors() {
    let db = Database::in_memory();
    rows(&db, "CREATE (:A {v: [1, 2]}), (:A {v: [2.5, 2]})");
    let err = |cfg: &str| match db.execute(&format!("CALL algo.kmeans({cfg})")) {
        Err(e) => e,
        Ok(r) => panic!("{cfg} should fail: {:?}", r.rows),
    };
    let message = |cfg: &str| err(cfg).to_string();
    let a = |i: usize| int(&rows(&db, "MATCH (n:A) RETURN id(n) ORDER BY id(n)")[i][0]);
    // Settings.
    for (cfg, want) in [
        ("{}", "`nodeProperty` is required"),
        ("{nodeProperty: 1}", "`nodeProperty` must be a string, not INTEGER"),
        ("{nodeProperty: 'v', k: 0}", "`k` must be at least 1, not 0"),
        ("{nodeProperty: 'v', k: 1.5}", "`k` must be an integer, not FLOAT"),
        ("{nodeProperty: 'v', maxIterations: 0}", "`maxIterations` must be at least 1, not 0"),
        ("{nodeProperty: 'v', deltaThreshold: -0.1}", "`deltaThreshold` must be from 0 to 1, not -0.1"),
        ("{nodeProperty: 'v', deltaThreshold: 1.5}", "`deltaThreshold` must be from 0 to 1, not 1.5"),
        ("{nodeProperty: 'v', numberOfRestarts: 0}", "`numberOfRestarts` must be at least 1, not 0"),
        ("{nodeProperty: 'v', randomSeed: -1}", "`randomSeed` must be at least 0, not -1"),
        ("{nodeProperty: 'v', initialSampler: 'random'}", "`initialSampler` must be 'uniform' or 'kmeans++', not 'random'"),
        ("{nodeProperty: 'v', similarity: 'MANHATTAN'}", "`similarity` must be 'EUCLIDEAN' or 'COSINE', not 'MANHATTAN'"),
        ("{nodeProperty: 'v', computeSilhouette: 'yes'}", "`computeSilhouette` must be a boolean, not STRING"),
        ("{nodeProperty: 'v', seedCentroids: [[1, 2]], k: 2}", "`seedCentroids` must hold k = 2 lists, not 1"),
        ("{nodeProperty: 'v', seedCentroids: [[1, 2]], k: 1, numberOfRestarts: 2}", "`seedCentroids` cannot be combined with `numberOfRestarts` above 1"),
        ("{nodeProperty: 'v', seedCentroids: [[1, 2]], k: 1, initialSampler: 'uniform'}", "`seedCentroids` cannot be combined with `initialSampler`"),
        ("{nodeProperty: 'v', seedCentroids: [3], k: 1}", "`seedCentroids` entry 0 is INTEGER, not a list of numbers"),
        ("{nodeProperty: 'v', seedCentroids: [[1, 'x']], k: 1}", "`seedCentroids` entry 0 holds STRING at index 1, not a number"),
        ("{nodeProperty: 'v', seedCentroids: [[1, 2], []], k: 2}", "`seedCentroids` entry 1 is an empty list"),
        ("{nodeProperty: 'v', seedCentroids: [[1, 2, 3]], k: 1}", "`seedCentroids` entry 0 has 3 dimensions, but the vectors have 2"),
        ("{nodeProperty: 'v', seedCentroids: [[0, 0]], k: 1, similarity: 'COSINE'}", "`seedCentroids` entry 0 is all zeros, which has no direction for COSINE"),
        ("{nodeProperty: 'v', seedCentroids: 'x', k: 1}", "`seedCentroids` must be a list, not STRING"),
        ("{nodeProperty: 'v', relationshipTypes: 'T'}", "unknown setting `relationshipTypes` (known: nodeLabels, nodeProperty, k, maxIterations, deltaThreshold, numberOfRestarts, initialSampler, seedCentroids, similarity, computeSilhouette, randomSeed, consecutiveIds)"),
        ("{nodeProperty: 'v', orientation: 'NATURAL'}", "unknown setting `orientation`"),
        ("'v'", "the configuration must be a map, not STRING"),
    ] {
        match err(cfg) {
            Error::Semantic(m) => assert!(m.starts_with(&format!("algo.kmeans: {want}")), "{cfg}: {m}"),
            e => panic!("{cfg}: {e}"),
        }
    }
    // Vectors: the first node with a problem is named.
    let (a0, a1) = (a(0), a(1));
    let mut cases: Vec<(&str, String)> = vec![
        ("MATCH (n:A) WHERE id(n) = $a SET n.v = null", format!("`v` of node {a1} is missing")),
        ("MATCH (n:A) WHERE id(n) = $a SET n.v = 'text'", format!("`v` of node {a1} is STRING, not a list of numbers")),
        ("MATCH (n:A) WHERE id(n) = $a SET n.v = []", format!("`v` of node {a1} is an empty list")),
        ("MATCH (n:A) WHERE id(n) = $a SET n.v = [1, 'x']", format!("`v` of node {a1} holds STRING at index 1, not a number")),
        ("MATCH (n:A) WHERE id(n) = $a SET n.v = [1, 2, 3]", format!("`v` of node {a1} has 3 dimensions, but that of node {a0} has 2")),
        ("MATCH (n:A) WHERE id(n) = $a SET n.v = [1, 1.0e300]", format!("`v` of node {a1} holds a number outside the range of 32-bit floats")),
    ];
    cases.push(("MATCH (n:A) WHERE id(n) = $a SET n.v = [1, 0.0 / 0.0]", format!("`v` of node {a1} holds NaN at index 1, not a finite number")));
    for (change, want) in &cases {
        let mut tx = db.begin().unwrap();
        let q = change.replace("$a", &a1.to_string());
        tx.execute(&q).unwrap();
        let e = tx.execute("CALL algo.kmeans({nodeProperty: 'v'})").unwrap_err();
        tx.rollback();
        assert!(matches!(e, Error::Type(_)), "{q}: {e}");
        assert!(e.to_string().ends_with(&format!("algo.kmeans: {want}")), "{q}: {e}");
    }
    // COSINE needs a direction.
    rows(&db, &format!("MATCH (n:A) WHERE id(n) = {a1} SET n.v = [0, 0.0]"));
    assert!(db.execute("CALL algo.kmeans({nodeProperty: 'v'})").is_ok());
    assert!(
        message("{nodeProperty: 'v', similarity: 'COSINE'}")
            .ends_with(&format!("algo.kmeans: `v` of node {a1} is all zeros, which has no direction for COSINE"))
    );
}

/// Inside a transaction the procedure sees the transaction's vectors; an expired time limit
/// stops it, also while computing silhouettes.
#[test]
fn kmeans_in_transactions_and_timeouts() {
    let db = vector_db(&gaussian_points(3, 20, 2, 5.0, 0.5, 7));
    let committed = kmeans_rows(&db, "{nodeProperty: 'v', k: 3}");
    let mut tx = db.begin().unwrap();
    tx.execute("CREATE (:P {v: [100.0, 100.0]})").unwrap();
    let r = tx
        .execute("CALL algo.kmeans({nodeProperty: 'v', k: 3, consecutiveIds: true}) YIELD node, communityId, distanceFromCentroid \
                  WHERE node.v = [100.0, 100.0] RETURN communityId, distanceFromCentroid")
        .unwrap();
    assert_eq!(r.rows.len(), 1);
    let r = tx.execute("CALL algo.kmeans({nodeProperty: 'v', k: 3}) YIELD node RETURN count(*)").unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(61));
    tx.rollback();
    assert_eq!(kmeans_rows(&db, "{nodeProperty: 'v', k: 3}"), committed);
    // Writing in a transaction: visible later in it.
    let mut tx = db.begin().unwrap();
    tx.execute("CALL algo.kmeans.write({nodeProperty: 'v', k: 3, writeProperty: 'c'})").unwrap();
    let r = tx.execute("MATCH (n) WHERE n.c IS NOT NULL RETURN count(*)").unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(60));
    tx.rollback();
    let opts = graphbuff::QueryOptions::default().with_timeout(std::time::Duration::ZERO);
    for q in [
        "CALL algo.kmeans({nodeProperty: 'v'})",
        "CALL algo.kmeans({nodeProperty: 'v', computeSilhouette: true, initialSampler: 'kmeans++'})",
        "CALL algo.kmeans.stats({nodeProperty: 'v'})",
        "CALL algo.kmeans.write({nodeProperty: 'v', writeProperty: 'late'})",
    ] {
        let e = db.execute_with_options(q, &Default::default(), &opts).unwrap_err();
        assert!(matches!(e, Error::Timeout(_)), "{q}: {e}");
    }
    assert!(rows(&db, "MATCH (n) WHERE n.late IS NOT NULL RETURN n").is_empty());
    // A limit that runs out while silhouettes are computed: 6,000 nodes take tens of millions
    // of distances.
    let db = vector_db(&gaussian_points(4, 1500, 8, 5.0, 1.0, 8));
    let opts = graphbuff::QueryOptions::default().with_timeout(std::time::Duration::from_millis(50));
    let started = std::time::Instant::now();
    let e = db
        .execute_with_options("CALL algo.kmeans({nodeProperty: 'v', computeSilhouette: true, maxIterations: 1})", &Default::default(), &opts)
        .unwrap_err();
    assert!(matches!(e, Error::Timeout(_)), "{e}");
    assert!(started.elapsed() < std::time::Duration::from_secs(5), "{:?}", started.elapsed());
}

/// The same result on any number of CPU threads, on enough vectors for the assignment
/// kernel to split them.
#[test]
fn kmeans_is_the_same_on_any_number_of_threads() {
    let db = vector_db(&gaussian_points(12, 1700, 24, 3.0, 1.0, 0x7EAD));
    for (cfg, s) in [
        ("k: 12", KMeansRef { k: 12, ..KMEANS }),
        (
            "k: 16, similarity: 'COSINE', initialSampler: 'kmeans++', numberOfRestarts: 2",
            KMeansRef { k: 16, cosine: true, plus_plus: true, restarts: 2, ..KMEANS },
        ),
    ] {
        let call = format!("{{nodeProperty: 'v', {cfg}}}");
        db.set_kernels(Arc::new(CpuKernels::with_threads(1)));
        let want = kmeans_rows(&db, &call);
        let groups = members(&want.iter().map(|(n, (c, _, _))| (*n, *c)).collect()).len();
        assert!(groups > 1, "{cfg}");
        kmeans_checked(&db, cfg, &[], s, None);
        for threads in [2, 3, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(kmeans_rows(&db, &call) == want, "{cfg}: {threads} threads");
        }
    }
    // Silhouettes, on fewer nodes.
    let db = vector_db(&gaussian_points(5, 300, 6, 3.0, 1.0, 0x5117));
    let call = "{nodeProperty: 'v', k: 5, computeSilhouette: true}";
    db.set_kernels(Arc::new(CpuKernels::with_threads(1)));
    let want = kmeans_rows(&db, call);
    kmeans_checked(&db, "k: 5, computeSilhouette: true", &[], KMeansRef { k: 5, ..KMEANS }, None);
    for threads in [2, 3, 8] {
        db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
        assert!(kmeans_rows(&db, call) == want, "silhouettes: {threads} threads");
    }
}

/// With the `gpu` feature and a GPU: `algo.scc`, `algo.k1coloring`, `algo.kcore`,
/// `algo.labelPropagation`, `algo.louvain`, `algo.leiden`, `algo.kmeans` and `algo.knn` give the same rows on the GPU backend as on
/// the CPU, bit for bit, over a graph with hubs, self-loops and parallel relationships.
#[cfg(feature = "gpu")]
#[test]
fn community_procedures_are_the_same_on_the_gpu() {
    use graphbuff::Value;
    let gpu = match graphbuff::WgpuKernels::new() {
        Ok(k) => Arc::new(k.with_min_work(0)),
        Err(e) => {
            eprintln!("GPU kernels skipped: {e}");
            return;
        }
    };
    let mut g = MemoryGraph::new();
    let mut state = 0x5eed_u64;
    let mut next = |m: u64| splitmix64(&mut state) % m;
    let ids: Vec<NodeId> = (0..3_000)
        .map(|i| {
            let v = (0..5).map(|k| Value::Float(((i * 7 + k * 13) % 17) as f64 + next(1000) as f64 / 1000.0)).collect();
            g.create_node(&["N".into()], BTreeMap::from([("v".to_string(), Value::list(v))])).unwrap()
        })
        .collect();
    for k in 0..12_000u64 {
        // Hubs among the first ids, a self-loop now and then, every 9th twice.
        let a = if k % 4 == 0 { next(6) } else { next(2_900) } as usize;
        let b = if k % 31 == 0 { a } else { next(2_900) as usize };
        let props = BTreeMap::from([
            ("w".to_string(), Value::Int(next(4) as i64)),
            ("f".to_string(), Value::Float(next(10) as f64 / 10.0)),
        ]);
        for _ in 0..1 + usize::from(k % 9 == 0) {
            g.create_relationship(ids[a], ids[b], ["A", "B"][(k % 2) as usize], props.clone()).unwrap();
        }
    }
    let db = Database::with_store(g);
    let cpu = Arc::new(CpuKernels::new());
    for q in [
        "CALL algo.scc() YIELD node, componentId RETURN id(node), componentId",
        "CALL algo.scc({relationshipTypes: 'A', orientation: 'REVERSE'}) YIELD node, componentId RETURN id(node), componentId",
        "CALL algo.k1coloring({randomSeed: 5}) YIELD node, color RETURN id(node), color",
        "CALL algo.kcore({relationshipTypes: 'A'}) YIELD node, coreValue RETURN id(node), coreValue",
        "CALL algo.labelPropagation() YIELD node, communityId RETURN id(node), communityId",
        "CALL algo.labelPropagation({relationshipWeightProperty: 'w'}) YIELD node, communityId RETURN id(node), communityId",
        "CALL algo.labelPropagation({randomSeed: -9}) YIELD node, communityId RETURN id(node), communityId",
        // Tenths are not multiples of a power of two: the votes are counted on the CPU (the
        // colouring still runs on the GPU).
        "CALL algo.labelPropagation({relationshipWeightProperty: 'f'}) YIELD node, communityId RETURN id(node), communityId",
        "CALL algo.louvain({includeIntermediateCommunities: true}) \
         YIELD node, communityId, intermediateCommunityIds RETURN id(node), communityId, intermediateCommunityIds",
        "CALL algo.louvain({relationshipWeightProperty: 'w', gamma: 1.7}) \
         YIELD node, communityId RETURN id(node), communityId",
        // Tenths: local moving on the CPU (the colouring on the GPU).
        "CALL algo.louvain({relationshipWeightProperty: 'f'}) YIELD node, communityId RETURN id(node), communityId",
        "CALL algo.leiden({randomSeed: 4, includeIntermediateCommunities: true}) \
         YIELD node, communityId, intermediateCommunityIds RETURN id(node), communityId, intermediateCommunityIds",
        "CALL algo.leiden({relationshipWeightProperty: 'w', theta: 0.3}) \
         YIELD node, communityId RETURN id(node), communityId",
        "CALL algo.kmeans({nodeProperty: 'v', k: 9, randomSeed: 3}) \
         YIELD node, communityId, distanceFromCentroid RETURN id(node), communityId, distanceFromCentroid",
        "CALL algo.kmeans({nodeProperty: 'v', k: 6, similarity: 'COSINE', initialSampler: 'kmeans++', computeSilhouette: true}) \
         YIELD node, communityId, distanceFromCentroid, silhouette RETURN id(node), communityId, distanceFromCentroid, silhouette",
        "CALL algo.knn({nodeProperty: 'v', topK: 1, similarity: 'EUCLIDEAN'}) \
         YIELD node1, node2, similarity WITH node1 AS node, node2, similarity RETURN id(node), id(node2), similarity",
        "CALL algo.knn({nodeProperty: 'v', topK: 1}) \
         YIELD node1, node2, similarity WITH node1 AS node, node2, similarity RETURN id(node), id(node2), similarity",
    ] {
        let q = format!("{q} ORDER BY id(node)");
        db.set_kernels(cpu.clone());
        let want = rows(&db, &q);
        assert_eq!(want.len(), 3_000, "{q}");
        db.set_kernels(gpu.clone());
        let before = gpu.gpu_runs();
        assert_eq!(rows(&db, &q), want, "{q}");
        assert!(gpu.gpu_runs() > before, "{q}: ran on the GPU");
    }
    assert_eq!(gpu.error(), None);
}

// ---------------------------------------------------------------------------------------
// algo.sllpa
// ---------------------------------------------------------------------------------------

/// The state of stream `key` of a SplitMix64 at `state`: the number it gives after `key`
/// others.
fn stream_ref(state: u64, key: u64) -> u64 {
    let mut s = state.wrapping_add(key.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    splitmix64(&mut s)
}

/// Speaker–listener label propagation over `g`, as `algo.sllpa` runs it:
///
/// * every node's memory holds its own index once;
/// * in iteration `t` every node draws from SplitMix64 at
///   `stream_ref(stream_ref(seed, t), node)`, and all read the memories as they were
///   before it;
/// * each node speaks to all its neighbours the label at which its counts, added by label,
///   pass its first number modulo the memory's size;
/// * each node remembers the label its neighbours' weight votes for most (self-loops and
///   weights of 0 aside), a tie picked by its second number modulo the tied labels (by
///   label); without votes, the label it spoke;
/// * at the end a node keeps the labels of at least `strength` of its memory, or else its
///   most frequent one (the smallest on a tie).
///
/// Returns per node index the labels kept, ascending.
fn sllpa_ref(g: &RefGraph, iterations: u64, strength: f64, seed: u64) -> Vec<Vec<usize>> {
    let n = g.rows.len();
    let mut memory: Vec<BTreeMap<usize, u64>> = (0..n).map(|v| BTreeMap::from([(v, 1)])).collect();
    for t in 0..iterations {
        let mut states: Vec<u64> = (0..n).map(|v| stream_ref(stream_ref(seed, t), v as u64)).collect();
        let spoken: Vec<usize> = (0..n)
            .map(|v| {
                let mut r = splitmix64(&mut states[v]) % (t + 1);
                for (&l, &c) in &memory[v] {
                    if r < c {
                        return l;
                    }
                    r -= c;
                }
                unreachable!()
            })
            .collect();
        for v in 0..n {
            let mut sums: BTreeMap<usize, f64> = BTreeMap::new();
            for &(u, w) in &g.rows[v] {
                if u != v && w > 0.0 {
                    *sums.entry(spoken[u]).or_default() += w;
                }
            }
            let heard = if sums.is_empty() {
                spoken[v]
            } else {
                let most = sums.values().copied().fold(0.0, f64::max);
                let tied: Vec<usize> = sums.iter().filter(|(_, s)| **s == most).map(|(l, _)| *l).collect();
                if tied.len() == 1 { tied[0] } else { tied[(splitmix64(&mut states[v]) % tied.len() as u64) as usize] }
            };
            // Memories change only after every node has spoken.
            *memory[v].entry(heard).or_default() += 1;
        }
    }
    let size = (iterations + 1) as f64;
    memory
        .iter()
        .map(|m| {
            let kept: Vec<usize> = m.iter().filter(|(_, c)| **c as f64 / size >= strength).map(|(l, _)| *l).collect();
            if kept.is_empty() {
                let most = m.values().max().unwrap();
                vec![*m.iter().find(|(_, c)| *c == most).unwrap().0]
            } else {
                kept
            }
        })
        .collect()
}

/// node id → community ids, ascending, for `kept` (per node index of `nodes`, its labels):
/// a community is the nodes keeping a label, labels kept by the same nodes being one; its
/// id is the node id of its smallest label, or with `consecutive` 0, 1, 2, … in that order.
fn overlapping_ref(nodes: &[i64], kept: &[Vec<usize>], consecutive: bool) -> BTreeMap<i64, Vec<i64>> {
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (v, labels) in kept.iter().enumerate() {
        for &l in labels {
            members.entry(l).or_default().push(v);
        }
    }
    let mut smallest: BTreeMap<&Vec<usize>, usize> = BTreeMap::new();
    for (l, m) in &members {
        smallest.entry(m).or_insert(*l);
    }
    let order: BTreeSet<usize> = smallest.values().copied().collect();
    let order: Vec<usize> = order.into_iter().collect();
    let id = |l: usize| {
        let first = smallest[&members[&l]];
        if consecutive { order.binary_search(&first).unwrap() as i64 } else { nodes[first] }
    };
    nodes
        .iter()
        .enumerate()
        .map(|(v, n)| {
            let ids: BTreeSet<i64> = kept[v].iter().map(|&l| id(l)).collect();
            (*n, ids.into_iter().collect())
        })
        .collect()
}

/// node id → `communityIds`, from `algo.sllpa(cfg)`.
fn sllpa<S: GraphStore>(db: &Database<S>, cfg: &str) -> BTreeMap<i64, Vec<i64>> {
    per_node(db, &format!("CALL algo.sllpa({cfg})"), "communityIds")
        .into_iter()
        .map(|(n, v)| match v {
            ResultValue::List(l) => (n, l.iter().map(int).collect()),
            v => panic!("{v:?}"),
        })
        .collect()
}

/// `algo.sllpa(cfg)` against the reference over the nodes of `db` with labels in `labels`
/// (empty = all) and the relationships of `types` weighing property `weight` (or 1).
#[allow(clippy::too_many_arguments)]
fn sllpa_checked<S: GraphStore>(
    db: &Database<S>,
    cfg: &str,
    labels: &[&str],
    types: &[&str],
    weight: Option<&str>,
    (iterations, strength, seed): (u64, f64, u64),
    consecutive: bool,
) -> BTreeMap<i64, Vec<i64>> {
    let all = self::labels(db);
    let keep: BTreeSet<i64> =
        all.iter().filter(|(_, l)| labels.is_empty() || l.iter().any(|l| labels.contains(&l.as_str()))).map(|(n, _)| *n).collect();
    let nodes: Vec<i64> = keep.iter().copied().collect();
    let rels: Vec<_> =
        weighted_edges(db, weight.unwrap_or("weight")).into_iter().filter(|r| keep.contains(&r.0) && keep.contains(&r.1)).collect();
    let g = RefGraph::of(&nodes, &rels, types, weight.is_some());
    let want = overlapping_ref(&nodes, &sllpa_ref(&g, iterations, strength, seed), consecutive);
    let got = sllpa(db, cfg);
    assert_eq!(got, want, "{cfg}");
    got
}

/// `algo.sllpa` against the reference on the graph of `load`: weights whole, fractional, 0
/// and missing; relationship types, labelled subgraphs, iterations, strengths and seeds.
/// `orientation` changes nothing.
fn check_sllpa<S: GraphStore>(db: &Database<S>) {
    type Case<'a> = (Vec<&'a str>, Vec<&'a str>, Option<&'a str>, (u64, f64, u64), bool, &'a str);
    let cases: [Case; 9] = [
        (vec![], vec![], None, (20, 0.2, 0), false, ""),
        (vec![], vec![], None, (20, 0.2, 0), false, "{orientation: 'REVERSE', maxIterations: 20}"),
        (vec![], vec![], Some("count"), (20, 0.2, 0), false, "{relationshipWeightProperty: 'count'}"),
        (
            vec![],
            vec![],
            Some("strength"),
            (10, 0.1, 3),
            false,
            "{relationshipWeightProperty: 'strength', maxIterations: 10, minAssociationStrength: 0.1, randomSeed: 3}",
        ),
        (vec![], vec!["A"], None, (5, 0.0, 0), true, "{relationshipTypes: 'A', maxIterations: 5, minAssociationStrength: 0, consecutiveIds: true}"),
        (vec!["X"], vec![], None, (20, 1.0, u64::MAX), false, "{nodeLabels: 'X', minAssociationStrength: 1, randomSeed: -1}"),
        (
            vec!["X", "Y"],
            vec!["B"],
            Some("count"),
            (1, 0.5, 0),
            false,
            "{nodeLabels: ['Y', 'X'], relationshipTypes: 'B', relationshipWeightProperty: 'count', maxIterations: 1, \
             minAssociationStrength: 0.5}",
        ),
        (vec!["Missing"], vec![], None, (20, 0.2, 0), false, "{nodeLabels: 'Missing'}"),
        (vec![], vec![], None, (30, 0.25, 11), true, "{maxIterations: 30, minAssociationStrength: 0.25, randomSeed: 11, consecutiveIds: true}"),
    ];
    for (labels, types, weight, settings, consecutive, cfg) in cases {
        let got = sllpa_checked(db, cfg, &labels, &types, weight, settings, consecutive);
        if labels.is_empty() && types.is_empty() && settings.1 > 0.0 && settings.1 < 0.5 {
            let overlapping = got.values().filter(|c| c.len() > 1).count();
            let communities: BTreeSet<i64> = got.values().flatten().copied().collect();
            assert!(overlapping > 3 && communities.len() > 5, "{cfg}: {overlapping} overlapping, {} communities", communities.len());
        }
    }
    // The random seed changes the result; 0 is the default.
    assert_ne!(sllpa(db, ""), sllpa(db, "{randomSeed: 7}"));
    assert_eq!(sllpa(db, ""), sllpa(db, "{randomSeed: 0}"));
}

/// Two 8-cliques sharing a node: `a0` … `a6`, `bridge`, `b0` … `b6`, in id order.
fn shared_cliques() -> Database<MemoryGraph> {
    let db = Database::in_memory();
    rows(&db, "UNWIND range(0, 14) AS i CREATE (:V {i: i, name: CASE WHEN i < 7 THEN 'a' + i WHEN i = 7 THEN 'bridge' ELSE 'b' + (i - 8) END})");
    rows(&db, "MATCH (a:V), (b:V) WHERE a.i < b.i AND (b.i <= 7 OR a.i >= 7) CREATE (a)-[:R]->(b)");
    db
}

/// The node names of each community of `communities` (node id → community ids).
fn named_overlapping<S: GraphStore>(db: &Database<S>, communities: &BTreeMap<i64, Vec<i64>>) -> Vec<Vec<String>> {
    let back: BTreeMap<i64, String> = ids_by_name(db).into_iter().map(|(n, i)| (i, n)).collect();
    let mut groups: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    for (n, ids) in communities {
        for c in ids {
            groups.entry(*c).or_default().push(back[n].clone());
        }
    }
    let mut out: Vec<Vec<String>> = groups.into_values().map(|mut m| {
        m.sort();
        m
    }).collect();
    out.sort();
    out
}

/// In two cliques sharing a node, the shared node is in both cliques' communities.
///
/// * With `randomSeed: 1` and the defaults, the communities are exactly the two cliques,
///   the shared node in both.
/// * Over seeds, how evenly the shared node splits its memory depends on how uniform each
///   clique's memories became, so a run can leave it on one side. With 100 iterations and
///   strength 0.1 it keeps both cliques' labels in 34 of the first 40 seeds; every run
///   matches the reference.
#[test]
fn sllpa_puts_a_shared_node_in_both_cliques() {
    let db = shared_cliques();
    let want = groups(&["a0 a1 a2 a3 a4 a5 a6 bridge", "b0 b1 b2 b3 b4 b5 b6 bridge"]);
    let got = sllpa_checked(&db, "{randomSeed: 1}", &[], &[], None, (20, 0.2, 1), false);
    assert_eq!(named_overlapping(&db, &got), want);
    // Each id is the node id a label started at, so a node of the graph.
    assert!(got.values().flatten().all(|c| got.contains_key(c)), "{got:?}");
    let bridge = ids_by_name(&db)["bridge"];
    let consecutive = sllpa(&db, "{randomSeed: 1, consecutiveIds: true}");
    assert_eq!(named_overlapping(&db, &consecutive), want);
    assert_eq!(consecutive[&bridge], [0, 1]);
    // With a strength above one half, every node keeps one community.
    let got = sllpa(&db, "{randomSeed: 1, minAssociationStrength: 0.6}");
    assert!(got.values().all(|c| c.len() == 1), "{got:?}");

    let names = ids_by_name(&db);
    let side = |prefix: char| -> Vec<i64> { names.iter().filter(|(n, _)| n.starts_with(prefix) && *n != "bridge").map(|(_, i)| *i).collect() };
    let (a, b) = (side('a'), side('b'));
    let mut both = 0;
    for seed in 0..40u64 {
        let cfg = format!("{{maxIterations: 100, minAssociationStrength: 0.1, randomSeed: {seed}}}");
        let got = sllpa_checked(&db, &cfg, &[], &[], None, (100, 0.1, seed), false);
        // A community of all of one clique and the bridge, and none of the other.
        let of = |mine: &[i64], other: &[i64]| {
            got[&mine[0]].iter().any(|c| {
                mine.iter().all(|n| got[n].contains(c)) && got[&bridge].contains(c) && other.iter().all(|n| !got[n].contains(c))
            })
        };
        if of(&a, &b) && of(&b, &a) {
            both += 1;
        }
    }
    assert_eq!(both, 34);
}

/// `minAssociationStrength` drops the labels below it: higher strengths keep fewer
/// memberships, never more than 1 / strength per node and at least one; 1 keeps exactly one.
#[test]
fn sllpa_min_association_strength() {
    let db = Database::in_memory();
    load(&db);
    let nodes = edges(&db).0.len();
    let mut last = usize::MAX;
    for strength in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0] {
        let cfg = format!("{{minAssociationStrength: {strength}}}");
        let got = sllpa_checked(&db, &cfg, &[], &[], None, (20, strength, 0), false);
        let memberships: usize = got.values().map(Vec::len).sum();
        assert!(memberships <= last, "{cfg}: {memberships} memberships after {last}");
        last = memberships;
        for (n, c) in &got {
            assert!(!c.is_empty(), "{cfg}: node {n}");
            if strength > 0.0 {
                assert!(c.len() as f64 <= 1.0 / strength, "{cfg}: node {n} in {c:?}");
            }
        }
        if strength == 0.0 {
            assert!(got.values().filter(|c| c.len() > 2).count() > 20, "{cfg}: every label heard is kept");
        }
    }
    assert_eq!(last, nodes, "one community each at strength 1");
}

/// The configuration of `algo.sllpa` is checked.
#[test]
fn sllpa_settings() {
    let db = shared_cliques();
    for (cfg, msg) in [
        ("{maxIterations: 0}", "algo.sllpa: `maxIterations` must be from 1 to 1000000, not 0"),
        ("{maxIterations: 1000001}", "algo.sllpa: `maxIterations` must be from 1 to 1000000, not 1000001"),
        ("{minAssociationStrength: -0.1}", "algo.sllpa: `minAssociationStrength` must be from 0 to 1, not -0.1"),
        ("{minAssociationStrength: 1.5}", "algo.sllpa: `minAssociationStrength` must be from 0 to 1, not 1.5"),
        ("{minAssociationStrength: 'high'}", "algo.sllpa: `minAssociationStrength` must be a number, not STRING"),
        ("{randomSeed: 1.5}", "algo.sllpa: `randomSeed` must be an integer, not FLOAT"),
        ("{seedProperty: 'seed'}", "algo.sllpa: unknown setting `seedProperty`"),
    ] {
        let e = db.execute(&format!("CALL algo.sllpa({cfg})")).unwrap_err();
        assert!(matches!(e, Error::Semantic(_)) && e.to_string().contains(msg), "{cfg}: {e}");
    }
    rows(&db, "MATCH ()-[r]->() SET r.w = 1");
    rows(&db, "MATCH (a {name: 'a0'})-[r]->(b {name: 'a1'}) SET r.w = -2");
    let e = db.execute("CALL algo.sllpa({relationshipWeightProperty: 'w'})").unwrap_err();
    assert!(matches!(e, Error::Type(_)) && e.to_string().contains("algo.sllpa: a relationship weight"), "{e}");
    // Weights steer the votes: with a0 – a1 heavy, the run differs from the unweighted one.
    rows(&db, "MATCH ()-[r]->() WHERE r.w < 0 SET r.w = 50");
    let heavy = sllpa_checked(&db, "{relationshipWeightProperty: 'w'}", &[], &[], Some("w"), (20, 0.2, 0), false);
    assert_eq!(heavy.len(), 15);
    // Null is left out, and an empty graph yields nothing.
    assert_eq!(sllpa(&db, "{maxIterations: null, minAssociationStrength: null}"), sllpa(&db, ""));
    assert!(sllpa(&Database::in_memory(), "").is_empty());
}

/// `algo.sllpa` gives the same communities on any number of CPU threads and on every run,
/// on a graph large enough for each iteration to be split over them.
#[test]
fn sllpa_is_the_same_on_any_number_of_threads() {
    let mut g = MemoryGraph::new();
    let mut state = 0x511a_u64;
    let ids: Vec<NodeId> = (0..30_000).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
    for k in 0..90_000 {
        // Mostly inside blocks of 15 nodes, some across; some self-loops; weights whole and
        // fractional, some missing.
        let mut uniform = || splitmix64(&mut state) as usize % ids.len();
        let a = uniform();
        let b = match k % 20 {
            0 => a,
            1 | 2 => uniform(),
            _ => a / 15 * 15 + uniform() % 15,
        };
        let w = match k % 4 {
            0 => None,
            1 => Some(graphbuff::Value::Int((k % 7) as i64)),
            _ => Some(graphbuff::Value::Float((k % 13) as f64 / 3.0)),
        };
        let props: BTreeMap<String, graphbuff::Value> = w.map(|w| ("weight".to_string(), w)).into_iter().collect();
        g.create_relationship(ids[a], ids[b], ["A", "B"][k % 2], props).unwrap();
    }
    let db = Database::with_store(g);
    for (types, weight, cfg) in [
        (vec![], None, "{maxIterations: 10}"),
        (vec!["B"], Some("weight"), "{maxIterations: 10, relationshipTypes: 'B', relationshipWeightProperty: 'weight', randomSeed: 5}"),
    ] {
        let seed = if weight.is_some() { 5 } else { 0 };
        db.set_kernels(Arc::new(CpuKernels::with_threads(1)));
        let want = sllpa_checked(&db, cfg, &[], &types, weight, (10, 0.2, seed), false);
        let overlapping = want.values().filter(|c| c.len() > 1).count();
        assert!(overlapping > 1_000, "{cfg}: {overlapping} overlapping nodes");
        for threads in [2, 3, 8, 8] {
            db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
            assert!(sllpa(&db, cfg) == want, "{cfg}: {threads} threads");
        }
    }
}

/// `algo.sllpa.write` stores the list of community ids, and `algo.sllpa.stats` counts the
/// communities and memberships.
#[test]
fn sllpa_write_and_stats() {
    let db = shared_cliques();
    let r = rows(&db, "CALL algo.sllpa.write({writeProperty: 'communities', randomSeed: 1}) YIELD communityCount, ranIterations, \
                        overlappingNodeCount, communityDistribution, nodePropertiesWritten \
                        RETURN communityCount, ranIterations, overlappingNodeCount, communityDistribution.min, \
                        communityDistribution.max, communityDistribution.mean, nodePropertiesWritten");
    use ResultValue::{Float, Int};
    assert_eq!(r, [[Int(2), Int(20), Int(1), Int(8), Int(8), Float(8.0), Int(15)]]);
    let stream = sllpa(&db, "{randomSeed: 1}");
    let written: BTreeMap<i64, Vec<i64>> = rows(&db, "MATCH (n) RETURN id(n), n.communities")
        .iter()
        .map(|r| match &r[1] {
            ResultValue::List(l) => (int(&r[0]), l.iter().map(int).collect()),
            v => panic!("{v:?}"),
        })
        .collect();
    assert_eq!(written, stream);
    // The written lists are usable from Cypher: the bridge is in both.
    let both = rows(&db, "MATCH (n) WHERE size(n.communities) = 2 RETURN n.name");
    assert_eq!(both, [[ResultValue::String("bridge".into())]]);
    // Stats match, with consecutive ids too, and the write changes nothing they read.
    let stats = rows(&db, "CALL algo.sllpa.stats({randomSeed: 1, consecutiveIds: true}) YIELD communityCount, overlappingNodeCount \
                            RETURN communityCount, overlappingNodeCount");
    assert_eq!(stats, [[Int(2), Int(1)]]);
    // With nodeLabels, only the covered nodes are written.
    rows(&db, "MATCH (n) WHERE n.name STARTS WITH 'a' SET n:A");
    rows(&db, "MATCH (n) REMOVE n.communities");
    let r = rows(&db, "CALL algo.sllpa.write({writeProperty: 'communities', nodeLabels: 'A', consecutiveIds: true}) \
                        YIELD nodePropertiesWritten, communityCount RETURN nodePropertiesWritten, communityCount");
    assert_eq!(r, [[Int(7), Int(1)]]);
    let lists = rows(&db, "MATCH (n) RETURN n.name, n.communities ORDER BY n.name");
    assert!(lists.iter().all(|r| matches!(&r[0], ResultValue::String(s) if s.starts_with('a')) == (r[1] != ResultValue::Null)), "{lists:?}");
}
