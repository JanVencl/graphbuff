//! The `.stats` and `.write` forms of the per-node graph algorithms, against their stream
//! forms.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use graphbuff::{CpuKernels, Database, Error, GraphStore, MemoryGraph, QueryResult, ResultValue};

fn run<S: GraphStore>(db: &Database<S>, q: &str) -> QueryResult {
    db.execute(q).unwrap_or_else(|e| panic!("{q}: {e}"))
}

fn rows<S: GraphStore>(db: &Database<S>, q: &str) -> Vec<Vec<ResultValue>> {
    run(db, q).rows
}

fn err<S: GraphStore>(db: &Database<S>, q: &str) -> Error {
    match db.execute(q) {
        Ok(_) => panic!("`{q}` should fail"),
        Err(e) => e,
    }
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

/// A pseudo-random number below `m`.
fn next(state: &mut u64, m: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state % m
}

/// `n` nodes `:N {id, v}` (even ids also `:X`; `v` a vector of three numbers), some with
/// an integer `seed` (some negative),
/// and `rels` relationships of types `A` and `B`, mostly inside blocks of 30 ids, with a
/// weight `w` (some 0, some missing); some self-loops, and the last ids without any.
fn graph(n: u64, rels: u64) -> Database<MemoryGraph> {
    let db = Database::in_memory();
    run(&db, &format!("UNWIND range(0, {}) AS i CREATE (:N {{id: i}})", n - 1));
    run(&db, "MATCH (n:N) WHERE n.id % 2 = 0 SET n:X");
    run(&db, "MATCH (n:N) WHERE n.id % 5 = 0 SET n.seed = n.id % 7 - 1");
    run(&db, "MATCH (n:N) SET n.v = [n.id % 7 + n.id / 1000.0, (n.id % 11) / 2.0, 1.5 * (n.id % 5) - 3]");
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut list = Vec::new();
    for k in 0..rels {
        let a = next(&mut state, n - 5);
        let b = match next(&mut state, 12) {
            0 => a,
            1 => next(&mut state, n - 5),
            _ => (a / 30 * 30 + next(&mut state, 30)).min(n - 6),
        };
        let t = if next(&mut state, 3) == 0 { "B" } else { "A" };
        let w = if k % 7 == 0 { "null".to_string() } else { format!("{}", (k % 5) as f64 / 2.0) };
        list.push(format!("[{a},{b},'{t}',{w}]"));
    }
    for t in ["A", "B"] {
        run(
            &db,
            &format!(
                "UNWIND [{}] AS r WITH r WHERE r[2] = '{t}' \
                 MATCH (a:N {{id: r[0]}}), (b:N {{id: r[1]}}) CREATE (a)-[:{t} {{w: r[3]}}]->(b)",
                list.join(",")
            ),
        );
    }
    db
}

/// The per-node algorithms: name, the stream column `.write` stores, and configurations
/// to test (each a map literal's entries, without braces).
const ALGORITHMS: [(&str, &str, &[&str]); 12] = [
    ("algo.wcc", "componentId", &["", "consecutiveIds: true", "nodeLabels: 'X'", "relationshipTypes: 'A'"]),
    ("algo.scc", "componentId", &["", "orientation: 'REVERSE', consecutiveIds: true", "nodeLabels: 'X'"]),
    (
        "algo.labelPropagation",
        "communityId",
        &[
            "",
            "relationshipWeightProperty: 'w', seedProperty: 'seed'",
            "nodeLabels: 'X', maxIterations: 2",
            "maxIterations: 1",
        ],
    ),
    (
        "algo.sllpa",
        "communityIds",
        &[
            "",
            "relationshipWeightProperty: 'w', minAssociationStrength: 0.1, randomSeed: 4",
            "nodeLabels: 'X', maxIterations: 3, consecutiveIds: true",
        ],
    ),
    (
        "algo.louvain",
        "communityId",
        &[
            "",
            "relationshipWeightProperty: 'w'",
            "maxLevels: 1",
            "maxLevels: 2, maxIterations: 1",
            "nodeLabels: 'X', relationshipTypes: 'A'",
            "seedProperty: 'seed', consecutiveIds: true",
        ],
    ),
    (
        "algo.leiden",
        "communityId",
        &["", "relationshipWeightProperty: 'w', randomSeed: 3", "maxLevels: 1", "nodeLabels: 'X', theta: 0.5"],
    ),
    (
        "algo.kmeans",
        "communityId",
        &[
            "nodeProperty: 'v'",
            "nodeProperty: 'v', k: 4, computeSilhouette: true, consecutiveIds: true",
            "nodeProperty: 'v', nodeLabels: 'X', similarity: 'COSINE', initialSampler: 'kmeans++', numberOfRestarts: 2",
        ],
    ),
    ("algo.k1coloring", "color", &["", "randomSeed: 5, nodeLabels: 'X'"]),
    ("algo.kcore", "coreValue", &["", "nodeLabels: 'X', relationshipTypes: 'B'"]),
    ("algo.triangleCount", "triangleCount", &["", "nodeLabels: 'X', relationshipTypes: 'B'"]),
    ("algo.localClusteringCoefficient", "localClusteringCoefficient", &["", "nodeLabels: 'X', relationshipTypes: 'B'"]),
    (
        "algo.pageRank",
        "score",
        &["", "dampingFactor: 0.5, tolerance: 0.001, orientation: 'UNDIRECTED'", "maxIterations: 3, nodeLabels: 'X'"],
    ),
];

/// The settings `name` requires, as map entries.
fn required(name: &str) -> &'static str {
    if matches!(name, "algo.kmeans" | "algo.hdbscan") { "nodeProperty: 'v'" } else { "" }
}

/// `{entries}` with `more` entries added.
fn map(entries: &str, more: &str) -> String {
    match (entries.is_empty(), more.is_empty()) {
        (true, _) => format!("{{{more}}}"),
        (_, true) => format!("{{{entries}}}"),
        _ => format!("{{{entries}, {more}}}"),
    }
}

/// node id → stream column `field` of `name(config)`.
fn stream<S: GraphStore>(db: &Database<S>, name: &str, config: &str, field: &str) -> BTreeMap<i64, ResultValue> {
    rows(db, &format!("CALL {name}({config}) YIELD node, {field} RETURN id(node), {field}"))
        .into_iter()
        .map(|mut r| (int(&r[0]), r.remove(1)))
        .collect()
}

fn stream_int<S: GraphStore>(db: &Database<S>, name: &str, config: &str, field: &str) -> BTreeMap<i64, i64> {
    stream(db, name, config, field).iter().map(|(n, v)| (*n, int(v))).collect()
}

fn stream_float<S: GraphStore>(db: &Database<S>, name: &str, config: &str, field: &str) -> BTreeMap<i64, f64> {
    stream(db, name, config, field).iter().map(|(n, v)| (*n, float(v))).collect()
}

/// The columns and the one row of `CALL query`.
fn single(r: QueryResult) -> Vec<(String, ResultValue)> {
    assert_eq!(r.rows.len(), 1, "{:?}", r.rows);
    r.columns.into_iter().zip(r.rows.into_iter().next().unwrap()).collect()
}

/// `row` without its timing columns.
fn untimed(row: &[(String, ResultValue)]) -> Vec<(String, ResultValue)> {
    row.iter().filter(|(c, _)| !c.ends_with("Millis")).cloned().collect()
}

fn named(entries: Vec<(&str, ResultValue)>) -> Vec<(String, ResultValue)> {
    entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

/// The nearest-rank percentile `per_mille` of `sorted`: rank ceil(per_mille / 1000 * n).
fn nearest_rank<T: Copy>(sorted: &[T], per_mille: usize) -> T {
    let rank = (per_mille * sorted.len()).div_ceil(1000).max(1);
    sorted[rank - 1]
}

const PER_MILLE: [(&str, usize); 6] = [("p50", 500), ("p75", 750), ("p90", 900), ("p95", 950), ("p99", 990), ("p999", 999)];

/// The number of groups and the distribution of their sizes.
fn sizes(ids: &BTreeMap<i64, i64>) -> (ResultValue, ResultValue) {
    let mut count: BTreeMap<i64, i64> = BTreeMap::new();
    for id in ids.values() {
        *count.entry(*id).or_default() += 1;
    }
    let mut sizes: Vec<i64> = count.values().copied().collect();
    sizes.sort();
    let mut m = BTreeMap::new();
    if sizes.is_empty() {
        for k in ["min", "max", "mean"].into_iter().chain(PER_MILLE.map(|(k, _)| k)) {
            m.insert(k.to_string(), ResultValue::Null);
        }
    } else {
        m.insert("min".into(), ResultValue::Int(sizes[0]));
        m.insert("max".into(), ResultValue::Int(*sizes.last().unwrap()));
        m.insert("mean".into(), ResultValue::Float(ids.len() as f64 / sizes.len() as f64));
        for (k, p) in PER_MILLE {
            m.insert(k.into(), ResultValue::Int(nearest_rank(&sizes, p)));
        }
    }
    (ResultValue::Int(sizes.len() as i64), ResultValue::Map(m))
}

/// The distribution of `values`, summed in ascending order.
fn spread(values: &BTreeMap<i64, f64>) -> ResultValue {
    let mut v: Vec<f64> = values.values().copied().collect();
    v.sort_by(f64::total_cmp);
    let mut m = BTreeMap::new();
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt();
    m.insert("min".into(), ResultValue::Float(v[0]));
    m.insert("max".into(), ResultValue::Float(*v.last().unwrap()));
    m.insert("mean".into(), ResultValue::Float(mean));
    m.insert("stdDev".into(), ResultValue::Float(sd));
    for (k, p) in PER_MILLE {
        m.insert(k.into(), ResultValue::Float(nearest_rank(&v, p)));
    }
    ResultValue::Map(m)
}

/// The value of setting `key` in `config` entries, if given.
fn setting(config: &str, key: &str) -> Option<String> {
    config.split(", ").find_map(|e| e.strip_prefix(&format!("{key}: ")).map(str::to_string))
}

/// `config` without the entries for `keys`.
fn without(config: &str, keys: &[&str]) -> String {
    config.split(", ").filter(|e| !e.is_empty() && !keys.iter().any(|k| e.starts_with(&format!("{k}: ")))).collect::<Vec<_>>().join(", ")
}

/// The stats row of `name` with `config` entries, worked out from its stream form.
fn expected_stats<S: GraphStore>(db: &Database<S>, name: &str, config: &str) -> Vec<(String, ResultValue)> {
    let cfg = map(config, "");
    match name {
        "algo.wcc" | "algo.scc" => {
            let (count, dist) = sizes(&stream_int(db, name, &cfg, "componentId"));
            named(vec![("componentCount", count), ("componentDistribution", dist)])
        }
        "algo.labelPropagation" => {
            let ids = stream_int(db, name, &cfg, "communityId");
            let (count, dist) = sizes(&ids);
            let max: i64 = setting(config, "maxIterations").map_or(10, |m| m.parse().unwrap());
            // The start: every node alone, or with the nodes of its seed.
            let mut previous: BTreeMap<i64, i64> = ids.keys().map(|&n| (n, n)).collect();
            if setting(config, "seedProperty").is_some() {
                let mut first: BTreeMap<i64, i64> = BTreeMap::new();
                let seeds = rows(db, "MATCH (n) WHERE n.seed >= 0 RETURN id(n), n.seed ORDER BY id(n)");
                for r in seeds {
                    let n = int(&r[0]);
                    if let Some(p) = previous.get_mut(&n) {
                        *p = *first.entry(int(&r[1])).or_insert(n);
                    }
                }
            }
            // It ends with the first iteration that changes nothing.
            let base = without(config, &["maxIterations", "consecutiveIds"]);
            let (mut ran, mut converged) = (max, false);
            for k in 1..=max {
                let now = stream_int(db, name, &map(&base, &format!("maxIterations: {k}")), "communityId");
                if now == previous {
                    (ran, converged) = (k, true);
                    break;
                }
                previous = now;
            }
            named(vec![
                ("communityCount", count),
                ("ranIterations", ResultValue::Int(ran)),
                ("didConverge", ResultValue::Bool(converged)),
                ("communityDistribution", dist),
            ])
        }
        "algo.sllpa" => {
            let lists = stream(db, name, &cfg, "communityIds");
            // Each membership counts once in the distribution of community sizes.
            let mut memberships: BTreeMap<i64, i64> = BTreeMap::new();
            let mut overlapping = 0;
            for list in lists.values() {
                let ResultValue::List(ids) = list else { panic!("{list:?}") };
                assert!(!ids.is_empty() && ids.windows(2).all(|w| int(&w[0]) < int(&w[1])), "{ids:?}");
                overlapping += i64::from(ids.len() > 1);
                for id in ids {
                    memberships.insert(memberships.len() as i64, int(id));
                }
            }
            let (count, dist) = sizes(&memberships);
            let max: i64 = setting(config, "maxIterations").map_or(20, |m| m.parse().unwrap());
            named(vec![
                ("communityCount", count),
                ("ranIterations", ResultValue::Int(max)),
                ("overlappingNodeCount", ResultValue::Int(overlapping)),
                ("communityDistribution", dist),
            ])
        }
        "algo.louvain" | "algo.leiden" => {
            let ids = stream_int(db, name, &cfg, "communityId");
            let (count, dist) = sizes(&ids);
            let base = without(config, &["consecutiveIds"]);
            let levels: Vec<Vec<i64>> = stream(db, name, &map(&base, "includeIntermediateCommunities: true"), "intermediateCommunityIds")
                .values()
                .map(|v| match v {
                    ResultValue::List(l) => l.iter().map(int).collect(),
                    v => panic!("{v:?}"),
                })
                .collect();
            let ran = levels.first().map_or(0, Vec::len);
            // Each level's modularity, from algo.modularity over the same graph.
            let quality = without(config, &["consecutiveIds", "seedProperty", "maxLevels", "maxIterations", "randomSeed", "theta"]);
            let modularities: Vec<ResultValue> = (0..ran)
                .map(|l| {
                    let q = format!("CALL {name}({}) YIELD node, intermediateCommunityIds SET node.lvl = intermediateCommunityIds[{l}]", map(&base, "includeIntermediateCommunities: true"));
                    run(db, &q);
                    let q = format!("CALL algo.modularity({}) YIELD modularity RETURN sum(modularity)", map(&quality, "communityProperty: 'lvl'"));
                    let total = rows(db, &q)[0][0].clone();
                    run(db, "MATCH (n) REMOVE n.lvl");
                    ResultValue::Float(if total == ResultValue::Null { 0.0 } else { float(&total) })
                })
                .collect();
            let max: usize = setting(config, "maxLevels").map_or(10, |m| m.parse().unwrap());
            // A level that merges nothing ends the run (and is kept only if it is the first).
            let converged = ran < max || ids.len() as i64 == int(&count);
            let mut out = vec![
                ("communityCount", count),
                ("ranLevels", ResultValue::Int(ran as i64)),
                ("modularity", modularities.last().cloned().unwrap_or(ResultValue::Float(0.0))),
                ("modularities", ResultValue::List(modularities)),
            ];
            if name == "algo.leiden" {
                out.push(("nodeCount", ResultValue::Int(ids.len() as i64)));
            }
            out.extend([("didConverge", ResultValue::Bool(converged)), ("communityDistribution", dist)]);
            named(out)
        }
        "algo.kmeans" => {
            let ids = stream_int(db, name, &cfg, "communityId");
            let distances = stream_float(db, name, &cfg, "distanceFromCentroid");
            let silhouettes = stream(db, name, &cfg, "silhouette");
            let (_, dist) = sizes(&ids);
            let cosine = setting(config, "similarity").is_some_and(|s| s.to_uppercase().contains("COSINE"));
            // The vectors as the procedure keeps them: f32, for cosine of unit length.
            let vectors: BTreeMap<i64, Vec<f32>> = rows(db, "MATCH (n) RETURN id(n), n.v")
                .into_iter()
                .filter(|r| ids.contains_key(&int(&r[0])))
                .map(|r| {
                    let ResultValue::List(l) = &r[1] else { panic!("{:?}", r[1]) };
                    let v: Vec<f64> = l.iter().map(|x| if let ResultValue::Int(i) = x { *i as f64 } else { float(x) }).collect();
                    let scale = if cosine { 1.0 / v.iter().map(|x| x * x).sum::<f64>().sqrt() } else { 1.0 };
                    (int(&r[0]), v.iter().map(|x| (x * scale) as f32).collect())
                })
                .collect();
            // Each community's centroid: the mean of its vectors, summed in f64 in node
            // order (for cosine, the sum scaled to unit length), communities in the order
            // of their smallest node.
            let mut groups: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
            for (n, c) in &ids {
                groups.entry(*c).or_default().push(*n);
            }
            let mut groups: Vec<Vec<i64>> = groups.into_values().collect();
            groups.sort();
            let centroids: Vec<ResultValue> = groups
                .iter()
                .map(|m| {
                    let d = vectors[&m[0]].len();
                    let mut sums = vec![0f64; d];
                    for n in m {
                        for (s, x) in sums.iter_mut().zip(&vectors[n]) {
                            *s += f64::from(*x);
                        }
                    }
                    let c: Vec<f32> = if cosine {
                        let row: Vec<f32> = sums.iter().map(|s| *s as f32).collect();
                        let norm = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                        row.iter().map(|x| (f64::from(*x) / norm) as f32).collect()
                    } else {
                        sums.iter().map(|s| (s / m.len() as f64) as f32).collect()
                    };
                    ResultValue::List(c.iter().map(|x| ResultValue::Float(f64::from(*x))).collect())
                })
                .collect();
            let average = |values: Vec<f64>| {
                let mut v = values;
                v.sort_by(f64::total_cmp);
                if v.is_empty() { ResultValue::Null } else { ResultValue::Float(v.iter().sum::<f64>() / v.len() as f64) }
            };
            let silhouette = if setting(config, "computeSilhouette").as_deref() == Some("true") {
                average(silhouettes.values().map(float).collect())
            } else {
                assert!(silhouettes.values().all(|s| *s == ResultValue::Null));
                ResultValue::Null
            };
            named(vec![
                ("communityDistribution", dist),
                ("centroids", ResultValue::List(centroids)),
                ("averageDistanceToCentroid", average(distances.into_values().collect())),
                ("averageSilhouette", silhouette),
            ])
        }
        "algo.k1coloring" => {
            let colors = stream_int(db, name, &cfg, "color");
            let distinct: BTreeSet<i64> = colors.values().copied().collect();
            named(vec![
                ("nodeCount", ResultValue::Int(colors.len() as i64)),
                ("colorCount", ResultValue::Int(distinct.len() as i64)),
                ("ranIterations", ResultValue::Int(1)),
                ("didConverge", ResultValue::Bool(true)),
            ])
        }
        "algo.kcore" => {
            let cores = stream_int(db, name, &cfg, "coreValue");
            named(vec![("degeneracy", ResultValue::Int(cores.values().copied().max().unwrap_or(0)))])
        }
        "algo.triangleCount" => {
            let t = stream_int(db, name, &cfg, "triangleCount");
            let sum: i64 = t.values().sum();
            assert_eq!(sum % 3, 0);
            named(vec![("globalTriangleCount", ResultValue::Int(sum / 3)), ("nodeCount", ResultValue::Int(t.len() as i64))])
        }
        "algo.localClusteringCoefficient" => {
            let c = stream_float(db, name, &cfg, "localClusteringCoefficient");
            let mut v: Vec<f64> = c.values().copied().collect();
            v.sort_by(f64::total_cmp);
            let average = if v.is_empty() { ResultValue::Null } else { ResultValue::Float(v.iter().sum::<f64>() / v.len() as f64) };
            named(vec![("averageClusteringCoefficient", average), ("nodeCount", ResultValue::Int(c.len() as i64))])
        }
        "algo.pageRank" => {
            let scores = stream_float(db, name, &cfg, "score");
            let max: i64 = setting(config, "maxIterations").map_or(20, |m| m.parse().unwrap());
            let damping: f64 = setting(config, "dampingFactor").map_or(0.85, |d| d.parse().unwrap());
            let tolerance: f64 = setting(config, "tolerance").map_or(1e-7, |t| t.parse().unwrap());
            // It stops after the first iteration that moves no score by more than the tolerance.
            let base = without(config, &["maxIterations"]);
            let mut previous: BTreeMap<i64, f64> = scores.keys().map(|&n| (n, 1.0 - damping)).collect();
            let (mut ran, mut converged) = (max, false);
            for k in 1..=max {
                let now = stream_float(db, name, &map(&base, &format!("maxIterations: {k}")), "score");
                let moved = now.iter().map(|(n, s)| (s - previous[n]).abs()).fold(0.0, f64::max);
                if moved <= tolerance {
                    (ran, converged) = (k, true);
                    break;
                }
                previous = now;
            }
            named(vec![
                ("ranIterations", ResultValue::Int(ran)),
                ("didConverge", ResultValue::Bool(converged)),
                ("centralityDistribution", spread(&scores)),
            ])
        }
        _ => unreachable!("{name}"),
    }
}

/// Whether `a` and `b` are equal, floats in `modularity` columns to 1e-12.
fn same(column: &str, a: &ResultValue, b: &ResultValue) -> bool {
    match (a, b) {
        (ResultValue::Float(x), ResultValue::Float(y)) if column.starts_with("modularit") => (x - y).abs() <= 1e-12,
        (ResultValue::List(x), ResultValue::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(column, x, y)),
        _ => a == b,
    }
}

fn assert_same(what: &str, got: &[(String, ResultValue)], want: &[(String, ResultValue)]) {
    let names = |r: &[(String, ResultValue)]| r.iter().map(|(c, _)| c.clone()).collect::<Vec<_>>();
    assert_eq!(names(got), names(want), "{what}: columns");
    for ((c, g), (_, w)) in got.iter().zip(want) {
        assert!(same(c, g, w), "{what}: {c} is {g:?}, expected {w:?}");
    }
}

#[test]
fn stats_against_stream() {
    let db = graph(150, 420);
    for (name, _, configs) in ALGORITHMS {
        for config in configs {
            let r = run(&db, &format!("CALL {name}.stats({})", map(config, "")));
            let row = single(r);
            assert_eq!(row.last().map(|(c, _)| c.as_str()), Some("computeMillis"));
            assert!(int(&row.last().unwrap().1) >= 0);
            let want = expected_stats(&db, name, config);
            assert_same(&format!("{name}.stats({config})"), &untimed(&row), &want);
        }
    }
}

/// node id → property `key`, for every node.
fn property<S: GraphStore>(db: &Database<S>, key: &str) -> BTreeMap<i64, ResultValue> {
    rows(db, &format!("MATCH (n) RETURN id(n), n.{key}")).into_iter().map(|mut r| (int(&r[0]), r.remove(1))).collect()
}

#[test]
fn write_against_stream() {
    let db = graph(150, 420);
    let all: Vec<i64> = property(&db, "id").into_keys().collect();
    for (name, field, configs) in ALGORITHMS {
        let mut cases: Vec<(String, &str)> = configs.iter().map(|c| (c.to_string(), field)).collect();
        if matches!(name, "algo.louvain" | "algo.leiden") {
            cases.push(("includeIntermediateCommunities: true".into(), "intermediateCommunityIds"));
            cases.push(("nodeLabels: 'X', includeIntermediateCommunities: true".into(), "intermediateCommunityIds"));
        }
        for (config, field) in cases {
            let what = format!("{name}.write({config})");
            // A value of another type is there before, on every node.
            run(&db, "MATCH (n) SET n.out = 'before'");
            let want = stream(&db, name, &map(&config, ""), field);
            let r = run(&db, &format!("CALL {name}.write({})", map(&config, "writeProperty: 'out'")));
            assert_eq!(r.stats.properties_set, want.len(), "{what}");
            let row = single(r);
            let n = row.len();
            assert_eq!(row[n - 2].0, "writeMillis");
            assert!(int(&row[n - 2].1) >= 0);
            assert_eq!(row[n - 1], ("nodePropertiesWritten".to_string(), ResultValue::Int(want.len() as i64)), "{what}");
            // The other columns are those of the stats form.
            let stats = single(run(&db, &format!("CALL {name}.stats({})", map(&config, ""))));
            assert_same(&what, &untimed(&row[..n - 1]), &untimed(&stats));
            // Covered nodes have the stream's value, the others keep theirs.
            let got = property(&db, "out");
            for id in &all {
                let expected = want.get(id).cloned().unwrap_or(ResultValue::String("before".into()));
                assert_eq!(got[id], expected, "{what}: node {id}");
            }
            if config.contains("nodeLabels") {
                assert!(want.len() < all.len(), "{what}");
            }
        }
    }
}

#[test]
fn louvain_and_leiden_modularity_of_the_written_communities() {
    let db = graph(150, 420);
    for name in ["algo.louvain", "algo.leiden"] {
        for (config, quality) in [
            ("", ""),
            ("relationshipWeightProperty: 'w'", "relationshipWeightProperty: 'w'"),
            ("nodeLabels: 'X', consecutiveIds: true", "nodeLabels: 'X'"),
        ] {
            let row = single(run(&db, &format!("CALL {name}.write({})", map(config, "writeProperty: 'c'"))));
            let modularity = float(&row.iter().find(|(c, _)| c == "modularity").unwrap().1);
            let q = format!("CALL algo.modularity({}) YIELD modularity RETURN sum(modularity)", map(quality, "communityProperty: 'c'"));
            let total = float(&rows(&db, &q)[0][0]);
            assert!((modularity - total).abs() <= 1e-12, "{name}({config}): {modularity} against {total}");
            assert!(modularity > 0.3, "{name}({config}): {modularity}");
            run(&db, "MATCH (n) REMOVE n.c");
        }
        // With intermediate communities, the list is written.
        run(&db, &format!("CALL {name}.write({{includeIntermediateCommunities: true, writeProperty: 'c'}})"));
        let lists = rows(&db, "MATCH (n) RETURN n.c");
        assert!(lists.iter().all(|r| matches!(&r[0], ResultValue::List(l) if !l.is_empty())), "{name}");
        let same = rows(&db, &format!("CALL {name}() YIELD node, communityId RETURN count(*) = sum(CASE WHEN node.c[-1] = communityId THEN 1 ELSE 0 END)"));
        assert_eq!(same[0][0], ResultValue::Bool(true), "{name}");
        run(&db, "MATCH (n) REMOVE n.c");
    }
}

#[test]
fn write_in_transactions_and_access() {
    let db = graph(60, 150);
    // Visible later in the same transaction, gone after a rollback.
    let mut tx = db.begin().unwrap();
    let r = tx.execute("CALL algo.wcc.write({writeProperty: 'c'}) YIELD nodePropertiesWritten RETURN nodePropertiesWritten").unwrap();
    assert_eq!(r.rows, [[ResultValue::Int(60)]]);
    let r = tx.execute("MATCH (n) WHERE n.c IS NOT NULL RETURN count(*)").unwrap();
    assert_eq!(r.rows, [[ResultValue::Int(60)]]);
    // Later calls in the transaction see it.
    let r = tx.execute("CALL algo.modularity({communityProperty: 'c'}) YIELD communityId RETURN count(*) > 0").unwrap();
    assert_eq!(r.rows, [[ResultValue::Bool(true)]]);
    tx.rollback();
    assert_eq!(rows(&db, "MATCH (n) WHERE n.c IS NOT NULL RETURN count(*)"), [[ResultValue::Int(0)]]);
    // Committed, it stays.
    let mut tx = db.begin().unwrap();
    tx.execute("CALL algo.kcore.write({writeProperty: 'core'})").unwrap();
    tx.commit().unwrap();
    assert_eq!(property(&db, "core"), stream(&db, "algo.kcore", "{}", "coreValue"));
    // A write in a query: it is a writing query.
    let parse = |q: &str| graphbuff::cypher::parse(q).unwrap();
    assert!(db.writes(&parse("CALL algo.pageRank.write({writeProperty: 'p'}) YIELD nodePropertiesWritten RETURN 1")));
    assert!(!db.writes(&parse("CALL algo.pageRank.stats() YIELD didConverge RETURN 1")));
    // Refused on a read-only database with the error of other write procedures; stats
    // still run.
    db.set_read_only(true);
    let refused = err(&db, "MATCH (n) CALL db.create.setNodeVectorProperty(n, 'v', [1])");
    assert!(matches!(refused, Error::Forbidden(_)), "{refused}");
    for name in ALGORITHMS.map(|a| a.0) {
        let e = err(&db, &format!("CALL {name}.write({})", map(required(name), "writeProperty: 'ro'")));
        assert_eq!(e.to_string(), refused.to_string(), "{name}");
        run(&db, &format!("CALL {name}.stats({})", map(required(name), "")));
    }
    db.set_read_only(false);
    assert!(rows(&db, "MATCH (n) WHERE n.ro IS NOT NULL RETURN n").is_empty());
}

#[test]
fn write_property_and_settings() {
    let db = graph(30, 60);
    for name in ALGORITHMS.map(|a| a.0) {
        let msg = |e: Error| match e {
            Error::Semantic(m) => m,
            e => panic!("{name}: {e}"),
        };
        for (config, want) in [
            ("{}", "`writeProperty` is required"),
            ("", "`writeProperty` is required"),
            ("{writeProperty: null}", "`writeProperty` is required"),
            ("{writeProperty: ''}", "`writeProperty` must not be empty"),
            ("{writeProperty: 1}", "`writeProperty` must be a string, not INTEGER"),
            ("{writeProperty: ['a']}", "`writeProperty` must be a string, not LIST"),
            ("'out'", "the configuration must be a map, not STRING"),
        ] {
            let m = msg(err(&db, &format!("CALL {name}.write({config})")));
            assert_eq!(m, format!("{name}.write: {want}"));
        }
        // Other settings are checked as in the stream form.
        let m = msg(err(&db, &format!("CALL {name}.write({{writeProperty: 'x', colour: 1}})")));
        assert!(m.starts_with(&format!("{name}: unknown setting `colour`")), "{m}");
        // writeProperty is unknown to the stream and stats forms.
        for form in ["", ".stats"] {
            let m = msg(err(&db, &format!("CALL {name}{form}({{writeProperty: 'x'}})")));
            assert!(m.starts_with(&format!("{name}: unknown setting `writeProperty`")), "{m}");
        }
        let m = msg(err(&db, &format!("CALL {name}.stats({{colour: 1}})")));
        assert!(m.starts_with(&format!("{name}: unknown setting `colour`")), "{m}");
    }
    assert!(rows(&db, "MATCH (n) WHERE n.x IS NOT NULL RETURN n").is_empty());
    // A setting's own check.
    let e = err(&db, "CALL algo.pageRank.write({writeProperty: 'x', dampingFactor: 2})");
    assert!(e.to_string().contains("dampingFactor"), "{e}");
    let e = err(&db, "CALL algo.louvain.stats({consecutiveIds: true, includeIntermediateCommunities: true})");
    assert!(e.to_string().contains("cannot be combined"), "{e}");
}

#[test]
fn stats_are_the_same_on_any_number_of_threads() {
    let db = graph(3000, 9000);
    for (name, _, configs) in ALGORITHMS {
        for config in configs.iter().take(2) {
            let q = format!("CALL {name}.stats({})", map(config, ""));
            let mut first = None;
            for threads in [1, 2, 3, 8] {
                db.set_kernels(Arc::new(CpuKernels::with_threads(threads)));
                let row = untimed(&single(run(&db, &q)));
                match &first {
                    None => first = Some(row),
                    Some(f) => assert!(*f == row, "{q}: {threads} threads"),
                }
            }
        }
    }
}

#[test]
fn timeouts_stop_stats_and_write() {
    let db = graph(60, 150);
    let opts = graphbuff::QueryOptions::default().with_timeout(std::time::Duration::ZERO);
    for name in ALGORITHMS.map(|a| a.0) {
        let (stats, write) = (map(required(name), ""), map(required(name), "writeProperty: 'late'"));
        for q in [format!("CALL {name}.stats({stats})"), format!("CALL {name}.write({write})")] {
            let e = db.execute_with_options(&q, &Default::default(), &opts).unwrap_err();
            assert!(matches!(e, Error::Timeout(_)), "{q}: {e}");
        }
        // Inside a transaction: the failed statement rolls it back.
        let mut tx = db.begin().unwrap();
        tx.execute("CREATE (:Before)").unwrap();
        let q = format!("CALL {name}.write({write})");
        let e = tx.execute_with_options(&q, &Default::default(), &opts).unwrap_err();
        assert!(matches!(e, Error::Timeout(_)), "{q}: {e}");
        assert!(tx.commit().is_err());
        assert!(rows(&db, "MATCH (n:Before) RETURN n").is_empty());
    }
    assert!(rows(&db, "MATCH (n) WHERE n.late IS NOT NULL RETURN n").is_empty());
}

#[test]
fn empty_graph() {
    let db = Database::in_memory();
    let nulls = |std_dev: bool| {
        let keys = ["min", "max", "mean", "p50", "p75", "p90", "p95", "p99", "p999"].into_iter().chain(std_dev.then_some("stdDev"));
        ResultValue::Map(keys.map(|k| (k.to_string(), ResultValue::Null)).collect())
    };
    let stats = |name: &str| untimed(&single(run(&db, &format!("CALL {name}.stats()"))));
    assert_eq!(stats("algo.wcc"), named(vec![("componentCount", ResultValue::Int(0)), ("componentDistribution", nulls(false))]));
    assert_eq!(
        stats("algo.pageRank"),
        named(vec![("ranIterations", ResultValue::Int(1)), ("didConverge", ResultValue::Bool(true)), ("centralityDistribution", nulls(true))])
    );
    assert_eq!(
        stats("algo.localClusteringCoefficient"),
        named(vec![("averageClusteringCoefficient", ResultValue::Null), ("nodeCount", ResultValue::Int(0))])
    );
    assert_eq!(stats("algo.kcore"), named(vec![("degeneracy", ResultValue::Int(0))]));
    assert_eq!(
        stats("algo.sllpa"),
        named(vec![
            ("communityCount", ResultValue::Int(0)),
            ("ranIterations", ResultValue::Int(20)),
            ("overlappingNodeCount", ResultValue::Int(0)),
            ("communityDistribution", nulls(false)),
        ])
    );
    let louvain = stats("algo.louvain");
    assert_eq!(louvain[..4], named(vec![
        ("communityCount", ResultValue::Int(0)),
        ("ranLevels", ResultValue::Int(1)),
        ("modularity", ResultValue::Float(0.0)),
        ("modularities", ResultValue::List(vec![ResultValue::Float(0.0)])),
    ])[..]);
    assert_eq!(
        untimed(&single(run(&db, "CALL algo.kmeans.stats({nodeProperty: 'v', computeSilhouette: true})"))),
        named(vec![
            ("communityDistribution", nulls(false)),
            ("centroids", ResultValue::List(Vec::new())),
            ("averageDistanceToCentroid", ResultValue::Null),
            ("averageSilhouette", ResultValue::Null),
        ])
    );
    let r = single(run(&db, "CALL algo.wcc.write({writeProperty: 'c'})"));
    assert_eq!(r.last().unwrap().1, ResultValue::Int(0));
}

/// The signature and mode `dbms.procedures()` and `SHOW PROCEDURES` give for `name`.
fn listed<S: GraphStore>(db: &Database<S>, name: &str) -> Vec<ResultValue> {
    let q = format!("CALL dbms.procedures() YIELD name, signature, mode WHERE name = '{name}' RETURN signature, mode");
    let row = rows(db, &q).into_iter().next().unwrap_or_else(|| panic!("{name} is not listed"));
    let shown = run(db, "SHOW PROCEDURES");
    assert_eq!(shown.columns, ["name", "signature", "description", "mode"]);
    let entry = shown.rows.iter().find(|r| r[0] == ResultValue::String(name.into())).expect("in SHOW PROCEDURES");
    assert_eq!([entry[1].clone(), entry[3].clone()], row[..]);
    row
}

#[test]
fn signatures() {
    let db = Database::in_memory();
    let s = |v: &str| ResultValue::String(v.into());
    for (name, stream, summary) in [
        ("algo.wcc", "node, componentId", "componentCount, componentDistribution"),
        ("algo.scc", "node, componentId", "componentCount, componentDistribution"),
        ("algo.labelPropagation", "node, communityId", "communityCount, ranIterations, didConverge, communityDistribution"),
        ("algo.sllpa", "node, communityIds", "communityCount, ranIterations, overlappingNodeCount, communityDistribution"),
        (
            "algo.louvain",
            "node, communityId, intermediateCommunityIds",
            "communityCount, ranLevels, modularity, modularities, didConverge, communityDistribution",
        ),
        (
            "algo.leiden",
            "node, communityId, intermediateCommunityIds",
            "communityCount, ranLevels, modularity, modularities, nodeCount, didConverge, communityDistribution",
        ),
        (
            "algo.kmeans",
            "node, communityId, distanceFromCentroid, silhouette",
            "communityDistribution, centroids, averageDistanceToCentroid, averageSilhouette",
        ),
        ("algo.hdbscan", "node, label", "nodeCount, numberOfClusters, numberOfNoisePoints, clusterDistribution"),
        ("algo.k1coloring", "node, color", "nodeCount, colorCount, ranIterations, didConverge"),
        ("algo.kcore", "node, coreValue", "degeneracy"),
        ("algo.triangleCount", "node, triangleCount", "globalTriangleCount, nodeCount"),
        ("algo.localClusteringCoefficient", "node, localClusteringCoefficient", "averageClusteringCoefficient, nodeCount"),
        ("algo.pageRank", "node, score", "ranIterations, didConverge, centralityDistribution"),
    ] {
        assert_eq!(listed(&db, name), [s(&format!("{name}(config = {{}}) :: ({stream})")), s("READ")]);
        assert_eq!(
            listed(&db, &format!("{name}.stats")),
            [s(&format!("{name}.stats(config = {{}}) :: ({summary}, computeMillis)")), s("READ")]
        );
        assert_eq!(
            listed(&db, &format!("{name}.write")),
            [
                s(&format!("{name}.write(config = {{}}) :: ({summary}, computeMillis, writeMillis, nodePropertiesWritten)")),
                s("WRITE")
            ]
        );
        // The columns match the signatures.
        let r = run(&db, &format!("CALL {name}.write({})", map(required(name), "writeProperty: 'x'")));
        assert_eq!(r.columns.join(", "), format!("{summary}, computeMillis, writeMillis, nodePropertiesWritten"));
    }
    for name in ["algo.bfs", "algo.modularity", "algo.conductance"] {
        for form in ["stats", "write"] {
            let q = format!("CALL dbms.procedures() YIELD name WHERE name = '{name}.{form}' RETURN name");
            assert!(rows(&db, &q).is_empty(), "{name}.{form}");
        }
    }
}
