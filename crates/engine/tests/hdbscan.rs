//! `algo.hdbscan`, `algo.hdbscan.stats` and `algo.hdbscan.write`: density-based clusters of
//! node vectors.

use std::collections::BTreeMap;

use graphbuff::{Database, Error, GraphStore, MemoryGraph, QueryResult, ResultValue};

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
        v => panic!("{v:?}"),
    }
}

/// A database of `(name, vector)` nodes `:P`, created in that order.
fn points(points: &[(&str, String)]) -> Database<MemoryGraph> {
    let db = Database::in_memory();
    for (name, v) in points {
        run(&db, &format!("CREATE (:P {{name: '{name}', v: {v}}})"));
    }
    db
}

/// Blobs `A`, `B` and `C` of six points each in the plane, and two far points `X` and `Y`.
fn blobs() -> Database<MemoryGraph> {
    let mut list = Vec::new();
    for (blob, (cx, cy)) in [("A", (0.0, 0.0)), ("B", (20.0, 0.0)), ("C", (0.0, 20.0))] {
        for i in 0..6 {
            let (dx, dy) = ((i % 3) as f64 * 0.5, (i / 3) as f64 * 0.5);
            list.push((format!("{blob}{i}"), format!("[{}, {}]", cx + dx, cy + dy)));
        }
    }
    list.push(("X".into(), "[60, 60]".into()));
    list.push(("Y".into(), "[-50, 70]".into()));
    let refs: Vec<(&str, String)> = list.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    points(&refs)
}

/// name → label of `algo.hdbscan(config)`, in node order.
fn labels<S: GraphStore>(db: &Database<S>, config: &str) -> Vec<(String, i64)> {
    let q = format!("CALL algo.hdbscan({config}) YIELD node, label RETURN node.name, label");
    rows(db, &q)
        .into_iter()
        .map(|r| match &r[..] {
            [ResultValue::String(n), l] => (n.to_string(), int(l)),
            r => panic!("{r:?}"),
        })
        .collect()
}

/// The names in each cluster, by label, and the noise.
fn groups(labels: &[(String, i64)]) -> (BTreeMap<i64, Vec<String>>, Vec<String>) {
    let mut out: BTreeMap<i64, Vec<String>> = BTreeMap::new();
    let mut noise = Vec::new();
    for (n, l) in labels {
        if *l < 0 {
            noise.push(n.clone());
        } else {
            out.entry(*l).or_default().push(n.clone());
        }
    }
    (out, noise)
}

fn id<S: GraphStore>(db: &Database<S>, name: &str) -> i64 {
    int(&rows(db, &format!("MATCH (n {{name: '{name}'}}) RETURN id(n)"))[0][0])
}

const SMALL: &str = "nodeProperty: 'v', samples: 3, minClusterSize: 4";

#[test]
fn well_separated_blobs_and_noise() {
    let db = blobs();
    let got = labels(&db, &format!("{{{SMALL}}}"));
    let (clusters, noise) = groups(&got);
    let names = |blob: &str| (0..6).map(|i| format!("{blob}{i}")).collect::<Vec<_>>();
    // Each blob is a cluster, labelled with its smallest node id; X and Y are noise.
    assert_eq!(clusters, BTreeMap::from([(id(&db, "A0"), names("A")), (id(&db, "B0"), names("B")), (id(&db, "C0"), names("C"))]));
    assert_eq!(noise, ["X", "Y"]);
    // Defaults (samples 10, minClusterSize 5): core distances reach past a blob of six, so
    // no split is stable and the root cluster takes every node.
    let a0 = id(&db, "A0");
    assert!(labels(&db, "{nodeProperty: 'v'}").iter().all(|(_, l)| *l == a0));
    // consecutiveIds: 0, 1, 2 in the order of the smallest node ids; noise stays -1.
    let consecutive = labels(&db, &format!("{{{SMALL}, consecutiveIds: true}}"));
    let want: Vec<i64> = got.iter().map(|(_, l)| if *l < 0 { -1 } else { [id(&db, "A0"), id(&db, "B0"), id(&db, "C0")].iter().position(|x| x == l).unwrap() as i64 }).collect();
    assert_eq!(consecutive.iter().map(|x| x.1).collect::<Vec<_>>(), want);
    // Cosine: the directions of the three blobs, shifted off the origin, still cluster.
    let shifted = Database::in_memory();
    for (blob, (x, y)) in [("A", (10.0, 0.5)), ("B", (0.5, 10.0)), ("C", (-10.0, 0.5))] {
        for i in 0..6 {
            run(&shifted, &format!("CREATE (:P {{name: '{blob}{i}', v: [{}, {}]}})", x + i as f64 * 0.05, y - i as f64 * 0.05));
        }
    }
    let (clusters, noise) = groups(&labels(&shifted, "{nodeProperty: 'v', similarity: 'cosine', samples: 3, minClusterSize: 4}"));
    assert_eq!(clusters.len(), 3);
    assert!(noise.is_empty());
}

#[test]
fn min_cluster_size_effects() {
    let db = blobs();
    // Below the blobs' size: each blob still a cluster (some may split further).
    let (small, _) = groups(&labels(&db, "{nodeProperty: 'v', samples: 2, minClusterSize: 2}"));
    assert!(small.len() >= 3, "{small:?}");
    // Above a blob, below all of them: no split leaves two clusters, so the root cluster
    // takes every node, the far ones too.
    let all = labels(&db, "{nodeProperty: 'v', samples: 3, minClusterSize: 7}");
    assert!(all.iter().all(|(_, l)| *l == id(&db, "A0")), "{all:?}");
    // Above the number of nodes: all noise.
    let none = labels(&db, "{nodeProperty: 'v', minClusterSize: 21}");
    assert!(none.iter().all(|(_, l)| *l == -1));
    assert!(labels(&Database::in_memory(), "{nodeProperty: 'v'}").is_empty());
}

#[test]
fn ties_and_duplicate_vectors() {
    // Two groups of equal vectors, and a square whose sides tie.
    let mut list: Vec<(String, String)> = Vec::new();
    for i in 0..5 {
        list.push((format!("D{i}"), "[1, 1]".into()));
        list.push((format!("E{i}"), "[9, 9]".into()));
    }
    for (i, (x, y)) in [(0, 30), (1, 30), (0, 31), (1, 31)].into_iter().enumerate() {
        list.push((format!("S{i}"), format!("[{x}, {y}]")));
    }
    let refs: Vec<(&str, String)> = list.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
    let db = points(&refs);
    let got = labels(&db, "{nodeProperty: 'v', samples: 3, minClusterSize: 4}");
    let label = |name: &str| got.iter().find(|r| r.0 == name).unwrap().1;
    for i in 1..5 {
        assert_eq!(label(&format!("D{i}")), label("D0"));
        assert_eq!(label(&format!("E{i}")), label("E0"));
    }
    for i in 1..4 {
        assert_eq!(label(&format!("S{i}")), label("S0"));
    }
    assert_eq!([label("D0"), label("E0"), label("S0")], [id(&db, "D0"), id(&db, "E0"), id(&db, "S0")]);
    // The same when the nodes are created in another order, up to the ids.
    let reversed: Vec<(&str, String)> = refs.iter().rev().cloned().collect();
    let db2 = points(&reversed);
    let (clusters, noise) = groups(&labels(&db2, "{nodeProperty: 'v', samples: 3, minClusterSize: 4}"));
    let mut sets: Vec<Vec<String>> = clusters.into_values().map(|mut v| { v.sort(); v }).collect();
    sets.sort();
    let (want, _) = groups(&got);
    let mut want: Vec<Vec<String>> = want.into_values().map(|mut v| { v.sort(); v }).collect();
    want.sort();
    assert_eq!(sets, want);
    assert!(noise.is_empty());
    // Repeated calls agree.
    assert_eq!(labels(&db, "{nodeProperty: 'v', samples: 3, minClusterSize: 4}"), got);
}

#[test]
fn vectors_and_settings() {
    let db = blobs();
    run(&db, "CREATE (:Other {name: 'Z'})");
    let message = |config: &str| err(&db, &format!("CALL algo.hdbscan({config})")).to_string();
    let z = id(&db, "Z");
    assert!(message("{nodeProperty: 'v'}").ends_with(&format!("algo.hdbscan: `v` of node {z} is missing")));
    assert_eq!(labels(&db, &format!("{{{SMALL}, nodeLabels: 'P'}}")).len(), 20);
    run(&db, "MATCH (n:Other) SET n.v = [1, 2, 3]");
    assert!(message("{nodeProperty: 'v'}").contains(&format!("`v` of node {z} has 3 dimensions")));
    for (config, want) in [
        ("{}", "`nodeProperty` is required"),
        ("{nodeProperty: 'v', minClusterSize: 1}", "`minClusterSize` must be at least 2, not 1"),
        ("{nodeProperty: 'v', samples: 0}", "`samples` must be at least 1, not 0"),
        ("{nodeProperty: 'v', samples: 1.5}", "`samples` must be an integer, not FLOAT"),
        ("{nodeProperty: 'v', similarity: 'DOT'}", "`similarity` must be 'EUCLIDEAN' or 'COSINE', not 'DOT'"),
        ("{nodeProperty: 'v', leafSize: 1}", "unknown setting `leafSize`"),
        ("{nodeProperty: 'v', relationshipTypes: 'T'}", "unknown setting `relationshipTypes`"),
        ("{nodeProperty: 'v', writeProperty: 'c'}", "unknown setting `writeProperty`"),
    ] {
        let m = message(config);
        assert!(m.contains(&format!("algo.hdbscan: {want}")), "{config}: {m}");
    }
}

/// With a vector index on the property, the vectors come from it: the same result.
#[test]
fn vector_index_gives_the_same_result() {
    let db = Database::in_memory();
    run(&db, "UNWIND range(0, 199) AS i CREATE (:P {i: i, v: [(i % 4) * 10 + sin(i), (i % 3) * 10 + cos(i * 1.7), toFloat(i % 9) / 3.0]})");
    for similarity in ["EUCLIDEAN", "COSINE"] {
        let q = format!(
            "CALL algo.hdbscan({{nodeProperty: 'v', nodeLabels: 'P', similarity: '{similarity}'}}) YIELD node, label RETURN node.i, label"
        );
        let before = rows(&db, &q);
        assert!(before.iter().any(|r| int(&r[1]) >= 0), "{similarity}");
        run(
            &db,
            &format!(
                "CREATE VECTOR INDEX hv FOR (n:P) ON n.v OPTIONS {{indexConfig: {{`vector.dimensions`: 3, \
                 `vector.similarity_function`: '{}'}}}}",
                similarity.to_lowercase()
            ),
        );
        assert_eq!(rows(&db, &q), before, "{similarity}");
        run(&db, "DROP INDEX hv");
    }
}

#[test]
fn stats_and_write() {
    let db = blobs();
    let r = run(&db, &format!("CALL algo.hdbscan.stats({{{SMALL}}})"));
    assert_eq!(r.columns, ["nodeCount", "numberOfClusters", "numberOfNoisePoints", "clusterDistribution", "computeMillis"]);
    let row = &r.rows[0];
    assert_eq!(row[..3], [ResultValue::Int(20), ResultValue::Int(3), ResultValue::Int(2)]);
    let ResultValue::Map(m) = &row[3] else { panic!("{row:?}") };
    assert_eq!((m["min"].clone(), m["max"].clone(), m["p50"].clone(), m["mean"].clone()), (ResultValue::Int(6), ResultValue::Int(6), ResultValue::Int(6), ResultValue::Float(6.0)));
    assert!(int(&row[4]) >= 0);
    // All noise: no clusters, a distribution of nulls.
    let none = &rows(&db, "CALL algo.hdbscan.stats({nodeProperty: 'v', minClusterSize: 50})")[0];
    assert_eq!(none[..3], [ResultValue::Int(20), ResultValue::Int(0), ResultValue::Int(20)]);
    let ResultValue::Map(m) = &none[3] else { panic!() };
    assert!(m.values().all(|v| *v == ResultValue::Null));
    // Stats change nothing; write stores every label, noise as -1.
    assert_eq!(rows(&db, "MATCH (n) WHERE n.cluster IS NOT NULL RETURN count(n)"), [[ResultValue::Int(0)]]);
    let r = run(&db, &format!("CALL algo.hdbscan.write({{{SMALL}, writeProperty: 'cluster'}})"));
    assert_eq!(
        r.columns,
        ["nodeCount", "numberOfClusters", "numberOfNoisePoints", "clusterDistribution", "computeMillis", "writeMillis", "nodePropertiesWritten"]
    );
    assert_eq!(r.rows[0][..3], row[..3]);
    assert_eq!(r.rows[0][6], ResultValue::Int(20));
    let written: Vec<(String, i64)> =
        rows(&db, "MATCH (n:P) RETURN n.name, n.cluster ORDER BY id(n)").into_iter().map(|r| (match &r[0] { ResultValue::String(s) => s.to_string(), _ => panic!() }, int(&r[1]))).collect();
    assert_eq!(written, labels(&db, &format!("{{{SMALL}}}")));
    assert_eq!(rows(&db, "MATCH (n:P {cluster: -1}) RETURN n.name ORDER BY n.name"), [[ResultValue::String("X".into())], [ResultValue::String("Y".into())]]);
    // Write needs writeProperty, and is refused on a read-only database.
    let e = err(&db, &format!("CALL algo.hdbscan.write({{{SMALL}}})"));
    assert_eq!(e.to_string(), err(&db, "CALL algo.hdbscan.write({nodeProperty: 'v'})").to_string());
    assert!(e.to_string().contains("algo.hdbscan.write: `writeProperty` is required"), "{e}");
    db.set_read_only(true);
    assert!(matches!(err(&db, &format!("CALL algo.hdbscan.write({{{SMALL}, writeProperty: 'c'}})")), Error::Forbidden(_)));
    db.set_read_only(false);
    // In a transaction, a rollback undoes the write.
    let mut tx = db.begin().unwrap();
    tx.execute(&format!("CALL algo.hdbscan.write({{{SMALL}, writeProperty: 'other'}})")).unwrap();
    tx.rollback();
    assert_eq!(rows(&db, "MATCH (n) WHERE n.other IS NOT NULL RETURN count(n)"), [[ResultValue::Int(0)]]);
}

#[test]
fn timeouts_write_nothing() {
    let db = blobs();
    let opts = graphbuff::QueryOptions::default().with_timeout(std::time::Duration::ZERO);
    for q in [
        format!("CALL algo.hdbscan({{{SMALL}}})"),
        format!("CALL algo.hdbscan.stats({{{SMALL}}})"),
        format!("CALL algo.hdbscan.write({{{SMALL}, writeProperty: 'c'}})"),
    ] {
        let e = db.execute_with_options(&q, &Default::default(), &opts).unwrap_err();
        assert!(matches!(e, Error::Timeout(_)), "{q}: {e}");
    }
    assert_eq!(rows(&db, "MATCH (n) WHERE n.c IS NOT NULL RETURN count(n)"), [[ResultValue::Int(0)]]);
}
