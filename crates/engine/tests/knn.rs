//! `algo.knn`, `algo.knn.stats` and `algo.knn.write`: the k-nearest-neighbour graph of node
//! vectors.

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

fn s(v: &str) -> ResultValue {
    ResultValue::String(v.into())
}

fn f(v: f64) -> ResultValue {
    ResultValue::Float(v)
}

/// A database of `(name, vector)` nodes `:P`, created in that order.
fn points(points: &[(&str, &str)]) -> Database<MemoryGraph> {
    let db = Database::in_memory();
    for (name, v) in points {
        run(&db, &format!("CREATE (:P {{name: '{name}', v: {v}}})"));
    }
    db
}

/// Five points in the plane: A, B and C near the origin, D and E far off.
fn plane() -> Database<MemoryGraph> {
    points(&[("A", "[0, 0]"), ("B", "[1, 0]"), ("C", "[0, 2]"), ("D", "[5, 5]"), ("E", "[6, 5]")])
}

/// `(node1, node2, similarity)` by name, in the order streamed.
fn stream<S: GraphStore>(db: &Database<S>, config: &str) -> Vec<(String, String, f64)> {
    let q = format!("CALL algo.knn({config}) YIELD node1, node2, similarity RETURN node1.name, node2.name, similarity");
    rows(db, &q)
        .into_iter()
        .map(|r| match &r[..] {
            [ResultValue::String(a), ResultValue::String(b), ResultValue::Float(x)] => (a.to_string(), b.to_string(), *x),
            r => panic!("{r:?}"),
        })
        .collect()
}

fn pairs(list: &[(&str, &str, f64)]) -> Vec<(String, String, f64)> {
    list.iter().map(|(a, b, x)| (a.to_string(), b.to_string(), *x)).collect()
}

const EUCLIDEAN: &str = "nodeProperty: 'v', similarity: 'EUCLIDEAN'";

#[test]
fn nearest_neighbours_in_the_plane() {
    let db = plane();
    // Euclidean similarity 1 / (1 + d²).
    let want = pairs(&[
        ("A", "B", 0.5),
        ("A", "C", 0.2),
        ("B", "A", 0.5),
        ("B", "C", 1.0 / 6.0),
        ("C", "A", 0.2),
        ("C", "B", 1.0 / 6.0),
        ("D", "E", 0.5),
        ("D", "C", 1.0 / 35.0),
        ("E", "D", 0.5),
        ("E", "C", 1.0 / 46.0),
    ]);
    assert_eq!(stream(&db, &format!("{{{EUCLIDEAN}, topK: 2}}")), want);
    // Any case; topK 1.
    let one = stream(&db, "{nodeProperty: 'v', similarity: 'euclidean', topK: 1}");
    assert_eq!(one.iter().map(|(a, b, _)| format!("{a}{b}")).collect::<Vec<_>>(), ["AB", "BA", "CA", "DE", "ED"]);
    // Cosine by default: (1 + cos) / 2 between the directions. A has none.
    let cosine = points(&[("A", "[1, 0]"), ("B", "[2, 2]"), ("C", "[0, 3]"), ("D", "[-1, 0]")]);
    let got = stream(&cosine, "{nodeProperty: 'v', topK: 1}");
    let half = (1.0 + std::f64::consts::FRAC_1_SQRT_2) / 2.0;
    let names: Vec<String> = got.iter().map(|(a, b, _)| format!("{a}{b}")).collect();
    assert_eq!(names, ["AB", "BA", "CB", "DC"]);
    for (i, want) in [half, half, half, 0.5].into_iter().enumerate() {
        assert!((got[i].2 - want).abs() < 1e-7, "{got:?}");
    }
    // The same as vector.similarity.cosine, up to the rounding of the vectors to f32.
    let check = "MATCH (a:P {name: 'A'}), (b:P {name: 'B'}) RETURN vector.similarity.cosine(a.v, b.v)";
    let ResultValue::Float(x) = rows(&cosine, check)[0][0] else { panic!() };
    assert!((x - got[0].2).abs() < 1e-7);
    let e = err(&points(&[("A", "[0, 0]"), ("B", "[1, 0]")]), "CALL algo.knn({nodeProperty: 'v'})");
    assert!(e.to_string().contains("is all zeros, which has no direction for COSINE"), "{e}");
}

#[test]
fn ties_go_to_the_smaller_node_id() {
    // The origin O is as near to each of the four others, created in this order.
    let db = points(&[("W", "[-1, 0]"), ("N", "[0, 1]"), ("O", "[0, 0]"), ("E", "[1, 0]"), ("S", "[0, -1]")]);
    let got = stream(&db, &format!("{{{EUCLIDEAN}, topK: 2, nodeLabels: 'P'}}"));
    let of = |name: &str| got.iter().filter(|r| r.0 == name).map(|r| (r.1.as_str(), r.2)).collect::<Vec<_>>();
    assert_eq!(of("O"), [("W", 0.5), ("N", 0.5)]);
    // N is as near to W and E (d² = 2), after O (d² = 1).
    assert_eq!(of("N"), [("O", 0.5), ("W", 1.0 / 3.0)]);
    assert_eq!(of("S"), [("O", 0.5), ("W", 1.0 / 3.0)]);
    // Equal vectors: similarity 1, by node id.
    let dup = points(&[("X", "[3, 1]"), ("Y", "[3, 1]"), ("Z", "[3, 1]"), ("Q", "[2, 1]")]);
    let got = stream(&dup, &format!("{{{EUCLIDEAN}, topK: 3}}"));
    let names: Vec<String> = got.iter().map(|(a, b, _)| format!("{a}{b}")).collect();
    assert_eq!(names, ["XY", "XZ", "XQ", "YX", "YZ", "YQ", "ZX", "ZY", "ZQ", "QX", "QY", "QZ"]);
    assert_eq!(got[0].2, 1.0);
}

#[test]
fn similarity_cutoff_and_large_top_k() {
    let db = plane();
    // At least 0.2: d² at most 4, inclusive.
    let got = stream(&db, &format!("{{{EUCLIDEAN}, similarityCutoff: 0.2}}"));
    assert_eq!(got, pairs(&[("A", "B", 0.5), ("A", "C", 0.2), ("B", "A", 0.5), ("C", "A", 0.2), ("D", "E", 0.5), ("E", "D", 0.5)]));
    assert!(stream(&db, &format!("{{{EUCLIDEAN}, similarityCutoff: 0.9}}")).is_empty());
    assert_eq!(stream(&db, &format!("{{{EUCLIDEAN}, similarityCutoff: 0.0}}")).len(), 20);
    // topK above the other nodes: all of them, nearest first; never the node itself.
    let all = stream(&db, &format!("{{{EUCLIDEAN}, topK: 1000}}"));
    assert_eq!(all.len(), 20);
    assert!(all.iter().all(|(a, b, _)| a != b));
    let from_d: Vec<&str> = all.iter().filter(|r| r.0 == "D").map(|r| r.1.as_str()).collect();
    assert_eq!(from_d, ["E", "C", "B", "A"]);
    // One node: no pairs.
    let one = points(&[("A", "[1, 2]")]);
    assert!(stream(&one, "{nodeProperty: 'v'}").is_empty());
    assert!(stream(&Database::in_memory(), "{nodeProperty: 'v'}").is_empty());
}

/// Against every pair scored with `vector.similarity.euclidean` in Cypher: the values are
/// multiples of 1/8, exact in `f32`, so the scores are the same.
#[test]
fn matches_every_pair_scored_in_cypher() {
    let db = Database::in_memory();
    run(&db, "UNWIND range(0, 149) AS i CREATE (:P {i: i, v: [(i * 37) % 11 / 8.0, (i * 13) % 7 - 3, toFloat(i % 4)]})");
    run(&db, "UNWIND range(0, 9) AS i CREATE (:Q {i: i})");
    for (k, cutoff) in [(3, 0.0), (7, 0.05)] {
        let config = format!("{{{EUCLIDEAN}, nodeLabels: 'P', topK: {k}, similarityCutoff: {cutoff}}}");
        let got = rows(&db, &format!("CALL algo.knn({config}) YIELD node1, node2, similarity RETURN node1.i, node2.i, similarity"));
        let want = rows(
            &db,
            &format!(
                "MATCH (a:P), (b:P) WHERE a <> b WITH a, b, vector.similarity.euclidean(a.v, b.v) AS s WHERE s >= {cutoff} \
                 WITH a, b, s ORDER BY id(a), s DESC, id(b) WITH a, collect([b.i, s])[..{k}] AS top \
                 UNWIND top AS t RETURN a.i, t[0], t[1]"
            ),
        );
        assert!(got.len() > 100, "{k}");
        assert_eq!(got.len(), want.len(), "{k}");
        assert_eq!(got, want, "topK {k}");
    }
}

#[test]
fn vectors_and_settings() {
    let db = plane();
    run(&db, "CREATE (:Other {name: 'X'})");
    let message = |config: &str| err(&db, &format!("CALL algo.knn({config})")).to_string();
    // Every node of nodeLabels needs a vector; nodeLabels leaves the others out.
    let x = rows(&db, "MATCH (n:Other) RETURN id(n)")[0][0].clone();
    let ResultValue::Int(x) = x else { panic!() };
    let m = message(&format!("{{{EUCLIDEAN}}}"));
    assert!(m.ends_with(&format!("algo.knn: `v` of node {x} is missing")), "{m}");
    assert_eq!(stream(&db, &format!("{{{EUCLIDEAN}, nodeLabels: 'P', topK: 1}}")).len(), 5);
    run(&db, "MATCH (n:Other) SET n.v = [1, 2, 3]");
    let m = message(&format!("{{{EUCLIDEAN}}}"));
    assert!(m.contains(&format!("`v` of node {x} has 3 dimensions, but that of node")), "{m}");
    run(&db, "MATCH (n:Other) SET n.v = 'text'");
    assert!(message(&format!("{{{EUCLIDEAN}}}")).contains(&format!("`v` of node {x} is STRING, not a list of numbers")));
    for (config, want) in [
        ("{}", "`nodeProperty` is required"),
        ("{nodeProperty: 'v', topK: 0}", "`topK` must be at least 1, not 0"),
        ("{nodeProperty: 'v', topK: 1.5}", "`topK` must be an integer, not FLOAT"),
        ("{nodeProperty: 'v', similarityCutoff: -0.5}", "`similarityCutoff` must be from 0 to 1, not -0.5"),
        ("{nodeProperty: 'v', similarityCutoff: 1.5}", "`similarityCutoff` must be from 0 to 1, not 1.5"),
        ("{nodeProperty: 'v', similarity: 'DOT'}", "`similarity` must be 'EUCLIDEAN' or 'COSINE', not 'DOT'"),
        ("{nodeProperty: 'v', relationshipTypes: 'T'}", "unknown setting `relationshipTypes`"),
        ("{nodeProperty: 'v', writeProperty: 's'}", "unknown setting `writeProperty`"),
        ("'v'", "the configuration must be a map, not STRING"),
    ] {
        let m = message(config);
        assert!(m.contains(&format!("algo.knn: {want}")), "{config}: {m}");
        let m = err(&db, &format!("CALL algo.knn.stats({config})")).to_string();
        assert!(m.contains(&format!("algo.knn: {want}")), "{config}: {m}");
    }
}

/// With a vector index on the property, the vectors come from it: the same result.
#[test]
fn vector_index_gives_the_same_result() {
    let db = Database::in_memory();
    run(&db, "UNWIND range(0, 199) AS i CREATE (:P {i: i, v: [sin(i), cos(i * 1.7), toFloat(i % 9) / 3.0, sqrt(i)]})");
    for similarity in ["EUCLIDEAN", "COSINE"] {
        let q = format!(
            "CALL algo.knn({{nodeProperty: 'v', nodeLabels: 'P', similarity: '{similarity}', topK: 4}}) \
             YIELD node1, node2, similarity RETURN node1.i, node2.i, similarity"
        );
        let before = rows(&db, &q);
        run(
            &db,
            &format!(
                "CREATE VECTOR INDEX kv FOR (n:P) ON n.v OPTIONS {{indexConfig: {{`vector.dimensions`: 4, \
                 `vector.similarity_function`: '{}'}}}}",
                similarity.to_lowercase()
            ),
        );
        assert_eq!(rows(&db, &q), before, "{similarity}");
        run(&db, "DROP INDEX kv");
    }
}

/// The stats row: `untimed`, without `computeMillis`.
fn stats<S: GraphStore>(db: &Database<S>, config: &str) -> Vec<(String, ResultValue)> {
    let r = run(db, &format!("CALL algo.knn.stats({config})"));
    assert_eq!(r.columns, ["nodesCompared", "nodePairsConsidered", "similarityPairs", "similarityDistribution", "computeMillis"]);
    let row = r.rows.into_iter().next().expect("one row");
    assert!(matches!(row[4], ResultValue::Int(ms) if ms >= 0));
    r.columns.into_iter().zip(row).take(4).collect()
}

fn distribution(values: &[f64]) -> ResultValue {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let rank = |per_mille: usize| sorted[(per_mille * n).div_ceil(1000).max(1) - 1];
    let mean = sorted.iter().sum::<f64>() / n as f64;
    let var = sorted.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    let mut m = BTreeMap::new();
    for (key, value) in [
        ("min", sorted[0]),
        ("max", sorted[n - 1]),
        ("mean", mean),
        ("stdDev", var.sqrt()),
        ("p50", rank(500)),
        ("p75", rank(750)),
        ("p90", rank(900)),
        ("p95", rank(950)),
        ("p99", rank(990)),
        ("p999", rank(999)),
    ] {
        m.insert(key.to_string(), f(value));
    }
    ResultValue::Map(m)
}

#[test]
fn stats_summarize_the_stream() {
    let db = plane();
    let config = format!("{{{EUCLIDEAN}, topK: 2}}");
    let similarities: Vec<f64> = stream(&db, &config).iter().map(|r| r.2).collect();
    let got = stats(&db, &config);
    let want: Vec<(String, ResultValue)> = [
        ("nodesCompared", ResultValue::Int(5)),
        ("nodePairsConsidered", ResultValue::Int(20)),
        ("similarityPairs", ResultValue::Int(10)),
        ("similarityDistribution", distribution(&similarities)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(got, want);
    // Nothing found: every entry of the distribution is null.
    let none = stats(&db, &format!("{{{EUCLIDEAN}, similarityCutoff: 1}}"));
    assert_eq!(none[2].1, ResultValue::Int(0));
    let ResultValue::Map(m) = &none[3].1 else { panic!() };
    assert!(m.len() == 10 && m.values().all(|v| *v == ResultValue::Null));
    let empty = stats(&Database::in_memory(), "{nodeProperty: 'v'}");
    assert_eq!(empty[..3], [
        ("nodesCompared".to_string(), ResultValue::Int(0)),
        ("nodePairsConsidered".to_string(), ResultValue::Int(0)),
        ("similarityPairs".to_string(), ResultValue::Int(0)),
    ]);
    // Stats change nothing.
    assert_eq!(rows(&db, "MATCH ()-[r]->() RETURN count(r)"), [[ResultValue::Int(0)]]);
}

const WRITE: &str = "nodeProperty: 'v', similarity: 'EUCLIDEAN', topK: 2, writeRelationshipType: 'NEAR', writeProperty: 'score'";

/// The `NEAR` relationships, as `(start, end, score)` by name, in the stream's order.
fn written<S: GraphStore>(db: &Database<S>) -> Vec<(String, String, f64)> {
    let q = "MATCH (a)-[r:NEAR]->(b) RETURN a.name, b.name, r.score ORDER BY a.name, r.score DESC, id(b)";
    rows(db, q)
        .into_iter()
        .map(|r| match &r[..] {
            [ResultValue::String(a), ResultValue::String(b), ResultValue::Float(x)] => (a.to_string(), b.to_string(), *x),
            r => panic!("{r:?}"),
        })
        .collect()
}

#[test]
fn write_creates_a_relationship_per_pair() {
    let db = plane();
    let r = run(&db, &format!("CALL algo.knn.write({{{WRITE}}})"));
    assert_eq!(
        r.columns,
        ["nodesCompared", "nodePairsConsidered", "similarityPairs", "similarityDistribution", "computeMillis", "writeMillis", "relationshipsWritten"]
    );
    assert_eq!(r.rows[0][6], ResultValue::Int(10));
    assert_eq!(r.rows[0][..4], stats(&db, &format!("{{{EUCLIDEAN}, topK: 2}}")).into_iter().map(|c| c.1).collect::<Vec<_>>()[..]);
    assert_eq!(r.stats.relationships_created, 10);
    assert_eq!(r.stats.properties_set, 10);
    assert_eq!(written(&db), stream(&db, &format!("{{{EUCLIDEAN}, topK: 2}}")));
    // Only the relationships: the nodes and their properties stay as they were.
    assert_eq!(rows(&db, "MATCH ()-[r]->() RETURN count(r), count(DISTINCT type(r))"), [[ResultValue::Int(10), ResultValue::Int(1)]]);
    assert_eq!(rows(&db, "MATCH (n) RETURN count(n)"), [[ResultValue::Int(5)]]);
    // A second call adds another set; the vectors do not depend on relationships.
    run(&db, &format!("CALL algo.knn.write({{{WRITE}}})"));
    assert_eq!(rows(&db, "MATCH ()-[r:NEAR]->() RETURN count(r)"), [[ResultValue::Int(20)]]);
}

#[test]
fn write_in_transactions_and_access() {
    let db = plane();
    // Visible later in the same transaction, gone after a rollback.
    let mut tx = db.begin().unwrap();
    let r = tx.execute(&format!("CALL algo.knn.write({{{WRITE}}}) YIELD relationshipsWritten RETURN relationshipsWritten")).unwrap();
    assert_eq!(r.rows, [[ResultValue::Int(10)]]);
    let r = tx.execute("MATCH (a {name: 'D'})-[r:NEAR]->(b) RETURN b.name, r.score ORDER BY r.score DESC").unwrap();
    assert_eq!(r.rows, [[s("E"), f(0.5)], [s("C"), f(1.0 / 35.0)]]);
    // A later call in the transaction reads its state: the node created here counts.
    tx.execute("CREATE (:P {name: 'F', v: [5, 6]})").unwrap();
    let r = tx.execute(&format!("CALL algo.knn.write({{{WRITE}}}) YIELD nodesCompared, relationshipsWritten RETURN *")).unwrap();
    assert_eq!(r.rows, [[ResultValue::Int(6), ResultValue::Int(12)]]);
    tx.rollback();
    assert_eq!(rows(&db, "MATCH ()-[r]->() RETURN count(r)"), [[ResultValue::Int(0)]]);
    // Two calls in one query: the second runs after the first's writes.
    let r = rows(&db, &format!("UNWIND [1, 2] AS i CALL algo.knn.write({{{WRITE}}}) YIELD relationshipsWritten RETURN i, relationshipsWritten"));
    assert_eq!(r, [[ResultValue::Int(1), ResultValue::Int(10)], [ResultValue::Int(2), ResultValue::Int(10)]]);
    run(&db, "MATCH ()-[r:NEAR]->() DELETE r");
    // A later call in the same query reads the relationships: D -> C joins the two groups.
    assert_eq!(rows(&db, "CALL algo.wcc.stats() YIELD componentCount RETURN componentCount"), [[ResultValue::Int(5)]]);
    for then in ["algo.wcc.stats()", "algo.wcc.write({writeProperty: 'c'})"] {
        let mut tx = db.begin().unwrap();
        let q = format!("CALL algo.knn.write({{{WRITE}}}) YIELD relationshipsWritten CALL {then} YIELD componentCount RETURN componentCount");
        assert_eq!(tx.execute(&q).unwrap().rows, [[ResultValue::Int(1)]], "{then}");
        tx.rollback();
    }
    // Committed, it stays.
    let mut tx = db.begin().unwrap();
    tx.execute(&format!("CALL algo.knn.write({{{WRITE}}})")).unwrap();
    tx.commit().unwrap();
    assert_eq!(written(&db), stream(&db, &format!("{{{EUCLIDEAN}, topK: 2}}")));
    // A writing query, refused on a read-only database; stats still run.
    let parse = |q: &str| graphbuff::cypher::parse(q).unwrap();
    assert!(db.writes(&parse(&format!("CALL algo.knn.write({{{WRITE}}}) YIELD relationshipsWritten RETURN 1"))));
    assert!(!db.writes(&parse("CALL algo.knn.stats({nodeProperty: 'v'}) YIELD similarityPairs RETURN 1")));
    db.set_read_only(true);
    let refused = err(&db, "MATCH (n) CALL db.create.setNodeVectorProperty(n, 'v', [1])");
    assert!(matches!(refused, Error::Forbidden(_)), "{refused}");
    assert_eq!(err(&db, &format!("CALL algo.knn.write({{{WRITE}}})")).to_string(), refused.to_string());
    stats(&db, "{nodeProperty: 'v', similarity: 'EUCLIDEAN'}");
    db.set_read_only(false);
    assert_eq!(rows(&db, "MATCH ()-[r]->() RETURN count(r)"), [[ResultValue::Int(10)]]);
}

#[test]
fn write_settings() {
    let db = plane();
    for (config, want) in [
        ("{nodeProperty: 'v', writeProperty: 's'}", "`writeRelationshipType` is required"),
        ("{nodeProperty: 'v', writeRelationshipType: 'T'}", "`writeProperty` is required"),
        ("{nodeProperty: 'v', writeRelationshipType: '', writeProperty: 's'}", "`writeRelationshipType` must not be empty"),
        ("{nodeProperty: 'v', writeRelationshipType: 'T', writeProperty: ''}", "`writeProperty` must not be empty"),
        ("{nodeProperty: 'v', writeRelationshipType: 1, writeProperty: 's'}", "`writeRelationshipType` must be a string, not INTEGER"),
        ("'out'", "the configuration must be a map, not STRING"),
    ] {
        match err(&db, &format!("CALL algo.knn.write({config})")) {
            Error::Semantic(m) => assert_eq!(m, format!("algo.knn.write: {want}"), "{config}"),
            e => panic!("{config}: {e}"),
        }
    }
    // Other settings are checked as in the stream form.
    let e = err(&db, "CALL algo.knn.write({nodeProperty: 'v', writeRelationshipType: 'T', writeProperty: 's', topK: 0})");
    assert!(e.to_string().contains("algo.knn: `topK` must be at least 1"), "{e}");
    assert_eq!(rows(&db, "MATCH ()-[r]->() RETURN count(r)"), [[ResultValue::Int(0)]]);
}

#[test]
fn timeouts_write_nothing() {
    let db = plane();
    let opts = graphbuff::QueryOptions::default().with_timeout(std::time::Duration::ZERO);
    for q in [format!("CALL algo.knn.stats({{{EUCLIDEAN}}})"), format!("CALL algo.knn.write({{{WRITE}}})"), format!("CALL algo.knn({{{EUCLIDEAN}}})")] {
        let e = db.execute_with_options(&q, &Default::default(), &opts).unwrap_err();
        assert!(matches!(e, Error::Timeout(_)), "{q}: {e}");
    }
    assert_eq!(rows(&db, "MATCH ()-[r]->() RETURN count(r)"), [[ResultValue::Int(0)]]);
}

#[test]
fn signatures() {
    let db = Database::in_memory();
    let listed = |name: &str| {
        let q = format!("CALL dbms.procedures() YIELD name, signature, mode WHERE name = '{name}' RETURN signature, mode");
        rows(&db, &q).into_iter().next().unwrap_or_else(|| panic!("{name} is not listed"))
    };
    let summary = "nodesCompared, nodePairsConsidered, similarityPairs, similarityDistribution, computeMillis";
    assert_eq!(listed("algo.knn"), [s("algo.knn(config = {}) :: (node1, node2, similarity)"), s("READ")]);
    assert_eq!(listed("algo.knn.stats"), [s(&format!("algo.knn.stats(config = {{}}) :: ({summary})")), s("READ")]);
    assert_eq!(
        listed("algo.knn.write"),
        [s(&format!("algo.knn.write(config = {{}}) :: ({summary}, writeMillis, relationshipsWritten)")), s("WRITE")]
    );
}
