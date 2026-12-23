//! Series as query parameters, properties and results, on every store.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use graphbuff::{BoxedStore, Database, Error, IndexEntity, ResultValue, Series, SeriesBuilder, StorageMode, Tz, Value};

type Db = Database<BoxedStore>;

/// A fresh directory under the system temp dir, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "graphbuff-series-{}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Runs `test` on a fresh database of every store kind. Its `reopen` closes the
/// database and opens it again from disk (the in-memory store is handed back as is).
fn on_every_store(test: impl Fn(&str, Db, &dyn Fn(Db) -> Db)) {
    test("memory", Database::open(StorageMode::InMemory).unwrap(), &|db| db);
    for kind in ["hybrid", "persistent"] {
        let dir = TempDir::new(kind);
        let mode = || match kind {
            "hybrid" => StorageMode::hybrid(&dir.0),
            _ => StorageMode::persistent(&dir.0),
        };
        test(kind, Database::open(mode()).unwrap(), &|db| {
            drop(db);
            Database::open(mode()).unwrap()
        });
    }
}

/// `points` minutes of two columns with gaps, starting with the value `first`.
fn series(points: usize, first: f64) -> Arc<Series> {
    let mut b = SeriesBuilder::new(["close", "volume"]).unwrap().zone(Tz::find("Europe/Prague"));
    for i in 0..points {
        let volume = if i % 7 == 3 { f64::NAN } else { i as f64 / 3.0 };
        b.push(1_700_000_000_000_000_000 + i as i64 * 60_000_000_000, &[first + i as f64, volume]).unwrap();
    }
    Arc::new(b.finish().unwrap())
}

fn query(db: &Db, q: &str, params: &[(&str, &Arc<Series>)]) -> graphbuff::Result<Vec<Vec<ResultValue>>> {
    let params: BTreeMap<String, Value> =
        params.iter().map(|(k, s)| (k.to_string(), Value::Series(Arc::clone(s)))).collect();
    db.execute_with_params(q, &params).map(|r| r.rows)
}

#[track_caller]
fn run(db: &Db, q: &str, params: &[(&str, &Arc<Series>)]) -> Vec<Vec<ResultValue>> {
    query(db, q, params).unwrap_or_else(|e| panic!("`{q}` failed: {e}"))
}

/// The first column as integers.
#[track_caller]
fn ints(db: &Db, q: &str, params: &[(&str, &Arc<Series>)]) -> Vec<i64> {
    run(db, q, params).iter().map(|r| r[0].as_int().expect("an integer")).collect()
}

#[test]
fn stored_series_read_back_equal() {
    on_every_store(|kind, db, reopen| {
        let (s, empty) = (series(3000, 1.0), series(0, 0.0));
        run(&db, "CREATE (:N {id: 1})-[:R]->(:N {id: 2})", &[]);
        run(&db, "MATCH (n:N {id: 1}) SET n.p = $s", &[("s", &s)]);
        run(&db, "MATCH ()-[r:R]->() SET r.p = $s", &[("s", &empty)]);
        let check = |db: &Db| {
            let rows = run(db, "MATCH (n:N {id: 1})-[r:R]->() RETURN n.p, r.p, n, n.id", &[]);
            assert_eq!(rows[0][0].as_series(), Some(&s), "{kind}");
            assert_eq!(rows[0][1].as_series(), Some(&empty), "{kind}");
            assert_eq!(rows[0][2].as_node().unwrap().properties["p"], Value::Series(s.clone()), "{kind}");
            assert_eq!(rows[0][3].as_int(), Some(1), "{kind}");
        };
        check(&db);
        let db = reopen(db);
        check(&db);
        db.checkpoint().unwrap();
        let db = reopen(db);
        check(&db);
        run(&db, "MATCH (n:N {id: 1}) REMOVE n.p", &[]);
        assert_eq!(ints(&db, "MATCH (n:N) WHERE n.p IS NOT NULL RETURN n.id", &[]), [0i64; 0], "{kind}");
    });
}

/// Every bit of the points survives closing and opening again, from the log and from a
/// checkpoint. `==` treats all NaN as one, and 0.0 as -0.0.
#[test]
fn stored_series_keep_every_bit() {
    let specials = [
        f64::from_bits(0x7FF0_0000_0000_0001),
        -f64::NAN,
        -0.0,
        0.0,
        f64::NEG_INFINITY,
        f64::from_bits(1),
        19.99,
    ];
    let mut b = SeriesBuilder::new(["special", "price"]).unwrap();
    b.push(i64::MIN, &[f64::MAX, f64::MIN]).unwrap();
    for i in 0..2500usize {
        let time = i as i64 * 1_000_000 + (i % 3) as i64;
        b.push(time, &[specials[i % 7], (i * 7919 % 500) as f64 / 100.0])
            .unwrap();
    }
    b.push(i64::MAX, &[f64::NAN, 1e-310]).unwrap();
    let s = Arc::new(b.finish().unwrap());
    let bits = |s: &Series| -> Vec<(i64, Vec<u64>)> {
        s.points()
            .map(|p| (p.time(), p.values().map(f64::to_bits).collect()))
            .collect()
    };
    on_every_store(|kind, db, reopen| {
        run(&db, "CREATE (:N {p: $s})", &[("s", &s)]);
        let check = |db: &Db| {
            let rows = run(db, "MATCH (n:N) RETURN n.p", &[]);
            assert!(bits(rows[0][0].as_series().unwrap()) == bits(&s), "{kind}");
        };
        let db = reopen(db);
        check(&db);
        db.checkpoint().unwrap();
        check(&reopen(db));
    });
}

#[test]
fn storing_in_memory_shares_the_points() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let s = series(5000, 0.0);
    run(&db, "CREATE (:N {p: $s})", &[("s", &s)]);
    let rows = run(&db, "MATCH (n:N) RETURN n.p", &[]);
    assert!(Arc::ptr_eq(rows[0][0].as_series().unwrap(), &s));
}

#[test]
fn series_are_not_stored_in_lists_or_maps() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let s = series(3, 0.0);
    for q in ["CREATE (:N {p: [$s]})", "CREATE (:N {p: {a: $s}})"] {
        assert!(matches!(query(&db, q, &[("s", &s)]), Err(Error::Type(_))), "{q}");
    }
    let rows = run(&db, "RETURN [$s, 1][0], {a: $s}.a", &[("s", &s)]);
    assert!(rows[0].iter().all(|v| v.as_series() == Some(&s)));
}

#[test]
fn operators_and_functions() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let (s, t) = (series(3, 0.0), series(3, 1.0));
    let params = [("s", &s), ("t", &t)];
    let shown = |q: &str| -> Vec<String> { run(&db, q, &params)[0].iter().map(ToString::to_string).collect() };
    assert_eq!(shown("RETURN $s = $s, $s = $t, $s <> $t, $s = 1, $s = null"), ["true", "false", "true", "false", "null"]);
    assert_eq!(shown("RETURN $s < $t, $s >= $s, $s < 1"), ["null", "null", "null"]);
    assert_eq!(shown("RETURN valueType($s), $s IN [$t, $s]"), ["\"SERIES NOT NULL\"", "true"]);
    assert_eq!(
        shown("RETURN $s"),
        ["series(close, volume: 3 points, 2023-11-14T22:13:20Z to 2023-11-14T22:15:20Z)"]
    );
    assert_eq!(shown("UNWIND [$s, $t, $s] AS x RETURN count(DISTINCT x), min(x) = $s, max(x) = $t"), ["2", "true", "true"]);
    assert_eq!(shown("RETURN size($s)"), ["3"]);
    assert_eq!(
        shown("RETURN $s + 1 = $s, $s * 2 / 2 = $s, $s + $t = $t + $s"),
        ["false", "true", "true"]
    );
    for q in [
        "RETURN $s.close",
        "RETURN $s + 'x'",
        "RETURN toString($s)",
        "RETURN $s[0]",
        "RETURN length($s)",
    ] {
        assert!(query(&db, q, &params).is_err(), "{q}");
    }
    run(&db, "CREATE (:N {p: $s})", &params);
    let types = run(&db, "CALL db.schema.nodeTypeProperties() YIELD propertyTypes RETURN propertyTypes[0]", &[]);
    assert_eq!(types[0][0].as_str(), Some("Series"));
}

/// Indexes skip series; every query must find them all the same.
#[test]
fn indexes_skip_series() {
    on_every_store(|kind, db, reopen| {
        let (s, t) = (series(100, 0.0), series(100, 1.0));
        let params = [("s", &s), ("t", &t)];
        // Some before the indexes and some after them.
        run(&db, "CREATE (:N {id: 1, p: $s}), (:N {id: 2, p: 5}), (:N {id: 3})", &params);
        run(&db, "CREATE INDEX FOR (n:N) ON (n.p)", &[]);
        run(&db, "CREATE INDEX FOR (n:N) ON (n.q, n.p)", &[]);
        run(&db, "CREATE INDEX FOR ()-[r:R]-() ON (r.p)", &[]);
        run(&db, "CREATE (:N {id: 4, p: $t, q: 1}), (:N {id: 5, p: 'x', q: 1})", &params);
        run(&db, "MATCH (a:N {id: 1}), (b:N {id: 2}) CREATE (a)-[:R {id: 1, p: $s}]->(b), (a)-[:R {id: 2, p: 7}]->(b)", &params);

        let entries = |db: &Db, entity, label: &str, keys: &[&str]| {
            let keys: Vec<String> = keys.iter().map(ToString::to_string).collect();
            db.read(|g| g.schema_index_stats(entity, label, &keys)).unwrap().entries
        };
        let check = |db: &Db| {
            assert_eq!(entries(db, IndexEntity::Node, "N", &["p"]), 2, "{kind}");
            assert_eq!(entries(db, IndexEntity::Node, "N", &["q", "p"]), 1, "{kind}");
            assert_eq!(entries(db, IndexEntity::Relationship, "R", &["p"]), 1, "{kind}");
            let found = |q: &str, want: &[i64]| assert_eq!(ints(db, q, &params), want, "{kind}: {q}");
            found("MATCH (n:N {p: $s}) RETURN n.id", &[1]);
            found("MATCH (n:N) WHERE n.p = $t RETURN n.id", &[4]);
            found("MATCH (n:N) WHERE n.p IN [5, $s] RETURN n.id ORDER BY n.id", &[1, 2]);
            found("MATCH (n:N) WHERE n.p IN [$t, null, 'x'] RETURN n.id ORDER BY n.id", &[4, 5]);
            found("MATCH (n:N {q: 1, p: $t}) RETURN n.id", &[4]);
            found("MATCH (n:N {q: 1, p: $s}) RETURN n.id", &[]);
            found("MATCH ()-[r:R {p: $s}]->() RETURN r.id", &[1]);
            found("MATCH (n:N) WHERE n.p IS NOT NULL RETURN n.id ORDER BY n.id", &[1, 2, 4, 5]);
            // Read from the index in order, where it can be.
            found("MATCH (n:N) RETURN n.id ORDER BY n.p LIMIT 10", &[1, 4, 5, 2, 3]);
            found("MATCH (n:N) RETURN n.id ORDER BY n.p DESC LIMIT 10", &[3, 2, 5, 4, 1]);
        };
        check(&db);
        let db = reopen(db);
        check(&db);
        if kind == "persistent" {
            let report = db.check().unwrap();
            assert!(report.errors.is_empty(), "{:?}", report.errors);
        }

        // MERGE finds a series instead of creating another node.
        run(&db, "MERGE (n:N {p: $s}) SET n.id = 1", &params);
        assert_eq!(ints(&db, "MATCH (n:N) RETURN count(n)", &[]), [5], "{kind}");
        // From a series to a number, back, and deleted.
        run(&db, "MATCH (n:N {id: 1}) SET n.p = 5", &[]);
        assert_eq!(ints(&db, "MATCH (n:N {p: 5}) RETURN n.id ORDER BY n.id", &[]), [1, 2], "{kind}");
        run(&db, "MATCH (n:N {id: 2}) SET n.p = $t", &params);
        assert_eq!(ints(&db, "MATCH (n:N {p: 5}) RETURN n.id", &[]), [1], "{kind}");
        run(&db, "MATCH (n:N) WHERE n.p = $t DETACH DELETE n", &params);
        assert_eq!(ints(&db, "MATCH (n:N) RETURN n.id ORDER BY n.p LIMIT 10", &[]), [5, 1, 3], "{kind}");
        assert_eq!(entries(&db, IndexEntity::Node, "N", &["p"]), 2, "{kind}");
    });
}

#[test]
fn constraints_hold_for_series() {
    on_every_store(|kind, db, reopen| {
        let (s, copy, t) = (series(50, 0.0), series(50, 0.0), series(50, 1.0));
        let params = [("s", &s), ("copy", &copy), ("t", &t)];
        let refused = |db: &Db, q: &str| {
            let e = query(db, q, &params).expect_err(q);
            assert!(matches!(e, Error::Constraint(_)), "{kind}: {q}: {e}");
            e.to_string()
        };
        run(&db, "CREATE CONSTRAINT u FOR (n:U) REQUIRE n.p IS UNIQUE", &[]);
        run(&db, "CREATE CONSTRAINT k FOR (n:K) REQUIRE (n.id, n.p) IS NODE KEY", &[]);
        run(&db, "CREATE CONSTRAINT x FOR (n:X) REQUIRE n.p IS NOT NULL", &[]);
        run(&db, "CREATE CONSTRAINT f FOR (n:F) REQUIRE n.p IS :: FLOAT", &[]);
        run(&db, "CREATE (:U {p: $s}), (:U {p: $t}), (:U {p: 1}), (:K {id: 1, p: $s}), (:K {id: 2, p: $s}), (:X {p: $s})", &params);
        let db = reopen(db);
        let e = refused(&db, "CREATE (:U {p: $copy})");
        assert!(e.contains("p = series(close, volume: 50 points"), "{e}");
        refused(&db, "MATCH (n:U {p: 1}) SET n.p = $copy");
        refused(&db, "CREATE (:K {id: 1, p: $copy})");
        refused(&db, "CREATE (:K {id: 3})");
        refused(&db, "MATCH (n:X) REMOVE n.p");
        let e = refused(&db, "CREATE (:F {p: $s})");
        assert!(e.contains("of type SERIES"), "{e}");
        assert_eq!(ints(&db, "MATCH (n:U) RETURN count(n)", &[]), [3], "{kind}");

        // Existing data is checked too.
        run(&db, "CREATE (:V {p: $s}), (:V {p: $copy})", &params);
        refused(&db, "CREATE CONSTRAINT v FOR (n:V) REQUIRE n.p IS UNIQUE");
        if kind == "persistent" {
            let report = db.check().unwrap();
            assert!(report.errors.is_empty(), "{:?}", report.errors);
        }
    });
}

/// Series that differ only in a time between the first and the last are not the same.
#[test]
fn distinct_and_grouping_tell_times_apart() {
    let series = |middle: i64| {
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for t in [0, middle, 100] {
            b.push(t, &[1.0]).unwrap();
        }
        Value::from(b.finish().unwrap())
    };
    let list = Value::list(vec![series(5), series(6), series(5)]);
    let params = std::collections::BTreeMap::from([("l".to_string(), list)]);
    let db = graphbuff::Database::in_memory();
    let count = |q: &str| db.execute_with_params(q, &params).unwrap().rows.len();
    assert_eq!(count("UNWIND $l AS s RETURN DISTINCT s"), 2);
    assert_eq!(count("UNWIND $l AS s RETURN s, count(*)"), 2);
}
