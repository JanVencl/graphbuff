//! The procedures `ts.append` and `ts.deleteRange`, in all storage modes.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use graphbuff::{
    BoxedStore, Database, Error, QueryResult, ResultValue, Series, SeriesBuilder, StorageMode,
    Value,
};

type Db = Database<BoxedStore>;

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!(
            "graphbuff-series-write-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        TempDir(dir)
    }

    fn hybrid(&self) -> Db {
        Database::open(StorageMode::hybrid(self.0.join("h"))).unwrap()
    }

    fn persistent(&self) -> Db {
        Database::open(StorageMode::persistent(self.0.join("p"))).unwrap()
    }

    fn all(&self) -> [Db; 3] {
        let memory = Database::open(StorageMode::InMemory).unwrap();
        [memory, self.hybrid(), self.persistent()]
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[track_caller]
fn run(db: &Db, q: &str) -> QueryResult {
    db.execute(q).unwrap_or_else(|e| panic!("`{q}`: {e}"))
}

#[track_caller]
fn rows(db: &Db, q: &str) -> Vec<String> {
    let text = |r: &Vec<ResultValue>| {
        let values: Vec<String> = r.iter().map(ToString::to_string).collect();
        values.join(", ")
    };
    run(db, q).rows.iter().map(text).collect()
}

#[track_caller]
fn fails(db: &Db, q: &str, message: &str) {
    let e = db.execute(q).expect_err(q);
    assert_eq!(e.to_string(), message, "{q}");
}

/// Seconds and values of the series `s` of the only `:A`.
#[track_caller]
fn stored(db: &Db) -> String {
    let q = "MATCH (a:A) RETURN [t IN ts.times(a.s) | t.epochSeconds] AS t, \
             CASE WHEN a.s IS NULL THEN null ELSE [c IN ts.columns(a.s) | [c, ts.values(a.s, c)]] END AS v";
    rows(db, q).remove(0)
}

#[test]
fn appends_and_counts() {
    let dir = TempDir::new("append");
    for db in dir.all() {
        run(&db, "CREATE (:A {i: 1})");
        let append = |points: &str| {
            let q = format!(
                "MATCH (a:A) CALL ts.append(a, 's', {points}, {{unit: 's'}}) YIELD added, replaced RETURN added, replaced"
            );
            let r = run(&db, &q);
            assert_eq!(r.stats.properties_set, 1, "{q}");
            rows(&db, "MATCH (a:A) RETURN a.i");
            r.rows[0]
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        // The first makes the series: a list of rows, one row, lists by column.
        assert_eq!(append("[{time: 10, x: 1}, {time: 20, x: 2}]"), "2, 0");
        assert_eq!(append("{time: 15, x: 5}"), "1, 0");
        assert_eq!(append("{time: [20, 30], x: [9, 3]}"), "1, 1");
        assert_eq!(
            stored(&db),
            r#"[10, 15, 20, 30], [["x", [1.0, 5.0, 9.0, 3.0]]]"#
        );
        // A gap hides no value, and its point counts.
        assert_eq!(append("[{time: 10, x: null}, {time: 40, x: null}]"), "1, 1");
        // Two points at one time are one.
        assert_eq!(append("[{time: 50, x: 1}, {time: 50, x: 2}]"), "1, 0");
        // Another column.
        assert_eq!(append("{time: 50, y: 7}"), "0, 1");
        assert_eq!(
            stored(&db),
            r#"[10, 15, 20, 30, 40, 50], [["x", [1.0, 5.0, 9.0, 3.0, null, 2.0]], ["y", [null, null, null, null, null, 7.0]]]"#
        );
        // A series.
        run(
            &db,
            "MATCH (a:A) CALL ts.append(a, 's', ts.create([60], {y: [1]}, {unit: 's'})) YIELD added RETURN added",
        );
        assert_eq!(rows(&db, "MATCH (a:A) RETURN size(a.s)"), ["7"]);
    }
}

#[test]
fn nothing_to_append() {
    let dir = TempDir::new("nothing");
    for db in dir.all() {
        run(&db, "CREATE (:A)");
        for call in [
            "ts.append(null, 's', {time: 1, x: 1}, {unit: 's'})",
            "ts.append(a, 's', null)",
            "ts.append(a, 's', [])",
        ] {
            let q =
                format!("MATCH (a:A) CALL {call} YIELD added, replaced RETURN added + replaced");
            let r = run(&db, &q);
            assert_eq!(r.rows[0][0].to_string(), "0", "{call}");
            assert_eq!(r.stats.properties_set, 0);
        }
        for call in [
            "ts.deleteRange(null, 's', null, null)",
            "ts.deleteRange(a, 's', null, null)",
            "ts.deleteRange(a, 's', datetime(), date())",
        ] {
            let q = format!("MATCH (a:A) CALL {call} YIELD removed RETURN removed");
            let r = run(&db, &q);
            assert_eq!(r.rows[0][0].to_string(), "0", "{call}");
            assert_eq!(r.stats.properties_set, 0);
        }
        assert_eq!(rows(&db, "MATCH (a:A) RETURN keys(a)"), ["[]"]);
        // Columns without points make a series without points.
        run(
            &db,
            "MATCH (a:A) CALL ts.append(a, 's', [], {columns: ['x']}) YIELD added RETURN added",
        );
        assert_eq!(stored(&db), r#"[], [["x", []]]"#);
    }
}

#[test]
fn deletes_ranges() {
    let dir = TempDir::new("delete");
    for db in dir.all() {
        run(
            &db,
            "CREATE (a:A {s: ts.create(range(0, 9), range(0, 9), {unit: 's'})})-[:R {s: ts.create([1, 2], [1, 2], {unit: 's'})}]->(a)",
        );
        let delete = |range: &str| {
            let q = format!(
                "MATCH (a:A) CALL ts.deleteRange(a, 's', {range}) YIELD removed RETURN removed"
            );
            let r = run(&db, &q);
            let removed = r.rows[0][0].to_string();
            assert_eq!(r.stats.properties_set, usize::from(removed != "0"), "{q}");
            removed
        };
        assert_eq!(delete("3, 5, {unit: 's'}"), "2");
        assert_eq!(delete("3, 5, {unit: 's'}"), "0");
        assert_eq!(delete("null, datetime({epochSeconds: 2})"), "2");
        assert_eq!(delete("localdatetime('1970-01-01T00:00:08'), null"), "2");
        assert_eq!(
            stored(&db),
            r#"[2, 5, 6, 7], [["value", [2.0, 5.0, 6.0, 7.0]]]"#
        );
        // Times that no series can have.
        assert_eq!(delete("date('9999-01-01'), null"), "0");
        assert_eq!(delete("null, date('0001-01-01')"), "0");
        // The columns stay when all points go.
        assert_eq!(delete("date('0001-01-01'), date('9999-01-01')"), "4");
        assert_eq!(stored(&db), r#"[], [["value", []]]"#);
        let q = "MATCH ()-[r:R]->() CALL ts.deleteRange(r, 's', null, 2, {unit: 's'}) YIELD removed RETURN removed, size(r.s)";
        assert_eq!(rows(&db, q), ["1, 1"]);
        let q = "MATCH ()-[r:R]->() CALL ts.append(r, 's', {time: 2, value: 3}, {unit: 's'}) YIELD replaced RETURN replaced, ts.values(r.s)";
        assert_eq!(rows(&db, q), ["1, [3.0]"]);
    }
}

/// Dates and local times are those of the stored series.
#[test]
fn time_zones() {
    let dir = TempDir::new("zones");
    for db in dir.all() {
        run(
            &db,
            "CREATE (:A {s: ts.create([date('2024-01-01')], [1], {timezone: 'Europe/Prague'})})",
        );
        run(
            &db,
            "MATCH (a:A) CALL ts.append(a, 's', {time: date('2024-01-02'), value: 2}) YIELD added RETURN added",
        );
        assert_eq!(
            rows(&db, "MATCH (a:A) RETURN [t IN ts.times(a.s) | toString(t)]"),
            [
                r#"["2024-01-01T00:00+01:00[Europe/Prague]", "2024-01-02T00:00+01:00[Europe/Prague]"]"#
            ]
        );
        let q = "MATCH (a:A) CALL ts.deleteRange(a, 's', date('2024-01-02'), null) YIELD removed RETURN removed";
        assert_eq!(rows(&db, q), ["1"]);
        for points in [
            "{time: date('2024-01-02'), value: 2}, {timezone: 'Asia/Tokyo'}",
            "ts.create([date('2024-01-02')], [2], {timezone: 'Asia/Tokyo'})",
        ] {
            let e = db
                .execute(&format!(
                    "MATCH (a:A) CALL ts.append(a, 's', {points}) YIELD added RETURN added"
                ))
                .unwrap_err()
                .to_string();
            assert!(e.contains("time zone"), "{e}");
        }
        assert_eq!(rows(&db, "MATCH (a:A) RETURN size(a.s)"), ["1"]);
    }
}

/// A column that `call` gives.
fn column(call: &str) -> &'static str {
    match call.starts_with("ts.append") {
        true => "added",
        false => "removed",
    }
}

#[test]
fn errors_change_nothing() {
    let dir = TempDir::new("errors");
    for db in dir.all() {
        run(
            &db,
            "CREATE (a:A {i: 1, s: ts.create([1], {x: [1]}, {unit: 's'})})-[:R]->(a)",
        );
        for (call, message) in [
            (
                "ts.append(a, 'i', {time: datetime(), x: 1})",
                "TypeError: property `i` of node 0 is not a SERIES but INTEGER",
            ),
            (
                "ts.deleteRange(a, 'i', null, null)",
                "TypeError: property `i` of node 0 is not a SERIES but INTEGER",
            ),
            (
                "ts.append(a, null, {time: datetime(), x: 1})",
                "TypeError: ts.append(): the property key must be a string, not NULL",
            ),
            (
                "ts.append(1, 's', null)",
                "TypeError: ts.append(): the entity must be a node or a relationship, not INTEGER",
            ),
            (
                "ts.deleteRange({}, 's', null, null)",
                "TypeError: ts.deleteRange(): the entity must be a node or a relationship, not MAP",
            ),
            (
                "ts.append(a, 's', 5)",
                "TypeError: ts.append(): the points must be a series, a map or a list of maps, not INTEGER",
            ),
            (
                "ts.append(a, 's', a.s, {unit: 's'})",
                "RuntimeError: ts.append(): option `unit` is for rows and lists, and the points are a series already",
            ),
            (
                "ts.append(a, 's', {time: [datetime()]})",
                "RuntimeError: ts.append(): the points have no column, only the time key `time`",
            ),
            (
                "ts.append(a, 's', {time: [datetime()], x: 1})",
                "TypeError: ts.append(): column `x` must be a list of numbers, not INTEGER",
            ),
            (
                "ts.append(a, 's', {time: [datetime()], x: [1]}, {columns: ['y']})",
                "RuntimeError: ts.append(): there is no column `y`",
            ),
        ] {
            fails(
                &db,
                &format!("MATCH (a:A) CALL {call} YIELD {} RETURN 1", column(call)),
                message,
            );
        }
        for call in [
            "ts.append(a, 's', [{time: datetime(), x: 'a'}])",
            "ts.append(a, 's', {x: 1})",
            "ts.append(a, 's', {time: 1, x: 1})",
            "ts.append(a, 's', {time: [datetime()], x: [1, 2]})",
            "ts.append(a, 's', {time: datetime(), x: 1}, {other: 1})",
            "ts.deleteRange(a, 's', 1, 2)",
            "ts.deleteRange(a, 's', 'x', 2)",
            "ts.deleteRange(a, 's', null)",
            // The first row is taken back too.
            "ts.append(a, 's', {time: datetime(), x: 1}) YIELD added CALL ts.append(a, 'i', {time: datetime(), x: 1})",
        ] {
            let e = db
                .execute(&format!(
                    "MATCH (a:A) CALL {call} YIELD {} RETURN 1",
                    column(call)
                ))
                .expect_err(call);
            assert!(!e.to_string().contains("YIELD"), "{e}");
        }
        for deleted in [
            "ts.append(a, 's', {time: datetime(), x: 1})",
            "ts.deleteRange(a, 's', null, null)",
        ] {
            let q = format!(
                "MATCH (a:A) DETACH DELETE a WITH a CALL {deleted} YIELD {} RETURN 1",
                column(deleted)
            );
            let e = db.execute(&q).expect_err(&q).to_string();
            assert!(e.contains("deleted"), "{e}");
        }
        assert_eq!(stored(&db), r#"[1], [["x", [1.0]]]"#);
    }
}

/// Each row sees what those before it did, as does the rest of the query.
#[test]
fn several_rows_for_one_series() {
    let dir = TempDir::new("rows");
    for db in dir.all() {
        run(&db, "CREATE (:A)");
        let q = "MATCH (a:A) UNWIND [1, 2, 2, 3] AS t \
                 CALL ts.append(a, 's', {time: t, x: t}, {unit: 's'}) YIELD added, replaced \
                 RETURN added, replaced, size(a.s)";
        let r = run(&db, q);
        assert_eq!(r.stats.properties_set, 4);
        let counts: Vec<String> = r
            .rows
            .iter()
            .map(|r| format!("{} {}", r[0], r[1]))
            .collect();
        assert_eq!(counts, ["1 0", "1 0", "0 1", "1 0"]);
        let q = "MATCH (a:A) UNWIND [1, 1, 3] AS t \
                 CALL ts.deleteRange(a, 's', t, t + 1, {unit: 's'}) YIELD removed \
                 WITH a, collect(removed) AS removed RETURN removed, size(a.s)";
        assert_eq!(rows(&db, q), ["[1, 0, 1], 1"]);
        // One plan, other parameters.
        for t in 10..13 {
            let params = BTreeMap::from([("t".to_string(), Value::Int(t))]);
            let q = "MATCH (a:A) CALL ts.append(a, 's', {time: $t, x: 1}, {unit: 's'}) YIELD added RETURN added";
            let r = db.execute_with_params(q, &params).unwrap();
            assert_eq!(r.rows[0][0].to_string(), "1");
        }
        assert_eq!(rows(&db, "MATCH (a:A) RETURN size(a.s)"), ["4"]);
    }
}

#[test]
fn is_a_write() {
    let dir = TempDir::new("access");
    let append = "MATCH (a:A) CALL ts.append(a, 's', {time: 9, x: 1}, {unit: 's'}) YIELD added";
    let delete = "MATCH (a:A) CALL ts.deleteRange(a, 's', null, null) YIELD removed";
    for db in dir.all() {
        run(
            &db,
            "CREATE (:A {s: ts.create([1], {x: [1]}, {unit: 's'})})",
        );
        for q in [append, delete] {
            let q = &format!("{q} RETURN 1");
            assert!(db.writes(&graphbuff::cypher::parse(q).unwrap()));
            db.set_read_only(true);
            assert!(matches!(db.execute(q), Err(Error::Forbidden(_))));
            db.set_read_only(false);
            assert!(db.explain(q).unwrap().contains("ProcedureCall ts."));
            // Rolled back, by hand and by an error later on.
            let mut tx = db.begin().unwrap();
            tx.execute(q).unwrap();
            let size = tx.execute("MATCH (a:A) RETURN size(a.s)").unwrap();
            assert_ne!(size.rows[0][0].to_string(), "1");
            tx.rollback();
            assert!(db.execute(&format!("{q} / 0")).is_err());
            assert_eq!(stored(&db), r#"[1], [["x", [1.0]]]"#);
        }
        run(
            &db,
            "MATCH (a:A) CALL { WITH a CALL ts.append(a, 's', {time: 9, x: 1}, {unit: 's'}) YIELD added RETURN added } IN TRANSACTIONS RETURN added",
        );
        assert_eq!(stored(&db), r#"[1, 9], [["x", [1.0, 1.0]]]"#);
    }
}

#[test]
fn constraints_hold() {
    let dir = TempDir::new("constraints");
    for db in dir.all() {
        run(&db, "CREATE CONSTRAINT FOR (a:A) REQUIRE a.s IS :: INTEGER");
        run(&db, "CREATE (:A)");
        let append = |key: &str| {
            db.execute(&format!("MATCH (a:A) CALL ts.append(a, '{key}', {{time: datetime(), x: 1}}) YIELD added RETURN added"))
        };
        assert!(matches!(append("s"), Err(Error::Constraint(_))));
        assert!(append("t").is_ok());
        assert_eq!(rows(&db, "MATCH (a:A) RETURN keys(a)"), [r#"["t"]"#]);
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Random changes through Cypher, in transactions that end either way and with the stores
/// opened again: all hold what a map does.
fn random(seed: u64) {
    let dir = TempDir::new(&format!("random-{seed}"));
    let rng = &mut Rng(seed);
    let mut stores = dir.all();
    for db in &stores {
        run(db, "CREATE (:A)");
    }
    let mut model: Option<BTreeMap<i64, f64>> = None;
    for round in 0..60 {
        let before = model.clone();
        let mut txs: Vec<_> = stores.iter().map(|db| db.begin().unwrap()).collect();
        for _ in 0..1 + rng.below(4) {
            let last = model.iter().flatten().last().map_or(0, |(t, _)| *t);
            let mut time = || match rng.below(8) {
                0 => None,
                _ => Some(rng.below(last as u64 + 2) as i64),
            };
            let (from, to) = (time(), time());
            let inside = |t: i64| from.is_none_or(|from| t >= from) && to.is_none_or(|to| t < to);
            let mut params = BTreeMap::from([
                ("from".to_string(), from.map_or(Value::Null, Value::Int)),
                ("to".to_string(), to.map_or(Value::Null, Value::Int)),
            ]);
            let (q, want): (_, Vec<usize>) = if rng.below(3) == 0 {
                let len = model.as_ref().map_or(0, |m| m.len());
                if let Some(m) = &mut model {
                    m.retain(|t, _| !inside(*t));
                }
                let removed = len - model.as_ref().map_or(0, |m| m.len());
                (
                    "ts.deleteRange(a, 's', $from, $to, {unit: 'ns'}) YIELD removed RETURN removed",
                    vec![removed],
                )
            } else {
                let start = if rng.below(3) == 0 {
                    rng.below(last as u64 + 1) as i64
                } else {
                    last + 1
                };
                let count = [1, 3, 400, 2500][rng.below(4) as usize];
                let noise = rng.below(1 << 40) as f64 / 3.0;
                let point = |i: i64| (start + i * 2, noise * (i + 1) as f64);
                let m = model.get_or_insert_default();
                let len = m.len();
                m.extend((0..count).map(point));
                let added = m.len() - len;
                let points = match rng.below(2) {
                    0 => {
                        let mut b = SeriesBuilder::new(["x"]).unwrap();
                        for (t, x) in (0..count).map(point) {
                            b.push(t, &[x]).unwrap();
                        }
                        Value::from(b.finish().unwrap())
                    }
                    _ => Value::map(BTreeMap::from([
                        (
                            "time".into(),
                            Value::list((0..count).map(|i| Value::Int(point(i).0)).collect()),
                        ),
                        (
                            "x".into(),
                            Value::list((0..count).map(|i| Value::Float(point(i).1)).collect()),
                        ),
                    ])),
                };
                let options = match points {
                    Value::Series(_) => Value::Null,
                    _ => Value::map(BTreeMap::from([("unit".into(), Value::string("ns"))])),
                };
                params.extend([
                    ("points".to_string(), points),
                    ("options".to_string(), options),
                ]);
                let q = "ts.append(a, 's', $points, $options) YIELD added, replaced RETURN added, replaced";
                (q, vec![added, count as usize - added])
            };
            let want: Vec<String> = want.iter().map(ToString::to_string).collect();
            for tx in &mut txs {
                let r = tx
                    .execute_with_params(&format!("MATCH (a:A) CALL {q}"), &params)
                    .unwrap();
                let got: Vec<String> = r.rows[0].iter().map(ToString::to_string).collect();
                assert_eq!(got, want, "seed {seed}, round {round}: {q}");
            }
        }
        if rng.below(4) == 0 {
            txs.into_iter().for_each(|tx| tx.rollback());
            model = before;
        } else {
            txs.into_iter().for_each(|tx| tx.commit().unwrap());
        }
        if rng.below(8) == 0 {
            let [memory, hybrid, persistent] = stores;
            drop((hybrid, persistent));
            stores = [memory, dir.hybrid(), dir.persistent()];
        }
        for db in &stores {
            let got = run(db, "MATCH (a:A) RETURN a.s").rows.remove(0).remove(0);
            let got: Option<Arc<Series>> = match got {
                ResultValue::Series(s) => Some(s),
                _ => None,
            };
            let points = got.map(|s| {
                s.points()
                    .map(|p| (p.time(), p.value(0)))
                    .collect::<BTreeMap<_, _>>()
            });
            assert!(points == model, "seed {seed}, round {round}: other points");
        }
    }
    assert!(stores[2].check().unwrap().is_consistent());
}

#[test]
fn random_changes_as_a_map() {
    std::thread::scope(|s| {
        for seed in [3, 1234, 987_654_321] {
            s.spawn(move || random(seed));
        }
    });
}
