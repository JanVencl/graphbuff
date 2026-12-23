//! Changing and reading a part of a stored series: the procedures `ts.append` and
//! `ts.deleteRange` and the function `ts.range`, in all storage modes.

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
        // A range is what a slice of the whole gives, also when the property is sliced.
        let last = model.iter().flatten().last().map_or(0, |(t, _)| *t);
        let mut end = || Value::Int(rng.below(last as u64 + 2) as i64);
        let ends = BTreeMap::from([("from".to_string(), end()), ("to".to_string(), end())]);
        for db in &stores {
            let q = "MATCH (a:A) WITH a, a.s AS s, {unit: 'ns'} AS o \
                     RETURN [ts.range(a, 's', $from, $to, o), ts.range(a, 's', null, $to, o), ts.range(a, 's', $from, null, o)], \
                     [ts.slice(a.s, $from, $to, o), ts.slice(a.s, null, $to, o), ts.slice(a.s, $from, null, o)], \
                     [ts.slice(s, $from, $to, o), ts.slice(s, null, $to, o), ts.slice(s, $from, null, o)]";
            let r = db.execute_with_params(q, &ends).unwrap().rows.remove(0);
            assert!(
                r[0] == r[2] && r[1] == r[2],
                "seed {seed}, round {round}: other ranges"
            );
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

/// `ts.range` gives what `ts.slice` does, errors too.
#[test]
fn ranges() {
    let dir = TempDir::new("ranges");
    for db in dir.all() {
        run(
            &db,
            "CREATE (a:A {i: 1, s: ts.create([date('2024-01-01'), date('2024-01-02'), date('2024-01-03')], {x: [1, 2, 3], y: [4, null, 6]}, {timezone: 'Europe/Prague'})})\
             -[:R {s: ts.create([1, 2, 3], [1, 2, 3], {unit: 's'})}]->(a)",
        );
        for args in [
            "null",
            "null, null",
            "date('2024-01-02')",
            "date('2024-01-02'), date('2024-01-03')",
            "null, localdatetime('2024-01-02T00:00:01')",
            "datetime('2024-01-01T23:00Z'), null",
            "datetime('2024-01-01T23:00:01Z'), null",
            "1704150000, null, {unit: 's'}",
            "date('2024-01-03'), date('2024-01-01')",
            "date('9999-01-01')",
            "date('0001-01-01'), date('9999-01-01')",
            "null, date('0001-01-01')",
        ] {
            let q = format!(
                "MATCH (a:A)-[r:R]->() WITH a, r, a.s AS s, r.s AS t \
                 RETURN ts.range(a, 's', {args}), ts.slice(a.s, {args}), ts.slice(s, {args}), \
                        ts.range(r, 's', {args}), ts.slice(r.s, {args}), ts.slice(t, {args})"
            );
            let r = run(&db, &q).rows.remove(0);
            assert!(r[0].as_series().is_some() && r[3].as_series().is_some());
            assert!(r[0] == r[2] && r[1] == r[2], "{args}: {r:?}");
            assert!(r[3] == r[5] && r[4] == r[5], "{args}: {r:?}");
        }
        for null in [
            "ts.range(null, 's', null)",
            "ts.range(a, null, null)",
            "ts.range(a, 'none', date())",
            "ts.slice(a.none, date())",
        ] {
            assert_eq!(
                rows(&db, &format!("MATCH (a:A) RETURN {null}")),
                ["null"],
                "{null}"
            );
        }
        for (call, message) in [
            (
                "ts.range(a, 'i', null)",
                "TypeError: property `i` of node 0 is not a SERIES but INTEGER",
            ),
            (
                "ts.range(a.s, 's', null)",
                "TypeError: ts.range(): the entity must be a node or a relationship, not SERIES",
            ),
            (
                "ts.range(a, 1, null)",
                "TypeError: ts.range(): the property key must be a string, not INTEGER",
            ),
            (
                "ts.range(a, 's')",
                "SemanticError: ts.range() expects 3 to 5 argument(s), got 2",
            ),
            (
                "ts.range(a, 's', 1)",
                "RuntimeError: ts.range(): `from` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
            ),
            (
                "ts.range(null, 's', 1)",
                "RuntimeError: ts.range(): `from` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
            ),
            (
                "ts.range(a, 's', null, 'x')",
                "TypeError: ts.range(): `to` is a string; convert it with datetime()",
            ),
            (
                "ts.slice(a.i, 1)",
                "TypeError: ts.slice(): the series must be a SERIES, not INTEGER",
            ),
            (
                "ts.slice(a.s, 1)",
                "RuntimeError: ts.slice(): `from` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
            ),
            (
                "ts.slice(a.s, null, 'x')",
                "TypeError: ts.slice(): `to` is a string; convert it with datetime()",
            ),
        ] {
            fails(&db, &format!("MATCH (a:A) RETURN {call}"), message);
        }
        for call in ["ts.range(a, 's', null)", "ts.slice(a.s, null)"] {
            let q = format!("MATCH (a:A) DETACH DELETE a RETURN {call}");
            fails(
                &db,
                &q,
                "RuntimeError: the node was deleted in this transaction",
            );
        }
    }
}

/// A transaction sees its own changes, and nobody else does.
#[test]
fn ranges_in_a_transaction() {
    let dir = TempDir::new("range-tx");
    for db in dir.all() {
        run(
            &db,
            "CREATE (:A {s: ts.create(range(0, 5000), range(0, 5000), {unit: 's'})})",
        );
        let q = "MATCH (a:A) RETURN size(ts.range(a, 's', 4990, null, {unit: 's'})), size(ts.slice(a.s, 4990, null, {unit: 's'}))";
        // In one query.
        let both = "MATCH (a:A) CALL ts.append(a, 's', {time: 5001, value: 1}, {unit: 's'}) YIELD added \
                    RETURN size(ts.range(a, 's', 4990, null, {unit: 's'})) / (added - 1)";
        assert!(db.execute(both).is_err());
        let mut tx = db.begin().unwrap();
        tx.execute(&both.replace(" / (added - 1)", " AS n"))
            .unwrap();
        let shown = |r: QueryResult| format!("{} {}", r.rows[0][0], r.rows[0][1]);
        assert_eq!(shown(tx.execute(q).unwrap()), "12 12");
        assert_eq!(shown(run(&db, q)), "11 11");
        tx.commit().unwrap();
        assert_eq!(shown(run(&db, q)), "12 12");
    }
}

/// The pages of a long series that a query needs: those without which it fails.
#[test]
fn ranges_read_only_their_pages() {
    const PAGE: usize = 8192;
    let dir = TempDir::new("pages");
    let mut b = SeriesBuilder::new(["v"]).unwrap();
    for t in 0..30_000u64 {
        // Hardly compresses.
        let v = (t.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 3) as f64 / 7.0;
        b.push(t as i64, &[v]).unwrap();
    }
    let s = BTreeMap::from([("s".to_string(), Value::from(b.finish().unwrap()))]);
    let file = dir.0.join("p").join("series.db");
    {
        let db = dir.persistent();
        db.execute_with_params("CREATE (:Stock {symbol: 'A', prices: $s})", &s)
            .unwrap();
        run(&db, "CREATE INDEX FOR (s:Stock) ON (s.symbol)");
    }
    let good = fs::read(&file).unwrap();
    let pages = good.len() / PAGE;
    assert!(pages > 20);
    let ends = "15000, 15100, {unit: 'ns'}";
    // Through every way that a query can run, and what the whole series takes.
    let queries = [
        (
            2,
            format!("MATCH (s:Stock {{symbol: 'A'}}) RETURN ts.range(s, 'prices', {ends})"),
        ),
        (
            2,
            format!("MATCH (s:Stock {{symbol: 'A'}}) RETURN ts.slice(s.prices, {ends})"),
        ),
        (
            2,
            format!(
                "MATCH (s:Stock) WHERE size(ts.range(s, 'prices', {ends})) = 100 RETURN s.symbol"
            ),
        ),
        (
            2,
            format!(
                "MATCH (s:Stock) WITH s, ts.range(s, 'prices', {ends}) AS r ORDER BY s.symbol RETURN ts.last(r)"
            ),
        ),
        (
            2,
            format!(
                "MATCH (s:Stock) RETURN s.symbol, collect(ts.last(ts.range(s, 'prices', {ends})))"
            ),
        ),
        (
            2,
            format!("MATCH (s:Stock) RETURN max(size(ts.slice(s.prices, {ends})))"),
        ),
        (
            2,
            format!("MATCH (s:Stock) RETURN DISTINCT size(ts.range(s, 'prices', {ends}))"),
        ),
        (
            2,
            format!(
                "MATCH (s:Stock) CALL (s) {{ RETURN ts.range(s, 'prices', {ends}) AS r }} RETURN size(r)"
            ),
        ),
        (
            2,
            format!(
                "MATCH (s:Stock) UNWIND ts.toRows(ts.range(s, 'prices', {ends})) AS p RETURN avg(p.v)"
            ),
        ),
        (
            1,
            "MATCH (s:Stock) RETURN ts.range(s, 'prices', 29999, null, {unit: 'ns'})".to_string(),
        ),
        (
            0,
            "MATCH (s:Stock) RETURN ts.range(s, 'prices', date('9999-01-01'))".to_string(),
        ),
        (pages, "MATCH (s:Stock) RETURN size(s.prices)".to_string()),
    ];
    let mut read = vec![0; queries.len()];
    for page in 0..pages {
        let mut bytes = good.clone();
        bytes[page * PAGE + 20] ^= 1;
        fs::write(&file, bytes).unwrap();
        let db = dir.persistent();
        for ((_, q), read) in queries.iter().zip(&mut read) {
            match db.execute(q) {
                Ok(_) => {}
                Err(e) if e.to_string().contains("damaged") => *read += 1,
                Err(e) => panic!("{q}: {e}"),
            }
        }
    }
    for ((most, q), read) in queries.iter().zip(read) {
        let least = (*most).min(1);
        assert!(
            read >= least && read <= *most,
            "{q}: {read} of {pages} pages"
        );
    }
}
