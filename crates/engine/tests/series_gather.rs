//! `ts.mergeAll`, `ts.sumAll` and `ts.avgAll`: one series of those in many rows.

use std::collections::BTreeMap;
use std::time::Duration;

use graphbuff::accounting::CountingAllocator;
use graphbuff::{
    BoxedStore, Database, Error, PersistentOptions, QueryOptions, ResultValue, StorageMode, json,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn memory() -> Database<BoxedStore> {
    Database::open(StorageMode::InMemory).unwrap()
}

/// The rows of `query`, each as JSON.
#[track_caller]
fn rows_of(db: &Database<BoxedStore>, query: &str) -> Vec<String> {
    let result = db.execute(query).unwrap_or_else(|e| panic!("{query}: {e}"));
    let text = |row: &Vec<ResultValue>| {
        let mut out = String::new();
        json::write_row(&mut out, row);
        out
    };
    result.rows.iter().map(text).collect()
}

/// Three rows: `a` at 1, 2, 3 (a gap at 2), `b` at 2, 3, 4, and one without a series.
const ROWS: &str = "UNWIND [ts.create([1, 2, 3], [1, null, 3], {unit: 's'}), null,
     ts.create([2, 3, 4], [10, 20, 30], {unit: 's'})] AS s ";

/// `<seconds>: <values>` of `call` over [`ROWS`].
#[track_caller]
fn gathered(call: &str) -> String {
    let q =
        format!("{ROWS} WITH {call} AS x RETURN [t IN ts.times(x) | t.epochSeconds], ts.values(x)");
    rows_of(&memory(), &q).remove(0)
}

#[track_caller]
fn fails(query: &str, message: &str) {
    let e = memory().execute(query).expect_err(query).to_string();
    assert!(e.contains(message), "{query}: {e}");
}

#[test]
fn what_happens_where_a_series_has_no_value() {
    // Every time is there, and none of the totals leaves out a series.
    let gap = "[[1,2,3,4],[null,null,23.0,null]]";
    assert_eq!(gathered("ts.sumAll(s)"), gap);
    assert_eq!(gathered("ts.sumAll(s, null)"), gap);
    assert_eq!(gathered("ts.sumAll(s, {missing: 'gap'})"), gap);
    assert_eq!(
        gathered("ts.sumAll(s, {missing: 'drop'})"),
        "[[2,3],[null,23.0]]"
    );
    assert_eq!(
        gathered("ts.sumAll(s, {missing: 'previous'})"),
        "[[1,2,3,4],[null,11.0,23.0,33.0]]"
    );
    assert_eq!(
        gathered("ts.sumAll(s, {missing: 'skip'})"),
        "[[1,2,3,4],[1.0,10.0,23.0,30.0]]"
    );
    assert_eq!(
        gathered("ts.avgAll(s)"),
        "[[1,2,3,4],[null,null,11.5,null]]"
    );
    assert_eq!(
        gathered("ts.avgAll(s, {missing: 'drop'})"),
        "[[2,3],[null,11.5]]"
    );
    assert_eq!(
        gathered("ts.avgAll(s, {missing: 'previous'})"),
        "[[1,2,3,4],[null,5.5,11.5,16.5]]"
    );
    assert_eq!(
        gathered("ts.avgAll(s, {missing: 'skip'})"),
        "[[1,2,3,4],[1.0,10.0,11.5,30.0]]"
    );
}

#[test]
fn merge_all_is_merge() {
    for options in [
        "",
        ", {}",
        ", {duplicates: 'first'}",
        ", {duplicates: 'avg'}",
        ", {duplicates: 'sum'}",
        ", {timezone: 'Europe/Prague'}",
    ] {
        let q = format!("{ROWS} RETURN ts.mergeAll(s{options}) = ts.merge(collect(s){options})");
        assert_eq!(rows_of(&memory(), &q), ["[true]"], "{options}");
    }
    assert_eq!(
        gathered("ts.mergeAll(s)"),
        "[[1,2,3,4],[1.0,10.0,20.0,30.0]]"
    );
    fails(
        &format!("{ROWS} RETURN ts.mergeAll(s, {{duplicates: 'error'}})"),
        "ts.mergeAll(): two series have a value of `value` at 1970-01-01T00:00:03Z",
    );
}

#[test]
fn rows_without_series_and_empty_groups() {
    let db = memory();
    for f in ["ts.mergeAll", "ts.sumAll", "ts.avgAll"] {
        let q = format!("UNWIND [null, null] AS s RETURN {f}(s)");
        assert_eq!(rows_of(&db, &q), ["[null]"]);
        assert_eq!(
            rows_of(&db, &format!("MATCH (n:None) RETURN {f}(n.s)")),
            ["[null]"]
        );
        assert!(rows_of(&db, &format!("MATCH (n:None) RETURN n.k, {f}(n.s)")).is_empty());
        // An empty series is there, and has no value at any time.
        let q = format!(
            "UNWIND [ts.create([], []), ts.create([date('2024-01-02')], [2])] AS s RETURN size({f}(s, {{}}))"
        );
        assert_eq!(rows_of(&db, &q), ["[1]"]);
    }
}

#[test]
fn columns_and_zones() {
    let db = memory();
    // Another order of the columns, whichever comes first.
    let a = "ts.select(ts.create([date('2024-01-02')], {x: [1], y: [2]}), ['y', 'x'])";
    let b = "ts.create([date('2024-01-02')], {x: [10], y: [20]})";
    for list in [format!("[{a}, {b}]"), format!("[{b}, {a}]")] {
        for f in ["ts.sumAll", "ts.mergeAll"] {
            let q = format!(
                "UNWIND {list} AS s RETURN ts.columns({f}(s)), ts.values({f}(s, null), 'x')[0] > 0"
            );
            assert_eq!(rows_of(&db, &q), [r#"[["x","y"],true]"#]);
        }
        let q = format!("UNWIND {list} AS s RETURN ts.values(ts.sumAll(s), 'y')");
        assert_eq!(rows_of(&db, &q), ["[[22.0]]"]);
    }
    // The same order stays.
    let q = format!("UNWIND [{a}, {a}] AS s RETURN ts.columns(ts.sumAll(s))");
    assert_eq!(rows_of(&db, &q), [r#"[["y","x"]]"#]);
    fails(
        "UNWIND [ts.create([date('2024-01-02')], {x: [1]}), ts.create([date('2024-01-02')], {y: [1]})] AS s RETURN ts.avgAll(s)",
        "ts.avgAll(): the series have different columns: some have `y` and others do not",
    );
    let zones = "UNWIND [ts.create([datetime('2024-01-02T00:00Z')], [1], {timezone: 'Europe/Prague'}), ts.create([datetime('2024-01-02T00:00Z')], [2]),
                         ts.create([datetime('2024-01-02T00:00Z')], [4], {timezone: 'Asia/Tokyo'})][..$n] AS s RETURN";
    let two = zones.replace("$n", "2");
    assert_eq!(
        rows_of(&db, &format!("{two} ts.info(ts.sumAll(s)).zone")),
        [r#"["Europe/Prague"]"#]
    );
    let three = zones.replace("$n", "3");
    fails(
        &format!("{three} ts.sumAll(s)"),
        "ts.sumAll(): the series have different time zones, Europe/Prague and Asia/Tokyo: option `timezone` must name the one to use",
    );
    let q = format!(
        "{three} ts.info(ts.sumAll(s, {{timezone: 'UTC'}})).zone, ts.values(ts.sumAll(s, {{timezone: 'UTC'}}))"
    );
    assert_eq!(rows_of(&db, &q), [r#"["UTC",[7.0]]"#]);
}

#[test]
fn errors_and_distinct() {
    fails(
        "RETURN ts.sumAll(1)",
        "ts.sumAll(): the series must be a SERIES, not INTEGER",
    );
    fails(
        "UNWIND [1] AS s RETURN ts.sumAll()",
        "expects one or two arguments",
    );
    fails(
        "UNWIND [1] AS s RETURN ts.sumAll(s, {}, 1)",
        "expects one or two arguments",
    );
    fails(
        &format!("{ROWS} RETURN ts.sumAll(s, {{missing: 'x'}})"),
        "ts.sumAll(): option `missing` must be one of 'gap', 'drop', 'previous', 'skip', not 'x'",
    );
    fails(
        &format!("{ROWS} RETURN ts.sumAll(s, {{how: 'x'}})"),
        "ts.sumAll(): unknown option `how`",
    );
    fails(
        &format!("{ROWS} RETURN ts.sumAll(ts.sumAll(s))"),
        "cannot be nested",
    );
    fails(
        "UNWIND ['gap', 'skip'] AS m RETURN ts.sumAll(ts.create([date('2024-01-02')], [1]), {missing: m})",
        "ts.sumAll(): the options must be the same in all rows of a group",
    );
    let twice = "UNWIND [1, 1, 2] AS v WITH ts.create([date('2024-01-02')], [v]) AS s RETURN";
    assert_eq!(
        rows_of(
            &memory(),
            &format!(
                "{twice} ts.values(ts.sumAll(DISTINCT s)), ts.values(ts.sumAll(s)), ts.values(ts.avgAll(DISTINCT s, {{missing: 'skip'}}))"
            )
        ),
        ["[[3.0],[4.0],[1.5]]"]
    );
}

/// Beside other aggregates, by group, from stored series, in every storage and with `LIMIT`.
#[test]
fn groups_of_stored_series() {
    let dir = std::env::temp_dir().join(format!("graphbuff-gather-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for mode in [
        StorageMode::InMemory,
        StorageMode::Persistent(PersistentOptions::new(&dir)),
    ] {
        let db = Database::open(mode).unwrap();
        db.execute(
            "UNWIND range(1, 5) AS p CREATE (f:Portfolio {name: 'P' + p})
             WITH f, p UNWIND range(1, 400) AS i
             CREATE (f)-[:HOLDS {shares: i}]->(:Stock {i: i, prices: ts.create(range(1, 50), {close: [t IN range(1, 50) | t + p], volume: [t IN range(1, 50) | 1]}, {unit: 's'})})",
        )
        .unwrap();
        // 1 + ... + 400 shares.
        let shares = 80200.0;
        let q = "MATCH (:Portfolio {name: 'P3'})-[h:HOLDS]->(s:Stock)
                 RETURN ts.sumAll(ts.select(s.prices, 'close') * h.shares) AS value";
        let r = db.execute(q).unwrap();
        let value = r.rows[0][0].as_series().unwrap().clone();
        assert_eq!(value.names(), ["close".into()]);
        let want: Vec<f64> = (1..=50).map(|t| shares * f64::from(t + 3)).collect();
        assert_eq!(value.values(0).collect::<Vec<_>>(), want);

        let q = "MATCH (p:Portfolio)-[h:HOLDS]->(s:Stock)
                 RETURN p.name AS name, count(*) AS n, ts.values(ts.sumAll(ts.select(s.prices, 'close') * h.shares))[0] AS first,
                        sum(h.shares) AS shares, ts.values(ts.avgAll(s.prices), 'close')[1] AS avg,
                        size(ts.mergeAll(s.prices)) AS points, size(collect(s.i)) AS ids
                 ORDER BY name";
        let want: Vec<String> = (1..=5)
            .map(|p| {
                format!(
                    r#"["P{p}",400,{:.1},80200,{}.0,50,400]"#,
                    shares * f64::from(p + 1),
                    p + 2
                )
            })
            .collect();
        assert_eq!(rows_of(&db, q), want);
        // The next clauses go on with it.
        let q = "MATCH (p:Portfolio)-[h:HOLDS]->(s:Stock)
                 WITH p, ts.sumAll(ts.select(s.prices, 'close') * h.shares) AS value
                 WITH ts.sumAll(value) AS all, count(*) AS n
                 RETURN n, ts.last(all).close";
        assert_eq!(
            rows_of(&db, q),
            [format!("[5,{:.1}]", shares * (5.0 * 50.0 + 15.0))]
        );
        // As adding with `+`, one after the other.
        let q = "MATCH (s:Stock) WHERE s.i <= 20 WITH s ORDER BY s.i
                 WITH ts.sumAll(s.prices / 7) AS sum, collect(s.prices / 7) AS all
                 RETURN sum = reduce(a = all[0], x IN all[1..] | a + x)";
        assert_eq!(rows_of(&db, q), ["[true]"]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_running_result_needs_little_memory() {
    let db = memory();
    db.execute("CREATE (:S {s: ts.create(range(1, 20000), range(1, 20000), {unit: 's'})})")
        .unwrap();
    // Each row makes a new series of 160 KB. All of them would take 32 MB.
    for call in [
        "ts.sumAll(n.s * i)",
        "ts.avgAll(n.s * i, {missing: 'skip'})",
        "ts.sumAll(n.s * i, {missing: 'previous'})",
        "ts.mergeAll(n.s * i)",
    ] {
        let q = format!("MATCH (n:S) UNWIND range(1, 200) AS i RETURN size({call})");
        let run = |mib: u64| {
            let options = QueryOptions::default().with_max_memory(mib << 20);
            db.execute_with_options(&q, &BTreeMap::new(), &options)
        };
        assert_eq!(
            run(6).unwrap().rows[0][0],
            ResultValue::Int(20_000),
            "{call}"
        );
    }
    // A result that is too large stops.
    let q = "UNWIND range(1, 2000) AS i RETURN size(ts.sumAll(ts.create([t IN range(1, 1000) | t * 2000 + i], range(1, 1000), {unit: 's'})))";
    let options = QueryOptions::default().with_max_memory(8 << 20);
    let r = db.execute_with_options(q, &BTreeMap::new(), &options);
    assert!(matches!(r, Err(Error::MemoryLimit(_))), "{r:?}");
}

#[test]
fn a_timeout_stops_them() {
    let db = memory();
    db.execute("CREATE (:S {s: ts.create(range(1, 20000), range(1, 20000), {unit: 's'})})")
        .unwrap();
    let q = "MATCH (n:S) UNWIND range(1, 100000) AS i RETURN size(ts.sumAll(n.s))";
    let options = QueryOptions::default().with_timeout(Duration::from_millis(100));
    let r = db.execute_with_options(q, &BTreeMap::new(), &options);
    assert!(matches!(r, Err(Error::Timeout(_))), "{r:?}");
}
