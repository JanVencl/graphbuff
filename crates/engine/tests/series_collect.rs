//! `ts.collect`: series made of rows.

use std::collections::BTreeMap;

use graphbuff::accounting::CountingAllocator;
use graphbuff::{BoxedStore, Database, Error, QueryOptions, ResultValue, StorageMode, json};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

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

fn memory() -> Database<BoxedStore> {
    Database::open(StorageMode::InMemory).unwrap()
}

/// `RETURN ts.toJson(<call>, shape rows, seconds)` over the rows `[t, v]` of `rows`.
#[track_caller]
fn collected(rows: &str, call: &str) -> String {
    let q = format!(
        "UNWIND {rows} AS r WITH r[0] AS t, r[1] AS v RETURN ts.toJson({call}, {{shape: 'rows', unit: 's'}})"
    );
    let text = rows_of(&memory(), &q).remove(0);
    text.replace('\\', "").replace("[\"", "").replace("\"]", "")
}

#[track_caller]
fn fails(rows: &str, call: &str, message: &str) {
    let q = format!("UNWIND {rows} AS r WITH r[0] AS t, r[1] AS v RETURN {call}");
    let e = memory().execute(&q).expect_err(&q);
    assert_eq!(e.to_string(), message, "{q}");
}

const S: &str = "ts.collect(t, v, {unit: 's'})";

#[test]
fn numbers_and_gaps_in_any_order() {
    assert_eq!(
        collected("[[3, 1.5], [1, 2], [2, null]]", S),
        r#"[{"time":1,"value":2.0},{"time":2,"value":null},{"time":3,"value":1.5}]"#
    );
    // Only gaps: the column of numbers.
    assert_eq!(collected("[[1, null]]", S), r#"[{"time":1,"value":null}]"#);
    // A null time skips its row, also one with a value of the wrong type.
    assert_eq!(
        collected("[[null, 5], [1, 2], [null, 'x']]", S),
        r#"[{"time":1,"value":2.0}]"#
    );
}

#[test]
fn a_map_gives_a_column_per_key() {
    // Keys come and go, before and after the ones there are.
    assert_eq!(
        collected(
            "[[1, null], [2, {m: 1}], [3, {z: 2, a: 3}], [4, {}], [5, {b: null, m: 4, zz: 5}]]",
            S
        ),
        concat!(
            r#"[{"time":1,"a":null,"b":null,"m":null,"z":null,"zz":null},"#,
            r#"{"time":2,"a":null,"b":null,"m":1.0,"z":null,"zz":null},"#,
            r#"{"time":3,"a":3.0,"b":null,"m":null,"z":2.0,"zz":null},"#,
            r#"{"time":4,"a":null,"b":null,"m":null,"z":null,"zz":null},"#,
            r#"{"time":5,"a":null,"b":null,"m":4.0,"z":null,"zz":5.0}]"#
        )
    );
    // Equal to what `ts.fromRows` makes of the same rows.
    let q = "UNWIND range(1, 3000) AS i
             WITH datetime({epochSeconds: i * 7919 % 3001}) AS t, i,
                  CASE i % 3 WHEN 0 THEN {a: i} WHEN 1 THEN {b: i, c: null} ELSE {a: i, d: -i} END AS v
             RETURN ts.collect(t, v) = ts.fromRows(collect({time: t, a: v.a, b: v.b, c: v.c, d: v.d}))";
    assert_eq!(rows_of(&memory(), q), ["[true]"]);
}

#[test]
fn no_rows_give_null() {
    let db = memory();
    assert_eq!(
        rows_of(&db, "MATCH (n) RETURN ts.collect(n.t, n.v)"),
        ["[null]"]
    );
    assert_eq!(
        rows_of(
            &db,
            "OPTIONAL MATCH (n:X) RETURN ts.collect(n.t, {v: n.v}), count(n)"
        ),
        ["[null,0]"]
    );
    assert!(rows_of(&db, "MATCH (n) RETURN n.k, ts.collect(n.t, n.v)").is_empty());
}

#[test]
fn options_are_those_of_create() {
    let rows = "[[1, 1], [1, 3], [1, 2]]";
    let call = |o: &str| format!("ts.collect(t, v, {{unit: 's', {o}}})");
    // The last row of the input, and not the largest or the last one made.
    assert_eq!(collected(rows, S), r#"[{"time":1,"value":2.0}]"#);
    assert_eq!(
        collected(rows, &call("duplicates: 'first'")),
        r#"[{"time":1,"value":1.0}]"#
    );
    fails(
        rows,
        &call("duplicates: 'error'"),
        "RuntimeError: ts.collect(): a series has two points at 1970-01-01T00:00:01Z",
    );
    let q = "UNWIND [1, 2] AS d RETURN ts.info(ts.collect(date({year: 2024, month: 1, day: d}), d, {timezone: 'Europe/Prague'})).last";
    assert_eq!(
        rows_of(&memory(), q),
        [r#"["2024-01-02T00:00+01:00[Europe/Prague]"]"#]
    );
    // They may differ between groups, not in one.
    let q = "UNWIND ['s', 'ms'] AS u UNWIND [1, 2] AS t WITH u, ts.collect(t, t, {unit: u}) AS s RETURN u, ts.last(s).time";
    assert_eq!(
        rows_of(&memory(), q),
        [
            r#"["s","1970-01-01T00:00:02Z"]"#,
            r#"["ms","1970-01-01T00:00:00.002Z"]"#
        ]
    );
    fails(
        "[['s', 1], ['ms', 1]]",
        "ts.collect(1, 1, {unit: t})",
        "RuntimeError: ts.collect(): the options must be the same in all rows of a group",
    );
}

/// `DISTINCT` leaves out rows with a time and value that came before.
#[test]
fn distinct_rows() {
    let rows = "[[1, 1], [1, 3], [1, 1], [2, 5], [2, 5]]";
    assert_eq!(
        collected(rows, S),
        r#"[{"time":1,"value":1.0},{"time":2,"value":5.0}]"#
    );
    let distinct = "ts.collect(DISTINCT t, v, {unit: 's'})";
    assert_eq!(
        collected(rows, distinct),
        r#"[{"time":1,"value":3.0},{"time":2,"value":5.0}]"#
    );
    let strict = "ts.collect(DISTINCT t, v, {unit: 's', duplicates: 'error'})";
    assert_eq!(
        collected("[[1, 1], [1, 1]]", strict),
        r#"[{"time":1,"value":1.0}]"#
    );
}

#[test]
fn wrong_arguments_are_named() {
    fails(
        "[[1, 1]]",
        "ts.collect(t, v)",
        "RuntimeError: ts.collect(): `time` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
    );
    fails(
        "[['2024-01-01', 1]]",
        S,
        "TypeError: ts.collect(): `time` is a string; convert it with datetime()",
    );
    fails(
        "[[1, '5']]",
        S,
        "TypeError: ts.collect(): `value` must be a number, a map or null, not STRING",
    );
    fails(
        "[[1, {a: '5'}]]",
        S,
        "TypeError: ts.collect(): `value.a` must be a number or null, not STRING",
    );
    let mixed = "RuntimeError: ts.collect(): `value` is a number in some rows of a group and a map in others";
    fails("[[1, 5], [2, null], [3, {a: 5}]]", S, mixed);
    fails("[[1, {a: 5}], [2, 5]]", S, mixed);
    fails(
        "[[1, {}]]",
        S,
        "RuntimeError: ts.collect(): the maps have no key, so the series has no column",
    );
    fails(
        "[[1, 1]]",
        "ts.collect(t, v, {units: 's'})",
        "SemanticError: ts.collect(): unknown option `units` (options: unit, timezone, duplicates)",
    );
    fails(
        "[[1, 1]]",
        "ts.collect(t)",
        "SemanticError: ts.collect() expects two or three arguments",
    );
    fails(
        "[[1, 1]]",
        "ts.collect(t, v, {}, 1)",
        "SemanticError: ts.collect() expects two or three arguments",
    );
    fails(
        "[[1, 1]]",
        "ts.collect(t, sum(v))",
        "SemanticError: aggregate functions cannot be nested",
    );
    let e = memory()
        .execute("UNWIND [1] AS t WITH t WHERE ts.collect(t, t) IS NULL RETURN t")
        .unwrap_err();
    assert!(matches!(e, Error::Semantic(_)), "{e}");
    let e = memory()
        .execute("UNWIND [1] AS t RETURN t + size(ts.collect(t, t, {unit: 's'}))")
        .unwrap_err();
    assert!(e.to_string().contains("is not a grouping key"), "{e}");
}

/// With explicit and implicit groups, other aggregates, `WITH`, `ORDER BY`, and in every
/// storage mode.
#[test]
fn groups_of_stored_rows() {
    let dir = std::env::temp_dir().join(format!("graphbuff-collect-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for mode in [StorageMode::InMemory, StorageMode::persistent(&dir)] {
        let db = Database::open(mode).unwrap();
        db.execute(
            "UNWIND range(0, 2999) AS i
             CREATE (:Bar {symbol: ['A', 'B'][i % 2], at: datetime({epochSeconds: 60 * (2999 - i)}), close: i, volume: 2 * i})",
        )
        .unwrap();
        let q = "MATCH (b:Bar)
                 WITH b.symbol AS symbol, ts.collect(b.at, b {.close, .volume}) AS bars, max(b.close) AS high, count(*) AS n
                 RETURN symbol, size(bars), ts.first(bars).close, ts.columns(bars), high, n ORDER BY symbol";
        let want = [
            r#"["A",1500,2998.0,["close","volume"],2998,1500]"#,
            r#"["B",1500,2999.0,["close","volume"],2999,1500]"#,
        ];
        assert_eq!(rows_of(&db, q), want);
        // Straight in RETURN, within an expression, ordered by an aggregate.
        let q = "MATCH (b:Bar) RETURN b.symbol AS s, size(ts.collect(b.at, b.close)) + count(*) AS n, sum(b.close) AS x ORDER BY x DESC";
        assert_eq!(
            rows_of(&db, q),
            [r#"["B",3000,2250000]"#, r#"["A",3000,2248500]"#]
        );
        // Stored, and read again.
        db.execute("MATCH (b:Bar) WITH b.symbol AS symbol, ts.collect(b.at, b.close) AS s CREATE (:Stock {symbol: symbol, close: s})")
            .unwrap();
        let q =
            "MATCH (s:Stock) RETURN s.symbol, size(s.close), valueType(s.close) ORDER BY s.symbol";
        assert_eq!(
            rows_of(&db, q),
            [
                r#"["A",1500,"SERIES NOT NULL"]"#,
                r#"["B",1500,"SERIES NOT NULL"]"#
            ]
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn after_load_csv() {
    let dir = std::env::temp_dir().join(format!("graphbuff-collect-csv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("bars.csv"),
        "symbol,at,close,volume\nA,2024-01-02T09:01:00Z,102,\nB,2024-01-02T09:00:00Z,7.5,10\nA,2024-01-02T09:00:00Z,101.5,300\n",
    )
    .unwrap();
    let db = memory();
    db.set_import_dir(Some(dir.clone()));
    let q = "LOAD CSV WITH HEADERS FROM 'file:///bars.csv' AS row
             WITH row.symbol AS symbol,
                  ts.collect(datetime(row.at), {close: toFloat(row.close), volume: toInteger(row.volume)}) AS bars
             RETURN symbol, ts.toJson(bars, {shape: 'rows', unit: 's'}) AS bars ORDER BY symbol";
    let rows = rows_of(&db, q);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows[0].replace('\\', ""),
        r#"["A","[{"time":1704186000,"close":101.5,"volume":300.0},{"time":1704186060,"close":102.0,"volume":null}]"]"#
    );
}

#[test]
fn shown_as_an_aggregate() {
    let db = memory();
    let shown = rows_of(&db, "SHOW FUNCTIONS");
    let line = shown
        .iter()
        .find(|r| r.starts_with(r#"["ts.collect""#))
        .expect("listed");
    assert!(
        line.contains(r#""Aggregating""#) && line.ends_with("true,true]"),
        "{line}"
    );
    for mode in ["EXPLAIN", "PROFILE"] {
        let r = db
            .execute(&format!(
                "{mode} MATCH (n:N) RETURN n.k, ts.collect(n.t, n.v)"
            ))
            .unwrap();
        let plan = r.plan.expect("a plan").to_string();
        assert!(
            plan.contains("Aggregate") && plan.contains("ts.collect"),
            "{plan}"
        );
    }
}

/// The columns grow within the limit: far less than a list of maps would take, and a
/// query over its limit stops while it collects.
#[test]
fn memory_stays_within_the_limit() {
    let db = memory();
    let run = |mib: u64| {
        db.execute_with_options(
            "UNWIND range(1, 300000) AS i RETURN size(ts.collect(i, {a: i, b: i}, {unit: 's'}))",
            &BTreeMap::new(),
            &QueryOptions::default().with_max_memory(mib << 20),
        )
    };
    assert!(matches!(run(12), Err(Error::MemoryLimit(_))));
    assert_eq!(run(48).unwrap().rows[0][0], ResultValue::Int(300_000));
}
