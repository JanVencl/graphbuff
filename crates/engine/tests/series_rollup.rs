//! Rollups: `ts.createRollup`, `ts.dropRollup` and `ts.rollups`.

use std::path::{Path, PathBuf};

use graphbuff::{
    Database, GraphStore, HybridGraph, HybridOptions, PersistentGraph, PersistentOptions, json,
};

#[track_caller]
fn run<S: GraphStore>(db: &Database<S>, query: &str) -> String {
    let result = db.execute(query).unwrap_or_else(|e| panic!("{query}: {e}"));
    let mut text = String::new();
    for row in &result.rows {
        json::write_row(&mut text, row);
    }
    text
}

#[track_caller]
fn fails<S: GraphStore>(db: &Database<S>, query: &str, message: &str) {
    let error = db.execute(query).unwrap_err().to_string();
    let error = error.split_once(": ").map_or(&*error, |(_, m)| m);
    assert_eq!(error, message, "{query}");
}

/// A node `:S {id: 1}` with hourly points over three days.
const NODE: &str = "CREATE (:S {id: 1, v: ts.create( \
    [h IN range(0, 71) | datetime('2024-01-01T00:00Z') + duration({hours: h})], \
    {close: range(0, 71), volume: [h IN range(0, 71) | 1]})})";

const DAILY: &str = "CALL ts.createRollup('S', 'v', 'daily', '1d')";

const SAME: &str = "MATCH (s:S) RETURN collect(s.daily = ts.resample(s.v, '1d'))";

const CLOSE: &str = "MATCH (s:S) RETURN ts.values(s.daily, 'close'), ts.values(s.daily, 'volume')";

#[test]
fn follows_its_series() {
    let db = Database::in_memory();
    run(&db, NODE);
    assert_eq!(run(&db, DAILY), "[true]");
    assert_eq!(run(&db, CLOSE), "[[23.0,47.0,71.0],[24.0,24.0,24.0]]");
    // The same again changes nothing.
    assert_eq!(run(&db, DAILY), "[false]");

    for (change, close) in [
        // New, late and corrected points, over the end of a day.
        (
            "CALL ts.append(s, 'v', [{time: datetime('2024-01-04T01:00Z'), close: 5}])",
            "[[23.0,47.0,71.0,5.0],[24.0,24.0,24.0,null]]",
        ),
        (
            "CALL ts.append(s, 'v', [{time: datetime('2024-01-02T23:30Z'), close: 6, volume: 2}])",
            "[[23.0,6.0,71.0,5.0],[24.0,26.0,24.0,null]]",
        ),
        (
            "CALL ts.append(s, 'v', [{time: datetime('2024-01-02T23:30Z'), close: 7}, {time: datetime('2024-01-01T00:00Z'), volume: 0}])",
            "[[23.0,7.0,71.0,5.0],[23.0,26.0,24.0,null]]",
        ),
        (
            "CALL ts.deleteRange(s, 'v', datetime('2024-01-02T12:00Z'), datetime('2024-01-03T12:00Z'))",
            "[[23.0,35.0,71.0,5.0],[23.0,12.0,12.0,null]]",
        ),
        (
            "CALL ts.deleteRange(s, 'v', datetime('2024-01-03T00:00Z'), null)",
            "[[23.0,35.0],[23.0,12.0]]",
        ),
        ("CALL ts.deleteRange(s, 'v', null, null)", "[[],[]]"),
        (
            "SET s.v = ts.create([date('2024-05-01')], {close: [1], volume: [2]})",
            "[[1.0],[2.0]]",
        ),
        (
            "SET s += {v: ts.create([date('2024-05-02')], {close: [3], volume: [4]})}",
            "[[3.0],[4.0]]",
        ),
        // It cannot be changed or removed by itself.
        ("SET s.daily = 5", "[[3.0],[4.0]]"),
        ("REMOVE s.daily", "[[3.0],[4.0]]"),
        (
            "CALL ts.append(s, 'daily', [{time: 0, close: 1}], {unit: 's'})",
            "[[3.0],[4.0]]",
        ),
        (
            "CALL ts.deleteRange(s, 'daily', null, null)",
            "[[3.0],[4.0]]",
        ),
        ("REMOVE s.v", "[null,null]"),
        (
            "CALL ts.append(s, 'v', [{time: date('2024-06-01'), close: 8, volume: 9}])",
            "[[8.0],[9.0]]",
        ),
        ("SET s.v = 'none'", "[null,null]"),
        (
            "SET s = {id: 1, v: ts.create([date('2024-05-01')], {close: [1], volume: [2]})}",
            "[[1.0],[2.0]]",
        ),
        ("SET s:Other REMOVE s:S SET s:S", "[[1.0],[2.0]]"),
        ("DETACH DELETE s", ""),
    ] {
        let finish = match change {
            c if c.starts_with("CALL ts.append") => " YIELD added RETURN added",
            c if c.starts_with("CALL") => " YIELD removed RETURN removed",
            _ => "",
        };
        run(&db, &format!("MATCH (s:S) {change}{finish}"));
        assert_eq!(run(&db, CLOSE), close, "{change}");
    }
}

#[test]
fn new_nodes_and_labels() {
    let db = Database::in_memory();
    run(&db, DAILY);
    run(&db, NODE);
    run(
        &db,
        "CREATE (:S {id: 2}), (:S {id: 3, v: 'text'}), (:T {id: 4, v: ts.create([1], [1], {unit: 's'}), daily: 'mine'})",
    );
    let has = "MATCH (s) WHERE s.id > 0 WITH s ORDER BY s.id RETURN collect(s.daily IS NULL)";
    assert_eq!(run(&db, has), "[[false,true,true,false]]");
    // Another label is not its concern, also when the property has the same name.
    run(
        &db,
        "MATCH (t:T) SET t.v = ts.create([2], [1], {unit: 's'})",
    );
    assert_eq!(run(&db, "MATCH (t:T) RETURN t.daily"), r#"["mine"]"#);
    run(&db, "MATCH (t:T) SET t:S");
    assert_eq!(run(&db, "MATCH (t:T) RETURN size(t.daily)"), "[1]");
    run(&db, "MATCH (t:T) REMOVE t:S");
    assert_eq!(run(&db, "MATCH (t:T) RETURN t.daily"), "[null]");
    run(
        &db,
        "MERGE (s:S {id: 5}) ON CREATE SET s.v = ts.create([3], [1], {unit: 's'})",
    );
    run(
        &db,
        "FOREACH (i IN [6, 7] | CREATE (:S {id: i, v: ts.create([i], [1], {unit: 's'})}))",
    );
    assert_eq!(
        run(&db, "MATCH (s:S) WHERE s.id >= 5 RETURN sum(size(s.daily))"),
        "[3]"
    );
    run(
        &db,
        "UNWIND range(8, 20) AS i CALL { WITH i CREATE (:S {id: i, v: ts.create([i], [1], {unit: 's'})}) } IN TRANSACTIONS OF 5 ROWS",
    );
    assert_eq!(
        run(&db, "MATCH (s:S) WHERE s.id >= 8 RETURN sum(size(s.daily))"),
        "[13]"
    );
}

/// What a query writes after the node lost the label is its own.
#[test]
fn a_property_that_was_a_rollup() {
    let db = Database::in_memory();
    run(&db, NODE);
    run(&db, DAILY);
    let daily = "MATCH (n {id: 1}) RETURN n.daily";
    run(&db, "MATCH (s:S) REMOVE s:S SET s.daily = 'mine'");
    assert_eq!(run(&db, daily), r#"["mine"]"#);
    run(&db, "MATCH (n {id: 1}) SET n:S, n.daily = 'x' REMOVE n:S");
    assert_eq!(run(&db, daily), "[null]");
    run(&db, "MATCH (n {id: 1}) SET n:S");
    run(
        &db,
        "MATCH (s:S) REMOVE s:S DELETE s CREATE (:T {id: 1, daily: 'new'})",
    );
    assert_eq!(run(&db, daily), r#"["new"]"#);
    // A node made and labelled within one statement, and many of them.
    run(
        &db,
        "UNWIND range(1, 20000) AS i CREATE (:S {v: ts.create([i], [i], {unit: 's'})})",
    );
    assert_eq!(run(&db, "MATCH (s:S) RETURN sum(size(s.daily))"), "[20000]");
}

#[test]
fn options_and_list() {
    let db = Database::in_memory();
    run(
        &db,
        &NODE.replace(
            "volume: [h IN range(0, 71) | 1]}",
            "volume: [h IN range(0, 71) | 1]}, {timezone: 'Europe/Prague'}",
        ),
    );
    for (target, period, options) in [
        ("a", "'1d'", "{agg: 'max'}"),
        ("b", "'1w'", "{agg: ['min', 'max'], timezone: 'Asia/Tokyo'}"),
        (
            "c",
            "duration('PT6H')",
            "{agg: {close: ['min', 'last'], volume: 'sum'}, offset: '1h', label: 'end', closed: 'end'}",
        ),
        ("d", "'1mo'", "{offset: duration('P1D')}"),
        ("e", "'1h'", "null"),
    ] {
        run(
            &db,
            &format!("CALL ts.createRollup('S', 'v', '{target}', {period}, {options})"),
        );
        for change in [
            "RETURN 1",
            "MATCH (s:S) CALL ts.append(s, 'v', [{time: datetime('2024-01-02T00:00Z'), close: 500, volume: 3}, {time: datetime('2024-01-09T00:00Z'), close: -5}]) YIELD added RETURN added",
            "MATCH (s:S) CALL ts.deleteRange(s, 'v', datetime('2024-01-01T15:00Z'), datetime('2024-01-02T01:00Z')) YIELD removed RETURN removed",
        ] {
            run(&db, change);
            assert_eq!(
                run(
                    &db,
                    &format!(
                        "MATCH (s:S) RETURN s.{target} = ts.resample(s.v, {period}, {options}), size(s.{target}) > 0"
                    )
                ),
                "[true,true]",
                "{target} after {change}"
            );
        }
    }
    assert_eq!(
        run(
            &db,
            "CALL ts.rollups() YIELD label, key, target, period, options WHERE target IN ['c', 'e'] RETURN label, key, target, period, options"
        ),
        r#"["S","v","c","PT6H",{"agg":{"close":["min","last"],"volume":"sum"},"closed":"end","label":"end","offset":"1h"}]["S","v","e","1h",{}]"#
    );
    // Any number may exist, and the columns may change.
    run(
        &db,
        "MATCH (s:S) CALL ts.append(s, 'v', [{time: datetime('2024-01-02T00:00Z'), open: 1}]) YIELD added RETURN added",
    );
    assert_eq!(
        run(
            &db,
            "MATCH (s:S) RETURN s.a = ts.resample(s.v, '1d', {agg: 'max'}), ts.columns(s.e)"
        ),
        r#"[true,["close","volume","open"]]"#
    );
}

#[test]
fn dropping() {
    let db = Database::in_memory();
    run(&db, NODE);
    run(&db, DAILY);
    assert_eq!(run(&db, "CALL ts.dropRollup('S', 'other')"), "[false]");
    assert_eq!(run(&db, "CALL ts.dropRollup('S', 'daily')"), "[true]");
    assert_eq!(
        run(&db, "MATCH (n) RETURN count(n), collect(n.daily)"),
        "[1,[]]"
    );
    assert_eq!(run(&db, "CALL ts.rollups()"), "");
    run(&db, DAILY);
    assert_eq!(
        run(&db, "CALL ts.dropRollup('S', 'daily', {keep: true})"),
        "[true]"
    );
    run(&db, "MATCH (s:S) SET s.v = null");
    assert_eq!(run(&db, "MATCH (s:S) RETURN size(s.daily)"), "[3]");
    // What is there is not replaced.
    fails(
        &db,
        DAILY,
        "ts.createRollup(): node 0 has a property `daily` already, which the rollup would replace",
    );
}

#[test]
fn wrong_definitions() {
    let db = Database::in_memory();
    run(&db, DAILY);
    for (args, message) in [
        (
            "'S', 'v', 'v', '1d'",
            "the target must be another property than that of the series",
        ),
        (
            "'S', '', 'x', '1d'",
            "the property key must be a string that is not empty",
        ),
        ("'S', 'v', 'x', null", "the period must not be null"),
        (
            "'S', 'v', 'x', '2x'",
            "the period '2x' has an unknown unit: use ns, us, ms, s, m (minutes), h, d, w, mo (months), q (quarters) or y",
        ),
        (
            "'S', 'v', 'x', '1d', {partial: false}",
            "unknown option `partial` (options: agg, timezone, offset, label, closed)",
        ),
        (
            "'S', 'v', 'x', '1d', {agg: 'mean'}",
            "the aggregate of `value` must be one of 'first', 'last', 'min', 'max', 'sum', 'avg', 'median', 'count', 'stdev', not 'mean'",
        ),
        (
            "'S', 'v', 'x', '1d', {offset: '2d'}",
            "the offset must be shorter than the period",
        ),
        (
            "'S', 'v', 'daily', '1w'",
            "there is another rollup in `daily`, of `v` of :S",
        ),
        (
            "'T', 'w', 'daily', '1w'",
            "there is another rollup in `daily`, of `v` of :S",
        ),
        (
            "'S', 'daily', 'weekly', '1w'",
            "a rollup cannot be made of `daily`, which is itself one",
        ),
        (
            "'S', 'x', 'v', '1w'",
            "a rollup cannot be made of `v`, which is itself one",
        ),
        (
            "'TsRollup', 'x', 'y', '1w'",
            "nodes with the label TsRollup define rollups",
        ),
    ] {
        fails(
            &db,
            &format!("CALL ts.createRollup({args})"),
            &format!("ts.createRollup(): {message}"),
        );
    }
    // A series that has not the columns of the definition.
    run(
        &db,
        "CALL ts.createRollup('S', 'v', 'high', '1d', {agg: {high: 'max'}})",
    );
    fails(
        &db,
        "CREATE (:S {v: ts.create([1], [1], {unit: 's'})})",
        "rollup `high` of node 2: ts.resample(): the series has no column `high`, only `value`",
    );
    assert_eq!(run(&db, "MATCH (s:S) RETURN count(s)"), "[0]");
}

/// Definitions are nodes, so all that changes nodes changes them too.
#[test]
fn definitions_changed_as_nodes() {
    let db = Database::in_memory();
    run(&db, NODE);
    run(&db, DAILY);
    run(
        &db,
        "MATCH (r:TsRollup) SET r.period = '1w', r.agg = 'sum', r.note = 'weekly'",
    );
    assert_eq!(
        run(
            &db,
            "MATCH (s:S) RETURN s.daily = ts.resample(s.v, '1w', {agg: 'sum'})"
        ),
        "[true]"
    );
    fails(
        &db,
        "MATCH (r:TsRollup) SET r.period = 'x'",
        "ts.createRollup(): a period must be a whole number above zero and a unit, such as '5m' or '1mo', not 'x'",
    );
    fails(
        &db,
        "CREATE (:TsRollup {name: 'x'})",
        "ts.createRollup(): the label must be a string that is not empty",
    );
    run(&db, "MATCH (r:TsRollup) DELETE r");
    run(&db, "MATCH (s:S) SET s.v = null");
    assert_eq!(run(&db, "MATCH (s:S) RETURN size(s.daily)"), "[1]");
}

#[test]
fn transactions() {
    let db = Database::in_memory();
    run(&db, NODE);
    let before = "MATCH (n) RETURN collect(properties(n))";
    let state = run(&db, before);
    let mut tx = db.begin().unwrap();
    tx.execute(DAILY).unwrap();
    tx.execute("MATCH (s:S) CALL ts.append(s, 'v', [{time: 0, close: 1}], {unit: 's'}) YIELD added RETURN added").unwrap();
    // Up to date for the next statement.
    let result = tx.execute(SAME).unwrap();
    let mut text = String::new();
    json::write_row(&mut text, &result.rows[0]);
    assert_eq!(text, "[[true]]");
    tx.rollback();
    assert_eq!(run(&db, before), state);
    assert_eq!(run(&db, "CALL ts.rollups()"), "");

    run(&db, DAILY);
    let state = run(&db, before);
    let mut tx = db.begin().unwrap();
    tx.execute("MATCH (s:S) CALL ts.deleteRange(s, 'v', null, null) YIELD removed RETURN removed")
        .unwrap();
    tx.execute("CALL ts.dropRollup('S', 'daily')").unwrap();
    drop(tx);
    assert_eq!(run(&db, before), state);
    // A constraint sees the rollup of the same statement.
    run(
        &db,
        "CREATE CONSTRAINT FOR (s:S) REQUIRE s.daily IS NOT NULL",
    );
    run(
        &db,
        "CREATE (:S {v: ts.create([1], {close: [1], volume: [1]}, {unit: 's'})})",
    );
    assert!(db.execute("MATCH (s:S) REMOVE s.v").is_err());
    assert_eq!(run(&db, SAME), "[[true,true]]");
}

// ---- random changes, in every kind of storage ------------------------------------------

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

const ROLLUPS: [(&str, &str, &str); 4] = [
    (
        "daily",
        "'1d'",
        "{agg: ['first', 'last', 'min', 'max', 'sum', 'avg', 'median', 'count', 'stdev']}",
    ),
    ("weekly", "'1w'", "null"),
    (
        "hours",
        "'4h'",
        "{agg: 'sum', label: 'end', closed: 'end', timezone: 'Europe/Prague'}",
    ),
    ("months", "'1mo'", "{offset: '3d', agg: {a: 'max'}}"),
];

/// A statement that changes one of the nodes somehow.
fn change(r: &mut Random) -> String {
    let id = r.below(3);
    // Mostly at the end, around the days when clocks change.
    let base = 1_711_500_000 + r.below(720) as i64 * 3600;
    let points = |r: &mut Random| {
        let n = [1, 1, 3, 40, 1500][r.below(5) as usize];
        let (step, start) = (
            [60, 1800, 7200][r.below(3) as usize],
            base - 1_711_500_000 % 3600 + (r.below(2) * r.below(3600)) as i64,
        );
        let seed = r.below(97);
        format!(
            "[i IN range(0, {n} - 1) | {{time: {start} + (i * 7 % {n}) * {step}, a: CASE WHEN (i + {seed}) % 5 = 0 THEN null ELSE (i * 31 + {seed}) % 89 * 0.1 END, b: i % 7}}]"
        )
    };
    let series = |r: &mut Random| {
        format!(
            "ts.fromRows({}, {{unit: 's', duplicates: 'last'}})",
            points(r)
        )
    };
    let one = format!("MATCH (s:S {{id: {id}}})");
    match r.below(20) {
        0 => format!("{one} SET s.v = {}", series(r)),
        1 => format!("{one} REMOVE s.v"),
        2 => format!("{one} DETACH DELETE s"),
        3 => format!("{one} REMOVE s:S SET s:Gone"),
        4 => format!("{one} REMOVE s.daily SET s.weekly = 1"),
        5 => format!("MERGE (s:S {{id: {id}}}) SET s.v = {}", series(r)),
        6..=9 => {
            let (from, to) = (base, base + r.below(20) as i64 * 20_000);
            let (from, to) = match r.below(6) {
                0 => ("null".to_string(), to.to_string()),
                1 => (from.to_string(), "null".to_string()),
                _ => (from.to_string(), to.to_string()),
            };
            format!(
                "{one} CALL ts.deleteRange(s, 'v', {from}, {to}, {{unit: 's'}}) YIELD removed RETURN removed"
            )
        }
        _ => format!(
            "MERGE (s:S {{id: {id}}}) WITH s CALL ts.append(s, 'v', {}, {{unit: 's', duplicates: 'last'}}) YIELD added RETURN added",
            points(r)
        ),
    }
}

/// Every rollup is what `ts.resample` gives, bit for bit.
#[track_caller]
fn check<S: GraphStore>(db: &Database<S>, after: &str) {
    for (target, period, options) in ROLLUPS {
        let text = format!(
            "MATCH (s:S) RETURN s.id, coalesce(ts.toJson(s.{target}), 'none') = coalesce(ts.toJson(ts.resample(s.v, {period}, {options})), 'none'), \
             coalesce(s.{target} = ts.resample(s.v, {period}, {options}), true)"
        );
        let found = run(db, &text);
        assert!(
            !found.contains("false") && !found.contains("null"),
            "{target} after {after}: {found}"
        );
    }
}

fn random_changes<S: GraphStore>(
    open: impl Fn() -> Database<S>,
    seed: u64,
    steps: usize,
    reopens: bool,
) {
    let r = &mut Random(seed);
    let mut db = open();
    run(
        &db,
        "CREATE (:S {id: 0, v: ts.create([1711500000], {a: [1], b: [2]}, {unit: 's'})})",
    );
    for (target, period, options) in ROLLUPS {
        run(
            &db,
            &format!("CALL ts.createRollup('S', 'v', '{target}', {period}, {options})"),
        );
    }
    for step in 0..steps {
        let mut last = change(r);
        match r.below(6) {
            // Several in a transaction, which may be given up.
            0 => {
                let mut tx = db.begin().unwrap();
                for _ in 0..3 {
                    tx.execute(&last).unwrap_or_else(|e| panic!("{last}: {e}"));
                    last = change(r);
                }
                match r.below(2) {
                    0 => tx.rollback(),
                    _ => tx.commit().unwrap(),
                }
            }
            1 if reopens => {
                run(&db, &last);
                if r.below(2) == 0 {
                    db.checkpoint().unwrap();
                }
                drop(db);
                db = open();
            }
            _ => {
                run(&db, &last);
            }
        }
        check(&db, &format!("step {step}: {last}"));
    }
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graphbuff-rollup-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn random_changes_in_memory() {
    for seed in 0..3 {
        random_changes(Database::in_memory, seed, 80, false);
    }
}

#[test]
fn random_changes_in_hybrid_storage() {
    let dir = folder("hybrid");
    random_changes(
        || Database::with_store(HybridGraph::open(HybridOptions::new(&dir)).unwrap()),
        11,
        120,
        true,
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn random_changes_in_persistent_storage() {
    let dir = folder("persistent");
    random_changes(
        || Database::with_store(PersistentGraph::open(PersistentOptions::new(&dir)).unwrap()),
        12,
        120,
        true,
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An append to a long series reads and writes only its end, and that of the rollup.
#[test]
fn an_append_touches_only_its_buckets() {
    let dir = folder("pages");
    let open =
        || Database::with_store(PersistentGraph::open(PersistentOptions::new(&dir)).unwrap());
    let db = open();
    run(
        &db,
        "CREATE (:S {id: 1, v: ts.create(range(0, 99999), [i IN range(0, 99999) | sin(i)], {unit: 's'})})",
    );
    run(
        &db,
        "CALL ts.createRollup('S', 'v', 'minutes', '10s', {agg: 'sum'})",
    );
    drop(db);
    // The pages of the long series come first, in order. Without its first half, it cannot be
    // read as a whole.
    let file = dir.join("series.db");
    let mut bytes = std::fs::read(&file).unwrap();
    let quarter = bytes.len() / 4;
    bytes[8192..quarter].fill(0xAA);
    std::fs::write(&file, &bytes).unwrap();
    let db = open();
    assert!(db.execute("MATCH (s:S) RETURN s.v").is_err());
    run(
        &db,
        "MATCH (s:S) CALL ts.append(s, 'v', [{time: 99995, value: 7}, {time: 100003, value: 5}], {unit: 's'}) YIELD added RETURN added",
    );
    let ends = "MATCH (s:S) RETURN ts.toJson(ts.range(s, 'minutes', 99980, null, {unit: 's'})) \
        = ts.toJson(ts.resample(ts.range(s, 'v', 99980, null, {unit: 's'}), '10s', {agg: 'sum'}))";
    assert_eq!(run(&db, ends), "[true]");
    drop(db);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn copy(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

/// The files as a crash leaves them, while the database is open, also with the log cut short.
fn crashes<S: GraphStore>(name: &str, open: impl Fn(&Path) -> Database<S>) {
    let (dir, after) = (folder(name), folder(&format!("{name}-crash")));
    let r = &mut Random(5);
    let db = open(&dir);
    for (target, period, options) in ROLLUPS {
        run(
            &db,
            &format!("CALL ts.createRollup('S', 'v', '{target}', {period}, {options})"),
        );
    }
    let mut cut = 0;
    for step in 0..40 {
        let last = change(r);
        run(&db, &last);
        copy(&dir, &after);
        // The end of the newest log may not have reached the disk.
        let logs = std::fs::read_dir(&after)
            .unwrap()
            .map(|e| e.unwrap().path());
        let log = logs
            .filter(|p| p.to_string_lossy().contains("wal") && p.metadata().unwrap().len() > 200)
            .max();
        if let Some(log) = log.filter(|_| step % 2 == 1) {
            let len = log.metadata().unwrap().len();
            let file = std::fs::OpenOptions::new().write(true).open(&log).unwrap();
            file.set_len(len - 1 - r.below(100)).unwrap();
            cut += 1;
        }
        check(&open(&after), &format!("a crash after step {step}: {last}"));
    }
    assert!(cut > 10, "{cut}");
    drop(db);
    for dir in [dir, after] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn crashes_in_hybrid_storage() {
    crashes("hybrid-open", |dir| {
        Database::with_store(HybridGraph::open(HybridOptions::new(dir)).unwrap())
    });
}

#[test]
fn crashes_in_persistent_storage() {
    crashes("persistent-open", |dir| {
        Database::with_store(PersistentGraph::open(PersistentOptions::new(dir)).unwrap())
    });
}
