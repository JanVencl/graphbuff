//! `algo.correlate`, `algo.correlate.stats` and `algo.correlate.write`.

use std::time::{Duration, Instant};

use graphbuff::{
    Database, Error, GraphStore, MemoryGraph, PersistentGraph, PersistentOptions, QueryOptions,
    json,
};

#[track_caller]
fn rows<S: GraphStore>(db: &Database<S>, query: &str) -> String {
    let result = db.execute(query).unwrap_or_else(|e| panic!("{query}: {e}"));
    let mut text = String::new();
    for row in &result.rows {
        json::write_row(&mut text, row);
    }
    text
}

#[track_caller]
fn fails(db: &Database, call: &str, message: &str) {
    let error = db.execute(&format!("CALL {call}")).unwrap_err().to_string();
    let error = error.split_once(": ").map_or(&*error, |(_, m)| m);
    assert_eq!(error, message, "{call}");
}

/// Stocks with 40 daily prices. Those of a sector go up and down together, each with a small
/// part of its own.
const STOCKS: &str = "\
    UNWIND range(0, 7) AS i \
    WITH i, [d IN range(0, 39) | 100 * (1 + 0.1 * sin(d * (1 + i % 2) * 1.7) + 0.004 * sin(d * (i + 3) * 2.3))] AS close \
    CREATE (:Stock {id: i, sector: i % 2, prices: ts.create( \
      [d IN range(0, 39) | date('2024-01-01') + duration({days: d})], {close: close, volume: [d IN range(0, 39) | d]})})";

fn stocks() -> Database {
    let db = Database::in_memory();
    rows(&db, STOCKS);
    db
}

const PAIRS: &str = "YIELD node1, node2, correlation, points \
    RETURN collect([node1.id, node2.id, round(correlation, 2), points])";

#[test]
fn pairs_that_move_together() {
    let db = stocks();
    let pairs = rows(
        &db,
        &format!("CALL algo.correlate('Stock', 'prices', {{minCorrelation: 0.9}}) {PAIRS}"),
    );
    let pair = |a, b| {
        pairs.contains(&format!("[{a},{b},0.99,39]"))
            || pairs.contains(&format!("[{a},{b},1.0,39]"))
    };
    for a in 0..8 {
        for b in 0..8 {
            assert_eq!(pair(a, b), a < b && a % 2 == b % 2, "{a} {b}: {pairs}");
        }
    }
    // The nearest of each only.
    let best = rows(
        &db,
        "CALL algo.correlate('Stock', 'prices', {topK: 1}) YIELD node1, node2 \
         RETURN count(*) >= 4 AND count(*) < 8, count(DISTINCT [node1.id, node2.id]) = count(*)",
    );
    assert_eq!(best, "[true,true]");
}

/// The procedure's use: sectors found from prices alone.
#[test]
fn feeds_louvain_and_can_run_again() {
    let db = stocks();
    let write = "CALL algo.correlate.write('Stock', 'prices', {minCorrelation: 0.5, \
        writeRelationshipType: 'MOVES_WITH', writeProperty: 'correlation'}) \
        YIELD nodesCompared, nodePairsConsidered, correlatedPairs, relationshipsWritten, relationshipsDeleted \
        RETURN nodesCompared, nodePairsConsidered, correlatedPairs, relationshipsWritten, relationshipsDeleted";
    let edges = "MATCH (a:Stock)-[r:MOVES_WITH]->(b:Stock) \
        RETURN count(r), count(DISTINCT [a.id, b.id]), all(x IN collect(a.id < b.id) WHERE x), collect(DISTINCT a.sector = b.sector)";
    assert_eq!(rows(&db, write), "[8,28,12,12,0]");
    assert_eq!(rows(&db, edges), "[12,12,true,[true]]");
    let sectors = rows(
        &db,
        "CALL algo.louvain({nodeLabels: 'Stock', relationshipTypes: 'MOVES_WITH', relationshipWeightProperty: 'correlation'}) \
         YIELD node, communityId WITH communityId, collect(DISTINCT node.sector) AS sectors, count(*) AS n \
         RETURN collect([size(sectors), n])",
    );
    assert_eq!(sectors, "[[[1,4],[1,4]]]");

    // Again, without duplicates, with the same relationships.
    let ids = "MATCH ()-[r:MOVES_WITH]->() WITH r ORDER BY id(r) RETURN collect(id(r))";
    let before = rows(&db, ids);
    assert_eq!(rows(&db, write), "[8,28,12,12,0]");
    assert_eq!(rows(&db, ids), before);
    // A stock that goes its own way loses its relationships, also one that points the other way.
    // One without the property is not from here, and neither is one to a node without the label.
    rows(
        &db,
        "MATCH (a:Stock {id: 0})-[r:MOVES_WITH]->(b:Stock {id: 2}) DELETE r \
         CREATE (b)-[:MOVES_WITH {correlation: 0.1}]->(a), (a)-[:MOVES_WITH {by: 'hand'}]->(b), \
                (a)-[:MOVES_WITH {correlation: 0.1}]->(:Fund)",
    );
    assert_eq!(rows(&db, write), "[8,28,12,12,0]");
    rows(
        &db,
        "MATCH (s:Stock {id: 0}) SET s.prices = ts.create(ts.times(s.prices), [d IN range(0, 39) | 5])",
    );
    assert_eq!(rows(&db, write), "[8,28,9,9,3]");
    let left = "MATCH (:Stock {id: 0})-[r:MOVES_WITH]-(b) WITH r.by AS by, labels(b) AS labels ORDER BY by \
        RETURN collect([by, labels])";
    assert_eq!(rows(&db, left), r#"[[["hand",["Stock"]],[null,["Fund"]]]]"#);

    // Rolled back, a call has changed nothing.
    let before = rows(&db, ids);
    let mut tx = db.begin().unwrap();
    tx.execute("MATCH (s:Stock {id: 1}) SET s.prices = null")
        .unwrap();
    let result = tx.execute(write).unwrap();
    let mut text = String::new();
    json::write_row(&mut text, &result.rows[0]);
    assert_eq!(text, "[7,21,6,6,3]");
    tx.rollback();
    assert_eq!(rows(&db, ids), before);
}

#[test]
fn stats_tell_the_same() {
    let db = stocks();
    assert_eq!(
        rows(
            &db,
            "CALL algo.correlate.stats('Stock', 'prices', {minCorrelation: 0.9}) \
             YIELD nodesCompared, nodePairsConsidered, correlatedPairs, correlationDistribution AS d, computeMillis \
             RETURN nodesCompared, nodePairsConsidered, correlatedPairs, d.min >= 0.9, d.max <= 1, computeMillis >= 0"
        ),
        "[8,28,12,true,true,true]"
    );
    assert_eq!(
        rows(
            &db,
            "CALL algo.correlate.stats('Nobody', 'prices') YIELD nodesCompared, correlationDistribution AS d RETURN nodesCompared, d.max"
        ),
        "[0,null]"
    );
}

/// Two series given by their times and values.
fn two(a: &str, b: &str) -> Database {
    let db = Database::in_memory();
    rows(
        &db,
        &format!("CREATE (:N {{id: 1, s: {a}}}), (:N {{id: 2, s: {b}}}), (:N {{id: 3}})"),
    );
    db
}

const FEW: &str = "minPoints: 2, minCorrelation: -1";

#[test]
fn changes_not_levels() {
    // Both rise, but when one rises more the other does less.
    let db = two(
        "ts.create([1, 2, 3, 4, 5], [100, 110, 112, 125, 126], {unit: 's'})",
        "ts.create([1, 2, 3, 4, 5], [100, 101, 111, 112, 124], {unit: 's'})",
    );
    let sign = |values: &str| {
        rows(
            &db,
            &format!(
                "CALL algo.correlate('N', 's', {{{FEW}{values}}}) YIELD correlation, points RETURN correlation > 0.8, correlation < -0.8, points"
            ),
        )
    };
    assert_eq!(sign(""), "[false,true,4]");
    assert_eq!(sign(", values: 'logReturn'"), "[false,true,4]");
    assert_eq!(sign(", values: 'diff'"), "[false,true,4]");
    assert_eq!(sign(", values: 'level'"), "[true,false,5]");
}

/// Changes go from one common point to the next, so they cover the same time in both.
#[test]
fn gaps_and_missing_points() {
    let db = two(
        "ts.create([1, 2, 3, 4, 5, 6], [100, 110, null, 99, 120, 130], {unit: 's'})",
        "ts.create([1, 2, 3, 4, 6, 7], [200, 220, 230, 198, 260, 5], {unit: 's'})",
    );
    // At 1, 2, 4 and 6 both have a value, and one always has twice that of the other.
    let call = |more: &str| {
        format!(
            "CALL algo.correlate('N', 's', {{{FEW}{more}}}) YIELD correlation, points RETURN round(correlation, 9), points"
        )
    };
    assert_eq!(rows(&db, &call("")), "[1.0,3]");
    assert_eq!(rows(&db, &call(", values: 'level'")), "[1.0,4]");
    assert_eq!(
        rows(&db, &call(", minPoints: 4").replace("minPoints: 2, ", "")),
        ""
    );
    assert_eq!(rows(&db, "CALL algo.correlate('N', 's')"), "");
}

#[test]
fn constant_and_empty_series() {
    let wave = "ts.create(range(1, 20), [i IN range(1, 20) | 10 + i % 3], {unit: 's'})";
    for other in [
        "ts.create(range(1, 20), [i IN range(1, 20) | 7], {unit: 's'})",
        "ts.create(range(1, 20), [i IN range(1, 20) | 100 * 1.01 ^ i], {unit: 's'})",
        "ts.create(range(1, 20), [i IN range(1, 20) | null], {unit: 's'})",
        "ts.create([], [])",
    ] {
        let db = two(wave, other);
        for config in [
            format!("{{{FEW}}}"),
            format!("{{{FEW}, period: '1m', window: '1h'}}"),
        ] {
            assert_eq!(
                rows(&db, &format!("CALL algo.correlate('N', 's', {config})")),
                "",
                "{other}"
            );
        }
        let stats =
            "CALL algo.correlate.stats('N', 's') YIELD nodesCompared, correlatedPairs RETURN *";
        assert_eq!(rows(&db, stats), "[0,2]");
    }
}

#[test]
fn periods_windows_and_zones() {
    // Minutes that never match, but whose hours do. The first day goes the other way.
    let hours = |shift: i64, sign: &str| {
        format!(
            "ts.create([h IN range(0, 47) | datetime('2024-01-01T00:00Z') + duration({{hours: h, minutes: {shift}}})], \
             [h IN range(0, 47) | 100 + (CASE WHEN h < 24 THEN {sign} ELSE 1 END) * (h * h % 7)], {{timezone: 'Europe/Prague'}})"
        )
    };
    let db = two(&hours(5, "1"), &hours(50, "-1"));
    let call = |more: &str| {
        rows(
            &db,
            &format!(
                "CALL algo.correlate('N', 's', {{{FEW}{more}}}) YIELD correlation, points RETURN correlation > 0.99, points"
            ),
        )
    };
    assert_eq!(call(""), "");
    assert_eq!(call(", period: '1h'"), "[false,47]");
    // The last point is at 23:50, so the window starts after 23:50 the day before.
    assert_eq!(call(", period: '1h', window: '1d'"), "[true,23]");
    assert_eq!(
        call(", period: duration('PT1H'), window: duration('PT12H')"),
        "[true,11]"
    );

    let db = two(
        &hours(5, "1"),
        &hours(5, "1").replace("Europe/Prague", "America/New_York"),
    );
    fails(
        &db,
        "algo.correlate('N', 's', {period: '1d'})",
        "algo.correlate: the series have different time zones, such as Europe/Prague and America/New_York: choose one with `timezone`",
    );
    let chosen = format!(
        "CALL algo.correlate('N', 's', {{{FEW}, period: '2h', timezone: 'UTC'}}) YIELD points RETURN points"
    );
    assert_eq!(rows(&db, &chosen), "[23]");
    // Points at equal instants need no calendar.
    assert_eq!(
        rows(
            &db,
            "CALL algo.correlate('N', 's') YIELD points RETURN points"
        ),
        "[47]"
    );
}

#[test]
fn wrong_input() {
    let db = stocks();
    let own = "column, period, window, timezone, values, minPoints, minCorrelation, topK";
    for (config, message) in [
        ("{nodeLabels: 'Stock'}", format!("unknown setting `nodeLabels` (known: {own})")),
        ("{column: 'open'}", "`prices` of node 0 has no column `open`, only `close`, `volume`".into()),
        ("{period: '1x'}", "`period`: the period '1x' has an unknown unit: use ns, us, ms, s, m (minutes), h, d, w, mo (months), q (quarters) or y".into()),
        ("{window: 5}", "`window` must be a period such as '1d', or a duration, not INTEGER".into()),
        ("{window: duration('P-1D')}", "`window` must be longer than zero, without a negative part".into()),
        ("{minPoints: 1}", "`minPoints` must be at least 2, not 1".into()),
        ("{topK: 0}", "`topK` must be at least 1, not 0".into()),
        ("{minCorrelation: 2}", "`minCorrelation` must be from -1 to 1, not 2".into()),
        ("{values: 'price'}", "`values` must be 'pctChange', 'logReturn', 'diff' or 'level', not 'price'".into()),
        ("{timezone: 'Mars'}", "`timezone` 'Mars' is not a known time zone".into()),
    ] {
        fails(&db, &format!("algo.correlate('Stock', 'prices', {config})"), &format!("algo.correlate: {message}"));
    }
    fails(
        &db,
        "algo.correlate('Stock', 'id')",
        "algo.correlate: `id` of node 0 is INTEGER, not a time series",
    );
    fails(
        &db,
        "algo.correlate.write('Stock', 'prices', {writeProperty: 'c'})",
        "algo.correlate.write: `writeRelationshipType` is required",
    );
    rows(
        &db,
        "MATCH (s:Stock) SET s.prices = ts.rename(s.prices, {close: 'bid'})",
    );
    fails(
        &db,
        "algo.correlate('Stock', 'prices')",
        "algo.correlate: `column` must name one of the columns of `prices`, as node 0 has `bid`, `volume`",
    );
}

/// The same from the pages of long series.
#[test]
fn persistent_storage_gives_the_same() {
    let dir = std::env::temp_dir().join(format!("graphbuff-correlate-{}", std::process::id()));
    let db = PersistentGraph::open(PersistentOptions::new(&dir)).map(Database::with_store);
    let create = "UNWIND range(0, 3) AS i CREATE (:S {id: i, v: ts.create( \
        [m IN range(0, 9999) | datetime('2024-01-01T00:00Z') + duration({minutes: m})], \
        [m IN range(0, 9999) | 100 + sin(m * (1 + i % 2)) + 0.1 * cos(m * (i + 2))])})";
    let memory = Database::in_memory();
    rows(&memory, create);
    let db = db.unwrap();
    rows(&db, create);
    for config in [
        "{}",
        "{period: '1h'}",
        "{window: '1d'}",
        "{period: '5m', window: '1w', topK: 1}",
    ] {
        let call = format!(
            "CALL algo.correlate('S', 'v', {config}) YIELD node1, node2, correlation, points RETURN node1.id, node2.id, correlation, points"
        );
        assert_eq!(rows(&db, &call), rows(&memory, &call), "{config}");
    }
    drop(db);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_timeout_stops_it() {
    let db: Database<MemoryGraph> = Database::in_memory();
    rows(
        &db,
        "UNWIND range(1, 400) AS i CREATE (:S {v: ts.create(range(i % 5, 5000 + i % 5), [t IN range(0, 5000) | 100 + sin(t * i)], {unit: 's'})})",
    );
    let options = QueryOptions::default().with_timeout(Duration::from_millis(100));
    let started = Instant::now();
    let error = db
        .execute_with_options(
            "CALL algo.correlate.stats('S', 'v')",
            &Default::default(),
            &options,
        )
        .unwrap_err();
    assert!(matches!(error, Error::Timeout(_)), "{error}");
    assert!(started.elapsed() < Duration::from_secs(5));
}
