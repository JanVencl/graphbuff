//! Per-query memory limits (`QueryOptions::max_memory`), counted by the counting allocator.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use graphbuff::accounting::{self, CountingAllocator};
use graphbuff::{
    BoxedStore, Database, Error, QueryOptions, ResultValue, RowSink, StorageMode, Value,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

const MIB: u64 = 1 << 20;

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "graphbuff-mem-{}-{}-{name}",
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

fn limited(db: &Database<BoxedStore>, q: &str, mib: u64) -> graphbuff::Result<graphbuff::QueryResult> {
    db.execute_with_options(q, &BTreeMap::new(), &QueryOptions::default().with_max_memory(mib * MIB))
}

fn int(db: &Database<BoxedStore>, q: &str) -> i64 {
    match &db.execute(q).unwrap().rows[0][0] {
        ResultValue::Int(i) => *i,
        other => panic!("{q}: {other:?}"),
    }
}

#[test]
fn counting_is_on() {
    assert!(accounting::is_counting());
    let before = accounting::thread_bytes();
    let v = vec![0u8; 10 << 20];
    assert!(accounting::thread_bytes() - before >= 10 << 20);
    drop(v);
    assert!(accounting::thread_bytes() - before < 1 << 20);
    // Exempt allocations are not counted.
    let kept = accounting::exempt(|| vec![0u8; 10 << 20]);
    assert!(accounting::thread_bytes() - before < 1 << 20);
    // Nested too: what an inner call frees (a cache evicting a page to load another)
    // counts once, as exempt.
    let other = accounting::exempt(|| {
        accounting::exempt(|| drop(kept));
        vec![0u8; 10 << 20]
    });
    assert!((accounting::thread_bytes() - before).abs() < 1 << 20);
    accounting::exempt(|| drop(other));
    assert!((accounting::thread_bytes() - before).abs() < 1 << 20);
}

#[test]
fn a_query_over_its_limit_stops() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let big = "UNWIND range(1, 3000000) AS i RETURN collect(i) AS all";
    let e = limited(&db, big, 32).unwrap_err();
    assert!(matches!(e, Error::MemoryLimit(_)), "{e}");
    assert!(e.to_string().contains("32 MiB"), "{e}");
    // Within the limit, and without one, it runs.
    assert_eq!(limited(&db, "UNWIND range(1, 1000) AS i RETURN sum(i)", 32).unwrap().rows.len(), 1);
    assert_eq!(db.execute(big).unwrap().rows.len(), 1);
}

#[test]
fn a_large_result_counts() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let e = limited(&db, "UNWIND range(1, 2000000) AS i RETURN i, toString(i) AS s", 32).unwrap_err();
    assert!(matches!(e, Error::MemoryLimit(_)), "{e}");
}

#[test]
fn a_writing_query_over_its_limit_is_rolled_back() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let e = limited(&db, "UNWIND range(1, 1000000) AS i CREATE (:N {i: i, s: 'some text'})", 16).unwrap_err();
    assert!(matches!(e, Error::MemoryLimit(_)), "{e}");
    assert_eq!(int(&db, "MATCH (n:N) RETURN count(n)"), 0);
    // In a transaction too, and the transaction ends.
    let mut tx = db.begin().unwrap();
    let options = QueryOptions::default().with_max_memory(16 * MIB);
    let e = tx
        .execute_with_options("UNWIND range(1, 3000000) AS i RETURN collect(i)", &BTreeMap::new(), &options)
        .unwrap_err();
    assert!(matches!(e, Error::MemoryLimit(_)), "{e}");
    drop(tx);
    // Batches committed before the limit is reached stay committed.
    let q = "UNWIND range(1, 200000) AS i CALL { WITH i CREATE (:B {i: i}) RETURN i AS j } IN TRANSACTIONS OF 1000 ROWS
             RETURN count(j)";
    let e = limited(&db, q, 16).unwrap_err();
    assert!(matches!(e, Error::MemoryLimit(_)), "{e}");
    let made = int(&db, "MATCH (b:B) RETURN count(b)");
    assert!(made > 0 && made < 200000 && made % 1000 == 0, "{made}");
}

#[test]
fn shared_caches_are_not_the_querys() {
    let dir = TempDir::new("persistent");
    let db = Database::open(StorageMode::persistent(&dir.0)).unwrap();
    db.execute("UNWIND range(1, 100000) AS i CREATE (:P {i: i, s: 'a fairly long string property ' + toString(i)})-[:R]->(:Q)")
        .unwrap();
    drop(db);
    let db = Database::open(StorageMode::persistent(&dir.0)).unwrap();
    // Reading every page fills the page cache (more than the limit); a filter streams.
    let r = limited(&db, "MATCH (p:P) WHERE p.s ENDS WITH ' 99999' RETURN p.i", 4).unwrap();
    assert_eq!(r.rows, [[ResultValue::Int(99999)]]);
    // The kernel cache (a CSR export of the graph) is built by the query that needs it.
    let r = limited(&db, "MATCH (:P)-[:R]->(q) RETURN count(q) AS n", 4).unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(100000));
    // Aggregation keeps its groups, not its input rows.
    let r = limited(&db, "MATCH (p:P) RETURN count(p.s) AS n", 4).unwrap();
    assert_eq!(r.rows[0][0], ResultValue::Int(100000));
    // Sorting holds its input rows: that is the query's memory.
    let e = limited(&db, "MATCH (p:P) WITH p.s AS s ORDER BY s RETURN count(s)", 4).unwrap_err();
    assert!(matches!(e, Error::MemoryLimit(_)), "{e}");
}

/// Counts the rows it is handed, keeping none.
#[derive(Default)]
struct Counter {
    columns: Vec<String>,
    rows: usize,
    stop_after: Option<usize>,
}

impl RowSink for Counter {
    fn columns(&mut self, columns: &[String]) -> graphbuff::Result<()> {
        self.columns = columns.to_vec();
        Ok(())
    }

    fn row(&mut self, _: Vec<ResultValue>) -> graphbuff::Result<()> {
        self.rows += 1;
        if self.stop_after == Some(self.rows) {
            return Err(Error::Cancelled("enough".into()));
        }
        Ok(())
    }
}

#[test]
fn a_streamed_result_is_not_held() {
    let dir = TempDir::new("streamed");
    let db = Database::open(StorageMode::persistent(&dir.0)).unwrap();
    let q = "UNWIND range(1, 1000) AS i UNWIND range(1, 2000) AS j RETURN i, toString(j) AS s";
    let options = QueryOptions::default().with_max_memory(32 * MIB);
    // Collected, the rows are over the limit; streamed, they pass through.
    assert!(matches!(limited(&db, q, 32), Err(Error::MemoryLimit(_))));
    let mut sink = Counter::default();
    let r = db.execute_streaming(q, &BTreeMap::new(), &options, &mut sink).unwrap();
    assert_eq!((sink.columns, sink.rows, r.rows.len()), (vec!["i".to_string(), "s".to_string()], 2000000, 0));
    // UNION drops repeats across its parts as they stream.
    let mut sink = Counter::default();
    db.execute_streaming("UNWIND [1, 2, 2] AS x RETURN x UNION UNWIND [2, 3] AS x RETURN x", &BTreeMap::new(), &options, &mut sink)
        .unwrap();
    assert_eq!(sink.rows, 3);
    // An error from the sink stops the query.
    let mut sink = Counter { stop_after: Some(10), ..Counter::default() };
    let e = db.execute_streaming(q, &BTreeMap::new(), &options, &mut sink).unwrap_err();
    assert!(matches!(e, Error::Cancelled(_)), "{e}");
    assert_eq!(sink.rows, 10);
    // A writing query commits, then hands its rows over.
    let mut sink = Counter::default();
    let r = db
        .execute_streaming("UNWIND range(1, 5) AS i CREATE (n:W {i: i}) RETURN n", &BTreeMap::new(), &options, &mut sink)
        .unwrap();
    assert_eq!((sink.rows, r.stats.nodes_created), (5, 5));
    assert_eq!(int(&db, "MATCH (n:W) RETURN count(n)"), 5);
}

#[test]
fn long_series_stay_within_the_limit() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let numbers = Value::list((0..1_000_000).map(Value::Int).collect());
    let params = BTreeMap::from([("n".to_string(), numbers)]);
    let run = |mib: u64| {
        let options = QueryOptions::default().with_max_memory(mib * MIB);
        db.execute_with_options("RETURN ts.create($n, $n, {unit: 's'})", &params, &options)
    };
    // 16 bytes a point: stopped while the points are read.
    let before = accounting::thread_bytes();
    assert!(matches!(run(4), Err(Error::MemoryLimit(_))));
    assert!(accounting::thread_bytes() - before < 1 << 20);
    assert_eq!(
        run(200).unwrap().rows[0][0].as_series().unwrap().len(),
        1_000_000
    );
}

/// `ts.*` functions stop before they have taken all of their memory: their list, map or text
/// would be far over the limit.
#[test]
fn time_series_functions_stop_at_the_limit() {
    const POINTS: i64 = 200_000;
    let db = Database::open(StorageMode::InMemory).unwrap();
    let numbers = Value::list((0..POINTS).map(Value::Int).collect());
    let shuffled = Value::list((0..POINTS).map(|i| Value::Int(i * 7919 % POINTS)).collect());
    let text: Vec<String> = (0..POINTS).map(|i| format!("[{i},{i}]")).collect();
    let mut params = BTreeMap::from([
        ("n".to_string(), numbers),
        ("r".to_string(), shuffled),
        (
            "j".to_string(),
            Value::string(format!("[{}]", text.join(","))),
        ),
    ]);
    let run = |q: &str, params: &BTreeMap<String, Value>, mib: u64| {
        db.execute_with_options(
            q,
            params,
            &QueryOptions::default().with_max_memory(mib * MIB),
        )
    };
    let made = run("RETURN ts.create($n, $n, {unit: 's'})", &params, 100).unwrap();
    params.insert(
        "s".into(),
        Value::Series(made.rows[0][0].as_series().unwrap().clone()),
    );
    for q in [
        "RETURN ts.create($n, $n, {unit: 's'})",
        "RETURN ts.create($r, $n, {unit: 's'})",
        "RETURN ts.fromJson($j, {unit: 's'})",
        "RETURN size(ts.toJson($s))",
        "RETURN size(ts.toJson($s, {shape: 'rows'}))",
        "RETURN size(ts.times($s))",
        "RETURN size(ts.values($s))",
        "RETURN size(ts.toRows($s))",
        "RETURN $n",
    ] {
        let before = accounting::thread_bytes();
        assert!(
            matches!(run(q, &params, 2), Err(Error::MemoryLimit(_))),
            "{q}"
        );
        // Parts of lists are freed on another thread, which this one does not see.
        if !q.contains("toRows") {
            assert!(accounting::thread_bytes() - before < MIB as i64, "{q}");
        }
        assert!(run(q, &params, 400).is_ok(), "{q}");
    }
}

/// Compressing and reading a stored series count too, and a stopped write leaves nothing.
#[test]
fn storing_a_long_series_stops_at_the_limit() {
    let dir = TempDir::new("series");
    let db = Database::open(StorageMode::persistent(&dir.0)).unwrap();
    let mut b = graphbuff::SeriesBuilder::new(["v"]).unwrap();
    for i in 0..300_000 {
        b.push(i, &[(i as f64).sqrt()]).unwrap();
    }
    let params = BTreeMap::from([("s".to_string(), Value::from(b.finish().unwrap()))]);
    let run = |q: &str, mib: u64| {
        db.execute_with_options(
            q,
            &params,
            &QueryOptions::default().with_max_memory(mib * MIB),
        )
    };
    run("CREATE (:N {v: 1})", 1).unwrap();
    assert!(matches!(
        run("MATCH (n:N) SET n.v = 2, n.p = $s", 1),
        Err(Error::MemoryLimit(_))
    ));
    assert_eq!(int(&db, "MATCH (n:N) WHERE n.p IS NULL RETURN n.v"), 1);
    run("MATCH (n:N) SET n.v = 2, n.p = $s", 200).unwrap();
    assert!(matches!(
        run("MATCH (n:N) RETURN size(n.p)", 1),
        Err(Error::MemoryLimit(_))
    ));
    assert_eq!(int(&db, "MATCH (n:N) WHERE n.p IS NOT NULL RETURN n.v"), 2);
    let same = || {
        let r = db.execute_with_params("MATCH (n:N) RETURN n.p = $s", &params);
        r.unwrap().rows[0][0] == ResultValue::Bool(true)
    };
    assert!(same());
    // To change much of it counts as well.
    let add = "MATCH (n:N) CALL ts.append(n, 'p', $s) YIELD replaced RETURN replaced";
    assert!(matches!(run(add, 1), Err(Error::MemoryLimit(_))));
    assert_eq!(run(add, 200).unwrap().rows[0][0], ResultValue::Int(300_000));
    assert!(same());
    let remove = "MATCH (n:N) CALL ts.deleteRange(n, 'p', 100, 299900, {unit: 'ns'}) YIELD removed RETURN removed";
    assert_eq!(
        run(remove, 20).unwrap().rows[0][0],
        ResultValue::Int(299_800)
    );
}

/// Windows take memory for the result, for their starts if they are of time, and for what they
/// hold, also when they are longer than the series. Matches and new points take some too.
#[test]
fn long_results_stop_at_the_limit() {
    let db = Database::open(StorageMode::InMemory).unwrap();
    let mut b = graphbuff::SeriesBuilder::new(["v"]).unwrap();
    for i in 0..500_000 {
        b.push(i * 1_000_000_000, &[(i * 7919 % 1000) as f64])
            .unwrap();
    }
    let params = BTreeMap::from([("s".to_string(), Value::from(b.finish().unwrap()))]);
    // The result alone takes 4 MB.
    for call in [
        "ts.rolling($s, 10, 'avg')",
        "ts.rolling($s, 200000, 'stdev')",
        "ts.rolling($s, 100000000, 'median')",
        "ts.rolling($s, '1h', 'max')",
        "ts.rolling($s, '1mo', 'sum')",
        "ts.expanding($s, 'min')",
        "ts.expanding($s, 'median')",
        "ts.asof($s, ts.shift($s, duration('PT0.5S')), {prefixes: ['', 'b_']})",
        "ts.asFreq(ts.slice($s, 0, 2, {unit: 's'}), '1s', {to: 500000, unit: 's'})",
    ] {
        let run = |mib: u64| {
            let options = QueryOptions::default().with_max_memory(mib * MIB);
            db.execute_with_options(&format!("RETURN size({call})"), &params, &options)
        };
        let before = accounting::thread_bytes();
        assert!(matches!(run(2), Err(Error::MemoryLimit(_))), "{call}");
        assert!(accounting::thread_bytes() - before < MIB as i64, "{call}");
        assert_eq!(run(100).unwrap().rows[0][0], ResultValue::Int(500_000));
    }
}
