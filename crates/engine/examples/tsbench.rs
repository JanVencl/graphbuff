//! Time series benchmark: the same prices kept on a node in three ways.
//!
//! ```text
//! cargo run --release -p graphbuff --example tsbench [-- --lengths 1000,100000 --reps N]
//!     [--store memory|hybrid|persistent] [--sync]
//! ```
//!
//! * `--lengths`: how many points a node has; 1,000, 10,000 and 100,000 without it. A million
//!   takes a few minutes.
//! * `--reps`: runs of each step, 7 without it. Steps that take long stop after 3 runs.
//! * `--store`: run one storage mode only.
//! * `--sync`: wait for the disk at every commit. Without it, the operating system writes later.
//!
//! The data: a price with two decimals and a whole volume per minute. It is kept as
//!
//! * **series:** one series, made and read with `ts.*` functions.
//! * **lists:** three list properties: times in milliseconds, prices, volumes. Read in Cypher.
//! * **JSON:** the text of a list of objects. This program, as the client, builds it, and
//!   parses it to read. Points are added in Cypher, at the end of the text, without parsing.
//! * **fromJson:** the same text, read in Cypher with `ts.fromJson`.
//!
//! Points are added to the series with `ts.append`, and once more with `ts.merge` and `SET`, which
//! write the whole series.
//!
//! A second table has the series again, written and read from Rust with the methods of
//! `GraphStore`, without Cypher.
//!
//! A third table computes with whole series: one times a number, one plus another, and the sum of
//! those of [`ROWS`] nodes, with `ts.sumAll` and by way of rows. `ts.asof` puts ten times as many
//! quotes beside trades, and `ts.asFreq` adds missing minutes.
//!
//! Each time is the median, from the data in the program to the commit, or from the query to
//! the answer in the program. There is no network: a server also has to send the texts and
//! lists that a client reads whole. All answers are checked.
//!
//! The files of a persistent store grow in steps, so their size says little about short series.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use graphbuff::{
    BoxedStore, Database, Entity, HybridOptions, NodeId, PersistentOptions, ResultValue, Series,
    SeriesBuilder, StorageMode, SyncPolicy, Value, open_store,
};

const MINUTE: i64 = 60_000;
const DAY: i64 = 1440 * MINUTE;
/// 2024-01-02T00:00Z in milliseconds.
const FIRST: i64 = 1_704_153_600_000;
/// Points of the range that is read, and of the batch that is added.
const RANGE: usize = 100;
/// Points of the rolling average.
const WINDOW: usize = 20;
/// Nodes with a series each, whose sum is computed, and the most points they may have together: in
/// series, and as rows.
const ROWS: usize = 100;
const MAX_POINTS: usize = 10_000_000;
const MAX_ROWS: usize = 1_000_000;
/// Larger than any log here, so that no checkpoint falls into a measurement.
const NO_CHECKPOINT: u64 = 1 << 40;

#[derive(Clone, Copy)]
struct Point {
    time: i64,
    close: f64,
    volume: f64,
}

/// A time and the values at it.
type Row = (i64, Vec<f64>);

/// The first `n` points of a random walk.
fn prices(n: usize) -> Vec<Point> {
    let mut state = 42u64;
    let mut random = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut cents = 10_000i64;
    (0..n as i64)
        .map(|i| {
            cents = (cents + random(21) as i64 - 10).max(100);
            Point {
                time: FIRST + i * MINUTE,
                close: cents as f64 / 100.0,
                volume: random(5000) as f64,
            }
        })
        .collect()
}

/// `points` as three lists, for the parameters of a query.
fn lists(points: &[Point]) -> BTreeMap<String, Value> {
    let list = |value: &dyn Fn(&Point) -> Value| Value::list(points.iter().map(value).collect());
    BTreeMap::from([
        ("t".to_string(), list(&|p| Value::Int(p.time))),
        ("c".to_string(), list(&|p| Value::Float(p.close))),
        ("v".to_string(), list(&|p| Value::Float(p.volume))),
    ])
}

/// `points` as JSON objects with commas between.
fn objects(points: &[Point]) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    for p in points {
        let comma = if text.is_empty() { "" } else { "," };
        let _ = write!(
            text,
            r#"{comma}{{"t":{},"c":{},"v":{}}}"#,
            p.time, p.close, p.volume
        );
    }
    text
}

/// What the client does with JSON text that it has read.
fn parse(result: ResultValue) -> Vec<Point> {
    let text = result.as_str().expect("the text");
    let rows: serde_json::Value = serde_json::from_str(text).expect("JSON");
    let rows = rows.as_array().expect("a list").iter();
    rows.map(|row| Point {
        time: row["t"].as_i64().expect("a time"),
        close: row["c"].as_f64().expect("a price"),
        volume: row["v"].as_f64().expect("a volume"),
    })
    .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kept {
    Series,
    Lists,
    Json,
    /// JSON, read with `ts.fromJson`.
    FromJson,
}

const KEPT: [(Kept, &str); 4] = [
    (Kept::Series, "series"),
    (Kept::Lists, "lists"),
    (Kept::Json, "JSON"),
    (Kept::FromJson, "fromJson"),
];

/// The reads, each with the answer to expect.
#[derive(Clone, Copy)]
enum Read {
    Range,
    Days,
    Rolling,
}

impl Read {
    /// The answer, computed from the points.
    fn of(self, points: &[Point]) -> Vec<Row> {
        match self {
            Read::Range => {
                let (from, to) = range(points.len());
                let points = points.iter().filter(|p| p.time >= from && p.time < to);
                points.map(|p| (p.time, vec![p.close, p.volume])).collect()
            }
            Read::Days => {
                let days = points.chunk_by(|a, b| a.time / DAY == b.time / DAY);
                days.map(|day| {
                    let volume = day.iter().map(|p| p.volume).sum();
                    (
                        day[0].time / DAY * DAY,
                        vec![day[day.len() - 1].close, volume],
                    )
                })
                .collect()
            }
            Read::Rolling => points
                .windows(WINDOW)
                .map(|w| {
                    (
                        w[WINDOW - 1].time,
                        vec![w.iter().map(|p| p.close).sum::<f64>() / WINDOW as f64],
                    )
                })
                .collect(),
        }
    }

    /// The query for `kept`; it gives rows of a time and values, a series, or the text.
    fn query(self, kept: Kept) -> String {
        let series = |s: &str| match self {
            Read::Range => format!("MATCH (p:P) RETURN ts.slice({s}, $from, $to, {{unit: 'ms'}})"),
            Read::Days => format!(
                "MATCH (p:P) RETURN ts.resample({s}, '1d', {{agg: {{c: 'last', v: 'sum'}}}})"
            ),
            Read::Rolling => {
                format!("MATCH (p:P) RETURN ts.rolling(ts.select({s}, 'c'), {WINDOW}, 'avg')")
            }
        };
        match (kept, self) {
            (Kept::Series, _) => series("p.s"),
            (Kept::FromJson, _) => series("ts.fromJson(p.j, {time: 't', unit: 'ms'})"),
            (Kept::Json, _) => "MATCH (p:P) RETURN p.j".to_string(),
            (Kept::Lists, Read::Range) => "MATCH (p:P) WITH p.t AS t, p.c AS c, p.v AS v \
                 UNWIND range(0, size(t) - 1) AS i \
                 WITH t[i] AS time, c, v, i WHERE $from <= time AND time < $to \
                 RETURN time, c[i], v[i]"
                .to_string(),
            (Kept::Lists, Read::Days) => format!(
                "MATCH (p:P) WITH p.t AS t, p.c AS c, p.v AS v \
                 UNWIND range(0, size(t) - 1) AS i \
                 WITH t[i] / {DAY} AS day, collect(c[i]) AS closes, sum(v[i]) AS volume \
                 RETURN day * {DAY}, closes[-1], volume ORDER BY day"
            ),
            (Kept::Lists, Read::Rolling) => format!(
                "MATCH (p:P) WITH p.t AS t, p.c AS c \
                 UNWIND range({WINDOW} - 1, size(t) - 1) AS i \
                 RETURN t[i], reduce(sum = 0.0, x IN c[i - {WINDOW} + 1..i + 1] | sum + x) / {WINDOW}"
            ),
        }
    }
}

/// The range to read, in the middle: from a time to before another.
fn range(points: usize) -> (i64, i64) {
    let from = FIRST + (points / 2) as i64 * MINUTE;
    (from, from + RANGE as i64 * MINUTE)
}

/// The directory for a store, not there yet.
fn new_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graphbuff-tsbench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn mode(store: &str, dir: &Path, sync: SyncPolicy) -> StorageMode {
    match store {
        "memory" => StorageMode::InMemory,
        "hybrid" => StorageMode::Hybrid(
            HybridOptions::new(dir)
                .sync(sync)
                .checkpoint_after_bytes(NO_CHECKPOINT),
        ),
        _ => StorageMode::Persistent(
            PersistentOptions::new(dir)
                .sync(sync)
                .checkpoint_after_bytes(NO_CHECKPOINT),
        ),
    }
}

/// A database with one node, and its directory if it has one.
struct Kit {
    db: Database<BoxedStore>,
    dir: Option<PathBuf>,
}

impl Kit {
    fn open(store: &str, sync: SyncPolicy) -> Kit {
        let dir = new_dir();
        let db = Database::open(mode(store, &dir, sync)).unwrap();
        db.execute("CREATE (:P {symbol: 'ACME'})").unwrap();
        Kit {
            db,
            dir: (store != "memory").then_some(dir),
        }
    }

    fn run(&self, query: &str, params: &BTreeMap<String, Value>) -> Vec<Vec<ResultValue>> {
        let result = self.db.execute_with_params(query, params);
        result.unwrap_or_else(|e| panic!("{query}: {e}")).rows
    }

    fn write(&self, kept: Kept, points: &[Point]) {
        match kept {
            Kept::Series => {
                let query = "MATCH (p:P) SET p.s = ts.create($t, {c: $c, v: $v}, {unit: 'ms'})";
                self.run(query, &lists(points))
            }
            Kept::Lists => self.run(
                "MATCH (p:P) SET p.t = $t, p.c = $c, p.v = $v",
                &lists(points),
            ),
            Kept::Json | Kept::FromJson => {
                let text = format!("[{}]", objects(points));
                self.run(
                    "MATCH (p:P) SET p.j = $j",
                    &BTreeMap::from([("j".into(), text.into())]),
                )
            }
        };
    }

    fn append(&self, kept: Kept, points: &[Point]) {
        match kept {
            Kept::Series => {
                let query = "MATCH (p:P) \
                    CALL ts.append(p, 's', {time: $t, c: $c, v: $v}, {unit: 'ms'}) YIELD added \
                    RETURN added";
                let rows = self.run(query, &lists(points));
                assert_eq!(rows[0][0].as_int(), Some(points.len() as i64));
                rows
            }
            Kept::Lists => {
                let query = "MATCH (p:P) SET p.t = p.t + $t, p.c = p.c + $c, p.v = p.v + $v";
                self.run(query, &lists(points))
            }
            Kept::Json | Kept::FromJson => {
                let query = "MATCH (p:P) SET p.j = left(p.j, size(p.j) - 1) + $j";
                let text = format!(",{}]", objects(points));
                self.run(query, &BTreeMap::from([("j".into(), text.into())]))
            }
        };
    }

    /// Adds to a series by setting it to a longer one.
    fn set_longer(&self, points: &[Point]) {
        let query = "MATCH (p:P) \
            SET p.s = ts.merge([p.s, ts.create($t, {c: $c, v: $v}, {unit: 'ms'})])";
        self.run(query, &lists(points));
    }

    /// Removes points from a series, `RANGE` of them before the time `to`.
    fn remove_before(&self, to: i64) {
        let query = "MATCH (p:P) \
            CALL ts.deleteRange(p, 's', null, $to, {unit: 'ms'}) YIELD removed RETURN removed";
        let rows = self.run(query, &BTreeMap::from([("to".to_string(), Value::Int(to))]));
        assert_eq!(rows[0][0].as_int(), Some(RANGE as i64));
    }

    /// The answer as the client gets it.
    fn read(&self, kept: Kept, read: Read, points: usize) -> Answer {
        let (from, to) = range(points);
        let params = BTreeMap::from([
            ("from".to_string(), Value::Int(from)),
            ("to".to_string(), Value::Int(to)),
        ]);
        let mut rows = self.run(&read.query(kept), &params);
        match kept {
            Kept::Lists => Answer::Rows(rows),
            Kept::Json => Answer::Computed(read.of(&parse(rows.remove(0).remove(0)))),
            Kept::Series | Kept::FromJson => Answer::Series(rows.remove(0).remove(0)),
        }
    }

    /// The points of `Read::Range` by `ts.range`, a function of the node instead of its property.
    fn range_function(&self, points: usize) -> Vec<Vec<ResultValue>> {
        let (from, to) = range(points);
        let params = BTreeMap::from([
            ("from".to_string(), Value::Int(from)),
            ("to".to_string(), Value::Int(to)),
        ]);
        let query = "MATCH (p:P) RETURN ts.range(p, 's', $from, $to, {unit: 'ms'})";
        self.run(query, &params)
    }

    /// Reads all points, as they are kept, or only the symbol of the node.
    fn read_property(&self, kept: Kept, all: bool) {
        let what = match kept {
            _ if !all => "p.symbol",
            Kept::Series => "p.s",
            Kept::Lists => "p.t, p.c, p.v",
            Kept::Json => "p.j",
            Kept::FromJson => "ts.fromJson(p.j, {time: 't', unit: 'ms'})",
        };
        let rows = self.run(&format!("MATCH (p:P) RETURN {what}"), &BTreeMap::new());
        assert_eq!(rows.len(), 1);
    }

    /// The bytes in the log, or in all files after a checkpoint.
    fn bytes(&self, log: bool) -> Option<u64> {
        let dir = self.dir.as_deref()?;
        if log {
            return Some(size(&dir.join("graph.wal")));
        }
        self.db.checkpoint().unwrap();
        Some(
            std::fs::read_dir(dir)
                .unwrap()
                .map(|f| size(&f.unwrap().path()))
                .sum(),
        )
    }
}

impl Drop for Kit {
    fn drop(&mut self) {
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

fn size(file: &Path) -> u64 {
    std::fs::metadata(file).map_or(0, |m| m.len())
}

enum Answer {
    Rows(Vec<Vec<ResultValue>>),
    Computed(Vec<Row>),
    Series(ResultValue),
}

impl Answer {
    fn rows(self) -> Vec<Row> {
        match self {
            Answer::Computed(rows) => rows,
            Answer::Rows(rows) => {
                let number = |v: &ResultValue| v.as_float().or(v.as_int().map(|i| i as f64));
                rows.iter()
                    .map(|row| {
                        let values = row[1..].iter().map(|v| number(v).expect("a number"));
                        (row[0].as_int().expect("a time"), values.collect())
                    })
                    .collect()
            }
            Answer::Series(ResultValue::Series(s)) => s
                .points()
                .map(|p| (p.time() / 1_000_000, p.values().collect::<Vec<f64>>()))
                // Windows that are not full yet.
                .filter(|(_, values)| values.iter().any(|v| !v.is_nan()))
                .collect(),
            Answer::Series(other) => panic!("not a series: {other:?}"),
        }
    }
}

/// Fails unless both have the same times and, up to rounding, the same values.
fn check(what: &str, got: &[Row], want: &[Row]) {
    let close = |a: &f64, b: &f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
    let same = got.len() == want.len()
        && got.iter().zip(want).all(|(a, b)| {
            a.0 == b.0 && a.1.len() == b.1.len() && a.1.iter().zip(&b.1).all(|(a, b)| close(a, b))
        });
    assert!(same, "{what}: a wrong answer");
}

/// The median milliseconds of `reps` runs of `step`, which gets the number of the run.
/// Steps that take long run only 3 times.
fn median(reps: usize, mut step: impl FnMut(usize)) -> f64 {
    let start = Instant::now();
    let mut runs = Vec::new();
    while runs.len() < reps && (runs.len() < 3 || start.elapsed().as_millis() < 1500) {
        let t = Instant::now();
        step(runs.len());
        runs.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    runs.sort_by(f64::total_cmp);
    runs[runs.len() / 2]
}

/// What was measured of one way to keep the points, in the order of [`STEPS`].
type Column = Vec<Option<f64>>;

const STEPS: [&str; 17] = [
    "write all, ms",
    "add 1 point, ms",
    "add 100 points, ms",
    "add 1 point with SET, ms",
    "remove the oldest 100 points, ms",
    "read 100 points, ms",
    "read 100 points with ts.range, ms",
    "days, ms",
    "rolling average, ms",
    "read all, ms",
    "read the symbol, ms",
    "files, bytes per point",
    "log to write all, bytes per point",
    "log to add 1 point, bytes",
    "log to add 100 points, bytes",
    "log to add 1 point with SET, bytes",
    "log to remove 100 points, bytes",
];

/// Measures every step for one way to keep `n` points.
fn measure(store: &str, sync: SyncPolicy, kept: Kept, n: usize, reps: usize) -> Column {
    // Enough for all that is added below.
    let all = prices(n + 200 * (RANGE + 2));
    let kit = Kit::open(store, sync);
    let empty = kit.bytes(false);
    let mut logged = kit.bytes(true);
    let mut log = |per: usize| {
        let before = std::mem::replace(&mut logged, kit.bytes(true));
        Some((logged? - before?) as f64 / per as f64)
    };

    kit.write(kept, &all[..n]);
    let log_all = log(n);
    let files = kit
        .bytes(false)
        .zip(empty)
        .map(|(full, empty)| (full - empty) as f64 / n as f64);
    let write = median(reps, |_| kit.write(kept, &all[..n]));

    let mut reads = Vec::new();
    for read in [Read::Range, Read::Days, Read::Rolling] {
        if let Read::Days = read {
            reads.push((kept == Kept::Series).then(|| {
                median(reps, |_| {
                    let rows = kit.range_function(n);
                    assert_eq!(rows[0][0].as_series().map(|s| s.len()), Some(RANGE));
                })
            }));
        }
        let mut answer = None;
        reads.push(Some(median(reps, |_| {
            answer = Some(kit.read(kept, read, n))
        })));
        check(
            "a read",
            &answer.expect("a run").rows(),
            &read.of(&all[..n]),
        );
    }

    for all in [true, false] {
        reads.push(Some(median(reps, |_| kit.read_property(kept, all))));
    }

    let mut have = n;
    let mut add = |points: usize| {
        log(1);
        kit.append(kept, &all[have..have + points]);
        have += points;
        let logged = log(1);
        let time = median(reps.min(100), |_| {
            kit.append(kept, &all[have..have + points]);
            have += points;
        });
        (Some(time), logged)
    };
    let (one, log_one) = add(1);
    let (batch, log_batch) = add(RANGE);
    check(
        "after adding",
        &kit.read(kept, Read::Days, n).rows(),
        &Read::Days.of(&all[..have]),
    );

    let (mut set, mut remove) = ((None, None), (None, None));
    if kept == Kept::Series {
        let mut gone = 0;
        let mut set_longer = || {
            kit.set_longer(&all[have..have + 1]);
            have += 1;
        };
        let mut remove_oldest = || {
            gone += RANGE;
            kit.remove_before(all[gone].time);
        };
        let mut both = |step: &mut dyn FnMut()| {
            log(1);
            step();
            let logged = log(1);
            (Some(median(reps.min(100), |_| step())), logged)
        };
        set = both(&mut set_longer);
        // A short series would be gone.
        if n > RANGE * (reps + 2) {
            remove = both(&mut remove_oldest);
        }
        check(
            "after removing",
            &kit.read(kept, Read::Rolling, n).rows(),
            &Read::Rolling.of(&all[gone..have]),
        );
    }

    if kept == Kept::FromJson {
        // Written as JSON is.
        return [&[None; 5], &reads[..], &[None; 6]].concat();
    }
    [
        &[Some(write), one, batch, set.0, remove.0],
        &reads[..],
        &[files, log_all, log_one, log_batch, set.1, remove.1],
    ]
    .concat()
}

const API_STEPS: [&str; 10] = [
    "write all, ms",
    "add 1 point, ms",
    "add 100 points, ms",
    "read 100 points, ms",
    "read all, ms",
    "read the symbol, ms",
    "log to add 1 point, bytes",
    "log to add 100 points, bytes",
    "pages changed by 1 point",
    "pages changed by 100 points",
];

/// Measures `n` points in a series without Cypher, in the order of [`API_STEPS`].
fn measure_api(store: &str, sync: SyncPolicy, n: usize, reps: usize) -> Column {
    /// A page and its number in the log of a persistent store.
    const LOGGED_PAGE: u64 = 8192 + 9;
    let all = prices(n + 200 * (RANGE + 1));
    let series = |points: &[Point]| {
        let mut b = SeriesBuilder::new(["c", "v"]).unwrap();
        for p in points {
            b.push(p.time * 1_000_000, &[p.close, p.volume]).unwrap();
        }
        Arc::new(b.finish().unwrap())
    };
    let dir = new_dir();
    let mut g: BoxedStore = open_store(&mode(store, &dir, sync)).unwrap();
    let symbol = BTreeMap::from([("symbol".to_string(), Value::from("ACME"))]);
    let node: NodeId = g.create_node(&["P".to_string()], symbol).unwrap();
    let entity = Entity::Node(node);
    let log = || (store != "memory").then(|| size(&dir.join("graph.wal")));

    let whole: Arc<Series> = series(&all[..n]);
    let write = median(reps, |_| {
        let value = Value::Series(whole.clone());
        g.set_node_property(node, "s", value).unwrap()
    });
    let (from, to) = range(n);
    let (from, to) = (Some(from * 1_000_000), Some(to * 1_000_000));
    let part = median(reps, |_| {
        let part = g.series_range(entity, "s", from, to).unwrap().unwrap();
        assert_eq!(part.len(), RANGE);
    });
    let read = median(reps, |_| {
        let got = g.node_property(node, "s").unwrap().unwrap();
        assert!(matches!(got, Value::Series(s) if s.len() == n));
    });
    let other = median(reps, |_| {
        assert!(g.node_property(node, "symbol").unwrap().is_some());
    });

    let mut have = n;
    let mut add = |points: usize| {
        let (mut logged, mut pages) = (Vec::new(), Vec::new());
        let time = median(reps.min(100), |_| {
            let new = series(&all[have..have + points]);
            have += points;
            let before = log();
            g.append_series(entity, "s", &new).unwrap();
            let bytes = log().zip(before).map(|(after, before)| after - before);
            logged.extend(bytes);
            pages.extend(bytes.map(|b| b / LOGGED_PAGE));
        });
        let median = |mut v: Vec<u64>| {
            v.sort_unstable();
            v.get(v.len() / 2).map(|&b| b as f64)
        };
        (
            time,
            median(logged),
            median(pages).filter(|_| store == "persistent"),
        )
    };
    let (one, log_one, pages_one) = add(1);
    let (batch, log_batch, pages_batch) = add(RANGE);
    assert_eq!(
        g.node_property(node, "s").unwrap(),
        Some(Value::Series(series(&all[..have])))
    );
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
    let times = [write, one, batch, part, read, other].map(Some);
    [&times[..], &[log_one, log_batch, pages_one, pages_batch]].concat()
}

const COMPUTE_STEPS: [&str; 6] = [
    "series * number, ms",
    "series + series, ms",
    "ts.asof, 10 times the quotes, ms",
    "ts.asFreq, 1 of 10 missing, ms",
    "ts.sumAll of 100 series, ms",
    "the same by way of rows, ms",
];

/// Measures computing with series of `n` prices, in the order of [`COMPUTE_STEPS`].
fn measure_compute(store: &str, sync: SyncPolicy, n: usize, reps: usize) -> Column {
    let kit = Kit::open(store, sync);
    let points = prices(n);
    kit.write(Kept::Series, &points);
    let none = BTreeMap::new();
    // Each with values and times of its own, as if written one by one.
    let other = "ts.shift(ts.shift(ts.select(p.s, 'c'), duration('PT1M')), duration('PT-1M'))";
    let copy = |nodes: usize| {
        let query =
            format!("MATCH (p:P) UNWIND range(1, {nodes}) AS i CREATE (:Q {{s: {other} + i}})");
        kit.run(&query, &none);
    };
    // The last value, and the number of points.
    let run = |query: &str, last: f64| {
        median(reps, |_| {
            let row = kit.run(query, &none).remove(0);
            let got = row[0].as_float().expect("a value");
            assert!(
                (got - last).abs() < 1e-6 * last,
                "{query}: {got}, not {last}"
            );
            assert_eq!(row[1].as_int(), Some(n as i64), "{query}");
        })
    };
    let result = "RETURN ts.last(x).c, size(x)";
    let last = points[n - 1].close;
    copy(1);
    let number = run(
        &format!("MATCH (p:P) WITH ts.select(p.s, 'c') * 2.5 AS x {result}"),
        last * 2.5,
    );
    let plus = run(
        &format!("MATCH (p:P), (q:Q) WITH ts.select(p.s, 'c') + q.s AS x {result}"),
        2.0 * last + 1.0,
    );
    let asof = nearest(&kit, n, reps);
    let freq = regular(&kit, n, reps);
    let (mut sum, mut rows) = (None, None);
    let total = ROWS as f64 * last + (ROWS * (ROWS + 1) / 2) as f64;
    if n * ROWS <= MAX_POINTS {
        kit.run("MATCH (q:Q) DELETE q", &none);
        copy(ROWS);
        let query = format!("MATCH (q:Q) WITH ts.sumAll(q.s) AS x {result}");
        sum = Some(run(&query, total));
    }
    if n * ROWS <= MAX_ROWS {
        let query = format!(
            "MATCH (q:Q) UNWIND ts.toRows(q.s) AS r WITH r.time AS t, sum(r.c) AS c \
             WITH ts.collect(t, {{c: c}}) AS x {result}"
        );
        rows = Some(run(&query, total));
    }
    vec![Some(number), Some(plus), Some(asof), Some(freq), sum, rows]
}

/// The time that `query` takes, which gives the number of points `size`, with the series `given`
/// as parameters.
fn sized(
    kit: &Kit,
    query: &str,
    given: [(&str, SeriesBuilder); 2],
    size: usize,
    reps: usize,
) -> f64 {
    let given = given.map(|(name, s)| (name.to_string(), Value::from(s.finish().unwrap())));
    let given = BTreeMap::from(given);
    median(reps, |_| {
        let row = kit.run(query, &given).remove(0);
        assert_eq!(row[0].as_int(), Some(size as i64), "{query}");
    })
}

/// The time for `ts.asof` of `n` trades and ten times as many quotes, all at times of their own.
fn nearest(kit: &Kit, n: usize, reps: usize) -> f64 {
    let mut trades = SeriesBuilder::new(["price"]).unwrap();
    let mut quotes = SeriesBuilder::new(["bid", "ask"]).unwrap();
    for i in 0..10 * n {
        let time = i as i64 * 1_000_000 + (i * 7919 % 900_000) as i64;
        quotes.push(time, &[i as f64, i as f64 + 1.0]).unwrap();
        if i % 10 == i / 10 % 10 {
            trades.push(time + 50_000, &[i as f64]).unwrap();
        }
    }
    let query = "RETURN size(ts.asof($a, $b))";
    sized(kit, query, [("a", trades), ("b", quotes)], n, reps)
}

/// The time for `ts.asFreq` that makes `n` minutes of a series without every tenth.
fn regular(kit: &Kit, n: usize, reps: usize) -> f64 {
    let mut s = SeriesBuilder::new(["close"]).unwrap();
    for i in (0..n).filter(|i| i % 10 != 5) {
        s.push(i as i64 * 60_000_000_000, &[i as f64]).unwrap();
    }
    let none = SeriesBuilder::new(["none"]).unwrap();
    let query = "RETURN size(ts.asFreq($a, '1m', {fill: 'previous'}))";
    sized(kit, query, [("a", s), ("b", none)], n, reps)
}

/// `v` with three digits that count, and commas between thousands.
fn number(v: f64) -> String {
    let decimals = match v {
        ..0.9995 => 3,
        ..9.995 => 2,
        ..99.95 => 1,
        _ => 0,
    };
    let text = format!("{v:.decimals$}");
    if decimals > 0 {
        return text;
    }
    let digits = text.as_bytes().rchunks(3).rev();
    digits
        .map(|d| std::str::from_utf8(d).unwrap())
        .collect::<Vec<_>>()
        .join(",")
}

/// Prints a row per step, without those that no column has.
fn table(names: &[&str], steps: &[&str], columns: &[Column]) {
    print!("{:<34}", "");
    names.iter().for_each(|name| print!("{name:>12}"));
    println!();
    for (i, step) in steps.iter().enumerate() {
        if columns.iter().all(|c| c[i].is_none()) {
            continue;
        }
        print!("{step:<34}");
        columns
            .iter()
            .for_each(|c| print!("{:>12}", c[i].map_or("-".into(), number)));
        println!();
    }
}

fn text_arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let lengths = text_arg("--lengths").unwrap_or_else(|| "1000,10000,100000".into());
    let lengths: Vec<usize> = lengths
        .split(',')
        .map(|n| {
            n.parse()
                .ok()
                .filter(|&n| n >= 2 * RANGE)
                .expect("--lengths: numbers from 200 up")
        })
        .collect();
    let reps = text_arg("--reps").map_or(7, |n| n.parse().expect("--reps: a number"));
    let only = text_arg("--store");
    let (sync, waits) = match std::env::args().any(|a| a == "--sync") {
        true => (SyncPolicy::EveryCommit, "every commit waits for the disk"),
        false => (SyncPolicy::OsBuffered, "commits do not wait for the disk"),
    };
    let build = if cfg!(debug_assertions) {
        "debug build"
    } else {
        "release build"
    };
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    println!(
        "{build}, {} {}, {cores} cores; median of up to {reps} runs, at least 3; {waits}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    for store in ["memory", "hybrid", "persistent"] {
        if only.as_deref().is_some_and(|only| only != store) {
            continue;
        }
        for &n in &lengths {
            println!("\n## {store}, {} points", number(n as f64));
            let columns = KEPT.map(|(kept, _)| measure(store, sync, kept, n, reps));
            table(&KEPT.map(|(_, name)| name), &STEPS, &columns);
            println!();
            table(
                &["Rust API"],
                &API_STEPS,
                &[measure_api(store, sync, n, reps)],
            );
            println!();
            table(
                &["Cypher"],
                &COMPUTE_STEPS,
                &[measure_compute(store, sync, n, reps)],
            );
        }
    }
}
