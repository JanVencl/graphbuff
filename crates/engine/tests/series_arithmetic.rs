//! Operators on series, and the functions of single values.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use graphbuff::accounting::CountingAllocator;
use graphbuff::{
    BoxedStore, Database, Error, QueryOptions, ResultValue, Series, SeriesBuilder, StorageMode,
    Value, json,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn memory() -> Database<BoxedStore> {
    Database::open(StorageMode::InMemory).unwrap()
}

fn params(entries: &[(&str, Value)]) -> BTreeMap<String, Value> {
    let entries = entries.iter().map(|(k, v)| (k.to_string(), v.clone()));
    entries.collect()
}

const DATA: &str =
    "WITH ts.create([1, 2, 3, 4], {a: [1, 2, null, 4], b: [10, 0, 30, -40]}, {unit: 's'}) AS s,
     ts.create([2, 3, 4, 5], {a: [5, 6, 0, 8], b: [1, 1, 2, 2]}, {unit: 's'}) AS t,
     ts.create([1, 2, 4], [2, null, 0], {unit: 's'}) AS one ";

/// `RETURN <expression>` over `s`, `t` and `one`, as JSON.
fn result(expression: &str) -> Result<String, String> {
    let q = format!("{DATA} RETURN {expression}");
    let result = memory().execute(&q).map_err(|e| e.to_string())?;
    let mut out = String::new();
    json::write_row(&mut out, &result.rows[0]);
    Ok(out[1..out.len() - 1].to_string())
}

/// The columns `a` and `b` of `expression`.
#[track_caller]
fn columns(expression: &str, times: &str, a: &str, b: &str) {
    let got = result(&format!(
        "[[x IN ts.times({expression}) | x.epochSeconds], ts.values({expression}, 'a'), ts.values({expression}, 'b')]"
    ));
    assert_eq!(got.unwrap(), format!("[{times},{a},{b}]"), "{expression}");
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let e = result(expression).expect_err(expression);
    assert!(e.contains(message), "{expression}: {e}");
}

#[test]
fn a_series_and_a_number() {
    let t = "[1,2,3,4]";
    columns("(s + 1)", t, "[2.0,3.0,null,5.0]", "[11.0,1.0,31.0,-39.0]");
    columns("(1 + s)", t, "[2.0,3.0,null,5.0]", "[11.0,1.0,31.0,-39.0]");
    columns(
        "(s - 1.5)",
        t,
        "[-0.5,0.5,null,2.5]",
        "[8.5,-1.5,28.5,-41.5]",
    );
    columns(
        "(1 - s)",
        t,
        "[0.0,-1.0,null,-3.0]",
        "[-9.0,1.0,-29.0,41.0]",
    );
    columns("(s * 2)", t, "[2.0,4.0,null,8.0]", "[20.0,0.0,60.0,-80.0]");
    // Floats, also with integers.
    columns("(s / 4)", t, "[0.25,0.5,null,1.0]", "[2.5,0.0,7.5,-10.0]");
    columns(
        "(20 / s)",
        t,
        "[20.0,10.0,null,5.0]",
        "[2.0,null,0.6666666666666666,-0.5]",
    );
    columns("(s % 3)", t, "[1.0,2.0,null,1.0]", "[1.0,0.0,0.0,-1.0]");
    columns(
        "(s ^ 2)",
        t,
        "[1.0,4.0,null,16.0]",
        "[100.0,0.0,900.0,1600.0]",
    );
    columns(
        "(2 ^ (s / 10))",
        t,
        "[1.0717734625362931,1.148698354997035,null,1.3195079107728942]",
        "[2.0,1.0,8.0,0.0625]",
    );
    columns("(+s)", t, "[1.0,2.0,null,4.0]", "[10.0,0.0,30.0,-40.0]");
    columns(
        "(0 - (-s))",
        t,
        "[1.0,2.0,null,4.0]",
        "[10.0,0.0,30.0,-40.0]",
    );
    columns(
        "(-s)",
        t,
        "[-1.0,-2.0,null,-4.0]",
        "[-10.0,-0.0,-30.0,40.0]",
    );
}

#[test]
fn two_series_meet_at_the_times_of_both() {
    let t = "[2,3,4]";
    columns("(s + t)", t, "[7.0,null,4.0]", "[1.0,31.0,-38.0]");
    columns("(s / t)", t, "[0.4,null,null]", "[0.0,30.0,-20.0]");
    columns("(s % t)", t, "[2.0,null,null]", "[0.0,0.0,-0.0]");
    // A single column goes with every other one.
    let t = "[1,2,4]";
    columns("(s * one)", t, "[2.0,null,0.0]", "[20.0,null,-0.0]");
    columns("(one - s)", t, "[1.0,null,-4.0]", "[-8.0,null,40.0]");
    columns(
        "(s / ts.select(s, 'a'))",
        "[1,2,3,4]",
        "[1.0,1.0,null,1.0]",
        "[10.0,0.0,null,-10.0]",
    );
    // Columns pair up by name, in the order on the left.
    columns(
        "(s - ts.select(s, ['b', 'a']))",
        "[1,2,3,4]",
        "[0.0,0.0,null,0.0]",
        "[0.0,0.0,0.0,0.0]",
    );
    assert_eq!(
        result("ts.columns(ts.select(s, ['b', 'a']) - s)").unwrap(),
        r#"["b","a"]"#
    );
    // Two single columns: the name on the left.
    assert_eq!(
        result("ts.columns(one + ts.select(s, 'b'))").unwrap(),
        r#"["value"]"#
    );
    assert_eq!(
        result("ts.columns(ts.select(s, 'b') + one)").unwrap(),
        r#"["b"]"#
    );
    // No time in common.
    assert_eq!(
        result("size(s + ts.shift(s, duration('PT1H')))").unwrap(),
        "0"
    );
}

#[test]
fn division_by_zero_is_a_gap_and_overflow_infinite() {
    assert_eq!(
        result("size(ts.dropGaps(s / 0, {when: 'any'}))").unwrap(),
        "0"
    );
    assert_eq!(
        result("ts.values(s * 1e308 * 10, 'a')").unwrap(),
        r#"["Infinity","Infinity",null,"Infinity"]"#
    );
    assert_eq!(
        result("ts.values(s ^ -1, 'b')").unwrap(),
        "[0.1,null,0.03333333333333333,-0.025]"
    );
    // No number: a root of a negative one, and infinity less itself.
    assert_eq!(
        result("ts.values(s ^ 0.5, 'b')").unwrap(),
        "[3.1622776601683795,0.0,5.477225575051661,null]"
    );
    assert_eq!(
        result("ts.values(s * (1.0 / 0.0) - s * (1.0 / 0.0), 'a')").unwrap(),
        "[null,null,null,null]"
    );
    // A gap stays one, whatever the power.
    assert_eq!(
        result("[ts.values(s ^ 0, 'a'), ts.values(1 ^ s, 'a')]").unwrap(),
        "[[1.0,1.0,null,1.0],[1.0,1.0,null,1.0]]"
    );
    assert_eq!(
        result("ts.values(1 ^ (s * (0.0 / 0.0)), 'a')").unwrap(),
        "[null,null,null,null]"
    );
}

#[test]
fn null_and_other_types() {
    for q in [
        "s + null",
        "null - s",
        "s * null",
        "null / s",
        "s % null",
        "null ^ s",
        "-(s + null)",
    ] {
        assert_eq!(result(q).unwrap(), "null", "{q}");
    }
    assert_eq!(result("size([1] + s) + size(s + [1, 2])").unwrap(), "5");
    assert_eq!(result("size([s] + [t])").unwrap(), "2");
    fails("s + 'x'", "cannot apply '+' to SERIES and STRING");
    fails("s + s.x", "SERIES");
    fails(
        "date('2024-01-01') - s",
        "cannot apply '-' to DATE and SERIES",
    );
    fails(
        "duration('P1D') * s",
        "cannot apply '*' to DURATION and SERIES",
    );
    fails("s * 'x'", "expects numbers");
    fails("true + s", "cannot apply '+' to BOOLEAN and SERIES");
}

#[test]
fn errors_say_what_does_not_fit() {
    fails(
        "s + ts.rename(s, {b: 'c'})",
        "cannot apply '+': the series on the left has no column `c`: both need the same columns, or one of them a single column",
    );
    fails(
        "ts.join([s, one]) * s",
        "cannot apply '*': the series on the right has no column `value`",
    );
    let zone = |z: &str| format!("ts.merge([s], {{timezone: '{z}'}})");
    let (prague, york) = (zone("Europe/Prague"), zone("America/New_York"));
    fails(
        &format!("{prague} - {york}"),
        "cannot apply '-': the series have different time zones, Europe/Prague and America/New_York. \
         ts.merge([series], {timezone: 'Europe/Prague'}) gives a series another one",
    );
    for q in [
        format!("{prague} + s"),
        format!("s + {prague}"),
        format!("-{prague} * 2"),
    ] {
        assert_eq!(
            result(&format!("ts.info({q}).zone")).unwrap(),
            r#""Europe/Prague""#,
            "{q}"
        );
    }
}

#[test]
fn functions_of_single_values() {
    let t = "[1,2,3,4]";
    columns("ts.abs(s)", t, "[1.0,2.0,null,4.0]", "[10.0,0.0,30.0,40.0]");
    columns(
        "ts.log(s, 2)",
        t,
        "[0.0,1.0,null,2.0]",
        "[3.321928094887362,null,4.906890595608519,null]",
    );
    columns(
        "ts.log(s * 100, 10)",
        t,
        "[2.0,2.3010299956639813,null,2.6020599913279625]",
        "[3.0,null,3.4771212547196626,null]",
    );
    assert_eq!(
        result("ts.values(ts.log(s), 'a')").unwrap(),
        "[0.0,0.6931471805599453,null,1.3862943611198906]"
    );
    columns(
        "ts.clip(s, 2, 20)",
        t,
        "[2.0,2.0,null,4.0]",
        "[10.0,2.0,20.0,2.0]",
    );
    columns(
        "ts.clip(s, null, 1.5)",
        t,
        "[1.0,1.5,null,1.5]",
        "[1.5,0.0,1.5,-40.0]",
    );
    columns(
        "ts.clip(s, 1.5)",
        t,
        "[1.5,2.0,null,4.0]",
        "[10.0,1.5,30.0,1.5]",
    );
    // As `round()` does, number by number.
    for digits in ["", ", 0", ", 1", ", 2", ", -1", ", 20"] {
        let q = format!(
            "UNWIND [2.675, -2.675, 2.5, -2.5, 0.05, 1234.5678, 15, 1e300, 1e-9] AS x
             WITH x, ts.values(ts.round(ts.create([date('2024-01-02')], [x]){digits}))[0] AS got, round(x{digits}) AS want
             RETURN collect(CASE WHEN got = want THEN null ELSE [x, got, want] END)"
        );
        let r = memory().execute(&q).unwrap();
        assert_eq!(r.rows[0][0], ResultValue::List(vec![]), "{digits}");
    }
    for q in [
        "ts.abs(null)",
        "ts.log(null)",
        "ts.log(s, null)",
        "ts.round(s, null)",
        "ts.clip(null, 1, 2)",
    ] {
        assert_eq!(result(q).unwrap(), "null", "{q}");
    }
    fails(
        "ts.abs(1)",
        "ts.abs(): the series must be a SERIES, not INTEGER",
    );
    fails(
        "ts.log(s, 1)",
        "ts.log(): the base must be a number above zero other than 1, not 1",
    );
    fails(
        "ts.log(s, -2)",
        "ts.log(): the base must be a number above zero",
    );
    fails(
        "ts.log(s, 'x')",
        "ts.log(): the base must be a number, not STRING",
    );
    fails(
        "ts.round(s, 1.5)",
        "ts.round(): the number of digits must be an integer, not FLOAT",
    );
    fails(
        "ts.clip(s, 3, 2)",
        "ts.clip(): the lower bound 3 is above the upper bound 2",
    );
    fails(
        "ts.clip(s, 'x')",
        "ts.clip(): the lower bound must be a number or null, not STRING",
    );
}

/// The same operators in every place that evaluates expressions, on stored and given series.
#[test]
fn every_way_to_run_a_query_agrees() {
    let dir = std::env::temp_dir().join(format!("graphbuff-arithmetic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let stores = [
        StorageMode::InMemory,
        StorageMode::Persistent(graphbuff::PersistentOptions::new(&dir)),
    ];
    for mode in stores {
        let db = Database::open(mode).unwrap();
        db.execute(
            "UNWIND range(1, 3000) AS i
             CREATE (:S {i: i, k: i % 3, s: ts.create([1, 2], [i, i * 2], {unit: 's'})})",
        )
        .unwrap();
        let sum = |q: &str| {
            for _ in 0..2 {
                // The second time from the plan cache.
                let r = db.execute(q).unwrap_or_else(|e| panic!("{q}: {e}"));
                let got: f64 = r.rows.iter().map(|r| r[0].as_float().unwrap()).sum();
                assert_eq!(got, 27009000.0, "{q}");
            }
        };
        // Each row gives 3 * (i * 2).
        sum("MATCH (n:S) RETURN ts.last(n.s * 3).value AS x");
        sum("MATCH (n:S) WITH n.s * 3 AS x RETURN ts.last(x).value");
        sum(
            "MATCH (n:S) WITH n, n.s + n.s AS x WHERE ts.last(x - n.s).value > 0 RETURN ts.last(x + n.s).value",
        );
        sum("MATCH (n:S) RETURN sum(ts.last(n.s + 2 * n.s).value)");
        sum("MATCH (n:S) RETURN sum(ts.last(3 * n.s).value) AS x, n.k AS k ORDER BY k");
        sum(
            "MATCH (n:S) WITH n ORDER BY n.i RETURN ts.last(reduce(a = n.s, i IN [1, 2] | a + n.s)).value",
        );
        sum(
            "MATCH (n:S) RETURN CASE WHEN n.k = 0 THEN ts.last(-n.s * -3).value ELSE ts.last(n.s / 0.25 - n.s).value END",
        );
        let mut store = db
            .execute("MATCH (n:S {i: 7}) SET n.s = n.s ^ 2 RETURN ts.values(n.s)")
            .unwrap();
        assert_eq!(
            store.rows.remove(0).remove(0),
            ResultValue::List(vec![ResultValue::Float(49.0), ResultValue::Float(196.0)])
        );
        // One plan for a parameter of several types.
        let q = "RETURN $a + $b AS x";
        let s: Value = series(&[(1, 1.0)]).into();
        let kinds: [(Value, Value, &str); 4] = [
            (s.clone(), Value::Int(1), "SERIES"),
            (Value::Int(1), Value::Int(1), "INTEGER"),
            (Value::list(vec![]), s.clone(), "LIST"),
            (s.clone(), s.clone(), "SERIES"),
        ];
        for (a, b, kind) in kinds {
            let r = db
                .execute_with_params(q, &params(&[("a", a), ("b", b)]))
                .unwrap();
            let got = match &r.rows[0][0] {
                ResultValue::Series(_) => "SERIES",
                ResultValue::List(_) => "LIST",
                ResultValue::Int(_) => "INTEGER",
                _ => "other",
            };
            assert_eq!(got, kind);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn series(points: &[(i64, f64)]) -> Series {
    let mut b = SeriesBuilder::new(["v"]).unwrap();
    for &(t, v) in points {
        b.push(t, &[v]).unwrap();
    }
    b.finish().unwrap()
}

/// `RETURN <expression>` with the series `a` and `b` as parameters.
fn computed(db: &Database<BoxedStore>, expression: &str, a: &Series, b: &Series) -> Arc<Series> {
    let given = params(&[
        ("a", a.clone().into()),
        ("b", b.clone().into()),
        ("k", 3.into()),
    ]);
    let r = db
        .execute_with_params(&format!("RETURN {expression}"), &given)
        .unwrap();
    r.rows[0][0].as_series().expect("a series").clone()
}

/// Pseudo-random series against a map from time to value, for every operator.
#[test]
fn operators_agree_with_a_plain_model() {
    let mut state = 9u64;
    let mut random = |n: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let db = memory();
    type Model = BTreeMap<i64, f64>;
    type Operator = (&'static str, fn(f64, f64) -> f64);
    let ops: [Operator; 6] = [
        ("+", |x, y| x + y),
        ("-", |x, y| x - y),
        ("*", |x, y| x * y),
        ("/", |x, y| if y == 0.0 { f64::NAN } else { x / y }),
        ("%", |x, y| x % y),
        ("^", |x, y| {
            if x == 0.0 && y < 0.0 {
                f64::NAN
            } else {
                x.powf(y)
            }
        }),
    ];
    let model = |s: &Series| -> Vec<(i64, Option<u64>)> {
        let values = s.points().map(|p| (p.time(), p.value(0)));
        values
            .map(|(t, v)| (t, (!v.is_nan()).then_some(v.to_bits())))
            .collect()
    };
    for _ in 0..40 {
        let mut one = || -> Model {
            let step = 1 + random(3) as i64;
            (0..random(2500) as i64)
                .filter_map(|t| {
                    let v = random(9) as f64 - 4.0;
                    (random(8) > 0).then_some((t * step, if random(6) == 0 { f64::NAN } else { v }))
                })
                .collect()
        };
        let (a, b) = (one(), one());
        let made = |m: &Model| series(&m.iter().map(|(&t, &v)| (t, v)).collect::<Vec<_>>());
        let (s, t) = (made(&a), made(&b));
        for (op, f) in ops {
            let f = |x: f64, y: f64| {
                let v = f(x, y);
                (!x.is_nan() && !y.is_nan() && !v.is_nan()).then_some(v.to_bits())
            };
            let both: Vec<_> = a
                .iter()
                .filter_map(|(t, &x)| Some((*t, f(x, *b.get(t)?))))
                .collect();
            assert_eq!(
                model(&computed(&db, &format!("$a {op} $b"), &s, &t)),
                both,
                "{op}"
            );
            let right: Vec<_> = a.iter().map(|(t, &x)| (*t, f(x, 3.0))).collect();
            assert_eq!(
                model(&computed(&db, &format!("$a {op} $k"), &s, &t)),
                right,
                "{op}"
            );
            let left: Vec<_> = a.iter().map(|(t, &x)| (*t, f(3.0, x))).collect();
            assert_eq!(
                model(&computed(&db, &format!("$k {op} $a"), &s, &t)),
                left,
                "{op}"
            );
        }
        // Laws, exact with small whole numbers: of values where both have one.
        let same = |x: &str, y: &str| {
            assert_eq!(
                computed(&db, x, &s, &t),
                computed(&db, y, &s, &t),
                "{x} = {y}"
            );
        };
        same("$a + $b", "$b + $a");
        same("$a * $b", "$b * $a");
        same("($a + $b) - $b", "$a + $b * 0");
        same("$a - $b", "$a + -$b");
        same("($a + $b) * $k", "$a * $k + $b * $k");
        same("-(-$a)", "$a");
        same("($a + $b) + $k", "$a + ($b + $k)");
    }
}

#[test]
fn timeout_and_memory_limit_hold() {
    let db = memory();
    let points: Vec<_> = (0..1_000_000).map(|t| (t, t as f64)).collect();
    let given = params(&[("s", series(&points).into())]);
    let slow = QueryOptions::default().with_timeout(Duration::from_millis(20));
    for q in [
        "$s + $s",
        "$s * 2",
        "-$s",
        "ts.round($s / 3, 2)",
        "ts.clip($s, 1, 5)",
    ] {
        let q = format!("RETURN reduce(a = 0, i IN range(1, 100) | a + size({q})) AS n");
        let r = db.execute_with_options(&q, &given, &slow);
        assert!(matches!(r, Err(Error::Timeout(_))), "{q}: {r:?}");
    }
    let small = QueryOptions::default().with_max_memory(4 << 20);
    for q in ["$s + $s", "$s * 2"] {
        let r = db.execute_with_options(&format!("RETURN size({q})"), &given, &small);
        assert!(matches!(r, Err(Error::MemoryLimit(_))), "{q}: {r:?}");
    }
}
