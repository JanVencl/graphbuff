//! Functions that read a series: `ts.toRows`, `ts.times`, `ts.values`, `ts.columns`,
//! `ts.first`, `ts.last`, `ts.info`, `ts.at` and `size`.

use std::collections::BTreeMap;
use std::sync::Arc;

use graphbuff::{Database, Error, ResultValue, SeriesBuilder, Value, json};

/// Three points, at seconds 10, 20 and 40, with a gap in `b`.
const S: &str = "ts.create([10, 20, 40], {b: [1, null, 3], a: [1.5, 2, 6]}, {unit: 's'})";
/// The same in a time zone, one column.
const ZONED: &str = "ts.create([10, 20, 40], [1, null, 3], {unit: 's', timezone: 'Europe/Prague'})";
const EMPTY: &str = "ts.create([], {b: [], a: []})";

fn eval(expression: &str) -> graphbuff::Result<ResultValue> {
    let result = Database::in_memory().execute(&format!("RETURN {expression}"))?;
    Ok(result.rows[0][0].clone())
}

/// `expression` gives what `expected`, as JSON, is.
#[track_caller]
fn gives(expression: &str, expected: &str) {
    let v = eval(expression).unwrap_or_else(|e| panic!("{expression}: {e}"));
    let mut row = String::new();
    json::write_row(&mut row, &[v]);
    assert_eq!(row, format!("[{expected}]"), "{expression}");
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let e = eval(expression).expect_err(expression);
    assert_eq!(e.to_string(), message, "{expression}");
}

#[test]
fn rows() {
    gives(
        &format!("ts.toRows({S})"),
        r#"[{"a":1.5,"b":1.0,"time":"1970-01-01T00:00:10Z"},{"a":2.0,"b":null,"time":"1970-01-01T00:00:20Z"},{"a":6.0,"b":3.0,"time":"1970-01-01T00:00:40Z"}]"#,
    );
    gives(
        &format!("ts.toRows({ZONED}, {{time: 't'}})[0]"),
        r#"{"t":"1970-01-01T01:00:10+01:00[Europe/Prague]","value":1.0}"#,
    );
    gives(
        &format!("[row IN ts.toRows({S}) WHERE row.a > 1.9 | row.time.second]"),
        "[20,40]",
    );
    gives(&format!("ts.toRows({EMPTY})"), "[]");
}

#[test]
fn a_column_named_like_the_time() {
    let s = "ts.create([1], {time: [5], b: [6]}, {unit: 's'})";
    for call in [
        format!("ts.toRows({s})"),
        format!("ts.first({s})"),
        format!("ts.last({s})"),
        format!("ts.at({s}, date())"),
    ] {
        let name = call.split('(').next().unwrap();
        fails(
            &call,
            &format!(
                "RuntimeError: {name}(): the series has a column `time`: option `time` must give the times another key"
            ),
        );
    }
    gives(
        &format!("ts.toRows({s}, {{time: 'at'}})"),
        r#"[{"at":"1970-01-01T00:00:01Z","b":6.0,"time":5.0}]"#,
    );
    let row = r#"{"at":"1970-01-01T00:00:01Z","b":6.0,"time":5.0}"#;
    gives(&format!("ts.first({s}, {{time: 'at'}})"), row);
    gives(&format!("ts.last({s}, {{time: 'at'}})"), row);
    gives(
        &format!("ts.at({s}, 1, 'exact', {{time: 'at', unit: 's'}})"),
        row,
    );
}

/// `ts.fromRows` takes back what `ts.toRows` gives, over the end of daylight saving time too.
#[test]
fn rows_make_an_equal_series() {
    for (zone, columns) in [
        (None, vec!["b", "a"]),
        (Some("Europe/Prague"), vec!["z", "time", "a"]),
    ] {
        let zone = zone.and_then(graphbuff::Tz::find);
        let mut b = SeriesBuilder::new(columns.clone()).unwrap().zone(zone);
        for i in 0..3000 {
            // Every 90 seconds from 2024-10-26T00:00Z.
            let values: Vec<f64> = (0..columns.len())
                .map(|c| {
                    if (i + c) % 5 == 0 {
                        f64::NAN
                    } else {
                        i as f64 / 7.0
                    }
                })
                .collect();
            b.push((1_729_900_800 + 90 * i as i64) * 1_000_000_000 + 1, &values)
                .unwrap();
        }
        let s = Value::Series(Arc::new(b.finish().unwrap()));
        let zone = zone.map_or(Value::Null, |z| Value::from(z.name()));
        let params = BTreeMap::from([("s".to_string(), s), ("zone".to_string(), zone)]);
        let q = "RETURN ts.fromRows(ts.toRows($s, {time: 't'}), {time: 't', timezone: $zone, columns: ts.columns($s)}) = $s, \
                 ts.create(ts.times($s), {v: ts.values($s, 'a')}, {timezone: $zone}) = \
                 ts.fromRows([r IN ts.toRows($s, {time: 't'}) | {time: r.t, v: r.a}], {timezone: $zone})";
        let r = Database::in_memory()
            .execute_with_params(q, &params)
            .unwrap();
        assert_eq!(
            r.rows[0],
            [ResultValue::Bool(true), ResultValue::Bool(true)]
        );
    }
}

#[test]
fn times_values_and_columns() {
    gives(
        &format!("ts.times({S})"),
        r#"["1970-01-01T00:00:10Z","1970-01-01T00:00:20Z","1970-01-01T00:00:40Z"]"#,
    );
    gives(
        &format!("ts.times({ZONED})[1]"),
        r#""1970-01-01T01:00:20+01:00[Europe/Prague]""#,
    );
    gives(&format!("ts.values({S}, 'b')"), "[1.0,null,3.0]");
    gives(&format!("ts.columns({S})"), r#"["a","b"]"#);
    // The only column needs no name.
    for column in ["", ", null", ", 'value'"] {
        gives(&format!("ts.values({ZONED}{column})"), "[1.0,null,3.0]");
    }
    for column in ["", ", null"] {
        fails(
            &format!("ts.values({S}{column})"),
            "RuntimeError: ts.values(): a series with several columns needs the name of one: `a`, `b`",
        );
    }
    fails(
        &format!("ts.values({S}, 'B')"),
        "RuntimeError: ts.values(): the series has no column `B`, only `a`, `b`",
    );
    fails(
        &format!("ts.values({S}, 1)"),
        "TypeError: ts.values(): the column must be a string, not INTEGER",
    );
}

#[test]
fn ends_and_info() {
    gives(
        &format!("ts.first({S})"),
        r#"{"a":1.5,"b":1.0,"time":"1970-01-01T00:00:10Z"}"#,
    );
    gives(
        &format!("ts.last({ZONED})"),
        r#"{"time":"1970-01-01T01:00:40+01:00[Europe/Prague]","value":3.0}"#,
    );
    gives(
        &format!("ts.info({S})"),
        r#"{"columns":["a","b"],"first":"1970-01-01T00:00:10Z","gaps":{"a":0,"b":1},"last":"1970-01-01T00:00:40Z","points":3,"zone":null}"#,
    );
    gives(&format!("ts.info({ZONED}).zone"), r#""Europe/Prague""#);
}

#[test]
fn empty_series_and_null() {
    gives(&format!("ts.times({EMPTY})"), "[]");
    gives(&format!("ts.values({EMPTY}, 'a')"), "[]");
    gives(&format!("ts.columns({EMPTY})"), r#"["a","b"]"#);
    gives(&format!("ts.first({EMPTY})"), "null");
    gives(&format!("ts.last({EMPTY})"), "null");
    gives(&format!("size({EMPTY})"), "0");
    gives(
        &format!("ts.info({EMPTY})"),
        r#"{"columns":["a","b"],"first":null,"gaps":{"a":0,"b":0},"last":null,"points":0,"zone":null}"#,
    );
    for mode in ["exact", "previous", "next", "nearest", "linear"] {
        gives(&format!("ts.at({EMPTY}, date(), '{mode}')"), "null");
        gives(&format!("ts.at(null, date(), '{mode}')"), "null");
        gives(&format!("ts.at({S}, null, '{mode}')"), "null");
    }
    for call in [
        "toRows(null)",
        "times(null)",
        "values(null, 'x')",
        "columns(null)",
        "first(null)",
        "last(null)",
        "info(null)",
    ] {
        gives(&format!("ts.{call}"), "null");
    }
    gives("size(null)", "null");
}

#[test]
fn other_values_are_no_series() {
    for name in [
        "toRows", "times", "values", "columns", "first", "last", "info",
    ] {
        fails(
            &format!("ts.{name}('x')"),
            &format!("TypeError: ts.{name}(): the series must be a SERIES, not STRING"),
        );
        let e = eval(&format!("ts.{name}()")).expect_err(name);
        assert!(
            matches!(&e, Error::Semantic(m) if m.contains("argument(s)")),
            "{name}: {e}"
        );
    }
    fails(
        "ts.at(1, date())",
        "TypeError: ts.at(): the series must be a SERIES, not INTEGER",
    );
    for name in ["toRows", "first", "last"] {
        fails(
            &format!("ts.{name}({S}, {{unit: 's'}})"),
            &format!("SemanticError: ts.{name}(): unknown option `unit` (options: time)"),
        );
    }
}

#[test]
fn the_point_at_a_time() {
    // Each time with the `a` and the second that every mode gives.
    let none = ("null", "null");
    for (time, exact, previous, next, nearest, linear) in [
        ("5", none, none, ("1.5", "10"), ("1.5", "10"), none),
        (
            "10",
            ("1.5", "10"),
            ("1.5", "10"),
            ("1.5", "10"),
            ("1.5", "10"),
            ("1.5", "10"),
        ),
        (
            "12",
            none,
            ("1.5", "10"),
            ("2.0", "20"),
            ("1.5", "10"),
            ("1.6", "12"),
        ),
        // Half way: the earlier point is the nearest.
        (
            "30",
            none,
            ("2.0", "20"),
            ("6.0", "40"),
            ("2.0", "20"),
            ("4.0", "30"),
        ),
        (
            "31",
            none,
            ("2.0", "20"),
            ("6.0", "40"),
            ("6.0", "40"),
            ("4.2", "31"),
        ),
        (
            "40",
            ("6.0", "40"),
            ("6.0", "40"),
            ("6.0", "40"),
            ("6.0", "40"),
            ("6.0", "40"),
        ),
        ("41", none, ("6.0", "40"), none, ("6.0", "40"), none),
        // Times that no series can have.
        (
            "date('9999-12-31')",
            none,
            ("6.0", "40"),
            none,
            ("6.0", "40"),
            none,
        ),
        (
            "date('0001-01-01')",
            none,
            none,
            ("1.5", "10"),
            ("1.5", "10"),
            none,
        ),
    ] {
        for (mode, (a, second)) in [
            ("'exact'", exact),
            ("'previous'", previous),
            ("null", previous),
            ("'next'", next),
            ("'nearest'", nearest),
            ("'linear'", linear),
        ] {
            let at = format!("ts.at({S}, {time}, {mode}, {{unit: 's'}})");
            gives(&format!("{at}.a"), a);
            gives(&format!("{at}.time.epochSeconds"), second);
        }
    }
    gives(
        &format!("ts.at({S}, datetime('1970-01-01T00:00:39Z'))"),
        r#"{"a":2.0,"b":null,"time":"1970-01-01T00:00:20Z"}"#,
    );
}

#[test]
fn gaps_at_a_time() {
    // The point's own gap stays, and a line needs both ends.
    for (time, mode) in [
        ("20", "exact"),
        ("20", "linear"),
        ("25", "previous"),
        ("15", "next"),
        ("21", "nearest"),
        ("15", "linear"),
        ("25", "linear"),
    ] {
        gives(
            &format!("ts.at({S}, {time}, '{mode}', {{unit: 's'}}).b"),
            "null",
        );
    }
    let wide = "ts.create([0, 4, 8], [-1.7e308, 1.7e308, 1.0 / 0.0], {unit: 's'})";
    gives(
        &format!("ts.at({wide}, 2, 'linear', {{unit: 's'}}).value"),
        "0.0",
    );
    gives(
        &format!("ts.at({wide}, 5, 'linear', {{unit: 's'}}).value"),
        "\"Infinity\"",
    );
}

#[test]
fn times_are_read_in_the_zone_of_the_series() {
    // 01:00:20 in Prague is second 20.
    let local = "localdatetime('1970-01-01T01:00:20')";
    gives(
        &format!("ts.at({ZONED}, {local}, 'exact')"),
        r#"{"time":"1970-01-01T01:00:20+01:00[Europe/Prague]","value":null}"#,
    );
    gives(&format!("ts.at({S}, {local}, 'exact')"), "null");
    gives(&format!("ts.at({S}, date('1970-01-02')).a"), "6.0");
    // What a series has as its times finds them.
    gives(
        &format!("[t IN ts.times({ZONED}) | ts.at({ZONED}, t, 'exact').value]"),
        "[1.0,null,3.0]",
    );
}

#[test]
fn wrong_arguments_of_at() {
    let modes = "TS.at(): the mode must be one of 'exact', 'previous', 'next', 'nearest', 'linear'"
        .replace("TS", "ts");
    for (rest, message) in [
        ("1", "RuntimeError: ts.at(): `time` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')".to_string()),
        ("'2024-01-02'", "TypeError: ts.at(): `time` is a string; convert it with datetime()".to_string()),
        ("1.5", "TypeError: ts.at(): `time` must be a date-time, a date or an integer, not FLOAT".to_string()),
        ("date(), 'before'", format!("SemanticError: {modes}, not 'before'")),
        ("date(), {unit: 's'}", format!("TypeError: {modes}, not MAP")),
        ("date(), 'next', {mode: 1}", "SemanticError: ts.at(): unknown option `mode` (options: unit, time)".to_string()),
        ("date(), 'next', {unit: 'min'}", "SemanticError: ts.at(): option `unit` must be one of 's', 'ms', 'us', 'ns', not 'min' (options: unit, time)".to_string()),
    ] {
        fails(&format!("ts.at({S}, {rest})"), &message);
    }
}

/// `size` counts points, and other values as before.
#[test]
fn size_of_a_series() {
    gives(&format!("size({S})"), "3");
    gives(
        "[size([1, null]), size('héj'), size([]), size('')]",
        "[2,3,0,0]",
    );
    for call in [
        "size(1)",
        "size({a: 1})",
        "size(date())",
        &format!("length({S})"),
    ] {
        assert!(
            matches!(eval(call), Err(Error::Type(_) | Error::Semantic(_))),
            "{call}"
        );
    }
    let db = Database::in_memory();
    db.execute(&format!("CREATE (:N {{s: {S}, t: 'abcd'}})"))
        .unwrap();
    let r = db
        .execute(
            "MATCH (n:N) WHERE size(n.s) = 3 RETURN size(n.s), size(n.t), ts.at(n.s, date()).a",
        )
        .unwrap();
    assert_eq!(
        r.rows,
        [[
            ResultValue::Int(3),
            ResultValue::Int(4),
            ResultValue::Float(6.0)
        ]]
    );
}
