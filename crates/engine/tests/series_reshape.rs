//! Functions that make a series of another: `ts.slice`, `ts.tail`, `ts.select`, `ts.drop`,
//! `ts.rename`, `ts.shift` and `ts.filter`.

use std::collections::BTreeMap;
use std::sync::Arc;

use graphbuff::{Database, ResultValue, Series, SeriesBuilder, Value, json};

/// Points at seconds 10, 20, 30 and 40, with a gap in `b`.
const S: &str = "ts.create([10, 20, 30, 40], {a: [1, 2, 3, 4], b: [5, null, 7, 8]}, {unit: 's'})";
const EMPTY: &str = "ts.create([], {a: [], b: []}, {timezone: 'Europe/Prague'})";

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

/// The values of column `a` of the series `expression`.
#[track_caller]
fn a(expression: &str, expected: &str) {
    gives(&format!("ts.values({expression}, 'a')"), expected);
}

/// The local times of the series `expression`.
#[track_caller]
fn at(expression: &str, expected: &str) {
    gives(
        &format!("[t IN ts.times({expression}) | toString(localdatetime(t))]"),
        expected,
    );
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let e = eval(expression).expect_err(expression);
    assert_eq!(e.to_string(), message, "{expression}");
}

#[test]
fn slices() {
    let slice = |ends: &str| format!("ts.slice({S}, {ends}, {{unit: 's'}})");
    a(&slice("20, 40"), "[2.0,3.0]");
    a(&slice("11, 41"), "[2.0,3.0,4.0]");
    a(&slice("null, 20"), "[1.0]");
    a(&slice("30, null"), "[3.0,4.0]");
    gives(&format!("{} = {S}", slice("null, null")), "true");
    a(&slice("30, 30"), "[]");
    a(&slice("40, 10"), "[]");
    a(&slice("50, null"), "[]");
    // The end may be left out; date-times need no unit.
    a(
        &format!("ts.slice({S}, datetime('1970-01-01T00:00:30Z'))"),
        "[3.0,4.0]",
    );
    // Times that no series can have.
    a(
        &format!("ts.slice({S}, date('0001-01-01'), date('9999-01-01'))"),
        "[1.0,2.0,3.0,4.0]",
    );
    a(&format!("ts.slice({S}, date('9999-01-01'))"), "[]");
    // Local times are in the zone of the series.
    let hours = "ts.create([x IN range(0, 47) | datetime('2024-01-01T23:00Z') + duration({hours: x})], [x IN range(0, 47) | x], {timezone: 'Europe/Prague'})";
    gives(
        &format!("ts.info(ts.slice({hours}, date('2024-01-02'), date('2024-01-03'))).points"),
        "24",
    );
    fails(
        &format!("ts.slice({S}, 20)"),
        "RuntimeError: ts.slice(): `from` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
    );
    fails(
        &format!("ts.slice({S}, null, 'x')"),
        "TypeError: ts.slice(): `to` is a string; convert it with datetime()",
    );
}

#[test]
fn tails() {
    a(&format!("ts.tail({S}, 3)"), "[2.0,3.0,4.0]");
    a(&format!("ts.tail({S}, 0)"), "[]");
    a(&format!("ts.tail({S}, 100)"), "[1.0,2.0,3.0,4.0]");
    // The point as long ago as the duration is not within it: a step of 10 s gives one point.
    a(&format!("ts.tail({S}, duration('PT10S'))"), "[4.0]");
    a(&format!("ts.tail({S}, duration('PT10.001S'))"), "[3.0,4.0]");
    a(
        &format!("ts.tail({S}, duration('P1Y'))"),
        "[1.0,2.0,3.0,4.0]",
    );
    a(&format!("ts.tail({S}, duration('PT0S'))"), "[]");
    // A day over the change to summer time has 23 hours in Prague, and 24 in UTC.
    let hours = |options: &str| {
        format!(
            "ts.create([x IN range(0, 71) | datetime('2024-03-29T12:00Z') + duration({{hours: x}})], [x IN range(0, 71) | x], {{{options}}})"
        )
    };
    let day = |options: &str| {
        format!(
            "size(ts.tail(ts.slice({}, null, datetime('2024-03-31T09:00Z')), duration('P1D')))",
            hours(options)
        )
    };
    gives(&day("timezone: 'Europe/Prague'"), "23");
    gives(&day(""), "24");
    // Months by the calendar: from the end of February, exclusive.
    let days = "ts.create([x IN range(0, 59) | date('2024-02-01') + duration({days: x})], [x IN range(0, 59) | x])";
    gives(
        &format!("toString(ts.first(ts.tail({days}, duration('P1M'))).time)"),
        r#""2024-03-01T00:00Z""#,
    );
    let negative =
        "RuntimeError: ts.tail(): the number of points or the duration must not be negative";
    fails(&format!("ts.tail({S}, -1)"), negative);
    fails(&format!("ts.tail({S}, duration('-PT1S'))"), negative);
    fails(
        &format!("ts.tail({S}, 1.5)"),
        "TypeError: ts.tail(): how much to keep must be an integer or a duration, not FLOAT",
    );
}

#[test]
fn columns() {
    gives(
        &format!("ts.columns(ts.select({S}, ['b', 'a']))"),
        r#"["b","a"]"#,
    );
    a(&format!("ts.select({S}, 'a')"), "[1.0,2.0,3.0,4.0]");
    gives(&format!("ts.columns(ts.drop({S}, 'b'))"), r#"["a"]"#);
    gives(&format!("ts.drop({S}, []) = {S}"), "true");
    let unknown = "the series has no column `c`, only `a`, `b`";
    fails(
        &format!("ts.select({S}, ['a', 'c'])"),
        &format!("RuntimeError: ts.select(): {unknown}"),
    );
    fails(
        &format!("ts.drop({S}, 'c')"),
        &format!("RuntimeError: ts.drop(): {unknown}"),
    );
    fails(
        &format!("ts.rename({S}, {{c: 'd'}})"),
        &format!("RuntimeError: ts.rename(): {unknown}"),
    );
    fails(
        &format!("ts.select({S}, ['a', 'a'])"),
        "RuntimeError: ts.select(): a series cannot have two columns `a`",
    );
    fails(
        &format!("ts.select({S}, [])"),
        "RuntimeError: ts.select(): a series needs at least one column",
    );
    fails(
        &format!("ts.drop({S}, ['a', 'b'])"),
        "RuntimeError: ts.drop(): a series needs at least one column",
    );
    fails(
        &format!("ts.select({S}, [1])"),
        "TypeError: ts.select(): the columns must be a string or a list of strings, not a list with INTEGER",
    );

    // Names swap at once; the order of the columns stays.
    let swapped = format!("ts.rename({S}, {{a: 'b', b: 'a'}})");
    a(&swapped, "[5.0,null,7.0,8.0]");
    gives(&format!("ts.columns({swapped})"), r#"["b","a"]"#);
    gives(
        &format!("ts.columns(ts.rename({S}, {{b: 'c'}}))"),
        r#"["a","c"]"#,
    );
    gives(&format!("ts.rename({S}, {{}}) = {S}"), "true");
    fails(
        &format!("ts.rename({S}, {{a: 'b'}})"),
        "RuntimeError: ts.rename(): a series cannot have two columns `b`",
    );
    fails(
        &format!("ts.rename({S}, {{a: ''}})"),
        "RuntimeError: ts.rename(): a series column needs a name",
    );
    fails(
        &format!("ts.rename({S}, {{a: null}})"),
        "TypeError: ts.rename(): the new name of `a` must be a string, not NULL",
    );
}

#[test]
fn shifts() {
    a(&format!("ts.shift({S}, 1)"), "[null,1.0,2.0,3.0]");
    a(&format!("ts.shift({S}, -3)"), "[4.0,null,null,null]");
    a(&format!("ts.shift({S}, 9)"), "[null,null,null,null]");
    gives(
        &format!("ts.times(ts.shift({S}, 1)) = ts.times({S})"),
        "true",
    );
    gives(&format!("ts.shift({S}, 0) = {S}"), "true");
    at(
        &format!("ts.shift({S}, duration('PT1M'))"),
        r#"["1970-01-01T00:01:10","1970-01-01T00:01:20","1970-01-01T00:01:30","1970-01-01T00:01:40"]"#,
    );
    // The clock keeps its time over the change to summer time, or in UTC runs on.
    let s = "ts.create([localdatetime('2024-03-30T12:00')], [1], {timezone: 'Europe/Prague'})";
    at(
        &format!("ts.shift({s}, duration('P1D'))"),
        r#"["2024-03-31T12:00"]"#,
    );
    at(
        &format!("ts.shift({s}, duration('PT24H'))"),
        r#"["2024-03-31T13:00"]"#,
    );

    // Three days at the end of January have one last day of February.
    let s =
        "ts.create([date('2024-01-28'), date('2024-01-30'), date('2024-01-31')], {a: [1, 2, 3]})";
    let month = |o: &str| format!("ts.shift({s}, duration('P1M'){o})");
    fails(
        &month(""),
        "RuntimeError: ts.shift(): a series has two points at 2024-02-29T00:00Z",
    );
    at(
        &month(", {duplicates: 'last'}"),
        r#"["2024-02-28T00:00","2024-02-29T00:00"]"#,
    );
    a(&month(", {duplicates: 'last'}"), "[1.0,3.0]");
    a(&month(", {duplicates: 'first'}"), "[1.0,2.0]");
    // Points that change places are put in order.
    let s =
        "ts.create([datetime('2024-01-30T12:00Z'), datetime('2024-01-31T09:00Z')], {a: [1, 2]})";
    a(&format!("ts.shift({s}, duration('P1M'))"), "[2.0,1.0]");

    let outside =
        "RuntimeError: ts.shift(): a time moves outside those of a series (years 1677 to 2262)";
    fails(&format!("ts.shift({S}, duration('P300Y'))"), outside);
    fails(&format!("ts.shift({S}, duration('-P200000D'))"), outside);
    fails(
        &format!("ts.shift({S}, 'P1D')"),
        "TypeError: ts.shift(): the step must be an integer or a duration, not STRING",
    );
}

#[test]
fn filters() {
    let filter = |op: &str, value: &str| format!("ts.filter({S}, 'b', '{op}', {value})");
    for (op, expected) in [
        ("=", "[3.0]"),
        ("<>", "[1.0,4.0]"),
        ("<", "[1.0]"),
        ("<=", "[1.0,3.0]"),
        (">", "[4.0]"),
        (">=", "[3.0,4.0]"),
    ] {
        a(&filter(op, "7"), expected);
        a(&filter(op, "7.0"), expected);
    }
    a(&filter(">", "100"), "[]");
    fails(
        &filter("==", "1"),
        "SemanticError: ts.filter(): the operator must be one of '=', '<>', '<', '<=', '>', '>=', not '=='",
    );
    fails(
        &filter("=", "'x'"),
        "TypeError: ts.filter(): the value must be a number, not STRING",
    );
    fails(
        &format!("ts.filter({S}, 'c', '=', 1)"),
        "RuntimeError: ts.filter(): the series has no column `c`, only `a`, `b`",
    );
}

#[test]
fn nulls_and_empty_series() {
    let day = "duration('P1D')";
    let calls = [
        ("ts.slice", "date('2024-01-01'), date('2024-01-02')"),
        ("ts.tail", "3"),
        ("ts.tail", day),
        ("ts.select", "['a', 'b']"),
        ("ts.drop", "[]"),
        ("ts.rename", "{a: 'a'}"),
        ("ts.shift", "1"),
        ("ts.shift", day),
        ("ts.filter", "'a', '>', 1"),
    ];
    for (name, args) in calls {
        gives(&format!("{name}(null, {args})"), "null");
        gives(&format!("{name}({EMPTY}, {args}) = {EMPTY}"), "true");
        fails(
            &format!("{name}(5, {args})"),
            &format!("TypeError: {name}(): the series must be a SERIES, not INTEGER"),
        );
        if name != "ts.slice" && name != "ts.filter" {
            gives(&format!("{name}({S}, null)"), "null");
        }
    }
    for args in ["null, '>', 1", "'a', null, 1", "'a', '>', null"] {
        gives(&format!("ts.filter({S}, {args})"), "null");
    }
}

/// Points that stay are those of the series given, not copies, also through Cypher.
#[test]
fn whole_chunks_are_shared() {
    let mut b = SeriesBuilder::new(["a", "b"]).unwrap();
    for i in 0..5000 {
        b.push(i * 1_000_000_000, &[i as f64, -1.0]).unwrap();
    }
    let s = Arc::new(b.finish().unwrap());
    let params = BTreeMap::from([("s".to_string(), Value::Series(s.clone()))]);
    let shared = |call: &str| {
        let result = Database::in_memory()
            .execute_with_params(&format!("RETURN {call}"), &params)
            .unwrap();
        let made: Arc<Series> = result.rows[0][0].as_series().unwrap().clone();
        let same = |c: &&Arc<_>| s.chunks().iter().any(|old| Arc::ptr_eq(old, c));
        (
            made.chunks().iter().filter(same).count(),
            made.chunks().len(),
        )
    };
    assert_eq!(s.chunks().len(), 5);
    assert_eq!(shared("ts.slice($s, 100, 4000, {unit: 's'})"), (2, 4));
    assert_eq!(shared("ts.tail($s, 2000)"), (2, 3));
    assert_eq!(shared("ts.tail($s, duration('PT1H'))"), (3, 4));
    assert_eq!(shared("ts.rename($s, {a: 'b', b: 'a'})"), (5, 5));
    assert_eq!(shared("ts.select($s, ['a', 'b'])"), (5, 5));
    assert_eq!(shared("ts.shift($s, 0)"), (5, 5));
    assert_eq!(shared("ts.filter($s, 'a', '>=', 1500)"), (3, 4));
}
