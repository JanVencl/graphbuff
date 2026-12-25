//! `ts.asof`.

use graphbuff::{Database, ResultValue, json};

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

const A: &str = "ts.create([10, 20, 30], {p: [1, 2, 3]}, {unit: 's'})";
const B: &str = "ts.create([8, 20, 25, 32], {q: [5, null, 6, 7]}, {unit: 's'})";

#[test]
fn asof_directions() {
    let q = |options: &str, expected: &str| {
        gives(
            &format!("ts.values(ts.asof({A}, {B}, {options}), 'q')"),
            expected,
        );
    };
    // The gap at 20 is a value like others.
    q("null", "[5.0,null,6.0]");
    q("{direction: 'forward'}", "[null,null,7.0]");
    q("{direction: 'nearest'}", "[5.0,null,7.0]");
    q("{exact: false}", "[5.0,5.0,6.0]");
    q("{exact: false, direction: 'forward'}", "[null,6.0,7.0]");
    // The limit itself is inside.
    q("{tolerance: '5s'}", "[5.0,null,6.0]");
    q("{tolerance: duration('PT4.999S')}", "[5.0,null,null]");
}

#[test]
fn asof_nearest_takes_the_earlier_of_two() {
    let b = "ts.create([5, 15, 25], {q: [1, 2, 3]}, {unit: 's'})";
    let at = |direction: &str| {
        format!("ts.values(ts.asof({A}, {b}, {{direction: '{direction}'}}), 'q')")
    };
    gives(&at("nearest"), "[1.0,2.0,3.0]");
    gives(
        &format!("ts.at({b}, 10, 'nearest', {{unit: 's'}}).q"),
        "1.0",
    );
}

#[test]
fn asof_age() {
    let age = |options: &str, expected: &str| {
        gives(
            &format!("ts.values(ts.asof({A}, {B}, {{age: 'age', {options}}}), 'age')"),
            expected,
        );
    };
    age("exact: true", "[2.0,0.0,5.0]");
    age("direction: 'forward'", "[-10.0,0.0,-2.0]");
    age("tolerance: '2s'", "[2.0,0.0,null]");
}

#[test]
fn asof_tolerance_follows_the_calendar() {
    let day = |a: &str, b: &str, tolerance: &str, zone: &str, expected: &str| {
        let s = |t: &str, name: &str| {
            format!("ts.create([localdatetime('{t}')], {{{name}: [1]}}, {{timezone: '{zone}'}})")
        };
        let (a, b) = (s(a, "a"), s(b, "b"));
        gives(
            &format!("ts.asof({a}, {b}, {{tolerance: {tolerance}}}) IS NOT NULL"),
            "true",
        );
        gives(
            &format!("ts.values(ts.asof({a}, {b}, {{tolerance: {tolerance}}}), 'b')"),
            expected,
        );
        // The same from the other side.
        gives(
            &format!(
                "ts.values(ts.asof({b}, {a}, {{direction: 'forward', tolerance: {tolerance}}}), 'a')"
            ),
            expected,
        );
    };
    day(
        "2024-03-31T00:00",
        "2024-02-29T00:00",
        "'1mo'",
        "UTC",
        "[1.0]",
    );
    day(
        "2024-03-31T00:00",
        "2024-02-28T00:00",
        "'1mo'",
        "UTC",
        "[null]",
    );
    // Not to the last day of March, as windows go.
    day(
        "2024-04-30T00:00",
        "2024-03-30T00:00",
        "'1mo'",
        "UTC",
        "[1.0]",
    );
    // A day of 25 hours.
    day(
        "2024-10-27T12:00",
        "2024-10-26T12:00",
        "'1d'",
        "Europe/Prague",
        "[1.0]",
    );
    day(
        "2024-10-27T12:00",
        "2024-10-26T12:00",
        "'24h'",
        "Europe/Prague",
        "[null]",
    );
}

#[test]
fn asof_names_zones_and_nothing() {
    gives(
        &format!("ts.asof({A}, {A}, {{prefixes: ['', 'q_'], timezone: 'Europe/Prague'}})"),
        r#"{"$type":"series","zone":"Europe/Prague","times":["1970-01-01T00:00:10Z","1970-01-01T00:00:20Z","1970-01-01T00:00:30Z"],"columns":{"p":[1.0,2.0,3.0],"q_p":[1.0,2.0,3.0]}}"#,
    );
    gives(&format!("ts.asof(null, {A})"), "null");
    gives(&format!("ts.asof({A}, null)"), "null");
    let empty = format!("ts.slice({B}, 0, 0, {{unit: 's'}})");
    gives(
        &format!("ts.values(ts.asof({A}, {empty}), 'q')"),
        "[null,null,null]",
    );
    gives(&format!("size(ts.asof({empty}, {A}))"), "0");
    let names = "RuntimeError: ts.asof(): two columns would be called `p`: option `prefixes` takes a string per series to put before its column names, such as ['', 'b_']";
    fails(&format!("ts.asof({A}, {A})"), names);
    fails(&format!("ts.asof({A}, {B}, {{age: 'p'}})"), names);
    fails(
        &format!("ts.asof({A}, {B}, {{prefixes: ['a']}})"),
        "RuntimeError: ts.asof(): option `prefixes` must have one string per series, but there are 1 for 2",
    );
    fails(
        &format!("ts.asof({A}, {B}, {{tolerance: duration('PT0S')}})"),
        "RuntimeError: ts.asof(): option `tolerance` must be longer than zero, without a negative part",
    );
    let zoned = |zone: &str| {
        format!(
            "ts.create([1], {{{}: [1]}}, {{unit: 's', timezone: '{zone}'}})",
            &zone[..1]
        )
    };
    fails(
        &format!(
            "ts.asof({}, {})",
            zoned("Europe/Prague"),
            zoned("Asia/Tokyo")
        ),
        "RuntimeError: ts.asof(): the series have different time zones, Europe/Prague and Asia/Tokyo: option `timezone` must name the one to use",
    );
}
