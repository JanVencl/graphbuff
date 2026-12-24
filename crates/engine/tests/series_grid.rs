//! `ts.asFreq` and `ts.inferPeriod`.

use std::time::{Duration, Instant};

use graphbuff::{Database, Error, QueryOptions, ResultValue, json};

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

const DAYS: &str =
    "ts.create([date('2024-01-04'), date('2024-01-05'), date('2024-01-08')], [1, null, 3])";

#[test]
fn as_freq_fills_new_points_only() {
    let v = |options: &str, expected: &str| {
        gives(
            &format!("ts.values(ts.asFreq({DAYS}, '1d', {options}))"),
            expected,
        );
    };
    v("null", "[1.0,null,null,null,3.0]");
    // The gap of 5 January goes on.
    v("{fill: 'previous'}", "[1.0,null,null,null,3.0]");
    v("{fill: 'next'}", "[1.0,null,3.0,3.0,3.0]");
    v("{fill: 'next', limit: 1}", "[1.0,null,null,3.0,3.0]");
    v("{fill: 0}", "[1.0,null,0.0,0.0,3.0]");
    v("{fill: 0, limit: 1}", "[1.0,null,0.0,null,3.0]");
    gives(
        &format!("ts.values(ts.fill(ts.asFreq({DAYS}, '1d'), 'previous'))"),
        "[1.0,1.0,1.0,1.0,3.0]",
    );
    // `from` and `to` add steps, and never remove points.
    v(
        "{fill: 0, from: date('2024-01-02'), to: date('2024-01-06')}",
        "[0.0,0.0,1.0,null,0.0,0.0,3.0]",
    );
    v(
        "{from: datetime('2024-01-02T12:00Z')}",
        "[null,1.0,null,null,null,3.0]",
    );
    v(
        "{to: datetime('2024-01-09T00:00:01Z')}",
        "[1.0,null,null,null,3.0,null]",
    );
    v(
        "{from: date('2024-01-05'), to: date('2024-01-05')}",
        "[1.0,null,null,null,3.0]",
    );
    let empty = format!("ts.slice({DAYS}, date('2025-01-01'))");
    gives(&format!("size(ts.asFreq({empty}, '1d'))"), "0");
    gives(
        &format!("size(ts.asFreq({empty}, '1d', {{from: 0, unit: 's'}}))"),
        "0",
    );
    gives(
        &format!("size(ts.asFreq({empty}, '1d', {{from: 0, to: 864000, unit: 's'}}))"),
        "10",
    );
    gives("ts.asFreq(null, '1d')", "null");
    gives(&format!("ts.asFreq({DAYS}, null)"), "null");
}

/// Steps are where the points are, if those are all at the same place in their period.
#[test]
fn as_freq_finds_the_steps() {
    let times = |expression: &str, expected: &str| {
        gives(
            &format!("[t IN ts.times({expression}) | toString(t)]"),
            expected,
        );
    };
    let ends = "ts.create([date('2024-01-31'), date('2024-02-29'), date('2024-04-30')], [1, 2, 3])";
    times(
        &format!("ts.asFreq({ends}, '1mo')"),
        r#"["2024-01-31T00:00Z","2024-02-29T00:00Z","2024-03-31T00:00Z","2024-04-30T00:00Z"]"#,
    );
    let closes = "ts.create([localdatetime('2024-03-29T16:00'), localdatetime('2024-04-01T16:00')], [1, 2], {timezone: 'Europe/Prague'})";
    let days = r#"["2024-03-29T16:00+01:00[Europe/Prague]","2024-03-30T16:00+01:00[Europe/Prague]","2024-03-31T16:00+02:00[Europe/Prague]","2024-04-01T16:00+02:00[Europe/Prague]"]"#;
    times(&format!("ts.asFreq({closes}, '1d')"), days);
    times(
        &format!("ts.asFreq({closes}, '1d', {{offset: '16h'}})"),
        days,
    );
    let point = |time: &str| {
        format!(
            "RuntimeError: ts.asFreq(): the point at {time} is not where a period starts: ts.resample() makes one point per period, and the option `offset` moves the starts"
        )
    };
    fails(
        &format!("ts.asFreq({closes}, '1d', {{offset: '17h'}})"),
        &point("2024-03-29T16:00+01:00[Europe/Prague]"),
    );
    fails(
        "ts.asFreq(ts.create([0, 3600, 5400], [1, 2, 3], {unit: 's'}), '1h')",
        &point("1970-01-01T01:30Z"),
    );
    // Also a single point.
    fails(
        "ts.asFreq(ts.create([5], [1], {unit: 's'}), '1h', {offset: '1m'})",
        &point("1970-01-01T00:00:05Z"),
    );
    // Not by the clock of New York, where the clocks changed between.
    fails(
        "ts.asFreq(ts.create([date('2024-03-08'), date('2024-03-12')], [1, 2]), '1d', {timezone: 'America/New_York'})",
        &point("2024-03-07T19:00-05:00[America/New_York]"),
    );
}

#[test]
fn as_freq_checks_its_size_first() {
    let started = Instant::now();
    fails(
        &format!("ts.asFreq({DAYS}, '1ns')"),
        "RuntimeError: ts.asFreq(): a point per period would be about 345600000000001 points, more than the 100000000 that are allowed: take a longer period, or a part of the series",
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    fails(
        &format!("ts.asFreq({DAYS}, '1d', {{to: date('9999-01-01')}})"),
        "RuntimeError: ts.asFreq(): `to` is outside the times of a series (years 1677 to 2262)",
    );
    fails(
        &format!("ts.asFreq({DAYS}, '1d', {{limit: 1}})"),
        "SemanticError: ts.asFreq(): option `limit` needs option `fill`",
    );
    // Few enough, but slow.
    let options = QueryOptions::default().with_timeout(Duration::from_millis(100));
    let query = format!("RETURN size(ts.asFreq({DAYS}, '10ms'))");
    let result = Database::in_memory().execute_with_options(&query, &Default::default(), &options);
    assert!(matches!(result, Err(Error::Timeout(_))));
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn infer_period() {
    let period = |times: &str, zone: &str, expected: &str| {
        let s = format!("ts.create({times}, [i IN {times} | 1], {{timezone: {zone}}})");
        gives(&format!("ts.inferPeriod({s})"), expected);
        if expected != "null" {
            // Its own result is taken, and nothing changes without missing points.
            gives(
                &format!("size(ts.asFreq({s}, ts.inferPeriod({s}))) >= size({s})"),
                "true",
            );
        }
    };
    let every = |first: &str, step: &str| {
        format!("[i IN range(0, 40) | localdatetime('{first}') + duration({{{step}: i}})]")
    };
    period(
        &every("2024-03-20T00:00", "days"),
        "'Europe/Prague'",
        "\"1d\"",
    );
    period(&every("2024-01-31T00:00", "months"), "null", "\"1mo\"");
    period(&every("2024-01-01T16:00", "weeks"), "null", "\"1w\"");
    period(&every("2020-02-29T00:00", "months"), "null", "null");
    period(&every("2024-01-01T09:30", "minutes"), "null", "\"1m\"");
    period(
        "[d IN range(0, 30) WHERE d % 7 < 5 | date('2024-01-01') + duration({days: d})]",
        "null",
        "\"1d\"",
    );
    period("[date('2024-01-01'), date('2024-01-02')]", "null", "null");
    gives("ts.inferPeriod(null)", "null");
    fails(
        "ts.inferPeriod(1)",
        "TypeError: ts.inferPeriod(): the series must be a SERIES, not INTEGER",
    );
}
