//! Periods: `ts.bucket`.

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

#[test]
fn starts_of_buckets() {
    let bucket = |time: &str, rest: &str, expected: &str| {
        gives(
            &format!("ts.bucket({time}, {rest})"),
            &format!("\"{expected}\""),
        );
    };
    let t = "datetime('2024-02-29T13:47:12.5Z')";
    for (period, expected) in [
        ("'250ms'", "2024-02-29T13:47:12.500Z"),
        ("'30s'", "2024-02-29T13:47Z"),
        ("'5m'", "2024-02-29T13:45Z"),
        ("'4h'", "2024-02-29T12:00Z"),
        ("'1d'", "2024-02-29T00:00Z"),
        ("'1w'", "2024-02-26T00:00Z"),
        ("'1mo'", "2024-02-01T00:00Z"),
        ("'1q'", "2024-01-01T00:00Z"),
        ("'1y'", "2024-01-01T00:00Z"),
        ("duration('PT15M')", "2024-02-29T13:45Z"),
        ("duration('P1M')", "2024-02-01T00:00Z"),
        ("'1d', {offset: duration('PT17H')}", "2024-02-28T17:00Z"),
        ("'1d', {offset: '17h'}", "2024-02-28T17:00Z"),
        ("'1y', {offset: duration('P3M')}", "2023-04-01T00:00Z"),
        (
            "'1d', {timezone: 'Asia/Tokyo'}",
            "2024-02-29T00:00+09:00[Asia/Tokyo]",
        ),
    ] {
        bucket(t, period, expected);
    }
    // Other times are in the zone of the option, or UTC.
    bucket("date('2024-02-29')", "'1mo'", "2024-02-01T00:00Z");
    bucket(
        "localdatetime('2024-02-29T01:30')",
        "'1h'",
        "2024-02-29T01:00Z",
    );
    bucket(
        "localdatetime('2024-02-29T01:30')",
        "'1h', {timezone: 'Europe/Prague'}",
        "2024-02-29T01:00+01:00[Europe/Prague]",
    );
    bucket("90000", "'1d', {unit: 's'}", "1970-01-02T00:00Z");
    // Also far outside the times of series.
    bucket("date('0001-02-03')", "'1y'", "0001-01-01T00:00Z");
}

#[test]
fn a_date_time_brings_its_own_zone() {
    for (time, expected) in [
        (
            "datetime('2024-01-02T00:30+01:00')",
            "2024-01-02T00:00+01:00",
        ),
        (
            "datetime('2024-01-02T00:30[Europe/Prague]')",
            "2024-01-02T00:00+01:00[Europe/Prague]",
        ),
    ] {
        gives(
            &format!("ts.bucket({time}, '1d')"),
            &format!("\"{expected}\""),
        );
        gives(
            &format!("ts.bucket({time}, '1d') = datetime.truncate('day', {time})"),
            "true",
        );
        gives(
            &format!("ts.bucket({time}, '1d', {{timezone: 'UTC'}})"),
            "\"2024-01-01T00:00Z[UTC]\"",
        );
    }
}

#[test]
fn groups_rows() {
    let result = Database::in_memory()
        .execute(
            "UNWIND range(0, 5) AS i \
             WITH datetime('2024-10-27T00:00Z') + duration({minutes: 30 * i}) AS at, i \
             WITH ts.bucket(at, '1h', {timezone: 'Europe/Prague'}) AS hour, avg(i) AS mean \
             RETURN toString(hour), mean ORDER BY hour",
        )
        .unwrap();
    let mut text = String::new();
    for row in &result.rows {
        json::write_row(&mut text, row);
    }
    assert_eq!(
        text,
        r#"["2024-10-27T02:00+02:00[Europe/Prague]",0.5]["2024-10-27T02:00+01:00[Europe/Prague]",2.5]["2024-10-27T03:00+01:00[Europe/Prague]",4.5]"#
    );
}

#[test]
fn nulls_and_errors_of_bucket() {
    gives("ts.bucket(null, '1h')", "null");
    gives("ts.bucket(date('2024-01-01'), null)", "null");
    let t = "datetime('2024-01-01T00:00Z')";
    let units = "use ns, us, ms, s, m (minutes), h, d, w, mo (months), q (quarters) or y";
    fails(
        &format!("ts.bucket({t}, '5min')"),
        &format!("RuntimeError: ts.bucket(): the period '5min' has an unknown unit: {units}"),
    );
    // Also when there is no time.
    fails(
        "ts.bucket(null, '0h')",
        "RuntimeError: ts.bucket(): the period '0h' must be longer than zero",
    );
    fails(
        &format!("ts.bucket({t}, duration('P1M2D'))"),
        "RuntimeError: ts.bucket(): a period must be only months, only days or only a time, not a mix of them, as those have no fixed length",
    );
    fails(
        &format!("ts.bucket({t}, 5)"),
        "TypeError: ts.bucket(): the period must be a period such as '5m', or a duration, not INTEGER",
    );
    fails(
        "ts.bucket(5, '1h')",
        "RuntimeError: ts.bucket(): `time` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
    );
    fails(
        &format!("ts.bucket({t}, '1h', {{offset: '1d'}})"),
        "RuntimeError: ts.bucket(): the offset must be shorter than a day",
    );
    fails(
        &format!("ts.bucket({t}, '1h', {{offset: 5}})"),
        "TypeError: ts.bucket(): option `offset` must be a period such as '5m', or a duration, not INTEGER (options: timezone, unit, offset)",
    );
}
