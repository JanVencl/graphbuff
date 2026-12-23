//! Periods: `ts.bucket`, `ts.resample` and `ts.ohlc`.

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

/// Six minutes from 09:58 on, with a gap in the volume of each hour.
const BARS: &str = "ts.create([m IN range(0, 5) | datetime('2024-01-02T09:58Z') + duration({minutes: m})], \
    {Open: [1, 2, 3, 4, 5, 6], high: [5, 9, 4, 7, 3, 2], low: [1, 0, 2, 3, 1, 1], close: [2, 3, 4, 5, 6, 7], volume: [null, 10, 20, null, 30, 40], other: [6, 5, 4, 3, 2, null]})";

/// The minutes of the points of the series `expression` on the clock, and its columns.
#[track_caller]
fn series(expression: &str, times: &str, columns: &str) {
    gives(
        &format!(
            "[[t IN ts.times({expression}) | toString(localdatetime(t))], \
             [c IN ts.columns({expression}) | [c, ts.values({expression}, c)]]]"
        ),
        &format!("[{times},{columns}]"),
    );
}

#[test]
fn resamples_bars() {
    let hours = r#"["2024-01-02T09:00","2024-01-02T10:00"]"#;
    series(
        &format!("ts.resample({BARS}, '1h')"),
        hours,
        r#"[["Open",[1.0,3.0]],["close",[3.0,7.0]],["high",[9.0,7.0]],["low",[0.0,1.0]],["other",[5.0,2.0]],["volume",[10.0,90.0]]]"#,
    );
    // One for all, one per column, and several for one.
    gives(
        &format!("ts.values(ts.resample({BARS}, '1h', {{agg: 'avg'}}), 'volume')"),
        "[10.0,30.0]",
    );
    series(
        &format!(
            "ts.resample({BARS}, '1h', {{agg: {{volume: 'count', close: ['min', 'stdev'], low: 'median'}}}})"
        ),
        hours,
        r#"[["close_min",[2.0,4.0]],["close_stdev",[0.7071067811865476,1.2909944487358056]],["low",[0.5,1.5]],["volume",[1.0,3.0]]]"#,
    );
    series(
        &format!("ts.resample(ts.select({BARS}, 'high'), '1d', {{agg: ['first', 'max']}})"),
        r#"["2024-01-02T00:00"]"#,
        r#"[["high_first",[5.0]],["high_max",[9.0]]]"#,
    );
}

#[test]
fn labels_borders_and_parts() {
    let s = format!("ts.select({BARS}, 'close')");
    let resample = |options: &str, times: &str, values: &str| {
        series(
            &format!("ts.resample({s}, '2m', {options})"),
            &format!("[{times}]").replace('t', "2024-01-02T"),
            &format!(r#"[["close",{values}]]"#),
        );
    };
    resample("null", r#""t09:58","t10:00","t10:02""#, "[3.0,5.0,7.0]");
    resample(
        "{label: 'end'}",
        r#""t10:00","t10:02","t10:04""#,
        "[3.0,5.0,7.0]",
    );
    // 09:58 is the end of a bucket now, and 10:00 is in the one before.
    resample(
        "{closed: 'end'}",
        r#""t09:56","t09:58","t10:00","t10:02""#,
        "[2.0,4.0,6.0,7.0]",
    );
    resample(
        "{offset: '1m'}",
        r#""t09:57","t09:59","t10:01","t10:03""#,
        "[2.0,4.0,6.0,7.0]",
    );
    // The series ends at 10:03, before the last bucket does.
    resample("{partial: false}", r#""t09:58","t10:00""#, "[3.0,5.0]");
    resample(
        "{partial: false, closed: 'end'}",
        r#""t09:58","t10:00""#,
        "[4.0,6.0]",
    );
    resample(
        "{partial: true, agg: 'first'}",
        r#""t09:58","t10:00","t10:02""#,
        "[2.0,4.0,6.0]",
    );
    series(
        &format!("ts.resample({s}, '1d', {{partial: false}})"),
        "[]",
        r#"[["close",[]]]"#,
    );
}

#[test]
fn days_of_a_time_zone() {
    let s = "ts.create([h IN range(0, 48) | datetime('2024-03-30T00:00Z') + duration({hours: h})], [h IN range(0, 48) | 1], {timezone: 'Europe/Prague'})";
    let days = |options: &str| {
        format!("[r IN ts.toRows(ts.resample({s}, '1d', {options})) | [toString(r.time), r.value]]")
    };
    gives(
        &days("{agg: 'sum'}"),
        r#"[["2024-03-30T00:00+01:00[Europe/Prague]",23.0],["2024-03-31T00:00+01:00[Europe/Prague]",23.0],["2024-04-01T00:00+02:00[Europe/Prague]",3.0]]"#,
    );
    // The option counts, and the new series has its zone.
    gives(
        &days("{agg: 'sum', timezone: 'UTC'}"),
        r#"[["2024-03-30T00:00Z[UTC]",24.0],["2024-03-31T00:00Z[UTC]",24.0],["2024-04-01T00:00Z[UTC]",1.0]]"#,
    );
    gives(
        &days("{agg: 'sum', offset: '17h'}"),
        r#"[["2024-03-29T17:00+01:00[Europe/Prague]",16.0],["2024-03-30T17:00+01:00[Europe/Prague]",23.0],["2024-03-31T17:00+02:00[Europe/Prague]",10.0]]"#,
    );
}

/// The same as grouping rows by `ts.bucket` with the aggregates of Cypher.
#[test]
fn agrees_with_grouping_in_cypher() {
    let result = Database::in_memory()
        .execute(
            "UNWIND range(0, 999) AS i \
             WITH datetime('2024-01-01T00:00Z') + duration({minutes: i * 5}) AS at, i * i * 0.37 % 7 AS v \
             WITH collect({at: at, v: v}) AS all, ts.collect(at, v) AS s \
             UNWIND all AS row \
             WITH s, ts.bucket(row.at, '7h') AS time, stDev(row.v) AS stdev, percentileCont(row.v, 0.5) AS median, \
                  min(row.v) AS min, max(row.v) AS max, count(row.v) AS n \
             ORDER BY time \
             WITH s, collect({time: time, value_stdev: stdev, value_median: median, value_min: min, value_max: max, value_count: toFloat(n)}) AS groups \
             RETURN size(groups), ts.toRows(ts.resample(s, '7h', {agg: ['stdev', 'median', 'min', 'max', 'count']})) = groups",
        )
        .unwrap();
    // Three days of four buckets, and 11 hours and 20 minutes.
    assert_eq!(result.rows[0][0].as_int(), Some(14));
    assert_eq!(result.rows[0][1], ResultValue::Bool(true));
}

#[test]
fn nulls_empty_series_and_errors_of_resample() {
    let empty = "ts.create([], {close: []}, {timezone: 'Europe/Prague'})";
    let gaps = "ts.create([1, 2], {close: [null, null], a: [1, null]}, {unit: 's'})";
    gives("ts.resample(null, '1h')", "null");
    gives(&format!("ts.resample({BARS}, null)"), "null");
    gives(&format!("ts.resample({empty}, '1h') = {empty}"), "true");
    // Buckets without a value.
    series(
        &format!("ts.resample({gaps}, '1h', {{agg: ['sum', 'count', 'stdev', 'median']}})"),
        r#"["1970-01-01T00:00"]"#,
        r#"[["a_sum",[1.0]],["a_count",[1.0]],["a_stdev",[0.0]],["a_median",[1.0]],["close_sum",[null]],["close_count",[0.0]],["close_stdev",[null]],["close_median",[null]]]"#,
    );
    let error = |options: &str, message: &str| {
        fails(&format!("ts.resample({gaps}, '1h', {options})"), message);
    };
    let names = "'first', 'last', 'min', 'max', 'sum', 'avg', 'median', 'count', 'stdev'";
    error(
        "{agg: 'mean'}",
        &format!(
            "SemanticError: ts.resample(): the aggregate of `a` must be one of {names}, not 'mean'"
        ),
    );
    error(
        "{agg: {close: ['last', 1]}}",
        "TypeError: ts.resample(): the aggregate of `close` must be a string or a list of strings, not INTEGER",
    );
    error(
        "{agg: {b: 'last'}}",
        "RuntimeError: ts.resample(): the series has no column `b`, only `a`, `close`",
    );
    error(
        "{agg: {}}",
        "RuntimeError: ts.resample(): a series needs at least one column",
    );
    error(
        "{agg: ['last', 'last']}",
        "RuntimeError: ts.resample(): a series cannot have two columns `a_last`",
    );
    error(
        "{partial: 'no'}",
        "SemanticError: ts.resample(): option `partial` must be true or false, not 'no' (options: agg, timezone, offset, label, closed, partial)",
    );
    fails(
        "ts.resample(ts.create([date('1677-09-22')], [1]), '1y')",
        "RuntimeError: ts.resample(): a bucket starts outside the times of a series (years 1677 to 2262)",
    );
    fails(
        "ts.resample(5, '1h')",
        "TypeError: ts.resample(): the series must be a SERIES, not INTEGER",
    );
}

/// Trades from 09:59 on, a minute apart, with a price or a size missing here and there. The
/// third hour has no price at all.
fn trades(columns: &str) -> String {
    let price = "[5, 7, null, 4, 6, null, null]";
    let size = "[1, 2, 3, null, 5, 6, null]";
    let columns = columns.replace("PRICE", price).replace("SIZE", size);
    format!(
        "ts.create([m IN [0, 1, 2, 3, 4, 61, 62] | datetime('2024-01-02T09:59Z') + duration({{minutes: m}})], {{{columns}}})"
    )
}

#[test]
fn bars_of_trades() {
    let hours = r#"["2024-01-02T09:00","2024-01-02T10:00","2024-01-02T11:00"]"#;
    let prices = r#"["open",[5.0,7.0,null]],["high",[5.0,7.0,null]],["low",[5.0,4.0,null]],["close",[5.0,6.0,null]]"#;
    let with_volume = format!(r#"[{prices},["volume",[1.0,10.0,6.0]]]"#);
    for (columns, options) in [
        ("price: PRICE, volume: SIZE", "null"),
        ("Price: PRICE, VOLUME: SIZE, other: SIZE", "null"),
        ("value: PRICE, volume: SIZE", "null"),
        ("p: PRICE, q: SIZE", "{price: 'p', volume: 'q'}"),
        ("price: SIZE, bid: PRICE, volume: SIZE", "{price: 'bid'}"),
    ] {
        series(
            &format!("ts.ohlc({}, '1h', {options})", trades(columns)),
            hours,
            &with_volume,
        );
    }
    // No volume.
    for (columns, options) in [
        ("value: PRICE", "null"),
        ("price: PRICE, size: SIZE", "null"),
        ("volume: PRICE", "{price: 'volume'}"),
    ] {
        series(
            &format!("ts.ohlc({}, '1h', {options})", trades(columns)),
            hours,
            &format!("[{prices}]"),
        );
    }
}

#[test]
fn bars_are_those_of_resample() {
    let s = trades("price: PRICE, volume: SIZE");
    for options in [
        "label: 'start'",
        "timezone: 'Asia/Kolkata'",
        "offset: '30m', label: 'end'",
        "closed: 'end'",
        "partial: false",
    ] {
        for period in ["2m", "1h", "1d"] {
            let explicit = format!(
                "ts.resample({s}, '{period}', {{agg: {{price: ['first', 'max', 'min', 'last'], volume: 'sum'}}, {options}}})"
            );
            let names =
                "{price_first: 'open', price_max: 'high', price_min: 'low', price_last: 'close'}";
            gives(
                &format!(
                    "ts.ohlc({s}, '{period}', {{{options}}}) = ts.rename({explicit}, {names})"
                ),
                "true",
            );
        }
    }
}

#[test]
fn unclear_columns_and_other_errors_of_bars() {
    let ohlc =
        |columns: &str, options: &str| format!("ts.ohlc({}, '1h', {options})", trades(columns));
    let unclear = |option: &str, names: &str| {
        format!(
            "RuntimeError: ts.ohlc(): option `{option}` must name the column with the {option}s, as it could be any of {names}"
        )
    };
    fails(
        &ohlc("a: PRICE, b: PRICE, volume: SIZE", "null"),
        &unclear("price", "`a`, `b`"),
    );
    fails(
        &ohlc("price: PRICE, Volume: SIZE, volume: SIZE", "null"),
        &unclear("volume", "`Volume`, `volume`"),
    );
    fails(&ohlc("volume: SIZE", "null"), &unclear("price", "`volume`"));
    fails(
        &ohlc("price: PRICE", "{volume: 'size'}"),
        "RuntimeError: ts.ohlc(): the series has no column `size`, only `price`",
    );
    fails(
        &ohlc("price: PRICE", "{agg: 'last'}"),
        "SemanticError: ts.ohlc(): unknown option `agg` (options: price, volume, timezone, offset, label, closed, partial)",
    );
    gives("ts.ohlc(null, '1h')", "null");
    gives(
        &format!("ts.ohlc({}, null)", trades("price: PRICE")),
        "null",
    );
    series(
        "ts.ohlc(ts.create([], {price: []}), '1h')",
        "[]",
        r#"[["open",[]],["high",[]],["low",[]],["close",[]]]"#,
    );
}
