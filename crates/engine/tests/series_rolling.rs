//! `ts.rolling` and `ts.expanding`.

use graphbuff::{Database, json};

#[track_caller]
fn gives(expression: &str, json: &str) {
    let result = Database::in_memory()
        .execute(&format!("RETURN {expression}"))
        .unwrap();
    let mut text = String::new();
    json::write_row(&mut text, &result.rows[0]);
    assert_eq!(text, format!("[{json}]"), "{expression}");
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let error = Database::in_memory()
        .execute(&format!("RETURN {expression}"))
        .unwrap_err();
    assert_eq!(error.to_string(), message, "{expression}");
}

/// Points at these minutes, with a gap.
const S: &str = "ts.create([m IN [0, 1, 2, 60, 61] | datetime('2024-01-02T09:00Z') + duration({minutes: m})], [5, 3, null, 4, 8])";

#[test]
fn windows_of_points_and_of_time() {
    for (window, agg, options, values) in [
        ("2", "'sum'", "null", "[null,8.0,null,null,12.0]"),
        ("2", "'sum'", "{minPoints: 1}", "[5.0,8.0,3.0,4.0,12.0]"),
        ("1", "'last'", "null", "[5.0,3.0,null,4.0,8.0]"),
        ("9", "'max'", "{minPoints: 3}", "[null,null,null,5.0,8.0]"),
        // The number of values is known, however few there are.
        ("3", "'count'", "null", "[1.0,2.0,2.0,2.0,2.0]"),
        // From 09:00 on, not including it, for the point at 10:00.
        ("'1h'", "'avg'", "null", "[5.0,4.0,4.0,3.5,6.0]"),
        ("'61m'", "'avg'", "null", "[5.0,4.0,4.0,4.0,5.0]"),
        (
            "duration('PT1H')",
            "'min'",
            "{minPoints: 2}",
            "[null,3.0,3.0,3.0,4.0]",
        ),
        ("'1d'", "'median'", "null", "[5.0,4.0,4.0,4.0,4.5]"),
        ("'1mo'", "'first'", "null", "[5.0,5.0,5.0,5.0,5.0]"),
        ("'1m'", "'stdev'", "null", "[0.0,0.0,null,0.0,0.0]"),
    ] {
        gives(
            &format!("ts.values(ts.rolling({S}, {window}, {agg}, {options}))"),
            values,
        );
    }
    gives(
        &format!("ts.values(ts.expanding({S}, 'max'))"),
        "[5.0,5.0,5.0,5.0,8.0]",
    );
    gives(
        &format!("ts.values(ts.expanding({S}, 'sum', {{minPoints: 3}}))"),
        "[null,null,null,12.0,20.0]",
    );
    gives(
        &format!("ts.times(ts.rolling({S}, 2, 'sum')) = ts.times({S})"),
        "true",
    );
}

/// The same forms and names as in `ts.resample`.
#[test]
fn columns_are_named_as_in_resample() {
    let s = "ts.create([1, 2], {b: [1, 2], a: [3, 5]}, {unit: 's', timezone: 'Europe/Prague'})";
    for agg in [
        "'last'",
        "['min', 'max']",
        "{b: 'sum'}",
        "{b: ['avg', 'count'], a: 'last'}",
    ] {
        // The last window has all points, as the one bucket does.
        for rolling in [
            format!("ts.rolling({s}, 2, {agg})"),
            format!("ts.expanding({s}, {agg})"),
        ] {
            gives(
                &format!(
                    "[ts.columns({rolling}), ts.info({rolling}).zone, \
                     [c IN ts.columns({rolling}) | ts.values({rolling}, c)[1]]] = \
                     [ts.columns(ts.resample({s}, '1d', {{agg: {agg}}})), 'Europe/Prague', \
                     [c IN ts.columns({rolling}) | ts.values(ts.resample({s}, '1d', {{agg: {agg}}}), c)[0]]]"
                ),
                "true",
            );
        }
    }
}

/// A day back is 23 hours when clocks went forward, and a month back from the end of February
/// is the end of January.
#[test]
fn time_follows_the_calendar_of_the_zone() {
    let count = |times: &str, zone: &str, window: &str| {
        format!(
            "ts.values(ts.rolling(ts.create([t IN {times} | datetime(t)], [t IN {times} | 1], {{timezone: {zone}}}), '{window}', 'count'))"
        )
    };
    let hours =
        "['2024-03-30T11:00Z', '2024-03-30T11:30Z', '2024-03-31T10:00Z', '2024-03-31T11:00Z']";
    gives(&count(hours, "'Europe/Prague'", "1d"), "[1.0,2.0,2.0,2.0]");
    gives(&count(hours, "null", "1d"), "[1.0,2.0,3.0,3.0]");
    let days =
        "['2024-01-31T00:00Z', '2024-02-01T00:00Z', '2024-02-29T00:00Z', '2024-03-31T00:00Z']";
    gives(&count(days, "null", "1mo"), "[1.0,2.0,2.0,1.0]");
}

/// From the last day of a month, windows of months and `ts.tail` go back to a last day.
#[test]
fn months_back_from_a_last_day() {
    let db = Database::in_memory();
    // How many points there are in each window, and in that of `ts.tail` up to each point.
    let counts = |times: &str, zone: &str, window: &str| {
        let query = format!(
            "WITH {times} AS times \
             WITH ts.create(times, [t IN times | 1], {{timezone: '{zone}'}}) AS s \
             RETURN [n IN ts.values(ts.rolling(s, duration('{window}'), 'count')) | toInteger(n)], \
               [t IN ts.times(s) | \
                 size(ts.tail(ts.slice(s, null, t + duration('PT1S')), duration('{window}')))]"
        );
        let row = db.execute(&query).unwrap().rows.remove(0);
        assert_eq!(row[0], row[1], "ts.tail differs: {query}");
        let mut text = String::new();
        json::write_row(&mut text, &row[..1]);
        text
    };
    for zone in ["UTC", "Europe/Prague", "America/New_York"] {
        for time in ["00:00", "02:30", "16:00", "23:59:59"] {
            // Points on the last day of 40 months, or on the 28th, 29th or 30th, which February
            // moves to its last day.
            for day in ["last", "28", "29", "30"] {
                let times = match day {
                    "last" => format!(
                        "[i IN range(1, 40) | localdatetime('2022-12-01T{time}') \
                         + duration({{months: i}}) - duration('P1D')]"
                    ),
                    day => format!(
                        "[i IN range(1, 40) | localdatetime('2022-12-{day}T{time}') \
                         + duration({{months: i}})]"
                    ),
                };
                for (window, points) in [("P1M", 1), ("P2M", 2), ("P3M", 3), ("P1Y", 12)] {
                    let want: Vec<String> =
                        (1..=40).map(|i: i32| i.min(points).to_string()).collect();
                    assert_eq!(
                        counts(&times, zone, window),
                        format!("[[{}]]", want.join(",")),
                        "{day} {time} {zone} {window}"
                    );
                }
            }
        }
        // Every day: at the end of a month, those of that month.
        let days =
            "[i IN range(0, 1500) | localdatetime('2023-01-01T12:00') + duration({days: i})]";
        let query = format!(
            "WITH {days} AS days \
             WITH ts.rolling(ts.create(days, [d IN days | 1], {{timezone: '{zone}'}}), '1mo', 'count') AS s \
             UNWIND ts.toRows(s) AS row WITH row \
             WHERE (row.time + duration('P1D')).day = 1 AND row.value <> row.time.day \
             RETURN count(*)"
        );
        assert_eq!(
            db.execute(&query).unwrap().rows[0][0].as_int(),
            Some(0),
            "{zone}"
        );
    }
    // Not with days in the window: from 30 March and 29 March on.
    let ends = "[date('2024-03-30'), date('2024-03-31'), date('2024-04-30')]";
    assert_eq!(counts(ends, "UTC", "P1M"), "[[1,2,1]]");
    assert_eq!(counts(ends, "UTC", "P1M1D"), "[[1,2,3]]");
}

#[test]
fn nulls_empty_series_and_errors() {
    let empty = "ts.create([], {close: []}, {timezone: 'Europe/Prague'})";
    for null in [
        "ts.rolling(null, 2, 'sum')".to_string(),
        "ts.expanding(null, 'sum')".to_string(),
        format!("ts.rolling({S}, null, 'sum')"),
    ] {
        gives(&null, "null");
    }
    gives(&format!("ts.rolling({empty}, 2, 'sum') = {empty}"), "true");
    gives(
        &format!("ts.rolling({empty}, '1d', 'sum') = {empty}"),
        "true",
    );
    gives(&format!("ts.expanding({empty}, 'sum') = {empty}"), "true");
    let error = |arguments: &str, message: &str| {
        fails(&format!("ts.rolling({S}, {arguments})"), message);
    };
    error(
        "0, 'sum'",
        "SemanticError: ts.rolling(): the window must have at least one point, not 0",
    );
    error(
        "1.5, 'sum'",
        "TypeError: ts.rolling(): the window must be a number of points, a period such as '1h', or a duration, not FLOAT",
    );
    error(
        "true, 'sum'",
        "TypeError: ts.rolling(): the window must be a period such as '5m', or a duration, not BOOLEAN",
    );
    error(
        "duration('-PT1H'), 'sum'",
        "RuntimeError: ts.rolling(): the window must be longer than zero, without a negative part",
    );
    error(
        "3, 'sum', {minPoints: 4}",
        "SemanticError: ts.rolling(): option `minPoints` is 4, but the window has only 3 points",
    );
    error(
        "3, 'sum', {minPoints: 0}",
        "SemanticError: ts.rolling(): option `minPoints` must be an integer above zero, not 0 (options: minPoints)",
    );
    error(
        "3, null",
        "TypeError: ts.rolling(): the aggregate of `value` must be a string or a list of strings, not NULL",
    );
    error(
        "3, 'mean'",
        "SemanticError: ts.rolling(): the aggregate of `value` must be one of 'first', 'last', 'min', 'max', 'sum', 'avg', 'median', 'count', 'stdev', not 'mean'",
    );
    fails(
        &format!("ts.expanding({S}, {{x: 'sum'}})"),
        "RuntimeError: ts.expanding(): the series has no column `x`, only `value`",
    );
}
