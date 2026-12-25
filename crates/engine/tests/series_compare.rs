//! `ts.periodToDate` and `ts.samePeriod`.

use graphbuff::{Database, json};

#[track_caller]
fn gives(expression: &str, json: &str) {
    let result = Database::in_memory()
        .execute(&format!("RETURN {expression}"))
        .unwrap_or_else(|e| panic!("{expression}: {e}"));
    let mut text = String::new();
    json::write_row(&mut text, &result.rows[0]);
    assert_eq!(text, format!("[{json}]"), "{expression}");
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let error = Database::in_memory()
        .execute(&format!("RETURN {expression}"))
        .unwrap_err();
    let error = error.to_string();
    let error = error
        .split_once(": ")
        .map_or(&*error, |(_, message)| message);
    assert_eq!(error, message, "{expression}");
}

/// A series with the values 1, 2, 3 … at these times.
fn at(times: &[&str], zone: &str) -> String {
    let times: Vec<String> = times.iter().map(|t| format!("datetime('{t}')")).collect();
    let values: Vec<String> = (1..=times.len()).map(|i| i.to_string()).collect();
    format!(
        "ts.create([{}], [{}], {{timezone: '{zone}'}})",
        times.join(", "),
        values.join(", ")
    )
}

#[test]
fn bars_so_far() {
    let bars = "ts.create([date('2023-12-29'), date('2024-01-02'), date('2024-01-31'), date('2024-02-01')], \
                {open: [1, 5, null, 7], high: [2, 6, 9, 8], low: [1, 4, 3, 7], close: [2, 5, 8, 7], volume: [10, null, 20, 5]})";
    let month = format!("ts.periodToDate({bars}, '1mo')");
    gives(
        &format!("[c IN ts.columns({month}) | [c, ts.values({month}, c)]]"),
        r#"[["close",[2.0,5.0,8.0,7.0]],["high",[2.0,6.0,9.0,8.0]],["low",[1.0,4.0,3.0,7.0]],["open",[1.0,5.0,5.0,7.0]],["volume",[10.0,null,20.0,5.0]]]"#,
    );
    // The last point of each period is what ts.resample makes of it.
    for (period, last) in [
        ("1mo", "[0, 2, 3]"),
        ("1q", "[0, 3]"),
        ("1y", "[0, 3]"),
        ("1w", "[0, 1, 3]"),
    ] {
        gives(
            &format!(
                "all(c IN ts.columns({bars}) WHERE [i IN {last} | ts.values(ts.periodToDate({bars}, '{period}'), c)[i]] \
                 = ts.values(ts.resample({bars}, '{period}'), c) OR c = 'volume')"
            ),
            "true",
        );
    }
    gives(
        &format!(
            "[ts.values(ts.periodToDate(ts.select({bars}, 'high'), '1y', {{agg: 'first'}})), \
             ts.columns(ts.periodToDate({bars}, '1y', {{agg: {{high: ['max', 'count']}}}}))]"
        ),
        r#"[[2.0,6.0,6.0,6.0],["high_max","high_count"]]"#,
    );
}

#[test]
fn periods_to_date_follow_zone_and_options() {
    // 23:30 UTC is the next month in Prague.
    let s = at(
        &[
            "2024-01-31T22:30Z",
            "2024-01-31T23:30Z",
            "2024-02-01T00:30Z",
        ],
        "Europe/Prague",
    );
    let sum =
        |options: &str| format!("ts.values(ts.periodToDate({s}, '1mo', {{agg: 'sum'{options}}}))");
    gives(&sum(""), "[1.0,2.0,5.0]");
    gives(&sum(", timezone: 'UTC'"), "[1.0,3.0,3.0]");
    gives(&sum(", offset: '1d'"), "[1.0,3.0,6.0]");
    gives(
        &format!("ts.info(ts.periodToDate({s}, '1mo', {{timezone: 'UTC'}})).zone"),
        r#""UTC""#,
    );
    let s = at(
        &[
            "2024-01-01T00:00Z",
            "2024-01-01T12:00Z",
            "2024-01-02T00:00Z",
        ],
        "UTC",
    );
    let closed = |side: &str| {
        format!("ts.values(ts.periodToDate({s}, '1d', {{agg: 'sum', closed: '{side}'}}))")
    };
    gives(&closed("start"), "[1.0,3.0,3.0]");
    gives(&closed("end"), "[1.0,2.0,5.0]");
    // The day on which the clocks go back has 25 hours.
    let s = at(
        &[
            "2024-10-26T22:00Z",
            "2024-10-27T22:30Z",
            "2024-10-27T23:00Z",
        ],
        "Europe/Prague",
    );
    gives(
        &format!("ts.values(ts.periodToDate({s}, '1d', {{agg: 'count'}}))"),
        "[1.0,2.0,1.0]",
    );
}

/// The places are those of `time - duration`, whatever the length of months and years.
#[test]
fn same_period_matches_durations() {
    for (times, period, values) in [
        // 29 February has no such day a year before, and only itself leads to 28 February.
        (
            &[
                "2023-02-28T09:00Z",
                "2024-02-28T09:00Z",
                "2024-02-29T09:00Z",
                "2025-02-28T09:00Z",
            ][..],
            "1y",
            "[null,1.0,1.0,2.0]",
        ),
        // The last days of March all go back to the last day of February.
        (
            &[
                "2024-02-28T00:00Z",
                "2024-02-29T00:00Z",
                "2024-03-28T00:00Z",
                "2024-03-29T00:00Z",
                "2024-03-30T00:00Z",
                "2024-03-31T00:00Z",
            ],
            "1mo",
            "[null,null,1.0,2.0,2.0,2.0]",
        ),
        // 30 April goes back to 30 March, not to the last day.
        (
            &[
                "2024-03-30T00:00Z",
                "2024-03-31T00:00Z",
                "2024-04-30T00:00Z",
            ],
            "1mo",
            "[null,null,1.0]",
        ),
        (
            &[
                "2023-11-30T00:00Z",
                "2024-02-29T00:00Z",
                "2024-05-31T00:00Z",
            ],
            "1q",
            "[null,null,2.0]",
        ),
        (
            &[
                "2024-01-01T00:00Z",
                "2024-01-08T00:00Z",
                "2024-01-15T00:30Z",
            ],
            "1w",
            "[null,1.0,null]",
        ),
    ] {
        let s = at(times, "UTC");
        gives(
            &format!("ts.values(ts.samePeriod({s}, '{period}'))"),
            values,
        );
        // The same with the arithmetic of Cypher.
        let duration = match period {
            "1y" => "P1Y",
            "1mo" => "P1M",
            "1q" => "P3M",
            _ => "P7D",
        };
        gives(
            &format!(
                "[t IN ts.times({s}) | head([p IN ts.toRows({s}) WHERE p.time = t - duration('{duration}') | p.value])]"
            ),
            values,
        );
        gives(
            &format!("ts.values(ts.samePeriod({s}, duration('{duration}')))"),
            values,
        );
    }
}

#[test]
fn same_period_keeps_the_time_on_the_clock() {
    // 12:00 in Prague before and after the clocks go forward: 25 or 23 hours in UTC.
    let times = [
        "2024-03-30T11:00Z",
        "2024-03-31T10:00Z",
        "2024-04-01T10:00Z",
    ];
    let days = |zone: &str| format!("ts.values(ts.samePeriod({}, '1d'))", at(&times, zone));
    gives(&days("Europe/Prague"), "[null,1.0,2.0]");
    gives(&days("UTC"), "[null,null,2.0]");
    let s = at(&times, "UTC");
    gives(
        &format!("ts.values(ts.samePeriod({s}, '1d', {{timezone: 'Europe/Prague'}}))"),
        "[null,1.0,2.0]",
    );
}

#[test]
fn tolerance_reaches_further_back() {
    let s = "ts.create([date('2022-12-30'), date('2023-01-03'), date('2024-01-02'), date('2024-01-03')], {a: [1, null, 3, 4], b: [5, 6, 7, 8]})";
    let same = |options: &str| format!("ts.toRows(ts.samePeriod({s}, '1y'{options}))[2..]");
    gives(
        &same(""),
        r#"[{"a":null,"b":null,"time":"2024-01-02T00:00Z"},{"a":null,"b":6.0,"time":"2024-01-03T00:00Z"}]"#,
    );
    // 2 January 2023 has none, but 30 December is three days before. A gap stays one.
    gives(
        &same(", {tolerance: '3d'}"),
        r#"[{"a":1.0,"b":5.0,"time":"2024-01-02T00:00Z"},{"a":null,"b":6.0,"time":"2024-01-03T00:00Z"}]"#,
    );
    gives(
        &format!("{} = {}", same(", {tolerance: '2d'}"), same("")),
        "null",
    );
    // The change from a year before.
    let b = format!("ts.select({s}, 'b')");
    gives(
        &format!("ts.values({b} / ts.samePeriod({b}, '1y', {{tolerance: '3d'}}) - 1)[2..]"),
        "[0.3999999999999999,0.33333333333333326]",
    );
}

#[test]
fn nulls_empty_series_and_errors() {
    let empty = "ts.create([], {a: []}, {timezone: 'Europe/Prague'})";
    let s = at(&["2024-01-01T00:00Z"], "UTC");
    for name in ["ts.periodToDate", "ts.samePeriod"] {
        gives(&format!("{name}(null, '1y')"), "null");
        gives(&format!("{name}({s}, null)"), "null");
        gives(
            &format!(
                "[ts.columns({name}({empty}, '1y')), size({name}({empty}, '1y')), ts.info({name}({empty}, '1y')).zone]"
            ),
            r#"[["a"],0,"Europe/Prague"]"#,
        );
    }
    // The first point there can be has nothing before it.
    gives(
        "ts.values(ts.samePeriod(ts.create([datetime('1677-09-21T01:00Z')], [1]), '1y'))",
        "[null]",
    );
    fails(
        &format!("ts.samePeriod({s}, duration('P-1M'))"),
        "ts.samePeriod(): the period must be longer than zero, without a negative part",
    );
    fails(
        &format!("ts.samePeriod({s}, '1y', {{agg: 'last'}})"),
        "ts.samePeriod(): unknown option `agg` (options: tolerance, timezone)",
    );
    fails(
        &format!("ts.periodToDate({s}, duration('P1M1D'))"),
        "ts.periodToDate(): a period must be only months, only days or only a time, not a mix of them, as those have no fixed length",
    );
}
