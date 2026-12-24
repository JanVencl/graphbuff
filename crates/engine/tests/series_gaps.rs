//! Gaps in time series: `ts.fill`, `ts.dropGaps` and `ts.gaps`.

use graphbuff::{Database, ResultValue, json};

/// Points at seconds 0, 10, 20, 40 and 50, with gaps at the start, in the middle and at the end.
const S: &str = "ts.create([0, 10, 20, 40, 50], {a: [1, null, null, 9, null], b: [null, 2, null, 4, 5]}, {unit: 's'})";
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

/// The columns `a` and `b` of the series `expression`.
#[track_caller]
fn columns(expression: &str, a: &str, b: &str) {
    gives(
        &format!("[ts.values({expression}, 'a'), ts.values({expression}, 'b')]"),
        &format!("[{a},{b}]"),
    );
}

/// The gaps between points, as `from`, `to` and `missing`, with local times.
#[track_caller]
fn missing(series: &str, step: &str, expected: &str) {
    gives(
        &format!(
            "[g IN ts.gaps({series}, duration('{step}')) | \
             toString(localdatetime(g.from)) + ' ' + toString(localdatetime(g.to)) + ' ' + g.missing]"
        ),
        expected,
    );
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let e = eval(expression).expect_err(expression);
    assert_eq!(e.to_string(), message, "{expression}");
}

#[test]
fn fills() {
    let fill = |args: &str| format!("ts.fill({S}, {args})");
    columns(
        &fill("'previous'"),
        "[1.0,1.0,1.0,9.0,9.0]",
        "[null,2.0,2.0,4.0,5.0]",
    );
    columns(
        &fill("'next'"),
        "[1.0,9.0,9.0,9.0,null]",
        "[2.0,2.0,4.0,4.0,5.0]",
    );
    // By time: 10 and 20 of 40 seconds.
    columns(
        &fill("'linear'"),
        "[1.0,3.0,5.0,9.0,null]",
        "[null,2.0,2.6666666666666665,4.0,5.0]",
    );
    columns(&fill("0"), "[1.0,0.0,0.0,9.0,0.0]", "[0.0,2.0,0.0,4.0,5.0]");
    columns(
        &fill("-1.5, {columns: ['b']}"),
        "[1.0,null,null,9.0,null]",
        "[-1.5,2.0,-1.5,4.0,5.0]",
    );
    // The points of a long gap next to the value they get.
    let a =
        |args: &str, expected: &str| gives(&format!("ts.values({}, 'a')", fill(args)), expected);
    a("'previous', {limit: 1}", "[1.0,1.0,null,9.0,9.0]");
    a("'next', {limit: 1}", "[1.0,null,9.0,9.0,null]");
    a("'linear', {limit: 1}", "[1.0,3.0,null,9.0,null]");
    a("7, {limit: 1}", "[1.0,7.0,null,9.0,7.0]");
    a(
        "'previous', {limit: null, columns: null}",
        "[1.0,1.0,1.0,9.0,9.0]",
    );
    a("'previous', {columns: []}", "[1.0,null,null,9.0,null]");
    // As `ts.at` reads between points.
    gives(
        "ts.at(ts.fill(ts.create([0, 7, 10], [1, null, 2], {unit: 's'}), 'linear'), 7, 'exact', {unit: 's'}) \
         = ts.at(ts.create([0, 10], [1, 2], {unit: 's'}), 7, 'linear', {unit: 's'})",
        "true",
    );

    let expected = "must be 'previous', 'next', 'linear' or a number";
    fails(
        &fill("'mean'"),
        &format!("SemanticError: ts.fill(): the filling {expected}, not 'mean'"),
    );
    fails(
        &fill("[1]"),
        &format!("TypeError: ts.fill(): the filling {expected}, not LIST"),
    );
    fails(
        &fill("0, {limit: 0}"),
        "SemanticError: ts.fill(): option `limit` must be an integer above zero, not 0 (options: limit, columns)",
    );
    fails(
        &fill("0, {limit: 1.5}"),
        "TypeError: ts.fill(): option `limit` must be an integer above zero, not FLOAT (options: limit, columns)",
    );
    fails(
        &fill("0, {columns: ['c']}"),
        "RuntimeError: ts.fill(): the series has no column `c`, only `a`, `b`",
    );
}

#[test]
fn drops() {
    let s = "ts.create([0, 1, 2, 3], {a: [1, null, 3, null], b: [1, 2, null, null]}, {unit: 's'})";
    columns(&format!("ts.dropGaps({s})"), "[1.0]", "[1.0]");
    columns(
        &format!("ts.dropGaps({s}, {{when: 'any'}})"),
        "[1.0]",
        "[1.0]",
    );
    columns(
        &format!("ts.dropGaps({s}, {{when: 'all'}})"),
        "[1.0,null,3.0]",
        "[1.0,2.0,null]",
    );
    columns(
        &format!("ts.dropGaps({s}, {{columns: ['a']}})"),
        "[1.0,3.0]",
        "[1.0,null]",
    );
    gives(&format!("ts.dropGaps({s}, {{columns: []}}) = {s}"), "true");
    fails(
        &format!("ts.dropGaps({s}, {{when: 'both'}})"),
        "SemanticError: ts.dropGaps(): option `when` must be one of 'any', 'all', not 'both' (options: when, columns)",
    );
    fails(
        &format!("ts.dropGaps({s}, {{columns: ['c']}})"),
        "RuntimeError: ts.dropGaps(): the series has no column `c`, only `a`, `b`",
    );
}

#[test]
fn missing_points() {
    missing(
        S,
        "PT10S",
        r#"["1970-01-01T00:00:20 1970-01-01T00:00:40 1"]"#,
    );
    missing(S, "PT20S", "[]");
    // Steps that do not meet the next point count as far as they are before it.
    missing(
        S,
        "PT15S",
        r#"["1970-01-01T00:00:20 1970-01-01T00:00:40 1"]"#,
    );
    missing(
        S,
        "PT4S",
        r#"["1970-01-01T00:00 1970-01-01T00:00:10 2","1970-01-01T00:00:10 1970-01-01T00:00:20 2","1970-01-01T00:00:20 1970-01-01T00:00:40 4","1970-01-01T00:00:40 1970-01-01T00:00:50 2"]"#,
    );
    gives(
        "ts.gaps(ts.create([date('2024-01-05'), date('2024-01-08')], [1, 2]), duration('P1D'))",
        r#"[{"from":"2024-01-05T00:00Z","missing":2,"to":"2024-01-08T00:00Z"}]"#,
    );
    // Days by the zone: the day of the change to summer time has 23 hours, the other 25.
    let days = |month: &str, options: &str| {
        format!(
            "ts.create([localdatetime('2024-{month}T00:00'), localdatetime('2024-{month}T00:00') + duration('P1D')], [1, 2], {{{options}}})"
        )
    };
    for month in ["03-31", "10-27"] {
        missing(&days(month, "timezone: 'Europe/Prague'"), "P1D", "[]");
    }
    missing(
        &days("10-27", "timezone: 'Europe/Prague'"),
        "PT24H",
        r#"["2024-10-27T00:00 2024-10-28T00:00 1"]"#,
    );
    // Months count from the point before the gap, not from the end of a short one.
    let ends = "ts.create([date('2024-01-31'), date('2024-05-31'), date('2024-06-30'), date('2025-06-30')], [1, 2, 3, 4])";
    missing(
        ends,
        "P1M",
        r#"["2024-01-31T00:00 2024-05-31T00:00 3","2024-06-30T00:00 2025-06-30T00:00 11"]"#,
    );
    missing(ends, "P1Y", "[]");
    missing(ends, "P5000000Y", "[]");
    missing(
        "ts.create([date('1700-01-01'), date('2200-01-01')], [1, 2], {timezone: 'Europe/Prague'})",
        "P1D",
        r#"["1700-01-01T00:00 2200-01-01T00:00 182620"]"#,
    );

    fails(
        &format!("ts.gaps({S}, 60)"),
        "TypeError: ts.gaps(): the step must be a period such as '5m', or a duration, not INTEGER",
    );
    for step in ["PT0S", "-P1D", "P1M-1D"] {
        fails(
            &format!("ts.gaps({S}, duration('{step}'))"),
            "RuntimeError: ts.gaps(): the step must be longer than zero, without a negative part",
        );
    }
}

/// Period strings are the same as durations, also those that make no buckets.
#[test]
fn steps_as_strings() {
    let days = "ts.create([date('2024-01-31'), date('2024-05-31'), date('2025-05-31')], [1, 2, 3], {timezone: 'Europe/Prague'})";
    for (text, step) in [
        ("12h", "PT12H"),
        ("36h", "PT36H"),
        ("1d", "P1D"),
        ("2w", "P14D"),
        ("1mo", "P1M"),
        ("1q", "P3M"),
        ("1y", "P1Y"),
    ] {
        gives(
            &format!("ts.gaps({days}, '{text}') = ts.gaps({days}, duration('{step}'))"),
            "true",
        );
    }
    gives(
        &format!("[g IN ts.gaps({days}, '1mo') | g.missing]"),
        "[3,11]",
    );
    fails(
        &format!("ts.gaps({days}, '1x')"),
        "RuntimeError: ts.gaps(): the period '1x' has an unknown unit: use ns, us, ms, s, m (minutes), h, d, w, mo (months), q (quarters) or y",
    );
}

/// From the last day of a month, steps of months go to last days.
#[test]
fn ends_of_months() {
    // 41 last days, `months` apart and at the time of day of `first`, less those in `out`.
    let count = |first: &str, months: i64, zone: &str, out: &str, step: &str, expected: &str| {
        let i = format!("i IN range(0, 40) WHERE NOT i IN {out}");
        let next = format!("localdatetime('{first}') + duration({{months: i * {months} + 1}})");
        let s =
            format!("ts.create([{i} | {next} - duration('P1D')], [{i} | i], {{timezone: {zone}}})");
        gives(
            &format!("[g IN ts.gaps({s}, '{step}') | g.missing]"),
            expected,
        );
    };
    for zone in ["'UTC'", "'Europe/Prague'", "'America/New_York'"] {
        for first in ["2023-01-01T00:00", "2023-01-01T16:00", "2023-02-01T23:59"] {
            for (months, step) in [(1, "1mo"), (2, "2mo"), (3, "1q"), (12, "1y")] {
                count(first, months, zone, "[]", step, "[]");
                count(first, months, zone, "[3, 4, 9]", step, "[2,1]");
            }
        }
    }
    let dates = |dates: &str| format!("ts.create([d IN {dates} | date(d)], [d IN {dates} | 1])");
    for (points, step, expected) in [
        ("['2024-01-31', '2024-03-31']", "'1mo'", "[1]"),
        ("['2023-02-28', '2024-02-29']", "'1y'", "[]"),
        ("['2023-02-28', '2025-02-28']", "'1y'", "[1]"),
        // Series on the 28th, 29th and 30th, where February has no such day.
        (
            "['2023-01-28', '2023-02-28', '2023-03-28', '2023-05-28']",
            "'1mo'",
            "[1]",
        ),
        (
            "['2023-01-29', '2023-02-28', '2023-03-29', '2023-05-29']",
            "'1mo'",
            "[1]",
        ),
        (
            "['2023-01-30', '2023-02-28', '2023-03-30', '2023-04-30', '2023-06-30']",
            "'1mo'",
            "[1]",
        ),
        (
            "['2023-02-28', '2023-05-28', '2023-08-28']",
            "'1mo'",
            "[2,2]",
        ),
        (
            "['2023-02-28', '2023-05-30', '2023-08-30']",
            "'1mo'",
            "[2,2]",
        ),
        // Other days, and steps with days, are as far on as they say.
        ("['2023-02-27', '2023-03-28']", "'1mo'", "[1]"),
        ("['2023-02-28', '2023-03-31']", "duration('P1M1D')", "[1]"),
    ] {
        let s = dates(points);
        gives(
            &format!("[g IN ts.gaps({s}, {step}) | g.missing]"),
            expected,
        );
    }
}

/// `ts.gaps` finds as many missing points as `ts.asFreq` adds.
#[test]
fn agrees_with_as_freq() {
    let mut state = 7_u64;
    let mut random = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let db = Database::in_memory();
    for round in 0..200 {
        let zone = ["UTC", "Europe/Prague", "America/New_York"][random(3) as usize];
        let step = ["1mo", "2mo", "1q", "1y", "5mo"][round % 5];
        // A day from the start of the month, or the last one.
        let (day, hour) = (random(29) as i64 - 1, 4 + random(20));
        let out: Vec<u64> = (0..30).filter(|_| random(4) == 0).collect();
        let query = format!(
            "WITH ts.times(ts.asFreq(ts.create([], [], {{timezone: '{zone}'}}), '{step}', \
               {{offset: duration({{days: {day}, hours: {hour}}}), \
                from: date('1980-01-01'), to: date('2000-01-01')}})) AS all \
             WITH [i IN range(0, size(all) - 1) WHERE NOT i IN {out:?} | all[i]] AS times \
             WITH ts.create(times, [t IN times | 1], {{timezone: '{zone}'}}) AS s \
             RETURN size(ts.asFreq(s, '{step}')) - size(s), \
               reduce(n = 0, g IN ts.gaps(s, '{step}') | n + g.missing)"
        );
        let row = db
            .execute(&query)
            .unwrap_or_else(|e| panic!("{query}: {e}"))
            .rows
            .remove(0);
        assert_eq!(row[0], row[1], "round {round}: {query}");
    }
}

#[test]
fn nulls_and_empty_series() {
    let one_gap = "ts.create([0], [null], {unit: 's'})";
    for (call, empty) in [
        ("ts.fill(_, 'previous')", EMPTY),
        ("ts.fill(_, 'linear')", EMPTY),
        ("ts.fill(_, 0)", EMPTY),
        ("ts.dropGaps(_)", EMPTY),
        ("ts.gaps(_, duration('P1M'))", "[]"),
    ] {
        let name = call.split('(').next().unwrap();
        gives(&call.replace('_', "null"), "null");
        gives(&format!("{} = {empty}", call.replace('_', EMPTY)), "true");
        gives(&format!("{} IS NULL", call.replace('_', one_gap)), "false");
        fails(
            &call.replace('_', "5"),
            &format!("TypeError: {name}(): the series must be a SERIES, not INTEGER"),
        );
    }
    gives(&format!("ts.fill({S}, null)"), "null");
    gives(&format!("ts.gaps({S}, null)"), "null");
}
