//! `ts.create` and `ts.fromRows`: series made in Cypher.

use std::collections::BTreeMap;
use std::sync::Arc;

use graphbuff::{Database, Error, ResultValue, Series, Temporal, Tz, Value, json};

/// The series of a query's first value, or `None` for null.
fn made_with(query: &str, params: &[(&str, Value)]) -> graphbuff::Result<Option<Arc<Series>>> {
    let params: BTreeMap<String, Value> = params
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let result = Database::in_memory().execute_with_params(query, &params)?;
    Ok(match &result.rows[0][0] {
        ResultValue::Null => None,
        v => Some(v.as_series().expect("a series").clone()),
    })
}

/// The series of the expression `call`.
#[track_caller]
fn made(call: &str) -> Arc<Series> {
    made_with(&format!("RETURN {call}"), &[])
        .unwrap_or_else(|e| panic!("`{call}` failed: {e}"))
        .unwrap_or_else(|| panic!("`{call}` is null"))
}

#[track_caller]
fn is_null(call: &str) {
    assert_eq!(
        made_with(&format!("RETURN {call}"), &[]).unwrap(),
        None,
        "{call}"
    );
}

#[track_caller]
fn fails(call: &str, message: &str) {
    let e = made_with(&format!("RETURN {call}"), &[]).expect_err(call);
    assert_eq!(e.to_string(), message, "{call}");
}

fn names(s: &Series) -> Vec<&str> {
    s.names().iter().map(|n| &**n).collect()
}

/// The times as UTC date-times.
fn times(s: &Series) -> Vec<String> {
    s.times()
        .map(|t| Temporal::from_epoch_nanos(t.into()).unwrap().to_string())
        .collect()
}

/// A column's values, `None` for gaps.
fn column(s: &Series, name: &str) -> Vec<Option<f64>> {
    s.values(s.column_index(name).expect(name))
        .map(|v| (!v.is_nan()).then_some(v))
        .collect()
}

#[test]
fn create_takes_one_list_or_a_map_of_lists() {
    let s = made(
        "ts.create([datetime('2024-01-02T09:00Z'), datetime('2024-01-02T09:01+01:00')], [1, 2.5])",
    );
    assert_eq!(names(&s), ["value"]);
    assert_eq!(times(&s), ["2024-01-02T08:01Z", "2024-01-02T09:00Z"]);
    assert_eq!(column(&s, "value"), [Some(2.5), Some(1.0)]);
    assert_eq!(s.zone(), None);

    // The columns of a map are in the order of their names.
    let s = made(
        "TS.Create([date('2024-01-02'), date('2024-01-03')], {open: [1, null], close: [null, 4], b: [5, 6]}, {})",
    );
    assert_eq!(names(&s), ["b", "close", "open"]);
    assert_eq!(column(&s, "open"), [Some(1.0), None]);
    assert_eq!(column(&s, "close"), [None, Some(4.0)]);
}

#[test]
fn values_are_floats() {
    // 2^53 + 1 is not a float.
    let s = made(
        "ts.create([1, 2, 3, 4, 5], [9007199254740993, 1.0 / 0.0, 0.0 / 0.0, -0.0, null], {unit: 's'})",
    );
    assert_eq!(
        column(&s, "value"),
        [
            Some(9007199254740992.0),
            Some(f64::INFINITY),
            None,
            Some(0.0),
            None
        ]
    );
}

#[test]
fn integer_times_need_a_unit() {
    for (unit, time) in [
        ("s", 1_704_186_000),
        ("ms", 1_704_186_000_000),
        ("us", 1_704_186_000_000_000),
        ("ns", 1_704_186_000_000_000_000_i64),
    ] {
        let s = made(&format!("ts.create([{time}], [1], {{unit: '{unit}'}})"));
        assert_eq!(times(&s), ["2024-01-02T09:00Z"], "{unit}");
        let s = made(&format!(
            "ts.fromRows([{{time: {time}, v: 1}}], {{unit: '{unit}'}})"
        ));
        assert_eq!(times(&s), ["2024-01-02T09:00Z"], "{unit}");
    }
    fails(
        "ts.create([datetime(), 5], [1, 2])",
        "RuntimeError: ts.create(): `times[1]` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
    );
    // Other times do not use it, and may be mixed with integers.
    let s = made("ts.create([86400, date('1970-01-03'), -1], [1, 2, 3], {unit: 's'})");
    assert_eq!(
        times(&s),
        [
            "1969-12-31T23:59:59Z",
            "1970-01-02T00:00Z",
            "1970-01-03T00:00Z"
        ]
    );
}

#[test]
fn local_times_are_read_in_the_time_zone() {
    let local = "[localdatetime('2024-07-01T12:00'), date('2024-01-02'), datetime('2024-01-01T00:00-05:00')], [1, 2, 3]";
    let s = made(&format!("ts.create({local})"));
    assert_eq!(
        times(&s),
        [
            "2024-01-01T05:00Z",
            "2024-01-02T00:00Z",
            "2024-07-01T12:00Z"
        ]
    );
    assert_eq!(s.zone(), None);
    let s = made(&format!(
        "ts.create({local}, {{timezone: 'europe/prague'}})"
    ));
    assert_eq!(
        times(&s),
        [
            "2024-01-01T05:00Z",
            "2024-01-01T23:00Z",
            "2024-07-01T10:00Z"
        ]
    );
    assert_eq!(s.zone(), Tz::find("Europe/Prague"));
    // The zone of the times is not the series'.
    let s = made("ts.create([datetime('2024-01-02T09:00[Europe/Prague]')], [1])");
    assert_eq!(
        (times(&s), s.zone()),
        (vec!["2024-01-02T08:00Z".to_string()], None)
    );
    // Integers are instants.
    let s = made("ts.create([0], [1], {unit: 's', timezone: 'Asia/Tokyo'})");
    assert_eq!(times(&s), ["1970-01-01T00:00Z"]);
}

/// As `datetime({…, timezone: …})` reads them.
#[test]
fn local_times_at_clock_changes() {
    for (local, utc) in [
        ("2024-03-31T01:59", "2024-03-31T00:59Z"),
        ("2024-03-31T02:30", "2024-03-31T01:30Z"), // skipped: 03:30 +02:00
        ("2024-03-31T03:00", "2024-03-31T01:00Z"),
        ("2024-10-27T02:30", "2024-10-27T00:30Z"), // twice: the earlier, +02:00
        ("2024-10-27T03:00", "2024-10-27T02:00Z"),
    ] {
        let s = made(&format!(
            "ts.create([localdatetime('{local}')], [1], {{timezone: 'Europe/Prague'}})"
        ));
        assert_eq!(times(&s), [utc], "{local}");
        let r = Database::in_memory()
            .execute(&format!(
                "RETURN datetime('{local}[Europe/Prague]') = datetime('{utc}')"
            ))
            .unwrap();
        assert_eq!(r.rows[0][0], ResultValue::Bool(true), "{local}");
    }
    // A skipped time may meet another point.
    let both = "[localdatetime('2024-03-31T03:30'), localdatetime('2024-03-31T02:30')], [1, 2]";
    let s = made(&format!("ts.create({both}, {{timezone: 'Europe/Prague'}})"));
    assert_eq!(column(&s, "value"), [Some(2.0)]);
    // A date-time knows which of the two it is.
    let s = made(
        "ts.create([datetime('2024-10-27T02:30+01:00'), datetime('2024-10-27T02:30+02:00')], [1, 2], {timezone: 'Europe/Prague'})",
    );
    assert_eq!(times(&s), ["2024-10-27T00:30Z", "2024-10-27T01:30Z"]);
    // A day that starts at 01:00, as the clocks change at midnight.
    let s = made("ts.create([date('2024-03-31')], [1], {timezone: 'Asia/Beirut'})");
    assert_eq!(times(&s), ["2024-03-30T22:00Z"]);
}

#[test]
fn times_are_64_bit_nanoseconds() {
    let s = made(&format!(
        "ts.create([{}, {}], [1, 2], {{unit: 'ns'}})",
        i64::MIN + 1,
        i64::MAX
    ));
    assert_eq!(s.times().collect::<Vec<_>>(), [i64::MIN + 1, i64::MAX]);
    made("ts.create([datetime('2262-04-11T23:47:16.854775807Z')], [1])");
    let outside = "is outside the times of a series (years 1677 to 2262)";
    for time in [
        "datetime('2262-04-11T23:47:16.854775808Z')",
        "date('1677-09-21')",
        "localdatetime('9999-01-01T00:00')",
        "9223372037",
        "-9223372036854775807",
    ] {
        fails(
            &format!("ts.create([0, {time}], [1, 2], {{unit: 's'}})"),
            &format!("RuntimeError: ts.create(): `times[1]` {outside}"),
        );
        fails(
            &format!(
                "ts.fromRows([{{time: {time}, v: 1}}], {{unit: 's', timezone: 'Asia/Tokyo'}})"
            ),
            &format!("RuntimeError: ts.fromRows(): `rows[0].time` {outside}"),
        );
    }
}

#[test]
fn unsorted_and_duplicate_points() {
    let call = |rule: &str| {
        format!(
            "ts.create([3, 1, 2, 1], {{a: [1, 2, 3, null], b: [5, 6, 7, 8]}}, {{unit: 's'{rule}}})"
        )
    };
    for rule in ["", ", duplicates: null", ", duplicates: 'last'"] {
        let s = made(&call(rule));
        assert_eq!(
            times(&s),
            [
                "1970-01-01T00:00:01Z",
                "1970-01-01T00:00:02Z",
                "1970-01-01T00:00:03Z"
            ]
        );
        // Kept whole: the gap in `a` is not filled from the other point.
        assert_eq!(column(&s, "a"), [None, Some(3.0), Some(1.0)]);
        assert_eq!(column(&s, "b"), [Some(8.0), Some(7.0), Some(5.0)]);
    }
    let s = made(&call(", duplicates: 'first'"));
    assert_eq!(column(&s, "a"), [Some(2.0), Some(3.0), Some(1.0)]);
    fails(
        &call(", duplicates: 'error'"),
        "RuntimeError: ts.create(): a series has two points at 1970-01-01T00:00:01Z",
    );
    let rows = "[{time: 1, v: 1}, {time: 1, v: 2}]";
    assert_eq!(
        column(
            &made(&format!(
                "ts.fromRows({rows}, {{unit: 's', duplicates: 'first'}})"
            )),
            "v"
        ),
        [Some(1.0)]
    );
    fails(
        &format!("ts.fromRows({rows}, {{unit: 's', duplicates: 'error'}})"),
        "RuntimeError: ts.fromRows(): a series has two points at 1970-01-01T00:00:01Z",
    );
}

#[test]
fn rows_give_columns_by_name_or_as_listed() {
    let rows = "[{time: 2, open: 1, close: 2}, {time: 1, volume: 3, close: null}]";
    let s = made(&format!("ts.fromRows({rows}, {{unit: 's'}})"));
    assert_eq!(names(&s), ["close", "open", "volume"]);
    assert_eq!(column(&s, "close"), [None, Some(2.0)]);
    assert_eq!(column(&s, "open"), [None, Some(1.0)]);
    assert_eq!(column(&s, "volume"), [Some(3.0), None]);

    // Only those listed, in that order; one that no row has is all gaps.
    let s = made(&format!(
        "ts.fromRows({rows}, {{unit: 's', columns: ['open', 'close', 'x']}})"
    ));
    assert_eq!(names(&s), ["open", "close", "x"]);
    assert_eq!(column(&s, "x"), [None, None]);
    // The others may hold anything.
    let s = made("ts.fromRows([{time: date('2024-01-02'), symbol: 'A', v: 1}], {columns: ['v']})");
    assert_eq!(names(&s), ["v"]);

    // Another time key; `time` is a column then.
    let s = made("ts.fromRows([{at: 5, time: 1.5}], {time: 'at', unit: 'ms'})");
    assert_eq!(
        (names(&s), times(&s)),
        (vec!["time"], vec!["1970-01-01T00:00:00.005Z".to_string()])
    );
}

#[test]
fn empty_input() {
    let s = made("ts.create([], [])");
    assert_eq!((names(&s), s.len()), (vec!["value"], 0));
    let s = made("ts.create([], {b: [], a: []}, {timezone: 'Europe/Prague'})");
    assert_eq!(
        (names(&s), s.len(), s.zone()),
        (vec!["a", "b"], 0, Tz::find("Europe/Prague"))
    );
    // Without rows, only `columns` tells the columns.
    let s = made("ts.fromRows([], {columns: ['close']})");
    assert_eq!((names(&s), s.len()), (vec!["close"], 0));
    is_null("ts.fromRows([])");
    is_null("ts.fromRows([], {unit: 's', columns: null})");
}

#[test]
fn null_arguments_give_null() {
    for call in [
        "ts.create(null, [1])",
        "ts.create([1], null)",
        "ts.create(null, {a: [1]}, null)",
        "ts.create(null, null)",
        "ts.fromRows(null)",
        "ts.fromRows(null, {columns: ['a']})",
    ] {
        is_null(call);
    }
    made("ts.create([date()], [1], null)");
    made("ts.fromRows([{time: date(), v: 1}], null)");
}

#[test]
fn wrong_input_is_named() {
    for (call, message) in [
        (
            "ts.create(1, [1])",
            "TypeError: ts.create(): the times must be a list, not INTEGER",
        ),
        (
            "ts.create([], 1)",
            "TypeError: ts.create(): the values must be a list of numbers or a map of such lists, not INTEGER",
        ),
        (
            "ts.create([], {a: 1})",
            "TypeError: ts.create(): column `a` must be a list of numbers, not INTEGER",
        ),
        (
            "ts.create([], {a: null})",
            "TypeError: ts.create(): column `a` must be a list of numbers, not NULL",
        ),
        (
            "ts.create([], {})",
            "RuntimeError: ts.create(): a series needs at least one column",
        ),
        (
            "ts.create([], {``: []})",
            "RuntimeError: ts.create(): a series column needs a name",
        ),
        (
            "ts.create([date()], [])",
            "RuntimeError: ts.create(): column `value` has 0 value(s) for 1 time(s)",
        ),
        (
            "ts.create([date()], {a: [1], b: [1, 2]})",
            "RuntimeError: ts.create(): column `b` has 2 value(s) for 1 time(s)",
        ),
        (
            "ts.create([date(), null], [1, 2])",
            "TypeError: ts.create(): `times[1]` must be a date-time, a date or an integer, not NULL",
        ),
        (
            "ts.create([1.5], [1], {unit: 's'})",
            "TypeError: ts.create(): `times[0]` must be a date-time, a date or an integer, not FLOAT",
        ),
        (
            "ts.create(['2024-01-02'], [1])",
            "TypeError: ts.create(): `times[0]` is a string; convert it with datetime()",
        ),
        (
            "ts.create([date(), date()], {a: [1, 'x']})",
            "TypeError: ts.create(): `a[1]` must be a number or null, not STRING",
        ),
        (
            "ts.create([date()], [true])",
            "TypeError: ts.create(): `value[0]` must be a number or null, not BOOLEAN",
        ),
        (
            "ts.fromRows({})",
            "TypeError: ts.fromRows(): the rows must be a list of maps, not MAP",
        ),
        (
            "ts.fromRows([null])",
            "TypeError: ts.fromRows(): `rows[0]` must be a map, not NULL",
        ),
        (
            "ts.fromRows([1], {columns: ['a']})",
            "TypeError: ts.fromRows(): `rows[0]` must be a map, not INTEGER",
        ),
        (
            "ts.fromRows([{time: date()}])",
            "RuntimeError: ts.fromRows(): the rows have no column, only the time key `time`",
        ),
        (
            "ts.fromRows([{time: date(), a: 1}, {a: 1}])",
            "RuntimeError: ts.fromRows(): `rows[1]` has no key `time` (option `time` names the time key)",
        ),
        (
            "ts.fromRows([{time: null, a: 1}])",
            "TypeError: ts.fromRows(): `rows[0].time` must be a date-time, a date or an integer, not NULL",
        ),
        (
            "ts.fromRows([{at: '2024', a: 1}], {time: 'at'})",
            "TypeError: ts.fromRows(): `rows[0].at` is a string; convert it with datetime()",
        ),
        (
            "ts.fromRows([{time: date(), a: [1]}])",
            "TypeError: ts.fromRows(): `rows[0].a` must be a number or null, not LIST",
        ),
    ] {
        // Some type names carry more, such as a list's elements.
        let e = made_with(&format!("RETURN {call}"), &[])
            .expect_err(call)
            .to_string();
        assert!(e.starts_with(message), "{call}: {e}");
    }
    for call in [
        "ts.create([])",
        "ts.create([], [], {}, 1)",
        "ts.fromRows()",
        "ts.fromRows([], {}, 1)",
    ] {
        let e = made_with(&format!("RETURN {call}"), &[]).expect_err(call);
        assert!(
            matches!(&e, Error::Semantic(m) if m.contains("argument(s)")),
            "{call}: {e}"
        );
    }
}

#[test]
fn wrong_options_are_named() {
    const CREATE: &str = "(options: unit, timezone, duplicates)";
    const ROWS: &str = "(options: unit, timezone, duplicates, time, columns)";
    for (options, problem) in [
        ("1", "the options must be a map, not INTEGER"),
        ("{units: 's'}", "unknown option `units`"),
        (
            "{unit: 'min'}",
            "option `unit` must be one of 's', 'ms', 'us', 'ns', not 'min'",
        ),
        (
            "{unit: 1}",
            "option `unit` must be one of 's', 'ms', 'us', 'ns', not INTEGER",
        ),
        (
            "{duplicates: 'sum'}",
            "option `duplicates` must be one of 'last', 'first', 'error', not 'sum'",
        ),
        (
            "{timezone: 'Mars/Base'}",
            "option `timezone` must be a named time zone such as 'Europe/Prague', not 'Mars/Base'",
        ),
        (
            "{timezone: '+02:00'}",
            "option `timezone` must be a named time zone such as 'Europe/Prague', not '+02:00'",
        ),
        (
            "{timezone: 2}",
            "option `timezone` must be a named time zone such as 'Europe/Prague', not INTEGER",
        ),
    ] {
        // Also with nothing to read.
        for (call, name, allowed) in [
            ("ts.create(null, null", "ts.create", CREATE),
            ("ts.create([], []", "ts.create", CREATE),
            ("ts.fromRows(null", "ts.fromRows", ROWS),
        ] {
            let e = made_with(&format!("RETURN {call}, {options})"), &[])
                .expect_err(options)
                .to_string();
            assert!(
                e.ends_with(&format!("{name}(): {problem} {allowed}")),
                "{options}: {e}"
            );
        }
    }
    fails(
        "ts.create([], [], {columns: ['a']})",
        &format!("SemanticError: ts.create(): unknown option `columns` {CREATE}"),
    );
    for (options, message) in [
        (
            "{time: 1}",
            format!("TypeError: ts.fromRows(): option `time` must be a string, not INTEGER {ROWS}"),
        ),
        (
            "{columns: 'a'}",
            format!(
                "SemanticError: ts.fromRows(): option `columns` must be a list of strings, not 'a' {ROWS}"
            ),
        ),
        (
            "{columns: ['a', 1]}",
            format!(
                "TypeError: ts.fromRows(): option `columns` must be a list of strings, not one with INTEGER {ROWS}"
            ),
        ),
        (
            "{columns: ['a', 'time']}",
            "RuntimeError: ts.fromRows(): option `columns` has the time key `time`".to_string(),
        ),
        (
            "{columns: []}",
            "RuntimeError: ts.fromRows(): a series needs at least one column".to_string(),
        ),
        (
            "{columns: ['a', 'a']}",
            "RuntimeError: ts.fromRows(): a series cannot have two columns `a`".to_string(),
        ),
    ] {
        fails(&format!("ts.fromRows([], {options})"), &message);
    }
}

/// A misspelt name fails before the query runs, also when no row would reach it.
#[test]
fn unknown_members_of_the_namespaces() {
    for name in ["ts.nope", "ts.from_rows"] {
        match Database::in_memory().execute(&format!("MATCH (n) RETURN {name}(n.p)")) {
            Err(Error::Semantic(m)) => assert_eq!(m, format!("unknown function '{name}'")),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn from_parameters() {
    let at = |s: i128| Value::Temporal(Temporal::from_epoch_nanos(s * 1_000_000_000).unwrap());
    let params = [
        ("times", Value::list(vec![at(60), at(0)])),
        (
            "values",
            Value::list(vec![Value::Int(2), Value::Float(1.5)]),
        ),
        (
            "options",
            Value::map([("timezone".to_string(), Value::from("Europe/Prague"))].into()),
        ),
    ];
    let expected = made("ts.create([0, 60], [1.5, 2], {unit: 's', timezone: 'Europe/Prague'})");
    assert_eq!(
        made_with("RETURN ts.create($times, $values, $options)", &params).unwrap(),
        Some(expected)
    );

    let row = |s, v| Value::map([("time".to_string(), at(s)), ("v".to_string(), v)].into());
    let rows = [(
        "rows",
        Value::list(vec![row(0, Value::Int(1)), row(60, Value::Null)]),
    )];
    let s = made_with("RETURN ts.fromRows($rows)", &rows)
        .unwrap()
        .unwrap();
    assert_eq!(column(&s, "v"), [Some(1.0), None]);
}

/// A series per group of nodes, stored on another node and read back.
#[test]
fn from_collected_nodes_to_a_property() {
    let db = Database::in_memory();
    let run = |q: &str| {
        db.execute(q)
            .unwrap_or_else(|e| panic!("`{q}` failed: {e}"))
            .rows
    };
    run("UNWIND range(0, 2999) AS i \
         CREATE (:Bar {symbol: ['A', 'B'][i % 2], at: datetime({epochSeconds: 60 * (2999 - i)}), close: i})");
    run(
        "MATCH (b:Bar) WITH b.symbol AS symbol, collect({time: b.at, close: b.close}) AS rows \
         CREATE (:Stock {symbol: symbol, prices: ts.fromRows(rows)})",
    );
    let rows = run("MATCH (s:Stock) RETURN s.prices, valueType(s.prices) ORDER BY s.symbol");
    assert_eq!(rows.len(), 2);
    for (row, (time, close)) in rows.iter().zip([(60, 2998.0), (0, 2999.0)]) {
        let s = row[0].as_series().unwrap();
        assert_eq!((names(s), s.len()), (vec!["close"], 1500));
        assert_eq!(
            (s.first_time(), s.values(0).next()),
            (Some(time * 1_000_000_000), Some(close))
        );
        assert_eq!(row[1].as_str(), Some("SERIES NOT NULL"));
    }
    // An optional match without a bar collects a map without a time.
    let q = "OPTIONAL MATCH (b:None) WITH collect({time: b.at, close: b.close}) AS rows RETURN ts.fromRows(rows)";
    assert!(matches!(db.execute(q), Err(Error::Type(m)) if m.contains("`rows[0].time`")));
}

/// Every `cypher` block of the section in docs/Cypher.md gives the `json` block after it, as
/// a value or as text.
#[test]
fn documented_examples() {
    let doc = include_str!("../../../docs/Cypher.md").replace("\r\n", "\n");
    let section = doc
        .split("\n## Creating time series\n")
        .nth(1)
        .expect("the section")
        .split("\n## ")
        .next()
        .unwrap();
    let blocks = section.split("```").skip(1).step_by(2);
    let blocks: Vec<&str> = blocks.filter(|b| !b.starts_with("text\n")).collect();
    let (pairs, rest) = blocks.as_chunks::<2>();
    assert!(pairs.len() >= 3 && rest.is_empty(), "{blocks:?}");
    for [query, expected] in pairs {
        let (query, expected) = (
            query.strip_prefix("cypher\n").unwrap(),
            expected.strip_prefix("json\n").unwrap(),
        );
        let result = Database::in_memory()
            .execute(query)
            .unwrap_or_else(|e| panic!("{query}: {e}"));
        let mut row = String::new();
        json::write_row(&mut row, &result.rows[0]);
        let compact: String = expected.split_whitespace().collect();
        match result.rows[0][0].as_str() {
            Some(text) => assert_eq!(text, compact, "{query}"),
            None => assert_eq!(row, format!("[{compact}]"), "{query}"),
        }
    }
}
