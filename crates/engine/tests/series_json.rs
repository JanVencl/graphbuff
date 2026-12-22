//! `ts.fromJson` and `ts.toJson`: series from and to JSON text.

use std::collections::BTreeMap;
use std::sync::Arc;

use graphbuff::{Database, Error, ResultValue, Series, SeriesBuilder, Temporal, Tz, Value, json};

fn eval(expression: &str, params: &[(&str, Value)]) -> graphbuff::Result<ResultValue> {
    let params: BTreeMap<String, Value> = params
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let query = format!("RETURN {expression}");
    let result = Database::in_memory().execute_with_params(&query, &params)?;
    Ok(result.rows[0][0].clone())
}

fn read(text: &str, options: &str) -> graphbuff::Result<Option<Arc<Series>>> {
    let v = eval(
        &format!("ts.fromJson($text, {options})"),
        &[("text", Value::from(text))],
    )?;
    Ok(match &v {
        ResultValue::Null => None,
        v => Some(v.as_series().expect("a series").clone()),
    })
}

/// The series read from `text` with the options map `options`.
#[track_caller]
fn made(text: &str, options: &str) -> Arc<Series> {
    read(text, options)
        .unwrap_or_else(|e| panic!("{text} {options}: {e}"))
        .unwrap_or_else(|| panic!("{text} {options} is null"))
}

#[track_caller]
fn fails(text: &str, options: &str, message: &str) {
    let e = read(text, options).expect_err(text).to_string();
    let e = e
        .split_once("ts.fromJson(): ")
        .unwrap_or_else(|| panic!("{e}"))
        .1;
    assert_eq!(e, message, "{text} {options}");
}

/// `series` as text by `ts.toJson`.
#[track_caller]
fn written(series: &Arc<Series>, options: &str) -> String {
    let v = eval(
        &format!("ts.toJson($s, {options})"),
        &[("s", Value::Series(series.clone()))],
    )
    .unwrap();
    v.as_str().expect("a string").to_string()
}

fn names(s: &Series) -> Vec<&str> {
    s.names().iter().map(|n| &**n).collect()
}

fn times(s: &Series) -> Vec<String> {
    s.times()
        .map(|t| Temporal::from_epoch_nanos(t.into()).unwrap().to_string())
        .collect()
}

fn column(s: &Series, name: &str) -> Vec<Option<f64>> {
    s.values(s.column_index(name).expect(name))
        .map(|v| (!v.is_nan()).then_some(v))
        .collect()
}

const MS: &str = "{time: 't', unit: 'ms'}";

#[test]
fn a_list_of_objects() {
    let text =
        r#" [{"t": 1704186060000, "o": 1, "c": 2.5}, {"c": null, "v": 7, "t": 1704186000000}] "#;
    let s = made(text, MS);
    assert_eq!(names(&s), ["c", "o", "v"]);
    assert_eq!(times(&s), ["2024-01-02T09:00Z", "2024-01-02T09:01Z"]);
    assert_eq!(column(&s, "c"), [None, Some(2.5)]);
    assert_eq!(column(&s, "o"), [None, Some(1.0)]);
    assert_eq!(column(&s, "v"), [Some(7.0), None]);
    // Only the columns listed are looked at, in that order.
    let text = r#"[{"t": 1, "s": "ACME", "o": 1, "c": 2, "x": [{"t": []}]}]"#;
    let s = made(text, "{time: 't', unit: 's', columns: ['o', 'none', 'c']}");
    assert_eq!(names(&s), ["o", "none", "c"]);
    assert_eq!(column(&s, "none"), [None]);
    // Of a key that comes twice, the last counts; keys may have escapes.
    let s = made(
        r#"[{"time": 5, "\u0061": 1, "a": 2, "time": 6}, {"time": 7, "\"": 3}]"#,
        "{unit: 's'}",
    );
    assert_eq!(
        (names(&s), s.first_time()),
        (vec!["\"", "a"], Some(6_000_000_000))
    );
    assert_eq!(column(&s, "a"), [Some(2.0), None]);
}

/// The same as `ts.fromRows` of the same rows.
#[test]
fn objects_are_read_as_rows() {
    let rows = r#"[{"time": 3, "b": 1, "a": 2}, {"time": 1, "c": 0.1}, {"time": 3, "a": 9}]"#;
    for options in [
        "{unit: 's'}",
        "{unit: 'ms', duplicates: 'first', timezone: 'Asia/Tokyo'}",
        "{unit: 'ns', columns: ['b', 'z']}",
    ] {
        let rows = [("rows", json::to_value(json::parse(rows).unwrap()))];
        let expected = eval(&format!("ts.fromRows($rows, {options})"), &rows).unwrap();
        let text = r#"[{"time": 3, "b": 1, "a": 2}, {"time": 1, "c": 0.1}, {"time": 3, "a": 9}]"#;
        assert_eq!(
            Some(&made(text, options)),
            expected.as_series(),
            "{options}"
        );
    }
}

#[test]
fn a_list_of_arrays() {
    let s = made("[[2, 1.5], [1, null], [3]]", "{unit: 's'}");
    assert_eq!(names(&s), ["value"]);
    assert_eq!(column(&s, "value"), [None, Some(1.5), None]);

    // `columns` names the values after the time; more are passed over.
    let candles = r#"[[1704186000000, "101.5", "102", "99", "100.25", "7", 1704186059999, "x"]]"#;
    let s = made(
        candles,
        "{unit: 'ms', columns: ['open', 'high', 'low', 'close', 'volume']}",
    );
    assert_eq!(names(&s), ["open", "high", "low", "close", "volume"]);
    assert_eq!(column(&s, "close"), [Some(100.25)]);
    // Null passes over an element, and the time key says where the time is.
    let s = made(
        r#"[["ACME", 5, 1], ["ACME", 6, 2]]"#,
        "{unit: 's', columns: [null, 'close', 'time']}",
    );
    assert_eq!(
        (names(&s), column(&s, "close")),
        (vec!["close"], vec![Some(5.0), Some(6.0)])
    );
    let s = made(
        "[[5, 1]]",
        "{unit: 's', time: 'at', columns: ['time', 'at']}",
    );
    assert_eq!(
        (names(&s), s.first_time()),
        (vec!["time"], Some(1_000_000_000))
    );

    fails(
        "[[1, 2], [2, 3, 4]]",
        "{unit: 's'}",
        "`[1]` has more than a time and a value: option `columns` must name the values",
    );
    fails("[[1, 2], []]", "{unit: 's'}", "`[1]` has no time");
    fails(
        "[[1]]",
        "{unit: 's', columns: ['a', 'time']}",
        "`[0]` has no time",
    );
    fails(
        "[[1]]",
        "{unit: 's', columns: ['time', 'time']}",
        "option `columns` has the time key `time` twice",
    );
    fails(
        "[[1]]",
        "{unit: 's', columns: [null]}",
        "a series needs at least one column",
    );
    fails(
        "[[1]]",
        "{unit: 's', columns: ['a', 'a']}",
        "a series cannot have two columns `a`",
    );
}

#[test]
fn an_object_of_lists() {
    let s = made(
        r#"{"c": [1, null], "t": [2, 1], "a": ["3", 4]}"#,
        "{time: 't', unit: 's'}",
    );
    assert_eq!(names(&s), ["a", "c"]);
    assert_eq!(column(&s, "a"), [Some(4.0), Some(3.0)]);
    let text = r#"{"c": [1, 2], "s": "ok", "t": [1, 2], "x": [1]}"#;
    let s = made(text, "{time: 't', unit: 's', columns: ['c', 'none']}");
    assert_eq!(column(&s, "none"), [None, None]);

    fails(
        text,
        "{time: 't', unit: 's'}",
        "`s` must be an array, not a string",
    );
    fails(
        text,
        "{time: 't', unit: 's', columns: ['x']}",
        "column `x` has 1 value(s) for 2 time(s)",
    );
    fails(
        r#"{"time": [1], "a": []}"#,
        "{unit: 's', columns: ['a']}",
        "column `a` has 0 value(s) for 1 time(s)",
    );
    fails(
        r#"{"a": [1]}"#,
        "{}",
        "the object has no key `time` (option `time` names the time key)",
    );
    fails(
        r#"{"time": 1, "a": 1}"#,
        "{}",
        "`time` must be an array, not a number",
    );
    fails(
        r#"{"time": [1, 2]}"#,
        "{unit: 's'}",
        "a series needs at least one column",
    );
    fails(
        r#"{"time": [1, 2], "a": [1, true]}"#,
        "{unit: 's'}",
        "`a[1]` must be a number or null, not a boolean",
    );
    fails(
        r#"{"time": [1, null]}"#,
        "{unit: 's'}",
        "`time[1]` must be a time (a number or a string), not null",
    );
}

fn sample(zone: Option<&str>) -> Arc<Series> {
    let mut b = SeriesBuilder::new(["open", "a \"b\"\n", "time"])
        .unwrap()
        .zone(zone.and_then(Tz::find));
    let specials = [
        f64::NAN,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        5e-324,
        f64::MAX,
        0.1 + 0.2,
        1e21,
        123456789.12345679,
    ];
    for (i, v) in specials.into_iter().enumerate() {
        b.push(i as i64 * 1_000_000_007 - 5, &[v, -v, i as f64])
            .unwrap();
    }
    b.push(i64::MAX, &[1.0, 2.0, 3.0]).unwrap();
    b.push(i64::MIN + 1, &[1.0, 2.0, 3.0]).unwrap();
    Arc::new(b.finish().unwrap())
}

#[track_caller]
fn same_bits(a: &Series, b: &Series) {
    assert_eq!(a, b);
    let bits = |s: &Series| -> Vec<u64> {
        s.points()
            .flat_map(|p| p.values())
            .map(|v| if v.is_nan() { 0 } else { v.to_bits() })
            .collect()
    };
    assert_eq!(bits(a), bits(b));
}

#[test]
fn series_come_back_bit_for_bit() {
    let empty = Arc::new(
        SeriesBuilder::new(["b", "a"])
            .unwrap()
            .zone(Tz::find("UTC"))
            .finish()
            .unwrap(),
    );
    for s in [sample(None), sample(Some("Europe/Prague")), empty] {
        for unit in ["{}", "{unit: 'ns'}", "null", "{unit: null, shape: null}"] {
            let text = written(&s, unit);
            json::parse(&text).expect("valid JSON");
            same_bits(&made(&text, "null"), &s);
        }
        let zone = s
            .zone()
            .map_or("null".to_string(), |z| format!("'{}'", z.name()));
        for unit in ["null", "'ns'"] {
            let text = written(&s, &format!("{{shape: 'rows', unit: {unit}, time: 't'}}"));
            json::parse(&text).expect("valid JSON");
            let columns: Vec<String> = s
                .names()
                .iter()
                .map(|n| format!("'{}'", n.replace('\n', "\\n")))
                .collect();
            let columns = columns.join(", ");
            let options =
                format!("{{time: 't', unit: {unit}, timezone: {zone}, columns: [{columns}]}}");
            same_bits(&made(&text, &options), &s);
        }
    }
}

#[test]
fn the_engines_form() {
    // As results are written in JSON, members in any order.
    let s = sample(Some("Europe/Prague"));
    let mut row = String::new();
    json::write_row(&mut row, &[ResultValue::Series(s.clone())]);
    assert_eq!(row, format!("[{}]", written(&s, "{}")));
    let text = r#"{"columns": {"b": [1, 2], "a": [3, 4]}, "unit": "ms", "times": [2, 1], "zone": "asia/tokyo", "more": {}, "$type": "series"}"#;
    let s = made(text, "{}");
    assert_eq!(
        (names(&s), s.zone()),
        (vec!["b", "a"], Tz::find("Asia/Tokyo"))
    );
    assert_eq!(s.times().collect::<Vec<_>>(), [1_000_000, 2_000_000]);
    // The option `timezone` wins, the unit of the text stays.
    let s = made(
        text,
        "{timezone: 'Europe/Prague', unit: 's', columns: ['a', 'x']}",
    );
    assert_eq!(
        (names(&s), s.zone()),
        (vec!["a", "x"], Tz::find("Europe/Prague"))
    );
    assert_eq!(s.first_time(), Some(1_000_000));

    let series = |rest: &str| format!(r#"{{"$type": "series", {rest}}}"#);
    fails(
        &series(r#""times": []"#),
        "{}",
        "a value of `$type` 'series' needs `times` and `columns`",
    );
    fails(
        &series(r#""times": [], "columns": ["a"]"#),
        "{}",
        "`columns` must be an object, not an array",
    );
    fails(
        &series(r#""times": [], "columns": {}"#),
        "{}",
        "a series needs at least one column",
    );
    fails(
        &series(r#""times": ["2024"], "columns": {"a": ["x"]}"#),
        "{}",
        "`columns.a[0]` must be a number or null, not 'x' (option `columns` picks the columns)",
    );
    fails(
        &series(r#""times": ["2024"], "columns": {"a": []}"#),
        "{}",
        "column `a` has 0 value(s) for 1 time(s)",
    );
    fails(
        &series(r#""times": ["x"], "columns": {"a": [1]}"#),
        "{}",
        "`times[0]` is not an ISO 8601 date or date-time: 'x'",
    );
    fails(
        &series(r#""zone": "Mars/Base""#),
        "{}",
        "unknown time zone 'Mars/Base'",
    );
    fails(&series(r#""unit": "min""#), "{}", "unknown `unit` 'min'");
    fails(
        r#"{"$type": "point", "x": 1}"#,
        "{}",
        "a value of `$type` 'point' is not a series",
    );
    // A column may have the name.
    let s = made(r#"{"$type": [1], "time": [1]}"#, "{unit: 's'}");
    assert_eq!(names(&s), ["$type"]);
}

#[test]
fn times_are_numbers_or_iso_8601() {
    let time = |t: &str, options: &str| times(&made(&format!("[[{t}, 1]]"), options)).remove(0);
    for (t, unit, expected) in [
        ("1704186000", "s", "2024-01-02T09:00Z"),
        // A fraction counts as written, not as the float it is.
        ("1704186000.123", "s", "2024-01-02T09:00:00.123Z"),
        ("1704186000.123456", "s", "2024-01-02T09:00:00.123456Z"),
        ("1.704186e9", "s", "2024-01-02T09:00Z"),
        ("1704186000000.5", "ms", "2024-01-02T09:00:00.000500Z"),
        ("-0.25", "ms", "1969-12-31T23:59:59.999750Z"),
        ("0.5", "ns", "1970-01-01T00:00:00.000000001Z"),
        // Strings of digits are numbers too, with every digit.
        ("\"1704186000000\"", "ms", "2024-01-02T09:00Z"),
        (
            "\"1704186000.123456789\"",
            "s",
            "2024-01-02T09:00:00.123456789Z",
        ),
        ("\"20240102\"", "s", "1970-08-23T06:15:02Z"),
    ] {
        assert_eq!(time(t, &format!("{{unit: '{unit}'}}")), expected, "{t}");
    }
    for (t, utc, prague) in [
        (
            "2024-01-02T09:00:00Z",
            "2024-01-02T09:00Z",
            "2024-01-02T09:00Z",
        ),
        (
            "2024-01-02T09:00:00.25-05:00",
            "2024-01-02T14:00:00.250Z",
            "2024-01-02T14:00:00.250Z",
        ),
        (
            "2024-01-02T09:00[Asia/Tokyo]",
            "2024-01-02T00:00Z",
            "2024-01-02T00:00Z",
        ),
        // Without an offset: local.
        ("2024-01-02T09:00", "2024-01-02T09:00Z", "2024-01-02T08:00Z"),
        ("2024-01-02", "2024-01-02T00:00Z", "2024-01-01T23:00Z"),
        ("20240102", "2024-01-02T00:00Z", "2024-01-01T23:00Z"),
        ("2024-03-31T02:30", "2024-03-31T02:30Z", "2024-03-31T01:30Z"),
        ("2024-10-27T02:30", "2024-10-27T02:30Z", "2024-10-27T00:30Z"),
    ] {
        assert_eq!(time(&format!("\"{t}\""), "{}"), utc, "{t}");
        assert_eq!(
            time(&format!("\"{t}\""), "{timezone: 'Europe/Prague'}"),
            prague,
            "{t}"
        );
    }
    // ISO strings do not mind the unit.
    assert_eq!(time("\"2024-01-02\"", "{unit: 'ms'}"), "2024-01-02T00:00Z");

    for t in ["1704186000", "1704186000.5"] {
        fails(
            &format!("[[{t}, 1]]"),
            "{}",
            "`[0][0]` is a number: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
        );
    }
    for t in [
        "9223372037",
        "-9223372037.5",
        "1e300",
        "18446744073709551615",
        "\"99999999999999999999999999\"",
    ] {
        fails(
            &format!("[[{t}, 1]]"),
            "{unit: 's'}",
            "`[0][0]` is outside the times of a series (years 1677 to 2262)",
        );
    }
    fails(
        "[[\"2300-01-01\", 1]]",
        "{}",
        "`[0][0]` is outside the times of a series (years 1677 to 2262)",
    );
    fails(
        "[[\"yesterday\", 1]]",
        "{}",
        "`[0][0]` is not an ISO 8601 date or date-time: 'yesterday'",
    );
    let long = "é".repeat(50);
    fails(
        &format!("[[\"{long}\", 1]]"),
        "{}",
        &format!(
            "`[0][0]` is not an ISO 8601 date or date-time: '{}…'",
            "é".repeat(40)
        ),
    );
    fails(
        "[[true, 1]]",
        "{}",
        "`[0][0]` must be a time (a number or a string), not a boolean",
    );
}

#[test]
fn wrong_content_is_named() {
    let row = |rest: &str| format!(r#"[{{"time": 1, "a": 1}}, {rest}]"#);
    for (rest, message) in [
        (
            r#"{"time": 2, "a": "ACME"}"#,
            "`[1].a` must be a number or null, not 'ACME' (option `columns` picks the columns)",
        ),
        (
            r#"{"time": 2, "a": ""}"#,
            "`[1].a` must be a number or null, not '' (option `columns` picks the columns)",
        ),
        (
            r#"{"time": 2, "a": true}"#,
            "`[1].a` must be a number or null, not a boolean",
        ),
        (
            r#"{"time": 2, "a": [1]}"#,
            "`[1].a` must be a number or null, not an array",
        ),
        (
            r#"{"time": 2, "a": {}}"#,
            "`[1].a` must be a number or null, not an object",
        ),
        (
            r#"{"time": null, "a": 1}"#,
            "`[1].time` must be a time (a number or a string), not null",
        ),
        (
            r#"{"a": 1}"#,
            "`[1]` has no key `time` (option `time` names the time key)",
        ),
        (
            "[1, 2]",
            "`[1]` must be an object, as the first, not an array",
        ),
        ("null", "`[1]` must be an object, as the first, not null"),
    ] {
        fails(&row(rest), "{unit: 's'}", message);
    }
    fails(
        "[[1, 2], {}]",
        "{unit: 's'}",
        "`[1]` must be an array, as the first, not an object",
    );
    fails(
        "[1, 2]",
        "{}",
        "`[0]` must be an object or an array, not a number",
    );
    fails(
        "\"x\"",
        "{}",
        "the JSON must be an array or an object, not a string",
    );
    fails(
        r#"[{"time": 1}]"#,
        "{unit: 's'}",
        "the objects have no column, only the time key `time`",
    );
    fails(
        r#"[{"time": 1}]"#,
        "{unit: 's', columns: ['time']}",
        "option `columns` has the time key `time`",
    );
    fails(
        r#"[{"time": 1}]"#,
        "{unit: 's', columns: [null]}",
        "option `columns` has a null, which only passes over elements of arrays",
    );
    fails(
        "[[1, 1], [1, 2]]",
        "{unit: 's', duplicates: 'error'}",
        "a series has two points at 1970-01-01T00:00:01Z",
    );
    assert!(
        matches!(eval("ts.fromJson([1])", &[]), Err(Error::Type(m)) if m.starts_with("ts.fromJson(): the text must be a string, not"))
    );
    assert!(
        matches!(eval("ts.fromJson('[]', {unit: 1})", &[]), Err(Error::Type(m)) if m.contains("(options: unit, timezone, duplicates, time, columns)"))
    );
}

#[test]
fn bad_json_is_located() {
    fails(
        "",
        "{}",
        "invalid JSON at byte 0: EOF while parsing a value",
    );
    fails(
        "[{\"time\": 1,\n \"a\": 1,}]",
        "{unit: 's'}",
        "invalid JSON at byte 21: trailing comma",
    );
    for text in [
        "[[1, 2]] x",
        "[[1, 2]",
        "[[1, 2] [",
        "[[1, 1e400]]",
        "{\"$type\": \"series\"",
        "[[1, NaN]]",
    ] {
        let e = read(text, "{unit: 's'}").expect_err(text).to_string();
        assert!(
            e.starts_with("RuntimeError: ts.fromJson(): invalid JSON at byte "),
            "{text}: {e}"
        );
    }
    // Deep nesting, also where the values are not wanted.
    let deep = "[".repeat(100_000);
    for text in [
        deep.clone(),
        format!(r#"[{{"time": 1, "x": {deep}"#),
        format!(r#"[[1, 1, {deep}"#),
        format!(r#"{{"$type": "series", "x": {deep}"#),
        format!(r#"{{"$type": {deep}"#),
    ] {
        let e = read(&text, "{unit: 's', columns: ['a']}")
            .expect_err("too deep")
            .to_string();
        assert!(
            e.contains("recursion limit exceeded") || e.contains("must be"),
            "{e}"
        );
    }
    let nested = "[".repeat(100) + &"]".repeat(100);
    made(
        &format!(r#"[{{"time": 1, "a": 1, "x": {nested}}}]"#),
        "{unit: 's', columns: ['a']}",
    );
}

#[test]
fn null_and_empty_input() {
    assert_eq!(eval("ts.fromJson(null)", &[]).unwrap(), ResultValue::Null);
    assert_eq!(
        eval("ts.fromJson(null, {columns: ['a']})", &[]).unwrap(),
        ResultValue::Null
    );
    assert_eq!(eval("ts.toJson(null)", &[]).unwrap(), ResultValue::Null);
    assert_eq!(read("null", "{}").unwrap(), None);
    // As ts.fromRows([]).
    assert_eq!(read(" [ ] ", "{}").unwrap(), None);
    let s = made("[]", "{columns: ['b', 'a'], timezone: 'Asia/Tokyo'}");
    assert_eq!(
        (names(&s), s.len(), s.zone()),
        (vec!["b", "a"], 0, Tz::find("Asia/Tokyo"))
    );
    // The names that arrays would give.
    assert_eq!(names(&made("[]", "{columns: [null, 'time', 'a']}")), ["a"]);
    let s = made(r#"{"time": [], "a": []}"#, "{}");
    assert_eq!((names(&s), s.len()), (vec!["a"], 0));
    assert_eq!(written(&s, "{shape: 'rows'}"), "[]");
}

#[test]
fn to_json_options() {
    let s = made(
        "[[1704186000, 1.5], [1704186060, null]]",
        "{unit: 's', timezone: 'Europe/Prague'}",
    );
    assert_eq!(
        written(&s, "{shape: 'series'}"),
        r#"{"$type":"series","zone":"Europe/Prague","times":["2024-01-02T09:00Z","2024-01-02T09:01Z"],"columns":{"value":[1.5,null]}}"#
    );
    assert_eq!(
        written(&s, "{unit: 's'}"),
        r#"{"$type":"series","zone":"Europe/Prague","unit":"s","times":[1704186000,1704186060],"columns":{"value":[1.5,null]}}"#
    );
    assert_eq!(
        written(&s, "{shape: 'rows'}"),
        r#"[{"time":"2024-01-02T09:00Z","value":1.5},{"time":"2024-01-02T09:01Z","value":null}]"#
    );
    assert_eq!(
        written(&s, "{shape: 'rows', unit: 'ms', time: 't'}"),
        r#"[{"t":1704186000000,"value":1.5},{"t":1704186060000,"value":null}]"#
    );
    let fails = |call: &str, message: &str| {
        let e = eval(call, &[("s", Value::Series(sample(None)))])
            .expect_err(call)
            .to_string();
        assert!(e.contains(message), "{call}: {e}");
    };
    fails(
        "ts.toJson($s, {unit: 's'})",
        "RuntimeError: ts.toJson(): the time 1677-09-21T00:12:43.145224193Z is not a whole number of 's'",
    );
    fails(
        "ts.toJson($s, {shape: 'rows'})",
        "RuntimeError: ts.toJson(): the series has a column `time`: option `time` must give the times another key",
    );
    fails(
        "ts.toJson($s, {shape: 'csv'})",
        "ts.toJson(): option `shape` must be one of 'series', 'rows', not 'csv' (options: shape, unit, time)",
    );
    fails(
        "ts.toJson($s, {time: 1})",
        "ts.toJson(): option `time` must be a string, not INTEGER (options: shape, unit, time)",
    );
    fails(
        "ts.toJson($s, {columns: []})",
        "ts.toJson(): unknown option `columns` (options: shape, unit, time)",
    );
    fails(
        "ts.toJson('x')",
        "TypeError: ts.toJson(): the series must be a SERIES, not STRING",
    );
}

/// Existing properties with JSON text become series.
#[test]
fn stored_text_becomes_a_series() {
    let db = Database::in_memory();
    let run = |q: &str| {
        db.execute(q)
            .unwrap_or_else(|e| panic!("`{q}` failed: {e}"))
            .rows
    };
    run(
        r#"CREATE (:Stock {id: 1, pricesJson: '[{"t":1704186000000,"c":101.5},{"t":1704186060000,"c":102}]'}),
        (:Stock {id: 2, pricesJson: '[]'}), (:Stock {id: 3})"#,
    );
    run(
        "MATCH (s:Stock) SET s.prices = ts.fromJson(s.pricesJson, {time: 't', unit: 'ms'}) REMOVE s.pricesJson",
    );
    let rows = run(
        "MATCH (s:Stock) RETURN s.prices, ts.toJson(s.prices, {shape: 'rows', time: 't', unit: 'ms'}) ORDER BY s.id",
    );
    assert_eq!(rows[0][0].as_series().unwrap().len(), 2);
    assert_eq!(
        rows[0][1].as_str(),
        Some(r#"[{"t":1704186000000,"c":101.5},{"t":1704186060000,"c":102.0}]"#)
    );
    assert_eq!(
        rows[1..],
        [
            [ResultValue::Null, ResultValue::Null],
            [ResultValue::Null, ResultValue::Null]
        ]
    );
}
