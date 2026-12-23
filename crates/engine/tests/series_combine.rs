//! Functions that make one series of several: `ts.merge` and `ts.join`.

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

/// The seconds of the points of the series `expression`, and its columns, as `expected`.
#[track_caller]
fn series(expression: &str, seconds: &str, columns: &str) {
    gives(
        &format!(
            "[[t IN ts.times({expression}) | t.epochSeconds], \
             [c IN ts.columns({expression}) | [c, ts.values({expression}, c)]]]"
        ),
        &format!("[{seconds},{columns}]"),
    );
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let e = eval(expression).expect_err(expression);
    assert_eq!(e.to_string(), message, "{expression}");
}

/// A series of `columns` at `seconds`.
fn at(seconds: &str, columns: &str) -> String {
    format!("ts.create({seconds}, {columns}, {{unit: 's'}})")
}

/// A series in `zone`, with a column of that name.
fn in_zone(zone: &str) -> String {
    format!("ts.create([0], {{`{zone}`: [1]}}, {{unit: 's', timezone: '{zone}'}})")
}

#[test]
fn merges_points_and_columns() {
    let a = at("[1, 2, 4]", "{a: [1, 2, 4], b: [10, 20, 40]}");
    let b = at("[2, 3]", "{c: [200, 300], a: [7, 3]}");
    series(
        &format!("ts.merge([{a}, {b}])"),
        "[1,2,3,4]",
        r#"[["a",[1.0,7.0,3.0,4.0]],["b",[10.0,20.0,null,40.0]],["c",[null,200.0,300.0,null]]]"#,
    );
    series(
        &format!("ts.merge([{b}, {a}])"),
        "[1,2,3,4]",
        r#"[["a",[1.0,2.0,3.0,4.0]],["c",[null,200.0,300.0,null]],["b",[10.0,20.0,null,40.0]]]"#,
    );
}

#[test]
fn values_at_the_same_time() {
    // The gap of the third series never counts, and where all have one, it stays.
    let list = format!(
        "[{}, {}, {}]",
        at("[1, 2]", "[6, null]"),
        at("[1, 2]", "[1, null]"),
        at("[1, 2]", "[null, null]"),
    );
    for (rule, expected) in [
        ("'last'", "1.0"),
        ("null", "1.0"),
        ("'first'", "6.0"),
        ("'sum'", "7.0"),
        ("'avg'", "3.5"),
        ("'min'", "1.0"),
        ("'max'", "6.0"),
    ] {
        gives(
            &format!("ts.values(ts.merge({list}, {{duplicates: {rule}}}))"),
            &format!("[{expected},null]"),
        );
    }
    fails(
        &format!("ts.merge({list}, {{duplicates: 'error'}})"),
        "RuntimeError: ts.merge(): two series have a value of `value` at 1970-01-01T00:00:01Z",
    );
    // Series that fill each other's gaps do not clash.
    gives(
        &format!(
            "ts.values(ts.merge([{}, {}], {{duplicates: 'error'}}))",
            at("[1, 2]", "[6, null]"),
            at("[1, 2]", "[null, 5]")
        ),
        "[6.0,5.0]",
    );
    fails(
        &format!("ts.merge({list}, {{duplicates: 'mean'}})"),
        "SemanticError: ts.merge(): option `duplicates` must be one of 'last', 'first', 'sum', 'avg', 'min', 'max', 'error', not 'mean' (options: duplicates, timezone)",
    );
}

#[test]
fn time_zones() {
    let (prague, berlin) = (in_zone("Europe/Prague"), in_zone("Europe/Berlin"));
    let none = at("[5]", "{a: [2]}");
    let empty = "ts.create([], {b: []}, {timezone: 'Europe/Prague'})";
    for name in ["ts.merge", "ts.join"] {
        let zone = |list: &str, options: &str| format!("ts.info({name}([{list}], {options})).zone");
        for list in [
            format!("{none}, {prague}"),
            format!("{prague}, {none}"),
            format!("{none}, {empty}"),
        ] {
            gives(&zone(&list, "null"), r#""Europe/Prague""#);
        }
        gives(&zone(&none, "null"), "null");
        let both = format!("{prague}, {berlin}");
        fails(
            &format!("{name}([{both}])"),
            &format!(
                "RuntimeError: {name}(): the series have different time zones, Europe/Prague and Europe/Berlin: option `timezone` must name the one to use"
            ),
        );
        for list in [&both, &prague, &none] {
            let options = "{timezone: 'Asia/Tokyo'}";
            gives(&zone(list, options), r#""Asia/Tokyo""#);
        }
    }
}

#[test]
fn few_series() {
    let a = at("[1, 2]", "{a: [1, null]}");
    let empty = at("[]", "{e: []}");
    for (list, expected) in [
        ("null", "null"),
        ("[]", "null"),
        ("[null, null]", "null"),
        (&*format!("[{a}]"), &*a),
        (&format!("[null, {a}, null]"), &a),
        (&format!("[{empty}]"), &empty),
        (&format!("[{empty}, {empty}]"), &empty),
    ] {
        gives(
            &format!(
                "ts.toJson(ts.merge({list})) = ts.toJson({expected}) OR ({expected} IS NULL AND ts.merge({list}) IS NULL)"
            ),
            "true",
        );
    }
    // An empty series still has its columns.
    series(
        &format!("ts.merge([{empty}, {a}])"),
        "[1,2]",
        r#"[["e",[null,null]],["a",[1.0,null]]]"#,
    );
    let expected = "TypeError: ts.merge(): the series must be a list of SERIES, not";
    fails(&format!("ts.merge({a})"), &format!("{expected} SERIES"));
    fails(
        &format!("ts.merge([{a}, 1])"),
        &format!("{expected} a list with INTEGER"),
    );
}

/// After an aggregate, as series of months or of parts are put together.
#[test]
fn a_thousand_series_of_a_query() {
    let result = Database::in_memory()
        .execute(
            "UNWIND range(0, 999) AS i \
             WITH ts.create(range(i * 5, i * 5 + 9), [x IN range(0, 9) | 1], {unit: 's'}) AS s \
             WITH ts.merge(collect(s), {duplicates: 'sum'}) AS s \
             RETURN ts.info(s).points, reduce(sum = 0, v IN ts.values(s) | sum + v)",
        )
        .unwrap();
    assert_eq!(result.rows[0][0].as_int(), Some(5005));
    assert_eq!(result.rows[0][1].as_float(), Some(10_000.0));
}

/// Seconds 1 to 4, and 2, 4 and 6, with a gap in each.
fn pair() -> String {
    let a = at("[1, 2, 3, 4]", "{a: [1, 2, null, 4]}");
    let b = at("[2, 4, 6]", "{b: [20, null, 60], c: [2, 4, 6]}");
    format!("[{a}, {b}]")
}

#[test]
fn joins_columns() {
    let pair = pair();
    let outer = r#"[["a",[1.0,2.0,null,4.0,null]],["b",[null,20.0,null,null,60.0]],["c",[null,2.0,null,4.0,6.0]]]"#;
    series(&format!("ts.join({pair})"), "[1,2,3,4,6]", outer);
    series(
        &format!("ts.join({pair}, {{how: 'outer', fill: null, prefixes: null}})"),
        "[1,2,3,4,6]",
        outer,
    );
    series(
        &format!("ts.join({pair}, {{how: 'inner'}})"),
        "[2,4]",
        r#"[["a",[2.0,4.0]],["b",[20.0,null]],["c",[2.0,4.0]]]"#,
    );
    series(
        &format!("ts.join({pair}, {{how: 'left'}})"),
        "[1,2,3,4]",
        r#"[["a",[1.0,2.0,null,4.0]],["b",[null,20.0,null,null]],["c",[null,2.0,null,4.0]]]"#,
    );
    fails(
        &format!("ts.join({pair}, {{how: 'right'}})"),
        "SemanticError: ts.join(): option `how` must be one of 'outer', 'inner', 'left', not 'right' (options: how, fill, prefixes, timezone)",
    );
}

/// Gaps that were there before stay, and so do those that a gap would fill.
#[test]
fn fills_what_the_join_leaves_open() {
    let pair = pair();
    for (fill, a, b, c) in [
        (
            "'previous'",
            "[1.0,2.0,null,4.0,4.0]",
            "[null,20.0,20.0,null,60.0]",
            "[null,2.0,2.0,4.0,6.0]",
        ),
        (
            "'next'",
            "[1.0,2.0,null,4.0,null]",
            "[20.0,20.0,null,null,60.0]",
            "[2.0,2.0,4.0,4.0,6.0]",
        ),
        (
            "'linear'",
            "[1.0,2.0,null,4.0,null]",
            "[null,20.0,null,null,60.0]",
            "[null,2.0,3.0,4.0,6.0]",
        ),
        (
            "0",
            "[1.0,2.0,null,4.0,0.0]",
            "[0.0,20.0,0.0,null,60.0]",
            "[0.0,2.0,0.0,4.0,6.0]",
        ),
    ] {
        series(
            &format!("ts.join({pair}, {{fill: {fill}}})"),
            "[1,2,3,4,6]",
            &format!(r#"[["a",{a}],["b",{b}],["c",{c}]]"#),
        );
    }
    // The point before counts even if its time is not in the result, as for `ts.at`.
    let (few, many) = (
        at("[1, 10]", "{a: [1, 2]}"),
        at("[1, 5, 9]", "{b: [1, 5, 9]}"),
    );
    gives(
        &format!("ts.values(ts.join([{few}, {many}], {{how: 'left', fill: 'previous'}}), 'b')"),
        "[1.0,9.0]",
    );
    let expected = "must be 'previous', 'next', 'linear' or a number";
    let options = "(options: how, fill, prefixes, timezone)";
    fails(
        &format!("ts.join({pair}, {{fill: 'last'}})"),
        &format!("SemanticError: ts.join(): option `fill` {expected}, not 'last' {options}"),
    );
    fails(
        &format!("ts.join({pair}, {{fill: [1]}})"),
        &format!("TypeError: ts.join(): option `fill` {expected}, not LIST {options}"),
    );
}

#[test]
fn prefixes_tell_columns_apart() {
    let s = at("[1, 2]", "{close: [1, 3]}");
    let join = |options: &str| format!("ts.join([{s}, ts.diff({s})], {options})");
    series(
        &join("{prefixes: ['', 'diff_']}"),
        "[1,2]",
        r#"[["close",[1.0,3.0]],["diff_close",[null,2.0]]]"#,
    );
    let clash = |name: &str| {
        format!(
            "RuntimeError: ts.join(): two columns would be called `{name}`: option `prefixes` takes a string per series to put before its column names, such as ['', 'b_']"
        )
    };
    fails(&join("null"), &clash("close"));
    fails(&join("{prefixes: ['x_', 'x_']}"), &clash("x_close"));
    fails(
        &join("{prefixes: ['x_']}"),
        "RuntimeError: ts.join(): option `prefixes` must have one string per series, but there are 1 for 2",
    );
    fails(
        &join("{prefixes: ['x_', null]}"),
        "TypeError: ts.join(): option `prefixes` must be a list of strings, not one with NULL (options: how, fill, prefixes, timezone)",
    );
    series(
        &format!("ts.join([{s}], {{prefixes: ['x_']}})"),
        "[1,2]",
        r#"[["x_close",[1.0,3.0]]]"#,
    );
}

#[test]
fn few_series_to_join() {
    let a = at("[1, 2]", "{a: [1, null]}");
    let empty = at("[]", "{e: []}");
    for list in ["null", "[]", "[null]", &format!("[{a}, null]")] {
        gives(&format!("ts.join({list})"), "null");
    }
    gives(&format!("ts.join([{a}]) = {a}"), "true");
    let both = r#"[["a",[1.0,null]],["e",[null,null]]]"#;
    for how in ["outer", "left"] {
        series(
            &format!("ts.join([{a}, {empty}], {{how: '{how}', fill: 'previous'}})"),
            "[1,2]",
            both,
        );
    }
    let none = r#"[["e",[]],["a",[]]]"#;
    for how in ["inner", "left"] {
        series(
            &format!("ts.join([{empty}, {a}], {{how: '{how}'}})"),
            "[]",
            none,
        );
    }
    let expected = "TypeError: ts.join(): the series must be a list of SERIES, not";
    fails(
        &format!("ts.join({a}, {{}})"),
        &format!("{expected} SERIES"),
    );
}

#[test]
fn a_thousand_series_side_by_side() {
    let result = Database::in_memory()
        .execute(
            "UNWIND range(0, 999) AS i \
             WITH ts.create(range(i % 7, i % 7 + 9), [x IN range(0, 9) | i], {unit: 's'}) AS s, 's' + i + '_' AS p \
             WITH ts.join(collect(s), {prefixes: collect(p), how: 'inner'}) AS s \
             RETURN ts.info(s).points, size(ts.columns(s)), ts.last(s).s999_value",
        )
        .unwrap();
    assert_eq!(result.rows[0][0].as_int(), Some(4));
    assert_eq!(result.rows[0][1].as_int(), Some(1000));
    assert_eq!(result.rows[0][2].as_float(), Some(999.0));
}
