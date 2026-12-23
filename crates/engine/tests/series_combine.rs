//! Functions that make one series of several: `ts.merge`.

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

fn in_zone(zone: &str) -> String {
    format!("ts.create([0], {{a: [1]}}, {{unit: 's', timezone: '{zone}'}})")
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
    let empty = "ts.create([], {a: []}, {timezone: 'Europe/Prague'})";
    let name = "ts.merge";
    let zone = |list: &str, options: &str| format!("ts.info({name}([{list}], {options})).zone");
    for list in [
        format!("{none}, {prague}"),
        format!("{prague}, {none}"),
        format!("{none}, {empty}"),
    ] {
        gives(&zone(&list, "null"), r#""Europe/Prague""#);
    }
    gives(&zone(&format!("{none}, {none}"), "null"), "null");
    let both = format!("{prague}, {berlin}");
    fails(
        &format!("{name}([{both}])"),
        &format!(
            "RuntimeError: {name}(): the series have different time zones, Europe/Prague and Europe/Berlin: option `timezone` must name the one to use"
        ),
    );
    for list in [both, prague, none] {
        let options = "{timezone: 'Asia/Tokyo'}";
        gives(&zone(&list, options), r#""Asia/Tokyo""#);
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
