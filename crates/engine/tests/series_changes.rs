//! Changes between the points of a time series, and totals so far.

use graphbuff::{Database, ResultValue, json};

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

/// `call`, with a series of `values` for `_`, gives the values `expected`.
#[track_caller]
fn values(call: &str, values: &str, expected: &str) {
    let s = format!("ts.create(range(1, size({values})), {values}, {{unit: 's'}})");
    gives(&format!("ts.values({})", call.replace('_', &s)), expected);
}

#[track_caller]
fn fails(expression: &str, message: &str) {
    let e = eval(expression).expect_err(expression);
    assert_eq!(e.to_string(), message, "{expression}");
}

#[test]
fn changes() {
    values("ts.diff(_)", "[1, 3, 2, 2]", "[null,2.0,-1.0,0.0]");
    values("ts.diff(_, 2)", "[1, 3, 2, 2]", "[null,null,1.0,-1.0]");
    values("ts.diff(_, 4)", "[1, 3, 2, 2]", "[null,null,null,null]");
    values("ts.diff(_, 9223372036854775807)", "[1, 3]", "[null,null]");
    // Fractions, not percent.
    values("ts.pctChange(_)", "[4, 5, 2.5]", "[null,0.25,-0.5]");
    values("ts.pctChange(_, 2)", "[4, 5, 6]", "[null,null,0.5]");
    values("ts.logReturn(_)", "[1, exp(1), exp(1)]", "[null,1.0,0.0]");
    values("ts.logReturn(_, 2)", "[2, 5, 2]", "[null,null,0.0]");
    // Only what is computed from a gap is one.
    values(
        "ts.diff(_)",
        "[null, 1, 2, null, 4, 5, null]",
        "[null,null,1.0,null,null,1.0,null]",
    );
    values(
        "ts.diff(_, 2)",
        "[1, 2, null, 4, 5]",
        "[null,null,null,2.0,null]",
    );
}

#[test]
fn what_cannot_be_divided_or_has_no_logarithm_is_a_gap() {
    values("ts.diff(_)", "[0, 5, 0]", "[null,5.0,-5.0]");
    values(
        "ts.pctChange(_)",
        "[0, 5, 0, 0, -0.0, 1]",
        "[null,null,-1.0,null,null,null]",
    );
    values(
        "ts.logReturn(_)",
        "[0, 5, 0, 0, -0.0, 1]",
        "[null,null,null,null,null,null]",
    );
    values("ts.logReturn(_)", "[1, -1, 1]", "[null,null,null]");
    // Between two negative values there is a ratio; the change is relative to the first.
    values("ts.logReturn(_)", "[-2, -2]", "[null,0.0]");
    values("ts.pctChange(_)", "[-2, -1, 1]", "[null,-0.5,-2.0]");
}

#[test]
fn totals() {
    let v = "[null, 2, 1, null, 3, null]";
    values("ts.cumSum(_)", v, "[null,2.0,3.0,null,6.0,null]");
    values("ts.cumProd(_)", v, "[null,2.0,2.0,null,6.0,null]");
    values("ts.cumMax(_)", v, "[null,2.0,2.0,null,3.0,null]");
    values("ts.cumMin(_)", v, "[null,2.0,1.0,null,1.0,null]");
    values(
        "ts.cumSum(_)",
        "[0.1, 0.2, 0.3]",
        "[0.1,0.30000000000000004,0.6]",
    );
    // Returns add up to the change over all points.
    values("ts.cumSum(ts.diff(_))", "[5, 7, 4]", "[null,2.0,-1.0]");
}

/// Every column is worked on; times and zone stay.
#[test]
fn columns_times_and_zone() {
    let s = "ts.create([date('2024-01-02'), date('2024-01-04')], {a: [1, 2], b: [10, 5]}, {timezone: 'Europe/Prague'})";
    gives(
        &format!("ts.last(ts.diff({s}))"),
        r#"{"a":1.0,"b":-5.0,"time":"2024-01-04T00:00+01:00[Europe/Prague]"}"#,
    );
    gives(
        &format!("ts.last(ts.cumSum({s}))"),
        r#"{"a":3.0,"b":15.0,"time":"2024-01-04T00:00+01:00[Europe/Prague]"}"#,
    );
}

#[test]
fn nulls_empty_series_and_errors() {
    for name in [
        "ts.diff",
        "ts.pctChange",
        "ts.logReturn",
        "ts.cumSum",
        "ts.cumProd",
        "ts.cumMax",
        "ts.cumMin",
    ] {
        gives(&format!("{name}(null)"), "null");
        gives(&format!("{name}({EMPTY}) = {EMPTY}"), "true");
        values(&format!("{name}(_)"), "[null, null]", "[null,null]");
        fails(
            &format!("{name}(5)"),
            &format!("TypeError: {name}(): the series must be a SERIES, not INTEGER"),
        );
    }
    for name in ["ts.diff", "ts.pctChange", "ts.logReturn"] {
        gives(&format!("{name}({EMPTY}, null)"), "null");
        for n in [0, -1] {
            fails(
                &format!("{name}({EMPTY}, {n})"),
                &format!(
                    "RuntimeError: {name}(): the number of points must be above zero, not {n}"
                ),
            );
        }
        fails(
            &format!("{name}({EMPTY}, 1.0)"),
            &format!("TypeError: {name}(): the number of points must be an integer, not FLOAT"),
        );
    }
}
