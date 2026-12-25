//! JSON reading (`serde_json`) and writing (RFC 8259), and the JSON form of query results
//! and errors that `graphbuff-server`'s HTTP API sends.
//!
//! * Parsing produces [`Json`]. Numbers keep whether they were written as integers, so `1`
//!   becomes a Cypher INTEGER and `1.0` a FLOAT.
//! * Writing goes straight to a `String`.

use std::collections::BTreeMap;
use std::fmt::Write;

use graphbuff_core::interrupt::{self, Check, checked};

use crate::{
    Error, NodeData, PathData, PlanDescription, Point, QueryResult, QueryStats, RelData, ResultValue, Series, Temporal,
    Value,
};

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    pub fn type_name(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "boolean",
            Json::Int(_) | Json::Float(_) => "number",
            Json::String(_) => "string",
            Json::Array(_) => "array",
            Json::Object(_) => "object",
        }
    }
}

/// A parse error with the byte offset where it was detected.
#[derive(Debug, PartialEq)]
pub struct ParseError {
    pub message: String,
    pub offset: usize,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid JSON at byte {}: {}", self.offset, self.message)
    }
}

/// Parses `text` (with `serde_json`'s tokenizer, straight into [`Json`]: no other types
/// are built, whatever the input). Integers that fit in 64 bits become [`Json::Int`],
/// other numbers [`Json::Float`]; a repeated key keeps its last value. `serde_json` refuses
/// nesting deeper than 127 levels; the size is limited by the caller (the server's
/// `max_body_bytes` for request bodies).
pub fn parse(text: &str) -> Result<Json, ParseError> {
    let err = |e| parse_error(text, &e);
    let mut de = serde_json::Deserializer::from_str(text);
    let v = serde::Deserializer::deserialize_any(&mut de, JsonVisitor).map_err(err)?;
    de.end().map_err(err)?; // nothing but whitespace after the value
    Ok(v)
}

/// Builds a [`Json`] from what the tokenizer reads.
struct JsonVisitor;

impl<'de> serde::de::Visitor<'de> for JsonVisitor {
    type Value = Json;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_bool<E>(self, b: bool) -> Result<Json, E> {
        Ok(Json::Bool(b))
    }

    fn visit_i64<E>(self, i: i64) -> Result<Json, E> {
        Ok(Json::Int(i))
    }

    fn visit_u64<E>(self, u: u64) -> Result<Json, E> {
        Ok(i64::try_from(u).map_or(Json::Float(u as f64), Json::Int))
    }

    fn visit_f64<E>(self, f: f64) -> Result<Json, E> {
        Ok(Json::Float(f))
    }

    fn visit_str<E>(self, s: &str) -> Result<Json, E> {
        Ok(Json::String(s.to_string()))
    }

    fn visit_string<E>(self, s: String) -> Result<Json, E> {
        Ok(Json::String(s))
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut items = Vec::new();
        while let Some(v) = seq.next_element_seed(JsonSeed)? {
            items.push(v);
        }
        Ok(Json::Array(items))
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut out = BTreeMap::new();
        while let Some(k) = map.next_key::<String>()? {
            let v = map.next_value_seed(JsonSeed)?;
            out.insert(k, v);
        }
        Ok(Json::Object(out))
    }
}

/// Reads a nested value with [`JsonVisitor`].
struct JsonSeed;

impl<'de> serde::de::DeserializeSeed<'de> for JsonSeed {
    type Value = Json;

    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Json, D::Error> {
        d.deserialize_any(JsonVisitor)
    }
}

/// `e`, met in `text`, with its byte offset.
pub(crate) fn parse_error(text: &str, e: &serde_json::Error) -> ParseError {
    ParseError {
        message: message(e),
        offset: offset(text, e.line(), e.column()),
    }
}

/// `serde_json`'s message without its ` at line … column …`.
fn message(e: &serde_json::Error) -> String {
    let text = e.to_string();
    match text.rfind(" at line ") {
        Some(i) => text[..i].to_string(),
        None => text,
    }
}

/// The byte offset of a 1-based `line` and `column` (a byte count) in `text`.
fn offset(text: &str, line: usize, column: usize) -> usize {
    let start: usize = text.split_inclusive('\n').take(line.saturating_sub(1)).map(str::len).sum();
    (start + column.saturating_sub(1)).min(text.len())
}

// ---- writing ------------------------------------------------------------------------------

/// Appends `s` as a JSON string literal.
///
/// Scans the bytes and copies the runs between escapes whole. The bytes escaped are all
/// ASCII, which never occurs inside a multi-byte character, so every run is whole UTF-8.
pub fn write_str(out: &mut String, s: &str) {
    out.reserve(s.len() + 2);
    out.push('"');
    let mut run = 0;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if !NEEDS_ESCAPE[b as usize] {
            continue;
        }
        out.push_str(&s[run..i]);
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                let _ = write!(out, "\\u{b:04x}");
            }
        }
        run = i + 1;
    }
    out.push_str(&s[run..]);
    out.push('"');
}

/// The bytes [`write_str`] escapes: `"`, `\` and the control characters.
static NEEDS_ESCAPE: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = 0;
    while b < 0x20 {
        t[b] = true;
        b += 1;
    }
    t[b'"' as usize] = true;
    t[b'\\' as usize] = true;
    t
};

/// Appends a float. Integral values keep a `.0` so that readers see a floating-point
/// number. JSON has no NaN or infinities; they are written as the strings `"NaN"`,
/// `"Infinity"` and `"-Infinity"`.
pub fn write_float(out: &mut String, f: f64) {
    if f.is_nan() {
        out.push_str("\"NaN\"");
    } else if f.is_infinite() {
        out.push_str(if f > 0.0 { "\"Infinity\"" } else { "\"-Infinity\"" });
    } else {
        // `{:?}` prints the shortest representation that round-trips, with `.0` or an
        // exponent, both valid JSON.
        let _ = write!(out, "{f:?}");
    }
}

// ---- query parameters ---------------------------------------------------------------------

/// The Cypher value a JSON value stands for, as a query parameter.
pub fn to_value(j: Json) -> Value {
    match j {
        Json::Null => Value::Null,
        Json::Bool(b) => Value::Bool(b),
        Json::Int(i) => Value::Int(i),
        Json::Float(f) => Value::Float(f),
        Json::String(s) => Value::string(s),
        Json::Array(items) => Value::list(items.into_iter().map(to_value).collect()),
        Json::Object(m) => Value::map(m.into_iter().map(|(k, v)| (k, to_value(v))).collect()),
    }
}

// ---- errors -------------------------------------------------------------------------------

/// The name of the kind of `e`: the `"code"` of its JSON form.
pub fn error_code(e: &Error) -> &'static str {
    match e {
        Error::Syntax { .. } => "SyntaxError",
        Error::Semantic(_) => "SemanticError",
        Error::Type(_) => "TypeError",
        Error::Runtime(_) => "RuntimeError",
        Error::Unsupported(_) => "Unsupported",
        Error::Constraint(_) => "ConstraintError",
        Error::Storage(_) => "StorageError",
        Error::TransactionTooLarge(_) => "TransactionTooLarge",
        Error::Timeout(_) => "Timeout",
        Error::Cancelled(_) => "Cancelled",
        Error::MemoryLimit(_) => "MemoryLimit",
        Error::Forbidden(_) => "Forbidden",
    }
}

/// `{"error": {"code": "...", "message": "..."}}`.
pub fn encode_error_message(code: &str, message: &str) -> String {
    let mut body = String::from(r#"{"error":{"code":"#);
    write_str(&mut body, code);
    body.push_str(r#","message":"#);
    write_str(&mut body, message);
    body.push_str("}}");
    body
}

/// An engine error as `{"error": {"code": "...", "message": "..."}}`; a syntax error also
/// has `"offset"`, the byte of the query text where it was detected.
pub fn encode_error(e: &Error) -> String {
    match e {
        Error::Syntax { message, offset } => {
            let mut body = String::from(r#"{"error":{"code":"SyntaxError","message":"#);
            write_str(&mut body, message);
            let _ = write!(body, r#","offset":{offset}}}}}"#);
            body
        }
        Error::Semantic(m)
        | Error::Type(m)
        | Error::Runtime(m)
        | Error::Unsupported(m)
        | Error::Constraint(m)
        | Error::Storage(m)
        | Error::TransactionTooLarge(m)
        | Error::Timeout(m)
        | Error::Cancelled(m)
        | Error::MemoryLimit(m)
        | Error::Forbidden(m) => encode_error_message(error_code(e), m),
    }
}

// ---- results ------------------------------------------------------------------------------

/// A query result as `{"columns": [...], "rows": [[...]], "stats": {...}}`, with
/// `"plan"` for `EXPLAIN` and `PROFILE`.
pub fn encode_result(r: &QueryResult) -> String {
    let mut out = String::with_capacity(64 + r.rows.len() * 32);
    write_result_head(&mut out, &r.columns);
    for (i, row) in r.rows.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_row(&mut out, row);
    }
    write_result_tail(&mut out, &r.stats, r.plan.as_ref());
    out
}

/// The start of [`encode_result`]'s object, up to the opening of `rows`; then come the
/// rows ([`write_row`], separated by commas) and [`write_result_tail`]. For writing a
/// result as its rows are produced.
pub fn write_result_head(out: &mut String, columns: &[String]) {
    out.push_str(r#"{"columns":["#);
    for (i, c) in columns.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_str(out, c);
    }
    out.push_str(r#"],"rows":["#);
}

/// One row as a JSON array.
pub fn write_row(out: &mut String, row: &[ResultValue]) {
    let written = write_row_in(out, row, &|| Ok(()));
    debug_assert!(written.is_ok(), "only a check fails");
}

/// [`write_row`] for a [`RowSink`](crate::RowSink): fails if the query that hands over the
/// row must stop. Then `out` ends in a part of the row.
pub fn write_row_checked(out: &mut String, row: &[ResultValue]) -> Result<(), Error> {
    write_row_in(out, row, &interrupt::check)
}

fn write_row_in(out: &mut String, row: &[ResultValue], check: Check<'_>) -> Result<(), Error> {
    out.push('[');
    for (j, v) in row.iter().enumerate() {
        if j > 0 {
            out.push(',');
        }
        write_result_value(out, v, check)?;
    }
    out.push(']');
    Ok(())
}

/// The end of [`encode_result`]'s object, from the end of `rows`.
pub fn write_result_tail(out: &mut String, stats: &QueryStats, plan: Option<&PlanDescription>) {
    out.push_str(r#"],"stats":"#);
    write_stats(out, stats);
    if let Some(plan) = plan {
        out.push_str(r#","plan":"#);
        write_plan(out, plan);
    }
    out.push('}');
}

/// `{"profiled": bool, "lines": [{"depth", "operator", "estimatedRows", "rows", "timeMs"}]}`;
/// numbers that were not estimated or measured are `null`.
fn write_plan(out: &mut String, plan: &PlanDescription) {
    let _ = write!(out, r#"{{"profiled":{},"lines":["#, plan.profiled);
    let num = |out: &mut String, v: Option<f64>| match v {
        Some(v) if v.is_finite() => write_float(out, v),
        _ => out.push_str("null"),
    };
    for (i, l) in plan.lines.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, r#"{{"depth":{},"operator":"#, l.depth);
        write_str(out, &l.operator);
        out.push_str(r#","estimatedRows":"#);
        num(out, l.estimated_rows);
        out.push_str(r#","rows":"#);
        match l.rows {
            Some(r) => {
                let _ = write!(out, "{r}");
            }
            None => out.push_str("null"),
        }
        out.push_str(r#","timeMs":"#);
        num(out, l.time.map(|t| t.as_secs_f64() * 1e3));
        out.push('}');
    }
    out.push_str("]}");
}

fn write_stats(out: &mut String, s: &QueryStats) {
    let _ = write!(
        out,
        concat!(
            r#"{{"nodesCreated":{},"nodesDeleted":{},"relationshipsCreated":{},"#,
            r#""relationshipsDeleted":{},"propertiesSet":{},"labelsAdded":{},"#,
            r#""labelsRemoved":{},"indexesAdded":{},"indexesRemoved":{},"#,
            r#""constraintsAdded":{},"constraintsRemoved":{},"#,
            r#""systemUpdates":{},"containsUpdates":{}}}"#
        ),
        s.nodes_created,
        s.nodes_deleted,
        s.relationships_created,
        s.relationships_deleted,
        s.properties_set,
        s.labels_added,
        s.labels_removed,
        s.indexes_added,
        s.indexes_removed,
        s.constraints_added,
        s.constraints_removed,
        s.system_updates,
        s.contains_updates()
    );
}

/// Property values (scalars and lists) as plain JSON.
pub(crate) fn write_value(out: &mut String, v: &Value, check: Check<'_>) -> Result<(), Error> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) => write_float(out, *f),
        Value::String(s) => write_str(out, s),
        Value::List(items) => {
            out.push('[');
            for (i, x) in checked(items.iter(), check).enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, x?, check)?;
            }
            out.push(']');
        }
        Value::Map(m) => write_props(out, m, check)?,
        // Not storable as properties; never part of a materialized result's properties.
        Value::Node(id) => {
            let _ = write!(out, r#"{{"$type":"node","id":{id}}}"#);
        }
        Value::Rel(id) => {
            let _ = write!(out, r#"{{"$type":"relationship","id":{id}}}"#);
        }
        Value::Path(_) => out.push_str("null"),
        Value::Temporal(t) => write_str(out, &t.to_string()),
        Value::Point(p) => write_point(out, p),
        Value::Series(s) => write_series_in(out, s, None, check)?,
    }
    Ok(())
}

fn write_props(
    out: &mut String,
    m: &BTreeMap<String, Value>,
    check: Check<'_>,
) -> Result<(), Error> {
    out.push('{');
    for (i, (k, v)) in m.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_str(out, k);
        out.push(':');
        write_value(out, v, check)?;
    }
    out.push('}');
    Ok(())
}

fn write_node(out: &mut String, n: &NodeData, check: Check<'_>) -> Result<(), Error> {
    let _ = write!(out, r#"{{"$type":"node","id":{},"labels":["#, n.id);
    for (i, l) in n.labels.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_str(out, l);
    }
    out.push_str(r#"],"properties":"#);
    write_props(out, &n.properties, check)?;
    out.push('}');
    Ok(())
}

fn write_rel(out: &mut String, r: &RelData, check: Check<'_>) -> Result<(), Error> {
    let _ = write!(out, r#"{{"$type":"relationship","id":{},"type":"#, r.id);
    write_str(out, &r.rel_type);
    let _ = write!(out, r#","start":{},"end":{},"properties":"#, r.start, r.end);
    write_props(out, &r.properties, check)?;
    out.push('}');
    Ok(())
}

fn write_path(out: &mut String, p: &PathData, check: Check<'_>) -> Result<(), Error> {
    out.push_str(r#"{"$type":"path","nodes":["#);
    for (i, n) in p.nodes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_node(out, n, check)?;
    }
    out.push_str(r#"],"relationships":["#);
    for (i, r) in p.relationships.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_rel(out, r, check)?;
    }
    out.push_str("]}");
    Ok(())
}

fn write_result_value(out: &mut String, v: &ResultValue, check: Check<'_>) -> Result<(), Error> {
    match v {
        ResultValue::Null => out.push_str("null"),
        ResultValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ResultValue::Int(i) => {
            let _ = write!(out, "{i}");
        }
        ResultValue::Float(f) => write_float(out, *f),
        ResultValue::String(s) => write_str(out, s),
        ResultValue::List(items) => {
            out.push('[');
            for (i, x) in checked(items.iter(), check).enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_result_value(out, x?, check)?;
            }
            out.push(']');
        }
        ResultValue::Map(m) => {
            out.push('{');
            for (i, (k, v)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(out, k);
                out.push(':');
                write_result_value(out, v, check)?;
            }
            out.push('}');
        }
        ResultValue::Node(n) => write_node(out, n, check)?,
        ResultValue::Relationship(r) => write_rel(out, r, check)?,
        ResultValue::Path(p) => write_path(out, p, check)?,
        ResultValue::Temporal(t) => write_str(out, &t.to_string()),
        ResultValue::Point(p) => write_point(out, p),
        ResultValue::Series(s) => write_series_in(out, s, None, check)?,
    }
    Ok(())
}

/// A point as `{"$type":"point","crs":"cartesian","srid":7203,"x":1.0,"y":2.0}` (and `"z"`).
fn write_point(out: &mut String, p: &Point) {
    out.push_str(r#"{"$type":"point","crs":"#);
    write_str(out, p.crs().name());
    let _ = write!(out, r#","srid":{}"#, p.crs().srid());
    for (name, c) in ["x", "y", "z"].iter().zip(p.coords()) {
        let _ = write!(out, r#","{name}":"#);
        write_float(out, *c);
    }
    out.push('}');
}

/// A series as `{"$type":"series","times":["1970-01-01T00:00Z"],"columns":{"close":[1.5]}}`,
/// and `"zone"` if it has one. A gap is `null`. With a `unit` (its name and nanoseconds), the
/// times are integers in it and it is written as `"unit"`; a time that is not a whole number
/// of them is an error.
pub(crate) fn write_series_in(
    out: &mut String,
    s: &Series,
    unit: Option<(&str, i64)>,
    check: Check<'_>,
) -> Result<(), Error> {
    out.push_str(r#"{"$type":"series","#);
    if let Some(z) = s.zone() {
        out.push_str(r#""zone":"#);
        write_str(out, z.name());
        out.push(',');
    }
    if let Some((name, _)) = unit {
        out.push_str(r#""unit":"#);
        write_str(out, name);
        out.push(',');
    }
    out.push_str(r#""times":["#);
    for (i, t) in checked(s.times(), check).enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_series_time(out, t?, unit)?;
    }
    out.push_str(r#"],"columns":{"#);
    for (c, name) in s.names().iter().enumerate() {
        if c > 0 {
            out.push(',');
        }
        write_str(out, name);
        out.push_str(":[");
        for (i, v) in checked(s.values(c), check).enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_series_value(out, v?);
        }
        out.push(']');
    }
    out.push_str("}}");
    Ok(())
}

/// The time `t` of a series: a UTC date-time, or an integer in `unit`.
pub(crate) fn write_series_time(
    out: &mut String,
    t: i64,
    unit: Option<(&str, i64)>,
) -> Result<(), Error> {
    match unit {
        None => write_str(out, &Temporal::from_epoch_nanos(t.into())?.to_string()),
        Some((_, nanos)) if t % nanos == 0 => {
            let _ = write!(out, "{}", t / nanos);
        }
        Some((name, _)) => {
            let t = Temporal::from_epoch_nanos(t.into())?;
            return Err(Error::Runtime(format!(
                "the time {t} is not a whole number of '{name}'"
            )));
        }
    }
    Ok(())
}

/// A value of a series; a gap is `null`.
pub(crate) fn write_series_value(out: &mut String, v: f64) {
    if v.is_nan() {
        out.push_str("null")
    } else {
        write_float(out, v)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn writes_series() {
        let mut b = graphbuff_core::SeriesBuilder::new(["open", "close"]).unwrap();
        b.push(0, &[1.0, f64::NAN]).unwrap();
        b.push(1_500_000_000, &[2.5, 3.0]).unwrap();
        let plain = b.clone().finish().unwrap();
        let zoned = b.zone(graphbuff_core::Tz::find("Europe/Prague")).finish().unwrap();
        let rest = r#""times":["1970-01-01T00:00Z","1970-01-01T00:00:01.500Z"],"columns":{"open":[1.0,2.5],"close":[null,3.0]}}"#;
        let written = |s: Series| {
            let (mut a, mut b) = (String::new(), String::new());
            write_value(&mut a, &Value::from(s.clone()), &|| Ok(())).unwrap();
            write_result_value(&mut b, &ResultValue::Series(s.into()), &|| Ok(())).unwrap();
            assert_eq!(a, b);
            a
        };
        assert_eq!(written(plain), format!(r#"{{"$type":"series",{rest}"#));
        assert_eq!(written(zoned), format!(r#"{{"$type":"series","zone":"Europe/Prague",{rest}"#));
    }

    use super::*;

    #[test]
    fn long_rows_can_be_stopped() {
        const LEN: usize = 3 * interrupt::CHECK_EVERY;
        let mut b = graphbuff_core::SeriesBuilder::new(["v"]).unwrap();
        (0..LEN as i64).for_each(|i| b.push(i, &[1.0]).unwrap());
        let list = ResultValue::List(vec![ResultValue::Int(1); LEN]);
        for v in [ResultValue::Series(b.finish().unwrap().into()), list] {
            let row = [v];
            let (mut plain, mut same) = (String::new(), String::new());
            write_row(&mut plain, &row);
            write_row_checked(&mut same, &row).unwrap();
            assert_eq!(plain, same);

            let _checks = interrupt::enter(|| Err(Error::Cancelled("stop".into())));
            let mut part = String::new();
            assert!(matches!(
                write_row_checked(&mut part, &row),
                Err(Error::Cancelled(_))
            ));
            assert!(part.len() < plain.len() / 2);
            // Rows of a query that has ended are written whole.
            plain.clear();
            write_row(&mut plain, &row);
            assert_eq!(plain, same);
        }
    }

    #[test]
    fn parses_all_kinds() {
        let v = parse(r#" {"a": [1, -2, 3.5, 1e3, true, false, null], "s": "x\"\n\u00e9\ud83d\ude00", "o": {}} "#)
            .unwrap();
        let Json::Object(m) = v else { panic!() };
        assert_eq!(
            m["a"],
            Json::Array(vec![
                Json::Int(1),
                Json::Int(-2),
                Json::Float(3.5),
                Json::Float(1000.0),
                Json::Bool(true),
                Json::Bool(false),
                Json::Null
            ])
        );
        assert_eq!(m["s"], Json::String("x\"\né😀".into()));
        assert_eq!(m["o"], Json::Object(BTreeMap::new()));
    }

    #[test]
    fn big_integers_become_floats() {
        assert_eq!(parse("9223372036854775807").unwrap(), Json::Int(i64::MAX));
        assert_eq!(
            parse("9223372036854775808").unwrap(),
            Json::Float(9223372036854775808.0)
        );
    }

    #[test]
    fn rejects_bad_input() {
        for bad in [
            "", "{", "[1,]", "{\"a\" 1}", "01", "1.", "\"abc", "nul", "[1] x", "\"\u{1}\"",
            "\"\\ud83d\"", "-", "{1: 2}",
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        let deep = "[".repeat(1000) + &"]".repeat(1000);
        assert!(parse(&deep).is_err());
        // serde_json's nesting limit: 127 levels are read, 128 are not.
        assert!(parse(&("[".repeat(127) + &"]".repeat(127))).is_ok());
        assert!(parse(&("[".repeat(128) + &"]".repeat(128))).is_err());
        // Numbers beyond the range of a float are refused; `-0` is a float.
        assert!(parse("1e400").is_err());
        assert!(matches!(parse("-0").unwrap(), Json::Float(f) if f == 0.0 && f.is_sign_negative()));
        assert_eq!(parse("-0.0e0").unwrap(), parse("-0").unwrap());
        // Errors give the byte offset.
        let e = parse("{\"a\": [1,\n 2,]}").unwrap_err();
        assert_eq!(e.offset, 13, "{e}");
        assert!(e.to_string().starts_with("invalid JSON at byte 13: "), "{e}");
    }

    #[test]
    fn writes_strings_and_floats() {
        let mut s = String::new();
        write_str(&mut s, "a\"b\\c\n\u{1}é");
        assert_eq!(s, r#""a\"b\\c\n\u0001é""#);
        // Escapes at the ends, side by side and between multi-byte characters, against a
        // character-by-character escaper.
        let reference = |s: &str| {
            let mut out = String::from('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out + "\""
        };
        let parts = ["", "\"", "\\", "\n", "\r", "\t", "\u{0}", "\u{1f}", " ", "~", "\u{7f}", "é", "€", "😀", "ab"];
        for a in parts {
            for b in parts {
                for c in parts {
                    let text = format!("{a}{b}{c}");
                    let mut out = String::new();
                    write_str(&mut out, &text);
                    assert_eq!(out, reference(&text), "{text:?}");
                    assert_eq!(parse(&out).unwrap(), Json::String(text));
                }
            }
        }
        let mut s = String::new();
        for f in [1.0, -0.5, 1e300, f64::NAN, f64::NEG_INFINITY] {
            write_float(&mut s, f);
            s.push(' ');
        }
        assert_eq!(s, r#"1.0 -0.5 1e300 "NaN" "-Infinity" "#);
        // Round trip.
        assert_eq!(parse("1e300").unwrap(), Json::Float(1e300));
    }
}
