//! Writing results: as a table, tab-separated, CSV or the server's JSON.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::time::Duration;

use graphbuff::json::Json;

use crate::client::{Outcome, compact};
use crate::highlight;
use crate::style::{self, Color, paint};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    /// A boxed table with a summary line.
    Table,
    /// A header line and one line per row, tab-separated.
    Plain,
    /// RFC 4180 CSV with a header line.
    Csv,
    /// The server's JSON, one result per line.
    Json,
}

impl Format {
    pub fn parse(s: &str) -> Result<Format, String> {
        match s.to_ascii_lowercase().as_str() {
            "table" => Ok(Format::Table),
            "plain" | "tsv" => Ok(Format::Plain),
            "csv" => Ok(Format::Csv),
            "json" => Ok(Format::Json),
            _ => Err(format!("unknown format `{s}`; use table, plain, csv or json")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Format::Table => "table",
            Format::Plain => "plain",
            Format::Csv => "csv",
            Format::Json => "json",
        }
    }
}

/// Writes `r` in `format`; `elapsed` goes into the table's summary. `color`: a table
/// with colors (the other formats are for programs and never have any).
pub fn write(out: &mut impl Write, format: Format, r: &Outcome, elapsed: Duration, color: bool) -> io::Result<()> {
    match format {
        Format::Json => writeln!(out, "{}", r.raw.trim()),
        Format::Plain => {
            if !r.columns.is_empty() {
                writeln!(out, "{}", r.columns.iter().map(|c| tsv(c)).collect::<Vec<_>>().join("\t"))?;
            }
            for row in &r.rows {
                let cells: Vec<String> = row.iter().map(|v| tsv(&text(v))).collect();
                writeln!(out, "{}", cells.join("\t"))?;
            }
            Ok(())
        }
        Format::Csv => {
            if !r.columns.is_empty() {
                writeln!(out, "{}", r.columns.iter().map(|c| csv(c)).collect::<Vec<_>>().join(","))?;
            }
            for row in &r.rows {
                let cells: Vec<String> = row.iter().map(|v| csv(&text(v))).collect();
                writeln!(out, "{}", cells.join(","))?;
            }
            Ok(())
        }
        Format::Table => {
            if let Some(plan) = &r.plan {
                write_plan(out, plan, color)?;
            }
            if !r.columns.is_empty() {
                let cells: Vec<Vec<String>> = r
                    .rows
                    .iter()
                    .map(|row| row.iter().map(|v| highlight::paint(color, &one_line(&cypher(v)))).collect())
                    .collect();
                write_table(out, &r.columns, &cells, color)?;
            }
            writeln!(out, "{}", summary(r, elapsed, color))
        }
    }
}

/// `3 rows, 2 ms` and what the statement changed.
pub fn summary(r: &Outcome, elapsed: Duration, color: bool) -> String {
    let mut s = match r.rows.len() {
        1 => "1 row".to_string(),
        n => format!("{n} rows"),
    };
    let ms = elapsed.as_secs_f64() * 1e3;
    let _ = write!(s, ", {}", if ms < 10.0 { format!("{ms:.1} ms") } else { format!("{ms:.0} ms") });
    let mut s = paint(color, Color::Dim, &s);
    let changes = changes(&r.stats);
    if !changes.is_empty() {
        let _ = write!(s, "\n{}", paint(color, Color::Good, &changes));
    }
    s
}

/// The counters of `stats` that are not zero: `Nodes created: 1, Properties set: 2`.
pub fn changes(stats: &BTreeMap<String, Json>) -> String {
    const NAMES: &[(&str, &str)] = &[
        ("nodesCreated", "Nodes created"),
        ("nodesDeleted", "Nodes deleted"),
        ("relationshipsCreated", "Relationships created"),
        ("relationshipsDeleted", "Relationships deleted"),
        ("propertiesSet", "Properties set"),
        ("labelsAdded", "Labels added"),
        ("labelsRemoved", "Labels removed"),
        ("indexesAdded", "Indexes added"),
        ("indexesRemoved", "Indexes removed"),
        ("constraintsAdded", "Constraints added"),
        ("constraintsRemoved", "Constraints removed"),
        ("systemUpdates", "System updates"),
    ];
    NAMES
        .iter()
        .filter_map(|(key, name)| match stats.get(*key) {
            Some(Json::Int(n)) if *n != 0 => Some(format!("{name}: {n}")),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// A boxed table of `cells` (painted already when `color`).
fn write_table(out: &mut impl Write, columns: &[String], cells: &[Vec<String>], color: bool) -> io::Result<()> {
    let mut widths: Vec<usize> = columns.iter().map(|c| width(c)).collect();
    for row in cells {
        for (i, c) in row.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(width(c));
            }
        }
    }
    let rule = {
        let mut s = String::from("+");
        for w in &widths {
            s.push_str(&"-".repeat(w + 2));
            s.push('+');
        }
        paint(color, Color::Border, &s)
    };
    let bar = paint(color, Color::Border, "|");
    let line = |out: &mut dyn Write, values: &[String]| -> io::Result<()> {
        let mut s = bar.clone();
        for (i, w) in widths.iter().enumerate() {
            let v = values.get(i).map_or("", String::as_str);
            let _ = write!(s, " {v}{} {bar}", " ".repeat(w - width(v)));
        }
        writeln!(out, "{s}")
    };
    writeln!(out, "{rule}")?;
    let header: Vec<String> = columns.iter().map(|c| paint(color, Color::Header, &one_line(c))).collect();
    line(out, &header)?;
    writeln!(out, "{rule}")?;
    for row in cells {
        line(out, row)?;
    }
    if !cells.is_empty() {
        writeln!(out, "{rule}")?;
    }
    Ok(())
}

fn write_plan(out: &mut impl Write, plan: &Json, color: bool) -> io::Result<()> {
    let Json::Object(p) = plan else { return Ok(()) };
    let profiled = matches!(p.get("profiled"), Some(Json::Bool(true)));
    let Some(Json::Array(lines)) = p.get("lines") else { return Ok(()) };
    let mut columns = vec!["Operator".to_string(), "Estimated rows".to_string()];
    if profiled {
        columns.extend(["Rows".to_string(), "Time (ms)".to_string()]);
    }
    let rows: Vec<Vec<String>> = lines
        .iter()
        .filter_map(|l| match l {
            Json::Object(l) => Some(l),
            _ => None,
        })
        .map(|l| {
            let depth = match l.get("depth") {
                Some(Json::Int(d)) => (*d).max(0) as usize,
                _ => 0,
            };
            let op = match l.get("operator") {
                Some(Json::String(s)) => s.as_str(),
                _ => "?",
            };
            let num = |k: &str| match l.get(k) {
                Some(Json::Float(f)) => format!("{f:.1}"),
                Some(v) => text(v),
                None => String::new(),
            };
            let op = format!("{}{}", "  ".repeat(depth), paint(color, Color::Function, &one_line(op)));
            let mut row = vec![op, num("estimatedRows")];
            if profiled {
                row.extend([num("rows"), num("timeMs")]);
            }
            row
        })
        .collect();
    write_table(out, &columns, &rows, color)
}

/// The display width of `s`: its characters, without color codes.
fn width(s: &str) -> usize {
    style::width(s)
}

fn one_line(s: &str) -> String {
    s.replace('\r', "\\r").replace('\n', "\\n").replace('\t', "\\t")
}

/// A value for plain and CSV output: strings as they are, everything else as Cypher, and
/// series whole.
pub fn text(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        Json::Null => String::new(),
        other => {
            let mut s = String::new();
            write_cypher(&mut s, other, Series::Whole);
            s
        }
    }
}

fn tsv(s: &str) -> String {
    one_line(s)
}

fn csv(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) || s.starts_with(' ') || s.ends_with(' ') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// A value written the way Cypher writes it: `"text"`, `[1, 2]`, `{a: 1}`,
/// `(:Person {name: "Ann"})`, `[:KNOWS]`, `(:A)-[:R]->(:B)`. A time series is a summary
/// ([`Series::Summary`]).
pub fn cypher(v: &Json) -> String {
    let mut s = String::new();
    write_cypher(&mut s, v, Series::Summary);
    s
}

/// How to write a time series.
#[derive(Clone, Copy)]
enum Series {
    /// `series(close: 250 points, <first time> to <last time>, <zone>)`: for people.
    Summary,
    /// As a map with all its times and columns: for programs.
    Whole,
}

fn write_cypher(out: &mut String, v: &Json, series: Series) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Json::Float(f) => {
            let _ = write!(out, "{f:?}");
        }
        Json::String(s) => {
            let _ = write!(out, "{s:?}");
        }
        Json::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_cypher(out, x, series);
            }
            out.push(']');
        }
        Json::Object(m) => match m.get("$type") {
            Some(Json::String(t)) if t == "node" => write_node(out, m, series),
            Some(Json::String(t)) if t == "relationship" => {
                out.push('[');
                write_rel_inner(out, m, series);
                out.push(']');
            }
            Some(Json::String(t)) if t == "path" => write_path(out, m, series),
            Some(Json::String(t)) if t == "point" => write_point(out, m),
            Some(Json::String(t)) if t == "series" && matches!(series, Series::Summary) => {
                match series_summary(m) {
                    Some(s) => out.push_str(&s),
                    None => write_map(out, m, series),
                }
            }
            _ => write_map(out, m, series),
        },
    }
}

/// The summary of the series `m`; `None` if `m` is a map of the user that is no series: one
/// with other fields, or without a value per time and column.
fn series_summary(m: &BTreeMap<String, Json>) -> Option<String> {
    let (Some(Json::Array(times)), Some(Json::Object(columns))) =
        (m.get("times"), m.get("columns"))
    else {
        return None;
    };
    let zone = match m.get("zone") {
        None => None,
        Some(Json::String(z)) => Some(z),
        Some(_) => return None,
    };
    if m.len() != 3 + usize::from(zone.is_some())
        || columns.is_empty()
        || !columns
            .values()
            .all(|c| matches!(c, Json::Array(c) if c.len() == times.len()))
        || !times.iter().all(|t| matches!(t, Json::String(_)))
    {
        return None;
    }
    let mut out = String::from("series(");
    for (i, name) in columns.keys().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_name(&mut out, name);
    }
    let _ = write!(
        out,
        ": {} {}",
        times.len(),
        if times.len() == 1 { "point" } else { "points" }
    );
    if let Some(Json::String(first)) = times.first() {
        let _ = write!(out, ", {first}");
    }
    if times.len() > 1
        && let Some(Json::String(last)) = times.last()
    {
        let _ = write!(out, " to {last}");
    }
    if let Some(z) = zone {
        let _ = write!(out, ", {z}");
    }
    out.push(')');
    Some(out)
}

fn write_map(out: &mut String, m: &BTreeMap<String, Json>, series: Series) {
    out.push('{');
    for (i, (k, v)) in m.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_name(out, k);
        out.push_str(": ");
        write_cypher(out, v, series);
    }
    out.push('}');
}

/// A label, type or key, in backticks unless it is a plain name.
fn write_name(out: &mut String, name: &str) {
    let plain = name.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_alphanumeric() || c == '_');
    if plain {
        out.push_str(name);
    } else {
        let _ = write!(out, "`{}`", name.replace('`', "``"));
    }
}

fn write_props(out: &mut String, m: &BTreeMap<String, Json>, series: Series) {
    if let Some(Json::Object(p)) = m.get("properties")
        && !p.is_empty()
    {
        out.push(' ');
        write_map(out, p, series);
    }
}

fn write_node(out: &mut String, m: &BTreeMap<String, Json>, series: Series) {
    out.push('(');
    if let Some(Json::Array(labels)) = m.get("labels") {
        for l in labels {
            out.push(':');
            match l {
                Json::String(l) => write_name(out, l),
                other => out.push_str(&compact(other)),
            }
        }
    }
    let before = out.len();
    write_props(out, m, series);
    // `( {a: 1})` reads oddly: drop the space when there is no label.
    if out.as_bytes().get(before.wrapping_sub(1)) == Some(&b'(') && out.len() > before {
        out.remove(before);
    }
    out.push(')');
}

fn write_rel_inner(out: &mut String, m: &BTreeMap<String, Json>, series: Series) {
    if let Some(Json::String(t)) = m.get("type") {
        out.push(':');
        write_name(out, t);
    }
    write_props(out, m, series);
}

fn write_path(out: &mut String, m: &BTreeMap<String, Json>, series: Series) {
    let empty = Vec::new();
    let list = |k: &str| match m.get(k) {
        Some(Json::Array(a)) => a,
        _ => &empty,
    };
    let (nodes, rels) = (list("nodes"), list("relationships"));
    let id = |v: &Json, k: &str| match v {
        Json::Object(o) => o.get(k).cloned(),
        _ => None,
    };
    for (i, node) in nodes.iter().enumerate() {
        if i > 0
            && let Some(rel @ Json::Object(r)) = rels.get(i - 1)
        {
            let forward = id(rel, "start") == id(&nodes[i - 1], "id");
            out.push_str(if forward { "-[" } else { "<-[" });
            write_rel_inner(out, r, series);
            out.push_str(if forward { "]->" } else { "]-" });
        }
        write_cypher(out, node, series);
    }
}

fn write_point(out: &mut String, m: &BTreeMap<String, Json>) {
    out.push_str("point({");
    let mut first = true;
    for k in ["srid", "x", "y", "z"] {
        if let Some(v) = m.get(k)
            && *v != Json::Null
        {
            if !first {
                out.push_str(", ");
            }
            first = false;
            let _ = write!(out, "{k}: ");
            write_cypher(out, v, Series::Whole);
        }
    }
    out.push_str("})");
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphbuff::json::parse;

    fn c(s: &str) -> String {
        cypher(&parse(s).unwrap())
    }

    #[test]
    fn values_as_cypher() {
        assert_eq!(c(r#"[1, 2.0, "a\"b", null, true]"#), r#"[1, 2.0, "a\"b", null, true]"#);
        assert_eq!(c(r#"{"a": 1, "b c": "x"}"#), r#"{a: 1, `b c`: "x"}"#);
        assert_eq!(
            c(r#"{"$type":"node","id":0,"labels":["Person"],"properties":{"name":"Ann"}}"#),
            r#"(:Person {name: "Ann"})"#
        );
        assert_eq!(c(r#"{"$type":"node","id":0,"labels":[],"properties":{"a":1}}"#), "({a: 1})");
        assert_eq!(c(r#"{"$type":"node","id":0,"labels":[],"properties":{}}"#), "()");
        let path = r#"{"$type":"path",
            "nodes":[{"$type":"node","id":0,"labels":["A"],"properties":{}},
                     {"$type":"node","id":1,"labels":["B"],"properties":{}},
                     {"$type":"node","id":2,"labels":["C"],"properties":{}}],
            "relationships":[{"$type":"relationship","id":0,"type":"R","start":0,"end":1,"properties":{}},
                             {"$type":"relationship","id":1,"type":"S","start":2,"end":1,"properties":{"w":1}}]}"#;
        assert_eq!(c(path), "(:A)-[:R]->(:B)<-[:S {w: 1}]-(:C)");
        assert_eq!(
            c(r#"{"$type":"point","crs":"cartesian","srid":7203,"x":1.0,"y":2.0}"#),
            "point({srid: 7203, x: 1.0, y: 2.0})"
        );
    }

    #[test]
    fn series_are_summaries_for_people() {
        let long = |zone: &str| {
            let times = vec![r#""2024-01-02T00:00Z""#; 3000].join(",");
            let values = vec!["1.5"; 3000].join(",");
            format!(
                r#"{{"$type":"series",{zone}"times":[{times}],"columns":{{"open":[{values}],"a b":[{values}]}}}}"#
            )
        };
        let summary = "series(`a b`, open: 3000 points, 2024-01-02T00:00Z to 2024-01-02T00:00Z)";
        assert_eq!(c(&long("")), summary);
        assert_eq!(
            c(&long(r#""zone":"Europe/Prague","#)),
            "series(`a b`, open: 3000 points, 2024-01-02T00:00Z to 2024-01-02T00:00Z, Europe/Prague)"
        );
        assert_eq!(
            c(r#"{"$type":"series","times":[],"columns":{"v":[]}}"#),
            "series(v: 0 points)"
        );
        assert_eq!(
            c(r#"{"$type":"series","times":["1970-01-01T00:00Z"],"columns":{"v":[null]}}"#),
            "series(v: 1 point, 1970-01-01T00:00Z)"
        );
        let node = format!(
            r#"{{"$type":"node","id":0,"labels":["N"],"properties":{{"p":{}}}}}"#,
            long("")
        );
        assert_eq!(c(&node), format!("(:N {{p: {summary}}})"));
        let rel = format!(
            r#"{{"$type":"relationship","id":0,"type":"R","start":0,"end":0,"properties":{{"p":{}}}}}"#,
            long("")
        );
        assert_eq!(c(&rel), format!("[:R {{p: {summary}}}]"));
        let path = format!(r#"{{"$type":"path","nodes":[{node},{node}],"relationships":[{rel}]}}"#);
        assert_eq!(c(&path).matches(summary).count(), 3);
        assert_eq!(
            c(&format!(r#"{{"a":[1,{}]}}"#, long(""))),
            format!("{{a: [1, {summary}]}}")
        );
    }

    #[test]
    fn series_are_whole_for_programs() {
        let s = r#"{"$type":"series","zone":"Europe/Prague","times":["1970-01-01T00:00Z"],"columns":{"v":[1.5],"w":[null]}}"#;
        let whole = r#"{`$type`: "series", columns: {v: [1.5], w: [null]}, times: ["1970-01-01T00:00Z"], zone: "Europe/Prague"}"#;
        assert_eq!(text(&parse(s).unwrap()), whole);
        let node = format!(r#"{{"$type":"node","id":0,"labels":[],"properties":{{"p":{s}}}}}"#);
        assert_eq!(
            text(&parse(&format!("[{node}]")).unwrap()),
            format!("[({{p: {whole}}})]")
        );
    }

    #[test]
    fn maps_that_only_look_like_series_are_maps() {
        for m in [
            r#"{"$type":"series"}"#,
            r#"{"$type":"series","times":[],"columns":{}}"#,
            r#"{"$type":"series","times":["t"],"columns":{"v":[]}}"#,
            r#"{"$type":"series","times":[1],"columns":{"v":[1]}}"#,
            r#"{"$type":"series","times":[],"columns":{"v":[]},"zone":1}"#,
            r#"{"$type":"series","times":[],"columns":{"v":[]},"name":"mine"}"#,
        ] {
            assert!(c(m).starts_with("{`$type`: \"series\""), "{}", c(m));
        }
    }

    #[test]
    fn table() {
        let r = Outcome {
            columns: vec!["n".into(), "name".into()],
            rows: vec![vec![Json::Int(1), Json::String("Ann".into())]],
            ..Outcome::default()
        };
        let mut out = Vec::new();
        write(&mut out, Format::Table, &r, Duration::from_millis(12), false).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "+---+-------+\n| n | name  |\n+---+-------+\n| 1 | \"Ann\" |\n+---+-------+\n1 row, 12 ms\n"
        );
    }

    #[test]
    fn colored_table_keeps_its_shape() {
        let r = Outcome {
            columns: vec!["n".into()],
            rows: vec![vec![Json::String("Ann".into())]],
            ..Outcome::default()
        };
        let mut out = Vec::new();
        write(&mut out, Format::Table, &r, Duration::from_millis(12), true).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("\x1b[32m\"Ann\"\x1b[0m"), "{text:?}");
        let widths: Vec<usize> = text.lines().take(5).map(style::width).collect();
        assert_eq!(widths, [9, 9, 9, 9, 9]);
    }

    #[test]
    fn csv_quoting() {
        assert_eq!(csv("a,b"), "\"a,b\"");
        assert_eq!(csv("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(csv("plain"), "plain");
    }
}
