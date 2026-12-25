//! Query results for a model: compact JSON text, capped in rows and bytes, with long
//! vectors, strings and time series shortened.

use std::collections::BTreeMap;

use graphbuff::{
    Error, PlanDescription, QueryStats, ResultValue, RowSink, Series, Temporal, Value,
};

use crate::json::{self, Json};

use super::rpc::{encode, string};

/// Lists of more numbers than this are shown as `"<vector N>"`.
const MAX_NUMBERS: usize = 16;
/// Series of more values than this (points times columns) are shown as a summary.
const MAX_SERIES_VALUES: usize = 16;
/// Goes once with a result that has such summaries.
const SERIES_HINT: &str = "long series are shown as summaries; for points, take a part with ts.range or fewer with \
                           ts.resample, and return ts.toRows of it";
/// Strings longer than this (in bytes) are cut.
const MAX_STRING: usize = 4096;

/// Collects rows up to `max_rows` and `max_bytes` (of their JSON).
pub(crate) struct Capped {
    columns: Vec<String>,
    rows: Vec<Json>,
    bytes: usize,
    max_rows: usize,
    max_bytes: usize,
    /// Rows the query produced (counted on past the cap unless it stops the query).
    total: usize,
    /// A row did not fit.
    pub truncated: bool,
    /// Stop the query at the first row that does not fit (reads only: a write stopped
    /// half way would be rolled back).
    stop_when_full: bool,
    /// The query was stopped by this sink, not by an error of its own.
    pub stopped: bool,
    /// A series is shown as a summary.
    summaries: bool,
}

impl Capped {
    pub(crate) fn new(max_rows: usize, max_bytes: usize, stop_when_full: bool) -> Capped {
        Capped {
            columns: Vec::new(),
            rows: Vec::new(),
            bytes: 0,
            max_rows,
            max_bytes,
            total: 0,
            truncated: false,
            stop_when_full,
            stopped: false,
            summaries: false,
        }
    }

    /// Takes the rows of a result that was not streamed.
    pub(crate) fn feed(&mut self, columns: &[String], rows: Vec<Vec<ResultValue>>) {
        let _ = RowSink::columns(self, columns);
        for r in rows {
            if self.row(r).is_err() {
                break;
            }
        }
    }

    /// The text for the model: `{"columns","rows"}`, with `"truncated"` and a hint when
    /// rows were left out, the update counts that are not zero, and the plan of `EXPLAIN`
    /// and `PROFILE`. `extra` fields come first.
    pub(crate) fn render(
        self,
        stats: Option<&QueryStats>,
        plan: Option<&PlanDescription>,
        extra: Vec<(&str, Json)>,
    ) -> String {
        let mut out: Vec<(&str, Json)> = extra;
        out.push(("columns", Json::Array(self.columns.into_iter().map(Json::String).collect())));
        let shown = self.rows.len();
        out.push(("rows", Json::Array(self.rows)));
        if self.truncated {
            out.push(("truncated", Json::Bool(true)));
            out.push(("shown", Json::Int(shown as i64)));
            if !self.stopped {
                out.push(("rowCount", Json::Int(self.total as i64)));
            }
            out.push((
                "hint",
                string(format!(
                    "only the first {shown} rows fit (at most {} rows, {} KiB); use LIMIT, aggregate with count(*) \
                     or collect(), or return fewer properties",
                    self.max_rows,
                    self.max_bytes / 1024
                )),
            ));
        }
        if self.summaries {
            out.push(("seriesHint", string(SERIES_HINT)));
        }
        let (stats, plan) = stats_and_plan(stats, plan);
        if let Some(s) = stats {
            out.push(("stats", s));
        }
        if let Some(p) = plan {
            out.push(("plan", p));
        }
        // Keys in this order, not sorted: rows before the hint and the plan.
        let mut text = String::from("{");
        for (i, (k, v)) in out.iter().enumerate() {
            if i > 0 {
                text.push(',');
            }
            json::write_str(&mut text, k);
            text.push(':');
            super::rpc::write(&mut text, v);
        }
        text.push('}');
        text
    }
}

impl RowSink for Capped {
    fn columns(&mut self, columns: &[String]) -> graphbuff::Result<()> {
        self.columns = columns.to_vec();
        Ok(())
    }

    fn row(&mut self, mut row: Vec<ResultValue>) -> graphbuff::Result<()> {
        self.total += 1;
        if !self.truncated {
            let summaries = row.iter_mut().fold(false, |any, v| summarize(v) | any);
            let mut text = String::new();
            json::write_row_checked(&mut text, &row)?;
            let value = compact(json::parse(&text).unwrap_or(Json::Null));
            let len = encode(&value).len() + 1;
            if self.rows.len() >= self.max_rows || self.bytes + len > self.max_bytes {
                self.truncated = true;
            } else {
                self.bytes += len;
                self.rows.push(value);
                self.summaries |= summaries;
            }
        }
        if self.truncated && self.stop_when_full {
            self.stopped = true;
            return Err(Error::Cancelled("the result reached its size limit".into()));
        }
        Ok(())
    }
}

/// Replaces every long series in `v` by its [`summary`], and tells whether there are any.
/// Done on the values, not on their JSON: a long series is never written out, and a map that
/// looks like one is left alone.
fn summarize(v: &mut ResultValue) -> bool {
    // Series are stored as properties, but never in a list or map there.
    let properties = |m: &mut BTreeMap<String, Value>| {
        let mut any = false;
        for v in m.values_mut() {
            if let Value::Series(s) = v
                && is_long(s)
            {
                *v = summary(s, Value::string, Value::Int, Value::list, Value::map);
                any = true;
            }
        }
        any
    };
    let mut any = false;
    match v {
        ResultValue::Series(s) if is_long(s) => {
            *v = summary(
                s,
                |s| ResultValue::String(s.into()),
                ResultValue::Int,
                ResultValue::List,
                ResultValue::Map,
            );
            any = true;
        }
        ResultValue::List(items) => items.iter_mut().for_each(|v| any |= summarize(v)),
        ResultValue::Map(m) => m.values_mut().for_each(|v| any |= summarize(v)),
        ResultValue::Node(n) => any = properties(&mut n.properties),
        ResultValue::Relationship(r) => any = properties(&mut r.properties),
        ResultValue::Path(p) => {
            p.nodes
                .iter_mut()
                .for_each(|n| any |= properties(&mut n.properties));
            p.relationships
                .iter_mut()
                .for_each(|r| any |= properties(&mut r.properties));
        }
        _ => {}
    }
    any
}

fn is_long(s: &Series) -> bool {
    s.len() * s.names().len() > MAX_SERIES_VALUES
}

/// `{"$type":"series","points":N,"first":TIME,"last":TIME,"columns":[NAME…]}`, with `"zone"`
/// if the series has one. The last arguments make a value of either type: a [`Value`] or a
/// [`ResultValue`].
fn summary<V>(
    s: &Series,
    string: impl Fn(String) -> V,
    int: impl Fn(i64) -> V,
    list: impl Fn(Vec<V>) -> V,
    map: impl Fn(BTreeMap<String, V>) -> V,
) -> V {
    let mut m = BTreeMap::from([
        ("$type".to_string(), string("series".into())),
        ("points".to_string(), int(s.len() as i64)),
        (
            "columns".to_string(),
            list(s.names().iter().map(|n| string(n.to_string())).collect()),
        ),
    ]);
    for (key, time) in [("first", s.first_time()), ("last", s.last_time())] {
        // Every `i64` of nanoseconds is a date-time.
        if let Some(t) = time.and_then(|t| Temporal::from_epoch_nanos(t.into()).ok()) {
            m.insert(key.to_string(), string(t.to_string()));
        }
    }
    if let Some(z) = s.zone() {
        m.insert("zone".to_string(), string(z.name().to_string()));
    }
    map(m)
}

/// `v` with long number lists replaced by `"<vector N>"` and long strings cut.
pub(crate) fn compact(v: Json) -> Json {
    match v {
        Json::Array(items) if items.len() > MAX_NUMBERS && items.iter().all(|x| matches!(x, Json::Int(_) | Json::Float(_))) => {
            string(format!("<vector {}>", items.len()))
        }
        Json::Array(items) => Json::Array(items.into_iter().map(compact).collect()),
        Json::Object(m) => Json::Object(m.into_iter().map(|(k, v)| (k, compact(v))).collect()),
        Json::String(s) if s.len() > MAX_STRING => {
            let mut end = MAX_STRING;
            while !s.is_char_boundary(end) {
                end -= 1;
            }
            string(format!("{}…[cut: {} bytes in all]", &s[..end], s.len()))
        }
        other => other,
    }
}

/// The update counts that are not zero, and the plan, as JSON.
fn stats_and_plan(stats: Option<&QueryStats>, plan: Option<&PlanDescription>) -> (Option<Json>, Option<Json>) {
    let mut text = String::new();
    json::write_result_head(&mut text, &[]);
    json::write_result_tail(&mut text, &stats.cloned().unwrap_or_default(), plan);
    let Ok(Json::Object(mut m)) = json::parse(&text) else { return (None, None) };
    let stats = match m.remove("stats") {
        Some(Json::Object(s)) => {
            let nonzero: std::collections::BTreeMap<String, Json> =
                s.into_iter().filter(|(k, v)| k != "containsUpdates" && !matches!(v, Json::Int(0))).collect();
            (!nonzero.is_empty()).then_some(Json::Object(nonzero))
        }
        _ => None,
    };
    (stats, m.remove("plan"))
}

/// An error for the model: its code and message.
pub(crate) fn error_text(e: &Error) -> String {
    let mut text = e.to_string();
    if let Error::Syntax { .. } = e {
        text.push_str(
            "\nGraphBuff supports most of Cypher 5. Not supported: quantified path patterns ((a)-[:R]->{1,3}(b): \
             write (a)-[:R*1..3]->(b)) and SHORTEST k / ALL SHORTEST / ANY selectors (use shortestPath() or \
             allShortestPaths()).",
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use graphbuff::{NodeData, NodeId, PathData, RelData, RelId, SeriesBuilder, Tz};

    use super::*;

    /// `points` minutes of `columns` columns.
    fn series(points: usize, columns: &[&str], zone: Option<&str>) -> Series {
        let mut b = SeriesBuilder::new(columns.iter().copied())
            .unwrap()
            .zone(zone.and_then(Tz::find));
        for i in 0..points {
            b.push(i as i64 * 60_000_000_000, &vec![i as f64; columns.len()])
                .unwrap();
        }
        b.finish().unwrap()
    }

    /// The rows of the text for the model, given one row of `v`.
    fn shown(v: ResultValue) -> String {
        let mut c = Capped::new(10, 1 << 20, true);
        c.feed(&["v".into()], vec![vec![v]]);
        let text = c.render(None, None, Vec::new());
        let hint = format!(r#"]],"seriesHint":"{SERIES_HINT}"}}"#);
        let rows = text.strip_prefix(r#"{"columns":["v"],"rows":[["#);
        let rows = rows.and_then(|t| t.strip_suffix(&hint).or(t.strip_suffix("]]}")));
        let rows = rows.unwrap_or_else(|| panic!("{text}")).to_string();
        let summary = rows.contains(r#""points":"#);
        assert_eq!(text.contains("seriesHint"), summary, "{text}");
        rows
    }

    #[test]
    fn long_series_are_summaries_and_short_ones_whole() {
        let show = |s: Series| shown(ResultValue::Series(s.into()));
        assert_eq!(
            show(series(0, &["v"], None)),
            r#"{"$type":"series","columns":{"v":[]},"times":[]}"#
        );
        assert_eq!(
            show(series(1, &["v"], Some("Europe/Prague"))),
            r#"{"$type":"series","columns":{"v":[0.0]},"times":["1970-01-01T00:00Z"],"zone":"Europe/Prague"}"#
        );
        // 16 values, in one column or two, are the most shown.
        assert!(show(series(16, &["v"], None)).contains("times"));
        assert!(show(series(8, &["b", "a"], None)).contains("times"));
        assert_eq!(
            show(series(17, &["v"], None)),
            r#"{"$type":"series","columns":["v"],"first":"1970-01-01T00:00Z","last":"1970-01-01T00:16Z","points":17}"#
        );
        // The columns in the order of the series.
        assert_eq!(
            show(series(100_000, &["open", "close"], Some("Europe/Prague"))),
            r#"{"$type":"series","columns":["open","close"],"first":"1970-01-01T00:00Z","last":"1970-03-11T10:39Z","points":100000,"zone":"Europe/Prague"}"#
        );
    }

    #[test]
    fn long_series_are_summaries_at_any_depth() {
        let s = std::sync::Arc::new(series(5000, &["v"], None));
        let summary = shown(ResultValue::Series(s.clone()));
        let properties = BTreeMap::from([("p".to_string(), Value::Series(s.clone()))]);
        let node = NodeData {
            id: NodeId(1),
            labels: vec![],
            properties: properties.clone(),
        };
        let rel = RelData {
            id: RelId(1),
            rel_type: "R".into(),
            start: NodeId(1),
            end: NodeId(1),
            properties,
        };
        let path = PathData {
            nodes: vec![node.clone(), node.clone()],
            relationships: vec![rel.clone()],
        };
        let deep = ResultValue::Map(BTreeMap::from([(
            "a".into(),
            ResultValue::List(vec![ResultValue::Series(s)]),
        )]));
        for (v, times) in [
            (ResultValue::List(vec![deep.clone(), deep]), 2),
            (ResultValue::Node(node), 1),
            (ResultValue::Relationship(rel), 1),
            (ResultValue::Path(path), 3),
        ] {
            let text = shown(v);
            assert_eq!(text.matches(&summary).count(), times, "{text}");
            assert!(!text.contains("times") && text.len() < 1000, "{text}");
        }
    }

    #[test]
    fn a_map_that_looks_like_a_series_is_left_alone() {
        let list = |v: ResultValue| ResultValue::List(vec![v; 20]);
        let map = ResultValue::Map(BTreeMap::from([
            ("$type".to_string(), ResultValue::String("series".into())),
            ("times".to_string(), list(ResultValue::String("t".into()))),
            ("columns".to_string(), ResultValue::Map(BTreeMap::new())),
        ]));
        let times = vec![r#""t""#; 20].join(",");
        assert_eq!(
            shown(map),
            format!(r#"{{"$type":"series","columns":{{}},"times":[{times}]}}"#)
        );
    }

    #[test]
    fn caps_and_compaction() {
        let row = |i: i64| vec![ResultValue::Int(i), ResultValue::String("x".into())];
        let mut c = Capped::new(2, 1 << 20, true);
        RowSink::columns(&mut c, &["n".into(), "s".into()]).unwrap();
        c.row(row(1)).unwrap();
        c.row(row(2)).unwrap();
        assert!(c.row(row(3)).is_err());
        assert!(c.stopped && c.truncated);
        let text = c.render(None, None, Vec::new());
        assert!(text.starts_with(r#"{"columns":["n","s"],"rows":[[1,"x"],[2,"x"]],"truncated":true,"shown":2,"hint":"#), "{text}");
        assert!(!text.contains("rowCount"));

        // A write is not stopped: the rows are counted on.
        let mut c = Capped::new(1, 1 << 20, false);
        c.feed(&["n".into()], (0..5).map(|i| vec![ResultValue::Int(i)]).collect());
        let stats = QueryStats { nodes_created: 5, ..QueryStats::default() };
        let text = c.render(Some(&stats), None, vec![("dryRun", Json::Bool(true))]);
        assert!(text.starts_with(r#"{"dryRun":true,"columns":["n"],"rows":[[0]],"truncated":true,"shown":1,"rowCount":5,"#), "{text}");
        assert!(text.ends_with(r#""stats":{"nodesCreated":5}}"#), "{text}");

        // Bytes.
        let mut c = Capped::new(100, 20, true);
        c.feed(&["s".into()], (0..5).map(|_| vec![ResultValue::String("abcdefgh".into())]).collect());
        assert!(c.render(None, None, Vec::new()).contains(r#""shown":1"#));

        let v = compact(json::parse(&format!("[[{}],[1,2],\"{}\"]", vec!["0.5"; 384].join(","), "é".repeat(3000))).unwrap());
        let Json::Array(a) = v else { panic!() };
        assert_eq!(a[0], string("<vector 384>"));
        assert_eq!(a[1], json::parse("[1,2]").unwrap());
        let Json::String(s) = &a[2] else { panic!() };
        assert!(s.ends_with("…[cut: 6000 bytes in all]") && s.len() < 4200, "{}", s.len());
    }
}
