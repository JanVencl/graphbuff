//! The examples of docs/TimeSeries.md, and what its text says about them.

use graphbuff::{Database, json};

fn guide() -> String {
    include_str!("../../../docs/TimeSeries.md").replace("\r\n", "\n")
}

/// The code blocks: their language, their text and that of the block right after them.
fn blocks(guide: &str) -> Vec<(&str, &str, Option<&str>)> {
    let parts: Vec<&str> = guide.split("```").collect();
    assert_eq!(parts.len() % 2, 1, "an open block");
    let block = |i: usize| parts.get(i).and_then(|b| b.split_once('\n'));
    (1..parts.len())
        .step_by(2)
        .map(|i| {
            let (language, text) = block(i).unwrap();
            let after = block(i + 2).filter(|_| parts[i + 1] == "\n");
            (language, text, after.map(|(_, text)| text))
        })
        .collect()
}

fn compact(text: &str) -> String {
    text.split_whitespace().collect()
}

/// The rows as the guide shows them: one after the other, without a list around a single
/// column.
fn shown(db: &Database, query: &str) -> String {
    let result = db.execute(query).unwrap_or_else(|e| panic!("{query}: {e}"));
    let mut text = String::new();
    for row in &result.rows {
        let mut line = String::new();
        json::write_row(&mut line, row);
        text += match row.len() {
            1 => &line[1..line.len() - 1],
            _ => &line,
        };
    }
    compact(&text)
}

/// All `cypher` blocks, one after the other in one database, give the block after them.
#[test]
fn examples() {
    let guide = guide();
    let blocks = blocks(&guide);
    let dir = std::env::temp_dir().join(format!("graphbuff-guide-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (_, csv, _) = blocks.iter().find(|b| b.0 == "csv").expect("a CSV file");
    std::fs::write(dir.join("prices.csv"), csv).unwrap();
    let db = Database::in_memory();
    db.set_import_dir(Some(dir.clone()));
    let mut run = 0;
    for (_, query, after) in blocks.iter().filter(|b| b.0 == "cypher") {
        let expected = after.unwrap_or_else(|| panic!("no result: {query}"));
        assert_eq!(shown(&db, query), compact(expected), "{query}");
        run += 1;
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(run > 25, "{run}");
}

/// Every shape of JSON in the table is read with the options next to it.
#[test]
fn shapes_of_json() {
    let guide = guide();
    let (_, table) = guide.split_once("| Text | Options |").unwrap();
    let rows: Vec<&str> = table
        .lines()
        .skip(2)
        .take_while(|l| l.starts_with('|'))
        .collect();
    assert_eq!(rows.len(), 6);
    let db = Database::in_memory();
    for row in rows {
        let code: Vec<&str> = row.split('`').skip(1).step_by(2).collect();
        let options = code
            .get(1)
            .copied()
            .filter(|o| o.starts_with('{'))
            .unwrap_or("null");
        let first = format!("ts.first(ts.fromJson('{}', {options}))", code[0]);
        let columns = format!("[k IN keys({first}) WHERE k <> 'time' | {first}[k]]");
        let values = if code[0].contains("300") {
            "[101.5,300.0]"
        } else {
            "[101.5]"
        };
        assert_eq!(
            shown(&db, &format!("RETURN {first}.time, {columns}")),
            format!(r#"["2024-01-02T00:00Z",{values}]"#),
            "{row}"
        );
    }
}

/// Statements in the text without an example of their own.
#[test]
fn claims() {
    let db = Database::in_memory();
    let s = "ts.create([date('2024-01-02'), date('2024-01-03')], [1, 2])";
    for (expression, value) in [
        // Points added twice, a gap that is added, and a first point.
        (format!("ts.merge([{s}, {s}]) = {s}"), "true"),
        (format!("ts.values(ts.merge([{s}, ts.create([date('2024-01-03')], [null])]))"), "[1.0,2.0]"),
        (format!("ts.merge([null, {s}]) = {s}"), "true"),
        // Only the zone changes.
        (
            format!("ts.info(ts.merge([{s}], {{timezone: 'Europe/Prague'}})).zone"),
            r#""Europe/Prague""#,
        ),
        (
            format!("ts.times(ts.merge([{s}], {{timezone: 'Europe/Prague'}})) = ts.times({s})"),
            "true",
        ),
        (
            "toString(ts.first(ts.create([date('2024-01-02')], [1], {timezone: 'Europe/Prague'})).time)".into(),
            r#""2024-01-02T00:00+01:00[Europe/Prague]""#,
        ),
        // Points in a list of arrays.
        ("size(split('[[1,2],[3,4],[5,6]]', '],'))".into(), "3"),
    ] {
        assert_eq!(shown(&db, &format!("RETURN {expression}")), value, "{expression}");
    }
    // A series per year, put together.
    let years = format!(
        "UNWIND [1, 0] AS y WITH collect(ts.shift({s}, duration({{years: y}}))) AS years \
         RETURN size(ts.merge(years)), ts.first(ts.merge(years)).value"
    );
    assert_eq!(shown(&db, &years), "[4,1.0]");
    for expression in [format!("{s} * 2"), format!("{s}.close")] {
        assert!(
            db.execute(&format!("RETURN {expression}")).is_err(),
            "{expression}"
        );
    }
    assert!(db.execute(&format!("CREATE (:N {{l: [{s}]}})")).is_err());
}
