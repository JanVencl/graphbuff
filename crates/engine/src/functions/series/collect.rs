//! `ts.collect(time, value, options)`: the aggregate that makes a series of rows.
//!
//! * The rows go straight into columns of numbers.
//! * A null time skips the row, a null value is a gap.
//! * Numbers go into the column `value`, maps into a column per key.

use graphbuff_core::interrupt::{check, room};
use graphbuff_core::{Result, SeriesBuilder, Value};

use super::super::options::Options;
use super::VALUE_COLUMN;
use super::reader::Reader;

const NAME: &str = "ts.collect";

/// The points of one group.
#[derive(Default)]
pub(crate) struct Collector {
    /// The options of the first row, and what they say.
    options: Option<(Value, Reader)>,
    kind: Option<Kind>,
    times: Vec<i64>,
    /// The columns by name, each as long as `times`.
    columns: Vec<(String, Vec<f64>)>,
}

/// What the values are. Nulls do not tell.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Numbers,
    Maps,
}

impl Collector {
    /// Adds the row with the arguments `time`, `value` and `options`.
    pub fn add(&mut self, time: &Value, value: &Value, options: &Value) -> Result<()> {
        let reader = match &mut self.options {
            Some((given, reader)) => {
                if given != options {
                    return Err(
                        reader.error("the options must be the same in all rows of a group".into())
                    );
                }
                reader
            }
            first => {
                let read = Options::new(NAME, &["unit", "timezone", "duplicates"], Some(options))?;
                let reader = Reader::new(NAME, &read)?;
                &mut first.insert((options.clone(), reader)).1
            }
        };
        if time.is_null() {
            return Ok(());
        }
        let time = reader.time(time, || "time".into())?;
        let kind = match value {
            Value::Null => self.kind,
            Value::Map(_) => Some(Kind::Maps),
            Value::Int(_) | Value::Float(_) => Some(Kind::Numbers),
            o => return Err(reader.wrong_type("`value`", "a number, a map or null", o)),
        };
        if self.kind.is_some() && self.kind != kind {
            return Err(reader
                .error("`value` is a number in some rows of a group and a map in others".into()));
        }
        self.kind = kind;

        let points = self.times.len();
        if points == self.times.capacity() {
            let more = points.max(4);
            room::<f64>(more.saturating_mul(1 + self.columns.len()), &check)?;
            self.times.reserve_exact(more);
            self.columns
                .iter_mut()
                .for_each(|(_, c)| c.reserve_exact(more));
        }
        match value {
            Value::Map(values) => {
                // Both are in the order of the names.
                let mut at = 0;
                for (name, v) in values.iter() {
                    let v = reader.value(v, || format!("value.{name}"))?;
                    while self.columns.get(at).is_some_and(|(have, _)| have < name) {
                        self.columns[at].1.push(f64::NAN);
                        at += 1;
                    }
                    if self.columns.get(at).is_none_or(|(have, _)| have != name) {
                        let column = new_column(points, self.times.capacity())?;
                        self.columns.insert(at, (name.clone(), column));
                    }
                    self.columns[at].1.push(v);
                    at += 1;
                }
                for (_, column) in &mut self.columns[at..] {
                    column.push(f64::NAN);
                }
            }
            _ => {
                if kind == Some(Kind::Numbers) && self.columns.is_empty() {
                    let column = new_column(points, self.times.capacity())?;
                    self.columns.push((VALUE_COLUMN.into(), column));
                }
                let v = reader.value(value, || "value".into())?;
                self.columns.iter_mut().for_each(|(_, c)| c.push(v));
            }
        }
        self.times.push(time);
        Ok(())
    }

    /// The series; null without a point, as nothing tells its columns then.
    pub fn finish(mut self) -> Result<Value> {
        let Some((_, reader)) = self.options.filter(|_| !self.times.is_empty()) else {
            return Ok(Value::Null);
        };
        if self.columns.is_empty() {
            if self.kind == Some(Kind::Maps) {
                return Err(
                    reader.error("the maps have no key, so the series has no column".into())
                );
            }
            let points = self.times.len();
            let mut column = new_column(points, points)?;
            column.resize(points, f64::NAN);
            self.columns.push((VALUE_COLUMN.into(), column));
        }
        let (names, columns): (Vec<_>, Vec<_>) = self.columns.into_iter().unzip();
        let builder =
            SeriesBuilder::from_columns(names, self.times, columns).map_err(|e| reader.named(e))?;
        reader.finish(reader.with_options(builder), &check)
    }
}

/// A column with gaps for `points` points, and room for `capacity`.
fn new_column(points: usize, capacity: usize) -> Result<Vec<f64>> {
    room::<f64>(capacity, &check)?;
    let mut column = Vec::with_capacity(capacity);
    column.resize(points, f64::NAN);
    Ok(column)
}
