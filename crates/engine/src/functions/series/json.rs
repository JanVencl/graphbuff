//! `ts.fromJson` and `ts.toJson`: series from and to JSON text.
//!
//! `ts.fromJson` reads the text once, straight into columns of numbers, without a tree of
//! JSON or Cypher values. An object with a `$type` is read twice, as its zone and unit may
//! stand after its times. Nesting deeper than 127 levels is refused, also in parts that are
//! skipped.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;

use graphbuff_core::temporal::{Temporal, TemporalKind};
use graphbuff_core::{Error, Result, Series, SeriesBuilder, Tz, Value};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use super::super::arity;
use super::super::options::Options;
use super::reader::{Reader, UNITS, utc_nanos};
use super::{INTERRUPT_EVERY, TIME_KEY, VALUE_COLUMN};
use crate::json::{parse_error, write_series_in, write_series_time, write_series_value, write_str};

// ---- reading ------------------------------------------------------------------------------

/// `ts.fromJson(text, options)`.
pub(super) fn from_json(args: &[Value], interrupt: &dyn Fn() -> Result<()>) -> Result<Value> {
    const NAME: &str = "ts.fromJson";
    arity(NAME, args, 1, 2)?;
    let options = Options::new(
        NAME,
        &["unit", "timezone", "duplicates", "time", "columns"],
        args.get(1),
    )?;
    let source = Source {
        reader: Reader::new(NAME, &options)?,
        time_key: options.string("time")?.unwrap_or(TIME_KEY),
        columns: options.strings_or_nulls("columns")?,
        interrupt,
        ticks: Cell::new(0),
        failed: RefCell::new(None),
    };
    match &args[0] {
        Value::Null => Ok(Value::Null),
        Value::String(text) => source.read(text),
        o => Err(source.reader.wrong_type("the text", "a string", o)),
    }
}

/// What a text is read with.
struct Source<'a> {
    reader: Reader,
    time_key: &'a str,
    /// The option `columns`.
    columns: Option<Vec<Option<&'a str>>>,
    interrupt: &'a dyn Fn() -> Result<()>,
    /// The elements read so far, to call `interrupt` now and then.
    ticks: Cell<usize>,
    /// The error that ended the reading, if it was not bad JSON.
    failed: RefCell<Option<Error>>,
}

/// A JSON value that is not looked into further.
enum Scalar<'s> {
    Null,
    Bool,
    Int(i64),
    Float(f64),
    Str(&'s str),
    Array,
    Object,
}

impl Scalar<'_> {
    fn name(&self) -> &'static str {
        match self {
            Scalar::Null => "null",
            Scalar::Bool => "a boolean",
            Scalar::Int(_) | Scalar::Float(_) => "a number",
            Scalar::Str(_) => "a string",
            Scalar::Array => "an array",
            Scalar::Object => "an object",
        }
    }
}

/// Where a value stands in the text, as errors show it.
#[derive(Clone, Copy)]
enum Place<'p> {
    /// `[3]`
    Row(usize),
    /// `[3].close`
    Key(usize, &'p str),
    /// `[3][1]`
    Item(usize, usize),
    /// `close`
    List(&'p str),
    /// `close[3]`
    Element(&'p str, usize),
    /// `columns.close`
    Column(&'p str),
    /// `columns.close[3]`
    ColumnElement(&'p str, usize),
}

impl fmt::Display for Place<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Place::Row(row) => write!(f, "[{row}]"),
            Place::Key(row, key) => write!(f, "[{row}].{key}"),
            Place::Item(row, i) => write!(f, "[{row}][{i}]"),
            Place::List(key) => write!(f, "{key}"),
            Place::Element(key, i) => write!(f, "{key}[{i}]"),
            Place::Column(name) => write!(f, "columns.{name}"),
            Place::ColumnElement(name, i) => write!(f, "columns.{name}[{i}]"),
        }
    }
}

impl<'p> Place<'p> {
    /// Element `i` of the list here.
    fn at(self, i: usize) -> Place<'p> {
        match self {
            Place::List(key) => Place::Element(key, i),
            Place::Column(name) => Place::ColumnElement(name, i),
            other => other,
        }
    }
}

impl Source<'_> {
    fn read(mut self, text: &str) -> Result<Value> {
        let mut form = Form::Plain;
        // A cheap look first, as only the form of `ts.toJson` needs its head beforehand.
        if text.trim_start().starts_with('{') && text.contains("\"$type\"") {
            let mut head = Head::default();
            self.parse(
                text,
                HeadSeed {
                    source: &self,
                    head: &mut head,
                },
            )?;
            if let Some(kind) = &head.kind {
                if kind != "series" {
                    let kind = shown(kind);
                    return Err(self
                        .reader
                        .error(format!("a value of `$type` {kind} is not a series")));
                }
                form = Form::Series;
                self.take_head(&head)?;
            }
        }
        let mut table = Table::default();
        if !self.parse(
            text,
            Top {
                source: &self,
                form,
                table: &mut table,
            },
        )? {
            return Ok(Value::Null);
        }
        for column in &table.columns {
            self.reader
                .same_length(&column.name, column.values.len(), table.times.len())?;
        }
        (self.interrupt)()?;
        let (names, values): (Vec<String>, Vec<Vec<f64>>) = table
            .columns
            .into_iter()
            .map(|c| (c.name, c.values))
            .unzip();
        let builder = SeriesBuilder::from_columns(names, table.times, values)
            .map_err(|e| self.reader.named(e))?;
        self.reader.finish(self.reader.with_options(builder))
    }

    /// The zone and unit that a series in the form of `ts.toJson` names. The option
    /// `timezone` wins over its zone, but its unit says what its times are.
    fn take_head(&mut self, head: &Head) -> Result<()> {
        if let Some(name) = &head.unit {
            let unit = UNITS.iter().find(|(unit, _)| unit == name);
            let Some((_, nanos)) = unit else {
                return Err(self.reader.error(format!("unknown `unit` {}", shown(name))));
            };
            self.reader.unit = Some(*nanos);
        }
        if let Some(name) = &head.zone {
            let Some(zone) = Tz::find(name) else {
                return Err(self
                    .reader
                    .error(format!("unknown time zone {}", shown(name))));
            };
            self.reader.zone = self.reader.zone.or(Some(zone));
        }
        Ok(())
    }

    fn parse<'t, S: DeserializeSeed<'t>>(&self, text: &'t str, seed: S) -> Result<S::Value> {
        let mut de = serde_json::Deserializer::from_str(text);
        let read = seed.deserialize(&mut de).and_then(|v| de.end().map(|()| v));
        read.map_err(|e| {
            let failed = self.failed.take();
            failed.unwrap_or_else(|| self.reader.error(parse_error(text, &e).to_string()))
        })
    }

    /// `result`, with an error kept aside from those of the parser.
    fn check<T, E: de::Error>(&self, result: Result<T>) -> Result<T, E> {
        result.map_err(|e| {
            *self.failed.borrow_mut() = Some(e);
            E::custom("the content is wrong")
        })
    }

    /// Counts an element, and calls `interrupt` now and then.
    fn tick<E: de::Error>(&self) -> Result<(), E> {
        let ticks = self.ticks.get();
        self.ticks.set(ticks.wrapping_add(1));
        match ticks.is_multiple_of(INTERRUPT_EVERY) {
            true => self.check((self.interrupt)()),
            false => Ok(()),
        }
    }

    fn wrong(&self, place: impl fmt::Display, expected: &str, got: &Scalar<'_>) -> Error {
        Error::Type(format!(
            "ts.fromJson(): `{place}` must be {expected}, not {}",
            got.name()
        ))
    }

    /// The number in `v`: NaN for null. Strings of numbers count.
    fn value(&self, v: Scalar<'_>, place: Place<'_>) -> Result<f64> {
        match v {
            Scalar::Null => Ok(f64::NAN),
            Scalar::Int(n) => Ok(n as f64),
            Scalar::Float(f) => Ok(f),
            Scalar::Str(s) => parse_number(s).ok_or_else(|| {
                Error::Type(format!(
                    "ts.fromJson(): `{place}` must be a number or null, not {} (option `columns` picks the columns)",
                    shown(s)
                ))
            }),
            o => Err(self.wrong(place, "a number or null", &o)),
        }
    }

    /// The time in `v`, in nanoseconds since the epoch.
    fn time(&self, v: Scalar<'_>, place: Place<'_>) -> Result<i64> {
        let at = || place.to_string();
        let nanos = match v {
            Scalar::Int(n) => i128::from(n) * self.reader.unit_nanos("a number", at)?,
            // By its shortest decimal form, which is what the text had unless that has more
            // digits than a float.
            Scalar::Float(f) => {
                let unit = self.reader.unit_nanos("a number", at)?;
                decimal_nanos(&f.to_string(), unit)
            }
            Scalar::Str(s) if self.reader.unit.is_some() && is_decimal(s) => {
                decimal_nanos(s, self.reader.unit_nanos("a number", at)?)
            }
            Scalar::Str(s) => self.text_time(s)?.ok_or_else(|| {
                self.reader.error(format!(
                    "`{place}` is not an ISO 8601 date or date-time: {}",
                    shown(s)
                ))
            })?,
            o => return Err(self.wrong(place, "a time (a number or a string)", &o)),
        };
        self.reader.in_range(nanos, at)
    }

    /// The instant of an ISO 8601 date or date-time, local without an offset or zone;
    /// `None` if it is not one.
    fn text_time(&self, s: &str) -> Result<Option<i128>> {
        if let Ok(Temporal::LocalDateTime { days, nanos }) =
            Temporal::parse(TemporalKind::LocalDateTime, s)
        {
            return self.reader.local(days, nanos).map(Some);
        }
        Ok(Temporal::parse(TemporalKind::DateTime, s)
            .ok()
            .map(|t| utc_nanos(&t)))
    }

    /// The columns that an object's keys give, from the option; `None` for all keys.
    fn named_columns(&self) -> Result<Option<Vec<&str>>> {
        let Some(columns) = &self.columns else {
            return Ok(None);
        };
        if columns.contains(&Some(self.time_key)) {
            let key = self.time_key;
            return Err(self
                .reader
                .error(format!("option `columns` has the time key `{key}`")));
        }
        let names: Option<Vec<&str>> = columns.iter().copied().collect();
        names.map(Some).ok_or_else(|| {
            self.reader.error(
                "option `columns` has a null, which only passes over elements of arrays".into(),
            )
        })
    }

    /// What the elements of an array row are.
    fn array_slots(&self) -> Result<Vec<Slot>> {
        let Some(columns) = &self.columns else {
            return Ok(vec![Slot::Time, Slot::Column(0)]);
        };
        let mut next = 0;
        let mut slots: Vec<Slot> = columns
            .iter()
            .map(|name| match name {
                None => Slot::Skip,
                Some(name) if *name == self.time_key => Slot::Time,
                Some(_) => {
                    next += 1;
                    Slot::Column(next - 1)
                }
            })
            .collect();
        match slots.iter().filter(|s| matches!(s, Slot::Time)).count() {
            0 => slots.insert(0, Slot::Time),
            1 => {}
            _ => {
                let key = self.time_key;
                return Err(self
                    .reader
                    .error(format!("option `columns` has the time key `{key}` twice")));
            }
        }
        Ok(slots)
    }

    /// The columns that array rows give, from the option.
    fn array_columns(&self) -> Vec<&str> {
        match &self.columns {
            None => vec![VALUE_COLUMN],
            Some(columns) => columns
                .iter()
                .flatten()
                .copied()
                .filter(|c| *c != self.time_key)
                .collect(),
        }
    }
}

/// `s` in quotes for an error, cut if long.
fn shown(s: &str) -> String {
    match s.char_indices().nth(40) {
        Some((end, _)) => format!("'{}…'", &s[..end]),
        None => format!("'{s}'"),
    }
}

/// The number that a string holds: in digits, or `NaN`, `Infinity` and `-Infinity`, which
/// JSON has no numbers for.
fn parse_number(s: &str) -> Option<f64> {
    match s {
        "NaN" => Some(f64::NAN),
        "Infinity" => Some(f64::INFINITY),
        "-Infinity" => Some(f64::NEG_INFINITY),
        // Rust also reads names such as `inf`.
        _ if s.bytes().any(|b| b.is_ascii_digit()) => {
            s.parse().ok().filter(|f: &f64| f.is_finite())
        }
        _ => None,
    }
}

/// Whether `s` is a decimal number without an exponent.
fn is_decimal(s: &str) -> bool {
    let digits = s.strip_prefix(['-', '+']).unwrap_or(s);
    digits.starts_with(|c: char| c.is_ascii_digit())
        && digits.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && digits.bytes().filter(|b| *b == b'.').count() <= 1
}

/// The decimal number `s` ([`is_decimal`]) times `unit`, rounded to an integer; beyond the
/// range of `i64`, some number beyond it.
fn decimal_nanos(s: &str, unit: i128) -> i128 {
    const FRACTION: usize = 18;
    let digits = s.trim_start_matches(['-', '+']);
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    let whole = whole.trim_start_matches('0');
    if whole.len() > 19 {
        return i128::MAX;
    }
    let number = |s: &str| s.bytes().fold(0, |n, b| n * 10 + i128::from(b - b'0'));
    let kept = &fraction[..fraction.len().min(FRACTION)];
    let scale = 10_i128.pow(kept.len() as u32);
    let nanos = number(whole) * unit + (number(kept) * unit + scale / 2) / scale;
    if s.starts_with('-') { -nanos } else { nanos }
}

/// The points read, column by column.
#[derive(Default)]
struct Table {
    times: Vec<i64>,
    columns: Vec<Column>,
    /// The columns by name.
    index: HashMap<String, usize>,
}

struct Column {
    name: String,
    /// The values up to the last one read: a row may have none.
    values: Vec<f64>,
    /// Whether the text has the column as a list.
    read: bool,
}

impl Table {
    /// Adds columns with these names. (The series refuses one named twice.)
    fn add(&mut self, names: &[&str]) {
        for name in names {
            self.index.insert(name.to_string(), self.columns.len());
            self.columns.push(Column {
                name: name.to_string(),
                values: Vec::new(),
                read: false,
            });
        }
    }

    /// Sets the value of `column` in row `row`; the rows before it that have none are gaps.
    fn set(&mut self, column: usize, row: usize, value: f64) {
        let values = &mut self.columns[column].values;
        values.resize(values.len().max(row), f64::NAN);
        match values.get_mut(row) {
            Some(v) => *v = value, // a key that comes twice
            None => values.push(value),
        }
    }

    fn sort_by_name(&mut self) {
        self.columns.sort_by(|a, b| a.name.cmp(&b.name));
    }
}

/// What a key or an element of a row is.
#[derive(Clone, Copy)]
enum Slot {
    Time,
    Column(usize),
    Skip,
}

/// Visitor methods for the kinds of value given, all of which go to `$handle`.
macro_rules! scalars {
    ($handle:ident: $($kind:ident)*) => { $(scalars!(@$kind $handle);)* };
    (@scalar $handle:ident) => {
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            self.$handle(Scalar::Null)
        }
        fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
            self.$handle(Scalar::Bool)
        }
        fn visit_i64<E: de::Error>(self, n: i64) -> Result<Self::Value, E> {
            self.$handle(Scalar::Int(n))
        }
        fn visit_u64<E: de::Error>(self, n: u64) -> Result<Self::Value, E> {
            self.$handle(i64::try_from(n).map_or(Scalar::Float(n as f64), Scalar::Int))
        }
        fn visit_f64<E: de::Error>(self, f: f64) -> Result<Self::Value, E> {
            self.$handle(Scalar::Float(f))
        }
        fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
            self.$handle(Scalar::Str(s))
        }
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON value")
        }
    };
    (@array $handle:ident) => {
        fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
            self.$handle(Scalar::Array)
        }
    };
    (@object $handle:ident) => {
        fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
            self.$handle(Scalar::Object)
        }
    };
}

/// A seed for a visitor that takes any kind of value.
macro_rules! any_seed {
    ([$($generics:tt)*] $name:ty => $value:ty) => {
        impl<'de, $($generics)*> DeserializeSeed<'de> for $name {
            type Value = $value;

            fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                d.deserialize_any(self)
            }
        }
    };
}

/// One value, converted by `read`, which fails on arrays and objects.
struct Single<'s, F> {
    source: &'s Source<'s>,
    read: F,
}

impl<T, F: FnOnce(Scalar<'_>) -> Result<T>> Single<'_, F> {
    fn handle<E: de::Error>(self, v: Scalar<'_>) -> Result<T, E> {
        self.source.check((self.read)(v))
    }
}

impl<'de, T, F: FnOnce(Scalar<'_>) -> Result<T>> Visitor<'de> for Single<'_, F> {
    type Value = T;
    scalars!(handle: scalar array object);
}

any_seed!([T, F: FnOnce(Scalar<'_>) -> Result<T>] Single<'_, F> => T);

/// A list at `place`, its elements converted by `read`.
struct List<'s, F> {
    source: &'s Source<'s>,
    place: Place<'s>,
    read: F,
}

impl<F> List<'_, F> {
    fn wrong<T, E: de::Error>(self, v: Scalar<'_>) -> Result<T, E> {
        self.source
            .check(Err(self.source.wrong(self.place, "an array", &v)))
    }
}

impl<'de, 's, T, F: Fn(Scalar<'_>, Place<'s>) -> Result<T>> Visitor<'de> for List<'s, F> {
    type Value = Vec<T>;
    scalars!(wrong: scalar object);

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
        let mut out = Vec::new();
        loop {
            self.source.tick()?;
            let place = self.place.at(out.len());
            let element = Single {
                source: self.source,
                read: |v: Scalar<'_>| (self.read)(v, place),
            };
            match seq.next_element_seed(element)? {
                Some(v) => out.push(v),
                None => return Ok(out),
            }
        }
    }
}

any_seed!(['s, T, F: Fn(Scalar<'_>, Place<'s>) -> Result<T>] List<'s, F> => Vec<T>);

/// Passes over a value.
struct Skip<'s>(&'s Source<'s>);

impl Skip<'_> {
    fn done<E>(self, _: Scalar<'_>) -> Result<(), E> {
        Ok(())
    }
}

impl<'de> Visitor<'de> for Skip<'_> {
    type Value = ();
    scalars!(done: scalar);

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Skip(self.0))?.is_some() {
            self.0.tick()?;
        }
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key_seed(Skip(self.0))?.is_some() {
            map.next_value_seed(Skip(self.0))?;
            self.0.tick()?;
        }
        Ok(())
    }
}

any_seed!([] Skip<'_> => ());

/// What a series in the form of `ts.toJson` says besides its points.
#[derive(Default)]
struct Head {
    kind: Option<String>,
    zone: Option<String>,
    unit: Option<String>,
}

/// Reads the [`Head`] of an object, and passes over the rest.
struct HeadSeed<'s, 'h> {
    source: &'s Source<'s>,
    head: &'h mut Head,
}

impl HeadSeed<'_, '_> {
    fn none<E>(self, _: Scalar<'_>) -> Result<(), E> {
        Ok(())
    }
}

impl<'de> Visitor<'de> for HeadSeed<'_, '_> {
    type Value = ();
    scalars!(none: scalar array);

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            let member = match key.as_str() {
                "$type" => &mut self.head.kind,
                "zone" => &mut self.head.zone,
                "unit" => &mut self.head.unit,
                _ => {
                    map.next_value_seed(Skip(self.source))?;
                    continue;
                }
            };
            *member = map.next_value_seed(OptionalText(self.source))?;
        }
        Ok(())
    }
}

any_seed!([] HeadSeed<'_, '_> => ());

/// A string; `None` for any other value, which is passed over.
struct OptionalText<'s>(&'s Source<'s>);

impl OptionalText<'_> {
    fn text<E>(self, v: Scalar<'_>) -> Result<Option<String>, E> {
        Ok(match v {
            Scalar::Str(s) => Some(s.to_string()),
            _ => None,
        })
    }
}

impl<'de> Visitor<'de> for OptionalText<'_> {
    type Value = Option<String>;
    scalars!(text: scalar);

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Option<String>, A::Error> {
        Skip(self.0).visit_seq(seq).map(|()| None)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Option<String>, A::Error> {
        Skip(self.0).visit_map(map).map(|()| None)
    }
}

any_seed!([] OptionalText<'_> => Option<String>);

/// Which kind of object the text is, if it is one.
enum Form {
    /// A list per key.
    Plain,
    /// The form of `ts.toJson`.
    Series,
}

/// The whole text. Gives `false` if it holds no series: null, or no rows and no `columns`.
struct Top<'s, 't> {
    source: &'s Source<'s>,
    form: Form,
    table: &'t mut Table,
}

impl Top<'_, '_> {
    fn scalar<E: de::Error>(self, v: Scalar<'_>) -> Result<bool, E> {
        if matches!(v, Scalar::Null) {
            return Ok(false);
        }
        let message = format!(
            "ts.fromJson(): the JSON must be an array or an object, not {}",
            v.name()
        );
        self.source.check(Err(Error::Type(message)))
    }

    /// An object of lists, one of them the times.
    fn lists<'de, A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        let (source, table) = (self.source, self.table);
        let named = source.check(source.named_columns())?;
        table.add(named.as_deref().unwrap_or_default());
        let mut times = None;
        while let Some(key) = map.next_key::<String>()? {
            if key == source.time_key {
                let place = Place::List(&key);
                times = Some(map.next_value_seed(List {
                    source,
                    place,
                    read: |v: Scalar<'_>, at: Place<'_>| source.time(v, at),
                })?);
                continue;
            }
            if named.is_some() && !table.index.contains_key(&key) {
                map.next_value_seed(Skip(source))?;
                continue;
            }
            let place = Place::List(&key);
            let values = map.next_value_seed(List {
                source,
                place,
                read: |v: Scalar<'_>, at: Place<'_>| source.value(v, at),
            })?;
            let column = source.check(column(source, table, &key))?;
            table.columns[column].values = values;
            table.columns[column].read = true;
        }
        let Some(times) = times else {
            let key = source.time_key;
            let message =
                format!("the object has no key `{key}` (option `time` names the time key)");
            return source.check(Err(source.reader.error(message)));
        };
        table.times = times;
        if named.is_none() {
            table.sort_by_name();
        }
        source.check(fill(source, table))?;
        Ok(true)
    }

    /// The form of `ts.toJson`.
    fn series<'de, A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        let (source, table) = (self.source, self.table);
        let named = source.check(source.series_columns())?;
        table.add(named.as_deref().unwrap_or_default());
        let mut times = None;
        let mut columns = false;
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "times" => {
                    let place = Place::List("times");
                    times = Some(map.next_value_seed(List {
                        source,
                        place,
                        read: |v: Scalar<'_>, at: Place<'_>| source.time(v, at),
                    })?);
                }
                "columns" => {
                    map.next_value_seed(SeriesColumns {
                        source,
                        table,
                        named: named.is_some(),
                    })?;
                    columns = true;
                }
                _ => map.next_value_seed(Skip(source))?,
            }
        }
        let (Some(times), true) = (times, columns) else {
            let message = "a value of `$type` 'series' needs `times` and `columns`".to_string();
            return source.check(Err(source.reader.error(message)));
        };
        table.times = times;
        source.check(fill(source, table))?;
        Ok(true)
    }
}

/// Ends the columns that are not lists of the text, such as those that only the option
/// names, with gaps.
fn fill(source: &Source<'_>, table: &mut Table) -> Result<()> {
    for column in table.columns.iter_mut().filter(|c| !c.read) {
        column.values.resize(table.times.len(), f64::NAN);
        (source.interrupt)()?;
    }
    Ok(())
}

/// The column of `table` named `name`, added if there is none.
fn column(source: &Source<'_>, table: &mut Table, name: &str) -> Result<usize> {
    if let Some(column) = table.index.get(name) {
        return Ok(*column);
    }
    // Each new column takes a value per row, so that many of them take far more memory than
    // the text.
    (source.interrupt)()?;
    table.add(&[name]);
    Ok(table.columns.len() - 1)
}

impl<'de> Visitor<'de> for Top<'_, '_> {
    type Value = bool;
    scalars!(scalar: scalar);

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let (source, table) = (self.source, self.table);
        let mut kind = Rows::Unknown;
        while let Some(()) = seq.next_element_seed(Row {
            source,
            table,
            kind: &mut kind,
        })? {
            source.tick()?;
        }
        match kind {
            // Nothing tells the columns but the option.
            Rows::Unknown if source.columns.is_none() => return Ok(false),
            Rows::Unknown => table.add(&source.array_columns()),
            Rows::Objects { named } => {
                if table.columns.is_empty() && !named {
                    let key = source.time_key;
                    let message = format!("the objects have no column, only the time key `{key}`");
                    return source.check(Err(source.reader.error(message)));
                }
                if !named {
                    table.sort_by_name();
                }
            }
            Rows::Arrays { .. } => {}
        }
        source.check(fill(source, table))?;
        Ok(true)
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<bool, A::Error> {
        match self.form {
            Form::Plain => self.lists(map),
            Form::Series => self.series(map),
        }
    }
}

any_seed!([] Top<'_, '_> => bool);

impl Source<'_> {
    /// As [`Self::named_columns`], for the form of `ts.toJson`, which has no time key.
    fn series_columns(&self) -> Result<Option<Vec<&str>>> {
        match &self.columns {
            Some(columns) if !columns.contains(&None) => {
                Ok(Some(columns.iter().flatten().copied().collect()))
            }
            _ => self.named_columns(),
        }
    }
}

/// The `columns` of the form of `ts.toJson`: a list per name.
struct SeriesColumns<'s, 't> {
    source: &'s Source<'s>,
    table: &'t mut Table,
    /// Whether the option names the columns.
    named: bool,
}

impl SeriesColumns<'_, '_> {
    fn wrong<E: de::Error>(self, v: Scalar<'_>) -> Result<(), E> {
        self.source
            .check(Err(self.source.wrong("columns", "an object", &v)))
    }
}

impl<'de> Visitor<'de> for SeriesColumns<'_, '_> {
    type Value = ();
    scalars!(wrong: scalar array);

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let (source, table) = (self.source, self.table);
        while let Some(name) = map.next_key::<String>()? {
            if self.named && !table.index.contains_key(&name) {
                map.next_value_seed(Skip(source))?;
                continue;
            }
            let place = Place::Column(&name);
            let values = map.next_value_seed(List {
                source,
                place,
                read: |v: Scalar<'_>, at: Place<'_>| source.value(v, at),
            })?;
            let column = source.check(column(source, table, &name))?;
            table.columns[column].values = values;
            table.columns[column].read = true;
        }
        Ok(())
    }
}

any_seed!([] SeriesColumns<'_, '_> => ());

/// What the rows of a list are, by the first one.
enum Rows {
    Unknown,
    Objects {
        /// Whether the option names the columns.
        named: bool,
    },
    Arrays {
        slots: Vec<Slot>,
    },
}

/// One row of a list, added to `table`.
struct Row<'s, 't> {
    source: &'s Source<'s>,
    table: &'t mut Table,
    kind: &'t mut Rows,
}

impl Row<'_, '_> {
    fn wrong<E: de::Error>(self, v: Scalar<'_>) -> Result<(), E> {
        let expected = match self.kind {
            Rows::Unknown => "an object or an array",
            Rows::Objects { .. } => "an object, as the first",
            Rows::Arrays { .. } => "an array, as the first",
        };
        let place = Place::Row(self.table.times.len());
        self.source
            .check(Err(self.source.wrong(place, expected, &v)))
    }
}

impl<'de> Visitor<'de> for Row<'_, '_> {
    type Value = ();
    scalars!(wrong: scalar);

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let (source, row) = (self.source, self.table.times.len());
        if matches!(self.kind, Rows::Unknown) {
            let names = source.check(source.named_columns())?;
            self.table.add(names.as_deref().unwrap_or_default());
            *self.kind = Rows::Objects {
                named: names.is_some(),
            };
        }
        let Rows::Objects { named } = *self.kind else {
            return self.wrong(Scalar::Object);
        };
        let table = self.table;
        let mut time = None;
        let mut next = 0;
        while let Some(slot) = map.next_key_seed(Key {
            source,
            table,
            named,
            next,
        })? {
            match slot {
                Slot::Time => {
                    let place = Place::Key(row, source.time_key);
                    time = Some(map.next_value_seed(Single {
                        source,
                        read: |v: Scalar<'_>| source.time(v, place),
                    })?);
                }
                Slot::Column(column) => {
                    let place = Place::Key(row, &table.columns[column].name);
                    let value = map.next_value_seed(Single {
                        source,
                        read: |v: Scalar<'_>| source.value(v, place),
                    })?;
                    table.set(column, row, value);
                    next = column + 1;
                }
                Slot::Skip => map.next_value_seed(Skip(source))?,
            }
        }
        let Some(time) = time else {
            let key = source.time_key;
            let message =
                format!("`[{row}]` has no key `{key}` (option `time` names the time key)");
            return source.check(Err(source.reader.error(message)));
        };
        table.times.push(time);
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let (source, row) = (self.source, self.table.times.len());
        if matches!(self.kind, Rows::Unknown) {
            let slots = source.check(source.array_slots())?;
            self.table.add(&source.array_columns());
            *self.kind = Rows::Arrays { slots };
        }
        let Rows::Arrays { slots } = &*self.kind else {
            return self.wrong(Scalar::Array);
        };
        let table = self.table;
        let mut time = None;
        for i in 0.. {
            let place = Place::Item(row, i);
            let more = match slots.get(i) {
                Some(Slot::Time) => {
                    time = seq.next_element_seed(Single {
                        source,
                        read: |v: Scalar<'_>| source.time(v, place),
                    })?;
                    time.is_some()
                }
                Some(Slot::Column(column)) => {
                    let read = |v: Scalar<'_>| source.value(v, place);
                    let value = seq.next_element_seed(Single { source, read })?;
                    if let Some(value) = value {
                        table.set(*column, row, value);
                    }
                    value.is_some()
                }
                Some(Slot::Skip) => seq.next_element_seed(Skip(source))?.is_some(),
                None if source.columns.is_some() => {
                    source.tick()?;
                    seq.next_element_seed(Skip(source))?.is_some()
                }
                None => {
                    let read = |_: Scalar<'_>| {
                        Err::<(), _>(source.reader.error(format!(
                            "`[{row}]` has more than a time and a value: option `columns` must name the values"
                        )))
                    };
                    seq.next_element_seed(Single { source, read })?.is_some()
                }
            };
            if !more {
                break;
            }
        }
        let Some(time) = time else {
            return source.check(Err(source.reader.error(format!("`[{row}]` has no time"))));
        };
        table.times.push(time);
        Ok(())
    }
}

any_seed!([] Row<'_, '_> => ());

/// A key of an object row: which column it is, one added unless `named`.
struct Key<'s, 't> {
    source: &'s Source<'s>,
    table: &'t mut Table,
    named: bool,
    /// The column that follows the last one: likely the one, as rows are much alike.
    next: usize,
}

impl<'de> Visitor<'de> for Key<'_, '_> {
    type Value = Slot;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a key")
    }

    fn visit_str<E: de::Error>(self, key: &str) -> Result<Slot, E> {
        if key == self.source.time_key {
            return Ok(Slot::Time);
        }
        if self
            .table
            .columns
            .get(self.next)
            .is_some_and(|c| c.name == key)
        {
            return Ok(Slot::Column(self.next));
        }
        if self.named {
            return Ok(self
                .table
                .index
                .get(key)
                .map_or(Slot::Skip, |c| Slot::Column(*c)));
        }
        self.source
            .check(column(self.source, self.table, key))
            .map(Slot::Column)
    }
}

impl<'de> DeserializeSeed<'de> for Key<'_, '_> {
    type Value = Slot;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Slot, D::Error> {
        d.deserialize_str(self)
    }
}

// ---- writing ------------------------------------------------------------------------------

/// `ts.toJson(series, options)`.
pub(super) fn to_json(args: &[Value], interrupt: &dyn Fn() -> Result<()>) -> Result<Value> {
    const NAME: &str = "ts.toJson";
    arity(NAME, args, 1, 2)?;
    let options = Options::new(NAME, &["shape", "unit", "time"], args.get(1))?;
    let rows = options.choice("shape", &[("series", false), ("rows", true)])?;
    let units: Vec<(&str, (&str, i64))> = UNITS.iter().map(|u| (u.0, *u)).collect();
    let unit = options.choice("unit", &units)?;
    let time_key = options.string("time")?.unwrap_or(TIME_KEY);
    let series = match &args[0] {
        Value::Null => return Ok(Value::Null),
        Value::Series(s) => s,
        o => {
            let got = o.type_name();
            return Err(Error::Type(format!(
                "{NAME}(): the series must be a SERIES, not {got}"
            )));
        }
    };
    let mut out = String::new();
    let written = match rows {
        Some(true) => write_rows(&mut out, series, unit, time_key, interrupt),
        _ => write_series_in(&mut out, series, unit, interrupt),
    };
    written.map_err(|e| match e {
        Error::Runtime(m) => Error::Runtime(format!("{NAME}(): {m}")),
        e => e,
    })?;
    Ok(Value::string(out))
}

/// `[{"time":"2024-01-02T09:00Z","close":101.5}]`.
fn write_rows(
    out: &mut String,
    s: &Series,
    unit: Option<(&str, i64)>,
    time_key: &str,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<()> {
    if s.column_index(time_key).is_some() {
        return Err(Error::Runtime(format!(
            "the series has a column `{time_key}`: option `time` must give the times another key"
        )));
    }
    let key = |name: &str, before: char| {
        let mut key = String::from(before);
        write_str(&mut key, name);
        key + ":"
    };
    let time_key = key(time_key, '{');
    let keys: Vec<String> = s.names().iter().map(|name| key(name, ',')).collect();
    out.push('[');
    for (i, point) in s.points().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if i.is_multiple_of(INTERRUPT_EVERY) {
            interrupt()?;
        }
        out.push_str(&time_key);
        write_series_time(out, point.time(), unit)?;
        for (key, value) in keys.iter().zip(point.values()) {
            out.push_str(key);
            write_series_value(out, value);
        }
        out.push('}');
    }
    out.push(']');
    Ok(())
}

/// Reads text with options that `data`'s first byte picks. A series read is written in every
/// form and must read back the same.
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz(data: &[u8]) {
    let Some((&pick, text)) = data.split_first() else {
        return;
    };
    let Ok(text) = std::str::from_utf8(text) else {
        return;
    };
    let list = |names: &[&str]| Value::list(names.iter().map(|n| Value::from(*n)).collect());
    let mut options = std::collections::BTreeMap::new();
    let mut set = |key: &str, v: Value| options.insert(key.to_string(), v);
    match pick % 4 {
        0 => {}
        1 => drop(set("unit", Value::from("s"))),
        2 => drop(set("unit", Value::from("ms"))),
        _ => drop(set("unit", Value::from("ns"))),
    }
    if pick & 4 != 0 {
        set("timezone", Value::from("Europe/Prague"));
    }
    if pick & 8 != 0 {
        set("time", Value::from("t"));
    }
    match pick >> 4 & 3 {
        0 => {}
        1 => drop(set("columns", list(&["c", "o"]))),
        2 => drop(set("columns", list(&["o", "t", "c"]))),
        _ => drop(set(
            "columns",
            Value::list(vec![Value::Null, Value::from("c")]),
        )),
    }
    let read = |text: &str, options: Value| from_json(&[Value::from(text), options], &|| Ok(()));
    let Ok(Value::Series(series)) = read(text, Value::map(options)) else {
        return;
    };

    let bits = |s: &Series| -> Vec<(i64, Vec<u64>)> {
        let value = |v: f64| if v.is_nan() { u64::MAX } else { v.to_bits() };
        s.points()
            .map(|p| (p.time(), p.values().map(value).collect()))
            .collect()
    };
    let mut time = "time".to_string();
    while series.column_index(&time).is_some() {
        time.push('_');
    }
    for shape in ["series", "rows"] {
        for unit in [Value::Null, Value::from("ns")] {
            let form = [
                ("shape", Value::from(shape)),
                ("unit", unit.clone()),
                ("time", Value::from(&*time)),
            ];
            let form = Value::map(form.map(|(k, v)| (k.to_string(), v)).into());
            let written =
                to_json(&[Value::Series(series.clone()), form], &|| Ok(())).expect("written");
            let Value::String(written) = written else {
                unreachable!("text")
            };
            // The rows do not tell the zone, nor the order of the columns.
            let mut options = std::collections::BTreeMap::new();
            if shape == "rows" {
                let names: Vec<&str> = series.names().iter().map(|n| &**n).collect();
                options.insert("columns".to_string(), list(&names));
                options.insert("time".to_string(), Value::from(&*time));
                options.insert("unit".to_string(), unit);
                options.insert(
                    "timezone".to_string(),
                    series.zone().map_or(Value::Null, |z| Value::from(z.name())),
                );
            }
            let Ok(Value::Series(back)) = read(&written, Value::map(options)) else {
                panic!("{written} is refused")
            };
            assert_eq!(back, series, "{written}");
            assert_eq!(bits(&back), bits(&series), "{written}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_become_nanoseconds() {
        for (text, unit, nanos) in [
            (
                "1704186000.123456789",
                1_000_000_000,
                1_704_186_000_123_456_789,
            ),
            ("-0.5", 1_000, -500),
            ("0.0004", 1_000, 0),
            ("0.0005", 1_000, 1),
            ("-0.0005", 1_000, -1),
            ("+007.", 1, 7),
            ("1.99999999999999999999", 1, 2),
            ("9223372036.854775807", 1_000_000_000, i64::MAX.into()),
            (
                "9223372036.854775808",
                1_000_000_000,
                i128::from(i64::MAX) + 1,
            ),
        ] {
            assert!(is_decimal(text), "{text}");
            assert_eq!(decimal_nanos(text, unit), nanos, "{text}");
        }
        assert!(decimal_nanos(&f64::MAX.to_string(), 1) > i64::MAX.into());
        assert_eq!(
            decimal_nanos(&f64::MIN_POSITIVE.to_string(), 1_000_000_000),
            0
        );
        for text in ["", "-", ".", ".5", "1e3", "1.2.3", "2024-01-02", "--1", "٣"] {
            assert!(!is_decimal(text), "{text}");
        }
    }

    #[test]
    fn strings_of_numbers() {
        for (text, value) in [
            ("101.5", 101.5),
            ("-1e3", -1000.0),
            ("Infinity", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
        ] {
            assert_eq!(parse_number(text), Some(value), "{text}");
        }
        assert!(parse_number("NaN").is_some_and(f64::is_nan));
        for text in [
            "", "inf", "nan", "infinity", "1e400", "1,5", " 1", "0x1", "1_000", "ACME",
        ] {
            assert_eq!(parse_number(text), None, "{text}");
        }
    }
}
