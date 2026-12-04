//! `UNWIND`, procedure calls, `LOAD CSV` and read-only `CALL` subqueries: steps that
//! turn each input row into the rows they make of it.

use std::sync::Arc;
use super::*;

/// `CALL proc(args) YIELD …`: the procedure's rows per input row.
pub(super) struct ProcedureStep<'a> {
    pub(super) procedure: &'a crate::procedures::Procedure,
    pub(super) args: &'a [Expr],
    pub(super) fields: &'a [(usize, String)],
    pub(super) optional: bool,
    pub(super) in_scope: Scope,
    pub(super) width: usize,
    pub(super) out: std::vec::IntoIter<Row>,
}

impl<'a> Expander<'a> for ProcedureStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, mut row: Row) -> Result<()> {
        row.truncate(self.width);
        let env = Env::new(&self.in_scope, &row);
        let args: Vec<Value> = self.args.iter().map(|a| ex.eval(a, &env)).collect::<Result<_>>()?;
        let ctx = crate::procedures::ProcedureContext {
            store: ex.store(),
            procedures: &ex.procedures,
            accel: ex.accel.as_ref(),
            interrupt: ex.interrupt.as_ref(),
            embedder: ex.embedder.as_ref(),
            writes: None,
        };
        let rows = self.procedure.call(&ctx, &args)?;
        self.out = if self.procedure.signature.outputs.is_empty() {
            vec![row].into_iter()
        } else if self.optional && rows.is_empty() {
            row.extend(self.fields.iter().map(|_| Value::Null));
            vec![row].into_iter()
        } else {
            rows.into_iter()
                .map(|r| {
                    let mut o = row.clone();
                    o.extend(self.fields.iter().map(|(i, _)| r[*i].clone()));
                    o
                })
                .collect::<Vec<_>>()
                .into_iter()
        };
        Ok(())
    }

    fn next_row(&mut self, _: &'a Executor<'_>) -> Result<Option<Row>> {
        Ok(self.out.next())
    }
}

/// `LOAD CSV`: the records of the file named per input row.
pub(super) struct CsvStep<'a> {
    pub(super) url: &'a Expr,
    pub(super) headers: bool,
    pub(super) terminator: u8,
    pub(super) in_scope: Scope,
    pub(super) width: usize,
    pub(super) row: Row,
    pub(super) reader: Option<crate::csv::CsvReader>,
    pub(super) header: Vec<String>,
}

impl<'a> Expander<'a> for CsvStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, mut row: Row) -> Result<()> {
        row.truncate(self.width);
        self.reader = None;
        let url = match ex.eval(self.url, &Env::new(&self.in_scope, &row))? {
            Value::String(s) => s,
            other => {
                return Err(Error::Type(format!(
                    "LOAD CSV needs a string URL, got {}",
                    other.type_name()
                )));
            }
        };
        let source = crate::csv::resolve(ex.import_dir.as_deref(), ex.csv_urls.as_ref(), &url)?;
        let mut reader = crate::csv::open(source, ex.csv_urls.as_ref(), self.terminator)?;
        if self.headers {
            match reader.next_record()? {
                Some(h) => self.header = h.into_iter().map(|(s, _)| s).collect(),
                None => return Ok(()), // an empty file: no rows
            }
        }
        self.reader = Some(reader);
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, _: &'a Executor<'_>) -> Result<Option<Row>> {
        let Some(reader) = &mut self.reader else {
            return Ok(None);
        };
        let Some(record) = reader.next_record()? else {
            return Ok(None);
        };
        // An unquoted empty field is null; `""` is an empty string.
        let value = |(s, quoted): (String, bool)| {
            if s.is_empty() && !quoted { Value::Null } else { Value::string(s) }
        };
        let v = if self.headers {
            let mut map = std::collections::BTreeMap::new();
            let mut fields = record.into_iter();
            for h in &self.header {
                map.insert(h.clone(), fields.next().map(value).unwrap_or(Value::Null));
            }
            Value::map(map)
        } else {
            Value::list(record.into_iter().map(value).collect())
        };
        let mut r = self.row.clone();
        r.push(v);
        Ok(Some(r))
    }
}

/// A read-only `CALL { … }` subquery, run for each input row.
pub(super) struct CallStep<'a> {
    pub(super) plan: &'a crate::plan::QueryPlan,
    /// Input slots of the imported variables.
    pub(super) slots: Vec<usize>,
    pub(super) arg_scope: Scope,
    pub(super) columns: &'a [String],
    pub(super) returns: bool,
    pub(super) optional: bool,
    /// Width of the input rows.
    pub(super) width: usize,
    pub(super) out: std::vec::IntoIter<Row>,
}

impl<'a> Expander<'a> for CallStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, mut row: Row) -> Result<()> {
        row.truncate(self.width);
        if !self.returns {
            self.out = vec![row].into_iter();
            return Ok(());
        }
        let arg: Row = self.slots.iter().map(|&i| row[i].clone()).collect();
        let (names, rows) = ex.stream_subquery(self.plan, &self.arg_scope, &arg, usize::MAX)?;
        if self.optional && rows.is_empty() {
            row.extend(self.columns.iter().map(|_| Value::Null));
            self.out = vec![row].into_iter();
            return Ok(());
        }
        let pos: Vec<usize> = self
            .columns
            .iter()
            .map(|c| names.iter().position(|x| x == c).expect("planned columns are returned"))
            .collect();
        self.out = rows
            .into_iter()
            .map(|r| {
                let mut o = row.clone();
                o.extend(pos.iter().map(|&i| r[i].clone()));
                o
            })
            .collect::<Vec<_>>()
            .into_iter();
        Ok(())
    }

    fn next_row(&mut self, _: &'a Executor<'_>) -> Result<Option<Row>> {
        Ok(self.out.next())
    }
}

pub(super) struct UnwindStep<'a> {
    pub(super) expr: &'a Expr,
    pub(super) in_scope: Scope,
    pub(super) width: usize,
    pub(super) row: Row,
    /// The list being unwound (shared with the value it came from, not copied).
    pub(super) items: Arc<Vec<Value>>,
    /// The next item of `items` to emit.
    pub(super) next: usize,
}

impl<'a> Expander<'a> for UnwindStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        let v = ex.eval(self.expr, &Env::new(&self.in_scope, &row[..self.width]))?;
        self.items = match v {
            Value::Null => Default::default(),
            Value::List(items) => items,
            other => Arc::new(vec![other]),
        };
        self.next = 0;
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, _: &'a Executor<'_>) -> Result<Option<Row>> {
        let Some(item) = self.items.get(self.next) else {
            return Ok(None);
        };
        self.next += 1;
        let mut r = self.row.clone();
        r.push(item.clone());
        Ok(Some(r))
    }
}
