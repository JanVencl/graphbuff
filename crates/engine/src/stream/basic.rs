//! Basic streams: materialized rows, row maps, path binding, filters and projections.

use super::*;

/// Rows that are already materialized.
pub(super) struct Source {
    pub(super) scope: Scope,
    pub(super) rows: VecDeque<Row>,
    pub(super) hidden: Option<Scope>,
}

impl<'a> Stream<'a> for Source {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn hidden(&self) -> Option<&Scope> {
        self.hidden.as_ref()
    }

    fn next(&mut self, _: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        if self.rows.is_empty() {
            return Ok(None);
        }
        let n = max.min(self.rows.len());
        Ok(Some(self.rows.drain(..n).collect()))
    }
}

/// A one-to-one row transformation that cannot fail.
pub(super) struct Map<'a, F> {
    pub(super) input: BoxStream<'a>,
    pub(super) scope: Scope,
    pub(super) f: F,
}

impl<'a, F: FnMut(&mut Row)> Stream<'a> for Map<'a, F> {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        let Some(mut batch) = self.input.next(ex, max)? else {
            return Ok(None);
        };
        for row in &mut batch {
            (self.f)(row);
        }
        Ok(Some(batch))
    }
}

/// Binds a path variable (see [`build_path`]).
pub(super) struct PathStream<'a> {
    pub(super) input: BoxStream<'a>,
    pub(super) target: usize,
    pub(super) nodes: Vec<usize>,
    pub(super) rels: Vec<(usize, bool)>,
}

impl<'a> Stream<'a> for PathStream<'a> {
    fn scope(&self) -> &Scope {
        self.input.scope()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        let Some(mut batch) = self.input.next(ex, max)? else {
            return Ok(None);
        };
        for row in &mut batch {
            let path = build_path(ex, row, &self.nodes, &self.rels)?;
            row[self.target] = Value::Path(path);
        }
        Ok(Some(batch))
    }
}

/// A row filter; asks its input for `max` rows at a time until one passes.
pub(super) struct FilterStream<'a> {
    pub(super) input: BoxStream<'a>,
    pub(super) predicate: Compiled<'a>,
}

impl<'a> FilterStream<'a> {
    pub(super) fn new(input: BoxStream<'a>, predicate: &'a Expr) -> FilterStream<'a> {
        let predicate = Compiled::new(predicate, Layout::of(input.scope(), input.hidden()));
        FilterStream { input, predicate }
    }
}

impl<'a> Stream<'a> for FilterStream<'a> {
    fn scope(&self) -> &Scope {
        self.input.scope()
    }

    fn hidden(&self) -> Option<&Scope> {
        self.input.hidden()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        loop {
            let Some(batch) = self.input.next(ex, max)? else {
                return Ok(None);
            };
            // Between a projection and its `Select`, the projected values shadow the
            // source row's variables.
            let layout = Layout::of(self.input.scope(), self.input.hidden());
            let mut out = Vec::new();
            for row in batch {
                if ex.compiled_predicate(&self.predicate, layout, &row)? {
                    out.push(row);
                }
            }
            if !out.is_empty() {
                return Ok(Some(out));
            }
        }
    }
}

/// Projected values followed by the source row (hidden until `Select`).
pub(super) struct ProjectStream<'a> {
    pub(super) input: BoxStream<'a>,
    /// The `*` columns, then the items, over rows of `hidden`.
    pub(super) all: Vec<Compiled<'a>>,
    pub(super) scope: Scope,
    pub(super) hidden: Scope,
}

impl<'a> Stream<'a> for ProjectStream<'a> {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn hidden(&self) -> Option<&Scope> {
        Some(&self.hidden)
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        let Some(batch) = self.input.next(ex, max)? else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(batch.len());
        for row in batch {
            let layout = Layout::Plain(&self.hidden);
            let mut vals = Vec::with_capacity(self.all.len() + row.len());
            for c in &self.all {
                vals.push(ex.eval_compiled(c, layout, &row)?);
            }
            vals.extend(row);
            out.push(vals);
        }
        Ok(Some(out))
    }
}
