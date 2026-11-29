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
    pub(super) predicate: &'a Expr,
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
            let scope = self.input.scope();
            let hidden = self.input.hidden();
            let mut out = Vec::new();
            for row in batch {
                let keep = match hidden {
                    // Between a projection and its `Select`: the projected values
                    // shadow the source row's variables.
                    Some(src) => {
                        let k = scope.len();
                        let mut env = Env::new(src, &row[k..]);
                        env.locals = scope.names().iter().cloned().zip(row[..k].iter().cloned()).collect();
                        ex.eval_predicate(self.predicate, &env)?
                    }
                    None => ex.eval_predicate(self.predicate, &Env::new(scope, &row))?,
                };
                if keep {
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
    pub(super) all: Vec<Item>,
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
            let mut vals = {
                let env = Env::new(&self.hidden, &row);
                self.all
                    .iter()
                    .map(|(_, e)| ex.eval(e, &env))
                    .collect::<Result<Row>>()?
            };
            vals.extend(row);
            out.push(vals);
        }
        Ok(Some(out))
    }
}
