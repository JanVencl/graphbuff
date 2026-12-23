//! Streams that read all (or a bounded part) of their input: aggregation, sorting,
//! `ORDER BY … LIMIT`, `DISTINCT`, `SKIP` and `LIMIT`.

use super::*;

/// What a [`Blocking`] stream does with all of its input: it takes the rows batch by
/// batch, keeping only what it needs, then hands out its own rows.
pub(super) trait Collect {
    fn add(&mut self, ex: &Executor<'_>, batch: Vec<Row>) -> Result<()>;
    fn finish(&mut self, ex: &Executor<'_>) -> Result<Vec<Row>>;
}

/// Grouping and aggregation: keeps one entry per group, not the input rows.
pub(super) struct Aggregation(pub(super) Option<Grouping>);

impl Collect for Aggregation {
    fn add(&mut self, ex: &Executor<'_>, batch: Vec<Row>) -> Result<()> {
        let grouping = self.0.as_mut().expect("not finished");
        for row in batch {
            grouping.add(ex, row)?;
        }
        Ok(())
    }

    fn finish(&mut self, ex: &Executor<'_>) -> Result<Vec<Row>> {
        self.0.take().expect("finished once").finish(ex)
    }
}

/// `ORDER BY`: keeps every row with its sort keys, then sorts them (stably).
pub(super) struct Sorting<'a> {
    pub(super) spec: SortSpec<'a>,
    /// The input's scope and the source scope behind it.
    pub(super) scope: Scope,
    pub(super) src: Scope,
    pub(super) keyed: Vec<(Vec<Value>, Row)>,
}

impl Collect for Sorting<'_> {
    fn add(&mut self, ex: &Executor<'_>, batch: Vec<Row>) -> Result<()> {
        for row in batch {
            let k = ex.sort_keys(&self.spec, &self.scope, &self.src, &row)?;
            self.keyed.push((k, row));
        }
        Ok(())
    }

    fn finish(&mut self, _: &Executor<'_>) -> Result<Vec<Row>> {
        let keys = self.spec.keys;
        let mut keyed = std::mem::take(&mut self.keyed);
        keyed.sort_by(|(a, _), (b, _)| compare_sort_keys(keys, a, b));
        Ok(keyed.into_iter().map(|(_, r)| r).collect())
    }
}

/// Reads all of its input, then hands out the rows `op` makes of it.
pub(super) struct Blocking<'a, W> {
    input: Option<BoxStream<'a>>,
    op: W,
    scope: Scope,
    hidden: Option<Scope>,
    out: VecDeque<Row>,
}

impl<'a, W> Blocking<'a, W> {
    pub(super) fn new(input: BoxStream<'a>, scope: Scope, hidden: Option<Scope>, op: W) -> Self {
        Blocking {
            input: Some(input),
            op,
            scope,
            hidden,
            out: VecDeque::new(),
        }
    }
}

impl<'a, W: Collect> Stream<'a> for Blocking<'a, W> {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn hidden(&self) -> Option<&Scope> {
        self.hidden.as_ref()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        if let Some(mut input) = self.input.take() {
            while let Some(batch) = input.next(ex, BATCH)? {
                self.op.add(ex, batch)?;
            }
            self.out = self.op.finish(ex)?.into();
        }
        if self.out.is_empty() {
            return Ok(None);
        }
        let n = max.min(self.out.len());
        Ok(Some(self.out.drain(..n).collect()))
    }
}

/// `ORDER BY … LIMIT`: keeps only the best `skip + limit` rows of its input. Rows are
/// buffered with their sort keys and input position; whenever the buffer holds twice as
/// many as needed (at least [`BATCH`]), it is cut back to the best ones in linear time.
/// The input position breaks ties, so the result equals a stable sort's first rows.
pub(super) struct TopStream<'a> {
    pub(super) input: Option<BoxStream<'a>>,
    pub(super) spec: SortSpec<'a>,
    pub(super) skip: Option<&'a Expr>,
    pub(super) limit: &'a Expr,
    pub(super) scope: Scope,
    pub(super) hidden: Option<Scope>,
    pub(super) out: VecDeque<Row>,
}

impl<'a> TopStream<'a> {
    pub(super) fn fill(&mut self, ex: &'a Executor<'_>, mut input: BoxStream<'a>) -> Result<()> {
        let skip = ex.eval_count(self.skip, "SKIP")?.unwrap_or(0);
        let limit = ex.eval_count(Some(self.limit), "LIMIT")?.unwrap_or(0);
        let n = skip.saturating_add(limit);
        if n == 0 {
            return Ok(());
        }
        let keys = self.spec.keys;
        let cmp = |a: &(Vec<Value>, usize, Row), b: &(Vec<Value>, usize, Row)| {
            compare_sort_keys(keys, &a.0, &b.0).then(a.1.cmp(&b.1))
        };
        let cap = n.saturating_mul(2).max(BATCH);
        let src = input.hidden().cloned().unwrap_or_default();
        let mut buf: Vec<(Vec<Value>, usize, Row)> = Vec::new();
        // Once the buffer has been cut to `n`: the keys of the last row kept. A later row
        // whose keys are not smaller would sort after it, so it is dropped at once.
        let mut worst: Option<Vec<Value>> = None;
        let mut seq = 0usize;
        while let Some(batch) = input.next(ex, BATCH)? {
            for row in batch {
                let k = ex.sort_keys(&self.spec, input.scope(), &src, &row)?;
                seq += 1;
                if worst.as_ref().is_some_and(|w| compare_sort_keys(keys, &k, w).is_ge()) {
                    continue;
                }
                buf.push((k, seq, row));
            }
            if buf.len() >= cap && buf.len() > n {
                buf.select_nth_unstable_by(n, cmp);
                buf.truncate(n);
                worst = buf.iter().max_by(|a, b| cmp(a, b)).map(|w| w.0.clone());
            }
        }
        buf.sort_unstable_by(cmp);
        buf.truncate(n);
        self.out = buf.into_iter().map(|(_, _, row)| row).collect();
        Ok(())
    }
}

impl<'a> Stream<'a> for TopStream<'a> {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn hidden(&self) -> Option<&Scope> {
        self.hidden.as_ref()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        if let Some(input) = self.input.take() {
            self.fill(ex, input)?;
        }
        if self.out.is_empty() {
            return Ok(None);
        }
        let n = max.min(self.out.len());
        Ok(Some(self.out.drain(..n).collect()))
    }
}

/// Keeps the first row of every distinct set of projected values.
pub(super) struct DistinctStream<'a> {
    pub(super) input: BoxStream<'a>,
    pub(super) seen: HashSet<Row>,
}

impl<'a> Stream<'a> for DistinctStream<'a> {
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
            let k = self.input.scope().len();
            // A key is copied only when it is new: repeats are looked up in place.
            let mut out = Vec::new();
            for r in batch {
                ex.check_long(&r[..k])?;
                if !self.seen.contains(&r[..k]) {
                    // Hashed again.
                    ex.check_long(&r[..k])?;
                    self.seen.insert(r[..k].to_vec());
                    out.push(r);
                }
            }
            if !out.is_empty() {
                return Ok(Some(out));
            }
        }
    }
}

pub(super) struct SkipStream<'a> {
    pub(super) input: BoxStream<'a>,
    pub(super) count: &'a Expr,
    /// Rows still to skip, once the count is evaluated.
    pub(super) left: Option<usize>,
}

impl<'a> Stream<'a> for SkipStream<'a> {
    fn scope(&self) -> &Scope {
        self.input.scope()
    }

    fn hidden(&self) -> Option<&Scope> {
        self.input.hidden()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        if self.left.is_none() {
            self.left = Some(ex.eval_count(Some(self.count), "SKIP")?.unwrap_or(0));
        }
        loop {
            let left = self.left.unwrap_or(0);
            let Some(mut batch) = self.input.next(ex, max.saturating_add(left))? else {
                return Ok(None);
            };
            let n = left.min(batch.len());
            batch.drain(..n);
            self.left = Some(left - n);
            if !batch.is_empty() {
                return Ok(Some(batch));
            }
        }
    }
}

pub(super) struct LimitStream<'a> {
    pub(super) input: BoxStream<'a>,
    pub(super) count: &'a Expr,
    /// Rows still allowed, once the count is evaluated.
    pub(super) left: Option<usize>,
}

impl<'a> Stream<'a> for LimitStream<'a> {
    fn scope(&self) -> &Scope {
        self.input.scope()
    }

    fn hidden(&self) -> Option<&Scope> {
        self.input.hidden()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        if self.left.is_none() {
            self.left = Some(
                ex.eval_count(Some(self.count), "LIMIT")?
                    .unwrap_or(usize::MAX),
            );
        }
        let left = self.left.unwrap_or(0);
        if left == 0 {
            return Ok(None);
        }
        let Some(mut batch) = self.input.next(ex, max.min(left))? else {
            return Ok(None);
        };
        batch.truncate(left);
        self.left = Some(left - batch.len());
        Ok(Some(batch))
    }
}
