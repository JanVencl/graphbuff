//! Hash joins of independent pattern parts, and `OPTIONAL MATCH`.

use super::*;

/// Build sides of the joins of one `MATCH`, by step address. They depend on nothing bound
/// before them, so an `OPTIONAL MATCH` builds each once, not once per input row.
#[derive(Clone, Default)]
pub(super) struct JoinCache(Rc<RefCell<HashMap<usize, Rc<Built>>>>);

/// A materialized build side: its rows (full width, only its own columns set), each row's
/// key values, and the rows grouped by normalized key. Without keys, all rows are one group.
pub(super) struct Built {
    rows: Vec<Row>,
    keys: Vec<Vec<Value>>,
    index: HashMap<Vec<Value>, usize>,
    groups: Vec<Vec<usize>>,
}

/// A hash key under which Cypher-equal values meet: integral floats become integers
/// (`1 = 1.0`), inside lists and maps too. Candidates are re-checked with `=`.
pub(super) fn hash_key(v: &Value) -> Value {
    match v {
        Value::Float(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15 => Value::Int(*f as i64),
        Value::List(items) => Value::list(items.iter().map(hash_key).collect()),
        Value::Map(m) => Value::map(m.iter().map(|(k, v)| (k.clone(), hash_key(v))).collect()),
        other => other.clone(),
    }
}

/// Every relationship a relationship column holds (one, or a variable-length list).
pub(super) fn rels_in(v: &Value) -> Vec<RelId> {
    match v {
        Value::Rel(r) => vec![*r],
        Value::List(items) => items
            .iter()
            .filter_map(|i| match i {
                Value::Rel(r) => Some(*r),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

pub(super) struct JoinStep<'a> {
    pub(super) scope: Scope,
    pub(super) right: &'a [Step],
    pub(super) keys: &'a [(Expr, Expr)],
    pub(super) left_rels: Vec<usize>,
    pub(super) right_rels: Vec<usize>,
    /// Columns the build side binds, copied into the combined row.
    pub(super) copy: Vec<usize>,
    pub(super) cache: JoinCache,
    pub(super) id: usize,
    pub(super) built: Option<Rc<Built>>,
    pub(super) row: Row,
    pub(super) left_keys: Vec<Value>,
    /// The relationships the current row holds (none may repeat on the build side).
    pub(super) used: Vec<RelId>,
    /// The group of build rows the current row may join, and the next one to try.
    pub(super) group: Option<usize>,
    pub(super) pos: usize,
}

impl<'a> JoinStep<'a> {
    pub(super) fn build(&self, ex: &'a Executor<'_>) -> Result<Rc<Built>> {
        if let Some(b) = self.cache.0.borrow().get(&self.id) {
            return Ok(Rc::clone(b));
        }
        let source: BoxStream<'a> = Box::new(Source {
            scope: self.scope.clone(),
            rows: VecDeque::from([vec![Value::Null; self.scope.len()]]),
            hidden: None,
        });
        let mut stream = build_steps(ex, source, self.right, &self.scope, &self.cache);
        let mut rows = Vec::new();
        while let Some(batch) = stream.next(ex, BATCH)? {
            rows.extend(batch);
        }
        let mut keys = Vec::with_capacity(rows.len());
        let mut index: HashMap<Vec<Value>, usize> = HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let env = Env::new(&self.scope, row);
            let k = self
                .keys
                .iter()
                .map(|(_, r)| ex.eval(r, &env))
                .collect::<Result<Vec<_>>>()?;
            let g = *index.entry(k.iter().map(hash_key).collect()).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(i);
            keys.push(k);
        }
        let built = Rc::new(Built { rows, keys, index, groups });
        self.cache.0.borrow_mut().insert(self.id, Rc::clone(&built));
        Ok(built)
    }
}

impl<'a> Expander<'a> for JoinStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        // Built on the first row: a join that gets no rows never runs its build side.
        let built = match &self.built {
            Some(b) => Rc::clone(b),
            None => {
                let b = self.build(ex)?;
                self.built = Some(Rc::clone(&b));
                b
            }
        };
        let env = Env::new(&self.scope, &row);
        self.left_keys = self
            .keys
            .iter()
            .map(|(l, _)| ex.eval(l, &env))
            .collect::<Result<Vec<_>>>()?;
        // Without keys every build row is in the one group, under the empty key.
        self.group = if self.keys.is_empty() {
            (!built.groups.is_empty()).then_some(0)
        } else {
            let k: Vec<Value> = self.left_keys.iter().map(hash_key).collect();
            built.index.get(&k).copied()
        };
        self.pos = 0;
        self.used.clear();
        self.used.extend(self.left_rels.iter().flat_map(|&i| rels_in(&row[i])));
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        let built = self.built.as_ref().expect("built in begin");
        let Some(group) = self.group.map(|g| &built.groups[g]) else {
            return Ok(None);
        };
        while self.pos < group.len() {
            ex.check_interrupt()?;
            let i = group[self.pos];
            self.pos += 1;
            let equal = self
                .left_keys
                .iter()
                .zip(&built.keys[i])
                .all(|(l, r)| cypher_eq(l, r) == Some(true));
            if !equal {
                continue;
            }
            let right = &built.rows[i];
            if self
                .right_rels
                .iter()
                .flat_map(|&s| rels_in(&right[s]))
                .any(|r| self.used.contains(&r))
            {
                continue; // a relationship may appear only once in a MATCH
            }
            let mut out = self.row.clone();
            for &s in &self.copy {
                out[s] = right[s].clone();
            }
            return Ok(Some(out));
        }
        Ok(None)
    }
}

/// `OPTIONAL MATCH`: runs the steps once per input row; a row without any match is kept
/// with the new variables null.
pub(super) struct OptionalStream<'a> {
    pub(super) input: BoxStream<'a>,
    pub(super) plan: &'a MatchPlan,
    /// The scope this stream yields, and the one its steps run in (with hidden columns).
    pub(super) scope: Scope,
    pub(super) inner: Scope,
    pub(super) in_width: usize,
    pub(super) cache: JoinCache,
    /// The steps for the current input row, the row, and whether it matched.
    pub(super) current: Option<(BoxStream<'a>, Row, bool)>,
    pub(super) pending: VecDeque<Row>,
    pub(super) input_done: bool,
}

impl<'a> Stream<'a> for OptionalStream<'a> {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        let keep = self.scope.len();
        let mut out = Vec::new();
        while out.len() < max {
            if let Some((steps, base, matched)) = &mut self.current {
                match steps.next(ex, max - out.len())? {
                    Some(batch) => {
                        *matched = true;
                        out.extend(batch.into_iter().map(|mut r| {
                            r.truncate(keep);
                            r
                        }));
                    }
                    None => {
                        if !*matched {
                            let mut r = std::mem::take(base);
                            r.resize(keep, Value::Null);
                            out.push(r);
                        }
                        self.current = None;
                    }
                }
                continue;
            }
            let row = match self.pending.pop_front() {
                Some(r) => r,
                None if self.input_done => break,
                None => {
                    match self.input.next(ex, max - out.len())? {
                        Some(batch) => self.pending.extend(batch),
                        None => self.input_done = true,
                    }
                    continue;
                }
            };
            debug_assert_eq!(row.len(), self.in_width);
            let mut wide = row.clone();
            wide.resize(self.inner.len(), Value::Null);
            let source: BoxStream<'a> = Box::new(Source {
                scope: self.inner.clone(),
                rows: VecDeque::from([wide]),
                hidden: None,
            });
            self.current = Some((
                build_steps(ex, source, &self.plan.steps, &self.inner, &self.cache),
                row,
                false,
            ));
        }
        Ok((!out.is_empty()).then_some(out))
    }
}
