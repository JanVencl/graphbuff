//! Running queries: `RUN`, `PULL`/`DISCARD` streaming, `BEGIN`/`COMMIT`/`ROLLBACK`, summaries and plans.

use super::*;

impl Conn<'_> {
    /// A `RUN` outside a transaction: the query is its own transaction. A read-only query
    /// streams its rows to the `PULL`s that follow (see [`Streamer`]); any other result
    /// is returned, to be pulled.
    pub(super) fn run_autocommit(&mut self, fields: Fields) -> io::Result<Option<Pending>> {
        let started = Instant::now();
        let prepared = Self::run_fields(fields).and_then(|(query, params, extra)| {
            let db = self.database_name(&extra)?;
            let timeout = self.time_limit(&extra)?;
            Ok((query, params, db, timeout, no_db(&extra)))
        });
        let (query, params, db, timeout, home) = match prepared {
            Ok(v) => v,
            Err(f) => {
                self.fail(f)?;
                return Ok(None);
            }
        };
        let (who, access) = match self.access() {
            Ok((w, a)) => (w.clone(), a),
            Err(f) => {
                self.fail(f)?;
                return Ok(None);
            }
        };
        let shared = self.shared;
        let ctx = &shared.ctx;
        let system = self.is_system(&db);
        let (connection, peer) = (self.connection.clone(), self.peer.clone());
        let base = self.tx_stop.clone().unwrap_or_else(|| ctx.abort.clone());
        let control = self.control;
        // The home database it ran on, for the driver's cache (5.8+).
        let resolved = (home && self.at_least(5, 8)).then(|| db.clone());
        let audit_peer = self.peer.clone();
        let mut action = None;
        let mut streamer = Streamer {
            conn: self,
            started,
            resolved,
            deadline: timeout.map(|t| started + t),
            columns: Vec::new(),
            opened: false,
            request: None,
            ended: None,
        };
        let result = interruptible(control, &base, ctx.query_max_memory, timeout, |options| {
            let statement = graphbuff::cypher::parse_statement(&query)?;
            action = api::audit_action(&statement, &params);
            if let Statement::User(cmd) = &statement {
                return ctx.user_command(&who, access, cmd, &params)?.feed(&mut streamer);
            }
            if let Statement::Transaction(cmd) = &statement {
                return ctx.transaction_command(&who, access, cmd, &params)?.feed(&mut streamer);
            }
            if let Statement::Settings(cmd) = &statement {
                return ctx.settings_command(access, cmd, &params)?.feed(&mut streamer);
            }
            let info = Info { database: db.clone(), who: who.clone(), protocol: "bolt", connection, client: peer };
            let stop = Stop::Cancel(options.cancel.clone().expect("interruptible sets one"));
            let _listed = ctx.running.begin(info, stop, Some(&query));
            ctx.authorize(&who, &statement, &db, &params)?;
            let mut session = ctx.mgr.session();
            if system {
                system_command(&statement)?;
            } else {
                session.use_database(&db)?;
            }
            session.execute_streaming(&query, &params, options, &mut streamer)
        });
        let Streamer {
            opened,
            ended,
            resolved,
            ..
        } = streamer;
        let failure = match (&result, &ended) {
            // Stopped by the stream itself: not the query's failure.
            (_, Some(_)) => None,
            (Some(Err(e)), None) => Some(e),
            _ => None,
        };
        if result.is_some() {
            ctx.finished("bolt", &db, &who, &query, started.elapsed(), failure);
        }
        if let (Some(a), Some(r)) = (&action, &result) {
            ctx.audit("bolt", &audit_peer, &who, a, r.as_ref().err().map(|e| e as &dyn std::fmt::Display));
        }
        if !opened {
            // No row came: answer the RUN, as for a result computed by it.
            return match (result, ended) {
                (_, Some(Ended::Io(e))) => Err(e),
                (None, _) => {
                    self.ignored()?;
                    Ok(None)
                }
                (Some(Err(e)), _) => {
                    self.fail(Failure::from_error(&e))?;
                    Ok(None)
                }
                (Some(Ok(r)), _) => {
                    let (pending, columns) = Pending::new(r, db, started);
                    let mut meta = run_success(columns, started, None);
                    if let Some(db) = resolved {
                        meta.insert("db".into(), PackValue::String(db));
                    }
                    self.success(meta)?;
                    Ok(Some(pending))
                }
            };
        }
        let discarded = match ended {
            Some(Ended::Io(e)) => return Err(e),
            // Answered already, or the client is gone.
            Some(Ended::Answered | Ended::Close) => return Ok(None),
            Some(Ended::Stashed) => {
                // Only a RESET, GOODBYE or LOGOFF ends a result early (and after a RESET,
                // the messages before it are ignored).
                if let Some((tag, _)) = &self.stashed
                    && !matches!(*tag, RESET | GOODBYE | LOGOFF)
                    && !control.reset_pending()
                {
                    self.stashed = None;
                    self.fail(Failure::invalid("a result is still open: PULL or DISCARD it first"))?;
                }
                return Ok(None);
            }
            Some(Ended::Discarded) => true,
            None => false,
        };
        // Answer the PULL or DISCARD that took the last rows.
        let (stats, plan) = match result {
            None => return self.ignored().map(|()| None),
            Some(Ok(r)) => (r.stats, r.plan),
            Some(Err(_)) if discarded => (QueryStats::default(), None),
            Some(Err(e)) => return self.fail(Failure::from_error(&e)).map(|()| None),
        };
        let p = Pending {
            rows: Vec::new().into_iter(),
            has_columns: true,
            has_rows: true,
            stats,
            plan,
            db,
            started,
        };
        let meta = self.summary(&p, true);
        self.success(meta)?;
        Ok(None)
    }

    /// `PULL` (or `DISCARD`, without sending the rows) `n` rows of `p`. Returns whether
    /// the result is used up.
    pub(super) fn stream(
        &mut self,
        p: &mut Pending,
        send_rows: bool,
        fields: &[PackValue],
        autocommit: bool,
    ) -> io::Result<bool> {
        let n = match pull_size(fields) {
            Ok(n) => n,
            Err(f) => {
                self.fail(f)?;
                return Ok(false);
            }
        };
        let enc = Encoder {
            element_ids: self.version.0 >= 5,
            utc: self.utc,
        };
        for row in p.rows.by_ref().take(n) {
            if send_rows {
                let values = row.iter().map(|v| enc.result(v)).collect();
                self.send(RECORD, vec![PackValue::List(values)])?;
            }
        }
        if p.rows.len() > 0 {
            self.success(BTreeMap::from([("has_more".into(), PackValue::Bool(true))]))?;
            return Ok(false);
        }
        let meta = self.summary(p, autocommit);
        self.success(meta)?;
        Ok(true)
    }

    /// The `SUCCESS` that ends a result: its type, timing, database, statistics, plan and
    /// (5.6+) GQL status; a bookmark when it ends an auto-commit transaction.
    pub(super) fn summary(&self, p: &Pending, autocommit: bool) -> BTreeMap<String, PackValue> {
        let mut meta = BTreeMap::new();
        if autocommit {
            meta.insert("bookmark".into(), PackValue::String(new_bookmark()));
        }
        // Neo4j's query types: "s" for schema or system changes alone.
        let s = &p.stats;
        let schema = s.system_updates + s.indexes_added + s.indexes_removed + s.constraints_added + s.constraints_removed;
        let data = s.nodes_created
            + s.nodes_deleted
            + s.relationships_created
            + s.relationships_deleted
            + s.properties_set
            + s.labels_added
            + s.labels_removed;
        let kind = if schema > 0 && data == 0 {
            "s"
        } else if p.stats.contains_updates() {
            "rw"
        } else {
            "r"
        };
        meta.insert("type".into(), PackValue::str(kind));
        meta.insert("t_last".into(), PackValue::Int(p.started.elapsed().as_millis() as i64));
        meta.insert("db".into(), PackValue::String(p.db.clone()));
        if p.stats.contains_updates() {
            meta.insert("stats".into(), stats(&p.stats));
        }
        if let Some(plan) = &p.plan {
            let key = if plan.profiled { "profile" } else { "plan" };
            meta.insert(key.into(), plan_tree(plan));
        }
        if self.at_least(5, 6) {
            // The GQL status of the result (5.6+; there are no notifications).
            let (status, description) = match (p.has_columns, p.has_rows) {
                (false, _) => ("00001", "note: successful completion - omitted result"),
                (true, false) => ("02000", "note: no data"),
                (true, true) => ("00000", "note: successful completion"),
            };
            meta.insert(
                "statuses".into(),
                PackValue::List(vec![PackValue::map([
                    ("gql_status", PackValue::str(status)),
                    ("status_description", PackValue::str(description)),
                    ("diagnostic_record", diagnostic_record(&[])),
                ])]),
            );
        }
        meta
    }

    // ---- explicit transactions ----

    pub(super) fn begin(&mut self, fields: Fields) -> io::Result<Flow> {
        let extra = match fields.into_iter().next() {
            None | Some(PackValue::Null) => BTreeMap::new(),
            Some(PackValue::Map(m)) => m,
            Some(other) => {
                self.fail(Failure::invalid(format!("BEGIN takes a map, got {}", other.type_name())))?;
                return Ok(Flow::Continue);
            }
        };
        let home = no_db(&extra) && self.at_least(5, 8);
        let prepared = self.database_name(&extra).and_then(|name| {
            let (who, _) = self.access()?;
            let ctx = &self.shared.ctx;
            let access = if self.is_system(&name) { ctx.best_access(who) } else { ctx.access_on(who, &name) };
            api::check_as(who, access, Access::Read, "a transaction").map_err(|e| Failure::from_error(&e))?;
            let limit = self.time_limit(&extra)?;
            if self.is_system(&name) {
                return Ok((name, limit, None));
            }
            let db = self
                .shared
                .ctx
                .mgr
                .database(&name)
                .map_err(|e| Failure::new(DATABASE_NOT_FOUND, e.to_string()))?;
            Ok((name, limit, Some(db)))
        });
        let (name, limit, db) = match prepared {
            Ok(v) => v,
            Err(f) => {
                self.fail(f)?;
                return Ok(Flow::Continue);
            }
        };
        let deadline = limit.map(|l| Instant::now() + l);
        let Some(db) = db else {
            // A `system` transaction: each database command takes effect when it runs.
            self.success(BTreeMap::new())?;
            return self.transaction(None, &name, deadline);
        };
        match self.interruptible(limit, |options| db.begin_with_options(options)) {
            None => {
                self.ignored()?;
                Ok(Flow::Continue)
            }
            Some(Err(e)) => {
                self.fail(Failure::from_error(&e))?;
                Ok(Flow::Continue)
            }
            Some(Ok(tx)) => {
                let mut meta = BTreeMap::new();
                if home {
                    // The home database it runs on, for the driver's cache (5.8+).
                    meta.insert("db".into(), PackValue::String(name.clone()));
                }
                self.success(meta)?;
                self.transaction(Some(tx), &name, deadline)
            }
        }
    }

    /// Serves messages inside a transaction until it ends. `None` is a transaction on
    /// the `system` database, which runs database commands at once, outside any store
    /// transaction: committing it does nothing more and rolling it back undoes nothing.
    pub(super) fn transaction(
        &mut self,
        tx: Option<Transaction<'_, BoxedStore>>,
        name: &str,
        deadline: Option<Instant>,
    ) -> io::Result<Flow> {
        // A store transaction is listed for SHOW TRANSACTIONS, and can be terminated.
        let listed = tx.as_ref().map(|_| {
            let stop = self.shared.ctx.abort.child();
            self.tx_stop = Some(stop.clone());
            let info = Info {
                database: name.to_string(),
                who: self.who.clone().unwrap_or(Principal::Open),
                protocol: "bolt",
                connection: self.connection.clone(),
                client: self.peer.clone(),
            };
            self.shared.ctx.running.begin(info, Stop::Cancel(stop), None)
        });
        let flow = self.serve_transaction(tx, name, deadline, listed.as_ref());
        self.tx_stop = None;
        drop(listed);
        flow
    }

    pub(super) fn serve_transaction(
        &mut self,
        mut tx: Option<Transaction<'_, BoxedStore>>,
        name: &str,
        deadline: Option<Instant>,
        listed: Option<&Guard>,
    ) -> io::Result<Flow> {
        let mut results: Vec<Option<Pending>> = Vec::new();
        let idle = self.shared.ctx.txs.timeout();
        loop {
            let (tag, fields) = match self.next(Some(Instant::now() + idle))? {
                Event::Message(t, f) => (t, f),
                Event::Close => return Ok(Flow::Close),
                Event::Terminated => {
                    if let Some(tx) = tx {
                        tx.rollback();
                    }
                    self.pending_failure = Some(Failure::new(
                        "Neo.ClientError.Transaction.Terminated",
                        "the transaction was terminated (TERMINATE TRANSACTIONS) and rolled back",
                    ));
                    return Ok(Flow::Continue);
                }
                Event::Idle => {
                    if let Some(tx) = tx {
                        tx.rollback();
                    }
                    self.pending_failure = Some(Failure::new(
                        TIMED_OUT,
                        format!(
                            "the transaction was rolled back after {} ms without a message",
                            idle.as_millis()
                        ),
                    ));
                    return Ok(Flow::Continue);
                }
            };
            match tag {
                GOODBYE => return Ok(Flow::Close),
                RESET => {
                    if let Some(tx) = tx {
                        tx.rollback();
                    }
                    self.reset()?;
                    return Ok(Flow::Continue);
                }
                _ if self.control.reset_pending() => self.ignored()?,
                RUN => {
                    let started = Instant::now();
                    let prepared = Self::run_fields(fields).and_then(|(text, params, _)| {
                        let source = text.clone();
                        let (who, access) = self.access()?;
                        let ctx = &self.shared.ctx;
                        let mut action = None;
                        let statement = match tx {
                            Some(_) => api::transaction_query(name, &text, &params).and_then(|q| {
                                let (needed, what) = api::authorize_query(&ctx.mgr, name, &q);
                                api::check_as(who, ctx.access_on(who, name), needed, what)?;
                                Ok(TxStatement::Query(q))
                            }),
                            None => graphbuff::cypher::parse_statement(&text).and_then(|s| {
                                action = api::audit_action(&s, &params);
                                ctx.authorize(who, &s, name, &params)?;
                                system_command(&s)?;
                                Ok(match s {
                                    Statement::User(cmd) => TxStatement::User(cmd),
                                    _ => TxStatement::System(text),
                                })
                            }),
                        };
                        if let (Some(a), Err(e)) = (&action, &statement) {
                            ctx.audit("bolt", &self.peer, who, a, Some(e as &dyn std::fmt::Display));
                        }
                        Ok((statement.map_err(|e| Failure::from_error(&e))?, params, access, source, action))
                    });
                    let (query, params, access, source, action) = match prepared {
                        Ok(v) => v,
                        Err(f) => {
                            self.fail(f)?;
                            return Ok(Flow::Continue);
                        }
                    };
                    let mut timeout = self.shared.ctx.query_timeout;
                    if let Some(d) = deadline {
                        let left = d.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
                        timeout = Some(timeout.map_or(left, |t| t.min(left)));
                    }
                    let ctx = &self.shared.ctx;
                    let who = self.who.clone().unwrap_or(Principal::Open);
                    let run = |options: &QueryOptions| match (&mut tx, &query) {
                        (Some(tx), TxStatement::Query(q)) => tx.execute_query_with_options(q, &params, options),
                        (_, TxStatement::System(text)) => ctx.mgr.session().execute_with_options(text, &params, options),
                        (_, TxStatement::User(cmd)) => ctx.user_command(&who, access, cmd, &params),
                        (None, TxStatement::Query(_)) => unreachable!("system transactions only take database commands"),
                    };
                    if let Some(l) = listed {
                        l.query(Some(&source));
                    }
                    let result = self.interruptible(timeout, run);
                    if let Some(l) = listed {
                        l.query(None);
                    }
                    if let Some(r) = &result {
                        let who = self.who.clone().unwrap_or(Principal::Open);
                        ctx.finished("bolt", name, &who, &source, started.elapsed(), r.as_ref().err());
                        if let Some(a) = &action {
                            let failure = r.as_ref().err().map(|e| e as &dyn std::fmt::Display);
                            ctx.audit("bolt", &self.peer, &who, a, failure);
                        }
                    }
                    match result {
                        None => self.ignored()?,
                        Some(Err(e)) => {
                            self.fail(Failure::from_error(&e))?;
                            return Ok(Flow::Continue);
                        }
                        Some(Ok(r)) => {
                            let qid = results.len() as i64;
                            let (pending, columns) = Pending::new(r, name.to_string(), started);
                            results.push(Some(pending));
                            self.success(run_success(columns, started, Some(qid)))?;
                        }
                    }
                }
                PULL | DISCARD => {
                    let qid = match fields.first() {
                        Some(PackValue::Map(m)) => match m.get("qid") {
                            None | Some(PackValue::Int(-1)) => results.len() as i64 - 1,
                            Some(PackValue::Int(q)) => *q,
                            Some(_) => -2,
                        },
                        _ => -2,
                    };
                    let slot = usize::try_from(qid).ok().and_then(|q| results.get_mut(q));
                    let Some(Some(mut p)) = slot.map(Option::take) else {
                        self.fail(Failure::invalid(format!("there is no open result with qid {qid}")))?;
                        return Ok(Flow::Continue);
                    };
                    if !self.stream(&mut p, tag == PULL, &fields, false)? {
                        if self.failed {
                            return Ok(Flow::Continue);
                        }
                        results[qid as usize] = Some(p);
                    }
                }
                COMMIT => {
                    match tx.map_or(Ok(()), |tx| tx.commit()) {
                        Ok(()) => {
                            let bookmark = PackValue::String(new_bookmark());
                            self.success(BTreeMap::from([("bookmark".into(), bookmark)]))?;
                        }
                        Err(e) => self.fail(Failure::from_error(&e))?,
                    }
                    return Ok(Flow::Continue);
                }
                ROLLBACK => {
                    if let Some(tx) = tx {
                        tx.rollback();
                    }
                    self.success(BTreeMap::new())?;
                    return Ok(Flow::Continue);
                }
                TELEMETRY if self.at_least(5, 4) => self.success(BTreeMap::new())?,
                BEGIN => {
                    self.fail(Failure::invalid("a transaction is already open"))?;
                    return Ok(Flow::Continue);
                }
                other => {
                    self.fail(Failure::invalid(format!(
                        "message 0x{other:02X} is not allowed in a transaction"
                    )))?;
                    return Ok(Flow::Continue);
                }
            }
        }
    }
}

/// The rows `PULL` or `DISCARD` ask for: `n`, or -1 for all.
pub(super) fn pull_size(fields: &[PackValue]) -> Result<usize, Failure> {
    match fields.first() {
        Some(PackValue::Map(m)) => match m.get("n") {
            Some(PackValue::Int(-1)) => Ok(usize::MAX),
            Some(PackValue::Int(n)) if *n > 0 => Ok(*n as usize),
            _ => Err(Failure::invalid("`n` must be a positive number of rows, or -1 for all")),
        },
        _ => Err(Failure::invalid("PULL and DISCARD take a map")),
    }
}

/// A `PULL` or `DISCARD` being answered.
pub(super) struct Request {
    /// Rows it still takes.
    pub(super) left: usize,
    /// `PULL` (send them) or `DISCARD`.
    pub(super) send: bool,
}

/// Why a stream ended before its query did.
pub(super) enum Ended {
    /// `DISCARD` of all the rows that are left: the query stops, the summary answers it.
    Discarded,
    /// The request was answered with a failure, or the next message will be (the query
    /// was terminated or timed out while waiting for it): the query stops.
    Answered,
    /// Another message came (kept in [`Conn::stashed`]): the query stops.
    Stashed,
    /// The client left or the server is stopping.
    Close,
    Io(io::Error),
}

/// Streams an auto-commit query's rows to the client: `RUN`'s `SUCCESS` (with the columns)
/// goes out with the first row, so that a query failing before it fails the `RUN` as
/// before; then every row waits for a `PULL` (or `DISCARD`) with rows left to take, so
/// rows go out only as the client asks for them.
pub(super) struct Streamer<'c, 's> {
    pub(super) conn: &'c mut Conn<'s>,
    pub(super) started: Instant,
    /// The home database the query ran on (5.8+), sent with the `RUN`'s `SUCCESS`.
    pub(super) resolved: Option<String>,
    /// When the query's time is up.
    pub(super) deadline: Option<Instant>,
    pub(super) columns: Vec<String>,
    /// The `RUN` was answered.
    pub(super) opened: bool,
    /// The request being answered, once the `RUN` is.
    pub(super) request: Option<Request>,
    pub(super) ended: Option<Ended>,
}

impl Streamer<'_, '_> {
    /// Stops the query: the reason is in `ended`.
    pub(super) fn stop(&mut self, why: Ended) -> graphbuff::Result<()> {
        self.ended = Some(why);
        Err(Error::Cancelled("the result was closed".into()))
    }

    pub(super) fn io(&mut self, r: io::Result<()>) -> graphbuff::Result<()> {
        match r {
            Ok(()) => Ok(()),
            Err(e) => self.stop(Ended::Io(e)),
        }
    }

    /// Waits for the next `PULL` or `DISCARD`. `ROUTE` and `TELEMETRY` are answered on
    /// the way; anything else ends the stream. A query terminated or out of time while it
    /// waits stops (giving up its snapshot); the next message gets the failure.
    pub(super) fn await_request(&mut self) -> graphbuff::Result<()> {
        loop {
            let poll = Instant::now() + POLL;
            let event = match self.conn.next(Some(self.deadline.map_or(poll, |d| d.min(poll)))) {
                Ok(e) => e,
                Err(e) => return self.stop(Ended::Io(e)),
            };
            let (tag, fields) = match event {
                Event::Message(tag, fields) => (tag, fields),
                Event::Idle => {
                    let cancelled = self.conn.control.running().as_ref().is_some_and(CancelHandle::is_cancelled);
                    let error = if cancelled {
                        Error::Cancelled("the query was cancelled".into())
                    } else if let Some(d) = self.deadline.filter(|d| Instant::now() >= *d) {
                        let limit = d.duration_since(self.started).as_millis();
                        Error::Timeout(format!("the query ran longer than its time limit of {limit} ms"))
                    } else {
                        continue;
                    };
                    self.conn.pending_failure = Some(Failure::from_error(&error));
                    return self.stop(Ended::Answered);
                }
                Event::Close | Event::Terminated => return self.stop(Ended::Close),
            };
            match tag {
                PULL | DISCARD if !self.conn.control.reset_pending() => {
                    let left = match pull_size(&fields) {
                        Ok(n) => n,
                        Err(f) => {
                            let r = self.conn.fail(f);
                            self.io(r)?;
                            return self.stop(Ended::Answered);
                        }
                    };
                    self.request = Some(Request { left, send: tag == PULL });
                    if tag == DISCARD && left == usize::MAX {
                        return self.stop(Ended::Discarded);
                    }
                    return Ok(());
                }
                ROUTE if !self.conn.control.reset_pending() => {
                    let r = self.conn.route(fields);
                    self.io(r)?;
                }
                TELEMETRY if self.conn.at_least(5, 4) && !self.conn.control.reset_pending() => {
                    let r = self.conn.success(BTreeMap::new());
                    self.io(r)?;
                }
                _ => {
                    self.conn.stashed = Some((tag, fields));
                    return self.stop(Ended::Stashed);
                }
            }
        }
    }
}

impl RowSink for Streamer<'_, '_> {
    fn columns(&mut self, columns: &[String]) -> graphbuff::Result<()> {
        self.columns = columns.to_vec();
        Ok(())
    }

    fn row(&mut self, row: Vec<ResultValue>) -> graphbuff::Result<()> {
        if !self.opened {
            self.opened = true;
            let mut meta = run_success(std::mem::take(&mut self.columns), self.started, None);
            if let Some(db) = self.resolved.take() {
                meta.insert("db".into(), PackValue::String(db));
            }
            let r = self.conn.success(meta);
            self.io(r)?;
            self.await_request()?;
        } else if self.request.as_ref().is_some_and(|r| r.left == 0) {
            let more = BTreeMap::from([("has_more".into(), PackValue::Bool(true))]);
            let r = self.conn.success(more);
            self.io(r)?;
            self.await_request()?;
        }
        let request = self.request.as_mut().expect("opening waited for a request");
        request.left -= 1;
        if request.send {
            let enc = Encoder {
                element_ids: self.conn.version.0 >= 5,
                utc: self.conn.utc,
            };
            let values = row.iter().map(|v| enc.result(v)).collect();
            let r = self.conn.send(RECORD, vec![PackValue::List(values)]);
            self.io(r)?;
        }
        Ok(())
    }
}

/// A statement in a Bolt transaction.
pub(super) enum TxStatement {
    Query(Query),
    /// A database command, on the `system` database.
    System(String),
    /// A user command, on the `system` database.
    User(UserCommand),
}

/// Checks that `stmt` is a database or user command, the only statements the `system`
/// database runs.
pub(super) fn system_command(stmt: &Statement) -> Result<(), Error> {
    match stmt {
        Statement::Database(_) | Statement::User(_) => Ok(()),
        _ => Err(Error::Unsupported(
            "the system database only runs database and user commands (CREATE DATABASE, CREATE USER, …)".into(),
        )),
    }
}

/// The element id of a node, as `elementId()` returns it.
pub(super) fn node_element_id(id: u64) -> String {
    format!("n:{id}")
}

/// The element id of a relationship, as `elementId()` returns it.
pub(super) fn rel_element_id(id: u64) -> String {
    format!("r:{id}")
}

/// Whether an `extra` map leaves the database to the server (no `db`, null or empty).
pub(super) fn no_db(extra: &BTreeMap<String, PackValue>) -> bool {
    match extra.get("db") {
        None | Some(PackValue::Null) => true,
        Some(PackValue::String(s)) => s.is_empty(),
        Some(_) => false,
    }
}

pub(super) fn new_bookmark() -> String {
    format!("graphbuff:{}", BOOKMARKS.fetch_add(1, Ordering::Relaxed) + 1)
}

pub(super) fn run_success(columns: Vec<String>, started: Instant, qid: Option<i64>) -> BTreeMap<String, PackValue> {
    let mut meta = BTreeMap::new();
    meta.insert(
        "fields".into(),
        PackValue::List(columns.into_iter().map(PackValue::String).collect()),
    );
    meta.insert("t_first".into(), PackValue::Int(started.elapsed().as_millis() as i64));
    if let Some(q) = qid {
        meta.insert("qid".into(), PackValue::Int(q));
    }
    meta
}

/// The counters that are not zero, under Neo4j's names.
pub(super) fn stats(s: &QueryStats) -> PackValue {
    let counters = [
        ("nodes-created", s.nodes_created),
        ("nodes-deleted", s.nodes_deleted),
        ("relationships-created", s.relationships_created),
        ("relationships-deleted", s.relationships_deleted),
        ("properties-set", s.properties_set),
        ("labels-added", s.labels_added),
        ("labels-removed", s.labels_removed),
        ("indexes-added", s.indexes_added),
        ("indexes-removed", s.indexes_removed),
        ("constraints-added", s.constraints_added),
        ("constraints-removed", s.constraints_removed),
        ("system-updates", s.system_updates),
    ];
    let mut m: BTreeMap<String, PackValue> = counters
        .into_iter()
        .filter(|(_, n)| *n > 0)
        .map(|(k, n)| (k.to_string(), PackValue::Int(n as i64)))
        .collect();
    m.insert("contains-updates".into(), PackValue::Bool(s.contains_updates()));
    PackValue::Map(m)
}

/// A plan as Neo4j's nested map: `operatorType`, `args` (`Details`, `EstimatedRows`, and
/// for `PROFILE` `Rows` and `Time`), `identifiers`, `children`, and for `PROFILE` the
/// `rows` and `time` (nanoseconds) of each operator.
pub(super) fn plan_tree(plan: &PlanDescription) -> PackValue {
    fn node(plan: &PlanDescription, i: &mut usize) -> PackValue {
        let line = &plan.lines[*i];
        *i += 1;
        let (op, details) = line.operator.split_once(' ').unwrap_or((&line.operator, ""));
        let mut args = BTreeMap::new();
        if !details.is_empty() {
            args.insert("Details".to_string(), PackValue::str(details));
        }
        if let Some(e) = line.estimated_rows {
            args.insert("EstimatedRows".to_string(), PackValue::Float(e));
        }
        let mut m = BTreeMap::new();
        m.insert("operatorType".to_string(), PackValue::str(op));
        m.insert("identifiers".to_string(), PackValue::List(vec![]));
        if plan.profiled {
            let rows = line.rows.unwrap_or(0) as i64;
            let time = line.time.map_or(0, |t| t.as_nanos() as i64);
            m.insert("rows".to_string(), PackValue::Int(rows));
            m.insert("dbHits".to_string(), PackValue::Int(0));
            m.insert("time".to_string(), PackValue::Int(time));
            args.insert("Rows".to_string(), PackValue::Int(rows));
            args.insert("Time".to_string(), PackValue::Int(time));
        }
        m.insert("args".to_string(), PackValue::Map(args));
        let mut children = Vec::new();
        while *i < plan.lines.len() && plan.lines[*i].depth == line.depth + 1 {
            children.push(node(plan, i));
        }
        m.insert("children".to_string(), PackValue::List(children));
        PackValue::Map(m)
    }
    if plan.lines.is_empty() {
        return PackValue::Map(BTreeMap::new());
    }
    node(plan, &mut 0)
}
