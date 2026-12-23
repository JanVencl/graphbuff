//! A connection's session: the message loop, `HELLO`/`LOGON`, authorization and `ROUTE`.

use super::*;

/// What a message did to the connection.
pub(super) enum Flow {
    Continue,
    Close,
}

/// What the connection's thread waits for next.
pub(super) enum Event {
    Message(u8, Vec<PackValue>),
    /// No message before the deadline.
    Idle,
    /// The open transaction was terminated (`TERMINATE TRANSACTIONS`).
    Terminated,
    /// The client left or broke the protocol, or the server is stopping.
    Close,
}

/// A result computed by `RUN`, waiting for `PULL` or `DISCARD`.
pub(super) struct Pending {
    pub(super) rows: std::vec::IntoIter<Vec<ResultValue>>,
    /// Whether the result has columns, and rows (for the GQL status, 5.6+).
    pub(super) has_columns: bool,
    pub(super) has_rows: bool,
    pub(super) stats: QueryStats,
    pub(super) plan: Option<PlanDescription>,
    pub(super) db: String,
    pub(super) started: Instant,
}

impl Pending {
    pub(super) fn new(r: QueryResult, db: String, started: Instant) -> (Pending, Vec<String>) {
        let pending = Pending {
            has_columns: !r.columns.is_empty(),
            has_rows: !r.rows.is_empty(),
            rows: r.rows.into_iter(),
            stats: r.stats,
            plan: r.plan,
            db,
            started,
        };
        (pending, r.columns)
    }
}

pub(super) struct Conn<'s> {
    pub(super) shared: &'s Shared,
    pub(super) out: BufWriter<Stream>,
    pub(super) inbox: Receiver<Incoming>,
    pub(super) control: &'s Control,
    pub(super) local: SocketAddr,
    /// The client's address, for the log.
    pub(super) peer: String,
    pub(super) version: (u8, u8),
    /// The version was picked from the manifest (HELLO then reports it).
    pub(super) by_manifest: bool,
    /// Whether date-times travel as UTC instants (Bolt 5, or the 4.4 `utc` patch).
    pub(super) utc: bool,
    pub(super) hello: bool,
    /// Who logged in; `None` before that.
    pub(super) who: Option<Principal>,
    /// After a failure, messages are ignored until `RESET`.
    pub(super) failed: bool,
    /// A failure to report on the next message (a transaction that timed out).
    pub(super) pending_failure: Option<Failure>,
    /// The connection's id (`bolt-N`), set by `HELLO`.
    pub(super) connection: String,
    /// While an explicit transaction is open: cancelled by `TERMINATE TRANSACTIONS`.
    pub(super) tx_stop: Option<CancelHandle>,
    /// A message read while streaming that ended the stream, handled next.
    pub(super) stashed: Option<(u8, Fields)>,
    /// The connection as `SHOW CONNECTIONS` lists it.
    pub(super) listed: Option<std::sync::Arc<crate::connections::Entry>>,
    /// The message being sent, encoded (kept between messages for its capacity).
    pub(super) message: Vec<u8>,
}

pub(super) type Fields = Vec<PackValue>;

/// The most message buffer a connection keeps between messages.
const MESSAGE_KEPT: usize = 64 * 1024;
pub(super) type Params = BTreeMap<String, Value>;
pub(super) type Extra = BTreeMap<String, PackValue>;

impl Conn<'_> {
    pub(super) fn at_least(&self, major: u8, minor: u8) -> bool {
        self.version >= (major, minor)
    }

    // ---- writing ----

    pub(super) fn send(&mut self, tag: u8, fields: Fields) -> io::Result<()> {
        self.message(|buf| packstream::encode(buf, &PackValue::Struct { tag, fields }));
        self.send_message()
    }

    /// Sends a `RECORD` of `row`, encoded straight into the message. Fails, sending nothing,
    /// if the running query must stop.
    pub(super) fn send_record(&mut self, row: &[ResultValue]) -> graphbuff::Result<io::Result<()>> {
        let enc = Encoder {
            element_ids: self.version.0 >= 5,
            utc: self.utc,
        };
        self.message(|buf| {
            packstream::encode_struct_header(buf, RECORD, 1);
            packstream::encode_list_header(buf, row.len());
            row.iter().try_for_each(|v| enc.write_result(buf, v))
        })
        .inspect_err(|_| self.message = Vec::new())?;
        Ok(self.send_message())
    }

    /// Makes what `encode` writes the message to send.
    fn message<T>(&mut self, encode: impl FnOnce(&mut Vec<u8>) -> T) -> T {
        self.message.clear();
        encode(&mut self.message)
    }

    /// Sends the message, in chunks.
    fn send_message(&mut self) -> io::Result<()> {
        let buf = std::mem::take(&mut self.message);
        let sent = (|| {
            for chunk in buf.chunks(u16::MAX as usize) {
                self.out.write_all(&(chunk.len() as u16).to_be_bytes())?;
                self.out.write_all(chunk)?;
            }
            self.out.write_all(&[0, 0])
        })();
        // A large result's last row should not stay held: keep a modest buffer only.
        if buf.capacity() <= MESSAGE_KEPT {
            self.message = buf;
        }
        sent
    }

    pub(super) fn success(&mut self, meta: BTreeMap<String, PackValue>) -> io::Result<()> {
        self.send(SUCCESS, vec![PackValue::Map(meta)])
    }

    pub(super) fn ignored(&mut self) -> io::Result<()> {
        self.send(IGNORED, vec![])
    }

    /// Reports a failure; later messages are ignored until `RESET`. From 5.7 it is a GQL
    /// error: `neo4j_code` (for `code`), `gql_status`, `description` and
    /// `diagnostic_record`.
    pub(super) fn fail(&mut self, f: Failure) -> io::Result<()> {
        self.failed = true;
        let meta = if self.at_least(5, 7) {
            let (status, description) = gql_status(f.code);
            PackValue::map([
                ("neo4j_code", PackValue::str(f.code)),
                ("message", PackValue::String(f.message)),
                ("gql_status", PackValue::str(status)),
                ("description", PackValue::str(description)),
                ("diagnostic_record", diagnostic_record(&[("_classification", classification(f.code))])),
            ])
        } else {
            PackValue::map([("code", PackValue::str(f.code)), ("message", PackValue::String(f.message))])
        };
        self.send(FAILURE, vec![meta])
    }

    // ---- reading ----

    /// The next message, flushing the answers written so far before waiting.
    pub(super) fn next(&mut self, deadline: Option<Instant>) -> io::Result<Event> {
        if let Some((tag, fields)) = self.stashed.take() {
            return Ok(Event::Message(tag, fields));
        }
        let terminated = |c: &Self| c.tx_stop.as_ref().is_some_and(CancelHandle::is_cancelled);
        let closed = |c: &Self| c.listed.as_ref().is_some_and(|e| e.is_terminated());
        if closed(self) {
            return Ok(Event::Close);
        }
        if terminated(self) {
            return Ok(Event::Terminated);
        }
        let incoming = match self.inbox.try_recv() {
            Ok(m) => m,
            Err(TryRecvError::Disconnected) => return Ok(Event::Close),
            Err(TryRecvError::Empty) => {
                self.out.flush()?;
                loop {
                    if self.shared.stop() || closed(self) {
                        return Ok(Event::Close);
                    }
                    if terminated(self) {
                        return Ok(Event::Terminated);
                    }
                    let mut wait = POLL;
                    if let Some(d) = deadline {
                        let left = d.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            return Ok(Event::Idle);
                        }
                        wait = wait.min(left);
                    }
                    match self.inbox.recv_timeout(wait) {
                        Ok(m) => break m,
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return Ok(Event::Close),
                    }
                }
            }
        };
        if self.shared.stop() {
            return Ok(Event::Close);
        }
        match incoming {
            Incoming::Message { tag, fields } => Ok(Event::Message(tag, fields)),
            Incoming::Bad(message) => {
                self.fail(Failure::invalid(message))?;
                Ok(Event::Close)
            }
        }
    }

    /// Handles a `RESET`: everything before it is forgotten.
    pub(super) fn reset(&mut self) -> io::Result<()> {
        self.control.resets.fetch_sub(1, Ordering::SeqCst);
        self.failed = false;
        self.pending_failure = None;
        self.success(BTreeMap::new())
    }

    /// Runs `f` so that a `RESET` (or the client leaving, or shutdown) can cancel it.
    /// `None`: a `RESET` came first, or cancelled it; the message is then ignored.
    pub(super) fn interruptible<T>(
        &self,
        timeout: Option<Duration>,
        f: impl FnOnce(&QueryOptions) -> graphbuff::Result<T>,
    ) -> Option<graphbuff::Result<T>> {
        let base = self.tx_stop.as_ref().unwrap_or(&self.shared.ctx.abort);
        interruptible(self.control, base, self.shared.ctx.query_max_memory, timeout, f)
    }

    // ---- the message loop ----

    pub(super) fn run(&mut self) -> io::Result<()> {
        let mut streaming: Option<Pending> = None;
        loop {
            let (tag, fields) = match self.next(None)? {
                Event::Message(t, f) => (t, f),
                Event::Idle | Event::Close | Event::Terminated => return Ok(()),
            };
            match tag {
                GOODBYE => return Ok(()),
                RESET => {
                    streaming = None;
                    self.reset()?;
                    continue;
                }
                _ if self.control.reset_pending() => {
                    self.ignored()?;
                    continue;
                }
                _ => {}
            }
            if !self.hello {
                if tag != HELLO {
                    self.fail(Failure::invalid("the first message must be HELLO"))?;
                    return Ok(());
                }
                match self.hello(fields)? {
                    Flow::Continue => continue,
                    Flow::Close => return Ok(()),
                }
            }
            if self.failed {
                self.ignored()?;
                continue;
            }
            if let Some(f) = self.pending_failure.take() {
                self.fail(f)?;
                continue;
            }
            if self.who.is_none() {
                if tag == LOGON {
                    match self.logon(fields)? {
                        Flow::Continue => continue,
                        Flow::Close => return Ok(()),
                    }
                }
                self.fail(Failure::new(UNAUTHORIZED, "authenticate with LOGON first"))?;
                return Ok(());
            }
            match tag {
                RUN if streaming.is_none() => streaming = self.run_autocommit(fields)?,
                PULL | DISCARD if streaming.is_some() => {
                    let p = streaming.as_mut().expect("checked");
                    if self.stream(p, tag == PULL, &fields, true)? {
                        streaming = None;
                    }
                }
                BEGIN if streaming.is_none() => {
                    if let Flow::Close = self.begin(fields)? {
                        return Ok(());
                    }
                }
                ROUTE => self.route(fields)?,
                TELEMETRY if self.at_least(5, 4) => self.success(BTreeMap::new())?,
                LOGOFF if self.at_least(5, 1) => {
                    streaming = None;
                    self.who = None;
                    crate::connections::logged_in(None);
                    self.success(BTreeMap::new())?;
                }
                RUN | BEGIN => self.fail(Failure::invalid("a result is still open: PULL or DISCARD it first"))?,
                PULL | DISCARD => self.fail(Failure::invalid("there is no result to PULL or DISCARD"))?,
                COMMIT | ROLLBACK => self.fail(Failure::invalid("there is no open transaction"))?,
                HELLO | LOGON => self.fail(Failure::invalid("already authenticated"))?,
                other => self.fail(Failure::invalid(format!("unknown message 0x{other:02X}")))?,
            }
        }
    }

    // ---- authentication ----

    /// Who `auth` (`scheme`, `principal`, `credentials`) logs in as: `basic` with a
    /// user's name and password, or with the server token as the password (any name);
    /// `bearer` with the token.
    /// Fails with the failure to send: wrong credentials, or locked out after too many.
    pub(super) fn login(&self, auth: &BTreeMap<String, PackValue>) -> Result<Principal, Failure> {
        let ctx = &self.shared.ctx;
        let text = |key: &str| match auth.get(key) {
            Some(PackValue::String(s)) => s.as_str(),
            _ => "",
        };
        let scheme = text("scheme");
        let user = match scheme {
            "basic" => text("principal").to_string(),
            "bearer" => crate::users::bearer_name(text("credentials")),
            _ => String::new(),
        };
        let counts = matches!(scheme, "basic" | "bearer");
        let attempt = || match scheme {
            "basic" => ctx.login(text("principal"), text("credentials")),
            "bearer" => ctx.bearer_login(text("credentials"), None),
            _ => None,
        };
        let who = ctx.throttled_login("bolt", &self.peer, &user, counts, attempt).map_err(|e| match e {
            api::LoginError::Wrong => Failure::new(UNAUTHORIZED, "wrong or missing credentials"),
            api::LoginError::Locked(wait) => Failure::new(RATE_LIMIT, api::LoginError::locked_message(wait)),
        })?;
        // An expired API token.
        match ctx.access(&who) {
            Some(_) => Ok(who),
            None => Err(Failure::new(UNAUTHORIZED, api::no_access(&who))),
        }
    }

    /// What the logged-in client may do now.
    pub(super) fn access(&self) -> Result<(&Principal, Access), Failure> {
        let who = self.who.as_ref().ok_or_else(|| Failure::new(UNAUTHORIZED, "not logged in"))?;
        match self.shared.ctx.access(who) {
            Some(a) => Ok((who, a)),
            None => Err(Failure::new(UNAUTHORIZED, api::no_access(who))),
        }
    }

    pub(super) fn hello(&mut self, fields: Fields) -> io::Result<Flow> {
        let Some(PackValue::Map(extra)) = fields.into_iter().next() else {
            self.fail(Failure::invalid("HELLO takes a map"))?;
            return Ok(Flow::Close);
        };
        // From 5.1 the credentials come with LOGON.
        if !self.at_least(5, 1) {
            match self.login(&extra) {
                Ok(who) => self.who = Some(who),
                Err(failure) => {
                    self.fail(failure)?;
                    return Ok(Flow::Close);
                }
            }
        }
        self.hello = true;
        if let Some(PackValue::String(agent)) = extra.get("user_agent") {
            crate::connections::user_agent(agent);
        }
        let mut meta = BTreeMap::new();
        // Drivers expect a server agent of the form `Neo4j/x.y.z`.
        meta.insert(
            "server".into(),
            PackValue::String(format!(
                "Neo4j/{}.{}.0-graphbuff-{}",
                self.version.0,
                self.version.1,
                env!("CARGO_PKG_VERSION")
            )),
        );
        self.connection = self.listed.as_ref().map_or_else(|| "bolt".into(), |e| e.id.clone());
        meta.insert("connection_id".into(), PackValue::String(self.connection.clone()));
        if self.by_manifest {
            meta.insert(
                "protocol_version".into(),
                PackValue::String(format!("{}.{}", self.version.0, self.version.1)),
            );
        }
        if self.version == (4, 4)
            && let Some(PackValue::List(patches)) = extra.get("patch_bolt")
            && patches.contains(&PackValue::str("utc"))
        {
            self.utc = true;
            meta.insert("patch_bolt".into(), PackValue::List(vec![PackValue::str("utc")]));
        }
        self.success(meta)?;
        Ok(Flow::Continue)
    }

    pub(super) fn logon(&mut self, fields: Fields) -> io::Result<Flow> {
        let Some(PackValue::Map(auth)) = fields.into_iter().next() else {
            self.fail(Failure::invalid("LOGON takes a map"))?;
            return Ok(Flow::Close);
        };
        match self.login(&auth) {
            Ok(who) => self.who = Some(who),
            Err(failure) => {
                self.fail(failure)?;
                return Ok(Flow::Close);
            }
        }
        self.success(BTreeMap::new())?;
        Ok(Flow::Continue)
    }

    // ---- statements ----

    /// The database named by an `extra` map's `db` (the default one when missing), and
    /// whether it exists.
    pub(super) fn database_name(&self, extra: &BTreeMap<String, PackValue>) -> Result<String, Failure> {
        match extra.get("db") {
            None | Some(PackValue::Null) => Ok(self.shared.ctx.mgr.default_database()),
            Some(PackValue::String(s)) if s.is_empty() => Ok(self.shared.ctx.mgr.default_database()),
            Some(PackValue::String(s)) => match self.shared.ctx.mgr.database(s) {
                Ok(_) => Ok(s.to_ascii_lowercase()),
                Err(_) if s.eq_ignore_ascii_case(SYSTEM_DB) => Ok(SYSTEM_DB.to_string()),
                Err(_) => Err(Failure::new(DATABASE_NOT_FOUND, format!("database `{s}` does not exist"))),
            },
            Some(other) => Err(Failure::invalid(format!("`db` must be a string, got {}", other.type_name()))),
        }
    }

    /// Whether `name` (from [`Self::database_name`]) is the `system` database, which
    /// cannot be queried, so it only runs database and user commands.
    pub(super) fn is_system(&self, name: &str) -> bool {
        name == SYSTEM_DB
    }

    /// Checks the parts of an `extra` map that are not supported, and returns the time
    /// limit it asks for (`tx_timeout`, in milliseconds), capped by the server's.
    pub(super) fn time_limit(&self, extra: &BTreeMap<String, PackValue>) -> Result<Option<Duration>, Failure> {
        if let Some(PackValue::String(_)) = extra.get("imp_user") {
            return Err(Failure::new(NOT_SUPPORTED, "impersonation (imp_user) is not supported"));
        }
        let requested = match extra.get("tx_timeout") {
            None | Some(PackValue::Null) => None,
            Some(PackValue::Int(ms)) if *ms > 0 => Some(Duration::from_millis(*ms as u64)),
            // Zero (or less) means the server's limit, as in Neo4j.
            Some(PackValue::Int(_)) => None,
            Some(other) => {
                return Err(Failure::invalid(format!(
                    "`tx_timeout` must be an integer, got {}",
                    other.type_name()
                )));
            }
        };
        Ok(self.shared.ctx.query_options(requested).timeout)
    }

    /// `RUN`'s fields: the query, its parameters and the extra map.
    pub(super) fn run_fields(fields: Fields) -> Result<(String, Params, Extra), Failure> {
        let mut it = fields.into_iter();
        let (Some(PackValue::String(query)), params, extra) = (it.next(), it.next(), it.next()) else {
            return Err(Failure::invalid("RUN takes a query string, a parameter map and a map"));
        };
        let params = match params {
            None | Some(PackValue::Null) => BTreeMap::new(),
            Some(PackValue::Map(m)) => m
                .into_iter()
                .map(|(k, v)| Ok((k, to_value(v)?)))
                .collect::<Result<_, Failure>>()?,
            Some(other) => {
                return Err(Failure::invalid(format!(
                    "the parameters must be a map, got {}",
                    other.type_name()
                )));
            }
        };
        let extra = match extra {
            None | Some(PackValue::Null) => BTreeMap::new(),
            Some(PackValue::Map(m)) => m,
            Some(other) => return Err(Failure::invalid(format!("RUN's extra must be a map, got {}", other.type_name()))),
        };
        Ok((query, params, extra))
    }

    /// `ROUTE`: this server is the only member, and serves every role.
    pub(super) fn route(&mut self, fields: Fields) -> io::Result<()> {
        let mut it = fields.into_iter();
        let routing = it.next();
        let _bookmarks = it.next();
        let db = match it.next() {
            Some(PackValue::Map(extra)) => extra,
            Some(PackValue::String(s)) => BTreeMap::from([("db".to_string(), PackValue::String(s))]),
            _ => BTreeMap::new(),
        };
        if let Some(PackValue::String(_)) = db.get("imp_user") {
            return self.fail(Failure::new(NOT_SUPPORTED, "impersonation (imp_user) is not supported"));
        }
        let name = match self.database_name(&db) {
            Ok(n) => n,
            Err(f) => return self.fail(f),
        };
        // The address the client used, if it said; else the one it connected to.
        let address = match &routing {
            Some(PackValue::Map(m)) => match m.get("address") {
                Some(PackValue::String(a)) if !a.is_empty() => a.clone(),
                _ => self.local.to_string(),
            },
            _ => self.local.to_string(),
        };
        let servers = ["WRITE", "READ", "ROUTE"]
            .into_iter()
            .map(|role| {
                PackValue::map([
                    ("addresses", PackValue::List(vec![PackValue::String(address.clone())])),
                    ("role", PackValue::str(role)),
                ])
            })
            .collect();
        let table = PackValue::map([
            ("ttl", PackValue::Int(300)),
            ("db", PackValue::String(name)),
            ("servers", PackValue::List(servers)),
        ]);
        self.success(BTreeMap::from([("rt".into(), table)]))
    }
}
