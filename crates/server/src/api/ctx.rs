//! The server context the HTTP API, Bolt and MCP share: logins, access, authorization
//! and the audit trail.

use super::*;

pub(crate) struct Ctx {
    pub mgr: Arc<DatabaseManager>,
    pub token: Option<String>,
    pub users: Option<Arc<Users>>,
    pub txs: Arc<Transactions>,
    /// The longest a query may run; requests may ask for less.
    pub query_timeout: Option<Duration>,
    /// The most memory a query may hold, in bytes.
    pub query_max_memory: Option<u64>,
    /// Where backups go; `None` turns the backup and restore endpoints off.
    pub backup_dir: Option<std::path::PathBuf>,
    pub log: Option<Arc<Log>>,
    /// Cancelled when shutdown stops waiting for queries to finish; every query runs
    /// with it or a child of it.
    pub abort: CancelHandle,
    /// `POST /db/{name}/test-procedure` is on (see [`crate::ServerConfig::test_procedures`]).
    pub test_procedures: bool,
    /// Failed logins, per client address and user name.
    pub throttle: Throttle,
    /// The open transactions, for `SHOW TRANSACTIONS`.
    pub running: Arc<crate::running::Running>,
    /// The client connections, for `SHOW CONNECTIONS`, and the closed ones.
    pub connections: Arc<crate::connections::Connections>,
    /// Counters for `GET /metrics`.
    pub metrics: crate::metrics::Metrics,
    /// What `SHOW SETTINGS` lists.
    pub settings: Vec<crate::Setting>,
}

/// Why a login was refused.
pub(crate) enum LoginError {
    /// Wrong or missing credentials.
    Wrong,
    /// Too many failed logins: none is tried for this long.
    Locked(Duration),
}

impl LoginError {
    /// The message for a client that is locked out for `d`.
    pub(crate) fn locked_message(d: Duration) -> String {
        format!("too many failed logins; try again in {} s", throttle::seconds(d))
    }
}

impl Ctx {
    /// Counts a finished query and logs it: a slow one to the query log, a storage failure
    /// as an error.
    pub(crate) fn finished(
        &self,
        protocol: &str,
        database: &str,
        who: &Principal,
        text: &str,
        elapsed: Duration,
        error: Option<&Error>,
    ) {
        self.metrics.query(protocol, elapsed, error);
        crate::connections::statement();
        let Some(log) = &self.log else { return };
        log.query(elapsed, protocol, database, audit_user(&who.label()), text);
        if let Some(e @ Error::Storage(_)) = error {
            log.error(format_args!("{protocol} query on database {database} failed: {e}"));
        }
    }

    /// Logs a failed login from `peer`.
    pub(crate) fn login_failed(&self, protocol: &str, peer: &str, user: &str) {
        self.metrics.failed_login(protocol);
        if let Some(log) = &self.log {
            log.security(format_args!("{protocol} {peer} {} LOGIN: failed", audit_user(user)));
            let user = if user.is_empty() { String::new() } else { format!(" as `{user}`") };
            log.warn(format_args!("failed login ({protocol}) from {peer}{user}"));
        }
    }

    /// Writes `action` by `who` from `peer`, and whether it failed, to `security.log`.
    pub(crate) fn audit(
        &self,
        protocol: &str,
        peer: &str,
        who: &Principal,
        action: &str,
        failure: Option<&dyn std::fmt::Display>,
    ) {
        let Some(log) = &self.log else { return };
        let name = who.label();
        let user = audit_user(&name);
        match failure {
            None => log.security(format_args!("{protocol} {peer} {user} {action}: ok")),
            Some(e) => log.security(format_args!("{protocol} {peer} {user} {action}: failed: {e}")),
        }
    }

    /// Runs `attempt`, a login from `peer` as `user` (empty for a token), unless failed
    /// logins have locked that client out. A failure is logged and counted when
    /// `counts` (the client sent credentials); a success clears the count.
    pub(crate) fn throttled_login(
        &self,
        protocol: &str,
        peer: &str,
        user: &str,
        counts: bool,
        attempt: impl FnOnce() -> Option<Principal>,
    ) -> Result<Principal, LoginError> {
        if !self.auth_required() {
            crate::connections::logged_in(Some(&Principal::Open));
            return Ok(Principal::Open);
        }
        let addr = throttle::peer_addr(peer);
        if let Some(wait) = self.throttle.locked(addr, user, Instant::now()) {
            return Err(LoginError::Locked(wait));
        }
        if let Some(who) = attempt() {
            self.throttle.succeeded(addr, user);
            crate::connections::logged_in(Some(&who));
            return Ok(who);
        }
        self.login_failed(protocol, peer, user);
        if counts && let Some(lockout) = self.throttle.failed(addr, user, Instant::now()) {
            self.metrics.lockout();
            if let Some(log) = &self.log {
                log.security(format_args!(
                    "{protocol} {peer} {} LOGIN: locked out for {} s",
                    audit_user(user),
                    throttle::seconds(lockout)
                ));
                let user = if user.is_empty() { String::new() } else { format!(" as `{user}`") };
                log.warn(format_args!(
                    "too many failed logins ({protocol}) from {peer}{user}: locked out for {} s",
                    throttle::seconds(lockout)
                ));
            }
        }
        Err(LoginError::Wrong)
    }

    /// The limits for a query that asked for `requested` milliseconds (if anything).
    pub(crate) fn query_options(&self, requested: Option<Duration>) -> QueryOptions {
        QueryOptions {
            timeout: match (requested, self.query_timeout) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            },
            // A handle of its own, so that `TERMINATE TRANSACTIONS` stops only this query.
            cancel: Some(self.abort.child()),
            max_memory: self.query_max_memory,
        }
    }

    /// Whether clients must log in: with a token or with user accounts.
    pub(crate) fn auth_required(&self) -> bool {
        self.token.is_some() || self.users.is_some()
    }

    /// Who `user` with `password` is: a user account whose password it is, or (any
    /// user name) the holder of the server token.
    pub(crate) fn login(&self, user: &str, password: &str) -> Option<Principal> {
        if !self.auth_required() {
            return Some(Principal::Open);
        }
        if let Some(users) = &self.users
            && users.authenticate(user, password)
        {
            return Some(Principal::User(user.to_string()));
        }
        match &self.token {
            Some(t) if same_secret(password, t) => Some(Principal::Token),
            _ => None,
        }
    }

    /// Who the bearer credential `token` belongs to: the holder of the server token, or an
    /// API token.
    /// The login of a bearer token at an endpoint: the MCP endpoint's public URL
    /// (`audience`), or `None` elsewhere. An OAuth access token logs in only at the
    /// endpoint it was issued for.
    pub(crate) fn bearer_login(&self, token: &str, audience: Option<&str>) -> Option<Principal> {
        match &self.token {
            Some(t) if same_secret(token, t) => Some(Principal::Token),
            _ => {
                let users = self.users.as_ref()?;
                let who = users.authenticate_token(token)?;
                if let Principal::ApiToken { id, .. } = &who
                    && let Some(a) = users.token_audience(id)
                    && Some(a.as_str()) != audience
                {
                    return None;
                }
                Some(who)
            }
        }
    }

    /// What `who` may do now on every database; `None` if the account or API token no
    /// longer exists, or the token has expired.
    pub(crate) fn access(&self, who: &Principal) -> Option<Access> {
        match who {
            Principal::Open | Principal::Token => Some(Access::Admin),
            Principal::User(name) => self.users.as_ref()?.access(name),
            Principal::ApiToken { id, .. } => self.users.as_ref()?.token_access(id),
        }
    }

    /// What `who` may do on database `db` (roles held everywhere, or there).
    pub(crate) fn access_on(&self, who: &Principal, db: &str) -> Access {
        match who {
            Principal::Open | Principal::Token => Access::Admin,
            Principal::User(name) => self.users.as_ref().and_then(|u| u.access_on(name, db)).unwrap_or(Access::None),
            Principal::ApiToken { id, .. } => {
                self.users.as_ref().and_then(|u| u.token_access_on(id, db)).unwrap_or(Access::None)
            }
        }
    }

    /// The most `who` may do on some database.
    pub(crate) fn best_access(&self, who: &Principal) -> Access {
        match who {
            Principal::Open | Principal::Token => Access::Admin,
            Principal::User(name) => self.users.as_ref().and_then(|u| u.best_access(name)).unwrap_or(Access::None),
            Principal::ApiToken { id, .. } => {
                self.users.as_ref().and_then(|u| u.token_best_access(id)).unwrap_or(Access::None)
            }
        }
    }

    /// Checks that `who` may run `stmt`, whose session is on database `current` (user and
    /// transaction commands check for themselves). A query needs the role on the database
    /// it runs on (its `USE`, else `current`); `SHOW DATABASES` a role on some database;
    /// other database commands the admin role.
    pub(crate) fn authorize(
        &self,
        who: &Principal,
        stmt: &Statement,
        current: &str,
        params: &BTreeMap<String, Value>,
    ) -> Result<(), Error> {
        let (needed, what, db) = match stmt {
            Statement::Query { use_db, query } => {
                let db = match use_db {
                    Some(n) => users::resolve(n, params, "database name")?,
                    None => current.to_string(),
                };
                let (needed, what) = authorize_query(&self.mgr, &db, query);
                (needed, what, db)
            }
            Statement::Use(n) => (Access::Read, "reading", users::resolve(n, params, "database name")?),
            Statement::Database(cmd) if cmd.is_show() => {
                return check(self.best_access(who), Access::Read, "reading");
            }
            Statement::Database(cmd) => {
                return check(self.access(who).unwrap_or(Access::None), Access::Admin, cmd.name());
            }
            Statement::User(_)
            | Statement::Transaction(_)
            | Statement::Settings(_)
            | Statement::Connection(_)
            | Statement::Locks(_) => return Ok(()),
        };
        // Roles are granted on databases, not on the aliases that name them.
        check_as(who, self.access_to(who, &db), needed, what)
    }

    /// Runs a user command for `who`.
    pub(crate) fn user_command(
        &self,
        who: &Principal,
        access: Access,
        cmd: &graphbuff::cypher::ast::UserCommand,
        params: &BTreeMap<String, Value>,
    ) -> Result<QueryResult, Error> {
        let Some(users) = &self.users else {
            return Err(Error::Unsupported(format!(
                "{}: this server has no user accounts",
                cmd.name()
            )));
        };
        // A role is granted on a database that exists (revoking cleans up after one that
        // is gone, too).
        if let graphbuff::cypher::ast::UserCommand::Grant { database: Some(db), .. } = cmd
            && access == Access::Admin
        {
            let db = users::resolve(db, params, "database name")?;
            self.mgr.database(&db)?;
        }
        // A token is limited to databases that exist, by their names rather than aliases.
        if let UserCommand::CreateToken { name, user, write, databases, expires } = cmd
            && !databases.is_empty()
            && !matches!(who, Principal::ApiToken { .. })
        {
            // Like listing databases: which ones exist is not for everyone.
            check(self.best_access(who), Access::Read, "CREATE TOKEN ON DATABASE")?;
            let resolve = |db: &DbName| {
                let db = users::resolve(db, params, "database name")?;
                self.mgr.database(&db)?;
                Ok(DbName::Name(self.mgr.resolve_name(&db)))
            };
            let databases = databases.iter().map(resolve).collect::<Result<Vec<_>, Error>>()?;
            let cmd = UserCommand::CreateToken { name: name.clone(), user: user.clone(), write: *write, databases, expires: *expires };
            return users::run(users, who, access, &cmd, params);
        }
        users::run(users, who, access, cmd, params)
    }
}

/// A user name in `security.log`: `-` for none.
fn audit_user(user: &str) -> &str {
    if user.is_empty() { "-" } else { user }
}

/// What an administrative statement does, for `security.log` (never a password); `None`
/// for other statements.
pub(crate) fn audit_action(stmt: &Statement, params: &BTreeMap<String, Value>) -> Option<String> {
    let name = |n: &DbName| match users::resolve(n, params, "name") {
        Ok(s) => s,
        Err(_) => match n {
            DbName::Name(s) => s.clone(),
            DbName::Param(p) => format!("${p}"),
        },
    };
    let names = |ns: &[DbName]| ns.iter().map(name).collect::<Vec<_>>().join(", ");
    let on = |db: &Option<DbName>| db.as_ref().map_or_else(String::new, |d| format!(" ON DATABASE {}", name(d)));
    Some(match stmt {
        Statement::Database(cmd) if cmd.is_show() => return None,
        Statement::Database(cmd) => match cmd {
            DatabaseCommand::Alter { name: n, read_only, .. } => {
                format!("ALTER DATABASE {} SET ACCESS READ {}", name(n), if *read_only { "ONLY" } else { "WRITE" })
            }
            DatabaseCommand::AlterOptions { name: n, options, .. } => {
                let keys: Vec<&str> = options.iter().map(|(k, _)| k.as_str()).collect();
                format!("ALTER DATABASE {} SET OPTION {}", name(n), keys.join(", "))
            }
            DatabaseCommand::Create { name: n, .. } | DatabaseCommand::Drop { name: n, .. } => {
                format!("{} {}", cmd.name(), name(n))
            }
            DatabaseCommand::CreateAlias { alias, target, .. } | DatabaseCommand::AlterAlias { alias, target, .. } => {
                format!("{} {} FOR DATABASE {}", cmd.name(), name(alias), name(target))
            }
            DatabaseCommand::DropAlias { alias, .. } => format!("DROP ALIAS {}", name(alias)),
            _ => cmd.name().to_string(),
        },
        Statement::User(cmd) if cmd.is_updating() => match cmd {
            UserCommand::Create { name: n, .. } | UserCommand::Alter { name: n, .. } | UserCommand::Drop { name: n, .. } => {
                format!("{} {}", cmd.name(), name(n))
            }
            UserCommand::Rename { from, to, .. } => format!("RENAME USER {} TO {}", name(from), name(to)),
            UserCommand::Grant { roles, database, users } => {
                format!("GRANT ROLE {}{} TO {}", names(roles), on(database), names(users))
            }
            UserCommand::Revoke { roles, database, users } => {
                format!("REVOKE ROLE {}{} FROM {}", names(roles), on(database), names(users))
            }
            UserCommand::CreateToken { name: n, user, write, databases, .. } => {
                let of = user.as_ref().map_or_else(String::new, |u| format!(" FOR USER {}", name(u)));
                let on = if databases.is_empty() { String::new() } else { format!(" ON DATABASE {}", names(databases)) };
                format!("CREATE TOKEN {}{of} ACCESS {}{on}", name(n), if *write { "WRITE" } else { "READ" })
            }
            UserCommand::DropToken { name: n, user, .. } => {
                let of = user.as_ref().map_or_else(String::new, |u| format!(" FOR USER {}", name(u)));
                format!("DROP TOKEN {}{of}", name(n))
            }
            _ => cmd.name().to_string(),
        },
        Statement::Transaction(cmd) if cmd.terminate => match crate::running::ids(&cmd.ids, params) {
            Ok(ids) => format!("TERMINATE TRANSACTIONS {}", ids.join(", ")),
            Err(_) => cmd.name().to_string(),
        },
        Statement::Connection(cmd) if cmd.action == ConnectionAction::Terminate => {
            match crate::running::ids(&cmd.ids, params) {
                Ok(ids) => format!("TERMINATE CONNECTIONS {}", ids.join(", ")),
                Err(_) => cmd.name().to_string(),
            }
        }
        _ => return None,
    })
}

/// The access `query` on database `db` needs, and what it does: it writes if it has a
/// clause that writes or calls one of the database's write procedures.
pub(crate) fn authorize_query(mgr: &DatabaseManager, db: &str, query: &Query) -> (Access, &'static str) {
    let writes = query.is_updating() || mgr.database(db).is_ok_and(|d| d.writes(query));
    if writes && query.mode != QueryMode::Explain {
        (Access::Write, "writing")
    } else {
        (Access::Read, "reading")
    }
}

pub(crate) fn check(access: Access, needed: Access, what: &str) -> Result<(), Error> {
    if access >= needed {
        return Ok(());
    }
    let role = match needed {
        Access::None | Access::Read => "reader",
        Access::Write => "editor",
        Access::Admin => "admin",
    };
    Err(Error::Forbidden(format!("{what} needs the {role} role (or a stronger one)")))
}

/// As [`check`] for `who`; says so if an API token's own limits may be why it is refused.
pub(crate) fn check_as(who: &Principal, access: Access, needed: Access, what: &str) -> Result<(), Error> {
    check(access, needed, what).map_err(|e| match (who, e) {
        (Principal::ApiToken { .. }, Error::Forbidden(m)) => {
            Error::Forbidden(format!("{m}, or an API token whose access and databases allow it"))
        }
        (_, e) => e,
    })
}

/// Why a principal without access is refused.
pub(crate) fn no_access(who: &Principal) -> &'static str {
    match who {
        Principal::ApiToken { .. } => "the API token has expired or was dropped",
        _ => "the user no longer exists",
    }
}

/// Compares in constant time, so the response time does not reveal a matching prefix.
pub(crate) fn same_secret(given: &str, secret: &str) -> bool {
    crypto::same_bytes(given.as_bytes(), secret.as_bytes())
}
