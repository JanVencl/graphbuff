//! What every protocol (HTTP, Bolt, MCP) does around a statement it runs, so that they
//! agree: which database a role is checked on, the statements that are commands rather
//! than queries, and what happens while and after one runs: it is listed for
//! `SHOW TRANSACTIONS`, then counted, logged if slow, and audited.

use super::*;

use crate::running::{Guard, Info, Stop};

/// Who runs a statement, and over which connection.
pub(crate) struct Caller<'a> {
    pub protocol: &'static str,
    pub who: &'a Principal,
    /// The client's address.
    pub peer: &'a str,
    /// The connection's id, for `SHOW TRANSACTIONS` (`"http"` and `"mcp"` have none).
    pub connection: &'a str,
}

/// How a statement shows in `SHOW TRANSACTIONS` while it runs.
pub(crate) enum Listing<'a> {
    /// As a transaction of its own, stopped with this.
    Own(Stop),
    /// As the statement of the open transaction listed with this guard.
    Within(&'a Guard),
    /// Not at all: a command, or a statement whose transaction lists it itself.
    Unlisted,
}

/// A statement while it runs; [`Tracked::end`] records how it ended.
pub(crate) struct Tracked<'a> {
    ctx: &'a Ctx,
    protocol: &'static str,
    who: &'a Principal,
    peer: &'a str,
    database: String,
    text: &'a str,
    /// What it does, if it administers (see [`audit_action`]).
    action: Option<String>,
    started: Instant,
    own: Option<Guard>,
    within: Option<&'a Guard>,
}

impl Ctx {
    /// What `who` may do on database `name`. Roles are granted on databases, not on the
    /// aliases that name them, so an alias counts as the database it names.
    pub(crate) fn access_to(&self, who: &Principal, name: &str) -> Access {
        self.access_on(who, &self.mgr.resolve_name(name))
    }

    /// Parses `text` (or finds it parsed: graph queries are kept, with their plans); a
    /// statement that does not parse is counted as a failed query.
    pub(crate) fn parse(&self, protocol: &str, text: &str) -> Result<PreparedStatement, Error> {
        self.mgr.prepare(text).inspect_err(|e| self.metrics.query(protocol, Duration::ZERO, Some(e)))
    }

    /// A statement for the open transaction on database `name`: parsed as a query that
    /// may run there (see [`transaction_query`]), and allowed for `who`.
    pub(crate) fn transaction_statement(
        &self,
        who: &Principal,
        name: &str,
        text: &str,
        params: &BTreeMap<String, Value>,
    ) -> Result<PreparedStatement, Error> {
        let statement = transaction_query(name, self.mgr.prepare(text)?, params)?;
        let query = statement.query().expect("transaction_query takes graph queries only");
        let (needed, what) = authorize_query(&self.mgr, name, query);
        check_as(who, self.access_to(who, name), needed, what)?;
        Ok(statement)
    }

    /// Runs a user, transaction, settings, connection or locks command for `who`, which checks the caller's
    /// `access` itself; `None` for any other statement.
    pub(crate) fn command(
        &self,
        who: &Principal,
        access: Access,
        stmt: &Statement,
        params: &BTreeMap<String, Value>,
    ) -> Option<Result<QueryResult, Error>> {
        Some(match stmt {
            Statement::User(cmd) => self.user_command(who, access, cmd, params),
            Statement::Transaction(cmd) => self.transaction_command(who, access, cmd, params),
            Statement::Settings(cmd) => self.settings_command(access, cmd, params),
            Statement::Connection(cmd) => self.connection_command(who, access, cmd, params),
            Statement::Locks(cmd) => self.locks_command(access, cmd, params),
            _ => return None,
        })
    }

    /// Starts tracking statement `text` of `caller` on `database`. `action` is what it
    /// does if it administers ([`audit_action`]): it is audited, and logged in place of
    /// the text, which may hold a password.
    pub(crate) fn track<'a>(
        &'a self,
        caller: &Caller<'a>,
        database: &str,
        text: &'a str,
        action: Option<String>,
        listing: Listing<'a>,
    ) -> Tracked<'a> {
        let (own, within) = match listing {
            Listing::Own(stop) => {
                let info = Info {
                    database: database.to_string(),
                    who: caller.who.clone(),
                    protocol: caller.protocol,
                    connection: caller.connection.to_string(),
                    client: caller.peer.to_string(),
                };
                (Some(self.running.begin(info, stop, Some(text))), None)
            }
            Listing::Within(guard) => {
                guard.query(Some(text));
                (None, Some(guard))
            }
            Listing::Unlisted => (None, None),
        };
        Tracked {
            ctx: self,
            protocol: caller.protocol,
            who: caller.who,
            peer: caller.peer,
            database: database.to_string(),
            text,
            action,
            started: Instant::now(),
            own,
            within,
        }
    }
}

impl Tracked<'_> {
    /// The statement ended: it is unlisted, counted, logged if slow (a storage failure
    /// always), and audited if it administers. `failure` is its own failure, `None` when
    /// what stopped it was the client (gone, or done reading); `outcome` is the error it
    /// ended with, which the audit trail records either way.
    pub(crate) fn end(self, failure: Option<&Error>, outcome: Option<&Error>) {
        drop(self.own);
        if let Some(guard) = self.within {
            guard.query(None);
        }
        let ctx = self.ctx;
        let logged = self.action.as_deref().unwrap_or(self.text);
        ctx.finished(self.protocol, &self.database, self.who, logged, self.started.elapsed(), failure);
        if let Some(action) = &self.action {
            ctx.audit(self.protocol, self.peer, self.who, action, outcome.map(|e| e as &dyn std::fmt::Display));
        }
    }
}
