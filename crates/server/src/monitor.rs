//! `SHOW CONNECTIONS`, `TERMINATE CONNECTIONS`, `SHOW CONNECTION HISTORY` and
//! `SHOW LOCKS`: what administrators see of the server's sessions.
//!
//! Like `SHOW TRANSACTIONS`, each command makes rows and runs the command's `YIELD`,
//! `WHERE` and `RETURN` on them ([`crate::running::project`]).
//!
//! - `SHOW CONNECTIONS` lists the open client connections (see [`crate::connections`]):
//!   everyone's for administrators, a user's own for other users.
//! - `TERMINATE CONNECTIONS ids` closes connections, terminating (rolling back) the
//!   transactions they run. Administrators may terminate any; users their own.
//! - `SHOW CONNECTION HISTORY` lists the connections that have closed, newest last (see
//!   [`crate::history`]): everyone's for administrators, a user's own for other users.
//! - `SHOW LOCKS [databases]` (administrators) lists the databases whose write lock is
//!   held or waited for (or the databases named, locked or not): the transaction that
//!   holds it, the nodes and relationships it has created, deleted or changed so far
//!   (locked until it ends), and the transactions waiting for it.

use std::collections::BTreeMap;

use graphbuff::cypher::ast::{ConnectionAction, ConnectionCommand, LocksCommand};
use graphbuff::{Error, LockStatus, QueryResult, Value};

use crate::api::{Ctx, check};
use crate::running::{Stop, ids, project, s, username};
use crate::users::{Access, Principal};

/// At most this many ids are listed in `lockedNodes` and `lockedRelationships`;
/// `lockedNodeCount` and `lockedRelationshipCount` count them all.
pub(crate) const LOCKED_LIST_LIMIT: usize = 1000;

fn time(i: usize) -> String {
    format!("toString(datetime.fromEpochMillis(r[{i}]))")
}

fn time_or_null(i: usize) -> String {
    format!("CASE WHEN r[{i}] IS NULL THEN null ELSE toString(datetime.fromEpochMillis(r[{i}])) END")
}

fn duration_or_null(i: usize) -> String {
    format!("CASE WHEN r[{i}] IS NULL THEN null ELSE duration({{milliseconds: r[{i}]}}) END")
}

/// A column: its name, how it is computed from a row `r` (a list), and whether it is
/// shown without `YIELD`.
type Column = (&'static str, String, bool);

fn columns(cols: &[Column]) -> Vec<(&str, &str, bool)> {
    cols.iter().map(|(n, e, shown)| (*n, e.as_str(), *shown)).collect()
}

fn connection_columns() -> Vec<Column> {
    vec![
        ("connectionId", "r[0]".into(), true),
        ("connectTime", time(1), true),
        ("connector", "r[2]".into(), true),
        ("username", "r[3]".into(), true),
        ("userAgent", "r[4]".into(), true),
        ("clientAddress", "r[5]".into(), true),
        ("serverAddress", "r[6]".into(), false),
        ("elapsedTime", "duration({milliseconds: r[7]})".into(), false),
        ("idleTime", "duration({milliseconds: r[8]})".into(), false),
        ("statements", "r[9]".into(), false),
        ("transactionIds", "r[10]".into(), false),
    ]
}

fn terminate_columns() -> Vec<Column> {
    vec![("connectionId", "r[0]".into(), true), ("username", "r[1]".into(), true), ("message", "r[2]".into(), true)]
}

fn history_columns() -> Vec<Column> {
    vec![
        ("connectionId", "r[0]".into(), true),
        ("connector", "r[1]".into(), true),
        ("username", "r[2]".into(), true),
        ("userAgent", "r[3]".into(), true),
        ("clientAddress", "r[4]".into(), true),
        ("connectTime", time(5), true),
        ("disconnectTime", time(6), true),
        ("duration", "duration({milliseconds: r[6] - r[5]})".into(), true),
        ("serverAddress", "r[7]".into(), false),
        ("statements", "r[8]".into(), false),
        ("terminatedBy", "r[9]".into(), false),
        ("seq", "r[10]".into(), false),
    ]
}

fn lock_columns() -> Vec<Column> {
    vec![
        ("database", "r[0]".into(), true),
        ("transactionId", "r[1]".into(), true),
        ("username", "r[2]".into(), true),
        ("lockedSince", time_or_null(3), true),
        ("heldTime", duration_or_null(4), true),
        ("lockedNodes", "r[5]".into(), true),
        ("lockedRelationships", "r[6]".into(), true),
        ("waiting", "r[7]".into(), true),
        ("connectionId", "r[8]".into(), false),
        ("holder", "r[9]".into(), false),
        ("statements", "r[10]".into(), false),
        ("lockedNodeCount", "r[11]".into(), false),
        ("lockedRelationshipCount", "r[12]".into(), false),
        ("waitingTransactionIds", "r[13]".into(), false),
        ("longestWait", duration_or_null(14), false),
    ]
}

/// Whether `caller` (who may do `access`) sees what belongs to `owner` (`None`: no one
/// logged in): their own, or everything for administrators.
fn sees(caller: &Principal, access: Access, owner: Option<&Principal>) -> bool {
    match owner {
        Some(owner) => Ctx::sees(caller, access, owner),
        None => access == Access::Admin || matches!(caller, Principal::Open | Principal::Token),
    }
}

fn opt_str(v: Option<&str>) -> Value {
    v.map_or(Value::Null, s)
}

fn opt_int(v: Option<i64>) -> Value {
    v.map_or(Value::Null, Value::Int)
}

fn ints(ids: &[u64]) -> Value {
    Value::list(ids.iter().take(LOCKED_LIST_LIMIT).map(|&i| Value::Int(i as i64)).collect())
}

impl Ctx {
    /// Stops a transaction (see `TERMINATE TRANSACTIONS`).
    pub(crate) fn stop_transaction(&self, stop: Stop) {
        match stop {
            Stop::Cancel(handle) => handle.cancel(),
            Stop::Http(tx) => {
                self.txs.terminate(&tx);
            }
        }
    }

    /// Runs `SHOW CONNECTIONS`, `TERMINATE CONNECTIONS` or `SHOW CONNECTION HISTORY` for
    /// `who`.
    pub(crate) fn connection_command(
        &self,
        who: &Principal,
        access: Access,
        cmd: &ConnectionCommand,
        params: &BTreeMap<String, Value>,
    ) -> Result<QueryResult, Error> {
        let wanted = ids(&cmd.ids, params)?;
        let picked = |id: &str| wanted.is_empty() || wanted.iter().any(|w| w == id);
        match cmd.action {
            ConnectionAction::Show => {
                let transactions = self.running.rows();
                let rows = self
                    .connections
                    .rows()
                    .into_iter()
                    .filter(|c| picked(&c.id) && sees(who, access, c.who.as_ref()))
                    .map(|c| {
                        let txs = transactions
                            .iter()
                            .filter(|t| t.connection_id == c.id || (t.protocol == c.protocol && t.client_address == c.client))
                            .map(|t| s(&t.transaction_id))
                            .collect();
                        Value::list(vec![
                            s(&c.id),
                            Value::Int(c.connected_ms),
                            s(c.protocol),
                            s(&c.who.as_ref().map(username).unwrap_or_default()),
                            s(&c.user_agent),
                            s(&c.client),
                            s(&c.server),
                            Value::Int(c.elapsed_ms),
                            Value::Int(c.idle_ms),
                            Value::Int(c.statements as i64),
                            Value::list(txs),
                        ])
                    })
                    .collect();
                project(&columns(&connection_columns()), rows, &cmd.tail, params)
            }
            ConnectionAction::Terminate => {
                let me = crate::connections::current().map(|e| e.id.clone());
                let mut rows = Vec::new();
                for id in &wanted {
                    let found = self.connections.find(id).filter(|e| sees(who, access, e.who().as_ref()));
                    let (user, message) = match found {
                        None => (Value::Null, "Connection not found."),
                        Some(e) if me.as_deref() == Some(id.as_str()) => {
                            (s(&e.who().as_ref().map(username).unwrap_or_default()), "Cannot terminate the connection this command runs on.")
                        }
                        Some(e) => {
                            self.connections.terminate(&e, &who.label());
                            // Its transactions: a Bolt one, and the HTTP ones it began.
                            for t in self.running.rows() {
                                if (t.connection_id == e.id || (t.protocol == e.protocol && t.client_address == e.client))
                                    && let Some((stop, _)) = self.running.find(&t.transaction_id)
                                {
                                    self.stop_transaction(stop);
                                }
                            }
                            if let Some(log) = &self.log {
                                log.info(format_args!(
                                    "connection {id} ({} from {}) terminated by `{}`",
                                    e.protocol,
                                    e.client,
                                    who.label()
                                ));
                            }
                            (s(&e.who().as_ref().map(username).unwrap_or_default()), "Connection terminated.")
                        }
                    };
                    rows.push(Value::list(vec![s(id), user, s(message)]));
                }
                project(&columns(&terminate_columns()), rows, &cmd.tail, params)
            }
            ConnectionAction::History => {
                let mine = username(who);
                let all = access == Access::Admin || matches!(who, Principal::Open | Principal::Token);
                let rows = self
                    .connections
                    .history
                    .records()
                    .into_iter()
                    .filter(|r| picked(&r.id) && (all || r.username == mine))
                    .map(|r| {
                        Value::list(vec![
                            s(&r.id),
                            s(&r.protocol),
                            s(&r.username),
                            s(&r.user_agent),
                            s(&r.client),
                            Value::Int(r.connected_ms),
                            Value::Int(r.disconnected_ms),
                            s(&r.server),
                            Value::Int(r.statements),
                            opt_str(r.terminated_by.as_deref()),
                            Value::Int(r.seq),
                        ])
                    })
                    .collect();
                project(&columns(&history_columns()), rows, &cmd.tail, params)
            }
        }
    }

    /// Runs `SHOW LOCKS` for a client with `access`: administrators only.
    pub(crate) fn locks_command(
        &self,
        access: Access,
        cmd: &LocksCommand,
        params: &BTreeMap<String, Value>,
    ) -> Result<QueryResult, Error> {
        check(access, Access::Admin, "SHOW LOCKS")?;
        let wanted = ids(&cmd.databases, params)?;
        let mut databases: Vec<(String, std::sync::Arc<graphbuff::Database<graphbuff::BoxedStore>>)> = Vec::new();
        if wanted.is_empty() {
            for info in self.mgr.databases() {
                if let Ok(db) = self.mgr.database(&info.name) {
                    databases.push((info.name, db));
                }
            }
            if let Some(db) = self.mgr.system_database() {
                databases.push((graphbuff::SYSTEM_DATABASE.to_string(), db));
            }
        } else {
            for name in &wanted {
                let db = if name.eq_ignore_ascii_case(graphbuff::SYSTEM_DATABASE) {
                    self.mgr.system_database().ok_or_else(|| Error::Semantic("there is no system database".into()))?
                } else {
                    self.mgr.database(name)?
                };
                databases.push((name.to_ascii_lowercase(), db));
            }
        }
        let rows = databases
            .into_iter()
            .map(|(name, db)| (name, db.lock_status()))
            .filter(|(_, st)| !wanted.is_empty() || st.holder.is_some() || !st.waiting.is_empty())
            .map(|(name, st)| self.lock_row(&name, &st))
            .collect();
        project(&columns(&lock_columns()), rows, &cmd.tail, params)
    }

    /// The `SHOW LOCKS` row of database `name`.
    fn lock_row(&self, name: &str, st: &LockStatus) -> Value {
        let transactions = self.running.rows();
        let of_thread = |thread: std::thread::ThreadId| transactions.iter().filter(|t| t.thread == thread).min_by_key(|t| t.database != name);
        let millis = |d: std::time::Duration| d.as_millis() as i64;
        let holder = st.holder.as_ref();
        let holding = holder.and_then(|h| of_thread(h.thread));
        let connection = holder.and_then(|h| self.connections.of_thread(h.thread));
        let changes = holder.map(|h| &h.changes);
        let known = changes.filter(|c| !c.unknown);
        let waiting: Vec<Value> =
            st.waiting.iter().filter_map(|w| of_thread(w.thread)).map(|t| s(&t.transaction_id)).collect();
        Value::list(vec![
            s(name),
            opt_str(holding.map(|t| t.transaction_id.as_str())),
            opt_str(holding.map(|t| t.username.as_str())),
            opt_int(holder.map(|h| millis(h.since))),
            opt_int(holder.map(|h| millis(h.held))),
            known.map_or(Value::Null, |c| ints(&c.nodes)),
            known.map_or(Value::Null, |c| ints(&c.rels)),
            Value::Int(st.waiting.len() as i64),
            opt_str(connection.as_deref()),
            opt_str(holder.map(|h| if h.transaction { "transaction" } else { "query" })),
            opt_int(holder.map(|h| h.statements as i64)),
            opt_int(known.map(|c| c.nodes.len() as i64)),
            opt_int(known.map(|c| c.rels.len() as i64)),
            Value::list(waiting),
            opt_int(st.waiting.iter().map(|w| millis(w.waited)).max()),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphbuff::cypher::ast::{ShowTail, Statement};

    fn tail(src: &str) -> ShowTail {
        match graphbuff::cypher::parse_statement(src).unwrap() {
            Statement::Connection(c) => c.tail,
            Statement::Locks(c) => c.tail,
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn lock_rows_project() {
        let row = Value::list(vec![
            s("movies"),
            s("movies-transaction-3"),
            s("ann"),
            Value::Int(1_700_000_000_000),
            Value::Int(2_500),
            Value::list(vec![Value::Int(4), Value::Int(9)]),
            Value::list(vec![]),
            Value::Int(1),
            s("bolt-7"),
            s("transaction"),
            Value::Int(2),
            Value::Int(2),
            Value::Int(0),
            Value::list(vec![s("movies-transaction-4")]),
            Value::Int(800),
        ]);
        let p = BTreeMap::new();
        let all = project(&columns(&lock_columns()), vec![row.clone()], &ShowTail::default(), &p).unwrap();
        assert_eq!(all.columns.len(), 8);
        assert_eq!(all.rows[0][3].to_string(), "\"2023-11-14T22:13:20Z\"");
        let r = project(
            &columns(&lock_columns()),
            vec![row],
            &tail("SHOW LOCKS YIELD database, lockedNodeCount, longestWait WHERE lockedNodeCount > 1 RETURN database, longestWait.milliseconds AS ms"),
            &p,
        )
        .unwrap();
        assert_eq!(r.columns, ["database", "ms"]);
        assert_eq!(r.rows[0][1].to_string(), "800");
    }

    #[test]
    fn history_rows_project() {
        let row = Value::list(vec![
            s("http-2"),
            s("http"),
            s("bob"),
            s("curl/8"),
            s("127.0.0.1:5000"),
            Value::Int(1_700_000_000_000),
            Value::Int(1_700_000_003_000),
            s("127.0.0.1:7475"),
            Value::Int(4),
            Value::Null,
            Value::Int(1),
        ]);
        let p = BTreeMap::new();
        let r = project(
            &columns(&history_columns()),
            vec![row],
            &tail("SHOW CONNECTION HISTORY YIELD connectionId, duration, terminatedBy RETURN connectionId, duration.seconds AS s, terminatedBy"),
            &p,
        )
        .unwrap();
        assert_eq!(r.rows[0][1].to_string(), "3");
        assert!(r.rows[0][2].is_null());
    }
}
