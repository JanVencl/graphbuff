//! The connections that have closed, for `SHOW CONNECTION HISTORY`: who connected from
//! where, when, for how long, how many statements they ran, and who terminated the
//! connection if an administrator did.
//!
//! The newest records are kept, up to a limit (`connection_history` in `[server]`, 10000
//! by default; 0 keeps none). With a system database ([`graphbuff::DatabaseManager::system_database`])
//! they are stored there too, as `(:Connection)` nodes numbered by `seq`, so they
//! survive restarts: the server loads the newest at start, and drops the oldest past the
//! limit as it adds new ones.
//!
//! A connection's record is written by the thread that served it, after the client has
//! gone. Records that close while another thread writes are written by that thread
//! before it lets go, so connections closing together make one write.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use graphbuff::{BoxedStore, Database, Error, ResultValue, Value};

use crate::log::Log;

/// The default number of records kept.
pub const DEFAULT_CAPACITY: usize = 10_000;

/// One closed connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Record {
    /// Numbers the records in the order they were added (from 1).
    pub seq: i64,
    pub id: String,
    pub protocol: String,
    pub client: String,
    pub server: String,
    /// The last user logged in on it; empty: none.
    pub username: String,
    pub user_agent: String,
    /// When it opened and closed, in milliseconds since the Unix epoch.
    pub connected_ms: i64,
    pub disconnected_ms: i64,
    pub statements: i64,
    /// The user who terminated it (`TERMINATE CONNECTIONS`), if one did.
    pub terminated_by: Option<String>,
}

/// The properties of a stored record, in the order [`Record::from_row`] reads them.
const PROPERTIES: [&str; 11] = [
    "seq",
    "connectionId",
    "protocol",
    "clientAddress",
    "serverAddress",
    "username",
    "userAgent",
    "connectTime",
    "disconnectTime",
    "statements",
    "terminatedBy",
];

impl Record {
    fn to_value(&self) -> Value {
        let s = |v: &str| Value::string(v.to_string());
        let values = [
            Value::Int(self.seq),
            s(&self.id),
            s(&self.protocol),
            s(&self.client),
            s(&self.server),
            s(&self.username),
            s(&self.user_agent),
            Value::Int(self.connected_ms),
            Value::Int(self.disconnected_ms),
            Value::Int(self.statements),
            self.terminated_by.as_deref().map_or(Value::Null, s),
        ];
        Value::map(PROPERTIES.iter().map(|p| p.to_string()).zip(values).collect())
    }

    fn from_row(row: &[ResultValue]) -> Option<Record> {
        let [seq, id, protocol, client, server, user, agent, connected, disconnected, statements, by] = row else {
            return None;
        };
        let text = |v: &ResultValue| v.as_str().map(str::to_string);
        Some(Record {
            seq: seq.as_int()?,
            id: text(id)?,
            protocol: text(protocol)?,
            client: text(client).unwrap_or_default(),
            server: text(server).unwrap_or_default(),
            username: text(user).unwrap_or_default(),
            user_agent: text(agent).unwrap_or_default(),
            connected_ms: connected.as_int().unwrap_or(0),
            disconnected_ms: disconnected.as_int().unwrap_or(0),
            statements: statements.as_int().unwrap_or(0),
            terminated_by: text(by),
        })
    }
}

/// The records of the closed connections.
pub(crate) struct History {
    capacity: usize,
    /// The newest `capacity` records, oldest first.
    recent: Mutex<VecDeque<Record>>,
    seq: AtomicI64,
    /// Where they are stored, if anywhere.
    store: Option<Arc<Database<BoxedStore>>>,
    /// Records added but not yet stored.
    pending: Mutex<Vec<Record>>,
    /// A thread is storing records.
    writing: AtomicBool,
    log: Option<Arc<Log>>,
}

fn guard<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl History {
    /// A history kept in memory only: lost at restart.
    pub(crate) fn in_memory(capacity: usize) -> History {
        History {
            capacity,
            recent: Mutex::default(),
            seq: AtomicI64::new(0),
            store: None,
            pending: Mutex::default(),
            writing: AtomicBool::new(false),
            log: None,
        }
    }

    /// A history stored in the system database `db`: loads its newest `capacity` records
    /// (and drops older ones, if the limit was lowered).
    pub(crate) fn system(db: Arc<Database<BoxedStore>>, capacity: usize, log: Option<Arc<Log>>) -> Result<History, Error> {
        db.execute("CREATE INDEX system_connection_seq IF NOT EXISTS FOR (c:Connection) ON (c.seq)")?;
        let columns: Vec<String> = PROPERTIES.iter().map(|p| format!("c.{p}")).collect();
        let rows = db
            .execute(&format!("MATCH (c:Connection) RETURN {} ORDER BY c.seq DESC LIMIT {capacity}", columns.join(", ")))?
            .rows;
        let mut recent: VecDeque<Record> = rows.iter().filter_map(|r| Record::from_row(r)).collect();
        recent.make_contiguous().reverse();
        let last = db.execute("MATCH (c:Connection) RETURN max(c.seq)")?.rows.first().and_then(|r| r.first()?.as_int()).unwrap_or(0);
        let history = History {
            capacity,
            recent: Mutex::new(recent),
            seq: AtomicI64::new(last),
            store: Some(db),
            pending: Mutex::default(),
            writing: AtomicBool::new(false),
            log,
        };
        history.prune()?;
        Ok(history)
    }

    /// Adds the record of a connection that closed, and stores it.
    pub(crate) fn add(&self, mut record: Record) {
        if self.capacity == 0 {
            return;
        }
        record.seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut recent = guard(&self.recent);
            if self.store.is_some() {
                guard(&self.pending).push(record.clone());
            }
            recent.push_back(record);
            while recent.len() > self.capacity {
                recent.pop_front();
            }
        }
        self.flush();
    }

    /// The records kept, oldest first.
    pub(crate) fn records(&self) -> Vec<Record> {
        guard(&self.recent).iter().cloned().collect()
    }

    /// Stores the pending records, unless another thread does already (it then stores
    /// these too before it stops).
    pub(crate) fn flush(&self) {
        if self.store.is_none() {
            return;
        }
        loop {
            if self.writing.swap(true, Ordering::SeqCst) {
                return;
            }
            loop {
                let batch = std::mem::take(&mut *guard(&self.pending));
                if batch.is_empty() {
                    break;
                }
                if let Err(e) = self.write(&batch) {
                    if let Some(log) = &self.log {
                        log.error(format_args!("cannot store {} connection records in the system database: {e}", batch.len()));
                    }
                }
            }
            self.writing.store(false, Ordering::SeqCst);
            // A record added after the last take, while `writing` was still set, is
            // stored by whoever comes first now.
            if guard(&self.pending).is_empty() {
                return;
            }
        }
    }

    fn write(&self, batch: &[Record]) -> Result<(), Error> {
        let Some(db) = &self.store else { return Ok(()) };
        let rows = Value::list(batch.iter().map(Record::to_value).collect());
        db.execute_with_params(
            "UNWIND $rows AS r CREATE (c:Connection) SET c = r",
            &BTreeMap::from([("rows".to_string(), rows)]),
        )?;
        self.prune()
    }

    /// Drops the stored records past the newest `capacity`.
    fn prune(&self) -> Result<(), Error> {
        let Some(db) = &self.store else { return Ok(()) };
        let cutoff = self.seq.load(Ordering::SeqCst) - self.capacity as i64;
        if cutoff > 0 {
            db.execute_with_params(
                "MATCH (c:Connection) WHERE c.seq <= $cutoff DETACH DELETE c",
                &BTreeMap::from([("cutoff".to_string(), Value::Int(cutoff))]),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str) -> Record {
        Record {
            seq: 0,
            id: id.into(),
            protocol: "bolt".into(),
            client: "127.0.0.1:5000".into(),
            server: "127.0.0.1:7687".into(),
            username: "ann".into(),
            user_agent: "test".into(),
            connected_ms: 1_700_000_000_000,
            disconnected_ms: 1_700_000_001_000,
            statements: 3,
            terminated_by: (id == "bolt-2").then(|| "root".to_string()),
        }
    }

    #[test]
    fn keeps_the_newest() {
        let h = History::in_memory(2);
        for id in ["bolt-1", "bolt-2", "bolt-3"] {
            h.add(record(id));
        }
        let ids: Vec<(i64, String)> = h.records().into_iter().map(|r| (r.seq, r.id)).collect();
        assert_eq!(ids, vec![(2, "bolt-2".into()), (3, "bolt-3".into())]);
        let none = History::in_memory(0);
        none.add(record("bolt-1"));
        assert!(none.records().is_empty());
    }

    #[test]
    fn stored_in_a_database_across_restarts() {
        let db = Arc::new(Database::open(graphbuff::StorageMode::InMemory).unwrap());
        let h = History::system(Arc::clone(&db), 3, None).unwrap();
        for id in ["bolt-1", "bolt-2", "bolt-3", "bolt-4"] {
            h.add(record(id));
        }
        let count = |db: &Database<BoxedStore>| db.execute("MATCH (c:Connection) RETURN count(c)").unwrap().rows[0][0].as_int();
        assert_eq!(count(&db), Some(3));
        // As after a restart, with a lower limit.
        let again = History::system(Arc::clone(&db), 2, None).unwrap();
        let kept = again.records();
        assert_eq!(kept.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["bolt-3", "bolt-4"]);
        assert_eq!(kept[0], Record { seq: 3, ..record("bolt-3") });
        assert_eq!(count(&db), Some(2));
        again.add(record("bolt-2"));
        assert_eq!(again.records().last().map(|r| (r.seq, r.terminated_by.clone())), Some((5, Some("root".into()))));
    }
}
