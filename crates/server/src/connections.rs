//! The client connections of a server, for `SHOW CONNECTIONS` and
//! `TERMINATE CONNECTIONS`, and the record each leaves when it closes
//! (`SHOW CONNECTION HISTORY`, see [`crate::history`]).
//!
//! Every TCP connection accepted (HTTP, Bolt or MCP) is listed from when it is set up
//! until it closes, with an id `PROTOCOL-N`. Its connection thread knows its entry
//! ([`current`]), so a login on that thread records who uses the connection, and each
//! statement it runs is counted.
//!
//! Terminating a connection shuts its socket down: the client's reader sees it closed, the
//! statement it runs is cancelled, and its transactions (a Bolt transaction, and the
//! transactions listed with its id or client address) are terminated and rolled back.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::ThreadId;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::history::{History, Record};
use crate::users::Principal;

/// One open connection.
pub(crate) struct Entry {
    /// `PROTOCOL-N`, such as `bolt-12`.
    pub id: String,
    pub protocol: &'static str,
    /// The client's address.
    pub client: String,
    /// The server address the client connected to.
    pub server: String,
    /// When it was accepted (milliseconds since the Unix epoch).
    pub connected_ms: i64,
    connected_at: Instant,
    /// The thread that serves it.
    pub thread: ThreadId,
    /// A handle on its socket, to shut it down.
    socket: Option<TcpStream>,
    terminated: AtomicBool,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// Who logged in last on it; `None` before a login (or after a Bolt `LOGOFF`).
    who: Option<Principal>,
    /// Someone logged in on it at some point. Connections no one logged in on (health
    /// checks, failed logins) are left out of the history.
    used: bool,
    /// The user last logged in, kept after a `LOGOFF` for the history.
    last_user: String,
    /// The client's own name for itself (Bolt `user_agent`, HTTP `User-Agent`).
    user_agent: String,
    statements: u64,
    last_active: Option<Instant>,
    /// Who terminated it.
    terminated_by: Option<String>,
}

/// One row of `SHOW CONNECTIONS`.
pub(crate) struct Row {
    pub id: String,
    pub protocol: &'static str,
    pub client: String,
    pub server: String,
    pub who: Option<Principal>,
    pub user_agent: String,
    pub connected_ms: i64,
    pub elapsed_ms: i64,
    pub statements: u64,
    /// Since its last statement (or since it connected, before one).
    pub idle_ms: i64,
    pub thread: ThreadId,
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

impl Entry {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether it was terminated (`TERMINATE CONNECTIONS`).
    pub(crate) fn is_terminated(&self) -> bool {
        self.terminated.load(Ordering::SeqCst)
    }

    /// Closes it: the socket is shut down, so the reader and the writer of its thread
    /// fail, and the thread ends the connection (rolling back its transaction).
    fn terminate(&self, by: &str) {
        self.state().terminated_by = Some(by.to_string());
        self.terminated.store(true, Ordering::SeqCst);
        if let Some(s) = &self.socket {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    pub(crate) fn who(&self) -> Option<Principal> {
        self.state().who.clone()
    }

    fn row(&self, now: Instant) -> Row {
        let st = self.state();
        let since = |t: Instant| now.saturating_duration_since(t).as_millis() as i64;
        Row {
            id: self.id.clone(),
            protocol: self.protocol,
            client: self.client.clone(),
            server: self.server.clone(),
            who: st.who.clone(),
            user_agent: st.user_agent.clone(),
            connected_ms: self.connected_ms,
            elapsed_ms: since(self.connected_at),
            statements: st.statements,
            idle_ms: since(st.last_active.unwrap_or(self.connected_at)),
            thread: self.thread,
        }
    }

    /// What `SHOW CONNECTION HISTORY` keeps of it, now that it closed; `None` if no one
    /// logged in on it.
    fn record(&self) -> Option<Record> {
        let st = self.state();
        if !st.used {
            return None;
        }
        Some(Record {
            seq: 0,
            id: self.id.clone(),
            protocol: self.protocol.to_string(),
            client: self.client.clone(),
            server: self.server.clone(),
            username: st.last_user.clone(),
            user_agent: st.user_agent.clone(),
            connected_ms: self.connected_ms,
            disconnected_ms: now_ms(),
            statements: st.statements as i64,
            terminated_by: st.terminated_by.clone(),
        })
    }
}

/// The open connections of a server, and the history of the closed ones.
pub(crate) struct Connections {
    next: AtomicU64,
    entries: Mutex<BTreeMap<u64, Arc<Entry>>>,
    pub history: History,
}

thread_local! {
    /// The connection this thread serves.
    static CURRENT: RefCell<Option<Arc<Entry>>> = const { RefCell::new(None) };
}

/// The connection this thread serves, if it serves one.
pub(crate) fn current() -> Option<Arc<Entry>> {
    CURRENT.with(|c| c.borrow().clone())
}

/// Records that the client of this thread's connection logged in as `who` (`None`:
/// logged off).
pub(crate) fn logged_in(who: Option<&Principal>) {
    if let Some(e) = current() {
        let mut st = e.state();
        if let Some(w) = who {
            st.used = true;
            st.last_user = crate::running::username(w);
        }
        st.who = who.cloned();
    }
}

/// Records the name the client of this thread's connection gives itself.
pub(crate) fn user_agent(agent: &str) {
    if let Some(e) = current() {
        let mut st = e.state();
        if st.user_agent != agent {
            st.user_agent = agent.chars().take(256).collect();
        }
    }
}

/// Counts a statement run for this thread's connection.
pub(crate) fn statement() {
    if let Some(e) = current() {
        let mut st = e.state();
        st.statements += 1;
        st.last_active = Some(Instant::now());
    }
}

/// Unlists its connection, and records it in the history, when dropped.
pub(crate) struct Guard {
    connections: Arc<Connections>,
    key: u64,
}

impl Drop for Guard {
    fn drop(&mut self) {
        CURRENT.with(|c| c.borrow_mut().take());
        let entry = self.connections.lock().remove(&self.key);
        if let Some(record) = entry.and_then(|e| e.record()) {
            self.connections.history.add(record);
        }
    }
}

impl Connections {
    pub(crate) fn new(history: History) -> Connections {
        Connections { next: AtomicU64::new(0), entries: Mutex::default(), history }
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<u64, Arc<Entry>>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lists a connection served by this thread until the returned guard is dropped.
    pub(crate) fn open(self: &Arc<Self>, protocol: &'static str, socket: &TcpStream) -> Guard {
        let key = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let addr = |a: std::io::Result<std::net::SocketAddr>| a.map_or_else(|_| "unknown".into(), |a| a.to_string());
        let entry = Arc::new(Entry {
            id: format!("{protocol}-{key}"),
            protocol,
            client: addr(socket.peer_addr()),
            server: addr(socket.local_addr()),
            connected_ms: now_ms(),
            connected_at: Instant::now(),
            thread: std::thread::current().id(),
            socket: socket.try_clone().ok(),
            terminated: AtomicBool::new(false),
            state: Mutex::default(),
        });
        CURRENT.with(|c| *c.borrow_mut() = Some(Arc::clone(&entry)));
        self.lock().insert(key, entry);
        Guard { connections: Arc::clone(self), key }
    }

    /// The open connections, in the order they were accepted.
    pub(crate) fn rows(&self) -> Vec<Row> {
        let now = Instant::now();
        self.lock().values().map(|e| e.row(now)).collect()
    }

    /// The connection with id `id`.
    pub(crate) fn find(&self, id: &str) -> Option<Arc<Entry>> {
        self.lock().values().find(|e| e.id == id).cloned()
    }

    /// The id of the connection served by `thread`, if any.
    pub(crate) fn of_thread(&self, thread: ThreadId) -> Option<String> {
        self.lock().values().find(|e| e.thread == thread).map(|e| e.id.clone())
    }

    /// Terminates connection `entry` for `by` (see [`Entry::terminate`]).
    pub(crate) fn terminate(&self, entry: &Entry, by: &str) {
        entry.terminate(by);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn lists_until_closed_and_terminates() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let conns = Arc::new(Connections::new(History::in_memory(10)));
        let guard = conns.open("bolt", &server);
        let rows = conns.rows();
        assert_eq!(rows.len(), 1);
        let id = rows[0].id.clone();
        assert!(id.starts_with("bolt-"));
        assert_eq!(rows[0].client, client.local_addr().unwrap().to_string());
        logged_in(Some(&Principal::User("ann".into())));
        user_agent("neo4j-python/5.0");
        statement();
        let row = &conns.rows()[0];
        assert_eq!((row.who.clone(), row.user_agent.as_str(), row.statements), (Some(Principal::User("ann".into())), "neo4j-python/5.0", 1));
        assert_eq!(conns.of_thread(std::thread::current().id()), Some(id.clone()));

        let entry = conns.find(&id).unwrap();
        conns.terminate(&entry, "root");
        assert!(entry.is_terminated());
        let mut buf = [0u8; 1];
        use std::io::Read;
        assert_eq!((&client).read(&mut buf).unwrap_or(0), 0, "the client sees the connection closed");

        drop(guard);
        assert!(conns.rows().is_empty() && current().is_none());
        let history = conns.history.records();
        assert_eq!(history.len(), 1);
        assert_eq!((history[0].id.as_str(), history[0].username.as_str()), (id.as_str(), "ann"));
        assert_eq!(history[0].terminated_by.as_deref(), Some("root"));
    }
}
