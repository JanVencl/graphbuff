//! Who holds a database's write lock, who waits for it, and what the holder has changed
//! so far: what `SHOW LOCKS` reports ([`Database::lock_status`](crate::Database::lock_status)).
//!
//! A database has one write lock (see [`Database`](crate::Database)): a writing query or
//! an explicit [`Transaction`](crate::Transaction) holds it until it ends, and the other
//! writers wait. The nodes and relationships the holder has created, deleted or changed
//! stay invisible to everyone else until it commits; they are the ones it locks. A
//! transaction reports them after each of its statements; a writing query run on its own
//! reports none until it ends (it is atomic).

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard, RwLockWriteGuard};
use std::thread::ThreadId;
use std::time::Duration;

use graphbuff_core::Changes;
use graphbuff_core::clock::{Instant, unix_time};

/// The write lock of a database at one moment (see [`Database::lock_status`](crate::Database::lock_status)).
#[derive(Clone, Debug, Default)]
pub struct LockStatus {
    /// Who holds it; `None`: no one writes.
    pub holder: Option<LockHolder>,
    /// Who waits for it, longest first.
    pub waiting: Vec<LockWaiter>,
}

/// The writer that holds a database's write lock.
#[derive(Clone, Debug)]
pub struct LockHolder {
    /// The thread that took it (and runs the writer's statements).
    pub thread: ThreadId,
    /// When it took it, since the Unix epoch.
    pub since: Duration,
    /// For how long it has held it.
    pub held: Duration,
    /// An explicit [`Transaction`](crate::Transaction), rather than a query run on its own.
    pub transaction: bool,
    /// The statements that have finished in the transaction.
    pub statements: u64,
    /// The entities its finished statements created, deleted or changed (sorted, no
    /// repeats): locked until it ends. Empty before its first statement ends, and for a
    /// query run on its own; [`Changes::unknown`] if the store cannot tell.
    pub changes: Changes,
}

/// A writer waiting for a database's write lock.
#[derive(Clone, Debug)]
pub struct LockWaiter {
    pub thread: ThreadId,
    /// When it began to wait, since the Unix epoch.
    pub since: Duration,
    /// For how long it has waited.
    pub waited: Duration,
}

struct Holder {
    thread: ThreadId,
    since: Duration,
    at: Instant,
    transaction: bool,
    statements: u64,
    changes: Changes,
}

struct Waiter {
    key: u64,
    thread: ThreadId,
    since: Duration,
    at: Instant,
}

#[derive(Default)]
struct State {
    holder: Option<Holder>,
    waiting: Vec<Waiter>,
    next: u64,
}

/// The lock bookkeeping of one database.
#[derive(Default)]
pub(crate) struct LockTable {
    state: Mutex<State>,
}

impl LockTable {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lists this thread as waiting until the returned guard is dropped.
    pub(crate) fn wait(&self) -> WaitGuard<'_> {
        let mut st = self.state();
        st.next += 1;
        let key = st.next;
        st.waiting.push(Waiter {
            key,
            thread: std::thread::current().id(),
            since: unix_time().unwrap_or_default(),
            at: Instant::now(),
        });
        WaitGuard { table: self, key }
    }

    /// Wraps the store's write guard, just taken by this thread.
    pub(crate) fn held<'a, S>(&'a self, guard: RwLockWriteGuard<'a, S>) -> WriteLock<'a, S> {
        self.state().holder = Some(Holder {
            thread: std::thread::current().id(),
            since: unix_time().unwrap_or_default(),
            at: Instant::now(),
            transaction: false,
            statements: 0,
            changes: Changes::default(),
        });
        WriteLock { guard, table: self }
    }

    /// The holder is an explicit transaction.
    pub(crate) fn mark_transaction(&self) {
        if let Some(h) = &mut self.state().holder {
            h.transaction = true;
        }
    }

    /// A statement of the holding transaction ended; `changes`: all the transaction's
    /// pending changes now.
    pub(crate) fn statement_done(&self, changes: Changes) {
        if let Some(h) = &mut self.state().holder {
            h.statements += 1;
            h.changes = changes;
        }
    }

    pub(crate) fn status(&self) -> LockStatus {
        let st = self.state();
        let now = Instant::now();
        LockStatus {
            holder: st.holder.as_ref().map(|h| LockHolder {
                thread: h.thread,
                since: h.since,
                held: now.saturating_duration_since(h.at),
                transaction: h.transaction,
                statements: h.statements,
                changes: h.changes.clone(),
            }),
            waiting: st
                .waiting
                .iter()
                .map(|w| LockWaiter { thread: w.thread, since: w.since, waited: now.saturating_duration_since(w.at) })
                .collect(),
        }
    }
}

/// Unlists a waiter when dropped.
pub(crate) struct WaitGuard<'a> {
    table: &'a LockTable,
    key: u64,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        self.table.state().waiting.retain(|w| w.key != self.key);
    }
}

/// A database's store, locked for writing: unlists its holder when dropped, before the
/// lock is released (so the next holder is never unlisted by mistake).
pub(crate) struct WriteLock<'a, S> {
    guard: RwLockWriteGuard<'a, S>,
    table: &'a LockTable,
}

impl<S> Deref for WriteLock<'_, S> {
    type Target = S;
    fn deref(&self) -> &S {
        &self.guard
    }
}

impl<S> DerefMut for WriteLock<'_, S> {
    fn deref_mut(&mut self) -> &mut S {
        &mut self.guard
    }
}

impl<S> Drop for WriteLock<'_, S> {
    fn drop(&mut self) {
        // The guard (a field) is released after this runs.
        self.table.state().holder = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::RwLock;

    #[test]
    fn holder_and_waiters() {
        let table = LockTable::default();
        let store = RwLock::new(0u8);
        assert!(table.status().holder.is_none());
        let mut lock = table.held(store.write().unwrap());
        *lock = 1;
        table.mark_transaction();
        table.statement_done(Changes { nodes: vec![1, 2], rels: vec![], unknown: false });
        let wait = table.wait();
        let st = table.status();
        let h = st.holder.unwrap();
        assert!(h.transaction);
        assert_eq!((h.statements, h.changes.nodes.clone()), (1, vec![1, 2]));
        assert_eq!(st.waiting.len(), 1);
        drop(wait);
        drop(lock);
        let st = table.status();
        assert!(st.holder.is_none() && st.waiting.is_empty());
        assert_eq!(*store.read().unwrap(), 1);
    }
}
