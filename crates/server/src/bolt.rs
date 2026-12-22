//! The Bolt protocol (versions 4.4, 5.0–5.4 and 5.6–5.8), spoken by the Neo4j drivers.
//!
//! ## Framing
//!
//! * Handshake: the magic `60 60 B0 17` and four version proposals, answered with the
//!   chosen version; or (5.7+) a manifest request `00 00 01 FF`, answered with the served
//!   versions, from which the client picks.
//! * Bolt 5.5 was never served by Neo4j and is skipped.
//! * Then messages flow, each a PackStream structure split into chunks: a big-endian `u16`
//!   size, the bytes, and a `00 00` end.
//!
//! ## Threads
//!
//! * A reader thread decodes messages and queues them, so a `RESET` can interrupt the
//!   running statement (it cancels its [`CancelHandle`]); messages queued before the
//!   `RESET` are answered `IGNORED`.
//! * The connection's thread runs the messages in order and writes the answers.
//!
//! ## Results and transactions
//!
//! * An auto-commit `RUN` of a read-only query streams: the query runs while `PULL`s take
//!   `n` rows at a time, and waits for the next `PULL`, so a result is never held in
//!   memory.
//! * Other results (in an explicit transaction, or of a writing query) are computed by
//!   `RUN` and kept until `PULL` or `DISCARD` takes them.
//! * An explicit transaction (`BEGIN` … `COMMIT`) is owned by the connection's thread,
//!   which holds the database's write lock until it ends.
//! * It is rolled back after [`crate::ServerConfig::transaction_timeout`] without a
//!   message, or when the connection closes.

use std::collections::BTreeMap;
use std::io::{self, BufReader, BufWriter, ErrorKind, Read, Write};
use std::net::SocketAddr;

use crate::net::Stream;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use graphbuff::cypher::ast::{Statement, UserCommand};

use crate::users::{Access, Principal};
use crate::running::{Guard, Info, Stop};
use graphbuff::temporal::{self, NANOS_PER_DAY, NANOS_PER_SECOND};
use graphbuff::{
    BoxedStore, CancelHandle, Crs, Error, NodeData, PathData, PlanDescription, Point, PreparedStatement, QueryOptions,
    QueryResult, QueryStats, RelData, ResultValue, RowSink, Series, Temporal, Transaction, Value,
};

use crate::packstream::{self, PackValue};
use crate::api::Listing;
use crate::{POLL, Shared, api};

mod conn;
mod failure;
mod handshake;
mod query;
mod reader;
#[cfg(test)]
mod tests;
mod values;

use conn::*;
use failure::*;
use handshake::*;
use query::*;
use reader::*;
use values::*;
const MAGIC: [u8; 4] = [0x60, 0x60, 0xB0, 0x17];
/// The newest Bolt 5 minor version served.
const MAX_V5_MINOR: u8 = 8;
/// The Bolt 5 minor version no server negotiates (its design was withdrawn).
const SKIPPED_V5_MINOR: u8 = 5;
/// A handshake slot asking for the manifest (version 1) instead of a version.
const MANIFEST_V1: [u8; 4] = [0, 0, 1, 0xFF];
/// The versions a manifest lists, as `[_, range, minor, major]`: 5.8–5.6, 5.4–5.0, 4.4.
const MANIFEST_VERSIONS: [[u8; 4]; 3] = [[0, 2, 8, 5], [0, 4, 4, 5], [0, 0, 4, 4]];

// Requests.
const HELLO: u8 = 0x01;
const GOODBYE: u8 = 0x02;
const RESET: u8 = 0x0F;
const RUN: u8 = 0x10;
const BEGIN: u8 = 0x11;
const COMMIT: u8 = 0x12;
const ROLLBACK: u8 = 0x13;
const DISCARD: u8 = 0x2F;
const PULL: u8 = 0x3F;
const TELEMETRY: u8 = 0x54;
const ROUTE: u8 = 0x66;
const LOGON: u8 = 0x6A;
const LOGOFF: u8 = 0x6B;

// Responses.
const SUCCESS: u8 = 0x70;
const RECORD: u8 = 0x71;
const IGNORED: u8 = 0x7E;
const FAILURE: u8 = 0x7F;

// Value structures.
const NODE: u8 = 0x4E;
const RELATIONSHIP: u8 = 0x52;
const UNBOUND_RELATIONSHIP: u8 = 0x72;
const PATH: u8 = 0x50;
const DATE: u8 = 0x44;
const TIME: u8 = 0x54;
const LOCAL_TIME: u8 = 0x74;
const DATE_TIME: u8 = 0x49;
const DATE_TIME_LEGACY: u8 = 0x46;
const DATE_TIME_ZONE_ID: u8 = 0x69;
const DATE_TIME_ZONE_ID_LEGACY: u8 = 0x66;
const LOCAL_DATE_TIME: u8 = 0x64;
const DURATION: u8 = 0x45;
const POINT_2D: u8 = 0x58;
const POINT_3D: u8 = 0x59;

// Error codes, in Neo4j's `Neo.<classification>.<category>.<title>` form.
const INVALID: &str = "Neo.ClientError.Request.Invalid";
const UNAUTHORIZED: &str = "Neo.ClientError.Security.Unauthorized";
const RATE_LIMIT: &str = "Neo.ClientError.Security.AuthenticationRateLimit";
const FORBIDDEN: &str = "Neo.ClientError.Security.Forbidden";
const TYPE_ERROR: &str = "Neo.ClientError.Statement.TypeError";
const NOT_SUPPORTED: &str = "Neo.ClientError.Statement.FeatureNotSupported";
const DATABASE_NOT_FOUND: &str = "Neo.ClientError.Database.DatabaseNotFound";
const TIMED_OUT: &str = "Neo.ClientError.Transaction.TransactionTimedOut";

/// The name drivers use for administration commands; with no real database of that
/// name, it runs database commands only.
const SYSTEM_DB: &str = "system";

/// How long a closing connection waits for the client to close its side.
const LINGER: Duration = Duration::from_secs(1);

/// Numbers the bookmarks.
static BOOKMARKS: AtomicU64 = AtomicU64::new(0);


/// Serves one Bolt connection until it closes or the server stops.
pub(crate) fn serve(mut stream: Stream, shared: &Shared) {
    let started = Instant::now();
    let mut hello = [0u8; 20];
    let in_time = || !shared.stop() && started.elapsed() < shared.limits.request;
    if !matches!(read_full(&mut stream, &mut hello, &in_time), Ok(true)) || hello[..4] != MAGIC {
        return;
    }
    let (version, by_manifest) = match negotiate(&hello[4..]) {
        None => {
            let _ = stream.write_all(&[0, 0, 0, 0]);
            return;
        }
        Some(Handshake::Version(major, minor)) => {
            if stream.write_all(&[0, 0, minor, major]).is_err() {
                return;
            }
            ((major, minor), false)
        }
        Some(Handshake::Manifest) => {
            if stream.write_all(&manifest()).is_err() || stream.flush().is_err() {
                return;
            }
            // The client answers with the version it picked and the capabilities it uses.
            let mut chosen = [0u8; 4];
            if !matches!(read_full(&mut stream, &mut chosen, &in_time), Ok(true))
                || !matches!(read_varint(&mut stream, &in_time), Ok(Some(_)))
            {
                return;
            }
            let [_, _, minor, major] = chosen;
            if !served(major, minor) {
                return;
            }
            ((major, minor), true)
        }
    };
    let (Ok(reader), Ok(writer), Ok(local)) = (stream.try_clone(), stream.try_clone(), stream.local_addr()) else {
        return;
    };
    let peer = stream.peer_addr().map_or_else(|_| "unknown".into(), |a| a.to_string());
    let control = Control::default();
    let (queue, inbox) = mpsc::channel();
    thread::scope(|s| {
        let control = &control;
        let read = thread::Builder::new()
            .name("graphbuff-bolt-read".into())
            .spawn_scoped(s, move || read_messages(reader, queue, control, shared));
        if read.is_err() {
            return;
        }
        let mut conn = Conn {
            shared,
            out: BufWriter::new(writer),
            inbox,
            control,
            local,
            peer,
            version,
            by_manifest,
            utc: version.0 >= 5,
            hello: false,
            who: None,
            failed: false,
            pending_failure: None,
            connection: "bolt".into(),
            tx_stop: None,
            stashed: None,
            listed: crate::connections::current(),
            message: Vec::new(),
        };
        let _ = conn.run();
        let _ = conn.out.flush();
        // The reader stops at its next message (it has no one to send it to), when the
        // client closes, or when the final shutdown wakes it.
        drop(conn);
        stream.close_gracefully(LINGER, &|| !shared.stop());
    });
}

/// Runs `f` so that a `RESET` (or the client leaving, or shutdown, through `base`) can
/// cancel it. `None`: a `RESET` came first, or cancelled it; the message is then ignored.
fn interruptible<T>(
    control: &Control,
    base: &CancelHandle,
    max_memory: Option<u64>,
    timeout: Option<Duration>,
    f: impl FnOnce(&QueryOptions) -> graphbuff::Result<T>,
) -> Option<graphbuff::Result<T>> {
    let cancel = base.child();
    *control.running() = Some(cancel.clone());
    // Checked after publishing the handle: a RESET read from now on cancels it.
    let result = if control.reset_pending() {
        None
    } else {
        Some(f(&QueryOptions {
            timeout,
            cancel: Some(cancel),
            max_memory,
        }))
    };
    *control.running() = None;
    match result {
        Some(Err(Error::Cancelled(_))) if control.reset_pending() => None,
        r => r,
    }
}

/// Decodes a message and converts its fields to query values (see [`crate::fuzzing`]).
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz_message(data: &[u8]) {
    let Ok(v) = packstream::decode(data) else { return };
    let fields = match v {
        PackValue::Struct { fields, .. } => fields,
        other => vec![other],
    };
    for f in fields {
        let _ = to_value(f);
    }
}
