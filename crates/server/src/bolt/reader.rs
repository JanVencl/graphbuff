//! The reader thread: decodes messages and queues them, and lets a `RESET` interrupt the running statement.

use super::*;

/// A message from the reader thread.
pub(super) enum Incoming {
    Message { tag: u8, fields: Vec<PackValue> },
    /// The client broke the protocol; the connection closes after answering.
    Bad(String),
}

/// What the reader shares with the connection's thread, for `RESET`.
#[derive(Default)]
pub(super) struct Control {
    /// `RESET`s read but not yet handled.
    pub(super) resets: AtomicUsize,
    /// Cancels the statement (or wait to begin) running now.
    pub(super) running: Mutex<Option<CancelHandle>>,
}

impl Control {
    pub(super) fn running(&self) -> std::sync::MutexGuard<'_, Option<CancelHandle>> {
        self.running.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn interrupt(&self) {
        if let Some(c) = self.running().as_ref() {
            c.cancel();
        }
    }

    pub(super) fn reset_pending(&self) -> bool {
        self.resets.load(Ordering::SeqCst) > 0
    }
}

pub(super) fn read_messages(stream: Stream, queue: Sender<Incoming>, control: &Control, shared: &Shared) {
    // Buffered: a message is a chunk header, a body and an end marker, and a client sends
    // several at once (`RUN` then `PULL`), which one read now takes in. Only this thread
    // reads after the handshake, which reads exactly what it needs, so nothing is lost.
    // Bodies larger than the buffer are read straight into the message.
    let mut stream = BufReader::with_capacity(16 * 1024, stream);
    let keep_going = || !shared.stop();
    let mut message = Vec::new();
    loop {
        let mut size = [0u8; 2];
        if !matches!(read_full(&mut stream, &mut size, &keep_going), Ok(true)) {
            break;
        }
        let n = u16::from_be_bytes(size) as usize;
        if n == 0 {
            if message.is_empty() {
                continue; // a no-op chunk, sent to keep the connection alive
            }
            let incoming = match packstream::decode(&message) {
                Ok(PackValue::Struct { tag, fields }) => {
                    if tag == RESET {
                        control.resets.fetch_add(1, Ordering::SeqCst);
                        control.interrupt();
                    }
                    Incoming::Message { tag, fields }
                }
                Ok(other) => Incoming::Bad(format!("a message must be a structure, not a {}", other.type_name())),
                Err(e) => Incoming::Bad(format!("malformed message: {e}")),
            };
            message.clear();
            let bad = matches!(incoming, Incoming::Bad(_));
            if queue.send(incoming).is_err() || bad {
                break;
            }
            continue;
        }
        if message.len() + n > shared.limits.max_body {
            let _ = queue.send(Incoming::Bad(format!(
                "a message is larger than {} bytes",
                shared.limits.max_body
            )));
            break;
        }
        let start = message.len();
        message.resize(start + n, 0);
        if !matches!(read_full(&mut stream, &mut message[start..], &keep_going), Ok(true)) {
            break;
        }
    }
    // The client left: stop what runs for it. When the server is stopping instead, the
    // statement may finish within the shutdown grace period (it is cancelled after).
    if !shared.stop() {
        control.interrupt();
    }
}
