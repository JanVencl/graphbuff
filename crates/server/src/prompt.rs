//! New password input for `graphbuff-server users` and the first administrator.
//!
//! * On a terminal: read twice without echo; the two must match.
//! * Otherwise: the first line of standard input.
//! * Terminal input itself is in `graphbuff-term`.

use std::io::{self, IsTerminal};

use graphbuff_term::{AtEof, password, read_line};

pub use graphbuff_term::{interactive, line};

/// Reads a new password: asked twice without echo when standard input is a terminal,
/// else the first line of standard input. An ended input reads as an empty line.
pub fn new_password() -> io::Result<String> {
    if !io::stdin().is_terminal() {
        return read_line(AtEof::Empty);
    }
    let first = password("password: ", AtEof::Empty)?;
    let again = password("again: ", AtEof::Empty)?;
    if first != again {
        return Err(io::Error::other("the passwords do not match"));
    }
    Ok(first)
}
