//! Asking on the terminal for a line, shown as it is typed, or a password, without echo.
//! Shared by `graphbuff-cli` and `graphbuff-server`.

use std::io::{self, BufRead, IsTerminal, Write};

/// What reading a line gives when standard input has ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtEof {
    /// An error of kind [`io::ErrorKind::UnexpectedEof`].
    Error,
    /// An empty line.
    Empty,
}

/// Whether someone can be asked: standard input and standard error are a terminal.
pub fn interactive() -> bool {
    io::stdin().is_terminal() && io::stderr().is_terminal()
}

/// Asks for a line, shown as it is typed; an error when standard input has ended.
pub fn line(label: &str) -> io::Result<String> {
    eprint!("{label}");
    io::stderr().flush()?;
    read_line(AtEof::Error)
}

/// Asks for a password without echo, then ends the line on standard error.
pub fn password(label: &str, at_eof: AtEof) -> io::Result<String> {
    eprint!("{label}");
    io::stderr().flush()?;
    let line = {
        let _quiet = echo::Off::new();
        read_line(at_eof)
    };
    eprintln!();
    line
}

/// Reads a line of standard input, without the line ending.
pub fn read_line(at_eof: AtEof) -> io::Result<String> {
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line)? == 0 && at_eof == AtEof::Error {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "standard input ended"));
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

/// Turns terminal echo off while it lives.
#[cfg(unix)]
mod echo {
    use std::process::{Command, Stdio};

    pub struct Off(bool);

    fn stty(arg: &str) -> bool {
        // stty acts on the terminal that is its standard input.
        let Ok(tty) = std::fs::File::open("/dev/tty") else { return false };
        Command::new("stty")
            .arg(arg)
            .stdin(tty)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    impl Off {
        pub fn new() -> Off {
            Off(stty("-echo"))
        }
    }

    impl Drop for Off {
        fn drop(&mut self) {
            if self.0 {
                stty("echo");
            }
        }
    }
}

#[cfg(windows)]
mod echo {
    use std::ffi::c_void;

    const STD_INPUT_HANDLE: u32 = -10i32 as u32;
    const ENABLE_ECHO_INPUT: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn GetConsoleMode(console: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(console: *mut c_void, mode: u32) -> i32;
    }

    /// The console and its mode before echo was turned off.
    pub struct Off(Option<(*mut c_void, u32)>);

    impl Off {
        pub fn new() -> Off {
            // SAFETY: takes no pointers; returns a handle owned by the process (not closed
            // here), or null or INVALID_HANDLE_VALUE, which GetConsoleMode rejects.
            let console = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
            if console.is_null() {
                return Off(None);
            }
            let mut mode = 0;
            // SAFETY: `mode` is a live u32 for the call to write; a handle that is not a
            // console makes the call fail (0), which is checked.
            if unsafe { GetConsoleMode(console, &mut mode) } == 0 {
                return Off(None);
            }
            // SAFETY: `console` is a console input handle, just checked by GetConsoleMode.
            if unsafe { SetConsoleMode(console, mode & !ENABLE_ECHO_INPUT) } == 0 {
                return Off(None);
            }
            Off(Some((console, mode)))
        }
    }

    impl Drop for Off {
        fn drop(&mut self) {
            if let Some((console, mode)) = self.0 {
                // SAFETY: the standard input handle checked in `new`, which the process
                // keeps open; restores the mode it had then.
                unsafe {
                    SetConsoleMode(console, mode);
                }
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod echo {
    pub struct Off;

    impl Off {
        pub fn new() -> Off {
            Off
        }
    }
}
