//! Checks inside long steps, so that a query's timeout, cancelling and memory limit stop
//! them.
//!
//! * A [`Check`] fails when the query must stop. This crate does not know why: whoever
//!   runs the query makes the check, and gets its error back.
//! * Long functions take one as an argument. [`checked`] calls it between items, [`room`]
//!   before memory is taken at once.
//! * Reading and writing a stored value goes through [`GraphStore`](crate::GraphStore),
//!   which takes none: [`enter`] sets a check for this thread, and [`check`] calls it.

use std::cell::RefCell;
use std::rc::Rc;

use crate::{Result, accounting};

/// Fails if the work must stop.
pub type Check<'a> = &'a dyn Fn() -> Result<()>;

/// How many points, or other small items, are worked on between two checks.
pub const CHECK_EVERY: usize = 1024;

/// `items`, with a call of `check` between each [`CHECK_EVERY`] of them, so fewer cost
/// nothing. An item is an error if the check before it failed.
///
/// ```
/// use graphbuff_core::{Error, interrupt::checked};
///
/// let stop = || Err(Error::Cancelled("stop".into()));
/// assert!(checked(0..10_000, &stop).collect::<Result<Vec<_>, _>>().is_err());
/// assert_eq!(checked(0..10_000, &|| Ok(())).count(), 10_000);
/// ```
pub fn checked<'a, I: IntoIterator>(
    items: I,
    check: Check<'a>,
) -> impl Iterator<Item = Result<I::Item>> + use<'a, I> {
    items.into_iter().enumerate().map(move |(i, item)| {
        if i > 0 && i.is_multiple_of(CHECK_EVERY) {
            check()?;
        }
        Ok(item)
    })
}

/// Fails if the query must stop, or if `len` values of type `T` more would take it over its
/// memory limit. To be called before allocating them. Up to [`CHECK_EVERY`] cost nothing.
pub fn room<T>(len: usize, check: Check<'_>) -> Result<()> {
    if len <= CHECK_EVERY {
        return Ok(());
    }
    // Counted as held while the check looks.
    let _held = accounting::charge(len.saturating_mul(size_of::<T>()));
    check()
}

thread_local! {
    static CURRENT: RefCell<Option<Rc<dyn Fn() -> Result<()>>>> = const { RefCell::new(None) };
}

/// Makes `f` the check of this thread ([`check`]) until the returned guard is dropped,
/// which brings back the one before.
pub fn enter(f: impl Fn() -> Result<()> + 'static) -> Entered {
    Entered(CURRENT.replace(Some(Rc::new(f))))
}

/// See [`enter`]. It stays on the thread that made it (it is not `Send`).
#[must_use = "the check ends when the guard is dropped"]
pub struct Entered(Option<Rc<dyn Fn() -> Result<()>>>);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}

/// Calls the check of this thread, if it has one.
pub fn check() -> Result<()> {
    let current = CURRENT.with_borrow(Clone::clone);
    current.map_or(Ok(()), |f| f())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::Error;

    fn stop() -> Result<()> {
        Err(Error::Cancelled("stop".into()))
    }

    #[test]
    fn items_are_checked_in_parts() {
        let calls = Cell::new(0);
        let count = || {
            calls.set(calls.get() + 1);
            Ok(())
        };
        let len = 2 * CHECK_EVERY + 1;
        assert!(checked(0..len, &count).map(Result::unwrap).eq(0..len));
        assert_eq!(calls.get(), 2);
        assert!(checked(0..CHECK_EVERY, &stop).all(|i| i.is_ok()));
    }

    #[test]
    fn room_counts_while_it_checks() {
        let before = accounting::thread_bytes();
        let held = Cell::new(0);
        room::<u64>(2000, &|| {
            held.set(accounting::thread_bytes() - before);
            Ok(())
        })
        .unwrap();
        assert_eq!(held.get(), 16_000);
        assert_eq!(accounting::thread_bytes(), before);
        assert!(room::<u64>(usize::MAX, &stop).is_err());
        assert!(room::<u64>(CHECK_EVERY, &stop).is_ok());
    }

    #[test]
    fn a_thread_has_the_innermost_check() {
        assert!(check().is_ok());
        let outer = enter(stop);
        assert!(check().is_err());
        {
            let _inner = enter(|| Ok(()));
            assert!(check().is_ok());
        }
        assert!(check().is_err());
        assert!(std::thread::spawn(|| check().is_ok()).join().unwrap());
        drop(outer);
        assert!(check().is_ok());
    }
}
