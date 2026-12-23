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
use std::mem::MaybeUninit;
use std::rc::Rc;
use std::sync::Arc;

use crate::{Error, Result, Value, accounting};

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

/// Drops what is left of a step that failed with `error`. To free a list of millions of maps
/// takes long, so if the error stops the query, a thread of its own does it. This thread
/// then still counts the memory as held ([`accounting`]), which no longer matters.
pub fn discard<T: Send + 'static>(v: T, error: &Error) {
    if !matches!(
        error,
        Error::Timeout(_) | Error::Cancelled(_) | Error::MemoryLimit(_)
    ) {
        return drop(v);
    }
    // Without a thread the closure is dropped, and `v` with it.
    let _ = std::thread::Builder::new()
        .name("graphbuff-free".into())
        .spawn(move || drop(v));
}

/// Drops the items of `list`, if it has the only reference to them, with calls of `check`
/// between parts. When that fails, the rest is [discarded](discard).
pub fn release(mut list: Arc<[Value]>, check: Check<'_>) -> Result<()> {
    let mut stopped = None;
    if let Some(items) = Arc::get_mut(&mut list) {
        for item in checked(items, check) {
            match item {
                Ok(item) => drop(std::mem::take(item)),
                Err(e) => {
                    stopped = Some(e);
                    break;
                }
            }
        }
    }
    match stopped {
        None => Ok(()),
        Some(e) => {
            discard(list, &e);
            Err(e)
        }
    }
}

/// The list of the `len` values of `items`, built in place: [`Value::list`] would copy them.
/// Stops at an error of `items` or `check`. Panics if there are fewer items.
pub fn list(
    len: usize,
    items: impl Iterator<Item = Result<Value>>,
    check: Check<'_>,
) -> Result<Value> {
    /// The list, of which the first `filled` values are there.
    struct Building {
        list: Arc<[MaybeUninit<Value>]>,
        filled: usize,
    }
    impl Drop for Building {
        fn drop(&mut self) {
            let slots = Arc::get_mut(&mut self.list).map_or(&mut [][..], |s| &mut s[..self.filled]);
            for slot in slots {
                // SAFETY: the first `filled` values were written, and are dropped only here.
                unsafe { slot.assume_init_drop() };
            }
        }
    }

    room::<Value>(len, check)?;
    let mut building = Building {
        list: Arc::new_uninit_slice(len),
        filled: 0,
    };
    let slots = Arc::get_mut(&mut building.list).expect("only one owner");
    let mut failed = None;
    for (slot, item) in slots.iter_mut().zip(checked(items, check)) {
        match item.flatten() {
            Ok(v) => {
                slot.write(v);
                building.filled += 1;
            }
            Err(e) => {
                failed = Some(e);
                break;
            }
        }
    }
    if let Some(e) = failed {
        if building.filled > CHECK_EVERY {
            discard(building, &e);
        }
        return Err(e);
    }
    assert_eq!(building.filled, len, "an item per place");
    // Nothing is left for `Building` to drop.
    building.filled = 0;
    let list = building.list.clone();
    drop(building);
    // SAFETY: all `len` values were written.
    Ok(Value::List(unsafe { list.assume_init() }))
}

/// `text` as a value, copied with calls of `check` between parts.
pub fn string(text: String, check: Check<'_>) -> Result<Value> {
    const PART: usize = 1 << 20;
    if text.len() <= PART {
        return Ok(Value::string(text));
    }
    room::<u8>(text.len(), check)?;
    let mut copy = Arc::<[u8]>::new_uninit_slice(text.len());
    let slots = Arc::get_mut(&mut copy).expect("only one owner");
    for (to, from) in slots.chunks_mut(PART).zip(text.as_bytes().chunks(PART)) {
        check()?;
        to.write_copy_of_slice(from);
    }
    // SAFETY: the parts cover all of the bytes.
    let copy = unsafe { copy.assume_init() };
    // SAFETY: these are the bytes of `text`, and a `str` has the layout of its bytes.
    Ok(Value::String(unsafe {
        Arc::from_raw(Arc::into_raw(copy) as *const str)
    }))
}

/// The check of a thread ([`enter`]).
type Shared = Rc<dyn Fn() -> Result<()>>;

thread_local! {
    static CURRENT: RefCell<Option<Shared>> = const { RefCell::new(None) };
}

/// Makes `f` the check of this thread ([`check`]) until the returned guard is dropped,
/// which brings back the one before.
pub fn enter(f: impl Fn() -> Result<()> + 'static) -> Entered {
    Entered(CURRENT.replace(Some(Rc::new(f))))
}

/// See [`enter`]. It stays on the thread that made it (it is not `Send`).
#[must_use = "the check ends when the guard is dropped"]
pub struct Entered(Option<Shared>);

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
    fn lists_and_text_are_the_same_as_unchecked() {
        let go = || Ok(());
        for len in [0, 1, 5000] {
            let items = || (0..len).map(|i| Value::string(i.to_string()));
            let made = list(len, items().map(Ok), &go).unwrap();
            assert_eq!(made, Value::list(items().collect()));
            let Value::List(items) = made else {
                unreachable!()
            };
            assert!(release(items, &go).is_ok());
        }
        for len in [0, 10, (1 << 20) + 1, 3 << 20] {
            let text: String = "aé".chars().cycle().take(len).collect();
            assert_eq!(string(text.clone(), &go).unwrap(), Value::string(text));
        }
    }

    /// Everything is dropped once, wherever the work stops.
    #[test]
    fn stopped_lists_are_freed() {
        const LEN: usize = 3 * CHECK_EVERY;
        let kept: Arc<str> = "kept".into();
        let value = || Value::String(kept.clone());
        let freed = || {
            // The rest is dropped on another thread.
            while Arc::strong_count(&kept) > 1 {
                std::thread::yield_now();
            }
        };
        let stop_at = |at: usize| {
            let calls = Cell::new(0);
            move || {
                calls.set(calls.get() + 1);
                if calls.get() == at { stop() } else { Ok(()) }
            }
        };
        for at in 1..=3 {
            assert!(list(LEN, (0..LEN).map(|_| Ok(value())), &stop_at(at)).is_err());
            freed();
        }
        let bad = (0..LEN).map(|i| {
            if i == 5 {
                stop().map(|()| Value::Null)
            } else {
                Ok(value())
            }
        });
        assert!(list(LEN, bad, &|| Ok(())).is_err());
        // The query may go on after an error of its own: its memory is freed here.
        freed();
        discard(value(), &Error::Runtime("no".into()));
        assert_eq!(Arc::strong_count(&kept), 1);
        freed();
        for at in 1..=2 {
            let items: Arc<[Value]> = (0..LEN).map(|_| value()).collect();
            assert!(release(items, &stop_at(at)).is_err());
            freed();
        }
        // A shared list stays whole.
        let items: Arc<[Value]> = (0..LEN).map(|_| value()).collect();
        assert!(release(items.clone(), &stop).is_ok());
        assert!(items.iter().all(|v| *v == value()));
        for at in 1..=3 {
            assert!(string("x".repeat(2 << 20), &stop_at(at)).is_err(), "{at}");
        }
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
