//! A setting of this process that is one of a few values, in an atomic: an op reads it as it is built.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Which of `values` is chosen, if any was.
pub(crate) struct Choice<T: 'static> {
    values: &'static [T],
    /// The chosen one's place in `values`, or past its end.
    at: AtomicU8,
}

impl<T: Copy + PartialEq> Choice<T> {
    /// One of `values`, none chosen yet.
    pub(crate) const fn unset(values: &'static [T]) -> Self {
        assert!(values.len() < u8::MAX as usize);
        let at = AtomicU8::new(u8::MAX);
        Choice { values, at }
    }

    pub(crate) fn get(&self) -> Option<T> {
        self.values.get(usize::from(self.at.load(Relaxed))).copied()
    }

    /// [`Self::get`], choosing `default()` where nothing was chosen.
    pub(crate) fn get_or_set(&self, default: impl FnOnce() -> T) -> T {
        self.get().unwrap_or_else(|| {
            let value = default();
            self.set(value);
            value
        })
    }

    pub(crate) fn set(&self, value: T) {
        let at = self.values.iter().position(|&v| v == value);
        let at = at.expect("one of the values the setting can have");
        self.at.store(at as u8, Relaxed);
    }
}

/// A host test's own value where the process has one, on its own thread until this is dropped: tests
/// run side by side in one process, or one after the other on one thread.
#[cfg(test)]
#[must_use = "the test's value holds only while this lives"]
pub(crate) struct Own<T: Copy + 'static> {
    here: &'static std::thread::LocalKey<std::cell::Cell<Option<T>>>,
    was: Option<T>,
}

/// `value` in `here`, until the guard is dropped.
#[cfg(test)]
pub(crate) fn own<T: Copy>(
    here: &'static std::thread::LocalKey<std::cell::Cell<Option<T>>>,
    value: T,
) -> Own<T> {
    let was = here.replace(Some(value));
    Own { here, was }
}

#[cfg(test)]
impl<T: Copy> Drop for Own<T> {
    fn drop(&mut self) {
        self.here.set(self.was);
    }
}

#[cfg(test)]
mod tests {
    use super::{own, Choice};

    #[test]
    fn a_test_s_own_value_ends_with_its_scope() {
        thread_local! {
            static HERE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
        }
        let _outer = own(&HERE, 1);
        let panicked = std::panic::catch_unwind(|| {
            let _inner = own(&HERE, 2);
            assert_eq!(HERE.get(), Some(2));
            panic!("in a test");
        });
        assert!(panicked.is_err());
        assert_eq!(HERE.get(), Some(1));
    }

    #[test]
    fn the_default_is_asked_for_once_and_a_value_set_is_kept() {
        static WORD: Choice<&str> = Choice::unset(&["a", "b", "c"]);
        assert_eq!(WORD.get(), None);
        assert_eq!(WORD.get_or_set(|| "b"), "b");
        assert_eq!(WORD.get_or_set(|| unreachable!("it is chosen")), "b");
        WORD.set("c");
        assert_eq!(WORD.get(), Some("c"));
    }
}
