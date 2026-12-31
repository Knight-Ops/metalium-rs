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

#[cfg(test)]
mod tests {
    use super::Choice;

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
