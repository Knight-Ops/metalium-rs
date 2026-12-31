//! What a gate sets to make one rule wrong, to leave work out for a timing bound, or to watch a run.
//!
//! Only a build with the feature `test-probes` can set one: it has the `probe_*` functions, the test
//! crates turn it on, and nothing that ships does. In any other build a probe holds nothing, reads as
//! never set, and the branches on it are gone.

#[cfg(any(test, feature = "test-probes"))]
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    Mutex, MutexGuard, PoisonError,
};

/// A probe that is on or off, for the whole process.
pub struct Switch {
    #[cfg(any(test, feature = "test-probes"))]
    on: AtomicBool,
}

impl Switch {
    pub const fn off() -> Self {
        Switch {
            #[cfg(any(test, feature = "test-probes"))]
            on: AtomicBool::new(false),
        }
    }
}

/// A probe that holds a value while it is set, for the whole process.
pub struct Probe<T> {
    /// Whether `value` holds one: an unset probe costs its reader this load alone.
    #[cfg(any(test, feature = "test-probes"))]
    set: AtomicBool,
    #[cfg(any(test, feature = "test-probes"))]
    value: Mutex<Option<T>>,
    #[cfg(not(any(test, feature = "test-probes")))]
    value: std::marker::PhantomData<T>,
}

impl<T> Probe<T> {
    pub const fn unset() -> Self {
        Probe {
            #[cfg(any(test, feature = "test-probes"))]
            set: AtomicBool::new(false),
            #[cfg(any(test, feature = "test-probes"))]
            value: Mutex::new(None),
            #[cfg(not(any(test, feature = "test-probes")))]
            value: std::marker::PhantomData,
        }
    }
}

/// A count a gate reads, for the whole process.
pub struct Meter {
    #[cfg(any(test, feature = "test-probes"))]
    count: AtomicU64,
}

impl Meter {
    pub const fn zero() -> Self {
        Meter {
            #[cfg(any(test, feature = "test-probes"))]
            count: AtomicU64::new(0),
        }
    }
}

#[cfg(any(test, feature = "test-probes"))]
impl Switch {
    /// Whether a gate has turned it on.
    pub fn on(&self) -> bool {
        self.on.load(Relaxed)
    }

    pub fn set(&self, on: bool) {
        self.on.store(on, Relaxed);
    }

    /// Whether it is on, and off from here.
    pub fn take(&self) -> bool {
        self.on.swap(false, Relaxed)
    }
}

#[cfg(any(test, feature = "test-probes"))]
impl<T: Clone> Probe<T> {
    /// Whether it holds a value: [`Probe::get`] without the copy.
    pub fn is_set(&self) -> bool {
        self.set.load(Relaxed)
    }

    /// The value a gate has set, if any.
    pub fn get(&self) -> Option<T> {
        match self.is_set() {
            true => self.held().clone(),
            false => None,
        }
    }

    /// Hold `value`, or with `None` nothing.
    pub fn set(&self, value: impl Into<Option<T>>) {
        let mut held = self.held();
        *held = value.into();
        self.set.store(held.is_some(), Relaxed);
    }

    fn held(&self) -> MutexGuard<'_, Option<T>> {
        self.value.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(any(test, feature = "test-probes"))]
impl Meter {
    pub fn add(&self, n: u64) {
        self.count.fetch_add(n, Relaxed);
    }

    /// Make it `n`, for a meter that holds the last of something.
    pub fn note(&self, n: u64) {
        self.count.store(n, Relaxed);
    }

    pub fn reset(&self) {
        self.note(0);
    }

    pub fn count(&self) -> u64 {
        self.count.load(Relaxed)
    }
}

#[cfg(not(any(test, feature = "test-probes")))]
impl Switch {
    #[inline(always)]
    pub fn on(&self) -> bool {
        false
    }

    #[inline(always)]
    pub fn take(&self) -> bool {
        false
    }
}

#[cfg(not(any(test, feature = "test-probes")))]
impl<T> Probe<T> {
    #[inline(always)]
    pub fn is_set(&self) -> bool {
        false
    }

    #[inline(always)]
    pub fn get(&self) -> Option<T> {
        None
    }
}

#[cfg(not(any(test, feature = "test-probes")))]
impl Meter {
    #[inline(always)]
    pub fn add(&self, _: u64) {}

    #[inline(always)]
    pub fn note(&self, _: u64) {}
}
