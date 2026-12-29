//! What is built once a process and kept: kernels and layouts by what decides them.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::l1::{self, Planned};

/// A map from what decides a value to the value, kept for the life of the process: a `static`.
///
/// It keeps every entry unless it is [`MemoCache::bounded`]. A kernel built again in the middle of a run costs more than
/// the few kilobytes it takes, so a bound is for keys that were seen to grow without end
/// ([`counts`]).
///
/// A value is built with the cache unlocked, so that building one may ask for others. Two threads
/// may then build the same one: the first in is the one both get.
pub(crate) struct MemoCache<K, V> {
    /// What it holds, in [`counts`].
    name: &'static str,
    most: usize,
    entries: OnceLock<Mutex<HashMap<K, V>>>,
}

impl<K: Eq + Hash + Send, V: Clone + Send> MemoCache<K, V> {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self::bounded(name, usize::MAX)
    }

    /// One that holds at most `most` entries: a new one past them empties it first.
    pub(crate) const fn bounded(name: &'static str, most: usize) -> Self {
        MemoCache {
            name,
            most,
            entries: OnceLock::new(),
        }
    }

    /// `key`'s value, made by `build` the first time.
    pub(crate) fn get_or_build(&'static self, key: K, build: impl FnOnce() -> V) -> V {
        match self.get(&key) {
            Some(v) => v,
            None => self.keep(key, build()),
        }
    }

    /// [`MemoCache::get_or_build`] of a `build` that can fail: a failure is not kept.
    pub(crate) fn get_or_try_build<E>(
        &'static self,
        key: K,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        match self.get(&key) {
            Some(v) => Ok(v),
            None => Ok(self.keep(key, build()?)),
        }
    }

    pub(crate) fn get(&'static self, key: &K) -> Option<V> {
        self.lock().get(key).cloned()
    }

    /// Keep `value`, unless `key` has one: what `key` has now.
    fn keep(&'static self, key: K, value: V) -> V {
        let mut entries = self.lock();
        if entries.len() >= self.most && !entries.contains_key(&key) {
            entries.clear();
        }
        entries.entry(key).or_insert(value).clone()
    }

    /// The entries. A panic elsewhere cannot leave one half made: only whole values are put in, and
    /// none is built under the lock.
    fn lock(&'static self) -> MutexGuard<'static, HashMap<K, V>> {
        let entries = self.entries.get_or_init(|| {
            registry().push(self);
            Mutex::default()
        });
        entries.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// A [`MemoCache`] of what is built from layouts planned in this thread's arena ([`l1::arena`]):
/// keyed by the arena's end too, since the values name its addresses, and with what their plans
/// noted ([`l1::note_planned`]), noted again on every hit.
///
/// What is planned against [`l1::ring_end`] has that in its own key.
pub(crate) struct PlannedMemo<K, V>(MemoCache<(K, u64), (V, Planned)>);

impl<K: Eq + Hash + Send, V: Clone + Send> PlannedMemo<K, V> {
    pub(crate) const fn new(name: &'static str) -> Self {
        PlannedMemo(MemoCache::new(name))
    }

    /// `key`'s value, made by `build` the first time in an arena of this end. A failure is not
    /// kept, and what it planned is noted.
    pub(crate) fn get_or_try_build<E>(
        &'static self,
        key: K,
        build: impl FnOnce() -> Result<V, E>,
    ) -> Result<V, E> {
        let key = (key, l1::arena().end);
        if let Some((value, planned)) = self.0.get(&key) {
            l1::note_planned(planned);
            return Ok(value);
        }
        let (built, planned) = l1::planned_by(build);
        l1::note_planned(planned);
        Ok(self.0.keep(key, (built?, planned)).0)
    }
}

/// A cache's name and how many entries it holds.
trait Counted: Sync {
    fn count(&'static self) -> (&'static str, usize);
}

impl<K: Eq + Hash + Send, V: Clone + Send> Counted for MemoCache<K, V> {
    fn count(&'static self) -> (&'static str, usize) {
        (self.name, self.lock().len())
    }
}

/// Every cache used so far.
fn registry() -> MutexGuard<'static, Vec<&'static dyn Counted>> {
    static USED: Mutex<Vec<&'static dyn Counted>> = Mutex::new(Vec::new());
    USED.lock().unwrap_or_else(|p| p.into_inner())
}

/// The entries of each cache used so far, by name: whether a long run's caches settle. Only one that
/// keeps growing needs a bound.
pub fn counts() -> Vec<(&'static str, usize)> {
    let used = registry().clone();
    let mut counts: Vec<_> = used.into_iter().map(|c| c.count()).collect();
    counts.sort_unstable();
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_built_once_and_counted() {
        static MEMO: MemoCache<u32, u32> = MemoCache::new("test: built once");
        let mut built = 0;
        for key in [1, 2, 1, 1, 2] {
            let v = MEMO.get_or_build(key, || {
                built += 1;
                key * 10
            });
            assert_eq!(v, key * 10);
        }
        assert_eq!(built, 2);
        assert!(counts().contains(&("test: built once", 2)));
    }

    #[test]
    fn a_failure_is_not_kept() {
        static MEMO: MemoCache<u32, u32> = MemoCache::new("test: failures");
        assert_eq!(MEMO.get_or_try_build(1, || Err("no")), Err("no"));
        assert_eq!(MEMO.get_or_try_build(1, || Ok::<_, &str>(5)), Ok(5));
        assert_eq!(MEMO.get_or_try_build(1, || Err("no")), Ok(5));
    }

    #[test]
    fn a_bounded_one_starts_again_when_full() {
        static MEMO: MemoCache<u32, u32> = MemoCache::bounded("test: bounded", 3);
        for key in 0..3 {
            MEMO.get_or_build(key, || key);
        }
        MEMO.get_or_build(2, || unreachable!("kept"));
        assert_eq!(MEMO.count().1, 3);
        MEMO.get_or_build(3, || 3);
        assert_eq!((MEMO.count().1, MEMO.get(&2)), (1, None));
    }

    /// A build may use the cache it is for, and a build that panics leaves the cache working.
    #[test]
    fn a_build_runs_with_the_cache_unlocked() {
        static MEMO: MemoCache<u32, u32> = MemoCache::new("test: nested");
        let v = MEMO.get_or_build(1, || MEMO.get_or_build(2, || 20) + 1);
        assert_eq!(v, 21);
        let panicked = std::panic::catch_unwind(|| MEMO.get_or_build(3, || panic!("a build")));
        assert!(panicked.is_err());
        assert_eq!(MEMO.get_or_build(3, || 30), 30);
    }

    /// Notes are the same whether the value was built or found, on top of what the op noted
    /// before; another arena end is another entry.
    #[test]
    fn a_planned_value_notes_its_plan_on_every_hit() {
        static MEMO: PlannedMemo<u32, u64> = PlannedMemo::new("test: planned");
        let base = tt_isa::l1::DATA.base;
        let ask = || {
            MEMO.get_or_try_build(7, || {
                l1::note_planned_top(base + 0x1000);
                Ok::<_, ()>(l1::arena().end)
            })
        };
        l1::take_planned();
        for _ in 0..2 {
            assert_eq!(ask(), Ok(l1::arena().end));
            assert_eq!(l1::take_planned().top, base + 0x1000);
            l1::note_planned_top(base + 0x2000);
            assert_eq!(ask(), Ok(l1::arena().end));
            assert_eq!(l1::take_planned().top, base + 0x2000);
        }
        let end = l1::arena().end - 0x4000;
        let was = l1::set_arena_end(end);
        assert_eq!(ask(), Ok(end));
        l1::set_arena_end(was);
        l1::take_planned();
    }
}
