//! What is built once a process and kept: kernels and layouts by what decides them.
//!
//! An op's role programs ([`Programs`]) can be made nowhere else than in a [`KeptPrograms`]: a builder that
//! made them on every call would have the session encode, check and hash them on every call too
//! (`session::programs`), a cost of the host's that no result shows.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::code::{Code, LoopedRoles, Programs};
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
        entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// A [`MemoCache`] of what is built from layouts planned in this thread's arena ([`l1::arena`]):
/// keyed by the arena's end too, since the values name its addresses, and with what their plans
/// noted ([`l1::note_planned`]), noted again on every hit.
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

/// A number an op's caller may give anew on every call (an element-wise op's scalar, a softmax's
/// scale, an epsilon, a clip's constants), as a part of a key: by its bits, so that `-0.0` and `0.0`
/// are two and a NaN is itself.
///
/// The programs that hold one are built again for each value, so it is a part of its own in the key
/// and in the builder's arguments.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct Scalar(u32);

impl Scalar {
    pub fn get(self) -> f32 {
        f32::from_bits(self.0)
    }
}

impl From<f32> for Scalar {
    fn from(v: f32) -> Self {
        Scalar(v.to_bits())
    }
}

impl std::fmt::Debug for Scalar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} ({:#010x})", self.get(), self.0)
    }
}

/// What makes [`Programs`]: only [`KeptPrograms`] has one, for the time of a build.
pub(crate) struct Keep(());

impl Keep {
    /// `roles` as the programs of a kernel.
    pub(crate) fn programs(&self, roles: LoopedRoles) -> Programs {
        let programs = Programs::new(self, roles);
        #[cfg(debug_assertions)]
        check::note(programs.digest());
        programs
    }

    /// `programs` with another math role, their other two not made again.
    pub(crate) fn with_math(&self, programs: &Programs, math: Code) -> Programs {
        let programs = programs.with_math(self, math);
        #[cfg(debug_assertions)]
        check::note(programs.digest());
        programs
    }

    /// `roles`, none of which repeats a block, as the programs of a kernel.
    pub(crate) fn plain(&self, roles: [Vec<tt_isa::isa::Instruction>; 3]) -> Programs {
        self.programs((roles, Default::default()))
    }
}

/// An op's kernel programs, and what goes with them (their layout, whole steps), by what decides
/// them: a `static` in the op's builder, and the one place its [`Programs`] are made.
///
/// **A key holds everything that decides the programs**: shapes, rows, formats, fidelity, slots, a
/// scalar ([`Scalar`]), and every process-wide setting or probe the builder reads. `build` is a
/// function, not a closure over the caller's values, so what the key lacks it cannot read, but for
/// two things. `derived` is what the caller has worked out from the key already (a layout, say) and
/// need not be worked out again; nothing else goes there. And a `static` the builder reads, which the
/// key has to hold: a build with debug assertions builds again on a hit where a gate asks for it
/// ([`probe_check_kept`]) and refuses programs that are not the ones kept.
///
/// The arena's end ([`l1::arena`]) and the settings and probes any builder may meet ([`settings`])
/// are a part of every key, and what a build's plans noted ([`l1::note_planned`]) is noted again on
/// every hit.
pub(crate) struct KeptPrograms<K, V>(MemoCache<(K, u64, u32), Made<V>>);

/// The process-wide settings and probes of the Matrix Unit's shared code, which every op's builder
/// may read. An op's own are in its key.
fn settings() -> u32 {
    crate::matmul::program_settings()
}

/// What a build made and planned.
#[derive(Clone)]
struct Made<V> {
    value: V,
    planned: Planned,
    /// Of the programs' words.
    #[cfg(debug_assertions)]
    digest: u64,
    /// How often it was found.
    #[cfg(debug_assertions)]
    found: std::sync::Arc<std::sync::atomic::AtomicU32>,
}

/// Entries a [`KeptPrograms`] holds, past which it starts again from empty: a key with a number that changes
/// at every step (a learning rate, a loss scale) never comes back, and its programs would stay for
/// nothing. Sixteen times what the fullest cache holds for a large model (Qwen4's chunks and steps: 246,
/// whatever its layers), so that none a model asks for again is lost; and some 33 MB of a cache that such
/// numbers do fill, at the 8 KB its kernels take on average.
pub(crate) const MOST: usize = 4096;

impl<K: Eq + Hash + Send, V: Clone + Send> KeptPrograms<K, V> {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self::bounded(name, MOST)
    }

    /// One of at most `most` entries, for keys that do not come back.
    pub(crate) const fn bounded(name: &'static str, most: usize) -> Self {
        KeptPrograms(MemoCache::bounded(name, most))
    }

    /// `key`'s value, made by `build` the first time in an arena of this end.
    pub(crate) fn get_or_build<D: Copy>(
        &'static self,
        key: K,
        derived: D,
        build: fn(&Keep, &K, D) -> V,
    ) -> V {
        let built = self.kept(key, |k| {
            Ok::<_, std::convert::Infallible>(build(&Keep(()), k, derived))
        });
        match built {
            Ok(value) => value,
            Err(never) => match never {},
        }
    }

    /// [`KeptPrograms::get_or_build`] of a `build` that can fail: a failure is not kept, and what it planned
    /// is noted.
    pub(crate) fn get_or_try_build<D: Copy, E>(
        &'static self,
        key: K,
        derived: D,
        build: fn(&Keep, &K, D) -> Result<V, E>,
    ) -> Result<V, E> {
        self.kept(key, |k| build(&Keep(()), k, derived))
    }

    fn kept<E>(&'static self, key: K, build: impl Fn(&K) -> Result<V, E>) -> Result<V, E> {
        let key = (key, l1::arena().end, settings());
        if let Some(made) = self.0.get(&key) {
            #[cfg(debug_assertions)]
            self.check(&made, || build(&key.0));
            l1::note_planned(made.planned);
            return Ok(made.value);
        }
        let made = Self::make(|| build(&key.0));
        l1::note_planned(made.planned);
        Ok(self.0.keep(key, made.whole()?).value)
    }

    fn make<E>(build: impl FnOnce() -> Result<V, E>) -> Made<Result<V, E>> {
        #[cfg(debug_assertions)]
        let outer = check::begin();
        let (value, planned) = l1::planned_by(build);
        Made {
            value,
            planned,
            #[cfg(debug_assertions)]
            digest: check::end(outer),
            #[cfg(debug_assertions)]
            found: Default::default(),
        }
    }

    /// Build `made` again, where a gate asks for it, and refuse other programs or another plan than it
    /// has. Of the times it is found, the first few and then ever fewer: an op of many jobs finds it
    /// for each.
    #[cfg(debug_assertions)]
    fn check<E>(&'static self, made: &Made<V>, build: impl FnOnce() -> Result<V, E>) {
        use std::sync::atomic::Ordering::Relaxed;
        check::note(made.digest);
        let found = made.found.fetch_add(1, Relaxed) + 1;
        if !check::ON.load(Relaxed) || (found > 4 && !found.is_power_of_two()) {
            return;
        }
        // The build this is found in has noted it already.
        let around = check::begin();
        let again = Self::make(build);
        check::resume(around);
        let same =
            again.value.is_ok() && (again.digest, again.planned) == (made.digest, made.planned);
        assert!(
            same,
            "{}: built again, a kept value has other programs or another plan: its key lacks \
             something its builder reads",
            self.0.name
        );
    }
}

impl<V, E> Made<Result<V, E>> {
    fn whole(self) -> Result<Made<V>, E> {
        Ok(Made {
            value: self.value?,
            planned: self.planned,
            #[cfg(debug_assertions)]
            digest: self.digest,
            #[cfg(debug_assertions)]
            found: self.found,
        })
    }
}

/// A digest of the programs a build makes and takes from other caches, in order.
#[cfg(debug_assertions)]
mod check {
    use std::cell::Cell;
    use std::sync::atomic::AtomicBool;

    pub(super) static ON: AtomicBool = AtomicBool::new(cfg!(test));

    std::thread_local! {
        static DIGEST: Cell<u64> = const { Cell::new(0) };
    }

    pub(super) fn note(digest: u64) {
        DIGEST.set(
            (DIGEST.get() ^ digest)
                .wrapping_mul(0x0100_0000_01b3)
                .rotate_left(29),
        );
    }

    /// Start a build's own digest: the one it is nested in.
    pub(super) fn begin() -> u64 {
        DIGEST.replace(0)
    }

    /// Go on with `outer`, what came since left out.
    pub(super) fn resume(outer: u64) {
        DIGEST.set(outer);
    }

    /// A build's digest, `outer` going on with it.
    pub(super) fn end(outer: u64) -> u64 {
        let digest = DIGEST.replace(outer);
        note(digest);
        digest
    }
}

/// Whether kept programs are built again on every hit and compared ([`KeptPrograms`]), in a build with debug
/// assertions: for gates. Without them it does nothing.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_check_kept(on: bool) {
    #[cfg(debug_assertions)]
    check::ON.store(on, std::sync::atomic::Ordering::Relaxed);
    let _ = on;
}

/// A gate's negative control, never for use: every cache used so far starts again from empty, so
/// that each op builds its programs as if none were kept.
#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_forget_kept() {
    let used = registry().clone();
    used.into_iter().for_each(Counted::forget);
}

/// A cache's name and how many entries it holds.
trait Counted: Sync {
    fn count(&'static self) -> (&'static str, usize);
    #[cfg(any(test, feature = "test-probes"))]
    fn forget(&'static self);
}

impl<K: Eq + Hash + Send, V: Clone + Send> Counted for MemoCache<K, V> {
    fn count(&'static self) -> (&'static str, usize) {
        (self.name, self.lock().len())
    }

    #[cfg(any(test, feature = "test-probes"))]
    fn forget(&'static self) {
        self.lock().clear();
    }
}

/// Every cache used so far.
fn registry() -> MutexGuard<'static, Vec<&'static dyn Counted>> {
    static USED: Mutex<Vec<&'static dyn Counted>> = Mutex::new(Vec::new());
    USED.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The entries of each cache used so far, by name: whether a long run's caches settle. Only one that
/// keeps growing needs a bound. `burn-tt` prints them as a card detaches (`TT_HOST_TIMES=1`).
pub fn counts() -> Vec<(&'static str, usize)> {
    let used = registry().clone();
    let mut counts: Vec<_> = used.into_iter().map(Counted::count).collect();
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

    /// Hand-made programs of `words` `NOP`s.
    fn nops(keep: &Keep, words: usize) -> Programs {
        keep.plain([vec![tt_isa::sfpu::nop(); words], Vec::new(), Vec::new()])
    }

    /// One key names one kernel's programs, made once; another scalar, sign of zero included, is
    /// another key.
    #[test]
    fn kept_programs_are_the_same_ones_each_time() {
        static KEPT: KeptPrograms<(usize, Scalar), Programs> = KeptPrograms::new("test: kept");
        let ask = |words, by: f32| {
            KEPT.get_or_build((words, by.into()), (), |keep, &(words, _), ()| {
                nops(keep, words)
            })
        };
        let first = ask(3, 0.0);
        assert_eq!(first.id(), ask(3, 0.0).id());
        assert_ne!(first.id(), ask(3, -0.0).id());
        assert_ne!(first.id(), ask(4, 0.0).id());
    }

    /// Programs that take others from a cache of their own are the same whether those were made for them
    /// or found, however often.
    #[test]
    fn kept_programs_of_kept_programs_are_found() {
        let ask = |words| {
            static OUTER: KeptPrograms<usize, [Programs; 2]> = KeptPrograms::new("test: outer");
            OUTER.get_or_build(words, (), |keep, &words, ()| {
                static INNER: KeptPrograms<(), Programs> = KeptPrograms::new("test: inner");
                let inner = INNER.get_or_build((), (), |keep, (), ()| nops(keep, 9));
                [nops(keep, words), inner]
            })
        };
        let ids = |of: [Programs; 2]| of.map(|p| p.id());
        for words in 1..4 {
            let first = ids(ask(words));
            for _ in 0..5 {
                assert_eq!(ids(ask(words)), first);
            }
        }
    }

    /// What the check is for: a builder that reads a setting its key does not hold.
    #[test]
    #[should_panic(expected = "test: a key too short: built again")]
    fn a_key_that_lacks_a_setting_is_refused_when_it_is_found() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SETTING: AtomicUsize = AtomicUsize::new(1);
        static KEPT: KeptPrograms<(), Programs> = KeptPrograms::new("test: a key too short");
        let ask = || {
            KEPT.get_or_build((), (), |keep, (), ()| {
                nops(keep, SETTING.load(Ordering::Relaxed))
            })
        };
        assert_eq!(ask().id(), ask().id());
        SETTING.store(2, Ordering::Relaxed);
        ask();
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
        let narrowed = crate::plan_context::narrowed(end);
        assert_eq!(ask(), Ok(end));
        drop(narrowed);
        l1::take_planned();
    }
}
