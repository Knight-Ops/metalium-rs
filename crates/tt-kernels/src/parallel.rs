//! Work shared out over the host's threads, its results in the order of the work whichever thread
//! was first.
//!
//! The threads are scoped, so what runs on them borrows from the caller. One thread is the caller's
//! own: nothing is spawned. A panic on one goes on in the caller, as if it had run there.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread::ScopedJoinHandle;

/// The host's cores, asked once: `available_parallelism` reads the cgroup's CPU quota files on
/// every call, ~40 us.
pub(crate) fn cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get))
}

/// The fewest of a capture's ops that a thread of its own is worth.
pub(crate) const OPS_A_THREAD: usize = 64;

/// The threads to share `items` over so that each has `least` of them or more: up to the host's
/// cores, and at least one. A thread costs ~20 us to spawn.
pub(crate) fn threads_for(items: usize, least: usize) -> usize {
    (items / least).clamp(1, cores())
}

/// `f` of each of `threads` contiguous shares of `0..n`, as even as integers allow.
pub(crate) fn par_shares<R: Send>(
    n: usize,
    threads: usize,
    f: impl Fn(Range<usize>) -> R + Sync,
) -> Vec<R> {
    if threads <= 1 {
        return vec![f(0..n)];
    }
    let f = &f;
    std::thread::scope(|scope| {
        let share = |t: usize| t * n / threads..(t + 1) * n / threads;
        let spawned = (0..threads).map(|t| scope.spawn(move || f(share(t))));
        join(spawned.collect())
    })
}

/// `f` of each of `items`, each thread a contiguous share: for items that take about as long as
/// each other.
pub(crate) fn par_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let shares = par_shares(items.len(), threads, |share| {
        items[share].iter().map(&f).collect::<Vec<R>>()
    });
    shares.into_iter().flatten().collect()
}

/// `f` of each of `items`, each thread taking the next one left: for few items of unlike length,
/// the longest first.
pub(crate) fn par_queue<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let (f, next) = (&f, &AtomicUsize::new(0));
    let done: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
        let take = move || {
            let left = std::iter::from_fn(|| {
                let i = next.fetch_add(1, Ordering::Relaxed);
                Some((i, f(items.get(i)?)))
            });
            left.collect()
        };
        join((0..threads).map(|_| scope.spawn(take)).collect())
    });
    let mut done: Vec<(usize, R)> = done.into_iter().flatten().collect();
    done.sort_unstable_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, r)| r).collect()
}

/// `f` given each of `items` to keep, each thread taking the next one left: for work that writes where
/// its item says and has no result.
pub(crate) fn par_take<T: Send>(items: Vec<T>, threads: usize, f: impl Fn(T) + Sync) {
    if threads <= 1 {
        return items.into_iter().for_each(f);
    }
    let left = Mutex::new(items.into_iter());
    // Its own function: the lock is given back before the item is worked on.
    let next = || left.lock().unwrap_or_else(PoisonError::into_inner).next();
    let take = || std::iter::from_fn(next).for_each(&f);
    std::thread::scope(|scope| {
        join((0..threads).map(|_| scope.spawn(take)).collect());
    });
}

/// What each thread returned, in the order they were spawned.
fn join<R>(threads: Vec<ScopedJoinHandle<'_, R>>) -> Vec<R> {
    let threads = threads.into_iter();
    threads
        .map(|t| t.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mapper_gives_the_results_in_the_order_of_the_work() {
        for n in [0usize, 1, 2, 7, 64, 1000] {
            let items: Vec<usize> = (0..n).collect();
            let expected: Vec<usize> = items.iter().map(|i| i * i).collect();
            for threads in [0, 1, 2, 3, 16] {
                let what = format!("{n} items on {threads} threads");
                assert_eq!(par_map(&items, threads, |i| i * i), expected, "{what}");
                // The first items are the slowest: the last are done before them.
                let unlike = |&i: &usize| {
                    if i < 2 {
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                    i * i
                };
                assert_eq!(par_queue(&items, threads, unlike), expected, "{what}");
                let shares = par_shares(n, threads, Iterator::collect::<Vec<_>>);
                assert_eq!(shares.len(), threads.max(1), "{what}");
                assert_eq!(shares.concat(), items, "{what}");
                let sizes = shares.iter().map(Vec::len);
                let (least, most) = (sizes.clone().min(), sizes.max());
                assert!(most.unwrap() - least.unwrap() <= 1, "{what}: even");
            }
        }
    }

    /// Each item waits until another is worked on: one after another, none ever would be.
    #[test]
    fn items_to_keep_are_worked_on_at_once() {
        let (at_once, both) = (Mutex::new(0), std::sync::Condvar::new());
        let met = AtomicUsize::new(0);
        par_take(vec![(); 2], 2, |()| {
            *at_once.lock().unwrap() += 1;
            both.notify_all();
            let long = std::time::Duration::from_secs(10);
            let n = at_once.lock().unwrap();
            let (n, _) = both.wait_timeout_while(n, long, |n| *n < 2).unwrap();
            met.fetch_add(usize::from(*n == 2), Ordering::Relaxed);
        });
        assert_eq!(met.into_inner(), 2);
        for threads in [0, 1, 3] {
            let sum = AtomicUsize::new(0);
            let add = |i| {
                sum.fetch_add(i, Ordering::Relaxed);
            };
            par_take((0..100).collect(), threads, add);
            assert_eq!(sum.into_inner(), 4950, "{threads} threads");
        }
    }

    #[test]
    fn a_thread_is_given_its_least_and_there_is_always_one() {
        assert_eq!([0, 63, 64, 127].map(|n| threads_for(n, 64)), [1; 4]);
        assert_eq!(threads_for(128, 64), cores().min(2));
        assert_eq!(threads_for(usize::MAX, 1), cores());
    }

    #[test]
    #[should_panic(expected = "the item's own words")]
    fn a_panic_keeps_its_message() {
        par_map(&[0; 8], 4, |_| panic!("the item's own words"));
    }
}
