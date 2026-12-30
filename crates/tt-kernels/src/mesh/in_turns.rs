//! [`InTurns`]: a value that several owners reach, one at a time.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// A value that several owners reach, one at a time, as they agree among themselves: a card's
/// session is its mesh's and its engine's, on two threads. Nothing is locked here: who gives out
/// a second owner ([`InTurns::share`]) promises the turns.
///
/// Every access starts at the cell, and no owner keeps a reference or a pointer to the value past
/// a borrow of its own handle. So what one owner borrowed earlier, and through what, says nothing
/// about what another may borrow now: only borrows alive at once count.
///
/// The value drops with its last owner.
pub struct InTurns<X>(Arc<UnsafeCell<X>>);

impl<X> InTurns<X> {
    pub fn new(x: X) -> Self {
        Self(Arc::new(UnsafeCell::new(x)))
    }

    /// Another owner of the value.
    ///
    /// # Safety
    ///
    /// For as long as there are several owners: while one's borrow of the value to change it
    /// (`DerefMut`) is alive, no other's borrow is, and an owner on another thread borrows only
    /// after that thread has synchronized with the last borrow's end (a lock, a channel).
    pub unsafe fn share(&self) -> Self {
        Self(self.0.clone())
    }
}

// SAFETY: an owner sent to another thread reaches the value there, and may drop it there: `X` is
// `Send`. Where another owner stays behind, `share`'s caller keeps their borrows apart and in
// order. The count of owners is an `Arc`'s.
unsafe impl<X: Send> Send for InTurns<X> {}

impl<X> Deref for InTurns<X> {
    type Target = X;
    fn deref(&self) -> &X {
        // SAFETY: valid while this owner is. This owner's borrows are `self`'s, so it has no other
        // to change the value; another owner has none now (`share`).
        unsafe { &*self.0.get() }
    }
}

impl<X> DerefMut for InTurns<X> {
    fn deref_mut(&mut self) -> &mut X {
        // SAFETY: valid while this owner is. This owner's only borrow is this one, as `self` is
        // borrowed to change it; another owner has none now (`share`).
        unsafe { &mut *self.0.get() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A mesh of two cards, and the group it is in, as `burn_tt::mesh_group` keeps them.
    struct Group {
        cards: Vec<InTurns<Vec<u32>>>,
        jobs: u32,
    }

    /// One card's engine: what its thread holds between its jobs too.
    struct Engine {
        group: InTurns<Group>,
        session: InTurns<Vec<u32>>,
    }

    impl Engine {
        fn alone(&mut self, job: u32) {
            self.session.push(job);
        }

        /// Each way the mesh borrows its cards: one, all at once, and each again.
        fn all(&mut self, job: u32) {
            let group = &mut *self.group;
            group.jobs += 1;
            group.cards[0].push(job);
            let every: Vec<&mut Vec<u32>> = group.cards.iter_mut().map(|c| &mut **c).collect();
            for card in every {
                card.push(job + 1);
            }
            group.cards[1].push(job + 2);
        }
    }

    /// The engines and the group take turns, on a thread each, for many jobs. Run by Miri this
    /// checks the borrows as well (`cargo miri test -p tt-kernels in_turns`).
    #[test]
    fn engines_and_their_group_reach_the_cards_in_turns() {
        const JOBS: u32 = 20;
        let cards = (0..2).map(|_| InTurns::new(Vec::new())).collect();
        let group = InTurns::new(Group { cards, jobs: 0 });
        let engine = |c: usize| {
            // SAFETY: `turn` is held around every job, and the test reads the group itself only
            // once the threads have ended.
            unsafe {
                Engine {
                    session: group.cards[c].share(),
                    group: group.share(),
                }
            }
        };
        let mut engines = [engine(0), engine(1)];
        let turn = Mutex::new(());
        let [first, second] = &mut engines;
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..JOBS {
                    let _turn = turn.lock().unwrap();
                    second.alone(1);
                }
            });
            for _ in 0..JOBS {
                let _turn = turn.lock().unwrap();
                first.alone(1);
                first.all(10);
                first.alone(1);
            }
        });
        drop(engines);
        assert_eq!(group.jobs, JOBS);
        let sums: Vec<u32> = group.cards.iter().map(|c| c.iter().sum()).collect();
        assert_eq!(sums, [JOBS * (1 + 10 + 11 + 1), JOBS * (1 + 11 + 12)]);
    }

    #[test]
    fn the_last_owner_drops_the_value() {
        let value = Arc::new(());
        let one = InTurns::new(value.clone());
        // SAFETY: neither is borrowed.
        let two = unsafe { one.share() };
        drop(one);
        assert_eq!(Arc::strong_count(&value), 2);
        drop(two);
        assert_eq!(Arc::strong_count(&value), 1);
    }
}
