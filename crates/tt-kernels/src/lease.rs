//! Who owns GDDR: a [`Placement`] holds its allocation, and the last one dropped gives it back.
//!
//! [`crate::tensor::DramAlloc`] alone makes a [`Lease`], one an allocation. A tensor, its views and
//! its copies share it, so GDDR is given back once and only when no handle names it: an op that
//! fails with `?` keeps nothing, and a view may outlive the tensor it was taken of. [`Slots`] says
//! where an allocation lies and owns nothing; what only compares or lists places keeps those.
//!
//! **A drop frees nothing itself.** The card may still be running an op that names the slots, or a
//! trace may name them at each replay, and the drop cannot know. It leaves them on the allocator's
//! list ([`Returned`]), which the session goes through ([`crate::session::Session`]'s `reclaim`)
//! before it allocates: slots wait there for the queue and for the traces that hold them. That one
//! path is all that gives a tensor's slots back, whatever its op declared.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use tt_isa::dram::DramChannel;

use crate::codec::Reader;
use crate::tensor::Slots;

/// What dropped leases gave back and the session has not gone through yet.
#[derive(Debug, Default)]
pub(crate) struct Returned {
    any: AtomicBool,
    slots: Mutex<Vec<Slots>>,
}

impl Returned {
    fn give(&self, slots: Slots) {
        let mut list = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        list.push(slots);
        self.any.store(true, Ordering::Release);
    }

    /// All of it, in the order it was dropped. Asked at every allocation: one load when empty.
    pub(crate) fn take(&self) -> Vec<Slots> {
        if !self.any.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut list = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        self.any.store(false, Ordering::Release);
        std::mem::take(&mut *list)
    }
}

/// One allocation's owner. Not `Clone`: its holders share it.
#[derive(Debug)]
struct Lease {
    slots: Slots,
    returned: Arc<Returned>,
}

/// What has become of a tensor's padding, whichever of its handles or views was asked or written
/// through. At most one of the two holds, and it holds for good.
#[derive(Debug, Default)]
pub(crate) struct PaddingUse {
    /// An op took it to be zero ([`crate::tensor::DramTensor::pad`]). A trace may have recorded that
    /// op, and its replay looks at nothing: every write in place leaves the padding zero.
    relied_on: AtomicBool,
    /// A write in place left it undefined. A trace may have recorded that write, and its replay does
    /// so again after any repair: the padding is never taken to be zero.
    spoiled: AtomicBool,
}

impl PaddingUse {
    pub(crate) fn rely(&self) {
        self.relied_on.store(true, Ordering::Relaxed);
    }

    pub(crate) fn is_relied_on(&self) -> bool {
        self.relied_on.load(Ordering::Relaxed)
    }

    pub(crate) fn spoil(&self) {
        self.spoiled.store(true, Ordering::Relaxed);
    }

    pub(crate) fn is_spoiled(&self) -> bool {
        self.spoiled.load(Ordering::Relaxed)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.returned.give(std::mem::take(&mut self.slots));
    }
}

/// Where a tensor's tiles are, held: the slots are no other tensor's while this, a view of it or a
/// copy lives. Two are equal if they name the same slots the same way.
#[derive(Clone, Debug)]
pub struct Placement {
    slots: Slots,
    lease: Arc<Lease>,
    padding: Arc<PaddingUse>,
}

impl Placement {
    /// The allocator's: `slots` just taken, given back to `returned`.
    pub(crate) fn new(slots: Slots, returned: &Arc<Returned>) -> Placement {
        let lease = Arc::new(Lease {
            slots: slots.clone(),
            returned: returned.clone(),
        });
        let padding = Arc::default();
        Placement {
            slots,
            lease,
            padding,
        }
    }

    /// The same allocation named as `slots`, which lie in it.
    pub(crate) fn named(&self, slots: Slots) -> Placement {
        debug_assert!(slots.same_serial(&self.slots), "a view of another tensor");
        Placement {
            slots,
            lease: self.lease.clone(),
            padding: self.padding.clone(),
        }
    }

    /// The same slots for a tensor of its own in them, whose padding nothing has used: one of many
    /// that lie, or follow one another, in one allocation.
    pub(crate) fn for_another(self) -> Placement {
        Placement {
            padding: Arc::default(),
            ..self
        }
    }

    pub(crate) fn padding(&self) -> &PaddingUse {
        &self.padding
    }

    /// Without holding it.
    pub(crate) fn downgrade(&self) -> WeakPlacement {
        WeakPlacement {
            slots: self.slots.clone(),
            lease: Arc::downgrade(&self.lease),
            padding: self.padding.clone(),
        }
    }
}

impl Deref for Placement {
    type Target = Slots;

    fn deref(&self) -> &Slots {
        &self.slots
    }
}

impl PartialEq for Placement {
    fn eq(&self, other: &Placement) -> bool {
        self.slots == other.slots
    }
}

impl Eq for Placement {}

/// A placement that does not keep its slots: what the session derived from a tensor and refreshes
/// while the tensor lives.
#[derive(Clone, Debug)]
pub(crate) struct WeakPlacement {
    pub(crate) slots: Slots,
    lease: Weak<Lease>,
    padding: Arc<PaddingUse>,
}

impl WeakPlacement {
    pub(crate) fn upgrade(&self) -> Option<Placement> {
        Some(Placement {
            slots: self.slots.clone(),
            lease: self.lease.upgrade()?,
            padding: self.padding.clone(),
        })
    }

    pub(crate) fn padding(&self) -> &PaddingUse {
        &self.padding
    }
}

/// The owners of a snapshot's tensors, as they are read: one an allocation, however often the
/// snapshot names it. An allocation still held here (one of before the build the snapshot is of)
/// keeps the owner it has, so its handles stay good on both sides. The others' give back to a list
/// of their own, which the allocator goes through as well once it takes on the snapshot's state
/// ([`crate::tensor::DramAlloc::set_state`]): what is read and not taken on frees nothing.
#[derive(Clone, Debug)]
pub struct Restored {
    channels: Vec<DramChannel>,
    pub(crate) returned: Arc<Returned>,
    leases: Arc<Mutex<HashMap<u64, Known>>>,
}

/// An allocation [`Restored`] has met. Its tensors share one record of their padding, though several
/// may lie in it: what holds of one is then taken to hold of all.
type Known = (Weak<Lease>, Arc<PaddingUse>);

impl Restored {
    /// On a chip of the channels `channels`, where `held` are held already.
    pub(crate) fn new<'a>(
        channels: &[DramChannel],
        held: impl IntoIterator<Item = &'a Placement>,
    ) -> Restored {
        let held = held.into_iter();
        let leases = held.map(|p| (p.serial(), (Arc::downgrade(&p.lease), p.padding.clone())));
        Restored {
            channels: channels.to_vec(),
            returned: Arc::default(),
            leases: Arc::new(Mutex::new(leases.collect())),
        }
    }

    pub(crate) fn channels(&self) -> &[DramChannel] {
        &self.channels
    }

    /// What [`Slots::write_to`] wrote of a placement, held.
    pub(crate) fn placement(&self, r: &mut Reader<'_>) -> Option<Placement> {
        let slots = Slots::read_from(r, &self.channels)?;
        let mut leases = self.leases.lock().unwrap_or_else(PoisonError::into_inner);
        let known = leases.get(&slots.serial());
        let known = known.and_then(|(lease, padding)| Some((lease.upgrade()?, padding.clone())));
        let (lease, padding) = known.unwrap_or_else(|| {
            let lease = Arc::new(Lease {
                slots: slots.whole(),
                returned: self.returned.clone(),
            });
            let padding = Arc::<PaddingUse>::default();
            leases.insert(slots.serial(), (Arc::downgrade(&lease), padding.clone()));
            (lease, padding)
        });
        Some(Placement {
            slots,
            lease,
            padding,
        })
    }

    /// The same of one that another tensor read before it, or held here, holds: not held by this.
    pub(crate) fn weak(&self, r: &mut Reader<'_>) -> Option<WeakPlacement> {
        let slots = Slots::read_from(r, &self.channels)?;
        let leases = self.leases.lock().unwrap_or_else(PoisonError::into_inner);
        let (lease, padding) = leases.get(&slots.serial())?.clone();
        (lease.strong_count() > 0).then_some(WeakPlacement {
            slots,
            lease,
            padding,
        })
    }
}
