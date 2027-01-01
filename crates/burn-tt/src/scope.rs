//! The precision scopes callers open: [`with_numerics`] and [`with_matmul_mode`].
//!
//! `TtBackend` runs an op as it is called, on the calling thread. `Fusion<TtBackend>`
//! ([`crate::Tt`]) queues it, and runs it later on the device's fusion thread, under the
//! [`StreamId`](burn_fusion::stream::StreamId) of the thread that called it. So a scope is kept
//! twice: for this thread (`crate::numerics`, `crate::matmul_mode`) and for its stream
//! ([`stream`]), which the fusion thread looks up.
//!
//! An op queued before a scope must not run inside it, nor one queued inside run after it: a scope
//! that changes anything runs what its thread has queued, as it opens and as it closes. Ops on
//! both sides of its edge are therefore never fused with each other.
//!
//! burn-tt's own ops set a mode for what they call with the functions of the same names in those
//! two modules, which hold for the thread alone: they are already where the ops run.

use crate::{MatmulMode, Numerics};

/// Run `f` with the work it builds under `numerics`, whatever the device's own, then restore what
/// was in force (also if `f` panics). It holds for the ops this thread calls, on
/// [`TtBackend`](crate::TtBackend) and on [`Tt`](crate::Tt). Scopes nest.
///
/// # Panics
///
/// Inside a trace's capture on this thread that is under another contract: a graph is captured
/// under one.
pub fn with_numerics<R>(numerics: Numerics, f: impl FnOnce() -> R) -> R {
    crate::numerics::with_numerics(numerics, || {
        // A capture's contract already reaches every thread, and is this one.
        #[cfg(feature = "fusion")]
        let _reaches = (!crate::numerics::capturing())
            .then(|| stream::open(|scope| scope.numerics = Some(numerics)));
        f()
    })
}

/// Run `f` with the matmuls it builds in `mode`, whatever the device's own, then restore what was
/// in force (also if `f` panics). It holds for the ops this thread calls, on
/// [`TtBackend`](crate::TtBackend) and on [`Tt`](crate::Tt); wrap `backward()` too to get exact
/// gradients. Scopes nest.
pub fn with_matmul_mode<R>(mode: MatmulMode, f: impl FnOnce() -> R) -> R {
    crate::matmul_mode::with_matmul_mode(mode, || {
        #[cfg(feature = "fusion")]
        let _reaches = stream::open(|scope| scope.matmul = Some(mode));
        f()
    })
}

/// [`with_matmul_mode`] in [`MatmulMode::Exact`].
pub fn exact_matmul<R>(f: impl FnOnce() -> R) -> R {
    with_matmul_mode(MatmulMode::Exact, f)
}

/// [`with_matmul_mode`] in [`MatmulMode::Accurate`].
pub fn accurate_matmul<R>(f: impl FnOnce() -> R) -> R {
    with_matmul_mode(MatmulMode::Accurate, f)
}

/// The scopes open, by the stream of the thread that opened them.
#[cfg(feature = "fusion")]
pub(crate) mod stream {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::panic::{catch_unwind, resume_unwind};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

    use burn_fusion::stream::StreamId;

    use crate::{MatmulMode, Numerics, TtBackend, TtDevice};

    /// What is in force on a stream.
    #[derive(Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct Scope {
        pub(crate) numerics: Option<Numerics>,
        pub(crate) matmul: Option<MatmulMode>,
    }

    static SCOPES: LazyLock<Mutex<HashMap<StreamId, Scope>>> = LazyLock::new(Mutex::default);
    /// How many streams `SCOPES` holds: an op looks no further where none does.
    static OPEN: AtomicUsize = AtomicUsize::new(0);

    fn scopes() -> MutexGuard<'static, HashMap<StreamId, Scope>> {
        SCOPES.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The scope of the stream this thread runs, its own or the one a fusion thread is at.
    pub(crate) fn current() -> Scope {
        if OPEN.load(Ordering::Acquire) == 0 {
            return Scope::default();
        }
        let scopes = scopes();
        scopes
            .get(&StreamId::current())
            .copied()
            .unwrap_or_default()
    }

    /// `stream`'s scope is `scope` from here on.
    fn set(stream: StreamId, scope: Scope) {
        let mut scopes = scopes();
        if scope == Scope::default() {
            scopes.remove(&stream);
        } else {
            scopes.insert(stream, scope);
        }
        OPEN.store(scopes.len(), Ordering::Release);
    }

    /// Change this stream's scope until the result is dropped; nothing, where it is that already.
    pub(super) fn open(change: impl FnOnce(&mut Scope)) -> Option<Open> {
        let before = current();
        let mut scope = before;
        change(&mut scope);
        if scope == before || RUNS_OPS.get() {
            return None;
        }
        run_queued();
        let stream = StreamId::current();
        set(stream, scope);
        Some(Open { stream, before })
    }

    /// A stream's scope, open until dropped.
    pub(super) struct Open {
        stream: StreamId,
        before: Scope,
    }

    impl Drop for Open {
        fn drop(&mut self) {
            let ran = catch_unwind(run_queued);
            set(self.stream, self.before);
            if let Err(panic) = ran {
                if !std::thread::panicking() {
                    resume_unwind(panic);
                }
            }
        }
    }

    /// Run what this thread has queued on every device's fusion stream.
    fn run_queued() {
        for (word, chips) in NAMED.iter().enumerate() {
            let chips = chips.load(Ordering::Relaxed);
            for bit in (0..64).filter(|bit| chips >> bit & 1 == 1) {
                let device = TtDevice::new((word * 64 + bit) as u16);
                burn_fusion::get_client::<TtBackend>(&device).sync(|| ());
            }
        }
    }

    /// The devices Burn has asked the identity of, a bit a chip: every fusion client starts there,
    /// so an op can be queued on no other.
    static NAMED: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];

    /// Burn asked `device`'s identity.
    pub(crate) fn name(device: TtDevice) {
        let (word, bit) = (usize::from(device.chip / 64), 1 << (device.chip % 64));
        if NAMED[word].load(Ordering::Relaxed) & bit == 0 {
            NAMED[word].fetch_or(bit, Ordering::Relaxed);
        }
    }

    thread_local! {
        /// Whether this is a device's fusion thread. It cannot wait for its own queue.
        static RUNS_OPS: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether anything was ever queued: a process that runs `TtBackend` alone waits for no fusion thread.
    static QUEUES: AtomicBool = AtomicBool::new(false);

    /// This thread is a device's fusion thread: burn-fusion made a stream on it.
    pub(crate) fn runs_ops() {
        RUNS_OPS.set(true);
        QUEUES.store(true, Ordering::Release);
    }

    /// Run what this thread has queued, if it may have queued anything; nothing on a fusion thread, which is
    /// running it.
    pub(crate) fn settle() {
        if QUEUES.load(Ordering::Acquire) && !RUNS_OPS.get() {
            run_queued();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_scopes_nest_and_restore_even_after_a_panic() {
        use crate::matmul_mode::scoped;
        assert_eq!(scoped(), None);
        exact_matmul(|| {
            assert_eq!(scoped(), Some(MatmulMode::Exact));
            with_matmul_mode(MatmulMode::Fast, || {
                assert_eq!(scoped(), Some(MatmulMode::Fast));
            });
            assert_eq!(scoped(), Some(MatmulMode::Exact));
        });
        assert_eq!(scoped(), None);
        let caught = std::panic::catch_unwind(|| exact_matmul(|| panic!("inside")));
        assert!(caught.is_err());
        assert_eq!(scoped(), None, "a panic must not leak the override");
    }

    #[cfg(feature = "fusion")]
    mod fusion {
        use std::sync::{Arc, Mutex};

        use burn_backend::ops::FloatTensorOps;
        use burn_backend::{DType, Shape, TensorData};

        use super::super::*;
        use crate::server::engine::StagedOps;
        use crate::server::{attach, AttachGuard};
        use crate::{Tt, TtDevice, TtError};
        use MatmulMode::{Accurate, Exact, Fast};
        use Numerics::{Performance, Reference};

        struct Idle;
        impl StagedOps for Idle {
            fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
                Err(TtError::unsupported("a staged product"))
            }
        }
        crate::engine_defaults!(Idle);

        /// What each op that ran saw in force, by the op's name.
        type Seen = Arc<Mutex<Vec<(&'static str, Numerics, MatmulMode)>>>;

        fn device(chip: u16) -> (TtDevice, AttachGuard, Seen) {
            let device = TtDevice::new(chip);
            let guard = attach(device, |serve| {
                serve.serve(&mut Idle);
                Ok(())
            });
            (device, guard.unwrap(), Seen::default())
        }

        /// Queue an op on `Tt` that records what is in force as it runs.
        fn queue(name: &'static str, device: TtDevice, seen: &Seen) {
            let seen = seen.clone();
            let input = Tt::float_from_data(TensorData::from([0f32]), &device);
            crate::fusion::custom::register(
                "burn-tt:test_scope".into(),
                vec![input],
                &[(Shape::new([1]), DType::F32)],
                Arc::new(move |desc, handles| {
                    let ([input], [output]) = desc.as_fixed();
                    let numerics = crate::numerics(device).unwrap();
                    let matmul = crate::matmul_mode::effective(device);
                    seen.lock().unwrap().push((name, numerics, matmul));
                    let tensor = handles.get_float_tensor::<crate::TtBackend>(input);
                    handles.register_float_tensor::<crate::TtBackend>(&output.id, tensor);
                }),
            );
        }

        fn ran(device: TtDevice, seen: &Seen) -> Vec<(&'static str, Numerics, MatmulMode)> {
            burn_fusion::get_client::<crate::TtBackend>(&device).sync(|| ());
            std::mem::take(&mut seen.lock().unwrap())
        }

        #[test]
        fn a_scope_holds_for_the_ops_queued_inside_it_and_no_others() {
            let (device, _attached, seen) = device(u16::MAX - 10);
            queue("before", device, &seen);
            with_numerics(Performance, || {
                queue("performance", device, &seen);
                accurate_matmul(|| queue("both", device, &seen));
                with_numerics(Performance, || queue("the same again", device, &seen));
                with_numerics(Reference, || queue("reference inside", device, &seen));
                queue("performance again", device, &seen);
            });
            exact_matmul(|| queue("exact", device, &seen));
            queue("after", device, &seen);
            assert_eq!(
                ran(device, &seen),
                [
                    ("before", Reference, Fast),
                    ("performance", Performance, Fast),
                    ("both", Performance, Accurate),
                    ("the same again", Performance, Fast),
                    ("reference inside", Reference, Fast),
                    ("performance again", Performance, Fast),
                    ("exact", Reference, Exact),
                    ("after", Reference, Fast),
                ]
            );
        }

        #[test]
        fn a_panic_ends_the_scope_after_the_ops_it_queued() {
            let (device, _attached, seen) = device(u16::MAX - 11);
            let caught = std::panic::catch_unwind(|| {
                with_numerics(Performance, || {
                    queue("inside", device, &seen);
                    panic!("inside");
                })
            });
            assert!(caught.is_err());
            queue("after", device, &seen);
            assert_eq!(
                ran(device, &seen),
                [("inside", Performance, Fast), ("after", Reference, Fast)]
            );
        }

        #[test]
        fn another_thread_s_ops_keep_their_own() {
            let (device, _attached, seen) = device(u16::MAX - 12);
            with_numerics(Performance, || {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        queue("elsewhere", device, &seen);
                        assert_eq!(ran(device, &seen), [("elsewhere", Reference, Fast)]);
                    });
                });
                queue("here", device, &seen);
                assert_eq!(ran(device, &seen), [("here", Performance, Fast)]);
            });
        }
    }
}
