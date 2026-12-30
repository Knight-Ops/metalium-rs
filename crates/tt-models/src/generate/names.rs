//! What a build is called in the files kept of it: its snapshot, the traces in that, its residency
//! plans. Each is part of a key, so where its text changes nothing kept before is found.

use std::fmt::{Debug, Display};
use std::hash::{Hash, Hasher};

use super::shapes::Shapes;

/// The build of a generator's traces on one card.
pub(crate) fn card_build(shapes: &Shapes) -> String {
    format!("a card's, {shapes:?}")
}

/// The build of stage `s` of a pipeline of `slots`, whose last stage guesses `guesses` tokens a round.
pub(crate) fn stage_build(s: usize, slots: usize, shapes: &Shapes, guesses: usize) -> String {
    format!("stage {s}, {slots} slots of {shapes:?}, {guesses} guesses")
}

/// The trace of `key` where a build has one set of them.
pub(crate) fn trace(key: impl Debug) -> String {
    format!("{key:?}")
}

/// The trace of `key` in set `i` of several.
pub(crate) fn trace_in(i: usize, key: impl Debug) -> String {
    format!("{i} {key:?}")
}

/// The residency plans of the traces of a model of type `M`, `part` of what is built of it.
pub(crate) fn plans<M: ?Sized>(part: impl Display) -> String {
    format!("{}, {part}", std::any::type_name::<M>())
}

/// Tells the plans of `model`'s steps, `part` of them, from another model's of the same keys and shapes
/// in this process (`burn_tt::SharedStateTraces::set_plan_scope`).
pub(crate) fn plan_scope<M>(model: &M, part: impl Hash) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let model_at = std::ptr::from_ref(model) as usize;
    (std::any::type_name::<M>(), model_at, part).hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests {
    use burn_tt::{Tt, TtBackend};

    use super::super::traced::Key;
    use super::*;

    /// Files are kept under these names: a change here gives up every snapshot and plan that users have.
    #[test]
    fn what_is_kept_on_disk_keeps_its_name() {
        let shapes = Shapes::new(96, &[8, 32]).with_prefixes(&[]);
        assert_eq!(
            card_build(&shapes),
            "a card's, Shapes { max_len: 96, chunks: [8, 32], steps: [64, 96], prefixes: [96] }"
        );
        assert_eq!(
            stage_build(1, 2, &shapes, 3),
            "stage 1, 2 slots of Shapes { max_len: 96, chunks: [8, 32], steps: [64, 96], \
             prefixes: [96] }, 3 guesses"
        );
        let keys = [
            (Key::Step(64), "Step(64)"),
            (Key::Chunk { c: 8, len: 96 }, "Chunk { c: 8, len: 96 }"),
            (
                Key::Check { rows: 4, len: 96 },
                "Check { rows: 4, len: 96 }",
            ),
            (
                Key::DraftRound { rows: 8, len: 96 },
                "DraftRound { rows: 8, len: 96 }",
            ),
            (Key::Fresh, "Fresh"),
            (Key::CatchUp, "CatchUp"),
            (Key::Round(64), "Round(64)"),
            (Key::Guess(64), "Guess(64)"),
            (Key::Settle, "Settle"),
        ];
        for (key, name) in keys {
            assert_eq!(trace(key), name);
            assert_eq!(trace_in(1, key), format!("1 {name}"));
        }
    }

    /// A model's type is part of its plans' name, its module with it.
    #[test]
    fn a_model_s_type_keeps_its_name() {
        let on = |name: &str, backend: &str| format!("tt_models::{name}<{backend}>, stage 1");
        let tt = std::any::type_name::<Tt>();
        let eager = std::any::type_name::<TtBackend>();
        let of = |s| format_args!("stage {s}").to_string();
        assert_eq!(
            plans::<crate::llama::Llama<Tt>>(of(1)),
            on("llama::Llama", tt)
        );
        assert_eq!(
            plans::<crate::inkling::Inkling<Tt>>(of(1)),
            on("inkling::Inkling", tt)
        );
        assert_eq!(
            plans::<crate::qwen35::Qwen35<TtBackend>>(of(1)),
            on("qwen35::Qwen35", eager)
        );
        assert_eq!(
            plans::<crate::qwen4::model::Qwen4<TtBackend>>(of(1)),
            on("qwen4::model::Qwen4", eager)
        );
        assert_eq!(
            plans::<crate::glimmer::sharded::ShardedGlimmer<Tt>>(of(1)),
            on("glimmer::sharded::ShardedGlimmer", tt)
        );
        assert_eq!(eager, "burn_tt::TtBackend");
        assert_eq!(tt, "burn_fusion::backend::Fusion<burn_tt::TtBackend>");
    }
}
