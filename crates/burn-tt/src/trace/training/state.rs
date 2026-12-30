//! What a traced training step carries from one step to the next ([`StepState`]).

use std::cell::RefCell;

use burn_backend::{TensorData, TensorMetadata};

use crate::tensor::TtTensor;

/// What a training step reads and leaves changed: a model, its optimizer, a loss scale.
///
/// A clone is another state of the same tensors. Whatever else it holds (an optimizer's count of steps) goes
/// where the step takes it, as in a step that is not traced.
pub trait StepState: Clone {
    /// Every tensor of it that a step may change, always in the same order.
    fn tensors(&self) -> Vec<TtTensor>;
}

impl StepState for TtTensor {
    fn tensors(&self) -> Vec<TtTensor> {
        vec![self.clone()]
    }
}

impl<S: StepState> StepState for Vec<S> {
    fn tensors(&self) -> Vec<TtTensor> {
        self.iter().flat_map(S::tensors).collect()
    }
}

impl<A: StepState, B: StepState> StepState for (A, B) {
    fn tensors(&self) -> Vec<TtTensor> {
        let mut all = self.0.tensors();
        all.extend(self.1.tensors());
        all
    }
}

thread_local! {
    static LISTED: RefCell<Option<Vec<TtTensor>>> = const { RefCell::new(None) };
}

/// The tensors that `read` reads back (`into_data`), in order, with nothing read: each read gives data of no
/// elements. How a [`StepState`] lists a Burn module's or optimizer's tensors, by turning its record into its
/// item.
pub fn tensors_read_by(read: impl FnOnce()) -> Vec<TtTensor> {
    struct Restore(Option<Vec<TtTensor>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LISTED.set(self.0.take());
        }
    }
    let _outer = Restore(LISTED.replace(Some(Vec::new())));
    read();
    LISTED.take().unwrap_or_default()
}

/// If a list is being made, put `tensor` on it: the data its reader gets.
pub(crate) fn listed(tensor: &TtTensor) -> Option<TensorData> {
    LISTED.with_borrow_mut(|l| {
        l.as_mut()?.push(tensor.clone());
        let mut none = TensorData::new(Vec::<f32>::new(), [0]);
        none.dtype = tensor.dtype();
        Some(none)
    })
}
