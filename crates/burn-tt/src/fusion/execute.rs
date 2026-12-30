//! Running an optimization: its one op, or its operations as themselves.

mod chain;
mod graph;

use std::ops::Range;

use burn_backend::ops::{ActivationOps, FloatTensorOps};
use burn_fusion::stream::{Context, OrderedExecution, ScalarId};
use burn_ir::{ScalarIr, TensorIr, TensorStatus};

use super::{count, TtFusionRuntime};
use crate::storage::StorageFormat;
use crate::{TtBackend, TtHandle, TtTensor};

/// An optimization being run: the stream's tensors and scalars, and the operations it stands for.
pub(super) struct Run<'a> {
    context: &'a mut Context<TtHandle>,
    execution: &'a OrderedExecution<TtFusionRuntime>,
}

impl<'a> Run<'a> {
    pub(super) fn new(
        context: &'a mut Context<TtHandle>,
        execution: &'a OrderedExecution<TtFusionRuntime>,
    ) -> Self {
        Self { context, execution }
    }

    /// Runs `operations` of the optimization one by one, as the stream recorded them.
    pub(super) fn as_recorded(&mut self, operations: Range<usize>) {
        for index in operations {
            self.operation(index);
        }
    }

    /// The `Drop`s among the operations, once the results are registered.
    fn drops(&mut self, drops: &[usize]) {
        for &index in drops {
            self.operation(index);
        }
    }

    fn operation(&mut self, index: usize) {
        let operation = self.execution.operation_within_optimization(index);
        operation.execute(&mut self.context.handles);
    }

    /// The global tensor for `relative`, read with `relative`'s status. The context's global
    /// description carries the status of the id's last use in the whole converted stream, which
    /// may be a read after this optimization: taking it would consume a handle still needed.
    fn global(&self, relative: &TensorIr) -> TensorIr {
        let global = self.context.tensors.get(&relative.id);
        let mut global = global.cloned().unwrap_or_else(|| relative.clone());
        global.status = relative.status;
        global
    }

    /// `relative` as it is read last: a last read of it frees its handle.
    fn float(&mut self, relative: &TensorIr) -> TtTensor {
        let global = self.global(relative);
        self.context.handles.get_float_tensor::<TtBackend>(&global)
    }

    fn int(&mut self, relative: &TensorIr) -> TtTensor {
        let global = self.global(relative);
        self.context.handles.get_int_tensor::<TtBackend>(&global)
    }

    /// `relative` looked at, not taken.
    fn peek(&mut self, relative: &TensorIr) -> TtTensor {
        let global = self.looked_at(relative);
        self.context.handles.get_float_tensor::<TtBackend>(&global)
    }

    fn peek_int(&mut self, relative: &TensorIr) -> TtTensor {
        let global = self.looked_at(relative);
        self.context.handles.get_int_tensor::<TtBackend>(&global)
    }

    fn looked_at(&self, relative: &TensorIr) -> TensorIr {
        let mut global = self.global(relative);
        global.status = TensorStatus::ReadOnly;
        global
    }

    fn register(&mut self, out: &TensorIr, made: TtTensor) {
        let handles = &mut self.context.handles;
        handles.register_float_tensor::<TtBackend>(&out.id, made);
    }

    fn scalar(&self, id: u64) -> Option<ScalarIr> {
        self.context.scalars.get(&ScalarId { value: id }).copied()
    }

    /// Whether every one of `scalars` is bound to `+0.0`.
    pub(super) fn all_zero(&self, scalars: &[u64]) -> bool {
        let zero = |id: &u64| match self.scalar(*id) {
            Some(ScalarIr::Float(v)) => v.to_bits() == 0,
            _ => false,
        };
        scalars.iter().all(zero)
    }

    /// `relu(lhs + rhs)`: one op on plain F32, else the two.
    pub(super) fn add_relu(&mut self, lhs: &TensorIr, rhs: &TensorIr, out: &TensorIr) {
        count("tt_add_relu");
        let out = self.global(out);
        let (lhs, rhs) = (self.float(lhs), self.float(rhs));
        let packed = |t: &TtTensor| t.storage_format() != StorageFormat::F32;
        let made = if packed(&lhs) || packed(&rhs) {
            TtBackend::relu(TtBackend::float_add(lhs, rhs))
        } else {
            let _op = crate::report::enter("add_relu", true);
            crate::ops::float::float_add_relu(lhs, rhs)
        };
        self.register(&out, made);
    }

    pub(super) fn relu(&mut self, input: &TensorIr, out: &TensorIr) {
        count("tt_relu");
        let out = self.global(out);
        let made = TtBackend::relu(self.float(input));
        self.register(&out, made);
    }
}
