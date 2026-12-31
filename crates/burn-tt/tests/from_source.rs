//! `burn_tt::storage::from_source` says what a device refuses as an error, not a panic: a load can
//! then name the weight and end. Needs no hardware.
use std::sync::Arc;

use burn_autodiff::Autodiff;
use burn_tt::engine::{EngineInfo, StagedOps};
use burn_tt::storage::{from_source, Rows, StorageBackend, StorageFormat};
use burn_tt::{attach, TtBackend, TtDevice, TtError};
use tt_kernels::shard::FabricExecution;

/// Several cards that compute as one, as far as `from_source` asks.
struct Mesh;

impl EngineInfo for Mesh {
    fn supports_dram(&self) -> bool {
        true
    }
    fn mesh_execution(&mut self) -> Option<FabricExecution> {
        Some(FabricExecution::default())
    }
}
impl StagedOps for Mesh {
    fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
        Err(TtError::Device("not used".into()))
    }
}
burn_tt::engine_defaults!(Mesh:
    BufferOps, EltwiseOps, PlacementOps, MatmulOps, AttentionOps, CacheOps, RowOps, RowWriteOps,
    ReduceOps, TopKOps, MoeOps, RoundedOps, CaptureOps, ReplayOps, StateOps, ProfileOps, ProbeOps
);

fn refusal<B: StorageBackend<Device = TtDevice>>(
    format: StorageFormat,
    device: &TtDevice,
) -> TtError {
    let source = Arc::new(Rows::new(vec![1.0; 64 * 96], [64, 96]));
    from_source::<B>(source, format, device).unwrap_err()
}

#[test]
fn a_mesh_refuses_a_stored_matrix_by_shape_format_and_reason() {
    let device = TtDevice::new(330);
    let _attached = attach(device, |serve| {
        serve.serve(&mut Mesh);
        Ok(())
    })
    .unwrap();
    for format in [StorageFormat::Bfp8, StorageFormat::Bf16, StorageFormat::F32] {
        let error = refusal::<TtBackend>(format, &device);
        assert_eq!(refusal::<Autodiff<TtBackend>>(format, &device), error);
        let TtError::Unsupported { what } = error else {
            panic!("{format:?}: {error}");
        };
        for part in ["[64, 96]", &format!("{format:?}"), "on a mesh"] {
            assert!(what.contains(part), "{what}");
        }
    }
}

#[test]
fn a_device_that_cannot_be_attached_is_an_error_too() {
    let cause = TtError::Device("no such card here".into());
    let failed = cause.clone();
    burn_tt::set_default_engine(move |_, _| Err(failed.clone()));
    let device = TtDevice::new(331);
    assert_eq!(refusal::<TtBackend>(StorageFormat::Bfp8, &device), cause);
}
