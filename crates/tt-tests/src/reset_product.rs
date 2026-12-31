//! A product each run of which starts from a tile just reset.

use tt_device::{Device, Transport};
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::matmul::{self, HostProduct};
use tt_kernels::runtime::{RoleImages, RunError};
use tt_kernels::session::{reset_thread_state, reset_tile};

/// `product`, row-major, on `tile`, in as many runs as it takes ([`matmul::matmul_chunked`]), with
/// the tile reset, its state set and its roles loaded before each: nothing a run reads is left by the
/// one before it. What `Session::matmul`, whose roles stay resident, is held to. Leaves every core of
/// the tile in reset.
pub fn matmul_reset_per_run<T: Transport>(
    dev: &mut Device<T>,
    tile: NocCoord<Noc0>,
    images: &RoleImages<'_>,
    product: HostProduct<'_>,
    budget: u64,
) -> Result<Vec<f32>, RunError> {
    matmul::matmul_chunked(product, |chunk| {
        reset_tile(dev, tile)?;
        reset_thread_state(dev, tile, images)?;
        matmul::matmul(dev, tile, images, chunk, budget)
    })
}
