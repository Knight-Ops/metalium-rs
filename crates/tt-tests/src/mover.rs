//! A data mover for a gate that hands it records itself.

use tt_device::Window;
use tt_isa::dm::Mover;
use tt_isa::noc::Noc0;
use tt_kernels::dm::DataMover;

use crate::harness::{tile, Dev};

/// A started mover on the Tensix tile at `at`, with the image the B or the NC core runs.
pub fn start(d: &mut Dev<'_>, w: &Window, at: (u8, u8), mover: Mover) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).expect("the chip's GDDR channels");
    let t = tile(d, at.0, at.1);
    let image = match mover {
        Mover::B => tt_firmware_images::DM_B.1,
        _ => tt_firmware_images::DM_NC.1,
    };
    DataMover::start_on(d, w, t, &dram, mover, image).expect("the mover starts")
}
