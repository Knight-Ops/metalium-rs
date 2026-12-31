//! Host-side tilization: a strided row-major tensor to the L1 image the unpacker
//! reads, and back.
//!
//! # Where the shape comes from
//!
//! Nothing here decides what a tile looks like. [`tt_isa::tile::TileDescriptor`]
//! does, and this crate walks the logical tensor in whatever `W`/`Z`/`Y`/`X` order
//! that descriptor implies. The familiar 32x32-of-four-16x16-faces tile is one
//! descriptor among many, offered as [`Layout::tt_metal_32x32`].
//!
//! # What is in scope
//!
//! FP32, BF16 and FP16, element by element ([`tilize`], [`detilize`]), and FP32 tiles of a contiguous matrix a face
//! row at a time ([`fp32`]). BFP8, BFP4 and BFP2 are packed tile by tile as
//! the card's packer packs them ([`bfp`], its semantics measured on both cards).
//!
//! # Padding
//!
//! A tensor whose last two dimensions are not multiples of the tile's `X` and `Y`
//! extents is padded, and [`detilize`] drops the padding again. The packer can do
//! this in hardware with edge masking (`Packers/EdgeMasking.md`), which nothing
//! uses yet: the device path pads to whole tiles; this is the host-side answer.

#![forbid(unsafe_code)]

pub mod bfp;
mod convert;
pub mod fp32;
mod layout;
pub mod source;
mod view;

pub use convert::{HostDtype, LayoutError};
pub use layout::{Layout, PadValue};
pub use view::{TensorView, TensorViewMut};

/// Lay a tensor out as a grid of tile images.
///
/// The result is one contiguous buffer: `grid_tiles()` images of
/// `TileImage::total_bytes()` each, in row-major tile order.
pub fn tilize(src: &TensorView<'_>, layout: &Layout) -> Result<Vec<u8>, LayoutError> {
    layout.check_shape(src.shape(), src.dtype())?;
    src.check()?;
    let mut out = vec![0u8; layout.total_bytes()];
    let images = out.chunks_exact_mut(layout.image().total_bytes());
    for (tile, image) in images.enumerate() {
        layout.for_each_datum(tile, |datum, element| {
            let bits = element.map_or_else(|| layout.pad_bits(), |at| src.element(at));
            layout.write_datum(image, datum, bits)
        })?;
    }
    Ok(out)
}

/// The inverse of [`tilize`]: read a tiled buffer back into a strided tensor,
/// dropping padding.
pub fn detilize(
    tiled: &[u8],
    layout: &Layout,
    dst: &mut TensorViewMut<'_>,
) -> Result<(), LayoutError> {
    layout.check_shape(dst.shape(), dst.dtype())?;
    dst.check()?;
    if tiled.len() != layout.total_bytes() {
        return Err(LayoutError::BufferLength {
            expected: layout.total_bytes(),
            found: tiled.len(),
        });
    }
    let images = tiled.chunks_exact(layout.image().total_bytes());
    for (tile, image) in images.enumerate() {
        layout.for_each_datum(tile, |datum, element| {
            if let Some(at) = element {
                dst.set_element(at, layout.read_datum(image, datum)?);
            }
            Ok(())
        })?;
    }
    Ok(())
}
