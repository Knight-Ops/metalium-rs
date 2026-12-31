//! How a logical `[batch, rows, cols]` tensor maps onto a grid of tile images.

use tt_isa::tile::{L1Format, TileDescriptor, TileImage};

use crate::convert::{self, HostDtype, LayoutError};

/// Rows, and columns, of [`Layout::tt_metal_32x32`]'s tile.
pub(crate) const TILE_SIDE: usize = 32;
/// Rows, and columns, of one of its four faces.
pub(crate) const FACE_SIDE: usize = 16;
/// Its datums.
pub(crate) const TILE_DATUMS: usize = TILE_SIDE * TILE_SIDE;

/// Which of [`Layout::tt_metal_32x32`]'s 64 face rows of 16 datums, in the order an image holds them, is row `row` of
/// the tile in its left (`across` 0) or right (1) half: faces top left, top right, bottom left, bottom right, each
/// row-major. What the paths that move whole face rows ([`crate::fp32`], [`crate::bfp`]) know of the order that
/// [`Layout::logical_coord`] gives datum by datum.
#[inline(always)]
pub(crate) const fn face_row(row: usize, across: usize) -> usize {
    FACE_SIDE * (2 * (row / FACE_SIDE) + across) + row % FACE_SIDE
}

/// What fills the elements a padded tile has but the tensor does not.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PadValue {
    /// All-zero bits, which is `+0.0` in every format here.
    ///
    /// Named rather than assumed: zero is right for accumulation and wrong for a
    /// min-reduction, and the caller is the only one who knows which this is.
    Zero,
}

/// A tensor-to-tiles mapping.
///
/// Holds the descriptor, the face arrangement within a tile, and the grid extent, so
/// none of it is recomputed per element.
#[derive(Copy, Clone, Debug)]
pub struct Layout {
    image: TileImage,
    format: L1Format,
    dtype: HostDtype,
    batch: usize,
    rows: usize,
    cols: usize,
    faces_down: usize,
    faces_across: usize,
    tile_rows: usize,
    tile_cols: usize,
    pad: PadValue,
}

impl Layout {
    /// Build a layout from an explicit descriptor and face arrangement.
    ///
    /// # The face convention
    ///
    /// A tile's `ZDim` faces are laid out `faces_down` by `faces_across`, walked in
    /// row-major order, each face `YDim` rows by `XDim` columns. **Nothing in the
    /// ISA documentation mandates this**: the address generator only says datums run
    /// `W`, `Z`, `Y`, `X` with `X` fastest (`UNPACR_Regular.md`), and which
    /// two-dimensional patch a `Z` plane corresponds to is software's choice. It is
    /// a parameter here rather than a constant; [`Layout::tt_metal_32x32`] is the one the
    /// kernels' unpackers are programmed for.
    pub fn new(
        descriptor: TileDescriptor,
        format: L1Format,
        dtype: HostDtype,
        shape: [usize; 3],
        faces_down: usize,
        faces_across: usize,
        pad: PadValue,
    ) -> Result<Self, LayoutError> {
        if !convert::is_supported(format) {
            return Err(LayoutError::UnsupportedFormat { format });
        }
        if descriptor.w_dim() != 1 {
            return Err(LayoutError::UnsupportedDescriptor {
                why: "WDim > 1 packs several matrices into one tile; not used yet",
            });
        }
        if faces_down == 0 || faces_across == 0 {
            return Err(LayoutError::UnsupportedDescriptor {
                why: "a tile must have at least one face in each direction",
            });
        }
        if descriptor.z_dim() as usize != faces_down * faces_across {
            return Err(LayoutError::FaceGridMismatch {
                z_dim: descriptor.z_dim(),
                faces_down,
                faces_across,
            });
        }
        if !descriptor.reserved_bits_are_zero() {
            return Err(LayoutError::UnsupportedDescriptor {
                why: "the descriptor has bits set in a reserved run",
            });
        }

        let image =
            TileImage::new(descriptor, format).map_err(|_| LayoutError::UnsupportedDescriptor {
                why: "the descriptor does not describe a reachable tile",
            })?;

        let [batch, rows, cols] = shape;
        let tile_height = descriptor.y_dim() as usize * faces_down;
        let tile_width = descriptor.x_dim() as usize * faces_across;

        Ok(Layout {
            image,
            format,
            dtype,
            batch,
            rows,
            cols,
            faces_down,
            faces_across,
            tile_rows: rows.div_ceil(tile_height),
            tile_cols: cols.div_ceil(tile_width),
            pad,
        })
    }

    /// The conventional 32x32 tile: four 16x16 faces in a 2x2 arrangement.
    ///
    /// This is the tt-metal shape. We have no C++ dependency that forces it, and the
    /// binding constraint is what the unpacker expects, so treat it as a default
    /// rather than a requirement -- see [`Layout::new`] on the face convention.
    pub fn tt_metal_32x32(
        format: L1Format,
        dtype: HostDtype,
        shape: [usize; 3],
    ) -> Result<Self, LayoutError> {
        let descriptor = TileDescriptor::zeroed()
            .with_x_dim(16)
            .with_y_dim(16)
            .with_z_dim(4)
            .with_is_uncompressed(true);
        Layout::new(descriptor, format, dtype, shape, 2, 2, PadValue::Zero)
    }

    pub fn image(&self) -> TileImage {
        self.image
    }

    pub fn dtype(&self) -> HostDtype {
        self.dtype
    }

    pub fn format(&self) -> L1Format {
        self.format
    }

    /// Logical elements one tile covers, as `(rows, columns)`.
    pub fn tile_extent(&self) -> (usize, usize) {
        (
            self.image.descriptor().y_dim() as usize * self.faces_down,
            self.image.descriptor().x_dim() as usize * self.faces_across,
        )
    }

    /// Tiles covering one `[rows, cols]` matrix.
    pub fn tiles_per_matrix(&self) -> usize {
        self.tile_rows * self.tile_cols
    }

    /// Tiles in the whole buffer, batch included.
    pub fn grid_tiles(&self) -> usize {
        self.tiles_per_matrix() * self.batch
    }

    /// Size of the whole tiled buffer.
    pub fn total_bytes(&self) -> usize {
        self.grid_tiles() * self.image.total_bytes()
    }

    /// Which tile of its matrix this flat tile index is, as `(row, column)`.
    pub fn tile_coord(&self, tile: usize) -> (usize, usize) {
        let within = tile % self.tiles_per_matrix();
        (within / self.tile_cols, within % self.tile_cols)
    }

    /// The logical `(row, column)` a datum coordinate names.
    ///
    /// Padding lands outside the tensor, which [`Layout::in_bounds`] detects.
    pub fn logical_coord(
        &self,
        tile_row: usize,
        tile_col: usize,
        _w: u32,
        z: u32,
        y: u32,
        x: u32,
    ) -> (usize, usize) {
        let d = self.image.descriptor();
        let face_row = z as usize / self.faces_across;
        let face_col = z as usize % self.faces_across;
        let (tile_height, tile_width) = self.tile_extent();
        (
            tile_row * tile_height + face_row * d.y_dim() as usize + y as usize,
            tile_col * tile_width + face_col * d.x_dim() as usize + x as usize,
        )
    }

    pub fn in_bounds(&self, row: usize, col: usize) -> bool {
        row < self.rows && col < self.cols
    }

    /// The bits of a padding datum.
    pub(crate) fn pad_bits(&self) -> u32 {
        match self.pad {
            PadValue::Zero => 0,
        }
    }

    /// Give `f` each datum of tile `tile`: its index in the image, and the `[batch, row, col]` of the
    /// element it holds, `None` where it is padding.
    pub(crate) fn for_each_datum(
        &self,
        tile: usize,
        mut f: impl FnMut(usize, Option<[usize; 3]>) -> Result<(), LayoutError>,
    ) -> Result<(), LayoutError> {
        let d = self.image.descriptor();
        let (tile_row, tile_col) = self.tile_coord(tile);
        let batch = tile / self.tiles_per_matrix();
        for z in 0..d.z_dim() {
            for y in 0..d.y_dim() {
                for x in 0..d.x_dim() {
                    let (row, col) = self.logical_coord(tile_row, tile_col, 0, z, y, x);
                    let element = self.in_bounds(row, col).then_some([batch, row, col]);
                    f(self.image.datum_index(0, z, y, x), element)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn check_shape(
        &self,
        shape: [usize; 3],
        dtype: HostDtype,
    ) -> Result<(), LayoutError> {
        let expected = [self.batch, self.rows, self.cols];
        if shape != expected {
            return Err(LayoutError::ShapeMismatch {
                expected,
                found: shape,
            });
        }
        if dtype != self.dtype {
            return Err(LayoutError::DtypeMismatch {
                expected: self.dtype,
                found: dtype,
            });
        }
        Ok(())
    }

    /// Place one datum, converting from the host element type.
    pub(crate) fn write_datum(
        &self,
        out: &mut [u8],
        index: usize,
        host_bits: u32,
    ) -> Result<(), LayoutError> {
        let datum = convert::convert(self.dtype.identical_l1_format(), host_bits, self.format)?;
        let bytes = self.format.datum_bits() as usize / 8;
        let at = self.image.datum_bit_offset(index) / 8;
        out[at..at + bytes].copy_from_slice(&datum.to_le_bytes()[..bytes]);
        Ok(())
    }

    /// Read one datum back, converting to the host element type.
    pub(crate) fn read_datum(&self, tiled: &[u8], index: usize) -> Result<u32, LayoutError> {
        let bytes = self.format.datum_bits() as usize / 8;
        let at = self.image.datum_bit_offset(index) / 8;
        let mut raw = [0u8; 4];
        raw[..bytes].copy_from_slice(&tiled[at..at + bytes]);
        let datum = u32::from_le_bytes(raw);
        convert::convert(self.format, datum, self.dtype.identical_l1_format())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`face_row`] is the order the descriptor's walk gives.
    #[test]
    fn a_face_row_is_where_the_walk_puts_it() {
        let shape = [1, TILE_SIDE, TILE_SIDE];
        let layout = Layout::tt_metal_32x32(L1Format::Fp32, HostDtype::F32, shape).unwrap();
        layout
            .for_each_datum(0, |datum, element| {
                let [_, row, col] = element.expect("a whole tile");
                let at = face_row(row, col / FACE_SIDE) * FACE_SIDE + col % FACE_SIDE;
                assert_eq!(at, datum, "({row}, {col})");
                Ok(())
            })
            .unwrap();
    }
}
