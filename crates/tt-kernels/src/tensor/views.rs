//! Views of a tensor's slots: other types, rows, columns and shapes, nothing copied.

use super::error::{Result, TensorError};
use super::padding::Pad;
use super::{DramTensor, Elem};

impl DramTensor {
    /// This tensor's slots read as `elem`, a view (nothing copied, nothing freed with it), between
    /// the 32-bit integer types whose words are the same integers: a `Bool`'s canonical `0`/`1`
    /// words are the `I32` `0` and `1`, so a comparison's result is counted by the integer ops
    /// (`Session::route_pages`). Any other pair is refused.
    pub fn retyped(&self, elem: Elem) -> Result<Self> {
        if !matches!(
            (self.elem, elem),
            (Elem::Bool | Elem::I32, Elem::I32) | (Elem::Bool, Elem::Bool)
        ) {
            return Err(TensorError::Elem {
                op: format!("a {:?} tensor read as {elem:?}", self.elem),
                got: self.elem,
                wants: Elem::Bool,
            });
        }
        let v = DramTensor::over(
            self.placement.view(),
            [self.rows, self.cols],
            elem,
            self.pad.get(),
        );
        v.set_pad(self.claimed_pad());
        Ok(v)
    }

    /// Rows `[first_row, first_row + rows)` of this tensor, all columns, as a
    /// view of the same slots: nothing is copied. `first_row` must start a tile
    /// row, and the view must end at one or at this tensor's last row. Freeing
    /// the view frees nothing; the caller keeps this tensor alive meanwhile.
    pub fn rows_view(&self, first_row: usize, rows: usize) -> Result<Self> {
        let [_, ct] = self.grid();
        let end = first_row + rows;
        if first_row % 32 != 0
            || (end % 32 != 0 && end != self.rows)
            || end > self.rows
            || rows == 0
        {
            return Err(TensorError::Shape(format!(
                "rows {first_row}..{end} of {} are not whole tile rows",
                self.rows
            )));
        }
        let v = DramTensor::over(
            self.placement
                .borrowed_tiles(first_row / 32 * ct, rows.div_ceil(32) * ct),
            [rows, self.cols],
            self.elem,
            self.pad.get(),
        );
        // A view that stops at a tile row has none of the parent's padding
        // rows, only its padding columns: no better known than the parent's.
        v.set_pad(self.claimed_pad());
        Ok(v)
    }

    /// Every tile of this tensor, padding and all, in the order they are stored, as one column of tiles: `[32 tiles, 32]`,
    /// a view of the same slots. Datum `(r, c)` is the view's `(32 (r / 32 * tile_cols + c / 32) + r % 32, c % 32)`, so a
    /// row lookup in the view reads any tile's row by a number computed on the card. The tensor must be interleaved.
    /// Freeing the view frees nothing; the caller keeps this tensor alive meanwhile.
    pub fn tile_column(&self) -> Result<Self> {
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "one column of the tiles of a tensor laid by column: its tiles are named by its own grid".into(),
            ));
        }
        let [rt, ct] = self.grid();
        let tiles = rt * ct;
        // Whole tiles: the view has no padding, and what is padding here is data there.
        Ok(DramTensor::over(
            self.placement.borrowed_tiles(0, tiles),
            [tiles * 32, 32],
            self.elem,
            Pad::Zero,
        ))
    }

    /// Columns `[first_col, first_col + cols)` of a one-tile-row tensor (at most 32 rows), all
    /// rows, as a view of the same slots: a run of consecutive tiles from a first-tile offset, as
    /// [`DramTensor::rows_view`] is for rows; nothing is copied. A tensor split along `N` over
    /// several cards keeps each card's columns in its view of one whole-width tensor, which a
    /// product writes (`Session::matmul_dram_into`) and an exchange fills
    /// (`crate::mesh::Mesh::exchange_into`): the whole row is then there, with no join op
    /// (`docs/guide/multi-card.md`).
    ///
    /// `first_col` must start a tile column and the view end at one or at this tensor's last
    /// column; the tensor must be interleaved (a tensor laid by column names its tiles by its own
    /// grid). Freeing the view frees nothing; the caller keeps this tensor alive meanwhile.
    ///
    /// **Padding.** The view's tiles are this tensor's, padding rows and all, and a view is made
    /// to be written: this tensor's claim drops to [`Pad::Undefined`] (a later op that needs zero
    /// padding repairs a copy), and the view starts with the claim this tensor had. Never the
    /// reverse: nothing written through a view raises its parent's claim.
    pub fn cols_view(&self, first_col: usize, cols: usize) -> Result<Self> {
        let end = first_col + cols;
        if self.rows > 32 || self.rows == 0 {
            return Err(TensorError::Shape(format!(
                "a column view of [{}, {}]: only a tensor of one tile row has its columns' \
                 tiles consecutive",
                self.rows, self.cols
            )));
        }
        if first_col % 32 != 0
            || (end % 32 != 0 && end != self.cols)
            || end > self.cols
            || cols == 0
        {
            return Err(TensorError::Shape(format!(
                "columns {first_col}..{end} of {} are not whole tile columns",
                self.cols
            )));
        }
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a column view of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let claim = self.claimed_pad();
        let v = DramTensor::over(
            self.placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            [self.rows, cols],
            self.elem,
            claim,
        );
        v.set_pad(claim);
        self.set_pad(Pad::Undefined);
        Ok(v)
    }

    /// This interleaved tensor's tiles, in their order, as a `[rows, cols]` tensor of as many tiles
    /// (`rows` and `cols` need not be this tensor's, nor whole tiles): a view, nothing copied or
    /// owned. An element-wise op over whole tiles reads it as it would this tensor, so a
    /// tensor-parallel engine sends a chunk's `[m, n]` partial as one run of a one-row destination
    /// (`burn_tt::tp`'s cards' sum). Its claim is [`Pad::Undefined`]: its padding is wherever this
    /// tensor's ragged tiles put it.
    pub fn tiles_view(&self, rows: usize, cols: usize) -> Result<Self> {
        self.tiles_shape(rows, cols)?;
        Ok(DramTensor::over(
            self.placement.borrowed_tiles(0, self.placement.tiles),
            [rows, cols],
            self.elem,
            Pad::Undefined,
        ))
    }

    /// [`DramTensor::tiles_view`], this tensor's slots and all: a `[rows, cols]` tensor that owns
    /// what this one did.
    pub fn into_tiles(self, rows: usize, cols: usize) -> Result<Self> {
        self.tiles_shape(rows, cols)?;
        let elem = self.elem;
        let slots = self.into_placement();
        Ok(DramTensor::over(slots, [rows, cols], elem, Pad::Undefined))
    }

    fn tiles_shape(&self, rows: usize, cols: usize) -> Result<()> {
        if self.placement.by_column.is_some()
            || rows == 0
            || cols == 0
            || rows.div_ceil(32) * cols.div_ceil(32) != self.placement.tiles
        {
            return Err(TensorError::Shape(format!(
                "the {} tiles of [{}, {}] as [{rows}, {cols}] (an interleaved tensor's tiles, as \
                 many)",
                self.placement.tiles, self.rows, self.cols
            )));
        }
        Ok(())
    }

    /// `[rows, cols]` (`rows` at most 32) over this one-tile-row tensor's consecutive tiles from
    /// tile column `first_col / 32`: a column view ([`DramTensor::cols_view`]) of any width and
    /// height its tiles hold, ragged last column included. A tensor-parallel engine's gather
    /// destinations are such views of one reserved tensor a card (`burn_tt::tp`). Its claim is
    /// [`Pad::Undefined`], and its parent's drops to it, as for `cols_view`. It is a tensor of its
    /// own: what ops make of its padding says nothing of the parent's other runs, or of the next
    /// tensor to lie here.
    pub fn run_view(&self, first_col: usize, rows: usize, cols: usize) -> Result<Self> {
        let [rt, ct] = self.grid();
        if rt != 1
            || !(1..=32).contains(&rows)
            || first_col % 32 != 0
            || cols == 0
            || first_col / 32 + cols.div_ceil(32) > ct
        {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] run of tiles from column {first_col} of [{}, {}]",
                self.rows, self.cols
            )));
        }
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a run of tiles of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let v = DramTensor::over(
            self.placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32))
                .for_another(),
            [rows, cols],
            self.elem,
            Pad::Undefined,
        );
        v.set_pad(Pad::Undefined);
        self.set_pad(Pad::Undefined);
        Ok(v)
    }

    /// `[rows, cols]` (`rows` at most this tensor's) over this one-tile-row tensor's consecutive
    /// tiles from tile column `first_col / 32`, **to be read**: a prefix of a row (a padded
    /// vocabulary's logits narrowed to the real one, `[1, 201024]` to `[1, 200058]`) with nothing
    /// copied. Where [`DramTensor::run_view`] is made to be written, this one leaves its parent's
    /// claim as it is, and claims [`Pad::Undefined`] itself unless it ends where its parent does
    /// (then its parent's claim): the datums past its last column or row are its parent's real
    /// ones. Since it owns no slots, an op that needs zero padding repairs a copy of it, never its
    /// tiles (`Session::meet`), so no repair writes the parent's columns. Freeing it frees nothing;
    /// the caller keeps this tensor alive meanwhile.
    pub fn read_view(&self, first_col: usize, rows: usize, cols: usize) -> Result<Self> {
        let [rt, ct] = self.grid();
        if rt != 1
            || !(1..=self.rows).contains(&rows)
            || first_col % 32 != 0
            || cols == 0
            || first_col + cols > self.cols
        {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] read view from column {first_col} of [{}, {}]",
                self.rows, self.cols
            )));
        }
        debug_assert!(first_col / 32 + cols.div_ceil(32) <= ct);
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a read view of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let claim = match rows == self.rows && first_col + cols == self.cols {
            true => self.claimed_pad(),
            false => Pad::Undefined,
        };
        let v = DramTensor::over(
            self.placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            [rows, cols],
            self.elem,
            claim,
        );
        v.set_pad(claim);
        Ok(v)
    }

    /// This tensor's slots under a second name that owns none of them: freeing it frees nothing
    /// (an op's result written into a tensor the caller holds).
    pub(crate) fn alias(&self) -> Self {
        DramTensor::over(
            self.placement.borrowed_tiles(0, self.placement.tiles),
            [self.rows, self.cols],
            self.elem,
            self.pad.get(),
        )
    }
}
