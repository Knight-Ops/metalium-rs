//! Strided views over host buffers.
//!
//! Strided rather than contiguous because that is the shape Burn hands tensors in,
//! and adapting at the boundary later would mean a copy this crate is otherwise in a
//! position to avoid.

use core::ops::Range;

use crate::convert::{HostDtype, LayoutError};

/// Where a view's elements are in its buffer.
#[derive(Copy, Clone, Debug)]
struct Axes {
    dtype: HostDtype,
    shape: [usize; 3],
    strides: [isize; 3],
    offset: usize,
}

impl Axes {
    fn contiguous(dtype: HostDtype, shape: [usize; 3]) -> Self {
        let [_, rows, cols] = shape;
        Axes {
            dtype,
            shape,
            strides: [(rows * cols) as isize, cols as isize, 1],
            offset: 0,
        }
    }

    /// Refuse axes that leave a buffer of `bytes`, which hand-built strides can do.
    fn check(&self, bytes: usize) -> Result<(), LayoutError> {
        if self.shape.contains(&0) {
            return Ok(());
        }
        // The lowest and the highest index: each axis at whichever end its sign says.
        let (mut low, mut high) = (self.offset as i128, self.offset as i128);
        for (&extent, &stride) in self.shape.iter().zip(&self.strides) {
            let reach = (extent - 1) as i128 * stride as i128;
            low += reach.min(0);
            high += reach.max(0);
        }
        let elements = bytes / self.dtype.bytes();
        let index = if low < 0 { low } else { high };
        if low < 0 || high >= elements as i128 {
            return Err(LayoutError::OutsideBuffer { index, elements });
        }
        Ok(())
    }

    /// The bytes of one element, inside a buffer [`Axes::check`] has passed.
    fn bytes_of(&self, [b, r, c]: [usize; 3]) -> Range<usize> {
        let index = self.offset as isize
            + b as isize * self.strides[0]
            + r as isize * self.strides[1]
            + c as isize * self.strides[2];
        let width = self.dtype.bytes();
        let start = index as usize * width;
        start..start + width
    }
}

/// A read-only view of a host tensor: `[batch, rows, cols]`.
///
/// Strides are in **elements**, not bytes, and may be zero (a broadcast) or
/// negative (a reversed axis). `offset` is the element index of `[0, 0, 0]`.
#[derive(Copy, Clone, Debug)]
pub struct TensorView<'a> {
    data: &'a [u8],
    axes: Axes,
}

impl<'a> TensorView<'a> {
    /// A view over a contiguous, row-major `[batch, rows, cols]` buffer.
    pub fn contiguous(data: &'a [u8], dtype: HostDtype, shape: [usize; 3]) -> Self {
        TensorView {
            data,
            axes: Axes::contiguous(dtype, shape),
        }
    }

    /// A view with explicit element strides.
    pub fn strided(
        data: &'a [u8],
        dtype: HostDtype,
        shape: [usize; 3],
        strides: [isize; 3],
        offset: usize,
    ) -> Self {
        TensorView {
            data,
            axes: Axes {
                dtype,
                shape,
                strides,
                offset,
            },
        }
    }

    pub fn shape(&self) -> [usize; 3] {
        self.axes.shape
    }

    pub fn dtype(&self) -> HostDtype {
        self.axes.dtype
    }

    /// Refuse a view that leaves its buffer: what [`TensorView::element`] relies on.
    pub(crate) fn check(&self) -> Result<(), LayoutError> {
        self.axes.check(self.data.len())
    }

    /// Raw bits of the element at `[batch, row, col]`.
    pub(crate) fn element(&self, at: [usize; 3]) -> u32 {
        match self.data[self.axes.bytes_of(at)] {
            [a, b, c, d] => u32::from_le_bytes([a, b, c, d]),
            [a, b] => u16::from_le_bytes([a, b]).into(),
            _ => unreachable!("a dtype of 2 or 4 bytes"),
        }
    }
}

/// A writable view, used as the destination of [`crate::detilize`].
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    data: &'a mut [u8],
    axes: Axes,
}

impl<'a> TensorViewMut<'a> {
    pub fn contiguous(data: &'a mut [u8], dtype: HostDtype, shape: [usize; 3]) -> Self {
        TensorViewMut {
            data,
            axes: Axes::contiguous(dtype, shape),
        }
    }

    pub fn strided(
        data: &'a mut [u8],
        dtype: HostDtype,
        shape: [usize; 3],
        strides: [isize; 3],
        offset: usize,
    ) -> Self {
        TensorViewMut {
            data,
            axes: Axes {
                dtype,
                shape,
                strides,
                offset,
            },
        }
    }

    pub fn shape(&self) -> [usize; 3] {
        self.axes.shape
    }

    pub fn dtype(&self) -> HostDtype {
        self.axes.dtype
    }

    /// Refuse a view that leaves its buffer: what [`TensorViewMut::set_element`] relies on.
    pub(crate) fn check(&self) -> Result<(), LayoutError> {
        self.axes.check(self.data.len())
    }

    pub(crate) fn set_element(&mut self, at: [usize; 3], bits: u32) {
        let slot = &mut self.data[self.axes.bytes_of(at)];
        match slot.len() {
            4 => slot.copy_from_slice(&bits.to_le_bytes()),
            _ => slot.copy_from_slice(&(bits as u16).to_le_bytes()),
        }
    }
}
