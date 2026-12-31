//! How a product is computed, and what its kernels make of the slots.

use super::{Fidelity, LiveRows, Out, SrcRoute};

/// How a product's arithmetic runs on the Matrix Unit: the way its operands reach `Src`, and the
/// fidelity phases each pair of tiles takes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Arithmetic {
    pub route: SrcRoute,
    pub fidelity: Fidelity,
}

impl Arithmetic {
    /// All four phases asked for become the ones that take in every mantissa bit of the route's
    /// formats ([`SrcRoute::full_precision`], `Session::set_derived_fidelity`).
    pub(crate) fn derived(self) -> Self {
        match self.fidelity {
            Fidelity::HiFi4 => Arithmetic {
                fidelity: self.route.full_precision(),
                ..self
            },
            _ => self,
        }
    }
}

impl From<(SrcRoute, Fidelity)> for Arithmetic {
    fn from((route, fidelity): (SrcRoute, Fidelity)) -> Self {
        Arithmetic { route, fidelity }
    }
}

/// What a product's kernel makes of its operands' slots, beside their arithmetic.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelForm {
    /// Each `B` tile is the transpose of the tile in its slot, the unpacker's
    /// (`record::GatherFlags::B_UNPACK_TRANSPOSE`).
    pub b_transposed: bool,
    /// The rows of each output tile that are computed.
    pub live: LiveRows,
    /// What the pack writes.
    pub out: Out,
}

impl KernelForm {
    /// `B` as it lies, every row, FP32.
    pub const PLAIN: KernelForm = KernelForm {
        b_transposed: false,
        live: LiveRows::All,
        out: Out::Fp32,
    };
}
