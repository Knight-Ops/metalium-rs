//! The kernels of a job over tiles it lays in L1 itself: a product and an element-wise step at any
//! slots, started from the semaphores their own plans give them.
//!
//! Every such kernel of a job plans its semaphores alike, so the kernels run one after another with
//! nothing set between them (`tensor::share_semaphore_init`).

use tt_isa::tile::L1Format;

use crate::code::Code;
use crate::matmul::{self, Arithmetic, KernelForm, OutputTile, Staging};
use crate::memo::Keep;
use crate::sfpu::kernel::{plan_layout, roles_code, Layout, Operands, SfpuSemaphores};
use crate::sfpu::ops::Broadcast;
use crate::sfpu::Scope;
use crate::sfpu::SfpuOp;
use crate::tensor::Step;

/// Why a kernel cannot be made: the caller's error says of which op.
pub(crate) type Refused = String;

/// The product whose tiles are `outputs`, `tiles` its rows, inner tiles and columns.
pub(crate) fn product(
    keep: &Keep,
    outputs: &[OutputTile],
    tiles: [usize; 3],
    how: Arithmetic,
    form: KernelForm,
) -> Result<Step, Refused> {
    let layout =
        matmul::plan_layout_in(tiles, L1Format::Fp32, Staging::Slots).map_err(|e| e.to_string())?;
    // With no `MOP` allowed the roles are whole in their words.
    let formats = how.route.src_formats();
    let (roles, _) =
        matmul::matmul_kernel_with(outputs, layout.sems, formats, how.fidelity, false, form);
    Ok(Step::kernel(keep.plain(roles), layout.init, None))
}

/// Which slot of an element-wise step's `B` each of its tiles takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TakesB {
    /// Tile `n` slot `n`.
    Each,
    /// Every tile the one slot there is.
    One,
    /// Every run of so many tiles one slot of its own: a column an item.
    OneARun(usize),
    /// Every run of so many tiles the same slots in turn: a row that all items read.
    SameRun(usize),
}

impl TakesB {
    /// `B` as `bcast` has it: a column is one tile.
    pub(crate) fn of(bcast: Broadcast) -> Self {
        match bcast {
            Broadcast::Col => TakesB::One,
            _ => TakesB::Each,
        }
    }
}

/// An element-wise step: what it computes of a tile, over which tiles.
pub(crate) struct Elementwise {
    pub(crate) operands: Operands,
    pub(crate) code: Code,
    pub(crate) tiles: usize,
    /// Their first slots.
    pub(crate) a: u64,
    pub(crate) b: Option<u64>,
    pub(crate) c: Option<u64>,
    pub(crate) out: u64,
    pub(crate) takes_b: TakesB,
}

impl Elementwise {
    /// Its kernel, on semaphores of its own plan or on `sems`, whose starting values the caller sets.
    pub(crate) fn step(self, keep: &Keep, sems: Option<SfpuSemaphores>) -> Result<Step, Refused> {
        let planned = plan_layout(self.tiles, self.operands).map_err(|e| e.to_string())?;
        let (b_once, b_per) = match self.takes_b {
            TakesB::Each => (false, None),
            TakesB::One => (true, None),
            TakesB::OneARun(tiles) => (true, Some(tiles)),
            TakesB::SameRun(tiles) => (false, Some(tiles)),
        };
        let layout = Layout {
            tiles: self.tiles,
            a_at: self.a,
            b_at: self.b,
            b_once,
            b_per,
            c_at: self.c,
            out_at: self.out,
            sems: sems.unwrap_or(planned.sems),
            init: planned.init,
        };
        let programs = keep.programs(roles_code(&layout, self.operands, &self.code));
        Ok(Step::kernel(programs, layout.init, None))
    }
}

/// The program of `kind` computing `scope` of a tile, and the operands it takes.
pub(crate) fn code_of(
    kind: SfpuOp,
    scalars: [f32; 2],
    bcast: Broadcast,
    scope: Scope,
) -> Result<(Operands, Code), Refused> {
    crate::sfpu::ops::code_over(kind, scalars, bcast, scope)
        .ok_or_else(|| format!("no program for kind {kind:#x}"))
}

/// `out = a (kind) b` over `tiles` whole tiles, `b` one column tile for all where `bcast` is a column's.
pub(crate) fn binary(
    keep: &Keep,
    kind: SfpuOp,
    bcast: Broadcast,
    tiles: usize,
    [a, b, out]: [u64; 3],
) -> Result<Step, Refused> {
    let (operands, code) = code_of(kind, [0.0; 2], bcast, Scope::TILE)?;
    let step = Elementwise {
        operands,
        code,
        tiles,
        a,
        b: Some(b),
        c: None,
        out,
        takes_b: TakesB::of(bcast),
    };
    step.step(keep, None)
}
