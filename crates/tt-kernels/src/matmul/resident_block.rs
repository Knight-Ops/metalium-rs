//! One block of a product whose `A` a fused op already holds in L1.

use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::frontend::mop::MopConfig;
use tt_isa::isa::Instruction;

use super::{Fidelity, KernelForm, MatmulSemaphores, OutputTile, PackLayout, SrcRoute};
use crate::code::Programs;
use crate::memo::KeptPrograms;

/// One block `[1, kt, cols]` of a product: `A` resident at `a_at`, `B` in `b_at`, the FP32 result
/// packed to `out_at` as `pack` says.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResidentBlock {
    pub(crate) kt: usize,
    pub(crate) cols: usize,
    pub(crate) a_at: u64,
    pub(crate) b_at: u64,
    pub(crate) out_at: u64,
    pub(crate) route: SrcRoute,
    pub(crate) fidelity: Fidelity,
    /// `B`'s tiles lie column by column, not row by row.
    pub(crate) b_by_column: bool,
    pub(crate) pack: PackLayout,
    pub(crate) sems: MatmulSemaphores,
}

/// A block's programs and their `MOP` configurations.
pub(crate) type BlockKernel = (Programs, [Option<MopConfig>; 3]);

impl ResidentBlock {
    pub(crate) fn kernel(self) -> BlockKernel {
        static KEPT: KeptPrograms<ResidentBlock, BlockKernel> =
            KeptPrograms::new("resident block programs");
        KEPT.get_or_build(self, (), |keep, block, ()| {
            let (roles, mop) = block.roles();
            (keep.plain(roles), mop)
        })
    }

    /// Whether the program cache takes the block's programs.
    pub(crate) fn admitted(self) -> bool {
        let (programs, _) = self.kernel();
        let admitted = |p: &Vec<_>| p.is_empty() || crate::program_cache::admitted(p.len());
        programs.roles().iter().all(admitted)
    }

    fn roles(&self) -> ([Vec<Instruction>; 3], [Option<MopConfig>; 3]) {
        let &ResidentBlock { kt, cols, .. } = self;
        let slots = self.route.slots();
        let outputs: Vec<OutputTile> = (0..cols)
            .map(|j| OutputTile {
                pairs: (0..kt)
                    .map(|kk| {
                        let b_idx = if self.b_by_column {
                            j * kt + kk
                        } else {
                            kk * cols + j
                        };
                        let a = self.a_at + kk as u64 * slots.a;
                        (a, self.b_at + b_idx as u64 * slots.b)
                    })
                    .collect(),
                out: self.out_at + j as u64 * TILE_SLOT + TILE_DATA,
            })
            .collect();
        super::matmul_kernel_as(
            &outputs,
            self.sems,
            self.route.src_formats(),
            self.fidelity,
            false,
            KernelForm::PLAIN,
            self.pack,
        )
    }
}
