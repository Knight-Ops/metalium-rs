//! The three roles of a kernel whose arithmetic is the SFPU's, written a handover at a time: the
//! unpack role puts tiles in `Dst`, the math role computes there, the pack role takes the results
//! out, each once the one before has posted. What a kernel puts in which GPR and row is its own.
//!
//! For kernels that hold a tile in `Dst` over the others, or make more than one tile of one: a plain
//! element-wise step is [`crate::sfpu::kernel::roles`]'.

use tt_isa::backend::{self, set_gpr, Before};
use tt_isa::dm::TILE_DATA;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};
use tt_isa::tile::L1Format;

use crate::code::{Code, Loop, LoopedRoles};
use crate::datapath::{self, pack_dest_units, state_id, tile_base_units, TILE_DATUMS};
use crate::sfpu::kernel::SfpuSemaphores;

/// One role's words so far, and the loops among them.
#[derive(Default)]
pub(crate) struct Role {
    ins: Vec<Instruction>,
    loops: Vec<Loop>,
}

impl Role {
    pub(crate) fn extend(&mut self, ins: impl IntoIterator<Item = Instruction>) {
        self.ins.extend(ins);
    }

    pub(crate) fn code(&mut self, code: &Code) {
        let shift = self.ins.len() as u32;
        self.ins.extend_from_slice(&code.ins);
        self.loops.extend(code.loops.iter().map(|l| Loop {
            start: l.start + shift,
            ..*l
        }));
    }

    pub(crate) fn set(&mut self, gpr: u32, v: u32) {
        self.extend(set_gpr(gpr, v).unwrap());
    }

    /// `gpr` to the slot at `at`, for [`Self::unpack`] with no step.
    pub(crate) fn read_at(&mut self, gpr: u32, at: u64) {
        self.set(gpr, tile_base_units(at));
    }

    /// `gpr` a step of `stride` before the slot at `at`: an unpack steps before it reads.
    pub(crate) fn read_from(&mut self, gpr: u32, at: u64, stride: u32) {
        self.set(gpr, before(tile_base_units(at), stride));
    }

    /// `gpr` a step of `stride` before the slot at `at`: a pack steps before it writes.
    pub(crate) fn write_from(&mut self, gpr: u32, at: u64, stride: u32) {
        self.set(gpr, before(pack_dest_units(at + TILE_DATA), stride));
    }

    /// The F32 tile at `gpr`, stepped first by the GPR `step`, into `Dst` from `row`.
    pub(crate) fn unpack(&mut self, gpr: u32, step: Option<u32>, row: u32) {
        self.extend(datapath::unpack_datums_to_dst_gpr(
            gpr,
            step,
            TILE_DATUMS,
            row,
        ));
    }

    /// The F32 tile in the slot at `at`, by way of `gpr`, into `Dst` from `row`.
    pub(crate) fn unpack_tile(&mut self, gpr: u32, at: u64, row: u32) {
        self.read_at(gpr, at);
        self.unpack(gpr, None, row);
    }

    /// `Dst`'s tile at `row` to `gpr`, stepped first by the GPR `step`.
    pub(crate) fn pack(&mut self, gpr: u32, step: Option<u32>, row: u32, format: L1Format) {
        self.extend(datapath::pack_tile_from_dst_gpr_as(gpr, step, row, format));
    }

    /// `Dst`'s tile at `row` to the slot at `at`, by way of `gpr`, in F32.
    pub(crate) fn pack_tile(&mut self, gpr: u32, at: u64, row: u32) {
        self.set(gpr, pack_dest_units(at + TILE_DATA));
        self.pack(gpr, None, row, L1Format::Fp32);
    }

    /// `body` between taking `after` and posting `done`, `times` over as a loop of the role runner
    /// (`Some(0)`: not at all), or once as it stands (`None`).
    fn handover(
        &mut self,
        times: Option<usize>,
        (after, before): (Semaphore, Before),
        (unit, done): (Unit, Semaphore),
        body: impl FnOnce(&mut Role),
    ) {
        if times == Some(0) {
            return;
        }
        let (start, outer) = (self.ins.len() as u32, self.loops.len());
        self.extend(sync::take(after, before));
        body(self);
        self.extend(sync::post_after(unit, done));
        if let Some(count) = times {
            // Before the loops inside it.
            let whole = Loop {
                start,
                len: self.ins.len() as u32 - start,
                count: count as u32,
            };
            self.loops.insert(outer, whole);
        }
    }
}

fn before(units: u32, stride: u32) -> u32 {
    units.checked_sub(stride).expect("slot below arena")
}

/// The roles so far of a kernel that unpacks F32 tiles.
pub(crate) struct SfpuRoles {
    pub(crate) unpack: Role,
    pub(crate) math: Role,
    pub(crate) pack: Role,
    sems: SfpuSemaphores,
}

impl SfpuRoles {
    /// The roles' preludes, the unpacker configured on the slot at `from`.
    pub(crate) fn new(from: u64, sems: SfpuSemaphores) -> Self {
        let mut words = backend::ConfigWords::new();
        datapath::tile_unpack_config(&mut words, from);
        let mut unpack = Role::default();
        unpack.extend(datapath::thread_config());
        unpack.extend(datapath::clear_unpacker0_adcs());
        unpack.extend(datapath::config_program(&words));
        let (mut math, mut pack) = (Role::default(), Role::default());
        math.extend([state_id()]);
        pack.extend([state_id()]);
        SfpuRoles {
            unpack,
            math,
            pack,
            sems,
        }
    }

    /// Unpacks into a free `Dst`, `times` over ([`Role::handover`]).
    pub(crate) fn unpacks(&mut self, times: Option<usize>, body: impl FnOnce(&mut Role)) {
        let (free, unpacked) = (self.sems.free, self.sems.unpacked);
        let after = (free, Before::UNPACKER);
        (self.unpack).handover(times, after, (Unit::Unpacker0, unpacked), body);
    }

    /// Computes on what was unpacked, for the pack role, `times` over.
    pub(crate) fn computes(&mut self, times: Option<usize>, body: impl FnOnce(&mut Role)) {
        let SfpuSemaphores {
            unpacked, computed, ..
        } = self.sems;
        self.computes_between([unpacked, computed], times, body);
    }

    /// Computes once `after` is posted, then posts `done`, `times` over.
    pub(crate) fn computes_between(
        &mut self,
        [after, done]: [Semaphore; 2],
        times: Option<usize>,
        body: impl FnOnce(&mut Role),
    ) {
        (self.math).handover(times, (after, Before::SFPU), (Unit::Sfpu, done), body);
    }

    /// Packs what was computed and frees `Dst`, `times` over.
    pub(crate) fn packs(&mut self, times: Option<usize>, body: impl FnOnce(&mut Role)) {
        let (computed, free) = (self.sems.computed, self.sems.free);
        let after = (computed, Before::PACKER);
        (self.pack).handover(times, after, (Unit::Packer, free), body);
    }

    /// The three roles, their unpacker and packer run dry at the end; an error names the kernel `what`.
    pub(crate) fn finish(mut self, what: &str) -> Result<LoopedRoles, String> {
        let unpacked = backend::wait_for_unpacker0(Before::EVERYTHING).unwrap();
        let packed = backend::wait_for_packer(Before::EVERYTHING).unwrap();
        self.unpack.extend([unpacked]);
        self.pack.extend([packed]);
        let roles = [self.unpack, self.math, self.pack];
        for (t, role) in roles.iter().enumerate() {
            crate::code::check(&role.loops, role.ins.len() as u32)
                .map_err(|e| format!("{what} role {t}: {e}"))?;
        }
        let [u, m, p] = roles;
        Ok(([u.ins, m.ins, p.ins], [u.loops, m.loops, p.loops]))
    }
}
