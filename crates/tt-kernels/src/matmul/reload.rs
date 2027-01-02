//! How an unpack role loads prior partials to `Dst` between products that it unpacks to `Src`.

use crate::datapath::{clear_unpacker0_adcs, config_program, thread_entry};
use crate::l1::{Placed, Requirements};
use tt_isa::backend::{Before, ConfigWords, Gpr};
use tt_isa::cfg::generated::{thcon, thread};
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};

/// The handshake of a reload: the math role has `cleared` the rows of `Dst` it goes to, and the unpack
/// role has `loaded` them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ReloadSemaphores {
    pub(crate) cleared: Semaphore,
    pub(crate) loaded: Semaphore,
}

impl ReloadSemaphores {
    const CLEARED: &str = "matmul cleared";
    const LOADED: &str = "matmul loaded";

    pub(crate) fn declare(req: &mut Requirements) {
        req.semaphore(Self::CLEARED, 0, 0..1);
        req.semaphore(Self::LOADED, 0, 0..1);
    }

    /// The semaphores that a plan gave what [`Self::declare`] asked for.
    pub(crate) fn placed(l1: &Placed) -> Self {
        ReloadSemaphores {
            cleared: l1.semaphore(Self::CLEARED),
            loaded: l1.semaphore(Self::LOADED),
        }
    }
}

/// Unpacker 0 turned from `SrcA` to `Dst` and back, by the words that differ alone ([`reload_switch`]):
/// a whole reload is the first, a tile's unpack for each prior, and the second.
pub(crate) struct PriorLoad {
    to_dst: Vec<Instruction>,
    to_src: Vec<Instruction>,
}

impl PriorLoad {
    /// Between products of `Src` configuration `words` and unpacker ranges `adc`, for FP32 priors, one of
    /// them at `prior`.
    pub(crate) fn new(words: &ConfigWords, adc: &[Instruction], prior: u32) -> Self {
        let (to_dst, to_src) = reload_switch(words, prior);
        let turned = |to_src: bool, words: &ConfigWords| {
            let mut p = vec![src_set_ovrd(to_src)];
            p.extend(clear_unpacker0_adcs());
            p.extend(config_program(words));
            p
        };
        let mut back = turned(true, &to_src);
        back.extend(adc);
        PriorLoad {
            to_dst: turned(false, &to_dst),
            to_src: back,
        }
    }

    /// The next tiles from GPR `prior`, which is `slot`'s before the first of them, to `Dst` from each
    /// of `rows` on: once the math role has cleared the rows, and never under its `MVMUL`s
    /// (`silicon-operating-notes.md`).
    ///
    /// Taking `cleared` is also what drains the unpackers before `to_dst` changes their format: the math
    /// role must post it behind its last `MVMUL`, which has consumed the last tile unpacked. Posted
    /// sooner, the unpack to `Dst` would overtake one to `SrcA` and datums would be lost.
    pub(crate) fn tiles(
        &self,
        [prior, slot]: [Gpr; 2],
        rows: impl IntoIterator<Item = u32>,
        sems: ReloadSemaphores,
    ) -> Vec<Instruction> {
        let mut p = sync::take(sems.cleared, Before::UNPACKER).to_vec();
        p.extend(&self.to_dst);
        for row in rows {
            let datums = crate::datapath::TILE_DATUMS;
            p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                prior,
                Some(slot),
                datums,
                row,
            ));
        }
        p.extend(sync::post_after(Unit::Unpacker0, sems.loaded));
        p.extend(&self.to_src);
        p
    }
}

/// The handshake of [`PriorLoad::tiles`] without its tiles
/// (`probe_skip_reload`).
pub(super) fn no_tiles(sems: ReloadSemaphores) -> Vec<Instruction> {
    let mut p = sync::take(sems.cleared, Before::UNPACKER).to_vec();
    p.extend(sync::post_after(Unit::Unpacker0, sems.loaded));
    p
}

/// The `Config` words a reload changes and changes back, as two minimal programs' words: `to_dst`,
/// [`datapath::tile_unpack_config`]'s words for a prior at `prior` that the `Src` path's `words`
/// do not already hold; `to_src`, `words`' own values of every word the reload touched (those,
/// unpacker 0's base and its `Dst` context address) where they differ. Every other word keeps the
/// `Src` path's value throughout, so the unpacker sees what a whole rewrite each way gave it, at a
/// fraction of the words.
///
/// [`datapath::tile_unpack_config`]: crate::datapath::tile_unpack_config
fn reload_switch(words: &ConfigWords, prior: u32) -> (ConfigWords, ConfigWords) {
    let mut prior_words = ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut prior_words, prior);
    let value = |w: &ConfigWords, a: u16| w.words().iter().find(|&&(x, _)| x == a).map(|&(_, v)| v);
    let mut to_dst = ConfigWords::new();
    for &(a, v) in prior_words.words() {
        if value(words, a) != Some(v) {
            to_dst.seed(a, v).expect("as many words as the prior's");
        }
    }
    // Written past `to_dst` by each tile's reload (`datapath::unpack_datums_to_dst_gpr`).
    let rewritten = [
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
        thcon::THCON_SEC0_REG5_Dest_cntx0_address.addr32(),
    ];
    let mut to_src = ConfigWords::new();
    for &(a, v) in words.words() {
        let prior_v = value(&prior_words, a);
        if rewritten.contains(&a) || prior_v.is_some_and(|p| p != v) {
            to_src.seed(a, v).expect("as many words as the Src path's");
        }
    }
    (to_dst, to_src)
}

/// The one `ThreadConfig` entry the `Src` path and the `Dst` path set differently
/// ([`datapath::src_thread_config`], [`datapath::thread_config`]): `SRCA_SET_SetOvrdWithAddr`, set
/// for `Src` and clear for `UnpackToDst`.
///
/// [`datapath::src_thread_config`]: crate::datapath::src_thread_config
/// [`datapath::thread_config`]: crate::datapath::thread_config
fn src_set_ovrd(on: bool) -> Instruction {
    thread_entry(thread::SRCA_SET_SetOvrdWithAddr, u16::from(on))
}
