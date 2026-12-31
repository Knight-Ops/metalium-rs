//! Two chips joined by both their links: the simulator's two-chip build, or cards 0 and 1.

use tt_kernels::link::Link;
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
pub use simulator::*;

#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;
#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;

/// Run `f` against the pair's mesh, a session on `tiles` of each card, in one `fork_scope`.
#[track_caller]
pub fn with_mesh(tiles: TileChoice, f: impl FnOnce(&mut Mesh<Transport<'_>>)) {
    let ran =
        fork_scope(|| {
            #[cfg(not(feature = "silicon"))]
            let mut sim = pair();
            #[cfg(not(feature = "silicon"))]
            let (sessions, links) = (sessions(sim.transports(), tiles), links());
            #[cfg(feature = "silicon")]
            let (sessions, links) = cards(tiles);
            f(&mut Mesh::new(sessions, links, tt_firmware_images::ETH_E1)
                .expect("a mesh of the pair"));
        });
    if let Err(e) = ran {
        panic!("{e}");
    }
}

/// A session on `tiles` of cards 0 and 1, and the links between them, once both are up.
#[cfg(feature = "silicon")]
fn cards(tiles: TileChoice) -> ([Session<tt_kmd::Kmd>; 2], [Link; 2]) {
    use tt_device::tlb::WindowKind;
    let mut sessions = [0u16, 1].map(|card| {
        let mut s = Session::open_card(card, tt_firmware_images::ROLES, tiles)
            .unwrap_or_else(|e| panic!("card {card}: {e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap_or_else(|e| panic!("card {card}: {e}"));
        s
    });
    let [a, b] = &mut sessions;
    let (a, b) = (a.device(), b.device());
    let windows =
        [&mut *a, &mut *b].map(|d| d.alloc_window(WindowKind::TwoMib).expect("a free window"));
    let within = std::time::Duration::from_secs(10);
    let links = crate::bench::wait_for_links(a, &windows[0], b, &windows[1], 2, within);
    (sessions, [links[0], links[1]])
}

#[cfg(not(feature = "silicon"))]
mod simulator {
    use super::*;
    use crate::topology;
    use burn_tt::tp::TpEngine;
    use burn_tt::{AttachGuard, TtDevice, TtError};
    use tt_device::{tlb::WindowKind, Device, Window};
    use tt_isa::noc::{Noc0, NocCoord};
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_ttsim::{LibTtsim, Simulator};

    /// The pair's link `i`, the first chip at `a`.
    pub fn link(i: usize) -> Link {
        links()[i]
    }

    /// The pair's two links, the first chip at `a` of each.
    pub fn links() -> [Link; 2] {
        let links = topology::links(&topology::BH_X2_CABLES);
        [links[0].2, links[1].2]
    }

    /// The two-chip build, opened in this process.
    pub fn pair() -> Simulator {
        Simulator::open_path(tt_ttsim::x2_lib_path())
            .unwrap_or_else(|e| panic!("could not open the two-chip simulator: {e}"))
    }

    /// A session on `tiles` of each of two chips, with GDDR streaming enabled.
    pub fn sessions<T: tt_device::Transport>(
        chips: impl IntoIterator<Item = T>,
        tiles: TileChoice,
    ) -> [Session<T>; 2] {
        let open = |t| {
            let dev = Device::open(t).unwrap_or_else(|e| panic!("{e}"));
            let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None))
                .expect("a session on a chip");
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .expect("GDDR streaming on the session");
            s
        };
        let sessions: Vec<_> = chips.into_iter().map(open).collect();
        sessions.try_into().ok().expect("the build has two chips")
    }

    /// The tensor-parallel engine over the pair.
    pub type Engine<'a> = TpEngine<LibTtsim<'a>>;

    /// An engine over `sim`'s pair, as [`with_engine`] says.
    fn engine(sim: &mut Simulator, tiles: usize, reserve: usize) -> Result<Engine<'_>, TtError> {
        let sessions = sessions(sim.transports(), TileChoice::Count(tiles));
        let mesh = Mesh::new(sessions, links(), tt_firmware_images::ETH_E1)
            .map_err(|e| TtError::Device(e.to_string()))?;
        TpEngine::new(
            mesh,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            reserve,
        )
    }

    /// Run `f` against a tensor-parallel engine on `tiles` Tensix units a chip, whose gather reserve
    /// grows by `reserve` tiles at least, in one `fork_scope`.
    #[track_caller]
    pub fn with_engine(tiles: usize, reserve: usize, f: impl FnOnce(&mut Engine<'_>)) {
        let ran = fork_scope(|| {
            let mut sim = pair();
            let mut engine = engine(&mut sim, tiles, reserve).expect("an engine over the pair");
            f(&mut engine);
        });
        if let Err(e) = ran {
            panic!("{e}");
        }
    }

    /// [`with_engine`]'s engine served as Burn's device 0.
    pub fn attach_tp(tiles: usize) -> AttachGuard {
        burn_tt::attach(TtDevice::new(0), move |serve| {
            let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path())
                .map_err(|e| TtError::Device(e.to_string()))?;
            serve.serve(&mut engine(&mut sim, tiles, 1024)?);
            Ok(())
        })
        .expect("device 0 is free, and the engine opens")
    }

    /// A chip of the pair without a session.
    type Dev<'a> = Device<LibTtsim<'a>>;

    /// Run `f` against both chips, each with a 2 MiB window, in one `fork_scope`.
    #[track_caller]
    pub fn in_two_chips(f: impl FnOnce(&mut Dev<'_>, &Window, &mut Dev<'_>, &Window)) {
        let ran = fork_scope(|| {
            let mut sim = pair();
            let mut chips = sim.transports().into_iter().map(|t| {
                let mut d = Device::open(t).unwrap_or_else(|e| panic!("{e}"));
                let w = d.alloc_window(WindowKind::TwoMib).expect("a free window");
                (d, w)
            });
            let (mut a, wa) = chips.next().expect("the build has two chips");
            let (mut b, wb) = chips.next().expect("the build has two chips");
            f(&mut a, &wa, &mut b, &wb);
        });
        if let Err(e) = ran {
            panic!("{e}");
        }
    }

    /// The Tensix tile at `(x, y)`.
    pub fn tensix(x: u8, y: u8) -> NocCoord<Noc0> {
        assert!(tt_isa::noc::grid::is_tensix_geometry(x, y));
        NocCoord::new(x, y).expect("a tile of the grid is a coordinate")
    }

    /// `len` bytes at `addr` of the tile `at`.
    pub fn read(d: &mut Dev<'_>, w: &Window, at: NocCoord<Noc0>, addr: u64, len: usize) -> Vec<u8> {
        let mut got = vec![0u8; len];
        d.read(w, at, addr, &mut got).expect("a checked read");
        got
    }
}
