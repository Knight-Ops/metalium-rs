//! A structural experiment, not a shipped path (`docs/plans/per-run-overhead.md` §12.4): a chain of
//! dependent one-row products `x_{i+1} = x_i . W_i` (`x` a BF16 row, `W` BFP8, the performance
//! contract's formats and fidelity) run as **one persistent packet a unit** (`tt_kernels::persistent`),
//! against today's trace of the same products (`Session::matmul_dram_as`, BF16 results).
//!
//! Unit `u` owns output column tile `u` of every hop. Each hop is one batch of the unit's single
//! `PAIR` (one `LAUNCH`): B gathers the hop's weight slice (or finds it in L1), waits on a credit
//! word that says every row of `x_i` has landed, the roles compute the column tile (`K` whole in
//! `Dst`, ascending, as the decode product's), and NC hands the row on, by one of three designs
//! ([`Handoff`]): design 1 multicasts the row's two face rows into every other unit's next packed
//! row and credits a coordinator, which releases the next hop with a one-word multicast; design 2
//! (gather to root) writes the row into the coordinator's next packed row and credits it, and the
//! coordinator multicasts the whole row ahead of the release word; design 2b gathers each grid
//! row's rows on its first unit, which forwards them to the coordinator.
//!
//! The claims, on ttsim:
//! - **Bit for bit today's products.** `x_8` of the persistent chain equals the traced products'
//!   `x_8` in every form: weights read up front ([`Form::UpFront`], one op loading them, then the
//!   chain), streamed through a two-slot ring a hop ahead ([`Form::Streamed`]), and each hop its own
//!   packet ([`Form::Pairs`], H4's shape), in every design. A chain traced twice over replays to the same bits (its
//!   start handshake keeps a chain off the rows the one before still reads). Over 33 units the packed
//!   rows cross a tile and a face's sixteen rows; at the silicon shape (72 units) every form and
//!   design fits L1 and the program cache in one packet a unit. Negative controls: the result is
//!   not `x_7`; the chain without its handoffs, and design 2 without its release's rows, do not
//!   reach `x_8`.
//! - **A withheld arrival stalls; it never races.** One unit withholds its arrival after hop 2: the
//!   NC that counts it (the coordinator's; in design 2b over two grid rows, the second row's
//!   gatherer's) is held at its credit wait one arrival short, every unit's B at its wait for
//!   release 4, read by the host as typed stalls (`channel::stalled`); a while later they still are,
//!   and the result was never written. Cancelled (`channel::cancel`), the lists fail, the session
//!   recovers (silicon; ttsim cannot finish a wedged tile's recovery, divergence row 69, and refuses
//!   further work on the tiles by name), and the chain then runs to the same bits.
//! - **Its entries are what the movers take, and their faults are refused.** Every entry of every
//!   unit's lists decodes and is its mover's; every write or credit to another tile is inside the
//!   window of the chain's tiles. Moved outside the window, onto a tile not the chain's, or
//!   misaligned, a credit of nothing, a multicast on B: refused. On the card, sent raw past the host,
//!   a row multicast (or a whole packed row's) whose rectangle holds its sender, a copy past the
//!   listed L1, and a row write to the non-memory column, not congruent, or longer than a request
//!   are refused by the tile; a row write to a peer and to the writer's own tile (design 2's
//!   loopback), and a whole packed row's multicast, are taken and land. The serialisation probe's
//!   lists run at 72 units.
//!
//! Silicon (card 0 under the `all` lock: hand-made lists' first silicon), with warmups and medians:
//! `persistent_chain_against_todays_trace`, 8 hops of 2304 x 2304 over 72 units in each form and
//! design against the trace, designs 2 and 2b split into their gather phase and their release's
//! multicast, and the kill line of §12.4 decided by designs 2 and 2b;
//! `row_multicasts_against_concurrency`, design 1's row multicast on 1, 8, 24 and 72 units at
//! once; `a_withheld_arrival_is_cancelled_and_the_session_recovers`, in each design.

#[cfg(not(feature = "silicon"))]
use tt_kernels::matmul::Fidelity;
use tt_kernels::matmul::SrcRoute;
use tt_kernels::persistent::{Chain, Form, Handoff, Layout};
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_tests::harness::BUDGET;

use tt_isa::format::TileFormat;

/// Values in about [-1, 1].
fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// `v` rounded to BF16 (ties to even).
fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The activation's format: BF16 on silicon, the performance contract's; F32 on ttsim, which
/// refuses a BF16 result's pack (`PACR` mode `0x105`, ttsim-divergence "BF16 late narrowing"), so
/// each hop's result stays F32 there. Both are the same chain: only the face row's bytes differ.
#[cfg(feature = "silicon")]
const ACT: TileFormat = TileFormat::BF16;
#[cfg(not(feature = "silicon"))]
const ACT: TileFormat = TileFormat::FP32;

fn act_elem() -> Elem {
    match ACT {
        TileFormat::BF16 => Elem::BF16,
        _ => Elem::F32,
    }
}

fn route() -> SrcRoute {
    SrcRoute::edges(ACT, TileFormat::BFP8).expect("a pair a gather reads")
}

/// The performance contract's fidelity for the pair: the derived one, capped at HiFi2 (ADR 0006).
fn fidelity() -> tt_kernels::matmul::Fidelity {
    tt_kernels::matmul::Fidelity::from_phases(route().full_precision().phases().min(2)).unwrap()
}

/// A chain's operands on the card.
struct Operands {
    kt: usize,
    x0: DramTensor,
    packed: DramTensor,
    weights: Vec<DramTensor>,
}

fn operands<T: tt_device::Transport>(
    s: &mut Session<T>,
    kt: usize,
    hops: usize,
    seed: u64,
) -> Operands {
    let d = kt * 32;
    let x = values(seed, d, 1.0);
    let x0 = match ACT {
        TileFormat::BF16 => {
            let x: Vec<u16> = x.iter().map(|&v| bf16_bits(v)).collect();
            DramTensor::from_bf16(s.upload_bf16(&x, 1, d).unwrap(), Pad::Zero)
        }
        _ => s.upload(&x, 1, d).unwrap(),
    };
    let packed = s.pack_row(&x0).unwrap();
    let scale = 1.0 / (d as f32).sqrt();
    let weights = (0..hops)
        .map(|h| {
            let w = values(seed + 1 + h as u64, d * d, scale);
            s.upload_bfp(&w, d, d, tt_kernels::bfp::BfpFormat::Bfp8)
                .unwrap()
        })
        .collect();
    Operands {
        kt,
        x0,
        packed,
        weights,
    }
}

/// Today's products, `x_0 . W_0 . ... . W_{n-1}`: each `x_i` (`i` from 1).
fn products<T: tt_device::Transport>(s: &mut Session<T>, o: &Operands) -> Vec<DramTensor> {
    let mut xs: Vec<DramTensor> = Vec::new();
    for w in &o.weights {
        let x = xs.last().unwrap_or(&o.x0);
        let y = s
            .matmul_dram_as(
                x,
                false,
                w,
                false,
                SrcRoute::Tf32FromFp32,
                fidelity(),
                BUDGET,
                act_elem(),
            )
            .unwrap_or_else(|e| panic!("{e}"));
        xs.push(y);
    }
    xs
}

/// A row's datums' bits.
fn bits<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    match t.as_bf16() {
        Some(b) => s
            .download_bf16(&b)
            .unwrap()
            .into_iter()
            .map(u32::from)
            .collect(),
        None => s.download_bits(t).unwrap(),
    }
}

/// The datum a poisoned row holds: a NaN in either format.
const POISON: u32 = 0x7FC0_C0DE;

fn poison_bits() -> u32 {
    match ACT {
        TileFormat::BF16 => POISON >> 16,
        _ => POISON,
    }
}

/// A row of poison, for a result.
fn poisoned<T: tt_device::Transport>(s: &mut Session<T>, d: usize) -> DramTensor {
    match ACT {
        TileFormat::BF16 => DramTensor::from_bf16(
            s.upload_bf16(&vec![(POISON >> 16) as u16; d], 1, d)
                .unwrap(),
            Pad::Zero,
        ),
        _ => s.upload(&vec![f32::from_bits(POISON); d], 1, d).unwrap(),
    }
}

/// A chain over `o` in `form` into `out`, ready on the session's first `o.kt` units.
fn chain<'a>(
    layout: &'a Layout,
    units: &'a [(u8, u8)],
    o: &Operands,
    out: &DramTensor,
) -> Chain<'a> {
    Chain {
        layout,
        units,
        x0: o.x0.tensor_ref(),
        packed: o.packed.tensor_ref(),
        weights: o.weights.iter().map(|w| w.tensor_ref()).collect(),
        weight_format: TileFormat::BFP8,
        out: out.tensor_ref(),
        route: route(),
        fidelity: fidelity(),
        withhold: None,
        handoff: true,
        design: Handoff::Mesh,
        release_rows: true,
    }
}

/// Every handoff design.
const DESIGNS: [Handoff; 3] = [Handoff::Mesh, Handoff::Root, Handoff::Tree];

/// Queue chain `c` (its up-front weights' load first when `load`), reading `o` and writing `out`.
fn queue<T: tt_device::Transport>(
    s: &mut Session<T>,
    c: &Chain<'_>,
    o: &Operands,
    out: &DramTensor,
    load: bool,
) {
    let weights: Vec<&DramTensor> = o.weights.iter().collect();
    if load {
        s.probe_chain(c, true, &weights, &[], BUDGET)
            .unwrap_or_else(|e| panic!("{e}"));
    }
    let mut reads = vec![&o.packed];
    if c.layout.form != Form::UpFront {
        reads.extend(weights);
    }
    s.probe_chain(c, false, &reads, &[out], BUDGET)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// Today's products traced and replayed: `x_n`'s bits and `x_{n-1}`'s.
fn traced_products<T: tt_device::Transport>(
    s: &mut Session<T>,
    o: &Operands,
) -> (Vec<u32>, Vec<u32>) {
    s.begin_trace().unwrap();
    let xs = products(s, o);
    let id = s.end_trace().unwrap();
    s.replay(id).unwrap();
    s.sync().unwrap();
    let got = (bits(s, &xs[xs.len() - 1]), bits(s, &xs[xs.len() - 2]));
    s.release_trace(id).unwrap();
    for x in xs {
        s.free(x).unwrap();
    }
    got
}

/// The persistent chain in `form` and `design`, run once: `x_n`'s bits.
fn persistent<T: tt_device::Transport>(
    s: &mut Session<T>,
    o: &Operands,
    form: Form,
    design: Handoff,
) -> Vec<u32> {
    let layout = Layout::plan(o.kt, o.weights.len(), form, route()).unwrap();
    let units = s.probe_chain_prepare(&layout).unwrap();
    let out = poisoned(s, o.kt * 32);
    let mut c = chain(&layout, &units, o, &out);
    c.design = design;
    if form == Form::UpFront {
        let weights: Vec<&DramTensor> = o.weights.iter().collect();
        s.probe_chain(&c, true, &weights, &[], BUDGET)
            .unwrap_or_else(|e| panic!("{e}"));
        s.sync().unwrap();
    }
    let before = s.dataflow_stats().clone();
    queue(s, &c, o, &out, false);
    s.sync()
        .unwrap_or_else(|e| panic!("{form:?} {design:?}: {e}"));
    // One launch: a packet (one `PAIR`, one `LAUNCH`) a unit holding every hop's batch; pairs with
    // credits: a packet a hop.
    let after = s.dataflow_stats();
    let hops = o.weights.len() as u64;
    let packets = match form {
        Form::Pairs => o.kt as u64 * hops,
        _ => o.kt as u64,
    };
    assert_eq!(
        (
            after.regions - before.regions,
            after.batches - before.batches
        ),
        (packets, o.kt as u64 * hops),
        "{form:?} {design:?}: packets and batches"
    );
    let got = bits(s, &out);
    s.free(out).unwrap();
    got
}

/// The first index where `a` and `b` differ.
fn first_difference(a: &[u32], b: &[u32]) -> Option<(usize, u32, u32)> {
    a.iter()
        .zip(b)
        .enumerate()
        .find(|(_, (x, y))| x != y)
        .map(|(i, (x, y))| (i, *x, *y))
}

/// The negative control: unit `unit` withholds its arrival after hop 2 of 8 (`kt` units), handed
/// off by `design`: the NC that counts it (the coordinator's, or in design 2b the unit's
/// gatherer's) is held one arrival short ([`Chain::held`]), every B one release short. Polled
/// through `advance` (ttsim: cycles; silicon: wall time). `recovers`: after the cancel, the
/// session restores the tiles and the chain runs to today's bits (silicon); else (ttsim, which
/// cannot finish a wedged tile's recovery: ttsim-divergence row 69) the next chain is refused
/// with the tile named, never run on it.
fn withheld<T: tt_device::Transport>(
    s: &mut Session<T>,
    design: Handoff,
    kt: usize,
    unit: usize,
    mut advance: impl FnMut(&mut Session<T>, u64),
    recovers: bool,
) -> tt_kernels::persistent::Held {
    use tt_isa::dm::{self, Mover};
    use tt_kernels::channel::Stall;
    let hops = 8;
    let hop = 2;
    let o = operands(s, kt, hops, 3703);
    let (want, _) = traced_products(s, &o);
    let layout = Layout::plan(kt, hops, Form::Streamed, route()).unwrap();
    let units = s.probe_chain_prepare(&layout).unwrap();
    let out = poisoned(s, kt * 32);
    let mut c = chain(&layout, &units, &o, &out);
    c.design = design;
    c.withhold = Some((unit, hop));
    let held = c.held().expect("an arrival withheld");
    queue(s, &c, &o, &out, false);
    // Release `hop + 2` (hop 2's outputs) waits for every unit's arrival: one is never sent.
    let release = hop + 2;
    let reader = layout.ready_wait(release);
    let stalls = |s: &mut Session<T>| {
        let nc = s
            .probe_unit_stalled(held.unit, Mover::NC, held.wait)
            .unwrap();
        let b: Vec<Option<Stall>> = (0..kt)
            .map(|u| s.probe_unit_stalled(u, Mover::B, reader).unwrap())
            .collect();
        (nc, b)
    };
    // Every mover reaches a credit wait long before the chain reaches the withheld one (on silicon
    // the first poll finds the coordinator at an earlier release, arrivals still landing): poll
    // until the counts stop at the withheld wait, keeping the last seen for the assertions.
    let at_withheld = |nc: &Option<Stall>, b: &[Option<Stall>]| {
        nc.is_some_and(|w| w.have == held.have)
            && b.iter()
                .all(|w| w.is_some_and(|w| w.have == (release - 1) as u32))
    };
    let mut last = None;
    for _ in 0..4000 {
        let (nc, b) = stalls(s);
        let done = at_withheld(&nc, &b);
        last = Some((nc, b));
        if done {
            break;
        }
        advance(s, 10_000);
    }
    let (nc, b) = last.expect("polled");
    assert!(
        nc.is_some() && b.iter().all(Option::is_some),
        "the chain never stalled at its withheld arrival: {nc:?} {b:?}"
    );
    assert_eq!(
        nc,
        Some(Stall {
            word: held.word,
            have: held.have,
            want: held.want,
        }),
        "{design:?}: unit {}'s NC one arrival short",
        held.unit
    );
    for (u, stall) in b.iter().enumerate() {
        assert_eq!(
            *stall,
            Some(Stall {
                word: layout.ready as u32,
                have: (release - 1) as u32,
                want: release as u32,
            }),
            "unit {u}'s B before hop {}",
            hop + 1
        );
    }
    // Held, not raced: still held a while later.
    advance(s, 400_000);
    let (nc, b) = stalls(s);
    assert!(
        nc.is_some() && b.iter().all(Option::is_some),
        "a wait ended"
    );
    s.probe_cancel_units(0..kt, dm::error::PEER).unwrap();
    assert!(s.sync().is_err(), "the cancelled chain reported success");
    if recovers {
        assert!(
            bits(s, &out).iter().all(|&b| b == poison_bits()),
            "the stalled chain wrote its result"
        );
        // The session recovered: the chain then runs to today's bits.
        let got = persistent(s, &o, Form::Streamed, design);
        assert_eq!(
            first_difference(&got, &want),
            None,
            "{design:?} after the cancel"
        );
    } else {
        // Nothing more runs on the tiles: a download (which syncs) and the next chain are refused
        // with a chain tile named.
        let named = |r: Result<(), tt_kernels::tensor::TensorError>, what: &str| match r {
            Err(tt_kernels::tensor::TensorError::Run(tt_kernels::runtime::RunError::Wedged {
                tile,
                ..
            })) => assert!(units.contains(&tile), "{what}: {tile:?} is not the chain's"),
            other => panic!("{what} ran on the cancelled tiles: {other:?}"),
        };
        named(s.download_bits(&o.x0).map(drop), "a download");
        named(
            s.probe_chain(&c, false, &[&o.packed], &[&out], BUDGET),
            "the next chain",
        );
    }
    held
}

#[cfg(not(feature = "silicon"))]
mod sim {
    use super::*;
    use tt_isa::dm::{self, op, Entry, Mover};
    use tt_kernels::dm::L1Writes;
    use tt_kernels::session::TileChoice;
    use tt_kernels::tensor::Step;
    use tt_ttsim::fork_scope;

    const HOPS: usize = 8;

    fn with_session(tiles: usize, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
        if let Err(e) = fork_scope(|| {
            let mut sim = tt_ttsim::Simulator::open().unwrap();
            let dev = tt_device::Device::open(sim.transport()).unwrap();
            let mut s = Session::open(
                dev,
                tt_firmware_images::ROLES,
                TileChoice::Count(tiles),
                |_, _| Ok(None),
            )
            .unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s.set_batching(true).unwrap();
            f(&mut s);
        }) {
            panic!("{e}");
        }
    }

    #[test]
    fn the_chain_in_one_packet_a_unit_equals_todays_traced_products() {
        let kt = 8;
        with_session(kt, |s| {
            let o = operands(s, kt, HOPS, 3701);
            let (want, before) = traced_products(s, &o);
            assert!(
                want.iter().any(|&b| b != 0 && b != poison_bits()),
                "the products are not degenerate"
            );
            assert_ne!(want, before, "negative control: x_8 is not x_7");
            for design in DESIGNS {
                for form in [Form::UpFront, Form::Streamed, Form::Pairs] {
                    let got = persistent(s, &o, form, design);
                    assert_eq!(
                        first_difference(&got, &want),
                        None,
                        "{form:?} {design:?} differs from today's products"
                    );
                    assert_ne!(got, before, "{form:?} {design:?}: the result is not x_7");
                }
            }
            // Negative control: the handoffs carry the rows. Another chain's rows left in the packed
            // buffers, the same chain with no handoffs (each hop reads what its buffer holds) does
            // not reach x_8.
            let other = operands(s, kt, HOPS, 3709);
            assert_ne!(persistent(s, &other, Form::Streamed, Handoff::Mesh), want);
            let layout = Layout::plan(kt, HOPS, Form::Streamed, route()).unwrap();
            let units = s.probe_chain_prepare(&layout).unwrap();
            let out = poisoned(s, kt * 32);
            let mut c = chain(&layout, &units, &o, &out);
            c.handoff = false;
            queue(s, &c, &o, &out, false);
            s.sync().unwrap();
            assert_ne!(
                bits(s, &out),
                want,
                "negative control: the chain without its handoffs reached x_8"
            );
            // And in design 2, the release without its rows (the gather-phase probe) does not:
            // the rows travel in the coordinator's multicast.
            assert_ne!(persistent(s, &other, Form::Streamed, Handoff::Root), want);
            let units = s.probe_chain_prepare(&layout).unwrap();
            let mut c = chain(&layout, &units, &o, &out);
            c.design = Handoff::Root;
            c.release_rows = false;
            queue(s, &c, &o, &out, false);
            s.sync().unwrap();
            assert_ne!(
                bits(s, &out),
                want,
                "negative control: design 2's release without its rows reached x_8"
            );
            c.release_rows = true;
            c.design = Handoff::Mesh;
            // Two chains back to back in one trace, replayed twice: each run the same bits.
            c.handoff = true;
            s.begin_trace().unwrap();
            queue(s, &c, &o, &out, false);
            queue(s, &c, &o, &out, false);
            let id = s.end_trace().unwrap();
            for run in 0..2 {
                s.replay(id).unwrap();
                s.sync().unwrap();
                assert_eq!(
                    first_difference(&bits(s, &out), &want),
                    None,
                    "replay {run} of two chains back to back"
                );
            }
            s.release_trace(id).unwrap();
        });
    }

    /// 33 units: the packed rows cross a tile slot (unit 32) and a face's sixteen rows (16..32),
    /// and the multicasts' rectangles span rows of the grid.
    #[test]
    fn a_chain_over_33_units_crosses_packed_tiles_and_face_rows() {
        let kt = 33;
        with_session(kt, |s| {
            let o = operands(s, kt, 3, 3702);
            let (want, _) = traced_products(s, &o);
            for design in DESIGNS {
                for form in [Form::Streamed, Form::UpFront] {
                    let got = persistent(s, &o, form, design);
                    assert_eq!(first_difference(&got, &want), None, "{form:?} {design:?}");
                }
            }
        });
    }

    /// The silicon shape: 8 hops of 2304 x 2304 over 72 units. Every form's L1 fits, its programs
    /// share the program cache in one packet a unit, and its bits are the traced products'.
    #[test]
    fn the_silicon_shape_fits_in_one_packet_a_unit() {
        let kt = 72;
        with_session(kt, |s| {
            let o = operands(s, kt, HOPS, 3704);
            let (want, _) = traced_products(s, &o);
            for design in DESIGNS {
                for form in [Form::UpFront, Form::Streamed, Form::Pairs] {
                    let got = persistent(s, &o, form, design);
                    assert_eq!(first_difference(&got, &want), None, "{form:?} {design:?}");
                }
            }
        });
    }

    /// Designs 1 and 2 over 8 units (one grid row: design 2b is then design 2), and design 2b over
    /// 16, two grid rows (14 and 2 units): unit 15 withholds its arrival from its row's gatherer,
    /// unit 14, whose NC is then held one arrival short.
    #[test]
    fn a_withheld_arrival_stalls_at_its_credit_wait_and_is_cancelled() {
        for (design, kt, unit) in [
            (Handoff::Mesh, 8, 3),
            (Handoff::Root, 8, 3),
            (Handoff::Tree, 16, 15),
        ] {
            with_session(kt, |s| {
                let held = withheld(s, design, kt, unit, |s, n| s.device().tick(n as u32), false);
                // Design 2b: ttsim's grid rows are 14 units, so unit 15's gatherer is unit 14.
                let waiter = if design == Handoff::Tree { 14 } else { 0 };
                assert_eq!(held.unit, waiter, "{design:?}: the NC held");
            });
        }
    }

    /// Design 2b's withheld arrival is held by a gatherer that is not the coordinator.
    #[test]
    fn a_tree_over_two_grid_rows_has_a_second_gatherer() {
        let units = grid_units(12);
        let layout = Layout::plan(12, HOPS, Form::Streamed, route()).unwrap();
        let mut c = entries_chain(&layout, &units);
        c.design = Handoff::Tree;
        let groups = c.groups();
        assert_eq!(groups, vec![(0..7).collect::<Vec<_>>(), (7..12).collect()]);
        c.withhold = Some((9, 2));
        let held = c.held().unwrap();
        assert_eq!((held.unit, held.word), (7, layout.gathered as u32));
        assert_eq!((held.have, held.want), (5 * 3 - 1, 5 * 3));
        c.withhold = Some((3, 2));
        let held = c.held().unwrap();
        // The coordinator's group's own 7 and one for the other group, a hop; every unit at the
        // start handshake.
        assert_eq!((held.unit, held.word), (0, layout.arrived as u32));
        assert_eq!(held.want as usize, 12 + 8 * 3);
    }

    /// The serialisation probe's lists run: every sender's rounds of row multicasts at once, at
    /// the silicon shape's 72 units, with as many rounds as the silicon gate's longest trace.
    #[test]
    fn the_serialisation_probe_runs() {
        let kt = 72;
        with_session(kt, |s| {
            let o = operands(s, kt, 2, 3706);
            let layout = Layout::plan(kt, 2, Form::Streamed, route()).unwrap();
            let units = s.probe_chain_prepare(&layout).unwrap();
            let out = poisoned(s, kt * 32);
            let c = chain(&layout, &units, &o, &out);
            for (senders, rounds) in [(1, 2), (8, 2), (kt, 32)] {
                let before = s.dataflow_stats().clone();
                s.probe_chain_mcast(&c, senders, rounds, &[&o.packed, &o.weights[0]], BUDGET)
                    .unwrap_or_else(|e| panic!("{senders} senders: {e}"));
                s.sync().unwrap();
                let after = s.dataflow_stats();
                assert_eq!(
                    after.regions - before.regions,
                    senders as u64,
                    "a packet a sender"
                );
            }
        });
    }

    /// The units of a ttsim grid row and the next, as a session might name them.
    fn grid_units(n: usize) -> Vec<(u8, u8)> {
        (0..n)
            .map(|u| (1 + (u % 7) as u8, 2 + (u / 7) as u8))
            .collect()
    }

    fn tref(first: u32) -> tt_isa::dm::record::TensorRef {
        tt_isa::dm::record::TensorRef {
            n: 1,
            channels: [0; 8],
            base: [first * 0x10_0000; 8],
            first: 0,
            ct: 1,
            col_tiles: 0,
            slot: 0,
        }
    }

    /// A chain over made-up tensors, for its lists alone.
    fn entries_chain<'a>(layout: &'a Layout, units: &'a [(u8, u8)]) -> Chain<'a> {
        let kt = layout.kt;
        let weight = |h: u32| {
            let mut r = tref(2 + h);
            r.slot = TileFormat::BFP8.slot_bytes() as u32;
            r.ct = kt as u32;
            r
        };
        let mut x0 = tref(1);
        x0.slot = ACT.slot_bytes() as u32;
        x0.ct = kt as u32;
        Chain {
            layout,
            units,
            x0,
            packed: {
                let mut p = tref(20);
                p.slot = tt_isa::dm::TILE_SLOT as u32;
                p
            },
            weights: (0..layout.hops as u32).map(weight).collect(),
            weight_format: TileFormat::BFP8,
            out: x0,
            route: route(),
            fidelity: Fidelity::HiFi2,
            withhold: None,
            handoff: true,
            design: Handoff::Mesh,
            release_rows: true,
        }
    }

    /// Every entry of every unit's lists, in every design and form, and the serialisation probe's:
    /// decoded as the tiles decode it, each on its own mover, every write or credit to a tile
    /// inside the chain's window; and the faults the checks exist for.
    #[test]
    fn the_chains_entries_are_admitted_and_their_faults_refused() {
        let kt = 12;
        let units = grid_units(kt);
        for (design, form) in DESIGNS.into_iter().flat_map(|d| {
            [Form::UpFront, Form::Streamed, Form::Pairs]
                .into_iter()
                .map(move |f| (d, f))
        }) {
            let layout = Layout::plan(kt, HOPS, form, route()).unwrap();
            let mut c = entries_chain(&layout, &units);
            c.design = design;
            let writes = L1Writes {
                tiles: units.clone(),
                window: layout.window(),
                reads: 0..0,
            };
            let check = |e: [u32; 8], mover: Mover| -> Result<(), String> {
                if tt_isa::dm::record::is_record(e[0]) {
                    return Ok(());
                }
                Entry::decode(u32::MAX, e).map_err(|code| format!("decode {code}"))?;
                if !mover.permits(e[0]) {
                    return Err("not its mover's".into());
                }
                if matches!(e[0], op::WRITE_L1_MCAST | op::WRITE_L1 | op::CREDIT)
                    && !writes.admits(e)
                {
                    return Err("outside the window".into());
                }
                Ok(())
            };
            let mut lists = Vec::new();
            for job in c
                .jobs()
                .unwrap()
                .into_iter()
                .chain(match form {
                    Form::UpFront => c.load_jobs().unwrap(),
                    _ => Vec::new(),
                })
                .chain(c.mcast_rounds_jobs(kt, 3).unwrap())
            {
                // A job's lists alternate gather (B) and scatter (NC) around its kernels; a load
                // is B's alone.
                let mut after_kernel = false;
                for step in job {
                    match step {
                        Step::Kernel { .. } => after_kernel = true,
                        Step::List { entries, what } => {
                            let mover = if after_kernel && what == "chain scatter" {
                                Mover::NC
                            } else {
                                Mover::B
                            };
                            after_kernel = false;
                            lists.push((mover, entries));
                        }
                        Step::Transfer { .. } => panic!("a chain moves no transfer"),
                    }
                }
            }
            let mut counts = std::collections::BTreeMap::new();
            for (mover, list) in &lists {
                let mut i = 0;
                while i < list.len() {
                    let e = list[i];
                    check(e, *mover)
                        .unwrap_or_else(|why| panic!("{form:?} {design:?}: {e:x?}: {why}"));
                    *counts.entry(e[0]).or_insert(0) += 1;
                    i += tt_isa::dm::record::len(e[0]).max(1);
                }
            }
            let handed = match design {
                Handoff::Mesh => op::COPY_WORDS,
                _ => op::WRITE_L1,
            };
            for kind in [
                op::WRITE_L1_MCAST,
                op::CREDIT,
                op::WAIT_CREDIT,
                handed,
                tt_isa::dm::record::READ_RUN,
                tt_isa::dm::record::SCATTER,
                tt_isa::dm::record::GATHER,
            ] {
                assert!(
                    counts.contains_key(&kind),
                    "{form:?} {design:?}: no {kind:#x}"
                );
            }
            // Design 2b over two grid rows: the second row's gatherer forwards to the coordinator.
            if design == Handoff::Tree {
                let forwards = lists
                    .iter()
                    .flat_map(|(_, l)| l.iter())
                    .filter(|e| e[0] == op::WRITE_L1 && (e[1], e[2]) == (1, 2) && e[3] == e[4])
                    .count();
                // Units 7..12 (rows 7..12 of the first sixteen): one write a face a hop.
                assert_eq!(forwards, 2 * (HOPS - 1), "{form:?}: the forwards");
            }
            // The faults, each on a real entry of the chain.
            let find = |kind: u32| {
                lists
                    .iter()
                    .flat_map(|(m, l)| l.iter().map(move |e| (*m, *e)))
                    .find(|(_, e)| e[0] == kind)
                    .unwrap()
            };
            let (nc, row) = find(op::WRITE_L1_MCAST);
            let mut outside = row;
            outside[3] = layout.window().end as u32;
            let mut stranger = row;
            stranger[1] = dm::mcast_corners((14, 9), (14, 9));
            let mut misaligned = row;
            misaligned[3] += 8;
            let (_, credit) = find(op::CREDIT);
            let mut nothing = credit;
            nothing[4] = 0;
            let mut faults = vec![
                ("a row outside the window", outside, nc),
                ("a row onto a tile not the chain's", stranger, nc),
                ("a misaligned row", misaligned, nc),
                ("a credit of nothing", nothing, nc),
                ("a row multicast on B", row, Mover::B),
            ];
            if design == Handoff::Mesh {
                let (b, copy) = find(op::COPY_WORDS);
                let mut past = copy;
                past[2] = tt_isa::l1::LISTED.end as u32;
                faults.push(("a copy past the listed L1", past, b));
            } else {
                let (nc, write) = find(op::WRITE_L1);
                let mut stranger = write;
                (stranger[1], stranger[2]) = (14, 9);
                let mut outside = write;
                outside[3] = layout.window().end as u32;
                let mut skewed = write;
                skewed[3] += 8;
                faults.extend([
                    ("a row write onto a tile not the chain's", stranger, nc),
                    ("a row write outside the window", outside, nc),
                    ("a row write not congruent", skewed, nc),
                    ("a row write on B", write, Mover::B),
                ]);
                // The release's whole-row multicast: past the window by a byte's worth of rows.
                let whole = lists
                    .iter()
                    .flat_map(|(_, l)| l.iter())
                    .find(|e| e[0] == op::WRITE_L1_MCAST && e[5] as u64 > 2 * layout.row_bytes)
                    .copied()
                    .expect("the release's rows");
                assert!(layout.packed.iter().any(|&p| p + 16 == whole[3] as u64));
                let mut long = whole;
                long[5] = (layout.window().end - whole[3] as u64 + 16) as u32;
                faults.push(("a whole-row multicast past the window", long, nc));
            }
            for (what, e, mover) in faults {
                assert!(
                    check(e, mover).is_err(),
                    "{form:?} {design:?}: {what} taken"
                );
            }
        }
    }

    /// The tile's own refusals, sent raw past the host (a fresh mover each: a refused list stops
    /// the mover it was sent to): a row multicast (and a whole packed row's) whose rectangle holds
    /// its sender, row writes to the non-memory column, not congruent or longer than a request, a
    /// copy past the listed L1. And the chain's own shapes taken: a 32-byte row multicast in a
    /// run, a credit of minus a count to its own tile, a row write to a peer and to its own tile, a
    /// whole packed row's multicast.
    #[test]
    fn the_tile_refuses_a_chains_faults_sent_raw() {
        use tt_device::tlb::WindowKind;
        use tt_isa::noc::niu::Niu;
        use tt_kernels::dm::{DataMover, DmError};
        use tt_tests::backend::GATE_TILE;
        use tt_tests::harness::{in_device, tile};
        let me = GATE_TILE;
        let peers = [(me.0 + 1, me.1), (me.0 + 2, me.1)];
        let top = tt_isa::l1::DATA.end as u32;
        let (row_to, row_from, word) = (top - 0x1000, top - 0x2000, top - 0x40);
        in_device(|d| {
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let dram = d.dram_grid(&w).unwrap();
            let start = |d: &mut tt_tests::harness::Dev<'_>, mover: Mover| {
                let t = tile(d, me.0, me.1);
                let image = match mover {
                    Mover::B => tt_firmware_images::DM_B.1,
                    _ => tt_firmware_images::DM_NC.1,
                };
                let mut m = DataMover::start_on(d, &w, t, &dram, mover, image).unwrap();
                if mover == Mover::NC {
                    m.set_l1_writes(L1Writes {
                        tiles: std::iter::once(me).chain(peers).collect(),
                        window: (top - 0x10000) as u64..top as u64,
                        reads: 0..0,
                    })
                    .unwrap();
                    m.set_write_noc(d, &w, Niu::Noc1).unwrap();
                }
                m
            };
            // Taken: a row in a run of two multicasts, then the credit of minus two to itself.
            let pattern: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
            let t = tile(d, me.0, me.1);
            d.l1_write(&w, t, row_from as u64, &pattern).unwrap();
            d.write32(&w, t, word as u64, 2).unwrap();
            for p in peers {
                let pt = tile(d, p.0, p.1);
                d.l1_write(&w, pt, row_to as u64, &[0u8; 64]).unwrap();
            }
            let corners = dm::mcast_corners(peers[0], peers[1]);
            let mut nc = start(d, Mover::NC);
            nc.run_list(
                d,
                &w,
                &[
                    [
                        op::WRITE_L1_MCAST,
                        corners,
                        0,
                        row_to,
                        row_from,
                        32,
                        dm::MCAST_RUN_ACKS,
                        0,
                    ],
                    [
                        op::WRITE_L1_MCAST,
                        corners,
                        0,
                        row_to + 32,
                        row_from,
                        32,
                        0,
                        0,
                    ],
                    [
                        op::CREDIT,
                        me.0 as u32,
                        me.1 as u32,
                        word,
                        2u32.wrapping_neg(),
                        0,
                        0,
                        0,
                    ],
                ],
            )
            .unwrap();
            nc.stop(d, &w).unwrap();
            for p in peers {
                let pt = tile(d, p.0, p.1);
                let mut got = vec![0u8; 64];
                d.l1_read(&w, pt, row_to as u64, &mut got).unwrap();
                assert_eq!(&got[..32], &pattern[..], "{p:?}'s first row");
                assert_eq!(&got[32..], &pattern[..], "{p:?}'s second row");
            }
            assert_eq!(
                d.read32(&w, t, word as u64).unwrap(),
                0,
                "the word back to zero"
            );
            // Designs 2 and 2b, taken: a row written to a peer and to the writer's own tile (the
            // gatherer's loopback), the credit after them, and a whole packed row (72 units' rows
            // in BF16: two tiles and a part, 8,912 bytes) multicast to the peers.
            let ones = |n: usize, salt: u8| -> Vec<u8> {
                (0..n).map(|i| (i as u8).wrapping_mul(29) ^ salt).collect()
            };
            let (long_from, long_to, long) = (top - 0x10000, top - 0x8000, 8912u32);
            let whole = ones(long as usize, 0x3C);
            d.l1_write(&w, t, long_from as u64, &whole).unwrap();
            d.write32(&w, t, word as u64, 0).unwrap();
            for p in std::iter::once(me).chain(peers) {
                let pt = tile(d, p.0, p.1);
                d.l1_write(&w, pt, row_to as u64, &[0u8; 64]).unwrap();
            }
            let mut nc = start(d, Mover::NC);
            nc.run_list(
                d,
                &w,
                &[
                    [
                        op::WRITE_L1,
                        peers[0].0 as u32,
                        peers[0].1 as u32,
                        row_to,
                        row_from,
                        32,
                        0,
                        0,
                    ],
                    [
                        op::WRITE_L1,
                        me.0 as u32,
                        me.1 as u32,
                        row_to + 32,
                        row_from,
                        32,
                        0,
                        0,
                    ],
                    [op::CREDIT, me.0 as u32, me.1 as u32, word, 1, 0, 0, 0],
                    [
                        op::WRITE_L1_MCAST,
                        corners,
                        0,
                        long_to,
                        long_from,
                        long,
                        0,
                        0,
                    ],
                ],
            )
            .unwrap();
            nc.stop(d, &w).unwrap();
            let read = |d: &mut tt_tests::harness::Dev<'_>, p: (u8, u8), at: u32, n: usize| {
                let pt = tile(d, p.0, p.1);
                let mut got = vec![0u8; n];
                d.l1_read(&w, pt, at as u64, &mut got).unwrap();
                got
            };
            assert_eq!(read(d, peers[0], row_to, 32), pattern, "the row to a peer");
            assert_eq!(
                read(d, me, row_to + 32, 32),
                pattern,
                "the row to its own tile"
            );
            assert_eq!(d.read32(&w, t, word as u64).unwrap(), 1, "the credit");
            for p in peers {
                assert_eq!(
                    read(d, p, long_to, long as usize),
                    whole,
                    "{p:?}'s whole row"
                );
            }
            // Refused by the tile.
            let holding = dm::mcast_corners(me, peers[1]);
            let (px, py) = (peers[0].0 as u32, peers[0].1 as u32);
            for (what, e, mover, code) in [
                (
                    "a row multicast holding its sender",
                    [op::WRITE_L1_MCAST, holding, 0, row_to, row_from, 32, 0, 0],
                    Mover::NC,
                    dm::error::RANGE,
                ),
                (
                    "a whole row multicast holding its sender",
                    [
                        op::WRITE_L1_MCAST,
                        holding,
                        0,
                        long_to,
                        long_from,
                        long,
                        0,
                        0,
                    ],
                    Mover::NC,
                    dm::error::RANGE,
                ),
                (
                    "a row write to the non-memory column",
                    [op::WRITE_L1, 8, py, row_to, row_from, 32, 0, 0],
                    Mover::NC,
                    dm::error::RANGE,
                ),
                (
                    "a row write not congruent",
                    [op::WRITE_L1, px, py, row_to + 8, row_from, 32, 0, 0],
                    Mover::NC,
                    dm::error::ALIGNMENT,
                ),
                (
                    "a row write longer than a request",
                    [op::WRITE_L1, px, py, long_to, long_from, 16400, 0, 0],
                    Mover::NC,
                    dm::error::LENGTH,
                ),
                (
                    "a copy past the listed L1",
                    [
                        op::COPY_WORDS,
                        row_from,
                        tt_isa::l1::LISTED.end as u32,
                        8,
                        4,
                        4,
                        0,
                        0,
                    ],
                    Mover::B,
                    dm::error::ALIGNMENT,
                ),
            ] {
                let mut m = start(d, mover);
                let n = m.enqueue_raw(d, &w, &[e]).unwrap();
                match m.wait_for(d, &w, n) {
                    Err(DmError::Queued { code: got, .. }) => assert_eq!(got, code, "{what}"),
                    other => panic!("the tile took {what}: {other:?}"),
                }
                m.stop(d, &w).unwrap();
            }
        });
    }
}

#[cfg(feature = "silicon")]
mod card {
    use super::*;
    use tt_kernels::session::{Spread, TileChoice};
    use tt_tests::bench::replay_us;
    use tt_ttsim::fork_scope;

    const HOPS: usize = 8;
    /// 2304 = Inkling 2 Mini's hidden size: 72 column tiles, 72 units.
    const KT: usize = 72;
    /// Copies of the chain in the long trace.
    const REPS: usize = 4;
    const WARMUPS: usize = 3;
    const SAMPLES: usize = 15;
    /// GDDR's rate the plan's bytes term is taken at (§12.1).
    const GDDR_GBPS: f64 = 450.0;
    /// §12.4's prediction: a hop (handoff) of 2-3 us and a K loop of ~1 us (10 tiles a unit).
    const HOP_US: [f64; 2] = [2.0, 3.0];
    const PLAN_LOOP_US: f64 = 1.0;
    /// §12.1's K loop: 0.11-0.17 us a BFP8 tile a unit. This form gives each unit a whole column,
    /// `K` = 72 tiles, not §12.4's ~10: its own K loop is predicted from it.
    const TILE_US: [f64; 2] = [0.11, 0.17];

    type Card = Session<tt_kmd::Kmd>;

    fn open() -> Card {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        // As burn-tt runs a captured op: every tile (`configure_session`).
        s.set_capture_spread(Some(Spread::All));
        s
    }

    /// A trace of `copies` runs of `op`.
    fn traced(
        s: &mut Card,
        copies: usize,
        mut op: impl FnMut(&mut Card),
    ) -> tt_kernels::trace::TraceId {
        s.begin_trace().unwrap();
        for _ in 0..copies {
            op(s);
        }
        s.end_trace().unwrap()
    }

    /// One copy's time from a trace of one and a trace of [`REPS`] (`bench::trace_slope_us`'s
    /// slope, the traces captured by the caller), and the trace of one's own replay.
    fn slope(
        s: &mut Card,
        one: tt_kernels::trace::TraceId,
        many: tt_kernels::trace::TraceId,
    ) -> (f64, f64) {
        let t1 = replay_us(s, one, WARMUPS, SAMPLES);
        let tn = replay_us(s, many, WARMUPS, SAMPLES);
        ((tn - t1) / (REPS - 1) as f64, t1)
    }

    /// The chain's first replay in a form, bounded: a chain runs in well under a millisecond, so a
    /// mover still at one of its credit waits 200 ms later is stuck (an arrival or a release lost).
    /// Then every stuck mover's counts are printed, the units cancelled, and the test fails by
    /// name, rather than waiting out the list's deadline in the timing loop.
    fn bounded_first_run(
        s: &mut Card,
        trace: tt_kernels::trace::TraceId,
        layout: &Layout,
        label: &str,
    ) {
        use tt_isa::dm::{self, Mover};
        s.replay(trace).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        // A target past every release: any credit wait not yet passed reports its count.
        let past = HOPS + 4;
        let mut stuck = Vec::new();
        if let Some(w) = s
            .probe_unit_stalled(0, Mover::NC, layout.arrival_wait(KT, past))
            .unwrap()
        {
            stuck.push(format!("coordinator NC arrivals {}", w.have));
        }
        // A gatherer's NC (design 2b), or a unit's at the start handshake: its gathered count.
        for u in 1..KT {
            let wait = [
                dm::op::WAIT_CREDIT,
                layout.gathered as u32,
                u32::MAX >> 1,
                0,
                0,
                0,
                0,
                0,
            ];
            if let Some(w) = s.probe_unit_stalled(u, Mover::NC, wait).unwrap() {
                stuck.push(format!(
                    "unit {u} NC at a credit wait (gathered {})",
                    w.have
                ));
            }
        }
        for u in 0..KT {
            if let Some(w) = s
                .probe_unit_stalled(u, Mover::B, layout.ready_wait(past))
                .unwrap()
            {
                stuck.push(format!("unit {u} B ready {}", w.have));
            }
        }
        if !stuck.is_empty() {
            println!(
                "{label}: stuck 200 ms after its replay: {}",
                stuck.join(", ")
            );
            s.probe_cancel_units(0..KT, dm::error::PEER).unwrap();
            let _ = s.sync();
            panic!(
                "{label}: the chain stalled at a credit wait ({} movers)",
                stuck.len()
            );
        }
        s.sync().unwrap_or_else(|e| panic!("{label}: {e}"));
    }

    /// The negative control on the card: the stall read and cancelled as on ttsim, then the
    /// session's recovery (the wedged roles fed and pulsed, row AH) and the chain run to the bits.
    #[test]
    fn a_withheld_arrival_is_cancelled_and_the_session_recovers() {
        if let Err(e) = fork_scope(|| {
            let mut s = open();
            // Design 2b over 16 units: two grid rows on a 12-column card, unit 15 in the second.
            for (design, kt, unit) in [
                (Handoff::Mesh, 8, 3),
                (Handoff::Root, 8, 3),
                (Handoff::Tree, 16, 15),
            ] {
                println!("withheld arrival, {design:?} over {kt} units, unit {unit}");
                // `n` simulator cycles' worth of waiting: a microsecond per 1,000.
                let held = withheld(
                    &mut s,
                    design,
                    kt,
                    unit,
                    |_, n| std::thread::sleep(std::time::Duration::from_micros(n / 1_000 + 1)),
                    true,
                );
                println!(
                    "  held: unit {}'s NC at {} of {}",
                    held.unit, held.have, held.want
                );
            }
        }) {
            panic!("{e}");
        }
    }

    /// The serialisation probe: design 1's row multicast (its two face rows over the rectangles of
    /// every other unit, an acknowledgement run), `rounds` rounds back to back on 1, 8, 24 and 72
    /// units at once. A round's time is the slope between a trace of few rounds and one of many.
    #[test]
    fn row_multicasts_against_concurrency() {
        if let Err(e) = fork_scope(|| {
            let mut s = open();
            let o = operands(&mut s, KT, 2, 3705);
            let layout = Layout::plan(KT, 2, Form::Streamed, route()).unwrap();
            let units = s.probe_chain_prepare(&layout).unwrap();
            let out = poisoned(&mut s, KT * 32);
            let c = chain(&layout, &units, &o, &out);
            // The most rectangles any sender's multicast takes: two entries a face each round.
            let rects = (0..KT)
                .map(|u| {
                    let others: Vec<(u8, u8)> =
                        (0..KT).filter(|&v| v != u).map(|v| units[v]).collect();
                    tt_kernels::residency::rectangles(&others).len()
                })
                .max()
                .unwrap();
            let many = (400 / (2 * rects)).min(32);
            let few = 2;
            assert!(
                many > few,
                "{rects} rectangles a multicast leave no room for rounds"
            );
            let reads = [&o.packed, &o.weights[0]];
            let mut first = None;
            println!(
                "row multicasts: {} bytes a face row, {rects} rectangles at most, {few} and {many} \
                 rounds",
                layout.row_bytes
            );
            for senders in [1, 8, 24, KT] {
                let mut time = |rounds: usize| {
                    let id = traced(&mut s, 1, |s| {
                        s.probe_chain_mcast(&c, senders, rounds, &reads, BUDGET)
                            .unwrap_or_else(|e| panic!("{e}"))
                    });
                    let us = replay_us(&mut s, id, WARMUPS, SAMPLES);
                    s.release_trace(id).unwrap();
                    us
                };
                let (t_few, t_many) = (time(few), time(many));
                let round = (t_many - t_few) / (many - few) as f64;
                let base = *first.get_or_insert(round);
                let ratio = round / base;
                let shape = if senders == 1 {
                    "the single sender".to_string()
                } else if (ratio / senders as f64 - 1.0).abs() <= 0.3 {
                    format!(
                        "linear in senders ({:.2} of {senders}x)",
                        ratio / senders as f64
                    )
                } else if ratio < 1.3 {
                    "concurrent (flat)".to_string()
                } else {
                    format!("sublinear ({ratio:.1}x for {senders}x)")
                };
                println!(
                    "row multicasts, {senders} senders at once: {round:.2} us a round \
                     ({:.3} us a sender), x{ratio:.1} one sender's: {shape}",
                    round / senders as f64
                );
            }
            s.free(out).unwrap();
        }) {
            panic!("{e}");
        }
    }

    #[test]
    fn persistent_chain_against_todays_trace() {
        if let Err(e) = fork_scope(|| {
            let mut s = open();
            let o = operands(&mut s, KT, HOPS, 3700);
            let d = KT * 32;
            let bytes = (HOPS * KT * KT) as f64 * route().b_slot() as f64;
            let bytes_us = bytes / (GDDR_GBPS * 1e3);
            // §12.4's predicted chain, the kill line's; and this form's, with its 72-tile K loop.
            let predicted = |i: usize| HOPS as f64 * (HOP_US[i] + PLAN_LOOP_US);
            let own = |i: usize| HOPS as f64 * (HOP_US[i] + KT as f64 * TILE_US[i]);
            println!(
                "persistent chain: {HOPS} hops of {d} x {d}, BF16 x BFP8 at {:?}, {KT} units of {} \
                 (performance contract)",
                fidelity(),
                s.tiles().len()
            );
            println!(
                "bytes term: {:.1} MB / {GDDR_GBPS} GB/s = {bytes_us:.1} us; predicted chain \
                 (hops x (handoff + K loop)): §12.4's {:.1}-{:.1} us; this form's (72-tile K loop) \
                 {:.1}-{:.1} us",
                bytes / 1e6,
                predicted(0),
                predicted(1),
                own(0),
                own(1)
            );

            // Today's trace.
            let mut kept = Vec::new();
            let one = traced(&mut s, 1, |s| kept.push(products(s, &o)));
            let prune = s.last_barrier_prune();
            let ops = s.trace_ops(one).unwrap().len();
            let many = traced(&mut s, REPS, |s| kept.push(products(s, &o)));
            let (base, base_one) = slope(&mut s, one, many);
            s.replay(one).unwrap();
            s.sync().unwrap();
            let want = bits(&mut s, kept[0].last().unwrap());
            let runs = match &prune {
                Some(Ok(p)) => format!("{} runs ({} ops before merging)", p.ops[1], p.ops[0]),
                Some(Err(e)) => format!("{ops} ops, every barrier kept ({e})"),
                None => format!("{ops} ops, nothing pruned"),
            };
            println!(
                "baseline (today's trace): {base:.1} us a chain (slope over {REPS}; a replay of one \
                 {base_one:.1} us), {:.2} us a hop; {runs}",
                base / HOPS as f64
            );
            s.release_trace(one).unwrap();
            s.release_trace(many).unwrap();
            for xs in kept {
                for x in xs {
                    s.free(x).unwrap();
                }
            }

            // Every form: (form, design, probe). Probe 0 the chain; 1 compute only (no handoff:
            // the design does not matter); 2 the gather phase (designs 2 and 2b's release without
            // its rows).
            let mut cases = Vec::new();
            for design in DESIGNS {
                for form in [Form::UpFront, Form::Streamed] {
                    cases.push((form, design, 0));
                    if design != Handoff::Mesh {
                        cases.push((form, design, 2));
                    }
                }
            }
            cases.push((Form::Pairs, Handoff::Mesh, 0));
            cases.push((Form::UpFront, Handoff::Mesh, 1));
            cases.push((Form::Streamed, Handoff::Mesh, 1));
            let label = |form: Form, design: Handoff, probe: u8| {
                let design = match design {
                    Handoff::Mesh => "design 1 (a multicast a unit)",
                    Handoff::Root => "design 2 (gather to root)",
                    Handoff::Tree => "design 2b (gather by grid row, then root)",
                };
                let form = match form {
                    Form::UpFront => "one launch, weights up front",
                    Form::Streamed => "one launch, weights streamed (2-slot ring)",
                    Form::Pairs => "pairs with credits (streamed)",
                };
                match probe {
                    1 => format!("{form}, no handoff (compute only)"),
                    2 => format!("{form}, {design}, gather phase only (release without rows)"),
                    _ => format!("{form}, {design}"),
                }
            };
            let mut rows = Vec::new();
            for &(form, design, probe) in &cases {
                let name = label(form, design, probe);
                let layout = Layout::plan(KT, HOPS, form, route()).unwrap();
                let units = s.probe_chain_prepare(&layout).unwrap();
                let out = poisoned(&mut s, d);
                let mut c = chain(&layout, &units, &o, &out);
                c.design = design;
                c.handoff = probe != 1;
                c.release_rows = probe != 2;
                let load = (form == Form::UpFront).then(|| {
                    let weights: Vec<&DramTensor> = o.weights.iter().collect();
                    traced(&mut s, 1, |s| {
                        s.probe_chain(&c, true, &weights, &[], BUDGET)
                            .unwrap_or_else(|e| panic!("{e}"))
                    })
                });
                let one = traced(&mut s, 1, |s| queue(s, &c, &o, &out, false));
                let many = traced(&mut s, REPS, |s| queue(s, &c, &o, &out, false));
                // The load's own time, then the weights it leaves for every chain after it.
                let load_us = load.map(|id| replay_us(&mut s, id, WARMUPS, SAMPLES));
                bounded_first_run(&mut s, one, &layout, &name);
                let (us, us_one) = slope(&mut s, one, many);
                if probe == 0 {
                    // After the timing: the weights still where the load left them.
                    s.replay(one).unwrap();
                    s.sync().unwrap();
                    let got = bits(&mut s, &out);
                    assert_eq!(got, want, "{name}: x_8 differs from today's products");
                }
                println!(
                    "{name}: {us:.1} us a chain (a replay of one {us_one:.1} us), {:.2} us a hop{}",
                    us / HOPS as f64,
                    load_us.map_or(String::new(), |l| format!(
                        "; the load's replay {l:.1} us ({:.0} GB/s)",
                        bytes / (l * 1e3)
                    ))
                );
                rows.push(((form, design, probe), us));
                for id in [one, many].into_iter().chain(load) {
                    s.release_trace(id).unwrap();
                }
                s.free(out).unwrap();
            }
            let at = |k: (Form, Handoff, u8)| rows.iter().find(|r| r.0 == k).map(|r| r.1);
            let floor = bytes_us.max(predicted(1));
            // The kill line (§12.4), decided by designs 2 and 2b in both one-launch forms; design 1
            // and pairs with credits reported beside them for reference. A hop's handoff is the
            // chain less its compute-only probe, over the hops; designs 2 and 2b split it into the
            // gather phase (the release without its rows, less compute) and the rows' multicast.
            for &(form, design, probe) in cases.iter().filter(|c| c.2 == 0) {
                let chain_us = at((form, design, 0)).unwrap();
                let compute_form = if form == Form::Pairs {
                    Form::Streamed
                } else {
                    form
                };
                let compute = at((compute_form, Handoff::Mesh, 1)).unwrap();
                let hop = chain_us / HOPS as f64;
                let handoff = (chain_us - compute) / HOPS as f64;
                let split = at((form, design, 2)).map_or(String::new(), |gather| {
                    format!(
                        " (gather phase {:.2} us, rows' multicast and release {:.2} us)",
                        (gather - compute) / HOPS as f64,
                        (chain_us - gather) / HOPS as f64
                    )
                });
                let decides = design != Handoff::Mesh && form != Form::Pairs;
                println!(
                    "kill line, {}: chain {chain_us:.1} us against 1.3 x max(bytes {bytes_us:.1}, \
                     predicted {:.1}) = {:.1} us: {}; a hop's handoff (chain less compute) \
                     {handoff:.2} us{split} against 5: {}; {hop:.2} us a hop with its K loop; {:.0} \
                     GB/s of weights; x{:.2} today's trace{}",
                    label(form, design, probe),
                    predicted(1),
                    1.3 * floor,
                    if chain_us > 1.3 * floor { "KILL" } else { "holds" },
                    if handoff > 5.0 { "KILL" } else { "holds" },
                    bytes / (chain_us * 1e3),
                    base / chain_us,
                    if decides { " (decides)" } else { " (reference)" }
                );
            }
        }) {
            panic!("{e}");
        }
    }
}
