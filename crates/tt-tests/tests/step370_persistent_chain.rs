//! A structural experiment, not a shipped path (`docs/plans/per-run-overhead.md` §12.4): a chain of
//! dependent one-row products `x_{i+1} = x_i . W_i` (`x` a BF16 row, `W` BFP8, the performance
//! contract's formats and fidelity) run as **one persistent packet a unit** (`tt_kernels::persistent`),
//! against today's trace of the same products (`Session::matmul_dram_as`, BF16 results).
//!
//! Unit `u` owns output column tile `u` of every hop. Each hop is one batch of the unit's single
//! `PAIR` (one `LAUNCH`): B gathers the hop's weight slice (or finds it in L1), waits on a credit
//! word that says every row of `x_i` has landed, the roles compute the column tile (`K` whole in
//! `Dst`, ascending, as the decode product's), and NC multicasts the row's two face rows into every
//! other unit's next packed row and credits a coordinator, which releases the next hop.
//!
//! The claims, on ttsim:
//! - **Bit for bit today's products.** `x_8` of the persistent chain equals the traced products'
//!   `x_8` in every form: weights read up front ([`Form::UpFront`], one op loading them, then the
//!   chain), streamed through a two-slot ring a hop ahead ([`Form::Streamed`]), and each hop its own
//!   packet ([`Form::Pairs`], H4's shape). A chain traced twice over replays to the same bits (its
//!   start handshake keeps a chain off the rows the one before still reads). Over 33 units the packed
//!   rows cross a tile and a face's sixteen rows. Negative control: the result is not `x_7`.
//! - **A withheld arrival stalls; it never races.** One unit withholds its arrival after hop 2: the
//!   coordinator's NC is held at its credit wait one arrival short, every unit's B at its wait for
//!   release 4, read by the host as typed stalls (`channel::stalled`); a while later they still are,
//!   and the result was never written. Cancelled (`channel::cancel`), the lists fail, the session
//!   recovers, and the chain then runs to the same bits.
//! - **Its entries are what the movers take, and their faults are refused.** Every entry of every
//!   unit's lists decodes and is its mover's; every write or credit to another tile is inside the
//!   window of the chain's tiles. Moved outside the window, onto a tile not the chain's, or
//!   misaligned, a credit of nothing, a multicast on B: refused. On the card, sent raw past the host,
//!   a row multicast whose rectangle holds its sender and a copy past the listed L1 are refused by
//!   the tile.
//!
//! Silicon (`persistent_chain_against_todays_trace`, a measurement, card 0 under the `all` lock:
//! hand-made lists' first silicon): 8 hops of 2304 x 2304 over 72 units, each form against the trace,
//! with warmups and medians, and the kill line of §12.4.

#[cfg(not(feature = "silicon"))]
use tt_kernels::matmul::Fidelity;
use tt_kernels::matmul::SrcRoute;
use tt_kernels::persistent::{Chain, Form, Layout};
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
    }
}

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

/// The persistent chain in `form`, run once: `x_n`'s bits.
fn persistent<T: tt_device::Transport>(s: &mut Session<T>, o: &Operands, form: Form) -> Vec<u32> {
    let layout = Layout::plan(o.kt, o.weights.len(), form, route()).unwrap();
    let units = s.probe_chain_prepare(&layout).unwrap();
    let out = poisoned(s, o.kt * 32);
    let c = chain(&layout, &units, o, &out);
    if form == Form::UpFront {
        let weights: Vec<&DramTensor> = o.weights.iter().collect();
        s.probe_chain(&c, true, &weights, &[], BUDGET)
            .unwrap_or_else(|e| panic!("{e}"));
        s.sync().unwrap();
    }
    let before = s.dataflow_stats().clone();
    queue(s, &c, o, &out, false);
    s.sync().unwrap_or_else(|e| panic!("{form:?}: {e}"));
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
        "{form:?}: packets and batches"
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

/// The negative control: unit 3 withholds its arrival after hop 2 of 8 (`kt` units). Polled
/// through `advance` (ttsim: cycles; silicon: wall time). `recovers`: after the cancel, the
/// session restores the tiles and the chain runs to today's bits (silicon); else (ttsim, which
/// cannot finish a wedged tile's recovery: ttsim-divergence row 69) the next chain is refused
/// with the tile named, never run on it.
fn withheld<T: tt_device::Transport>(
    s: &mut Session<T>,
    mut advance: impl FnMut(&mut Session<T>, u64),
    recovers: bool,
) {
    use tt_isa::dm::{self, Mover};
    use tt_kernels::channel::Stall;
    let kt = s.tiles().len().min(8);
    let hops = 8;
    let (unit, hop) = (3, 2);
    let o = operands(s, kt, hops, 3703);
    let (want, _) = traced_products(s, &o);
    let layout = Layout::plan(kt, hops, Form::Streamed, route()).unwrap();
    let units = s.probe_chain_prepare(&layout).unwrap();
    let out = poisoned(s, kt * 32);
    let mut c = chain(&layout, &units, &o, &out);
    c.withhold = Some((unit, hop));
    queue(s, &c, &o, &out, false);
    // Release `hop + 2` (hop 2's outputs) waits for every unit's arrival: one is never sent.
    let release = hop + 2;
    let coordinator = layout.arrival_wait(kt, release);
    let reader = layout.ready_wait(release);
    let stalls = |s: &mut Session<T>| {
        let nc = s.probe_unit_stalled(0, Mover::NC, coordinator).unwrap();
        let b: Vec<Option<Stall>> = (0..kt)
            .map(|u| s.probe_unit_stalled(u, Mover::B, reader).unwrap())
            .collect();
        (nc, b)
    };
    // Every mover reaches a credit wait long before the chain reaches the withheld one (on silicon
    // the first poll finds the coordinator at an earlier release, arrivals still landing): poll
    // until the counts stop at the withheld wait, keeping the last seen for the assertions.
    let at_withheld = |nc: &Option<Stall>, b: &[Option<Stall>]| {
        nc.is_some_and(|w| w.have == (kt * release - 1) as u32)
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
            word: layout.arrived as u32,
            have: (kt * release - 1) as u32,
            want: (kt * release) as u32,
        }),
        "the coordinator one arrival short"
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
        let got = persistent(s, &o, Form::Streamed);
        assert_eq!(first_difference(&got, &want), None, "after the cancel");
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
            for form in [Form::UpFront, Form::Streamed, Form::Pairs] {
                let got = persistent(s, &o, form);
                assert_eq!(
                    first_difference(&got, &want),
                    None,
                    "{form:?} differs from today's products"
                );
                assert_ne!(got, before, "{form:?}: the result is not x_7");
            }
            // Negative control: the handoffs carry the rows. Another chain's rows left in the packed
            // buffers, the same chain with no handoffs (each hop reads what its buffer holds) does
            // not reach x_8.
            let other = operands(s, kt, HOPS, 3709);
            assert_ne!(persistent(s, &other, Form::Streamed), want);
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
            for form in [Form::Streamed, Form::UpFront] {
                let got = persistent(s, &o, form);
                assert_eq!(first_difference(&got, &want), None, "{form:?}");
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
            for form in [Form::UpFront, Form::Streamed, Form::Pairs] {
                let got = persistent(s, &o, form);
                assert_eq!(first_difference(&got, &want), None, "{form:?}");
            }
        });
    }

    #[test]
    fn a_withheld_arrival_stalls_at_its_credit_wait_and_is_cancelled() {
        with_session(8, |s| withheld(s, |s, n| s.device().tick(n as u32), false));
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

    /// Every entry of every unit's lists: decoded as the tiles decode it, each on its own mover,
    /// every write or credit to a tile inside the chain's window; and the faults the checks exist for.
    #[test]
    fn the_chains_entries_are_admitted_and_their_faults_refused() {
        let kt = 12;
        let units = grid_units(kt);
        for form in [Form::UpFront, Form::Streamed, Form::Pairs] {
            let layout = Layout::plan(kt, HOPS, form, route()).unwrap();
            let mut weight = |h: u32| {
                let mut r = tref(2 + h);
                r.slot = TileFormat::BFP8.slot_bytes() as u32;
                r.ct = kt as u32;
                r
            };
            let mut x0 = tref(1);
            x0.slot = ACT.slot_bytes() as u32;
            x0.ct = kt as u32;
            let c = Chain {
                layout: &layout,
                units: &units,
                x0,
                packed: {
                    let mut p = tref(20);
                    p.slot = tt_isa::dm::TILE_SLOT as u32;
                    p
                },
                weights: (0..HOPS as u32).map(&mut weight).collect(),
                weight_format: TileFormat::BFP8,
                out: x0,
                route: route(),
                fidelity: Fidelity::HiFi2,
                withhold: None,
                handoff: true,
            };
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
                if matches!(e[0], op::WRITE_L1_MCAST | op::CREDIT) && !writes.admits(e) {
                    return Err("outside the window".into());
                }
                Ok(())
            };
            let mut lists = Vec::new();
            for job in c.jobs().unwrap().into_iter().chain(match form {
                Form::UpFront => c.load_jobs().unwrap(),
                _ => Vec::new(),
            }) {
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
                    check(e, *mover).unwrap_or_else(|why| panic!("{form:?}: {e:x?}: {why}"));
                    *counts.entry(e[0]).or_insert(0) += 1;
                    i += tt_isa::dm::record::len(e[0]).max(1);
                }
            }
            for kind in [
                op::WRITE_L1_MCAST,
                op::CREDIT,
                op::WAIT_CREDIT,
                op::COPY_WORDS,
                tt_isa::dm::record::READ_RUN,
                tt_isa::dm::record::SCATTER,
                tt_isa::dm::record::GATHER,
            ] {
                assert!(counts.contains_key(&kind), "{form:?}: no {kind:#x}");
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
            let (b, copy) = find(op::COPY_WORDS);
            let mut past = copy;
            past[2] = tt_isa::l1::LISTED.end as u32;
            for (what, e, mover) in [
                ("a row outside the window", outside, nc),
                ("a row onto a tile not the chain's", stranger, nc),
                ("a misaligned row", misaligned, nc),
                ("a credit of nothing", nothing, nc),
                ("a row multicast on B", row, Mover::B),
                ("a copy past the listed L1", past, b),
            ] {
                assert!(check(e, mover).is_err(), "{form:?}: {what} taken");
            }
        }
    }

    /// The tile's own refusals, sent raw past the host (a fresh mover each: a refused list stops
    /// the mover it was sent to): a row multicast whose rectangle holds its sender, a copy past
    /// the listed L1. And the chain's own shapes taken: a 32-byte row multicast in a run, a
    /// credit of minus a count to its own tile.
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
                        window: (top - 0x4000) as u64..top as u64,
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
            // Refused by the tile.
            let holding = dm::mcast_corners(me, peers[1]);
            for (what, e, mover, code) in [
                (
                    "a row multicast holding its sender",
                    [op::WRITE_L1_MCAST, holding, 0, row_to, row_from, 32, 0, 0],
                    Mover::NC,
                    dm::error::RANGE,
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
            // `n` simulator cycles' worth of waiting: a microsecond per 1,000.
            withheld(
                &mut s,
                |_, n| std::thread::sleep(std::time::Duration::from_micros(n / 1_000 + 1)),
                true,
            );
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

            let mut rows = Vec::new();
            for (form, handoff) in [
                (Form::UpFront, true),
                (Form::Streamed, true),
                (Form::Pairs, true),
                (Form::UpFront, false),
                (Form::Streamed, false),
            ] {
                let layout = Layout::plan(KT, HOPS, form, route()).unwrap();
                let units = s.probe_chain_prepare(&layout).unwrap();
                let out = poisoned(&mut s, d);
                let mut c = chain(&layout, &units, &o, &out);
                c.handoff = handoff;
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
                bounded_first_run(&mut s, one, &layout, &format!("{form:?} handoff {handoff}"));
                let (us, us_one) = slope(&mut s, one, many);
                if handoff {
                    // After the timing: the weights still where the load left them.
                    s.replay(one).unwrap();
                    s.sync().unwrap();
                    let got = bits(&mut s, &out);
                    assert_eq!(got, want, "{form:?}: x_8 differs from today's products");
                }
                let name = match (form, handoff) {
                    (Form::UpFront, true) => "one launch, weights up front",
                    (Form::Streamed, true) => "one launch, weights streamed (2-slot ring)",
                    (Form::Pairs, true) => "pairs with credits (streamed)",
                    (Form::UpFront, false) => "one launch, up front, no handoff (compute only)",
                    _ => "one launch, streamed, no handoff (compute only)",
                };
                println!(
                    "{name}: {us:.1} us a chain (a replay of one {us_one:.1} us), {:.2} us a hop{}",
                    us / HOPS as f64,
                    load_us.map_or(String::new(), |l| format!(
                        "; the load's replay {l:.1} us ({:.0} GB/s)",
                        bytes / (l * 1e3)
                    ))
                );
                rows.push(((form, handoff), us));
                for id in [one, many].into_iter().chain(load) {
                    s.release_trace(id).unwrap();
                }
                s.free(out).unwrap();
            }
            let at = |k: (Form, bool)| rows.iter().find(|r| r.0 == k).map(|r| r.1).unwrap();
            let floor = bytes_us.max(predicted(1));
            // The kill line (§12.4) on the one-launch forms; pairs with credits reported beside them,
            // never deciding it. The handoff is the chain less its compute-only probe.
            for (form, label) in [
                (Form::UpFront, "one launch, up front"),
                (Form::Streamed, "one launch, streamed"),
                (Form::Pairs, "pairs with credits"),
            ] {
                let chain_us = at((form, true));
                let compute = at((
                    if form == Form::Pairs {
                        Form::Streamed
                    } else {
                        form
                    },
                    false,
                ));
                let hop = chain_us / HOPS as f64;
                let handoff = (chain_us - compute) / HOPS as f64;
                println!(
                    "kill line, {label}: chain {chain_us:.1} us against 1.3 x max(bytes {bytes_us:.1}, \
                     predicted {:.1}) = {:.1} us: {}; a hop (the handoff, chain less compute) \
                     {handoff:.2} us against 5: {}; {hop:.2} us a hop with its K loop; {:.0} GB/s of weights; x{:.2} today's trace{}",
                    predicted(1),
                    1.3 * floor,
                    if chain_us > 1.3 * floor { "KILL" } else { "holds" },
                    if handoff > 5.0 { "KILL" } else { "holds" },
                    bytes / (chain_us * 1e3),
                    base / chain_us,
                    if form == Form::Pairs { " (does not decide)" } else { "" }
                );
            }
        }) {
            panic!("{e}");
        }
    }
}
