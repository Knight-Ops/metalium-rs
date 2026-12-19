//! A development experiment, not a shipped path: a chain of dependent one-row products as one
//! persistent list a unit (`docs/plans/per-run-overhead.md` §12.4; gate `step370_persistent_chain`).
//!
//! `x_{i+1} = x_i . W_i` for `hops` square weights of `kt` tiles a side, `x_0` a BF16 row (each
//! hop's result rounded to BF16 as the decode product's) or an F32 one (each result F32: the form
//! ttsim runs, which refuses a BF16 result's pack). Unit `u` owns output column tile `u` of every
//! hop (`kt` units). Each hop on each unit is one batch of the
//! streaming scheduler (`session::streaming_segments`): a gather on RISCV B, a kernel on the roles
//! (`matmul::matmul_kernel_as`, `K` whole in `Dst`, ascending, as the decode product's), a scatter
//! on RISCV NC. In the [`Form::UpFront`] and [`Form::Streamed`] forms every hop's batch joins one
//! packet (one `PAIR`, one `LAUNCH`) a unit; [`Form::Pairs`] puts each hop in its own packet, the
//! shape H4's edge credits had.
//!
//! Only the activation hops between units:
//! - Each unit holds `x_i` packed `[kt, 32]` ([`crate::tensor::pack_row`]'s layout) in one of two
//!   buffers, [`Layout::packed`]; hop `i` reads buffer `i % 2`.
//! - Hop `i`'s output tile lands in the unit's own output slot. Its NC multicasts the row's two
//!   face rows (32 bytes each in BF16, 64 in F32; [`tt_isa::dm::op::WRITE_L1_MCAST`], NoC #1) into
//!   row `u` of buffer `(i + 1) % 2` on every other unit, then credits the coordinator's (unit 0's) `arrived` word.
//!   The unit's own row is copied by its B (`COPY_WORDS`) at the next hop's gather.
//! - The coordinator's NC waits for every unit's arrival, raises its own `ready` word and
//!   multicasts the word into every other unit's: a barrier-shaped handoff with data.
//! - Before hop `i >= 1` each unit's B waits for `ready` to reach `i + 1`.
//! - A start handshake (every unit arrives once before its first multicast, released as
//!   `ready = 1`) makes a chain safe right after another: no unit writes buffer 1 while a unit of
//!   the chain before still reads it.
//! - The last hop writes its tile to the result in GDDR, and each unit takes its words back to
//!   zero by a credit of minus their count (the coordinator's `arrived` may already hold the next
//!   chain's first arrivals: a decrement keeps them).
//!
//! Three handoffs ([`Handoff`]): the above, every unit multicasting its row ([`Handoff::Mesh`],
//! design 1); every unit writing its row into the coordinator's next packed row, which the
//! coordinator then multicasts whole with the release ([`Handoff::Root`], design 2); and the
//! same through a gatherer a grid row ([`Handoff::Tree`], design 2b), each gatherer forwarding its
//! row's rows to the coordinator. In designs 2 and 2b no unit copies its own row: the release's
//! multicast carries every row, and a writer's row to its own tile is a loopback `WRITE_L1`.
//!
//! Weights: [`Form::UpFront`] reads every hop's slice into its own slots first ([`Chain::load_jobs`],
//! an op of its own, timed apart); [`Form::Streamed`] and [`Form::Pairs`] read hop `i`'s slice in
//! hop `i`'s gather into a ring of two slots, B a batch ahead of the roles.

use std::ops::Range;
use std::sync::Arc;

use tt_isa::dm::record::{self, TensorRef};
use tt_isa::dm::{mcast_corners, op, MCAST_RUN_ACKS, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;

use crate::l1::{BufferSpec, Kind, Requirements};
use crate::matmul::{self, Fidelity, LiveRows, MatmulSemaphores, OutputTile, SrcRoute};
use crate::runtime::SemaphoreInit;
use crate::tensor::{Job, Result, Step, TensorError};

/// How a chain is laid out in packets and where its weights come from.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Form {
    /// One packet a unit; every hop's weight slice in its own slots, read by [`Chain::load_jobs`] first.
    UpFront,
    /// One packet a unit; hop `i`'s slice read into a two-slot ring in hop `i`'s gather.
    Streamed,
    /// [`Form::Streamed`]'s weights, each hop a packet of its own (H4's shape): every hop pays a
    /// packet's start, launch and join.
    Pairs,
}

/// How a hop's rows reach every unit.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Handoff {
    /// Design 1: each unit multicasts its row into every other unit's next packed row, then
    /// credits the coordinator, whose release is a multicast of one word.
    Mesh,
    /// Design 2, gather to root: each unit writes its row into the coordinator's next packed row
    /// (`WRITE_L1`, NoC #1) and credits it; the coordinator multicasts the whole row, then the
    /// release word.
    Root,
    /// Design 2b, a two-level gather: each unit writes its row to its grid row's gatherer (its
    /// lowest-numbered unit) and credits it; each gatherer forwards its units' rows to the
    /// coordinator and credits it once; the coordinator releases as [`Handoff::Root`]'s.
    Tree,
}

/// A credit wait a withheld arrival holds, and the count it is held at.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Held {
    /// The unit whose NC waits.
    pub unit: usize,
    pub wait: [u32; 8],
    pub word: u32,
    pub have: u32,
    pub want: u32,
}

/// A chain's L1 on every unit (the same addresses on each).
#[derive(Clone, Debug)]
pub struct Layout {
    pub form: Form,
    /// `K` tiles (and units).
    pub kt: usize,
    pub hops: usize,
    /// The two packed rows, each `kt.div_ceil(32)` tile slots.
    pub packed: [u64; 2],
    /// The weight slots: one a hop ([`Form::UpFront`]) or a ring of two.
    pub weights: Vec<u64>,
    /// Bytes of a weight tile's slot.
    pub b_slot: u64,
    /// Bytes of a face row of the activation (`tensor::packed_row_bytes`): 32 in BF16, 64 in F32.
    pub row_bytes: u64,
    /// Each parity's output tile slot.
    pub out: [u64; 2],
    /// The release word on every unit, and the arrivals' word on the coordinator.
    pub ready: u64,
    pub arrived: u64,
    /// A gatherer's count of its grid row's arrivals ([`Handoff::Tree`]).
    pub gathered: u64,
    sems: MatmulSemaphores,
    init: Vec<SemaphoreInit>,
}

impl Layout {
    /// Plan a chain of `hops` products of `kt` tiles a side, `B` in `route`'s format, in the data
    /// arena ([`crate::l1::arena`]).
    pub fn plan(kt: usize, hops: usize, form: Form, route: SrcRoute) -> Result<Layout> {
        if kt == 0 || hops < 2 {
            return Err(TensorError::Shape(format!(
                "a chain of {hops} hops of {kt} tiles"
            )));
        }
        if !matches!(route.packed_a(), None | Some(TileFormat::BF16)) || route.packed_b().is_none()
        {
            return Err(TensorError::Shape(format!(
                "a chain's activation is BF16 or F32 and its weights packed, not {route:?}"
            )));
        }
        let b_slot = route.b_slot();
        let rows = kt.div_ceil(32) as u64 * TILE_SLOT;
        let mut req = Requirements::new(1);
        let scratch = |req: &mut Requirements, name, bytes| req.scratch(name, bytes, 64, 0..1);
        let packed = [
            scratch(&mut req, "chain packed row 0", rows),
            scratch(&mut req, "chain packed row 1", rows),
        ];
        let slots = match form {
            Form::UpFront => hops,
            Form::Streamed | Form::Pairs => 2,
        };
        let weights: Vec<_> = (0..slots)
            .map(|_| scratch(&mut req, "chain weight slice", kt as u64 * b_slot))
            .collect();
        let out = [
            scratch(&mut req, "chain out 0", TILE_SLOT),
            scratch(&mut req, "chain out 1", TILE_SLOT),
        ];
        let word = |req: &mut Requirements, name| {
            req.buffer(BufferSpec {
                name,
                bytes: 16,
                align: 16,
                live: 0..1,
                kind: Kind::Credit,
            })
        };
        let ready = word(&mut req, "chain ready");
        let arrived = word(&mut req, "chain arrived");
        let gathered = word(&mut req, "chain gathered");
        let sems = MatmulSemaphores::declare(&mut req, 0..1);
        let plan = req
            .plan(crate::l1::arena())
            .map_err(|e| TensorError::Shape(format!("a chain's L1: {e}")))?;
        Ok(Layout {
            form,
            kt,
            hops,
            packed: packed.map(|b| plan.addr(b)),
            weights: weights.into_iter().map(|b| plan.addr(b)).collect(),
            b_slot,
            row_bytes: route.packed_row_bytes(),
            out: out.map(|b| plan.addr(b)),
            ready: plan.addr(ready),
            arrived: plan.addr(arrived),
            gathered: plan.addr(gathered),
            sems: MatmulSemaphores::planned(&plan, sems),
            init: plan.semaphore_init(),
        })
    }

    /// Hop `hop`'s weight slots.
    pub fn weight_slot(&self, hop: usize) -> u64 {
        self.weights[hop % self.weights.len()]
    }

    /// What peers write on a unit: both packed rows and both words.
    pub fn window(&self) -> Range<u64> {
        let rows = self.kt.div_ceil(32) as u64 * TILE_SLOT;
        let spans = [
            (self.packed[0], rows),
            (self.packed[1], rows),
            (self.ready, 16),
            (self.arrived, 16),
            (self.gathered, 16),
        ];
        let lo = spans.iter().map(|s| s.0).min().unwrap();
        let hi = spans.iter().map(|s| s.0 + s.1).max().unwrap();
        lo..hi
    }

    /// Where unit `u`'s output row lands in packed buffer `buffer`: face row `face` (0 or 1) of
    /// `K` tile `u` ([`matmul::packed_a_pairs_from`]'s layout, past the slot's header).
    pub fn row_at(&self, buffer: usize, u: usize, face: u64) -> u64 {
        let r = (u % 32) as u64;
        self.packed[buffer]
            + (u / 32) as u64 * TILE_SLOT
            + TILE_DATA
            + (r / 16) * 2 * self.face_bytes()
            + (r % 16) * self.row_bytes
            + face * self.face_bytes()
    }

    /// Bytes from a tile's face `(r, 0)` to its face `(r, 1)`: sixteen face rows.
    pub fn face_bytes(&self) -> u64 {
        16 * self.row_bytes
    }

    /// The words the session zeroes before a chain: `ready`, `arrived`, `gathered`.
    pub fn words(&self) -> [u32; 3] {
        [self.ready as u32, self.arrived as u32, self.gathered as u32]
    }

    /// The span of packed buffer `buffer` the rows of `units` units occupy, from the first's face
    /// row past its header to the end of the last's second face row: what
    /// [`Handoff::Root`]'s release multicasts.
    pub fn rows_span(&self, buffer: usize, units: usize) -> Range<u64> {
        self.packed[buffer] + TILE_DATA..self.row_at(buffer, units - 1, 1) + self.row_bytes
    }

    /// The coordinator's wait for every arrival before release `k` (1: the start handshake;
    /// `i + 2`: hop `i`'s outputs), `units` arriving each time ([`Handoff::Mesh`]; for every
    /// design, [`Chain::release_wait`]).
    pub fn arrival_wait(&self, units: usize, release: usize) -> [u32; 8] {
        [
            op::WAIT_CREDIT,
            self.arrived as u32,
            (units * release) as u32,
            0,
            0,
            0,
            0,
            0,
        ]
    }

    /// A unit's wait for release `k`.
    pub fn ready_wait(&self, release: usize) -> [u32; 8] {
        [
            op::WAIT_CREDIT,
            self.ready as u32,
            release as u32,
            0,
            0,
            0,
            0,
            0,
        ]
    }

    /// Bytes of weights each unit holds at once.
    pub fn weight_bytes(&self) -> u64 {
        self.weights.len() as u64 * self.kt as u64 * self.b_slot
    }
}

/// One chain's operands, as its jobs name them.
pub struct Chain<'a> {
    pub layout: &'a Layout,
    /// Unit `u`'s tile, as the session names it: `layout.kt` of them, unit 0 the coordinator.
    pub units: &'a [(u8, u8)],
    /// `x_0` (`[1, K]`, BF16 or F32 as the route's `A`): the gathers' `A`, which they do not read.
    pub x0: TensorRef,
    /// `x_0` packed `[kt, 32]` (`tensor::pack_row`), read into packed buffer 0.
    pub packed: TensorRef,
    /// Each hop's weight (`[K, K]`, packed), and its format.
    pub weights: Vec<TensorRef>,
    pub weight_format: TileFormat,
    /// The result `x_hops` (`[1, K]`, the activation's element).
    pub out: TensorRef,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// A negative control: unit `.0` withholds its arrival after hop `.1`.
    pub withhold: Option<(usize, usize)>,
    /// `false`, a timing probe: no activation hops (no waits, copies, multicasts or credits), so
    /// each unit runs its products on whatever its packed rows hold. **The result is wrong**; only
    /// its time means anything: the chain's compute without its handoffs.
    pub handoff: bool,
    /// The handoff's design.
    pub design: Handoff,
    /// `false`, a timing probe of designs 2 and 2b: the coordinator's release carries no rows
    /// (only the word), so the chain times its gathers and releases without the data multicast.
    /// **The result is wrong.**
    pub release_rows: bool,
}

impl Chain<'_> {
    /// The units' groups and each group's gatherer (its first, the lowest-numbered): one group
    /// gathered by the coordinator ([`Handoff::Root`]), or a group a grid row ([`Handoff::Tree`]).
    /// [`Handoff::Mesh`] gathers nothing: each unit its own group.
    pub fn groups(&self) -> Vec<Vec<usize>> {
        let units = self.layout.kt;
        match self.design {
            Handoff::Mesh => (0..units).map(|u| vec![u]).collect(),
            Handoff::Root => vec![(0..units).collect()],
            Handoff::Tree => {
                let mut rows: Vec<(u8, Vec<usize>)> = Vec::new();
                for (u, &(_, y)) in self.units.iter().enumerate().take(units) {
                    match rows.iter_mut().find(|r| r.0 == y) {
                        Some(r) => r.1.push(u),
                        None => rows.push((y, vec![u])),
                    }
                }
                rows.into_iter().map(|r| r.1).collect()
            }
        }
    }

    /// Arrivals the coordinator counts a hop: every unit ([`Handoff::Mesh`]); its own group's
    /// units and one a further group (designs 2 and 2b).
    fn per_hop(&self) -> usize {
        match self.design {
            Handoff::Mesh => self.layout.kt,
            _ => {
                let groups = self.groups();
                groups[0].len() + groups.len() - 1
            }
        }
    }

    /// The coordinator's wait before release `k` (1: the start handshake, every unit arriving;
    /// `i + 2`: hop `i`'s outputs).
    pub fn release_wait(&self, k: usize) -> [u32; 8] {
        let target = self.layout.kt + self.per_hop() * (k - 1);
        [
            op::WAIT_CREDIT,
            self.layout.arrived as u32,
            target as u32,
            0,
            0,
            0,
            0,
            0,
        ]
    }

    /// Where [`Chain::withhold`]'s missing arrival holds the chain: the waiting NC (the
    /// coordinator's, or the withholding unit's gatherer's) one arrival short. Every unit's B
    /// then waits at `layout.ready_wait(hop + 2)`, one release short.
    pub fn held(&self) -> Option<Held> {
        let (u, hop) = self.withhold?;
        let l = self.layout;
        let group = self.groups().into_iter().find(|g| g.contains(&u))?;
        let (unit, wait) = if group[0] == 0 || self.design == Handoff::Mesh {
            (0, self.release_wait(hop + 2))
        } else {
            let want = group.len() * (hop + 1);
            (
                group[0],
                [
                    op::WAIT_CREDIT,
                    l.gathered as u32,
                    want as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )
        };
        Some(Held {
            unit,
            wait,
            word: wait[1],
            have: wait[2] - 1,
            want: wait[2],
        })
    }

    fn check(&self) -> Result<()> {
        let l = self.layout;
        if self.units.len() != l.kt || self.weights.len() != l.hops {
            return Err(TensorError::Shape(format!(
                "a chain of {} hops over {} tiles: {} units, {} weights",
                l.hops,
                l.kt,
                self.units.len(),
                self.weights.len()
            )));
        }
        if let Some((u, hop)) = self.withhold {
            if u >= l.kt || hop + 1 >= l.hops {
                return Err(TensorError::Shape(format!(
                    "no arrival of unit {u} after hop {hop} to withhold"
                )));
            }
        }
        Ok(())
    }

    /// The gather of hop `hop`'s weight slice for unit `u` into `at`: `B`'s column tile `u`, its
    /// `kt` tiles at `at + kk * b_slot` (the decode product's `GATHER`, `A` resident).
    fn weight_gather(&self, hop: usize, u: usize, at: u64) -> Result<Vec<[u32; 8]>> {
        let l = self.layout;
        let a_format = record::gather_a_format(self.route.src_formats().a);
        let b_format = record::gather_b_format(self.weight_format.l1());
        let (Some(a_format), Some(b_format)) = (a_format, b_format) else {
            return Err(TensorError::Shape(format!(
                "a chain's weights in {:?}: no gather reads them",
                self.weight_format
            )));
        };
        let flags = (l.kt as u32) << 8
            | record::GATHER_A_RESIDENT
            | record::GATHER_STREAM
            | a_format
            | b_format;
        let (a, mut b) = (self.x0.encode(), self.weights[hop].encode());
        if self.weights[hop].col_tiles != 0 {
            b[0][4] |= record::REF_L1_BY_COLUMN;
        }
        Ok(vec![
            [
                record::GATHER,
                flags,
                l.packed[hop % 2] as u32,
                at as u32,
                0,
                1,
                u as u32,
                1,
            ],
            a[0],
            a[1],
            b[0],
            b[1],
        ])
    }

    /// The kernel of hop `hop`: `K` whole in `Dst`, ascending, `A` the packed row of its parity,
    /// packed as the decode product's result (BF16 for a BF16 activation, else F32) into the
    /// output slot of its parity.
    fn kernel(&self, hop: usize) -> Step {
        let l = self.layout;
        let b = l.weight_slot(hop);
        let outputs = [OutputTile {
            pairs: (0..l.kt).map(|kk| (0, b + kk as u64 * l.b_slot)).collect(),
            out: l.out[hop % 2] + TILE_DATA,
        }];
        let outputs = matmul::packed_a_pairs_from(
            &outputs,
            l.packed[hop % 2],
            0,
            0,
            self.route.packed_row_bytes(),
        );
        let (roles, mop) = matmul::matmul_kernel_as(
            &outputs,
            l.sems,
            self.route.src_formats(),
            self.fidelity,
            false,
            false,
            LiveRows::for_last(1, 1),
            match self.route.packed_a() {
                Some(_) => crate::tensor::bf16_result(),
                None => crate::sfpu::kernel::Out::Fp32,
            },
        );
        Step::Kernel {
            roles: Arc::new(roles),
            init: l.init.clone(),
            mop: Box::new(mop),
            loops: Default::default(),
            half: Some((hop % 2) as u8),
        }
    }

    /// Every unit's job: [`Form`]'s packets of `hops` batches.
    pub fn jobs(&self) -> Result<Vec<Job>> {
        self.check()?;
        let l = self.layout;
        let units = l.kt;
        // One program a hop, shared by every unit (the addresses are the same on each); a ring's
        // two parities.
        let programs = match l.form {
            Form::UpFront => l.hops,
            Form::Streamed | Form::Pairs => 2,
        };
        let kernels: Vec<Step> = (0..programs).map(|hop| self.kernel(hop)).collect();
        let kernel = |hop: usize| kernels[hop % programs].clone();
        let xy = |(x, y): (u8, u8)| (x as u32, y as u32);
        let coordinator = xy(self.units[0]);
        let credit = |at: (u32, u32), word: u64, value: u32| {
            [op::CREDIT, at.0, at.1, word as u32, value, 0, 0, 0]
        };
        let mut jobs = Vec::with_capacity(units);
        for u in 0..units {
            let me = xy(self.units[u]);
            let others: Vec<(u8, u8)> = (0..units)
                .filter(|&v| v != u)
                .map(|v| self.units[v])
                .collect();
            let rects = crate::residency::rectangles(&others);
            let mcast = |to: u64, from: u64, len: u64, run: bool| {
                rects
                    .iter()
                    .enumerate()
                    .map(|(k, &(s, e))| {
                        let last = !run && k + 1 == rects.len();
                        [
                            op::WRITE_L1_MCAST,
                            mcast_corners(s, e),
                            0,
                            to as u32,
                            from as u32,
                            len as u32,
                            if last { 0 } else { MCAST_RUN_ACKS },
                            0,
                        ]
                    })
                    .collect::<Vec<_>>()
            };
            // The coordinator's release `k`: every arrival, (designs 2 and 2b, from hop `k - 2`'s
            // outputs) the next packed row's rows sent, its own word raised, the word sent.
            let release = |k: usize| {
                let mut out = vec![self.release_wait(k)];
                if k >= 2 && self.design != Handoff::Mesh && self.release_rows {
                    let span = l.rows_span((k - 1) % 2, units);
                    out.extend(mcast(span.start, span.start, span.end - span.start, false));
                }
                out.push(credit(coordinator, l.ready, 1));
                out.extend(mcast(l.ready, l.ready, 16, false));
                out
            };
            let groups = self.groups();
            let group = groups
                .iter()
                .find(|g| g.contains(&u))
                .expect("every unit's");
            let gatherer = group[0];
            let to_gatherer = xy(self.units[gatherer]);
            let gather_word = if gatherer == 0 { l.arrived } else { l.gathered };
            // A row's rows of buffer `next` from this (gatherer's) tile to the coordinator's: one
            // write a face of each run of units within sixteen rows of a tile.
            let forward = |next: usize| {
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for &v in group {
                    match runs.last_mut() {
                        Some(r) if r.1 + 1 == v && r.0 / 16 == v / 16 => r.1 = v,
                        _ => runs.push((v, v)),
                    }
                }
                let mut out = Vec::new();
                for (a, b) in runs {
                    for face in 0..2 {
                        let at = l.row_at(next, a, face) as u32;
                        let len = ((b - a + 1) as u64 * l.row_bytes) as u32;
                        out.push([
                            op::WRITE_L1,
                            coordinator.0,
                            coordinator.1,
                            at,
                            at,
                            len,
                            0,
                            0,
                        ]);
                    }
                }
                out
            };
            let mut job = Vec::with_capacity(4 * l.hops);
            for hop in 0..l.hops {
                let mut gather = Vec::new();
                if hop == 0 {
                    let packed = self.packed.encode();
                    gather.extend([
                        [
                            record::READ_RUN,
                            0,
                            l.kt.div_ceil(32) as u32,
                            l.packed[0] as u32,
                            0,
                            1,
                            0,
                            0,
                        ],
                        packed[0],
                        packed[1],
                    ]);
                }
                if l.form != Form::UpFront {
                    gather.extend(self.weight_gather(hop, u, l.weight_slot(hop))?);
                }
                if hop > 0 && self.handoff {
                    // Every row of `x_hop` has landed, this unit's own too: its row copied in
                    // (design 1; in 2 and 2b the release's multicast carried it).
                    gather.push(l.ready_wait(hop + 1));
                    for face in (0..2).filter(|_| self.design == Handoff::Mesh) {
                        gather.push([
                            op::COPY_WORDS,
                            (l.out[(hop - 1) % 2] + TILE_DATA + face * l.face_bytes()) as u32,
                            l.row_at(hop % 2, u, face) as u32,
                            (l.row_bytes / 4) as u32,
                            4,
                            4,
                            0,
                            0,
                        ]);
                    }
                }
                let mut scatter = Vec::new();
                if hop + 1 < l.hops && !self.handoff {
                    // No hop: nothing leaves the unit.
                } else if hop + 1 < l.hops {
                    if hop == 0 {
                        // The start handshake: every unit of the chain before has finished.
                        scatter.push(credit(coordinator, l.arrived, 1));
                        if u == 0 {
                            scatter.extend(release(1));
                        } else {
                            scatter.push(l.ready_wait(1));
                        }
                    }
                    let next = (hop + 1) % 2;
                    let from = l.out[hop % 2] + TILE_DATA;
                    let arrives = self.withhold != Some((u, hop));
                    if self.design == Handoff::Mesh {
                        scatter.extend(mcast(l.row_at(next, u, 0), from, l.row_bytes, true));
                        scatter.extend(mcast(
                            l.row_at(next, u, 1),
                            from + l.face_bytes(),
                            l.row_bytes,
                            false,
                        ));
                        if arrives {
                            scatter.push(credit(coordinator, l.arrived, 1));
                        }
                    } else {
                        // The row to the gatherer (a loopback on the gatherer itself), then
                        // the credit, which waits for the writes' acknowledgements.
                        for face in 0..2 {
                            scatter.push([
                                op::WRITE_L1,
                                to_gatherer.0,
                                to_gatherer.1,
                                l.row_at(next, u, face) as u32,
                                (from + face * l.face_bytes()) as u32,
                                l.row_bytes as u32,
                                0,
                                0,
                            ]);
                        }
                        if arrives {
                            scatter.push(credit(to_gatherer, gather_word, 1));
                        }
                        if u == gatherer && u != 0 {
                            // The row's rows gathered: forwarded, and one arrival for them all.
                            scatter.push([
                                op::WAIT_CREDIT,
                                l.gathered as u32,
                                (group.len() * (hop + 1)) as u32,
                                0,
                                0,
                                0,
                                0,
                                0,
                            ]);
                            scatter.extend(forward(next));
                            scatter.push(credit(coordinator, l.arrived, 1));
                        }
                    }
                    if u == 0 {
                        scatter.extend(release(hop + 2));
                    }
                } else {
                    let out = self.out.encode();
                    scatter.extend([
                        [
                            record::SCATTER,
                            (l.out[hop % 2] + TILE_DATA) as u32,
                            TILE_SLOT as u32,
                            0,
                            1,
                            u as u32,
                            1,
                            0,
                        ],
                        out[0],
                        out[1],
                    ]);
                    // Every word back to zero: `ready` reached `hops`, `arrived` `units x hops`.
                    if self.handoff {
                        scatter.push(credit(me, l.ready, (l.hops as u32).wrapping_neg()));
                    }
                    if u == 0 && self.handoff {
                        let total = units + self.per_hop() * (l.hops - 1);
                        scatter.push(credit(me, l.arrived, (total as u32).wrapping_neg()));
                    }
                    if u == gatherer && u != 0 && self.handoff && self.design == Handoff::Tree {
                        let total = group.len() * (l.hops - 1);
                        scatter.push(credit(me, l.gathered, (total as u32).wrapping_neg()));
                    }
                }
                if l.form == Form::Pairs && hop > 0 {
                    // A list between two blocks ends the packet: each hop its own.
                    job.push(Step::List {
                        what: "chain packet break",
                        entries: vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]],
                    });
                }
                job.push(Step::List {
                    what: "chain gather",
                    entries: gather,
                });
                job.push(kernel(hop));
                job.push(Step::List {
                    what: "chain scatter",
                    entries: scatter,
                });
            }
            jobs.push(job);
        }
        Ok(jobs)
    }

    /// [`Form::UpFront`]'s weights: every hop's slice into its slots, one list a unit.
    pub fn load_jobs(&self) -> Result<Vec<Job>> {
        self.check()?;
        let l = self.layout;
        if l.form != Form::UpFront {
            return Err(TensorError::Shape(
                "only an up-front chain loads its weights first".into(),
            ));
        }
        (0..l.kt)
            .map(|u| {
                let mut entries = Vec::new();
                for hop in 0..l.hops {
                    entries.extend(self.weight_gather(hop, u, l.weight_slot(hop))?);
                }
                Ok(vec![Step::List {
                    what: "chain weights",
                    entries,
                }])
            })
            .collect()
    }

    /// The serialisation probe: on each of the first `senders` units, one batch (the chain's
    /// first hop's gather and kernel) whose scatter is `rounds` rounds of design 1's row
    /// multicast (its two face rows over the rectangles of every other unit of the chain, an
    /// acknowledgement run) into its row of packed buffer 1. Data movement only: the rows land
    /// where a chain's next hop would read them, and nothing reads them. The time a round is the
    /// slope over `rounds`.
    pub fn mcast_rounds_jobs(&self, senders: usize, rounds: usize) -> Result<Vec<Job>> {
        self.check()?;
        let l = self.layout;
        if senders == 0 || senders > l.kt || rounds == 0 {
            return Err(TensorError::Shape(format!(
                "{rounds} rounds of {senders} senders over {} units",
                l.kt
            )));
        }
        let kernel = self.kernel(0);
        (0..senders)
            .map(|u| {
                let others: Vec<(u8, u8)> = (0..l.kt)
                    .filter(|&v| v != u)
                    .map(|v| self.units[v])
                    .collect();
                let rects = crate::residency::rectangles(&others);
                let from = l.out[0] + TILE_DATA;
                let mut scatter = Vec::new();
                for _ in 0..rounds {
                    for face in 0..2u64 {
                        for (k, &(a, b)) in rects.iter().enumerate() {
                            let last = face == 1 && k + 1 == rects.len();
                            scatter.push([
                                op::WRITE_L1_MCAST,
                                mcast_corners(a, b),
                                0,
                                l.row_at(1, u, face) as u32,
                                (from + face * l.face_bytes()) as u32,
                                l.row_bytes as u32,
                                if last { 0 } else { MCAST_RUN_ACKS },
                                0,
                            ]);
                        }
                    }
                }
                let mut gather = Vec::new();
                let packed = self.packed.encode();
                gather.extend([
                    [
                        record::READ_RUN,
                        0,
                        l.kt.div_ceil(32) as u32,
                        l.packed[0] as u32,
                        0,
                        1,
                        0,
                        0,
                    ],
                    packed[0],
                    packed[1],
                ]);
                if l.form != Form::UpFront {
                    gather.extend(self.weight_gather(0, u, l.weight_slot(0))?);
                }
                Ok(vec![
                    Step::List {
                        what: "chain gather",
                        entries: gather,
                    },
                    kernel.clone(),
                    Step::List {
                        what: "chain scatter",
                        entries: scatter,
                    },
                ])
            })
            .collect()
    }
}
