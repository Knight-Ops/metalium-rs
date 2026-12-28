//! A dense product whose partials never leave `Dst` (`docs/learnings/performance-log.md`, "Weight
//! streaming"): for each subblock of at most `2 x 4` result tiles a unit runs all of its `K`, and
//! packs once. `A`'s strip (one or two tile rows by the unit's `K`) stays in its L1 for the whole
//! product; `B`'s columns pass by in chunks of `kq` `K` tiles, each read by one unit of a group
//! and multicast to the rest.
//!
//! **`K` in parts.** Where a strip of all of `K` does not fit L1, `K` is cut over units: the unit of
//! one part packs a subblock's FP32 partial and writes it into the L1 of the unit of the next, which
//! loads it into `Dst` before its first chunk. So every result takes its `K` tiles in
//! ascending order, on the FP32 accumulator, whichever units run it: the bits are the blocked
//! product's at the same fidelity (ADR 0005).
//!
//! **A subblock is all of `Dst`** (full sync, eight FP32 tiles): the packer has it for one pack a
//! subblock, once in `K` tiles, so a second half would hide nothing worth its tiles, while two
//! rows halve the `B` tiles a pair the stream must bring. A `K` step holds `A`'s first tile in
//! `SrcB` while `B`'s `w` tiles pass through `SrcA`, then `A`'s second while they pass back: the tile
//! at the turn is unpacked once for both.

use super::*;
use crate::code::Loop;
use crate::l1::{Buf, Plan, Requirements, Sem};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Step, TensorError, Work};
use std::sync::Arc;
use tt_isa::dm::{credit_word, op, record, TILE_DATA, TILE_SLOT};

/// The most result columns of a subblock.
pub const WIDTH: usize = 4;
/// The most result rows of a subblock, and so of a unit's strip of `A`.
pub const ROWS: usize = 2;
/// The most units a strip's `K` is cut over.
pub const PARTS: usize = 4;
/// The fewest strips [`choose`] streams for, a unit each: fewer share a read too little.
const STRIPS: usize = 8;
/// The most chunks a subblock [`choose`] takes: all of one subblock's lists go in one.
const CHUNKS: usize = 12;

/// Products this process has built as streams: what a gate reads to know one was.
static BUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many products [`jobs`] has built in this process.
pub fn built() -> u64 {
    BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gate's negative control: each multicast of a chunk lands one `B` tile past its slot.
static MISROUTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a stream's chunks land one tile past their slots (a gate's negative control: the
/// product must then differ). Read as an op is built.
#[doc(hidden)]
pub fn probe_misroute(on: bool) {
    MISROUTE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// What a stream leaves out or does twice, for a timing bound. Without its reads or its multicasts the
/// product is **wrong** and only its time means anything; the rest keep its bits. Every credit and
/// handshake stays. Read as an op is built (`silicon_probe_weight_stream`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
    /// A sender's chunks (with [`Feed::Own`], every unit's) not read from GDDR.
    pub no_read: bool,
    /// A sender's chunks not multicast; the word that says they are there still is.
    pub no_data: bool,
    /// Only every other chunk treated so: a sender's cost a chunk halved, with both of the above.
    pub alternate: bool,
    /// Batches that do nothing after each chunk's: what a launch and the roles' meeting cost.
    pub empty: u8,
    /// Each chunk's kernel in two, over the same slot: a boundary without a sender's part.
    pub cut: bool,
    /// The unpack and math roles' setup only at a subblock's first kernel.
    pub no_setup: bool,
}

impl Probe {
    fn skips(self, what: bool, chunk: usize) -> bool {
        what && !(self.alternate && chunk % 2 == 0)
    }
}

static PROBE: std::sync::Mutex<Probe> = std::sync::Mutex::new(Probe {
    no_read: false,
    no_data: false,
    alternate: false,
    empty: 0,
    cut: false,
    no_setup: false,
});

/// Build the streams from now on with `p` left out, process-wide.
#[doc(hidden)]
pub fn probe(p: Probe) {
    *PROBE.lock().unwrap() = p;
}

/// Unpack role: each strip row's `A` tile, each column's `B` tile (bases), and their `K` steps.
const A_GPR: [u32; ROWS] = [28, 29];
const B_GPR: [u32; WIDTH] = [30, 31, 32, 33];
const A_STEP: u32 = 34;
const B_STEP: u32 = 35;
const PARTIAL: u32 = 36;
const SLOT: u32 = 37;
/// Pack role.
const OUT: u32 = 28;
const OUT_STEP: u32 = 29;
const DST: u32 = 30;

/// One chunk of a subblock, as its programs need it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ChunkCode {
    rows: usize,
    cols: usize,
    count: usize,
    /// The chunk's `A` tile `(0, 0)`: row-major, `laid` tiles a row.
    a_at: u64,
    b_at: u64,
    /// The `K` tiles the chunk's operands are laid with: `count`, unless [`Probe::cut`].
    laid: usize,
    /// `B`'s tiles in the chunk by column (`laid` a column), else by row.
    b_by_column: bool,
    /// The roles' setup written: not where [`Probe::no_setup`] leaves the last kernel's.
    setup: bool,
    /// The subblock's first chunk: `Dst` cleared, or loaded with the partial at this address.
    first: Option<Option<u64>>,
    /// Its last: packed as this at this address.
    last: Option<(Out, u64)>,
}

struct Sems {
    pack: MatmulSemaphores,
    cleared: Semaphore,
    loaded: Semaphore,
}

/// `Dst`'s first row of a subblock's tile `(r, t)`.
fn row_of(r: usize, t: usize) -> u32 {
    ((r * WIDTH + t) as u32) * TILE_DST_ROWS
}

/// The columns of a strip row in the order a `K` step takes them: there, then back.
fn columns(r: usize, cols: usize) -> Vec<usize> {
    if r % 2 == 0 {
        (0..cols).collect()
    } else {
        (0..cols).rev().collect()
    }
}

/// `step` `times` over, its own loops lowered: a step written out first (which records what it
/// replays) and the rest one loop of the runner's.
fn repeated(code: &mut crate::code::Code, step: Vec<Item>, times: usize) {
    let words = |n: usize| {
        let items: Vec<Item> = (0..n).flat_map(|_| step.iter().cloned()).collect();
        crate::loops::lower_with(&items, false).words
    };
    let one = words(1);
    if times <= 2 {
        code.ins.extend(words(times));
        return;
    }
    let two = words(2);
    let rest = two
        .strip_prefix(&one[..])
        .expect("a step's own words first");
    code.ins.extend(&one);
    let start = code.ins.len() as u32;
    code.ins.extend(rest);
    code.loops.push(Loop {
        start,
        len: rest.len() as u32,
        count: times as u32 - 1,
    });
}

fn chunk_roles(
    c: &ChunkCode,
    sems: &Sems,
    route: SrcRoute,
    fidelity: Fidelity,
) -> crate::code::LoopedRoles {
    use crate::datapath::{pack_dest_units, tile_base_units as units};
    let slots = route.slots();
    let live = LiveRows::All;
    let fmts = route.src_formats();
    let pair = pair_code((c.a_at, c.b_at), fmts, fidelity, false, live);
    let by = |u: u32| {
        *pair
            .ub
            .iter()
            .find(|i| i.operand("WhichUnpacker") == Some(u))
            .expect("the tiles order's pair is its two unpacks")
    };
    assert_eq!(
        pair.ub.len(),
        2,
        "the tiles order's pair is its two unpacks"
    );
    let (unpack_a, unpack_b) = (by(1), by(0));
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let (sec_a, sec_b) = (
        thcon::THCON_SEC1_REG3_Base_address.addr32(),
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
    );
    let stall = || {
        [
            tt_isa::sfpu::nop(),
            backend::stallwait(
                backend::block::UNPACKER | backend::block::CONFIG,
                backend::cond::CONFIG_BUSY,
            )
            .unwrap(),
        ]
    };

    // Unpack.
    let setup = |words: Vec<Instruction>| if c.setup { words } else { Vec::new() };
    let mut unpack = crate::code::Code::plain(setup(pair.prelude));
    let p = &mut unpack.ins;
    for (r, &gpr) in A_GPR[..c.rows].iter().enumerate() {
        set(p, gpr, fmts.a_base(c.a_at + (r * c.laid) as u64 * slots.a));
    }
    let (across, down) = if c.b_by_column {
        (c.laid, 1)
    } else {
        (1, c.cols)
    };
    for (t, &gpr) in B_GPR[..c.cols].iter().enumerate() {
        set(p, gpr, fmts.b_base(c.b_at + (t * across) as u64 * slots.b));
    }
    set(p, A_STEP, units(slots.a));
    set(p, B_STEP, units(down as u64 * slots.b));
    if let Some(Some(partial)) = c.first {
        // As `block_stream_kernel_subblocked`'s reload, once a subblock.
        let (to_dst, to_src) = reload_switch(&pair.words, partial);
        set(p, SLOT, units(TILE_SLOT));
        set(p, PARTIAL, units(partial) - units(TILE_SLOT));
        p.extend(sync::take(sems.cleared, Before::UNPACKER));
        p.push(src_set_ovrd(false));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(config_program(&to_dst));
        for r in 0..c.rows {
            for t in 0..c.cols {
                p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                    PARTIAL,
                    Some(SLOT),
                    crate::datapath::TILE_DATUMS,
                    row_of(r, t),
                ));
            }
        }
        p.extend(sync::post_after(Unit::Unpacker0, sems.loaded));
        p.push(src_set_ovrd(true));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(config_program(&to_src));
        p.extend(pair.adc.iter().copied());
    }
    let mut step = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
        crate::datapath::gpr_settled(),
        backend::write_word(A_GPR[0], sec_a).unwrap(),
        backend::write_word(B_GPR[0], sec_b).unwrap(),
    ];
    step.extend(stall());
    for (r, &gpr) in A_GPR[..c.rows].iter().enumerate() {
        if r > 0 {
            step.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
            step.push(backend::write_word(gpr, sec_a).unwrap());
            step.extend(stall());
        }
        step.push(unpack_a);
        for (n, t) in columns(r, c.cols).into_iter().enumerate() {
            // The turn: the last row's last tile is still in `SrcA`.
            if n == 0 && r > 0 {
                continue;
            }
            if n > 0 {
                step.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
                step.push(backend::write_word(B_GPR[t], sec_b).unwrap());
                step.extend(stall());
            }
            step.push(unpack_b);
        }
    }
    for t in (0..c.cols).rev() {
        step.push(encode::adddmareg(B_GPR[t], B_STEP, B_GPR[t]).unwrap());
    }
    for &gpr in &A_GPR[..c.rows] {
        step.push(encode::adddmareg(gpr, A_STEP, gpr).unwrap());
    }
    let start = unpack.ins.len() as u32;
    unpack.loops.push(Loop {
        start,
        len: step.len() as u32,
        count: c.count as u32,
    });
    unpack.ins.extend(step);
    unpack
        .ins
        .push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    unpack
        .ins
        .push(backend::wait_for_unpacker1(Before::EVERYTHING).unwrap());

    // Math.
    let offset = |row: u32| thread_entry(thread::DEST_TARGET_REG_CFG_MATH_Offset, row as u16);
    let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = &pair.pair_math[..]
    else {
        panic!("the tiles order's pair is a reset, its unit and a release")
    };
    let loaded = || {
        let base = encode::UnpacrRegular::ZERO;
        let (_, b) = tt_isa::matrix::Banks::after_reset().unpack_a(base).unwrap();
        b.unpack_b(base).unwrap().1
    };
    let (release_a, _) = loaded().release_a().unwrap();
    let (release_b, _) = loaded().release_b().unwrap();
    let mut math = crate::code::Code::plain(math_prelude());
    // The prelude's last word clears `Dst`, which here holds the subblock from its first chunk to
    // its last.
    let clear = math.ins.pop().expect("the clear");
    assert_eq!(clear, encode::zeroacc(3, 0, 0, 0).unwrap());
    math.ins.extend(pair.math_mods);
    math.ins = setup(math.ins);
    if let Some(partial) = c.first {
        math.ins.extend(sync::take(sems.pack.free, Before::MATRIX));
        math.ins.push(clear);
        if partial.is_some() {
            math.ins
                .extend(sync::post_after(Unit::Matrix, sems.cleared));
            math.ins.extend(sync::take(sems.loaded, Before::MATRIX));
        }
    }
    let mut step = Vec::new();
    for r in 0..c.rows {
        for (n, t) in columns(r, c.cols).into_iter().enumerate() {
            step.push(Item::I(offset(row_of(r, t))));
            step.push(Item::I(*reset));
            step.push(unit.clone());
            step.push(Item::I(match (n + 1 == c.cols, r + 1 == c.rows) {
                (false, _) => release_a,
                (true, false) => release_b,
                (true, true) => *release_both,
            }));
        }
    }
    repeated(&mut math, step, c.count);
    math.ins
        .push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.ins.push(offset(0));
    if let Some((out, _)) = c.last {
        let rows: Vec<u32> = (0..c.rows)
            .flat_map(|r| (0..c.cols).map(move |t| row_of(r, t)))
            .collect();
        let end = finish_output(out, &rows, live, sems.pack.ready);
        math = math.then(crate::code::Code::plain(
            crate::loops::lower_with(&end, false).words,
        ));
    }

    // Pack.
    let mut pack = Vec::new();
    if let Some((out, at)) = c.last {
        let out0 = at + out_tile(out).data_offset();
        let mut pw = ConfigWords::new();
        crate::datapath::pack_config(&mut pw, out0);
        pw.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out))
            .unwrap();
        if out == Out::Bfp8 {
            // As `bfp::compress` packs a tile.
            let exponents = TileFormat::BFP8.image().exponent_section_bytes();
            pw.set(
                thcon::THCON_SEC0_REG1_Exp_section_size,
                exponents as u32 / 16,
            )
            .unwrap();
            pw.set(alu::ALU_ROUNDING_MODE_Packer_srnd_en, 0).unwrap();
        }
        pack.extend(config_program(&pw));
        let offset_word = tt_isa::cfg::generated::global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset;
        let row_word = |row: u32| {
            let mut w = pw;
            w.set(offset_word, row).unwrap();
            w.words()
                .iter()
                .find(|&&(a, _)| a == offset_word.addr32())
                .expect("pack_config writes the offset's word")
                .1
        };
        set(
            &mut pack,
            OUT_STEP,
            pack_dest_units(out0 + TILE_SLOT) - pack_dest_units(out0),
        );
        set(&mut pack, OUT, pack_dest_units(out0));
        pack.extend(sync::take(sems.pack.ready, Before::PACKER));
        let mut tiles = Vec::new();
        for r in 0..c.rows {
            for t in 0..c.cols {
                let mut head = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
                set(&mut head, DST, row_word(row_of(r, t)));
                head.extend([
                    crate::datapath::gpr_settled(),
                    backend::write_word(OUT, thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32()).unwrap(),
                    backend::write_word(DST, offset_word.addr32()).unwrap(),
                    tt_isa::sfpu::nop(),
                    backend::stallwait(
                        backend::block::PACKER | backend::block::CONFIG,
                        backend::cond::CONFIG_BUSY,
                    )
                    .unwrap(),
                    encode::adddmareg(OUT, OUT_STEP, OUT).unwrap(),
                ]);
                tiles.extend(head.into_iter().map(Item::I));
                tiles.extend(crate::datapath::pack_rows_items(TILE_DST_ROWS));
            }
        }
        pack.extend(crate::loops::lower_with(&tiles, false).words);
        pack.extend(sync::post_after(Unit::Packer, sems.pack.free));
        // Later packs read `Dst` from row 0.
        pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
        set(&mut pack, DST, row_word(0));
        pack.push(crate::datapath::gpr_settled());
        pack.push(backend::write_word(DST, offset_word.addr32()).unwrap());
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    (
        [unpack.ins, math.ins, pack],
        [unpack.loops, math.loops, Vec::new()],
    )
}

/// How a product is cut: what [`jobs`] builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Result rows a unit's strip holds, at most [`ROWS`].
    pub rows: usize,
    /// `K` tiles a chunk of the stream, at most.
    pub kq: usize,
    /// Parts of `K`, a unit each.
    pub parts: usize,
    /// Groups of result columns.
    pub groups: usize,
    /// Chunks of `B` a unit's ring holds.
    pub ring: usize,
}

/// Where a unit's `B` comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    /// Each unit reads all of its own.
    Own,
    /// Read by one unit of each rectangle of a group and multicast to its rest.
    Stream,
}

/// What `[m, k, n]` tiles cut as `s` take on a card, us: a fit to cuts of Muse Glimmer 1.5's four
/// chunk products (BF16 by BFP8, HiFi2; runs `1798327860` and `1798328108`,
/// `docs/learnings/performance-log.md`, "A weight stream's sender"). Within 5% of fourteen cuts of
/// three of them, and from 14% under to 7% over five of the smallest (`[30, 64, 208]`).
fn estimate([mt, kt, nt]: [usize; 3], s: Shape, slots: Slots) -> f64 {
    let k_part = kt.div_ceil(s.parts);
    let chunks = k_part.div_ceil(s.kq);
    let subblocks = nt.div_ceil(s.groups).div_ceil(WIDTH);
    let units = mt.div_ceil(s.rows) * s.parts * s.groups;
    // Every unit reads its strip before its first subblock ends: GDDR's rate.
    let load = (units * s.rows * k_part) as f64 * slots.a as f64 / 450e3;
    // A chunk: its kernel, or its sender's part, whichever is longer.
    let kernel = 0.27 * s.kq as f64;
    let send = 2.7 + 0.17 * s.kq as f64 * slots.b as f64 / 1152.0;
    // A subblock whose partial is both loaded and handed on.
    let handed = if s.parts > 2 { 1.0 } else { 0.0 };
    load + (subblocks + s.parts - 1) as f64 * (chunks as f64 * (kernel.max(send) + 0.1) + handed)
}

/// Whether a product of `rows` rows may be a stream by its shape ([`choose`]), whole tile rows and
/// strips enough: one whose BFP8 result is packed as it is made, not made in F32 and converted.
pub fn takes_rows(rows: usize) -> bool {
    rows % 32 == 0 && (rows / 32).div_ceil(ROWS) >= STRIPS
}

/// How to cut `a @ b` as a weight stream on `units` units: a BF16 `A`, a block-float `B` stored by
/// column, HiFi2, strips enough to share a read, and a time modelled at least 10% under the blocked
/// product's at 110 TFLOPS on 120 units, its best on the four products timed (90-97 on the narrower
/// two). A BFP4 or BFP2 `B` makes the blocked product faster than that, by up to 150 TFLOPS, and the
/// stream too: it took 10-30% less on all four (`docs/learnings/performance-log.md`, "Muse Glimmer
/// 1.5 in fewer bits"). `None`, as it was, for anything else: nothing else was timed.
pub(crate) fn choose(
    a: &DramTensor,
    b: &DramTensor,
    fidelity: Fidelity,
    units: usize,
) -> Option<Shape> {
    let ([mt, kt], [_, nt]) = (a.grid(), b.grid());
    let route = SrcRoute::edges(a.format(), b.format())?;
    let narrow = [TileFormat::BFP8, TileFormat::BFP4, TileFormat::BFP2];
    if route.packed_a() != Some(TileFormat::BF16)
        || !route.packed_b().is_some_and(|b| narrow.contains(&b))
        || b.placement.layout() != tensor::Layout::ByColumn
        || fidelity != Fidelity::HiFi2
        || mt.div_ceil(ROWS) < STRIPS
    {
        return None;
    }
    let (slots, strips) = (route.slots(), mt.div_ceil(ROWS));
    let mut best: Option<(f64, Shape)> = None;
    for parts in 1..=PARTS {
        let k_part = kt.div_ceil(parts);
        let most = units / (strips * parts);
        // As many groups as there are units for, if each has as many subblocks as the rest.
        let Some(groups) = (1..=most.min(nt)).rev().find(|&g| even(nt, g)) else {
            continue;
        };
        let least = match parts {
            1 if nt.div_ceil(groups) <= WIDTH => 1,
            1 => 2,
            _ => 3,
        };
        for chunks in least..=CHUNKS.min(k_part) {
            let s = Shape {
                rows: ROWS,
                kq: k_part.div_ceil(chunks),
                parts,
                groups,
                ring: 3,
            };
            let whole = (0..parts).all(|p| {
                let k = (k_part * (p + 1)).min(kt).saturating_sub(k_part * p);
                k.div_ceil(s.kq) == chunks
            });
            let us = estimate([mt, kt, nt], s, slots);
            if whole
                && best.is_none_or(|(b, _)| us < b)
                && crate::l1::unnoted(|| place(s, k_part, slots)).is_ok()
            {
                best = Some((us, s));
            }
        }
    }
    let flops = 2.0 * (mt * kt * nt) as f64 * 32768.0;
    let blocked = flops / (110e6 * units as f64 / 120.0);
    best.filter(|&(us, _)| us < 0.9 * blocked).map(|(_, s)| s)
}

/// Whether `nt` columns in `groups` give each as many subblocks.
fn even(nt: usize, groups: usize) -> bool {
    let of = |g: usize| ((g + 1) * nt / groups - g * nt / groups).div_ceil(WIDTH);
    (1..groups).all(|g| of(g) == of(0))
}

/// The gather list of a subblock's later chunks: an op is not cut between lists there, since a
/// unit's `Dst` and what its partner waits for span them.
pub const HELD: &str = "weight-stream chunk";

/// The credit words of a partial handed on: how many the second part's unit has been sent, and how
/// many it has taken.
const SENT: u32 = 0;
const TAKEN: u32 = 1;
/// How many of its rectangle's chunks have landed in a unit's ring.
const READY: u32 = 2;
/// The first ring slot's word at a sender: how often its readers have freed the slot, one a unit
/// each. The other slots' follow. A word a slot, not one count of them all: a reader may free the
/// next slots before a slower one frees this, and in one count they would stand for it; no reader
/// frees a slot again before the sender has filled it.
const FREED: u32 = 3;
/// The most chunks a ring holds: a credit word each.
pub const RING: usize = (tt_isa::dm::CREDIT_WORDS - FREED) as usize;

/// `units` in the order [`jobs`] seats groups of `strips` on them: bands of tile rows, each by
/// columns, so that a group is one rectangle or two.
fn seats(tiles: &[(u8, u8)], strips: usize) -> Vec<usize> {
    let mut ys: Vec<u8> = tiles.iter().map(|t| t.1).collect();
    ys.sort_unstable();
    ys.dedup();
    let row = |y: u8| ys.binary_search(&y).expect("one of them");
    let cost = |band: usize| {
        let mut order: Vec<usize> = (0..tiles.len()).collect();
        order.sort_by_key(|&u| (row(tiles[u].1) / band, tiles[u].0, tiles[u].1));
        let rects: usize = order
            .chunks_exact(strips)
            .map(|g| {
                let at: Vec<(u8, u8)> = g.iter().map(|&u| tiles[u]).collect();
                crate::residency::rectangles(&at).len()
            })
            .sum();
        (rects, order)
    };
    (1..=ys.len())
        .map(cost)
        .min_by_key(|c| c.0)
        .expect("a band")
        .1
}

fn refused<T>(why: impl std::fmt::Display) -> tensor::Result<T> {
    Err(TensorError::Shape(format!(
        "a weight-stream product: {why}"
    )))
}

/// The reads of `B`'s tiles `[k0..k0 + count, j0..j0 + cols]`, laid by column, into `at` a column
/// after another: what a [`record::GATHER`] of them reads, as entries of a list. The mover takes
/// some 0.4 us a read to walk that record by column, 3.3 a chunk of the 5.7 its sender has, and
/// every unit of the group waits for its sender.
fn column_reads(
    b: &DramTensor,
    (j0, cols, k0, count): (usize, usize, usize, usize),
    at: u64,
    slot: u64,
) -> Vec<[u32; 8]> {
    let nt = b.grid()[1];
    let most = tt_isa::noc::niu::MAX_REQUEST_BYTES as usize / slot as usize;
    let mut reads = Vec::new();
    for j in 0..cols {
        for k in (0..count).step_by(most) {
            let from = b.placement.slot((k0 + k) * nt + j0 + j);
            let n = most.min(count - k) as u64;
            reads.push([
                tt_isa::dm::op::READ,
                from.channel().index() as u32,
                (j + k / most) as u32 % 2,
                from.offset() as u32,
                (at + (j * count + k) as u64 * slot) as u32,
                (n * slot) as u32,
                0,
                0,
            ]);
        }
    }
    reads
}

struct Place {
    plan: Plan,
    a: Buf,
    ring: Buf,
    out: Buf,
    partial: Buf,
    sems: [Sem; 2],
    pack: (Sem, Sem),
}

fn place(s: Shape, k_part: usize, slots: Slots) -> tensor::Result<Place> {
    let mut req = Requirements::new(1);
    let a = req.scratch(
        "weight-stream A",
        (s.rows * k_part) as u64 * slots.a,
        64,
        0..1,
    );
    let chunk = (s.kq * WIDTH) as u64 * slots.b;
    let ring = req.scratch("weight-stream B", s.ring as u64 * chunk, 64, 0..1);
    let tiles = (s.rows * WIDTH) as u64 * TILE_SLOT;
    let out = req.scratch("weight-stream out", tiles, 64, 0..1);
    let partial = req.scratch(
        "weight-stream partial",
        if s.parts > 1 { tiles } else { 64 },
        64,
        0..1,
    );
    let pack = MatmulSemaphores::declare(&mut req, 0..1);
    let sems = [
        req.semaphore("weight-stream cleared", 0, 0..1),
        req.semaphore("weight-stream loaded", 0, 0..1),
    ];
    let plan = req
        .plan(crate::l1::arena())
        .or_else(|e| refused(format!("{s:?} over {k_part} K tiles: {e}")))?;
    Ok(Place {
        plan,
        a,
        ring,
        out,
        partial,
        sems,
        pack,
    })
}

/// `a @ b` as `s` cuts it, on the units at `tiles`: the units of a group together, a part of `K`
/// after another, a strip a unit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn jobs(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    s: Shape,
    fidelity: Fidelity,
    out: Out,
    feed: Feed,
    tiles: &[(u8, u8)],
    into: Option<&DramTensor>,
) -> tensor::Result<Work> {
    let ([mt, kt], [kb, nt]) = (a.grid(), b.grid());
    if kt != kb || a.cols != b.rows {
        return refused(format!("{}x{} by {}x{}", a.rows, a.cols, b.rows, b.cols));
    }
    let Some(route) = SrcRoute::edges(a.format(), b.format()) else {
        return refused("no route for its formats");
    };
    if pair_order().resolve(route.src_formats()) != PairOrder::Tiles {
        return refused("its formats are not unpacked whole");
    }
    if !(1..=ROWS).contains(&s.rows)
        || s.kq == 0
        || !(1..=PARTS).contains(&s.parts)
        || s.groups == 0
        || s.ring < 2
    {
        return refused(format!("{s:?}"));
    }
    let strips = mt.div_ceil(s.rows);
    let units = strips * s.parts * s.groups;
    if feed == Feed::Stream && !(3..=RING).contains(&s.ring) {
        return refused(format!("{strips} strips over a ring of {} chunks", s.ring));
    }
    if units > tiles.len() {
        return refused(format!("{units} units of {}", tiles.len()));
    }
    let k_part = kt.div_ceil(s.parts);
    let slots = route.slots();
    let place = place(s, k_part, slots)?;
    let sems = Sems {
        pack: MatmulSemaphores {
            ready: place.plan.semaphore(place.pack.0),
            free: place.plan.semaphore(place.pack.1),
        },
        cleared: place.plan.semaphore(place.sems[0]),
        loaded: place.plan.semaphore(place.sems[1]),
    };
    let init = place.plan.semaphore_init();
    let [a_at, ring_at, out_at, partial_at] =
        [place.a, place.ring, place.out, place.partial].map(|b| place.plan.addr(b));
    let elem = match out {
        Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
        Out::Bfp8 => Elem::BFP8,
        Out::Fp32 | Out::Bf16AsFp32 => Elem::F32,
    };
    let b_by_column = b.placement.layout() == tensor::Layout::ByColumn;
    let c = match into {
        Some(t) if [t.rows, t.cols] == [a.rows, b.cols] && t.elem == elem => t.alias(),
        Some(t) => {
            return refused(format!(
                "its result into a [{}, {}] {:?}",
                t.rows, t.cols, t.elem
            ))
        }
        None => DramTensor::alloc_elem(alloc, a.rows, b.cols, elem)?,
    };
    let probe = *PROBE.lock().unwrap();
    let built = (|| {
        let columns_of = |g: usize| g * nt / s.groups..(g + 1) * nt / s.groups;
        let subblocks = columns_of(0).len().div_ceil(WIDTH);
        if !even(nt, s.groups) {
            return refused(format!("{nt} columns in {} groups", s.groups));
        }
        let part_of = |p: usize| (p * k_part).min(kt)..((p + 1) * k_part).min(kt);
        let chunks = part_of(0).len().div_ceil(s.kq);
        if (0..s.parts).any(|p| part_of(p).len().div_ceil(s.kq) != chunks)
            || (s.parts > 1 && chunks < 3)
            // The packer runs two chunks ahead of NC, and a unit has one slot for its results.
            || (subblocks > 1 && chunks < 2)
        {
            return refused(format!(
                "{kt} K tiles in {} parts of {}-tile chunks",
                s.parts, s.kq
            ));
        }
        type Programs = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<Loop>; 3]>);
        let mut programs: std::collections::HashMap<ChunkCode, Programs> = Default::default();
        let format = |f: Option<TileFormat>| f.map_or(L1Format::Fp32, |f| f.l1());
        let flags = record::gather_a_format(format(route.packed_a())).expect("a route's A")
            | record::gather_b_format(format(route.packed_b())).expect("a route's B");
        let (ra, rb, rc) = (a.tensor_ref(), b.tensor_ref(), c.tensor_ref());
        let seats = seats(tiles, strips);
        let index = |g: usize, p: usize, r: usize| seats[r + strips * (p + s.parts * g)];
        let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
        for g in 0..s.groups {
            for p in 0..s.parts {
                for r in 0..strips {
                    let job = &mut jobs[index(g, p, r)];
                    let i0 = r * s.rows;
                    let rows = s.rows.min(mt - i0);
                    let ks = part_of(p);
                    let (mut seen, mut batches) = (0usize, 0usize);
                    // Chunk `c` of the stream: its first column and columns, `K` tile and `K` tiles.
                    let geometry = |c: usize| {
                        let (n, q) = (c / chunks, c % chunks);
                        let (j0, k0) = (columns_of(g).start + n * WIDTH, ks.start + q * s.kq);
                        let cols = WIDTH.min(columns_of(g).end - j0);
                        (j0, cols, k0, s.kq.min(ks.end - k0))
                    };
                    let streamed = feed == Feed::Stream;
                    let me = tiles[index(g, p, r)];
                    let rects = crate::residency::rectangles(
                        &(0..strips)
                            .map(|r| tiles[index(g, p, r)])
                            .collect::<Vec<_>>(),
                    );
                    // Each rectangle of the group has its own sender, at its last corner. NoC #1
                    // moves data to lower columns and rows, so a multicast from there stays in its
                    // rectangle; from any other tile it goes round the grid through the other
                    // groups' and waits for theirs.
                    let &(corner, sender) = rects
                        .iter()
                        .find(|(a, b)| (a.0..=b.0).contains(&me.0) && (a.1..=b.1).contains(&me.1))
                        .expect("the group's rectangles hold its units");
                    let readers =
                        (sender.0 - corner.0 + 1) as usize * (sender.1 - corner.1 + 1) as usize - 1;
                    let sends = streamed && me == sender;
                    for (n, j0) in columns_of(g).step_by(WIDTH).enumerate() {
                        let cols = WIDTH.min(columns_of(g).end - j0);
                        for q in 0..chunks {
                            let k0 = ks.start + q * s.kq;
                            let count = s.kq.min(ks.end - k0);
                            let chunk_a = a_at + ((k0 - ks.start) * s.rows) as u64 * slots.a;
                            let slot =
                                |c: usize| ring_at + ((c % s.ring) * s.kq * WIDTH) as u64 * slots.b;
                            let chunk_b = slot(seen);
                            let gather = |resident: u32,
                                          (j0, cols, k0, count): (usize, usize, usize, usize),
                                          chunk_b: u64|
                             -> [[u32; 8]; 5] {
                                let (mut ra, mut rb) = (ra, rb);
                                ra.first += k0 as u32;
                                rb.first += (k0 * nt) as u32;
                                let mut enc_b = rb.encode();
                                if b_by_column {
                                    enc_b[0][4] |= record::REF_L1_BY_COLUMN;
                                }
                                let enc_a = ra.encode();
                                [
                                    [
                                        record::GATHER,
                                        flags | resident | (count as u32) << 8,
                                        chunk_a as u32,
                                        chunk_b as u32,
                                        i0 as u32,
                                        rows as u32,
                                        j0 as u32,
                                        cols as u32,
                                    ],
                                    enc_a[0],
                                    enc_a[1],
                                    enc_b[0],
                                    enc_b[1],
                                ]
                            };
                            let mut read = Vec::new();
                            if n == 0 {
                                read.extend(gather(
                                    record::GATHER_B_RESIDENT,
                                    geometry(seen),
                                    chunk_b,
                                ));
                            }
                            if feed == Feed::Own && !probe.skips(probe.no_read, seen) {
                                read.extend(gather(
                                    record::GATHER_A_RESIDENT,
                                    geometry(seen),
                                    chunk_b,
                                ));
                            }
                            // The stream: this chunk's reserve says the kernel is done with the
                            // chunk two back, whose slot is the chunk's `ring` after it. The sender
                            // reads that chunk here, and sends it from the head of this list's
                            // writes, which run a chunk ahead of the kernel's.
                            let mut write = Vec::new();
                            if streamed {
                                let total = subblocks * chunks;
                                let next = seen + s.ring - 2;
                                let to = |xy: (u8, u8), word: u32, n: u32| {
                                    [
                                        op::CREDIT,
                                        xy.0 as u32,
                                        xy.1 as u32,
                                        credit_word(word),
                                        n,
                                        0,
                                        0,
                                        0,
                                    ]
                                };
                                let freed = |c: usize| FREED + (c % s.ring) as u32;
                                // The chunks whose slots this list finds free: at the first, every
                                // slot but one.
                                let from = if seen == 0 { 0 } else { next };
                                if sends {
                                    for c in from..(next + 1).min(total) {
                                        use crate::tile_op::multicast::transfer;
                                        use tt_isa::dataflow::Action;
                                        let of = geometry(c);
                                        read.push(transfer(Action::Reserve));
                                        if !probe.skips(probe.no_read, c) {
                                            let at = slot(c);
                                            read.extend(match b_by_column {
                                                true => column_reads(b, of, at, slots.b),
                                                false => {
                                                    gather(record::GATHER_A_RESIDENT, of, at).into()
                                                }
                                            });
                                        }
                                        read.push(transfer(Action::Push));
                                        write.push(transfer(Action::Wait));
                                        let frees = ((c / s.ring + 1) * readers) as u32;
                                        write.push([
                                            op::WAIT_CREDIT,
                                            credit_word(freed(c)),
                                            frees,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                        ]);
                                        let corners = tt_isa::dm::mcast_corners(corner, sender);
                                        // Its own tile alone is no multicast.
                                        let send = |to: u32, from: u32, len: u32| {
                                            (readers > 0).then_some([
                                                op::WRITE_L1_MCAST,
                                                corners,
                                                0,
                                                to,
                                                from,
                                                len,
                                                0,
                                                0,
                                            ])
                                        };
                                        let bytes = (of.1 * of.3) as u32 * slots.b as u32;
                                        let from = slot(c) as u32;
                                        let skew = MISROUTE
                                            .load(std::sync::atomic::Ordering::Relaxed)
                                            as u32
                                            * slots.b as u32;
                                        if !probe.skips(probe.no_data, c) {
                                            write.extend(send(from + skew, from, bytes));
                                        }
                                        // The credit settles the multicasts first: the count follows the data.
                                        write.push(to(me, READY, 1));
                                        write.extend(send(
                                            credit_word(READY),
                                            credit_word(READY),
                                            16,
                                        ));
                                        write.push(transfer(Action::Pop));
                                    }
                                } else {
                                    // The first ones too: a unit may come to the op after its
                                    // sender does.
                                    read.extend(
                                        (from..(next + 1).min(total))
                                            .map(|c| to(sender, freed(c), 1)),
                                    );
                                    read.push([
                                        op::WAIT_CREDIT,
                                        credit_word(READY),
                                        seen as u32 + 1,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                    ]);
                                }
                            }
                            // The partner's slots are free as the op starts, then once the chunk
                            // that loaded from them is consumed: two chunks on, by the input
                            // stream's two batches.
                            if p > 0 && (seen == 0 || (q == 2 && n + 1 < subblocks)) {
                                let (x, y) = tiles[index(g, p - 1, r)];
                                read.push([
                                    op::CREDIT,
                                    x as u32,
                                    y as u32,
                                    credit_word(TAKEN),
                                    1,
                                    0,
                                    0,
                                    0,
                                ]);
                            }
                            if p > 0 && q == 0 {
                                read.push([
                                    op::WAIT_CREDIT,
                                    credit_word(SENT),
                                    n as u32 + 1,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]);
                            }
                            let last = q + 1 == chunks;
                            let end = p + 1 == s.parts;
                            if last && end && out == Out::Bfp8 {
                                // Slots no record names (`TensorRef::slot`): a write a tile.
                                write.extend((0..rows * cols).map(|t| {
                                    let to = c.tile(i0 + t / cols, j0 + t % cols);
                                    [
                                        op::WRITE,
                                        to.channel().index() as u32,
                                        0,
                                        (to.offset() + out_tile(out).data_offset()) as u32,
                                        (out_at
                                            + out_tile(out).data_offset()
                                            + t as u64 * TILE_SLOT)
                                            as u32,
                                        out_tile(out).data_bytes() as u32,
                                        0,
                                        0,
                                    ]
                                }));
                            } else if last && end {
                                write.push([
                                    record::SCATTER,
                                    (out_at + TILE_DATA) as u32,
                                    TILE_SLOT as u32,
                                    i0 as u32,
                                    rows as u32,
                                    j0 as u32,
                                    cols as u32,
                                    0,
                                ]);
                                write.extend(rc.encode());
                            } else if last {
                                let (x, y) = tiles[index(g, p + 1, r)];
                                write.push([
                                    op::WAIT_CREDIT,
                                    credit_word(TAKEN),
                                    n as u32 + 1,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]);
                                let bytes = ((rows * cols) as u64 * TILE_SLOT) as u32;
                                let max = tt_isa::noc::niu::MAX_REQUEST_BYTES;
                                for off in (0..bytes).step_by(max as usize) {
                                    write.push([
                                        op::WRITE_L1,
                                        x as u32,
                                        y as u32,
                                        partial_at as u32 + off,
                                        out_at as u32 + off,
                                        (bytes - off).min(max),
                                        0,
                                        0,
                                    ]);
                                }
                                write.push([
                                    op::CREDIT,
                                    x as u32,
                                    y as u32,
                                    credit_word(SENT),
                                    1,
                                    0,
                                    0,
                                    0,
                                ]);
                            }
                            // The credit words back to zero, in the unit's last list.
                            if last && n + 1 == subblocks {
                                for (word, used) in [(SENT, p > 0), (TAKEN, !end)] {
                                    if used {
                                        let (x, y) = (me.0 as u32, me.1 as u32);
                                        let n = (subblocks as u32).wrapping_neg();
                                        write.push([
                                            op::CREDIT,
                                            x,
                                            y,
                                            credit_word(word),
                                            n,
                                            0,
                                            0,
                                            0,
                                        ]);
                                    }
                                }
                            }
                            if streamed && last && n + 1 == subblocks {
                                let total = seen + 1;
                                let mut words = vec![(READY, total)];
                                if sends {
                                    let chunks = |slot: usize| (total + s.ring - 1 - slot) / s.ring;
                                    words.extend(
                                        (0..s.ring)
                                            .map(|k| (FREED + k as u32, chunks(k) * readers)),
                                    );
                                }
                                write.extend(words.into_iter().filter(|w| w.1 > 0).map(
                                    |(word, n)| {
                                        let (x, y) = (me.0 as u32, me.1 as u32);
                                        [
                                            op::CREDIT,
                                            x,
                                            y,
                                            credit_word(word),
                                            (n as u32).wrapping_neg(),
                                            0,
                                            0,
                                            0,
                                        ]
                                    },
                                ));
                            }
                            if write.is_empty() {
                                write.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            if read.is_empty() {
                                read.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            let code = ChunkCode {
                                rows,
                                cols,
                                count,
                                a_at: chunk_a,
                                b_at: chunk_b,
                                laid: count,
                                b_by_column,
                                setup: q == 0 || !probe.no_setup,
                                first: (q == 0).then_some((p > 0).then_some(partial_at)),
                                last: last.then_some((if end { out } else { Out::Fp32 }, out_at)),
                            };
                            let mut batch = |what, read, kernel: Option<ChunkCode>, write| {
                                let (roles, loops) = match kernel {
                                    None => Default::default(),
                                    Some(code) => programs
                                        .entry(code)
                                        .or_insert_with(|| {
                                            let (roles, loops) =
                                                chunk_roles(&code, &sems, route, fidelity);
                                            (Arc::new(roles), Arc::new(loops))
                                        })
                                        .clone(),
                                };
                                job.push(Step::List {
                                    what,
                                    entries: read,
                                });
                                job.push(Step::Kernel {
                                    roles,
                                    init: init.clone(),
                                    mop: Box::new([None; 3]),
                                    loops,
                                    half: Some((batches % 2) as u8),
                                });
                                job.push(Step::List {
                                    what: "weight-stream write",
                                    entries: write,
                                });
                                batches += 1;
                            };
                            let what = if q == 0 { "weight-stream gather" } else { HELD };
                            let nothing = || vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]];
                            if probe.cut && count > 1 {
                                let (one, down) = (count / 2, if b_by_column { 1 } else { cols });
                                let head = ChunkCode {
                                    count: one,
                                    last: None,
                                    ..code
                                };
                                let tail = ChunkCode {
                                    count: count - one,
                                    a_at: chunk_a + one as u64 * slots.a,
                                    b_at: chunk_b + (one * down) as u64 * slots.b,
                                    setup: !probe.no_setup,
                                    first: None,
                                    ..code
                                };
                                batch(what, read, Some(head), nothing());
                                batch(HELD, nothing(), Some(tail), write);
                            } else {
                                batch(what, read, Some(code), write);
                            }
                            for _ in 0..probe.empty {
                                batch(HELD, nothing(), None, nothing());
                            }
                            seen += 1;
                        }
                    }
                }
            }
        }
        Ok(jobs)
    })();
    match built {
        Ok(jobs) => {
            BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let desc = crate::graph::OpDesc::new("weight-stream matmul", [a, b], [&c]);
            Ok(Work { out: c, jobs, desc })
        }
        Err(e) => {
            if into.is_none() {
                alloc.free(&c.placement);
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile_op::multicast::writer_list;
    use std::collections::HashMap;
    use tt_isa::dataflow::{Action, Stream};
    use tt_isa::dm::CREDIT_WORDS;
    use tt_isa::dram::Dram;

    /// A product's jobs and its units' tiles.
    type Built = (Vec<Job>, Vec<(u8, u8)>);

    /// `[m, k, n]` tiles cut as `s` on a card's columns, ten rows: the jobs and their tiles.
    fn product(tiles: [usize; 3], s: Shape, feed: Feed) -> Built {
        built(tiles, s, feed).unwrap()
    }

    fn built([m, k, n]: [usize; 3], s: Shape, feed: Feed) -> tensor::Result<Built> {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc_elem(&mut alloc, m * 32, k * 32, Elem::F32).unwrap();
        let b = DramTensor::alloc_elem(&mut alloc, k * 32, n * 32, Elem::F32).unwrap();
        let columns = (1..=7).chain(10..=14);
        let tiles: Vec<(u8, u8)> = (2..12)
            .flat_map(|y| columns.clone().map(move |x| (x, y)))
            .collect();
        let work = jobs(
            &mut alloc,
            &a,
            &b,
            s,
            Fidelity::HiFi2,
            Out::Fp32,
            feed,
            &tiles,
            None,
        )?;
        Ok((work.jobs, tiles))
    }

    /// One unit: RISCV B's entries, each chunk's kernel as `(B's slot and what it must hold, the
    /// partial it must find, whether it packs)`, RISCV NC's entries.
    struct Unit {
        b: Vec<[u32; 8]>,
        #[allow(clippy::type_complexity)]
        kernels: Vec<((u32, [u32; 8]), Option<usize>, bool)>,
        nc: Vec<[u32; 8]>,
    }

    /// What a gather of `B` reads: its record but for the slot it lands in.
    fn read_of(e: &[[u32; 8]]) -> (u32, [u32; 8]) {
        (e[0][3], [e[0][1], e[0][6], e[0][7], e[3][2], 0, 0, 0, 0])
    }

    #[allow(clippy::type_complexity)]
    fn lists(job: &Job) -> Vec<(&Vec<[u32; 8]>, &Vec<[u32; 8]>)> {
        job.chunks(3)
            .map(|c| match c {
                [Step::List { entries: r, .. }, Step::Kernel { .. }, Step::List { entries: w, .. }] => (r, w),
                _ => panic!("a chunk is a gather, a kernel and a writer list"),
            })
            .collect()
    }

    /// The last gather of `B` in a list.
    fn last_gather(e: &[[u32; 8]]) -> usize {
        (0..e.len())
            .rfind(|&i| e[i][0] == record::GATHER && e[i][1] & record::GATHER_A_RESIDENT != 0)
            .unwrap()
    }

    fn units(own: &[Job], streamed: &[Job]) -> Vec<Unit> {
        let cb = |s, a| crate::channel::Channel::local(0, s, 2).credit(a);
        let build = |(own, job): (&Job, &Job)| {
            let mut unit = Unit {
                b: Vec::new(),
                kernels: Vec::new(),
                nc: Vec::new(),
            };
            let (mut sections, mut subblock) = (Vec::new(), 0);
            for ((r0, w0), (r, w)) in lists(own).into_iter().zip(lists(job)) {
                unit.b.push(cb(Stream::Input, Action::Reserve));
                unit.b.extend(r);
                unit.b.push(cb(Stream::Input, Action::Push));
                let has = |l: &Vec<[u32; 8]>, op: u32| l.iter().any(|e| e[0] == op);
                let loads = r0
                    .iter()
                    .any(|e| e[0] == op::WAIT_CREDIT && e[1] == credit_word(SENT));
                let packs = has(w0, record::SCATTER) || has(w0, op::WRITE_L1);
                let b = read_of(&r0[last_gather(r0)..]);
                unit.kernels.push((b, loads.then_some(subblock), packs));
                subblock += packs as usize;
                sections.push(w.clone());
            }
            unit.nc = writer_list(
                sections,
                cb(Stream::Output, Action::Wait),
                cb(Stream::Output, Action::Pop),
            );
            unit
        };
        own.iter().zip(streamed).map(build).collect()
    }

    /// Every unit's B, kernel and NC interleaved at random by `seed`: a kernel must find its chunk
    /// in its slot, and the partial of its subblock, both as it starts and as it ends, and NC the
    /// subblock it writes out in the packed slot. Nothing stalls; every credit word ends at zero.
    fn run(units: &[Unit], tiles: &[(u8, u8)], seed: u64) -> std::result::Result<(), String> {
        const WORDS: usize = CREDIT_WORDS as usize;
        let at = |x: u32, y: u32| tiles.iter().position(|&t| t == (x as u8, y as u8)).unwrap();
        let word = |a: u32| (0..CREDIT_WORDS).position(|i| credit_word(i) == a);
        let n = units.len();
        let mut words = vec![[0u32; WORDS]; n];
        let mut slots: Vec<HashMap<u32, [u32; 8]>> = vec![HashMap::new(); n];
        let (mut out, mut partial) = (vec![0usize; n], vec![0usize; n]);
        let (mut packed, mut wrote) = (vec![0usize; n], vec![0usize; n]);
        let mut streams = vec![[[0u32; 2]; 3]; n];
        let stream = |w: u32| match w {
            w if w == Stream::Input.word() => 0,
            w if w == Stream::Output.word() => 1,
            _ => 2,
        };
        // B's, the kernel's (two steps a chunk) and NC's next.
        let mut pc = vec![[0usize; 3]; n];
        let mut rng = seed;
        // How likely each unit is to run: some lag far behind the rest.
        let slow: Vec<u64> = (0..n as u64).map(|u| (u * 7919 + seed * 31) % 8).collect();
        loop {
            let mut runnable = Vec::new();
            for (u, unit) in units.iter().enumerate() {
                let ready = |e: &[u32; 8]| match e[0] {
                    op::WAIT_CREDIT => words[u][word(e[1]).unwrap()].wrapping_sub(e[2]) as i32 >= 0,
                    op::CB => {
                        let [rcv, cons] = streams[u][stream(e[1])];
                        (e[2] != Action::Reserve.word() || rcv - cons < 2)
                            && (e[2] != Action::Wait.word() || rcv > cons)
                    }
                    _ => true,
                };
                if unit.b.get(pc[u][0]).is_some_and(ready) {
                    runnable.push((u, 0));
                }
                let [[ir, ic], [or, oc], _] = streams[u];
                if pc[u][1] < 2 * unit.kernels.len()
                    && ir > ic
                    && (pc[u][1] % 2 == 1 || or - oc < 2)
                {
                    runnable.push((u, 1));
                }
                if unit.nc.get(pc[u][2]).is_some_and(ready) {
                    runnable.push((u, 2));
                }
            }
            if runnable.is_empty() {
                break;
            }
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                rng >> 33
            };
            let (mut u, mut actor) = runnable[next() as usize % runnable.len()];
            for _ in 0..slow[u] {
                (u, actor) = runnable[next() as usize % runnable.len()];
            }
            if actor == 1 {
                let c = pc[u][1];
                let ((slot, want), loads, packs) = units[u].kernels[c / 2];
                if slots[u].get(&slot) != Some(&want) {
                    return Err(format!(
                        "unit {u}'s chunk {}: its slot holds another",
                        c / 2
                    ));
                }
                if loads.is_some_and(|s| partial[u] != s + 1) {
                    return Err(format!(
                        "unit {u}'s chunk {}: another subblock's partial",
                        c / 2
                    ));
                }
                if c % 2 == 1 {
                    if packs {
                        packed[u] += 1;
                        out[u] = packed[u];
                    }
                    streams[u][0][1] += 1;
                    streams[u][1][0] += 1;
                }
                pc[u][1] += 1;
                continue;
            }
            let list = if actor == 0 {
                &units[u].b
            } else {
                &units[u].nc
            };
            let p = pc[u][actor];
            let e = list[p];
            pc[u][actor] += record::len(e[0]).max(1);
            match e[0] {
                op::CREDIT => {
                    let w = &mut words[at(e[1], e[2])][word(e[3]).unwrap()];
                    *w = w.wrapping_add(e[4]);
                }
                op::CB => match e[2] {
                    a if a == Action::Push.word() => streams[u][stream(e[1])][0] += 1,
                    a if a == Action::Pop.word() => streams[u][stream(e[1])][1] += 1,
                    _ => {}
                },
                op::WRITE_L1_MCAST => {
                    let [x0, y0, x1, y1] = e[1].to_le_bytes();
                    for (y, x) in (y0..=y1).flat_map(|y| (x0..=x1).map(move |x| (y, x))) {
                        let t = at(x as u32, y as u32);
                        // The NIU leaves the sender out.
                        if t == u {
                            continue;
                        }
                        match word(e[3]) {
                            Some(w) => words[t][w] = words[u][w],
                            None => {
                                let sent = slots[u][&e[4]];
                                slots[t].insert(e[3], sent);
                            }
                        }
                    }
                }
                op::WRITE_L1 | record::SCATTER => {
                    // A partial of several requests is one write of the subblock.
                    let first = p == 0 || list[p - 1][0] != op::WRITE_L1;
                    wrote[u] += first as usize;
                    if out[u] != wrote[u] {
                        return Err(format!(
                            "unit {u} writes subblock {} for {}",
                            out[u], wrote[u]
                        ));
                    }
                    if e[0] == op::WRITE_L1 {
                        partial[at(e[1], e[2])] = out[u];
                    }
                }
                record::GATHER if e[1] & record::GATHER_A_RESIDENT != 0 => {
                    let (slot, read) = read_of(&list[p..]);
                    slots[u].insert(slot, read);
                }
                _ => {}
            }
        }
        for (u, unit) in units.iter().enumerate() {
            if pc[u] != [unit.b.len(), 2 * unit.kernels.len(), unit.nc.len()] {
                return Err(format!("unit {u} stalls at {:?}", pc[u]));
            }
            if words[u] != [0; WORDS] {
                return Err(format!("unit {u}'s words end at {:?}", words[u]));
            }
        }
        Ok(())
    }

    const CASES: [([usize; 3], Shape); 4] = [
        (
            [30, 9, 24],
            Shape {
                rows: 2,
                kq: 3,
                parts: 1,
                groups: 2,
                ring: 4,
            },
        ),
        (
            [30, 12, 32],
            Shape {
                rows: 2,
                kq: 2,
                parts: 2,
                groups: 2,
                ring: 3,
            },
        ),
        (
            [30, 24, 24],
            Shape {
                rows: 2,
                kq: 2,
                parts: 4,
                groups: 1,
                ring: 5,
            },
        ),
        (
            [10, 9, 34],
            Shape {
                rows: 1,
                kq: 3,
                parts: 1,
                groups: 3,
                ring: 3,
            },
        ),
    ];

    /// Every chunk a unit's kernel takes, and every partial, is there under any interleaving of the
    /// units, some far slower than others: what ttsim, whose requests complete in order, cannot show.
    #[test]
    fn a_stream_lands_what_each_unit_would_have_read_under_any_interleaving() {
        for (tiles, s) in CASES {
            let (own, _) = product(tiles, s, Feed::Own);
            let (streamed, at) = product(tiles, s, Feed::Stream);
            let units = units(&own, &streamed);
            for seed in 0..40 {
                run(&units, &at, seed)
                    .unwrap_or_else(|e| panic!("{tiles:?} {s:?} seed {seed}: {e}"));
            }
        }
    }

    /// What [`choose`] cuts: Muse Glimmer 1.5's chunk products as they were timed fastest, or
    /// within the model's error of it, and over a sweep of shapes nothing that a builder or
    /// `session::linked_groups` then refuses.
    #[test]
    fn a_chosen_cut_builds_and_its_lists_are_cut() {
        let tiles: Vec<(u8, u8)> = (2..12)
            .flat_map(|y| (1..=7).chain(10..=14).map(move |x| (x, y)))
            .collect();
        let cut = |[m, k, n]: [usize; 3], stored: TileFormat, fidelity: Fidelity| {
            let bfp = crate::bfp::BfpFormat::of(stored).unwrap();
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc_elem(&mut alloc, m * 32, k * 32, Elem::BF16).unwrap();
            let laid = alloc.alloc_laid([k, n], bfp.slot_bytes(), tensor::Layout::ByColumn);
            let b = crate::bfp::BfpTensor::from_parts(k * 32, n * 32, bfp, laid.unwrap());
            let b = DramTensor::from_bfp(b);
            let s = choose(&a, &b, fidelity, tiles.len())?;
            let work = jobs(
                &mut alloc,
                &a,
                &b,
                s,
                fidelity,
                Out::Bf16,
                Feed::Stream,
                &tiles,
                None,
            );
            let work = work.unwrap_or_else(|e| panic!("[{m}, {k}, {n}] {s:?}: {e}"));
            crate::session::linked_groups(&work.jobs, tiles.len())
                .unwrap_or_else(|e| panic!("[{m}, {k}, {n}] {s:?}: {e}"));
            Some(s)
        };
        let shape = |kq, parts, groups| Shape {
            rows: 2,
            kq,
            parts,
            groups,
            ring: 3,
        };
        for (tiles, want) in [
            ([30, 208, 624], shape(26, 2, 4)),
            ([30, 312, 208], shape(26, 4, 2)),
            ([30, 208, 136], shape(26, 2, 4)),
            ([30, 64, 208], shape(32, 1, 8)),
        ] {
            let bfp8 = |fidelity| cut(tiles, TileFormat::BFP8, fidelity);
            assert_eq!(bfp8(Fidelity::HiFi2), Some(want), "{tiles:?}");
            assert_eq!(bfp8(Fidelity::HiFi4), None, "only what was measured");
            for stored in [TileFormat::BFP4, TileFormat::BFP2] {
                let s = cut(tiles, stored, Fidelity::HiFi2);
                println!("{tiles:?} {stored:?}: {s:?}");
                assert!(s.is_some(), "{tiles:?} {stored:?}");
            }
        }
        let two_strips = cut([4, 208, 624], TileFormat::BFP8, Fidelity::HiFi2);
        assert_eq!(two_strips, None);
        // In all of L1, and under a capture's persistent region.
        let data = tt_isa::l1::DATA;
        let stored = [TileFormat::BFP8, TileFormat::BFP4, TileFormat::BFP2];
        let ends = [(data.end, 20), (data.base + data.len() / 2, 0)];
        for (stored, (end, least)) in stored.into_iter().flat_map(|f| ends.map(|e| (f, e))) {
            let before = crate::l1::set_arena_end(end);
            let mut chosen = 0;
            for m in [16, 23, 30, 32, 64] {
                for k in [64, 80, 129, 208, 400] {
                    for n in [31, 136, 208, 624] {
                        if let Some(s) = cut([m, k, n], stored, Fidelity::HiFi2) {
                            chosen += 1;
                            println!("[{m}, {k}, {n}] {stored:?} below {end:#x}: {s:?}");
                        }
                    }
                }
            }
            crate::l1::set_arena_end(before);
            println!("{chosen} of the sweep's {stored:?} shapes stream below {end:#x}");
            assert!(chosen > least, "{chosen}");
        }
    }

    /// All of `K` in one chunk and several subblocks: each chunk ends a subblock, so the packer, two
    /// chunks ahead of NC, would write a result over one not yet sent. One subblock has no next.
    #[test]
    fn several_subblocks_of_one_chunk_each_are_refused() {
        for feed in [Feed::Own, Feed::Stream] {
            for (n, kq, builds) in [(24, 3, true), (24, 9, false), (2 * WIDTH, 9, true)] {
                let s = Shape { kq, ..CASES[0].1 };
                assert_eq!(built([30, 9, n], s, feed).is_ok(), builds, "{n} {kq}");
            }
        }
    }

    /// The negative control: a sender that waits for one free fewer than it has readers overwrites
    /// a slot in use.
    #[test]
    fn a_sender_short_of_one_free_is_caught() {
        for (tiles, s) in CASES {
            let (own, _) = product(tiles, s, Feed::Own);
            let (streamed, at) = product(tiles, s, Feed::Stream);
            let mut units = units(&own, &streamed);
            for e in units.iter_mut().flat_map(|u| &mut u.nc) {
                if e[0] == op::WAIT_CREDIT && e[1] >= credit_word(FREED) {
                    e[2] = e[2].saturating_sub(1);
                }
            }
            assert!(
                (0..40).any(|seed| run(&units, &at, seed).is_err()),
                "{tiles:?} {s:?}: no interleaving shows it"
            );
        }
    }
}
