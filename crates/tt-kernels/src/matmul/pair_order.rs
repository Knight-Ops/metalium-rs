//! The order a `K`-tile pair's `MVMUL`s take, and the code every pair of a product shares for it.

use super::live_rows::LiveRows;
use super::prelude::{MATH_AM_FI, MATH_AM_GROUP, MATH_AM_HALF, MATH_AM_PHASE};
use super::probes::{half_whole_srcb, PROBE_THROTTLE};
use super::src_route::SrcFormats;
use super::{tile_descriptor, Fidelity, FACE_DATUMS, TILE_DST_ROWS};
use crate::choice::Choice;
use crate::datapath::{config_program, src_thread_config, unpack_src_config, Unpacker, UNPACK};
use crate::emit;
use crate::loops::Item;
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{alu, thcon, thread};
use tt_isa::constant;
use tt_isa::format::{Src, SrcType, TileFormat};
use tt_isa::isa::generated::encode;
use tt_isa::isa::generated::typed::Mvmul;
use tt_isa::isa::{Bits, Instruction};
use tt_isa::matrix::{Banks, Loaded};
use tt_isa::tile::L1Format;

/// What every tile pair of a product shares, built once: the unpack role's prelude and the `Src`
/// configuration it writes (`words`, which a reload writes again after unpacking a prior to
/// `Dst`), the pair's face block on the unpack role (`ub`, 24 words: the replay buffer holds it with
/// [`gpr_step`](super::retarget::gpr_step)), and the pair on the math role.
pub(crate) struct PairCode {
    pub(crate) prelude: Vec<Instruction>,
    pub(crate) words: ConfigWords,
    pub(crate) ub: Vec<Instruction>,
    pub(crate) pair_math: Vec<Item>,
    /// The math role's address modifiers the order needs beyond [`math_prelude`](super::math_prelude)'s, written
    /// after it.
    pub(crate) math_mods: Vec<Instruction>,
    /// The last `MVMUL` of the unit of [`PairOrder::Tiles`], for [`tiles`](Self::tiles) to end otherwise.
    last: Option<Mvmul>,
    /// The unpackers' `X` ranges (and `Z` where an operand is unpacked whole), in the prelude
    /// and again after a reload's `UnpackToDst`.
    pub(crate) adc: Vec<Instruction>,
}

/// The pair of [`PairOrder::Tiles`] in its parts, for a kernel that holds one operand's tile while
/// several of the other's pass, its outputs' tiles one after another in `Dst`.
pub(super) struct TilesPair {
    /// `A`'s tile into `SrcB`, and `B`'s into `SrcA`.
    pub(super) unpack_a: Instruction,
    pub(super) unpack_b: Instruction,
    /// The address modifiers of [`PairEnd`], written once before the pairs.
    pub(super) end_mods: Vec<Instruction>,
    /// The one of them that an SFPU row loop takes for its own step
    /// ([`ROW_LOOP_ADDR_MOD`](crate::sfpu::ROW_LOOP_ADDR_MOD)), to be written again after one.
    pub(super) after_sfpu: Instruction,
    /// The math role's counters to zero, once before a subblock's pairs: each pair's end leaves them
    /// as the next needs them.
    pub(super) reset: Instruction,
    /// The `MVMUL`s of one `k'`, two of which are a pair.
    unit: Vec<Instruction>,
    /// A pair's last `MVMUL`, by its [`PairEnd`].
    ends: [Instruction; 3],
}

/// What a pair's last `MVMUL` does besides: which tiles it hands back, and where it leaves `Dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairEnd {
    /// `B`'s tile back, `A`'s held; on to the next tile of `Dst`.
    KeepA,
    /// `A`'s tile back, `B`'s held; on to the next tile of `Dst`.
    KeepB,
    /// Both back, and `Dst` to the first tile: the end of a `K` step.
    Step,
}

/// Key of the shared block ([`Item::Shared`]) of the `MVMUL`s that every pair has alike.
const PAIR_MVMULS: u32 = 2;

impl TilesPair {
    /// The pairs of `ends`, in order. Each is recorded words and its last `MVMUL`: a word between two
    /// pairs takes a cycle from the Matrix Unit, and at LoFi a pair is only sixteen.
    pub(super) fn pairs(&self, ends: impl IntoIterator<Item = PairEnd>) -> Vec<Item> {
        let (&next_k, alike) = self.unit.split_last().expect("a unit has an `MVMUL`");
        let shared = |body: Vec<Instruction>| Item::Shared {
            key: PAIR_MVMULS,
            body,
        };
        let whole = [&self.unit[..], alike].concat();
        // Half the replay buffer at most, where it can be: what ends a subblock has loops of its own.
        let one_run = whole.len() < tt_isa::frontend::REPLAY_BUFFER as usize / 2;
        let pair = |end: PairEnd| {
            let last = Item::I(self.ends[end as usize]);
            if one_run {
                vec![shared(whole.clone()), last]
            } else {
                let run = || shared(alike.to_vec());
                vec![run(), Item::I(next_k), run(), last]
            }
        };
        ends.into_iter().flat_map(pair).collect()
    }
}

impl PairCode {
    /// Its parts, of a pair in [`PairOrder::Tiles`].
    pub(super) fn tiles(&self) -> TilesPair {
        let (
            &[unpack_a, unpack_b],
            [Item::I(reset), Item::Repeat { body, .. }, Item::I(_)],
            Some(last),
        ) = (&self.ub[..], &self.pair_math[..], self.last)
        else {
            panic!("the tiles order's pair is two unpacks, a reset, its unit and a release")
        };
        let loaded = || {
            let (_, a) = Banks::after_reset().unpack_b(UNPACK);
            a.unpack_a(UNPACK).1
        };
        let to = |addr_mod| Mvmul { addr_mod, ..last };
        let (src_a, src_b, phase) = (Step::Zero, Step::Zero, Step::Zero);
        let end = |dst| AddrMod {
            src_a,
            src_b,
            dst,
            phase,
        };
        let next_tile = end(Step::Up(TILE_DST_ROWS as u16)).words(NEXT_TILE.get());
        // Its carry register stays at the zero of `reset`.
        let first_tile = end(Step::PastCarry(0)).words(FIRST_TILE.get());
        TilesPair {
            unpack_a,
            unpack_b,
            end_mods: [next_tile, first_tile].concat(),
            // The loop writes the entry's `Dst` word alone.
            after_sfpu: first_tile[1],
            reset: *reset,
            unit: Item::unrolled(body),
            // In `PairEnd`'s order. `B` is in `SrcA` and `A` in `SrcB`.
            ends: [
                loaded().mvmul_release_a(to(NEXT_TILE)).0,
                loaded().mvmul_release_b(to(NEXT_TILE)).0,
                loaded().mvmul_release_both(to(FIRST_TILE)).0,
            ],
        }
    }
}

/// The order a K-tile pair's `MVMUL`s take (`docs/guide/matmul.md`). Every
/// order gives each `Dst` 8x16 block the same terms in the same order -- `k'`, then the phases
/// -- so every order's products are the same bits (`matmul::order`'s checker holds each to
/// `order::canonical`); they differ in how close together the `MVMUL`s on one block come
/// (`Dst.md`: a block written is not read again for four cycles) and in the unpacks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PairOrder {
    /// A block's phases back to back, a face at a time: twelve face unpacks a pair.
    Faces,
    /// The same unpacks, each `SrcB` half's phases interleaved with the other half's: two
    /// blocks between a block's `MVMUL`s rather than none.
    PhasesOuter,
    /// [`PairOrder::Tiles`] where both operands' unpacks are measured whole on silicon
    /// ([`TileFormat::whole_tile_unpack`]: FP32 through TF32, and BF16 or BFP as it is, in either
    /// `Src`), else [`PairOrder::Faces`]. The tiles kernel is ~1.4-1.9x the faces kernel alone, and
    /// the 1.7B's prefill 7-14% faster (card 1, `docs/guide/matmul.md`).
    Auto,
    /// `B`'s whole tile in `SrcA` rows 0-63 (one 1,024-datum unpack, each face once a pair),
    /// `A`'s faces one at a time in `SrcB`: five unpacks a pair, four `Dst` blocks between a
    /// block's `MVMUL`s, phases outer. A probe until silicon licenses `SrcA` past row 16
    /// (`docs/guide/matmul.md`).
    SrcAWhole,
    /// `A`'s whole tile in `SrcB` rows 0-63 (or its first face row in 0-31), `B`'s faces one at
    /// a time in `SrcA`: five unpacks a pair. A probe, as [`PairOrder::SrcAWhole`].
    SrcBWhole,
    /// Both tiles whole, `B`'s in `SrcA` and `A`'s in `SrcB`: two unpacks a pair, every `Dst`
    /// block of the output between a block's `MVMUL`s. A probe, as [`PairOrder::SrcAWhole`].
    Tiles,
}

impl PairOrder {
    /// Every order, the faces order first.
    pub const ALL: [PairOrder; 6] = [
        PairOrder::Faces,
        PairOrder::PhasesOuter,
        PairOrder::Auto,
        PairOrder::SrcAWhole,
        PairOrder::SrcBWhole,
        PairOrder::Tiles,
    ];

    /// Which operands an order holds whole: `(B in SrcA, A in SrcB)`.
    pub(super) fn whole(self) -> Option<(bool, bool)> {
        match self {
            PairOrder::SrcAWhole => Some((true, false)),
            PairOrder::SrcBWhole => Some((false, true)),
            PairOrder::Tiles => Some((true, true)),
            _ => None,
        }
    }

    /// The order a product of `fmts` takes: [`PairOrder::Auto`] holds both tiles whole where each
    /// operand's format and `Src` type license it ([`TileFormat::whole_tile_unpack`], measured),
    /// else takes the faces order.
    pub(super) fn resolve(self, fmts: SrcFormats) -> PairOrder {
        match self {
            PairOrder::Auto => {
                let whole = |format: L1Format, out: u32, src: Src| {
                    let format = TileFormat::new(format);
                    [SrcType::Tf32, SrcType::Bf16, SrcType::Fp16]
                        .into_iter()
                        .find(|&to| format.src_codes(to).is_some_and(|(_, o)| o == out))
                        .is_some_and(|to| format.whole_tile_unpack(to, src))
                };
                if whole(fmts.a, fmts.a_out, Src::B) && whole(fmts.b, fmts.b_out, Src::A) {
                    PairOrder::Tiles
                } else {
                    PairOrder::Faces
                }
            }
            o => o,
        }
    }
}

impl std::str::FromStr for PairOrder {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "faces" => Ok(PairOrder::Faces),
            "phases" => Ok(PairOrder::PhasesOuter),
            "auto" => Ok(PairOrder::Auto),
            "srca" => Ok(PairOrder::SrcAWhole),
            "srcb" => Ok(PairOrder::SrcBWhole),
            "tiles" => Ok(PairOrder::Tiles),
            _ => Err("faces, phases, auto, srca, srcb or tiles".into()),
        }
    }
}

static PAIR_ORDER: Choice<PairOrder> = Choice::unset(&PairOrder::ALL);

/// The pair order products are built with: [`set_pair_order`]'s, else `TT_PAIR_ORDER`
/// (`faces`, `phases`, `auto`, and the probes `srca`, `srcb`, `tiles`), else [`PairOrder::Auto`].
pub fn pair_order() -> PairOrder {
    #[cfg(test)]
    if let Some(o) = ORDER_HERE.get() {
        return o;
    }
    PAIR_ORDER.get_or_set(|| crate::config::process().pair_order)
}

#[cfg(test)]
thread_local! {
    /// A host test's own order, on its own thread: tests run side by side in one process.
    pub(crate) static ORDER_HERE: std::cell::Cell<Option<PairOrder>> = const { std::cell::Cell::new(None) };
}

/// Build every product's pairs in `order`, process-wide. The program caches key on it.
pub fn set_pair_order(order: PairOrder) {
    PAIR_ORDER.set(order);
}

/// Address modifiers of [`PairOrder::PhasesOuter`], beside [`math_prelude`](super::math_prelude)'s: the next `SrcB`
/// half at the same phase, and back to the first half at the next phase.
pub const MATH_AM_NEXT_HALF: Bits<3> = Bits::of::<5>();
pub const MATH_AM_NEXT_PHASE: Bits<3> = Bits::of::<6>();

fn phases_outer_mods() -> Vec<Instruction> {
    use thread::*;
    vec![
        crate::datapath::thread_entry(ADDR_MOD_AB_SEC5_SrcBIncr, 8),
        crate::datapath::thread_entry(ADDR_MOD_DST_SEC5_DestIncr, 0),
        crate::datapath::thread_entry(ADDR_MOD_AB_SEC6_SrcBClear, 1),
        crate::datapath::thread_entry(ADDR_MOD_DST_SEC6_FidelityIncr, 1),
    ]
}

/// [`PairCode`] for a product whose first pair is in the slots at `(a0, b0)` (the bases its
/// configuration names until a retarget moves them).
pub(crate) fn pair_code(
    first: (u32, u32),
    fmts: SrcFormats,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
) -> PairCode {
    let words = src_words(first, fmts, b_transposed);
    let pair = Pair {
        phases: fidelity.phases(),
        face_rows: live.face_rows(),
        halves: live.halves(),
        b_transposed,
    };
    let order = pair_order().resolve(fmts);
    let whole = order.whole();
    let (b_whole, a_whole) = whole.unwrap_or_default();
    let adc = pair.adc(b_whole, a_whole);
    let PairOps {
        ub,
        math,
        mods,
        last,
    } = match whole {
        None => pair.faces(order == PairOrder::PhasesOuter),
        Some((true, true)) => pair.both_whole(),
        Some((true, false)) => pair.b_whole(),
        Some((false, _)) => pair.a_whole(),
    };
    let mut prelude = src_thread_config();
    prelude.extend(config_program(&words));
    prelude.extend(adc.iter().copied());
    PairCode {
        prelude,
        words,
        ub,
        pair_math: math,
        math_mods: mods,
        last,
        adc,
    }
}

/// The `Src` configuration of a product: `B` into `SrcA` and `A` into `SrcB`, the first pair's.
fn src_words((a0, b0): (u32, u32), fmts: SrcFormats, b_transposed: bool) -> ConfigWords {
    let mut words = ConfigWords::new();
    unpack_src_config(
        &mut words,
        Unpacker::SrcA,
        tile_descriptor(fmts.b),
        TileFormat::new(fmts.b).image_at(b0.into()),
        fmts.b_out,
    );
    if b_transposed {
        tt_isa::unpacker::stage_transpose(&mut words, false).expect("a Src unpack");
    }
    unpack_src_config(
        &mut words,
        Unpacker::SrcB,
        tile_descriptor(fmts.a),
        TileFormat::new(fmts.a).image_at(a0.into()),
        fmts.a_out,
    );
    emit::built(words.set_all(&[
        (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
        (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0),
    ]));
    let throttle = PROBE_THROTTLE.get().unwrap_or(0);
    if throttle != 0 {
        emit::built(words.set_all(&[
            (thcon::THCON_SEC0_REG2_Throttle_mode, throttle & 0xff),
            (thcon::THCON_SEC1_REG2_Throttle_mode, throttle >> 8),
        ]));
    }
    words
}

/// What an order makes of a pair: its unpacks, its math, and the address modifiers of the math role
/// it needs beyond [`math_prelude`]'s.
///
/// [`math_prelude`]: super::math_prelude
struct PairOps {
    ub: Vec<Instruction>,
    math: Vec<Item>,
    mods: Vec<Instruction>,
    last: Option<Mvmul>,
}

/// What of a pair is computed, and how its `B` lies: what every order works from.
struct Pair {
    phases: u32,
    /// The face rows of an output tile that are live, and the `SrcB` halves of a face.
    face_rows: u32,
    halves: u32,
    b_transposed: bool,
}

/// `u`'s next unpack starts at face `face` of its tile.
fn from_face(u: Unpacker, face: u32) -> Instruction {
    let z = encode::Setadczw::ZERO.z0(1).z0_val(face);
    let z = match u {
        Unpacker::SrcA => z.u0(1),
        Unpacker::SrcB => z.u1(1),
    };
    emit::built(z.encode())
}

/// `u`'s ranges for an unpack of a whole tile.
pub(super) fn whole_tile(u: Unpacker) -> [Instruction; 2] {
    let last = 4 * FACE_DATUMS - 1;
    [crate::datapath::set_adc_x(u, 0, last), from_face(u, 0)]
}

/// One loop of a [`nest`]: how many turns it takes, how far each is from the one before in rows of
/// `Dst`, and the address modifier that takes the `Src` counters on to the next.
#[derive(Clone, Copy)]
struct Turns {
    turns: u32,
    rows: u32,
    next: Bits<3>,
}

/// The `MVMUL`s of `loops`, outermost first, from `Dst` row `row`: each one's row, and the address
/// modifier that ends it, of the innermost loop that has a turn left. The last one's is `end`.
fn nest(loops: &[Turns], row: u32, end: Bits<3>) -> Vec<Mvmul> {
    let mut at = vec![(row, end)];
    for l in loops {
        let turn = |(row, after): (u32, Bits<3>)| {
            (0..l.turns).map(move |t| {
                let last = t + 1 == l.turns;
                (row + t * l.rows, if last { after } else { l.next })
            })
        };
        at = at.into_iter().flat_map(turn).collect();
    }
    at.into_iter()
        .map(|(row, addr_mod)| Mvmul {
            dst_row: emit::dst_row(row),
            addr_mod,
            ..Mvmul::ZERO
        })
        .collect()
}

/// `all`, on banks that stay loaded, added to `out`.
fn mvmuls(
    out: &mut Vec<Instruction>,
    mut loaded: Banks<Loaded, Loaded>,
    all: &[Mvmul],
) -> Banks<Loaded, Loaded> {
    for &mv in all {
        let (i, next) = loaded.mvmul(mv);
        out.push(i);
        loaded = next;
    }
    loaded
}

/// A group's `MVMUL`s but its last, which hands a bank back.
fn but_last(group: &[Mvmul]) -> (Mvmul, &[Mvmul]) {
    let (&last, rest) = group.split_last().expect("a group has an `MVMUL`");
    (last, rest)
}

impl Pair {
    /// The slot's face that is `B`'s face `(k, fj)`: its own, or its `(fj, k)` transposed by the
    /// unpacker.
    fn b_face(&self, k: u32, fj: u32) -> u32 {
        if self.b_transposed {
            2 * fj + k
        } else {
            2 * k + fj
        }
    }

    /// The rows of `SrcA` from a whole `B`'s face `(0, 0)` to its `(0, 1)`, and to its `(1, 0)`.
    fn whole_b_steps(&self) -> (u16, u16) {
        let [fj, k] = [self.b_face(0, 1), self.b_face(1, 0)].map(|face| 16 * face as u16);
        (fj, k)
    }

    /// The unpackers' `X` ranges, and `Z` where an operand is unpacked whole: 1,024 datums, or 512 of
    /// an `A` of which only the first face row is live.
    fn adc(&self, b_whole: bool, a_whole: bool) -> Vec<Instruction> {
        let a_face_rows = if half_whole_srcb() { 1 } else { self.face_rows };
        let mut adc = Vec::new();
        for (u, whole, datums) in [
            (Unpacker::SrcA, b_whole, 4 * FACE_DATUMS),
            (Unpacker::SrcB, a_whole, 2 * a_face_rows * FACE_DATUMS),
        ] {
            let datums = if whole { datums } else { FACE_DATUMS };
            adc.push(crate::datapath::set_adc_x(u, 0, datums - 1));
            if whole {
                adc.push(from_face(u, 0));
            }
        }
        adc
    }

    /// [`PairOrder::Faces`], and [`PairOrder::PhasesOuter`] with `phases_outer`: a face of each
    /// operand at a time.
    fn faces(&self, phases_outer: bool) -> PairOps {
        // With one phase or one half there is nothing to interleave.
        let outer = phases_outer && self.halves == 2 && self.phases > 1;
        let half = |next| Turns {
            turns: self.halves,
            rows: 8,
            next,
        };
        let phase = |next| Turns {
            turns: self.phases,
            rows: 0,
            next,
        };
        let group = if outer {
            [phase(MATH_AM_NEXT_PHASE), half(MATH_AM_NEXT_HALF)]
        } else {
            [half(MATH_AM_HALF), phase(MATH_AM_PHASE)]
        };
        // One tile pair's face block on the unpack role, and on the math role one
        // `fi` unit -- its two `k` halves, the second ending by moving the `Dst`
        // base on two faces: the same words for every pair and, on the math role,
        // for both `fi` (the banks start and end empty), so built once.
        //
        // Each `MVMUL` names its `Dst` row within its `fi` -- the same for both --
        // and the RWCs' `Dst` holds the `fi`'s base, which only the last `MVMUL`
        // of an `fi` moves (`math_prelude`, `MATH_AM_*`).
        let mut ub = Vec::new();
        let mut unit: Option<Vec<Instruction>> = None;
        let mut banks = Banks::after_reset();
        for fi in 0..self.face_rows {
            let mut mb = Vec::new();
            for k in 0..2u32 {
                // `A` is in0 and goes to `SrcB`: its face `(fi, k)`.
                ub.push(from_face(Unpacker::SrcB, 2 * fi + k));
                let (u, with_a) = banks.unpack_b(UNPACK);
                ub.push(u);
                // `B` is in1 and goes to `SrcA`: its faces `(k, fj)`.
                ub.push(from_face(Unpacker::SrcA, self.b_face(k, 0)));
                let (u, both) = with_a.unpack_a(UNPACK);
                ub.push(u);
                let muls = nest(&group, 0, MATH_AM_GROUP);
                let (last, rest) = but_last(&muls);
                let loaded = mvmuls(&mut mb, both, rest);
                let (m, only_a) = loaded.mvmul_release_a(last);
                mb.push(m);
                ub.push(from_face(Unpacker::SrcA, self.b_face(k, 1)));
                let (u, both) = only_a.unpack_a(UNPACK);
                ub.push(u);
                let end = if k == 0 { MATH_AM_GROUP } else { MATH_AM_FI };
                let muls = nest(&group, 16, end);
                let (last, rest) = but_last(&muls);
                let loaded = mvmuls(&mut mb, both, rest);
                let (m, empty) = loaded.mvmul_release_both(last);
                mb.push(m);
                banks = empty;
            }
            match &unit {
                None => unit = Some(mb),
                Some(u) => debug_assert_eq!(u, &mb, "both `fi` units are the same words"),
            }
        }
        // `Dst`, its base, `SrcB` and the phase back to zero, then the unit for each `fi`.
        let reset = constant!(encode::Setrwc::ZERO.src_b(1).dst(1).fidelity(1).encode());
        let unit = unit.expect("two units");
        let math = vec![
            Item::I(reset),
            Item::Repeat {
                times: self.face_rows,
                body: unit.into_iter().map(Item::I).collect(),
            },
        ];
        let mods = if outer {
            phases_outer_mods()
        } else {
            Vec::new()
        };
        PairOps {
            ub,
            math,
            mods,
            last: None,
        }
    }
}

/// The address modifiers of the orders that hold a tile whole in its `Src`, by what each takes the
/// counters on to: the next half of a `SrcB` face, face row, face column, phase, and `K` tile's face
/// row. All of them are written, one an order has no use for as it leaves the counters alone.
const NEXT_HALF: Bits<3> = Bits::ONE;
const NEXT_FI: Bits<3> = Bits::of::<2>();
const NEXT_FJ: Bits<3> = Bits::of::<3>();
const NEXT_PHASE: Bits<3> = Bits::of::<4>();
const NEXT_K: Bits<3> = Bits::of::<5>();
/// Those of a pair's end ([`PairEnd`]), with `Src`'s counters and the phase to zero: the next tile of `Dst`,
/// and back to the first.
const NEXT_TILE: Bits<3> = Bits::of::<6>();
const FIRST_TILE: Bits<3> = Bits::of::<{ crate::sfpu::ROW_LOOP_ADDR_MOD }>();

/// What an address modifier does to one counter of the math role (`RWCs.md`, `ApplyAddrMod`).
#[derive(Clone, Copy, Default)]
enum Step {
    #[default]
    Stay,
    /// Up by so many.
    Up(u16),
    /// To so many past its carry register, which moves with it: past where the last such step left it.
    PastCarry(u16),
    /// It and its carry register to zero.
    Zero,
}

impl Step {
    /// The entry's fields for it: the increment, whether of the carry register, and the clear.
    fn fields(self) -> [u16; 3] {
        match self {
            Step::Stay => [0, 0, 0],
            Step::Up(n) => [n, 0, 0],
            Step::PastCarry(n) => [n, 1, 0],
            Step::Zero => [0, 0, 1],
        }
    }
}

/// One address modifier entry, written whole: what it does to the rows of `SrcA`, `SrcB` and `Dst`,
/// and to the fidelity phase, which has no carry register.
#[derive(Clone, Copy, Default)]
struct AddrMod {
    src_a: Step,
    src_b: Step,
    dst: Step,
    phase: Step,
}

impl AddrMod {
    /// Entry `entry`'s two `ThreadConfig` words, every field named.
    fn words(self, entry: u32) -> [Instruction; 2] {
        let field = |register: &str, f: &str| {
            let name = format!("ADDR_MOD_{register}_SEC{entry}_{f}");
            let mut fields = tt_isa::cfg::generated::ALL_THREAD_CONFIG_FIELDS.iter();
            let found = fields.find(|(n, _)| *n == name);
            found.expect("an entry has all of its fields").1
        };
        let [a, a_carry, a_clear] = self.src_a.fields();
        let [b, b_carry, b_clear] = self.src_b.fields();
        let [dst, dst_carry, dst_clear] = self.dst.fields();
        let [phase, phase_carry, phase_clear] = self.phase.fields();
        assert!(
            dst_clear == 0 && phase_carry == 0,
            "no order clears `Dst`'s rows, and the phase has no carry register"
        );
        [
            emit::thread_entry(&[
                (field("AB", "SrcAIncr"), a),
                (field("AB", "SrcACR"), a_carry),
                (field("AB", "SrcAClear"), a_clear),
                (field("AB", "SrcBIncr"), b),
                (field("AB", "SrcBCR"), b_carry),
                (field("AB", "SrcBClear"), b_clear),
            ]),
            emit::thread_entry(&[
                (field("DST", "DestIncr"), dst),
                (field("DST", "DestCR"), dst_carry),
                (field("DST", "FidelityIncr"), phase),
                (field("DST", "FidelityClear"), phase_clear),
            ]),
        ]
    }
}

/// The orders that hold an operand's tile whole in its `Src` ([`PairOrder::whole`]: `B` in `SrcA`,
/// `A` in `SrcB`), its rows reached through the RWCs: one unpack of the whole tile, and each `MVMUL`'s
/// `Src` rows stepped by the address modifiers. Every block takes `k'`, then the phases, as
/// `matmul::order::canonical` says; the phases are outer to the blocks. `B`'s face `(k, fj)` sits at `SrcA`
/// row 16 z, z its slot's face, and `A`'s `(fi, k)` at `SrcB` row 16 (2 fi + k).
impl Pair {
    fn halves_turn(&self) -> Turns {
        Turns {
            turns: self.halves,
            rows: 8,
            next: NEXT_HALF,
        }
    }

    fn phases_turn(&self) -> Turns {
        Turns {
            turns: self.phases,
            rows: 0,
            next: NEXT_PHASE,
        }
    }

    fn face_rows_turn(&self) -> Turns {
        Turns {
            turns: self.face_rows,
            rows: 32,
            next: NEXT_FI,
        }
    }

    const FACE_COLUMNS: Turns = Turns {
        turns: 2,
        rows: 16,
        next: NEXT_FJ,
    };

    /// [`PairOrder::Tiles`]. Its unit, one a `k'`: phase, `fj`, `fi`, half.
    fn both_whole(&self) -> PairOps {
        let (fj, k) = self.whole_b_steps();
        let mods = [
            AddrMod {
                src_b: Step::Up(8),
                ..Default::default()
            },
            AddrMod {
                src_b: Step::Up(24),
                ..Default::default()
            },
            AddrMod {
                src_a: Step::Up(fj),
                src_b: Step::PastCarry(0),
                ..Default::default()
            },
            AddrMod {
                src_a: Step::PastCarry(0),
                src_b: Step::PastCarry(0),
                phase: Step::Up(1),
                ..Default::default()
            },
            AddrMod {
                src_a: Step::PastCarry(k),
                src_b: Step::PastCarry(16),
                phase: Step::Zero,
                ..Default::default()
            },
        ];
        let (unpack_a, banks) = Banks::after_reset().unpack_b(UNPACK);
        let (unpack_b, loaded) = banks.unpack_a(UNPACK);
        let loops = [
            self.phases_turn(),
            Self::FACE_COLUMNS,
            self.face_rows_turn(),
            self.halves_turn(),
        ];
        let mut unit = Vec::new();
        let muls = nest(&loops, 0, NEXT_K);
        let loaded = mvmuls(&mut unit, loaded, &muls);
        let (release, _) = loaded.release_both();
        PairOps {
            last: muls.last().copied(),
            ..held_whole(vec![unpack_a, unpack_b], mods, 2, unit, release)
        }
    }

    /// [`PairOrder::SrcAWhole`]. Its unit, one an `fi`, `Dst` on 32 rows after each: `k'` (a group,
    /// `A`'s face), phase, `fj`, half.
    fn b_whole(&self) -> PairOps {
        let (fj, k) = self.whole_b_steps();
        let mods = [
            AddrMod {
                src_b: Step::Up(8),
                ..Default::default()
            },
            AddrMod {
                src_a: Step::Zero,
                src_b: Step::Zero,
                dst: Step::Up(32),
                phase: Step::Zero,
            },
            AddrMod {
                src_a: Step::Up(fj),
                src_b: Step::Zero,
                ..Default::default()
            },
            AddrMod {
                src_a: Step::PastCarry(0),
                src_b: Step::Zero,
                phase: Step::Up(1),
                ..Default::default()
            },
            AddrMod {
                src_a: Step::PastCarry(k),
                src_b: Step::Zero,
                phase: Step::Zero,
                ..Default::default()
            },
        ];
        let loops = [self.phases_turn(), Self::FACE_COLUMNS, self.halves_turn()];
        let (u, mut held) = Banks::after_reset().unpack_a(UNPACK);
        let (mut ub, mut unit) = (vec![u], Vec::new());
        for fi in 0..self.face_rows {
            for (k, end) in [(0, NEXT_K), (1, NEXT_FI)] {
                ub.push(from_face(Unpacker::SrcB, 2 * fi + k));
                let (u, loaded) = held.unpack_b(UNPACK);
                ub.push(u);
                let muls = nest(&loops, 0, end);
                let (last, rest) = but_last(&muls);
                let mut group = Vec::new();
                let loaded = mvmuls(&mut group, loaded, rest);
                let (i, next) = loaded.mvmul_release_b(last);
                group.push(i);
                held = next;
                if fi == 0 {
                    unit.extend(group);
                }
            }
        }
        let (release, _) = held.release_a();
        held_whole(ub, mods, self.face_rows, unit, release)
    }

    /// [`PairOrder::SrcBWhole`]. Its unit, one a `k'`: `fj` (a group, `B`'s face), phase, `fi`, half;
    /// `Dst` on 16 rows for `fj` 1.
    fn a_whole(&self) -> PairOps {
        let mods = [
            AddrMod {
                src_b: Step::Up(8),
                ..Default::default()
            },
            AddrMod {
                src_b: Step::Up(24),
                ..Default::default()
            },
            AddrMod {
                src_b: Step::PastCarry(0),
                dst: Step::Up(16),
                phase: Step::Zero,
                ..Default::default()
            },
            AddrMod {
                src_b: Step::PastCarry(0),
                phase: Step::Up(1),
                ..Default::default()
            },
            AddrMod {
                src_b: Step::PastCarry(16),
                dst: Step::PastCarry(0),
                phase: Step::Zero,
                ..Default::default()
            },
        ];
        let loops = [
            self.phases_turn(),
            self.face_rows_turn(),
            self.halves_turn(),
        ];
        let (u, mut held) = Banks::after_reset().unpack_b(UNPACK);
        let (mut ub, mut unit) = (vec![u], Vec::new());
        for k in 0..2 {
            for (fj, end) in [(0, NEXT_FJ), (1, NEXT_K)] {
                ub.push(from_face(Unpacker::SrcA, self.b_face(k, fj)));
                let (u, loaded) = held.unpack_a(UNPACK);
                ub.push(u);
                let muls = nest(&loops, 0, end);
                let (last, rest) = but_last(&muls);
                let mut group = Vec::new();
                let loaded = mvmuls(&mut group, loaded, rest);
                let (i, next) = loaded.mvmul_release_a(last);
                group.push(i);
                held = next;
                if k == 0 {
                    unit.extend(group);
                }
            }
        }
        let (release, _) = held.release_b();
        held_whole(ub, mods, 2, unit, release)
    }
}

/// The pair of an order with a tile held whole: every counter to zero, `unit` `times` over, and the
/// tile given back. `mods` are the entries from [`NEXT_HALF`] on.
fn held_whole(
    ub: Vec<Instruction>,
    mods: [AddrMod; 5],
    times: u32,
    unit: Vec<Instruction>,
    release: Instruction,
) -> PairOps {
    let reset = constant!(encode::Setrwc::ZERO
        .src_a(1)
        .src_b(1)
        .dst(1)
        .fidelity(1)
        .encode());
    PairOps {
        ub,
        math: vec![
            Item::I(reset),
            Item::Repeat {
                times,
                body: unit.into_iter().map(Item::I).collect(),
            },
            Item::I(release),
        ],
        mods: (NEXT_HALF.get()..)
            .zip(mods)
            .flat_map(|(entry, m)| m.words(entry))
            .collect(),
        last: None,
    }
}
