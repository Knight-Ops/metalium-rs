//! A role program with its block repeats: the instructions as the program
//! slot holds them, and `(start, len, count)` loops the role runner expands
//! as it pushes (`tt_isa::mailbox::loops`: a header stored with the program).
//!
//! How a body too long for the 32-entry replay buffer (`frontend::REPLAY`)
//! runs without being unrolled into the 8192-word program slot: an SFPU row
//! loop of 300 instructions is stored once and pushed 32 times. Nothing here
//! is an instruction of its own -- the loops are a header stored with the
//! program, flagged in its length -- and what reaches the coprocessor is exactly
//! [`Code::expand`]'s stream, which is what every model and gate runs.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use tt_isa::isa::Instruction;
use tt_isa::mailbox::loops;

use crate::memo::Keep;

/// `ins[start..start + len]` pushed `count` times where it is stored once.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Loop {
    pub start: u32,
    pub len: u32,
    pub count: u32,
}

impl Loop {
    fn end(self) -> u32 {
        self.start + self.len
    }

    /// What was written to `ins` from `start` on, `count` times.
    pub(crate) fn since(start: usize, ins: &[Instruction], count: usize) -> Loop {
        Loop {
            start: start as u32,
            len: (ins.len() - start) as u32,
            count: count as u32,
        }
    }
}

/// Three role programs and each one's block repeats, as a looped builder returns them.
pub type LoopedRoles = ([Vec<Instruction>; 3], [Vec<Loop>; 3]);

/// The unpack, math and pack roles as a builder returns them, once the runner's [`check`] takes the
/// loops of each; else the role it refuses, and why.
pub(crate) fn looped([unpack, math, pack]: [Code; 3]) -> Result<LoopedRoles, (usize, LoopError)> {
    for (t, role) in [&unpack, &math, &pack].into_iter().enumerate() {
        check(&role.loops, role.ins.len() as u32).map_err(|e| (t, e))?;
    }
    Ok((
        [unpack.ins, math.ins, pack.ins],
        [unpack.loops, math.loops, pack.loops],
    ))
}

/// A kernel's three role programs and their block repeats, as the session stores them once and runs
/// them any number of times ([`crate::tensor::Step::Kernel`]).
///
/// They are told apart by [`Programs::id`], not by their words, so an op has to name the same ones
/// each time it runs: only a cache makes them (`memo::KeptPrograms`).
#[derive(Clone)]
pub struct Programs(Arc<Numbered>);

struct Numbered {
    id: u64,
    /// The programs each role was made for: these, or those it was taken from.
    made_for: [u64; 3],
    roles: [Vec<Instruction>; 3],
    loops: [Vec<Loop>; 3],
    /// Whether it may start while the kernel before it still runs
    /// ([`tt_isa::dataflow::overlap`]'s word), or 0.
    overlap: u32,
}

impl Programs {
    pub(crate) fn new(_: &Keep, roles: LoopedRoles) -> Self {
        Self::numbered(roles)
    }

    /// Programs no cache keeps, for a test's hand-made kernel. An op cannot name it.
    #[cfg(test)]
    pub(crate) fn once(roles: LoopedRoles) -> Self {
        Self::numbered(roles)
    }

    fn numbered((roles, loops): LoopedRoles) -> Self {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let id = MADE.fetch_add(1, Ordering::Relaxed);
        Programs(Arc::new(Numbered {
            id,
            made_for: [id; 3],
            roles,
            loops,
            overlap: 0,
        }))
    }

    /// These, which may start while another of the same `done` and `family` still runs:
    /// [`tt_isa::dataflow::overlap`] says what such a kernel must be.
    pub(crate) fn overlapped(self, _: &Keep, done: tt_isa::sync::Semaphore, family: u16) -> Self {
        let mut made = Arc::into_inner(self.0).expect("made just now, and not shared");
        made.overlap = tt_isa::dataflow::overlap(done, family);
        Programs(Arc::new(made))
    }

    pub(crate) fn overlap(&self) -> u32 {
        self.0.overlap
    }

    /// These with another math role: the unpack and pack roles stay the ones they are.
    pub(crate) fn with_math(&self, _: &Keep, math: Code) -> Self {
        let ([unpack, _, pack], [unpack_loops, _, pack_loops]) =
            (self.roles().clone(), self.loops().clone());
        let made = Self::numbered((
            [unpack, math.ins, pack],
            [unpack_loops, math.loops, pack_loops],
        ));
        let [unpack, _, pack] = self.0.made_for;
        let mut made = Arc::into_inner(made.0).expect("made here");
        made.made_for = [unpack, made.id, pack];
        made.overlap = self.0.overlap;
        Programs(Arc::new(made))
    }

    /// Which programs these are: no two made in a process have one number, and later ones have the
    /// higher.
    pub fn id(&self) -> u64 {
        self.0.id
    }

    /// Which role `t` this is: one role of several programs ([`Programs::with_math`]) has one number.
    pub(crate) fn role_id(&self, t: usize) -> u64 {
        self.0.made_for[t]
    }

    /// The unpack, math and pack roles' instructions, a repeated block once.
    pub fn roles(&self) -> &[Vec<Instruction>; 3] {
        &self.0.roles
    }

    pub fn loops(&self) -> &[Vec<Loop>; 3] {
        &self.0.loops
    }

    /// Role `t`'s program with its repeats.
    pub fn code(&self, t: usize) -> Code {
        Code {
            ins: self.0.roles[t].clone(),
            loops: self.0.loops[t].clone(),
        }
    }

    /// Of the words and repeats, whichever programs these are.
    #[cfg(debug_assertions)]
    pub(crate) fn digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for role in self.roles() {
            role.len().hash(&mut h);
            role.iter().for_each(|i| i.word().hash(&mut h));
        }
        self.loops().hash(&mut h);
        self.overlap().hash(&mut h);
        h.finish()
    }
}

/// Word for word, whichever programs these are.
#[cfg(test)]
impl PartialEq for Programs {
    fn eq(&self, other: &Self) -> bool {
        self.roles() == other.roles() && self.loops() == other.loops()
    }
}

impl std::fmt::Debug for Programs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Programs")
            .field("roles", self.roles())
            .field("loops", self.loops())
            .finish()
    }
}

/// Why a program's loops cannot be handed to the runner.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LoopError {
    /// More than `mailbox::loops::MAX`.
    #[error("{0} block repeats, past the runner's {max}", max = loops::MAX)]
    TooMany(usize),
    /// A field does not fit `mailbox::loops::entry`, or a loop runs past the
    /// program.
    #[error("block repeat {0:?} does not fit the runner's table")]
    Field(Loop),
    /// A loop over the whole program, which the runner would push once.
    #[error("block repeat {0:?} leaves no word of its program outside")]
    Whole(Loop),
    /// Two loops overlap without one holding the other, or one is three deep.
    #[error("block repeats {0:?} and {1:?} neither disjoint nor nested once")]
    Nesting(Loop, Loop),
}

/// Instructions and the loops over them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Code {
    pub ins: Vec<Instruction>,
    pub loops: Vec<Loop>,
}

impl Code {
    /// The plain program: no loops.
    pub fn plain(ins: Vec<Instruction>) -> Self {
        Code {
            ins,
            loops: Vec::new(),
        }
    }

    /// `self`, then `next`: `next`'s loops moved past `self`'s instructions.
    pub fn then(mut self, next: Code) -> Code {
        self.append(&next);
        self
    }

    /// [`Code::then`] in place.
    pub(crate) fn append(&mut self, next: &Code) {
        let shift = self.ins.len() as u32;
        self.ins.extend_from_slice(&next.ins);
        self.loops.extend(next.loops.iter().map(|l| Loop {
            start: l.start + shift,
            ..*l
        }));
    }

    /// The stream the runner pushes: each loop's range `count` times, as
    /// `Pusher::span` walks it (`tt-firmware/src/corpus/pusher.rs`).
    pub fn expand(&self) -> Vec<Instruction> {
        let mut out = Vec::new();
        span(&self.ins, &self.loops, 0, self.ins.len() as u32, &mut out);
        out
    }

    /// The first instruction, in the stream the backend receives, that makes the Configuration Unit
    /// read a GPR the Scalar Unit may still be writing (`tt_isa::hazard::Settling`): silicon then
    /// takes the old value, now and then, where ttsim never does. Each loop's body is walked twice,
    /// so what its end leaves unsettled for its start is seen. `MOP`s are left out: no template of
    /// ours writes a GPR or the configuration.
    pub fn unsettled(&self) -> Option<Instruction> {
        use tt_isa::isa::generated::defs;
        let twice = Code {
            ins: self.ins.clone(),
            loops: self
                .loops
                .iter()
                .map(|l| Loop {
                    count: l.count.min(2),
                    ..*l
                })
                .collect(),
        };
        let mut words = twice.expand();
        words.retain(|i| ![defs::MOP.opcode(), defs::MOP_CFG.opcode()].contains(&i.def().opcode()));
        // A replay of slots an earlier program recorded expands to nothing the model knows: the
        // words themselves are walked then.
        let stream = crate::loops::frontend_stream(&words, None).unwrap_or(words);
        let mut settling = tt_isa::hazard::Settling::default();
        stream.into_iter().find(|&i| settling.next(i))
    }

    /// The program as its slot stores it and the length word that names it
    /// (`mailbox::loops`): with loops, a header -- their count, their entries
    /// -- before the code, and `LOOPED` set in the length; without, the code
    /// alone. Checked as the runner checks it.
    pub fn stored(&self) -> Result<(Vec<u32>, u32), LoopError> {
        let code = self.ins.iter().map(|i| i.word());
        if self.loops.is_empty() {
            let words: Vec<u32> = code.collect();
            let n = words.len() as u32;
            return Ok((words, n));
        }
        check(&self.loops, self.ins.len() as u32)?;
        let mut words = vec![self.loops.len() as u32];
        for l in &self.loops {
            words.push(loops::entry(l.start, l.len, l.count).ok_or(LoopError::Field(*l))?);
        }
        words.extend(code);
        let n = words.len() as u32;
        Ok((words, n | loops::LOOPED))
    }

    /// Prepend a `mailbox::params` header to an encoded `(words, len_word)` program, returning
    /// `(words, len_word | PARAMED)`. Validates `1 <= entries.len() <= params::MAX`.
    pub fn pack_params(
        params: &[(tt_isa::mailbox::params::Kind, u32, bool, u32)],
        (body, len_word): (Vec<u32>, u32),
    ) -> Result<(Vec<u32>, u32), &'static str> {
        use tt_isa::mailbox::params;
        if params.is_empty() || params.len() > params::MAX {
            return Err("param count must be in 1..=mailbox::params::MAX");
        }
        if len_word & (tt_isa::ttinsn::FUSED | tt_isa::dataflow::STREAMED) != 0 {
            return Err("PARAMED cannot combine with FUSED or STREAMED");
        }
        let mut out = Vec::with_capacity(1 + params.len() + body.len());
        out.push(params.len() as u32);
        for &(kind, arg_idx, shift16, target) in params {
            out.push(params::entry(kind, arg_idx, shift16, target).ok_or("invalid param entry")?);
        }
        out.extend_from_slice(&body);
        let total_len = out.len() as u32;
        Ok((
            out,
            total_len | (len_word & loops::LOOPED) | params::PARAMED,
        ))
    }

    /// The program as fused `.ttinsn` code (`tt_isa::ttinsn`): RISC-V code that pushes
    /// [`Code::expand`]'s stream by executing it, its loops counted loops. Checked three ways
    /// before it is returned: the loops as the runner checks them, the code by
    /// `tt_isa::ttinsn::validate` (the gate for code written at run time), and its pushes, run
    /// on the host, against [`Code::expand`] word for word. `Err` for a program with no fused
    /// form (a seed directive, a body past a branch's reach), which the runner pushes instead.
    pub fn fused(&self) -> Result<Vec<u32>, FuseError> {
        use tt_isa::ttinsn;
        check(&self.loops, self.ins.len() as u32).map_err(FuseError::Loops)?;
        let code: Vec<u32> = self.ins.iter().map(|i| i.word()).collect();
        let ls: Vec<(u32, u32, u32)> = self
            .loops
            .iter()
            .map(|l| (l.start, l.len, l.count))
            .collect();
        let mut out = vec![0; code.len() + 4 * ls.len() + 1];
        let n = ttinsn::emit(&code, &ls, &mut out).map_err(FuseError::Refused)?;
        out.truncate(n);
        let want = self.expand();
        let mut at = 0;
        let mut same = true;
        ttinsn::execute(&out, |w| {
            same &= want.get(at).is_some_and(|i| i.word() == w);
            at += 1;
        })
        .map_err(FuseError::Refused)?;
        if !same || at != want.len() {
            return Err(FuseError::Differs);
        }
        Ok(out)
    }
}

/// Why a program has no fused form ([`Code::fused`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuseError {
    Loops(LoopError),
    Refused(tt_isa::ttinsn::Refusal),
    /// The fused code would push other words than the runner: never expected, and refused.
    Differs,
}

/// The runner's rules: at most `MAX` loops, inside the program and none of them all of it, any two
/// disjoint or one inside the other, at most two deep.
pub fn check(ls: &[Loop], len: u32) -> Result<(), LoopError> {
    if ls.len() > loops::MAX {
        return Err(LoopError::TooMany(ls.len()));
    }
    for &l in ls {
        if l.end() > len || loops::entry(l.start, l.len, l.count).is_none() {
            return Err(LoopError::Field(l));
        }
        if (l.start, l.end()) == (0, len) && l.count > 1 {
            return Err(LoopError::Whole(l));
        }
    }
    for &a in ls {
        let mut depth = 0;
        for &b in ls {
            if a == b {
                continue;
            }
            let disjoint = a.end() <= b.start || b.end() <= a.start;
            let inside =
                b.start <= a.start && a.end() <= b.end() && (a.start, a.len) != (b.start, b.len);
            let around =
                a.start <= b.start && b.end() <= a.end() && (a.start, a.len) != (b.start, b.len);
            if !(disjoint || inside || around) {
                return Err(LoopError::Nesting(a, b));
            }
            depth += usize::from(inside);
        }
        if depth > 1 {
            return Err(LoopError::Nesting(a, a));
        }
    }
    Ok(())
}

fn span(ins: &[Instruction], ls: &[Loop], lo: u32, hi: u32, out: &mut Vec<Instruction>) {
    let mut at = lo;
    loop {
        let next = ls
            .iter()
            .filter(|l| l.start >= at && l.end() <= hi && (l.start, l.end()) != (lo, hi))
            .min_by_key(|l| (l.start, std::cmp::Reverse(l.len)))
            .copied();
        let Some(l) = next else {
            out.extend_from_slice(&ins[at as usize..hi as usize]);
            return;
        };
        out.extend_from_slice(&ins[at as usize..l.start as usize]);
        for _ in 0..l.count {
            span(ins, ls, l.start, l.end(), out);
        }
        at = l.end();
    }
}

/// What a role's stream does to the unpackers and packer, run on the host: the
/// `Config` words every `UNPACR` and `PACR` reads, and the stream with the
/// address plumbing (`SETDMAREG`, `ADDDMAREG`, `WRCFG`, `NOP`, and the
/// [`PackWalk`]'s) left out. The oracle of a looped role against its unrolled form.
#[cfg(test)]
pub(crate) fn transfers(
    stream: &[Instruction],
) -> (Vec<std::collections::BTreeMap<u32, u32>>, Vec<u32>) {
    let mut gpr = [0u32; 64];
    let mut config = std::collections::BTreeMap::new();
    let (mut seen, mut rest) = (Vec::new(), Vec::new());
    let mut walk = PackWalk::default();
    let stream =
        crate::loops::frontend_stream(stream, None).expect("recorded before it is replayed");
    for i in stream {
        let op = |name: &str| i.operand(name).expect(name);
        match i.def().key() {
            "SETDMAREG_Immediate" => {
                let (half, v) = (op("ResultHalfReg"), op("NewValue"));
                let (r, shift) = ((half / 2) as usize, 16 * (half % 2));
                gpr[r] = gpr[r] & !(0xFFFF << shift) | v << shift;
            }
            "ADDDMAREG" => {
                let (l, r) = (op("LeftReg") as usize, op("RightReg") as usize);
                gpr[op("ResultReg") as usize] = gpr[l].wrapping_add(gpr[r]);
            }
            "WRCFG" => {
                assert_eq!(op("Is128Bit"), 0);
                config.insert(op("CfgIndex"), gpr[op("InputReg") as usize]);
            }
            "NOP" | "SFPNOP" => {}
            _ if i == crate::datapath::gpr_settled() => {}
            _ if walk.sets(i) => {}
            "PACR_BH" => {
                let mut config = config.clone();
                walk.pack(i, &mut config);
                seen.push(config);
                rest.push(i.word() & !(0b11 << 15)); // Its `AddrMod` is the walk's.
            }
            _ => {
                if i.def().mnemonic() == "UNPACR" {
                    seen.push(config.clone());
                }
                rest.push(i.word());
            }
        }
    }
    (seen, rest)
}

/// Where the packer's address counters are (`Packers/InputAddressGenerator.md`,
/// `OutputAddressGenerator.md`): the `Dst` row and the output step that the next `PACR` adds to its
/// configuration, and the address modifiers that move them.
#[cfg(test)]
#[derive(Default)]
struct PackWalk {
    row: u32,
    output: u32,
    mods: [u16; 2],
}

#[cfg(test)]
impl PackWalk {
    /// Where [`Self::pack`] puts the row of a tile, which no `Config` word has.
    const ROW: u32 = u32::MAX;

    /// Takes `i` if all it does is place the packer, or wait for its configuration.
    fn sets(&mut self, i: Instruction) -> bool {
        use tt_isa::backend::{wait_for_config, wait_for_packer, Before};
        use tt_isa::cfg::generated::thread;
        let op = |name: &str| i.operand(name).expect(name);
        match i.def().key() {
            "SETC16" => {
                let first = u32::from(thread::ADDR_MOD_PACK_SEC0_YsrcIncr.addr32());
                let entry = op("CfgIndex").checked_sub(first).filter(|&e| e < 2);
                if let Some(entry) = entry {
                    self.mods[entry as usize] = op("NewValue") as u16;
                }
                entry.is_some() || i == crate::datapath::state_id()
            }
            "SETADCXX" | "SETADCZW" => op("PK") == 1,
            "SETADCXY" if op("PK") == 1 => {
                assert_eq!([op("Y0Val"), op("Y1Val")], [0, 0], "{i:?}");
                if op("Y0") == 1 {
                    self.row = 0;
                }
                if op("Y1") == 1 {
                    self.output = 0;
                }
                true
            }
            _ => i == wait_for_packer(Before::CONFIG) || i == wait_for_config(Before::PACKER),
        }
    }

    /// Folds the counters into the words `config` of the `PACR` `i`, and moves them on.
    fn pack(&mut self, i: Instruction, config: &mut std::collections::BTreeMap<u32, u32>) {
        use tt_isa::cfg::generated::{global, pack0, thcon, thread};
        let stride = pack0::PCK0_ADDR_CTRL_XY_REG_1_Ystride;
        let bytes = config.get_mut(&stride.addr32().into()).map_or(0, |word| {
            let bytes = stride.extract(*word);
            *word = stride.insert(*word, 0);
            bytes
        });
        // Whole tiles of `Dst` are the offset's, as a pack configured for each tile has them.
        let (tile, row) = (self.row & !63, self.row & 63);
        for (word, by) in [
            (
                thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32().into(),
                self.output * bytes % crate::datapath::PACK_OUT_REACH_BYTES / 16,
            ),
            (
                global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset.addr32().into(),
                tile,
            ),
            (Self::ROW, row),
        ] {
            *config.entry(word).or_default() += by;
        }
        let moved = self.mods[i.operand("AddrMod").expect("AddrMod") as usize];
        self.row += u32::from(thread::ADDR_MOD_PACK_SEC0_YsrcIncr.extract(moved));
        self.output += u32::from(thread::ADDR_MOD_PACK_SEC0_YdstIncr.extract(moved));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loops::Item;
    use tt_isa::isa::generated::encode;

    fn ins(n: u32) -> Vec<Instruction> {
        (0..n).map(|k| encode::sfploadi(0, 2, k).unwrap()).collect()
    }

    fn imm(v: &[Instruction]) -> Vec<u32> {
        v.iter().map(|i| i.operand("Imm16").unwrap()).collect()
    }

    /// The runner takes a loop as long as the span it walks for that span itself.
    #[test]
    fn a_loop_over_the_whole_program_is_refused() {
        let all = Loop {
            start: 0,
            len: 4,
            count: 2,
        };
        let code = |words, l| Code {
            ins: ins(words),
            loops: vec![l],
        };
        assert_eq!(code(4, all).stored(), Err(LoopError::Whole(all)));
        assert!(code(5, all).stored().is_ok());
        assert!(code(4, Loop { count: 1, ..all }).stored().is_ok());
    }

    #[test]
    fn nested_loops_expand_as_the_runner_pushes() {
        let c = Code {
            ins: ins(8),
            loops: vec![
                Loop {
                    start: 1,
                    len: 5,
                    count: 2,
                },
                Loop {
                    start: 2,
                    len: 2,
                    count: 3,
                },
            ],
        };
        assert_eq!(
            imm(&c.expand()),
            [0, 1, 2, 3, 2, 3, 2, 3, 4, 5, 1, 2, 3, 2, 3, 2, 3, 4, 5, 6, 7]
        );
        let (words, len) = c.stored().unwrap();
        assert_eq!(
            len,
            11 | loops::LOOPED,
            "two entries, their count, eight words"
        );
        assert_eq!(words[0], 2);
    }

    /// A GPR stepped at a loop's end and written to the configuration at its start is seen where
    /// the loop runs twice, and in a body that is recorded and replayed.
    #[test]
    fn a_loop_that_ends_on_a_stepped_gpr_is_unsettled() {
        use tt_isa::backend::{add_gprs, write_word, ConfigWord, Gpr};
        let step = add_gprs(Gpr::R10, Gpr::R11, Gpr::R10);
        let write = write_word(Gpr::R10, ConfigWord::new(72).unwrap());
        let of = |body: Vec<Instruction>, count| {
            let len = body.len() as u32;
            let loops = vec![Loop {
                start: 1,
                len,
                count,
            }];
            let ins = [ins(1), body].concat();
            Code { ins, loops }.unsettled()
        };
        assert_eq!(of(vec![write, step], 1), None);
        assert_eq!(of(vec![write, step], 9), Some(write));
        let settled = vec![write, step, crate::datapath::gpr_settled()];
        assert_eq!(of(settled, 9), None);
        let body: Vec<Item> = [step, write].map(Item::I).to_vec();
        let replayed = crate::loops::lower_with(&[Item::Repeat { times: 40, body }], false).words;
        assert!(replayed.iter().any(|i| i.def().mnemonic() == "REPLAY"));
        assert_eq!(Code::plain(replayed).unsettled(), Some(write));
    }

    #[test]
    fn fused_code_pushes_the_expansion() {
        let c = Code {
            ins: ins(8),
            loops: vec![
                Loop {
                    start: 1,
                    len: 5,
                    count: 2,
                },
                Loop {
                    start: 2,
                    len: 2,
                    count: 3,
                },
            ],
        };
        let fused = c.fused().unwrap();
        assert_eq!(fused.len(), 8 + 2 * 3 + 1);
        let mut pushed = Vec::new();
        tt_isa::ttinsn::execute(&fused, |w| pushed.push(w)).unwrap();
        let want: Vec<u32> = c.expand().iter().map(|i| i.word()).collect();
        assert_eq!(pushed, want);
    }

    /// Every SFPU kind's three-role kernel, in each broadcast form and the decode form, over one
    /// tile and three: the math role's program fuses, and its fused code pushes its expansion
    /// word for word (checked inside `fused`). The others too, where they have a fused form.
    #[test]
    fn every_sfpu_kernel_fuses() {
        use crate::sfpu::{kernel, ops, ops::Broadcast};
        let mut fused = 0;
        for &kind in crate::sfpu::SfpuOp::ALL {
            for (bcast, rows) in [
                (Broadcast::None, 32),
                (Broadcast::Row, 32),
                (Broadcast::Col, 32),
                (Broadcast::None, 1),
            ] {
                let Some((operands, math)) = ops::code_for_rows(kind, [0.5, 2.0], bcast, rows)
                else {
                    continue;
                };
                for tiles in [1usize, 3] {
                    let layout = kernel::plan_layout(tiles, operands).unwrap();
                    let (ins, loops) = kernel::roles_code(&layout, operands, &math);
                    let code = Code {
                        ins: ins[1].clone(),
                        loops: loops[1].clone(),
                    };
                    // What the runner cannot hold looped is built unrolled (`roles_unrolled`).
                    if code.stored().is_err() {
                        continue;
                    }
                    match code.fused() {
                        Ok(_) => fused += 1,
                        Err(e) => {
                            panic!("kind {kind:#x} {bcast:?} rows {rows} tiles {tiles}: {e:?}")
                        }
                    }
                }
            }
        }
        assert!(fused > 400, "{fused}");
    }

    #[test]
    fn what_the_runner_would_refuse_is_refused() {
        let over = Loop {
            start: 2,
            len: 4,
            count: 2,
        };
        let bad = [
            vec![
                Loop {
                    start: 0,
                    len: 3,
                    count: 2,
                },
                Loop {
                    start: 2,
                    len: 3,
                    count: 2,
                },
            ],
            vec![Loop {
                start: 0,
                len: 9,
                count: 2,
            }],
            vec![
                Loop {
                    start: 0,
                    len: 6,
                    count: 2,
                },
                over,
                Loop {
                    start: 3,
                    len: 1,
                    count: 2,
                },
            ],
            vec![Loop {
                start: 0,
                len: 1,
                count: 129,
            }],
        ];
        for ls in bad {
            assert!(check(&ls, 8).is_err(), "{ls:?}");
        }
    }
}
