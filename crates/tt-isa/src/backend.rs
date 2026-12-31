//! Reading, writing and mutating Tensix backend configuration, and unit waits.
//!
//! The encodings are generated — see [`crate::isa`]. What is here is the layer
//! above, in the same split [`crate::sfpu`] uses: the generated layer encodes what
//! the bits allow, and this layer refuses what the hardware does not honour and
//! cites the page that says so.
//!
//! # Why configuration is written as instructions, not as stores
//!
//! RISC-V can write `Config` with `sw` (see `tt_firmware::cfg`), but it cannot write
//! `ThreadConfig` at all — `SETC16` is the only path, and `UNPACR` with
//! `UnpackToDst` reads `ThreadConfig[CurrentThread].SRCA_SET_SetOvrdWithAddr` and
//! calls `UndefinedBehavior()` if it is set (`UNPACR_Regular.md`), so at least
//! one `SETC16` is mandatory for the unpacker path regardless.
//!
//! Emitting configuration as Tensix instructions also means a host-side test stages
//! it the same way it stages a kernel: as words in `mailbox::PROGRAM`. The firmware
//! stays a runner that pushes words and knows nothing about what they do.
//!
//! # `RMWCIB` is deliberately absent
//!
//! `RMWCIB` writes up to eight bits without a GPR and would be the obvious tool for
//! a sub-word field. **`libttsim_bh.so` has no handler for it** — it carries
//! `tensix_wrcfg` and `tensix_setgpr` but no `rmwcib` symbol of any kind — so a
//! program using it cannot be developed against the simulator. Whole-word `WRCFG`
//! is the path this module takes; see [`ConfigWords`] for how sub-word fields are
//! composed into a word before it is written.

use crate::cfg::{ConfigField, ConfigSpan, ThreadConfigField};
use crate::isa::generated::{encode, typed};
use crate::isa::{self, Bits};

pub use crate::isa::Instruction;

/// Tensix GPRs per thread (`ScalarUnit.md`: `uint32_t GPRs[3][64]`).
pub const GPR_COUNT: u32 = 64;

/// One of the [`GPR_COUNT`] GPRs of the issuing thread.
///
/// A kernel names its registers by the constants, so there is none it can get wrong; [`Gpr::new`] is
/// for an index worked out at run time.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
pub struct Gpr(Bits<6>);

macro_rules! gprs {
    ($($name:ident = $index:literal)*) => {
        impl Gpr {
            $(pub const $name: Gpr = Gpr(Bits::of::<$index>());)*
        }
    };
}

gprs! {
    R0 = 0 R1 = 1 R2 = 2 R3 = 3 R4 = 4 R5 = 5 R6 = 6 R7 = 7
    R8 = 8 R9 = 9 R10 = 10 R11 = 11 R12 = 12 R13 = 13 R14 = 14 R15 = 15
    R16 = 16 R17 = 17 R18 = 18 R19 = 19 R20 = 20 R21 = 21 R22 = 22 R23 = 23
    R24 = 24 R25 = 25 R26 = 26 R27 = 27 R28 = 28 R29 = 29 R30 = 30 R31 = 31
    R32 = 32 R33 = 33 R34 = 34 R35 = 35 R36 = 36 R37 = 37 R38 = 38 R39 = 39
    R40 = 40 R41 = 41 R42 = 42 R43 = 43 R44 = 44 R45 = 45 R46 = 46 R47 = 47
    R48 = 48 R49 = 49 R50 = 50 R51 = 51 R52 = 52 R53 = 53 R54 = 54 R55 = 55
    R56 = 56 R57 = 57 R58 = 58 R59 = 59 R60 = 60 R61 = 61 R62 = 62 R63 = 63
}

impl Gpr {
    /// GPR `index`, if there is one.
    pub const fn new(index: u32) -> Option<Gpr> {
        match Bits::new(index) {
            Some(index) => Some(Gpr(index)),
            None => None,
        }
    }

    pub const fn index(self) -> u32 {
        self.0.get()
    }

    /// The operand that names it.
    pub const fn operand(self) -> Bits<6> {
        self.0
    }

    /// Its two 16-bit halves, as `SETDMAREG` numbers them: `2n`, the low one, and `2n + 1`.
    const fn halves(self) -> [Bits<7>; 2] {
        [Bits::low(self.index() * 2), Bits::low(self.index() * 2 + 1)]
    }
}

/// `Config` words in one bank, and therefore the exclusive upper bound on a
/// `WRCFG` `CfgIndex` (`WRCFG.md`: `if (CfgIndex >= (CFG_STATE_SIZE*4))
/// UndefinedBehavior()`).
pub const CONFIG_INDEX_LIMIT: u32 = crate::cfg::CONFIG_WORDS_PER_BANK;

/// The `Config` word whose every write is a configuration reset.
///
/// `BackendConfiguration.md`: writing anything here, except via `RMWCIB`, zeroes
/// `Config[i][0 .. GLOBAL_CFGREG_BASE_ADDR32]`.
pub const STATE_RESET_EN_ADDR32: u16 = crate::cfg::generated::alu::STATE_RESET_EN.addr32();

/// A `Config` word that `WRCFG` may write whole: one of the bank's, and not `STATE_RESET_EN`.
///
/// `BackendConfiguration.md` says writing *anything* to that word — by any instruction but `RMWCIB`
/// — instantaneously zeroes every `Config` word below `GLOBAL_CFGREG_BASE_ADDR32`. It is a
/// whole-configuration reset wearing the shape of an ordinary field write; [`reset_config`] is the
/// way to say "I meant that".
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ConfigWord(Bits<11>);

impl ConfigWord {
    /// Word `addr32` of the bank.
    pub const fn new(addr32: u16) -> Result<ConfigWord, EncodeError> {
        let index = addr32 as u32;
        if addr32 == STATE_RESET_EN_ADDR32 {
            return Err(EncodeError::WouldResetConfig);
        }
        match Bits::new(index) {
            Some(word) if index < CONFIG_INDEX_LIMIT => Ok(ConfigWord(word)),
            _ => Err(EncodeError::ConfigIndexOutOfBounds { index }),
        }
    }

    /// The word that holds `field`.
    pub const fn of(field: ConfigField) -> Result<ConfigWord, EncodeError> {
        ConfigWord::new(field.addr32())
    }
}

/// `ThreadConfig` entries, and the exclusive upper bound on a `SETC16` `CfgIndex`
/// (`SETC16.md`: `if (CfgIndex >= THD_STATE_SIZE) UndefinedBehavior()`).
pub const THREAD_CONFIG_INDEX_LIMIT: u32 = crate::cfg::THD_STATE_SIZE;

/// Why a backend-configuration, wait or scalar-unit instruction was refused.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EncodeError {
    /// Memory data registers must not alias address or offset registers.
    MemoryRegisterAlias,
    /// A quadword memory transfer silently rounds an unaligned GPR group.
    MisalignedMemoryGroup {
        index: u32,
    },
    BadMaskWidth {
        width: u32,
    },
    BadRotation {
        rotation: u32,
    },
    InvalidMutationTarget {
        index: u16,
    },
    /// A GPR index outside `0..GPR_COUNT`.
    BadGpr {
        index: u32,
    },
    /// A `Config` index `WRCFG` would treat as out of bounds.
    ConfigIndexOutOfBounds {
        index: u32,
    },
    /// A `ThreadConfig` index `SETC16` would treat as out of bounds.
    ThreadConfigIndexOutOfBounds {
        index: u32,
    },
    /// A 128-bit `WRCFG` whose GPR or `Config` index is not a multiple of four.
    ///
    /// The instruction masks both with `& ~3` rather than refusing, so an
    /// unaligned request would silently write somewhere else.
    Misaligned128 {
        gpr: u32,
        index: u32,
    },
    /// A [`ConfigSpan`] that is not the four words a 128-bit `WRCFG` moves.
    SpanNotFourWords {
        words: u32,
    },
    /// A value too large for the field it was to be placed in.
    ValueTooLarge {
        value: u32,
        max: u32,
    },
    /// More distinct `Config` words than a [`ConfigWords`] can hold.
    TooManyWords {
        capacity: usize,
    },
    /// A `WRCFG` aimed at `STATE_RESET_EN`, which would zero most of `Config`.
    WouldResetConfig,
    /// A value too large for its field.
    Field(isa::EncodeError),
}

impl core::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            EncodeError::MisalignedMemoryGroup { index } => write!(
                f,
                "quadword memory transfer GPR {index} must be aligned to four"
            ),
            EncodeError::MemoryRegisterAlias => {
                f.write_str("memory data, address and offset registers must be disjoint")
            }
            EncodeError::BadMaskWidth { width } => {
                write!(f, "mask width {width} is outside 1..=32")
            }
            EncodeError::BadRotation { rotation } => {
                write!(f, "rotation {rotation} is outside 0..=31")
            }
            EncodeError::InvalidMutationTarget { index } => {
                write!(f, "Config word {index} is not an allowed mutation target")
            }
            EncodeError::BadGpr { index } => {
                write!(f, "GPR {index} does not exist; there are {GPR_COUNT}")
            }
            EncodeError::ConfigIndexOutOfBounds { index } => write!(
                f,
                "Config index {index} is past {CONFIG_INDEX_LIMIT}; WRCFG calls that \
                 UndefinedBehavior"
            ),
            EncodeError::ThreadConfigIndexOutOfBounds { index } => write!(
                f,
                "ThreadConfig index {index} is past {THREAD_CONFIG_INDEX_LIMIT}; SETC16 \
                 calls that UndefinedBehavior"
            ),
            EncodeError::Misaligned128 { gpr, index } => write!(
                f,
                "a 128-bit WRCFG needs GPR and Config index aligned to four; got \
                 GPR {gpr}, index {index}"
            ),
            EncodeError::SpanNotFourWords { words } => write!(
                f,
                "a 128-bit WRCFG moves exactly four words; this span is {words}"
            ),
            EncodeError::ValueTooLarge { value, max } => {
                write!(f, "{value} does not fit the field, whose maximum is {max}")
            }
            EncodeError::TooManyWords { capacity } => {
                write!(f, "more than {capacity} distinct Config words")
            }
            EncodeError::WouldResetConfig => write!(
                f,
                "a write to STATE_RESET_EN zeroes every Config word below \
                 GLOBAL_CFGREG_BASE_ADDR32 (BackendConfiguration.md), not just \
                 the field asked for"
            ),
            EncodeError::Field(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for EncodeError {}

pub(crate) const fn check_gpr(index: u32) -> Result<(), EncodeError> {
    if index < GPR_COUNT {
        Ok(())
    } else {
        Err(EncodeError::BadGpr { index })
    }
}

/// Set all 32 bits of Tensix GPR `gpr`, as the two `SETDMAREG` halves that
/// `SETDMAREG_Immediate.md` says it takes.
///
/// Returned in the order they must be pushed. `ResultHalfReg` indexes 16-bit
/// halves, so GPR *n* occupies halves `2n` and `2n + 1`.
pub const fn set_gpr(gpr: Gpr, value: u32) -> [Instruction; 2] {
    let [low, high] = gpr.halves();
    [
        typed::setdmareg_immediate(Bits::low(value), low),
        typed::setdmareg_immediate(Bits::low(value >> 16), high),
    ]
}

/// `ADDDMAREG`: GPR `sum` as `left + right`, modulo 2^32.
pub const fn add_gprs(sum: Gpr, right: Gpr, left: Gpr) -> Instruction {
    typed::adddmareg(sum.operand(), right.operand(), left.operand())
}

/// Write the global backend PRNG seed register.
///
/// Clobbers `gpr`. The caller must select the configuration bank and drain
/// unpack, math and pack work before issuing this sequence: the register also
/// is documented to reset the stochastic conversion generators as well as the
/// Vector Unit. However, `step91_seeded_prng` observes a continuing Vector Unit
/// stream after an identical WRCFG seed write within one program on both
/// Blackhole cards. The separately gated RISC-V full-width configuration-store
/// path, fence and settling interval does restart the stream; this WRCFG helper
/// is a diagnostic register write, not an application RNG contract.
pub const fn write_prng_seed(gpr: Gpr, seed: u32) -> [Instruction; 4] {
    const SEED: ConfigWord = crate::constant!(ConfigWord::of(
        crate::cfg::generated::global::PRNG_SEED_Seed_Val
    ));
    let [low, high] = set_gpr(gpr, seed);
    [low, high, write_word(gpr, SEED), nop()]
}

/// `WRCFG`: copy one GPR into one `Config` word of the bank the issuing thread's
/// `CFG_STATE_ID_StateID` selects.
///
/// Whole words only. A sub-word field has to be composed into the word first —
/// [`ConfigWords`] is what does that — because `WRCFG` overwrites all 32 bits and
/// this module deliberately does not use `RMWCIB` (see the module documentation).
///
/// **The instruction after this one must not consume what it wrote** (`WRCFG.md`,
/// "Instruction scheduling"). [`ConfigWords::program`] places the [`nop`] for you.
pub const fn write_word(gpr: Gpr, word: ConfigWord) -> Instruction {
    typed::wrcfg(gpr.operand(), Bits::ZERO, word.0)
}

/// Zero every `Config` word below `GLOBAL_CFGREG_BASE_ADDR32`, on purpose.
///
/// The spec's own whole-configuration reset: any write to `STATE_RESET_EN` other
/// than by `RMWCIB` does it (`BackendConfiguration.md`). [`ConfigWord`] is never
/// that word because an *accidental* write looks like an ordinary field write;
/// this is the deliberate form. Needed on silicon, where `Config` outlives the
/// program that wrote it -- including tt-metal's: a tile it had used still held
/// `ALU_ACC_CTRL_SFPU_Fp32_enabled = 1`, which changes how `SFPSTORE` lays FP32
/// into `Dst`, and the step 4 gates read the previous run's product. ttsim starts
/// each run with `Config` zero.
///
/// `SETDMAREG` x2, `WRCFG`, then a wait on the Configuration Unit (C12) that
/// holds every following instruction back until the reset has landed.
pub const fn reset_config(gpr: Gpr) -> [Instruction; 4] {
    let [low, high] = set_gpr(gpr, 0);
    let word = Bits::of::<{ STATE_RESET_EN_ADDR32 as u32 }>();
    let reset = typed::wrcfg(gpr.operand(), Bits::ZERO, word);
    [low, high, reset, wait_for_config(Before::EVERYTHING)]
}

/// `WRCFG` in its 128-bit form: copy GPRs `gpr..gpr+4` into the four `Config` words
/// of `span`.
///
/// This is how a `TileDescriptor` reaches
/// `THCON_SEC*_REG0_TileDescriptor` in one instruction rather than four.
///
/// `WRCFG.md` masks both indices with `& ~3` instead of refusing an unaligned one,
/// so a misaligned request would silently write four words somewhere else. Refused
/// here rather than rounded.
pub const fn write_span(gpr: Gpr, span: ConfigSpan) -> Result<Instruction, EncodeError> {
    let gpr = gpr.index();
    if span.words() != 4 {
        return Err(EncodeError::SpanNotFourWords {
            words: span.words() as u32,
        });
    }
    let index = span.addr32() as u32;
    if index >= CONFIG_INDEX_LIMIT {
        return Err(EncodeError::ConfigIndexOutOfBounds { index });
    }
    if gpr % 4 != 0 || index % 4 != 0 {
        return Err(EncodeError::Misaligned128 { gpr, index });
    }
    match encode::wrcfg(gpr, 1, index) {
        Ok(i) => Ok(i),
        Err(e) => Err(EncodeError::Field(e)),
    }
}

/// `SETC16`: write one whole 16-bit `ThreadConfig` entry of the issuing thread.
///
/// Entry-level rather than field-level on purpose. `SETC16` has no mask, so it
/// replaces every field sharing the entry — `CLR_DVALID_SrcA_Disable` and
/// `CLR_DVALID_SrcB_Disable` are both entry 7, for instance. A field-level helper
/// would silently clear the neighbour; [`ThreadConfigEntry`] composes instead.
pub const fn set_thread_entry(addr32: u16, value: u16) -> Result<Instruction, EncodeError> {
    if addr32 as u32 >= THREAD_CONFIG_INDEX_LIMIT {
        return Err(EncodeError::ThreadConfigIndexOutOfBounds {
            index: addr32 as u32,
        });
    }
    match encode::setc16(addr32 as u32, value as u32) {
        Ok(i) => Ok(i),
        Err(e) => Err(EncodeError::Field(e)),
    }
}

/// One `ThreadConfig` entry under construction.
///
/// Starts from a base entry value and sets fields into it, so that a `SETC16` can
/// write several fields of one entry without clearing the rest. The base is the
/// caller's problem: `ThreadConfig` cannot be read back by RISC-V under ttsim
/// (`docs/learnings/ttsim-divergence.md` row 19), so simulator-bound code starts from zero and
/// has to mean it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ThreadConfigEntry {
    addr32: u16,
    value: u16,
}

impl ThreadConfigEntry {
    /// An entry whose every bit is zero.
    pub const fn zeroed(addr32: u16) -> Self {
        ThreadConfigEntry { addr32, value: 0 }
    }

    /// An entry starting from a value read from the hardware.
    pub const fn from_value(addr32: u16, value: u16) -> Self {
        ThreadConfigEntry { addr32, value }
    }

    pub const fn addr32(self) -> u16 {
        self.addr32
    }

    pub const fn value(self) -> u16 {
        self.value
    }

    /// Place `value` into `field`, which must belong to this entry.
    pub const fn set(mut self, field: ThreadConfigField, value: u16) -> Result<Self, EncodeError> {
        if field.addr32() != self.addr32 {
            return Err(EncodeError::ThreadConfigIndexOutOfBounds {
                index: field.addr32() as u32,
            });
        }
        if !field.fits(value) {
            return Err(EncodeError::ValueTooLarge {
                value: value as u32,
                max: field.max_value() as u32,
            });
        }
        self.value = field.insert(self.value, value);
        Ok(self)
    }

    pub const fn encode(self) -> Result<Instruction, EncodeError> {
        set_thread_entry(self.addr32, self.value)
    }
}

/// The `SETC16` of one `ThreadConfig` entry: `values` in its fields, the rest of it zero.
pub const fn thread_entry(values: &[(ThreadConfigField, u16)]) -> Result<Instruction, EncodeError> {
    let Some(&(first, _)) = values.first() else {
        return Err(EncodeError::ThreadConfigIndexOutOfBounds {
            index: THREAD_CONFIG_INDEX_LIMIT,
        });
    };
    let mut entry = ThreadConfigEntry::zeroed(first.addr32());
    let mut i = 0;
    while i < values.len() {
        entry = match entry.set(values[i].0, values[i].1) {
            Ok(entry) => entry,
            Err(e) => return Err(e),
        };
        i += 1;
    }
    entry.encode()
}

/// A Tensix `NOP`.
///
/// Required after `WRCFG` before anything consumes what it wrote
/// (`WRCFG.md`, "Instruction scheduling").
pub const fn nop() -> Instruction {
    typed::nop()
}

/// How many distinct `Config` words one [`ConfigWords`] can stage.
///
/// Fixed rather than growable because `tt-isa` is `no_std` with no allocator.
/// Configuring the unpacker and the packer together touches about twenty-four
/// words, so this is sized for that with room to spare; raising it costs only
/// stack, and [`EncodeError::TooManyWords`] names the limit when it is hit.
pub const MAX_CONFIG_WORDS: usize = 40;

/// `Config` words under construction, keyed by word index.
///
/// `WRCFG` writes whole words, so several fields of one word must be merged before
/// it is written or the last one wins. Accumulating by word also means the emitted
/// program has one `WRCFG` per *word* rather than per field.
///
/// Bits no [`set`](Self::set) call touches are left at the value the word was
/// [`seeded`](Self::seed) with, which is zero unless the caller says otherwise.
/// That is a real assumption, not a safe default: `Config` has no documented
/// power-on value, and ttsim makes a read of a word it has not modelled fatal
/// (`docs/learnings/ttsim-divergence.md` row 21). Seed deliberately.
#[derive(Copy, Clone, Debug)]
pub struct ConfigWords {
    words: [(u16, u32); MAX_CONFIG_WORDS],
    len: usize,
}

impl Default for ConfigWords {
    fn default() -> Self {
        Self::new()
    }
}

impl ConfigWords {
    pub const fn new() -> Self {
        ConfigWords {
            words: [(0, 0); MAX_CONFIG_WORDS],
            len: 0,
        }
    }

    /// [`ConfigWords::set`] for each of `values`, from nothing: the constant part of a kernel's
    /// configuration, which [`crate::constant!`] has the compiler check.
    pub const fn of(values: &[(ConfigField, u32)]) -> Result<Self, EncodeError> {
        let mut words = Self::new();
        match words.set_all(values) {
            Ok(_) => Ok(words),
            Err(e) => Err(e),
        }
    }

    const fn slot(&mut self, addr32: u16) -> Result<&mut u32, EncodeError> {
        let mut i = 0;
        while i < self.len {
            if self.words[i].0 == addr32 {
                return Ok(&mut self.words[i].1);
            }
            i += 1;
        }
        if self.len == MAX_CONFIG_WORDS {
            return Err(EncodeError::TooManyWords {
                capacity: MAX_CONFIG_WORDS,
            });
        }
        if addr32 as u32 >= CONFIG_INDEX_LIMIT {
            return Err(EncodeError::ConfigIndexOutOfBounds {
                index: addr32 as u32,
            });
        }
        self.words[self.len] = (addr32, 0);
        self.len += 1;
        Ok(&mut self.words[self.len - 1].1)
    }

    /// Give a word a starting value, for the bits no field will set.
    pub const fn seed(&mut self, addr32: u16, value: u32) -> Result<&mut Self, EncodeError> {
        match self.slot(addr32) {
            Ok(word) => *word = value,
            Err(e) => return Err(e),
        }
        Ok(self)
    }

    /// Place `value` into `field`, leaving the rest of its word alone.
    pub const fn set(&mut self, field: ConfigField, value: u32) -> Result<&mut Self, EncodeError> {
        if !field.fits(value) {
            return Err(EncodeError::ValueTooLarge {
                value,
                max: field.max_value(),
            });
        }
        match self.slot(field.addr32()) {
            Ok(word) => *word = field.insert(*word, value),
            Err(e) => return Err(e),
        }
        Ok(self)
    }

    /// [`ConfigWords::set`] for each of `values`, in order. A refused one leaves those before it set.
    pub const fn set_all(
        &mut self,
        values: &[(ConfigField, u32)],
    ) -> Result<&mut Self, EncodeError> {
        let mut i = 0;
        while i < values.len() {
            let (field, value) = values[i];
            if let Err(e) = self.set(field, value) {
                return Err(e);
            }
            i += 1;
        }
        Ok(self)
    }

    /// The staged words, in the order they were first touched.
    pub fn words(&self) -> &[(u16, u32)] {
        &self.words[..self.len]
    }

    /// Instructions [`Self::program`] will emit for the words staged so far.
    pub fn program_len(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            self.len * 3 + 1
        }
    }

    /// Emit `SETDMAREG` ×2 + `WRCFG` per staged word, then one `NOP`, into `out`.
    ///
    /// Returns how many instructions were written. `out` must hold at least
    /// [`Self::program_len`]; a slice-filling signature rather than a returned
    /// `Vec` because `tt-isa` is `no_std` with no allocator.
    ///
    /// All of it goes through a single scratch GPR, since each word is consumed by
    /// its `WRCFG` before the next `SETDMAREG` pair overwrites it. The trailing
    /// `NOP` is the separation `WRCFG.md` requires before anything reads the
    /// configuration.
    pub fn program(&self, scratch_gpr: Gpr, out: &mut [Instruction]) -> Result<usize, EncodeError> {
        let needed = self.program_len();
        if out.len() < needed {
            return Err(EncodeError::TooManyWords {
                capacity: out.len(),
            });
        }
        let mut n = 0;
        for &(addr32, value) in self.words() {
            let word = ConfigWord::new(addr32)?;
            [out[n], out[n + 1]] = set_gpr(scratch_gpr, value);
            out[n + 2] = write_word(scratch_gpr, word);
            n += 3;
        }
        if self.len != 0 {
            out[n] = nop();
            n += 1;
        }
        Ok(n)
    }
}

/// `STALLWAIT` block-mask bits B0..B8 (`STALLWAIT.md`, "Block mask").
///
/// Blackhole renumbers these relative to Wormhole, and the specification tells
/// software to abstract the difference rather than hardcode it. This is that
/// abstraction; it is the Blackhole numbering.
pub mod block {
    /// B0 — Miscellaneous Unit, Mover, Scalar Unit, Packer *and* Unpacker.
    pub const ANY_DMA: u32 = 1 << 0;
    /// B1 — Sync Unit.
    pub const SYNC: u32 = 1 << 1;
    /// B2 — Packer.
    pub const PACKER: u32 = 1 << 2;
    /// B3 — Unpackers.
    pub const UNPACKER: u32 = 1 << 3;
    /// B4 — Mover.
    pub const MOVER: u32 = 1 << 4;
    /// B5 — Scalar Unit (ThCon).
    pub const SCALAR: u32 = 1 << 5;
    /// B6 — Matrix Unit (FPU).
    pub const MATRIX: u32 = 1 << 6;
    /// B7 — Configuration Unit.
    pub const CONFIG: u32 = 1 << 7;
    /// B8 — Vector Unit (SFPU).
    pub const SFPU: u32 = 1 << 8;
}

/// `STALLWAIT` condition-mask bits C0..C12 (`STALLWAIT.md`, "Condition mask").
///
/// Each reads "keep on waiting if…", so a set bit is a reason to stall.
pub mod cond {
    /// C0 — the Scalar Unit has memory requests outstanding for this thread.
    pub const SCALAR_OUTSTANDING: u32 = 1 << 0;
    /// C1 — this thread has an instruction anywhere in unpacker 0's pipeline.
    pub const UNPACKER0_BUSY: u32 = 1 << 1;
    /// C2 — this thread has an instruction anywhere in unpacker 1's pipeline.
    pub const UNPACKER1_BUSY: u32 = 1 << 2;
    /// C3 — this thread has an instruction anywhere in the packer pipeline.
    pub const PACKER_BUSY: u32 = 1 << 3;
    /// C4 — this thread has an instruction anywhere in the Matrix Unit pipeline.
    pub const MATRIX_BUSY: u32 = 1 << 4;
    /// C5 — `SrcA[Unpackers[0].SrcBank].AllowedClient != Unpackers`.
    pub const SRCA_NOT_UNPACKER: u32 = 1 << 5;
    /// C6 — `SrcB[Unpackers[1].SrcBank].AllowedClient != Unpackers`.
    pub const SRCB_NOT_UNPACKER: u32 = 1 << 6;
    /// C7 — `SrcA[MatrixUnit.SrcABank].AllowedClient != MatrixUnit`.
    pub const SRCA_NOT_MATRIX: u32 = 1 << 7;
    /// C8 — `SrcB[MatrixUnit.SrcBBank].AllowedClient != MatrixUnit`.
    pub const SRCB_NOT_MATRIX: u32 = 1 << 8;
    /// C9 — the Mover has memory requests outstanding, from any thread.
    pub const MOVER_OUTSTANDING: u32 = 1 << 9;
    /// C10 — this thread's RISC-V core has a request against GPRs, configuration
    /// or TDMA-RISC that has been emitted but not processed.
    pub const RISCV_REQUEST_PENDING: u32 = 1 << 10;
    /// C11 — this thread has an instruction anywhere in the SFPU pipeline.
    pub const SFPU_BUSY: u32 = 1 << 11;
    /// C12 — *any* thread has an instruction in the Configuration Unit pipeline.
    pub const CONFIG_BUSY: u32 = 1 << 12;
}

/// `STALLWAIT` with an arbitrary pair of masks.
///
/// Prefer the paired helpers below. The specification's own notes on the condition
/// mask say which block bit each condition needs, and a condition set without its
/// block bit waits without stopping anything from running past it — which looks
/// like a race rather than a missing bit.
pub const fn stallwait(block_mask: u32, condition_mask: u32) -> Result<Instruction, EncodeError> {
    match encode::stallwait(block_mask, condition_mask) {
        Ok(i) => Ok(i),
        Err(e) => Err(EncodeError::Field(e)),
    }
}

/// Which of this thread's *following* instructions a wait must hold back: the
/// units that consume what the waited-on unit produces.
///
/// `STALLWAIT`'s block mask does not name what to wait *for* -- the condition mask
/// does that -- it names which later instructions stall until the condition
/// clears (`STALLWAIT.md`, "Block mask"). Everything else runs past it. So a wait
/// for unpacker 0 that blocks only B3 (the unpackers) holds back the next
/// `UNPACR` and lets the `SFPLOAD`s that read what it wrote go ahead. The first
/// silicon run of the elementwise gate did exactly that and read `Dst` before the
/// unpacker had written it; ttsim evaluates each unit synchronously and cannot
/// show the race. Every wait helper therefore takes the consumer as an argument
/// it cannot omit, and blocks the producer's own unit in addition.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Before(Bits<9>);

impl Before {
    pub const UNPACKER: Before = Before(Bits::of::<{ block::UNPACKER }>());
    pub const PACKER: Before = Before(Bits::of::<{ block::PACKER }>());
    pub const MATRIX: Before = Before(Bits::of::<{ block::MATRIX }>());
    pub const SFPU: Before = Before(Bits::of::<{ block::SFPU }>());
    pub const CONFIG: Before = Before(Bits::of::<{ block::CONFIG }>());
    pub const SCALAR: Before = Before(Bits::of::<{ block::SCALAR }>());
    pub const SYNC: Before = Before(Bits::of::<{ block::SYNC }>());
    pub const MOVER: Before = Before(Bits::of::<{ block::MOVER }>());
    /// Every unit: a full barrier on this thread. What the end of a program, or
    /// anything a RISC-V core or the host will read afterwards, wants.
    pub const EVERYTHING: Before = Before(Bits::MAX);

    /// Both sets of consumers.
    pub const fn and(self, other: Before) -> Before {
        Before(Bits::low(self.mask() | other.mask()))
    }

    pub const fn mask(self) -> u32 {
        self.0.get()
    }

    /// The block-mask operand that names them.
    pub(crate) const fn operand(self) -> Bits<9> {
        self.0
    }
}

/// `STALLWAIT` for the units a wait is for: `own`, whose work it waits on, and `before`.
const fn stall(own: Before, before: Before, until: Bits<13>) -> Instruction {
    typed::stallwait(own.and(before).operand(), until)
}

/// Hold back `before`, and the Configuration Unit (B7), until no thread has an instruction in the
/// Configuration Unit's pipeline (C12): what this thread wrote to `Config` has landed.
pub const fn wait_for_config(before: Before) -> Instruction {
    stall(Before::CONFIG, before, Bits::of::<{ cond::CONFIG_BUSY }>())
}

/// Drain this thread's scalar memory requests (Blackhole C0), blocking scalar
/// issue and the selected consumers. This does not drain another thread.
pub const fn wait_for_scalar(before: Before) -> Instruction {
    stall(
        Before::SCALAR,
        before,
        Bits::of::<{ cond::SCALAR_OUTSTANDING }>(),
    )
}

/// Drain the shared hardware mover (Blackhole C9), blocking mover issue and
/// selected consumers. The caller must own mover configuration until completion.
pub const fn wait_for_mover(before: Before) -> Instruction {
    stall(
        Before::MOVER,
        before,
        Bits::of::<{ cond::MOVER_OUTSTANDING }>(),
    )
}

/// Wait until this thread has drained unpacker 0 (C1), holding back its own
/// unit (B3) and `before`.
pub const fn wait_for_unpacker0(before: Before) -> Instruction {
    stall(
        Before::UNPACKER,
        before,
        Bits::of::<{ cond::UNPACKER0_BUSY }>(),
    )
}

/// Wait until this thread has drained unpacker 1 (C2), holding back B3 and
/// `before`.
pub const fn wait_for_unpacker1(before: Before) -> Instruction {
    stall(
        Before::UNPACKER,
        before,
        Bits::of::<{ cond::UNPACKER1_BUSY }>(),
    )
}

/// Wait until this thread has drained the packer (C3), holding back B2 and
/// `before`.
pub const fn wait_for_packer(before: Before) -> Instruction {
    stall(Before::PACKER, before, Bits::of::<{ cond::PACKER_BUSY }>())
}

/// Wait until this thread has drained the SFPU (C11), holding back B8 and
/// `before`.
pub const fn wait_for_sfpu(before: Before) -> Instruction {
    stall(Before::SFPU, before, Bits::of::<{ cond::SFPU_BUSY }>())
}

/// Wait until this thread has drained the Matrix Unit (C4), holding back B6 and
/// `before`.
///
/// `ZEROACC` runs on the Matrix Unit, not on the SFPU — easy to get wrong, since
/// everything around it in a `Dst` scrub is SFPU work.
pub const fn wait_for_matrix(before: Before) -> Instruction {
    stall(Before::MATRIX, before, Bits::of::<{ cond::MATRIX_BUSY }>())
}

/// CFGSHIFTMASK ALU operations, in specification order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ConfigOperation {
    Or,
    And,
    Xor,
    Add,
    OrNot,
    AndNot,
    XorNot,
    Sub,
}
/// Replace clears the rotated mask before applying the ALU operation;
/// Preserve applies the operation directly to the existing destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum MaskMode {
    Replace,
    Preserve,
}
/// Scratch words are global across banks. CurrentThread selects slot 0/1/2
/// by issuing thread, not a bank-local value. Serialize shared scratch use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Scratch {
    Slot0,
    Slot1,
    Slot2,
    CurrentThread,
}

/// Read a whole Config word from the issuing thread's selected bank.
/// The wait blocks every subsequent consumer until the Configuration Unit retires.
/// This accepts word indices, never ThreadConfig fields.
pub fn read_word(result_gpr: Gpr, addr32: u16) -> Result<[Instruction; 2], EncodeError> {
    if u32::from(addr32) >= CONFIG_INDEX_LIMIT {
        return Err(EncodeError::ConfigIndexOutOfBounds {
            index: addr32.into(),
        });
    }
    Ok([
        encode::rdcfg(result_gpr.index(), addr32.into()).map_err(EncodeError::Field)?,
        wait_for_config(Before::EVERYTHING),
    ])
}

/// Mutate only scratch words or THCON_SEC0/1_REG3_Base_address.
/// Drain active unpackers before changing base addresses. Scratch is shared
/// across both banks and all threads, so callers must serialize its use.
/// Width is 1–32 bits; rotation is a right rotation of 0–31 bits.
pub fn modify_word(
    target: u16,
    scratch: Scratch,
    operation: ConfigOperation,
    mask_mode: MaskMode,
    width: u32,
    rotation: u32,
) -> Result<[Instruction; 2], EncodeError> {
    use crate::cfg::generated::{global, thcon};
    if ![
        global::SCRATCH_SEC0_val.addr32(),
        global::SCRATCH_SEC1_val.addr32(),
        global::SCRATCH_SEC2_val.addr32(),
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
        thcon::THCON_SEC1_REG3_Base_address.addr32(),
    ]
    .contains(&target)
    {
        return Err(EncodeError::InvalidMutationTarget { index: target });
    }
    if !(1..=32).contains(&width) {
        return Err(EncodeError::BadMaskWidth { width });
    }
    if rotation > 31 {
        return Err(EncodeError::BadRotation { rotation });
    }
    Ok([
        encode::Cfgshiftmask::ZERO
            .cfg_index(target.into())
            .scratch_index(scratch as u32)
            .alu_mode(operation as u32)
            .mask_mode(mask_mode as u32)
            .mask_width(width - 1)
            .rotate_amt(rotation)
            .encode()
            .map_err(EncodeError::Field)?,
        wait_for_config(Before::EVERYTHING),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::generated::{alu, thcon, thread};
    use crate::isa::generated::defs;

    #[test]
    fn diagnostic_seed_sequence_checks_the_register_and_scheduling_bubble() {
        let [lo, hi, write, bubble] = write_prng_seed(Gpr::R8, 0x12345678);
        assert_eq!(lo.operand("NewValue"), Some(0x5678));
        assert_eq!(hi.operand("NewValue"), Some(0x1234));
        assert_eq!(write.operand("CfgIndex"), Some(186));
        assert_eq!(write.operand("InputReg"), Some(8));
        assert_eq!(bubble.def().key(), "NOP");
    }

    #[test]
    fn a_thread_has_sixty_four_gprs() {
        assert_eq!(Gpr::new(GPR_COUNT - 1), Some(Gpr::R63));
        assert_eq!(Gpr::new(GPR_COUNT), None);
        assert_eq!(Gpr::new(u32::MAX), None);
    }

    #[test]
    fn set_gpr_writes_both_halves_in_push_order() {
        let [low, high] = set_gpr(Gpr::R3, 0xDEAD_BEEF);
        // `ResultHalfReg` indexes 16-bit halves, so GPR 3 is halves 6 and 7.
        assert_eq!(low.operand("ResultHalfReg"), Some(6));
        assert_eq!(low.operand("NewValue"), Some(0xBEEF));
        assert_eq!(high.operand("ResultHalfReg"), Some(7));
        assert_eq!(high.operand("NewValue"), Some(0xDEAD));
    }

    #[test]
    fn write_word_names_the_config_index() {
        let insn = write_word(Gpr::R3, ConfigWord::new(72).unwrap());
        assert_eq!(insn.def().key(), "WRCFG");
        assert_eq!(insn.operand("InputReg"), Some(3));
        assert_eq!(insn.operand("Is128Bit"), Some(0));
        assert_eq!(insn.operand("CfgIndex"), Some(72));
    }

    #[test]
    fn write_span_is_the_128_bit_form() {
        let span = thcon::THCON_SEC0_REG0_TileDescriptor;
        let insn = write_span(Gpr::R4, span).unwrap();
        assert_eq!(insn.operand("Is128Bit"), Some(1));
        assert_eq!(insn.operand("InputReg"), Some(4));
        assert_eq!(insn.operand("CfgIndex"), Some(span.addr32() as u32));
    }

    /// `WRCFG.md` masks both indices with `& ~3` rather than refusing, so an
    /// unaligned 128-bit write silently lands four words away. Refused here.
    #[test]
    fn a_misaligned_128_bit_write_is_refused_rather_than_rounded() {
        let span = thcon::THCON_SEC0_REG0_TileDescriptor;
        assert!(span.addr32() % 4 == 0, "the span itself is aligned");
        assert_eq!(
            write_span(Gpr::R5, span),
            Err(EncodeError::Misaligned128 {
                gpr: 5,
                index: span.addr32() as u32
            })
        );
    }

    /// The trap that makes a field write into a configuration reset.
    #[test]
    fn writing_state_reset_en_is_refused() {
        assert_eq!(STATE_RESET_EN_ADDR32, alu::STATE_RESET_EN.addr32());
        assert_eq!(
            ConfigWord::new(STATE_RESET_EN_ADDR32),
            Err(EncodeError::WouldResetConfig)
        );
        // And it is reachable the obvious way, so the refusal is load-bearing.
        let mut words = ConfigWords::new();
        words.set(alu::STATE_RESET_EN, 1).unwrap();
        let mut out = [nop(); 8];
        assert_eq!(
            words.program(Gpr::R0, &mut out).err(),
            Some(EncodeError::WouldResetConfig)
        );
    }

    #[test]
    fn out_of_bounds_indices_are_refused() {
        assert_eq!(
            ConfigWord::new(CONFIG_INDEX_LIMIT as u16),
            Err(EncodeError::ConfigIndexOutOfBounds {
                index: CONFIG_INDEX_LIMIT
            })
        );
        assert_eq!(
            set_thread_entry(THREAD_CONFIG_INDEX_LIMIT as u16, 0),
            Err(EncodeError::ThreadConfigIndexOutOfBounds {
                index: THREAD_CONFIG_INDEX_LIMIT
            })
        );
    }

    /// The whole point of accumulating by word: two fields of one word must merge,
    /// not race, and they must cost one `WRCFG` rather than two.
    #[test]
    fn two_fields_of_one_word_merge_into_a_single_write() {
        let a = alu::RISC_DEST_ACCESS_CTRL_SEC0_fmt;
        let b = alu::RISC_DEST_ACCESS_CTRL_SEC1_fmt;
        assert_eq!(a.addr32(), b.addr32(), "the premise of this test");

        let mut words = ConfigWords::new();
        words.set(a, 3).unwrap().set(b, 2).unwrap();
        assert_eq!(words.words().len(), 1);

        let (addr32, value) = words.words()[0];
        assert_eq!(addr32, a.addr32());
        assert_eq!(a.extract(value), 3, "the first field survived the second");
        assert_eq!(b.extract(value), 2);

        assert_eq!(words.program_len(), 4);
    }

    #[test]
    fn distinct_words_each_get_their_own_write_and_one_trailing_nop() {
        let mut words = ConfigWords::new();
        words
            .set(alu::RISC_DEST_ACCESS_CTRL_SEC1_fmt, 0)
            .unwrap()
            .set(thcon::THCON_SEC0_REG2_Out_data_format, 5)
            .unwrap();

        let mut out = [nop(); 16];
        let n = words.program(Gpr::R0, &mut out).unwrap();
        assert_eq!(n, 7, "two words: (SETDMAREG x2 + WRCFG) x2, then one NOP");
        assert_eq!(out[2].def().key(), "WRCFG");
        assert_eq!(out[5].def().key(), "WRCFG");
        assert_eq!(
            out[6].def().key(),
            "NOP",
            "WRCFG.md requires separation before anything consumes the write"
        );
    }

    #[test]
    fn an_empty_plan_emits_nothing_at_all() {
        let words = ConfigWords::new();
        let mut out = [nop(); 4];
        assert_eq!(words.program_len(), 0);
        assert_eq!(
            words.program(Gpr::R0, &mut out).unwrap(),
            0,
            "not even the NOP"
        );
    }

    #[test]
    fn a_value_too_large_for_its_field_is_refused_rather_than_truncated() {
        let f = alu::RISC_DEST_ACCESS_CTRL_SEC1_fmt;
        let mut words = ConfigWords::new();
        assert_eq!(
            words.set(f, f.max_value() + 1).err(),
            Some(EncodeError::ValueTooLarge {
                value: f.max_value() + 1,
                max: f.max_value()
            })
        );
        assert!(words.words().is_empty(), "a refused set must stage nothing");
    }

    /// `SETC16` has no mask, so it replaces every field sharing the entry. The
    /// entry-level API is what stops a field-level one from clearing a neighbour
    /// silently.
    #[test]
    fn a_thread_config_entry_carries_every_field_that_shares_it() {
        let a = thread::CLR_DVALID_SrcA_Disable;
        let b = thread::CLR_DVALID_SrcB_Disable;
        assert_eq!(a.addr32(), b.addr32(), "the premise of this test");

        let entry = ThreadConfigEntry::zeroed(a.addr32())
            .set(a, 1)
            .unwrap()
            .set(b, 1)
            .unwrap();
        assert_eq!(a.extract(entry.value()), 1);
        assert_eq!(b.extract(entry.value()), 1);

        let insn = entry.encode().unwrap();
        assert_eq!(insn.def().key(), "SETC16");
        assert_eq!(insn.operand("CfgIndex"), Some(a.addr32() as u32));
        assert_eq!(insn.operand("NewValue"), Some(entry.value() as u32));
    }

    #[test]
    fn a_field_from_another_entry_cannot_be_set_into_this_one() {
        let entry = ThreadConfigEntry::zeroed(thread::CLR_DVALID_SrcA_Disable.addr32());
        assert!(entry.set(thread::CFG_STATE_ID_StateID, 1).is_err());
    }

    /// Each helper waits on its own condition, always holds back its own unit --
    /// a condition without its block bit waits without stopping anything -- and
    /// also holds back the consumers it is given.
    #[test]
    fn the_stall_helpers_block_their_own_unit_and_the_named_consumers() {
        for (insn, block, cond) in [
            (
                wait_for_unpacker0(Before::SFPU),
                block::UNPACKER | block::SFPU,
                cond::UNPACKER0_BUSY,
            ),
            (
                wait_for_packer(Before::EVERYTHING),
                Before::EVERYTHING.mask(),
                cond::PACKER_BUSY,
            ),
            (
                wait_for_sfpu(Before::PACKER),
                block::SFPU | block::PACKER,
                cond::SFPU_BUSY,
            ),
            (
                wait_for_matrix(Before::MATRIX),
                block::MATRIX,
                cond::MATRIX_BUSY,
            ),
        ] {
            assert_eq!(insn.def().key(), "STALLWAIT_BH");
            assert_eq!(insn.operand("BlockMask"), Some(block));
            assert_eq!(insn.operand("ConditionMask"), Some(cond));
        }
    }

    /// The case that broke the elementwise gate on silicon: an unpack into `Dst`
    /// followed by SFPU reads of it. The wait must hold the SFPU, not only the
    /// unpackers.
    #[test]
    fn an_unpack_consumed_by_the_sfpu_holds_the_sfpu() {
        let insn = wait_for_unpacker0(Before::SFPU);
        let mask = insn.operand("BlockMask").unwrap();
        assert_ne!(mask & block::SFPU, 0, "the SFPU would run past the wait");
    }

    /// Blackhole renumbers the condition mask relative to Wormhole, so these
    /// constants are the Blackhole ones and must not be reused for the superseded
    /// encoding.
    #[test]
    fn the_stall_masks_are_blackholes() {
        assert_eq!(
            defs::STALLWAIT.page(),
            "TensixTile/TensixCoprocessor/STALLWAIT.md"
        );
        assert!(defs::STALLWAIT.provenance().is_documented_for_blackhole());
        // Nine block bits and thirteen condition bits, per the page's own tables.
        assert_eq!(defs::STALLWAIT.field("BlockMask").unwrap().width(), 9);
        assert_eq!(defs::STALLWAIT.field("ConditionMask").unwrap().width(), 13);
        assert_eq!(block::SFPU, 1 << 8, "B8 is the highest block bit");
        assert_eq!(
            cond::CONFIG_BUSY,
            1 << 12,
            "C12 is the highest condition bit"
        );
    }
}
