//! Running a three-role kernel on one Tensix tile.
//!
//! Stage the operands, stage each role's program in its slot
//! (`tt_isa::mailbox::PROGRAM_REGION`), start the three role images, wait for
//! all three to report `DONE`, and read back what was asked for.
//!
//! # Two schedules
//!
//! [`Schedule::InOrder`] runs unpack, then math, then pack, each to completion.
//! It needs no synchronisation and is enough for a kernel whose unpacker never
//! gets more than the two `Src` banks ahead.
//!
//! [`Schedule::Concurrent`] is what everything bigger needs. A setup program on
//! thread 0 zeroes the `Dst` rows that will be dumped and initialises the
//! kernel's semaphores; *then* all three roles are released by one write to
//! `SOFT_RESET_0` (`Device::load_and_start_together`). Both halves of that are
//! load-bearing:
//!
//! * A semaphore outlives the program that last used it on silicon, so a
//!   consumer released alongside its own `SEMINIT` could read a stale value
//!   first.
//! * Released one by one, each after loading its image, the first roles of a
//!   short kernel finish before the last has started -- a sequential run by
//!   another name, which hid a missing hand-off on silicon that ttsim showed at
//!   once (divergence row 53).

use std::time::{Duration, Instant};
use tt_device::core_control::{WaitError, WaitLimit};
use tt_device::tlb::WindowKind;
use tt_device::trace::TraceEvent;

use tt_device::{Device, Traffic, Transport, TransportError, Window};
use tt_isa::backend::{self, Before};
use tt_isa::isa::Instruction;
use tt_isa::mailbox::role::Mailbox;
use tt_isa::mailbox::{self, status};
use tt_isa::noc::{NocCoord, NocId};
use tt_isa::sfpu;
use tt_isa::sync::Semaphore;
use tt_isa::tensix::Core;

mod resident;

pub use resident::Resident;

/// A semaphore's starting `Value` and `Max`, set before a concurrent run.
pub type SemaphoreInit = (Semaphore, u8, u8);

/// The three role firmware images, as `(core, image, load address)` for
/// threads 0, 1 and 2: unpack on T0, math on T1, pack on T2, each linked at its
/// core's default reset PC.
pub type RoleImages<'a> = [(Core, &'a [u8], u64); 3];

/// How the three roles are run; see the module documentation.
#[derive(Copy, Clone, Debug)]
pub enum Schedule<'a> {
    InOrder,
    Concurrent(&'a [SemaphoreInit]),
}

/// Pre-filled into every dumped `Dst` datum, so a datum the firmware never
/// wrote is distinguishable from a computed zero.
pub const DUMP_SENTINEL: u32 = 0xDEAD_BEEF;

/// `RISC_DEST_ACCESS_CTRL_SEC*.fmt` 0: `float Dst32b[512][16]`.
pub const DST_FMT_FP32: u32 = 0;

/// A kernel, and what to stage and collect around it.
#[derive(Copy, Clone, Debug)]
pub struct Kernel<'a> {
    /// The programs of threads 0, 1 and 2.
    pub roles: [&'a [Instruction]; 3],
    pub schedule: Schedule<'a>,
    /// Bytes written to L1 first, as `(address, data)`.
    pub stage: &'a [(u64, &'a [u8])],
    /// L1 ranges read afterwards, as `(address, length)`.
    pub read_back: &'a [(u64, usize)],
    /// `Dst` rows the math role copies out through its mailbox, and which are
    /// zeroed before anything runs. At most `mailbox::DUMP_MAX_ROWS`.
    pub dump_rows: u32,
    /// Zero the dumped rows first. `Dst` has no reset value and survives
    /// everything the host can do to a tile from outside.
    pub clear_dst: bool,
    /// `RISC_DEST_ACCESS_CTRL_SEC*.fmt` for the firmware's `Dst` view.
    pub dst_fmt: u32,
    /// Record each role's `START`, `PUSHED` and `RETIRED` through the tile's
    /// timestamper. Silicon only: ttsim does not model the event stream
    /// (divergence row 54).
    pub trace: bool,
    /// A completed run leaves every semaphore of its [`Schedule::Concurrent`]
    /// set as the set initialises it: every post is matched by a take. A
    /// [`Resident`] then skips the setup run of the next kernel with the same
    /// set (`matmul::MatmulSemaphores` says why a matmul qualifies).
    pub restores_semaphores: bool,
    /// Have each role release blocked semaphores before pushing
    /// (`mailbox::UNWEDGE`): a tile reset on silicon.
    pub unwedge: bool,
    /// On silicon, wait this long for a role instead of
    /// `tt_device::core_control::SILICON_MIN_WAIT`: for a run whose failure is an answer the
    /// caller acts on (a tile's first reset, `session::recovery`).
    pub patience: Option<Duration>,
    /// Each role's MOP Expander configuration for this run, loaded by its
    /// runner before the program is pushed (`tt_isa::frontend::mop`,
    /// `mailbox::MOP_CFG`). `None` leaves the expander as it is.
    pub mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    /// Each role's block repeats over its program (`crate::code`,
    /// `mailbox::LOOPS`): the runner pushes each range `count` times.
    pub loops: [&'a [crate::code::Loop]; 3],
}

impl<'a> Kernel<'a> {
    /// A kernel with nothing staged, nothing read back and nothing dumped.
    pub fn new(roles: [&'a [Instruction]; 3], schedule: Schedule<'a>) -> Self {
        Kernel {
            roles,
            schedule,
            stage: &[],
            read_back: &[],
            dump_rows: 0,
            clear_dst: true,
            dst_fmt: DST_FMT_FP32,
            trace: false,
            restores_semaphores: false,
            unwedge: false,
            patience: None,
            mop: [None; 3],
            loops: [&[]; 3],
        }
    }

    /// Role `thread`'s `program` -- its own program, or that with a prefix the
    /// runtime put in front (`assemble`'s `Dst` clear) -- as its slot stores
    /// it, its block repeats moved past the prefix and led by their header
    /// (`crate::code::Code::stored`), and the length word that names it.
    fn stored_program(
        &self,
        thread: usize,
        program: &[Instruction],
    ) -> Result<(Vec<u32>, u32), RunError> {
        // A resident list's descriptor, staged without its programs (their
        // `KERNEL` entries name them, length word and all).
        if program.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let prefix = program.len().saturating_sub(self.roles[thread].len()) as u32;
        let code = crate::code::Code {
            ins: program.to_vec(),
            loops: self.loops[thread]
                .iter()
                .map(|l| crate::code::Loop {
                    start: l.start + prefix,
                    ..*l
                })
                .collect(),
        };
        let (words, len) = code
            .stored()
            .map_err(|e| RunError::Loops { thread, reason: e })?;
        if words.len() > mailbox::PROGRAM_MAX as usize {
            return Err(RunError::ProgramTooLong {
                thread,
                len: words.len(),
            });
        }
        Ok((words, len))
    }

    /// Role `thread`'s MOP words, checked: a configuration the expander cannot
    /// run as the page describes it is refused before anything is staged.
    fn mop_words(&self, thread: usize) -> Result<Option<[u32; 9]>, RunError> {
        self.mop[thread]
            .map(|c| c.config_words())
            .transpose()
            .map_err(|e| RunError::Mop { thread, reason: e })
    }
}

/// What a run produced.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    /// The dumped `Dst` rows, flattened as `row * 16 + column`.
    pub dst: Vec<u32>,
    /// One buffer per [`Kernel::read_back`] range, in order.
    pub l1: Vec<Vec<u8>>,
    /// The timestamper events of a traced run, in order.
    pub trace: Vec<TraceEvent>,
    /// Where the run's host time and transport traffic went.
    pub profile: Profile,
}

/// The phases of one [`run`], each with its wall-clock time and what it moved
/// across the transport. Always collected: it costs one `Instant` per phase.
///
/// Host time only. On ttsim it measures the simulator, not a chip, and is no
/// performance number (divergence row 11); on silicon `Wait` is the one phase
/// the device, rather than PCIe, can dominate.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub phases: Vec<(Phase, Duration, Traffic)>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Phase {
    /// Backend release and the kernel's L1 staging (operands).
    Stage,
    /// The semaphore-initialising setup program, loaded, run and waited for.
    Setup,
    /// Mailbox words and role programs written to their slots.
    Programs,
    /// Firmware images loaded and the role cores released.
    Launch,
    /// Polling the role mailboxes for `DONE`.
    Wait,
    /// `Dst` dump, trace and L1 read-back.
    ReadBack,
}

impl Profile {
    /// Total time and traffic of every phase named `phase`.
    pub fn of(&self, phase: Phase) -> (Duration, Traffic) {
        self.phases
            .iter()
            .filter(|p| p.0 == phase)
            .fold((Duration::ZERO, Traffic::default()), |(d, t), p| {
                (d + p.1, t + p.2)
            })
    }
}

/// Records consecutive phases against one device.
struct Stopwatch {
    at: Instant,
    traffic: Traffic,
    profile: Profile,
}

impl Stopwatch {
    fn start<T: Transport>(dev: &Device<T>) -> Self {
        Stopwatch {
            at: Instant::now(),
            traffic: dev.traffic(),
            profile: Profile::default(),
        }
    }

    /// Close the phase that has been running since the last lap.
    fn lap<T: Transport>(&mut self, dev: &Device<T>, phase: Phase) {
        let (now, traffic) = (Instant::now(), dev.traffic());
        self.profile
            .phases
            .push((phase, now - self.at, traffic - self.traffic));
        (self.at, self.traffic) = (now, traffic);
    }
}

impl Outcome {
    /// `Dst[row][column]`, by the firmware's dump indexing.
    pub fn dst_at(&self, row: usize, column: usize) -> u32 {
        self.dst[row * mailbox::DUMP_ROW_WORDS as usize + column]
    }
}

/// Why a run failed.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    #[error("{0}")]
    Transport(#[from] TransportError),
    /// A role's program does not fit its slot.
    #[error(
        "role {thread} program is {len} instructions; a program slot holds {}",
        mailbox::PROGRAM_MAX
    )]
    ProgramTooLong { thread: usize, len: usize },
    /// More `Dst` rows asked for than the mailbox dump holds.
    #[error("{rows} Dst rows asked for; the dump holds {}", mailbox::DUMP_MAX_ROWS)]
    TooManyDumpRows { rows: u32 },
    /// The concurrent schedule's setup program did not finish.
    #[error("setup run: {0}")]
    Setup(WaitError),
    /// Roles that did not finish, as `(thread, core, why)`. The cores are held
    /// in reset again before this is returned.
    #[error("{}", unfinished(.0))]
    Roles(Vec<(usize, Core, WaitError)>),
    /// Something staged in L1 does not fit the region reserved for it.
    #[error("{what} need {bytes} bytes of L1; the region holds {limit}")]
    DoesNotFit {
        what: &'static str,
        bytes: u64,
        limit: u64,
    },
    /// Work queued earlier failed when the session waited for it
    /// (`crate::session::Session::sync`).
    #[error("{0}")]
    Queued(String),
    /// Role `thread`'s MOP Expander configuration was refused.
    #[error("role {thread}'s MOP configuration: {reason}")]
    Mop {
        thread: usize,
        reason: tt_isa::frontend::mop::MopError,
    },
    /// Role `thread`'s block repeats were refused (`crate::code::check`).
    #[error("role {thread}'s program: {reason}")]
    Loops {
        thread: usize,
        reason: crate::code::LoopError,
    },
    /// The tile's reset never finished: these roles' threads take no
    /// instruction even after the backend pulse, every semaphore released and
    /// their `Src` banks fed (`session::unwedge_tile`). What else holds them is
    /// unknown; a board reset clears it (`docs/learnings/isa-coverage.md`,
    /// X5).
    #[error(
        "tile ({},{}) is wedged: {} took no instruction after the reset \
         released every semaphore, nor after its `Src` banks were fed (on \
         silicon; ttsim cannot finish that recovery). Software could not \
         clear it; reset the board (`tt-smi -r`, or a power cycle), or \
         choose another tile",
        .tile.0,
        .tile.1,
        names(roles)
    )]
    Wedged { tile: (u8, u8), roles: Vec<Core> },
}

/// Each role that did not finish, and why.
fn unfinished(roles: &[(usize, Core, WaitError)]) -> String {
    let parts: Vec<String> = roles
        .iter()
        .map(|(thread, core, why)| format!("role {thread} ({}): {why}", core.name()))
        .collect();
    parts.join("; ")
}

fn names(roles: &[Core]) -> String {
    let names: Vec<&str> = roles.iter().map(|c| c.name()).collect();
    names.join(", ")
}

/// What one role is given for one run.
struct RoleRun {
    thread: usize,
    /// Its program as the slot stores it, and the length word that names it.
    program: (Vec<u32>, u32),
    /// Its MOP Expander configuration ([`Kernel::mop`]).
    mop: Option<[u32; 9]>,
    /// `Dst` rows it copies out.
    dump_rows: u32,
}

impl RoleRun {
    /// A run of nothing.
    fn idle(thread: usize) -> Self {
        RoleRun {
            thread,
            program: (Vec::new(), 0),
            mop: None,
            dump_rows: 0,
        }
    }

    /// The setup run that starts `kernel`'s semaphores, on thread 0: a program of its own, with
    /// none of the unpack role's block repeats and no MOP configuration.
    fn setup(program: &[Instruction]) -> Result<Self, RunError> {
        let stored = crate::code::Code::plain(program.to_vec()).stored();
        let program = stored.map_err(|reason| RunError::Loops { thread: 0, reason })?;
        Ok(RoleRun {
            program,
            ..Self::idle(0)
        })
    }

    /// Role `thread`'s part of `kernel`, `program` as [`Kernel::stored_program`] takes it.
    fn of(kernel: &Kernel<'_>, thread: usize, program: &[Instruction]) -> Result<Self, RunError> {
        Ok(RoleRun {
            thread,
            program: kernel.stored_program(thread, program)?,
            mop: kernel.mop_words(thread)?,
            dump_rows: if thread == 1 { kernel.dump_rows } else { 0 },
        })
    }
}

/// Zero `rows` of FP32 `Dst` through the SFPU, whose `Dst` writes read back
/// correctly on both targets, then wait for it.
fn dst_clear(rows: u32) -> Vec<Instruction> {
    let mut p = Vec::new();
    p.extend(sfpu::load_f32(0, 0).expect("LReg 0 is writable"));
    for group in 0..rows.div_ceil(4) {
        for cols in [0, sfpu::DST_ODD_COLUMNS] {
            p.push(
                sfpu::store(0, sfpu::store_format::FP32, 0, (group * 4) | cols)
                    .expect("dump rows are inside Dst"),
            );
        }
    }
    p.push(backend::wait_for_sfpu(Before::EVERYTHING));
    p
}

/// How far a role's pushing may run ahead of the coprocessor on `dev`
/// ([`mailbox::Descriptor::push_window`]): bounded on the simulator only.
fn push_window<T: Transport>(dev: &mut Device<T>) -> u32 {
    match dev.transport().is_simulated() {
        true => mailbox::SIM_PUSH_WINDOW,
        false => 0,
    }
}

pub(crate) fn word_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The setup run's program for `kernel` whatever the tile holds: what
/// [`Resident::pending_setup`] gives where the tile holds none of its semaphores. For a linked op's
/// placement ahead of its queueing (`Session::place_linked`), which cannot know what the tile will
/// hold by then.
pub fn setup_program(kernel: &Kernel<'_>) -> Result<Option<Vec<Instruction>>, RunError> {
    Ok(assemble(kernel)?.setup)
}

/// What runs on thread 0, the `Dst` clear in front of whichever runs first.
struct Unpack {
    /// The setup run's program, for a concurrent schedule.
    setup: Option<Vec<Instruction>>,
    /// The unpack role's.
    program: Vec<Instruction>,
}

fn assemble(kernel: &Kernel<'_>) -> Result<Unpack, RunError> {
    if kernel.dump_rows > mailbox::DUMP_MAX_ROWS {
        return Err(RunError::TooManyDumpRows {
            rows: kernel.dump_rows,
        });
    }
    let clear = if kernel.clear_dst && kernel.dump_rows > 0 {
        dst_clear(kernel.dump_rows)
    } else {
        Vec::new()
    };
    Ok(match kernel.schedule {
        Schedule::InOrder => Unpack {
            setup: None,
            program: [clear.as_slice(), kernel.roles[0]].concat(),
        },
        Schedule::Concurrent(init) => {
            let mut setup = clear;
            for &(sem, value, max) in init {
                setup.push(tt_isa::sync::init(sem, value, max).map_err(|_| {
                    RunError::Transport(TransportError::Hazard {
                        address: 0,
                        reason: "a semaphore value or max does not fit in four bits",
                    })
                })?);
            }
            Unpack {
                setup: Some(setup),
                program: kernel.roles[0].to_vec(),
            }
        }
    })
}

/// A kernel's run on one tile, for the steps of [`run`].
struct TileRun<'a, N: NocId> {
    window: Window,
    tile: NocCoord<N>,
    kernel: &'a Kernel<'a>,
    push_window: u32,
    /// Simulated cycles a role is given ([`run`]).
    budget: u64,
}

/// What [`TileRun::read_back`] reads: `Dst`'s rows, the trace and the kernel's L1 ranges.
type ReadBack = (Vec<u32>, Vec<TraceEvent>, Vec<Vec<u8>>);

impl<N: NocId> TileRun<'_, N> {
    /// Write `role`'s program and descriptor, and a sentinel in each word it is to dump.
    fn stage<T: Transport>(
        &self,
        dev: &mut Device<T>,
        role: RoleRun,
        traced: bool,
    ) -> Result<(), RunError> {
        let mb = Mailbox::of(role.thread as u32);
        dev.write32(&self.window, self.tile, mb.status(), 0)?;
        let (words, len) = role.program;
        let d = mailbox::Descriptor {
            thread_index: role.thread as u32,
            dst_access_fmt: self.kernel.dst_fmt,
            program_len: len,
            dump_row_count: role.dump_rows,
            trace: u32::from(traced),
            push_window: self.push_window,
            unwedge: u32::from(self.kernel.unwedge),
            mop_cfg: role.mop,
            ..Default::default()
        };
        for (at, v) in d.writes(mb) {
            dev.write32(&self.window, self.tile, at, v)?;
        }
        dev.write(&self.window, self.tile, mb.program(), &word_bytes(&words))?;
        for row in 0..role.dump_rows {
            for col in 0..mailbox::DUMP_ROW_WORDS {
                dev.write32(
                    &self.window,
                    self.tile,
                    mb.dump_offset(row, col),
                    DUMP_SENTINEL,
                )?;
            }
        }
        Ok(())
    }

    fn wait<T: Transport>(
        &self,
        dev: &mut Device<T>,
        thread: usize,
    ) -> Result<Result<(), WaitError>, RunError> {
        let mb = Mailbox::of(thread as u32);
        let mut limit = WaitLimit::cycles(self.budget);
        if let Some(patience) = self.kernel.patience {
            limit.silicon = patience;
        }
        Ok(dev
            .wait_for_role(&self.window, self.tile, mb, limit, |s| s == status::DONE)?
            .map(|_| ()))
    }

    /// Hold every role's core in reset.
    fn hold<T: Transport>(
        &self,
        dev: &mut Device<T>,
        images: &RoleImages<'_>,
    ) -> Result<(), RunError> {
        for (core, _, _) in images {
            dev.set_core_reset(&self.window, self.tile, *core, true)?;
        }
        Ok(())
    }

    fn read_back<T: Transport>(&self, dev: &mut Device<T>) -> Result<ReadBack, RunError> {
        let math = Mailbox::of(1);
        let mut dst =
            Vec::with_capacity((self.kernel.dump_rows * mailbox::DUMP_ROW_WORDS) as usize);
        for row in 0..self.kernel.dump_rows {
            for col in 0..mailbox::DUMP_ROW_WORDS {
                dst.push(dev.read32(&self.window, self.tile, math.dump_offset(row, col))?);
            }
        }
        let trace = if self.kernel.trace {
            dev.read_trace(&self.window, self.tile, mailbox::TRACE_BUFFER)?
        } else {
            Vec::new()
        };
        let mut l1 = Vec::with_capacity(self.kernel.read_back.len());
        for (addr, len) in self.kernel.read_back {
            let mut buf = vec![0u8; *len];
            dev.read(&self.window, self.tile, *addr, &mut buf)?;
            l1.push(buf);
        }
        Ok((dst, trace, l1))
    }
}

/// Run `kernel` on the Tensix tile at `tile`, waiting up to `budget` simulated
/// cycles for each role (`Device::wait_for_mailbox`; on silicon a floor of one
/// second applies).
///
/// The tile's backend is released first; the three role cores are held in
/// reset again afterwards, success or not.
pub fn run<T: Transport, N: NocId>(
    dev: &mut Device<T>,
    tile: NocCoord<N>,
    images: &RoleImages<'_>,
    kernel: &Kernel<'_>,
    budget: u64,
) -> Result<Outcome, RunError> {
    let Unpack { setup, program } = assemble(kernel)?;
    let programs: [&[Instruction]; 3] = [&program, kernel.roles[1], kernel.roles[2]];
    for (thread, p) in programs.iter().enumerate() {
        if p.len() > mailbox::PROGRAM_MAX as usize {
            return Err(RunError::ProgramTooLong {
                thread,
                len: p.len(),
            });
        }
    }

    let mut clock = Stopwatch::start(dev);
    let w = dev.alloc_window(WindowKind::TwoMib)?;
    dev.release_tensix_backend(&w, tile)?;
    for (addr, data) in kernel.stage {
        dev.write(&w, tile, *addr, data)?;
    }
    clock.lap(dev, Phase::Stage);

    let run = TileRun {
        push_window: push_window(dev),
        window: w,
        tile,
        kernel,
        budget,
    };
    if let Some(setup) = &setup {
        run.stage(dev, RoleRun::setup(setup)?, false)?;
        let (core, image, at) = images[0];
        dev.load_and_start(&run.window, tile, core, image, at)?;
        if let Err(e) = run.wait(dev, 0)? {
            run.hold(dev, images)?;
            return Err(RunError::Setup(e));
        }
        clock.lap(dev, Phase::Setup);
    }
    for (thread, program) in programs.iter().enumerate() {
        run.stage(dev, RoleRun::of(kernel, thread, program)?, kernel.trace)?;
    }
    if kernel.trace {
        dev.configure_trace(
            &run.window,
            tile,
            mailbox::TRACE_BUFFER,
            mailbox::TRACE_BUFFER_BYTES,
        )?;
    }
    clock.lap(dev, Phase::Programs);

    let mut stuck = Vec::new();
    if setup.is_some() {
        // Every role released before any is waited for, by one write.
        dev.load_and_start_together(&run.window, tile, images)?;
        clock.lap(dev, Phase::Launch);
        for (thread, (core, _, _)) in images.iter().enumerate() {
            if let Err(e) = run.wait(dev, thread)? {
                stuck.push((thread, *core, e));
            }
        }
    } else {
        for (thread, &(core, image, at)) in images.iter().enumerate() {
            dev.load_and_start(&run.window, tile, core, image, at)?;
            clock.lap(dev, Phase::Launch);
            let waited = run.wait(dev, thread)?;
            clock.lap(dev, Phase::Wait);
            if let Err(e) = waited {
                stuck.push((thread, core, e));
                break;
            }
        }
    }
    if setup.is_some() {
        clock.lap(dev, Phase::Wait);
    }
    // Leave the cores the way they were found: held. They spin after `DONE`,
    // and whatever runs next may depend on a core being in reset.
    run.hold(dev, images)?;
    if !stuck.is_empty() {
        return Err(RunError::Roles(stuck));
    }

    let (dst, trace, l1) = run.read_back(dev)?;
    clock.lap(dev, Phase::ReadBack);
    Ok(Outcome {
        dst,
        l1,
        trace,
        profile: clock.profile,
    })
}
