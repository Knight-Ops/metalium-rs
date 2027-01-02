//! The body of the generic Tensix program runner, shared by the `corpus` (T1)
//! and `corpus_t0` (T0) images.
//!
//! Generic over the pushing core and its Tensix thread because which one is right
//! differs by target. ttsim models the RISC-V view of `Dst` only for T1
//! (divergence row 12). Silicon needs the program to run on thread 0, because
//! `UNPACR` in multi-context mode reads `ADCs[ContextADC]` -- thread 0 -- whichever
//! thread issues it, while the `SETADC*` instructions that program it write the
//! issuing thread's (divergence row 45). The core and thread stay type
//! parameters, so `PushesTo` still rules out the pairings that hang.

use crate::cfg::write_config_field;
use crate::tensix::{load_mop_config, read_dst32, wait_for_coprocessor};
use crate::{fail, finish, l1_read32, l1_write32, publish, spin};
use tt_isa::cfg::ConfigBank;
use tt_isa::dm::MoverError;
use tt_isa::mailbox::guard::{self, Guard};
use tt_isa::mailbox::role::Mailbox;
use tt_isa::mailbox::{self, panic_code, status};
use tt_isa::sfpu::dst32_address;
use tt_isa::sync::Semaphore;
use tt_isa::tensix::{PushesTo, TensixThread};

mod guarded;
mod program;
mod pusher;
mod totals;

use guarded::{crumb, guard_armed, guard_begin, guard_wait, unwedge};
use program::{parse_program, read_args};
use pusher::Pusher;
use totals::{Batches, Totals};

/// The hooks the `.ttinsn` experiment image (`bin/ttinsn_t1.rs`) installs
/// (`docs/guide/kernel-fusion.md`), set before the runner starts.
#[cfg(feature = "ttinsn-experiment")]
pub mod experiment {
    use crate::LocalCell;

    /// Push the staged program by other means, returning whether it did.
    /// Arguments: the program's address, its length in words and its block
    /// repeats, as the runner holds them.
    pub type TryPush = unsafe fn(code: u64, code_len: u32, loops: &[(u32, u32, u32)]) -> bool;
    /// Called once the coprocessor has retired the program, before the `Dst`
    /// dump.
    pub type AfterRetire = fn();

    pub static TRY_PUSH: LocalCell<Option<TryPush>> = LocalCell::new(None);
    pub static AFTER_RETIRE: LocalCell<Option<AfterRetire>> = LocalCell::new(None);
    /// Leave instruction gathering on, as the core boots, instead of turning it
    /// off as every shipped image does (`crate::disable_gathering`): what the
    /// experiment's gathering measurements compare against.
    pub static KEEP_GATHERING: LocalCell<bool> = LocalCell::new(false);

    pub(super) fn try_push(code: u64, code_len: u32, loops: &[(u32, u32, u32)]) -> bool {
        match TRY_PUSH.get() {
            // SAFETY: the hook's own contract; the arguments are the runner's
            // checked program.
            Some(f) => unsafe { f(code, code_len, loops) },
            None => false,
        }
    }

    pub(super) fn after_retire() {
        if let Some(f) = AFTER_RETIRE.get() {
            f();
        }
    }
}

pub fn run<Riscv, Thread>() -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    // The single-core probe images (`corpus`, `corpus_t0`) have no slot to
    // fit, so they keep guarded runs (`step105_mutex`'s refusals arm one).
    run_in::<Riscv, Thread, true>(Mailbox::single_core())
}

/// The same runner, reporting through a role mailbox: one of three cores each
/// running its own part of a kernel (`tt_isa::mailbox::role`). The production
/// role images: no guarded runs, whose machinery (`guard_wait` and its helpers,
/// about 1.9 KB an image) is compiled out, so the role slots stay small and their
/// room goes to B's mover (`tt_isa::l1::roles`).
pub fn run_role<Riscv, Thread>() -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    run_in::<Riscv, Thread, false>(Mailbox::of(Thread::INDEX))
}

/// The role runner with **guarded runs** (`tt_isa::mailbox::guard`): the probe
/// images `guarded_t0..2`, at their cores' default reset PCs, which
/// `tt_kernels::atomics` loads for the Sync Unit and L1 atomics gates. Never
/// loaded beside the mover.
pub fn run_guarded_role<Riscv, Thread>() -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    run_in::<Riscv, Thread, true>(Mailbox::of(Thread::INDEX))
}

/// Stop, having said why in `mb` as well as in the single-core mailbox the
/// panic path always uses.
fn fail_in(mb: Mailbox, code: u32) -> ! {
    // SAFETY: fixed aligned mailbox locations inside L1.
    unsafe {
        l1_write32(mb.panic_code(), code);
        l1_write32(mb.status(), status::PANICKED);
    }
    fail(code)
}

/// Record `event` through the tile's timestamper, if the host asked for it.
///
/// One store per event, of a 128-bit event, which the timestamper writes to L1
/// whole -- so the three role cores can share one stream without their events
/// interleaving (`DebugTimestamper.md`). Off unless the mailbox says so:
/// whether ttsim models the timestamper is a question with its own probe, and
/// a register it does not model is fatal there.
fn trace(on: bool, thread: u32, event: u32) {
    // Compiled out without the `profile` feature (`tt_isa::dm::caps::STAMPS`).
    if cfg!(feature = "profile") && on {
        // SAFETY: a documented, aligned timestamper register; a store has no
        // effect beyond appending the event.
        unsafe {
            l1_write32(
                tt_isa::tensix::timestamper::TIMESTAMP,
                tt_isa::tensix::timestamper::event_128(mailbox::trace::token(thread, event)),
            );
        };
    }
}

fn run_in<Riscv, Thread, const GUARDED: bool>(mb: Mailbox) -> !
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    // Gathering off before anything is pushed (`crate::disable_gathering`); the
    // `.ttinsn` experiment may ask to measure with it left on.
    #[cfg(feature = "ttinsn-experiment")]
    let keep_gathering = experiment::KEEP_GATHERING.get();
    #[cfg(not(feature = "ttinsn-experiment"))]
    let keep_gathering = false;
    if !keep_gathering {
        crate::disable_gathering();
    }
    // SAFETY: fixed aligned mailbox locations inside L1.
    unsafe { l1_write32(mb.status(), status::RUNNING) };
    publish();
    // SAFETY: as above; written by the host before this core left reset.
    let mut generation = unsafe { l1_read32(mb.generation()) };
    loop {
        let program_len = run_once::<Riscv, Thread, GUARDED>(mb);
        if generation == 0 {
            // The dump is what carries the result; this only says it is complete.
            if mb == Mailbox::single_core() {
                finish(program_len);
            } else {
                // SAFETY: fixed aligned mailbox location inside L1.
                unsafe { l1_write32(mb.status(), status::DONE) };
                publish();
            }
            spin()
        }
        // Resident (`mailbox::GENERATION`): acknowledge, then wait for the next
        // one. The host writes the whole descriptor and program before the new
        // generation, and the poll goes through a fence, since nothing the NoC
        // writes invalidates the L0 data cache (`MemoryOrdering.md:59`).
        let tracing = || {
            // SAFETY: a fixed aligned mailbox location inside L1.
            cfg!(feature = "profile")
                && unsafe { l1_read32(mb.trace()) } & mailbox::trace_word::RUNS != 0
        };
        trace(tracing(), Thread::INDEX, mailbox::trace::ACKED);
        // SAFETY: fixed aligned mailbox locations inside L1.
        unsafe {
            l1_write32(mb.status(), status::DONE);
            l1_write32(mb.ack(), generation);
        }
        publish();
        loop {
            publish();
            // SAFETY: as above.
            let next = unsafe { l1_read32(mb.generation()) };
            if next != 0 && next != generation {
                generation = next;
                break;
            }
        }
        trace(tracing(), Thread::INDEX, mailbox::trace::WOKE);
        // SAFETY: as above.
        unsafe { l1_write32(mb.status(), status::RUNNING) };
        publish();
    }
}

/// One run of the staged program: read the descriptor, push the program, wait
/// for it to retire, dump `Dst`. Returns the program's length.
fn run_once<Riscv, Thread, const GUARDED: bool>(mb: Mailbox) -> u32
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    let read = |at: u64| {
        // SAFETY: only given fixed, aligned words of the mailbox, which the host wrote before this
        // core left reset (or, resident, before it wrote the new generation).
        unsafe { l1_read32(at) }
    };
    let thread = read(mb.thread_index());
    let fmt = read(mb.dst_access_fmt());
    // A loop header leads the program where its length says so
    // (`mailbox::loops::LOOPED`).
    let program_len_word = read(mb.program_len());
    let streamed = program_len_word & tt_isa::dataflow::STREAMED != 0;
    let looped = program_len_word & mailbox::loops::LOOPED != 0;
    let paramed = program_len_word & mailbox::params::PARAMED != 0;
    // Fused `.ttinsn` code (`crate::fused`): the math role's only, its loops in the code.
    let fused_code = program_len_word & tt_isa::ttinsn::FUSED != 0;
    let program_len = program_len_word & tt_isa::dataflow::LENGTH_MASK;
    let dump_first = read(mb.dump_row_first());
    let dump_rows = read(mb.dump_row_count());
    let trace_word = if cfg!(feature = "profile") {
        read(mb.trace())
    } else {
        0
    };
    let tracing = trace_word & mailbox::trace_word::RUNS != 0;
    let mut totals = Totals::new(trace_word & mailbox::trace_word::PUSH != 0);
    let batches = Batches::new(
        mb,
        trace_word & mailbox::trace_word::BATCHES != 0,
        Thread::INDEX,
    );
    let mut push_window = read(mb.push_window());
    let program_addr = u64::from(read(mb.program_addr()));
    if read(mb.unwedge()) != 0 {
        unwedge();
    }

    // A guarded run (`guard_armed`): the program is short enough that its pushes
    // cannot fill a blocked thread's FIFO, is neither streamed, looped nor
    // dumping, and carries its own bounds. Checked before anything is pushed;
    // the window drain is off because it is a coprocessor-drain load too.
    // Only an image built with them (`run_guarded_role`) looks at the guard
    // block at all; a production role never arms, and never reads it.
    let guarded = GUARDED && guard_armed(mb);
    let guard_run = if guarded {
        push_window = 0;
        Some(guard_begin(mb, streamed, looped, dump_rows, program_len))
    } else {
        None
    };

    // Bounds are checked here rather than trusted, because a runaway length would
    // push whatever happens to be in L1 into the coprocessor.
    // `thread` is a cross-check rather than a choice: which core this is, is fixed
    // at build time by `Riscv`/`Thread` above. A mismatch means the host started
    // this image somewhere it did not intend, which would otherwise show up as a
    // wrong result from a correctly-executed program.
    if thread != Thread::INDEX
        || program_len > mailbox::PROGRAM_MAX
        || dump_rows > mailbox::DUMP_MAX_ROWS
        || fused_code && (looped || streamed || paramed || guarded || Thread::INDEX != 1)
        || paramed && (streamed || guarded)
    {
        fail_in(mb, panic_code::EXPLICIT);
    }
    // A resident program (`mailbox::PROGRAM_ADDR`) must lie in the program
    // cache, so a stale or corrupt address cannot push arbitrary L1.
    let program = if program_addr == 0 {
        mb.program()
    } else {
        if program_addr % 16 != 0
            || !tt_isa::l1::PROGRAM_CACHE.contains(program_addr, u64::from(program_len) * 4)
        {
            fail_in(mb, panic_code::EXPLICIT);
        }
        program_addr
    };

    // Set the shape of the Dst mapping deliberately rather than inheriting whatever
    // reset left behind, exactly as the step 4 firmware does.
    //
    // SAFETY: the host released the Tensix backend before releasing this core, and
    // nothing has been pushed yet, so no Tensix instruction is in flight.
    unsafe {
        // Bank 0, not `cfg::active_bank(thread)`: ttsim maps the whole configuration
        // aperture to a flat `Config` array with the bank hardcoded to zero and no
        // `ThreadConfig` region, so reading the state ID there is fatal. Nothing
        // here changes it and its reset value is 0.
        let field = Thread::DST_ACCESS_FMT;
        if !field.fits(fmt) {
            fail_in(mb, panic_code::EXPLICIT);
        }
        write_config_field(field, ConfigBank::Bank0, fmt);
    }
    // Configuration is written by RISC-V but read by the coprocessor. Auto TTSync
    // covers the push-then-load direction, not this one, so drain the store queue
    // before pushing anything that depends on the new value.
    publish();

    // This run's MOP Expander configuration (`tt_isa::frontend::mop`), loaded
    // once the expander is idle and before anything is pushed that could use
    // it.
    // SAFETY: fixed mailbox words, written by the host before the generation.
    if unsafe { l1_read32(mb.mop_cfg_valid()) } != 0 {
        let mut cfg = [0u32; 9];
        for (k, w) in cfg.iter_mut().enumerate() {
            // SAFETY: as above.
            *w = unsafe { l1_read32(mb.mop_cfg(k as u32)) };
        }
        load_mop_config(&cfg);
    }

    if streamed {
        if looped || paramed || dump_rows != 0 {
            fail_in(mb, panic_code::EXPLICIT);
        }
        trace(tracing, Thread::INDEX, mailbox::trace::START);
        if let Err(error) = run_stream::<Riscv, Thread>(
            mb,
            program,
            program_len,
            push_window,
            tracing,
            &mut totals,
            &batches,
        ) {
            crate::dataflow::abort_with(error);
            fail_in(mb, error.word());
        }
        trace(tracing, Thread::INDEX, mailbox::trace::RETIRED);
        totals.publish(mb);
        return program_len;
    }

    let since = totals.now();
    if fused_code {
        let args = read_args(mb);
        trace(tracing, Thread::INDEX, mailbox::trace::START);
        // SAFETY: the host validated the code and ran it against the program's expansion
        // (`tt_isa::ttinsn`); it lies in the program region or cache, checked above, ending in
        // a return; this core's cache is invalidated after the host's writes.
        unsafe {
            crate::fused::invalidate_icache(program, 1 << (1 + Thread::INDEX));
            crate::fused::call(program, args);
        }
    } else if !paramed && !looped {
        trace(tracing, Thread::INDEX, mailbox::trace::START);
        #[cfg(feature = "ttinsn-experiment")]
        let baked = experiment::try_push(program, program_len, &[]);
        #[cfg(not(feature = "ttinsn-experiment"))]
        let baked = false;
        if !baked {
            push_plain::<Riscv, Thread>(program as u32, program_len, push_window, &mut totals);
        }
    } else {
        trace(tracing, Thread::INDEX, mailbox::trace::START);
        if push_parsed::<Riscv, Thread>(
            mb,
            program as u32,
            program_len,
            Form { paramed, looped },
            push_window,
            None,
            &mut totals,
        )
        .is_err()
        {
            fail_in(mb, panic_code::EXPLICIT);
        }
    }
    let since = totals.pushed(since);

    trace(tracing, Thread::INDEX, mailbox::trace::PUSHED);

    // The pushes above have only reached a FIFO. Wait for them to retire before
    // looking at Dst.
    if let Some(run) = &guard_run {
        crumb(Guard::of(mb), guard::stage::PUSHED);
        guard_wait(mb, run);
    } else {
        wait_for_coprocessor();
    }
    totals.drained(since);
    trace(tracing, Thread::INDEX, mailbox::trace::RETIRED);
    totals.publish(mb);
    #[cfg(feature = "ttinsn-experiment")]
    experiment::after_retire();

    let mut row = 0;
    while row < dump_rows {
        let mut column = 0;
        while column < mailbox::DUMP_ROW_WORDS {
            // SAFETY: the coprocessor has retired the program, fmt is a 32-bit
            // shape, and the destination is inside the dump region.
            unsafe {
                let value = read_dst32(dst32_address(dump_first + row, column));
                l1_write32(mb.dump_offset(row, column), value);
            }
            column += 1;
        }
        row += 1;
    }

    program_len
}

/// Push the `words` at `program`, with no loop and no parameter among them.
#[inline(never)]
fn push_plain<Riscv, Thread>(program: u32, words: u32, push_window: u32, totals: &mut Totals)
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    let mut push = Pusher::<Riscv, Thread> {
        program: u64::from(program),
        push_window,
        until_drain: push_window,
        pushed: 0,
        patches: &[],
        behind: None,
        _p: core::marker::PhantomData,
    };
    push.span(push.start(words), words, &[]);
    totals.counted(push.pushed);
}

/// What a program's words hold besides instructions: runtime parameters (`mailbox::params`), block repeats
/// (`mailbox::loops`).
#[derive(Clone, Copy)]
struct Form {
    paramed: bool,
    looped: bool,
}

#[cold]
#[inline(never)]
fn push_parsed<Riscv, Thread>(
    mb: Mailbox,
    program: u32,
    program_len: u32,
    Form { paramed, looped }: Form,
    push_window: u32,
    behind: Option<Semaphore>,
    totals: &mut Totals,
) -> Result<(), ()>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    let args = if paramed { read_args(mb) } else { [0; 4] };
    let mut loops = [(0u32, 0u32, 0u32); mailbox::loops::MAX];
    let mut patches = [(0u32, 0u32); mailbox::params::MAX];
    let (code, code_len, n, np) = parse_program(
        program,
        program_len,
        paramed,
        looped,
        &args,
        &mut loops,
        &mut patches,
    )?;
    #[cfg(feature = "ttinsn-experiment")]
    if np == 0 && experiment::try_push(code, code_len, &loops[..n]) {
        return Ok(());
    }
    let mut push = Pusher::<Riscv, Thread> {
        program: code,
        push_window,
        until_drain: push_window,
        pushed: 0,
        patches: &patches[..np],
        behind,
        _p: core::marker::PhantomData,
    };
    push.span(push.start(code_len), code_len, &loops[..n]);
    totals.counted(push.pushed);
    Ok(())
}

/// What a role does once it has pushed a batch's kernel.
#[derive(Clone, Copy)]
struct After {
    /// Its thread posts this, behind the kernel's last waits (`tt_isa::dataflow::overlap`).
    post: Option<Semaphore>,
    /// The core waits until its thread is done.
    drain: bool,
}

impl After {
    #[inline(always)]
    fn run<Riscv, Thread>(self, push_window: u32)
    where
        Thread: TensixThread,
        Riscv: PushesTo<Thread>,
    {
        // The simulator's FIFO (`mailbox::PUSH_WINDOW`) takes a window of words from empty.
        let windowed = push_window != 0;
        if let Some(done) = self.post {
            if windowed {
                wait_for_coprocessor();
            }
            // SAFETY: a `SEMPOST` of a semaphore the host planned, into this role's own thread.
            unsafe { crate::tensix::push_word::<Riscv, Thread>(tt_isa::sync::post(done).word()) };
        }
        if self.drain || windowed {
            wait_for_coprocessor();
        }
    }
}

#[inline(always)]
fn push_body<Riscv, Thread>(
    mb: Mailbox,
    address: u32,
    length: u32,
    push_window: u32,
    last_traced: bool,
    after: After,
    totals: &mut Totals,
) -> Result<(), MoverError>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    use tt_isa::dataflow;
    if address == 0 && length == 0 {
        trace(last_traced, Thread::INDEX, mailbox::trace::PUSHED);
        return Ok(());
    }
    let fused_code = length & tt_isa::ttinsn::FUSED != 0;
    let paramed = length & mailbox::params::PARAMED != 0;
    let args = if fused_code || paramed {
        read_args(mb)
    } else {
        [0; 4]
    };
    if fused_code {
        // Fused `.ttinsn` code (`crate::fused`), the math role's only; the run invalidated this
        // core's instruction cache before its first batch (`run_stream`).
        if Thread::INDEX != 1 {
            return Err(MoverError::PROGRAM);
        }
        let since = totals.now();
        // SAFETY: the host validated the code and ran it against the program's expansion
        // (`tt_isa::ttinsn`); `run_stream` checked it lies in the program cache, aligned.
        unsafe { crate::fused::call(u64::from(address), args) };
        let since = totals.pushed(since);
        trace(last_traced, Thread::INDEX, mailbox::trace::PUSHED);
        after.run::<Riscv, Thread>(push_window);
        totals.drained(since);
        return Ok(());
    }
    let words = length & dataflow::LENGTH_MASK;
    let looped = length & mailbox::loops::LOOPED != 0;
    let since = totals.now();
    if !paramed && !looped {
        push_plain::<Riscv, Thread>(address, words, push_window, totals);
    } else if push_parsed::<Riscv, Thread>(
        mb,
        address,
        words,
        Form { paramed, looped },
        push_window,
        after.post,
        totals,
    )
    .is_err()
    {
        return Err(MoverError::PROGRAM);
    }
    let since = totals.pushed(since);
    trace(last_traced, Thread::INDEX, mailbox::trace::PUSHED);
    after.run::<Riscv, Thread>(push_window);
    totals.drained(since);
    Ok(())
}

fn run_stream<Riscv, Thread>(
    mb: Mailbox,
    program: u64,
    words: u32,
    push_window: u32,
    tracing: bool,
    totals: &mut Totals,
    batches: &Batches,
) -> Result<(), MoverError>
where
    Thread: TensixThread,
    Riscv: PushesTo<Thread>,
{
    use tt_isa::dataflow;
    let read = |index| {
        // SAFETY: a word of the staged program, which `run_once` placed inside the program region or
        // cache; every index is checked against `words`, its length, first.
        unsafe { l1_read32(program + index * 4) }
    };
    if words < 4 || read(0) != dataflow::VERSION || read(3) != Thread::INDEX {
        return Err(MoverError::PROGRAM);
    }
    let count = read(1);
    let capacity = read(2);
    if count == 0
        || count > (words - 4) / dataflow::STEP_WORDS
        || words != 4 + count * dataflow::STEP_WORDS
        || capacity == 0
        || capacity >= 0x8000
    {
        return Err(MoverError::PROGRAM);
    }
    // Every batch before any runs: a program refused once a peer pushes its kernel would leave that
    // peer in it.
    let mut fused = 0;
    for index in 0..count {
        let offset = 4 + u64::from(index) * u64::from(dataflow::STEP_WORDS);
        let (address, length) = (read(offset), read(offset + 1));
        if !(address == 0 && length == 0 || dataflow::program(address, length))
            || read(offset + 2) != 0
            || read(offset + 3) != 0 && dataflow::overlapped(read(offset + 3)).is_none()
        {
            return Err(MoverError::PROGRAM);
        }
        if length & tt_isa::ttinsn::FUSED != 0 {
            fused = address;
        }
    }
    if fused != 0 {
        if Thread::INDEX != 1 {
            return Err(MoverError::PROGRAM);
        }
        // Once a run, before any of its fused code: the host wrote it before the run's
        // generation, and nothing writes the program cache while a run uses it.
        // SAFETY: an aligned word of a checked program in the cache; this core's own bit.
        unsafe { crate::fused::invalidate_icache(u64::from(fused), 1 << (1 + Thread::INDEX)) };
    }
    let capacity = capacity as u16;
    // A role that starts a kernel its peers have refused waits in the coprocessor, where nothing
    // cancels it, and only a board reset frees the tile. So the peers are looked at once before the
    // first; [`Turns::meet`](crate::dataflow::Turns::meet) reads the abort word before each other.
    crate::dataflow::check()?;
    let mut turns = crate::dataflow::Turns::new(Thread::INDEX, capacity);
    for index in 0..count {
        batches.record(index, 0);
        let since = totals.now();
        let offset = 4 + u64::from(index) * u64::from(dataflow::STEP_WORDS);
        let overlap = dataflow::overlapped(read(offset + 3));
        let started = match overlap {
            Some(done) if Thread::INDEX == 0 => turns.commit(index, done),
            Some(_) => turns.committed(index),
            None => turns.begin(),
        };
        if let Err(error) = started {
            // An overlapped batch before this one may still run.
            wait_for_coprocessor();
            return Err(error);
        }
        if Thread::INDEX != 1 {
            totals.waited(since);
        }
        batches.record(index, 1);
        let next = offset + u64::from(dataflow::STEP_WORDS);
        let joined = overlap.is_some() && index + 1 < count && read(next + 3) == read(offset + 3);
        push_body::<Riscv, Thread>(
            mb,
            read(offset),
            read(offset + 1),
            push_window,
            tracing && index + 1 == count,
            After {
                post: overlap.filter(|_| Thread::INDEX == 0),
                // The pack role's slot is the writer's as soon as it is handed on.
                drain: !joined || Thread::INDEX == 2,
            },
            totals,
        )?;
        match overlap {
            Some(_) if Thread::INDEX == 0 && joined => {} // the next batch's `commit` does
            Some(done) if Thread::INDEX == 0 => turns.settle(index, done),
            _ => turns.end(),
        }
        batches.record(index, 2);
        if joined {
            continue;
        }
        if index + 1 < count {
            let since = totals.now();
            turns.meet(index + 1)?;
            totals.retired(since);
        } else {
            turns.leave(count);
        }
    }
    batches.publish(count);
    Ok(())
}
