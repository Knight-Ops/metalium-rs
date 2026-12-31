//! Operand reuse across cores (X4 of `docs/learnings/dataflow-compiler.md` §6, H1): the units of
//! a shared deal ([`super::distribute::Shared`]) that read the same strip of a contraction's
//! first operand read it from GDDR once a holder, and copy it from the holder's L1 otherwise; and
//! with the deal's column groups, the same for the second operand.
//!
//! A lowered job's `GATHER` records name each chunk's strips (each operand's tensor reference,
//! first tile, extent, terms and slots), so the pass works on records alone, as [`super::ahead`]
//! does. A reader's strips of an operand are its holder's in order: its `t`-th job of a row is
//! its holder's `t`-th (the deal's promise), so each reader gather is paired with the holder's
//! next gather of the same strip, and an op whose gathers do not pair is refused.
//!
//! Each copy is credited both ways through the tile's op-level credit words
//! ([`tt_isa::dm::CREDITS`]), three an operand ([`READY`] and [`FREED`] for `A`, [`READY_B`]
//! and [`FREED_B`] for `B`):
//! - The holder gathers a strip, then credits each of its readers' ready word ([`op::CREDIT`]
//!   waits for the gather's reads first, so the credit follows the data).
//! - A reader waits for its ready count, copies the strip into the same slots ([`op::READ_L1`]),
//!   credits its holder's freed word for those slots, and gathers only what it does not copy
//!   ([`record::GatherFlags::A_RESIDENT`], [`record::GatherFlags::B_RESIDENT`]; both: nothing).
//! - Before a holder gathers into slots again, it waits for every copy of the strips it gathered
//!   there before. One count a slot range keeps that sound: a copy of a later strip in the same
//!   slots needs a credit the holder sends only after that wait.
//! - A reader's credits of an operand come from its one holder, in order; a holder's frees in a
//!   slot range come only from copies it granted. A unit may hold one operand and read the other.
//!   Unit `(k, m)` (member `m` of group `k`) waits for ready credits only from `(k, m')` with
//!   `m' < m` (its holder of `A`) and `(k', m)` with `k' < k` (of `B`), and a free only for a
//!   strip before: the waits cannot cycle.
//!
//! Each unit leaves its words at zero: once its last wait has counted every credit aimed at a
//! word, its last list (the writer's) credits the word minus its total. The barrier after the op
//! orders that before any credit of the next.
//!
//! The copies move bytes only, into the slots the gather would have filled, so every output
//! keeps its terms, groups and order (S2): the product is bit for bit the unshared one.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use tt_isa::dm::record::{Gather as Header, GatherFlags, GatherOp, GatherWord};
use tt_isa::dm::{record, MoverError};

use super::distribute::Shared;
use super::Share;
use crate::between_units::{copy_from, At, CreditSlot};
use crate::job::{flag_gather, Entry};
use crate::probe::Switch;
use crate::tensor::{Job, Result, Reuse, Step, TensorError};

/// The credit word in which a reader counts the strips of `A` its holder has gathered for it.
pub(crate) const READY: CreditSlot = CreditSlot::new(0);
/// The credit words in which a holder of `A` counts its readers' copies, one for each slot range
/// its strips land in (a chain's two halves).
pub(crate) const FREED: [CreditSlot; 2] = [CreditSlot::new(1), CreditSlot::new(2)];
/// [`READY`] for `B`.
pub(crate) const READY_B: CreditSlot = CreditSlot::new(3);
/// [`FREED`] for `B`.
pub(crate) const FREED_B: [CreditSlot; 2] = [CreditSlot::new(4), CreditSlot::new(5)];
/// The credit words the pass counts in.
const WORDS: usize = 6;

/// A `GATHER` record and its two tensor references, two words each.
pub(super) const GATHER_ENTRIES: usize = 5;

/// Strips the pass has made copies of, in this process: what a gate reads to know an op shared.
static COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many strips [`pull`] has made copies of in this process.
pub fn copies() -> u64 {
    COPIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gate's switch for each operand.
pub(super) struct ByOperand([Switch; 2]);

impl ByOperand {
    pub(super) const fn off() -> Self {
        ByOperand([Switch::off(), Switch::off()])
    }

    #[cfg(any(test, feature = "test-probes"))]
    pub(super) fn set(&self, operand: Operand, on: bool) {
        self.0[operand as usize].set(on);
    }

    pub(super) fn of(&self, operand: Operand) -> bool {
        self.0[operand as usize].on()
    }
}

/// A gate's negative control: each copy of the operand reads its holder's strip 16 bytes past where it
/// is.
static MISROUTE: ByOperand = ByOperand::off();

/// Whether [`pull`]'s copies of `operand` read 16 bytes past their strip (a gate's negative control:
/// the product must then differ).
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_misroute(operand: Operand, on: bool) {
    MISROUTE.set(operand, on);
}

/// A gate's negative control: each reader's last wait asks for one credit more than its holder
/// sends, so the op stalls until its deadline.
static OVERWAIT: Switch = Switch::off();

/// Whether [`pull`]'s readers wait, at their last copy, for a credit that never comes (a gate's
/// negative control: the op must fail, and the session must recover from it).
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_overwait(on: bool) {
    OVERWAIT.set(on);
}

/// Holders a group when a measured choice pulls `A` ([`Reuse::Auto`],
/// `tensor::BlockStream::Measured`): D5's scheme, `A` pulled from four
/// (`docs/learnings/performance-log.md`, "D5 decided").
pub const AUTO_HOLDERS: usize = 4;

/// How an op's units share their reads under `reuse` ([`super::TileOp::share`]), each unit's
/// tile in `tiles`; `None` where they read their own, or where `tiles` is empty (the session does
/// not let its movers copy). [`Reuse::Auto`] shares only what a measurement chose to pull
/// (`tensor::BlockStream::Measured` passes its choice's [`Reuse::Pull`] here): unmeasured, it
/// shares nothing. No rule by format or shape: D5's "pull with an FP32 `B`", from prefill
/// shapes, ran ResNet-18 and ViT-Tiny 10-11% slower (F4b.2). The deal decides whether two
/// units share a strip at all ([`super::distribute::shared`]).
pub fn share(reuse: Reuse, tiles: &[(u8, u8)]) -> Option<Share> {
    let (holders, b_holders, multicast) = match reuse {
        Reuse::Pull { holders, b_holders } => (holders, b_holders, None),
        Reuse::Multicast { a, b } if a || b => (1, b.then_some(1), Some((a, b))),
        _ => return None,
    };
    (!tiles.is_empty()).then(|| Share {
        holders,
        b_holders,
        tiles: tiles.into(),
        multicast,
        early: false,
    })
}

/// One of a contraction's two operands, as a `GATHER` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    A,
    B,
}

impl Operand {
    /// What of a gather's `word` says which of its tiles are read and how.
    pub(super) fn of(self, word: GatherWord) -> GatherWord {
        match self {
            Operand::A => word.of_a(),
            Operand::B => word.of_b(),
        }
    }

    /// The flag that says a gather does not read it.
    pub(super) fn resident(self) -> GatherFlags {
        match self {
            Operand::A => GatherFlags::A_RESIDENT,
            Operand::B => GatherFlags::B_RESIDENT,
        }
    }

    /// The words its strips are counted in.
    pub(super) fn words(self) -> Words {
        let (ready, freed) = match self {
            Operand::A => (READY, FREED),
            Operand::B => (READY_B, FREED_B),
        };
        Words { ready, freed }
    }

    fn other(self) -> Self {
        match self {
            Operand::A => Operand::B,
            Operand::B => Operand::A,
        }
    }

    /// Its slots, first tile and extent (rows of `A`, columns of `B`) in the gather `g`.
    pub(super) fn span(self, g: &Header) -> [u32; 3] {
        match self {
            Operand::A => [g.a_at, g.i0, g.rows],
            Operand::B => [g.b_at, g.j0, g.cols],
        }
    }

    /// The entry of its tensor reference in a gather's record.
    pub(super) fn reference(self) -> usize {
        match self {
            Operand::A => 1,
            Operand::B => 3,
        }
    }

    /// Its slot's bytes in a gather of `word`.
    pub(super) fn slot(self, word: GatherWord) -> std::result::Result<u64, MoverError> {
        let format = match self {
            Operand::A => word.a_format(),
            Operand::B => word.b_format(),
        };
        format.map(tt_isa::format::TileFormat::slot_bytes)
    }
}

/// The credit words of an operand's strips: a reader's count of those that are there for it, and a
/// holder's or a sender's of those its readers are done with, in two counts.
#[derive(Clone, Copy)]
pub(super) struct Words {
    pub(super) ready: CreditSlot,
    pub(super) freed: [CreditSlot; 2],
}

/// Where a lowered op's jobs run: job `j` on unit `(first + j) % units`, unit `u` on the tile
/// `tiles[u]`.
#[derive(Clone, Copy)]
pub struct Seats<'a> {
    units: usize,
    first: usize,
    tiles: &'a [At],
}

impl<'a> Seats<'a> {
    /// Refused where `tiles` does not name every unit's.
    pub(super) fn new(units: usize, first: usize, tiles: &'a [At]) -> Result<Self> {
        let units = units.max(1);
        if tiles.len() < units {
            return Err(TensorError::Shape(format!(
                "operand reuse: {} tiles for {units} units",
                tiles.len()
            )));
        }
        Ok(Seats {
            units,
            first,
            tiles,
        })
    }

    pub(super) fn units(self) -> usize {
        self.units
    }

    pub(super) fn unit_of(self, job: usize) -> usize {
        (self.first + job) % self.units
    }

    pub(super) fn tile(self, unit: usize) -> At {
        self.tiles[unit]
    }

    /// Refused where `holder_of` does not name every unit's holder, or that it has none.
    pub(super) fn check_holders(self, holder_of: &[Option<usize>]) -> Result<()> {
        if holder_of.len() < self.units {
            return Err(TensorError::Shape(format!(
                "operand reuse: {} holders for {} units",
                holder_of.len(),
                self.units
            )));
        }
        Ok(())
    }
}

/// The strip a gather reads of an operand.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Strip {
    /// Which tiles and how ([`Operand::of`]).
    word: GatherWord,
    /// Its first slot.
    pub(super) slots: u32,
    first_tile: u32,
    extent: u32,
    tensor: [Entry; 2],
}

/// A record's place in an op's jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Place {
    pub(super) job: usize,
    pub(super) step: usize,
    pub(super) entry: usize,
}

/// One `GATHER` of a unit: where it is, the strip it reads and how many bytes that fills.
pub(super) struct Gather {
    pub(super) at: Place,
    pub(super) strip: Strip,
    pub(super) bytes: u32,
}

/// Each unit's gathers that read `operand`, in the order it runs them.
fn gathers(jobs: &[Job], seats: Seats<'_>, operand: Operand) -> Result<Vec<Vec<Gather>>> {
    let mut out: Vec<Vec<Gather>> = (0..seats.units).map(|_| Vec::new()).collect();
    for (job, steps) in jobs.iter().enumerate() {
        for (step, of) in steps.iter().enumerate() {
            let Step::List { entries, .. } = of else {
                continue;
            };
            let mut entry = 0;
            while let Some(head) = entries.get(entry) {
                // One that does not read the operand (`B`'s own read ahead of its chunk, under a
                // shared `A`) is no gather of it.
                let reads =
                    |g: &Header| g.op == GatherOp::Gather && !g.word.contains(operand.resident());
                if let Some(head) = Header::of(head).filter(reads) {
                    let at = Place { job, step, entry };
                    let record = &entries[entry..entry + GATHER_ENTRIES];
                    out[seats.unit_of(job)].push(gather(at, &head, record, operand)?);
                }
                entry += record::len(head[0]).max(1);
            }
        }
    }
    Ok(out)
}

/// What the `GATHER` `record` at `at`, whose header is `head`, reads of `operand`.
fn gather(at: Place, head: &Header, record: &[Entry], operand: Operand) -> Result<Gather> {
    let ([slots, first_tile, extent], reference) = (operand.span(head), operand.reference());
    let word = head.word;
    if word.intersects(GatherFlags::PREFETCH | GatherFlags::STREAM) {
        return Err(TensorError::Shape(
            "operand reuse: a gather read ahead or streamed is not shared".into(),
        ));
    }
    let slot = operand
        .slot(word)
        .map_err(|e| TensorError::Shape(format!("operand reuse: a gather's format ({e})")))?;
    let bytes = u64::from(extent) * u64::from(word.kt()) * slot;
    Ok(Gather {
        at,
        strip: Strip {
            word: operand.of(word),
            slots,
            first_tile,
            extent,
            tensor: [record[reference], record[reference + 1]],
        },
        bytes: u32::try_from(bytes)
            .map_err(|_| TensorError::Shape("operand reuse: a strip past L1".into()))?,
    })
}

/// Which units read each strip of an operand, by the gathers that read it.
pub(super) struct Shares {
    /// Each unit's gathers of the operand.
    pub(super) gathers: Vec<Vec<Gather>>,
    /// The units that read what a holder's gather does: `readers[h][i]` for gather `i` of unit `h`.
    pub(super) readers: Vec<Vec<Vec<usize>>>,
    /// Which of its holder's gathers has the strip of a reader's: `held[r][n]` for gather `n` of unit
    /// `r`.
    pub(super) held: Vec<Vec<usize>>,
}

impl Shares {
    /// Each reader's strips of `operand` paired with its holder's (`holder_of`), in order. Refused where
    /// a reader reads a strip that its holder does not, in order.
    pub(super) fn of(
        jobs: &[Job],
        seats: Seats<'_>,
        holder_of: &[Option<usize>],
        operand: Operand,
    ) -> Result<Self> {
        let gathers = gathers(jobs, seats, operand)?;
        let mut readers: Vec<Vec<Vec<usize>>> =
            gathers.iter().map(|g| vec![Vec::new(); g.len()]).collect();
        let mut held: Vec<Vec<usize>> = gathers
            .iter()
            .map(|g| Vec::with_capacity(g.len()))
            .collect();
        for (r, holder) in holder_of.iter().enumerate().take(gathers.len()) {
            let Some(h) = *holder else {
                continue;
            };
            let mut next = 0;
            for g in &gathers[r] {
                let holders = &gathers[h];
                while next < holders.len() && holders[next].strip != g.strip {
                    next += 1;
                }
                if next == holders.len() {
                    return Err(TensorError::Shape(format!(
                        "operand reuse: unit {r} reads a strip of {operand:?} its holder {h} does \
                         not, in order"
                    )));
                }
                readers[h][next].push(r);
                held[r].push(next);
                next += 1;
            }
        }
        Ok(Shares {
            gathers,
            readers,
            held,
        })
    }
}

/// What a pass adds around one gather: entries before its record and after it, and the
/// operands the record no longer reads (its resident flags). With `lead`, a copy of the record
/// with those resident flags added comes first, then `mid`, then the record: a holder that
/// gathers `A` alone and credits its readers before it gathers `B` ([`pull`]'s `early`).
#[derive(Default)]
pub(super) struct Edit {
    pub(super) before: Vec<Entry>,
    lead: Option<GatherFlags>,
    mid: Vec<Entry>,
    pub(super) after: Vec<Entry>,
    pub(super) resident: GatherFlags,
}

/// What a pass changes in an op's jobs: the edits around their gathers, and each unit's count in each
/// of its credit words, which its last list takes back.
pub(super) struct Rewrite {
    edits: HashMap<Place, Edit>,
    totals: Vec<[u32; WORDS]>,
}

impl Rewrite {
    pub(super) fn new(units: usize) -> Self {
        Rewrite {
            edits: HashMap::new(),
            totals: vec![[0; WORDS]; units],
        }
    }

    /// The edit around the gather at `at`.
    pub(super) fn edit(&mut self, at: Place) -> &mut Edit {
        self.edits.entry(at).or_default()
    }

    /// `unit` counts to `n` in `word`.
    pub(super) fn count(&mut self, unit: usize, word: CreditSlot, n: u32) {
        self.totals[unit][word.index()] = n;
    }

    /// The changes made in `jobs`.
    pub(super) fn apply(self, jobs: &mut [Job], seats: Seats<'_>) -> Result<()> {
        splice(jobs, self.edits);
        for (unit, total) in self.totals.iter().enumerate() {
            if total.iter().any(|&t| t != 0) {
                last_list(jobs, seats, unit)?.extend(back_to_zero(seats.tile(unit), total));
            }
        }
        Ok(())
    }
}

/// Rewrite `jobs` (job `j` on unit `(first + j) % units`) so that each reader of `shared` copies
/// its strips from its holders' L1 instead of reading them from GDDR: of the first operand, and
/// of the second where the deal has column groups. `tiles` names each unit's tile. Refused where
/// a reader's strips are not its holder's, in order, or a holder's strips land in more than two
/// slot ranges.
///
/// `early` (only with `A` shared alone): a holder gathers its strip of `A` alone, credits its
/// readers, and only then gathers its `B`; a reader gathers its `B` first, then waits for its
/// holder, copies `A` and credits it free, all in the same list. The list's end (the push to the
/// kernel) waits for the copy's read as for the gather's, so the kernel still finds `A` in
/// place; a reader's `B` reads overlap its holder's `A`, where otherwise a reader waits for its
/// holder's whole gather before it reads anything (W3 P1, the pipeline meter: 26 of a reader's
/// 62 us issuing qkv's reads).
pub fn pull(jobs: &mut [Job], seats: Seats<'_>, shared: &Shared, early: bool) -> Result<()> {
    let b_shared = shared.b_holder_of.iter().any(Option::is_some);
    if early && b_shared {
        return Err(TensorError::Shape(
            "operand reuse: `A` early only where `B` is not shared".into(),
        ));
    }
    let mut rewrite = Rewrite::new(seats.units);
    pull_operand(
        &mut rewrite,
        jobs,
        seats,
        &shared.holder_of,
        Operand::A,
        early,
    )?;
    if b_shared {
        pull_operand(
            &mut rewrite,
            jobs,
            seats,
            &shared.b_holder_of,
            Operand::B,
            false,
        )?;
    }
    rewrite.apply(jobs, seats)
}

/// The part of [`pull`] that shares `operand`'s strips with the units `holder_of` names a holder for.
fn pull_operand(
    rewrite: &mut Rewrite,
    jobs: &[Job],
    seats: Seats<'_>,
    holder_of: &[Option<usize>],
    operand: Operand,
    early: bool,
) -> Result<()> {
    seats.check_holders(holder_of)?;
    let Words { ready, freed } = operand.words();
    let shares = Shares::of(jobs, seats, holder_of, operand)?;
    // Each holder's slot range by its gathers, a word of its own for each.
    let mut ranges = vec![Vec::new(); seats.units];
    for (h, readers) in shares.readers.iter().enumerate() {
        if readers.iter().all(Vec::is_empty) {
            continue;
        }
        ranges[h] = slot_ranges(&shares.gathers[h], operand)?;
        let mut copies = [0u32; 2];
        for ((g, readers), &q) in shares.gathers[h].iter().zip(readers).zip(&ranges[h]) {
            let edit = rewrite.edit(g.at);
            if copies[q] > 0 {
                edit.before.push(freed[q].wait(copies[q]));
            }
            if early && !readers.is_empty() {
                // `A` alone first, its readers credited, then the record reads `B` alone.
                edit.lead = Some(operand.other().resident());
                edit.resident |= operand.resident();
            }
            let credits = if early {
                &mut edit.mid
            } else {
                &mut edit.after
            };
            credits.extend(readers.iter().map(|&r| ready.add(seats.tile(r), 1)));
            copies[q] += readers.len() as u32;
        }
        for (word, n) in freed.into_iter().zip(copies) {
            rewrite.count(h, word, n);
        }
    }
    let skew = 16 * u32::from(MISROUTE.of(operand));
    for (r, holder) in holder_of.iter().enumerate().take(seats.units) {
        let Some(h) = *holder else {
            continue;
        };
        let (gathers, holder) = (&shares.gathers[r], seats.tile(h));
        for (n, (g, &i)) in gathers.iter().zip(&shares.held[r]).enumerate() {
            let edit = rewrite.edit(g.at);
            let over = n + 1 == gathers.len() && OVERWAIT.on();
            let slots = g.strip.slots;
            let copy = if early {
                &mut edit.after
            } else {
                &mut edit.before
            };
            copy.push(ready.wait(n as u32 + 1 + u32::from(over)));
            copy.extend(copy_from(holder, slots + skew, slots, g.bytes));
            copy.push(freed[ranges[h][i]].add(holder, 1));
            edit.resident |= operand.resident();
        }
        rewrite.count(r, ready, gathers.len() as u32);
        COPIES.fetch_add(gathers.len() as u64, Ordering::Relaxed);
    }
    Ok(())
}

/// Which slot range each of a holder's `gathers` lands in, numbered as they first come. Refused past
/// the two that it has words for.
fn slot_ranges(gathers: &[Gather], operand: Operand) -> Result<Vec<usize>> {
    let mut seen: Vec<u32> = Vec::new();
    let range = |g: &Gather| {
        let known = seen.iter().position(|&s| s == g.strip.slots);
        known.unwrap_or_else(|| {
            seen.push(g.strip.slots);
            seen.len() - 1
        })
    };
    let ranges = gathers.iter().map(range).collect();
    if seen.len() > operand.words().freed.len() {
        return Err(TensorError::Shape(format!(
            "operand reuse: a holder's strips of {operand:?} land in {} slot ranges",
            seen.len()
        )));
    }
    Ok(ranges)
}

/// Splice each edit around its gather record, the last of a list first, so that each leaves the earlier
/// places where they were.
fn splice(jobs: &mut [Job], edits: HashMap<Place, Edit>) {
    let mut edits: Vec<_> = edits.into_iter().collect();
    edits.sort_by_key(|e| std::cmp::Reverse(e.0));
    for (at, edit) in edits {
        let Step::List { entries, .. } = &mut jobs[at.job][at.step] else {
            unreachable!("a gather is in a list");
        };
        let place = at.entry..at.entry + GATHER_ENTRIES;
        let mut record: Vec<Entry> = entries[place.clone()].to_vec();
        let lead = edit.lead.map(|flags| {
            let mut lead = record.clone();
            flag_gather(&mut lead[0], flags);
            lead
        });
        flag_gather(&mut record[0], edit.resident);
        let replacement = edit
            .before
            .into_iter()
            .chain(lead.into_iter().flatten())
            .chain(edit.mid)
            .chain(record)
            .chain(edit.after);
        entries.splice(place, replacement);
    }
}

/// `unit`'s last list: the writer's, after its last kernel and so after its last wait for a strip.
fn last_list<'j>(jobs: &'j mut [Job], seats: Seats<'_>, unit: usize) -> Result<&'j mut Vec<Entry>> {
    let last = jobs
        .iter_mut()
        .enumerate()
        .rfind(|(j, job)| seats.unit_of(*j) == unit && !job.is_empty());
    let lists = last.into_iter().flat_map(|(_, job)| job.iter_mut().rev());
    let mut entries = lists.filter_map(|step| match step {
        Step::List { entries, .. } => Some(entries),
        _ => None,
    });
    entries
        .next()
        .ok_or_else(|| TensorError::Shape(format!("operand reuse: unit {unit} has no list")))
}

/// The entries that take the credit words of the unit at `at` back to zero from `total`, its count in
/// each. A ready word is counted up to its total by the time its last wait returns; any other word (a
/// holder's or sender's frees) is waited for first, since other tiles raise it.
fn back_to_zero(at: At, total: &[u32; WORDS]) -> Vec<Entry> {
    let mut entries = Vec::new();
    for (word, &n) in (0..).zip(total).filter(|(_, &n)| n > 0) {
        let slot = CreditSlot::new(word);
        if ![READY, READY_B].contains(&slot) {
            entries.push(slot.wait(n));
        }
        entries.push(slot.take(at, n));
    }
    entries
}

#[cfg(test)]
mod tests {
    use crate::tile_op::distribute::shared;

    /// Every unit of a group but its holders has a holder in its group, holders have none, and
    /// each block runs once.
    #[test]
    fn a_shared_deal_runs_every_block_once_in_groups() {
        for (rows, cols, units, holders, b_holders) in [
            (8, 57, 120, 1, None),
            (8, 57, 120, 4, None),
            (3, 5, 8, 2, None),
            (16, 9, 120, 2, None),
            (8, 57, 120, 2, Some(1)),
            (3, 5, 8, 2, Some(2)),
            (16, 9, 120, 2, Some(3)),
        ] {
            let s = shared(rows, cols, units, holders, b_holders).unwrap();
            let mut seen = vec![0; rows * cols];
            for b in s.order.iter().flatten() {
                seen[*b] += 1;
            }
            assert!(seen.iter().all(|&n| n == 1), "{rows}x{cols} on {units}");
            for (u, h) in s.holder_of.iter().enumerate() {
                if let Some(h) = *h {
                    assert!(h < u && s.holder_of[h].is_none());
                    // In every round a reader has a block, its holder has one of the same row.
                    for t in (0..s.order.len()).step_by(units) {
                        if let Some(b) = s.order.get(t + u).copied().flatten() {
                            let held = s.order.get(t + h).copied().flatten();
                            assert_eq!(held.map(|x| x / cols), Some(b / cols), "round {t}");
                        }
                    }
                }
            }
            // A column reader's holder of `B`: a unit of an earlier group that holds `B` itself
            // and, in every round the reader has a block, has one of the same column.
            let b_shared = s.b_holder_of.iter().any(Option::is_some);
            assert_eq!(b_shared, b_holders.is_some_and(|_| rows > 1));
            for (u, h) in s.b_holder_of.iter().enumerate() {
                if let Some(h) = *h {
                    assert!(h < u && s.b_holder_of[h].is_none());
                    for t in (0..s.order.len()).step_by(units) {
                        if let Some(b) = s.order.get(t + u).copied().flatten() {
                            let held = s.order.get(t + h).copied().flatten();
                            assert_eq!(held.map(|x| x % cols), Some(b % cols), "round {t}");
                        }
                    }
                }
            }
            // With `B` shared the groups are one size, and the remainder runs nothing.
            if b_holders.is_some() {
                let used = units / rows.min(units) * rows.min(units);
                for u in used..units {
                    assert!((u..s.order.len())
                        .step_by(units)
                        .all(|j| s.order[j].is_none()));
                }
            }
        }
    }

    #[test]
    fn nothing_is_shared_where_a_row_has_one_unit_or_one_block() {
        assert_eq!(shared(120, 57, 120, 1, None), None);
        assert_eq!(shared(8, 1, 120, 1, None), None);
        assert_eq!(shared(120, 57, 120, 1, Some(1)), None);
    }

    use super::{CreditSlot, Operand, GATHER_ENTRIES};
    use crate::matmul::{Fidelity, SrcRoute};
    use crate::tensor::{self, BlockStream, DramAlloc, DramTensor, Elem, Reads, Reuse, Step};
    use tt_isa::dm::record::{Gather as Header, GatherFlags};
    use tt_isa::dm::words::{Credit, L1Read, WaitCredit};
    use tt_isa::dm::{credit_word, op, record, CREDIT_WORDS};
    use tt_isa::dram::Dram;

    /// `[m, k, n]` on `units`, blocks `[mb, kq, nb]`, its units sharing with `reuse`: the work.
    fn product(
        [m, k, n]: [usize; 3],
        units: usize,
        block: [usize; 3],
        reuse: Reuse,
    ) -> (Vec<tensor::Job>, Vec<(u8, u8)>) {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc_elem(&mut alloc, m, k, Elem::F32).unwrap();
        let b = DramTensor::alloc_elem(&mut alloc, k, n, Elem::F32).unwrap();
        let tiles: Vec<(u8, u8)> = (0..units)
            .map(|u| (1 + (u % 7) as u8, 2 + (u / 7) as u8))
            .collect();
        let reads = Reads {
            thin: true,
            resident_a: true,
            unpack_b: true,
            packed_a: None,
            stacked_a: None,
            stream_k: true,
            stream_prefetch: true,
            prefetch_units: [crate::session::PREFETCH_UNITS; 2],
            block_stream: BlockStream::Fixed(block),
            reuse,
            out: crate::matmul::Out::Fp32,
        };
        let (work, ..) = tensor::matmul_dram(
            &mut alloc,
            tensor::Product::new(&a, &b, (SrcRoute::Tf32FromFp32, Fidelity::HiFi4)),
            tensor::ProductJobs {
                pipeline: true,
                tiles: &tiles,
                ..tensor::ProductJobs::on(units, reads)
            },
        )
        .unwrap();
        (work.jobs, tiles)
    }

    /// A one-tile-row product of `m` rows (W3's batched decode), `[m, k, n]` on `units` as the
    /// session plans it unshared (`K` whole, or blocked to `k_block` tiles: `KBlocks`), its units
    /// sharing `A` with `reuse` (`tensor::thin_share`): the work.
    fn thin_product(
        [m, k, n]: [usize; 3],
        units: usize,
        k_block: Option<usize>,
        reuse: Reuse,
    ) -> (Vec<tensor::Job>, Vec<(u8, u8)>) {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc_elem(&mut alloc, m, k, Elem::F32).unwrap();
        let b = DramTensor::alloc_elem(&mut alloc, k, n, Elem::F32).unwrap();
        let tiles: Vec<(u8, u8)> = (0..units)
            .map(|u| (1 + (u % 7) as u8, 2 + (u / 7) as u8))
            .collect();
        let reads = Reads {
            thin: true,
            resident_a: true,
            unpack_b: true,
            packed_a: None,
            stacked_a: None,
            stream_k: true,
            stream_prefetch: true,
            prefetch_units: [crate::session::PREFETCH_UNITS; 2],
            block_stream: BlockStream::Off,
            reuse,
            out: crate::matmul::Out::Fp32,
        };
        let (work, ..) = tensor::matmul_dram(
            &mut alloc,
            tensor::Product::new(&a, &b, (SrcRoute::Tf32FromFp32, Fidelity::HiFi4)),
            tensor::ProductJobs {
                max_k_tiles: k_block.and_then(std::num::NonZeroUsize::new),
                tiles: &tiles,
                ..tensor::ProductJobs::on(units, reads)
            },
        )
        .unwrap();
        (work.jobs, tiles)
    }

    /// Shape, units, `K` block and holders.
    type ThinCase = ([usize; 3], usize, Option<usize>, usize);

    /// One-tile-row products: the 1.7B's at 32 rows
    /// (`down`'s `K` blocked as the plan blocks it), and small ones, ragged, `K` whole (`A` held
    /// across a unit's blocks) and blocked (`A` a strip a chunk).
    const THIN_CASES: [ThinCase; 9] = [
        ([32, 2048, 6144], 96, None, 16),
        ([32, 2048, 2048], 64, None, 8),
        ([32, 8192, 2048], 64, None, 8),
        ([32, 2048, 49152], 96, None, 32),
        ([8, 256, 576], 8, None, 2),
        ([5, 232, 600], 6, None, 1),
        ([32, 512, 1024], 8, Some(4), 3),
        ([7, 1000, 300], 5, Some(8), 2),
        ([32, 512, 160], 8, Some(4), 2),
    ];

    /// [`copies_land_what_the_gathers_read_under_any_interleaving`] for one-tile-row products:
    /// the same kernels, `A` copied by every reader, and every interleaving lands what the
    /// gathers would have read.
    #[test]
    fn a_thin_product_s_copies_land_what_its_gathers_read() {
        for (shape, units, k_block, holders) in THIN_CASES {
            let (plain, _) = thin_product(shape, units, k_block, Reuse::Off);
            let reuse = Reuse::Pull {
                holders,
                b_holders: None,
            };
            let (shared, tiles) = thin_product(shape, units, k_block, reuse);
            let kernels = super::super::kernels_of;
            assert_eq!(kernels(&plain), kernels(&shared), "{shape:?}");
            let copies = |jobs: &[tensor::Job]| {
                jobs.iter()
                    .flatten()
                    .filter_map(|s| match s {
                        Step::List { entries, .. } => Some(entries),
                        _ => None,
                    })
                    .flatten()
                    .filter(|e| e[0] == op::READ_L1)
                    .count()
            };
            assert_eq!(copies(&plain), 0, "{shape:?}: unshared copies nothing");
            assert!(copies(&shared) > 0, "{shape:?}: nothing is shared");
            // Every unit that reads `A` from GDDR unshared either holds or copies it shared, and
            // only the holders read it: at most `holders` a group of one.
            let reads_a = |jobs: &[tensor::Job]| {
                let mut readers = std::collections::BTreeSet::new();
                for (j, job) in jobs.iter().enumerate() {
                    for s in job {
                        if let Step::List { entries, .. } = s {
                            let mut gathers = entries.iter().filter_map(Header::of);
                            if gathers.any(|g| !g.word.contains(GatherFlags::A_RESIDENT)) {
                                readers.insert(j % units);
                            }
                        }
                    }
                }
                readers
            };
            let (before, after) = (reads_a(&plain), reads_a(&shared));
            assert!(
                after.len() <= holders && after.is_subset(&before),
                "{shape:?}: {after:?}"
            );
            // `A` early: a reader's copies follow its gather of `B`; a holder that credits reads
            // `A` alone (`B` resident) first, then `B` alone.
            for entries in shared.iter().flatten().filter_map(|s| match s {
                Step::List { entries, .. } => Some(entries),
                _ => None,
            }) {
                let at = |op: u32| entries.iter().position(|e| e[0] == op);
                if let Some(copy) = at(op::READ_L1) {
                    assert!(at(record::GATHER).is_some_and(|g| g < copy), "{shape:?}");
                }
                // A holder's credits are each +1 (the last list's return to zero is not one).
                let ready = Operand::A.words().ready.address();
                let mut credits = entries.iter().filter_map(Credit::of);
                if credits.any(|c| c.addr == ready && c.value == 1) {
                    let both = GatherFlags::A_RESIDENT | GatherFlags::B_RESIDENT;
                    let gathers: Vec<_> = entries
                        .iter()
                        .filter_map(Header::of)
                        .map(|g| g.word.flags() & both)
                        .collect();
                    assert_eq!(
                        gathers,
                        [GatherFlags::B_RESIDENT, GatherFlags::A_RESIDENT],
                        "{shape:?}: a holder's split gather"
                    );
                }
            }
            let seeds = if units > 16 { 2 } else { 64 };
            for seed in 0..seeds {
                run(&shared, &tiles, seed).unwrap_or_else(|e| panic!("{shape:?} seed {seed}: {e}"));
            }
        }
    }

    /// The negative control for one-tile-row products: with `K` blocked, a holder that gathers
    /// its next chunk of `A` without waiting for its readers' copies lets some interleaving copy
    /// a later chunk.
    #[test]
    fn a_thin_holder_that_does_not_wait_for_its_copies_is_caught() {
        let reuse = Reuse::Pull {
            holders: 2,
            b_holders: None,
        };
        caught_without_waits(thin_product([32, 512, 1024], 8, Some(4), reuse), Operand::A);
    }

    /// The strip of `operand` a `GATHER` at `e[at..]` reads: its flags, slots, first tile,
    /// extent and tensor reference.
    fn strip(e: &[[u32; 8]], at: usize, operand: Operand) -> Vec<u32> {
        let h = Header::of(&e[at]).unwrap();
        let mut s = vec![operand.of(h.word).bits()];
        s.extend(operand.span(&h));
        let reference = operand.reference();
        s.extend(e[at + reference]);
        s.extend(e[at + reference + 1]);
        s
    }

    /// The end of a list in [`run`]'s programs: where its kernel would read what it gathered.
    const LIST_END: u32 = u32::MAX;

    /// Run every unit's lists as one program each, interleaved at random by `seed`: credits add
    /// to their tile's words, a credit wait holds its unit until its word reaches the target, a
    /// gather fills each operand's slots with its strip (each 16 KiB piece apart), and a
    /// copy takes the holder's pieces as they are when it runs. Each gather the pass made
    /// resident must find, in every piece, the strip it would have read, by its list's end (the
    /// push to the kernel, which waits for the list's reads); nothing may stall; every word ends
    /// at zero.
    fn run(jobs: &[tensor::Job], tiles: &[(u8, u8)], seed: u64) -> Result<(), String> {
        let units = tiles.len();
        let programs: Vec<Vec<[u32; 8]>> = (0..units)
            .map(|u| {
                jobs.iter()
                    .enumerate()
                    .filter(|(j, _)| j % units == u)
                    .flat_map(|(_, job)| job.iter())
                    .filter_map(|s| match s {
                        Step::List { entries, .. } => {
                            Some(entries.iter().copied().chain([[LIST_END; 8]]))
                        }
                        _ => None,
                    })
                    .flatten()
                    .collect()
            })
            .collect();
        // Per unit, what its list's resident gathers must find by its end: (slot, strip).
        let mut expected: Vec<Vec<(u32, Vec<u32>, Operand)>> = vec![Vec::new(); units];
        let unit_of = |x: u32, y: u32| {
            tiles
                .iter()
                .position(|&t| t == (x as u8, y as u8))
                .expect("a credit or copy to one of the op's tiles")
        };
        let word = |addr: u32| {
            (0..CREDIT_WORDS)
                .position(|i| credit_word(i) == addr)
                .unwrap()
        };
        let mut words = vec![[0u32; CREDIT_WORDS as usize]; units];
        let mut slots: Vec<std::collections::HashMap<u32, Vec<u32>>> =
            vec![Default::default(); units];
        let mut pc = vec![0usize; units];
        let mut rng = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let piece = tt_isa::noc::niu::MAX_REQUEST_BYTES;
        loop {
            let runnable: Vec<usize> = (0..units)
                .filter(|&u| match programs[u].get(pc[u]) {
                    None => false,
                    Some(e) => WaitCredit::of(e).is_none_or(|w| {
                        (words[u][word(w.addr)].wrapping_sub(w.target) as i32) >= 0
                    }),
                })
                .collect();
            if runnable.is_empty() {
                if let Some(u) = (0..units).find(|&u| pc[u] < programs[u].len()) {
                    return Err(format!("stalled: unit {u} at {:?}", programs[u][pc[u]]));
                }
                break;
            }
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = runnable[(rng >> 33) as usize % runnable.len()];
            let p = &programs[u];
            let e = p[pc[u]];
            match e[0] {
                op::CREDIT => {
                    let c = Credit::of(&e).unwrap();
                    let w = &mut words[unit_of(c.x, c.y)][word(c.addr)];
                    *w = w.wrapping_add(c.value);
                }
                op::READ_L1 => {
                    let r = L1Read::of(&e).unwrap();
                    let h = unit_of(r.x, r.y);
                    let got = slots[h].get(&r.from).cloned().unwrap_or_default();
                    slots[u].insert(r.to, got);
                }
                record::GATHER => {
                    let g = Header::of(&e).unwrap();
                    let word = g.word;
                    for operand in [Operand::A, Operand::B] {
                        let [at, _, extent] = operand.span(&g);
                        let s = strip(p, pc[u], operand);
                        let bytes = (u64::from(extent)
                            * u64::from(word.kt())
                            * operand.slot(word).unwrap())
                            as u32;
                        for off in (0..bytes).step_by(piece as usize) {
                            if !word.contains(operand.resident()) {
                                slots[u].insert(at + off, s.clone());
                            } else {
                                expected[u].push((at + off, s.clone(), operand));
                            }
                        }
                    }
                }
                LIST_END => {
                    for (at, s, operand) in std::mem::take(&mut expected[u]) {
                        if slots[u].get(&at) != Some(&s) {
                            return Err(format!(
                                "unit {u}: a copied strip of {operand:?} is not the one it reads"
                            ));
                        }
                    }
                }
                _ => {}
            }
            pc[u] += match e[0] {
                record::GATHER => GATHER_ENTRIES,
                LIST_END => 1,
                h => record::len(h).max(1),
            };
        }
        match words.iter().position(|w| w.iter().any(|&x| x != 0)) {
            Some(u) => Err(format!("unit {u}'s words end at {:?}", words[u])),
            None => Ok(()),
        }
    }

    /// Shape, units, block, and the holders of `A` a group and of `B` a column group.
    type Case = ([usize; 3], usize, [usize; 3], usize, Option<usize>);

    const CASES: [Case; 9] = [
        ([256, 256, 576], 8, [2, 2, 3], 1, None),
        ([256, 256, 576], 8, [4, 2, 3], 2, None),
        ([200, 256, 600], 6, [2, 2, 3], 1, None),
        ([2048, 2048, 16384], 120, [8, 2, 9], 4, None),
        // `B` shared too: groups of two, two groups of four, an idle remainder with two holders
        // a column group, groups of one (only `B` shared), and H1's product.
        ([256, 256, 576], 8, [2, 2, 3], 1, Some(1)),
        ([256, 256, 576], 8, [4, 2, 3], 2, Some(1)),
        ([256, 256, 576], 9, [2, 2, 3], 1, Some(2)),
        ([200, 256, 600], 6, [2, 2, 3], 1, Some(1)),
        ([2048, 2048, 16384], 120, [8, 2, 9], 2, Some(1)),
    ];

    /// The shared product's copies land what its gathers would have read, under any
    /// interleaving, with no stall and every word back at zero; its kernels are the unshared
    /// product's, word for word, and the readers of each shared operand read none of it from
    /// GDDR.
    #[test]
    fn copies_land_what_the_gathers_read_under_any_interleaving() {
        for (shape, units, block, holders, b_holders) in CASES {
            let (plain, _) = product(shape, units, block, Reuse::Off);
            let reuse = Reuse::Pull { holders, b_holders };
            let (shared, tiles) = product(shape, units, block, reuse);
            let kernels = super::super::kernels_of;
            assert_eq!(kernels(&plain), kernels(&shared), "{shape:?}");
            let resident = |flags: GatherFlags| {
                shared
                    .iter()
                    .flatten()
                    .filter_map(|s| match s {
                        Step::List { entries, .. } => Some(entries),
                        _ => None,
                    })
                    .flatten()
                    .filter_map(Header::of)
                    .filter(|g| g.word.intersects(flags))
                    .count()
            };
            assert!(
                resident(GatherFlags::A_RESIDENT | GatherFlags::B_RESIDENT) > 0,
                "{shape:?}: something is shared"
            );
            assert_eq!(
                resident(GatherFlags::B_RESIDENT) > 0,
                b_holders.is_some(),
                "{shape:?}: B shared as asked"
            );
            let seeds = if units > 16 { 1 } else { 64 };
            for seed in 0..seeds {
                run(&shared, &tiles, seed).unwrap_or_else(|e| panic!("{shape:?} seed {seed}: {e}"));
            }
        }
    }

    /// Unmeasured, `Auto` shares nothing; an explicit scheme is taken as asked; no tiles, no
    /// sharing.
    #[test]
    fn auto_shares_nothing_unmeasured_and_a_scheme_as_asked() {
        let tiles = [(1, 2), (2, 2)];
        assert_eq!(super::share(Reuse::Auto, &tiles), None);
        assert_eq!(super::share(Reuse::Off, &tiles), None);
        let asked = Reuse::Pull {
            holders: 2,
            b_holders: Some(1),
        };
        let s = super::share(asked, &tiles).expect("an explicit scheme");
        assert_eq!((s.holders, s.b_holders), (2, Some(1)));
        assert_eq!(super::share(asked, &[]), None);
    }

    /// The negative control: a holder that gathers into its slots without waiting for its
    /// readers' copies lets some interleaving copy a later strip.
    #[test]
    fn a_holder_that_does_not_wait_for_its_copies_is_caught() {
        let reuse = Reuse::Pull {
            holders: 1,
            b_holders: None,
        };
        caught_without_waits(product([256, 256, 576], 8, [2, 2, 3], reuse), Operand::A);
    }

    /// [`a_holder_that_does_not_wait_for_its_copies_is_caught`] for a holder of `B`.
    #[test]
    fn a_holder_of_b_that_does_not_wait_for_its_copies_is_caught() {
        let reuse = Reuse::Pull {
            holders: 1,
            b_holders: Some(1),
        };
        caught_without_waits(product([256, 256, 576], 8, [2, 2, 3], reuse), Operand::B);
    }

    /// Drop every wait for copies of `operand` before a gather; some interleaving must then fail.
    fn caught_without_waits(
        (mut jobs, tiles): (Vec<tensor::Job>, Vec<(u8, u8)>),
        operand: Operand,
    ) {
        let freed = operand.words().freed.map(CreditSlot::address);
        let mut dropped = 0;
        for step in jobs.iter_mut().flatten() {
            if let Step::List { entries, .. } = step {
                let before = entries.len();
                // Only the waits before a gather, not the last list's before it returns.
                let gathers = entries.iter().any(|e| e[0] == record::GATHER);
                let freed_wait =
                    |e: &[u32; 8]| WaitCredit::of(e).is_some_and(|w| freed.contains(&w.addr));
                entries.retain(|e| !(gathers && freed_wait(e)));
                dropped += before - entries.len();
            }
        }
        assert!(dropped > 0);
        let caught = (0..256)
            .filter(|&seed| run(&jobs, &tiles, seed).is_err())
            .count();
        assert!(caught > 0, "no interleaving saw the race");
    }
}
