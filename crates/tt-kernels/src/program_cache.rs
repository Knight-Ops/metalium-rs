//! Resident kernel programs: the host's mirror of one tile's program cache.
//!
//! A role program is a few hundred to eight thousand instruction words, and a
//! tile used to hold exactly one per role, rewritten whenever consecutive
//! kernels differed -- which, for the blocks of one matmul, they do at every
//! ragged edge. [`ProgramCache`] keeps any number of programs resident in
//! `tt_isa::l1::PROGRAM_CACHE`, and a `KERNEL` list entry names which one each
//! role runs (`tt_isa::dm::op::KERNEL`), so a block of a shape the tile has
//! seen costs no upload and no new list.
//!
//! The host wrote every byte of the region, so it knows exactly what is there;
//! the device keeps no bookkeeping. The policy, chosen against the working
//! sets measured in the checklist (an MNIST step's kernels: 117 KB on one
//! tile, 34 KB on eight, in a 252 KB region (240 KB since the trace buffer grew, X3)):
//!
//! * **Keyed by the program's words**, compared exactly, as the fixed slots
//!   already were.
//! * **First fit**, coalescing on free.
//! * **Least recently used** evicted first.
//! * **Pinned** while a list in flight names it: [`ProgramCache::place`] pins,
//!   [`ProgramCache::unpin_all`] releases once the list has finished. Evicting a
//!   program a submitted list still names would run whatever replaced it.
//! * **Held** by the traces that name it, which only orders eviction: an unheld
//!   program goes first, but a held one goes too when nothing else makes room. A
//!   trace keeps its programs' words and puts back what is missing before it
//!   replays ([`ProgramCache::restore`]), so the traces of a generator need not
//!   fit the cache together, only each alone (`docs/guide/traced-execution.md`).
//! * **Protected** while the capture in progress holds it
//!   ([`ProgramCache::protect`]): a trace's own programs must all be resident at
//!   once, so a capture never evicts one it took -- within a program segment: where
//!   they fill the region, the capture unprotects them and begins another, and its
//!   stream copies back what the later segments need (`Session::set_program_segments`).
//! * **Admission**: a program larger than half the region is not cached
//!   ([`Placed::Bypass`]); it runs from the fixed slot, as before, so one huge
//!   kernel cannot flush everything else.
//! * **Reserved** while an op whose units wait on each other's credits is queued
//!   ([`ProgramCache::set_reserving`]): every program its lists name is placed before any unit's
//!   list is queued (`Session::place_linked`), and kept through the drains its queueing makes,
//!   which unpin everything ([`ProgramCache::unreserve_all`] once the op is queued). Unreserved,
//!   a later list's placement could evict an earlier list's programs of the same op, and its
//!   own placement be refused after partners' lists were queued, which then wait forever.
//! * **Invalidated** whenever the tile is reset ([`ProgramCache::clear`]).
//! * **Settled** by a segmented trace replayed again and again ([`ProgramCache::settle`]): its replay
//!   leaves the programs it found, so what its walk records (pins, use order, fences, counters) is
//!   the same each time, kept once and put back whole.
//! * **Fenced** where a copy queued behind what is in flight took a program's place
//!   ([`ProgramCache::restore_queued`]: a segmented trace's B-mover copies): the bytes of what it
//!   evicted that it does not cover are given to nothing until [`ProgramCache::unpin_all`], since a
//!   list queued before the copy may still run from them.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use tt_isa::l1::Region;

use crate::codec::{Reader, Writer};

/// What a cache has done, for a gate or a profile.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_uploaded: u64,
    pub evictions: u64,
    /// Evictions of programs some trace held: each costs that trace a restore at its next replay.
    pub held_evictions: u64,
    /// Their bytes.
    pub held_evicted_bytes: u64,
    /// Programs too large to admit.
    pub bypassed: u64,
}

impl CacheStats {
    fn each(self, o: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        CacheStats {
            hits: f(self.hits, o.hits),
            misses: f(self.misses, o.misses),
            bytes_uploaded: f(self.bytes_uploaded, o.bytes_uploaded),
            evictions: f(self.evictions, o.evictions),
            held_evictions: f(self.held_evictions, o.held_evictions),
            held_evicted_bytes: f(self.held_evicted_bytes, o.held_evicted_bytes),
            bypassed: f(self.bypassed, o.bypassed),
        }
    }

    fn since(self, before: Self) -> Self {
        self.each(before, |a, b| a - b)
    }

    fn add(&mut self, more: Self) {
        *self = self.each(more, |a, b| a + b);
    }
}

/// What a placement or a restore did, as an [`Event`] records it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Outcome {
    Hit(u64),
    Upload(u64),
    Bypass,
    Full,
}

impl Outcome {
    fn of(r: &Result<Placed, CacheError>) -> Self {
        match r {
            Ok(Placed::Hit(at)) => Outcome::Hit(*at),
            Ok(Placed::Upload(at)) => Outcome::Upload(*at),
            Ok(Placed::Bypass) => Outcome::Bypass,
            Err(CacheError::Full { .. }) => Outcome::Full,
        }
    }
}

/// One call a cache took, recorded while [`ProgramCache::set_log`] is on (what a failed build of
/// `silicon_bench_models` writes, `TT_GEN_PROGRAM_LOG`). Programs are named by their [`hash`] and
/// word count.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Event {
    Place {
        hash: u64,
        words: u32,
        held_too: bool,
        result: Outcome,
    },
    Restore {
        hash: u64,
        words: u32,
        at: u64,
        evict: bool,
        result: Outcome,
    },
    /// [`ProgramCache::restore_queued`].
    RestoreQueued {
        hash: u64,
        words: u32,
        at: u64,
        result: Outcome,
    },
    Hold {
        hash: u64,
        at: u64,
    },
    Release {
        hash: u64,
        at: u64,
    },
    Protect {
        hash: u64,
        at: u64,
    },
    UnprotectAll,
    UnpinAll,
    /// [`ProgramCache::set_reserving`].
    Reserving(bool),
    /// [`ProgramCache::unreserve_all`].
    UnreserveAll,
    ClearUnheld,
    ClearUnprotected,
    Clear,
    /// A program resident when logging began, as it was: the state the log starts from, least
    /// recently used first (the order eviction takes them in).
    Resident {
        hash: u64,
        words: u32,
        at: u64,
        held: u32,
        protected: bool,
        pinned: bool,
    },
}

impl Event {
    /// One line of tab-separated fields: the kind, then its fields in order ([`Event::parse`]).
    pub fn line(&self) -> String {
        let o = |r: &Outcome| match r {
            Outcome::Hit(at) => format!("hit\t{at}"),
            Outcome::Upload(at) => format!("upload\t{at}"),
            Outcome::Bypass => "bypass\t0".into(),
            Outcome::Full => "full\t0".into(),
        };
        match self {
            Event::Place {
                hash,
                words,
                held_too,
                result,
            } => format!("place\t{hash}\t{words}\t{}\t{}", *held_too as u8, o(result)),
            Event::Restore {
                hash,
                words,
                at,
                evict,
                result,
            } => format!(
                "restore\t{hash}\t{words}\t{at}\t{}\t{}",
                *evict as u8,
                o(result)
            ),
            Event::RestoreQueued {
                hash,
                words,
                at,
                result,
            } => format!("restore_queued\t{hash}\t{words}\t{at}\t{}", o(result)),
            Event::Hold { hash, at } => format!("hold\t{hash}\t{at}"),
            Event::Release { hash, at } => format!("release\t{hash}\t{at}"),
            Event::Protect { hash, at } => format!("protect\t{hash}\t{at}"),
            Event::UnprotectAll => "unprotect_all".into(),
            Event::UnpinAll => "unpin_all".into(),
            Event::Reserving(on) => format!("reserving\t{}", *on as u8),
            Event::UnreserveAll => "unreserve_all".into(),
            Event::ClearUnheld => "clear_unheld".into(),
            Event::ClearUnprotected => "clear_unprotected".into(),
            Event::Clear => "clear".into(),
            Event::Resident {
                hash,
                words,
                at,
                held,
                protected,
                pinned,
            } => format!(
                "resident\t{hash}\t{words}\t{at}\t{held}\t{}\t{}",
                *protected as u8, *pinned as u8
            ),
        }
    }

    /// The event [`Event::line`] wrote, if `line` is one.
    pub fn parse(line: &str) -> Option<Event> {
        let f: Vec<&str> = line.split('\t').collect();
        let n = |i: usize| f.get(i)?.parse::<u64>().ok();
        let b = |i: usize| Some(n(i)? != 0);
        let o = |i: usize| {
            let at = n(i + 1)?;
            Some(match *f.get(i)? {
                "hit" => Outcome::Hit(at),
                "upload" => Outcome::Upload(at),
                "bypass" => Outcome::Bypass,
                "full" => Outcome::Full,
                _ => return None,
            })
        };
        Some(match *f.first()? {
            "place" => Event::Place {
                hash: n(1)?,
                words: n(2)? as u32,
                held_too: b(3)?,
                result: o(4)?,
            },
            "restore" => Event::Restore {
                hash: n(1)?,
                words: n(2)? as u32,
                at: n(3)?,
                evict: b(4)?,
                result: o(5)?,
            },
            "restore_queued" => Event::RestoreQueued {
                hash: n(1)?,
                words: n(2)? as u32,
                at: n(3)?,
                result: o(4)?,
            },
            "hold" => Event::Hold {
                hash: n(1)?,
                at: n(2)?,
            },
            "release" => Event::Release {
                hash: n(1)?,
                at: n(2)?,
            },
            "protect" => Event::Protect {
                hash: n(1)?,
                at: n(2)?,
            },
            "unprotect_all" => Event::UnprotectAll,
            "unpin_all" => Event::UnpinAll,
            "reserving" => Event::Reserving(b(1)?),
            "unreserve_all" => Event::UnreserveAll,
            "clear_unheld" => Event::ClearUnheld,
            "clear_unprotected" => Event::ClearUnprotected,
            "clear" => Event::Clear,
            "resident" => Event::Resident {
                hash: n(1)?,
                words: n(2)? as u32,
                at: n(3)?,
                held: n(4)? as u32,
                protected: b(5)?,
                pinned: b(6)?,
            },
            _ => return None,
        })
    }
}

/// Where a program is, and whether the caller must write it there.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Placed {
    /// Already resident at this address.
    Hit(u64),
    /// Given this address; the caller writes the program there before any
    /// list names it.
    Upload(u64),
    /// Not cached: run it from the fixed slot.
    Bypass,
}

/// Why a program could not be placed.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CacheError {
    /// Everything resident is pinned, and what is free is not enough.
    Full { bytes: u64 },
}

#[derive(Clone)]
struct Resident {
    words: Arc<[u32]>,
    hash: u64,
    at: u64,
    last_use: u64,
    pinned: bool,
    /// Traces that name it (`crate::trace`): evicted after every unheld program.
    held: u32,
    /// Held by the capture in progress: never evicted until it ends.
    protected: bool,
    /// Named by a list of the op being queued ([`ProgramCache::set_reserving`]): never evicted,
    /// whatever unpins it, until [`ProgramCache::unreserve_all`].
    reserved: bool,
}

/// A resident program as [`ProgramCache::programs`] lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    pub at: u64,
    pub words: Arc<[u32]>,
    pub hash: u64,
    pub held: u32,
    pub protected: bool,
}

/// What one replay of a segmented trace does to a cache that the same trace's last replay left, with
/// nothing between ([`ProgramCache::settle`]): all of it relative, so each such replay repeats it.
/// A few words a resident program, and the cache's region bounds those.
#[derive(Clone, Debug)]
pub struct Settled {
    /// The cache's [`ProgramCache::edits`] it holds at.
    edits: u64,
    /// The cache's contents it holds at ([`ProgramCache::fingerprint`]), once known: a cache that
    /// other traces' walks left as this replay finds it, by another path, takes it too. Noted at
    /// its first replay at [`Settled::edits`] ([`ProgramCache::note_settled`]).
    holds_at: Option<u64>,
    /// For each resident, by address: how far past the clock the replay last used it, none if
    /// never. By address, not by index: a cache of the same contents by another path may list
    /// its residents in another order.
    uses: Vec<(u64, Option<u64>)>,
    clock: u64,
    changes: u64,
    stats: CacheStats,
    /// The free ranges and the fences while the replay runs.
    free: BTreeMap<u64, u64>,
    fenced: Vec<(u64, u64)>,
}

impl Settled {
    /// The bytes it keeps on the host, about.
    pub fn host_bytes(&self) -> u64 {
        (self.uses.len() * 16 + (self.free.len() + self.fenced.len()) * 16) as u64
    }

    /// For a gate: the same with its last used program's use forgotten and its fences dropped, as a
    /// wrong record would have it.
    #[doc(hidden)]
    pub fn probe_wrong(&mut self) {
        if let Some((_, u)) = self.uses.iter_mut().rev().find(|(_, u)| u.is_some()) {
            *u = None;
        }
        self.fenced.clear();
    }
}

/// A cache where a walk begins, for [`ProgramCache::transition`]: its fingerprint and counts.
#[derive(Clone, Copy, Debug)]
pub struct Start {
    from: u64,
    clock: u64,
    changes: u64,
    edits: u64,
    stats: CacheStats,
}

/// What a walk did to a cache it found at one fingerprint ([`ProgramCache::fingerprint`]),
/// whatever calls left it there: a walk of the same calls from a cache of that fingerprint does
/// the same ([`ProgramCache::transit`]). A trace's replay after another trace's, recorded once:
/// the cache it leaves, with its clock and counts relative to where it began.
#[derive(Clone)]
pub struct Transition {
    from: u64,
    /// The clock the walk began at: what the cache it left last used after it, the walk used.
    start: u64,
    end: ProgramCache,
    changes: u64,
    edits: u64,
    stats: CacheStats,
}

impl Transition {
    /// The fingerprint it starts from.
    pub fn from(&self) -> u64 {
        self.from
    }

    /// For a gate: the same with the last program the walk used forgotten, as a wrong record would
    /// have it.
    #[doc(hidden)]
    pub fn probe_wrong(&mut self) {
        let start = self.start;
        if let Some(r) = (self.end.resident.iter_mut())
            .filter(|r| r.last_use > start)
            .max_by_key(|r| r.last_use)
        {
            r.last_use = start;
        }
    }
}

/// A cache before a replay's walk, for [`ProgramCache::settle`].
pub struct Before {
    cache: ProgramCache,
}

/// One tile's program cache: see the module documentation.
#[derive(Clone)]
pub struct ProgramCache {
    region: Region,
    /// Free byte ranges, `offset -> bytes`, coalesced.
    free: BTreeMap<u64, u64>,
    resident: Vec<Resident>,
    by_hash: HashMap<u64, Vec<usize>>,
    clock: u64,
    stats: CacheStats,
    /// How many times the cache was forgotten ([`ProgramCache::clear`]): a
    /// hold taken before one names a program that is no longer there.
    clears: u64,
    /// Moved on whenever a program may have left or lost its holds (an eviction, a
    /// release, a clear): a trace restored at the same count needs no restoring.
    changes: u64,
    /// Moved on by every call that may change what is resident, held, protected, reserved or last
    /// used: at the same count the cache is as it was, but for what [`ProgramCache::unpin_all`]
    /// and [`ProgramCache::replay_settled`] do, which repeat themselves.
    edits: u64,
    /// Nothing is pinned or fenced ([`ProgramCache::unpin_all`] ran last).
    idle: bool,
    /// Whether anything may be protected: [`ProgramCache::protected_across`] costs nothing where
    /// nothing is.
    any_protected: bool,
    /// Every call, while logging ([`ProgramCache::set_log`]).
    log: Option<Vec<Event>>,
    /// Byte ranges `(offset, bytes)` taken out of `free` though nothing resident covers them: what
    /// a queued copy evicted that a list queued before it may still run from
    /// ([`ProgramCache::restore_queued`]). Free again at [`ProgramCache::unpin_all`].
    fenced: Vec<(u64, u64)>,
    /// Whether what is placed now is reserved ([`ProgramCache::set_reserving`]).
    reserving: bool,
    /// Whether anything was reserved since [`ProgramCache::unreserve_all`]: every op calls it, so
    /// it costs nothing where none was.
    any_reserved: bool,
}

/// Is a role program of `words` words cached on a tile, rather than run from
/// its fixed slot? The admission rule of a cache over
/// `tt_isa::l1::PROGRAM_CACHE`, known before any cache exists.
pub fn admitted(words: usize) -> bool {
    words > 0 && words as u64 * 4 <= tt_isa::l1::PROGRAM_CACHE.len() / 2
}

/// Programs start on 16-byte boundaries (`tt_isa::dm::Entry::decode` refuses
/// anything else).
const ALIGN: u64 = 16;

/// The key [`ProgramCache::place_hashed`] takes with a program's words.
pub fn hash(words: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

impl ProgramCache {
    /// An empty cache over `region` (`tt_isa::l1::PROGRAM_CACHE` on a tile).
    pub fn new(region: Region) -> Self {
        let base = region.base.next_multiple_of(ALIGN);
        ProgramCache {
            region,
            free: BTreeMap::from([(base, region.end - base)]),
            resident: Vec::new(),
            by_hash: HashMap::new(),
            clock: 0,
            stats: CacheStats::default(),
            clears: 0,
            changes: 0,
            edits: 0,
            idle: true,
            any_protected: false,
            log: None,
            fenced: Vec::new(),
            reserving: false,
            any_reserved: false,
        }
    }

    /// Whether every program is only resident or held: none pinned, protected or reserved, no fence.
    pub(crate) fn at_rest(&self) -> bool {
        let open = |r: &Resident| r.pinned || r.protected || r.reserved;
        self.fenced.is_empty() && !self.resident.iter().any(open)
    }

    /// Its contents in a snapshot (`Session::take_snapshot`), a program as `number` numbers its words
    /// and hash. Of a cache [`ProgramCache::at_rest`].
    pub(crate) fn write_to(
        &self,
        w: &mut Writer,
        number: &mut impl FnMut(&Arc<[u32]>, u64) -> usize,
    ) {
        w.u64(self.region.base);
        w.u64(self.region.end);
        w.len(self.free.len());
        for (&at, &len) in &self.free {
            w.u64(at);
            w.u64(len);
        }
        w.all(&self.resident, |w, r| {
            w.len(number(&r.words, r.hash));
            w.u64(r.at);
            w.u64(r.last_use);
            w.u64(r.held.into());
        });
        w.u64(self.clock);
    }

    /// The cache [`ProgramCache::write_to`] wrote, its programs among `programs`, in place of this one:
    /// a later life of it ([`ProgramCache::generation`]), so that no hold and no record of this one's is
    /// taken for its. The caller writes each program it lists ([`ProgramCache::programs`]) to L1 before
    /// anything runs it. `None` for a cache of another region.
    pub(crate) fn read_from(
        &self,
        r: &mut Reader,
        programs: &[(Arc<[u32]>, u64)],
    ) -> Option<ProgramCache> {
        let mut c = ProgramCache::new(self.region);
        if [r.u64()?, r.u64()?] != [self.region.base, self.region.end] {
            return None;
        }
        c.free = r.all(|r| Some((r.u64()?, r.u64()?)))?.into_iter().collect();
        c.resident = r.all(|r| {
            let (words, hash) = programs.get(r.size()?)?.clone();
            let (at, last_use) = (r.u64()?, r.u64()?);
            let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
            (at % ALIGN == 0 && self.region.contains(at, bytes)).then_some(Resident {
                words,
                hash,
                at,
                last_use,
                pinned: false,
                held: r.u32()?,
                protected: false,
                reserved: false,
            })
        })?;
        for (i, p) in c.resident.iter().enumerate() {
            c.by_hash.entry(p.hash).or_default().push(i);
        }
        c.clock = r.u64()?;
        c.stats = self.stats;
        c.clears = self.clears + 1;
        c.changes = self.changes + 1;
        c.edits = self.edits + 1;
        Some(c)
    }

    /// Record every call from now on ([`Event`]), or stop and drop what was recorded. A log
    /// begun on a cache that holds programs starts with them ([`Event::Resident`]).
    pub fn set_log(&mut self, on: bool) {
        self.log = match (on, self.log.take()) {
            (false, _) => None,
            (true, Some(log)) => Some(log),
            (true, None) => {
                let mut by_use: Vec<&Resident> = self.resident.iter().collect();
                by_use.sort_by_key(|r| r.last_use);
                Some(
                    by_use
                        .into_iter()
                        .map(|r| Event::Resident {
                            hash: r.hash,
                            words: r.words.len() as u32,
                            at: r.at,
                            held: r.held,
                            protected: r.protected,
                            pinned: r.pinned,
                        })
                        .collect(),
                )
            }
        };
    }

    /// What was recorded since the last take, emptied (logging stays as it was).
    pub fn take_log(&mut self) -> Vec<Event> {
        self.log.as_mut().map(std::mem::take).unwrap_or_default()
    }

    fn note(&mut self, event: impl FnOnce(&Self) -> Event) {
        if let Some(mut log) = self.log.take() {
            log.push(event(self));
            self.log = Some(log);
        }
    }

    fn hash_at(&self, at: u64) -> u64 {
        self.resident
            .iter()
            .find(|r| r.at == at)
            .map_or(0, |r| r.hash)
    }

    /// Will a program of `words` words be cached rather than bypassed?
    pub fn admits(&self, words: usize) -> bool {
        words > 0 && words as u64 * 4 <= self.region.len() / 2
    }

    /// The region the cache covers.
    pub fn region(&self) -> Region {
        self.region
    }

    /// Place `words`, pinning it until [`ProgramCache::unpin_all`].
    pub fn place(&mut self, words: &[u32]) -> Result<Placed, CacheError> {
        self.place_hashed(&Arc::from(words), hash(words))
    }

    /// [`ProgramCache::place`] of words whose [`hash`] the caller kept: a
    /// hit on the same allocation costs no pass over the words (a role
    /// program is up to eight thousand of them, and every kernel of every
    /// list looks its three up).
    pub fn place_hashed(&mut self, words: &Arc<[u32]>, h: u64) -> Result<Placed, CacheError> {
        self.place_hashed_evicting(words, h, false)
    }

    /// [`ProgramCache::place_hashed`], evicting programs traces hold too when `held_too` (and
    /// nothing else makes room): only where nothing in flight can name one, since a queued
    /// replay does not pin its programs.
    pub fn place_hashed_evicting(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        held_too: bool,
    ) -> Result<Placed, CacheError> {
        let r = self.place_inner(words, h, held_too);
        self.note(|_| Event::Place {
            hash: h,
            words: words.len() as u32,
            held_too,
            result: Outcome::of(&r),
        });
        r
    }

    fn place_inner(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        held_too: bool,
    ) -> Result<Placed, CacheError> {
        self.edits += 1;
        self.idle = false;
        if !self.admits(words.len()) {
            self.stats.bypassed += 1;
            return Ok(Placed::Bypass);
        }
        self.clock += 1;
        if let Some(&i) = self.by_hash.get(&h).and_then(|v| {
            v.iter().find(|&&i| {
                let r = &self.resident[i].words;
                Arc::ptr_eq(r, words) || **r == **words
            })
        }) {
            let r = &mut self.resident[i];
            r.last_use = self.clock;
            r.pinned = true;
            r.reserved |= self.reserving;
            self.stats.hits += 1;
            return Ok(Placed::Hit(r.at));
        }
        let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
        let at = self.free_run(bytes, held_too)?;
        self.carve(at, bytes);
        self.resident.push(Resident {
            words: words.clone(),
            hash: h,
            at,
            last_use: self.clock,
            pinned: true,
            held: 0,
            protected: false,
            reserved: self.reserving,
        });
        self.by_hash
            .entry(h)
            .or_default()
            .push(self.resident.len() - 1);
        self.stats.misses += 1;
        self.stats.bytes_uploaded += words.len() as u64 * 4;
        Ok(Placed::Upload(at))
    }

    /// The lowest free run of `bytes`, after evicting the least recently used programs
    /// nothing in flight names and the capture in progress does not hold (those no trace holds
    /// first) until one fits.
    fn free_run(&mut self, bytes: u64, held_too: bool) -> Result<u64, CacheError> {
        if let Some((&at, _)) = self.free.iter().find(|(_, &len)| len >= bytes) {
            return Ok(at);
        }
        // Fast path for a single eviction: no allocation, and only the newly coalesced free run
        // can reach `bytes` (every other free run was checked `< bytes` above).
        let first = self
            .resident
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too))
            .min_by_key(|(_, r)| (r.held > 0, r.last_use))
            .map(|(i, _)| i)
            .ok_or(CacheError::Full { bytes })?;
        let (start, len) = self.evict(first);
        if len >= bytes {
            return Ok(start);
        }
        // Multiple evictions needed: sort all remaining evictable residents once in exact
        // `(held > 0, last_use)` order when keys are distinct (the normal case, since `clock`
        // increments on every placement/hit/restore), tracking `swap_remove` moves in O(1).
        let mut order: Vec<(bool, u64, usize)> = self
            .resident
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too))
            .map(|(i, r)| (r.held > 0, r.last_use, i))
            .collect();
        order.sort_unstable_by_key(|&(held, last_use, i)| (held, last_use, i));
        let has_ties = order
            .windows(2)
            .any(|w| (w[0].0, w[0].1) == (w[1].0, w[1].1));
        if !has_ties {
            let n = self.resident.len();
            let mut loc: Vec<usize> = (0..n).collect();
            let mut id_at: Vec<usize> = (0..n).collect();
            for (_, _, orig_id) in order {
                let idx = loc[orig_id];
                let last = self.resident.len() - 1;
                let (start, len) = self.evict(idx);
                if idx != last {
                    let moved_id = id_at[last];
                    id_at[idx] = moved_id;
                    loc[moved_id] = idx;
                }
                if len >= bytes {
                    return Ok(start);
                }
            }
            return Err(CacheError::Full { bytes });
        }
        // Fallback when duplicate `(held > 0, last_use)` keys exist: preserve exact
        // `swap_remove`-order tie-breaking while still skipping full `self.free` scans.
        loop {
            let victim = self
                .resident
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too)
                })
                .min_by_key(|(_, r)| (r.held > 0, r.last_use))
                .map(|(i, _)| i)
                .ok_or(CacheError::Full { bytes })?;
            let (start, len) = self.evict(victim);
            if len >= bytes {
                return Ok(start);
            }
        }
    }

    /// Evict every resident across `[at, at + bytes)`.
    fn evict_across(&mut self, at: u64, bytes: u64) {
        let across = |r: &Resident| {
            let len = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
            r.at < at + bytes && at < r.at + len
        };
        // Highest index first: each eviction moves the last resident into its index, which is
        // then never one still to evict.
        let mut evicted: Vec<usize> = (0..self.resident.len())
            .filter(|&i| across(&self.resident[i]))
            .collect();
        evicted.sort_unstable_by(|a, b| b.cmp(a));
        for i in evicted {
            self.evict(i);
        }
    }

    /// Take `[at, at + bytes)` out of the free range that holds it.
    fn carve(&mut self, at: u64, bytes: u64) {
        let (&start, &len) = self
            .free
            .range(..=at)
            .next_back()
            .filter(|(&s, &l)| s + l >= at + bytes)
            .expect("the bytes are free");
        self.free.remove(&start);
        if at > start {
            self.free.insert(start, at - start);
        }
        if start + len > at + bytes {
            self.free.insert(at + bytes, start + len - at - bytes);
        }
    }

    /// Evict resident `i`. The last resident takes its index, and the hash index is mended for
    /// both, rather than rebuilt (a restore evicts many; a rebuild a time cost a 120-unit
    /// generation tens of milliseconds, `docs/plans/roadmap.md` item 1a). Returns the coalesced
    /// free range `(start, len)` containing the evicted program.
    fn evict(&mut self, i: usize) -> (u64, u64) {
        self.edits += 1;
        let last = self.resident.len() - 1;
        let r = self.resident.swap_remove(i);
        if let Some(v) = self.by_hash.get_mut(&r.hash) {
            v.retain(|&j| j != i);
            if v.is_empty() {
                self.by_hash.remove(&r.hash);
            }
        }
        if i != last {
            let moved = self.resident[i].hash;
            for j in self.by_hash.get_mut(&moved).into_iter().flatten() {
                if *j == last {
                    *j = i;
                }
            }
        }
        let bytes = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
        let coalesced = release(&mut self.free, r.at, bytes);
        self.stats.evictions += 1;
        if r.held > 0 {
            self.stats.held_evictions += 1;
            self.stats.held_evicted_bytes += bytes;
        }
        self.changes += 1;
        coalesced
    }

    /// A trace names the program at `at`: it stays resident, whatever is
    /// placed after it, until [`ProgramCache::release`]. Returns whether one
    /// is there.
    pub fn hold(&mut self, at: u64) -> bool {
        self.edits += 1;
        self.note(|c| Event::Hold {
            hash: c.hash_at(at),
            at,
        });
        match self.resident.iter_mut().find(|r| r.at == at) {
            Some(r) => {
                r.held += 1;
                true
            }
            None => false,
        }
    }

    /// Which life of the cache a hold is taken in: [`ProgramCache::clear`]
    /// starts the next, and a hold from an earlier one is gone with it.
    pub fn generation(&self) -> u64 {
        self.clears
    }

    /// [`ProgramCache::release`] for a hold taken in `generation`: nothing if
    /// the cache was cleared since, when `at` may hold another trace's program.
    pub fn release_held(&mut self, generation: u64, at: u64) {
        if generation == self.clears {
            self.release(at);
        }
    }

    /// One trace no longer names the program at `at`.
    pub fn release(&mut self, at: u64) {
        self.edits += 1;
        self.note(|c| Event::Release {
            hash: c.hash_at(at),
            at,
        });
        if let Some(r) = self.resident.iter_mut().find(|r| r.at == at) {
            r.held = r.held.saturating_sub(1);
            self.changes += 1;
        }
    }

    /// The count [`ProgramCache::restore`]s are stamped with: unchanged, every program restored
    /// since is still there and held.
    pub fn changes(&self) -> u64 {
        self.changes
    }

    /// The capture in progress holds the program at `at`: it stays until
    /// [`ProgramCache::unprotect_all`].
    pub fn protect(&mut self, at: u64) {
        self.edits += 1;
        self.any_protected = true;
        self.note(|c| Event::Protect {
            hash: c.hash_at(at),
            at,
        });
        if let Some(r) = self.resident.iter_mut().find(|r| r.at == at) {
            r.protected = true;
        }
    }

    /// The capture ended: its programs are held as any trace's are.
    pub fn unprotect_all(&mut self) {
        self.note(|_| Event::UnprotectAll);
        self.edits += 1;
        self.any_protected = false;
        for r in &mut self.resident {
            r.protected = false;
        }
    }

    /// The words and hash of the program at `at`, if one is resident there.
    pub fn resident_at(&self, at: u64) -> Option<(Arc<[u32]>, u64)> {
        self.resident
            .iter()
            .find(|r| r.at == at)
            .map(|r| (r.words.clone(), r.hash))
    }

    /// Every program resident, the least recently used first: what
    /// `Session::programs_aside` takes out for a measurement and puts back.
    pub fn programs(&self) -> Vec<Kept> {
        let mut all: Vec<&Resident> = self.resident.iter().collect();
        all.sort_by_key(|r| r.last_use);
        all.into_iter()
            .map(|r| Kept {
                at: r.at,
                words: r.words.clone(),
                hash: r.hash,
                held: r.held,
                protected: r.protected,
            })
            .collect()
    }

    /// Evict every program, the ones the capture in progress protects too: the caller has kept
    /// them ([`ProgramCache::programs`]) and waited for whatever could run them.
    pub fn take_out(&mut self) {
        self.unprotect_all();
        self.unpin_all();
        self.clear_unprotected();
    }

    /// Put a program [`ProgramCache::programs`] kept back where it was, as it was held and
    /// protected, unpinned once [`ProgramCache::unpin_all`] says so: [`Placed::Upload`] if the
    /// caller must write it.
    pub fn put_back(&mut self, p: &Kept) -> Result<Placed, CacheError> {
        let placed = self.restore(&p.words, p.hash, p.at, true)?;
        // Restored, it is held once.
        match p.held {
            0 => self.release(p.at),
            n => (1..n).for_each(|_| {
                self.hold(p.at);
            }),
        }
        if p.protected {
            self.protect(p.at);
        }
        Ok(placed)
    }

    /// Put `words` (of [`hash`] `h`) back at `at`, where a trace names it, pinned and held:
    /// [`Placed::Hit`] if it is there, else [`Placed::Upload`] once whatever lay
    /// across its bytes is evicted, the caller to write it before any list runs it.
    /// [`CacheError::Full`] if a pinned or protected program lies across them, or any does and
    /// not `evict` (a queued replay may run it: the caller drains first).
    pub fn restore(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
        evict: bool,
    ) -> Result<Placed, CacheError> {
        let r = self.restore_inner(words, h, at, evict);
        self.note(|_| Event::Restore {
            hash: h,
            words: words.len() as u32,
            at,
            evict,
            result: Outcome::of(&r),
        });
        r
    }

    fn restore_inner(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
        evict: bool,
    ) -> Result<Placed, CacheError> {
        let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
        self.edits += 1;
        self.idle = false;
        self.clock += 1;
        let hit = self.by_hash.get(&h).and_then(|v| {
            v.iter().copied().find(|&i| {
                let r = &self.resident[i];
                r.at == at && (Arc::ptr_eq(&r.words, words) || *r.words == **words)
            })
        });
        if let Some(i) = hit {
            let r = &mut self.resident[i];
            r.last_use = self.clock;
            r.pinned = true;
            r.held = r.held.max(1);
            self.stats.hits += 1;
            return Ok(Placed::Hit(at));
        }
        assert!(
            at % ALIGN == 0 && self.region.contains(at, bytes),
            "a program restored where none could have been placed"
        );
        let across = |r: &Resident| {
            let len = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
            r.at < at + bytes && at < r.at + len
        };
        if self
            .resident
            .iter()
            .any(|r| across(r) && (r.pinned || r.protected || r.reserved || !evict))
            || (!evict && self.fenced_across(at, bytes))
        {
            return Err(CacheError::Full { bytes });
        }
        // Every byte across it is free then, in one coalesced range.
        self.evict_across(at, bytes);
        self.unfence(at, bytes);
        self.carve(at, bytes);
        self.resident.push(Resident {
            words: words.clone(),
            hash: h,
            at,
            last_use: self.clock,
            pinned: true,
            held: 1,
            protected: false,
            reserved: false,
        });
        self.by_hash
            .entry(h)
            .or_default()
            .push(self.resident.len() - 1);
        self.stats.misses += 1;
        self.stats.bytes_uploaded += words.len() as u64 * 4;
        Ok(Placed::Upload(at))
    }

    /// [`ProgramCache::restore`] by a copy queued behind everything in flight -- a B mover's
    /// `READ` before a replay or inside a segmented trace's stream -- which lands only once the
    /// lists queued before it have run: whatever lies across `at` is evicted, pinned or not, and
    /// the bytes so evicted that the program does not cover are fenced until
    /// [`ProgramCache::unpin_all`] (a list queued before the copy may still run from them, so no
    /// placement may give them to a program the host writes now). The program is pinned and held,
    /// as [`ProgramCache::restore`] leaves it. [`CacheError::Full`] only if a program the capture
    /// in progress protects lies across.
    pub fn restore_queued(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
    ) -> Result<Placed, CacheError> {
        let r = self.restore_queued_inner(words, h, at);
        self.note(|_| Event::RestoreQueued {
            hash: h,
            words: words.len() as u32,
            at,
            result: Outcome::of(&r),
        });
        r
    }

    fn restore_queued_inner(
        &mut self,
        words: &Arc<[u32]>,
        h: u64,
        at: u64,
    ) -> Result<Placed, CacheError> {
        let bytes = (words.len() as u64 * 4).next_multiple_of(ALIGN);
        self.edits += 1;
        self.idle = false;
        self.clock += 1;
        let hit = self.by_hash.get(&h).and_then(|v| {
            v.iter().copied().find(|&i| {
                let r = &self.resident[i];
                r.at == at && (Arc::ptr_eq(&r.words, words) || *r.words == **words)
            })
        });
        if let Some(i) = hit {
            let r = &mut self.resident[i];
            r.last_use = self.clock;
            r.pinned = true;
            r.held = r.held.max(1);
            self.stats.hits += 1;
            return Ok(Placed::Hit(at));
        }
        assert!(
            at % ALIGN == 0 && self.region.contains(at, bytes),
            "a program restored where none could have been placed"
        );
        let len_of = |r: &Resident| (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
        let across = |r: &Resident| r.at < at + bytes && at < r.at + len_of(r);
        if self
            .resident
            .iter()
            .any(|r| across(r) && (r.protected || r.reserved))
        {
            return Err(CacheError::Full { bytes });
        }
        let evicted: Vec<(u64, u64)> = self
            .resident
            .iter()
            .filter(|r| across(r))
            .map(|r| (r.at, len_of(r)))
            .collect();
        self.evict_across(at, bytes);
        self.unfence(at, bytes);
        self.carve(at, bytes);
        self.resident.push(Resident {
            words: words.clone(),
            hash: h,
            at,
            last_use: self.clock,
            pinned: true,
            held: 1,
            protected: false,
            reserved: false,
        });
        self.by_hash
            .entry(h)
            .or_default()
            .push(self.resident.len() - 1);
        // What the evicted programs covered beyond this one is free now: fenced.
        for (start, len) in evicted {
            let free: Vec<(u64, u64)> = self
                .free
                .range(..start + len)
                .filter(|(&s, &l)| s + l > start)
                .map(|(&s, &l)| (s.max(start), (s + l).min(start + len)))
                .collect();
            for (lo, hi) in free {
                self.carve(lo, hi - lo);
                self.fenced.push((lo, hi - lo));
            }
        }
        self.stats.misses += 1;
        self.stats.bytes_uploaded += words.len() as u64 * 4;
        Ok(Placed::Upload(at))
    }

    /// Does a fenced byte lie in `[at, at + bytes)`?
    fn fenced_across(&self, at: u64, bytes: u64) -> bool {
        self.fenced
            .iter()
            .any(|&(s, l)| s < at + bytes && at < s + l)
    }

    /// Give the fenced bytes in `[at, at + bytes)` back to the free ranges (a program is about to
    /// be carved over them).
    fn unfence(&mut self, at: u64, bytes: u64) {
        if !self.fenced_across(at, bytes) {
            return;
        }
        let end = at + bytes;
        let mut kept = Vec::with_capacity(self.fenced.len() + 1);
        for (s, l) in std::mem::take(&mut self.fenced) {
            if s >= end || at >= s + l {
                kept.push((s, l));
                continue;
            }
            let (lo, hi) = (s.max(at), (s + l).min(end));
            release(&mut self.free, lo, hi - lo);
            if s < lo {
                kept.push((s, lo - s));
            }
            if hi < s + l {
                kept.push((hi, s + l - hi));
            }
        }
        self.fenced = kept;
    }

    /// The count that says whether anything but the same trace's replay touched the cache.
    pub fn edits(&self) -> u64 {
        self.edits
    }

    /// The cache as it is before a replay's walk, for [`ProgramCache::settle`] after it.
    pub fn before(&self) -> Before {
        Before {
            cache: ProgramCache {
                log: None,
                ..self.clone()
            },
        }
    }

    /// What the walk since `before` did, if a replay that finds the cache as this one leaves it
    /// would do exactly the same: the walk began with nothing in flight, and the programs resident,
    /// their addresses and holds are what they were. `None` otherwise (the trace's first replay
    /// after anything else used the cache), and while logging: a log holds every call.
    pub fn settle(&self, before: &Before) -> Option<Settled> {
        let b = &before.cache;
        let programs = |c: &ProgramCache| {
            let mut v: Vec<_> = c
                .resident
                .iter()
                .map(|r| (r.at, r.hash, r.words.len(), r.held, r.protected, r.reserved))
                .collect();
            v.sort_unstable();
            v
        };
        if !b.idle || b.any_protected || b.any_reserved || self.log.is_some() {
            return None;
        }
        if b.clears != self.clears || programs(b) != programs(self) {
            return None;
        }
        let mut uses: Vec<(u64, Option<u64>)> = self
            .resident
            .iter()
            .map(|r| (r.at, r.last_use.checked_sub(b.clock).filter(|&d| d > 0)))
            .collect();
        uses.sort_unstable_by_key(|&(at, _)| at);
        Some(Settled {
            edits: self.edits,
            holds_at: None,
            uses,
            clock: self.clock - b.clock,
            changes: self.changes - b.changes,
            stats: self.stats.since(b.stats),
            free: self.free.clone(),
            fenced: self.fenced.clone(),
        })
    }

    /// Would [`ProgramCache::replay_settled`] take `s`: nothing touched the cache since the replay
    /// it records, and nothing of it is in flight.
    pub fn is_settled(&self, s: &Settled) -> bool {
        self.idle
            && self.log.is_none()
            && (self.edits == s.edits || s.holds_at == Some(self.fingerprint()))
    }

    /// Note in `s` the contents it holds at ([`Settled::holds_at`]), if this cache is at its
    /// edits: nothing but the same trace's replays touched it since `s` was made.
    pub fn note_settled(&self, s: &mut Settled) {
        if s.holds_at.is_none() && self.edits == s.edits && self.idle && self.log.is_none() {
            s.holds_at = Some(self.fingerprint());
        }
    }

    /// Nothing is pinned or fenced: [`ProgramCache::unpin_all`] would change nothing.
    pub fn idle(&self) -> bool {
        self.idle
    }

    /// Where a walk begins, for [`ProgramCache::transition`] after it. `with`: anything else its
    /// calls read (a restore's leave to evict), kept with the fingerprint.
    pub fn start(&self, with: u64) -> Start {
        Start {
            from: self.key(with),
            clock: self.clock,
            changes: self.changes,
            edits: self.edits,
            stats: self.stats,
        }
    }

    /// What the walk since `start` did, for a walk of the same calls from a cache of the same
    /// fingerprint: `None` while logging (a log holds every call).
    pub fn transition(&self, start: &Start) -> Option<Transition> {
        if self.log.is_some() {
            return None;
        }
        Some(Transition {
            from: start.from,
            start: start.clock,
            end: ProgramCache {
                log: None,
                ..self.clone()
            },
            changes: self.changes - start.changes,
            edits: self.edits - start.edits,
            stats: self.stats.since(start.stats),
        })
    }

    /// Of `transitions`, the one a walk from this cache, of calls that also read `with`, would
    /// take. None while logging.
    pub fn transition_from<'a>(
        &self,
        transitions: impl IntoIterator<Item = &'a Transition>,
        with: u64,
    ) -> Option<usize> {
        let mut transitions = transitions.into_iter().peekable();
        if self.log.is_some() || transitions.peek().is_none() {
            return None;
        }
        let f = self.key(with);
        transitions.position(|t| t.from == f)
    }

    fn key(&self, with: u64) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.fingerprint(), with).hash(&mut h);
        h.finish()
    }

    /// Take `t` as its walk would ([`ProgramCache::transition_from`] first): the cache it left,
    /// with what the walk used last used past this clock in its order, and what it did not as
    /// this cache last used it.
    pub fn transit(&mut self, t: &Transition, with: u64) {
        assert_eq!(self.key(with), t.from, "a transition from another cache");
        let before: HashMap<u64, u64> = self.resident.iter().map(|r| (r.at, r.last_use)).collect();
        let mut end = ProgramCache {
            log: None,
            ..t.end.clone()
        };
        for r in &mut end.resident {
            r.last_use = match r.last_use > t.start {
                true => self.clock + (r.last_use - t.start),
                // Untouched, so resident before at the same fingerprint; a wrong record may name
                // what was not, which the check against the walk tells.
                false => before.get(&r.at).copied().unwrap_or_default(),
            };
        }
        end.clock = self.clock + (t.end.clock - t.start);
        end.changes = self.changes + t.changes;
        end.edits = self.edits + t.edits;
        end.stats = self.stats;
        end.stats.add(t.stats);
        *self = end;
    }

    /// Everything placement reads, hashed: the region, the free ranges and fences, the clears, the
    /// flags, and each resident's address, program, length, holds, pin, protection, reservation
    /// and rank by last use (evictions read only the order of last uses, and
    /// [`ProgramCache::settle`] only uses past its walk's start). Residents by address, so the
    /// order they are listed in does not count. Not the clock, the last uses themselves, the
    /// counts of edits and changes, or the statistics: two caches of one fingerprint place, evict
    /// and restore alike. By rank, a program no replay touches does not age the fingerprint.
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.region.base, self.region.end).hash(&mut h);
        self.free.hash(&mut h);
        let mut fenced = self.fenced.clone();
        fenced.sort_unstable();
        fenced.hash(&mut h);
        (
            self.clears,
            self.idle,
            self.any_protected,
            self.reserving,
            self.any_reserved,
        )
            .hash(&mut h);
        let mut uses: Vec<u64> = self.resident.iter().map(|r| r.last_use).collect();
        uses.sort_unstable();
        uses.dedup();
        let rank = |at: u64| uses.binary_search(&at).unwrap_or_default();
        let mut resident: Vec<_> = self
            .resident
            .iter()
            .map(|r| {
                (
                    r.at,
                    r.hash,
                    r.words.len(),
                    r.held,
                    r.pinned,
                    r.protected,
                    r.reserved,
                    rank(r.last_use),
                )
            })
            .collect();
        resident.sort_unstable();
        resident.hash(&mut h);
        h.finish()
    }

    /// Record a replay of the trace `s` is of, as its walk would ([`ProgramCache::is_settled`]
    /// first): the programs it used pinned and last used in its order, its fences up.
    pub fn replay_settled(&mut self, s: &Settled) {
        assert!(
            self.is_settled(s),
            "a settled replay of a cache since touched"
        );
        for r in &mut self.resident {
            let used = s.uses.binary_search_by_key(&r.at, |&(at, _)| at).ok();
            if let Some(d) = used.and_then(|i| s.uses[i].1) {
                r.last_use = self.clock + d;
                r.pinned = true;
            }
        }
        self.clock += s.clock;
        self.changes += s.changes;
        self.stats.add(s.stats);
        self.free.clone_from(&s.free);
        self.fenced.clone_from(&s.fenced);
        self.idle = false;
    }

    /// How `self` and `other` differ in anything a later call could tell, by name; the order
    /// residents lie in is not.
    pub fn differs(&self, other: &ProgramCache) -> Option<&'static str> {
        let programs = |c: &ProgramCache| {
            let mut v: Vec<_> = c
                .resident
                .iter()
                .map(|r| {
                    let flags = (r.held, r.pinned, r.protected, r.reserved);
                    (r.at, r.hash, r.words.len(), r.last_use, flags)
                })
                .collect();
            v.sort_unstable();
            v
        };
        let fences = |c: &ProgramCache| {
            let mut v = BTreeMap::new();
            c.fenced.iter().for_each(|&(at, len)| {
                release(&mut v, at, len);
            });
            v
        };
        let what = [
            (programs(self) != programs(other), "the resident programs"),
            (self.free != other.free, "the free ranges"),
            (fences(self) != fences(other), "the fenced ranges"),
            (self.clock != other.clock, "the clock"),
            (
                (self.clears, self.changes) != (other.clears, other.changes),
                "the change counts",
            ),
            (self.stats != other.stats, "the counters"),
            (self.idle != other.idle, "whether anything is in flight"),
        ];
        what.into_iter().find(|w| w.0).map(|w| w.1)
    }

    /// Does a program the capture in progress protects lie in `[at, at + bytes)`?
    pub fn protected_across(&self, at: u64, bytes: u64) -> bool {
        if !self.any_protected {
            return false;
        }
        self.resident.iter().any(|r| {
            let len = (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
            r.protected && r.at < at + bytes && at < r.at + len
        })
    }

    /// Bytes fenced ([`ProgramCache::restore_queued`]) until nothing queued runs.
    pub fn fenced_bytes(&self) -> u64 {
        self.fenced.iter().map(|&(_, l)| l).sum()
    }

    /// Nothing in flight names any program any more: the fenced bytes are free again too.
    pub fn unpin_all(&mut self) {
        self.note(|_| Event::UnpinAll);
        self.idle = true;
        for r in &mut self.resident {
            r.pinned = false;
        }
        for (at, len) in std::mem::take(&mut self.fenced) {
            release(&mut self.free, at, len);
        }
    }

    /// From now until `set_reserving(false)`, every program placed or hit is reserved: kept
    /// whatever unpins or clears, until [`ProgramCache::unreserve_all`]. For an op whose units
    /// wait on each other's credits (`Session::place_linked`): all its lists' programs must stay
    /// resident together until every unit's lists are queued.
    pub fn set_reserving(&mut self, on: bool) {
        self.note(|_| Event::Reserving(on));
        self.edits += 1;
        self.reserving = on;
        self.any_reserved |= on;
    }

    /// The op whose programs were reserved is queued: they are pinned or held as any are.
    pub fn unreserve_all(&mut self) {
        if !self.any_reserved {
            return;
        }
        self.note(|_| Event::UnreserveAll);
        self.edits += 1;
        (self.reserving, self.any_reserved) = (false, false);
        for r in &mut self.resident {
            r.reserved = false;
        }
    }

    /// Bytes reserved ([`ProgramCache::set_reserving`]).
    pub fn reserved_bytes(&self) -> u64 {
        self.resident
            .iter()
            .filter(|r| r.reserved)
            .map(|r| (r.words.len() as u64 * 4).next_multiple_of(ALIGN))
            .sum()
    }

    /// Evict everything no trace holds: room made at once, as
    /// [`ProgramCache::clear`] would, but for the programs a trace names.
    pub fn clear_unheld(&mut self) {
        self.note(|_| Event::ClearUnheld);
        while let Some(i) = self
            .resident
            .iter()
            .position(|r| r.held == 0 && !r.reserved)
        {
            self.evict(i);
        }
    }

    /// Evict everything nothing in flight runs and the capture in progress does not protect,
    /// programs traces hold too (a replay restores them, `Session::replay`): what a capture
    /// refused by its own programs scattered between others' ([`Room::largest`]) is taken again
    /// in, so first fit packs its programs from the region's base.
    pub fn clear_unprotected(&mut self) {
        self.note(|_| Event::ClearUnprotected);
        while let Some(i) = self
            .resident
            .iter()
            .position(|r| !r.pinned && !r.protected && !r.reserved)
        {
            self.evict(i);
        }
    }

    /// [`ProgramCache::clear`], over `region` from now on: a gate's smaller cache. Its counters go
    /// on (a trace's holds and restore stamp name the cache's earlier life, so it restores).
    pub fn resize(&mut self, region: Region) {
        self.clear();
        let mut resized = ProgramCache::new(region);
        resized.stats = self.stats;
        (resized.clears, resized.changes) = (self.clears, self.changes);
        resized.edits = self.edits + 1;
        resized.log = self.log.take();
        *self = resized;
    }

    /// Forget everything: the tile was reset, and what is in its L1 is no
    /// longer the host's to vouch for.
    pub fn clear(&mut self) {
        self.note(|_| Event::Clear);
        let (stats, clears, changes) = (self.stats, self.clears + 1, self.changes + 1);
        let edits = self.edits + 1;
        let log = self.log.take();
        *self = ProgramCache::new(self.region);
        self.stats = stats;
        self.clears = clears;
        self.changes = changes;
        self.edits = edits;
        self.log = log;
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Bytes of programs resident.
    pub fn resident_bytes(&self) -> u64 {
        self.resident.iter().map(|r| r.words.len() as u64 * 4).sum()
    }

    /// Bytes of the program at `at`, if one is resident there.
    pub fn program_bytes(&self, at: u64) -> Option<u64> {
        self.resident
            .iter()
            .find(|r| r.at == at)
            .map(|r| r.words.len() as u64 * 4)
    }

    /// Bytes of programs some trace holds: what no placement may evict.
    pub fn held_bytes(&self) -> u64 {
        self.resident
            .iter()
            .filter(|r| r.held > 0)
            .map(|r| r.words.len() as u64 * 4)
            .sum()
    }

    /// What the cache holds, and the room left once everything the capture in progress does not
    /// protect is evicted: those bytes' largest run (placement is first fit with no compaction, so
    /// protected programs scattered over the region can refuse a program that fits the bytes).
    pub fn room(&self) -> Room {
        let size = |r: &Resident| (r.words.len() as u64 * 4).next_multiple_of(ALIGN);
        let held = self.resident.iter().filter(|r| r.held > 0).map(size).sum();
        let mut kept: Vec<(u64, u64)> = self
            .resident
            .iter()
            .filter(|r| r.protected)
            .map(|r| (r.at, size(r)))
            .collect();
        kept.sort_unstable();
        let (mut at, mut largest, mut protected) = (self.region.base.next_multiple_of(ALIGN), 0, 0);
        for &(start, bytes) in &kept {
            largest = largest.max(start.saturating_sub(at));
            protected += bytes;
            at = at.max(start + bytes);
        }
        largest = largest.max(self.region.end.saturating_sub(at));
        let (mut others, mut busy, mut used) = (0, 0, 0);
        for r in &self.resident {
            used += size(r);
            if r.protected {
            } else if r.held > 0 {
                others += size(r);
            } else if r.pinned || r.reserved {
                busy += size(r);
            }
        }
        Room {
            region: self.region.len(),
            held,
            protected,
            largest,
            others,
            busy,
            used,
        }
    }
}

/// [`ProgramCache::room`]: what the programs traces hold leave of a cache.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Room {
    /// The region's bytes.
    pub region: u64,
    /// Bytes held by traces, as placed (aligned): evictable, restored by a replay.
    pub held: u64,
    /// Bytes the capture in progress protects.
    pub protected: u64,
    /// The largest run of bytes no protected program covers.
    pub largest: u64,
    /// Bytes other traces hold that the capture in progress does not: evictable once nothing
    /// queued runs them, a replay of theirs putting them back.
    pub others: u64,
    /// Bytes neither protected nor held that queued lists, or the op being queued, run (pinned
    /// or reserved).
    pub busy: u64,
    /// Bytes every resident program takes, as placed: the rest of the region is free.
    pub used: u64,
}

impl Room {
    /// Who has the region's bytes, for a refusal: the capture's, other traces', in flight, and
    /// free (the rest resident is unheld and evictable).
    pub fn who(&self) -> String {
        format!(
            "of its {} bytes the capture in progress holds {}, other traces {}, queued work {}, \
             {} are free",
            self.region,
            self.protected,
            self.others,
            self.busy,
            self.region.saturating_sub(self.used)
        )
    }
}

fn release(free: &mut BTreeMap<u64, u64>, at: u64, len: u64) -> (u64, u64) {
    let (mut at, mut len) = (at, len);
    if let Some((&p, &plen)) = free.range(..at).next_back() {
        if p + plen == at {
            free.remove(&p);
            at = p;
            len += plen;
        }
    }
    if let Some(&nlen) = free.get(&(at + len)) {
        free.remove(&(at + len));
        len += nlen;
    }
    free.insert(at, len);
    (at, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(bytes: u64) -> Region {
        Region {
            name: "test",
            base: 0x14_1000,
            end: 0x14_1000 + bytes,
        }
    }

    fn prog(tag: u32, words: usize) -> Vec<u32> {
        (0..words as u32).map(|i| tag << 16 | i).collect()
    }

    #[test]
    fn a_second_placement_is_a_hit_at_the_same_address() {
        let mut c = ProgramCache::new(region(0x1000));
        let p = prog(1, 10);
        let Placed::Upload(at) = c.place(&p).unwrap() else {
            panic!()
        };
        c.unpin_all();
        assert_eq!(c.place(&p).unwrap(), Placed::Hit(at));
        // Different words are a different program, even of the same length.
        assert!(matches!(c.place(&prog(2, 10)).unwrap(), Placed::Upload(b) if b != at));
        let s = c.stats();
        assert_eq!((s.hits, s.misses, s.bytes_uploaded), (1, 2, 80));
    }

    #[test]
    fn the_least_recently_used_is_evicted_and_its_bytes_reused() {
        // Room for two 256-byte programs.
        let mut c = ProgramCache::new(region(0x200));
        let (a, b, d) = (prog(1, 64), prog(2, 64), prog(3, 64));
        let Placed::Upload(at_a) = c.place(&a).unwrap() else {
            panic!()
        };
        c.place(&b).unwrap();
        c.unpin_all();
        c.place(&b).unwrap(); // b is now the more recent
        c.unpin_all();
        assert_eq!(c.place(&d).unwrap(), Placed::Upload(at_a), "a was evicted");
        assert_eq!(c.stats().evictions, 1);
        c.unpin_all();
        assert!(
            matches!(c.place(&a).unwrap(), Placed::Upload(_)),
            "a is gone"
        );
    }

    #[test]
    fn a_pinned_program_is_never_evicted() {
        let mut c = ProgramCache::new(region(0x200));
        c.place(&prog(1, 64)).unwrap();
        c.place(&prog(2, 64)).unwrap();
        // Both pinned: a third does not fit, and nothing may make room.
        assert_eq!(c.place(&prog(3, 64)), Err(CacheError::Full { bytes: 256 }));
        c.unpin_all();
        assert!(c.place(&prog(3, 64)).is_ok());
    }

    #[test]
    fn a_program_over_half_the_region_bypasses_the_cache() {
        let mut c = ProgramCache::new(region(0x400));
        assert!(c.admits(128));
        assert!(!c.admits(129));
        assert_eq!(c.place(&prog(1, 129)).unwrap(), Placed::Bypass);
        assert_eq!(c.stats().bypassed, 1);
        assert_eq!(c.resident_bytes(), 0);
    }

    #[test]
    fn freed_space_coalesces_and_clear_forgets_everything() {
        // Three 256-byte programs leave 256 bytes free, at the far end.
        let mut c = ProgramCache::new(region(0x400));
        for t in 0..3 {
            c.place(&prog(t, 64)).unwrap();
        }
        c.unpin_all();
        // A 512-byte program needs the two oldest evicted and merged.
        assert!(matches!(c.place(&prog(9, 128)).unwrap(), Placed::Upload(_)));
        assert_eq!(c.stats().evictions, 2);
        c.clear();
        assert_eq!(c.resident_bytes(), 0);
        assert!(matches!(c.place(&prog(9, 128)).unwrap(), Placed::Upload(_)));
    }

    /// Random placements: nothing resident overlaps, everything is inside the
    /// region and aligned, and a pinned program keeps its address.
    #[test]
    fn random_placements_never_overlap() {
        let mut c = ProgramCache::new(region(0x4000));
        let mut seed = 0x9e37_u64;
        let mut next = |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let mut seen: Vec<(u64, Vec<u32>)> = Vec::new();
        for step in 0..3000 {
            let p = prog(next(40) as u32, 1 + next(600) as usize);
            match c.place(&p) {
                Ok(Placed::Hit(at)) | Ok(Placed::Upload(at)) => {
                    assert!(at % ALIGN == 0 && c.region.contains(at, p.len() as u64 * 4));
                    seen.push((at, p));
                }
                Ok(Placed::Bypass) | Err(CacheError::Full { .. }) => {}
            }
            // Now and then a program put back where it once was, as a replay does.
            if next(3) == 0 && !seen.is_empty() {
                let (at, w) = &seen[next(seen.len() as u64) as usize];
                let _ = c.restore(&Arc::from(&w[..]), hash(w), *at, next(2) == 0);
            }
            // The hash index names every resident once, at its index.
            let mut rebuilt: HashMap<u64, Vec<usize>> = HashMap::new();
            for (i, r) in c.resident.iter().enumerate() {
                rebuilt.entry(r.hash).or_default().push(i);
            }
            let mut index = c.by_hash.clone();
            for v in index.values_mut().chain(rebuilt.values_mut()) {
                v.sort_unstable();
            }
            assert_eq!(index, rebuilt, "step {step}: the hash index");
            let mut spans: Vec<(u64, u64)> = c
                .resident
                .iter()
                .map(|r| (r.at, r.at + r.words.len() as u64 * 4))
                .collect();
            spans.sort_unstable();
            for w in spans.windows(2) {
                assert!(w[0].1 <= w[1].0, "step {step}: {w:?} overlap");
            }
            if next(4) == 0 {
                c.unpin_all();
            }
        }
        assert!(c.stats().hits > 0 && c.stats().evictions > 0);
    }

    #[test]
    fn programs_taken_out_come_back_where_and_as_they_were() {
        let mut c = ProgramCache::new(region(4096));
        for tag in 0..6 {
            let words: Arc<[u32]> = prog(tag, 40 + 8 * tag as usize).into();
            let at = match c.place_hashed(&words, hash(&words)).unwrap() {
                Placed::Upload(at) => at,
                other => panic!("{other:?}"),
            };
            for _ in 0..tag % 3 {
                c.hold(at);
            }
            if tag % 2 == 1 {
                c.protect(at);
            }
        }
        c.unpin_all();
        let before = c.programs();
        let (room, generation) = (c.room(), c.generation());
        let edits = c.edits();
        c.take_out();
        assert_eq!(c.resident_bytes(), 0);
        // Another program in their place, then evicted.
        assert!(matches!(c.place(&prog(99, 200)), Ok(Placed::Upload(_))));
        c.unpin_all();
        c.take_out();
        for p in &before {
            assert_eq!(c.put_back(p), Ok(Placed::Upload(p.at)));
        }
        c.unpin_all();
        assert_eq!(c.programs(), before);
        assert_eq!((c.room(), c.generation()), (room, generation));
        // A replay's kept record names the cache as it was before.
        assert_ne!(c.edits(), edits);
        // Evicted in the order they would have been.
        let kept: Vec<u64> = before
            .iter()
            .filter(|p| p.protected)
            .map(|p| p.at)
            .collect();
        c.clear_unprotected();
        assert_eq!(c.programs().iter().map(|p| p.at).collect::<Vec<_>>(), kept);
    }

    #[test]
    fn clearing_for_room_keeps_held_programs() {
        let mut c = ProgramCache::new(tt_isa::l1::PROGRAM_CACHE);
        let Ok(Placed::Upload(a)) = c.place(&[1, 2, 3]) else {
            panic!("a first program is uploaded")
        };
        let Ok(Placed::Upload(b)) = c.place(&[4, 5, 6]) else {
            panic!("a second program is uploaded")
        };
        assert!(c.hold(a));
        c.unpin_all();
        c.clear_unheld();
        assert!(matches!(c.place(&[1, 2, 3]), Ok(Placed::Hit(at)) if at == a));
        assert!(!c.hold(b), "the unheld program was evicted");
    }

    /// A capture whose programs went in between another trace's is refused a program its bytes
    /// would fit once the other's are evicted: its own are scattered. Taken again after
    /// [`ProgramCache::clear_unprotected`], its programs pack from the base and the program fits;
    /// the other trace's still restore where they name, evicting the new one's.
    #[test]
    fn a_capture_scattered_between_held_programs_fits_once_taken_again_in_a_cleared_cache() {
        let mut c = ProgramCache::new(region(0x1000));
        let held: Vec<Arc<[u32]>> = (0..8).map(|t| prog(t, 64).into()).collect();
        let capture: Vec<Arc<[u32]>> = (8..16).map(|t| prog(t, 64).into()).collect();
        let wide: Arc<[u32]> = prog(99, 256).into();
        let take = |c: &mut ProgramCache, programs: &[Arc<[u32]>]| -> Vec<u64> {
            programs
                .iter()
                .map(|p| match c.place_hashed(p, hash(p)) {
                    Ok(Placed::Upload(at)) => at,
                    other => panic!("{other:?}"),
                })
                .collect()
        };
        // The other trace's programs and the capture's, alternating over the region.
        let mut held_at = Vec::new();
        for (h, p) in held.iter().zip(&capture) {
            held_at.extend(take(&mut c, std::slice::from_ref(h)));
            let at = take(&mut c, std::slice::from_ref(p))[0];
            c.protect(at);
        }
        for &at in &held_at {
            assert!(c.hold(at));
        }
        c.unpin_all();
        assert!(matches!(
            c.place_hashed_evicting(&wide, hash(&wide), true),
            Err(CacheError::Full { .. })
        ));
        let room = c.room();
        assert_eq!((room.protected, room.largest), (2048, 256));
        assert!(room.region - room.protected >= wide.len() as u64 * 4);
        // The refused capture ends; taken again in a cleared cache.
        c.unprotect_all();
        c.unpin_all();
        c.clear_unprotected();
        assert_eq!(c.resident_bytes(), 0, "held programs are evicted too");
        let again = take(&mut c, &capture);
        assert_eq!(
            again,
            (0..8).map(|i| 0x14_1000 + i * 256).collect::<Vec<_>>()
        );
        for &at in &again {
            c.protect(at);
        }
        assert!(matches!(
            c.place_hashed_evicting(&wide, hash(&wide), true),
            Ok(Placed::Upload(_))
        ));
        // The other trace's replay puts its first program back where it names it.
        c.unprotect_all();
        c.unpin_all();
        assert_eq!(
            c.restore(&held[0], hash(&held[0]), held_at[0], true),
            Ok(Placed::Upload(held_at[0]))
        );
    }

    #[test]
    fn a_release_after_a_clear_leaves_the_new_hold_alone() {
        let mut c = ProgramCache::new(tt_isa::l1::PROGRAM_CACHE);
        let Ok(Placed::Upload(old)) = c.place(&[1, 2, 3]) else {
            panic!("a first program is uploaded")
        };
        assert!(c.hold(old));
        let before = c.generation();
        c.clear();
        assert_ne!(c.generation(), before);
        // A later trace's program lands where the first one was.
        let Ok(Placed::Upload(new)) = c.place(&[4, 5, 6]) else {
            panic!("the cleared cache uploads again")
        };
        assert_eq!(new, old);
        assert!(c.hold(new));
        // The first trace is released late: it must not unhold the second.
        c.release_held(before, old);
        c.unpin_all();
        c.clear_unheld();
        assert!(matches!(c.place(&[4, 5, 6]), Ok(Placed::Hit(at)) if at == new));
        c.release_held(c.generation(), new);
        c.clear_unheld();
        assert!(!c.hold(new), "released in its own life, it is evictable");
    }

    #[test]
    fn room_is_what_the_capture_in_progress_protects_and_the_largest_gap_it_leaves() {
        let mut c = ProgramCache::new(region(0x400));
        let Ok(Placed::Upload(a)) = c.place(&prog(1, 64)) else {
            panic!("a is uploaded")
        };
        c.place(&prog(2, 64)).unwrap();
        let Ok(Placed::Upload(b)) = c.place(&prog(3, 64)) else {
            panic!("b is uploaded")
        };
        assert!(c.hold(a) && c.hold(b));
        c.protect(a);
        c.protect(b);
        let room = c.room();
        assert_eq!((room.region, room.held, room.protected), (0x400, 512, 512));
        // Free once the rest goes: the 256 between them and the 256 after.
        assert_eq!(room.largest, 256);
        // Who has the bytes: the middle program is pinned (placed, nothing drained), unheld.
        assert_eq!((room.others, room.busy, room.used), (0, 256, 768));
        assert!(
            room.who().ends_with("queued work 256, 256 are free"),
            "{}",
            room.who()
        );
        c.unprotect_all();
        let room = c.room();
        assert_eq!(room.largest, 0x400, "a held program is evictable");
        assert_eq!(
            (room.protected, room.others),
            (0, 512),
            "held by traces, not the capture"
        );
    }

    #[test]
    fn a_held_program_is_evicted_after_unheld_ones_and_a_protected_one_never() {
        let region = Region {
            name: "test",
            base: 0,
            end: 1024,
        };
        let mut c = ProgramCache::new(region);
        let a = vec![1u32; 96]; // 384 bytes
        let Placed::Upload(at_a) = c.place(&a).unwrap() else {
            panic!()
        };
        assert!(c.hold(at_a));
        c.unpin_all();
        // Two more of the same size do not fit beside `a`: the unheld one goes first.
        let b = vec![2u32; 96];
        assert!(matches!(c.place(&b), Ok(Placed::Upload(_))));
        c.unpin_all();
        let d = vec![3u32; 96];
        assert!(
            matches!(c.place(&d), Ok(Placed::Upload(_))),
            "b is evicted, a is not"
        );
        c.unpin_all();
        assert_eq!(c.place(&a).unwrap(), Placed::Hit(at_a));
        c.unpin_all();
        // Held but not protected, a held program goes when nothing else makes room: `d` held
        // too, a 480-byte program beside the two takes the least recently used of them.
        let Placed::Hit(at_d) = c.place(&d).unwrap() else {
            panic!("d is resident")
        };
        assert!(c.hold(at_d));
        c.unpin_all();
        assert_eq!(c.place(&a).unwrap(), Placed::Hit(at_a));
        c.unpin_all();
        let e = vec![4u32; 120];
        let ae: Arc<[u32]> = e.clone().into();
        assert_eq!(
            c.place(&e),
            Err(CacheError::Full { bytes: 480 }),
            "not while a queued replay may run a held program"
        );
        assert!(matches!(
            c.place_hashed_evicting(&ae, hash(&ae), true),
            Ok(Placed::Upload(_))
        ));
        let holds = |at: u64, p: &[u32]| c.resident_at(at).is_some_and(|(w, _)| *w == *p);
        assert!(!holds(at_d, &d) && holds(at_a, &a), "d goes, a stays");
        // Protected, they stay.
        c.clear();
        let Placed::Upload(at_a) = c.place(&a).unwrap() else {
            panic!()
        };
        let Placed::Upload(at_e) = c.place(&e).unwrap() else {
            panic!()
        };
        for at in [at_a, at_e] {
            c.hold(at);
            c.protect(at);
        }
        c.unpin_all();
        let f: Arc<[u32]> = vec![5u32; 120].into();
        assert_eq!(
            c.place_hashed_evicting(&f, hash(&f), true),
            Err(CacheError::Full { bytes: 480 })
        );
    }

    /// A program restored where a trace named it: there already, a hit; evicted, put back at
    /// its address over what lies there now; refused across a pinned program.
    #[test]
    fn restore_puts_a_program_back_at_its_address() {
        let mut c = ProgramCache::new(region(0x400));
        let a: Arc<[u32]> = prog(1, 64).into();
        let ha = hash(&a);
        let Ok(Placed::Upload(at)) = c.place_hashed(&a, ha) else {
            panic!("a is uploaded")
        };
        c.unpin_all();
        assert_eq!(c.restore(&a, ha, at, true), Ok(Placed::Hit(at)));
        c.unpin_all();
        c.clear();
        // Two others now span `a`'s address.
        c.place(&prog(2, 32)).unwrap();
        c.place(&prog(3, 64)).unwrap();
        assert_eq!(
            c.restore(&a, ha, at, true),
            Err(CacheError::Full { bytes: 256 }),
            "pinned programs lie across it"
        );
        c.unpin_all();
        assert_eq!(c.restore(&a, ha, at, true), Ok(Placed::Upload(at)));
        assert_eq!(c.resident_at(at).map(|(w, _)| w), Some(a.clone()));
        // The rest of the region is still first fit, nothing overlapping.
        c.unpin_all();
        let Ok(Placed::Upload(other)) = c.place(&prog(4, 64)) else {
            panic!("room after it")
        };
        assert!(other >= at + 256 || other + 256 <= at);
    }

    /// A copy queued behind what is in flight (a segmented trace's B-mover copy): it evicts a
    /// pinned program across its address, the evicted bytes it does not cover are fenced -- no
    /// placement takes them and a host restore over them is refused -- until nothing is in
    /// flight, and a program the capture in progress protects refuses it.
    #[test]
    fn a_queued_copy_evicts_what_is_pinned_and_fences_the_rest() {
        let mut c = ProgramCache::new(region(0x400));
        // `a` 512 bytes at the base, pinned (a list in flight runs it); 512 bytes free after it.
        let a: Arc<[u32]> = prog(1, 128).into();
        let Ok(Placed::Upload(base)) = c.place_hashed(&a, hash(&a)) else {
            panic!("a is uploaded")
        };
        let b: Arc<[u32]> = prog(2, 64).into();
        assert_eq!(
            c.restore_queued(&b, hash(&b), base),
            Ok(Placed::Upload(base))
        );
        assert!(c.resident_at(base).is_some_and(|(w, _)| w == b));
        assert_eq!(c.fenced_bytes(), 256, "a's bytes past b's are fenced");
        // A placement now finds only the 512 bytes past `a`: none of the fenced ones.
        let Ok(Placed::Upload(at)) = c.place(&prog(3, 128)) else {
            panic!("room past a")
        };
        assert_eq!(at, base + 512);
        // A host restore into the fence waits (the caller drains); a queued copy may go there.
        let d: Arc<[u32]> = prog(4, 32).into();
        assert_eq!(
            c.restore(&d, hash(&d), base + 256, false),
            Err(CacheError::Full { bytes: 128 })
        );
        assert_eq!(
            c.restore_queued(&d, hash(&d), base + 256),
            Ok(Placed::Upload(base + 256))
        );
        assert_eq!(c.fenced_bytes(), 128);
        // Nothing in flight: the fence is free again, and first fit finds it.
        c.unpin_all();
        assert_eq!(c.fenced_bytes(), 0);
        let Ok(Placed::Upload(at)) = c.place(&prog(5, 32)) else {
            panic!("the fence is free")
        };
        assert_eq!(at, base + 384);
        // Protected: refused.
        c.protect(base);
        let e: Arc<[u32]> = prog(6, 16).into();
        assert_eq!(
            c.restore_queued(&e, hash(&e), base),
            Err(CacheError::Full { bytes: 64 })
        );
        // Every resident and fenced byte apart, inside the region.
        let mut spans: Vec<(u64, u64)> = c
            .resident
            .iter()
            .map(|r| (r.at, (r.words.len() as u64 * 4).next_multiple_of(ALIGN)))
            .chain(c.fenced.iter().copied())
            .chain(c.free.iter().map(|(&s, &l)| (s, l)))
            .collect();
        spans.sort_unstable();
        let mut end = c.region.base;
        for (s, l) in spans {
            assert_eq!(s, end, "a gap or an overlap at {s:#x}");
            end = s + l;
        }
        assert_eq!(end, c.region.end);
    }

    /// A 4 KiB cache whose even 256-byte slots another trace holds and whose odd ones are free,
    /// then a capture of eight 256-byte programs, each protected as it lands.
    fn fragmented_capture(log: bool) -> ProgramCache {
        let mut c = ProgramCache::new(region(0x1000));
        c.set_log(log);
        let mut slots = Vec::new();
        for t in 0..16 {
            let Ok(Placed::Upload(at)) = c.place(&prog(t, 64)) else {
                panic!("the cache fills in order")
            };
            slots.push(at);
        }
        for &at in slots.iter().step_by(2) {
            c.hold(at);
        }
        c.unpin_all();
        c.clear_unheld();
        for t in 100..108 {
            let w: Arc<[u32]> = prog(t, 64).into();
            let at = match c.place_hashed_evicting(&w, hash(&w), true) {
                Ok(Placed::Upload(at)) => at,
                other => panic!("placed: {other:?}"),
            };
            c.hold(at);
            c.protect(at);
        }
        c
    }

    /// First fit puts a capture in the gaps held programs leave: nothing larger than one slot is
    /// left beside it, and no held program is evicted. (Packing it instead, at the cost of the
    /// held programs under it, lost on the card: `docs/learnings/failed-approaches.md`.)
    #[test]
    fn first_fit_places_a_capture_in_the_gaps_held_programs_leave() {
        let c = fragmented_capture(false);
        assert_eq!(c.room().largest, 256);
        assert_eq!(c.stats().held_evictions, 0);
    }

    /// A log begun on a cache that already holds programs starts with them, least recently used
    /// first (the order eviction takes them in), each with its holds.
    #[test]
    fn a_log_begun_mid_life_starts_with_the_residents() {
        let mut c = fragmented_capture(false);
        c.unprotect_all();
        c.unpin_all();
        // Recency against address order: the highest-addressed programs used longest ago.
        let order: Vec<u32> = (0..16).step_by(2).rev().chain((100..108).rev()).collect();
        for &t in &order {
            let w: Arc<[u32]> = prog(t, 64).into();
            assert!(matches!(c.place_hashed(&w, hash(&w)), Ok(Placed::Hit(_))));
        }
        c.unpin_all();
        c.set_log(true);
        let residents: Vec<_> = c
            .take_log()
            .into_iter()
            .map(|e| match e {
                Event::Resident {
                    hash,
                    held,
                    protected,
                    pinned,
                    ..
                } => (hash, held, protected, pinned),
                other => panic!("only residents: {other:?}"),
            })
            .collect();
        let want: Vec<_> = order
            .iter()
            .map(|&t| (hash(&prog(t, 64)), 1, false, false))
            .collect();
        assert_eq!(residents, want);
    }

    #[test]
    fn a_log_reads_back() {
        let mut c = fragmented_capture(true);
        c.unprotect_all();
        let w: Arc<[u32]> = prog(0, 64).into();
        let at = c.resident_at(0x14_1000).map(|_| 0x14_1000).unwrap();
        assert_eq!(c.restore(&w, hash(&w), at, true), Ok(Placed::Hit(at)));
        let log = c.take_log();
        assert!(c.take_log().is_empty(), "taken");
        for e in &log {
            assert_eq!(Event::parse(&e.line()).as_ref(), Some(e), "{}", e.line());
        }
        assert_eq!(Event::parse("bogus\t1"), None);
    }

    /// A linked op's programs, reserved while its lists are queued (`Session::place_linked`):
    /// whatever unpins or clears the cache, no placement, restore or clear evicts them, so a
    /// later list of the op is refused while nothing of it is queued, never after. Unreserved,
    /// they are evictable as any.
    #[test]
    fn reserved_programs_stay_until_unreserved() {
        // Four 256-byte programs fill a 1 KiB cache; the third alone is not reserved.
        let mut c = ProgramCache::new(region(0x400));
        let (a, b, f, g) = (prog(1, 64), prog(2, 64), prog(3, 64), prog(4, 64));
        c.set_reserving(true);
        let Placed::Upload(at_a) = c.place(&a).unwrap() else {
            panic!("a placed")
        };
        let Placed::Upload(at_b) = c.place(&b).unwrap() else {
            panic!("b placed")
        };
        c.set_reserving(false);
        let Placed::Upload(at_f) = c.place(&f).unwrap() else {
            panic!("f placed")
        };
        c.set_reserving(true);
        let Placed::Upload(at_g) = c.place(&g).unwrap() else {
            panic!("g placed")
        };
        c.set_reserving(false);
        assert_eq!(c.reserved_bytes(), 3 * 256);
        // What a queueing's drains and a full placement's retry do.
        c.unpin_all();
        c.clear_unheld();
        c.clear_unprotected();
        for at in [at_a, at_b, at_g] {
            assert!(c.resident_at(at).is_some(), "reserved at {at:#x} evicted");
        }
        assert!(
            c.resident_at(at_f).is_none(),
            "the unreserved one is evictable"
        );
        // A 512-byte program fits only over a reserved one: refused, even evicting held ones.
        let e: Arc<[u32]> = prog(5, 128).into();
        assert!(matches!(
            c.place_hashed_evicting(&e, hash(&e), true),
            Err(CacheError::Full { .. })
        ));
        // Nor can a trace's restore, or a queued copy, put a program over one.
        let r: Arc<[u32]> = prog(6, 64).into();
        assert!(matches!(
            c.restore(&r, hash(&r), at_b, true),
            Err(CacheError::Full { .. })
        ));
        assert!(matches!(
            c.restore_queued(&r, hash(&r), at_g),
            Err(CacheError::Full { .. })
        ));
        // Once the op is queued, they go as any unpinned program does.
        c.unreserve_all();
        assert_eq!(c.reserved_bytes(), 0);
        assert!(matches!(
            c.place_hashed_evicting(&e, hash(&e), true),
            Ok(Placed::Upload(_))
        ));
    }

    /// Unreserving where nothing was reserved logs and changes nothing: every op calls it.
    #[test]
    fn unreserving_nothing_is_free() {
        let mut c = ProgramCache::new(region(0x400));
        c.set_log(true);
        c.unreserve_all();
        assert!(c.take_log().is_empty());
    }

    /// A segmented trace: its first programs, each clear of the others, then copies over them and
    /// each other, at addresses of their own.
    type Traced = (Vec<(u64, Arc<[u32]>, u64)>, Vec<(u64, Arc<[u32]>, u64)>);

    fn random_trace(r: &mut impl FnMut(u64) -> u64, base: u64, bytes: u64, tag: u32) -> Traced {
        let made = |tag: u32, at: u64, len: u64| {
            let words: Arc<[u32]> = prog(tag, len as usize / 4).into();
            let h = hash(&words);
            (base + at, words, h)
        };
        let (mut first, mut at, mut n) = (Vec::new(), 0, tag);
        loop {
            at += 16 * r(4);
            let len = 16 * (1 + r(8));
            if at + len > bytes {
                break;
            }
            n += 1;
            first.push(made(n, at, len));
            at += len;
        }
        let mut copies: Vec<(u64, Arc<[u32]>, u64)> = Vec::new();
        for _ in 0..3 + r(20) {
            // Some copied twice: the stream copies back what it copied over.
            if !copies.is_empty() && r(3) == 0 {
                copies.push(copies[r(copies.len() as u64) as usize].clone());
                continue;
            }
            let len = 16 * (1 + r(8));
            n += 1;
            copies.push(made(n, 16 * r((bytes - len) / 16 + 1), len));
        }
        (first, copies)
    }

    fn walk(c: &mut ProgramCache, t: &Traced) {
        for (at, words, h) in t.0.iter().chain(&t.1) {
            c.restore_queued(words, *h, *at).unwrap();
        }
    }

    /// The kept record of a trace's replay against its walk, over random traces, replays in a row
    /// and everything else a cache is asked between them.
    #[test]
    fn a_settled_replay_records_what_its_walk_does() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut r = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        let (mut kept, mut again, mut by_contents) = (0, 0, 0);
        for round in 0..300u32 {
            let bytes = 16 * (32 + r(64));
            let mut c = ProgramCache::new(region(bytes));
            let traces = [1, 2]
                .map(|k| random_trace(&mut r, c.region().base, bytes, round % 7 * 64 + k * 1000));
            let mut settled: [Option<Settled>; 2] = [None, None];
            let mut walked: [Option<u64>; 2] = [None, None];
            for step in 0..40 {
                let k = (r(8) == 0) as usize;
                if settled[k].as_ref().is_some_and(|s| c.is_settled(s)) {
                    let s = settled[k].as_mut().unwrap();
                    c.note_settled(s);
                    by_contents += u32::from(c.edits() != s.edits);
                    let s = &*s;
                    let mut by_walk = c.clone();
                    walk(&mut by_walk, &traces[k]);
                    c.replay_settled(s);
                    assert_eq!(by_walk.differs(&c), None, "round {round}, step {step}");
                    assert!(s.host_bytes() <= bytes * 4, "bounded by the region");
                    kept += 1;
                } else {
                    let before = (walked[k] == Some(c.edits())).then(|| c.before());
                    again += before.is_some() as u32;
                    walk(&mut c, &traces[k]);
                    walked[k] = Some(c.edits());
                    settled[k] = before.and_then(|b| c.settle(&b));
                }
                // In flight, nothing may be settled: the next replay's fences add to these.
                assert!(settled.iter().flatten().all(|s| !c.is_settled(s)));
                if r(12) != 0 {
                    c.unpin_all();
                }
                let (edits, programs, op) = (c.edits(), c.resident.len(), r(14));
                match op {
                    0 => drop(c.place(&prog(50_000 + r(40) as u32, 4 * (1 + r(8) as usize)))),
                    1 => c.clear(),
                    2 => c.clear_unheld(),
                    3 => {
                        c.unpin_all();
                        c.clear_unprotected();
                    }
                    4 => {
                        let at = c.resident.first().map_or(0, |p| p.at);
                        c.hold(at);
                        c.release(at);
                    }
                    5 => {
                        let at = c.resident.first().map_or(0, |p| p.at);
                        c.protect(at);
                        assert!(settled.iter().flatten().all(|s| !c.is_settled(s)));
                        c.unprotect_all();
                    }
                    _ => continue,
                }
                // Clearing what nothing holds may find nothing: the cache is untouched then.
                assert_eq!(
                    edits != c.edits(),
                    !(2..=3).contains(&op) || programs != c.resident.len()
                );
                // A cache that was touched is walked again, unless its contents are back as a record
                // holds at (kept then, and checked against the walk above).
                assert!(
                    edits == c.edits()
                        || settled
                            .iter()
                            .flatten()
                            .all(|s| !c.is_settled(s) || s.holds_at == Some(c.fingerprint())),
                    "a cache that was touched is walked again"
                );
            }
        }
        assert!(kept > 1000 && again > 300, "{kept} kept, {again} recorded");
        eprintln!("{by_contents} of {kept} kept by their contents");
    }

    /// A cache's fingerprint is its contents, not how it got there: two caches that hold the same
    /// programs at the same addresses, with the same holds and the same ages, by different calls
    /// and in a different order, are equal; any one thing placement reads, changed, is not.
    #[test]
    fn a_fingerprint_is_the_contents_not_the_path() {
        let base = region(0x200).base;
        let p = |tag| -> (Arc<[u32]>, u64) {
            let w: Arc<[u32]> = prog(tag, 16).into();
            let h = hash(&w);
            (w, h)
        };
        let ((a, ha), (b, hb), (x, hx)) = (p(1), p(2), p(3));
        // `a` then `b`.
        let mut one = ProgramCache::new(region(0x200));
        one.restore(&a, ha, base, true).unwrap();
        one.restore(&b, hb, base + 0x40, true).unwrap();
        one.unpin_all();
        // `b`, `x` (later evicted by a clear of what nothing holds), `a`, a hold taken and given
        // back, then `b` used again: `a` and `b` are as old as in `one`, listed the other way.
        let mut two = ProgramCache::new(region(0x200));
        two.restore(&b, hb, base + 0x40, true).unwrap();
        two.unpin_all();
        two.restore(&x, hx, base + 0x80, true).unwrap();
        two.unpin_all();
        assert!(two.hold(base + 0x40));
        // A restore holds what it puts back: `x` given up twice, it is evicted.
        assert!(two.hold(base + 0x80));
        two.release(base + 0x80);
        two.release(base + 0x80);
        two.clear_unheld();
        two.release(base + 0x40);
        two.restore(&a, ha, base, true).unwrap();
        two.restore(&b, hb, base + 0x40, true).unwrap();
        two.unpin_all();
        assert_ne!(one.edits(), two.edits(), "different paths");
        let contents = |c: &ProgramCache| {
            let mut v: Vec<_> = c
                .resident
                .iter()
                .map(|r| (r.at, r.hash, r.held, c.clock - r.last_use))
                .collect();
            v.sort_unstable();
            (v, c.free.clone(), c.fenced.clone())
        };
        assert_eq!(contents(&one), contents(&two), "the same contents and ages");
        assert_ne!(
            one.resident.iter().map(|r| r.at).collect::<Vec<_>>(),
            two.resident.iter().map(|r| r.at).collect::<Vec<_>>(),
            "listed in another order"
        );
        assert_eq!(one.fingerprint(), two.fingerprint());
        // The control: each thing placement reads, changed alone.
        type Change = fn(&mut ProgramCache);
        let changes: [(&str, Change); 16] = [
            ("region", |c| c.region.end += 16),
            ("free", |c| {
                c.free.insert(c.region.end, 16);
            }),
            ("fenced", |c| c.fenced.push((c.region.base, 16))),
            ("clears", |c| c.clears += 1),
            ("idle", |c| c.idle = !c.idle),
            ("any_protected", |c| c.any_protected = !c.any_protected),
            ("reserving", |c| c.reserving = !c.reserving),
            ("any_reserved", |c| c.any_reserved = !c.any_reserved),
            ("at", |c| c.resident[0].at += 16),
            ("hash", |c| c.resident[0].hash ^= 1),
            ("length", |c| c.resident[0].words = prog(9, 8).into()),
            ("held", |c| c.resident[0].held += 1),
            ("pinned", |c| c.resident[0].pinned = !c.resident[0].pinned),
            ("protected", |c| {
                c.resident[0].protected = !c.resident[0].protected
            }),
            ("reserved", |c| {
                c.resident[0].reserved = !c.resident[0].reserved
            }),
            ("order of last uses", |c| {
                let (x, y) = (c.resident[0].last_use, c.resident[1].last_use);
                c.resident[0].last_use = y;
                c.resident[1].last_use = x;
            }),
        ];
        for (what, change) in changes {
            let mut c = one.clone();
            change(&mut c);
            assert_ne!(c.fingerprint(), one.fingerprint(), "{what}");
        }
        // And what it leaves out on purpose: the clock and last uses moved alike, a program
        // aging while it keeps its rank, the statistics.
        let mut c = one.clone();
        c.clock += 5;
        for r in &mut c.resident {
            r.last_use += 5;
        }
        let oldest = c.resident.iter_mut().min_by_key(|r| r.last_use).unwrap();
        oldest.last_use -= 1;
        c.stats.hits += 3;
        c.changes += 1;
        assert_eq!(c.fingerprint(), one.fingerprint());
    }

    /// A trace's record holds where another trace's walk and its own first walk after it leave the
    /// cache as the record found it: the replay is kept, and is what the walk does. Control: with
    /// the other trace's program still resident, it is walked.
    #[test]
    fn a_record_holds_where_the_contents_come_back() {
        let mut c = ProgramCache::new(region(0x100));
        let base = c.region().base;
        let p = |tag, at, words| {
            let w: Arc<[u32]> = prog(tag, words).into();
            (base + at, w.clone(), hash(&w))
        };
        let t: Traced = (vec![p(1, 0, 16), p(2, 0x40, 16)], Vec::new());
        // The other trace lies over `t`'s second program.
        let u: Traced = (vec![p(3, 0x40, 16)], Vec::new());
        walk(&mut c, &t);
        c.unpin_all();
        let before = c.before();
        walk(&mut c, &t);
        let mut s = c.settle(&before).expect("the same programs again");
        c.unpin_all();
        assert!(c.is_settled(&s));
        c.note_settled(&mut s);
        c.replay_settled(&s);
        c.unpin_all();
        // The other trace, then `t` walked once: its programs are back where they were.
        walk(&mut c, &u);
        c.unpin_all();
        assert!(!c.is_settled(&s), "the other trace's program is resident");
        walk(&mut c, &t);
        c.unpin_all();
        assert_ne!(c.edits(), s.edits);
        assert!(c.is_settled(&s), "kept by its contents");
        let mut by_walk = c.clone();
        walk(&mut by_walk, &t);
        let mut kept = c.clone();
        kept.replay_settled(&s);
        assert_eq!(by_walk.differs(&kept), None);
        // A record never noted at its own edits holds only there.
        let mut fresh = s.clone();
        fresh.holds_at = None;
        assert!(!c.is_settled(&fresh));
    }

    /// A walk's uploads, by index into its trace's programs (the copies a session would queue).
    fn walk_uploads(c: &mut ProgramCache, t: &Traced) -> Vec<usize> {
        (t.0.iter().chain(&t.1).enumerate())
            .filter(|(_, (at, words, h))| {
                matches!(c.restore_queued(words, *h, *at), Ok(Placed::Upload(_)))
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Three traces taking turns in one cache, each walk from a cache it has not left recorded as
    /// a transition, and each later walk from a cache of a recorded fingerprint taken from it
    /// instead: the cache and the copies are the walk's, whatever other calls came between.
    /// Control: the same with the last use forgotten is told from the walk.
    #[test]
    fn a_transition_does_what_its_walk_does() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut r = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) % n
        };
        let (mut moved, mut recorded, mut caught) = (0, 0, 0);
        for round in 0..200u32 {
            let bytes = 16 * (32 + r(64));
            let mut c = ProgramCache::new(region(bytes));
            let traces = [1, 2, 3]
                .map(|k| random_trace(&mut r, c.region().base, bytes, round % 7 * 64 + k * 1000));
            let mut kept: [Vec<(Transition, Vec<usize>)>; 3] = Default::default();
            for step in 0..60 {
                // Mostly in a fixed turn, as a server alternates prefill and decode.
                let k = match r(6) {
                    0 => r(3) as usize,
                    _ => step % 3,
                };
                match c.transition_from(kept[k].iter().map(|(t, _)| t), 0) {
                    Some(i) => {
                        let mut by_walk = c.clone();
                        let uploads = walk_uploads(&mut by_walk, &traces[k]);
                        let (t, recorded_uploads) = &kept[k][i];
                        assert_eq!(&uploads, recorded_uploads, "round {round}, step {step}");
                        let mut wrong = c.clone();
                        let mut w = t.clone();
                        w.probe_wrong();
                        wrong.transit(&w, 0);
                        caught += u32::from(by_walk.differs(&wrong).is_some());
                        c.transit(t, 0);
                        assert_eq!(by_walk.differs(&c), None, "round {round}, step {step}");
                        assert_eq!(by_walk.fingerprint(), c.fingerprint());
                        moved += 1;
                    }
                    None => {
                        let start = c.start(0);
                        let uploads = walk_uploads(&mut c, &traces[k]);
                        let t = c.transition(&start).expect("not logging");
                        if kept[k].len() == 4 {
                            kept[k].remove(0);
                        }
                        kept[k].push((t, uploads));
                        recorded += 1;
                    }
                }
                if r(10) != 0 {
                    c.unpin_all();
                }
                match r(16) {
                    0 => drop(c.place(&prog(50_000 + r(40) as u32, 4 * (1 + r(8) as usize)))),
                    1 => c.clear_unheld(),
                    2 => {
                        let at = c.resident.first().map_or(0, |p| p.at);
                        c.hold(at);
                    }
                    _ => {}
                }
            }
        }
        assert!(
            moved > 2000 && recorded > 500,
            "{moved} moved, {recorded} recorded"
        );
        // Every wrong record whose last use mattered is told; one that used nothing is not wrong.
        assert!(
            caught * 10 > moved * 9,
            "{caught} of {moved} wrong transitions told"
        );
    }

    /// A start's key reads what else the walk reads: the same cache with another leave to evict is
    /// another start.
    #[test]
    fn a_transition_is_keyed_by_what_else_its_walk_reads() {
        let mut c = ProgramCache::new(region(0x100));
        let at = c.region().base;
        let w: Arc<[u32]> = prog(1, 16).into();
        let start = c.start(2);
        c.restore(&w, hash(&w), at, true).unwrap();
        let t = c.transition(&start).unwrap();
        let fresh = ProgramCache::new(region(0x100));
        assert_eq!(fresh.transition_from([&t], 2), Some(0));
        assert_eq!(fresh.transition_from([&t], 1), None);
        assert_eq!(c.transition_from([&t], 2), None, "another cache");
    }

    /// The check's control: a record with one use forgotten and no fences is told from the walk.
    #[test]
    fn a_wrong_settled_record_differs_from_the_walk() {
        let mut c = ProgramCache::new(region(0x100));
        let base = c.region().base;
        let p = |tag, at, words| {
            let w: Arc<[u32]> = prog(tag, words).into();
            (base + at, w.clone(), hash(&w))
        };
        // The second program lies over half of the first: the other half is fenced.
        let t: Traced = (vec![p(1, 0, 32)], vec![p(2, 0x40, 16)]);
        walk(&mut c, &t);
        c.unpin_all();
        let before = c.before();
        walk(&mut c, &t);
        let mut s = c.settle(&before).expect("the same programs again");
        c.unpin_all();
        let mut by_walk = c.clone();
        walk(&mut by_walk, &t);
        let mut right = c.clone();
        right.replay_settled(&s);
        assert_eq!(by_walk.differs(&right), None);
        s.probe_wrong();
        c.replay_settled(&s);
        assert_eq!(by_walk.differs(&c), Some("the resident programs"));
    }

    #[test]
    fn free_run_matches_reference_across_multi_evictions_and_ties() {
        fn free_run_ref(
            c: &mut ProgramCache,
            bytes: u64,
            held_too: bool,
        ) -> Result<u64, CacheError> {
            loop {
                if let Some((&at, _)) = c.free.iter().find(|(_, &len)| len >= bytes) {
                    return Ok(at);
                }
                let victim = c
                    .resident
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| {
                        !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too)
                    })
                    .min_by_key(|(_, r)| (r.held > 0, r.last_use))
                    .map(|(i, _)| i)
                    .ok_or(CacheError::Full { bytes })?;
                c.evict(victim);
            }
        }

        let mut x = 0x517c_c1b7_2722_0a95u64;
        let mut next = |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for case in 0..40 {
            let mut a = ProgramCache::new(region(4096));
            let mut k = 0u32;
            while a.free.values().copied().max().unwrap_or(0) >= 64 {
                let words = 4 + (next(20) as usize) * 4; // 16..320 bytes
                let w: Arc<[u32]> = (0..words as u32).map(|i| k << 16 | i).collect();
                let h = hash(&w);
                if let Ok(Placed::Upload(at)) = a.place_hashed(&w, h) {
                    a.unpin_all();
                    if next(4) == 0 {
                        a.hold(at);
                    }
                    if next(9) == 0 {
                        a.protect(at);
                    }
                    k += 1;
                } else {
                    break;
                }
            }
            // Exercise duplicate `last_use` tie-breaking on half the cases.
            if case % 2 == 1 {
                for r in &mut a.resident {
                    r.last_use /= 4;
                }
            }
            let mut b = a.clone();
            let need = (64 + next(20) * 64).min(1536);
            let held_too = case % 3 == 0;
            let got = a.free_run(need, held_too);
            let want = free_run_ref(&mut b, need, held_too);
            assert_eq!(got, want, "case {case}: free_run result differs");
            assert_eq!(
                a.differs(&b),
                None,
                "case {case}: cache state differs after free_run"
            );
        }
    }
}

#[cfg(test)]
mod restore_cost {
    use super::*;

    /// Not a gate: the host's cost of restoring a trace's programs, three traces of ~100 KB taking
    /// turns in a 240 KB cache (`cargo test -p tt-kernels --release restore_cost -- --ignored
    /// --nocapture`).
    #[test]
    #[ignore = "timing probe"]
    fn three_traces_taking_turns() {
        let region = Region {
            name: "test",
            base: 0x14_1000,
            end: 0x14_1000 + 240 * 1024,
        };
        let mut c = ProgramCache::new(region);
        let mut s = 7u64;
        let mut traces = Vec::new();
        for t in 0..3u32 {
            // Place the trace's programs as a capture would, evicting what it must, and keep where
            // they landed.
            let mut programs = Vec::new();
            let mut bytes = 0;
            let mut k = 0;
            while bytes < 100 * 1024 {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let words = 16 + (s >> 33) as usize % 400;
                let w: Arc<[u32]> = (0..words as u32).map(|i| t << 24 | k << 12 | i).collect();
                let h = hash(&w);
                let Ok(Placed::Upload(at)) = c.place_hashed_evicting(&w, h, true) else {
                    panic!("placed")
                };
                c.unpin_all();
                programs.push((at, w, h));
                bytes += words * 4;
                k += 1;
            }
            traces.push(programs);
        }
        let start = std::time::Instant::now();
        let mut n = 0;
        for round in 0..300 {
            for (at, w, h) in &traces[round % 3] {
                c.restore(w, *h, *at, true).unwrap();
            }
            c.unpin_all();
            n += 1;
        }
        eprintln!(
            "{} programs a trace, {} resident, {:?} a trace restored, {} evictions",
            traces[0].len(),
            c.resident.len(),
            start.elapsed() / n,
            c.stats.evictions
        );
    }
}
