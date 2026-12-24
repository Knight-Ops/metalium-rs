//! Residency plans kept on disk across processes, so that a restart captures each trace once where
//! a first build captures it twice (a plan pass, then the capture that applies its plan).
//!
//! A plan ([`Applied`]) names its tensors by their place in the capture's allocations, their tiles
//! by index and its units by number: no GDDR address, so one process's plan is another's wherever
//! the graph is the same. Nothing here decides whether it is. The capture that applies a kept plan
//! is held to it as one applying a plan made in the same process is
//! (`Session::begin_trace_cached`: every op checked before it is queued, the whole capture at its
//! end), and refused, by name, if it is another graph's; the caller then plans as without a store,
//! and the plan it makes replaces the one refused. A stale plan costs a capture, never a result.
//!
//! One file a plan, `plans/<fingerprint>/<name>.plan` under [`crate::cache::root`]. The fingerprint
//! is what the block choices' is (this build's source, every knob, the firmware images), since each
//! of them can change a graph or how it is planned; the name is the caller's
//! (`Session::keep_plan_as`), with the session's settings that plan alike graphs differently. Only
//! plans a caller names are kept: a gate that captures under a key of its own finds nothing here.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::residency::{Applied, Graph, Held, Op, Period, Place, Plan, Reason, Tensor, Use};

/// The format of a plan file: raise it whenever its bytes, or what they mean, change.
pub const PLANS_VERSION: u32 = 2;

const MAGIC: &[u8; 8] = b"ttplan\0\x01";

/// Where a session keeps its named plans.
#[derive(Clone, Debug)]
pub struct PlanStore {
    dir: PathBuf,
}

/// A plan read back: what it applies, and whether its captures dealt their small ops spread
/// (`Session::set_spread_capture`), which the capture applying it must too.
#[derive(Clone, Debug)]
pub struct Kept {
    pub applied: Arc<Applied>,
    pub spread: bool,
}

impl PlanStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        PlanStore { dir: dir.into() }
    }

    /// The store of builds of `fingerprint`, or `None` with caches off.
    pub fn of(fingerprint: crate::cache::Fingerprint) -> Option<Self> {
        Some(Self::new(
            crate::cache::root()?.join("plans").join(fingerprint.hex()),
        ))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.plan"))
    }

    /// The plan kept as `name`: `None` where there is none, or its file is not one whole plan of
    /// this format that holds its own rules ([`Plan::check`]).
    pub fn read(&self, name: &str) -> Option<Kept> {
        let _span = crate::startup::span(crate::startup::Stage::PlanRead);
        decode(&std::fs::read(self.path(name)).ok()?)
    }

    /// Forget what is kept as `name`: its plan, or that it has none.
    pub fn forget(&self, name: &str) {
        let _ = std::fs::remove_file(self.path(name));
        let _ = std::fs::remove_file(self.none(name));
    }

    fn none(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.none"))
    }

    /// Keep that `name`'s plan pass found nothing to keep in L1. A card of a mesh with no plan
    /// captures plainly beside the other's; one whose file is only missing must not, since its
    /// trace would then read from GDDR what its plan keeps in L1, slower and with nothing said.
    pub fn write_none(&self, name: &str) {
        self.forget(name);
        let _ = std::fs::create_dir_all(&self.dir);
        let _ = std::fs::write(self.none(name), []);
    }

    /// Whether [`PlanStore::write_none`] was the last said of `name`.
    pub fn is_none(&self, name: &str) -> bool {
        self.none(name).exists()
    }

    /// Keep `applied` as `name`, replacing what was there. Written beside it and renamed, so a
    /// reader finds a whole file or the one before. A failure is said once and otherwise ignored:
    /// the next process plans again.
    pub fn write(&self, name: &str, applied: &Applied, spread: bool) {
        let _span = crate::startup::span(crate::startup::Stage::PlanWrite);
        let written = (|| {
            std::fs::create_dir_all(&self.dir)?;
            let path = self.path(name);
            let beside = path.with_extension(format!("{}.tmp", std::process::id()));
            std::fs::write(&beside, encode(applied, spread))?;
            let _ = std::fs::remove_file(self.none(name));
            std::fs::rename(&beside, &path)
        })();
        if let Err(e) = written {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                eprintln!(
                    "tt-kernels: residency plans not kept in {} ({e})",
                    self.dir.display()
                );
            });
        }
    }
}

/// Integers as LEB128, everything else made of them.
#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn u64(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.0.push(v as u8 | 0x80);
            v >>= 7;
        }
        self.0.push(v as u8);
    }

    fn len(&mut self, v: usize) {
        self.u64(v as u64);
    }

    fn flag(&mut self, v: bool) {
        self.0.push(u8::from(v));
    }

    fn text(&mut self, s: &str) {
        self.len(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }

    fn option(&mut self, v: Option<usize>) {
        self.len(v.map_or(0, |v| v + 1));
    }

    fn all<T>(&mut self, items: &[T], mut each: impl FnMut(&mut Self, &T)) {
        self.len(items.len());
        for i in items {
            each(self, i);
        }
    }

    /// A tile set, as runs of evenly spaced tiles: a unit's share of a tensor dealt by the page.
    fn tiles(&mut self, set: &BTreeSet<u32>) {
        let tiles: Vec<u32> = set.iter().copied().collect();
        let mut runs: Vec<[u32; 3]> = Vec::new();
        let mut i = 0;
        while i < tiles.len() {
            let step = tiles.get(i + 1).map_or(1, |n| n - tiles[i]);
            let mut n = 1;
            while tiles
                .get(i + n)
                .is_some_and(|&t| t - tiles[i + n - 1] == step)
            {
                n += 1;
            }
            runs.push([tiles[i], step, n as u32]);
            i += n;
        }
        self.all(&runs, |w, r| r.iter().for_each(|&v| w.u64(v.into())));
    }

    fn by_unit(&mut self, m: &BTreeMap<usize, BTreeSet<u32>>) {
        self.len(m.len());
        for (&u, tiles) in m {
            self.len(u);
            self.tiles(tiles);
        }
    }
}

/// Reads what [`Writer`] wrote; `None` past the end or where a value is not one.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Option<u8> {
        let (&b, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(b)
    }

    fn u64(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            v |= u64::from(b & 0x7f).checked_shl(shift)?;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }

    fn u32(&mut self) -> Option<u32> {
        self.u64()?.try_into().ok()
    }

    fn size(&mut self) -> Option<usize> {
        self.u64()?.try_into().ok()
    }

    fn flag(&mut self) -> Option<bool> {
        match self.byte()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn text(&mut self) -> Option<&'a str> {
        let n = self.size()?;
        let (s, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        std::str::from_utf8(s).ok()
    }

    fn option(&mut self) -> Option<Option<usize>> {
        Some(self.size()?.checked_sub(1))
    }

    fn all<T>(&mut self, mut each: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        // Every item takes a byte or more: a count past what is left is not one.
        let n = self.size().filter(|&n| n <= self.0.len())?;
        (0..n).map(|_| each(self)).collect()
    }

    fn tiles(&mut self) -> Option<BTreeSet<u32>> {
        let mut out = BTreeSet::new();
        for [at, step, n] in self.all(|r| Some([r.u32()?, r.u32()?, r.u32()?]))? {
            for i in 0..n {
                out.insert(at.checked_add(step.checked_mul(i)?)?);
            }
        }
        Some(out)
    }

    fn by_unit(&mut self) -> Option<BTreeMap<usize, BTreeSet<u32>>> {
        let pairs = self.all(|r| Some((r.size()?, r.tiles()?)))?;
        Some(pairs.into_iter().collect())
    }
}

const REASONS: [Reason; 9] = [
    Reason::Agent,
    Reason::Output,
    Reason::NeverRead,
    Reason::ReadFirst,
    Reason::ReadAndWritten,
    Reason::NoPath,
    Reason::RepeatInGddr,
    Reason::OutlivesPeriod,
    Reason::Room,
];

fn encode(a: &Applied, spread: bool) -> Vec<u8> {
    let mut w = Writer::default();
    w.flag(spread);
    let g = &a.graph;
    w.all(&g.ops, |w, o| {
        w.text(o.label);
        w.text(o.what);
        w.text(&o.signature);
        w.u64(o.l1_top);
        w.u64(o.l1_need);
        w.all(&o.tensors, |w, &t| w.len(t));
        o.external.iter().for_each(|&b| w.u64(b));
    });
    w.all(&g.tensors, |w, t| {
        w.len(t.tiles);
        w.u64(t.slot_bytes);
        w.flag(t.internal);
        w.flag(t.agent);
        w.all(&t.uses, |w, u| {
            w.len(u.op);
            w.by_unit(&u.reads);
            w.by_unit(&u.writes);
            u.bytes.iter().for_each(|&b| w.u64(b));
            w.flag(u.plain);
            w.u64(u.kinds.into());
        });
    });
    w.u64(g.unattributed);
    let p = &a.plan;
    w.all(&p.place, |w, p| match *p {
        Place::Resident {
            class,
            offset,
            bytes,
        } => {
            w.u64(0);
            w.len(class);
            w.u64(offset);
            w.u64(bytes);
        }
        Place::Gddr(why) => {
            let at = REASONS.iter().position(|&r| r == why);
            w.len(1 + at.expect("every reason is listed"));
        }
    });
    w.u64(p.region);
    w.u64(p.budget);
    w.option(p.neediest);
    w.flag(p.period.is_some());
    if let Some(p) = &p.period {
        [p.p, p.start, p.repeats, p.matches]
            .iter()
            .for_each(|&v| w.len(v));
    }
    w.flag(p.pinned);
    w.len(p.held.len());
    for (&t, h) in &p.held {
        w.len(t);
        w.all(&h.holders, |w, &u| w.len(u));
        w.len(h.of.len());
        for (&u, &from) in &h.of {
            w.len(u);
            w.len(from);
        }
    }
    w.len(p.dropped.len());
    p.dropped.iter().for_each(|&t| w.len(t));
    w.all(&a.shapes, |w, &s| w.0.extend_from_slice(&s.to_le_bytes()));
    w.u64(a.region_base);
    w.all(&a.coords, |w, &(x, y)| w.0.extend_from_slice(&[x, y]));
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&sum(&w.0).to_le_bytes());
    out.extend_from_slice(&w.0);
    out
}

/// FNV-1a over eight bytes at a time: a torn or altered file is not read.
fn sum(bytes: &[u8]) -> u64 {
    bytes
        .chunks(8)
        .fold(0xcbf2_9ce4_8422_2325 ^ bytes.len() as u64, |h, c| {
            let mut word = [0; 8];
            word[..c.len()].copy_from_slice(c);
            (h ^ u64::from_le_bytes(word))
                .wrapping_mul(0x0000_0100_0000_01b3)
                .rotate_left(29)
        })
}

/// One `&'static str` for each distinct text: an op's names are its code's constants, which a
/// process that reads them back must keep for good. As many as the ops' distinct names.
fn constant(s: &str) -> &'static str {
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&s) = names.get(s) {
        return s;
    }
    let s: &'static str = Box::leak(s.into());
    names.insert(s);
    s
}

/// A plan's file read back, held to the plan's own rules.
fn decode(bytes: &[u8]) -> Option<Kept> {
    parse(bytes).filter(|k| k.applied.plan.check(&k.applied.graph).is_ok())
}

fn parse(bytes: &[u8]) -> Option<Kept> {
    let body = bytes.strip_prefix(MAGIC)?;
    let (check, body) = body.split_first_chunk::<8>()?;
    if u64::from_le_bytes(*check) != sum(body) {
        return None;
    }
    let mut r = Reader(body);
    let spread = r.flag()?;
    let ops = r.all(|r| {
        Some(Op {
            label: constant(r.text()?),
            what: constant(r.text()?),
            signature: r.text()?.into(),
            l1_top: r.u64()?,
            l1_need: r.u64()?,
            tensors: r.all(Reader::size)?,
            external: [r.u64()?, r.u64()?],
        })
    })?;
    let tensors = r.all(|r| {
        Some(Tensor {
            tiles: r.size()?,
            slot_bytes: r.u64()?,
            internal: r.flag()?,
            agent: r.flag()?,
            uses: r.all(|r| {
                Some(Use {
                    op: r.size()?,
                    reads: r.by_unit()?,
                    writes: r.by_unit()?,
                    bytes: [r.u64()?, r.u64()?],
                    plain: r.flag()?,
                    kinds: r.u64()?.try_into().ok()?,
                })
            })?,
        })
    })?;
    let graph = Graph {
        ops,
        tensors,
        unattributed: r.u64()?,
    };
    let place = r.all(|r| {
        Some(match r.size()? {
            0 => Place::Resident {
                class: r.size()?,
                offset: r.u64()?,
                bytes: r.u64()?,
            },
            n => Place::Gddr(*REASONS.get(n - 1)?),
        })
    })?;
    let plan = Plan {
        place,
        region: r.u64()?,
        budget: r.u64()?,
        neediest: r.option()?,
        period: match r.flag()? {
            true => Some(Period {
                p: r.size()?,
                start: r.size()?,
                repeats: r.size()?,
                matches: r.size()?,
            }),
            false => None,
        },
        pinned: r.flag()?,
        held: r
            .all(|r| {
                let t = r.size()?;
                let holders = r.all(Reader::size)?;
                let of = r.all(|r| Some((r.size()?, r.size()?)))?;
                let of = of.into_iter().collect();
                Some((t, Held { holders, of }))
            })?
            .into_iter()
            .collect(),
        dropped: r.all(Reader::size)?.into_iter().collect(),
    };
    let shapes = r.all(|r| {
        let (s, rest) = r.0.split_first_chunk::<8>()?;
        r.0 = rest;
        Some(u64::from_le_bytes(*s))
    })?;
    let region_base = r.u64()?;
    let coords = r.all(|r| Some((r.byte()?, r.byte()?)))?;
    if !r.0.is_empty() || plan.place.len() != graph.tensors.len() {
        return None;
    }
    Some(Kept {
        applied: Arc::new(Applied::new(graph, plan, shapes, region_base, coords)?),
        spread,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A graph of three ops over a chain of two tensors made in it and one it reads, dealt over
    /// units in strides, runs and single tiles.
    fn applied() -> Applied {
        let set = |r: &[u32]| r.iter().copied().collect::<BTreeSet<u32>>();
        let on = |u: usize, r: &[u32]| (u, set(r));
        let make =
            |op, reads: Vec<(usize, BTreeSet<u32>)>, writes: Vec<(usize, BTreeSet<u32>)>| Use {
                op,
                reads: reads.into_iter().collect(),
                writes: writes.into_iter().collect(),
                bytes: [4096 * op as u64, 1 << 40],
                plain: true,
                kinds: 1 << 15 | 1,
            };
        let op = |k: usize, tensors: Vec<usize>| Op {
            label: "float_add",
            what: ["read", "", "write \u{b5}s"][k],
            signature: format!("op {k}"),
            l1_top: 0x1000 + k as u64,
            l1_need: 4096 * (k as u64 + 1),
            tensors,
            external: [0, 77],
        };
        let tensor = |uses| Tensor {
            tiles: 9,
            slot_bytes: 4096,
            internal: true,
            agent: false,
            uses,
        };
        let graph = Graph {
            ops: vec![op(0, vec![0]), op(1, vec![0, 1]), op(2, vec![1])],
            tensors: vec![
                tensor(vec![
                    make(
                        0,
                        vec![],
                        vec![on(0, &[0, 2, 4, 6, 8]), on(1, &[1, 3, 5, 7])],
                    ),
                    make(
                        1,
                        vec![on(0, &[0, 1, 2, 3, 4, 7]), on(119, &[5, 6, 8])],
                        vec![],
                    ),
                ]),
                tensor(vec![
                    make(1, vec![], vec![on(3, &[0, 1, 2, 3, 4, 5, 6, 7, 8])]),
                    make(2, vec![on(3, &[0, 1, 2, 3, 4, 5, 6, 7, 8])], vec![]),
                ]),
            ],
            unattributed: 3,
        };
        let plan = Plan::make(&graph, 1 << 20, |_, _| true);
        assert!(plan.resident().next().is_some(), "something is resident");
        let shapes = vec![u64::MAX, 0, 0x0123_4567_89ab_cdef];
        Applied::new(graph, plan, shapes, 0x16_0000, vec![(1, 2), (255, 0)]).unwrap()
    }

    /// Every field as text, but the caches made when asked.
    fn said(a: &Applied) -> String {
        format!(
            "{:?} {:?} {:?} {} {:?}",
            a.graph, a.plan, a.shapes, a.region_base, a.coords
        )
    }

    #[test]
    fn a_plan_is_read_back_as_it_was_written() {
        let mut a = applied();
        for spread in [false, true] {
            let kept = decode(&encode(&a, spread)).expect("a whole plan");
            assert_eq!(said(&kept.applied), said(&a));
            assert_eq!(kept.spread, spread);
        }
        // Held and dropped tensors, a period and every reason, whatever the planner would choose:
        // read without the plan's own check, which this one would not pass.
        let held = Held {
            holders: vec![3, 9],
            of: [(4, 3), (5, 9)].into(),
        };
        a.plan.held.insert(1, held);
        a.plan.dropped.insert(0);
        a.plan.period = Some(Period {
            p: 1,
            start: 2,
            repeats: 300,
            matches: 4,
        });
        a.plan.neediest = Some(0);
        for why in REASONS {
            a.plan.place[0] = Place::Gddr(why);
            assert_eq!(said(&parse(&encode(&a, false)).unwrap().applied), said(&a));
        }
    }

    #[test]
    fn a_file_that_is_not_one_whole_plan_is_a_miss() {
        let a = applied();
        let good = encode(&a, false);
        assert!(decode(&good).is_some());
        for cut in 0..good.len() {
            assert!(decode(&good[..cut]).is_none(), "cut at {cut}");
        }
        for at in 0..good.len() {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            assert!(decode(&bad).is_none(), "a bit of byte {at} flipped");
        }
        // Whole, its sum right, and breaking a rule: refused by the plan's own check.
        let mut b = applied();
        b.plan.budget = 0;
        assert!(b.plan.region > 0);
        assert!(decode(&encode(&b, false)).is_none(), "past its budget");
    }

    #[test]
    fn a_store_keeps_the_last_plan_written_under_a_name() {
        let dir = std::env::temp_dir().join(format!("tt-plan-store-{}", std::process::id()));
        let store = PlanStore::new(&dir);
        let a = applied();
        assert!(store.read("x").is_none());
        store.write("x", &a, false);
        store.write("x", &a, true);
        assert!(store.read("x").is_some_and(|k| k.spread));
        assert!(store.read("y").is_none() && !store.is_none("y"), "unknown");
        store.write_none("x");
        assert!(store.read("x").is_none() && store.is_none("x"));
        store.write("x", &a, true);
        assert!(store.read("x").is_some() && !store.is_none("x"));
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            1,
            "nothing beside"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
