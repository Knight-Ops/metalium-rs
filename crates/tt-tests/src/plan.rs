//! Plans: a model's traces built on dummy cards (`tt-dummy`), which execute nothing, for their
//! structure -- the op stream, entries, programs, program-cache refusals and digests a card would
//! build -- in minutes and without a card (`cargo xtask plan`).
//!
//! A plan test attaches its device with [`with_dummy_device`], configured as the silicon bench's
//! `with_device` configures a card (`TT_TOPOLOGY`, `TT_TILES`, the bench's tiles), builds what the
//! bench builds, and stops before generating: every value is garbage on a dummy.

use burn_tt::TtDevice;
use tt_kernels::profile_mode::entries::{Core, Kind};
use tt_kernels::profile_mode::mover::Soft;

use crate::burn_device::Config;

/// Is this process a plan (`TT_DUMMY=1`, which `cargo xtask plan` sets)?
pub fn enabled() -> bool {
    tt_dummy::enabled()
}

/// Run `f` with a dummy device attached, as the silicon `with_device` attaches a card: one card
/// (`TT_SILICON_DEVICE`, default 0) or the cards `TT_TOPOLOGY` names, on `config.tiles` or
/// `TT_TILES`. The fixture is `TT_DUMMY_FIXTURE`'s, or the development one. In process: a dummy
/// card has no simulator singleton to fork around.
#[track_caller]
pub fn with_dummy_device(config: Config, f: impl FnOnce(TtDevice)) {
    // A dummy never writes to the shared cache (`~/.cache/metalium-rs`), where its block lines
    // would sit beside a card's: its own, under the workspace's target, unless one is named.
    if std::env::var_os("TT_CACHE_DIR").is_none() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/plan/cache");
        std::env::set_var("TT_CACHE_DIR", dir);
    }
    let fixture = tt_dummy::Fixture::from_env().unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "dummy fixture: {} ({})",
        fixture
            .path
            .as_ref()
            .map_or_else(|| "development".into(), |p| p.display().to_string()),
        fixture.source
    );
    let card: u16 = std::env::var("TT_SILICON_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let device = TtDevice::new(card);
    let topology = match burn_tt::Topology::from_env() {
        Some(t) => t.unwrap_or_else(|e| panic!("TT_TOPOLOGY: {e}")),
        None => {
            let (x, y) = crate::backend::GATE_TILE;
            burn_tt::Topology::Single {
                card,
                tile: burn_tt::TileChoice::Exactly(x, y),
            }
        }
    };
    let topology = match config.tiles.map(Ok).or_else(burn_tt::tiles_from_env) {
        Some(tiles) => topology
            .on_tiles(tiles.unwrap_or_else(|e| panic!("TT_TILES: {e}")))
            .unwrap_or_else(|e| panic!("{e}")),
        None => topology,
    };
    eprintln!("topology: {topology:?}");
    let _guard = burn_tt::attach_with_opener(
        tt_dummy::DummyOpener::new(fixture),
        device,
        burn_tt::TtConfig::default()
            .topology(topology)
            .route(config.route)
            .fidelity(config.fidelity)
            .elementwise(config.elementwise)
            .matmul(config.matmul_mode()),
    )
    .unwrap_or_else(|e| panic!("could not attach a dummy {device}: {e}"));
    f(device);
}

/// The cost model a plan's `est_us` are made with. Fitted (`cargo xtask plan-fit`, a file
/// `TT_PLAN_COST` names): an op of a class the fit saw costs its class's linear cost in its
/// features ([`ClassCost`]: entries, GDDR and L1 bytes and mover entries on the busiest unit,
/// FLOPs); one of a class it did not see costs the pooled fit's (class `*`). Without a fit (or
/// without a pooled class), the prior: a run's own cost, then the longest of three, on the op's
/// busiest unit or card-wide:
/// - its **entries**: each entry slot on its busiest unit priced by its core and kind
///   ([`Core`], [`Kind`]: a read, an L1 move, a copy, a record's slot, a credit, ...), each
///   step a core takes beyond its slots (what its records expand to), and what core B works
///   through value by value in its own code ([`Soft`]: a tile transposed as it is read, a copy's
///   words, ...), on the unit with the most of each;
/// - its **bytes**: its GDDR traffic card-wide, its busiest unit's GDDR bytes and its busiest
///   unit's L1-to-L1 bytes;
/// - its **arithmetic** at the card's peak.
///
/// Outside products the entries bind: time follows entries, not bytes
/// (`docs/learnings/profiling.md`, "Why did the plan predict a gain the card did not give?"). The
/// prior's coefficients are fitted to a profile (its table there).
///
/// A class is an op's first list's name ([`op_class`]): one kind of kernel, whose cost an entry,
/// a byte or a FLOP sets as it does across traces (a 16-row chunk's entry moves more rows than a
/// decode step's, so no one cost an entry fits both).
#[derive(Clone, Debug, PartialEq)]
pub struct CostModel {
    /// us a run, whatever it moves (its barrier with it).
    pub op_us: f64,
    /// us an entry slot on the op's busiest unit, by core ([`Core::ALL`]) and kind
    /// ([`Kind::ALL`]).
    pub slot_us: [[f64; Kind::COUNT]; 2],
    /// us a step a core takes beyond its slots on its busiest unit (a record's expansion), by core.
    pub step_us: [f64; 2],
    /// us of core B's work value by value, by [`Soft::ALL`] (a tile rearranged, a word copied, a
    /// datum picked, a tile laid out, a tile filled), on the unit with the most: beyond the entry's
    /// own slot or step, which is priced as its kind's.
    pub soft_us: [f64; Soft::COUNT],
    /// us a KB: of the op's GDDR traffic card-wide, of its busiest unit's GDDR bytes and of its
    /// busiest unit's L1-to-L1 bytes.
    pub card_kb_us: f64,
    pub unit_kb_us: f64,
    pub l1_kb_us: f64,
    /// The card's arithmetic peak, TFLOP/s (120 tiles of the vendor's 774 for 140).
    pub peak_tflops: f64,
    /// The SFPU's rate at F32 products, TFLOP/s card-wide ([`OpRow::sfpu_flops`]).
    pub sfpu_tflops: f64,
    /// Fitted classes by name, the pooled fit as `*`; empty for the prior.
    pub classes: std::collections::BTreeMap<String, ClassCost>,
    /// Where the coefficients came from: `prior` or the fit's file.
    pub source: String,
}

/// One op class's fitted cost (`cargo xtask plan-fit`): us at no work, and us an entry on the
/// busiest unit's stream, a KB through GDDR on the busiest unit, a KB L1 to L1 on the busiest unit,
/// a MFLOP of the op's products, a mover entry (a read or write inside a `PAIR` section), an entry
/// slot of any kind and an in-L1 copy entry (a repack's piece), each on the busiest unit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClassCost {
    pub intercept_us: f64,
    pub entry_us: f64,
    pub unit_kb_us: f64,
    pub l1_kb_us: f64,
    pub mflop_us: f64,
    pub move_us: f64,
    pub slot_us: f64,
    pub copy_us: f64,
}

impl ClassCost {
    /// The features `plan-fit` fits it on, in its coefficients' order.
    pub fn features(op: &OpRow) -> [f64; 8] {
        [
            1.0,
            op.entries_busiest as f64,
            op.unit_bytes_busiest as f64 / 1e3,
            op.l1_bytes_busiest as f64 / 1e3,
            op.flops as f64 / 1e6,
            op.moves_busiest as f64,
            op.listed_busiest as f64,
            op.copies_busiest as f64,
        ]
    }

    pub fn coefficients(&self) -> [f64; 8] {
        [
            self.intercept_us,
            self.entry_us,
            self.unit_kb_us,
            self.l1_kb_us,
            self.mflop_us,
            self.move_us,
            self.slot_us,
            self.copy_us,
        ]
    }

    pub fn op_us(&self, op: &OpRow) -> f64 {
        Self::features(op)
            .iter()
            .zip(self.coefficients())
            .map(|(f, c)| f * c)
            .sum()
    }
}

/// An op's class: its first list's name (`what`, the first of a merged op's `a + b`).
pub fn op_class(what: &str) -> &str {
    what.split(" + ").next().unwrap_or(what)
}

/// The prior's price of core B's work value by value ([`CostModel::soft_us`], in [`Soft::ALL`]'s
/// order), us on the unit with the most, measured by the mover's own stamps (profile `1797911835`,
/// each op's slowest unit; `docs/learnings/profiling.md`):
/// - a tile rearranged, 7.68 us (10,370 cycles): its read into the scratch slot, waited for, then
///   1,024 values moved one at a time;
/// - a word copied, 0.0056 us, but priced at nothing: the writer's credits already wait for the
///   copies (a repack's), and pricing both overshoots the chunk by 3%;
/// - a datum picked by index, 0.0365 us (checked, then copied);
/// - a tile laid out between rows and tile order, 2.23 us;
/// - a tile filled, 8.7 us (every one of its 1,024 values visited).
const SOFT_US: [f64; Soft::COUNT] = [7.68, 0.0, 0.0365, 2.23, 8.7];

impl CostModel {
    pub fn prior() -> CostModel {
        let mut slot_us = [[0.0; Kind::COUNT]; 2];
        let mut set = |core: Core, kind: Kind, us: f64| slot_us[core as usize][kind as usize] = us;
        // The mover's own cost a slot, measured by its entry-loop stamps (profile `1797911835`,
        // main `35ddf977`, the meter's own cost removed, on each op's slowest unit): a GDDR read
        // 0.160 us and 0.149 waiting for room, an L1 move 0.293, a copy's check 0.183, a credit
        // 0.179, a record's step 0.168 (a face row) to 0.285 (a fill), 0.20 here (a fit gives
        // 0.197); and its work value by value (`SOFT_US`). The rest fitted to that profile's
        // chunk, less the meter (149 of 156 ms), and its decode step: `docs/learnings/profiling.md`.
        set(Core::B, Kind::Read, 0.309);
        set(Core::B, Kind::L1, 0.293);
        set(Core::B, Kind::Copy, 0.183);
        set(Core::B, Kind::Credit, 0.179);
        set(Core::Nc, Kind::Write, 0.218);
        set(Core::Nc, Kind::L1, 0.056);
        set(Core::Nc, Kind::Record, 0.212);
        set(Core::Nc, Kind::Credit, 3.26);
        CostModel {
            op_us: 0.046,
            slot_us,
            step_us: [0.20, 0.0],
            soft_us: SOFT_US,
            card_kb_us: 0.0019,
            unit_kb_us: 0.0441,
            l1_kb_us: 0.0083,
            peak_tflops: 663.0,
            // The routers' F32 products (`burn_tt::row_products`): 1.07 GFLOP in 2.31 ms a
            // layer, a 1,024-row chunk (profile `1797911835`, its meter taken off).
            sfpu_tflops: 0.465,
            classes: Default::default(),
            source: "prior".into(),
        }
    }

    /// [`CostModel::prior`], with what a `plan-fit` file (`TT_PLAN_COST`) sets.
    pub fn from_env() -> CostModel {
        match std::env::var("TT_PLAN_COST") {
            Ok(path) => {
                let text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("TT_PLAN_COST={path}: {e}"));
                CostModel::parse(&text, &path).unwrap_or_else(|e| panic!("TT_PLAN_COST={e}"))
            }
            Err(_) => CostModel::prior(),
        }
    }

    /// A `plan-fit` file: lines `name value` (a prior's coefficient), `class <intercept_us>
    /// <entry_us> <unit_kb_us> <l1_kb_us> <mflop_us> <move_us> <slot_us> <copy_us> <class name>`,
    /// `#` comments.
    pub fn parse(text: &str, source: &str) -> Result<CostModel, String> {
        let mut m = CostModel::prior();
        for line in text.lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("class ") {
                let mut f = rest.splitn(9, ' ');
                let mut c = [0.0; 8];
                for v in &mut c {
                    *v = f
                        .next()
                        .and_then(|v| v.parse().ok())
                        .ok_or_else(|| format!("{source}: `{line}`: eight coefficients first"))?;
                }
                let name = f
                    .next()
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| format!("{source}: `{line}` names no class"))?;
                m.classes.insert(
                    name.to_string(),
                    ClassCost {
                        intercept_us: c[0],
                        entry_us: c[1],
                        unit_kb_us: c[2],
                        l1_kb_us: c[3],
                        mflop_us: c[4],
                        move_us: c[5],
                        slot_us: c[6],
                        copy_us: c[7],
                    },
                );
                continue;
            }
            let mut f = line.split_whitespace();
            let (Some(k), Some(v)) = (f.next(), f.next().and_then(|v| v.parse::<f64>().ok()))
            else {
                return Err(format!("{source}: `{line}` is not `name value`"));
            };
            if let Some(name) = k.strip_prefix("soft.") {
                let i = Soft::ALL
                    .iter()
                    .position(|s| s.name() == name)
                    .ok_or_else(|| format!("{source}: no coefficient `{k}`"))?;
                m.soft_us[i] = v;
                continue;
            }
            // `<core>.<kind>` an entry slot, `<core>.steps` a step beyond them.
            let slot = k.split_once('.').and_then(|(c, kind)| {
                let c = Core::ALL.iter().position(|x| x.name() == c)?;
                match kind {
                    "steps" => Some((c, None)),
                    _ => Some((c, Some(Kind::ALL.iter().position(|x| x.name() == kind)?))),
                }
            });
            match (k, slot) {
                (_, Some((c, Some(kind)))) => m.slot_us[c][kind] = v,
                (_, Some((c, None))) => m.step_us[c] = v,
                ("op_us", _) => m.op_us = v,
                ("card_kb_us", _) => m.card_kb_us = v,
                ("unit_kb_us", _) => m.unit_kb_us = v,
                ("l1_kb_us", _) => m.l1_kb_us = v,
                ("peak_tflops", _) => m.peak_tflops = v,
                ("sfpu_tflops", _) => m.sfpu_tflops = v,
                _ => return Err(format!("{source}: no coefficient `{k}`")),
            }
        }
        m.source = source.to_string();
        Ok(m)
    }

    /// What a plan records of it: the fit's file and its classes, or the prior's coefficients.
    pub fn describe(&self) -> String {
        if self.classes.is_empty() {
            let mut slots = String::new();
            for (c, core) in Core::ALL.iter().enumerate() {
                for (k, kind) in Kind::ALL.iter().enumerate() {
                    if self.slot_us[c][k] != 0.0 {
                        slots +=
                            &format!(", {}.{} {}", core.name(), kind.name(), self.slot_us[c][k]);
                    }
                }
                slots += &format!(", {}.steps {}", core.name(), self.step_us[c]);
            }
            for (s, us) in Soft::ALL.iter().zip(self.soft_us) {
                slots += &format!(", soft.{} {us}", s.name());
            }
            format!(
                "{}: op_us {}{slots}, card_kb_us {}, unit_kb_us {}, l1_kb_us {}, peak_tflops {}, \
                 sfpu_tflops {}",
                self.source,
                self.op_us,
                self.card_kb_us,
                self.unit_kb_us,
                self.l1_kb_us,
                self.peak_tflops,
                self.sfpu_tflops
            )
        } else {
            format!("{}: {} classes fitted", self.source, self.classes.len())
        }
    }

    /// An op's estimate, us.
    pub fn op_us(&self, op: &OpRow) -> f64 {
        if let Some(c) = self
            .classes
            .get(op_class(&op.what))
            .or_else(|| self.classes.get("*"))
        {
            return c.op_us(op);
        }
        let kinds = &op.load.kinds_busiest;
        let entries: f64 = (0..2)
            .map(|c| {
                let slots: u64 = kinds[c].iter().sum();
                let beyond = op.load.steps[c].max.saturating_sub(slots);
                kinds[c]
                    .iter()
                    .zip(&self.slot_us[c])
                    .map(|(&n, us)| n as f64 * us)
                    .sum::<f64>()
                    + beyond as f64 * self.step_us[c]
            })
            .sum::<f64>()
            + op.load
                .soft
                .iter()
                .zip(self.soft_us)
                .map(|(s, us)| s.max as f64 * us)
                .sum::<f64>();
        let bytes = self.card_kb_us * (op.gddr_read + op.gddr_write) as f64 / 1e3
            + self.unit_kb_us * op.unit_bytes_busiest as f64 / 1e3
            + self.l1_kb_us * op.l1_bytes_busiest as f64 / 1e3;
        let sfpu = op.sfpu_flops.min(op.flops);
        let compute = (op.flops - sfpu) as f64 / (self.peak_tflops * 1e6)
            + sfpu as f64 / (self.sfpu_tflops * 1e6);
        self.op_us + entries.max(bytes).max(compute)
    }
}

/// The trace's GDDR bytes by who wrote them (`read`, each [first read in an op, read again]) and by
/// who reads them after.
fn traffic_json(rows: &[OpRow]) -> serde_json::Value {
    use serde_json::json;
    use tt_kernels::profile_mode::traffic::{Source, Traffic};
    let mut all = Traffic::default();
    rows.iter().for_each(|r| all.add(&r.traffic));
    let parts = |p: &[(&str, u64)]| -> Vec<serde_json::Value> {
        p.iter()
            .map(|(what, bytes)| json!({"what": what, "bytes": bytes}))
            .collect()
    };
    let read: Vec<serde_json::Value> = Source::ALL
        .iter()
        .map(|&s| json!({"from": s.name(), "bytes": all.read[s as usize]}))
        .collect();
    json!({
        "read": read,
        "picked_made": all.picked_made,
        "picked_constant": all.picked_constant,
        "summary": parts(&all.summary()),
        "again": parts(&all.again_parts()),
        "written": parts(&all.written_parts()),
    })
}

/// Entries by op label (every slot it adds to the streams: `OpRow::listed`), most first, with its
/// in-L1 copy entries: here, and scaled to the whole model by each op's layer
/// (`burn_tt::profile::layer`, `TT_SECTIONS=1`; once a replay without). What a chunk's streams are
/// made of, a label at a time: the plan's "entries a row" table.
fn entries_by_label(rows: &[OpRow]) -> serde_json::Value {
    use tt_kernels::profile_mode::layers;
    let mut by: std::collections::BTreeMap<&str, (u64, f64, u64)> = Default::default();
    for r in rows {
        let s = by.entry(r.label.as_str()).or_default();
        s.0 += r.listed;
        s.1 += r.listed as f64 * layers::times(&r.section);
        s.2 += r.copies;
    }
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then(a.0.cmp(b.0)));
    v.into_iter()
        .map(|(label, (here, whole, copies))| {
            serde_json::json!({
                "label": label, "entries": here, "whole_model": whole.round(), "copies": copies
            })
        })
        .collect()
}

/// The trace's ops, estimate and GDDR bytes by kind of layer (`burn_tt::profile::layer`), with how
/// many of that kind this run and the whole model have. Empty where no op names its layer.
fn layers_json(rows: &[OpRow]) -> serde_json::Value {
    use tt_kernels::profile_mode::layers;
    if rows.iter().all(|r| layers::of(&r.section).is_none()) {
        return serde_json::json!([]);
    }
    type Sum = (usize, usize, u64, f64, u64);
    let mut by: std::collections::BTreeMap<&str, Sum> = Default::default();
    for r in rows {
        let (kind, here, of) = layers::of(&r.section).unwrap_or(("once a replay", 1, 1));
        let s = by.entry(kind).or_insert((here, of, 0, 0.0, 0));
        s.2 += 1;
        s.3 += r.est_us;
        s.4 += r.gddr_read + r.gddr_write;
    }
    by.iter()
        .map(|(kind, (here, of, ops, est_us, gddr))| {
            serde_json::json!({"kind": kind, "here": here, "of": of, "ops": ops, "est_us": est_us, "gddr": gddr})
        })
        .collect()
}

/// A trace's op rows charged to the model code's sections (`burn_tt::profile::section`), costliest
/// estimate first, then its top 20 call sites (a section and an op's label) by estimate and by
/// entries: what the profile's section tables give, from the plan's own counts and cost model.
pub fn sections_json(rows: &[OpRow]) -> serde_json::Value {
    #[derive(Default)]
    struct Sum {
        ops: u64,
        entries: u64,
        listed: u64,
        gddr_read: u64,
        gddr_write: u64,
        est_us: f64,
        crossed: u64,
    }
    impl Sum {
        fn add(&mut self, r: &OpRow) {
            self.ops += 1;
            self.entries += r.entries;
            self.listed += r.listed;
            self.gddr_read += r.gddr_read;
            self.gddr_write += r.gddr_write;
            self.est_us += r.est_us;
            self.crossed += u64::from(r.sections_crossed);
        }
        fn json(&self, keys: serde_json::Value) -> serde_json::Value {
            let mut v = keys;
            v["ops"] = serde_json::json!(self.ops);
            v["entries"] = serde_json::json!(self.entries);
            v["listed"] = serde_json::json!(self.listed);
            v["gddr_read"] = serde_json::json!(self.gddr_read);
            v["gddr_write"] = serde_json::json!(self.gddr_write);
            v["est_us"] = serde_json::json!((self.est_us * 1e3).round() / 1e3);
            v["crossed"] = serde_json::json!(self.crossed);
            v
        }
    }
    let name = |s: &str| {
        if s.is_empty() {
            "(no section)".to_string()
        } else {
            s.to_string()
        }
    };
    let mut sections: std::collections::BTreeMap<String, Sum> = Default::default();
    let mut sites: std::collections::BTreeMap<(String, String), Sum> = Default::default();
    for r in rows {
        sections.entry(name(&r.section)).or_default().add(r);
        sites
            .entry((name(&r.section), r.label.clone()))
            .or_default()
            .add(r);
    }
    let mut by_section: Vec<_> = sections.into_iter().collect();
    by_section.sort_by(|a, b| b.1.est_us.total_cmp(&a.1.est_us));
    let mut sites: Vec<_> = sites.into_iter().collect();
    let top = |sites: &[((String, String), Sum)]| {
        sites
            .iter()
            .take(20)
            .map(|((s, l), v)| v.json(serde_json::json!({ "section": s, "label": l })))
            .collect::<Vec<_>>()
    };
    sites.sort_by(|a, b| b.1.est_us.total_cmp(&a.1.est_us));
    let by_est = top(&sites);
    sites.sort_by_key(|(_, v)| std::cmp::Reverse(v.entries + v.listed));
    let by_entries = top(&sites);
    serde_json::json!({
        "by_section": by_section
            .iter()
            .map(|(s, v)| v.json(serde_json::json!({ "section": s })))
            .collect::<Vec<_>>(),
        "sites_by_est_us": by_est,
        "sites_by_entries": by_entries,
    })
}

/// One captured op of a plan, keyed as the profile mode keys its ops (`ops.tsv`): its trace, its
/// index in the trace, its label and its first list's name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpRow {
    pub index: usize,
    pub label: String,
    pub what: String,
    /// The model code's section it was queued in (`burn_tt::profile::section`, `TT_SECTIONS=1`);
    /// empty where none was open.
    pub section: String,
    /// Ops merged into it from another section (`OpRecord::sections_crossed`).
    pub sections_crossed: u32,
    /// Units whose streams it has entries in.
    pub units: usize,
    /// Its entries on every unit, and on its busiest.
    pub entries: u64,
    pub entries_busiest: u64,
    /// The programs it added to the trace ([`tt_kernels::trace::OpCost`]).
    pub programs: u32,
    pub programs_busiest: u32,
    pub program_bytes: u64,
    pub program_bytes_busiest: u64,
    pub barrier: bool,
    /// What it moves through GDDR on all its units, L1 to L1, and on its busiest unit.
    pub gddr_read: u64,
    pub gddr_write: u64,
    /// Of `gddr_read` and `gddr_write`, each byte once: over these they say how many times the op
    /// reads or writes the same bytes ([`burn_tt::OpRecord`]'s `distinct`).
    pub gddr_read_distinct: u64,
    pub gddr_write_distinct: u64,
    /// How its reads go back to the same memory.
    pub reuse: tt_kernels::profile_mode::Reuse,
    /// What it moves at rows an index on the card chooses: counted at most, addresses not known.
    pub hidden: tt_kernels::profile_mode::Hidden,
    /// Its bytes by who wrote them and who reads them after.
    pub traffic: tt_kernels::profile_mode::traffic::Traffic,
    /// The ops whose values it reads.
    pub made_by: Vec<tt_kernels::profile_mode::pairs::MadeBy>,
    /// How its products were cut into work.
    pub products: Vec<tt_kernels::tensor::ProductPlan>,
    /// GDDR reads and bytes (read and written) by channel.
    pub channels: [(u64, u64); 8],
    /// Kernels started, batches streamed and tile products: in all, and the most on a unit.
    pub pieces: [(u64, u64); 3],
    /// Its GDDR reads, and those of at most 64 bytes.
    pub reads: u64,
    pub reads_64: u64,
    /// Of `reads` and `gddr_read`, programs copied back into the cache in the middle of a replay.
    pub program_reads: u64,
    pub program_read_bytes: u64,
    /// Its movers' entries over the trace's units, by core and by kind.
    pub load: tt_kernels::profile_mode::entries::Entries,
    pub l1_bytes: u64,
    pub unit_bytes_busiest: u64,
    /// What it moves L1 to L1 on its busiest unit by that measure (a repack's rows).
    pub l1_bytes_busiest: u64,
    /// Its mover entries (`PAIR` sections' reads and writes, [`tt_kernels::profile_mode::OpBytes`])
    /// on all its units and on its busiest: 99% of a chunk trace's entries, which `entries` (the
    /// units' own streams) does not count.
    pub moves: u64,
    pub moves_busiest: u64,
    /// Its entry slots of every kind (records, sections), on all its units and on its busiest:
    /// what it adds to the trace's `entries`. And its in-L1 copy entries (`COPY_WORDS`,
    /// `COPY_HALFWORDS`): a repack writes one a piece, most of a chunk trace's entries.
    pub listed: u64,
    pub listed_busiest: u64,
    pub copies: u64,
    pub copies_busiest: u64,
    pub flops: u64,
    /// `flops` times each product's fidelity phases ([`tt_kernels::trace::OpCost::flop_phases`]).
    pub flop_phases: u64,
    /// Of `flops`, those on the SFPU ([`tt_kernels::trace::OpCost::sfpu_flops`]).
    pub sfpu_flops: u64,
    /// The profile mode's stamps it could make at `Detail::Ops` on its busiest unit: what a
    /// profiled span pays that a plan's entries do not show.
    pub stamps: u32,
    pub est_us: f64,
}

impl OpRow {
    /// The row of `op`, `index` in its trace.
    pub fn of(index: usize, op: &burn_tt::OpRecord, cost: &CostModel) -> OpRow {
        let lens: Vec<u64> = op.entries.iter().map(|r| r.len() as u64).collect();
        let busiest = op
            .unit_bytes
            .iter()
            .map(|(_, b)| b.read + b.write)
            .max()
            .unwrap_or(0);
        let l1_busiest = op.unit_bytes.iter().map(|(_, b)| b.l1).max().unwrap_or(0);
        let moves = |b: &tt_kernels::profile_mode::OpBytes| b.reads + b.writes;
        let busiest_of = |f: fn(&tt_kernels::profile_mode::OpBytes) -> u64| {
            op.unit_bytes.iter().map(|(_, b)| f(b)).max().unwrap_or(0)
        };
        let mut row = OpRow {
            index,
            label: op.label.to_string(),
            what: op.what.to_string(),
            section: op.section.to_string(),
            sections_crossed: op.sections_crossed,
            units: lens.iter().filter(|&&n| n > 0).count(),
            entries: lens.iter().sum(),
            entries_busiest: lens.iter().copied().max().unwrap_or(0),
            programs: op.cost.programs,
            programs_busiest: op.cost.programs_busiest,
            program_bytes: op.cost.program_bytes,
            program_bytes_busiest: op.cost.program_bytes_busiest,
            barrier: op.barrier,
            gddr_read: op.bytes.read,
            gddr_write: op.bytes.write,
            gddr_read_distinct: op.distinct[0],
            gddr_write_distinct: op.distinct[1],
            reuse: op.reuse,
            hidden: op.bytes.hidden,
            traffic: op.traffic,
            made_by: op.made_by.clone(),
            products: op.products.clone(),
            channels: core::array::from_fn(|c| {
                let bytes: u64 = op.bytes.endpoint[c].iter().sum();
                (
                    u64::from(op.bytes.channel_reads[c]),
                    bytes + op.bytes.channel_writes[c],
                )
            }),
            pieces: [
                |b: &tt_kernels::profile_mode::OpBytes| u64::from(b.launches),
                |b: &tt_kernels::profile_mode::OpBytes| u64::from(b.batches),
                |b: &tt_kernels::profile_mode::OpBytes| b.products,
            ]
            .map(|f| (f(&op.bytes), busiest_of(f))),
            reads: op.bytes.reads,
            reads_64: op.bytes.sizes[0],
            program_reads: op.bytes.program_reads,
            program_read_bytes: op.bytes.program_bytes,
            load: tt_kernels::profile_mode::entries::Entries::of(&op.unit_bytes, op.entries.len()),
            l1_bytes: op.bytes.l1,
            unit_bytes_busiest: busiest,
            l1_bytes_busiest: l1_busiest,
            moves: op.unit_bytes.iter().map(|(_, b)| moves(b)).sum(),
            moves_busiest: busiest_of(moves),
            listed: op.unit_bytes.iter().map(|(_, b)| b.listed).sum(),
            listed_busiest: busiest_of(|b| b.listed),
            copies: op.unit_bytes.iter().map(|(_, b)| b.copies).sum(),
            copies_busiest: busiest_of(|b| b.copies),
            flops: op.cost.flops,
            flop_phases: op.cost.flop_phases,
            sfpu_flops: op.cost.sfpu_flops,
            stamps: op.stamps[0],
            est_us: 0.0,
        };
        row.est_us = cost.op_us(&row);
        row
    }

    fn json(&self) -> serde_json::Value {
        let mut v = serde_json::json!({
            "index": self.index,
            "label": self.label,
            "what": self.what,
            "units": self.units,
            "entries": self.entries,
            "entries_busiest": self.entries_busiest,
            "programs": self.programs,
            "programs_busiest": self.programs_busiest,
            "program_bytes": self.program_bytes,
            "program_bytes_busiest": self.program_bytes_busiest,
            "barrier": self.barrier,
            "gddr_read": self.gddr_read,
            "gddr_write": self.gddr_write,
            "gddr_read_distinct": self.gddr_read_distinct,
            "gddr_write_distinct": self.gddr_write_distinct,
            "reads": self.reads,
            "reads_64": self.reads_64,
            "program_reads": self.program_reads,
            "program_read_bytes": self.program_read_bytes,
            "load": load_json(&self.load),
            "l1_bytes": self.l1_bytes,
            "unit_bytes_busiest": self.unit_bytes_busiest,
            "l1_bytes_busiest": self.l1_bytes_busiest,
            "moves": self.moves,
            "moves_busiest": self.moves_busiest,
            "listed": self.listed,
            "listed_busiest": self.listed_busiest,
            "copies": self.copies,
            "copies_busiest": self.copies_busiest,
            "flops": self.flops,
            "flop_phases": self.flop_phases,
            "sfpu_flops": self.sfpu_flops,
            "stamps": self.stamps,
            "est_us": (self.est_us * 1e3).round() / 1e3,
        });
        let rival = |r: &Option<tt_kernels::tensor::Rival>| {
            r.map(|r| serde_json::json!({"block": r.block, "chunks": r.chunks, "model_us": r.model_ns as f64 / 1e3}))
        };
        v["products"] = self
            .products
            .iter()
            .map(|p| {
                serde_json::json!({
                    "tiles": p.tiles,
                    "items": p.items,
                    "units": p.units,
                    "form": p.form,
                    "block": p.block,
                    "chunks": p.chunks,
                    "jobs": p.jobs,
                    "by": p.by.to_string(),
                    "model_us": p.model_ns.map(|n| n as f64 / 1e3),
                    "tied": p.tied,
                    "fewest": rival(&p.fewest),
                    "next": rival(&p.next),
                })
            })
            .collect();
        v["read_addresses"] = serde_json::json!(self.reuse.addresses);
        v["hottest_reads"] = serde_json::json!(self.reuse.hottest);
        v["hottest_bytes"] = serde_json::json!(self.reuse.hottest_bytes);
        v["hottest_channel"] = serde_json::json!(self.reuse.hottest_channel);
        // Moves at rows an index on the card chooses: in no figure by address or channel.
        v["addresses_not_known"] = serde_json::json!({
            "reads": self.hidden.reads,
            "read": self.hidden.read,
            "writes": self.hidden.writes,
            "write": self.hidden.write,
        });
        v["read_back"] = serde_json::json!(self.reuse.read_back);
        // By source, in `traffic::Source::ALL`'s order: [first read in the op, read again].
        v["read_from"] = serde_json::json!(self.traffic.read);
        v["written_unread"] = serde_json::json!(self.traffic.unread);
        // Second reads: products on other units, on the same unit, everything else.
        v["read_again"] = serde_json::json!(self.traffic.again_parts().map(|p| p.1));
        // By `Traffic::written_parts`.
        v["written_to"] = serde_json::json!(self.traffic.written_parts().map(|p| p.1));
        v["picked_made"] = serde_json::json!(self.traffic.picked_made);
        // Each op whose values it reads: its index, the bytes read once and again.
        v["made_by"] = serde_json::json!(self.made_by);
        v["channel_reads"] = serde_json::json!(self.channels.map(|c| c.0));
        v["channel_bytes"] = serde_json::json!(self.channels.map(|c| c.1));
        v["launches"] = serde_json::json!(self.pieces[0]);
        v["batches"] = serde_json::json!(self.pieces[1]);
        v["tile_products"] = serde_json::json!(self.pieces[2]);
        if !self.section.is_empty() {
            v["section"] = serde_json::json!(self.section);
            v["sections_crossed"] = serde_json::json!(self.sections_crossed);
        }
        v
    }
}

/// Entry slots by core and kind, those there are.
fn kinds_json(kinds: &tt_kernels::profile_mode::entries::Kinds) -> serde_json::Value {
    use tt_kernels::profile_mode::entries::{Core, Kind};
    let mut v = serde_json::json!({});
    for (c, slots) in Core::ALL.into_iter().zip(kinds) {
        for (k, &n) in Kind::ALL.into_iter().zip(slots).filter(|(_, &n)| n > 0) {
            v[c.name()][k.name()] = n.into();
        }
    }
    v
}

/// An op's [`tt_kernels::profile_mode::entries::Entries`]: entry slots of both cores and of each,
/// and what each core runs with its records expanded, as `[total, busiest unit, median unit]` over
/// `units` (a mean is the total over those); and the slots by kind, in all and on the busiest unit.
fn load_json(e: &tt_kernels::profile_mode::entries::Entries) -> serde_json::Value {
    let share = |s: &tt_kernels::profile_mode::entries::Share| {
        serde_json::json!([s.total, s.max, s.median])
    };
    serde_json::json!({
        "units": e.units,
        "used": e.used,
        "all": share(&e.all),
        "b": share(&e.core[0]),
        "nc": share(&e.core[1]),
        "b_run": share(&e.steps[0]),
        "nc_run": share(&e.steps[1]),
        "kinds": kinds_json(&e.kinds),
        "kinds_busiest": kinds_json(&e.kinds_busiest),
        "soft": Soft::ALL
            .iter()
            .zip(&e.soft)
            .map(|(s, n)| (s.name().to_string(), share(n)))
            .collect::<serde_json::Map<_, _>>(),
    })
}

/// A trace's path through its entries ([`tt_kernels::profile_mode::entries::Path`]), `[busiest,
/// mean]` of each count, and the op labels whose uneven shares add the most to it.
fn path_json(rows: &[OpRow]) -> serde_json::Value {
    use tt_kernels::profile_mode::entries::Path;
    let all = || rows.iter().map(|r| &r.load);
    let pair = |p: Path| serde_json::json!([p.busiest, p.mean.round()]);
    let mut by: std::collections::BTreeMap<(&str, &str), (usize, Path)> = Default::default();
    for r in rows {
        let (n, p) = by.entry((r.label.as_str(), r.what.as_str())).or_default();
        let one = Path::of([&r.load].into_iter(), |e| e.all);
        *n += 1;
        p.busiest += one.busiest;
        p.mean += one.mean;
    }
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by(|a, b| b.1 .1.uneven().total_cmp(&a.1 .1.uneven()));
    serde_json::json!({
        "all": pair(Path::of(all(), |e| e.all)),
        "b": pair(Path::of(all(), |e| e.core[0])),
        "nc": pair(Path::of(all(), |e| e.core[1])),
        "b_run": pair(Path::of(all(), |e| e.steps[0])),
        "nc_run": pair(Path::of(all(), |e| e.steps[1])),
        "uneven": by.iter().take(20).map(|((label, what), (n, p))| serde_json::json!({
            "label": label,
            "what": what,
            "ops": n,
            "busiest": p.busiest,
            "mean": p.mean.round(),
        })).collect::<Vec<_>>(),
    })
}

/// One trace of a plan, as a model's generator names it.
pub struct TracePlan {
    pub name: String,
    /// Its number in its session's startup records (`burn_tt::TracedInference::record_id`);
    /// `None` on a device of several sessions, whose records are not joined.
    pub id: Option<u64>,
    pub ops: Vec<burn_tt::OpRecord>,
    pub footprint: Vec<Option<tt_kernels::trace::UnitFootprint>>,
}

impl TracePlan {
    /// `cost`'s estimate of one replay, barriers included (a plan's `est_us`).
    pub fn est_us(&self, cost: &CostModel) -> f64 {
        let ops = self.ops.iter().enumerate();
        ops.map(|(i, op)| OpRow::of(i, op, cost).est_us).sum()
    }
}

/// The capture notes of a build (`startup::Note`s whose label begins `capture refused` or is
/// `capture spread`), each with the trace whose capture met it: the next `capture <name>` note
/// after it (a generator notes a capture once it is done).
fn capture_notes(report: &burn_tt::startup::Report) -> Vec<(Option<String>, String, String)> {
    let mut out = Vec::new();
    let mut pending: Vec<(String, String)> = Vec::new();
    for n in &report.notes {
        if n.label.starts_with("capture refused") || n.label == "capture spread" {
            pending.push((n.label.clone(), n.detail.clone()));
        } else if let Some(name) = n.label.strip_prefix("capture ") {
            for (l, d) in pending.drain(..) {
                out.push((Some(name.to_string()), l, d));
            }
        }
    }
    out.extend(pending.into_iter().map(|(l, d)| (None, l, d)));
    out
}

/// A file name for a trace name (`Chunk { c: 8, len: 64 }` -> `chunk_c_8_len_64`).
pub fn trace_file_name(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    out.trim_end_matches('_').to_string()
}

/// The directory a plan's reports go to: `TT_PLAN_DIR` (which `cargo xtask plan` sets to
/// `target/plan/<run>`), or `target/plan/<seconds>` under the workspace.
pub fn plan_dir() -> std::path::PathBuf {
    match std::env::var_os("TT_PLAN_DIR") {
        Some(d) => d.into(),
        None => {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/plan")
                .join(secs.to_string())
        }
    }
}

/// Write a plan: one JSON a trace, `<dir>/<trace>.json`, and `<dir>/plan.json` with the build's
/// totals, its block choices and the questions it left unanswered. Returns the files written.
pub fn write_plan(
    dir: &std::path::Path,
    bench: &str,
    traces: &[TracePlan],
    report: &burn_tt::startup::Report,
    cost: &CostModel,
) -> std::io::Result<Vec<std::path::PathBuf>> {
    use serde_json::json;
    std::fs::create_dir_all(dir)?;
    let notes = capture_notes(report);
    let mut written = Vec::new();
    let mut totals = Vec::new();
    for t in traces {
        let rows: Vec<OpRow> = t
            .ops
            .iter()
            .enumerate()
            .map(|(i, op)| OpRow::of(i, op, cost))
            .collect();
        // The stored records of the trace, a card's each (a plan pass is recorded unstored
        // first): card 0's first, whose thread is the device's (`burn-tt tt:N`); a second card's
        // is `mesh card 1`'s, under the same number.
        let stored: Vec<&burn_tt::startup::TraceRecord> = report
            .traces
            .iter()
            .filter(|r| Some(r.trace) == t.id && !r.pass.contains("unstored"))
            .collect();
        let record = stored
            .iter()
            .find(|r| !r.thread.starts_with("mesh card"))
            .or(stored.first())
            .copied();
        let cards: Vec<serde_json::Value> = stored
            .iter()
            .map(|r| {
                json!({
                    "thread": r.thread,
                    "pass": r.pass,
                    "digest": r.digest.map(|d| format!("{d:016x}")),
                    "units": r.units,
                    "entries": r.entries,
                    "entries_max": r.entries_max,
                    "top_level": r.top_level,
                    "gddr_bytes": r.gddr_bytes,
                    "programs_max": r.programs_max,
                })
            })
            .collect();
        // Each unit's slots by core and kind, summed over the ops: what its `entries` hold less its
        // own stream's padding and closing wait.
        let mut kinds =
            vec![tt_kernels::profile_mode::entries::Kinds::default(); t.footprint.len()];
        for (u, b) in t.ops.iter().flat_map(|op| &op.unit_bytes) {
            if let Some(k) = kinds.get_mut(usize::from(*u)) {
                tt_kernels::profile_mode::entries::add(k, b);
            }
        }
        let units: Vec<serde_json::Value> = t
            .footprint
            .iter()
            .enumerate()
            .filter_map(|(u, f)| f.as_ref().map(|f| (u, f)))
            .map(|(u, f)| {
                let counted = kinds[u].iter().flatten().sum::<u64>();
                json!({
                    "unit": u,
                    "entries": f.stream.entries,
                    "padding": f.stream.padding,
                    "in_no_op": i64::from(f.stream.entries)
                        - i64::from(f.top_level_padding)
                        - i64::from(f.closing_entries)
                        - counted as i64,
                    "kinds": kinds_json(&kinds[u]),
                    "top_level_entries": f.top_level_entries,
                    "top_level_padding": f.top_level_padding,
                    "closing_entries": f.closing_entries,
                    "gddr_bytes": f.gddr_bytes,
                    "program_store_bytes": f.program_store_bytes,
                    "programs": f.programs,
                    "program_bytes": f.program_bytes,
                    "cache_held_bytes": f.cache_held_bytes,
                    "cache_bytes": f.cache_bytes,
                    "stream_restores": f.stream_restores,
                    "stream_restore_bytes": f.stream_restore_bytes,
                    "store_by_residue_bytes": f.store_by_residue_bytes,
                    "store_by_hash_bytes": f.store_by_hash_bytes,
                })
            })
            .collect();
        // Slots the streams hold that no op was counted with: none, or the kinds miss something.
        let in_no_op: i64 = units.iter().filter_map(|u| u["in_no_op"].as_i64()).sum();
        let held_max = t
            .footprint
            .iter()
            .flatten()
            .map(|f| (f.cache_held_bytes, f.cache_bytes))
            .max()
            .unwrap_or_default();
        let est: f64 = rows.iter().map(|r| r.est_us).sum();
        let sum = |f: fn(&OpRow) -> u64| rows.iter().map(f).sum::<u64>();
        let my_notes: Vec<serde_json::Value> = notes
            .iter()
            .filter(|(n, _, _)| n.as_deref() == Some(t.name.as_str()))
            .map(|(_, l, d)| json!({ "kind": l, "detail": d }))
            .collect();
        // What the program stores would hold keyed by hash once across the card's units.
        let store_by_hash_card: u64 = {
            let mut seen = std::collections::HashSet::new();
            t.footprint
                .iter()
                .flatten()
                .flat_map(|f| &f.store_hashes)
                .filter(|(h, _)| seen.insert(*h))
                .map(|&(_, b)| u64::from(b))
                .sum()
        };
        let summary = json!({
            "trace": t.name,
            "id": t.id,
            "digest": record.and_then(|r| r.digest).map(|d| format!("{d:016x}")),
            "pass": record.map(|r| r.pass),
            "ops": rows.len(),
            "units": record.map(|r| r.units),
            "entries": record.map(|r| r.entries),
            "entries_max": record.map(|r| r.entries_max),
            "padding": record.map(|r| r.padding),
            "in_no_op": in_no_op,
            "top_level": record.map(|r| r.top_level),
            "gddr_bytes": record.map(|r| r.gddr_bytes),
            "program_store_bytes": record.map(|r| r.program_store_bytes),
            "gddr_free": record.map(|r| r.gddr_free),
            "entries_by_label": entries_by_label(&rows),
            "programs_max": record.map(|r| r.programs_max),
            "cache_held_bytes_max": held_max.0,
            "cache_bytes": held_max.1,
            // Program copies in the streams of a trace whose programs outgrow a unit's cache
            // (`Session::set_program_segments`): summed over units.
            "stream_restores": t.footprint.iter().flatten().map(|f| u64::from(f.stream_restores)).sum::<u64>(),
            "stream_restore_bytes": t.footprint.iter().flatten().map(|f| f.stream_restore_bytes).sum::<u64>(),
                    // What the program stores would hold keyed by `(hash, address % 64)` a unit, and by hash a
            // unit.
            "store_by_residue_bytes": t.footprint.iter().flatten().map(|f| f.store_by_residue_bytes).sum::<u64>(),
            "store_by_hash_bytes": t.footprint.iter().flatten().map(|f| f.store_by_hash_bytes).sum::<u64>(),
            "store_by_hash_card_bytes": store_by_hash_card,
                    "entry_path": path_json(&rows),
                    "gddr_read": sum(|r| r.gddr_read),
            "gddr_read_distinct": sum(|r| r.gddr_read_distinct),
            "gddr_write_distinct": sum(|r| r.gddr_write_distinct),
            "gddr_write": sum(|r| r.gddr_write),
            "traffic": traffic_json(&rows),
            "layers": layers_json(&rows),
            "l1_bytes": sum(|r| r.l1_bytes),
            "flops": sum(|r| r.flops),
            "barriers": rows.iter().filter(|r| r.barrier).count(),
            "est_us": (est * 1e3).round() / 1e3,
            "notes": my_notes,
        });
        let mut doc = summary.clone();
        doc["cards"] = json!(cards);
        doc["cost_model"] = json!(cost.describe());
        doc["footprint"] = json!(units);
        doc["op_rows"] = json!(rows.iter().map(OpRow::json).collect::<Vec<_>>());
        if rows.iter().any(|r| !r.section.is_empty()) {
            doc["sections"] = sections_json(&rows);
        }
        let path = dir.join(format!("{}.json", trace_file_name(&t.name)));
        std::fs::write(&path, serde_json::to_string_pretty(&doc)? + "\n")?;
        written.push(path);
        totals.push(summary);
    }
    let unanswered: Vec<String> = tt_kernels::tensor::unanswered_questions()
        .iter()
        .map(|q| format!("{q:?}"))
        .collect();
    let orphans: Vec<serde_json::Value> = notes
        .iter()
        .filter(|(n, _, _)| n.is_none())
        .map(|(_, l, d)| json!({ "kind": l, "detail": d }))
        .collect();
    let plan = json!({
        "bench": bench,
        "git": crate::bench::git_sha(),
        "fixture": tt_dummy::Fixture::from_env().map(|f| f.source).unwrap_or_default(),
        "block_cache": report.block_cache.as_ref().map(|c| json!({
            "fingerprint": c.fingerprint,
            "pinned": c.pinned,
            "path": c.path.display().to_string(),
            "read": c.read,
            "kept": c.kept,
        })),
        "unanswered_questions": unanswered,
        "notes_without_a_trace": orphans,
        "cost_model": cost.describe(),
        "traces": totals,
    });
    let path = dir.join("plan.json");
    std::fs::write(&path, serde_json::to_string_pretty(&plan)? + "\n")?;
    written.push(path);
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prior prices an op by the longest of its busiest unit's entries (each by its core and
    /// kind, a record's expansion by its steps), its bytes and its arithmetic: an entry-bound op
    /// costs its entries whatever its bytes, a spread op its bytes.
    #[test]
    fn the_prior_takes_the_longest_of_entries_bytes_and_arithmetic() {
        use tt_kernels::profile_mode::entries::Share;
        let m = CostModel::prior();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} against {b}");
        close(m.op_us(&OpRow::default()), m.op_us);
        let (b, read, credit) = (Core::B as usize, Kind::Read as usize, Kind::Credit as usize);
        let mut entry_bound = OpRow::default();
        entry_bound.load.kinds_busiest[b][read] = 1000;
        entry_bound.load.kinds_busiest[b][credit] = 10;
        // 1,000 reads and 10 credits as slots; 500 more steps their records expand to.
        entry_bound.load.steps[b] = Share {
            total: 0,
            max: 1510,
            median: 0,
        };
        entry_bound.gddr_read = 1_000_000;
        let entries =
            1000.0 * m.slot_us[b][read] + 10.0 * m.slot_us[b][credit] + 500.0 * m.step_us[b];
        close(m.op_us(&entry_bound), m.op_us + entries);
        // The same entries moving a hundred times the bytes: its bytes now.
        let spread = OpRow {
            gddr_read: 100_000_000_000,
            ..entry_bound.clone()
        };
        close(m.op_us(&spread), m.op_us + 1e8 * m.card_kb_us);
        let set = CostModel::parse("op_us 1\nb.read 0.5\nb.steps 0\nb.credit 0", "a file").unwrap();
        close(set.op_us(&entry_bound), 1.0 + 500.0);
        assert!(CostModel::parse("b.nothing 1", "a file").is_err());
        assert!(CostModel::parse("soft.nothing 1", "a file").is_err());
        // The same entries with 40 of their tiles transposed as they are read: each costs the
        // mover's walk through the tile beyond its step, on the unit with the most of them.
        let rearranged = Soft::Rearranged as usize;
        let mut transposed = entry_bound.clone();
        transposed.load.soft[rearranged] = Share {
            total: 80,
            max: 40,
            median: 20,
        };
        close(
            m.op_us(&transposed),
            m.op_us + entries + 40.0 * m.soft_us[rearranged],
        );
        let set = CostModel::parse("soft.rearranged 2\nsoft.copied 1", "a file").unwrap();
        close(set.op_us(&transposed) - set.op_us(&entry_bound), 80.0);
        // Products on the SFPU at its own rate: a GFLOP there is milliseconds, not microseconds.
        let router = OpRow {
            flops: 1_000_000_000,
            sfpu_flops: 1_000_000_000,
            ..Default::default()
        };
        close(m.op_us(&router), m.op_us + 1e3 / m.sfpu_tflops);
        let matrix = OpRow {
            sfpu_flops: 0,
            ..router
        };
        close(m.op_us(&matrix), m.op_us + 1e3 / m.peak_tflops);
    }

    /// Rows charged to their sections and call sites: sums by section (costliest estimate first),
    /// the crossings counted, no section named `(no section)`.
    #[test]
    fn sections_sum_their_rows_and_rank_the_call_sites() {
        let row = |section: &str, label: &str, entries: u64, est_us: f64, crossed: u32| OpRow {
            section: section.into(),
            label: label.into(),
            entries,
            listed: 10 * entries,
            gddr_read: 100,
            gddr_write: 1,
            est_us,
            sections_crossed: crossed,
            ..Default::default()
        };
        let rows = [
            row("attn.qkv", "float_matmul", 4, 30.0, 0),
            row("router", "row_products", 1, 50.0, 0),
            row("attn.qkv", "float_mul", 2, 5.0, 1),
            row("", "float_add", 1, 1.0, 0),
        ];
        let v = sections_json(&rows);
        let by = v["by_section"].as_array().unwrap();
        let names: Vec<&str> = by.iter().map(|r| r["section"].as_str().unwrap()).collect();
        assert_eq!(names, ["router", "attn.qkv", "(no section)"]);
        assert_eq!(by[1]["ops"], 2);
        assert_eq!(by[1]["entries"], 6);
        assert_eq!(by[1]["listed"], 60);
        assert_eq!(by[1]["est_us"], 35.0);
        assert_eq!(by[1]["crossed"], 1);
        assert_eq!(by[1]["gddr_read"], 200);
        let first = |k: &str| {
            let s = &v[k][0];
            (
                s["section"].as_str().unwrap().to_string(),
                s["label"].as_str().unwrap().to_string(),
            )
        };
        assert_eq!(
            first("sites_by_est_us"),
            ("router".into(), "row_products".into())
        );
        assert_eq!(
            first("sites_by_entries"),
            ("attn.qkv".into(), "float_matmul".into())
        );
    }
}
