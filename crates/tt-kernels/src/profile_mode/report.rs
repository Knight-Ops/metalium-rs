//! The report as files: the summary, the table of ops and entries, and a Chrome trace.

use std::fmt::Write as _;

use super::attribute::OpTime;
use super::bytes::{CHANNELS, READ_SIZES};
use super::coverage::ThinCoverage;
use super::op_tables::{section_tables, words_pushed};
use super::reads::READ_BINS;
use super::samples::{OpInfo, TraceSamples};
use super::windows::WINDOW_EVENTS;
use super::{breakdown, entries, gbps, limits, mover, products, traffic, units, ProfileReport};

#[cfg(doc)]
use super::{attribute_entries, Detail};

impl ProfileReport {
    /// [`Detail::Full`]: every trace op's entries on unit 0 by kind, one line a kind, averaged over
    /// the replays that stamped the op ([`attribute_entries`]). Microseconds a replay. Empty
    /// without full detail.
    pub fn entries_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunits\tsamples\tentry\tname\tcount\tus\tgap_us\n",
        );
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, op)) in t.ops.iter().zip(&t.by_op).enumerate() {
                let n = op.times.len();
                if n == 0 {
                    continue;
                }
                for (&kind, c) in &op.entries {
                    let _ = writeln!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{}\t{n}\t{kind:#x}\t{}\t{:.2}\t{:.3}\t{:.3}",
                        o.label,
                        o.what,
                        o.units,
                        crate::profile::op_name(kind),
                        c.count as f64 / n as f64,
                        self.us(c.cycles) / n as f64,
                        self.us(c.gap) / n as f64,
                    );
                }
            }
        }
        out
    }

    /// The report as markdown: eager ops by label, then each trace by label and its costliest ops.
    /// `name` names a trace by its session id.
    pub fn summary(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Device profile\n\nTile clock {:.1} ticks/us. Times are on the card, from the data \
             movers' timestamps on unit 0 (`tt_kernels::profile_mode`).\n",
            self.ticks_per_us
        );
        self.readback_lines(&mut out, name);
        if !self.eager.is_empty() {
            let total: u64 = self.eager.iter().map(|s| s.time.span).sum();
            let _ = writeln!(
                out,
                "## Eager ops\n\n{} ops, {:.1} ms on the card, each timed alone.\n",
                self.eager.len(),
                self.us(total) / 1e3
            );
            self.breakdown_table(
                &mut out,
                self.eager
                    .iter()
                    .map(|s| (s.label, breakdown::Breakdown::of(&s.time), 1)),
            );
            out.push('\n');
        }
        if !self.eager_overflowed.is_empty() {
            let _ = writeln!(
                out,
                "Eager ops whose stamps outran a unit's buffer, not attributed: {}.\n",
                self.eager_overflowed
                    .iter()
                    .map(|(l, n)| format!("`{l}` x{n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        let thin = self.thin_coverage();
        for (&id, t) in &self.traces {
            let thin = thin.iter().find(|c| c.trace == id);
            self.trace_summary(&mut out, id, t, thin, name);
        }
        out.push_str(&self.waits_summary(name));
        if let Some(release) = self.release_summary(name) {
            out.push_str(&release);
        }
        out
    }

    /// Trace `t`'s part of the summary. `thin` is what too few replays leave uncovered of it.
    fn trace_summary(
        &self,
        out: &mut String,
        id: u64,
        t: &TraceSamples,
        thin: Option<&ThinCoverage>,
        name: &dyn Fn(u64) -> String,
    ) {
        let medians = t.medians();
        let sum = t.covered_spans();
        let _ = writeln!(out, "## Trace {}\n", name(id));
        self.coverage_lines(out, t, sum);
        let _ = writeln!(
            out,
            "{} ops, {} replays ({} overflowed, {} of them timed on unit 0 \
             alone), {} ops covered; {:.1} us a replay (the covered ops' median spans, \
             summed).\n",
            t.ops.len(),
            t.replays,
            t.overflowed,
            t.spans_only,
            t.covered(),
            self.us(sum)
        );
        let _ = writeln!(
            out,
            "Windows sized from at most {} stamps for the whole trace on its busiest unit \
             (largest op {}), {WINDOW_EVENTS} a window. Units' replays whose barriers did not \
             line up: {}.\n",
            t.stamps.iter().sum::<u32>(),
            t.stamps.iter().max().copied().unwrap_or(0),
            t.unit_mismatches,
        );
        if let Some(thin) = thin {
            let _ = writeln!(out, "**Warning: {thin}**\n");
        }
        self.traffic_line(out, t);
        self.reads_line(out, t);
        self.wall_lines(out, t, sum);
        self.layers_table(out, t);
        let parts = t.breakdowns();
        self.breakdown_table(
            out,
            t.ops
                .iter()
                .zip(&parts)
                .zip(&t.by_op)
                .filter_map(|((o, b), op)| Some((o.label, (*b)?, op.times.len()))),
        );
        self.left_out_line(
            out,
            t,
            "the table above and the parts and kernel tables below",
        );
        self.pieces_table(out, t);
        self.plans_table(out, t);
        self.units_table(out, t, self.replay_wall_us(id));
        self.reloads_table(out, t, name);
        self.phases_table(out, t);
        self.entries_table(out, t);
        self.traffic_table(out, t);
        self.pairs_table(out, t);
        self.limits_table(out, t);
        self.mover_table(out, t);
        self.channels_table(out, t);
        self.hot_table(out, t);
        self.copies_table(out, t);
        self.rereads_table(out, t);
        self.hidden_table(out, t);
        self.sizes_table(out, t);
        let spans: Vec<Option<u64>> = medians.iter().map(|m| m.as_ref().map(|m| m.span)).collect();
        section_tables(out, &t.ops, &spans, |c| self.us(c));
        self.bytes_tables(out, t, &medians);
        self.floor_table(out, t, &medians);
        self.reads_table(out, t, &medians);
        self.tails_table(out, t, &medians);
        self.skew_table(out, t);
        self.products_table(out, t, &medians);
        self.push_table(out, t);
        self.left_out_line(
            out,
            t,
            "the math role's table above (push, push-bound, drain)",
        );
        self.pipeline_table(out, t);
        self.counter_table(out, t);
        self.costliest_table(out, t, &medians);
        out.push('\n');
    }

    /// The covered ops that take longest.
    fn costliest_table(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        let mut top: Vec<(usize, &OpTime)> = medians
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.as_ref().map(|m| (i, m)))
            .collect();
        top.sort_by_key(|(_, m)| std::cmp::Reverse(m.span));
        let _ = writeln!(
            out,
            "\nCostliest ops:\n\n| op | label | what | units | us | barrier | kernels | control | fetch | writer | prefetch | not stamped |\n|--:|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        for (i, m) in top.into_iter().take(25) {
            let o = &t.ops[i];
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
                o.label,
                o.what,
                o.units,
                self.us(m.span),
                self.us(m.barrier),
                self.us(m.kernels),
                self.us(m.control),
                self.us(m.fetch),
                self.us(m.writer),
                self.us(m.prefetch),
                self.us(m.data)
            );
        }
    }

    /// Every op, one line each, tab-separated: eager ops in order, then each trace's ops by index
    /// (medians over their samples). Microseconds.
    pub fn tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunits\tsamples\tspan_us\tbarrier_us\tkernels_us\tcontrol_us\tdata_us\tother_us\tread_bytes\twrite_bytes\treads\twrites\ta_bytes\tb_bytes\tgbps\tfetch_us\twriter_us\tahead_bytes\tprefetch_us\tpush_us\tdrain_us\tpush_words\tcard_read_bytes\tcard_read_gbps\tpoke_us\tlaunch_us\tcb_us\tpair_start_us\tpatch_us\tread_ahead_us\tcredit_us",
        );
        for p in breakdown::Part::ALL {
            let _ = write!(out, "\tpart_{}_us", p.name());
        }
        out.push_str("\tflops\tflop_phases");
        for l in limits::Limit::ALL {
            let _ = write!(out, "\tlimit_{}_us", l.name());
        }
        out.push_str("\tbest_us\tbest_limit\tdistinct_read_bytes\tdistinct_write_bytes");
        for s in READ_SIZES {
            let _ = write!(out, "\treads_to_{s}");
        }
        out.push_str("\tl1_reads\tpeer_reads\tpeer_bytes\tprogram_reads\tprogram_bytes");
        out.push_str("\tentries\tentries_busiest\tentries_median\tentries_mean");
        out.push_str(
            "\teffective_units\tidle_pct\tother_card_pct\tunused_pct\tuneven_pct\tslowest_had",
        );
        for c in entries::Core::ALL {
            let c = c.name();
            let _ = write!(
                out,
                "\t{c}_entries_busiest\t{c}_entries_mean\t{c}_run_busiest\t{c}_run_mean"
            );
            for k in entries::Kind::ALL {
                let _ = write!(out, "\t{c}_{}_busiest", k.name());
            }
        }
        out.push_str(
            "\tread_addresses\thottest_reads\thottest_bytes\thottest_channel\tread_back_bytes",
        );
        for c in 0..CHANNELS {
            let _ = write!(out, "\tch{c}_reads");
        }
        out.push_str("\tlaunches\tbatches\ttile_products\tslowest_unit\tslowest_work_us");
        out.push_str("\tslowest_best_us\tslowest_best_limit\tslowest_pieces\tslowest_products");
        out.push_str("\tproducts_modelled_us\tproducts");
        out.push_str("\thidden_reads\thidden_read_bytes\thidden_writes\thidden_write_bytes");
        out.push_str("\tmover_us\tread_before_bytes\tread_earlier_bytes\tread_itself_bytes");
        out.push_str(
            "\tread_carried_bytes\tread_constant_bytes\tread_again_bytes\twritten_unread_bytes",
        );
        out.push_str("\tdropped_stamps\tdropped_us\ttimed");
        out.push('\n');
        // The math role's totals: an eager op's on its longest unit, a trace op's on its slowest.
        let mut row = |source: &str,
                       i: usize,
                       o: &OpInfo,
                       parts: &breakdown::Breakdown,
                       n: usize,
                       t: &OpTime,
                       (push, drain, words): (u64, u64, u64),
                       issued: Option<u64>,
                       used: Option<&units::Use>,
                       whole: bool| {
            let b = &o.bytes;
            let (issued, issued_gbps) = match issued {
                Some(i) => (i.to_string(), format!("{:.1}", gbps(i, self.us(t.span)))),
                None => (String::new(), String::new()),
            };
            let _ = write!(
                out,
                "{source}\t{i}\t{}\t{}\t{}\t{n}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{issued}\t{issued_gbps}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}",
                o.label,
                o.what,
                o.units,
                self.us(t.span),
                self.us(t.barrier),
                self.us(t.kernels),
                self.us(t.control),
                self.us(t.data),
                self.us(t.other),
                b.read,
                b.write,
                b.reads,
                b.writes,
                b.a,
                b.b,
                gbps(b.read + b.write - b.ahead, self.us(t.span)),
                self.us(t.fetch),
                self.us(t.writer),
                b.ahead,
                self.us(t.prefetch),
                self.us(push),
                self.us(drain),
                words_pushed(push, words),
                self.us(t.poke),
                self.us(t.launch),
                self.us(t.cb),
                self.us(t.pair_start),
                self.us(t.patch),
                self.us(t.read_ahead),
                self.us(t.credit),
            );
            for p in parts.parts {
                let _ = write!(out, "\t{:.3}", self.us(p));
            }
            let _ = write!(out, "\t{}\t{}", o.flops, o.flop_phases);
            let l = limits::Limits::of(o, self.ticks_per_us);
            for us in l.us {
                let _ = write!(out, "\t{us:.3}");
            }
            let (limit, best) = l.best().map_or(("", 0.0), |(l, us)| (l.name(), us));
            let _ = write!(
                out,
                "\t{best:.3}\t{limit}\t{}\t{}",
                o.distinct_read, o.distinct_write
            );
            for n in b.sizes {
                let _ = write!(out, "\t{n}");
            }
            let _ = write!(
                out,
                "\t{}\t{}\t{}\t{}\t{}",
                b.l1_reads, b.peer_reads, b.peer_bytes, b.program_reads, b.program_bytes
            );
            let e = &o.load;
            let _ = write!(
                out,
                "\t{}\t{}\t{}\t{:.1}",
                e.all.total,
                e.all.max,
                e.all.median,
                e.mean(&e.all)
            );
            match used {
                Some(u) => {
                    let there = (u.span as f64 * f64::from(u.units)).max(1.0);
                    let _ = write!(out, "\t{:.2}", u.effective);
                    for x in [u.idle, u.other_card, u.unused, u.uneven] {
                        let _ = write!(out, "\t{:.2}", 100.0 * x / there);
                    }
                    let _ = write!(out, "\t{}", u.cause.name());
                }
                None => out.push_str("\t\t\t\t\t\t"),
            }
            for c in entries::Core::ALL {
                let (held, run) = (&e.core[c as usize], &e.steps[c as usize]);
                let _ = write!(
                    out,
                    "\t{}\t{:.1}\t{}\t{:.1}",
                    held.max,
                    e.mean(held),
                    run.max,
                    e.mean(run)
                );
                for n in e.kinds_busiest[c as usize] {
                    let _ = write!(out, "\t{n}");
                }
            }
            let r = &o.reuse;
            let _ = write!(
                out,
                "\t{}\t{}\t{}\t{}\t{}",
                r.addresses, r.hottest, r.hottest_bytes, r.hottest_channel, r.read_back
            );
            for n in b.channel_reads {
                let _ = write!(out, "\t{n}");
            }
            let _ = write!(out, "\t{}\t{}\t{}", b.launches, b.batches, b.products);
            match used.map(|u| (u, units::Slowest::of(o, u, self.ticks_per_us))) {
                Some((u, s)) => {
                    let (limit, best) = s.best();
                    let _ = write!(
                        out,
                        "\t{}\t{:.3}\t{best:.3}\t{}\t{}\t{}",
                        u.slowest,
                        self.us(u.slowest_work),
                        limit.name(),
                        s.pieces,
                        s.products
                    );
                }
                None => out.push_str("\t\t\t\t\t\t"),
            }
            let modelled = products::modelled_us(o).map_or(String::new(), |us| format!("{us:.3}"));
            let _ = write!(out, "\t{modelled}\t{}", products::names(o));
            let h = &b.hidden;
            let _ = write!(out, "\t{}\t{}\t{}\t{}", h.reads, h.read, h.writes, h.write);
            let _ = write!(out, "\t{:.3}", self.us(mover::cycles(&mover::busiest(o))));
            {
                use traffic::Source as S;
                for s in [S::Before, S::Earlier, S::Itself, S::Carried, S::Constant] {
                    let _ = write!(out, "\t{}", o.traffic.read[s as usize].iter().sum::<u64>());
                }
                let again: u64 = o.traffic.read.iter().map(|r| r[1]).sum();
                let _ = write!(out, "\t{again}\t{}", o.traffic.unread);
            }
            // Stamps the attribution dropped (`OpTime::unmatched`): the time between a repeated
            // begin and its first, or of an end with nothing open, is in no part, so it is in the
            // remainder.
            let _ = write!(out, "\t{}\t{:.3}", t.unmatched, self.us(t.dropped));
            // `whole`: timed by its barriers alone (`OpSamples::whole`), its span and nothing of
            // its parts; `parts` otherwise.
            out.push_str(if whole { "\twhole\n" } else { "\tparts\n" });
        };
        for (i, s) in self.eager.iter().enumerate() {
            let totals = (s.time.push, s.time.drain, s.time.words);
            row(
                "eager",
                i,
                &OpInfo {
                    label: s.label,
                    what: s.what,
                    ..OpInfo::default()
                },
                &breakdown::Breakdown::of(&s.time),
                1,
                &s.time,
                totals,
                None,
                None,
                false,
            );
        }
        for (&id, t) in &self.traces {
            let source = name(id);
            let units = t.unit_medians();
            let reads = t.read_medians();
            let parts = t.breakdowns();
            let uses = t.uses();
            let whole = t.whole_medians();
            for (i, (o, m)) in t.ops.iter().zip(t.medians()).enumerate() {
                if let Some(span) = whole[i] {
                    let time = OpTime {
                        span,
                        ..OpTime::default()
                    };
                    let n = t.by_op[i].whole.len();
                    let parts = breakdown::Breakdown::default();
                    row(&source, i, o, &parts, n, &time, (0, 0, 0), None, None, true);
                }
                if let (Some(m), Some(parts)) = (m, &parts[i]) {
                    let totals = units[i]
                        .iter()
                        .max_by_key(|u| (u.work, u.unit))
                        .map_or((m.push, m.drain, m.words), |u| (u.push, u.drain, u.words));
                    row(
                        &source,
                        i,
                        o,
                        parts,
                        t.by_op[i].times.len(),
                        &m,
                        totals,
                        reads[i].map(|r| r.iter().sum()),
                        uses[i].as_ref(),
                        false,
                    );
                }
            }
        }
        out
    }

    /// A Perfetto/Chrome trace: eager ops one after another on one track, and each trace's ops one
    /// after another at their median spans on a track of its own, each span named by its label,
    /// with the card's GDDR read rate as a counter beside them ([`OpSamples::reads`](super::OpSamples::reads)).
    pub fn chrome_trace(&self, name: &dyn Fn(u64) -> String) -> String {
        type Op<'a> = (&'a str, &'a str, &'a OpTime, Option<[u64; READ_BINS]>);
        let mut events = Vec::new();
        let mut track = |pid: usize, title: &str, ops: Vec<Op<'_>>| {
            events.push(format!(
                "{{\"ph\":\"M\",\"pid\":{pid},\"name\":\"process_name\",\"args\":{{\"name\":{title:?}}}}}"
            ));
            let mut at = 0.0;
            for (label, what, t, reads) in ops {
                let dur = self.us(t.span);
                for (i, &b) in reads.iter().flatten().enumerate() {
                    let part = dur / READ_BINS as f64;
                    events.push(format!(
                        "{{\"ph\":\"C\",\"pid\":{pid},\"name\":\"GDDR reads\",\"ts\":{:.3},\"args\":{{\"GB/s\":{:.1}}}}}",
                        at + i as f64 * part,
                        gbps(b, part)
                    ));
                }
                events.push(format!(
                    "{{\"ph\":\"X\",\"pid\":{pid},\"tid\":0,\"name\":{label:?},\"ts\":{at:.3},\"dur\":{dur:.3},\"args\":{{\"what\":{what:?},\"barrier_us\":{:.3},\"kernels_us\":{:.3},\"control_us\":{:.3},\"fetch_us\":{:.3},\"writer_us\":{:.3},\"prefetch_us\":{:.3},\"data_us\":{:.3}}}}}",
                    self.us(t.barrier),
                    self.us(t.kernels),
                    self.us(t.control),
                    self.us(t.fetch),
                    self.us(t.writer),
                    self.us(t.prefetch),
                    self.us(t.data)
                ));
                at += dur;
            }
        };
        track(
            0,
            "eager ops",
            self.eager
                .iter()
                .map(|s| (s.label, s.what, &s.time, None))
                .collect(),
        );
        for (k, (&id, t)) in self.traces.iter().enumerate() {
            let medians = t.medians();
            let reads = t.read_medians();
            let ops = t
                .ops
                .iter()
                .zip(&medians)
                .zip(reads)
                .filter_map(|((o, m), r)| m.as_ref().map(|m| (o.label, o.what, m, r)))
                .collect();
            track(k + 1, &format!("trace {}", name(id)), ops);
        }
        format!(
            "{{\"displayTimeUnit\":\"ns\",\"traceEvents\":[{}]}}",
            events.join(",")
        )
    }
}
