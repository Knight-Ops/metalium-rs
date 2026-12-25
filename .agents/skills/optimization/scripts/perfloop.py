#!/usr/bin/env python3
"""perfloop: the performance loop's silicon runner and ledger (dev-only, standard library only).

One workload is one loop directory holding `loop.toml` (what to run, the configurations, floors,
probes, op classes and gate sets) and the ledgers this tool appends to:

- `runs.tsv`: every silicon run it made (benchmarks, ABBA arms, probes, profiles, gates);
- `dossiers.tsv`: one row a configuration a stall dossier.

Every command that touches a card holds the shared card lock (`[cards] lock`, `fcntl.flock`, the
same lock `flock(1)` takes) for its whole duration, resets the cards first and after any failed
run. A command whose configurations all name their `cards` (and `[cards] card_lock` and `pci` set)
holds that lock shared and each named card's own lock exclusive, and resets only those cards: a
one-card run beside another session's run on the other card (`/mnt/nvme/tt-lock.sh 0|1`). Gate
sets always hold every card. It runs silicon only through `cargo xtask bench` / `cargo xtask
silicon --release` (never a plain `cargo test`). Run it from the repository root of the checkout or worktree under test:

    python3 -I .agents/skills/optimization/scripts/perfloop.py --loop <dir> <command> ...

Commands:
  run <label> [--config C ...] [--env K=V ...] [--profile] [--purpose P]
        one benchmark run per configuration
  abba <label> --a "K=V ..." --b "K=V ..." [--config C ...] [--purpose P] [--full]
        B A per configuration, then A B only when the delta lies within [gates] ab_margin_ms of the
        kill or regression line (always with --full); prints the arms' means, the delta and the
        verdict. A is the control (today's default), B the candidate. Stops at the first failed run.
        Configurations default to [workload] default_configs, else all of them.
  dossier <label> [--config C ...] [--no-profile]
        the stall-dossier probe bundle: per configuration a baseline (with TT_PROBE_BARRIERS and
        TT_SPACE_REPORT=1), weights free (TT_PROBE_STREAM=skip), small ops free
        (TT_PROBE_FREE_OPS), then a TT_PROFILE_DETAIL=pipeline profile; then fw-size. Writes
        target/perfloop/<label>/dossier.md and appends to dossiers.tsv
  reduce-profile <profile dir> [--trace T]
        the class table and structural counters of one profile (no cards)
  gates <set> [--only NAME ...]
        a gate set from loop.toml, each gate under the lock; pass/fail into runs.tsv
  fw-size
        `cargo xtask fw-size`'s least room a set (no cards)
  status [-n N]
        the last runs and dossiers
"""

import argparse
import collections
import csv
import datetime as _dt
import fcntl
import io
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

RUN_COLUMNS = [
    "date", "run", "git", "config", "kind", "label", "arm", "purpose", "env", "step_ms", "p10",
    "p90", "n", "verdict", "log",
]
DOSSIER_COLUMNS = [
    "date", "git", "label", "config", "contract", "step_ms", "skip_ms", "free_ms", "floor_ms",
    "gap_ratio", "not_stream_ms", "not_stream_pct", "free_delta_pct", "ops", "stamped",
    "spans_ms", "barrier_pct", "control_pct", "bucket_c_pct", "small_pct", "median_op_us",
    "unstamped_ms", "imbalance_ms", "host_edge_ms", "exchange_us", "barriers", "space_programs",
    "fw_room_profile", "fw_room_release", "runs",
]


def die(msg):
    print(f"perfloop: {msg}", file=sys.stderr)
    sys.exit(2)


def now():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M")


class Loop:
    def __init__(self, loop_dir):
        self.root = Path.cwd()
        if not (self.root / "Cargo.toml").exists() or not (self.root / "xtask").is_dir():
            die("run from the repository root (the checkout or worktree under test)")
        self.dir = Path(loop_dir)
        if not self.dir.is_absolute():
            self.dir = self.root / self.dir
        cfg_path = self.dir / "loop.toml"
        if not cfg_path.exists():
            die(f"{cfg_path}: no loop.toml")
        with open(cfg_path, "rb") as f:
            self.cfg = tomllib.load(f)
        self.w = self.cfg["workload"]
        self.configs = self.cfg["configs"]
        self.lock_fd = None
        self.card_fds = []
        self.held = None  # the cards held alone, or None: every card

    # --- paths, environment, git ---------------------------------------------------------
    def resolve(self, v):
        """`@/x` is x under the repository root; `~` expands."""
        v = str(v)
        if v.startswith("@/"):
            return str(self.root / v[2:])
        return os.path.expanduser(v)

    def out_dir(self, label):
        d = self.root / "target" / "perfloop" / label
        d.mkdir(parents=True, exist_ok=True)
        return d

    def git(self):
        sha = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True,
                             text=True, cwd=self.root).stdout.strip()
        # The tool's own ledgers (runs.tsv, dossiers.tsv) change with every run: not a dirty tree.
        root = self.root.resolve()
        ledgers = {str(p.resolve().relative_to(root))
                   for p in (self.dir / "runs.tsv", self.dir / "dossiers.tsv")
                   if p.resolve().is_relative_to(root)}
        status = subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True,
                                text=True, cwd=self.root).stdout.splitlines()
        dirty = [s for s in status if s[3:].strip() not in ledgers]
        return sha + ("+dirty" if dirty else "")

    def env_for(self, config, extra):
        env = dict(os.environ)
        for k, v in self.w.get("env", {}).items():
            env[k] = self.resolve(v)
        for k, v in self.configs[config].get("env", {}).items():
            env[k] = self.resolve(v)
        env.update(extra)
        return env

    def pick_configs(self, names):
        names = names or self.cfg.get("workload", {}).get("default_configs") or list(self.configs)
        for n in names:
            if n not in self.configs:
                die(f"no configuration `{n}` (have {', '.join(self.configs)})")
        return names

    # --- cards ----------------------------------------------------------------------------
    def cards_of(self, configs):
        """The cards `configs` run on, when every one names them and the loop has per-card locks
        (`[cards] card_lock`, `pci`); else None: every card."""
        cards = self.cfg["cards"]
        if "card_lock" not in cards or "pci" not in cards:
            return None
        named = [self.configs[c].get("cards") for c in configs]
        if not named or any(n is None for n in named):
            return None
        held = sorted({int(x) for n in named for x in n})
        if len(held) >= len(cards["pci"]):
            return None
        return held

    def lock(self, cards=None):
        """The card lock for the whole command: exclusive (every card), or shared with `cards`'
        own locks exclusive. The first call decides; later calls return."""
        if self.lock_fd is not None:
            return
        def take(fd, path, mode):
            try:
                fcntl.flock(fd, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"waiting for the card lock {path} ...", flush=True)
                fcntl.flock(fd, mode)
        path = self.resolve(self.cfg["cards"]["lock"])
        self.lock_fd = open(path, "a")
        if cards is None:
            take(self.lock_fd, path, fcntl.LOCK_EX)
            print(f"card lock held ({path})", flush=True)
            return
        take(self.lock_fd, path, fcntl.LOCK_SH)
        for c in cards:
            own = self.resolve(self.cfg["cards"]["card_lock"].format(c))
            fd = open(own, "a")
            take(fd, own, fcntl.LOCK_EX)
            self.card_fds.append(fd)
        self.held = list(cards)
        print(f"card lock held shared ({path}), card {', '.join(map(str, cards))} alone", flush=True)

    def reset(self, why):
        cmd = [self.resolve(a) for a in self.cfg["cards"]["reset"]]
        pci = self.cfg["cards"].get("pci")
        if pci:
            cmd += [pci[c] for c in (self.held if self.held is not None else range(len(pci)))]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(f"cards reset ({why}): exit {r.returncode}", flush=True)
        return r.returncode == 0

    # --- ledgers --------------------------------------------------------------------------
    def append(self, name, columns, row):
        path = self.dir / name
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns, delimiter="\t", extrasaction="ignore",
                               lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in columns})

    def read(self, name):
        path = self.dir / name
        if not path.exists():
            return []
        with open(path, newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    # --- one benchmark run ----------------------------------------------------------------
    def bench(self, label, config, extra=None, profile=False, kind="bench", arm="", purpose=""):
        """Run the workload's benchmark once on `config`; return its ledger row (a dict)."""
        self.lock()
        extra = dict(extra or {})
        env = self.env_for(config, extra)
        cmd = ["cargo", "xtask", "bench"]
        if profile:
            cmd.append("--profile")
        cmd += list(self.configs[config].get("args", []))
        cmd += ["--timeout-secs", str(self.w.get("timeout_secs", 2400)), "--filter",
                self.w["filter"]]
        log = self.out_dir(label) / f"{config}{'-' + arm if arm else ''}-{kind}.log"
        n = 1
        while log.exists():
            n += 1
            log = log.with_name(f"{config}{'-' + arm if arm else ''}-{kind}-{n}.log")
        with open(log, "w") as f:
            f.write(f"# {' '.join(f'{k}={shlex.quote(v)}' for k, v in extra.items())} "
                    f"{' '.join(cmd)}\n")
            f.flush()
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                cwd=self.root).returncode
        text = log.read_text(errors="replace")
        m = re.search(r"silicon/(?:bench/)?(\d{9,})\.(?:log|md|jsonl)", text)
        run = m.group(1) if m else ""
        row = {
            "date": now(), "run": run, "git": self.git(), "config": config, "kind": kind,
            "label": label, "arm": arm, "purpose": purpose,
            "env": " ".join(f"{k}={v}" for k, v in extra.items()),
            "log": str(log.relative_to(self.root)),
        }
        res = self.result(run)
        failed = rc != 0 or res is None or res.get("verdict") != "PASS" or \
            re.search(r"\b(FAIL|TIMEOUT)\b|panicked", text) is not None
        if res:
            row.update(step_ms=f"{res['median']:.3f}", p10=f"{res['p10']:.3f}",
                       p90=f"{res['p90']:.3f}", n=res["n"])
        row["verdict"] = "FAIL" if failed else "PASS"
        self.append("runs.tsv", RUN_COLUMNS, row)
        print(f"{label} {config} {arm or kind}: run {run or '?'} step {row.get('step_ms', '?')} ms "
              f"[{row.get('p10', '?')}..{row.get('p90', '?')}] {row['verdict']}", flush=True)
        if failed:
            self.reset("after a failed run")
        return row

    def result(self, run):
        """The step's result record of run `run`'s JSONL, with the record's verdict."""
        if not run:
            return None
        p = self.root / "target" / "silicon" / "bench" / f"{run}.jsonl"
        if not p.exists():
            return None
        key = self.w["step_key"]
        for line in p.read_text().splitlines():
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec = j.get("record", {})
            if rec.get("kind") == "result" and key in rec.get("key", ""):
                return dict(rec, verdict=j.get("verdict"))
        return None

    def out_text(self, run):
        """Everything the run's test printed (target/silicon/out/<run>-*.txt)."""
        out = self.root / "target" / "silicon" / "out"
        return "\n".join(p.read_text(errors="replace") for p in sorted(out.glob(f"{run}*")))

    def profile_dir(self, run):
        base = self.root / "target" / "silicon" / "profile" / run
        hits = sorted(base.glob("*/chip0")) or sorted(base.glob("*"))
        return hits[0] if hits else None


# --- profile reduction -------------------------------------------------------------------
def classify(classes, label, what):
    """The first class whose rule matches: `label_eq` equal (trimmed), every `label_all` in the
    label, any `label_any` in the label or any `what_any` in `what` (when either is given), and no
    `label_none` in the label. A class with no rule takes everything left."""
    for c in classes:
        if "label_eq" in c and label.strip() != c["label_eq"]:
            continue
        if any(s not in label for s in c.get("label_all", [])):
            continue
        anys = c.get("label_any", []), c.get("what_any", [])
        if (anys[0] or anys[1]) and not (any(s in label for s in anys[0])
                                         or any(s in what for s in anys[1])):
            continue
        if any(s in label for s in c.get("label_none", [])):
            continue
        return c["name"]
    return "other"


def profile_rows(root, *args):
    """`cargo xtask profile <args> --tsv`, as dicts: the one reader of a profile's files, which
    refuses a column the profile does not have."""
    r = subprocess.run(["cargo", "xtask", "profile", *args, "--tsv"], capture_output=True, text=True,
                       cwd=root, env={**os.environ, "CARGO_TERM_QUIET": "true"})
    if r.returncode:
        die(f"xtask profile {' '.join(args)}: {r.stderr.strip()}")
    return list(csv.DictReader(io.StringIO(r.stdout), delimiter="\t", quoting=csv.QUOTE_NONE))


def reduce_profile(pdir, trace, classes, pipeline_report=True, root=None):
    """The class table and structural counters of the trace `trace` in profile dir `pdir`."""
    pdir = Path(pdir).resolve()
    if not (pdir / "ops.tsv").exists():
        die(f"{pdir / 'ops.tsv'}: no ops.tsv (pass the profile's chip directory)")
    cols = ["label", "what", "span_us", "barrier_us", "control_us", "kernels_us", "data_us",
            "read_bytes"]
    rows = profile_rows(root, "rows", str(pdir), "ops", "--trace", trace, "--cols", ",".join(cols),
                        "--all")
    whole = profile_rows(root, "show", str(pdir), "--trace", trace)[0]
    if not rows:
        die(f"{pdir / 'ops.tsv'}: no rows of trace {trace}")

    def f(r, k):
        return float(r[k] or 0)

    span = sum(f(r, "span_us") for r in rows)
    out = {"stamped": len(rows), "spans_ms": span / 1e3}
    for k in ["barrier_us", "control_us", "kernels_us", "data_us"]:
        out[k.replace("_us", "_pct")] = 100 * sum(f(r, k) for r in rows) / span
    small = [r for r in rows if f(r, "span_us") < 20]
    out["small_entries"] = len(small)
    out["small_pct"] = 100 * sum(f(r, "span_us") for r in small) / span
    out["median_op_us"] = statistics.median(f(r, "span_us") for r in rows)
    out["read_mb"] = sum(f(r, "read_bytes") for r in rows) / 1e6
    acc = {}
    for r in rows:
        c = classify(classes, r["label"], r["what"])
        n, s = acc.get(c, (0, 0.0))
        acc[c] = (n + 1, s + f(r, "span_us"))
    out["classes"] = sorted(acc.items(), key=lambda kv: -kv[1][1])
    if whole["ops"]:
        out["ops"] = int(whole["ops"])
    if whole["wall_us"]:
        out["unstamped_ms"] = max(0.0, float(whole["wall_us"]) - span) / 1e3
    # The host's side of a replay is in the summary's table only.
    summary = pdir / "summary.md"
    if summary.exists():
        m = re.search(r"^\| " + re.escape(trace) + r" \| \d+ \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \|",
                      summary.read_text(), re.M)
        if m:
            out["host_edge_ms"] = float(m.group(1)) + float(m.group(2))
    if pipeline_report:
        r = subprocess.run(["cargo", "xtask", "pipeline-report", str(pdir)], capture_output=True,
                           text=True, cwd=root)
        m = re.search(r"All classes' saving: ([\d.]+) ms", r.stdout)
        if m:
            out["imbalance_ms"] = float(m.group(1))
    return out


def print_profile(p, trace):
    print(f"{trace}: {p.get('ops', '?')} ops, {p['stamped']} stamped, {p['spans_ms']:.2f} ms of spans; "
          f"median op {p['median_op_us']:.1f} us")
    print(f"  barrier {p['barrier_pct']:.1f}%  control {p['control_pct']:.1f}%  (bucket C "
          f"{p['barrier_pct'] + p['control_pct']:.1f}%)  kernels {p['kernels_pct']:.1f}%  data "
          f"{p['data_pct']:.1f}%")
    print(f"  under 20 us: {p['small_entries']} ops, {p['small_pct']:.1f}% of spans; read "
          f"{p['read_mb']:.0f} MB")
    for k in ["unstamped_ms", "host_edge_ms", "imbalance_ms"]:
        if k in p:
            print(f"  {k}: {p[k]:.2f}")
    for name, (n, s) in p["classes"]:
        print(f"  {name:24s} {n:5d} {s / 1e3:7.2f} ms")


# --- fw-size -------------------------------------------------------------------------------
def fw_size(root):
    r = subprocess.run(["cargo", "xtask", "fw-size"], capture_output=True, text=True, cwd=root)
    rooms = {}
    for line in r.stdout.splitlines():
        m = re.match(r"^(\w+)\s+(\w+)\s+(\d+)\s+(\d+)\s+(-?\d+)\s*$", line)
        if m:
            s, image, _, _, room = m.groups()
            rooms.setdefault(s, {})[image] = int(room)
    return rooms, r.returncode


# --- commands ------------------------------------------------------------------------------
def parse_env(items):
    env = {}
    for it in items or []:
        for kv in shlex.split(it):
            if "=" not in kv:
                die(f"`{kv}`: expected K=V")
            k, v = kv.split("=", 1)
            env[k] = v
    return env


def cmd_run(L, a):
    configs = L.pick_configs(a.config)
    L.lock(L.cards_of(configs))
    L.reset("before the runs")
    for c in configs:
        L.bench(a.label, c, parse_env(a.env), profile=a.profile,
                kind="profile" if a.profile else "bench", purpose=a.purpose)


def cmd_abba(L, a):
    A, B = parse_env([a.a]), parse_env([a.b])
    gates = L.cfg.get("gates", {})
    kill = gates.get("kill_pct", 1.0)
    regress = gates.get("regress_pct", 0.5)
    margin = gates.get("ab_margin_ms", 0.3)
    configs = L.pick_configs(a.config)
    L.lock(L.cards_of(configs))
    L.reset("before the ABBA")
    lines = []
    for c in configs:
        got = {"A": [], "B": []}

        def arm(name, env):
            row = L.bench(a.label, c, env, kind="abba", arm=name, purpose=a.purpose)
            if row["verdict"] != "PASS" or not row.get("step_ms"):
                die(f"{a.label} {c} {name}: run failed ({row['log']}); the ABBA is void")
            got[name].append(row)

        def delta():
            ma = statistics.mean(float(r["step_ms"]) for r in got["A"])
            mb = statistics.mean(float(r["step_ms"]) for r in got["B"])
            return ma, mb - ma

        arm("B", B)
        arm("A", A)
        # AB first: a delta at least `ab_margin_ms` from both decision lines (the kill line and
        # the regression line) is settled; only a close one buys the second half, A then B.
        ma, d = delta()
        lines_ms = (-kill * ma / 100, regress * ma / 100)
        close = min(abs(d - x) for x in lines_ms) < margin
        if a.full or close:
            arm("A", A)
            arm("B", B)
            ma, d = delta()
        pct = 100 * d / ma
        apart = max(float(r["p90"]) for r in got["B"]) < min(float(r["p10"]) for r in got["A"]) or \
            min(float(r["p10"]) for r in got["B"]) > max(float(r["p90"]) for r in got["A"])
        verdict = "clears the kill line" if pct <= -kill else (
            "regresses" if pct > 0.5 else "under the kill line")
        runs = [r["run"] for arm in ("B", "A") for r in got[arm]]
        lines.append(
            f"| {c} | {L.configs[c].get('contract', '')} | "
            f"{' / '.join(r['step_ms'] for r in got['B'])} | {' / '.join(r['step_ms'] for r in got['A'])} | "
            f"**{d:+.3f} ms ({pct:+.2f}%)** | {'apart' if apart else 'overlap'} | {verdict} | "
            f"{'BAAB' if len(runs) == 4 else 'BA'} `{min(runs)}`-`{max(runs)}` |")
    print()
    print(f"ABBA `{a.label}`: B = `{a.b}`, A = `{a.a}`; kill line {kill}%, "
          f"BA settles a delta {margin} ms from the lines")
    print()
    print("| config | contract | B (ms) | A (ms) | delta | spreads | verdict | runs |")
    print("|---|---|--:|--:|--:|---|---|---|")
    print("\n".join(lines))


def cmd_dossier(L, a):
    probes = L.cfg.get("probes", {})
    classes = L.cfg.get("classes", [])
    trace = L.w.get("trace", "Step(64)")
    out = L.out_dir(a.label)
    configs = L.pick_configs(a.config)
    L.lock(L.cards_of(configs))
    L.reset("before the dossier")
    arms = {}
    for c in configs:
        barriers = out / f"barriers-{c}"
        arms[(c, "base")] = L.bench(a.label, c, {"TT_PROBE_BARRIERS": str(barriers),
                                                 "TT_SPACE_REPORT": "1"},
                                    kind="dossier", arm="base", purpose="dossier baseline")
        arms[(c, "skip")] = L.bench(a.label, c, {"TT_PROBE_STREAM": "skip"}, kind="dossier",
                                    arm="skip", purpose="dossier: weights free (timing only)")
        arms[(c, "free")] = L.bench(a.label, c, {"TT_PROBE_FREE_OPS": probes["free_ops"]},
                                    kind="dossier", arm="free",
                                    purpose="dossier: small ops free (timing only)")
    if not a.no_profile:
        for c in configs:
            arms[(c, "prof")] = L.bench(a.label, c, dict(probes.get("profile_env", {})),
                                        profile=True, kind="dossier", arm="profile",
                                        purpose="dossier profile (shares, not times)")
    L.reset("after the dossier")
    rooms, _ = fw_size(L.root)
    room = {s: min(v.values()) for s, v in rooms.items()}
    git = L.git()
    md = [f"### Stall dossier `{a.label}` ({now()}, `{git}`)", ""]
    md.append("| | " + " | ".join(f"{c} ({L.configs[c].get('contract', '')})" for c in configs) + " |")
    md.append("|---|" + "--:|" * len(configs))
    rows = {}
    for c in configs:
        base, skip, free = (arms[(c, k)] for k in ("base", "skip", "free"))
        floor = float(L.configs[c]["floor_ms"])
        r = {"date": now(), "git": git, "label": a.label, "config": c,
             "contract": L.configs[c].get("contract", ""), "floor_ms": f"{floor:.2f}",
             "fw_room_profile": room.get("profile", ""), "fw_room_release": room.get("safe", ""),
             "runs": " ".join(x["run"] for k, x in arms.items() if k[0] == c)}
        ok = all(x.get("step_ms") for x in (base, skip, free))
        if ok:
            st, sk, fr = (float(x["step_ms"]) for x in (base, skip, free))
            r.update(step_ms=f"{st:.3f}", skip_ms=f"{sk:.3f}", free_ms=f"{fr:.3f}",
                     gap_ratio=f"{st / floor:.2f}", not_stream_ms=f"{sk:.2f}",
                     not_stream_pct=f"{100 * sk / st:.1f}", free_delta_pct=f"{100 * (fr - st) / st:.1f}")
        text = L.out_text(base["run"]) if base.get("run") else ""
        bl = re.findall(r"BARRIERS trace (\d+): (\d+) ops, barriers unneeded (\d+), sparse (\d+), "
                        r"full (\d+)", text)
        decode = set(str(t) for t in L.w.get("barrier_traces", []))
        pick = [b for b in bl if not decode or b[0] in decode]
        if pick:
            r["barriers"] = "; ".join(f"t{t}: {o} ops, pruned {u}, sparse {s}, full {fu}"
                                      for t, o, u, s, fu in sorted(set(pick)))
        sp = re.findall(r"SPACE trace: (\d+) ops, \d+ alike-distinct; programs (\d+) of (\d+) bytes",
                        text)
        if sp:
            worst = max(sp, key=lambda x: int(x[1]) / int(x[2]))
            r["space_programs"] = f"{worst[1]}/{worst[2]} B ({worst[0]} ops)"
        ex = re.findall(r"card \d sends, all: .*?span ([\d.]+)", text)
        if ex:
            r["exchange_us"] = f"{max(float(x) for x in ex):.1f}"
        prof = arms.get((c, "prof"))
        if prof and prof.get("run"):
            pdir = L.profile_dir(prof["run"])
            if pdir:
                p = reduce_profile(pdir, trace, classes, root=L.root)
                r.update(ops=p.get("ops", ""), stamped=p["stamped"], spans_ms=f"{p['spans_ms']:.2f}",
                         barrier_pct=f"{p['barrier_pct']:.1f}", control_pct=f"{p['control_pct']:.1f}",
                         bucket_c_pct=f"{p['barrier_pct'] + p['control_pct']:.1f}",
                         small_pct=f"{p['small_pct']:.1f}", median_op_us=f"{p['median_op_us']:.1f}",
                         unstamped_ms=f"{p.get('unstamped_ms', 0):.2f}",
                         imbalance_ms=f"{p.get('imbalance_ms', 0):.2f}",
                         host_edge_ms=f"{p.get('host_edge_ms', 0):.2f}")
                r["_classes"] = p["classes"]
        rows[c] = r
        L.append("dossiers.tsv", DOSSIER_COLUMNS, r)

    def line(name, key, fmt="{}"):
        md.append(f"| {name} | " + " | ".join(
            fmt.format(rows[c].get(key, "")) if rows[c].get(key, "") != "" else "-" for c in configs) + " |")

    line("Step (ms)", "step_ms")
    line("Weights free (ms)", "skip_ms")
    line("Small ops free (ms)", "free_ms")
    line("Small ops free, delta", "free_delta_pct", "{}%")
    line("Floor (ms)", "floor_ms")
    line("Roofline gap ratio", "gap_ratio", "{}x")
    line("Not the weight stream", "not_stream_pct", "{}%")
    line("Ops a step (stamped)", "ops")
    line("Bucket C: barrier + control of spans", "bucket_c_pct", "{}%")
    line("Spans in ops under 20 us", "small_pct", "{}%")
    line("Median op (us)", "median_op_us")
    line("Profiled time in no stamped span (ms)", "unstamped_ms")
    line("Unit imbalance, all classes (ms)", "imbalance_ms")
    line("Host edges a step (ms)", "host_edge_ms")
    line("Exchanges a step a card (us)", "exchange_us")
    line("Barriers (decode traces)", "barriers")
    line("Program cache, fullest unit", "space_programs")
    line("fw-size least room, profile / release (B)", "fw_room_profile")
    md.append("")
    md.append(f"fw-size least room: profile {room.get('profile', '?')} B, release {room.get('safe', '?')} B "
              f"(by image: {json.dumps(rooms)})")
    for c in configs:
        if "_classes" in rows[c]:
            md.append("")
            md.append(f"Classes, {c} (ms of spans, profiled): " + ", ".join(
                f"{n} {s / 1e3:.2f} ({k})" for n, (k, s) in rows[c]["_classes"]))
    md.append("")
    md.append("Runs: " + "; ".join(f"{c}: {rows[c]['runs']}" for c in configs))
    gates = L.cfg.get("gates", {})
    exit_ok = all(rows[c].get("gap_ratio") and float(rows[c]["gap_ratio"]) <= gates.get("converged_gap", 1.8)
                  and rows[c].get("bucket_c_pct") and float(rows[c]["bucket_c_pct"]) < gates.get("converged_bucket_c", 20)
                  for c in configs)
    md.append("")
    md.append(f"Exit rule: {'CONVERGED (gap and bucket C under the bar; check the escalation triggers by hand)' if exit_ok else 'not converged: gap ratio or bucket C over the bar'}")
    (out / "dossier.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten {out / 'dossier.md'}; rows appended to {L.dir / 'dossiers.tsv'}")


def cmd_reduce(L, a):
    p = reduce_profile(a.dir, a.trace or L.w.get("trace", "Step(64)"), L.cfg.get("classes", []),
                       root=L.root)
    print_profile(p, a.trace or L.w.get("trace", "Step(64)"))


def cmd_gates(L, a):
    sets = L.cfg.get("gatesets", {})
    if a.set not in sets:
        die(f"no gate set `{a.set}` (have {', '.join(sets)})")
    only = {n for o in (a.only or []) for n in o.split(",") if n}
    unknown = only - {g["name"] for g in sets[a.set]}
    if unknown:
        die(f"no gate {', '.join(sorted(unknown))} in set `{a.set}`")
    L.lock()
    L.reset("before the gates")
    out = L.out_dir(f"gates-{a.set}")
    failed = []
    for g in sets[a.set]:
        if only and g["name"] not in only:
            continue
        if g.get("kind") == "conformance":
            cmd = ["cargo", "xtask", "conformance", "--release"]
        else:
            cmd = ["cargo", "xtask", "silicon", "--release", *g.get("args", ["--device", "0"]),
                   "--timeout-secs", str(g.get("timeout_secs", 7200)), "--filter", g["filter"]]
        env = dict(os.environ)
        env.update({k: L.resolve(v) for k, v in g.get("env", {}).items()})
        log = out / f"{g['name']}.log"
        with open(log, "w") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=L.root).returncode
        text = log.read_text(errors="replace")
        m = re.search(r"silicon/(\d{9,})\.log", text)
        if g.get("kind") == "conformance":
            m2 = re.findall(r"(\d+) unexpected failures, (\d+) unexpected passes", text)
            ok = rc == 0 and bool(m2) and m2[-1] == ("0", "0")
            detail = (f"{m2[-1][0]} unexpected failures, {m2[-1][1]} unexpected passes" if m2
                      else "no summary line")
        else:
            passes = len(re.findall(r" PASS ", text))
            fails = len(re.findall(r" FAIL | TIMEOUT", text))
            ok = rc == 0 and fails == 0 and passes > 0
            detail = f"{passes} pass, {fails} fail"
        row = {"date": now(), "run": m.group(1) if m else "", "git": L.git(), "config": "",
               "kind": "gate", "label": g["name"], "arm": "", "purpose": f"gate set {a.set}",
               "env": " ".join(f"{k}={v}" for k, v in g.get("env", {}).items()),
               "verdict": "PASS" if ok else "FAIL", "log": str(log.relative_to(L.root))}
        L.append("runs.tsv", RUN_COLUMNS, row)
        print(f"{g['name']}: {row['verdict']} ({detail}) run {row['run'] or '-'}", flush=True)
        if not ok:
            failed.append(g["name"])
            L.reset("after a failed gate")
    print(f"gate set {a.set}: {'all passed' if not failed else 'FAILED: ' + ', '.join(failed)}")
    if failed:
        sys.exit(1)


def cmd_fw(L, a):
    rooms, rc = fw_size(L.root)
    g = L.cfg.get("gates", {})
    bars = {"profile": g.get("fw_room_profile", 128), "safe": g.get("fw_room_release", 512)}
    bad = False
    for s, images in rooms.items():
        least = min(images, key=images.get)
        ok = images[least] >= bars.get(s, 0)
        bad |= not ok
        print(f"{s:8s} least room {images[least]:6d} B ({least}); bar {bars.get(s, 0)} B: "
              f"{'ok' if ok else 'UNDER THE BAR'}")
    if rc != 0 or bad:
        sys.exit(1)


def cmd_status(L, a):
    runs = L.read("runs.tsv")
    print(f"{len(runs)} runs in {L.dir / 'runs.tsv'}; the last {a.n}:")
    for r in runs[-a.n:]:
        print(f"  {r['date']} {r['run'] or '-':>10} {r['git']:>18} {r['config'] or '-':>4} "
              f"{r['kind']:>8} {r['label']} {r['arm']} {r['step_ms'] or ''} {r['verdict']}")
    ds = L.read("dossiers.tsv")
    print(f"{len(ds)} dossier rows; the last:")
    for r in ds[-4:]:
        print(f"  {r['date']} {r['label']} {r['config']}: step {r['step_ms']} gap {r['gap_ratio']}x "
              f"bucket C {r['bucket_c_pct']}% ops {r['ops']} not-stream {r['not_stream_pct']}%")

def barrier_whatif(bar_tsv, skew_tsv, trace, latency_us):
    """The barrier what-if on one capture (docs/guide/traced-execution.md, Barriers), no cards: each unit's measured work a run
    (`skew.tsv` of a profile), runs ordered (1) by a barrier before every kept run, as today;
    (2) sparse barriers replaced by waits on the units each unit depends on (the barrier dump's
    deps, `TT_PROBE_BARRIERS`), full ones kept; (3) every barrier a dependency wait. A wait across
    units pays `latency_us`. Unstamped runs take the median work of a stamped run of the same labels
    and units. The profile's ops must be the capture's runs (the same trace, pruned)."""
    low = list(csv.DictReader(open(bar_tsv), delimiter="\t"))
    run_of, runs = [], []
    for r in low:
        if r["before"] != "unneeded" or not runs:
            runs.append({"ops": [], "cls": r["before"]})
        runs[-1]["ops"].append(len(run_of))
        run_of.append(len(runs) - 1)
    lab = lambda ri: " + ".join(low[k]["label"] for k in runs[ri]["ops"])
    work, labels = collections.defaultdict(dict), {}
    for r in csv.DictReader(open(skew_tsv), delimiter="\t"):
        if r["source"] == trace:
            work[int(r["index"])][int(r["unit"])] = float(r["work_us"])
            labels[int(r["index"])] = r["label"]
    mism = sum(1 for i, l in labels.items() if i >= len(runs) or lab(i) != l)
    if mism:
        die(f"{mism} of {len(labels)} profiled ops are not the dump's runs: another trace or capture")
    def units_of(ri):
        s = set()
        for k in runs[ri]["ops"]:
            s |= {int(x) for x in low[k]["units"].split(",") if x}
        return frozenset(s)
    def deps_of(ri):
        d = collections.defaultdict(set)
        for k in runs[ri]["ops"]:
            for tok in low[k]["deps"].split():
                u, _, rest = tok.partition("<-")
                for pj in filter(None, rest.split(",")):
                    pu, j = pj.split(":")
                    if run_of[int(j)] != ri:
                        d[int(u)].add((int(pu), run_of[int(j)]))
        return d
    by = collections.defaultdict(list)
    for i, w in work.items():
        by[(lab(i), frozenset(w))].append(w)
    W, imputed = [], 0
    for ri in range(len(runs)):
        if ri in work:
            W.append(work[ri])
            continue
        us, c = units_of(ri), by.get((lab(ri), units_of(ri)))
        imputed += bool(c)
        W.append({u: statistics.median(x[u] for x in c) if c else 0.0 for u in us})
    deps = [deps_of(ri) for ri in range(len(runs))]
    def sim(mode):
        fin, last, t_end = {}, collections.defaultdict(float), 0.0
        for ri, run in enumerate(runs):
            glob = mode == "barrier" or (mode == "sparse" and run["cls"] == "full")
            if glob:
                start = max([t_end] + list(last.values())) + (latency_us if ri else 0)
            for u, wu in W[ri].items():
                st = max(start, last[u]) if glob else last[u]
                if not glob:
                    for pu, rj in deps[ri].get(u, ()):
                        if (pu, rj) in fin:
                            st = max(st, fin[(pu, rj)] + latency_us)
                fin[(u, ri)] = last[u] = st + wu
            if glob and W[ri]:
                t_end = max([t_end] + [fin[(u, ri)] for u in W[ri]])
        return max(last.values()) / 1000
    cls = collections.Counter(r["cls"] for r in runs)
    return {"runs": len(runs), "stamped": len(work), "imputed": imputed,
            "sparse": cls.get("sparse", 0), "full": cls.get("full", 0),
            "barrier_ms": sim("barrier"), "sparse_ms": sim("sparse"), "all_ms": sim("all")}


def cmd_whatif(L, a):
    for lat in a.latency:
        r = barrier_whatif(a.barriers, a.skew, a.trace or L.w.get("trace", "Step(64)"), lat)
        print(f"{r['runs']} runs ({r['stamped']} stamped, {r['imputed']} imputed), kept barriers "
              f"sparse {r['sparse']} full {r['full']}; wait latency {lat} us: barriers "
              f"{r['barrier_ms']:.3f} ms, sparse as waits {r['sparse_ms']:.3f} "
              f"(-{r['barrier_ms'] - r['sparse_ms']:.3f}), all as waits {r['all_ms']:.3f} "
              f"(-{r['barrier_ms'] - r['all_ms']:.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loop", default=os.environ.get("PERFLOOP_DIR"),
                    help="the loop directory holding loop.toml (or PERFLOOP_DIR)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("label")
    p.add_argument("--config", action="append")
    p.add_argument("--env", action="append")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--purpose", default="")
    p = sub.add_parser("abba")
    p.add_argument("label")
    p.add_argument("--a", required=True, help='control arm, e.g. "TT_X=0"')
    p.add_argument("--b", required=True, help='candidate arm, e.g. "TT_X=1"')
    p.add_argument("--config", action="append")
    p.add_argument("--purpose", default="")
    p.add_argument("--full", action="store_true", help="always B A A B, never stop after B A")
    p = sub.add_parser("dossier")
    p.add_argument("label")
    p.add_argument("--config", action="append")
    p.add_argument("--no-profile", action="store_true")
    p = sub.add_parser("reduce-profile")
    p.add_argument("dir")
    p.add_argument("--trace")
    p = sub.add_parser("gates")
    p.add_argument("set")
    p.add_argument("--only", action="append")
    p = sub.add_parser("whatif", help="S5's barrier what-if from a barrier dump and a profile, no cards")
    p.add_argument("barriers", help="barriers-<trace>.tsv (TT_PROBE_BARRIERS)")
    p.add_argument("skew", help="the profile's skew.tsv, of the same trace")
    p.add_argument("--trace")
    p.add_argument("--latency", type=float, action="append", default=None)
    sub.add_parser("fw-size")
    p = sub.add_parser("status")
    p.add_argument("-n", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "whatif" and not a.latency:
        a.latency = [0.0, 1.4]
    if not a.loop:
        die("--loop <dir> (or PERFLOOP_DIR) is required")
    L = Loop(a.loop)
    {"run": cmd_run, "abba": cmd_abba, "dossier": cmd_dossier, "reduce-profile": cmd_reduce,
     "gates": cmd_gates, "fw-size": cmd_fw, "whatif": cmd_whatif, "status": cmd_status}[a.cmd](L, a)


if __name__ == "__main__":
    main()
