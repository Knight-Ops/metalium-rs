# Two small profiles

What the tests of `cargo xtask profile` and the examples in its help (`../help/`) run on. Each was cut
down from a real one (Qwen4 at four layers), so an op's own figures are real; the choice of ops, their
numbering, the units kept in `skew.tsv` (every twelfth and the slowest), the replays' times and the section names were set by hand. Do not quote them as results.

- `1797969114`: `Step(9216)` timed whole, `Chunk { c: 1024, len: 9216 }` in part, one of its ops timed
  whole by its barriers.
- `1797747470`: written before `ops.tsv` split an op's time (35 columns), without `waits.tsv` and
  `trace_ops`: the number of a trace's ops is in `summary.md` only.
