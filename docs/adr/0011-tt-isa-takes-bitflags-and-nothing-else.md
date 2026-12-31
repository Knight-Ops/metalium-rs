---
number: 11
title: "`tt-isa` takes `bitflags`, and nothing else"
status: "accepted"
affected_paths:
  - "Cargo.toml"
  - "crates/tt-isa/Cargo.toml"
  - "crates/tt-firmware/Cargo.toml"
  - "xtask/src/quality/mod.rs"
---

# 11. `tt-isa` takes `bitflags`, and nothing else

## Context
`tt-isa` is compiled twice, for the host and into every firmware image, where a mover has a few hundred bytes to spare
and no `std`, no allocator and no place for formatting code. So it had no dependencies at all.

It also holds the words that host and card exchange, and many of their bits are flags. As bare `u32` constants, one
record's flag can be passed where another's belongs: both compile, and the card does something else without a word.

## Decision
**`tt-isa` depends on `bitflags`,** without default features. Each set of flags is a type of its own. A word that packs
flags beside other fields is a type too, and the one place that packs and unpacks it.

**`tt-firmware` depends on `tt-isa` alone,** and `tt-isa` on nothing else. `cargo xtask check-quality` holds both.

**Dev-dependencies count too, with one exception:** `tt-isa`'s tests may use `proptest`, under `[dev-dependencies]` only.
The firmware never builds it, so none of what follows applies to it. Any other needs an entry in `FEW_DEPENDENCIES`' `dev`.

## What another dependency of `tt-isa` must show
- It builds without `std` and without `alloc`.
- It has no mandatory dependencies of its own.
- The firmware images are no larger with it, in every feature set, and the movers' loops keep their instructions. Compare
  the images' loaded bytes, not only `cargo xtask fw-size`.
- It rules out a kind of mistake that the types of `core` leave possible, in more than one place.

Then it gets an entry in `FEW_DEPENDENCIES` and a line here.

## Rejected
- **Write each set by hand** as a `#[repr(transparent)]` type: the same dozen methods and operators for every set. It
  stays the way out for a set that costs code.
- **Leave the constants, with a prefix a set:** the prefixes were there, and nothing checked them.
