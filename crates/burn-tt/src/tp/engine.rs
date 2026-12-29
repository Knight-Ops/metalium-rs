//! [`Engine`](crate::Engine) for the two cards, a file for each of its parts: each op sent to the
//! split form that takes its operands, or run whole on both cards.
//!
//! A comment here that names the module docs means [`super`]'s.

mod attention;
mod buffers;
mod caches;
mod capture;
mod eltwise;
mod info;
mod matmul;
mod moe;
mod placement;
mod probe;
mod profile;
mod reduce;
mod replay;
mod rounded;
mod row_writes;
mod rows;
mod staged;
mod state;
mod top_k;
