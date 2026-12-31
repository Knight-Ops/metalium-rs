//! What the language models are built of alike: projections, norms, feed-forwards, eager key/value
//! caches, and the mappers their checkpoints are widened by. A part here has several users and names
//! none of them; where two models compute the same thing in another order, or round it elsewhere,
//! each keeps its own code, since the order is what their traces and their bits are.

mod copy;
mod kv;
mod linear;
mod mapper;
mod mlp;
mod norm;

pub(crate) use copy::{FilledIn, Values};
pub(crate) use kv::{read_to, write_at};
pub use kv::{repeat_kv, KeyValues};
pub(crate) use linear::{linear, linear_with_bias, project, split_columns};
pub(crate) use mapper::{ToF32, ToF32OnHost};
pub use mlp::{JoinableMlp, Mlp};
pub(crate) use norm::rms;
pub use norm::{CenteredNorm, Norm};
