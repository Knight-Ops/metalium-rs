//! Rust side of [MFlashKV](https://github.com/MiniMax-AI/MFlashKV).
//!
//! MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD.
//! The SSD host runs a kernel module that owns the NVMe controller, and an
//! initiator (NVIDIA CUDA on Hopper+ over RoCEv2/DOCA GPUNetIO, or Ascend 950 AIV
//! over UDMA) drives one queue pair per link. An application submits an
//! [`IoBatch`] of [`IoRequest`]s, does independent work, then finishes the batch
//! and inspects one [`IoStatus`] per request.
//!
//! This crate covers the part that is portable and testable without that
//! hardware:
//!
//! - [`sys`]: the ABI mirror of `mflashkv/batch.hpp`, with compile-time size and
//!   alignment checks.
//! - [`backend`]: the [`BlockBackend`] seam a real MFlashKV link implements, and
//!   a positioned-I/O file backend for tests and CPU-only use.
//! - [`cache`]: an LRU [`BlockCache`] that pages KV blocks between a bounded
//!   resident set and the backend, which is what an inference engine integrates
//!   with.
//!
//! The `cuda` and `ascend` features are reserved for the hardware bindings.
//! Those need an `extern "C"` shim around the C++ API plus the DOCA or CANN
//! SDK, so they are not implemented here yet; see the README.

pub mod backend;
pub mod cache;
pub mod sys;
#[cfg(feature = "uring")]
pub mod uring;

pub use backend::{BlockBackend, BlockReq, FileBackend, ShardBackend};
pub use cache::BlockCache;
pub use sys::{
    IoBatch, IoCode, IoLinkDevice, IoRequest, IoStatus, Operation, RequestView, BLOCK_BYTES,
};
#[cfg(feature = "uring")]
pub use uring::UringBackend;
