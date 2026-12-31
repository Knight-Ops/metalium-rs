//! io_uring backend: MFlashKV's two-stage submit/finish model mapped onto
//! Linux async block I/O, in pure Rust.
//!
//! `submit` stages every request in the submission queue and drains one
//! completion per request before returning, mirroring `submit_batches` +
//! `finish_batches`. On real hardware the ring would be kept open across the
//! two stages so independent work can run in between; the split lives in the
//! caller, the ring here is the transport.

use crate::backend::{BlockBackend, BlockReq};
use crate::sys::{IoCode, IoStatus, Operation, BLOCK_BYTES};
use io_uring::{opcode, types, IoUring};
use std::fs::OpenOptions;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// A block device or file driven by an io_uring ring.
pub struct UringBackend {
    ring: IoUring,
    file: std::fs::File,
}

impl UringBackend {
    /// Open `path` for buffered I/O.
    pub fn create(path: &Path, depth: u32) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Self::with_file(file, depth)
    }

    /// Open `path` with `O_DIRECT`: 4 KiB-aligned pages straight to the device.
    pub fn create_direct(path: &Path, depth: u32) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Self::with_file(file, depth)
    }

    /// Open an existing file for reading and writing without truncating it, so a
    /// pager can resume the history it wrote in an earlier run.
    pub fn open(path: &Path, depth: u32) -> std::io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        Self::with_file(file, depth)
    }

    /// [`Self::open`] with `O_DIRECT`.
    pub fn open_direct(path: &Path, depth: u32) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Self::with_file(file, depth)
    }

    fn with_file(file: std::fs::File, depth: u32) -> std::io::Result<Self> {
        Ok(Self {
            ring: IoUring::new(depth)?,
            file,
        })
    }
}

impl BlockBackend for UringBackend {
    fn len_bytes(&self) -> Option<u64> {
        self.file.metadata().ok().map(|m| m.len())
    }
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        let n = batch.len();
        let mut status = vec![
            IoStatus {
                code: IoCode::Pending as u32,
                ..IoStatus::default()
            };
            n
        ];
        if n == 0 {
            return status;
        }
        let fd = types::Fd(self.file.as_raw_fd());
        let mut done = 0usize;
        let mut pushed = 0usize;
        while pushed < n {
            let mut queued = 0usize;
            {
                let mut sq = self.ring.submission();
                for (i, req) in batch.iter_mut().enumerate().skip(pushed) {
                    let offset = req.request.block_id * BLOCK_BYTES as u64;
                    debug_assert_eq!(
                        req.request.address,
                        req.data.0.as_ptr() as u64,
                        "IoRequest.address must track its Page"
                    );
                    let entry = match op {
                        Operation::Read => {
                            opcode::Read::new(fd, req.data.0.as_mut_ptr(), BLOCK_BYTES as u32)
                                .offset(offset)
                                .build()
                        }
                        Operation::Write => {
                            opcode::Write::new(fd, req.data.0.as_ptr(), BLOCK_BYTES as u32)
                                .offset(offset)
                                .build()
                        }
                    }
                    .user_data(i as u64);
                    // SAFETY: `batch` outlives this call and every completion is
                    // drained before returning, so the kernel never touches a
                    // buffer we have released.
                    if unsafe { sq.push(&entry) }.is_err() {
                        break;
                    }
                    queued += 1;
                }
            }
            self.ring.submit().expect("io_uring submit");
            pushed += queued;
            if queued == 0 {
                // The queue was full: retire one completion and retry.
                self.ring.submit_and_wait(1).expect("io_uring wait");
                self.drain(&mut status, &mut done);
            }
        }
        while done < n {
            self.ring.submit_and_wait(1).expect("io_uring wait");
            self.drain(&mut status, &mut done);
        }
        status
    }
}

impl UringBackend {
    /// Drain ready completions into `status` (indexed by `user_data`), counting
    /// them in `done`: the one place a CQE becomes an [`IoStatus`], whether the
    /// completion was awaited to make SQ room or to finish the batch.
    fn drain(&mut self, status: &mut [IoStatus], done: &mut usize) {
        for cqe in self.ring.completion() {
            let res = cqe.result();
            status[cqe.user_data() as usize] = IoStatus {
                code: if res >= 0 {
                    IoCode::Success as u32
                } else {
                    IoCode::TransportError as u32
                },
                ..IoStatus::default()
            };
            *done += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::Page;

    fn page_of(block: u64) -> Page {
        let mut p = Page::default();
        for (i, c) in p.0.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = block as f32 + i as f32 * 0.5;
            c.copy_from_slice(&v.to_le_bytes());
        }
        p
    }

    fn roundtrip(make: fn(&Path, u32) -> std::io::Result<UringBackend>, tag: &str) {
        let path =
            std::env::temp_dir().join(format!("mflashkv-uring-{tag}-{}.bin", std::process::id()));
        let mut be = match make(&path, 8) {
            Ok(be) => be,
            Err(e) => {
                eprintln!("skipping io_uring test ({tag}): {e}");
                return;
            }
        };
        let mut pages: Vec<Page> = (0..8).map(page_of).collect();
        let mut reqs: Vec<BlockReq<'_>> = pages
            .iter_mut()
            .enumerate()
            .map(|(i, p)| BlockReq::new(i as u64, p))
            .collect();
        let st = be.submit(Operation::Write, &mut reqs);
        assert!(st.iter().all(IoStatus::is_success), "write: {st:?}");
        let mut back = vec![Page::default(); 8];
        let mut reqs: Vec<BlockReq<'_>> = back
            .iter_mut()
            .enumerate()
            .map(|(i, p)| BlockReq::new(i as u64, p))
            .collect();
        let st = be.submit(Operation::Read, &mut reqs);
        assert!(st.iter().all(IoStatus::is_success), "read: {st:?}");
        for (i, p) in back.iter().enumerate() {
            assert_eq!(*p, page_of(i as u64), "block {i}");
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn uring_shallow_ring_forces_the_full_queue_path() {
        // A depth-1 ring with 8 requests cannot hold the batch: submit must
        // retire completions to make SQ room and still complete every request.
        let path =
            std::env::temp_dir().join(format!("mflashkv-uring-shallow-{}.bin", std::process::id()));
        let mut be = match UringBackend::create(&path, 1) {
            Ok(be) => be,
            Err(e) => {
                eprintln!("skipping io_uring shallow-ring test: {e}");
                return;
            }
        };
        let mut pages: Vec<Page> = (0..8).map(page_of).collect();
        let mut reqs: Vec<BlockReq<'_>> = pages
            .iter_mut()
            .enumerate()
            .map(|(i, p)| BlockReq::new(i as u64, p))
            .collect();
        let st = be.submit(Operation::Write, &mut reqs);
        assert!(st.iter().all(IoStatus::is_success), "write: {st:?}");
        let mut back = vec![Page::default(); 8];
        let mut reqs: Vec<BlockReq<'_>> = back
            .iter_mut()
            .enumerate()
            .map(|(i, p)| BlockReq::new(i as u64, p))
            .collect();
        let st = be.submit(Operation::Read, &mut reqs);
        assert!(st.iter().all(IoStatus::is_success), "read: {st:?}");
        for (i, p) in back.iter().enumerate() {
            assert_eq!(*p, page_of(i as u64), "block {i}");
        }
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn uring_buffered_roundtrip() {
        roundtrip(UringBackend::create, "buffered");
    }

    #[test]
    fn uring_direct_roundtrip() {
        roundtrip(UringBackend::create_direct, "direct");
    }
}
