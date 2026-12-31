//! The backend seam: what a real MFlashKV link implements, plus a local file
//! backend so the rest of the crate runs without the hardware.

use crate::sys::{IoStatus, Operation, Page, BLOCK_BYTES};
use std::fs::OpenOptions;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

/// One 4 KiB request and its caller-owned payload (the Rust stand-in for the
/// device `address` in [`crate::IoRequest`]). `request.address` must equal
/// `data`'s pointer for the life of the borrow — the borrow itself makes the
/// page immovable, and the backends debug-assert it at submit.
pub struct BlockReq<'a> {
    pub request: crate::IoRequest,
    pub data: &'a mut Page,
}

impl<'a> BlockReq<'a> {
    pub fn new(block_id: u64, data: &'a mut Page) -> Self {
        let address = data.0.as_mut_ptr() as u64;
        Self {
            request: crate::IoRequest {
                block_id,
                address,
                lkey: 0,
            },
            data,
        }
    }
}

/// Transfers a batch of 4 KiB blocks. A real MFlashKV link implements this over
/// `mflashkv::cuda::{submit_batches, finish_batches}` (or the Ascend pair); the
/// returned statuses have one entry per request, in order.
pub trait BlockBackend {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus>;
    /// The backing file's length in bytes, when there is one file: what a pager
    /// reopened on an existing history reads to recover how many rows were appended.
    fn len_bytes(&self) -> Option<u64> {
        None
    }
}

impl BlockBackend for Box<dyn BlockBackend> {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        (**self).submit(op, batch)
    }
    fn len_bytes(&self) -> Option<u64> {
        (**self).len_bytes()
    }
}

impl BlockBackend for Box<dyn BlockBackend + Send> {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        (**self).submit(op, batch)
    }
    fn len_bytes(&self) -> Option<u64> {
        (**self).len_bytes()
    }
}

/// Positioned-I/O backend: the local stand-in for an MFlashKV link.
pub struct FileBackend {
    file: std::fs::File,
}

impl FileBackend {
    /// Buffered I/O.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        Ok(Self { file })
    }

    /// Direct I/O (`O_DIRECT`): 4 KiB-aligned pages straight to the device, the
    /// same constraints an MFlashKV link has.
    pub fn create_direct(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Ok(Self { file })
    }

    /// Open an existing file for reading and writing without truncating it, so a
    /// pager can resume the history it wrote in a earlier run.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        Ok(Self { file })
    }

    /// [`Self::open`] with `O_DIRECT`.
    pub fn open_direct(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        Ok(Self { file })
    }
}

impl BlockBackend for FileBackend {
    fn len_bytes(&self) -> Option<u64> {
        self.file.metadata().ok().map(|m| m.len())
    }
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        batch
            .iter_mut()
            .map(|req| {
                debug_assert_eq!(
                    req.request.address,
                    req.data.0.as_ptr() as u64,
                    "IoRequest.address must track its Page"
                );
                let off = req.request.block_id * BLOCK_BYTES as u64;
                let res = match op {
                    Operation::Read => self.file.read_exact_at(&mut req.data.0, off),
                    Operation::Write => self.file.write_all_at(&req.data.0, off),
                };
                IoStatus {
                    code: match res {
                        Ok(()) => crate::IoCode::Success as u32,
                        Err(_) => crate::IoCode::TransportError as u32,
                    },
                    ..IoStatus::default()
                }
            })
            .collect()
    }
}

/// Read-only backend over several files as one logical block-addressed space:
/// block `b` is byte `b * BLOCK_BYTES` of the virtual concatenation of `files`
/// in order. What a sharded checkpoint (safetensors shards) looks like to a
/// [`crate::BlockCache`]: block ids come from the index's per-tensor
/// `(shard, offset)` via [`ShardBackend::block_of`]. Writes are refused.
pub struct ShardBackend {
    files: Vec<std::fs::File>,
    /// `segs[i]` is the byte offset of `files[i]`'s start in the concatenation.
    segs: Vec<u64>,
}

impl ShardBackend {
    pub fn open(paths: &[std::path::PathBuf]) -> std::io::Result<Self> {
        let mut files = Vec::with_capacity(paths.len());
        let mut segs = Vec::with_capacity(paths.len());
        let mut at = 0u64;
        for p in paths {
            let f = std::fs::File::open(p)?;
            segs.push(at);
            at += f.metadata()?.len();
            files.push(f);
        }
        Ok(Self { files, segs })
    }

    /// The block id holding byte `off` of shard `shard` (floored; a tensor
    /// whose data is not 4 KiB-aligned straddles its first block).
    pub fn block_of(&self, shard: usize, off: u64) -> u64 {
        (self.segs[shard] + off) / BLOCK_BYTES as u64
    }

    /// Byte offset of `block` in the concatenation.
    pub fn offset_of(&self, block: u64) -> u64 {
        block * BLOCK_BYTES as u64
    }
}

impl BlockBackend for ShardBackend {
    fn submit(&mut self, op: Operation, batch: &mut [BlockReq<'_>]) -> Vec<IoStatus> {
        batch
            .iter_mut()
            .map(|req| {
                debug_assert_eq!(
                    req.request.address,
                    req.data.0.as_ptr() as u64,
                    "IoRequest.address must track its Page"
                );
                let res = match op {
                    Operation::Read => {
                        // A block may straddle shards: read it segment by segment.
                        let mut at = req.request.block_id * BLOCK_BYTES as u64;
                        let mut done = 0usize;
                        let mut res = Ok(());
                        while done < BLOCK_BYTES && res.is_ok() {
                            let shard = self
                                .segs
                                .iter()
                                .rposition(|&s| s <= at)
                                .expect("a block inside the concatenation");
                            let seg_end = self.segs.get(shard + 1).copied().unwrap_or(u64::MAX);
                            let take = ((seg_end - at) as usize).min(BLOCK_BYTES - done);
                            res = self.files[shard].read_exact_at(
                                &mut req.data.0[done..done + take],
                                at - self.segs[shard],
                            );
                            at += take as u64;
                            done += take;
                        }
                        res
                    }
                    Operation::Write => Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "a shard backend is read-only",
                    )),
                };
                IoStatus {
                    code: match res {
                        Ok(()) => crate::IoCode::Success as u32,
                        Err(_) => crate::IoCode::TransportError as u32,
                    },
                    ..IoStatus::default()
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod shard_tests {
    use super::*;
    use crate::sys::Operation;

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("mflashkv-shard-{name}-{}", std::process::id()))
    }

    #[test]
    fn reads_blocks_across_shard_boundary() {
        let a = tmp("a");
        let b = tmp("b");
        // shard a: 1.5 blocks, shard b: 1 block — the boundary straddles.
        let mut va = vec![0u8; BLOCK_BYTES + BLOCK_BYTES / 2];
        for (i, byte) in va.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        let vb = vec![7u8; 2 * BLOCK_BYTES];
        std::fs::write(&a, &va).unwrap();
        std::fs::write(&b, &vb).unwrap();
        let mut backend = ShardBackend::open(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(backend.block_of(0, 0), 0);
        assert_eq!(
            backend.block_of(1, 0),
            (BLOCK_BYTES + BLOCK_BYTES / 2) as u64 / BLOCK_BYTES as u64
        );
        // Read block 1 (the straddling one) and block 2 (start of shard b).
        let mut p0 = Page([0u8; BLOCK_BYTES]);
        let mut p1 = Page([0u8; BLOCK_BYTES]);
        let mut batch = [BlockReq::new(1, &mut p0), BlockReq::new(2, &mut p1)];
        let st = backend.submit(Operation::Read, &mut batch);
        assert!(st.iter().all(|s| s.code == crate::IoCode::Success as u32));
        let at = BLOCK_BYTES;
        assert_eq!(&p0.0[..BLOCK_BYTES / 2], &va[at..at + BLOCK_BYTES / 2]);
        assert_eq!(&p0.0[BLOCK_BYTES / 2..], &vb[..BLOCK_BYTES / 2]);
        assert_eq!(&p1.0[..], &vb[2048..2048 + BLOCK_BYTES]);
        // Writes refused.
        let mut pw = Page([0u8; BLOCK_BYTES]);
        let mut wb = [BlockReq::new(0, &mut pw)];
        let st = backend.submit(Operation::Write, &mut wb);
        assert!(st
            .iter()
            .all(|s| s.code == crate::IoCode::TransportError as u32));
        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);
    }
}
