//! NVMe-paged KV history for contexts beyond what fits in GDDR — NemoChonk as a user
//! of the nvme-kv stack: an mflashkv [`BlockCache`] over an NVMe file, in 4 KiB
//! blocks, exactly the block discipline of `tt-nvme-kv` (`docs/plans/nemochonk.md`'s
//! KV lane). Blackhole is a PCIe endpoint and cannot post NVMe commands itself, so
//! every page move is host-staged: the card produces a KV row, the host patches it
//! into the row's 4 KiB page and writes the page through to NVMe ([`KvPager::append`]);
//! a read batch-prefetches the missing pages into the host cache and assembles the
//! rows it needs ([`KvPager::read_rows`] / [`KvPager::read_all`]), which the caller
//! uploads as one tensor. The GDDR `KvRing` of `tt-nvme-kv` (stable slots the card
//! reads directly) earns its keep only when a traced step reads KV on-device without a
//! host round trip; the eager path assembles rows on the host anyway, so the pager
//! keeps its resident set in the host cache, not in a GDDR ring.
//!
//! Page layout: one row is `cols` little-endian F32 values (`cols * 4` bytes); row
//! `pos` lives in block `pos / rows_per_block` at byte offset
//! `(pos % rows_per_block) * cols * 4`, where `rows_per_block = BLOCK_BYTES / (cols*4)`.
//! Alongside the block file, a `<path>.rows` sidecar holds the appended row count as
//! eight LE bytes, so a reopened pager resumes exactly where the earlier run stopped,
//! including after a speculative [`KvPager::truncate`].
//!
//! Appends are read-modify-write of the row's page, so a rewind followed by re-appends
//! overwrites the aborted branch's rows exactly; pages are only ever read below `len`,
//! and every row below `len` was appended, so no stale row is ever read.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use mflashkv::sys::Page;
use mflashkv::{BlockBackend, BlockCache, FileBackend, UringBackend, BLOCK_BYTES};

/// One attention slot's paged KV (or indexer key) history: an NVMe file through a
/// host-resident [`BlockCache`], written through on every append.
pub struct KvPager<B: BlockBackend> {
    cache: BlockCache<B>,
    /// The `<path>.rows` sidecar, when the pager was made by one of the file
    /// constructors below.
    rows_file: Option<std::fs::File>,
    cols: usize,
    rows_per_block: usize,
    len: usize,
    /// Blocks ever appended (a fresh file reads as zeros; only written blocks are read).
    written: HashSet<u64>,
    /// Scratch for the read-modify-write of one page.
    scratch: Page,
}

impl<B: BlockBackend> KvPager<B> {
    /// A pager over `backend` with no history: `cols` F32 values per row, `cache_blocks`
    /// host-resident pages. The backend must be freshly created (an empty file).
    pub fn new(backend: B, cols: usize, cache_blocks: usize) -> Self {
        Self::with_len(backend, None, cols, cache_blocks, 0)
    }

    /// Reopen a pager on an existing history of `len` appended rows.
    pub fn resume(backend: B, cols: usize, cache_blocks: usize, len: usize) -> Self {
        let rows_per_block = BLOCK_BYTES / (cols * 4);
        let written = (0..len.div_ceil(rows_per_block) as u64).collect();
        Self::with_len(backend, None, cols, cache_blocks, len).with_written(written)
    }

    fn with_len(
        backend: B,
        rows_file: Option<std::fs::File>,
        cols: usize,
        cache_blocks: usize,
        len: usize,
    ) -> Self {
        assert!(
            cols * 4 <= BLOCK_BYTES && BLOCK_BYTES % (cols * 4) == 0,
            "row of {cols} F32 values does not tile a 4 KiB block"
        );
        Self {
            cache: BlockCache::new(backend, cache_blocks),
            rows_file,
            cols,
            rows_per_block: BLOCK_BYTES / (cols * 4),
            len,
            written: HashSet::new(),
            scratch: Page::default(),
        }
    }

    fn with_written(mut self, written: HashSet<u64>) -> Self {
        self.written = written;
        self
    }

    /// Positions appended so far.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Rows per 4 KiB block.
    pub fn rows_per_block(&self) -> usize {
        self.rows_per_block
    }
    /// The block holding row `pos`.
    pub fn block_of(&self, pos: usize) -> u64 {
        (pos / self.rows_per_block) as u64
    }
    fn row_bytes(&self) -> usize {
        self.cols * 4
    }

    fn note_len(&mut self) {
        if let Some(f) = &mut self.rows_file {
            use std::os::unix::fs::FileExt;
            let _ = f.write_all_at(&(self.len as u64).to_le_bytes(), 0);
        }
    }

    /// Append row `pos` (`cols * 4` bytes, LE F32) at the next position, writing its
    /// page through to NVMe. Appends are sequential: `pos == len`.
    pub fn append(&mut self, pos: usize, row: &[u8]) -> std::io::Result<()> {
        assert_eq!(row.len(), self.row_bytes());
        assert_eq!(pos, self.len, "KV appends are sequential");
        let block = self.block_of(pos);
        if self.written.contains(&block) {
            self.scratch.0.copy_from_slice(&self.cache.get(block)?.0);
        } else {
            self.scratch.0 = [0u8; BLOCK_BYTES];
        }
        let rb = self.row_bytes();
        let off = (pos % self.rows_per_block) * rb;
        self.scratch.0[off..off + rb].copy_from_slice(row);
        self.cache.put(block, Page(self.scratch.0))?;
        self.written.insert(block);
        self.len = pos + 1;
        self.note_len();
        Ok(())
    }

    /// The rows at `positions`, assembled on the host: one batch prefetch of the
    /// missing pages, then each row copied out. `positions.len() * cols * 4` bytes,
    /// in the order given.
    pub fn read_rows(&mut self, positions: &[usize]) -> std::io::Result<Vec<u8>> {
        let blocks: Vec<u64> = positions.iter().map(|&p| self.block_of(p)).collect();
        self.cache.prefetch(&blocks)?;
        let rb = self.row_bytes();
        let mut out = vec![0u8; positions.len() * rb];
        for (i, &p) in positions.iter().enumerate() {
            assert!(p < self.len, "read of row {p} beyond len {}", self.len);
            let page = self.cache.get(self.block_of(p))?;
            let off = (p % self.rows_per_block) * rb;
            out[i * rb..(i + 1) * rb].copy_from_slice(&page.0[off..off + rb]);
        }
        Ok(out)
    }

    /// Every row `0..read_len`, one batch prefetch of all their pages.
    pub fn read_all(&mut self, read_len: usize) -> std::io::Result<Vec<u8>> {
        assert!(read_len <= self.len);
        if read_len == 0 {
            return Ok(Vec::new());
        }
        self.read_rows(&(0..read_len).collect::<Vec<_>>())
    }

    /// Speculative rewind: drop every row at or after `pos`. The pages stay on NVMe;
    /// re-appends overwrite their rows by read-modify-write.
    pub fn truncate(&mut self, pos: usize) {
        assert!(pos <= self.len);
        self.len = pos;
        self.note_len();
    }

    /// The same pager over a type-erased backend, so a caller can hold a file-backed
    /// or an io_uring-backed pager in one field.
    pub fn into_boxed(self) -> KvPager<Box<dyn BlockBackend + Send>>
    where
        B: Send + 'static,
    {
        KvPager {
            cache: self
                .cache
                .map_backend(|b| Box::new(b) as Box<dyn BlockBackend + Send>),
            rows_file: self.rows_file,
            cols: self.cols,
            rows_per_block: self.rows_per_block,
            len: self.len,
            written: self.written,
            scratch: self.scratch,
        }
    }
}

/// The `<path>.rows` sidecar path.
fn rows_sidecar(path: &Path) -> PathBuf {
    let p = path.to_path_buf();
    let mut s = p.into_os_string();
    s.push(".rows");
    PathBuf::from(s)
}

fn write_sidecar(path: &Path, len: usize) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(rows_sidecar(path))?;
    f.write_all_at(&(len as u64).to_le_bytes(), 0)?;
    Ok(f)
}

fn read_sidecar(path: &Path) -> Option<usize> {
    use std::os::unix::fs::FileExt;
    let f = std::fs::File::open(rows_sidecar(path)).ok()?;
    let mut b = [0u8; 8];
    f.read_exact_at(&mut b, 0).ok()?;
    Some(u64::from_le_bytes(b) as usize)
}

impl KvPager<FileBackend> {
    /// A fresh pager over a new file at `path` (buffered I/O): truncates both the
    /// block file and the sidecar.
    pub fn create_file(path: &Path, cols: usize, cache_blocks: usize) -> std::io::Result<Self> {
        let backend = FileBackend::create(path)?;
        let rows_file = write_sidecar(path, 0)?;
        Ok(Self::with_len(
            backend,
            Some(rows_file),
            cols,
            cache_blocks,
            0,
        ))
    }

    /// Reopen the pager at `path` without truncating: resumes the sidecar's row count,
    /// or the block file's extent when there is no sidecar.
    pub fn open_file(path: &Path, cols: usize, cache_blocks: usize) -> std::io::Result<Self> {
        let backend = FileBackend::open(path)?;
        let len = read_sidecar(path).unwrap_or_else(|| {
            backend
                .len_bytes()
                .map(|b| b as usize / (cols * 4))
                .unwrap_or(0)
        });
        let rows_file = write_sidecar(path, len)?;
        Ok(Self::resume(backend, cols, cache_blocks, len).with_rows_file(rows_file))
    }
}

impl KvPager<UringBackend> {
    /// A fresh pager over a new file at `path` (`O_DIRECT`, `depth` in-flight pages).
    pub fn create_uring(
        path: &Path,
        cols: usize,
        cache_blocks: usize,
        depth: u32,
    ) -> std::io::Result<Self> {
        let backend = UringBackend::create_direct(path, depth)?;
        let rows_file = write_sidecar(path, 0)?;
        Ok(Self::with_len(
            backend,
            Some(rows_file),
            cols,
            cache_blocks,
            0,
        ))
    }

    /// Reopen the pager at `path` (`O_DIRECT`) without truncating.
    pub fn open_uring(
        path: &Path,
        cols: usize,
        cache_blocks: usize,
        depth: u32,
    ) -> std::io::Result<Self> {
        let backend = UringBackend::open_direct(path, depth)?;
        let len = read_sidecar(path).unwrap_or_else(|| {
            backend
                .len_bytes()
                .map(|b| b as usize / (cols * 4))
                .unwrap_or(0)
        });
        let rows_file = write_sidecar(path, len)?;
        Ok(Self::resume(backend, cols, cache_blocks, len).with_rows_file(rows_file))
    }
}

impl<B: BlockBackend> KvPager<B> {
    fn with_rows_file(mut self, f: std::fs::File) -> Self {
        self.rows_file = Some(f);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row_of(pos: usize, cols: usize) -> Vec<u8> {
        (0..cols)
            .flat_map(|c| ((pos * 131 + c) as f32).to_le_bytes())
            .collect()
    }

    fn fixture(name: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("nemochonk-kvpage-{name}-{}.kv", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(rows_sidecar(&p));
        p
    }

    #[test]
    fn append_then_read_rows_is_bit_exact() {
        let path = fixture("rows");
        let cols = 512; // one KV row of the real model: 2 rows per 4 KiB block
        let mut pg = KvPager::create_file(&path, cols, 8).unwrap();
        for pos in 0..37usize {
            pg.append(pos, &row_of(pos, cols)).unwrap();
        }
        assert_eq!(pg.len(), 37);
        let sel = [0usize, 1, 2, 35, 36, 5, 5];
        let got = pg.read_rows(&sel).unwrap();
        for (i, &p) in sel.iter().enumerate() {
            assert_eq!(&got[i * cols * 4..(i + 1) * cols * 4], &row_of(p, cols)[..]);
        }
        let all = pg.read_all(37).unwrap();
        for p in 0..37 {
            assert_eq!(&all[p * cols * 4..(p + 1) * cols * 4], &row_of(p, cols)[..]);
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(rows_sidecar(&path));
    }

    #[test]
    fn truncate_then_reappend_overwrites_the_aborted_branch() {
        let path = fixture("trunc");
        let cols = 512;
        let mut pg = KvPager::create_file(&path, cols, 8).unwrap();
        for pos in 0..10usize {
            pg.append(pos, &row_of(pos, cols)).unwrap();
        }
        pg.truncate(8);
        // The aborted branch rewrites 8 with different bytes; row 9 stays beyond len.
        let mut alt = row_of(8, cols);
        alt[0] ^= 0xff;
        pg.append(8, &alt).unwrap();
        assert_eq!(pg.len(), 9);
        let got = pg.read_rows(&[8]).unwrap();
        assert_eq!(&got[..], &alt[..]);
        pg.append(9, &row_of(9, cols)).unwrap();
        let got = pg.read_rows(&[8, 9]).unwrap();
        assert_eq!(&got[..cols * 4], &alt[..]);
        assert_eq!(&got[cols * 4..], &row_of(9, cols)[..]);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(rows_sidecar(&path));
    }

    #[test]
    fn eviction_from_the_host_cache_still_reads_back_bit_exact() {
        let path = fixture("evict");
        let cols = 128; // an indexer key row: 8 rows per 4 KiB block
        let mut pg = KvPager::create_file(&path, cols, 2).unwrap(); // two resident pages: constant eviction
        for pos in 0..40usize {
            pg.append(pos, &row_of(pos, cols)).unwrap();
        }
        let sel: Vec<usize> = (0..40).rev().collect();
        let got = pg.read_rows(&sel).unwrap();
        for (i, &p) in sel.iter().enumerate() {
            assert_eq!(&got[i * cols * 4..(i + 1) * cols * 4], &row_of(p, cols)[..]);
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(rows_sidecar(&path));
    }

    #[test]
    fn reopen_resumes_the_appended_rows_exactly() {
        let path = fixture("reopen");
        let cols = 512;
        {
            let mut pg = KvPager::create_file(&path, cols, 8).unwrap();
            for pos in 0..20usize {
                pg.append(pos, &row_of(pos, cols)).unwrap();
            }
            pg.truncate(17);
            pg.append(17, &row_of(1000, cols)).unwrap(); // rewritten row
        }
        let mut pg = KvPager::open_file(&path, cols, 8).unwrap();
        assert_eq!(pg.len(), 18);
        let all = pg.read_all(18).unwrap();
        for p in 0..17 {
            assert_eq!(&all[p * cols * 4..(p + 1) * cols * 4], &row_of(p, cols)[..]);
        }
        assert_eq!(&all[17 * cols * 4..18 * cols * 4], &row_of(1000, cols)[..]);
        // Appends continue where the earlier run stopped.
        pg.append(18, &row_of(18, cols)).unwrap();
        assert_eq!(pg.len(), 19);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(rows_sidecar(&path));
    }
}
