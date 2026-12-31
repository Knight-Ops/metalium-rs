//! Jobs that move tiles between host memory and GDDR by the card's own reads and writes.

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::{fill, words, TILE_SLOT};
use tt_isa::dram::DramRange;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};

use super::work::{Job, Step, TransferBatch};
use crate::job::{read_bytes, read_run, slot, write_bytes, write_part, write_run, Entry};
use crate::l1::{address, DATA_BASE};
use crate::lease::Placement;

/// Tile slots a unit stages a [`host_dma_jobs`] batch in: two halves of
/// this many, a batch moving in or out of one while the other's moves go on.
pub const HOST_DMA_BATCH: usize = 64;
const _: () = assert!(2 * HOST_DMA_BATCH as u64 * TILE_SLOT <= tt_isa::l1::DATA.len());

/// The entry after which every move before it is done.
const WAIT: Entry = words::Wait::MOVES.encode();

/// `len` bytes of host memory at the NoC address `host` brought to `l1`, or sent from there where not
/// `upload`.
fn host_move(upload: bool, host: u64, l1: u32, len: u32) -> Entry {
    words::HostMove {
        op: if upload {
            words::HostOp::Read
        } else {
            words::HostOp::Write
        },
        // The address's low half; the next line has the high one.
        host_lo: host as u32,
        host_hi: (host >> 32) as u32,
        l1,
        len,
    }
    .encode()
}

/// Moves between host memory and tiles `tiles` of the tensor `x`, by the
/// card (`tt_isa::dm::op::HOST_READ` / `HOST_WRITE`), one job a unit, each
/// unit a contiguous run of the tiles. In host memory tile `k` is at
/// `host + (k - tiles.start) * TILE_SLOT`, its datums `TILE_DATA` in -- the
/// same stride and offset as tile slots in L1, so a batch is one host move of
/// its consecutive slots and one record (`record::READ_RUN` /
/// `record::WRITE_RUN`) for its tiles in GDDR. An upload writes the datums
/// (a slot's header is the unpacker's to skip, as a kernel's outputs'); a
/// download brings whole slots.
///
/// Each unit's tiles go in batches of [`HOST_DMA_BATCH`], alternating
/// halves of its staging: batch `b + 1` comes in while batch `b` goes out. An
/// upload is a [`Step::Transfer`] of depth two (B brings a batch in, NC
/// writes it, and the half batch `b + 2` refills is free once NC's writes are
/// acknowledged); a download is a list on B, a `WAIT` between its batches.
/// The data arena must be free of other work: the lists run behind
/// everything queued before them on the unit, whose lists end with their
/// kernels done.
pub fn host_dma_jobs(
    x: TensorRef,
    tiles: std::ops::Range<usize>,
    upload: bool,
    host: u64,
    units: usize,
) -> Vec<Job> {
    let len = tiles.len();
    let units = units.max(1).min(len.max(1));
    // Batch `b`, tiles `f..f + n`: its slots in L1 and its place in host memory.
    let at = |b: usize| slot(DATA_BASE, b % 2 * HOST_DMA_BATCH);
    let in_host = |b: usize, f: usize, n: usize| {
        let h = host + (f - tiles.start) as u64 * TILE_SLOT;
        host_move(upload, h, at(b), n as u32 * SLOT_BYTES)
    };
    (0..units)
        .map(|u| {
            let run = tiles.start + u * len / units..tiles.start + (u + 1) * len / units;
            let batches = run
                .clone()
                .step_by(HOST_DMA_BATCH)
                .map(|f| (f, HOST_DMA_BATCH.min(run.end - f)))
                .enumerate();
            if upload {
                let batches = batches.map(|(b, (f, n))| TransferBatch {
                    read: vec![in_host(b, f, n)],
                    write: write_run(at(b), &x, f..f + n).to_vec(),
                });
                return vec![Step::Transfer {
                    what: "host dma upload",
                    depth: 2,
                    batches: batches.collect(),
                }];
            }
            let batches = batches.map(|(b, (f, n))| {
                let read = read_run(&x, f..f + n, 0, at(b));
                (read.to_vec(), in_host(b, f, n))
            });
            vec![Step::List {
                what: "host dma download",
                entries: taking_turns(batches),
            }]
        })
        .collect()
}

/// A download's list: each batch's reads from GDDR and the move that sends what they brought to the
/// host. Batch `b + 1` comes in while batch `b` goes out.
fn taking_turns(batches: impl Iterator<Item = (Vec<Entry>, Entry)>) -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut out = None;
    for (read, send) in batches {
        entries.extend(out.replace(send));
        entries.extend(read);
        entries.push(WAIT);
    }
    entries.extend(out);
    entries.push(WAIT);
    entries
}

/// Packed tiles (`slot` bytes a tile, its values from `values` in, `data` bytes long) moved
/// from host memory to their slots in `placement`, by the card: in host memory tile `k` is at
/// `host + (k - tiles.start) * slot`, the same stride as its batch in L1. One job a unit, each a
/// contiguous run of the tiles, in batches of [`HOST_DMA_BATCH`] alternating halves of its
/// staging, as [`host_dma_jobs`]' upload: B brings a batch in from the host (`HOST_READ`), NC
/// writes each tile's data to its slot (`WRITE`, the entry `crate::bfp::compress` scatters
/// with), so any layout (interleaved or by column) and any slot size is written where it lies.
/// The data arena must be free of other work, as for [`host_dma_jobs`].
pub fn host_packed_upload_jobs(
    placement: &Placement,
    slot: u32,
    [values, data]: [u32; 2],
    tiles: std::ops::Range<usize>,
    host: u64,
    units: usize,
) -> Vec<Job> {
    assert!(
        slot % 64 == 0 && values + data <= slot,
        "a packed tile fits its slot"
    );
    let len = tiles.len();
    let units = units.max(1).min(len.max(1));
    let at = |b: usize| DATA_BASE + ((b % 2) * HOST_DMA_BATCH) as u32 * slot;
    (0..units)
        .map(|u| {
            let run = tiles.start + u * len / units..tiles.start + (u + 1) * len / units;
            let batches = run
                .clone()
                .step_by(HOST_DMA_BATCH)
                .enumerate()
                .map(|(b, f)| {
                    let n = HOST_DMA_BATCH.min(run.end - f);
                    let h = host + (f - tiles.start) as u64 * u64::from(slot);
                    let l1 = at(b);
                    let part = values..values + data;
                    let tile = |k: usize| {
                        let from = l1 + k as u32 * slot;
                        write_part(from, placement.slot(f + k), part.clone(), 0)
                    };
                    TransferBatch {
                        read: vec![host_move(true, h, l1, n as u32 * slot)],
                        write: (0..n).map(tile).collect(),
                    }
                });
            vec![Step::Transfer {
                what: "host packed upload",
                depth: 2,
                batches: batches.collect(),
            }]
        })
        .collect()
}

/// Whole tile slots moved between GDDR and host memory as they lie, header and all, so of any storage
/// format, layout and mix of sizes: slot `k` at `host` plus the bytes of the slots before it. As
/// [`host_dma_jobs`], a contiguous share a unit in batches of [`HOST_DMA_BATCH`]: an upload is a
/// transfer (B brings a batch in from the host, NC writes its slots), a download a list on B. What
/// a download brought, an upload puts back in slots of the same sizes, wherever they are. The data
/// arena must be free of other work, as for [`host_dma_jobs`].
pub fn host_slot_jobs(slots: &[DramRange], upload: bool, host: u64, units: usize) -> Vec<Job> {
    let mut starts = Vec::with_capacity(slots.len() + 1);
    let mut end = 0u64;
    for s in slots {
        assert!(
            s.offset() % 64 == 0 && s.len() % 64 == 0 && s.len() <= TILE_SLOT,
            "a tile's slot: {s:?}"
        );
        starts.push(end);
        end += s.len();
    }
    starts.push(end);
    let len = slots.len();
    let units = units.max(1).min(len.max(1));
    let half = |b: usize| slot(DATA_BASE, b % 2 * HOST_DMA_BATCH);
    (0..units)
        .map(|u| {
            let run = u * len / units..(u + 1) * len / units;
            let batches = run
                .clone()
                .step_by(HOST_DMA_BATCH)
                .enumerate()
                .map(|(b, first)| {
                    let last = (first + HOST_DMA_BATCH).min(run.end);
                    let (h, l1) = (host + starts[first], half(b));
                    // Within the batch's half of the arena, as every slot is at most a tile's.
                    let after = |k: usize| address(starts[k] - starts[first]);
                    let whole = host_move(upload, h, l1, after(last));
                    let each = (first..last).map(|k| {
                        let (s, at) = (slots[k], l1 + after(k));
                        match upload {
                            true => write_bytes(at, s, 0..s.len32(), 0),
                            false => read_bytes(s, 0..s.len32(), 0, at),
                        }
                    });
                    (each.collect::<Vec<_>>(), whole)
                });
            if upload {
                let batches = batches.map(|(each, whole)| TransferBatch {
                    read: vec![whole],
                    write: each,
                });
                return vec![Step::Transfer {
                    what: "host slots upload",
                    depth: 2,
                    batches: batches.collect(),
                }];
            }
            vec![Step::List {
                what: "host slots download",
                entries: taking_turns(batches),
            }]
        })
        .collect()
}

/// One run of bytes [`host_bytes_upload_jobs`] writes: `len` bytes of pinned host memory at NoC
/// address `host` to `offset` on GDDR channel `channel`, both 64-byte aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostBytes {
    pub channel: u32,
    pub offset: u64,
    pub len: u64,
    pub host: u64,
}

/// The most bytes one [`host_bytes_upload_jobs`] batch moves: a half of the staging
/// [`host_dma_jobs`] uses.
pub const HOST_BYTES_PIECE: u64 = (HOST_DMA_BATCH as u64 * TILE_SLOT) / 64 * 64;

/// Raw bytes moved from host memory to GDDR by the card, with no tile semantics (a trace's
/// stored stream: `Session::end_trace`). Each run is cut into pieces of at most
/// [`HOST_BYTES_PIECE`], dealt out to `units` in contiguous shares, and each unit's are one
/// [`Step::Transfer`] as [`host_packed_upload_jobs`]' are: B brings a piece in from the host
/// (`HOST_READ`) into one half of its staging, NC writes it to its place (`WRITE`, on the NIU and
/// port its writes own), the halves taking turns. The data arena must be free of other work, as
/// for [`host_dma_jobs`].
pub fn host_bytes_upload_jobs(runs: &[HostBytes], units: usize) -> Vec<Job> {
    let mut pieces: Vec<HostBytes> = Vec::new();
    for r in runs {
        assert!(
            r.offset % 64 == 0 && r.host % 64 == 0,
            "a run of bytes starts 64-byte aligned on both sides: {r:?}"
        );
        let mut at = 0;
        while at < r.len {
            let host = r.host + at;
            // A host move never crosses a 4 GiB boundary of its address (`HOST_READ`).
            let to_boundary = (1u64 << 32) - (host & 0xffff_ffff);
            let len = HOST_BYTES_PIECE.min(r.len - at).min(to_boundary);
            pieces.push(HostBytes {
                len,
                offset: r.offset + at,
                host,
                ..*r
            });
            at += len;
        }
    }
    let len = pieces.len();
    let units = units.max(1).min(len.max(1));
    let at = |b: usize| DATA_BASE + (b % 2) as u32 * address(HOST_BYTES_PIECE);
    (0..units)
        .map(|u| {
            let share = &pieces[u * len / units..(u + 1) * len / units];
            let batches = share
                .iter()
                .enumerate()
                .map(|(b, p)| {
                    let l1 = at(b);
                    TransferBatch {
                        read: vec![host_move(true, p.host, l1, address(p.len))],
                        write: vec![words::Move {
                            op: words::MoveOp::Write,
                            channel: p.channel,
                            port: 0,
                            offset: address(p.offset),
                            l1,
                            len: address(p.len),
                        }
                        .encode()],
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "host bytes upload",
                depth: 2,
                batches,
            }]
        })
        .collect()
}

/// Bytes between rows of a row-major tensor in host memory for
/// [`row_major_dma_jobs`]: its row's bytes, rounded up to 64 so every row
/// starts congruent with L1 as the card's DMA requires.
pub fn row_major_stride(cols: usize) -> usize {
    (cols * 4).next_multiple_of(64)
}

/// Moves between a row-major `[rows, cols]` matrix in host memory (rows
/// [`row_major_stride`] bytes apart from `host`) and the tensor `x`'s tiles
/// in GDDR, the tile layout made on the card: one job a unit. The matrix goes
/// in chunks -- a tile row's 32 rows, across up to [`TILIZE_CHUNK`] tile
/// columns -- dealt out to the units in turn, so a short wide tensor still
/// uses them all. An upload brings a chunk's rows into L1 (one host move for
/// a whole band, else one a row), `TILIZE`s each tile into a slot, and
/// `WRITE_RUN`s the slots' datums to GDDR; a download `READ_RUN`s the slots,
/// `UNTILIZE`s them into rows, and sends the rows to the host. Rows and
/// columns past the matrix are zeros going up and never written coming back.
/// The data arena must be free of other work, as for [`host_dma_jobs`].
pub fn row_major_dma_jobs(
    x: TensorRef,
    [rows, cols]: [usize; 2],
    upload: bool,
    host: u64,
    units: usize,
) -> Vec<Job> {
    let (rt, ct) = (rows.div_ceil(32).max(1), cols.div_ceil(32).max(1));
    // Chunks small enough to spread over the units, and to fit the arena.
    let per_unit = (rt * ct).div_ceil(units.max(1));
    let width = TILIZE_CHUNK.min(ct).min(per_unit.max(1));
    let chunks: Vec<TilizeChunk> = (0..rt)
        .flat_map(|i| {
            (0..ct).step_by(width).map(move |j0| TilizeChunk {
                dims: [rows, cols],
                i,
                j0,
                n: width.min(ct - j0),
            })
        })
        .collect();
    let units = units.max(1).min(chunks.len());
    let slots = DATA_BASE;
    // Each `TILIZE` / `UNTILIZE` waits for every move before it, so the next chunk's moves into the
    // band and the slots never overtake this one's out of them. An upload's chunk is one transfer
    // batch at depth one: B brings the rows in and tilizes them into the slots, NC writes the slots
    // out, and only then does B bring the next chunk's rows.
    let up = |chunk: &TilizeChunk| {
        let mut read = chunk.host_moves(true, host);
        read.extend(chunk.tiles_laid(words::TilizeOp::Tilize));
        TransferBatch {
            read,
            write: write_run(slots, &x, chunk.tiles()).to_vec(),
        }
    };
    let down = |chunk: &TilizeChunk| {
        let mut entries = read_run(&x, chunk.tiles(), 0, slots).to_vec();
        entries.extend(chunk.tiles_laid(words::TilizeOp::Untilize));
        entries.extend(chunk.host_moves(false, host));
        entries
    };
    (0..units)
        .map(|u| {
            let chunks = chunks.iter().skip(u).step_by(units);
            vec![if upload {
                Step::Transfer {
                    what: "host dma upload, tilized on the card",
                    depth: 1,
                    batches: chunks.map(up).collect(),
                }
            } else {
                Step::List {
                    what: "host dma download, untilized on the card",
                    entries: chunks.flat_map(down).chain([WAIT]).collect(),
                }
            }]
        })
        .collect()
}

/// A tile row's `n` tile columns from `j0` of a row-major `dims` matrix: what
/// [`row_major_dma_jobs`] moves at a time, its rows in a band of L1 and its tiles in the slots before it.
#[derive(Clone, Copy)]
struct TilizeChunk {
    dims: [usize; 2],
    i: usize,
    j0: usize,
    n: usize,
}

impl TilizeChunk {
    /// Where the rows lie in L1.
    const BAND: u32 = DATA_BASE + TILIZE_CHUNK as u32 * SLOT_BYTES;

    fn grid_cols(&self) -> usize {
        self.dims[1].div_ceil(32).max(1)
    }

    /// Its tiles' numbers in the tensor.
    fn tiles(&self) -> std::ops::Range<usize> {
        let first = self.i * self.grid_cols() + self.j0;
        first..first + self.n
    }

    /// Whether it is its tile row's whole band of rows.
    fn whole(&self) -> bool {
        self.n == self.grid_cols()
    }

    /// The matrix's rows it holds: padding rows are neither brought nor sent.
    fn valid_rows(&self) -> usize {
        (self.dims[0] - 32 * self.i).min(32)
    }

    /// Bytes from a row of the band to the next: the host's for a whole one, else the chunk's width.
    fn l1_stride(&self) -> u32 {
        match self.whole() {
            true => row_major_stride(self.dims[1]) as u32,
            false => self.n as u32 * 128,
        }
    }

    /// Its rows between `host` and the band: one move for a whole band, else a move a row.
    fn host_moves(&self, upload: bool, host: u64) -> Vec<Entry> {
        let stride = row_major_stride(self.dims[1]) as u64;
        let (rows, left) = (self.valid_rows() as u64, self.j0 as u64 * 128);
        let first = host + 32 * self.i as u64 * stride + left;
        if self.whole() {
            return vec![host_move(upload, first, Self::BAND, address(rows * stride))];
        }
        // The last chunk ends at the row's end (past it, the next row's columns, which a download
        // must not overwrite).
        let row_bytes = self.dims[1] as u64 * 4;
        let len = address((row_bytes - left).next_multiple_of(64)).min(self.l1_stride());
        (0..rows)
            .map(|r| {
                // A row of the chunk's band, 32 at most.
                let l1 = Self::BAND + r as u32 * self.l1_stride();
                host_move(upload, first + r * stride, l1, len)
            })
            .collect()
    }

    /// `op` for each tile, between the band and its slot.
    fn tiles_laid(&self, op: words::TilizeOp) -> impl Iterator<Item = Entry> + '_ {
        (0..self.n).map(move |k| {
            let columns = (self.dims[1] - 32 * (self.j0 + k)).min(32) as u32;
            let row = Self::BAND + k as u32 * 128;
            let tile = slot(DATA_BASE, k) + SLOT_DATA;
            let valid = fill::param(self.valid_rows() as u32, columns);
            words::Tilize {
                op,
                block: row,
                stride: self.l1_stride(),
                slot: tile,
                valid,
            }
            .encode()
        })
    }
}

/// Most tile columns a [`row_major_dma_jobs`] chunk spans: its slots and its
/// band of rows (32 of them, 128 bytes a tile column) inside the data arena,
/// for any matrix whose padded row fits the band (a wider one goes a chunk
/// at a time, a move a row).
pub const TILIZE_CHUNK: usize = 96;
const _: () = assert!(TILIZE_CHUNK as u64 * (TILE_SLOT + 32 * 128) <= tt_isa::l1::DATA.len());
