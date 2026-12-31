//! A key/value cache laid by **block** of positions, the unit a sparse attention chooses by, so that
//! a chosen block of a head is one read of the card's memory
//! ([ADR 0009](../../../docs/adr/0009-sparse-attention-gathers-its-chosen-keys.md)).
//!
//! A block of `block` consecutive positions by one key/value head's `d` columns is `block d = 1,024`
//! values, one tile slot. In the slot they lie in memory order, position by position: datum `p d + c`
//! is position `p`'s column `c`. The tensor's grid is `[blocks, kv heads]` tiles. Read as Burn reads
//! a tensor it is the `[blocks, kv, 2, 2, 16, 16]` face grid of those values, so every op over it
//! has a composition.
//!
//! In a cache of ordinary tiles a chosen block of four positions of 256 columns is 16 pieces of 128
//! bytes (BF16), read at 59 GB/s on the card against 451 for whole blocks.
//!
//! - [`write_blocks`]: positions' rows written where they go, for a step and a chunk alike;
//! - [`take_blocks`]: chosen blocks as an ordinary tensor of rows, for one query's attention;
//! - [`crate::chosen_attention`]: a chunk's rows, each over the blocks it chose.
//!
//! All of it moves data and computes nothing: bit for bit.

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::dm::record::{ScatterRowsFlags, ScatterRowsWord, SelectRowsFlags, SelectRowsWord};
use tt_isa::dm::{record, words, TILE_DATA, TILE_SLOT};
use tt_isa::isa::generated::typed;
use tt_isa::isa::{Bits, Instruction};
use tt_isa::sync::{self, Unit};
use tt_isa::tile::L1Format;

use crate::datapath as dp;
use crate::emit;
use crate::matmul;
use crate::memo::KeptPrograms;
use crate::sfpu::kernel as sk;
use crate::tensor::{
    DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError, TransferBatch, Work,
};

/// The values of a tile, and so of a block of positions by a head's columns.
pub const TILE_VALUES: usize = 1024;

/// Whether positions in blocks of `block` of heads of `d` columns make whole slots.
pub const fn blocks_fit(block: usize, d: usize) -> bool {
    block > 0 && d > 0 && d % 32 == 0 && block * d == TILE_VALUES
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("a cache laid by block: {what}"))
}

/// `(bytes a value, bytes a slot's values)` of a cache of `kv`.
pub(crate) fn sizes(kv: Elem) -> Result<(usize, u64)> {
    match kv {
        Elem::BF16 => Ok((2, 2048)),
        Elem::F32 => Ok((4, 4096)),
        _ => Err(shape_error(format!("{kv:?} values: F32 or BF16"))),
    }
}

/// `SELECT_ROWS` of `count` whole blocks of head `h`, their ids along a row at `idx`
/// ([`record::SELECT_ROWS`]), one after another from `to`.
pub(crate) fn read_blocks(
    cache: &DramTensor,
    h: usize,
    idx: u64,
    count: usize,
    to: u64,
) -> [[u32; 8]; 3] {
    let mut word = SelectRowsWord::dense(0);
    if cache.elem == Elem::BF16 {
        word = word.with(SelectRowsFlags::BF16);
    }
    let r = cache.tensor_ref().encode();
    [
        record::SelectRows {
            idx_at: idx as u32,
            count: count as u32,
            bound: cache.grid()[0] as u32,
            j0: h as u32,
            cols: 32,
            stage_at: to as u32,
            word,
        }
        .encode(),
        r[0],
        r[1],
    ]
}

/// `tiles` in order, each `(the L1 address of a 32 x 32 block's first datum in rows pitch bytes
/// apart, its slot's index)`, packed as tiles of `kv` at `out + index b_slot`, as one step. The
/// slots must be consecutive. BF16 goes through `SrcA` and `MOVA2D` into 32-bit `Dst`, which widens
/// every pattern exactly, F32 by `UnpackToDst`: data movement only, bit for bit either way.
pub(crate) fn tile_step(blocks: &[u64], pitch: u32, out: u64, kv: Elem) -> Result<Step> {
    static KEPT: KeptPrograms<(Vec<u64>, u32, u64, Elem), Step> =
        KeptPrograms::new("block tileize steps");
    KEPT.get_or_try_build((blocks.to_vec(), pitch, out, kv), (), |keep, k, ()| {
        let (blocks, pitch, out, kv) = k;
        let (roles, init) = tile_roles(blocks, *pitch, *out, *kv)?;
        Ok(Step::kernel(keep.plain(roles), init, None))
    })
}

/// [`tile_step`]'s programs, and what its semaphores start as.
fn tile_roles(
    blocks: &[u64],
    pitch: u32,
    out: u64,
    kv: Elem,
) -> Result<([Vec<Instruction>; 3], Vec<crate::runtime::SemaphoreInit>)> {
    /// Tiles `Dst` holds at a time: half of it, the other half being packed.
    const GROUP: usize = 4;
    let half_row = |g: usize| (g % 2 * GROUP) as u32 * dp::TILE_DST_ROWS;
    let layout = sk::plan_layout(1, sk::Operands::Unary).map_err(shape_error)?;
    let sems = layout.sems;
    let refused = |e: dp::TileizeError| shape_error(format!("a tileize: {e:?}"));
    let (format, slot) = match kv {
        Elem::BF16 => (
            L1Format::Bf16,
            tt_isa::format::TileFormat::BF16.slot_bytes(),
        ),
        _ => (L1Format::Fp32, TILE_SLOT),
    };
    let bf16 = format == L1Format::Bf16;
    let into = if bf16 {
        dp::TileizeInto::SrcA
    } else {
        dp::TileizeInto::Dst
    };
    let groups = blocks.len().div_ceil(GROUP);

    let mut unpack = if bf16 {
        dp::src_thread_config()
    } else {
        dp::thread_config()
    };
    unpack.extend(dp::clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    dp::unpack_tileize_block_config(&mut words, format, into, blocks[0], pitch).map_err(refused)?;
    use tt_isa::cfg::generated::alu;
    emit::built(words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1));
    if bf16 {
        emit::built(words.set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1));
    }
    unpack.extend(dp::config_program(&words));
    let mut math = if bf16 {
        matmul::math_prelude()
    } else {
        vec![dp::state_id()]
    };
    let mut pack = vec![dp::state_id()];
    // Two halves of `Dst`: a second place free while the step runs.
    pack.push(sync::post(sems.free));
    let ready = if bf16 { sems.computed } else { sems.unpacked };
    let mut banks = tt_isa::matrix::Banks::after_reset();
    for (g, group) in blocks.chunks(GROUP).enumerate() {
        let row = half_row(g);
        if bf16 {
            math.extend(sync::take(sems.free, Before::MATRIX));
        } else {
            unpack.extend(sync::take(sems.free, Before::UNPACKER));
        }
        for (i, &first) in group.iter().enumerate() {
            let to = row + i as u32 * dp::TILE_DST_ROWS;
            if bf16 {
                unpack.extend(dp::unpack_tileize_block_to_srca(first, true).map_err(refused)?);
                let (_, mut loaded) = banks.unpack_a(dp::UNPACK);
                for r in 0..8 {
                    let (i, next) = loaded.mova2d(typed::Mova2D {
                        move8_rows: Bits::ONE,
                        src_row: emit::src_row(8 * r),
                        dst_row: emit::dst_row(to + 8 * r),
                        ..typed::Mova2D::ZERO
                    });
                    math.push(i);
                    loaded = next;
                }
                let (i, next) = loaded.release_a();
                math.push(i);
                banks = next;
            } else {
                unpack.extend(dp::unpack_tileize_block_to_dst(first, to).map_err(refused)?);
            }
        }
        if bf16 {
            math.extend(sync::post_after(Unit::Matrix, ready));
        } else {
            unpack.extend(sync::post_after(Unit::Unpacker0, ready));
        }
        pack.extend(sync::take(ready, Before::PACKER));
        let mut words = ConfigWords::new();
        dp::pack_face_order_config_as(
            &mut words,
            out + (g * GROUP) as u64 * slot + TILE_DATA,
            row,
            group.len() as u32,
            slot as u32,
            format,
        )
        .map_err(|e| shape_error(format!("a face-order pack: {e:?}")))?;
        pack.extend(dp::pack_with_config(
            &words,
            &dp::pack_face_order_body(group.len() as u32),
        ));
        pack.extend(sync::post_after(Unit::Packer, sems.free));
    }
    debug_assert!(groups > 0);
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    // Left as a plain tile unpack configures it: no later program inherits the tileize.
    let mut plain = ConfigWords::new();
    dp::tile_unpack_config(&mut plain, blocks[0]);
    unpack.extend(dp::config_program(&plain));
    if bf16 {
        math.push(backend::wait_for_matrix(Before::EVERYTHING));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    // The place added, taken back: every semaphore as it was found.
    pack.extend(sync::take(sems.free, Before::PACKER));
    Ok(([unpack, math, pack], layout.init))
}

/// Positions' keys or values written over `cache`'s in place, one write a position and head.
/// `values` holds head `h`'s rows, `positions`' in order, from its element `heads[h]` on: `t` rows of
/// `d` columns from a tile column, in whole tile rows or inside one. `positions` is `[1, t]` or
/// `[t, 1]` I32, read where it lies, so a trace writes at the positions it finds; one past the cache
/// is the mover's `DOMAIN`. Of a position named twice, within 32, the last row is written.
pub fn write_blocks(
    cache: &DramTensor,
    positions: &DramTensor,
    values: &DramTensor,
    heads: &[[usize; 2]],
    d: usize,
) -> Result<Vec<Job>> {
    positions.expect("positions", Elem::I32)?;
    let column = positions.cols == 1;
    let t = positions.rows * positions.cols;
    let block = TILE_VALUES / d.max(1);
    let [blocks, kv] = cache.grid();
    let lies = |&[r, c]: &[usize; 2]| {
        c % 32 == 0
            && c + d <= values.cols
            && r + t <= values.rows
            && (r % 32 == 0 || r % 32 + t <= 32)
    };
    if !cache.placement.owned() {
        return Err(shape_error(
            "a view's slots are another tensor's: write that one",
        ));
    }
    if !blocks_fit(block, d)
        || t == 0
        || positions.rows.min(positions.cols) != 1
        || heads.len() != kv
        || values.elem != cache.elem
        || !heads.iter().all(lies)
        || blocks * block > i32::MAX as usize / 32
    {
        return Err(shape_error(format!(
            "{t} positions of {d} columns at {heads:?} of [{}, {}] {:?} values, into {blocks} blocks \
             of {kv} heads of {:?}",
            values.rows, values.cols, values.elem, cache.elem
        )));
    }
    let (datum, _) = sizes(cache.elem)?;
    let (dt, pitch, line) = (d / 32, (d * datum) as u64, (16 * datum) as u64);
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("block write positions", 2 * TILE_SLOT, 64, 0..1);
    let tiles = req.scratch("block write tiles", 2 * dt as u64 * TILE_SLOT, 64, 0..1);
    let run = 32 * pitch + 64;
    let rows = req.scratch("block write rows", 2 * run, 64, 0..1);
    let plan = req.plan(crate::l1::arena()).map_err(shape_error)?;
    let [idx, tiles, rows] = [idx, tiles, rows].map(|b| plan.addr(b));
    let ports = u32::from(tt_isa::dram::PORTS);
    let read = |range: tt_isa::dram::DramRange, skip: u64, len: u64, to: u64, port: usize| {
        words::Move {
            op: words::MoveOp::Read,
            channel: u32::from(range.channel().index()),
            port: port as u32 % ports,
            offset: (range.offset() + skip) as u32,
            l1: (to + skip) as u32,
            len: len as u32,
        }
        .encode()
    };
    let mut flags = ScatterRowsFlags::empty();
    flags.set(ScatterRowsFlags::BF16, cache.elem == Elem::BF16);
    flags.set(ScatterRowsFlags::COLUMN, column);
    let word = ScatterRowsWord::dense(block as u32).with(flags);
    let to = cache.tensor_ref().encode();
    let batch = |b: usize, h: usize| {
        let count = 32.min(t - 32 * b);
        let slot = (b % 2) as u64;
        let (at, tiles) = (idx + slot * TILE_SLOT, tiles + slot * dt as u64 * TILE_SLOT);
        let stage = rows + slot * run + TILE_DATA;
        let index = if column {
            positions.tile(b, 0)
        } else {
            positions.tile(0, b)
        };
        // Sixteen or fewer lie in face 0 alone.
        let mut gather = vec![match (count, column) {
            (1..=16, true) => read(index, TILE_DATA, count as u64 * 64, at, 0),
            (1..=16, false) => read(index, TILE_DATA, 64, at, 0),
            _ => read(index, 0, index.len(), at, 0),
        }];
        let [r0, c0] = [heads[h][0] + 32 * b, heads[h][1]];
        let first = r0 % 32;
        for c in 0..dt {
            let range = values.tile(r0 / 32, c0 / 32 + c);
            gather.push(read(
                range,
                0,
                range.len(),
                tiles + c as u64 * TILE_SLOT,
                c + 1,
            ));
        }
        // Each face's lines of the rows, laid along them.
        for c in 0..dt {
            for (from, end) in [
                (first, 16.min(first + count)),
                (first.max(16), first + count),
            ] {
                if from >= end {
                    continue;
                }
                for side in 0..2 {
                    let face = (from / 16 * 2 + side) as u64;
                    let src = tiles
                        + c as u64 * TILE_SLOT
                        + TILE_DATA
                        + (face * 16 + from as u64 % 16) * line;
                    let dst =
                        stage + (from - first) as u64 * pitch + (c as u64 * 2 + side as u64) * line;
                    let reps = (end - from) as u32;
                    let (reps, steps) = match reps {
                        1 => (0, words::RepSteps::NONE),
                        n => (
                            n,
                            words::RepSteps {
                                src: line as u16,
                                dst: pitch as u16,
                            },
                        ),
                    };
                    gather.push(
                        words::L1Copy {
                            op: words::CopyOp::Words,
                            src: src as u32,
                            dst: dst as u32,
                            count: line as u32 / 4,
                            src_stride: 4,
                            dst_stride: 4,
                            reps,
                            steps,
                        }
                        .encode(),
                    );
                }
            }
        }
        let write = record::ScatterRows {
            idx_at: at as u32,
            count: count as u32,
            bound: (blocks * block) as u32,
            j0: h as u32,
            cols: 1,
            stage_at: stage as u32,
            word,
        }
        .encode();
        TransferBatch {
            read: gather,
            write: vec![write, to[0], to[1]],
        }
    };
    // Two of one position 32 apart or more go through different jobs: the caller names none twice.
    Ok((0..kv)
        .flat_map(|h| (0..t.div_ceil(32)).map(move |b| (b, h)))
        .map(|(b, h)| {
            vec![Step::Transfer {
                what: "block cache write",
                depth: 2,
                batches: vec![batch(b, h)],
            }]
        })
        .collect())
}

/// The jobs [`write_blocks`] makes for `t` positions of `kv` heads.
pub fn write_work(t: usize, kv: usize) -> usize {
    t.div_ceil(32) * kv
}

/// The blocks `ids` (`[1, n]` I32) of every head, as an ordinary tensor of rows, `[kv n block, d]`
/// in `cache`'s element: head `h`'s from row `h n block`, `ids`' in order. `n block` is whole tile
/// rows. An id past the cache is the mover's `DOMAIN`.
pub fn take_blocks(
    alloc: &mut DramAlloc,
    cache: &DramTensor,
    ids: &DramTensor,
    d: usize,
    units: usize,
) -> Result<Work> {
    ids.expect("ids", Elem::I32)?;
    let block = TILE_VALUES / d.max(1);
    let kv = cache.grid()[1];
    let n = ids.cols;
    if !blocks_fit(block, d) || ids.rows != 1 || n == 0 || n * block % 32 != 0 {
        return Err(shape_error(format!(
            "blocks of {d} columns by [{}, {n}] ids: whole tile rows of blocks of {block}",
            ids.rows
        )));
    }
    let (datum, slot_values) = sizes(cache.elem)?;
    let (dt, pitch, a_row) = (d / 32, d * datum, 32 / block);
    let mut req = crate::l1::Requirements::new(1);
    let raw_bytes = 32 * pitch as u64 + 64;
    let slot = if datum == 2 {
        tt_isa::format::TileFormat::BF16.slot_bytes()
    } else {
        TILE_SLOT
    };
    let idx = req.scratch("block take ids", 2 * 2048 + 64, 64, 0..1);
    let raw = req.scratch("block take rows", 2 * raw_bytes, 64, 0..1);
    let tiles = req.scratch("block take tiles", 2 * dt as u64 * slot, 64, 0..1);
    let plan = req.plan(crate::l1::arena()).map_err(shape_error)?;
    let [idx, raw, tiles] = [idx, raw, tiles].map(|b| plan.addr(b));
    let ports = u32::from(tt_isa::dram::PORTS);
    let kernels: Vec<Step> = (0..2u64)
        .map(|half| {
            let first = raw + half * raw_bytes + TILE_DATA;
            let from: Vec<u64> = (0..dt).map(|c| first + (c * 32 * datum) as u64).collect();
            let step = tile_step(
                &from,
                pitch as u32,
                tiles + half * dt as u64 * slot,
                cache.elem,
            )?;
            Ok(step.in_half(half as u8))
        })
        .collect::<Result<_>>()?;
    let out = DramTensor::alloc_elem(alloc, kv * n * block, d, cache.elem)?;
    let rows = n / a_row;
    let jobs = crate::tensor::runs(kv * rows, units, kv * rows)
        .into_iter()
        .map(|run| {
            run.enumerate()
                .flat_map(|(at, item)| {
                    let (h, i, half) = (item / rows, item % rows, (at % 2) as u64);
                    let (c, w) = (i * a_row / 32, i * a_row % 32);
                    let from = ids.tile(0, c);
                    let idx = idx + half * 2048;
                    // The face rows its ids lie in.
                    let mut gather: Vec<[u32; 8]> = (w / 16..=(w + a_row - 1) / 16)
                        .map(|f| {
                            let skip = TILE_DATA + f as u64 * 1024;
                            words::Move {
                                op: words::MoveOp::Read,
                                channel: u32::from(from.channel().index()),
                                port: f as u32 % ports,
                                offset: (from.offset() + skip) as u32,
                                l1: (idx + skip) as u32,
                                len: 64,
                            }
                            .encode()
                        })
                        .collect();
                    let first = idx + (w / 16 * 1024 + w % 16 * 4) as u64;
                    gather.extend(read_blocks(
                        cache,
                        h,
                        first,
                        a_row,
                        raw + half * raw_bytes + TILE_DATA,
                    ));
                    let scatter = (0..dt)
                        .map(|c| {
                            let to = out.tile(h * rows + i, c);
                            words::Move {
                                op: words::MoveOp::Write,
                                channel: u32::from(to.channel().index()),
                                port: c as u32 % ports,
                                offset: (to.offset() + TILE_DATA) as u32,
                                l1: (tiles + (half * dt as u64 + c as u64) * slot + TILE_DATA)
                                    as u32,
                                len: slot_values as u32,
                            }
                            .encode()
                        })
                        .collect();
                    [
                        Step::List {
                            what: "block take",
                            entries: gather,
                        },
                        kernels[half as usize].clone(),
                        Step::List {
                            what: "block take write",
                            entries: scatter,
                        },
                    ]
                })
                .collect()
        })
        .collect();
    out.set_pad(crate::tensor::Pad::Zero);
    Ok(Work {
        desc: crate::graph::OpDesc::new("take_blocks", [cache, ids], [&out]),
        out,
        jobs,
    })
}
