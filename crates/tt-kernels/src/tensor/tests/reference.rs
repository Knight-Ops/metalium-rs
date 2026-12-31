//! The list builders as they were before op records (9.7a), kept as the
//! specification `tt_isa::dm::record::expand` is held to: every record
//! must expand to exactly the entries these built, with an `op::WAIT`
//! wherever one of their lists ended inside a job.

use tt_isa::dm::{words, TILE_DATA, TILE_SLOT};

use crate::matmul::{self, Arithmetic, Staging};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::work::{blocks, Step, Work};
use crate::tensor::{DramTensor, Product};

pub fn matmul_dram(alloc: &mut DramAlloc, product: Product<'_>, units: usize) -> Result<Work> {
    let Product { a, b, how } = product;
    let ([m, ka], [kb, n]) = (a.dims(), b.dims());
    let Arithmetic { route, fidelity } = how;
    let [a_transposed, b_transposed] = product.transposed();
    let (a, b) = (a.tensor, b.tensor);
    if ka != kb {
        return Err(TensorError::Shape(format!(
            "[{m}, {ka}] @ [{kb}, {n}]: inner dimensions differ"
        )));
    }
    let k = ka;
    let (in_fmt, _) = route.formats();
    let shape = matmul::plan_in([m, k, n], route, fidelity, Staging::Slots)
        .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    if kc < kt {
        return Err(TensorError::Shape(format!(
            "[{m}, {k}] @ [{k}, {n}] would split K; not on this path"
        )));
    }
    let [mc, nc] = blocks([mt, nt], [mc, nc], units);
    // Tile (i, j) of op(X), as a list entry into L1 slot `to`.
    let fetch = |x: &DramTensor, transposed: bool, i: usize, j: usize, to: u64| -> [u32; 8] {
        let (slot, op) = if transposed {
            (x.tile(j, i), words::MoveOp::ReadTransposed)
        } else {
            (x.tile(i, j), words::MoveOp::Read)
        };
        let ch = slot.channel();
        words::Move {
            op,
            channel: u32::from(ch.index()),
            port: (i + j) as u32 % u32::from(tt_isa::dram::PORTS),
            offset: slot.offset() as u32,
            l1: to as u32,
            len: TILE_SLOT as u32,
        }
        .encode()
    };
    let c = DramTensor::alloc(alloc, m, n)?;
    let mut jobs = Vec::new();
    for i0 in (0..mt).step_by(mc) {
        let rows = mc.min(mt - i0);
        for j0 in (0..nt).step_by(nc) {
            let cols = nc.min(nt - j0);
            let tiles = [rows, kt, cols];
            let matmul::Layout {
                a_at: _,
                b_at,
                outputs,
                sems,
                init,
            } = match matmul::plan_layout_in(tiles, in_fmt, Staging::Slots) {
                Ok(l) => l,
                Err(e) => {
                    drop(c);
                    alloc.reclaim();
                    return Err(e.into());
                }
            };
            let mut list = Vec::new();
            for i in 0..rows {
                for kk in 0..kt {
                    let to = matmul::MATMUL_STAGE + (i * kt + kk) as u64 * TILE_SLOT;
                    list.push(fetch(a, a_transposed, i0 + i, kk, to));
                }
            }
            for kk in 0..kt {
                for j in 0..cols {
                    let to = b_at + (kk * cols + j) as u64 * TILE_SLOT;
                    list.push(fetch(b, b_transposed, kk, j0 + j, to));
                }
            }
            // A job of the last tile row alone computes only its rows.
            let live = matmul::LiveRows::for_job(m, i0, rows);
            let programs = matmul::programs(
                (tiles, Staging::Slots),
                route,
                fidelity,
                sems,
                live,
                &outputs,
            );

            // Only the datums go back: the packer writes nothing else, and the
            // unpacker skips the header whatever it holds (`step18_dram_matmul`).
            let mut back = Vec::with_capacity(rows * cols);
            for i in 0..rows {
                for j in 0..cols {
                    let out = outputs[i * cols + j].out;
                    let slot = c.tile(i0 + i, j0 + j);
                    let data = slot
                        .channel()
                        .range(slot.offset() + TILE_DATA, 4096)
                        .expect("inside the slot");
                    back.push(
                        words::Move {
                            op: words::MoveOp::Write,
                            channel: u32::from(data.channel().index()),
                            port: (i + j) as u32 % u32::from(tt_isa::dram::PORTS),
                            offset: data.offset() as u32,
                            l1: out as u32,
                            len: 4096,
                        }
                        .encode(),
                    );
                }
            }
            jobs.push(vec![
                Step::List {
                    what: "matmul gather",
                    entries: list,
                },
                Step::kernel(programs, init, None),
                Step::List {
                    what: "matmul scatter",
                    entries: back,
                },
            ]);
        }
    }
    let desc = crate::graph::OpDesc::new("matmul", [a, b], [&c]);
    Ok(Work { out: c, jobs, desc })
}
