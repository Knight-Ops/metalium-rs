//! A tensor's padding datums: read, checked against what the tensor claims, or poisoned.

use tt_device::Window;
use tt_isa::dm::{face_index, TILE_DATA, TILE_SLOT};
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Pad};

/// What `t`'s raw tiles hold past its last row or column, as `(row, col,
/// value)`.
pub fn datums<T: tt_device::Transport>(
    s: &mut Session<T>,
    t: &DramTensor,
) -> Vec<(usize, usize, f32)> {
    let [rt, ct] = t.grid();
    let raw = s.download_padded(t).expect("a download with its padding");
    let mut out = Vec::new();
    for r in 0..32 * rt {
        for c in 0..32 * ct {
            if r >= t.rows || c >= t.cols {
                out.push((r, c, raw[r * 32 * ct + c]));
            }
        }
    }
    out
}

/// `t`'s `pad()` is what its tiles hold: a claim of zero is checked datum by
/// datum (either sign).
pub fn is_honest<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor, what: &str) {
    if t.pad() == Pad::Zero {
        for (r, c, v) in datums(s, t) {
            assert!(
                v == 0.0,
                "{what}: claims zero padding, holds {v} at ({r}, {c})"
            );
        }
    }
}

/// The datums of rows `from..32` of `t`'s last tile row, as stored in GDDR.
pub fn rows_from<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &Window,
    t: &DramTensor,
    from: usize,
) -> Vec<f32> {
    // Uploads and products are queued: read what they wrote, not what was there.
    s.sync().expect("the card finishes its queue");
    let [rt, ct] = t.grid();
    let mut out = Vec::new();
    for j in 0..ct {
        let mut image = vec![0u8; TILE_SLOT as usize];
        s.device()
            .dram_read(w, t.tile(rt - 1, j), &mut image)
            .expect("a read of GDDR");
        for r in from..32 {
            for c in 0..32 {
                let at = TILE_DATA as usize + 4 * face_index(r, c);
                out.push(f32::from_le_bytes(
                    image[at..at + 4].try_into().expect("four bytes a datum"),
                ));
            }
        }
    }
    out
}

/// Write NaN into `t`'s padding rows in GDDR (its last tile row, past
/// `t.rows`), and say so in its claim.
pub fn poison_rows<T: tt_device::Transport>(s: &mut Session<T>, w: &Window, t: &DramTensor) {
    // After the queued upload, or it writes over the poison.
    s.sync().expect("the card finishes its queue");
    let [rt, ct] = t.grid();
    for j in 0..ct {
        let slot = t.tile(rt - 1, j);
        let mut image = vec![0u8; TILE_SLOT as usize];
        s.device()
            .dram_read(w, slot, &mut image)
            .expect("a read of GDDR");
        for r in (t.rows - (rt - 1) * 32)..32 {
            for c in 0..32 {
                let at = TILE_DATA as usize + 4 * face_index(r, c);
                image[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            }
        }
        s.device()
            .dram_write(w, slot, &image)
            .expect("a write to GDDR");
    }
    t.set_pad(Pad::Undefined);
}
