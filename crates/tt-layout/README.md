# tt-layout

Converts between a strided row-major tensor and the tile images the unpacker reads, on the host. Shippable,
`#![forbid(unsafe_code)]`, depends only on `tt-isa`.

`tt_isa::tile::TileDescriptor` decides what a tile looks like; this crate walks the tensor in the order the descriptor
implies. The usual 32x32 tile of four 16x16 faces is `Layout::tt_metal_32x32`.

## API

| Item | What it is |
|---|---|
| `tilize(&TensorView, &Layout) -> Vec<u8>` | A tensor to a contiguous run of tile images, tiles in row-major order |
| `detilize(..)` | The inverse, into a `TensorViewMut`; drops the padding |
| `Layout` | A `[batch, rows, cols]` tensor mapped onto a grid of tiles |
| `TensorView`, `TensorViewMut` | Strided views of host bytes, the shape in which Burn hands tensors over |
| `HostDtype` | `F32`, `Bf16`, `F16` |
| `PadValue` | What fills a ragged edge. Only `Zero`: right for a sum, wrong for a minimum |
| `fp32::{tilize_tiles, detilize_rows}` | A contiguous matrix of 32-bit values to FP32 tiles and back, a face row at a time and over any run of tiles: what `tt-kernels` deals to its threads for an upload or a download |
| `bfp::{pack_tiles, pack_source}` | FP32 to BFP8, BFP4 or BFP2, bit for bit as the card's packer does it, so that a weight can be uploaded packed |

The strided views are in `view`, element types and their conversion in `convert`, and a matrix read block by block from a
checkpoint's own format in `source`.

There is no host BFP *unpacking* here: packed tensors are widened on the card. Formats and slot sizes:
[storage-formats.md](../../docs/guide/storage-formats.md).

## Test

```bash
cargo test -p tt-layout
```

- `tests/roundtrip.rs`: tilize then detilize is the identity, over generated shapes.
- `tests/placement.rs`: every datum lands on the byte the unpacker would fetch it from. The round trip cannot see a
  transposed face order, because both directions would agree on it.
- `tests/fp32.rs`: `fp32` makes and reads the tiles that `tilize` and `detilize` do, at every partial tile.

## Rules

- The device does not read every FP16 bit pattern as the host wrote it; see `HostDtype::F16`.
- `bfp` follows the packer *as measured*, including its rounding and its special values. A change needs the card's gate
  (`step92_bfp_formats`), not only the host tests.
