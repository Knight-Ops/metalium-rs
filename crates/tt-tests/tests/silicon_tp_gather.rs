//! Tensor parallelism (`docs/guide/multi-card.md`) on silicon, cards 0 and 1: an
//! `N`-split product gathered into one whole-width tensor a card through column views and one
//! exchange (`tt_tests::tp`; the simulator's twin is `step291_mesh_gather`'s
//! `an_n_split_product_gathered_into_views_needs_no_join` and
//! `a_traced_chain_of_gathers_into_views_replays`), at a decode step's shapes, sessions on every
//! tile: the 1.7B's `o` (`[1, 2048] @ [2048, 2048]`) and a `gate|up`-wide product, under the
//! performance contract (BF16 `A`, BFP8 `B`, BF16 result) and with F32 operands.
//!
//! `cargo xtask silicon --release --device all --filter silicon_tp_gather`

#![cfg(feature = "silicon")]

use tt_kernels::session::TileChoice;
use tt_kernels::tensor::Elem;
use tt_tests::tp::{
    self, a_traced_chain_of_gathers_replays, a_traced_chain_of_gathers_replays_lagged,
    split_gathered_is_the_whole_product, Split,
};
use tt_tests::two_chips::with_mesh;

#[test]
fn split_products_gathered_into_views_are_the_whole_product() {
    with_mesh(TileChoice::All, |mesh| {
        for (m, k, n) in [(1, 2048, 2048), (1, 2048, 8192), (32, 512, 320)] {
            for (packed, out) in [(false, Elem::F32), (true, Elem::F32), (true, Elem::BF16)] {
                split_gathered_is_the_whole_product(
                    mesh,
                    Split {
                        m,
                        k,
                        n,
                        packed,
                        out,
                    },
                );
            }
        }
    });
}

#[test]
fn a_traced_chain_of_gathers_into_views_replays() {
    with_mesh(TileChoice::All, |mesh| {
        for (packed, out) in [(false, Elem::F32), (true, Elem::BF16)] {
            a_traced_chain_of_gathers_replays(
                mesh,
                Split {
                    m: 1,
                    k: 2048,
                    n: 2048,
                    packed,
                    out,
                },
            );
        }
    });
}

/// The chain with each card in turn held back before each replay (a long product on it): the
/// exchange's barriers kept (`tt_kernels::barriers`; run `1795981347` failed without them).
#[test]
fn a_traced_chain_with_a_card_behind_replays() {
    with_mesh(TileChoice::All, |mesh| {
        for lag in [0usize, 1] {
            for (packed, out) in [(false, Elem::F32), (true, Elem::BF16)] {
                a_traced_chain_of_gathers_replays_lagged(
                    mesh,
                    Split {
                        m: 1,
                        k: 2048,
                        n: 2048,
                        packed,
                        out,
                    },
                    Some(lag),
                );
            }
        }
    });
}

/// A link's window waits for its reads before it sends: firmware without that wait fails here. (One
/// that signals before its writes are acknowledged was not caught: they arrive before the reader.)
#[test]
fn exchanges_are_read_as_they_land() {
    with_mesh(TileChoice::All, |mesh| {
        let shapes = [(1, 32), (1, 512), (32, 480), (160, 1024)];
        tp::exchanges_are_read_as_they_land(mesh, &shapes, 20);
    });
}
