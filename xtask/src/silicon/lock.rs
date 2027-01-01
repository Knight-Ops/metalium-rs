//! The shared hosts' card lock against a job: which tests open both cards, and what a lock covers.

use super::card0_only;
use crate::testrun::Selected;

/// Test binaries every test of which opens both cards: the mesh's, Ethernet's, and the tensor- and
/// data-parallel engines'.
const TWO_CARD_BINARIES: &[&str] = &[
    "step2_multichip",
    "step291_mesh_gather",
    "step396_link_bringup",
    "silicon_link_bringup",
    "step292_tp_engine",
    "step293_dp_all_reduce",
    "step294_dp_mnist",
    "step296_dp_ethernet",
    "step388_layer_pipeline",
    "step474_pair_snapshot",
    "step493_group_trace_inspection",
    "silicon_two_cards",
    "silicon_eth_link",
    "silicon_eth_clock",
    "silicon_bench_eth",
    "silicon_bench_eth_hop",
    "silicon_bench_eth_ring",
    "silicon_bench_mesh_exchange",
    "silicon_mesh_stream",
    "silicon_tp_decode",
    "silicon_tp_gather",
    "silicon_tp_inkling",
    "silicon_tp_qwen4",
    "silicon_pipeline_qwen4",
];

/// Words in a test's name that say it opens both cards, in any binary.
const TWO_CARD_WORDS: &[&str] = &[
    "two_card",
    "two_chips",
    "both_card",
    "on_cards",
    "mesh",
    "multichip",
    "data_parallel",
    "tensor_parallel",
];

/// Whether test `full` (`binary::path::name`) opens both cards, as far as its name says. A test this
/// misses is still refused where it opens the other card (`tt_kmd`'s `TT_LOCK_CARD` check).
pub(super) fn two_card(full: &str) -> bool {
    let bin = full.split("::").next().unwrap_or("");
    TWO_CARD_BINARIES.contains(&bin) || TWO_CARD_WORDS.iter().any(|w| full.contains(w))
}

/// The shared hosts' card lock as this process holds it, and the cards its environment names.
///
/// `tt-lock.sh 0|1|all` exports `TT_LOCK_CARD`. It must cover the job: a single-card lock lets the
/// other card run another job at the same time, so a job under it may touch no other card.
pub(crate) struct CardLock {
    /// `TT_LOCK_CARD`: a card's number, or `all`.
    pub(crate) held: Option<String>,
    /// `TT_TOPOLOGY`, which can name cards beside those of `--device`.
    pub(crate) topology: Option<String>,
}

impl CardLock {
    pub(crate) fn from_env() -> Self {
        CardLock {
            held: std::env::var("TT_LOCK_CARD").ok(),
            topology: std::env::var("TT_TOPOLOGY").ok(),
        }
    }

    /// Refuse a job on `devices` (`device_all`: `--device all`) the lock does not cover: any job
    /// without a lock; under one card's, a job on another card or a topology that names one.
    pub(crate) fn covers(&self, devices: &[u16], device_all: bool) -> Result<(), String> {
        let Some(held) = &self.held else {
            return Err(
                "no card lock: run card jobs under tt-lock.sh 0|1|all, which sets \
                        TT_LOCK_CARD (a listing, --list, needs none)"
                    .into(),
            );
        };
        if held == "all" {
            return Ok(());
        }
        let card: u16 = held
            .parse()
            .map_err(|_| format!("TT_LOCK_CARD={held}: expected 0, 1 or all"))?;
        let all = "the lock of every card (tt-lock.sh all)";
        if device_all {
            return Err(format!(
                "--device all under a lock of card {card} only: a job on every card needs {all}"
            ));
        }
        if let Some(&d) = devices.iter().find(|&&d| d != card) {
            return Err(format!(
                "--device {d} under a lock of card {card} only: take card {d}'s lock"
            ));
        }
        if let Some(t) = &self.topology {
            let others: Vec<u16> = t
                .split(|c: char| !c.is_ascii_digit())
                .filter_map(|n| n.parse().ok())
                .filter(|&n| n != card)
                .collect();
            if !others.is_empty() {
                return Err(format!(
                    "TT_TOPOLOGY={t} names card(s) {others:?} under a lock of card {card} only: \
                     a job on two cards needs {all}"
                ));
            }
        }
        Ok(())
    }

    /// Refuse a split job, whose tests of one card run on both at once, without the lock of both cards, and any topology:
    /// each of those tests has one card.
    pub(super) fn covers_split(&self) -> Result<(), String> {
        if self.held.as_deref() != Some("all") {
            return Err(format!(
                "--split needs the lock of every card (tt-lock.sh all); this job holds {}",
                self.held.as_deref().unwrap_or("none")
            ));
        }
        match &self.topology {
            None => Ok(()),
            Some(t) => Err(format!(
                "--split gives each test one card, or both by its name: unset TT_TOPOLOGY={t}"
            )),
        }
    }

    /// Refuse, under one card's lock, those of the selected `tests` that open both cards. Burn's own
    /// run on card 0 and are named for what they test (`meshgrid`), so their names say nothing of cards.
    pub(super) fn covers_tests(&self, tests: &[Selected]) -> Result<(), String> {
        let card = match self.held.as_deref() {
            None | Some("all") => return Ok(()),
            Some(card) => card,
        };
        let two: Vec<&str> = tests
            .iter()
            .filter(|t| !card0_only(&t.bin) && two_card(&t.full))
            .map(|t| t.full.as_str())
            .collect();
        if two.is_empty() {
            return Ok(());
        }
        Err(format!(
            "under a lock of card {card} only, these tests open both cards: {two:?}; run them \
             under tt-lock.sh all, or narrow the filter"
        ))
    }
}
