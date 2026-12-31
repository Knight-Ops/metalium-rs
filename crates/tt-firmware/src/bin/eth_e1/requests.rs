//! E1's NoC requests on this card, and the waits for them.

use super::{fail, rd, wr, Nic, TXN, WAIT_POLLS};
use tt_firmware::noc;
use tt_isa::eth::mover::{queue, EthMoverError};
use tt_isa::noc::niu::{Command, Endpoint, TxnId, MAX_REQUEST_BYTES};

/// Issue `cmd` under [`TXN`]; `refused` is the error code of a request the NIU's rules refuse.
pub(super) fn issue(n: Nic, cmd: &Command, refused: EthMoverError) {
    issue_under(n, cmd, TXN, refused);
}

/// Issue `cmd` under `id`.
pub(super) fn issue_as(n: Nic, cmd: &Command, id: TxnId) {
    issue_under(n, cmd, id, EthMoverError::ALIGNMENT);
}

/// Issue `cmd` under `id` through `n`, after waiting (bounded,
/// [`EthMoverError::NOC_CMD`]) for the initiator to be free.
fn issue_under(n: Nic, cmd: &Command, id: TxnId, refused: EthMoverError) {
    let ctrl = n.niu.base() + tt_isa::noc::niu::initiator::CMD_CTRL;
    let mut polls = 0u32;
    while rd(ctrl) & 1 != 0 {
        polls += 1;
        if polls > WAIT_POLLS {
            fail(EthMoverError::NOC_CMD);
        }
    }
    if noc::issue(n.niu, cmd, n.me, id).is_err() {
        fail(refused);
    }
}

/// Wait for every request under [`TXN`] on `n`'s NIU to complete.
pub(super) fn drain(n: Nic) {
    drain_id(n, TXN);
}

/// Wait for every request under `id` on `n`'s NIU to complete.
pub(super) fn drain_id(n: Nic, id: TxnId) {
    drain_or(n, id, EthMoverError::NOC);
}

/// Wait for every request under `id` on `n`'s NIU to complete, bounded: `code`, the count left in
/// [`queue::NOC_STUCK`].
pub(super) fn drain_or(n: Nic, id: TxnId, code: EthMoverError) {
    let mut polls = 0u32;
    loop {
        let left = noc::outstanding(n.niu, id);
        if left == 0 {
            return;
        }
        polls += 1;
        if polls > WAIT_POLLS {
            wr(queue::NOC_STUCK, u32::from(left));
            fail(code);
        }
    }
}

/// The NIU's outstanding count is 8 bits wide, so a long vectored transfer
/// waits after every `BATCH_REQUESTS` requests.
pub(super) const BATCH_REQUESTS: u32 = 64;

/// NoC-copy `len` bytes between `tile` and local L1, and wait for them.
pub(super) fn noc_copy(me: Nic, tile: Endpoint, local: u64, len: u32, into_local: bool) {
    noc_issue(me, tile, local, len, into_local, &mut 0);
    drain(me);
}

/// Issue one NoC copy of `len` bytes between `tile` and local L1, in 16 KiB
/// requests, without waiting for it, but never with more than
/// [`BATCH_REQUESTS`] outstanding (`in_flight`: requests since the last wait).
pub(super) fn noc_issue(
    me: Nic,
    tile: Endpoint,
    local: u64,
    len: u32,
    into_local: bool,
    in_flight: &mut u32,
) {
    let mut done = 0u32;
    while done < len {
        let n = (len - done).min(MAX_REQUEST_BYTES);
        let l = (local + u64::from(done)) as u32;
        issue(
            me,
            &copy(tile, done, l, n, into_local),
            EthMoverError::ALIGNMENT,
        );
        *in_flight += 1;
        if *in_flight >= BATCH_REQUESTS {
            drain(me);
            *in_flight = 0;
        }
        done += n;
    }
}

/// The request that moves `len` bytes between `done` bytes past `tile` and `local`.
pub(super) fn copy(tile: Endpoint, done: u32, local: u32, len: u32, into_local: bool) -> Command {
    let remote = Endpoint {
        addr: tile.addr + done,
        ..tile
    };
    if into_local {
        Command::Read {
            from: remote,
            to_local: local,
            len,
        }
    } else {
        Command::Write {
            from_local: local,
            to: remote,
            len,
        }
    }
}

/// The endpoint whose coordinate a word packs as `x | y << 8`.
pub(super) fn endpoint(xy: u32, addr: u32) -> Endpoint {
    Endpoint {
        x: (xy & 0xFF) as u8,
        y: ((xy >> 8) & 0xFF) as u8,
        addr,
    }
}

pub(super) fn txn(id: u32) -> TxnId {
    match TxnId::new(id as u8) {
        Some(t) => t,
        None => fail(EthMoverError::RING),
    }
}
