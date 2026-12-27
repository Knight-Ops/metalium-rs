//! The process's own signals, in a process of their own: a handler stays for the process's life.

use std::process::Command;
use std::time::Duration;

use tt_serve::stop::{Phase, Stop};

fn send(signal: &str) {
    let pid = std::process::id().to_string();
    assert!(Command::new("kill")
        .args([signal, &pid])
        .status()
        .unwrap()
        .success());
}

/// Without the handler, the first of them ends this process and the test with it.
#[tokio::test]
async fn sigterm_stops_and_ctrl_c_after_it_cuts() {
    let stop = Stop::on_signals(Duration::from_secs(600)).unwrap();
    let soon = |p| tokio::time::timeout(Duration::from_secs(10), stop.reached(p));
    assert_eq!(stop.phase(), Phase::Serving);
    send("-TERM");
    soon(Phase::Stopping).await.expect("SIGTERM");
    assert_eq!(stop.phase(), Phase::Stopping);
    send("-INT");
    soon(Phase::Cut).await.expect("SIGINT");
    // One more is taken too: the cards are being closed.
    send("-TERM");
    tokio::time::sleep(Duration::from_millis(200)).await;
}
