//! The servers themselves: started on the cards [`Pool::turns`] gives them, asked to stop, and waited for.
//! None of it holds up another: a model is served while others load or close their cards.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::process::ExitStatus;
use std::sync::Arc;
use std::time::Duration;

use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout, Instant};
use tracing::{info, warn};

use super::pool::{Act, Held, Pool, Turn, Use, Want};
use super::{healthy, Config};
use crate::service::NOT_STARTED;
use crate::stop::{Phase, Stop};

/// Why the switch did not start, or its servers' keeper ended.
#[derive(Debug, thiserror::Error)]
pub enum KeeperError {
    #[error("{0}")]
    Config(String),
    #[error("starting the servers' keeper: {0}")]
    Start(#[from] std::io::Error),
    #[error("waiting for {model} to stop: {why}")]
    Stop { model: String, why: std::io::Error },
}

/// Leave to ask the server at `at`, which stays until this is dropped.
pub(super) struct Lease {
    pub(super) at: SocketAddr,
    _held: mpsc::UnboundedSender<()>,
}

/// A request for `model`, which waits for its leave.
pub(super) struct Ask {
    pub(super) model: String,
    pub(super) leave: oneshot::Sender<Result<Lease, String>>,
    pub(super) at: Instant,
}

/// A server as the routes are told of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Placed {
    pub(super) model: String,
    pub(super) cards: Vec<u16>,
    pub(super) at: SocketAddr,
    /// It answers; else it is loading, or stopping.
    pub(super) loaded: bool,
}

enum State {
    /// With the last look at whether it answers.
    Starting(Option<JoinHandle<bool>>),
    Ready {
        ready: Instant,
        idle: Instant,
    },
    /// Told to stop; `said` when it was last said that this is waited for.
    Ending {
        said: Instant,
    },
}

struct Server {
    model: String,
    cards: Vec<u16>,
    at: SocketAddr,
    child: Child,
    state: State,
    /// Since when it is in its state.
    since: Instant,
    /// Closed on the receiver's side when every lease is dropped.
    leases: Option<(mpsc::UnboundedSender<()>, mpsc::UnboundedReceiver<()>)>,
}

impl Server {
    fn lease(&mut self) -> Lease {
        let (tx, _) = self.leases.get_or_insert_with(mpsc::unbounded_channel);
        Lease {
            at: self.at,
            _held: tx.clone(),
        }
    }

    /// Whether it answers nobody; notes since when.
    fn free(&mut self) -> bool {
        // Its own sender is the one that is always there.
        let busy = self
            .leases
            .as_ref()
            .is_some_and(|(tx, _)| tx.strong_count() > 1);
        if !busy && self.leases.take().is_some() {
            if let State::Ready { idle, .. } = &mut self.state {
                *idle = Instant::now();
            }
        }
        !busy
    }

    fn at_use(&mut self) -> Use {
        let free = self.free();
        match self.state {
            State::Starting(_) => Use::Starting,
            State::Ready { ready, idle } => Use::Ready {
                ready,
                idle: free.then_some(idle),
            },
            State::Ending { .. } => Use::Ending,
        }
    }

    fn enter(&mut self, state: State) {
        self.state = state;
        self.since = Instant::now();
    }

    /// Ask it to stop, if it has not been: its cards are closed once it has ended.
    async fn stop(&mut self) {
        if matches!(self.state, State::Ending { .. }) {
            return;
        }
        let model = &self.model;
        info!("stopping {model}");
        // It is not waited for yet, so its number is still its own.
        if let Some(pid) = self.child.id() {
            let told = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
            if !told.await.is_ok_and(|s| s.success()) {
                warn!("{model} (process {pid}) could not be told to stop");
            }
        }
        let said = Instant::now();
        self.enter(State::Ending { said });
    }
}

/// How often what has changed is looked at.
const LOOK: Duration = Duration::from_millis(100);

/// How often it is said that a server still has not stopped.
const STILL: Duration = Duration::from_secs(60);

/// How long the reset of the cards may take.
const RESET: Duration = Duration::from_secs(300);

/// The one that starts and stops the servers.
pub(super) struct Keeper {
    config: Arc<Config>,
    pool: Pool,
    stop: Stop,
    asks: mpsc::UnboundedReceiver<Ask>,
    /// Requests whose model is not there, or takes no more, in the order they came.
    waiting: VecDeque<Ask>,
    /// Each on cards of its own.
    servers: Vec<Server>,
    /// The cards each model that waits was told were to be its own.
    given: Vec<(String, Vec<u16>)>,
    /// Cards that a server left without closing them, until they are reset.
    unfit: Vec<u16>,
    now: watch::Sender<Vec<Placed>>,
    /// Why this cannot go on; it ends once every server has.
    failed: Option<KeeperError>,
}

impl Keeper {
    pub(super) fn new(
        config: Arc<Config>,
        stop: Stop,
        asks: mpsc::UnboundedReceiver<Ask>,
        now: watch::Sender<Vec<Placed>>,
    ) -> Self {
        let pool = Pool {
            cards: config.cards.clone(),
            hold: config.hold,
        };
        Keeper {
            config,
            pool,
            stop,
            asks,
            waiting: VecDeque::new(),
            servers: Vec::new(),
            given: Vec::new(),
            unfit: Vec::new(),
            now,
            failed: None,
        }
    }

    pub(super) async fn run(mut self) -> Result<(), KeeperError> {
        loop {
            self.look().await;
            self.tell();
            if self.servers.is_empty() {
                self.reset().await;
            }
            let stopping = self.failed.is_some() || self.stop.phase() >= Phase::Stopping;
            match stopping {
                true if self.servers.is_empty() => break,
                true => self.wind_down().await,
                false => self.serve().await,
            }
            self.tell();
            tokio::select! {
                () = sleep(LOOK) => {}
                () = self.stop.reached(Phase::Stopping), if !stopping => {}
            }
        }
        self.failed.map_or(Ok(()), Err)
    }

    /// See which servers have come to answer, and which have ended.
    async fn look(&mut self) {
        for i in (0..self.servers.len()).rev() {
            match self.servers[i].child.try_wait() {
                Ok(None) => self.look_at(i).await,
                Ok(Some(status)) => {
                    let server = self.servers.swap_remove(i);
                    self.ended(&server, status);
                }
                Err(why) => {
                    let model = self.servers.swap_remove(i).model;
                    warn!("waiting for {model}: {why}; stopping");
                    self.failed = Some(KeeperError::Stop { model, why });
                }
            }
        }
    }

    async fn look_at(&mut self, i: usize) {
        let server = &mut self.servers[i];
        let since = server.since.elapsed().as_secs_f64();
        match &mut server.state {
            State::Starting(probe) => {
                let Some(asked) = probe.take_if(|p| p.is_finished()) else {
                    probe.get_or_insert_with(|| tokio::spawn(healthy(server.at)));
                    return;
                };
                if !asked.await.unwrap_or(false) {
                    return;
                }
                info!("{} is there after {since:.0} s", server.model);
                let ready = Instant::now();
                server.enter(State::Ready { ready, idle: ready });
                // Those it was started for, however long another has waited by now.
                self.let_in(i);
            }
            State::Ready { .. } => {}
            State::Ending { said } => {
                if said.elapsed() >= STILL {
                    *said = Instant::now();
                    let model = &server.model;
                    info!("still waiting for {model} to stop, after {since:.0} s");
                }
            }
        }
    }

    fn ended(&mut self, server: &Server, status: ExitStatus) {
        let model = &server.model;
        match server.state {
            State::Starting(_) => self.refuse(
                model,
                &format!("{model} did not start ({status}): see the server's log"),
            ),
            State::Ready { .. } => warn!("{model} ended by itself: {status}"),
            State::Ending { .. } => {
                let took = server.since.elapsed().as_secs_f64();
                info!("{model} stopped after {took:.0} s ({status})");
            }
        }
        // It closed its cards, or never had them.
        if status.success() || status.code() == Some(NOT_STARTED) {
            return;
        }
        if self.config.reset.is_none() {
            warn!("the cards may need a reset, and there is no --reset");
            return;
        }
        self.unfit.extend(&server.cards);
        if !self.servers.is_empty() {
            let others: Vec<&str> = self.servers.iter().map(|s| &s.model[..]).collect();
            warn!(
                "cards {:?} are not used until a reset, which takes every card: it waits for {} to go",
                self.unfit,
                others.join(", ")
            );
        }
    }

    /// Reset the cards if some need it. No server may have any: it is every card that is reset.
    async fn reset(&mut self) {
        if self.unfit.is_empty() {
            return;
        }
        self.unfit.clear();
        let Some(command) = &self.config.reset else {
            return;
        };
        info!("resetting the cards: {command}");
        let mut shell = Command::new("sh");
        let shell = shell.args(["-c", command]).kill_on_drop(true).status();
        match timeout(RESET, shell).await {
            Ok(Ok(s)) if s.success() => {}
            Ok(Ok(s)) => warn!("the reset ended with {s}"),
            Ok(Err(e)) => warn!("the reset: {e}"),
            Err(_) => warn!("the reset took over {} s", RESET.as_secs()),
        }
    }

    /// Let requests in to the models that are there, and make room for those that are not.
    async fn serve(&mut self) {
        while let Ok(a) = self.asks.try_recv() {
            self.waiting.push_back(a);
        }
        // Those whose clients have left.
        self.waiting.retain(|a| !a.leave.is_closed());
        let (wanted, turns) = self.turns();
        // Their own requests wait, behind the other's.
        let shut = turns
            .iter()
            .filter(|t| matches!(t.act, Act::End | Act::Shut));
        let shut: Vec<usize> = shut.flat_map(|t| t.gives_way.iter().copied()).collect();
        for i in (0..self.servers.len()).filter(|i| !shut.contains(i)) {
            if matches!(self.servers[i].state, State::Ready { .. }) {
                self.let_in(i);
            }
        }
        for turn in turns.iter().filter(|t| t.act == Act::End) {
            for &i in &turn.gives_way {
                self.servers[i].stop().await;
            }
        }
        self.given.clear();
        for (model, turn) in wanted.into_iter().zip(turns) {
            match turn.act {
                Act::Start => self.start(&model, turn.cards),
                Act::End | Act::Shut => self.given.push((model, turn.cards)),
                Act::Wait => {}
            }
        }
    }

    /// The models that are asked for and have no server, in the order of their first requests, and what is
    /// done for each.
    fn turns(&mut self) -> (Vec<String>, Vec<Turn>) {
        let uses: Vec<Use> = self.servers.iter_mut().map(Server::at_use).collect();
        let held = self.servers.iter().zip(uses).map(|(s, at)| Held {
            cards: &s.cards,
            at,
        });
        let held: Vec<Held<'_>> = held.collect();
        let (mut models, mut wants) = (Vec::<String>::new(), Vec::new());
        for a in &self.waiting {
            let known = models.contains(&a.model);
            let there = self.servers.iter().any(|s| s.model == a.model);
            let Some(served) = self.config.models.get(&a.model) else {
                continue;
            };
            if known || there {
                continue;
            }
            let given = self.given.iter().find(|(m, _)| *m == a.model);
            wants.push(Want {
                layout: &served.layout,
                asked: a.at,
                place: given.map(|(_, cards)| &cards[..]),
            });
            models.push(a.model.clone());
        }
        let turns = self.pool.turns(Instant::now(), &wants, &held, &self.unfit);
        (models, turns)
    }

    /// Give every request that waits for server `i` its leave.
    fn let_in(&mut self, i: usize) {
        let server = &mut self.servers[i];
        for a in std::mem::take(&mut self.waiting) {
            match a.model == server.model {
                true => drop(a.leave.send(Ok(server.lease()))),
                false => self.waiting.push_back(a),
            }
        }
    }

    fn start(&mut self, model: &str, cards: Vec<u16>) {
        match self.spawn(model, &cards) {
            Ok((child, at)) => {
                info!("starting {model} on cards {cards:?}");
                self.servers.push(Server {
                    model: model.to_owned(),
                    cards,
                    at,
                    child,
                    state: State::Starting(None),
                    since: Instant::now(),
                    leases: None,
                });
            }
            Err(e) => self.refuse(model, &e),
        }
    }

    /// `model`'s server on `cards`, and where it listens: no other listens there, since no other has its first
    /// card.
    fn spawn(&self, model: &str, cards: &[u16]) -> Result<(Child, SocketAddr), String> {
        let c = &self.config;
        let first = c.cards.iter().position(|card| cards.first() == Some(card));
        let port = first.and_then(|i| c.port(i));
        let port = port.ok_or_else(|| format!("no address for a server on cards {cards:?}"))?;
        let at = SocketAddr::new(c.inner.ip(), port);
        // An address in use is told here by name, not by a server that ends at once.
        std::net::TcpListener::bind(at).map_err(|e| format!("{at}: {e}"))?;
        let served = c.models.get(model).ok_or("no such model")?;
        let mut layout = served.layout.clone();
        layout.cards = cards.to_vec();
        let child = Command::new(&c.server)
            .arg("--config")
            .arg(&served.file)
            .args(["--bind", &at.to_string(), "--layout", &layout.to_string()])
            // A Ctrl-C is this process's, which stops it in its turn.
            .process_group(0)
            .spawn()
            .map_err(|e| format!("{}: {e}", c.server.display()))?;
        Ok((child, at))
    }

    fn refuse(&mut self, model: &str, why: &str) {
        warn!("{why}");
        for a in std::mem::take(&mut self.waiting) {
            match a.model == model {
                true => drop(a.leave.send(Err(why.to_owned()))),
                false => self.waiting.push_back(a),
            }
        }
    }

    /// Take no more requests, and stop every server: one that loads at once, one that serves when its
    /// clients are answered or have had the time this process was given.
    async fn wind_down(&mut self) {
        self.asks.close();
        while self.asks.try_recv().is_ok() {}
        self.waiting.clear();
        let cut = self.stop.phase() >= Phase::Cut;
        for server in &mut self.servers {
            if server.free() || cut {
                server.stop().await;
            }
        }
    }

    /// Tell the routes what there is.
    fn tell(&self) {
        let placed = self.servers.iter().map(|s| Placed {
            model: s.model.clone(),
            cards: s.cards.clone(),
            at: s.at,
            loaded: matches!(s.state, State::Ready { .. }),
        });
        let placed: Vec<Placed> = placed.collect();
        self.now.send_if_modified(|now| {
            let changed = *now != placed;
            *now = placed;
            changed
        });
    }
}
