//! Two cards joined by their Ethernet, each its own Burn device: data-parallel training's
//! all-reduce off the host (`docs/plans/data-parallel-training.md`, "Stage 2").
//!
//! **What it is.** A [`tt_kernels::mesh::Mesh`] (the tensor-parallel lane's: a session on each
//! card, a link each way, card-to-card transfers the cards start themselves) owns both cards'
//! sessions, so both devices are served by one thread ([`crate::attach_together`],
//! [`crate::Serve::serve_together`]): each [`TtDevice`] is a [`CardEngine`] whose session is its
//! card of the mesh ([`MeshCard`]). Every burn-tt op runs on its card as on a card alone.
//!
//! **What it adds.** [`Ethernet`], a [`crate::distributed::Transport`] whose all-gather is one
//! [`Mesh::exchange`] a part: each card's tensor copied, as its stored tile slots, into a new
//! tensor on the other card, device-driven and ordered after each card's earlier ops. Nothing
//! crosses PCIe and nothing is tilized; the fold that follows is the contract's, so the bits are
//! the host-staged all-reduce's. [`PairTrace`] captures both cards' work and their exchanges as
//! one trace a card (`Mesh::begin_trace`), replayed together (`Mesh::replay`).
//!
//! **Safety.** The mesh lives on the serving thread and its two engines reach it through a raw
//! pointer: the thread runs one job at a time, and no reference into the mesh outlives a job.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use burn_backend::{DType, TensorMetadata};
use tt_device::Transport as Bus;
use tt_kernels::link::Link;
use tt_kernels::mesh::{Mesh, MeshTrace};
use tt_kernels::session::Session;

use crate::error::TtError;
use crate::server::{
    self, BufferId, CardEngine, DramBuffers, Engine, GenericTraceRun, InputPayload, OutputKind,
    OutputPayload, Serve, SessionSlot,
};
use crate::{ElementwiseMode, Fidelity, MatmulMode, SrcRoute, TtDevice, TtTensor};

/// What a job on either card of a pair can ask of the pair. Buffers are the engines' numbers.
pub trait PairOps {
    /// Which card of the mesh this engine is: 0 or 1.
    fn card(&self) -> usize;
    /// Card 0's buffer `e[0]` and card 1's `e[1]` exchanged: card 0's new buffer (card 1's
    /// data) and card 1's (card 0's), F32. Outside a capture the senders are settled before it
    /// returns, so the sent buffers may be freed.
    fn exchange(&mut self, e: [BufferId; 2]) -> Result<[BufferId; 2], TtError>;
    /// Open a capture on both cards (`Mesh::begin_trace`).
    fn begin_trace(&mut self) -> Result<(), TtError>;
    /// Close it: the pair's trace number.
    fn end_trace(&mut self) -> Result<u64, TtError>;
    /// Write each card's inputs, replay both cards' traces with their exchanges, wait for
    /// both, read each card's outputs back.
    fn replay(
        &mut self,
        trace: u64,
        inputs: [&[(BufferId, InputPayload)]; 2],
        outputs: [&[(BufferId, OutputKind)]; 2],
    ) -> Result<[GenericTraceRun; 2], TtError>;
    /// Release a trace.
    fn release(&mut self, trace: u64);
}

/// The mesh and its two engines' buffers, on the serving thread.
struct Pair<T: Bus> {
    mesh: Mesh<T>,
    buffers: [*mut Option<DramBuffers>; 2],
    traces: HashMap<u64, MeshTrace>,
    next: u64,
}

/// One card of a pair: what a [`CardEngine`] holds as its session.
pub struct MeshCard<T: Bus> {
    pair: *mut Pair<T>,
    card: usize,
}

impl<T: Bus> MeshCard<T> {
    #[allow(clippy::mut_from_ref)]
    fn pair(&self) -> &mut Pair<T> {
        // SAFETY: the pair outlives its engines (`serve_pair`), and its one thread runs one
        // job at a time, so no other reference into it is live.
        unsafe { &mut *self.pair }
    }
}

impl<T: Bus> Deref for MeshCard<T> {
    type Target = Session<T>;
    fn deref(&self) -> &Session<T> {
        self.pair().mesh.card(self.card)
    }
}

impl<T: Bus> DerefMut for MeshCard<T> {
    fn deref_mut(&mut self) -> &mut Session<T> {
        self.pair().mesh.card(self.card)
    }
}

impl<T: Bus> SessionSlot for MeshCard<T> {
    fn mesh_pair(&mut self) -> Option<&mut dyn PairOps> {
        Some(self)
    }
}

fn mesh_err(e: tt_kernels::mesh::MeshError) -> TtError {
    TtError::Device(format!("mesh: {e}"))
}

impl<T: Bus> Pair<T> {
    #[allow(clippy::mut_from_ref)]
    fn buffers<'b>(&self, c: usize) -> Result<&'b mut DramBuffers, TtError> {
        // SAFETY: as `MeshCard::pair`: the engines live as long as the pair serves them.
        unsafe { (*self.buffers[c]).as_mut() }
            .ok_or_else(|| TtError::unsupported("a mesh card without resident buffers"))
    }
}

impl<T: Bus> PairOps for MeshCard<T> {
    fn card(&self) -> usize {
        self.card
    }

    fn exchange(&mut self, e: [BufferId; 2]) -> Result<[BufferId; 2], TtError> {
        let pair = self.pair();
        let (b0, b1) = (pair.buffers(0)?, pair.buffers(1)?);
        let (t0, t1) = (b0.get(e[0])?, b1.get(e[1])?);
        let [r0, r1] = pair.mesh.exchange([t0, t1]).map_err(mesh_err)?;
        // Outside a capture the sources may be freed right after; inside one the trace holds
        // them. Settled either way: the capture runs the exchange now.
        pair.mesh.settle().map_err(mesh_err)?;
        Ok([b0.insert(r0).0, b1.insert(r1).0])
    }

    fn begin_trace(&mut self) -> Result<(), TtError> {
        self.pair().mesh.begin_trace().map_err(mesh_err)
    }

    fn end_trace(&mut self) -> Result<u64, TtError> {
        let pair = self.pair();
        let t = pair.mesh.end_trace().map_err(mesh_err)?;
        pair.next += 1;
        pair.traces.insert(pair.next, t);
        Ok(pair.next)
    }

    fn replay(
        &mut self,
        trace: u64,
        inputs: [&[(BufferId, InputPayload)]; 2],
        outputs: [&[(BufferId, OutputKind)]; 2],
    ) -> Result<[GenericTraceRun; 2], TtError> {
        use std::time::Instant;
        let pair = self.pair();
        let t = pair
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no pair trace {trace}")))?;
        pair.mesh.sync().map_err(mesh_err)?;
        let t0 = Instant::now();
        let mut write = [std::time::Duration::ZERO; 2];
        for c in 0..2 {
            let w = Instant::now();
            let b = pair.buffers(c)?;
            b.write_trace_inputs(pair.mesh.card(c), inputs[c])?;
            write[c] = w.elapsed();
        }
        let t1 = Instant::now();
        pair.mesh.replay(t).map_err(mesh_err)?;
        pair.mesh.sync().map_err(mesh_err)?;
        let replay = t1.elapsed();
        let mut runs: Vec<GenericTraceRun> = Vec::with_capacity(2);
        for c in 0..2 {
            let r = Instant::now();
            let b = pair.buffers(c)?;
            let out = b.read_trace_outputs(pair.mesh.card(c), outputs[c])?;
            runs.push(GenericTraceRun {
                outputs: out,
                write: write[c],
                replay,
                read: r.elapsed(),
            });
        }
        let _ = t0;
        let [a, b]: [GenericTraceRun; 2] = runs.try_into().map_err(|_| unreachable!()).unwrap();
        Ok([a, b])
    }

    fn release(&mut self, trace: u64) {
        let pair = self.pair();
        if let Some(t) = pair.traces.remove(&trace) {
            let _ = pair.mesh.release(t);
        }
    }
}

/// How each card of a pair computes: [`CardEngine`]'s fields.
#[derive(Clone, Copy, Debug)]
pub struct PairConfig {
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    /// Per-role budget for each run (`tt_kernels::runtime::run`).
    pub budget: u64,
    pub matmul: MatmulMode,
    pub elementwise: ElementwiseMode,
}

impl Default for PairConfig {
    /// What a card on its own runs by default (`crate::TtConfig::default`).
    fn default() -> Self {
        PairConfig {
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            budget: 400_000,
            matmul: MatmulMode::Fast,
            elementwise: ElementwiseMode::Sfpu,
        }
    }
}

/// Serve `serves` (card 0's device, then card 1's; from [`crate::attach_together`]) on two
/// sessions joined by `links` into a mesh (`Mesh::new`: GDDR enabled on both, card 0 at each
/// link's `a` end, `e1_image` the `eth_e1` mover), until both devices are detached.
pub fn serve_pair<T: Bus>(
    serves: Vec<Serve>,
    sessions: [Session<T>; 2],
    links: [Link; 2],
    e1_image: &[u8],
    config: PairConfig,
) -> Result<(), TtError> {
    if serves.len() != 2 {
        return Err(TtError::Device(format!(
            "a mesh pair serves two devices, not {}",
            serves.len()
        )));
    }
    let mesh = Mesh::new(sessions, links, e1_image).map_err(mesh_err)?;
    let mut pair = Box::new(Pair {
        mesh,
        buffers: [std::ptr::null_mut(); 2],
        traces: HashMap::new(),
        next: 0,
    });
    let at: *mut Pair<T> = &mut *pair;
    let mut engines = Vec::with_capacity(2);
    for card in 0..2 {
        engines.push(
            CardEngine {
                session: MeshCard { pair: at, card },
                route: config.route,
                fidelity: config.fidelity,
                budget: config.budget,
                buffers: Some(DramBuffers::default()),
                matmul: config.matmul,
            }
            .with_elementwise_mode(config.elementwise)?,
        );
    }
    pair.buffers = [
        &mut engines[0].buffers as *mut _,
        &mut engines[1].buffers as *mut _,
    ];
    Serve::serve_together(
        serves
            .into_iter()
            .zip(engines.iter_mut())
            .map(|(s, e)| (s, e as &mut dyn Engine))
            .collect(),
    );
    // The engines (and their buffers) go before the mesh, which parks its movers.
    drop(engines);
    drop(pair);
    Ok(())
}

/// Silicon: attach `devices` (cards `devices[0].chip` and `devices[1].chip`) as a mesh pair on
/// `tiles`, its links discovered. The guards detach both.
pub fn attach_kmd(
    devices: [TtDevice; 2],
    tiles: tt_kernels::session::TileChoice,
    config: PairConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    let cards = devices.map(|d| d.chip);
    server::attach_together(&devices, move |serves| {
        use tt_device::tlb::WindowKind;
        let err = |e: &dyn std::fmt::Display| TtError::Device(e.to_string());
        let mut sessions = Vec::with_capacity(2);
        for card in cards {
            let mut s = Session::open_card(card, tt_firmware_images::ROLES, tiles)
                .map_err(|e| TtError::Device(format!("card {card}: {e}")))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(|e| err(&e))?;
            sessions.push(s);
        }
        let links = {
            let [a, b] = &mut sessions[..] else {
                unreachable!("two sessions")
            };
            let (da, db) = (a.device(), b.device());
            let wa = da.alloc_window(WindowKind::TwoMib).map_err(|e| err(&e))?;
            let wb = db.alloc_window(WindowKind::TwoMib).map_err(|e| err(&e))?;
            let ga = da.ethernet_grid(&wa).map_err(|e| err(&e))?;
            let gb = db.ethernet_grid(&wb).map_err(|e| err(&e))?;
            tt_kernels::link::discover(da, &wa, &ga, db, &wb, &gb).map_err(|e| err(&e))?
        };
        if links.len() < 2 {
            return Err(TtError::Device(format!(
                "a mesh pair needs both links up between cards {cards:?}: found {links:?}"
            )));
        }
        let sessions: [Session<tt_kmd::Kmd>; 2] =
            sessions.try_into().map_err(|_| unreachable!()).unwrap();
        serve_pair(
            serves,
            sessions,
            [links[0], links[1]],
            tt_firmware_images::ETH_E1,
            config,
        )
    })
}

/// The pair `device` is a card of: (its card index, `None` if it is no mesh card).
fn card_of(device: TtDevice) -> Result<Option<usize>, TtError> {
    server::try_run(device, |e, _| e.mesh_pair().map(|p| p.card()))
}

/// `t`'s buffer as a plain matrix it owns: a transposed or row view copied first (by a
/// multiply by one, which flushes a subnormal as every fold's add does anyway).
fn plain(t: &TtTensor) -> TtTensor {
    let d = t.to_dram();
    if d.transposed || d.buffer.parent.is_some() {
        use burn_backend::ops::FloatTensorOps;
        <crate::TtBackend as FloatTensorOps<crate::TtBackend>>::float_mul_scalar(
            t.clone(),
            burn_backend::Scalar::Float(1.0),
        )
    } else {
        t.clone()
    }
}

/// A tensor on `device` naming the caller's buffer `id` of `like`'s shape and dtype.
fn adopt(id: BufferId, like: &TtTensor, device: TtDevice) -> TtTensor {
    let d = like.to_dram();
    let (rows, cols) = (d.buffer.rows, d.buffer.cols);
    TtTensor::on_device(
        crate::tensor::DramRef {
            buffer: Arc::new(crate::tensor::Buffer {
                id,
                device,
                rows,
                cols,
                parent: None,
                storage: crate::storage::StorageFormat::F32,
                plain: Default::default(),
            }),
            transposed: false,
            generation: 0,
        },
        like.shape(),
        like.dtype(),
        device,
    )
}

/// Card 0's `parts[0]` and card 1's `parts[1]` exchanged over the pair's Ethernet:
/// `[on card 0 (card 1's), on card 1 (card 0's)]`, bit for bit.
pub fn exchange(parts: [&TtTensor; 2]) -> Result<[TtTensor; 2], TtError> {
    let devices = [parts[0].device, parts[1].device];
    if card_of(devices[0])? != Some(0) || card_of(devices[1])? != Some(1) {
        return Err(TtError::Device(format!(
            "an Ethernet exchange needs card 0 then card 1 of one mesh pair: {} and {}",
            devices[0], devices[1]
        )));
    }
    for p in parts {
        if p.dtype() != DType::F32 || !p.is_storable() {
            return Err(TtError::unsupported(format!(
                "an Ethernet exchange of {:?}: F32 tensors only for now",
                p.dtype()
            )));
        }
    }
    let sent = parts.map(plain);
    let [c0, c1] = [&sent[0], &sent[1]].map(|t| t.to_dram().buffer.id);
    let dims = [&sent[0], &sent[1]].map(|t| {
        let d = t.to_dram();
        [d.buffer.rows, d.buffer.cols]
    });
    // Card 1's number for its part: the job also runs after every op queued on card 1 before
    // it, so the exchange, queued next on card 0's queue, follows them on the thread.
    let e1 = server::try_run(devices[1], move |_, ids| ids.get(c1))??;
    let (id0, made1) = server::try_run(devices[0], move |e, ids| {
        let pair = e
            .mesh_pair()
            .ok_or_else(|| TtError::Device("not a mesh card".into()))?;
        let [r0, r1] = pair.exchange([ids.get(c0)?, e1])?;
        let id0 = server::name_buffer(dims[1]);
        ids.bind(id0, r0);
        Ok::<_, TtError>((id0, r1))
    })??;
    let id1 = server::try_run(devices[1], move |_, ids| {
        let id1 = server::name_buffer(dims[0]);
        ids.bind(id1, made1);
        id1
    })?;
    Ok([
        adopt(id0, &sent[1], devices[0]),
        adopt(id1, &sent[0], devices[1]),
    ])
}

/// The all-gather over a pair's Ethernet ([`exchange`]): two parts, card 0's and card 1's (in
/// either order); every part on both cards as its stored tiles, no host copy.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ethernet;

impl crate::distributed::Transport for Ethernet {
    fn name(&self) -> &'static str {
        "Ethernet"
    }

    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
        let [a, b] = parts else {
            return Err(TtError::unsupported(format!(
                "the Ethernet all-gather joins two cards, not {}",
                parts.len()
            )));
        };
        // Rank order is the caller's; the exchange is card 0's then card 1's.
        let swapped = card_of(a.device)? == Some(1);
        let (p0, p1) = if swapped { (b, a) } else { (a, b) };
        let [on0, on1] = exchange([p0, p1])?;
        // out[d][r]: rank r's part on rank d's card.
        Ok(if swapped {
            // rank 0 is card 1.
            vec![vec![a.clone(), on1], vec![on0, b.clone()]]
        } else {
            vec![vec![a.clone(), on0], vec![on1, b.clone()]]
        })
    }
}

/// A trace of both cards' work and the exchanges between them, replayed together: one trace a
/// card, no host step between the cards' halves.
pub struct PairTrace {
    devices: [TtDevice; 2],
    id: u64,
    inputs: [Vec<BufferId>; 2],
    outputs: [Vec<(BufferId, OutputKind)>; 2],
    _held: Vec<TtTensor>,
}

/// Each tensor's engine buffer number on its own card, in order.
fn engine_ids(device: TtDevice, ts: &[TtTensor]) -> Result<Vec<BufferId>, TtError> {
    let callers: Vec<BufferId> = ts.iter().map(|t| t.to_dram().buffer.id).collect();
    server::try_run(device, move |_, ids| {
        callers
            .iter()
            .map(|&c| ids.get(c))
            .collect::<Result<Vec<_>, _>>()
    })?
}

impl PairTrace {
    /// Capture `f` on the pair `devices` (card 0's, card 1's): `inputs[c]` are card `c`'s trace
    /// inputs (each owning its buffer: every replay writes it), and `f` returns each card's
    /// outputs and `(new, state)` pairs to write in place (a training step's parameters, either
    /// card's), as `crate::TracedInference::capture_training`. The capture runs `f` once: each
    /// card's outputs are returned, read back.
    #[allow(clippy::type_complexity)]
    pub fn capture(
        devices: [TtDevice; 2],
        inputs: [&[TtTensor]; 2],
        f: impl FnOnce() -> ([Vec<TtTensor>; 2], Vec<(TtTensor, TtTensor)>),
    ) -> Result<(Self, [Vec<OutputPayload>; 2]), TtError> {
        if card_of(devices[0])? != Some(0) || card_of(devices[1])? != Some(1) {
            return Err(TtError::Device(format!(
                "a pair trace needs card 0 then card 1 of one mesh pair: {} and {}",
                devices[0], devices[1]
            )));
        }
        for (c, ins) in inputs.iter().enumerate() {
            for t in *ins {
                if t.device != devices[c] || !t.is_storable() {
                    return Err(TtError::Device(
                        "a pair trace's inputs are storable tensors on their own card".into(),
                    ));
                }
                let d = t.to_dram();
                if d.transposed || d.buffer.parent.is_some() {
                    return Err(TtError::Device(
                        "a trace input must own its buffer: not a transposed or row view".into(),
                    ));
                }
                server::written_in_place(d.buffer.id);
            }
        }
        let in_ids = [
            engine_ids(devices[0], inputs[0])?,
            engine_ids(devices[1], inputs[1])?,
        ];
        // Card 1's queue drained onto the thread, then the capture opened on both cards.
        server::try_run(devices[1], |_, _| ())?;
        server::try_run(devices[0], |e, _| {
            e.mesh_pair()
                .ok_or_else(|| TtError::Device("not a mesh card".into()))?
                .begin_trace()
        })??;
        // A training step's capture (as `TracedTrainingStep`'s): nothing derived from a
        // parameter is kept, since the replays write the parameters.
        let mut guards = devices.map(|d| crate::trace::Capturing::new(d, true));
        for g in &mut guards {
            g.open = false;
        }
        let end = |devices: [TtDevice; 2]| -> Result<u64, TtError> {
            server::try_run(devices[1], |_, _| ())?;
            server::try_run(devices[0], |e, _| {
                e.mesh_pair()
                    .ok_or_else(|| TtError::Device("not a mesh card".into()))?
                    .end_trace()
            })?
        };
        let (outs, updates) = f();
        let mut held = Vec::new();
        for (new, state) in updates {
            if new.device != state.device {
                let _ = end(devices);
                return Err(TtError::Device(
                    "a state update must stay on its card".into(),
                ));
            }
            let (n, s) = (new.to_dram(), state.to_dram());
            if n.transposed || s.transposed || s.buffer.parent.is_some() {
                let _ = end(devices);
                return Err(TtError::Device(
                    "state must own its buffer, and neither side be a transposed view".into(),
                ));
            }
            if n.buffer.id == s.buffer.id {
                server::written_in_place(s.buffer.id);
            } else {
                server::copy_into(state.device, n.buffer.id, s.buffer.id)?;
            }
            held.push(new);
            held.push(state);
        }
        for (c, os) in outs.iter().enumerate() {
            for o in os {
                let d = o.dram().ok_or_else(|| {
                    TtError::Device("a trace output must be computed on the device".into())
                })?;
                if o.device != devices[c] || d.transposed {
                    let _ = end(devices);
                    return Err(TtError::Device(
                        "a pair trace's outputs are plain tensors on their own card".into(),
                    ));
                }
            }
        }
        let id = end(devices)?;
        drop(guards);
        let mut out_ids: [Vec<(BufferId, OutputKind)>; 2] = Default::default();
        let mut first: [Vec<OutputPayload>; 2] = Default::default();
        for c in 0..2 {
            let ids = engine_ids(devices[c], &outs[c])?;
            out_ids[c] = ids
                .into_iter()
                .zip(&outs[c])
                .map(|(i, o)| {
                    let kind = if o.is_stored_f32() {
                        OutputKind::F32
                    } else {
                        OutputKind::Bits
                    };
                    (i, kind)
                })
                .collect();
            let wanted = out_ids[c].clone();
            first[c] = server::try_run(devices[c], move |e, _| {
                wanted
                    .iter()
                    .map(|&(b, kind)| match kind {
                        OutputKind::F32 => e.download(b).map(OutputPayload::F32),
                        OutputKind::Bits => e.download_bits(b).map(OutputPayload::Bits),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })??;
        }
        held.extend(inputs.iter().flat_map(|i| i.iter().cloned()));
        held.extend(outs.into_iter().flatten());
        Ok((
            PairTrace {
                devices,
                id,
                inputs: in_ids,
                outputs: out_ids,
                _held: held,
            },
            first,
        ))
    }

    /// Replay with card `c`'s inputs written from `inputs[c]` (one payload a trace input, in
    /// order): each card's outputs, and where its time went.
    pub fn run(&self, inputs: [Vec<InputPayload>; 2]) -> Result<[GenericTraceRun; 2], TtError> {
        for (c, (given, wanted)) in inputs.iter().zip(&self.inputs).enumerate() {
            if given.len() != wanted.len() {
                return Err(TtError::Device(format!(
                    "card {c}: {} inputs for a trace of {}",
                    given.len(),
                    wanted.len()
                )));
            }
        }
        let [i0, i1] = inputs;
        let ins: [Vec<(BufferId, InputPayload)>; 2] = [
            self.inputs[0].iter().copied().zip(i0).collect(),
            self.inputs[1].iter().copied().zip(i1).collect(),
        ];
        let outs = self.outputs.clone();
        let id = self.id;
        server::try_run(self.devices[1], |_, _| ())?;
        server::try_run(self.devices[0], move |e, _| {
            e.mesh_pair()
                .ok_or_else(|| TtError::Device("not a mesh card".into()))?
                .replay(id, [&ins[0], &ins[1]], [&outs[0], &outs[1]])
        })?
    }
}

impl Drop for PairTrace {
    fn drop(&mut self) {
        let id = self.id;
        server::run_if_attached(self.devices[0], move |e, _| {
            if let Some(p) = e.mesh_pair() {
                p.release(id);
            }
        });
    }
}
