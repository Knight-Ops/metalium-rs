//! A model's traces kept for the next process: a build that is the same as the last one is put back from
//! disk, not made again (`docs/guide/traced-execution.md`, "Trace snapshots").
//!
//! A build marks where it begins ([`Point::here`]: the weights are on the card, and nothing of the build
//! is). [`Point::restore`] gives back the tensors and traces the last build saved there, where this process
//! is as that one was: the same program, knobs, model files and state on the card
//! (`tt_kernels::trace_snapshot`, `Session::put_snapshot`). Otherwise the caller builds as it would have, and
//! [`Point::save`] keeps what it built, in the last one's place. Off unless `TT_TRACE_SNAPSHOTS=1`.
//!
//! What a restored build is not: the model's own tensors that the build's warm-ups made on the card (a
//! constant uploaded at its first use) are there, since the traces read them, but the model does not know
//! of them, and uploads its own again if it runs such an op outside a trace.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use burn_backend::{BoolStore, DType, Shape, TensorMetadata};
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::trace_snapshot::{self, SnapshotFile, Stored};

use crate::server::{self, BufferId, OutputKind};
use crate::storage::StorageFormat;
use crate::tensor::{Buffer, DramRef, TtTensor};
use crate::{Numerics, TracedInference, TtDevice, TtError};

/// What a model's snapshots are of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    /// The model and how it was set up, the same in every process: one snapshot is kept for each.
    pub model: String,
    /// What it was loaded from: a snapshot made of other files' weights is not used, since the build
    /// packs and derives tensors from them ([`files`]).
    pub files: String,
}

/// Each of `paths` with its size and the time it was last written: what tells a model's files changed,
/// without reading them. An error where one is not there.
pub fn files(paths: &[std::path::PathBuf]) -> std::io::Result<String> {
    let mut out = String::new();
    for p in paths {
        let (path, meta) = (p.canonicalize()?, std::fs::metadata(p)?);
        let at = meta.modified()?;
        let at = at.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        out += &format!("{} {} {}\n", path.display(), meta.len(), at.as_nanos());
    }
    Ok(out)
}

/// Where a build begins on one device.
#[derive(Debug)]
pub struct Point {
    device: TtDevice,
    file: SnapshotFile,
    key: String,
    /// The engine's state here (`Engine::snapshot_state`).
    start: Vec<u8>,
}

/// What a build made, put back.
#[derive(Debug)]
pub struct Restored {
    /// The tensors [`Point::save`] was given, in order.
    pub tensors: Vec<TtTensor>,
    /// The traces, by the names it was given.
    pub traces: HashMap<String, TracedInference>,
}

/// The snapshots being written.
static WRITING: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

/// Wait for every snapshot being written: before a process that saved one exits, or it is lost.
pub fn wait() {
    loop {
        let next = WRITING.lock().unwrap_or_else(|p| p.into_inner()).pop();
        match next {
            Some(t) => drop(t.join()),
            None => return,
        }
    }
}

/// How many builds this process has put back ([`Point::restore`]).
static RESTORED: AtomicUsize = AtomicUsize::new(0);

/// How many builds this process has put back from a snapshot in place of making them.
pub fn restored() -> usize {
    RESTORED.load(Ordering::Relaxed)
}

/// Whether snapshots are made and used (`TT_TRACE_SNAPSHOTS`).
pub fn enabled() -> bool {
    trace_snapshot::enabled()
}

impl Point {
    /// Where the build called `build` of the model `of` begins on `device`: `None` where snapshots are off or
    /// this device can hold none, which is said.
    pub fn here(device: TtDevice, of: &Identity, build: &str) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let (program, numerics) = (trace_snapshot::program(), crate::numerics(device).ok()?);
        let name = format!("{program} {device:?} {numerics:?} {} {build}", of.model);
        let file = SnapshotFile::of(&name)?;
        let key = format!("{}\n{name}\n{}", trace_snapshot::key()?, of.files);
        match server::run(device, |e, ids| {
            ids.healthy().and_then(|()| e.snapshot_state())
        }) {
            Ok(start) => Some(Self {
                device,
                file,
                key,
                start,
            }),
            Err(e) => {
                eprintln!("burn-tt: no trace snapshot on {device}: {e}");
                None
            }
        }
    }

    /// The file it is kept in.
    pub fn path(&self) -> &std::path::Path {
        self.file.path()
    }

    /// What the last build saved, put back on the card: of the traces `named`, no more and no fewer.
    /// `None` where there is none for this process as it is, which is said: build then.
    pub fn restore(&self, named: &[String]) -> Option<Restored> {
        let began = std::time::Instant::now();
        let read = self.file.read(&self.key).and_then(|kept| {
            let Some(kept) = kept else { return Ok(None) };
            let took = began.elapsed();
            let bytes = kept.contents.len();
            let restored = self.put(kept, named)?;
            Ok(Some((restored, bytes, took)))
        });
        match read {
            Ok(Some((restored, bytes, read))) => {
                eprintln!(
                    "burn-tt: {} traces put back on {} from {}: {:.2} GB, read in {:.1} s, on the card \
                     {:.1} s later",
                    restored.traces.len(),
                    self.device,
                    self.path().display(),
                    bytes as f64 / 1e9,
                    read.as_secs_f64(),
                    (began.elapsed() - read).as_secs_f64(),
                );
                RESTORED.fetch_add(1, Ordering::Relaxed);
                Some(restored)
            }
            Ok(None) => None,
            Err(why) => {
                eprintln!(
                    "burn-tt: the trace snapshot {} is not used on {}: {why}",
                    self.path().display(),
                    self.device
                );
                None
            }
        }
    }

    fn put(&self, kept: Stored, named: &[String]) -> Result<Restored, String> {
        let whole = || "it is not one whole snapshot".to_string();
        let Stored { head, contents } = kept;
        let mut r = Reader(&head);
        let start = r.bytes().ok_or_else(whole)?;
        if start != self.start {
            let same = start.iter().zip(&self.start).take_while(|(a, b)| a == b);
            return Err(format!(
                "what is on the card is not what was there when it was made: the first {} bytes of its \
                 {}-byte state are alike, of {} here",
                same.count(),
                start.len(),
                self.start.len()
            ));
        }
        let state = r.bytes().ok_or_else(whole)?.to_vec();
        let made = r.all(|r| Some((r.u64()?, [r.size()?, r.size()?], r.size()?)));
        let made = made.ok_or_else(whole)?;
        let tensors = r.all(Kept::read).ok_or_else(whole)?;
        let traces = r.all(KeptTrace::read).filter(|_| r.0.is_empty());
        let traces = traces.ok_or_else(whole)?;
        let mut names: Vec<&String> = traces.iter().map(|t| &t.name).collect();
        let mut wanted: Vec<&String> = named.iter().collect();
        names.sort_unstable();
        wanted.sort_unstable();
        if names != wanted {
            return Err(format!("it has the traces {names:?}, for {wanted:?}"));
        }
        let known: std::collections::HashSet<u64> = made.iter().map(|m| m.0).collect();
        let outputs = |t: &KeptTrace| t.outputs.iter().map(|o| o.1.clone()).collect::<Vec<_>>();
        let named = (traces.iter()).flat_map(|t| t.inputs.iter().cloned().chain(outputs(t)));
        if (tensors.iter().cloned().chain(named)).any(|t| !known.contains(&t.engine)) {
            return Err(whole());
        }

        // Every buffer named here before the engine has it: a drop then frees it there.
        let mut bound = Vec::with_capacity(made.len());
        let mut buffers = HashMap::with_capacity(made.len());
        let mut every = Vec::with_capacity(made.len());
        for (engine, dims, storage) in made {
            let id = server::name_buffer(dims);
            bound.push((id, engine));
            let buffer = Arc::new(Buffer {
                id,
                device: self.device,
                rows: dims[0],
                cols: dims[1],
                parent: None,
                storage: *STORAGE.get(storage).ok_or_else(whole)?,
                plain: Default::default(),
            });
            buffers.insert(engine, buffer.clone());
            every.push(buffer);
        }
        let start = self.start.clone();
        server::run(self.device, move |e, ids| {
            ids.healthy()?;
            e.put_snapshot(&start, &state, &contents)?;
            bound.iter().for_each(|&(id, engine)| ids.bind(id, engine));
            Ok(())
        })
        .map_err(|e: TtError| e.to_string())?;

        let every = Arc::new(every);
        let tensor = |k: Kept| k.tensor(&buffers, self.device);
        let restored = traces.into_iter().map(|t| {
            let outputs = t.outputs.into_iter().map(|(kind, k)| (kind, tensor(k)));
            let inputs = t.inputs.into_iter().map(tensor).collect();
            let (id, outputs, every) = (t.id, outputs.collect(), every.clone());
            let trace =
                TracedInference::from_parts(self.device, id, t.numerics, inputs, outputs, every);
            Some((t.name, trace?))
        });
        Ok(Restored {
            traces: restored.collect::<Option<_>>().ok_or_else(whole)?,
            tensors: tensors.into_iter().map(tensor).collect(),
        })
    }

    /// Keep the build that began here, `traces` by name and the `tensors` its caller holds, in place of the
    /// last one's. The card's part is read now; the file is written beside whatever comes next ([`wait`]). A
    /// build no snapshot can hold is said, and costs its caller nothing else.
    pub fn save(self, tensors: &[TtTensor], traces: &[(String, &TracedInference)]) {
        let (device, path) = (self.device, self.path().display().to_string());
        let began = std::time::Instant::now();
        let stored = match self.take(tensors, traces) {
            Ok(stored) => stored,
            Err(why) => {
                eprintln!("burn-tt: no trace snapshot kept of the build on {device}: {why}");
                return;
            }
        };
        eprintln!(
            "burn-tt: {} traces on {device} to keep in {path}: {:.2} GB, off the card in {:.1} s",
            traces.len(),
            stored.contents.len() as f64 / 1e9,
            began.elapsed().as_secs_f64()
        );
        let write = move || {
            if let Err(e) = self.file.write(&self.key, &stored) {
                eprintln!("burn-tt: the trace snapshot {path} was not written: {e}");
            }
        };
        let thread = std::thread::Builder::new().name("trace snapshot".into());
        if let Ok(t) = thread.spawn(write) {
            WRITING.lock().unwrap_or_else(|p| p.into_inner()).push(t);
        }
    }

    fn take(
        &self,
        tensors: &[TtTensor],
        traces: &[(String, &TracedInference)],
    ) -> Result<Stored, String> {
        let mut kept = Vec::new();
        for t in tensors {
            kept.push(Named::of(t)?);
        }
        let mut of_traces = Vec::new();
        for (name, trace) in traces {
            let (inputs, outputs) = trace.parts();
            let inputs = inputs.iter().map(Named::of).collect::<Result<Vec<_>, _>>();
            let outputs = outputs.into_iter().map(|(k, t)| Ok((k, Named::of(t)?)));
            let outputs = outputs.collect::<Result<Vec<_>, String>>();
            of_traces.push((
                name.clone(),
                trace.id(),
                trace.numerics(),
                inputs?,
                outputs?,
            ));
        }
        let start = self.start.clone();
        let taken = server::run(self.device, move |e, ids| {
            ids.healthy()?;
            let taken = e.take_snapshot(&start)?;
            // The storage each buffer's handle has, by the engine's number.
            let mut storage: HashMap<BufferId, usize> = HashMap::new();
            let mut w = Writer::default();
            let mut put = |w: &mut Writer, t: &Named| -> Result<(), TtError> {
                let engine = ids.get(t.id)?;
                if !taken.made.iter().any(|m| m.0 == engine) {
                    return Err(TtError::Device(
                        "a tensor made before the build is among what it is asked to keep".into(),
                    ));
                }
                storage.insert(engine, t.storage);
                t.kept.write(engine, w);
                Ok(())
            };
            w.len(kept.len());
            for t in &kept {
                put(&mut w, t)?;
            }
            w.len(of_traces.len());
            for (name, id, numerics, inputs, outputs) in &of_traces {
                w.text(name);
                w.u64(*id);
                w.flag(*numerics == Numerics::Performance);
                w.len(inputs.len());
                for t in inputs {
                    put(&mut w, t)?;
                }
                w.len(outputs.len());
                for (kind, t) in outputs {
                    w.flag(*kind == OutputKind::Bits);
                    put(&mut w, t)?;
                }
            }
            let mut head = Writer::default();
            head.bytes(&start);
            head.bytes(&taken.state);
            head.all(&taken.made, |h, (id, dims)| {
                h.u64(*id);
                dims.iter().for_each(|&n| h.len(n));
                let plain = STORAGE.iter().position(|&s| s == StorageFormat::F32);
                h.len(storage.get(id).copied().or(plain).expect("F32 is listed"));
            });
            head.0.extend_from_slice(&w.0);
            Ok(Stored {
                head: head.0,
                contents: taken.contents,
            })
        });
        taken.map_err(|e: TtError| e.to_string())
    }
}

/// The formats and dtypes a kept tensor may have, as a snapshot numbers them.
const STORAGE: [StorageFormat; 5] = [
    StorageFormat::F32,
    StorageFormat::Bf16,
    StorageFormat::Bfp8,
    StorageFormat::Bfp4,
    StorageFormat::Bfp2,
];
const DTYPES: [DType; 7] = [
    DType::F32,
    DType::BF16,
    DType::F16,
    DType::I32,
    DType::Bool(BoolStore::Native),
    DType::Bool(BoolStore::U8),
    DType::Bool(BoolStore::U32),
];

/// A tensor's handle, on the engine's buffer `engine`.
#[derive(Clone, Debug)]
struct Kept {
    engine: BufferId,
    transposed: bool,
    /// Its contents change after it is made (`server::written_in_place`).
    written: bool,
    dtype: DType,
    shape: Vec<usize>,
}

/// [`Kept`] while the engine's number of it is not known: by the caller's.
struct Named {
    id: BufferId,
    storage: usize,
    kept: Kept,
}

impl Named {
    fn of(t: &TtTensor) -> Result<Self, String> {
        let shape = t.shape().to_vec();
        let d = t.dram().ok_or("a tensor to keep is not on the card")?;
        if d.buffer.parent.is_some() {
            return Err(format!("the tensor {shape:?} to keep is a view of another"));
        }
        let storage = STORAGE.iter().position(|&s| s == d.buffer.storage);
        if !DTYPES.contains(&t.dtype()) {
            return Err(format!("a tensor of {:?} to keep", t.dtype()));
        }
        Ok(Named {
            id: d.buffer.id,
            storage: storage.expect("every format is listed"),
            kept: Kept {
                engine: 0,
                transposed: d.transposed,
                written: server::is_written_in_place(d.buffer.id),
                dtype: t.dtype(),
                shape,
            },
        })
    }
}

impl Kept {
    fn write(&self, engine: BufferId, w: &mut Writer) {
        w.u64(engine);
        w.flag(self.transposed);
        w.flag(self.written);
        let dtype = DTYPES.iter().position(|&d| d == self.dtype);
        w.len(dtype.expect("checked in `Named::of`"));
        w.all(&self.shape, |w, &n| w.len(n));
    }

    fn read(r: &mut Reader) -> Option<Self> {
        Some(Kept {
            engine: r.u64()?,
            transposed: r.flag()?,
            written: r.flag()?,
            dtype: *DTYPES.get(r.size()?)?,
            shape: r.all(Reader::size)?,
        })
    }

    fn tensor(self, buffers: &HashMap<u64, Arc<Buffer>>, device: TtDevice) -> TtTensor {
        let buffer = buffers[&self.engine].clone();
        if self.written {
            server::written_in_place(buffer.id);
        }
        let generation = 0;
        let dram = DramRef::of(buffer, self.transposed, generation);
        TtTensor::on_device(dram, Shape::from(self.shape), self.dtype, device)
    }
}

struct KeptTrace {
    name: String,
    id: u64,
    numerics: Numerics,
    inputs: Vec<Kept>,
    outputs: Vec<(OutputKind, Kept)>,
}

impl KeptTrace {
    fn read(r: &mut Reader) -> Option<Self> {
        Some(KeptTrace {
            name: r.text()?.into(),
            id: r.u64()?,
            numerics: match r.flag()? {
                true => Numerics::Performance,
                false => Numerics::Reference,
            },
            inputs: r.all(Kept::read)?,
            outputs: r.all(|r| {
                let kind = match r.flag()? {
                    true => OutputKind::Bits,
                    false => OutputKind::F32,
                };
                Some((kind, Kept::read(r)?))
            })?,
        })
    }
}
