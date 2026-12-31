//! Loading a pretrained safetensors file into a Burn module, strictly.
//!
//! `burn-store`'s own `load_from` is lenient: a tensor the module has and the file lacks keeps its
//! random initialisation, and a shape mismatch is recorded and skipped (`Applier::apply_tensor`
//! returns `None` and the parameter stays as it was). For a pretrained model that is the worst
//! failure there is, because the network still runs and produces plausible nonsense. So
//! [`load_safetensors`] turns every one of those outcomes into an error and names the tensors:
//!
//! * a parameter the file does not provide (`missing`),
//! * a shape or dtype mismatch, or an unreadable tensor (`errors`),
//! * a tensor in the file the model does not consume (`unused`), unless the caller's `ignore` says
//!   it is expected (PyTorch's `num_batches_tracked` counters, a tied `lm_head`).
//!
//! The dtype is the file's: `burn-store` builds each parameter with `Tensor::from_data(data,
//! (device, snapshot.dtype))`, so a BF16 checkpoint becomes a BF16 model. Nothing here casts.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};
use safetensors::tensor::TensorView;
use safetensors::SafeTensors;

static WEIGHTS: OnceLock<PathBuf> = OnceLock::new();

/// Read the checkpoints in `dir`, a directory for each as `cargo xtask fetch-weights` makes them, and not
/// this repository's: for a program run away from it. Once, before any is read; `false` where it is too
/// late.
pub fn set_weights_dir(dir: PathBuf) -> bool {
    WEIGHTS.set(dir).is_ok()
}

/// Where the checkpoints are: `vendor/weights`, or as [`set_weights_dir`] says.
fn weights_dir() -> &'static Path {
    WEIGHTS.get_or_init(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/weights"))
}

/// Where `cargo xtask fetch-weights --model <model>` puts a model's weights.
pub fn weights_path(model: &str) -> PathBuf {
    weights_dir().join(model).join("model.safetensors")
}

/// The files of a checkpoint fetched as several (`cargo xtask fetch-weights --model <model>`), in
/// the order given.
pub fn weights_files(model: &str, files: &[&str]) -> Vec<PathBuf> {
    let dir = weights_dir().join(model);
    files.iter().map(|f| dir.join(f)).collect()
}

/// How a checkpoint's names and layouts map onto the module.
pub struct Layout<'a> {
    /// `(regex, replacement)` applied to the file's tensor names, in order.
    pub remaps: &'a [(&'a str, &'a str)],
    /// Convert PyTorch layouts: `Linear` weights `[out, in]` to Burn's `[in, out]`, and the
    /// normalisation layers' `weight`/`bias` to `gamma`/`beta`.
    pub pytorch: bool,
    /// File tensors the module deliberately does not consume.
    pub ignore: &'a dyn Fn(&str) -> bool,
}

/// What a successful load did.
#[derive(Debug)]
pub struct Loaded {
    /// Parameters the file provided.
    pub applied: usize,
    /// File tensors left unconsumed on purpose (`Layout::ignore`).
    pub ignored: Vec<String>,
}

/// Why a load was refused.
#[derive(Debug)]
pub enum LoadError {
    /// The weights are not there; `cargo xtask fetch-weights` puts them in place.
    NotFetched(PathBuf),
    /// The file could not be read; the text names it.
    Store(String),
    /// The file and the module disagree; each entry names the tensor and the disagreement.
    Mismatch(Vec<String>),
    /// A card refused `what` of the load, or builds were stopped before it
    /// ([`burn_tt::stop_builds`]).
    Device {
        what: String,
        error: burn_tt::TtError,
    },
}

impl LoadError {
    /// A card's refusal of `what`.
    pub(crate) fn device(what: impl Into<String>) -> impl FnOnce(burn_tt::TtError) -> Self {
        move |error| LoadError::Device {
            what: what.into(),
            error,
        }
    }
}

/// An error once builds were stopped ([`burn_tt::stop_builds`]): for a load to call between its slow
/// steps.
pub(crate) fn may_load() -> Result<(), LoadError> {
    burn_tt::may_build().map_err(LoadError::device("loading the checkpoint"))
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::NotFetched(p) => write!(
                f,
                "{} does not exist: run `cargo xtask fetch-weights` first",
                p.display()
            ),
            LoadError::Store(e) => write!(f, "the checkpoint could not be read: {e}"),
            LoadError::Mismatch(m) => {
                write!(
                    f,
                    "the checkpoint does not match the model ({} problems):",
                    m.len()
                )?;
                for line in m.iter().take(24) {
                    write!(f, "\n  {line}")?;
                }
                if m.len() > 24 {
                    write!(f, "\n  ... and {} more", m.len() - 24)?;
                }
                Ok(())
            }
            LoadError::Device { what, error } => write!(f, "{what}: {error}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// A file of a checkpoint mapped into memory. An error to open or to read it names the file.
#[derive(Debug)]
pub(crate) struct MappedFile {
    path: PathBuf,
    map: memmap2::Mmap,
}

impl MappedFile {
    pub(crate) fn open(path: &Path) -> Result<Self, LoadError> {
        if !path.exists() {
            return Err(LoadError::NotFetched(path.to_path_buf()));
        }
        let at = |e: std::io::Error| LoadError::Store(format!("{}: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(at)?;
        // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(at)?;
        let path = path.to_path_buf();
        Ok(Self { path, map })
    }

    /// The tensors the file's header lists.
    pub(crate) fn tensors(&self) -> Result<SafeTensors<'_>, LoadError> {
        SafeTensors::deserialize(&self.map)
            .map_err(|e| LoadError::Store(format!("{}: {e}", self.path.display())))
    }

    /// Where `tensor`, one of [`Self::tensors`], begins in the file: its bytes are found there
    /// without the header, so that what holds the file need not borrow from it.
    pub(crate) fn offset(&self, tensor: &TensorView<'_>) -> usize {
        tensor.data().as_ptr() as usize - self.map.as_ptr() as usize
    }
}

impl std::ops::Deref for MappedFile {
    type Target = memmap2::Mmap;

    fn deref(&self) -> &memmap2::Mmap {
        &self.map
    }
}

/// Load `path` into `model`, refusing anything short of an exact match (see the module docs).
pub fn load_safetensors<B: Backend, M: Module<B>>(
    model: &mut M,
    path: &Path,
    layout: &Layout<'_>,
) -> Result<Loaded, LoadError> {
    load_safetensors_shards(model, &[path.to_path_buf()], layout)
}

/// [`load_safetensors`] for a checkpoint split over several files (`model-00001-of-00002...`):
/// each shard is applied in turn, and the checks are made over all of them, so a parameter is
/// missing only when no shard has it, and a file tensor unused only when nothing consumed it.
/// [`burn_tt::stop_builds`] ends it before the next shard.
pub fn load_safetensors_shards<B: Backend, M: Module<B>>(
    model: &mut M,
    paths: &[PathBuf],
    layout: &Layout<'_>,
) -> Result<Loaded, LoadError> {
    if let Some(absent) = paths.iter().find(|p| !p.exists()) {
        return Err(LoadError::NotFetched(absent.clone()));
    }
    let mut problems = Vec::new();
    let mut applied = Vec::new();
    let mut missing = Vec::new();
    let mut unused = Vec::new();
    for path in paths {
        may_load()?;
        let mut store = SafetensorsStore::from_file(path);
        if layout.pytorch {
            store = store.with_from_adapter(PyTorchToBurnAdapter);
        }
        for (from, to) in layout.remaps {
            store = store.with_key_remapping(*from, *to);
        }
        // Leniency is switched off by checking the result below, not by `allow_partial(false)`,
        // which aborts at the first missing name and so reports one problem at a time (and which
        // a shard, holding only part of the model, would always fail).
        store = store.allow_partial(true);

        let result = model
            .load_from(&mut store)
            .map_err(|e| LoadError::Store(format!("{}: {e}", path.display())))?;
        problems.extend(result.errors.iter().map(|e| e.to_string()));
        applied.extend(result.applied);
        missing.extend(result.missing);
        unused.extend(result.unused);
    }

    let applied: std::collections::HashSet<&str> = applied.iter().map(String::as_str).collect();
    let mut reported = std::collections::HashSet::new();
    for (name, why) in &missing {
        if !applied.contains(name.as_str()) && reported.insert(name.as_str()) {
            problems.push(format!("'{name}' is not in the file ({why})"));
        }
    }
    // `burn-store` lists a norm layer's `weight` and `bias` as unused even though the adapter
    // found them under the module's `gamma` and `beta` and applied them (checked in
    // `a_norm_layers_scale_and_shift_load_although_burn_store_lists_them_unused`). A file name
    // counts as consumed when its alias was applied; anything else unused is still reported.
    let consumed_by_alias = |name: &str| {
        layout.pytorch
            && [(".weight", ".gamma"), (".bias", ".beta")]
                .iter()
                .any(|(file, module)| {
                    name.strip_suffix(file)
                        .is_some_and(|stem| applied.contains(format!("{stem}{module}").as_str()))
                })
    };
    let (ignored, unexpected): (Vec<String>, Vec<String>) = unused
        .iter()
        .filter(|name| !consumed_by_alias(name))
        .cloned()
        .partition(|name| (layout.ignore)(name));
    for name in unexpected {
        problems.push(format!(
            "'{name}' is in the file and the model has no such parameter"
        ));
    }
    if problems.is_empty() {
        Ok(Loaded {
            applied: applied.len(),
            ignored,
        })
    } else {
        Err(LoadError::Mismatch(problems))
    }
}

/// Where a parameter's values come from ([`load_mapped_shards`]).
pub enum Source {
    /// The file tensor of this name, in the file's dtype.
    File(String),
    /// The file tensor of this name, widened to F32 on the host where the file has BF16: the device
    /// never holds it in both.
    Widened(String),
    /// Not the checkpoint: the parameter stays as the model was made.
    Model,
}

/// [`load_safetensors_shards`] for a checkpoint `burn-store` cannot open: one whose files also hold
/// tensors of a dtype it has no type for (F8_E4M3 experts beside BF16 matrices), which it refuses
/// while reading the header, before any filter. The shards are memory-mapped, and each float
/// parameter of `model` (BF16 or F32 in the file) is read from where `source` says for its module path
/// (the fields joined with `.`, a `Vec`'s index as a field). A `Linear`'s `weight` is transposed from
/// PyTorch's `[out, in]`.
///
/// Strict in the same way: a parameter no file has, a shape that differs, an unreadable dtype, a file
/// tensor two parameters read, or one nothing read that `ignore` (given the file's names) does not
/// expect is an error. So is a load that [`burn_tt::stop_builds`] ends.
pub fn load_mapped_shards<B: Backend, M: Module<B>>(
    model: M,
    paths: &[PathBuf],
    source: &dyn Fn(&str) -> Source,
    ignore: &dyn Fn(&str) -> bool,
) -> Result<(M, Loaded), LoadError> {
    let files = paths
        .iter()
        .map(|path| MappedFile::open(path))
        .collect::<Result<Vec<_>, _>>()?;
    let shards = files
        .iter()
        .map(MappedFile::tensors)
        .collect::<Result<Vec<_>, _>>()?;
    let mut mapper = FromShards {
        shards: &shards,
        source,
        path: Vec::new(),
        containers: Vec::new(),
        consumed: std::collections::HashSet::new(),
        problems: Vec::new(),
        stopped: None,
    };
    let model = model.map(&mut mapper);
    if let Some(stopped) = mapper.stopped {
        return Err(stopped);
    }
    let mut problems = mapper.problems;
    let mut ignored = Vec::new();
    for shard in &shards {
        for file_name in shard.names() {
            if mapper.consumed.contains(file_name) {
                continue;
            }
            if ignore(file_name) {
                ignored.push(file_name.to_string());
            } else {
                problems.push(format!(
                    "'{file_name}' is in the file and the model has no such parameter"
                ));
            }
        }
    }
    if problems.is_empty() {
        Ok((
            model,
            Loaded {
                applied: mapper.consumed.len(),
                ignored,
            },
        ))
    } else {
        Err(LoadError::Mismatch(problems))
    }
}

/// [`load_mapped_shards`]'s reader: fills each float parameter from the shard that has its name.
struct FromShards<'a> {
    shards: &'a [SafeTensors<'a>],
    source: &'a dyn Fn(&str) -> Source,
    path: Vec<String>,
    containers: Vec<String>,
    consumed: std::collections::HashSet<String>,
    problems: Vec<String>,
    /// Why the parameters from here on are left as they are.
    stopped: Option<LoadError>,
}

/// `n` values, value `k` made by `value(k)`, in parallel over runs of `row` values.
pub(crate) fn decode_par<T: Send + Default + Clone>(
    n: usize,
    row: usize,
    value: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    use rayon::prelude::*;
    let mut out = vec![T::default(); n];
    let run = row.max(4096 / row.max(1) * row).max(1);
    out.par_chunks_mut(run).enumerate().for_each(|(i, chunk)| {
        for (j, v) in chunk.iter_mut().enumerate() {
            *v = value(i * run + j);
        }
    });
    out
}

impl<B: Backend> ModuleMapper<B> for FromShards<'_> {
    fn enter_module(&mut self, name: &str, container: &str) {
        self.path.push(name.to_string());
        self.containers.push(container.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
        self.containers.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let joined = self.path.join(".");
        let (file_name, widened) = match (self.source)(&joined) {
            Source::File(name) => (name, false),
            Source::Widened(name) => (name, true),
            Source::Model => return param,
        };
        if self.stopped.is_none() {
            self.stopped = may_load().err();
        }
        if self.stopped.is_some() {
            return param;
        }
        // The container a field is entered with is the struct that holds it.
        let transposed = self.path.last().is_some_and(|f| f == "weight")
            && self
                .containers
                .last()
                .is_some_and(|c| c.ends_with("Linear"));
        let Some(view) = self.shards.iter().find_map(|s| s.tensor(&file_name).ok()) else {
            self.problems
                .push(format!("'{joined}' ('{file_name}') is not in the file"));
            return param;
        };
        let want = param.lazy_shape().to_vec();
        let device = param.lazy_device();
        let mut shape = view.shape().to_vec();
        let width = match view.dtype() {
            safetensors::Dtype::BF16 => 2,
            safetensors::Dtype::F32 => 4,
            other => {
                self.problems
                    .push(format!("'{file_name}' is {other:?}, not BF16 or F32"));
                return param;
            }
        };
        // Read from the mapped file (its page faults are the disk's), transposed and decoded, in
        // parallel over the result's rows: each value's bytes as they are, only moved.
        let decode = burn_tt::startup::span(burn_tt::startup::Stage::Decode);
        decode.bytes(view.data().len() as u64);
        let bytes = view.data();
        if transposed && shape.len() == 2 {
            shape = vec![shape[1], shape[0]];
        }
        if shape != want {
            self.problems
                .push(format!("'{file_name}' is {shape:?}, the module's {want:?}"));
            return param;
        }
        // Element `k` of the result is element `source(k)` of the file's.
        let (r, c) = if transposed && shape.len() == 2 {
            (shape[1], shape[0])
        } else {
            (0, 0)
        };
        let source = |k: usize| if r > 0 { (k % r) * c + k / r } else { k };
        let half = |k: usize| {
            let at = source(k) * 2;
            u16::from_le_bytes([bytes[at], bytes[at + 1]])
        };
        let data = if width == 2 && widened {
            let wide = |k| f32::from_bits((half(k) as u32) << 16);
            TensorData::new(decode_par(bytes.len() / 2, r.max(1), wide), want)
        } else if width == 2 {
            let kept = |k| burn::tensor::bf16::from_bits(half(k));
            TensorData::new(decode_par(bytes.len() / 2, r.max(1), kept), want)
        } else {
            let v: Vec<f32> = decode_par(bytes.len() / 4, r.max(1), |k| {
                let at = source(k) * 4;
                f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
            });
            TensorData::new(v, want)
        };
        if !self.consumed.insert(file_name.clone()) {
            self.problems
                .push(format!("'{file_name}' is read by two parameters"));
        }
        let dtype = data.dtype;
        Param::from_tensor(Tensor::from_data(data, (&device, dtype)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::{BatchNorm, BatchNormConfig, Linear, LinearConfig};
    use burn::tensor::{Tensor, TensorData};
    use burn_flex::{Flex, FlexDevice};
    use burn_store::BurnToPyTorchAdapter;

    #[derive(Module, Debug)]
    struct Small<B: Backend> {
        fc: Linear<B>,
        bn: BatchNorm<B>,
    }

    #[derive(Module, Debug)]
    struct Bigger<B: Backend> {
        fc: Linear<B>,
        bn: BatchNorm<B>,
        extra: Linear<B>,
    }

    fn small() -> Small<Flex> {
        Small {
            fc: LinearConfig::new(5, 3).init(&FlexDevice),
            bn: BatchNormConfig::new(3).init(&FlexDevice),
        }
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "tt-models-{}-{name}.safetensors",
            std::process::id()
        ))
    }

    /// Save `model` in the layout a PyTorch checkpoint has.
    fn save<M: ModuleSnapshot<Flex>>(model: &M, path: &Path) {
        let mut store = SafetensorsStore::from_file(path)
            .with_to_adapter(BurnToPyTorchAdapter)
            .overwrite(true);
        model.save_into(&mut store).unwrap();
    }

    fn bits<const D: usize>(t: Tensor<Flex, D>) -> Vec<u32> {
        t.into_data()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    const NONE: &dyn Fn(&str) -> bool = &|_| false;

    fn torch<'a>() -> Layout<'a> {
        Layout {
            remaps: &[],
            pytorch: true,
            ignore: NONE,
        }
    }

    #[test]
    fn a_checkpoint_loads_bit_for_bit() {
        let source = small();
        let path = scratch("roundtrip");
        save(&source, &path);

        let mut target = small();
        assert_ne!(
            bits(source.fc.weight.val()),
            bits(target.fc.weight.val()),
            "control: two initialisations must differ, or the test proves nothing"
        );
        let loaded = load_safetensors(&mut target, &path, &torch()).unwrap();
        assert!(loaded.applied >= 4, "applied {}", loaded.applied);
        assert_eq!(bits(source.fc.weight.val()), bits(target.fc.weight.val()));
        assert_eq!(
            bits(source.fc.bias.as_ref().unwrap().val()),
            bits(target.fc.bias.as_ref().unwrap().val())
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_parameter_the_file_lacks_is_an_error_not_a_random_initialisation() {
        let path = scratch("missing");
        save(&small(), &path);
        let mut bigger = Bigger::<Flex> {
            fc: LinearConfig::new(5, 3).init(&FlexDevice),
            bn: BatchNormConfig::new(3).init(&FlexDevice),
            extra: LinearConfig::new(3, 2).init(&FlexDevice),
        };
        let err = load_safetensors(&mut bigger, &path, &torch()).unwrap_err();
        let text = err.to_string();
        assert!(matches!(err, LoadError::Mismatch(_)), "{text}");
        assert!(text.contains("extra"), "{text}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_tensor_the_model_does_not_consume_is_an_error_unless_ignored() {
        let path = scratch("unused");
        save(
            &Bigger::<Flex> {
                fc: LinearConfig::new(5, 3).init(&FlexDevice),
                bn: BatchNormConfig::new(3).init(&FlexDevice),
                extra: LinearConfig::new(3, 2).init(&FlexDevice),
            },
            &path,
        );
        let err = load_safetensors(&mut small(), &path, &torch()).unwrap_err();
        assert!(err.to_string().contains("extra"), "{err}");

        let ignore_extra: &dyn Fn(&str) -> bool = &|n| n.starts_with("extra.");
        let loaded = load_safetensors(
            &mut small(),
            &path,
            &Layout {
                remaps: &[],
                pytorch: true,
                ignore: ignore_extra,
            },
        )
        .unwrap();
        assert_eq!(loaded.ignored.len(), 2, "{:?}", loaded.ignored);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_shape_mismatch_is_an_error() {
        let path = scratch("shape");
        save(&small(), &path);
        let mut wrong = Small::<Flex> {
            fc: LinearConfig::new(5, 4).init(&FlexDevice),
            bn: BatchNormConfig::new(4).init(&FlexDevice),
        };
        let err = load_safetensors(&mut wrong, &path, &torch()).unwrap_err();
        assert!(err.to_string().contains("expected"), "{err}");
        let _ = std::fs::remove_file(path);
    }

    #[derive(Module, Debug)]
    struct OnlyFc<B: Backend> {
        fc: Linear<B>,
    }

    #[derive(Module, Debug)]
    struct OnlyBn<B: Backend> {
        bn: BatchNorm<B>,
    }

    #[test]
    fn a_checkpoint_in_shards_loads_only_whole() {
        // Each shard is saved from its own module and compared with that module, not with a
        // clone: a clone of a parameter not yet read draws its initialiser again.
        let fc = OnlyFc {
            fc: LinearConfig::new(5, 3).init(&FlexDevice),
        };
        let mut bn = OnlyBn {
            bn: BatchNormConfig::new(3).init(&FlexDevice),
        };
        bn.bn.gamma = bn.bn.gamma.map(|t| t.add_scalar(0.5));
        let (first, second) = (scratch("shard-fc"), scratch("shard-bn"));
        save(&fc, &first);
        save(&bn, &second);

        let mut target = small();
        let loaded =
            load_safetensors_shards(&mut target, &[first.clone(), second.clone()], &torch())
                .unwrap();
        assert!(loaded.applied >= 4, "applied {}", loaded.applied);
        assert_eq!(bits(fc.fc.weight.val()), bits(target.fc.weight.val()));
        assert_eq!(bits(bn.bn.gamma.val()), bits(target.bn.gamma.val()));

        // The control: either shard alone is missing the other's parameters, by name.
        let err = load_safetensors_shards(&mut small(), std::slice::from_ref(&first), &torch())
            .unwrap_err();
        assert!(err.to_string().contains("bn."), "{err}");
        assert!(!err.to_string().contains("fc."), "{err}");
        let err = load_safetensors_shards(&mut small(), std::slice::from_ref(&second), &torch())
            .unwrap_err();
        assert!(err.to_string().contains("fc."), "{err}");
        let _ = std::fs::remove_file(first);
        let _ = std::fs::remove_file(second);
    }

    #[test]
    fn missing_weights_say_how_to_fetch_them() {
        let err = load_safetensors(
            &mut small(),
            Path::new("/nonexistent/m.safetensors"),
            &torch(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("fetch-weights"), "{err}");
    }

    /// Every reader names the file it could not open or read, whichever of several it is.
    #[test]
    fn a_file_that_is_no_checkpoint_is_refused_by_name() {
        let (good, bad) = (scratch("whole"), scratch("cut-short"));
        write_raw(
            &good,
            &[(
                "net.scale",
                safetensors::Dtype::F32,
                vec![2],
                f32_bytes(&[0.5; 2]),
            )],
        );
        std::fs::write(&bad, &std::fs::read(&good).unwrap()[..20]).unwrap();
        let files = [good.clone(), bad.clone()];
        let name = |p: &str| Source::File(format!("net.{p}"));
        let mapped = load_mapped_shards(mapped(), &files, &name, NONE).map(|_| ());
        let stored = load_safetensors_shards(&mut small(), &files, &torch()).map(|_| ());
        for refused in [mapped, stored] {
            let e = refused.unwrap_err();
            assert!(matches!(e, LoadError::Store(_)), "{e}");
            assert!(e.to_string().contains(bad.to_str().unwrap()), "{e}");
        }
        // Not one that is absent, which says how to get it.
        std::fs::remove_file(&bad).unwrap();
        let e = MappedFile::open(&bad).unwrap_err();
        assert!(matches!(&e, LoadError::NotFetched(p) if *p == bad), "{e}");
        std::fs::remove_file(good).unwrap();
    }

    #[test]
    fn a_norm_layers_scale_and_shift_load_although_burn_store_lists_them_unused() {
        // Gamma and beta start at 1 and 0 in both models, so a load that skipped them would
        // still match. Moving the source's off those values is what makes the check able to fail.
        let mut source = small();
        source.bn.gamma = source.bn.gamma.map(|t| t.add_scalar(0.5));
        source.bn.beta = source.bn.beta.map(|t| t.add_scalar(-0.25));
        let path = scratch("norm");
        save(&source, &path);

        let mut target = small();
        load_safetensors(&mut target, &path, &torch()).unwrap();
        assert_eq!(bits(source.bn.gamma.val()), bits(target.bn.gamma.val()));
        assert_eq!(bits(source.bn.beta.val()), bits(target.bn.beta.val()));
        assert_eq!(
            target.bn.gamma.val().into_data().to_vec::<f32>().unwrap(),
            vec![1.5; 3]
        );

        // The alias rule must not hide a real extra: `bn` itself is consumed, `stray` is not.
        let stray = Bigger::<Flex> {
            fc: LinearConfig::new(5, 3).init(&FlexDevice),
            bn: BatchNormConfig::new(3).init(&FlexDevice),
            extra: LinearConfig::new(3, 2).init(&FlexDevice),
        };
        save(&stray, &path);
        let err = load_safetensors(&mut small(), &path, &torch()).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("extra.weight"), "{text}");
        assert!(!text.contains("bn."), "{text}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn data_round_trips_through_tensordata() {
        // The control for `bits`: a known tensor reads back as the bits it was built from.
        let t = Tensor::<Flex, 1>::from_data(TensorData::new(vec![1.0f32, -0.0], [2]), &FlexDevice);
        assert_eq!(bits(t), vec![1.0f32.to_bits(), (-0.0f32).to_bits()]);
    }

    #[derive(Module, Debug)]
    struct Mapped<B: Backend> {
        fc: Linear<B>,
        scale: Param<Tensor<B, 1>>,
    }

    fn mapped() -> Mapped<Flex> {
        Mapped {
            fc: LinearConfig::new(3, 2).with_bias(false).init(&FlexDevice),
            scale: Param::from_tensor(Tensor::zeros([2], &FlexDevice)),
        }
    }

    /// A file of `(name, dtype, shape, bytes)` tensors.
    fn write_raw(path: &Path, tensors: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)]) {
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| {
                let view = safetensors::tensor::TensorView::new(*d, s.clone(), b).unwrap();
                (n.to_string(), view)
            })
            .collect();
        std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// The memory-mapped loader reads a checkpoint that also holds FP8 tensors, which
    /// `burn-store` refuses outright, and it is exactly as strict: values in the file's dtype, a
    /// `Linear` transposed, and the FP8 tensor accepted only because `ignore` expects it. Without
    /// that, and with a tensor missing or misshapen, it is refused by name.
    #[test]
    fn the_mapped_loader_reads_beside_fp8_tensors_and_refuses_what_it_cannot_place() {
        use safetensors::Dtype::{BF16, F32, F8_E4M3};
        let path = scratch("mapped");
        // PyTorch's `[out, in]`: rows [1, 2, 3] and [4, 5, 6].
        let weight = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let good = |extra: bool| {
            let mut t = vec![
                ("net.fc.weight", BF16, vec![2, 3], bf16_bytes(&weight)),
                ("net.scale", F32, vec![2], f32_bytes(&[0.5, -0.25])),
            ];
            if extra {
                t.push(("experts.0", F8_E4M3, vec![4], vec![0x38, 0x40, 0xb8, 0]));
            }
            t
        };
        let name = |p: &str| Source::File(format!("net.{p}"));
        let experts = |n: &str| n.starts_with("experts.");
        let load = |ignore: &dyn Fn(&str) -> bool| {
            load_mapped_shards(mapped(), std::slice::from_ref(&path), &name, ignore)
        };

        write_raw(&path, &good(true));
        let (model, loaded) = load(&experts).unwrap();
        assert_eq!(loaded.applied, 2);
        assert_eq!(loaded.ignored, vec!["experts.0".to_string()]);
        let w = model.fc.weight.val();
        assert_eq!(w.dtype(), burn::tensor::DType::BF16, "the file's dtype");
        let w: Vec<f32> = w.into_data().convert::<f32>().to_vec().unwrap();
        assert_eq!(w, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], "[in, out]");
        assert_eq!(
            bits(model.scale.val()),
            bits(Tensor::<Flex, 1>::from_data(
                TensorData::new(vec![0.5f32, -0.25], [2]),
                &FlexDevice
            ))
        );

        // The same values in F32, and a parameter that is the model's own.
        let wide = |p: &str| match p {
            "scale" => Source::Model,
            _ => Source::Widened(format!("net.{p}")),
        };
        let but_scale = |n: &str| experts(n) || n == "net.scale";
        let (model, loaded) =
            load_mapped_shards(mapped(), std::slice::from_ref(&path), &wide, &but_scale).unwrap();
        assert_eq!(loaded.applied, 1);
        let w = model.fc.weight.val().into_data().to_vec::<f32>().unwrap();
        assert_eq!(w, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], "widened");
        let kept = model.scale.val().into_data().to_vec::<f32>().unwrap();
        assert_eq!(kept, vec![0.0; 2], "the model's own");

        let refused = |e: LoadError, what: &str| match e {
            LoadError::Mismatch(m) => assert!(m.iter().any(|l| l.contains(what)), "{m:?}"),
            other => panic!("{other}"),
        };
        refused(load(NONE).unwrap_err(), "'experts.0' is in the file");
        write_raw(&path, &good(false)[..1]);
        refused(
            load(NONE).unwrap_err(),
            "'scale' ('net.scale') is not in the file",
        );
        let mut wrong = good(false);
        wrong[0].2 = vec![3, 2];
        write_raw(&path, &wrong);
        refused(
            load(NONE).unwrap_err(),
            "'net.fc.weight' is [2, 3], the module's [3, 2]",
        );
        let mut fp8 = good(false);
        fp8[1] = ("net.scale", F8_E4M3, vec![2], vec![0x38, 0x40]);
        write_raw(&path, &fp8);
        refused(load(NONE).unwrap_err(), "'net.scale' is F8_E4M3");
        std::fs::remove_file(&path).ok();
    }
}
