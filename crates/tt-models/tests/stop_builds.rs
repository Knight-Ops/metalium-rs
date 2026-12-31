//! `burn_tt::stop_builds` ends a load: a process of its own, for the switch is the whole process's.

use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::storage::{RowSource, Rows};
use safetensors::tensor::{Dtype, TensorView};
use tt_models::glimmer::sharded::{ShardedGlimmer, Storage, Weights};
use tt_models::glimmer::GlimmerConfig;
use tt_models::load::{load_mapped_shards, load_safetensors, Layout, LoadError, Source};

/// Held by the test that turns the switch.
static SWITCH: Mutex<()> = Mutex::new(());

#[derive(Module, Debug)]
struct Net<B: Backend> {
    scale: Linear<B>,
}

/// While builds are stopped a load ends by saying so, not as a file that does not match its model,
/// and it loads again after.
#[test]
fn a_load_ends_while_builds_are_stopped() {
    let _switch = SWITCH.lock().unwrap_or_else(PoisonError::into_inner);
    let file = std::env::temp_dir().join(format!("stop-builds-{}.safetensors", std::process::id()));
    let bytes: Vec<u8> = (0..6u8).flat_map(|v| f32::from(v).to_le_bytes()).collect();
    let weight = TensorView::new(Dtype::F32, vec![3, 2], &bytes).unwrap();
    safetensors::serialize_to_file([("scale.weight", weight)], None, &file).unwrap();
    let net = || Net::<Flex> {
        scale: LinearConfig::new(2, 3).with_bias(false).init(&FlexDevice),
    };
    let mapped = || {
        let name = |path: &str| Source::File(path.to_string());
        load_mapped_shards(net(), std::slice::from_ref(&file), &name, &|_| false).map(|_| ())
    };
    let stored = || {
        let layout = Layout {
            remaps: &[],
            pytorch: true,
            ignore: &|_| false,
        };
        load_safetensors(&mut net(), &file, &layout).map(|_| ())
    };
    let loads: [&dyn Fn() -> Result<(), LoadError>; 2] = [&mapped, &stored];
    for load in loads {
        load().unwrap();
        burn_tt::stop_builds(true);
        let refused = load().unwrap_err();
        burn_tt::stop_builds(false);
        assert!(matches!(refused, LoadError::Device { .. }), "{refused}");
        assert!(refused.to_string().contains("was stopped"), "{refused}");
        load().unwrap();
    }
    std::fs::remove_file(file).unwrap();
}

const SMALL: GlimmerConfig = GlimmerConfig {
    hidden: 32,
    heads: 4,
    kv_heads: 2,
    head_dim: 8,
    global_every: 3,
    sliding_window: 3,
    rope_theta: 10_000.0,
    global_rope_theta: None,
    ff: 48,
    vocab: 64,
    layers: 3,
    eps: 1e-5,
    post_norm_eps: 1e-8,
    qk_scale: 3.87,
    output_multiplier: 0.5,
    logit_cap: 20.0,
};

/// Zeros for every weight of [`SMALL`]; builds stop as `stops_at` is read.
struct Zeros {
    stops_at: &'static str,
    asked: Mutex<Vec<String>>,
}

impl Weights for Zeros {
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource> {
        self.asked.lock().unwrap().push(parts[0].0.to_string());
        let shape = [inputs.len(), parts.iter().map(|p| p.1.len()).sum()];
        Arc::new(Rows::new(vec![0.0; shape[0] * shape[1]], shape))
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        self.asked.lock().unwrap().push(name.to_string());
        if name == self.stops_at {
            burn_tt::stop_builds(true);
        }
        vec![0.0; SMALL.hidden]
    }
}

fn held(source: Arc<dyn RowSource>, device: &FlexDevice) -> Tensor<Flex, 2> {
    let data = TensorData::zeros::<f32, _>(source.shape());
    Tensor::from_data(data, device)
}

/// A sharded model's load that is stopped amid a layer ends before the next one, on every shard: a
/// server asked to end does not first read the rest of the checkpoint.
#[test]
fn a_sharded_load_ends_at_the_layer_it_is_stopped_in() {
    let _switch = SWITCH.lock().unwrap_or_else(PoisonError::into_inner);
    let storage = Storage {
        matrix: &|source, _, device| Ok(held(source, device)),
        table: &held,
        operand: DType::F32,
        parts: None,
        kv: DType::F32,
    };
    let load = |stops_at| {
        let weights = Zeros {
            stops_at,
            asked: Mutex::default(),
        };
        let made = ShardedGlimmer::<Flex>::new(
            &SMALL,
            SMALL.layers,
            &weights,
            &storage,
            &[FlexDevice; 2],
            Arc::new(tt_models::parallel::SameDevice),
        );
        burn_tt::stop_builds(false);
        (made.map(|_| ()), weights.asked.into_inner().unwrap())
    };
    let (made, all) = load("");
    made.unwrap();
    assert!(all.iter().any(|name| name == "lm_head"));
    let (made, asked) = load("layers.1.input_layernorm");
    let refused = made.unwrap_err();
    assert!(matches!(refused, LoadError::Device { .. }), "{refused}");
    assert!(refused.to_string().contains("was stopped"), "{refused}");
    let last = asked.last().unwrap();
    assert!(last.starts_with("layers.1."), "{last} was read");
}
