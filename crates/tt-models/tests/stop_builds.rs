//! `burn_tt::stop_builds` ends a load: a process of its own, for the switch is the whole process's.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::backend::Backend;
use burn_flex::{Flex, FlexDevice};
use safetensors::tensor::{Dtype, TensorView};
use tt_models::load::{load_mapped_shards, load_safetensors, Layout, LoadError, Source};

#[derive(Module, Debug)]
struct Net<B: Backend> {
    scale: Linear<B>,
}

/// While builds are stopped a load ends by saying so, not as a file that does not match its model,
/// and it loads again after.
#[test]
fn a_load_ends_while_builds_are_stopped() {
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
