//! A model's calibration moments on disk, a file a layer: what a card computes in minutes, kept so that
//! the rounding, which takes the host hours, needs no card and can be done again.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use rayon::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};

use crate::calibrate::{Activations, Moment, Sequence};
use crate::files::{at, floats, kept, write_json, write_tensors};
use crate::stages::Stages;

type Hidden = Tensor<Flex, 3>;
/// A tensor of a file: name, shape, values.
type Named = (String, Vec<usize>, Vec<f32>);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Index {
    pub model: String,
    /// SHA-256 of the calibration set's file.
    pub calibration: String,
}

pub struct Moments {
    dir: PathBuf,
    pub index: Index,
}

impl Moments {
    /// The moments in `dir`, made there if there are none; another model's or set's are refused.
    pub fn open(dir: &Path, index: Index) -> Result<Self, String> {
        let path = dir.join("index.json");
        match kept::<Index>(&path)? {
            Some(held) if held != index => {
                return Err(at(&path)(format!("holds {held:?}, not {index:?}")));
            }
            Some(_) => {}
            None => {
                std::fs::create_dir_all(dir).map_err(at(dir))?;
                write_json(&path, &index)?;
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            index,
        })
    }

    fn layer_file(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer-{layer:03}.safetensors"))
    }

    fn entering_file(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("entering-{layer:03}.safetensors"))
    }

    pub fn has(&self, layer: usize) -> bool {
        self.layer_file(layer).exists()
    }

    /// Runs layers up to `to` of `model` over `sequences` by `on`, from the first one not here. What
    /// enters the next is kept, so another call goes on from there.
    pub fn fill<M: Stages>(
        &self,
        model: &M,
        sequences: &[Sequence],
        to: usize,
        on: &mut impl Activations,
    ) -> Result<(), String> {
        let from = (0..to).take_while(|&l| self.has(l)).count();
        if from == to {
            return Ok(());
        }
        let mut hidden: Vec<Hidden> = match from {
            0 => sequences.iter().map(|s| model.embed(&s.tokens)).collect(),
            _ => read(&self.entering_file(from))?
                .into_iter()
                .map(|(_, dims, v)| Hidden::from_data(TensorData::new(v, dims), &FlexDevice))
                .collect(),
        };
        for layer in from..to {
            let started = std::time::Instant::now();
            model.load(layer)?;
            let moments = on.layer(layer, &mut hidden)?;
            let ran = started.elapsed();
            self.write(layer, &moments)?;
            let entering: Vec<_> = hidden
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let v = x.to_data().to_vec::<f32>().expect("F32 activations");
                    (format!("{i:06}"), x.dims().to_vec(), v)
                })
                .collect();
            write(&self.entering_file(layer + 1), &entering)?;
            let _ = std::fs::remove_file(self.entering_file(layer));
            eprintln!(
                "layer {layer}: moments in {ran:.1?}, kept in {:.1?}",
                started.elapsed() - ran
            );
        }
        Ok(())
    }

    /// Each moment's lower triangle, row after row.
    fn write(&self, layer: usize, moments: &BTreeMap<String, Moment>) -> Result<(), String> {
        let packed: Vec<_> = moments
            .iter()
            .map(|(site, m)| {
                let rows = m.sum.chunks(m.width).enumerate();
                let lower: Vec<f32> = rows.flat_map(|(i, r)| &r[..=i]).copied().collect();
                let name = format!("{site}/{}/{}", m.width, m.tokens);
                (name, vec![lower.len()], lower)
            })
            .collect();
        write(&self.layer_file(layer), &packed)
    }

    pub fn read(&self, layer: usize) -> Result<BTreeMap<String, Moment>, String> {
        let path = self.layer_file(layer);
        let whole = |(name, _, lower): Named| {
            let mut parts = name.split('/');
            let site = parts.next()?.to_string();
            let mut number = || parts.next()?.parse::<usize>().ok();
            let (width, tokens) = (number()?, number()?);
            if width == 0 || lower.len() != width * (width + 1) / 2 {
                return None;
            }
            let mut sum = vec![0f32; width * width];
            for (i, row) in sum.chunks_mut(width).enumerate() {
                row[..=i].copy_from_slice(&lower[i * (i + 1) / 2..][..=i]);
            }
            Some((site, Moment { width, tokens, sum }))
        };
        let read = read(&path)?.into_iter().map(whole);
        read.collect::<Option<_>>()
            .ok_or_else(|| format!("{}: not a file of moments", path.display()))
    }
}

fn write(path: &Path, tensors: &[Named]) -> Result<(), String> {
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, v)| v.par_iter().flat_map_iter(|v| v.to_le_bytes()).collect())
        .collect();
    let views = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, dims, _), b)| {
            let view = TensorView::new(Dtype::F32, dims.clone(), b);
            view.map(|v| (name, v)).map_err(at(path))
        })
        .collect::<Result<Vec<_>, _>>()?;
    write_tensors(path, views, None)
}

/// A file's tensors in the order of their names.
fn read(path: &Path) -> Result<Vec<Named>, String> {
    let bytes = std::fs::read(path).map_err(at(path))?;
    let held = safetensors::SafeTensors::deserialize(&bytes).map_err(at(path))?;
    let mut out: Vec<_> = held
        .tensors()
        .into_iter()
        .map(|(name, t)| (name, t.shape().to_vec(), floats(t.data())))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moment_is_read_as_it_was_written_or_not_at_all() {
        let dir = std::env::temp_dir().join(format!("tt-quant-moments-{}", std::process::id()));
        let index = |model: &str| Index {
            model: model.into(),
            calibration: "set".into(),
        };
        let moments = Moments::open(&dir, index("toy")).unwrap();
        assert!(Moments::open(&dir, index("other")).is_err());
        let sum = vec![1.0, 0.0, 2.0, 3.0];
        let of = Moment {
            width: 2,
            tokens: 5,
            sum: sum.clone(),
        };
        moments
            .write(0, &BTreeMap::from([("mlp_in".into(), of)]))
            .unwrap();
        let read = &moments.read(0).unwrap()["mlp_in"];
        assert_eq!((read.width, read.tokens, &read.sum), (2, 5, &sum));
        let short = ("mlp_in/2/5".to_string(), vec![2], vec![1.0, 2.0]);
        write(&moments.layer_file(1), &[short]).unwrap();
        let refused = moments.read(1).err().unwrap();
        std::fs::write(dir.join("index.json"), "{").unwrap();
        assert!(Moments::open(&dir, index("toy")).is_err(), "a broken index");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(refused.contains("not a file of moments"), "{refused}");
    }
}
