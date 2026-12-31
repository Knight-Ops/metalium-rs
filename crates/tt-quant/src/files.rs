//! The files a bank, its moments and a checkpoint are: written whole, and read where they lie.

use std::collections::HashMap;
use std::fmt::Display;
use std::io::ErrorKind;
use std::path::Path;

use rayon::prelude::*;
use safetensors::View;
use serde::de::DeserializeOwned;
use serde::Serialize;
use tt_models::load::{LoadError, MappedFile};

/// An error, with the file or directory it is about.
pub fn at<E: Display>(path: &Path) -> impl Fn(E) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let text = std::fs::read(path).map_err(at(path))?;
    serde_json::from_slice(&text).map_err(at(path))
}

/// What an earlier run kept in `path`, if one did.
pub fn kept<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, String> {
    match std::fs::read(path) {
        Ok(text) => serde_json::from_slice(&text).map(Some).map_err(at(path)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(path)(e)),
    }
}

pub fn write_json<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<(), String> {
    let text = serde_json::to_vec_pretty(value).map_err(at(path))?;
    whole(path, |part| std::fs::write(part, text))
}

/// `tensors` as a safetensors file, `about` its metadata.
pub fn write_tensors<S: AsRef<str> + Ord + Display, V: View>(
    path: &Path,
    tensors: impl IntoIterator<Item = (S, V)>,
    about: Option<HashMap<String, String>>,
) -> Result<(), String> {
    whole(path, |part| {
        safetensors::serialize_to_file(tensors, about, part)
    })
}

/// Written under another name first, so a file that exists is complete.
fn whole<E: Display>(
    path: &Path,
    write: impl FnOnce(&Path) -> Result<(), E>,
) -> Result<(), String> {
    let part = path.with_extension("part");
    write(&part).map_err(at(path))?;
    std::fs::rename(&part, path).map_err(at(path))
}

/// The safetensors file `path`, read where it lies.
pub fn map(path: &Path) -> Result<MappedFile, String> {
    MappedFile::open(path).map_err(|e| match e {
        // What a run before this one makes, not `fetch-weights`.
        LoadError::NotFetched(_) => at(path)("there is no such file"),
        e => e.to_string(),
    })
}

/// F32 values as a file has them.
pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .par_chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}
