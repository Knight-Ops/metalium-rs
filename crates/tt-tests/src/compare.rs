//! Values against values, bit for bit.

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};

/// The bits of each value.
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The values of an F32 tensor, brought to the host.
pub fn values_of<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data()
        .to_vec()
        .expect("an F32 tensor's data holds F32 values")
}

/// The bits of an F32 tensor's values.
pub fn bits_of<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<u32> {
    bits(&values_of(t))
}

/// Fail unless `got` is `want`, NaN payloads and the signs of zeros included.
#[track_caller]
pub fn assert_same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let differs = |i: &usize| got[*i].to_bits() != want[*i].to_bits();
    if let Some(i) = (0..got.len()).find(differs) {
        panic!(
            "{what}: {} of {} differ; first at {i}: {:e} ({:#010x}) for {:e} ({:#010x})",
            (0..got.len()).filter(differs).count(),
            got.len(),
            got[i],
            got[i].to_bits(),
            want[i],
            want[i].to_bits()
        );
    }
}

/// [`assert_same_bits`] of values already taken as words.
#[track_caller]
pub fn assert_same_words(got: &[u32], want: &[u32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let differs = |i: &usize| got[*i] != want[*i];
    if let Some(i) = (0..got.len()).find(differs) {
        panic!(
            "{what}: {} of {} differ; first at {i}: {:#010x} for {:#010x}",
            (0..got.len()).filter(differs).count(),
            got.len(),
            got[i],
            want[i]
        );
    }
}

/// `v` as a `[r, c]` matrix on burn-flex, the host's oracle.
pub fn flex(v: &[f32], r: usize, c: usize) -> Tensor<Flex, 2> {
    Tensor::from_data(TensorData::new(v.to_vec(), [r, c]), &FlexDevice)
}

/// `got` within `rel` (relative) plus `abs` of Flex's `want`, plus Flex's ulp;
/// a NaN by class; an infinity exactly; a denormal or zero answer as a zero,
/// either side of the range's end within the bound.
pub fn assert_close(got: f32, want: f32, rel: f64, abs: f64, what: &str) {
    if want.is_nan() {
        assert!(got.is_nan(), "{what}: {got:e} vs NaN");
        return;
    }
    assert!(!got.is_nan(), "{what}: NaN vs {want:e}");
    if want.is_infinite() {
        assert_eq!(got, want, "{what}");
        return;
    }
    let (g, w) = (f64::from(got), f64::from(want));
    let tol = (rel + 1.2e-7) * w.abs() + abs + f64::from(f32::MIN_POSITIVE);
    assert!(
        (g - w).abs() <= tol,
        "{what}: {got:e} vs Flex {want:e}: {:e} > {tol:e}",
        (g - w).abs()
    );
}

/// How many words of two results of `cols` columns differ, and where the first does; `None` if none do.
pub fn first_differing(got: &[u32], want: &[u32], cols: usize) -> Option<String> {
    let i = got.iter().zip(want).position(|(a, b)| a != b)?;
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    Some(format!(
        "{n} of {} differ; first ({}, {}): {:#010x} for {:#010x}",
        got.len(),
        i / cols,
        i % cols,
        got[i],
        want[i]
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::panic_message;

    #[test]
    fn a_nan_is_itself_and_no_other() {
        let nan = f32::from_bits(0x7fc1_2345);
        assert_same_bits(&[nan, -0.0], &[nan, -0.0], "the same");
        let said = panic_message(|| assert_same_bits(&[1.0, nan], &[1.0, f32::NAN], "a payload"));
        assert!(
            said.starts_with("a payload: 1 of 2 differ; first at 1"),
            "{said}"
        );
    }

    #[test]
    fn a_zero_s_sign_and_a_missing_value_are_differences() {
        let said = panic_message(|| assert_same_bits(&[0.0], &[-0.0], "a sign"));
        assert!(
            said.contains("0x00000000) for") && said.contains("0x80000000"),
            "{said}"
        );
        let said = panic_message(|| assert_same_bits(&[1.0], &[1.0, 2.0], "a length"));
        assert!(said.contains("a length: lengths"), "{said}");
        let said = panic_message(|| assert_same_words(&[1, 2, 4], &[1, 3, 5], "words"));
        assert!(
            said.starts_with("words: 2 of 3 differ; first at 1"),
            "{said}"
        );
    }
}
