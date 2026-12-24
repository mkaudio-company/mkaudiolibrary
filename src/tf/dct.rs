//! Discrete Cosine Transform (type II / III, the "the" DCT and its inverse).
//!
//! `O(n log n)`, by reordering the input so that a real FFT of the same length
//! (see [`crate::tf::fft`]) yields the cosine sums (Makhoul's algorithm).

use std::f64::consts::PI;

use super::complex::Complex64;
use super::fft::{irfft, rfft};

/// `exp(-i * pi * k / (2 * n))`, the phase between the DFT and DCT of a bin.
fn phase(k: usize, n: usize) -> Complex64 {
    let (sin, cos) = (-PI * k as f64 / (2 * n) as f64).sin_cos();
    Complex64::new(cos as f32, sin as f32)
}

/// Where sample `index` goes in the FFT's input: even samples in order from
/// the front, odd samples from the back.
fn reordered(index: usize, n: usize) -> usize {
    if index.is_multiple_of(2) {
        index / 2
    } else {
        n - 1 - index / 2
    }
}

/// DCT-II. `idct2(dct2(x))` recovers `x` exactly (up to floating point).
pub fn dct2(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    let mut shuffled = vec![0.0; n];
    for (index, &x) in input.iter().enumerate() {
        shuffled[reordered(index, n)] = x;
    }

    // Each bin of the half spectrum holds two outputs, `k` and `n - k`.
    let mut output = vec![0.0; n];
    for (k, &bin) in rfft(&shuffled).iter().enumerate() {
        let value = bin * phase(k, n);
        output[k % n] = value.re;
        if k > 0 {
            output[n - k] = -value.im;
        }
    }
    output
}

/// DCT-III, scaled by `2/N` to be the exact inverse of [`dct2`].
pub fn idct2(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }

    let spectrum: Vec<Complex64> = (0..=n / 2)
        .map(|k| {
            let im = if k == 0 { 0.0 } else { -input[n - k] };
            Complex64::new(input[k % n], im) * phase(k, n).conj()
        })
        .collect();
    let shuffled = irfft(&spectrum, n);
    (0..n).map(|index| shuffled[reordered(index, n)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn idct2_of_dct2_is_identity() {
        let input: Vec<f32> = (0..40).map(|i| (i as f32 * 0.21).sin() + 0.3).collect();
        let roundtrip = idct2(&dct2(&input));
        for (a, b) in input.iter().zip(roundtrip.iter()) {
            assert!((a - b).abs() < 1e-4, "{} vs {}", a, b);
        }
    }

    #[test]
    fn dct2_matches_its_definition_at_every_length() {
        for n in 0..=33 {
            let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.9).cos() + 0.1).collect();
            let output = dct2(&input);
            assert_eq!(output.len(), n);
            for (k, &actual) in output.iter().enumerate() {
                let expected: f32 = input
                    .iter()
                    .enumerate()
                    .map(|(t, x)| x * (PI / n as f32 * (t as f32 + 0.5) * k as f32).cos())
                    .sum();
                assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
            }
            for (a, b) in idct2(&output).iter().zip(&input) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }
}
