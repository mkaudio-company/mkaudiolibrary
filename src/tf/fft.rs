//! Discrete/Fast Fourier Transform.
//!
//! - [`Fft`]/[`RealFft`] - reusable `O(n log n)` transforms for any length.
//!   They precompute everything that depends on the length alone, so use one
//!   of these when transforming many blocks of the same size.
//! - [`fft`]/[`ifft`]/[`rfft`]/[`irfft`] - the same as one-off functions. The
//!   real-input/real-output versions skip the conjugate-symmetric half of the
//!   spectrum.
//! - [`dft`] - naive `O(n^2)` transform, SIMD-accelerated per-bin dot
//!   products (via [`crate::simd::dot`]); useful as a reference.
//!
//! Power-of-2 lengths use an iterative radix-2 Cooley-Tukey FFT, all others
//! Bluestein's algorithm (chirp-z), itself built on the radix-2 core.

use std::f64::consts::PI;

use super::complex::Complex64;

/// `exp(-i * pi * numerator / denominator)`, computed in `f64` so that long
/// transforms don't accumulate the rounding error of their angles.
fn twiddle(numerator: usize, denominator: usize) -> Complex64 {
    let (sin, cos) = (-PI * numerator as f64 / denominator as f64).sin_cos();
    Complex64::new(cos as f32, sin as f32)
}

/// Naive `O(n^2)` DFT. Correct for any length; prefer [`fft`] for anything
/// beyond a few hundred samples.
pub fn dft(input: &[f32]) -> Vec<Complex64> {
    let n = input.len();
    let twiddles: Vec<Complex64> = (0..n).map(|t| twiddle(2 * t, n)).collect();
    let mut cos_table = vec![0.0; n];
    let mut sin_table = vec![0.0; n];

    (0..n)
        .map(|k| {
            for t in 0..n {
                let w = twiddles[(k * t) % n];
                cos_table[t] = w.re;
                sin_table[t] = w.im;
            }
            Complex64::new(
                crate::simd::dot(input, &cos_table),
                crate::simd::dot(input, &sin_table),
            )
        })
        .collect()
}

/// In-place iterative radix-2 Cooley-Tukey FFT.
struct Radix2 {
    // Pairs of indices to exchange for the bit-reversed input order.
    swaps: Vec<(u32, u32)>,
    // Twiddle factors of each stage from the third on, one after the other.
    twiddles: Vec<Complex64>,
}

impl Radix2 {
    /// `len` must be a power of 2.
    fn new(len: usize) -> Self {
        let bits = len.trailing_zeros();
        let swaps = (1..len)
            .map(|i| (i, i.reverse_bits() >> (usize::BITS - bits)))
            .filter(|(i, j)| i < j)
            .map(|(i, j)| (i as u32, j as u32))
            .collect();
        let twiddles = std::iter::successors(Some(4), |half| Some(half * 2))
            .take_while(|half| *half < len)
            .flat_map(|half| (0..half).map(move |j| twiddle(j, half)))
            .collect();
        Self { swaps, twiddles }
    }

    fn process(&self, data: &mut [Complex64]) {
        for &(i, j) in &self.swaps {
            data.swap(i as usize, j as usize);
        }

        // The first two stages only multiply by 1 and -i.
        if data.len() == 2 {
            (data[0], data[1]) = (data[0] + data[1], data[0] - data[1]);
        }
        for block in data.as_chunks_mut::<4>().0 {
            let (a, b) = (block[0] + block[1], block[0] - block[1]);
            let (c, d) = (block[2] + block[3], block[2] - block[3]);
            let d = Complex64::new(d.im, -d.re);
            *block = [a + c, b + d, a - c, b - d];
        }

        let mut twiddles = self.twiddles.as_slice();
        let mut half = 4;
        while half < data.len() {
            let (stage, rest) = twiddles.split_at(half);
            for block in data.chunks_exact_mut(half * 2) {
                let (low, high) = block.split_at_mut(half);
                for ((u, v), &w) in low.iter_mut().zip(high).zip(stage) {
                    let product = *v * w;
                    (*u, *v) = (*u + product, *u - product);
                }
            }
            twiddles = rest;
            half *= 2;
        }
    }
}

/// Bluestein's algorithm (chirp-z transform): reduces an arbitrary-length
/// DFT to a power-of-2 convolution.
struct Bluestein {
    chirp: Vec<Complex64>,
    // Spectrum of the conjugate chirp, scaled for the inverse transform.
    filter: Vec<Complex64>,
    inner: Radix2,
    scratch: Vec<Complex64>,
}

impl Bluestein {
    fn new(len: usize) -> Self {
        let inner_len = (2 * len - 1).next_power_of_two();
        let inner = Radix2::new(inner_len);
        let chirp: Vec<Complex64> = (0..len)
            .map(|k| twiddle((k as u128 * k as u128 % (2 * len as u128)) as usize, len))
            .collect();

        let mut filter = vec![Complex64::default(); inner_len];
        let scale = 1.0 / inner_len as f32;
        for (k, c) in chirp.iter().enumerate() {
            let value = c.conj().scale(scale);
            filter[k] = value;
            filter[(inner_len - k) % inner_len] = value;
        }
        inner.process(&mut filter);

        Self {
            chirp,
            filter,
            inner,
            scratch: vec![Complex64::default(); inner_len],
        }
    }

    fn process(&mut self, data: &mut [Complex64]) {
        self.scratch.fill(Complex64::default());
        for ((slot, &x), &c) in self.scratch.iter_mut().zip(&*data).zip(&self.chirp) {
            *slot = x * c;
        }
        self.inner.process(&mut self.scratch);
        // Conjugating before and after turns a forward transform into an
        // inverse one.
        for (x, &f) in self.scratch.iter_mut().zip(&self.filter) {
            *x = (*x * f).conj();
        }
        self.inner.process(&mut self.scratch);
        for ((slot, &x), &c) in data.iter_mut().zip(&self.scratch).zip(&self.chirp) {
            *slot = x.conj() * c;
        }
    }
}

enum Algorithm {
    Radix2(Radix2),
    Bluestein(Box<Bluestein>),
}

/// Reusable complex FFT of a fixed length.
///
/// Transforms in place and never allocates after construction.
///
/// # Example
/// ```
/// use mkaudiolibrary::tf::{Complex64, fft::Fft};
///
/// let mut fft = Fft::new(8);
/// let mut data = [Complex64::new(1.0, 0.0); 8];
/// fft.forward(&mut data);
/// assert_eq!(data[0], Complex64::new(8.0, 0.0));
/// fft.inverse(&mut data);
/// assert_eq!(data[0], Complex64::new(1.0, 0.0));
/// ```
pub struct Fft {
    len: usize,
    algorithm: Algorithm,
}

impl Fft {
    /// Prepare transforms of `len` samples. Any length works; powers of 2 are
    /// the fastest.
    pub fn new(len: usize) -> Self {
        let algorithm = if len <= 1 || len.is_power_of_two() {
            Algorithm::Radix2(Radix2::new(len.max(1)))
        } else {
            Algorithm::Bluestein(Box::new(Bluestein::new(len)))
        };
        Self { len, algorithm }
    }

    /// The transform length.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the transform length is zero.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forward transform, in place and unnormalized.
    ///
    /// # Panics
    /// Panics if `data` doesn't have the length given to [`Fft::new`].
    pub fn forward(&mut self, data: &mut [Complex64]) {
        assert_eq!(data.len(), self.len, "FFT length mismatch");
        match &mut self.algorithm {
            Algorithm::Radix2(radix2) => radix2.process(data),
            Algorithm::Bluestein(bluestein) => bluestein.process(data),
        }
    }

    /// Inverse transform, in place and scaled by `1 / len`, so that it undoes
    /// [`Fft::forward`].
    ///
    /// # Panics
    /// Panics if `data` doesn't have the length given to [`Fft::new`].
    pub fn inverse(&mut self, data: &mut [Complex64]) {
        for x in data.iter_mut() {
            *x = x.conj();
        }
        self.forward(data);
        let scale = 1.0 / self.len as f32;
        for x in data {
            *x = x.conj().scale(scale);
        }
    }
}

/// Reusable FFT of a fixed length between real samples and the non-negative
/// half of their spectrum.
///
/// Even lengths take a complex FFT of half the length, so this is about twice
/// as fast as [`Fft`]. Never allocates after construction.
pub struct RealFft {
    len: usize,
    // Of half the length if that is even, else of the full length.
    fft: Fft,
    // Factors separating the interleaved half-length transforms; empty if odd.
    twiddles: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl RealFft {
    /// Prepare transforms of `len` samples. Any length works; powers of 2 are
    /// the fastest.
    pub fn new(len: usize) -> Self {
        let is_even = len.is_multiple_of(2);
        let fft = Fft::new(if is_even { len / 2 } else { len });
        Self {
            len,
            twiddles: if is_even && len > 0 {
                (0..=len / 2).map(|k| twiddle(2 * k, len)).collect()
            } else {
                Vec::new()
            },
            scratch: vec![Complex64::default(); fft.len()],
            fft,
        }
    }

    /// The transform length, in samples.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the transform length is zero.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of bins in the half spectrum, `len / 2 + 1`.
    pub fn num_bins(&self) -> usize {
        self.len / 2 + 1
    }

    /// Forward transform, unnormalized.
    ///
    /// # Panics
    /// Panics if `input` isn't [`len`](Self::len) samples or `spectrum` isn't
    /// [`num_bins`](Self::num_bins) bins long.
    pub fn forward(&mut self, input: &[f32], spectrum: &mut [Complex64]) {
        assert_eq!(input.len(), self.len, "FFT length mismatch");
        assert_eq!(spectrum.len(), self.num_bins(), "FFT bin count mismatch");
        if self.len == 0 {
            spectrum.fill(Complex64::default());
            return;
        }

        if self.twiddles.is_empty() {
            for (slot, &x) in self.scratch.iter_mut().zip(input) {
                *slot = Complex64::new(x, 0.0);
            }
            self.fft.forward(&mut self.scratch);
            spectrum.copy_from_slice(&self.scratch[..spectrum.len()]);
            return;
        }

        // Even samples as real parts, odd samples as imaginary parts.
        for (slot, &[re, im]) in self.scratch.iter_mut().zip(input.as_chunks::<2>().0) {
            *slot = Complex64::new(re, im);
        }
        self.fft.forward(&mut self.scratch);

        let half = self.scratch.len();
        for (k, (slot, &w)) in spectrum.iter_mut().zip(&self.twiddles).enumerate() {
            let a = self.scratch[k % half];
            let b = self.scratch[(half - k) % half].conj();
            let even = a + b;
            let odd = (a - b) * w;
            // (even - i * odd) / 2
            *slot = Complex64::new(even.re + odd.im, even.im - odd.re).scale(0.5);
        }
    }

    /// Inverse transform, scaled by `1 / len`, so that it undoes
    /// [`RealFft::forward`].
    ///
    /// Imaginary parts of the zero-frequency and Nyquist bins are ignored,
    /// since no real signal has any.
    ///
    /// # Panics
    /// Panics if `spectrum` isn't [`num_bins`](Self::num_bins) bins or `output`
    /// isn't [`len`](Self::len) samples long.
    pub fn inverse(&mut self, spectrum: &[Complex64], output: &mut [f32]) {
        assert_eq!(spectrum.len(), self.num_bins(), "FFT bin count mismatch");
        assert_eq!(output.len(), self.len, "FFT length mismatch");
        if self.len == 0 {
            return;
        }

        if self.twiddles.is_empty() {
            self.scratch[0] = Complex64::new(spectrum[0].re, 0.0);
            for (k, &bin) in spectrum.iter().enumerate().skip(1) {
                self.scratch[k] = bin;
                self.scratch[self.len - k] = bin.conj();
            }
            self.fft.inverse(&mut self.scratch);
            for (slot, x) in output.iter_mut().zip(&self.scratch) {
                *slot = x.re;
            }
            return;
        }

        let half = self.scratch.len();
        let bin = |k: usize| {
            if k == 0 || k == half {
                Complex64::new(spectrum[k].re, 0.0)
            } else {
                spectrum[k]
            }
        };
        for (k, (slot, w)) in self.scratch.iter_mut().zip(&self.twiddles).enumerate() {
            let a = bin(k);
            let b = bin(half - k).conj();
            let even = a + b;
            let odd = (a - b) * w.conj();
            // (even + i * odd) / 2
            *slot = Complex64::new(even.re - odd.im, even.im + odd.re).scale(0.5);
        }
        self.fft.inverse(&mut self.scratch);
        for (pair, x) in output.as_chunks_mut::<2>().0.iter_mut().zip(&self.scratch) {
            *pair = [x.re, x.im];
        }
    }
}

/// Forward FFT of any length, `O(n log n)`. See [`Fft`] for repeated use.
pub fn fft(input: &[Complex64]) -> Vec<Complex64> {
    let mut output = input.to_vec();
    Fft::new(input.len()).forward(&mut output);
    output
}

/// Inverse FFT. See [`Fft`] for repeated use.
pub fn ifft(input: &[Complex64]) -> Vec<Complex64> {
    let mut output = input.to_vec();
    Fft::new(input.len()).inverse(&mut output);
    output
}

/// Real-input FFT: returns only the first `n/2 + 1` bins (the rest are the
/// conjugate mirror of these, per the symmetry of a real-valued signal's
/// spectrum). See [`RealFft`] for repeated use.
pub fn rfft(input: &[f32]) -> Vec<Complex64> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut fft = RealFft::new(input.len());
    let mut spectrum = vec![Complex64::default(); fft.num_bins()];
    fft.forward(input, &mut spectrum);
    spectrum
}

/// Inverse of [`rfft`]: takes the first `output_len/2 + 1` bins of a
/// conjugate-symmetric spectrum (missing ones count as zero, additional ones
/// are ignored). See [`RealFft`] for repeated use.
pub fn irfft(spectrum: &[Complex64], output_len: usize) -> Vec<f32> {
    let mut fft = RealFft::new(output_len);
    let mut half = spectrum.to_vec();
    half.resize(fft.num_bins(), Complex64::default());
    let mut output = vec![0.0; output_len];
    fft.inverse(&half, &mut output);
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq_complex(a: &[Complex64], b: &[Complex64], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(
                (x.re - y.re).abs() < tol,
                "re mismatch: {} vs {}",
                x.re,
                y.re
            );
            assert!(
                (x.im - y.im).abs() < tol,
                "im mismatch: {} vs {}",
                x.im,
                y.im
            );
        }
    }

    #[test]
    fn fft_matches_dft_power_of_two() {
        let input: Vec<f32> = (0..16).map(|i| (i as f32 * 0.7).sin()).collect();
        let expected = dft(&input);
        let complex_input: Vec<Complex64> = input.iter().map(|&x| Complex64::new(x, 0.0)).collect();
        let actual = fft(&complex_input);
        approx_eq_complex(&expected, &actual, 1e-4);
    }

    #[test]
    fn fft_matches_dft_arbitrary_length() {
        // 13 is prime, forcing the Bluestein path.
        let input: Vec<f32> = (0..13).map(|i| (i as f32 * 1.3).cos()).collect();
        let expected = dft(&input);
        let complex_input: Vec<Complex64> = input.iter().map(|&x| Complex64::new(x, 0.0)).collect();
        let actual = fft(&complex_input);
        approx_eq_complex(&expected, &actual, 1e-4);
    }

    #[test]
    fn ifft_of_fft_is_identity() {
        let input: Vec<Complex64> = (0..37)
            .map(|i| Complex64::new((i as f32).sin(), (i as f32 * 0.5).cos()))
            .collect();
        let roundtrip = ifft(&fft(&input));
        approx_eq_complex(&input, &roundtrip, 1e-4);
    }

    #[test]
    fn irfft_of_rfft_is_identity() {
        let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.3).sin() * 0.5).collect();
        let spectrum = rfft(&input);
        let roundtrip = irfft(&spectrum, input.len());
        for (a, b) in input.iter().zip(roundtrip.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn all_transforms_match_dft_at_every_length() {
        for n in 1..=70 {
            let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7 + 0.2).sin()).collect();
            let expected = dft(&input);
            let complex: Vec<Complex64> = input.iter().map(|&x| Complex64::new(x, 0.0)).collect();
            approx_eq_complex(&fft(&complex), &expected, 1e-4);
            let spectrum = rfft(&input);
            approx_eq_complex(&spectrum, &expected[..n / 2 + 1], 1e-4);
            for (a, b) in irfft(&spectrum, n).iter().zip(&input) {
                assert!((a - b).abs() < 1e-5, "length {n}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn empty_input_is_empty_output() {
        assert!(fft(&[]).is_empty() && ifft(&[]).is_empty() && rfft(&[]).is_empty());
        assert!(irfft(&[], 0).is_empty());
    }

    #[test]
    fn long_transforms_stay_accurate() {
        // A tone centered on a bin must not leak into any other.
        let n = 65_536;
        let tone: Vec<Complex64> = (0..n)
            .map(|i| twiddle(2 * (1_000 * i % n), n).conj())
            .collect();
        let spectrum = fft(&tone);
        assert!((spectrum[1_000].re / n as f32 - 1.0).abs() < 1e-5);
        for (k, bin) in spectrum.iter().enumerate() {
            assert!(k == 1_000 || bin.norm() / (n as f32) < 1e-6, "bin {k}");
        }
    }

    #[test]
    fn plans_can_be_reused() {
        let mut fft = Fft::new(12);
        let input: Vec<Complex64> = (0..12).map(|i| Complex64::new(i as f32, 1.0)).collect();
        for _ in 0..3 {
            let mut data = input.clone();
            fft.forward(&mut data);
            fft.inverse(&mut data);
            approx_eq_complex(&data, &input, 1e-5);
        }
    }
}
