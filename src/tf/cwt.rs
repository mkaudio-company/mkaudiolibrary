//! Continuous Wavelet Transform (complex Morlet wavelet).

use std::f32::consts::PI;

use super::complex::Complex64;
use super::correlate_at;
use super::fft::Fft;

/// Kernels longer than this are applied by FFT rather than directly.
const MAX_DIRECT_KERNEL: usize = 512;

/// CWT with a complex Morlet wavelet.
///
/// For each scale, correlates the signal against a Gaussian-windowed
/// complex exponential kernel, treating samples beyond the signal's edges as
/// zero. Short kernels (small scales) use SIMD-accelerated dot products, see
/// [`crate::simd::dot`]; long ones use FFT convolution, so that the cost per
/// scale stays `O(n log n)` however wide the wavelet gets.
///
/// # Arguments
/// * `signal` - input samples
/// * `scales` - wavelet scales to evaluate (larger scale = lower center frequency)
/// * `w0` - Morlet wavelet's center angular frequency parameter (6.0 is a common default)
/// * `sample_rate` - sample rate of `signal`, in Hz
///
/// # Returns
/// One row per scale, each the same length as `signal`.
pub fn cwt(signal: &[f32], scales: &[f32], w0: f32, sample_rate: f32) -> Vec<Vec<Complex64>> {
    let n = signal.len();
    if n == 0 {
        return vec![Vec::new(); scales.len()];
    }
    let mut convolver: Option<FftCorrelator> = None;

    scales
        .iter()
        .map(|&scale| {
            let scale = scale.max(1e-9);
            // Reaching further than the signal is long would only add zeros.
            let half_width = ((4.0 * scale * sample_rate).ceil() as usize).clamp(1, n);
            let kernel_len = 2 * half_width + 1;

            let norm = PI.powf(-0.25) / scale.sqrt();
            let kernel = (0..kernel_len).map(|index| {
                let t = (index as f32 - half_width as f32) / sample_rate / scale;
                Complex64::from_polar(norm * (-t * t / 2.0).exp(), w0 * t)
            });

            if kernel_len <= MAX_DIRECT_KERNEL {
                let (re, im): (Vec<f32>, Vec<f32>) = kernel.map(|c| (c.re, c.im)).unzip();
                return (0..n as isize)
                    .map(|center| correlate_at(signal, &re, &im, center - half_width as isize))
                    .collect();
            }

            let fft_len = (n + kernel_len - 1).next_power_of_two();
            let convolver = match &mut convolver {
                Some(convolver) if convolver.fft.len() == fft_len => convolver,
                other => other.insert(FftCorrelator::new(signal, fft_len)),
            };
            convolver.correlate(kernel, half_width, n)
        })
        .collect()
}

/// Correlates one signal with many kernels, transforming the signal only once.
struct FftCorrelator {
    fft: Fft,
    signal_spectrum: Vec<Complex64>,
}

impl FftCorrelator {
    fn new(signal: &[f32], fft_len: usize) -> Self {
        let mut fft = Fft::new(fft_len);
        let mut signal_spectrum = vec![Complex64::default(); fft_len];
        for (slot, &x) in signal_spectrum.iter_mut().zip(signal) {
            *slot = Complex64::new(x, 0.0);
        }
        fft.forward(&mut signal_spectrum);
        Self {
            fft,
            signal_spectrum,
        }
    }

    /// Correlate with a kernel centered on each of the first `n` samples.
    fn correlate(
        &mut self,
        kernel: impl ExactSizeIterator<Item = Complex64>,
        half_width: usize,
        n: usize,
    ) -> Vec<Complex64> {
        // Correlation is convolution with the time-reversed kernel.
        let mut data = vec![Complex64::default(); self.fft.len()];
        let last = kernel.len() - 1;
        for (index, value) in kernel.enumerate() {
            data[last - index] = value;
        }
        self.fft.forward(&mut data);
        for (x, &s) in data.iter_mut().zip(&self.signal_spectrum) {
            *x = *x * s;
        }
        self.fft.inverse(&mut data);
        data[half_width..half_width + n].to_vec()
    }
}

/// Convenience: geometrically-spaced scales covering `[min_freq, max_freq]`
/// (converted via the Morlet wavelet's approximate center-frequency
/// relationship `f_c = w0 / (2*pi*scale)`), `voices_per_octave` scales per
/// octave - the usual way to lay out a CWT's scale axis for visualization.
pub fn log_scales(min_freq: f32, max_freq: f32, voices_per_octave: usize, w0: f32) -> Vec<f32> {
    if min_freq <= 0.0 || max_freq <= min_freq || voices_per_octave == 0 {
        return Vec::new();
    }

    let octaves = (max_freq / min_freq).log2();
    let num_scales = (octaves * voices_per_octave as f32).ceil() as usize;

    (0..=num_scales)
        .map(|i| {
            let freq = min_freq * 2f32.powf(i as f32 / voices_per_octave as f32);
            w0 / (2.0 * PI * freq)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cwt_output_shape_matches_scales_and_signal_length() {
        let signal: Vec<f32> = (0..512).map(|i| (i as f32 * 0.1).sin()).collect();
        let scales = [0.01, 0.02, 0.04];
        let result = cwt(&signal, &scales, 6.0, 8000.0);
        assert_eq!(result.len(), scales.len());
        for row in &result {
            assert_eq!(row.len(), signal.len());
        }
    }

    #[test]
    fn cwt_responds_more_strongly_at_matching_scale() {
        // A pure tone should produce larger-magnitude coefficients at the
        // scale whose Morlet center frequency matches the tone than at a
        // scale an octave away.
        let sample_rate = 8000.0;
        let tone_freq = 200.0;
        let signal: Vec<f32> = (0..4000)
            .map(|i| (2.0 * PI * tone_freq * i as f32 / sample_rate).sin())
            .collect();

        let w0 = 6.0;
        let matching_scale = w0 / (2.0 * PI * tone_freq);
        let off_scale = w0 / (2.0 * PI * (tone_freq * 4.0));

        let result = cwt(&signal, &[matching_scale, off_scale], w0, sample_rate);
        let mid = signal.len() / 2;
        let matching_energy = result[0][mid].norm();
        let off_energy = result[1][mid].norm();

        assert!(
            matching_energy > off_energy,
            "matching-scale energy {} should exceed off-scale energy {}",
            matching_energy,
            off_energy
        );
    }

    #[test]
    fn long_kernels_match_the_definition() {
        let signal: Vec<f32> = (0..700).map(|i| (i as f32 * 0.05).sin() + 0.2).collect();
        let (w0, sample_rate) = (6.0, 1_000.0);
        // Kernels of 401, 801 and 8001 samples, the last clipped to the signal.
        for scale in [0.05, 0.1, 1.0] {
            let result = &cwt(&signal, &[scale], w0, sample_rate)[0];
            for center in [0, 1, 350, 698, 699] {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (i, &x) in signal.iter().enumerate() {
                    let t = (i as f64 - center as f64) / sample_rate as f64 / scale as f64;
                    if t.abs() <= 4.0 {
                        let envelope = std::f64::consts::PI.powf(-0.25) / (scale as f64).sqrt()
                            * (-t * t / 2.0).exp();
                        re += x as f64 * envelope * (w0 as f64 * t).cos();
                        im += x as f64 * envelope * (w0 as f64 * t).sin();
                    }
                }
                let actual = result[center];
                assert!(
                    (actual.re as f64 - re).abs() < 0.02,
                    "{} vs {re}",
                    actual.re
                );
                assert!(
                    (actual.im as f64 - im).abs() < 0.02,
                    "{} vs {im}",
                    actual.im
                );
            }
        }
    }
}
