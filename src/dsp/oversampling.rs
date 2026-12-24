//! Polyphase FIR oversampling for reducing aliasing around nonlinear
//! processing (saturation, clipping, etc).
//!
//! Equivalent to zero-stuffing, lowpass filtering, and decimating, but
//! without computing the products with stuffed zeros or the filter outputs
//! that decimation throws away. Built on [`super::fir`]'s filter design and
//! [`crate::simd::dot`].

use no_denormals::*;

use super::history::History;
use crate::dsp::fir::design_lowpass;

/// Length of each interpolation filter, in samples at the original rate. Also
/// the total latency, since both filters delay by half of this.
const FILTER_SPAN: usize = 48;

/// Upsample -> process -> downsample wrapper around any per-sample closure.
///
/// Reduces aliasing from nonlinear processing (e.g. [`super::Saturation`])
/// by running the nonlinearity at a higher internal sample rate, where
/// harmonics generated above the original Nyquist frequency stay below the
/// oversampled one instead of folding back into the audible range, then
/// filtering and decimating back down.
///
/// Both filters are linear-phase and flat up to about 78% of the Nyquist
/// frequency (17 kHz at 44.1 kHz). The output is late by
/// [`latency`](Self::latency) samples.
///
/// # Example
///
/// ```ignore
/// use mkaudiolibrary::dsp::{Oversampler, Saturation};
///
/// let mut os = Oversampler::new(4, 44100.0);
/// let sat = Saturation::new(10.0, 10.0, 1.0, 1.0, 0.0, false);
/// let wet = os.process(1.0, |x| sat.process(x));
/// ```
pub struct Oversampler {
    factor: usize,
    taps: usize,
    up_history: History,
    // One time-reversed subfilter of `FILTER_SPAN + 1` taps per phase.
    up_phases: Vec<f32>,
    down_history: History,
    // Symmetric, so it needs no reversing.
    down_coeffs: Vec<f32>,
}

impl Oversampler {
    /// Create an oversampler for the given integer factor (e.g. 2, 4, 8)
    /// at the given (pre-oversampling) sample rate.
    ///
    /// # Panics
    /// Panics if `factor` is zero.
    pub fn new(factor: usize, sample_rate: f32) -> Self {
        assert!(factor >= 1, "oversampling factor must be >= 1");

        let taps = if factor == 1 {
            1
        } else {
            FILTER_SPAN * factor + 1
        };
        // Just below the original Nyquist frequency, leaving room for rolloff.
        let cutoff = sample_rate * 0.5 * 0.9;
        let coeffs = design_lowpass(taps, sample_rate * factor as f32, cutoff);

        let up_phases = (0..factor)
            .flat_map(|phase| (0..=FILTER_SPAN).rev().map(move |k| k * factor + phase))
            // Interpolating spreads each input over `factor` outputs.
            .map(|index| coeffs.get(index).map_or(0.0, |c| c * factor as f32))
            .collect();

        Self {
            factor,
            taps,
            up_history: History::new(FILTER_SPAN + 1),
            up_phases,
            down_history: History::new(taps),
            down_coeffs: coeffs,
        }
    }

    /// The oversampling factor.
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Delay of the output against the input, in samples at the original rate.
    ///
    /// Report this to the host (or delay the dry signal by it) when mixing
    /// oversampled and unprocessed audio.
    pub fn latency(&self) -> usize {
        if self.factor == 1 { 0 } else { FILTER_SPAN }
    }

    /// Process a single input sample: upsample by `factor`, run `f` at the
    /// oversampled rate, downsample back to the original rate.
    #[inline]
    pub fn process<F: FnMut(f32) -> f32>(&mut self, input: f32, mut f: F) -> f32 {
        if self.factor == 1 {
            return f(input);
        }

        self.up_history.push(input);
        let mut output = 0.0;
        for (index, phase) in self
            .up_phases
            .as_chunks::<{ FILTER_SPAN + 1 }>()
            .0
            .iter()
            .enumerate()
        {
            let up = crate::simd::dot(self.up_history.window(), phase);
            self.down_history.push(f(up));
            // Only one in `factor` filter outputs survives decimation. Taking
            // the first one makes the latency a whole number of samples.
            if index == 0 {
                output = crate::simd::dot(self.down_history.window(), &self.down_coeffs);
            }
        }
        output
    }

    /// Process a buffer through the given per-sample nonlinearity at the
    /// oversampled rate.
    pub fn run<F: FnMut(f32) -> f32>(&mut self, input: &[f32], output: &mut [f32], mut f: F) {
        unsafe {
            no_denormals(|| {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = self.process(input, &mut f);
                }
            });
        }
    }

    /// Reset internal filter state.
    pub fn reset(&mut self) {
        self.up_history.reset();
        self.down_history.reset();
    }

    /// Number of taps used by the upsample/downsample lowpass filters.
    pub fn taps(&self) -> usize {
        self.taps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bypass_factor_one() {
        let mut os = Oversampler::new(1, 44100.0);
        for i in 0..64 {
            let x = (i as f32) * 0.01;
            assert_eq!(os.process(x, |v| v * 2.0), x * 2.0);
        }
    }

    #[test]
    fn test_oversampling_no_nan() {
        let mut os = Oversampler::new(4, 44100.0);
        for i in 0..1000 {
            let x = (i as f32 * 0.05).sin();
            let y = os.process(x, |v| v.tanh());
            assert!(y.is_finite(), "oversampled output not finite at {i}");
        }
    }

    #[test]
    fn test_oversampling_dc_passthrough() {
        let mut os = Oversampler::new(4, 44100.0);
        let mut last = 0.0;
        for _ in 0..500 {
            last = os.process(1.0, |v| v);
        }
        assert!(
            (last - 1.0).abs() < 0.001,
            "DC should pass through oversampling near-unity, got {last}"
        );
    }

    #[test]
    fn passthrough_only_delays_the_audible_band() {
        for factor in [2, 3, 4, 8] {
            for freq in [100.0, 1_000.0, 5_000.0, 10_000.0, 16_000.0] {
                let mut os = Oversampler::new(factor, 44_100.0);
                let input: Vec<f32> = (0..1_000)
                    .map(|i| (std::f32::consts::TAU * freq * i as f32 / 44_100.0).sin())
                    .collect();
                let mut output = vec![0.0; input.len()];
                os.run(&input, &mut output, |x| x);
                for i in 200..input.len() {
                    let expected = input[i - os.latency()];
                    assert!(
                        (output[i] - expected).abs() < 0.01,
                        "x{factor}, {freq} Hz: {} vs {expected}",
                        output[i]
                    );
                }
            }
        }
    }

    #[test]
    fn suppresses_aliases_of_a_nonlinearity() {
        // Squaring 15 kHz makes 30 kHz, which aliases to 14.1 kHz.
        let alias_level = |factor| {
            let mut os = Oversampler::new(factor, 44_100.0);
            let (mut re, mut im) = (0.0, 0.0);
            for i in 0..44_300 {
                let time = i as f64 / 44_100.0;
                let x = (std::f64::consts::TAU * 15_000.0 * time).sin() as f32;
                let y = os.process(x, |x| x * x) as f64;
                if i >= 200 {
                    let phase = std::f64::consts::TAU * 14_100.0 * time;
                    re += y * phase.cos();
                    im += y * phase.sin();
                }
            }
            2.0 * f64::hypot(re, im) / 44_100.0
        };
        assert!(alias_level(1) > 0.4);
        assert!(alias_level(2) < 0.001, "{}", alias_level(2));
    }
}
