use no_denormals::*;

use super::history::History;

/// FIR convolution processor with impulse response.
///
/// Performs discrete convolution of input signal with a kernel (impulse response).
/// Remembers the most recent `kernel.len()` input samples so convolution is
/// seamless across `process`/`run` calls (no reset at buffer boundaries).
///
/// This processor owns its history buffer outright (no internal locking) -
/// use `&mut Convolution` per audio-processing thread rather than sharing
/// one instance across threads.
pub struct Convolution {
    history: History,
    // Time-reversed, so it lines up with the oldest-first history.
    kernel: Box<[f32]>,
}
impl Convolution {
    /// Create a new convolution processor with the given impulse response.
    ///
    /// The output is silent if `kernel` is empty.
    pub fn new(kernel: &[f32]) -> Self {
        Self {
            history: History::new(kernel.len()),
            kernel: kernel.iter().rev().copied().collect(),
        }
    }

    /// Get the length of the impulse response.
    pub fn kernel_len(&self) -> usize {
        self.kernel.len()
    }

    /// Reset internal filter state (clears any stored history).
    pub fn reset(&mut self) {
        self.history.reset();
    }

    /// Process a single sample through convolution.
    #[inline]
    pub fn process(&mut self, input: f32) -> f32 {
        self.history.push(input);
        crate::simd::dot(self.history.window(), &self.kernel)
    }

    /// Convolve input buffer with impulse response, writing to output.
    pub fn run(&mut self, input: &[f32], output: &mut [f32]) {
        unsafe {
            no_denormals(|| {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = self.process(input);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impulse_reproduces_the_kernel_in_order() {
        let kernel = [1.0, 0.5, 0.25];
        let mut conv = Convolution::new(&kernel);
        let mut output = [0.0; 5];
        conv.run(&[1.0, 0.0, 0.0, 0.0, 0.0], &mut output);
        assert_eq!(output, [1.0, 0.5, 0.25, 0.0, 0.0]);
    }

    #[test]
    fn matches_direct_convolution_across_blocks() {
        let kernel: Vec<f32> = (0..37).map(|i| (i as f32 * 0.7).sin()).collect();
        let input: Vec<f32> = (0..200).map(|i| (i as f32 * 0.31).cos()).collect();
        let mut conv = Convolution::new(&kernel);
        let mut output = vec![0.0; input.len()];
        for (input, output) in input.chunks(23).zip(output.chunks_mut(23)) {
            conv.run(input, output);
        }
        for (n, &actual) in output.iter().enumerate() {
            let expected: f32 = (0..=n.min(kernel.len() - 1))
                .map(|k| kernel[k] * input[n - k])
                .sum();
            assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
        }
    }

    #[test]
    fn reset_forgets_the_input() {
        let mut conv = Convolution::new(&[1.0, 1.0, 1.0]);
        conv.process(1.0);
        conv.reset();
        assert_eq!(conv.process(0.0), 0.0);
    }

    #[test]
    fn empty_kernel_is_silent() {
        assert_eq!(Convolution::new(&[]).process(1.0), 0.0);
    }
}
