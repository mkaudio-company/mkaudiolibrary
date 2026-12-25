use no_denormals::*;

/// Feedback delay line with wet/dry mix.
///
/// A simple delay effect using a power-of-two ring buffer for the delay
/// line (so the read/write cursors wrap with a cheap bitmask rather than a
/// modulo). Supports feedback for echo/repeat effects and wet/dry mixing.
///
/// # Parameters
/// - `time` - Delay time in milliseconds
/// - `feedback` - Amount of delayed signal fed back (0.0 to 1.0)
/// - `mix` - Wet/dry balance (0.0 = dry only, 1.0 = wet only)
///
/// This processor owns its delay line and scratch buffer outright (no
/// internal locking) - use `&mut Delay` per audio-processing thread rather
/// than sharing one instance across threads.
///
/// # Note
/// The delay is rounded to whole samples and is at least one sample long.
/// Feedback values >= 1.0 will cause infinite buildup; use values < 1.0 for
/// stable operation.
pub struct Delay {
    time: f32,
    sample_rate: f32,
    /// Feedback amount (0.0 to 1.0, values >= 1.0 cause buildup).
    pub feedback: f32,
    /// Wet/dry mix (0.0 = fully dry, 1.0 = fully wet).
    pub mix: f32,
    ring: Vec<f32>,
    delay_samples: usize,
    write: usize,
    // Pre-allocated wet-signal scratch space, reused across calls to
    // `run()` so the audio thread never allocates once warmed up.
    scratch: Vec<f32>,
}
impl Delay {
    /// Create a new delay with the specified time and sample rate.
    ///
    /// # Arguments
    /// * `time` - Delay time in milliseconds
    /// * `sample_rate` - Audio sample rate in Hz
    pub fn new(time: f32, sample_rate: f32) -> Self {
        let delay_samples = Self::samples_for(time, sample_rate);
        Self {
            time,
            sample_rate,
            feedback: 0.5,
            mix: 0.5,
            ring: vec![0.0; delay_samples.next_power_of_two()],
            delay_samples,
            write: 0,
            scratch: Vec::new(),
        }
    }

    fn samples_for(time: f32, sample_rate: f32) -> usize {
        ((time * 0.001 * sample_rate).round() as usize).max(1)
    }

    /// Apply a changed delay time or sample rate. Reallocates (and clears) the
    /// delay line only if it has to grow.
    fn update_length(&mut self) {
        self.delay_samples = Self::samples_for(self.time, self.sample_rate);
        if self.delay_samples > self.ring.len() {
            self.ring = vec![0.0; self.delay_samples.next_power_of_two()];
            self.write = 0;
        }
    }

    /// Get the current delay time in ms.
    pub fn get_time(&self) -> f32 {
        self.time
    }

    /// Set the delay time in ms.
    ///
    /// Allocates if the new time doesn't fit the current delay line.
    pub fn set_time(&mut self, time: f32) {
        self.time = time;
        self.update_length();
    }

    /// Set the sample rate and update buffer size accordingly.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate;
        self.update_length();
    }

    /// Pre-allocate the internal wet-signal scratch buffer for a given block
    /// size, avoiding any allocation the first time `run()` is called with
    /// that size. Call this from `prepare_to_play` when wrapping this in a
    /// `Processor`.
    pub fn set_block_size(&mut self, block_size: usize) {
        if self.scratch.len() < block_size {
            self.scratch.resize(block_size, 0.0);
        }
    }

    /// Clear the delay line, silencing any remaining echoes.
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write = 0;
    }

    #[inline]
    fn step(&mut self, input: f32) -> f32 {
        // The ring length is a power of two, so wrapping is a bitmask.
        let mask = self.ring.len() - 1;
        let delayed = self.ring[self.write.wrapping_sub(self.delay_samples) & mask];
        self.ring[self.write] = input + delayed * self.feedback;
        self.write = (self.write + 1) & mask;
        delayed
    }

    /// Process a single sample.
    #[inline]
    pub fn process(&mut self, input: f32) -> f32 {
        let delayed = self.step(input);
        input * (1.0 - self.mix) + delayed * self.mix
    }

    /// Process a buffer of samples.
    ///
    /// Advances the (inherently sequential) delay line first into a scratch
    /// wet-signal buffer, then computes the wet/dry mix for the whole block
    /// in one vectorized pass (SIMD-accelerated with the `simd` feature).
    pub fn run(&mut self, input: &[f32], output: &mut [f32]) {
        let len = input.len().min(output.len());
        self.set_block_size(len);

        unsafe {
            no_denormals(|| {
                // Not a needless_range_loop: `self.step()` needs `&mut self`
                // as a whole, so `self.scratch` can't be iterated mutably
                // (via iter_mut/zip) at the same time.
                #[allow(clippy::needless_range_loop)]
                for index in 0..len {
                    self.scratch[index] = self.step(input[index]);
                }

                crate::simd::mix_scalar(
                    &mut output[..len],
                    &input[..len],
                    &self.scratch[..len],
                    self.mix,
                );
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_position(delay: &mut Delay, len: usize) -> Option<usize> {
        let mut input = vec![0.0; len];
        input[0] = 1.0;
        let mut output = vec![0.0; len];
        delay.run(&input, &mut output);
        output.iter().position(|&sample| sample != 0.0)
    }

    #[test]
    fn echo_arrives_after_the_requested_time() {
        for (time, expected) in [(500.0, 22_050), (10.0, 441), (0.0, 1)] {
            let mut delay = Delay::new(time, 44_100.0);
            delay.mix = 1.0;
            assert_eq!(echo_position(&mut delay, 30_000), Some(expected));
        }
    }

    #[test]
    fn set_time_moves_the_echo() {
        let mut delay = Delay::new(10.0, 44_100.0);
        delay.mix = 1.0;
        for time in [5.0, 20.0] {
            delay.set_time(time);
            delay.reset();
            let expected = (time * 44.1).round() as usize;
            assert_eq!(echo_position(&mut delay, 2_000), Some(expected));
        }
    }

    #[test]
    fn echoes_decay_by_the_feedback() {
        let mut delay = Delay::new(1.0, 4_000.0);
        delay.mix = 1.0;
        let output: Vec<f32> = (0..13)
            .map(|i| delay.process(if i == 0 { 1.0 } else { 0.0 }))
            .collect();
        assert_eq!((output[4], output[8], output[12]), (1.0, 0.5, 0.25));
    }
}
