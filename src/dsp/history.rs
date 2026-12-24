//! Sample history shared by the FIR-based processors.

/// The most recent `len` samples, always readable as one contiguous slice.
///
/// Every sample is written twice, `len` apart, so a full window ending at the
/// newest sample exists at any time. That makes `push` constant-time, where a
/// plain sliding window has to move all of its samples.
pub(crate) struct History {
    samples: Box<[f32]>,
    // Index of the oldest sample, which the next push overwrites.
    position: usize,
}

impl History {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            samples: vec![0.0; len * 2].into_boxed_slice(),
            position: 0,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, value: f32) {
        let len = self.samples.len() / 2;
        if len == 0 {
            return;
        }
        self.samples[self.position] = value;
        self.samples[self.position + len] = value;
        self.position += 1;
        if self.position == len {
            self.position = 0;
        }
    }

    /// The stored samples, oldest first.
    #[inline]
    pub(crate) fn window(&self) -> &[f32] {
        let len = self.samples.len() / 2;
        &self.samples[self.position..self.position + len]
    }

    pub(crate) fn reset(&mut self) {
        self.samples.fill(0.0);
        self.position = 0;
    }
}
