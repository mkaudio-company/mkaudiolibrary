//! Channel plumbing shared by the VST3 and AU backends: presents an
//! [`AudioIO`] view to a plugin as per-channel sample pointers of the width it
//! accepts.

use std::ffi::c_void;

use crate::processor::AudioIO;

/// Sample formats a plugin may process. 32-bit float is preferred, since it is
/// this library's native sample type and needs no conversion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SampleWidth {
    F32,
    F64,
}

/// Hands a plugin channel pointers for one chunk of audio at a time.
///
/// The caller's own memory is used directly where possible. Scratch memory
/// stands in for channels that the caller didn't supply, that are shorter than
/// the block, or that need conversion to 64-bit float. It is all allocated
/// up front, so nothing allocates while processing.
pub(super) struct ChannelBridge {
    width: SampleWidth,
    block_size: usize,
    // Holds samples of either width.
    input_scratch: Vec<Vec<f64>>,
    output_scratch: Vec<Vec<f64>>,
    inputs: Vec<*mut c_void>,
    outputs: Vec<*mut c_void>,
}

impl ChannelBridge {
    /// Create a bridge to a plugin with the given main bus sizes.
    pub(super) fn new(
        width: SampleWidth,
        num_inputs: usize,
        num_outputs: usize,
        block_size: usize,
    ) -> Self {
        Self {
            width,
            block_size,
            input_scratch: vec![vec![0.0; block_size]; num_inputs],
            output_scratch: vec![vec![0.0; block_size]; num_outputs],
            inputs: vec![std::ptr::null_mut(); num_inputs],
            outputs: vec![std::ptr::null_mut(); num_outputs],
        }
    }

    pub(super) fn width(&self) -> SampleWidth {
        self.width
    }

    /// Run `render(inputs, outputs, frames)` over all of `audio`, in chunks of
    /// at most the block size. Each pointer is valid for `frames` samples of
    /// the bridge's width during that call, and no longer.
    pub(super) fn process(
        &mut self,
        audio: &mut AudioIO<'_>,
        mut render: impl FnMut(&mut [*mut c_void], &mut [*mut c_void], usize),
    ) {
        let total = audio.output.iter().map(|c| c.len()).max().unwrap_or(0);
        if self.block_size == 0 {
            return;
        }
        let inputs = audio.input.unwrap_or(&[]);

        for start in (0..total).step_by(self.block_size) {
            let frames = self.block_size.min(total - start);

            for (index, (pointer, scratch)) in self
                .inputs
                .iter_mut()
                .zip(&mut self.input_scratch)
                .enumerate()
            {
                let samples = inputs
                    .get(index)
                    .and_then(|channel| channel.get(start..))
                    .unwrap_or(&[]);
                let samples = &samples[..samples.len().min(frames)];
                *pointer = match self.width {
                    SampleWidth::F32 if samples.len() == frames => samples.as_ptr() as *mut c_void,
                    SampleWidth::F32 => fill(as_f32(scratch), samples, frames),
                    SampleWidth::F64 => fill(scratch, samples, frames),
                };
            }

            for (index, (pointer, scratch)) in self
                .outputs
                .iter_mut()
                .zip(&mut self.output_scratch)
                .enumerate()
            {
                let direct = audio
                    .output
                    .get_mut(index)
                    .and_then(|channel| channel.get_mut(start..start + frames))
                    .filter(|_| self.width == SampleWidth::F32);
                *pointer = match direct {
                    Some(samples) => samples.as_mut_ptr() as *mut c_void,
                    None => {
                        scratch.fill(0.0);
                        scratch.as_mut_ptr() as *mut c_void
                    }
                };
            }

            render(&mut self.inputs, &mut self.outputs, frames);

            for (channel, scratch) in audio.output.iter_mut().zip(&mut self.output_scratch) {
                let Some(samples) = channel.get_mut(start..) else {
                    continue;
                };
                let count = samples.len().min(frames);
                match self.width {
                    // Written directly by the plugin.
                    SampleWidth::F32 if count == frames => {}
                    SampleWidth::F32 => samples.copy_from_slice(&as_f32(scratch)[..count]),
                    SampleWidth::F64 => {
                        for (sample, value) in samples.iter_mut().zip(&scratch[..count]) {
                            *sample = *value as f32;
                        }
                    }
                }
            }
        }
    }
}

/// Copy `samples` to the start of `scratch`, padded with silence to `frames`.
fn fill<T: From<f32>>(scratch: &mut [T], samples: &[f32], frames: usize) -> *mut c_void {
    let padded = samples.iter().copied().chain(std::iter::repeat(0.0));
    for (value, sample) in scratch[..frames].iter_mut().zip(padded) {
        *value = sample.into();
    }
    scratch.as_mut_ptr() as *mut c_void
}

fn as_f32(scratch: &mut [f64]) -> &mut [f32] {
    // Sound: `f32` has no invalid values, and a smaller size and alignment.
    unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr() as *mut f32, scratch.len() * 2) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Doubles every input channel, as a plugin of the given width would.
    fn double<T: Copy + std::ops::Add<Output = T>>(
        inputs: &mut [*mut c_void],
        outputs: &mut [*mut c_void],
        frames: usize,
    ) {
        for (input, output) in inputs.iter().zip(outputs) {
            for i in 0..frames {
                unsafe {
                    let sample = *(*input as *const T).add(i);
                    *(*output as *mut T).add(i) = sample + sample;
                }
            }
        }
    }

    #[test]
    fn processes_blocks_of_any_length_in_both_widths() {
        for width in [SampleWidth::F32, SampleWidth::F64] {
            let mut bridge = ChannelBridge::new(width, 2, 2, 4);
            let input: Vec<f32> = (0..10).map(|i| i as f32).collect();
            let expected: Vec<f32> = input.iter().map(|x| x * 2.0).collect();
            let (mut left, mut right) = (vec![9.0; 10], vec![9.0; 10]);
            // The right input is too short, so the rest of it is silent.
            let inputs = [&input[..], &input[..5]];
            let mut outputs = [&mut left[..], &mut right[..]];
            let mut audio = AudioIO::new(Some(&inputs), &mut outputs, None, None);
            bridge.process(&mut audio, |inputs, outputs, frames| match width {
                SampleWidth::F32 => double::<f32>(inputs, outputs, frames),
                SampleWidth::F64 => double::<f64>(inputs, outputs, frames),
            });
            assert_eq!(left, expected);
            assert_eq!(right[..5], expected[..5]);
            assert_eq!(right[5..], [0.0; 5]);
        }
    }

    #[test]
    fn stands_in_for_missing_channels() {
        let mut bridge = ChannelBridge::new(SampleWidth::F32, 2, 2, 8);
        let mut output = vec![0.0; 8];
        let mut outputs = [&mut output[..]];
        let mut audio = AudioIO::new(None, &mut outputs, None, None);
        let mut calls = 0;
        bridge.process(&mut audio, |inputs, outputs, frames| {
            assert_eq!((inputs.len(), outputs.len(), frames), (2, 2, 8));
            assert!(inputs.iter().chain(outputs.iter()).all(|p| !p.is_null()));
            double::<f32>(inputs, outputs, frames);
            calls += 1;
        });
        assert_eq!(calls, 1);
        assert_eq!(output, [0.0; 8]);
    }
}
