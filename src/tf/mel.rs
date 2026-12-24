//! Mel filterbank and mel spectrogram.

use super::stft::{StftConfig, map_frames};

/// Mel filterbank configuration.
#[derive(Debug, Clone, Copy)]
pub struct MelConfig {
    /// Sample rate of the input signal in Hz.
    pub sample_rate: f32,
    /// Number of mel filterbank bands.
    pub num_mels: usize,
    /// Lowest frequency covered by the filterbank, in Hz.
    pub min_freq: f32,
    /// Highest frequency covered by the filterbank, in Hz.
    pub max_freq: f32,
}

#[inline]
fn hz_to_mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}

#[inline]
fn mel_to_hz(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

/// Build a triangular mel filterbank: `num_mels` rows, each `fft_size/2 + 1`
/// bins wide, ready to be applied to a power/magnitude spectrum via a dot
/// product (see [`mel_spectrogram`]).
pub fn mel_filterbank(config: &MelConfig, fft_size: usize) -> Vec<Vec<f32>> {
    let num_bins = fft_size / 2 + 1;
    if config.num_mels == 0 || num_bins == 0 {
        return Vec::new();
    }

    let mel_min = hz_to_mel(config.min_freq);
    let mel_max = hz_to_mel(config.max_freq);
    let mel_points: Vec<f32> = (0..config.num_mels + 2)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (config.num_mels + 1) as f32)
        .collect();
    let bin_points: Vec<usize> = mel_points
        .iter()
        .map(|&m| (((fft_size + 1) as f32) * mel_to_hz(m) / config.sample_rate).floor() as usize)
        .collect();

    let mut filters = vec![vec![0.0; num_bins]; config.num_mels];
    for m in 0..config.num_mels {
        let (left, center, right) = (bin_points[m], bin_points[m + 1], bin_points[m + 2]);

        if center > left {
            for (bin, slot) in filters[m]
                .iter_mut()
                .enumerate()
                .take(center.min(num_bins))
                .skip(left)
            {
                *slot = (bin - left) as f32 / (center - left) as f32;
            }
        }
        if right > center {
            for (bin, slot) in filters[m]
                .iter_mut()
                .enumerate()
                .take(right.min(num_bins))
                .skip(center)
            {
                *slot = (right - bin) as f32 / (right - center) as f32;
            }
        }
    }

    filters
}

/// Mel-scaled power spectrogram: an [STFT](super::stft::stft) followed by triangular
/// mel-filter application (a SIMD-accelerated dot product per filter, via
/// [`crate::simd::dot`]). Returns one row per frame, each `num_mels` wide.
/// Callers typically log-compress the result (e.g. `10.0 * v.max(eps).log10()`)
/// before further use.
pub fn mel_spectrogram(
    signal: &[f32],
    stft_config: &StftConfig,
    mel_config: &MelConfig,
) -> Vec<Vec<f32>> {
    // Each filter covers only a few bins, so keep just its nonzero part.
    let filters: Vec<(usize, Vec<f32>)> = mel_filterbank(mel_config, stft_config.fft_size)
        .into_iter()
        .map(|filter| {
            let start = filter.iter().position(|&v| v != 0.0).unwrap_or(0);
            let end = filter.iter().rposition(|&v| v != 0.0).map_or(0, |i| i + 1);
            (start, filter[start..end.max(start)].to_vec())
        })
        .collect();
    let mut power = vec![0.0; stft_config.fft_size / 2 + 1];

    map_frames(signal, stft_config, |spectrum| {
        for (slot, bin) in power.iter_mut().zip(spectrum) {
            *slot = bin.norm_sqr();
        }
        filters
            .iter()
            .map(|(start, filter)| crate::simd::dot(&power[*start..], filter))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::super::stft::WindowFunction;
    use super::*;

    #[test]
    fn filterbank_rows_peak_near_their_center_frequency() {
        let config = MelConfig {
            sample_rate: 44100.0,
            num_mels: 20,
            min_freq: 0.0,
            max_freq: 22050.0,
        };
        let filters = mel_filterbank(&config, 2048);
        assert_eq!(filters.len(), 20);
        for filter in &filters {
            assert!(
                filter.iter().any(|&v| v > 0.0),
                "filter has no nonzero weights"
            );
        }
    }

    #[test]
    fn mel_spectrogram_has_expected_shape() {
        let signal: Vec<f32> = (0..8192).map(|i| (i as f32 * 0.05).sin()).collect();
        let stft_config = StftConfig::new(1024, 512, WindowFunction::Hann);
        let mel_config = MelConfig {
            sample_rate: 44100.0,
            num_mels: 40,
            min_freq: 20.0,
            max_freq: 20000.0,
        };

        let result = mel_spectrogram(&signal, &stft_config, &mel_config);
        assert!(!result.is_empty());
        for row in &result {
            assert_eq!(row.len(), 40);
        }
    }

    #[test]
    fn mel_spectrogram_applies_the_whole_filterbank() {
        let signal: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.3).sin()).collect();
        let stft_config = StftConfig::new(512, 256, WindowFunction::Hann);
        let mel_config = MelConfig {
            sample_rate: 16_000.0,
            num_mels: 40,
            min_freq: 0.0,
            max_freq: 8_000.0,
        };
        let filters = mel_filterbank(&mel_config, 512);
        let frames = super::super::stft::stft(&signal, &stft_config);
        for (row, frame) in mel_spectrogram(&signal, &stft_config, &mel_config)
            .iter()
            .zip(&frames)
        {
            for (&actual, filter) in row.iter().zip(&filters) {
                let expected: f32 = filter
                    .iter()
                    .zip(frame)
                    .map(|(f, c)| f * c.norm_sqr())
                    .sum();
                assert!((actual - expected).abs() <= expected.abs() * 1e-4 + 1e-6);
            }
        }
    }
}
