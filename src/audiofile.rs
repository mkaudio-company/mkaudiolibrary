//! Audio file loading and saving for WAV, BWF, and AIFF formats.
//!
//! This module provides functionality to read and write audio files in WAV, BWF
//! (Broadcast Wave Format), and AIFF formats. All audio data is stored internally
//! as normalized `f32` samples in the range -1.0 to 1.0.
//!
//! # Supported Formats
//!
//! - **WAV** - RIFF WAVE format: PCM, IEEE float, A-law and mu-law (reading),
//!   PCM and IEEE float (writing)
//! - **BWF** - Broadcast Wave Format (WAV with bext metadata chunk)
//! - **AIFF** - Audio Interchange File Format, including AIFC files holding
//!   uncompressed data (`NONE`, `twos`, `sowt`, `fl32`, `fl64`)
//!
//! # Supported Bit Depths
//!
//! Both reading and writing support:
//! - 8-bit (unsigned integer in WAV, signed integer in AIFF)
//! - 16-bit (signed integer)
//! - 24-bit (signed integer)
//! - 32-bit (signed integer, or IEEE float for WAV - see [`AudioFile::set_float`])
//!
//! 64-bit IEEE float files can be read, but not written.
//!
//! # Sample Representation
//!
//! Regardless of the source file's bit depth, samples are stored internally as
//! normalized `f32` values:
//! - Full scale positive: +1.0
//! - Full scale negative: -1.0
//! - Silence: 0.0
//!
//! When saving, samples are clamped to the -1.0 to 1.0 range before quantization
//! (IEEE float output is written as is).
//!
//! # Error Handling
//!
//! [`AudioFile::try_load`], [`AudioFile::try_load_bytes`] and [`AudioFile::try_save`]
//! report failures as an [`AudioFileError`]. The older `load`/`save` methods wrap
//! them and print the error to stderr instead.
//!
//! # Buffer Integration
//!
//! The `AudioFile` struct integrates with the `Buffer<T>` type for
//! DSP processing pipelines:
//!
//! ```ignore
//! use mkaudiolibrary::audiofile::{AudioFile, FileFormat};
//! use mkaudiolibrary::dsp::Compression;
//!
//! // Load audio file
//! let mut audio = AudioFile::default();
//! audio.load("input.wav");
//!
//! // Convert to buffers for processing
//! let mut buffers = audio.to_buffers();
//!
//! // Process with DSP (e.g., compression)
//! let mut compressor = Compression::new(audio.sample_rate() as f32);
//! // ... apply processing ...
//!
//! // Copy processed data back
//! let processed: Vec<&[f32]> = buffers.iter().map(|b| &**b).collect();
//! audio.from_buffers(&processed);
//!
//! // Save result
//! audio.save("output.wav", FileFormat::Wav);
//! ```
//!
//! # Example Usage
//!
//! ## Loading and Inspecting
//!
//! ```ignore
//! use mkaudiolibrary::audiofile::AudioFile;
//!
//! let mut audio = AudioFile::default();
//! audio.load("song.wav");
//!
//! println!("Channels: {}", audio.num_channel());
//! println!("Samples: {}", audio.num_sample());
//! println!("Sample rate: {} Hz", audio.sample_rate());
//! println!("Bit depth: {}", audio.bit_depth());
//! println!("Duration: {:.2} seconds", audio.length());
//! ```
//!
//! ## Creating and Saving
//!
//! ```ignore
//! use mkaudiolibrary::audiofile::{AudioFile, FileFormat};
//!
//! // Create stereo file with 44100 samples (1 second at 44.1kHz)
//! let mut audio = AudioFile::new(2, 44100);
//! audio.set_sample_rate(44100);
//! audio.set_bit_depth(16);
//!
//! // Generate a 440Hz sine wave on left channel
//! for i in 0..44100 {
//!     let t = i as f32 / 44100.0;
//!     let sample = (2.0 * std::f32::consts::PI * 440.0 * t).sin();
//!     audio.set_sample(0, i, sample);
//! }
//!
//! audio.save("sine.wav", FileFormat::Wav);
//! ```
//!
//! ## Direct Channel Access
//!
//! ```ignore
//! use mkaudiolibrary::audiofile::AudioFile;
//!
//! let mut audio = AudioFile::default();
//! audio.load("input.wav");
//!
//! // Read-only access to channel data
//! if let Some(left) = audio.channel(0) {
//!     let peak = left.iter().fold(0.0_f32, |max, &s| max.max(s.abs()));
//!     println!("Peak level: {:.4}", peak);
//! }
//!
//! // Mutable access for in-place processing
//! if let Some(left) = audio.channel_mut(0) {
//!     for sample in left.iter_mut() {
//!         *sample *= 0.5; // Apply -6dB gain
//!     }
//! }
//! ```
//!
//! # BWF (Broadcast Wave Format) Support
//!
//! BWF extends the standard WAV format with professional broadcast metadata:
//!
//! - **bext chunk** - Broadcast extension metadata (description, originator, date, time, timecode)
//! - **Markers** - Cue points with labels for edit points, regions, and sync references
//! - **Tempo** - Musical tempo information for DAW integration
//!
//! ```ignore
//! use mkaudiolibrary::audiofile::{AudioFile, FileFormat, Marker};
//!
//! let mut audio = AudioFile::default();
//! audio.load("broadcast.wav");
//!
//! // Access BWF metadata
//! if let Some(bext) = audio.bext() {
//!     println!("Description: {}", bext.description);
//!     println!("Originator: {}", bext.originator);
//!     println!("Timecode: {}", bext.time_reference);
//! }
//!
//! // Access markers
//! for marker in audio.markers() {
//!     println!("Marker '{}' at sample {}", marker.label, marker.position);
//! }
//!
//! // Add a marker
//! audio.add_marker(Marker::new(44100, "Verse 1"));
//!
//! // Set tempo
//! audio.set_tempo(120.0);
//!
//! // Save as BWF (includes bext chunk)
//! audio.save_bwf("output.wav");
//! ```

use std::fmt;

use crate::buffer::Buffer;

/// Error returned when an audio file cannot be read or written.
#[derive(Debug)]
pub enum AudioFileError {
    /// The underlying file could not be read or written.
    Io(std::io::Error),
    /// The data is not a WAV or AIFF file, or its structure is damaged.
    Invalid(&'static str),
    /// The file or the requested settings are valid, but not supported here.
    Unsupported(&'static str),
}

impl fmt::Display for AudioFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Invalid(reason) => write!(f, "invalid audio file: {reason}"),
            Self::Unsupported(reason) => write!(f, "unsupported audio file: {reason}"),
        }
    }
}

impl std::error::Error for AudioFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for AudioFileError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// Audio file format identifier.
///
/// Used to specify the format when saving files and to identify the format
/// of loaded files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileFormat {
    /// No valid format detected (parsing failed or unknown format).
    None,
    /// File has not been loaded yet (default state).
    NotLoaded,
    /// WAV format (RIFF WAVE).
    Wav,
    /// AIFF format (Audio Interchange File Format).
    Aiff,
}
impl FileFormat {
    fn determine(data: &[u8]) -> Self {
        match (data.get(0..4), data.get(8..12)) {
            (Some(b"RIFF"), Some(b"WAVE")) => Self::Wav,
            (Some(b"FORM"), Some(b"AIFF" | b"AIFC")) => Self::Aiff,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endianness {
    Big,
    Little,
}

// ==========================================
// BWF (Broadcast Wave Format) Types
// ==========================================

/// Broadcast Extension (bext) chunk data for BWF files.
///
/// Contains metadata defined by the EBU Tech 3285 standard for broadcast audio.
/// This chunk is used in professional broadcast workflows to embed production
/// information directly in the audio file.
#[derive(Clone, Debug)]
pub struct BextChunk {
    /// Free-form description of the audio content (max 256 characters).
    pub description: String,
    /// Name of the originator/creator (max 32 characters).
    pub originator: String,
    /// Unique reference identifier (max 32 characters).
    /// Typically format: CountryCode + OrganizationCode + SerialNumber.
    pub originator_reference: String,
    /// Origination date in format "yyyy-mm-dd" (10 characters).
    pub origination_date: String,
    /// Origination time in format "hh:mm:ss" (8 characters).
    pub origination_time: String,
    /// Sample count since midnight for timecode sync.
    /// Combined with sample rate, this gives the precise start time.
    pub time_reference: u64,
    /// BWF version number (typically 1 or 2).
    pub version: u16,
    /// SMPTE UMID (Unique Material Identifier), 64 bytes.
    pub umid: [u8; 64],
    /// Integrated loudness value (EBU R 128), in LUFS * 100.
    pub loudness_value: i16,
    /// Loudness range (EBU R 128), in LU * 100.
    pub loudness_range: i16,
    /// Maximum true peak level, in dBTP * 100.
    pub max_true_peak_level: i16,
    /// Maximum momentary loudness, in LUFS * 100.
    pub max_momentary_loudness: i16,
    /// Maximum short-term loudness, in LUFS * 100.
    pub max_short_term_loudness: i16,
    /// Free-form coding history string.
    /// Documents the signal chain and encoding history.
    pub coding_history: String,
}

impl Default for BextChunk {
    fn default() -> Self {
        Self {
            description: String::new(),
            originator: String::new(),
            originator_reference: String::new(),
            origination_date: String::new(),
            origination_time: String::new(),
            time_reference: 0,
            version: 2,
            umid: [0u8; 64],
            loudness_value: 0,
            loudness_range: 0,
            max_true_peak_level: 0,
            max_momentary_loudness: 0,
            max_short_term_loudness: 0,
            coding_history: String::new(),
        }
    }
}

impl BextChunk {
    /// Create a new empty BextChunk.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a BextChunk with basic metadata.
    ///
    /// # Arguments
    /// * `description` - Description of the audio content
    /// * `originator` - Name of the creator/organization
    pub fn with_description(description: &str, originator: &str) -> Self {
        Self {
            description: description.chars().take(256).collect(),
            originator: originator.chars().take(32).collect(),
            version: 2,
            ..Default::default()
        }
    }

    /// Set the origination date and time.
    ///
    /// # Arguments
    /// * `date` - Date string in "yyyy-mm-dd" format
    /// * `time` - Time string in "hh:mm:ss" format
    pub fn set_datetime(&mut self, date: &str, time: &str) {
        self.origination_date = date.chars().take(10).collect();
        self.origination_time = time.chars().take(8).collect();
    }

    /// Set the current date and time (UTC) as origination timestamp.
    pub fn set_current_datetime(&mut self) {
        let seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        let (year, month, day) = civil_from_days(seconds / 86_400);
        let time = seconds % 86_400;
        self.origination_date = format!("{year:04}-{month:02}-{day:02}");
        self.origination_time =
            format!("{:02}:{:02}:{:02}", time / 3600, time / 60 % 60, time % 60);
    }
}

/// Convert days since 1970-01-01 to a proleptic Gregorian (year, month, day).
fn civil_from_days(days: u64) -> (u64, u64, u64) {
    // Counted in 400-year eras from 0000-03-01, so leap days fall at year end.
    let days = days + 719_468;
    let era = days / 146_097;
    let day_of_era = days % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    (era * 400 + year_of_era + u64::from(month <= 2), month, day)
}

/// A marker (cue point) in an audio file.
///
/// Markers identify specific positions in the audio for editing, synchronization,
/// or navigation purposes. They are stored in the `cue ` and `LIST` chunks.
#[derive(Clone, Debug, Default)]
pub struct Marker {
    /// Unique identifier for this marker.
    pub id: u32,
    /// Sample position of the marker (0-indexed).
    pub position: u64,
    /// Label/name for the marker.
    pub label: String,
}

impl Marker {
    /// Create a new marker at the specified position.
    ///
    /// # Arguments
    /// * `position` - Sample position (0-indexed)
    /// * `label` - Descriptive label for the marker
    pub fn new(position: u64, label: &str) -> Self {
        Self {
            id: 0,
            position,
            label: label.to_string(),
        }
    }

    /// Create a marker with a specific ID.
    pub fn with_id(id: u32, position: u64, label: &str) -> Self {
        Self {
            id,
            position,
            label: label.to_string(),
        }
    }
}

/// Tempo information for audio files.
///
/// Used in DAW workflows to synchronize audio with musical time.
/// The position field allows tempo markers to be placed at specific sample positions,
/// enabling tempo changes throughout the audio file.
#[derive(Clone, Debug)]
pub struct TempoInfo {
    /// Tempo in beats per minute.
    pub bpm: f32,
    /// Time signature numerator (e.g., 4 for 4/4).
    pub time_sig_numerator: u8,
    /// Time signature denominator (e.g., 4 for 4/4).
    pub time_sig_denominator: u8,
    /// Sample position where this tempo starts (0 for file start).
    pub position: u64,
}

impl Default for TempoInfo {
    fn default() -> Self {
        Self {
            bpm: 120.0,
            time_sig_numerator: 4,
            time_sig_denominator: 4,
            position: 0,
        }
    }
}

impl TempoInfo {
    /// Create tempo info with the specified BPM at position 0.
    pub fn new(bpm: f32) -> Self {
        Self {
            bpm,
            ..Default::default()
        }
    }

    /// Create tempo info with BPM at a specific sample position.
    pub fn at_position(bpm: f32, position: u64) -> Self {
        Self {
            bpm,
            position,
            ..Default::default()
        }
    }

    /// Create tempo info with BPM and time signature at position 0.
    pub fn with_time_signature(bpm: f32, numerator: u8, denominator: u8) -> Self {
        Self {
            bpm,
            time_sig_numerator: numerator,
            time_sig_denominator: denominator,
            position: 0,
        }
    }

    /// Create tempo info with BPM, time signature, and position.
    pub fn with_time_signature_at(bpm: f32, numerator: u8, denominator: u8, position: u64) -> Self {
        Self {
            bpm,
            time_sig_numerator: numerator,
            time_sig_denominator: denominator,
            position,
        }
    }
}

/// Audio file container for loading, manipulating, and saving audio data.
///
/// `AudioFile` provides a unified interface for working with WAV and AIFF audio files.
/// Audio data is stored as normalized `f32` samples regardless of the source file's
/// bit depth, enabling consistent processing across different formats.
///
/// # Structure
///
/// Audio data is organized as a vector of channels, where each channel contains
/// a vector of samples. Channel 0 is typically left, channel 1 is right for stereo files.
///
/// # Thread Safety
///
/// `AudioFile` has no internal locking. For concurrent processing, copy channels to
/// independent `Buffer<f32>`s using [`to_buffer`] or [`to_buffers`], give each thread
/// its own, then copy results back with [`from_buffer`] or [`from_buffers`].
///
/// # iXML Metadata
///
/// The `xml_chunk` field provides access to iXML metadata embedded in audio files.
/// This is commonly used for broadcast metadata in professional audio workflows.
///
/// [`to_buffer`]: AudioFile::to_buffer
/// [`to_buffers`]: AudioFile::to_buffers
/// [`from_buffer`]: AudioFile::from_buffer
/// [`from_buffers`]: AudioFile::from_buffers
#[derive(Clone)]
pub struct AudioFile {
    audio_buffer: Vec<Vec<f32>>,
    /// iXML metadata chunk from the audio file.
    /// Empty string if no iXML chunk is present.
    pub xml_chunk: String,
    file_format: FileFormat,
    sample_rate: usize,
    bit_depth: usize,
    is_float: bool,
    // BWF (Broadcast Wave Format) fields
    bext_chunk: Option<BextChunk>,
    markers: Vec<Marker>,
    tempo: Option<TempoInfo>,
}
impl AudioFile {
    /// Create a new empty audio file with the given channel count and sample count.
    ///
    /// All samples are initialized to 0.0 (silence). Default sample rate is 44100 Hz
    /// and default bit depth is 16-bit.
    ///
    /// # Arguments
    /// * `channels` - Number of audio channels (1 for mono, 2 for stereo, etc.)
    /// * `samples` - Number of samples per channel
    pub fn new(channels: usize, samples: usize) -> Self {
        Self {
            audio_buffer: vec![vec![0.0; samples]; channels],
            xml_chunk: String::new(),
            file_format: FileFormat::None,
            sample_rate: 44100,
            bit_depth: 16,
            is_float: false,
            bext_chunk: None,
            markers: Vec::new(),
            tempo: None,
        }
    }

    /// Load audio file from a file path.
    ///
    /// Same as [`try_load`](Self::try_load), but prints any error to stderr
    /// instead of returning it. [`format`](Self::format) is
    /// `FileFormat::None` afterwards if loading failed.
    ///
    /// # Arguments
    /// * `path` - Path to the audio file
    pub fn load(&mut self, path: &str) {
        if let Err(error) = self.try_load(path) {
            eprintln!("ERROR: couldn't load {path}: {error}");
        }
    }

    /// Load audio file from a file path.
    ///
    /// Automatically detects the file format (WAV or AIFF) based on the file
    /// header. On success, replaces all audio data and metadata. On failure,
    /// the previous audio data is kept and the format becomes
    /// `FileFormat::None`.
    ///
    /// # Arguments
    /// * `path` - Path to the audio file
    pub fn try_load(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), AudioFileError> {
        match std::fs::read(path) {
            Ok(data) => self.try_load_bytes(&data),
            Err(error) => {
                self.file_format = FileFormat::None;
                Err(error.into())
            }
        }
    }

    /// Save audio file to the specified path in the given format.
    ///
    /// Same as [`try_save`](Self::try_save), but prints any error to stderr
    /// instead of returning it.
    ///
    /// # Arguments
    /// * `path` - Destination file path
    /// * `format` - Output format (`FileFormat::Wav` or `FileFormat::Aiff`)
    pub fn save(&self, path: &str, format: FileFormat) {
        if let Err(error) = self.try_save(path, format) {
            eprintln!("ERROR: couldn't save {path}: {error}");
        }
    }

    /// Save audio file to the specified path in the given format.
    ///
    /// Samples are clamped to -1.0 to 1.0 before quantization. The file is written
    /// with the current bit depth and sample rate settings.
    ///
    /// # Arguments
    /// * `path` - Destination file path
    /// * `format` - Output format (`FileFormat::Wav` or `FileFormat::Aiff`)
    pub fn try_save(
        &self,
        path: impl AsRef<std::path::Path>,
        format: FileFormat,
    ) -> Result<(), AudioFileError> {
        std::fs::write(path, self.to_bytes(format)?)?;
        Ok(())
    }

    /// Encode the audio file into memory in the given format.
    ///
    /// # Arguments
    /// * `format` - Output format (`FileFormat::Wav` or `FileFormat::Aiff`)
    pub fn to_bytes(&self, format: FileFormat) -> Result<Vec<u8>, AudioFileError> {
        match format {
            FileFormat::Wav => self.encode_wav(None),
            FileFormat::Aiff => self.encode_aiff(),
            _ => Err(AudioFileError::Unsupported("no output format selected")),
        }
    }

    /// Load audio file from a byte slice.
    ///
    /// Same as [`try_load_bytes`](Self::try_load_bytes), but prints any error
    /// to stderr instead of returning it.
    ///
    /// # Arguments
    /// * `data` - Raw file bytes
    pub fn load_bytes(&mut self, data: &[u8]) {
        if let Err(error) = self.try_load_bytes(data) {
            eprintln!("ERROR: {error}");
        }
    }

    /// Load audio file from a byte slice.
    ///
    /// Useful for loading audio from memory buffers or embedded resources.
    /// Automatically detects the file format based on the header bytes. On
    /// failure, the previous audio data is kept and the format becomes
    /// `FileFormat::None`.
    ///
    /// # Arguments
    /// * `data` - Raw file bytes
    pub fn try_load_bytes(&mut self, data: &[u8]) -> Result<(), AudioFileError> {
        let format = FileFormat::determine(data);
        self.file_format = FileFormat::None;
        *self = match format {
            FileFormat::Wav => Self::decode_wav(data)?,
            FileFormat::Aiff => Self::decode_aiff(data)?,
            _ => return Err(AudioFileError::Invalid("not a WAV or AIFF file")),
        };
        self.file_format = format;
        Ok(())
    }

    /// Get a read-only slice of samples for a specific channel.
    ///
    /// # Arguments
    /// * `index` - Channel index (0 = left, 1 = right for stereo)
    ///
    /// # Returns
    /// `Some(&[f32])` if the channel exists, `None` otherwise.
    pub fn channel(&self, index: usize) -> Option<&[f32]> {
        self.audio_buffer.get(index).map(|v| v.as_slice())
    }

    /// Get a mutable slice of samples for a specific channel.
    ///
    /// Allows direct modification of sample data for in-place processing.
    ///
    /// # Arguments
    /// * `index` - Channel index (0 = left, 1 = right for stereo)
    ///
    /// # Returns
    /// `Some(&mut [f32])` if the channel exists, `None` otherwise.
    pub fn channel_mut(&mut self, index: usize) -> Option<&mut [f32]> {
        self.audio_buffer.get_mut(index).map(|v| v.as_mut_slice())
    }

    /// Get a single sample value at the specified channel and sample index.
    ///
    /// # Arguments
    /// * `channel` - Channel index
    /// * `sample` - Sample index within the channel
    ///
    /// # Returns
    /// `Some(f32)` if the indices are valid, `None` otherwise.
    pub fn get_sample(&self, channel: usize, sample: usize) -> Option<f32> {
        self.audio_buffer
            .get(channel)
            .and_then(|c| c.get(sample).copied())
    }

    /// Set a single sample value at the specified channel and sample index.
    ///
    /// Silently ignores invalid indices.
    ///
    /// # Arguments
    /// * `channel` - Channel index
    /// * `sample` - Sample index within the channel
    /// * `value` - Sample value (typically in range -1.0 to 1.0)
    pub fn set_sample(&mut self, channel: usize, sample: usize, value: f32) {
        if let Some(ch) = self.audio_buffer.get_mut(channel)
            && let Some(s) = ch.get_mut(sample)
        {
            *s = value;
        }
    }

    /// Copy a single channel into a `Buffer` for DSP processing.
    ///
    /// The buffer is independent of this file, so it can be moved to another
    /// thread for parallel processing.
    ///
    /// # Arguments
    /// * `channel` - Channel index to convert
    ///
    /// # Returns
    /// `Some(Buffer<f32>)` if the channel exists, `None` otherwise.
    pub fn to_buffer(&self, channel: usize) -> Option<Buffer<f32>> {
        self.audio_buffer
            .get(channel)
            .map(|c| Buffer::from_slice(c))
    }

    /// Copy processed data from a `Buffer` back to a channel.
    ///
    /// Copies up to the minimum of the channel length and buffer length.
    /// Use this after processing audio with DSP components.
    ///
    /// # Arguments
    /// * `channel` - Channel index to copy to
    /// * `buffer` - Source buffer containing processed samples
    pub fn from_buffer(&mut self, channel: usize, buffer: &[f32]) {
        if let Some(ch) = self.audio_buffer.get_mut(channel) {
            let len = ch.len().min(buffer.len());
            ch[..len].copy_from_slice(&buffer[..len]);
        }
    }

    /// Copy all channels into independent `Buffer` instances.
    ///
    /// Useful for parallel processing of multi-channel audio. Each buffer
    /// is independent and can be processed in a separate thread.
    ///
    /// # Returns
    /// A vector of `Buffer<f32>`, one per channel.
    pub fn to_buffers(&self) -> Vec<Buffer<f32>> {
        self.audio_buffer
            .iter()
            .map(|c| Buffer::from_slice(c))
            .collect()
    }

    /// Copy processed data from `Buffer` instances back to all channels.
    ///
    /// Pairs buffers with channels by index. If there are fewer buffers than
    /// channels, only the first N channels are updated.
    ///
    /// # Arguments
    /// * `buffers` - Slice of buffers containing processed samples
    pub fn from_buffers(&mut self, buffers: &[&[f32]]) {
        for (channel, buffer) in self.audio_buffer.iter_mut().zip(buffers.iter()) {
            let len = channel.len().min(buffer.len());
            channel[..len].copy_from_slice(&buffer[..len]);
        }
    }

    /// Get the number of channels in the audio file.
    pub fn num_channel(&self) -> usize {
        self.audio_buffer.len()
    }

    /// Get the number of samples per channel.
    pub fn num_sample(&self) -> usize {
        if self.audio_buffer.is_empty() {
            0
        } else {
            self.audio_buffer[0].len()
        }
    }

    /// Check if the audio file is mono (single channel).
    pub fn is_mono(&self) -> bool {
        self.audio_buffer.len() == 1
    }

    /// Check if the audio file is stereo (two channels).
    pub fn is_stereo(&self) -> bool {
        self.audio_buffer.len() == 2
    }

    /// Get the bit depth of the audio file.
    pub fn bit_depth(&self) -> usize {
        self.bit_depth
    }

    /// Get the sample rate of the audio file in Hz.
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Get the duration of the audio file in seconds.
    pub fn length(&self) -> f32 {
        self.num_sample() as f32 / self.sample_rate as f32
    }

    /// Get the file format of the loaded audio file.
    pub fn format(&self) -> FileFormat {
        self.file_format
    }

    /// Resize the audio buffer to the specified channel and sample count.
    ///
    /// New samples are initialized to 0.0. Existing samples are preserved
    /// if the new size is larger.
    ///
    /// # Arguments
    /// * `channel` - New number of channels
    /// * `sample` - New number of samples per channel
    pub fn set_buffer_size(&mut self, channel: usize, sample: usize) {
        self.audio_buffer.resize(channel, vec![0.0; sample]);
        for channel in &mut self.audio_buffer {
            channel.resize(sample, 0.0);
        }
    }

    /// Set the number of channels, preserving existing sample count.
    ///
    /// # Arguments
    /// * `count` - New number of channels
    pub fn set_channels(&mut self, count: usize) {
        self.audio_buffer
            .resize(count, vec![0.0; self.num_sample()]);
    }

    /// Set the number of samples per channel, preserving existing channel count.
    ///
    /// # Arguments
    /// * `count` - New number of samples per channel
    pub fn set_samples(&mut self, count: usize) {
        for buffer in &mut self.audio_buffer {
            buffer.resize(count, 0.0);
        }
    }

    /// Set the bit depth for saving (8, 16, 24, or 32).
    ///
    /// # Arguments
    /// * `bit_depth` - Bit depth value
    pub fn set_bit_depth(&mut self, bit_depth: usize) {
        self.bit_depth = bit_depth;
    }

    /// Check if samples are stored as IEEE float in the file.
    pub fn is_float(&self) -> bool {
        self.is_float
    }

    /// Choose IEEE float instead of integer samples for saving.
    ///
    /// Only applies to WAV files with a bit depth of 32. Float samples are not
    /// clamped, so peaks above full scale survive.
    ///
    /// # Arguments
    /// * `is_float` - `true` for IEEE float, `false` for integer PCM
    pub fn set_float(&mut self, is_float: bool) {
        self.is_float = is_float;
    }

    /// Set the sample rate in Hz.
    ///
    /// # Arguments
    /// * `sample_rate` - Sample rate value (e.g., 44100, 48000, 96000)
    pub fn set_sample_rate(&mut self, sample_rate: usize) {
        self.sample_rate = sample_rate
    }

    // ==========================================
    // BWF (Broadcast Wave Format) Methods
    // ==========================================

    /// Get the BWF broadcast extension (bext) chunk if present.
    ///
    /// # Returns
    /// `Some(&BextChunk)` if the file contains BWF metadata, `None` otherwise.
    pub fn bext(&self) -> Option<&BextChunk> {
        self.bext_chunk.as_ref()
    }

    /// Get a mutable reference to the BWF broadcast extension chunk.
    ///
    /// # Returns
    /// `Some(&mut BextChunk)` if the file contains BWF metadata, `None` otherwise.
    pub fn bext_mut(&mut self) -> Option<&mut BextChunk> {
        self.bext_chunk.as_mut()
    }

    /// Set the BWF broadcast extension chunk.
    ///
    /// # Arguments
    /// * `bext` - The BextChunk to set
    pub fn set_bext(&mut self, bext: BextChunk) {
        self.bext_chunk = Some(bext);
    }

    /// Remove the BWF broadcast extension chunk.
    pub fn clear_bext(&mut self) {
        self.bext_chunk = None;
    }

    /// Check if this file has BWF metadata.
    pub fn is_bwf(&self) -> bool {
        self.bext_chunk.is_some()
    }

    /// Get all markers in the audio file.
    ///
    /// # Returns
    /// A slice of all markers, sorted by position.
    pub fn markers(&self) -> &[Marker] {
        &self.markers
    }

    /// Get a mutable reference to the markers.
    pub fn markers_mut(&mut self) -> &mut Vec<Marker> {
        &mut self.markers
    }

    /// Add a marker at the specified position.
    ///
    /// # Arguments
    /// * `marker` - The marker to add
    pub fn add_marker(&mut self, mut marker: Marker) {
        // Assign a unique ID if not set
        if marker.id == 0 {
            marker.id = self.markers.iter().map(|m| m.id).max().unwrap_or(0) + 1;
        }
        self.markers.push(marker);
        self.markers.sort_by_key(|m| m.position);
    }

    /// Remove a marker by ID.
    ///
    /// # Arguments
    /// * `id` - The marker ID to remove
    ///
    /// # Returns
    /// `true` if the marker was found and removed, `false` otherwise.
    pub fn remove_marker(&mut self, id: u32) -> bool {
        if let Some(pos) = self.markers.iter().position(|m| m.id == id) {
            self.markers.remove(pos);
            true
        } else {
            false
        }
    }

    /// Remove all markers.
    pub fn clear_markers(&mut self) {
        self.markers.clear();
    }

    /// Get the tempo information if present.
    ///
    /// # Returns
    /// `Some(&TempoInfo)` if tempo is set, `None` otherwise.
    pub fn tempo(&self) -> Option<&TempoInfo> {
        self.tempo.as_ref()
    }

    /// Set the tempo in BPM at position 0.
    ///
    /// # Arguments
    /// * `bpm` - Beats per minute
    pub fn set_tempo(&mut self, bpm: f32) {
        self.tempo = Some(TempoInfo::new(bpm));
    }

    /// Set the tempo in BPM at a specific sample position.
    ///
    /// # Arguments
    /// * `bpm` - Beats per minute
    /// * `position` - Sample position where this tempo starts
    pub fn set_tempo_at(&mut self, bpm: f32, position: u64) {
        self.tempo = Some(TempoInfo::at_position(bpm, position));
    }

    /// Set tempo with time signature at position 0.
    ///
    /// # Arguments
    /// * `bpm` - Beats per minute
    /// * `numerator` - Time signature numerator
    /// * `denominator` - Time signature denominator
    pub fn set_tempo_with_time_sig(&mut self, bpm: f32, numerator: u8, denominator: u8) {
        self.tempo = Some(TempoInfo::with_time_signature(bpm, numerator, denominator));
    }

    /// Set tempo with time signature at a specific sample position.
    ///
    /// # Arguments
    /// * `bpm` - Beats per minute
    /// * `numerator` - Time signature numerator
    /// * `denominator` - Time signature denominator
    /// * `position` - Sample position where this tempo starts
    pub fn set_tempo_with_time_sig_at(
        &mut self,
        bpm: f32,
        numerator: u8,
        denominator: u8,
        position: u64,
    ) {
        self.tempo = Some(TempoInfo::with_time_signature_at(
            bpm,
            numerator,
            denominator,
            position,
        ));
    }

    /// Clear the tempo information.
    pub fn clear_tempo(&mut self) {
        self.tempo = None;
    }

    /// Save audio file as BWF (Broadcast Wave Format).
    ///
    /// This saves the file as a WAV with the bext chunk included.
    /// If no bext chunk exists, one is created with default values.
    ///
    /// # Arguments
    /// * `path` - Destination file path
    pub fn save_bwf(&mut self, path: &str) {
        if let Err(error) = self.try_save_bwf(path) {
            eprintln!("ERROR: couldn't save {path}: {error}");
        }
    }

    /// Save audio file as BWF, returning any error.
    ///
    /// See [`save_bwf`](Self::save_bwf).
    ///
    /// # Arguments
    /// * `path` - Destination file path
    pub fn try_save_bwf(
        &mut self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), AudioFileError> {
        let bext = self.bext_chunk.get_or_insert_with(BextChunk::new).clone();
        std::fs::write(path, self.encode_wav(Some(&bext))?)?;
        Ok(())
    }

    fn decode_wav(data: &[u8]) -> Result<Self, AudioFileError> {
        let chunks = read_chunks(data, Endianness::Little);

        let format = find_chunk(&chunks, b"fmt ")
            .filter(|chunk| chunk.len() >= 16)
            .ok_or(AudioFileError::Invalid("missing fmt chunk"))?;
        let mut format_tag = get_u16(format, 0, Endianness::Little);
        if format_tag == WAVE_FORMAT_EXTENSIBLE {
            // The real format is the first field of the SubFormat GUID.
            if format.len() < 26 {
                return Err(AudioFileError::Invalid("truncated extensible fmt chunk"));
            }
            format_tag = get_u16(format, 24, Endianness::Little);
        }
        let num_channels = get_u16(format, 2, Endianness::Little) as usize;
        let sample_rate = get_u32(format, 4, Endianness::Little) as usize;
        let block_align = get_u16(format, 12, Endianness::Little) as usize;
        let bit_depth = get_u16(format, 14, Endianness::Little) as usize;

        if num_channels == 0 {
            return Err(AudioFileError::Invalid("no channels"));
        }
        if block_align != num_channels * bit_depth / 8 {
            return Err(AudioFileError::Invalid("inconsistent block size"));
        }
        let encoding = match (format_tag, bit_depth) {
            (WAVE_FORMAT_PCM, 8) => SampleEncoding::Unsigned8,
            (WAVE_FORMAT_PCM, 16) => SampleEncoding::Signed16,
            (WAVE_FORMAT_PCM, 24) => SampleEncoding::Signed24,
            (WAVE_FORMAT_PCM, 32) => SampleEncoding::Signed32,
            (WAVE_FORMAT_IEEE_FLOAT, 32) => SampleEncoding::Float32,
            (WAVE_FORMAT_IEEE_FLOAT, 64) => SampleEncoding::Float64,
            (WAVE_FORMAT_ALAW, 8) => SampleEncoding::ALaw,
            (WAVE_FORMAT_MULAW, 8) => SampleEncoding::MuLaw,
            _ => return Err(AudioFileError::Unsupported("sample format")),
        };
        let samples = find_chunk(&chunks, b"data")
            .ok_or(AudioFileError::Invalid("missing or truncated data chunk"))?;

        let mut markers = find_chunk(&chunks, b"cue ").map_or_else(Vec::new, read_cue_chunk);
        for (_, chunk) in chunks.iter().filter(|(id, _)| id == b"LIST") {
            read_marker_labels(chunk, &mut markers);
        }

        Ok(Self {
            audio_buffer: decode_samples(samples, num_channels, encoding, Endianness::Little),
            xml_chunk: read_xml_chunk(&chunks),
            file_format: FileFormat::Wav,
            sample_rate,
            bit_depth,
            is_float: encoding.is_float(),
            bext_chunk: find_chunk(&chunks, b"bext").and_then(read_bext_chunk),
            markers,
            tempo: find_chunk(&chunks, b"acid").and_then(read_acid_chunk),
        })
    }

    fn decode_aiff(data: &[u8]) -> Result<Self, AudioFileError> {
        let chunks = read_chunks(data, Endianness::Big);

        let common = find_chunk(&chunks, b"COMM")
            .filter(|chunk| chunk.len() >= 18)
            .ok_or(AudioFileError::Invalid("missing COMM chunk"))?;
        let num_channels = get_u16(common, 0, Endianness::Big) as usize;
        let num_frames = get_u32(common, 2, Endianness::Big) as usize;
        let bit_depth = get_u16(common, 6, Endianness::Big) as usize;
        let sample_rate = read_extended(common[8..18].try_into().unwrap());

        // Plain AIFF has no compression type; AIFC names one after the rate.
        let compression = if &data[8..12] == b"AIFC" {
            common
                .get(18..22)
                .ok_or(AudioFileError::Invalid("missing AIFC compression type"))?
        } else {
            b"NONE"
        };
        let (encoding, endianness) = match (compression, bit_depth) {
            (b"NONE" | b"twos", 8) => (SampleEncoding::Signed8, Endianness::Big),
            (b"NONE" | b"twos", 16) => (SampleEncoding::Signed16, Endianness::Big),
            (b"NONE" | b"twos", 24) => (SampleEncoding::Signed24, Endianness::Big),
            (b"NONE" | b"twos", 32) => (SampleEncoding::Signed32, Endianness::Big),
            (b"sowt", 8) => (SampleEncoding::Signed8, Endianness::Little),
            (b"sowt", 16) => (SampleEncoding::Signed16, Endianness::Little),
            (b"sowt", 24) => (SampleEncoding::Signed24, Endianness::Little),
            (b"sowt", 32) => (SampleEncoding::Signed32, Endianness::Little),
            (b"fl32" | b"FL32", 32) => (SampleEncoding::Float32, Endianness::Big),
            (b"fl64" | b"FL64", 64) => (SampleEncoding::Float64, Endianness::Big),
            _ => return Err(AudioFileError::Unsupported("sample format")),
        };
        if num_channels == 0 {
            return Err(AudioFileError::Invalid("no channels"));
        }
        if sample_rate == 0 {
            return Err(AudioFileError::Invalid("sample rate is zero"));
        }

        let samples = if num_frames == 0 {
            &[][..] // The SSND chunk is optional when there is no audio.
        } else {
            let sound = find_chunk(&chunks, b"SSND")
                .filter(|chunk| chunk.len() >= 8)
                .ok_or(AudioFileError::Invalid("missing or truncated SSND chunk"))?;
            let offset = get_u32(sound, 0, Endianness::Big) as usize;
            let size = num_frames
                .checked_mul(num_channels * encoding.size())
                .ok_or(AudioFileError::Invalid("impossible sample count"))?;
            sound[8..]
                .get(offset..)
                .and_then(|samples| samples.get(..size))
                .ok_or(AudioFileError::Invalid(
                    "fewer samples than the header promises",
                ))?
        };

        Ok(Self {
            audio_buffer: decode_samples(samples, num_channels, encoding, endianness),
            xml_chunk: read_xml_chunk(&chunks),
            file_format: FileFormat::Aiff,
            sample_rate,
            bit_depth,
            is_float: encoding.is_float(),
            bext_chunk: None,
            markers: Vec::new(),
            tempo: None,
        })
    }

    fn encode_wav(&self, bext: Option<&BextChunk>) -> Result<Vec<u8>, AudioFileError> {
        let is_float = self.is_float && self.bit_depth == 32;
        let encoding = match self.bit_depth {
            8 => SampleEncoding::Unsigned8,
            16 => SampleEncoding::Signed16,
            24 => SampleEncoding::Signed24,
            32 if is_float => SampleEncoding::Float32,
            32 => SampleEncoding::Signed32,
            _ => return Err(AudioFileError::Unsupported("bit depth")),
        };
        let block_align = self.num_channel() * encoding.size();

        let mut buffer = Vec::with_capacity(self.num_sample() * block_align + 1024);
        buffer.extend_from_slice(b"RIFF\0\0\0\0WAVE");

        // The bext chunk (BWF) should come early in the file.
        if let Some(bext) = bext {
            write_chunk(&mut buffer, b"bext", Endianness::Little, |buffer| {
                write_bext_chunk(buffer, bext);
            })?;
        }
        write_chunk(&mut buffer, b"fmt ", Endianness::Little, |buffer| {
            let format_tag = if is_float {
                WAVE_FORMAT_IEEE_FLOAT
            } else {
                WAVE_FORMAT_PCM
            };
            set_u16(buffer, format_tag, Endianness::Little);
            set_u16(buffer, self.num_channel() as u16, Endianness::Little);
            set_u32(buffer, self.sample_rate as u32, Endianness::Little);
            set_u32(
                buffer,
                (self.sample_rate * block_align) as u32,
                Endianness::Little,
            );
            set_u16(buffer, block_align as u16, Endianness::Little);
            set_u16(buffer, self.bit_depth as u16, Endianness::Little);
        })?;
        if !self.markers.is_empty() {
            write_chunk(&mut buffer, b"cue ", Endianness::Little, |buffer| {
                write_cue_chunk(buffer, &self.markers);
            })?;
            if self.markers.iter().any(|marker| !marker.label.is_empty()) {
                write_chunk(&mut buffer, b"LIST", Endianness::Little, |buffer| {
                    write_marker_labels(buffer, &self.markers);
                })?;
            }
        }
        if let Some(tempo) = &self.tempo {
            write_chunk(&mut buffer, b"acid", Endianness::Little, |buffer| {
                write_acid_chunk(buffer, tempo, self.num_sample(), self.sample_rate);
            })?;
        }
        write_chunk(&mut buffer, b"data", Endianness::Little, |buffer| {
            encode_samples(buffer, &self.audio_buffer, encoding, Endianness::Little);
        })?;
        self.write_xml_chunk(&mut buffer, Endianness::Little)?;
        finish_file(&mut buffer, Endianness::Little)?;
        Ok(buffer)
    }

    fn encode_aiff(&self) -> Result<Vec<u8>, AudioFileError> {
        let encoding = match self.bit_depth {
            8 => SampleEncoding::Signed8,
            16 => SampleEncoding::Signed16,
            24 => SampleEncoding::Signed24,
            32 => SampleEncoding::Signed32,
            _ => return Err(AudioFileError::Unsupported("bit depth")),
        };

        let size = self.num_sample() * self.num_channel() * encoding.size();
        let mut buffer = Vec::with_capacity(size + 1024);
        buffer.extend_from_slice(b"FORM\0\0\0\0AIFF");
        write_chunk(&mut buffer, b"COMM", Endianness::Big, |buffer| {
            set_u16(buffer, self.num_channel() as u16, Endianness::Big);
            set_u32(buffer, self.num_sample() as u32, Endianness::Big);
            set_u16(buffer, self.bit_depth as u16, Endianness::Big);
            buffer.extend_from_slice(&write_extended(self.sample_rate));
        })?;
        write_chunk(&mut buffer, b"SSND", Endianness::Big, |buffer| {
            set_u32(buffer, 0, Endianness::Big); // Offset
            set_u32(buffer, 0, Endianness::Big); // Block size
            encode_samples(buffer, &self.audio_buffer, encoding, Endianness::Big);
        })?;
        self.write_xml_chunk(&mut buffer, Endianness::Big)?;
        finish_file(&mut buffer, Endianness::Big)?;
        Ok(buffer)
    }

    fn write_xml_chunk(
        &self,
        buffer: &mut Vec<u8>,
        endianness: Endianness,
    ) -> Result<(), AudioFileError> {
        if self.xml_chunk.is_empty() {
            return Ok(());
        }
        write_chunk(buffer, b"iXML", endianness, |buffer| {
            buffer.extend_from_slice(self.xml_chunk.as_bytes());
        })
    }
}
impl Default for AudioFile {
    fn default() -> Self {
        Self {
            audio_buffer: vec![vec![]],
            xml_chunk: String::new(),
            file_format: FileFormat::NotLoaded,
            sample_rate: 44100,
            bit_depth: 16,
            is_float: false,
            bext_chunk: None,
            markers: Vec::new(),
            tempo: None,
        }
    }
}

// ==========================================
// Sample Encoding
// ==========================================

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_ALAW: u16 = 0x0006;
const WAVE_FORMAT_MULAW: u16 = 0x0007;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// How one sample is stored in a file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleEncoding {
    Unsigned8,
    Signed8,
    Signed16,
    Signed24,
    Signed32,
    Float32,
    Float64,
    ALaw,
    MuLaw,
}
impl SampleEncoding {
    /// Size of one sample in bytes.
    fn size(self) -> usize {
        match self {
            Self::Unsigned8 | Self::Signed8 | Self::ALaw | Self::MuLaw => 1,
            Self::Signed16 => 2,
            Self::Signed24 => 3,
            Self::Signed32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Self::Float32 | Self::Float64)
    }
}

const I24_MAX: f64 = 8_388_607.0;

/// Split interleaved file data into one normalized `f32` vector per channel.
fn decode_samples(
    data: &[u8],
    channels: usize,
    encoding: SampleEncoding,
    endianness: Endianness,
) -> Vec<Vec<f32>> {
    // The format is matched once here, so each loop below is monomorphic.
    fn split<const N: usize>(
        data: &[u8],
        channels: usize,
        endianness: Endianness,
        decode: impl Fn([u8; N]) -> f32,
    ) -> Vec<Vec<f32>> {
        (0..channels)
            .map(|channel| {
                data.chunks_exact(channels * N)
                    .map(|frame| {
                        let mut bytes = [0; N];
                        bytes.copy_from_slice(&frame[channel * N..(channel + 1) * N]);
                        if endianness == Endianness::Big {
                            bytes.reverse();
                        }
                        decode(bytes)
                    })
                    .collect()
            })
            .collect()
    }

    // The most negative integer is one step beyond -1.0, hence the `max`.
    match encoding {
        SampleEncoding::Unsigned8 => split(data, channels, endianness, |[byte]| {
            ((byte as f32 - 128.0) / i8::MAX as f32).max(-1.0)
        }),
        SampleEncoding::Signed8 => split(data, channels, endianness, |bytes| {
            (i8::from_le_bytes(bytes) as f32 / i8::MAX as f32).max(-1.0)
        }),
        SampleEncoding::Signed16 => split(data, channels, endianness, |bytes| {
            (i16::from_le_bytes(bytes) as f32 / i16::MAX as f32).max(-1.0)
        }),
        SampleEncoding::Signed24 => split(data, channels, endianness, |[a, b, c]| {
            // Placed in the top three bytes, so the shift extends the sign.
            let sample = i32::from_le_bytes([0, a, b, c]) >> 8;
            (sample as f64 / I24_MAX).max(-1.0) as f32
        }),
        SampleEncoding::Signed32 => split(data, channels, endianness, |bytes| {
            (i32::from_le_bytes(bytes) as f64 / i32::MAX as f64).max(-1.0) as f32
        }),
        SampleEncoding::Float32 => split(data, channels, endianness, f32::from_le_bytes),
        SampleEncoding::Float64 => split(data, channels, endianness, |bytes| {
            f64::from_le_bytes(bytes) as f32
        }),
        SampleEncoding::ALaw => split(data, channels, endianness, |[byte]| decode_alaw(byte)),
        SampleEncoding::MuLaw => split(data, channels, endianness, |[byte]| decode_mulaw(byte)),
    }
}

/// Interleave, quantize and append all channels to `buffer`.
fn encode_samples(
    buffer: &mut Vec<u8>,
    channels: &[Vec<f32>],
    encoding: SampleEncoding,
    endianness: Endianness,
) {
    fn interleave<const N: usize>(
        buffer: &mut Vec<u8>,
        channels: &[Vec<f32>],
        endianness: Endianness,
        encode: impl Fn(f32) -> [u8; N],
    ) {
        let num_samples = channels.first().map_or(0, Vec::len);
        for index in 0..num_samples {
            for channel in channels {
                let mut bytes = encode(channel.get(index).copied().unwrap_or(0.0));
                if endianness == Endianness::Big {
                    bytes.reverse();
                }
                buffer.extend_from_slice(&bytes);
            }
        }
    }

    // `f64` represents every quantized value exactly, `f32` does not.
    let quantize = |sample: f32, max: f64| (sample.clamp(-1.0, 1.0) as f64 * max).round() as i32;

    match encoding {
        SampleEncoding::Unsigned8 => interleave(buffer, channels, endianness, |sample| {
            [(quantize(sample, i8::MAX as f64) + 128) as u8]
        }),
        SampleEncoding::Signed8 => interleave(buffer, channels, endianness, |sample| {
            (quantize(sample, i8::MAX as f64) as i8).to_le_bytes()
        }),
        SampleEncoding::Signed16 => interleave(buffer, channels, endianness, |sample| {
            (quantize(sample, i16::MAX as f64) as i16).to_le_bytes()
        }),
        SampleEncoding::Signed24 => interleave(buffer, channels, endianness, |sample| {
            let [a, b, c, _] = quantize(sample, I24_MAX).to_le_bytes();
            [a, b, c]
        }),
        SampleEncoding::Signed32 => interleave(buffer, channels, endianness, |sample| {
            quantize(sample, i32::MAX as f64).to_le_bytes()
        }),
        SampleEncoding::Float32 => interleave(buffer, channels, endianness, f32::to_le_bytes),
        SampleEncoding::Float64 | SampleEncoding::ALaw | SampleEncoding::MuLaw => {
            unreachable!("this encoding is only read, never written")
        }
    }
}

/// Expand one ITU-T G.711 A-law byte.
fn decode_alaw(byte: u8) -> f32 {
    let byte = byte ^ 0x55;
    let exponent = (byte >> 4) & 0x07;
    let mantissa = ((byte & 0x0F) as i32) << 4;
    let magnitude = match exponent {
        0 => mantissa + 8,
        _ => (mantissa + 0x108) << (exponent - 1),
    };
    let sample = magnitude as f32 / 32768.0;
    if byte & 0x80 == 0 { -sample } else { sample }
}

/// Expand one ITU-T G.711 mu-law byte.
fn decode_mulaw(byte: u8) -> f32 {
    let byte = !byte;
    let exponent = (byte >> 4) & 0x07;
    let mantissa = (byte & 0x0F) as i32;
    let magnitude = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    let sample = magnitude as f32 / 32768.0;
    if byte & 0x80 == 0 { sample } else { -sample }
}

/// Read an 80-bit IEEE 754 extended precision number, rounded to an integer.
fn read_extended(bytes: [u8; 10]) -> usize {
    let exponent = (u16::from_be_bytes([bytes[0], bytes[1]]) & 0x7FFF) as i32 - 16383;
    let mantissa = u64::from_be_bytes(bytes[2..].try_into().unwrap());
    (mantissa as f64 * 2f64.powi(exponent - 63)).round() as usize
}

/// Convert an integer to an 80-bit IEEE 754 extended precision number.
fn write_extended(value: usize) -> [u8; 10] {
    let mut bytes = [0; 10];
    if value > 0 {
        let value = value as u64;
        let shift = value.leading_zeros();
        bytes[..2].copy_from_slice(&((16383 + 63 - shift) as u16).to_be_bytes());
        bytes[2..].copy_from_slice(&(value << shift).to_be_bytes());
    }
    bytes
}

// ==========================================
// Chunk Helper Functions
// ==========================================

type Chunk<'a> = ([u8; 4], &'a [u8]);

/// List every chunk (ID and contents) of a RIFF or IFF file.
///
/// Stops at a chunk whose size runs past the end of the file. The exception is
/// a `data` chunk of unknown length (0 or `u32::MAX`), as left behind by
/// programs that stream their output: it is taken to fill the rest of the file.
fn read_chunks(data: &[u8], endianness: Endianness) -> Vec<Chunk<'_>> {
    let mut chunks = Vec::new();
    let mut rest = data.get(12..).unwrap_or_default();
    while rest.len() >= 8 {
        let id = [rest[0], rest[1], rest[2], rest[3]];
        let size = get_u32(rest, 4, endianness);
        rest = &rest[8..];
        let mut size = size as usize;
        let is_streamed = size == u32::MAX as usize || (size == 0 && !starts_with_chunk(rest));
        if &id == b"data" && is_streamed {
            size = rest.len();
        }
        let Some(contents) = rest.get(..size) else {
            break;
        };
        chunks.push((id, contents));
        // Chunks are padded to an even length.
        rest = rest.get(size + size % 2..).unwrap_or_default();
    }
    chunks
}

/// Whether `data` is empty or begins with something shaped like a chunk header.
fn starts_with_chunk(data: &[u8]) -> bool {
    data.len() < 8 || data[..4].iter().all(|byte| (b' '..=b'~').contains(byte))
}

fn find_chunk<'a>(chunks: &[Chunk<'a>], id: &[u8; 4]) -> Option<&'a [u8]> {
    chunks
        .iter()
        .find(|(chunk_id, _)| chunk_id == id)
        .map(|(_, contents)| *contents)
}

/// Append a chunk whose contents are produced by `write`, filling in its size.
fn write_chunk(
    buffer: &mut Vec<u8>,
    id: &[u8; 4],
    endianness: Endianness,
    write: impl FnOnce(&mut Vec<u8>),
) -> Result<(), AudioFileError> {
    buffer.extend_from_slice(id);
    let size_index = buffer.len();
    set_u32(buffer, 0, endianness);
    write(buffer);
    patch_size(buffer, size_index, endianness)?;
    if buffer.len() % 2 == 1 {
        buffer.push(0);
    }
    Ok(())
}

/// Fill in the size field of the outer RIFF/FORM header.
fn finish_file(buffer: &mut [u8], endianness: Endianness) -> Result<(), AudioFileError> {
    patch_size(buffer, 4, endianness)
}

/// Store the number of bytes following the size field at `index` into it.
fn patch_size(
    buffer: &mut [u8],
    index: usize,
    endianness: Endianness,
) -> Result<(), AudioFileError> {
    let size = u32::try_from(buffer.len() - index - 4)
        .map_err(|_| AudioFileError::Unsupported("WAV and AIFF files are limited to 4 GiB"))?;
    let bytes = match endianness {
        Endianness::Big => size.to_be_bytes(),
        Endianness::Little => size.to_le_bytes(),
    };
    buffer[index..index + 4].copy_from_slice(&bytes);
    Ok(())
}

fn read_xml_chunk(chunks: &[Chunk<'_>]) -> String {
    find_chunk(chunks, b"iXML")
        .and_then(|chunk| std::str::from_utf8(chunk).ok())
        .unwrap_or_default()
        .to_string()
}

macro_rules! byte_helpers {
    ($type:ty, $get:ident, $set:ident) => {
        /// Read a number at `start`, which must be in bounds.
        #[inline]
        fn $get(buffer: &[u8], start: usize, endianness: Endianness) -> $type {
            let mut bytes = [0; size_of::<$type>()];
            bytes.copy_from_slice(&buffer[start..start + size_of::<$type>()]);
            match endianness {
                Endianness::Big => <$type>::from_be_bytes(bytes),
                Endianness::Little => <$type>::from_le_bytes(bytes),
            }
        }

        /// Append a number.
        #[inline]
        fn $set(buffer: &mut Vec<u8>, data: $type, endianness: Endianness) {
            buffer.extend_from_slice(&match endianness {
                Endianness::Big => data.to_be_bytes(),
                Endianness::Little => data.to_le_bytes(),
            });
        }
    };
}
byte_helpers!(u16, get_u16, set_u16);
byte_helpers!(u32, get_u32, set_u32);
byte_helpers!(u64, get_u64, set_u64);

// ==========================================
// BWF Reading Helper Functions
// ==========================================

/// Size of the fixed part of a bext chunk (EBU Tech 3285).
const BEXT_FIXED_SIZE: usize = 602;

/// Read a fixed-length string from buffer, up to its first null byte.
fn read_fixed_string(bytes: &[u8]) -> String {
    let len = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..len]).into_owned()
}

/// Write a fixed-length string to buffer, padding with null bytes.
fn write_fixed_string(buffer: &mut Vec<u8>, string: &str, len: usize) {
    // Cut between characters, never inside one.
    let mut write_len = string.len().min(len);
    while !string.is_char_boundary(write_len) {
        write_len -= 1;
    }
    let end = buffer.len() + len;
    buffer.extend_from_slice(&string.as_bytes()[..write_len]);
    buffer.resize(end, 0);
}

/// Read the contents of a BWF bext chunk.
fn read_bext_chunk(chunk: &[u8]) -> Option<BextChunk> {
    if chunk.len() < BEXT_FIXED_SIZE {
        return None;
    }
    let mut bext = BextChunk::new();

    // Fixed-size fields according to EBU Tech 3285
    bext.description = read_fixed_string(&chunk[..256]);
    bext.originator = read_fixed_string(&chunk[256..288]);
    bext.originator_reference = read_fixed_string(&chunk[288..320]);
    bext.origination_date = read_fixed_string(&chunk[320..330]);
    bext.origination_time = read_fixed_string(&chunk[330..338]);
    bext.time_reference = get_u64(chunk, 338, Endianness::Little);
    bext.version = get_u16(chunk, 346, Endianness::Little);
    bext.umid.copy_from_slice(&chunk[348..412]);

    // Loudness values (BWF version 2)
    if bext.version >= 2 {
        bext.loudness_value = get_u16(chunk, 412, Endianness::Little).cast_signed();
        bext.loudness_range = get_u16(chunk, 414, Endianness::Little).cast_signed();
        bext.max_true_peak_level = get_u16(chunk, 416, Endianness::Little).cast_signed();
        bext.max_momentary_loudness = get_u16(chunk, 418, Endianness::Little).cast_signed();
        bext.max_short_term_loudness = get_u16(chunk, 420, Endianness::Little).cast_signed();
    }

    // Coding history follows 180 reserved bytes
    bext.coding_history = read_fixed_string(&chunk[BEXT_FIXED_SIZE..]);
    Some(bext)
}

/// Read the contents of a cue chunk (markers).
fn read_cue_chunk(chunk: &[u8]) -> Vec<Marker> {
    chunk
        .get(4..) // Number of cue points, implied by the chunk size
        .unwrap_or_default()
        .as_chunks::<24>()
        .0
        .iter()
        .map(|cue| {
            // The sample offset is what other programs go by. Files that
            // leave it at 0 carry the position in the second field.
            let position = get_u32(cue, 4, Endianness::Little);
            let sample_offset = get_u32(cue, 20, Endianness::Little);
            Marker {
                id: get_u32(cue, 0, Endianness::Little),
                position: if sample_offset > 0 {
                    sample_offset
                } else {
                    position
                } as u64,
                label: String::new(),
            }
        })
        .collect()
}

/// Read marker labels from the contents of a LIST chunk, if it is an adtl list.
fn read_marker_labels(chunk: &[u8], markers: &mut [Marker]) {
    let Some(mut rest) = chunk.strip_prefix(b"adtl") else {
        return;
    };
    while rest.len() >= 12 {
        let size = get_u32(rest, 4, Endianness::Little) as usize;
        let Some(contents) = rest[8..].get(..size) else {
            return;
        };
        if &rest[..4] == b"labl" && size >= 4 {
            let cue_id = get_u32(contents, 0, Endianness::Little);
            if let Some(marker) = markers.iter_mut().find(|m| m.id == cue_id) {
                marker.label = read_fixed_string(&contents[4..]);
            }
        }
        rest = rest.get(8 + size + size % 2..).unwrap_or_default();
    }
}

/// Read tempo information from the contents of an acid chunk.
fn read_acid_chunk(chunk: &[u8]) -> Option<TempoInfo> {
    // acid chunk structure:
    // 4 bytes: type flags
    // 2 bytes: root note
    // 2 bytes: unknown
    // 4 bytes: unknown
    // 4 bytes: num beats
    // 2 bytes: meter denominator
    // 2 bytes: meter numerator
    // 4 bytes: tempo (float)
    if chunk.len() < 24 {
        return None;
    }

    let tempo = f32::from_bits(get_u32(chunk, 20, Endianness::Little));
    if !(tempo > 0.0 && tempo < 1000.0) {
        return None;
    }
    let or_four = |value: u16| if value > 0 { value as u8 } else { 4 };
    Some(TempoInfo {
        bpm: tempo,
        time_sig_numerator: or_four(get_u16(chunk, 18, Endianness::Little)),
        time_sig_denominator: or_four(get_u16(chunk, 16, Endianness::Little)),
        position: 0, // acid chunk doesn't store position, default to file start
    })
}

// ==========================================
// BWF Writing Helper Functions
// ==========================================

/// Write the contents of a BWF bext chunk.
fn write_bext_chunk(buffer: &mut Vec<u8>, bext: &BextChunk) {
    // Fixed-size fields according to EBU Tech 3285
    write_fixed_string(buffer, &bext.description, 256);
    write_fixed_string(buffer, &bext.originator, 32);
    write_fixed_string(buffer, &bext.originator_reference, 32);
    write_fixed_string(buffer, &bext.origination_date, 10);
    write_fixed_string(buffer, &bext.origination_time, 8);
    set_u64(buffer, bext.time_reference, Endianness::Little);
    set_u16(buffer, bext.version, Endianness::Little);
    buffer.extend_from_slice(&bext.umid);

    for loudness in [
        bext.loudness_value,
        bext.loudness_range,
        bext.max_true_peak_level,
        bext.max_momentary_loudness,
        bext.max_short_term_loudness,
    ] {
        set_u16(buffer, loudness.cast_unsigned(), Endianness::Little);
    }
    buffer.extend_from_slice(&[0; 180]); // Reserved
    buffer.extend_from_slice(bext.coding_history.as_bytes());
}

/// Write the contents of a cue chunk (markers).
fn write_cue_chunk(buffer: &mut Vec<u8>, markers: &[Marker]) {
    set_u32(buffer, markers.len() as u32, Endianness::Little);
    for marker in markers {
        set_u32(buffer, marker.id, Endianness::Little);
        set_u32(buffer, marker.position as u32, Endianness::Little);
        buffer.extend_from_slice(b"data"); // Data chunk ID
        set_u32(buffer, 0, Endianness::Little); // Chunk start
        set_u32(buffer, 0, Endianness::Little); // Block start
        set_u32(buffer, marker.position as u32, Endianness::Little); // Sample offset
    }
}

/// Write the contents of a LIST/adtl chunk (marker labels).
fn write_marker_labels(buffer: &mut Vec<u8>, markers: &[Marker]) {
    buffer.extend_from_slice(b"adtl");
    for marker in markers.iter().filter(|marker| !marker.label.is_empty()) {
        let label_len = marker.label.len() + 1; // +1 for null terminator
        buffer.extend_from_slice(b"labl");
        set_u32(buffer, (4 + label_len) as u32, Endianness::Little);
        set_u32(buffer, marker.id, Endianness::Little);
        buffer.extend_from_slice(marker.label.as_bytes());
        buffer.push(0);
        if label_len % 2 == 1 {
            buffer.push(0);
        }
    }
}

/// Write the contents of an acid chunk (tempo).
fn write_acid_chunk(
    buffer: &mut Vec<u8>,
    tempo: &TempoInfo,
    num_samples: usize,
    sample_rate: usize,
) {
    // Type flags - 0x01 = one-shot, 0x02 = root note valid, etc.
    set_u32(buffer, 0, Endianness::Little);
    set_u16(buffer, 60, Endianness::Little); // Root note (middle C)
    set_u16(buffer, 0, Endianness::Little); // Unknown
    set_u32(buffer, 0, Endianness::Little); // Unknown

    // Number of beats
    let duration_seconds = num_samples as f64 / sample_rate as f64;
    let num_beats = (duration_seconds * tempo.bpm as f64 / 60.0) as u32;
    set_u32(buffer, num_beats, Endianness::Little);

    set_u16(
        buffer,
        tempo.time_sig_denominator as u16,
        Endianness::Little,
    );
    set_u16(buffer, tempo.time_sig_numerator as u16, Endianness::Little);
    set_u32(buffer, tempo.bpm.to_bits(), Endianness::Little);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_file(channels: usize, samples: usize) -> AudioFile {
        let mut audio = AudioFile::new(channels, samples);
        for channel in 0..channels {
            for (index, sample) in audio.channel_mut(channel).unwrap().iter_mut().enumerate() {
                *sample = (index as f32 * 0.05 + channel as f32).sin();
            }
        }
        audio
    }

    fn assert_close(actual: &AudioFile, expected: &AudioFile, tolerance: f32) {
        assert_eq!(actual.num_channel(), expected.num_channel());
        assert_eq!(actual.num_sample(), expected.num_sample());
        for (a, b) in actual.audio_buffer.iter().zip(&expected.audio_buffer) {
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() <= tolerance, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn every_format_and_bit_depth_round_trips() {
        for format in [FileFormat::Wav, FileFormat::Aiff] {
            // 3 channels of 101 samples make the 8 and 24-bit data odd-sized.
            for channels in [1, 2, 3] {
                for bit_depth in [8, 16, 24, 32] {
                    let mut audio = test_file(channels, 101);
                    audio.set_bit_depth(bit_depth);
                    audio.set_sample_rate(48_000);
                    audio.xml_chunk = String::from("<BWFXML/>");

                    let bytes = audio.to_bytes(format).unwrap();
                    assert_eq!(bytes.len() % 2, 0);
                    let mut loaded = AudioFile::default();
                    loaded.try_load_bytes(&bytes).unwrap();

                    assert_eq!(loaded.format(), format);
                    assert_eq!(loaded.bit_depth(), bit_depth);
                    assert_eq!(loaded.sample_rate(), 48_000);
                    assert_eq!(loaded.xml_chunk, audio.xml_chunk);
                    let step = 1.0 / (1u64 << (bit_depth.min(24) - 1)) as f32;
                    assert_close(&loaded, &audio, step);

                    // Loading and saving again must not change a single bit.
                    assert_eq!(loaded.to_bytes(format).unwrap(), bytes);
                }
            }
        }
    }

    #[test]
    fn reads_reference_pcm_bytes() {
        // Written out by hand so a mistake shared by reader and writer shows.
        let mut wav = b"RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
        wav.extend_from_slice(b"\x44\xac\0\0\x88\x58\x01\0\x02\0\x10\0data\x08\0\0\0");
        wav.extend_from_slice(&[0, 0, 0xFF, 0x7F, 0x01, 0x80, 0x00, 0x40]);
        let mut audio = AudioFile::default();
        audio.try_load_bytes(&wav).unwrap();
        assert_eq!(audio.sample_rate(), 44_100);
        assert_eq!(audio.channel(0).unwrap()[..3], [0.0, 1.0, -1.0]);
        assert!((audio.get_sample(0, 3).unwrap() - 0.5).abs() < 1e-4);
    }

    #[test]
    fn eight_bit_wav_is_unsigned() {
        let mut audio = AudioFile::new(1, 3);
        audio.set_bit_depth(8);
        audio.set_sample(0, 1, 1.0);
        audio.set_sample(0, 2, -1.0);
        let wav = audio.to_bytes(FileFormat::Wav).unwrap();
        assert_eq!(wav[44..47], [128, 255, 1]);
        let aiff = audio.to_bytes(FileFormat::Aiff).unwrap();
        assert_eq!(aiff[54..57], [0, 127, 129]);
    }

    #[test]
    fn float_wav_keeps_samples_above_full_scale() {
        let mut audio = AudioFile::new(1, 2);
        audio.set_bit_depth(32);
        audio.set_float(true);
        audio.set_sample(0, 0, 1.5);
        audio.set_sample(0, 1, 1e-9);
        let mut loaded = AudioFile::default();
        loaded
            .try_load_bytes(&audio.to_bytes(FileFormat::Wav).unwrap())
            .unwrap();
        assert!(loaded.is_float());
        assert_eq!(loaded.channel(0), audio.channel(0));
    }

    #[test]
    fn aiff_sample_rates_use_extended_precision() {
        assert_eq!(
            write_extended(44_100),
            [0x40, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0]
        );
        for rate in [1, 8_000, 11_025, 44_100, 48_000, 96_000, 192_000, 5_644_800] {
            assert_eq!(read_extended(write_extended(rate)), rate);
        }
    }

    #[test]
    fn g711_decodes_reference_values() {
        assert_eq!(decode_mulaw(0xFF), 0.0);
        assert_eq!(decode_mulaw(0x80), 32_124.0 / 32_768.0);
        assert_eq!(decode_mulaw(0x00), -32_124.0 / 32_768.0);
        assert_eq!(decode_alaw(0xD5), 8.0 / 32_768.0);
        assert_eq!(decode_alaw(0xAA), 32_256.0 / 32_768.0);
        assert_eq!(decode_alaw(0x2A), -32_256.0 / 32_768.0);
    }

    #[test]
    fn bwf_metadata_round_trips() {
        let mut audio = test_file(2, 64);
        let mut bext = BextChunk::with_description("Description", "Originator");
        bext.set_datetime("2026-01-02", "03:04:05");
        bext.time_reference = 0x1_2345_6789;
        bext.loudness_value = -2300;
        bext.coding_history = String::from("A=PCM"); // Odd length needs padding
        audio.add_marker(Marker::new(10, "Verse"));
        audio.add_marker(Marker::new(20, "Hook"));
        audio.add_marker(Marker::new(0, ""));
        audio.set_tempo_with_time_sig(93.5, 6, 8);

        let mut loaded = AudioFile::default();
        loaded
            .try_load_bytes(&audio.encode_wav(Some(&bext)).unwrap())
            .unwrap();
        let read = loaded.bext().unwrap();
        assert_eq!(read.description, "Description");
        assert_eq!(read.originator, "Originator");
        assert_eq!(read.origination_date, "2026-01-02");
        assert_eq!(read.origination_time, "03:04:05");
        assert_eq!(read.time_reference, bext.time_reference);
        assert_eq!(read.loudness_value, -2300);
        assert_eq!(read.coding_history, "A=PCM");
        let markers: Vec<_> = loaded
            .markers()
            .iter()
            .map(|m| (m.position, m.label.as_str()))
            .collect();
        assert_eq!(markers, [(0, ""), (10, "Verse"), (20, "Hook")]);
        let tempo = loaded.tempo().unwrap();
        assert_eq!(tempo.bpm, 93.5);
        assert_eq!(
            (tempo.time_sig_numerator, tempo.time_sig_denominator),
            (6, 8)
        );
    }

    #[test]
    fn damaged_files_are_errors_and_keep_the_audio() {
        let audio = test_file(2, 50);
        for format in [FileFormat::Wav, FileFormat::Aiff] {
            let bytes = audio.to_bytes(format).unwrap();
            let mut target = audio.clone();
            for len in 0..bytes.len() {
                assert!(target.try_load_bytes(&bytes[..len]).is_err(), "{len} bytes");
                assert_eq!(target.format(), FileFormat::None);
                assert_eq!(target.num_sample(), 50);
            }
        }
    }

    #[test]
    fn streamed_wav_reads_to_the_end_of_the_file() {
        let audio = test_file(1, 50);
        let mut bytes = audio.to_bytes(FileFormat::Wav).unwrap();
        bytes[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut loaded = AudioFile::default();
        loaded.try_load_bytes(&bytes).unwrap();
        assert_eq!(loaded.num_sample(), 50);
    }

    #[test]
    fn unsupported_bit_depth_is_an_error() {
        let mut audio = test_file(1, 4);
        audio.set_bit_depth(12);
        assert!(audio.to_bytes(FileFormat::Wav).is_err());
        assert!(audio.to_bytes(FileFormat::Aiff).is_err());
    }

    #[test]
    fn dates_are_converted_from_days() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(11_017), (2000, 3, 1));
        assert_eq!(civil_from_days(20_453), (2025, 12, 31));
    }
}
