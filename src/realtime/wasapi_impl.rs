//! WASAPI backend for Windows.
//!
//! Uses event-driven shared-mode `IAudioClient` streams — the same
//! mechanism upstream RtAudio's `RtApiWasapi` uses. All COM interaction
//! (device activation, stream initialization, and the render/capture loop)
//! happens on one dedicated MTA thread per open stream, so no COM interface
//! pointer ever needs to cross a thread boundary; control calls from
//! `Realtime` communicate with that thread over a small command channel.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};

use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Media::Audio::*;
use windows::Win32::Media::Multimedia::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
use windows::Win32::System::Com::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::Win32::System::Variant::VT_LPWSTR;
use windows::core::PCWSTR;

use super::{
    AudioCallback, Backend, DeviceInfo, MKAudioError, MKAudioResult, SampleFormat, SharedStream,
    StreamOptions, StreamParameters, StreamState, StreamStatus,
};

fn check<T>(result: windows::core::Result<T>, what: &str) -> MKAudioResult<T> {
    result.map_err(|e| MKAudioError::DriverError(format!("{} failed ({})", what, e)))
}

thread_local! { static COM_INITIALIZED : std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// Ensure COM is initialized (MTA) on the calling thread. Deliberately never
/// paired with `CoUninitialize` - the apartment is released when the thread
/// exits, matching common practice for library code that doesn't own the
/// calling thread's lifetime.
fn ensure_com_initialized() {
    COM_INITIALIZED.with(|flag| {
        if !flag.get() {
            unsafe {
                let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            }
            flag.set(true);
        }
    });
}

fn device_key(id_str: &str) -> usize {
    let mut hasher = DefaultHasher::new();
    id_str.hash(&mut hasher);
    (hasher.finish() & 0x7fff_ffff_ffff_ffff) as usize
}

fn device_friendly_name(device: &IMMDevice) -> String {
    unsafe {
        let Ok(store) = device.OpenPropertyStore(STGM_READ) else {
            return String::new();
        };
        let Ok(mut variant) = store.GetValue(&PKEY_Device_FriendlyName) else {
            return String::new();
        };

        let name = if variant.Anonymous.Anonymous.vt == VT_LPWSTR {
            variant
                .Anonymous
                .Anonymous
                .Anonymous
                .pwszVal
                .to_string()
                .unwrap_or_default()
        } else {
            String::new()
        };

        let _ = PropVariantClear(&mut variant);
        name
    }
}

/// Native channel count and sample rate for a device, taken from its mix format.
fn device_mix_format(device: &IMMDevice) -> (usize, usize) {
    unsafe {
        let Ok(client): windows::core::Result<IAudioClient> = device.Activate(CLSCTX_ALL, None)
        else {
            return (0, 44100);
        };
        let Ok(format_ptr) = client.GetMixFormat() else {
            return (0, 44100);
        };
        let channels = (*format_ptr).nChannels as usize;
        let sample_rate = (*format_ptr).nSamplesPerSec as usize;
        windows::Win32::System::Com::CoTaskMemFree(Some(format_ptr as *const core::ffi::c_void));
        (channels, sample_rate)
    }
}

struct EnumeratedDevice {
    key: usize,
    id_str: String,
    flow: EDataFlow,
}

fn enumerate_all(enumerator: &IMMDeviceEnumerator) -> Vec<EnumeratedDevice> {
    let mut devices = Vec::new();

    for &flow in &[eRender, eCapture] {
        let Ok(collection) = (unsafe { enumerator.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE) })
        else {
            continue;
        };
        let Ok(count) = (unsafe { collection.GetCount() }) else {
            continue;
        };

        for i in 0..count {
            let Ok(device) = (unsafe { collection.Item(i) }) else {
                continue;
            };
            let Ok(id_pwstr) = (unsafe { device.GetId() }) else {
                continue;
            };
            let Ok(id_str) = (unsafe { id_pwstr.to_string() }) else {
                continue;
            };
            devices.push(EnumeratedDevice {
                key: device_key(&id_str),
                id_str,
                flow,
            });
        }
    }

    devices
}

fn create_enumerator() -> windows::core::Result<IMMDeviceEnumerator> {
    unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
}

/// Key of the system's default device for playback or recording.
fn default_device(enumerator: &IMMDeviceEnumerator, flow: EDataFlow) -> Option<usize> {
    unsafe {
        let device = enumerator.GetDefaultAudioEndpoint(flow, eConsole).ok()?;
        let id = device.GetId().ok()?.to_string().ok()?;
        Some(device_key(&id))
    }
}

fn find_device(
    enumerator: &IMMDeviceEnumerator,
    key: usize,
) -> MKAudioResult<(IMMDevice, EDataFlow)> {
    for entry in enumerate_all(enumerator) {
        if entry.key == key {
            let id_wide: Vec<u16> = entry
                .id_str
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let device = check(
                unsafe { enumerator.GetDevice(PCWSTR::from_raw(id_wide.as_ptr())) },
                "GetDevice",
            )?;
            return Ok((device, entry.flow));
        }
    }
    Err(MKAudioError::InvalidDevice(format!(
        "Device {} not found",
        key
    )))
}

fn make_waveformat(sample_rate: usize, channels: usize) -> WAVEFORMATEXTENSIBLE {
    let bytes_per_frame = (channels * std::mem::size_of::<f32>()) as u16;
    let bits_per_sample = 8 * std::mem::size_of::<f32>() as u16;
    WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: 0xFFFE, // WAVE_FORMAT_EXTENSIBLE
            nChannels: channels as u16,
            nSamplesPerSec: sample_rate as u32,
            nAvgBytesPerSec: (sample_rate * channels * std::mem::size_of::<f32>()) as u32,
            nBlockAlign: bytes_per_frame,
            wBitsPerSample: bits_per_sample,
            cbSize: 22,
        },
        Samples: WAVEFORMATEXTENSIBLE_0 {
            wValidBitsPerSample: bits_per_sample,
        },
        dwChannelMask: 0,
        SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

/// An initialized shared-mode client and the event it signals for every buffer.
struct Stream {
    client: IAudioClient,
    event: HANDLE,
    channels: usize,
}

impl Stream {
    fn open(
        device: &IMMDevice,
        sample_rate: usize,
        buffer_frames: usize,
        channels: usize,
    ) -> windows::core::Result<Self> {
        unsafe {
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            let format = make_waveformat(sample_rate, channels);
            let hns_duration = (buffer_frames as i64 * 10_000_000) / sample_rate as i64;
            client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                hns_duration,
                0,
                &format.Format,
                None,
            )?;

            // Owned by `stream` from here on, so it is closed on any error.
            let event = CreateEventW(None, false, false, PCWSTR::null())?;
            let stream = Self {
                client,
                event,
                channels,
            };
            stream.client.SetEventHandle(event)?;
            Ok(stream)
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

struct RenderResources {
    render: IAudioRenderClient,
    buffer_frames: u32,
    stream: Stream,
}
struct CaptureResources {
    capture: IAudioCaptureClient,
    stream: Stream,
}

/// Leaves the thread's COM apartment when dropped. Declare it before any COM
/// object, so that it is dropped after them.
struct ComApartment;

impl Drop for ComApartment {
    fn drop(&mut self) {
        unsafe {
            CoUninitialize();
        }
    }
}

enum ThreadCommand {
    Start,
    Stop,
    Shutdown,
}

struct ThreadSetup {
    output_device_key: Option<usize>,
    output_channels: usize,
    input_device_key: Option<usize>,
    input_channels: usize,
    sample_rate: usize,
    buffer_frames: usize,
}

fn audio_thread(
    setup: ThreadSetup,
    shared: Arc<SharedStream>,
    cmd_rx: Receiver<ThreadCommand>,
    setup_tx: Sender<MKAudioResult<usize>>,
) {
    ensure_com_initialized();
    let _apartment = ComApartment;

    let build = || -> windows::core::Result<(Option<RenderResources>, Option<CaptureResources>)> {
        let enumerator = create_enumerator()?;

        let open = |key: usize, channels: usize| {
            let (device, _) = find_device(&enumerator, key)
                .map_err(|_| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
            Stream::open(&device, setup.sample_rate, setup.buffer_frames, channels)
        };

        let render = if let Some(key) = setup.output_device_key {
            let stream = open(key, setup.output_channels)?;
            Some(RenderResources {
                render: unsafe { stream.client.GetService()? },
                buffer_frames: unsafe { stream.client.GetBufferSize()? },
                stream,
            })
        } else {
            None
        };

        let capture = if let Some(key) = setup.input_device_key {
            let stream = open(key, setup.input_channels)?;
            Some(CaptureResources {
                capture: unsafe { stream.client.GetService()? },
                stream,
            })
        } else {
            None
        };

        Ok((render, capture))
    };

    let (render, capture) = match build() {
        Ok(v) => v,
        Err(e) => {
            let _ = setup_tx.send(Err(MKAudioError::DriverError(format!(
                "WASAPI stream setup failed: {}",
                e
            ))));
            return;
        }
    };

    let actual_frames = render
        .as_ref()
        .map(|r| r.buffer_frames as usize)
        .unwrap_or(setup.buffer_frames);
    if setup_tx.send(Ok(actual_frames)).is_err() {
        return;
    }

    let clients = || {
        let render = render.as_ref().map(|r| &r.stream.client);
        let capture = capture.as_ref().map(|c| &c.stream.client);
        render.into_iter().chain(capture)
    };

    // Block until the first Start command (or an early shutdown/close).
    loop {
        match cmd_rx.recv() {
            Ok(ThreadCommand::Start) => break,
            Ok(ThreadCommand::Shutdown) | Err(_) => {
                return;
            }
            Ok(ThreadCommand::Stop) => continue,
        }
    }

    for client in clients() {
        let _ = unsafe { client.Start() };
    }

    let input_channels = capture.as_ref().map(|c| c.stream.channels).unwrap_or(0);
    // Captured samples waiting for the callback, and the block handed to it.
    let mut input_ring: Vec<f32> = Vec::new();
    let mut input_block: Vec<f32> = Vec::new();

    'main: loop {
        loop {
            match cmd_rx.try_recv() {
                Ok(ThreadCommand::Stop) => {
                    for client in clients() {
                        let _ = unsafe { client.Stop() };
                    }

                    loop {
                        match cmd_rx.recv() {
                            Ok(ThreadCommand::Start) => {
                                for client in clients() {
                                    let _ = unsafe { client.Start() };
                                }
                                break;
                            }
                            Ok(ThreadCommand::Shutdown) | Err(_) => break 'main,
                            Ok(ThreadCommand::Stop) => continue,
                        }
                    }
                }
                Ok(ThreadCommand::Shutdown) => break 'main,
                Ok(ThreadCommand::Start) => {}
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => break 'main,
            }
        }

        // Drain any available capture packets into the input ring buffer.
        if let Some(c) = &capture {
            unsafe {
                loop {
                    let next = c.capture.GetNextPacketSize().unwrap_or(0);
                    if next == 0 {
                        break;
                    }

                    let mut data_ptr: *mut u8 = std::ptr::null_mut();
                    let mut frames_available = 0u32;
                    let mut flags = 0u32;
                    if c.capture
                        .GetBuffer(&mut data_ptr, &mut frames_available, &mut flags, None, None)
                        .is_err()
                    {
                        break;
                    }

                    let count = frames_available as usize * c.stream.channels;
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0 {
                        input_ring.extend(std::iter::repeat_n(0.0, count));
                    } else {
                        let src = std::slice::from_raw_parts(data_ptr as *const f32, count);
                        input_ring.extend_from_slice(src);
                    }

                    let _ = c.capture.ReleaseBuffer(frames_available);
                }
            }
        }

        if let Some(r) = &render {
            unsafe {
                let padding = r.stream.client.GetCurrentPadding().unwrap_or(0);
                let available = r.buffer_frames.saturating_sub(padding);
                if available == 0 {
                    let _ = WaitForSingleObject(r.stream.event, 20);
                    continue;
                }

                let Ok(out_ptr) = r.render.GetBuffer(available) else {
                    continue;
                };
                let frames = available as usize;
                let out_slice =
                    std::slice::from_raw_parts_mut(out_ptr as *mut f32, frames * r.stream.channels);

                let needed_in = frames * input_channels;
                input_block.clear();
                if input_ring.len() >= needed_in {
                    input_block.extend(input_ring.drain(..needed_in));
                } else {
                    input_block.resize(needed_in, 0.0);
                }
                shared.render(out_slice, &input_block, frames, StreamStatus::default());

                let _ = r.render.ReleaseBuffer(available, 0);
                let _ = WaitForSingleObject(r.stream.event, 2000);
            }
        } else if let Some(c) = &capture {
            let chunk_frames = setup.buffer_frames;
            let needed = chunk_frames * input_channels;
            if input_ring.len() >= needed {
                input_block.clear();
                input_block.extend(input_ring.drain(..needed));
                shared.render(&mut [], &input_block, chunk_frames, StreamStatus::default());
            } else {
                unsafe {
                    let _ = WaitForSingleObject(c.stream.event, 20);
                }
            }
        }
    }

    for client in clients() {
        let _ = unsafe { client.Stop() };
    }
}

struct StreamHandle {
    cmd_tx: Sender<ThreadCommand>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

pub(crate) struct WasapiBackend {
    state: StreamState,
    handle: Option<StreamHandle>,
    shared: Arc<SharedStream>,
    buffer_frames: usize,
    number_of_buffers: usize,
}

impl WasapiBackend {
    pub fn new() -> Self {
        Self {
            state: StreamState::Closed,
            handle: None,
            shared: Arc::new(SharedStream::default()),
            buffer_frames: 256,
            number_of_buffers: 2,
        }
    }
}

impl Backend for WasapiBackend {
    fn device_ids(&self) -> Vec<usize> {
        ensure_com_initialized();
        let Ok(enumerator) = create_enumerator() else {
            return Vec::new();
        };
        enumerate_all(&enumerator)
            .into_iter()
            .map(|d| d.key)
            .collect()
    }

    fn device_info(&self, device_id: usize) -> MKAudioResult<DeviceInfo> {
        ensure_com_initialized();
        let enumerator = check(create_enumerator(), "CoCreateInstance(MMDeviceEnumerator)")?;
        let (device, flow) = find_device(&enumerator, device_id)?;

        let name = device_friendly_name(&device);
        let (channels, sample_rate) = device_mix_format(&device);
        let is_output = flow == eRender;

        Ok(DeviceInfo {
            id: device_id,
            name,
            output_channels: if is_output { channels } else { 0 },
            input_channels: if !is_output { channels } else { 0 },
            duplex_channels: 0,
            is_default_output: default_device(&enumerator, eRender) == Some(device_id),
            is_default_input: default_device(&enumerator, eCapture) == Some(device_id),
            sample_rates: vec![sample_rate],
            preferred_sample_rate: sample_rate,
            native_formats: vec![SampleFormat::Float32],
        })
    }

    fn default_output_device(&self) -> usize {
        ensure_com_initialized();
        create_enumerator()
            .ok()
            .and_then(|enumerator| default_device(&enumerator, eRender))
            .unwrap_or(0)
    }

    fn default_input_device(&self) -> usize {
        ensure_com_initialized();
        create_enumerator()
            .ok()
            .and_then(|enumerator| default_device(&enumerator, eCapture))
            .unwrap_or(0)
    }

    fn open_stream(
        &mut self,
        output_params: Option<&StreamParameters>,
        input_params: Option<&StreamParameters>,
        sample_rate: usize,
        buffer_frames: usize,
        callback: AudioCallback,
        options: &StreamOptions,
    ) -> MKAudioResult<usize> {
        if self.state != StreamState::Closed {
            return Err(MKAudioError::InvalidUse("Stream is already open".into()));
        }

        let setup = ThreadSetup {
            output_device_key: output_params.map(|p| p.device_id),
            output_channels: output_params.map(|p| p.num_channels).unwrap_or(0),
            input_device_key: input_params.map(|p| p.device_id),
            input_channels: input_params.map(|p| p.num_channels).unwrap_or(0),
            sample_rate,
            buffer_frames,
        };

        let (cmd_tx, cmd_rx) = channel::<ThreadCommand>();
        let (setup_tx, setup_rx) = channel::<MKAudioResult<usize>>();

        let shared = self.shared.clone();
        shared.open(callback, sample_rate);

        let join_handle = std::thread::spawn(move || audio_thread(setup, shared, cmd_rx, setup_tx));

        let actual_frames = match setup_rx.recv() {
            Ok(Ok(frames)) => frames,
            Ok(Err(e)) => {
                let _ = join_handle.join();
                self.shared.close();
                return Err(e);
            }
            Err(_) => {
                let _ = join_handle.join();
                self.shared.close();
                return Err(MKAudioError::DriverError(
                    "WASAPI setup thread exited unexpectedly".into(),
                ));
            }
        };

        self.handle = Some(StreamHandle {
            cmd_tx,
            join_handle: Some(join_handle),
        });
        self.buffer_frames = actual_frames;
        self.number_of_buffers = options.number_of_buffers.max(2);
        self.state = StreamState::Stopped;

        Ok(actual_frames)
    }

    fn start(&mut self) -> MKAudioResult<()> {
        if self.state == StreamState::Closed {
            return Err(MKAudioError::InvalidUse("Stream is not open".into()));
        }
        if self.state == StreamState::Running {
            return Err(MKAudioError::InvalidUse("Stream is already running".into()));
        }

        self.shared.set_running(true);
        if let Some(handle) = &self.handle {
            let _ = handle.cmd_tx.send(ThreadCommand::Start);
        }
        self.state = StreamState::Running;
        Ok(())
    }

    fn stop(&mut self) -> MKAudioResult<()> {
        if self.state != StreamState::Running {
            return Err(MKAudioError::InvalidUse("Stream is not running".into()));
        }

        self.shared.set_running(false);
        if let Some(handle) = &self.handle {
            let _ = handle.cmd_tx.send(ThreadCommand::Stop);
        }
        self.state = StreamState::Stopped;
        Ok(())
    }

    fn close(&mut self) {
        if self.state == StreamState::Closed {
            return;
        }

        self.shared.set_running(false);
        if let Some(mut handle) = self.handle.take() {
            let _ = handle.cmd_tx.send(ThreadCommand::Shutdown);
            if let Some(join_handle) = handle.join_handle.take() {
                let _ = join_handle.join();
            }
        }

        self.state = StreamState::Closed;
        self.shared.close();
    }

    fn is_running(&self) -> bool {
        self.state == StreamState::Running && self.shared.is_running()
    }

    fn stream_time(&self) -> f32 {
        self.shared.time()
    }

    fn latency_samples(&self) -> usize {
        self.buffer_frames * self.number_of_buffers
    }
}

impl Drop for WasapiBackend {
    fn drop(&mut self) {
        self.close();
    }
}
