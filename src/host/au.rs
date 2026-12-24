//! AUv2 (Audio Unit) hosting backend for macOS.
//!
//! Instantiates real installed Audio Units via the system's AudioComponent
//! registry (`AudioComponentFindNext`/`AudioComponentInstanceNew`) and
//! drives them in a "pull" fashion: `process()` sets up a small render
//! callback context with pointers to the current input buffers, then calls
//! `AudioUnitRender` on the output bus - the AU pulls input through that
//! callback as needed, exactly like a realtime AUHAL host would, just
//! without a hardware clock behind it.
//!
//! Audio is exchanged in **non-interleaved** 32-bit float form (one
//! `AudioBuffer` per channel), matching `AudioIO`'s planar layout directly
//! with no interleave/deinterleave copy, or in 64-bit float form for the AUs
//! that accept nothing else.

use std::ffi::c_void;

use coreaudio_sys::*;

use crate::macos_util::cfstring_to_string;
use crate::processor::AudioIO;

use super::bridge::{ChannelBridge, SampleWidth};
use super::{HostError, HostResult, HostedPlugin, PluginDescriptor, PluginFormat};

fn check(status: OSStatus, what: &str) -> HostResult<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(HostError::InitializationFailed(format!(
            "{} failed (OSStatus {})",
            what, status
        )))
    }
}

fn au_type_name(t: OSType) -> &'static str {
    if t == kAudioUnitType_Effect {
        "Effect"
    } else if t == kAudioUnitType_MusicEffect {
        "MusicEffect"
    } else if t == kAudioUnitType_MusicDevice {
        "Instrument"
    } else if t == kAudioUnitType_Generator {
        "Generator"
    } else if t == kAudioUnitType_Mixer {
        "Mixer"
    } else if t == kAudioUnitType_Panner {
        "Panner"
    } else if t == kAudioUnitType_OfflineEffect {
        "OfflineEffect"
    } else {
        "Unknown"
    }
}

/// Scan the system's AudioComponent registry for installed, hostable Audio Units.
pub fn scan() -> Vec<PluginDescriptor> {
    let mut results = Vec::new();
    let types = [
        kAudioUnitType_Effect,
        kAudioUnitType_MusicEffect,
        kAudioUnitType_MusicDevice,
        kAudioUnitType_Generator,
        kAudioUnitType_Mixer,
        kAudioUnitType_Panner,
        kAudioUnitType_OfflineEffect,
    ];

    for &component_type in &types {
        let wildcard = AudioComponentDescription {
            componentType: component_type,
            componentSubType: 0,
            componentManufacturer: 0,
            componentFlags: 0,
            componentFlagsMask: 0,
        };
        let mut component: AudioComponent = std::ptr::null_mut();

        loop {
            component = unsafe { AudioComponentFindNext(component, &wildcard) };
            if component.is_null() {
                break;
            }

            let mut desc = AudioComponentDescription {
                componentType: 0,
                componentSubType: 0,
                componentManufacturer: 0,
                componentFlags: 0,
                componentFlagsMask: 0,
            };
            if unsafe { AudioComponentGetDescription(component, &mut desc) } != 0 {
                continue;
            }

            let mut name_ref: CFStringRef = std::ptr::null();
            let full_name = if unsafe { AudioComponentCopyName(component, &mut name_ref) } == 0 {
                let s = unsafe { cfstring_to_string(name_ref) };
                if !name_ref.is_null() {
                    unsafe {
                        CFRelease(name_ref as CFTypeRef);
                    }
                }
                s
            } else {
                String::new()
            };

            let (vendor, name) = match full_name.split_once(": ") {
                Some((v, n)) => (v.to_string(), n.to_string()),
                None => (String::new(), full_name),
            };

            results.push(PluginDescriptor {
                format: PluginFormat::Au,
                name,
                vendor,
                path: None,
                category: au_type_name(desc.componentType).to_string(),
                au_component: Some((
                    desc.componentType,
                    desc.componentSubType,
                    desc.componentManufacturer,
                )),
                vst3_class_id: None,
            });
        }
    }

    results
}

fn query_channels(unit: AudioUnit, scope: AudioUnitScope, element: AudioUnitElement) -> usize {
    unsafe {
        let mut asbd: AudioStreamBasicDescription = std::mem::zeroed();
        let mut size = std::mem::size_of::<AudioStreamBasicDescription>() as UInt32;
        let status = AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_StreamFormat as AudioUnitPropertyID,
            scope,
            element,
            &mut asbd as *mut _ as *mut c_void,
            &mut size,
        );
        if status == 0 {
            asbd.mChannelsPerFrame as usize
        } else {
            0
        }
    }
}

fn sample_bytes(width: SampleWidth) -> usize {
    match width {
        SampleWidth::F32 => std::mem::size_of::<f32>(),
        SampleWidth::F64 => std::mem::size_of::<f64>(),
    }
}

fn make_noninterleaved_asbd(
    sample_rate: usize,
    channels: usize,
    width: SampleWidth,
) -> AudioStreamBasicDescription {
    let bytes = sample_bytes(width) as UInt32;
    AudioStreamBasicDescription {
        mSampleRate: sample_rate as Float64,
        mFormatID: kAudioFormatLinearPCM,
        mFormatFlags: kAudioFormatFlagIsFloat
            | kAudioFormatFlagIsPacked
            | kAudioFormatFlagIsNonInterleaved,
        mBytesPerPacket: bytes,
        mFramesPerPacket: 1,
        mBytesPerFrame: bytes,
        mChannelsPerFrame: channels as UInt32,
        mBitsPerChannel: bytes * 8,
        mReserved: 0,
    }
}

/// Try to set the stream format for a scope/element; returns whether the AU accepted it.
fn try_set_format(
    unit: AudioUnit,
    scope: AudioUnitScope,
    element: AudioUnitElement,
    sample_rate: usize,
    channels: usize,
    width: SampleWidth,
) -> bool {
    if channels == 0 {
        return true;
    }
    let asbd = make_noninterleaved_asbd(sample_rate, channels, width);
    unsafe {
        AudioUnitSetProperty(
            unit,
            kAudioUnitProperty_StreamFormat as AudioUnitPropertyID,
            scope,
            element,
            &asbd as *const _ as *const c_void,
            std::mem::size_of::<AudioStreamBasicDescription>() as UInt32,
        ) == 0
    }
}

/// Backing storage sized to hold an `AudioBufferList` with `channels` buffers.
/// Allocated as `u64` words so the (C-flexible-array-member) layout is
/// correctly 8-byte aligned for the pointer fields inside each `AudioBuffer`.
fn alloc_buffer_list_storage(channels: usize) -> Vec<u64> {
    let total_bytes = std::mem::size_of::<AudioBufferList>()
        + channels.saturating_sub(1) * std::mem::size_of::<AudioBuffer>();
    vec![0u64; total_bytes.div_ceil(8)]
}

/// Shared with the input render callback via `inRefCon`: updated right
/// before each `AudioUnitRender` call in `process()` with that call's input
/// channels. `process()` isn't reentrant, so there's no concurrent access to
/// guard against.
struct InputContext {
    channel_ptrs: Vec<*mut c_void>,
    frames: usize,
    bytes_per_sample: usize,
}

unsafe extern "C" fn au_input_proc(
    in_ref_con: *mut c_void,
    _io_action_flags: *mut AudioUnitRenderActionFlags,
    _in_time_stamp: *const AudioTimeStamp,
    _in_bus_number: UInt32,
    in_number_frames: UInt32,
    io_data: *mut AudioBufferList,
) -> OSStatus {
    unsafe {
        let ctx = &*(in_ref_con as *const InputContext);
        let frames = (in_number_frames as usize).min(ctx.frames);
        let byte_len = frames * ctx.bytes_per_sample;

        let num_buffers = (*io_data).mNumberBuffers as usize;
        let buffers = std::ptr::addr_of_mut!((*io_data).mBuffers) as *mut AudioBuffer;

        for i in 0..num_buffers {
            let dst = (*buffers.add(i)).mData as *mut u8;
            if dst.is_null() {
                continue;
            }

            match ctx.channel_ptrs.get(i) {
                Some(src) => std::ptr::copy_nonoverlapping(*src as *const u8, dst, byte_len),
                None => std::ptr::write_bytes(dst, 0, byte_len),
            }
        }

        0
    }
}

pub(super) struct AuHosted {
    unit: AudioUnit,
    input_ctx_ptr: *mut InputContext,
    num_inputs: usize,
    num_outputs: usize,
    name: String,
    vendor: String,
    parameters: Vec<ParameterRef>,
    prepared: bool,
    bridge: Option<ChannelBridge>,
    // Position on the plugin's timeline. AUs skip rendering, and return their
    // last output again, when asked twice for the same time.
    sample_time: Float64,
    output_storage: Vec<u64>,
}

/// A parameter with its native range, which hosts see as 0.0 to 1.0.
struct ParameterRef {
    id: AudioUnitParameterID,
    min: AudioUnitParameterValue,
    max: AudioUnitParameterValue,
}

/// Look up a parameter's description.
fn parameter_info(unit: AudioUnit, id: AudioUnitParameterID) -> Option<AudioUnitParameterInfo> {
    unsafe {
        let mut info: AudioUnitParameterInfo = std::mem::zeroed();
        let mut size = std::mem::size_of::<AudioUnitParameterInfo>() as UInt32;
        let status = AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_ParameterInfo as AudioUnitPropertyID,
            kAudioUnitScope_Global as AudioUnitScope,
            id,
            &mut info as *mut _ as *mut c_void,
            &mut size,
        );
        (status == 0).then_some(info)
    }
}

/// Take a parameter's name out of its description, releasing it if needed.
fn take_parameter_name(info: &AudioUnitParameterInfo) -> String {
    unsafe {
        if info.flags & kAudioUnitParameterFlag_HasCFNameString != 0 && !info.cfNameString.is_null()
        {
            let name = cfstring_to_string(info.cfNameString);
            if info.flags & kAudioUnitParameterFlag_CFNameRelease != 0 {
                CFRelease(info.cfNameString as CFTypeRef);
            }
            name
        } else {
            std::ffi::CStr::from_ptr(info.name.as_ptr())
                .to_string_lossy()
                .into_owned()
        }
    }
}

/// List a unit's global parameters.
fn list_parameters(unit: AudioUnit) -> Vec<ParameterRef> {
    let mut ids: Vec<AudioUnitParameterID>;
    unsafe {
        let mut size: UInt32 = 0;
        if AudioUnitGetPropertyInfo(
            unit,
            kAudioUnitProperty_ParameterList as AudioUnitPropertyID,
            kAudioUnitScope_Global as AudioUnitScope,
            0,
            &mut size,
            std::ptr::null_mut(),
        ) != 0
        {
            return Vec::new();
        }
        ids = vec![0; size as usize / std::mem::size_of::<AudioUnitParameterID>()];
        if AudioUnitGetProperty(
            unit,
            kAudioUnitProperty_ParameterList as AudioUnitPropertyID,
            kAudioUnitScope_Global as AudioUnitScope,
            0,
            ids.as_mut_ptr() as *mut c_void,
            &mut size,
        ) != 0
        {
            return Vec::new();
        }
    }
    ids.into_iter()
        .map(|id| match parameter_info(unit, id) {
            Some(info) => {
                // Releases the name, where the unit handed over ownership.
                take_parameter_name(&info);
                ParameterRef {
                    id,
                    min: info.minValue,
                    max: info.maxValue,
                }
            }
            None => ParameterRef {
                id,
                min: 0.0,
                max: 1.0,
            },
        })
        .collect()
}

// `unit` and `input_ctx_ptr` are only ever touched from whichever thread
// owns this `AuHosted` value (there's no background thread here - unlike
// `realtime::coreaudio_impl`, this host is pulled synchronously by the
// caller of `process()`), so moving the whole struct across threads is safe.
unsafe impl Send for AuHosted {}

impl Drop for AuHosted {
    fn drop(&mut self) {
        unsafe {
            if self.prepared {
                AudioUnitUninitialize(self.unit);
            }
            AudioComponentInstanceDispose(self.unit);
            if !self.input_ctx_ptr.is_null() {
                drop(Box::from_raw(self.input_ctx_ptr));
            }
        }
    }
}

pub(super) fn load(descriptor: &PluginDescriptor) -> HostResult<Box<dyn HostedPlugin>> {
    let (component_type, subtype, manufacturer) = descriptor.au_component.ok_or_else(|| {
        HostError::LoadFailed("AU descriptor is missing its component identity".into())
    })?;

    let desc = AudioComponentDescription {
        componentType: component_type,
        componentSubType: subtype,
        componentManufacturer: manufacturer,
        componentFlags: 0,
        componentFlagsMask: 0,
    };
    let component = unsafe { AudioComponentFindNext(std::ptr::null_mut(), &desc) };
    if component.is_null() {
        return Err(HostError::NotFound(descriptor.name.clone()));
    }

    let mut unit: AudioUnit = std::ptr::null_mut();
    check(
        unsafe { AudioComponentInstanceNew(component, &mut unit) },
        "AudioComponentInstanceNew",
    )?;

    let num_inputs = query_channels(unit, kAudioUnitScope_Input as AudioUnitScope, 0);
    let num_outputs = query_channels(unit, kAudioUnitScope_Output as AudioUnitScope, 0).max(1);

    let input_ctx_ptr = Box::into_raw(Box::new(InputContext {
        channel_ptrs: Vec::with_capacity(num_inputs),
        frames: 0,
        bytes_per_sample: sample_bytes(SampleWidth::F32),
    }));

    Ok(Box::new(AuHosted {
        unit,
        input_ctx_ptr,
        num_inputs,
        num_outputs,
        name: descriptor.name.clone(),
        vendor: descriptor.vendor.clone(),
        // May still be incomplete: refreshed once initialized.
        parameters: list_parameters(unit),
        prepared: false,
        bridge: None,
        sample_time: 0.0,
        output_storage: Vec::new(),
    }))
}

impl HostedPlugin for AuHosted {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn vendor(&self) -> String {
        self.vendor.clone()
    }
    fn num_inputs(&self) -> usize {
        self.num_inputs
    }
    fn num_outputs(&self) -> usize {
        self.num_outputs
    }
    fn num_parameters(&self) -> usize {
        self.parameters.len()
    }

    fn parameter_name(&self, index: usize) -> String {
        self.parameters
            .get(index)
            .and_then(|parameter| parameter_info(self.unit, parameter.id))
            .map(|info| take_parameter_name(&info))
            .unwrap_or_default()
    }

    fn get_parameter(&self, index: usize) -> f32 {
        let Some(parameter) = self.parameters.get(index) else {
            return 0.0;
        };
        let mut value: AudioUnitParameterValue = 0.0;
        let status = unsafe {
            AudioUnitGetParameter(
                self.unit,
                parameter.id,
                kAudioUnitScope_Global as AudioUnitScope,
                0,
                &mut value,
            )
        };
        let range = parameter.max - parameter.min;
        if status == 0 && range > 0.0 {
            ((value - parameter.min) / range).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn set_parameter(&mut self, index: usize, value: f32) {
        let Some(parameter) = self.parameters.get(index) else {
            return;
        };
        let range = parameter.max - parameter.min;
        unsafe {
            AudioUnitSetParameter(
                self.unit,
                parameter.id,
                kAudioUnitScope_Global as AudioUnitScope,
                0,
                parameter.min + value.clamp(0.0, 1.0) * range,
                0,
            );
        }
    }

    fn prepare(&mut self, sample_rate: usize, block_size: usize) -> HostResult<()> {
        if self.prepared {
            unsafe {
                AudioUnitUninitialize(self.unit);
            }
            self.prepared = false;
        }

        // Try 32-bit float first (matches this library's native sample
        // type with no conversion, and is what most third-party AUs
        // actually implement); fall back to 64-bit float.
        let accepts = |width| {
            [
                (kAudioUnitScope_Input, self.num_inputs),
                (kAudioUnitScope_Output, self.num_outputs),
            ]
            .into_iter()
            .all(|(scope, channels)| {
                try_set_format(
                    self.unit,
                    scope as AudioUnitScope,
                    0,
                    sample_rate,
                    channels,
                    width,
                )
            })
        };
        let width = [SampleWidth::F32, SampleWidth::F64]
            .into_iter()
            .find(|&width| accepts(width))
            .ok_or_else(|| {
                HostError::InitializationFailed(
                    "plugin accepts neither 32-bit nor 64-bit non-interleaved float".into(),
                )
            })?;

        unsafe {
            let max_frames = block_size as UInt32;
            check(
                AudioUnitSetProperty(
                    self.unit,
                    kAudioUnitProperty_MaximumFramesPerSlice as AudioUnitPropertyID,
                    kAudioUnitScope_Global as AudioUnitScope,
                    0,
                    &max_frames as *const UInt32 as *const c_void,
                    std::mem::size_of::<UInt32>() as UInt32,
                ),
                "MaximumFramesPerSlice",
            )?;

            if self.num_inputs > 0 {
                let render_callback = AURenderCallbackStruct {
                    inputProc: Some(au_input_proc),
                    inputProcRefCon: self.input_ctx_ptr as *mut c_void,
                };
                check(
                    AudioUnitSetProperty(
                        self.unit,
                        kAudioUnitProperty_SetRenderCallback as AudioUnitPropertyID,
                        kAudioUnitScope_Input as AudioUnitScope,
                        0,
                        &render_callback as *const _ as *const c_void,
                        std::mem::size_of::<AURenderCallbackStruct>() as UInt32,
                    ),
                    "SetRenderCallback",
                )?;
            }

            check(AudioUnitInitialize(self.unit), "AudioUnitInitialize")?;

            (*self.input_ctx_ptr).bytes_per_sample = sample_bytes(width);
        }

        // Parameter list is only guaranteed populated once initialized.
        self.parameters = list_parameters(self.unit);
        self.output_storage = alloc_buffer_list_storage(self.num_outputs);
        self.bridge = Some(ChannelBridge::new(
            width,
            self.num_inputs,
            self.num_outputs,
            block_size,
        ));
        self.prepared = true;
        Ok(())
    }

    fn set_active(&mut self, active: bool) -> HostResult<()> {
        // Best-effort: not every AU implements bypass, so a failure here
        // isn't fatal - `process()` just keeps running the AU either way.
        let bypass: UInt32 = if active { 0 } else { 1 };
        unsafe {
            AudioUnitSetProperty(
                self.unit,
                kAudioUnitProperty_BypassEffect as AudioUnitPropertyID,
                kAudioUnitScope_Global as AudioUnitScope,
                0,
                &bypass as *const UInt32 as *const c_void,
                std::mem::size_of::<UInt32>() as UInt32,
            );
        }
        Ok(())
    }

    fn process(&mut self, audio: &mut AudioIO<'_>) {
        let Some(bridge) = self.bridge.as_mut().filter(|_| self.prepared) else {
            return;
        };
        let bytes_per_sample = sample_bytes(bridge.width());
        let input_ctx_ptr = self.input_ctx_ptr;
        let output_storage = &mut self.output_storage;
        let sample_time = &mut self.sample_time;
        let unit = self.unit;

        bridge.process(audio, |inputs, outputs, frames| unsafe {
            let ctx = &mut *input_ctx_ptr;
            ctx.channel_ptrs.clear();
            ctx.channel_ptrs.extend_from_slice(inputs);
            ctx.frames = frames;

            let list_ptr = output_storage.as_mut_ptr() as *mut AudioBufferList;
            (*list_ptr).mNumberBuffers = outputs.len() as UInt32;
            let buffers = std::ptr::addr_of_mut!((*list_ptr).mBuffers) as *mut AudioBuffer;
            for (i, output) in outputs.iter().enumerate() {
                buffers.add(i).write(AudioBuffer {
                    mNumberChannels: 1,
                    mDataByteSize: (frames * bytes_per_sample) as UInt32,
                    mData: *output,
                });
            }

            let mut flags: AudioUnitRenderActionFlags = 0;
            let mut timestamp: AudioTimeStamp = std::mem::zeroed();
            timestamp.mSampleTime = *sample_time;
            timestamp.mFlags = kAudioTimeStampSampleTimeValid;
            *sample_time += frames as Float64;

            AudioUnitRender(unit, &mut flags, &timestamp, 0, frames as UInt32, list_ptr);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lowpass that comes with macOS.
    fn lowpass() -> Box<dyn HostedPlugin> {
        let descriptor = scan()
            .into_iter()
            .find(|d| {
                d.au_component
                    == Some((
                        kAudioUnitType_Effect,
                        kAudioUnitSubType_LowPassFilter,
                        kAudioUnitManufacturer_Apple,
                    ))
            })
            .expect("AULowpass is part of macOS");
        let mut plugin = load(&descriptor).unwrap();
        plugin.prepare(48_000, 256).unwrap();
        plugin.set_active(true).unwrap();
        plugin
    }

    /// Peak output for a constant input, over the last of `blocks` blocks.
    fn settle(plugin: &mut dyn HostedPlugin, level: f32, blocks: usize) -> f32 {
        let input = vec![level; 1_000];
        let mut output = vec![vec![0.0; 1_000]; 2];
        for _ in 0..blocks {
            let mut channels: Vec<&mut [f32]> = output.iter_mut().map(|c| &mut c[..]).collect();
            let inputs = [&input[..]; 2];
            plugin.process(&mut AudioIO::new(Some(&inputs), &mut channels, None, None));
        }
        output[1][999]
    }

    #[test]
    fn renders_every_block_anew() {
        let mut plugin = lowpass();
        assert!((settle(&mut *plugin, 0.5, 10) - 0.5).abs() < 0.01);
        assert!((settle(&mut *plugin, -0.25, 10) + 0.25).abs() < 0.01);
    }

    #[test]
    fn parameters_are_normalized() {
        let mut plugin = lowpass();
        assert!(plugin.num_parameters() >= 2);
        assert!(plugin.parameter_name(0).to_lowercase().contains("cutoff"));
        for value in [0.0, 0.25, 1.0] {
            plugin.set_parameter(0, value);
            assert!((plugin.get_parameter(0) - value).abs() < 1e-3);
        }
    }
}
