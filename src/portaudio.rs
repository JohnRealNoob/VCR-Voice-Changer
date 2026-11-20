//! Windows device support through the PortAudio ABI shipped by the original app.

use std::{
    ffi::{CStr, c_char, c_double, c_int, c_ulong, c_void},
    mem::size_of,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    ptr::{self, NonNull},
    slice,
    sync::OnceLock,
};

use anyhow::{Context, Result, ensure};
use libloading::Library;
use serde_json::{Value, json};

const WASAPI: c_int = 13;
const ASIO: c_int = 3;

#[repr(C)]
struct DeviceInfo {
    version: c_int,
    name: *const c_char,
    api: c_int,
    input_channels: c_int,
    output_channels: c_int,
    input_latency: c_double,
    output_latency: c_double,
    input_high_latency: c_double,
    output_high_latency: c_double,
    sample_rate: c_double,
}

#[repr(C)]
struct HostInfo {
    version: c_int,
    kind: c_int,
    name: *const c_char,
    devices: c_int,
    default_input: c_int,
    default_output: c_int,
}

#[repr(C)]
struct Parameters {
    device: c_int,
    channels: c_int,
    sample_format: c_ulong,
    latency: c_double,
    host_information: *const c_void,
}

// Mirrors the PaWasapiStreamInfo ABI in the packaged PortAudio library.
#[repr(C)]
struct Wasapi {
    size: c_ulong,
    host: c_int,
    version: c_ulong,
    flags: c_ulong,
    channel_mask: c_ulong,
    output_processor: *mut c_void,
    input_processor: *mut c_void,
    priority: c_int,
    category: c_int,
    option: c_int,
}

#[repr(C)]
struct Asio {
    size: c_ulong,
    host: c_int,
    version: c_ulong,
    flags: c_ulong,
    channels: *const c_int,
}

type Callback = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    c_ulong,
    *const c_void,
    c_ulong,
    *mut c_void,
) -> c_int;
type OpenStream = unsafe extern "C" fn(
    *mut *mut c_void,
    *const Parameters,
    *const Parameters,
    c_double,
    c_ulong,
    c_ulong,
    Callback,
    *mut c_void,
) -> c_int;
type StreamOperation = unsafe extern "C" fn(*mut c_void) -> c_int;

pub struct Api {
    _library: Library,
    device_count: unsafe extern "C" fn() -> c_int,
    device_info: unsafe extern "C" fn(c_int) -> *const DeviceInfo,
    host_info: unsafe extern "C" fn(c_int) -> *const HostInfo,
    default_input: unsafe extern "C" fn() -> c_int,
    default_output: unsafe extern "C" fn() -> c_int,
    error_text: unsafe extern "C" fn(c_int) -> *const c_char,
    open: OpenStream,
    start: StreamOperation,
    active: StreamOperation,
    abort: StreamOperation,
    close: StreamOperation,
}

pub fn configured() -> bool {
    std::env::var_os("VC_PORTAUDIO_PATH").is_some_and(|value| !value.is_empty())
        || local_default().is_file()
}

fn local_default() -> &'static Path {
    Path::new(if cfg!(target_arch = "aarch64") {
        "./libportaudioarm64-asio.dll"
    } else {
        "./libportaudio64bit-asio.dll"
    })
}

pub fn api() -> Result<&'static Api> {
    static INSTANCE: OnceLock<Result<Api, String>> = OnceLock::new();
    INSTANCE
        .get_or_init(|| {
            let path = std::env::var_os("VC_PORTAUDIO_PATH")
                .filter(|value| !value.is_empty())
                .map_or_else(|| local_default().to_owned(), PathBuf::from);
            Api::load(&path).map_err(|error| format!("{error:#}"))
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

#[derive(Clone)]
pub struct Device {
    index: c_int,
    name: String,
    host: String,
    host_kind: c_int,
    input_channels: c_int,
    output_channels: c_int,
    input_latency: f64,
    output_latency: f64,
    pub rate: u32,
}

impl Device {
    pub fn info(&self, input: bool) -> Value {
        json!({
            "index": self.index, "name": self.name, "hostAPI": self.host,
            "maxInputChannels": self.input_channels, "maxOutputChannels": self.output_channels,
            "default_samplerate": self.rate, "kind": if input { "audioinput" } else { "audiooutput" },
        })
    }
}

impl Api {
    fn load(path: &Path) -> Result<Self> {
        // All symbols below have the signatures declared in portaudio.h.
        let library = unsafe { Library::new(path) }
            .with_context(|| format!("Loading PortAudio from {}", path.display()))?;
        let api = unsafe {
            Self {
                device_count: *library.get(b"Pa_GetDeviceCount")?,
                device_info: *library.get(b"Pa_GetDeviceInfo")?,
                host_info: *library.get(b"Pa_GetHostApiInfo")?,
                default_input: *library.get(b"Pa_GetDefaultInputDevice")?,
                default_output: *library.get(b"Pa_GetDefaultOutputDevice")?,
                error_text: *library.get(b"Pa_GetErrorText")?,
                open: *library.get(b"Pa_OpenStream")?,
                start: *library.get(b"Pa_StartStream")?,
                active: *library.get(b"Pa_IsStreamActive")?,
                abort: *library.get(b"Pa_AbortStream")?,
                close: *library.get(b"Pa_CloseStream")?,
                _library: library,
            }
        };
        let initialize = unsafe {
            api._library
                .get::<unsafe extern "C" fn() -> c_int>(b"Pa_Initialize")?
        };
        api.check(unsafe { initialize() })?;
        Ok(api)
    }

    fn check(&self, result: c_int) -> Result<()> {
        if result < 0 {
            let message = c_text(unsafe { (self.error_text)(result) });
            anyhow::bail!("PortAudio: {message} ({result})");
        }
        Ok(())
    }

    pub fn list(&self, input: bool) -> Result<Vec<Value>> {
        let count = unsafe { (self.device_count)() };
        self.check(count)?;
        Ok((0..count)
            .filter_map(|index| {
                self.device(index, input)
                    .ok()
                    .map(|device| device.info(input))
            })
            .collect())
    }

    pub fn device(&self, index: c_int, input: bool) -> Result<Device> {
        let index = if index == -1 {
            unsafe {
                if input {
                    (self.default_input)()
                } else {
                    (self.default_output)()
                }
            }
        } else {
            index
        };
        ensure!(index >= 0, "No PortAudio device is available");
        let info = unsafe { (self.device_info)(index).as_ref() }
            .context("PortAudio device is unavailable")?;
        ensure!(
            if input {
                info.input_channels
            } else {
                info.output_channels
            } > 0,
            "Selected PortAudio device has no channels"
        );
        let host = unsafe { (self.host_info)(info.api).as_ref() }
            .context("PortAudio host is unavailable")?;
        Ok(Device {
            index,
            name: c_text(info.name),
            host: c_text(host.name),
            host_kind: host.kind,
            input_channels: info.input_channels,
            output_channels: info.output_channels,
            rate: if info.sample_rate.is_finite() && info.sample_rate > 0.0 {
                info.sample_rate as u32
            } else {
                0
            },
            input_latency: info.input_latency,
            output_latency: info.output_latency,
        })
    }

    pub fn open(
        &'static self,
        input: Option<Device>,
        output: Device,
        spec: StreamOptions,
        callback: impl FnMut(&[f32], usize, &mut [f32], usize) + Send + 'static,
    ) -> Result<Stream> {
        let in_spec = input
            .map(|device| DeviceParameters::new(device, true, spec.exclusive, spec.input_channel))
            .transpose()?;
        let out_spec = DeviceParameters::new(output, false, spec.exclusive, spec.output_channel)?;
        let params_in = in_spec.as_ref().map(DeviceParameters::parameters);
        let params_out = out_spec.parameters();
        let mut state = Box::new(CallbackState {
            input_channels: params_in.as_ref().map_or(0, |p| p.channels as usize),
            output_channels: params_out.channels as usize,
            callback: Box::new(callback),
        });
        let mut handle = ptr::null_mut();
        self.check(unsafe {
            (self.open)(
                &mut handle,
                params_in.as_ref().map_or(ptr::null(), ptr::from_ref),
                &params_out,
                f64::from(spec.rate),
                0, // paFramesPerBufferUnspecified lets the host choose its callback size.
                0,
                process,
                ptr::from_mut(state.as_mut()).cast(),
            )
        })?;
        let handle = NonNull::new(handle).context("PortAudio returned no stream handle")?;
        Ok(Stream {
            api: self,
            handle,
            state: Some(state),
            parameters: Some((in_spec, out_spec)),
        })
    }
}

fn c_text(pointer: *const c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

pub struct StreamOptions {
    pub rate: u32,
    pub exclusive: bool,
    pub input_channel: i32,
    pub output_channel: i32,
}

struct DeviceParameters {
    device: Device,
    channels: c_int,
    latency: f64,
    host: HostParameters,
}

enum HostParameters {
    Default,
    Wasapi(Box<Wasapi>),
    Asio(Box<Asio>, Box<c_int>),
}

impl DeviceParameters {
    fn new(device: Device, input: bool, exclusive: bool, channel: i32) -> Result<Self> {
        let (mut channels, latency) = if input {
            (device.input_channels, device.input_latency)
        } else {
            (device.output_channels, device.output_latency)
        };
        let host = match device.host_kind {
            WASAPI => HostParameters::Wasapi(Box::new(Wasapi {
                size: size_of::<Wasapi>() as c_ulong,
                host: WASAPI,
                version: 1,
                flags: if exclusive { 1 } else { 1 << 6 },
                channel_mask: 0,
                output_processor: ptr::null_mut(),
                input_processor: ptr::null_mut(),
                priority: 0,
                category: 0,
                option: 0,
            })),
            ASIO if channel >= 0 => {
                ensure!(channel < channels, "ASIO channel is out of range");
                channels = 1;
                let selector = Box::new(channel);
                HostParameters::Asio(
                    Box::new(Asio {
                        size: size_of::<Asio>() as c_ulong,
                        host: ASIO,
                        version: 1,
                        flags: 1,
                        channels: selector.as_ref(),
                    }),
                    selector,
                )
            }
            _ => HostParameters::Default,
        };
        Ok(Self {
            device,
            channels,
            latency,
            host,
        })
    }

    fn parameters(&self) -> Parameters {
        let host_information = match &self.host {
            HostParameters::Default => ptr::null(),
            HostParameters::Wasapi(info) => ptr::from_ref(info.as_ref()).cast(),
            HostParameters::Asio(info, selector) => {
                debug_assert_eq!(info.channels, ptr::from_ref(selector.as_ref()));
                ptr::from_ref(info.as_ref()).cast()
            }
        };
        Parameters {
            device: self.device.index,
            channels: self.channels,
            sample_format: 1,
            latency: self.latency,
            host_information,
        }
    }
}

type AudioCallback = Box<dyn FnMut(&[f32], usize, &mut [f32], usize) + Send>;

struct CallbackState {
    input_channels: usize,
    output_channels: usize,
    callback: AudioCallback,
}

unsafe extern "C" fn process(
    input: *const c_void,
    output: *mut c_void,
    frames: c_ulong,
    _: *const c_void,
    _: c_ulong,
    data: *mut c_void,
) -> c_int {
    let state = unsafe { &mut *data.cast::<CallbackState>() };
    let frames = frames as usize;
    let Some(input_size) = frames.checked_mul(state.input_channels) else {
        return 2;
    };
    let Some(output_size) = frames.checked_mul(state.output_channels) else {
        return 2;
    };
    if output.is_null() {
        return 2;
    }
    let input = if input.is_null() || input_size == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(input.cast::<f32>(), input_size) }
    };
    let output = unsafe { slice::from_raw_parts_mut(output.cast::<f32>(), output_size) };
    match catch_unwind(AssertUnwindSafe(|| {
        (state.callback)(input, state.input_channels, output, state.output_channels)
    })) {
        Ok(()) => 0,
        Err(_) => {
            output.fill(0.0);
            2
        }
    }
}

pub struct Stream {
    api: &'static Api,
    handle: NonNull<c_void>,
    state: Option<Box<CallbackState>>,
    parameters: Option<(Option<DeviceParameters>, DeviceParameters)>,
}

impl Stream {
    pub fn play(&self) -> Result<()> {
        self.api
            .check(unsafe { (self.api.start)(self.handle.as_ptr()) })
    }

    pub fn active(&self) -> Result<bool> {
        let status = unsafe { (self.api.active)(self.handle.as_ptr()) };
        self.api.check(status)?;
        Ok(status == 1)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _ = unsafe { (self.api.abort)(self.handle.as_ptr()) };
        // On close failure the driver may still retain the callback pointer.
        if unsafe { (self.api.close)(self.handle.as_ptr()) } < 0 {
            std::mem::forget(self.state.take());
            std::mem::forget(self.parameters.take());
        }
    }
}
