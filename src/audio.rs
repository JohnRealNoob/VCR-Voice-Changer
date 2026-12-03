use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};
use cpal::{
    Device, FromSample, Sample, SampleFormat, SampleRate, SizedSample, Stream, StreamConfig,
    SupportedStreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

use serde_json::{Value, json};

use crate::engine::{SharedEngine, Source, Stats, bounded, flag};

const UNDERRUN_FADE_SAMPLES: u16 = 128;

#[derive(Default)]
pub struct Meter {
    pub volume: f32,
    pub processing_seconds: f64,
    pub block_seconds: f64,
    pub buffer_seconds: f64,
    pub sequence: u64,
    pub error: Option<String>,
}

struct SpscRing {
    buffer: Box<[AtomicU32]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl SpscRing {
    fn new(min_capacity: usize) -> Self {
        let slots = min_capacity.max(2).next_power_of_two();
        let buffer = (0..slots)
            .map(|_| AtomicU32::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            buffer,
            mask: slots - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    fn capacity(&self) -> usize {
        self.buffer.len()
    }

    fn len(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    fn free(&self) -> usize {
        self.capacity().saturating_sub(self.len())
    }

    fn push_slice(&self, samples: &[f32]) -> usize {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let used = head.wrapping_sub(tail);
        let free = self.capacity().saturating_sub(used);
        let count = samples.len().min(free);
        for (i, &sample) in samples[..count].iter().enumerate() {
            self.buffer[head.wrapping_add(i) & self.mask]
                .store(sample.to_bits(), Ordering::Relaxed);
        }
        if count > 0 {
            self.head.store(head.wrapping_add(count), Ordering::Release);
        }
        count
    }

    fn push_zeros(&self, count: usize) -> usize {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let used = head.wrapping_sub(tail);
        let free = self.capacity().saturating_sub(used);
        let count = count.min(free);
        for i in 0..count {
            self.buffer[head.wrapping_add(i) & self.mask].store(0, Ordering::Relaxed);
        }
        if count > 0 {
            self.head.store(head.wrapping_add(count), Ordering::Release);
        }
        count
    }

    fn pop_sample(&self) -> Option<f32> {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        if head == tail {
            return None;
        }
        let sample = f32::from_bits(self.buffer[tail & self.mask].load(Ordering::Relaxed));
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(sample)
    }

    fn pop_into(&self, output: &mut Vec<f32>, count: usize) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let avail = head.wrapping_sub(tail);
        let count = count.min(avail);
        for i in 0..count {
            let bits = self.buffer[tail.wrapping_add(i) & self.mask].load(Ordering::Relaxed);
            output.push(f32::from_bits(bits));
        }
        if count > 0 {
            self.tail.store(tail.wrapping_add(count), Ordering::Release);
        }
        count
    }

    fn skip(&self, count: usize) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Relaxed);
        let avail = head.wrapping_sub(tail);
        let count = count.min(avail);
        if count > 0 {
            self.tail.store(tail.wrapping_add(count), Ordering::Release);
        }
        count
    }

    fn clear_consumer(&self) {
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
    }
}

struct Capture {
    ring: SpscRing,
    wake_lock: Mutex<()>,
    ready: Condvar,
    block: usize,
    overflowed: AtomicBool,
}

struct Playback {
    ring: SpscRing,
    underran: AtomicBool,
    had_audio: AtomicBool,
    cushion: usize,
    limit: usize,
}

#[derive(Default)]
struct OutputFadeState {
    last: f32,
    ramp: u16,
    in_underrun: bool,
}

pub fn devices(input: bool) -> Result<Vec<(String, Device)>> {
    let host = cpal::default_host();
    let devices: Vec<_> = if input {
        host.input_devices()?.collect()
    } else {
        host.output_devices()?.collect()
    };
    Ok(devices
        .into_iter()
        .filter_map(|device| device.name().ok().map(|name| (name, device)))
        .collect())
}

pub fn default_device(input: bool) -> Option<Device> {
    let host = cpal::default_host();
    if input {
        host.default_input_device()
    } else {
        host.default_output_device()
    }
}

pub fn driver_name() -> &'static str {
    #[cfg(windows)]
    if crate::portaudio::configured() {
        return "portaudio";
    }
    "cpal"
}

pub fn list_devices(input: bool) -> Vec<Value> {
    #[cfg(windows)]
    if crate::portaudio::configured() {
        return crate::portaudio::api()
            .and_then(|api| api.list(input))
            .unwrap_or_default();
    }
    let Ok(devices) = devices(input) else {
        return vec![];
    };
    devices.into_iter().enumerate().map(|(index, (name, device))| {
        let rates = if input {
            device.supported_input_configs().ok().map(|formats| formats.collect::<Vec<_>>())
        } else {
            device.supported_output_configs().ok().map(|formats| formats.collect::<Vec<_>>())
        };
        let channels = rates.iter().flatten().map(|format| format.channels()).max().unwrap_or(0);
        let rates: Vec<_> = [8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000].into_iter()
            .filter(|&rate| rates.as_ref().is_some_and(|formats| formats.iter()
                .any(|f| f.min_sample_rate().0 <= rate && rate <= f.max_sample_rate().0)))
            .collect();
        let default = if input { device.default_input_config() } else { device.default_output_config() };
        json!({
            "kind": if input { "audioinput" } else { "audiooutput" },
            "index": index, "name": name, "hostAPI": cpal::default_host().id().name(), "available_samplerates": rates,
            "maxInputChannels": if input { channels } else { 0 },
            "maxOutputChannels": if input { 0 } else { channels },
            "default_samplerate": default.map(|config| config.sample_rate().0).unwrap_or(0),
        })
    }).collect()
}

#[derive(Clone)]
pub struct ServerAudio {
    pub input_devices: Vec<Value>,
    pub output_devices: Vec<Value>,
    pub enabled: bool,
    pub input_id: i32,
    pub output_id: i32,
    pub monitor_id: i32,
    pub input_name: Option<String>,
    pub output_name: Option<String>,
    pub monitor_name: Option<String>,
    pub input_gain: f32,
    pub output_gain: f32,
    pub monitor_gain: f32,
    pub rate: u32,
    pub input_rate: u32,
    pub output_rate: u32,
    pub monitor_rate: u32,
    pub exclusive: bool,
    pub asio_input: i32,
    pub asio_output: i32,
}

impl Default for ServerAudio {
    fn default() -> Self {
        Self {
            input_devices: vec![],
            output_devices: vec![],
            enabled: false,
            input_id: -1,
            output_id: -1,
            monitor_id: -1,
            input_name: None,
            output_name: None,
            monitor_name: None,
            input_gain: 1.0,
            output_gain: 1.0,
            monitor_gain: 1.0,
            rate: 44100,
            input_rate: 44100,
            output_rate: 44100,
            monitor_rate: 44100,
            exclusive: false,
            asio_input: -1,
            asio_output: -1,
        }
    }
}

pub fn device_label(device: &Value) -> Option<String> {
    let name = device["name"].as_str()?;
    let host = device["hostAPI"].as_str().unwrap_or_default();
    Some(if host.is_empty() {
        name.to_owned()
    } else {
        format!("{name} ({host})")
    })
}

pub fn resolve_named_index(
    names: &[String],
    saved_name: Option<&str>,
    saved_id: i32,
) -> Option<usize> {
    let saved_index = usize::try_from(saved_id).ok();
    if let Some(target) = saved_name.filter(|name| !name.is_empty()) {
        if let Some(index) = saved_index
            && names.get(index).is_some_and(|name| name == target)
        {
            return Some(index);
        }
        return names.iter().position(|name| name == target);
    }
    saved_index.filter(|&index| index < names.len())
}

#[cfg_attr(not(windows), allow(dead_code))]
pub fn resolve_native_device_id(devices: &[Value], saved_name: Option<&str>, saved_id: i32) -> i32 {
    if let Some(target) = saved_name.filter(|name| !name.is_empty()) {
        if saved_id >= 0
            && devices.iter().any(|device| {
                device["index"].as_i64() == Some(i64::from(saved_id))
                    && device_label(device).as_deref() == Some(target)
            })
        {
            return saved_id;
        }
        return devices
            .iter()
            .find(|device| device_label(device).as_deref() == Some(target))
            .and_then(|device| device["index"].as_i64())
            .and_then(|index| i32::try_from(index).ok())
            .unwrap_or(-1);
    }
    if saved_id >= 0
        && devices
            .iter()
            .any(|device| device["index"].as_i64() == Some(i64::from(saved_id)))
    {
        saved_id
    } else {
        -1
    }
}

fn lookup_device_name(devices: &[Value], id: i32) -> Option<String> {
    (id >= 0)
        .then(|| {
            devices
                .iter()
                .find(|device| device["index"].as_i64() == Some(i64::from(id)))
                .and_then(|device| {
                    if driver_name() == "portaudio" {
                        device_label(device)
                    } else {
                        device["name"].as_str().map(str::to_owned)
                    }
                })
        })
        .flatten()
}

impl ServerAudio {
    pub fn update(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "enableServerAudio" => self.enabled = flag(value)?,
            "serverInputDeviceId" => {
                self.input_id = bounded(value, -1, i32::MAX)?;
                self.input_name = lookup_device_name(&self.input_devices, self.input_id);
            }
            "serverOutputDeviceId" => {
                self.output_id = bounded(value, -1, i32::MAX)?;
                self.output_name = lookup_device_name(&self.output_devices, self.output_id);
            }
            "serverMonitorDeviceId" => {
                self.monitor_id = bounded(value, -1, i32::MAX)?;
                self.monitor_name = lookup_device_name(&self.output_devices, self.monitor_id);
            }
            "serverInputAudioGain" => self.input_gain = bounded(value, 0.0, 10.0)?,
            "serverOutputAudioGain" => self.output_gain = bounded(value, 0.0, 10.0)?,
            "serverMonitorAudioGain" => self.monitor_gain = bounded(value, 0.0, 10.0)?,
            "serverAudioSampleRate" => {
                self.rate = bounded(value, 8_000, 192_000)?;
                self.input_rate = self.rate;
                self.output_rate = self.rate;
                self.monitor_rate = self.rate;
            }
            "serverInputAudioSampleRate" | "serverOutputAudioSampleRate" => {
                let rate = bounded(value, 8_000, 192_000)?;
                anyhow::ensure!(
                    driver_name() != "portaudio" || rate == self.rate,
                    "PortAudio duplex uses serverAudioSampleRate for the microphone and output"
                );
                if key == "serverInputAudioSampleRate" {
                    self.input_rate = rate;
                } else {
                    self.output_rate = rate;
                }
            }
            "serverMonitorAudioSampleRate" => self.monitor_rate = bounded(value, 8_000, 192_000)?,
            "exclusiveMode" => self.exclusive = flag(value)?,
            "asioInputChannel" => self.asio_input = bounded(value, -1, i32::MAX)?,
            "asioOutputChannel" => self.asio_output = bounded(value, -1, i32::MAX)?,
            _ => bail!("Unsupported setting: {key}"),
        }
        Ok(())
    }

    pub fn info(&self) -> serde_json::Map<String, Value> {
        let Value::Object(map) = json!({
            "enableServerAudio": u8::from(self.enabled), "serverAudioSampleRate": self.rate,
            "serverInputDeviceId": self.input_id, "serverOutputDeviceId": self.output_id,
            "serverMonitorDeviceId": self.monitor_id, "serverInputAudioGain": self.input_gain,
            "serverOutputAudioGain": self.output_gain, "serverMonitorAudioGain": self.monitor_gain,
            "serverInputAudioSampleRate": self.input_rate, "serverOutputAudioSampleRate": self.output_rate,
            "serverMonitorAudioSampleRate": self.monitor_rate, "exclusiveMode": u8::from(self.exclusive), "asioInputChannel": self.asio_input, "asioOutputChannel": self.asio_output,
        }) else {
            unreachable!()
        };
        map
    }
}

type AudioCommand = (Option<bool>, mpsc::Sender<Result<()>>);

#[derive(Clone)]
pub struct Control(mpsc::Sender<AudioCommand>);

impl Control {
    pub fn set(&self, active: bool) -> Result<()> {
        self.command(Some(active))
    }

    pub fn restart(&self) -> Result<()> {
        self.command(None)
    }

    fn command(&self, active: Option<bool>) -> Result<()> {
        let (response, result) = mpsc::channel();
        self.0
            .send((active, response))
            .map_err(|_| anyhow!("Audio controller stopped"))?;
        result.recv().context("Audio controller stopped")?
    }
}

pub fn controller(engine: &SharedEngine) -> Result<Control> {
    let engine = Arc::downgrade(engine);
    let (send, receive) = mpsc::channel::<AudioCommand>();
    thread::Builder::new()
        .name("audio-controller".into())
        .spawn(move || {
            let mut live: Option<LiveAudio> = None;
            loop {
                match receive.recv_timeout(Duration::from_millis(250)) {
                    Ok((active, response)) => {
                        let Some(engine) = engine.upgrade() else {
                            break;
                        };
                        let active = match active {
                            Some(active) => active,
                            None => {
                                let active = live.is_some();
                                drop(live.take());
                                active
                            }
                        };
                        let result = if active {
                            if live.is_none() {
                                start_server(&engine).map(|stream| live = Some(stream))
                            } else {
                                Ok(())
                            }
                        } else {
                            live = None;
                            Ok(())
                        };
                        let _ = response.send(result);
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(message) = live.as_ref().and_then(LiveAudio::take_error) {
                            if let Some(engine) = engine.upgrade() {
                                let _ = engine.lock().unwrap().local_stats.send(Stats::Error((
                                    "ERR_GENERIC_SERVER_AUDIO_ERROR",
                                    message,
                                )));
                            }
                            live = None;
                        }
                    }
                }
            }
        })?;
    Ok(Control(send))
}

fn start_server(engine: &SharedEngine) -> Result<LiveAudio> {
    let settings = engine.lock().unwrap().server_audio.clone();
    anyhow::ensure!(settings.enabled, "Enable server audio before starting it");
    #[cfg(windows)]
    if crate::portaudio::configured() {
        return LiveAudio::start_portaudio(engine.clone(), settings);
    }
    anyhow::ensure!(
        !settings.exclusive && settings.asio_input == -1 && settings.asio_output == -1,
        "Exclusive mode and ASIO channel selection require the Windows PortAudio library"
    );
    let choose = |index: i32, name: Option<&str>, input: bool| -> Result<Device> {
        let name = name.filter(|label| !label.is_empty());
        if index == -1 && name.is_none() {
            return default_device(input).context("No default audio device");
        }
        let list = devices(input)?;
        let names: Vec<_> = list.iter().map(|(label, _)| label.clone()).collect();
        let resolved = resolve_named_index(&names, name, index).context("Invalid audio device")?;
        Ok(list.into_iter().nth(resolved).unwrap().1)
    };
    let input = choose(settings.input_id, settings.input_name.as_deref(), true)?;
    let output = choose(settings.output_id, settings.output_name.as_deref(), false)?;
    let monitor = (settings.monitor_id >= 0)
        .then(|| choose(settings.monitor_id, settings.monitor_name.as_deref(), false))
        .transpose()?;
    LiveAudio::start(
        engine.clone(),
        AudioRoute {
            input: &input,
            output: &output,
            monitor: monitor.as_ref(),
            settings,
            use_live_gains: true,
        },
    )
}

pub struct AudioRoute<'a> {
    pub input: &'a Device,
    pub output: &'a Device,
    pub monitor: Option<&'a Device>,
    pub settings: ServerAudio,
    pub use_live_gains: bool,
}

pub struct LiveAudio {
    streams: Vec<LiveStream>,
    worker: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    capture: Arc<Capture>,
    engine: SharedEngine,
    pub meter: Arc<Mutex<Meter>>,
}

enum LiveStream {
    Cpal(Stream),
    #[cfg(windows)]
    PortAudio(Box<crate::portaudio::Stream>),
}

impl LiveStream {
    fn play(&self) -> Result<()> {
        match self {
            Self::Cpal(stream) => Ok(stream.play()?),
            #[cfg(windows)]
            Self::PortAudio(stream) => stream.play(),
        }
    }
}

impl LiveAudio {
    pub fn take_error(&self) -> Option<String> {
        if let Some(error) = self.meter.lock().unwrap().error.take() {
            return Some(error);
        }
        #[cfg(windows)]
        for stream in &self.streams {
            if let LiveStream::PortAudio(stream) = stream {
                match stream.active() {
                    Ok(true) => {}
                    Ok(false) => return Some("The PortAudio stream stopped".into()),
                    Err(error) => return Some(error.to_string()),
                }
            }
        }
        None
    }

    pub fn start(engine: SharedEngine, route: AudioRoute<'_>) -> Result<Self> {
        let AudioRoute {
            input: input_device,
            output: output_device,
            monitor,
            settings,
            use_live_gains,
        } = route;
        let input = stream_format(input_device, true, settings.input_rate)?;
        let output = stream_format(output_device, false, settings.output_rate)?;
        let monitor = monitor
            .map(|device| {
                Ok::<_, anyhow::Error>((
                    device,
                    stream_format(device, false, settings.monitor_rate)?,
                ))
            })
            .transpose()?;
        let sample_rates = (
            input.sample_rate().0,
            output.sample_rate().0,
            monitor.as_ref().map(|(_, format)| format.sample_rate().0),
        );
        Self::route(
            engine,
            settings,
            use_live_gains,
            sample_rates,
            |capture, playback, monitor_queue, meter| {
                let input_stream = match input.sample_format() {
                    SampleFormat::F32 => {
                        open_input::<f32>(input_device, &input.config(), capture, meter)
                    }
                    SampleFormat::I16 => {
                        open_input::<i16>(input_device, &input.config(), capture, meter)
                    }
                    SampleFormat::U16 => {
                        open_input::<u16>(input_device, &input.config(), capture, meter)
                    }
                    SampleFormat::I32 => {
                        open_input::<i32>(input_device, &input.config(), capture, meter)
                    }
                    format => bail!("Unsupported input sample format: {format}"),
                }?;
                let output_stream = playback_stream(output_device, &output, playback, meter)?;
                let mut streams = vec![
                    LiveStream::Cpal(input_stream),
                    LiveStream::Cpal(output_stream),
                ];
                if let Some(((device, format), queue)) = monitor.zip(monitor_queue) {
                    streams.push(LiveStream::Cpal(playback_stream(
                        device, &format, queue, meter,
                    )?));
                }
                Ok(streams)
            },
        )
    }

    #[cfg(windows)]
    pub fn start_portaudio(engine: SharedEngine, settings: ServerAudio) -> Result<Self> {
        use crate::portaudio::{self, StreamOptions};

        let api = portaudio::api()?;
        let input_devices = (settings.input_id >= 0 && settings.input_name.is_some())
            .then(|| api.list(true))
            .transpose()?;
        let output_devices = ((settings.output_id >= 0 && settings.output_name.is_some())
            || (settings.monitor_id >= 0 && settings.monitor_name.is_some()))
        .then(|| api.list(false))
        .transpose()?;
        let input_id = if let Some(list) = input_devices.as_deref() {
            let id =
                resolve_native_device_id(list, settings.input_name.as_deref(), settings.input_id);
            anyhow::ensure!(id >= 0, "Saved microphone is unavailable");
            id
        } else {
            settings.input_id
        };
        let output_id = if settings.output_id >= 0 && settings.output_name.is_some() {
            let id = resolve_native_device_id(
                output_devices.as_deref().unwrap_or(&[]),
                settings.output_name.as_deref(),
                settings.output_id,
            );
            anyhow::ensure!(id >= 0, "Saved audio output is unavailable");
            id
        } else {
            settings.output_id
        };
        let monitor_id = if settings.monitor_id >= 0 && settings.monitor_name.is_some() {
            let id = resolve_native_device_id(
                output_devices.as_deref().unwrap_or(&[]),
                settings.monitor_name.as_deref(),
                settings.monitor_id,
            );
            anyhow::ensure!(id >= 0, "Saved monitor is unavailable");
            id
        } else {
            settings.monitor_id
        };
        let input = api.device(input_id, true)?;
        let output = api.device(output_id, false)?;
        let monitor = (monitor_id >= 0)
            .then(|| api.device(monitor_id, false))
            .transpose()?;
        let rate = settings.rate;
        let monitor_rate = monitor.as_ref().map(|device| {
            if settings.monitor_rate == 0 {
                device.rate
            } else {
                settings.monitor_rate
            }
        });
        let exclusive = settings.exclusive;
        let (input_channel, output_channel) = (settings.asio_input, settings.asio_output);
        Self::route(
            engine,
            settings,
            true,
            (rate, rate, monitor_rate),
            |capture, playback, monitor_queue, _| {
                let capture = capture.clone();
                let playback = playback.clone();
                let mut main_fade = OutputFadeState::default();
                let duplex = api.open(
                    Some(input),
                    output,
                    StreamOptions {
                        rate,
                        exclusive,
                        input_channel,
                        output_channel,
                    },
                    move |input, input_channels, output, output_channels| {
                        queue_input(&capture, input, input_channels);
                        queue_output(&playback, &mut main_fade, output, output_channels);
                    },
                )?;
                let mut streams = vec![LiveStream::PortAudio(Box::new(duplex))];
                if let Some(((monitor, queue), monitor_rate)) =
                    monitor.zip(monitor_queue).zip(monitor_rate)
                {
                    let queue = queue.clone();
                    let mut monitor_fade = OutputFadeState::default();
                    let stream = api.open(
                        None,
                        monitor,
                        StreamOptions {
                            rate: monitor_rate,
                            exclusive,
                            input_channel: -1,
                            output_channel: -1,
                        },
                        move |_, _, output, channels| {
                            queue_output(&queue, &mut monitor_fade, output, channels);
                        },
                    )?;
                    streams.push(LiveStream::PortAudio(Box::new(stream)));
                }
                Ok(streams)
            },
        )
    }

    fn route(
        engine: SharedEngine,
        settings: ServerAudio,
        use_live_gains: bool,
        rates: (u32, u32, Option<u32>),
        open: impl FnOnce(
            &Arc<Capture>,
            &Arc<Playback>,
            Option<&Arc<Playback>>,
            &Arc<Mutex<Meter>>,
        ) -> Result<Vec<LiveStream>>,
    ) -> Result<Self> {
        let (input_rate, output_rate, monitor_rate) = rates;
        anyhow::ensure!(
            input_rate > 0 && output_rate > 0 && monitor_rate != Some(0),
            "Invalid audio sample rate"
        );
        struct LocalGuard(Option<SharedEngine>);
        impl Drop for LocalGuard {
            fn drop(&mut self) {
                if let Some(engine) = self.0.take() {
                    let _ = engine.lock().unwrap().set_local(false);
                }
            }
        }
        let block = {
            let mut state = engine.lock().unwrap();
            state.set_local(true)?;
            (state.chunk_size as usize * 128 * input_rate as usize / 48_000).max(1)
        };
        let mut guard = LocalGuard(Some(engine.clone()));
        let capture = Arc::new(Capture {
            ring: SpscRing::new((block * 8).max(8192)),
            wake_lock: Mutex::new(()),
            ready: Condvar::new(),
            block,
            overflowed: AtomicBool::new(false),
        });
        let block_out = (block * output_rate as usize)
            .div_ceil(input_rate as usize)
            .max(1);
        let playback = Arc::new(Playback::new(block_out, output_rate));
        let monitor = monitor_rate.map(|rate| {
            let monitor_block = (block * rate as usize).div_ceil(input_rate as usize).max(1);
            (Arc::new(Playback::new(monitor_block, rate)), rate)
        });
        let meter = Arc::new(Mutex::new(Meter {
            block_seconds: block as f64 / f64::from(input_rate),
            buffer_seconds: playback.cushion as f64 / f64::from(output_rate),
            ..Meter::default()
        }));
        let streams = open(
            &capture,
            &playback,
            monitor.as_ref().map(|(queue, _)| queue),
            &meter,
        )?;
        for stream in &streams {
            stream.play()?;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let worker = {
            let engine = engine.clone();
            let capture = capture.clone();
            let stop = stop.clone();
            let meter = meter.clone();
            thread::Builder::new()
                .name("voice-conversion".into())
                .spawn(move || {
                    let mut audio = Vec::with_capacity(block);
                    let mut needs_preroll = true;
                    let mut monitor_needs_preroll = true;
                    let mut pending_discontinuity = false;
                    while !stop.load(Ordering::Acquire) {
                        {
                            let mut guard = capture.wake_lock.lock().unwrap();
                            while capture.ring.len() < block && !stop.load(Ordering::Acquire) {
                                let (next, _) = capture
                                    .ready
                                    .wait_timeout(guard, Duration::from_millis(5))
                                    .unwrap();
                                guard = next;
                            }
                        }
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        if capture.overflowed.swap(false, Ordering::AcqRel) {
                            capture.ring.clear_consumer();
                            pending_discontinuity = true;
                            continue;
                        }
                        if capture.ring.len() < block {
                            continue;
                        }
                        let skipped = take_recent_block(&capture.ring, &mut audio, block);
                        let discontinuity = std::mem::take(&mut pending_discontinuity) || skipped;

                        let mut state = engine.lock().unwrap();
                        if discontinuity {
                            state.reset_stream();
                            needs_preroll = true;
                            monitor_needs_preroll = true;
                        }
                        let gains = if use_live_gains {
                            &state.server_audio
                        } else {
                            &settings
                        };
                        let (input_gain, gain, monitor_gain) =
                            (gains.input_gain, gains.output_gain, gains.monitor_gain);
                        audio.iter_mut().for_each(|sample| *sample *= input_gain);
                        let result =
                            state.convert(Source::Local, &audio, Some((input_rate, output_rate)));
                        let _ = state.local_stats.send(match &result {
                            Ok(result) => Stats::Conversion(result.volume, result.performance),
                            Err(error) => Stats::Error(error.clone()),
                        });
                        drop(state);
                        match result {
                            Ok(result) => {
                                enqueue(&playback, &result.samples, gain, &mut needs_preroll);
                                if let Some((queue, rate)) = &monitor {
                                    if output_rate == *rate {
                                        enqueue(
                                            queue,
                                            &result.samples,
                                            monitor_gain,
                                            &mut monitor_needs_preroll,
                                        );
                                    } else {
                                        let monitor = crate::dsp::resample(
                                            &result.samples,
                                            output_rate,
                                            *rate,
                                        );
                                        enqueue(
                                            queue,
                                            &monitor,
                                            monitor_gain,
                                            &mut monitor_needs_preroll,
                                        );
                                    }
                                }
                                let mut meter = meter.lock().unwrap();
                                meter.volume = result.volume;
                                meter.processing_seconds = result.performance[1];
                                meter.sequence = meter.sequence.wrapping_add(1);
                            }
                            Err((_, message)) => {
                                meter.lock().unwrap().error = Some(message);
                                break;
                            }
                        }
                    }
                })?
        };
        guard.0 = None;
        Ok(Self {
            streams,
            worker: Some(worker),
            stop,
            capture,
            engine,
            meter,
        })
    }
}

impl Drop for LiveAudio {
    fn drop(&mut self) {
        self.streams.clear();
        {
            let _wake = self.capture.wake_lock.lock().unwrap();
            self.stop.store(true, Ordering::Release);
        }
        self.capture.ready.notify_one();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = self.engine.lock().unwrap().set_local(false);
    }
}

fn playback_cushion(block_out: usize, output_rate: u32) -> usize {
    let rate = output_rate as usize;
    let min = (rate / 25).min(block_out);
    let max = (rate / 4).min(block_out);
    (block_out / 2).clamp(min, max)
}

impl Playback {
    fn new(block_out: usize, output_rate: u32) -> Self {
        let cushion = playback_cushion(block_out, output_rate);
        let limit = block_out * 2 + cushion;
        Self {
            ring: SpscRing::new((limit + block_out).max(4096)),
            underran: AtomicBool::new(false),
            had_audio: AtomicBool::new(false),
            cushion,
            limit,
        }
    }
}

fn stream_format(device: &Device, input: bool, rate: u32) -> Result<SupportedStreamConfig> {
    let default = if input {
        device.default_input_config()?
    } else {
        device.default_output_config()?
    };
    if rate == 0 || default.sample_rate().0 == rate {
        return Ok(default);
    }
    let formats = if input {
        device.supported_input_configs()?.collect::<Vec<_>>()
    } else {
        device.supported_output_configs()?.collect::<Vec<_>>()
    };
    formats
        .into_iter()
        .filter_map(|format| format.try_with_sample_rate(SampleRate(rate)))
        .max_by_key(|format| {
            (
                format.sample_format() == default.sample_format(),
                format.channels() == default.channels(),
            )
        })
        .with_context(|| format!("The device does not support {rate} Hz"))
}

fn playback_stream(
    device: &Device,
    format: &SupportedStreamConfig,
    playback: &Arc<Playback>,
    meter: &Arc<Mutex<Meter>>,
) -> Result<Stream> {
    let config = format.config();
    match format.sample_format() {
        SampleFormat::F32 => open_output::<f32>(device, &config, playback, meter),
        SampleFormat::I16 => open_output::<i16>(device, &config, playback, meter),
        SampleFormat::U16 => open_output::<u16>(device, &config, playback, meter),
        SampleFormat::I32 => open_output::<i32>(device, &config, playback, meter),
        format => bail!("Unsupported output sample format: {format}"),
    }
}

fn enqueue(playback: &Playback, samples: &[f32], gain: f32, needs_preroll: &mut bool) {
    let avail = playback.ring.len();
    let preroll = if *needs_preroll || playback.underran.swap(false, Ordering::AcqRel) {
        *needs_preroll = false;
        playback.cushion.saturating_sub(avail)
    } else {
        0
    };
    let free = playback.ring.free();
    let max_total = playback.limit.saturating_sub(avail).min(free);
    let preroll = preroll.min(max_total);
    if preroll > 0 {
        playback.ring.push_zeros(preroll);
    }
    let remaining_budget = max_total.saturating_sub(preroll);
    let start = samples.len().saturating_sub(remaining_budget);
    let mut batch = [0.0_f32; 256];
    let mut i = start;
    while i < samples.len() {
        let count = (samples.len() - i).min(batch.len());
        for (dst, &src) in batch[..count].iter_mut().zip(&samples[i..i + count]) {
            *dst = (src * gain).clamp(-1.0, 1.0);
        }
        let pushed = playback.ring.push_slice(&batch[..count]);
        if pushed < count {
            break;
        }
        i += count;
    }
}

fn open_input<T>(
    device: &Device,
    config: &StreamConfig,
    capture: &Arc<Capture>,
    meter: &Arc<Mutex<Meter>>,
) -> Result<Stream>
where
    T: Sample + SizedSample,
    f32: FromSample<T>,
{
    let capture = capture.clone();
    let meter = meter.clone();
    let channels = usize::from(config.channels);
    device
        .build_input_stream(
            config,
            move |data: &[T], _| {
                queue_input(&capture, data, channels);
            },
            move |error| meter.lock().unwrap().error = Some(error.to_string()),
            None,
        )
        .map_err(|error| anyhow!("Opening microphone: {error}"))
}

fn open_output<T>(
    device: &Device,
    config: &StreamConfig,
    playback: &Arc<Playback>,
    meter: &Arc<Mutex<Meter>>,
) -> Result<Stream>
where
    T: Sample + SizedSample + FromSample<f32>,
{
    let playback = playback.clone();
    let meter = meter.clone();
    let channels = usize::from(config.channels);
    let mut fade = OutputFadeState::default();
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| {
                queue_output(&playback, &mut fade, data, channels);
            },
            move |error| meter.lock().unwrap().error = Some(error.to_string()),
            None,
        )
        .map_err(|error| anyhow!("Opening audio output: {error}"))
}

fn queue_input<T: Sample>(capture: &Capture, data: &[T], channels: usize)
where
    f32: FromSample<T>,
{
    if channels == 0 || data.is_empty() {
        return;
    }
    let was_ready = capture.ring.len() >= capture.block;
    let mut dropped = false;
    let mut batch = [0.0_f32; 256];
    let mut count = 0;
    for frame in data.chunks_exact(channels) {
        let mono = frame
            .iter()
            .map(|sample| sample.to_sample::<f32>())
            .sum::<f32>()
            / channels as f32;
        batch[count] = if mono.is_finite() { mono } else { 0.0 };
        count += 1;
        if count == batch.len() {
            if capture.ring.push_slice(&batch[..count]) < count {
                dropped = true;
            }
            count = 0;
        }
    }
    if count > 0 && capture.ring.push_slice(&batch[..count]) < count {
        dropped = true;
    }
    if dropped {
        capture.overflowed.store(true, Ordering::Release);
    }
    if !was_ready && capture.ring.len() >= capture.block {
        capture.ready.notify_one();
    }
}

fn take_recent_block(ring: &SpscRing, output: &mut Vec<f32>, block: usize) -> bool {
    let avail = ring.len();
    let skip = (avail / block - 1) * block;
    if skip > 0 {
        ring.skip(skip);
    }
    output.clear();
    ring.pop_into(output, block);
    skip != 0
}

fn queue_output<T: Sample + FromSample<f32>>(
    playback: &Playback,
    fade: &mut OutputFadeState,
    data: &mut [T],
    channels: usize,
) {
    if channels == 0 || data.is_empty() {
        return;
    }
    for frame in data.chunks_mut(channels) {
        let value = if let Some(mut sample) = playback.ring.pop_sample() {
            playback.had_audio.store(true, Ordering::Relaxed);
            if fade.in_underrun {
                fade.in_underrun = false;
                fade.ramp = 1;
            }
            if fade.ramp > 0 {
                let gain = f32::from(fade.ramp) / f32::from(UNDERRUN_FADE_SAMPLES);
                sample *= gain;
                if fade.ramp >= UNDERRUN_FADE_SAMPLES {
                    fade.ramp = 0;
                } else {
                    fade.ramp += 1;
                }
            }
            fade.last = sample;
            sample
        } else {
            if playback.had_audio.swap(false, Ordering::Relaxed) {
                playback.underran.store(true, Ordering::Release);
            }
            fade.in_underrun = true;
            fade.ramp = 0;
            fade.last *= 0.96;
            if fade.last.abs() < 1e-6 {
                fade.last = 0.0;
            }
            fade.last
        };
        frame.fill(T::from_sample(value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_keeps_the_newest_complete_block_and_partial_tail() {
        let ring = SpscRing::new(16);
        assert_eq!(ring.push_slice(&[0., 1., 2., 3., 4., 5., 6.]), 7);
        let mut output = Vec::new();
        assert!(take_recent_block(&ring, &mut output, 3));
        assert_eq!(output, [3., 4., 5.]);
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.push_slice(&[7., 8.]), 2);
        assert!(!take_recent_block(&ring, &mut output, 3));
        assert_eq!(output, [6., 7., 8.]);
        assert_eq!(ring.len(), 0);
    }

    #[test]
    fn ring_overflow_sets_flag_and_resets_cleanly() {
        let capture = Capture {
            ring: SpscRing::new(4),
            wake_lock: Mutex::new(()),
            ready: Condvar::new(),
            block: 2,
            overflowed: AtomicBool::new(false),
        };
        assert_eq!(capture.ring.capacity(), 4);
        queue_input(&capture, &[0.1_f32, 0.2, 0.3], 1);
        assert!(!capture.overflowed.load(Ordering::Acquire));
        queue_input(&capture, &[0.4_f32, 0.5, 0.6], 1);
        assert!(capture.overflowed.swap(false, Ordering::AcqRel));
        capture.ring.clear_consumer();
        assert_eq!(capture.ring.len(), 0);
        queue_input(&capture, &[0.7_f32, 0.8], 1);
        let mut output = Vec::new();
        assert!(!take_recent_block(&capture.ring, &mut output, 2));
        assert_eq!(output, [0.7, 0.8]);
    }

    #[test]
    fn playback_preroll_cushion_prevents_underruns_across_jitter() {
        let block = 12_288;
        let rate = 48_000;
        let playback = Playback::new(block, rate);
        assert_eq!(playback.cushion, 6_144);
        let mut fade = OutputFadeState::default();
        let mut needs_preroll = true;

        let block1 = vec![0.25_f32; block];
        enqueue(&playback, &block1, 1.0, &mut needs_preroll);
        assert!(!needs_preroll);

        let mut played = vec![0.0_f32; block + 2_000];
        queue_output(&playback, &mut fade, &mut played, 1);
        assert!(!playback.underran.load(Ordering::Acquire));
        assert!(played[..playback.cushion].iter().all(|&s| s == 0.0));
        assert!((played[playback.cushion + 200] - 0.25).abs() < 1e-6);

        let block2 = vec![0.5_f32; block];
        enqueue(&playback, &block2, 1.0, &mut needs_preroll);
        let mut played2 = vec![0.0_f32; block];
        queue_output(&playback, &mut fade, &mut played2, 1);
        assert!(!playback.underran.load(Ordering::Acquire));
    }

    #[test]
    fn underrun_decays_smoothly_instead_of_snapping_to_zero() {
        let playback = Playback::new(1024, 48_000);
        let mut fade = OutputFadeState::default();
        playback.ring.push_slice(&[0.8; 4]);
        let mut out = vec![0.0_f32; 16];
        queue_output(&playback, &mut fade, &mut out, 1);
        assert!(playback.underran.load(Ordering::Acquire));
        assert!(out[4] > 0.7 && out[4] < 0.8);
        assert!(out[5] < out[4] && out[15] < out[5]);

        playback.ring.push_slice(&[0.8; 16]);
        let mut resumed = vec![0.0_f32; 16];
        queue_output(&playback, &mut fade, &mut resumed, 1);
        assert!(resumed[0] < 0.05);
        assert!(resumed[15] > resumed[0]);
    }

    #[test]
    fn resolves_cpal_and_native_devices_by_name_with_id_tiebreaker() {
        let names = vec![
            "Built-in Mic".to_owned(),
            "USB Audio".to_owned(),
            "USB Audio".to_owned(),
        ];
        assert_eq!(
            resolve_named_index(&names, Some("Built-in Mic"), 0),
            Some(0)
        );
        assert_eq!(resolve_named_index(&names, Some("USB Audio"), 0), Some(1));
        assert_eq!(resolve_named_index(&names, Some("USB Audio"), 2), Some(2));
        assert_eq!(resolve_named_index(&names, Some("Missing Mic"), 0), None);
        assert_eq!(resolve_named_index(&names, None, 1), Some(1));
        assert_eq!(resolve_named_index(&names, None, -1), None);
        assert_eq!(resolve_named_index(&names, None, 9), None);

        let devices = vec![
            json!({"index": 3, "name": "Headset", "hostAPI": "WASAPI"}),
            json!({"index": 7, "name": "Speakers", "hostAPI": ""}),
            json!({"index": 9, "name": "Headset", "hostAPI": "WASAPI"}),
        ];
        assert_eq!(
            device_label(&devices[0]).as_deref(),
            Some("Headset (WASAPI)")
        );
        assert_eq!(device_label(&devices[1]).as_deref(), Some("Speakers"));
        assert_eq!(
            resolve_native_device_id(&devices, Some("Headset (WASAPI)"), 1),
            3
        );
        assert_eq!(
            resolve_native_device_id(&devices, Some("Headset (WASAPI)"), 9),
            9
        );
        assert_eq!(
            resolve_native_device_id(&devices, Some("Disconnected"), 3),
            -1
        );
        assert_eq!(resolve_native_device_id(&devices, None, 7), 7);
        assert_eq!(resolve_native_device_id(&devices, None, 99), -1);
    }
}
