use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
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

#[derive(Default)]
pub struct Meter {
    pub volume: f32,
    pub processing_seconds: f64,
    pub block_seconds: f64,
    pub error: Option<String>,
}

struct Capture {
    pending: Mutex<PendingCapture>,
    ready: Condvar,
    block: usize,
    missed_callback: AtomicBool,
}

struct PendingCapture {
    samples: VecDeque<f32>,
    gap: bool,
}
type Playback = Arc<Mutex<VecDeque<f32>>>;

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
                        queue_output(&playback, output, output_channels);
                    },
                )?;
                let mut streams = vec![LiveStream::PortAudio(Box::new(duplex))];
                if let Some(((monitor, queue), monitor_rate)) =
                    monitor.zip(monitor_queue).zip(monitor_rate)
                {
                    let queue = queue.clone();
                    let stream = api.open(
                        None,
                        monitor,
                        StreamOptions {
                            rate: monitor_rate,
                            exclusive,
                            input_channel: -1,
                            output_channel: -1,
                        },
                        move |_, _, output, channels| queue_output(&queue, output, channels),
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
            &Playback,
            Option<&Playback>,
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
            pending: Mutex::new(PendingCapture {
                samples: VecDeque::with_capacity(block * 2),
                gap: false,
            }),
            ready: Condvar::new(),
            block,
            missed_callback: AtomicBool::new(false),
        });
        let limit = (block * output_rate as usize).div_ceil(input_rate as usize) * 3;
        let playback = Arc::new(Mutex::new(VecDeque::with_capacity(limit)));
        let monitor = monitor_rate.map(|rate| {
            let limit = (block * rate as usize).div_ceil(input_rate as usize) * 3;
            (
                Arc::new(Mutex::new(VecDeque::with_capacity(limit))),
                rate,
                limit,
            )
        });
        let meter = Arc::new(Mutex::new(Meter {
            block_seconds: block as f64 / f64::from(input_rate),
            ..Meter::default()
        }));
        let streams = open(
            &capture,
            &playback,
            monitor.as_ref().map(|(queue, _, _)| queue),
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
                    while !stop.load(Ordering::Acquire) {
                        let input = capture.pending.lock().unwrap();
                        let mut input = capture
                            .ready
                            .wait_while(input, |pending| {
                                pending.samples.len() < block && !stop.load(Ordering::Acquire)
                            })
                            .unwrap();
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let skipped = take_recent_block(&mut input.samples, &mut audio, block);
                        let discontinuity = std::mem::take(&mut input.gap) || skipped;
                        drop(input);

                        let mut state = engine.lock().unwrap();
                        if discontinuity {
                            state.reset_stream();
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
                                enqueue(&playback, &result.samples, gain, limit, discontinuity);
                                if let Some((queue, rate, limit)) = &monitor {
                                    if output_rate == *rate {
                                        enqueue(
                                            queue,
                                            &result.samples,
                                            monitor_gain,
                                            *limit,
                                            discontinuity,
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
                                            *limit,
                                            discontinuity,
                                        );
                                    }
                                }
                                let mut meter = meter.lock().unwrap();
                                meter.volume = result.volume;
                                meter.processing_seconds = result.performance[1];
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
            let _input = self.capture.pending.lock().unwrap();
            self.stop.store(true, Ordering::Release);
        }
        self.capture.ready.notify_one();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = self.engine.lock().unwrap().set_local(false);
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
    playback: &Playback,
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

fn enqueue(playback: &Playback, samples: &[f32], gain: f32, limit: usize, discontinuity: bool) {
    let mut queue = playback.lock().unwrap();
    if discontinuity {
        queue.clear();
    }
    let head = samples.len().saturating_sub(limit);
    let samples = &samples[head..];
    let excess = (queue.len() + samples.len()).saturating_sub(limit);
    queue.drain(..excess);
    queue.extend(
        samples
            .iter()
            .map(|sample| (sample * gain).clamp(-1.0, 1.0)),
    );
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
    playback: &Playback,
    meter: &Arc<Mutex<Meter>>,
) -> Result<Stream>
where
    T: Sample + SizedSample + FromSample<f32>,
{
    let playback = playback.clone();
    let meter = meter.clone();
    let channels = usize::from(config.channels);
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| {
                queue_output(&playback, data, channels);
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
    if let Ok(mut pending) = capture.pending.try_lock() {
        if capture.missed_callback.swap(false, Ordering::AcqRel) {
            pending.samples.clear();
            pending.gap = true;
        }
        let was_ready = pending.samples.len() >= capture.block;
        let frames = data.len() / channels;
        let excess = (pending.samples.len() + frames).saturating_sub(capture.block * 2);
        if excess != 0 {
            pending.gap = true;
        }
        let queue = &mut pending.samples;
        let discard = excess.min(queue.len());
        queue.drain(..discard);
        for frame in data.chunks_exact(channels).skip(excess - discard) {
            let mono = frame
                .iter()
                .map(|sample| sample.to_sample::<f32>())
                .sum::<f32>()
                / channels as f32;
            queue.push_back(if mono.is_finite() { mono } else { 0.0 });
        }
        if !was_ready && queue.len() >= capture.block {
            capture.ready.notify_one();
        }
    } else {
        capture.missed_callback.store(true, Ordering::Release);
    }
}

fn take_recent_block(input: &mut VecDeque<f32>, output: &mut Vec<f32>, block: usize) -> bool {
    let skip = (input.len() / block - 1) * block;
    input.drain(..skip);
    output.clear();
    output.extend(input.drain(..block));
    skip != 0
}

fn queue_output<T: Sample + FromSample<f32>>(playback: &Playback, data: &mut [T], channels: usize) {
    if channels == 0 || data.is_empty() {
        return;
    }
    let Ok(mut queue) = playback.try_lock() else {
        data.fill(T::EQUILIBRIUM);
        return;
    };
    for frame in data.chunks_mut(channels) {
        let sample = queue.pop_front().map_or(T::EQUILIBRIUM, T::from_sample);
        frame.fill(sample);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_keeps_the_newest_complete_block_and_partial_tail() {
        let mut input = VecDeque::from([0., 1., 2., 3., 4., 5., 6.]);
        let mut output = Vec::new();
        assert!(take_recent_block(&mut input, &mut output, 3));
        assert_eq!(output, [3., 4., 5.]);
        assert_eq!(input, [6.]);
        input.extend([7., 8.]);
        assert!(!take_recent_block(&mut input, &mut output, 3));
        assert_eq!(output, [6., 7., 8.]);
        assert!(input.is_empty());
    }

    #[test]
    fn missed_callback_discards_pre_gap_samples() {
        let capture = Capture {
            pending: Mutex::new(PendingCapture {
                samples: VecDeque::from([0.1, 0.2]),
                gap: false,
            }),
            ready: Condvar::new(),
            block: 2,
            missed_callback: AtomicBool::new(false),
        };
        let lock = capture.pending.lock().unwrap();
        queue_input(&capture, &[0.3_f32], 1);
        drop(lock);
        queue_input(&capture, &[0.4_f32, 0.5], 1);
        let pending = capture.pending.lock().unwrap();
        assert!(pending.gap);
        assert_eq!(pending.samples, [0.4, 0.5]);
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
