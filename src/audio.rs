use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

use anyhow::{Context, Result, anyhow, bail};
use cpal::{
    Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

use crate::engine::{SharedEngine, Source};

#[derive(Default)]
pub struct Meter {
    pub volume: f32,
    pub latency: f64,
    pub error: Option<String>,
}

type Capture = Arc<(Mutex<VecDeque<f32>>, Condvar)>;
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

pub struct LiveAudio {
    input: Option<Stream>,
    output: Option<Stream>,
    worker: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
    capture: Capture,
    engine: SharedEngine,
    pub meter: Arc<Mutex<Meter>>,
}

impl LiveAudio {
    pub fn start(
        engine: SharedEngine,
        input_device: &Device,
        output_device: &Device,
        gain: f32,
    ) -> Result<Self> {
        let input = input_device
            .default_input_config()
            .context("Reading input device format")?;
        let output = output_device
            .default_output_config()
            .context("Reading output device format")?;
        let input_rate = input.sample_rate().0;
        let output_rate = output.sample_rate().0;
        let mut state = engine.lock().unwrap();
        let block = (state.chunk_size as usize * 128 * input_rate as usize / 48_000).max(1);
        let capture = Arc::new((
            Mutex::new(VecDeque::with_capacity(block * 3)),
            Condvar::new(),
        ));
        let limit = (block * output_rate as usize).div_ceil(input_rate as usize) * 3;
        let playback = Arc::new(Mutex::new(VecDeque::with_capacity(limit)));
        let meter = Arc::new(Mutex::new(Meter::default()));
        let input_stream = match input.sample_format() {
            SampleFormat::F32 => open_input::<f32>(input_device, &input.config(), &capture, &meter),
            SampleFormat::I16 => open_input::<i16>(input_device, &input.config(), &capture, &meter),
            SampleFormat::U16 => open_input::<u16>(input_device, &input.config(), &capture, &meter),
            SampleFormat::I32 => open_input::<i32>(input_device, &input.config(), &capture, &meter),
            format => bail!("Unsupported input sample format: {format}"),
        }?;
        let output_stream = match output.sample_format() {
            SampleFormat::F32 => {
                open_output::<f32>(output_device, &output.config(), &playback, &meter)
            }
            SampleFormat::I16 => {
                open_output::<i16>(output_device, &output.config(), &playback, &meter)
            }
            SampleFormat::U16 => {
                open_output::<u16>(output_device, &output.config(), &playback, &meter)
            }
            SampleFormat::I32 => {
                open_output::<i32>(output_device, &output.config(), &playback, &meter)
            }
            format => bail!("Unsupported output sample format: {format}"),
        }?;
        input_stream.play()?;
        output_stream.play()?;
        state.set_local(true)?;
        drop(state);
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
                        let input = capture.0.lock().unwrap();
                        let mut input = capture
                            .1
                            .wait_while(input, |queue| {
                                queue.len() < block && !stop.load(Ordering::Acquire)
                            })
                            .unwrap();
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        audio.clear();
                        audio.extend(input.drain(..block));
                        drop(input);

                        let result = engine.lock().unwrap().convert(
                            Source::Local,
                            &audio,
                            Some((input_rate, output_rate)),
                        );
                        match result {
                            Ok(result) => {
                                let mut queue = playback.lock().unwrap();
                                let excess =
                                    (queue.len() + result.samples.len()).saturating_sub(limit);
                                let drop_frames = excess.min(queue.len());
                                queue.drain(..drop_frames);
                                queue.extend(
                                    result
                                        .samples
                                        .into_iter()
                                        .map(|sample| (sample * gain).clamp(-1.0, 1.0)),
                                );
                                drop(queue);
                                let mut meter = meter.lock().unwrap();
                                meter.volume = result.volume;
                                meter.latency = result.performance[1];
                            }
                            Err((_, message)) => {
                                meter.lock().unwrap().error = Some(message);
                                break;
                            }
                        }
                    }
                })
        };
        match worker {
            Ok(worker) => Ok(Self {
                input: Some(input_stream),
                output: Some(output_stream),
                worker: Some(worker),
                stop,
                capture,
                engine,
                meter,
            }),
            Err(error) => {
                engine.lock().unwrap().set_local(false)?;
                Err(error.into())
            }
        }
    }
}

impl Drop for LiveAudio {
    fn drop(&mut self) {
        drop(self.input.take());
        drop(self.output.take());
        {
            let _input = self.capture.0.lock().unwrap();
            self.stop.store(true, Ordering::Release);
        }
        self.capture.1.notify_one();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = self.engine.lock().unwrap().set_local(false);
    }
}

fn open_input<T>(
    device: &Device,
    config: &StreamConfig,
    capture: &Capture,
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
                if let Ok(mut queue) = capture.0.try_lock() {
                    let frames = data.len() / channels;
                    let excess = (queue.len() + frames).saturating_sub(queue.capacity());
                    let discard = excess.min(queue.len());
                    drop(queue.drain(..discard));
                    for frame in data.chunks_exact(channels).skip(excess - discard) {
                        let mono = frame
                            .iter()
                            .map(|sample| sample.to_sample::<f32>())
                            .sum::<f32>()
                            / channels as f32;
                        queue.push_back(if mono.is_finite() { mono } else { 0.0 });
                    }
                    capture.1.notify_one();
                }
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
                let Ok(mut queue) = playback.try_lock() else {
                    data.fill(T::EQUILIBRIUM);
                    return;
                };
                for frame in data.chunks_mut(channels) {
                    let sample = queue.pop_front().map_or(T::EQUILIBRIUM, T::from_sample);
                    frame.fill(sample);
                }
            },
            move |error| meter.lock().unwrap().error = Some(error.to_string()),
            None,
        )
        .map_err(|error| anyhow!("Opening audio output: {error}"))
}
