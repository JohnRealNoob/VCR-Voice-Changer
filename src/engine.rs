use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Result, ensure};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::{
    dsp::rms,
    model::{Backend, ConversionSettings, Model},
};

const IDLE_TIMEOUT: Duration = Duration::from_secs(10);

pub type SharedEngine = Arc<Mutex<Engine>>;

#[derive(Clone, PartialEq, Eq)]
pub enum Source {
    Local,
    Browser(Uuid),
    Socket(String),
    Rest,
}

#[derive(Clone)]
pub struct ModelPaths {
    pub voice: PathBuf,
    pub contentvec: PathBuf,
    pub pitch: Option<PathBuf>,
    pub index: Option<PathBuf>,
}

impl Default for ModelPaths {
    fn default() -> Self {
        let asset = |variable: &str, default: &str| {
            std::env::var_os(variable).map_or_else(|| PathBuf::from(default), PathBuf::from)
        };
        Self {
            voice: PathBuf::new(),
            contentvec: asset("VC_CONTENTVEC_PATH", "pretrain/content_vec_500.onnx"),
            pitch: Some(asset("VC_PITCH_PATH", "pretrain/rmvpe.onnx")),
            index: None,
        }
    }
}

impl ModelPaths {
    pub fn open(&self, backend: Backend) -> Result<Model> {
        Model::open(
            backend,
            &self.voice,
            &self.contentvec,
            self.pitch.as_deref(),
            self.index.as_deref(),
        )
    }
}

pub struct Converted {
    pub samples: Vec<f32>,
    pub volume: f32,
    pub performance: [f64; 3],
}

pub type StreamError = (&'static str, String);

pub struct Engine {
    pub settings: ConversionSettings,
    pub pass_through: bool,
    pub input_rate: u32,
    pub output_rate: u32,
    pub chunk_size: u32,
    pub local: bool,
    pub backend: Backend,
    pub paths: Option<ModelPaths>,
    pub slots: BTreeMap<u32, ModelPaths>,
    pub selected_slot: Option<u32>,
    model: Option<Model>,
    browser: Option<(Uuid, Instant)>,
    source: Option<Source>,
}

impl Default for Engine {
    fn default() -> Self {
        Self {
            settings: ConversionSettings::default(),
            pass_through: false,
            input_rate: 48_000,
            output_rate: 48_000,
            chunk_size: 192,
            local: false,
            backend: Backend::Cpu,
            paths: None,
            slots: BTreeMap::new(),
            selected_slot: None,
            model: None,
            browser: None,
            source: None,
        }
    }
}

impl Engine {
    pub fn change_model(
        &mut self,
        paths: ModelPaths,
        backend: Backend,
        model: Model,
        slot: Option<u32>,
    ) {
        self.model = Some(model);
        self.paths = Some(paths);
        self.backend = backend;
        self.selected_slot = slot;
        self.source = None;
    }

    pub fn ready(&self) -> bool {
        self.pass_through || self.model.is_some()
    }

    fn browser_busy(&self, now: Instant) -> bool {
        self.browser
            .is_some_and(|(_, last_seen)| now.duration_since(last_seen) < IDLE_TIMEOUT)
    }

    pub fn set_local(&mut self, active: bool) -> Result<()> {
        if active {
            ensure!(
                !self.browser_busy(Instant::now()),
                "A browser stream owns voice conversion"
            );
            ensure!(self.ready(), "Load an RVC model or enable pass-through");
            self.browser = None;
        }
        self.local = active;
        self.source = None;
        Ok(())
    }

    pub fn set_browser_stream(&mut self, stream: Uuid, active: bool) -> bool {
        let now = Instant::now();
        let is_owner = self.browser.is_some_and(|(owner, _)| owner == stream);
        if active {
            if self.local || (self.browser_busy(now) && !is_owner) {
                return false;
            }
            self.browser = Some((stream, now));
            self.source = None;
        } else if is_owner {
            self.browser = None;
            self.source = None;
        }
        true
    }

    pub fn convert(
        &mut self,
        source: Source,
        audio: &[f32],
        rates: Option<(u32, u32)>,
    ) -> Result<Converted, StreamError> {
        let now = Instant::now();
        if self.local != (source == Source::Local) {
            return Err((
                "STREAM_INACTIVE",
                "Server audio owns voice conversion.".into(),
            ));
        }
        match source {
            Source::Local => {}
            Source::Browser(stream) => {
                if self.browser.is_none_or(|(owner, _)| owner != stream) {
                    return Err((
                        "STREAM_INACTIVE",
                        "This stream no longer owns voice conversion. Stop and start again.".into(),
                    ));
                }
                self.browser = Some((stream, now));
            }
            _ => {
                if self.browser_busy(now) {
                    return Err((
                        "STREAM_INACTIVE",
                        "Another browser is using voice conversion.".into(),
                    ));
                }
                self.browser = None;
            }
        }
        if self.source.as_ref() != Some(&source) || source == Source::Rest {
            if let Some(model) = &mut self.model {
                model.reset();
            }
            self.source = Some(source);
        }
        let (input_rate, output_rate) = rates.unwrap_or((self.input_rate, self.output_rate));
        if self.pass_through {
            let samples = if rates.is_some() {
                crate::dsp::resample(audio, input_rate, output_rate)
            } else {
                audio.to_vec()
            };
            return Ok(Converted {
                samples,
                volume: rms(audio),
                performance: [0.0; 3],
            });
        }
        let model = self.model.as_mut().ok_or((
            "VoiceChangerIsNotSelectedException",
            "Voice changer is not selected.".into(),
        ))?;
        let (samples, volume) = model
            .convert(audio, input_rate, output_rate, self.settings)
            .map_err(|error| ("Exception", format!("{error:#}")))?;
        Ok(Converted {
            samples,
            volume,
            performance: [0.0, now.elapsed().as_secs_f64(), 0.0],
        })
    }

    pub fn update(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "passThrough" => {
                self.pass_through = value.parse()?;
                self.source = None;
            }
            "inputSampleRate" => self.input_rate = bounded(value, 8_000_u32, 192_000)?,
            "outputSampleRate" => self.output_rate = bounded(value, 8_000_u32, 192_000)?,
            "serverReadChunkSize" => self.chunk_size = bounded(value, 1_u32, 768)?,
            "tran" => self.settings.transpose = bounded(value, -48_i32, 48)?,
            "dstId" => self.settings.speaker = bounded(value, 0_i64, i64::MAX)?,
            "formantShift" => self.settings.formant = bounded(value, -24.0, 24.0)?,
            "indexRatio" => self.settings.index_ratio = bounded(value, 0.0, 1.0)?,
            "protect" => self.settings.protect = bounded(value, 0.0, 0.5)?,
            "silentThreshold" => self.settings.silence_db = bounded(value, -120.0, 0.0)?,
            "crossFadeOverlapSize" => self.settings.overlap_seconds = bounded(value, 0.0, 0.25)?,
            "extraConvertSize" => self.settings.context_seconds = bounded(value, 0.0, 3.0)?,
            "version" => {}
            _ => anyhow::bail!("Unsupported setting: {key}"),
        }
        Ok(())
    }

    pub fn info(&self) -> Value {
        let slots: Vec<_> = (0_u32..20)
            .map(|slot| {
                let Some(paths) = self.slots.get(&slot) else {
                    return json!({"slotIndex": slot, "voiceChangerType": null});
                };
                let file = paths
                    .voice
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default();
                let name = paths
                    .voice
                    .file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default();
                let index = paths
                    .index
                    .as_deref()
                    .and_then(|path| path.file_name())
                    .and_then(|name| name.to_str())
                    .unwrap_or_default();
                let mut info = json!({
                    "slotIndex": slot, "name": name, "modelFile": file, "indexFile": index,
                    "voiceChangerType": "RVC", "isONNX": true, "iconFile": "",
                    "defaultTune": 0, "defaultFormantShift": 0.0, "defaultIndexRatio": 0.0,
                    "defaultProtect": 0.5, "speakers": {"0": "0"}, "embedder": "hubert_base",
                });
                if self.selected_slot == Some(slot)
                    && let Some(model) = &self.model
                {
                    let (rate, channels, layer, pitch, version) = model.details();
                    info["samplingRate"] = json!(rate);
                    info["embChannels"] = json!(channels);
                    info["embOutputLayer"] = json!(layer);
                    info["f0"] = json!(pitch);
                    info["version"] = json!(version);
                }
                info
            })
            .collect();
        json!({
            "status": "OK", "version": "v1", "sampleModels": [], "modelSlots": slots,
            "modelSlotIndex": self.selected_slot.map_or(-1, i64::from),
            "inputSampleRate": self.input_rate, "outputSampleRate": self.output_rate,
            "serverReadChunkSize": self.chunk_size, "passThrough": self.pass_through, "recordIO": 0,
            "enableServerAudio": u8::from(self.local), "serverAudioStated": u8::from(self.local),
            "serverInputAudioDevices": [], "serverOutputAudioDevices": [], "gpus": [],
            "gpu": if self.backend == Backend::Cpu { -1 } else { 0 },
            "f0Detector": self.model.as_ref().and_then(Model::pitch_name).unwrap_or("rmvpe_onnx"),
            "tran": self.settings.transpose, "dstId": self.settings.speaker,
            "formantShift": self.settings.formant, "silentThreshold": self.settings.silence_db,
            "crossFadeOverlapSize": self.settings.overlap_seconds, "extraConvertSize": self.settings.context_seconds,
            "indexRatio": self.settings.index_ratio, "protect": self.settings.protect, "silenceFront": 0, "useONNX": 1,
        })
    }
}

fn bounded<T>(value: &str, min: T, max: T) -> Result<T>
where
    T: std::str::FromStr + PartialOrd,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    let value = value.parse()?;
    ensure!(
        min <= value && value <= max,
        "Setting is outside its supported range"
    );
    Ok(value)
}
