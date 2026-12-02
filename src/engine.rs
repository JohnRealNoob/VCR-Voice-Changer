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
    colab::ColabSession,
    dsp::rms,
    model::{Backend, ColabGpu, ConversionSettings, Model},
    recording::Recorder,
    slots::{self, SLOT_COUNT, Slot},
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

#[derive(Clone, PartialEq, Eq)]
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

    pub fn configured(&self, pitch: Option<&str>, force_fp32: bool) -> Result<Self> {
        let mut result = self.clone();
        if let Some(detector) = pitch {
            let (key, filename) = match detector {
                "crepe_tiny" => ("VC_CREPE_TINY_CHECKPOINT_PATH", "crepe_tiny.pth"),
                "crepe_tiny_onnx" => ("VC_CREPE_TINY_PATH", "crepe_onnx_tiny.onnx"),
                "crepe_full" => ("VC_CREPE_FULL_CHECKPOINT_PATH", "crepe_full.pth"),
                "crepe_full_onnx" => ("VC_CREPE_FULL_PATH", "crepe_onnx_full.onnx"),
                "fcpe" => ("VC_FCPE_CHECKPOINT_PATH", "fcpe.pt"),
                "fcpe_onnx" => ("VC_FCPE_PATH", "fcpe.onnx"),
                "rmvpe" => ("VC_RMVPE_CHECKPOINT_PATH", "rmvpe.pt"),
                "rmvpe_onnx" => ("VC_RMVPE_PATH", "rmvpe.onnx"),
                _ => anyhow::bail!("Unsupported pitch detector: {detector}"),
            };
            let folder = self
                .pitch
                .as_deref()
                .and_then(std::path::Path::parent)
                .or_else(|| self.contentvec.parent())
                .unwrap_or_else(|| std::path::Path::new("pretrain"));
            result.pitch = Some(
                std::env::var_os(key)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| folder.join(filename)),
            );
        }
        if force_fp32 {
            for path in [&mut result.voice, &mut result.contentvec]
                .into_iter()
                .chain(result.pitch.as_mut())
            {
                if let Some(name) = path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .and_then(|name| name.strip_suffix(".fp16.onnx"))
                {
                    let candidate = path.with_file_name(format!("{name}.onnx"));
                    ensure!(
                        candidate.is_file(),
                        "Could not find FP32 model {}",
                        candidate.display()
                    );
                    *path = candidate;
                }
            }
        }
        Ok(result)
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
    pub slots: BTreeMap<u32, Slot>,
    pub model_root: PathBuf,
    settings_path: PathBuf,
    pub selected_slot: Option<u32>,
    pub use_onnx: bool,
    pub pitch_detector: Option<String>,
    pub force_fp32: bool,
    pub disable_jit: bool,
    pub ui_theme: String,
    pub ui_library_sort: String,
    pub sample_models: Vec<Value>,
    pub gpus: Vec<Value>,
    pub local_stats: tokio::sync::broadcast::Sender<Stats>,
    pub server_audio: crate::audio::ServerAudio,
    pub audio_control: Option<crate::audio::Control>,
    recorder: Option<Recorder>,
    stored_settings: serde_json::Map<String, Value>,
    model: Option<Model>,
    colab: Option<ColabSession>,
    browser: Option<(Uuid, Instant)>,
    source: Option<Source>,
}

impl Default for Engine {
    fn default() -> Self {
        let backend = Backend::preferred_host();
        Self {
            settings: ConversionSettings::default(),
            pass_through: false,
            input_rate: 48_000,
            output_rate: 48_000,
            chunk_size: 192,
            local: false,
            backend,
            paths: None,
            slots: BTreeMap::new(),
            model_root: std::env::var_os("VC_MODEL_DIR")
                .map_or_else(|| PathBuf::from("model_dir"), PathBuf::from),
            settings_path: std::env::var_os("VC_SETTINGS_PATH")
                .map_or_else(|| PathBuf::from("stored_setting.json"), PathBuf::from),
            selected_slot: None,
            use_onnx: false,
            pitch_detector: None,
            force_fp32: false,
            disable_jit: false,
            ui_theme: "dark".to_owned(),
            ui_library_sort: "slot".to_owned(),
            sample_models: Vec::new(),
            gpus: vec![if backend == Backend::CoreMl {
                json!({"id": -1, "name": "CoreML", "backend": "mps"})
            } else {
                json!({"id": -1, "name": "CPU", "backend": "cpu"})
            }],
            local_stats: tokio::sync::broadcast::channel(8).0,
            server_audio: crate::audio::ServerAudio::default(),
            audio_control: None,
            recorder: None,
            stored_settings: serde_json::Map::new(),
            model: None,
            colab: None,
            browser: None,
            source: None,
        }
    }
}

#[derive(Clone)]
pub enum Stats {
    Conversion(f32, [f64; 3]),
    Error(StreamError),
}

impl Engine {
    pub fn set_startup_backend(&mut self, backend: Backend) {
        self.backend = backend;
        if matches!(backend, Backend::Cuda(_) | Backend::Colab(_))
            && !self.stored_settings.contains_key("serverReadChunkSize")
        {
            self.chunk_size = 96;
        }
    }

    pub fn restore(&mut self) -> Option<u32> {
        self.slots = Slot::read_all(&self.model_root);
        let file = std::fs::File::open(&self.settings_path).ok()?;
        let saved: Value = serde_json::from_reader(file).ok()?;
        self.stored_settings = saved.as_object()?.clone();
        for (key, value) in saved.as_object()? {
            if matches!(
                key.as_str(),
                "passThrough" | "recordIO" | "serverAudioStated"
            ) {
                continue;
            }
            let value = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned);
            if self.update(key, &value).is_err() && key == "serverReadChunkSize" {
                self.stored_settings.remove(key);
            }
        }
        let driver = saved["audioDriver"].as_str().unwrap_or("portaudio");
        if driver != crate::audio::driver_name() {
            self.server_audio.input_id = -1;
            self.server_audio.output_id = -1;
            self.server_audio.monitor_id = -1;
            self.server_audio.input_name = None;
            self.server_audio.output_name = None;
            self.server_audio.monitor_name = None;
            self.server_audio.exclusive = false;
            self.server_audio.asio_input = -1;
            self.server_audio.asio_output = -1;
        } else {
            let name = |key, id| {
                (id >= 0)
                    .then(|| {
                        saved[key]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                    })
                    .flatten()
            };
            self.server_audio.input_name = name("inputDeviceName", self.server_audio.input_id);
            self.server_audio.output_name = name("outputDeviceName", self.server_audio.output_id);
            self.server_audio.monitor_name =
                name("monitorDeviceName", self.server_audio.monitor_id);
        }
        let gpu = saved["gpu"]
            .as_i64()
            .and_then(|value| i32::try_from(value).ok())
            .unwrap_or(-1);
        self.backend = match saved["backend"].as_str() {
            Some("CUDA") => Backend::Cuda(gpu.max(0)),
            Some("DirectML") => Backend::DirectMl(gpu.max(0)),
            Some("ROCm") => Backend::Rocm(gpu.max(0)),
            Some("CoreML" | "MPS") if Backend::coreml_available() => Backend::CoreMl,
            Some(name) if ColabGpu::parse(name).is_some() => {
                Backend::Colab(ColabGpu::parse(name).unwrap())
            }
            None if gpu >= 0 => Backend::available_gpu().unwrap_or_default().device(gpu),
            None => self.backend,
            _ => Backend::Cpu,
        };
        saved["modelSlotIndex"]
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .filter(|slot| self.slots.contains_key(slot))
    }

    pub fn save_settings(&self) -> Result<()> {
        self.save_settings_overrides([])
    }

    pub fn save_settings_overrides<const N: usize>(
        &self,
        overrides: [(&str, Value); N],
    ) -> Result<()> {
        let saved = json!({
            "modelSlotIndex": self.selected_slot.filter(|index| self.slots.get(index).is_some_and(|slot| slot.stored)).map_or(-1, i64::from),
            "backend": self.backend.name(), "gpu": self.backend.gpu(), "useONNX": u8::from(self.use_onnx), "audioDriver": crate::audio::driver_name(),
            "inputSampleRate": self.input_rate, "outputSampleRate": self.output_rate, "serverReadChunkSize": self.chunk_size,
            "tran": self.settings.transpose, "dstId": self.settings.speaker, "formantShift": self.settings.formant,
            "silentThreshold": self.settings.silence_db, "crossFadeOverlapSize": self.settings.overlap_seconds,
            "extraConvertSize": self.settings.context_seconds, "indexRatio": self.settings.index_ratio,
            "protect": self.settings.protect, "silenceFront": u8::from(self.settings.silence_front),
            "forceFp32": u8::from(self.force_fp32), "disableJit": u8::from(self.disable_jit),
            "f0Detector": self.pitch_detector,
            "uiTheme": self.ui_theme, "uiLibrarySort": self.ui_library_sort,
            "inputDeviceName": self.server_audio.input_name,
            "outputDeviceName": self.server_audio.output_name,
            "monitorDeviceName": self.server_audio.monitor_name,
        });
        let mut data = self.stored_settings.clone();
        data.extend(saved.as_object().unwrap().clone());
        for (key, value) in self.server_audio.info() {
            data.insert(key, value);
        }
        for (key, value) in overrides {
            data.insert(key.to_owned(), value);
        }
        for key in ["passThrough", "recordIO", "serverAudioStated"] {
            data.remove(key);
        }
        slots::atomic_write(&self.settings_path, &serde_json::to_vec_pretty(&data)?)
    }

    pub fn unload(&mut self) {
        self.model = None;
        self.disconnect_colab();
        self.paths = None;
        self.selected_slot = None;
        self.source = None;
    }

    pub fn disconnect_colab(&mut self) {
        if let Some(mut session) = self.colab.take() {
            session.disconnect();
        }
    }

    pub fn set_colab_session(&mut self, session: Option<ColabSession>) {
        self.disconnect_colab();
        self.colab = session;
        self.source = None;
    }

    pub fn colab_connected(&self) -> bool {
        self.colab.is_some()
    }

    pub fn reset_settings(&mut self) -> Result<()> {
        ensure!(
            !self.local && !self.browser_busy(Instant::now()),
            "Stop conversion before resetting settings"
        );
        self.unload();
        self.settings = ConversionSettings::default();
        self.pass_through = false;
        self.input_rate = 48_000;
        self.output_rate = 48_000;
        self.chunk_size = if matches!(self.backend, Backend::Cuda(_)) {
            96
        } else {
            192
        };
        self.use_onnx = false;
        self.pitch_detector = None;
        self.force_fp32 = false;
        self.disable_jit = false;
        let input_devices = std::mem::take(&mut self.server_audio.input_devices);
        let output_devices = std::mem::take(&mut self.server_audio.output_devices);
        self.server_audio = crate::audio::ServerAudio {
            input_devices,
            output_devices,
            ..Default::default()
        };
        self.stored_settings.clear();
        self.save_settings()
    }

    pub fn apply_defaults(&mut self, slot: &Slot) {
        for (key, field) in [
            ("tran", "defaultTune"),
            ("formantShift", "defaultFormantShift"),
            ("indexRatio", "defaultIndexRatio"),
            ("protect", "defaultProtect"),
        ] {
            if let Some(value) = slot.info.get(field) {
                let _ = self.update(
                    key,
                    &value
                        .as_str()
                        .map_or_else(|| value.to_string(), str::to_owned),
                );
            }
        }
    }

    pub fn restore_model_settings(&mut self) {
        for key in ["tran", "formantShift", "indexRatio", "protect"] {
            if let Some(value) = self.stored_settings.get(key) {
                let value = value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned);
                let _ = self.update(key, &value);
            }
        }
    }

    pub fn inference_paths(&self, slot: &Slot) -> Result<ModelPaths> {
        slot.inference_paths(self.use_onnx)
            .configured(self.pitch_detector.as_deref(), self.force_fp32)
    }

    pub fn save_defaults(&mut self) -> Result<()> {
        if let Some(slot) = self.selected_slot.and_then(|id| self.slots.get_mut(&id)) {
            slot.update_info([
                ("defaultTune", json!(self.settings.transpose)),
                ("defaultFormantShift", json!(self.settings.formant)),
                ("defaultIndexRatio", json!(self.settings.index_ratio)),
                ("defaultProtect", json!(self.settings.protect)),
            ])?;
        }
        Ok(())
    }

    pub fn change_model(
        &mut self,
        paths: ModelPaths,
        backend: Backend,
        model: Model,
        slot: Option<u32>,
    ) {
        self.disconnect_colab();
        self.model = Some(model);
        self.paths = Some(paths);
        self.backend = backend;
        self.selected_slot = slot;
        self.source = None;
    }

    pub fn change_colab_model(&mut self, paths: ModelPaths, backend: Backend, slot: Option<u32>) {
        self.disconnect_colab();
        self.model = None;
        self.paths = Some(paths);
        self.backend = backend;
        self.selected_slot = slot;
        self.source = None;
    }

    pub fn ready(&self) -> bool {
        self.pass_through
            || self.model.is_some()
            || (self.backend.is_colab() && self.paths.is_some())
    }

    pub fn reset_stream(&mut self) {
        self.source = None;
    }

    fn browser_busy(&self, now: Instant) -> bool {
        self.browser
            .is_some_and(|(_, last_seen)| now.duration_since(last_seen) < IDLE_TIMEOUT)
    }

    pub fn set_local(&mut self, active: bool) -> Result<()> {
        if active {
            ensure!(!self.local, "An audio device stream is already running");
            ensure!(
                !self.browser_busy(Instant::now()),
                "A browser stream owns voice conversion"
            );
            ensure!(self.ready(), "Load an RVC model or enable pass-through");
            self.browser = None;
        } else {
            // Strictly disconnect Colab whenever live conversion stops.
            self.disconnect_colab();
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
            if let Some(colab) = &mut self.colab {
                colab.reset();
            }
            self.source = Some(source);
        }
        let (input_rate, output_rate) = rates.unwrap_or((self.input_rate, self.output_rate));
        if self.pass_through {
            let samples = crate::dsp::resample(audio, input_rate, output_rate);
            if let Some(recorder) = &mut self.recorder {
                recorder
                    .write((input_rate, output_rate), audio, &samples)
                    .map_err(|error| ("Exception", format!("{error:#}")))?;
            }
            return Ok(Converted {
                samples,
                volume: rms(audio),
                performance: [0.0; 3],
            });
        }
        let (samples, volume) = if self.backend.is_colab() {
            let colab = self.colab.as_mut().ok_or((
                "ColabNotConnectedException",
                "Colab GPU session is not connected.".into(),
            ))?;
            colab
                .convert(audio, input_rate, output_rate, self.settings)
                .map_err(|error| ("Exception", format!("{error:#}")))?
        } else {
            let model = self.model.as_mut().ok_or((
                "VoiceChangerIsNotSelectedException",
                "Voice changer is not selected.".into(),
            ))?;
            model
                .convert(audio, input_rate, output_rate, self.settings)
                .map_err(|error| ("Exception", format!("{error:#}")))?
        };
        if let Some(recorder) = &mut self.recorder {
            recorder
                .write((input_rate, output_rate), audio, &samples)
                .map_err(|error| ("Exception", format!("{error:#}")))?;
        }
        Ok(Converted {
            samples,
            volume,
            performance: [0.0, now.elapsed().as_secs_f64(), 0.0],
        })
    }

    pub fn update(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            "passThrough" => {
                self.pass_through = flag(value)?;
                self.source = None;
            }
            "inputSampleRate" => self.input_rate = bounded(value, 8_000_u32, 192_000)?,
            "outputSampleRate" => self.output_rate = bounded(value, 8_000_u32, 192_000)?,
            "serverReadChunkSize" => self.chunk_size = bounded(value, 1_u32, 1024)?,
            "tran" => self.settings.transpose = bounded(value, -50_i32, 50)?,
            "dstId" => self.settings.speaker = bounded(value, 0_i64, i64::MAX)?,
            "formantShift" => self.settings.formant = bounded(value, -24.0, 24.0)?,
            "indexRatio" => self.settings.index_ratio = bounded(value, 0.0, 1.0)?,
            "protect" => self.settings.protect = bounded(value, 0.0, 0.5)?,
            "silentThreshold" => self.settings.silence_db = bounded(value, -120.0, 0.0)?,
            "crossFadeOverlapSize" => self.settings.overlap_seconds = bounded(value, 0.0, 0.25)?,
            "extraConvertSize" => self.settings.context_seconds = bounded(value, 0.0, 5.0)?,
            "useONNX" => self.use_onnx = flag(value)?,
            "forceFp32" => self.force_fp32 = flag(value)?,
            "disableJit" => self.disable_jit = flag(value)?,
            "silenceFront" => self.settings.silence_front = flag(value)?,
            "f0Detector" => {
                ModelPaths::default().configured(Some(value), false)?;
                self.pitch_detector = Some(value.to_owned());
            }
            "uiTheme" => {
                ensure!(matches!(value, "dark" | "light"), "Invalid UI theme");
                self.ui_theme = value.to_owned();
            }
            "uiLibrarySort" => {
                ensure!(matches!(value, "slot" | "name"), "Invalid library sort");
                self.ui_library_sort = value.to_owned();
            }
            "recordIO" => self.set_recording(flag(value)?)?,
            "version" => {}
            _ => self.server_audio.update(key, value)?,
        }
        Ok(())
    }

    pub fn info(&self) -> Value {
        let slots: Vec<_> = (0..SLOT_COUNT)
            .map(|id| {
                self.slots
                    .get(&id)
                    .map_or_else(|| slots::empty(id), |slot| slot.info.clone())
            })
            .collect();
        let mut data = json!({
            "status": "OK", "version": "v1", "sampleModels": self.sample_models, "modelSlots": slots,
            "modelSlotIndex": self.selected_slot.map_or(-1, i64::from),
            "inputSampleRate": self.input_rate, "outputSampleRate": self.output_rate,
            "serverReadChunkSize": self.chunk_size, "passThrough": self.pass_through, "recordIO": u8::from(self.recorder.is_some()),
            "serverAudioStated": u8::from(self.local),
            "serverAudioInputDevices": self.server_audio.input_devices, "serverAudioOutputDevices": self.server_audio.output_devices,
            "gpus": self.gpus,
            "gpu": self.backend.gpu(), "backend": self.backend.name(), "colabConnected": self.colab_connected(),
            "forceFp32": u8::from(self.force_fp32), "disableJit": u8::from(self.disable_jit),
            "f0Detector": self.pitch_detector.as_deref().or_else(|| self.model.as_ref().and_then(Model::pitch_name)).unwrap_or_else(|| startup_pitch_name()),
            "voiceChangerParams": {"model_dir": "/model_dir"},
            "tran": self.settings.transpose, "dstId": self.settings.speaker,
            "formantShift": self.settings.formant, "silentThreshold": self.settings.silence_db,
            "crossFadeOverlapSize": self.settings.overlap_seconds, "extraConvertSize": self.settings.context_seconds,
            "indexRatio": self.settings.index_ratio, "protect": self.settings.protect, "silenceFront": u8::from(self.settings.silence_front), "useONNX": u8::from(self.use_onnx),
        });
        for (key, value) in self.server_audio.info() {
            data[&key] = value;
        }
        if self.local {
            data["enableServerAudio"] = json!(1);
        }
        data
    }

    pub fn recording(&self) -> bool {
        self.recorder.is_some()
    }

    pub fn set_recording(&mut self, active: bool) -> Result<()> {
        if active == self.recording() {
            return Ok(());
        }
        self.recorder = if active {
            Some(Recorder::new((self.input_rate, self.output_rate))?)
        } else {
            None
        };
        Ok(())
    }
}

pub fn startup_pitch_name() -> &'static str {
    let Some(path) = std::env::var_os("VC_PITCH_PATH").filter(|value| !value.is_empty()) else {
        return "rmvpe_onnx";
    };
    let Some(name) = std::path::Path::new(&path)
        .file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
    else {
        return "rmvpe_onnx";
    };
    if name.ends_with(".onnx") {
        if name.contains("fcpe") {
            "fcpe_onnx"
        } else if name.contains("crepe") && name.contains("full") {
            "crepe_full_onnx"
        } else if name.contains("crepe") && name.contains("tiny") {
            "crepe_tiny_onnx"
        } else {
            "rmvpe_onnx"
        }
    } else if name.contains("fcpe") {
        "fcpe"
    } else if name.contains("crepe") && name.contains("full") {
        "crepe_full"
    } else if name.contains("crepe") && name.contains("tiny") {
        "crepe_tiny"
    } else if name.contains("rmvpe") {
        "rmvpe"
    } else {
        "rmvpe_onnx"
    }
}

pub fn flag(value: &str) -> Result<bool> {
    match value {
        "true" | "True" | "1" | "on" => Ok(true),
        "false" | "False" | "0" | "off" => Ok(false),
        _ => anyhow::bail!("Invalid flag: {value}"),
    }
}

pub fn bounded<T>(value: &str, min: T, max: T) -> Result<T>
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_and_restores_device_names_and_inference_options() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("vc-rust-engine-{}", Uuid::new_v4()));
        std::fs::create_dir(&dir)?;
        let result = (|| {
            let mut engine = Engine {
                model_root: dir.join("models"),
                settings_path: dir.join("stored_setting.json"),
                use_onnx: true,
                force_fp32: true,
                pitch_detector: Some("fcpe_onnx".into()),
                ..Engine::default()
            };
            engine.server_audio.input_id = 1;
            engine.server_audio.output_id = 2;
            engine.server_audio.monitor_id = -1;
            engine.server_audio.input_name = Some("Mic USB".into());
            engine.server_audio.output_name = Some("Speakers".into());
            engine.server_audio.monitor_name = Some("Stale Monitor".into());
            engine.save_settings()?;

            let mut restored = Engine {
                model_root: dir.join("models"),
                settings_path: dir.join("stored_setting.json"),
                ..Engine::default()
            };
            restored.restore();
            assert!(restored.use_onnx);
            assert!(restored.force_fp32);
            assert_eq!(restored.pitch_detector.as_deref(), Some("fcpe_onnx"));
            assert_eq!(restored.server_audio.input_id, 1);
            assert_eq!(restored.server_audio.output_id, 2);
            assert_eq!(restored.server_audio.monitor_id, -1);
            assert_eq!(restored.server_audio.input_name.as_deref(), Some("Mic USB"));
            assert_eq!(
                restored.server_audio.output_name.as_deref(),
                Some("Speakers")
            );
            assert_eq!(restored.server_audio.monitor_name, None);
            Ok(())
        })();
        std::fs::remove_dir_all(&dir).ok();
        result
    }

    #[test]
    fn supports_upstream_setting_bounds_and_reset() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("vc-rust-reset-{}", Uuid::new_v4()));
        std::fs::create_dir(&dir)?;
        let result = (|| {
            let mut engine = Engine {
                model_root: dir.join("models"),
                settings_path: dir.join("stored_setting.json"),
                ..Engine::default()
            };
            engine.update("serverReadChunkSize", "1024")?;
            engine.update("tran", "-50")?;
            engine.update("extraConvertSize", "5.0")?;
            assert_eq!(engine.chunk_size, 1024);
            assert_eq!(engine.settings.transpose, -50);
            assert!((engine.settings.context_seconds - 5.0).abs() < 1e-6);
            assert!(engine.update("serverReadChunkSize", "1025").is_err());
            assert!(engine.update("tran", "51").is_err());
            assert!(engine.update("extraConvertSize", "5.1").is_err());

            engine.reset_settings()?;
            assert_eq!(engine.chunk_size, 192);
            assert_eq!(engine.settings.transpose, 0);
            assert!(engine.settings.silence_front);
            assert!(engine.settings_path.is_file());
            Ok(())
        })();
        std::fs::remove_dir_all(&dir).ok();
        result
    }

    #[test]
    fn persists_ui_theme_and_library_sort_across_restore_and_reset() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("vc-rust-uiprefs-{}", Uuid::new_v4()));
        std::fs::create_dir(&dir)?;
        let result = (|| {
            let engine = Engine {
                model_root: dir.join("models"),
                settings_path: dir.join("stored_setting.json"),
                ui_theme: "light".into(),
                ui_library_sort: "name".into(),
                ..Engine::default()
            };
            engine.save_settings()?;

            let mut restored = Engine {
                model_root: dir.join("models"),
                settings_path: dir.join("stored_setting.json"),
                ..Engine::default()
            };
            restored.restore();
            assert_eq!(restored.ui_theme, "light");
            assert_eq!(restored.ui_library_sort, "name");

            restored.reset_settings()?;
            assert_eq!(restored.ui_theme, "light");
            assert_eq!(restored.ui_library_sort, "name");
            Ok(())
        })();
        std::fs::remove_dir_all(&dir).ok();
        result
    }
}
