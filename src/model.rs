use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context, Result, ensure};
use half::f16;
use ort::{
    ep::{
        ArenaExtendStrategy, CUDA, CoreML, DirectML, ExecutionProvider, ROCm, coreml::ComputeUnits,
        cuda::ConvAlgorithmSearch,
    },
    session::{Session, SessionInputValue, builder::SessionBuilder},
    value::{DynValue, Tensor, TensorElementType, ValueType},
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    dsp::{Aligner, resample, rms},
    index::Index,
    mel::{BANDS, HOP, Spectrogram, Style},
};

const FEATURE_RATE: u32 = 16_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColabGpu {
    #[default]
    T4,
    L4,
    A100,
    H100,
}

impl ColabGpu {
    pub const ALL: [Self; 4] = [Self::T4, Self::L4, Self::A100, Self::H100];

    pub fn cli_flag(self) -> &'static str {
        match self {
            Self::T4 => "T4",
            Self::L4 => "L4",
            Self::A100 => "A100",
            Self::H100 => "H100",
        }
    }

    pub fn backend_name(self) -> &'static str {
        match self {
            Self::T4 => "Colab-T4",
            Self::L4 => "Colab-L4",
            Self::A100 => "Colab-A100",
            Self::H100 => "Colab-H100",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::T4 => "Colab GPU (T4 - 16 GB, low cost)",
            Self::L4 => "Colab GPU (L4 - 24 GB, fast)",
            Self::A100 => "Colab GPU (A100 - 40/80 GB)",
            Self::H100 => "Colab GPU (H100 - 80 GB)",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "t4" | "colab" | "colab-t4" => Some(Self::T4),
            "l4" | "colab-l4" => Some(Self::L4),
            "a100" | "colab-a100" => Some(Self::A100),
            "h100" | "colab-h100" => Some(Self::H100),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Cpu,
    Cuda(i32),
    DirectMl(i32),
    Rocm(i32),
    CoreMl,
    Colab(ColabGpu),
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Cuda(_) => "CUDA",
            Self::DirectMl(_) => "DirectML",
            Self::Rocm(_) => "ROCm",
            Self::CoreMl => "CoreML",
            Self::Colab(gpu) => gpu.backend_name(),
        }
    }

    pub fn is_colab(self) -> bool {
        matches!(self, Self::Colab(_))
    }

    pub fn colab_gpu(self) -> Option<ColabGpu> {
        match self {
            Self::Colab(gpu) => Some(gpu),
            _ => None,
        }
    }

    pub fn gpu(self) -> i32 {
        match self {
            Self::Cpu | Self::CoreMl => -1,
            Self::Colab(_) => -2,
            Self::Cuda(id) | Self::DirectMl(id) | Self::Rocm(id) => id,
        }
    }

    pub fn device(self, id: i32) -> Self {
        match self {
            Self::Cpu => Self::Cpu,
            Self::Cuda(_) => Self::Cuda(id),
            Self::DirectMl(_) => Self::DirectMl(id),
            Self::Rocm(_) => Self::Rocm(id),
            Self::CoreMl => Self::CoreMl,
            Self::Colab(gpu) => Self::Colab(gpu),
        }
    }

    pub fn preferred_host() -> Self {
        if cfg!(target_arch = "aarch64") && Self::coreml_available() {
            return Self::CoreMl;
        }
        Self::Cpu
    }

    pub fn coreml_available() -> bool {
        cfg!(target_os = "macos")
            && Self::initialize_runtime().is_ok()
            && CoreML::default().is_available().unwrap_or(false)
    }

    pub fn available_gpu() -> Result<Self> {
        Self::initialize_runtime()?;
        if CUDA::default().is_available()? {
            return Ok(Self::Cuda(0));
        }
        if DirectML::default().is_available()? {
            return Ok(Self::DirectMl(0));
        }
        if ROCm::default().is_available()? {
            return Ok(Self::Rocm(0));
        }
        Ok(Self::Cpu)
    }

    fn session(self, path: &Path) -> Result<Session> {
        self.session_builder()?
            .commit_from_file(path)
            .with_context(|| format!("Opening {}", path.display()))
    }

    fn initialize_runtime() -> Result<()> {
        static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();
        RUNTIME.get_or_init(|| {
            let library = std::env::var_os("ORT_DYLIB_PATH")
                .filter(|value| !value.is_empty())
                .map_or_else(
                    || {
                        PathBuf::from(if cfg!(target_os = "windows") {
                            "onnxruntime.dll"
                        } else if cfg!(target_os = "macos") {
                            "libonnxruntime.dylib"
                        } else {
                            "libonnxruntime.so"
                        })
                    },
                    PathBuf::from,
                );
            ort::init_from(&library).map(|builder| { builder.commit(); }).map_err(|error| {
                format!("Could not load ONNX Runtime from {}. Set ORT_DYLIB_PATH to a compatible runtime. {error}", library.display())
            })
        }).as_ref().map_err(|message| anyhow::anyhow!("{message}")).copied()
    }

    fn session_builder(self) -> Result<SessionBuilder> {
        Self::initialize_runtime()?;
        let available = std::thread::available_parallelism().map_or(4, |count| count.get());
        let threads = match std::env::var("VC_INFERENCE_THREADS") {
            Ok(value) => value
                .parse::<usize>()
                .context("Invalid VC_INFERENCE_THREADS value")?,
            Err(_) => available.min(if matches!(self, Self::Cuda(_)) { 2 } else { 4 }),
        };
        ensure!(
            (1..=64).contains(&threads),
            "VC_INFERENCE_THREADS must be between 1 and 64"
        );
        let mut builder = Session::builder()?
            .with_intra_threads(threads)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        if matches!(self, Self::Cuda(_)) {
            builder = builder
                .with_intra_op_spinning(false)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
        }
        builder = match self {
            Self::Cpu => builder,
            Self::Cuda(device) => builder
                .with_execution_providers([CUDA::default()
                    .with_device_id(device)
                    .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
                    .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
                    .build()
                    .error_on_failure()])
                .map_err(|error| anyhow::anyhow!("{error}"))?,
            Self::DirectMl(device) => builder
                .with_parallel_execution(false)
                .map_err(|error| anyhow::anyhow!("{error}"))?
                .with_memory_pattern(false)
                .map_err(|error| anyhow::anyhow!("{error}"))?
                .with_execution_providers([DirectML::default()
                    .with_device_id(device)
                    .build()
                    .error_on_failure()])
                .map_err(|error| anyhow::anyhow!("{error}"))?,
            Self::Rocm(device) => builder
                .with_execution_providers([ROCm::default()
                    .with_device_id(device)
                    .build()
                    .error_on_failure()])
                .map_err(|error| anyhow::anyhow!("{error}"))?,
            Self::CoreMl => {
                ensure!(cfg!(target_os = "macos"), "CoreML requires macOS");
                let units = if cfg!(target_arch = "aarch64") {
                    ComputeUnits::CPUAndNeuralEngine
                } else {
                    ComputeUnits::CPUAndGPU
                };
                builder
                    .with_execution_providers([CoreML::default()
                        .with_compute_units(units)
                        .build()
                        .error_on_failure()])
                    .map_err(|error| anyhow::anyhow!("{error}"))?
            }
            Self::Colab(_) => {
                anyhow::bail!(
                    "Colab backend runs remotely on connect and does not open a local ONNX session"
                )
            }
        };
        Ok(builder)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct ConversionSettings {
    pub transpose: i32,
    pub speaker: i64,
    pub formant: f32,
    pub silence_db: f32,
    pub context_seconds: f32,
    pub overlap_seconds: f32,
    pub index_ratio: f32,
    pub protect: f32,
    pub silence_front: bool,
}

impl Default for ConversionSettings {
    fn default() -> Self {
        Self {
            transpose: 0,
            speaker: 0,
            formant: 0.0,
            silence_db: -90.0,
            context_seconds: 0.5,
            overlap_seconds: 0.1,
            index_ratio: 0.0,
            protect: 0.5,
            silence_front: true,
        }
    }
}

#[derive(Deserialize)]
struct Metadata {
    #[serde(rename = "samplingRate")]
    sample_rate: u32,
    #[serde(rename = "embChannels")]
    channels: usize,
    #[serde(rename = "embOutputLayer")]
    layer: Option<u32>,
}

fn model_metadata(session: &Session) -> Result<Value> {
    if let Some(metadata) = session.metadata()?.custom("metadata") {
        return serde_json::from_str(&metadata).context("Invalid RVC model metadata");
    }
    let channels = session
        .inputs()
        .iter()
        .find(|input| input.name() == "feats")
        .and_then(|input| {
            if let ValueType::Tensor { shape, .. } = input.dtype() {
                shape.last().copied()
            } else {
                None
            }
        })
        .filter(|&dim| matches!(dim, 256 | 768))
        .unwrap_or(256);
    let pitch = session.inputs().iter().any(|input| input.name() == "pitch");
    Ok(json!({
        "samplingRate": 48000, "embChannels": channels, "embOutputLayer": if channels == 256 { 9 } else { 12 },
        "version": "2", "f0": pitch, "deprecated": true,
    }))
}

pub fn describe_onnx(path: &Path) -> Result<Value> {
    let session = Backend::Cpu.session(path)?;
    ensure!(
        session.inputs().iter().any(|input| input.name() == "feats")
            && session
                .outputs()
                .iter()
                .any(|output| output.name() == "audio"),
        "Expected an RVC voice model"
    );
    model_metadata(&session)
}

struct Input {
    name: String,
    fp16: bool,
    rank: usize,
}

struct PitchExtractor {
    session: Session,
    name: &'static str,
    mel: Option<MelInput>,
    frames_fp16: bool,
}

struct MelInput {
    spectrogram: Spectrogram,
    threshold: f32,
    fp16: bool,
    threshold_fp16: bool,
    minimum_samples: usize,
}

impl PitchExtractor {
    fn open(backend: Backend, file: &Path) -> Result<Self> {
        let (session, checkpoint) = if crate::slots::is_onnx(file) {
            (backend.session(file)?, None)
        } else {
            let (kind, graph) = crate::pitch_models::export(file)
                .with_context(|| format!("Building pitch graph from {}", file.display()))?;
            (
                backend.session_builder()?.commit_from_memory(&graph)?,
                Some(kind),
            )
        };
        let mel = session.inputs().iter().find(|input| input.name() == "mel");
        let (name, mel, frames_fp16) = if let Some(mel) = mel {
            let ValueType::Tensor { ty, shape, .. } = mel.dtype() else {
                anyhow::bail!("Pitch model mel input must be a tensor");
            };
            let (name, style, threshold) = match shape.as_ref() {
                [1 | -1, bands, _] if *bands == BANDS as i64 => ("rmvpe_onnx", Style::Rmvpe, 0.05),
                [1 | -1, _, bands] if *bands == BANDS as i64 => ("fcpe_onnx", Style::Fcpe, 0.006),
                _ => anyhow::bail!("Unsupported pitch model mel shape"),
            };
            let threshold_input = session
                .inputs()
                .iter()
                .find(|input| input.name() == "threshold")
                .context("Missing pitch threshold input")?;
            let threshold_fp16 = matches!(
                threshold_input.dtype(),
                ValueType::Tensor {
                    ty: TensorElementType::Float16,
                    ..
                }
            );
            let mel = MelInput {
                spectrogram: Spectrogram::new(style),
                threshold,
                fp16: *ty == TensorElementType::Float16,
                threshold_fp16,
                // RMVPE reflects into a multiple of 32 frames inside the graph.
                minimum_samples: match style {
                    Style::Rmvpe => 16 * HOP,
                    Style::Fcpe => 0,
                },
            };
            (name, Some(mel), false)
        } else {
            let frames = session
                .inputs()
                .iter()
                .find(|input| input.name() == "frames")
                .context("Unsupported pitch model input")?;
            let frames_fp16 = matches!(
                frames.dtype(),
                ValueType::Tensor {
                    ty: TensorElementType::Float16,
                    ..
                }
            );
            let full = file
                .file_stem()
                .is_some_and(|name| name.to_string_lossy().contains("full"));
            (
                if full {
                    "crepe_full_onnx"
                } else {
                    "crepe_tiny_onnx"
                },
                None,
                frames_fp16,
            )
        };
        let name = checkpoint.map_or(name, crate::pitch_models::Kind::name);
        Ok(Self {
            session,
            name,
            mel,
            frames_fp16,
        })
    }

    fn predict(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        if let Some(mel) = &self.mel {
            let mut padded;
            let input = if audio.len() < mel.minimum_samples {
                padded = vec![0.0; mel.minimum_samples - audio.len()];
                padded.extend_from_slice(audio);
                &padded
            } else {
                audio
            };
            let (shape, features) = mel.spectrogram.compute(input);
            let output = self.session.run(ort::inputs![
                "mel" => tensor(&shape, features, mel.fp16)?,
                "threshold" => tensor(&[], vec![mel.threshold], mel.threshold_fp16)?,
            ])?;
            let pitch = output.get("pitchf").context("Missing pitch model output")?;
            Ok(float_output(pitch)?.1)
        } else {
            crepe_pitch(&mut self.session, audio, self.frames_fp16)
        }
    }
}

pub struct Model {
    voice: Session,
    embedder: Session,
    pitch: Option<PitchExtractor>,
    index: Option<Index>,
    metadata: Metadata,
    metadata_json: Value,
    voice_inputs: Vec<Input>,
    embedder_fp16: bool,
    history: Vec<f32>,
    audio_buffer: Vec<f32>,
    pitch_raw_buffer: Vec<f32>,
    aligner: Aligner,
    stream_shape: Option<(u32, u32, usize, usize, usize)>,
}

impl Model {
    pub fn open(
        backend: Backend,
        voice: &Path,
        embedder: &Path,
        pitch_file: Option<&Path>,
        index: Option<&Path>,
    ) -> Result<Self> {
        ensure!(embedder.is_file(), "Select a ContentVec ONNX model");
        let extension = voice
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let voice = match extension.as_str() {
            "onnx" => backend.session(voice)?,
            "pth" | "safetensors" => {
                let graph = crate::rvc::export(voice)
                    .with_context(|| format!("Building RVC graph from {}", voice.display()))?;
                backend
                    .session_builder()?
                    .commit_from_memory(&graph)
                    .with_context(|| format!("Opening RVC graph from {}", voice.display()))?
            }
            _ => anyhow::bail!("Select an RVC .pth, .safetensors, or .onnx model"),
        };
        let mut metadata_json = model_metadata(&voice)?;
        let metadata: Metadata =
            serde_json::from_value(metadata_json.clone()).context("Invalid RVC model metadata")?;
        ensure!(
            (16_000..=96_000).contains(&metadata.sample_rate),
            "Unsupported RVC model sample rate"
        );
        ensure!(
            matches!(metadata.channels, 256 | 768),
            "Unsupported RVC feature width"
        );
        let index = index
            .map(|path| Index::open(path, metadata.channels))
            .transpose()?;
        let voice_inputs: Vec<_> = voice
            .inputs()
            .iter()
            .map(|input| {
                let (fp16, rank) = match input.dtype() {
                    ValueType::Tensor { ty, shape, .. } => {
                        (*ty == TensorElementType::Float16, shape.len())
                    }
                    _ => (false, 0),
                };
                Input {
                    name: input.name().to_owned(),
                    fp16,
                    rank,
                }
            })
            .collect();
        ensure!(
            voice_inputs.iter().any(|input| input.name == "feats"),
            "Missing RVC feats input"
        );
        ensure!(
            voice
                .outputs()
                .iter()
                .any(|output| output.name() == "audio"),
            "Missing RVC audio output"
        );
        let needs_pitch = voice_inputs
            .iter()
            .any(|input| matches!(input.name.as_str(), "pitch" | "pitchf"));
        metadata_json["f0"] = json!(needs_pitch);
        let pitch = if needs_pitch {
            let path = pitch_file.context("This RVC model requires an ONNX pitch model")?;
            Some(PitchExtractor::open(backend, path)?)
        } else {
            None
        };
        let embedder = backend.session(embedder)?;
        let embedder_input = embedder
            .inputs()
            .iter()
            .find(|input| input.name() == "audio")
            .context("Missing ContentVec audio input")?;
        let embedder_fp16 = matches!(
            embedder_input.dtype(),
            ValueType::Tensor {
                ty: TensorElementType::Float16,
                ..
            }
        );
        Ok(Self {
            voice,
            embedder,
            pitch,
            index,
            metadata,
            metadata_json,
            voice_inputs,
            embedder_fp16,
            history: Vec::new(),
            audio_buffer: Vec::new(),
            pitch_raw_buffer: Vec::new(),
            aligner: Aligner::new(0, 0),
            stream_shape: None,
        })
    }

    pub fn metadata(&self) -> Value {
        self.metadata_json.clone()
    }

    pub fn pitch_name(&self) -> Option<&'static str> {
        self.pitch.as_ref().map(|pitch| pitch.name)
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.audio_buffer.clear();
        self.pitch_raw_buffer.clear();
        self.aligner.reset();
    }

    pub fn convert(
        &mut self,
        audio: &[f32],
        input_rate: u32,
        output_rate: u32,
        settings: ConversionSettings,
    ) -> Result<(Vec<f32>, f32)> {
        if audio.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let block =
            (audio.len() as f64 * f64::from(output_rate) / f64::from(input_rate)).round() as usize;
        let overlap = ((settings.overlap_seconds * output_rate as f32) as usize).min(block);
        let context = (settings.context_seconds * FEATURE_RATE as f32) as usize;
        let search = (output_rate / 100) as usize;
        let shape = (input_rate, output_rate, audio.len(), overlap, context);
        if self.stream_shape != Some(shape) {
            self.history.clear();
            self.audio_buffer.clear();
            self.pitch_raw_buffer.clear();
            self.aligner = Aligner::new(overlap, search);
            self.stream_shape = Some(shape);
        }
        let chunk = resample(audio, input_rate, FEATURE_RATE);
        let overlap_16k = overlap * FEATURE_RATE as usize / output_rate as usize;
        let audio_buffer_len = (chunk.len() + overlap_16k).max(1);
        self.audio_buffer.resize(audio_buffer_len, 0.0);
        circular_write(&mut self.audio_buffer, &chunk);
        let volume = rms(&self.audio_buffer);

        if volume < 10_f32.powf(settings.silence_db / 20.0) {
            return Ok((self.aligner.fade_out(block), volume));
        }

        let return_frames =
            (((block + overlap + search) * 100).div_ceil(output_rate as usize)).max(1);
        let frame_count = (context
            + chunk.len()
            + (overlap + search) * FEATURE_RATE as usize / output_rate as usize)
            .div_ceil(HOP)
            .max(return_frames + 4);
        let length = frame_count * HOP;
        self.history.resize(length, 0.0);
        circular_write(&mut self.history, &chunk);

        let layer = self.metadata.layer.unwrap_or(9);
        let embed_input = tensor(&[1, length], self.history.clone(), self.embedder_fp16)?;
        let outputs = self.embedder.run(ort::inputs!["audio" => embed_input])?;
        let feature_names = if layer == 9 {
            ["units9", "unit9"]
        } else {
            ["unit12", "units12"]
        };
        let features = feature_names
            .iter()
            .find_map(|name| outputs.get(*name))
            .context("Missing ContentVec feature output for this RVC model")?;
        let (shape, features) = float_output(features)?;
        let channels = self.metadata.channels;
        ensure!(
            shape.len() == 3
                && shape[0] == 1
                && shape[2] == channels as i64
                && !features.is_empty()
                && features.len().is_multiple_of(channels),
            "Unexpected ContentVec feature shape"
        );
        let available_frames = features.len() / channels;
        drop(outputs);

        let formant_factor = 2_f32.powf(settings.formant / 12.0);
        let formant_length = (return_frames as f32 * formant_factor).ceil() as usize;
        let (pitch, pitchf) = if let Some(pitch) = &mut self.pitch {
            let front = if settings.silence_front {
                context
                    .saturating_sub(5 * HOP)
                    .min(self.history.len().saturating_sub(HOP))
                    / HOP
                    * HOP
            } else {
                0
            };
            let expected_raw = (self.history.len() - front) / HOP;
            let mut raw = pitch.predict(&self.history[front..])?;
            ensure!(
                !raw.is_empty() && raw.len() >= expected_raw,
                "Pitch model returned too few frames"
            );
            for value in &mut raw {
                if !value.is_finite() || *value < 0.0 {
                    *value = 0.0;
                }
            }
            self.pitch_raw_buffer.resize(frame_count + 1, 0.0);
            circular_write(&mut self.pitch_raw_buffer, &raw);
            let mut fine = self.pitch_raw_buffer[1..].to_vec();
            debug_assert_eq!(fine.len(), frame_count);
            let shift = 2_f32.powf((settings.transpose as f32 - settings.formant) / 12.0);
            fine.iter_mut().for_each(|frequency| {
                *frequency *= shift;
            });
            let coarse = fine.iter().copied().map(coarse_pitch).collect();
            fine.iter_mut()
                .for_each(|frequency| *frequency *= formant_length as f32 / return_frames as f32);
            (coarse, fine)
        } else {
            (Vec::new(), Vec::new())
        };

        let skip = (frame_count - return_frames) / 2;
        let indexed = self
            .index
            .as_ref()
            .filter(|_| settings.index_ratio > 0.0)
            .map(|index| {
                let mut indexed = features.clone();
                for (original, target) in features
                    .chunks_exact(channels)
                    .zip(indexed.chunks_exact_mut(channels))
                    .skip(skip)
                {
                    index.blend(original, target, settings.index_ratio);
                }
                indexed
            });
        let mut upsampled = Vec::with_capacity(frame_count * channels);
        for frame in 0..frame_count {
            let start = (frame / 2).min(available_frames - 1) * channels;
            let original = &features[start..start + channels];
            if let Some(indexed) = &indexed {
                let retrieved = &indexed[start..start + channels];
                let blend = match pitchf.get(frame) {
                    Some(frequency) if *frequency < 1.0 && settings.protect < 0.5 => {
                        settings.protect
                    }
                    _ => 1.0,
                };
                upsampled.extend(
                    original
                        .iter()
                        .zip(retrieved)
                        .map(|(a, b)| a + (b - a) * blend),
                );
            } else {
                upsampled.extend_from_slice(original);
            }
        }

        let mut inputs: Vec<(&str, SessionInputValue<'_>)> = Vec::new();
        for input in &self.voice_inputs {
            let value = match input.name.as_str() {
                "feats" => tensor(
                    &[1, frame_count, channels],
                    std::mem::take(&mut upsampled),
                    input.fp16,
                )?,
                "pitchf" => tensor(&[1, frame_count], pitchf.clone(), input.fp16)?,
                "pitch" => Tensor::from_array(([1, frame_count], pitch.clone()))?.into_dyn(),
                "p_len" => integer(frame_count as i64, input.rank)?,
                "sid" => integer(settings.speaker, input.rank)?,
                "skip_head" => integer((frame_count - return_frames) as i64, input.rank)?,
                "return_length" => integer(return_frames as i64, input.rank)?,
                "formant_length" => integer(formant_length as i64, input.rank)?,
                name => anyhow::bail!("Unsupported RVC model input: {name}"),
            };
            inputs.push((input.name.as_str(), value.into()));
        }
        let outputs = self.voice.run(inputs)?;
        let output = outputs.get("audio").context("RVC did not return audio")?;
        let (_, mut samples) = float_output(output)?;
        let model_rate = self.metadata.sample_rate;
        let model_window = (model_rate / 100) as usize;
        let scaled_window = ((model_window as f32 * formant_factor).floor() as usize).max(1);
        let output_prefix = if scaled_window != model_window {
            return_frames * scaled_window
        } else {
            (formant_length * model_rate as usize) / 100
        };
        if samples.len() > output_prefix {
            if self
                .voice_inputs
                .iter()
                .any(|input| input.name == "skip_head")
            {
                samples.truncate(output_prefix);
            } else {
                samples.drain(..samples.len() - output_prefix);
            }
        }
        let gain = volume.sqrt();
        for sample in &mut samples {
            *sample = if sample.is_finite() {
                sample.clamp(-1.0, 1.0) * gain
            } else {
                0.0
            };
        }
        let scaled_rate = scaled_window as u32 * 100;
        if scaled_rate != output_rate {
            samples = resample(&samples, scaled_rate, output_rate);
        }
        let result = self
            .aligner
            .align(&mut samples, block)
            .context("RVC returned a shorter block than requested")?;
        Ok((result, volume))
    }
}

fn circular_write(target: &mut [f32], incoming: &[f32]) {
    if target.is_empty() || incoming.is_empty() {
        return;
    }
    if incoming.len() >= target.len() {
        target.copy_from_slice(&incoming[incoming.len() - target.len()..]);
        return;
    }
    target.rotate_left(incoming.len());
    let start = target.len() - incoming.len();
    target[start..].copy_from_slice(incoming);
}

fn tensor(shape: &[usize], values: Vec<f32>, fp16: bool) -> Result<DynValue> {
    if fp16 {
        let values: Vec<_> = values.into_iter().map(f16::from_f32).collect();
        Ok(Tensor::from_array((shape.to_vec(), values))?.into_dyn())
    } else {
        Ok(Tensor::from_array((shape.to_vec(), values))?.into_dyn())
    }
}

fn integer(value: i64, rank: usize) -> Result<DynValue> {
    Ok(Tensor::from_array((vec![1; rank], vec![value]))?.into_dyn())
}

fn float_output(value: &DynValue) -> Result<(Vec<i64>, Vec<f32>)> {
    if let Ok((shape, values)) = value.try_extract_tensor::<f32>() {
        return Ok((shape.to_vec(), values.to_vec()));
    }
    let (shape, values) = value.try_extract_tensor::<f16>()?;
    Ok((
        shape.to_vec(),
        values.iter().map(|value| value.to_f32()).collect(),
    ))
}

fn coarse_pitch(frequency: f32) -> i64 {
    let mel = |hz| 1127.0 * f32::ln_1p(hz / 700.0);
    ((mel(frequency) - mel(50.0)) * 254.0 / (mel(1100.0) - mel(50.0)) + 1.0)
        .round_ties_even()
        .clamp(1.0, 255.0) as i64
}

fn crepe_pitch(session: &mut Session, audio: &[f32], fp16: bool) -> Result<Vec<f32>> {
    const WINDOW: usize = 1024;
    const BINS: usize = 360;
    const BASE_CENTS: f32 = 1997.3794;
    let count = audio.len() / HOP + 1;
    let mut frames = vec![0.0; WINDOW * count];
    for (frame_index, frame) in frames.chunks_exact_mut(WINDOW).enumerate() {
        let center = frame_index * HOP;
        let start = center.saturating_sub(WINDOW / 2);
        let end = (center + WINDOW / 2).min(audio.len());
        let offset = (WINDOW / 2).saturating_sub(center);
        frame[offset..offset + end - start].copy_from_slice(&audio[start..end]);
    }
    let outputs = session.run(ort::inputs!["frames" => tensor(&[count, WINDOW], frames, fp16)?])?;
    let (_, logits) = float_output(&outputs[0])?;
    ensure!(
        logits.len() == count * BINS,
        "Unexpected CREPE output shape"
    );
    let frequency_to_bin = |hz: f32| (1200.0 * (hz / 10.0).log2() - BASE_CENTS) / 20.0;
    let min_bin = frequency_to_bin(50.0).floor() as usize;
    let max_bin = frequency_to_bin(1100.0).ceil() as usize;
    let mut frequencies = Vec::with_capacity(count);
    let mut periodicities = Vec::with_capacity(count);
    for row in logits.chunks_exact(BINS) {
        let mut peak = min_bin;
        for index in min_bin + 1..max_bin {
            if row[index] > row[peak] {
                peak = index;
            }
        }
        let start = peak.saturating_sub(4).max(min_bin);
        let end = (peak + 5).min(max_bin);
        let mut total = 0.0;
        let mut weighted = 0.0;
        for (offset, logit) in row[start..end].iter().enumerate() {
            let probability = logit.max(0.0);
            total += probability;
            weighted += probability * (BASE_CENTS + (start + offset) as f32 * 20.0);
        }
        let cents = weighted / total.max(f32::MIN_POSITIVE);
        frequencies.push(10.0 * 2_f32.powf(cents / 1200.0));
        periodicities.push(row[peak]);
    }
    let median = |values: &[f32], index: usize| {
        let mut neighbors = [
            values[index.saturating_sub(1)],
            values[index],
            values[(index + 1).min(count - 1)],
        ];
        neighbors.sort_by(f32::total_cmp);
        neighbors[1]
    };
    Ok((0..count)
        .map(|index| {
            if median(&periodicities, index) >= 0.1 {
                median(&frequencies, index)
            } else {
                0.0
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_write_preserves_pitch_history_across_short_and_long_slices() {
        let mut buf = vec![0.0; 6];
        circular_write(&mut buf, &[100.0, 110.0, 120.0]);
        assert_eq!(buf, [0.0, 0.0, 0.0, 100.0, 110.0, 120.0]);
        circular_write(&mut buf, &[130.0, 140.0, 150.0, 160.0]);
        assert_eq!(buf, [110.0, 120.0, 130.0, 140.0, 150.0, 160.0]);
        circular_write(&mut buf, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        assert_eq!(buf, [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn defaults_enable_silence_front() {
        assert!(ConversionSettings::default().silence_front);
    }
}
