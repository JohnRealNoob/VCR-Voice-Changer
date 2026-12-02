use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Mutex,
};

use anyhow::{Context, Result, ensure};
use axum::{
    Json,
    body::Body,
    extract::{Path as Param, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncSeekExt, SeekFrom};
use tokio_util::io::ReaderStream;
use uuid::Uuid;

use crate::{
    api::{bad_request, field, fields, filename},
    checkpoint::{Checkpoint, write_new},
    engine::{ModelPaths, SharedEngine},
    index::Index,
    model::Backend,
    rvc, samples,
    slots::{SLOT_COUNT, Slot, Staging, atomic_write, is_onnx, is_redirect},
};

pub static MODEL_OPERATIONS: Mutex<()> = Mutex::new(());

async fn run(action: impl FnOnce() -> Result<Value> + Send + 'static) -> Response {
    match tokio::task::spawn_blocking(move || {
        let _guard = MODEL_OPERATIONS.lock().unwrap();
        action()
    })
    .await
    {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(error)) => bad_request(error),
        Err(error) => (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response(),
    }
}

pub async fn settings(State(engine): State<SharedEngine>, request: Request) -> Response {
    let form = match fields(request).await {
        Ok(form) => form,
        Err(error) => return bad_request(error),
    };
    run(move || {
        let key = field(&form, "key")?;
        let value = field(&form, "val")?;
        match key {
            "modelSlotIndex" => select_model(&engine, value.parse()?, true)?,
            "serverAudioStated" => set_server_audio(&engine, crate::engine::flag(value)?)?,
            "gpu" | "f0Detector" | "forceFp32" | "useONNX" => reconfigure(&engine, key, value)?,
            _ => update_settings(&engine, key, value)?,
        }
        let state = engine.lock().unwrap();
        Ok(state.info())
    })
    .await
}

fn set_server_audio(engine: &SharedEngine, enabled: bool) -> Result<()> {
    let control = engine
        .lock()
        .unwrap()
        .audio_control
        .clone()
        .context("Audio controller unavailable")?;
    control.set(enabled)
}

pub fn restore_selection(engine: &SharedEngine, index: i64) -> Result<()> {
    select_model(engine, index, false)?;
    engine.lock().unwrap().restore_model_settings();
    Ok(())
}

pub fn select_model(engine: &SharedEngine, index: i64, persist: bool) -> Result<()> {
    select_model_with_backend(engine, index, None, persist)
}

pub fn select_model_with_backend(
    engine: &SharedEngine,
    index: i64,
    backend_override: Option<Backend>,
    persist: bool,
) -> Result<()> {
    if index == -1 {
        let mut state = engine.lock().unwrap();
        if persist {
            state.save_settings_overrides([("modelSlotIndex", json!(-1))])?;
        }
        state.unload();
        return Ok(());
    }
    let index = u32::try_from(index)?;
    let (mut slot, backend, use_onnx) = {
        let state = engine.lock().unwrap();
        let backend = backend_override.unwrap_or(state.backend);
        if state.selected_slot == Some(index) && state.backend == backend {
            return Ok(());
        }
        let slot = state
            .slots
            .get(&index)
            .cloned()
            .with_context(|| format!("Model slot {index} is empty"))?;
        (slot, backend, state.use_onnx)
    };
    if use_onnx && ensure_exported(&mut slot)? {
        engine.lock().unwrap().slots.insert(index, slot.clone());
    }
    let paths = engine.lock().unwrap().inference_paths(&slot)?;
    if backend.is_colab() {
        ensure!(
            paths.voice.is_file(),
            "Voice model file not found: {}",
            paths.voice.display()
        );
        let mut state = engine.lock().unwrap();
        let previous = state.settings;
        state.apply_defaults(&slot);
        if persist
            && let Err(error) = state.save_settings_overrides([
                (
                    "modelSlotIndex",
                    json!(if slot.stored { i64::from(index) } else { -1 }),
                ),
                ("backend", json!(backend.name())),
                ("gpu", json!(backend.gpu())),
            ])
        {
            state.settings = previous;
            return Err(error);
        }
        state.change_colab_model(paths, backend, Some(index));
        return Ok(());
    }
    let model = paths.open(backend)?;
    let mut state = engine.lock().unwrap();
    let previous = state.settings;
    state.apply_defaults(&slot);
    if persist
        && let Err(error) = state.save_settings_overrides([
            (
                "modelSlotIndex",
                json!(if slot.stored { i64::from(index) } else { -1 }),
            ),
            ("backend", json!(backend.name())),
            ("gpu", json!(backend.gpu())),
        ])
    {
        state.settings = previous;
        return Err(error);
    }
    state.change_model(paths, backend, model, Some(index));
    Ok(())
}

pub enum InferenceSetting {
    Backend(Backend),
    PitchDetector(Option<String>),
    UseOnnx(bool),
    ForceFp32(bool),
}

pub fn update_inference(engine: &SharedEngine, change: InferenceSetting) -> Result<()> {
    let (mut backend, mut pitch, mut force_fp32, mut use_onnx) = {
        let state = engine.lock().unwrap();
        (
            state.backend,
            state.pitch_detector.clone(),
            state.force_fp32,
            state.use_onnx,
        )
    };
    match change {
        InferenceSetting::Backend(next) => backend = next,
        InferenceSetting::PitchDetector(next) => {
            if let Some(ref detector) = next {
                crate::engine::ModelPaths::default().configured(Some(detector), false)?;
            }
            pitch = next;
        }
        InferenceSetting::UseOnnx(next) => use_onnx = next,
        InferenceSetting::ForceFp32(next) => force_fp32 = next,
    }
    apply_reconfiguration(engine, backend, pitch, force_fp32, use_onnx)
}

fn reconfigure(engine: &SharedEngine, key: &str, value: &str) -> Result<()> {
    use crate::{engine::flag, model::Backend};

    let (mut backend, mut pitch, mut force_fp32, mut use_onnx) = {
        let state = engine.lock().unwrap();
        (
            state.backend,
            state.pitch_detector.clone(),
            state.force_fp32,
            state.use_onnx,
        )
    };
    match key {
        "gpu" => {
            let gpu: i32 = value.parse()?;
            backend = if gpu == -1 {
                Backend::preferred_host()
            } else {
                ensure!(gpu >= 0, "Unknown GPU device");
                let provider = if backend.gpu() == -1 {
                    Backend::available_gpu()?
                } else {
                    backend
                };
                ensure!(
                    provider != Backend::Cpu,
                    "No GPU execution provider is available"
                );
                provider.device(gpu)
            };
        }
        "f0Detector" => {
            crate::engine::ModelPaths::default().configured(Some(value), false)?;
            pitch = Some(value.into());
        }
        "forceFp32" => force_fp32 = flag(value)?,
        "useONNX" => use_onnx = flag(value)?,
        _ => unreachable!(),
    }
    apply_reconfiguration(engine, backend, pitch, force_fp32, use_onnx)
}

fn apply_reconfiguration(
    engine: &SharedEngine,
    backend: Backend,
    pitch: Option<String>,
    force_fp32: bool,
    use_onnx: bool,
) -> Result<()> {
    let (mut slot, direct, selected, current_backend) = {
        let state = engine.lock().unwrap();
        (
            state
                .selected_slot
                .and_then(|index| state.slots.get(&index).cloned()),
            state.paths.clone(),
            state.selected_slot,
            state.backend,
        )
    };
    if use_onnx
        && let Some(slot) = &mut slot
        && ensure_exported(slot)?
        && let Some(index) = selected
    {
        engine.lock().unwrap().slots.insert(index, slot.clone());
    }
    let target = slot
        .as_ref()
        .map(|slot| slot.inference_paths(use_onnx))
        .or_else(|| direct.clone());
    if backend.is_colab() {
        let configured = target
            .map(|paths| {
                ensure!(
                    paths.voice.is_file(),
                    "Voice model file not found: {}",
                    paths.voice.display()
                );
                paths.configured(pitch.as_deref(), force_fp32)
            })
            .transpose()?;
        let mut state = engine.lock().unwrap();
        state.save_settings_overrides([
            ("backend", json!(backend.name())),
            ("gpu", json!(backend.gpu())),
            ("f0Detector", json!(pitch)),
            ("forceFp32", json!(u8::from(force_fp32))),
            ("useONNX", json!(u8::from(use_onnx))),
        ])?;
        state.backend = backend;
        state.pitch_detector = pitch;
        state.force_fp32 = force_fp32;
        state.use_onnx = use_onnx;
        if let Some(paths) = configured {
            state.change_colab_model(paths, backend, selected);
        } else {
            state.disconnect_colab();
        }
        return Ok(());
    }
    let model = target
        .map(|paths| {
            let configured = paths.configured(pitch.as_deref(), force_fp32)?;
            if direct.as_ref() == Some(&configured) && backend == current_backend {
                return Ok::<_, anyhow::Error>(None);
            }
            let model = configured.open(backend)?;
            Ok(Some((configured, model)))
        })
        .transpose()?
        .flatten();

    let mut state = engine.lock().unwrap();
    state.save_settings_overrides([
        ("backend", json!(backend.name())),
        ("gpu", json!(backend.gpu())),
        ("f0Detector", json!(pitch)),
        ("forceFp32", json!(u8::from(force_fp32))),
        ("useONNX", json!(u8::from(use_onnx))),
    ])?;
    state.backend = backend;
    state.pitch_detector = pitch;
    state.force_fp32 = force_fp32;
    state.use_onnx = use_onnx;
    if let Some((paths, model)) = model {
        state.change_model(paths, backend, model, selected);
    }
    Ok(())
}

fn update_settings(engine: &SharedEngine, key: &str, value: &str) -> Result<()> {
    let restart_audio = matches!(
        key,
        "serverInputDeviceId"
            | "serverOutputDeviceId"
            | "serverMonitorDeviceId"
            | "serverAudioSampleRate"
            | "serverInputAudioSampleRate"
            | "serverOutputAudioSampleRate"
            | "serverMonitorAudioSampleRate"
            | "serverReadChunkSize"
            | "exclusiveMode"
            | "asioInputChannel"
            | "asioOutputChannel"
    );
    let (previous, control, enabled) = {
        let mut state = engine.lock().unwrap();
        let previous = (
            state.settings,
            state.input_rate,
            state.output_rate,
            state.chunk_size,
            state.disable_jit,
            state.server_audio.clone(),
        );
        state.update(key, value)?;
        if matches!(key, "passThrough" | "recordIO") {
            return Ok(());
        }
        if key == "enableServerAudio" || key == "serverAudioSampleRate" {
            let rate = if state.server_audio.enabled || key == "serverAudioSampleRate" {
                state.server_audio.rate
            } else {
                48_000
            };
            state.input_rate = rate;
            state.output_rate = rate;
        }
        if let Err(error) = state.save_settings() {
            (
                state.settings,
                state.input_rate,
                state.output_rate,
                state.chunk_size,
                state.disable_jit,
                state.server_audio,
            ) = previous;
            return Err(error);
        }
        (
            previous,
            state.audio_control.clone(),
            state.server_audio.enabled,
        )
    };
    if let Some(control) = control {
        if key == "enableServerAudio" && !enabled {
            control.set(false)?;
        } else if restart_audio && let Err(error) = control.restart() {
            {
                let mut state = engine.lock().unwrap();
                (
                    state.settings,
                    state.input_rate,
                    state.output_rate,
                    state.chunk_size,
                    state.disable_jit,
                    state.server_audio,
                ) = previous;
                state.save_settings()?;
            }
            let _ = control.set(true);
            return Err(error);
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LoadParams {
    slot: u32,
    #[serde(default)]
    voice_changer_type: Option<String>,
    #[serde(default)]
    is_sample_mode: bool,
    #[serde(default)]
    sample_id: String,
    #[serde(default)]
    params: Value,
    files: Vec<UploadFile>,
}

#[derive(Deserialize)]
struct UploadFile {
    kind: String,
    name: String,
    #[serde(default)]
    dir: String,
}

pub async fn load(State(engine): State<SharedEngine>, request: Request) -> Response {
    let form = match fields(request).await {
        Ok(form) => form,
        Err(error) => return bad_request(error),
    };
    run(move || {
        let params: LoadParams = serde_json::from_str(field(&form, "params")?)?;
        ensure!(
            params.voice_changer_type.as_deref().unwrap_or("RVC") == "RVC",
            "Unsupported voice changer type"
        );
        let (root, paths) = {
            let state = engine.lock().unwrap();
            (
                state.model_root.clone(),
                state.paths.clone().unwrap_or_default(),
            )
        };
        let stage = Slot::prepare(&root, params.slot, &paths)?;
        if params.is_sample_mode {
            let slot = samples::stage(
                &stage,
                &params.sample_id,
                params.params["useIndex"].as_bool().unwrap_or(false),
            )?;
            install(&engine, params.slot, stage, slot)?;
        } else {
            let (mut voice, mut index, mut sidecar) = (None, None, None);
            let mut accepted = Vec::new();
            for file in &params.files {
                let kind = match file.kind.as_str() {
                    "rvcModel" => &mut voice,
                    "rvcIndex" => &mut index,
                    "rvcIndexData" => &mut sidecar,
                    _ => anyhow::bail!("Invalid model file type"),
                };
                ensure!(kind.is_none(), "Duplicate {} file", file.kind);
                let name = simple_filename(&file.name)?;
                ensure!(
                    !name.eq_ignore_ascii_case("params.json"),
                    "Reserved model filename"
                );
                let source = uploaded(&file.dir, name)?;
                let destination = stage.payload.join(name);
                ensure!(!destination.exists(), "Duplicate model file name");
                fs::copy(&source, &destination)?;
                accepted.push(source);
                *kind = Some(name);
            }
            let voice = voice.context("Missing RVC model file")?;
            let expected = index
                .map(|name| Index::sidecar(&stage.payload.join(name)))
                .transpose()?
                .flatten();
            ensure!(
                expected.as_ref().map(|(name, _)| name.as_str()) == sidecar,
                "Upload the matching FAISS sidecar as rvcIndexData"
            );
            if let Some((name, length)) = expected {
                ensure!(
                    fs::metadata(stage.payload.join(name))?.len() == length,
                    "Incorrect FAISS sidecar length"
                );
            }
            let slot = stage.candidate(voice, index)?;
            install(&engine, params.slot, stage, slot)?;
            for source in accepted {
                let _ = fs::remove_file(source);
            }
        }
        Ok(json!({"status": "OK"}))
    })
    .await
}

pub fn install(engine: &SharedEngine, index: u32, stage: Staging, mut slot: Slot) -> Result<()> {
    let (active, backend, use_onnx) = {
        let state = engine.lock().unwrap();
        (
            state.selected_slot == Some(index),
            state.backend,
            state.use_onnx,
        )
    };
    let model = if active {
        if use_onnx {
            ensure_exported(&mut slot)?;
        }
        let prepared = engine.lock().unwrap().inference_paths(&slot)?;
        Some(prepared.open(backend)?)
    } else {
        None
    };
    let slot = stage.commit(slot)?;
    let mut state = engine.lock().unwrap();
    if let Some(model) = model {
        state.apply_defaults(&slot);
        let paths = state.inference_paths(&slot)?;
        state.change_model(paths, backend, model, Some(index));
    }
    state.slots.insert(index, slot);
    Ok(())
}

pub fn install_local(
    engine: &SharedEngine,
    target: Option<u32>,
    paths: &ModelPaths,
    portrait: Option<&Path>,
) -> Result<()> {
    let (root, index, backend) = {
        let state = engine.lock().unwrap();
        let root = &state.model_root;
        let index = match target {
            Some(index) => index,
            None => (0..SLOT_COUNT)
                .find(|index| {
                    !state.slots.contains_key(index) && !root.join(index.to_string()).exists()
                })
                .context("The Voice Library has no empty slots")?,
        };
        (root.clone(), index, state.backend)
    };
    let stage = Slot::prepare(&root, index, paths)?;
    let copy = |path: &Path| -> Result<String> {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .context("Invalid model filename")?;
        let name = simple_filename(name)?;
        ensure!(
            !name.eq_ignore_ascii_case("params.json"),
            "Reserved model filename"
        );
        let destination = stage.payload.join(name);
        ensure!(!destination.exists(), "Duplicate model filename");
        fs::copy(path, destination)?;
        Ok(name.to_owned())
    };
    let voice = copy(&paths.voice)?;
    let faiss = paths.index.as_deref().map(copy).transpose()?;
    if let (Some(index), Some(staged)) = (&paths.index, &faiss)
        && let Some((name, length)) = Index::sidecar(&stage.payload.join(staged))?
    {
        let sidecar = index.with_file_name(&name);
        ensure!(!is_redirect(&sidecar)?, "Invalid FAISS sidecar file");
        copy(&sidecar)
            .with_context(|| format!("Missing FAISS sidecar file {}", sidecar.display()))?;
        ensure!(
            fs::metadata(stage.payload.join(name))?.len() == length,
            "Incorrect FAISS sidecar length"
        );
    }
    let mut slot = stage.candidate(&voice, faiss.as_deref())?;
    if let Some(source) = portrait {
        let name = source
            .file_name()
            .and_then(|name| name.to_str())
            .context("Invalid image filename")?;
        let name = simple_filename(name)?;
        let bytes = read_local_portrait(source, name)?;
        write_new(&stage.payload.join(name), &bytes)?;
        slot.info["iconFile"] = json!(name);
    }
    if target.is_some() {
        activate_install(engine, stage, slot, index, backend)
    } else {
        install(engine, index, stage, slot)
    }
}

pub fn install_sample_into(
    engine: &SharedEngine,
    target: Option<u32>,
    id: &str,
    use_index: bool,
    backend: Backend,
) -> Result<()> {
    let (root, index, assets) = {
        let state = engine.lock().unwrap();
        let root = state.model_root.clone();
        let index = match target {
            Some(index) => index,
            None => (0..SLOT_COUNT)
                .find(|index| {
                    !state.slots.contains_key(index) && !root.join(index.to_string()).exists()
                })
                .context("The Voice Library has no empty slots")?,
        };
        (root, index, state.paths.clone().unwrap_or_default())
    };
    let stage = Slot::prepare(&root, index, &assets)?;
    let slot = samples::stage(&stage, id, use_index)?;
    activate_install(engine, stage, slot, index, backend)
}

pub fn delete_slot(engine: &SharedEngine, index: u32) -> Result<()> {
    let (root, was_selected) = {
        let state = engine.lock().unwrap();
        ensure!(!state.local, "Stop conversion before deleting a voice slot");
        let slot = state
            .slots
            .get(&index)
            .with_context(|| format!("Slot {index} is empty"))?;
        ensure!(slot.stored, "Only saved library slots can be deleted");
        (state.model_root.clone(), state.selected_slot == Some(index))
    };
    Slot::remove(&root, index)?;
    let mut state = engine.lock().unwrap();
    state.slots.remove(&index);
    if was_selected {
        state.unload();
        state.save_settings_overrides([("modelSlotIndex", json!(-1))])?;
    }
    Ok(())
}

fn activate_install(
    engine: &SharedEngine,
    stage: Staging,
    mut slot: Slot,
    index: u32,
    backend: Backend,
) -> Result<()> {
    if engine.lock().unwrap().use_onnx {
        ensure_exported(&mut slot)?;
    }
    let paths = engine.lock().unwrap().inference_paths(&slot)?;
    if backend.is_colab() {
        ensure!(
            paths.voice.is_file(),
            "Voice model file not found: {}",
            paths.voice.display()
        );
        let slot = stage.commit(slot)?;
        let mut state = engine.lock().unwrap();
        let paths = state.inference_paths(&slot)?;
        state.apply_defaults(&slot);
        state.slots.insert(index, slot);
        state.change_colab_model(paths, backend, Some(index));
        state.save_settings().with_context(|| {
            format!(
                "Slot {index} was installed and loaded, but startup settings could not be saved"
            )
        })?;
        return Ok(());
    }
    let model = paths.open(backend)?;
    let slot = stage.commit(slot)?;
    let mut state = engine.lock().unwrap();
    let paths = state.inference_paths(&slot)?;
    state.apply_defaults(&slot);
    state.slots.insert(index, slot);
    state.change_model(paths, backend, model, Some(index));
    state.save_settings().with_context(|| {
        format!("Slot {index} was installed and loaded, but startup settings could not be saved")
    })?;
    Ok(())
}

pub async fn export(State(engine): State<SharedEngine>) -> Response {
    run(move || {
        let slot_id = engine.lock().unwrap().selected_slot;
        if let Some(slot_id) = slot_id {
            let slot = engine.lock().unwrap().slots.get(&slot_id).cloned();
            if slot.is_some_and(|slot| slot.stored && !is_onnx(&slot.paths.voice)) {
                export_slot_onnx(&engine, slot_id)?;
            }
        }
        Ok(Value::Null)
    })
    .await
}

pub fn export_slot_onnx(engine: &SharedEngine, slot_id: u32) -> Result<()> {
    let slot = engine
        .lock()
        .unwrap()
        .slots
        .get(&slot_id)
        .cloned()
        .filter(|slot| slot.stored)
        .context("Slot has no stored model")?;
    ensure!(
        !is_onnx(&slot.paths.voice),
        "Slot model is already in ONNX format"
    );
    let (index, destination) = export_slot(&slot)?;
    let mut state = engine.lock().unwrap();
    let slot = state.slots.get_mut(&index).context("Slot was removed")?;
    slot.update_info(export_fields(slot, &destination))
}

fn export_slot(slot: &Slot) -> Result<(u32, PathBuf)> {
    let destination = slot.paths.voice.with_extension("onnx");
    let name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .context("Invalid ONNX export name")?;
    ensure!(
        ["indexFile", "iconFile"].into_iter().all(|key| {
            !slot.info[key]
                .as_str()
                .is_some_and(|file| file.eq_ignore_ascii_case(name))
        }),
        "ONNX filename conflicts with a slot asset"
    );
    ensure!(!is_redirect(&destination)?, "Invalid ONNX export file");
    atomic_write(&destination, &rvc::export(&slot.paths.voice)?)?;
    Ok((
        slot.info["slotIndex"]
            .as_u64()
            .context("Slot is missing an index")? as u32,
        destination,
    ))
}

fn export_fields(slot: &Slot, path: &Path) -> [(&'static str, Value); 2] {
    [
        (
            "modelFileOnnx",
            json!(path.file_name().and_then(|name| name.to_str())),
        ),
        (
            "modelTypeOnnx",
            json!(if slot.info["f0"] == true {
                "onnxRVC"
            } else {
                "onnxRVCNono"
            }),
        ),
    ]
}

fn ensure_exported(slot: &mut Slot) -> Result<bool> {
    if !slot.stored || is_onnx(&slot.paths.voice) || is_onnx(&slot.inference_paths(true).voice) {
        return Ok(false);
    }
    let (_, path) = export_slot(slot)?;
    slot.update_info(export_fields(slot, &path))?;
    Ok(true)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MergeRequest {
    voice_changer_type: String,
    files: Vec<MergeFile>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MergeFile {
    slot_index: u32,
    strength: f32,
}

pub async fn merge(State(engine): State<SharedEngine>, request: Request) -> Response {
    let form = match fields(request).await {
        Ok(form) => form,
        Err(error) => return bad_request(error),
    };
    run(move || {
        let request: MergeRequest = serde_json::from_str(field(&form, "request")?)?;
        if request.voice_changer_type == "RVC" {
            let inputs = {
                let state = engine.lock().unwrap();
                request
                    .files
                    .iter()
                    .filter(|file| file.strength != 0.0)
                    .map(|file| {
                        let slot = state
                            .slots
                            .get(&file.slot_index)
                            .with_context(|| format!("Slot {} is empty", file.slot_index))?;
                        Ok((slot.paths.voice.clone(), file.strength))
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            let model = Checkpoint::merge(&inputs)?;
            let root = Path::new("tmp");
            fs::create_dir_all(root)?;
            let temp = root.join(format!(".merge-{}", Uuid::new_v4()));
            model.save_pytorch(&temp)?;
            if let Err(error) = fs::rename(&temp, root.join("merged.pth")) {
                let _ = fs::remove_file(temp);
                return Err(error.into());
            }
        }
        Ok(engine.lock().unwrap().info())
    })
    .await
}

pub async fn defaults(State(engine): State<SharedEngine>) -> Response {
    run(move || {
        let mut state = engine.lock().unwrap();
        state.save_defaults()?;
        Ok(state.info())
    })
    .await
}

#[derive(Deserialize)]
struct InfoRequest {
    slot: Value,
    key: String,
    val: Value,
}

pub async fn update_info(State(engine): State<SharedEngine>, request: Request) -> Response {
    let form = match fields(request).await {
        Ok(form) => form,
        Err(error) => return bad_request(error),
    };
    run(move || {
        let update: InfoRequest = serde_json::from_str(field(&form, "newData")?)?;
        let id = update
            .slot
            .as_i64()
            .or_else(|| update.slot.as_str()?.parse().ok())
            .context("Invalid model slot index")?;
        ensure!(
            matches!(
                update.key.as_str(),
                "name"
                    | "description"
                    | "credit"
                    | "termsOfUseUrl"
                    | "speakers"
                    | "defaultTune"
                    | "defaultFormantShift"
                    | "defaultIndexRatio"
                    | "defaultProtect"
            ),
            "Unsupported model metadata field"
        );
        let value = if update.key == "speakers" {
            let parsed = match update.val.as_str() {
                Some(value) => serde_json::from_str(value)?,
                None => update.val,
            };
            ensure!(parsed.is_object(), "Speakers must be an object");
            parsed
        } else {
            update.val
        };
        let mut state = engine.lock().unwrap();
        if let Some(slot) = u32::try_from(id)
            .ok()
            .and_then(|id| state.slots.get_mut(&id))
        {
            slot.update_info([(update.key, value)])?;
        }
        Ok(state.info())
    })
    .await
}

#[derive(Deserialize)]
struct AssetRequest {
    slot: u32,
    file: String,
    name: String,
}

pub async fn asset(State(engine): State<SharedEngine>, request: Request) -> Response {
    let form = match fields(request).await {
        Ok(form) => form,
        Err(error) => return bad_request(error),
    };
    run(move || {
        let params: AssetRequest = serde_json::from_str(field(&form, "params")?)?;
        ensure!(params.name == "iconFile", "Unsupported model asset");
        let name = simple_filename(&params.file)?;
        let source = uploaded("", name)?;
        let bytes = read_slot_icon(&source, name)?;
        let info = copy_slot_icon(&engine, params.slot, name, &bytes)?;
        let _ = fs::remove_file(source);
        Ok(info)
    })
    .await
}

pub fn install_icon_local(engine: &SharedEngine, slot_id: u32, source: &Path) -> Result<()> {
    ensure!(source.is_file(), "Select an image file");
    let name = source
        .file_name()
        .and_then(|name| name.to_str())
        .context("Invalid image filename")?;
    let name = simple_filename(name)?;
    let bytes = read_local_portrait(source, name)?;
    copy_slot_icon(engine, slot_id, name, &bytes).map(|_| ())
}

fn copy_slot_icon(engine: &SharedEngine, slot_id: u32, name: &str, bytes: &[u8]) -> Result<Value> {
    let mut state = engine.lock().unwrap();
    let slot = state
        .slots
        .get_mut(&slot_id)
        .filter(|slot| slot.stored)
        .context("Slot has no model")?;
    let dir = slot.paths.voice.parent().context("Invalid model slot")?;
    let destination = dir.join(name);
    ensure!(
        !is_redirect(dir)? && !is_redirect(&destination)?,
        "Invalid asset destination"
    );
    ensure!(
        ["modelFile", "modelFileOnnx", "indexFile"]
            .iter()
            .all(|key| !slot.info[key]
                .as_str()
                .is_some_and(|value| value.eq_ignore_ascii_case(name))),
        "Invalid asset filename"
    );
    if destination.exists() {
        atomic_write(&destination, bytes)?;
    } else {
        write_new(&destination, bytes)?;
    }
    slot.update_info([("iconFile", json!(name))])?;
    Ok(state.info())
}

fn read_local_portrait(source: &Path, name: &str) -> Result<Vec<u8>> {
    let bytes = read_slot_icon(source, name)?;
    let format = image::ImageFormat::from_path(name)?;
    image::load_from_memory_with_format(&bytes, format)
        .context("Could not open portrait as a PNG or JPEG image")?;
    Ok(bytes)
}

fn read_slot_icon(source: &Path, name: &str) -> Result<Vec<u8>> {
    let extension = Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    ensure!(
        matches!(extension.as_str(), "png" | "jpg" | "jpeg" | "gif"),
        "Invalid asset format"
    );
    ensure!(!is_redirect(source)?, "Invalid asset source");
    ensure!(
        fs::metadata(source)?.len() <= 16 << 20,
        "Model icon is too large"
    );
    let mut bytes = Vec::new();
    fs::File::open(source)?
        .take((16 << 20) + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 16 << 20, "Model icon is too large");
    Ok(bytes)
}

fn simple_filename(name: &str) -> Result<&str> {
    let plain = filename(name)?;
    ensure!(name == plain, "Invalid filename");
    Ok(name)
}

fn uploaded(dir: &str, name: &str) -> Result<PathBuf> {
    let root = fs::canonicalize("uploads")?;
    let source = fs::canonicalize(root.join(dir).join(name))?;
    ensure!(
        source.starts_with(&root) && source.is_file(),
        "Invalid uploaded file"
    );
    Ok(source)
}

pub async fn model_file(
    State(engine): State<SharedEngine>,
    Param((id, name)): Param<(u32, String)>,
    headers: HeaderMap,
) -> Response {
    if id >= SLOT_COUNT || simple_filename(&name).is_err() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let Ok(root) =
        tokio::task::spawn_blocking(move || engine.lock().unwrap().model_root.clone()).await
    else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let dir = root.join(id.to_string());
    if is_redirect(&dir).unwrap_or(true) {
        return StatusCode::NOT_FOUND.into_response();
    }
    serve_file(dir.join(name), &headers).await
}

pub async fn tmp_file(Param(name): Param<String>, headers: HeaderMap) -> Response {
    if !matches!(name.as_str(), "merged.pth" | "in.wav" | "out.wav") {
        return StatusCode::NOT_FOUND.into_response();
    }
    serve_file(Path::new("tmp").join(name), &headers).await
}

async fn serve_file(path: PathBuf, headers: &HeaderMap) -> Response {
    if is_redirect(&path).unwrap_or(true) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let mime = match path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "json" => "application/json",
        "wav" => "audio/wav",
        _ => "application/octet-stream",
    };
    let Ok(mut file) = tokio::fs::File::open(path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(meta) = file.metadata().await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !meta.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let length = meta.len();
    let mut status = StatusCode::OK;
    let mut fields = vec![
        (header::CONTENT_TYPE, mime.to_owned()),
        (header::ACCEPT_RANGES, "bytes".to_owned()),
    ];
    let take = if let Some(range) = headers.get(header::RANGE) {
        let Some((start, end)) = range
            .to_str()
            .ok()
            .and_then(|value| byte_range(value, length))
        else {
            return (
                StatusCode::RANGE_NOT_SATISFIABLE,
                [(header::CONTENT_RANGE, format!("bytes */{length}"))],
            )
                .into_response();
        };
        if file.seek(SeekFrom::Start(start)).await.is_err() {
            return StatusCode::INTERNAL_SERVER_ERROR.into_response();
        }
        status = StatusCode::PARTIAL_CONTENT;
        fields.push((
            header::CONTENT_RANGE,
            format!("bytes {start}-{end}/{length}"),
        ));
        end - start + 1
    } else {
        length
    };
    fields.push((header::CONTENT_LENGTH, take.to_string()));
    let mut response = (
        status,
        Body::from_stream(ReaderStream::new(file.take(take))),
    )
        .into_response();
    response.headers_mut().extend(
        fields
            .into_iter()
            .map(|(key, value)| (key, value.parse().unwrap())),
    );
    response
}

fn byte_range(value: &str, length: u64) -> Option<(u64, u64)> {
    let maximum = length.checked_sub(1)?;
    let (start, end) = value.strip_prefix("bytes=")?.split_once('-')?;
    if start.is_empty() {
        let count: u64 = end.parse().ok()?;
        return (count != 0).then(|| (length.saturating_sub(count), maximum));
    }
    let start = start.parse().ok()?;
    let end = if end.is_empty() {
        maximum
    } else {
        end.parse::<u64>().ok()?.min(maximum)
    };
    (start <= end).then_some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serves_open_ended_and_suffix_ranges_for_wave_seeking() {
        assert_eq!(byte_range("bytes=44-94", 100), Some((44, 94)));
        assert_eq!(byte_range("bytes=44-", 100), Some((44, 99)));
        assert_eq!(byte_range("bytes=-10", 100), Some((90, 99)));
        assert_eq!(byte_range("bytes=100-", 100), None);
        assert_eq!(byte_range("bytes=44-94,96-99", 100), None);
    }

    #[test]
    fn library_import_preserves_voice_and_portrait_after_restart() -> Result<()> {
        let directory = std::env::temp_dir().join(format!("vc-rust-library-{}", Uuid::new_v4()));
        fs::create_dir(&directory)?;
        let result = (|| {
            let mut state = crate::engine::Engine::default();
            state.model_root = directory.join("model_dir");
            let engine = SharedEngine::new(Mutex::new(state));
            let paths = ModelPaths {
                voice: directory.join("Voice.safetensors"),
                contentvec: directory.join("missing-contentvec.onnx"),
                ..ModelPaths::default()
            };
            // Metadata is enough to register a voice without opening inference sessions.
            Checkpoint {
                metadata: [(
                    "config".to_owned(),
                    json!([
                        1,
                        1,
                        2,
                        2,
                        2,
                        1,
                        1,
                        3,
                        0,
                        "1",
                        [3],
                        [[1, 3, 5]],
                        [10, 4, 8],
                        8,
                        [16, 8, 16],
                        1,
                        2,
                        32000
                    ]),
                )]
                .into(),
                weights: Default::default(),
            }
            .save(&paths.voice)?;
            let portrait = directory.join("Portrait.png");
            fs::write(&portrait, b"invalid image")?;
            assert!(install_local(&engine, None, &paths, Some(&portrait)).is_err());
            assert!(engine.lock().unwrap().slots.is_empty());
            assert!(!directory.join("model_dir/0").exists());

            image::RgbImage::new(1, 1).save(&portrait)?;
            install_local(&engine, None, &paths, Some(&portrait))?;
            install_local(&engine, None, &paths, None)?;
            assert_eq!(engine.lock().unwrap().selected_slot, None);
            fs::remove_file(paths.voice)?;
            fs::remove_file(portrait)?;

            let stored = Slot::read_all(&directory.join("model_dir"));
            assert_eq!(stored.keys().copied().collect::<Vec<_>>(), [0, 1]);
            assert!(stored[&0].paths.voice.is_file());
            assert_eq!(stored[&0].info["iconFile"], "Portrait.png");
            assert!(image::open(directory.join("model_dir/0/Portrait.png")).is_ok());
            Ok(())
        })();
        fs::remove_dir_all(directory).ok();
        result
    }

    #[test]
    fn delete_slot_removes_directory_and_unloads_active_slot() -> Result<()> {
        let directory = std::env::temp_dir().join(format!("vc-rust-delete-{}", Uuid::new_v4()));
        fs::create_dir(&directory)?;
        let result = (|| {
            let mut state = crate::engine::Engine::default();
            state.model_root = directory.join("model_dir");
            let paths = ModelPaths {
                voice: directory.join("Voice.safetensors"),
                contentvec: directory.join("missing-contentvec.onnx"),
                ..ModelPaths::default()
            };
            Checkpoint {
                metadata: [(
                    "config".to_owned(),
                    json!([
                        1,
                        1,
                        2,
                        2,
                        2,
                        1,
                        1,
                        3,
                        0,
                        "1",
                        [3],
                        [[1, 3, 5]],
                        [10, 4, 8],
                        8,
                        [16, 8, 16],
                        1,
                        2,
                        32000
                    ]),
                )]
                .into(),
                weights: Default::default(),
            }
            .save(&paths.voice)?;
            let engine = SharedEngine::new(Mutex::new(std::mem::take(&mut state)));
            install_local(&engine, None, &paths, None)?;
            assert!(directory.join("model_dir/0").is_dir());

            {
                let mut guard = engine.lock().unwrap();
                guard.selected_slot = Some(0);
            }
            delete_slot(&engine, 0)?;

            let guard = engine.lock().unwrap();
            assert!(!guard.slots.contains_key(&0));
            assert_eq!(guard.selected_slot, None);
            assert!(!directory.join("model_dir/0").exists());
            Ok(())
        })();
        fs::remove_dir_all(directory).ok();
        result
    }
}
