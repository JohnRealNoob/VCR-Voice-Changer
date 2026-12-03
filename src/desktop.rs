use std::{
    collections::{BTreeSet, VecDeque},
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, TryRecvError},
    },
    time::{Duration, Instant},
};

use eframe::egui::{
    self, Align, Color32, ComboBox, CornerRadius, FontId, Id, Layout, RichText, SliderClamping,
    Stroke, StrokeKind, Vec2, WidgetInfo, WidgetType,
};

use crate::{
    audio::{self, LiveAudio},
    engine::{Engine, ModelPaths, SharedEngine},
    model::{Backend, ColabGpu, ConversionSettings},
    studio::{self, Palette, PillStyle, PortraitCache, ThemeMode},
};

const MAX_SPARKLINE_POINTS: usize = 50;
const WORKSPACE_MAX_WIDTH: f32 = 1240.0;
const PITCH_DETECTORS: &[(&str, &str)] = &[
    ("rmvpe_onnx", "RMVPE (ONNX)"),
    ("rmvpe", "RMVPE (PyTorch)"),
    ("fcpe_onnx", "FCPE (ONNX)"),
    ("fcpe", "FCPE (PyTorch)"),
    ("crepe_tiny_onnx", "CREPE Tiny (ONNX)"),
    ("crepe_tiny", "CREPE Tiny (PyTorch)"),
    ("crepe_full_onnx", "CREPE Full (ONNX)"),
    ("crepe_full", "CREPE Full (PyTorch)"),
];
#[cfg(windows)]
const SAMPLE_RATES: &[u32] = &[16_000, 32_000, 44_100, 48_000, 96_000, 192_000];

pub fn run(
    engine: SharedEngine,
    address: SocketAddr,
    server_error: Arc<Mutex<Option<String>>>,
) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 820.0])
            .with_min_inner_size([760.0, 580.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Voice Changer",
        options,
        Box::new(move |context| {
            studio::apply_theme(&context.egui_ctx, ThemeMode::Dark);
            Ok(Box::new(Desktop::new(engine, address, server_error)))
        }),
    )
    .map_err(|error| anyhow::anyhow!("{error}"))
}

type DeviceList = Vec<(String, cpal::Device)>;
type ModelLoad = anyhow::Result<()>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LibrarySort {
    Slot,
    Name,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ManageScreen {
    List,
    Upload(Option<u32>),
    DownloadSample(Option<u32>),
    Edit(u32),
    ConfirmDelete(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Modal {
    ManageModels(ManageScreen),
    MergeLab,
    AdvancedSettings,
    ServerInfo,
    PassThroughConfirm,
    QuickLoad,
    ResetConfirm,
}

#[derive(Clone)]
struct SlotView {
    id: u32,
    name: String,
    description: String,
    credit: String,
    terms_url: String,
    model_type: String,
    version: String,
    is_onnx: bool,
    has_exported_onnx: bool,
    has_index: bool,
    f0: bool,
    sampling_rate: u32,
    embedder: String,
    emb_channels: i64,
    icon_path: Option<PathBuf>,
    speakers: Vec<(i64, String)>,
    stored: bool,
    voice_path: PathBuf,
}

#[derive(Clone)]
struct SampleView {
    id: String,
    name: String,
    lang: String,
    terms_url: String,
    model_type: String,
    f0: bool,
}

#[derive(Default, Clone)]
struct LibrarySnapshot {
    slots: Vec<SlotView>,
    active: Option<u32>,
    samples: Vec<SampleView>,
    gpus: Vec<(i32, String, String)>,
}

impl LibrarySnapshot {
    fn from_engine(state: &Engine) -> Self {
        let slots = state
            .slots
            .iter()
            .map(|(&id, slot)| {
                let info = &slot.info;
                let name = info["name"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| {
                        slot.paths
                            .voice
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Voice model")
                            .to_owned()
                    });
                let icon_path = info["iconFile"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .and_then(|file| {
                        crate::api::filename(file)
                            .ok()
                            .and_then(|safe| slot.paths.voice.parent().map(|dir| dir.join(safe)))
                    })
                    .filter(|path| path.is_file());
                let mut speakers: Vec<(i64, String)> = info["speakers"]
                    .as_object()
                    .map(|obj| {
                        obj.iter()
                            .filter_map(|(k, v)| {
                                let sid = k.parse::<i64>().ok()?;
                                let label = v.as_str().unwrap_or(k).to_owned();
                                Some((sid, label))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                speakers.sort_by_key(|(id, _)| *id);

                let model_type = if crate::slots::is_onnx(&slot.paths.voice) {
                    info["modelTypeOnnx"]
                        .as_str()
                        .or_else(|| info["modelType"].as_str())
                        .unwrap_or("ONNX RVC")
                        .to_owned()
                } else {
                    info["modelType"]
                        .as_str()
                        .unwrap_or("PyTorch RVC")
                        .to_owned()
                };
                let exported = info["modelFileOnnx"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .and_then(|file| slot.paths.voice.parent().map(|dir| dir.join(file)))
                    .is_some_and(|path| path.is_file());

                SlotView {
                    id,
                    name,
                    description: info["description"].as_str().unwrap_or_default().to_owned(),
                    credit: info["credit"].as_str().unwrap_or_default().to_owned(),
                    terms_url: info["termsOfUseUrl"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    model_type,
                    version: info["version"].as_str().unwrap_or("v2").to_owned(),
                    is_onnx: crate::slots::is_onnx(&slot.paths.voice),
                    has_exported_onnx: exported,
                    has_index: slot.paths.index.as_ref().is_some_and(|path| path.is_file()),
                    f0: info["f0"].as_bool().unwrap_or(true),
                    sampling_rate: info["samplingRate"].as_u64().unwrap_or(48_000) as u32,
                    embedder: info["embedder"]
                        .as_str()
                        .unwrap_or("hubert_base")
                        .to_owned(),
                    emb_channels: info["embChannels"].as_i64().unwrap_or(256),
                    icon_path,
                    speakers,
                    stored: slot.stored,
                    voice_path: slot.paths.voice.clone(),
                }
            })
            .collect();

        let samples = state
            .sample_models
            .iter()
            .filter_map(|sample| {
                Some(SampleView {
                    id: sample["id"].as_str()?.to_owned(),
                    name: sample["name"].as_str()?.to_owned(),
                    lang: sample["lang"].as_str().unwrap_or_default().to_owned(),
                    terms_url: sample["termsOfUseUrl"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    model_type: sample["modelType"].as_str().unwrap_or("RVC").to_owned(),
                    f0: sample["f0"].as_bool().unwrap_or(true),
                })
            })
            .collect();

        let gpus = state
            .gpus
            .iter()
            .filter_map(|gpu| {
                Some((
                    i32::try_from(gpu["id"].as_i64()?).ok()?,
                    gpu["name"].as_str()?.to_owned(),
                    gpu["backend"].as_str().unwrap_or_default().to_owned(),
                ))
            })
            .collect();

        Self {
            slots,
            active: state.selected_slot,
            samples,
            gpus,
        }
    }

    fn active_slot(&self) -> Option<&SlotView> {
        let active = self.active?;
        self.slots.iter().find(|slot| slot.id == active)
    }

    fn slot(&self, id: u32) -> Option<&SlotView> {
        self.slots.iter().find(|slot| slot.id == id)
    }
}

#[derive(Default)]
struct EditDraft {
    slot_id: Option<u32>,
    name: String,
    description: String,
    credit: String,
    terms_url: String,
    speakers: Vec<(String, String)>,
    validation_error: Option<String>,
}

struct ColabConnectTask {
    cancel: Arc<std::sync::atomic::AtomicBool>,
    status: Arc<Mutex<String>>,
    rx: Receiver<anyhow::Result<crate::colab::ColabSession>>,
}

struct Desktop {
    engine: SharedEngine,
    address: SocketAddr,
    server_error: Arc<Mutex<Option<String>>>,
    server_error_dismissed: bool,
    live: Option<LiveAudio>,
    loading: Option<(Receiver<ModelLoad>, &'static str, &'static str)>,
    loaded: String,
    error: Option<String>,
    status: Option<String>,

    theme: ThemeMode,
    applied_theme: Option<ThemeMode>,
    sort_by: LibrarySort,
    ui_prefs_dirty: bool,
    library_search: String,
    library_show_all: bool,
    portraits: PortraitCache,
    modal: Option<Modal>,
    copied_feedback: Option<(&'static str, Instant)>,

    // Audio routing (CPAL)
    input: DeviceList,
    output: DeviceList,
    input_index: Option<usize>,
    output_index: Option<usize>,
    monitor_index: Option<usize>,
    gain: f32,
    monitor_gain: f32,
    input_gain: f32,
    audio_preferences_dirty: bool,

    // Audio routing (PortAudio on Windows)
    #[cfg(windows)]
    portaudio_audio: audio::ServerAudio,
    #[cfg(windows)]
    portaudio_dirty: bool,
    host_api_filter: String,

    // Engine/model state cache (never gated on try_lock during render)
    backend: Backend,
    paths: ModelPaths,
    quick_paths: ModelPaths,
    pitch_detector: Option<String>,
    use_onnx: bool,
    force_fp32: bool,
    controls: ConversionSettings,
    chunk_size: u32,
    pass_through: bool,
    recording: bool,
    skip_passthrough_confirm: bool,
    model_ready: bool,
    server_local: bool,
    controls_dirty: bool,
    pass_through_dirty: bool,
    recording_dirty: bool,
    save_settings_at: Option<Instant>,
    library: LibrarySnapshot,
    engine_model_key: (Option<u32>, Option<PathBuf>, Backend),
    engine_config_key: (Option<String>, bool, bool),

    // Live telemetry cache
    live_volume: f32,
    live_processing_ms: f32,
    live_block_ms: f32,
    live_buffer_ms: f32,
    last_meter_sequence: u64,
    sparkline: VecDeque<f32>,

    // Modal working states
    manage_show_empty: bool,
    manage_search: String,
    upload_paths: ModelPaths,
    upload_portrait: PathBuf,
    sample_lang_filter: String,
    sample_index: bool,
    sample_confirm_overwrite: Option<(u32, String)>,
    edit_draft: EditDraft,
    merge_rows: Vec<(Option<u32>, u32)>,
    merge_target_slot: u32,
    merge_confirm_overwrite: Option<u32>,
    server_info_cache: String,
    colab_connecting: Option<ColabConnectTask>,
}

impl Desktop {
    fn new(
        engine: SharedEngine,
        address: SocketAddr,
        server_error: Arc<Mutex<Option<String>>>,
    ) -> Self {
        let (
            mut paths,
            has_loaded_paths,
            backend,
            pitch_detector,
            use_onnx,
            force_fp32,
            controls,
            chunk_size,
            pass_through,
            audio,
            recording,
            model_ready,
            server_local,
            library,
            engine_model_key,
            engine_config_key,
            info_json,
            ui_theme,
            ui_library_sort,
        ) = {
            let state = engine.lock().unwrap();
            (
                state.paths.clone().unwrap_or_default(),
                state.paths.is_some(),
                state.backend,
                state.pitch_detector.clone(),
                state.use_onnx,
                state.force_fp32,
                state.settings,
                state.chunk_size,
                state.pass_through,
                state.server_audio.clone(),
                state.recording(),
                state.ready(),
                state.local,
                LibrarySnapshot::from_engine(&state),
                (
                    state.selected_slot,
                    state.paths.as_ref().map(|p| p.voice.clone()),
                    state.backend,
                ),
                (
                    state.pitch_detector.clone(),
                    state.use_onnx,
                    state.force_fp32,
                ),
                serde_json::to_string_pretty(&state.info()).unwrap_or_default(),
                state.ui_theme.clone(),
                state.ui_library_sort.clone(),
            )
        };
        if !has_loaded_paths
            && let Some(detector) = pitch_detector.as_deref()
            && let Ok(preview) = paths.configured(Some(detector), force_fp32)
        {
            paths.pitch = preview.pitch;
        }
        let loaded = paths
            .voice
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let quick_paths = paths.clone();
        let theme = ThemeMode::from_str_lossy(&ui_theme);
        let sort_by = if ui_library_sort == "name" {
            LibrarySort::Name
        } else {
            LibrarySort::Slot
        };
        let mut app = Self {
            engine,
            address,
            server_error,
            server_error_dismissed: false,
            live: None,
            loading: None,
            loaded,
            error: None,
            status: None,
            theme,
            applied_theme: None,
            sort_by,
            ui_prefs_dirty: false,
            library_search: String::new(),
            library_show_all: false,
            portraits: PortraitCache::default(),
            modal: None,
            copied_feedback: None,
            input: Vec::new(),
            output: Vec::new(),
            input_index: None,
            output_index: None,
            monitor_index: None,
            gain: audio.output_gain,
            monitor_gain: audio.monitor_gain,
            input_gain: audio.input_gain,
            audio_preferences_dirty: false,
            #[cfg(windows)]
            portaudio_audio: audio.clone(),
            #[cfg(windows)]
            portaudio_dirty: false,
            host_api_filter: "ALL".into(),
            backend,
            paths,
            quick_paths,
            pitch_detector,
            use_onnx,
            force_fp32,
            controls,
            chunk_size,
            pass_through,
            recording,
            skip_passthrough_confirm: false,
            model_ready,
            server_local,
            controls_dirty: false,
            pass_through_dirty: false,
            recording_dirty: false,
            save_settings_at: None,
            library,
            engine_model_key,
            engine_config_key,
            live_volume: 0.0,
            live_processing_ms: 0.0,
            live_block_ms: 0.0,
            live_buffer_ms: 0.0,
            last_meter_sequence: 0,
            sparkline: VecDeque::with_capacity(MAX_SPARKLINE_POINTS),
            manage_show_empty: false,
            manage_search: String::new(),
            upload_paths: ModelPaths::default(),
            upload_portrait: PathBuf::new(),
            sample_lang_filter: "All".into(),
            sample_index: true,
            sample_confirm_overwrite: None,
            edit_draft: EditDraft::default(),
            merge_rows: vec![(None, 50), (None, 50)],
            merge_target_slot: 0,
            merge_confirm_overwrite: None,
            server_info_cache: info_json,
            colab_connecting: None,
        };
        app.init_devices(&audio);
        app
    }

    fn init_devices(&mut self, audio: &audio::ServerAudio) {
        if portaudio_configured() {
            #[cfg(windows)]
            {
                if self.portaudio_audio.input_devices.is_empty() {
                    self.portaudio_audio.input_devices = audio::list_devices(true);
                }
                if self.portaudio_audio.output_devices.is_empty() {
                    self.portaudio_audio.output_devices = audio::list_devices(false);
                }
                let before = (
                    self.portaudio_audio.input_id,
                    self.portaudio_audio.output_id,
                    self.portaudio_audio.monitor_id,
                    self.portaudio_audio.input_name.clone(),
                    self.portaudio_audio.output_name.clone(),
                    self.portaudio_audio.monitor_name.clone(),
                );
                resolve_portaudio_devices(&mut self.portaudio_audio);
                let after = (
                    self.portaudio_audio.input_id,
                    self.portaudio_audio.output_id,
                    self.portaudio_audio.monitor_id,
                    self.portaudio_audio.input_name.clone(),
                    self.portaudio_audio.output_name.clone(),
                    self.portaudio_audio.monitor_name.clone(),
                );
                let mut state = self.engine.lock().unwrap();
                if state.server_audio.input_devices.is_empty() {
                    state.server_audio.input_devices = self.portaudio_audio.input_devices.clone();
                }
                if state.server_audio.output_devices.is_empty() {
                    state.server_audio.output_devices = self.portaudio_audio.output_devices.clone();
                }
                if before != after {
                    state.server_audio.input_id = self.portaudio_audio.input_id;
                    state.server_audio.output_id = self.portaudio_audio.output_id;
                    state.server_audio.monitor_id = self.portaudio_audio.monitor_id;
                    state.server_audio.input_name = self.portaudio_audio.input_name.clone();
                    state.server_audio.output_name = self.portaudio_audio.output_name.clone();
                    state.server_audio.monitor_name = self.portaudio_audio.monitor_name.clone();
                    self.save_settings_at = Some(Instant::now() + Duration::from_millis(300));
                }
            }
        } else {
            self.refresh_devices();
            let input_names: Vec<_> = self.input.iter().map(|(name, _)| name.clone()).collect();
            let output_names: Vec<_> = self.output.iter().map(|(name, _)| name.clone()).collect();
            self.input_index = audio::resolve_named_index(
                &input_names,
                audio.input_name.as_deref(),
                audio.input_id,
            );
            self.output_index = audio::resolve_named_index(
                &output_names,
                audio.output_name.as_deref(),
                audio.output_id,
            );
            self.monitor_index = audio::resolve_named_index(
                &output_names,
                audio.monitor_name.as_deref(),
                audio.monitor_id,
            );
            let resolved_id = |index: Option<usize>| index.map_or(-1, |id| id as i32);
            fn resolved_name(list: &DeviceList, index: Option<usize>) -> Option<&str> {
                index
                    .and_then(|id| list.get(id))
                    .map(|(name, _)| name.as_str())
            }
            if resolved_id(self.input_index) != audio.input_id
                || resolved_id(self.output_index) != audio.output_id
                || resolved_id(self.monitor_index) != audio.monitor_id
                || resolved_name(&self.input, self.input_index) != audio.input_name.as_deref()
                || resolved_name(&self.output, self.output_index) != audio.output_name.as_deref()
                || resolved_name(&self.output, self.monitor_index) != audio.monitor_name.as_deref()
            {
                self.audio_preferences_dirty = true;
            }
        }
    }

    fn refresh_devices(&mut self) {
        if portaudio_configured() {
            #[cfg(windows)]
            {
                let input_devices = audio::list_devices(true);
                let output_devices = audio::list_devices(false);
                self.portaudio_audio.input_devices = input_devices.clone();
                self.portaudio_audio.output_devices = output_devices.clone();
                resolve_portaudio_devices(&mut self.portaudio_audio);
                if let Ok(mut state) = self.engine.try_lock() {
                    state.server_audio.input_devices = input_devices;
                    state.server_audio.output_devices = output_devices;
                }
                self.portaudio_dirty = true;
            }
            return;
        }
        let selected_name = |list: &DeviceList, index: Option<usize>| -> Option<String> {
            index
                .and_then(|i| list.get(i))
                .map(|(name, _)| name.clone())
        };
        let input_name = selected_name(&self.input, self.input_index);
        let output_name = selected_name(&self.output, self.output_index);
        let monitor_name = selected_name(&self.output, self.monitor_index);
        match (audio::devices(true), audio::devices(false)) {
            (Ok(input), Ok(output)) => {
                self.input_index = input_name
                    .and_then(|target| input.iter().position(|(name, _)| name == &target));
                self.output_index = output_name
                    .and_then(|target| output.iter().position(|(name, _)| name == &target));
                self.monitor_index = monitor_name
                    .and_then(|target| output.iter().position(|(name, _)| name == &target));
                self.input = input;
                self.output = output;
                let input_info = audio::list_devices(true);
                let output_info = audio::list_devices(false);
                if let Ok(mut state) = self.engine.try_lock() {
                    state.server_audio.input_devices = input_info;
                    state.server_audio.output_devices = output_info;
                }
            }
            (Err(error), _) | (_, Err(error)) => self.error = Some(error.to_string()),
        }
    }

    fn apply_fields(&mut self, state: &mut Engine, pull_non_dirty: bool) -> bool {
        let mut persist = false;
        if self.controls_dirty {
            self.controls.transpose = self.controls.transpose.clamp(-50, 50);
            self.controls.formant = self.controls.formant.clamp(-24.0, 24.0);
            self.controls.index_ratio = self.controls.index_ratio.clamp(0.0, 1.0);
            self.controls.protect = self.controls.protect.clamp(0.0, 0.5);
            self.controls.silence_db = self.controls.silence_db.clamp(-120.0, 0.0);
            self.controls.overlap_seconds = self.controls.overlap_seconds.clamp(0.0, 0.25);
            self.controls.context_seconds = self.controls.context_seconds.clamp(0.0, 5.0);
            self.chunk_size = self.chunk_size.clamp(1, 1024);
            if state.settings != self.controls || state.chunk_size != self.chunk_size {
                state.settings = self.controls;
                state.chunk_size = self.chunk_size;
                persist = true;
            }
            self.controls_dirty = false;
        } else if pull_non_dirty {
            self.controls = state.settings;
            self.chunk_size = state.chunk_size;
        }

        if self.pass_through_dirty {
            if self.pass_through != state.pass_through {
                let value = if self.pass_through { "true" } else { "false" };
                let _ = state.update("passThrough", value);
            }
            self.pass_through_dirty = false;
        } else if pull_non_dirty {
            self.pass_through = state.pass_through;
        }

        if self.recording_dirty {
            if self.recording != state.recording()
                && let Err(error) = state.set_recording(self.recording)
            {
                self.error = Some(format!("{error:#}"));
                self.recording = state.recording();
            }
            self.recording_dirty = false;
        } else if pull_non_dirty {
            self.recording = state.recording();
        }

        let use_portaudio = portaudio_configured();
        if !use_portaudio {
            if self.audio_preferences_dirty {
                let id = |index: Option<usize>| index.map_or(-1, |id| id as i32);
                let name = |list: &DeviceList, index: Option<usize>| {
                    index
                        .and_then(|id| list.get(id))
                        .map(|(name, _)| name.clone())
                };
                self.input_gain = self.input_gain.clamp(0.0, 10.0);
                self.gain = self.gain.clamp(0.0, 10.0);
                self.monitor_gain = self.monitor_gain.clamp(0.0, 10.0);
                state.server_audio.input_id = id(self.input_index);
                state.server_audio.output_id = id(self.output_index);
                state.server_audio.monitor_id = id(self.monitor_index);
                state.server_audio.input_name = name(&self.input, self.input_index);
                state.server_audio.output_name = name(&self.output, self.output_index);
                state.server_audio.monitor_name = name(&self.output, self.monitor_index);
                state.server_audio.input_gain = self.input_gain;
                state.server_audio.output_gain = self.gain;
                state.server_audio.monitor_gain = self.monitor_gain;
                self.audio_preferences_dirty = false;
                persist = true;
            } else if pull_non_dirty {
                self.input_gain = state.server_audio.input_gain;
                self.gain = state.server_audio.output_gain;
                self.monitor_gain = state.server_audio.monitor_gain;
            }
        }

        #[cfg(windows)]
        if use_portaudio {
            if self.portaudio_dirty {
                let enabled = state.server_audio.enabled;
                self.portaudio_audio.input_gain = self.portaudio_audio.input_gain.clamp(0.0, 10.0);
                self.portaudio_audio.output_gain =
                    self.portaudio_audio.output_gain.clamp(0.0, 10.0);
                self.portaudio_audio.monitor_gain =
                    self.portaudio_audio.monitor_gain.clamp(0.0, 10.0);
                state.server_audio = self.portaudio_audio.clone();
                state.server_audio.enabled = enabled;
                self.portaudio_dirty = false;
                persist = true;
            } else if pull_non_dirty {
                self.portaudio_audio = state.server_audio.clone();
            }
        }

        if self.ui_prefs_dirty {
            state.ui_theme = self.theme.as_str().to_owned();
            state.ui_library_sort = match self.sort_by {
                LibrarySort::Slot => "slot",
                LibrarySort::Name => "name",
            }
            .to_owned();
            self.ui_prefs_dirty = false;
            persist = true;
        }

        persist
    }

    fn sync_engine(&mut self, ctx: &egui::Context) {
        let engine = self.engine.clone();
        let Ok(mut state) = engine.try_lock() else {
            return;
        };
        if self.apply_fields(&mut state, true) {
            self.save_settings_at = Some(Instant::now() + Duration::from_millis(300));
        }
        if self.save_settings_at.is_some_and(|at| Instant::now() >= at)
            && !ctx.input(|i| i.pointer.any_down())
        {
            if let Err(error) = state.save_settings() {
                self.error = Some(format!("{error:#}"));
            }
            self.save_settings_at = None;
        }

        self.model_ready = state.ready();
        self.server_local = state.local;
        self.library = LibrarySnapshot::from_engine(&state);

        let current_key = (
            state.selected_slot,
            state.paths.as_ref().map(|p| p.voice.clone()),
            state.backend,
        );
        if current_key != self.engine_model_key && self.loading.is_none() {
            self.engine_model_key = current_key;
            if let Some(paths) = &state.paths {
                self.loaded = paths
                    .voice
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.paths = paths.clone();
                self.backend = state.backend;
            } else {
                self.loaded.clear();
            }
        }
        let current_config_key = (
            state.pitch_detector.clone(),
            state.use_onnx,
            state.force_fp32,
        );
        if current_config_key != self.engine_config_key && self.loading.is_none() {
            self.sync_config_from_engine(&state);
        }
    }

    fn sync_from_reset(&mut self, state: &Engine) {
        self.sync_config_from_engine(state);
        self.controls = state.settings;
        self.chunk_size = state.chunk_size;
        self.pass_through = state.pass_through;
        self.recording = state.recording();
        self.backend = state.backend;
        self.paths = state.paths.clone().unwrap_or_default();
        self.quick_paths = self.paths.clone();
        self.loaded.clear();
        self.model_ready = state.ready();
        self.server_local = state.local;
        self.library = LibrarySnapshot::from_engine(state);
        self.engine_model_key = (
            state.selected_slot,
            state.paths.as_ref().map(|p| p.voice.clone()),
            state.backend,
        );
        self.controls_dirty = false;
        self.pass_through_dirty = false;
        self.recording_dirty = false;
        self.audio_preferences_dirty = false;
        self.save_settings_at = None;
        self.host_api_filter = "ALL".into();
        self.sparkline.clear();
        self.last_meter_sequence = 0;
        self.live_volume = 0.0;
        self.live_processing_ms = 0.0;
        self.live_block_ms = 0.0;
        self.live_buffer_ms = 0.0;
        #[cfg(windows)]
        {
            self.portaudio_audio = state.server_audio.clone();
            self.portaudio_dirty = false;
        }
        if !portaudio_configured() {
            self.input_index = None;
            self.output_index = None;
            self.monitor_index = None;
            self.input_gain = state.server_audio.input_gain;
            self.gain = state.server_audio.output_gain;
            self.monitor_gain = state.server_audio.monitor_gain;
        }
    }

    fn flush_pending(&mut self, force_save: bool) {
        let engine = self.engine.clone();
        let mut state = engine.lock().unwrap();
        let persist = self.apply_fields(&mut state, false);
        if (persist || (force_save && self.save_settings_at.is_some()))
            && let Err(error) = state.save_settings()
        {
            self.error = Some(format!("{error:#}"));
        }
        if force_save || persist {
            self.save_settings_at = None;
        }
    }

    fn sync_config_from_engine(&mut self, state: &Engine) {
        self.pitch_detector = state.pitch_detector.clone();
        self.use_onnx = state.use_onnx;
        self.force_fp32 = state.force_fp32;
        self.engine_config_key = (
            state.pitch_detector.clone(),
            state.use_onnx,
            state.force_fp32,
        );
    }

    fn model_task(
        &mut self,
        busy: &'static str,
        done: &'static str,
        task: impl FnOnce(&SharedEngine) -> anyhow::Result<()> + Send + 'static,
    ) {
        let engine = self.engine.clone();
        let (sender, receiver) = mpsc::channel();
        self.error = None;
        self.status = None;
        match std::thread::Builder::new()
            .name("model-operation".into())
            .spawn(move || {
                let _lock = crate::management::MODEL_OPERATIONS.lock().unwrap();
                let _ = sender.send(task(&engine));
            }) {
            Ok(_) => {
                self.loading = Some((receiver, busy, done));
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn poll_loading(&mut self) {
        let Some((receiver, _, done)) = &self.loading else {
            return;
        };
        let done = *done;
        let result = receiver.try_recv();
        let engine = self.engine.clone();
        match result {
            Ok(Ok(())) => {
                let state = engine.lock().unwrap();
                self.sync_config_from_engine(&state);
                if let Some(paths) = &state.paths {
                    self.loaded = paths
                        .voice
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                    self.paths = paths.clone();
                } else {
                    self.loaded.clear();
                    if let Some(detector) = state.pitch_detector.as_deref()
                        && let Ok(preview) = self.paths.configured(Some(detector), state.force_fp32)
                    {
                        self.paths.pitch = preview.pitch;
                    }
                }
                self.backend = state.backend;
                self.model_ready = state.ready();
                self.library = LibrarySnapshot::from_engine(&state);
                self.engine_model_key = (
                    state.selected_slot,
                    state.paths.as_ref().map(|p| p.voice.clone()),
                    state.backend,
                );
                self.status = Some(done.into());
                self.loading = None;
            }
            Ok(Err(error)) => {
                let state = engine.lock().unwrap();
                self.sync_config_from_engine(&state);
                self.backend = state.backend;
                self.error = Some(format!("{error:#}"));
                self.status = None;
                self.loading = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                let state = engine.lock().unwrap();
                self.sync_config_from_engine(&state);
                self.backend = state.backend;
                self.error = Some("Model operation stopped unexpectedly.".into());
                self.status = None;
                self.loading = None;
            }
        }
    }

    fn poll_colab_connect(&mut self, ctx: &egui::Context) {
        let Some(task) = &self.colab_connecting else {
            return;
        };
        if let Ok(msg) = task.status.lock()
            && !msg.is_empty()
        {
            self.status = Some(msg.clone());
        }
        match task.rx.try_recv() {
            Ok(Ok(mut session)) => {
                let cancelled = task.cancel.load(std::sync::atomic::Ordering::Acquire);
                self.colab_connecting = None;
                if cancelled {
                    session.disconnect();
                    self.status = Some("Colab connection cancelled (0 CU/hr)".into());
                    return;
                }
                let gpu_flag = session.gpu().cli_flag();
                self.engine.lock().unwrap().set_colab_session(Some(session));
                match self.start_live_audio() {
                    Ok(()) => {
                        self.error = None;
                        self.status = Some(format!("Live on Colab {gpu_flag} GPU"));
                    }
                    Err(error) => {
                        self.engine.lock().unwrap().disconnect_colab();
                        self.error = Some(format!("{error:#}"));
                        self.status = None;
                    }
                }
            }
            Ok(Err(error)) => {
                self.colab_connecting = None;
                self.error = Some(format!("{error:#}"));
                self.status = None;
            }
            Err(TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));
            }
            Err(TryRecvError::Disconnected) => {
                self.colab_connecting = None;
                self.error = Some("Colab connection worker stopped unexpectedly.".into());
                self.status = None;
            }
        }
    }

    fn poll_live_meter(&mut self) {
        let Some(live) = &self.live else {
            return;
        };
        if let Some(error) = live.take_error() {
            self.error = Some(error);
            self.live = None;
            return;
        }
        let (volume, proc_s, block_s, buffer_s, seq) = {
            let meter = live.meter.lock().unwrap();
            (
                meter.volume,
                meter.processing_seconds,
                meter.block_seconds,
                meter.buffer_seconds,
                meter.sequence,
            )
        };
        self.live_volume = volume;
        self.live_processing_ms = (proc_s * 1000.0) as f32;
        self.live_block_ms = (block_s * 1000.0) as f32;
        self.live_buffer_ms = (buffer_s * 1000.0) as f32;
        if seq != self.last_meter_sequence {
            self.last_meter_sequence = seq;
            if self.sparkline.len() >= MAX_SPARKLINE_POINTS {
                self.sparkline.pop_front();
            }
            self.sparkline.push_back(self.live_processing_ms);
        }
    }

    fn start(&mut self) -> anyhow::Result<()> {
        self.flush_pending(true);
        if let Some(gpu) = self.backend.colab_gpu()
            && !self.pass_through
        {
            if self.colab_connecting.is_some() {
                return Ok(());
            }
            let (paths, pitch_detector, settings, rates) = {
                let state = self.engine.lock().unwrap();
                let paths = state
                    .paths
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("Select a voice model before starting Colab"))?;
                (
                    paths,
                    state.pitch_detector.clone(),
                    state.settings,
                    (state.input_rate, state.output_rate),
                )
            };
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let status = Arc::new(Mutex::new(format!(
                "Connecting to Colab {} GPU...",
                gpu.cli_flag()
            )));
            let (tx, rx) = mpsc::channel();
            let cancel_bg = cancel.clone();
            let status_bg = status.clone();
            std::thread::Builder::new()
                .name("colab-connect".into())
                .spawn(move || {
                    let result = crate::colab::ColabSession::connect(
                        gpu,
                        &paths,
                        pitch_detector.as_deref(),
                        settings,
                        rates,
                        &cancel_bg,
                        |msg| {
                            if let Ok(mut guard) = status_bg.lock() {
                                *guard = msg.to_owned();
                            }
                        },
                    );
                    let _ = tx.send(result);
                })?;
            self.error = None;
            self.status = Some(format!("Connecting to Colab {} GPU...", gpu.cli_flag()));
            self.colab_connecting = Some(ColabConnectTask { cancel, status, rx });
            return Ok(());
        }
        self.start_live_audio()
    }

    fn start_live_audio(&mut self) -> anyhow::Result<()> {
        self.flush_pending(true);
        self.sparkline.clear();
        self.last_meter_sequence = 0;
        #[cfg(windows)]
        if crate::portaudio::configured() {
            let settings = self.portaudio_audio.clone();
            self.live = Some(LiveAudio::start_portaudio(self.engine.clone(), settings)?);
            self.server_local = true;
            return Ok(());
        }
        let input = selected_device(&self.input, self.input_index, true)
            .ok_or_else(|| anyhow::anyhow!("No microphone is available"))?;
        let output = selected_device(&self.output, self.output_index, false)
            .ok_or_else(|| anyhow::anyhow!("No audio output is available"))?;
        let monitor = self
            .monitor_index
            .and_then(|index| self.output.get(index))
            .map(|(_, device)| device);
        let settings = audio::ServerAudio {
            input_gain: self.input_gain,
            output_gain: self.gain,
            monitor_gain: self.monitor_gain,
            input_rate: 0,
            output_rate: 0,
            monitor_rate: 0,
            ..Default::default()
        };
        self.live = Some(LiveAudio::start(
            self.engine.clone(),
            audio::AudioRoute {
                input: &input,
                output: &output,
                monitor,
                settings,
                use_live_gains: true,
            },
        )?);
        self.server_local = true;
        Ok(())
    }

    fn stop_conversion(&mut self) {
        if let Some(task) = self.colab_connecting.take() {
            task.cancel
                .store(true, std::sync::atomic::Ordering::Release);
            self.status = Some("Cancelling Colab connection...".into());
        }
        let was_colab = self.backend.is_colab() && self.live.is_some();
        self.live = None;
        self.engine.lock().unwrap().disconnect_colab();
        self.server_local = false;
        self.live_volume = 0.0;
        self.live_processing_ms = 0.0;
        if was_colab {
            self.status = Some("Colab GPU disconnected (0 CU/hr)".into());
        }
    }

    fn model_idle(&self) -> bool {
        self.loading.is_none()
            && self.colab_connecting.is_none()
            && self.live.is_none()
            && !self.server_local
    }

    fn converting(&self) -> bool {
        self.live.is_some() || self.server_local || self.colab_connecting.is_some()
    }

    fn first_empty_slot(&self) -> u32 {
        (0..crate::slots::SLOT_COUNT)
            .find(|id| self.library.slot(*id).is_none())
            .unwrap_or(0)
    }

    fn open_merge_lab(&mut self) {
        self.merge_target_slot = self.first_empty_slot();
        self.merge_confirm_overwrite = None;
        self.modal = Some(Modal::MergeLab);
    }

    fn open_edit_modal(&mut self, slot: &SlotView) {
        let speakers = if slot.speakers.is_empty() {
            vec![("0".into(), "target".into())]
        } else {
            slot.speakers
                .iter()
                .map(|(id, label)| (id.to_string(), label.clone()))
                .collect()
        };
        self.edit_draft = EditDraft {
            slot_id: Some(slot.id),
            name: slot.name.clone(),
            description: slot.description.clone(),
            credit: slot.credit.clone(),
            terms_url: slot.terms_url.clone(),
            speakers,
            validation_error: None,
        };
        self.modal = Some(Modal::ManageModels(ManageScreen::Edit(slot.id)));
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.modal.is_some() || ctx.wants_keyboard_input() {
            return;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Space)) {
            if self.live.is_some() {
                self.stop_conversion();
            } else if !self.converting()
                && self.loading.is_none()
                && (self.model_ready || self.pass_through)
            {
                self.error = self.start().err().map(|error| format!("{error:#}"));
            }
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::P))
            && !self.converting()
        {
            if self.pass_through {
                self.pass_through = false;
                self.pass_through_dirty = true;
            } else if self.skip_passthrough_confirm {
                self.pass_through = true;
                self.pass_through_dirty = true;
            } else {
                self.modal = Some(Modal::PassThroughConfirm);
            }
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::F)) {
            ctx.memory_mut(|m| m.request_focus(Id::new("library-search")));
        }
    }

    fn render_header(&mut self, ctx: &egui::Context, palette: &Palette) {
        egui::TopBottomPanel::top("studio-header")
            .frame(
                egui::Frame::new()
                    .fill(palette.page)
                    .stroke(Stroke::new(1.0, palette.line))
                    .inner_margin(egui::Margin::symmetric(16, 10)),
            )
            .show(ctx, |ui| {
                centered_workspace(ui, WORKSPACE_MAX_WIDTH, |ui| {
                    ui.horizontal(|ui| {
                        studio::paint_brand_icon(ui, palette, 30.0);
                        ui.label(
                            RichText::new("Voice Changer")
                                .size(17.0)
                                .strong()
                                .color(palette.ink),
                        );
                        studio::badge(
                            ui,
                            palette,
                            &format!("v{} · rust", env!("CARGO_PKG_VERSION")),
                            palette.muted,
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if setting_help(
                                studio::pill_button(
                                    ui,
                                    palette,
                                    "Server Info",
                                    PillStyle::Secondary,
                                    true,
                                ),
                                "Inspect the loopback HTTP/Socket.IO client API address and live state JSON.",
                            )
                            .clicked()
                            {
                                if let Ok(state) = self.engine.try_lock() {
                                    self.server_info_cache =
                                        serde_json::to_string_pretty(&state.info())
                                            .unwrap_or_default();
                                }
                                self.copied_feedback = None;
                                self.modal = Some(Modal::ServerInfo);
                            }
                            if setting_help(
                                studio::pill_button(
                                    ui,
                                    palette,
                                    self.theme.label(),
                                    PillStyle::Secondary,
                                    true,
                                ),
                                "Switches the app between light and dark themes.",
                            )
                            .clicked()
                            {
                                self.theme.toggle();
                                self.ui_prefs_dirty = true;
                            }
                        });
                    });
                });
            });
    }

    fn render_banners(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        if self.modal.is_none() {
            if let Some((_, busy, _)) = &self.loading {
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new(*busy).color(palette.ink));
                    });
                });
                ui.add_space(8.0);
            } else if let Some(status) = self.status.clone() {
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(status).color(palette.live));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("Dismiss").clicked() {
                                self.status = None;
                            }
                        });
                    });
                });
                ui.add_space(8.0);
            }

            let mut dismiss_error = false;
            if let Some(error) = &self.error {
                egui::Frame::new()
                    .fill(palette.error.gamma_multiply(0.14))
                    .stroke(Stroke::new(1.0, palette.error))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(12))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(error).color(palette.error));
                            if ui.small_button("Dismiss").clicked() {
                                dismiss_error = true;
                            }
                        });
                    });
                ui.add_space(8.0);
            }
            if dismiss_error {
                self.error = None;
            }
        }

        let server_error = self.server_error.lock().unwrap().clone();
        if !self.server_error_dismissed
            && let Some(error) = server_error
        {
            egui::Frame::new()
                .fill(palette.error.gamma_multiply(0.14))
                .stroke(Stroke::new(1.0, palette.error))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Client API failed to start: {error}. Another instance may be using port {}. Launch with --port <number> to choose a different port.",
                                self.address.port()
                            ))
                            .color(palette.error),
                        );
                        if ui.small_button("Dismiss").clicked() {
                            self.server_error_dismissed = true;
                        }
                    });
                });
            ui.add_space(8.0);
        }
    }

    fn open_library_upload(&mut self, slot: Option<u32>, paths: ModelPaths) {
        self.upload_paths = paths;
        self.upload_portrait.clear();
        self.modal = Some(Modal::ManageModels(ManageScreen::Upload(slot)));
    }

    fn render_voice_library_card(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        palette: &Palette,
    ) {
        studio::card_frame(palette, false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Voice library")
                        .size(17.0)
                        .strong()
                        .color(palette.ink),
                );
                studio::badge(
                    ui,
                    palette,
                    &format!("{}", self.library.slots.len()),
                    palette.muted,
                );
                let idle = self.model_idle();
                if studio::pill_button(ui, palette, "Add voice", PillStyle::Primary, idle).clicked()
                {
                    let mut paths = self.paths.clone();
                    paths.voice.clear();
                    paths.index = None;
                    self.open_library_upload(None, paths);
                }
                if studio::pill_button(ui, palette, "Download sample", PillStyle::Secondary, idle)
                    .clicked()
                {
                    self.sample_confirm_overwrite = None;
                    self.modal = Some(Modal::ManageModels(ManageScreen::DownloadSample(None)));
                }
                if studio::pill_button(ui, palette, "Manage", PillStyle::Secondary, idle).clicked() {
                    self.modal = Some(Modal::ManageModels(ManageScreen::List));
                }
            });

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.library_search)
                        .id(Id::new("library-search"))
                        .hint_text("Search voices... (Ctrl+F)")
                        .desired_width(175.0),
                );
                if !self.library_search.is_empty() && ui.small_button("×").clicked() {
                    self.library_search.clear();
                }
                ui.label(RichText::new("Sort:").size(12.5).color(palette.muted));
                if studio::pill_button(
                    ui,
                    palette,
                    "Slot",
                    if self.sort_by == LibrarySort::Slot {
                        PillStyle::Active
                    } else {
                        PillStyle::Secondary
                    },
                    true,
                )
                .clicked()
                {
                    self.sort_by = LibrarySort::Slot;
                    self.ui_prefs_dirty = true;
                }
                if studio::pill_button(
                    ui,
                    palette,
                    "Name",
                    if self.sort_by == LibrarySort::Name {
                        PillStyle::Active
                    } else {
                        PillStyle::Secondary
                    },
                    true,
                )
                .clicked()
                {
                    self.sort_by = LibrarySort::Name;
                    self.ui_prefs_dirty = true;
                }
            });
            ui.add_space(10.0);

            let idle = self.model_idle();
            if self.library.slots.is_empty() {
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.add_space(22.0);
                        ui.label(
                            RichText::new("No stored voice models yet.")
                                .size(14.5)
                                .strong()
                                .color(palette.ink),
                        );
                        ui.label(
                            RichText::new(
                                "Add a local RVC checkpoint or download a ready-to-use sample to start converting.",
                            )
                            .size(12.5)
                            .color(palette.muted),
                        );
                        ui.add_space(12.0);
                        ui.horizontal_wrapped(|ui| {
                            if studio::pill_button(ui, palette, "Add voice", PillStyle::Primary, idle)
                                .clicked()
                            {
                                let mut paths = self.paths.clone();
                                paths.voice.clear();
                                paths.index = None;
                                self.open_library_upload(None, paths);
                            }
                            if studio::pill_button(
                                ui,
                                palette,
                                "Download sample",
                                PillStyle::Secondary,
                                idle,
                            )
                            .clicked()
                            {
                                self.sample_confirm_overwrite = None;
                                self.modal =
                                    Some(Modal::ManageModels(ManageScreen::DownloadSample(None)));
                            }
                            if studio::pill_button(
                                ui,
                                palette,
                                "Quick load file...",
                                PillStyle::Secondary,
                                idle,
                            )
                            .clicked()
                            {
                                self.quick_paths = self.paths.clone();
                                self.modal = Some(Modal::QuickLoad);
                            }
                        });
                        ui.add_space(22.0);
                    });
                });
                return;
            }

            let needle = self.library_search.trim().to_ascii_lowercase();
            let mut sorted: Vec<_> = self
                .library
                .slots
                .iter()
                .filter(|slot| {
                    if needle.is_empty() {
                        return true;
                    }
                    let id_str = slot.id.to_string();
                    let hash_id = format!("#{}", slot.id);
                    slot.name.to_ascii_lowercase().contains(&needle)
                        || id_str.contains(&needle)
                        || hash_id.contains(&needle)
                })
                .cloned()
                .collect();
            match self.sort_by {
                LibrarySort::Slot => sorted.sort_by_key(|slot| slot.id),
                LibrarySort::Name => sorted.sort_by(|a, b| {
                    a.name
                        .to_ascii_lowercase()
                        .cmp(&b.name.to_ascii_lowercase())
                        .then_with(|| a.id.cmp(&b.id))
                }),
            }

            if sorted.is_empty() {
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "No voices match \"{}\".",
                                self.library_search.trim()
                            ))
                            .color(palette.muted),
                        );
                        if studio::pill_button(
                            ui,
                            palette,
                            "Clear search",
                            PillStyle::Secondary,
                            true,
                        )
                        .clicked()
                        {
                            self.library_search.clear();
                        }
                    });
                });
            } else {
                let total_matches = sorted.len();
                let visible_count = if self.library_show_all || total_matches <= 12 {
                    total_matches
                } else {
                    12
                };
                let avail_w = ui.available_width().max(240.0);
                let cols = ((avail_w + 10.0) / 122.0).floor().clamp(2.0, 5.0) as usize;
                let spacing = 10.0;
                let card_w =
                    ((avail_w - spacing * (cols as f32 - 1.0)) / cols as f32).max(100.0);
                let art_h = card_w * 0.92;
                let active_id = self.library.active;
                let mut clicked_slot: Option<u32> = None;

                for row in sorted[..visible_count].chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = spacing;
                        for slot in row {
                            let is_active = active_id == Some(slot.id);
                            let interactive = idle && !is_active;
                            let card_h = art_h + 48.0;
                            let (card_rect, response) = ui.allocate_exact_size(
                                Vec2::new(card_w, card_h),
                                if interactive {
                                    egui::Sense::click()
                                } else {
                                    egui::Sense::hover()
                                },
                            );
                            response.widget_info(|| {
                                WidgetInfo::labeled(
                                    WidgetType::Button,
                                    interactive,
                                    format!("{} (#{})", slot.name, slot.id),
                                )
                            });
                            if interactive && response.hovered() {
                                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if ui.is_rect_visible(card_rect) {
                                let bg = if is_active {
                                    palette.tint
                                } else if response.hovered() && idle {
                                    palette.tint.gamma_multiply(0.55)
                                } else {
                                    palette.page
                                };
                                let border = if is_active {
                                    Stroke::new(2.0, palette.accent)
                                } else if response.hovered() && idle {
                                    Stroke::new(1.0, palette.accent)
                                } else {
                                    Stroke::new(1.0, palette.line)
                                };
                                let painter = ui.painter();
                                painter.rect_filled(card_rect, CornerRadius::same(12), bg);
                                painter.rect_stroke(
                                    card_rect,
                                    CornerRadius::same(12),
                                    border,
                                    StrokeKind::Inside,
                                );
                                if interactive && response.has_focus() {
                                    painter.rect_stroke(
                                        card_rect.expand(2.0),
                                        CornerRadius::same(14),
                                        Stroke::new(2.0, palette.accent),
                                        StrokeKind::Outside,
                                    );
                                }

                                let art_rect = egui::Rect::from_min_size(
                                    card_rect.min + Vec2::splat(6.0),
                                    Vec2::new(card_w - 12.0, art_h - 6.0),
                                );
                                let texture = slot
                                    .icon_path
                                    .as_deref()
                                    .and_then(|path| self.portraits.get_or_load(ctx, path));
                                studio::paint_portrait(
                                    painter,
                                    art_rect,
                                    texture.as_ref(),
                                    palette,
                                    is_active,
                                    8,
                                );

                                if is_active {
                                    let badge_center = egui::pos2(
                                        art_rect.right() - 12.0,
                                        art_rect.top() + 12.0,
                                    );
                                    painter.circle_filled(badge_center, 9.0, palette.accent);
                                    painter.line_segment(
                                        [
                                            badge_center + Vec2::new(-3.5, 0.2),
                                            badge_center + Vec2::new(-1.0, 3.0),
                                        ],
                                        Stroke::new(2.0, palette.on_accent),
                                    );
                                    painter.line_segment(
                                        [
                                            badge_center + Vec2::new(-1.0, 3.0),
                                            badge_center + Vec2::new(4.0, -3.0),
                                        ],
                                        Stroke::new(2.0, palette.on_accent),
                                    );
                                }

                                let text_rect = egui::Rect::from_min_max(
                                    egui::pos2(card_rect.left() + 8.0, art_rect.bottom() + 6.0),
                                    egui::pos2(card_rect.right() - 8.0, card_rect.bottom() - 6.0),
                                );
                                studio::paint_truncated_text(
                                    painter,
                                    text_rect.left_top(),
                                    text_rect.width(),
                                    &slot.name,
                                    FontId::proportional(13.0),
                                    palette.ink,
                                );
                                let sub = format!("#{} · {}", slot.id, slot.version);
                                painter.text(
                                    egui::pos2(text_rect.left(), text_rect.top() + 19.0),
                                    egui::Align2::LEFT_TOP,
                                    sub,
                                    FontId::proportional(11.0),
                                    palette.muted,
                                );
                            }
                            let clicked = response.clicked();
                            response.on_hover_text(format!(
                                "#{} {} ({}, {} Hz)",
                                slot.id, slot.name, slot.model_type, slot.sampling_rate
                            ));
                            if clicked && interactive {
                                clicked_slot = Some(slot.id);
                            }
                        }
                    });
                    ui.add_space(6.0);
                }

                if total_matches > 12 {
                    let toggle_label = if self.library_show_all {
                        String::from("Show fewer")
                    } else {
                        format!("Show all ({total_matches})")
                    };
                    if studio::pill_button(ui, palette, &toggle_label, PillStyle::Secondary, true)
                        .clicked()
                    {
                        self.library_show_all = !self.library_show_all;
                    }
                    ui.add_space(4.0);
                }

                if let Some(slot_id) = clicked_slot {
                    let backend = self.backend;
                    self.model_task("Selecting model...", "Model selected", move |engine| {
                        crate::management::select_model_with_backend(
                            engine,
                            i64::from(slot_id),
                            Some(backend),
                            true,
                        )
                    });
                }
            }

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if studio::pill_button(
                    ui,
                    palette,
                    "Quick load file...",
                    PillStyle::Secondary,
                    idle,
                )
                .clicked()
                {
                    self.quick_paths = self.paths.clone();
                    self.modal = Some(Modal::QuickLoad);
                }
                if studio::pill_button(ui, palette, "Merge Lab", PillStyle::Secondary, idle).clicked()
                {
                    self.open_merge_lab();
                }
            });
        });
    }

    fn render_live_conversion_card(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        palette: &Palette,
    ) {
        let active_slot = self.library.active_slot().cloned();
        let wide_inner = ui.available_width() >= 520.0;

        studio::card_frame(palette, true).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Live conversion")
                        .size(17.0)
                        .strong()
                        .color(palette.ink),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (status_text, dot_color) = if self.live.is_some() {
                        ("Converting", palette.live)
                    } else if self.server_local {
                        ("API active", palette.accent)
                    } else {
                        ("Idle", palette.muted)
                    };
                    ui.label(
                        RichText::new(status_text)
                            .size(12.5)
                            .color(dot_color)
                            .strong(),
                    );
                    let (dot_rect, _) =
                        ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                    ui.painter()
                        .circle_filled(dot_rect.center(), 4.5, dot_color);
                });
            });
            ui.add_space(10.0);

            if wide_inner {
                let total_w = ui.available_width();
                let gap = 16.0;
                let left_w = ((total_w - gap) * 0.4).clamp(180.0, 260.0);
                let right_w = (total_w - gap - left_w).max(240.0);
                ui.horizontal_top(|ui| {
                    ui.vertical(|ui| {
                        ui.set_width(left_w);
                        self.render_live_telemetry_panel(ui, ctx, palette, active_slot.as_ref());
                    });
                    ui.add_space(gap);
                    ui.vertical(|ui| {
                        ui.set_width(right_w);
                        self.render_live_controls_panel(ui, palette, active_slot.as_ref());
                    });
                });
            } else {
                self.render_live_telemetry_panel(ui, ctx, palette, active_slot.as_ref());
                ui.add_space(12.0);
                self.render_live_controls_panel(ui, palette, active_slot.as_ref());
            }
        });
    }

    fn render_live_telemetry_panel(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        palette: &Palette,
        active_slot: Option<&SlotView>,
    ) {
        studio::subcard_frame(palette).show(ui, |ui| {
            let portrait_w = ui.available_width().max(120.0);
            let portrait_h = (portrait_w * 0.68).clamp(96.0, 168.0);
            let (rect, _) =
                ui.allocate_exact_size(Vec2::new(portrait_w, portrait_h), egui::Sense::hover());
            let texture = active_slot
                .and_then(|slot| slot.icon_path.as_deref())
                .and_then(|path| self.portraits.get_or_load(ctx, path));
            studio::paint_portrait(
                ui.painter(),
                rect,
                texture.as_ref(),
                palette,
                self.converting(),
                10,
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if let Some(slot) = active_slot {
                    studio::badge(ui, palette, &slot.model_type, palette.ink);
                    studio::badge(ui, palette, &slot.version, palette.muted);
                    studio::badge(
                        ui,
                        palette,
                        if slot.f0 { "F0" } else { "No F0" },
                        palette.muted,
                    );
                } else if self.pass_through {
                    studio::badge(ui, palette, "Pass-through", palette.accent);
                } else {
                    studio::badge(ui, palette, "No model", palette.muted);
                }
            });
            if let Some(slot) = active_slot {
                if !slot.credit.is_empty() {
                    ui.label(
                        RichText::new(format!("Credit: {}", slot.credit))
                            .size(11.5)
                            .color(palette.muted),
                    );
                }
                if is_safe_http_url(&slot.terms_url)
                    && ui
                        .link(
                            RichText::new("terms of use")
                                .size(12.0)
                                .color(palette.accent),
                        )
                        .clicked()
                {
                    ctx.open_url(egui::OpenUrl::new_tab(&slot.terms_url));
                }
            }
        });

        ui.add_space(8.0);

        // 2x2 Telemetry grid
        let block_est_ms = if self.live_block_ms > 0.0 {
            self.live_block_ms
        } else {
            self.chunk_size as f32 * 128.0 / 48.0
        };
        let latency_ms = if self.live.is_some() {
            self.live_block_ms + self.controls.overlap_seconds * 1000.0 + self.live_buffer_ms
        } else {
            block_est_ms + self.controls.overlap_seconds * 1000.0
        };

        let half_w = ((ui.available_width() - 8.0) * 0.5).max(80.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.set_width(half_w);
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Input").size(11.0).color(palette.muted));
                    let db = studio::volume_to_db(self.live_volume);
                    ui.label(
                        RichText::new(studio::format_db(self.live_volume))
                            .size(13.5)
                            .strong()
                            .color(palette.ink),
                    );
                    let level = ((db + 90.0) / 90.0).clamp(0.0, 1.0);
                    let gate_frac = ((self.controls.silence_db + 90.0) / 90.0).clamp(0.0, 1.0);
                    let bar_color = if db >= -3.0 {
                        palette.error
                    } else if db >= self.controls.silence_db {
                        palette.live
                    } else {
                        palette.muted
                    };
                    let (bar_rect, bar_resp) = ui.allocate_exact_size(
                        Vec2::new(ui.available_width(), 7.0),
                        egui::Sense::hover(),
                    );
                    ui.painter()
                        .rect_filled(bar_rect, CornerRadius::same(3), palette.line);
                    let fill_rect = egui::Rect::from_min_size(
                        bar_rect.min,
                        Vec2::new(bar_rect.width() * level, bar_rect.height()),
                    );
                    ui.painter()
                        .rect_filled(fill_rect, CornerRadius::same(3), bar_color);
                    let gate_x = bar_rect.left() + bar_rect.width() * gate_frac;
                    ui.painter().line_segment(
                        [
                            egui::pos2(gate_x, bar_rect.top() - 1.5),
                            egui::pos2(gate_x, bar_rect.bottom() + 1.5),
                        ],
                        Stroke::new(2.0, palette.warning),
                    );
                    bar_resp.on_hover_text(format!(
                        "Input level: {db:.0} dB · Noise gate: {:.0} dB",
                        self.controls.silence_db
                    ));
                });
            });
            ui.add_space(8.0);
            ui.vertical(|ui| {
                ui.set_width(half_w);
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Driver").size(11.0).color(palette.muted));
                    ui.label(
                        RichText::new(driver_display_name())
                            .size(13.5)
                            .strong()
                            .color(palette.ink),
                    );
                    ui.label(
                        RichText::new(self.backend.name())
                            .size(11.0)
                            .color(palette.muted),
                    );
                });
            });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.set_width(half_w);
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Latency").size(11.0).color(palette.muted));
                    ui.label(
                        RichText::new(format!("{latency_ms:.0} ms"))
                            .size(13.5)
                            .strong()
                            .color(palette.ink),
                    )
                    .on_hover_text(format!(
                        "Chunk {:.0} ms + Crossfade {:.0} ms + Cushion {:.0} ms",
                        block_est_ms,
                        self.controls.overlap_seconds * 1000.0,
                        self.live_buffer_ms
                    ));
                });
            });
            ui.add_space(8.0);
            ui.vertical(|ui| {
                ui.set_width(half_w);
                studio::subcard_frame(palette).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new("Processing").size(11.0).color(palette.muted));
                    let color = if self.live.is_none() {
                        palette.muted
                    } else if self.live_processing_ms > block_est_ms {
                        palette.error
                    } else if self.live_processing_ms > block_est_ms / 1.2 {
                        palette.warning
                    } else {
                        palette.live
                    };
                    let proc_hint = if self.live.is_some() && self.live_processing_ms > block_est_ms {
                        "Processing exceeds the audio block budget and may stutter. Increase Chunk size or switch to GPU/ONNX."
                    } else {
                        "Time taken to convert each audio block vs the real-time budget."
                    };
                    ui.label(
                        RichText::new(format!("{:.0} / {:.0} ms", self.live_processing_ms, block_est_ms))
                            .size(13.5)
                            .strong()
                            .color(color),
                    )
                    .on_hover_text(proc_hint);
                });
            });
        });

        ui.add_space(8.0);
        let spark_slice: Vec<f32> = self.sparkline.iter().copied().collect();
        studio::paint_sparkline(ui, palette, &spark_slice, block_est_ms);
    }

    fn render_live_controls_panel(
        &mut self,
        ui: &mut egui::Ui,
        palette: &Palette,
        active_slot: Option<&SlotView>,
    ) {
        let model_title = if let Some(slot) = active_slot {
            slot.name.clone()
        } else if !self.loaded.is_empty() {
            self.loaded.clone()
        } else if self.pass_through {
            String::from("Pass-through mode")
        } else {
            String::from("No model selected")
        };
        ui.label(
            RichText::new(model_title)
                .size(16.0)
                .strong()
                .color(palette.ink),
        );
        if let Some(gpu) = self.backend.colab_gpu() {
            let (label, color) = if self.colab_connecting.is_some() {
                (
                    format!("Colab {} GPU: Connecting...", gpu.cli_flag()),
                    palette.warning,
                )
            } else if self.live.is_some() && !self.pass_through {
                (
                    format!("Colab {} GPU: Connected (billing active)", gpu.cli_flag()),
                    palette.live,
                )
            } else {
                (
                    format!("Colab {} GPU: Disconnected (0 CU/hr)", gpu.cli_flag()),
                    palette.muted,
                )
            };
            ui.label(RichText::new(label).size(12.0).color(color));
        }
        ui.add_space(6.0);

        // Transport pills
        ui.horizontal_wrapped(|ui| {
            let can_start = !self.converting()
                && self.loading.is_none()
                && (self.model_ready || self.pass_through);
            let start_help = if self.converting() {
                "Live conversion is already running."
            } else if self.loading.is_some() {
                "Wait for the current model operation to finish."
            } else if !self.model_ready && !self.pass_through {
                "Select a voice model or enable Pass-through to start."
            } else {
                "Start live voice conversion (Ctrl+Space)."
            };
            if setting_help(
                studio::pill_button(ui, palette, "Start", PillStyle::Primary, can_start),
                start_help,
            )
            .clicked()
            {
                self.error = self.start().err().map(|error| format!("{error:#}"));
            }
            let stop_label = if self.colab_connecting.is_some() {
                "Cancel"
            } else {
                "Stop"
            };
            if setting_help(
                studio::pill_button(
                    ui,
                    palette,
                    stop_label,
                    PillStyle::Danger,
                    self.live.is_some() || self.colab_connecting.is_some(),
                ),
                "Stop live voice conversion and strictly disconnect Colab GPU (Ctrl+Space).",
            )
            .clicked()
            {
                self.stop_conversion();
            }
            let pt_style = if self.pass_through {
                PillStyle::Active
            } else {
                PillStyle::Secondary
            };
            if setting_help(
                studio::pill_button(ui, palette, "Pass-through", pt_style, !self.converting()),
                "Routes the microphone to the output without converting the voice (Ctrl+P).",
            )
            .clicked()
            {
                if self.pass_through {
                    self.pass_through = false;
                    self.pass_through_dirty = true;
                } else if self.skip_passthrough_confirm {
                    self.pass_through = true;
                    self.pass_through_dirty = true;
                } else {
                    self.modal = Some(Modal::PassThroughConfirm);
                }
            }
        });
        if !self.model_ready && !self.pass_through && self.loading.is_none() {
            ui.add_space(4.0);
            ui.label(
                RichText::new("Select a voice model or enable Pass-through to start.")
                    .size(12.0)
                    .color(palette.muted),
            );
        }
        ui.add_space(10.0);

        // Session gains
        ui.label(
            RichText::new("Session gains")
                .size(11.5)
                .strong()
                .color(palette.muted),
        );
        let (mut g_in, mut g_out, mut g_mon, monitor_enabled) = self.read_gains();
        let old_gains = (g_in, g_out, g_mon);
        labeled_row(
            ui,
            "Input gain",
            "Microphone gain before conversion. 100% leaves the input level unchanged. Drag 0–250% or type up to 1000%.",
            |ui| {
                ui.add(
                    egui::Slider::new(&mut g_in, 0.0..=2.5)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                        .custom_parser(|s| {
                            s.trim()
                                .trim_end_matches('%')
                                .parse::<f64>()
                                .ok()
                                .map(|pct| pct / 100.0)
                        })
                        .clamping(SliderClamping::Never),
                );
            },
        );
        labeled_row(
            ui,
            "Output gain",
            "Main output gain after conversion. 100% leaves the output level unchanged. Drag 0–400% or type up to 1000%.",
            |ui| {
                ui.add(
                    egui::Slider::new(&mut g_out, 0.0..=4.0)
                        .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                        .custom_parser(|s| {
                            s.trim()
                                .trim_end_matches('%')
                                .parse::<f64>()
                                .ok()
                                .map(|pct| pct / 100.0)
                        })
                        .clamping(SliderClamping::Never),
                );
            },
        );
        ui.add_enabled_ui(monitor_enabled, |ui| {
            labeled_row(
                ui,
                "Monitor gain",
                "Listening level for the monitor device. Select a monitor to enable. Drag 0–400% or type up to 1000%.",
                |ui| {
                    ui.add(
                        egui::Slider::new(&mut g_mon, 0.0..=4.0)
                            .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                            .custom_parser(|s| {
                                s.trim()
                                    .trim_end_matches('%')
                                    .parse::<f64>()
                                    .ok()
                                    .map(|pct| pct / 100.0)
                            })
                            .clamping(SliderClamping::Never),
                    );
                },
            );
        });
        if (g_in, g_out, g_mon) != old_gains {
            self.write_gains(g_in, g_out, g_mon);
        }

        ui.add_space(6.0);
        ui.separator();
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Voice tuning")
                    .size(11.5)
                    .strong()
                    .color(palette.muted),
            );
            ui.label(
                RichText::new("Saved per voice")
                    .size(11.0)
                    .color(palette.muted),
            );
        });
        let old_controls = self.controls;
        labeled_row(
            ui,
            "Pitch",
            "Raises or lowers the converted voice in semitones. Zero keeps the original pitch.",
            |ui| {
                ui.add(egui::Slider::new(&mut self.controls.transpose, -50..=50).suffix(" st"));
            },
        );
        labeled_row(
            ui,
            "Formant shift",
            "Shifts vocal resonance. Positive values generally sound brighter and negative values darker. Drag -5 to +5 or type up to ±24.",
            |ui| {
                ui.add(
                    egui::Slider::new(&mut self.controls.formant, -5.0..=5.0)
                        .step_by(0.1)
                        .clamping(SliderClamping::Never),
                );
            },
        );
        let has_index = active_slot.as_ref().is_some_and(|s| s.has_index)
            || self.paths.index.as_ref().is_some_and(|path| path.is_file());
        ui.add_enabled_ui(has_index, |ui| {
            labeled_row(
                ui,
                "Index blend",
                "Controls how much the matching FAISS index influences the voice. Zero disables index blending.",
                |ui| {
                    ui.add(egui::Slider::new(&mut self.controls.index_ratio, 0.0..=1.0).step_by(0.1));
                },
            );
        });

        labeled_row(
            ui,
            "Speaker",
            "Selects the target speaker in the loaded RVC model.",
            |ui| {
                if let Some(slot) = active_slot
                    && !slot.speakers.is_empty()
                {
                    let selected_label = slot
                        .speakers
                        .iter()
                        .find(|(id, _)| *id == self.controls.speaker)
                        .map_or_else(
                            || format!("Speaker {}", self.controls.speaker),
                            |(id, label)| format!("{id}: {label}"),
                        );
                    ComboBox::from_id_salt("live-speaker")
                        .selected_text(selected_label)
                        .show_ui(ui, |ui| {
                            for (id, label) in &slot.speakers {
                                ui.selectable_value(
                                    &mut self.controls.speaker,
                                    *id,
                                    format!("{id}: {label}"),
                                );
                            }
                        });
                } else {
                    ui.add(
                        egui::DragValue::new(&mut self.controls.speaker)
                            .range(0..=65_535)
                            .prefix("ID "),
                    );
                }
            },
        );

        if self.controls != old_controls {
            self.controls_dirty = true;
        }

        ui.add_space(10.0);
        let can_save_defaults = active_slot.as_ref().is_some_and(|slot| slot.stored);
        if setting_help(
            studio::pill_button(
                ui,
                palette,
                "Save voice defaults",
                PillStyle::Secondary,
                can_save_defaults && self.loading.is_none(),
            ),
            "Saves pitch, formant shift, index blend, and consonant protection (in Advanced settings) as defaults for this voice. Session gains remain global.",
        )
        .clicked()
        {
            self.flush_pending(true);
            self.model_task("Saving slot defaults...", "Slot defaults saved", |engine| {
                engine.lock().unwrap().save_defaults()
            });
        }
    }

    fn read_gains(&self) -> (f32, f32, f32, bool) {
        #[cfg(windows)]
        if portaudio_configured() {
            return (
                self.portaudio_audio.input_gain,
                self.portaudio_audio.output_gain,
                self.portaudio_audio.monitor_gain,
                self.portaudio_audio.monitor_id >= 0,
            );
        }
        (
            self.input_gain,
            self.gain,
            self.monitor_gain,
            self.monitor_index.is_some(),
        )
    }

    fn write_gains(&mut self, input: f32, output: f32, monitor: f32) {
        let input = input.clamp(0.0, 10.0);
        let output = output.clamp(0.0, 10.0);
        let monitor = monitor.clamp(0.0, 10.0);
        #[cfg(windows)]
        if portaudio_configured() {
            self.portaudio_audio.input_gain = input;
            self.portaudio_audio.output_gain = output;
            self.portaudio_audio.monitor_gain = monitor;
            self.portaudio_dirty = true;
            return;
        }
        self.input_gain = input;
        self.gain = output;
        self.monitor_gain = monitor;
        self.audio_preferences_dirty = true;
    }

    fn render_devices_card(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        studio::card_frame(palette, false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Devices & recording")
                        .size(16.0)
                        .strong()
                        .color(palette.ink),
                );
                studio::badge(ui, palette, driver_display_name(), palette.muted);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if studio::pill_button(
                        ui,
                        palette,
                        "Reload",
                        PillStyle::Secondary,
                        !self.converting(),
                    )
                    .clicked()
                    {
                        self.refresh_devices();
                    }
                });
            });
            ui.add_space(10.0);

            #[cfg_attr(not(windows), allow(unused_mut))]
            let mut use_cpal = true;
            #[cfg(windows)]
            if crate::portaudio::configured() {
                use_cpal = false;
                self.render_portaudio_controls(ui);
            }
            if use_cpal {
                let old = (self.input_index, self.output_index, self.monitor_index);
                ui.add_enabled_ui(!self.converting(), |ui| {
                    labeled_row(ui, "Input", "Selects the microphone or other device that supplies audio for conversion.", |ui| {
                        device_picker(
                            ui,
                            "cpal-input",
                            "System default",
                            &self.input,
                            &mut self.input_index,
                        );
                    });
                    labeled_row(ui, "Output", "Selects the device that receives the conversion output, such as a virtual audio cable.", |ui| {
                        device_picker(
                            ui,
                            "cpal-output",
                            "System default",
                            &self.output,
                            &mut self.output_index,
                        );
                    });
                    labeled_row(ui, "Monitor", "Sends a separate copy of the output to a listening device such as headphones.", |ui| {
                        device_picker(ui, "cpal-monitor", "Off", &self.output, &mut self.monitor_index);
                    });
                });
                if (self.input_index, self.output_index, self.monitor_index) != old {
                    self.audio_preferences_dirty = true;
                }
            }

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(8.0);
            ui.label(
                RichText::new("Audio recording")
                    .size(13.5)
                    .strong()
                    .color(palette.ink),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                if setting_help(
                    studio::pill_button(
                        ui,
                        palette,
                        "Record",
                        if self.recording {
                            PillStyle::Active
                        } else {
                            PillStyle::Secondary
                        },
                        !self.recording,
                    ),
                    "ServerIO Analyzer: starts recording input and output PCM16 WAVs to tmp/in.wav and tmp/out.wav.",
                )
                .clicked()
                {
                    self.recording = true;
                    self.recording_dirty = true;
                }
                if setting_help(
                    studio::pill_button(
                        ui,
                        palette,
                        "Stop",
                        PillStyle::Secondary,
                        self.recording,
                    ),
                    "Stops recording WAV files.",
                )
                .clicked()
                {
                    self.recording = false;
                    self.recording_dirty = true;
                }
                studio::badge(
                    ui,
                    palette,
                    if self.recording {
                        "Recording"
                    } else {
                        "Idle (tmp/*.wav)"
                    },
                    if self.recording {
                        palette.live
                    } else {
                        palette.muted
                    },
                );
            });
            ui.label(
                RichText::new("Writes PCM16 audio to tmp/in.wav and tmp/out.wav.")
                    .size(11.5)
                    .color(palette.muted),
            );
        });
    }

    #[cfg(windows)]
    fn render_portaudio_controls(&mut self, ui: &mut egui::Ui) {
        let converting = self.converting();
        let mut changed = false;
        let settings = &mut self.portaudio_audio;
        let mut host_apis = BTreeSet::new();
        for device in settings
            .input_devices
            .iter()
            .chain(&settings.output_devices)
        {
            if let Some(host) = device["hostAPI"].as_str().filter(|s| !s.is_empty()) {
                host_apis.insert(host.to_owned());
            }
        }
        if self.host_api_filter != "ALL" && !host_apis.contains(&self.host_api_filter) {
            self.host_api_filter = "ALL".into();
        }
        let host_filter = self.host_api_filter.clone();

        ui.add_enabled_ui(!converting, |ui| {
            labeled_row(ui, "Host API", "Filters the PortAudio device lists by driver interface, such as WASAPI or ASIO.", |ui| {
                ComboBox::from_id_salt("pa-host-api")
                    .selected_text(&self.host_api_filter)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.host_api_filter, "ALL".into(), "ALL");
                        for api in &host_apis {
                            ui.selectable_value(&mut self.host_api_filter, api.clone(), api);
                        }
                    });
            });

            labeled_row(ui, "Input", "Selects the microphone or other device that supplies audio for conversion.", |ui| {
                if native_device_picker(
                    ui,
                    "pa-input",
                    "System default",
                    &settings.input_devices,
                    &mut settings.input_id,
                    &host_filter,
                ) {
                    settings.input_name =
                        native_device_name(&settings.input_devices, settings.input_id);
                    changed = true;
                }
            });
            labeled_row(ui, "Output", "Selects the device that receives the conversion output, such as a virtual audio cable.", |ui| {
                if native_device_picker(
                    ui,
                    "pa-output",
                    "System default",
                    &settings.output_devices,
                    &mut settings.output_id,
                    &host_filter,
                ) {
                    settings.output_name =
                        native_device_name(&settings.output_devices, settings.output_id);
                    changed = true;
                }
            });
            labeled_row(ui, "Monitor", "Sends a separate copy of the output to a listening device such as headphones.", |ui| {
                if native_device_picker(
                    ui,
                    "pa-monitor",
                    "Off",
                    &settings.output_devices,
                    &mut settings.monitor_id,
                    &host_filter,
                ) {
                    settings.monitor_name =
                        native_device_name(&settings.output_devices, settings.monitor_id);
                    changed = true;
                }
            });

            let in_asio = is_asio_device(&settings.input_devices, settings.input_id);
            let out_asio = is_asio_device(&settings.output_devices, settings.output_id);
            if in_asio || out_asio {
                labeled_row(ui, "ASIO channels", "Selects zero-based input and output channels for ASIO devices. Default uses the driver's default routing.", |ui| {
                    ui.horizontal(|ui| {
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut settings.asio_input)
                                    .range(-1..=255)
                                    .prefix("In ")
                                    .custom_formatter(|v, _| {
                                        if v < 0.0 {
                                            "Default".into()
                                        } else {
                                            format!("{}", v as i32)
                                        }
                                    }),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut settings.asio_output)
                                    .range(-1..=255)
                                    .prefix("Out ")
                                    .custom_formatter(|v, _| {
                                        if v < 0.0 {
                                            "Default".into()
                                        } else {
                                            format!("{}", v as i32)
                                        }
                                    }),
                            )
                            .changed();
                    });
                });
            }

            labeled_row(ui, "Sample rate", "Sets the sample rate for the PortAudio microphone and main output. Both devices must support it.", |ui| {
                let before = settings.rate;
                ComboBox::from_id_salt("pa-sample-rate")
                    .selected_text(format!("{} Hz", settings.rate))
                    .show_ui(ui, |ui| {
                        if !SAMPLE_RATES.contains(&settings.rate) {
                            let custom = settings.rate;
                            ui.selectable_value(
                                &mut settings.rate,
                                custom,
                                format!("{custom} Hz"),
                            );
                        }
                        for &sr in SAMPLE_RATES {
                            ui.selectable_value(&mut settings.rate, sr, format!("{sr} Hz"));
                        }
                    });
                if settings.rate != before {
                    settings.input_rate = settings.rate;
                    settings.output_rate = settings.rate;
                    if settings.monitor_rate == before {
                        settings.monitor_rate = settings.rate;
                    }
                    changed = true;
                }
            });

            changed |= setting_help(
                ui.checkbox(&mut settings.exclusive, "WASAPI exclusive"),
                "Requests sole access to selected WASAPI devices while audio is running.",
            ).changed();
        });
        self.portaudio_dirty |= changed;
    }

    fn render_quality_card(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        studio::card_frame(palette, false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new("Conversion quality")
                    .size(16.0)
                    .strong()
                    .color(palette.ink),
            );
            ui.add_space(10.0);

            let idle = self.model_idle();
            let startup_pitch = crate::engine::startup_pitch_name();

            ui.add_enabled_ui(idle, |ui| {
                labeled_row(ui, "Pitch detector", "Selects the algorithm used to estimate voice pitch for F0 models (Legacy F0 Det.).", |ui| {
                    let selected_label = match self.pitch_detector.as_deref() {
                        Some(detector) => pitch_label(detector).to_owned(),
                        None => {
                            let default_pitch = ModelPaths::default().pitch;
                            if self.paths.pitch == default_pitch {
                                format!("Default ({})", pitch_label(startup_pitch))
                            } else {
                                String::from("Custom file")
                            }
                        }
                    };
                    let mut selection = self.pitch_detector.clone();
                    ComboBox::from_id_salt("f0-detector")
                        .selected_text(selected_label)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut selection,
                                None,
                                format!("Default ({})", pitch_label(startup_pitch)),
                            );
                            for &(value, label) in PITCH_DETECTORS {
                                ui.selectable_value(&mut selection, Some(value.to_owned()), label);
                            }
                        });
                    if selection != self.pitch_detector {
                        self.pitch_detector = selection.clone();
                        self.model_task(
                            "Updating pitch detector...",
                            "Pitch detector updated",
                            move |engine| {
                                crate::management::update_inference(
                                    engine,
                                    crate::management::InferenceSetting::PitchDetector(selection),
                                )
                            },
                        );
                    }
                });
            });

            let old_sens = self.controls.silence_db;
            labeled_row(ui, "Noise gate", "Silences audio blocks below this input level in dB (Legacy In. Sens.). Drag -90 to -60 dB or type -120 to 0 dB.", |ui| {
                ui.add(
                    egui::Slider::new(&mut self.controls.silence_db, -90.0..=-60.0)
                        .step_by(1.0)
                        .suffix(" dB")
                        .clamping(SliderClamping::Never),
                );
            });
            if self.controls.silence_db != old_sens {
                self.controls_dirty = true;
            }

            ui.add_enabled_ui(!self.converting(), |ui| {
                let old_chunk = self.chunk_size;
                labeled_row(ui, "Chunk size", "Sets the audio block size. Smaller blocks reduce capture delay and give the model less time to finish each block.", |ui| {
                    ui.horizontal(|ui| {
                        ui.add(egui::Slider::new(&mut self.chunk_size, 1..=1024));
                        ui.label(
                            RichText::new(format!("{:.1} ms", self.chunk_size as f32 * 128.0 / 48.0))
                                .size(12.0)
                                .color(palette.muted),
                        );
                    });
                });
                if self.chunk_size != old_chunk {
                    self.controls_dirty = true;
                }

                let old_extra = self.controls.context_seconds;
                labeled_row(ui, "Context window", "Adds preceding audio as conversion context (Legacy EXTRA). More context increases the audio processed per block.", |ui| {
                    ui.add(
                        egui::Slider::new(&mut self.controls.context_seconds, 0.1..=5.0)
                            .step_by(0.1)
                            .suffix(" s")
                            .clamping(SliderClamping::Never),
                    );
                });
                if self.controls.context_seconds != old_extra {
                    self.controls_dirty = true;
                }
            });

            ui.add_enabled_ui(idle, |ui| {
                labeled_row(ui, "Compute backend", "Selects the inference backend and device used to run the voice model (Legacy GPU).", |ui| {
                    let candidates = self.backend_candidates();
                    let mut next_backend = self.backend;
                    let selected_label = self.backend_label(self.backend);
                    ComboBox::from_id_salt("gpu-backend")
                        .selected_text(selected_label)
                        .show_ui(ui, |ui| {
                            for backend in candidates {
                                let label = self.backend_label(backend);
                                ui.selectable_value(&mut next_backend, backend, label);
                            }
                        });
                    if next_backend != self.backend {
                        self.backend = next_backend;
                        self.model_task(
                            "Switching backend...",
                            "Inference backend updated",
                            move |engine| {
                                crate::management::update_inference(
                                    engine,
                                    crate::management::InferenceSetting::Backend(next_backend),
                                )
                            },
                        );
                    }
                });
            });

            ui.add_space(8.0);
            ui.separator();
            ui.add_space(8.0);

            ui.horizontal_wrapped(|ui| {
                if studio::pill_button(
                    ui,
                    palette,
                    "Advanced settings...",
                    PillStyle::Secondary,
                    true,
                )
                .clicked()
                {
                    self.modal = Some(Modal::AdvancedSettings);
                }
            });
        });
    }

    fn backend_candidates(&self) -> Vec<Backend> {
        let mut list = vec![Backend::Cpu];
        let gpu_id = self
            .library
            .gpus
            .iter()
            .find(|(id, _, _)| *id >= 0)
            .map_or(0, |(id, _, _)| *id);
        let push_unique = |list: &mut Vec<Backend>, item: Backend| {
            if !list.contains(&item) {
                list.push(item);
            }
        };
        push_unique(&mut list, Backend::Cuda(gpu_id));
        if cfg!(windows) {
            push_unique(&mut list, Backend::DirectMl(gpu_id));
        }
        if cfg!(target_os = "linux") {
            push_unique(&mut list, Backend::Rocm(gpu_id));
        }
        if cfg!(target_os = "macos") {
            push_unique(&mut list, Backend::CoreMl);
        }
        for gpu in ColabGpu::ALL {
            push_unique(&mut list, Backend::Colab(gpu));
        }
        push_unique(&mut list, self.backend);
        list
    }

    fn backend_label(&self, backend: Backend) -> String {
        match backend {
            Backend::Cpu => "CPU (-1)".into(),
            Backend::CoreMl => "CoreML".into(),
            Backend::Colab(gpu) => gpu.label().into(),
            Backend::Cuda(id) | Backend::DirectMl(id) | Backend::Rocm(id) => {
                if let Some((_, name, _)) = self.library.gpus.iter().find(|(gid, _, _)| *gid == id)
                {
                    format!("{} ({}: {})", backend.name(), id, name)
                } else {
                    format!("{} ({})", backend.name(), id)
                }
            }
        }
    }

    fn render_modal(&mut self, ctx: &egui::Context, palette: &Palette) {
        let Some(current_modal) = self.modal.clone() else {
            return;
        };
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            match &current_modal {
                Modal::ManageModels(
                    ManageScreen::Upload(Some(_))
                    | ManageScreen::DownloadSample(Some(_))
                    | ManageScreen::Edit(_)
                    | ManageScreen::ConfirmDelete(_),
                ) => {
                    self.sample_confirm_overwrite = None;
                    self.modal = Some(Modal::ManageModels(ManageScreen::List));
                }
                _ => {
                    self.sample_confirm_overwrite = None;
                    self.merge_confirm_overwrite = None;
                    self.modal = None;
                }
            }
            return;
        }

        let backdrop_dismissible = matches!(
            current_modal,
            Modal::ManageModels(ManageScreen::List | ManageScreen::DownloadSample(_))
                | Modal::AdvancedSettings
                | Modal::ServerInfo
        );

        // Dimmed backdrop covering the window
        egui::Area::new(Id::new("modal-backdrop"))
            .order(egui::Order::Middle)
            .fixed_pos(egui::pos2(0.0, 0.0))
            .show(ctx, |ui| {
                let screen = ctx.input(|i| i.content_rect());
                let (rect, resp) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
                ui.painter()
                    .rect_filled(rect, CornerRadius::ZERO, palette.backdrop);
                if backdrop_dismissible && resp.clicked() {
                    self.sample_confirm_overwrite = None;
                    self.modal = None;
                }
            });

        let (title, max_w) = match &current_modal {
            Modal::ManageModels(ManageScreen::List) => ("Manage models", 760.0),
            Modal::ManageModels(ManageScreen::Upload(_)) => ("Save voice to library", 560.0),
            Modal::ManageModels(ManageScreen::DownloadSample(_)) => {
                ("Download sample model", 640.0)
            }
            Modal::ManageModels(ManageScreen::Edit(_)) => ("Edit model slot", 560.0),
            Modal::ManageModels(ManageScreen::ConfirmDelete(_)) => ("Delete voice slot", 440.0),
            Modal::MergeLab => ("Merge Lab", 580.0),
            Modal::AdvancedSettings => ("Advanced settings", 540.0),
            Modal::ServerInfo => ("Server information", 620.0),
            Modal::PassThroughConfirm => ("Enable pass-through?", 440.0),
            Modal::QuickLoad => ("Quick load model files", 560.0),
            Modal::ResetConfirm => ("Reset all settings?", 440.0),
        };

        let mut open = true;
        egui::Window::new(title)
            .id(Id::new("studio-active-modal"))
            .order(egui::Order::Middle)
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(max_w)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(
                egui::Frame::new()
                    .fill(palette.paper)
                    .stroke(Stroke::new(1.0, palette.line))
                    .corner_radius(CornerRadius::same(16))
                    .inner_margin(egui::Margin::same(18)),
            )
            .show(ctx, |ui| {
                ui.set_max_width(max_w);
                self.render_modal_feedback(ui, palette);
                match current_modal {
                    Modal::ManageModels(screen) => {
                        self.render_manage_modal(ui, ctx, palette, screen)
                    }
                    Modal::MergeLab => self.render_merge_lab_modal(ui, palette),
                    Modal::AdvancedSettings => self.render_advanced_modal(ui, palette),
                    Modal::ServerInfo => self.render_server_info_modal(ui, ctx, palette),
                    Modal::PassThroughConfirm => self.render_passthrough_confirm_modal(ui, palette),
                    Modal::QuickLoad => self.render_quick_load_modal(ui, palette),
                    Modal::ResetConfirm => self.render_reset_confirm_modal(ui, palette),
                }
            });

        if !open {
            self.sample_confirm_overwrite = None;
            self.merge_confirm_overwrite = None;
            self.modal = None;
        }
    }

    fn render_modal_feedback(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        if let Some((_, busy, _)) = &self.loading {
            studio::subcard_frame(palette).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(RichText::new(*busy).color(palette.ink));
                });
            });
            ui.add_space(8.0);
        } else if let Some(status) = self.status.clone() {
            studio::subcard_frame(palette).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(status).color(palette.live));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Dismiss").clicked() {
                            self.status = None;
                        }
                    });
                });
            });
            ui.add_space(8.0);
        }

        let mut dismiss_error = false;
        if let Some(error) = &self.error {
            egui::Frame::new()
                .fill(palette.error.gamma_multiply(0.14))
                .stroke(Stroke::new(1.0, palette.error))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(error).color(palette.error));
                        if ui.small_button("Dismiss").clicked() {
                            dismiss_error = true;
                        }
                    });
                });
            ui.add_space(8.0);
        }
        if dismiss_error {
            self.error = None;
        }
    }

    fn render_manage_modal(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        palette: &Palette,
        screen: ManageScreen,
    ) {
        let idle = self.model_idle();
        match screen {
            ManageScreen::List => {
                ui.horizontal(|ui| {
                    if studio::pill_button(
                        ui,
                        palette,
                        "Occupied only",
                        if !self.manage_show_empty {
                            PillStyle::Active
                        } else {
                            PillStyle::Secondary
                        },
                        true,
                    )
                    .clicked()
                    {
                        self.manage_show_empty = false;
                    }
                    if studio::pill_button(
                        ui,
                        palette,
                        "All 500 slots",
                        if self.manage_show_empty {
                            PillStyle::Active
                        } else {
                            PillStyle::Secondary
                        },
                        true,
                    )
                    .clicked()
                    {
                        self.manage_show_empty = true;
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.manage_search)
                            .hint_text("Filter by #slot or name...")
                            .desired_width(220.0),
                    );
                });
                ui.add_space(8.0);

                let needle = self.manage_search.trim().to_ascii_lowercase();
                let visible_ids: Vec<u32> = if self.manage_show_empty {
                    (0..crate::slots::SLOT_COUNT)
                        .filter(|&id| {
                            if needle.is_empty() {
                                return true;
                            }
                            id.to_string().contains(&needle)
                                || self
                                    .library
                                    .slot(id)
                                    .is_some_and(|s| s.name.to_ascii_lowercase().contains(&needle))
                        })
                        .collect()
                } else {
                    self.library
                        .slots
                        .iter()
                        .filter(|s| {
                            needle.is_empty()
                                || s.id.to_string().contains(&needle)
                                || s.name.to_ascii_lowercase().contains(&needle)
                        })
                        .map(|s| s.id)
                        .collect()
                };

                if visible_ids.is_empty() {
                    ui.label(
                        RichText::new("No matching slots. Switch to \"All 500 slots\" to install into a slot.")
                            .color(palette.muted),
                    );
                    return;
                }

                egui::ScrollArea::vertical()
                    .id_salt("manage-slots-list")
                    .max_height(420.0)
                    .show_rows(ui, 72.0, visible_ids.len(), |ui, range| {
                        for idx in range {
                            let id = visible_ids[idx];
                            let slot = self.library.slot(id).cloned();
                            studio::subcard_frame(palette).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.set_min_height(52.0);
                                if let Some(slot) = slot {
                                    self.render_occupied_manage_row(ui, ctx, palette, &slot, idle);
                                } else {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("#{id}  Empty slot"))
                                                .strong()
                                                .color(palette.muted),
                                        );
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                if studio::pill_button(
                                                    ui,
                                                    palette,
                                                    "DL sample",
                                                    PillStyle::Secondary,
                                                    idle,
                                                )
                                                .clicked()
                                                {
                                                    self.sample_confirm_overwrite = None;
                                                    self.modal = Some(Modal::ManageModels(
                                                        ManageScreen::DownloadSample(Some(id)),
                                                    ));
                                                }
                                                if studio::pill_button(
                                                    ui,
                                                    palette,
                                                    "Upload",
                                                    PillStyle::Primary,
                                                    idle,
                                                )
                                                .clicked()
                                                {
                                                    let mut paths = self.paths.clone();
                                                    paths.voice.clear();
                                                    paths.index = None;
                                                    self.open_library_upload(Some(id), paths);
                                                }
                                            },
                                        );
                                    });
                                }
                            });
                            ui.add_space(4.0);
                        }
                    });
            }
            ManageScreen::Upload(slot_id) => {
                let existing = slot_id.and_then(|id| self.library.slot(id)).cloned();
                if let Some(id) = slot_id {
                    if let Some(slot) = &existing {
                        egui::Frame::new()
                            .fill(palette.warning.gamma_multiply(0.14))
                            .stroke(Stroke::new(1.0, palette.warning))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(egui::Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(
                                    RichText::new(format!(
                                        "Slot #{id} currently holds \"{}\". Saving here replaces its voice model and portrait.",
                                        slot.name
                                    ))
                                    .color(palette.warning),
                                );
                            });
                    } else {
                        ui.label(format!("Save a voice in slot #{id}."));
                    }
                }
                ui.add_space(6.0);
                file_picker_row(
                    ui,
                    "Voice model",
                    "The trained RVC model to copy into the Voice Library.",
                    &mut self.upload_paths.voice,
                    "RVC model",
                    &["pth", "safetensors", "onnx"],
                );
                ui.horizontal(|ui| {
                    let mut idx_path = self.upload_paths.index.clone().unwrap_or_default();
                    if file_picker_row(ui, "FAISS index", "Optional matching feature index. Keep any companion index data file beside it.", &mut idx_path, "FAISS index", &["index"]) {
                        self.upload_paths.index = Some(idx_path);
                    }
                    if self.upload_paths.index.is_some() && ui.small_button("Clear").clicked() {
                        self.upload_paths.index = None;
                    }
                });
                ui.horizontal(|ui| {
                    file_picker_row(
                        ui,
                        "Portrait",
                        "Optional PNG or JPEG image shown on the voice's library card.",
                        &mut self.upload_portrait,
                        "PNG or JPEG image",
                        &["png", "jpg", "jpeg"],
                    );
                    if !self.upload_portrait.as_os_str().is_empty()
                        && ui.small_button("Clear").clicked()
                    {
                        self.upload_portrait.clear();
                    }
                });
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if studio::pill_button(ui, palette, "Cancel", PillStyle::Secondary, true)
                        .clicked()
                    {
                        self.modal = slot_id.map(|_| Modal::ManageModels(ManageScreen::List));
                    }
                    let ready = idle && !self.upload_paths.voice.as_os_str().is_empty();
                    let (save_label, save_style) = if existing.is_some()
                        && let Some(id) = slot_id
                    {
                        (format!("Replace slot #{id}"), PillStyle::Danger)
                    } else {
                        (String::from("Save to library"), PillStyle::Primary)
                    };
                    if studio::pill_button(ui, palette, &save_label, save_style, ready).clicked() {
                        let paths = self.upload_paths.clone();
                        let portrait = self.upload_portrait.clone();
                        self.model_task(
                            "Saving voice to library...",
                            "Voice saved to library",
                            move |engine| {
                                let portrait = (!portrait.as_os_str().is_empty())
                                    .then_some(portrait.as_path());
                                crate::management::install_local(engine, slot_id, &paths, portrait)
                            },
                        );
                        self.modal = slot_id.map(|_| Modal::ManageModels(ManageScreen::List));
                    }
                });
            }
            ManageScreen::DownloadSample(slot_id) => {
                ui.horizontal_wrapped(|ui| {
                    let back_label = if slot_id.is_some() { "Back" } else { "Close" };
                    if studio::pill_button(ui, palette, back_label, PillStyle::Secondary, true)
                        .clicked()
                    {
                        self.sample_confirm_overwrite = None;
                        self.modal = slot_id.map(|_| Modal::ManageModels(ManageScreen::List));
                    }
                    let target_text = match slot_id {
                        Some(id) => format!("Install into slot #{id}"),
                        None => format!(
                            "Install into next empty slot (#{})",
                            self.first_empty_slot()
                        ),
                    };
                    ui.label(RichText::new(target_text).strong().color(palette.ink));
                    setting_help(
                        ui.checkbox(&mut self.sample_index, "Include FAISS index"),
                        "Also downloads the sample's matching feature index when available.",
                    );
                });
                ui.add_space(6.0);

                let existing_slot = slot_id.and_then(|id| self.library.slot(id)).cloned();
                if let (Some(id), Some(existing)) = (slot_id, existing_slot.as_ref()) {
                    egui::Frame::new()
                        .fill(palette.warning.gamma_multiply(0.14))
                        .stroke(Stroke::new(1.0, palette.warning))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(format!(
                                    "Slot #{id} currently holds \"{}\". Downloading here replaces it.",
                                    existing.name
                                ))
                                .color(palette.warning),
                            );
                        });
                    ui.add_space(6.0);
                }

                if let Some((confirm_slot, confirm_sample_id)) =
                    self.sample_confirm_overwrite.clone()
                    && Some(confirm_slot) == slot_id
                {
                    let existing_name = existing_slot
                        .as_ref()
                        .map_or("existing voice", |s| s.name.as_str());
                    egui::Frame::new()
                        .fill(palette.error.gamma_multiply(0.12))
                        .stroke(Stroke::new(1.0, palette.error))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "Replace slot #{confirm_slot} (\"{existing_name}\")?"
                                    ))
                                    .strong()
                                    .color(palette.ink),
                                );
                                if studio::pill_button(
                                    ui,
                                    palette,
                                    "Cancel",
                                    PillStyle::Secondary,
                                    true,
                                )
                                .clicked()
                                {
                                    self.sample_confirm_overwrite = None;
                                }
                                if studio::pill_button(
                                    ui,
                                    palette,
                                    &format!("Replace slot #{confirm_slot}"),
                                    PillStyle::Danger,
                                    idle,
                                )
                                .clicked()
                                {
                                    let use_index = self.sample_index;
                                    let backend = self.backend;
                                    self.model_task(
                                        "Downloading and installing sample...",
                                        "Sample installed",
                                        move |engine| {
                                            crate::management::install_sample_into(
                                                engine,
                                                Some(confirm_slot),
                                                &confirm_sample_id,
                                                use_index,
                                                backend,
                                            )
                                        },
                                    );
                                    self.sample_confirm_overwrite = None;
                                    self.modal = Some(Modal::ManageModels(ManageScreen::List));
                                }
                            });
                        });
                    ui.add_space(6.0);
                }

                if self.library.samples.is_empty() {
                    ui.label(
                        RichText::new("Sample catalog has not loaded or is unavailable offline.")
                            .color(palette.muted),
                    );
                    return;
                }

                let mut langs = BTreeSet::new();
                for s in &self.library.samples {
                    if !s.lang.is_empty() {
                        langs.insert(s.lang.clone());
                    }
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Lang:").size(12.5).color(palette.muted));
                    if studio::pill_button(
                        ui,
                        palette,
                        "All",
                        if self.sample_lang_filter == "All" {
                            PillStyle::Active
                        } else {
                            PillStyle::Secondary
                        },
                        true,
                    )
                    .clicked()
                    {
                        self.sample_lang_filter = "All".into();
                    }
                    for lang in &langs {
                        if studio::pill_button(
                            ui,
                            palette,
                            lang,
                            if &self.sample_lang_filter == lang {
                                PillStyle::Active
                            } else {
                                PillStyle::Secondary
                            },
                            true,
                        )
                        .clicked()
                        {
                            self.sample_lang_filter = lang.clone();
                        }
                    }
                });
                ui.add_space(8.0);

                let samples: Vec<_> = self
                    .library
                    .samples
                    .iter()
                    .filter(|s| {
                        self.sample_lang_filter == "All" || s.lang == self.sample_lang_filter
                    })
                    .cloned()
                    .collect();
                let mut install_sample_id: Option<String> = None;

                egui::ScrollArea::vertical()
                    .id_salt("sample-catalog-list")
                    .max_height(360.0)
                    .show(ui, |ui| {
                        for sample in &samples {
                            studio::subcard_frame(palette).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.vertical(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&sample.name)
                                                    .strong()
                                                    .color(palette.ink),
                                            );
                                            if !sample.lang.is_empty() {
                                                studio::badge(
                                                    ui,
                                                    palette,
                                                    &sample.lang,
                                                    palette.muted,
                                                );
                                            }
                                            studio::badge(
                                                ui,
                                                palette,
                                                &sample.model_type,
                                                palette.muted,
                                            );
                                            if !sample.f0 {
                                                studio::badge(ui, palette, "No F0", palette.muted);
                                            }
                                        });
                                        if is_safe_http_url(&sample.terms_url)
                                            && ui
                                                .link(
                                                    RichText::new("terms of use")
                                                        .size(11.5)
                                                        .color(palette.accent),
                                                )
                                                .clicked()
                                        {
                                            ui.ctx().open_url(egui::OpenUrl::new_tab(
                                                &sample.terms_url,
                                            ));
                                        }
                                    });
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if studio::pill_button(
                                            ui,
                                            palette,
                                            "Download",
                                            PillStyle::Primary,
                                            idle,
                                        )
                                        .clicked()
                                        {
                                            install_sample_id = Some(sample.id.clone());
                                        }
                                    });
                                });
                            });
                            ui.add_space(4.0);
                        }
                    });

                if let Some(sample_id) = install_sample_id {
                    if let (Some(id), Some(_)) = (slot_id, existing_slot) {
                        self.sample_confirm_overwrite = Some((id, sample_id));
                    } else {
                        let use_index = self.sample_index;
                        let backend = self.backend;
                        self.model_task(
                            "Downloading and installing sample...",
                            "Sample installed",
                            move |engine| {
                                crate::management::install_sample_into(
                                    engine, slot_id, &sample_id, use_index, backend,
                                )
                            },
                        );
                        self.sample_confirm_overwrite = None;
                        self.modal = slot_id.map(|_| Modal::ManageModels(ManageScreen::List));
                    }
                }
            }
            ManageScreen::Edit(slot_id) => {
                if self.edit_draft.slot_id != Some(slot_id)
                    && let Some(slot) = self.library.slot(slot_id).cloned()
                {
                    self.open_edit_modal(&slot);
                }
                labeled_row(
                    ui,
                    "Name",
                    "Sets the name displayed on this voice's library card.",
                    |ui| {
                        ui.text_edit_singleline(&mut self.edit_draft.name);
                    },
                );
                labeled_row(
                    ui,
                    "Credit",
                    "Credits the model's creator or source.",
                    |ui| {
                        ui.text_edit_singleline(&mut self.edit_draft.credit);
                    },
                );
                labeled_row(
                    ui,
                    "Terms URL",
                    "Links to the model's terms of use.",
                    |ui| {
                        ui.text_edit_singleline(&mut self.edit_draft.terms_url);
                    },
                );
                labeled_row(
                    ui,
                    "Description",
                    "Adds notes to this voice's library entry.",
                    |ui| {
                        ui.text_edit_multiline(&mut self.edit_draft.description);
                    },
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Speakers")
                        .size(12.5)
                        .strong()
                        .color(palette.ink),
                );
                let mut remove_idx = None;
                let speakers_len = self.edit_draft.speakers.len();
                for (idx, (id_str, label)) in self.edit_draft.speakers.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(id_str)
                                .hint_text("ID")
                                .desired_width(56.0),
                        );
                        ui.add(
                            egui::TextEdit::singleline(label)
                                .hint_text("Speaker name")
                                .desired_width(180.0),
                        );
                        if speakers_len > 1 && ui.small_button("Remove").clicked() {
                            remove_idx = Some(idx);
                        }
                    });
                }
                if let Some(idx) = remove_idx {
                    self.edit_draft.speakers.remove(idx);
                    self.edit_draft.validation_error = None;
                }
                if ui.small_button("+ Add speaker").clicked() {
                    let next_id = (0_i64..)
                        .find(|candidate| {
                            let s = candidate.to_string();
                            !self
                                .edit_draft
                                .speakers
                                .iter()
                                .any(|(id, _)| id.trim() == s)
                        })
                        .unwrap_or(0);
                    self.edit_draft
                        .speakers
                        .push((next_id.to_string(), format!("Speaker {next_id}")));
                    self.edit_draft.validation_error = None;
                }
                if let Some(err) = &self.edit_draft.validation_error {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(12.0).color(palette.error));
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if studio::pill_button(ui, palette, "Back", PillStyle::Secondary, true)
                        .clicked()
                    {
                        self.modal = Some(Modal::ManageModels(ManageScreen::List));
                    }
                    if studio::pill_button(
                        ui,
                        palette,
                        "Change portrait...",
                        PillStyle::Secondary,
                        idle,
                    )
                    .clicked()
                    {
                        self.pick_and_install_icon(slot_id);
                    }
                    if studio::pill_button(ui, palette, "Save", PillStyle::Primary, idle).clicked()
                    {
                        match validate_speakers(&self.edit_draft.speakers) {
                            Ok(speakers) => {
                                self.edit_draft.validation_error = None;
                                let name = self.edit_draft.name.clone();
                                let description = self.edit_draft.description.clone();
                                let credit = self.edit_draft.credit.clone();
                                let terms_url = self.edit_draft.terms_url.clone();
                                self.model_task(
                                    "Saving slot information...",
                                    "Slot information saved",
                                    move |engine| {
                                        let mut state = engine.lock().unwrap();
                                        let slot = state
                                            .slots
                                            .get_mut(&slot_id)
                                            .ok_or_else(|| anyhow::anyhow!("Slot is empty"))?;
                                        slot.update_info([
                                            ("name", serde_json::json!(name)),
                                            ("description", serde_json::json!(description)),
                                            ("credit", serde_json::json!(credit)),
                                            ("termsOfUseUrl", serde_json::json!(terms_url)),
                                            ("speakers", speakers),
                                        ])
                                    },
                                );
                                self.modal = Some(Modal::ManageModels(ManageScreen::List));
                            }
                            Err(msg) => {
                                self.edit_draft.validation_error = Some(msg);
                            }
                        }
                    }
                });
            }
            ManageScreen::ConfirmDelete(slot_id) => {
                let slot = self.library.slot(slot_id).cloned();
                let name = slot.as_ref().map_or("Voice model", |s| s.name.as_str());
                ui.label(
                    RichText::new(format!(
                        "Delete #{slot_id} ({name})? This permanently removes the model files from model_dir."
                    ))
                    .color(palette.ink),
                );
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if studio::pill_button(ui, palette, "Back", PillStyle::Secondary, true)
                        .clicked()
                    {
                        self.modal = Some(Modal::ManageModels(ManageScreen::List));
                    }
                    if studio::pill_button(ui, palette, "Delete slot", PillStyle::Danger, idle)
                        .clicked()
                    {
                        if let Some(old_path) = slot.as_ref().and_then(|s| s.icon_path.as_ref()) {
                            self.portraits.invalidate(old_path);
                        }
                        self.model_task(
                            "Deleting voice slot...",
                            "Voice slot deleted",
                            move |engine| crate::management::delete_slot(engine, slot_id),
                        );
                        self.modal = Some(Modal::ManageModels(ManageScreen::List));
                    }
                });
            }
        }
    }

    fn render_occupied_manage_row(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        palette: &Palette,
        slot: &SlotView,
        idle: bool,
    ) {
        let is_active = self.library.active == Some(slot.id);
        ui.horizontal(|ui| {
            let interactive_icon = idle && slot.stored;
            let (icon_rect, icon_resp) = ui.allocate_exact_size(
                Vec2::splat(52.0),
                if interactive_icon {
                    egui::Sense::click()
                } else {
                    egui::Sense::hover()
                },
            );
            icon_resp.widget_info(|| {
                WidgetInfo::labeled(
                    WidgetType::Button,
                    interactive_icon,
                    format!("Change portrait for {}", slot.name),
                )
            });
            let tex = slot
                .icon_path
                .as_deref()
                .and_then(|p| self.portraits.get_or_load(ctx, p));
            studio::paint_portrait(ui.painter(), icon_rect, tex.as_ref(), palette, is_active, 8);
            if interactive_icon && (icon_resp.hovered() || icon_resp.has_focus()) {
                ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                let painter = ui.painter();
                painter.rect_stroke(
                    icon_rect,
                    CornerRadius::same(8),
                    Stroke::new(2.0, palette.accent),
                    StrokeKind::Inside,
                );
                let scrim = egui::Rect::from_min_max(
                    egui::pos2(icon_rect.left(), icon_rect.bottom() - 16.0),
                    icon_rect.right_bottom(),
                );
                painter.rect_filled(
                    scrim,
                    CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 8,
                        se: 8,
                    },
                    Color32::from_rgba_unmultiplied(15, 13, 20, 185),
                );
                painter.text(
                    scrim.center(),
                    egui::Align2::CENTER_CENTER,
                    "Edit",
                    FontId::proportional(10.5),
                    Color32::WHITE,
                );
            }
            let clicked_icon = icon_resp.clicked();
            icon_resp.on_hover_text("Click to change the portrait. Choose a PNG or JPEG image.");
            if clicked_icon && interactive_icon {
                if let Some(old_path) = &slot.icon_path {
                    self.portraits.invalidate(old_path);
                }
                self.pick_and_install_icon(slot.id);
            }

            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("#{}  {}", slot.id, slot.name))
                            .strong()
                            .color(palette.ink),
                    );
                    if is_active {
                        studio::badge(ui, palette, "Selected", palette.live);
                    }
                    if slot.is_onnx || slot.has_exported_onnx {
                        studio::badge(ui, palette, "ONNX", palette.accent);
                    }
                    if slot.has_index {
                        studio::badge(ui, palette, "Index", palette.muted);
                    }
                });
                ui.label(
                    RichText::new(format!(
                        "{} · {} · {} Hz · {} ({})",
                        slot.model_type,
                        slot.version,
                        slot.sampling_rate,
                        slot.embedder,
                        slot.emb_channels
                    ))
                    .size(11.5)
                    .color(palette.muted),
                );
                ui.horizontal_wrapped(|ui| {
                    if is_active {
                        if studio::pill_button(ui, palette, "Unload", PillStyle::Secondary, idle)
                            .clicked()
                        {
                            self.model_task("Unloading model...", "Model unloaded", |engine| {
                                crate::management::select_model(engine, -1, true)
                            });
                        }
                    } else if studio::pill_button(ui, palette, "Select", PillStyle::Primary, idle)
                        .clicked()
                    {
                        let slot_id = slot.id;
                        let backend = self.backend;
                        self.model_task("Selecting model...", "Model selected", move |engine| {
                            crate::management::select_model_with_backend(
                                engine,
                                i64::from(slot_id),
                                Some(backend),
                                true,
                            )
                        });
                    }
                    if slot.stored
                        && !slot.is_onnx
                        && studio::pill_button(
                            ui,
                            palette,
                            "Export ONNX",
                            PillStyle::Secondary,
                            idle,
                        )
                        .clicked()
                    {
                        let slot_id = slot.id;
                        self.model_task(
                            "Exporting slot to ONNX...",
                            "ONNX exported",
                            move |engine| crate::management::export_slot_onnx(engine, slot_id),
                        );
                    }
                    if slot.stored
                        && studio::pill_button(ui, palette, "Edit", PillStyle::Secondary, idle)
                            .clicked()
                    {
                        self.open_edit_modal(slot);
                    }
                    if studio::pill_button(ui, palette, "Upload", PillStyle::Secondary, idle)
                        .clicked()
                    {
                        let mut paths = self.paths.clone();
                        paths.voice.clear();
                        paths.index = None;
                        self.open_library_upload(Some(slot.id), paths);
                    }
                    if studio::pill_button(ui, palette, "DL sample", PillStyle::Secondary, idle)
                        .clicked()
                    {
                        self.sample_confirm_overwrite = None;
                        self.modal = Some(Modal::ManageModels(ManageScreen::DownloadSample(Some(
                            slot.id,
                        ))));
                    }
                    if slot.stored
                        && studio::pill_button(ui, palette, "Delete", PillStyle::Danger, idle)
                            .clicked()
                    {
                        self.modal =
                            Some(Modal::ManageModels(ManageScreen::ConfirmDelete(slot.id)));
                    }
                });
            });
        });
    }

    fn pick_and_install_icon(&mut self, slot_id: u32) {
        if let Some(file) = rfd::FileDialog::new()
            .add_filter("PNG or JPEG image", &["png", "jpg", "jpeg"])
            .pick_file()
        {
            self.model_task("Updating portrait...", "Portrait updated", move |engine| {
                crate::management::install_icon_local(engine, slot_id, &file)
            });
        }
    }

    fn render_merge_lab_modal(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        let idle = self.model_idle();
        let all_pth: Vec<_> = self
            .library
            .slots
            .iter()
            .filter(|slot| slot.stored && !slot.is_onnx)
            .cloned()
            .collect();

        if all_pth.is_empty() {
            ui.label(
                RichText::new(
                    "No stored PyTorch (.pth / .safetensors) slots are available to merge.",
                )
                .color(palette.muted),
            );
            return;
        }

        let reference = self
            .merge_rows
            .first()
            .and_then(|(id, _)| id.and_then(|id| all_pth.iter().find(|s| s.id == id)))
            .cloned();
        let compatible: Vec<_> = if let Some(ref base) = reference {
            all_pth
                .iter()
                .filter(|s| {
                    s.emb_channels == base.emb_channels
                        && s.sampling_rate == base.sampling_rate
                        && s.f0 == base.f0
                })
                .cloned()
                .collect()
        } else {
            all_pth.clone()
        };

        ui.label(
            RichText::new("Blend up to 4 compatible PyTorch RVC models.")
                .size(12.5)
                .color(palette.muted),
        );
        ui.add_space(8.0);

        for row_idx in 0..self.merge_rows.len() {
            let (mut slot_sel, mut weight) = self.merge_rows[row_idx];
            ui.horizontal(|ui| {
                let label = slot_sel
                    .and_then(|id| all_pth.iter().find(|s| s.id == id))
                    .map_or_else(
                        || String::from("Select model"),
                        |s| format!("#{} {}", s.id, s.name),
                    );
                let source = ComboBox::from_id_salt(("merge-slot", row_idx))
                    .selected_text(label)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut slot_sel, None, "None");
                        let list = if row_idx == 0 { &all_pth } else { &compatible };
                        for slot in list {
                            ui.selectable_value(
                                &mut slot_sel,
                                Some(slot.id),
                                format!("#{} {} ({} Hz)", slot.id, slot.name, slot.sampling_rate),
                            );
                        }
                    });
                setting_help(source.response, "Selects a source voice for the merge.");
                setting_help(
                    ui.add(egui::Slider::new(&mut weight, 0..=100).suffix("%")),
                    "Sets this voice's relative weight in the merge. Zero excludes this voice.",
                );
            });
            self.merge_rows[row_idx] = (slot_sel, weight);
        }

        ui.horizontal(|ui| {
            if self.merge_rows.len() < 4
                && studio::pill_button(ui, palette, "+ Add model", PillStyle::Secondary, true)
                    .clicked()
            {
                self.merge_rows.push((None, 0));
            }
            if self.merge_rows.len() > 2
                && studio::pill_button(ui, palette, "Remove last", PillStyle::Secondary, true)
                    .clicked()
            {
                self.merge_rows.pop();
            }
        });

        ui.add_space(10.0);
        let pairs: Vec<(PathBuf, f32)> = self
            .merge_rows
            .iter()
            .filter_map(|(id, w)| {
                let id = (*id)?;
                if *w == 0 {
                    return None;
                }
                let slot = compatible.iter().find(|s| s.id == id)?;
                Some((slot.voice_path.clone(), *w as f32))
            })
            .collect();

        ui.horizontal_wrapped(|ui| {
            let prev_target = self.merge_target_slot;
            setting_help(
                ui.add(
                    egui::DragValue::new(&mut self.merge_target_slot)
                        .range(0..=crate::slots::SLOT_COUNT - 1)
                        .prefix("Target slot #"),
                ),
                "Selects the library slot where the merged voice will be saved.",
            );
            if self.merge_target_slot != prev_target {
                self.merge_confirm_overwrite = None;
            }
            if let Some(existing) = self.library.slot(self.merge_target_slot) {
                studio::badge(
                    ui,
                    palette,
                    &format!("Occupied: {}", existing.name),
                    palette.warning,
                );
            } else {
                studio::badge(ui, palette, "Empty slot", palette.live);
            }
        });
        ui.add_space(6.0);

        let target = self.merge_target_slot;
        let existing_target = self.library.slot(target).cloned();
        let confirm_armed =
            self.merge_confirm_overwrite == Some(target) && existing_target.is_some();

        if confirm_armed && let Some(existing) = &existing_target {
            egui::Frame::new()
                .fill(palette.error.gamma_multiply(0.12))
                .stroke(Stroke::new(1.0, palette.error))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Slot #{target} holds \"{}\". Overwrite it?",
                                existing.name
                            ))
                            .strong()
                            .color(palette.ink),
                        );
                        if studio::pill_button(ui, palette, "Cancel", PillStyle::Secondary, true)
                            .clicked()
                        {
                            self.merge_confirm_overwrite = None;
                        }
                        if studio::pill_button(
                            ui,
                            palette,
                            &format!("Overwrite slot #{target}"),
                            PillStyle::Danger,
                            idle && !pairs.is_empty(),
                        )
                        .clicked()
                        {
                            let pairs = pairs.clone();
                            let backend = self.backend;
                            self.model_task(
                                "Merging models into slot...",
                                "Merged model installed",
                                move |engine| {
                                    let merged = crate::checkpoint::Checkpoint::merge(&pairs)?;
                                    let (root, assets) = {
                                        let state = engine.lock().unwrap();
                                        (
                                            state.model_root.clone(),
                                            state.paths.clone().unwrap_or_default(),
                                        )
                                    };
                                    let staging =
                                        crate::slots::Slot::prepare(&root, target, &assets)?;
                                    merged.save_pytorch(&staging.payload.join("merged.pth"))?;
                                    let slot = staging.candidate("merged.pth", None)?;
                                    crate::management::install(engine, target, staging, slot)?;
                                    crate::management::select_model_with_backend(
                                        engine,
                                        i64::from(target),
                                        Some(backend),
                                        true,
                                    )
                                },
                            );
                            self.merge_confirm_overwrite = None;
                            self.modal = None;
                        }
                    });
                });
            ui.add_space(6.0);
        }

        ui.horizontal_wrapped(|ui| {
            if !confirm_armed
                && studio::pill_button(
                    ui,
                    palette,
                    "Merge into slot",
                    PillStyle::Primary,
                    idle && !pairs.is_empty(),
                )
                .clicked()
            {
                if existing_target.is_some() {
                    self.merge_confirm_overwrite = Some(target);
                } else {
                    let pairs = pairs.clone();
                    let backend = self.backend;
                    self.model_task(
                        "Merging models into slot...",
                        "Merged model installed",
                        move |engine| {
                            let merged = crate::checkpoint::Checkpoint::merge(&pairs)?;
                            let (root, assets) = {
                                let state = engine.lock().unwrap();
                                (
                                    state.model_root.clone(),
                                    state.paths.clone().unwrap_or_default(),
                                )
                            };
                            let staging = crate::slots::Slot::prepare(&root, target, &assets)?;
                            merged.save_pytorch(&staging.payload.join("merged.pth"))?;
                            let slot = staging.candidate("merged.pth", None)?;
                            crate::management::install(engine, target, staging, slot)?;
                            crate::management::select_model_with_backend(
                                engine,
                                i64::from(target),
                                Some(backend),
                                true,
                            )
                        },
                    );
                    self.merge_confirm_overwrite = None;
                    self.modal = None;
                }
            }
            if studio::pill_button(
                ui,
                palette,
                "Save merged .pth...",
                PillStyle::Secondary,
                idle && !pairs.is_empty(),
            )
            .clicked()
                && let Some(output) = rfd::FileDialog::new()
                    .add_filter("PyTorch checkpoint", &["pth"])
                    .set_file_name("merged.pth")
                    .save_file()
            {
                self.model_task(
                    "Merging checkpoints...",
                    "Merged checkpoint saved",
                    move |_| {
                        anyhow::ensure!(
                            !crate::slots::is_redirect(&output)?,
                            "Invalid merged checkpoint path"
                        );
                        let merged = crate::checkpoint::Checkpoint::merge(&pairs)?;
                        let temp =
                            output.with_file_name(format!(".merge-{}", uuid::Uuid::new_v4()));
                        merged.save_pytorch(&temp)?;
                        if let Err(error) = std::fs::rename(&temp, &output) {
                            let _ = std::fs::remove_file(&temp);
                            return Err(error.into());
                        }
                        Ok(())
                    },
                );
            }
        });
    }

    fn render_advanced_modal(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        let idle = self.model_idle();
        let old_controls = self.controls;
        labeled_row(
            ui,
            "Crossfade",
            "Blends the overlap between successive converted blocks to smooth joins.",
            |ui| {
                ui.add_enabled_ui(!self.converting(), |ui| {
                    ui.add(
                        egui::Slider::new(&mut self.controls.overlap_seconds, 0.05..=0.20)
                            .step_by(0.01)
                            .suffix(" s")
                            .clamping(SliderClamping::Never),
                    );
                });
            },
        );
        labeled_row(
            ui,
            "Trim leading silence",
            "Skips the leading context window during pitch extraction to reduce pitch processing (Legacy SilenceFront).",
            |ui| {
                ui.checkbox(
                    &mut self.controls.silence_front,
                    "Trim leading silence window before pitch extraction",
                );
            },
        );
        labeled_row(
            ui,
            "Consonant protection",
            "Lower values preserve more original features in unvoiced sounds such as consonants. 0.5 disables protection. Saved with Voice defaults.",
            |ui| {
                ui.add(egui::Slider::new(&mut self.controls.protect, 0.0..=0.5).step_by(0.05));
            },
        );
        if self.controls != old_controls {
            self.controls_dirty = true;
        }

        ui.add_space(6.0);
        ui.add_enabled_ui(idle, |ui| {
            if setting_help(
                ui.checkbox(&mut self.use_onnx, "Convert to ONNX / Use exported ONNX"),
                "Uses an ONNX export for compatible stored voices. Creates an export when needed.",
            )
            .changed()
            {
                let value = self.use_onnx;
                self.model_task(
                    "Updating ONNX mode...",
                    "ONNX mode updated",
                    move |engine| {
                        crate::management::update_inference(
                            engine,
                            crate::management::InferenceSetting::UseOnnx(value),
                        )
                    },
                );
            }
            if setting_help(
                ui.checkbox(&mut self.force_fp32, "Force FP32 precision"),
                "Uses available full-precision versions of the ContentVec and pitch assets.",
            )
            .changed()
            {
                let value = self.force_fp32;
                self.model_task(
                    "Updating precision...",
                    "Precision updated",
                    move |engine| {
                        crate::management::update_inference(
                            engine,
                            crate::management::InferenceSetting::ForceFp32(value),
                        )
                    },
                );
            }
        });
        setting_help(
            ui.checkbox(
                &mut self.skip_passthrough_confirm,
                "Skip Pass-through confirmation dialog",
            ),
            "Enables pass-through without asking for confirmation during this session.",
        );

        ui.add_space(8.0);
        ui.collapsing("Custom embedder & pitch paths", |ui| {
            ui.add_enabled_ui(idle, |ui| {
                file_picker_row(
                    ui,
                    "ContentVec",
                    "The ContentVec ONNX model extracts speech features for voice conversion.",
                    &mut self.paths.contentvec,
                    "ONNX model",
                    &["onnx"],
                );
                let mut pitch = self.paths.pitch.clone().unwrap_or_default();
                if file_picker_row(
                    ui,
                    "Pitch model",
                    "The pitch detector model used to estimate F0 when the selected voice requires it.",
                    &mut pitch,
                    "Pitch model",
                    &["onnx", "pt", "pth", "safetensors"],
                ) {
                    self.paths.pitch = Some(pitch);
                    self.pitch_detector = None;
                }
                if studio::pill_button(ui, palette, "Apply custom paths", PillStyle::Primary, idle)
                    .clicked()
                {
                    let custom = self.paths.clone();
                    let backend = self.backend;
                    let pitch_detector = self.pitch_detector.clone();
                    self.model_task(
                        "Applying model paths...",
                        "Model paths applied",
                        move |engine| {
                            let force_fp32 = engine.lock().unwrap().force_fp32;
                            let configured =
                                custom.configured(pitch_detector.as_deref(), force_fp32)?;
                            if configured.voice.as_os_str().is_empty() {
                                return Ok(());
                            }
                            let model = configured.open(backend)?;
                            let mut state = engine.lock().unwrap();
                            let slot = state.selected_slot;
                            state.pitch_detector = pitch_detector;
                            state.change_model(configured, backend, model, slot);
                            state.save_settings()
                        },
                    );
                }
            });
        });

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            if setting_help(
                studio::pill_button(
                    ui,
                    palette,
                    "Reset all settings...",
                    PillStyle::Danger,
                    idle,
                ),
                "Reset pitch, chunk size, sample rate, device selections, and inference options back to defaults.",
            )
            .clicked()
            {
                self.modal = Some(Modal::ResetConfirm);
            }
        });
    }

    fn render_server_info_modal(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        palette: &Palette,
    ) {
        let api_url = format!("http://{}", self.address);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Client API:").color(palette.muted));
            ui.label(RichText::new(&api_url).strong().color(palette.accent));
            if studio::pill_button(ui, palette, "Copy URL", PillStyle::Secondary, true).clicked() {
                ctx.copy_text(api_url);
                self.copied_feedback = Some(("Copied URL", Instant::now()));
            }
            if studio::pill_button(ui, palette, "Copy JSON", PillStyle::Secondary, true).clicked() {
                ctx.copy_text(self.server_info_cache.clone());
                self.copied_feedback = Some(("Copied JSON", Instant::now()));
            }
            if studio::pill_button(ui, palette, "Refresh", PillStyle::Secondary, true).clicked()
                && let Ok(state) = self.engine.try_lock()
            {
                self.server_info_cache =
                    serde_json::to_string_pretty(&state.info()).unwrap_or_default();
            }
            if let Some((msg, at)) = self.copied_feedback
                && at.elapsed() < Duration::from_secs(2)
            {
                ui.label(RichText::new(msg).size(12.0).color(palette.live).strong());
            }
        });
        ui.add_space(8.0);
        egui::ScrollArea::vertical()
            .id_salt("server-info-json")
            .max_height(380.0)
            .show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.server_info_cache.as_str())
                        .code_editor()
                        .desired_width(f32::INFINITY),
                );
            });
    }

    fn render_passthrough_confirm_modal(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        ui.label(
            RichText::new("Pass-through routes your microphone directly to the output without voice conversion. Be careful of speaker feedback if using open speakers.")
                .color(palette.ink),
        );
        ui.add_space(8.0);
        setting_help(
            ui.checkbox(
                &mut self.skip_passthrough_confirm,
                "Don't ask again this session",
            ),
            "Skips this confirmation until the app closes.",
        );
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if studio::pill_button(ui, palette, "Cancel", PillStyle::Secondary, true).clicked() {
                self.modal = None;
            }
            if studio::pill_button(ui, palette, "Enable pass-through", PillStyle::Primary, true)
                .clicked()
            {
                self.pass_through = true;
                self.pass_through_dirty = true;
                self.modal = None;
            }
        });
    }

    fn render_quick_load_modal(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        let idle = self.model_idle();
        file_picker_row(
            ui,
            "RVC voice",
            "The trained RVC model to load directly or save to the library.",
            &mut self.quick_paths.voice,
            "RVC model",
            &["pth", "safetensors", "onnx"],
        );
        file_picker_row(
            ui,
            "ContentVec",
            "The ContentVec ONNX model extracts speech features for voice conversion.",
            &mut self.quick_paths.contentvec,
            "ONNX model",
            &["onnx"],
        );
        ui.horizontal(|ui| {
            let mut pitch = self.quick_paths.pitch.clone().unwrap_or_default();
            if file_picker_row(
                ui,
                "Pitch model",
                "The pitch detector model used to estimate F0 when the selected voice requires it.",
                &mut pitch,
                "Pitch model",
                &["onnx", "pt", "pth", "safetensors"],
            ) {
                self.quick_paths.pitch = Some(pitch);
            }
            if self.quick_paths.pitch.is_some() && ui.small_button("Clear").clicked() {
                self.quick_paths.pitch = None;
            }
        });
        ui.horizontal(|ui| {
            let mut index = self.quick_paths.index.clone().unwrap_or_default();
            if file_picker_row(
                ui,
                "FAISS index",
                "Optional matching feature index. Keep any companion index data file beside it.",
                &mut index,
                "FAISS index",
                &["index"],
            ) {
                self.quick_paths.index = Some(index);
            }
            if self.quick_paths.index.is_some() && ui.small_button("Clear").clicked() {
                self.quick_paths.index = None;
            }
        });
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if studio::pill_button(ui, palette, "Cancel", PillStyle::Secondary, true).clicked() {
                self.modal = None;
            }
            let ready = idle && !self.quick_paths.voice.as_os_str().is_empty();
            if studio::pill_button(
                ui,
                palette,
                "Save to library...",
                PillStyle::Secondary,
                ready,
            )
            .clicked()
            {
                self.open_library_upload(None, self.quick_paths.clone());
            }
            if studio::pill_button(ui, palette, "Load directly", PillStyle::Primary, ready)
                .clicked()
            {
                let mut paths = self.quick_paths.clone();
                paths.pitch = paths.pitch.filter(|p| !p.as_os_str().is_empty());
                let backend = self.backend;
                let pitch_detector = self.pitch_detector.clone();
                self.model_task("Loading model...", "Model loaded", move |engine| {
                    let force_fp32 = engine.lock().unwrap().force_fp32;
                    let configured = paths.configured(pitch_detector.as_deref(), force_fp32)?;
                    let model = configured.open(backend)?;
                    let mut state = engine.lock().unwrap();
                    state.pitch_detector = pitch_detector;
                    state.change_model(configured, backend, model, None);
                    state.save_settings()
                });
                self.modal = None;
            }
        });
    }

    fn render_reset_confirm_modal(&mut self, ui: &mut egui::Ui, palette: &Palette) {
        ui.label(
            RichText::new("Reset pitch, chunk, sample rate, device selections, and inference options back to defaults? Installed voice slots will be kept.")
                .color(palette.ink),
        );
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if studio::pill_button(ui, palette, "Cancel", PillStyle::Secondary, true).clicked() {
                self.modal = None;
            }
            if studio::pill_button(
                ui,
                palette,
                "Reset settings",
                PillStyle::Danger,
                self.model_idle(),
            )
            .clicked()
            {
                let engine = self.engine.clone();
                let result = {
                    let mut state = engine.lock().unwrap();
                    let res = state.reset_settings();
                    if res.is_ok() {
                        self.sync_from_reset(&state);
                    }
                    res
                };
                match result {
                    Ok(()) => {
                        self.error = None;
                        self.status = Some("Settings reset to defaults".into());
                    }
                    Err(error) => {
                        self.error = Some(format!("{error:#}"));
                    }
                }
                self.modal = None;
            }
        });
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        self.stop_conversion();
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, context: &egui::Context, _: &mut eframe::Frame) {
        if self.applied_theme != Some(self.theme) {
            studio::apply_theme(context, self.theme);
            self.applied_theme = Some(self.theme);
        }
        let palette = Palette::for_mode(self.theme);
        self.poll_loading();
        self.poll_colab_connect(context);
        self.poll_live_meter();
        self.sync_engine(context);
        self.handle_shortcuts(context);

        self.render_header(context, &palette);

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(palette.page).inner_margin(16.0))
            .show(context, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("main-workspace-scroll")
                    .show(ui, |ui| {
                        centered_workspace(ui, WORKSPACE_MAX_WIDTH, |ui| {
                            self.render_banners(ui, &palette);

                            let width = ui.available_width();
                            if width >= 850.0 {
                                let gap = 16.0;
                                let left_w = ((width - gap) * 5.0 / 12.0).max(300.0);
                                let right_w = (width - gap - left_w).max(380.0);
                                ui.horizontal_top(|ui| {
                                    ui.vertical(|ui| {
                                        ui.set_width(left_w);
                                        self.render_voice_library_card(ui, context, &palette);
                                    });
                                    ui.add_space(gap);
                                    ui.vertical(|ui| {
                                        ui.set_width(right_w);
                                        self.render_live_conversion_card(ui, context, &palette);
                                    });
                                });
                            } else {
                                self.render_voice_library_card(ui, context, &palette);
                                ui.add_space(16.0);
                                self.render_live_conversion_card(ui, context, &palette);
                            }

                            ui.add_space(20.0);
                            ui.label(
                                RichText::new("Audio settings")
                                    .size(19.0)
                                    .strong()
                                    .color(palette.ink),
                            );
                            ui.add_space(10.0);

                            if width >= 850.0 {
                                let gap = 16.0;
                                let half = ((width - gap) * 0.5).max(320.0);
                                ui.horizontal_top(|ui| {
                                    ui.vertical(|ui| {
                                        ui.set_width(half);
                                        self.render_devices_card(ui, &palette);
                                    });
                                    ui.add_space(gap);
                                    ui.vertical(|ui| {
                                        ui.set_width(half);
                                        self.render_quality_card(ui, &palette);
                                    });
                                });
                            } else {
                                self.render_devices_card(ui, &palette);
                                ui.add_space(16.0);
                                self.render_quality_card(ui, &palette);
                            }

                            ui.add_space(14.0);
                        });
                    });
            });

        self.render_modal(context, &palette);

        let any_dirty = self.controls_dirty
            || self.pass_through_dirty
            || self.recording_dirty
            || self.audio_preferences_dirty
            || self.ui_prefs_dirty
            || {
                #[cfg(windows)]
                {
                    self.portaudio_dirty
                }
                #[cfg(not(windows))]
                {
                    false
                }
            };
        let mut repaint_after: Option<Duration> = None;
        let mut schedule = |duration: Duration| {
            repaint_after = Some(match repaint_after {
                Some(current) => current.min(duration),
                None => duration,
            });
        };
        if any_dirty {
            schedule(Duration::from_millis(30));
        }
        if self.loading.is_some() {
            schedule(Duration::from_millis(60));
        }
        if let Some((_, at)) = self.copied_feedback {
            if at.elapsed() < Duration::from_secs(2) {
                schedule(Duration::from_millis(200));
            } else {
                self.copied_feedback = None;
            }
        }
        if let Some(deadline) = self.save_settings_at {
            let remaining = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(50));
            schedule(remaining);
        }
        if self.live.is_some() {
            schedule(Duration::from_millis(100));
        }
        if let Some(delay) = repaint_after {
            context.request_repaint_after(delay);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.live = None;
        self.flush_pending(true);
    }
}

fn centered_workspace(ui: &mut egui::Ui, max_width: f32, content: impl FnOnce(&mut egui::Ui)) {
    let avail = ui.available_width();
    let target = avail.min(max_width);
    let pad = ((avail - target) * 0.5).max(0.0);
    ui.horizontal(|ui| {
        if pad > 0.0 {
            ui.add_space(pad);
        }
        ui.vertical(|ui| {
            ui.set_width(target);
            content(ui);
        });
    });
}

fn setting_help(response: egui::Response, description: &str) -> egui::Response {
    if response.enabled() {
        response.on_hover_text(description)
    } else {
        response.on_disabled_hover_text(description)
    }
}

fn labeled_row(
    ui: &mut egui::Ui,
    label: &str,
    description: &str,
    widget: impl FnOnce(&mut egui::Ui),
) {
    let row = ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(108.0, 22.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.label(RichText::new(label).size(12.5));
            },
        );
        widget(ui);
    });
    let hover = ui.interact(
        row.response.rect,
        row.response.id.with("help"),
        egui::Sense::hover(),
    );
    setting_help(hover, description);
}

fn file_picker_row(
    ui: &mut egui::Ui,
    title: &str,
    description: &str,
    path: &mut PathBuf,
    filter_name: &str,
    formats: &[&str],
) -> bool {
    let mut picked = false;
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(96.0, 22.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                setting_help(ui.label(title), description);
            },
        );
        if setting_help(ui.button("Browse..."), description).clicked()
            && let Some(file) = rfd::FileDialog::new()
                .add_filter(filter_name, formats)
                .pick_file()
        {
            *path = file;
            picked = true;
        }
        if path.as_os_str().is_empty() {
            setting_help(ui.label(RichText::new("None selected").weak()), description);
        } else {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Selected file");
            setting_help(
                ui.label(RichText::new(name).weak()),
                &format!("{description}\n{}", path.display()),
            );
        }
    });
    picked
}

fn pitch_label(key: &str) -> &str {
    PITCH_DETECTORS
        .iter()
        .find(|(k, _)| *k == key)
        .map_or(key, |(_, label)| *label)
}

fn validate_speakers(rows: &[(String, String)]) -> Result<serde_json::Value, String> {
    if rows.is_empty() {
        return Err(String::from("At least one speaker is required."));
    }
    let mut map = serde_json::Map::new();
    for (id_str, label) in rows {
        let id_trimmed = id_str.trim();
        let id: i64 = id_trimmed
            .parse()
            .map_err(|_| format!("Speaker ID \"{id_trimmed}\" must be a non-negative integer."))?;
        if id < 0 {
            return Err(format!("Speaker ID \"{id_trimmed}\" must be non-negative."));
        }
        let key = id.to_string();
        if map.contains_key(&key) {
            return Err(format!("Duplicate speaker ID {key}."));
        }
        let label_trimmed = label.trim();
        if label_trimmed.is_empty() {
            return Err(format!("Speaker #{key} name cannot be empty."));
        }
        map.insert(key, serde_json::json!(label_trimmed));
    }
    Ok(serde_json::Value::Object(map))
}

fn is_safe_http_url(url: &str) -> bool {
    let trimmed = url.trim();
    trimmed.starts_with("https://") || trimmed.starts_with("http://")
}

fn portaudio_configured() -> bool {
    #[cfg(windows)]
    {
        crate::portaudio::configured()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn selected_device(
    devices: &DeviceList,
    index: Option<usize>,
    input: bool,
) -> Option<cpal::Device> {
    index
        .and_then(|index| devices.get(index))
        .map(|(_, device)| device.clone())
        .or_else(|| audio::default_device(input))
}

fn device_picker(
    ui: &mut egui::Ui,
    id: &str,
    default: &str,
    devices: &DeviceList,
    index: &mut Option<usize>,
) {
    let name = index
        .and_then(|index| devices.get(index))
        .map_or(default, |(name, _)| name.as_str());
    ComboBox::from_id_salt(id)
        .selected_text(name)
        .show_ui(ui, |ui| {
            ui.selectable_value(index, None, default);
            for (value, (name, _)) in devices.iter().enumerate() {
                ui.selectable_value(index, Some(value), name);
            }
        });
}

#[cfg(windows)]
fn is_asio_device(devices: &[serde_json::Value], id: i32) -> bool {
    id >= 0
        && devices
            .iter()
            .find(|d| d["index"].as_i64() == Some(i64::from(id)))
            .and_then(|d| d["hostAPI"].as_str())
            .is_some_and(|host| host.to_ascii_uppercase().contains("ASIO"))
}

#[cfg(windows)]
fn native_device_name(devices: &[serde_json::Value], id: i32) -> Option<String> {
    (id >= 0)
        .then(|| {
            devices
                .iter()
                .find(|device| device["index"].as_i64() == Some(i64::from(id)))
                .and_then(audio::device_label)
        })
        .flatten()
}

#[cfg(windows)]
fn resolve_portaudio_devices(settings: &mut audio::ServerAudio) {
    let resolve = |devices: &[serde_json::Value], id: &mut i32, name: &mut Option<String>| {
        *id = audio::resolve_native_device_id(devices, name.as_deref(), *id);
        *name = native_device_name(devices, *id);
    };
    resolve(
        &settings.input_devices,
        &mut settings.input_id,
        &mut settings.input_name,
    );
    resolve(
        &settings.output_devices,
        &mut settings.output_id,
        &mut settings.output_name,
    );
    resolve(
        &settings.output_devices,
        &mut settings.monitor_id,
        &mut settings.monitor_name,
    );
}

#[cfg(windows)]
fn native_device_picker(
    ui: &mut egui::Ui,
    salt: &str,
    fallback: &str,
    devices: &[serde_json::Value],
    id: &mut i32,
    host_filter: &str,
) -> bool {
    let before = *id;
    let name = native_device_name(devices, *id).unwrap_or_else(|| fallback.to_owned());
    ComboBox::from_id_salt(salt)
        .selected_text(name)
        .show_ui(ui, |ui| {
            ui.selectable_value(id, -1, fallback);
            for device in devices {
                let Some(index) = device["index"].as_i64() else {
                    continue;
                };
                let index_i32 = index as i32;
                let matches_filter = host_filter == "ALL"
                    || index_i32 == *id
                    || device["hostAPI"].as_str() == Some(host_filter);
                if matches_filter && let Some(label) = audio::device_label(device) {
                    ui.selectable_value(id, index_i32, label);
                }
            }
        });
    before != *id
}

fn driver_display_name() -> &'static str {
    match audio::driver_name() {
        "portaudio" => "PortAudio",
        "cpal" => "CPAL",
        other => other,
    }
}
