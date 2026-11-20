use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, TryRecvError},
    },
    time::{Duration, Instant},
};

use eframe::egui::{self, Color32, ComboBox, RichText};

use crate::{
    audio::{self, LiveAudio},
    engine::{ModelPaths, SharedEngine},
    model::{Backend, ConversionSettings},
};

const AMBER: Color32 = Color32::from_rgb(230, 170, 70);

pub fn run(
    engine: SharedEngine,
    address: SocketAddr,
    server_error: Arc<Mutex<Option<String>>>,
) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([800.0, 690.0])
            .with_min_inner_size([620.0, 520.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Voice Changer",
        options,
        Box::new(move |context| {
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = Color32::from_rgb(17, 21, 26);
            visuals.selection.bg_fill = Color32::from_rgb(25, 111, 102);
            context.egui_ctx.set_visuals(visuals);
            Ok(Box::new(Desktop::new(engine, address, server_error)))
        }),
    )
    .map_err(|error| anyhow::anyhow!("{error}"))
}

type DeviceList = Vec<(String, cpal::Device)>;
type ModelLoad = anyhow::Result<()>;

#[derive(Default)]
struct LibrarySnapshot {
    slots: Vec<(u32, String, bool)>,
    active: Option<u32>,
    samples: Vec<(String, String)>,
    voice: Option<PathBuf>,
}

impl LibrarySnapshot {
    fn from_engine(state: &crate::engine::Engine) -> Self {
        Self {
            slots: state
                .slots
                .iter()
                .map(|(&id, slot)| {
                    (
                        id,
                        slot.info["name"].as_str().unwrap_or_default().to_owned(),
                        crate::slots::is_onnx(&slot.paths.voice),
                    )
                })
                .collect(),
            active: state.selected_slot,
            samples: state
                .sample_models
                .iter()
                .filter_map(|sample| {
                    Some((
                        sample["id"].as_str()?.to_owned(),
                        sample["name"].as_str()?.to_owned(),
                    ))
                })
                .collect(),
            voice: state
                .selected_slot
                .and_then(|id| state.slots.get(&id).map(|slot| slot.paths.voice.clone()))
                .or_else(|| state.paths.as_ref().map(|paths| paths.voice.clone())),
        }
    }
}

struct Desktop {
    engine: SharedEngine,
    address: SocketAddr,
    server_error: Arc<Mutex<Option<String>>>,
    live: Option<LiveAudio>,
    loading: Option<(Receiver<ModelLoad>, &'static str, &'static str)>,
    loaded: String,
    error: Option<String>,
    input: DeviceList,
    output: DeviceList,
    input_index: Option<usize>,
    output_index: Option<usize>,
    monitor_index: Option<usize>,
    audio_preferences_dirty: bool,
    #[cfg(windows)]
    portaudio_audio: audio::ServerAudio,
    #[cfg(windows)]
    portaudio_dirty: bool,
    backend: Backend,
    paths: ModelPaths,
    pitch_detector: Option<String>,
    use_onnx: bool,
    force_fp32: bool,
    gain: f32,
    monitor_gain: f32,
    input_gain: f32,
    controls: ConversionSettings,
    chunk_size: u32,
    pass_through: bool,
    recording: bool,
    model_ready: bool,
    server_local: bool,
    controls_dirty: bool,
    pass_through_dirty: bool,
    recording_dirty: bool,
    save_settings_at: Option<Instant>,
    library: LibrarySnapshot,
    engine_model_key: (Option<u32>, Option<PathBuf>, Backend),
    engine_config_key: (Option<String>, bool, bool),
    target_slot: u32,
    library_slot: Option<u32>,
    sample: Option<String>,
    sample_index: bool,
    merge_slot: Option<u32>,
    merge_mix: f32,
    edit_field: &'static str,
    edit_value: String,
    edit_loaded: Option<(u32, &'static str)>,
    status: Option<String>,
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
            library_slot,
            recording,
            model_ready,
            server_local,
            library,
            engine_model_key,
            engine_config_key,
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
                state.selected_slot,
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
        let mut app = Self {
            engine,
            address,
            server_error,
            live: None,
            loading: None,
            loaded,
            error: None,
            input: Vec::new(),
            output: Vec::new(),
            input_index: None,
            output_index: None,
            monitor_index: None,
            audio_preferences_dirty: false,
            #[cfg(windows)]
            portaudio_audio: audio.clone(),
            #[cfg(windows)]
            portaudio_dirty: false,
            backend,
            paths,
            pitch_detector,
            use_onnx,
            force_fp32,
            gain: audio.output_gain,
            monitor_gain: audio.monitor_gain,
            input_gain: audio.input_gain,
            controls,
            chunk_size,
            pass_through,
            recording,
            model_ready,
            server_local,
            controls_dirty: false,
            pass_through_dirty: false,
            recording_dirty: false,
            save_settings_at: None,
            library,
            engine_model_key,
            engine_config_key,
            target_slot: 0,
            library_slot,
            sample: None,
            sample_index: false,
            merge_slot: None,
            merge_mix: 0.5,
            edit_field: "name",
            edit_value: String::new(),
            edit_loaded: None,
            status: None,
        };
        if portaudio_configured() {
            #[cfg(windows)]
            {
                if app.portaudio_audio.input_devices.is_empty() {
                    app.portaudio_audio.input_devices = audio::list_devices(true);
                }
                if app.portaudio_audio.output_devices.is_empty() {
                    app.portaudio_audio.output_devices = audio::list_devices(false);
                }
                let before = (
                    app.portaudio_audio.input_id,
                    app.portaudio_audio.output_id,
                    app.portaudio_audio.monitor_id,
                    app.portaudio_audio.input_name.clone(),
                    app.portaudio_audio.output_name.clone(),
                    app.portaudio_audio.monitor_name.clone(),
                );
                resolve_portaudio_devices(&mut app.portaudio_audio);
                let after = (
                    app.portaudio_audio.input_id,
                    app.portaudio_audio.output_id,
                    app.portaudio_audio.monitor_id,
                    app.portaudio_audio.input_name.clone(),
                    app.portaudio_audio.output_name.clone(),
                    app.portaudio_audio.monitor_name.clone(),
                );
                let mut state = app.engine.lock().unwrap();
                if state.server_audio.input_devices.is_empty() {
                    state.server_audio.input_devices = app.portaudio_audio.input_devices.clone();
                }
                if state.server_audio.output_devices.is_empty() {
                    state.server_audio.output_devices = app.portaudio_audio.output_devices.clone();
                }
                if before != after {
                    state.server_audio.input_id = app.portaudio_audio.input_id;
                    state.server_audio.output_id = app.portaudio_audio.output_id;
                    state.server_audio.monitor_id = app.portaudio_audio.monitor_id;
                    state.server_audio.input_name = app.portaudio_audio.input_name.clone();
                    state.server_audio.output_name = app.portaudio_audio.output_name.clone();
                    state.server_audio.monitor_name = app.portaudio_audio.monitor_name.clone();
                    app.save_settings_at = Some(Instant::now() + Duration::from_millis(300));
                }
            }
        } else {
            app.refresh_devices();
            let input_names: Vec<_> = app.input.iter().map(|(name, _)| name.clone()).collect();
            let output_names: Vec<_> = app.output.iter().map(|(name, _)| name.clone()).collect();
            app.input_index = audio::resolve_named_index(
                &input_names,
                audio.input_name.as_deref(),
                audio.input_id,
            );
            app.output_index = audio::resolve_named_index(
                &output_names,
                audio.output_name.as_deref(),
                audio.output_id,
            );
            app.monitor_index = audio::resolve_named_index(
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
            if resolved_id(app.input_index) != audio.input_id
                || resolved_id(app.output_index) != audio.output_id
                || resolved_id(app.monitor_index) != audio.monitor_id
                || resolved_name(&app.input, app.input_index) != audio.input_name.as_deref()
                || resolved_name(&app.output, app.output_index) != audio.output_name.as_deref()
                || resolved_name(&app.output, app.monitor_index) != audio.monitor_name.as_deref()
            {
                app.audio_preferences_dirty = true;
            }
        }
        app
    }

    fn refresh_devices(&mut self) {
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

    fn apply_fields(&mut self, state: &mut crate::engine::Engine, pull_non_dirty: bool) -> bool {
        let mut persist = false;
        if self.controls_dirty {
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
                state.server_audio = self.portaudio_audio.clone();
                state.server_audio.enabled = enabled;
                self.portaudio_dirty = false;
                persist = true;
            } else if pull_non_dirty {
                self.portaudio_audio = state.server_audio.clone();
            }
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
            self.library_slot = state.selected_slot;
        }
        let current_config_key = (
            state.pitch_detector.clone(),
            state.use_onnx,
            state.force_fp32,
        );
        if current_config_key != self.engine_config_key && self.loading.is_none() {
            self.sync_config_from_engine(&state);
        }

        if let Some(active) = self.library.active {
            if self.edit_loaded != Some((active, self.edit_field))
                && let Some(slot) = state.slots.get(&active)
            {
                let value = &slot.info[self.edit_field];
                self.edit_value = value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned);
                self.edit_loaded = Some((active, self.edit_field));
            }
        } else {
            self.edit_loaded = None;
        }

        if let Some(id) = self.merge_slot
            && !self
                .library
                .slots
                .iter()
                .any(|(slot_id, _, is_onnx)| *slot_id == id && !*is_onnx)
        {
            self.merge_slot = None;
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

    fn file_picker(
        ui: &mut egui::Ui,
        title: &str,
        path: &mut PathBuf,
        filter_name: &str,
        formats: &[&str],
    ) -> bool {
        let mut picked = false;
        ui.label(title);
        if ui.button("Browse...").clicked()
            && let Some(file) = rfd::FileDialog::new()
                .add_filter(filter_name, formats)
                .pick_file()
        {
            *path = file;
            picked = true;
        }
        if path.as_os_str().is_empty() {
            ui.label(RichText::new("Select a file").weak());
        } else {
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Select a file");
            ui.label(RichText::new(name).weak())
                .on_hover_text(path.display().to_string());
            if !path.is_file() {
                ui.colored_label(AMBER, "(missing)");
            }
        }
        picked
    }

    fn model_picker(ui: &mut egui::Ui, title: &str, path: &mut PathBuf, formats: &[&str]) {
        ui.horizontal(|ui| {
            Self::file_picker(ui, title, path, "Model", formats);
        });
    }

    fn sync_config_from_engine(&mut self, state: &crate::engine::Engine) {
        self.pitch_detector = state.pitch_detector.clone();
        self.use_onnx = state.use_onnx;
        self.force_fp32 = state.force_fp32;
        self.engine_config_key = (
            state.pitch_detector.clone(),
            state.use_onnx,
            state.force_fp32,
        );
    }

    fn load(&mut self) {
        let mut paths = self.paths.clone();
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
            state.save_settings()?;
            Ok(())
        });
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
                    self.backend = state.backend;
                } else {
                    self.loaded.clear();
                    if let Some(detector) = state.pitch_detector.as_deref()
                        && let Ok(preview) = self.paths.configured(Some(detector), state.force_fp32)
                    {
                        self.paths.pitch = preview.pitch;
                    }
                }
                self.library_slot = state.selected_slot;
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
                self.error = Some(format!("{error:#}"));
                self.status = None;
                self.loading = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                let state = engine.lock().unwrap();
                self.sync_config_from_engine(&state);
                self.error = Some("Model operation stopped unexpectedly.".into());
                self.status = None;
                self.loading = None;
            }
        }
    }

    fn model_library(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            slot_picker(
                ui,
                "Model slot",
                &self.library.slots,
                true,
                &mut self.library_slot,
            );
            if ui
                .add_enabled(self.library_slot.is_some(), egui::Button::new("Select"))
                .clicked()
                && let Some(slot) = self.library_slot
            {
                let backend = self.backend;
                self.model_task("Selecting model...", "Model selected", move |engine| {
                    crate::management::select_model_with_backend(
                        engine,
                        i64::from(slot),
                        Some(backend),
                        true,
                    )
                });
            }
            if ui
                .add_enabled(self.library.voice.is_some(), egui::Button::new("Unload"))
                .clicked()
            {
                self.model_task("Unloading model...", "Model unloaded", |engine| {
                    crate::management::select_model(engine, -1, true)
                });
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut self.target_slot)
                    .range(0..=crate::slots::SLOT_COUNT - 1)
                    .prefix("Install slot "),
            );
            let label = if self
                .library
                .slots
                .iter()
                .any(|(id, _, _)| *id == self.target_slot)
            {
                "Replace slot with selected files"
            } else {
                "Install selected files"
            };
            if ui
                .add_enabled(
                    !self.paths.voice.as_os_str().is_empty(),
                    egui::Button::new(label),
                )
                .clicked()
            {
                let mut paths = self.paths.clone();
                paths.pitch = paths.pitch.filter(|p| !p.as_os_str().is_empty());
                let target = self.target_slot;
                let backend = self.backend;
                let pitch_detector = self.pitch_detector.clone();
                self.model_task("Installing model...", "Model installed", move |engine| {
                    if pitch_detector.is_none() {
                        engine.lock().unwrap().pitch_detector = None;
                    }
                    crate::management::install_local(engine, target, &paths, backend)
                });
            }
        });
        if !self.library.samples.is_empty() {
            ui.horizontal(|ui| {
                let selected = self
                    .sample
                    .as_deref()
                    .and_then(|id| {
                        self.library
                            .samples
                            .iter()
                            .find(|(available, _)| available == id)
                            .map(|(_, name)| name.as_str())
                    })
                    .unwrap_or("Select a sample");
                ComboBox::from_label("Sample catalog")
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        for (id, name) in &self.library.samples {
                            ui.selectable_value(&mut self.sample, Some(id.clone()), name);
                        }
                    });
                ui.checkbox(&mut self.sample_index, "Include index");
                if ui
                    .add_enabled(self.sample.is_some(), egui::Button::new("Install sample"))
                    .clicked()
                    && let Some(id) = self.sample.clone()
                {
                    let (target, use_index, backend) =
                        (self.target_slot, self.sample_index, self.backend);
                    self.model_task(
                        "Downloading and installing sample...",
                        "Sample installed",
                        move |engine| {
                            crate::management::install_sample(
                                engine, target, &id, use_index, backend,
                            )
                        },
                    );
                }
            });
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    self.library.active.is_some(),
                    egui::Button::new("Save conversion defaults"),
                )
                .clicked()
            {
                self.flush_pending(true);
                self.model_task("Saving defaults...", "Slot defaults saved", |engine| {
                    engine.lock().unwrap().save_defaults()
                });
            }
            if let Some(voice) = self
                .library
                .voice
                .as_ref()
                .filter(|path| !crate::slots::is_onnx(path))
                && ui.button("Export ONNX...").clicked()
                && let Some(output) = rfd::FileDialog::new()
                    .add_filter("ONNX", &["onnx"])
                    .set_file_name(
                        voice
                            .with_extension("onnx")
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy(),
                    )
                    .save_file()
            {
                let voice = voice.clone();
                self.model_task("Exporting ONNX...", "ONNX export saved", move |_| {
                    anyhow::ensure!(
                        !crate::slots::is_redirect(&output)?,
                        "Invalid ONNX export path"
                    );
                    crate::slots::atomic_write(&output, &crate::rvc::export(&voice)?)
                });
            }
        });
        if let Some(active) = self.library.active {
            ui.collapsing("Edit slot information", |ui| {
                ComboBox::from_id_salt("slot field")
                    .selected_text(self.edit_field)
                    .show_ui(ui, |ui| {
                        for field in ["name", "description", "credit", "termsOfUseUrl", "speakers"]
                        {
                            ui.selectable_value(&mut self.edit_field, field, field);
                        }
                    });
                if ui.button("Read current value").clicked() {
                    if let Ok(state) = self.engine.try_lock()
                        && let Some(slot) = state.slots.get(&active)
                    {
                        let value = &slot.info[self.edit_field];
                        self.edit_value = value
                            .as_str()
                            .map_or_else(|| value.to_string(), str::to_owned);
                        self.edit_loaded = Some((active, self.edit_field));
                    } else {
                        self.edit_loaded = None;
                        ui.ctx().request_repaint();
                    }
                }
                ui.text_edit_singleline(&mut self.edit_value);
                if ui.button("Save slot information").clicked() {
                    let (field, text) = (self.edit_field, self.edit_value.clone());
                    self.model_task(
                        "Saving slot information...",
                        "Slot information saved",
                        move |engine| {
                            let value = if field == "speakers" {
                                let parsed: serde_json::Value = serde_json::from_str(&text)?;
                                anyhow::ensure!(
                                    parsed.is_object(),
                                    "Speakers must be a JSON object"
                                );
                                parsed
                            } else {
                                serde_json::json!(text)
                            };
                            let mut state = engine.lock().unwrap();
                            let slot = state
                                .slots
                                .get_mut(&active)
                                .ok_or_else(|| anyhow::anyhow!("Slot is empty"))?;
                            slot.update_info([(field, value)])
                        },
                    );
                }
            });
        }
        if let Some(voice) = self
            .library
            .voice
            .clone()
            .filter(|path| !crate::slots::is_onnx(path))
        {
            ui.collapsing("Merge checkpoints", |ui| {
                slot_picker(
                    ui,
                    "Second model",
                    &self.library.slots,
                    false,
                    &mut self.merge_slot,
                );
                ui.add(
                    egui::Slider::new(&mut self.merge_mix, 0.0..=1.0).text("Second model weight"),
                );
                if ui
                    .add_enabled(
                        self.merge_slot.is_some(),
                        egui::Button::new("Save merged checkpoint..."),
                    )
                    .clicked()
                    && let Some(id) = self.merge_slot
                    && let Some(output) = rfd::FileDialog::new()
                        .add_filter("PyTorch checkpoints", &["pth"])
                        .set_file_name("merged.pth")
                        .save_file()
                {
                    let mix = self.merge_mix;
                    self.model_task(
                        "Merging checkpoints...",
                        "Merged checkpoint saved",
                        move |engine| {
                            anyhow::ensure!(
                                !crate::slots::is_redirect(&output)?,
                                "Invalid merged checkpoint path"
                            );
                            let other = engine
                                .lock()
                                .unwrap()
                                .slots
                                .get(&id)
                                .map(|slot| slot.paths.voice.clone())
                                .ok_or_else(|| anyhow::anyhow!("Second slot is empty"))?;
                            let merged = crate::checkpoint::Checkpoint::merge(&[
                                (voice, 1.0 - mix),
                                (other, mix),
                            ])?;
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
    }

    fn start(&mut self) -> anyhow::Result<()> {
        self.flush_pending(true);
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

    fn audio_devices(&mut self, ui: &mut egui::Ui) {
        #[cfg(windows)]
        if crate::portaudio::configured() {
            self.portaudio_devices(ui);
            return;
        }
        let old = (
            self.input_index,
            self.output_index,
            self.monitor_index,
            self.input_gain,
            self.gain,
            self.monitor_gain,
        );
        ui.add_enabled_ui(self.live.is_none() && !self.server_local, |ui| {
            device_picker(
                ui,
                "Microphone",
                "System default",
                &self.input,
                &mut self.input_index,
            );
            device_picker(
                ui,
                "Output",
                "System default",
                &self.output,
                &mut self.output_index,
            );
            device_picker(ui, "Monitor", "Off", &self.output, &mut self.monitor_index);
            if ui.button("Refresh devices").clicked() {
                self.refresh_devices();
            }
        });
        ui.add(egui::Slider::new(&mut self.input_gain, 0.0..=2.0).text("Input gain"));
        ui.add(egui::Slider::new(&mut self.gain, 0.0..=2.0).text("Output gain"));
        if self.monitor_index.is_some() {
            ui.add(egui::Slider::new(&mut self.monitor_gain, 0.0..=2.0).text("Monitor gain"));
        }
        let new = (
            self.input_index,
            self.output_index,
            self.monitor_index,
            self.input_gain,
            self.gain,
            self.monitor_gain,
        );
        self.audio_preferences_dirty |= old != new;
    }

    #[cfg(windows)]
    fn portaudio_devices(&mut self, ui: &mut egui::Ui) {
        let settings = &mut self.portaudio_audio;
        let mut changed = false;
        ui.add_enabled_ui(self.live.is_none() && !self.server_local, |ui| {
            if native_device_picker(
                ui,
                "Microphone",
                "System default",
                &settings.input_devices,
                &mut settings.input_id,
            ) {
                settings.input_name =
                    native_device_name(&settings.input_devices, settings.input_id);
                changed = true;
            }
            if native_device_picker(
                ui,
                "Output",
                "System default",
                &settings.output_devices,
                &mut settings.output_id,
            ) {
                settings.output_name =
                    native_device_name(&settings.output_devices, settings.output_id);
                changed = true;
            }
            if native_device_picker(
                ui,
                "Monitor",
                "Off",
                &settings.output_devices,
                &mut settings.monitor_id,
            ) {
                settings.monitor_name =
                    native_device_name(&settings.output_devices, settings.monitor_id);
                changed = true;
            }
            if ui.button("Refresh devices").clicked() {
                settings.input_devices = audio::list_devices(true);
                settings.output_devices = audio::list_devices(false);
                resolve_portaudio_devices(settings);
                changed = true;
            }
            ui.collapsing("Audio driver settings", |ui| {
                let old_rate = settings.rate;
                if ui
                    .add(
                        egui::DragValue::new(&mut settings.rate)
                            .range(8_000..=192_000)
                            .suffix(" Hz"),
                    )
                    .changed()
                {
                    settings.input_rate = settings.rate;
                    settings.output_rate = settings.rate;
                    if settings.monitor_rate == old_rate {
                        settings.monitor_rate = settings.rate;
                    }
                    changed = true;
                }
                changed |= ui
                    .checkbox(&mut settings.exclusive, "WASAPI exclusive mode")
                    .changed();
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut settings.asio_input)
                            .range(-1..=255)
                            .prefix("ASIO input channel ")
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
                            .prefix("ASIO output channel ")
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
        changed |= ui
            .add(egui::Slider::new(&mut settings.input_gain, 0.0..=2.0).text("Input gain"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut settings.output_gain, 0.0..=2.0).text("Output gain"))
            .changed();
        if settings.monitor_id >= 0 {
            changed |= ui
                .add(egui::Slider::new(&mut settings.monitor_gain, 0.0..=2.0).text("Monitor gain"))
                .changed();
        }
        self.portaudio_dirty |= changed;
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, context: &egui::Context, _: &mut eframe::Frame) {
        self.poll_loading();
        if let Some(live) = &self.live {
            let error = live.take_error();
            if let Some(error) = error {
                self.error = Some(error);
                self.live = None;
            }
        }
        self.sync_engine(context);

        egui::CentralPanel::default().show(context, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(14.0);
                ui.label(RichText::new("Voice Changer").size(32.0).strong());
                ui.add_space(14.0);
                let model_idle =
                    self.loading.is_none() && self.live.is_none() && !self.server_local;
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.heading("Model");
                    ui.add_enabled_ui(model_idle, |ui| {
                        Self::model_picker(
                            ui,
                            "RVC voice",
                            &mut self.paths.voice,
                            &["pth", "safetensors", "onnx"],
                        );
                        Self::model_picker(ui, "ContentVec", &mut self.paths.contentvec, &["onnx"]);
                        ui.horizontal(|ui| {
                            let mut pitch = self.paths.pitch.clone().unwrap_or_default();
                            if Self::file_picker(
                                ui,
                                "Pitch model",
                                &mut pitch,
                                "Model",
                                &["onnx", "pt", "pth", "safetensors"],
                            ) {
                                self.paths.pitch = Some(pitch);
                                self.pitch_detector = None;
                            }
                            if self
                                .paths
                                .pitch
                                .as_ref()
                                .is_some_and(|p| !p.as_os_str().is_empty())
                                && ui.button("Clear").clicked()
                            {
                                self.paths.pitch = None;
                                self.pitch_detector = None;
                            }
                        });
                        ui.horizontal(|ui| {
                            let mut index = self.paths.index.clone().unwrap_or_default();
                            if Self::file_picker(
                                ui,
                                "FAISS index",
                                &mut index,
                                "FAISS index",
                                &["index"],
                            ) {
                                self.paths.index = Some(index);
                            }
                            if self
                                .paths
                                .index
                                .as_ref()
                                .is_some_and(|p| !p.as_os_str().is_empty())
                                && ui.button("Clear").clicked()
                            {
                                self.paths.index = None;
                            }
                        });
                        ui.horizontal(|ui| {
                            ComboBox::from_label("Inference backend")
                                .selected_text(self.backend.name())
                                .show_ui(ui, |ui| {
                                    let backends = [
                                        Some(Backend::Cpu),
                                        Some(Backend::Cuda(0)),
                                        cfg!(windows).then_some(Backend::DirectMl(0)),
                                        cfg!(target_os = "linux").then_some(Backend::Rocm(0)),
                                        cfg!(target_os = "macos").then_some(Backend::CoreMl),
                                    ];
                                    for backend in backends.into_iter().flatten() {
                                        ui.selectable_value(
                                            &mut self.backend,
                                            backend,
                                            backend.name(),
                                        );
                                    }
                                });
                            if ui
                                .add_enabled(
                                    !self.paths.voice.as_os_str().is_empty(),
                                    egui::Button::new("Load model"),
                                )
                                .clicked()
                            {
                                self.load();
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            const PITCH_DETECTORS: &[(Option<&str>, &str)] = &[
                                (None, "Custom file"),
                                (Some("rmvpe_onnx"), "RMVPE (ONNX)"),
                                (Some("rmvpe"), "RMVPE (PyTorch)"),
                                (Some("fcpe_onnx"), "FCPE (ONNX)"),
                                (Some("fcpe"), "FCPE (PyTorch)"),
                                (Some("crepe_tiny_onnx"), "CREPE Tiny (ONNX)"),
                                (Some("crepe_tiny"), "CREPE Tiny (PyTorch)"),
                                (Some("crepe_full_onnx"), "CREPE Full (ONNX)"),
                                (Some("crepe_full"), "CREPE Full (PyTorch)"),
                            ];
                            let selected_label = PITCH_DETECTORS
                                .iter()
                                .find(|(value, _)| *value == self.pitch_detector.as_deref())
                                .map_or_else(
                                    || self.pitch_detector.as_deref().unwrap_or("Custom file"),
                                    |(_, label)| *label,
                                );
                            let previous_pitch = self.pitch_detector.clone();
                            ComboBox::from_label("Pitch detector")
                                .selected_text(selected_label)
                                .show_ui(ui, |ui| {
                                    for &(value, label) in PITCH_DETECTORS {
                                        let next = value.map(str::to_owned);
                                        ui.selectable_value(&mut self.pitch_detector, next, label);
                                    }
                                });
                            if self.pitch_detector != previous_pitch {
                                let next = self.pitch_detector.clone();
                                self.model_task(
                                    "Updating pitch detector...",
                                    "Pitch detector updated",
                                    move |engine| {
                                        crate::management::update_inference(
                                            engine,
                                            crate::management::InferenceSetting::PitchDetector(
                                                next,
                                            ),
                                        )
                                    },
                                );
                            }
                            if ui
                                .checkbox(&mut self.use_onnx, "Use exported ONNX")
                                .on_hover_text(
                                    "Export and use cached ONNX files for stored model slots",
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
                            if ui
                                .checkbox(&mut self.force_fp32, "Force FP32")
                                .on_hover_text(
                                    "Use FP32 ONNX models instead of .fp16.onnx variants",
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
                    });
                    ui.add_enabled_ui(model_idle, |ui| {
                        ui.collapsing("Model library", |ui| self.model_library(ui));
                    });
                    if let Some((_, busy, _)) = &self.loading {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(*busy);
                        });
                    } else {
                        if !self.loaded.is_empty() {
                            ui.label(format!("Loaded {}", self.loaded));
                        }
                        if let Some(status) = &self.status {
                            ui.label(RichText::new(status).weak());
                        }
                    }
                });
                ui.add_space(12.0);
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.heading("Audio");
                    self.audio_devices(ui);
                    let old_controls = (self.controls, self.chunk_size);
                    let old_pass_through = self.pass_through;
                    let old_recording = self.recording;
                    let controls = &mut self.controls;
                    ui.add(
                        egui::Slider::new(&mut controls.transpose, -24..=24)
                            .text("Pitch shift")
                            .suffix(" st"),
                    );
                    ui.add(
                        egui::Slider::new(&mut controls.formant, -12.0..=12.0)
                            .text("Formant shift")
                            .suffix(" st"),
                    );
                    ui.add(
                        egui::Slider::new(&mut controls.index_ratio, 0.0..=1.0).text("Index mix"),
                    );
                    ui.add(
                        egui::Slider::new(&mut controls.protect, 0.0..=0.5)
                            .text("Unvoiced protection"),
                    );
                    ui.add(
                        egui::Slider::new(&mut controls.silence_db, -120.0..=0.0)
                            .text("Silence threshold")
                            .suffix(" dB"),
                    );
                    ui.add_enabled_ui(self.live.is_none() && !self.server_local, |ui| {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Slider::new(&mut self.chunk_size, 1..=768)
                                    .text("Chunk size")
                                    .suffix(" × 128 frames"),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "(~{:.0} ms)",
                                    self.chunk_size as f32 * 128.0 / 48.0
                                ))
                                .weak(),
                            );
                        });
                        ui.checkbox(&mut self.pass_through, "Pass-through");
                        ui.collapsing("Advanced", |ui| {
                            ui.add(
                                egui::DragValue::new(&mut controls.speaker)
                                    .range(0..=65_535)
                                    .prefix("Speaker ID "),
                            );
                            ui.add(
                                egui::Slider::new(&mut controls.overlap_seconds, 0.0..=0.25)
                                    .text("Crossfade")
                                    .suffix(" s"),
                            );
                            ui.add(
                                egui::Slider::new(&mut controls.context_seconds, 0.0..=3.0)
                                    .text("Context")
                                    .suffix(" s"),
                            );
                        });
                    });
                    ui.checkbox(&mut self.recording, "Record input and output");
                    if (self.controls, self.chunk_size) != old_controls {
                        self.controls_dirty = true;
                    }
                    if self.pass_through != old_pass_through {
                        self.pass_through_dirty = true;
                    }
                    if self.recording != old_recording {
                        self.recording_dirty = true;
                    }
                    ui.add_space(8.0);
                    if let Some(live) = &self.live {
                        let meter = live.meter.lock().unwrap();
                        let level = meter.volume.max(0.0).sqrt().clamp(0.0, 1.0);
                        ui.add(egui::ProgressBar::new(level).text("Input level"));
                        let timing = format!(
                            "{:.0} ms processing / {:.0} ms audio",
                            meter.processing_seconds * 1000.0,
                            meter.block_seconds * 1000.0
                        );
                        if meter.processing_seconds > meter.block_seconds {
                            ui.colored_label(AMBER, timing);
                        } else {
                            ui.label(timing);
                        }
                        drop(meter);
                        if ui.button("Stop").clicked() {
                            self.live = None;
                            self.server_local = false;
                        }
                    } else {
                        let can_start = self.loading.is_none()
                            && !self.server_local
                            && (self.model_ready || self.pass_through);
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(can_start, egui::Button::new("Start"))
                                .clicked()
                            {
                                self.error = self.start().err().map(|error| format!("{error:#}"));
                            }
                            if self.server_local {
                                ui.label(
                                    RichText::new("Server audio is active via Client API").weak(),
                                );
                            } else if !(self.model_ready || self.pass_through) {
                                ui.label(
                                    RichText::new("Load a model or enable Pass-through to start")
                                        .weak(),
                                );
                            }
                        });
                    }
                });
                let mut dismiss_error = false;
                if let Some(error) = &self.error {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(Color32::LIGHT_RED, error);
                        if ui.small_button("Dismiss").clicked() {
                            dismiss_error = true;
                        }
                    });
                }
                if dismiss_error {
                    self.error = None;
                }
                ui.add_space(12.0);
                let server_error = self.server_error.lock().unwrap();
                if let Some(error) = server_error.as_ref() {
                    ui.colored_label(
                        Color32::LIGHT_RED,
                        format!("Client API failed to start. {error}"),
                    );
                } else {
                    ui.label(RichText::new(format!("Client API  http://{}", self.address)).weak());
                }
            });
        });

        let any_dirty = self.controls_dirty
            || self.pass_through_dirty
            || self.recording_dirty
            || self.audio_preferences_dirty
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
    label: &str,
    default: &str,
    devices: &DeviceList,
    index: &mut Option<usize>,
) {
    let name = index
        .and_then(|index| devices.get(index))
        .map_or(default, |(name, _)| name.as_str());
    ComboBox::from_label(label)
        .selected_text(name)
        .show_ui(ui, |ui| {
            ui.selectable_value(index, None, default);
            for (value, (name, _)) in devices.iter().enumerate() {
                ui.selectable_value(index, Some(value), name);
            }
        });
}

fn slot_picker(
    ui: &mut egui::Ui,
    label: &str,
    slots: &[(u32, String, bool)],
    include_onnx: bool,
    selection: &mut Option<u32>,
) {
    let name = selection
        .and_then(|id| {
            slots
                .iter()
                .find(|(index, _, is_onnx)| *index == id && (include_onnx || !*is_onnx))
        })
        .map_or_else(
            || String::from("Select a slot"),
            |(id, name, _)| format!("{id}  {name}"),
        );
    ComboBox::from_label(label)
        .selected_text(name)
        .show_ui(ui, |ui| {
            for (id, name, is_onnx) in slots {
                if include_onnx || !*is_onnx {
                    ui.selectable_value(selection, Some(*id), format!("{id}  {name}"));
                }
            }
        });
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
    label: &str,
    fallback: &str,
    devices: &[serde_json::Value],
    id: &mut i32,
) -> bool {
    let before = *id;
    let name = native_device_name(devices, *id).unwrap_or_else(|| fallback.to_owned());
    ComboBox::from_label(label)
        .selected_text(name)
        .show_ui(ui, |ui| {
            ui.selectable_value(id, -1, fallback);
            for device in devices {
                if let Some(index) = device["index"].as_i64()
                    && let Some(label) = audio::device_label(device)
                {
                    ui.selectable_value(id, index as i32, label);
                }
            }
        });
    before != *id
}
