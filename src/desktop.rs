use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, TryRecvError},
    },
    time::Duration,
};

use eframe::egui::{self, Color32, ComboBox, RichText};

use crate::{
    audio::{self, LiveAudio},
    engine::{ModelPaths, SharedEngine},
    model::{Backend, ConversionSettings},
};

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

struct Desktop {
    engine: SharedEngine,
    address: SocketAddr,
    server_error: Arc<Mutex<Option<String>>>,
    live: Option<LiveAudio>,
    loading: Option<Receiver<ModelLoad>>,
    loaded: String,
    error: Option<String>,
    input: DeviceList,
    output: DeviceList,
    input_index: Option<usize>,
    output_index: Option<usize>,
    monitor_index: Option<usize>,
    audio_preferences_dirty: bool,
    backend: Backend,
    paths: ModelPaths,
    gain: f32,
    monitor_gain: f32,
    input_gain: f32,
    controls: ConversionSettings,
    chunk_size: u32,
    pass_through: bool,
    target_slot: u32,
    library_slot: Option<u32>,
    sample: Option<String>,
    sample_index: bool,
    merge_slot: Option<u32>,
    merge_mix: f32,
    edit_field: &'static str,
    edit_value: String,
    status: Option<String>,
}

impl Desktop {
    fn new(
        engine: SharedEngine,
        address: SocketAddr,
        server_error: Arc<Mutex<Option<String>>>,
    ) -> Self {
        let (paths, backend, controls, chunk_size, pass_through, audio) = {
            let state = engine.lock().unwrap();
            (
                state.paths.clone().unwrap_or_default(),
                state.backend,
                state.settings,
                state.chunk_size,
                state.pass_through,
                state.server_audio.clone(),
            )
        };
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
            backend,
            paths,
            gain: audio.output_gain,
            monitor_gain: audio.monitor_gain,
            input_gain: audio.input_gain,
            controls,
            chunk_size,
            pass_through,
            target_slot: 0,
            library_slot: None,
            sample: None,
            sample_index: false,
            merge_slot: None,
            merge_mix: 0.5,
            edit_field: "name",
            edit_value: String::new(),
            status: None,
        };
        app.refresh_devices();
        app.input_index = usize::try_from(audio.input_id)
            .ok()
            .filter(|&id| id < app.input.len());
        app.output_index = usize::try_from(audio.output_id)
            .ok()
            .filter(|&id| id < app.output.len());
        app.monitor_index = usize::try_from(audio.monitor_id)
            .ok()
            .filter(|&id| id < app.output.len());
        app
    }

    fn refresh_devices(&mut self) {
        match (audio::devices(true), audio::devices(false)) {
            (Ok(input), Ok(output)) => {
                self.input = input;
                self.output = output;
                self.input_index = None;
                self.output_index = None;
                self.monitor_index = None;
            }
            (Err(error), _) | (_, Err(error)) => self.error = Some(error.to_string()),
        }
    }

    fn model_picker(ui: &mut egui::Ui, title: &str, path: &mut PathBuf, formats: &[&str]) {
        ui.horizontal(|ui| {
            ui.label(title);
            if ui.button("Browse...").clicked()
                && let Some(file) = rfd::FileDialog::new()
                    .add_filter("Model", formats)
                    .pick_file()
            {
                *path = file;
            }
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("Select a file");
            ui.label(RichText::new(name).weak())
                .on_hover_text(path.display().to_string());
        });
    }

    fn load(&mut self) {
        let paths = self.paths.clone();
        let backend = self.backend;
        self.model_task("Model loaded", move |engine| {
            let force_fp32 = engine.lock().unwrap().force_fp32;
            let model = paths.configured(None, force_fp32)?.open(backend)?;
            engine
                .lock()
                .unwrap()
                .change_model(paths, backend, model, None);
            Ok(())
        });
    }

    fn model_task(
        &mut self,
        status: &'static str,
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
                self.loading = Some(receiver);
                self.status = Some(status.into());
            }
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn poll_loading(&mut self) {
        let Some(receiver) = &self.loading else {
            return;
        };
        match receiver.try_recv() {
            Ok(Ok(())) => {
                let state = self.engine.lock().unwrap();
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
                self.loading = None;
            }
            Ok(Err(error)) => {
                self.error = Some(format!("{error:#}"));
                self.status = None;
                self.loading = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.error = Some("Model operation stopped unexpectedly.".into());
                self.status = None;
                self.loading = None;
            }
        }
    }

    fn model_library(&mut self, ui: &mut egui::Ui) {
        let (slots, active, samples, voice) = match self.engine.try_lock() {
            Ok(state) => (
                state
                    .slots
                    .iter()
                    .map(|(&id, slot)| {
                        (
                            id,
                            slot.info["name"].as_str().unwrap_or_default().to_owned(),
                        )
                    })
                    .collect::<Vec<_>>(),
                state.selected_slot,
                state
                    .sample_models
                    .iter()
                    .filter_map(|sample| {
                        Some((
                            sample["id"].as_str()?.to_owned(),
                            sample["name"].as_str()?.to_owned(),
                        ))
                    })
                    .collect::<Vec<_>>(),
                state
                    .selected_slot
                    .and_then(|id| state.slots.get(&id).map(|slot| slot.paths.voice.clone()))
                    .or_else(|| state.paths.as_ref().map(|paths| paths.voice.clone())),
            ),
            Err(_) => return,
        };
        ui.horizontal(|ui| {
            slot_picker(ui, "Model slot", &slots, &mut self.library_slot);
            if ui
                .add_enabled(self.library_slot.is_some(), egui::Button::new("Select"))
                .clicked()
                && let Some(slot) = self.library_slot
            {
                self.model_task("Model selected", move |engine| {
                    crate::management::select_model(engine, i64::from(slot), true)
                });
            }
            if ui
                .add_enabled(voice.is_some(), egui::Button::new("Unload"))
                .clicked()
            {
                self.model_task("Model unloaded", |engine| {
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
            let label = if slots.iter().any(|(id, _)| *id == self.target_slot) {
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
                let paths = self.paths.clone();
                let target = self.target_slot;
                let backend = self.backend;
                self.model_task("Model installed", move |engine| {
                    crate::management::install_local(engine, target, &paths, backend)
                });
            }
        });
        if !samples.is_empty() {
            ui.horizontal(|ui| {
                let selected = self
                    .sample
                    .as_deref()
                    .and_then(|id| {
                        samples
                            .iter()
                            .find(|(available, _)| available == id)
                            .map(|(_, name)| name.as_str())
                    })
                    .unwrap_or("Select a sample");
                ComboBox::from_label("Sample catalog")
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        for (id, name) in &samples {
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
                    self.model_task("Sample installed", move |engine| {
                        crate::management::install_sample(engine, target, &id, use_index, backend)
                    });
                }
            });
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    active.is_some(),
                    egui::Button::new("Save conversion defaults"),
                )
                .clicked()
            {
                self.model_task("Slot defaults saved", |engine| {
                    engine.lock().unwrap().save_defaults()
                });
            }
            if let Some(voice) = voice.as_ref().filter(|path| !crate::slots::is_onnx(path))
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
                self.model_task("ONNX export saved", move |_| {
                    crate::checkpoint::write_new(&output, &crate::rvc::export(&voice)?)
                });
            }
        });
        if let Some(active) = active {
            ui.collapsing("Edit slot information", |ui| {
                ComboBox::from_id_salt("slot field")
                    .selected_text(self.edit_field)
                    .show_ui(ui, |ui| {
                        for field in ["name", "description", "credit", "termsOfUseUrl", "speakers"]
                        {
                            ui.selectable_value(&mut self.edit_field, field, field);
                        }
                    });
                if ui.button("Read current value").clicked()
                    && let Ok(state) = self.engine.try_lock()
                    && let Some(slot) = state.slots.get(&active)
                {
                    let value = &slot.info[self.edit_field];
                    self.edit_value = value
                        .as_str()
                        .map_or_else(|| value.to_string(), str::to_owned);
                }
                ui.text_edit_singleline(&mut self.edit_value);
                if ui.button("Save slot information").clicked() {
                    let (field, text) = (self.edit_field, self.edit_value.clone());
                    self.model_task("Slot information saved", move |engine| {
                        let value = if field == "speakers" {
                            serde_json::from_str(&text)?
                        } else {
                            serde_json::json!(text)
                        };
                        let mut state = engine.lock().unwrap();
                        let slot = state
                            .slots
                            .get_mut(&active)
                            .ok_or_else(|| anyhow::anyhow!("Slot is empty"))?;
                        slot.update_info([(field, value)])
                    });
                }
            });
        }
        if let Some(voice) = voice.filter(|path| !crate::slots::is_onnx(path)) {
            ui.collapsing("Merge checkpoints", |ui| {
                slot_picker(ui, "Second model", &slots, &mut self.merge_slot);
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
                    self.model_task("Merged checkpoint saved", move |engine| {
                        let other = engine
                            .lock()
                            .unwrap()
                            .slots
                            .get(&id)
                            .map(|slot| slot.paths.voice.clone())
                            .ok_or_else(|| anyhow::anyhow!("Second slot is empty"))?;
                        crate::checkpoint::Checkpoint::merge(&[(voice, 1.0 - mix), (other, mix)])?
                            .save_pytorch(&output)
                    });
                }
            });
        }
    }

    fn start(&mut self) -> anyhow::Result<()> {
        #[cfg(windows)]
        if crate::portaudio::configured() {
            let settings = self.engine.lock().unwrap().server_audio.clone();
            self.live = Some(LiveAudio::start_portaudio(self.engine.clone(), settings)?);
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
                use_live_gains: false,
            },
        )?);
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
        ui.add(egui::Slider::new(&mut self.input_gain, 0.0..=2.0).text("Input gain"));
        ui.add(egui::Slider::new(&mut self.gain, 0.0..=2.0).text("Output gain"));
        if self.monitor_index.is_some() {
            ui.add(egui::Slider::new(&mut self.monitor_gain, 0.0..=2.0).text("Monitor gain"));
        }
        if ui.button("Refresh devices").clicked() {
            self.refresh_devices();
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
        if self.audio_preferences_dirty
            && let Ok(mut state) = self.engine.try_lock()
        {
            let id = |index: Option<usize>| index.map_or(-1, |id| id as i32);
            state.server_audio.input_id = id(self.input_index);
            state.server_audio.output_id = id(self.output_index);
            state.server_audio.monitor_id = id(self.monitor_index);
            state.server_audio.input_gain = self.input_gain;
            state.server_audio.output_gain = self.gain;
            state.server_audio.monitor_gain = self.monitor_gain;
            if let Err(error) = state.save_settings() {
                self.error = Some(format!("{error:#}"));
            }
            self.audio_preferences_dirty = false;
        }
        if self.audio_preferences_dirty {
            ui.ctx().request_repaint_after(Duration::from_millis(60));
        }
    }

    #[cfg(windows)]
    fn portaudio_devices(&mut self, ui: &mut egui::Ui) {
        let Ok(mut state) = self.engine.try_lock() else {
            return;
        };
        let settings = &mut state.server_audio;
        let mut changed = native_device_picker(
            ui,
            "Microphone",
            "System default",
            &settings.input_devices,
            &mut settings.input_id,
        );
        changed |= native_device_picker(
            ui,
            "Output",
            "System default",
            &settings.output_devices,
            &mut settings.output_id,
        );
        changed |= native_device_picker(
            ui,
            "Monitor",
            "Off",
            &settings.output_devices,
            &mut settings.monitor_id,
        );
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
        ui.collapsing("Audio driver settings", |ui| {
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
                changed = true;
            }
            changed |= ui
                .checkbox(&mut settings.exclusive, "WASAPI exclusive mode")
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(&mut settings.asio_input)
                        .range(-1..=255)
                        .prefix("ASIO input channel "),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(&mut settings.asio_output)
                        .range(-1..=255)
                        .prefix("ASIO output channel "),
                )
                .changed();
        });
        if changed && let Err(error) = state.save_settings() {
            self.error = Some(format!("{error:#}"));
        }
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
        if self.loading.is_some() {
            context.request_repaint_after(Duration::from_millis(60));
        } else if self.live.is_some() {
            context.request_repaint_after(Duration::from_millis(100));
        }

        egui::CentralPanel::default().show(context, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(14.0);
                ui.label(RichText::new("Voice Changer").size(32.0).strong());
                ui.add_space(14.0);
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.heading("Model");
                    ui.add_enabled_ui(self.loading.is_none() && self.live.is_none(), |ui| {
                        Self::model_picker(
                            ui,
                            "RVC voice",
                            &mut self.paths.voice,
                            &["pth", "safetensors", "onnx"],
                        );
                        Self::model_picker(ui, "ContentVec", &mut self.paths.contentvec, &["onnx"]);
                        Self::model_picker(
                            ui,
                            "Pitch model",
                            self.paths.pitch.get_or_insert_with(PathBuf::new),
                            &["onnx", "pt", "pth", "safetensors"],
                        );
                        ui.horizontal(|ui| {
                            ui.label("FAISS index");
                            if ui.button("Browse...").clicked()
                                && let Some(file) = rfd::FileDialog::new()
                                    .add_filter("FAISS index", &["index"])
                                    .pick_file()
                            {
                                self.paths.index = Some(file);
                            }
                            if let Some(path) = &self.paths.index {
                                ui.label(
                                    RichText::new(
                                        path.file_name().unwrap_or_default().to_string_lossy(),
                                    )
                                    .weak(),
                                )
                                .on_hover_text(path.display().to_string());
                                if ui.button("Clear").clicked() {
                                    self.paths.index = None;
                                }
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
                    });
                    ui.add_enabled_ui(self.loading.is_none() && self.live.is_none(), |ui| {
                        ui.collapsing("Model library", |ui| self.model_library(ui));
                    });
                    if self.loading.is_some() {
                        ui.spinner();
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
                    ui.add_enabled_ui(self.live.is_none(), |ui| {
                        self.audio_devices(ui);
                    });
                    let mut engine = self.engine.try_lock().ok();
                    if let Some(engine) = &engine {
                        self.controls = engine.settings;
                        self.chunk_size = engine.chunk_size;
                        self.pass_through = engine.pass_through;
                    }
                    ui.add_enabled_ui(engine.is_some(), |ui| {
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
                            egui::Slider::new(&mut controls.index_ratio, 0.0..=1.0)
                                .text("Index mix"),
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
                        ui.add_enabled_ui(self.live.is_none(), |ui| {
                            ui.add(
                                egui::Slider::new(&mut self.chunk_size, 1..=768)
                                    .step_by(8.0)
                                    .text("Chunk size")
                                    .suffix(" × 128 frames"),
                            );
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
                    });
                    if let Some(state) = &mut engine {
                        let changed =
                            state.settings != self.controls || state.chunk_size != self.chunk_size;
                        state.settings = self.controls;
                        state.chunk_size = self.chunk_size;
                        if self.pass_through != state.pass_through {
                            let value = if self.pass_through { "true" } else { "false" };
                            let _ = state.update("passThrough", value);
                        }
                        let mut recording = state.recording();
                        if ui
                            .checkbox(&mut recording, "Record input and output")
                            .changed()
                        {
                            self.error = state
                                .set_recording(recording)
                                .err()
                                .map(|error| format!("{error:#}"));
                        }
                        if changed {
                            self.error = state
                                .save_settings()
                                .err()
                                .map(|error| format!("{error:#}"))
                                .or(self.error.take());
                        }
                    }
                    drop(engine);
                    ui.add_space(8.0);
                    if let Some(live) = &self.live {
                        let meter = live.meter.lock().unwrap();
                        ui.add(egui::ProgressBar::new(meter.volume.sqrt()).text("Input level"));
                        ui.label(format!(
                            "{:.0} ms processing / {:.0} ms audio",
                            meter.processing_seconds * 1000.0,
                            meter.block_seconds * 1000.0
                        ));
                        drop(meter);
                        if ui.button("Stop").clicked() {
                            self.live = None;
                        }
                    } else if ui.button("Start").clicked() {
                        self.error = self.start().err().map(|error| format!("{error:#}"));
                    }
                });
                if let Some(error) = &self.error {
                    ui.colored_label(Color32::LIGHT_RED, error);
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
    slots: &[(u32, String)],
    selection: &mut Option<u32>,
) {
    let name = selection
        .and_then(|id| slots.iter().find(|(index, _)| *index == id))
        .map_or_else(
            || String::from("Select a slot"),
            |(id, name)| format!("{id}  {name}"),
        );
    ComboBox::from_label(label)
        .selected_text(name)
        .show_ui(ui, |ui| {
            for (id, name) in slots {
                ui.selectable_value(selection, Some(*id), format!("{id}  {name}"));
            }
        });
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
    let name = devices
        .iter()
        .find(|device| device["index"].as_i64() == Some(i64::from(*id)))
        .and_then(|device| device["name"].as_str())
        .unwrap_or(fallback);
    ComboBox::from_label(label)
        .selected_text(name)
        .show_ui(ui, |ui| {
            ui.selectable_value(id, -1, fallback);
            for device in devices {
                if let Some(index) = device["index"].as_i64() {
                    ui.selectable_value(
                        id,
                        index as i32,
                        format!(
                            "{} ({})",
                            device["name"].as_str().unwrap_or_default(),
                            device["hostAPI"].as_str().unwrap_or_default()
                        ),
                    );
                }
            }
        });
    before != *id
}
