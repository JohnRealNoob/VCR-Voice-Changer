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
    model::{Backend, ConversionSettings, Model},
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
type ModelLoad = (ModelPaths, Backend, anyhow::Result<Model>);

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
    backend: Backend,
    paths: ModelPaths,
    gain: f32,
    controls: ConversionSettings,
    chunk_size: u32,
    pass_through: bool,
}

impl Desktop {
    fn new(
        engine: SharedEngine,
        address: SocketAddr,
        server_error: Arc<Mutex<Option<String>>>,
    ) -> Self {
        let (paths, backend, controls, chunk_size, pass_through) = {
            let state = engine.lock().unwrap();
            (
                state.paths.clone().unwrap_or_default(),
                state.backend,
                state.settings,
                state.chunk_size,
                state.pass_through,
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
            backend,
            paths,
            gain: 1.0,
            controls,
            chunk_size,
            pass_through,
        };
        app.refresh_devices();
        app
    }

    fn refresh_devices(&mut self) {
        match (audio::devices(true), audio::devices(false)) {
            (Ok(input), Ok(output)) => {
                self.input = input;
                self.output = output;
                self.input_index = None;
                self.output_index = None;
            }
            (Err(error), _) | (_, Err(error)) => self.error = Some(error.to_string()),
        }
    }

    fn model_picker(ui: &mut egui::Ui, title: &str, path: &mut PathBuf) {
        ui.horizontal(|ui| {
            ui.label(title);
            if ui.button("Browse…").clicked()
                && let Some(file) = rfd::FileDialog::new()
                    .add_filter("ONNX model", &["onnx"])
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
        let (sender, receiver) = mpsc::channel();
        self.error = None;
        match std::thread::Builder::new()
            .name("model-loading".into())
            .spawn(move || {
                let result = paths.open(backend);
                let _ = sender.send((paths, backend, result));
            }) {
            Ok(_) => self.loading = Some(receiver),
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn poll_loading(&mut self) {
        let Some(receiver) = &self.loading else {
            return;
        };
        match receiver.try_recv() {
            Ok((paths, backend, Ok(model))) => {
                self.loaded = paths
                    .voice
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                self.engine
                    .lock()
                    .unwrap()
                    .change_model(paths, backend, model, None);
                self.loading = None;
            }
            Ok((_, _, Err(error))) => {
                self.error = Some(format!("{error:#}"));
                self.loading = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.error = Some("Model loading stopped unexpectedly.".into());
                self.loading = None;
            }
        }
    }

    fn start(&mut self) -> anyhow::Result<()> {
        let input = selected_device(&self.input, self.input_index, true)
            .ok_or_else(|| anyhow::anyhow!("No microphone is available"))?;
        let output = selected_device(&self.output, self.output_index, false)
            .ok_or_else(|| anyhow::anyhow!("No audio output is available"))?;
        self.live = Some(LiveAudio::start(
            self.engine.clone(),
            &input,
            &output,
            self.gain,
        )?);
        Ok(())
    }
}

impl eframe::App for Desktop {
    fn update(&mut self, context: &egui::Context, _: &mut eframe::Frame) {
        self.poll_loading();
        if let Some(live) = &self.live {
            let error = live.meter.lock().unwrap().error.take();
            if let Some(error) = error {
                self.error = Some(error);
                self.live = None;
            }
        }
        if self.live.is_some() || self.loading.is_some() {
            context.request_repaint_after(Duration::from_millis(60));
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
                        Self::model_picker(ui, "RVC voice", &mut self.paths.voice);
                        Self::model_picker(ui, "ContentVec", &mut self.paths.contentvec);
                        Self::model_picker(
                            ui,
                            "Pitch model",
                            self.paths.pitch.get_or_insert_with(PathBuf::new),
                        );
                        ui.horizontal(|ui| {
                            ui.label("FAISS index");
                            if ui.button("Browse…").clicked()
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
                                    for backend in [Backend::Cpu, Backend::Cuda, Backend::DirectMl]
                                    {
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
                    if self.loading.is_some() {
                        ui.spinner();
                    } else if !self.loaded.is_empty() {
                        ui.label(format!("Loaded {}", self.loaded));
                    }
                });
                ui.add_space(12.0);
                ui.group(|ui| {
                    ui.set_width(ui.available_width());
                    ui.heading("Audio");
                    ui.add_enabled_ui(self.live.is_none(), |ui| {
                        device_picker(ui, "Microphone", &self.input, &mut self.input_index);
                        device_picker(ui, "Output", &self.output, &mut self.output_index);
                        ui.add(egui::Slider::new(&mut self.gain, 0.0..=2.0).text("Output gain"));
                        if ui.button("Refresh devices").clicked() {
                            self.refresh_devices();
                        }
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
                        state.settings = self.controls;
                        state.chunk_size = self.chunk_size;
                        if self.pass_through != state.pass_through {
                            let value = if self.pass_through { "true" } else { "false" };
                            let _ = state.update("passThrough", value);
                        }
                    }
                    drop(engine);
                    ui.add_space(8.0);
                    if let Some(live) = &self.live {
                        let meter = live.meter.lock().unwrap();
                        ui.add(egui::ProgressBar::new(meter.volume.sqrt()).text("Input level"));
                        ui.label(format!(
                            "{:.0} ms processing per block",
                            meter.latency * 1000.0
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

fn device_picker(ui: &mut egui::Ui, label: &str, devices: &DeviceList, index: &mut Option<usize>) {
    let name = index
        .and_then(|index| devices.get(index))
        .map_or("System default", |(name, _)| name.as_str());
    ComboBox::from_label(label)
        .selected_text(name)
        .show_ui(ui, |ui| {
            ui.selectable_value(index, None, "System default");
            for (value, (name, _)) in devices.iter().enumerate() {
                ui.selectable_value(index, Some(value), name);
            }
        });
}
