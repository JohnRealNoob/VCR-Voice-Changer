#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod api;
mod audio;
mod checkpoint;
mod colab;
mod desktop;
mod dsp;
mod engine;
mod index;
mod management;
mod mel;
mod model;
mod onnx;
mod pitch_models;
#[cfg(windows)]
mod portaudio;
mod recording;
mod rvc;
mod samples;
mod slots;
mod studio;
mod weights;

use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::{Arc, Mutex},
};

fn main() -> anyhow::Result<()> {
    let mut server_only = false;
    let mut port = 18888;
    let mut paths = engine::ModelPaths::default();
    let mut backend = None;
    let mut export = None;
    let mut export_pitch = None;
    let mut merge = None;
    let mut download_assets = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--server-only" => server_only = true,
            "--download-assets" => download_assets = true,
            "--port" => {
                port = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("Missing port value"))?
                    .parse()?;
            }
            "--model" => paths.voice = PathBuf::from(argument(&mut args, "--model")?),
            "--index" => paths.index = Some(PathBuf::from(argument(&mut args, "--index")?)),
            "--export-onnx" => export = Some(PathBuf::from(argument(&mut args, "--export-onnx")?)),
            "--export-pitch-onnx" => {
                export_pitch = Some(PathBuf::from(argument(&mut args, "--export-pitch-onnx")?))
            }
            "--merge" => {
                let output = PathBuf::from(argument(&mut args, "--merge")?);
                let mut inputs = Vec::new();
                while let Some(path) = args.next() {
                    let strength = argument(&mut args, "merge strength")?.parse()?;
                    inputs.push((PathBuf::from(path), strength));
                }
                merge = Some((output, inputs));
            }
            "--backend" => {
                let raw = argument(&mut args, "--backend")?;
                backend = Some(match raw.as_str() {
                    "cpu" => model::Backend::Cpu,
                    "cuda" => model::Backend::Cuda(0),
                    "directml" | "dml" => model::Backend::DirectMl(0),
                    "rocm" => model::Backend::Rocm(0),
                    "coreml" => model::Backend::CoreMl,
                    name => model::ColabGpu::parse(name)
                        .map(model::Backend::Colab)
                        .ok_or_else(|| anyhow::anyhow!("Unknown inference backend: {name}"))?,
                })
            }
            "--help" | "-h" => {
                println!(
                    "vc-rust [--server-only] [--port PORT] [--model MODEL] [--index FILE.index] [--backend cpu|cuda|directml|rocm|coreml|colab|colab-t4|colab-l4|colab-a100|colab-h100]\nvc-rust --model CHECKPOINT --export-onnx OUTPUT.onnx\nvc-rust --model PITCH_CHECKPOINT --export-pitch-onnx OUTPUT.onnx\nvc-rust --merge OUTPUT CHECKPOINT STRENGTH [CHECKPOINT STRENGTH ...]\nvc-rust --download-assets"
                );
                return Ok(());
            }
            other => anyhow::bail!("Unknown argument: {other}"),
        }
    }
    if download_assets {
        return weights::download_all(std::path::Path::new("pretrain"));
    }
    if let Some((output, inputs)) = merge {
        let merged = checkpoint::Checkpoint::merge(&inputs)?;
        return if output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pth"))
        {
            merged.save_pytorch(&output)
        } else {
            merged.save(&output)
        };
    }
    if let Some(output) = export {
        anyhow::ensure!(
            !paths.voice.as_os_str().is_empty(),
            "--export-onnx requires --model"
        );
        return checkpoint::write_new(&output, &rvc::export(&paths.voice)?);
    }
    if let Some(output) = export_pitch {
        anyhow::ensure!(
            !paths.voice.as_os_str().is_empty(),
            "--export-pitch-onnx requires --model"
        );
        return checkpoint::write_new(&output, &pitch_models::export(&paths.voice)?.1);
    }

    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut state = engine::Engine::default();
    let selection = state.restore();
    let backend = backend.unwrap_or(state.backend);
    state.set_startup_backend(backend);
    let cli_model = !paths.voice.as_os_str().is_empty();
    if paths.voice.as_os_str().is_empty() {
        anyhow::ensure!(paths.index.is_none(), "--index requires --model");
    } else if backend.is_colab() {
        anyhow::ensure!(
            paths.voice.is_file(),
            "Voice model file not found: {}",
            paths.voice.display()
        );
        let loaded = paths.configured(state.pitch_detector.as_deref(), state.force_fp32)?;
        state.change_colab_model(loaded, backend, None);
    } else {
        let loaded = paths.configured(state.pitch_detector.as_deref(), state.force_fp32)?;
        let model = loaded.open(backend)?;
        state.slots.insert(
            0,
            slots::Slot::new(0, paths.clone(), model.metadata(), false)?,
        );
        state.change_model(loaded, backend, model, Some(0));
    }
    let engine = Arc::new(Mutex::new(state));
    let controller = audio::controller(&engine)?;
    engine.lock().unwrap().audio_control = Some(controller);
    if !cli_model
        && let Some(slot) = selection
        && let Err(error) = management::restore_selection(&engine, i64::from(slot))
    {
        eprintln!("Could not restore model slot {slot}: {error:#}");
    }
    {
        let engine = engine.clone();
        let _ = std::thread::Builder::new()
            .name("sample-catalog".into())
            .spawn(move || {
                let input = audio::list_devices(true);
                let output = audio::list_devices(false);
                let gpu = model::Backend::available_gpu().unwrap_or_default();
                {
                    let mut state = engine.lock().unwrap();
                    state.server_audio.input_devices = input;
                    state.server_audio.output_devices = output;
                    if gpu.gpu() >= 0 {
                        state.gpus.push(serde_json::json!({"id": gpu.gpu(), "name": gpu.name(), "backend": gpu.name().to_ascii_lowercase()}));
                    }
                }
                if let Ok(entries) = samples::catalog(true) {
                    engine.lock().unwrap().sample_models = entries;
                    if !cli_model && let Err(error) = samples::install_initial(&engine) {
                        eprintln!("Could not install the configured samples: {error:#}");
                    }
                }
            });
    }
    let runtime = tokio::runtime::Runtime::new()?;
    if server_only {
        runtime.block_on(api::serve(engine, address))?;
        return Ok(());
    }

    let server_error = Arc::new(Mutex::new(None));
    runtime.spawn({
        let engine = engine.clone();
        let server_error = server_error.clone();
        async move {
            if let Err(error) = api::serve(engine, address).await {
                *server_error.lock().unwrap() = Some(error.to_string());
            }
        }
    });
    let result = desktop::run(engine.clone(), address, server_error);
    if let Some(control) = engine.lock().unwrap().audio_control.clone() {
        let _ = control.set(false);
    }
    engine.lock().unwrap().disconnect_colab();
    result
}

fn argument(args: &mut impl Iterator<Item = String>, key: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("Missing {key} value"))
}
