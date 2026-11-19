#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod api;
mod audio;
mod desktop;
mod dsp;
mod engine;
mod index;
mod mel;
mod model;

use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::{Arc, Mutex},
};

fn main() -> anyhow::Result<()> {
    let mut server_only = false;
    let mut port = 18888;
    let mut paths = engine::ModelPaths::default();
    let mut backend = model::Backend::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--server-only" => server_only = true,
            "--port" => {
                port = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("Missing port value"))?
                    .parse()?;
            }
            "--model" => paths.voice = PathBuf::from(argument(&mut args, "--model")?),
            "--index" => paths.index = Some(PathBuf::from(argument(&mut args, "--index")?)),
            "--backend" => {
                backend = match argument(&mut args, "--backend")?.as_str() {
                    "cpu" => model::Backend::Cpu,
                    "cuda" => model::Backend::Cuda,
                    "directml" => model::Backend::DirectMl,
                    name => anyhow::bail!("Unknown inference backend: {name}"),
                }
            }
            "--help" | "-h" => {
                println!(
                    "vc-rust [--server-only] [--port PORT] [--model MODEL.onnx] [--index FILE.index] [--backend cpu|cuda|directml]"
                );
                return Ok(());
            }
            other => anyhow::bail!("Unknown argument: {other}"),
        }
    }

    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut state = engine::Engine::default();
    state.backend = backend;
    if paths.voice.as_os_str().is_empty() {
        anyhow::ensure!(paths.index.is_none(), "--index requires --model");
    } else {
        let model = paths.open(backend)?;
        state.slots.insert(0, paths.clone());
        state.change_model(paths, backend, model, Some(0));
    }
    let engine = Arc::new(Mutex::new(state));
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
    desktop::run(engine, address, server_error)
}

fn argument(args: &mut impl Iterator<Item = String>, key: &str) -> anyhow::Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("Missing {key} value"))
}
