use std::{
    fs::{self, OpenOptions},
    io::{self, Read},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    api::filename,
    slots::{Slot, Staging, atomic_write},
};

const CATALOG_ROOT: &str = "https://huggingface.co/wok000/vcclient_model/raw/main/";
const PRESETS: &str = include_str!("sample_presets.json");

#[derive(Deserialize)]
struct Preset {
    catalogs: Vec<String>,
    models: Vec<(String, SampleOptions)>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SampleOptions {
    use_index: bool,
}

fn preset() -> Result<(Preset, bool)> {
    let mode = std::env::var("VC_SAMPLE_MODE").unwrap_or_default();
    let data: Value = serde_json::from_str(PRESETS)?;
    let key = if mode.is_empty() { "production" } else { &mode };
    let chosen = data
        .get(key)
        .with_context(|| format!("Unknown sample mode {mode}"))?
        .clone();
    Ok((serde_json::from_value(chosen)?, !mode.is_empty()))
}

pub fn catalog(fetch_missing: bool) -> Result<Vec<Value>> {
    let (preset, _) = preset()?;
    let mut entries = Vec::new();
    for name in preset.catalogs {
        let cache = Path::new(filename(&name)?);
        let data = match fs::read(cache) {
            Ok(bytes) => bytes,
            Err(error) if fetch_missing && error.kind() == io::ErrorKind::NotFound => {
                let mut response = agent().get(format!("{CATALOG_ROOT}{name}")).call()?;
                let bytes = response
                    .body_mut()
                    .with_config()
                    .limit(4 << 20)
                    .read_to_vec()?;
                let _: Value = serde_json::from_slice(&bytes)?;
                atomic_write(cache, &bytes)?;
                bytes
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let catalog: Value = serde_json::from_slice(&data)?;
        for entries_in_type in catalog
            .as_object()
            .context("Invalid sample catalog")?
            .values()
        {
            if let Some(models) = entries_in_type.as_array() {
                entries.extend(
                    models
                        .iter()
                        .filter(|model| model["voiceChangerType"] == "RVC")
                        .cloned(),
                );
            }
        }
    }
    Ok(entries)
}

pub fn install_initial(engine: &crate::engine::SharedEngine) -> Result<()> {
    let (preset, enabled) = preset()?;
    if !enabled {
        return Ok(());
    }
    for (index, (id, options)) in preset.models.iter().enumerate() {
        let index = index as u32;
        let _lock = crate::management::MODEL_OPERATIONS.lock().unwrap();
        let (root, paths) = {
            let state = engine.lock().unwrap();
            if state.slots.get(&index).is_some_and(|slot| {
                slot.info["sampleId"] == *id
                    && slot.paths.voice.is_file()
                    && (!options.use_index
                        || slot.paths.index.as_ref().is_some_and(|path| path.is_file()))
            }) {
                continue;
            }
            (
                state.model_root.clone(),
                state.paths.clone().unwrap_or_default(),
            )
        };
        let staging = Slot::prepare(&root, index, &paths)?;
        let slot = stage(&staging, id, options.use_index)?;
        crate::management::install(engine, index, staging, slot)?;
    }
    Ok(())
}

pub fn stage(stage: &Staging, id: &str, use_index: bool) -> Result<Slot> {
    let entries = catalog(true)?;
    let sample = entries
        .iter()
        .find(|sample| sample["id"] == id)
        .with_context(|| format!("Unknown sample {id}"))?;
    let client = agent();
    let voice = download(&client, &stage.payload, &sample["modelUrl"])?
        .context("Sample is missing a model URL")?;
    let index = if use_index {
        download(&client, &stage.payload, &sample["indexUrl"])?
    } else {
        None
    };
    let icon = download(&client, &stage.payload, &sample["icon"])?;
    let mut slot = stage.candidate(&voice, index.as_deref())?;
    slot.info["sampleId"] = json!(id);
    slot.info["iconFile"] = json!(icon.unwrap_or_default());
    for field in ["name", "credit", "description", "termsOfUseUrl"] {
        if sample[field].is_string() {
            slot.info[field] = sample[field].clone();
        }
    }
    Ok(slot)
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(300)))
        .https_only(true)
        .build()
        .into()
}

fn download(agent: &ureq::Agent, directory: &Path, value: &Value) -> Result<Option<String>> {
    let Some(url) = value.as_str().filter(|url| !url.is_empty()) else {
        return Ok(None);
    };
    let uri: axum::http::Uri = url.parse()?;
    let name = filename(uri.path())?;
    ensure!(
        !name.eq_ignore_ascii_case("params.json"),
        "Invalid sample filename"
    );
    let mut response = agent.get(url).call()?;
    let mut reader = response.body_mut().as_reader().take((512 << 20) + 1);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(name))?;
    let size = io::copy(&mut reader, &mut file)?;
    ensure!(size > 0 && size <= 512 << 20, "Invalid sample file size");
    Ok(Some(name.to_owned()))
}
