use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::{checkpoint::write_new, engine::ModelPaths, model, rvc};

pub const SLOT_COUNT: u32 = 500;

#[derive(Clone)]
pub struct Slot {
    pub paths: ModelPaths,
    pub info: Value,
    pub stored: bool,
}

impl Slot {
    pub fn read_all(root: &Path) -> BTreeMap<u32, Self> {
        (0..SLOT_COUNT)
            .filter_map(|index| Self::read(root, index).ok().map(|slot| (index, slot)))
            .collect()
    }

    fn read(root: &Path, index: u32) -> Result<Self> {
        let dir = root.join(index.to_string());
        ensure!(!is_redirect(&dir)?, "Invalid slot directory");
        let metadata = dir.join("params.json");
        ensure!(!is_redirect(&metadata)?, "Invalid slot metadata");
        let file = fs::File::open(metadata)?;
        let mut info: Value = serde_json::from_reader(file)?;
        ensure!(info["voiceChangerType"] == "RVC", "Invalid model slot type");
        info["slotIndex"] = json!(index);
        let voice = dir.join(name_from_metadata(&info["modelFile"])?);
        let index = name_from_metadata(&info["indexFile"])
            .ok()
            .map(|value| dir.join(value));
        ensure!(!is_redirect(&voice)?, "Invalid slot model file");
        if let Some(index) = &index {
            ensure!(!is_redirect(index)?, "Invalid slot index file");
        }
        let mut paths = ModelPaths {
            voice,
            index,
            ..ModelPaths::default()
        };
        if let Some(contentvec) = info["vcContentVec"].as_str() {
            paths.contentvec = PathBuf::from(contentvec);
        }
        if let Some(pitch) = info.get("vcPitch") {
            paths.pitch = pitch.as_str().map(PathBuf::from);
        }
        Ok(Self {
            paths,
            info,
            stored: true,
        })
    }

    pub fn new(index: u32, paths: ModelPaths, metadata: Value, stored: bool) -> Result<Self> {
        let file = native_name(&paths.voice)?;
        let name = paths
            .voice
            .file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or(&file);
        let index_file = paths
            .index
            .as_deref()
            .map(native_name)
            .transpose()?
            .unwrap_or_default();
        let onnx = is_onnx(&paths.voice);
        let channels = metadata["embChannels"].as_i64().unwrap_or(256);
        let version = metadata["version"].as_str().unwrap_or_default();
        let version = if onnx {
            match (channels, version) {
                (256, "2.1" | "2.2") => "v1.1",
                (256, _) => "v1",
                (_, "2.1") => "v2.1",
                (_, "2.2") => "v2.2",
                _ => "v2",
            }
        } else if channels == 256 {
            "v1"
        } else {
            "v2"
        };
        let pitch = metadata["f0"].as_bool().unwrap_or(true);
        let onnx_type = if pitch { "onnxRVC" } else { "onnxRVCNono" };
        let model_type = if onnx {
            onnx_type
        } else {
            metadata["modelType"]
                .as_str()
                .context("Missing RVC model type")?
        };
        let mut info = json!({
            "slotIndex": index, "name": name, "description": "", "credit": "", "termsOfUseUrl": "",
            "modelFile": file, "modelFileOnnx": "", "indexFile": index_file, "iconFile": "",
            "voiceChangerType": "RVC", "isONNX": onnx, "modelType": model_type, "modelTypeOnnx": onnx_type,
            "samplingRate": metadata["samplingRate"], "embChannels": channels,
            "embOutputLayer": metadata["embOutputLayer"].as_i64().unwrap_or(9), "useFinalProj": channels == 256,
            "f0": pitch, "version": version, "deprecated": metadata["deprecated"].as_bool().unwrap_or(false),
            "defaultTune": 0, "defaultFormantShift": 0.0, "defaultIndexRatio": 0.0, "defaultProtect": 0.5,
            "speakers": metadata["speakers"].as_object().map_or_else(|| json!({"0": "target"}), |v| json!(v)),
            "embedder": metadata["embedder"].as_str().unwrap_or("hubert_base"), "sampleId": "",
        });
        if stored {
            info["vcContentVec"] = json!(paths.contentvec);
            info["vcPitch"] = json!(paths.pitch);
        }
        Ok(Self {
            paths,
            info,
            stored,
        })
    }

    pub fn inspect(index: u32, paths: ModelPaths, stored: bool) -> Result<Self> {
        let metadata = if is_onnx(&paths.voice) {
            model::describe_onnx(&paths.voice)?
        } else {
            rvc::describe(&paths.voice)?
        };
        Self::new(index, paths, metadata, stored)
    }

    pub fn inference_paths(&self, prefer_onnx: bool) -> ModelPaths {
        let mut paths = self.paths.clone();
        if prefer_onnx
            && let Ok(name) = name_from_metadata(&self.info["modelFileOnnx"])
            && let Some(parent) = paths.voice.parent()
        {
            let candidate = parent.join(name);
            if candidate.is_file() && !is_redirect(&candidate).unwrap_or(true) {
                paths.voice = candidate;
            }
        }
        paths
    }

    pub fn update_info(
        &mut self,
        fields: impl IntoIterator<Item = (impl AsRef<str>, Value)>,
    ) -> Result<()> {
        let mut info = self.info.clone();
        for (key, value) in fields {
            info[key.as_ref()] = value;
        }
        if self.stored {
            let dir = self
                .paths
                .voice
                .parent()
                .context("Invalid slot directory")?;
            ensure!(!is_redirect(dir)?, "Invalid slot directory");
            atomic_write(&dir.join("params.json"), &serde_json::to_vec_pretty(&info)?)?;
        }
        self.info = info;
        Ok(())
    }

    pub fn prepare(root: &Path, index: u32, assets: &ModelPaths) -> Result<Staging> {
        ensure!(index < SLOT_COUNT, "Invalid model slot");
        fs::create_dir_all(root)?;
        let dir = root.join(index.to_string());
        ensure!(!is_redirect(&dir)?, "Invalid slot directory");

        let temporary = root.join(format!(".model-stage-{}", Uuid::new_v4()));
        fs::create_dir(&temporary)?;
        let payload = temporary.join("model");
        let stage = Staging {
            temporary,
            payload,
            destination: dir,
            index,
            assets: assets.clone(),
        };
        fs::create_dir(&stage.payload)?;
        Ok(stage)
    }

    pub fn remove(root: &Path, index: u32) -> Result<()> {
        ensure!(index < SLOT_COUNT, "Invalid model slot");
        let dir = root.join(index.to_string());
        ensure!(!is_redirect(&dir)?, "Invalid slot directory");
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }
}

pub struct Staging {
    temporary: PathBuf,
    pub payload: PathBuf,
    destination: PathBuf,
    index: u32,
    assets: ModelPaths,
}

impl Staging {
    pub fn candidate(&self, voice: &str, index: Option<&str>) -> Result<Slot> {
        let paths = self.paths(&self.payload, voice, index);
        Slot::inspect(self.index, paths, true)
    }

    fn paths(&self, root: &Path, voice: &str, index: Option<&str>) -> ModelPaths {
        ModelPaths {
            voice: root.join(voice),
            index: index.map(|name| root.join(name)),
            ..self.assets.clone()
        }
    }

    pub fn commit(self, mut candidate: Slot) -> Result<Slot> {
        atomic_write(
            &self.payload.join("params.json"),
            &serde_json::to_vec_pretty(&candidate.info)?,
        )?;
        ensure!(!is_redirect(&self.destination)?, "Invalid slot directory");
        let voice = native_name(&candidate.paths.voice)?;
        let index = candidate
            .paths
            .index
            .as_deref()
            .map(native_name)
            .transpose()?;
        let backup = self.temporary.join("previous");
        let replace = self.destination.exists();
        if replace {
            fs::rename(&self.destination, &backup)?;
        }
        if let Err(error) = fs::rename(&self.payload, &self.destination) {
            if replace && let Err(restore_error) = fs::rename(&backup, &self.destination) {
                let backup = backup.display().to_string();
                std::mem::forget(self);
                anyhow::bail!(
                    "Install failed: {error}. Could not restore the previous slot from {backup}: {restore_error}"
                );
            }
            return Err(error.into());
        }
        candidate.paths = self.paths(&self.destination, &voice, index.as_deref());
        Ok(candidate)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.temporary);
    }
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_file_name(format!(".write-{}", Uuid::new_v4()));
    write_new(&temporary, bytes)?;
    if let Err(error) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(temporary);
        return Err(error.into());
    }
    Ok(())
}

pub fn is_redirect(path: &Path) -> Result<bool> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;

        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Ok(true);
        }
    }
    Ok(meta.is_symlink())
}

pub fn empty(index: u32) -> Value {
    json!({"slotIndex": index, "voiceChangerType": null, "name": "", "description": "",
        "credit": "", "termsOfUseUrl": "", "iconFile": "", "speakers": {}})
}

fn native_name(path: &Path) -> Result<String> {
    Ok(path
        .file_name()
        .and_then(|name| name.to_str())
        .context("Invalid model name")?
        .to_owned())
}

fn name_from_metadata(value: &Value) -> Result<&str> {
    let name = value.as_str().context("Missing model filename")?;
    crate::api::filename(name)
}

pub fn is_onnx(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
}
