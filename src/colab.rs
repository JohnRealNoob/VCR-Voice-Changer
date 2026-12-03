use std::{
    fs::{self, File},
    io::{self, Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;
use uuid::Uuid;

use crate::{
    engine::ModelPaths,
    model::{ColabGpu, ConversionSettings},
};

const REMOTE_PORT: u16 = 18888;
const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 90;
const DEFAULT_PREBUILT_LINUX_URL: &str =
    "https://github.com/JohnRealNoob/VCR-Voice-Changer/releases/latest/download/vc-rust-linux-x64";
const CONTENTVEC_URL: &str = "https://huggingface.co/wok000/weights_gpl/resolve/c2f3e4a8884dba0995347dfe24dc0ad40acb9eb7/content-vec/contentvec-f.onnx";

#[derive(Clone, Copy, PartialEq)]
struct SyncedSettings {
    settings: ConversionSettings,
    input_rate: u32,
    output_rate: u32,
}

#[derive(Serialize)]
struct RemoteAudioRequest<'a>(f64, ByteBuf, Option<&'a str>);

#[derive(Deserialize)]
struct RemoteAudioResponse {
    error: bool,
    #[serde(default)]
    audio: ByteBuf,
    #[serde(default)]
    vol: f32,
    #[serde(default)]
    details: Option<RemoteErrorDetails>,
}

#[derive(Deserialize)]
struct RemoteErrorDetails {
    #[serde(default)]
    code: String,
    #[serde(default)]
    message: String,
}

/// Loopback HTTP + MessagePack client speaking the VC-RUST `/test`, `/stream`,
/// and `/update_settings` protocol over an SSH-forwarded port (or local server).
pub struct RemoteClient {
    base_url: String,
    agent: ureq::Agent,
    stream_id: Uuid,
    synced: Option<SyncedSettings>,
}

impl RemoteClient {
    pub fn attach(base_url: impl Into<String>) -> Result<Self> {
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_global(Some(Duration::from_secs(30)))
            .http_status_as_error(false)
            .build()
            .into();

        let hello_url = format!("{base_url}/api/hello");
        let resp = agent
            .get(&hello_url)
            .call()
            .with_context(|| format!("Connecting to remote inference server at {hello_url}"))?;
        ensure!(
            resp.status().is_success(),
            "Remote inference server returned HTTP {}",
            resp.status()
        );

        let stream_id = Uuid::new_v4();
        let client = Self {
            base_url,
            agent,
            stream_id,
            synced: None,
        };
        client.set_stream(true)?;
        Ok(client)
    }

    pub fn reset(&mut self) {
        let _ = self.set_stream(false);
        self.stream_id = Uuid::new_v4();
        let _ = self.set_stream(true);
    }

    pub fn detach(&self) {
        let _ = self.set_stream(false);
    }

    fn set_stream(&self, active: bool) -> Result<()> {
        let url = format!("{}/stream", self.base_url);
        let body = serde_urlencoded::to_string([
            ("stream_id", self.stream_id.to_string()),
            ("active", if active { "true" } else { "false" }.to_owned()),
        ])?;
        let resp = self
            .agent
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .send(body.as_bytes())
            .with_context(|| format!("Updating remote stream state at {url}"))?;
        ensure!(
            resp.status().is_success(),
            "Remote /stream returned HTTP {}",
            resp.status()
        );
        Ok(())
    }

    fn post_setting(&self, key: &str, val: &str) -> Result<()> {
        let url = format!("{}/update_settings", self.base_url);
        let body = serde_urlencoded::to_string([("key", key), ("val", val)])?;
        let resp = self
            .agent
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .send(body.as_bytes())
            .with_context(|| format!("Syncing remote setting {key}"))?;
        ensure!(
            resp.status().is_success(),
            "Remote /update_settings({key}) returned HTTP {}",
            resp.status()
        );
        Ok(())
    }

    pub fn sync_settings(
        &mut self,
        settings: ConversionSettings,
        input_rate: u32,
        output_rate: u32,
    ) -> Result<()> {
        let target = SyncedSettings {
            settings,
            input_rate,
            output_rate,
        };
        let prev = self.synced;
        if prev == Some(target) {
            return Ok(());
        }
        let changed = |pred: fn(&SyncedSettings) -> bool| prev.is_none_or(|p| !pred(&p));

        if prev.is_none_or(|p| p.input_rate != input_rate) {
            self.post_setting("inputSampleRate", &input_rate.to_string())?;
        }
        if prev.is_none_or(|p| p.output_rate != output_rate) {
            self.post_setting("outputSampleRate", &output_rate.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.transpose != settings.transpose) {
            self.post_setting("tran", &settings.transpose.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.speaker != settings.speaker) {
            self.post_setting("dstId", &settings.speaker.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.formant != settings.formant) {
            self.post_setting("formantShift", &settings.formant.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.silence_db != settings.silence_db) {
            self.post_setting("silentThreshold", &settings.silence_db.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.overlap_seconds != settings.overlap_seconds) {
            self.post_setting(
                "crossFadeOverlapSize",
                &settings.overlap_seconds.to_string(),
            )?;
        }
        if prev.is_none_or(|p| p.settings.context_seconds != settings.context_seconds) {
            self.post_setting("extraConvertSize", &settings.context_seconds.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.index_ratio != settings.index_ratio) {
            self.post_setting("indexRatio", &settings.index_ratio.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.protect != settings.protect) {
            self.post_setting("protect", &settings.protect.to_string())?;
        }
        if prev.is_none_or(|p| p.settings.silence_front != settings.silence_front) {
            self.post_setting(
                "silenceFront",
                if settings.silence_front { "1" } else { "0" },
            )?;
        }
        let _ = changed;
        self.synced = Some(target);
        Ok(())
    }

    pub fn convert(
        &mut self,
        audio: &[f32],
        input_rate: u32,
        output_rate: u32,
        settings: ConversionSettings,
    ) -> Result<(Vec<f32>, f32)> {
        self.sync_settings(settings, input_rate, output_rate)?;
        let pcm16: Vec<u8> = audio
            .iter()
            .flat_map(|&s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
            .collect();
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as f64;
        let stream_str = self.stream_id.to_string();
        let payload = rmp_serde::to_vec(&RemoteAudioRequest(
            now_ms,
            ByteBuf::from(pcm16),
            Some(stream_str.as_str()),
        ))?;

        let url = format!("{}/test", self.base_url);
        let mut resp = self
            .agent
            .post(&url)
            .header("content-type", "application/octet-stream")
            .send(&payload[..])
            .with_context(|| "Sending audio chunk to remote inference server")?;
        ensure!(
            resp.status().is_success(),
            "Remote /test returned HTTP {}",
            resp.status()
        );
        let bytes = resp.body_mut().read_to_vec()?;
        let decoded: RemoteAudioResponse =
            rmp_serde::from_slice(&bytes).context("Decoding remote audio response")?;
        if decoded.error {
            let detail = decoded.details.map_or_else(
                || "Remote inference error".to_owned(),
                |d| format!("{}: {}", d.code, d.message),
            );
            bail!("{detail}");
        }
        ensure!(
            decoded.audio.len().is_multiple_of(2),
            "Remote returned invalid PCM16 byte length"
        );
        let samples = decoded
            .audio
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
            .collect();
        Ok((samples, decoded.vol))
    }
}

/// RAII guard that strictly calls `colab stop -s <name>` unless disarmed.
struct StopOnDrop {
    session: Option<String>,
}

impl StopOnDrop {
    fn new(session: String) -> Self {
        Self {
            session: Some(session),
        }
    }

    fn disarm(&mut self) -> String {
        self.session.take().unwrap_or_default()
    }
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            stop_colab_session(&session);
        }
    }
}

/// Manages a live Google Colab GPU inference session with strict connect-on-use
/// and guaranteed disconnect (`colab stop`) on stop, error, or drop.
pub struct ColabSession {
    session_name: String,
    gpu: ColabGpu,
    tunnel: Option<Child>,
    client: RemoteClient,
    disconnected: bool,
}

impl ColabSession {
    pub fn connect(
        gpu: ColabGpu,
        paths: &ModelPaths,
        pitch_detector: Option<&str>,
        settings: ConversionSettings,
        rates: (u32, u32),
        cancel: &Arc<AtomicBool>,
        mut on_status: impl FnMut(&str),
    ) -> Result<Self> {
        ensure!(
            paths.voice.is_file(),
            "Voice model file not found: {}",
            paths.voice.display()
        );
        check_colab_cli()?;
        check_cancelled(cancel)?;

        let short_id = &Uuid::new_v4().simple().to_string()[..8];
        let session_name = format!("vc-rust-{short_id}");

        on_status(&format!(
            "Provisioning Colab {} GPU session...",
            gpu.cli_flag()
        ));
        let mut guard = StopOnDrop::new(session_name.clone());
        run_colab(&["new", "-s", &session_name, "--gpu", gpu.cli_flag()])
            .with_context(|| format!("Failed to provision Colab {} GPU runtime", gpu.cli_flag()))?;
        check_cancelled(cancel)?;

        // 1. Ensure Linux vc-rust binary is on the Colab VM:
        //    (a) local cache, (b) pre-built CI release download directly on Colab, or (c) build once on Colab.
        let cached_bin = cached_linux_binary_path();
        if cached_bin.is_file() {
            on_status("Uploading cached Linux server to Colab...");
            upload_to_colab(&session_name, &cached_bin, "/content/vc-rust/vc-rust")?;
        } else {
            let prebuilt_url = std::env::var("VC_COLAB_LINUX_BIN_URL")
                .ok()
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| DEFAULT_PREBUILT_LINUX_URL.to_owned());
            on_status("Downloading pre-built Linux server on Colab...");
            let download_py = build_prebuilt_download_script(&prebuilt_url);
            if exec_colab_python(&session_name, &download_py, 120).is_err() {
                check_cancelled(cancel)?;
                on_status("First-time Colab setup: uploading source to build Linux server...");
                let src_zip = create_source_zip()?;
                let upload_res =
                    upload_to_colab(&session_name, &src_zip, "/content/vc-rust-src.zip");
                let _ = fs::remove_file(&src_zip);
                upload_res?;
                check_cancelled(cancel)?;
                on_status(
                    "First-time Colab setup: compiling Linux vc-rust binary (cached after)...",
                );
                exec_colab_python(&session_name, BUILD_LINUX_BIN_PY, 900)?;
                check_cancelled(cancel)?;
                if let Some(parent) = cached_bin.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                on_status("Caching compiled Linux server locally...");
                let _ = run_colab(&[
                    "download",
                    "-s",
                    &session_name,
                    "/content/vc-rust/vc-rust",
                    &cached_bin.to_string_lossy(),
                ]);
            }
        }
        check_cancelled(cancel)?;

        // 2. Upload voice model and optional FAISS index.
        let voice_name = file_name_str(&paths.voice)?;
        let remote_voice = format!("/content/vc-rust/models/{voice_name}");
        on_status(&format!("Uploading voice model ({voice_name})..."));
        upload_to_colab(&session_name, &paths.voice, &remote_voice)?;
        check_cancelled(cancel)?;

        let mut remote_index = String::new();
        if let Some(index_path) = &paths.index
            && index_path.is_file()
        {
            let index_name = file_name_str(index_path)?;
            remote_index = format!("/content/vc-rust/models/{index_name}");
            on_status(&format!("Uploading FAISS index ({index_name})..."));
            upload_to_colab(&session_name, index_path, &remote_index)?;
            check_cancelled(cancel)?;
        }

        // 3. Bootstrap ONNX Runtime CUDA + pretrain assets + start vc-rust server + idle watchdog.
        on_status(&format!(
            "Starting CUDA inference server on Colab {}...",
            gpu.cli_flag()
        ));
        let (pitch_filename, pitch_url) = pitch_asset_spec(pitch_detector);
        let idle_timeout = std::env::var("VC_COLAB_IDLE_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS);
        let bootstrap = build_bootstrap_script(
            &remote_voice,
            &remote_index,
            pitch_filename,
            pitch_url,
            idle_timeout,
        );
        exec_colab_python(&session_name, &bootstrap, 300)?;
        check_cancelled(cancel)?;

        // 4. Open SSH local port forward through `colab ssh --proxy-mode --rm`.
        on_status("Opening private SSH tunnel to Colab...");
        let local_port = pick_free_loopback_port()?;
        let mut tunnel = spawn_ssh_tunnel(&session_name, local_port)?;

        // Wait for tunneled /api/hello to become reachable.
        let base_url = format!("http://127.0.0.1:{local_port}");
        let deadline = Instant::now() + Duration::from_secs(45);
        let mut client = None;
        while Instant::now() < deadline {
            if cancel.load(Ordering::Acquire) {
                let _ = tunnel.kill();
                let _ = tunnel.wait();
                bail!("Colab connection cancelled");
            }
            if let Some(status) = tunnel.try_wait()? {
                bail!(
                    "Colab SSH tunnel exited early ({status}). Ensure OpenSSH and an SSH key (~/.ssh/id_ed25519) are configured."
                );
            }
            if let Ok(attached) = RemoteClient::attach(&base_url) {
                client = Some(attached);
                break;
            }
            thread::sleep(Duration::from_millis(250));
        }
        let mut client = match client {
            Some(c) => c,
            None => {
                let _ = tunnel.kill();
                let _ = tunnel.wait();
                bail!("Timed out waiting for Colab SSH tunnel on 127.0.0.1:{local_port}");
            }
        };

        client.sync_settings(settings, rates.0, rates.1)?;
        let session_name = guard.disarm();
        on_status(&format!("Connected to Colab {} GPU", gpu.cli_flag()));

        Ok(Self {
            session_name,
            gpu,
            tunnel: Some(tunnel),
            client,
            disconnected: false,
        })
    }

    pub fn gpu(&self) -> ColabGpu {
        self.gpu
    }

    pub fn reset(&mut self) {
        self.client.reset();
    }

    pub fn convert(
        &mut self,
        audio: &[f32],
        input_rate: u32,
        output_rate: u32,
        settings: ConversionSettings,
    ) -> Result<(Vec<f32>, f32)> {
        self.client
            .convert(audio, input_rate, output_rate, settings)
    }

    pub fn disconnect(&mut self) {
        if self.disconnected {
            return;
        }
        self.disconnected = true;
        self.client.detach();
        if let Some(mut tunnel) = self.tunnel.take() {
            let _ = tunnel.kill();
            let _ = tunnel.wait();
        }
        stop_colab_session(&self.session_name);
    }
}

impl Drop for ColabSession {
    fn drop(&mut self) {
        self.disconnect();
    }
}

fn check_cancelled(cancel: &Arc<AtomicBool>) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        bail!("Colab connection cancelled");
    }
    Ok(())
}

fn check_colab_cli() -> Result<()> {
    let output = Command::new("colab")
        .arg("version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .context(
            "Could not run `colab` CLI. Install google-colab-cli and ensure `colab` is on PATH.",
        )?;
    ensure!(
        output.status.success(),
        "`colab version` failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

fn run_colab(args: &[&str]) -> Result<String> {
    let output = Command::new("colab")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("Running `colab {}`", args.join(" ")))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    ensure!(
        output.status.success(),
        "`colab {}` failed ({}): {}",
        args.join(" "),
        output.status,
        if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        }
    );
    Ok(stdout)
}

fn stop_colab_session(session_name: &str) {
    let _ = Command::new("colab")
        .args(["stop", "-s", session_name])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn upload_to_colab(session_name: &str, local: &Path, remote: &str) -> Result<()> {
    let local_str = local.to_string_lossy();
    run_colab(&["upload", "-s", session_name, &local_str, remote])?;
    Ok(())
}

fn exec_colab_python(session_name: &str, script: &str, timeout_secs: u64) -> Result<String> {
    let temp = std::env::temp_dir().join(format!("vc-colab-{}.py", Uuid::new_v4()));
    fs::write(&temp, script)?;
    let timeout_str = timeout_secs.to_string();
    let temp_str = temp.to_string_lossy().into_owned();
    let res = run_colab(&[
        "exec",
        "-s",
        session_name,
        "-f",
        &temp_str,
        "--timeout",
        &timeout_str,
    ]);
    let _ = fs::remove_file(&temp);
    res
}

fn pick_free_loopback_port() -> Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

fn spawn_ssh_tunnel(session_name: &str, local_port: u16) -> Result<Child> {
    let null_hosts = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let forward = format!("127.0.0.1:{local_port}:127.0.0.1:{REMOTE_PORT}");
    let proxy = format!("ProxyCommand=colab ssh --proxy-mode --rm -s {session_name}");
    Command::new("ssh")
        .args([
            "-N",
            "-T",
            "-L",
            &forward,
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            &format!("UserKnownHostsFile={null_hosts}"),
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            &proxy,
            "colab",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("Spawning OpenSSH tunnel (`ssh`) for Colab port forward")
}

fn cached_linux_binary_path() -> PathBuf {
    if let Some(path) = std::env::var_os("VC_COLAB_LINUX_BIN").filter(|v| !v.is_empty()) {
        return PathBuf::from(path);
    }
    PathBuf::from("colab_cache").join("vc-rust-linux-x86_64")
}

fn file_name_str(path: &Path) -> Result<String> {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("Invalid UTF-8 file name: {}", path.display()))
}

fn create_source_zip() -> Result<PathBuf> {
    let zip_path = std::env::temp_dir().join(format!("vc-rust-src-{}.zip", Uuid::new_v4()));
    let file = File::create(&zip_path)?;
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);

    for rel in ["Cargo.toml", "Cargo.lock"] {
        let path = Path::new(rel);
        ensure!(
            path.is_file(),
            "Missing {rel} in current directory; run from the VC-RUST checkout or set VC_COLAB_LINUX_BIN."
        );
        add_file_to_zip(&mut writer, path, rel, options)?;
    }

    let src_dir = Path::new("src");
    ensure!(src_dir.is_dir(), "Missing src/ directory");
    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            let name = file_name_str(&path)?;
            add_file_to_zip(&mut writer, &path, &format!("src/{name}"), options)?;
        }
    }
    writer.finish()?;
    Ok(zip_path)
}

fn add_file_to_zip<W: Write + io::Seek>(
    writer: &mut zip::ZipWriter<W>,
    path: &Path,
    name: &str,
    options: zip::write::SimpleFileOptions,
) -> Result<()> {
    writer.start_file(name, options)?;
    let mut f = File::open(path)?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    writer.write_all(&buf)?;
    Ok(())
}

fn pitch_asset_spec(detector: Option<&str>) -> (&'static str, &'static str) {
    match detector.unwrap_or("rmvpe_onnx") {
        "fcpe" | "fcpe_onnx" => (
            "fcpe.onnx",
            "https://huggingface.co/deiteris/weights/resolve/6abbb0285b1fc154e112b3c002ae63e1c1733d53/fcpe.onnx",
        ),
        "crepe_tiny" | "crepe_tiny_onnx" => (
            "crepe_onnx_tiny.onnx",
            "https://huggingface.co/wok000/weights_gpl/resolve/7a376af24f4f21f9d9e24160ed9d858e8a33bf93/crepe/onnx/tiny.onnx",
        ),
        "crepe_full" | "crepe_full_onnx" => (
            "crepe_onnx_full.onnx",
            "https://huggingface.co/wok000/weights_gpl/resolve/7a376af24f4f21f9d9e24160ed9d858e8a33bf93/crepe/onnx/full.onnx",
        ),
        _ => (
            "rmvpe.onnx",
            "https://huggingface.co/deiteris/weights/resolve/5040af391eb55d6415a209bfeb3089a866491670/rmvpe_upd.onnx",
        ),
    }
}

fn build_prebuilt_download_script(url: &str) -> String {
    format!(
        r#"
import os, urllib.request

os.makedirs('/content/vc-rust', exist_ok=True)
dst = '/content/vc-rust/vc-rust'
tmp = dst + '.tmp'
urllib.request.urlretrieve({url:?}, tmp)
if os.path.getsize(tmp) < 1024 * 1024:
    os.remove(tmp)
    raise RuntimeError('Downloaded binary is unexpectedly small')
os.replace(tmp, dst)
os.chmod(dst, 0o755)
print('VC_RUST_PREBUILT_OK')
"#
    )
}

const BUILD_LINUX_BIN_PY: &str = r#"
import os, shutil, subprocess, zipfile

os.makedirs('/content/vc-rust-build', exist_ok=True)
os.makedirs('/content/vc-rust', exist_ok=True)
with zipfile.ZipFile('/content/vc-rust-src.zip', 'r') as z:
    z.extractall('/content/vc-rust-build')

subprocess.run(
    ['apt-get', 'update', '-qq'],
    check=True,
)
subprocess.run(
    ['apt-get', 'install', '-y', '-qq',
     'libasound2-dev', 'libudev-dev', 'libxkbcommon-dev', 'libwayland-dev', 'pkg-config'],
    check=True,
)
cargo_bin = os.path.expanduser('~/.cargo/bin')
if not os.path.exists(os.path.join(cargo_bin, 'cargo')):
    subprocess.run(
        'curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.96.1',
        shell=True,
        check=True,
    )
env = os.environ.copy()
env['PATH'] = cargo_bin + ':' + env.get('PATH', '')
subprocess.run(
    ['cargo', 'build', '--release', '--locked'],
    cwd='/content/vc-rust-build',
    env=env,
    check=True,
)
shutil.copy2('/content/vc-rust-build/target/release/vc-rust', '/content/vc-rust/vc-rust')
os.chmod('/content/vc-rust/vc-rust', 0o755)
print('VC_RUST_LINUX_BUILD_OK')
"#;

fn build_bootstrap_script(
    remote_voice: &str,
    remote_index: &str,
    pitch_filename: &str,
    pitch_url: &str,
    idle_timeout_secs: u64,
) -> String {
    format!(
        r#"
import json, os, glob, subprocess, sys, threading, time, urllib.request

ROOT = '/content/vc-rust'
PRETRAIN = os.path.join(ROOT, 'pretrain')
os.makedirs(PRETRAIN, exist_ok=True)
os.chmod(os.path.join(ROOT, 'vc-rust'), 0o755)

# 1. Ensure onnxruntime-gpu is installed and find libonnxruntime.so
def find_ort():
    for base in sys.path + ['/usr/local/lib/python3.12/dist-packages', '/usr/local/lib/python3.11/dist-packages', '/usr/local/lib/python3.10/dist-packages']:
        hits = glob.glob(os.path.join(base, 'onnxruntime', 'capi', 'libonnxruntime.so*'))
        for h in sorted(hits, key=len):
            if os.path.isfile(h):
                return h
    return None

ort_lib = find_ort()
if not ort_lib:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime-gpu'], check=True)
    ort_lib = find_ort()
if not ort_lib:
    raise RuntimeError('Could not locate libonnxruntime.so after installing onnxruntime-gpu')

# 2. Download required pretrained ONNX assets directly on Colab
def ensure_download(path, url):
    if not os.path.isfile(path):
        tmp = path + '.tmp'
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)

cv_path = os.path.join(PRETRAIN, 'content_vec_500.onnx')
pitch_path = os.path.join(PRETRAIN, {pitch_filename:?})
ensure_download(cv_path, {CONTENTVEC_URL:?})
ensure_download(pitch_path, {pitch_url:?})

# 3. Stop any previous vc-rust server
subprocess.run(['pkill', '-f', '/content/vc-rust/vc-rust'], check=False)
time.sleep(0.3)

# 4. Launch vc-rust --server-only --backend cuda
env = os.environ.copy()
capi_dir = os.path.dirname(ort_lib)
env['ORT_DYLIB_PATH'] = ort_lib
env['LD_LIBRARY_PATH'] = capi_dir + ':' + env.get('LD_LIBRARY_PATH', '')
env['VC_CONTENTVEC_PATH'] = cv_path
env['VC_PITCH_PATH'] = pitch_path

cmd = [
    os.path.join(ROOT, 'vc-rust'),
    '--server-only',
    '--port', str({REMOTE_PORT}),
    '--backend', 'cuda',
    '--model', {remote_voice:?},
]
remote_index = {remote_index:?}
if remote_index:
    cmd += ['--index', remote_index]

log_file = open(os.path.join(ROOT, 'vc-rust.log'), 'wb')
proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)

# Wait for /api/hello
ready = False
for _ in range(90):
    if proc.poll() is not None:
        log_file.flush()
        with open(os.path.join(ROOT, 'vc-rust.log'), 'r', errors='replace') as f:
            raise RuntimeError('vc-rust server exited early:\n' + f.read())
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{REMOTE_PORT}/api/hello', timeout=2) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
    time.sleep(0.5)

if not ready:
    proc.terminate()
    raise RuntimeError('Timed out waiting for vc-rust server to start on Colab')

# 5. Server-side strict idle watchdog: unassign runtime if idle or server dies
IDLE_LIMIT = {idle_timeout_secs}
def _watchdog():
    started = time.monotonic()
    while True:
        time.sleep(10)
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{REMOTE_PORT}/api/idle', timeout=3) as r:
                data = json.loads(r.read().decode())
                idle = int(data.get('idleSeconds', 0))
        except Exception:
            break
        if idle >= IDLE_LIMIT or (idle == 0 and (time.monotonic() - started) >= IDLE_LIMIT * 2):
            break
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass

threading.Thread(target=_watchdog, daemon=True).start()
print('VC_RUST_COLAB_READY')
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn colab_gpu_parsing_and_labels() {
        assert_eq!(ColabGpu::parse("colab"), Some(ColabGpu::T4));
        assert_eq!(ColabGpu::parse("Colab-T4"), Some(ColabGpu::T4));
        assert_eq!(ColabGpu::parse("colab-l4"), Some(ColabGpu::L4));
        assert_eq!(ColabGpu::parse("A100"), Some(ColabGpu::A100));
        assert_eq!(ColabGpu::parse("h100"), Some(ColabGpu::H100));
        assert_eq!(ColabGpu::parse("unknown"), None);
    }

    #[test]
    fn remote_client_roundtrips_audio_and_settings_against_local_server() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let mut state = crate::engine::Engine::default();
        state.pass_through = true;
        let engine = Arc::new(Mutex::new(state));

        let port = pick_free_loopback_port().unwrap();
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let server_engine = engine.clone();
        rt.spawn(async move {
            let _ = crate::api::serve(server_engine, addr).await;
        });

        let base_url = format!("http://127.0.0.1:{port}");
        let mut client = None;
        for _ in 0..40 {
            if let Ok(c) = RemoteClient::attach(&base_url) {
                client = Some(c);
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let mut client = client.expect("Failed to attach RemoteClient to local test server");

        let settings = ConversionSettings {
            transpose: 5,
            formant: 1.5,
            ..Default::default()
        };
        let input: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect();
        let (output, vol) = client.convert(&input, 48_000, 48_000, settings).unwrap();
        assert_eq!(output.len(), input.len());
        assert!(vol > 0.1);
        for (a, b) in input.iter().zip(output.iter()) {
            assert!((a - b).abs() < 0.002, "PCM16 roundtrip drift: {a} vs {b}");
        }

        // Verify settings were synced to the remote engine.
        {
            let guard = engine.lock().unwrap();
            assert_eq!(guard.settings.transpose, 5);
            assert!((guard.settings.formant - 1.5).abs() < 1e-5);
        }

        // Verify /api/idle endpoint reports valid JSON after audio traffic.
        let idle_resp: serde_json::Value = client
            .agent
            .get(&format!("{base_url}/api/idle"))
            .call()
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap();
        assert!(idle_resp["idleSeconds"].as_u64().is_some());

        client.detach();
        rt.shutdown_background();
    }
}
