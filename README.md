# Voice Changer in Rust

VC-RUST is a native desktop port of the Voice Changer checkout at source revision 2d71b8e78c57a2895dd1e2460f93ebc851b22873. The desktop app and loopback server share the same RVC conversion pipeline. The executable runs without Python, PyTorch, or Node.js.

## Quick Start (Pre-compiled Releases)

Download the standalone binary for your platform from [GitHub Releases](https://github.com/JohnRealNoob/VCR-Voice-Changer/releases/latest) (no `.zip` extraction required):

| Platform | Direct Binary |
| --- | --- |
| Windows (x64) | [`vc-rust-windows-x64.exe`](https://github.com/JohnRealNoob/VCR-Voice-Changer/releases/latest/download/vc-rust-windows-x64.exe) |
| Linux (x64) | [`vc-rust-linux-x64`](https://github.com/JohnRealNoob/VCR-Voice-Changer/releases/latest/download/vc-rust-linux-x64) |
| macOS (Apple Silicon) | [`vc-rust-macos-arm64`](https://github.com/JohnRealNoob/VCR-Voice-Changer/releases/latest/download/vc-rust-macos-arm64) |
| macOS (Intel) | [`vc-rust-macos-x64`](https://github.com/JohnRealNoob/VCR-Voice-Changer/releases/latest/download/vc-rust-macos-x64) |

Pre-built binaries are published only on GitHub Releases and are not committed to the repository.

## Google Colab GPU Inference

Run RVC inference remotely on a Google Colab Pro GPU directly from the desktop app—no local NVIDIA GPU or local ONNX Runtime required.

### Prerequisites
1. Install the Google Colab CLI: `uv tool install google-colab-cli` (or `pip install google-colab-cli`) and authenticate (`colab status`).
2. Ensure OpenSSH (`ssh`) and an SSH key (`~/.ssh/id_ed25519`) are available on your machine.

### Usage
- **Desktop**: In **Audio settings → Compute backend**, select a Colab GPU:
  - `Colab GPU (T4 - 16 GB, low cost)` — recommended default for real-time RVC
  - `Colab GPU (L4 - 24 GB, fast)` — faster Ada GPU
  - `Colab GPU (A100 - 40/80 GB)` / `Colab GPU (H100 - 80 GB)`
- **CLI**: Launch directly with `--backend colab-t4` (or `colab-l4`, `colab-a100`, `colab-h100`), or double-click **Start Voice Changer (Colab GPU).cmd** on Windows.

### Strict Connect / Disconnect (0 CU/hr when idle)
- **Idle**: Selecting a voice model or Colab backend does **not** allocate a Colab VM (`0 CU/hr`).
- **Start**: Clicking **Start** provisions the chosen Colab GPU, downloads the pre-built `vc-rust-linux-x64` binary from GitHub Releases directly on the VM (zero Rust compilation), installs `onnxruntime-gpu` + pretrained ONNX assets, uploads your selected voice model (and optional `.index`), and streams audio over a private OpenSSH loopback tunnel (`colab ssh --proxy-mode --rm`).
- **Stop**: Clicking **Stop**, **Cancel**, or closing the window immediately kills the tunnel and runs `colab stop -s <session>`. A server-side idle watchdog also polls `/api/idle` and calls `google.colab.runtime.unassign()` after `90s` of inactivity (override with `VC_COLAB_IDLE_TIMEOUT_SECS`) to prevent leaked sessions if your machine disconnects or crashes.
- **Optional overrides**: `VC_COLAB_LINUX_BIN` (path to a local Linux `vc-rust` binary), `VC_COLAB_LINUX_BIN_URL` (custom pre-built binary URL), `VC_COLAB_IDLE_TIMEOUT_SECS` (idle auto-unassign timeout in seconds).

## Windows NVIDIA setup

Double-click **Start Voice Changer.cmd** in File Explorer. The launcher uses the original Windows CUDA package at `..\voice-changer\dist\windows-cuda\MMVCServerSIO`, relative to the launcher directory. From a source checkout, the launcher builds the app on first run if needed. That build requires Rust 1.96.1 or later and the MSVC toolchain.

For custom options, run `.\run-cuda.ps1` from PowerShell. The launcher defaults to FP32 ContentVec and RMVPE, with an FCPE fallback if RMVPE is missing and FCPE is available. Use `-PitchDetector FCPE` to select FCPE. `-HalfPrecision` selects packaged FP16 ContentVec and, when selected, FP16 RMVPE. Use `-SourcePackage` for a different Windows CUDA package location. Saved slots can use their own asset paths, and saved inference settings still apply. Pass CLI options as an array with `-AppArguments`. Model and index paths in that array are relative to the VC-RUST directory unless you pass absolute paths.

Packaged Windows builds include the launcher beside the executable. Run it with `-SourcePackage` if the original CUDA package is in another location.

New CUDA configurations start at **Chunk size 96**, a 256 ms audio block. Saved chunk sizes still apply. Smaller blocks reduce capture delay and run inference more often. If live processing repeatedly exceeds the audio block duration shown in the desktop, increase the chunk size. The first CUDA inference can take several seconds.

For a manual launch, set ORT_DYLIB_PATH to a 64-bit ONNX Runtime library with API 18 or newer and select `--backend cuda`, `--backend cpu`, or `--backend directml`. Set VC_CONTENTVEC_PATH and VC_PITCH_PATH to the desired ONNX assets and make the runtime's companion DLLs available. CUDA sessions default to two CPU threads with idle spinning disabled and grow their GPU memory arena by the size requested. Set VC_INFERENCE_THREADS to override the thread count. Other backends default to up to four CPU threads per session.

If you have ONNX Runtime and need the original pretrained assets, run cargo run --release --locked -- --download-assets. The command verifies each download against the source project's xxHash128 values and stores it under pretrain. VC_CONTENTVEC_PATH and VC_PITCH_PATH can point to another location.

### Desktop

1. In **Voice library**, click **Add voice**. Pick a .pth, .safetensors, or .onnx voice and optionally a matching FAISS index and a PNG or JPEG portrait. Click **Save to library** to copy the files into the next empty slot under `model_dir`. The voice will be available after restarting.
2. Click the saved voice's card to load it. To change its portrait later, open **Manage models** and click the image beside the voice. The library also supports sample downloads, saving conversion defaults, editing model information, merging, and ONNX export.
3. Select the microphone, output, and optional monitor. Hover over a setting for its description. Adjust the conversion settings and start. **Pass-through** checks routing without loading a model.
4. Click **start** under **ServerIO Analyzer** to record PCM16 WAVs to `tmp/in.wav` and `tmp/out.wav`. The WAV sample rates stay fixed for the recording session, even if the live device or client changes rates.

To use the Windows driver modes from the original package, set VC_PORTAUDIO_PATH to its _internal\_sounddevice_data\portaudio-binaries\libportaudio64bit-asio.dll. The desktop then shows the PortAudio device list, WASAPI exclusive mode, and ASIO channel selectors. PortAudio duplex requires a common rate for the microphone and main output. The monitor can use a separate rate. A supported ASIO driver has to be installed for ASIO devices to appear. The default Windows audio path uses CPAL.

Live capture keeps the newest complete block when inference falls behind, then resets conversion history across the gap. PortAudio uses the device's callback buffer size independently of the conversion chunk size.

The pitch picker accepts the original Torch ZIP or SafeTensors checkpoints and the matching ONNX models for CREPE Tiny, CREPE Full, RMVPE, and FCPE. VC_MODEL_DIR and VC_SETTINGS_PATH override model_dir and stored_setting.json. Existing RVC slot directories with params.json can be reused. VC_SAMPLE_MODE selects a source sample preset. Leaving it unset only loads the production catalog.

### CLI

~~~powershell
cargo run --locked -- --server-only --model 'C:\Models\voice.pth' --index 'C:\Models\voice.index'
cargo run --locked -- --model 'C:\Models\voice.pth' --export-onnx 'C:\Models\voice.onnx'
cargo run --locked -- --model 'C:\Models\rmvpe.pt' --export-pitch-onnx 'C:\Models\rmvpe.onnx'
cargo run --locked -- --merge 'C:\Models\merged.pth' 'C:\Models\a.pth' 3 'C:\Models\b.safetensors' 1
~~~

Merge weights are normalized. Use a .safetensors destination for SafeTensors output. The Rust encoder and decoder generate ONNX graphs directly from typed checkpoint weights.

The FAISS reader supports little-endian Flat, PQ, SQ, IVF-Flat, IVF-PQ, and IVF-SQ with L2 or inner-product metrics. IVF indexes need a flat coarse quantizer. For an on-disk index, place the data file named in the index beside the .index file. Desktop installs automatically copy the pair into the model slot. The app reconstructs and holds the vectors in memory, with a 1 GiB limit on decoded vectors. [FAISS serialization](https://github.com/facebookresearch/faiss/blob/v1.12.0/faiss/impl/index_write.cpp).

## Client API

The app listens on 127.0.0.1:18888. Use --port to choose a different port. VC_ALLOWED_ORIGIN permits one additional exact browser origin. The legacy audio client can use PCM16 MessagePack over REST /test or Socket.IO namespace /test. Device streams publish server_stats on that namespace.

Model and configuration routes include /info, /edition, /version, /api/hello, /stream, /upload_file, /load_model, /update_settings, /onnx, /merge_model, /update_model_default, /update_model_info, and /upload_model_assets. Slot assets are served from /model_dir and generated WAVs and merges from /tmp. The management routes accept multipart and URL-encoded forms where the source accepts forms. Multipart is required for file uploads.

When installing an on-disk FAISS index via /load_model, upload the companion data file and include it as `kind: "rvcIndexData"` alongside `rvcIndex` in the `files` array. Keep the companion file's original basename.

## macOS, Linux, and headless deployments

The CI matrix builds Windows x64, Linux x64, and macOS for Intel and Apple Silicon. On Debian or Ubuntu, install `libasound2-dev libudev-dev libxkbcommon-dev libwayland-dev pkg-config` before building. Linux can use CPU, CUDA, or ROCm builds of ONNX Runtime. ROCm requires a runtime that includes the ROCm execution provider. [ONNX Runtime installation](https://onnxruntime.ai/docs/install/). [ROCm provider support](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html).

macOS uses Core Audio for desktop audio. Set ORT_DYLIB_PATH to an ONNX Runtime 1.20 or later macOS library with CoreML support and choose **CoreML** or launch with `--backend coreml`. Apple Silicon defaults to CoreML when the provider is present. Choose **CPU** or use `--backend cpu` to select CPU explicitly. The legacy GPU ID `-1` selects the host default. [CoreML execution provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html).

Headless mode works with a local browser client or an SSH forward. Launch the server on its default loopback port and forward 18888 to that host. A Dockerfile is included for Linux headless deployments with a mounted runtime and model directory. The headless notebook has build and launch cells for Colab and Kaggle.

~~~bash
docker build -t vc-rust .
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -v "$PWD:/data" -e ORT_DYLIB_PATH=/data/runtime/libonnxruntime.so \
  vc-rust --server-only --model /data/voice.pth
~~~

## Verification and compatibility

Windows smoke tests loaded the supplied Poru, Karu, and Evalia checkpoints with their matching FAISS indexes on CPU, CUDA, and DirectML respectively. The legacy REST and Socket.IO clients exchanged converted PCM16. Management tests verified slot persistence, ONNX export, a weighted PyTorch merge, and input/output WAV recordings. CPU conversion took longer than real time on the tested machine. Physical audio routing, CoreML, Linux, and ROCm still require device or platform validation. The checkpoint reader supports PyTorch ZIP, legacy PyTorch stream files, and SafeTensors. FAISS graph, pre-transform, and FastScan index types still require a compatible Flat, PQ, or SQ export.

Retrieval results were compared with FAISS across 27 cases. A compressed IVF-PQ index built from the supplied Poru features also passed end-to-end conversion. The legacy API installed the separate-data version and rejected missing or truncated data files. The installed slot restored after restart.
