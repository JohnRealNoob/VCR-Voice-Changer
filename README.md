# Voice Changer for Windows

VC-RUST is a native desktop port of the local Voice Changer checkout at source revision `2d71b8e78c57a2895dd1e2460f93ebc851b22873`. The desktop app uses system audio devices and runs RVC inference through ONNX Runtime. Its loopback server also accepts the source client's MessagePack PCM16 stream over REST and Socket.IO.

## Run on Windows

Build with Rust 1.96 and the MSVC toolchain. Use a 64-bit ONNX Runtime build that supports API 24 or later. CUDA and DirectML require the corresponding ONNX Runtime build and its dependencies. [ONNX Runtime installation](https://onnxruntime.ai/docs/install/).

```powershell
$Source = 'C:\Users\nuttj\Projects\voice-changer\dist\windows-cuda\MMVCServerSIO'
$env:ORT_DYLIB_PATH = Join-Path $Source '_internal\onnxruntime\capi\onnxruntime.dll'
$env:VC_CONTENTVEC_PATH = Join-Path $Source 'pretrain\content_vec_500.onnx'
$env:VC_PITCH_PATH = Join-Path $Source 'pretrain\rmvpe.onnx'
cargo run --release --locked
```

Choose an exported RVC ONNX voice and load it. The pitch selector accepts RMVPE, FCPE, and CREPE ONNX models. Add the voice's matching FAISS index to use feature retrieval, then adjust **Index mix**. Select the microphone and output before starting. Pass-through is available for checking audio routing without model files.

To use the source checkout's CUDA runtime, add its packaged CUDA and cuDNN DLL directory to the process path before starting the app. For DirectML, set `ORT_DYLIB_PATH` to a DirectML-enabled runtime with its companion DLLs available.

```powershell
$env:PATH = (Join-Path $Source '_internal\torch\lib') + ';' + $env:PATH
cargo run --release --locked -- --backend cuda
```

The FAISS reader supports 64-bit little-endian Flat L2 and IVF-Flat L2 indexes with a Flat L2 quantizer and in-memory inverted lists. The Rust search uses the index's stored probe count and the same eight-neighbor inverse-square weighting as the source pipeline. [FAISS index serialization](https://github.com/facebookresearch/faiss/blob/v1.12.0/faiss/impl/index_write.cpp).

Set `VC_INFERENCE_THREADS` to tune CPU worker count for your hardware. Each inference session defaults to up to four workers.

## Client API

The desktop app listens on `127.0.0.1:18888`. Use `--server-only` for a headless instance or `--port` to select a different port. Loopback browser origins are accepted. Set `VC_ALLOWED_ORIGIN` to a trusted exact browser origin when serving an existing client from another host.

```powershell
cargo run --locked -- --server-only --model 'C:\Models\voice.onnx' --index 'C:\Models\added_voice.index'
```

Implemented client routes include `/api/hello`, `/info`, `/edition`, `/version`, `/stream`, `/test`, `/upload_file`, `/load_model`, and the supported subset of `/update_settings`. Socket.IO uses the `/test` namespace and the MessagePack parser. The same conversion state is shared by the native audio stream and the client API, with one active owner at a time.

## Port status

This is the first Windows milestone. Full parity still requires direct PyTorch `.pth` and SafeTensors inference, model merging and ONNX export, PyTorch pitch extractors, persistent slots and settings, sample downloads, remaining management endpoints and statistics, audio recording and monitoring, and the source's remaining platforms and deployment workflows.
