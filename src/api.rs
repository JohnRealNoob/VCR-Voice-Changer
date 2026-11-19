use std::{
    io,
    net::SocketAddr,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Multipart, Request, State},
    http::{Method, StatusCode, Uri, header, uri::Authority},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use serde_bytes::ByteBuf;
use serde_json::{Value, json};
use socketioxide::{
    ParserConfig, SocketIo,
    extract::{Data, SocketRef},
};
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

use crate::engine::{Converted, SharedEngine, Source, StreamError};

#[derive(Deserialize)]
struct AudioRequest(f64, ByteBuf, #[serde(default)] Option<String>);

#[derive(Serialize)]
struct AudioResponse {
    error: bool,
    audio: ByteBuf,
    perf: [f64; 3],
    vol: f32,
    ping: i64,
    #[serde(rename = "sendTimestamp")]
    send_timestamp: i64,
}

static AUDIO_QUEUE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn time_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn ping(received: i64, sent: f64) -> i64 {
    received.saturating_sub(sent.round() as i64)
}

async fn convert(
    engine: SharedEngine,
    bytes: ByteBuf,
    stream_id: Option<String>,
    default_source: Source,
) -> Result<Converted, StreamError> {
    if bytes.len() > 192_000 * 2 || !bytes.len().is_multiple_of(2) {
        return Err(("Exception", "Invalid PCM16 block size.".into()));
    }
    let source = match stream_id {
        Some(id) => Source::Browser(
            Uuid::parse_str(&id)
                .map_err(|_| ("STREAM_INACTIVE", "Invalid stream identifier.".into()))?,
        ),
        None => default_source,
    };
    let turn = AUDIO_QUEUE.lock().await;
    tokio::task::spawn_blocking(move || {
        let _turn = turn;
        let samples: Vec<_> = bytes
            .chunks_exact(2)
            .map(|sample| f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0)
            .collect();
        engine.lock().unwrap().convert(source, &samples, None)
    })
    .await
    .map_err(|error| ("Exception", error.to_string()))?
}

fn pcm16(samples: Vec<f32>) -> ByteBuf {
    let bytes = samples
        .into_iter()
        .flat_map(|sample| ((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect::<Vec<_>>();
    ByteBuf::from(bytes)
}

fn msgpack(value: &impl Serialize) -> Response {
    match rmp_serde::to_vec_named(value) {
        Ok(bytes) => ([(header::CONTENT_TYPE, "application/octet-stream")], bytes).into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

async fn rest_audio(State(engine): State<SharedEngine>, bytes: Bytes) -> Response {
    let received = time_ms();
    let Ok(AudioRequest(timestamp, audio, stream)) = rmp_serde::from_slice(&bytes) else {
        return msgpack(&json!({"error": true, "timestamp": 0, "details": {
            "code": "GENERIC_REST_SERVER_ERROR", "message": "Invalid audio packet."
        }}));
    };
    if !timestamp.is_finite() {
        return msgpack(&json!({"error": true, "timestamp": 0, "details": {
            "code": "GENERIC_REST_SERVER_ERROR", "message": "Invalid audio timestamp."
        }}));
    }
    match convert(engine, audio, stream, Source::Rest).await {
        Ok(result) => msgpack(&AudioResponse {
            error: false,
            audio: pcm16(result.samples),
            perf: result.performance,
            vol: result.volume,
            ping: ping(received, timestamp),
            send_timestamp: time_ms(),
        }),
        Err((code, message)) => {
            msgpack(&json!({"error": true, "details": {"code": code, "message": message}}))
        }
    }
}

async fn set_stream(State(engine): State<SharedEngine>, form: Multipart) -> Response {
    let result = async {
        let fields = fields(form).await?;
        let stream = Uuid::parse_str(field(&fields, "stream_id")?)?;
        let active = match field(&fields, "active")? {
            "true" | "1" => true,
            "false" | "0" => false,
            _ => anyhow::bail!("Invalid active flag"),
        };
        Ok::<_, anyhow::Error>(engine.lock().unwrap().set_browser_stream(stream, active))
    }
    .await;
    match result {
        Ok(true) => Json(json!({"status": "OK"})).into_response(),
        Ok(false) => (
            StatusCode::CONFLICT,
            Json(json!({"detail": "Another stream is using voice conversion."})),
        )
            .into_response(),
        Err(error) => bad_request(error),
    }
}

async fn info(State(engine): State<SharedEngine>) -> Json<Value> {
    Json(engine.lock().unwrap().info())
}

async fn settings(State(engine): State<SharedEngine>, form: Multipart) -> Response {
    let result = async {
        let fields = fields(form).await?;
        let key = field(&fields, "key")?;
        let value = field(&fields, "val")?;
        if key == "modelSlotIndex" {
            let slot = value.parse::<u32>()?;
            let (paths, backend) = {
                let state = engine.lock().unwrap();
                (
                    state
                        .slots
                        .get(&slot)
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("Model slot {slot} is empty"))?,
                    state.backend,
                )
            };
            let model = tokio::task::spawn_blocking({
                let paths = paths.clone();
                move || paths.open(backend)
            })
            .await??;
            engine
                .lock()
                .unwrap()
                .change_model(paths, backend, model, Some(slot));
        } else {
            engine.lock().unwrap().update(key, value)?;
        }
        Ok::<_, anyhow::Error>(engine.lock().unwrap().info())
    }
    .await;
    match result {
        Ok(info) => Json(info).into_response(),
        Err(error) => bad_request(error),
    }
}

async fn fields(mut form: Multipart) -> anyhow::Result<Vec<(String, String)>> {
    let mut fields = Vec::new();
    while let Some(field) = form.next_field().await? {
        let name = field.name().unwrap_or_default().to_owned();
        fields.push((name, field.text().await?));
    }
    Ok(fields)
}

fn field<'a>(fields: &'a [(String, String)], name: &str) -> anyhow::Result<&'a str> {
    fields
        .iter()
        .find_map(|(key, value)| (key == name).then_some(value.as_str()))
        .ok_or_else(|| anyhow::anyhow!("Missing form field: {name}"))
}

fn bad_request(error: anyhow::Error) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"status": "error", "message": error.to_string()})),
    )
        .into_response()
}

fn filename(path: &str) -> anyhow::Result<&str> {
    let name = path.rsplit(['/', '\\']).next().unwrap_or_default();
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&stem.as_str())
        || (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.chars().count() == 4;
    anyhow::ensure!(
        !name.is_empty()
            && !name.ends_with(['.', ' '])
            && !reserved
            && name.encode_utf16().count() <= 240
            && !name
                .chars()
                .any(|character| character.is_control() || "<>:\"|?*".contains(character)),
        "Invalid file name"
    );
    Ok(name)
}

async fn upload(mut form: Multipart) -> Response {
    let folder = Path::new("uploads");
    let temporary = folder.join(format!(".upload-{}", Uuid::new_v4()));
    let result = async {
        tokio::fs::create_dir_all(folder).await?;
        let mut name = None;
        let mut wrote_file = false;
        while let Some(mut part) = form.next_field().await? {
            match part.name() {
                Some("filename") => name = Some(part.text().await?),
                Some("file") => {
                    anyhow::ensure!(!wrote_file, "Expected a single upload");
                    let mut file = tokio::fs::OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(&temporary)
                        .await?;
                    while let Some(chunk) = part.chunk().await? {
                        file.write_all(&chunk).await?;
                    }
                    file.flush().await?;
                    wrote_file = true;
                }
                _ => {}
            }
        }
        let name = filename(
            name.as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing filename"))?,
        )?;
        anyhow::ensure!(wrote_file, "Missing file");
        tokio::fs::rename(&temporary, folder.join(name)).await?;
        Ok::<_, anyhow::Error>(Json(
            json!({"status": "OK", "msg": format!("Uploaded {name}")}),
        ))
    }
    .await;
    match result {
        Ok(response) => response.into_response(),
        Err(error) => {
            let _ = tokio::fs::remove_file(temporary).await;
            bad_request(error)
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LoadParams {
    slot: u32,
    #[serde(default)]
    is_sample_mode: bool,
    files: Vec<UploadFile>,
}

#[derive(Deserialize)]
struct UploadFile {
    kind: String,
    name: String,
}

async fn load_model(State(engine): State<SharedEngine>, form: Multipart) -> Response {
    let result = async {
        let fields = fields(form).await?;
        let params: LoadParams = serde_json::from_str(field(&fields, "params")?)?;
        anyhow::ensure!(params.slot < 20, "Model slot is out of range");
        anyhow::ensure!(
            !params.is_sample_mode,
            "Sample model downloads are unavailable"
        );
        let voice = params
            .files
            .iter()
            .find(|file| file.kind == "rvcModel")
            .ok_or_else(|| anyhow::anyhow!("Missing RVC model file"))?;
        let voice = Path::new("uploads").join(filename(&voice.name)?);
        let index = params
            .files
            .iter()
            .find(|file| file.kind == "rvcIndex")
            .map(|file| filename(&file.name).map(|name| Path::new("uploads").join(name)))
            .transpose()?;
        let (mut paths, backend) = {
            let state = engine.lock().unwrap();
            let paths = state.paths.clone().unwrap_or_default();
            (paths, state.backend)
        };
        paths.voice = voice;
        paths.index = index;
        let model = tokio::task::spawn_blocking({
            let paths = paths.clone();
            move || paths.open(backend)
        })
        .await??;
        let mut state = engine.lock().unwrap();
        state.slots.insert(params.slot, paths.clone());
        state.change_model(paths, backend, model, Some(params.slot));
        Ok::<_, anyhow::Error>(state.info())
    }
    .await;
    match result {
        Ok(info) => Json(info).into_response(),
        Err(error) => bad_request(error),
    }
}

pub fn router(engine: SharedEngine) -> Router {
    let (layer, io) = SocketIo::builder()
        .with_parser(ParserConfig::msgpack())
        .max_payload(512 * 1024)
        .build_layer();
    let socket_engine = engine.clone();
    io.ns("/test", async move |socket: SocketRef| {
        let engine = socket_engine.clone();
        socket.on(
            "request_message",
            move |socket: SocketRef, Data((request,)): Data<(AudioRequest,)>| {
                let engine = engine.clone();
                async move {
                    let AudioRequest(timestamp, audio, stream) = request;
                    if !timestamp.is_finite() {
                        let _ = socket.emit("error", &(("Exception", "Invalid audio timestamp."),));
                        return;
                    }
                    let received = time_ms();
                    let source = Source::Socket(socket.id.to_string());
                    match convert(engine, audio, stream.clone(), source).await {
                        Ok(result) => {
                            let payload = (
                                time_ms(),
                                pcm16(result.samples),
                                ping(received, timestamp),
                                result.volume,
                                result.performance,
                                stream,
                            );
                            let _ = socket.emit("response", &(payload,));
                        }
                        Err(error) => {
                            let _ = socket.emit("error", &(error,));
                        }
                    }
                }
            },
        );
    });

    Router::new()
        .route(
            "/api/hello",
            get(|| async { Json(json!({"result": "Index"})) }),
        )
        .route("/info", get(info))
        .route("/edition", get(|| async { "rust" }))
        .route("/version", get(|| async { env!("CARGO_PKG_VERSION") }))
        .route("/stream", post(set_stream))
        .route("/test", post(rest_audio))
        .route("/update_settings", post(settings))
        .route(
            "/upload_file",
            post(upload).layer(DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route("/load_model", post(load_model))
        .with_state(engine)
        .layer(layer)
        .layer(middleware::from_fn(compatible_origin))
}

async fn compatible_origin(request: Request, next: Next) -> Response {
    let host = request
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<Authority>().ok());
    if !host.is_some_and(|host| is_loopback(host.host())) {
        return StatusCode::FORBIDDEN.into_response();
    }

    let origin = request.headers().get(header::ORIGIN).cloned();
    if let Some(origin) = &origin {
        let allowed = origin.to_str().is_ok_and(|origin| {
            let local = origin.parse::<Uri>().is_ok_and(|uri| {
                matches!(uri.scheme_str(), Some("http" | "https"))
                    && uri.host().is_some_and(is_loopback)
                    && uri.path() == "/"
                    && uri.query().is_none()
            });
            local || std::env::var("VC_ALLOWED_ORIGIN").is_ok_and(|allowed| allowed == origin)
        });
        if !allowed {
            return StatusCode::FORBIDDEN.into_response();
        }
    }

    let mut response = if request.method() == Method::OPTIONS && origin.is_some() {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(request).await
    };
    if let Some(origin) = origin {
        let headers = response.headers_mut();
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            "GET, POST, OPTIONS".parse().unwrap(),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            "content-type, accept".parse().unwrap(),
        );
        headers.append(header::VARY, "Origin".parse().unwrap());
    }
    response
}

fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]"
}

pub async fn serve(engine: SharedEngine, address: SocketAddr) -> io::Result<()> {
    let listener = tokio::net::TcpListener::bind(address).await?;
    axum::serve(listener, router(engine)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_legacy_browser_timestamps_and_optional_stream_ids() {
        let bytes = rmp_serde::to_vec(&(1_799_999_999_999_f64, ByteBuf::from(vec![1, 2]))).unwrap();
        let AudioRequest(timestamp, audio, stream) = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(timestamp, 1_799_999_999_999_f64);
        assert_eq!(&*audio, &[1, 2]);
        assert_eq!(stream, None);

        let bytes = rmp_serde::to_vec(&(1_799_999_999_999_i64, ByteBuf::new(), "stream")).unwrap();
        let AudioRequest(timestamp, _, stream) = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(timestamp, 1_799_999_999_999_f64);
        assert_eq!(stream.as_deref(), Some("stream"));
    }
}
