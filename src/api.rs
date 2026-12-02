use std::{
    io,
    net::SocketAddr,
    path::Path,
    sync::atomic::{AtomicI64, Ordering},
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

use crate::engine::{Converted, SharedEngine, Source, Stats, StreamError};

#[derive(Deserialize)]
struct AudioRequest(f64, ByteBuf, #[serde(default)] Option<String>);

#[derive(Serialize)]
struct AudioResponse {
    error: bool,
    audio: ByteBuf,
    perf: [f64; 3],
    vol: f32,
    ping: f64,
    #[serde(rename = "sendTimestamp")]
    send_timestamp: i64,
}

static AUDIO_QUEUE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static LAST_ACTIVITY_MS: AtomicI64 = AtomicI64::new(0);

fn touch_activity() {
    LAST_ACTIVITY_MS.store(time_ms(), Ordering::Relaxed);
}

fn idle_seconds() -> u64 {
    let last = LAST_ACTIVITY_MS.load(Ordering::Relaxed);
    if last <= 0 {
        return 0;
    }
    let elapsed_ms = (time_ms() - last).max(0) as u64;
    elapsed_ms / 1000
}

fn time_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn ping(received: i64, sent: f64) -> f64 {
    received as f64 - sent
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
    touch_activity();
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

async fn set_stream(State(engine): State<SharedEngine>, request: Request) -> Response {
    let result = async {
        let fields = fields(request).await?;
        let stream = Uuid::parse_str(field(&fields, "stream_id")?)?;
        let active = match field(&fields, "active")? {
            "true" | "1" => true,
            "false" | "0" => false,
            _ => anyhow::bail!("Invalid active flag"),
        };
        Ok::<_, anyhow::Error>(
            tokio::task::spawn_blocking(move || {
                engine.lock().unwrap().set_browser_stream(stream, active)
            })
            .await?,
        )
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

async fn info(State(engine): State<SharedEngine>) -> Result<Json<Value>, StatusCode> {
    tokio::task::spawn_blocking(move || Json(engine.lock().unwrap().info()))
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

pub async fn fields(request: Request) -> anyhow::Result<Vec<(String, String)>> {
    use axum::extract::FromRequest;
    let urlencoded = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value.split(';').next().is_some_and(|mime| {
                mime.trim()
                    .eq_ignore_ascii_case("application/x-www-form-urlencoded")
            })
        });
    if urlencoded {
        let bytes = Bytes::from_request(request, &()).await?;
        return Ok(serde_urlencoded::from_bytes(&bytes)?);
    }
    let mut multipart = Multipart::from_request(request, &()).await?;
    let mut fields = Vec::new();
    while let Some(field) = multipart.next_field().await? {
        let name = field.name().unwrap_or_default().to_owned();
        fields.push((name, field.text().await?));
    }
    Ok(fields)
}

pub fn field<'a>(fields: &'a [(String, String)], name: &str) -> anyhow::Result<&'a str> {
    fields
        .iter()
        .find_map(|(key, value)| (key == name).then_some(value.as_str()))
        .ok_or_else(|| anyhow::anyhow!("Missing form field: {name}"))
}

pub fn bad_request(error: anyhow::Error) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"status": "error", "message": error.to_string()})),
    )
        .into_response()
}

pub fn filename(path: &str) -> anyhow::Result<&str> {
    let name = path.rsplit(['/', '\\']).next().unwrap_or_default();
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"].contains(&stem.as_str())
        || ((stem.starts_with("COM") || stem.starts_with("LPT"))
            && stem.len() == 4
            && stem.as_bytes()[3].is_ascii_digit());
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
        let from = temporary.clone();
        let to = folder.join(name);
        tokio::task::spawn_blocking(move || {
            let _guard = crate::management::MODEL_OPERATIONS.lock().unwrap();
            std::fs::rename(from, to)
        })
        .await??;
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

pub fn router(engine: SharedEngine) -> Router {
    let (layer, io) = SocketIo::builder()
        .with_parser(ParserConfig::msgpack())
        .max_payload(512 * 1024)
        .build_layer();
    let socket_engine = engine.clone();
    let local_stats = engine.lock().unwrap().local_stats.clone();
    let latest = std::sync::Arc::new(std::sync::Mutex::new(None));
    io.ns("/test", async move |socket: SocketRef| {
        let engine = socket_engine.clone();
        let mut statistics = local_stats.subscribe();
        let id = socket.id;
        *latest.lock().unwrap() = Some(id);
        let (disconnect, mut stopped) = tokio::sync::watch::channel(false);
        let disconnected = latest.clone();
        socket.on_disconnect(move || async move {
            let mut active = disconnected.lock().unwrap();
            if *active == Some(id) {
                *active = None;
            }
            let _ = disconnect.send(true);
        });
        tokio::spawn({
            let socket = socket.clone();
            let latest = latest.clone();
            async move {
                loop {
                    let item = tokio::select! {
                        _ = stopped.changed() => break,
                        item = statistics.recv() => item,
                    };
                    let item = match item {
                        Ok(value) => value,
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    };
                    if *latest.lock().unwrap() == Some(id) {
                        let result = match item {
                            Stats::Conversion(volume, timings) => {
                                socket.emit("server_stats", &((volume, timings),))
                            }
                            Stats::Error(error) => socket.emit("error", &(error,)),
                        };
                        if result.is_err() && !socket.connected() {
                            break;
                        }
                    }
                }
            }
        });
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
        .route(
            "/edition",
            get(|| async {
                tokio::fs::read_to_string("edition.txt")
                    .await
                    .unwrap_or_else(|_| "rust".into())
            }),
        )
        .route(
            "/version",
            get(|| async {
                tokio::fs::read_to_string("version.txt")
                    .await
                    .unwrap_or_else(|_| concat!("v", env!("CARGO_PKG_VERSION")).into())
            }),
        )
        .route(
            "/api/idle",
            get(|| async { Json(json!({"idleSeconds": idle_seconds()})) }),
        )
        .route("/stream", post(set_stream))
        .route("/test", post(rest_audio))
        .route("/update_settings", post(crate::management::settings))
        .route(
            "/upload_file",
            post(upload).layer(DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route("/load_model", post(crate::management::load))
        .route("/onnx", get(crate::management::export))
        .route("/merge_model", post(crate::management::merge))
        .route("/update_model_default", post(crate::management::defaults))
        .route("/update_model_info", post(crate::management::update_info))
        .route("/upload_model_assets", post(crate::management::asset))
        .route("/model_dir/{id}/{name}", get(crate::management::model_file))
        .route("/tmp/{name}", get(crate::management::tmp_file))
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

    #[test]
    fn validates_filenames_without_false_positive_device_blocks() {
        assert_eq!(filename("comp.pth").unwrap(), "comp.pth");
        assert_eq!(filename("comb.index").unwrap(), "comb.index");
        assert!(filename("COM1.pth").is_err());
        assert!(filename("lpt9.onnx").is_err());
        assert!(filename("nul.pth").is_err());
        assert!(filename("bad.. ").is_err());
    }
}
