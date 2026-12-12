use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

use serde_json::{Value, json};

/// 默认本地 CDP 端口（与 Chrome 9222 / Node 9229 / Twenty 3000 错开）。
pub const DEFAULT_CDP_PORT: u16 = 19320;

/// CDP 回包类型（JSON 或原始 PNG 二进制）。
pub(crate) enum CdpReply {
    Json(Value),
    Png(Vec<u8>),
    Error(u16, String),
}

/// 发往引擎主线程 `<TutorPlayer>` 的结构化控制/观测命令。
pub(crate) enum CdpCommand {
    Version,
    Inspect {
        view: Option<String>,
    },
    Screenshot {
        view: Option<String>,
        scale: f32,
        out_path: Option<String>,
    },
    Snapshot {
        view: Option<String>,
        scale: f32,
        out_png: Option<String>,
        out_json: Option<String>,
    },
    LessonOpen {
        path: Option<String>,
        source: Option<String>,
    },
    SimPause,
    SimResume,
    SimReset,
    SimStep {
        steps: usize,
        dt_ms: f64,
        view: Option<String>,
    },
    StateSet {
        values: Vec<(String, f64)>,
    },
    CameraSet {
        view: Option<String>,
        preset: Option<String>,
        yaw_deg: Option<f64>,
        pitch_deg: Option<f64>,
        zoom: Option<f64>,
    },
    LoupeSet {
        view: Option<String>,
        focus: [f64; 2],
        zoom: f64,
        pinned: bool,
    },
    LoupeClose {
        view: Option<String>,
    },
    InstrumentSet {
        view: Option<String>,
        open: Option<bool>,
        paused: Option<bool>,
        speed: Option<f64>,
        step_once: bool,
        reset_sim: bool,
    },
}

pub(crate) struct PendingCdpRequest {
    pub(crate) command: CdpCommand,
    pub(crate) reply: mpsc::SyncSender<CdpReply>,
}

struct CdpHub {
    port: u16,
    queue: Mutex<VecDeque<PendingCdpRequest>>,
}

static CDP_HUB: OnceLock<Arc<CdpHub>> = OnceLock::new();

/// 解析生效端口：读取 `TUTOR_CDP_PORT`（`0` 表示关闭），默认 `19320`。
pub fn configured_port() -> u16 {
    std::env::var("TUTOR_CDP_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(DEFAULT_CDP_PORT)
}

/// 幂等启动本地 `127.0.0.1:<port>` CDP 监听线程（仅首次挂载 `<TutorPlayer>` 时绑定一次）。
pub fn ensure_server_started() -> Option<u16> {
    let port = configured_port();
    if port == 0 {
        return None;
    }
    let hub = CDP_HUB.get_or_init(|| {
        let hub = Arc::new(CdpHub {
            port,
            queue: Mutex::new(VecDeque::new()),
        });
        let bg = Arc::clone(&hub);
        let _ = std::thread::Builder::new()
            .name("tutor-cdp".into())
            .spawn(move || run_server(bg));
        hub
    });
    Some(hub.port)
}

/// 供 `<TutorPlayer>` 在引擎主线程每帧无阻塞拉取待处理 CDP 命令。
pub(crate) fn drain_pending() -> Vec<PendingCdpRequest> {
    let Some(hub) = CDP_HUB.get() else {
        return Vec::new();
    };
    let Ok(mut q) = hub.queue.lock() else {
        return Vec::new();
    };
    q.drain(..).collect()
}

fn run_server(hub: Arc<CdpHub>) {
    let addr = format!("127.0.0.1:{}", hub.port);
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[tutor-cdp] failed to bind {addr}: {e}");
            return;
        }
    };
    eprintln!("[tutor-cdp] listening on http://{addr}");
    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let hub_conn = Arc::clone(&hub);
        let _ = std::thread::spawn(move || handle_connection(stream, hub_conn));
    }
}

fn handle_connection(mut stream: TcpStream, hub: Arc<CdpHub>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let Some((method, target, body)) = read_http_request(&mut stream) else {
        return;
    };
    let (path, query) = target.split_once('?').unwrap_or((target.as_str(), ""));
    let cmd = match parse_route(&method, path, query, &body) {
        Ok(c) => c,
        Err((code, msg)) => {
            write_http_json(&mut stream, code, &json!({ "ok": false, "error": msg }));
            return;
        }
    };

    let (tx, rx) = mpsc::sync_channel::<CdpReply>(1);
    if let Ok(mut q) = hub.queue.lock() {
        q.push_back(PendingCdpRequest {
            command: cmd,
            reply: tx,
        });
    } else {
        write_http_json(
            &mut stream,
            500,
            &json!({ "ok": false, "error": "cdp queue lock poisoned" }),
        );
        return;
    }

    match rx.recv_timeout(Duration::from_secs(20)) {
        Ok(CdpReply::Json(val)) => write_http_json(&mut stream, 200, &val),
        Ok(CdpReply::Png(bytes)) => write_http_png(&mut stream, &bytes),
        Ok(CdpReply::Error(code, msg)) => {
            write_http_json(&mut stream, code, &json!({ "ok": false, "error": msg }))
        }
        Err(_) => write_http_json(
            &mut stream,
            504,
            &json!({ "ok": false, "error": "timeout waiting for TutorPlayer engine thread" }),
        ),
    }
}

fn parse_route(
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
) -> Result<CdpCommand, (u16, String)> {
    let q = parse_query(query);
    match (method, path) {
        ("GET", "/json/version") | ("GET", "/version") => Ok(CdpCommand::Version),
        ("GET", "/inspect") => Ok(CdpCommand::Inspect {
            view: q.get("view").cloned(),
        }),
        ("GET", "/screenshot") => Ok(CdpCommand::Screenshot {
            view: q.get("view").cloned(),
            scale: q
                .get("scale")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(2.0)
                .clamp(0.5, 4.0),
            out_path: q.get("out").cloned(),
        }),
        ("POST", "/cdp") => {
            let v: Value = serde_json::from_slice(body)
                .map_err(|e| (400, format!("invalid JSON body: {e}")))?;
            let rpc_method = v
                .get("method")
                .and_then(Value::as_str)
                .ok_or_else(|| (400, "missing 'method' string".to_owned()))?;
            let params = v.get("params").cloned().unwrap_or_else(|| json!({}));
            parse_cdp_rpc(rpc_method, &params)
        }
        _ => Err((
            404,
            format!(
                "unknown route {method} {path}; use GET /json/version, GET /inspect, GET /screenshot, POST /cdp"
            ),
        )),
    }
}

fn parse_cdp_rpc(method: &str, params: &Value) -> Result<CdpCommand, (u16, String)> {
    let opt_str = |k: &str| params.get(k).and_then(Value::as_str).map(ToOwned::to_owned);
    let opt_f64 = |k: &str| params.get(k).and_then(Value::as_f64);
    match method {
        "Target.info" => Ok(CdpCommand::Version),
        "Lesson.open" => Ok(CdpCommand::LessonOpen {
            path: opt_str("path"),
            source: opt_str("source"),
        }),
        "Sim.pause" => Ok(CdpCommand::SimPause),
        "Sim.resume" => Ok(CdpCommand::SimResume),
        "Sim.reset" => Ok(CdpCommand::SimReset),
        "Sim.step" => Ok(CdpCommand::SimStep {
            steps: params
                .get("steps")
                .and_then(Value::as_u64)
                .unwrap_or(1)
                .clamp(0, 600) as usize,
            dt_ms: opt_f64("dt_ms").unwrap_or(25.0).clamp(1.0, 100.0),
            view: opt_str("view"),
        }),
        "State.set" => {
            let obj = params
                .get("values")
                .and_then(Value::as_object)
                .or_else(|| params.as_object())
                .ok_or_else(|| (400, "State.set expects object of numeric values".to_owned()))?;
            let mut values = Vec::new();
            for (k, v) in obj {
                if let Some(num) = v.as_f64() {
                    values.push((k.clone(), num));
                }
            }
            Ok(CdpCommand::StateSet { values })
        }
        "Camera.set" => Ok(CdpCommand::CameraSet {
            view: opt_str("view"),
            preset: opt_str("preset"),
            yaw_deg: opt_f64("yaw_deg"),
            pitch_deg: opt_f64("pitch_deg"),
            zoom: opt_f64("zoom"),
        }),
        "Loupe.set" => {
            let focus_arr = params
                .get("focus")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]))
                .unwrap_or([0.5, 0.5]);
            Ok(CdpCommand::LoupeSet {
                view: opt_str("view"),
                focus: focus_arr,
                zoom: opt_f64("zoom").unwrap_or(4.0).clamp(2.0, 12.0),
                pinned: params
                    .get("pinned")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            })
        }
        "Loupe.close" => Ok(CdpCommand::LoupeClose {
            view: opt_str("view"),
        }),
        "Instrument.set" => Ok(CdpCommand::InstrumentSet {
            view: opt_str("view"),
            open: params.get("open").and_then(Value::as_bool),
            paused: params.get("paused").and_then(Value::as_bool),
            speed: opt_f64("speed"),
            step_once: params
                .get("step_once")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            reset_sim: params
                .get("reset_sim")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }),
        "Inspect.report" => Ok(CdpCommand::Inspect {
            view: opt_str("view"),
        }),
        "Inspect.snapshot" => Ok(CdpCommand::Snapshot {
            view: opt_str("view"),
            scale: opt_f64("scale").unwrap_or(2.0).clamp(0.5, 4.0) as f32,
            out_png: opt_str("out_png"),
            out_json: opt_str("out_json"),
        }),
        other => Err((400, format!("unknown CDP method '{other}'"))),
    }
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut content_len = 0usize;

    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let head_str = String::from_utf8_lossy(&buf[..pos]);
            for line in head_str.lines().skip(1) {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse::<usize>().unwrap_or(0);
                }
            }
        }
        if let Some(end) = header_end
            && buf.len() >= end + content_len
        {
            break;
        }
        if buf.len() > 4 * 1024 * 1024 {
            return None;
        }
    }

    let end = header_end?;
    let head_str = String::from_utf8_lossy(&buf[..end - 4]);
    let mut first = head_str.lines().next()?.split_whitespace();
    let method = first.next()?.to_owned();
    let target = first.next()?.to_owned();
    let body = buf[end..buf.len().min(end + content_len)].to_vec();
    Some((method, target, body))
}

fn parse_query(query: &str) -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            out.insert(pct_decode(k), pct_decode(v));
        }
    }
    out
}

fn pct_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
                && let Ok(v) = u8::from_str_radix(hex, 16)
            {
                out.push(v);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn write_http_json(stream: &mut TcpStream, status: u16, val: &Value) {
    let body = serde_json::to_vec_pretty(val).unwrap_or_else(|_| b"{}".to_vec());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        504 => "Gateway Timeout",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&body);
}

fn write_http_png(stream: &mut TcpStream, bytes: &[u8]) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(bytes);
}
