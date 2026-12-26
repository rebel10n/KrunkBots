//! Pure-Rust Headless Chrome CDP driver (zero Python, zero npm/npx).

use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tungstenite::Message;

const CHROME_CANDIDATES: &[&str] = &[
    "/opt/google/chrome/chrome",
    "/home/dev/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome",
];

#[derive(Debug, Clone, Serialize)]
pub struct CdpPageMetrics {
    pub url: String,
    pub ok: bool,
    pub error: Option<String>,
    pub ttfb_ms: f64,
    pub dom_content_loaded_ms: f64,
    pub load_ms: f64,
    pub wire_bytes: u64,
    pub decoded_bytes: u64,
    pub wasm_decode_ms: f64,
    pub ncomp_used: bool,
    pub console_errors: Vec<String>,
    pub http_errors: Vec<String>,
}

fn find_chrome() -> Result<&'static str, String> {
    for p in CHROME_CANDIDATES {
        if std::path::Path::new(p).exists() {
            return Ok(p);
        }
    }
    Err("no headless Chrome/Chromium binary found".into())
}

fn pick_free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    l.local_addr().unwrap().port()
}

fn http_get_local(port: u16, path: &str) -> Result<String, String> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let out = Command::new("curl")
        .args(["-sS", "-m", "3", &url])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err("curl failed".into());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub struct ChromeSession {
    child: Child,
    port: u16,
    user_data_dir: String,
}

impl ChromeSession {
    pub fn start() -> Result<Self, String> {
        let bin = find_chrome()?;
        let port = pick_free_port();
        let user_data_dir = format!("/tmp/ql-chrome-{}", port);
        let _ = std::fs::remove_dir_all(&user_data_dir);
        let child = Command::new(bin)
            .args([
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--disable-sync",
                "--no-first-run",
                &format!("--remote-debugging-port={port}"),
                &format!("--user-data-dir={user_data_dir}"),
                "about:blank",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn chrome {bin}: {e}"))?;

        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if let Ok(body) = http_get_local(port, "/json/list") {
                if body.trim_start().starts_with('[') {
                    return Ok(Self {
                        child,
                        port,
                        user_data_dir,
                    });
                }
            }
            thread::sleep(Duration::from_millis(100));
        }
        Err("chrome remote-debugging-port did not come up in 15s".into())
    }

    fn get_page_ws_url(&self) -> Result<String, String> {
        let body = http_get_local(self.port, "/json/list")?;
        let arr: Vec<Value> = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        for item in &arr {
            if item.get("type").and_then(|v| v.as_str()) == Some("page") {
                if let Some(ws) = item.get("webSocketDebuggerUrl").and_then(|v| v.as_str()) {
                    return Ok(ws.to_string());
                }
            }
        }
        Err("no page target in /json/list".into())
    }

    pub fn measure_url(&self, url: &str, wait_expr: &str, timeout_ms: u64) -> CdpPageMetrics {
        match self.measure_url_inner(url, wait_expr, timeout_ms) {
            Ok(m) => m,
            Err(e) => CdpPageMetrics {
                url: url.to_string(),
                ok: false,
                error: Some(e),
                ttfb_ms: 0.0,
                dom_content_loaded_ms: 0.0,
                load_ms: 0.0,
                wire_bytes: 0,
                decoded_bytes: 0,
                wasm_decode_ms: 0.0,
                ncomp_used: false,
                console_errors: Vec::new(),
                http_errors: Vec::new(),
            },
        }
    }

    fn measure_url_inner(
        &self,
        url: &str,
        wait_expr: &str,
        timeout_ms: u64,
    ) -> Result<CdpPageMetrics, String> {
        let ws_url = self.get_page_ws_url()?;
        let (mut ws, _) = tungstenite::connect(&ws_url).map_err(|e| format!("ws connect: {e}"))?;
        if let tungstenite::stream::MaybeTlsStream::Plain(ref tcp) = ws.get_ref() {
            tcp.set_read_timeout(Some(Duration::from_millis(250))).ok();
        }

        let mut next_id = 1u64;
        let send_cmd = |ws: &mut tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<TcpStream>>,
                        id: &mut u64,
                        method: &str,
                        params: Value|
         -> Result<u64, String> {
            let cid = *id;
            *id += 1;
            let msg = json!({"id": cid, "method": method, "params": params}).to_string();
            ws.send(Message::Text(msg)).map_err(|e| e.to_string())?;
            Ok(cid)
        };

        send_cmd(&mut ws, &mut next_id, "Page.enable", json!({}))?;
        send_cmd(&mut ws, &mut next_id, "Network.enable", json!({}))?;
        send_cmd(&mut ws, &mut next_id, "Network.setCacheDisabled", json!({"cacheDisabled": true}))?;
        send_cmd(&mut ws, &mut next_id, "Runtime.enable", json!({}))?;
        send_cmd(&mut ws, &mut next_id, "Page.navigate", json!({"url": url}))?;

        let mut console_errors: Vec<String> = Vec::new();
        let mut http_errors: Vec<String> = Vec::new();
        let mut net_wire_bytes: u64 = 0;
        let mut loaded = false;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);

        while Instant::now() < deadline {
            match ws.read() {
                Ok(Message::Text(txt)) => {
                    if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                        if let Some(m) = v.get("method").and_then(|x| x.as_str()) {
                            match m {
                                "Page.loadEventFired" => {
                                    loaded = true;
                                }
                                "Network.loadingFinished" => {
                                    if let Some(n) = v
                                        .pointer("/params/encodedDataLength")
                                        .and_then(|x| x.as_f64())
                                    {
                                        if n > 0.0 {
                                            net_wire_bytes += n as u64;
                                        }
                                    }
                                }
                                "Network.responseReceived" => {
                                    let st = v
                                        .pointer("/params/response/status")
                                        .and_then(|x| x.as_i64())
                                        .unwrap_or(200);
                                    let rurl = v
                                        .pointer("/params/response/url")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("");
                                    if st >= 400 && !rurl.contains("favicon") {
                                        http_errors.push(format!("{st} {rurl}"));
                                    }
                                }
                                "Runtime.exceptionThrown" => {
                                    let desc = v
                                        .pointer("/params/exceptionDetails/exception/description")
                                        .and_then(|x| x.as_str())
                                        .or_else(|| {
                                            v.pointer("/params/exceptionDetails/text")
                                                .and_then(|x| x.as_str())
                                        })
                                        .unwrap_or("exception");
                                    console_errors.push(desc.to_string());
                                }
                                "Runtime.consoleAPICalled" => {
                                    let kind = v
                                        .pointer("/params/type")
                                        .and_then(|x| x.as_str())
                                        .unwrap_or("");
                                    if kind == "error" {
                                        let msg = v
                                            .pointer("/params/args/0/value")
                                            .and_then(|x| x.as_str())
                                            .or_else(|| {
                                                v.pointer("/params/args/0/description")
                                                    .and_then(|x| x.as_str())
                                            })
                                            .unwrap_or("console.error");
                                        console_errors.push(msg.to_string());
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Ok(_) => {}
                Err(tungstenite::Error::Io(_)) => {
                    if loaded {
                        // Poll wait_expr
                        let eval_id = send_cmd(
                            &mut ws,
                            &mut next_id,
                            "Runtime.evaluate",
                            json!({"expression": wait_expr, "returnByValue": true}),
                        )?;
                        let poll_end = Instant::now() + Duration::from_secs(2);
                        let mut ready = false;
                        while Instant::now() < poll_end {
                            if let Ok(Message::Text(txt)) = ws.read() {
                                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                    if v.get("id").and_then(|x| x.as_u64()) == Some(eval_id) {
                                        ready = v
                                            .pointer("/result/result/value")
                                            .and_then(|x| x.as_bool())
                                            .unwrap_or(false);
                                        break;
                                    }
                                }
                            }
                        }
                        if ready {
                            break;
                        }
                    }
                }
                Err(e) => return Err(format!("ws read: {e}")),
            }
        }

        let metrics_js = r#"(() => {
            const nav = performance.getEntriesByType('navigation')[0];
            const ttfb = nav ? (nav.responseStart - nav.requestStart) : 0;
            const dcl = nav ? (nav.domContentLoadedEventEnd - nav.startTime) : 0;
            const load = nav ? (nav.loadEventEnd - nav.startTime) : 0;
            const ql = window.__qlBenchResult || null;
            const kn = window.__knNcompStats || null;
            return {
                ttfb_ms: ttfb > 0 ? ttfb : (ql ? ql.ttfbMs : 0),
                dcl_ms: dcl,
                load_ms: (ql && ql.totalMs > 0) ? ql.totalMs : (load > 0 ? load : dcl),
                wire_bytes: ql ? ql.wireBytes : (kn ? kn.wireBytes : 0),
                decoded_bytes: ql ? ql.decodedBytes : (kn ? kn.decodedBytes : 0),
                wasm_decode_ms: ql ? ql.decodeMs : (kn ? kn.decodeMs : 0),
                ncomp_used: ql ? Boolean(ql.ncompUsed) : (kn ? Boolean(kn.used) : false),
            };
        })()"#;

        let eval_id = send_cmd(
            &mut ws,
            &mut next_id,
            "Runtime.evaluate",
            json!({"expression": metrics_js, "returnByValue": true}),
        )?;

        let mut extracted = json!({});
        let end = Instant::now() + Duration::from_secs(3);
        while Instant::now() < end {
            if let Ok(Message::Text(txt)) = ws.read() {
                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                    if v.get("id").and_then(|x| x.as_u64()) == Some(eval_id) {
                        if let Some(val) = v.pointer("/result/result/value") {
                            extracted = val.clone();
                        }
                        break;
                    }
                }
            }
        }

        let _ = ws.close(None);
        let wire = extracted
            .get("wire_bytes")
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        Ok(CdpPageMetrics {
            url: url.to_string(),
            ok: loaded,
            error: if loaded { None } else { Some("load timeout".into()) },
            ttfb_ms: extracted.get("ttfb_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
            dom_content_loaded_ms: extracted.get("dcl_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
            load_ms: extracted.get("load_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
            wire_bytes: if wire > 0 { wire } else { net_wire_bytes },
            decoded_bytes: extracted
                .get("decoded_bytes")
                .and_then(|x| x.as_u64())
                .unwrap_or(0),
            wasm_decode_ms: extracted
                .get("wasm_decode_ms")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            ncomp_used: extracted
                .get("ncomp_used")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            console_errors,
            http_errors,
        })
    }
}

impl Drop for ChromeSession {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.user_data_dir);
    }
}
