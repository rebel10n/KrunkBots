use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};
use tungstenite::{connect, Message, WebSocket};
use tungstenite::stream::MaybeTlsStream;

pub fn cdp_http_json(port: u16, method: &str, path: &str) -> Result<Value, String> {
    let addr = format!("127.0.0.1:{}", port);
    let sock_addr = addr
        .to_socket_addrs()
        .map_err(|e| format!("addr error: {}", e))?
        .next()
        .ok_or_else(|| "no socket addr".to_string())?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(5))
        .map_err(|e| format!("connect {}: {}", addr, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let req = if method == "GET" {
        format!(
            "GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            path, port
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
            method, path, port
        )
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write error: {}", e))?;

    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let he = pos + 4;
                        header_end = Some(he);
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            let low = line.to_ascii_lowercase();
                            if let Some(v) = low.strip_prefix("content-length:") {
                                content_len = v.trim().parse::<usize>().ok();
                            } else if low.starts_with("transfer-encoding:") && low.contains("chunked") {
                                is_chunked = true;
                            }
                        }
                    }
                }
                if let Some(he) = header_end {
                    if let Some(cl) = content_len {
                        if buf.len() >= he + cl {
                            break;
                        }
                    } else if is_chunked && buf[he..].windows(5).any(|w| w == b"0\r\n\r\n") {
                        break;
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                if header_end.is_some() {
                    break;
                }
                return Err(format!("read timeout: {}", e));
            }
            Err(e) => return Err(format!("read error: {}", e)),
        }
    }

    let he = header_end.ok_or_else(|| "malformed HTTP response".to_string())?;
    let headers = String::from_utf8_lossy(&buf[..he]);
    let status_line = headers.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        return Err(format!("HTTP error: {}", status_line));
    }
    let body_bytes = if let Some(cl) = content_len {
        let end = (he + cl).min(buf.len());
        &buf[he..end]
    } else {
        &buf[he..]
    };
    let body = String::from_utf8_lossy(body_bytes);
    let decoded = if is_chunked {
        decode_chunked(&body)
    } else {
        body.to_string()
    };
    serde_json::from_str(&decoded).map_err(|e| format!("json parse error: {} body={}", e, &decoded[..decoded.len().min(200)]))
}

fn decode_chunked(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((sz_line, after)) = rest.split_once("\r\n") {
        let sz_str = sz_line.trim().split(';').next().unwrap_or("0");
        let sz = usize::from_str_radix(sz_str, 16).unwrap_or(0);
        if sz == 0 {
            break;
        }
        if after.len() < sz {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..sz]);
        rest = after[sz..].strip_prefix("\r\n").unwrap_or(&after[sz..]);
    }
    out
}

pub fn list_targets(port: u16) -> Result<Vec<Value>, String> {
    let v = cdp_http_json(port, "GET", "/json/list")?;
    v.as_array()
        .cloned()
        .ok_or_else(|| "expected array from /json/list".to_string())
}

pub fn open_new_tab(port: u16, url: &str) -> Result<Value, String> {
    let encoded = url_encode_query(url);
    let path = format!("/json/new?{}", encoded);
    cdp_http_json(port, "PUT", &path).or_else(|_| cdp_http_json(port, "GET", &path))
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b':' | b'/' | b'?' | b'&' | b'=' | b'%' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

pub struct CdpClient {
    ws: WebSocket<MaybeTlsStream<TcpStream>>,
    next_id: u64,
}

impl CdpClient {
    pub fn connect(ws_url: &str) -> Result<Self, String> {
        let (mut ws, _) = connect(ws_url).map_err(|e| format!("ws connect {}: {}", ws_url, e))?;
        if let MaybeTlsStream::Plain(ref s) = ws.get_mut() {
            let _ = s.set_read_timeout(Some(Duration::from_secs(12)));
            let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
        }
        Ok(Self { ws, next_id: 1 })
    }

    pub fn send(&mut self, method: &str, params: Value, timeout_secs: u64) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        self.ws
            .send(Message::Text(payload.to_string()))
            .map_err(|e| format!("ws send {}: {}", method, e))?;

        let deadline = Instant::now() + Duration::from_secs(timeout_secs);
        while Instant::now() < deadline {
            match self.ws.read() {
                Ok(Message::Text(txt)) => {
                    if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                        if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                            if let Some(err) = val.get("error") {
                                return Err(format!("CDP error on {}: {}", method, err));
                            }
                            return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                        }
                    }
                }
                Ok(Message::Ping(p)) => {
                    let _ = self.ws.send(Message::Pong(p));
                }
                Ok(Message::Close(_)) => return Err("ws closed".to_string()),
                Ok(_) => {}
                Err(tungstenite::Error::Io(ref e))
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(format!("ws read {}: {}", method, e)),
            }
        }
        Err(format!("timeout waiting for CDP {}", method))
    }

    pub fn eval_js(&mut self, expr: &str) -> Result<Value, String> {
        let res = self.send(
            "Runtime.evaluate",
            json!({
                "expression": expr,
                "returnByValue": true,
                "awaitPromise": true
            }),
            15,
        )?;
        if res.get("exceptionDetails").is_some() {
            return Err(format!("JS exception: {}", res["exceptionDetails"]));
        }
        Ok(res
            .get("result")
            .and_then(|r| r.get("value"))
            .cloned()
            .unwrap_or(Value::Null))
    }

    pub fn navigate(&mut self, url: &str) -> Result<(), String> {
        let _ = self.send("Page.enable", json!({}), 10);
        let _ = self.send("Page.navigate", json!({ "url": url }), 15)?;
        Ok(())
    }

    pub fn click_xy(&mut self, x: f64, y: f64) -> Result<(), String> {
        let _ = self.send(
            "Input.dispatchMouseEvent",
            json!({"type": "mouseMoved", "x": x, "y": y, "button": "none", "clickCount": 0}),
            5,
        );
        let _ = self.send(
            "Input.dispatchMouseEvent",
            json!({"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1}),
            5,
        )?;
        let _ = self.send(
            "Input.dispatchMouseEvent",
            json!({"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1}),
            5,
        )?;
        Ok(())
    }

    pub fn send_ctrl_f9(&mut self) -> Result<(), String> {
        let _ = self.send(
            "Input.dispatchKeyEvent",
            json!({
                "type": "keyDown",
                "modifiers": 2,
                "key": "F9",
                "code": "F9",
                "windowsVirtualKeyCode": 120
            }),
            10,
        )?;
        let _ = self.send(
            "Input.dispatchKeyEvent",
            json!({
                "type": "keyUp",
                "modifiers": 2,
                "key": "F9",
                "code": "F9",
                "windowsVirtualKeyCode": 120
            }),
            10,
        )?;
        Ok(())
    }
}

pub fn read_iframe_outputs(port: u16, parent_tab_id: &str) -> Vec<String> {
    let mut out = Vec::new();
    let targets = match list_targets(port) {
        Ok(t) => t,
        Err(_) => return out,
    };
    for t in targets {
        let is_child = t.get("parentId").and_then(|v| v.as_str()) == Some(parent_tab_id);
        let url = t.get("url").and_then(|v| v.as_str()).unwrap_or("");
        if !is_child || !url.contains("outputframe") {
            continue;
        }
        if let Some(ws_url) = t.get("webSocketDebuggerUrl").and_then(|v| v.as_str()) {
            if let Ok(mut client) = CdpClient::connect(ws_url) {
                if let Ok(val) = client.eval_js("document.body ? document.body.innerText : ''") {
                    if let Some(s) = val.as_str() {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            out.push(trimmed.to_string());
                        }
                    }
                }
            }
        }
    }
    out
}
