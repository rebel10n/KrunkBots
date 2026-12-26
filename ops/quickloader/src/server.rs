//! Pure-Rust Quick Loader HTTP/1.1 integration server.
//!
//! Serves:
//! - `POST /_pb` and `POST /stomp/pb`: exact Page Bundle v1 wire protocol with
//!   `ENCODING_NCOMP = 3` (negotiated via `X-PB-Accept-Codec: ncomp` header inside
//!   the PB request or HTTP header), `ENCODING_BROTLI = 2`, `ENCODING_GZIP = 1`,
//!   `ENCODING_RAW = 0`, FNV-1a `cache_hashes` -> `CACHE_HIT_ACK`, and clean
//!   fallback to raw when no compressed variant exists or doesn't save bytes.
//! - `GET /assets/ncomp/kr_ncomp_wasm.{js,wasm}`: real compiled browser WASM.
//! - `GET /site/<slug>/<idx>?ncomp=0|1`: static asset path with exact
//!   `Content-Length`, distinct `ETag` (`"raw-..."` vs `"ncomp-..."`),
//!   `If-None-Match` -> `304 Not Modified`, `Vary: X-Accept-Ncomp`, and clean
//!   raw fallback.
//! - `GET /bench/<slug>?mode=raw|ncomp`: hand-written plain HTML/JS page that
//!   executes the real Page Bundle fetch + `kr_ncomp_wasm` Web Worker decode in
//!   headless Chrome and publishes `window.__qlBenchResult`.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pb_wire::{
    brotli_compress, compress_entry_ncomp, decode_request, encode_response_frame, encode_trailer,
    gzip_compress, response_key, BundleEntry, TrailerStats, ENCODING_BROTLI,
    ENCODING_GZIP, ENCODING_NCOMP, ENCODING_RAW, ENTRY_CACHE_HIT_ACK, FLAG_BROTLI, FLAG_GZIP,
};

const DEFAULT_WASM_PKG_DIR: &str = "/home/dev/src/krunker-rs/crates/kr-ncomp-wasm/pkg";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredEntry {
    pub entry_type: u8,
    pub status: u16,
    pub url_hash: u64,
    pub final_url: String,
    pub content_type: String,
    pub raw_file: String,
    pub ncomp_file: Option<String>,
    pub raw_bytes: usize,
    pub ncomp_bytes: Option<usize>,
    pub raw_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredSiteBundle {
    pub slug: String,
    pub url: String,
    pub source: String,
    pub entries: Vec<StoredEntry>,
}

pub struct ServerState {
    pub bundle_dir: PathBuf,
    pub sites: HashMap<String, StoredSiteBundle>,
    pub url_to_slug: HashMap<String, String>,
    pub file_cache: HashMap<PathBuf, Arc<[u8]>>,
    pub ncomp_etags: HashMap<PathBuf, String>,
    pub wasm_js: Vec<u8>,
    pub wasm_bin: Vec<u8>,
}

impl ServerState {
    pub fn load(bundle_dir: &Path) -> Result<Self, String> {
        let wasm_pkg_dir = std::env::var("WASM_PKG_DIR")
            .unwrap_or_else(|_| DEFAULT_WASM_PKG_DIR.to_string());
        let wasm_js = std::fs::read(Path::new(&wasm_pkg_dir).join("kr_ncomp_wasm.js"))
            .map_err(|e| format!("read kr_ncomp_wasm.js: {e}"))?;
        let wasm_bin = std::fs::read(Path::new(&wasm_pkg_dir).join("kr_ncomp_wasm_bg.wasm"))
            .map_err(|e| format!("read kr_ncomp_wasm_bg.wasm: {e}"))?;

        let mut sites = HashMap::new();
        let mut url_to_slug = HashMap::new();
        let mut file_cache: HashMap<PathBuf, Arc<[u8]>> = HashMap::new();
        let mut ncomp_etags: HashMap<PathBuf, String> = HashMap::new();
        if let Ok(rd) = std::fs::read_dir(bundle_dir) {
            for ent in rd.flatten() {
                let site_dir = ent.path();
                let p = site_dir.join("bundle.json");
                if p.exists() {
                    if let Ok(txt) = std::fs::read_to_string(&p) {
                        if let Ok(sb) = serde_json::from_str::<StoredSiteBundle>(&txt) {
                            for se in &sb.entries {
                                let rp = site_dir.join(&se.raw_file);
                                if !file_cache.contains_key(&rp) {
                                    if let Ok(rb) = std::fs::read(&rp) {
                                        file_cache.insert(rp, Arc::from(rb));
                                    }
                                }
                                if let Some(ref nf) = se.ncomp_file {
                                    let np = site_dir.join(nf);
                                    if !file_cache.contains_key(&np) {
                                        if let Ok(nb) = std::fs::read(&np) {
                                            let tag = format!("\"ncomp-{}\"", &sha256_hex(&nb)[..16]);
                                            ncomp_etags.insert(np.clone(), tag);
                                            file_cache.insert(np, Arc::from(nb));
                                        }
                                    }
                                }
                            }
                            url_to_slug.insert(sb.url.clone(), sb.slug.clone());
                            sites.insert(sb.slug.clone(), sb);
                        }
                    }
                }
            }
        }
        Ok(Self {
            bundle_dir: bundle_dir.to_path_buf(),
            sites,
            url_to_slug,
            file_cache,
            ncomp_etags,
            wasm_js,
            wasm_bin,
        })
    }

    fn get_cached(&self, path: &Path) -> Option<Arc<[u8]>> {
        self.file_cache.get(path).cloned()
    }
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let d = h.finalize();
    let mut s = String::with_capacity(64);
    for b in d {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn normalize_etag(tag: &str) -> &str {
    let t = tag.trim();
    t.strip_prefix("W/")
        .or_else(|| t.strip_prefix("w/"))
        .unwrap_or(t)
        .trim()
}

fn etag_matches(if_none_match: &str, etag: &str) -> bool {
    let target = normalize_etag(etag);
    for item in if_none_match.split(',') {
        let candidate = item.trim();
        if candidate == "*" {
            return true;
        }
        if !candidate.is_empty() && normalize_etag(candidate) == target {
            return true;
        }
    }
    false
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, HashMap<String, String>, Vec<u8>), String> {
    stream.set_read_timeout(Some(Duration::from_secs(10))).ok();
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("eof before headers".into());
        }
        let prev_len = buf.len();
        buf.extend_from_slice(&tmp[..n]);
        let scan_start = prev_len.saturating_sub(3);
        if let Some(rel) = buf[scan_start..].windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = scan_start + rel + 4;
            break;
        }
        if buf.len() > 256 * 1024 {
            return Err("headers too large".into());
        }
    }
    let hdr_str = String::from_utf8_lossy(&buf[..header_end - 4]);
    let mut lines = hdr_str.split("\r\n");
    let first = lines.next().ok_or("missing request line")?;
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok((method, target, headers, body))
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    extra_headers: &[(&str, String)],
    body: &[u8],
) {
    let mut hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        hdr.push_str(&format!("{k}: {v}\r\n"));
    }
    hdr.push_str("\r\n");
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_pb_post(
    state: &ServerState,
    http_headers: &HashMap<String, String>,
    body: &[u8],
    stream: &mut TcpStream,
) {
    let t0 = Instant::now();
    let req = match decode_request(body) {
        Ok(r) => r,
        Err(e) => {
            write_http_response(stream, 400, "Bad Request", "text/plain", &[], e.as_bytes());
            return;
        }
    };
    let slug = state
        .url_to_slug
        .get(&req.url)
        .cloned()
        .or_else(|| {
            // Allow matching by slug query or stripped trailing slash
            let alt = req.url.trim_end_matches('/');
            state
                .url_to_slug
                .iter()
                .find(|(k, _)| k.trim_end_matches('/') == alt)
                .map(|(_, v)| v.clone())
        });
    let Some(slug) = slug else {
        write_http_response(stream, 404, "Not Found", "text/plain", &[], b"site not in local store");
        return;
    };
    let site = &state.sites[&slug];
    let site_dir = state.bundle_dir.join(&slug);
    let resp_key = response_key(&req.key);
    let cache_set: HashSet<u64> = req.cache_hashes.iter().copied().collect();

    let want_ncomp = req
        .headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("x-pb-accept-codec") && v.to_ascii_lowercase().contains("ncomp"))
        || http_headers
            .get("x-pb-accept-codec")
            .map(|v| v.to_ascii_lowercase().contains("ncomp"))
            .unwrap_or(false);
    let want_brotli = (req.flags & FLAG_BROTLI) != 0;
    let want_gzip = (req.flags & FLAG_GZIP) != 0;

    let mut out_wire = Vec::new();
    let mut total_entries = 0u16;
    let mut skipped_cached = 0u16;

    for ent in &site.entries {
        if cache_set.contains(&ent.url_hash) {
            let ack = BundleEntry {
                entry_type: ENTRY_CACHE_HIT_ACK,
                encoding: ENCODING_RAW,
                status: 304,
                url_hash: ent.url_hash,
                final_url: ent.final_url.clone(),
                content_type: String::new(),
                headers: Vec::new(),
                payload: Vec::new(),
            };
            out_wire.extend_from_slice(&encode_response_frame(&ack, &resp_key));
            skipped_cached = skipped_cached.saturating_add(1);
            continue;
        }

        let raw_bytes = match state.get_cached(&site_dir.join(&ent.raw_file)) {
            Some(b) => b.to_vec(),
            None => continue,
        };
        let raw_entry = BundleEntry {
            entry_type: ent.entry_type,
            encoding: ENCODING_RAW,
            status: ent.status,
            url_hash: ent.url_hash,
            final_url: ent.final_url.clone(),
            content_type: ent.content_type.clone(),
            headers: vec![("etag".into(), format!("\"raw-{}\"", &ent.raw_sha256[..16]))],
            payload: raw_bytes,
        };

        let chosen = if want_ncomp {
            if let Some(ref nf) = ent.ncomp_file {
                if let Some(nb) = state.get_cached(&site_dir.join(nf)) {
                    let mut e = raw_entry.clone();
                    e.encoding = ENCODING_NCOMP;
                    e.payload = nb.to_vec();
                    e
                } else {
                    compress_entry_ncomp(&raw_entry, 9).unwrap_or(raw_entry)
                }
            } else {
                // Clean fallback: no ncomp variant or doesn't shrink -> pass through raw
                raw_entry
            }
        } else if want_brotli {
            let br = brotli_compress(&raw_entry.payload, 5);
            if br.len() * 100 <= raw_entry.payload.len() * 95 {
                let mut e = raw_entry;
                e.encoding = ENCODING_BROTLI;
                e.payload = br;
                e
            } else {
                raw_entry
            }
        } else if want_gzip {
            let gz = gzip_compress(&raw_entry.payload, 6);
            if gz.len() * 100 <= raw_entry.payload.len() * 95 {
                let mut e = raw_entry;
                e.encoding = ENCODING_GZIP;
                e.payload = gz;
                e
            } else {
                raw_entry
            }
        } else {
            raw_entry
        };

        out_wire.extend_from_slice(&encode_response_frame(&chosen, &resp_key));
        total_entries = total_entries.saturating_add(1);
    }

    let trailer = encode_trailer(TrailerStats {
        total_entries,
        edge_elapsed_ms: t0.elapsed().as_millis() as u32,
        skipped_cached,
    });
    out_wire.extend_from_slice(&encode_response_frame(&trailer, &resp_key));

    write_http_response(
        stream,
        200,
        "OK",
        "application/octet-stream",
        &[
            ("Cache-Control", "no-store".into()),
            ("X-Content-Type-Options", "nosniff".into()),
            ("X-QL-Codec", if want_ncomp { "ncomp" } else if want_brotli { "brotli" } else { "raw" }.into()),
        ],
        &out_wire,
    );
}

fn bench_html(slug: &str, site_url: &str, mode: &str) -> String {
    format!(
        r#"<!doctype html>
<html>
<head><meta charset="utf-8"><title>QuickLoader Bench: {slug} ({mode})</title></head>
<body>
<div id="status">loading</div>
<div id="mount"></div>
<script type="module">
const SITE_URL = {site_url_json};
const MODE = {mode_json};
const PB_KEY_LEN = 16;
const PB_RESP_XOR_MASK = 0x5A;
const PB_ENCODING_RAW = 0;
const PB_ENCODING_NCOMP = 3;
const PB_ENTRY_HTML = 0x01;
const PB_ENTRY_CSS = 0x02;
const PB_ENTRY_TRAILER = 0xFF;

function xorInPlace(u8, key) {{
  for (let i = 0; i < u8.length; i++) u8[i] ^= key[i & 15];
}}

function encodePbReq(url, flags, headers) {{
  const enc = new TextEncoder();
  const urlB = enc.encode(url);
  const methB = enc.encode("GET");
  let hdrSize = 2;
  const hPairs = headers.map(([k, v]) => [enc.encode(k), enc.encode(v)]);
  for (const [kb, vb] of hPairs) hdrSize += 2 + kb.length + 2 + vb.length;
  const plainLen = 1 + 1 + 2 + urlB.length + 2 + methB.length + hdrSize + 2 + 4;
  const plain = new Uint8Array(plainLen);
  const dv = new DataView(plain.buffer);
  let p = 0;
  plain[p++] = 1;
  plain[p++] = flags;
  dv.setUint16(p, urlB.length, true); p += 2;
  plain.set(urlB, p); p += urlB.length;
  dv.setUint16(p, methB.length, true); p += 2;
  plain.set(methB, p); p += methB.length;
  dv.setUint16(p, hPairs.length, true); p += 2;
  for (const [kb, vb] of hPairs) {{
    dv.setUint16(p, kb.length, true); p += 2;
    plain.set(kb, p); p += kb.length;
    dv.setUint16(p, vb.length, true); p += 2;
    plain.set(vb, p); p += vb.length;
  }}
  dv.setUint16(p, 0, true); p += 2;
  dv.setUint32(p, 0, true); p += 4;

  const key = new Uint8Array(PB_KEY_LEN);
  crypto.getRandomValues(key);
  xorInPlace(plain, key);
  const out = new Uint8Array(PB_KEY_LEN + plain.length);
  out.set(key, 0);
  out.set(plain, PB_KEY_LEN);
  const respKey = new Uint8Array(PB_KEY_LEN);
  for (let i = 0; i < PB_KEY_LEN; i++) respKey[i] = key[i] ^ PB_RESP_XOR_MASK;
  return {{ reqBytes: out, respKey }};
}}

function decodePbFrames(buf, respKey) {{
  const dec = new TextDecoder();
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const entries = [];
  let pos = 0;
  while (pos + 4 <= buf.byteLength) {{
    const flen = dv.getUint32(pos, true); pos += 4;
    if (pos + flen > buf.byteLength) break;
    const frame = buf.slice(pos, pos + flen); pos += flen;
    xorInPlace(frame, respKey);
    const fdv = new DataView(frame.buffer);
    let p = 0;
    const entryType = frame[p++];
    const encoding = frame[p++];
    const status = fdv.getUint16(p, true); p += 2;
    p += 8; // url_hash
    const ul = fdv.getUint16(p, true); p += 2;
    const finalUrl = dec.decode(frame.subarray(p, p + ul)); p += ul;
    const ctl = fdv.getUint16(p, true); p += 2;
    const contentType = dec.decode(frame.subarray(p, p + ctl)); p += ctl;
    const hc = fdv.getUint16(p, true); p += 2;
    for (let i = 0; i < hc; i++) {{
      const kl = fdv.getUint16(p, true); p += 2 + kl;
      const vl = fdv.getUint16(p, true); p += 2 + vl;
    }}
    const pl = fdv.getUint32(p, true); p += 4;
    const payload = frame.subarray(p, p + pl);
    entries.push({{ entryType, encoding, status, finalUrl, contentType, payload }});
  }}
  return entries;
}}

async function run() {{
  const tStart = performance.now();
  let wasmMod = null;
  if (MODE === "ncomp") {{
    const [jsResp, wasmResp] = await Promise.all([
      fetch("/assets/ncomp/kr_ncomp_wasm.js"),
      fetch("/assets/ncomp/kr_ncomp_wasm_bg.wasm"),
    ]);
    const [jsText, wasmBuf] = await Promise.all([jsResp.text(), wasmResp.arrayBuffer()]);
    const blobUrl = URL.createObjectURL(new Blob([jsText], {{ type: "text/javascript" }}));
    try {{
      wasmMod = await import(blobUrl);
      await wasmMod.default(wasmBuf);
    }} finally {{
      URL.revokeObjectURL(blobUrl);
    }}
  }}

  const headers = MODE === "ncomp" ? [["X-PB-Accept-Codec", "ncomp"]] : [];
  const flags = 0x0F; // JS|CSS|FONTS|ICONS (raw unless X-PB-Accept-Codec: ncomp)
  const {{ reqBytes, respKey }} = encodePbReq(SITE_URL, flags, headers);

  const tFetch0 = performance.now();
  const resp = await fetch("/_pb", {{
    method: "POST",
    headers: MODE === "ncomp" ? {{ "X-PB-Accept-Codec": "ncomp" }} : {{}},
    body: reqBytes,
  }});
  const ttfbMs = performance.now() - tFetch0;
  const wireBuf = new Uint8Array(await resp.arrayBuffer());
  const entries = decodePbFrames(wireBuf, respKey);

  let decodedBytes = 0;
  let decodeMs = 0;
  let ncompCount = 0;
  let rawCount = 0;
  const textDec = new TextDecoder();
  const mount = document.getElementById("mount");

  for (const e of entries) {{
    if (e.entryType === PB_ENTRY_TRAILER) continue;
    let body = e.payload;
    if (e.encoding === PB_ENCODING_NCOMP) {{
      const td0 = performance.now();
      body = wasmMod.decode_file(e.payload);
      decodeMs += performance.now() - td0;
      ncompCount++;
    }} else {{
      rawCount++;
    }}
    decodedBytes += body.byteLength;
    if (e.entryType === PB_ENTRY_CSS) {{
      const st = document.createElement("style");
      st.textContent = textDec.decode(body);
      document.head.appendChild(st);
    }} else if (e.entryType === PB_ENTRY_HTML && mount.childNodes.length === 0) {{
      const div = document.createElement("div");
      div.setAttribute("data-orig-bytes", String(body.byteLength));
      div.textContent = "loaded " + e.finalUrl + " (" + body.byteLength + " B)";
      mount.appendChild(div);
    }}
  }}

  const totalMs = performance.now() - tStart;
  document.getElementById("status").textContent = "done";
  window.__qlBenchResult = {{
    done: true,
    mode: MODE,
    wireBytes: wireBuf.byteLength,
    decodedBytes,
    ttfbMs: +ttfbMs.toFixed(2),
    decodeMs: +decodeMs.toFixed(2),
    totalMs: +totalMs.toFixed(2),
    ncompUsed: ncompCount > 0,
    ncompCount,
    rawCount,
  }};
}}

run().catch((err) => {{
  console.error(String(err));
  window.__qlBenchResult = {{ done: true, error: String(err), wireBytes: 0, decodedBytes: 0, ttfbMs: 0, decodeMs: 0, totalMs: 0, ncompUsed: false }};
}});
</script>
</body>
</html>"#,
        slug = slug,
        mode = mode,
        site_url_json = serde_json::to_string(site_url).unwrap(),
        mode_json = serde_json::to_string(mode).unwrap(),
    )
}

fn handle_client(state: Arc<ServerState>, mut stream: TcpStream) {
    let Ok((method, target, headers, body)) = read_http_request(&mut stream) else {
        return;
    };
    let (path, query) = target.split_once('?').unwrap_or((&target, ""));

    if method == "POST" && (path == "/_pb" || path == "/stomp/pb") {
        handle_pb_post(&state, &headers, &body, &mut stream);
        return;
    }

    if path == "/health" {
        let j = format!(
            "{{\"ok\":true,\"sites\":{},\"ncomp_wasm_bytes\":{}}}",
            state.sites.len(),
            state.wasm_bin.len()
        );
        write_http_response(&mut stream, 200, "OK", "application/json", &[], j.as_bytes());
        return;
    }

    if path == "/assets/ncomp/kr_ncomp_wasm.js" {
        write_http_response(
            &mut stream,
            200,
            "OK",
            "text/javascript; charset=utf-8",
            &[("Cache-Control", "public, max-age=3600".into())],
            &state.wasm_js,
        );
        return;
    }
    if path == "/assets/ncomp/kr_ncomp_wasm_bg.wasm" {
        write_http_response(
            &mut stream,
            200,
            "OK",
            "application/wasm",
            &[("Cache-Control", "public, max-age=3600".into())],
            &state.wasm_bin,
        );
        return;
    }

    if let Some(slug) = path.strip_prefix("/bench/") {
        if let Some(site) = state.sites.get(slug) {
            let mode = if query.contains("mode=ncomp") { "ncomp" } else { "raw" };
            let html = bench_html(slug, &site.url, mode);
            write_http_response(
                &mut stream,
                200,
                "OK",
                "text/html; charset=utf-8",
                &[("Cache-Control", "no-store".into())],
                html.as_bytes(),
            );
            return;
        }
    }

    // Static asset serving with clean fallback + ETag + 304 + Vary semantics:
    // GET /site/<slug>/<idx>?ncomp=0|1
    if let Some(rest) = path.strip_prefix("/site/") {
        if let Some((slug, idx_str)) = rest.split_once('/') {
            if let (Some(site), Ok(idx)) = (state.sites.get(slug), idx_str.parse::<usize>()) {
                if let Some(ent) = site.entries.get(idx) {
                    let want_ncomp = query.contains("ncomp=1")
                        || headers.get("x-accept-ncomp").map(|v| v == "1").unwrap_or(false);
                    let site_dir = state.bundle_dir.join(slug);
                    let (bytes, ct, etag, codec): (Arc<[u8]>, String, String, &str) = if want_ncomp {
                        if let Some(ref nf) = ent.ncomp_file {
                            let np = site_dir.join(nf);
                            if let Some(nb) = state.get_cached(&np) {
                                let tag = state
                                    .ncomp_etags
                                    .get(&np)
                                    .cloned()
                                    .unwrap_or_else(|| format!("\"ncomp-{}\"", &sha256_hex(&nb)[..16]));
                                (nb, "application/octet-stream".to_string(), tag, "ncomp1")
                            } else {
                                let rb = state
                                    .get_cached(&site_dir.join(&ent.raw_file))
                                    .unwrap_or_else(|| Arc::from(Vec::new()));
                                let tag = format!("\"raw-{}\"", &ent.raw_sha256[..16]);
                                (rb, ent.content_type.clone(), tag, "raw-fallback")
                            }
                        } else {
                            let rb = state
                                .get_cached(&site_dir.join(&ent.raw_file))
                                .unwrap_or_else(|| Arc::from(Vec::new()));
                            let tag = format!("\"raw-{}\"", &ent.raw_sha256[..16]);
                            (rb, ent.content_type.clone(), tag, "raw-fallback")
                        }
                    } else {
                        let rb = state
                            .get_cached(&site_dir.join(&ent.raw_file))
                            .unwrap_or_else(|| Arc::from(Vec::new()));
                        let tag = format!("\"raw-{}\"", &ent.raw_sha256[..16]);
                        (rb, ent.content_type.clone(), tag, "raw")
                    };

                    if headers
                        .get("if-none-match")
                        .map(|v| etag_matches(v, &etag))
                        .unwrap_or(false)
                    {
                        write_http_response(
                            &mut stream,
                            304,
                            "Not Modified",
                            &ct,
                            &[
                                ("ETag", etag),
                                ("Vary", "X-Accept-Ncomp".into()),
                                ("Cache-Control", "public, max-age=300".into()),
                                ("X-Ncomp-Codec", codec.into()),
                            ],
                            &[],
                        );
                        return;
                    }

                    write_http_response(
                        &mut stream,
                        200,
                        "OK",
                        &ct,
                        &[
                            ("ETag", etag),
                            ("Vary", "X-Accept-Ncomp".into()),
                            ("Cache-Control", "public, max-age=300".into()),
                            ("X-Ncomp-Codec", codec.into()),
                            ("X-Orig-Content-Type", ent.content_type.clone()),
                        ],
                        &bytes,
                    );
                    return;
                }
            }
        }
    }

    write_http_response(&mut stream, 404, "Not Found", "text/plain", &[], b"not found");
}

pub fn spawn_background(state: Arc<ServerState>) -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let st = Arc::clone(&state);
            thread::spawn(move || handle_client(st, conn));
        }
    });
    Ok(port)
}

pub fn run_foreground(state: Arc<ServerState>, port: u16) -> Result<(), String> {
    let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    eprintln!("quickloader-server listening on http://127.0.0.1:{port} ({} sites)", state.sites.len());
    for conn in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(st, conn));
    }
    Ok(())
}
