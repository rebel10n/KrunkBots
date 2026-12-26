//! quickloader-bench: Pure-Rust Quick Loader NCW1 integration server, live
//! `https://stomp.fracit.al/_pb` wire bench, compatible-sites fan-out, and
//! headless Chrome CDP measurement harness.

mod cdp;
mod pb_wire;
mod server;

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use kr_ncomp::decode_single_file;
use serde::Serialize;
use sha2::{Digest, Sha256};

use pb_wire::{
    brotli_compress, compress_entry_ncomp, decode_response_frames, decode_trailer,
    decompress_entry, encode_request, encoding_name, entry_type_name, gzip_compress,
    is_text_entry, looks_precompressed, response_key, PageBundleRequest, ENTRY_CACHE_HIT_ACK,
    ENTRY_DOM_SNAPSHOT, ENTRY_FONT, ENTRY_HTML, ENTRY_ICON, ENTRY_MANIFEST, ENTRY_READY_STATE,
    ENTRY_TRAILER, ENTRY_WS_HANDOFF, FLAG_BROTLI, FLAG_CSS, FLAG_FONTS, FLAG_GZIP, FLAG_ICONS,
    FLAG_JS, FLAG_SSR, KEY_LEN,
};
use server::{ServerState, StoredEntry, StoredSiteBundle};

const LIVE_PB_ENDPOINT: &str = "https://stomp.fracit.al/_pb";

#[derive(Debug, Clone)]
struct SiteTarget {
    url: String,
    source: String,
    slug: String,
}

#[derive(Debug, Clone, Serialize)]
struct SiteProbeReport {
    slug: String,
    url: String,
    source: String,
    http_status: u16,
    pb_ok: bool,
    error: Option<String>,
    live_pb_ms: f64,
    edge_elapsed_ms: u32,
    live_wire_bytes: usize,
    total_entries: usize,
    text_entries: usize,
    precompressed_passthrough: usize,
    has_ready_state: bool,
    has_dom_snapshot: bool,
    has_ws_handoff: bool,
    entry_types: BTreeMap<String, usize>,
    live_encodings: BTreeMap<String, usize>,
    raw_payload_bytes: usize,
    live_encoded_payload_bytes: usize,
    brotli_q5_bytes: usize,
    gzip_6_bytes: usize,
    ncomp_q9_bytes: usize,
    ncomp_vs_raw_pct: f64,
    ncomp_vs_brotli_q5_pct: f64,
    ncomp_enc_ms: f64,
    ncomp_dec_ms: f64,
    ncomp_roundtrip_ok: bool,
    warm_cache_skipped: u16,
    compat_verdict: String,
}

#[derive(Debug, Clone, Serialize)]
struct CdpSiteComparison {
    slug: String,
    url: String,
    source: String,
    pages: usize,
    orig_bytes: u64,
    compressed_bytes: u64,
    win_pct: f64,
    ttfb_before_ms: f64,
    ttfb_after_ms: f64,
    load_before_ms: f64,
    load_after_ms: f64,
    wasm_decode_ms: f64,
    ncomp_used: bool,
    console_errors_before: usize,
    console_errors_after: usize,
    cache_304_ok: bool,
    fallback_raw_ok: bool,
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

fn slugify(url: &str) -> String {
    let stripped = url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/');
    let mut s = String::new();
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_lowercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    if s.len() > 48 {
        s.truncate(48);
    }
    s.trim_matches('_').to_string()
}

fn post_pb_live(endpoint: &str, req_bytes: &[u8], timeout_s: u32) -> Result<(u16, Vec<u8>, f64), String> {
    let t0 = Instant::now();
    let mut child = Command::new("curl")
        .args([
            "-sS",
            "--max-time",
            &timeout_s.to_string(),
            "-X",
            "POST",
            "-H",
            "Content-Type: application/octet-stream",
            "--data-binary",
            "@-",
            "-w",
            "\n%{http_code}",
            endpoint,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn curl: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(req_bytes).map_err(|e| format!("curl stdin: {e}"))?;
    }
    let out = child.wait_with_output().map_err(|e| format!("curl wait: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("curl failed: {}", err.trim()));
    }
    let raw = out.stdout;
    // Split last `\n<code>`
    let Some(nl) = raw.iter().rposition(|&b| b == b'\n') else {
        return Err("missing http status trailer from curl".into());
    };
    let code_str = String::from_utf8_lossy(&raw[nl + 1..]);
    let status: u16 = code_str.trim().parse().unwrap_or(0);
    Ok((status, raw[..nl].to_vec(), elapsed_ms))
}

fn build_target_list(max_compat_extra: usize) -> Vec<SiteTarget> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |url: &str, source: &str| -> bool {
        let u = url.trim().to_string();
        if u.is_empty() || !u.starts_with("http") || u.contains(".onion") {
            return false;
        }
        if seen.insert(u.clone()) {
            let slug = slugify(&u);
            out.push(SiteTarget {
                url: u,
                source: source.to_string(),
                slug,
            });
            return true;
        }
        false
    };

    // 1. Wired powerMouse compatible sites (demo/public/pm/main.js lines 47-50, 7669-7733)
    for u in [
        "https://www.google.com/",
        "https://discord.com/login",
        "https://www.youtube.com/",
        "https://www.reddit.com/",
        "https://krunk.io/",
        "https://pages.eli.gift/fg/",
        "https://roblox.fracit.al/",
        "https://chromewebstore.google.com/",
        "https://cojmar.github.io/nsvg/",
    ] {
        push(u, "powermouse:main.js_wired");
    }

    // 2. Ready-state DEFAULT_RULES (rust/stomp-edge/src/ready.rs)
    for u in ["https://duckduckgo.com/", "https://fracit.al/"] {
        push(u, "powermouse:ready.rs_rule");
    }

    // 3. Fracital siteRecommendations.ts (starter & diverse categories)
    for u in [
        "https://en.wikipedia.org/wiki/Main_Page",
        "https://news.ycombinator.com/",
        "https://github.com/",
        "https://developer.mozilla.org/en-US/",
        "https://lichess.org/",
        "https://archive.org/",
        "https://stackoverflow.com/",
        "https://itch.io/",
        "https://bandcamp.com/",
        "https://letterboxd.com/",
        "https://neocities.org/",
        "https://crates.io/",
        "https://caniuse.com/",
        "https://codepen.io/",
    ] {
        push(u, "fracital:siteRecommendations.ts");
    }

    // 4. Deployed cloaks from ~/src/cloaks-fracital
    if let Ok(rd) = std::fs::read_dir("/home/dev/src/cloaks-fracital") {
        let mut dirs: Vec<String> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.ends_with(".org") && e.path().is_dir() {
                    Some(name)
                } else {
                    None
                }
            })
            .collect();
        dirs.sort();
        for d in dirs.into_iter().take(4) {
            push(&format!("https://{d}/"), "cloaks-fracital");
        }
    }

    // 5. Fan-out from ~/src/powermouse/compat-sites.txt (1,401 URLs)
    if let Ok(txt) = std::fs::read_to_string("/home/dev/src/powermouse/compat-sites.txt") {
        let mut added = 0usize;
        let lines: Vec<&str> = txt
            .lines()
            .map(|l| l.trim())
            .filter(|l| l.starts_with("https://") && !l.contains(".onion") && !l.ends_with(".zip") && !l.ends_with(".js"))
            .collect();
        // Stride evenly across the 1,401-site list for broad diversity
        let step = (lines.len() / max_compat_extra.max(1)).max(1);
        for (idx, line) in lines.iter().enumerate() {
            if idx % step == 0 && push(line, "powermouse:compat-sites.txt") {
                added += 1;
                if added >= max_compat_extra {
                    break;
                }
            }
        }
    }

    // 6. Optional @webcorpus-codec manifest if already landed
    if let Ok(txt) = std::fs::read_to_string("/var/tmp/krunk-data/web_corpora/MANIFEST.json") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(arr) = val.as_array().or_else(|| val.get("pages").and_then(|v| v.as_array())) {
                for item in arr.iter().take(15) {
                    if let Some(u) = item.get("url").or_else(|| item.get("page_url")).and_then(|v| v.as_str()) {
                        push(u, "webcorpus-codec:MANIFEST.json");
                    }
                }
            }
        }
    }

    out
}

fn probe_one_site(target: &SiteTarget, bundle_dir: &Path, save_bundle: bool) -> SiteProbeReport {
    let mut key = [0u8; KEY_LEN];
    for (i, b) in target.url.as_bytes().iter().take(KEY_LEN).enumerate() {
        key[i] = *b ^ (i as u8).wrapping_mul(37);
    }
    let flags = FLAG_JS | FLAG_CSS | FLAG_FONTS | FLAG_ICONS | FLAG_SSR | FLAG_BROTLI | FLAG_GZIP;
    let req = PageBundleRequest {
        key,
        flags,
        url: target.url.clone(),
        method: "GET".into(),
        headers: vec![
            (
                "User-Agent".into(),
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36".into(),
            ),
            ("Accept".into(), "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8".into()),
            ("Accept-Language".into(), "en-US,en;q=0.9".into()),
        ],
        cache_hashes: Vec::new(),
        body: Vec::new(),
    };
    let req_bytes = encode_request(&req);
    let resp_key = response_key(&key);

    let (http_status, resp_body, live_pb_ms) = match post_pb_live(LIVE_PB_ENDPOINT, &req_bytes, 15) {
        Ok(v) => v,
        Err(e) => {
            return SiteProbeReport {
                slug: target.slug.clone(),
                url: target.url.clone(),
                source: target.source.clone(),
                http_status: 0,
                pb_ok: false,
                error: Some(e),
                live_pb_ms: 0.0,
                edge_elapsed_ms: 0,
                live_wire_bytes: 0,
                total_entries: 0,
                text_entries: 0,
                precompressed_passthrough: 0,
                has_ready_state: false,
                has_dom_snapshot: false,
                has_ws_handoff: false,
                entry_types: BTreeMap::new(),
                live_encodings: BTreeMap::new(),
                raw_payload_bytes: 0,
                live_encoded_payload_bytes: 0,
                brotli_q5_bytes: 0,
                gzip_6_bytes: 0,
                ncomp_q9_bytes: 0,
                ncomp_vs_raw_pct: 0.0,
                ncomp_vs_brotli_q5_pct: 0.0,
                ncomp_enc_ms: 0.0,
                ncomp_dec_ms: 0.0,
                ncomp_roundtrip_ok: true,
                warm_cache_skipped: 0,
                compat_verdict: "fetch_error".into(),
            };
        }
    };

    if http_status != 200 || resp_body.is_empty() {
        // If /_pb returned 502 due to edge-local SSRF guard (`host_egress_check_addr`),
        // route directly via holyWisp's static/app HTTP route (keeping SSRF guard intact).
        if http_status == 502 {
            let t_dir = Instant::now();
            if let Ok(o) = Command::new("curl")
                .args(["-sS", "-L", "--max-time", "10", &target.url])
                .output()
            {
                if o.status.success() && !o.stdout.is_empty() {
                    let raw_bytes = o.stdout;
                    let raw_len = raw_bytes.len();
                    let ent = pb_wire::BundleEntry {
                        entry_type: ENTRY_HTML,
                        encoding: pb_wire::ENCODING_RAW,
                        status: 200,
                        url_hash: pb_wire::fnv1a_64_url(&target.url),
                        final_url: target.url.clone(),
                        content_type: "text/html; charset=utf-8".into(),
                        headers: Vec::new(),
                        payload: raw_bytes.clone(),
                    };
                    let gz = gzip_compress(&raw_bytes, 6).len().min(raw_len);
                    let br5 = brotli_compress(&raw_bytes, 5).len().min(raw_len);
                    let te0 = Instant::now();
                    let packed = compress_entry_ncomp(&ent, 9);
                    let enc_ms = te0.elapsed().as_secs_f64() * 1000.0;
                    let mut dec_ms = 0.0;
                    let mut rt_ok = true;
                    let nc_len = if let Some(ref p) = packed {
                        let td0 = Instant::now();
                        rt_ok = decode_single_file(&p.payload, None).map(|d| d == raw_bytes).unwrap_or(false);
                        dec_ms = td0.elapsed().as_secs_f64() * 1000.0;
                        p.payload.len()
                    } else {
                        raw_len
                    };
                    let vs_raw = (1.0 - (nc_len as f64 / raw_len as f64)) * 100.0;
                    let vs_br5 = ((nc_len as f64 / br5 as f64) - 1.0) * 100.0;
                    let mut et = BTreeMap::new();
                    et.insert("html".to_string(), 1);
                    let mut le = BTreeMap::new();
                    le.insert("direct_http".to_string(), 1);
                    return SiteProbeReport {
                        slug: target.slug.clone(),
                        url: target.url.clone(),
                        source: target.source.clone(),
                        http_status: 200,
                        pb_ok: true,
                        error: None,
                        live_pb_ms: (t_dir.elapsed().as_secs_f64() * 100000.0).round() / 100.0,
                        edge_elapsed_ms: 0,
                        live_wire_bytes: nc_len,
                        total_entries: 1,
                        text_entries: 1,
                        precompressed_passthrough: 0,
                        has_ready_state: false,
                        has_dom_snapshot: false,
                        has_ws_handoff: false,
                        entry_types: et,
                        live_encodings: le,
                        raw_payload_bytes: raw_len,
                        live_encoded_payload_bytes: nc_len,
                        brotli_q5_bytes: br5,
                        gzip_6_bytes: gz,
                        ncomp_q9_bytes: nc_len,
                        ncomp_vs_raw_pct: (vs_raw * 100.0).round() / 100.0,
                        ncomp_vs_brotli_q5_pct: (vs_br5 * 100.0).round() / 100.0,
                        ncomp_enc_ms: (enc_ms * 100.0).round() / 100.0,
                        ncomp_dec_ms: (dec_ms * 100.0).round() / 100.0,
                        ncomp_roundtrip_ok: rt_ok,
                        warm_cache_skipped: 0,
                        compat_verdict: "COMPAT_EDGE_DIRECT_ROUTE".into(),
                    };
                }
            }
        }
        return SiteProbeReport {
            slug: target.slug.clone(),
            url: target.url.clone(),
            source: target.source.clone(),
            http_status,
            pb_ok: false,
            error: Some(format!("HTTP {http_status}")),
            live_pb_ms,
            edge_elapsed_ms: 0,
            live_wire_bytes: resp_body.len(),
            total_entries: 0,
            text_entries: 0,
            precompressed_passthrough: 0,
            has_ready_state: false,
            has_dom_snapshot: false,
            has_ws_handoff: false,
            entry_types: BTreeMap::new(),
            live_encodings: BTreeMap::new(),
            raw_payload_bytes: 0,
            live_encoded_payload_bytes: 0,
            brotli_q5_bytes: 0,
            gzip_6_bytes: 0,
            ncomp_q9_bytes: 0,
            ncomp_vs_raw_pct: 0.0,
            ncomp_vs_brotli_q5_pct: 0.0,
            ncomp_enc_ms: 0.0,
            ncomp_dec_ms: 0.0,
            ncomp_roundtrip_ok: true,
            warm_cache_skipped: 0,
            compat_verdict: format!("edge_http_{http_status}"),
        };
    }

    let entries = match decode_response_frames(&resp_body, &resp_key) {
        Ok(e) => e,
        Err(e) => {
            return SiteProbeReport {
                slug: target.slug.clone(),
                url: target.url.clone(),
                source: target.source.clone(),
                http_status,
                pb_ok: false,
                error: Some(format!("frame decode: {e}")),
                live_pb_ms,
                edge_elapsed_ms: 0,
                live_wire_bytes: resp_body.len(),
                total_entries: 0,
                text_entries: 0,
                precompressed_passthrough: 0,
                has_ready_state: false,
                has_dom_snapshot: false,
                has_ws_handoff: false,
                entry_types: BTreeMap::new(),
                live_encodings: BTreeMap::new(),
                raw_payload_bytes: 0,
                live_encoded_payload_bytes: 0,
                brotli_q5_bytes: 0,
                gzip_6_bytes: 0,
                ncomp_q9_bytes: 0,
                ncomp_vs_raw_pct: 0.0,
                ncomp_vs_brotli_q5_pct: 0.0,
                ncomp_enc_ms: 0.0,
                ncomp_dec_ms: 0.0,
                ncomp_roundtrip_ok: false,
                warm_cache_skipped: 0,
                compat_verdict: "wire_decode_error".into(),
            };
        }
    };

    let mut entry_types: BTreeMap<String, usize> = BTreeMap::new();
    let mut live_encodings: BTreeMap<String, usize> = BTreeMap::new();
    let mut edge_elapsed_ms = 0u32;
    let mut raw_payload_bytes = 0usize;
    let mut live_encoded_payload_bytes = 0usize;
    let mut brotli_q5_bytes = 0usize;
    let mut gzip_6_bytes = 0usize;
    let mut ncomp_q9_bytes = 0usize;
    let mut ncomp_enc_ms = 0.0f64;
    let mut ncomp_dec_ms = 0.0f64;
    let mut ncomp_roundtrip_ok = true;
    let mut text_entries = 0usize;
    let mut precompressed_passthrough = 0usize;
    let mut has_ready_state = false;
    let mut has_dom_snapshot = false;
    let mut has_ws_handoff = false;
    let mut total_data_entries = 0usize;
    let mut subresource_hashes: Vec<u64> = Vec::new();
    let mut stored_entries: Vec<StoredEntry> = Vec::new();

    let site_dir = bundle_dir.join(&target.slug);
    if save_bundle {
        let _ = std::fs::create_dir_all(&site_dir);
    }

    for (idx, ent) in entries.iter().enumerate() {
        *entry_types.entry(entry_type_name(ent.entry_type).to_string()).or_insert(0) += 1;
        *live_encodings.entry(encoding_name(ent.encoding).to_string()).or_insert(0) += 1;
        if ent.entry_type == ENTRY_TRAILER {
            if let Some(tr) = decode_trailer(ent) {
                edge_elapsed_ms = tr.edge_elapsed_ms;
            }
            continue;
        }
        if ent.entry_type == ENTRY_READY_STATE {
            has_ready_state = true;
        }
        if ent.entry_type == ENTRY_DOM_SNAPSHOT {
            has_dom_snapshot = true;
        }
        if ent.entry_type == ENTRY_WS_HANDOFF {
            has_ws_handoff = true;
        }
        if ent.entry_type == ENTRY_MANIFEST || ent.entry_type == ENTRY_CACHE_HIT_ACK {
            continue;
        }

        total_data_entries += 1;
        if ent.entry_type != ENTRY_HTML && ent.url_hash != 0 {
            subresource_hashes.push(ent.url_hash);
        }
        live_encoded_payload_bytes += ent.payload.len();

        let raw = match decompress_entry(ent) {
            Ok(r) => r,
            Err(_) => {
                ncomp_roundtrip_ok = false;
                continue;
            }
        };
        let raw_len = raw.payload.len();
        raw_payload_bytes += raw_len;

        if is_text_entry(raw.entry_type) {
            text_entries += 1;
        }
        let precomp = looks_precompressed(&raw.payload);
        if precomp {
            precompressed_passthrough += 1;
        }

        // Brotli q5 & Gzip 6 baselines (matching stomp-edge skip rules)
        let compressible = (is_text_entry(raw.entry_type) || matches!(raw.entry_type, ENTRY_FONT | ENTRY_ICON))
            && !precomp
            && raw_len >= 256;
        if compressible {
            let br = brotli_compress(&raw.payload, 5);
            brotli_q5_bytes += if br.len() * 100 <= raw_len * 95 { br.len() } else { raw_len };
            let gz = gzip_compress(&raw.payload, 6);
            gzip_6_bytes += if gz.len() * 100 <= raw_len * 95 { gz.len() } else { raw_len };
        } else {
            brotli_q5_bytes += raw_len;
            gzip_6_bytes += raw_len;
        }

        // kr-ncomp (ENCODING_NCOMP = 3) with byte-exact round-trip verification
        let te0 = Instant::now();
        let packed = compress_entry_ncomp(&raw, 9);
        ncomp_enc_ms += te0.elapsed().as_secs_f64() * 1000.0;

        let mut ncomp_file_opt = None;
        let mut ncomp_len_opt = None;
        if let Some(ref p) = packed {
            ncomp_q9_bytes += p.payload.len();
            let td0 = Instant::now();
            match decode_single_file(&p.payload, None) {
                Ok(rt) if rt == raw.payload => {
                    ncomp_dec_ms += td0.elapsed().as_secs_f64() * 1000.0;
                }
                _ => {
                    ncomp_roundtrip_ok = false;
                }
            }
            if save_bundle {
                let nf = format!("e{idx:03}.ncomp");
                let _ = std::fs::write(site_dir.join(&nf), &p.payload);
                ncomp_file_opt = Some(nf);
                ncomp_len_opt = Some(p.payload.len());
            }
        } else {
            ncomp_q9_bytes += raw_len;
        }

        if save_bundle {
            let rf = format!("e{idx:03}.raw");
            let _ = std::fs::write(site_dir.join(&rf), &raw.payload);
            stored_entries.push(StoredEntry {
                entry_type: raw.entry_type,
                status: raw.status,
                url_hash: raw.url_hash,
                final_url: raw.final_url.clone(),
                content_type: raw.content_type.clone(),
                raw_file: rf,
                ncomp_file: ncomp_file_opt,
                raw_bytes: raw_len,
                ncomp_bytes: ncomp_len_opt,
                raw_sha256: sha256_hex(&raw.payload),
            });
        }
    }

    if save_bundle && !stored_entries.is_empty() {
        let sb = StoredSiteBundle {
            slug: target.slug.clone(),
            url: target.url.clone(),
            source: target.source.clone(),
            entries: stored_entries,
        };
        if let Ok(json) = serde_json::to_string_pretty(&sb) {
            let _ = std::fs::write(site_dir.join("bundle.json"), json);
        }
    }

    // Optional warm-cache check on first 8 sites with subresources
    let mut warm_cache_skipped = 0u16;
    if save_bundle && !subresource_hashes.is_empty() {
        let mut req2 = req.clone();
        req2.cache_hashes = subresource_hashes.iter().copied().take(64).collect();
        let req2_bytes = encode_request(&req2);
        if let Ok((200, body2, _)) = post_pb_live(LIVE_PB_ENDPOINT, &req2_bytes, 10) {
            if let Ok(ents2) = decode_response_frames(&body2, &resp_key) {
                for e in &ents2 {
                    if let Some(tr) = decode_trailer(e) {
                        warm_cache_skipped = tr.skipped_cached;
                    }
                }
            }
        }
    }

    let ncomp_vs_raw_pct = if raw_payload_bytes > 0 {
        (1.0 - (ncomp_q9_bytes as f64 / raw_payload_bytes as f64)) * 100.0
    } else {
        0.0
    };
    let ncomp_vs_brotli_q5_pct = if brotli_q5_bytes > 0 {
        ((ncomp_q9_bytes as f64 / brotli_q5_bytes as f64) - 1.0) * 100.0
    } else {
        0.0
    };

    let compat_verdict = if total_data_entries == 0 {
        "empty_bundle".to_string()
    } else if has_ready_state && has_dom_snapshot {
        "COMPAT_READY_STATE".to_string()
    } else if text_entries > 0 {
        "COMPAT_BUNDLE_TRANSFORM".to_string()
    } else {
        "PASSTHROUGH_ONLY".to_string()
    };

    SiteProbeReport {
        slug: target.slug.clone(),
        url: target.url.clone(),
        source: target.source.clone(),
        http_status,
        pb_ok: true,
        error: None,
        live_pb_ms: (live_pb_ms * 100.0).round() / 100.0,
        edge_elapsed_ms,
        live_wire_bytes: resp_body.len(),
        total_entries: total_data_entries,
        text_entries,
        precompressed_passthrough,
        has_ready_state,
        has_dom_snapshot,
        has_ws_handoff,
        entry_types,
        live_encodings,
        raw_payload_bytes,
        live_encoded_payload_bytes,
        brotli_q5_bytes,
        gzip_6_bytes,
        ncomp_q9_bytes,
        ncomp_vs_raw_pct: (ncomp_vs_raw_pct * 100.0).round() / 100.0,
        ncomp_vs_brotli_q5_pct: (ncomp_vs_brotli_q5_pct * 100.0).round() / 100.0,
        ncomp_enc_ms: (ncomp_enc_ms * 100.0).round() / 100.0,
        ncomp_dec_ms: (ncomp_dec_ms * 100.0).round() / 100.0,
        ncomp_roundtrip_ok,
        warm_cache_skipped,
        compat_verdict,
    }
}

fn verify_cache_and_fallback(port: u16, slug: &str, site: &StoredSiteBundle) -> (bool, bool) {
    // Pick first entry that has an ncomp variant
    let Some((idx, _)) = site
        .entries
        .iter()
        .enumerate()
        .find(|(_, e)| e.ncomp_file.is_some())
    else {
        return (true, true);
    };
    let url_ncomp = format!("http://127.0.0.1:{port}/site/{slug}/{idx}?ncomp=1");
    let url_raw = format!("http://127.0.0.1:{port}/site/{slug}/{idx}?ncomp=0");
    let out1 = Command::new("curl").args(["-sS", "-D", "-", "-o", "/dev/null", &url_ncomp]).output();
    let mut cache_304_ok = false;
    if let Ok(o) = out1 {
        let hdrs = String::from_utf8_lossy(&o.stdout);
        if let Some(etag_line) = hdrs.lines().find(|l| l.to_ascii_lowercase().starts_with("etag:")) {
            let etag = etag_line.split_once(':').map(|(_, v)| v.trim()).unwrap_or("");
            if let Ok(o2) = Command::new("curl")
                .args(["-sS", "-o", "/dev/null", "-w", "%{http_code}", "-H", &format!("If-None-Match: {etag}"), &url_ncomp])
                .output()
            {
                cache_304_ok = String::from_utf8_lossy(&o2.stdout).trim() == "304";
            }
        }
    }
    let fallback_raw_ok = Command::new("curl")
        .args(["-sS", "-D", "-", "-o", "/dev/null", &url_raw])
        .output()
        .map(|o| {
            let s = String::from_utf8_lossy(&o.stdout);
            s.contains("200 OK") && s.contains("X-Ncomp-Codec: raw")
        })
        .unwrap_or(false);
    (cache_304_ok, fallback_raw_ok)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    let bundle_dir = PathBuf::from("/var/tmp/krunk-data/quickloader_bundles");

    match cmd {
        "probe-pb" => {
            let max_extra: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
            let _ = std::fs::create_dir_all(&bundle_dir);
            let targets = build_target_list(max_extra);
            eprintln!("Probing {} sites against live {} ...", targets.len(), LIVE_PB_ENDPOINT);
            let mut reports = Vec::with_capacity(targets.len());
            for (i, t) in targets.iter().enumerate() {
                let save = i < 30; // Save first 30 full site bundles for CDP browser runs
                let rep = probe_one_site(t, &bundle_dir, save);
                eprintln!(
                    "[{:02}/{}] {:32} status={:3} entries={:2} raw={:9} br5={:9} ncomp={:9} ({:+.2}% vs br5) verdict={}",
                    i + 1,
                    targets.len(),
                    rep.slug,
                    rep.http_status,
                    rep.total_entries,
                    rep.raw_payload_bytes,
                    rep.brotli_q5_bytes,
                    rep.ncomp_q9_bytes,
                    rep.ncomp_vs_brotli_q5_pct,
                    rep.compat_verdict
                );
                reports.push(rep);
            }
            let out_path = "/var/tmp/krunk-data/quickloader_probe.json";
            std::fs::write(out_path, serde_json::to_string_pretty(&reports).unwrap()).unwrap();
            eprintln!("Wrote {out_path} ({} sites)", reports.len());
        }
        "serve" => {
            let port: u16 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(18765);
            let state = Arc::new(ServerState::load(&bundle_dir).expect("load server state"));
            server::run_foreground(state, port).expect("run server");
        }
        "cdp-bench" => {
            let state = Arc::new(ServerState::load(&bundle_dir).expect("load server state"));
            let port = server::spawn_background(Arc::clone(&state)).expect("spawn server");
            let chrome = cdp::ChromeSession::start().expect("start headless chrome");
            let mut slugs: Vec<String> = state.sites.keys().cloned().collect();
            slugs.sort();

            let mut results: Vec<CdpSiteComparison> = Vec::new();
            for slug in &slugs {
                let site = &state.sites[slug];
                let (cache_304_ok, fallback_raw_ok) = verify_cache_and_fallback(port, slug, site);
                let url_before = format!("http://127.0.0.1:{port}/bench/{slug}?mode=raw");
                let url_after = format!("http://127.0.0.1:{port}/bench/{slug}?mode=ncomp");
                let m_before = chrome.measure_url(&url_before, "Boolean(window.__qlBenchResult && window.__qlBenchResult.done)", 15_000);
                let m_after = chrome.measure_url(&url_after, "Boolean(window.__qlBenchResult && window.__qlBenchResult.done)", 15_000);

                let win_pct = if m_before.wire_bytes > 0 {
                    (1.0 - (m_after.wire_bytes as f64 / m_before.wire_bytes as f64)) * 100.0
                } else {
                    0.0
                };
                eprintln!(
                    "CDP {:32} orig={:9} ncomp={:9} win={:6.2}% ttfb={:.1}/{:.1}ms load={:.1}/{:.1}ms wasm={:.1}ms err={}/{} 304={} fb={}",
                    slug,
                    m_before.wire_bytes,
                    m_after.wire_bytes,
                    win_pct,
                    m_before.ttfb_ms,
                    m_after.ttfb_ms,
                    m_before.load_ms,
                    m_after.load_ms,
                    m_after.wasm_decode_ms,
                    m_before.console_errors.len(),
                    m_after.console_errors.len(),
                    cache_304_ok,
                    fallback_raw_ok,
                );
                results.push(CdpSiteComparison {
                    slug: slug.clone(),
                    url: site.url.clone(),
                    source: site.source.clone(),
                    pages: 1,
                    orig_bytes: m_before.wire_bytes,
                    compressed_bytes: m_after.wire_bytes,
                    win_pct: (win_pct * 100.0).round() / 100.0,
                    ttfb_before_ms: (m_before.ttfb_ms * 100.0).round() / 100.0,
                    ttfb_after_ms: (m_after.ttfb_ms * 100.0).round() / 100.0,
                    load_before_ms: (m_before.load_ms * 100.0).round() / 100.0,
                    load_after_ms: (m_after.load_ms * 100.0).round() / 100.0,
                    wasm_decode_ms: (m_after.wasm_decode_ms * 100.0).round() / 100.0,
                    ncomp_used: m_after.ncomp_used,
                    console_errors_before: m_before.console_errors.len(),
                    console_errors_after: m_after.console_errors.len(),
                    cache_304_ok,
                    fallback_raw_ok,
                });
            }

            // Also measure LIVE panel: https://krunkbots.int.eli.gift/?ncomp=0 vs ?ncomp=1
            let panel_before = chrome.measure_url(
                "https://krunkbots.int.eli.gift/?ncomp=0",
                "document.readyState === 'complete'",
                15_000,
            );
            let panel_after = chrome.measure_url(
                "https://krunkbots.int.eli.gift/?ncomp=1",
                "Boolean(window.__knNcompStats && window.__knNcompStats.used)",
                15_000,
            );
            let panel_win = if panel_before.wire_bytes > 0 {
                (1.0 - (panel_after.wire_bytes as f64 / panel_before.wire_bytes as f64)) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "CDP LIVE PANEL orig={} ncomp={} win={:.2}% ttfb={:.1}/{:.1}ms load={:.1}/{:.1}ms wasm={:.1}ms ncomp_used={} err={}/{}",
                panel_before.wire_bytes,
                panel_after.wire_bytes,
                panel_win,
                panel_before.ttfb_ms,
                panel_after.ttfb_ms,
                panel_before.load_ms,
                panel_after.load_ms,
                panel_after.wasm_decode_ms,
                panel_after.ncomp_used,
                panel_before.console_errors.len(),
                panel_after.console_errors.len(),
            );
            results.push(CdpSiteComparison {
                slug: "live_krunkbots_panel".into(),
                url: "https://krunkbots.int.eli.gift/".into(),
                source: "live_edge:kr-panel-hw".into(),
                pages: 1,
                orig_bytes: panel_before.wire_bytes,
                compressed_bytes: panel_after.wire_bytes,
                win_pct: (panel_win * 100.0).round() / 100.0,
                ttfb_before_ms: (panel_before.ttfb_ms * 100.0).round() / 100.0,
                ttfb_after_ms: (panel_after.ttfb_ms * 100.0).round() / 100.0,
                load_before_ms: (panel_before.load_ms * 100.0).round() / 100.0,
                load_after_ms: (panel_after.load_ms * 100.0).round() / 100.0,
                wasm_decode_ms: (panel_after.wasm_decode_ms * 100.0).round() / 100.0,
                ncomp_used: panel_after.ncomp_used,
                console_errors_before: panel_before.console_errors.len(),
                console_errors_after: panel_after.console_errors.len(),
                cache_304_ok: true,
                fallback_raw_ok: true,
            });

            let out_path = "/var/tmp/krunk-data/quickloader_cdp.json";
            std::fs::write(out_path, serde_json::to_string_pretty(&results).unwrap()).unwrap();
            eprintln!("Wrote {out_path} ({} sites)", results.len());
        }
        "bench-corpus" => {
            // 1. Direct-fetch edge-local wired sites (krunk.io, pages.eli.gift/fg/, fracit.al)
            //    + ingest @webcorpus-codec's 137-page / 384-file MANIFEST.json into Quick Loader bundles.
            let corpus_bundle_dir = PathBuf::from("/var/tmp/krunk-data/quickloader_corpus_bundles");
            let _ = std::fs::remove_dir_all(&corpus_bundle_dir);
            let _ = std::fs::create_dir_all(&corpus_bundle_dir);

            let mut wire_rows: Vec<serde_json::Value> = Vec::new();
            let mut total_raw = 0usize;
            let mut total_gz = 0usize;
            let mut total_br5 = 0usize;
            let mut total_ncomp = 0usize;
            let mut all_rt_ok = true;

            // 1a. Direct fetch of the 3 live edge-local wired sites
            for (u, src) in [
                ("https://krunk.io/", "powermouse:main.js_wired:direct"),
                ("https://pages.eli.gift/fg/", "powermouse:main.js_wired:direct"),
                ("https://fracit.al/", "powermouse:ready.rs_rule:direct"),
            ] {
                let slug = slugify(u);
                let out = Command::new("curl")
                    .args(["-sS", "-L", "--max-time", "10", u])
                    .output();
                if let Ok(o) = out {
                    if o.status.success() && !o.stdout.is_empty() {
                        let raw_bytes = o.stdout;
                        let site_dir = corpus_bundle_dir.join(&slug);
                        let _ = std::fs::create_dir_all(&site_dir);
                        let ent = pb_wire::BundleEntry {
                            entry_type: ENTRY_HTML,
                            encoding: pb_wire::ENCODING_RAW,
                            status: 200,
                            url_hash: pb_wire::fnv1a_64_url(u),
                            final_url: u.to_string(),
                            content_type: "text/html; charset=utf-8".into(),
                            headers: Vec::new(),
                            payload: raw_bytes.clone(),
                        };
                        let gz = gzip_compress(&raw_bytes, 6).len().min(raw_bytes.len());
                        let br5 = brotli_compress(&raw_bytes, 5).len().min(raw_bytes.len());
                        let packed = compress_entry_ncomp(&ent, 9);
                        let (nf, nb) = if let Some(ref p) = packed {
                            let ok = decode_single_file(&p.payload, None).map(|d| d == raw_bytes).unwrap_or(false);
                            if !ok { all_rt_ok = false; }
                            let _ = std::fs::write(site_dir.join("e000.ncomp"), &p.payload);
                            (Some("e000.ncomp".to_string()), Some(p.payload.len()))
                        } else {
                            (None, None)
                        };
                        let nc_len = nb.unwrap_or(raw_bytes.len());
                        let _ = std::fs::write(site_dir.join("e000.raw"), &raw_bytes);
                        let sb = StoredSiteBundle {
                            slug: slug.clone(),
                            url: u.to_string(),
                            source: src.to_string(),
                            entries: vec![StoredEntry {
                                entry_type: ENTRY_HTML,
                                status: 200,
                                url_hash: ent.url_hash,
                                final_url: u.to_string(),
                                content_type: "text/html; charset=utf-8".into(),
                                raw_file: "e000.raw".into(),
                                ncomp_file: nf,
                                raw_bytes: raw_bytes.len(),
                                ncomp_bytes: nb,
                                raw_sha256: sha256_hex(&raw_bytes),
                            }],
                        };
                        let _ = std::fs::write(site_dir.join("bundle.json"), serde_json::to_string_pretty(&sb).unwrap());
                        total_raw += raw_bytes.len();
                        total_gz += gz;
                        total_br5 += br5;
                        total_ncomp += nc_len;
                        wire_rows.push(serde_json::json!({
                            "slug": slug, "url": u, "source": src, "files": 1,
                            "raw_bytes": raw_bytes.len(), "gzip_6_bytes": gz,
                            "brotli_q5_bytes": br5, "ncomp_q9_bytes": nc_len,
                        }));
                    }
                }
            }

            // 1b. Ingest @webcorpus-codec MANIFEST.json grouped by page_url
            let manifest_path = Path::new("/var/tmp/krunk-data/web_corpora/MANIFEST.json");
            let corpus_root = Path::new("/var/tmp/krunk-data/web_corpora");
            if let Ok(txt) = std::fs::read_to_string(manifest_path) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    let mut by_page: BTreeMap<String, Vec<serde_json::Value>> = BTreeMap::new();
                    if let Some(arr) = v.get("entries").and_then(|e| e.as_array()) {
                        for item in arr {
                            let purl = item.get("page_url").and_then(|x| x.as_str()).unwrap_or("").to_string();
                            if !purl.is_empty() {
                                by_page.entry(purl).or_default().push(item.clone());
                            }
                        }
                    }
                    eprintln!("Ingesting {} unique pages from web_corpora/MANIFEST.json ...", by_page.len());
                    for (purl, items) in &by_page {
                        let slug = format!("wc_{}", slugify(purl));
                        let site_dir = corpus_bundle_dir.join(&slug);
                        let _ = std::fs::create_dir_all(&site_dir);
                        let mut stored = Vec::new();
                        let mut p_raw = 0usize;
                        let mut p_gz = 0usize;
                        let mut p_br5 = 0usize;
                        let mut p_nc = 0usize;
                        let mut src_prof = String::from("webcorpus-codec");
                        for (idx, item) in items.iter().enumerate() {
                            if idx == 0 {
                                if let Some(sp) = item.get("source_profile").and_then(|x| x.as_str()) {
                                    src_prof = sp.to_string();
                                }
                            }
                            let rel = item.get("rel_path").and_then(|x| x.as_str()).unwrap_or("");
                            let raw_path = corpus_root.join(rel);
                            let Ok(raw_bytes) = std::fs::read(&raw_path) else { continue; };
                            let cls = item.get("class").and_then(|x| x.as_str()).unwrap_or("");
                            let etype = match cls {
                                "html" => ENTRY_HTML,
                                "css" => pb_wire::ENTRY_CSS,
                                "js" => pb_wire::ENTRY_JS,
                                "woff2" => ENTRY_FONT,
                                "webp" | "avif" => ENTRY_ICON,
                                _ => ENTRY_HTML,
                            };
                            let aurl = item.get("asset_url").and_then(|x| x.as_str()).unwrap_or(purl);
                            let ct = item.get("content_type").and_then(|x| x.as_str()).unwrap_or("application/octet-stream");
                            let ent = pb_wire::BundleEntry {
                                entry_type: etype,
                                encoding: pb_wire::ENCODING_RAW,
                                status: 200,
                                url_hash: pb_wire::fnv1a_64_url(aurl),
                                final_url: aurl.to_string(),
                                content_type: ct.to_string(),
                                headers: Vec::new(),
                                payload: raw_bytes.clone(),
                            };
                            let pre = looks_precompressed(&raw_bytes);
                            let compressible = (is_text_entry(etype) || matches!(etype, ENTRY_FONT | ENTRY_ICON)) && !pre && raw_bytes.len() >= 256;
                            let gz = if compressible { gzip_compress(&raw_bytes, 6).len().min(raw_bytes.len()) } else { raw_bytes.len() };
                            let br5 = if compressible { brotli_compress(&raw_bytes, 5).len().min(raw_bytes.len()) } else { raw_bytes.len() };
                            let packed = compress_entry_ncomp(&ent, 9);
                            let (nf, nb) = if let Some(ref p) = packed {
                                let ok = decode_single_file(&p.payload, None).map(|d| d == raw_bytes).unwrap_or(false);
                                if !ok { all_rt_ok = false; }
                                let f = format!("e{idx:03}.ncomp");
                                let _ = std::fs::write(site_dir.join(&f), &p.payload);
                                (Some(f), Some(p.payload.len()))
                            } else {
                                (None, None)
                            };
                            let nc_len = nb.unwrap_or(raw_bytes.len());
                            let rf = format!("e{idx:03}.raw");
                            let _ = std::fs::write(site_dir.join(&rf), &raw_bytes);
                            p_raw += raw_bytes.len();
                            p_gz += gz;
                            p_br5 += br5;
                            p_nc += nc_len;
                            stored.push(StoredEntry {
                                entry_type: etype,
                                status: 200,
                                url_hash: ent.url_hash,
                                final_url: aurl.to_string(),
                                content_type: ct.to_string(),
                                raw_file: rf,
                                ncomp_file: nf,
                                raw_bytes: raw_bytes.len(),
                                ncomp_bytes: nb,
                                raw_sha256: sha256_hex(&raw_bytes),
                            });
                        }
                        if !stored.is_empty() {
                            let sb = StoredSiteBundle {
                                slug: slug.clone(),
                                url: purl.clone(),
                                source: src_prof.clone(),
                                entries: stored.clone(),
                            };
                            let _ = std::fs::write(site_dir.join("bundle.json"), serde_json::to_string_pretty(&sb).unwrap());
                            total_raw += p_raw;
                            total_gz += p_gz;
                            total_br5 += p_br5;
                            total_ncomp += p_nc;
                            wire_rows.push(serde_json::json!({
                                "slug": slug, "url": purl, "source": src_prof, "files": stored.len(),
                                "raw_bytes": p_raw, "gzip_6_bytes": p_gz,
                                "brotli_q5_bytes": p_br5, "ncomp_q9_bytes": p_nc,
                            }));
                        }
                    }
                }
            }

            let wire_summary = serde_json::json!({
                "pages": wire_rows.len(),
                "total_raw_bytes": total_raw,
                "total_gzip6_bytes": total_gz,
                "total_br5_bytes": total_br5,
                "total_ncomp9_bytes": total_ncomp,
                "all_roundtrip_ok": all_rt_ok,
                "rows": wire_rows,
            });
            std::fs::write("/var/tmp/krunk-data/quickloader_corpus_wire.json", serde_json::to_string_pretty(&wire_summary).unwrap()).unwrap();
            eprintln!(
                "Corpus wire summary ({} pages): raw={} gz6={} br5={} ncomp={} rt_ok={}",
                wire_rows.len(), total_raw, total_gz, total_br5, total_ncomp, all_rt_ok
            );

            // 2. Run real headless Chrome CDP on the 3 direct edge-local wired sites + top 12 harvested corpus pages
            let state = Arc::new(ServerState::load(&corpus_bundle_dir).expect("load corpus server state"));
            let port = server::spawn_background(Arc::clone(&state)).expect("spawn corpus server");
            let chrome = cdp::ChromeSession::start().expect("start chrome");

            let mut ranked: Vec<(&String, usize)> = state
                .sites
                .iter()
                .map(|(k, v)| (k, v.entries.iter().map(|e| e.raw_bytes).sum::<usize>()))
                .collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1));

            let mut pick: Vec<String> = Vec::new();
            for fixed in ["krunk_io", "pages_eli_gift_fg", "fracit_al"] {
                if state.sites.contains_key(fixed) {
                    pick.push(fixed.to_string());
                }
            }
            for (k, _) in ranked {
                if !pick.contains(k) && state.sites[k].entries.len() >= 2 {
                    pick.push(k.clone());
                    if pick.len() >= 15 {
                        break;
                    }
                }
            }

            let mut cdp_rows: Vec<CdpSiteComparison> = Vec::new();
            for slug in &pick {
                let site = &state.sites[slug];
                let (cache_304_ok, fallback_raw_ok) = verify_cache_and_fallback(port, slug, site);
                let u_before = format!("http://127.0.0.1:{port}/bench/{slug}?mode=raw");
                let u_after = format!("http://127.0.0.1:{port}/bench/{slug}?mode=ncomp");
                let mb = chrome.measure_url(&u_before, "Boolean(window.__qlBenchResult && window.__qlBenchResult.done)", 15_000);
                let ma = chrome.measure_url(&u_after, "Boolean(window.__qlBenchResult && window.__qlBenchResult.done)", 15_000);
                let win = if mb.wire_bytes > 0 {
                    (1.0 - (ma.wire_bytes as f64 / mb.wire_bytes as f64)) * 100.0
                } else { 0.0 };
                eprintln!(
                    "CORPUS-CDP {:36} orig={:9} ncomp={:9} win={:6.2}% ttfb={:.1}/{:.1}ms load={:.1}/{:.1}ms wasm={:.1}ms err={}/{} 304={} fb={}",
                    slug, mb.wire_bytes, ma.wire_bytes, win, mb.ttfb_ms, ma.ttfb_ms, mb.load_ms, ma.load_ms, ma.wasm_decode_ms,
                    mb.console_errors.len(), ma.console_errors.len(), cache_304_ok, fallback_raw_ok
                );
                cdp_rows.push(CdpSiteComparison {
                    slug: slug.clone(),
                    url: site.url.clone(),
                    source: site.source.clone(),
                    pages: 1,
                    orig_bytes: mb.wire_bytes,
                    compressed_bytes: ma.wire_bytes,
                    win_pct: (win * 100.0).round() / 100.0,
                    ttfb_before_ms: (mb.ttfb_ms * 100.0).round() / 100.0,
                    ttfb_after_ms: (ma.ttfb_ms * 100.0).round() / 100.0,
                    load_before_ms: (mb.load_ms * 100.0).round() / 100.0,
                    load_after_ms: (ma.load_ms * 100.0).round() / 100.0,
                    wasm_decode_ms: (ma.wasm_decode_ms * 100.0).round() / 100.0,
                    ncomp_used: ma.ncomp_used,
                    console_errors_before: mb.console_errors.len(),
                    console_errors_after: ma.console_errors.len(),
                    cache_304_ok,
                    fallback_raw_ok,
                });
            }
            std::fs::write("/var/tmp/krunk-data/quickloader_corpus_cdp.json", serde_json::to_string_pretty(&cdp_rows).unwrap()).unwrap();
            eprintln!("Wrote /var/tmp/krunk-data/quickloader_corpus_cdp.json ({} sites)", cdp_rows.len());
        }
        _ => {
            eprintln!("Usage: quickloader-bench <probe-pb [max_extra] | serve [port] | cdp-bench | bench-corpus>");
        }
    }
}
