mod cdp;

use cdp::{cdp_http_json, list_targets, open_new_tab, read_iframe_outputs, CdpClient};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_ACCOUNTS_PATH: &str = "/home/dev/src/krunkbots/ops/colab-gpu/accounts.json";
const DEFAULT_LOG_PATH: &str = "/var/tmp/krunk-data/colab_keepalive.log";
const DEFAULT_STATE_PATH: &str = "/var/tmp/krunk-data/colab_keepalive_state.json";
const BRAVE_BIN: &str = "/opt/brave.com/brave/brave";

const DEEP_HELPERS: &str = r#"
function queryAllDeep(root, selector, out) {
  out = out || [];
  if (!root) return out;
  try {
    if (root.querySelectorAll) {
      for (const el of root.querySelectorAll(selector)) out.push(el);
    }
  } catch (e) {}
  const kids = root.querySelectorAll ? root.querySelectorAll('*') : [];
  for (const el of kids) {
    if (el.shadowRoot) queryAllDeep(el.shadowRoot, selector, out);
  }
  return out;
}
function collectTextDeep(root, out) {
  out = out || [];
  if (!root) return out;
  if (root.nodeType === 3) {
    const s = (root.textContent || '').replace(/\s+/g, ' ').trim();
    if (s) out.push(s);
    return out;
  }
  if (root.shadowRoot) collectTextDeep(root.shadowRoot, out);
  for (const ch of (root.childNodes || [])) collectTextDeep(ch, out);
  return out;
}
function isVisible(el) {
  if (!el) return false;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return false;
  const cs = window.getComputedStyle(el);
  return cs && cs.visibility !== 'hidden' && cs.display !== 'none' && cs.opacity !== '0';
}
function openRuntimeMenu() {
  const btn = document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0];
  if (!btn) return clickByText(['^Runtime$']);
  const r = btn.getBoundingClientRect();
  const opts = {bubbles: true, cancelable: true, view: window, clientX: r.left + r.width/2, clientY: r.top + r.height/2};
  btn.dispatchEvent(new MouseEvent('mousedown', opts));
  btn.dispatchEvent(new MouseEvent('mouseup', opts));
  btn.click();
  return {clicked: true, text: 'Runtime'};
}
function clickByText(patterns, selectors) {
  const els = queryAllDeep(document, selectors || 'button, [role="menuitem"], [role="button"], mwc-button, md-text-button, md-filled-button, paper-button, div.goog-menuitem, div.goog-menuitem-content, label, [role="radio"]');
  for (const pat of patterns) {
    const rx = new RegExp(pat, 'i');
    for (const el of els) {
      if (!isVisible(el)) continue;
      const txt = (el.innerText || el.textContent || el.getAttribute('aria-label') || '').trim();
      if (!txt || txt.length > 140) continue;
      if (rx.test(txt)) {
        const disabled = el.disabled || el.getAttribute('aria-disabled') === 'true' || (el.className && String(el.className).includes('disabled'));
        if (disabled) return {clicked: false, disabled: true, text: txt};
        const r = el.getBoundingClientRect();
        const opts = {bubbles: true, cancelable: true, view: window, clientX: r.left + r.width/2, clientY: r.top + r.height/2};
        el.dispatchEvent(new MouseEvent('mousedown', opts));
        el.dispatchEvent(new MouseEvent('mouseup', opts));
        el.click();
        return {clicked: true, disabled: false, text: txt};
      }
    }
  }
  return {clicked: false, disabled: false, text: ''};
}
"#;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AccountsConfig {
    #[serde(default = "default_target_workers")]
    target_total_workers: u32,
    #[serde(default = "default_low_cu")]
    low_cu_threshold: f64,
    #[serde(default = "default_thin_cu")]
    thin_cu_threshold: f64,
    accounts: Vec<AccountEntry>,
}

fn default_target_workers() -> u32 {
    5
}
fn default_low_cu() -> f64 {
    5.0
}
fn default_thin_cu() -> f64 {
    50.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AccountEntry {
    name: String,
    email: String,
    cdp_port: u16,
    user_data_dir: String,
    #[serde(default = "default_profile_dir")]
    profile_directory: String,
    notebook_file_id: String,
    #[serde(default = "default_gpu_pref")]
    gpu_pref: String,
    #[serde(default = "default_enabled")]
    enabled: bool,
    #[serde(default)]
    auto_launch: bool,
    #[serde(default = "default_max_workers")]
    max_workers: u32,
    #[serde(default)]
    authuser: Option<u32>,
}

fn default_profile_dir() -> String {
    "Default".to_string()
}
fn default_gpu_pref() -> String {
    "T4 GPU".to_string()
}
fn default_enabled() -> bool {
    true
}
fn default_max_workers() -> u32 {
    5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AccountStatus {
    name: String,
    email: String,
    cdp_port: u16,
    notebook_file_id: String,
    status: String,
    connected_gpu: String,
    cu_available: Option<f64>,
    allocated_workers: u32,
    allocation_reason: String,
    last_round_line: String,
    #[serde(default)]
    last_ram_gb: Option<f64>,
    #[serde(default)]
    last_disk_gb: Option<f64>,
    #[serde(default)]
    last_output_len: usize,
    #[serde(default)]
    last_output_hash: u64,
    interventions: u32,
    last_failover_sec: Option<f64>,
    updated_utc: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct ProgressSample {
    ram_gb: Option<f64>,
    disk_gb: Option<f64>,
    last_round_line: String,
    output_len: usize,
    output_hash: u64,
}

const RAM_PROGRESS_DELTA_GB: f64 = 0.05;
const DISK_PROGRESS_DELTA_GB: f64 = 0.02;

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x00000100000001B3);
    }
    hash
}

fn parse_metric_gb(text: &str, label: &str) -> Option<f64> {
    let lower = text.to_ascii_lowercase();
    let needle = format!("{}:", label.to_ascii_lowercase());
    let idx = lower.find(&needle)?;
    let after = text[idx + needle.len()..].trim_start();
    let mut num_end = 0;
    for (i, c) in after.char_indices() {
        if c.is_ascii_digit() || c == '.' {
            num_end = i + c.len_utf8();
        } else {
            break;
        }
    }
    if num_end == 0 {
        return None;
    }
    let val = after[..num_end].parse::<f64>().ok()?;
    let unit_rest = after[num_end..].trim_start().to_ascii_lowercase();
    let factor = if unit_rest.starts_with("tb") || unit_rest.starts_with("tib") {
        1024.0
    } else if unit_rest.starts_with("mb") || unit_rest.starts_with("mib") {
        1.0 / 1024.0
    } else {
        1.0
    };
    Some(val * factor)
}

fn has_progress(prev: &ProgressSample, curr: &ProgressSample) -> bool {
    if let (Some(p), Some(c)) = (prev.disk_gb, curr.disk_gb) {
        if (c - p) >= DISK_PROGRESS_DELTA_GB {
            return true;
        }
    }
    if let (Some(p), Some(c)) = (prev.ram_gb, curr.ram_gb) {
        if (c - p) >= RAM_PROGRESS_DELTA_GB {
            return true;
        }
    }
    if !curr.last_round_line.is_empty() && curr.last_round_line != prev.last_round_line {
        return true;
    }
    if curr.output_len > prev.output_len {
        return true;
    }
    if curr.output_len > 0 && curr.output_len == prev.output_len && curr.output_hash != prev.output_hash {
        return true;
    }
    false
}

fn is_session_healthy_or_active(
    is_disconnected: bool,
    connected_gpu: &str,
    any_cell_running: bool,
    advancing: bool,
    has_error_output: bool,
    too_many_sessions: bool,
    run_anyway_dialog: bool,
) -> bool {
    !is_disconnected
        && !connected_gpu.is_empty()
        && (any_cell_running || advancing)
        && !has_error_output
        && !too_many_sessions
        && !run_anyway_dialog
}

fn load_previous_progress(state_path: &str) -> std::collections::HashMap<String, ProgressSample> {
    let mut map = std::collections::HashMap::new();
    let Ok(raw) = fs::read_to_string(state_path) else {
        return map;
    };
    let Ok(state) = serde_json::from_str::<KeepaliveState>(&raw) else {
        return map;
    };
    for st in state.accounts {
        map.insert(
            st.name,
            ProgressSample {
                ram_gb: st.last_ram_gb,
                disk_gb: st.last_disk_gb,
                last_round_line: st.last_round_line,
                output_len: st.last_output_len,
                output_hash: st.last_output_hash,
            },
        );
    }
    map
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct KeepaliveState {
    updated_utc: String,
    target_total_workers: u32,
    total_allocated_workers: u32,
    accounts: Vec<AccountStatus>,
}

#[derive(Debug, Clone, Serialize)]
struct ProfileProbeRow {
    profile_path: String,
    cdp_port: u16,
    google_email: String,
    colab_auth: bool,
    colab_account_label: String,
    session_cap_note: String,
}

fn utc_now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    // Civil date from unix timestamp (Howard Hinnant algorithm, UTC)
    let z = secs.div_euclid(86400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let tod = secs.rem_euclid(86400);
    let hh = tod / 3600;
    let mm = (tod % 3600) / 60;
    let ss = tod % 60;
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, hh, mm, ss)
}

fn log_line(log_path: &str, msg: &str) {
    let line = format!("[{}] {}", utc_now_iso(), msg);
    println!("{}", line);
    if let Some(parent) = Path::new(log_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "{}", line);
    }
}

fn extract_emails(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for tok in text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '@' | '.' | '_' | '-' | '+'))) {
        if let Some((user, dom)) = tok.split_once('@') {
            if !user.is_empty() && dom.contains('.') && dom.len() >= 4 && !dom.ends_with('.') && !dom.starts_with('.') {
                let lower = tok.to_ascii_lowercase();
                if !lower.ends_with(".png")
                    && !lower.ends_with(".js")
                    && !lower.ends_with(".css")
                    && !lower.contains("example.com")
                    && seen.insert(lower.clone())
                {
                    found.push(lower);
                }
            }
        }
    }
    found
}

fn parse_cu_from_text(text: &str) -> Option<f64> {
    // Match "Available: 2499.53 compute units" or "2499.53 compute units"
    let lower = text.to_ascii_lowercase();
    if let Some(idx) = lower.find("compute unit") {
        let prefix = &text[..idx];
        let tokens: Vec<&str> = prefix.split_whitespace().collect();
        for tok in tokens.iter().rev().take(4) {
            let cleaned = tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if let Ok(val) = cleaned.parse::<f64>() {
                return Some(val);
            }
        }
    }
    None
}

fn spawn_brave(user_data_dir: &str, profile_dir: &str, port: u16, headless: bool) -> Result<Child, String> {
    let mut cmd = Command::new(BRAVE_BIN);
    if headless {
        cmd.arg("--headless=new");
    }
    cmd.args([
        "--no-sandbox",
        "--disable-gpu",
        "--disable-gpu-compositing",
        "--disable-dev-shm-usage",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-timer-throttling",
        "--disable-features=Vulkan,VulkanFromANGLE,WebGPU,VaapiVideoDecoder,Translate,MediaRouter",
    ])
    .arg(format!("--user-data-dir={}", user_data_dir))
    .arg(format!("--profile-directory={}", profile_dir))
    .arg(format!("--remote-debugging-port={}", port))
    .arg("about:blank")
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    cmd.spawn().map_err(|e| format!("spawn brave failed: {}", e))
}

fn wait_for_cdp(port: u16, timeout_secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while Instant::now() < deadline {
        if cdp_http_json(port, "GET", "/json/version").is_ok() {
            return true;
        }
        thread::sleep(Duration::from_millis(300));
    }
    false
}

fn stage_partition_profile(src_dir: &Path, stage_dir: &Path) -> Result<(), String> {
    let _ = fs::remove_dir_all(stage_dir);
    let def_dir = stage_dir.join("Default");
    let net_dir = def_dir.join("Network");
    fs::create_dir_all(&net_dir).map_err(|e| format!("mkdir stage: {}", e))?;

    // Copy Local State from parent/grandparent if present (for Electron Partitions)
    for anc in [src_dir.to_path_buf(), src_dir.parent().unwrap_or(src_dir).to_path_buf(), src_dir.parent().and_then(|p| p.parent()).unwrap_or(src_dir).to_path_buf()] {
        let ls = anc.join("Local State");
        if ls.is_file() {
            let _ = fs::copy(&ls, stage_dir.join("Local State"));
            break;
        }
    }

    // If src_dir has Default/Cookies or Default/Network/Cookies, copy those; else copy direct Cookies
    let candidates = [
        src_dir.join("Default").join("Network").join("Cookies"),
        src_dir.join("Default").join("Cookies"),
        src_dir.join("Network").join("Cookies"),
        src_dir.join("Cookies"),
    ];
    for c in &candidates {
        if c.is_file() {
            let _ = fs::copy(c, def_dir.join("Cookies"));
            let _ = fs::copy(c, net_dir.join("Cookies"));
            break;
        }
    }
    for pref in [src_dir.join("Default").join("Preferences"), src_dir.join("Preferences")] {
        if pref.is_file() {
            let _ = fs::copy(&pref, def_dir.join("Preferences"));
            break;
        }
    }
    Ok(())
}

fn probe_single_cdp_port(profile_label: &str, port: u16, open_ephemeral_tab: bool) -> ProfileProbeRow {
    let mut row = ProfileProbeRow {
        profile_path: profile_label.to_string(),
        cdp_port: port,
        google_email: "none".to_string(),
        colab_auth: false,
        colab_account_label: String::new(),
        session_cap_note: "not_checked".to_string(),
    };

    let tab = if open_ephemeral_tab {
        match open_new_tab(port, "https://myaccount.google.com/email") {
            Ok(t) => t,
            Err(e) => {
                row.session_cap_note = format!("open_tab_err:{}", e);
                return row;
            }
        }
    } else {
        let targets = match list_targets(port) {
            Ok(t) => t,
            Err(e) => {
                row.session_cap_note = format!("cdp_err:{}", e);
                return row;
            }
        };
        match targets.into_iter().find(|t| t.get("type").and_then(|v| v.as_str()) == Some("page")) {
            Some(t) => t,
            None => match open_new_tab(port, "https://myaccount.google.com/email") {
                Ok(t) => t,
                Err(e) => {
                    row.session_cap_note = format!("no_page:{}", e);
                    return row;
                }
            },
        }
    };

    let tab_id = tab.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let ws_url = match tab.get("webSocketDebuggerUrl").and_then(|v| v.as_str()) {
        Some(u) => u.to_string(),
        None => {
            row.session_cap_note = "no_ws_url".to_string();
            return row;
        }
    };

    let mut client = match CdpClient::connect(&ws_url) {
        Ok(c) => c,
        Err(e) => {
            row.session_cap_note = format!("ws_err:{}", e);
            return row;
        }
    };

    // Step 1: myaccount.google.com/email
    let _ = client.navigate("https://myaccount.google.com/email");
    thread::sleep(Duration::from_secs(4));
    let url1 = client.eval_js("window.location.href").ok().and_then(|v| v.as_str().map(|s| s.to_string())).unwrap_or_default();
    let body1 = client.eval_js("document.body ? document.body.innerText : ''").ok().and_then(|v| v.as_str().map(|s| s.to_string())).unwrap_or_default();
    let mut emails = extract_emails(&body1);

    // If redirected to login or no email found, also check AccountChooser
    if emails.is_empty() || url1.contains("accounts.google.com") {
        let _ = client.navigate("https://accounts.google.com/AccountChooser");
        thread::sleep(Duration::from_secs(3));
        let body2 = client.eval_js("document.body ? document.body.innerText : ''").ok().and_then(|v| v.as_str().map(|s| s.to_string())).unwrap_or_default();
        for e in extract_emails(&body2) {
            if !emails.contains(&e) {
                emails.push(e);
            }
        }
    }
    if !emails.is_empty() {
        row.google_email = emails.join(", ");
    }

    // Step 2: colab.research.google.com
    let _ = client.navigate("https://colab.research.google.com/");
    thread::sleep(Duration::from_secs(4));
    let colab_info = client
        .eval_js(&format!(
            "{}\n{}",
            DEEP_HELPERS,
            r#"(() => {
              const href = window.location.href;
              const imgs = queryAllDeep(document, 'img[alt*="Google Account"], a[aria-label*="Google Account"]');
              const acct = imgs.map(e => (e.getAttribute('aria-label') || e.getAttribute('alt') || '').replace(/\s+/g,' ').trim()).filter(Boolean);
              const signIn = queryAllDeep(document, 'a, button').some(e => /^Sign in$/i.test((e.innerText || e.textContent || '').trim()) && isVisible(e));
              return {href, acct: acct[0] || '', signIn};
            })()"#
        ))
        .unwrap_or(Value::Null);

    let acct_label = colab_info.get("acct").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let sign_in_btn = colab_info.get("signIn").and_then(|v| v.as_bool()).unwrap_or(false);
    let colab_href = colab_info.get("href").and_then(|v| v.as_str()).unwrap_or("");
    row.colab_account_label = acct_label.clone();
    row.colab_auth = !acct_label.is_empty() && !sign_in_btn && !colab_href.contains("accounts.google.com");

    if row.google_email == "none" && !acct_label.is_empty() {
        let ae = extract_emails(&acct_label);
        if !ae.is_empty() {
            row.google_email = ae.join(", ");
        }
    }
    row.session_cap_note = if row.colab_auth {
        "authenticated_colab".to_string()
    } else if row.google_email != "none" {
        "email_seen_but_colab_signed_out".to_string()
    } else {
        "signed_out".to_string()
    };

    if open_ephemeral_tab && !tab_id.is_empty() {
        let _ = cdp_http_json(port, "GET", &format!("/json/close/{}", tab_id));
    }
    row
}

fn cmd_probe_profiles() -> i32 {
    let home = env::var("HOME").unwrap_or_else(|_| "/home/dev".to_string());
    let home_p = PathBuf::from(&home);
    let mut dirs: Vec<PathBuf> = Vec::new();

    // Enumerate all requested locations
    let globs = [
        home_p.join(".config/Antigravity/Partitions"),
        home_p.join(".config/chat-on-steroids/Partitions"),
    ];
    for base in &globs {
        if let Ok(rd) = fs::read_dir(base) {
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).filter(|p| p.is_dir()).collect();
            entries.sort();
            dirs.extend(entries);
        }
    }
    for fixed in [
        home_p.join(".config/Antigravity"),
        home_p.join(".config/google-chrome"),
        home_p.join(".config/chromium"),
        home_p.join(".config/BraveSoftware/Brave-Browser"),
    ] {
        if fixed.is_dir() {
            dirs.push(fixed);
        }
    }
    if let Ok(rd) = fs::read_dir(home_p.join(".local/share")) {
        let mut entries: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).unwrap_or("").starts_with("agy-chrome"))
            .collect();
        entries.sort();
        dirs.extend(entries);
    }
    if let Ok(rd) = fs::read_dir(home_p.join(".gemini/antigravity/brain")) {
        for ent in rd.flatten() {
            let scratch = ent.path().join("scratch");
            if let Ok(srd) = fs::read_dir(&scratch) {
                for sent in srd.flatten() {
                    let sp = sent.path();
                    if sp.is_dir()
                        && (sp.join("Local State").is_file()
                            || sp.join("Default/Cookies").is_file()
                            || sp.join("Cookies").is_file())
                    {
                        dirs.push(sp);
                    }
                }
            }
        }
    }

    // Filter to directories that actually have browser cookie stores
    dirs.retain(|p| {
        p.join("Cookies").is_file()
            || p.join("Network/Cookies").is_file()
            || p.join("Default/Cookies").is_file()
            || p.join("Default/Network/Cookies").is_file()
    });
    dirs.sort();
    dirs.dedup();
    println!("Found {} candidate browser profile directories with Cookies", dirs.len());

    let mut rows: Vec<ProfileProbeRow> = Vec::new();
    let mut next_port: u16 = 9510;
    let stage_root = PathBuf::from("/var/tmp/krunk-data/profile_probe_stage");
    let _ = fs::create_dir_all(&stage_root);

    for d in dirs {
        let ds = d.to_string_lossy().to_string();
        // Check if this is the live 9222 profile
        if ds.ends_with("/.local/share/agy-chrome-cdp-chromium") && cdp_http_json(9222, "GET", "/json/version").is_ok() {
            let row = probe_single_cdp_port(&ds, 9222, true);
            println!(
                "PROBE | {} | port={} | email={} | colab_auth={} | {}",
                row.profile_path, row.cdp_port, row.google_email, row.colab_auth, row.session_cap_note
            );
            rows.push(row);
            continue;
        }

        let port = next_port;
        next_port += 1;
        let stage_dir = stage_root.join(format!("p_{}", port));
        if let Err(e) = stage_partition_profile(&d, &stage_dir) {
            rows.push(ProfileProbeRow {
                profile_path: ds,
                cdp_port: port,
                google_email: "none".to_string(),
                colab_auth: false,
                colab_account_label: String::new(),
                session_cap_note: format!("stage_err:{}", e),
            });
            continue;
        }

        let mut child = match spawn_brave(&stage_dir.to_string_lossy(), "Default", port, true) {
            Ok(c) => c,
            Err(e) => {
                rows.push(ProfileProbeRow {
                    profile_path: ds,
                    cdp_port: port,
                    google_email: "none".to_string(),
                    colab_auth: false,
                    colab_account_label: String::new(),
                    session_cap_note: format!("spawn_err:{}", e),
                });
                continue;
            }
        };

        let row = if wait_for_cdp(port, 12) {
            probe_single_cdp_port(&ds, port, false)
        } else {
            ProfileProbeRow {
                profile_path: ds.clone(),
                cdp_port: port,
                google_email: "none".to_string(),
                colab_auth: false,
                colab_account_label: String::new(),
                session_cap_note: "cdp_timeout".to_string(),
            }
        };

        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(&stage_dir);

        println!(
            "PROBE | {} | port={} | email={} | colab_auth={} | {}",
            row.profile_path, row.cdp_port, row.google_email, row.colab_auth, row.session_cap_note
        );
        rows.push(row);
    }

    let out_json = "/var/tmp/krunk-data/profile_probe_results.json";
    if let Ok(s) = serde_json::to_string_pretty(&rows) {
        let _ = fs::write(out_json, s);
        println!("Wrote {}", out_json);
    }
    0
}

fn find_or_open_colab_tab(port: u16, file_id: &str, authuser: Option<u32>) -> Result<(String, String), String> {
    let targets = list_targets(port)?;
    let auth_pat = authuser.map(|u| format!("authuser={}", u));
    for t in &targets {
        if t.get("type").and_then(|v| v.as_str()) == Some("page") {
            let url = t.get("url").and_then(|v| v.as_str()).unwrap_or("");
            let auth_ok = match &auth_pat {
                Some(pat) => url.contains(pat),
                None => true,
            };
            if url.contains(file_id) && auth_ok {
                let id = t.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let ws = t.get("webSocketDebuggerUrl").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if !id.is_empty() && !ws.is_empty() {
                    return Ok((id, ws));
                }
            }
        }
    }
    let url = match authuser {
        Some(u) => format!("https://colab.research.google.com/drive/{}?authuser={}", file_id, u),
        None => format!("https://colab.research.google.com/drive/{}", file_id),
    };
    let created = open_new_tab(port, &url)?;
    let id = created.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let ws = created.get("webSocketDebuggerUrl").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if id.is_empty() || ws.is_empty() {
        return Err("failed to open Colab tab".to_string());
    }
    Ok((id, ws))
}

fn cmd_list_authusers(port: u16) -> i32 {
    let targets = match list_targets(port) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("list_targets({}) err: {}", port, e);
            return 1;
        }
    };
    let mut out = Vec::new();
    for t in &targets {
        if t.get("type").and_then(|v| v.as_str()) != Some("page") {
            continue;
        }
        let url = t.get("url").and_then(|v| v.as_str()).unwrap_or("");
        if !url.contains("colab.research.google.com") {
            continue;
        }
        let ws = t.get("webSocketDebuggerUrl").and_then(|v| v.as_str()).unwrap_or("");
        if ws.is_empty() {
            continue;
        }
        if let Ok(mut client) = CdpClient::connect(ws) {
            let v = client
                .eval_js(&format!(
                    "{}\n{}",
                    DEEP_HELPERS,
                    r#"(() => {
                      const href = window.location.href;
                      const imgs = queryAllDeep(document, 'img[alt*="Google Account"], a[aria-label*="Google Account"]');
                      const acct = imgs.map(e => (e.getAttribute('aria-label') || e.getAttribute('alt') || '').replace(/\s+/g,' ').trim()).filter(Boolean);
                      const signIn = queryAllDeep(document, 'a, button').some(e => /^Sign in$/i.test((e.innerText || e.textContent || '').trim()) && isVisible(e));
                      const conn = queryAllDeep(document, 'colab-connect-button')[0];
                      const connTxt = conn ? collectTextDeep(conn, []).join(' | ') : '';
                      const pr = queryAllDeep(document, 'colab-paid-resources, colab-usage-display')[0];
                      const prTxt = pr ? collectTextDeep(pr, []).join(' | ') : '';
                      return {href, acct: acct[0] || '', signIn, connTxt, prTxt};
                    })()"#
                ))
                .unwrap_or(Value::Null);
            let acct = v.get("acct").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let emails = extract_emails(&acct);
            let sign_in = v.get("signIn").and_then(|x| x.as_bool()).unwrap_or(false);
            let href = v.get("href").and_then(|x| x.as_str()).unwrap_or(url).to_string();
            out.push(json!({
                "port": port,
                "url": href,
                "email": emails.first().cloned().unwrap_or_else(|| "none".to_string()),
                "colab_auth": !acct.is_empty() && !sign_in && !href.contains("accounts.google.com"),
                "label": acct,
                "connect_text": v.get("connTxt").and_then(|x| x.as_str()).unwrap_or(""),
                "paid_text": v.get("prTxt").and_then(|x| x.as_str()).unwrap_or("")
            }));
        }
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_else(|_| "[]".to_string()));
    0
}

#[derive(Debug, Default)]
struct NotebookHealth {
    url: String,
    auth_redirect: bool,
    connect_text: String,
    connected_gpu: String,
    cu_available: Option<f64>,
    ram_gb: Option<f64>,
    disk_gb: Option<f64>,
    any_cell_running: bool,
    too_many_sessions: bool,
    run_anyway_dialog: bool,
    has_error_output: bool,
    error_snippet: String,
    last_round_line: String,
    gpu_seen_in_output: bool,
    output_len: usize,
    output_hash: u64,
}

impl NotebookHealth {
    fn progress_sample(&self) -> ProgressSample {
        ProgressSample {
            ram_gb: self.ram_gb,
            disk_gb: self.disk_gb,
            last_round_line: self.last_round_line.clone(),
            output_len: self.output_len,
            output_hash: self.output_hash,
        }
    }
}

fn inspect_colab_health(port: u16, tab_id: &str, client: &mut CdpClient) -> NotebookHealth {
    let mut h = NotebookHealth::default();
    let ui = client
        .eval_js(&format!(
            "{}\n{}",
            DEEP_HELPERS,
            r#"(() => {
              const href = window.location.href;
              const conn = queryAllDeep(document, 'colab-connect-button')[0];
              const connTxt = conn ? collectTextDeep(conn, []).join(' | ') : '';
              const usage = queryAllDeep(document, 'colab-usage-display')[0];
              const usageTxt = usage ? collectTextDeep(usage, []).join(' | ') : '';
              const dialogs = queryAllDeep(document, 'mwc-dialog[open], md-dialog[open], [role="dialog"], [role="alertdialog"], colab-dialog[open]')
                .map(d => collectTextDeep(d, []).join(' | ')).join('\n');
              const cells = queryAllDeep(document, 'div.cell.code');
              let anyRunning = false;
              const busyRx = /interrupt|stop executing|running|executing|pending/i;
              for (const c of cells) {
                const cls = String(c.className || '');
                if (/\b(running|pending|executing|busy)\b/i.test(cls)) anyRunning = true;
                if (c.hasAttribute && (c.hasAttribute('running') || c.hasAttribute('pending'))) anyRunning = true;
                const rbs = queryAllDeep(c, 'colab-run-button');
                for (const rb of rbs) {
                  if (rb.running === true || rb.executing === true) anyRunning = true;
                  if (rb.hasAttribute && (rb.hasAttribute('running') || rb.hasAttribute('pending') || rb.hasAttribute('executing'))) anyRunning = true;
                  const rcls = String(rb.className || '') + ' ' + (rb.getAttribute('aria-label') || '') + ' ' + (rb.getAttribute('title') || '');
                  if (busyRx.test(rcls)) anyRunning = true;
                  if (rb.shadowRoot) {
                    const inner = queryAllDeep(rb.shadowRoot, '.running, .pending, .executing, [running], [executing], [aria-label*="Interrupt"], [title*="Interrupt"], [aria-label*="Stop"], [title*="Stop"], md-circular-progress, paper-spinner');
                    if (inner.length > 0) anyRunning = true;
                  }
                }
                if (!anyRunning && queryAllDeep(c, '.cell-execution-status, colab-cell-execution-status, md-circular-progress, paper-spinner').some(el => {
                  const t = (el.getAttribute('aria-label') || el.textContent || '').trim();
                  return busyRx.test(t) || isVisible(el);
                })) {
                  anyRunning = true;
                }
              }
              if (!anyRunning) {
                const statusEls = queryAllDeep(document, 'colab-status-bar, colab-execution-indicator, #execution-indicator');
                for (const el of statusEls) {
                  const t = collectTextDeep(el, []).join(' ');
                  if (/waiting to finish|executing|busy|interrupt execution/i.test(t)) {
                    anyRunning = true;
                    break;
                  }
                }
              }
              let cuTxt = '';
              for (const el of queryAllDeep(document, '*')) {
                if (el.shadowRoot) {
                  const t = collectTextDeep(el.shadowRoot, []).join(' ');
                  if (/compute unit/i.test(t) && t.length < 1200) { cuTxt = t; break; }
                }
              }
              return {href, connTxt, usageTxt, dialogs, anyRunning, cuTxt};
            })()"#
        ))
        .unwrap_or(Value::Null);

    h.url = ui.get("href").and_then(|v| v.as_str()).unwrap_or("").to_string();
    h.auth_redirect = h.url.contains("accounts.google.com");
    h.connect_text = ui.get("connTxt").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let usage_txt = ui.get("usageTxt").and_then(|v| v.as_str()).unwrap_or("");
    let dialogs = ui.get("dialogs").and_then(|v| v.as_str()).unwrap_or("");
    let cu_txt = ui.get("cuTxt").and_then(|v| v.as_str()).unwrap_or("");

    let combined_conn = format!("{} {}", h.connect_text, usage_txt);
    h.cu_available = parse_cu_from_text(cu_txt).or_else(|| parse_cu_from_text(usage_txt));
    h.ram_gb = parse_metric_gb(&combined_conn, "RAM");
    h.disk_gb = parse_metric_gb(&combined_conn, "Disk");
    let low_conn = h.connect_text.to_ascii_lowercase();
    h.any_cell_running = ui.get("anyRunning").and_then(|v| v.as_bool()).unwrap_or(false)
        || low_conn.contains("waiting to finish")
        || low_conn.contains("executing");
    h.too_many_sessions = dialogs.to_ascii_lowercase().contains("too many sessions");
    h.run_anyway_dialog = dialogs.to_ascii_lowercase().contains("run anyway");

    if combined_conn.contains("GPU") || combined_conn.contains("T4") || combined_conn.contains("L4") || combined_conn.contains("A100") {
        if combined_conn.contains("A100") {
            h.connected_gpu = "A100".to_string();
        } else if combined_conn.contains("L4") {
            h.connected_gpu = "L4".to_string();
        } else if combined_conn.contains("T4") {
            h.connected_gpu = "T4".to_string();
        } else {
            h.connected_gpu = "GPU".to_string();
        }
    }

    let mut outputs = read_iframe_outputs(port, tab_id);
    // Also read main-document cell output containers (for bash/stream outputs rendered outside iframes)
    if let Ok(main_out) = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"(() => {
          const chunks = [];
          for (const el of queryAllDeep(document, 'colab-static-output-renderer, .output_text, .output_subarea, .stream, pre')) {
            const t = (el.innerText || el.textContent || '').trim();
            if (t && (t.includes('[round') || t.includes('Tesla T4') || t.includes('kr-train') || t.includes('SESSION DONE') || t.includes('ep/min'))) {
              chunks.push(t);
            }
          }
          return chunks;
        })()"#
    )) {
        if let Some(arr) = main_out.as_array() {
            for v in arr {
                if let Some(s) = v.as_str() {
                    outputs.push(s.to_string());
                }
            }
        }
    }
    let mut out_hash: u64 = 0xcbf29ce484222325;
    let mut out_len: usize = 0;
    for blob in &outputs {
        out_len += blob.len();
        out_hash = fnv1a_update(out_hash, blob.as_bytes());
        for line in blob.lines() {
            let s = line.trim();
            if s.is_empty() {
                continue;
            }
            if s.contains("cuda=True")
                || s.contains("cuda True")
                || s.contains("device=cuda")
                || s.contains("Tesla T4")
                || s.contains("NVIDIA L4")
                || s.contains("A100")
                || s.contains("H100")
                || (s.contains("MiB") && s.contains(","))
            {
                h.gpu_seen_in_output = true;
                if s.contains("Tesla T4") {
                    h.connected_gpu = "Tesla T4".to_string();
                } else if s.contains("L4") {
                    h.connected_gpu = "NVIDIA L4".to_string();
                } else if s.contains("A100") {
                    h.connected_gpu = "NVIDIA A100".to_string();
                } else if s.contains("H100") {
                    h.connected_gpu = "NVIDIA H100".to_string();
                }
            }
            if (s.contains("[round ") || s.contains("round=") || s.contains("ep/min"))
                && (s.contains("SESSION DONE")
                    || s.contains("LAUNCHING")
                    || s.contains("START")
                    || s.contains("DONE")
                    || s.contains("ep/min")
                    || s.contains("util"))
            {
                h.last_round_line = s.to_string();
            }
            if s.contains("KeyboardInterrupt") || s.contains("Traceback (most recent call last)") || s.contains("LOOP EXITED") || s.contains("RuntimeError:") {
                h.has_error_output = true;
                h.error_snippet = s.to_string();
            }
        }
    }
    h.output_len = out_len;
    h.output_hash = if out_len == 0 { 0 } else { out_hash };
    h
}

fn handle_too_many_sessions(client: &mut CdpClient, log_path: &str, acct: &str) {
    log_line(log_path, &format!("[{}] handling Too many sessions via Manage sessions", acct));
    // First try direct "Terminate other sessions" if offered in the modal
    let direct = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['Terminate other sessions'], 'button, md-text-button, md-filled-button, mwc-button')"#
    ));
    if direct.as_ref().ok().and_then(|v| v.get("clicked")).and_then(|v| v.as_bool()).unwrap_or(false) {
        log_line(log_path, &format!("[{}] clicked Terminate other sessions -> {:?}", acct, direct));
        thread::sleep(Duration::from_millis(1500));
        return;
    }
    let _ = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['Manage sessions'], 'button, md-text-button, md-filled-button, mwc-button')"#
    ));
    thread::sleep(Duration::from_millis(1500));
    // Terminate ONLY the first stale session belonging to this account
    let res = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['^Terminate$', 'Terminate'], 'button, md-text-button, md-filled-button, mwc-button, [role="button"]')"#
    ));
    log_line(log_path, &format!("[{}] terminate stale session click -> {:?}", acct, res));
    thread::sleep(Duration::from_millis(1200));
    let _ = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['^Close$', '^OK$'], 'button, md-text-button, md-filled-button, mwc-button')"#
    ));
    thread::sleep(Duration::from_millis(800));
}

fn recover_colab_session(
    port: u16,
    file_id: &str,
    authuser: Option<u32>,
    gpu_pref: &str,
    timeout_secs: u64,
    log_path: &str,
    acct_name: &str,
) -> Result<(String, f64), String> {
    let t0 = Instant::now();
    let (tab_id, ws_url) = find_or_open_colab_tab(port, file_id, authuser)?;
    let mut client = CdpClient::connect(&ws_url)?;
    let _ = client.send("Page.enable", json!({}), 10);
    let _ = client.send("Page.bringToFront", json!({}), 10);
    let _ = client.send("Runtime.enable", json!({}), 10);

    // Wait up to 15s for Colab toolbar (#runtime-menu-button) to render on newly opened tabs
    let ui_wait = Instant::now() + Duration::from_secs(15);
    while Instant::now() < ui_wait {
        if let Ok(v) = client.eval_js(&format!(
            "{}\n!!(document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0])",
            DEEP_HELPERS
        )) {
            if v.as_bool().unwrap_or(false) {
                break;
            }
        }
        thread::sleep(Duration::from_millis(600));
    }

    // Always reload the Drive notebook URL on recovery so stale tabs pick up the latest notebook
    let target_url = match authuser {
        Some(au) => format!("https://colab.research.google.com/drive/{}?authuser={}", file_id, au),
        None => format!("https://colab.research.google.com/drive/{}", file_id),
    };
    let _ = client.navigate(&target_url);
    thread::sleep(Duration::from_secs(5));

    // Dismiss any stale dialog (Run anyway / Close / Cancel on "no accelerator") before opening Runtime menu
    let _ = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['^Cancel$', '^Close$', '^Run anyway$'], 'button, md-text-button, md-filled-button, mwc-button')"#
    ));
    thread::sleep(Duration::from_millis(600));

    // Check Too many sessions
    let h0 = inspect_colab_health(port, &tab_id, &mut client);
    if h0.auth_redirect {
        return Err("signed_out_auth_redirect".to_string());
    }
    if h0.too_many_sessions {
        handle_too_many_sessions(&mut client, log_path, acct_name);
    }

    // Runtime -> Change runtime type -> GPU -> Save
    let rt_click = client.eval_js(&format!("{}\nopenRuntimeMenu()", DEEP_HELPERS));
    log_line(log_path, &format!("[{}] Runtime menu -> {:?}", acct_name, rt_click));
    thread::sleep(Duration::from_millis(900));

    let chg = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['Change runtime type'])"#
    ));
    log_line(log_path, &format!("[{}] Change runtime type -> {:?}", acct_name, chg));
    thread::sleep(Duration::from_millis(1200));

    let gpu_js = format!(
        "{}\nclickByText([\"^{}\", \"T4 GPU\", \"L4 GPU\", \"\\\\bGPU\\\\b\"], 'md-radio, mwc-radio, [role=\"radio\"], label, button, option')",
        DEEP_HELPERS,
        gpu_pref.replace('"', "")
    );
    let gpu_pick = client.eval_js(&gpu_js);
    log_line(log_path, &format!("[{}] Select GPU ({}) -> {:?}", acct_name, gpu_pref, gpu_pick));
    thread::sleep(Duration::from_millis(600));

    let save_res = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['^Save$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')"#
    ));
    log_line(log_path, &format!("[{}] Save runtime -> {:?}", acct_name, save_res));
    thread::sleep(Duration::from_millis(900));
    // If Save was disabled (unchanged runtime type), click Cancel so the modal ALWAYS closes!
    let save_clicked = save_res
        .as_ref()
        .ok()
        .and_then(|v| v.get("clicked"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !save_clicked {
        let cancel_res = client.eval_js(&format!(
            "{}\n{}",
            DEEP_HELPERS,
            r#"clickByText(['^Cancel$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')"#
        ));
        log_line(log_path, &format!("[{}] Cancel unchanged runtime modal -> {:?}", acct_name, cancel_res));
        thread::sleep(Duration::from_millis(600));
    }
    thread::sleep(Duration::from_millis(600));

    // Click Connect/Reconnect button with a REAL trusted CDP mouse click if disconnected
    let conn_xy = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"(() => {
          const cb = queryAllDeep(document, 'colab-connect-button')[0];
          if (!cb) return null;
          const txt = collectTextDeep(cb, []).join(' ').toLowerCase();
          if (txt.includes('connected') && !txt.includes('disconnected') && !txt.includes('reconnect')) return {already: true};
          const btn = queryAllDeep(cb, '#connect, colab-toolbar-button, button, md-text-button, mwc-button')[0] || cb;
          const r = btn.getBoundingClientRect();
          if (r.width <= 0 || r.height <= 0) return null;
          return {x: r.left + r.width * 0.35, y: r.top + r.height * 0.5, tag: btn.tagName};
        })()"#
    ));
    if let Ok(ref v) = conn_xy {
        if let (Some(x), Some(y)) = (v.get("x").and_then(|n| n.as_f64()), v.get("y").and_then(|n| n.as_f64())) {
            let _ = client.click_xy(x, y);
            log_line(log_path, &format!("[{}] Connect real CDP click ({:.1},{:.1}) -> {:?}", acct_name, x, y, v));
        } else {
            log_line(log_path, &format!("[{}] Connect button -> {:?}", acct_name, v));
        }
    }
    // Wait up to 30s for Connected state before clicking Run all
    let conn_deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < conn_deadline {
        let hc = inspect_colab_health(port, &tab_id, &mut client);
        if hc.too_many_sessions {
            handle_too_many_sessions(&mut client, log_path, acct_name);
        }
        let lc = hc.connect_text.to_ascii_lowercase();
        if lc.contains("connected") && !lc.contains("disconnected") && !lc.contains("reconnect") {
            log_line(log_path, &format!("[{}] runtime connected: {}", acct_name, hc.connect_text));
            break;
        }
        thread::sleep(Duration::from_secs(2));
    }

    // Capture baseline progress right before triggering Run all so we can detect active RAM/Disk/output growth
    let baseline_health = inspect_colab_health(port, &tab_id, &mut client);
    let baseline_prog = baseline_health.progress_sample();

    // Runtime -> Run all using REAL trusted CDP mouse click on menu + menuitem
    let rt_xy = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"(() => {
          const btn = document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0];
          if (!btn) return null;
          const r = btn.getBoundingClientRect();
          return {x: r.left + r.width/2, y: r.top + r.height/2};
        })()"#
    ));
    if let Ok(ref v) = rt_xy {
        if let (Some(x), Some(y)) = (v.get("x").and_then(|n| n.as_f64()), v.get("y").and_then(|n| n.as_f64())) {
            let _ = client.click_xy(x, y);
        }
    }
    thread::sleep(Duration::from_millis(900));
    let ra_xy = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"(() => {
          const els = queryAllDeep(document, '[role="menuitem"], div.goog-menuitem');
          for (const el of els) {
            if (!isVisible(el)) continue;
            const t = (el.innerText || el.textContent || '').trim();
            if (/^Run all/i.test(t)) {
              const r = el.getBoundingClientRect();
              return {x: r.left + r.width/2, y: r.top + r.height/2, text: t};
            }
          }
          return null;
        })()"#
    ));
    let mut clicked_run = false;
    if let Ok(ref v) = ra_xy {
        if let (Some(x), Some(y)) = (v.get("x").and_then(|n| n.as_f64()), v.get("y").and_then(|n| n.as_f64())) {
            let _ = client.click_xy(x, y);
            clicked_run = true;
            log_line(log_path, &format!("[{}] Runtime -> Run all real CDP click ({:.1},{:.1}) -> {:?}", acct_name, x, y, v));
        }
    }
    if !clicked_run {
        let _ = client.send_ctrl_f9();
        log_line(log_path, &format!("[{}] sent Ctrl+F9 fallback", acct_name));
    }

    // Poll until GPU connected + fresh round line (handle Run anyway, Too many sessions, and GPU unavailability fallback)
    let mut tried_l4_fallback = false;
    let mut saw_active = false;
    let mut last_seen_health = baseline_health;
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while Instant::now() < deadline {
        // Check for "No backend with GPU available" dialog -> Cancel (never accept CPU!) and fall back to L4 GPU
        let no_gpu = client.eval_js(&format!(
            "{}\n{}",
            DEEP_HELPERS,
            r#"(() => {
              const ds = queryAllDeep(document, 'mwc-dialog[open], md-dialog[open], [role="dialog"], [role="alertdialog"], colab-dialog[open]');
              const txt = ds.map(d => collectTextDeep(d, []).join(' ')).join('\n');
              if (/No backend with GPU available|Cannot connect to GPU backend/i.test(txt)) {
                clickByText(['^Cancel$', '^Close$'], 'button, md-text-button, md-filled-button, mwc-button');
                return true;
              }
              return false;
            })()"#
        ));
        if no_gpu.as_ref().ok().and_then(|v| v.as_bool()).unwrap_or(false) {
            log_line(log_path, &format!("[{}] GPU backend unavailable (declined CPU fallback)", acct_name));
            if !tried_l4_fallback {
                tried_l4_fallback = true;
                log_line(log_path, &format!("[{}] falling back to L4 GPU", acct_name));
                let _ = client.eval_js(&format!("{}\nopenRuntimeMenu()", DEEP_HELPERS));
                thread::sleep(Duration::from_millis(800));
                let _ = client.eval_js(&format!("{}\nclickByText(['Change runtime type'])", DEEP_HELPERS));
                thread::sleep(Duration::from_millis(1000));
                let _ = client.eval_js(&format!("{}\nclickByText(['^L4 GPU', 'A100 GPU'], 'md-radio, mwc-radio, [role=\"radio\"], label, button')", DEEP_HELPERS));
                thread::sleep(Duration::from_millis(500));
                let _ = client.eval_js(&format!("{}\nclickByText(['^Save$'], 'button, md-text-button, md-filled-button, mwc-button')", DEEP_HELPERS));
                thread::sleep(Duration::from_secs(2));
                let _ = client.eval_js(&format!("{}\nopenRuntimeMenu()", DEEP_HELPERS));
                thread::sleep(Duration::from_millis(800));
                let _ = client.eval_js(&format!("{}\nclickByText(['^Run all'])", DEEP_HELPERS));
            }
        }

        // Dismiss "Run anyway" modal if it pops up
        let anyway = client.eval_js(&format!(
            "{}\n{}",
            DEEP_HELPERS,
            r#"clickByText(['^Run anyway$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')"#
        ));
        if anyway
            .as_ref()
            .ok()
            .and_then(|v| v.get("clicked"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            log_line(log_path, &format!("[{}] dismissed 'Run anyway' modal", acct_name));
        }

        let h = inspect_colab_health(port, &tab_id, &mut client);
        if h.too_many_sessions {
            handle_too_many_sessions(&mut client, log_path, acct_name);
            let _ = client.send_ctrl_f9();
        }
        let advancing = has_progress(&baseline_prog, &h.progress_sample());
        if !h.has_error_output && !h.too_many_sessions && !h.connected_gpu.is_empty() && (h.any_cell_running || advancing) {
            saw_active = true;
        }
        if (h.gpu_seen_in_output && (!h.last_round_line.is_empty() || h.any_cell_running)) && !h.has_error_output {
            let elapsed = t0.elapsed().as_secs_f64();
            let summary = if h.last_round_line.is_empty() {
                format!("gpu={} executing=true", h.connected_gpu)
            } else {
                h.last_round_line.clone()
            };
            log_line(
                log_path,
                &format!(
                    "[{}] INTERVENTION_OK failover_sec={:.2} round_line={}",
                    acct_name, elapsed, summary
                ),
            );
            return Ok((summary, elapsed));
        }
        last_seen_health = h;
        thread::sleep(Duration::from_secs(3));
    }

    let final_advancing = has_progress(&baseline_prog, &last_seen_health.progress_sample());
    if !last_seen_health.auth_redirect
        && !last_seen_health.has_error_output
        && !last_seen_health.too_many_sessions
        && !last_seen_health.connected_gpu.is_empty()
        && (last_seen_health.any_cell_running || saw_active || final_advancing)
    {
        let elapsed = t0.elapsed().as_secs_f64();
        let summary = if last_seen_health.last_round_line.is_empty() {
            format!(
                "gpu={} running={} advancing={} ram={:?} disk={:?} out_len={}",
                last_seen_health.connected_gpu,
                last_seen_health.any_cell_running,
                saw_active || final_advancing,
                last_seen_health.ram_gb,
                last_seen_health.disk_gb,
                last_seen_health.output_len
            )
        } else {
            last_seen_health.last_round_line.clone()
        };
        log_line(
            log_path,
            &format!(
                "[{}] INTERVENTION_OK_ACTIVE failover_sec={:.2} {}",
                acct_name, elapsed, summary
            ),
        );
        return Ok((summary, elapsed));
    }

    Err(format!("timeout after {}s waiting for GPU round line", timeout_secs))
}

fn probe_firefox_profile(profile_dir: &str, port: u16, log_path: &str) -> ProfileProbeRow {
    let mut row = ProfileProbeRow {
        profile_path: profile_dir.to_string(),
        cdp_port: port,
        google_email: "none".to_string(),
        colab_auth: false,
        colab_account_label: String::new(),
        session_cap_note: "firefox_bidi_probe".to_string(),
    };
    let stage = format!("/var/tmp/krunk-data/ff_probe_stage_{}", port);
    let _ = fs::remove_dir_all(&stage);
    if fs::create_dir_all(&stage).is_err() {
        row.session_cap_note = "stage_mkdir_err".to_string();
        return row;
    }
    let src = Path::new(profile_dir);
    for f in ["cookies.sqlite", "cookies.sqlite-wal", "cookies.sqlite-shm", "prefs.js", "cert9.db", "key4.db"] {
        let sp = src.join(f);
        if sp.is_file() {
            let _ = fs::copy(&sp, Path::new(&stage).join(f));
        }
    }

    let mut child = match Command::new("firefox-esr")
        .args(["--headless", "--no-remote", "--profile", &stage, "--remote-debugging-port", &port.to_string(), "about:blank"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            row.session_cap_note = format!("spawn_ff_err:{}", e);
            return row;
        }
    };

    let ws_url = format!("ws://127.0.0.1:{}/session", port);
    let mut client_opt = None;
    let deadline = Instant::now() + Duration::from_secs(12);
    while Instant::now() < deadline {
        if let Ok(c) = CdpClient::connect(&ws_url) {
            client_opt = Some(c);
            break;
        }
        thread::sleep(Duration::from_millis(400));
    }

    if let Some(mut client) = client_opt {
        let _ = client.send("session.new", json!({"capabilities": {}}), 10);
        if let Ok(tree) = client.send("browsingContext.getTree", json!({}), 10) {
            if let Some(ctx_id) = tree
                .get("contexts")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|x| x.get("context"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
            {
                // Check Google multi-login slots u/0..u/3 on myaccount + colab?authuser=0..3
                let mut emails: Vec<String> = Vec::new();
                let mut live_slots: Vec<String> = Vec::new();
                for u in 0..4 {
                    let my_url = format!("https://myaccount.google.com/u/{}/email", u);
                    let _ = client.send(
                        "browsingContext.navigate",
                        json!({"context": ctx_id, "url": my_url, "wait": "complete"}),
                        20,
                    );
                    thread::sleep(Duration::from_millis(1500));
                    let ev_u = client.send(
                        "script.evaluate",
                        json!({
                            "expression": "JSON.stringify({url: location.href, text: (document.body ? document.body.innerText : '').replace(/\\s+/g,' ').slice(0, 1200)})",
                            "target": {"context": ctx_id},
                            "awaitPromise": false
                        }),
                        15,
                    );
                    let su = ev_u
                        .ok()
                        .and_then(|v| v.pointer("/result/value").and_then(|x| x.as_str()).map(|s| s.to_string()))
                        .unwrap_or_default();
                    let slot_emails = extract_emails(&su);
                    for e in &slot_emails {
                        if !emails.contains(e) {
                            emails.push(e.clone());
                        }
                    }

                    let colab_url = format!("https://colab.research.google.com/?authuser={}", u);
                    let _ = client.send(
                        "browsingContext.navigate",
                        json!({"context": ctx_id, "url": colab_url, "wait": "complete"}),
                        20,
                    );
                    thread::sleep(Duration::from_secs(3));
                    let ev_c = client.send(
                        "script.evaluate",
                        json!({
                            "expression": format!("{}\n(() => {{ const imgs = queryAllDeep(document, 'img[alt*=\"Google Account\"], a[aria-label*=\"Google Account\"]'); const acct = imgs.map(e => (e.getAttribute('aria-label') || e.getAttribute('alt') || '').replace(/\\s+/g,' ').trim()).filter(Boolean); const signIn = queryAllDeep(document, 'a,button').some(e => /^Sign in$/i.test((e.innerText||'').trim()) && isVisible(e)); return JSON.stringify({{url: location.href, acct: acct[0]||'', signIn}}); }})()", DEEP_HELPERS),
                            "target": {"context": ctx_id},
                            "awaitPromise": false
                        }),
                        15,
                    );
                    let sc = ev_c
                        .ok()
                        .and_then(|v| v.pointer("/result/value").and_then(|x| x.as_str()).map(|s| s.to_string()))
                        .unwrap_or_default();
                    if let Ok(vc) = serde_json::from_str::<Value>(&sc) {
                        let acct = vc.get("acct").and_then(|x| x.as_str()).unwrap_or("").to_string();
                        let sign_in = vc.get("signIn").and_then(|x| x.as_bool()).unwrap_or(false);
                        let href = vc.get("url").and_then(|x| x.as_str()).unwrap_or("");
                        let auth_ok = !acct.is_empty() && !sign_in && !href.contains("accounts.google.com");
                        if auth_ok {
                            row.colab_auth = true;
                            live_slots.push(format!("u{}:{}", u, acct));
                        }
                        log_line(
                            log_path,
                            &format!(
                                "[probe-firefox] profile={} authuser={} myacct_emails={:?} colab_auth={} acct='{}' href={}",
                                profile_dir, u, slot_emails, auth_ok, acct, href
                            ),
                        );
                    }
                }
                if !emails.is_empty() {
                    row.google_email = emails.join(", ");
                }
                row.colab_account_label = live_slots.join(" ; ");
                row.session_cap_note = if row.colab_auth {
                    format!("authenticated_colab_firefox(slots={})", live_slots.len())
                } else if row.google_email != "none" {
                    "email_seen_firefox".to_string()
                } else {
                    "no_active_colab_session_firefox".to_string()
                };
            }
        }
    } else {
        row.session_cap_note = "firefox_bidi_timeout".to_string();
    }

    let _ = child.kill();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&stage);
    log_line(
        log_path,
        &format!(
            "[probe-firefox] profile={} port={} email={} colab_auth={} label='{}' note={}",
            row.profile_path, row.cdp_port, row.google_email, row.colab_auth, row.colab_account_label, row.session_cap_note
        ),
    );
    row
}

fn cmd_probe_firefox(log_path: &str) -> i32 {
    let home = env::var("HOME").unwrap_or_else(|_| "/home/dev".to_string());
    let profiles = [
        (format!("{}/.mozilla/firefox/92tvxl76.default-esr", home), 9231u16),
        (format!("{}/.config/mozilla/firefox/ntgw1wgu.default-esr", home), 9232u16),
    ];
    let mut rows = Vec::new();
    for (p, port) in profiles {
        if Path::new(&p).is_dir() {
            rows.push(probe_firefox_profile(&p, port, log_path));
        }
    }
    if let Ok(s) = serde_json::to_string_pretty(&rows) {
        let _ = fs::write("/var/tmp/krunk-data/firefox_probe_results.json", format!("{}\n", s));
        println!("{}", s);
    }
    0
}

fn cmd_discover(ports_csv: &str, accounts_path: &str, log_path: &str) -> i32 {
    let ports: Vec<u16> = ports_csv
        .split(',')
        .filter_map(|s| s.trim().parse::<u16>().ok())
        .collect();
    let mut rows: Vec<ProfileProbeRow> = Vec::new();
    for p in ports {
        if cdp_http_json(p, "GET", "/json/version").is_err() {
            continue;
        }
        // Never open an ephemeral tab on a port currently showing a Google sign-in page
        // so we never steal focus while the user is signing in.
        if let Ok(targets) = list_targets(p) {
            let signing_in = targets.iter().any(|t| {
                t.get("type").and_then(|v| v.as_str()) == Some("page")
                    && t.get("url")
                        .and_then(|v| v.as_str())
                        .map(|u| u.contains("accounts.google.com/"))
                        .unwrap_or(false)
            });
            if signing_in {
                log_line(
                    log_path,
                    &format!("[discover] port={} skipped (active Google sign-in tab)", p),
                );
                continue;
            }
        }
        let label = format!("live_cdp:{}", p);
        let row = probe_single_cdp_port(&label, p, true);
        log_line(
            log_path,
            &format!(
                "[discover] port={} email={} colab_auth={} label='{}' status={}",
                row.cdp_port, row.google_email, row.colab_auth, row.colab_account_label, row.session_cap_note
            ),
        );
        rows.push(row);
    }

    // Auto-enable any discovered authenticated account in accounts.json (deduplicated by email)
    if let Ok(raw) = fs::read_to_string(accounts_path) {
        if let Ok(mut cfg) = serde_json::from_str::<AccountsConfig>(&raw) {
            let mut changed = false;
            for r in &rows {
                if !r.colab_auth {
                    continue;
                }
                let email_already_enabled_elsewhere = r.google_email != "none"
                    && cfg.accounts.iter().any(|a| {
                        a.enabled && a.email == r.google_email && a.cdp_port != r.cdp_port
                    });
                if email_already_enabled_elsewhere {
                    log_line(
                        log_path,
                        &format!(
                            "[discover] port={} email={} skipped (already enabled on another port)",
                            r.cdp_port, r.google_email
                        ),
                    );
                    continue;
                }
                if let Some(acct) = cfg
                    .accounts
                    .iter_mut()
                    .find(|a| a.cdp_port == r.cdp_port || (r.google_email != "none" && a.email == r.google_email))
                {
                    if !acct.enabled || acct.cdp_port != r.cdp_port || (r.google_email != "none" && acct.email != r.google_email) {
                        acct.enabled = true;
                        acct.cdp_port = r.cdp_port;
                        if r.google_email != "none" {
                            acct.email = r.google_email.clone();
                        }
                        changed = true;
                    }
                }
            }
            if changed {
                if let Ok(s) = serde_json::to_string_pretty(&cfg) {
                    let _ = fs::write(accounts_path, s + "\n");
                    log_line(log_path, &format!("[discover] updated {} with live accounts", accounts_path));
                }
            }
        }
    }
    let out_json = "/var/tmp/krunk-data/live_cdp_discover.json";
    if let Ok(s) = serde_json::to_string_pretty(&rows) {
        let _ = fs::write(out_json, s + "\n");
    }
    0
}

fn cmd_grab(port: u16, file_id: &str, authuser: Option<u32>, log_path: &str) -> i32 {
    let (tab_id, ws_url) = match find_or_open_colab_tab(port, file_id, authuser) {
        Ok(x) => x,
        Err(e) => {
            log_line(log_path, &format!("[grab] tab error: {}", e));
            return 1;
        }
    };
    let mut client = match CdpClient::connect(&ws_url) {
        Ok(c) => c,
        Err(e) => {
            log_line(log_path, &format!("[grab] ws error: {}", e));
            return 1;
        }
    };
    let _ = client.send("Page.enable", json!({}), 10);
    let _ = client.send("Page.bringToFront", json!({}), 10);
    let _ = client.send("Runtime.enable", json!({}), 10);

    // Wait up to 15s for Colab toolbar (#runtime-menu-button) to render on newly opened tabs
    let ui_wait = Instant::now() + Duration::from_secs(15);
    while Instant::now() < ui_wait {
        if let Ok(v) = client.eval_js(&format!(
            "{}\n!!(document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0])",
            DEEP_HELPERS
        )) {
            if v.as_bool().unwrap_or(false) {
                break;
            }
        }
        thread::sleep(Duration::from_millis(600));
    }

    // Check if already connected & running so we never disturb a healthy session
    let h0 = inspect_colab_health(port, &tab_id, &mut client);
    let low0 = h0.connect_text.to_ascii_lowercase();
    if low0.contains("connected") && !low0.contains("disconnected") && !low0.contains("reconnect") && h0.any_cell_running && !h0.has_error_output {
        log_line(
            log_path,
            &format!("[grab] ALREADY_CONNECTED_HEALTHY gpu='{}' cu={:?}", h0.connected_gpu, h0.cu_available),
        );
        return 0;
    }

    let ladder = ["T4 GPU", "L4 GPU", "A100 GPU"];
    for tier in ladder {
        log_line(log_path, &format!("[grab] trying tier='{}' port={} file_id={}", tier, port, file_id));
        // Dismiss any open dialog first
        let _ = client.eval_js(&format!(
            "{}\nclickByText(['^Cancel$', '^Close$'], 'button, md-text-button, md-filled-button, mwc-button')",
            DEEP_HELPERS
        ));
        thread::sleep(Duration::from_millis(400));

        // Open Runtime -> Change runtime type -> select tier -> Save/Cancel
        let _ = client.eval_js(&format!("{}\nopenRuntimeMenu()", DEEP_HELPERS));
        thread::sleep(Duration::from_millis(800));
        let _ = client.eval_js(&format!("{}\nclickByText(['Change runtime type'])", DEEP_HELPERS));
        thread::sleep(Duration::from_millis(1000));
        let pick = client.eval_js(&format!(
            "{}\nclickByText([\"^{}\"], 'md-radio, mwc-radio, [role=\"radio\"], label, button, option')",
            DEEP_HELPERS, tier
        ));
        thread::sleep(Duration::from_millis(500));
        let save = client.eval_js(&format!(
            "{}\nclickByText(['^Save$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')",
            DEEP_HELPERS
        ));
        let saved = save.as_ref().ok().and_then(|v| v.get("clicked")).and_then(|v| v.as_bool()).unwrap_or(false);
        if !saved {
            let _ = client.eval_js(&format!(
                "{}\nclickByText(['^Cancel$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')",
                DEEP_HELPERS
            ));
        }
        thread::sleep(Duration::from_millis(1000));

        // Click Connect with trusted CDP click
        if let Ok(v) = client.eval_js(&format!(
            "{}\n{}",
            DEEP_HELPERS,
            r#"(() => {
              const cb = queryAllDeep(document, 'colab-connect-button')[0];
              if (!cb) return null;
              const btn = queryAllDeep(cb, '#connect, colab-toolbar-button, button, md-text-button, mwc-button')[0] || cb;
              const r = btn.getBoundingClientRect();
              return r.width > 0 ? {x: r.left + r.width * 0.35, y: r.top + r.height * 0.5} : null;
            })()"#
        )) {
            if let (Some(x), Some(y)) = (v.get("x").and_then(|n| n.as_f64()), v.get("y").and_then(|n| n.as_f64())) {
                let _ = client.click_xy(x, y);
            }
        }

        // Poll up to 18s for Connected OR Refused
        let poll_end = Instant::now() + Duration::from_secs(18);
        let mut tier_result = "timeout_no_backend".to_string();
        let mut connected = false;
        while Instant::now() < poll_end {
            let hc = inspect_colab_health(port, &tab_id, &mut client);
            if hc.too_many_sessions {
                handle_too_many_sessions(&mut client, log_path, "grab");
            }
            let dlg = client
                .eval_js(&format!(
                    "{}\nqueryAllDeep(document, 'mwc-dialog[open], md-dialog[open], [role=\"dialog\"], [role=\"alertdialog\"], colab-dialog[open]').map(d => collectTextDeep(d, []).join(' | ')).join(' || ')",
                    DEEP_HELPERS
                ))
                .ok()
                .and_then(|v| v.as_str().map(|s| s.to_string()))
                .unwrap_or_default();
            if dlg.contains("No backend with GPU available") || dlg.contains("Cannot connect to GPU backend") {
                tier_result = format!("REFUSED({})", dlg.chars().take(140).collect::<String>());
                let _ = client.eval_js(&format!(
                    "{}\nclickByText(['^Cancel$', '^Close$'], 'button, md-text-button, md-filled-button, mwc-button')",
                    DEEP_HELPERS
                ));
                break;
            }
            let lc = hc.connect_text.to_ascii_lowercase();
            if lc.contains("connected") && !lc.contains("disconnected") && !lc.contains("reconnect") {
                tier_result = format!("CONNECTED({})", hc.connect_text.chars().take(120).collect::<String>());
                connected = true;
                break;
            }
            thread::sleep(Duration::from_secs(2));
        }

        log_line(
            log_path,
            &format!("[grab] tier='{}' pick={:?} saved={} result={}", tier, pick, saved, tier_result),
        );

        if connected {
            // Immediately trigger Run all with real trusted click
            if let Ok(v) = client.eval_js(&format!(
                "{}\n{}",
                DEEP_HELPERS,
                r#"(() => {
                  const btn = document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0];
                  if (!btn) return null;
                  const r = btn.getBoundingClientRect();
                  return {x: r.left + r.width/2, y: r.top + r.height/2};
                })()"#
            )) {
                if let (Some(x), Some(y)) = (v.get("x").and_then(|n| n.as_f64()), v.get("y").and_then(|n| n.as_f64())) {
                    let _ = client.click_xy(x, y);
                }
            }
            thread::sleep(Duration::from_millis(800));
            if let Ok(v) = client.eval_js(&format!(
                "{}\n{}",
                DEEP_HELPERS,
                r#"(() => {
                  for (const el of queryAllDeep(document, '[role="menuitem"], div.goog-menuitem')) {
                    if (!isVisible(el)) continue;
                    const t = (el.innerText || el.textContent || '').trim();
                    if (/^Run all/i.test(t)) {
                      const r = el.getBoundingClientRect();
                      return {x: r.left + r.width/2, y: r.top + r.height/2};
                    }
                  }
                  return null;
                })()"#
            )) {
                if let (Some(x), Some(y)) = (v.get("x").and_then(|n| n.as_f64()), v.get("y").and_then(|n| n.as_f64())) {
                    let _ = client.click_xy(x, y);
                }
            }
            thread::sleep(Duration::from_secs(3));
            let _ = client.eval_js(&format!(
                "{}\nclickByText(['^Run anyway$'], 'button, md-text-button, md-filled-button, mwc-button')",
                DEEP_HELPERS
            ));
            log_line(log_path, &format!("[grab] GRABBED_AND_LAUNCHED tier='{}'", tier));
            return 0;
        }
    }
    log_line(log_path, "[grab] ALL_TIERS_EXHAUSTED (T4, L4, A100)");
    1
}

fn cmd_disconnect(port: u16, file_id: &str, authuser: Option<u32>, log_path: &str) -> i32 {
    let (tab_id, ws_url) = match find_or_open_colab_tab(port, file_id, authuser) {
        Ok(x) => x,
        Err(e) => {
            log_line(log_path, &format!("[disconnect] error: {}", e));
            return 1;
        }
    };
    let mut client = match CdpClient::connect(&ws_url) {
        Ok(c) => c,
        Err(e) => {
            log_line(log_path, &format!("[disconnect] ws err: {}", e));
            return 1;
        }
    };
    let _ = client.send("Page.bringToFront", json!({}), 10);
    let _ = client.eval_js(&format!("{}\nopenRuntimeMenu()", DEEP_HELPERS));
    thread::sleep(Duration::from_millis(900));
    let disc = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['Disconnect and delete runtime'])"#
    ));
    log_line(log_path, &format!("[disconnect] menu click -> {:?}", disc));
    thread::sleep(Duration::from_millis(1200));
    let confirm = client.eval_js(&format!(
        "{}\n{}",
        DEEP_HELPERS,
        r#"clickByText(['^Yes$', '^OK$'], 'button, md-text-button, md-filled-button, mwc-button')"#
    ));
    log_line(log_path, &format!("[disconnect] confirm click -> {:?}", confirm));
    thread::sleep(Duration::from_secs(3));
    let h = inspect_colab_health(port, &tab_id, &mut client);
    log_line(
        log_path,
        &format!(
            "[disconnect] post-state connect_text='{}' gpu='{}' running={}",
            h.connect_text, h.connected_gpu, h.any_cell_running
        ),
    );
    0
}

fn allocate_workers(cfg: &AccountsConfig, statuses: &mut [AccountStatus]) -> u32 {
    let target = cfg.target_total_workers;
    // First pass: assign baseline based on alive status and CU balance
    let mut alive_indices: Vec<usize> = Vec::new();
    for (i, st) in statuses.iter_mut().enumerate() {
        if st.status == "alive" || st.status == "recovered" {
            let cu = st.cu_available;
            if let Some(c) = cu {
                if c < cfg.low_cu_threshold {
                    st.allocated_workers = 0;
                    st.allocation_reason = format!("cu_below_floor({:.2}<{:.1})", c, cfg.low_cu_threshold);
                    continue;
                } else if c < cfg.thin_cu_threshold {
                    st.allocated_workers = 1;
                    st.allocation_reason = format!("thin_cu({:.2}<{:.1})->1_worker", c, cfg.thin_cu_threshold);
                    alive_indices.push(i);
                    continue;
                }
            }
            alive_indices.push(i);
            st.allocated_workers = 1;
            st.allocation_reason = "alive_base_1".to_string();
        } else {
            st.allocated_workers = 0;
            st.allocation_reason = format!("inactive({})", st.status);
        }
    }

    // Second pass: shift remaining worker slots to fat alive accounts so total >= target
    let mut total: u32 = statuses.iter().map(|s| s.allocated_workers).sum();
    if !alive_indices.is_empty() && total < target {
        // Sort alive_indices by CU descending (unknown treated as healthy fat = 1000.0)
        alive_indices.sort_by(|&a, &b| {
            let ca = statuses[a].cu_available.unwrap_or(1000.0);
            let cb = statuses[b].cu_available.unwrap_or(1000.0);
            cb.partial_cmp(&ca).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut progress = true;
        while total < target && progress {
            progress = false;
            for &idx in &alive_indices {
                if total >= target {
                    break;
                }
                let max_w = cfg.accounts.get(idx).map(|a| a.max_workers).unwrap_or(5);
                let is_thin = statuses[idx]
                    .cu_available
                    .map(|c| c < cfg.thin_cu_threshold)
                    .unwrap_or(false);
                let cap = if is_thin { 1 } else { max_w };
                if statuses[idx].allocated_workers < cap {
                    statuses[idx].allocated_workers += 1;
                    statuses[idx].allocation_reason = format!(
                        "fat_alive_absorbed_slots({}/{})",
                        statuses[idx].allocated_workers, cap
                    );
                    total += 1;
                    progress = true;
                }
            }
        }
    }
    total
}

fn cmd_check(accounts_path: &str, log_path: &str, state_path: &str, timeout_secs: u64) -> i32 {
    // Non-blocking flock so timer + manual invocations never race or leave stale locks on crash.
    let lock_path = "/var/tmp/krunk-data/colab_keepalive.lock";
    if let Some(parent) = Path::new(lock_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let lock_file = match OpenOptions::new().create(true).read(true).write(true).open(lock_path) {
        Ok(f) => f,
        Err(e) => {
            log_line(log_path, &format!("[keepalive] ERROR opening lock {}: {}", lock_path, e));
            return 1;
        }
    };
    extern "C" {
        fn flock(fd: std::os::raw::c_int, operation: std::os::raw::c_int) -> std::os::raw::c_int;
    }
    const LOCK_EX: std::os::raw::c_int = 2;
    const LOCK_NB: std::os::raw::c_int = 4;
    let locked = unsafe {
        use std::os::unix::io::AsRawFd;
        flock(lock_file.as_raw_fd(), LOCK_EX | LOCK_NB) == 0
    };
    if !locked {
        log_line(log_path, "[keepalive] lock active (flock held); skipping overlapping pass");
        return 0;
    }
    let _lock_guard = lock_file;

    let raw = match fs::read_to_string(accounts_path) {
        Ok(s) => s,
        Err(e) => {
            log_line(log_path, &format!("[keepalive] ERROR reading {}: {}", accounts_path, e));
            return 1;
        }
    };
    let cfg: AccountsConfig = match serde_json::from_str(&raw) {
        Ok(c) => c,
        Err(e) => {
            log_line(log_path, &format!("[keepalive] ERROR parsing {}: {}", accounts_path, e));
            return 1;
        }
    };

    let prev_progress = load_previous_progress(state_path);
    let mut statuses: Vec<AccountStatus> = Vec::new();
    for acct in &cfg.accounts {
        let mut st = AccountStatus {
            name: acct.name.clone(),
            email: acct.email.clone(),
            cdp_port: acct.cdp_port,
            notebook_file_id: acct.notebook_file_id.clone(),
            status: "disabled".to_string(),
            connected_gpu: String::new(),
            cu_available: None,
            allocated_workers: 0,
            allocation_reason: String::new(),
            last_round_line: String::new(),
            last_ram_gb: None,
            last_disk_gb: None,
            last_output_len: 0,
            last_output_hash: 0,
            interventions: 0,
            last_failover_sec: None,
            updated_utc: utc_now_iso(),
        };

        if !acct.enabled {
            st.status = "signed_out_disabled".to_string();
            statuses.push(st);
            continue;
        }

        // Ensure CDP port is reachable
        if cdp_http_json(acct.cdp_port, "GET", "/json/version").is_err() {
            if acct.auto_launch {
                log_line(
                    log_path,
                    &format!(
                        "[{}] CDP port {} not reachable; launching Brave profile={}",
                        acct.name, acct.cdp_port, acct.user_data_dir
                    ),
                );
                let _ = spawn_brave(&acct.user_data_dir, &acct.profile_directory, acct.cdp_port, true);
                if !wait_for_cdp(acct.cdp_port, 15) {
                    st.status = "cdp_unreachable".to_string();
                    statuses.push(st);
                    continue;
                }
            } else {
                st.status = "cdp_unreachable".to_string();
                statuses.push(st);
                continue;
            }
        }

        let (tab_id, ws_url) = match find_or_open_colab_tab(acct.cdp_port, &acct.notebook_file_id, acct.authuser) {
            Ok(x) => x,
            Err(e) => {
                log_line(log_path, &format!("[{}] tab error: {}", acct.name, e));
                st.status = "tab_error".to_string();
                statuses.push(st);
                continue;
            }
        };

        let mut client = match CdpClient::connect(&ws_url) {
            Ok(c) => c,
            Err(e) => {
                log_line(log_path, &format!("[{}] ws error: {}", acct.name, e));
                st.status = "ws_error".to_string();
                statuses.push(st);
                continue;
            }
        };

        let h = inspect_colab_health(acct.cdp_port, &tab_id, &mut client);
        let curr_prog = h.progress_sample();
        let advancing = prev_progress
            .get(&acct.name)
            .map(|p| has_progress(p, &curr_prog))
            .unwrap_or(false);
        st.connected_gpu = h.connected_gpu.clone();
        st.cu_available = h.cu_available;
        st.last_round_line = h.last_round_line.clone();
        st.last_ram_gb = h.ram_gb;
        st.last_disk_gb = h.disk_gb;
        st.last_output_len = h.output_len;
        st.last_output_hash = h.output_hash;

        if h.auth_redirect {
            log_line(log_path, &format!("[{}] SIGNED_OUT redirect={}", acct.name, h.url));
            st.status = "signed_out".to_string();
            statuses.push(st);
            continue;
        }

        let low_conn = h.connect_text.to_ascii_lowercase();
        let is_disconnected = low_conn.contains("reconnect")
            || low_conn.contains("disconnected")
            || (!low_conn.contains("connected") && !low_conn.contains("ram"));
        let healthy = is_session_healthy_or_active(
            is_disconnected,
            &h.connected_gpu,
            h.any_cell_running,
            advancing,
            h.has_error_output,
            h.too_many_sessions,
            h.run_anyway_dialog,
        );

        if healthy {
            log_line(
                log_path,
                &format!(
                    "[{}] HEALTHY gpu={} running={} advancing={} ram={:?} disk={:?} out_len={} cu={:?} last_round={}",
                    acct.name,
                    h.connected_gpu,
                    h.any_cell_running,
                    advancing,
                    h.ram_gb,
                    h.disk_gb,
                    h.output_len,
                    h.cu_available,
                    h.last_round_line
                ),
            );
            st.status = "alive".to_string();
        } else {
            log_line(
                log_path,
                &format!(
                    "[{}] INTERVENTION_START disconnected={} gpu='{}' running={} advancing={} ram={:?} disk={:?} out_len={} err={}({}) too_many={} run_anyway={}",
                    acct.name,
                    is_disconnected,
                    h.connected_gpu,
                    h.any_cell_running,
                    advancing,
                    h.ram_gb,
                    h.disk_gb,
                    h.output_len,
                    h.has_error_output,
                    h.error_snippet,
                    h.too_many_sessions,
                    h.run_anyway_dialog
                ),
            );
            st.interventions += 1;
            match recover_colab_session(
                acct.cdp_port,
                &acct.notebook_file_id,
                acct.authuser,
                &acct.gpu_pref,
                timeout_secs,
                log_path,
                &acct.name,
            ) {
                Ok((round_line, failover_sec)) => {
                    st.status = "recovered".to_string();
                    st.last_round_line = round_line;
                    st.last_failover_sec = Some((failover_sec * 100.0).round() / 100.0);
                    if st.connected_gpu.is_empty() {
                        st.connected_gpu = acct.gpu_pref.clone();
                    }
                }
                Err(e) => {
                    log_line(log_path, &format!("[{}] INTERVENTION_FAILED: {}", acct.name, e));
                    st.status = format!("failed:{}", e);
                }
            }
        }
        statuses.push(st);
    }

    let total_alloc = allocate_workers(&cfg, &mut statuses);
    let state = KeepaliveState {
        updated_utc: utc_now_iso(),
        target_total_workers: cfg.target_total_workers,
        total_allocated_workers: total_alloc,
        accounts: statuses,
    };

    if let Some(parent) = Path::new(state_path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = format!("{}.tmp", state_path);
    if let Ok(s) = serde_json::to_string_pretty(&state) {
        if fs::write(&tmp, s + "\n").is_ok() {
            let _ = fs::rename(&tmp, state_path);
        }
    }
    log_line(
        log_path,
        &format!(
            "[rotation] total_allocated_workers={}/{} state={}",
            state.total_allocated_workers, state.target_total_workers, state_path
        ),
    );
    0
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sub = args.get(1).map(|s| s.as_str()).unwrap_or("check");

    let mut accounts_path = DEFAULT_ACCOUNTS_PATH.to_string();
    let mut log_path = DEFAULT_LOG_PATH.to_string();
    let mut state_path = DEFAULT_STATE_PATH.to_string();
    let mut port: u16 = 9222;
    let mut file_id = "1vGl7sKlnXjZlF0udGLPXIONmr4IRPXSA".to_string();
    let mut gpu_pref = "T4 GPU".to_string();
    let mut timeout_secs: u64 = 180;
    let mut ports_csv = "9222,9301,9302,9303,9304,9311".to_string();
    let mut authuser: Option<u32> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--accounts" if i + 1 < args.len() => {
                accounts_path = args[i + 1].clone();
                i += 2;
            }
            "--log" if i + 1 < args.len() => {
                log_path = args[i + 1].clone();
                i += 2;
            }
            "--state" if i + 1 < args.len() => {
                state_path = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(9222);
                i += 2;
            }
            "--file-id" if i + 1 < args.len() => {
                file_id = args[i + 1].clone();
                i += 2;
            }
            "--gpu" if i + 1 < args.len() => {
                gpu_pref = args[i + 1].clone();
                i += 2;
            }
            "--timeout-sec" if i + 1 < args.len() => {
                timeout_secs = args[i + 1].parse().unwrap_or(180);
                i += 2;
            }
            "--ports" if i + 1 < args.len() => {
                ports_csv = args[i + 1].clone();
                i += 2;
            }
            "--authuser" if i + 1 < args.len() => {
                authuser = args[i + 1].parse::<u32>().ok();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let code = match sub {
        "probe-profiles" => cmd_probe_profiles(),
        "probe-firefox" => cmd_probe_firefox(&log_path),
        "discover" => cmd_discover(&ports_csv, &accounts_path, &log_path),
        "list-authusers" => cmd_list_authusers(port),
        "grab" => cmd_grab(port, &file_id, authuser, &log_path),
        "check" => cmd_check(&accounts_path, &log_path, &state_path, timeout_secs),
        "disconnect" => cmd_disconnect(port, &file_id, authuser, &log_path),
        "launch" => match recover_colab_session(port, &file_id, authuser, &gpu_pref, timeout_secs, &log_path, "manual") {
            Ok(_) => 0,
            Err(e) => {
                log_line(&log_path, &format!("[launch] FAILED: {}", e));
                1
            }
        },
        "dump-output" => {
            match find_or_open_colab_tab(port, &file_id, authuser) {
                Ok((tab_id, ws_url)) => {
                    if let Ok(mut client) = CdpClient::connect(&ws_url) {
                        let h = inspect_colab_health(port, &tab_id, &mut client);
                        println!("HEALTH: gpu='{}' running={} cu={:?} connect='{}' too_many={} run_anyway={} err={}({}) last_round='{}'",
                            h.connected_gpu, h.any_cell_running, h.cu_available, h.connect_text, h.too_many_sessions, h.run_anyway_dialog, h.has_error_output, h.error_snippet, h.last_round_line);
                        if let Ok(dlgs) = client.eval_js(&format!(
                            "{}\nqueryAllDeep(document, 'mwc-dialog[open], md-dialog[open], [role=\"dialog\"], [role=\"alertdialog\"], colab-dialog[open]').map(d => collectTextDeep(d, []).join(' | '))",
                            DEEP_HELPERS
                        )) {
                            println!("DIALOGS: {}", dlgs);
                        }
                    }
                    for (idx, blob) in read_iframe_outputs(port, &tab_id).iter().enumerate() {
                        let lines: Vec<&str> = blob.lines().collect();
                        println!("=== IFRAME {} ({} lines) ===", idx, lines.len());
                        let start = lines.len().saturating_sub(35);
                        for l in &lines[start..] {
                            println!("  {}", l);
                        }
                    }
                    0
                }
                Err(e) => {
                    eprintln!("err: {}", e);
                    1
                }
            }
        }
        _ => {
            eprintln!("Usage: colab-keepalive <probe-profiles|check|disconnect|launch> [options]");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_metric_gb_reads_colab_connect_text() {
        let txt = "done | Focus the last run cell | Connected to Python 3 Google Compute Engine backend (GPU) RAM: 2.32 GB/12.67 GB Disk: 4.57 GB/235.68 GB | RAM | Disk";
        assert_eq!(parse_metric_gb(txt, "RAM"), Some(2.32));
        assert_eq!(parse_metric_gb(txt, "Disk"), Some(4.57));
        assert_eq!(parse_metric_gb("RAM: 512 MB/12.67 GB", "RAM"), Some(0.5));
        assert_eq!(parse_metric_gb("Disk: 1.5 TB/2.0 TB", "Disk"), Some(1536.0));
        assert_eq!(parse_metric_gb("Connected to GPU", "RAM"), None);
    }

    #[test]
    fn has_progress_detects_ram_disk_round_and_output_changes() {
        let base = ProgressSample {
            ram_gb: Some(2.32),
            disk_gb: Some(4.01),
            last_round_line: String::new(),
            output_len: 100,
            output_hash: fnv1a_update(0xcbf29ce484222325, b"hello"),
        };
        assert!(!has_progress(&base, &base));

        // Tiny jitter is ignored
        let jitter = ProgressSample {
            ram_gb: Some(2.34),
            disk_gb: Some(4.015),
            ..base.clone()
        };
        assert!(!has_progress(&base, &jitter));

        // Disk climbing as seen in live Colab logs (4.01 -> 4.13 GB)
        let disk_up = ProgressSample {
            disk_gb: Some(4.13),
            ..base.clone()
        };
        assert!(has_progress(&base, &disk_up));

        // RAM climbing as seen in live Colab logs (2.32 -> 3.18 GB)
        let ram_up = ProgressSample {
            ram_gb: Some(3.18),
            ..base.clone()
        };
        assert!(has_progress(&base, &ram_up));

        // Output growth or hash change
        let out_grow = ProgressSample {
            output_len: 120,
            ..base.clone()
        };
        assert!(has_progress(&base, &out_grow));

        let out_changed = ProgressSample {
            output_hash: fnv1a_update(0xcbf29ce484222325, b"world"),
            ..base.clone()
        };
        assert!(has_progress(&base, &out_changed));

        // New round line
        let round_changed = ProgressSample {
            last_round_line: "[round 2] START".to_string(),
            ..base
        };
        assert!(has_progress(
            &ProgressSample::default(),
            &round_changed
        ));
    }

    #[test]
    fn healthy_or_active_requires_connected_gpu_and_no_errors() {
        assert!(is_session_healthy_or_active(false, "GPU", true, false, false, false, false));
        assert!(is_session_healthy_or_active(false, "GPU", false, true, false, false, false));
        assert!(!is_session_healthy_or_active(false, "GPU", false, false, false, false, false));
        assert!(!is_session_healthy_or_active(true, "GPU", true, true, false, false, false));
        assert!(!is_session_healthy_or_active(false, "", true, true, false, false, false));
        assert!(!is_session_healthy_or_active(false, "GPU", true, true, true, false, false));
        assert!(!is_session_healthy_or_active(false, "GPU", true, true, false, true, false));
        assert!(!is_session_healthy_or_active(false, "GPU", true, true, false, false, true));
    }

    #[test]
    fn account_status_deserializes_legacy_state_json() {
        let raw = r#"{
            "updated_utc": "2026-12-25T23:24:21Z",
            "target_total_workers": 22,
            "total_allocated_workers": 0,
            "accounts": [{
                "name": "ultra_1_soloudsolous",
                "email": "soloudsolous@gmail.com",
                "cdp_port": 9222,
                "notebook_file_id": "abc",
                "status": "failed:timeout after 180s waiting for GPU round line",
                "connected_gpu": "GPU",
                "cu_available": null,
                "allocated_workers": 0,
                "allocation_reason": "inactive",
                "last_round_line": "",
                "interventions": 1,
                "last_failover_sec": null,
                "updated_utc": "2026-12-25T23:24:21Z"
            }]
        }"#;
        let state: KeepaliveState = serde_json::from_str(raw).expect("parse legacy state");
        assert_eq!(state.accounts.len(), 1);
        assert_eq!(state.accounts[0].last_ram_gb, None);
        assert_eq!(state.accounts[0].last_disk_gb, None);
        assert_eq!(state.accounts[0].last_output_len, 0);
        assert_eq!(state.accounts[0].last_output_hash, 0);
    }
}
