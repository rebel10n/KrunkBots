//! Zero-dependency Rust core exposing a pure C11 ABI for canonical `KRBOT1`
//! MLP inference (`48 -> 128 (ReLU) -> 64 (ReLU) -> 14 (Identity)`).
//!
//! Uses exact left-to-right IEEE-754 non-FMA summation (`acc = acc + w * x`)
//! matching `engine/kr-bots/src/policy.rs` and `KrunkNative/shared/src/bot_policy.c`.

use std::ffi::{c_char, c_int, CStr};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub const KRBOT_MAGIC: [u8; 8] = *b"KRBOT1\0\0";
pub const KRBOT_HEADER_BYTES: usize = 24;
pub const OBS_DIM: usize = 48;
pub const H1_DIM: usize = 128;
pub const H2_DIM: usize = 64;
pub const ACT_DIM: usize = 14;
pub const W1_LEN: usize = OBS_DIM * H1_DIM;
pub const W2_LEN: usize = H1_DIM * H2_DIM;
pub const W3_LEN: usize = H2_DIM * ACT_DIM;
pub const TOTAL_PARAMS: usize = W1_LEN + H1_DIM + W2_LEN + H2_DIM + W3_LEN + ACT_DIM;
pub const KRBOT_FILE_BYTES: usize = KRBOT_HEADER_BYTES + TOTAL_PARAMS * 4;
pub const MAX_ABS_WEIGHT: f32 = 100.0;

pub const KR_BOT_OK: c_int = 0;
pub const KR_BOT_ERR_NULL: c_int = -1;
pub const KR_BOT_ERR_NOT_INIT: c_int = -2;
pub const KR_BOT_ERR_INVALID_ARG: c_int = -3;
pub const KR_BOT_ERR_IO: c_int = -4;
pub const KR_BOT_ERR_FORMAT: c_int = -5;
pub const KR_BOT_ERR_NO_WEIGHTS: c_int = -6;

pub const KR_BOT_PROFILE_UNKNOWN: u32 = 0;
pub const KR_BOT_PROFILE_KRUNK_IO: u32 = 1;
pub const KR_BOT_PROFILE_KRUNKER_IO: u32 = 2;

static VERSION_CSTR: &[u8] = b"kr_bot_core/0.1.0 (KRBOT1 48->128->64->14)\0";
static INFERENCE_COUNT: AtomicU64 = AtomicU64::new(0);

/// C ABI decision struct returned by policy inference.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrBotDecision {
    pub yaw_delta: f32,
    pub pitch_delta: f32,
    pub move_z: f32,
    pub move_x: f32,
    pub strafe: f32,
    pub fire: u8,
    pub reload: u8,
    pub jump: u8,
    pub crouch: u8,
    pub sprint: u8,
    pub _pad: [u8; 3],
    pub raw: [f32; ACT_DIM],
}

impl Default for KrBotDecision {
    fn default() -> Self {
        Self {
            yaw_delta: 0.0,
            pitch_delta: 0.0,
            move_z: 0.0,
            move_x: 0.0,
            strafe: 0.0,
            fire: 0,
            reload: 0,
            jump: 0,
            crouch: 0,
            sprint: 0,
            _pad: [0; 3],
            raw: [0.0; ACT_DIM],
        }
    }
}

#[derive(Clone)]
struct PolicyWeights {
    w1: Box<[f32; W1_LEN]>,
    b1: [f32; H1_DIM],
    w2: Box<[f32; W2_LEN]>,
    b2: [f32; H2_DIM],
    w3: Box<[f32; W3_LEN]>,
    b3: [f32; ACT_DIM],
}

struct CoreState {
    profile_id: u32,
    features: [f32; OBS_DIM],
    weights: Option<PolicyWeights>,
}

static STATE: Mutex<Option<CoreState>> = Mutex::new(None);

#[inline]
fn safe_tanh(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    x.clamp(-10.0, 10.0).tanh()
}

#[inline]
fn safe_sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
}

#[inline]
fn decode_action(raw: [f32; ACT_DIM]) -> KrBotDecision {
    let move_z = safe_tanh(raw[0]);
    let move_x = safe_tanh(raw[1]);
    let jump = (safe_sigmoid(raw[2]) > 0.5) as u8;
    let crouch = (safe_sigmoid(raw[3]) > 0.5) as u8;
    let fire = (safe_sigmoid(raw[4]) > 0.5) as u8;
    let yaw_delta = safe_tanh(raw[5]);
    let pitch_delta = safe_tanh(raw[6]);
    let reload = (safe_sigmoid(raw[7]) > 0.5) as u8;
    let strafe = safe_tanh(raw[8]);
    let sprint = (move_z > 0.5 && crouch == 0) as u8;

    KrBotDecision {
        yaw_delta,
        pitch_delta,
        move_z,
        move_x,
        strafe,
        fire,
        reload,
        jump,
        crouch,
        sprint,
        _pad: [0; 3],
        raw,
    }
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn parse_krbot_bytes(bytes: &[u8]) -> Result<PolicyWeights, c_int> {
    if bytes.len() < KRBOT_HEADER_BYTES || bytes[..8] != KRBOT_MAGIC {
        return Err(KR_BOT_ERR_FORMAT);
    }
    let obs = read_u32_le(bytes, 8) as usize;
    let h1 = read_u32_le(bytes, 12) as usize;
    let h2 = read_u32_le(bytes, 16) as usize;
    let act = read_u32_le(bytes, 20) as usize;
    if (obs, h1, h2, act) != (OBS_DIM, H1_DIM, H2_DIM, ACT_DIM) {
        return Err(KR_BOT_ERR_FORMAT);
    }
    if bytes.len() != KRBOT_FILE_BYTES {
        return Err(KR_BOT_ERR_FORMAT);
    }

    let mut cursor = KRBOT_HEADER_BYTES;
    let mut read_into = |dst: &mut [f32]| -> Result<(), c_int> {
        for slot in dst.iter_mut() {
            let val = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            if !val.is_finite() || val.abs() > MAX_ABS_WEIGHT {
                return Err(KR_BOT_ERR_FORMAT);
            }
            *slot = val;
            cursor += 4;
        }
        Ok(())
    };

    let mut w1 = Box::new([0.0f32; W1_LEN]);
    let mut b1 = [0.0f32; H1_DIM];
    let mut w2 = Box::new([0.0f32; W2_LEN]);
    let mut b2 = [0.0f32; H2_DIM];
    let mut w3 = Box::new([0.0f32; W3_LEN]);
    let mut b3 = [0.0f32; ACT_DIM];

    read_into(&mut w1[..])?;
    read_into(&mut b1[..])?;
    read_into(&mut w2[..])?;
    read_into(&mut b2[..])?;
    read_into(&mut w3[..])?;
    read_into(&mut b3[..])?;

    Ok(PolicyWeights {
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
    })
}

fn load_krbot_file(path: &Path) -> Result<PolicyWeights, c_int> {
    let file = File::open(path).map_err(|_| KR_BOT_ERR_IO)?;
    let mut buf = Vec::with_capacity(KRBOT_FILE_BYTES);
    let limit = (KRBOT_FILE_BYTES as u64) + 1;
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|_| KR_BOT_ERR_IO)?;
    parse_krbot_bytes(&buf)
}

#[inline]
fn dense_forward(
    in_dim: usize,
    out_dim: usize,
    w: &[f32],
    b: &[f32],
    relu: bool,
    input: &[f32],
    output: &mut [f32],
) {
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = b[o];
        for i in 0..in_dim {
            acc += row[i] * input[i];
        }
        output[o] = if relu && acc <= 0.0 { 0.0 } else { acc };
    }
}

fn forward(weights: &PolicyWeights, obs: &[f32; OBS_DIM]) -> [f32; ACT_DIM] {
    let mut h1 = [0.0f32; H1_DIM];
    let mut h2 = [0.0f32; H2_DIM];
    let mut out = [0.0f32; ACT_DIM];
    dense_forward(OBS_DIM, H1_DIM, &weights.w1[..], &weights.b1[..], true, obs, &mut h1);
    dense_forward(H1_DIM, H2_DIM, &weights.w2[..], &weights.b2[..], true, &h1, &mut h2);
    dense_forward(H2_DIM, ACT_DIM, &weights.w3[..], &weights.b3[..], false, &h2, &mut out);
    out
}

fn lock_state() -> std::sync::MutexGuard<'static, Option<CoreState>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returns a static NUL-terminated version string.
#[no_mangle]
pub extern "C" fn kr_bot_core_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Initialize the bot core global state.
#[no_mangle]
pub extern "C" fn kr_bot_core_init() -> c_int {
    let mut guard = lock_state();
    *guard = Some(CoreState {
        profile_id: KR_BOT_PROFILE_UNKNOWN,
        features: [0.0; OBS_DIM],
        weights: None,
    });
    INFERENCE_COUNT.store(0, Ordering::Relaxed);
    KR_BOT_OK
}

/// Shut down the bot core and release loaded weights.
#[no_mangle]
pub extern "C" fn kr_bot_core_shutdown() {
    let mut guard = lock_state();
    *guard = None;
}

/// Set the active title profile (`KR_BOT_PROFILE_KRUNK_IO` or `KR_BOT_PROFILE_KRUNKER_IO`).
#[no_mangle]
pub extern "C" fn kr_bot_core_set_profile(profile_id: u32) -> c_int {
    if profile_id != KR_BOT_PROFILE_KRUNK_IO && profile_id != KR_BOT_PROFILE_KRUNKER_IO {
        return KR_BOT_ERR_INVALID_ARG;
    }
    let mut guard = lock_state();
    let Some(state) = guard.as_mut() else {
        return KR_BOT_ERR_NOT_INIT;
    };
    state.profile_id = profile_id;
    KR_BOT_OK
}

/// Get the active title profile ID (0 if uninitialized or unset).
#[no_mangle]
pub extern "C" fn kr_bot_core_get_profile() -> u32 {
    let guard = lock_state();
    guard.as_ref().map(|s| s.profile_id).unwrap_or(KR_BOT_PROFILE_UNKNOWN)
}

/// Load a canonical `KRBOT1` binary weights file (61,776 bytes).
#[no_mangle]
pub unsafe extern "C" fn kr_bot_core_load_krbot_file(path: *const c_char) -> c_int {
    if path.is_null() {
        return KR_BOT_ERR_NULL;
    }
    let Ok(cstr) = CStr::from_ptr(path).to_str() else {
        return KR_BOT_ERR_INVALID_ARG;
    };
    let weights = match load_krbot_file(Path::new(cstr)) {
        Ok(w) => w,
        Err(code) => return code,
    };
    let mut guard = lock_state();
    let Some(state) = guard.as_mut() else {
        return KR_BOT_ERR_NOT_INIT;
    };
    state.weights = Some(weights);
    KR_BOT_OK
}

/// Load canonical `KRBOT1` weights from a byte buffer in memory.
#[no_mangle]
pub unsafe extern "C" fn kr_bot_core_load_krbot_bytes(data: *const u8, len: usize) -> c_int {
    if data.is_null() {
        return KR_BOT_ERR_NULL;
    }
    let bytes = slice::from_raw_parts(data, len);
    let weights = match parse_krbot_bytes(bytes) {
        Ok(w) => w,
        Err(code) => return code,
    };
    let mut guard = lock_state();
    let Some(state) = guard.as_mut() else {
        return KR_BOT_ERR_NOT_INIT;
    };
    state.weights = Some(weights);
    KR_BOT_OK
}

/// Copy a 48-element feature vector into the core state.
#[no_mangle]
pub unsafe extern "C" fn kr_bot_core_set_features(features: *const f32, len: usize) -> c_int {
    if features.is_null() {
        return KR_BOT_ERR_NULL;
    }
    if len != OBS_DIM {
        return KR_BOT_ERR_INVALID_ARG;
    }
    let src = slice::from_raw_parts(features, OBS_DIM);
    let mut guard = lock_state();
    let Some(state) = guard.as_mut() else {
        return KR_BOT_ERR_NOT_INIT;
    };
    state.features.copy_from_slice(src);
    KR_BOT_OK
}

/// Run policy inference and populate `out_decision`.
/// If `features` is NULL and `len == 0`, uses the vector previously passed to `kr_bot_core_set_features`.
#[no_mangle]
pub unsafe extern "C" fn kr_bot_core_infer(
    features: *const f32,
    len: usize,
    out_decision: *mut KrBotDecision,
) -> c_int {
    if out_decision.is_null() {
        return KR_BOT_ERR_NULL;
    }
    let mut guard = lock_state();
    let Some(state) = guard.as_mut() else {
        return KR_BOT_ERR_NOT_INIT;
    };
    let Some(weights) = state.weights.as_ref() else {
        return KR_BOT_ERR_NO_WEIGHTS;
    };

    let obs = if features.is_null() && len == 0 {
        state.features
    } else {
        if features.is_null() || len != OBS_DIM {
            return KR_BOT_ERR_INVALID_ARG;
        }
        let src = slice::from_raw_parts(features, OBS_DIM);
        let mut buf = [0.0f32; OBS_DIM];
        buf.copy_from_slice(src);
        state.features = buf;
        buf
    };

    let raw = forward(weights, &obs);
    INFERENCE_COUNT.fetch_add(1, Ordering::Relaxed);
    *out_decision = decode_action(raw);
    KR_BOT_OK
}

/// Run policy inference and write the 14 raw MLP output logits to `out_raw`.
#[no_mangle]
pub unsafe extern "C" fn kr_bot_core_infer_raw(
    features: *const f32,
    len: usize,
    out_raw: *mut f32,
    out_len: usize,
) -> c_int {
    if out_raw.is_null() {
        return KR_BOT_ERR_NULL;
    }
    if out_len != ACT_DIM {
        return KR_BOT_ERR_INVALID_ARG;
    }
    let mut decision = KrBotDecision::default();
    let rc = kr_bot_core_infer(features, len, &mut decision as *mut KrBotDecision);
    if rc != KR_BOT_OK {
        return rc;
    }
    let dst = slice::from_raw_parts_mut(out_raw, ACT_DIM);
    dst.copy_from_slice(&decision.raw);
    KR_BOT_OK
}

/// Return the total number of successful inference calls since `kr_bot_core_init`.
#[no_mangle]
pub extern "C" fn kr_bot_core_inference_count() -> u64 {
    INFERENCE_COUNT.load(Ordering::Relaxed)
}

/// Reset the inference-call counter to zero.
#[no_mangle]
pub extern "C" fn kr_bot_core_reset_inference_count() {
    INFERENCE_COUNT.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    const RUN11_KRBOT: &str =
        "/var/tmp/krunk-data/aim_training/run11_combat_mastery/policy_weights.krbot";

    #[test]
    fn test_run11_weights_load_and_infer() {
        assert_eq!(kr_bot_core_init(), KR_BOT_OK);

        // Verify version string is non-empty UTF-8.
        let ver = unsafe { CStr::from_ptr(kr_bot_core_version()) }
            .to_str()
            .expect("valid utf-8 version");
        assert!(ver.contains("kr_bot_core"));

        // Verify profile switching for both titles.
        assert_eq!(kr_bot_core_set_profile(KR_BOT_PROFILE_KRUNK_IO), KR_BOT_OK);
        assert_eq!(kr_bot_core_get_profile(), KR_BOT_PROFILE_KRUNK_IO);
        assert_eq!(
            kr_bot_core_set_profile(KR_BOT_PROFILE_KRUNKER_IO),
            KR_BOT_OK
        );
        assert_eq!(kr_bot_core_get_profile(), KR_BOT_PROFILE_KRUNKER_IO);
        assert_eq!(kr_bot_core_set_profile(99), KR_BOT_ERR_INVALID_ARG);

        // Load real run11 weights.
        let path = CString::new(RUN11_KRBOT).unwrap();
        let rc = unsafe { kr_bot_core_load_krbot_file(path.as_ptr()) };
        assert_eq!(rc, KR_BOT_OK, "failed to load {RUN11_KRBOT}");

        // Deterministic synthetic feature vector in [-1, 1].
        let mut obs = [0.0f32; OBS_DIM];
        for (i, slot) in obs.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.17).sin() * 0.5;
        }
        assert_eq!(
            unsafe { kr_bot_core_set_features(obs.as_ptr(), obs.len()) },
            KR_BOT_OK
        );

        let mut decision = KrBotDecision::default();
        assert_eq!(
            unsafe { kr_bot_core_infer(std::ptr::null(), 0, &mut decision) },
            KR_BOT_OK
        );
        assert_eq!(kr_bot_core_inference_count(), 1);

        // All 14 raw logits must be finite and within a reasonable range.
        for (i, &v) in decision.raw.iter().enumerate() {
            assert!(v.is_finite(), "raw[{i}] is not finite: {v}");
            assert!(v.abs() < 100.0, "raw[{i}] out of expected range: {v}");
        }

        // Decoded continuous controls must be bounded in [-1, 1].
        for (name, val) in [
            ("yaw_delta", decision.yaw_delta),
            ("pitch_delta", decision.pitch_delta),
            ("move_z", decision.move_z),
            ("move_x", decision.move_x),
            ("strafe", decision.strafe),
        ] {
            assert!(val.is_finite() && (-1.0..=1.0).contains(&val), "{name}={val}");
        }

        // Binary controls must be 0 or 1.
        for (name, val) in [
            ("fire", decision.fire),
            ("reload", decision.reload),
            ("jump", decision.jump),
            ("crouch", decision.crouch),
            ("sprint", decision.sprint),
        ] {
            assert!(val <= 1, "{name}={val}");
        }

        // Second direct inference increments counter.
        let mut raw_out = [0.0f32; ACT_DIM];
        assert_eq!(
            unsafe {
                kr_bot_core_infer_raw(obs.as_ptr(), obs.len(), raw_out.as_mut_ptr(), raw_out.len())
            },
            KR_BOT_OK
        );
        assert_eq!(raw_out, decision.raw);
        assert_eq!(kr_bot_core_inference_count(), 2);

        // Invalid weights buffer must be rejected.
        let bad = b"NOTKRBT1\0\0\0\0";
        assert_eq!(
            unsafe { kr_bot_core_load_krbot_bytes(bad.as_ptr(), bad.len()) },
            KR_BOT_ERR_FORMAT
        );

        kr_bot_core_shutdown();
        assert_eq!(kr_bot_core_get_profile(), KR_BOT_PROFILE_UNKNOWN);
    }
}
