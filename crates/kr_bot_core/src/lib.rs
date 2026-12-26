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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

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
    /* Packed in [in_dim][OUT_BLK] order for contiguous 8-wide SIMD-friendly
     * vertical dot products while preserving exact left-to-right non-FMA
     * IEEE-754 summation per output neuron. */
    w1_p: Box<[f32; W1_LEN]>,
    b1: [f32; H1_DIM],
    w2_p: Box<[f32; W2_LEN]>,
    b2: [f32; H2_DIM],
    w3_p: Box<[f32; H2_DIM * 16]>, /* 14 outputs padded to 16 (2 x 8) */
    b3: [f32; 16],
}

fn pack_weights<const IN: usize, const OUT: usize, const OUT_PAD: usize>(
    w: &[f32],
    dst: &mut [f32],
) {
    let mut o_base = 0;
    while o_base < OUT_PAD {
        let block_off = o_base * IN;
        for i in 0..IN {
            let dst_off = block_off + i * 8;
            for k in 0..8 {
                let o = o_base + k;
                dst[dst_off + k] = if o < OUT { w[o * IN + i] } else { 0.0 };
            }
        }
        o_base += 8;
    }
}

struct CoreState {
    profile_id: u32,
    features: [f32; OBS_DIM],
}

static INITIALIZED: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<CoreState>> = Mutex::new(None);
static WEIGHTS: RwLock<Option<Arc<PolicyWeights>>> = RwLock::new(None);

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
    let mut b3_raw = [0.0f32; ACT_DIM];

    read_into(&mut w1[..])?;
    read_into(&mut b1[..])?;
    read_into(&mut w2[..])?;
    read_into(&mut b2[..])?;
    read_into(&mut w3[..])?;
    read_into(&mut b3_raw[..])?;

    let mut w1_p = Box::new([0.0f32; W1_LEN]);
    let mut w2_p = Box::new([0.0f32; W2_LEN]);
    let mut w3_p = Box::new([0.0f32; H2_DIM * 16]);
    let mut b3 = [0.0f32; 16];
    pack_weights::<OBS_DIM, H1_DIM, H1_DIM>(&w1[..], &mut w1_p[..]);
    pack_weights::<H1_DIM, H2_DIM, H2_DIM>(&w2[..], &mut w2_p[..]);
    pack_weights::<H2_DIM, ACT_DIM, 16>(&w3[..], &mut w3_p[..]);
    b3[..ACT_DIM].copy_from_slice(&b3_raw);

    Ok(PolicyWeights {
        w1_p,
        b1,
        w2_p,
        b2,
        w3_p,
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dense_forward_packed8_avx2<const IN: usize, const OUT_PAD: usize, const RELU: bool>(
    w_p: &[f32],
    b: &[f32],
    input: &[f32; IN],
    output: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_ps();
    let mut o_base = 0;
    while o_base < OUT_PAD {
        let mut acc = _mm256_loadu_ps(b.as_ptr().add(o_base));
        let block_ptr = w_p.as_ptr().add(o_base * IN);
        for i in 0..IN {
            let x = _mm256_set1_ps(input[i]);
            let w = _mm256_loadu_ps(block_ptr.add(i * 8));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(w, x));
        }
        if RELU {
            acc = _mm256_max_ps(acc, zero);
        }
        _mm256_storeu_ps(output.as_mut_ptr().add(o_base), acc);
        o_base += 8;
    }
}

#[inline]
fn dense_forward_packed8_scalar<const IN: usize, const OUT_PAD: usize, const RELU: bool>(
    w_p: &[f32],
    b: &[f32],
    input: &[f32; IN],
    output: &mut [f32],
) {
    let mut o_base = 0;
    while o_base < OUT_PAD {
        let mut acc = [
            b[o_base],
            b[o_base + 1],
            b[o_base + 2],
            b[o_base + 3],
            b[o_base + 4],
            b[o_base + 5],
            b[o_base + 6],
            b[o_base + 7],
        ];
        let block = &w_p[o_base * IN..(o_base + 8) * IN];
        for i in 0..IN {
            let x = input[i];
            let base = i * 8;
            let row = &block[base..base + 8];
            acc[0] = acc[0] + row[0] * x;
            acc[1] = acc[1] + row[1] * x;
            acc[2] = acc[2] + row[2] * x;
            acc[3] = acc[3] + row[3] * x;
            acc[4] = acc[4] + row[4] * x;
            acc[5] = acc[5] + row[5] * x;
            acc[6] = acc[6] + row[6] * x;
            acc[7] = acc[7] + row[7] * x;
        }
        for k in 0..8 {
            let v = acc[k];
            output[o_base + k] = if RELU && v <= 0.0 { 0.0 } else { v };
        }
        o_base += 8;
    }
}

#[inline]
fn dense_forward_packed8<const IN: usize, const OUT_PAD: usize, const RELU: bool>(
    w_p: &[f32],
    b: &[f32],
    input: &[f32; IN],
    output: &mut [f32],
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime check confirms AVX2 support; pointers stay within slice bounds.
            unsafe {
                dense_forward_packed8_avx2::<IN, OUT_PAD, RELU>(w_p, b, input, output);
            }
            return;
        }
    }
    dense_forward_packed8_scalar::<IN, OUT_PAD, RELU>(w_p, b, input, output);
}

#[inline]
fn forward(weights: &PolicyWeights, obs: &[f32; OBS_DIM]) -> [f32; ACT_DIM] {
    let mut h1 = [0.0f32; H1_DIM];
    let mut h2 = [0.0f32; H2_DIM];
    let mut out_pad = [0.0f32; 16];
    dense_forward_packed8::<OBS_DIM, H1_DIM, true>(&weights.w1_p[..], &weights.b1, obs, &mut h1);
    dense_forward_packed8::<H1_DIM, H2_DIM, true>(&weights.w2_p[..], &weights.b2, &h1, &mut h2);
    dense_forward_packed8::<H2_DIM, 16, false>(&weights.w3_p[..], &weights.b3, &h2, &mut out_pad);
    let mut out = [0.0f32; ACT_DIM];
    out.copy_from_slice(&out_pad[..ACT_DIM]);
    out
}

fn lock_state() -> std::sync::MutexGuard<'static, Option<CoreState>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn clone_weights() -> Option<Arc<PolicyWeights>> {
    let guard = WEIGHTS.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(Arc::clone)
}

fn set_weights(weights: Option<Arc<PolicyWeights>>) {
    let mut guard = WEIGHTS.write().unwrap_or_else(|e| e.into_inner());
    *guard = weights;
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
    });
    set_weights(None);
    INITIALIZED.store(true, Ordering::Release);
    INFERENCE_COUNT.store(0, Ordering::Relaxed);
    KR_BOT_OK
}

/// Shut down the bot core and release loaded weights.
#[no_mangle]
pub extern "C" fn kr_bot_core_shutdown() {
    INITIALIZED.store(false, Ordering::Release);
    set_weights(None);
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
    if !INITIALIZED.load(Ordering::Acquire) {
        return KR_BOT_ERR_NOT_INIT;
    }
    set_weights(Some(Arc::new(weights)));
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
    if !INITIALIZED.load(Ordering::Acquire) {
        return KR_BOT_ERR_NOT_INIT;
    }
    set_weights(Some(Arc::new(weights)));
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
    if !INITIALIZED.load(Ordering::Acquire) {
        return KR_BOT_ERR_NOT_INIT;
    }
    let Some(weights) = clone_weights() else {
        return KR_BOT_ERR_NO_WEIGHTS;
    };

    let obs = if features.is_null() && len == 0 {
        let guard = lock_state();
        let Some(state) = guard.as_ref() else {
            return KR_BOT_ERR_NOT_INIT;
        };
        state.features
    } else {
        if features.is_null() || len != OBS_DIM {
            return KR_BOT_ERR_INVALID_ARG;
        }
        let src = slice::from_raw_parts(features, OBS_DIM);
        let mut buf = [0.0f32; OBS_DIM];
        buf.copy_from_slice(src);
        let mut guard = lock_state();
        let Some(state) = guard.as_mut() else {
            return KR_BOT_ERR_NOT_INIT;
        };
        state.features = buf;
        buf
    };

    let raw = forward(&weights, &obs);
    INFERENCE_COUNT.fetch_add(1, Ordering::Relaxed);
    *out_decision = decode_action(raw);
    KR_BOT_OK
}

/// Run policy inference and write the 14 raw MLP output logits to `out_raw`.
/// Skips `decode_action()` and runs `forward()` on an immutable `Arc<PolicyWeights>`.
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
    if !INITIALIZED.load(Ordering::Acquire) {
        return KR_BOT_ERR_NOT_INIT;
    }
    let Some(weights) = clone_weights() else {
        return KR_BOT_ERR_NO_WEIGHTS;
    };

    let obs = if features.is_null() && len == 0 {
        let guard = lock_state();
        let Some(state) = guard.as_ref() else {
            return KR_BOT_ERR_NOT_INIT;
        };
        state.features
    } else {
        if features.is_null() || len != OBS_DIM {
            return KR_BOT_ERR_INVALID_ARG;
        }
        let src = slice::from_raw_parts(features, OBS_DIM);
        let mut buf = [0.0f32; OBS_DIM];
        buf.copy_from_slice(src);
        buf
    };

    let raw = forward(&weights, &obs);
    INFERENCE_COUNT.fetch_add(1, Ordering::Relaxed);
    let dst = slice::from_raw_parts_mut(out_raw, ACT_DIM);
    dst.copy_from_slice(&raw);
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

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn test_dense_forward_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let weights = load_krbot_file(Path::new(RUN11_KRBOT)).expect("load run11");
        let mut obs = [0.0f32; OBS_DIM];
        for (i, slot) in obs.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.23).cos() * 0.7;
        }

        let mut h1_s = [0.0f32; H1_DIM];
        let mut h1_a = [0.0f32; H1_DIM];
        dense_forward_packed8_scalar::<OBS_DIM, H1_DIM, true>(
            &weights.w1_p[..],
            &weights.b1,
            &obs,
            &mut h1_s,
        );
        unsafe {
            dense_forward_packed8_avx2::<OBS_DIM, H1_DIM, true>(
                &weights.w1_p[..],
                &weights.b1,
                &obs,
                &mut h1_a,
            );
        }
        assert_eq!(h1_s, h1_a);

        let mut h2_s = [0.0f32; H2_DIM];
        let mut h2_a = [0.0f32; H2_DIM];
        dense_forward_packed8_scalar::<H1_DIM, H2_DIM, true>(
            &weights.w2_p[..],
            &weights.b2,
            &h1_s,
            &mut h2_s,
        );
        unsafe {
            dense_forward_packed8_avx2::<H1_DIM, H2_DIM, true>(
                &weights.w2_p[..],
                &weights.b2,
                &h1_a,
                &mut h2_a,
            );
        }
        assert_eq!(h2_s, h2_a);

        let mut o_s = [0.0f32; 16];
        let mut o_a = [0.0f32; 16];
        dense_forward_packed8_scalar::<H2_DIM, 16, false>(
            &weights.w3_p[..],
            &weights.b3,
            &h2_s,
            &mut o_s,
        );
        unsafe {
            dense_forward_packed8_avx2::<H2_DIM, 16, false>(
                &weights.w3_p[..],
                &weights.b3,
                &h2_a,
                &mut o_a,
            );
        }
        assert_eq!(o_s, o_a);
    }
}
