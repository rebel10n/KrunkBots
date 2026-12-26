//! `nlm2-gpu-train`: Pure-Rust dynamic CUDA Driver (libcuda.so.1) + NVRTC (libnvrtc.so)
//! 2-Layer Token-Level Residual GRU Neural AST LM (`NLM2`: `d_model=128`, `vocab=512`,
//! `ctx_win=64` tokens, full 64-step BPTT in shared memory on live Colab NVIDIA L4 GPU).
//!
//! Quantizes to compact per-row `int8` + Q12 scales/biases `NLM2` TLV (~275 KB).
//! Hard rules: ZERO Python, refuses CPU (requires live CUDA GPU).

use std::env;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

use serde_json::json;

const V: usize = 512;
const D: usize = 128;
const T: usize = 64;

// Parameter offsets (263,424 floats total):
const O_EMB: usize = 0;                          // 512 * 128 = 65536
const O_WZ1: usize = O_EMB + V * D;              // 128 * 128 = 16384
const O_UZ1: usize = O_WZ1 + D * D;              // 128 * 128 = 16384
const O_BZ1: usize = O_UZ1 + D * D;              // 128
const O_WC1: usize = O_BZ1 + D;                  // 128 * 128 = 16384
const O_UC1: usize = O_WC1 + D * D;              // 128 * 128 = 16384
const O_BC1: usize = O_UC1 + D * D;              // 128
const O_WZ2: usize = O_BC1 + D;                  // 128 * 128 = 16384
const O_UZ2: usize = O_WZ2 + D * D;              // 128 * 128 = 16384
const O_BZ2: usize = O_UZ2 + D * D;              // 128
const O_WC2: usize = O_BZ2 + D;                  // 128 * 128 = 16384
const O_UC2: usize = O_WC2 + D * D;              // 128 * 128 = 16384
const O_BC2: usize = O_UC2 + D * D;              // 128
const O_WOUT: usize = O_BC2 + D;                 // 512 * 128 = 65536
const O_BOUT: usize = O_WOUT + V * D;            // 512
const TOTAL_P: usize = O_BOUT + V;               // 263,424

const RTLD_LAZY: c_int = 1;
const RTLD_GLOBAL: c_int = 256;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;
type NvrtcProgram = *mut c_void;

const CUDA_NLM2_SRC: &str = r#"
extern "C" {

#define V 512
#define D 128
#define T 64

#define O_EMB   0
#define O_WZ1   65536
#define O_UZ1   81920
#define O_BZ1   98304
#define O_WC1   98432
#define O_UC1   114816
#define O_BC1   131200
#define O_WZ2   131328
#define O_UZ2   147712
#define O_BZ2   164096
#define O_WC2   164224
#define O_UC2   180608
#define O_BC2   196992
#define O_WOUT  197120
#define O_BOUT  262656

// One 128-thread block processes ONE 64-token sequence with full 2-layer Residual GRU
// forward + 64-step BPTT backward + exact 512-way log-softmax cross-entropy!
// Shared memory: ~170 KB? No, keep under 48 KB static smem:
// Store h1[64][128] (32 KB) in global scratch per block, and keep current-step vectors in smem (~6 KB)!
__global__ void nlm2_gru_bptt_kernel(
    const unsigned short* __restrict__ seqs, // [N_seq, 65]
    const float* __restrict__ params,
    float* __restrict__ grads,
    float* __restrict__ scratch,             // [gridDim.x, 4 * 64 * 128] = h1, z1, c1, h2_out
    float* __restrict__ loss_bits_accum,
    int batch_start,
    int batch_seqs
) {
    int b = blockIdx.x;
    if (b >= batch_seqs) return;
    int j = threadIdx.x; // 0..127 (1 thread per d_model neuron!)

    const unsigned short* seq = seqs + (size_t)(batch_start + b) * 65;
    float* sc = scratch + (size_t)b * (size_t)(6 * T * D);
    float* s_h1 = sc + 0 * T * D;
    float* s_z1 = sc + 1 * T * D;
    float* s_c1 = sc + 2 * T * D;
    float* s_h2 = sc + 3 * T * D;
    float* s_z2 = sc + 4 * T * D;
    float* s_c2 = sc + 5 * T * D;

    __shared__ float sh_x[D];
    __shared__ float sh_hp[D];
    __shared__ float sh_zh[D];
    __shared__ float sh_logits[V];
    __shared__ float sh_red[128];

    const float* emb  = params + O_EMB;
    const float* wz1  = params + O_WZ1;
    const float* uz1  = params + O_UZ1;
    const float* bz1  = params + O_BZ1;
    const float* wc1  = params + O_WC1;
    const float* uc1  = params + O_UC1;
    const float* bc1  = params + O_BC1;
    const float* wz2  = params + O_WZ2;
    const float* uz2  = params + O_UZ2;
    const float* bz2  = params + O_BZ2;
    const float* wc2  = params + O_WC2;
    const float* uc2  = params + O_UC2;
    const float* bc2  = params + O_BC2;
    const float* wout = params + O_WOUT;
    const float* bout = params + O_BOUT;

    // 1. FORWARD PASS (t = 0..63)
    float h1_prev = 0.0f;
    float h2_prev = 0.0f;
    for (int t = 0; t < T; ++t) {
        int tok = seq[t] & 511;
        sh_x[j] = emb[tok * D + j];
        sh_hp[j] = h1_prev;
        __syncthreads();

        // Layer 1 GRU
        float az1 = bz1[j];
        const float* wz1_r = wz1 + j * D;
        const float* uz1_r = uz1 + j * D;
        for (int k = 0; k < D; ++k) az1 += wz1_r[k] * sh_x[k] + uz1_r[k] * sh_hp[k];
        float z1 = 1.0f / (1.0f + expf(-fminf(fmaxf(az1, -8.0f), 8.0f)));
        sh_zh[j] = z1 * h1_prev;
        __syncthreads();

        float ac1 = bc1[j];
        const float* wc1_r = wc1 + j * D;
        const float* uc1_r = uc1 + j * D;
        for (int k = 0; k < D; ++k) ac1 += wc1_r[k] * sh_x[k] + uc1_r[k] * sh_zh[k];
        float c1 = tanhf(fminf(fmaxf(ac1, -6.0f), 6.0f));
        float h1 = (1.0f - z1) * h1_prev + z1 * c1;
        s_h1[t * D + j] = h1;
        s_z1[t * D + j] = z1;
        s_c1[t * D + j] = c1;
        h1_prev = h1;

        // Layer 2 Residual GRU (input = h1)
        sh_x[j] = h1;
        sh_hp[j] = h2_prev;
        __syncthreads();

        float az2 = bz2[j];
        const float* wz2_r = wz2 + j * D;
        const float* uz2_r = uz2 + j * D;
        for (int k = 0; k < D; ++k) az2 += wz2_r[k] * sh_x[k] + uz2_r[k] * sh_hp[k];
        float z2 = 1.0f / (1.0f + expf(-fminf(fmaxf(az2, -8.0f), 8.0f)));
        sh_zh[j] = z2 * h2_prev;
        __syncthreads();

        float ac2 = bc2[j];
        const float* wc2_r = wc2 + j * D;
        const float* uc2_r = uc2 + j * D;
        for (int k = 0; k < D; ++k) ac2 += wc2_r[k] * sh_x[k] + uc2_r[k] * sh_zh[k];
        float c2 = tanhf(fminf(fmaxf(ac2, -6.0f), 6.0f));
        float h2 = h1 + z2 * (c2 - h2_prev); // Residual skip + GRU update!
        s_h2[t * D + j] = h2;
        s_z2[t * D + j] = z2;
        s_c2[t * D + j] = c2;
        h2_prev = h2;
        __syncthreads();
    }

    // 2. BACKWARD PASS (64-step BPTT, t = 63..0)
    float dh1_next = 0.0f;
    float dh2_next = 0.0f;
    float seq_bits = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        int tok = seq[t] & 511;
        int targ = seq[t + 1] & 511;
        float h2 = s_h2[t * D + j];
        sh_x[j] = h2;
        __syncthreads();

        // Compute 512 logits (each of 128 threads computes 4 vocab logits)
        float local_max = -1e30f;
        for (int r = 0; r < 4; ++r) {
            int v = j + r * 128;
            const float* wr = wout + v * D;
            float lg = bout[v];
            for (int k = 0; k < D; ++k) lg += wr[k] * sh_x[k];
            sh_logits[v] = lg;
            if (lg > local_max) local_max = lg;
        }
        sh_red[j] = local_max;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (j < s && sh_red[j + s] > sh_red[j]) sh_red[j] = sh_red[j + s];
            __syncthreads();
        }
        float mx = sh_red[0];

        float local_sum = 0.0f;
        for (int r = 0; r < 4; ++r) {
            int v = j + r * 128;
            float ex = expf(sh_logits[v] - mx);
            sh_logits[v] = ex;
            local_sum += ex;
        }
        sh_red[j] = local_sum;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (j < s) sh_red[j] += sh_red[j + s];
            __syncthreads();
        }
        float inv_sum = 1.0f / (sh_red[0] + 1e-12f);

        // Softmax probs & output head gradient
        for (int r = 0; r < 4; ++r) {
            int v = j + r * 128;
            float p = sh_logits[v] * inv_sum;
            if (v == targ) {
                seq_bits += -log2f(fmaxf(p, 1e-7f));
            }
            float dp = p - ((v == targ) ? 1.0f : 0.0f);
            sh_logits[v] = dp;
            atomicAdd(grads + O_BOUT + v, dp);
            float* gwr = grads + O_WOUT + v * D;
            for (int k = 0; k < D; ++k) {
                atomicAdd(gwr + k, dp * sh_x[k]);
            }
        }
        __syncthreads();

        // dh2[j] = sum_v dp[v] * wout[v, j] + dh2_next
        float dh2 = dh2_next;
        for (int v = 0; v < V; ++v) dh2 += sh_logits[v] * wout[v * D + j];

        // Layer 2 backward: h2 = h1 + z2 * (c2 - h2_prev)
        float h1 = s_h1[t * D + j];
        float z2 = s_z2[t * D + j];
        float c2 = s_c2[t * D + j];
        float h2_p = (t > 0) ? s_h2[(t - 1) * D + j] : 0.0f;

        float dc2 = dh2 * z2 * (1.0f - c2 * c2);
        float dz2 = dh2 * (c2 - h2_p) * z2 * (1.0f - z2);
        atomicAdd(grads + O_BC2 + j, dc2);
        atomicAdd(grads + O_BZ2 + j, dz2);

        sh_x[j] = h1;
        sh_hp[j] = h2_p;
        sh_zh[j] = z2 * h2_p;
        __syncthreads();

        float* gwc2 = grads + O_WC2 + j * D;
        float* guc2 = grads + O_UC2 + j * D;
        float* gwz2 = grads + O_WZ2 + j * D;
        float* guz2 = grads + O_UZ2 + j * D;
        for (int k = 0; k < D; ++k) {
            atomicAdd(gwc2 + k, dc2 * sh_x[k]);
            atomicAdd(guc2 + k, dc2 * sh_zh[k]);
            atomicAdd(gwz2 + k, dz2 * sh_x[k]);
            atomicAdd(guz2 + k, dz2 * sh_hp[k]);
        }
        // Reuse sh_x=dc2, sh_hp=dz2 to propagate to h1 and h2_prev
        sh_x[j] = dc2;
        sh_hp[j] = dz2;
        __syncthreads();

        float dh1 = dh1_next + dh2; // residual skip connection!
        float dh2_p = -dh2 * z2;
        for (int k = 0; k < D; ++k) {
            dh1 += sh_x[k] * wc2[k * D + j] + sh_hp[k] * wz2[k * D + j];
            dh2_p += sh_x[k] * uc2[k * D + j] * z2 + sh_hp[k] * uz2[k * D + j];
        }
        dh2_next = fminf(fmaxf(dh2_p, -4.0f), 4.0f);

        // Layer 1 backward: h1 = (1 - z1) * h1_prev + z1 * c1
        float z1 = s_z1[t * D + j];
        float c1 = s_c1[t * D + j];
        float h1_p = (t > 0) ? s_h1[(t - 1) * D + j] : 0.0f;

        float dc1 = dh1 * z1 * (1.0f - c1 * c1);
        float dz1 = dh1 * (c1 - h1_p) * z1 * (1.0f - z1);
        atomicAdd(grads + O_BC1 + j, dc1);
        atomicAdd(grads + O_BZ1 + j, dz1);

        sh_x[j] = emb[tok * D + j];
        sh_hp[j] = h1_p;
        sh_zh[j] = z1 * h1_p;
        __syncthreads();

        float* gwc1 = grads + O_WC1 + j * D;
        float* guc1 = grads + O_UC1 + j * D;
        float* gwz1 = grads + O_WZ1 + j * D;
        float* guz1 = grads + O_UZ1 + j * D;
        for (int k = 0; k < D; ++k) {
            atomicAdd(gwc1 + k, dc1 * sh_x[k]);
            atomicAdd(guc1 + k, dc1 * sh_zh[k]);
            atomicAdd(gwz1 + k, dz1 * sh_x[k]);
            atomicAdd(guz1 + k, dz1 * sh_hp[k]);
        }
        sh_x[j] = dc1;
        sh_hp[j] = dz1;
        __syncthreads();

        float d_emb = 0.0f;
        float dh1_p = dh1 * (1.0f - z1);
        for (int k = 0; k < D; ++k) {
            d_emb += sh_x[k] * wc1[k * D + j] + sh_hp[k] * wz1[k * D + j];
            dh1_p += sh_x[k] * uc1[k * D + j] * z1 + sh_hp[k] * uz1[k * D + j];
        }
        atomicAdd(grads + O_EMB + tok * D + j, d_emb);
        dh1_next = fminf(fmaxf(dh1_p, -4.0f), 4.0f);
        __syncthreads();
    }

    sh_red[j] = seq_bits;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (j < s) sh_red[j] += sh_red[j + s];
        __syncthreads();
    }
    if (j == 0) {
        atomicAdd(loss_bits_accum, sh_red[0]);
    }
}

__global__ void nlm2_adam_step(
    float* __restrict__ params,
    const float* __restrict__ grads,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int n_params,
    float inv_toks,
    float lr,
    float bc1,
    float bc2,
    float wd
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_params) return;
    float g = grads[i] * inv_toks + wd * params[i];
    if (g > 5.0f) g = 5.0f;
    if (g < -5.0f) g = -5.0f;
    float m = 0.9f * m_buf[i] + 0.1f * g;
    float v = 0.999f * v_buf[i] + 0.001f * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    float np = params[i] - lr * (m / bc1) / (sqrtf(v / bc2) + 1e-8f);
    if (np > 4.0f) np = 4.0f;
    if (np < -4.0f) np = -4.0f;
    params[i] = np;
}

}
"#;

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let ptr = dlsym(handle, c.as_ptr());
    if ptr.is_null() { return Err(format!("missing symbol {}", name)); }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn open_any_lib(names: &[&str]) -> Result<*mut c_void, String> {
    for &n in names {
        let c = CString::new(n).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_LAZY | RTLD_GLOBAL);
        if !h.is_null() { return Ok(h); }
    }
    Err(format!("could not dlopen {:?}", names))
}

fn check_cu(code: CuResult, op: &str) -> Result<(), String> {
    if code == 0 { Ok(()) } else { Err(format!("CUDA error {} in {}", code, op)) }
}

fn xavier_init() -> Vec<f32> {
    let mut rng: u64 = 0x243f_6a88_85a3_08d3;
    let mut next_u = |scale: f32| -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = ((rng & 0xFFFF) as f32) / 32768.0 - 1.0;
        u * scale
    };
    let mut p = vec![0.0f32; TOTAL_P];
    let s_mat = (1.0f32 / (D as f32)).sqrt();
    for i in O_EMB..O_WZ1 { p[i] = next_u(0.15); }
    for i in O_WZ1..O_BZ1 { p[i] = next_u(s_mat); }
    for i in O_WC1..O_BC1 { p[i] = next_u(s_mat); }
    for i in O_WZ2..O_BZ2 { p[i] = next_u(s_mat); }
    for i in O_WC2..O_BC2 { p[i] = next_u(s_mat); }
    for i in O_WOUT..O_BOUT { p[i] = next_u(s_mat * 0.5); }
    // Initialize update-gate biases slightly negative (-0.5) for smooth recurrence
    for i in O_BZ1..O_WC1 { p[i] = -0.5; }
    for i in O_BZ2..O_WC2 { p[i] = -0.5; }
    p
}

/// Quantize a `[rows x cols]` matrix per-row to `int8` + `f32` scale (stored as Q12 `u16`).
fn quantize_matrix_int8(out: &mut Vec<u8>, mat: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |acc, &x| acc.max(x.abs())).max(1e-5);
        let scale_q12 = ((max_abs / 127.0) * 4096.0).round().clamp(1.0, 65535.0) as u16;
        let inv_scale = 4096.0 / (scale_q12 as f32);
        out.extend_from_slice(&scale_q12.to_le_bytes());
        for &x in row {
            let q = (x * inv_scale).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
}

fn push_bias_q12(out: &mut Vec<u8>, bias: &[f32]) {
    for &b in bias {
        let q = (b * 4096.0).round().clamp(-32767.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let in_path = args.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("nlm2_train_v1.bin"));
    let out_payload = args.get(2).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("nlm2_v1_payload.bin"));
    let out_json = args.get(3).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("nlm2_v1_metrics.json"));

    let raw = fs::read(&in_path).expect("read nlm2_train_v1.bin");
    assert_eq!(&raw[0..4], b"N2TR");
    let n_seqs = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let vocab_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    let vocab_bytes = &raw[12..12 + vocab_len];
    let seq_bytes = &raw[12 + vocab_len..];
    assert_eq!(seq_bytes.len(), n_seqs * 65 * 2);

    unsafe {
        let cuda_lib = open_any_lib(&["libcuda.so.1", "libcuda.so"]).expect("libcuda");
        let nvrtc_lib = open_any_lib(&["libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so", "/usr/local/cuda/lib64/libnvrtc.so"]).expect("libnvrtc");

        let cu_init: unsafe extern "C" fn(c_uint) -> CuResult = load_sym(cuda_lib, "cuInit").unwrap();
        let cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult = load_sym(cuda_lib, "cuDeviceGetCount").unwrap();
        let cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult = load_sym(cuda_lib, "cuDeviceGet").unwrap();
        let cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult = load_sym(cuda_lib, "cuDeviceGetName").unwrap();
        let cu_device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult =
            load_sym(cuda_lib, "cuDeviceTotalMem_v2").or_else(|_| load_sym(cuda_lib, "cuDeviceTotalMem")).unwrap();
        let cu_device_get_attr: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult = load_sym(cuda_lib, "cuDeviceGetAttribute").unwrap();
        let cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult =
            load_sym(cuda_lib, "cuCtxCreate_v2").or_else(|_| load_sym(cuda_lib, "cuCtxCreate")).unwrap();
        let cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult = load_sym(cuda_lib, "cuModuleLoadData").unwrap();
        let cu_module_get_fn: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult = load_sym(cuda_lib, "cuModuleGetFunction").unwrap();
        let cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult = load_sym(cuda_lib, "cuMemAlloc_v2").or_else(|_| load_sym(cuda_lib, "cuMemAlloc")).unwrap();
        let cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult = load_sym(cuda_lib, "cuMemFree_v2").or_else(|_| load_sym(cuda_lib, "cuMemFree")).unwrap();
        let cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult = load_sym(cuda_lib, "cuMemcpyHtoD_v2").or_else(|_| load_sym(cuda_lib, "cuMemcpyHtoD")).unwrap();
        let cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult = load_sym(cuda_lib, "cuMemcpyDtoH_v2").or_else(|_| load_sym(cuda_lib, "cuMemcpyDtoH")).unwrap();
        let cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult = load_sym(cuda_lib, "cuMemsetD8_v2").or_else(|_| load_sym(cuda_lib, "cuMemsetD8")).unwrap();
        let cu_launch_kernel: unsafe extern "C" fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CuResult = load_sym(cuda_lib, "cuLaunchKernel").unwrap();
        let cu_ctx_synchronize: unsafe extern "C" fn() -> CuResult = load_sym(cuda_lib, "cuCtxSynchronize").unwrap();
        let cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult = load_sym(cuda_lib, "cuCtxDestroy_v2").or_else(|_| load_sym(cuda_lib, "cuCtxDestroy")).unwrap();
        let cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult = load_sym(cuda_lib, "cuModuleUnload").unwrap();

        let nvrtc_create: unsafe extern "C" fn(*mut NvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int = load_sym(nvrtc_lib, "nvrtcCreateProgram").unwrap();
        let nvrtc_compile: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int = load_sym(nvrtc_lib, "nvrtcCompileProgram").unwrap();
        let nvrtc_get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int = load_sym(nvrtc_lib, "nvrtcGetPTXSize").unwrap();
        let nvrtc_get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int = load_sym(nvrtc_lib, "nvrtcGetPTX").unwrap();
        let nvrtc_destroy: unsafe extern "C" fn(*mut NvrtcProgram) -> c_int = load_sym(nvrtc_lib, "nvrtcDestroyProgram").unwrap();

        check_cu(cu_init(0), "cuInit").unwrap();
        let mut count: c_int = 0;
        check_cu(cu_device_get_count(&mut count), "cuDeviceGetCount").unwrap();
        if count <= 0 {
            eprintln!("FATAL: no CUDA GPU found (CPU training forbidden)");
            std::process::exit(1);
        }
        let mut dev: CuDevice = 0;
        check_cu(cu_device_get(&mut dev, 0), "cuDeviceGet").unwrap();
        let mut name_buf = [0i8; 256];
        check_cu(cu_device_get_name(name_buf.as_mut_ptr(), 256, dev), "cuDeviceGetName").unwrap();
        let gpu_name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().to_string();
        let mut total_mem: usize = 0;
        check_cu(cu_device_total_mem(&mut total_mem, dev), "cuDeviceTotalMem").unwrap();
        let mut sm_major: c_int = 7;
        let mut sm_minor: c_int = 5;
        let _ = cu_device_get_attr(&mut sm_major, 75, dev);
        let _ = cu_device_get_attr(&mut sm_minor, 76, dev);
        println!("[gpu] device=\"{}\" sm={}.{} vram_mb={} seqs={} params={}",
            gpu_name, sm_major, sm_minor, total_mem / (1024 * 1024), n_seqs, TOTAL_P);

        let mut ctx: CuContext = ptr::null_mut();
        check_cu(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate").unwrap();

        let src_c = CString::new(CUDA_NLM2_SRC).unwrap();
        let prog_name = CString::new("nlm2.cu").unwrap();
        let mut prog: NvrtcProgram = ptr::null_mut();
        assert_eq!(nvrtc_create(&mut prog, src_c.as_ptr(), prog_name.as_ptr(), 0, ptr::null(), ptr::null()), 0);
        let arch_opt = CString::new(format!("--gpu-architecture=compute_{}{}", sm_major, sm_minor)).unwrap();
        let opts = [arch_opt.as_ptr()];
        assert_eq!(nvrtc_compile(prog, 1, opts.as_ptr()), 0);
        let mut ptx_sz: usize = 0;
        nvrtc_get_ptx_size(prog, &mut ptx_sz);
        let mut ptx = vec![0u8; ptx_sz];
        nvrtc_get_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
        nvrtc_destroy(&mut prog);

        let mut module: CuModule = ptr::null_mut();
        check_cu(cu_module_load_data(&mut module, ptx.as_ptr() as *const c_void), "load ptx").unwrap();
        let mut fn_bptt: CuFunction = ptr::null_mut();
        let mut fn_adam: CuFunction = ptr::null_mut();
        let n1 = CString::new("nlm2_gru_bptt_kernel").unwrap();
        let n2 = CString::new("nlm2_adam_step").unwrap();
        check_cu(cu_module_get_fn(&mut fn_bptt, module, n1.as_ptr()), "get fn_bptt").unwrap();
        check_cu(cu_module_get_fn(&mut fn_adam, module, n2.as_ptr()), "get fn_adam").unwrap();

        let batch_seqs = 64usize; // 64 x 64 = 4,096 tokens/step, ~12 MB scratch, 61 Adam steps/epoch
        let scratch_bytes = batch_seqs * 6 * T * D * 4;

        let mut d_seqs: CuDevicePtr = 0;
        let mut d_params: CuDevicePtr = 0;
        let mut d_grads: CuDevicePtr = 0;
        let mut d_m: CuDevicePtr = 0;
        let mut d_v: CuDevicePtr = 0;
        let mut d_scratch: CuDevicePtr = 0;
        let mut d_loss: CuDevicePtr = 0;

        check_cu(cu_mem_alloc(&mut d_seqs, seq_bytes.len()), "alloc seqs").unwrap();
        check_cu(cu_mem_alloc(&mut d_params, TOTAL_P * 4), "alloc params").unwrap();
        check_cu(cu_mem_alloc(&mut d_grads, TOTAL_P * 4), "alloc grads").unwrap();
        check_cu(cu_mem_alloc(&mut d_m, TOTAL_P * 4), "alloc m").unwrap();
        check_cu(cu_mem_alloc(&mut d_v, TOTAL_P * 4), "alloc v").unwrap();
        check_cu(cu_mem_alloc(&mut d_scratch, scratch_bytes), "alloc scratch").unwrap();
        check_cu(cu_mem_alloc(&mut d_loss, 4), "alloc loss").unwrap();

        let init_p = xavier_init();
        check_cu(cu_memcpy_htod(d_seqs, seq_bytes.as_ptr() as *const c_void, seq_bytes.len()), "htod seqs").unwrap();
        check_cu(cu_memcpy_htod(d_params, init_p.as_ptr() as *const c_void, TOTAL_P * 4), "htod params").unwrap();
        check_cu(cu_memset_d8(d_m, 0, TOTAL_P * 4), "zero m").unwrap();
        check_cu(cu_memset_d8(d_v, 0, TOTAL_P * 4), "zero v").unwrap();

        let t0 = Instant::now();
        let epochs = 30usize;
        let lr_init = 0.008f32;
        let wd = 1e-4f32;
        let mut step_num = 0usize;
        let mut ep_bpt = Vec::with_capacity(epochs);

        let adam_bx: c_uint = 256;
        let adam_gx: c_uint = ((TOTAL_P as c_uint) + adam_bx - 1) / adam_bx;
        let np_i32 = TOTAL_P as c_int;

        for ep in 1..=epochs {
            let frac = (ep - 1) as f32 / (epochs - 1) as f32;
            let lr = lr_init * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let mut ep_bits = 0.0f64;

            let mut bstart = 0usize;
            while bstart < n_seqs {
                let blen = (n_seqs - bstart).min(batch_seqs);
                step_num += 1;
                let bc1 = 1.0 - 0.9f32.powf(step_num as f32);
                let bc2 = 1.0 - 0.999f32.powf(step_num as f32);
                let inv_toks = 1.0f32 / ((blen * T) as f32);

                check_cu(cu_memset_d8(d_grads, 0, TOTAL_P * 4), "zero grads").unwrap();
                check_cu(cu_memset_d8(d_loss, 0, 4), "zero loss").unwrap();

                let bs_i32 = bstart as c_int;
                let bl_i32 = blen as c_int;
                let mut g_args: [*mut c_void; 7] = [
                    &d_seqs as *const _ as *mut c_void,
                    &d_params as *const _ as *mut c_void,
                    &d_grads as *const _ as *mut c_void,
                    &d_scratch as *const _ as *mut c_void,
                    &d_loss as *const _ as *mut c_void,
                    &bs_i32 as *const _ as *mut c_void,
                    &bl_i32 as *const _ as *mut c_void,
                ];
                check_cu(cu_launch_kernel(fn_bptt, blen as c_uint, 1, 1, D as c_uint, 1, 1, 0, ptr::null_mut(), g_args.as_mut_ptr(), ptr::null_mut()), "launch bptt").unwrap();

                let mut a_args: [*mut c_void; 10] = [
                    &d_params as *const _ as *mut c_void,
                    &d_grads as *const _ as *mut c_void,
                    &d_m as *const _ as *mut c_void,
                    &d_v as *const _ as *mut c_void,
                    &np_i32 as *const _ as *mut c_void,
                    &inv_toks as *const _ as *mut c_void,
                    &lr as *const _ as *mut c_void,
                    &bc1 as *const _ as *mut c_void,
                    &bc2 as *const _ as *mut c_void,
                    &wd as *const _ as *mut c_void,
                ];
                check_cu(cu_launch_kernel(fn_adam, adam_gx, 1, 1, adam_bx, 1, 1, 0, ptr::null_mut(), a_args.as_mut_ptr(), ptr::null_mut()), "launch adam").unwrap();

                let mut b_bits = 0.0f32;
                check_cu(cu_memcpy_dtoh(&mut b_bits as *mut f32 as *mut c_void, d_loss, 4), "dtoh loss").unwrap();
                ep_bits += b_bits as f64;
                bstart += blen;
            }
            check_cu(cu_ctx_synchronize(), "sync ep").unwrap();
            let bpt = ep_bits / ((n_seqs * T) as f64);
            ep_bpt.push(bpt);
            if ep == 1 || ep == 5 || ep == 10 || ep == 15 || ep == 20 || ep == epochs {
                println!("[nlm2-gpu] ep={:>2}/{} bits/tok={:.4} lr={:.5}", ep, epochs, bpt, lr);
            }
        }
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut h_params = vec![0.0f32; TOTAL_P];
        check_cu(cu_memcpy_dtoh(h_params.as_mut_ptr() as *mut c_void, d_params, TOTAL_P * 4), "dtoh params").unwrap();

        let _ = cu_mem_free(d_seqs);
        let _ = cu_mem_free(d_params);
        let _ = cu_mem_free(d_grads);
        let _ = cu_mem_free(d_m);
        let _ = cu_mem_free(d_v);
        let _ = cu_mem_free(d_scratch);
        let _ = cu_mem_free(d_loss);
        let _ = cu_module_unload(module);
        let _ = cu_ctx_destroy(ctx);

        // Serialize compact per-row int8 + Q12 scales/biases NLM2 TLV payload (~271 KB):
        // Header (16 B): ver(u16=1), d_model(u16=128), n_layers(u8=2), ctx_win(u8=64), vocab(u16=512), vocab_bytes_len(u32), reserved(u32)
        let mut payload = Vec::with_capacity(280_000);
        payload.extend_from_slice(&1u16.to_le_bytes());
        payload.extend_from_slice(&(D as u16).to_le_bytes());
        payload.push(2u8);
        payload.push(T as u8);
        payload.extend_from_slice(&(V as u16).to_le_bytes());
        payload.extend_from_slice(&(vocab_bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(vocab_bytes);

        quantize_matrix_int8(&mut payload, &h_params[O_EMB..O_WZ1], V, D);
        quantize_matrix_int8(&mut payload, &h_params[O_WZ1..O_UZ1], D, D);
        quantize_matrix_int8(&mut payload, &h_params[O_UZ1..O_BZ1], D, D);
        push_bias_q12(&mut payload, &h_params[O_BZ1..O_WC1]);
        quantize_matrix_int8(&mut payload, &h_params[O_WC1..O_UC1], D, D);
        quantize_matrix_int8(&mut payload, &h_params[O_UC1..O_BC1], D, D);
        push_bias_q12(&mut payload, &h_params[O_BC1..O_WZ2]);
        quantize_matrix_int8(&mut payload, &h_params[O_WZ2..O_UZ2], D, D);
        quantize_matrix_int8(&mut payload, &h_params[O_UZ2..O_BZ2], D, D);
        push_bias_q12(&mut payload, &h_params[O_BZ2..O_WC2]);
        quantize_matrix_int8(&mut payload, &h_params[O_WC2..O_UC2], D, D);
        quantize_matrix_int8(&mut payload, &h_params[O_UC2..O_BC2], D, D);
        push_bias_q12(&mut payload, &h_params[O_BC2..O_WOUT]);
        quantize_matrix_int8(&mut payload, &h_params[O_WOUT..O_BOUT], V, D);
        push_bias_q12(&mut payload, &h_params[O_BOUT..TOTAL_P]);

        fs::write(&out_payload, &payload).expect("write nlm2_v1_payload.bin");
        let doc = json!({
            "gpu_name": gpu_name,
            "gpu_sm": format!("{}.{}", sm_major, sm_minor),
            "gpu_vram_mb": total_mem / (1024 * 1024),
            "n_seqs": n_seqs,
            "train_tokens": n_seqs * T,
            "params": TOTAL_P,
            "epochs": epochs,
            "ep1_bpt": ep_bpt[0],
            "ep5_bpt": ep_bpt[4],
            "ep10_bpt": ep_bpt[9],
            "ep15_bpt": ep_bpt[14],
            "ep20_bpt": ep_bpt[19],
            "ep25_bpt": ep_bpt[24],
            "ep30_bpt": ep_bpt[epochs - 1],
            "gpu_ms": gpu_ms,
            "nlm2_payload_bytes": payload.len()
        });
        fs::write(&out_json, serde_json::to_string_pretty(&doc).unwrap()).expect("write json");
        println!("[summary] ep1={:.4} -> ep{}={:.4} bits/tok (delta={:+.4}) gpu_ms={:.1} payload={} B",
            ep_bpt[0], epochs, ep_bpt[epochs - 1], ep_bpt[epochs - 1] - ep_bpt[0], gpu_ms, payload.len());
        println!("NLM2_GPU_TRAIN_COMPLETE payload_bytes={}", payload.len());
    }
}
