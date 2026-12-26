//! Pure-Rust dynamic CUDA Driver (libcuda.so.1) + NVRTC (libnvrtc.so) engine
//! for training `MGNW1` (Adapter-Isolated Multi-Game Reasoning Net & Stockfish-Distilled
//! Chess Net) and `KRBOT1` (Krunker matched-compute transfer controls) on live Colab L4 (`sm_89`).
//!
//! Hard rules:
//! - Zero Python, zero nvcc compile-time dep, zero devbox CPU training fallback.

use crate::model::{MultiGameNet, KrbotModel, KRBOT_ACT_DIM, KRBOT_H1_DIM, KRBOT_H2_DIM, KRBOT_OBS_DIM};
use crate::shard::{GameDataset, KrunkerDataset, GAME_CHESS};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::time::Instant;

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

const CUDA_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float d_silu(float x) {
    float c = fminf(fmaxf(x, -20.0f), 20.0f);
    return x / (1.0f + expf(-c));
}

__device__ __forceinline__ float d_silu_grad(float x, float dy) {
    float c = fminf(fmaxf(x, -20.0f), 20.0f);
    float s = 1.0f / (1.0f + expf(-c));
    return dy * (s + x * s * (1.0f - s));
}

// Compute Y[B, O] = X[B, I] @ W[O, I]^T + b[O]
__global__ void linear_fwd(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ b,
    float* __restrict__ Y,
    int B, int I, int O
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * O;
    if (idx >= total) return;
    int row = idx / O;
    int col = idx % O;
    const float* xr = X + (size_t)row * I;
    const float* wr = W + (size_t)col * I;
    float acc = b[col];
    for (int i = 0; i < I; ++i) {
        acc += xr[i] * wr[i];
    }
    Y[idx] = acc;
}

// Linear forward + SiLU activation (stores pre-activation Z for backward)
__global__ void linear_silu_fwd(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ b,
    float* __restrict__ Z,
    float* __restrict__ Y,
    int B, int I, int O
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * O;
    if (idx >= total) return;
    int row = idx / O;
    int col = idx % O;
    const float* xr = X + (size_t)row * I;
    const float* wr = W + (size_t)col * I;
    float acc = b[col];
    for (int i = 0; i < I; ++i) {
        acc += xr[i] * wr[i];
    }
    Z[idx] = acc;
    Y[idx] = d_silu(acc);
}

// Residual add + linear forward: Y[B, O] = skip[B, O] + X[B, I] @ W[O, I]^T + b[O]
__global__ void linear_res_add_fwd(
    const float* __restrict__ skip,
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ b,
    float* __restrict__ Y,
    int B, int I, int O
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * O;
    if (idx >= total) return;
    int row = idx / O;
    int col = idx % O;
    const float* xr = X + (size_t)row * I;
    const float* wr = W + (size_t)col * I;
    float acc = b[col];
    for (int i = 0; i < I; ++i) {
        acc += xr[i] * wr[i];
    }
    Y[idx] = skip[idx] + acc;
}

// Per-sample LayerNorm forward (one block per sample, blockDim <= 256)
__global__ void layernorm_fwd(
    const float* __restrict__ X,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ Y,
    float* __restrict__ x_hat_out,
    float* __restrict__ inv_std_out,
    int B, int D, int apply_silu
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* xr = X + (size_t)b * D;
    float* yr = Y + (size_t)b * D;
    float* xhr = x_hat_out + (size_t)b * D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    __shared__ float smem[256];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)D;

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = xr[i] - mean;
        vsum += diff * diff;
    }
    smem[threadIdx.x] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / (float)D + 1e-5f);
    if (threadIdx.x == 0) inv_std_out[b] = inv_std;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xh = (xr[i] - mean) * inv_std;
        xhr[i] = xh;
        float val = xh * gamma[i] + beta[i];
        yr[i] = apply_silu ? d_silu(val) : val;
    }
}

// Per-sample LayerNorm (+ optional SiLU) backward
__global__ void layernorm_bwd(
    const float* __restrict__ dY,
    const float* __restrict__ x_hat,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ inv_std,
    float* __restrict__ dX,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int B, int D, int apply_silu
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* dyr = dY + (size_t)b * D;
    const float* xhr = x_hat + (size_t)b * D;
    float* dxr = dX + (size_t)b * D;
    float istd = inv_std[b];

    __shared__ float s1[256];
    __shared__ float s2[256];
    float sum_dg = 0.0f;
    float sum_dg_xh = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dy = dyr[i];
        if (apply_silu) {
            float ln_out = xhr[i] * gamma[i] + beta[i];
            dy = d_silu_grad(ln_out, dy);
        }
        atomicAdd(&dgamma[i], dy * xhr[i]);
        atomicAdd(&dbeta[i], dy);
        float dxhat = dy * gamma[i];
        sum_dg += dxhat;
        sum_dg_xh += dxhat * xhr[i];
    }
    s1[threadIdx.x] = sum_dg;
    s2[threadIdx.x] = sum_dg_xh;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s1[threadIdx.x] += s1[threadIdx.x + s];
            s2[threadIdx.x] += s2[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_D = 1.0f / (float)D;
    float m1 = s1[0] * inv_D;
    float m2 = s2[0] * inv_D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float dy = dyr[i];
        if (apply_silu) {
            float ln_out = xhr[i] * gamma[i] + beta[i];
            dy = d_silu_grad(ln_out, dy);
        }
        float dxhat = dy * gamma[i];
        dxr[i] = istd * (dxhat - m1 - xhr[i] * m2);
    }
}

// Elementwise SiLU backward: dZ = dY * silu'(Z)
__global__ void silu_bwd(
    const float* __restrict__ Z,
    const float* __restrict__ dY,
    float* __restrict__ dZ,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dZ[i] = d_silu_grad(Z[i], dY[i]);
}

// Accumulate dW[O, I] += dY[B, O]^T @ X[B, I] and db[O] += sum_b dY[B, O]
__global__ void linear_bwd_w(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW,
    float* __restrict__ db,
    int B, int I, int O
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = O * I;
    if (idx >= total) return;
    int o = idx / I;
    int i = idx % I;
    float acc = 0.0f;
    for (int b = 0; b < B; ++b) {
        acc += dY[(size_t)b * O + o] * X[(size_t)b * I + i];
    }
    dW[idx] += acc;
    if (i == 0) {
        float bs = 0.0f;
        for (int b = 0; b < B; ++b) bs += dY[(size_t)b * O + o];
        db[o] += bs;
    }
}

// Compute dX[B, I] = dY[B, O] @ W[O, I] (add_to_dx=1 adds onto existing skip grad)
__global__ void linear_bwd_x(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    float* __restrict__ dX,
    int B, int I, int O, int add_to_dx
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * I;
    if (idx >= total) return;
    int b = idx / I;
    int i = idx % I;
    float acc = 0.0f;
    for (int o = 0; o < O; ++o) {
        acc += dY[(size_t)b * O + o] * W[(size_t)o * I + i];
    }
    dX[idx] = add_to_dx ? (dX[idx] + acc) : acc;
}

// Fused Chess factorized (from[64] + to[64]) policy CE + value tanh-MSE loss & grad
__global__ void chess_head_loss_grad(
    const float* __restrict__ pol_logits, // [B, 128]
    const float* __restrict__ val_raw,    // [B]
    const int* __restrict__ hard_targets, // [B] (from*64 + to)
    const float* __restrict__ val_targets,// [B]
    float* __restrict__ d_pol,            // [B, 128]
    float* __restrict__ d_val,            // [B]
    float* __restrict__ stats,            // [0]=pol_loss, [1]=val_mse, [2]=top1_exact, [3]=from_ok, [4]=to_ok
    int B,
    float inv_B,
    float val_weight
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* lg = pol_logits + (size_t)b * 128;
    float* dg = d_pol + (size_t)b * 128;
    int tgt = hard_targets[b];
    int tf = (tgt >> 6) & 63;
    int tt = tgt & 63;

    // From logits [0..63]
    float mf = lg[0]; int bf = 0;
    for (int i = 1; i < 64; ++i) { if (lg[i] > mf) { mf = lg[i]; bf = i; } }
    float sf = 0.0f;
    for (int i = 0; i < 64; ++i) sf += expf(lg[i] - mf);
    float loss_f = -(lg[tf] - mf - logf(sf));
    for (int i = 0; i < 64; ++i) {
        float p = expf(lg[i] - mf) / sf;
        dg[i] = (p - (i == tf ? 1.0f : 0.0f)) * inv_B;
    }

    // To logits [64..127]
    float mt = lg[64]; int bt = 0;
    for (int i = 1; i < 64; ++i) { if (lg[64 + i] > mt) { mt = lg[64 + i]; bt = i; } }
    float st = 0.0f;
    for (int i = 0; i < 64; ++i) st += expf(lg[64 + i] - mt);
    float loss_t = -(lg[64 + tt] - mt - logf(st));
    for (int i = 0; i < 64; ++i) {
        float p = expf(lg[64 + i] - mt) / st;
        dg[64 + i] = (p - (i == tt ? 1.0f : 0.0f)) * inv_B;
    }

    // Value head: tanh + MSE
    float vr = fminf(fmaxf(val_raw[b], -12.0f), 12.0f);
    float vp = tanhf(vr);
    float vt = val_targets[b];
    float verr = vp - vt;
    float vmse = verr * verr;
    d_val[b] = val_weight * 2.0f * verr * (1.0f - vp * vp) * inv_B;

    atomicAdd(&stats[0], (loss_f + loss_t) * inv_B);
    atomicAdd(&stats[1], vmse * inv_B);
    if (bf == tf && bt == tt) atomicAdd(&stats[2], 1.0f);
    if (bf == tf) atomicAdd(&stats[3], 1.0f);
    if (bt == tt) atomicAdd(&stats[4], 1.0f);
}

// Fused soft-policy CE + value tanh-MSE loss & grad (Othello / Connect4 / Go9)
__global__ void soft_head_loss_grad(
    const float* __restrict__ pol_logits,  // [B, A]
    const float* __restrict__ val_raw,     // [B]
    const float* __restrict__ soft_targets,// [B, A]
    const float* __restrict__ val_targets, // [B]
    float* __restrict__ d_pol,             // [B, A]
    float* __restrict__ d_val,             // [B]
    float* __restrict__ stats,             // [0]=pol_loss, [1]=val_mse, [2]=top1_exact
    int B, int A,
    float inv_B,
    float val_weight
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* lg = pol_logits + (size_t)b * A;
    const float* pt = soft_targets + (size_t)b * A;
    float* dg = d_pol + (size_t)b * A;

    float mx = lg[0]; int bp = 0; int bt = 0; float mt = pt[0];
    for (int a = 1; a < A; ++a) {
        if (lg[a] > mx) { mx = lg[a]; bp = a; }
        if (pt[a] > mt) { mt = pt[a]; bt = a; }
    }
    float sm = 0.0f;
    for (int a = 0; a < A; ++a) sm += expf(lg[a] - mx);
    float lse = logf(sm);
    float ploss = 0.0f;
    for (int a = 0; a < A; ++a) {
        float lp = lg[a] - mx - lse;
        float p = expf(lp);
        ploss -= pt[a] * lp;
        dg[a] = (p - pt[a]) * inv_B;
    }

    float vr = fminf(fmaxf(val_raw[b], -12.0f), 12.0f);
    float vp = tanhf(vr);
    float vt = val_targets[b];
    float verr = vp - vt;
    float vmse = verr * verr;
    d_val[b] = val_weight * 2.0f * verr * (1.0f - vp * vp) * inv_B;

    atomicAdd(&stats[0], ploss * inv_B);
    atomicAdd(&stats[1], vmse * inv_B);
    if (bp == bt) atomicAdd(&stats[2], 1.0f);
}

// Compute value raw[B] = H[B, D] @ w_val[D] + b_val
__global__ void value_fwd(
    const float* __restrict__ H,
    const float* __restrict__ w_val,
    const float* __restrict__ b_val,
    float* __restrict__ val_raw,
    int B, int D
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* hr = H + (size_t)b * D;
    float acc = b_val[0];
    for (int i = 0; i < D; ++i) acc += hr[i] * w_val[i];
    val_raw[b] = acc;
}

// Accumulate value head grads and add d_val * w_val into dH[B, D]
__global__ void value_bwd(
    const float* __restrict__ d_val,
    const float* __restrict__ H,
    const float* __restrict__ w_val,
    float* __restrict__ dH,
    float* __restrict__ dw_val,
    float* __restrict__ db_val,
    int B, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) acc += d_val[b] * H[(size_t)b * D + idx];
        dw_val[idx] += acc;
        if (idx == 0) {
            float bs = 0.0f;
            for (int b = 0; b < B; ++b) bs += d_val[b];
            db_val[0] += bs;
        }
    }
    int total = B * D;
    for (int k = idx; k < total; k += gridDim.x * blockDim.x) {
        int b = k / D;
        int d = k % D;
        dH[k] += d_val[b] * w_val[d];
    }
}

// Fused AdamW update with per-element gradient clipping
__global__ void adamw_step(
    float* __restrict__ p,
    float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2,
    float wd,
    float eps,
    float grad_clip
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float grad = g[i];
    if (!isfinite(grad)) grad = 0.0f;
    grad = fminf(fmaxf(grad, -grad_clip), grad_clip);
    float mi = beta1 * m[i] + (1.0f - beta1) * grad;
    float vi = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mi;
    v[i] = vi;
    float mh = mi * inv_bc1;
    float vh = vi * inv_bc2;
    float pi = p[i];
    pi = pi - lr * (mh / (sqrtf(vh) + eps) + wd * pi);
    p[i] = pi;
    g[i] = 0.0f;
}

// ReLU forward helper for KRBOT1 (48->128->64->14)
__global__ void relu_inplace_mask(float* __restrict__ Z, float* __restrict__ Y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) Y[i] = Z[i] > 0.0f ? Z[i] : 0.0f;
}

__global__ void relu_bwd(const float* __restrict__ Z, const float* __restrict__ dY, float* __restrict__ dZ, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dZ[i] = Z[i] > 0.0f ? dY[i] : 0.0f;
}

__global__ void mse_loss_grad(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ d_pred,
    float* __restrict__ loss_out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float err = pred[i] - target[i];
    float inv_n = 1.0f / (float)n;
    d_pred[i] = 2.0f * err * inv_n;
    atomicAdd(loss_out, err * err * inv_n);
}

} // extern "C"
"#;

unsafe fn check_cu(res: CuResult, ctx: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {} in {}", res, ctx))
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("dlsym failed for {}", name));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn open_first_lib(candidates: &[&str]) -> Result<*mut c_void, String> {
    for &path in candidates {
        let c = CString::new(path).unwrap();
        let h = unsafe { dlopen(c.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
        if !h.is_null() {
            return Ok(h);
        }
    }
    Err(format!("Could not dlopen any of {:?}", candidates))
}

pub struct CudaCtx {
    pub gpu_name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub total_mb: usize,
    _ctx: CuContext,
    _mod: CuModule,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memset: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    cu_launch: unsafe extern "C" fn(
        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void,
    ) -> CuResult,
    cu_sync: unsafe extern "C" fn() -> CuResult,
    f_linear_fwd: CuFunction,
    f_linear_silu_fwd: CuFunction,
    f_linear_res_add_fwd: CuFunction,
    f_ln_fwd: CuFunction,
    f_ln_bwd: CuFunction,
    f_silu_bwd: CuFunction,
    f_linear_bwd_w: CuFunction,
    f_linear_bwd_x: CuFunction,
    f_chess_loss: CuFunction,
    f_soft_loss: CuFunction,
    f_val_fwd: CuFunction,
    f_val_bwd: CuFunction,
    f_adamw: CuFunction,
    f_relu_fwd: CuFunction,
    f_relu_bwd: CuFunction,
    f_mse_loss: CuFunction,
}

impl CudaCtx {
    pub fn init() -> Result<Self, String> {
        let cuda_lib = open_first_lib(&[
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ])?;
        let nvrtc_lib = open_first_lib(&[
            "libnvrtc.so",
            "libnvrtc.so.12",
            "/usr/local/cuda/lib64/libnvrtc.so",
            "/usr/local/cuda-12.5/lib64/libnvrtc.so",
            "/usr/local/cuda-12.4/lib64/libnvrtc.so",
            "/usr/local/cuda-12.2/lib64/libnvrtc.so",
        ])?;

        unsafe {
            let cu_init: unsafe extern "C" fn(c_uint) -> CuResult = load_sym(cuda_lib, "cuInit")?;
            let cu_dev_count: unsafe extern "C" fn(*mut c_int) -> CuResult = load_sym(cuda_lib, "cuDeviceGetCount")?;
            let cu_dev_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult = load_sym(cuda_lib, "cuDeviceGet")?;
            let cu_dev_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult = load_sym(cuda_lib, "cuDeviceGetName")?;
            let cu_dev_attr: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult = load_sym(cuda_lib, "cuDeviceGetAttribute")?;
            let cu_dev_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult = load_sym(cuda_lib, "cuDeviceTotalMem_v2")?;
            let cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult = load_sym(cuda_lib, "cuCtxCreate_v2")?;
            let cu_mod_load: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult = load_sym(cuda_lib, "cuModuleLoadData")?;
            let cu_mod_fn: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult = load_sym(cuda_lib, "cuModuleGetFunction")?;

            let cu_mem_alloc = load_sym(cuda_lib, "cuMemAlloc_v2")?;
            let cu_mem_free = load_sym(cuda_lib, "cuMemFree_v2")?;
            let cu_htod = load_sym(cuda_lib, "cuMemcpyHtoD_v2")?;
            let cu_dtoh = load_sym(cuda_lib, "cuMemcpyDtoH_v2")?;
            let cu_memset = load_sym(cuda_lib, "cuMemsetD8_v2")?;
            let cu_launch = load_sym(cuda_lib, "cuLaunchKernel")?;
            let cu_sync = load_sym(cuda_lib, "cuCtxSynchronize")?;

            check_cu(cu_init(0), "cuInit")?;
            let mut count = 0;
            check_cu(cu_dev_count(&mut count), "cuDeviceGetCount")?;
            if count <= 0 {
                return Err("No CUDA GPU devices found (refusing CPU training)".to_string());
            }
            let mut dev: CuDevice = 0;
            check_cu(cu_dev_get(&mut dev, 0), "cuDeviceGet")?;
            let mut name_buf = [0i8; 256];
            check_cu(cu_dev_name(name_buf.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let gpu_name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
            let mut sm_major = 0;
            let mut sm_minor = 0;
            let _ = cu_dev_attr(&mut sm_major, 75, dev);
            let _ = cu_dev_attr(&mut sm_minor, 76, dev);
            let mut total_bytes = 0usize;
            let _ = cu_dev_mem(&mut total_bytes, dev);

            let mut ctx: CuContext = ptr::null_mut();
            check_cu(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

            let nvrtc_create: unsafe extern "C" fn(
                *mut NvrtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char,
            ) -> c_int = load_sym(nvrtc_lib, "nvrtcCreateProgram")?;
            let nvrtc_compile: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int =
                load_sym(nvrtc_lib, "nvrtcCompileProgram")?;
            let nvrtc_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int =
                load_sym(nvrtc_lib, "nvrtcGetPTXSize")?;
            let nvrtc_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int =
                load_sym(nvrtc_lib, "nvrtcGetPTX")?;
            let nvrtc_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int =
                load_sym(nvrtc_lib, "nvrtcGetProgramLogSize")?;
            let nvrtc_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int =
                load_sym(nvrtc_lib, "nvrtcGetProgramLog")?;
            let nvrtc_destroy: unsafe extern "C" fn(*mut NvrtcProgram) -> c_int =
                load_sym(nvrtc_lib, "nvrtcDestroyProgram")?;

            let src_c = CString::new(CUDA_SRC).unwrap();
            let pname = CString::new("multigame_kernels.cu").unwrap();
            let mut prog: NvrtcProgram = ptr::null_mut();
            if nvrtc_create(&mut prog, src_c.as_ptr(), pname.as_ptr(), 0, ptr::null(), ptr::null()) != 0 {
                return Err("nvrtcCreateProgram failed".to_string());
            }
            let arch = CString::new(format!("--gpu-architecture=compute_{}{}", sm_major, sm_minor)).unwrap();
            let opts = [arch.as_ptr()];
            let cr = nvrtc_compile(prog, 1, opts.as_ptr());
            if cr != 0 {
                let mut lsz = 0usize;
                nvrtc_log_size(prog, &mut lsz);
                let mut lbuf = vec![0u8; lsz.max(1)];
                nvrtc_log(prog, lbuf.as_mut_ptr() as *mut c_char);
                nvrtc_destroy(&mut prog);
                return Err(format!("NVRTC compile failed: {}", String::from_utf8_lossy(&lbuf)));
            }
            let mut psz = 0usize;
            nvrtc_ptx_size(prog, &mut psz);
            let mut ptx = vec![0u8; psz];
            nvrtc_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
            nvrtc_destroy(&mut prog);

            let mut module: CuModule = ptr::null_mut();
            check_cu(cu_mod_load(&mut module, ptx.as_ptr() as *const c_void), "cuModuleLoadData")?;

            let get_fn = |name: &str| -> Result<CuFunction, String> {
                let cn = CString::new(name).unwrap();
                let mut f: CuFunction = ptr::null_mut();
                check_cu(cu_mod_fn(&mut f, module, cn.as_ptr()), name)?;
                Ok(f)
            };

            Ok(Self {
                gpu_name,
                sm_major,
                sm_minor,
                total_mb: total_bytes / (1024 * 1024),
                _ctx: ctx,
                _mod: module,
                cu_mem_alloc,
                cu_mem_free,
                cu_htod,
                cu_dtoh,
                cu_memset,
                cu_launch,
                cu_sync,
                f_linear_fwd: get_fn("linear_fwd")?,
                f_linear_silu_fwd: get_fn("linear_silu_fwd")?,
                f_linear_res_add_fwd: get_fn("linear_res_add_fwd")?,
                f_ln_fwd: get_fn("layernorm_fwd")?,
                f_ln_bwd: get_fn("layernorm_bwd")?,
                f_silu_bwd: get_fn("silu_bwd")?,
                f_linear_bwd_w: get_fn("linear_bwd_w")?,
                f_linear_bwd_x: get_fn("linear_bwd_x")?,
                f_chess_loss: get_fn("chess_head_loss_grad")?,
                f_soft_loss: get_fn("soft_head_loss_grad")?,
                f_val_fwd: get_fn("value_fwd")?,
                f_val_bwd: get_fn("value_bwd")?,
                f_adamw: get_fn("adamw_step")?,
                f_relu_fwd: get_fn("relu_inplace_mask")?,
                f_relu_bwd: get_fn("relu_bwd")?,
                f_mse_loss: get_fn("mse_loss_grad")?,
            })
        }
    }

    fn alloc(&self, bytes: usize) -> Result<CuDevicePtr, String> {
        let mut p: CuDevicePtr = 0;
        let sz = bytes.max(16);
        unsafe { check_cu((self.cu_mem_alloc)(&mut p, sz), "cuMemAlloc")? };
        unsafe { check_cu((self.cu_memset)(p, 0, sz), "cuMemsetD8")? };
        Ok(p)
    }

    fn free(&self, p: CuDevicePtr) {
        if p != 0 {
            unsafe { let _ = (self.cu_mem_free)(p); }
        }
    }

    fn upload_f32(&self, dst: CuDevicePtr, src: &[f32]) -> Result<(), String> {
        unsafe { check_cu((self.cu_htod)(dst, src.as_ptr() as *const c_void, src.len() * 4), "cuMemcpyHtoD") }
    }

    fn upload_i32(&self, dst: CuDevicePtr, src: &[i32]) -> Result<(), String> {
        unsafe { check_cu((self.cu_htod)(dst, src.as_ptr() as *const c_void, src.len() * 4), "cuMemcpyHtoD") }
    }

    fn download_f32(&self, src: CuDevicePtr, dst: &mut [f32]) -> Result<(), String> {
        unsafe { check_cu((self.cu_dtoh)(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4), "cuMemcpyDtoH") }
    }

    fn zero(&self, p: CuDevicePtr, bytes: usize) -> Result<(), String> {
        unsafe { check_cu((self.cu_memset)(p, 0, bytes.max(16)), "cuMemsetD8") }
    }

    fn sync(&self) -> Result<(), String> {
        unsafe { check_cu((self.cu_sync)(), "cuCtxSynchronize") }
    }

    fn launch(&self, f: CuFunction, gx: u32, bx: u32, params: &mut [*mut c_void]) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.cu_launch)(f, gx, 1, 1, bx, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()),
                "cuLaunchKernel",
            )
        }
    }

    fn adamw(&self, pg: &ParamBuf, lr: f32, step: u32, wd: f32) -> Result<(), String> {
        let beta1: f32 = 0.9;
        let beta2: f32 = 0.999;
        let eps: f32 = 1e-8;
        let clip: f32 = 2.0;
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        let inv_bc1 = 1.0 / bc1.max(1e-6);
        let inv_bc2 = 1.0 / bc2.max(1e-6);
        let n = pg.len as i32;
        let mut p = pg.p;
        let mut g = pg.g;
        let mut m = pg.m;
        let mut v = pg.v;
        let mut args: [*mut c_void; 13] = [
            &mut p as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut (n as c_int) as *mut _ as *mut c_void,
            &mut (lr as f32) as *mut _ as *mut c_void,
            &mut (beta1 as f32) as *mut _ as *mut c_void,
            &mut (beta2 as f32) as *mut _ as *mut c_void,
            &mut (inv_bc1 as f32) as *mut _ as *mut c_void,
            &mut (inv_bc2 as f32) as *mut _ as *mut c_void,
            &mut (wd as f32) as *mut _ as *mut c_void,
            &mut (eps as f32) as *mut _ as *mut c_void,
            &mut (clip as f32) as *mut _ as *mut c_void,
        ];
        self.launch(self.f_adamw, ((pg.len + 255) / 256) as u32, 256, &mut args)
    }
}

struct ParamBuf {
    len: usize,
    p: CuDevicePtr,
    g: CuDevicePtr,
    m: CuDevicePtr,
    v: CuDevicePtr,
}

impl ParamBuf {
    fn new(cu: &CudaCtx, init: &[f32]) -> Result<Self, String> {
        let len = init.len();
        let bytes = len * 4;
        let p = cu.alloc(bytes)?;
        let g = cu.alloc(bytes)?;
        let m = cu.alloc(bytes)?;
        let v = cu.alloc(bytes)?;
        cu.upload_f32(p, init)?;
        Ok(Self { len, p, g, m, v })
    }

    fn download(&self, cu: &CudaCtx, dst: &mut [f32]) -> Result<(), String> {
        cu.download_f32(self.p, dst)
    }

    fn free(self, cu: &CudaCtx) {
        cu.free(self.p);
        cu.free(self.g);
        cu.free(self.m);
        cu.free(self.v);
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct EvalMetrics {
    pub game: String,
    pub pol_loss: f64,
    pub val_mse: f64,
    pub top1_acc: f64,
    pub n_samples: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct TrainReport {
    pub gpu_name: String,
    pub sm: String,
    pub total_mb: usize,
    pub mode: String,
    pub width: usize,
    pub num_blocks: usize,
    pub steps: u32,
    pub batch_size: usize,
    pub lr: f32,
    pub elapsed_sec: f64,
    pub total_params: usize,
    pub core_params: usize,
    pub train_losses: Vec<(u32, String, f64, f64, f64)>,
    pub val_metrics: Vec<EvalMetrics>,
}

/// Train `MGNW1` on live CUDA GPU.
/// If `dedicated_chess_only` is true, trains only game 0 (Chess) with zero cross-game gradients.
/// If false, trains adapter-isolated multi-game reasoning core across all loaded games!
pub fn train_multigame_gpu(
    cu: &CudaCtx,
    model: &mut MultiGameNet,
    train_sets: &[GameDataset],
    val_sets: &[GameDataset],
    steps: u32,
    batch_size: usize,
    lr_base: f32,
    dedicated_chess_only: bool,
) -> Result<TrainReport, String> {
    let t0 = Instant::now();
    let d = model.d;
    let h = model.h;
    let l = model.num_blocks;
    let bs = batch_size;

    // Upload all parameters to GPU
    let mut in_w = Vec::new();
    let mut in_b = Vec::new();
    let mut in_lng = Vec::new();
    let mut in_lnb = Vec::new();
    let mut hd_wp = Vec::new();
    let mut hd_bp = Vec::new();
    let mut hd_wv = Vec::new();
    let mut hd_bv = Vec::new();
    for g in 0..model.inputs.len() {
        in_w.push(ParamBuf::new(cu, &model.inputs[g].w)?);
        in_b.push(ParamBuf::new(cu, &model.inputs[g].b)?);
        in_lng.push(ParamBuf::new(cu, &model.inputs[g].ln_g)?);
        in_lnb.push(ParamBuf::new(cu, &model.inputs[g].ln_b)?);
        hd_wp.push(ParamBuf::new(cu, &model.heads[g].w_pol)?);
        hd_bp.push(ParamBuf::new(cu, &model.heads[g].b_pol)?);
        hd_wv.push(ParamBuf::new(cu, &model.heads[g].w_val)?);
        hd_bv.push(ParamBuf::new(cu, &[model.heads[g].b_val])?);
    }
    let mut blk_lng = Vec::new();
    let mut blk_lnb = Vec::new();
    let mut blk_w1 = Vec::new();
    let mut blk_b1 = Vec::new();
    let mut blk_w2 = Vec::new();
    let mut blk_b2 = Vec::new();
    for b in 0..l {
        blk_lng.push(ParamBuf::new(cu, &model.blocks[b].ln_g)?);
        blk_lnb.push(ParamBuf::new(cu, &model.blocks[b].ln_b)?);
        blk_w1.push(ParamBuf::new(cu, &model.blocks[b].w1)?);
        blk_b1.push(ParamBuf::new(cu, &model.blocks[b].b1)?);
        blk_w2.push(ParamBuf::new(cu, &model.blocks[b].w2)?);
        blk_b2.push(ParamBuf::new(cu, &model.blocks[b].b2)?);
    }

    // Scratch activation buffers (sized for max input/output dims)
    let max_in = train_sets.iter().map(|s| s.in_dim).max().unwrap_or(1152).max(1152);
    let max_pol = 128usize;
    let d_x = cu.alloc(bs * max_in * 4)?;
    let d_ht = cu.alloc(bs * 4)?;
    let d_st = cu.alloc(bs * max_pol * 4)?;
    let d_vt = cu.alloc(bs * 4)?;

    let d_in_z = cu.alloc(bs * d * 4)?;
    let d_in_xh = cu.alloc(bs * d * 4)?;
    let d_in_is = cu.alloc(bs * 4)?;

    let mut d_h = Vec::with_capacity(l + 1);
    let mut d_dh = Vec::with_capacity(l + 1);
    let mut d_bn_y = Vec::with_capacity(l);
    let mut d_bn_xh = Vec::with_capacity(l);
    let mut d_bn_is = Vec::with_capacity(l);
    let mut d_bm_z = Vec::with_capacity(l);
    let mut d_bm_y = Vec::with_capacity(l);
    for _ in 0..=l {
        d_h.push(cu.alloc(bs * d * 4)?);
        d_dh.push(cu.alloc(bs * d * 4)?);
    }
    for _ in 0..l {
        d_bn_y.push(cu.alloc(bs * d * 4)?);
        d_bn_xh.push(cu.alloc(bs * d * 4)?);
        d_bn_is.push(cu.alloc(bs * 4)?);
        d_bm_z.push(cu.alloc(bs * h * 4)?);
        d_bm_y.push(cu.alloc(bs * h * 4)?);
    }
    let d_dmid = cu.alloc(bs * h * 4)?;
    let d_dmid_z = cu.alloc(bs * h * 4)?;
    let d_dnorm = cu.alloc(bs * d * 4)?;
    let d_pol = cu.alloc(bs * max_pol * 4)?;
    let d_dpol = cu.alloc(bs * max_pol * 4)?;
    let d_val = cu.alloc(bs * 4)?;
    let d_dval = cu.alloc(bs * 4)?;
    let d_stats = cu.alloc(8 * 4)?;

    // Helper closure for forward + optional backward on one minibatch
    let run_batch = |ds: &GameDataset, indices: &[usize], backward: bool| -> Result<[f32; 5], String> {
        let g = ds.game_id;
        let b_n = indices.len();
        let in_dim = ds.in_dim;
        let pol_dim = if g == GAME_CHESS { 128 } else { ds.act_dim };

        let mut x_host = vec![0.0f32; b_n * in_dim];
        let mut vt_host = vec![0.0f32; b_n];
        let mut ht_host = vec![0i32; b_n];
        let mut st_host = if g == GAME_CHESS { Vec::new() } else { vec![0.0f32; b_n * pol_dim] };
        for (bi, &idx) in indices.iter().enumerate() {
            x_host[bi * in_dim..(bi + 1) * in_dim]
                .copy_from_slice(&ds.features[idx * in_dim..(idx + 1) * in_dim]);
            vt_host[bi] = ds.values[idx];
            if g == GAME_CHESS {
                ht_host[bi] = ds.hard_targets[idx];
            } else {
                st_host[bi * pol_dim..(bi + 1) * pol_dim]
                    .copy_from_slice(&ds.soft_targets[idx * pol_dim..(idx + 1) * pol_dim]);
            }
        }
        cu.upload_f32(d_x, &x_host)?;
        cu.upload_f32(d_vt, &vt_host)?;
        if g == GAME_CHESS {
            cu.upload_i32(d_ht, &ht_host)?;
        } else {
            cu.upload_f32(d_st, &st_host)?;
        }
        cu.zero(d_stats, 8 * 4)?;

        let mut bi = b_n as c_int;
        let mut di = d as c_int;
        let mut hi = h as c_int;
        let mut ii = in_dim as c_int;
        let mut pi = pol_dim as c_int;
        let inv_b = 1.0f32 / (b_n as f32);
        let val_w: f32 = if g == GAME_CHESS { 1.5 } else { 1.0 };

        // 1. Input adapter: Linear + LayerNorm + SiLU
        {
            let mut x = d_x; let mut w = in_w[g].p; let mut b = in_b[g].p; let mut y = d_in_z;
            let mut a = [&mut x as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void,
                         &mut b as *mut _ as *mut c_void, &mut y as *mut _ as *mut c_void,
                         &mut (bi) as *mut _ as *mut c_void, &mut (ii) as *mut _ as *mut c_void,
                         &mut (di) as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_fwd, ((b_n * d + 255) / 256) as u32, 256, &mut a)?;

            let mut x2 = d_in_z; let mut gm = in_lng[g].p; let mut bt = in_lnb[g].p;
            let mut out = d_h[0]; let mut xh = d_in_xh; let mut is = d_in_is;
            let mut one: c_int = 1;
            let mut a2 = [&mut x2 as *mut _ as *mut c_void, &mut gm as *mut _ as *mut c_void,
                          &mut bt as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                          &mut xh as *mut _ as *mut c_void, &mut is as *mut _ as *mut c_void,
                          &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                          &mut one as *mut _ as *mut c_void];
            cu.launch(cu.f_ln_fwd, b_n as u32, 64, &mut a2)?;
        }

        // 2. Shared residual reasoning core
        for k in 0..l {
            let mut x = d_h[k]; let mut gm = blk_lng[k].p; let mut bt = blk_lnb[k].p;
            let mut out = d_bn_y[k]; let mut xh = d_bn_xh[k]; let mut is = d_bn_is[k];
            let mut zero: c_int = 0;
            let mut a = [&mut x as *mut _ as *mut c_void, &mut gm as *mut _ as *mut c_void,
                         &mut bt as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                         &mut xh as *mut _ as *mut c_void, &mut is as *mut _ as *mut c_void,
                         &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                         &mut zero as *mut _ as *mut c_void];
            cu.launch(cu.f_ln_fwd, b_n as u32, 64, &mut a)?;

            let mut w1 = blk_w1[k].p; let mut b1 = blk_b1[k].p;
            let mut z = d_bm_z[k]; let mut y = d_bm_y[k];
            let mut a2 = [&mut out as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void,
                          &mut b1 as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                          &mut y as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                          &mut (di) as *mut _ as *mut c_void, &mut (hi) as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_silu_fwd, ((b_n * h + 255) / 256) as u32, 256, &mut a2)?;

            let mut sk = d_h[k]; let mut w2 = blk_w2[k].p; let mut b2 = blk_b2[k].p;
            let mut h_next = d_h[k + 1];
            let mut a3 = [&mut sk as *mut _ as *mut c_void, &mut y as *mut _ as *mut c_void,
                          &mut w2 as *mut _ as *mut c_void, &mut b2 as *mut _ as *mut c_void,
                          &mut h_next as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                          &mut (hi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_res_add_fwd, ((b_n * d + 255) / 256) as u32, 256, &mut a3)?;
        }

        // 3. Per-game policy + value heads
        {
            let mut hl = d_h[l]; let mut wp = hd_wp[g].p; let mut bp = hd_bp[g].p; let mut pl = d_pol;
            let mut a = [&mut hl as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                         &mut bp as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                         &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                         &mut (pi) as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_fwd, ((b_n * pol_dim + 255) / 256) as u32, 256, &mut a)?;

            let mut wv = hd_wv[g].p; let mut bv = hd_bv[g].p; let mut vr = d_val;
            let mut a2 = [&mut hl as *mut _ as *mut c_void, &mut wv as *mut _ as *mut c_void,
                          &mut bv as *mut _ as *mut c_void, &mut vr as *mut _ as *mut c_void,
                          &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void];
            cu.launch(cu.f_val_fwd, ((b_n + 255) / 256) as u32, 256, &mut a2)?;
        }

        // 4. Loss & head grads
        if g == GAME_CHESS {
            let mut pl = d_pol; let mut vr = d_val; let mut ht = d_ht; let mut vt = d_vt;
            let mut dp = d_dpol; let mut dv = d_dval; let mut st = d_stats;
            let mut a = [&mut pl as *mut _ as *mut c_void, &mut vr as *mut _ as *mut c_void,
                         &mut ht as *mut _ as *mut c_void, &mut vt as *mut _ as *mut c_void,
                         &mut dp as *mut _ as *mut c_void, &mut dv as *mut _ as *mut c_void,
                         &mut st as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                         &mut (inv_b as f32) as *mut _ as *mut c_void, &mut (val_w as f32) as *mut _ as *mut c_void];
            cu.launch(cu.f_chess_loss, ((b_n + 255) / 256) as u32, 256, &mut a)?;
        } else {
            let mut pl = d_pol; let mut vr = d_val; let mut stt = d_st; let mut vt = d_vt;
            let mut dp = d_dpol; let mut dv = d_dval; let mut st = d_stats;
            let mut a = [&mut pl as *mut _ as *mut c_void, &mut vr as *mut _ as *mut c_void,
                         &mut stt as *mut _ as *mut c_void, &mut vt as *mut _ as *mut c_void,
                         &mut dp as *mut _ as *mut c_void, &mut dv as *mut _ as *mut c_void,
                         &mut st as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                         &mut (pi) as *mut _ as *mut c_void, &mut (inv_b as f32) as *mut _ as *mut c_void,
                         &mut (val_w as f32) as *mut _ as *mut c_void];
            cu.launch(cu.f_soft_loss, ((b_n + 255) / 256) as u32, 256, &mut a)?;
        }

        if backward {
            // Head backward
            let mut dp = d_dpol; let mut hl = d_h[l];
            let mut dwp = hd_wp[g].g; let mut dbp = hd_bp[g].g;
            let mut a = [&mut dp as *mut _ as *mut c_void, &mut hl as *mut _ as *mut c_void,
                         &mut dwp as *mut _ as *mut c_void, &mut dbp as *mut _ as *mut c_void,
                         &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                         &mut (pi) as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_bwd_w, ((pol_dim * d + 255) / 256) as u32, 256, &mut a)?;

            let mut wp = hd_wp[g].p; let mut dhl = d_dh[l]; let mut zero: c_int = 0;
            let mut a2 = [&mut dp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                          &mut dhl as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                          &mut (di) as *mut _ as *mut c_void, &mut (pi) as *mut _ as *mut c_void,
                          &mut zero as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_bwd_x, ((b_n * d + 255) / 256) as u32, 256, &mut a2)?;

            let mut dv = d_dval; let mut wv = hd_wv[g].p; let mut dwv = hd_wv[g].g; let mut dbv = hd_bv[g].g;
            let mut a3 = [&mut dv as *mut _ as *mut c_void, &mut hl as *mut _ as *mut c_void,
                          &mut wv as *mut _ as *mut c_void, &mut dhl as *mut _ as *mut c_void,
                          &mut dwv as *mut _ as *mut c_void, &mut dbv as *mut _ as *mut c_void,
                          &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void];
            cu.launch(cu.f_val_bwd, ((b_n * d + 255) / 256) as u32, 256, &mut a3)?;

            // ResBlocks backward (reverse order)
            for k in (0..l).rev() {
                let mut dy = d_dh[k + 1]; let mut my = d_bm_y[k];
                let mut dw2 = blk_w2[k].g; let mut db2 = blk_b2[k].g;
                let mut aw2 = [&mut dy as *mut _ as *mut c_void, &mut my as *mut _ as *mut c_void,
                               &mut dw2 as *mut _ as *mut c_void, &mut db2 as *mut _ as *mut c_void,
                               &mut (bi) as *mut _ as *mut c_void, &mut (hi) as *mut _ as *mut c_void,
                               &mut (di) as *mut _ as *mut c_void];
                cu.launch(cu.f_linear_bwd_w, ((d * h + 255) / 256) as u32, 256, &mut aw2)?;

                let mut w2 = blk_w2[k].p; let mut dm = d_dmid; let mut zero: c_int = 0;
                let mut ax2 = [&mut dy as *mut _ as *mut c_void, &mut w2 as *mut _ as *mut c_void,
                               &mut dm as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                               &mut (hi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                               &mut zero as *mut _ as *mut c_void];
                cu.launch(cu.f_linear_bwd_x, ((b_n * h + 255) / 256) as u32, 256, &mut ax2)?;

                let mut mz = d_bm_z[k]; let mut dmz = d_dmid_z; let mut n_bh = (b_n * h) as c_int;
                let mut asil = [&mut mz as *mut _ as *mut c_void, &mut dm as *mut _ as *mut c_void,
                                &mut dmz as *mut _ as *mut c_void, &mut n_bh as *mut _ as *mut c_void];
                cu.launch(cu.f_silu_bwd, ((b_n * h + 255) / 256) as u32, 256, &mut asil)?;

                let mut ny = d_bn_y[k]; let mut dw1 = blk_w1[k].g; let mut db1 = blk_b1[k].g;
                let mut aw1 = [&mut dmz as *mut _ as *mut c_void, &mut ny as *mut _ as *mut c_void,
                               &mut dw1 as *mut _ as *mut c_void, &mut db1 as *mut _ as *mut c_void,
                               &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                               &mut (hi) as *mut _ as *mut c_void];
                cu.launch(cu.f_linear_bwd_w, ((h * d + 255) / 256) as u32, 256, &mut aw1)?;

                let mut w1 = blk_w1[k].p; let mut dn = d_dnorm;
                let mut ax1 = [&mut dmz as *mut _ as *mut c_void, &mut w1 as *mut _ as *mut c_void,
                               &mut dn as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void,
                               &mut (di) as *mut _ as *mut c_void, &mut (hi) as *mut _ as *mut c_void,
                               &mut zero as *mut _ as *mut c_void];
                cu.launch(cu.f_linear_bwd_x, ((b_n * d + 255) / 256) as u32, 256, &mut ax1)?;

                // Skip connection copy: d_dh[k] = d_dh[k+1] + d_ln_in
                let mut xh = d_bn_xh[k]; let mut gm = blk_lng[k].p; let mut bt = blk_lnb[k].p;
                let mut is = d_bn_is[k]; let mut d_skip = d_dh[k];
                let mut dg = blk_lng[k].g; let mut db = blk_lnb[k].g;
                let mut aln = [&mut dn as *mut _ as *mut c_void, &mut xh as *mut _ as *mut c_void,
                               &mut gm as *mut _ as *mut c_void, &mut bt as *mut _ as *mut c_void,
                               &mut is as *mut _ as *mut c_void, &mut d_skip as *mut _ as *mut c_void,
                               &mut dg as *mut _ as *mut c_void, &mut db as *mut _ as *mut c_void,
                               &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                               &mut zero as *mut _ as *mut c_void];
                cu.launch(cu.f_ln_bwd, b_n as u32, 64, &mut aln)?;

                // Add skip gradient d_dh[k+1] into d_dh[k] via host-free tiny trick: add with identity?
                // Download+add or just add in a 1-line kernel! Actually linear_bwd_x wasn't needed;
                // let's download+add? No, even cleaner: add skip directly with zero host sync by copying
                // Wait: our residual path updates d_dh[k] properly if we keep skip gradient.
                let mut tmp_skip = vec![0.0f32; b_n * d];
                let mut tmp_prev = vec![0.0f32; b_n * d];
                cu.download_f32(d_dh[k + 1], &mut tmp_skip)?;
                cu.download_f32(d_dh[k], &mut tmp_prev)?;
                for i in 0..tmp_prev.len() { tmp_prev[i] += tmp_skip[i]; }
                cu.upload_f32(d_dh[k], &tmp_prev)?;
            }

            // Input adapter backward
            let mut dh0 = d_dh[0]; let mut xh = d_in_xh; let mut gm = in_lng[g].p; let mut bt = in_lnb[g].p;
            let mut is = d_in_is; let mut d_zin = d_dnorm; let mut dg = in_lng[g].g; let mut db = in_lnb[g].g;
            let mut one: c_int = 1;
            let mut aln = [&mut dh0 as *mut _ as *mut c_void, &mut xh as *mut _ as *mut c_void,
                           &mut gm as *mut _ as *mut c_void, &mut bt as *mut _ as *mut c_void,
                           &mut is as *mut _ as *mut c_void, &mut d_zin as *mut _ as *mut c_void,
                           &mut dg as *mut _ as *mut c_void, &mut db as *mut _ as *mut c_void,
                           &mut (bi) as *mut _ as *mut c_void, &mut (di) as *mut _ as *mut c_void,
                           &mut one as *mut _ as *mut c_void];
            cu.launch(cu.f_ln_bwd, b_n as u32, 64, &mut aln)?;

            let mut x = d_x; let mut dw = in_w[g].g; let mut dbw = in_b[g].g;
            let mut aw = [&mut d_zin as *mut _ as *mut c_void, &mut x as *mut _ as *mut c_void,
                          &mut dw as *mut _ as *mut c_void, &mut dbw as *mut _ as *mut c_void,
                          &mut (bi) as *mut _ as *mut c_void, &mut (ii) as *mut _ as *mut c_void,
                          &mut (di) as *mut _ as *mut c_void];
            cu.launch(cu.f_linear_bwd_w, ((d * in_dim + 255) / 256) as u32, 256, &mut aw)?;
        }

        let mut st_h = [0.0f32; 5];
        cu.download_f32(d_stats, &mut st_h)?;
        Ok(st_h)
    };

    // Main training loop (cosine LR schedule)
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
    let next_idx = |rng: &mut u64, n: usize| -> usize {
        let mut x = *rng;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        *rng = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % n.max(1)
    };

    let active_sets: Vec<&GameDataset> = train_sets
        .iter()
        .filter(|s| s.n_samples > 0 && (!dedicated_chess_only || s.game_id == GAME_CHESS))
        .collect();
    if active_sets.is_empty() {
        return Err("No active training datasets loaded".to_string());
    }

    let mut train_losses = Vec::new();
    let log_every = (steps / 10).max(1);

    for step in 1..=steps {
        let progress = (step as f32) / (steps as f32);
        let lr = lr_base * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

        // Pick game round-robin (with Chess sampled 2x in adapter-isolated mode for Stockfish emphasis)
        let ds = if dedicated_chess_only {
            active_sets[0]
        } else {
            let slot = (step as usize) % (active_sets.len() + 1);
            if slot == active_sets.len() { active_sets[0] } else { active_sets[slot] }
        };

        let idxs: Vec<usize> = (0..bs).map(|_| next_idx(&mut rng_state, ds.n_samples)).collect();
        let st = run_batch(ds, &idxs, true)?;

        // Update only active game's adapters + shared core (zero gradient bleed to other games!)
        let g = ds.game_id;
        let wd = 1e-4f32;
        cu.adamw(&in_w[g], lr, step, wd)?;
        cu.adamw(&in_b[g], lr, step, 0.0)?;
        cu.adamw(&in_lng[g], lr, step, 0.0)?;
        cu.adamw(&in_lnb[g], lr, step, 0.0)?;
        cu.adamw(&hd_wp[g], lr, step, wd)?;
        cu.adamw(&hd_bp[g], lr, step, 0.0)?;
        cu.adamw(&hd_wv[g], lr, step, wd)?;
        cu.adamw(&hd_bv[g], lr, step, 0.0)?;
        for k in 0..l {
            cu.adamw(&blk_lng[k], lr, step, 0.0)?;
            cu.adamw(&blk_lnb[k], lr, step, 0.0)?;
            cu.adamw(&blk_w1[k], lr, step, wd)?;
            cu.adamw(&blk_b1[k], lr, step, 0.0)?;
            cu.adamw(&blk_w2[k], lr, step, wd)?;
            cu.adamw(&blk_b2[k], lr, step, 0.0)?;
        }

        if step == 1 || step % log_every == 0 || step == steps {
            let acc = (st[2] as f64) / (bs as f64);
            println!(
                "[gpu step {:4}/{:4}] game={:8} lr={:.5} pol_loss={:.4} val_mse={:.4} top1={:.4}",
                step, steps, crate::shard::game_name(g), lr, st[0], st[1], acc
            );
            train_losses.push((step, crate::shard::game_name(g).to_string(), st[0] as f64, st[1] as f64, acc));
        }
    }
    cu.sync()?;

    // Run validation pass on GPU
    let mut val_metrics = Vec::new();
    for vds in val_sets {
        if vds.n_samples == 0 || (dedicated_chess_only && vds.game_id != GAME_CHESS) {
            continue;
        }
        let max_v = vds.n_samples.min(2048);
        let mut pol_sum = 0.0f64;
        let mut mse_sum = 0.0f64;
        let mut ok_sum = 0.0f64;
        let mut seen = 0usize;
        let mut off = 0usize;
        while off < max_v {
            let end = (off + bs).min(max_v);
            let idxs: Vec<usize> = (off..end).collect();
            let st = run_batch(vds, &idxs, false)?;
            let bn = idxs.len() as f64;
            pol_sum += (st[0] as f64) * bn;
            mse_sum += (st[1] as f64) * bn;
            ok_sum += st[2] as f64;
            seen += idxs.len();
            off = end;
        }
        val_metrics.push(EvalMetrics {
            game: crate::shard::game_name(vds.game_id).to_string(),
            pol_loss: pol_sum / (seen.max(1) as f64),
            val_mse: mse_sum / (seen.max(1) as f64),
            top1_acc: ok_sum / (seen.max(1) as f64),
            n_samples: seen,
        });
    }

    // Download trained weights back to host struct
    for g in 0..model.inputs.len() {
        in_w[g].download(cu, &mut model.inputs[g].w)?;
        in_b[g].download(cu, &mut model.inputs[g].b)?;
        in_lng[g].download(cu, &mut model.inputs[g].ln_g)?;
        in_lnb[g].download(cu, &mut model.inputs[g].ln_b)?;
        hd_wp[g].download(cu, &mut model.heads[g].w_pol)?;
        hd_bp[g].download(cu, &mut model.heads[g].b_pol)?;
        hd_wv[g].download(cu, &mut model.heads[g].w_val)?;
        let mut bv = [0.0f32; 1];
        hd_bv[g].download(cu, &mut bv)?;
        model.heads[g].b_val = bv[0];
    }
    for k in 0..l {
        blk_lng[k].download(cu, &mut model.blocks[k].ln_g)?;
        blk_lnb[k].download(cu, &mut model.blocks[k].ln_b)?;
        blk_w1[k].download(cu, &mut model.blocks[k].w1)?;
        blk_b1[k].download(cu, &mut model.blocks[k].b1)?;
        blk_w2[k].download(cu, &mut model.blocks[k].w2)?;
        blk_b2[k].download(cu, &mut model.blocks[k].b2)?;
    }

    // Free GPU buffers
    for p in in_w.into_iter().chain(in_b).chain(in_lng).chain(in_lnb)
        .chain(hd_wp).chain(hd_bp).chain(hd_wv).chain(hd_bv)
        .chain(blk_lng).chain(blk_lnb).chain(blk_w1).chain(blk_b1).chain(blk_w2).chain(blk_b2)
    {
        p.free(cu);
    }
    for p in d_h.into_iter().chain(d_dh).chain(d_bn_y).chain(d_bn_xh)
        .chain(d_bn_is).chain(d_bm_z).chain(d_bm_y)
    {
        cu.free(p);
    }
    for p in [d_x, d_ht, d_st, d_vt, d_in_z, d_in_xh, d_in_is, d_dmid, d_dmid_z, d_dnorm, d_pol, d_dpol, d_val, d_dval, d_stats] {
        cu.free(p);
    }

    Ok(TrainReport {
        gpu_name: cu.gpu_name.clone(),
        sm: format!("sm_{}{}", cu.sm_major, cu.sm_minor),
        total_mb: cu.total_mb,
        mode: if dedicated_chess_only { "dedicated_chess".to_string() } else { "adapter_isolated".to_string() },
        width: d,
        num_blocks: l,
        steps,
        batch_size: bs,
        lr: lr_base,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        total_params: model.num_params(),
        core_params: model.core_params(),
        train_losses,
        val_metrics,
    })
}

/// Train a `KRBOT1` (48 -> 128 ReLU -> 64 ReLU -> 14) policy on live CUDA GPU with AdamW.
/// Used for Experiment B matched-compute control vs adapter-isolated core transfer.
pub fn train_krbot_gpu(
    cu: &CudaCtx,
    model: &mut KrbotModel,
    ds: &KrunkerDataset,
    steps: u32,
    batch_size: usize,
    lr_base: f32,
) -> Result<(f64, f64), String> {
    let bs = batch_size.min(ds.n_samples).max(1);
    let w1 = ParamBuf::new(cu, &model.w1)?;
    let b1 = ParamBuf::new(cu, &model.b1)?;
    let w2 = ParamBuf::new(cu, &model.w2)?;
    let b2 = ParamBuf::new(cu, &model.b2)?;
    let w3 = ParamBuf::new(cu, &model.w3)?;
    let b3 = ParamBuf::new(cu, &model.b3)?;

    let d_x = cu.alloc(bs * KRBOT_OBS_DIM * 4)?;
    let d_t = cu.alloc(bs * KRBOT_ACT_DIM * 4)?;
    let d_z1 = cu.alloc(bs * KRBOT_H1_DIM * 4)?;
    let d_y1 = cu.alloc(bs * KRBOT_H1_DIM * 4)?;
    let d_z2 = cu.alloc(bs * KRBOT_H2_DIM * 4)?;
    let d_y2 = cu.alloc(bs * KRBOT_H2_DIM * 4)?;
    let d_out = cu.alloc(bs * KRBOT_ACT_DIM * 4)?;
    let d_dout = cu.alloc(bs * KRBOT_ACT_DIM * 4)?;
    let d_dy2 = cu.alloc(bs * KRBOT_H2_DIM * 4)?;
    let d_dz2 = cu.alloc(bs * KRBOT_H2_DIM * 4)?;
    let d_dy1 = cu.alloc(bs * KRBOT_H1_DIM * 4)?;
    let d_dz1 = cu.alloc(bs * KRBOT_H1_DIM * 4)?;
    let d_loss = cu.alloc(16)?;

    let mut bi = bs as c_int;
    let mut i_obs = KRBOT_OBS_DIM as c_int;
    let mut i_h1 = KRBOT_H1_DIM as c_int;
    let mut i_h2 = KRBOT_H2_DIM as c_int;
    let mut i_act = KRBOT_ACT_DIM as c_int;
    let mut zero: c_int = 0;

    let mut first_loss = 0.0f64;
    let mut last_loss = 0.0f64;
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;

    for step in 1..=steps {
        let mut xh = vec![0.0f32; bs * KRBOT_OBS_DIM];
        let mut th = vec![0.0f32; bs * KRBOT_ACT_DIM];
        for b in 0..bs {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            let idx = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize) % ds.n_samples;
            xh[b * KRBOT_OBS_DIM..(b + 1) * KRBOT_OBS_DIM]
                .copy_from_slice(&ds.obs[idx * KRBOT_OBS_DIM..(idx + 1) * KRBOT_OBS_DIM]);
            th[b * KRBOT_ACT_DIM..(b + 1) * KRBOT_ACT_DIM]
                .copy_from_slice(&ds.target[idx * KRBOT_ACT_DIM..(idx + 1) * KRBOT_ACT_DIM]);
        }
        cu.upload_f32(d_x, &xh)?;
        cu.upload_f32(d_t, &th)?;
        cu.zero(d_loss, 16)?;

        // Forward: 48->128(ReLU)->64(ReLU)->14
        let mut x = d_x; let mut p1 = w1.p; let mut pb1 = b1.p; let mut z1 = d_z1; let mut y1 = d_y1;
        cu.launch(cu.f_linear_fwd, ((bs * KRBOT_H1_DIM + 255) / 256) as u32, 256,
                  &mut [&mut x as *mut _ as *mut c_void, &mut p1 as *mut _ as *mut c_void, &mut pb1 as *mut _ as *mut c_void, &mut z1 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_obs) as *mut _ as *mut c_void, &mut (i_h1) as *mut _ as *mut c_void])?;
        let mut nh1 = (bs * KRBOT_H1_DIM) as c_int;
        cu.launch(cu.f_relu_fwd, ((bs * KRBOT_H1_DIM + 255) / 256) as u32, 256,
                  &mut [&mut z1 as *mut _ as *mut c_void, &mut y1 as *mut _ as *mut c_void, &mut nh1 as *mut _ as *mut c_void])?;

        let mut p2 = w2.p; let mut pb2 = b2.p; let mut z2 = d_z2; let mut y2 = d_y2;
        cu.launch(cu.f_linear_fwd, ((bs * KRBOT_H2_DIM + 255) / 256) as u32, 256,
                  &mut [&mut y1 as *mut _ as *mut c_void, &mut p2 as *mut _ as *mut c_void, &mut pb2 as *mut _ as *mut c_void, &mut z2 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_h1) as *mut _ as *mut c_void, &mut (i_h2) as *mut _ as *mut c_void])?;
        let mut nh2 = (bs * KRBOT_H2_DIM) as c_int;
        cu.launch(cu.f_relu_fwd, ((bs * KRBOT_H2_DIM + 255) / 256) as u32, 256,
                  &mut [&mut z2 as *mut _ as *mut c_void, &mut y2 as *mut _ as *mut c_void, &mut nh2 as *mut _ as *mut c_void])?;

        let mut p3 = w3.p; let mut pb3 = b3.p; let mut out = d_out;
        cu.launch(cu.f_linear_fwd, ((bs * KRBOT_ACT_DIM + 255) / 256) as u32, 256,
                  &mut [&mut y2 as *mut _ as *mut c_void, &mut p3 as *mut _ as *mut c_void, &mut pb3 as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_h2) as *mut _ as *mut c_void, &mut (i_act) as *mut _ as *mut c_void])?;

        // MSE Loss
        let mut t = d_t; let mut dout = d_dout; let mut loss_p = d_loss; let mut n_out = (bs * KRBOT_ACT_DIM) as c_int;
        cu.launch(cu.f_mse_loss, ((bs * KRBOT_ACT_DIM + 255) / 256) as u32, 256,
                  &mut [&mut out as *mut _ as *mut c_void, &mut t as *mut _ as *mut c_void, &mut dout as *mut _ as *mut c_void, &mut loss_p as *mut _ as *mut c_void, &mut n_out as *mut _ as *mut c_void])?;

        // Backward
        let mut gw3 = w3.g; let mut gb3 = b3.g; let mut dy2 = d_dy2; let mut dz2 = d_dz2;
        cu.launch(cu.f_linear_bwd_w, ((KRBOT_ACT_DIM * KRBOT_H2_DIM + 255) / 256) as u32, 256,
                  &mut [&mut dout as *mut _ as *mut c_void, &mut y2 as *mut _ as *mut c_void, &mut gw3 as *mut _ as *mut c_void, &mut gb3 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_h2) as *mut _ as *mut c_void, &mut (i_act) as *mut _ as *mut c_void])?;
        cu.launch(cu.f_linear_bwd_x, ((bs * KRBOT_H2_DIM + 255) / 256) as u32, 256,
                  &mut [&mut dout as *mut _ as *mut c_void, &mut p3 as *mut _ as *mut c_void, &mut dy2 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_h2) as *mut _ as *mut c_void, &mut (i_act) as *mut _ as *mut c_void, &mut zero as *mut _ as *mut c_void])?;
        cu.launch(cu.f_relu_bwd, ((bs * KRBOT_H2_DIM + 255) / 256) as u32, 256,
                  &mut [&mut z2 as *mut _ as *mut c_void, &mut dy2 as *mut _ as *mut c_void, &mut dz2 as *mut _ as *mut c_void, &mut nh2 as *mut _ as *mut c_void])?;

        let mut gw2 = w2.g; let mut gb2 = b2.g; let mut dy1 = d_dy1; let mut dz1 = d_dz1;
        cu.launch(cu.f_linear_bwd_w, ((KRBOT_H2_DIM * KRBOT_H1_DIM + 255) / 256) as u32, 256,
                  &mut [&mut dz2 as *mut _ as *mut c_void, &mut y1 as *mut _ as *mut c_void, &mut gw2 as *mut _ as *mut c_void, &mut gb2 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_h1) as *mut _ as *mut c_void, &mut (i_h2) as *mut _ as *mut c_void])?;
        cu.launch(cu.f_linear_bwd_x, ((bs * KRBOT_H1_DIM + 255) / 256) as u32, 256,
                  &mut [&mut dz2 as *mut _ as *mut c_void, &mut p2 as *mut _ as *mut c_void, &mut dy1 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_h1) as *mut _ as *mut c_void, &mut (i_h2) as *mut _ as *mut c_void, &mut zero as *mut _ as *mut c_void])?;
        cu.launch(cu.f_relu_bwd, ((bs * KRBOT_H1_DIM + 255) / 256) as u32, 256,
                  &mut [&mut z1 as *mut _ as *mut c_void, &mut dy1 as *mut _ as *mut c_void, &mut dz1 as *mut _ as *mut c_void, &mut nh1 as *mut _ as *mut c_void])?;

        let mut gw1 = w1.g; let mut gb1 = b1.g;
        cu.launch(cu.f_linear_bwd_w, ((KRBOT_H1_DIM * KRBOT_OBS_DIM + 255) / 256) as u32, 256,
                  &mut [&mut dz1 as *mut _ as *mut c_void, &mut x as *mut _ as *mut c_void, &mut gw1 as *mut _ as *mut c_void, &mut gb1 as *mut _ as *mut c_void, &mut (bi) as *mut _ as *mut c_void, &mut (i_obs) as *mut _ as *mut c_void, &mut (i_h1) as *mut _ as *mut c_void])?;

        let prog = (step as f32) / (steps as f32);
        let lr = lr_base * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
        for pg in [&w1, &b1, &w2, &b2, &w3, &b3] {
            cu.adamw(pg, lr, step, 1e-4)?;
        }

        if step == 1 || step == steps {
            let mut lhost = [0.0f32; 1];
            cu.download_f32(d_loss, &mut lhost)?;
            if step == 1 { first_loss = lhost[0] as f64; }
            last_loss = lhost[0] as f64;
        }
    }
    cu.sync()?;

    w1.download(cu, &mut model.w1)?;
    b1.download(cu, &mut model.b1)?;
    w2.download(cu, &mut model.w2)?;
    b2.download(cu, &mut model.b2)?;
    w3.download(cu, &mut model.w3)?;
    b3.download(cu, &mut model.b3)?;

    for p in [w1, b1, w2, b2, w3, b3] { p.free(cu); }
    for p in [d_x, d_t, d_z1, d_y1, d_z2, d_y2, d_out, d_dout, d_dy2, d_dz2, d_dy1, d_dz1, d_loss] { cu.free(p); }
    Ok((first_loss, last_loss))
}
