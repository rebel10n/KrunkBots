//! Pure-Rust dynamic CUDA Driver (libcuda.so.1) + NVRTC (libnvrtc.so) engine
//! for training binary neural compression predictors on live Colab L4 GPU (`sm_89`).
//!
//! Zero Python, zero nvcc compile-time dependency, zero devbox CPU fallback.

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

const CUDA_KERNELS_SRC: &str = r#"
extern "C" {

// Kernel 1: Entropy-aligned log-L1 causal predictor gradient on NCTE binary shards.
__global__ void bin_train_log_l1_grad(
    const float* __restrict__ features,
    const float* __restrict__ targets,
    const int* __restrict__ group_ids,
    const float* __restrict__ weights,
    const float* __restrict__ biases,
    float* __restrict__ grads_w,
    float* __restrict__ grads_b,
    float* __restrict__ loss_accum,
    int* __restrict__ count_accum,
    int n_samples,
    int feat_dim,
    int n_groups,
    float tau
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples) return;
    int g = group_ids[tid];
    if (g < 0 || g >= n_groups) return;

    const float* x = features + (size_t)tid * (size_t)feat_dim;
    const float* w = weights + (size_t)g * (size_t)feat_dim;
    float pred = biases[g];
    for (int d = 0; d < feat_dim; ++d) {
        pred += w[d] * x[d];
    }
    float err = pred - targets[tid];
    float abs_err = fabsf(err);
    float loss = logf(1.0f + abs_err / tau);
    float denom = tau + abs_err;
    float d_err = (err > 1e-7f) ? (1.0f / denom) : ((err < -1e-7f) ? (-1.0f / denom) : (err / (tau * 1e-7f + 1e-12f)));

    atomicAdd(&loss_accum[g], loss);
    atomicAdd(&count_accum[g], 1);
    atomicAdd(&grads_b[g], d_err);
    float* gw = grads_w + (size_t)g * (size_t)feat_dim;
    for (int d = 0; d < feat_dim; ++d) {
        atomicAdd(&gw[d], d_err * x[d]);
    }
}

// Kernel 2: Exact Binary Cross-Entropy (BCE in bits) gradient for the 6-model x 8-context
// Neural Logistic Context Mixer: p = sigmoid(b[c] + sum_m w[c][m] * logit[m]).
__global__ void bin_train_cmix_bce_grad(
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    const int* __restrict__ ctx_ids,
    const float* __restrict__ weights,
    const float* __restrict__ biases,
    float* __restrict__ grads_w,
    float* __restrict__ grads_b,
    float* __restrict__ bce_bits_accum,
    int* __restrict__ count_accum,
    int n_samples,
    int n_models,
    int n_ctxs
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_samples) return;
    int c = ctx_ids[tid];
    if (c < 0 || c >= n_ctxs) return;

    const float* x = logits + (size_t)tid * (size_t)n_models;
    const float* w = weights + (size_t)c * (size_t)n_models;
    float z = biases[c];
    for (int m = 0; m < n_models; ++m) {
        z += w[m] * x[m];
    }
    // Numerically stable sigmoid and BCE in bits (log2)
    float z_clamped = fminf(fmaxf(z, -16.0f), 16.0f);
    float p = 1.0f / (1.0f + expf(-z_clamped));
    float y = targets[tid];
    float log1p_exp = (z_clamped > 0.0f)
        ? (z_clamped + logf(1.0f + expf(-z_clamped)))
        : logf(1.0f + expf(z_clamped));
    float bce_nats = log1p_exp - y * z_clamped;
    float bce_bits = bce_nats * 1.44269504089f; // 1 / ln(2)
    float dz = p - y; // d(bce_nats)/dz

    atomicAdd(&bce_bits_accum[c], bce_bits);
    atomicAdd(&count_accum[c], 1);
    atomicAdd(&grads_b[c], dz);
    float* gw = grads_w + (size_t)c * (size_t)n_models;
    for (int m = 0; m < n_models; ++m) {
        atomicAdd(&gw[m], dz * x[m]);
    }
}

// Kernel 3: Parallel GPU-assisted 8-tap Q12 causal byte transform (bit-exact with CPU).
__global__ void bin_gpu_encode_transform(
    const unsigned char* __restrict__ input,
    unsigned char* __restrict__ residuals,
    const int* __restrict__ weights_q12,
    int n_bytes
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_bytes) return;
    int acc = 2048;
    for (int k = 0; k < 8; ++k) {
        int lag = k + 1;
        if (i >= lag) {
            acc += weights_q12[k] * (int)input[i - lag];
        }
    }
    int pred = acc >> 12;
    if (pred < 0) pred = 0;
    if (pred > 255) pred = 255;
    int diff = ((int)input[i] - pred) & 0xFF;
    signed char sdiff = (signed char)diff;
    unsigned char zz = (unsigned char)((sdiff << 1) ^ (sdiff >> 7));
    residuals[i] = zz;
}

}
"#;

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub total_vram_mb: u64,
}

#[derive(Debug, Clone)]
pub struct CausalTrainResult {
    pub weights: Vec<f32>,
    pub epoch_losses: Vec<f32>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub struct CmixTrainResult {
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
    pub epoch_bpb: Vec<f64>, // exact bits-per-byte (= 8 * bce_bits) per epoch
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
pub struct GpuEncodeBench {
    pub bytes: usize,
    pub kernel_ms: f64,
    pub e2e_ms: f64,
    pub kernel_mb_per_s: f64,
    pub e2e_mb_per_s: f64,
    pub cpu_gpu_bit_exact: bool,
}

pub struct CudaEngine {
    pub info: GpuInfo,
    cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    cu_launch_kernel: unsafe extern "C" fn(
        CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void,
    ) -> CuResult,
    cu_ctx_sync: unsafe extern "C" fn() -> CuResult,
    fn_log_l1: CuFunction,
    fn_cmix_bce: CuFunction,
    fn_encode: CuFunction,
    _ctx: CuContext,
    _module: CuModule,
}

fn check_cu(res: CuResult, ctx: &str) -> Result<(), String> {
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

impl CudaEngine {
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

            let cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult = load_sym(cuda_lib, "cuMemAlloc_v2")?;
            let cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult = load_sym(cuda_lib, "cuMemFree_v2")?;
            let cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult = load_sym(cuda_lib, "cuMemcpyHtoD_v2")?;
            let cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult = load_sym(cuda_lib, "cuMemcpyDtoH_v2")?;
            let cu_memset_d8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult = load_sym(cuda_lib, "cuMemsetD8_v2")?;
            let cu_launch_kernel: unsafe extern "C" fn(
                CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
                c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void,
            ) -> CuResult = load_sym(cuda_lib, "cuLaunchKernel")?;
            let cu_ctx_sync: unsafe extern "C" fn() -> CuResult = load_sym(cuda_lib, "cuCtxSynchronize")?;

            check_cu(cu_init(0), "cuInit")?;
            let mut count = 0;
            check_cu(cu_dev_count(&mut count), "cuDeviceGetCount")?;
            if count <= 0 {
                return Err("No CUDA GPU devices found".to_string());
            }
            let mut dev: CuDevice = 0;
            check_cu(cu_dev_get(&mut dev, 0), "cuDeviceGet")?;
            let mut name_buf = [0i8; 256];
            check_cu(cu_dev_name(name_buf.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let name = CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
            let mut sm_major = 0;
            let mut sm_minor = 0;
            let _ = cu_dev_attr(&mut sm_major, 75, dev);
            let _ = cu_dev_attr(&mut sm_minor, 76, dev);
            let mut total_bytes = 0usize;
            let _ = cu_dev_mem(&mut total_bytes, dev);

            let mut ctx: CuContext = ptr::null_mut();
            check_cu(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

            // Compile CUDA kernels via NVRTC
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

            let src_c = CString::new(CUDA_KERNELS_SRC).unwrap();
            let prog_name = CString::new("ncomp_bin_kernels.cu").unwrap();
            let mut prog: NvrtcProgram = ptr::null_mut();
            if nvrtc_create(&mut prog, src_c.as_ptr(), prog_name.as_ptr(), 0, ptr::null(), ptr::null()) != 0 {
                return Err("nvrtcCreateProgram failed".to_string());
            }
            let arch_opt = CString::new(format!("--gpu-architecture=compute_{}{}", sm_major, sm_minor)).unwrap();
            let opts = [arch_opt.as_ptr()];
            let comp_res = nvrtc_compile(prog, opts.len() as c_int, opts.as_ptr());
            if comp_res != 0 {
                let mut lsz = 0usize;
                let _ = nvrtc_log_size(prog, &mut lsz);
                let mut lbuf = vec![0u8; lsz.max(1)];
                let _ = nvrtc_log(prog, lbuf.as_mut_ptr() as *mut c_char);
                let _ = nvrtc_destroy(&mut prog);
                return Err(format!("NVRTC compile failed ({}): {}", comp_res, String::from_utf8_lossy(&lbuf)));
            }
            let mut ptx_sz = 0usize;
            nvrtc_ptx_size(prog, &mut ptx_sz);
            let mut ptx = vec![0u8; ptx_sz + 1];
            nvrtc_ptx(prog, ptx.as_mut_ptr() as *mut c_char);
            nvrtc_destroy(&mut prog);

            let mut module: CuModule = ptr::null_mut();
            check_cu(cu_mod_load(&mut module, ptx.as_ptr() as *const c_void), "cuModuleLoadData")?;

            let mut fn_log_l1: CuFunction = ptr::null_mut();
            let mut fn_cmix_bce: CuFunction = ptr::null_mut();
            let mut fn_encode: CuFunction = ptr::null_mut();
            check_cu(cu_mod_fn(&mut fn_log_l1, module, CString::new("bin_train_log_l1_grad").unwrap().as_ptr()), "fn_log_l1")?;
            check_cu(cu_mod_fn(&mut fn_cmix_bce, module, CString::new("bin_train_cmix_bce_grad").unwrap().as_ptr()), "fn_cmix_bce")?;
            check_cu(cu_mod_fn(&mut fn_encode, module, CString::new("bin_gpu_encode_transform").unwrap().as_ptr()), "fn_encode")?;

            Ok(Self {
                info: GpuInfo {
                    name,
                    sm_major,
                    sm_minor,
                    total_vram_mb: (total_bytes as u64) / (1024 * 1024),
                },
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memset_d8,
                cu_launch_kernel,
                cu_ctx_sync,
                fn_log_l1,
                fn_cmix_bce,
                fn_encode,
                _ctx: ctx,
                _module: module,
            })
        }
    }

    /// Train 8-tap causal predictors on GPU with entropy-aligned log-L1 loss + Adam.
    pub fn train_causal_log_l1(
        &self,
        features: &[f32],
        targets: &[f32],
        group_ids: &[i32],
        feat_dim: usize,
        n_groups: usize,
        init_weights: &[f32],
        epochs: usize,
        lr: f32,
        tau: f32,
    ) -> Result<CausalTrainResult, String> {
        let n_samples = targets.len();
        if n_samples == 0 {
            return Err("Empty shard".to_string());
        }
        let scale = 1.0f32 / 255.0;
        let norm_f: Vec<f32> = features.iter().map(|&v| v * scale).collect();
        let norm_t: Vec<f32> = targets.iter().map(|&v| v * scale).collect();

        let mut weights = init_weights.to_vec();
        let mut biases = vec![0.0f32; n_groups];
        let mut m_w = vec![0.0f32; n_groups * feat_dim];
        let mut v_w = vec![0.0f32; n_groups * feat_dim];
        let mut epoch_losses = Vec::with_capacity(epochs);

        let t0 = Instant::now();
        unsafe {
            let mut d_f = 0u64;
            let mut d_t = 0u64;
            let mut d_g = 0u64;
            let mut d_w = 0u64;
            let mut d_b = 0u64;
            let mut d_gw = 0u64;
            let mut d_gb = 0u64;
            let mut d_loss = 0u64;
            let mut d_cnt = 0u64;

            check_cu((self.cu_mem_alloc)(&mut d_f, norm_f.len() * 4), "alloc f")?;
            check_cu((self.cu_mem_alloc)(&mut d_t, norm_t.len() * 4), "alloc t")?;
            check_cu((self.cu_mem_alloc)(&mut d_g, group_ids.len() * 4), "alloc g")?;
            check_cu((self.cu_mem_alloc)(&mut d_w, weights.len() * 4), "alloc w")?;
            check_cu((self.cu_mem_alloc)(&mut d_b, biases.len() * 4), "alloc b")?;
            check_cu((self.cu_mem_alloc)(&mut d_gw, weights.len() * 4), "alloc gw")?;
            check_cu((self.cu_mem_alloc)(&mut d_gb, biases.len() * 4), "alloc gb")?;
            check_cu((self.cu_mem_alloc)(&mut d_loss, n_groups * 4), "alloc loss")?;
            check_cu((self.cu_mem_alloc)(&mut d_cnt, n_groups * 4), "alloc cnt")?;

            check_cu((self.cu_memcpy_htod)(d_f, norm_f.as_ptr() as *const c_void, norm_f.len() * 4), "htod f")?;
            check_cu((self.cu_memcpy_htod)(d_t, norm_t.as_ptr() as *const c_void, norm_t.len() * 4), "htod t")?;
            check_cu((self.cu_memcpy_htod)(d_g, group_ids.as_ptr() as *const c_void, group_ids.len() * 4), "htod g")?;

            let mut h_gw = vec![0.0f32; weights.len()];
            let mut h_loss = vec![0.0f32; n_groups];
            let mut h_cnt = vec![0i32; n_groups];

            let block = 256u32;
            let grid = ((n_samples as u32) + block - 1) / block;
            let mut n_s = n_samples as i32;
            let mut fd = feat_dim as i32;
            let mut ng = n_groups as i32;
            let mut tau_v = tau;

            for ep in 1..=epochs {
                check_cu((self.cu_memcpy_htod)(d_w, weights.as_ptr() as *const c_void, weights.len() * 4), "htod w")?;
                check_cu((self.cu_memcpy_htod)(d_b, biases.as_ptr() as *const c_void, biases.len() * 4), "htod b")?;
                check_cu((self.cu_memset_d8)(d_gw, 0, weights.len() * 4), "zero gw")?;
                check_cu((self.cu_memset_d8)(d_gb, 0, biases.len() * 4), "zero gb")?;
                check_cu((self.cu_memset_d8)(d_loss, 0, n_groups * 4), "zero loss")?;
                check_cu((self.cu_memset_d8)(d_cnt, 0, n_groups * 4), "zero cnt")?;

                let mut params: [*mut c_void; 13] = [
                    &mut d_f as *mut _ as *mut c_void,
                    &mut d_t as *mut _ as *mut c_void,
                    &mut d_g as *mut _ as *mut c_void,
                    &mut d_w as *mut _ as *mut c_void,
                    &mut d_b as *mut _ as *mut c_void,
                    &mut d_gw as *mut _ as *mut c_void,
                    &mut d_gb as *mut _ as *mut c_void,
                    &mut d_loss as *mut _ as *mut c_void,
                    &mut d_cnt as *mut _ as *mut c_void,
                    &mut n_s as *mut _ as *mut c_void,
                    &mut fd as *mut _ as *mut c_void,
                    &mut ng as *mut _ as *mut c_void,
                    &mut tau_v as *mut _ as *mut c_void,
                ];
                check_cu((self.cu_launch_kernel)(
                    self.fn_log_l1, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()
                ), "launch log_l1")?;
                check_cu((self.cu_ctx_sync)(), "sync")?;

                check_cu((self.cu_memcpy_dtoh)(h_gw.as_mut_ptr() as *mut c_void, d_gw, h_gw.len() * 4), "dtoh gw")?;
                check_cu((self.cu_memcpy_dtoh)(h_loss.as_mut_ptr() as *mut c_void, d_loss, h_loss.len() * 4), "dtoh loss")?;
                check_cu((self.cu_memcpy_dtoh)(h_cnt.as_mut_ptr() as *mut c_void, d_cnt, h_cnt.len() * 4), "dtoh cnt")?;

                let mut tot_loss = 0.0f64;
                let mut tot_cnt = 0i64;
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let bc1 = 1.0 - b1.powi(ep as i32);
                let bc2 = 1.0 - b2.powi(ep as i32);

                for g in 0..n_groups {
                    let c = h_cnt[g];
                    if c <= 0 {
                        continue;
                    }
                    tot_loss += h_loss[g] as f64;
                    tot_cnt += c as i64;
                    let inv_c = 1.0 / (c as f32);
                    for d in 0..feat_dim {
                        let idx = g * feat_dim + d;
                        let grad = h_gw[idx] * inv_c + 1e-4 * weights[idx];
                        m_w[idx] = b1 * m_w[idx] + (1.0 - b1) * grad;
                        v_w[idx] = b2 * v_w[idx] + (1.0 - b2) * grad * grad;
                        let mh = m_w[idx] / bc1;
                        let vh = v_w[idx] / bc2;
                        weights[idx] = (weights[idx] - lr * mh / (vh.sqrt() + 1e-8)).clamp(-2.0, 2.0);
                    }
                }
                epoch_losses.push((tot_loss / (tot_cnt.max(1) as f64)) as f32);
            }

            let _ = (self.cu_mem_free)(d_f);
            let _ = (self.cu_mem_free)(d_t);
            let _ = (self.cu_mem_free)(d_g);
            let _ = (self.cu_mem_free)(d_w);
            let _ = (self.cu_mem_free)(d_b);
            let _ = (self.cu_mem_free)(d_gw);
            let _ = (self.cu_mem_free)(d_gb);
            let _ = (self.cu_mem_free)(d_loss);
            let _ = (self.cu_mem_free)(d_cnt);
        }

        Ok(CausalTrainResult {
            weights,
            epoch_losses,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Train the 6-model x 8-context Neural Context Mixer on GPU minimizing exact bit-level BCE (`bpb`).
    pub fn train_cmix_bce(
        &self,
        logits: &[f32],
        targets: &[f32],
        ctx_ids: &[i32],
        n_models: usize,
        n_ctxs: usize,
        epochs: usize,
        lr: f32,
        l2_reg: f32,
    ) -> Result<CmixTrainResult, String> {
        let n_samples = targets.len();
        if n_samples == 0 {
            return Err("Empty NCMB shard".to_string());
        }
        // Start from uniform equal weights 1/6
        let mut weights = vec![1.0f32 / (n_models as f32); n_ctxs * n_models];
        let mut biases = vec![0.0f32; n_ctxs];
        let mut m_w = vec![0.0f32; n_ctxs * n_models];
        let mut v_w = vec![0.0f32; n_ctxs * n_models];
        let mut m_b = vec![0.0f32; n_ctxs];
        let mut v_b = vec![0.0f32; n_ctxs];
        let mut epoch_bpb = Vec::with_capacity(epochs);

        let t0 = Instant::now();
        unsafe {
            let mut d_x = 0u64;
            let mut d_y = 0u64;
            let mut d_c = 0u64;
            let mut d_w = 0u64;
            let mut d_b = 0u64;
            let mut d_gw = 0u64;
            let mut d_gb = 0u64;
            let mut d_bce = 0u64;
            let mut d_cnt = 0u64;

            check_cu((self.cu_mem_alloc)(&mut d_x, logits.len() * 4), "alloc x")?;
            check_cu((self.cu_mem_alloc)(&mut d_y, targets.len() * 4), "alloc y")?;
            check_cu((self.cu_mem_alloc)(&mut d_c, ctx_ids.len() * 4), "alloc c")?;
            check_cu((self.cu_mem_alloc)(&mut d_w, weights.len() * 4), "alloc w")?;
            check_cu((self.cu_mem_alloc)(&mut d_b, biases.len() * 4), "alloc b")?;
            check_cu((self.cu_mem_alloc)(&mut d_gw, weights.len() * 4), "alloc gw")?;
            check_cu((self.cu_mem_alloc)(&mut d_gb, biases.len() * 4), "alloc gb")?;
            check_cu((self.cu_mem_alloc)(&mut d_bce, n_ctxs * 4), "alloc bce")?;
            check_cu((self.cu_mem_alloc)(&mut d_cnt, n_ctxs * 4), "alloc cnt")?;

            check_cu((self.cu_memcpy_htod)(d_x, logits.as_ptr() as *const c_void, logits.len() * 4), "htod x")?;
            check_cu((self.cu_memcpy_htod)(d_y, targets.as_ptr() as *const c_void, targets.len() * 4), "htod y")?;
            check_cu((self.cu_memcpy_htod)(d_c, ctx_ids.as_ptr() as *const c_void, ctx_ids.len() * 4), "htod c")?;

            let mut h_gw = vec![0.0f32; weights.len()];
            let mut h_gb = vec![0.0f32; biases.len()];
            let mut h_bce = vec![0.0f32; n_ctxs];
            let mut h_cnt = vec![0i32; n_ctxs];

            let block = 256u32;
            let grid = ((n_samples as u32) + block - 1) / block;
            let mut n_s = n_samples as i32;
            let mut nm = n_models as i32;
            let mut nc = n_ctxs as i32;

            for ep in 1..=epochs {
                check_cu((self.cu_memcpy_htod)(d_w, weights.as_ptr() as *const c_void, weights.len() * 4), "htod w")?;
                check_cu((self.cu_memcpy_htod)(d_b, biases.as_ptr() as *const c_void, biases.len() * 4), "htod b")?;
                check_cu((self.cu_memset_d8)(d_gw, 0, weights.len() * 4), "zero gw")?;
                check_cu((self.cu_memset_d8)(d_gb, 0, biases.len() * 4), "zero gb")?;
                check_cu((self.cu_memset_d8)(d_bce, 0, n_ctxs * 4), "zero bce")?;
                check_cu((self.cu_memset_d8)(d_cnt, 0, n_ctxs * 4), "zero cnt")?;

                let mut params: [*mut c_void; 12] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_y as *mut _ as *mut c_void,
                    &mut d_c as *mut _ as *mut c_void,
                    &mut d_w as *mut _ as *mut c_void,
                    &mut d_b as *mut _ as *mut c_void,
                    &mut d_gw as *mut _ as *mut c_void,
                    &mut d_gb as *mut _ as *mut c_void,
                    &mut d_bce as *mut _ as *mut c_void,
                    &mut d_cnt as *mut _ as *mut c_void,
                    &mut n_s as *mut _ as *mut c_void,
                    &mut nm as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                check_cu((self.cu_launch_kernel)(
                    self.fn_cmix_bce, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()
                ), "launch cmix_bce")?;
                check_cu((self.cu_ctx_sync)(), "sync")?;

                check_cu((self.cu_memcpy_dtoh)(h_gw.as_mut_ptr() as *mut c_void, d_gw, h_gw.len() * 4), "dtoh gw")?;
                check_cu((self.cu_memcpy_dtoh)(h_gb.as_mut_ptr() as *mut c_void, d_gb, h_gb.len() * 4), "dtoh gb")?;
                check_cu((self.cu_memcpy_dtoh)(h_bce.as_mut_ptr() as *mut c_void, d_bce, h_bce.len() * 4), "dtoh bce")?;
                check_cu((self.cu_memcpy_dtoh)(h_cnt.as_mut_ptr() as *mut c_void, d_cnt, h_cnt.len() * 4), "dtoh cnt")?;

                let mut tot_bits = 0.0f64;
                let mut tot_cnt = 0i64;
                let b1 = 0.9f32;
                let b2 = 0.999f32;
                let bc1 = 1.0 - b1.powi(ep as i32);
                let bc2 = 1.0 - b2.powi(ep as i32);

                for c in 0..n_ctxs {
                    let cnt = h_cnt[c];
                    if cnt <= 0 {
                        continue;
                    }
                    tot_bits += h_bce[c] as f64;
                    tot_cnt += cnt as i64;
                    let inv_c = 1.0 / (cnt as f32);
                    for m in 0..n_models {
                        let idx = c * n_models + m;
                        let grad = h_gw[idx] * inv_c + l2_reg * weights[idx];
                        m_w[idx] = b1 * m_w[idx] + (1.0 - b1) * grad;
                        v_w[idx] = b2 * v_w[idx] + (1.0 - b2) * grad * grad;
                        let mh = m_w[idx] / bc1;
                        let vh = v_w[idx] / bc2;
                        weights[idx] = (weights[idx] - lr * mh / (vh.sqrt() + 1e-8)).clamp(-2.5, 2.5);
                    }
                    let gb = h_gb[c] * inv_c;
                    m_b[c] = b1 * m_b[c] + (1.0 - b1) * gb;
                    v_b[c] = b2 * v_b[c] + (1.0 - b2) * gb * gb;
                    biases[c] = (biases[c] - lr * (m_b[c] / bc1) / ((v_b[c] / bc2).sqrt() + 1e-8)).clamp(-2.0, 2.0);
                }
                // Bits per byte = 8 * mean_bits_per_bit
                let bpb = 8.0 * (tot_bits / (tot_cnt.max(1) as f64));
                epoch_bpb.push(bpb);
            }

            let _ = (self.cu_mem_free)(d_x);
            let _ = (self.cu_mem_free)(d_y);
            let _ = (self.cu_mem_free)(d_c);
            let _ = (self.cu_mem_free)(d_w);
            let _ = (self.cu_mem_free)(d_b);
            let _ = (self.cu_mem_free)(d_gw);
            let _ = (self.cu_mem_free)(d_gb);
            let _ = (self.cu_mem_free)(d_bce);
            let _ = (self.cu_mem_free)(d_cnt);
        }

        Ok(CmixTrainResult {
            weights,
            biases,
            epoch_bpb,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Benchmark GPU parallel 8-tap Q12 transform throughput + CPU bit-exact parity.
    pub fn bench_gpu_encode(&self, input: &[u8], weights_q12: &[i16; 8]) -> Result<GpuEncodeBench, String> {
        let n = input.len();
        let w_i32: [i32; 8] = weights_q12.map(|v| v as i32);
        let mut gpu_out = vec![0u8; n];
        let mut d_in = 0u64;
        let mut d_out = 0u64;
        let mut d_w = 0u64;

        unsafe {
            check_cu((self.cu_mem_alloc)(&mut d_in, n), "alloc in")?;
            check_cu((self.cu_mem_alloc)(&mut d_out, n), "alloc out")?;
            check_cu((self.cu_mem_alloc)(&mut d_w, 32), "alloc w")?;
            check_cu((self.cu_memcpy_htod)(d_w, w_i32.as_ptr() as *const c_void, 32), "htod w")?;

            let block = 256u32;
            let grid = ((n as u32) + block - 1) / block;
            let mut n_i32 = n as i32;

            // Warmup
            check_cu((self.cu_memcpy_htod)(d_in, input.as_ptr() as *const c_void, n), "htod in warmup")?;
            let mut params: [*mut c_void; 4] = [
                &mut d_in as *mut _ as *mut c_void,
                &mut d_out as *mut _ as *mut c_void,
                &mut d_w as *mut _ as *mut c_void,
                &mut n_i32 as *mut _ as *mut c_void,
            ];
            check_cu((self.cu_launch_kernel)(self.fn_encode, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()), "warmup")?;
            check_cu((self.cu_ctx_sync)(), "warmup sync")?;

            // Timed kernel-only (8 iters)
            let iters = 8;
            let tk0 = Instant::now();
            for _ in 0..iters {
                check_cu((self.cu_launch_kernel)(self.fn_encode, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()), "kernel")?;
            }
            check_cu((self.cu_ctx_sync)(), "kernel sync")?;
            let kernel_ms = tk0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            // Timed e2e HtoD + kernel + DtoH (4 iters)
            let e_iters = 4;
            let te0 = Instant::now();
            for _ in 0..e_iters {
                check_cu((self.cu_memcpy_htod)(d_in, input.as_ptr() as *const c_void, n), "htod")?;
                check_cu((self.cu_launch_kernel)(self.fn_encode, grid, 1, 1, block, 1, 1, 0, ptr::null_mut(), params.as_mut_ptr(), ptr::null_mut()), "e2e kernel")?;
                check_cu((self.cu_memcpy_dtoh)(gpu_out.as_mut_ptr() as *mut c_void, d_out, n), "dtoh")?;
            }
            check_cu((self.cu_ctx_sync)(), "e2e sync")?;
            let e2e_ms = te0.elapsed().as_secs_f64() * 1000.0 / (e_iters as f64);

            let _ = (self.cu_mem_free)(d_in);
            let _ = (self.cu_mem_free)(d_out);
            let _ = (self.cu_mem_free)(d_w);

            let check_len = n.min(65536);
            let cpu_ref = crate::transforms::causal_8tap_forward(&input[..check_len], weights_q12);
            let bit_exact = gpu_out[..check_len] == cpu_ref[..];
            let mb = (n as f64) / (1024.0 * 1024.0);
            Ok(GpuEncodeBench {
                bytes: n,
                kernel_ms,
                e2e_ms,
                kernel_mb_per_s: mb / (kernel_ms / 1000.0),
                e2e_mb_per_s: mb / (e2e_ms / 1000.0),
                cpu_gpu_bit_exact: bit_exact,
            })
        }
    }
}
