//! ncomp-bin-gpu: Pure-Rust + dynamic CUDA NVRTC trainer and lossless binary codec verifier
//! for WASM, js2wasm, native ELF/PE executables, and bytecode streams.
//!
//! Hard rules:
//! - Zero Python anywhere.
//! - Zero devbox CPU training: `train` requires a live CUDA GPU (Colab L4 sm_89).
//! - 100% SHA-256 bit-exact round-trip verification on every benchmarked file.

mod blob;
mod cmix;
mod cuda;
mod transforms;

use blob::{
    domain_name, sha256_hex, BinNcw1Model, NcmbShard, NcteShard, BINP_GROUPS, BINP_TAPS,
    CMIX_CTXS, CMIX_MODELS, DOMAIN_BYTECODE, DOMAIN_ELF_PE, DOMAIN_JS2WASM, DOMAIN_WASM,
    NCTE_KIND_BYTECODE_8TAP, NCTE_KIND_ELF_BCJ_8TAP, NCTE_KIND_JS2WASM_8TAP, NCTE_KIND_WASM_8TAP,
    NUM_DOMAINS,
};
use cmix::{cmix_compress, cmix_decompress, extract_cmix_samples};
use cuda::CudaEngine;
use serde_json::json;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use transforms::{bcj_x86_transform, bytecode_split, bytecode_unsplit, wasm_split, wasm_unsplit, zigzag_encode_i8};

struct CorpusFile {
    label: &'static str,
    domain: usize,
    path: &'static str,
}

fn real_binary_corpus() -> Vec<CorpusFile> {
    vec![
        // js2wasm binaries (dedicated domain 1)
        CorpusFile { label: "js2wasm.wasm", domain: DOMAIN_JS2WASM, path: "/home/dev/src/powermouse/dist/js2wasm.wasm" },
        CorpusFile { label: "lowerer.wasm", domain: DOMAIN_JS2WASM, path: "/home/dev/src/powermouse/dist/lowerer.wasm" },
        // General WASM binaries (domain 0)
        CorpusFile { label: "brotliDec.wasm", domain: DOMAIN_WASM, path: "/home/dev/src/powermouse/dist/brotliDec.wasm" },
        CorpusFile { label: "scopedCss.wasm", domain: DOMAIN_WASM, path: "/home/dev/src/powermouse/dist/scopedCss.wasm" },
        CorpusFile { label: "vdomCore.wasm", domain: DOMAIN_WASM, path: "/home/dev/src/powermouse/dist/vdomCore.wasm" },
        CorpusFile { label: "core.wasm", domain: DOMAIN_WASM, path: "/home/dev/src/powermouse/dist/core.wasm" },
        CorpusFile { label: "blocker.wasm", domain: DOMAIN_WASM, path: "/home/dev/src/powermouse/dist/blocker.wasm" },
        CorpusFile { label: "holywisp_tls.wasm", domain: DOMAIN_WASM, path: "/home/dev/src/powermouse/dist/holywisp_tls.wasm" },
        // Native x86_64 ELF & Windows PE executables
        CorpusFile { label: "colab_scheduler.elf", domain: DOMAIN_ELF_PE, path: "/home/dev/src/krunkbots/ops/colab-gpu/colab_scheduler" },
        CorpusFile { label: "ds_sources.elf", domain: DOMAIN_ELF_PE, path: "/home/dev/src/krunkbots/ops/datasources/ds_sources" },
        CorpusFile { label: "ncomp.elf", domain: DOMAIN_ELF_PE, path: "/home/dev/src/krunker-rs/crates/kr-ncomp/target/release/ncomp" },
        CorpusFile { label: "doom.exe", domain: DOMAIN_ELF_PE, path: "/home/dev/src/vibeos/dist/win32-games/doom/doom.exe" },
        CorpusFile { label: "Bootstrapper.exe", domain: DOMAIN_ELF_PE, path: "/home/dev/src/holyWisp/.scratch/pekora-latest-src/RCCService/Bootstrapper.exe" },
        CorpusFile { label: "RobloxProxy64.dll", domain: DOMAIN_ELF_PE, path: "/home/dev/src/holyWisp/.scratch/pekora-latest-src/RCCService/RobloxProxy64.dll" },
        // Bytecode streams (real compiled VM wordcode/bytecode)
        CorpusFile { label: "patch-pango.pyc", domain: DOMAIN_BYTECODE, path: "/home/dev/src/vibeos/wasm/xfce/__pycache__/patch-pango-strict-abi.cpython-313.pyc" },
        CorpusFile { label: "harvest.pyc", domain: DOMAIN_BYTECODE, path: "/home/dev/src/holyWisp/tools/rbx-archive/__pycache__/harvest.cpython-313.pyc" },
        CorpusFile { label: "modern.pyc", domain: DOMAIN_BYTECODE, path: "/home/dev/src/holyWisp/tools/rbx-archive/__pycache__/modern.cpython-313.pyc" },
        CorpusFile { label: "clothing.pyc", domain: DOMAIN_BYTECODE, path: "/home/dev/src/holyWisp/tools/rbx-archive/__pycache__/clothing.cpython-313.pyc" },
        CorpusFile { label: "verify_e2e.pyc", domain: DOMAIN_BYTECODE, path: "/home/dev/src/holyWisp/tools/rbx-archive/__pycache__/verify_e2e.cpython-313.pyc" },
        CorpusFile { label: "bidi_firefox.pyc", domain: DOMAIN_BYTECODE, path: "/home/dev/src/holyWisp/tools/roblox-scrape/__pycache__/bidi_firefox.cpython-313.pyc" },
    ]
}

fn push_causal_samples(
    stream: &[u8],
    channel: usize,
    max_samples: usize,
    features: &mut Vec<f32>,
    targets: &mut Vec<f32>,
    group_ids: &mut Vec<i32>,
) {
    if stream.len() <= 12 {
        return;
    }
    let avail = stream.len() - 8;
    let stride = (avail / max_samples.max(1)).max(1);
    let mut added = 0usize;
    let mut i = 8usize;
    while i < stream.len() && added < max_samples {
        let prev1 = stream[i - 1] as i32;
        let prev2 = stream[i - 2] as i32;
        let grad = (prev1 - prev2).abs();
        let ctx = if grad == 0 {
            0
        } else if grad <= 8 {
            1
        } else if grad <= 48 {
            2
        } else {
            3
        };
        for k in 1..=8 {
            features.push(stream[i - k] as f32);
        }
        targets.push(stream[i] as f32);
        group_ids.push((channel * 4 + ctx) as i32);
        added += 1;
        i += stride;
    }
}

fn cmd_export_shards(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let corpus = real_binary_corpus();

    let mut ncte_f = [Vec::<f32>::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut ncte_t = [Vec::<f32>::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut ncte_g = [Vec::<i32>::new(), Vec::new(), Vec::new(), Vec::new()];

    let mut cmix_x = [Vec::<f32>::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut cmix_y = [Vec::<f32>::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut cmix_c = [Vec::<i32>::new(), Vec::new(), Vec::new(), Vec::new()];

    let mut manifest_files = Vec::new();
    for cf in &corpus {
        let Ok(raw) = fs::read(cf.path) else {
            eprintln!("[warn] skipping missing file: {}", cf.path);
            continue;
        };
        let d = cf.domain;
        match d {
            DOMAIN_WASM | DOMAIN_JS2WASM => {
                let sp = wasm_split(&raw);
                // Verify 100% bit-exact unsplit
                let rec = wasm_unsplit(&sp)?;
                if rec != raw {
                    return Err(format!("wasm_split/unsplit mismatch on {}", cf.label));
                }
                push_causal_samples(&sp.opcodes, 0, 22000, &mut ncte_f[d], &mut ncte_t[d], &mut ncte_g[d]);
                push_causal_samples(&sp.immediates, 1, 22000, &mut ncte_f[d], &mut ncte_t[d], &mut ncte_g[d]);
                // Extract neural context-mixer bit samples from opcodes + immediates
                let stride_op = (sp.opcodes.len() / 6000).max(1);
                let stride_im = (sp.immediates.len() / 6000).max(1);
                extract_cmix_samples(&sp.opcodes, cmix_y[d].len() + 36000, stride_op, &mut cmix_x[d], &mut cmix_y[d], &mut cmix_c[d]);
                extract_cmix_samples(&sp.immediates, cmix_y[d].len() + 36000, stride_im, &mut cmix_x[d], &mut cmix_y[d], &mut cmix_c[d]);
                println!(
                    "[export] wasm {:20} raw={:8} split_bodies={}/{} opcodes={:7} imms={:7} sha256_ok=true",
                    cf.label, raw.len(), sp.split_bodies, sp.total_bodies, sp.opcodes.len(), sp.immediates.len()
                );
            }
            DOMAIN_ELF_PE => {
                let cap = raw.len().min(512 * 1024);
                let slice = &raw[..cap];
                let bcj = bcj_x86_transform(slice, true);
                let rec = bcj_x86_transform(&bcj, false);
                if rec != slice {
                    return Err(format!("bcj roundtrip mismatch on {}", cf.label));
                }
                let (even, odd) = bytecode_split(&bcj);
                push_causal_samples(&even, 0, 25000, &mut ncte_f[d], &mut ncte_t[d], &mut ncte_g[d]);
                push_causal_samples(&odd, 1, 25000, &mut ncte_f[d], &mut ncte_t[d], &mut ncte_g[d]);
                let stride = (bcj.len() / 12000).max(1);
                extract_cmix_samples(&bcj, cmix_y[d].len() + 80000, stride, &mut cmix_x[d], &mut cmix_y[d], &mut cmix_c[d]);
                println!(
                    "[export] elf/pe {:18} raw={:8} used={:7} bcj_ok=true",
                    cf.label, raw.len(), slice.len()
                );
            }
            DOMAIN_BYTECODE => {
                let (even, odd) = bytecode_split(&raw);
                let rec = bytecode_unsplit(&even, &odd);
                if rec != raw {
                    return Err(format!("bytecode split mismatch on {}", cf.label));
                }
                push_causal_samples(&even, 0, 20000, &mut ncte_f[d], &mut ncte_t[d], &mut ncte_g[d]);
                push_causal_samples(&odd, 1, 20000, &mut ncte_f[d], &mut ncte_t[d], &mut ncte_g[d]);
                extract_cmix_samples(&even, cmix_y[d].len() + 40000, 1, &mut cmix_x[d], &mut cmix_y[d], &mut cmix_c[d]);
                extract_cmix_samples(&odd, cmix_y[d].len() + 40000, 1, &mut cmix_x[d], &mut cmix_y[d], &mut cmix_c[d]);
                println!(
                    "[export] bytecode {:16} raw={:8} even={:6} odd={:6} ok=true",
                    cf.label, raw.len(), even.len(), odd.len()
                );
            }
            _ => {}
        }
        manifest_files.push(json!({
            "label": cf.label,
            "domain": domain_name(d),
            "path": cf.path,
            "bytes": raw.len(),
            "sha256": sha256_hex(&raw),
        }));
    }

    let kinds = [NCTE_KIND_WASM_8TAP, NCTE_KIND_JS2WASM_8TAP, NCTE_KIND_ELF_BCJ_8TAP, NCTE_KIND_BYTECODE_8TAP];
    let names = ["wasm", "js2wasm", "elf_pe_bcj", "bytecode"];
    for d in 0..NUM_DOMAINS {
        let ncte = NcteShard {
            sample_kind: kinds[d],
            feature_dim: BINP_TAPS,
            num_channels: 2,
            num_contexts: 4,
            features: std::mem::take(&mut ncte_f[d]),
            targets: std::mem::take(&mut ncte_t[d]),
            group_ids: std::mem::take(&mut ncte_g[d]),
        };
        let ncte_bytes = ncte.to_bytes();
        let ncte_path = out_dir.join(format!("{}.ncte", names[d]));
        fs::write(&ncte_path, &ncte_bytes).map_err(|e| e.to_string())?;

        let ncmb = NcmbShard {
            domain_id: d as u16,
            num_models: CMIX_MODELS,
            num_ctxs: CMIX_CTXS,
            logits: std::mem::take(&mut cmix_x[d]),
            targets: std::mem::take(&mut cmix_y[d]),
            ctx_ids: std::mem::take(&mut cmix_c[d]),
        };
        let ncmb_bytes = ncmb.to_bytes();
        let ncmb_path = out_dir.join(format!("{}.ncmb", names[d]));
        fs::write(&ncmb_path, &ncmb_bytes).map_err(|e| e.to_string())?;

        println!(
            "[shard] {:14} ncte_samples={:7} ({:7} B) | ncmb_bit_samples={:7} ({:7} B)",
            names[d],
            ncte.targets.len(),
            ncte_bytes.len(),
            ncmb.targets.len(),
            ncmb_bytes.len()
        );
    }

    let manifest = json!({
        "version": 1,
        "files": manifest_files,
    });
    fs::write(out_dir.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap())
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn shard_residual_entropy_bps(shard: &NcteShard, weights_q12: &[[i16; BINP_TAPS]; BINP_GROUPS]) -> f64 {
    let mut hist = [0u64; 256];
    let n = shard.targets.len();
    for i in 0..n {
        let g = (shard.group_ids[i] as usize).min(BINP_GROUPS - 1);
        let w = &weights_q12[g];
        let base = i * BINP_TAPS;
        let mut acc: i32 = 2048;
        for k in 0..BINP_TAPS {
            acc += (w[k] as i32) * (shard.features[base + k] as i32);
        }
        let pred = (acc >> 12).clamp(0, 255) as u8;
        let targ = (shard.targets[i] as i32).clamp(0, 255) as u8;
        let zz = zigzag_encode_i8(targ.wrapping_sub(pred) as i8);
        hist[zz as usize] += 1;
    }
    let nf = n.max(1) as f64;
    let mut ent = 0.0f64;
    for &c in &hist {
        if c > 0 {
            let p = (c as f64) / nf;
            ent -= p * p.log2();
        }
    }
    ent
}

fn eval_cmix_q12_bpb(shard: &NcmbShard, w_q12: &[[i16; CMIX_MODELS]; CMIX_CTXS], b_q12: &[i16; CMIX_CTXS]) -> f64 {
    let n = shard.targets.len();
    if n == 0 {
        return 8.0;
    }
    let mut total_bits = 0.0f64;
    for i in 0..n {
        let c = (shard.ctx_ids[i] as usize).min(CMIX_CTXS - 1);
        let base = i * CMIX_MODELS;
        let mut z = (b_q12[c] as f64) / 4096.0;
        for m in 0..CMIX_MODELS {
            z += ((w_q12[c][m] as f64) / 4096.0) * (shard.logits[base + m] as f64);
        }
        let zc = z.clamp(-16.0, 16.0);
        let y = shard.targets[i] as f64;
        let log1p = if zc > 0.0 { zc + (-zc).exp().ln_1p() } else { zc.exp().ln_1p() };
        total_bits += (log1p - y * zc) / std::f64::consts::LN_2;
    }
    8.0 * (total_bits / (n as f64))
}

fn cmd_train_gpu(shards_dir: &Path, out_dir: &Path, epochs: usize) -> Result<(), String> {
    // Hard gate: MUST initialize live CUDA GPU (never CPU fallback!)
    let engine = CudaEngine::init()?;
    println!(
        "[gpu] device=\"{}\" sm={}.{} vram_mb={}",
        engine.info.name, engine.info.sm_major, engine.info.sm_minor, engine.info.total_vram_mb
    );
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let mut model = BinNcw1Model::fallback();
    let fallback = BinNcw1Model::fallback();
    let names = ["wasm", "js2wasm", "elf_pe_bcj", "bytecode"];
    let mut domain_metrics = serde_json::Map::new();
    let mut total_gpu_ms = 0.0f64;

    for d in 0..NUM_DOMAINS {
        let ncte_path = shards_dir.join(format!("{}.ncte", names[d]));
        let ncmb_path = shards_dir.join(format!("{}.ncmb", names[d]));

        let ncte = NcteShard::from_bytes(&fs::read(&ncte_path).map_err(|e| format!("read {:?}: {}", ncte_path, e))?)?;
        let ncmb = NcmbShard::from_bytes(&fs::read(&ncmb_path).map_err(|e| format!("read {:?}: {}", ncmb_path, e))?)?;

        // 1. Train BINP 8-tap causal predictor on GPU (HPO sweep over lr/tau)
        let base_causal_bps = shard_residual_entropy_bps(&ncte, &fallback.binp_weights[d]);
        let mut init_w = vec![0.0f32; BINP_GROUPS * BINP_TAPS];
        for g in 0..BINP_GROUPS {
            init_w[g * BINP_TAPS] = 1.0;
        }
        let hpo_cfgs: [(f32, f32); 3] = [(0.02, 0.05), (0.04, 0.02), (0.015, 0.01)];
        let mut best_causal_bps = base_causal_bps;
        let mut best_causal_q12 = fallback.binp_weights[d];
        let mut best_causal_curve = Vec::new();
        let mut causal_gpu_ms = 0.0f64;

        for (lr, tau) in hpo_cfgs {
            let res = engine.train_causal_log_l1(
                &ncte.features,
                &ncte.targets,
                &ncte.group_ids,
                BINP_TAPS,
                BINP_GROUPS,
                &init_w,
                epochs,
                lr,
                tau,
            )?;
            causal_gpu_ms += res.elapsed_ms;
            let mut cand = [[0i16; BINP_TAPS]; BINP_GROUPS];
            for g in 0..BINP_GROUPS {
                for k in 0..BINP_TAPS {
                    cand[g][k] = (res.weights[g * BINP_TAPS + k] * 4096.0).round().clamp(-8192.0, 8192.0) as i16;
                }
            }
            let bps = shard_residual_entropy_bps(&ncte, &cand);
            println!(
                "[gpu-binp] domain={:12} lr={:.3} tau={:.3} ep1={:.4} ep_mid={:.4} ep_end={:.4} q12_bps={:.4} (base={:.4}) ms={:.1}",
                names[d],
                lr,
                tau,
                res.epoch_losses.first().copied().unwrap_or(0.0),
                res.epoch_losses[res.epoch_losses.len() / 2],
                res.epoch_losses.last().copied().unwrap_or(0.0),
                bps,
                base_causal_bps,
                res.elapsed_ms
            );
            if bps < best_causal_bps {
                best_causal_bps = bps;
                best_causal_q12 = cand;
                best_causal_curve = res.epoch_losses;
            }
        }
        model.binp_weights[d] = best_causal_q12;
        total_gpu_ms += causal_gpu_ms;

        // 2. Train BINM 6-model x 8-context Neural Context Mixer on GPU (exact BCE in bpb!)
        let base_cmix_bpb = eval_cmix_q12_bpb(&ncmb, &fallback.binm_weights[d], &fallback.binm_bias[d]);
        let cmix_cfgs: [(f32, f32); 3] = [(0.05, 1e-4), (0.03, 5e-4), (0.08, 1e-4)];
        let mut best_cmix_bpb = base_cmix_bpb;
        let mut best_cmix_w = fallback.binm_weights[d];
        let mut best_cmix_b = fallback.binm_bias[d];
        let mut best_cmix_curve = Vec::new();
        let mut cmix_gpu_ms = 0.0f64;

        for (lr, l2) in cmix_cfgs {
            let res = engine.train_cmix_bce(
                &ncmb.logits,
                &ncmb.targets,
                &ncmb.ctx_ids,
                CMIX_MODELS,
                CMIX_CTXS,
                epochs,
                lr,
                l2,
            )?;
            cmix_gpu_ms += res.elapsed_ms;
            let mut cw = [[0i16; CMIX_MODELS]; CMIX_CTXS];
            let mut cb = [0i16; CMIX_CTXS];
            for c in 0..CMIX_CTXS {
                for m in 0..CMIX_MODELS {
                    cw[c][m] = (res.weights[c * CMIX_MODELS + m] * 4096.0).round().clamp(-10240.0, 10240.0) as i16;
                }
                cb[c] = (res.biases[c] * 4096.0).round().clamp(-8192.0, 8192.0) as i16;
            }
            let q12_bpb = eval_cmix_q12_bpb(&ncmb, &cw, &cb);
            let ep1 = res.epoch_bpb.first().copied().unwrap_or(8.0);
            let ep_mid = res.epoch_bpb[res.epoch_bpb.len() / 2];
            let ep_end = res.epoch_bpb.last().copied().unwrap_or(8.0);
            println!(
                "[gpu-binm] domain={:12} lr={:.3} l2={:.4} bpb_ep1={:.4} bpb_mid={:.4} bpb_end={:.4} q12_bpb={:.4} (base={:.4}, delta={:+.4}) ms={:.1}",
                names[d], lr, l2, ep1, ep_mid, ep_end, q12_bpb, base_cmix_bpb, q12_bpb - base_cmix_bpb, res.elapsed_ms
            );
            if q12_bpb < best_cmix_bpb {
                best_cmix_bpb = q12_bpb;
                best_cmix_w = cw;
                best_cmix_b = cb;
                best_cmix_curve = res.epoch_bpb;
            }
        }
        model.binm_weights[d] = best_cmix_w;
        model.binm_bias[d] = best_cmix_b;
        total_gpu_ms += cmix_gpu_ms;

        // Sample 10 evenly spaced points from the epoch curve for compact JSON
        let sample_curve_f64 = |v: &[f64]| -> Vec<f64> {
            if v.is_empty() {
                return vec![];
            }
            (0..10)
                .map(|i| v[(i * (v.len() - 1)) / 9])
                .collect()
        };
        let sample_curve_f32 = |v: &[f32]| -> Vec<f32> {
            if v.is_empty() {
                return vec![];
            }
            (0..10)
                .map(|i| v[(i * (v.len() - 1)) / 9])
                .collect()
        };

        domain_metrics.insert(
            names[d].to_string(),
            json!({
                "ncte_samples": ncte.targets.len(),
                "ncmb_bit_samples": ncmb.targets.len(),
                "epochs": epochs,
                "binp_causal": {
                    "base_q12_bps": base_causal_bps,
                    "best_q12_bps": best_causal_bps,
                    "delta_bps": best_causal_bps - base_causal_bps,
                    "gpu_ms": causal_gpu_ms,
                    "loss_curve_10pt": sample_curve_f32(&best_causal_curve),
                },
                "binm_cmix": {
                    "base_uniform_bpb": base_cmix_bpb,
                    "best_learned_q12_bpb": best_cmix_bpb,
                    "delta_bpb": best_cmix_bpb - base_cmix_bpb,
                    "gpu_ms": cmix_gpu_ms,
                    "bpb_curve_10pt": sample_curve_f64(&best_cmix_curve),
                    "weights_q12": best_cmix_w,
                    "bias_q12": best_cmix_b,
                }
            }),
        );
    }

    // 3. GPU 32 MB parallel transform throughput benchmark + CPU bit-exact parity
    let bench_bytes = 32 * 1024 * 1024usize;
    let bench_buf: Vec<u8> = (0..bench_bytes).map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xFF) as u8).collect();
    let gbench = engine.bench_gpu_encode(&bench_buf, &model.binp_weights[DOMAIN_WASM][0])?;
    println!(
        "[gpu-bench] bytes={} kernel_ms={:.3} kernel_MB/s={:.1} e2e_ms={:.3} e2e_MB/s={:.1} cpu_gpu_bit_exact={}",
        gbench.bytes, gbench.kernel_ms, gbench.kernel_mb_per_s, gbench.e2e_ms, gbench.e2e_mb_per_s, gbench.cpu_gpu_bit_exact
    );

    // 4. Serialize extended NCW1 blob and verify round-trip parse + CRC32
    let ncw1_bytes = model.to_extended_ncw1(&[]);
    let _parsed = BinNcw1Model::from_extended_ncw1(&ncw1_bytes)?;
    let ncw1_sha = sha256_hex(&ncw1_bytes);
    let ncw1_path = out_dir.join("ncomp_bin_v1.ncw1");
    fs::write(&ncw1_path, &ncw1_bytes).map_err(|e| e.to_string())?;

    let metrics = json!({
        "format": "NCW1-BIN-V1",
        "gpu_name": engine.info.name,
        "gpu_sm": format!("{}.{}", engine.info.sm_major, engine.info.sm_minor),
        "gpu_vram_mb": engine.info.total_vram_mb,
        "total_train_gpu_ms": total_gpu_ms,
        "ncw1_bytes": ncw1_bytes.len(),
        "ncw1_sha256": ncw1_sha,
        "gpu_encode_bench": {
            "bytes": gbench.bytes,
            "kernel_ms": gbench.kernel_ms,
            "kernel_mb_per_s": gbench.kernel_mb_per_s,
            "e2e_ms": gbench.e2e_ms,
            "e2e_mb_per_s": gbench.e2e_mb_per_s,
            "cpu_gpu_bit_exact": gbench.cpu_gpu_bit_exact,
        },
        "domains": domain_metrics,
    });
    let metrics_path = out_dir.join("ncomp_bin_v1_metrics.json");
    fs::write(&metrics_path, serde_json::to_string_pretty(&metrics).unwrap()).map_err(|e| e.to_string())?;

    println!(
        "BIN_GPU_TRAIN_COMPLETE ncw1={} bytes={} sha256={} total_gpu_ms={:.1}",
        ncw1_path.display(),
        ncw1_bytes.len(),
        ncw1_sha,
        total_gpu_ms
    );
    Ok(())
}

fn brotli_q11_w22(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut w = brotli::CompressorWriter::new(&mut out, 4096, 11, 22);
        w.write_all(data).unwrap();
    }
    out
}

fn run_pipe_compressor(bin: &str, args: &[&str], data: &[u8]) -> Result<Vec<u8>, String> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("spawn {}: {}", bin, e))?;
    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(data).map_err(|e| e.to_string())?;
    }
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("{} exited with {}", bin, out.status));
    }
    Ok(out.stdout)
}

fn xz_9e(data: &[u8]) -> Vec<u8> {
    run_pipe_compressor("/usr/bin/xz", &["-9e", "-c"], data).unwrap_or_else(|_| data.to_vec())
}

fn xz_decompress(data: &[u8]) -> Vec<u8> {
    run_pipe_compressor("/usr/bin/xz", &["-d", "-c"], data).unwrap_or_default()
}

fn zstd_19(data: &[u8]) -> Vec<u8> {
    run_pipe_compressor("/usr/bin/zstd", &["-19", "-q", "-c"], data).unwrap_or_else(|_| data.to_vec())
}

fn wasm_opt_oz_br11(path: &str) -> Option<usize> {
    let tmp = "/tmp/ncomp_bin_wasm_opt_tmp.wasm";
    let status = Command::new("/home/dev/.local/bin/wasm-opt")
        .args(["-Oz", "--enable-bulk-memory", "--enable-sign-ext", "--enable-simd", "--enable-nontrapping-float-to-int", path, "-o", tmp])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;
    if !status.success() {
        return None;
    }
    let opt_bytes = fs::read(tmp).ok()?;
    let _ = fs::remove_file(tmp);
    Some(brotli_q11_w22(&opt_bytes).len())
}

/// Encode a substream choosing the smaller of (0 = learned L4 neural cmix, 1 = xz -9e on transformed stream)
/// and verify exact round-trip decode!
fn encode_substream_best(
    stream: &[u8],
    w: &[[i16; CMIX_MODELS]; CMIX_CTXS],
    b: &[i16; CMIX_CTXS],
) -> Result<(Vec<u8>, usize, usize), String> {
    if stream.is_empty() {
        return Ok((vec![0u8; 5], 0, 0));
    }
    let cmix_bytes = cmix_compress(stream, w, b);
    let cmix_dec = cmix_decompress(&cmix_bytes, stream.len(), w, b);
    if cmix_dec != stream {
        return Err("cmix round-trip mismatch!".to_string());
    }
    let xz_bytes = xz_9e(stream);
    let xz_dec = xz_decompress(&xz_bytes);
    if xz_dec != stream {
        return Err("xz round-trip mismatch!".to_string());
    }
    let (mode, payload) = if cmix_bytes.len() <= xz_bytes.len() {
        (0u8, &cmix_bytes)
    } else {
        (1u8, &xz_bytes)
    };
    let mut framed = Vec::with_capacity(5 + payload.len());
    framed.push(mode);
    framed.extend_from_slice(&(stream.len() as u32).to_le_bytes());
    framed.extend_from_slice(payload);
    Ok((framed, cmix_bytes.len(), xz_bytes.len()))
}

fn cmd_bench(ncw1_path: &Path, out_json: &Path) -> Result<(), String> {
    let ncw1_raw = fs::read(ncw1_path).map_err(|e| format!("read {:?}: {}", ncw1_path, e))?;
    let learned = BinNcw1Model::from_extended_ncw1(&ncw1_raw)?;
    let fallback = BinNcw1Model::fallback();
    let corpus = real_binary_corpus();

    let mut rows = Vec::new();
    let mut tot_raw = 0usize;
    let mut tot_br11 = 0usize;
    let mut tot_zstd19 = 0usize;
    let mut tot_xz9e = 0usize;
    let mut tot_cmix_fb = 0usize;
    let mut tot_cmix_learned = 0usize;
    let mut tot_ncomp_full = 0usize;
    let mut all_sha_ok = true;

    println!(
        "{:<20} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>10} {:>8}",
        "file", "raw", "br11", "zstd19", "xz9e", "cmix_fb", "cmix_L4", "ncomp_bin", "sha_ok"
    );

    for cf in &corpus {
        let Ok(raw) = fs::read(cf.path) else {
            continue;
        };
        let t0 = Instant::now();
        let d = cf.domain;
        let orig_sha = sha256_hex(&raw);

        let br11_len = brotli_q11_w22(&raw).len();
        let zstd19_len = zstd_19(&raw).len();
        let xz9e_len = xz_9e(&raw).len();
        let wasm_opt_len = if d == DOMAIN_WASM || d == DOMAIN_JS2WASM { wasm_opt_oz_br11(cf.path) } else { None };

        let (cmix_fb_len, cmix_learned_len, full_len, sha_ok) = match d {
            DOMAIN_WASM | DOMAIN_JS2WASM => {
                let sp = wasm_split(&raw);
                let rec = wasm_unsplit(&sp)?;
                let ok = sha256_hex(&rec) == orig_sha;

                let fb_op = cmix_compress(&sp.opcodes, &fallback.binm_weights[d], &fallback.binm_bias[d]);
                let fb_im = cmix_compress(&sp.immediates, &fallback.binm_weights[d], &fallback.binm_bias[d]);
                let fb_ot = cmix_compress(&sp.other, &fallback.binm_weights[d], &fallback.binm_bias[d]);
                let fb_total = 12 + fb_op.len() + fb_im.len() + fb_ot.len();

                let (b_op, l_op, _) = encode_substream_best(&sp.opcodes, &learned.binm_weights[d], &learned.binm_bias[d])?;
                let (b_im, l_im, _) = encode_substream_best(&sp.immediates, &learned.binm_weights[d], &learned.binm_bias[d])?;
                let (b_ot, l_ot, _) = encode_substream_best(&sp.other, &learned.binm_weights[d], &learned.binm_bias[d])?;
                let learned_total = 12 + l_op + l_im + l_ot;
                let full_total = 12 + b_op.len() + b_im.len() + b_ot.len();
                (fb_total, learned_total, full_total, ok)
            }
            DOMAIN_ELF_PE => {
                let bcj = bcj_x86_transform(&raw, true);
                let rec = bcj_x86_transform(&bcj, false);
                let ok = sha256_hex(&rec) == orig_sha;

                let fb = cmix_compress(&bcj, &fallback.binm_weights[d], &fallback.binm_bias[d]);
                let (best, l_len, _) = encode_substream_best(&bcj, &learned.binm_weights[d], &learned.binm_bias[d])?;
                (4 + fb.len(), 4 + l_len, 4 + best.len(), ok)
            }
            DOMAIN_BYTECODE => {
                let (even, odd) = bytecode_split(&raw);
                let rec = bytecode_unsplit(&even, &odd);
                let ok = sha256_hex(&rec) == orig_sha;

                let fb_e = cmix_compress(&even, &fallback.binm_weights[d], &fallback.binm_bias[d]);
                let fb_o = cmix_compress(&odd, &fallback.binm_weights[d], &fallback.binm_bias[d]);
                let (b_e, l_e, _) = encode_substream_best(&even, &learned.binm_weights[d], &learned.binm_bias[d])?;
                let (b_o, l_o, _) = encode_substream_best(&odd, &learned.binm_weights[d], &learned.binm_bias[d])?;
                (8 + fb_e.len() + fb_o.len(), 8 + l_e + l_o, 8 + b_e.len() + b_o.len(), ok)
            }
            _ => (raw.len(), raw.len(), raw.len(), true),
        };

        all_sha_ok &= sha_ok;
        tot_raw += raw.len();
        tot_br11 += br11_len;
        tot_zstd19 += zstd19_len;
        tot_xz9e += xz9e_len;
        tot_cmix_fb += cmix_fb_len;
        tot_cmix_learned += cmix_learned_len;
        tot_ncomp_full += full_len;

        println!(
            "{:<20} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>10} {:>8}",
            cf.label, raw.len(), br11_len, zstd19_len, xz9e_len, cmix_fb_len, cmix_learned_len, full_len, sha_ok
        );

        rows.push(json!({
            "label": cf.label,
            "domain": domain_name(d),
            "raw_bytes": raw.len(),
            "brotli_q11_w22": br11_len,
            "zstd_19": zstd19_len,
            "xz_9e": xz9e_len,
            "wasm_opt_oz_br11_lossy": wasm_opt_len,
            "cmix_fallback_bytes": cmix_fb_len,
            "cmix_learned_l4_bytes": cmix_learned_len,
            "cmix_learned_vs_fallback_pct": 100.0 * ((cmix_fb_len as f64) - (cmix_learned_len as f64)) / (cmix_fb_len.max(1) as f64),
            "ncomp_bin_full_bytes": full_len,
            "win_vs_br11_pct": 100.0 * ((br11_len as f64) - (full_len as f64)) / (br11_len.max(1) as f64),
            "win_vs_zstd19_pct": 100.0 * ((zstd19_len as f64) - (full_len as f64)) / (zstd19_len.max(1) as f64),
            "win_vs_xz9e_pct": 100.0 * ((xz9e_len as f64) - (full_len as f64)) / (xz9e_len.max(1) as f64),
            "sha256_roundtrip_ok": sha_ok,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        }));
    }

    println!(
        "{:<20} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10} {:>10} {:>8}",
        "TOTAL", tot_raw, tot_br11, tot_zstd19, tot_xz9e, tot_cmix_fb, tot_cmix_learned, tot_ncomp_full, all_sha_ok
    );

    let report = json!({
        "ncw1_path": ncw1_path.display().to_string(),
        "ncw1_sha256": sha256_hex(&ncw1_raw),
        "all_sha256_roundtrip_ok": all_sha_ok,
        "totals": {
            "raw_bytes": tot_raw,
            "brotli_q11_w22": tot_br11,
            "zstd_19": tot_zstd19,
            "xz_9e": tot_xz9e,
            "cmix_fallback_bytes": tot_cmix_fb,
            "cmix_learned_l4_bytes": tot_cmix_learned,
            "cmix_learned_vs_fallback_pct": 100.0 * ((tot_cmix_fb as f64) - (tot_cmix_learned as f64)) / (tot_cmix_fb.max(1) as f64),
            "ncomp_bin_full_bytes": tot_ncomp_full,
            "win_vs_br11_pct": 100.0 * ((tot_br11 as f64) - (tot_ncomp_full as f64)) / (tot_br11.max(1) as f64),
            "win_vs_zstd19_pct": 100.0 * ((tot_zstd19 as f64) - (tot_ncomp_full as f64)) / (tot_zstd19.max(1) as f64),
            "win_vs_xz9e_pct": 100.0 * ((tot_xz9e as f64) - (tot_ncomp_full as f64)) / (tot_xz9e.max(1) as f64),
        },
        "files": rows,
    });
    fs::write(out_json, serde_json::to_string_pretty(&report).unwrap()).map_err(|e| e.to_string())?;
    Ok(())
}

fn collect_pe_files_rec(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            // Skip meson-private sanitycheckc build dirs
            if p.file_name().and_then(|s| s.to_str()) == Some("meson-private") {
                continue;
            }
            collect_pe_files_rec(&p, out);
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let ext_l = ext.to_ascii_lowercase();
            if ext_l == "exe" || ext_l == "dll" || ext_l == "sys" {
                out.push(p);
            }
        }
    }
}

fn push_kr_ncte_samples(
    stream: &[u8],
    max_samples: usize,
    features: &mut Vec<f32>,
    targets: &mut Vec<f32>,
    group_ids: &mut Vec<i32>,
) {
    if stream.len() <= 16 {
        return;
    }
    let avail = stream.len() - 8;
    let stride = (avail / max_samples.max(1)).max(1);
    let mut added = 0usize;
    let mut i = 8usize;
    while i < stream.len() && added < max_samples {
        let prev = stream[i - 1];
        let ctx = ((prev as usize) >> 5).min(7);
        for k in 1..=8 {
            features.push(stream[i - k] as f32);
        }
        targets.push(stream[i] as f32);
        group_ids.push(ctx as i32);
        added += 1;
        i += stride;
    }
}

fn cmd_export_vibeos_pe(out_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let mut paths = Vec::new();
    collect_pe_files_rec(Path::new("/home/dev/src/vibeos"), &mut paths);
    collect_pe_files_rec(Path::new("/home/dev/.cache/vibebox"), &mut paths);
    paths.sort();

    // Deduplicate in-place by full-file SHA-256 (zero file copies!)
    let mut seen_sha = HashSet::new();
    let mut unique: Vec<(PathBuf, usize, String)> = Vec::new();
    for p in paths {
        let Ok(meta) = fs::metadata(&p) else { continue };
        let sz = meta.len() as usize;
        if sz < 4096 {
            continue;
        }
        let Ok(raw) = fs::read(&p) else { continue };
        if raw.len() < 64 || &raw[0..2] != b"MZ" {
            continue;
        }
        let sha = sha256_hex(&raw);
        if seen_sha.insert(sha.clone()) {
            unique.push((p, sz, sha));
        }
    }
    // Sort deterministically by size descending so every 4th file gives a stratified size/era split
    unique.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut train_list = Vec::new();
    let mut held_list = Vec::new();
    let mut train_bytes = 0usize;
    let mut held_bytes = 0usize;

    let mut tr_f = Vec::new();
    let mut tr_t = Vec::new();
    let mut tr_g = Vec::new();
    let mut tr_x = Vec::new();
    let mut tr_y = Vec::new();
    let mut tr_c = Vec::new();

    let mut ho_f = Vec::new();
    let mut ho_t = Vec::new();
    let mut ho_g = Vec::new();
    let mut ho_x = Vec::new();
    let mut ho_y = Vec::new();
    let mut ho_c = Vec::new();

    for (idx, (p, sz, sha)) in unique.iter().enumerate() {
        let is_heldout = (idx % 4) == 3;
        let raw = fs::read(p).map_err(|e| e.to_string())?;
        // Read up to 1 MiB slice from PE for fast BCJ + sample extraction
        let cap = raw.len().min(1024 * 1024);
        let bcj = bcj_x86_transform(&raw[..cap], true);
        let rec = bcj_x86_transform(&bcj, false);
        if rec != raw[..cap] {
            return Err(format!("BCJ roundtrip failed on {}", p.display()));
        }
        let entry = json!({
            "path": p.display().to_string(),
            "name": p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
            "bytes": sz,
            "sha256": sha,
        });
        if is_heldout {
            held_bytes += *sz;
            held_list.push(entry);
            push_kr_ncte_samples(&bcj, 15000, &mut ho_f, &mut ho_t, &mut ho_g);
            let stride = (bcj.len() / 4000).max(1);
            extract_cmix_samples(&bcj, ho_y.len() + 30000, stride, &mut ho_x, &mut ho_y, &mut ho_c);
        } else {
            train_bytes += *sz;
            train_list.push(entry);
            push_kr_ncte_samples(&bcj, 18000, &mut tr_f, &mut tr_t, &mut tr_g);
            let stride = (bcj.len() / 3500).max(1);
            extract_cmix_samples(&bcj, tr_y.len() + 26000, stride, &mut tr_x, &mut tr_y, &mut tr_c);
        }
    }

    let tr_ncte = NcteShard {
        sample_kind: NCTE_KIND_ELF_BCJ_8TAP,
        feature_dim: BINP_TAPS,
        num_channels: 1,
        num_contexts: 8,
        features: tr_f,
        targets: tr_t,
        group_ids: tr_g,
    };
    let tr_ncmb = NcmbShard {
        domain_id: DOMAIN_ELF_PE as u16,
        num_models: CMIX_MODELS,
        num_ctxs: CMIX_CTXS,
        logits: tr_x,
        targets: tr_y,
        ctx_ids: tr_c,
    };
    let ho_ncte = NcteShard {
        sample_kind: NCTE_KIND_ELF_BCJ_8TAP,
        feature_dim: BINP_TAPS,
        num_channels: 1,
        num_contexts: 8,
        features: ho_f,
        targets: ho_t,
        group_ids: ho_g,
    };
    let ho_ncmb = NcmbShard {
        domain_id: DOMAIN_ELF_PE as u16,
        num_models: CMIX_MODELS,
        num_ctxs: CMIX_CTXS,
        logits: ho_x,
        targets: ho_y,
        ctx_ids: ho_c,
    };

    fs::write(out_dir.join("elf_pe_bcj.ncte"), tr_ncte.to_bytes()).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("elf_pe_bcj.ncmb"), tr_ncmb.to_bytes()).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("vibeos_pe_heldout.ncte"), ho_ncte.to_bytes()).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("vibeos_pe_heldout.ncmb"), ho_ncmb.to_bytes()).map_err(|e| e.to_string())?;

    let split_json = json!({
        "unique_pe_files": unique.len(),
        "train_files": train_list.len(),
        "train_bytes": train_bytes,
        "heldout_files": held_list.len(),
        "heldout_bytes": held_bytes,
        "train_ncte_samples": tr_ncte.targets.len(),
        "train_ncmb_bit_samples": tr_ncmb.targets.len(),
        "heldout_ncte_samples": ho_ncte.targets.len(),
        "heldout_ncmb_bit_samples": ho_ncmb.targets.len(),
        "train": train_list,
        "heldout": held_list,
    });
    fs::write(out_dir.join("vibeos_pe_split.json"), serde_json::to_string_pretty(&split_json).unwrap())
        .map_err(|e| e.to_string())?;

    println!(
        "[vibeos-pe] unique={} train={} ({} B, ncte={}, ncmb={}) | heldout={} ({} B, ncte={}, ncmb={})",
        unique.len(),
        train_list.len(),
        train_bytes,
        tr_ncte.targets.len(),
        tr_ncmb.targets.len(),
        held_list.len(),
        held_bytes,
        ho_ncte.targets.len(),
        ho_ncmb.targets.len()
    );
    Ok(())
}

fn cmd_eval_heldout(shards_dir: &Path, ncw1_v1: &Path, ncw1_v2: &Path) -> Result<(), String> {
    let ho_ncte = NcteShard::from_bytes(&fs::read(shards_dir.join("vibeos_pe_heldout.ncte")).map_err(|e| e.to_string())?)?;
    let ho_ncmb = NcmbShard::from_bytes(&fs::read(shards_dir.join("vibeos_pe_heldout.ncmb")).map_err(|e| e.to_string())?)?;
    let fb = BinNcw1Model::fallback();
    let v1 = BinNcw1Model::from_extended_ncw1(&fs::read(ncw1_v1).map_err(|e| e.to_string())?)?;
    let v2 = BinNcw1Model::from_extended_ncw1(&fs::read(ncw1_v2).map_err(|e| e.to_string())?)?;

    let d = DOMAIN_ELF_PE;
    let bps_fb = shard_residual_entropy_bps(&ho_ncte, &fb.binp_weights[d]);
    let bps_v1 = shard_residual_entropy_bps(&ho_ncte, &v1.binp_weights[d]);
    let bps_v2 = shard_residual_entropy_bps(&ho_ncte, &v2.binp_weights[d]);

    let bpb_fb = eval_cmix_q12_bpb(&ho_ncmb, &fb.binm_weights[d], &fb.binm_bias[d]);
    let bpb_v1 = eval_cmix_q12_bpb(&ho_ncmb, &v1.binm_weights[d], &v1.binm_bias[d]);
    let bpb_v2 = eval_cmix_q12_bpb(&ho_ncmb, &v2.binm_weights[d], &v2.binm_bias[d]);

    println!("[heldout-pe] ncte_samples={} ncmb_bit_samples={}", ho_ncte.targets.len(), ho_ncmb.targets.len());
    println!("[heldout-pe] BINP bps: fallback={:.4} | v1={:.4} ({:+.4}) | v2_vibeos={:.4} ({:+.4} vs fb, {:+.4} vs v1)",
        bps_fb, bps_v1, bps_v1 - bps_fb, bps_v2, bps_v2 - bps_fb, bps_v2 - bps_v1);
    println!("[heldout-pe] BINM bpb: fallback={:.4} | v1={:.4} ({:+.4}) | v2_vibeos={:.4} ({:+.4} vs fb, {:+.4} vs v1)",
        bpb_fb, bpb_v1, bpb_v1 - bpb_fb, bpb_v2, bpb_v2 - bpb_fb, bpb_v2 - bpb_v1);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  ncomp-bin-gpu export-shards <out_dir>");
        eprintln!("  ncomp-bin-gpu export-vibeos-pe <out_dir>");
        eprintln!("  ncomp-bin-gpu train <shards_dir> <out_dir> [epochs]");
        eprintln!("  ncomp-bin-gpu bench <ncw1_path> <out_json>");
        eprintln!("  ncomp-bin-gpu eval-heldout <shards_dir> <v1.ncw1> <v2.ncw1>");
        std::process::exit(2);
    }
    let res = match args[1].as_str() {
        "export-shards" => cmd_export_shards(Path::new(&args[2])),
        "export-vibeos-pe" => cmd_export_vibeos_pe(Path::new(&args[2])),
        "train" => {
            let epochs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(300);
            cmd_train_gpu(Path::new(&args[2]), Path::new(&args[3]), epochs)
        }
        "bench" => cmd_bench(Path::new(&args[2]), Path::new(&args[3])),
        "eval-heldout" => cmd_eval_heldout(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4])),
        other => Err(format!("Unknown subcommand: {}", other)),
    };
    if let Err(e) = res {
        eprintln!("[error] {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bcj_bijective_roundtrip() {
        let mut data: Vec<u8> = (0..8192).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        data[10] = 0xE8;
        data[11] = 0x10;
        data[12] = 0x00;
        data[13] = 0x00;
        data[14] = 0x00;
        data[15] = 0xE9;
        data[16] = 0xE8;
        let enc = bcj_x86_transform(&data, true);
        assert_ne!(enc, data);
        let dec = bcj_x86_transform(&enc, false);
        assert_eq!(dec, data);
    }

    #[test]
    fn test_cmix_roundtrip() {
        let m = BinNcw1Model::fallback();
        let data: Vec<u8> = (0..4096).map(|i| ((i * 7 + (i >> 3)) & 0xFF) as u8).collect();
        let comp = cmix_compress(&data, &m.binm_weights[0], &m.binm_bias[0]);
        let dec = cmix_decompress(&comp, data.len(), &m.binm_weights[0], &m.binm_bias[0]);
        assert_eq!(dec, data);
        assert!(comp.len() < data.len());
    }

    #[test]
    fn test_ncw1_extended_roundtrip() {
        let mut m = BinNcw1Model::fallback();
        m.binm_weights[0][3][5] = 2048;
        m.binp_weights[2][1][4] = -512;
        let bytes = m.to_extended_ncw1(&[]);
        let parsed = BinNcw1Model::from_extended_ncw1(&bytes).expect("parse ncw1");
        assert_eq!(parsed.binm_weights[0][3][5], 2048);
        assert_eq!(parsed.binp_weights[2][1][4], -512);
    }
}
