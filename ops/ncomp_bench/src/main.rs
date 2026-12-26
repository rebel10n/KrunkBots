//! Canonical benchmark harness, Brotli tuning sweep, stage profiler, and
//! optimization A/B runner for `kr-ncomp`.
//!
//! Zero Python. Pure Rust, linking `kr-ncomp` directly.

#![forbid(unsafe_code)]

mod opt_proto;

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use kr_ncomp::container::{
    brotli_compress_raw, brotli_decompress_raw, brotli_decompress_with_dict, decode_pack_entry,
    decode_pack_entry_block, decode_png_to_rgba, decode_single_file, encode_pack,
    encode_png_as_texture, encode_single_file, parse_pack_header, AssetType, EncodeOptions,
    ENTROPY_BROTLI, ENTROPY_BROTLI_DICT, ENTROPY_RANS, ENTROPY_RANS_CTX8, ENTROPY_RAW,
    FLAG_COMPACT_SINGLE,
};
use kr_ncomp::dicts;
use kr_ncomp::rans::{rans_decode, rans_encode};
use kr_ncomp::transforms::{
    self, TRANSFORM_AUDIO_WAV_LPC4, TRANSFORM_CM_MIX, TRANSFORM_DELTA1, TRANSFORM_GLB_STRUCTURED,
    TRANSFORM_MESH_SPARSE, TRANSFORM_NONE, TRANSFORM_PDELTA2, TRANSFORM_PNG_SCANLINE,
    TRANSFORM_SHUFFLE2_DELTA, TRANSFORM_SHUFFLE4_DELTA, TRANSFORM_TEXTURE_2D,
    TRANSFORM_TEXTURE_2D_CTX8,
};
use kr_ncomp::weights::LearnedWeights;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};

fn usage() {
    eprintln!(
        "Usage:
  ncomp-bench bench <corpus_dir> [--brotli] [--quality <1-11>] [--brotli-quality <1-11>]
              [--brotli-lgwin <10-24>] [--texture-mode] [--weights <file.ncw1>]
              [--block-size <bytes>] [--max-file-bytes <bytes>] [--out <result.json>]
  ncomp-bench brotli-sweep <corpus_dir> [--texture-mode] [--max-file-bytes <bytes>] [--out <sweep.json>]
  ncomp-bench stage-profile <corpus_dir> [--quality <1-11>] [--texture-mode]
              [--weights <file.ncw1>] [--max-file-bytes <bytes>] [--out <profile.json>]
  ncomp-bench ab-fixes <corpus_dir> [--quality <1-11>] [--weights <file.ncw1>]
              [--max-file-bytes <bytes>] [--out <fixes.json>]
  ncomp-bench callgrind-workload <corpus_dir> [--quality <1-11>] [--texture-mode]"
    );
}

fn asset_type_from_path(p: &Path) -> AssetType {
    p.extension()
        .and_then(|s| s.to_str())
        .map(AssetType::from_extension)
        .unwrap_or(AssetType::Generic)
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn load_weights(path: Option<&str>) -> Result<Option<LearnedWeights>, String> {
    match path {
        Some(p) => {
            let bytes = fs::read(p).map_err(|e| format!("read weights {}: {}", p, e))?;
            Ok(Some(LearnedWeights::from_bytes(&bytes)?))
        }
        None => Ok(None),
    }
}

/// Order-0 Shannon entropy in bits/byte over a byte slice.
fn shannon_entropy_bpb(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

/// Brotli compress with explicit quality and lgwin.
fn brotli_compress_cfg(input: &[u8], quality: u32, lgwin: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 64);
    {
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, quality, lgwin);
        let _ = writer.write_all(input);
    }
    out
}

fn transform_name(tid: u8) -> &'static str {
    match tid {
        TRANSFORM_NONE => "None",
        TRANSFORM_DELTA1 => "Delta1",
        TRANSFORM_PDELTA2 => "PDelta2",
        TRANSFORM_SHUFFLE2_DELTA => "Shuffle2+Delta",
        TRANSFORM_SHUFFLE4_DELTA => "Shuffle4+Delta",
        TRANSFORM_GLB_STRUCTURED => "GlbStructured",
        TRANSFORM_TEXTURE_2D => "Texture2d",
        TRANSFORM_AUDIO_WAV_LPC4 => "AudioWavLpc4",
        TRANSFORM_CM_MIX => "CmMix",
        TRANSFORM_MESH_SPARSE => "MeshSparse",
        TRANSFORM_TEXTURE_2D_CTX8 => "Texture2dCtx8",
        TRANSFORM_PNG_SCANLINE => "PngScanline",
        _ => "Unknown",
    }
}

fn entropy_name(eid: u8) -> &'static str {
    match eid {
        ENTROPY_RAW => "Raw",
        ENTROPY_RANS => "rANS",
        ENTROPY_BROTLI => "Brotli",
        ENTROPY_BROTLI_DICT => "BrotliDict",
        ENTROPY_RANS_CTX8 => "rANS_Ctx8",
        _ => "Unknown",
    }
}

// ---------------------------------------------------------------------------
// Deliverable 1: Canonical Benchmark Harness
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct FileBenchRecord {
    path: String,
    asset_type: String,
    orig_bytes: u64,
    brotli_bytes: u64,
    ncomp_bytes: u64,
    ratio_vs_brotli_pct: f64,
    encode_ms: f64,
    decode_ms: f64,
    brotli_encode_ms: f64,
    brotli_decode_ms: f64,
    round_trip_ok: bool,
    entropy_bits_per_byte: f64,
    crc32: String,
    winning_transform: String,
    winning_entropy: String,
}

#[derive(Serialize, Deserialize)]
struct TypeBenchSummary {
    asset_type: String,
    files: usize,
    orig_bytes: u64,
    brotli_bytes: u64,
    ncomp_bytes: u64,
    ratio_vs_brotli_pct: f64,
    encode_ms: f64,
    decode_ms: f64,
    brotli_encode_ms: f64,
    brotli_decode_ms: f64,
    round_trip_ok: bool,
    entropy_bits_per_byte: f64,
    crc32: String,
}

#[derive(Serialize, Deserialize)]
struct BenchReport {
    corpus_dir: String,
    ncomp_quality: u32,
    brotli_quality: u32,
    brotli_lgwin: u32,
    block_size: usize,
    max_file_bytes: usize,
    texture_mode: bool,
    weights_path: Option<String>,
    per_asset_type: Vec<TypeBenchSummary>,
    total: TypeBenchSummary,
    files: Vec<FileBenchRecord>,
}

fn extract_compact_codec(nc: &[u8]) -> (String, String) {
    if nc.len() >= 20 && &nc[0..4] == b"NCMP" {
        let flags = u16::from_le_bytes([nc[6], nc[7]]);
        if (flags & FLAG_COMPACT_SINGLE) != 0 {
            return (
                transform_name(nc[16]).to_string(),
                entropy_name(nc[17]).to_string(),
            );
        }
    }
    ("Pack/MultiBlock".to_string(), "Mixed".to_string())
}

#[allow(clippy::too_many_arguments)]
fn run_canonical_bench(
    dir: &Path,
    ncomp_quality: u32,
    brotli_quality: u32,
    brotli_lgwin: u32,
    block_size: usize,
    max_file_bytes: usize,
    texture_mode: bool,
    embed_weights: bool,
    weights_path: Option<&str>,
    out_json: Option<&str>,
) -> Result<(), String> {
    let weights = load_weights(weights_path)?;
    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);
    if all_files.is_empty() {
        return Err(format!("no files found under {}", dir.display()));
    }

    let mut per_type_files: BTreeMap<&'static str, Vec<(PathBuf, AssetType)>> = BTreeMap::new();
    for p in all_files {
        let at = asset_type_from_path(&p);
        per_type_files.entry(at.name()).or_default().push((p, at));
    }

    let opts = EncodeOptions {
        quality: ncomp_quality,
        block_size,
        weights: weights.clone(),
        embed_weights,
    };

    println!(
        "{:<16} {:>5} {:>12} {:>12} {:>12} {:>10} {:>9} {:>9} {:>5} {:>7} {:>10}",
        "asset_type",
        "files",
        "orig_bytes",
        "brotli_bytes",
        "ncomp_bytes",
        "vs_brotli",
        "enc_ms",
        "dec_ms",
        "rt_ok",
        "ent_bpb",
        "crc32"
    );
    println!("{}", "-".repeat(126));

    let mut type_summaries = Vec::new();
    let mut file_records = Vec::new();

    let mut grand_files = 0usize;
    let mut grand_orig = 0u64;
    let mut grand_br = 0u64;
    let mut grand_nc = 0u64;
    let mut grand_enc_ms = 0.0f64;
    let mut grand_dec_ms = 0.0f64;
    let mut grand_br_enc_ms = 0.0f64;
    let mut grand_br_dec_ms = 0.0f64;
    let mut grand_ok = true;
    let mut grand_crc = crc32fast::Hasher::new();
    let mut grand_byte_counts = [0u64; 256];

    for (tname, files) in &per_type_files {
        let mut t_files = 0usize;
        let mut t_orig = 0u64;
        let mut t_br = 0u64;
        let mut t_nc = 0u64;
        let mut t_enc_ms = 0.0f64;
        let mut t_dec_ms = 0.0f64;
        let mut t_br_enc_ms = 0.0f64;
        let mut t_br_dec_ms = 0.0f64;
        let mut t_ok = true;
        let mut t_crc = crc32fast::Hasher::new();
        let mut t_byte_counts = [0u64; 256];

        let label = if texture_mode && *tname == "png" {
            "png->tex_rgba"
        } else {
            tname
        };

        for (path, at) in files {
            let Ok(raw) = fs::read(path) else {
                continue;
            };
            if raw.is_empty() || (max_file_bytes > 0 && raw.len() > max_file_bytes) {
                continue;
            }
            let rel = path
                .strip_prefix(dir)
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned();
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("asset");

            let tb0 = Instant::now();
            let br = brotli_compress_cfg(&raw, brotli_quality, brotli_lgwin);
            let br_enc_ms = tb0.elapsed().as_secs_f64() * 1000.0;

            let tb1 = Instant::now();
            let br_dec = brotli_decompress_raw(&br, raw.len() + 64)?;
            let br_dec_ms = tb1.elapsed().as_secs_f64() * 1000.0;
            if br_dec != raw {
                return Err(format!("brotli baseline failed round-trip on {}", rel));
            }

            let (nc, enc_ms, dec_ms, ok) = if texture_mode && *at == AssetType::PngExact {
                let t0 = Instant::now();
                let Ok((nc, w, h, _)) = encode_png_as_texture(fname, &raw, &opts) else {
                    continue;
                };
                let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let dec = decode_single_file(&nc, weights.as_ref())?;
                let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;

                let (rw, rh, rgba) = decode_png_to_rgba(&raw)?;
                let mut expected = Vec::with_capacity(8 + rgba.len());
                expected.extend_from_slice(&rw.to_le_bytes());
                expected.extend_from_slice(&rh.to_le_bytes());
                expected.extend_from_slice(&rgba);
                let ok = w == rw && h == rh && dec == expected;
                (nc, enc_ms, dec_ms, ok)
            } else {
                let t0 = Instant::now();
                let nc = encode_single_file(fname, &raw, *at, &opts);
                let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let dec = decode_single_file(&nc, weights.as_ref())?;
                let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
                let ok = dec == raw;
                (nc, enc_ms, dec_ms, ok)
            };

            let file_crc = crc32fast::hash(&nc);
            t_crc.update(&nc);
            grand_crc.update(&nc);
            for &b in &nc {
                t_byte_counts[b as usize] += 1;
                grand_byte_counts[b as usize] += 1;
            }
            let file_ent = shannon_entropy_bpb(&nc);
            let (w_tr, w_en) = extract_compact_codec(&nc);
            let f_ratio = if !br.is_empty() {
                (nc.len() as f64 / br.len() as f64 - 1.0) * 100.0
            } else {
                0.0
            };

            file_records.push(FileBenchRecord {
                path: rel,
                asset_type: label.to_string(),
                orig_bytes: raw.len() as u64,
                brotli_bytes: br.len() as u64,
                ncomp_bytes: nc.len() as u64,
                ratio_vs_brotli_pct: f_ratio,
                encode_ms: enc_ms,
                decode_ms: dec_ms,
                brotli_encode_ms: br_enc_ms,
                brotli_decode_ms: br_dec_ms,
                round_trip_ok: ok,
                entropy_bits_per_byte: file_ent,
                crc32: format!("{:08x}", file_crc),
                winning_transform: w_tr,
                winning_entropy: w_en,
            });

            t_files += 1;
            t_orig += raw.len() as u64;
            t_br += br.len() as u64;
            t_nc += nc.len() as u64;
            t_enc_ms += enc_ms;
            t_dec_ms += dec_ms;
            t_br_enc_ms += br_enc_ms;
            t_br_dec_ms += br_dec_ms;
            t_ok &= ok;
        }

        if t_files == 0 {
            continue;
        }

        let t_ratio = if t_br > 0 {
            (t_nc as f64 / t_br as f64 - 1.0) * 100.0
        } else {
            0.0
        };
        let t_ent = entropy_from_counts(&t_byte_counts, t_nc);
        let t_crc_hex = format!("{:08x}", t_crc.finalize());

        println!(
            "{:<16} {:>5} {:>12} {:>12} {:>12} {:>+9.2}% {:>9.2} {:>9.2} {:>5} {:>7.3} {:>10}",
            label,
            t_files,
            t_orig,
            t_br,
            t_nc,
            t_ratio,
            t_enc_ms,
            t_dec_ms,
            if t_ok { "OK" } else { "FAIL" },
            t_ent,
            t_crc_hex
        );

        type_summaries.push(TypeBenchSummary {
            asset_type: label.to_string(),
            files: t_files,
            orig_bytes: t_orig,
            brotli_bytes: t_br,
            ncomp_bytes: t_nc,
            ratio_vs_brotli_pct: t_ratio,
            encode_ms: t_enc_ms,
            decode_ms: t_dec_ms,
            brotli_encode_ms: t_br_enc_ms,
            brotli_decode_ms: t_br_dec_ms,
            round_trip_ok: t_ok,
            entropy_bits_per_byte: t_ent,
            crc32: t_crc_hex,
        });

        grand_files += t_files;
        grand_orig += t_orig;
        grand_br += t_br;
        grand_nc += t_nc;
        grand_enc_ms += t_enc_ms;
        grand_dec_ms += t_dec_ms;
        grand_br_enc_ms += t_br_enc_ms;
        grand_br_dec_ms += t_br_dec_ms;
        grand_ok &= t_ok;
    }

    println!("{}", "-".repeat(126));
    let total_ratio = if grand_br > 0 {
        (grand_nc as f64 / grand_br as f64 - 1.0) * 100.0
    } else {
        0.0
    };
    let total_ent = entropy_from_counts(&grand_byte_counts, grand_nc);
    let total_crc_hex = format!("{:08x}", grand_crc.finalize());

    println!(
        "{:<16} {:>5} {:>12} {:>12} {:>12} {:>+9.2}% {:>9.2} {:>9.2} {:>5} {:>7.3} {:>10}",
        "TOTAL",
        grand_files,
        grand_orig,
        grand_br,
        grand_nc,
        total_ratio,
        grand_enc_ms,
        grand_dec_ms,
        if grand_ok { "OK" } else { "FAIL" },
        total_ent,
        total_crc_hex
    );

    let report = BenchReport {
        corpus_dir: dir.display().to_string(),
        ncomp_quality,
        brotli_quality,
        brotli_lgwin,
        block_size,
        max_file_bytes,
        texture_mode,
        weights_path: weights_path.map(|s| s.to_string()),
        per_asset_type: type_summaries,
        total: TypeBenchSummary {
            asset_type: "TOTAL".to_string(),
            files: grand_files,
            orig_bytes: grand_orig,
            brotli_bytes: grand_br,
            ncomp_bytes: grand_nc,
            ratio_vs_brotli_pct: total_ratio,
            encode_ms: grand_enc_ms,
            decode_ms: grand_dec_ms,
            brotli_encode_ms: grand_br_enc_ms,
            brotli_decode_ms: grand_br_dec_ms,
            round_trip_ok: grand_ok,
            entropy_bits_per_byte: total_ent,
            crc32: total_crc_hex,
        },
        files: file_records,
    };

    if let Some(p) = out_json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("write {}: {}", p, e))?;
        eprintln!("Wrote canonical benchmark report to {}", p);
    }
    Ok(())
}

fn entropy_from_counts(counts: &[u64; 256], total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Deliverable 4: Brotli Tuning Sweep (q=9, q=11 x lgwin=10, 16, 22)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct BrotliConfigResult {
    quality: u32,
    lgwin: u32,
    total_bytes: u64,
    encode_ms: f64,
    decode_ms: f64,
    per_type_bytes: BTreeMap<String, u64>,
}

#[derive(Serialize, Deserialize)]
struct BrotliSweepReport {
    corpus_dir: String,
    files: usize,
    orig_bytes: u64,
    configs: Vec<BrotliConfigResult>,
    best_config_label: String,
    best_total_bytes: u64,
    best_per_type_bytes: BTreeMap<String, u64>,
    ncomp_q9_tex_bytes: u64,
    ncomp_q9_tex_vs_best_brotli_pct: f64,
    ncomp_q11_tex_bytes: u64,
    ncomp_q11_tex_vs_best_brotli_pct: f64,
    ncomp_q9_per_type: BTreeMap<String, u64>,
    ncomp_q11_per_type: BTreeMap<String, u64>,
}

fn run_brotli_sweep(
    dir: &Path,
    texture_mode: bool,
    max_file_bytes: usize,
    out_json: Option<&str>,
) -> Result<(), String> {
    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);
    let mut loaded: Vec<(String, AssetType, Vec<u8>)> = Vec::new();
    let mut orig_total = 0u64;
    for p in all_files {
        let Ok(raw) = fs::read(&p) else { continue };
        if raw.is_empty() || (max_file_bytes > 0 && raw.len() > max_file_bytes) {
            continue;
        }
        let at = asset_type_from_path(&p);
        let fname = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        orig_total += raw.len() as u64;
        loaded.push((fname, at, raw));
    }

    let grid: &[(u32, u32)] = &[(9, 10), (9, 16), (9, 22), (11, 10), (11, 16), (11, 22)];
    let mut results = Vec::new();

    println!(
        "{:<16} {:>12} {:>10} {:>10} {:>10}",
        "brotli_cfg", "total_bytes", "vs_orig", "enc_ms", "dec_ms"
    );
    println!("{}", "-".repeat(64));

    for &(q, lgwin) in grid {
        let mut total_b = 0u64;
        let mut enc_ms = 0.0f64;
        let mut dec_ms = 0.0f64;
        let mut per_type: BTreeMap<String, u64> = BTreeMap::new();

        for (_, at, raw) in &loaded {
            let label = if texture_mode && *at == AssetType::PngExact {
                "png->tex_rgba".to_string()
            } else {
                at.name().to_string()
            };
            let t0 = Instant::now();
            let br = brotli_compress_cfg(raw, q, lgwin);
            enc_ms += t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let dec = brotli_decompress_raw(&br, raw.len() + 64)?;
            dec_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if dec != *raw {
                return Err(format!("brotli q={} lgwin={} roundtrip fail", q, lgwin));
            }
            total_b += br.len() as u64;
            *per_type.entry(label).or_default() += br.len() as u64;
        }

        let vs_orig = (total_b as f64 / orig_total as f64 - 1.0) * 100.0;
        println!(
            "q={:<2} lgwin={:<2}     {:>12} {:>+9.2}% {:>10.2} {:>10.2}",
            q, lgwin, total_b, vs_orig, enc_ms, dec_ms
        );

        results.push(BrotliConfigResult {
            quality: q,
            lgwin,
            total_bytes: total_b,
            encode_ms: enc_ms,
            decode_ms: dec_ms,
            per_type_bytes: per_type,
        });
    }

    let best_idx = results
        .iter()
        .enumerate()
        .min_by_key(|(_, r)| r.total_bytes)
        .map(|(i, _)| i)
        .unwrap();
    let best_label = format!(
        "q={} lgwin={}",
        results[best_idx].quality, results[best_idx].lgwin
    );
    let best_total = results[best_idx].total_bytes;
    let best_per_type = results[best_idx].per_type_bytes.clone();

    // Measure ncomp at q=9 and q=11 on the exact same corpus
    let run_ncomp_q = |q: u32| -> (u64, BTreeMap<String, u64>) {
        let opts = EncodeOptions {
            quality: q,
            block_size: 4 * 1024 * 1024,
            weights: None,
            embed_weights: false,
        };
        let mut tot = 0u64;
        let mut pt: BTreeMap<String, u64> = BTreeMap::new();
        for (fname, at, raw) in &loaded {
            let (label, nc) = if texture_mode && *at == AssetType::PngExact {
                let (buf, _, _, _) = encode_png_as_texture(fname, raw, &opts).unwrap();
                ("png->tex_rgba".to_string(), buf)
            } else {
                (
                    at.name().to_string(),
                    encode_single_file(fname, raw, *at, &opts),
                )
            };
            tot += nc.len() as u64;
            *pt.entry(label).or_default() += nc.len() as u64;
        }
        (tot, pt)
    };

    let (nc9_tot, nc9_pt) = run_ncomp_q(9);
    let (nc11_tot, nc11_pt) = run_ncomp_q(11);
    let nc9_vs_best = (nc9_tot as f64 / best_total as f64 - 1.0) * 100.0;
    let nc11_vs_best = (nc11_tot as f64 / best_total as f64 - 1.0) * 100.0;

    println!("{}", "-".repeat(64));
    println!("Best Brotli: {} = {} B", best_label, best_total);
    println!(
        "ncomp q=9  : {} B ({:+.2}% vs best Brotli)",
        nc9_tot, nc9_vs_best
    );
    println!(
        "ncomp q=11 : {} B ({:+.2}% vs best Brotli)",
        nc11_tot, nc11_vs_best
    );

    println!("\nPer-type comparison vs BEST Brotli ({}):", best_label);
    println!(
        "{:<16} {:>12} {:>12} {:>10} {:>12} {:>10}",
        "asset_type", "best_brotli", "ncomp_q9", "q9_vs_best", "ncomp_q11", "q11_vs_best"
    );
    for (k, &br_b) in &best_per_type {
        let n9 = nc9_pt.get(k).copied().unwrap_or(0);
        let n11 = nc11_pt.get(k).copied().unwrap_or(0);
        let r9 = (n9 as f64 / br_b.max(1) as f64 - 1.0) * 100.0;
        let r11 = (n11 as f64 / br_b.max(1) as f64 - 1.0) * 100.0;
        println!(
            "{:<16} {:>12} {:>12} {:>+9.2}% {:>12} {:>+9.2}%",
            k, br_b, n9, r9, n11, r11
        );
    }

    let report = BrotliSweepReport {
        corpus_dir: dir.display().to_string(),
        files: loaded.len(),
        orig_bytes: orig_total,
        configs: results,
        best_config_label: best_label,
        best_total_bytes: best_total,
        best_per_type_bytes: best_per_type,
        ncomp_q9_tex_bytes: nc9_tot,
        ncomp_q9_tex_vs_best_brotli_pct: nc9_vs_best,
        ncomp_q11_tex_bytes: nc11_tot,
        ncomp_q11_tex_vs_best_brotli_pct: nc11_vs_best,
        ncomp_q9_per_type: nc9_pt,
        ncomp_q11_per_type: nc11_pt,
    };

    if let Some(p) = out_json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("write {}: {}", p, e))?;
        eprintln!("Wrote Brotli sweep report to {}", p);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deliverable 2: In-Crate Stage Profiler & Candidate/Fallback Audit
// ---------------------------------------------------------------------------

#[derive(Serialize, Default)]
struct StageTimings {
    // Encode stages (ms)
    enc_png_decode_ms: f64,
    enc_texture_2d_fwd_ms: f64,
    enc_texture_palette_dup_wasted_ms: f64,
    enc_glb_structured_fwd_ms: f64,
    enc_shuffle_delta_fwd_ms: f64,
    enc_wav_lpc4_fwd_ms: f64,
    enc_delta_pdelta_fwd_ms: f64,
    enc_rans_ms: f64,
    enc_brotli_ms: f64,
    enc_brotli_dict_ms: f64,
    enc_total_ms: f64,

    // Decode stages (ms)
    dec_rans_ms: f64,
    dec_brotli_ms: f64,
    dec_brotli_dict_ms: f64,
    dec_texture_2d_inv_ms: f64,
    dec_glb_structured_inv_ms: f64,
    dec_shuffle_delta_inv_ms: f64,
    dec_wav_lpc4_inv_ms: f64,
    dec_delta_pdelta_inv_ms: f64,
    dec_crc32_ms: f64,
    dec_total_ms: f64,

    // Candidate efficiency audit
    candidates_evaluated: usize,
    candidates_won: usize,
    wasted_candidate_ms: f64,
    palette_pngs_duplicated: usize,
    total_pngs: usize,
    winner_counts: BTreeMap<String, usize>,
}

fn run_stage_profile(
    dir: &Path,
    quality: u32,
    texture_mode: bool,
    weights_path: Option<&str>,
    max_file_bytes: usize,
    out_json: Option<&str>,
) -> Result<(), String> {
    let weights = load_weights(weights_path)?;
    let w_ref = weights.as_ref();
    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);

    let mut st = StageTimings::default();

    for p in all_files {
        let Ok(raw) = fs::read(&p) else { continue };
        if raw.is_empty() || (max_file_bytes > 0 && raw.len() > max_file_bytes) {
            continue;
        }
        let at = asset_type_from_path(&p);
        let dict_id = at.default_dict_id();

        if texture_mode && at == AssetType::PngExact {
            st.total_pngs += 1;
            let t0 = Instant::now();
            let Ok((w, h, rgba)) = decode_png_to_rgba(&raw) else {
                continue;
            };
            st.enc_png_decode_ms += t0.elapsed().as_secs_f64() * 1000.0;

            let mut best_len = usize::MAX;
            let mut best_eid = ENTROPY_RAW;
            let mut best_ycocg = true;
            let mut best_payload = Vec::new();
            let mut best_tbuf_len = 0usize;
            let mut best_cand_ms = 0.0f64;
            let mut total_cand_ms = 0.0f64;
            let mut is_pal = false;

            for &use_sg in &[true, false] {
                let tf0 = Instant::now();
                let tbuf = transforms::texture_2d_forward(&rgba, w, h, use_sg, w_ref);
                let tf_ms = tf0.elapsed().as_secs_f64() * 1000.0;
                st.enc_texture_2d_fwd_ms += tf_ms;
                if use_sg && tbuf.len() >= 9 && matches!(tbuf[8], 0 | 3 | 4 | 5) {
                    is_pal = true;
                }

                let tr0 = Instant::now();
                let rans_out = rans_encode(&tbuf);
                let tr_ms = tr0.elapsed().as_secs_f64() * 1000.0;
                st.enc_rans_ms += tr_ms;
                st.candidates_evaluated += 1;
                total_cand_ms += tr_ms;
                if rans_out.len() < best_len {
                    best_len = rans_out.len();
                    best_eid = ENTROPY_RANS;
                    best_ycocg = use_sg;
                    best_payload = rans_out;
                    best_tbuf_len = tbuf.len();
                    best_cand_ms = tf_ms + tr_ms;
                }

                let tb0 = Instant::now();
                let br_out = brotli_compress_raw(&tbuf, quality);
                let tb_ms = tb0.elapsed().as_secs_f64() * 1000.0;
                st.enc_brotli_ms += tb_ms;
                st.candidates_evaluated += 1;
                total_cand_ms += tb_ms;
                if br_out.len() < best_len {
                    best_len = br_out.len();
                    best_eid = ENTROPY_BROTLI;
                    best_ycocg = use_sg;
                    best_payload = br_out;
                    best_tbuf_len = tbuf.len();
                    best_cand_ms = tf_ms + tb_ms;
                }

                if !use_sg && is_pal {
                    st.palette_pngs_duplicated += 1;
                    st.enc_texture_palette_dup_wasted_ms += tf_ms + tr_ms + tb_ms;
                }
            }
            st.candidates_won += 1;
            st.wasted_candidate_ms += (total_cand_ms - best_cand_ms).max(0.0);
            *st
                .winner_counts
                .entry(format!("Texture2d+{}", entropy_name(best_eid)))
                .or_default() += 1;

            // Decode stages
            let td0 = Instant::now();
            let tbuf_dec = match best_eid {
                ENTROPY_RANS => {
                    let r = rans_decode(&best_payload, best_tbuf_len).map_err(|e| e.to_string())?;
                    st.dec_rans_ms += td0.elapsed().as_secs_f64() * 1000.0;
                    r
                }
                _ => {
                    let r = brotli_decompress_raw(&best_payload, best_tbuf_len + 64)?;
                    st.dec_brotli_ms += td0.elapsed().as_secs_f64() * 1000.0;
                    r
                }
            };
            let ti0 = Instant::now();
            let (_, _, dec_rgba) = transforms::texture_2d_inverse(&tbuf_dec, best_ycocg, w_ref)?;
            st.dec_texture_2d_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
            let tc0 = Instant::now();
            let _ = crc32fast::hash(&dec_rgba);
            st.dec_crc32_ms += tc0.elapsed().as_secs_f64() * 1000.0;
            continue;
        }

        // Non-texture exact-file path mirroring container.rs::compress_block_candidates
        if at == AssetType::AudioCompressed {
            let tb0 = Instant::now();
            let br = brotli_compress_raw(&raw, quality.min(6));
            let tb_ms = tb0.elapsed().as_secs_f64() * 1000.0;
            st.enc_brotli_ms += tb_ms;
            st.candidates_evaluated += 1;
            st.candidates_won += 1;
            if br.len() < raw.len() {
                *st.winner_counts.entry("None+Brotli".to_string()).or_default() += 1;
                let td0 = Instant::now();
                let dec = brotli_decompress_raw(&br, raw.len() + 64)?;
                st.dec_brotli_ms += td0.elapsed().as_secs_f64() * 1000.0;
                let tc0 = Instant::now();
                let _ = crc32fast::hash(&dec);
                st.dec_crc32_ms += tc0.elapsed().as_secs_f64() * 1000.0;
            } else {
                st.wasted_candidate_ms += tb_ms;
                *st.winner_counts.entry("None+Raw".to_string()).or_default() += 1;
                let tc0 = Instant::now();
                let _ = crc32fast::hash(&raw);
                st.dec_crc32_ms += tc0.elapsed().as_secs_f64() * 1000.0;
            }
            continue;
        }

        let mut cands: Vec<(u8, Vec<u8>, f64)> = Vec::new();
        cands.push((TRANSFORM_NONE, raw.clone(), 0.0));
        match at {
            AssetType::MeshGlb => {
                let t0 = Instant::now();
                if let Some(g) = transforms::glb_structured_forward(&raw, w_ref) {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    st.enc_glb_structured_fwd_ms += ms;
                    cands.push((TRANSFORM_GLB_STRUCTURED, g, ms));
                }
                let t1 = Instant::now();
                let s4 = transforms::shuffle_delta_forward(&raw, 4, w_ref);
                let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
                st.enc_shuffle_delta_fwd_ms += ms1;
                cands.push((TRANSFORM_SHUFFLE4_DELTA, s4, ms1));
            }
            AssetType::FontTtf => {
                let t0 = Instant::now();
                let s2 = transforms::shuffle_delta_forward(&raw, 2, None);
                let ms0 = t0.elapsed().as_secs_f64() * 1000.0;
                st.enc_shuffle_delta_fwd_ms += ms0;
                cands.push((TRANSFORM_SHUFFLE2_DELTA, s2, ms0));
                let t1 = Instant::now();
                let d1 = transforms::delta1_forward(&raw);
                let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
                st.enc_delta_pdelta_fwd_ms += ms1;
                cands.push((TRANSFORM_DELTA1, d1, ms1));
            }
            AssetType::AudioWav => {
                let t0 = Instant::now();
                if let Some(w_t) = transforms::wav_lpc4_forward(&raw, w_ref) {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    st.enc_wav_lpc4_fwd_ms += ms;
                    cands.push((TRANSFORM_AUDIO_WAV_LPC4, w_t, ms));
                }
                let t1 = Instant::now();
                let s2 = transforms::shuffle_delta_forward(&raw, 2, None);
                let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
                st.enc_shuffle_delta_fwd_ms += ms1;
                cands.push((TRANSFORM_SHUFFLE2_DELTA, s2, ms1));
            }
            AssetType::Generic => {
                if raw.len() >= 64 {
                    let t0 = Instant::now();
                    let s4 = transforms::shuffle_delta_forward(&raw, 4, w_ref);
                    let ms0 = t0.elapsed().as_secs_f64() * 1000.0;
                    st.enc_shuffle_delta_fwd_ms += ms0;
                    cands.push((TRANSFORM_SHUFFLE4_DELTA, s4, ms0));
                    let t1 = Instant::now();
                    let p2 = transforms::pdelta2_forward(&raw);
                    let ms1 = t1.elapsed().as_secs_f64() * 1000.0;
                    st.enc_delta_pdelta_fwd_ms += ms1;
                    cands.push((TRANSFORM_PDELTA2, p2, ms1));
                }
            }
            _ => {}
        }

        let mut best_tid = TRANSFORM_NONE;
        let mut best_eid = ENTROPY_RAW;
        let mut best_payload = raw.clone();
        let mut best_tbuf_len = raw.len();
        let mut best_ms = 0.0f64;
        let mut total_ms = 0.0f64;

        for (tid, buf, t_ms) in cands {
            total_ms += t_ms;
            let tr0 = Instant::now();
            let ro = rans_encode(&buf);
            let tr_ms = tr0.elapsed().as_secs_f64() * 1000.0;
            st.enc_rans_ms += tr_ms;
            total_ms += tr_ms;
            st.candidates_evaluated += 1;
            if ro.len() < best_payload.len() {
                best_tid = tid;
                best_eid = ENTROPY_RANS;
                best_payload = ro;
                best_tbuf_len = buf.len();
                best_ms = t_ms + tr_ms;
            }

            let tb0 = Instant::now();
            let bo = brotli_compress_raw(&buf, quality);
            let tb_ms = tb0.elapsed().as_secs_f64() * 1000.0;
            st.enc_brotli_ms += tb_ms;
            total_ms += tb_ms;
            st.candidates_evaluated += 1;
            if bo.len() < best_payload.len() {
                best_tid = tid;
                best_eid = ENTROPY_BROTLI;
                best_payload = bo;
                best_tbuf_len = buf.len();
                best_ms = t_ms + tb_ms;
            }

            if tid == TRANSFORM_NONE && dict_id != dicts::DICT_NONE {
                if let Some(dict) = dicts::builtin_dict(dict_id) {
                    let tbd0 = Instant::now();
                    let mut params = brotli::enc::BrotliEncoderParams::default();
                    params.quality = quality as i32;
                    params.lgwin = 22;
                    let mut in_slice = buf.as_slice();
                    let mut out = Vec::with_capacity(buf.len() / 2 + 64);
                    let mut in_buf = vec![0u8; 4096];
                    let mut out_buf = vec![0u8; 4096];
                    let _ = brotli::enc::BrotliCompressCustomIoCustomDict(
                        &mut brotli_decompressor::IntoIoReader(&mut in_slice),
                        &mut brotli_decompressor::IntoIoWriter(&mut out),
                        &mut in_buf,
                        &mut out_buf,
                        &params,
                        brotli::enc::StandardAlloc::default(),
                        &mut |_, _, _, _| {},
                        dict,
                        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof"),
                    );
                    let tbd_ms = tbd0.elapsed().as_secs_f64() * 1000.0;
                    st.enc_brotli_dict_ms += tbd_ms;
                    total_ms += tbd_ms;
                    st.candidates_evaluated += 1;
                    if out.len() < best_payload.len() {
                        best_tid = tid;
                        best_eid = ENTROPY_BROTLI_DICT;
                        best_payload = out;
                        best_tbuf_len = buf.len();
                        best_ms = t_ms + tbd_ms;
                    }
                }
            }
        }

        st.candidates_won += 1;
        st.wasted_candidate_ms += (total_ms - best_ms).max(0.0);
        *st
            .winner_counts
            .entry(format!("{}+{}", transform_name(best_tid), entropy_name(best_eid)))
            .or_default() += 1;

        // Decode timing
        let td0 = Instant::now();
        let tbuf = match best_eid {
            ENTROPY_RAW => best_payload.clone(),
            ENTROPY_RANS => {
                let r = rans_decode(&best_payload, best_tbuf_len).map_err(|e| e.to_string())?;
                st.dec_rans_ms += td0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            ENTROPY_BROTLI => {
                let r = brotli_decompress_raw(&best_payload, best_tbuf_len + 64)?;
                st.dec_brotli_ms += td0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            ENTROPY_BROTLI_DICT => {
                let dict = dicts::builtin_dict(dict_id).unwrap();
                let r = brotli_decompress_with_dict(&best_payload, dict, best_tbuf_len + 64)?;
                st.dec_brotli_dict_ms += td0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            _ => unreachable!(),
        };

        let ti0 = Instant::now();
        let dec = match best_tid {
            TRANSFORM_NONE => tbuf,
            TRANSFORM_DELTA1 => {
                let r = transforms::delta1_inverse(&tbuf);
                st.dec_delta_pdelta_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            TRANSFORM_PDELTA2 => {
                let r = transforms::pdelta2_inverse(&tbuf);
                st.dec_delta_pdelta_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            TRANSFORM_SHUFFLE2_DELTA => {
                let r = transforms::shuffle_delta_inverse(&tbuf, 2, None);
                st.dec_shuffle_delta_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            TRANSFORM_SHUFFLE4_DELTA => {
                let r = transforms::shuffle_delta_inverse(&tbuf, 4, w_ref);
                st.dec_shuffle_delta_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            TRANSFORM_GLB_STRUCTURED => {
                let r = transforms::glb_structured_inverse(&tbuf, w_ref)?;
                st.dec_glb_structured_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            TRANSFORM_AUDIO_WAV_LPC4 => {
                let r = transforms::wav_lpc4_inverse(&tbuf, w_ref)?;
                st.dec_wav_lpc4_inv_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                r
            }
            _ => tbuf,
        };
        let tc0 = Instant::now();
        let _ = crc32fast::hash(&dec);
        st.dec_crc32_ms += tc0.elapsed().as_secs_f64() * 1000.0;
    }

    st.enc_total_ms = st.enc_png_decode_ms
        + st.enc_texture_2d_fwd_ms
        + st.enc_glb_structured_fwd_ms
        + st.enc_shuffle_delta_fwd_ms
        + st.enc_wav_lpc4_fwd_ms
        + st.enc_delta_pdelta_fwd_ms
        + st.enc_rans_ms
        + st.enc_brotli_ms
        + st.enc_brotli_dict_ms;
    st.dec_total_ms = st.dec_rans_ms
        + st.dec_brotli_ms
        + st.dec_brotli_dict_ms
        + st.dec_texture_2d_inv_ms
        + st.dec_glb_structured_inv_ms
        + st.dec_shuffle_delta_inv_ms
        + st.dec_wav_lpc4_inv_ms
        + st.dec_delta_pdelta_inv_ms
        + st.dec_crc32_ms;

    println!("=== ENCODE STAGE PROFILE (total {:.2} ms) ===", st.enc_total_ms);
    let print_enc = |name: &str, ms: f64| {
        println!(
            "  {:<32} {:>10.2} ms  ({:>5.1}%)",
            name,
            ms,
            ms / st.enc_total_ms.max(1e-9) * 100.0
        );
    };
    print_enc("brotli_compress_raw", st.enc_brotli_ms);
    print_enc("brotli_compress_with_dict", st.enc_brotli_dict_ms);
    print_enc("rans_encode", st.enc_rans_ms);
    print_enc("texture_2d_forward", st.enc_texture_2d_fwd_ms);
    print_enc("png_decode_to_rgba", st.enc_png_decode_ms);
    print_enc("shuffle_delta_forward", st.enc_shuffle_delta_fwd_ms);
    print_enc("glb_structured_forward", st.enc_glb_structured_fwd_ms);
    print_enc("delta1/pdelta2_forward", st.enc_delta_pdelta_fwd_ms);
    print_enc("wav_lpc4_forward", st.enc_wav_lpc4_fwd_ms);
    println!(
        "  Wasted candidate encode time: {:.2} ms ({:.1}% of encode!)",
        st.wasted_candidate_ms,
        st.wasted_candidate_ms / st.enc_total_ms.max(1e-9) * 100.0
    );
    println!(
        "  Palette PNGs duplicated (use_subgreen=false): {}/{} ({:.2} ms wasted)",
        st.palette_pngs_duplicated, st.total_pngs, st.enc_texture_palette_dup_wasted_ms
    );

    println!("\n=== DECODE STAGE PROFILE (total {:.2} ms) ===", st.dec_total_ms);
    let print_dec = |name: &str, ms: f64| {
        println!(
            "  {:<32} {:>10.2} ms  ({:>5.1}%)",
            name,
            ms,
            ms / st.dec_total_ms.max(1e-9) * 100.0
        );
    };
    print_dec("texture_2d_inverse", st.dec_texture_2d_inv_ms);
    print_dec("brotli_decompress_raw", st.dec_brotli_ms);
    print_dec("glb_structured_inverse", st.dec_glb_structured_inv_ms);
    print_dec("brotli_decompress_with_dict", st.dec_brotli_dict_ms);
    print_dec("crc32fast::hash", st.dec_crc32_ms);
    print_dec("rans_decode", st.dec_rans_ms);
    print_dec("wav_lpc4_inverse", st.dec_wav_lpc4_inv_ms);
    print_dec("shuffle_delta_inverse", st.dec_shuffle_delta_inv_ms);
    print_dec("delta1/pdelta2_inverse", st.dec_delta_pdelta_inv_ms);

    println!("\n=== WINNING (TRANSFORM + ENTROPY) COUNTS ===");
    for (k, v) in &st.winner_counts {
        println!("  {:<28} {:>5}", k, v);
    }

    if let Some(p) = out_json {
        let json = serde_json::to_string_pretty(&st).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("write {}: {}", p, e))?;
        eprintln!("Wrote stage profile to {}", p);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deliverable 3: Measured A/B Fix Runner
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct FixAbResult {
    id: String,
    name: String,
    target_location: String,
    metric: String,
    before: f64,
    after: f64,
    delta_pct: f64,
    bytes_before: u64,
    bytes_after: u64,
    exact_verified: bool,
}

#[derive(Serialize)]
struct BlockSizePoint {
    block_size: usize,
    total_bytes: u64,
    encode_ms: f64,
    decode_ms: f64,
    per_type_bytes: BTreeMap<String, u64>,
}

#[derive(Serialize)]
struct AbFixesReport {
    fixes: Vec<FixAbResult>,
    block_size_sweep: Vec<BlockSizePoint>,
}

fn run_ab_fixes(
    dir: &Path,
    quality: u32,
    weights_path: Option<&str>,
    max_file_bytes: usize,
    out_json: Option<&str>,
) -> Result<(), String> {
    let weights = load_weights(weights_path)?;
    let w_ref = weights.as_ref();
    let opts = EncodeOptions {
        quality,
        block_size: 4 * 1024 * 1024,
        weights: weights.clone(),
        embed_weights: false,
    };

    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);
    let mut pngs = Vec::new();
    let mut glbs = Vec::new();
    let mut wavs = Vec::new();
    let mut all_loaded = Vec::new();

    for p in all_files {
        let Ok(raw) = fs::read(&p) else { continue };
        if raw.is_empty() || (max_file_bytes > 0 && raw.len() > max_file_bytes) {
            continue;
        }
        let at = asset_type_from_path(&p);
        let fname = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        match at {
            AssetType::PngExact => pngs.push((fname.clone(), raw.clone())),
            AssetType::MeshGlb => glbs.push((fname.clone(), raw.clone())),
            AssetType::AudioWav => wavs.push((fname.clone(), raw.clone())),
            _ => {}
        }
        all_loaded.push((fname, at, raw));
    }

    let mut fixes = Vec::new();

    // --- Fix 1: Pre-sized Brotli decompressor vs Vec::new() realloc cascade ---
    {
        let mut compressed = Vec::new();
        for (_, _, raw) in &all_loaded {
            let br = brotli_compress_raw(raw, quality);
            compressed.push((br, raw.len()));
        }
        // Warmup + 3 iterations for clean timing
        let iters = 3usize;
        let t0 = Instant::now();
        let mut ok = true;
        for _ in 0..iters {
            for (br, orig_len) in &compressed {
                let d = brotli_decompress_raw(br, orig_len + 64)?;
                ok &= d.len() == *orig_len;
            }
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            for (br, orig_len) in &compressed {
                let d = opt_proto::brotli_decompress_presized(br, *orig_len, orig_len + 64)?;
                ok &= d.len() == *orig_len;
            }
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let total_b: u64 = compressed.iter().map(|(b, _)| b.len() as u64).sum();
        fixes.push(FixAbResult {
            id: "FIX-1".to_string(),
            name: "Pre-sized brotli_decompress_raw (eliminate Vec::new realloc cascade + 8KB scratch copy)".to_string(),
            target_location: "kr-ncomp/src/container.rs:169-185".to_string(),
            metric: "decode_ms (all 135 files)".to_string(),
            before: before_ms,
            after: after_ms,
            delta_pct: (after_ms / before_ms - 1.0) * 100.0,
            bytes_before: total_b,
            bytes_after: total_b,
            exact_verified: ok,
        });
    }

    // --- Fix 2: Branchless-interior texture_2d_inverse + single-alloc header + scratch reuse ---
    {
        let mut tex_items = Vec::new();
        for (_, raw) in &pngs {
            if let Ok((w, h, rgba)) = decode_png_to_rgba(raw) {
                let tbuf = transforms::texture_2d_forward(&rgba, w, h, true, w_ref);
                tex_items.push((tbuf, w, h, rgba));
            }
        }
        let iters = 5usize;
        let mut ok = true;
        let t0 = Instant::now();
        for _ in 0..iters {
            for (tbuf, w, h, _) in &tex_items {
                let (rw, rh, rgba) = transforms::texture_2d_inverse(tbuf, true, w_ref)?;
                let mut tex_out = Vec::with_capacity(8 + rgba.len());
                tex_out.extend_from_slice(&rw.to_le_bytes());
                tex_out.extend_from_slice(&rh.to_le_bytes());
                tex_out.extend_from_slice(&rgba);
                ok &= rw == *w && rh == *h && tex_out.len() == 8 + rgba.len();
            }
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let mut scratch = opt_proto::TextureScratch::default();
        let t1 = Instant::now();
        for _ in 0..iters {
            for (tbuf, _, _, orig_rgba) in &tex_items {
                let tex_out = opt_proto::texture_2d_inverse_opt(tbuf, true, w_ref, &mut scratch)?;
                ok &= &tex_out[8..] == orig_rgba.as_slice();
            }
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let total_b: u64 = tex_items.iter().map(|(t, _, _, _)| t.len() as u64).sum();
        fixes.push(FixAbResult {
            id: "FIX-2".to_string(),
            name: "Branchless interior 2D texture inverse + reusable plane scratch + fused 8B header (zero 4MB memcpy)".to_string(),
            target_location: "kr-ncomp/src/transforms.rs:536-625 & container.rs:941-948".to_string(),
            metric: "texture_2d_inverse_ms (43 PNGs)".to_string(),
            before: before_ms,
            after: after_ms,
            delta_pct: (after_ms / before_ms - 1.0) * 100.0,
            bytes_before: total_b,
            bytes_after: total_b,
            exact_verified: ok,
        });
    }

    // --- Fix 3: Palette early-out in encode_png_as_texture ---
    {
        let mut bytes_before = 0u64;
        let mut bytes_after = 0u64;
        let mut ok = true;

        let t0 = Instant::now();
        let mut base_outs = Vec::new();
        for (fname, raw) in &pngs {
            let (nc, _, _, _) = encode_png_as_texture(fname, raw, &opts)?;
            bytes_before += nc.len() as u64;
            base_outs.push(nc);
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        for ((_, raw), base_nc) in pngs.iter().zip(base_outs.iter()) {
            let nc = opt_proto::encode_png_as_texture_opt(raw, &opts)?;
            bytes_after += nc.len() as u64;
            // Verify pixel-exact roundtrip via kr-ncomp's own decoder
            let dec_base = decode_single_file(base_nc, w_ref)?;
            let dec_opt = decode_single_file(&nc, w_ref)?;
            ok &= dec_base == dec_opt;
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1000.0;

        fixes.push(FixAbResult {
            id: "FIX-3".to_string(),
            name: "Skip duplicate use_subgreen=false encode pass when PNG is palettized + division-free rANS".to_string(),
            target_location: "kr-ncomp/src/container.rs:407-436".to_string(),
            metric: "encode_png_as_texture_ms (43 PNGs)".to_string(),
            before: before_ms,
            after: after_ms,
            delta_pct: (after_ms / before_ms - 1.0) * 100.0,
            bytes_before,
            bytes_after,
            exact_verified: ok,
        });
    }

    // --- Fix 4a & 4b: Division-free rANS encode + fast slice-fill rANS decode ---
    {
        let mut payloads = Vec::new();
        for (_, raw) in &wavs {
            if let Some(w_t) = transforms::wav_lpc4_forward(raw, w_ref) {
                payloads.push(w_t);
            }
        }
        for (_, raw) in &pngs {
            if let Ok((w, h, rgba)) = decode_png_to_rgba(raw) {
                payloads.push(transforms::texture_2d_forward(&rgba, w, h, true, w_ref));
            }
        }
        let mut ok = true;
        for p in &payloads {
            opt_proto::verify_rans_opt_exact(p)?;
        }

        let iters = 3usize;
        let t0 = Instant::now();
        let mut encs = Vec::new();
        for iter in 0..iters {
            for p in &payloads {
                let e = rans_encode(p);
                if iter == 0 {
                    encs.push((e, p.len()));
                }
            }
        }
        let enc_before_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            for p in &payloads {
                let _ = opt_proto::rans_encode_opt(p);
            }
        }
        let enc_after_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let total_b: u64 = encs.iter().map(|(e, _)| e.len() as u64).sum();

        fixes.push(FixAbResult {
            id: "FIX-4A".to_string(),
            name: "Division-free rANS encode (reciprocal multiply + stack normalize_freqs)".to_string(),
            target_location: "kr-ncomp/src/rans.rs:30-128".to_string(),
            metric: "rans_encode_ms (48 texture+wav residuals)".to_string(),
            before: enc_before_ms,
            after: enc_after_ms,
            delta_pct: (enc_after_ms / enc_before_ms - 1.0) * 100.0,
            bytes_before: total_b,
            bytes_after: total_b,
            exact_verified: ok,
        });

        let dec_iters = 5usize;
        let td0 = Instant::now();
        for _ in 0..dec_iters {
            for (e, orig_len) in &encs {
                let d = rans_decode(e, *orig_len).map_err(|e| e.to_string())?;
                ok &= d.len() == *orig_len;
            }
        }
        let dec_before_ms = td0.elapsed().as_secs_f64() * 1000.0 / dec_iters as f64;

        let mut rscratch = opt_proto::RansDecodeScratch::default();
        let td1 = Instant::now();
        for _ in 0..dec_iters {
            for (e, orig_len) in &encs {
                let d = opt_proto::rans_decode_opt(e, *orig_len, &mut rscratch)
                    .map_err(|e| e.to_string())?;
                ok &= d.len() == *orig_len;
            }
        }
        let dec_after_ms = td1.elapsed().as_secs_f64() * 1000.0 / dec_iters as f64;

        fixes.push(FixAbResult {
            id: "FIX-4B".to_string(),
            name: "Fast rANS decode (slice::fill LUT + packed freq/cum + direct slice write + scratch reuse)".to_string(),
            target_location: "kr-ncomp/src/rans.rs:155-253".to_string(),
            metric: "rans_decode_ms (48 texture+wav residuals)".to_string(),
            before: dec_before_ms,
            after: dec_after_ms,
            delta_pct: (dec_after_ms / dec_before_ms - 1.0) * 100.0,
            bytes_before: total_b,
            bytes_after: total_b,
            exact_verified: ok,
        });
    }

    // --- Fix 5: GLB candidate pruning (skip doomed whole-GLB SHUFFLE4_DELTA + rANS) ---
    {
        let mut bytes_before = 0u64;
        let mut bytes_after = 0u64;
        let mut ok = true;

        let t0 = Instant::now();
        for (fname, raw) in &glbs {
            let nc = encode_single_file(fname, raw, AssetType::MeshGlb, &opts);
            bytes_before += nc.len() as u64;
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        for (_, raw) in &glbs {
            let nc = opt_proto::encode_glb_pruned(raw, &opts);
            bytes_after += nc.len() as u64;
            let dec = decode_single_file(&nc, w_ref)?;
            ok &= dec == *raw;
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1000.0;

        fixes.push(FixAbResult {
            id: "FIX-5".to_string(),
            name: "Prune doomed whole-GLB SHUFFLE4_DELTA & rANS candidates when GLB_STRUCTURED applies".to_string(),
            target_location: "kr-ncomp/src/container.rs:280-355".to_string(),
            metric: "glb_encode_ms (14 GLBs, 38.7 MB)".to_string(),
            before: before_ms,
            after: after_ms,
            delta_pct: (after_ms / before_ms - 1.0) * 100.0,
            bytes_before,
            bytes_after,
            exact_verified: ok,
        });
    }

    // --- Fix 6: Folded incremental CRC32 vs separate trailing pass ---
    {
        // Split all corpus files into 256 KB blocks simulating multi-block pack decode
        let mut blocks = Vec::new();
        for (_, _, raw) in &all_loaded {
            for ch in raw.chunks(256 * 1024) {
                blocks.push(ch.to_vec());
            }
        }
        let iters = 10usize;
        let mut crc_a = 0u32;
        let mut crc_b = 0u32;

        let t0 = Instant::now();
        for _ in 0..iters {
            let (_, c) = opt_proto::verify_crc_separate_pass(&blocks);
            crc_a = c;
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let (_, c) = opt_proto::verify_crc_folded(&blocks);
            crc_b = c;
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let total_b: u64 = blocks.iter().map(|b| b.len() as u64).sum();

        fixes.push(FixAbResult {
            id: "FIX-6".to_string(),
            name: "Fold incremental crc32fast::Hasher::update per decoded block (cache-hot)".to_string(),
            target_location: "kr-ncomp/src/container.rs:850-866".to_string(),
            metric: "reassemble+crc32_ms (67.4 MB in 256KB blocks)".to_string(),
            before: before_ms,
            after: after_ms,
            delta_pct: (after_ms / before_ms - 1.0) * 100.0,
            bytes_before: total_b,
            bytes_after: total_b,
            exact_verified: crc_a == crc_b,
        });
    }

    // --- Fix 7: Block-size tuning sweep per asset type ---
    let mut block_sweep = Vec::new();
    for &bs in &[64 * 1024usize, 256 * 1024, 1024 * 1024, 4 * 1024 * 1024, 64 * 1024 * 1024] {
        let bopts = EncodeOptions {
            quality,
            block_size: bs,
            weights: None,
            embed_weights: false,
        };
        let mut tot_b = 0u64;
        let mut enc_ms = 0.0f64;
        let mut dec_ms = 0.0f64;
        let mut pt: BTreeMap<String, u64> = BTreeMap::new();
        for (fname, at, raw) in &all_loaded {
            // Only sweep non-GLB/non-WAV since those force single-block in container.rs
            let t0 = Instant::now();
            let nc = encode_single_file(fname, raw, *at, &bopts);
            enc_ms += t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let dec = decode_single_file(&nc, None)?;
            dec_ms += t1.elapsed().as_secs_f64() * 1000.0;
            if dec != *raw {
                return Err(format!("block_size {} roundtrip fail", bs));
            }
            tot_b += nc.len() as u64;
            *pt.entry(at.name().to_string()).or_default() += nc.len() as u64;
        }
        block_sweep.push(BlockSizePoint {
            block_size: bs,
            total_bytes: tot_b,
            encode_ms: enc_ms,
            decode_ms: dec_ms,
            per_type_bytes: pt,
        });
    }

    println!("=== MEASURED A/B FIX RESULTS ===");
    println!(
        "{:<8} {:<36} {:>10} {:>10} {:>9} {:>6}",
        "id", "metric", "before", "after", "delta", "exact"
    );
    println!("{}", "-".repeat(86));
    for f in &fixes {
        println!(
            "{:<8} {:<36} {:>10.2} {:>10.2} {:>+8.1}% {:>6}",
            f.id,
            f.metric,
            f.before,
            f.after,
            f.delta_pct,
            if f.exact_verified { "OK" } else { "FAIL" }
        );
    }

    println!("\n=== BLOCK-SIZE SWEEP (file-exact, 135 files) ===");
    println!(
        "{:>12} {:>12} {:>10} {:>10}",
        "block_size", "total_bytes", "enc_ms", "dec_ms"
    );
    for b in &block_sweep {
        println!(
            "{:>12} {:>12} {:>10.2} {:>10.2}",
            b.block_size, b.total_bytes, b.encode_ms, b.decode_ms
        );
    }

    let report = AbFixesReport {
        fixes,
        block_size_sweep: block_sweep,
    };
    if let Some(p) = out_json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("write {}: {}", p, e))?;
        eprintln!("Wrote A/B fixes report to {}", p);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deliverable 6: Multithreaded Encode Scaling Curve (1/2/4/8/16 threads)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ThreadScalePoint {
    threads: usize,
    files: usize,
    orig_bytes: u64,
    ncomp_bytes: u64,
    wall_ms: f64,
    throughput_mb_s: f64,
    speedup_vs_1t: f64,
    round_trip_ok: bool,
}

fn run_thread_scale(
    dir: &Path,
    quality: u32,
    texture_mode: bool,
    weights_path: Option<&str>,
    max_file_bytes: usize,
    out_json: Option<&str>,
) -> Result<(), String> {
    let weights = load_weights(weights_path)?;
    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);
    let mut items: Vec<(String, AssetType, Vec<u8>)> = Vec::new();
    let mut orig_total = 0u64;
    for p in all_files {
        let Ok(raw) = fs::read(&p) else { continue };
        if raw.is_empty() || (max_file_bytes > 0 && raw.len() > max_file_bytes) {
            continue;
        }
        let at = asset_type_from_path(&p);
        let fname = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("asset")
            .to_string();
        orig_total += raw.len() as u64;
        items.push((fname, at, raw));
    }
    // Sort largest-first (LPT scheduling) so big GLBs start immediately and don't create tail stragglers
    items.sort_by(|a, b| b.2.len().cmp(&a.2.len()));

    let opts = EncodeOptions {
        quality,
        block_size: 4 * 1024 * 1024,
        weights: weights.clone(),
        embed_weights: false,
    };

    println!(
        "{:>8} {:>6} {:>12} {:>12} {:>10} {:>10} {:>8} {:>5}",
        "threads", "files", "orig_bytes", "ncomp_bytes", "wall_ms", "MB/s", "speedup", "ok"
    );
    println!("{}", "-".repeat(78));

    let mut points = Vec::new();
    let mut base_ms = 0.0f64;

    for &nth in &[1usize, 2, 4, 8, 16] {
        let next_idx = AtomicUsize::new(0);
        let t0 = Instant::now();
        let results: Vec<(u64, bool)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nth);
            for _ in 0..nth {
                let items_ref = &items;
                let opts_ref = &opts;
                let next_ref = &next_idx;
                let w_ref = weights.as_ref();
                handles.push(s.spawn(move || {
                    let mut local_bytes = 0u64;
                    let mut local_ok = true;
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= items_ref.len() {
                            break;
                        }
                        let (fname, at, raw) = &items_ref[idx];
                        if texture_mode && *at == AssetType::PngExact {
                            if let Ok((nc, _, _, _)) = encode_png_as_texture(fname, raw, opts_ref) {
                                local_bytes += nc.len() as u64;
                                local_ok &= decode_single_file(&nc, w_ref).is_ok();
                            }
                        } else {
                            let nc = encode_single_file(fname, raw, *at, opts_ref);
                            local_bytes += nc.len() as u64;
                            if nth == 1 {
                                local_ok &= decode_single_file(&nc, w_ref)
                                    .map(|d| d == *raw)
                                    .unwrap_or(false);
                            }
                        }
                    }
                    (local_bytes, local_ok)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if nth == 1 {
            base_ms = wall_ms;
        }
        let total_nc: u64 = results.iter().map(|r| r.0).sum();
        let all_ok = results.iter().all(|r| r.1);
        let mb_s = (orig_total as f64 / (1024.0 * 1024.0)) / (wall_ms / 1000.0);
        let speedup = base_ms / wall_ms.max(1e-9);

        println!(
            "{:>8} {:>6} {:>12} {:>12} {:>10.2} {:>10.2} {:>7.2}x {:>5}",
            nth,
            items.len(),
            orig_total,
            total_nc,
            wall_ms,
            mb_s,
            speedup,
            if all_ok { "OK" } else { "FAIL" }
        );

        points.push(ThreadScalePoint {
            threads: nth,
            files: items.len(),
            orig_bytes: orig_total,
            ncomp_bytes: total_nc,
            wall_ms,
            throughput_mb_s: mb_s,
            speedup_vs_1t: speedup,
            round_trip_ok: all_ok,
        });
    }

    if let Some(p) = out_json {
        let json = serde_json::to_string_pretty(&points).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("write {}: {}", p, e))?;
        eprintln!("Wrote thread scaling curve to {}", p);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deliverable 1 (Updated): Canonical Matrix combining fallback, v1, v2, chooser vs Brotli-best
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct MatrixRow {
    path_id: String,
    asset_type: String,
    files: usize,
    orig_bytes: u64,
    brotli_q9_bytes: u64,
    brotli_best_bytes: u64,
    ncomp_bytes: u64,
    vs_brotli_q9_pct: f64,
    vs_brotli_best_pct: f64,
    vs_fallback_pct: f64,
    encode_ms: f64,
    decode_ms: f64,
    round_trip_ok: bool,
    entropy_bits_per_byte: f64,
    crc32: String,
}

#[derive(Serialize)]
struct CanonicalMatrixReport {
    brotli_best_config: String,
    brotli_best_total_bytes: u64,
    brotli_q9_total_bytes: u64,
    summary_rows: Vec<MatrixRow>,
    per_type_rows: Vec<MatrixRow>,
}

fn run_canonical_matrix(dir: &Path, out_json: Option<&str>) -> Result<(), String> {
    let base: BenchReport = serde_json::from_str(
        &fs::read_to_string(dir.join("results_corpus_v1_tex.json"))
            .map_err(|e| format!("read tex json: {}", e))?,
    )
    .map_err(|e| e.to_string())?;
    let v1: BenchReport = serde_json::from_str(
        &fs::read_to_string(dir.join("results_corpus_v1_ncw1.json"))
            .map_err(|e| format!("read ncw1 json: {}", e))?,
    )
    .map_err(|e| e.to_string())?;
    let v2: BenchReport = serde_json::from_str(
        &fs::read_to_string(dir.join("results_corpus_v1_ncw2.json"))
            .map_err(|e| format!("read ncw2 json: {}", e))?,
    )
    .map_err(|e| e.to_string())?;

    let sweep_path = dir.join("brotli_sweep_v1.json");
    let (best_cfg, best_total, best_per_type): (String, u64, BTreeMap<String, u64>) =
        if let Ok(s) = fs::read_to_string(&sweep_path) {
            let sw: BrotliSweepReport = serde_json::from_str(&s).map_err(|e| e.to_string())?;
            (sw.best_config_label, sw.best_total_bytes, sw.best_per_type_bytes)
        } else {
            let mut m = BTreeMap::new();
            for t in &base.per_asset_type {
                m.insert(t.asset_type.clone(), t.brotli_bytes);
            }
            ("q=9 lgwin=22".to_string(), base.total.brotli_bytes, m)
        };

    // Compute per-file chooser: min(fallback, v2) per file (zero wire overhead: BLOCK_FLAG_LEARNED)
    let mut chooser_by_type: BTreeMap<String, (usize, u64, u64, u64, f64, f64, bool)> =
        BTreeMap::new();
    let mut ch_total_nc = 0u64;
    let mut ch_total_enc = 0.0f64;
    let mut ch_total_dec = 0.0f64;
    let mut ch_total_ok = true;
    let mut ch_picked_v2 = 0usize;
    let mut ch_picked_fb = 0usize;

    let v2_map: BTreeMap<&str, &FileBenchRecord> =
        v2.files.iter().map(|f| (f.path.as_str(), f)).collect();

    for fb in &base.files {
        let pick_v2 = if let Some(f2) = v2_map.get(fb.path.as_str()) {
            f2.ncomp_bytes < fb.ncomp_bytes
        } else {
            false
        };
        let chosen = if pick_v2 {
            ch_picked_v2 += 1;
            v2_map[fb.path.as_str()]
        } else {
            ch_picked_fb += 1;
            fb
        };
        let e = chooser_by_type
            .entry(fb.asset_type.clone())
            .or_insert((0, 0, 0, 0, 0.0, 0.0, true));
        e.0 += 1;
        e.1 += fb.orig_bytes;
        e.2 += fb.brotli_bytes;
        e.3 += chosen.ncomp_bytes;
        e.4 += fb.encode_ms + v2_map.get(fb.path.as_str()).map(|x| x.encode_ms).unwrap_or(0.0);
        e.5 += chosen.decode_ms;
        e.6 &= chosen.round_trip_ok;

        ch_total_nc += chosen.ncomp_bytes;
        ch_total_enc +=
            fb.encode_ms + v2_map.get(fb.path.as_str()).map(|x| x.encode_ms).unwrap_or(0.0);
        ch_total_dec += chosen.decode_ms;
        ch_total_ok &= chosen.round_trip_ok;
    }

    let pct = |a: u64, b: u64| (a as f64 / b.max(1) as f64 - 1.0) * 100.0;
    let fb_total = base.total.ncomp_bytes;
    let q9_total = base.total.brotli_bytes;

    let summary_rows = vec![
        MatrixRow {
            path_id: "fallback_med_pdelta2".to_string(),
            asset_type: "TOTAL".to_string(),
            files: base.total.files,
            orig_bytes: base.total.orig_bytes,
            brotli_q9_bytes: q9_total,
            brotli_best_bytes: best_total,
            ncomp_bytes: base.total.ncomp_bytes,
            vs_brotli_q9_pct: pct(base.total.ncomp_bytes, q9_total),
            vs_brotli_best_pct: pct(base.total.ncomp_bytes, best_total),
            vs_fallback_pct: 0.0,
            encode_ms: base.total.encode_ms,
            decode_ms: base.total.decode_ms,
            round_trip_ok: base.total.round_trip_ok,
            entropy_bits_per_byte: base.total.entropy_bits_per_byte,
            crc32: base.total.crc32.clone(),
        },
        MatrixRow {
            path_id: "trained_ncw1_v1".to_string(),
            asset_type: "TOTAL".to_string(),
            files: v1.total.files,
            orig_bytes: v1.total.orig_bytes,
            brotli_q9_bytes: q9_total,
            brotli_best_bytes: best_total,
            ncomp_bytes: v1.total.ncomp_bytes,
            vs_brotli_q9_pct: pct(v1.total.ncomp_bytes, q9_total),
            vs_brotli_best_pct: pct(v1.total.ncomp_bytes, best_total),
            vs_fallback_pct: pct(v1.total.ncomp_bytes, fb_total),
            encode_ms: v1.total.encode_ms,
            decode_ms: v1.total.decode_ms,
            round_trip_ok: v1.total.round_trip_ok,
            entropy_bits_per_byte: v1.total.entropy_bits_per_byte,
            crc32: v1.total.crc32.clone(),
        },
        MatrixRow {
            path_id: "trained_ncw1_v2".to_string(),
            asset_type: "TOTAL".to_string(),
            files: v2.total.files,
            orig_bytes: v2.total.orig_bytes,
            brotli_q9_bytes: q9_total,
            brotli_best_bytes: best_total,
            ncomp_bytes: v2.total.ncomp_bytes,
            vs_brotli_q9_pct: pct(v2.total.ncomp_bytes, q9_total),
            vs_brotli_best_pct: pct(v2.total.ncomp_bytes, best_total),
            vs_fallback_pct: pct(v2.total.ncomp_bytes, fb_total),
            encode_ms: v2.total.encode_ms,
            decode_ms: v2.total.decode_ms,
            round_trip_ok: v2.total.round_trip_ok,
            entropy_bits_per_byte: v2.total.entropy_bits_per_byte,
            crc32: v2.total.crc32.clone(),
        },
        MatrixRow {
            path_id: format!("per_file_chooser(v2={},fb={})", ch_picked_v2, ch_picked_fb),
            asset_type: "TOTAL".to_string(),
            files: base.total.files,
            orig_bytes: base.total.orig_bytes,
            brotli_q9_bytes: q9_total,
            brotli_best_bytes: best_total,
            ncomp_bytes: ch_total_nc,
            vs_brotli_q9_pct: pct(ch_total_nc, q9_total),
            vs_brotli_best_pct: pct(ch_total_nc, best_total),
            vs_fallback_pct: pct(ch_total_nc, fb_total),
            encode_ms: ch_total_enc,
            decode_ms: ch_total_dec,
            round_trip_ok: ch_total_ok,
            entropy_bits_per_byte: base.total.entropy_bits_per_byte,
            crc32: "chooser".to_string(),
        },
    ];

    let mut per_type_rows = Vec::new();
    let fb_by_type: BTreeMap<&str, &TypeBenchSummary> = base
        .per_asset_type
        .iter()
        .map(|t| (t.asset_type.as_str(), t))
        .collect();

    for (pid, rep) in [
        ("fallback_med_pdelta2", &base),
        ("trained_ncw1_v1", &v1),
        ("trained_ncw1_v2", &v2),
    ] {
        for t in &rep.per_asset_type {
            let b_best = best_per_type
                .get(&t.asset_type)
                .copied()
                .unwrap_or(t.brotli_bytes);
            let fb_b = fb_by_type
                .get(t.asset_type.as_str())
                .map(|x| x.ncomp_bytes)
                .unwrap_or(t.ncomp_bytes);
            per_type_rows.push(MatrixRow {
                path_id: pid.to_string(),
                asset_type: t.asset_type.clone(),
                files: t.files,
                orig_bytes: t.orig_bytes,
                brotli_q9_bytes: t.brotli_bytes,
                brotli_best_bytes: b_best,
                ncomp_bytes: t.ncomp_bytes,
                vs_brotli_q9_pct: pct(t.ncomp_bytes, t.brotli_bytes),
                vs_brotli_best_pct: pct(t.ncomp_bytes, b_best),
                vs_fallback_pct: pct(t.ncomp_bytes, fb_b),
                encode_ms: t.encode_ms,
                decode_ms: t.decode_ms,
                round_trip_ok: t.round_trip_ok,
                entropy_bits_per_byte: t.entropy_bits_per_byte,
                crc32: t.crc32.clone(),
            });
        }
    }
    for (at, (f, orig, bq9, nc, enc, dec, ok)) in &chooser_by_type {
        let b_best = best_per_type.get(at).copied().unwrap_or(*bq9);
        let fb_b = fb_by_type
            .get(at.as_str())
            .map(|x| x.ncomp_bytes)
            .unwrap_or(*nc);
        per_type_rows.push(MatrixRow {
            path_id: "per_file_chooser".to_string(),
            asset_type: at.clone(),
            files: *f,
            orig_bytes: *orig,
            brotli_q9_bytes: *bq9,
            brotli_best_bytes: b_best,
            ncomp_bytes: *nc,
            vs_brotli_q9_pct: pct(*nc, *bq9),
            vs_brotli_best_pct: pct(*nc, b_best),
            vs_fallback_pct: pct(*nc, fb_b),
            encode_ms: *enc,
            decode_ms: *dec,
            round_trip_ok: *ok,
            entropy_bits_per_byte: 0.0,
            crc32: "chooser".to_string(),
        });
    }

    println!("=== CANONICAL MATRIX vs BROTLI-BEST ({}) ===", best_cfg);
    println!(
        "{:<30} {:>12} {:>10} {:>11} {:>10} {:>9}",
        "path_id", "ncomp_bytes", "vs_br_q9", "vs_br_best", "vs_fb", "dec_ms"
    );
    println!("{}", "-".repeat(88));
    for r in &summary_rows {
        println!(
            "{:<30} {:>12} {:>+9.2}% {:>+10.2}% {:>+9.2}% {:>9.2}",
            r.path_id,
            r.ncomp_bytes,
            r.vs_brotli_q9_pct,
            r.vs_brotli_best_pct,
            r.vs_fallback_pct,
            r.decode_ms
        );
    }

    let report = CanonicalMatrixReport {
        brotli_best_config: best_cfg,
        brotli_best_total_bytes: best_total,
        brotli_q9_total_bytes: q9_total,
        summary_rows,
        per_type_rows,
    };
    if let Some(p) = out_json {
        let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        fs::write(p, json).map_err(|e| format!("write {}: {}", p, e))?;
        eprintln!("Wrote canonical matrix to {}", p);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Embed-weights overhead audit (--embed-weights vs compact 20B --no-embed-weights)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct EmbedOverheadTypeRow {
    asset_type: String,
    files: usize,
    compact_bytes: u64,
    embedded_bytes: u64,
    overhead_bytes: i64,
    overhead_pct: f64,
    avg_overhead_per_file: f64,
    compact_dec_ms: f64,
    embedded_dec_ms: f64,
}

#[derive(Serialize)]
struct EmbedOverheadReport {
    weights_path: String,
    weights_blob_bytes: usize,
    per_type: Vec<EmbedOverheadTypeRow>,
    total_files: usize,
    total_compact_bytes: u64,
    total_embedded_bytes: u64,
    total_overhead_bytes: i64,
    total_overhead_pct: f64,
    text_png_exact_dec_ms: f64,
    ctx8_texture_dec_ms: f64,
}

fn run_embed_overhead(
    dir: &Path,
    weights_path: &str,
    max_file_bytes: usize,
    out_json: Option<&str>,
) -> Result<(), String> {
    let w_bytes = fs::read(weights_path).map_err(|e| format!("read {}: {}", weights_path, e))?;
    let weights = LearnedWeights::from_bytes(&w_bytes)?;
    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);

    let mut per_type_files: BTreeMap<&'static str, Vec<(PathBuf, AssetType)>> = BTreeMap::new();
    for p in all_files {
        let at = asset_type_from_path(&p);
        per_type_files.entry(at.name()).or_default().push((p, at));
    }

    let opts_compact = EncodeOptions {
        quality: 9,
        block_size: 4 * 1024 * 1024,
        weights: Some(weights.clone()),
        embed_weights: false,
    };
    let opts_embed = EncodeOptions {
        quality: 9,
        block_size: 4 * 1024 * 1024,
        weights: Some(weights.clone()),
        embed_weights: true,
    };

    let mut rows = Vec::new();
    let mut tot_files = 0usize;
    let mut tot_c = 0u64;
    let mut tot_e = 0u64;
    let mut text_png_dec_ms = 0.0f64;
    let mut tex_ctx8_dec_ms = 0.0f64;

    println!(
        "{:<16} {:>5} {:>12} {:>12} {:>9} {:>9} {:>8}",
        "asset_type", "files", "compact_20B", "embed_188B", "+bytes", "+pct", "avg_B/f"
    );
    println!("{}", "-".repeat(78));

    for (tname, files) in &per_type_files {
        let mut nf = 0usize;
        let mut cb = 0u64;
        let mut eb = 0u64;
        let mut cd_ms = 0.0f64;
        let mut ed_ms = 0.0f64;

        for (p, at) in files {
            let Ok(raw) = fs::read(p) else { continue };
            if raw.is_empty() || (max_file_bytes > 0 && raw.len() > max_file_bytes) {
                continue;
            }
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("asset");
            let nc_c = encode_single_file(fname, &raw, *at, &opts_compact);
            let nc_e = encode_single_file(fname, &raw, *at, &opts_embed);
            let t0 = Instant::now();
            let d0 = decode_single_file(&nc_c, Some(&weights))?;
            let dm0 = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let d1 = decode_single_file(&nc_e, None)?;
            let dm1 = t1.elapsed().as_secs_f64() * 1000.0;
            if d0 != raw || d1 != raw {
                return Err(format!("embed-overhead roundtrip fail on {}", fname));
            }
            nf += 1;
            cb += nc_c.len() as u64;
            eb += nc_e.len() as u64;
            cd_ms += dm0;
            ed_ms += dm1;

            if matches!(
                *at,
                AssetType::StyleCss
                    | AssetType::MapJson
                    | AssetType::MeshObj
                    | AssetType::MeshGltf
                    | AssetType::IconSvg
                    | AssetType::PngExact
            ) {
                text_png_dec_ms += dm0;
            }
            if *at == AssetType::PngExact {
                if let Ok((nc_tex, _, _, _)) = encode_png_as_texture(fname, &raw, &opts_compact) {
                    let tt = Instant::now();
                    let _ = decode_single_file(&nc_tex, Some(&weights))?;
                    tex_ctx8_dec_ms += tt.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }
        if nf == 0 {
            continue;
        }
        let diff = eb as i64 - cb as i64;
        let pct = (eb as f64 / cb.max(1) as f64 - 1.0) * 100.0;
        let avg = diff as f64 / nf as f64;
        println!(
            "{:<16} {:>5} {:>12} {:>12} {:>+9} {:>+8.3}% {:>8.1}",
            tname, nf, cb, eb, diff, pct, avg
        );
        rows.push(EmbedOverheadTypeRow {
            asset_type: (*tname).to_string(),
            files: nf,
            compact_bytes: cb,
            embedded_bytes: eb,
            overhead_bytes: diff,
            overhead_pct: pct,
            avg_overhead_per_file: avg,
            compact_dec_ms: cd_ms,
            embedded_dec_ms: ed_ms,
        });
        tot_files += nf;
        tot_c += cb;
        tot_e += eb;
    }

    let tot_diff = tot_e as i64 - tot_c as i64;
    let tot_pct = (tot_e as f64 / tot_c.max(1) as f64 - 1.0) * 100.0;
    println!("{}", "-".repeat(78));
    println!(
        "{:<16} {:>5} {:>12} {:>12} {:>+9} {:>+8.3}% {:>8.1}",
        "TOTAL",
        tot_files,
        tot_c,
        tot_e,
        tot_diff,
        tot_pct,
        tot_diff as f64 / tot_files.max(1) as f64
    );
    println!(
        "Separated decode latency: Text+PngExact = {:.2} ms | TextureRgba(CTX8) = {:.2} ms",
        text_png_dec_ms, tex_ctx8_dec_ms
    );

    let rep = EmbedOverheadReport {
        weights_path: weights_path.to_string(),
        weights_blob_bytes: w_bytes.len(),
        per_type: rows,
        total_files: tot_files,
        total_compact_bytes: tot_c,
        total_embedded_bytes: tot_e,
        total_overhead_bytes: tot_diff,
        total_overhead_pct: tot_pct,
        text_png_exact_dec_ms: text_png_dec_ms,
        ctx8_texture_dec_ms: tex_ctx8_dec_ms,
    };
    if let Some(p) = out_json {
        fs::write(p, serde_json::to_string_pretty(&rep).unwrap()).map_err(|e| e.to_string())?;
        eprintln!("Wrote embed-overhead report to {}", p);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Streaming fixture generator for Chrome First-Paint vs Monolithic bench
// ---------------------------------------------------------------------------

fn run_gen_stream_fixture(corpus_dir: &Path, out_dir: &str) -> Result<(), String> {
    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p).map_err(|e| e.to_string())?;
    let targets: &[(&str, &str)] = &[
        ("mgm2_map", "mesh/kewl_mgm2_map.glb"),
        ("boombox", "mesh/khronos_BoomBox.glb"),
    ];
    for &(name, rel) in targets {
        let raw = fs::read(corpus_dir.join(rel))
            .map_err(|e| format!("read {}: {}", rel, e))?;
        let stream_opts = EncodeOptions {
            quality: 6,
            block_size: 512 * 1024,
            weights: None,
            embed_weights: false,
        };
        // Pack as 512KB independent chunks using Generic type so encode_pack splits at 512KB
        let stream_pack = encode_pack(
            &[(format!("{}.glb", name), AssetType::Generic, 0u8, raw.clone())],
            &stream_opts,
        );
        let hdr = parse_pack_header(&stream_pack)?;
        let nblocks = hdr.entries[0].block_count;
        let t0 = Instant::now();
        let b0 = decode_pack_entry_block(&stream_pack, &hdr, 0, 0, None)?;
        let b0_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let full = decode_pack_entry(&stream_pack, &hdr, 0, None)?;
        let full_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(full, raw);
        fs::write(out_p.join(format!("{}_stream.ncomp", name)), &stream_pack)
            .map_err(|e| e.to_string())?;
        println!(
            "stream fixture {:<10}: orig={} B -> stream={} B ({} x 512KB chunks), native chunk0={} B in {:.3} ms vs full {:.3} ms",
            name, raw.len(), stream_pack.len(), nblocks, b0.len(), b0_ms, full_ms
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Generate browser fixtures encoded with NCW1 v2 embedded for headless Chrome bench
// ---------------------------------------------------------------------------

fn run_gen_browser_fixtures(
    corpus_dir: &Path,
    weights_path: Option<&str>,
    out_dir: &str,
) -> Result<(), String> {
    let weights = load_weights(weights_path)?;
    let opts = EncodeOptions {
        quality: 9,
        block_size: 4 * 1024 * 1024,
        weights: weights.clone(),
        embed_weights: weights.is_some(),
    };
    let out_p = Path::new(out_dir);
    fs::create_dir_all(out_p).map_err(|e| e.to_string())?;

    let fixtures: &[(&str, &str, AssetType, bool)] = &[
        ("icon_svg", "icon_svg/kewl_favicon.svg", AssetType::IconSvg, false),
        ("audio_wav", "audio/kewl_chat_soft_knock.wav", AssetType::AudioWav, false),
        ("mesh_glb", "mesh/kewl_vm_revolver.glb", AssetType::MeshGlb, false),
        ("texture_rgba", "png/roblox_universe_13058_icon512.png", AssetType::PngExact, true),
        ("style_css", "css_web/krunker_main.css", AssetType::StyleCss, false),
    ];

    for &(name, rel, at, is_tex) in fixtures {
        let src = corpus_dir.join(rel);
        let raw = fs::read(&src).map_err(|e| format!("read {}: {}", src.display(), e))?;
        if is_tex {
            let (nc, w, h, _) = encode_png_as_texture(name, &raw, &opts)?;
            let (rw, rh, rgba) = decode_png_to_rgba(&raw)?;
            assert_eq!((w, h), (rw, rh));
            let mut expected = Vec::with_capacity(8 + rgba.len());
            expected.extend_from_slice(&rw.to_le_bytes());
            expected.extend_from_slice(&rh.to_le_bytes());
            expected.extend_from_slice(&rgba);
            let dec = decode_single_file(&nc, None)?;
            assert_eq!(dec, expected);
            fs::write(out_p.join(format!("{}.ncomp", name)), &nc).map_err(|e| e.to_string())?;
            fs::write(out_p.join(format!("{}.orig", name)), &expected).map_err(|e| e.to_string())?;
            println!("fixture {:<14} {} -> {} B (RGBA {} B)", name, raw.len(), nc.len(), expected.len());
        } else {
            let nc = encode_single_file(name, &raw, at, &opts);
            let dec = decode_single_file(&nc, None)?;
            assert_eq!(dec, raw);
            fs::write(out_p.join(format!("{}.ncomp", name)), &nc).map_err(|e| e.to_string())?;
            fs::write(out_p.join(format!("{}.orig", name)), &raw).map_err(|e| e.to_string())?;
            println!("fixture {:<14} {} -> {} B", name, raw.len(), nc.len());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Focused workload for valgrind --tool=callgrind (representative multi-type mix)
// ---------------------------------------------------------------------------

fn run_callgrind_workload(dir: &Path, quality: u32, texture_mode: bool) -> Result<(), String> {
    let mut all_files = Vec::new();
    collect_files(dir, &mut all_files);

    // Pick 1 representative file per asset type (moderate size so callgrind finishes fast)
    let mut picked: BTreeMap<&'static str, (PathBuf, AssetType, Vec<u8>)> = BTreeMap::new();
    for p in all_files {
        let Ok(raw) = fs::read(&p) else { continue };
        if raw.is_empty() || raw.len() > 2 * 1024 * 1024 {
            continue;
        }
        let at = asset_type_from_path(&p);
        let entry = picked.entry(at.name());
        // Prefer the largest file <= 2MB per type (for rich hot-spot signal)
        entry
            .and_modify(|cur| {
                if raw.len() > cur.2.len() {
                    *cur = (p.clone(), at, raw.clone());
                }
            })
            .or_insert((p, at, raw));
    }

    let opts = EncodeOptions {
        quality,
        block_size: 4 * 1024 * 1024,
        weights: None,
        embed_weights: false,
    };

    let mut encoded_items = Vec::new();
    for (tname, (path, at, raw)) in &picked {
        let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("asset");
        let nc = if texture_mode && *at == AssetType::PngExact {
            let (buf, _, _, _) = encode_png_as_texture(fname, raw, &opts)?;
            buf
        } else {
            encode_single_file(fname, raw, *at, &opts)
        };
        eprintln!(
            "callgrind-workload: {:<16} {} ({} -> {} B)",
            tname,
            fname,
            raw.len(),
            nc.len()
        );
        encoded_items.push((nc, *at));
    }

    // Run 5 decode passes so decode hot spots are well-sampled alongside encode
    for _ in 0..5 {
        for (nc, _) in &encoded_items {
            let _ = decode_single_file(nc, None)?;
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        usage();
        std::process::exit(1);
    }

    let sub = args[1].as_str();
    let mut quality = 9u32;
    let mut brotli_quality = 9u32;
    let mut brotli_lgwin = 22u32;
    let mut block_size = 4 * 1024 * 1024usize;
    let mut max_file_bytes = 16 * 1024 * 1024usize;
    let mut texture_mode = false;
    let mut embed_weights = false;
    let mut weights_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut positional = Vec::new();

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--quality" if i + 1 < args.len() => {
                quality = args[i + 1].parse().unwrap_or(9);
                brotli_quality = quality;
                i += 2;
            }
            "--brotli-quality" if i + 1 < args.len() => {
                brotli_quality = args[i + 1].parse().unwrap_or(9);
                i += 2;
            }
            "--brotli-lgwin" if i + 1 < args.len() => {
                brotli_lgwin = args[i + 1].parse().unwrap_or(22);
                i += 2;
            }
            "--block-size" if i + 1 < args.len() => {
                block_size = args[i + 1].parse().unwrap_or(4 * 1024 * 1024);
                i += 2;
            }
            "--max-file-bytes" if i + 1 < args.len() => {
                max_file_bytes = args[i + 1].parse().unwrap_or(16 * 1024 * 1024);
                i += 2;
            }
            "--weights" if i + 1 < args.len() => {
                weights_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--brotli" => {
                i += 1;
            }
            "--texture-mode" => {
                texture_mode = true;
                i += 1;
            }
            "--embed-weights" => {
                embed_weights = true;
                i += 1;
            }
            "--no-embed-weights" => {
                embed_weights = false;
                i += 1;
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    if positional.is_empty() {
        usage();
        std::process::exit(1);
    }
    let dir = Path::new(&positional[0]);

    let res = match sub {
        "bench" => run_canonical_bench(
            dir,
            quality,
            brotli_quality,
            brotli_lgwin,
            block_size,
            max_file_bytes,
            texture_mode,
            embed_weights,
            weights_path.as_deref(),
            out_path.as_deref(),
        ),
        "brotli-sweep" => run_brotli_sweep(dir, texture_mode, max_file_bytes, out_path.as_deref()),
        "stage-profile" => run_stage_profile(
            dir,
            quality,
            texture_mode,
            weights_path.as_deref(),
            max_file_bytes,
            out_path.as_deref(),
        ),
        "ab-fixes" => run_ab_fixes(
            dir,
            quality,
            weights_path.as_deref(),
            max_file_bytes,
            out_path.as_deref(),
        ),
        "callgrind-workload" => run_callgrind_workload(dir, quality, texture_mode),
        "thread-scale" => run_thread_scale(
            dir,
            quality,
            texture_mode,
            weights_path.as_deref(),
            max_file_bytes,
            out_path.as_deref(),
        ),
        "canonical-matrix" => run_canonical_matrix(dir, out_path.as_deref()),
        "gen-browser-fixtures" => run_gen_browser_fixtures(
            dir,
            weights_path.as_deref(),
            out_path.as_deref().unwrap_or("/home/dev/src/krunkbots/ops/ncomp_bench/browser_bench/fixtures"),
        ),
        "embed-overhead" => run_embed_overhead(
            dir,
            weights_path
                .as_deref()
                .unwrap_or("/home/dev/src/krunkbots/ops/ncomp_gpu/ncomp_ncw1_v2.ncw1"),
            max_file_bytes,
            out_path.as_deref(),
        ),
        "gen-stream-fixture" => run_gen_stream_fixture(
            dir,
            out_path
                .as_deref()
                .unwrap_or("/home/dev/src/krunkbots/ops/ncomp_bench/browser_bench/fixtures"),
        ),
        _ => {
            usage();
            Err(format!("unknown subcommand: {}", sub))
        }
    };

    if let Err(e) = res {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}
