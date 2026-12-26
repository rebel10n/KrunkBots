//! `nlm2-export`: Learns the lossless 512-token vocabulary (256 raw byte fallback + 256 multi-byte
//! AST/opcode/BPE tokens) on the 80% train split of:
//!   - Real web corpus (`/var/tmp/krunk-data/web_corpora/assets/{css,js,html,json}`)
//!   - Real binary shards (`/tmp/bin_ncte_v2/bin_{wasm,js2wasm,elf_text,bytecode}.ncte`)
//!   - All 61 real VibeOS/VibeBox PE executables read IN-PLACE (`/home/dev/src/vibeos`, `/home/dev/.cache/vibebox`)
//! Packs 64-token causal sequences into `nlm2_train_v1.bin` and `nlm2_eval_v1.bin` (with exact raw byte counts).

use std::fs;
use std::path::{Path, PathBuf};

use ncomp_nlm2::vocab::Vocab512;

const CTX_WIN: usize = 64;
const SEQ_LEN: usize = CTX_WIN + 1; // 64 input tokens + 1 final target = 65 u16 tokens/seq

fn collect_sorted(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    out.sort();
    out
}

fn collect_pe_in_place(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else { return };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == ".git" || name == "target" || name == "node_modules" { continue; }
            collect_pe_in_place(&p, out);
        } else if p.is_file() {
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(ext.as_str(), "exe" | "dll" | "sys" | "efi") {
                out.push(p);
            }
        }
    }
}

/// Extract sequential target byte stream from an NCTE shard (20 B/rec: ch, ctx, 8*i16, target:i16).
fn read_ncte_target_bytes(path: &Path, max_bytes: usize) -> Vec<u8> {
    let Ok(raw) = fs::read(path) else { return Vec::new() };
    if raw.len() < 32 || &raw[0..4] != b"NCTE" { return Vec::new(); }
    let n = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let take = n.min(max_bytes);
    let mut out = Vec::with_capacity(take);
    for i in 0..take {
        let p = 32 + i * 20 + 18;
        if p + 2 > raw.len() { break; }
        let t = i16::from_le_bytes([raw[p], raw[p + 1]]);
        out.push((t & 0xFF) as u8);
    }
    out
}

fn main() {
    let web_root = PathBuf::from("/var/tmp/krunk-data/web_corpora/assets");
    let bin_root = if Path::new("/tmp/bin_ncte_v2/bin_wasm.ncte").exists() {
        PathBuf::from("/tmp/bin_ncte_v2")
    } else {
        PathBuf::from("/tmp/bin_ncte_inspect")
    };
    let out_dir = PathBuf::from("/home/dev/src/krunkbots/ops/ncomp_gpu/nlm2/out");
    let _ = fs::create_dir_all(&out_dir);

    // Domain list (9 domains)
    let mut train_blobs: Vec<(u8, &str, Vec<u8>)> = Vec::new();
    let mut eval_blobs: Vec<(u8, &str, Vec<u8>)> = Vec::new();

    // 1. Web corpus (80/20 split by file index)
    for (did, name) in [(0u8, "web/css"), (1, "web/js"), (2, "web/html"), (3, "web/json")] {
        let sub = &name[4..];
        let files = collect_sorted(&web_root.join(sub));
        let mut tr = Vec::new();
        let mut ev = Vec::new();
        for (i, p) in files.iter().enumerate() {
            let Ok(raw) = fs::read(p) else { continue };
            if raw.is_empty() { continue; }
            if i % 5 == 0 {
                if ev.len() < 32_768 {
                    ev.extend_from_slice(&raw[..raw.len().min(4096)]);
                }
            } else if tr.len() < 160_000 {
                tr.extend_from_slice(&raw[..raw.len().min(8192)]);
            }
        }
        train_blobs.push((did, name, tr));
        eval_blobs.push((did, name, ev));
    }

    // 2. Binary NCTE v2 shards (first 80% train, last 20% held-out)
    for (did, name, fname) in [
        (4u8, "bin/wasm", "bin_wasm.ncte"),
        (5, "bin/js2wasm", "bin_js2wasm.ncte"),
        (6, "bin/elf_text", "bin_elf_text.ncte"),
        (7, "bin/bytecode", "bin_bytecode.ncte"),
    ] {
        let full = read_ncte_target_bytes(&bin_root.join(fname), 200_000);
        let split = (full.len() * 4) / 5;
        let tr = full[..split.min(120_000)].to_vec();
        let ev = full[split..full.len().min(split + 24_000)].to_vec();
        train_blobs.push((did, name, tr));
        eval_blobs.push((did, name, ev));
    }

    // 3. All 61 real VibeOS/VibeBox PE executables read IN-PLACE (zero copies, 80/20 split)
    let mut pe_files = Vec::new();
    collect_pe_in_place(Path::new("/home/dev/src/vibeos"), &mut pe_files);
    collect_pe_in_place(Path::new("/home/dev/.cache/vibebox"), &mut pe_files);
    let mut pe_tr = Vec::new();
    let mut pe_ev = Vec::new();
    for (i, p) in pe_files.iter().enumerate() {
        let Ok(raw) = fs::read(p) else { continue };
        if raw.len() < 128 || &raw[0..2] != b"MZ" { continue; }
        if i % 5 == 0 {
            if pe_ev.len() < 24_000 {
                pe_ev.extend_from_slice(&raw[..raw.len().min(2048)]);
            }
        } else if pe_tr.len() < 120_000 {
            pe_tr.extend_from_slice(&raw[..raw.len().min(4096)]);
        }
    }
    println!("[pe] found {} VibeOS/VibeBox PE executables in-place (train={} B, eval={} B)", pe_files.len(), pe_tr.len(), pe_ev.len());
    train_blobs.push((8u8, "bin/pe_vibeos", pe_tr));
    eval_blobs.push((8u8, "bin/pe_vibeos", pe_ev));

    // Learn lossless 512-token vocab strictly from 80% train blobs
    let tr_slices: Vec<&[u8]> = train_blobs.iter().map(|(_, _, b)| b.as_slice()).collect();
    let vocab = Vocab512::learn_from_corpus(&tr_slices);
    let vocab_bytes = vocab.to_bytes();
    println!("[vocab] learned 512-token lossless vocab ({} bytes serialized)", vocab_bytes.len());

    // Pack 64-token sequences for training ("N2TR")
    let mut train_seqs: Vec<u16> = Vec::new();
    let mut n_train_seqs = 0u32;
    println!("\n=== NLM2 TOKENIZATION STATS (100% LOSSLESS ROUND-TRIP VERIFIED) ===");
    for (did, name, blob) in &train_blobs {
        let toks = vocab.encode(blob);
        assert_eq!(vocab.decode(&toks), *blob, "lossless roundtrip failed on train {}", name);
        let bpt = blob.len() as f64 / toks.len().max(1) as f64;
        let mut pos = 0usize;
        let mut cnt = 0usize;
        while pos + SEQ_LEN <= toks.len() && cnt < 450 {
            train_seqs.extend_from_slice(&toks[pos..pos + SEQ_LEN]);
            pos += CTX_WIN;
            cnt += 1;
            n_train_seqs += 1;
        }
        println!("  train {:<14}: raw={:>7} B -> toks={:>6} ({:.3} B/tok) -> {:>3} x 64-tok seqs (did={})",
            name, blob.len(), toks.len(), bpt, cnt, did);
    }

    // Deterministic Fisher-Yates shuffle of 65-token sequences so every GPU mini-batch
    // sees a balanced mix of all 9 domains (prevents per-domain forgetting).
    let n_seq_usize = n_train_seqs as usize;
    let mut order: Vec<usize> = (0..n_seq_usize).collect();
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    for i in (1..n_seq_usize).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        order.swap(i, j);
    }

    let mut tr_out = Vec::with_capacity(16 + vocab_bytes.len() + train_seqs.len() * 2);
    tr_out.extend_from_slice(b"N2TR");
    tr_out.extend_from_slice(&n_train_seqs.to_le_bytes());
    tr_out.extend_from_slice(&(vocab_bytes.len() as u32).to_le_bytes());
    tr_out.extend_from_slice(&vocab_bytes);
    for &idx in &order {
        let base = idx * SEQ_LEN;
        for &t in &train_seqs[base..base + SEQ_LEN] {
            tr_out.extend_from_slice(&t.to_le_bytes());
        }
    }
    let tr_path = out_dir.join("nlm2_train_v1.bin");
    fs::write(&tr_path, &tr_out).expect("write nlm2_train_v1.bin");
    println!("Wrote {} ({} bytes, {} x 64-tok sequences = {} train tokens)",
        tr_path.display(), tr_out.len(), n_train_seqs, n_train_seqs as usize * CTX_WIN);

    // Pack held-out 20% evaluation blobs ("N2EV")
    let mut ev_out = Vec::new();
    ev_out.extend_from_slice(b"N2EV");
    ev_out.extend_from_slice(&(eval_blobs.len() as u32).to_le_bytes());
    ev_out.extend_from_slice(&(vocab_bytes.len() as u32).to_le_bytes());
    ev_out.extend_from_slice(&vocab_bytes);
    for (did, name, blob) in &eval_blobs {
        let toks = vocab.encode(blob);
        assert_eq!(vocab.decode(&toks), *blob, "lossless roundtrip failed on eval {}", name);
        let bpt = blob.len() as f64 / toks.len().max(1) as f64;
        println!("  eval  {:<14}: raw={:>7} B -> toks={:>6} ({:.3} B/tok)", name, blob.len(), toks.len(), bpt);
        ev_out.push(*did);
        ev_out.push(name.len() as u8);
        ev_out.extend_from_slice(name.as_bytes());
        ev_out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        ev_out.extend_from_slice(&(toks.len() as u32).to_le_bytes());
        for &t in &toks {
            ev_out.extend_from_slice(&t.to_le_bytes());
        }
    }
    let ev_path = out_dir.join("nlm2_eval_v1.bin");
    fs::write(&ev_path, &ev_out).expect("write nlm2_eval_v1.bin");
    println!("Wrote {} ({} bytes)", ev_path.display(), ev_out.len());
}
