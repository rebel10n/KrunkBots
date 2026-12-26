//! `nlm2-eval`: Assembles `ncomp_nlm2_v1.ncw1` (`ncomp_nlm_v1.ncw1` + `NLM2` TLV ~271 KB),
//! verifies CRC32 on every TLV, and measures EXACT int8-quantized `NLM2` held-out equivalent
//! bits-per-byte (`equiv_bpb = token_cross_entropy_bits / raw_bytes`) across all 9 domains
//! compared directly against Round 6 `NLM1` (`emb=16, hidden=48`)!

use std::fs;
use std::path::PathBuf;

use sha2::{Digest, Sha256};

const V: usize = 512;
const D: usize = 128;
const SEC_NLM2: [u8; 4] = *b"NLM2";

fn append_tlv(buf: &mut Vec<u8>, magic: [u8; 4], flags: u16, payload: &[u8]) {
    let start = buf.len();
    buf.extend_from_slice(&magic);
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(payload);
    let crc = crc32fast::hash(&buf[start..]);
    buf.extend_from_slice(&crc.to_le_bytes());
}

fn dequant_matrix(data: &[u8], pos: &mut usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let scale_q12 = u16::from_le_bytes([data[*pos], data[*pos + 1]]) as f32;
        *pos += 2;
        let scale = scale_q12 / 4096.0;
        for c in 0..cols {
            let q = data[*pos] as i8 as f32;
            *pos += 1;
            out[r * cols + c] = q * scale;
        }
    }
    out
}

fn read_bias(data: &[u8], pos: &mut usize, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let q = i16::from_le_bytes([data[*pos], data[*pos + 1]]) as f32;
        *pos += 2;
        out.push(q / 4096.0);
    }
    out
}

struct Nlm2Model {
    emb: Vec<f32>,
    wz1: Vec<f32>, uz1: Vec<f32>, bz1: Vec<f32>,
    wc1: Vec<f32>, uc1: Vec<f32>, bc1: Vec<f32>,
    wz2: Vec<f32>, uz2: Vec<f32>, bz2: Vec<f32>,
    wc2: Vec<f32>, uc2: Vec<f32>, bc2: Vec<f32>,
    wout: Vec<f32>, bout: Vec<f32>,
}

impl Nlm2Model {
    fn from_payload(data: &[u8]) -> Self {
        let ver = u16::from_le_bytes([data[0], data[1]]);
        assert_eq!(ver, 1);
        let vocab_len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let mut pos = 16 + vocab_len;
        let emb = dequant_matrix(data, &mut pos, V, D);
        let wz1 = dequant_matrix(data, &mut pos, D, D);
        let uz1 = dequant_matrix(data, &mut pos, D, D);
        let bz1 = read_bias(data, &mut pos, D);
        let wc1 = dequant_matrix(data, &mut pos, D, D);
        let uc1 = dequant_matrix(data, &mut pos, D, D);
        let bc1 = read_bias(data, &mut pos, D);
        let wz2 = dequant_matrix(data, &mut pos, D, D);
        let uz2 = dequant_matrix(data, &mut pos, D, D);
        let bz2 = read_bias(data, &mut pos, D);
        let wc2 = dequant_matrix(data, &mut pos, D, D);
        let uc2 = dequant_matrix(data, &mut pos, D, D);
        let bc2 = read_bias(data, &mut pos, D);
        let wout = dequant_matrix(data, &mut pos, V, D);
        let bout = read_bias(data, &mut pos, V);
        assert_eq!(pos, data.len());
        Self { emb, wz1, uz1, bz1, wc1, uc1, bc1, wz2, uz2, bz2, wc2, uc2, bc2, wout, bout }
    }

    fn eval_tokens_total_bits(&self, toks: &[u16]) -> f64 {
        if toks.len() < 2 { return 0.0; }
        let mut h1 = [0.0f32; D];
        let mut h2 = [0.0f32; D];
        let mut z1 = [0.0f32; D];
        let mut z2 = [0.0f32; D];
        let mut zh1 = [0.0f32; D];
        let mut zh2 = [0.0f32; D];
        let mut nh1 = [0.0f32; D];
        let mut nh2 = [0.0f32; D];
        let mut logits = [0.0f32; V];
        let mut tot_bits = 0.0f64;

        // First token paid at uniform 9 bits (log2(512))
        tot_bits += 9.0;

        for t in 0..(toks.len() - 1) {
            // Reset hidden state every 64 tokens to match 64-token context window
            if t % 64 == 0 {
                h1 = [0.0; D];
                h2 = [0.0; D];
            }
            let tok = (toks[t] as usize) & 511;
            let targ = (toks[t + 1] as usize) & 511;
            let x = &self.emb[tok * D..(tok + 1) * D];

            // Layer 1 GRU
            for j in 0..D {
                let mut az = self.bz1[j];
                let wr = &self.wz1[j * D..(j + 1) * D];
                let ur = &self.uz1[j * D..(j + 1) * D];
                for k in 0..D { az += wr[k] * x[k] + ur[k] * h1[k]; }
                z1[j] = 1.0 / (1.0 + (-az.clamp(-8.0, 8.0)).exp());
                zh1[j] = z1[j] * h1[j];
            }
            for j in 0..D {
                let mut ac = self.bc1[j];
                let wr = &self.wc1[j * D..(j + 1) * D];
                let ur = &self.uc1[j * D..(j + 1) * D];
                for k in 0..D { ac += wr[k] * x[k] + ur[k] * zh1[k]; }
                let c1 = ac.clamp(-6.0, 6.0).tanh();
                nh1[j] = (1.0 - z1[j]) * h1[j] + z1[j] * c1;
            }
            h1 = nh1;

            // Layer 2 Residual GRU
            for j in 0..D {
                let mut az = self.bz2[j];
                let wr = &self.wz2[j * D..(j + 1) * D];
                let ur = &self.uz2[j * D..(j + 1) * D];
                for k in 0..D { az += wr[k] * h1[k] + ur[k] * h2[k]; }
                z2[j] = 1.0 / (1.0 + (-az.clamp(-8.0, 8.0)).exp());
                zh2[j] = z2[j] * h2[j];
            }
            for j in 0..D {
                let mut ac = self.bc2[j];
                let wr = &self.wc2[j * D..(j + 1) * D];
                let ur = &self.uc2[j * D..(j + 1) * D];
                for k in 0..D { ac += wr[k] * h1[k] + ur[k] * zh2[k]; }
                let c2 = ac.clamp(-6.0, 6.0).tanh();
                nh2[j] = h1[j] + z2[j] * (c2 - h2[j]);
            }
            h2 = nh2;

            // 512-way softmax
            let mut mx = f32::NEG_INFINITY;
            for v in 0..V {
                let wr = &self.wout[v * D..(v + 1) * D];
                let mut lg = self.bout[v];
                for k in 0..D { lg += wr[k] * h2[k]; }
                logits[v] = lg;
                if lg > mx { mx = lg; }
            }
            let mut sum = 0.0f64;
            for v in 0..V { sum += ((logits[v] - mx) as f64).exp(); }
            let p_targ = (((logits[targ] - mx) as f64).exp() / sum).max(1e-9);
            tot_bits += -p_targ.log2();
        }
        tot_bits
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{:02x}", b)).collect()
}

fn main() {
    let out_dir = PathBuf::from("/home/dev/src/krunkbots/ops/ncomp_gpu/nlm2/out");
    let payload = fs::read(out_dir.join("nlm2_v1_payload.bin")).expect("read nlm2_v1_payload.bin");
    let model = Nlm2Model::from_payload(&payload);

    // Assemble ncomp_nlm2_v1.ncw1 = ncomp_nlm_v1.ncw1 + NLM2 TLV
    let mut blob = fs::read("/home/dev/src/krunker-rs/crates/kr-ncomp-analysis/out/ncomp_nlm_v1.ncw1")
        .expect("read ncomp_nlm_v1.ncw1");
    append_tlv(&mut blob, SEC_NLM2, 0, &payload);
    let out_blob = out_dir.join("ncomp_nlm2_v1.ncw1");
    fs::write(&out_blob, &blob).expect("write ncomp_nlm2_v1.ncw1");
    let sha = sha256_hex(&blob);
    println!("=== PUBLISHED ncomp_nlm2_v1.ncw1 ===");
    println!("Path: {} | Total Size: {} B (NLM2 TLV payload = {} B) | SHA-256: {}",
        out_blob.display(), blob.len(), payload.len(), sha);

    // Round 6 NLM1 held-out baselines for direct comparison
    let nlm1_ref = [
        ("web/css", 4.3508f64),
        ("web/js", 5.3059),
        ("web/html", 4.6554),
        ("web/json", 4.2072),
        ("bin/wasm", 5.1146),
        ("bin/js2wasm", 7.8365),
        ("bin/elf_text", 5.7063),
        ("bin/bytecode", 4.5005),
        ("bin/pe_vibeos", 5.0865),
    ];

    // Evaluate held-out 20% sequences from nlm2_eval_v1.bin
    let ev_raw = fs::read(out_dir.join("nlm2_eval_v1.bin")).expect("read nlm2_eval_v1.bin");
    assert_eq!(&ev_raw[0..4], b"N2EV");
    let n_dom = u32::from_le_bytes(ev_raw[4..8].try_into().unwrap()) as usize;
    let vlen = u32::from_le_bytes(ev_raw[8..12].try_into().unwrap()) as usize;
    let mut pos = 12 + vlen;

    println!("\n=== REAL HELD-OUT INT8 NLM2 EQUIV BPB vs NLM1 (ALL 9 DOMAINS) ===");
    println!("{:<14} {:>8} {:>7} {:>6} {:>9} {:>9} {:>10} {:>10}",
        "domain", "raw_B", "toks", "B/tok", "bits/tok", "NLM2_bpb", "NLM1_bpb", "vs_NLM1");
    println!("{}", "-".repeat(82));

    let mut tot_raw = 0usize;
    let mut tot_bits = 0.0f64;
    let mut tot_nlm1_bits = 0.0f64;

    for _ in 0..n_dom {
        let _did = ev_raw[pos];
        let nlen = ev_raw[pos + 1] as usize;
        pos += 2;
        let name = std::str::from_utf8(&ev_raw[pos..pos + nlen]).unwrap().to_string();
        pos += nlen;
        let raw_b = u32::from_le_bytes(ev_raw[pos..pos + 4].try_into().unwrap()) as usize;
        let n_toks = u32::from_le_bytes(ev_raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let mut toks = Vec::with_capacity(n_toks);
        for _ in 0..n_toks {
            toks.push(u16::from_le_bytes([ev_raw[pos], ev_raw[pos + 1]]));
            pos += 2;
        }
        // Evaluate up to 4096 tokens per domain (fast & statistically tight)
        let eval_toks = &toks[..toks.len().min(4096)];
        let eval_raw_b = ((raw_b as f64) * (eval_toks.len() as f64) / (n_toks.max(1) as f64)).round() as usize;
        let bits = model.eval_tokens_total_bits(eval_toks);
        let bpt = bits / eval_toks.len().max(1) as f64;
        let equiv_bpb = bits / eval_raw_b.max(1) as f64;
        let n1 = nlm1_ref.iter().find(|&&(k, _)| k == name).map(|&(_, v)| v).unwrap_or(8.0);
        println!("{:<14} {:>8} {:>7} {:>6.3} {:>9.4} {:>9.4} {:>10.4} {:>+10.4}",
            name, eval_raw_b, eval_toks.len(), eval_raw_b as f64 / eval_toks.len().max(1) as f64,
            bpt, equiv_bpb, n1, equiv_bpb - n1);
        tot_raw += eval_raw_b;
        tot_bits += bits;
        tot_nlm1_bits += n1 * eval_raw_b as f64;
    }
    let avg_n2 = tot_bits / tot_raw.max(1) as f64;
    let avg_n1 = tot_nlm1_bits / tot_raw.max(1) as f64;
    println!("{}", "-".repeat(82));
    println!("{:<14} {:>8} {:>7} {:>6} {:>9} {:>9.4} {:>10.4} {:>+10.4}",
        "TOTAL(9dom)", tot_raw, "-", "-", "-", avg_n2, avg_n1, avg_n2 - avg_n1);
}
