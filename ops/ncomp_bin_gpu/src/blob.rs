//! Canonical NCTE / NCMB binary training shards and extended NCW1 blob (`ncomp_bin_v1.ncw1`).
//!
//! Extended NCW1 layout:
//! - [0..188]  Base NCW1 header (magic="NCW1", version=1, flags=NCW1_FLAG_EXTENDED|..., CRC32)
//! - TLV "BINP": 4 binary domains x 8 groups x 8 Q12 causal taps (i16 LE) = 512 bytes
//! - TLV "BINM": 4 binary domains x 8 ctx buckets x (6 Q12 mixer weights + 1 Q12 bias) (i16 LE) = 448 bytes
//! - TLV "BIND": optional learned shared dictionaries for binary domains

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const NCW1_MAGIC: [u8; 4] = *b"NCW1";
pub const NCW1_VERSION: u16 = 1;
pub const NCW1_SIZE: usize = 188;

pub const NCW1_FLAG_EXTENDED: u16 = 1 << 0;
pub const NCW1_FLAG_HAS_BINP: u16 = 1 << 4;
pub const NCW1_FLAG_HAS_BINM: u16 = 1 << 5;
pub const NCW1_FLAG_HAS_BIND: u16 = 1 << 6;

pub const SEC_BINP: [u8; 4] = *b"BINP";
pub const SEC_BINM: [u8; 4] = *b"BINM";
pub const SEC_BIND: [u8; 4] = *b"BIND";

pub const NCTE_MAGIC: [u8; 4] = *b"NCTE";
pub const NCTE_VERSION: u16 = 1;
pub const NCTE_KIND_WASM_8TAP: u16 = 10;
pub const NCTE_KIND_JS2WASM_8TAP: u16 = 11;
pub const NCTE_KIND_ELF_BCJ_8TAP: u16 = 12;
pub const NCTE_KIND_BYTECODE_8TAP: u16 = 13;

pub const NCMB_MAGIC: [u8; 4] = *b"NCMB";
pub const NCMB_VERSION: u16 = 1;

pub const NUM_DOMAINS: usize = 4;
pub const DOMAIN_WASM: usize = 0;
pub const DOMAIN_JS2WASM: usize = 1;
pub const DOMAIN_ELF_PE: usize = 2;
pub const DOMAIN_BYTECODE: usize = 3;

pub const BINP_GROUPS: usize = 8; // 2 channels x 4 contexts
pub const BINP_TAPS: usize = 8;

pub const CMIX_CTXS: usize = 8;
pub const CMIX_MODELS: usize = 6;

pub fn domain_name(d: usize) -> &'static str {
    match d {
        DOMAIN_WASM => "wasm",
        DOMAIN_JS2WASM => "js2wasm",
        DOMAIN_ELF_PE => "elf_pe_bcj",
        DOMAIN_BYTECODE => "bytecode",
        _ => "unknown",
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(data);
    let mut s = String::with_capacity(64);
    for &b in digest.iter() {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinNcw1Model {
    /// Causal 8-tap Q12 predictors: [domain][group 0..8][tap 0..8]
    pub binp_weights: [[[i16; BINP_TAPS]; BINP_GROUPS]; NUM_DOMAINS],
    /// Neural context-mixer Q12 weights: [domain][ctx 0..8][model 0..6]
    pub binm_weights: [[[i16; CMIX_MODELS]; CMIX_CTXS]; NUM_DOMAINS],
    /// Neural context-mixer Q12 bias: [domain][ctx 0..8]
    pub binm_bias: [[i16; CMIX_CTXS]; NUM_DOMAINS],
}

impl BinNcw1Model {
    pub fn fallback() -> Self {
        let mut binp = [[[0i16; BINP_TAPS]; BINP_GROUPS]; NUM_DOMAINS];
        for d in 0..NUM_DOMAINS {
            for g in 0..BINP_GROUPS {
                binp[d][g] = [3072, 512, 256, 256, 0, 0, 0, 0];
            }
        }
        // Uniform equal-weight logit average (1/6 in Q12 ~= 683)
        let mut binm_w = [[[0i16; CMIX_MODELS]; CMIX_CTXS]; NUM_DOMAINS];
        for d in 0..NUM_DOMAINS {
            for c in 0..CMIX_CTXS {
                binm_w[d][c] = [683, 683, 683, 683, 683, 683];
            }
        }
        Self {
            binp_weights: binp,
            binm_weights: binm_w,
            binm_bias: [[0i16; CMIX_CTXS]; NUM_DOMAINS],
        }
    }

    pub fn to_extended_ncw1(&self, dicts: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut flags = NCW1_FLAG_EXTENDED | NCW1_FLAG_HAS_BINP | NCW1_FLAG_HAS_BINM;
        if !dicts.is_empty() {
            flags |= NCW1_FLAG_HAS_BIND;
        }
        // Base 188-byte NCW1 header (analytical fallback for legacy media fields + valid CRC32)
        let mut buf = Vec::with_capacity(1024);
        buf.extend_from_slice(&NCW1_MAGIC);
        buf.extend_from_slice(&NCW1_VERSION.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());

        let smooth_8: [i16; 8] = [2048, 2048, -1024, 512, 256, 256, 0, 0];
        let edge_8: [i16; 8] = [2304, 1792, -512, 256, 128, 128, 0, 0];
        for _ch in 0..4 {
            for &v in &smooth_8 {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &edge_8 {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for _lane in 0..4 {
            for &v in &[4096i16, 0, 0, 0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for _ch in 0..2 {
            for &v in &[7168i16, -3072, 0, 0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(buf.len(), 184);
        let base_crc = crc32_ieee(&buf);
        buf.extend_from_slice(&base_crc.to_le_bytes());
        assert_eq!(buf.len(), NCW1_SIZE);

        // BINP section: 4 x 8 x 8 x 2 = 512 bytes
        let mut binp_payload = Vec::with_capacity(NUM_DOMAINS * BINP_GROUPS * BINP_TAPS * 2);
        for d in 0..NUM_DOMAINS {
            for g in 0..BINP_GROUPS {
                for t in 0..BINP_TAPS {
                    binp_payload.extend_from_slice(&self.binp_weights[d][g][t].to_le_bytes());
                }
            }
        }
        append_tlv(&mut buf, SEC_BINP, 0, &binp_payload);

        // BINM section: 4 x 8 x (6 + 1) x 2 = 448 bytes
        let mut binm_payload = Vec::with_capacity(NUM_DOMAINS * CMIX_CTXS * (CMIX_MODELS + 1) * 2);
        for d in 0..NUM_DOMAINS {
            for c in 0..CMIX_CTXS {
                for m in 0..CMIX_MODELS {
                    binm_payload.extend_from_slice(&self.binm_weights[d][c][m].to_le_bytes());
                }
                binm_payload.extend_from_slice(&self.binm_bias[d][c].to_le_bytes());
            }
        }
        append_tlv(&mut buf, SEC_BINM, 0, &binm_payload);

        // BIND section: optional dictionaries
        if !dicts.is_empty() {
            let mut dp = Vec::new();
            dp.extend_from_slice(&(dicts.len() as u16).to_le_bytes());
            for (dom, bytes) in dicts {
                dp.push(*dom);
                dp.push(0u8);
                dp.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                dp.extend_from_slice(bytes);
            }
            append_tlv(&mut buf, SEC_BIND, 0, &dp);
        }

        buf
    }

    pub fn from_extended_ncw1(data: &[u8]) -> Result<Self, String> {
        if data.len() < NCW1_SIZE {
            return Err(format!("NCW1 too small: {}", data.len()));
        }
        if data[0..4] != NCW1_MAGIC {
            return Err("NCW1 bad magic".to_string());
        }
        let expected_crc = u32::from_le_bytes([data[184], data[185], data[186], data[187]]);
        let actual_crc = crc32_ieee(&data[0..184]);
        if expected_crc != actual_crc {
            return Err(format!("NCW1 base CRC32 mismatch: {:08x} != {:08x}", expected_crc, actual_crc));
        }
        let mut model = Self::fallback();
        let mut pos = NCW1_SIZE;
        while pos + 14 <= data.len() {
            let magic = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
            let sec_len = u32::from_le_bytes([data[pos + 6], data[pos + 7], data[pos + 8], data[pos + 9]]) as usize;
            let pstart = pos + 10;
            let pend = pstart + sec_len;
            if pend + 4 > data.len() {
                return Err("NCW1 truncated TLV section".to_string());
            }
            let sec_crc = u32::from_le_bytes([data[pend], data[pend + 1], data[pend + 2], data[pend + 3]]);
            let calc_crc = crc32_ieee(&data[pos..pend]);
            if sec_crc != calc_crc {
                return Err(format!("NCW1 TLV {:?} CRC32 mismatch", magic));
            }
            if magic == SEC_BINP && sec_len == NUM_DOMAINS * BINP_GROUPS * BINP_TAPS * 2 {
                let mut p = pstart;
                for d in 0..NUM_DOMAINS {
                    for g in 0..BINP_GROUPS {
                        for t in 0..BINP_TAPS {
                            model.binp_weights[d][g][t] = i16::from_le_bytes([data[p], data[p + 1]]);
                            p += 2;
                        }
                    }
                }
            } else if magic == SEC_BINM && sec_len == NUM_DOMAINS * CMIX_CTXS * (CMIX_MODELS + 1) * 2 {
                let mut p = pstart;
                for d in 0..NUM_DOMAINS {
                    for c in 0..CMIX_CTXS {
                        for m in 0..CMIX_MODELS {
                            model.binm_weights[d][c][m] = i16::from_le_bytes([data[p], data[p + 1]]);
                            p += 2;
                        }
                        model.binm_bias[d][c] = i16::from_le_bytes([data[p], data[p + 1]]);
                        p += 2;
                    }
                }
            }
            pos = pend + 4;
        }
        Ok(model)
    }
}

pub fn append_tlv(buf: &mut Vec<u8>, magic: [u8; 4], flags: u16, payload: &[u8]) {
    let start = buf.len();
    buf.extend_from_slice(&magic);
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(payload);
    let crc = crc32_ieee(&buf[start..]);
    buf.extend_from_slice(&crc.to_le_bytes());
}

/// Canonical NCTE causal shard (bit-exact header with kr-ncomp-train).
#[derive(Debug, Clone)]
pub struct NcteShard {
    pub sample_kind: u16,
    pub feature_dim: usize,
    pub num_channels: usize,
    pub num_contexts: usize,
    pub features: Vec<f32>,
    pub targets: Vec<f32>,
    pub group_ids: Vec<i32>,
}

impl NcteShard {
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.targets.len();
        let rec_size = 2 + (self.feature_dim + 1) * 2;
        let mut buf = Vec::with_capacity(32 + n * rec_size);
        buf.extend_from_slice(&NCTE_MAGIC);
        buf.extend_from_slice(&NCTE_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.sample_kind.to_le_bytes());
        buf.extend_from_slice(&(n as u64).to_le_bytes());
        buf.extend_from_slice(&(self.feature_dim as u16).to_le_bytes());
        buf.extend_from_slice(&(self.num_channels as u16).to_le_bytes());
        buf.extend_from_slice(&(self.num_contexts as u16).to_le_bytes());
        buf.extend_from_slice(&[0u8; 10]); // pad to 32 bytes
        debug_assert_eq!(buf.len(), 32);

        let nc = self.num_contexts.max(1);
        for i in 0..n {
            let g = self.group_ids[i].max(0) as usize;
            let ch = (g / nc).min(255) as u8;
            let ctx = (g % nc).min(255) as u8;
            buf.push(ch);
            buf.push(ctx);
            let base = i * self.feature_dim;
            for d in 0..self.feature_dim {
                let v = self.features[base + d].round().clamp(-32768.0, 32767.0) as i16;
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let t = self.targets[i].round().clamp(-32768.0, 32767.0) as i16;
            buf.extend_from_slice(&t.to_le_bytes());
        }
        buf
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 32 || data[0..4] != NCTE_MAGIC {
            return Err("Invalid NCTE shard".to_string());
        }
        let sample_kind = u16::from_le_bytes([data[6], data[7]]);
        let num_samples = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let feature_dim = u16::from_le_bytes([data[16], data[17]]) as usize;
        let num_channels = u16::from_le_bytes([data[18], data[19]]) as usize;
        let num_contexts = u16::from_le_bytes([data[20], data[21]]) as usize;
        let rec_size = 2 + (feature_dim + 1) * 2;
        let n = num_samples.min((data.len() - 32) / rec_size.max(1));

        let mut features = Vec::with_capacity(n * feature_dim);
        let mut targets = Vec::with_capacity(n);
        let mut group_ids = Vec::with_capacity(n);
        let mut pos = 32usize;
        for _ in 0..n {
            let _ch = data[pos] as usize;
            let ctx = data[pos + 1] as usize;
            pos += 2;
            for _ in 0..feature_dim {
                let v = i16::from_le_bytes([data[pos], data[pos + 1]]);
                pos += 2;
                features.push(v as f32);
            }
            let targ = i16::from_le_bytes([data[pos], data[pos + 1]]);
            pos += 2;
            targets.push(targ as f32);
            let g = ctx.min(BINP_GROUPS - 1) as i32;
            group_ids.push(g);
        }
        Ok(Self {
            sample_kind,
            feature_dim,
            num_channels,
            num_contexts,
            features,
            targets,
            group_ids,
        })
    }

    pub fn num_groups(&self) -> usize {
        self.num_channels.max(1) * self.num_contexts.max(1)
    }
}

/// NCMB binary shard for GPU Neural Context-Mixer training (exact bit-level logits + target bit).
/// Header (24 bytes):
///   [0..4]   magic = "NCMB"
///   [4..6]   version = 1
///   [6..8]   domain_id (0=wasm, 1=js2wasm, 2=elf_pe, 3=bytecode)
///   [8..16]  num_samples (u64)
///   [16..20] num_models (u32, 6)
///   [20..24] num_ctxs (u32, 8)
/// Records: each sample is [ctx: u8][target_bit: u8][logits_q8: 6 x i16] = 14 bytes.
#[derive(Debug, Clone)]
pub struct NcmbShard {
    pub domain_id: u16,
    pub num_models: usize,
    pub num_ctxs: usize,
    pub logits: Vec<f32>,   // [N * num_models]
    pub targets: Vec<f32>,  // [N] in {0.0, 1.0}
    pub ctx_ids: Vec<i32>,  // [N] in 0..num_ctxs
}

impl NcmbShard {
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.targets.len();
        let mut buf = Vec::with_capacity(24 + n * (2 + self.num_models * 2));
        buf.extend_from_slice(&NCMB_MAGIC);
        buf.extend_from_slice(&NCMB_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.domain_id.to_le_bytes());
        buf.extend_from_slice(&(n as u64).to_le_bytes());
        buf.extend_from_slice(&(self.num_models as u32).to_le_bytes());
        buf.extend_from_slice(&(self.num_ctxs as u32).to_le_bytes());
        for i in 0..n {
            buf.push(self.ctx_ids[i].clamp(0, 255) as u8);
            buf.push(if self.targets[i] > 0.5 { 1 } else { 0 });
            let base = i * self.num_models;
            for m in 0..self.num_models {
                let q8 = (self.logits[base + m] * 256.0).round().clamp(-32768.0, 32767.0) as i16;
                buf.extend_from_slice(&q8.to_le_bytes());
            }
        }
        buf
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 24 || data[0..4] != NCMB_MAGIC {
            return Err("Invalid NCMB shard".to_string());
        }
        let domain_id = u16::from_le_bytes([data[6], data[7]]);
        let num_samples = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
        let num_models = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        let num_ctxs = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
        let rec_size = 2 + num_models * 2;
        let n = num_samples.min((data.len() - 24) / rec_size.max(1));

        let mut logits = Vec::with_capacity(n * num_models);
        let mut targets = Vec::with_capacity(n);
        let mut ctx_ids = Vec::with_capacity(n);
        let mut pos = 24usize;
        for _ in 0..n {
            let ctx = data[pos] as i32;
            let bit = if data[pos + 1] != 0 { 1.0f32 } else { 0.0f32 };
            pos += 2;
            for _ in 0..num_models {
                let q8 = i16::from_le_bytes([data[pos], data[pos + 1]]);
                pos += 2;
                logits.push((q8 as f32) / 256.0);
            }
            targets.push(bit);
            ctx_ids.push(ctx);
        }
        Ok(Self {
            domain_id,
            num_models,
            num_ctxs,
            logits,
            targets,
            ctx_ids,
        })
    }
}
