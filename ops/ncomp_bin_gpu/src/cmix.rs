//! 6-model online bit-level probability estimator + Q12 Neural Logistic Context Mixer
//! + exact 32-bit binary arithmetic range coder (100% deterministic, bit-exact round-trip).
//!
//! The 6 complementary bit models per byte stream:
//!   M0: Order-0 (current byte bit prefix, 256 states)
//!   M1: Order-1 (prev1 byte + bit prefix, 65,536 states)
//!   M2: Order-2 (hash(prev2, prev1) + bit prefix, 262,144 states)
//!   M3: Order-3 (hash(prev3, prev2, prev1) + bit prefix, 524,288 states)
//!   M4: Order-4 (hash(prev4..prev1) + bit prefix, 524,288 states)
//!   M5: Match predictor (4-byte context hash -> predicts next bit of matched byte)
//!
//! Context bucket `ctx in 0..8`:
//!   ctx = ((match_len > 0) as usize) * 4 + (bit_pos >> 1)
//!
//! Mixing formula (exact Q12 integer fixed-point):
//!   z_q12 = bias_q12[ctx] + sum_{k=0..5} (w_q12[ctx][k] * logit_q8[k]) >> 8
//!   p = sigmoid_q12(z_q12) in [1, 4095]

use crate::blob::{CMIX_CTXS, CMIX_MODELS};

const M2_MASK: usize = (1 << 18) - 1;
const M3_MASK: usize = (1 << 19) - 1;
const M4_MASK: usize = (1 << 19) - 1;
const MATCH_HASH_MASK: usize = (1 << 17) - 1;

/// Lookup tables for fast, exact deterministic stretch (logit) and squash (sigmoid).
struct MathTables {
    /// logit_q8[p_u12] for p_u12 in 0..4096: round(ln(p/(1-p)) * 256)
    stretch_q8: [i16; 4096],
    /// squash_u12[idx] for z_q8 in -2048..2048 (offset +2048): round(4096 / (1 + exp(-z)))
    squash_u12: [u16; 4096],
}

impl MathTables {
    fn new() -> Self {
        let mut stretch_q8 = [0i16; 4096];
        for i in 0..4096 {
            let p = ((i as f64) + 0.5) / 4096.0;
            let logit = (p / (1.0 - p)).ln();
            stretch_q8[i] = (logit * 256.0).round().clamp(-2047.0, 2047.0) as i16;
        }
        let mut squash_u12 = [2048u16; 4096];
        for i in 0..4096 {
            let z = ((i as f64) - 2048.0) / 256.0;
            let s = 1.0 / (1.0 + (-z).exp());
            squash_u12[i] = (s * 4096.0).round().clamp(1.0, 4095.0) as u16;
        }
        Self {
            stretch_q8,
            squash_u12,
        }
    }

    #[inline(always)]
    fn stretch(&self, p_u12: u16) -> i32 {
        self.stretch_q8[(p_u12 as usize).min(4095)] as i32
    }

    #[inline(always)]
    fn squash(&self, z_q8: i32) -> u16 {
        let idx = (z_q8 + 2048).clamp(0, 4095) as usize;
        self.squash_u12[idx]
    }
}

/// Adaptive bit probability state stored in u16:
/// upper 12 bits = p1 in [1..4095], lower 4 bits = count/rate shift (0..15).
#[inline(always)]
fn state_prob(st: u16) -> u16 {
    (st >> 4).clamp(1, 4095)
}

#[inline(always)]
fn state_update(st: &mut u16, bit: u8, min_rate: u32) {
    let mut p = (*st >> 4) as i32;
    let mut cnt = (*st & 0x0F) as u32;
    let rate = (cnt.min(6) + min_rate).min(7);
    let target = if bit != 0 { 4095 } else { 1 };
    p += (target - p) >> rate;
    p = p.clamp(1, 4095);
    if cnt < 15 {
        cnt += 1;
    }
    *st = ((p as u16) << 4) | (cnt as u16);
}

#[inline(always)]
fn fnv_hash2(a: u8, b: u8) -> usize {
    let mut h: u32 = 2166136261;
    h = (h ^ (a as u32)).wrapping_mul(16777619);
    h = (h ^ (b as u32)).wrapping_mul(16777619);
    h as usize
}

#[inline(always)]
fn fnv_hash3(a: u8, b: u8, c: u8) -> usize {
    let mut h: u32 = 2166136261;
    h = (h ^ (a as u32)).wrapping_mul(16777619);
    h = (h ^ (b as u32)).wrapping_mul(16777619);
    h = (h ^ (c as u32)).wrapping_mul(16777619);
    h as usize
}

#[inline(always)]
fn fnv_hash4(a: u8, b: u8, c: u8, d: u8) -> usize {
    let mut h: u32 = 2166136261;
    h = (h ^ (a as u32)).wrapping_mul(16777619);
    h = (h ^ (b as u32)).wrapping_mul(16777619);
    h = (h ^ (c as u32)).wrapping_mul(16777619);
    h = (h ^ (d as u32)).wrapping_mul(16777619);
    h as usize
}

struct PredictorState {
    m0: Vec<u16>,
    m1: Vec<u16>,
    m2: Vec<u16>,
    m3: Vec<u16>,
    m4: Vec<u16>,
    match_ht: Vec<u32>,
    history: Vec<u8>,
    match_pos: usize,
    match_len: usize,
    b1: u8,
    b2: u8,
    b3: u8,
    b4: u8,
    h2: usize,
    h3: usize,
    h4: usize,
    tables: MathTables,
}

impl PredictorState {
    fn new(cap: usize) -> Self {
        let init_st = 2048u16 << 4;
        Self {
            m0: vec![init_st; 256],
            m1: vec![init_st; 65536],
            m2: vec![init_st; M2_MASK + 1],
            m3: vec![init_st; M3_MASK + 1],
            m4: vec![init_st; M4_MASK + 1],
            match_ht: vec![u32::MAX; MATCH_HASH_MASK + 1],
            history: Vec::with_capacity(cap.min(1 << 22)),
            match_pos: 0,
            match_len: 0,
            b1: 0,
            b2: 0,
            b3: 0,
            b4: 0,
            h2: fnv_hash2(0, 0) << 8,
            h3: fnv_hash3(0, 0, 0) << 8,
            h4: fnv_hash4(0, 0, 0, 0) << 8,
            tables: MathTables::new(),
        }
    }

    #[inline(always)]
    fn begin_byte(&mut self) {
        let h4 = (self.h4 >> 8) & MATCH_HASH_MASK;
        if self.match_len > 0 {
            if self.match_pos >= self.history.len() {
                self.match_len = 0;
            }
        }
        if self.match_len == 0 && self.history.len() >= 4 {
            let prev = self.match_ht[h4];
            if prev != u32::MAX && (prev as usize) < self.history.len() {
                self.match_pos = prev as usize;
                self.match_len = 1;
            }
        }
        if self.history.len() >= 4 {
            self.match_ht[h4] = self.history.len() as u32;
        }
    }

    #[inline(always)]
    fn predict_bit(
        &self,
        c0: usize,
        bit_pos: usize,
        weights_q12: &[[i16; CMIX_MODELS]; CMIX_CTXS],
        bias_q12: &[i16; CMIX_CTXS],
    ) -> (u16, usize, [i32; CMIX_MODELS]) {
        let i0 = c0 & 0xFF;
        let i1 = ((self.b1 as usize) << 8) | i0;
        let i2 = (self.h2 ^ i0) & M2_MASK;
        let i3 = (self.h3 ^ i0) & M3_MASK;
        let i4 = (self.h4 ^ i0) & M4_MASK;

        let p0 = state_prob(self.m0[i0]);
        let p1 = state_prob(self.m1[i1]);
        let p2 = state_prob(self.m2[i2]);
        let p3 = state_prob(self.m3[i3]);
        let p4 = state_prob(self.m4[i4]);

        // Match model probability
        let p5 = if self.match_len > 0 && self.match_pos < self.history.len() {
            let expected_byte = self.history[self.match_pos];
            // Check prefix matches c0
            let expected_prefix = (1usize << bit_pos) | ((expected_byte as usize) >> (8 - bit_pos));
            if expected_prefix == c0 {
                let expected_bit = (expected_byte >> (7 - bit_pos)) & 1;
                let conf = (self.match_len.min(16) as u16) * 180;
                if expected_bit != 0 {
                    (2048 + conf).min(4060)
                } else {
                    2048u16.saturating_sub(conf).max(36)
                }
            } else {
                2048
            }
        } else {
            2048
        };

        let logits = [
            self.tables.stretch(p0),
            self.tables.stretch(p1),
            self.tables.stretch(p2),
            self.tables.stretch(p3),
            self.tables.stretch(p4),
            self.tables.stretch(p5),
        ];

        let ctx = ((self.match_len > 0) as usize) * 4 + (bit_pos >> 1);
        let w = &weights_q12[ctx];
        // z_q8 = (bias_q12 >> 4) + sum_k (w_q12[k] * logits_q8[k]) >> 12
        let mut acc: i64 = (bias_q12[ctx] as i64) << 8;
        for k in 0..CMIX_MODELS {
            acc += (w[k] as i64) * (logits[k] as i64);
        }
        let z_q8 = (acc >> 12) as i32;
        let pmix = self.tables.squash(z_q8);
        (pmix, ctx, logits)
    }

    #[inline(always)]
    fn update_bit(&mut self, c0: usize, bit: u8) {
        let i0 = c0 & 0xFF;
        let i1 = ((self.b1 as usize) << 8) | i0;
        let i2 = (self.h2 ^ i0) & M2_MASK;
        let i3 = (self.h3 ^ i0) & M3_MASK;
        let i4 = (self.h4 ^ i0) & M4_MASK;

        state_update(&mut self.m0[i0], bit, 2);
        state_update(&mut self.m1[i1], bit, 2);
        state_update(&mut self.m2[i2], bit, 1);
        state_update(&mut self.m3[i3], bit, 1);
        state_update(&mut self.m4[i4], bit, 1);
    }

    #[inline(always)]
    fn finish_byte(&mut self, byte: u8) {
        if self.match_len > 0 && self.match_pos < self.history.len() {
            if self.history[self.match_pos] == byte {
                self.match_pos += 1;
                self.match_len = (self.match_len + 1).min(64);
            } else {
                self.match_len = 0;
            }
        }
        self.history.push(byte);
        self.b4 = self.b3;
        self.b3 = self.b2;
        self.b2 = self.b1;
        self.b1 = byte;
        self.h2 = fnv_hash2(self.b2, self.b1) << 8;
        self.h3 = fnv_hash3(self.b3, self.b2, self.b1) << 8;
        self.h4 = fnv_hash4(self.b4, self.b3, self.b2, self.b1) << 8;
    }
}

/// Binary arithmetic range encoder (32-bit carryless).
struct RangeEncoder {
    low: u32,
    high: u32,
    out: Vec<u8>,
}

impl RangeEncoder {
    fn new(cap: usize) -> Self {
        Self {
            low: 0,
            high: 0xFFFF_FFFF,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn encode_bit(&mut self, p1_u12: u16, bit: u8) {
        let p = (p1_u12 as u64).clamp(1, 4095);
        let range = (self.high as u64) - (self.low as u64);
        let mid = self.low + (((range * p) >> 12) as u32);
        if bit != 0 {
            self.high = mid;
        } else {
            self.low = mid.wrapping_add(1);
        }
        while ((self.low ^ self.high) & 0xFF00_0000) == 0 {
            self.out.push((self.high >> 24) as u8);
            self.low <<= 8;
            self.high = (self.high << 8) | 0xFF;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 {
            self.out.push((self.low >> 24) as u8);
            self.low <<= 8;
        }
        self.out
    }
}

struct RangeDecoder<'a> {
    low: u32,
    high: u32,
    code: u32,
    inp: &'a [u8],
    pos: usize,
}

impl<'a> RangeDecoder<'a> {
    fn new(inp: &'a [u8]) -> Self {
        let mut code: u32 = 0;
        let mut pos = 0;
        for _ in 0..4 {
            let b = if pos < inp.len() { inp[pos] } else { 0 };
            pos += 1;
            code = (code << 8) | (b as u32);
        }
        Self {
            low: 0,
            high: 0xFFFF_FFFF,
            code,
            inp,
            pos,
        }
    }

    #[inline(always)]
    fn decode_bit(&mut self, p1_u12: u16) -> u8 {
        let p = (p1_u12 as u64).clamp(1, 4095);
        let range = (self.high as u64) - (self.low as u64);
        let mid = self.low + (((range * p) >> 12) as u32);
        let bit = if self.code <= mid {
            self.high = mid;
            1u8
        } else {
            self.low = mid.wrapping_add(1);
            0u8
        };
        while ((self.low ^ self.high) & 0xFF00_0000) == 0 {
            self.low <<= 8;
            self.high = (self.high << 8) | 0xFF;
            let b = if self.pos < self.inp.len() { self.inp[self.pos] } else { 0 };
            self.pos += 1;
            self.code = (self.code << 8) | (b as u32);
        }
        bit
    }
}

/// Compress a byte slice using the 6-model Q12 Neural Context Mixer + Range Coder.
pub fn cmix_compress(
    data: &[u8],
    weights_q12: &[[i16; CMIX_MODELS]; CMIX_CTXS],
    bias_q12: &[i16; CMIX_CTXS],
) -> Vec<u8> {
    let mut pred = PredictorState::new(data.len());
    let mut enc = RangeEncoder::new(data.len() / 2 + 16);
    for &byte in data {
        pred.begin_byte();
        let mut c0 = 1usize;
        for bit_pos in 0..8 {
            let bit = (byte >> (7 - bit_pos)) & 1;
            let (pmix, _, _) = pred.predict_bit(c0, bit_pos, weights_q12, bias_q12);
            enc.encode_bit(pmix, bit);
            pred.update_bit(c0, bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        pred.finish_byte(byte);
    }
    enc.finish()
}

/// Decompress a byte slice compressed by `cmix_compress` (100% bit-exact).
pub fn cmix_decompress(
    compressed: &[u8],
    orig_len: usize,
    weights_q12: &[[i16; CMIX_MODELS]; CMIX_CTXS],
    bias_q12: &[i16; CMIX_CTXS],
) -> Vec<u8> {
    let mut pred = PredictorState::new(orig_len);
    let mut dec = RangeDecoder::new(compressed);
    let mut out = Vec::with_capacity(orig_len);
    for _ in 0..orig_len {
        pred.begin_byte();
        let mut c0 = 1usize;
        for bit_pos in 0..8 {
            let (pmix, _, _) = pred.predict_bit(c0, bit_pos, weights_q12, bias_q12);
            let bit = dec.decode_bit(pmix);
            pred.update_bit(c0, bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        let byte = (c0 & 0xFF) as u8;
        pred.finish_byte(byte);
        out.push(byte);
    }
    out
}

/// Extract NCMB training samples (logits[6], target_bit, ctx) from a byte stream
/// for GPU Neural Context-Mixer training on Colab L4.
pub fn extract_cmix_samples(
    data: &[u8],
    max_samples: usize,
    stride_bytes: usize,
    out_logits: &mut Vec<f32>,
    out_targets: &mut Vec<f32>,
    out_ctxs: &mut Vec<i32>,
) {
    let dummy_w = [[683i16; CMIX_MODELS]; CMIX_CTXS];
    let dummy_b = [0i16; CMIX_CTXS];
    let mut pred = PredictorState::new(data.len());
    let stride = stride_bytes.max(1);
    for (idx, &byte) in data.iter().enumerate() {
        pred.begin_byte();
        let take = (idx % stride == 0) && out_targets.len() + 8 <= max_samples;
        let mut c0 = 1usize;
        for bit_pos in 0..8 {
            let bit = (byte >> (7 - bit_pos)) & 1;
            if take {
                let (_, ctx, logits_q8) = pred.predict_bit(c0, bit_pos, &dummy_w, &dummy_b);
                for k in 0..CMIX_MODELS {
                    out_logits.push((logits_q8[k] as f32) / 256.0);
                }
                out_targets.push(bit as f32);
                out_ctxs.push(ctx as i32);
            }
            pred.update_bit(c0, bit);
            c0 = (c0 << 1) | (bit as usize);
        }
        pred.finish_byte(byte);
        if out_targets.len() >= max_samples {
            break;
        }
    }
}
