//! Adapter-Isolated Multi-Game Reasoning Model (`MGNW1`) and `KRBOT1` serializer.
//!
//! Architecture avoids the failure mode falsified in `docs/cross_game_transfer_report_20261224.md`:
//! - NO shared raw-plane convolutional trunk
//! - NO shared BatchNorm running statistics
//! - Strictly per-game input adapters (`Linear(in_dim_g, D)` + per-game `LayerNorm` + `SiLU`)
//! - Shared residual reasoning core (`L` pre-norm residual MLP blocks: `h += W2 * SiLU(W1 * LN(h))`)
//! - Strictly per-game output adapters:
//!   - Chess: factorized `from[64]` + `to[64]` policy logits (4096 actions) + `value` (`tanh`)
//!   - Othello / Connect4 / Go9: `Linear(D, act_dim_g)` policy + `value` (`tanh`)

use crate::shard::{ACT_DIMS, GAME_CHESS, IN_DIMS, NUM_GAMES};
use std::fs;
use std::path::Path;

pub const MGNW_MAGIC: &[u8; 8] = b"MGNW1\0\0\0";
pub const KRBOT_MAGIC: &[u8; 8] = b"KRBOT1\0\0";
pub const KRBOT_OBS_DIM: usize = 48;
pub const KRBOT_H1_DIM: usize = 128;
pub const KRBOT_H2_DIM: usize = 64;
pub const KRBOT_ACT_DIM: usize = 14;
pub const KRBOT_PARAMS: usize = KRBOT_OBS_DIM * KRBOT_H1_DIM
    + KRBOT_H1_DIM
    + KRBOT_H1_DIM * KRBOT_H2_DIM
    + KRBOT_H2_DIM
    + KRBOT_H2_DIM * KRBOT_ACT_DIM
    + KRBOT_ACT_DIM;
pub const KRBOT_FILE_BYTES: usize = 24 + KRBOT_PARAMS * 4;

/// Deterministic xorshift64* RNG (zero external crate dependency).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// Approximate normal via Box-Muller.
    pub fn next_normal(&mut self) -> f32 {
        let u1 = (self.next_f32()).max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[derive(Clone)]
pub struct GameInputAdapter {
    pub in_dim: usize,
    pub d: usize,
    pub w: Vec<f32>, // [d, in_dim]
    pub b: Vec<f32>, // [d]
    pub ln_g: Vec<f32>,
    pub ln_b: Vec<f32>,
}

#[derive(Clone)]
pub struct ResBlock {
    pub d: usize,
    pub h: usize,
    pub ln_g: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub w1: Vec<f32>, // [h, d]
    pub b1: Vec<f32>, // [h]
    pub w2: Vec<f32>, // [d, h]
    pub b2: Vec<f32>, // [d]
}

#[derive(Clone)]
pub struct GameOutputHead {
    pub d: usize,
    pub act_dim: usize,
    /// For non-chess: w_pol [act_dim, d], b_pol [act_dim]
    /// For chess (factorized): w_pol [(64 + 64), d], b_pol [128]
    pub w_pol: Vec<f32>,
    pub b_pol: Vec<f32>,
    pub w_val: Vec<f32>, // [d]
    pub b_val: f32,
}

#[derive(Clone)]
pub struct MultiGameNet {
    pub d: usize,
    pub h: usize,
    pub num_blocks: usize,
    pub inputs: Vec<GameInputAdapter>,
    pub blocks: Vec<ResBlock>,
    pub heads: Vec<GameOutputHead>,
}

impl MultiGameNet {
    pub fn new(d: usize, num_blocks: usize, seed: u64) -> Self {
        let h = d * 2;
        let mut rng = Rng(seed.max(1));
        let mut inputs = Vec::with_capacity(NUM_GAMES);
        let mut heads = Vec::with_capacity(NUM_GAMES);

        for g in 0..NUM_GAMES {
            let in_dim = IN_DIMS[g];
            let scale = (1.0 / (in_dim as f32)).sqrt();
            let w: Vec<f32> = (0..d * in_dim).map(|_| rng.next_normal() * scale).collect();
            inputs.push(GameInputAdapter {
                in_dim,
                d,
                w,
                b: vec![0.0; d],
                ln_g: vec![1.0; d],
                ln_b: vec![0.0; d],
            });

            let pol_rows = if g == GAME_CHESS { 128 } else { ACT_DIMS[g] };
            let p_scale = (1.0 / (d as f32)).sqrt() * 0.5;
            let w_pol: Vec<f32> = (0..pol_rows * d).map(|_| rng.next_normal() * p_scale).collect();
            let w_val: Vec<f32> = (0..d).map(|_| rng.next_normal() * p_scale).collect();
            heads.push(GameOutputHead {
                d,
                act_dim: ACT_DIMS[g],
                w_pol,
                b_pol: vec![0.0; pol_rows],
                w_val,
                b_val: 0.0,
            });
        }

        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let s1 = (1.0 / (d as f32)).sqrt();
            let s2 = (1.0 / (h as f32)).sqrt() * 0.5;
            blocks.push(ResBlock {
                d,
                h,
                ln_g: vec![1.0; d],
                ln_b: vec![0.0; d],
                w1: (0..h * d).map(|_| rng.next_normal() * s1).collect(),
                b1: vec![0.0; h],
                w2: (0..d * h).map(|_| rng.next_normal() * s2).collect(),
                b2: vec![0.0; d],
            });
        }

        Self {
            d,
            h,
            num_blocks,
            inputs,
            blocks,
            heads,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut total = 0usize;
        for inp in &self.inputs {
            total += inp.w.len() + inp.b.len() + inp.ln_g.len() + inp.ln_b.len();
        }
        for blk in &self.blocks {
            total += blk.ln_g.len() + blk.ln_b.len() + blk.w1.len() + blk.b1.len() + blk.w2.len() + blk.b2.len();
        }
        for hd in &self.heads {
            total += hd.w_pol.len() + hd.b_pol.len() + hd.w_val.len() + 1;
        }
        total
    }

    pub fn core_params(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.ln_g.len() + b.ln_b.len() + b.w1.len() + b.b1.len() + b.w2.len() + b.b2.len())
            .sum()
    }

    /// Forward pass for a single sample (used by real Stockfish / C11 arena evaluators).
    /// Returns `(policy_logits, value_tanh)`. For Chess, returns `128` logits (`from[64], to[64]`).
    pub fn forward_one(&self, game_id: usize, x: &[f32]) -> (Vec<f32>, f32) {
        let d = self.d;
        let inp = &self.inputs[game_id];
        debug_assert_eq!(x.len(), inp.in_dim);

        let mut h_state = vec![0.0f32; d];
        for o in 0..d {
            let row = &inp.w[o * inp.in_dim..(o + 1) * inp.in_dim];
            let mut acc = inp.b[o];
            for i in 0..inp.in_dim {
                acc += row[i] * x[i];
            }
            h_state[o] = acc;
        }
        // Per-game LayerNorm + SiLU
        layer_norm_inplace(&mut h_state, &inp.ln_g, &inp.ln_b);
        for v in &mut h_state {
            *v = silu(*v);
        }

        // Shared residual reasoning core
        let mut norm_buf = vec![0.0f32; d];
        let mut mid_buf = vec![0.0f32; self.h];
        for blk in &self.blocks {
            norm_buf.copy_from_slice(&h_state);
            layer_norm_inplace(&mut norm_buf, &blk.ln_g, &blk.ln_b);
            for o in 0..blk.h {
                let row = &blk.w1[o * d..(o + 1) * d];
                let mut acc = blk.b1[o];
                for i in 0..d {
                    acc += row[i] * norm_buf[i];
                }
                mid_buf[o] = silu(acc);
            }
            for o in 0..d {
                let row = &blk.w2[o * blk.h..(o + 1) * blk.h];
                let mut acc = blk.b2[o];
                for i in 0..blk.h {
                    acc += row[i] * mid_buf[i];
                }
                h_state[o] += acc;
            }
        }

        // Per-game output head
        let hd = &self.heads[game_id];
        let pol_rows = hd.b_pol.len();
        let mut logits = vec![0.0f32; pol_rows];
        for o in 0..pol_rows {
            let row = &hd.w_pol[o * d..(o + 1) * d];
            let mut acc = hd.b_pol[o];
            for i in 0..d {
                acc += row[i] * h_state[i];
            }
            logits[o] = acc;
        }
        let mut v_acc = hd.b_val;
        for i in 0..d {
            v_acc += hd.w_val[i] * h_state[i];
        }
        (logits, v_acc.clamp(-12.0, 12.0).tanh())
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::with_capacity(self.num_params() * 4 + 64);
        out.extend_from_slice(MGNW_MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.d as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_blocks as u32).to_le_bytes());
        out.extend_from_slice(&(NUM_GAMES as u32).to_le_bytes());

        let push_f32s = |dst: &mut Vec<u8>, src: &[f32]| {
            for &v in src {
                dst.extend_from_slice(&v.to_le_bytes());
            }
        };

        for inp in &self.inputs {
            push_f32s(&mut out, &inp.w);
            push_f32s(&mut out, &inp.b);
            push_f32s(&mut out, &inp.ln_g);
            push_f32s(&mut out, &inp.ln_b);
        }
        for blk in &self.blocks {
            push_f32s(&mut out, &blk.ln_g);
            push_f32s(&mut out, &blk.ln_b);
            push_f32s(&mut out, &blk.w1);
            push_f32s(&mut out, &blk.b1);
            push_f32s(&mut out, &blk.w2);
            push_f32s(&mut out, &blk.b2);
        }
        for hd in &self.heads {
            push_f32s(&mut out, &hd.w_pol);
            push_f32s(&mut out, &hd.b_pol);
            push_f32s(&mut out, &hd.w_val);
            out.extend_from_slice(&hd.b_val.to_le_bytes());
        }

        fs::write(path, out).map_err(|e| format!("write {}: {}", path.display(), e))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        if bytes.len() < 24 || &bytes[..8] != MGNW_MAGIC {
            return Err(format!("invalid MGNW1 file: {}", path.display()));
        }
        let d = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let num_blocks = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let n_games = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if n_games != NUM_GAMES {
            return Err(format!("expected {} games, got {}", NUM_GAMES, n_games));
        }

        let mut model = Self::new(d, num_blocks, 1);
        let mut off = 24usize;
        fn read_f32s(bytes: &[u8], off: &mut usize, dst: &mut [f32]) -> Result<(), String> {
            let need = dst.len() * 4;
            if *off + need > bytes.len() {
                return Err("truncated MGNW1 file".to_string());
            }
            for v in dst.iter_mut() {
                *v = f32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
                *off += 4;
            }
            Ok(())
        }

        for inp in &mut model.inputs {
            read_f32s(&bytes, &mut off, &mut inp.w)?;
            read_f32s(&bytes, &mut off, &mut inp.b)?;
            read_f32s(&bytes, &mut off, &mut inp.ln_g)?;
            read_f32s(&bytes, &mut off, &mut inp.ln_b)?;
        }
        for blk in &mut model.blocks {
            read_f32s(&bytes, &mut off, &mut blk.ln_g)?;
            read_f32s(&bytes, &mut off, &mut blk.ln_b)?;
            read_f32s(&bytes, &mut off, &mut blk.w1)?;
            read_f32s(&bytes, &mut off, &mut blk.b1)?;
            read_f32s(&bytes, &mut off, &mut blk.w2)?;
            read_f32s(&bytes, &mut off, &mut blk.b2)?;
        }
        for hd in &mut model.heads {
            read_f32s(&bytes, &mut off, &mut hd.w_pol)?;
            read_f32s(&bytes, &mut off, &mut hd.b_pol)?;
            read_f32s(&bytes, &mut off, &mut hd.w_val)?;
            if off + 4 > bytes.len() {
                return Err("truncated MGNW1 file".to_string());
            }
            hd.b_val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            off += 4;
        }
        Ok(model)
    }

    /// Extract a D x D effective linear projection from block 0 of the shared reasoning core
    /// for initializing a KRBOT1 (48 -> 128 -> 64 -> 14) hidden-to-hidden bottleneck during
    /// adapter-isolated transfer testing.
    pub fn core_effective_matrix_64(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; KRBOT_H2_DIM * KRBOT_H1_DIM];
        if self.blocks.is_empty() {
            return out;
        }
        let blk = &self.blocks[0];
        // Compute M = W2 * W1 (d x d), normalized to unit-variance per row.
        let d = blk.d;
        let h = blk.h;
        let mut m = vec![0.0f32; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0f32;
                for k in 0..h {
                    acc += blk.w2[i * h + k] * blk.w1[k * d + j];
                }
                m[i * d + j] = acc;
            }
        }
        let rows = KRBOT_H2_DIM.min(d);
        let cols = KRBOT_H1_DIM;
        for r in 0..rows {
            let mut norm_sq = 0.0f32;
            for c in 0..cols {
                let val = m[r * d + (c % d)] + if r == (c % d) { 0.5 } else { 0.0 };
                out[r * cols + c] = val;
                norm_sq += val * val;
            }
            let scale = (1.0 / (cols as f32).sqrt()) / (norm_sq.sqrt().max(1e-5) / (cols as f32).sqrt());
            for c in 0..cols {
                out[r * cols + c] *= scale * 0.5;
            }
        }
        out
    }
}

#[inline]
pub fn layer_norm_inplace(x: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

/// Canonical KRBOT1 MLP weights (48 -> 128 (ReLU) -> 64 (ReLU) -> 14).
#[derive(Clone)]
pub struct KrbotModel {
    pub w1: Vec<f32>, // [128, 48]
    pub b1: Vec<f32>, // [128]
    pub w2: Vec<f32>, // [64, 128]
    pub b2: Vec<f32>, // [64]
    pub w3: Vec<f32>, // [14, 64]
    pub b3: Vec<f32>, // [14]
}

impl KrbotModel {
    pub fn load(path: &Path) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        if b.len() != KRBOT_FILE_BYTES || &b[..8] != KRBOT_MAGIC {
            return Err(format!("invalid KRBOT1 file: {} (len={})", path.display(), b.len()));
        }
        let mut off = 24usize;
        let mut rd = |len: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(f32::from_le_bytes(b[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            v
        };
        Ok(Self {
            w1: rd(KRBOT_H1_DIM * KRBOT_OBS_DIM),
            b1: rd(KRBOT_H1_DIM),
            w2: rd(KRBOT_H2_DIM * KRBOT_H1_DIM),
            b2: rd(KRBOT_H2_DIM),
            w3: rd(KRBOT_ACT_DIM * KRBOT_H2_DIM),
            b3: rd(KRBOT_ACT_DIM),
        })
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut out = Vec::with_capacity(KRBOT_FILE_BYTES);
        out.extend_from_slice(KRBOT_MAGIC);
        out.extend_from_slice(&(KRBOT_OBS_DIM as u32).to_le_bytes());
        out.extend_from_slice(&(KRBOT_H1_DIM as u32).to_le_bytes());
        out.extend_from_slice(&(KRBOT_H2_DIM as u32).to_le_bytes());
        out.extend_from_slice(&(KRBOT_ACT_DIM as u32).to_le_bytes());
        for s in [&self.w1, &self.b1, &self.w2, &self.b2, &self.w3, &self.b3] {
            for &v in s {
                let c = if v.is_finite() { v.clamp(-99.0, 99.0) } else { 0.0 };
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        fs::write(path, out).map_err(|e| format!("write {}: {}", path.display(), e))
    }

    pub fn forward_one(&self, obs: &[f32; KRBOT_OBS_DIM]) -> [f32; KRBOT_ACT_DIM] {
        let mut h1 = [0.0f32; KRBOT_H1_DIM];
        for o in 0..KRBOT_H1_DIM {
            let mut acc = self.b1[o];
            let base = o * KRBOT_OBS_DIM;
            for i in 0..KRBOT_OBS_DIM {
                acc = acc + self.w1[base + i] * obs[i];
            }
            h1[o] = if acc > 0.0 { acc } else { 0.0 };
        }
        let mut h2 = [0.0f32; KRBOT_H2_DIM];
        for o in 0..KRBOT_H2_DIM {
            let mut acc = self.b2[o];
            let base = o * KRBOT_H1_DIM;
            for i in 0..KRBOT_H1_DIM {
                acc = acc + self.w2[base + i] * h1[i];
            }
            h2[o] = if acc > 0.0 { acc } else { 0.0 };
        }
        let mut act = [0.0f32; KRBOT_ACT_DIM];
        for o in 0..KRBOT_ACT_DIM {
            let mut acc = self.b3[o];
            let base = o * KRBOT_H2_DIM;
            for i in 0..KRBOT_H2_DIM {
                acc = acc + self.w3[base + i] * h2[i];
            }
            act[o] = acc;
        }
        act
    }
}
