//! Pure-Rust binary shard loaders and writers for:
//! - Chess.com BGSHARD1 (game_id=0, ENCODING_BITBOARD64, 168-byte records)
//! - Stockfish-distilled Chess SFDIST1 (18x u64 bitboards + SF best move + cp + game value)
//! - C11 bg_harness BGSHARD1 (othello=2, connect4=3, go9=4, float32 planes + soft MCTS policy)
//! - Krunker KROB1 (48-dim obs + 14-dim teacher raw action)

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

pub const GAME_CHESS: usize = 0;
pub const GAME_OTHELLO: usize = 1;
pub const GAME_CONNECT4: usize = 2;
pub const GAME_GO9: usize = 3;
pub const NUM_GAMES: usize = 4;

pub const CHESS_IN_DIM: usize = 18 * 8 * 8; // 1152
pub const OTHELLO_IN_DIM: usize = 4 * 8 * 8; // 256
pub const CONNECT4_IN_DIM: usize = 3 * 6 * 7; // 126
pub const GO9_IN_DIM: usize = 6 * 9 * 9; // 486

pub const CHESS_ACT_DIM: usize = 4096;
pub const OTHELLO_ACT_DIM: usize = 65;
pub const CONNECT4_ACT_DIM: usize = 7;
pub const GO9_ACT_DIM: usize = 82;

pub const IN_DIMS: [usize; NUM_GAMES] = [
    CHESS_IN_DIM,
    OTHELLO_IN_DIM,
    CONNECT4_IN_DIM,
    GO9_IN_DIM,
];
pub const ACT_DIMS: [usize; NUM_GAMES] = [
    CHESS_ACT_DIM,
    OTHELLO_ACT_DIM,
    CONNECT4_ACT_DIM,
    GO9_ACT_DIM,
];

pub fn game_name(g: usize) -> &'static str {
    match g {
        GAME_CHESS => "chess",
        GAME_OTHELLO => "othello",
        GAME_CONNECT4 => "connect4",
        GAME_GO9 => "go9",
        _ => "unknown",
    }
}

/// Compact unified in-memory dataset for one game.
pub struct GameDataset {
    pub game_id: usize,
    pub in_dim: usize,
    pub act_dim: usize,
    pub n_samples: usize,
    /// Row-major [n_samples, in_dim]
    pub features: Vec<f32>,
    /// Hard policy target index (used for Chess and SFDIST1; -1 if soft)
    pub hard_targets: Vec<i32>,
    /// Soft policy target [n_samples, act_dim] (empty if hard-only)
    pub soft_targets: Vec<f32>,
    /// Value target in [-1.0, 1.0]
    pub values: Vec<f32>,
}

/// Expand 18x uint64 bitboards into canonical 1152 float32 planes.
#[inline]
pub fn expand_bitboards_18(planes: &[u64; 18], out: &mut [f32]) {
    debug_assert_eq!(out.len(), CHESS_IN_DIM);
    for p in 0..18 {
        let bb = planes[p];
        let base = p * 64;
        for sq in 0..64 {
            out[base + sq] = if ((bb >> sq) & 1) != 0 { 1.0 } else { 0.0 };
        }
    }
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_i16_le(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Load Chess.com BGSHARD1 (`game_id=0`, `encoding=1`, 168-byte records).
pub fn load_chess_bgshard(path: &Path, max_samples: usize) -> Result<GameDataset, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = [0u8; 64];
    f.read_exact(&mut hdr)
        .map_err(|e| format!("read header {}: {}", path.display(), e))?;
    if &hdr[..8] != b"BGSHARD1" {
        return Err(format!("bad magic in {}", path.display()));
    }
    let game_id = read_u32_le(&hdr, 12);
    let num_planes = read_u32_le(&hdr, 16);
    let encoding = read_u32_le(&hdr, 32);
    let record_bytes = read_u32_le(&hdr, 36) as usize;
    let num_records = read_u64_le(&hdr, 40) as usize;
    if game_id != 0 || num_planes != 18 || encoding != 1 || record_bytes != 168 {
        return Err(format!(
            "unexpected chess bgshard header in {}: gid={} planes={} enc={} rec_b={}",
            path.display(),
            game_id,
            num_planes,
            encoding,
            record_bytes
        ));
    }

    let n = num_records.min(max_samples);
    let mut features = vec![0.0f32; n * CHESS_IN_DIM];
    let mut hard_targets = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);

    let mut buf = vec![0u8; record_bytes];
    let mut planes = [0u64; 18];
    for i in 0..n {
        f.read_exact(&mut buf)
            .map_err(|e| format!("read rec {}: {}", i, e))?;
        for p in 0..18 {
            planes[p] = read_u64_le(&buf, p * 8);
        }
        expand_bitboards_18(&planes, &mut features[i * CHESS_IN_DIM..(i + 1) * CHESS_IN_DIM]);
        let target = read_u16_le(&buf, 144) as i32;
        let val = read_f32_le(&buf, 148).clamp(-1.0, 1.0);
        hard_targets.push(target.clamp(0, (CHESS_ACT_DIM - 1) as i32));
        values.push(if val.is_finite() { val } else { 0.0 });
    }

    Ok(GameDataset {
        game_id: GAME_CHESS,
        in_dim: CHESS_IN_DIM,
        act_dim: CHESS_ACT_DIM,
        n_samples: n,
        features,
        hard_targets,
        soft_targets: Vec::new(),
        values,
    })
}

/// Stockfish-distilled Chess shard format `SFDIST1`.
/// Header (32 bytes):
///   magic "SFDIST1\0" (8) | version u32 (1) | num_records u32 | sf_depth u32 | reserved [u32;3]
/// Record (160 bytes):
///   planes [u64; 18] (144) | sf_best_move u16 | sf_cp_clamped i16 | sf_value f32 | game_outcome f32 | pad u32
pub const SFDIST_MAGIC: &[u8; 8] = b"SFDIST1\0";
pub const SFDIST_REC_BYTES: usize = 160;

#[derive(Clone, Copy)]
pub struct SfDistRecord {
    pub planes: [u64; 18],
    pub sf_best_move: u16, // canonical from*64 + to
    pub sf_cp: i16,
    pub sf_value: f32,     // tanh(cp / 400.0)
    pub game_outcome: f32, // [-1, 1]
}

pub fn write_sfdist(path: &Path, sf_depth: u32, records: &[SfDistRecord]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    w.write_all(SFDIST_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&1u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(records.len() as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&sf_depth.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&[0u8; 12]).map_err(|e| e.to_string())?;
    for r in records {
        for p in 0..18 {
            w.write_all(&r.planes[p].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        w.write_all(&r.sf_best_move.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&r.sf_cp.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&r.sf_value.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&r.game_outcome.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_sfdist(path: &Path, max_samples: usize, blend_outcome: f32) -> Result<GameDataset, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr)
        .map_err(|e| format!("read header {}: {}", path.display(), e))?;
    if &hdr[..8] != SFDIST_MAGIC {
        return Err(format!("bad SFDIST1 magic in {}", path.display()));
    }
    let num_records = read_u32_le(&hdr, 12) as usize;
    let n = num_records.min(max_samples);

    let mut features = vec![0.0f32; n * CHESS_IN_DIM];
    let mut hard_targets = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);

    let mut buf = [0u8; SFDIST_REC_BYTES];
    let mut planes = [0u64; 18];
    for i in 0..n {
        f.read_exact(&mut buf).map_err(|e| format!("rec {}: {}", i, e))?;
        for p in 0..18 {
            planes[p] = read_u64_le(&buf, p * 8);
        }
        expand_bitboards_18(&planes, &mut features[i * CHESS_IN_DIM..(i + 1) * CHESS_IN_DIM]);
        let mv = read_u16_le(&buf, 144) as i32;
        let _cp = read_i16_le(&buf, 146);
        let sf_val = read_f32_le(&buf, 148).clamp(-1.0, 1.0);
        let out_val = read_f32_le(&buf, 152).clamp(-1.0, 1.0);
        let target_val = (1.0 - blend_outcome) * sf_val + blend_outcome * out_val;
        hard_targets.push(mv.clamp(0, (CHESS_ACT_DIM - 1) as i32));
        values.push(if target_val.is_finite() { target_val } else { 0.0 });
    }

    Ok(GameDataset {
        game_id: GAME_CHESS,
        in_dim: CHESS_IN_DIM,
        act_dim: CHESS_ACT_DIM,
        n_samples: n,
        features,
        hard_targets,
        soft_targets: Vec::new(),
        values,
    })
}

/// Load C11 `bg_harness` BGSHARD1 (othello=2, connect4=3, go9=4).
pub fn load_c11_bgshard(path: &Path, max_samples: usize) -> Result<GameDataset, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = [0u8; 64];
    f.read_exact(&mut hdr)
        .map_err(|e| format!("read header {}: {}", path.display(), e))?;
    if &hdr[..8] != b"BGSHARD1" {
        return Err(format!("bad magic in {}", path.display()));
    }
    let raw_gid = read_u32_le(&hdr, 12);
    let num_planes = read_u32_le(&hdr, 16) as usize;
    let rows = read_u32_le(&hdr, 20) as usize;
    let cols = read_u32_le(&hdr, 24) as usize;
    let max_actions = read_u32_le(&hdr, 28) as usize;
    let num_samples = read_u32_le(&hdr, 32) as usize;
    let stride = read_u32_le(&hdr, 40) as usize;

    let game_id = match raw_gid {
        2 => GAME_OTHELLO,
        3 => GAME_CONNECT4,
        4 => GAME_GO9,
        _ => return Err(format!("unsupported C11 bgshard game_id={} in {}", raw_gid, path.display())),
    };
    let in_dim = num_planes * rows * cols;
    let mask_bytes = (max_actions + 3) & !3;
    let planes_bytes = in_dim * 4;
    let policy_off = 24 + planes_bytes + mask_bytes;

    let n = num_samples.min(max_samples);
    let mut features = vec![0.0f32; n * in_dim];
    let mut soft_targets = vec![0.0f32; n * max_actions];
    let mut hard_targets = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);

    let mut rec = vec![0u8; stride];
    for i in 0..n {
        f.read_exact(&mut rec)
            .map_err(|e| format!("read sample {}: {}", i, e))?;
        let outcome = read_f32_le(&rec, 8).clamp(-1.0, 1.0);
        let chosen = read_i32_le(&rec, 12).clamp(0, (max_actions - 1) as i32);
        for d in 0..in_dim {
            features[i * in_dim + d] = read_f32_le(&rec, 24 + d * 4);
        }
        let mut sum = 0.0f32;
        for a in 0..max_actions {
            let p = read_f32_le(&rec, policy_off + a * 4).max(0.0);
            soft_targets[i * max_actions + a] = p;
            sum += p;
        }
        if sum > 1e-6 {
            let inv = 1.0 / sum;
            for a in 0..max_actions {
                soft_targets[i * max_actions + a] *= inv;
            }
        } else {
            soft_targets[i * max_actions + chosen as usize] = 1.0;
        }
        hard_targets.push(chosen);
        values.push(if outcome.is_finite() { outcome } else { 0.0 });
    }

    Ok(GameDataset {
        game_id,
        in_dim,
        act_dim: max_actions,
        n_samples: n,
        features,
        hard_targets,
        soft_targets,
        values,
    })
}

/// Decode AlphaZero 4672 chess action -> canonical `from * 64 + to` (0..4095).
pub fn decode_az4672_to_from_to(action: u32) -> i32 {
    if action >= 4672 {
        return 0;
    }
    let from = (action / 73) as i32;
    let plane = (action % 73) as i32;
    let fr = from >> 3;
    let ff = from & 7;
    let (dr, df) = if plane < 56 {
        let dir = plane / 7;
        let dist = (plane % 7) + 1;
        match dir {
            0 => (dist, 0),
            1 => (dist, dist),
            2 => (0, dist),
            3 => (-dist, dist),
            4 => (-dist, 0),
            5 => (-dist, -dist),
            6 => (0, -dist),
            _ => (dist, -dist),
        }
    } else if plane < 64 {
        const KDR: [i32; 8] = [2, 1, -1, -2, -2, -1, 1, 2];
        const KDF: [i32; 8] = [1, 2, 2, 1, -1, -2, -2, -1];
        let k = (plane - 56) as usize;
        (KDR[k], KDF[k])
    } else {
        let d_idx = (plane - 64) % 3;
        let df = match d_idx {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let dr = if fr == 6 { 1 } else { -1 };
        (dr, df)
    };
    let tr = (fr + dr).clamp(0, 7);
    let tf = (ff + df).clamp(0, 7);
    let to = tr * 8 + tf;
    (from * 64 + to).clamp(0, 4095)
}

/// Load a paired `sf_arena.c` Chess `BGSHARD1` + `SFEVAL1` sidecar shard.
/// Uses real Stockfish 17.1 PV best move (`sf_best_action`) and cp-scaled value `tanh(sf_cp / 400.0)`
/// blended with game outcome (`blend_outcome`).
pub fn load_sf_arena_chess_pair(
    bg_path: &Path,
    ev_path: &Path,
    blend_outcome: f32,
) -> Result<(GameDataset, GameDataset), String> {
    let mut fb = File::open(bg_path).map_err(|e| format!("open {}: {}", bg_path.display(), e))?;
    let mut hdr = [0u8; 32];
    fb.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..8] != b"BGSHARD1" {
        return Err(format!("bad BGSHARD1 magic in {}", bg_path.display()));
    }
    let num_records = read_u32_le(&hdr, 28) as usize;

    let ev_bytes = std::fs::read(ev_path).map_err(|e| format!("read {}: {}", ev_path.display(), e))?;
    if ev_bytes.len() < 24 || &ev_bytes[..8] != b"SFEVAL1\0" {
        return Err(format!("bad SFEVAL1 magic in {}", ev_path.display()));
    }
    let ev_count = read_u32_le(&ev_bytes, 12) as usize;
    let ev_rec_sz = read_u32_le(&ev_bytes, 16) as usize;
    let count = num_records.min(ev_count);

    let mut tr = GameDataset {
        game_id: GAME_CHESS,
        in_dim: CHESS_IN_DIM,
        act_dim: CHESS_ACT_DIM,
        n_samples: 0,
        features: Vec::new(),
        hard_targets: Vec::new(),
        soft_targets: Vec::new(),
        values: Vec::new(),
    };
    let mut va = GameDataset {
        game_id: GAME_CHESS,
        in_dim: CHESS_IN_DIM,
        act_dim: CHESS_ACT_DIM,
        n_samples: 0,
        features: Vec::new(),
        hard_targets: Vec::new(),
        soft_targets: Vec::new(),
        values: Vec::new(),
    };

    let mut rhdr = [0u8; 744];
    let mut planes = [0u64; 18];
    let mut fbuf = [0.0f32; CHESS_IN_DIM];
    for i in 0..count {
        fb.read_exact(&mut rhdr).map_err(|e| format!("bg rec {}: {}", i, e))?;
        let num_policy = read_u16_le(&rhdr, 6) as usize;
        let game_val = read_f32_le(&rhdr, 8).clamp(-1.0, 1.0);
        for p in 0..18 {
            planes[p] = read_u64_le(&rhdr, 16 + p * 8);
        }
        let mut pol_bytes = vec![0u8; num_policy * 8];
        if !pol_bytes.is_empty() {
            fb.read_exact(&mut pol_bytes).map_err(|e| format!("pol {}: {}", i, e))?;
        }
        let bg_action = if num_policy > 0 { read_u32_le(&pol_bytes, 0) } else { 0 };

        let eoff = 24 + i * ev_rec_sz;
        let sf_cp = read_i32_le(&ev_bytes, eoff + 8);
        let sf_action = read_u32_le(&ev_bytes, eoff + 12);
        let sf_is_mate = ev_bytes[eoff + 22];
        let sf_flags = ev_bytes[eoff + 23];
        let has_eval = (sf_flags & 4) != 0;

        let best_action = if sf_action < 4672 && has_eval { sf_action } else { bg_action };
        let ft = decode_az4672_to_from_to(best_action);
        let sf_val = if has_eval {
            if sf_is_mate != 0 {
                if sf_cp >= 0 { 1.0 } else { -1.0 }
            } else {
                ((sf_cp as f32) / 400.0).clamp(-10.0, 10.0).tanh()
            }
        } else {
            game_val
        };
        let target_val = (1.0 - blend_outcome) * sf_val + blend_outcome * game_val;
        expand_bitboards_18(&planes, &mut fbuf);

        // Split strictly by position index mod 5 (80% train / 20% val)
        let dst = if (i % 5) == 0 { &mut va } else { &mut tr };
        dst.features.extend_from_slice(&fbuf);
        dst.hard_targets.push(ft);
        dst.values.push(target_val.clamp(-1.0, 1.0));
        dst.n_samples += 1;
    }

    Ok((tr, va))
}

/// Append `src` dataset onto `dst`.
pub fn append_dataset(dst: &mut GameDataset, src: &GameDataset) {
    dst.features.extend_from_slice(&src.features);
    dst.hard_targets.extend_from_slice(&src.hard_targets);
    dst.soft_targets.extend_from_slice(&src.soft_targets);
    dst.values.extend_from_slice(&src.values);
    dst.n_samples += src.n_samples;
}

/// Krunker observation+action dataset (`KROB1`).
/// Header (16 bytes): "KROB1\0\0\0" | version u32 (1) | num_samples u32
/// Record (62 * 4 = 248 bytes): obs [f32; 48] | teacher_raw_action [f32; 14]
pub const KROB_MAGIC: &[u8; 8] = b"KROB1\0\0\0";

pub struct KrunkerDataset {
    pub n_samples: usize,
    pub obs: Vec<f32>,    // [n, 48]
    pub target: Vec<f32>, // [n, 14]
}

pub fn write_krob(path: &Path, obs: &[f32], target: &[f32]) -> Result<(), String> {
    let n = obs.len() / 48;
    if obs.len() != n * 48 || target.len() != n * 14 {
        return Err("krob shape mismatch".to_string());
    }
    let f = File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    w.write_all(KROB_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&1u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(n as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    for i in 0..n {
        for j in 0..48 {
            w.write_all(&obs[i * 48 + j].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        for j in 0..14 {
            w.write_all(&target[i * 14 + j].to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_krob(path: &Path) -> Result<KrunkerDataset, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..8] != KROB_MAGIC {
        return Err(format!("bad KROB1 magic in {}", path.display()));
    }
    let n = read_u32_le(&hdr, 12) as usize;
    let mut obs = vec![0.0f32; n * 48];
    let mut target = vec![0.0f32; n * 14];
    let mut rec = [0u8; 62 * 4];
    for i in 0..n {
        f.read_exact(&mut rec).map_err(|e| e.to_string())?;
        for j in 0..48 {
            obs[i * 48 + j] = read_f32_le(&rec, j * 4);
        }
        for j in 0..14 {
            target[i * 14 + j] = read_f32_le(&rec, (48 + j) * 4);
        }
    }
    Ok(KrunkerDataset { n_samples: n, obs, target })
}
