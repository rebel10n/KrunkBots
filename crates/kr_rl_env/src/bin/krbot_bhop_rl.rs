//! Multi-threaded pure-Rust + C11 RL trainer for KRBOT1 targeting fast
//! slidehop/bhop navigation combined with simultaneous target focus.
//!
//! Uses `kn_rl_env` via FFI across multiple official maps in parallel and
//! applies antithetic NES + Adam updates over the 15,438-parameter KRBOT1
//! network (48->128->64->14). Writes `--out` atomically only when the best
//! candidate strictly beats the baseline on BOTH bhop speed and combat/aim
//! score.

use kr_rl_env::{ffi, GameEnv, KrunkerEnv, ACT_DIM, DEFAULT_CHAMPION_WEIGHTS, OBS_DIM};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const KRBOT_MAGIC: [u8; 8] = *b"KRBOT1\0\0";
const KRBOT_HEADER_BYTES: usize = 24;
const H1_DIM: usize = 128;
const H2_DIM: usize = 64;
const W1_LEN: usize = OBS_DIM * H1_DIM;
const W2_LEN: usize = H1_DIM * H2_DIM;
const W3_LEN: usize = H2_DIM * ACT_DIM;
const TOTAL_PARAMS: usize = W1_LEN + H1_DIM + W2_LEN + H2_DIM + W3_LEN + ACT_DIM;
const KRBOT_FILE_BYTES: usize = KRBOT_HEADER_BYTES + TOTAL_PARAMS * 4;
const MAX_ABS_WEIGHT: f32 = 99.5;

const DEFAULT_OUT_WEIGHTS: &str = "/var/tmp/krunk-data/aim_training/champion_bhop_rl.krbot";
const DEFAULT_MAPS: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
const EVAL_SEEDS: [u64; 2] = [101, 202];

struct Config {
    weights_path: String,
    out_path: PathBuf,
    map_dir: Option<String>,
    maps: Vec<i32>,
    rounds: usize,
    pop_size: usize,
    threads: usize,
    train_steps: u32,
    eval_steps: u32,
    sigma: f32,
    lr: f32,
    anchor_decay: f32,
    seed: u64,
    mode_id: i32,
}

#[derive(Debug, Clone, Copy, Default)]
struct EvalMetrics {
    steps: u64,
    mean_speed: f64,
    top_speed: f64,
    bhop_chain: f64,
    aim_lock_pct: f64,
    hit_rate_pct: f64,
    kills: u32,
    deaths: u32,
    shots_fired: u32,
    shots_hit: u32,
    map_coverage_pct: f64,
    mean_reward: f64,
    combat_aim_score: f64,
    fitness: f64,
}

impl EvalMetrics {
    fn from_episodes(
        steps: u64,
        mean_speed_sum: f64,
        top_speed_max: f64,
        bhop_chain_sum: f64,
        vis_ticks_sum: u64,
        lock_ticks_sum: u64,
        kills: u32,
        deaths: u32,
        shots_fired: u32,
        shots_hit: u32,
        cov_sum: f64,
        reward_sum: f64,
        episodes: usize,
    ) -> Self {
        let n = episodes.max(1) as f64;
        let mean_speed = mean_speed_sum / n;
        let bhop_chain = bhop_chain_sum / n;
        let aim_lock_pct = if vis_ticks_sum > 0 {
            100.0 * (lock_ticks_sum as f64) / (vis_ticks_sum as f64)
        } else {
            0.0
        };
        let hit_rate_pct = if shots_fired > 0 {
            100.0 * (shots_hit as f64) / (shots_fired as f64)
        } else {
            0.0
        };
        let map_coverage_pct = cov_sum / n;
        let mean_reward = reward_sum / n;
        let kills_per_ep = (kills as f64) / n;
        let deaths_per_ep = (deaths as f64) / n;
        let combat_aim_score =
            aim_lock_pct + 0.6 * hit_rate_pct + 6.0 * kills_per_ep - 1.5 * deaths_per_ep;
        let speed_score = mean_speed + 2.5 * bhop_chain + 0.15 * map_coverage_pct;
        let fitness = 0.45 * mean_reward + 0.85 * speed_score + 0.75 * combat_aim_score;
        Self {
            steps,
            mean_speed,
            top_speed: top_speed_max,
            bhop_chain,
            aim_lock_pct,
            hit_rate_pct,
            kills,
            deaths,
            shots_fired,
            shots_hit,
            map_coverage_pct,
            mean_reward,
            combat_aim_score,
            fitness,
        }
    }
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_maps(csv: &str) -> Result<Vec<i32>, String> {
    let mut maps = Vec::new();
    for tok in csv.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: i32 = t
            .parse()
            .map_err(|_| format!("invalid map index '{t}' in --maps"))?;
        if v < 0 {
            return Err(format!("negative map index {v} in --maps"));
        }
        maps.push(v);
    }
    if maps.is_empty() {
        return Err("--maps must contain at least one map index".to_string());
    }
    Ok(maps)
}

fn parse_config(args: &[String]) -> Result<Config, String> {
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let maps = match arg_val(args, "--maps") {
        Some(csv) => parse_maps(&csv)?,
        None => DEFAULT_MAPS.to_vec(),
    };
    let pop_raw: usize = arg_val(args, "--pop-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_threads.max(16).min(32));
    let pop_size = (pop_raw.max(2) + 1) & !1;
    Ok(Config {
        weights_path: arg_val(args, "--weights")
            .unwrap_or_else(|| DEFAULT_CHAMPION_WEIGHTS.to_string()),
        out_path: PathBuf::from(
            arg_val(args, "--out").unwrap_or_else(|| DEFAULT_OUT_WEIGHTS.to_string()),
        ),
        map_dir: arg_val(args, "--map-dir"),
        maps,
        rounds: arg_val(args, "--rounds")
            .and_then(|s| s.parse().ok())
            .unwrap_or(10),
        pop_size,
        threads: arg_val(args, "--threads")
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_threads)
            .max(1),
        train_steps: arg_val(args, "--train-steps")
            .and_then(|s| s.parse().ok())
            .unwrap_or(300)
            .max(50),
        eval_steps: arg_val(args, "--eval-steps")
            .and_then(|s| s.parse().ok())
            .unwrap_or(600)
            .max(100),
        sigma: arg_val(args, "--sigma")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.025),
        lr: arg_val(args, "--lr")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.012),
        anchor_decay: arg_val(args, "--anchor-decay")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0005),
        seed: arg_val(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(20261225),
        mode_id: arg_val(args, "--mode")
            .and_then(|s| s.parse().ok())
            .unwrap_or(2),
    })
}

fn print_help() {
    println!("krbot_bhop_rl: Multi-threaded pure-Rust + C11 bhop+aim RL trainer for KRBOT1");
    println!("  --weights <path>       Starting KRBOT1 weights (default champion.krbot)");
    println!("  --out <path>           Output path if candidate beats baseline on speed AND combat");
    println!("  --map-dir <path>       Optional map geometry dir (default KN_MAP_DIR)");
    println!("  --maps <csv>           Official map indices (default 0,1,2,3,4,5,6,7)");
    println!("  --rounds <N>           NES update rounds (default 10)");
    println!("  --pop-size <N>         Population size, rounded even >=2 (default 28)");
    println!("  --threads <N>          Worker threads (default CPU count)");
    println!("  --train-steps <N>      Steps per rollout during training (default 300)");
    println!("  --eval-steps <N>       Steps per rollout during baseline/eval (default 600)");
    println!("  --sigma <F>            NES perturbation std (default 0.025)");
    println!("  --lr <F>               Adam learning rate (default 0.012)");
    println!("  --anchor-decay <F>     L2 anchor pull toward starting weights (default 0.0005)");
    println!("  --mode <id>            Krunker mode_id 0..37 (default 2 = Hardpoint)");
    println!("  --seed <U64>           RNG seed (default 20261225)");
}

fn load_krbot_params(path: &str) -> Result<Vec<f32>, String> {
    let mut file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let mut buf = Vec::with_capacity(KRBOT_FILE_BYTES);
    file.read_to_end(&mut buf)
        .map_err(|e| format!("read {path}: {e}"))?;
    if buf.len() != KRBOT_FILE_BYTES || buf[..8] != KRBOT_MAGIC {
        return Err(format!(
            "invalid KRBOT1 file {path}: len={} (expected {KRBOT_FILE_BYTES})",
            buf.len()
        ));
    }
    let obs = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    let h1 = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
    let h2 = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]) as usize;
    let act = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]) as usize;
    if (obs, h1, h2, act) != (OBS_DIM, H1_DIM, H2_DIM, ACT_DIM) {
        return Err(format!(
            "unexpected KRBOT1 dims ({obs},{h1},{h2},{act}) in {path}"
        ));
    }
    let mut params = Vec::with_capacity(TOTAL_PARAMS);
    for i in 0..TOTAL_PARAMS {
        let off = KRBOT_HEADER_BYTES + i * 4;
        let v = f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        if !v.is_finite() {
            return Err(format!("non-finite weight at param {i} in {path}"));
        }
        params.push(v);
    }
    Ok(params)
}

fn serialize_krbot_params(params: &[f32]) -> Vec<u8> {
    assert_eq!(params.len(), TOTAL_PARAMS);
    let mut out = Vec::with_capacity(KRBOT_FILE_BYTES);
    out.extend_from_slice(&KRBOT_MAGIC);
    out.extend_from_slice(&(OBS_DIM as u32).to_le_bytes());
    out.extend_from_slice(&(H1_DIM as u32).to_le_bytes());
    out.extend_from_slice(&(H2_DIM as u32).to_le_bytes());
    out.extend_from_slice(&(ACT_DIM as u32).to_le_bytes());
    for &p in params {
        let clamped = if p.is_finite() {
            p.clamp(-MAX_ABS_WEIGHT, MAX_ABS_WEIGHT)
        } else {
            0.0
        };
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    debug_assert_eq!(out.len(), KRBOT_FILE_BYTES);
    out
}

fn save_krbot_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("krbot.tmp.{}", std::process::id()));
    {
        let mut f = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

/// Exact left-to-right IEEE-754 MLP forward pass matching `kr_bot_core`.
#[inline]
fn forward_params(params: &[f32], obs: &[f32; OBS_DIM]) -> [f32; ACT_DIM] {
    let w1 = &params[0..W1_LEN];
    let b1 = &params[W1_LEN..W1_LEN + H1_DIM];
    let off_w2 = W1_LEN + H1_DIM;
    let w2 = &params[off_w2..off_w2 + W2_LEN];
    let b2 = &params[off_w2 + W2_LEN..off_w2 + W2_LEN + H2_DIM];
    let off_w3 = off_w2 + W2_LEN + H2_DIM;
    let w3 = &params[off_w3..off_w3 + W3_LEN];
    let b3 = &params[off_w3 + W3_LEN..off_w3 + W3_LEN + ACT_DIM];

    let mut h1 = [0.0f32; H1_DIM];
    for o in 0..H1_DIM {
        let mut acc = b1[o];
        let row = &w1[o * OBS_DIM..(o + 1) * OBS_DIM];
        for i in 0..OBS_DIM {
            acc = acc + row[i] * obs[i];
        }
        h1[o] = if acc > 0.0 { acc } else { 0.0 };
    }

    let mut h2 = [0.0f32; H2_DIM];
    for o in 0..H2_DIM {
        let mut acc = b2[o];
        let row = &w2[o * H1_DIM..(o + 1) * H1_DIM];
        for i in 0..H1_DIM {
            acc = acc + row[i] * h1[i];
        }
        h2[o] = if acc > 0.0 { acc } else { 0.0 };
    }

    let mut out = [0.0f32; ACT_DIM];
    for o in 0..ACT_DIM {
        let mut acc = b3[o];
        let row = &w3[o * H2_DIM..(o + 1) * H2_DIM];
        for i in 0..H2_DIM {
            acc = acc + row[i] * h2[i];
        }
        out[o] = acc;
    }
    out
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32_open01(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as u32;
        ((u as f32) + 0.5) / 16777216.0
    }

    #[inline]
    fn next_normal_pair(&mut self) -> (f32, f32) {
        let u1 = self.next_f32_open01().max(1e-7);
        let u2 = self.next_f32_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

fn sample_noise(seed: u64) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut eps = vec![0.0f32; TOTAL_PARAMS];
    let mut i = 0;
    while i + 1 < TOTAL_PARAMS {
        let (a, b) = rng.next_normal_pair();
        eps[i] = a;
        eps[i + 1] = b;
        i += 2;
    }
    if i < TOTAL_PARAMS {
        eps[i] = rng.next_normal_pair().0;
    }
    eps
}

fn eval_candidate_on_maps(
    env: &mut KrunkerEnv,
    params: &[f32],
    maps: &[i32],
    seeds: &[u64],
    mode_id: i32,
    max_steps: u32,
) -> EvalMetrics {
    let mut total_steps = 0u64;
    let mut mean_speed_sum = 0.0f64;
    let mut top_speed_max = 0.0f64;
    let mut bhop_chain_sum = 0.0f64;
    let mut vis_ticks_sum = 0u64;
    let mut lock_ticks_sum = 0u64;
    let mut kills = 0u32;
    let mut deaths = 0u32;
    let mut shots_fired = 0u32;
    let mut shots_hit = 0u32;
    let mut cov_sum = 0.0f64;
    let mut reward_sum = 0.0f64;
    let mut episodes = 0usize;

    env.set_mode_id(mode_id);
    for &map_idx in maps {
        env.set_map_index(map_idx);
        for &seed in seeds {
            let mut obs = env.reset(seed.wrapping_add((map_idx as u64).wrapping_mul(37)));
            for _ in 0..max_steps {
                let act = forward_params(params, &obs);
                let sr = env.step(&act);
                obs = sr.obs;
                total_steps += 1;
                if sr.done {
                    break;
                }
            }
            let st = env.stats();
            let rb = env.reward_breakdown();
            mean_speed_sum += st.mean_speed;
            if st.top_speed > top_speed_max {
                top_speed_max = st.top_speed;
            }
            bhop_chain_sum += st.max_bhop_chain;
            vis_ticks_sum += st.visible_enemy_ticks as u64;
            lock_ticks_sum += st.aim_lock_ticks as u64;
            kills += st.kills;
            deaths += st.deaths;
            shots_fired += st.shots_fired;
            shots_hit += st.shots_hit;
            cov_sum += st.map_coverage_pct;
            reward_sum += rb.total;
            episodes += 1;
        }
    }

    EvalMetrics::from_episodes(
        total_steps,
        mean_speed_sum,
        top_speed_max,
        bhop_chain_sum,
        vis_ticks_sum,
        lock_ticks_sum,
        kills,
        deaths,
        shots_fired,
        shots_hit,
        cov_sum,
        reward_sum,
        episodes,
    )
}

fn eval_parallel_maps(
    params: &[f32],
    map_dir: Option<&str>,
    maps: &[i32],
    seeds: &[u64],
    mode_id: i32,
    max_steps: u32,
    threads: usize,
) -> Result<EvalMetrics, String> {
    let n_jobs = maps.len();
    let n_threads = threads.min(n_jobs).max(1);
    let chunk = (n_jobs + n_threads - 1) / n_threads;
    let mut partials = vec![EvalMetrics::default(); n_threads];

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (t_idx, slot) in partials.iter_mut().enumerate() {
            let start = t_idx * chunk;
            if start >= n_jobs {
                break;
            }
            let end = (start + chunk).min(n_jobs);
            let slice = &maps[start..end];
            handles.push(s.spawn(move || {
                let mut env = KrunkerEnv::new(map_dir).expect("KrunkerEnv init failed");
                *slot = eval_candidate_on_maps(&mut env, params, slice, seeds, mode_id, max_steps);
            }));
        }
        for h in handles {
            h.join().expect("eval worker panicked");
        }
    });

    let mut total_steps = 0u64;
    let mut mean_speed_sum = 0.0f64;
    let mut top_speed_max = 0.0f64;
    let mut bhop_chain_sum = 0.0f64;
    let mut aim_lock_w = 0.0f64;
    let mut kills = 0u32;
    let mut deaths = 0u32;
    let mut shots_fired = 0u32;
    let mut shots_hit = 0u32;
    let mut cov_sum = 0.0f64;
    let mut reward_sum = 0.0f64;
    let mut weight_sum = 0.0f64;

    for (t_idx, p) in partials.iter().enumerate() {
        let start = t_idx * chunk;
        if start >= n_jobs {
            break;
        }
        let end = (start + chunk).min(n_jobs);
        let eps = ((end - start) * seeds.len()) as f64;
        total_steps += p.steps;
        mean_speed_sum += p.mean_speed * eps;
        if p.top_speed > top_speed_max {
            top_speed_max = p.top_speed;
        }
        bhop_chain_sum += p.bhop_chain * eps;
        aim_lock_w += p.aim_lock_pct * eps;
        kills += p.kills;
        deaths += p.deaths;
        shots_fired += p.shots_fired;
        shots_hit += p.shots_hit;
        cov_sum += p.map_coverage_pct * eps;
        reward_sum += p.mean_reward * eps;
        weight_sum += eps;
    }

    let n = weight_sum.max(1.0);
    let mean_speed = mean_speed_sum / n;
    let bhop_chain = bhop_chain_sum / n;
    let aim_lock_pct = aim_lock_w / n;
    let hit_rate_pct = if shots_fired > 0 {
        100.0 * (shots_hit as f64) / (shots_fired as f64)
    } else {
        0.0
    };
    let map_coverage_pct = cov_sum / n;
    let mean_reward = reward_sum / n;
    let kills_per_ep = (kills as f64) / n;
    let deaths_per_ep = (deaths as f64) / n;
    let combat_aim_score =
        aim_lock_pct + 0.6 * hit_rate_pct + 6.0 * kills_per_ep - 1.5 * deaths_per_ep;
    let speed_score = mean_speed + 2.5 * bhop_chain + 0.15 * map_coverage_pct;
    let fitness = 0.45 * mean_reward + 0.85 * speed_score + 0.75 * combat_aim_score;

    Ok(EvalMetrics {
        steps: total_steps,
        mean_speed,
        top_speed: top_speed_max,
        bhop_chain,
        aim_lock_pct,
        hit_rate_pct,
        kills,
        deaths,
        shots_fired,
        shots_hit,
        map_coverage_pct,
        mean_reward,
        combat_aim_score,
        fitness,
    })
}

fn strictly_beats_baseline(cand: &EvalMetrics, base: &EvalMetrics) -> bool {
    cand.mean_speed > base.mean_speed && cand.combat_aim_score > base.combat_aim_score
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }
    let cfg = parse_config(&args).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });

    let init_theta = load_krbot_params(&cfg.weights_path).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });

    ffi::load_policy_file(&cfg.weights_path).unwrap_or_else(|rc| {
        eprintln!("error: load_policy_file failed: rc={rc}");
        std::process::exit(1);
    });
    let probe_obs = [0.125f32; OBS_DIM];
    let c_act = ffi::infer_policy_action(&probe_obs).expect("infer_policy_action failed");
    let r_act = forward_params(&init_theta, &probe_obs);
    let parity_err = c_act
        .iter()
        .zip(r_act.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!(
        "krbot_bhop_rl: weights={} out={} maps={:?} mode={} rounds={} pop={} threads={} train_steps={} eval_steps={} parity_err={:.3e}",
        cfg.weights_path,
        cfg.out_path.display(),
        cfg.maps,
        cfg.mode_id,
        cfg.rounds,
        cfg.pop_size,
        cfg.threads,
        cfg.train_steps,
        cfg.eval_steps,
        parity_err
    );

    let base_t0 = Instant::now();
    let baseline = eval_parallel_maps(
        &init_theta,
        cfg.map_dir.as_deref(),
        &cfg.maps,
        &EVAL_SEEDS,
        cfg.mode_id,
        cfg.eval_steps,
        cfg.threads,
    )
    .unwrap_or_else(|e| {
        eprintln!("error: baseline eval failed: {e}");
        std::process::exit(1);
    });
    let base_sps = (baseline.steps as f64) / base_t0.elapsed().as_secs_f64().max(1e-9);
    println!(
        "BASELINE steps/s={:.0} mean_speed={:.2} top_speed={:.2} bhop_chain={:.2} aim_lock_pct={:.2}% hit_rate={:.2}% kills={} deaths={} cov={:.1}% mean_reward={:.3} combat_score={:.3}",
        base_sps,
        baseline.mean_speed,
        baseline.top_speed,
        baseline.bhop_chain,
        baseline.aim_lock_pct,
        baseline.hit_rate_pct,
        baseline.kills,
        baseline.deaths,
        baseline.map_coverage_pct,
        baseline.mean_reward,
        baseline.combat_aim_score
    );
    let _ = std::io::stdout().flush();

    let mut theta = init_theta.clone();
    let mut best_theta: Option<Vec<f32>> = None;
    let mut best_metrics = baseline;
    let mut best_round = 0usize;

    let half = cfg.pop_size / 2;
    let total_cands = half * 2;
    let mut adam_m = vec![0.0f32; TOTAL_PARAMS];
    let mut adam_v = vec![0.0f32; TOTAL_PARAMS];
    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let adam_eps: f32 = 1e-8;

    let train_t0 = Instant::now();
    for round in 1..=cfg.rounds {
        let r_t0 = Instant::now();
        let sigma_t = cfg.sigma * (1.0 - 0.30 * ((round - 1) as f32 / cfg.rounds.max(1) as f32));

        let noises: Vec<Vec<f32>> = (0..half)
            .map(|p| {
                let s = cfg
                    .seed
                    .wrapping_add((round as u64).wrapping_mul(0x9E3779B97F4A7C15))
                    .wrapping_add((p as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                sample_noise(s)
            })
            .collect();

        // Rotate a 4-map subset for training rollouts to keep rounds fast and diverse.
        let mut train_maps = Vec::with_capacity(cfg.maps.len().min(4));
        for k in 0..cfg.maps.len().min(4) {
            train_maps.push(cfg.maps[(round - 1 + k) % cfg.maps.len()]);
        }
        let train_seeds = [101u64.wrapping_add((round as u64) * 17)];

        let mut cand_metrics = vec![EvalMetrics::default(); total_cands];
        let n_threads = cfg.threads.min(total_cands).max(1);
        let chunk_size = (total_cands + n_threads - 1) / n_threads;

        let theta_ref = &theta;
        let noises_ref = &noises;
        let map_dir_ref = cfg.map_dir.as_deref();
        let train_maps_ref = &train_maps;
        let mode_id = cfg.mode_id;
        let train_steps = cfg.train_steps;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for (t_idx, out_slice) in cand_metrics.chunks_mut(chunk_size).enumerate() {
                let start_idx = t_idx * chunk_size;
                handles.push(s.spawn(move || {
                    let mut env = KrunkerEnv::new(map_dir_ref).expect("worker KrunkerEnv init");
                    let mut cand_params = vec![0.0f32; TOTAL_PARAMS];
                    for (local_i, slot) in out_slice.iter_mut().enumerate() {
                        let cand_idx = start_idx + local_i;
                        let pair_idx = cand_idx / 2;
                        let sign: f32 = if cand_idx % 2 == 0 { 1.0 } else { -1.0 };
                        let eps = &noises_ref[pair_idx];
                        let scale = sign * sigma_t;
                        for j in 0..TOTAL_PARAMS {
                            cand_params[j] = (theta_ref[j] + scale * eps[j])
                                .clamp(-MAX_ABS_WEIGHT, MAX_ABS_WEIGHT);
                        }
                        *slot = eval_candidate_on_maps(
                            &mut env,
                            &cand_params,
                            train_maps_ref,
                            &train_seeds,
                            mode_id,
                            train_steps,
                        );
                    }
                }));
            }
            for h in handles {
                h.join().expect("worker thread panicked");
            }
        });

        let rollout_steps: u64 = cand_metrics.iter().map(|m| m.steps).sum();
        let rollout_s = r_t0.elapsed().as_secs_f64().max(1e-9);
        let sps = (rollout_steps as f64) / rollout_s;

        // Centered rank-normalized fitness shaping across candidates.
        let mut order: Vec<usize> = (0..total_cands).collect();
        order.sort_by(|&a, &b| cand_metrics[a].fitness.total_cmp(&cand_metrics[b].fitness));
        let mut shaped = vec![0.0f64; total_cands];
        let denom = (total_cands.saturating_sub(1)).max(1) as f64;
        for (rank, &idx) in order.iter().enumerate() {
            shaped[idx] = (rank as f64) / denom - 0.5;
        }

        // Antithetic NES gradient + Adam ascent + L2 anchor pull.
        let prev_theta = theta.clone();
        let grad_scale = 1.0 / ((2.0 * half as f32) * sigma_t);
        let t_f = round as f32;
        let bc1 = 1.0 - beta1.powf(t_f);
        let bc2 = 1.0 - beta2.powf(t_f);

        for j in 0..TOTAL_PARAMS {
            let mut g = 0.0f32;
            for p in 0..half {
                let diff = (shaped[2 * p] - shaped[2 * p + 1]) as f32;
                g += diff * noises[p][j];
            }
            g *= grad_scale;
            g -= cfg.anchor_decay * (theta[j] - init_theta[j]);

            adam_m[j] = beta1 * adam_m[j] + (1.0 - beta1) * g;
            adam_v[j] = beta2 * adam_v[j] + (1.0 - beta2) * g * g;
            let m_hat = adam_m[j] / bc1;
            let v_hat = adam_v[j] / bc2;
            theta[j] = (theta[j] + cfg.lr * m_hat / (v_hat.sqrt() + adam_eps))
                .clamp(-MAX_ABS_WEIGHT, MAX_ABS_WEIGHT);
        }

        let ev = eval_parallel_maps(
            &theta,
            cfg.map_dir.as_deref(),
            &cfg.maps,
            &EVAL_SEEDS,
            cfg.mode_id,
            cfg.eval_steps,
            cfg.threads,
        )
        .unwrap_or_else(|e| {
            eprintln!("error: round {round} eval failed: {e}");
            std::process::exit(1);
        });

        let beats = strictly_beats_baseline(&ev, &baseline);
        if beats
            && (best_theta.is_none()
                || ev.fitness > best_metrics.fitness
                || (ev.mean_speed > best_metrics.mean_speed
                    && ev.combat_aim_score > best_metrics.combat_aim_score))
        {
            best_metrics = ev;
            best_theta = Some(theta.clone());
            best_round = round;
        }

        // Also check if the single best rollout candidate directly beats baseline on eval.
        let top_cand_idx = *order.last().unwrap();
        let top_pair = top_cand_idx / 2;
        let top_sign: f32 = if top_cand_idx % 2 == 0 { 1.0 } else { -1.0 };
        let mut elite = vec![0.0f32; TOTAL_PARAMS];
        for j in 0..TOTAL_PARAMS {
            elite[j] = (prev_theta[j] + top_sign * sigma_t * noises[top_pair][j])
                .clamp(-MAX_ABS_WEIGHT, MAX_ABS_WEIGHT);
        }
        let elite_ev = eval_parallel_maps(
            &elite,
            cfg.map_dir.as_deref(),
            &cfg.maps,
            &EVAL_SEEDS,
            cfg.mode_id,
            cfg.eval_steps,
            cfg.threads,
        )
        .unwrap_or_else(|e| {
            eprintln!("error: round {round} elite eval failed: {e}");
            std::process::exit(1);
        });
        let elite_beats = strictly_beats_baseline(&elite_ev, &baseline);
        if elite_beats
            && (best_theta.is_none() || elite_ev.fitness > best_metrics.fitness)
        {
            best_metrics = elite_ev;
            best_theta = Some(elite);
            best_round = round;
        }

        let shown = if elite_ev.fitness > ev.fitness {
            elite_ev
        } else {
            ev
        };
        let tag = if beats || elite_beats { "BEATS_BASE" } else { "eval" };
        println!(
            "ROUND {}/{} steps/s={:.0} mean_speed={:.2} top_speed={:.2} bhop_chain={:.2} aim_lock_pct={:.2}% hit_rate={:.2}% kills={} deaths={} cov={:.1}% mean_reward={:.3} combat_score={:.3} [{}]",
            round,
            cfg.rounds,
            sps,
            shown.mean_speed,
            shown.top_speed,
            shown.bhop_chain,
            shown.aim_lock_pct,
            shown.hit_rate_pct,
            shown.kills,
            shown.deaths,
            shown.map_coverage_pct,
            shown.mean_reward,
            shown.combat_aim_score,
            tag
        );
        let _ = std::io::stdout().flush();
    }

    let elapsed = train_t0.elapsed().as_secs_f64();
    if let Some(ref params) = best_theta {
        let bytes = serialize_krbot_params(params);
        save_krbot_atomic(&cfg.out_path, &bytes).unwrap_or_else(|e| {
            eprintln!("error: save {}: {e}", cfg.out_path.display());
            std::process::exit(1);
        });
        println!(
            "PROMOTED round={} elapsed_s={:.2} out={} mean_speed={:.2}->{:.2} top_speed={:.2}->{:.2} bhop_chain={:.2}->{:.2} aim_lock_pct={:.2}%->{:.2}% kills={}->{} combat_score={:.3}->{:.3} mean_reward={:.3}->{:.3}",
            best_round,
            elapsed,
            cfg.out_path.display(),
            baseline.mean_speed,
            best_metrics.mean_speed,
            baseline.top_speed,
            best_metrics.top_speed,
            baseline.bhop_chain,
            best_metrics.bhop_chain,
            baseline.aim_lock_pct,
            best_metrics.aim_lock_pct,
            baseline.kills,
            best_metrics.kills,
            baseline.combat_aim_score,
            best_metrics.combat_aim_score,
            baseline.mean_reward,
            best_metrics.mean_reward
        );
    } else {
        println!(
            "NO_PROMOTION elapsed_s={:.2} out={} (not written; no candidate strictly beat baseline on both mean_speed>{:.2} and combat_score>{:.3})",
            elapsed,
            cfg.out_path.display(),
            baseline.mean_speed,
            baseline.combat_aim_score
        );
    }
}
