use kr_rl_env::{
    evaluate_champion_aim_8drills, ffi, Cs2AdapterEnv, EpisodeStats, GameEnv, KewlAdapterEnv,
    KrunkerEnv, NextbotOpponent, RewardBreakdown, RobloxAdapterEnv, ACT_DIM, AIM_DEFAULT_EPISODES,
    DEFAULT_CHAMPION_WEIGHTS, DEFAULT_CS2_KRDEMO, EVAL_SEEDS_10, OBS_DIM,
};
use std::env;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_ARENA_LIB: &str = "/home/dev/src/krunkbots/c/libkn_arena_bench.so";
const DEFAULT_ARENA_BIN: &str = "/home/dev/src/krunkbots/c/kn_arena_bench";

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_LAZY: c_int = 0x1;
const RTLD_LOCAL: c_int = 0x0;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct ArenaBatchResult {
    dec_wr: f64,
    wr: f64,
    kd: f64,
    shots_per_match: f64,
    wr_train: f64,
    wr_heldout: f64,
    elapsed_ms: f64,
    self_kills: c_int,
    self_deaths: c_int,
    matches: c_int,
    vis_seen: c_int,
    mute_fail: c_int,
}

type ArenaEvalBatchFn = unsafe extern "C" fn(
    model_path: *const c_char,
    seeds: c_int,
    duration_s: f32,
    hz: f32,
    opponents: c_int,
    run_hard: c_int,
    run_expert: c_int,
    run_train: c_int,
    run_heldout: c_int,
    map_dir: *const c_char,
    out: *mut ArenaBatchResult,
) -> c_int;

#[derive(Clone, Copy, Debug)]
struct ArenaConfig {
    seeds: i32,
    duration_s: f32,
    hz: f32,
    opponents: i32,
    run_hard: i32,
    run_expert: i32,
    run_train: i32,
    run_heldout: i32,
}

struct ArenaServer {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for ArenaServer {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "QUIT");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

enum ArenaBackend {
    Lib {
        handle: *mut c_void,
        eval_fn: ArenaEvalBatchFn,
    },
    Serve(Mutex<ArenaServer>),
}

struct ArenaOracle {
    backend: ArenaBackend,
    path: String,
}

// Both backends serialize access (`g_arena_mutex` inside C or `Mutex<ArenaServer>` in Rust).
unsafe impl Send for ArenaOracle {}
unsafe impl Sync for ArenaOracle {}

impl Drop for ArenaOracle {
    fn drop(&mut self) {
        if let ArenaBackend::Lib { handle, .. } = self.backend {
            if !handle.is_null() {
                unsafe {
                    let _ = dlclose(handle);
                }
            }
        }
    }
}

impl ArenaOracle {
    fn open(lib_path: &str) -> Result<Self, String> {
        let c_path = CString::new(lib_path).map_err(|_| "invalid arena lib path".to_string())?;
        let sym_name = CString::new("kn_arena_eval_batch").unwrap();
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!("dlopen({lib_path}) failed"));
        }
        let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            unsafe {
                let _ = dlclose(handle);
            }
            return Err(format!("dlsym(kn_arena_eval_batch) missing in {lib_path}"));
        }
        let eval_fn: ArenaEvalBatchFn = unsafe { std::mem::transmute(sym) };
        Ok(Self {
            backend: ArenaBackend::Lib { handle, eval_fn },
            path: lib_path.to_string(),
        })
    }

    fn open_server(bin_path: &str) -> Result<Self, String> {
        let mut child = Command::new(bin_path)
            .arg("--serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn {bin_path} --serve: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "arena server missing stdin".to_string())?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| "arena server missing stdout".to_string())?,
        );
        Ok(Self {
            backend: ArenaBackend::Serve(Mutex::new(ArenaServer {
                child,
                stdin,
                stdout,
            })),
            path: format!("{bin_path} --serve"),
        })
    }

    fn eval_file(
        &self,
        model_path: &Path,
        cfg: &ArenaConfig,
        map_dir: Option<&str>,
    ) -> Result<(c_int, ArenaBatchResult), String> {
        match &self.backend {
            ArenaBackend::Lib { eval_fn, .. } => {
                let model_str = model_path.to_string_lossy();
                let c_model =
                    CString::new(model_str.as_ref()).map_err(|_| "invalid model path".to_string())?;
                let c_map_dir = match map_dir {
                    Some(m) if !m.is_empty() => Some(CString::new(m).map_err(|_| "invalid map_dir")?),
                    _ => None,
                };
                let mut res = ArenaBatchResult::default();
                let rc = unsafe {
                    eval_fn(
                        c_model.as_ptr(),
                        cfg.seeds,
                        cfg.duration_s,
                        cfg.hz,
                        cfg.opponents,
                        cfg.run_hard,
                        cfg.run_expert,
                        cfg.run_train,
                        cfg.run_heldout,
                        c_map_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                        &mut res,
                    )
                };
                if rc == -1 {
                    return Err("kn_arena_eval_batch returned error (-1)".to_string());
                }
                Ok((rc, res))
            }
            ArenaBackend::Serve(srv_mu) => {
                let mut srv = srv_mu
                    .lock()
                    .map_err(|_| "arena server mutex poisoned".to_string())?;
                let md = map_dir.unwrap_or("");
                writeln!(
                    srv.stdin,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    model_path.display(),
                    cfg.seeds,
                    cfg.duration_s,
                    cfg.hz,
                    cfg.opponents,
                    cfg.run_hard,
                    cfg.run_expert,
                    cfg.run_train,
                    cfg.run_heldout,
                    md
                )
                .map_err(|e| format!("write arena server: {e}"))?;
                srv.stdin
                    .flush()
                    .map_err(|e| format!("flush arena server: {e}"))?;
                let mut line = String::new();
                let n = srv
                    .stdout
                    .read_line(&mut line)
                    .map_err(|e| format!("read arena server: {e}"))?;
                if n == 0 {
                    return Err("arena server EOF".to_string());
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() < 13 {
                    return Err(format!("malformed arena server response: {line:?}"));
                }
                let rc: c_int = parts[0].parse().map_err(|_| "bad rc")?;
                if rc == -1 {
                    return Err("kn_arena_eval_batch returned error (-1)".to_string());
                }
                let res = ArenaBatchResult {
                    wr: parts[1].parse().map_err(|_| "bad wr")?,
                    dec_wr: parts[2].parse().map_err(|_| "bad dec_wr")?,
                    kd: parts[3].parse().map_err(|_| "bad kd")?,
                    shots_per_match: parts[4].parse().map_err(|_| "bad spm")?,
                    wr_train: parts[5].parse().map_err(|_| "bad wr_train")?,
                    wr_heldout: parts[6].parse().map_err(|_| "bad wr_heldout")?,
                    self_kills: parts[7].parse().map_err(|_| "bad kills")?,
                    self_deaths: parts[8].parse().map_err(|_| "bad deaths")?,
                    matches: parts[9].parse().map_err(|_| "bad matches")?,
                    vis_seen: parts[10].parse().map_err(|_| "bad vis_seen")?,
                    mute_fail: parts[11].parse().map_err(|_| "bad mute_fail")?,
                    elapsed_ms: parts[12].parse().map_err(|_| "bad elapsed_ms")?,
                };
                Ok((rc, res))
            }
        }
    }

    fn score_result_for_role(
        rc: c_int,
        res: &ArenaBatchResult,
        opponents: i32,
        role: TrainRole,
    ) -> f64 {
        if rc == 3
            || res.mute_fail != 0
            || (opponents >= 4 && res.vis_seen != 0 && res.shots_per_match == 0.0)
        {
            return f64::NEG_INFINITY;
        }
        let overfit = if (res.wr_heldout - res.wr_train).abs() >= 0.15 {
            1.0
        } else {
            0.0
        };
        match role {
            TrainRole::General => {
                45.0 * res.wr
                    + 25.0 * res.dec_wr
                    + 15.0 * res.kd.min(5.0)
                    + 0.05 * res.shots_per_match.min(100.0)
                    - 10.0 * overfit
            }
            TrainRole::Point => {
                35.0 * res.wr
                    + 30.0 * res.dec_wr
                    + 22.0 * res.kd.min(5.0)
                    + 0.08 * res.shots_per_match.min(100.0)
                    - 10.0 * overfit
            }
            TrainRole::Support => {
                50.0 * res.wr
                    + 25.0 * res.dec_wr
                    + 12.0 * res.kd.min(5.0)
                    + 0.10 * res.shots_per_match.min(100.0)
                    - 10.0 * overfit
            }
            TrainRole::Flank => {
                40.0 * res.wr
                    + 25.0 * res.dec_wr
                    + 16.0 * res.kd.min(5.0)
                    + 0.05 * res.shots_per_match.min(100.0)
                    - 10.0 * overfit
            }
        }
    }
}

const DEFAULT_SEED_WEIGHTS: &str = "/var/tmp/krunk-data/aim_training/champion_beats_kn.krbot";
const PFSP_MIN_WEIGHT: f64 = 0.05;
const PFSP_POWER: f64 = 2.0;
const MAX_LEAGUE_OPPONENTS: usize = 8;

const HARNESS_FULL_SEEDS: &str = "101,202,303,404,505,606,707,808,909,1010";
const HARNESS_FULL_TICKS: usize = 900;
const HARNESS_AGENTS: &str =
    "simbots_pro_nn,cs2_proxy_hard,cs2_proxy_expert,native_autobhop,greedy_walk_baseline";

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrainMode {
    Krunker,
    Cs2,
    Kewl,
    Roblox,
    Multi,
}

impl TrainMode {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "krunker" => Ok(Self::Krunker),
            "cs2" => Ok(Self::Cs2),
            "kewl" => Ok(Self::Kewl),
            "roblox" => Ok(Self::Roblox),
            "multi" => Ok(Self::Multi),
            other => Err(format!(
                "invalid --mode '{other}' (expected krunker|cs2|kewl|roblox|multi)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Krunker => "krunker",
            Self::Cs2 => "cs2",
            Self::Kewl => "kewl",
            Self::Roblox => "roblox",
            Self::Multi => "multi",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrainRole {
    General,
    Point,
    Support,
    Flank,
}

impl TrainRole {
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "general" => Ok(Self::General),
            "point" => Ok(Self::Point),
            "support" => Ok(Self::Support),
            "flank" => Ok(Self::Flank),
            other => Err(format!(
                "invalid --role '{other}' (expected general|point|support|flank)"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Point => "point",
            Self::Support => "support",
            Self::Flank => "flank",
        }
    }

    fn artifact_stem(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Point => "point_duelist",
            Self::Support => "support_crossfire",
            Self::Flank => "flank_bhop",
        }
    }

    #[inline]
    fn shape_krunker_reward(self, rb: &RewardBreakdown, st: &EpisodeStats) -> f64 {
        match self {
            Self::General => rb.total,
            Self::Point => {
                rb.total
                    + 0.60 * rb.kills
                    + 0.50 * rb.damage_dealt
                    + 0.45 * rb.aim_convergence
                    + 0.35 * rb.shot_accuracy
                    + 0.35 * rb.hit_rate
                    + 0.35 * rb.first_shot_latency
                    + 0.30 * rb.time_to_contact
                    + 0.50 * (st.headshots as f64)
            }
            Self::Support => {
                rb.total
                    + 0.70 * rb.survival
                    + 0.60 * rb.objective_progress
                    + 0.40 * rb.time_to_objective
                    + 0.55 * rb.positioning_aux
                    + 0.45 * rb.corner_clearing
                    + 0.40 * rb.damage_taken
                    + 0.40 * rb.deaths
                    + 0.35 * rb.shot_volume
                    + 0.30 * rb.alive_and_engaged
            }
            Self::Flank => {
                rb.total
                    + 0.75 * rb.bhop_speed
                    + 0.60 * rb.movement_efficiency
                    + 0.65 * rb.map_coverage
                    + 0.60 * rb.combat_while_moving
                    + 0.35 * rb.corner_clearing
                    + 0.35 * rb.stuck_penalty
                    + 0.25 * st.max_bhop_chain.min(10.0)
            }
        }
    }

    fn best_filename(self, mode: TrainMode) -> String {
        match self {
            Self::General => format!("krbot_rl_{}_best.krbot", mode.as_str()),
            _ => format!("{}.krbot", self.artifact_stem()),
        }
    }

    fn epoch_filename(self, mode: TrainMode, round: usize, epoch: usize) -> String {
        match self {
            Self::General => format!(
                "krbot_rl_{}_r{:03}_epoch{:02}.krbot",
                mode.as_str(),
                round,
                epoch
            ),
            _ => format!(
                "krbot_rl_{}_{}_r{:03}_epoch{:02}.krbot",
                mode.as_str(),
                self.artifact_stem(),
                round,
                epoch
            ),
        }
    }
}

struct Config {
    init_weights: String,
    init_source: &'static str,
    cs2_krdemo: String,
    map_dir: Option<String>,
    out_dir: PathBuf,
    inbox_dir: Option<PathBuf>,
    league_dir: Option<PathBuf>,
    mode: TrainMode,
    role: TrainRole,
    rounds: usize,
    epochs: usize,
    pop_size: usize,
    sigma: f32,
    lr: f32,
    anchor_decay: f32,
    threads: usize,
    seed: u64,
    eval_seeds_train: usize,
    harness_bin: Option<String>,
    harness_seeds: String,
    harness_ticks: usize,
    harness_weight: f32,
    arena_lib: Option<String>,
    arena_bin: Option<String>,
    arena_cfg: ArenaConfig,
    arena_weight: f32,
    post_url: Option<String>,
    worker_id: String,
    wave_tag: String,
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn resolve_init_weights(explicit: Option<String>) -> (String, &'static str) {
    if let Some(p) = explicit {
        return (p, "cli");
    }
    if Path::new(DEFAULT_SEED_WEIGHTS).is_file() {
        return (DEFAULT_SEED_WEIGHTS.to_string(), "champion_beats_kn");
    }
    if Path::new(DEFAULT_CHAMPION_WEIGHTS).is_file() {
        return (DEFAULT_CHAMPION_WEIGHTS.to_string(), "fallback_champion");
    }
    (DEFAULT_SEED_WEIGHTS.to_string(), "missing_default")
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn print_help() {
    println!("krbot-rl-train: Pure Rust + C11 Antithetic NES + PFSP League trainer for KRBOT1 (15,438 params)");
    println!("  --init-weights <path>    Initial KRBOT1 weights (default champion_beats_kn.krbot, fallback champion.krbot)");
    println!("  --cs2-krdemo <path>      CS2 KRDEMO1 shard path");
    println!("  --map-dir <path>         Optional map geometry dir (default KN_MAP_DIR)");
    println!("  --out-dir <dir>          Output directory for epoch .krbot checkpoints");
    println!("  --inbox-dir <dir>        Optional local inbox dir for timestamped candidate .krbot emission (Track D)");
    println!("  --league-dir <dir>       Optional PFSP league dir of past champion .krbot opponents");
    println!("  --mode <m>               krunker|cs2|kewl|roblox|multi (default multi)");
    println!("  --role <r>               general|point|support|flank reward-shaping preset (default general)");
    println!("  --rounds <N>             Training rounds, 0 = continuous 24/7 loop (default 1)");
    println!("  --epochs <N>             Number of NES epochs per round (default 12)");
    println!("  --pop-size <N>           Population size, rounded to even >=2 (default 24)");
    println!("  --sigma <F>              NES perturbation std (default 0.015)");
    println!("  --lr <F>                 Adam learning rate (default 0.008)");
    println!("  --anchor-decay <F>       L2 anchor pull toward init weights (default 0.0)");
    println!("  --threads <N>            Worker threads (default CPU count)");
    println!("  --seed <U64>             RNG seed (default 20261225)");
    println!("  --train-seeds <N>        Seeds per candidate rollout, 1..=10 (default 5)");
    println!("  --harness-bin <path>     Optional krunkbots-harness binary for harness-anchored Krunker RL");
    println!("  --harness-seeds <csv>    Inner NES harness seeds (default 101,202,303)");
    println!("  --harness-ticks <N>      Inner NES harness ticks (default 450; epoch-end uses 10-seed 900)");
    println!("  --harness-weight <F>     Weight on harness_score vs rl_env reward (default 0.75)");
    println!("  --arena-lib <path>       Optional libkn_arena_bench.so for zero-subprocess in-process C11 oracle");
    println!("  --arena-bin <path>       Optional kn_arena_bench binary for persistent --serve oracle (zero fork per candidate)");
    println!("  --arena-opponents <N>    Opponents per arena match (default 4 for 1v4)");
    println!("  --arena-seeds <N>        Seeds per map/tier for arena oracle (default 1)");
    println!("  --arena-duration <F>     Seconds per arena match (default 15.0)");
    println!("  --arena-hz <F>           Arena sim Hz (default 30.0)");
    println!("  --arena-tiers <t>        hard|expert|both (default both)");
    println!("  --arena-split <s>        all|train|heldout (default all)");
    println!("  --arena-weight <F>       Weight on arena_score vs rl_env reward (default 0.75)");
    println!("  --post-url <url>         Optional checkpoint upload URL (e.g. https://krunkbots.int.eli.gift/ckpt)");
    println!("  --worker-id <id>         Upload worker id (default 0)");
    println!("  --wave-tag <tag>         Upload wave tag (default native-pfsp-rl)");
}

fn parse_config(args: &[String]) -> Result<Config, String> {
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mode_str = arg_val(args, "--mode").unwrap_or_else(|| "multi".to_string());
    let mode = TrainMode::from_str(&mode_str)?;
    let role_str = arg_val(args, "--role").unwrap_or_else(|| "general".to_string());
    let role = TrainRole::from_str(&role_str)?;
    let pop_raw: usize = arg_val(args, "--pop-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let pop_size = (pop_raw.max(2) + 1) & !1;
    let (init_weights, init_source) = resolve_init_weights(arg_val(args, "--init-weights"));
    Ok(Config {
        init_weights,
        init_source,
        cs2_krdemo: arg_val(args, "--cs2-krdemo")
            .unwrap_or_else(|| DEFAULT_CS2_KRDEMO.to_string()),
        map_dir: arg_val(args, "--map-dir"),
        out_dir: PathBuf::from(
            arg_val(args, "--out-dir").unwrap_or_else(|| "/tmp/rl_ckpt".to_string()),
        ),
        inbox_dir: arg_val(args, "--inbox-dir").map(PathBuf::from),
        league_dir: arg_val(args, "--league-dir").map(PathBuf::from),
        mode,
        role,
        rounds: arg_val(args, "--rounds")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1),
        epochs: arg_val(args, "--epochs")
            .and_then(|s| s.parse().ok())
            .unwrap_or(12),
        pop_size,
        sigma: arg_val(args, "--sigma")
            .and_then(|s| s.parse().ok())
            .unwrap_or(if mode == TrainMode::Cs2 { 0.01 } else { 0.015 }),
        lr: arg_val(args, "--lr")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.008),
        anchor_decay: arg_val(args, "--anchor-decay")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0),
        threads: arg_val(args, "--threads")
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_threads)
            .max(1),
        seed: arg_val(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(20261225),
        eval_seeds_train: arg_val(args, "--train-seeds")
            .and_then(|s| s.parse().ok())
            .unwrap_or(5)
            .clamp(1, EVAL_SEEDS_10.len()),
        harness_bin: arg_val(args, "--harness-bin"),
        harness_seeds: arg_val(args, "--harness-seeds")
            .unwrap_or_else(|| "101,202,303".to_string()),
        harness_ticks: arg_val(args, "--harness-ticks")
            .and_then(|s| s.parse().ok())
            .unwrap_or(450),
        harness_weight: arg_val(args, "--harness-weight")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.75),
        arena_lib: arg_val(args, "--arena-lib").or_else(|| {
            if args.iter().any(|a| a == "--arena-oracle") && Path::new(DEFAULT_ARENA_LIB).is_file() {
                Some(DEFAULT_ARENA_LIB.to_string())
            } else {
                None
            }
        }),
        arena_bin: arg_val(args, "--arena-bin").or_else(|| {
            if args.iter().any(|a| a == "--arena-oracle") && !Path::new(DEFAULT_ARENA_LIB).is_file() {
                Some(DEFAULT_ARENA_BIN.to_string())
            } else {
                None
            }
        }),
        arena_cfg: {
            let tier_s = arg_val(args, "--arena-tiers").unwrap_or_else(|| "both".to_string());
            let (run_hard, run_expert) = match tier_s.as_str() {
                "hard" => (1, 0),
                "expert" => (0, 1),
                "both" => (1, 1),
                other => return Err(format!("invalid --arena-tiers '{other}'")),
            };
            let split_s = arg_val(args, "--arena-split").unwrap_or_else(|| "all".to_string());
            let (run_train, run_heldout) = match split_s.as_str() {
                "train" => (1, 0),
                "heldout" => (0, 1),
                "all" => (1, 1),
                other => return Err(format!("invalid --arena-split '{other}'")),
            };
            ArenaConfig {
                seeds: arg_val(args, "--arena-seeds")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(1)
                    .max(1),
                duration_s: arg_val(args, "--arena-duration")
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(15.0)
                    .max(5.0),
                hz: arg_val(args, "--arena-hz")
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(30.0)
                    .max(15.0),
                opponents: arg_val(args, "--arena-opponents")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(4)
                    .clamp(1, 8),
                run_hard,
                run_expert,
                run_train,
                run_heldout,
            }
        },
        arena_weight: arg_val(args, "--arena-weight")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.75),
        post_url: arg_val(args, "--post-url"),
        worker_id: arg_val(args, "--worker-id").unwrap_or_else(|| "0".to_string()),
        wave_tag: arg_val(args, "--wave-tag").unwrap_or_else(|| "native-pfsp-rl".to_string()),
    })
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

/// Exact left-to-right IEEE-754 MLP forward pass matching `kr_bot_core` bit-for-bit.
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

/// Pure-Rust SHA-256 (FIPS 180-4) with zero external dependencies.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{:08x}", word));
    }
    hex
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

#[derive(Clone, Copy)]
struct NextbotSeedRef {
    stats: EpisodeStats,
    reward: RewardBreakdown,
}

fn precompute_nextbot_10seeds(map_dir: Option<&str>) -> Result<Vec<NextbotSeedRef>, String> {
    let mut env = KrunkerEnv::new(map_dir).map_err(|rc| format!("KrunkerEnv init failed: {rc}"))?;
    let mut out = Vec::with_capacity(EVAL_SEEDS_10.len());
    for (idx, &seed) in EVAL_SEEDS_10.iter().enumerate() {
        env.set_map_index((idx % 5) as i32);
        env.set_mode_id(2);
        let _ = env.reset(seed);
        loop {
            let act = NextbotOpponent::act(&env);
            let sr = env.step(&act);
            if sr.done {
                break;
            }
        }
        out.push(NextbotSeedRef {
            stats: env.stats(),
            reward: env.reward_breakdown(),
        });
    }
    Ok(out)
}

struct LeagueOpponent {
    name: String,
    sha12: String,
    refs: Vec<NextbotSeedRef>,
    pfsp_weight: f64,
    last_wr: f64,
}

fn precompute_policy_10seeds(
    map_dir: Option<&str>,
    params: &[f32],
) -> Result<Vec<NextbotSeedRef>, String> {
    let mut env = KrunkerEnv::new(map_dir).map_err(|rc| format!("KrunkerEnv init failed: {rc}"))?;
    let mut out = Vec::with_capacity(EVAL_SEEDS_10.len());
    for (idx, &seed) in EVAL_SEEDS_10.iter().enumerate() {
        env.set_map_index((idx % 5) as i32);
        env.set_mode_id(2);
        let mut obs = env.reset(seed);
        loop {
            let act = forward_params(params, &obs);
            let sr = env.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        out.push(NextbotSeedRef {
            stats: env.stats(),
            reward: env.reward_breakdown(),
        });
    }
    Ok(out)
}

fn load_league_pool(
    map_dir: Option<&str>,
    nb_refs: &[NextbotSeedRef],
    league_dir: Option<&Path>,
    max_opponents: usize,
) -> Vec<LeagueOpponent> {
    let mut pool = Vec::new();
    pool.push(LeagueOpponent {
        name: "nextbot_builtin".to_string(),
        sha12: "builtin".to_string(),
        refs: nb_refs.to_vec(),
        pfsp_weight: 1.0,
        last_wr: 0.5,
    });
    let Some(dir) = league_dir else {
        return pool;
    };
    if let Err(e) = fs::create_dir_all(dir) {
        eprintln!(
            "[krbot-rl-train] WARN league_dir mkdir {} failed: {e}",
            dir.display()
        );
        return pool;
    }
    let mut entries: Vec<(std::time::SystemTime, PathBuf)> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|res| res.ok())
            .filter_map(|ent| {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) != Some("krbot") || !p.is_file() {
                    return None;
                }
                let mtime = ent
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                Some((mtime, p))
            })
            .collect(),
        Err(e) => {
            eprintln!(
                "[krbot-rl-train] WARN league_dir read {} failed: {e}",
                dir.display()
            );
            return pool;
        }
    };
    // Newest-first so the strongest recent champions enter the pool first.
    entries.sort_by(|a, b| b.0.cmp(&a.0));
    let mut seen_shas: Vec<String> = Vec::new();
    for (_, path) in entries {
        if pool.len() >= max_opponents + 1 {
            break;
        }
        let path_str = path.to_string_lossy().to_string();
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let sha12 = sha256_hex(&bytes)[..12].to_string();
        if seen_shas.contains(&sha12) {
            continue;
        }
        let params = match load_krbot_params(&path_str) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[krbot-rl-train] WARN skipping league ckpt {path_str}: {e}");
                continue;
            }
        };
        let refs = match precompute_policy_10seeds(map_dir, &params) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[krbot-rl-train] WARN league eval failed {path_str}: {e}");
                continue;
            }
        };
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("league")
            .to_string();
        seen_shas.push(sha12.clone());
        pool.push(LeagueOpponent {
            name,
            sha12,
            refs,
            pfsp_weight: 1.0,
            last_wr: 0.5,
        });
    }
    let norm = 1.0 / (pool.len().max(1) as f64);
    for opp in &mut pool {
        opp.pfsp_weight = norm;
    }
    pool
}

fn update_pfsp_weights(
    pool: &mut [LeagueOpponent],
    cand_refs: &[NextbotSeedRef],
) -> (f64, String) {
    if pool.is_empty() {
        return (0.0, "none".to_string());
    }
    let n = cand_refs.len().min(EVAL_SEEDS_10.len()).max(1) as f64;
    let mut raw_sum = 0.0f64;
    let mut wr_sum = 0.0f64;
    let mut hardest_name = String::new();
    let mut hardest_wr = 2.0f64;
    for opp in pool.iter_mut() {
        let mut wins = 0.0f64;
        for (idx, cr) in cand_refs.iter().enumerate() {
            let cmp = compare_h2h(&cr.stats, &cr.reward, &opp.refs[idx]);
            if cmp > 0 {
                wins += 1.0;
            } else if cmp == 0 {
                wins += 0.35;
            }
        }
        let wr = (wins / n).clamp(0.0, 1.0);
        opp.last_wr = wr;
        wr_sum += wr;
        let w = (1.0 - wr).max(0.0).powf(PFSP_POWER).max(PFSP_MIN_WEIGHT);
        opp.pfsp_weight = w;
        raw_sum += w;
        if wr < hardest_wr {
            hardest_wr = wr;
            hardest_name = format!("{}:{}({:.0}%)", opp.name, opp.sha12, wr * 100.0);
        }
    }
    let inv = if raw_sum > 0.0 {
        1.0 / raw_sum
    } else {
        1.0 / (pool.len() as f64)
    };
    for opp in pool.iter_mut() {
        opp.pfsp_weight *= inv;
    }
    (wr_sum / (pool.len() as f64), hardest_name)
}

fn emit_inbox_candidate(
    inbox_dir: &Path,
    mode: TrainMode,
    role: TrainRole,
    round: usize,
    epoch: usize,
    sha256: &str,
    bytes: &[u8],
) -> Result<PathBuf, String> {
    let ts = unix_now_s();
    let sha12 = &sha256[..12.min(sha256.len())];
    let fname = if role == TrainRole::General {
        format!(
            "cand_{ts}_{}_r{round:03}_e{epoch:02}_{sha12}.krbot",
            mode.as_str()
        )
    } else {
        format!(
            "cand_{ts}_{}_{}_r{round:03}_e{epoch:02}_{sha12}.krbot",
            mode.as_str(),
            role.artifact_stem()
        )
    };
    let path = inbox_dir.join(fname);
    save_krbot_atomic(&path, bytes)?;
    Ok(path)
}

fn snapshot_league_champion(
    league_dir: &Path,
    mode: TrainMode,
    role: TrainRole,
    round: usize,
    epoch: usize,
    sha256: &str,
    bytes: &[u8],
) -> Result<Option<PathBuf>, String> {
    let sha12 = &sha256[..12.min(sha256.len())];
    fs::create_dir_all(league_dir)
        .map_err(|e| format!("mkdir {}: {e}", league_dir.display()))?;
    if let Ok(rd) = fs::read_dir(league_dir) {
        for ent in rd.filter_map(|r| r.ok()) {
            let name = ent.file_name().to_string_lossy().to_string();
            if name.contains(sha12) {
                return Ok(None);
            }
        }
    }
    let fname = if role == TrainRole::General {
        format!(
            "league_{}_r{round:03}_e{epoch:02}_{sha12}.krbot",
            mode.as_str()
        )
    } else {
        format!(
            "league_{}_{}_r{round:03}_e{epoch:02}_{sha12}.krbot",
            mode.as_str(),
            role.artifact_stem()
        )
    };
    let path = league_dir.join(fname);
    save_krbot_atomic(&path, bytes)?;
    Ok(Some(path))
}

#[inline]
fn compare_h2h(ch_st: &EpisodeStats, ch_rb: &RewardBreakdown, nb: &NextbotSeedRef) -> i32 {
    let ch_net = (ch_st.kills as i64) - (ch_st.deaths as i64);
    let nb_net = (nb.stats.kills as i64) - (nb.stats.deaths as i64);
    if ch_net > nb_net
        || (ch_net == nb_net && ch_st.kills > nb.stats.kills)
        || (ch_net == nb_net
            && ch_st.kills == nb.stats.kills
            && ch_rb.objective_progress > nb.reward.objective_progress + 1e-6)
    {
        1
    } else if nb_net > ch_net
        || (nb_net == ch_net && nb.stats.kills > ch_st.kills)
        || (nb_net == ch_net
            && nb.stats.kills == ch_st.kills
            && nb.reward.objective_progress > ch_rb.objective_progress + 1e-6)
    {
        -1
    } else {
        0
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Default, Debug)]
struct HarnessMetrics {
    win_rate: f64,
    decisive_wr: f64,
    wr_vs_hard: f64,
    kd: f64,
    land_acc: f64,
    top_spd: f64,
    overfit: f64,
    harness_score: f64,
}

fn json_find_value<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = s.find(&needle)?;
    let rest = s[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    Some(rest)
}

fn json_get_f64(s: &str, key: &str) -> Option<f64> {
    let rest = json_find_value(s, key)?;
    let mut end = 0usize;
    for (i, b) in rest.bytes().enumerate() {
        if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
            end = i + 1;
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    rest[..end].parse::<f64>().ok()
}

fn json_get_bool(s: &str, key: &str) -> Option<bool> {
    let rest = json_find_value(s, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn json_get_str<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let rest = json_find_value(s, key)?.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn parse_harness_json(txt: &str) -> Result<HarnessMetrics, String> {
    let lb = txt
        .find("\"leaderboard\"")
        .map(|i| &txt[i..])
        .ok_or_else(|| "harness json missing leaderboard".to_string())?;
    let ag = lb
        .find("\"simbots_pro_nn\"")
        .map(|i| &lb[i..])
        .ok_or_else(|| "harness json missing simbots_pro_nn".to_string())?;

    let win_rate = json_get_f64(ag, "win_rate")
        .ok_or_else(|| "harness json missing win_rate".to_string())?
        * 100.0;
    let kd = json_get_f64(ag, "kd_ratio_pooled").unwrap_or(0.0);
    let decisive_wr = ag
        .find("\"decisive_win_rate_wilson\"")
        .and_then(|i| json_get_f64(&ag[i..], "rate"))
        .unwrap_or(0.0)
        * 100.0;
    let land_acc = ag
        .find("\"landing_accuracy\"")
        .and_then(|i| json_get_f64(&ag[i..], "mean"))
        .unwrap_or(0.0)
        * 100.0;
    let top_spd = ag
        .find("\"top_speed_ups\"")
        .and_then(|i| json_get_f64(&ag[i..], "mean"))
        .unwrap_or(0.0);

    let mut overfit = 0.0f64;
    if let Some(ov_idx) = ag.find("\"overfit\"") {
        let ov = &ag[ov_idx..];
        let of_flag = json_get_bool(ov, "overfit_flag").unwrap_or(false);
        let wt = json_get_f64(ov, "win_rate_train").unwrap_or(0.0) * 100.0;
        let wh = json_get_f64(ov, "win_rate_heldout").unwrap_or(0.0) * 100.0;
        if of_flag || (wh - wt).abs() >= 10.0 {
            overfit = 1.0;
        }
    }

    let mut wr_vs_hard = 0.0f64;
    if let Some(pw_idx) = txt.find("\"pairwise\"") {
        let mut cursor = &txt[pw_idx..];
        while let Some(a_idx) = cursor.find("\"agent_a\"") {
            let sub = &cursor[a_idx..];
            let a = json_get_str(sub, "agent_a").unwrap_or("");
            let b = json_get_str(sub, "agent_b").unwrap_or("");
            if a == "simbots_pro_nn" && b == "cs2_proxy_hard" {
                if let Some(w_idx) = sub.find("\"win_rate_a_wilson\"") {
                    wr_vs_hard = json_get_f64(&sub[w_idx..], "rate").unwrap_or(0.0) * 100.0;
                }
                break;
            }
            cursor = &sub[9..];
        }
    }

    let harness_score = 0.45 * win_rate
        + 0.25 * wr_vs_hard
        + 15.0 * kd.min(3.0)
        + 0.10 * land_acc
        + 0.05 * top_spd.min(120.0)
        - 15.0 * overfit;

    Ok(HarnessMetrics {
        win_rate,
        decisive_wr,
        wr_vs_hard,
        kd,
        land_acc,
        top_spd,
        overfit,
        harness_score,
    })
}

fn run_harness_eval(
    harness_bin: &str,
    weights_path: &Path,
    seeds: &str,
    ticks: usize,
    tag: &str,
) -> Result<HarnessMetrics, String> {
    let json_path = PathBuf::from(format!("/tmp/krbot_h_{}_{}.json", std::process::id(), tag));
    let ticks_str = ticks.to_string();
    let status = Command::new(harness_bin)
        .args([
            "--train-maps",
            "burg,littletown,sandstorm",
            "--heldout-maps",
            "subzero,undergrowth,freight",
            "--seeds",
            seeds,
            "--ticks",
            &ticks_str,
            "--agents",
            HARNESS_AGENTS,
            "--weights",
        ])
        .arg(weights_path)
        .args(["--no-archive", "--json-out"])
        .arg(&json_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("spawn harness {harness_bin}: {e}"))?;

    let txt = fs::read_to_string(&json_path)
        .map_err(|e| format!("read harness json {}: {e}", json_path.display()));
    let _ = fs::remove_file(&json_path);
    if !status.success() {
        return Err(format!("harness exited with status {status}"));
    }
    parse_harness_json(&txt?)
}

struct WorkerEnvs {
    krunker: KrunkerEnv,
    kewl: KewlAdapterEnv,
    cs2: Cs2AdapterEnv,
    roblox: RobloxAdapterEnv,
}

struct SendWorkerEnvs(WorkerEnvs);
unsafe impl Send for SendWorkerEnvs {}

impl WorkerEnvs {
    fn new(map_dir: Option<&str>, cs2_krdemo: &str) -> Result<Self, String> {
        Ok(Self {
            krunker: KrunkerEnv::new(map_dir)
                .map_err(|rc| format!("KrunkerEnv init failed: {rc}"))?,
            kewl: KewlAdapterEnv::new(map_dir)
                .map_err(|rc| format!("KewlAdapterEnv init failed: {rc}"))?,
            cs2: Cs2AdapterEnv::from_krdemo_path(cs2_krdemo, 16384),
            roblox: RobloxAdapterEnv::new(),
        })
    }

    fn eval_fitness(
        &mut self,
        params: &[f32],
        init_theta: &[f32],
        mode: TrainMode,
        role: TrainRole,
        seed_indices: &[usize],
        league_pool: &[LeagueOpponent],
        harness_bin: Option<&str>,
        harness_seeds: &str,
        harness_ticks: usize,
        harness_weight: f32,
        arena_oracle: Option<&ArenaOracle>,
        arena_cfg: &ArenaConfig,
        arena_weight: f32,
        map_dir: Option<&str>,
        anchor_l2: f32,
        cand_tag: &str,
    ) -> f64 {
        let mut fitness = 0.0f64;

        if matches!(mode, TrainMode::Krunker | TrainMode::Multi) {
            let mut rew_sum = 0.0f64;
            let mut pfsp_wins = 0.0f64;
            let mut kills = 0u32;
            let mut deaths = 0u32;
            let mut fired = 0u32;
            let mut hit = 0u32;
            for &idx in seed_indices {
                let seed = EVAL_SEEDS_10[idx];
                self.krunker.set_map_index((idx % 5) as i32);
                self.krunker.set_mode_id(2);
                let mut obs = self.krunker.reset(seed);
                loop {
                    let act = forward_params(params, &obs);
                    let sr = self.krunker.step(&act);
                    obs = sr.obs;
                    if sr.done {
                        break;
                    }
                }
                let rb = self.krunker.reward_breakdown();
                let st = self.krunker.stats();
                rew_sum += role.shape_krunker_reward(&rb, &st);
                kills += st.kills;
                deaths += st.deaths;
                fired += st.shots_fired;
                hit += st.shots_hit;
                for opp in league_pool {
                    let cmp = compare_h2h(&st, &rb, &opp.refs[idx]);
                    if cmp > 0 {
                        pfsp_wins += opp.pfsp_weight;
                    } else if cmp == 0 {
                        pfsp_wins += 0.35 * opp.pfsp_weight;
                    }
                }
            }
            let n = seed_indices.len().max(1) as f64;
            let mean_rew = rew_sum / n;

            if mode == TrainMode::Krunker {
                if let Some(oracle) = arena_oracle {
                    let tmp_w = PathBuf::from(format!(
                        "/tmp/krbot_cand_{}_{}.krbot",
                        std::process::id(),
                        cand_tag
                    ));
                    let bytes = serialize_krbot_params(params);
                    let a_res = fs::write(&tmp_w, &bytes)
                        .map_err(|e| format!("write tmp weights: {e}"))
                        .and_then(|_| oracle.eval_file(&tmp_w, arena_cfg, map_dir));
                    let _ = fs::remove_file(&tmp_w);
                    let arena_score = match a_res {
                        Ok((rc, res)) => ArenaOracle::score_result_for_role(
                            rc,
                            &res,
                            arena_cfg.opponents,
                            role,
                        ),
                        Err(e) => {
                            eprintln!("[krbot-rl-train] WARN inner arena oracle failed ({cand_tag}): {e}");
                            return f64::NEG_INFINITY;
                        }
                    };
                    if arena_score.is_infinite() && arena_score.is_sign_negative() {
                        return f64::NEG_INFINITY;
                    }
                    let l2_dist = params
                        .iter()
                        .zip(init_theta.iter())
                        .map(|(&a, &b)| {
                            let d = (a - b) as f64;
                            d * d
                        })
                        .sum::<f64>()
                        .sqrt();
                    let aw = arena_weight as f64;
                    return aw * arena_score
                        + (1.0 - aw) * (mean_rew * 0.5)
                        - (anchor_l2 as f64) * l2_dist;
                }
                if let Some(hbin) = harness_bin {
                    let tmp_w = PathBuf::from(format!(
                        "/tmp/krbot_cand_{}_{}.krbot",
                        std::process::id(),
                        cand_tag
                    ));
                    let bytes = serialize_krbot_params(params);
                    let h_res = fs::write(&tmp_w, &bytes)
                        .map_err(|e| format!("write tmp weights: {e}"))
                        .and_then(|_| {
                            run_harness_eval(hbin, &tmp_w, harness_seeds, harness_ticks, cand_tag)
                        });
                    let _ = fs::remove_file(&tmp_w);
                    let harness_score = match h_res {
                        Ok(hm) => hm.harness_score,
                        Err(e) => {
                            eprintln!("[krbot-rl-train] WARN inner harness failed ({cand_tag}): {e}");
                            -100.0
                        }
                    };
                    let l2_dist = params
                        .iter()
                        .zip(init_theta.iter())
                        .map(|(&a, &b)| {
                            let d = (a - b) as f64;
                            d * d
                        })
                        .sum::<f64>()
                        .sqrt();
                    let hw = harness_weight as f64;
                    return hw * harness_score
                        + (1.0 - hw) * (mean_rew * 0.5)
                        - (anchor_l2 as f64) * l2_dist;
                }
            }

            let wr = pfsp_wins / n;
            let hit_rate = if fired > 0 {
                (hit as f64) / (fired as f64)
            } else {
                0.0
            };
            let kd_bonus = ((kills as f64) - 0.6 * (deaths as f64)) / n;
            let krunker_score = mean_rew + 25.0 * wr + 10.0 * hit_rate + 2.0 * kd_bonus;
            fitness += krunker_score;
        }

        if matches!(mode, TrainMode::Cs2 | TrainMode::Multi) && self.cs2.real_demo_loaded() {
            let mut agree_sum = 0.0f64;
            let mut rew_sum = 0.0f64;
            if mode == TrainMode::Cs2 {
                for &seed in &EVAL_SEEDS_10 {
                    let mut obs = self.cs2.reset(seed);
                    loop {
                        let act = forward_params(params, &obs);
                        let sr = self.cs2.step(&act);
                        obs = sr.obs;
                        if sr.done {
                            break;
                        }
                    }
                    agree_sum += self.cs2.mean_action_agreement();
                }
                return agree_sum / (EVAL_SEEDS_10.len() as f64);
            }
            for &idx in seed_indices {
                let seed = EVAL_SEEDS_10[idx];
                let mut obs = self.cs2.reset(seed);
                loop {
                    let act = forward_params(params, &obs);
                    let sr = self.cs2.step(&act);
                    obs = sr.obs;
                    if sr.done {
                        break;
                    }
                }
                agree_sum += self.cs2.mean_action_agreement();
                rew_sum += self.cs2.reward_breakdown().total;
            }
            let n = seed_indices.len().max(1) as f64;
            let cs2_score = 100.0 * (agree_sum / n) + (rew_sum / n);
            fitness += 0.40 * cs2_score;
        }

        if matches!(mode, TrainMode::Kewl | TrainMode::Multi) {
            let mut rew_sum = 0.0f64;
            if mode == TrainMode::Kewl {
                for &seed in &EVAL_SEEDS_10 {
                    let mut obs = self.kewl.reset(seed);
                    loop {
                        let act = forward_params(params, &obs);
                        let sr = self.kewl.step(&act);
                        obs = sr.obs;
                        if sr.done {
                            break;
                        }
                    }
                    rew_sum += self.kewl.reward_breakdown().total;
                }
                return rew_sum / (EVAL_SEEDS_10.len() as f64);
            }
            for &idx in seed_indices {
                let seed = EVAL_SEEDS_10[idx];
                let mut obs = self.kewl.reset(seed);
                loop {
                    let act = forward_params(params, &obs);
                    let sr = self.kewl.step(&act);
                    obs = sr.obs;
                    if sr.done {
                        break;
                    }
                }
                rew_sum += self.kewl.reward_breakdown().total;
            }
            let n = seed_indices.len().max(1) as f64;
            let kewl_rew = rew_sum / n;
            fitness += 0.25 * kewl_rew;
        }

        if matches!(mode, TrainMode::Roblox | TrainMode::Multi) {
            let mut rew_sum = 0.0f64;
            for &idx in seed_indices {
                let seed = EVAL_SEEDS_10[idx];
                let mut obs = self.roblox.reset(seed);
                loop {
                    let act = forward_params(params, &obs);
                    let sr = self.roblox.step(&act);
                    obs = sr.obs;
                    if sr.done {
                        break;
                    }
                }
                rew_sum += self.roblox.reward_breakdown().total;
            }
            let n = seed_indices.len().max(1) as f64;
            let roblox_rew = rew_sum / n;
            fitness += if mode == TrainMode::Multi {
                0.40 * roblox_rew
            } else {
                roblox_rew
            };
        }

        fitness
    }
}

struct EpochEval {
    mean_reward: f64,
    aim_comp_pct: f64,
    hit_rate_pct: f64,
    ttfs_s: f64,
    kd: f64,
    champ_wr_pct: f64,
    dec_wr_pct: f64,
    nextbot_wr_pct: f64,
    cs2_agree: f64,
    cs2_rew: f64,
    kewl_rew: f64,
    roblox_rew: f64,
    harness: Option<HarnessMetrics>,
    arena: Option<ArenaBatchResult>,
    selection_score: f64,
}

fn evaluate_full_epoch(
    ckpt_path: &Path,
    params: &[f32],
    mode: TrainMode,
    role: TrainRole,
    map_dir: Option<&str>,
    cs2_krdemo: &str,
    nb_refs: &[NextbotSeedRef],
    harness_bin: Option<&str>,
    arena_oracle: Option<&ArenaOracle>,
    arena_cfg: &ArenaConfig,
    epoch: usize,
) -> Result<EpochEval, String> {
    let ckpt_str = ckpt_path.to_string_lossy().to_string();
    ffi::load_policy_file(&ckpt_str)
        .map_err(|rc| format!("load_policy_file({ckpt_str}) failed: rc={rc}"))?;

    let mut envs = WorkerEnvs::new(map_dir, cs2_krdemo)?;
    let n = EVAL_SEEDS_10.len() as f64;

    if mode == TrainMode::Cs2 {
        let mut cs2_agree_sum = 0.0f64;
        let mut cs2_rew_sum = 0.0f64;
        if envs.cs2.real_demo_loaded() {
            for &seed in &EVAL_SEEDS_10 {
                let mut obs = envs.cs2.reset(seed);
                loop {
                    let act = forward_params(params, &obs);
                    let sr = envs.cs2.step(&act);
                    obs = sr.obs;
                    if sr.done {
                        break;
                    }
                }
                cs2_agree_sum += envs.cs2.mean_action_agreement();
                cs2_rew_sum += envs.cs2.reward_breakdown().total;
            }
        }
        let cs2_agree = cs2_agree_sum / n;
        let cs2_rew = cs2_rew_sum / n;
        return Ok(EpochEval {
            mean_reward: 0.0,
            aim_comp_pct: 0.0,
            hit_rate_pct: 0.0,
            ttfs_s: 0.0,
            kd: 0.0,
            champ_wr_pct: 0.0,
            dec_wr_pct: 0.0,
            nextbot_wr_pct: 0.0,
            cs2_agree,
            cs2_rew,
            kewl_rew: 0.0,
            roblox_rew: 0.0,
            harness: None,
            arena: None,
            selection_score: cs2_agree,
        });
    }

    if mode == TrainMode::Kewl {
        let mut kewl_rew_sum = 0.0f64;
        for &seed in &EVAL_SEEDS_10 {
            let mut obs = envs.kewl.reset(seed);
            loop {
                let act = forward_params(params, &obs);
                let sr = envs.kewl.step(&act);
                obs = sr.obs;
                if sr.done {
                    break;
                }
            }
            kewl_rew_sum += envs.kewl.reward_breakdown().total;
        }
        let kewl_rew = kewl_rew_sum / n;
        return Ok(EpochEval {
            mean_reward: 0.0,
            aim_comp_pct: 0.0,
            hit_rate_pct: 0.0,
            ttfs_s: 0.0,
            kd: 0.0,
            champ_wr_pct: 0.0,
            dec_wr_pct: 0.0,
            nextbot_wr_pct: 0.0,
            cs2_agree: 0.0,
            cs2_rew: 0.0,
            kewl_rew,
            roblox_rew: 0.0,
            harness: None,
            arena: None,
            selection_score: kewl_rew,
        });
    }

    let mut krunker_rew_sum = 0.0f64;
    let mut kills = 0u32;
    let mut deaths = 0u32;
    let mut fired = 0u32;
    let mut hit = 0u32;
    let mut ttfs_sum = 0.0f64;
    let mut champ_wins = 0u32;
    let mut nb_wins = 0u32;

    for (idx, &seed) in EVAL_SEEDS_10.iter().enumerate() {
        envs.krunker.set_map_index((idx % 5) as i32);
        envs.krunker.set_mode_id(2);
        let mut obs = envs.krunker.reset(seed);
        loop {
            let act = forward_params(params, &obs);
            let sr = envs.krunker.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        let rb = envs.krunker.reward_breakdown();
        let st = envs.krunker.stats();
        krunker_rew_sum += role.shape_krunker_reward(&rb, &st);
        kills += st.kills;
        deaths += st.deaths;
        fired += st.shots_fired;
        hit += st.shots_hit;
        ttfs_sum += st.time_to_first_shot_s.max(0.0);
        let cmp = compare_h2h(&st, &rb, &nb_refs[idx]);
        if cmp > 0 {
            champ_wins += 1;
        } else if cmp < 0 {
            nb_wins += 1;
        }
    }

    let mean_reward = krunker_rew_sum / n;
    let hit_rate_pct = if fired > 0 {
        100.0 * (hit as f64) / (fired as f64)
    } else {
        0.0
    };
    let ttfs_s = ttfs_sum / n;
    let kd = (kills as f64) / (deaths.max(1) as f64);
    let champ_wr_pct = 100.0 * (champ_wins as f64) / n;
    let nextbot_wr_pct = 100.0 * (nb_wins as f64) / n;
    let dec_wr_pct = 100.0 * (champ_wins as f64) / ((champ_wins + nb_wins).max(1) as f64);

    if mode == TrainMode::Krunker {
        if let Some(oracle) = arena_oracle {
            let (rc, res) = oracle.eval_file(ckpt_path, arena_cfg, map_dir)?;
            let score =
                ArenaOracle::score_result_for_role(rc, &res, arena_cfg.opponents, role);
            return Ok(EpochEval {
                mean_reward,
                aim_comp_pct: 0.0,
                hit_rate_pct,
                ttfs_s,
                kd,
                champ_wr_pct,
                dec_wr_pct,
                nextbot_wr_pct,
                cs2_agree: 0.0,
                cs2_rew: 0.0,
                kewl_rew: 0.0,
                roblox_rew: 0.0,
                harness: None,
                arena: Some(res),
                selection_score: score,
            });
        }
        if let Some(hbin) = harness_bin {
            let tag = format!("ep{epoch}_full");
            let hm = run_harness_eval(
                hbin,
                ckpt_path,
                HARNESS_FULL_SEEDS,
                HARNESS_FULL_TICKS,
                &tag,
            )?;
            return Ok(EpochEval {
                mean_reward,
                aim_comp_pct: 0.0,
                hit_rate_pct,
                ttfs_s,
                kd,
                champ_wr_pct,
                dec_wr_pct,
                nextbot_wr_pct,
                cs2_agree: 0.0,
                cs2_rew: 0.0,
                kewl_rew: 0.0,
                roblox_rew: 0.0,
                harness: Some(hm),
                arena: None,
                selection_score: hm.harness_score,
            });
        }
    }

    let aim_report = evaluate_champion_aim_8drills(AIM_DEFAULT_EPISODES);
    let aim_comp_pct = aim_report.aim_composite_pct;

    let mut cs2_agree_sum = 0.0f64;
    let mut cs2_rew_sum = 0.0f64;
    if envs.cs2.real_demo_loaded() {
        for &seed in &EVAL_SEEDS_10 {
            let mut obs = envs.cs2.reset(seed);
            loop {
                let act = forward_params(params, &obs);
                let sr = envs.cs2.step(&act);
                obs = sr.obs;
                if sr.done {
                    break;
                }
            }
            cs2_agree_sum += envs.cs2.mean_action_agreement();
            cs2_rew_sum += envs.cs2.reward_breakdown().total;
        }
    }
    let cs2_agree = cs2_agree_sum / n;
    let cs2_rew = cs2_rew_sum / n;

    let mut kewl_rew_sum = 0.0f64;
    for &seed in &EVAL_SEEDS_10 {
        let mut obs = envs.kewl.reset(seed);
        loop {
            let act = forward_params(params, &obs);
            let sr = envs.kewl.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        kewl_rew_sum += envs.kewl.reward_breakdown().total;
    }
    let kewl_rew = kewl_rew_sum / n;

    let mut roblox_rew_sum = 0.0f64;
    for &seed in &EVAL_SEEDS_10 {
        let mut obs = envs.roblox.reset(seed);
        loop {
            let act = forward_params(params, &obs);
            let sr = envs.roblox.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        roblox_rew_sum += envs.roblox.reward_breakdown().total;
    }
    let roblox_rew = roblox_rew_sum / n;

    let selection_score = match mode {
        TrainMode::Krunker => mean_reward + 0.5 * champ_wr_pct + 0.25 * aim_comp_pct + 10.0 * kd,
        TrainMode::Cs2 => 100.0 * cs2_agree,
        TrainMode::Kewl => kewl_rew,
        TrainMode::Roblox => roblox_rew,
        TrainMode::Multi => {
            mean_reward
                + 0.4 * champ_wr_pct
                + 0.2 * aim_comp_pct
                + 40.0 * cs2_agree
                + 0.25 * kewl_rew
                + 0.40 * roblox_rew
        }
    };

    Ok(EpochEval {
        mean_reward,
        aim_comp_pct,
        hit_rate_pct,
        ttfs_s,
        kd,
        champ_wr_pct,
        dec_wr_pct,
        nextbot_wr_pct,
        cs2_agree,
        cs2_rew,
        kewl_rew,
        roblox_rew,
        harness: None,
        arena: None,
        selection_score,
    })
}

fn upload_checkpoint(
    post_url: &str,
    worker_id: &str,
    wave_tag: &str,
    local_path: &Path,
    sha256: &str,
) -> Result<String, String> {
    let fname = local_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid checkpoint filename".to_string())?;
    let file_arg = format!(
        "file=@{};filename={};type=application/octet-stream",
        local_path.display(),
        fname
    );
    let out = Command::new("curl")
        .args([
            "-sS",
            "-m",
            "60",
            "-w",
            " HTTP_STATUS:%{http_code}",
            "-X",
            "POST",
            "-H",
            &format!("X-Krunkbots-Worker: {worker_id}"),
            "-H",
            &format!("X-Krunkbots-Wave: {wave_tag}"),
            "-H",
            &format!("X-Krunkbots-Filename: {fname}"),
            "-H",
            &format!("X-Krunkbots-Sha256: {sha256}"),
            "-F",
            &format!("worker_id={worker_id}"),
            "-F",
            &format!("wave_tag={wave_tag}"),
            "-F",
            &format!("filename={fname}"),
            "-F",
            &format!("sha256={sha256}"),
            "-F",
            &file_arg,
            post_url,
        ])
        .output()
        .map_err(|e| format!("spawn curl: {e}"))?;
    let body = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() && (body.contains("HTTP_STATUS:200") || body.contains("HTTP_STATUS:201"))
    {
        Ok(body)
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(format!("upload failed ({}): {} {}", out.status, body, err))
    }
}

fn print_epoch_line(epoch: usize, mode: TrainMode, role: TrainRole, sha256: &str, ev: &EpochEval) {
    let prefix = &sha256[..12.min(sha256.len())];
    if mode == TrainMode::Krunker {
        if let Some(ar) = ev.arena {
            println!(
                "EPOCH {} mode=krunker role={} sha256={} arena_wr={:.2}% arena_dec_wr={:.2}% arena_kd={:.3} arena_spm={:.2} arena_vis={} arena_mute={} arena_score={:.3} rl_rew={:.4} nextbot_wr={:.1}%",
                epoch,
                role.as_str(),
                prefix,
                ar.wr * 100.0,
                ar.dec_wr * 100.0,
                ar.kd,
                ar.shots_per_match,
                ar.vis_seen,
                ar.mute_fail,
                ev.selection_score,
                ev.mean_reward,
                ev.nextbot_wr_pct
            );
            let _ = std::io::stdout().flush();
            return;
        }
        if let Some(hm) = ev.harness {
            println!(
                "EPOCH {} mode=krunker role={} sha256={} harness_wr={:.2}% harness_dec_wr={:.2}% harness_kd={:.3} harness_land={:.2}% harness_score={:.3} rl_rew={:.4} nextbot_wr={:.1}%",
                epoch,
                role.as_str(),
                prefix,
                hm.win_rate,
                hm.decisive_wr,
                hm.kd,
                hm.land_acc,
                hm.harness_score,
                ev.mean_reward,
                ev.nextbot_wr_pct
            );
            let _ = std::io::stdout().flush();
            return;
        }
    } else if mode == TrainMode::Cs2 {
        println!(
            "EPOCH {} mode=cs2 role={} sha256={} cs2_agree={:.6} cs2_rew={:.4}",
            epoch,
            role.as_str(),
            prefix,
            ev.cs2_agree,
            ev.cs2_rew
        );
        let _ = std::io::stdout().flush();
        return;
    } else if mode == TrainMode::Kewl {
        println!(
            "EPOCH {} mode=kewl role={} sha256={} kewl_rew={:.4}",
            epoch,
            role.as_str(),
            prefix,
            ev.kewl_rew
        );
        let _ = std::io::stdout().flush();
        return;
    }
    println!(
        "EPOCH {} mode={} role={} sha256={} mean_reward={:.4} aim_comp={:.2}% hit_rate={:.2}% ttfs_s={:.3} kd={:.3} champ_wr={:.1}% dec_wr={:.1}% nextbot_wr={:.1}% cs2_agree={:.4} kewl_rew={:.4} roblox_rew={:.4}",
        epoch,
        mode.as_str(),
        role.as_str(),
        prefix,
        ev.mean_reward,
        ev.aim_comp_pct,
        ev.hit_rate_pct,
        ev.ttfs_s,
        ev.kd,
        ev.champ_wr_pct,
        ev.dec_wr_pct,
        ev.nextbot_wr_pct,
        ev.cs2_agree,
        ev.kewl_rew,
        ev.roblox_rew
    );
    let _ = std::io::stdout().flush();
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

    fs::create_dir_all(&cfg.out_dir).unwrap_or_else(|e| {
        eprintln!("error: create out_dir {}: {e}", cfg.out_dir.display());
        std::process::exit(1);
    });
    if let Some(ref inbox) = cfg.inbox_dir {
        fs::create_dir_all(inbox).unwrap_or_else(|e| {
            eprintln!("error: create inbox_dir {}: {e}", inbox.display());
            std::process::exit(1);
        });
    }
    if let Some(ref league) = cfg.league_dir {
        fs::create_dir_all(league).unwrap_or_else(|e| {
            eprintln!("error: create league_dir {}: {e}", league.display());
            std::process::exit(1);
        });
    }

    let init_theta = load_krbot_params(&cfg.init_weights).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let init_bytes = serialize_krbot_params(&init_theta);
    let init_sha = sha256_hex(&init_bytes);
    let mut theta = init_theta.clone();

    // Verify exact bit parity of forward_params against kr_bot_core on startup.
    ffi::load_policy_file(&cfg.init_weights).unwrap_or_else(|rc| {
        eprintln!("error: load_policy_file failed: rc={rc}");
        std::process::exit(1);
    });
    let probe_obs = [0.125f32; OBS_DIM];
    let c_act = ffi::infer_policy_action(&probe_obs).expect("infer_policy_action failed");
    let r_act = forward_params(&theta, &probe_obs);
    let max_diff = c_act
        .iter()
        .zip(r_act.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[krbot-rl-train] init={} source={} sha12={} mode={} role={} role_stem={} rounds={} epochs={} pop={} sigma={} lr={} anchor_decay={} threads={} inbox={} league={} forward_parity_err={:.3e}",
        cfg.init_weights,
        cfg.init_source,
        &init_sha[..12],
        cfg.mode.as_str(),
        cfg.role.as_str(),
        cfg.role.artifact_stem(),
        cfg.rounds,
        cfg.epochs,
        cfg.pop_size,
        cfg.sigma,
        cfg.lr,
        cfg.anchor_decay,
        cfg.threads,
        cfg.inbox_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_string()),
        cfg.league_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_string()),
        max_diff
    );

    let arena_oracle: Option<ArenaOracle> = if let Some(path) = cfg.arena_lib.as_deref() {
        let o = ArenaOracle::open(path).unwrap_or_else(|e| {
            eprintln!("error: failed to load --arena-lib {path}: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "[krbot-rl-train] arena_oracle={} (in-process C11 lib) opp={} seeds={} dur={:.1}s hz={:.1} weight={:.2}",
            o.path, cfg.arena_cfg.opponents, cfg.arena_cfg.seeds, cfg.arena_cfg.duration_s, cfg.arena_cfg.hz, cfg.arena_weight
        );
        Some(o)
    } else if let Some(path) = cfg.arena_bin.as_deref() {
        let o = ArenaOracle::open_server(path).unwrap_or_else(|e| {
            eprintln!("error: failed to start --arena-bin {path}: {e}");
            std::process::exit(1);
        });
        eprintln!(
            "[krbot-rl-train] arena_oracle={} (persistent worker, zero fork per cand) opp={} seeds={} dur={:.1}s hz={:.1} weight={:.2}",
            o.path, cfg.arena_cfg.opponents, cfg.arena_cfg.seeds, cfg.arena_cfg.duration_s, cfg.arena_cfg.hz, cfg.arena_weight
        );
        Some(o)
    } else {
        None
    };

    let nb_refs = precompute_nextbot_10seeds(cfg.map_dir.as_deref()).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });

    // Epoch 0 baseline evaluation
    let ep0_bytes = serialize_krbot_params(&theta);
    let ep0_sha = sha256_hex(&ep0_bytes);
    let ep0_path = cfg.out_dir.join("krbot_rl_epoch00.krbot");
    save_krbot_atomic(&ep0_path, &ep0_bytes).expect("save epoch 0 failed");
    let ep0_eval = evaluate_full_epoch(
        &ep0_path,
        &theta,
        cfg.mode,
        cfg.role,
        cfg.map_dir.as_deref(),
        &cfg.cs2_krdemo,
        &nb_refs,
        cfg.harness_bin.as_deref(),
        arena_oracle.as_ref(),
        &cfg.arena_cfg,
        0,
    )
    .expect("epoch 0 eval failed");
    print_epoch_line(0, cfg.mode, cfg.role, &ep0_sha, &ep0_eval);

    let mut best_score = ep0_eval.selection_score;
    let mut best_wr = ep0_eval.arena.as_ref().map(|a| a.wr).unwrap_or(0.0);
    let mut best_epoch = 0usize;
    let mut best_theta = theta.clone();
    let mut best_sha = ep0_sha.clone();
    let mut sigma_scale: f32 = 1.0;
    let mut regress_streak: usize = 0;

    let half = cfg.pop_size / 2;
    let total_cands = half * 2;
    let n_threads = cfg.threads.min(total_cands).max(1);
    let mut worker_envs: Vec<SendWorkerEnvs> = (0..n_threads)
        .map(|_| {
            SendWorkerEnvs(
                WorkerEnvs::new(cfg.map_dir.as_deref(), cfg.cs2_krdemo.as_str())
                    .expect("worker env init failed"),
            )
        })
        .collect();
    let mut adam_m = vec![0.0f32; TOTAL_PARAMS];
    let mut adam_v = vec![0.0f32; TOTAL_PARAMS];
    let mut grad = vec![0.0f32; TOTAL_PARAMS];
    let beta1: f32 = 0.9;
    let beta2: f32 = 0.999;
    let adam_eps: f32 = 1e-8;

    let train_t0 = Instant::now();
    let mut round = 1usize;
    loop {
        if cfg.rounds > 0 && round > cfg.rounds {
            break;
        }
        let round_t0 = Instant::now();
        adam_m.fill(0.0);
        adam_v.fill(0.0);
        let round_start_score = best_score;

        let mut league_pool = load_league_pool(
            cfg.map_dir.as_deref(),
            &nb_refs,
            cfg.league_dir.as_deref(),
            MAX_LEAGUE_OPPONENTS,
        );
        if let Ok(cur_refs) = precompute_policy_10seeds(cfg.map_dir.as_deref(), &theta) {
            let (mean_lwr, hardest) = update_pfsp_weights(&mut league_pool, &cur_refs);
            eprintln!(
                "[krbot-rl-train] ROUND {} start league_size={} pfsp_mean_wr={:.1}% hardest={}",
                round,
                league_pool.len(),
                mean_lwr * 100.0,
                hardest
            );
        } else {
            eprintln!(
                "[krbot-rl-train] ROUND {} start league_size={}",
                round,
                league_pool.len()
            );
        }

        let mut last_inbox_path = String::from("none");
        for epoch in 1..=cfg.epochs {
            let ep_t0 = Instant::now();
            let sigma_t = (cfg.sigma
                * sigma_scale
                * (1.0 - 0.35 * ((epoch - 1) as f32 / cfg.epochs.max(1) as f32)))
                .max(cfg.sigma * 0.25);

            // Rotate training seed subset each epoch so all 10 seeds get coverage.
            let mut seed_indices = Vec::with_capacity(cfg.eval_seeds_train);
            for k in 0..cfg.eval_seeds_train {
                seed_indices.push(((round - 1) * 2 + (epoch - 1) * 3 + k) % EVAL_SEEDS_10.len());
            }

            // Pre-sample antithetic noise vectors for this epoch.
            let noises: Vec<Vec<f32>> = (0..half)
                .map(|p| {
                    let s = cfg
                        .seed
                        .wrapping_add((round as u64).wrapping_mul(0xD1B54A32D192ED03))
                        .wrapping_add((epoch as u64).wrapping_mul(0x9E3779B97F4A7C15))
                        .wrapping_add((p as u64).wrapping_mul(0xBF58476D1CE4E5B9));
                    sample_noise(s)
                })
                .collect();

            // Evaluate all `2 * half` candidates in parallel across persistent worker envs.
            let mut fit_scores = vec![0.0f64; total_cands];
            let chunk_size = (total_cands + n_threads - 1) / n_threads;

            let theta_ref = &theta;
            let init_theta_ref = &init_theta;
            let noises_ref = &noises;
            let seed_idx_ref = &seed_indices;
            let league_ref = &league_pool;
            let harness_bin_ref = cfg.harness_bin.as_deref();
            let harness_seeds_ref = cfg.harness_seeds.as_str();
            let harness_ticks = cfg.harness_ticks;
            let harness_weight = cfg.harness_weight;
            let arena_oracle_ref = arena_oracle.as_ref();
            let arena_cfg_ref = &cfg.arena_cfg;
            let arena_weight = cfg.arena_weight;
            let map_dir_ref = cfg.map_dir.as_deref();
            let anchor_decay = cfg.anchor_decay;
            let mode = cfg.mode;
            let role = cfg.role;

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (t_idx, (envs_slot, out_slice)) in worker_envs
                    .iter_mut()
                    .zip(fit_scores.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let start_idx = t_idx * chunk_size;
                    handles.push(s.spawn(move || {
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
                            let cand_tag = format!("r{round}_e{epoch}_c{cand_idx}");
                            *slot = envs_slot.0.eval_fitness(
                                &cand_params,
                                init_theta_ref,
                                mode,
                                role,
                                seed_idx_ref,
                                league_ref,
                                harness_bin_ref,
                                harness_seeds_ref,
                                harness_ticks,
                                harness_weight,
                                arena_oracle_ref,
                                arena_cfg_ref,
                                arena_weight,
                                map_dir_ref,
                                anchor_decay,
                                &cand_tag,
                            );
                        }
                    }));
                }
                for h in handles {
                    h.join().expect("worker thread panicked");
                }
            });

            // Centered rank-normalized fitness shaping (insensitive to reward scale outliers).
            let mut order: Vec<usize> = (0..total_cands).collect();
            order.sort_by(|&a, &b| fit_scores[a].total_cmp(&fit_scores[b]));
            let mut shaped = vec![0.0f64; total_cands];
            let denom = (total_cands.saturating_sub(1)).max(1) as f64;
            for (rank, &idx) in order.iter().enumerate() {
                shaped[idx] = (rank as f64) / denom - 0.5;
            }

            // Antithetic NES gradient estimate + Adam ascent + optional anchor toward init_theta.
            let grad_scale = 1.0 / ((2.0 * half as f32) * sigma_t);
            let t_f = epoch as f32;
            let bc1 = 1.0 - beta1.powf(t_f);
            let bc2 = 1.0 - beta2.powf(t_f);

            grad.fill(0.0);
            for p in 0..half {
                let diff = (shaped[2 * p] - shaped[2 * p + 1]) as f32;
                let eps = &noises[p];
                for j in 0..TOTAL_PARAMS {
                    grad[j] += diff * eps[j];
                }
            }
            for j in 0..TOTAL_PARAMS {
                let mut g = grad[j] * grad_scale;
                if cfg.anchor_decay > 0.0 {
                    g -= cfg.anchor_decay * (theta[j] - init_theta[j]);
                }

                adam_m[j] = beta1 * adam_m[j] + (1.0 - beta1) * g;
                adam_v[j] = beta2 * adam_v[j] + (1.0 - beta2) * g * g;
                let m_hat = adam_m[j] / bc1;
                let v_hat = adam_v[j] / bc2;
                theta[j] = (theta[j] + cfg.lr * m_hat / (v_hat.sqrt() + adam_eps))
                    .clamp(-MAX_ABS_WEIGHT, MAX_ABS_WEIGHT);
            }

            let ckpt_bytes = serialize_krbot_params(&theta);
            let sha = sha256_hex(&ckpt_bytes);
            let fname = cfg.role.epoch_filename(cfg.mode, round, epoch);
            let ckpt_path = cfg.out_dir.join(&fname);
            save_krbot_atomic(&ckpt_path, &ckpt_bytes).expect("save epoch ckpt failed");

            let ev = evaluate_full_epoch(
                &ckpt_path,
                &theta,
                cfg.mode,
                cfg.role,
                cfg.map_dir.as_deref(),
                &cfg.cs2_krdemo,
                &nb_refs,
                cfg.harness_bin.as_deref(),
                arena_oracle.as_ref(),
                &cfg.arena_cfg,
                epoch,
            )
            .expect("epoch eval failed");
            print_epoch_line(epoch, cfg.mode, cfg.role, &sha, &ev);

            if let Ok(cur_refs) = precompute_policy_10seeds(cfg.map_dir.as_deref(), &theta) {
                let (mean_lwr, hardest) = update_pfsp_weights(&mut league_pool, &cur_refs);
                eprintln!(
                    "[krbot-rl-train] r={} e={} pfsp_mean_wr={:.1}% hardest={}",
                    round,
                    epoch,
                    mean_lwr * 100.0,
                    hardest
                );
            }

            if let Some(ref inbox) = cfg.inbox_dir {
                match emit_inbox_candidate(
                    inbox,
                    cfg.mode,
                    cfg.role,
                    round,
                    epoch,
                    &sha,
                    &ckpt_bytes,
                ) {
                    Ok(p) => {
                        last_inbox_path = p.display().to_string();
                        eprintln!(
                            "[krbot-rl-train] r={} e={} emitted inbox candidate {}",
                            round,
                            epoch,
                            p.display()
                        );
                    }
                    Err(e) => eprintln!(
                        "[krbot-rl-train] r={} e={} WARN inbox emit failed: {}",
                        round, epoch, e
                    ),
                }
            }

            if ev.selection_score > best_score {
                best_score = ev.selection_score;
                if let Some(ref a) = ev.arena {
                    best_wr = a.wr;
                }
                best_epoch = epoch;
                best_theta.copy_from_slice(&theta);
                best_sha = sha.clone();
                regress_streak = 0;
                sigma_scale = (sigma_scale * 1.08).min(1.25);
                let best_path = cfg.out_dir.join(cfg.role.best_filename(cfg.mode));
                save_krbot_atomic(&best_path, &ckpt_bytes).expect("save best ckpt failed");
                if let Some(ref league) = cfg.league_dir {
                    match snapshot_league_champion(
                        league,
                        cfg.mode,
                        cfg.role,
                        round,
                        epoch,
                        &sha,
                        &ckpt_bytes,
                    ) {
                        Ok(Some(lp)) => eprintln!(
                            "[krbot-rl-train] r={} e={} snapshotted league champion {}",
                            round,
                            epoch,
                            lp.display()
                        ),
                        Ok(None) => {}
                        Err(e) => eprintln!(
                            "[krbot-rl-train] r={} e={} WARN league snapshot failed: {}",
                            round, epoch, e
                        ),
                    }
                }
            } else {
                let arena_zero_collapse = ev
                    .arena
                    .as_ref()
                    .map(|a| best_wr > 0.0 && a.wr == 0.0)
                    .unwrap_or(false);
                if ev.selection_score < best_score - 8.0 || arena_zero_collapse {
                    regress_streak += 1;
                    for i in 0..theta.len() {
                        theta[i] = 0.80 * best_theta[i] + 0.20 * theta[i];
                        adam_m[i] *= 0.25;
                        adam_v[i] *= 0.25;
                    }
                    sigma_scale = (sigma_scale * 0.85).max(0.35);
                    eprintln!(
                        "[krbot-rl-train] r={} e={} ROLLBACK streak={} score={:.3}<best={:.3} sigma_scale={:.3} zero_wr={}",
                        round,
                        epoch,
                        regress_streak,
                        ev.selection_score,
                        best_score,
                        sigma_scale,
                        arena_zero_collapse
                    );
                }
            }

            if let Some(ref url) = cfg.post_url {
                match upload_checkpoint(url, &cfg.worker_id, &cfg.wave_tag, &ckpt_path, &sha) {
                    Ok(resp) => eprintln!(
                        "[krbot-rl-train] round={} epoch={} uploaded {} ({:.1}s) -> {}",
                        round,
                        epoch,
                        fname,
                        ep_t0.elapsed().as_secs_f64(),
                        resp
                    ),
                    Err(e) => eprintln!(
                        "[krbot-rl-train] round={} epoch={} WARN upload {} failed: {}",
                        round, epoch, fname, e
                    ),
                }
            } else {
                eprintln!(
                    "[krbot-rl-train] round={} epoch={} elapsed={:.1}s best_epoch={} best_score={:.3}",
                    round,
                    epoch,
                    ep_t0.elapsed().as_secs_f64(),
                    best_epoch,
                    best_score
                );
            }
        }

        // Carry best weights into the next round so continuous training ratchets upward.
        theta.copy_from_slice(&best_theta);
        println!(
            "ROUND {} done best_epoch={} best_sha256={} best_score={:.4} delta={:+.4} round_s={:.1} last_inbox={}",
            round,
            best_epoch,
            &best_sha[..12.min(best_sha.len())],
            best_score,
            best_score - round_start_score,
            round_t0.elapsed().as_secs_f64(),
            last_inbox_path
        );
        let _ = std::io::stdout().flush();
        round += 1;
    }

    let best_path = cfg.out_dir.join(cfg.role.best_filename(cfg.mode));
    if best_epoch == 0 {
        let best_bytes = serialize_krbot_params(&best_theta);
        save_krbot_atomic(&best_path, &best_bytes).expect("save best ckpt failed");
    }
    if let Some(ref url) = cfg.post_url {
        let _ = upload_checkpoint(url, &cfg.worker_id, &cfg.wave_tag, &best_path, &best_sha);
    }
    println!(
        "DONE role={} role_stem={} rounds={} epochs={} best_epoch={} best_sha256={} best_score={:.4} total_s={:.1} best_path={}",
        cfg.role.as_str(),
        cfg.role.artifact_stem(),
        cfg.rounds,
        cfg.epochs,
        best_epoch,
        &best_sha[..12.min(best_sha.len())],
        best_score,
        train_t0.elapsed().as_secs_f64(),
        best_path.display()
    );
}
