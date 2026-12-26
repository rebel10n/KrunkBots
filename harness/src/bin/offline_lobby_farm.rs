#[path = "../agents.rs"]
mod agents;

use agents::{spawn_driver, AgentKind, BotDriver};
use kr_bots::{
    apply_humanizer, build_feature_vector, ActionContext, BotFeatures, DecodedAction,
    HumanizerConfig, HumanizerState, ReactionLatencyConfig, ReactionLatencyState,
};
use kr_server::bot_nn::{BotPolicyNet, ACT_DIM, DEMO_FRAME_BYTES, KRDEMO_MAGIC, OBS_DIM};
use kr_server::protocol::DEFAULT_TICK_RATE_HZ;
use kr_server::sim::{
    default_weapon_table, proc_inputs_step, reset_player_ammo, resolve_hitscan_at,
    set_player_loadout, weapon_fire_direction, PlayerInputStep, PlayerSim, SpatialWorld, WeaponDef,
};
use kr_server::simbots::{
    air_strafe_inputs, find_nav_path, has_line_of_sight, has_standing_headroom,
    probe_horizontal_rays, BotSkillTier,
};
use rayon::prelude::*;
use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_OUT_DIR: &str = "/var/tmp/krunk-data/offline_lobby_shards";
const DEFAULT_WEIGHTS_PATH: &str = "/var/tmp/krunk-data/aim_training/champion.krbot";
const DEFAULT_MAX_BYTES: u64 = 1_610_612_736; // 1.5 GiB
const DEFAULT_SHARD_FRAMES: usize = 50_000;
const RESPAWN_DELAY_S: f64 = 3.0;
const HOP_HEAD_MARGIN: f64 = 1.0;
const TEACHER_FIRE_YAW_GATE: f64 = 0.072;
const TEACHER_FIRE_PITCH_GATE: f64 = 0.098;
const STUCK_TRIGGER_S: f64 = 0.45;
const RAY_PROBE_MAX_DIST: f64 = 25.0;
const FLICK_YAW_MULT: f64 = 1.45;
const LOW_HP_RETREAT_RATIO: f64 = 0.35;
const LOW_AMMO_SAFE_RELOAD_RATIO: f64 = 0.25;
const DAMAGE_MEMORY_S: f64 = 2.5;
const HARDPOINT_ROTATE_TICKS: usize = 450; // 15s at 30Hz
const HARDPOINT_RADIUS_U: f64 = 48.0;
const PLAYER_ID_BASE: u32 = 910_000;

const HELD_OUT_EVAL_MAPS: &[&str] = &["subzero", "undergrowth", "freight"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LobbyMode {
    Ffa,
    Tdm,
    Hardpoint,
}

impl LobbyMode {
    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ffa" => Some(Self::Ffa),
            "tdm" => Some(Self::Tdm),
            "hardpoint" | "hp" => Some(Self::Hardpoint),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Ffa => "ffa",
            Self::Tdm => "tdm",
            Self::Hardpoint => "hardpoint",
        }
    }
}

#[derive(Clone)]
struct Config {
    maps: Vec<String>,
    modes: Vec<LobbyMode>,
    lobbies: usize,
    lobby_size: usize,
    ticks: usize,
    seed: u64,
    weights_path: Option<PathBuf>,
    beta: f64,
    lead_ticks: f64,
    fire_yaw_gate: f64,
    fire_pitch_gate: f64,
    travel_keep_prob: f64,
    combat_focus: bool,
    out_dir: PathBuf,
    max_bytes: u64,
    shard_frames: usize,
    threads: Option<usize>,
    no_write: bool,
}

struct XorRng(u64);

impl XorRng {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[inline]
fn wrap_pi(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

#[inline]
fn active_ammo_ratio(player: &PlayerSim, weapon_table: &[WeaponDef]) -> f64 {
    let slot = player.weapon_slot as usize;
    let ammo = player.ammos.get(slot).copied().unwrap_or(0.0) as f64;
    let wid = player.active_weapon_id();
    let cap = weapon_table
        .get(wid.max(0) as usize)
        .and_then(|w| w.ammo)
        .unwrap_or(30.0)
        .max(1.0);
    if !ammo.is_finite() {
        return 1.0;
    }
    (ammo / cap).clamp(0.0, 1.0)
}

fn parse_args() -> Result<Config, String> {
    let mut maps = vec![
        "burg".to_string(),
        "littletown".to_string(),
        "sandstorm".to_string(),
    ];
    let mut modes = vec![LobbyMode::Ffa, LobbyMode::Tdm, LobbyMode::Hardpoint];
    let mut lobbies = 24usize;
    let mut lobby_size = 8usize;
    let mut ticks = 900usize;
    let mut seed = 42u64;
    let mut weights_path: Option<PathBuf> = None;
    let mut beta = 0.35f64;
    let mut lead_ticks = 1.0f64;
    let mut fire_yaw_gate = TEACHER_FIRE_YAW_GATE;
    let mut fire_pitch_gate = TEACHER_FIRE_PITCH_GATE;
    let mut travel_keep_prob = 0.15f64;
    let mut combat_focus = true;
    let mut out_dir = PathBuf::from(DEFAULT_OUT_DIR);
    let mut max_bytes = DEFAULT_MAX_BYTES;
    let mut shard_frames = DEFAULT_SHARD_FRAMES;
    let mut threads: Option<usize> = None;
    let mut no_write = false;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--maps" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --maps")?;
                maps = v
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--modes" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --modes")?;
                let mut parsed = Vec::new();
                for s in v.split(',') {
                    if let Some(m) = LobbyMode::parse(s) {
                        parsed.push(m);
                    } else {
                        return Err(format!("unknown lobby mode: {s}"));
                    }
                }
                if !parsed.is_empty() {
                    modes = parsed;
                }
            }
            "--lobbies" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --lobbies")?;
                lobbies = v.parse().map_err(|e| format!("bad --lobbies: {e}"))?;
            }
            "--lobby-size" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --lobby-size")?;
                lobby_size = v.parse().map_err(|e| format!("bad --lobby-size: {e}"))?;
                lobby_size = lobby_size.clamp(4, 8);
            }
            "--ticks" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --ticks")?;
                ticks = v.parse().map_err(|e| format!("bad --ticks: {e}"))?;
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --seed")?;
                seed = v.parse().map_err(|e| format!("bad --seed: {e}"))?;
            }
            "--weights" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --weights")?;
                weights_path = Some(PathBuf::from(v));
            }
            "--beta" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --beta")?;
                beta = v.parse().map_err(|e| format!("bad --beta: {e}"))?;
                beta = beta.clamp(0.0, 1.0);
            }
            "--lead-ticks" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --lead-ticks")?;
                lead_ticks = v.parse().map_err(|e| format!("bad --lead-ticks: {e}"))?;
                lead_ticks = lead_ticks.clamp(0.0, 4.0);
            }
            "--fire-yaw-gate" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --fire-yaw-gate")?;
                fire_yaw_gate = v.parse().map_err(|e| format!("bad --fire-yaw-gate: {e}"))?;
                fire_yaw_gate = fire_yaw_gate.clamp(0.01, PI);
            }
            "--fire-pitch-gate" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --fire-pitch-gate")?;
                fire_pitch_gate = v
                    .parse()
                    .map_err(|e| format!("bad --fire-pitch-gate: {e}"))?;
                fire_pitch_gate = fire_pitch_gate.clamp(0.01, PI);
            }
            "--travel-keep-prob" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --travel-keep-prob")?;
                travel_keep_prob = v
                    .parse()
                    .map_err(|e| format!("bad --travel-keep-prob: {e}"))?;
                travel_keep_prob = travel_keep_prob.clamp(0.0, 1.0);
            }
            "--all-frames" => {
                combat_focus = false;
            }
            "--combat-only" => {
                combat_focus = true;
            }
            "--out-dir" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --out-dir")?;
                out_dir = PathBuf::from(v);
            }
            "--max-bytes" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --max-bytes")?;
                max_bytes = v.parse().map_err(|e| format!("bad --max-bytes: {e}"))?;
            }
            "--shard-frames" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --shard-frames")?;
                shard_frames = v.parse().map_err(|e| format!("bad --shard-frames: {e}"))?;
                shard_frames = shard_frames.max(1000);
            }
            "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("missing value for --threads")?;
                let t: usize = v.parse().map_err(|e| format!("bad --threads: {e}"))?;
                threads = Some(t.max(1));
            }
            "--no-write" => {
                no_write = true;
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    if maps.is_empty() {
        return Err("at least one train map is required".to_string());
    }
    for m in &maps {
        if HELD_OUT_EVAL_MAPS.contains(&m.as_str()) {
            return Err(format!(
                "refusing held-out eval map '{m}' in offline_lobby_farm (allowed train maps: burg,littletown,sandstorm)"
            ));
        }
    }

    Ok(Config {
        maps,
        modes,
        lobbies,
        lobby_size,
        ticks,
        seed,
        weights_path,
        beta,
        lead_ticks,
        fire_yaw_gate,
        fire_pitch_gate,
        travel_keep_prob,
        combat_focus,
        out_dir,
        max_bytes,
        shard_frames,
        threads,
        no_write,
    })
}

struct ChampionState {
    goal: [f64; 3],
    path: Vec<[f64; 3]>,
    path_idx: usize,
    path_refresh_s: f64,
    strafe_phase: f64,
    stuck_s: f64,
    last_pos: [f64; 3],
    bhop_chain: u32,
    fire_cooldown_s: f64,
    last_damaged_from: Option<[f64; 3]>,
    damage_memory_s: f64,
    last_seen_enemy_pos: Option<[f64; 3]>,
    last_seen_age_s: f64,
    prev_has_los: bool,
    humanizer: HumanizerState,
    reaction: ReactionLatencyState,
}

impl ChampionState {
    fn new(spawn: [f64; 3], seed: u64) -> Self {
        Self {
            goal: spawn,
            path: Vec::new(),
            path_idx: 0,
            path_refresh_s: 0.0,
            strafe_phase: (seed % 628) as f64 * 0.01,
            stuck_s: 0.0,
            last_pos: spawn,
            bhop_chain: 0,
            fire_cooldown_s: 0.0,
            last_damaged_from: None,
            damage_memory_s: 0.0,
            last_seen_enemy_pos: None,
            last_seen_age_s: 999.0,
            prev_has_los: false,
            humanizer: HumanizerState::new(seed),
            reaction: ReactionLatencyState::default(),
        }
    }

    fn reset(&mut self, spawn: [f64; 3]) {
        self.path.clear();
        self.path_idx = 0;
        self.path_refresh_s = 0.0;
        self.stuck_s = 0.0;
        self.last_pos = spawn;
        self.bhop_chain = 0;
        self.fire_cooldown_s = 0.0;
        self.last_damaged_from = None;
        self.damage_memory_s = 0.0;
        self.last_seen_enemy_pos = None;
        self.last_seen_age_s = 999.0;
        self.prev_has_los = false;
        self.reaction = ReactionLatencyState::default();
    }

    fn pick_goal(
        &mut self,
        world: &SpatialWorld,
        self_pos: [f64; 3],
        target_pos: Option<[f64; 3]>,
        rng: &mut XorRng,
        refresh_s: f64,
    ) {
        if let Some(tp) = target_pos {
            self.goal = tp;
        } else if !world.spawns.is_empty() {
            let idx = (rng.next_u64() as usize) % world.spawns.len();
            self.goal = world.spawns[idx];
        }
        self.path = find_nav_path(world, self_pos, self.goal);
        self.path_idx = 0;
        self.path_refresh_s = refresh_s;
    }

    fn active_waypoint(&mut self, self_pos: [f64; 3]) -> ([f64; 3], f64) {
        while self.path_idx + 1 < self.path.len() {
            let wp = self.path[self.path_idx];
            if (wp[0] - self_pos[0]).hypot(wp[2] - self_pos[2]) < 6.0 {
                self.path_idx += 1;
            } else {
                break;
            }
        }
        let wp = self.path.get(self.path_idx).copied().unwrap_or(self.goal);
        let next_turn = if self.path_idx + 1 < self.path.len() {
            let nwp = self.path[self.path_idx + 1];
            let a1 = (-(wp[0] - self_pos[0])).atan2(-(wp[2] - self_pos[2]));
            let a2 = (-(nwp[0] - wp[0])).atan2(-(nwp[2] - wp[2]));
            wrap_pi(a2 - a1)
        } else {
            0.0
        };
        (wp, next_turn)
    }
}

#[derive(Clone, Copy)]
enum SlotKind {
    Champion,
    External(AgentKind),
}

enum SlotController {
    Champion(Box<ChampionState>),
    External(Box<dyn BotDriver>),
}

#[derive(Default)]
struct LobbyStats {
    bytes: Vec<u8>,
    bot_ticks: usize,
    emitted_frames: usize,
    raw_champion_frames: usize,
    vis_frames: usize,
    shots_champion: usize,
    shots_total: usize,
    kills_champion: usize,
    kills_total: usize,
    deaths_champion: usize,
}

fn roster_for_slot(slot: usize, lobby_size: usize) -> SlotKind {
    match slot {
        0 => SlotKind::Champion,
        1 => SlotKind::External(AgentKind::Cs2ProxyExpert),
        2 => SlotKind::External(AgentKind::Cs2ProxyHard),
        3 => SlotKind::External(AgentKind::NativeAutoBhop),
        4 => {
            if lobby_size >= 7 {
                SlotKind::Champion
            } else {
                SlotKind::External(AgentKind::GreedyWalkBaseline)
            }
        }
        5 => SlotKind::External(AgentKind::Cs2ProxyExpert),
        6 => SlotKind::External(AgentKind::Cs2ProxyHard),
        _ => SlotKind::External(AgentKind::GreedyWalkBaseline),
    }
}

fn team_for_slot(mode: LobbyMode, slot: usize) -> u8 {
    match mode {
        LobbyMode::Ffa => (slot + 1) as u8,
        LobbyMode::Tdm | LobbyMode::Hardpoint => {
            if slot % 2 == 0 {
                1
            } else {
                2
            }
        }
    }
}

#[inline]
fn is_enemy(a: &PlayerSim, b: &PlayerSim, mode: LobbyMode) -> bool {
    if a.id == b.id {
        return false;
    }
    match mode {
        LobbyMode::Ffa => true,
        LobbyMode::Tdm | LobbyMode::Hardpoint => a.team != b.team,
    }
}

fn enforce_ring_buffer(out_dir: &Path, max_bytes: u64, incoming_bytes: u64) -> Result<(), String> {
    if max_bytes == 0 {
        return Ok(());
    }
    let mut shards: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    let rd = fs::read_dir(out_dir).map_err(|e| format!("read_dir failed: {e}"))?;
    for entry in rd.flatten() {
        let path = entry.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.ends_with(".krdemo") {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            let len = meta.len();
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            total = total.saturating_add(len);
            shards.push((mtime, len, path));
        }
    }
    if total.saturating_add(incoming_bytes) <= max_bytes {
        return Ok(());
    }
    shards.sort_by_key(|(mtime, _, path)| (*mtime, path.clone()));
    for (_, len, path) in shards {
        if total.saturating_add(incoming_bytes) <= max_bytes {
            break;
        }
        let _ = fs::remove_file(&path);
        total = total.saturating_sub(len);
    }
    Ok(())
}

fn write_shard_atomic(out_dir: &Path, seq: usize, bytes: &[u8], max_bytes: u64) -> Result<PathBuf, String> {
    let incoming = (KRDEMO_MAGIC.len() + bytes.len()) as u64;
    enforce_ring_buffer(out_dir, max_bytes, incoming)?;
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let fname = format!("lobby_{ts_ms}_{seq:04}.krdemo");
    let final_path = out_dir.join(&fname);
    let tmp_path = out_dir.join(format!(".{fname}.tmp"));
    let f = File::create(&tmp_path).map_err(|e| format!("create shard tmp failed: {e}"))?;
    let mut w = BufWriter::new(f);
    w.write_all(&KRDEMO_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    fs::rename(&tmp_path, &final_path).map_err(|e| format!("rename shard failed: {e}"))?;
    Ok(final_path)
}

fn simulate_lobby(
    lobby_idx: usize,
    world: &SpatialWorld,
    mode: LobbyMode,
    cfg: &Config,
    weapon_table: &[WeaponDef],
    student_net: &BotPolicyNet,
    dt: f64,
) -> LobbyStats {
    let profile = BotSkillTier::Pro.profile();
    let base_seed = cfg
        .seed
        .wrapping_add((lobby_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = XorRng::new(base_seed);
    let n = cfg.lobby_size;

    let mut players: Vec<PlayerSim> = Vec::with_capacity(n);
    let mut controllers: Vec<SlotController> = Vec::with_capacity(n);
    let mut slot_kinds: Vec<SlotKind> = Vec::with_capacity(n);
    let mut respawn_timers: Vec<f64> = vec![0.0; n];

    for slot in 0..n {
        let pid = PLAYER_ID_BASE + (lobby_idx as u32) * 16 + slot as u32;
        let team = team_for_slot(mode, slot);
        let kind = roster_for_slot(slot, n);
        let tie = (cfg.seed as usize).wrapping_add(lobby_idx * 17 + slot * 31);
        match kind {
            SlotKind::Champion => {
                let (sp, sy) =
                    world.select_spawn_point_with_yaw(pid, team, &players, false, tie);
                let mut p =
                    PlayerSim::new_with_yaw(pid, format!("champ_{slot}"), team, sp, sy);
                set_player_loadout(&mut p, weapon_table, None, false, 0, &[Some(1)]);
                p.class_index = 0;
                players.push(p);
                controllers.push(SlotController::Champion(Box::new(ChampionState::new(
                    sp,
                    base_seed.wrapping_add(slot as u64 * 97),
                ))));
            }
            SlotKind::External(agent_kind) => {
                let (p, drv) = spawn_driver(
                    agent_kind,
                    pid,
                    team,
                    0,
                    base_seed.wrapping_add(slot as u64 * 131),
                    world,
                    weapon_table,
                    &players,
                );
                players.push(p);
                controllers.push(SlotController::External(drv));
            }
        }
        slot_kinds.push(kind);
    }

    let est_frames = (cfg.ticks * 2).min(4096);
    let mut stats = LobbyStats {
        bytes: if cfg.no_write {
            Vec::new()
        } else {
            Vec::with_capacity(est_frames * DEMO_FRAME_BYTES)
        },
        ..LobbyStats::default()
    };

    let mut frame_buf = [0u8; DEMO_FRAME_BYTES];
    let mut seq = 1u32;
    let react_cfg = ReactionLatencyConfig {
        base_s: (profile.reaction_delay_s as f32).max(0.130),
        ..ReactionLatencyConfig::default()
    };
    let h_cfg = HumanizerConfig {
        skip_bhop_prob: profile.skip_landing_prob as f32,
        jump_delay_min_s: profile.ground_wait_min_s as f32,
        jump_delay_max_s: profile.ground_wait_max_s as f32,
        forget_slide_prob: profile.forget_slide_prob as f32,
        aim_yaw_jitter: profile.aim_jitter_rad as f32,
        aim_pitch_jitter: (profile.aim_jitter_rad * 0.5) as f32,
        ..HumanizerConfig::default()
    };

    let hill_count = world.spawns.len().max(1);
    let mut hill_idx = (rng.next_u64() as usize) % hill_count;

    // Reusable scratch buffer for alive enemy positions / hp snapshots per tick.
    let mut hp_before = vec![0i32; n];
    let mut last_attacker: Vec<Option<usize>> = vec![None; n];

    for tick in 0..cfg.ticks {
        seq = seq.wrapping_add(1);
        if mode == LobbyMode::Hardpoint && tick > 0 && tick % HARDPOINT_ROTATE_TICKS == 0 {
            hill_idx = (hill_idx + 1) % hill_count;
        }
        let hill_pos = if !world.spawns.is_empty() {
            world.spawns[hill_idx]
        } else {
            [0.0, 0.0, 0.0]
        };

        // Respawn dead bots.
        for i in 0..n {
            if !players[i].alive {
                respawn_timers[i] += dt;
                if respawn_timers[i] >= RESPAWN_DELAY_S {
                    let pid = players[i].id;
                    let team = players[i].team;
                    let others: Vec<PlayerSim> = players
                        .iter()
                        .enumerate()
                        .filter(|(j, p)| *j != i && p.alive)
                        .map(|(_, p)| p.clone())
                        .collect();
                    let (sp, sy) = world.select_spawn_point_with_yaw(
                        pid,
                        team,
                        &others,
                        false,
                        (cfg.seed as usize).wrapping_add(lobby_idx * 17 + tick + i * 13),
                    );
                    let p = &mut players[i];
                    p.x = sp[0];
                    p.y = sp[1];
                    p.z = sp[2];
                    p.vel_x = 0.0;
                    p.vel_y = 0.0;
                    p.vel_z = 0.0;
                    p.yaw = sy;
                    p.pitch = 0.0;
                    p.health = p.max_health;
                    p.alive = true;
                    p.on_ground = true;
                    p.did_jump = false;
                    p.crouching = false;
                    p.crouch_val = 0.0;
                    p.slide_timer = 0.0;
                    p.reload_timer = 0.0;
                    reset_player_ammo(p, weapon_table, None);
                    match &mut controllers[i] {
                        SlotController::Champion(cs) => cs.reset(sp),
                        SlotController::External(drv) => drv.reset_on_respawn(),
                    }
                    last_attacker[i] = None;
                    respawn_timers[i] = 0.0;
                }
            }
            hp_before[i] = players[i].health;
        }

        // Step every alive player in the lobby.
        for i in 0..n {
            if !players[i].alive {
                continue;
            }
            stats.bot_ticks += 1;

            match &mut controllers[i] {
                SlotController::External(drv) => {
                    let out = drv.step_tick(&mut players, world, weapon_table, dt, seq);
                    if out.fired_this_tick {
                        stats.shots_total += 1;
                        let shooter_id = players[i].id;
                        let wid = players[i].active_weapon_id();
                        if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                            let origin = players[i].eye_pos();
                            let dir = weapon_fire_direction(players[i].yaw, players[i].pitch);
                            if let Some(hit) = resolve_hitscan_at(
                                shooter_id, origin, dir, w, world, &players, None,
                            ) {
                                if let Some(ti) =
                                    players.iter().position(|p| p.id == hit.target_id)
                                {
                                    if is_enemy(&players[i], &players[ti], mode) && players[ti].alive
                                    {
                                        players[ti].health =
                                            (players[ti].health - hit.damage).max(0);
                                        last_attacker[ti] = Some(i);
                                        if players[ti].health <= 0 && players[ti].alive {
                                            players[ti].alive = false;
                                            stats.kills_total += 1;
                                            if matches!(slot_kinds[ti], SlotKind::Champion) {
                                                stats.deaths_champion += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                SlotController::Champion(cs) => {
                    let self_pos = [players[i].x, players[i].y, players[i].z];
                    let self_vel = [players[i].vel_x, players[i].vel_y, players[i].vel_z];
                    let self_yaw = players[i].yaw;
                    let self_pitch = players[i].pitch;
                    let self_on_ground = players[i].on_ground;
                    let self_crouching = players[i].crouching;
                    let self_slide_timer = players[i].slide_timer;
                    let self_can_slide = players[i].can_slide;
                    let self_ammo_ratio = active_ammo_ratio(&players[i], weapon_table);
                    let self_hp_ratio = (f64::from(players[i].health)
                        / f64::from(players[i].max_health.max(1)))
                    .clamp(0.0, 1.0);
                    let self_reload_timer = players[i].reload_timer;
                    let self_air_time = players[i].air_time;
                    let self_class = players[i].class_index;
                    let self_weapon_range = weapon_table
                        .get(players[i].active_weapon_id().max(0) as usize)
                        .map(|w| w.range)
                        .unwrap_or(180.0);
                    let hspd = self_vel[0].hypot(self_vel[2]);

                    let took_damage = players[i].health < hp_before[i];
                    if took_damage {
                        if let Some(ai) = last_attacker[i] {
                            cs.last_damaged_from =
                                Some([players[ai].x, players[ai].y, players[ai].z]);
                            cs.damage_memory_s = DAMAGE_MEMORY_S;
                        }
                    }
                    if cs.damage_memory_s > 0.0 {
                        cs.damage_memory_s = (cs.damage_memory_s - dt).max(0.0);
                        if cs.damage_memory_s <= 0.0 {
                            cs.last_damaged_from = None;
                        }
                    }

                    cs.fire_cooldown_s = (cs.fire_cooldown_s - dt).max(0.0);
                    cs.path_refresh_s = (cs.path_refresh_s - dt).max(0.0);
                    cs.strafe_phase = (cs.strafe_phase + dt * 2.8) % (2.0 * PI);

                    let moved = (self_pos[0] - cs.last_pos[0]).hypot(self_pos[2] - cs.last_pos[2]);
                    if moved < 0.15 {
                        cs.stuck_s = (cs.stuck_s + dt).min(STUCK_TRIGGER_S * 2.0);
                    } else {
                        cs.stuck_s = (cs.stuck_s - dt * 2.0).max(0.0);
                    }
                    cs.last_pos = self_pos;

                    let self_eye = players[i].eye_pos();
                    let rays_8 =
                        probe_horizontal_rays(world, self_eye, self_yaw, RAY_PROBE_MAX_DIST);

                    // Find nearest visible enemy (third-partying / crossfire priority).
                    let mut best_los_idx: Option<usize> = None;
                    let mut best_los_dist = f64::MAX;
                    let mut best_los_eye = [0.0; 3];
                    let mut nearest_idx: Option<usize> = None;
                    let mut nearest_dist = f64::MAX;

                    for j in 0..n {
                        if !players[j].alive || !is_enemy(&players[i], &players[j], mode) {
                            continue;
                        }
                        let ep = [players[j].x, players[j].y, players[j].z];
                        let d = (ep[0] - self_pos[0]).hypot(ep[2] - self_pos[2]);
                        if d < nearest_dist {
                            nearest_dist = d;
                            nearest_idx = Some(j);
                        }
                        let e_spd = players[j].vel_x.hypot(players[j].vel_z);
                        let frac = if profile.headshot_bias && players[j].on_ground && e_spd < 15.0
                        {
                            0.86
                        } else if profile.headshot_bias {
                            0.78
                        } else {
                            0.65
                        };
                        let e_eye = [
                            players[j].x,
                            players[j].y + players[j].adjusted_height() * frac,
                            players[j].z,
                        ];
                        if d < best_los_dist && has_line_of_sight(world, self_eye, e_eye) {
                            best_los_dist = d;
                            best_los_idx = Some(j);
                            best_los_eye = e_eye;
                        }
                    }

                    let has_los = best_los_idx.is_some();
                    let target_idx = best_los_idx.or(nearest_idx);
                    let target_id = target_idx.map(|ti| players[ti].id);
                    let (enemy_pos, enemy_vel, enemy_eye, dist, enemy_hp_ratio) =
                        if let Some(ti) = target_idx {
                            let ep = [players[ti].x, players[ti].y, players[ti].z];
                            let ev = [players[ti].vel_x, players[ti].vel_y, players[ti].vel_z];
                            let ee = if best_los_idx.is_some() {
                                best_los_eye
                            } else {
                                [
                                    players[ti].x,
                                    players[ti].y + players[ti].adjusted_height() * 0.78,
                                    players[ti].z,
                                ]
                            };
                            let d = if best_los_idx.is_some() {
                                best_los_dist
                            } else {
                                nearest_dist
                            };
                            let hpr = (f64::from(players[ti].health)
                                / f64::from(players[ti].max_health.max(1)))
                            .clamp(0.0, 1.0);
                            (ep, ev, ee, d, hpr)
                        } else {
                            ([0.0; 3], [0.0; 3], [0.0; 3], 100.0, 1.0)
                        };

                    let aim_yaw =
                        (-(enemy_pos[0] - self_pos[0])).atan2(-(enemy_pos[2] - self_pos[2]));
                    let aim_pitch =
                        (enemy_eye[1] - self_eye[1]).atan2(dist.max(0.1)).clamp(-0.78, 0.78);
                    let lead_dt = cfg.lead_ticks * dt;
                    let lx = enemy_pos[0] + enemy_vel[0] * lead_dt;
                    let ly = enemy_eye[1] + enemy_vel[1] * lead_dt;
                    let lz = enemy_pos[2] + enemy_vel[2] * lead_dt;
                    let ldist = (lx - self_pos[0]).hypot(lz - self_pos[2]);
                    let lead_yaw = (-(lx - self_pos[0])).atan2(-(lz - self_pos[2]));
                    let lead_pitch =
                        (ly - self_eye[1]).atan2(ldist.max(0.1)).clamp(-0.78, 0.78);

                    if has_los {
                        cs.last_seen_enemy_pos = Some(enemy_pos);
                        cs.last_seen_age_s = 0.0;
                    } else {
                        cs.last_seen_age_s = (cs.last_seen_age_s + dt).min(999.0);
                    }
                    let just_lost_los = cs.prev_has_los && !has_los;
                    cs.prev_has_los = has_los;

                    let dist_to_hill =
                        (hill_pos[0] - self_pos[0]).hypot(hill_pos[2] - self_pos[2]);
                    let in_hill =
                        mode == LobbyMode::Hardpoint && dist_to_hill <= HARDPOINT_RADIUS_U;

                    let pursuit_target = if mode == LobbyMode::Hardpoint && !has_los {
                        Some(hill_pos)
                    } else if target_idx.is_some() {
                        if has_los || cs.last_seen_age_s > 2.5 {
                            Some(enemy_pos)
                        } else {
                            cs.last_seen_enemy_pos.or(Some(enemy_pos))
                        }
                    } else {
                        None
                    };
                    let refresh_s = if has_los || cs.last_seen_age_s < 2.0 {
                        0.30
                    } else {
                        0.55
                    };
                    if just_lost_los
                        || cs.path_refresh_s <= 0.0
                        || cs.path.is_empty()
                        || cs.stuck_s > STUCK_TRIGGER_S
                    {
                        cs.pick_goal(world, self_pos, pursuit_target, &mut rng, refresh_s);
                    }
                    let (active_wp, next_turn_angle) = cs.active_waypoint(self_pos);
                    let gdx = active_wp[0] - self_pos[0];
                    let gdz = active_wp[2] - self_pos[2];
                    let goal_dist = gdx.hypot(gdz);
                    let goal_yaw = if goal_dist > 1e-3 {
                        (-gdx).atan2(-gdz)
                    } else {
                        self_yaw
                    };
                    let goal_yaw_err = wrap_pi(goal_yaw - self_yaw);

                    let reacted = cs.reaction.update(
                        has_los,
                        target_id,
                        dt as f32,
                        &react_cfg,
                        &mut cs.humanizer.rng,
                    );
                    let perceived = has_los && reacted;
                    let low_hp = self_hp_ratio <= LOW_HP_RETREAT_RATIO;
                    let behavior_code = if self_ammo_ratio <= 0.0
                        || self_reload_timer > 0.0
                        || (self_ammo_ratio <= LOW_AMMO_SAFE_RELOAD_RATIO && !has_los)
                    {
                        0.85
                    } else if low_hp {
                        1.0
                    } else if perceived {
                        0.5
                    } else {
                        0.0
                    };
                    let threat_yaw_err = cs
                        .last_damaged_from
                        .map(|dp| {
                            wrap_pi(
                                (-(dp[0] - self_pos[0])).atan2(-(dp[2] - self_pos[2])) - self_yaw,
                            ) as f32
                        })
                        .unwrap_or(0.0);
                    let arc_clearance = rays_8[0].min(rays_8[1]).min(rays_8[7]);

                    let features = BotFeatures {
                        self_pos: [self_pos[0] as f32, self_pos[1] as f32, self_pos[2] as f32],
                        self_vel: [self_vel[0] as f32, self_vel[1] as f32, self_vel[2] as f32],
                        self_speed: hspd as f32,
                        on_ground: self_on_ground,
                        crouching: self_crouching,
                        slide_timer: self_slide_timer as f32,
                        can_slide: self_can_slide,
                        ammo_ratio: self_ammo_ratio as f32,
                        hp_ratio: self_hp_ratio as f32,
                        reload_active: self_reload_timer > 0.0,
                        yaw: self_yaw as f32,
                        pitch: self_pitch as f32,
                        has_enemy: perceived,
                        enemy_rel_pos: if perceived {
                            [
                                (enemy_pos[0] - self_pos[0]) as f32,
                                (enemy_pos[1] - self_pos[1]) as f32,
                                (enemy_pos[2] - self_pos[2]) as f32,
                            ]
                        } else {
                            [0.0; 3]
                        },
                        enemy_rel_vel: if perceived {
                            [
                                (enemy_vel[0] - self_vel[0]) as f32,
                                (enemy_vel[1] - self_vel[1]) as f32,
                                (enemy_vel[2] - self_vel[2]) as f32,
                            ]
                        } else {
                            [0.0; 3]
                        },
                        enemy_dist: if perceived { dist as f32 } else { 100.0 },
                        enemy_los: perceived,
                        enemy_yaw_err: if perceived {
                            wrap_pi(aim_yaw - self_yaw) as f32
                        } else {
                            0.0
                        },
                        enemy_pitch_err: if perceived {
                            (aim_pitch - self_pitch) as f32
                        } else {
                            0.0
                        },
                        enemy_hp_ratio: if perceived { enemy_hp_ratio as f32 } else { 1.0 },
                        rays_8,
                        weapon_class: self_class as f32,
                        weapon_range: self_weapon_range as f32,
                        bhop_chain: cs.bhop_chain as f32,
                        arc_clearance,
                        threat_yaw_err,
                        goal_dist: goal_dist as f32,
                        goal_yaw_err: goal_yaw_err as f32,
                        next_turn_angle: next_turn_angle as f32,
                        stuck_ratio: (cs.stuck_s / STUCK_TRIGGER_S).clamp(0.0, 1.0) as f32,
                        behavior_code,
                        air_time: self_air_time as f32,
                        strafe_phase: cs.strafe_phase as f32,
                    };
                    let obs_arr: [f32; OBS_DIM] = build_feature_vector(&features);

                    // Compute expert teacher action in 14-dim KRBOT1 action space.
                    let mut t_act = [0.0f32; ACT_DIM];
                    let yaw_rate_tick = (profile.aim_yaw_rate * dt).max(1e-3);
                    let pitch_rate_tick = (profile.aim_pitch_rate * dt).max(1e-3);
                    let clear_ahead = rays_8[0] > 0.22;
                    let headroom = has_standing_headroom(world, &players[i], HOP_HEAD_MARGIN);
                    let safe_reload_window = !has_los
                        && self_ammo_ratio <= LOW_AMMO_SAFE_RELOAD_RATIO
                        && self_reload_timer <= 0.0;

                    if perceived {
                        let yerr_now = wrap_pi(aim_yaw - self_yaw);
                        let perr_now = aim_pitch - self_pitch;
                        let yerr_lead = wrap_pi(lead_yaw - self_yaw);
                        let perr_lead = lead_pitch - self_pitch;
                        let raw_dy = yerr_lead / yaw_rate_tick;
                        t_act[5] = if raw_dy.abs() > 0.75 {
                            let flick_dy = yerr_lead / (yaw_rate_tick * FLICK_YAW_MULT);
                            if flick_dy.abs() <= 0.76 {
                                (0.76f64).copysign(yerr_lead) as f32
                            } else {
                                flick_dy.clamp(-1.0, 1.0) as f32
                            }
                        } else {
                            raw_dy.clamp(-1.0, 1.0) as f32
                        };
                        t_act[6] = (perr_lead / pitch_rate_tick).clamp(-1.0, 1.0) as f32;
                        let fire_ok = self_reload_timer <= 0.0
                            && self_ammo_ratio > 0.0
                            && yerr_now.abs() <= cfg.fire_yaw_gate
                            && perr_now.abs() <= cfg.fire_pitch_gate;
                        t_act[4] = if fire_ok { 1.0 } else { 0.0 };
                        t_act[7] = if self_ammo_ratio <= 0.0 { 1.0 } else { 0.0 };

                        let mut sdir = if cs.strafe_phase.sin() >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        };
                        if low_hp {
                            sdir = if rays_8[2] >= rays_8[6] { 1.0 } else { -1.0 };
                        } else if sdir > 0.0 && rays_8[2] < 0.18 {
                            sdir = -1.0;
                        } else if sdir < 0.0 && rays_8[6] < 0.18 {
                            sdir = 1.0;
                        }
                        t_act[1] = (0.95 * sdir) as f32;
                        t_act[8] = sdir as f32;
                        t_act[0] = if low_hp {
                            if rays_8[4] > 0.18 { -0.85 } else { 0.0 }
                        } else if dist > 34.0 && clear_ahead {
                            0.90
                        } else if dist < 14.0 && rays_8[4] > 0.16 {
                            -0.55
                        } else {
                            0.0
                        };
                        if !low_hp && dist > 34.0 {
                            if clear_ahead && headroom && self_on_ground && !players[i].did_jump {
                                t_act[2] = 1.0;
                            }
                            if !self_on_ground && self_vel[1] <= 0.0 && self_can_slide {
                                t_act[3] = 1.0;
                            }
                        } else if low_hp
                            && dist > 26.0
                            && rays_8[4] > 0.25
                            && self_on_ground
                            && !players[i].did_jump
                        {
                            t_act[2] = 1.0;
                        }
                    } else {
                        let threat_active = cs.damage_memory_s > 0.0 && threat_yaw_err.abs() > 0.22;
                        let mut steer = goal_yaw_err;
                        if threat_active {
                            steer = f64::from(threat_yaw_err);
                        } else if let (Some(lpos), true) =
                            (cs.last_seen_enemy_pos, cs.last_seen_age_s < 1.2)
                        {
                            let lp_yaw =
                                (-(lpos[0] - self_pos[0])).atan2(-(lpos[2] - self_pos[2]));
                            let lp_err = wrap_pi(lp_yaw - self_yaw);
                            if lp_err.abs() < 1.2 && clear_ahead && !low_hp && !in_hill {
                                steer = lp_err;
                            }
                        }
                        if !threat_active && (!clear_ahead || rays_8[1].min(rays_8[7]) < 0.16) {
                            let right_open = rays_8[2] + 0.7 * rays_8[1];
                            let left_open = rays_8[6] + 0.7 * rays_8[7];
                            steer = if right_open >= left_open { 0.9 } else { -0.9 };
                        }
                        let raw_dy = steer / yaw_rate_tick;
                        t_act[5] = if threat_active && raw_dy.abs() > 0.75 {
                            let flick_dy = steer / (yaw_rate_tick * FLICK_YAW_MULT);
                            if flick_dy.abs() <= 0.76 {
                                (0.76f64).copysign(steer) as f32
                            } else {
                                flick_dy.clamp(-1.0, 1.0) as f32
                            }
                        } else {
                            raw_dy.clamp(-1.0, 1.0) as f32
                        };
                        t_act[6] = ((-0.60 * self_pitch) / pitch_rate_tick).clamp(-1.0, 1.0) as f32;
                        t_act[7] = if safe_reload_window
                            || (self_ammo_ratio <= 0.0 && self_reload_timer <= 0.0)
                        {
                            1.0
                        } else {
                            0.0
                        };

                        if threat_active {
                            let sdir = if rays_8[2] >= rays_8[6] { 1.0 } else { -1.0 };
                            t_act[0] = if low_hp && rays_8[4] > 0.18 { -0.60 } else { 0.15 };
                            t_act[1] = (0.90 * sdir) as f32;
                            t_act[8] = sdir as f32;
                        } else if low_hp || self_reload_timer > 0.0 {
                            let sdir = if rays_8[2] >= rays_8[6] { 1.0 } else { -1.0 };
                            t_act[0] = if clear_ahead { 0.85 } else { -0.35 };
                            t_act[1] = (0.75 * sdir) as f32;
                            t_act[8] = sdir as f32;
                            if clear_ahead && headroom && self_on_ground && !players[i].did_jump {
                                t_act[2] = 1.0;
                            }
                        } else if !self_on_ground {
                            let (af, ar) = air_strafe_inputs(self_yaw, goal_yaw);
                            t_act[0] = af as f32;
                            t_act[1] = ar as f32;
                            t_act[8] = ar.signum() as f32;
                            if self_vel[1] <= 0.0 && self_can_slide {
                                t_act[3] = 1.0;
                            }
                        } else {
                            t_act[0] = if clear_ahead { 1.0 } else { 0.25 };
                            t_act[1] = if clear_ahead {
                                (0.5 * (rays_8[1] - rays_8[7])).clamp(-0.6, 0.6)
                            } else if rays_8[2] >= rays_8[6] {
                                0.9
                            } else {
                                -0.9
                            };
                            t_act[8] = if rays_8[2] >= rays_8[6] { 1.0 } else { -1.0 };
                            if clear_ahead && headroom && self_on_ground && !players[i].did_jump {
                                t_act[2] = 1.0;
                            }
                        }
                    }

                    stats.raw_champion_frames += 1;
                    if perceived {
                        stats.vis_frames += 1;
                    }
                    let is_combat_frame = perceived
                        || cs.damage_memory_s > 0.0
                        || self_reload_timer > 0.0
                        || low_hp
                        || in_hill;
                    let emit = !cfg.combat_focus
                        || is_combat_frame
                        || rng.next_f64() < cfg.travel_keep_prob;
                    if emit && !cfg.no_write {
                        let mut off = 0usize;
                        for &v in &obs_arr {
                            frame_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            off += 4;
                        }
                        for &v in &t_act {
                            frame_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            off += 4;
                        }
                        stats.bytes.extend_from_slice(&frame_buf);
                        stats.emitted_frames += 1;
                    }

                    // Execute DAgger mix: teacher with prob beta, champion NN otherwise.
                    let use_teacher = rng.next_f64() < cfg.beta;
                    let (
                        exec_fwd,
                        exec_right,
                        exec_jump,
                        exec_crouch,
                        exec_reload,
                        exec_dyaw,
                        exec_dpitch,
                        exec_fire,
                    ) = if use_teacher {
                        (
                            t_act[0],
                            t_act[1],
                            t_act[2] > 0.5,
                            t_act[3] > 0.5,
                            t_act[7] > 0.5,
                            t_act[5],
                            t_act[6],
                            t_act[4] > 0.5,
                        )
                    } else {
                        let raw_out = student_net.forward(&obs_arr);
                        let proposed = DecodedAction::from_raw(raw_out);
                        let act_ctx = ActionContext {
                            alive: true,
                            on_ground: self_on_ground,
                            did_jump: players[i].did_jump,
                            can_slide: self_can_slide,
                            vel_y: self_vel[1] as f32,
                            has_los,
                            ammo_ratio: self_ammo_ratio as f32,
                            horiz_speed: hspd as f32,
                        };
                        let dec =
                            apply_humanizer(&proposed, &act_ctx, &h_cfg, &mut cs.humanizer, dt as f32);
                        (
                            dec.move_z,
                            dec.move_x,
                            dec.jump,
                            dec.crouch,
                            dec.reload,
                            dec.aim_dyaw,
                            dec.aim_dpitch,
                            dec.fire,
                        )
                    };

                    let yaw_mult = if exec_dyaw.abs() > 0.75 {
                        FLICK_YAW_MULT
                    } else {
                        1.0
                    };
                    let step = PlayerInputStep {
                        seq,
                        forward: exec_fwd,
                        right: exec_right,
                        yaw: wrap_pi(
                            self_yaw + f64::from(exec_dyaw) * profile.aim_yaw_rate * yaw_mult * dt,
                        ) as f32,
                        pitch: (self_pitch + f64::from(exec_dpitch) * profile.aim_pitch_rate * dt)
                            .clamp(-0.78, 0.78) as f32,
                        scope: false,
                        jump: exec_jump,
                        crouch: exec_crouch,
                        reload: exec_reload,
                        scroll: 0,
                        weapon_slot: Some(players[i].weapon_slot),
                        slowdown: 0.0,
                        reset: 0,
                        interact: false,
                    };
                    proc_inputs_step(&mut players[i], &step, world, weapon_table, dt);
                    if exec_jump {
                        cs.bhop_chain = cs.bhop_chain.saturating_add(1);
                    } else if players[i].on_ground && !players[i].did_jump {
                        cs.bhop_chain = 0;
                    }

                    let nn_yerr = wrap_pi(aim_yaw - players[i].yaw).abs();
                    let nn_perr = (aim_pitch - players[i].pitch).abs();
                    if exec_fire
                        && perceived
                        && cs.fire_cooldown_s <= 0.0
                        && players[i].reload_timer <= 0.0
                        && active_ammo_ratio(&players[i], weapon_table) > 0.0
                        && nn_yerr < profile.aim_fire_gate_rad
                        && nn_perr < (profile.aim_fire_gate_rad * 1.35)
                    {
                        let wid = players[i].active_weapon_id();
                        if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                            let slot = players[i].weapon_slot as usize;
                            if let Some(ammo_cell) = players[i].ammos.get_mut(slot) {
                                if ammo_cell.is_finite() && *ammo_cell > 0.0 {
                                    *ammo_cell = (*ammo_cell - 1.0).max(0.0);
                                }
                            }
                            let shooter_id = players[i].id;
                            let origin = players[i].eye_pos();
                            let dir = weapon_fire_direction(players[i].yaw, players[i].pitch);
                            stats.shots_champion += 1;
                            stats.shots_total += 1;
                            if let Some(hit) = resolve_hitscan_at(
                                shooter_id, origin, dir, w, world, &players, None,
                            ) {
                                if let Some(ti) =
                                    players.iter().position(|p| p.id == hit.target_id)
                                {
                                    if is_enemy(&players[i], &players[ti], mode) && players[ti].alive
                                    {
                                        players[ti].health =
                                            (players[ti].health - hit.damage).max(0);
                                        last_attacker[ti] = Some(i);
                                        if players[ti].health <= 0 && players[ti].alive {
                                            players[ti].alive = false;
                                            stats.kills_champion += 1;
                                            stats.kills_total += 1;
                                            if matches!(slot_kinds[ti], SlotKind::Champion) {
                                                stats.deaths_champion += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            cs.fire_cooldown_s = w.fire_cooldown_s;
                        }
                    }
                }
            }
        }
    }

    stats
}

fn load_champion_net(weights_arg: Option<&Path>) -> (Arc<BotPolicyNet>, String) {
    if let Some(p) = weights_arg {
        match BotPolicyNet::load_from_file(p) {
            Ok(net) => return (Arc::new(net), p.display().to_string()),
            Err(e) => {
                eprintln!(
                    "warn: failed to load --weights {}: {e}; using default_tactical",
                    p.display()
                );
                return (
                    Arc::new(BotPolicyNet::default_tactical()),
                    "default_tactical".to_string(),
                );
            }
        }
    }
    let default_p = Path::new(DEFAULT_WEIGHTS_PATH);
    if default_p.exists() {
        if let Ok(net) = BotPolicyNet::load_from_file(default_p) {
            return (Arc::new(net), DEFAULT_WEIGHTS_PATH.to_string());
        }
    }
    (
        Arc::new(BotPolicyNet::default_tactical()),
        "default_tactical".to_string(),
    )
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    if let Some(t) = cfg.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global();
    }

    let dt = 1.0 / f64::from(DEFAULT_TICK_RATE_HZ);
    let weapon_table = default_weapon_table();
    let (student_net, weights_label) = load_champion_net(cfg.weights_path.as_deref());

    let loaded_maps: Vec<SpatialWorld> = cfg
        .maps
        .iter()
        .map(|m| {
            SpatialWorld::load_map(m).map_err(|e| format!("failed to load map '{m}': {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    if !cfg.no_write {
        fs::create_dir_all(&cfg.out_dir).map_err(|e| format!("mkdir out-dir failed: {e}"))?;
    }

    let jobs: Vec<(usize, usize, LobbyMode)> = (0..cfg.lobbies)
        .map(|idx| {
            let map_idx = idx % loaded_maps.len();
            let mode = cfg.modes[idx % cfg.modes.len()];
            (idx, map_idx, mode)
        })
        .collect();

    let t0 = Instant::now();
    let results: Vec<LobbyStats> = jobs
        .par_iter()
        .map(|&(lobby_idx, map_idx, mode)| {
            simulate_lobby(
                lobby_idx,
                &loaded_maps[map_idx],
                mode,
                &cfg,
                &weapon_table,
                &student_net,
                dt,
            )
        })
        .collect();
    let sim_elapsed = t0.elapsed().as_secs_f64().max(1e-9);

    let mut total_bot_ticks = 0usize;
    let mut total_raw_frames = 0usize;
    let mut total_emitted = 0usize;
    let mut total_vis = 0usize;
    let mut total_shots_champ = 0usize;
    let mut total_shots_all = 0usize;
    let mut total_kills_champ = 0usize;
    let mut total_kills_all = 0usize;
    let mut total_deaths_champ = 0usize;

    let mut shard_buf: Vec<u8> = if cfg.no_write {
        Vec::new()
    } else {
        Vec::with_capacity(cfg.shard_frames.min(100_000) * DEMO_FRAME_BYTES)
    };
    let mut shards_written = 0usize;
    let mut bytes_written = 0u64;

    for r in results {
        total_bot_ticks += r.bot_ticks;
        total_raw_frames += r.raw_champion_frames;
        total_emitted += r.emitted_frames;
        total_vis += r.vis_frames;
        total_shots_champ += r.shots_champion;
        total_shots_all += r.shots_total;
        total_kills_champ += r.kills_champion;
        total_kills_all += r.kills_total;
        total_deaths_champ += r.deaths_champion;
        if !cfg.no_write && !r.bytes.is_empty() {
            shard_buf.extend_from_slice(&r.bytes);
            if shard_buf.len() >= cfg.shard_frames * DEMO_FRAME_BYTES {
                shards_written += 1;
                bytes_written += (KRDEMO_MAGIC.len() + shard_buf.len()) as u64;
                write_shard_atomic(&cfg.out_dir, shards_written, &shard_buf, cfg.max_bytes)?;
                shard_buf.clear();
            }
        }
    }
    if !cfg.no_write && !shard_buf.is_empty() {
        shards_written += 1;
        bytes_written += (KRDEMO_MAGIC.len() + shard_buf.len()) as u64;
        write_shard_atomic(&cfg.out_dir, shards_written, &shard_buf, cfg.max_bytes)?;
        shard_buf.clear();
    }

    let total_elapsed = t0.elapsed().as_secs_f64().max(1e-9);
    let bot_ticks_per_s = (total_bot_ticks as f64) / total_elapsed;
    let sim_bot_ticks_per_s = (total_bot_ticks as f64) / sim_elapsed;
    let lobbies_per_s = (cfg.lobbies as f64) / total_elapsed;
    let vis_pct = if total_raw_frames > 0 {
        100.0 * (total_vis as f64) / (total_raw_frames as f64)
    } else {
        0.0
    };
    let modes_str: Vec<&str> = cfg.modes.iter().map(|m| m.as_str()).collect();
    let kd_champ = (total_kills_champ as f64) / (total_deaths_champ.max(1) as f64);

    println!(
        "LOBBY_FARM_OK lobbies={} lobby_size={} ticks={} maps={} modes={} weights={} beta={:.2} threads={} elapsed_s={:.3} sim_s={:.3} bot_ticks={} bot_ticks_per_s={:.1} sim_bot_ticks_per_s={:.1} lobbies_per_s={:.2} raw_champ_frames={} emitted_frames={} vis_frames={} vis_pct={:.1} shots_champ={} shots_total={} kills_champ={} deaths_champ={} kd_champ={:.2} kills_total={} shards_written={} bytes_written={} out_dir={}",
        cfg.lobbies,
        cfg.lobby_size,
        cfg.ticks,
        cfg.maps.join(","),
        modes_str.join(","),
        weights_label,
        cfg.beta,
        rayon::current_num_threads(),
        total_elapsed,
        sim_elapsed,
        total_bot_ticks,
        bot_ticks_per_s,
        sim_bot_ticks_per_s,
        lobbies_per_s,
        total_raw_frames,
        total_emitted,
        total_vis,
        vis_pct,
        total_shots_champ,
        total_shots_all,
        total_kills_champ,
        total_deaths_champ,
        kd_champ,
        total_kills_all,
        shards_written,
        bytes_written,
        cfg.out_dir.display(),
    );
    Ok(())
}
