#[path = "../agents.rs"]
mod agents;

use agents::{spawn_driver, AgentKind};
use kr_bots::{
    apply_humanizer, build_feature_vector, ActionContext, BotFeatures, DecodedAction,
    HumanizerConfig, HumanizerState, ReactionLatencyConfig, ReactionLatencyState,
};
use kr_server::protocol::DEFAULT_TICK_RATE_HZ;
use kr_server::sim::{
    blocked_horizontally, default_weapon_table, proc_inputs_step, reset_player_ammo,
    resolve_hitscan_at, set_player_loadout, weapon_fire_direction, PlayerInputStep, PlayerSim,
    SpatialWorld, WeaponDef, CLIMB_HEIGHT,
};
use kr_server::simbots::{
    air_strafe_inputs, find_nav_path, has_line_of_sight, has_standing_headroom,
    probe_horizontal_rays, BotSkillTier,
};
use kr_server::bot_nn::{BotPolicyNet, ACT_DIM, KRDEMO_MAGIC, OBS_DIM};
use rayon::prelude::*;
use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const RESPAWN_DELAY_S: f64 = 3.0;
const STUDENT_ID: u32 = 900_001;
const OPPONENT_ID: u32 = 900_002;
const HOP_HEAD_MARGIN: f64 = 1.0;
const TEACHER_FIRE_YAW_GATE: f64 = 0.072;
const TEACHER_FIRE_PITCH_GATE: f64 = 0.098;
const STUCK_TRIGGER_S: f64 = 0.45;
const RAY_PROBE_MAX_DIST: f64 = 25.0;
const FLICK_YAW_MULT: f64 = 1.45;
const LOW_HP_RETREAT_RATIO: f64 = 0.35;
const LOW_AMMO_SAFE_RELOAD_RATIO: f64 = 0.25;
const DAMAGE_MEMORY_S: f64 = 2.5;

#[derive(Clone)]
struct Config {
    maps: Vec<String>,
    seeds: Vec<u64>,
    ticks: usize,
    opponents: Vec<AgentKind>,
    weights_path: Option<PathBuf>,
    beta: f64,
    combat_spawn_frac: f64,
    lead_ticks: f64,
    fire_yaw_gate: f64,
    fire_pitch_gate: f64,
    out_path: PathBuf,
}

struct XorRng(u64);

impl XorRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn wrap_pi(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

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
    let mut maps = vec!["burg".to_string(), "littletown".to_string(), "sandstorm".to_string()];
    let mut seeds = vec![101u64, 202, 303, 404, 505, 606];
    let mut ticks = 900usize;
    let mut opponents = vec![
        AgentKind::Cs2ProxyHard,
        AgentKind::NativeAutoBhop,
        AgentKind::GreedyWalkBaseline,
    ];
    let mut weights_path = None;
    let mut beta = 1.0f64;
    let mut combat_spawn_frac = 0.0f64;
    let mut lead_ticks = 0.0f64;
    let mut fire_yaw_gate = TEACHER_FIRE_YAW_GATE;
    let mut fire_pitch_gate = TEACHER_FIRE_PITCH_GATE;
    let mut out_path = PathBuf::from("/var/tmp/krunk-data/aim_training/run7_rust_dagger/rollouts/round0.krdemo");

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--maps" => {
                i += 1;
                maps = args[i]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--seeds" => {
                i += 1;
                seeds = args[i]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u64>().ok())
                    .collect();
            }
            "--ticks" => {
                i += 1;
                ticks = args[i].parse().map_err(|e| format!("bad --ticks: {e}"))?;
            }
            "--opponents" => {
                i += 1;
                let mut ops = Vec::new();
                for s in args[i].split(',') {
                    if let Some(k) = AgentKind::parse(s) {
                        ops.push(k);
                    }
                }
                if !ops.is_empty() {
                    opponents = ops;
                }
            }
            "--weights" => {
                i += 1;
                weights_path = Some(PathBuf::from(&args[i]));
            }
            "--beta" => {
                i += 1;
                beta = args[i].parse().map_err(|e| format!("bad --beta: {e}"))?;
                beta = beta.clamp(0.0, 1.0);
            }
            "--combat-spawn-frac" => {
                i += 1;
                combat_spawn_frac = args[i]
                    .parse()
                    .map_err(|e| format!("bad --combat-spawn-frac: {e}"))?;
                combat_spawn_frac = combat_spawn_frac.clamp(0.0, 1.0);
            }
            "--lead-ticks" => {
                i += 1;
                lead_ticks = args[i]
                    .parse()
                    .map_err(|e| format!("bad --lead-ticks: {e}"))?;
                lead_ticks = lead_ticks.clamp(0.0, 4.0);
            }
            "--fire-yaw-gate" => {
                i += 1;
                fire_yaw_gate = args[i]
                    .parse()
                    .map_err(|e| format!("bad --fire-yaw-gate: {e}"))?;
                fire_yaw_gate = fire_yaw_gate.clamp(0.01, PI);
            }
            "--fire-pitch-gate" => {
                i += 1;
                fire_pitch_gate = args[i]
                    .parse()
                    .map_err(|e| format!("bad --fire-pitch-gate: {e}"))?;
                fire_pitch_gate = fire_pitch_gate.clamp(0.01, PI);
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    Ok(Config {
        maps,
        seeds,
        ticks,
        opponents,
        weights_path,
        beta,
        combat_spawn_frac,
        lead_ticks,
        fire_yaw_gate,
        fire_pitch_gate,
        out_path,
    })
}

struct TeacherNav {
    goal: [f64; 3],
    path: Vec<[f64; 3]>,
    path_idx: usize,
    path_refresh_s: f64,
    strafe_dir: f64,
    strafe_timer_s: f64,
    strafe_phase: f64,
    stuck_s: f64,
    last_pos: [f64; 3],
    bhop_chain: u32,
    fire_cooldown_s: f64,
    last_damaged_from: Option<[f64; 3]>,
    damage_memory_s: f64,
    last_hp: f64,
    last_seen_enemy_pos: Option<[f64; 3]>,
    last_seen_age_s: f64,
    prev_has_los: bool,
}

impl TeacherNav {
    fn new(spawn: [f64; 3]) -> Self {
        Self {
            goal: spawn,
            path: Vec::new(),
            path_idx: 0,
            path_refresh_s: 0.0,
            strafe_dir: 1.0,
            strafe_timer_s: 0.8,
            strafe_phase: 0.0,
            stuck_s: 0.0,
            last_pos: spawn,
            bhop_chain: 0,
            fire_cooldown_s: 0.0,
            last_damaged_from: None,
            damage_memory_s: 0.0,
            last_hp: 100.0,
            last_seen_enemy_pos: None,
            last_seen_age_s: 999.0,
            prev_has_los: false,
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
        self.last_hp = 100.0;
        self.last_seen_enemy_pos = None;
        self.last_seen_age_s = 999.0;
        self.prev_has_los = false;
    }

    fn pick_goal(&mut self, world: &SpatialWorld, self_pos: [f64; 3], enemy_pos: Option<[f64; 3]>, rng: &mut XorRng, refresh_s: f64) {
        if let Some(ep) = enemy_pos {
            self.goal = ep;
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

/// Pick a real map spawn or walkable offset near `anchor` at combat distance (14-56u),
/// preferring positions with true line-of-sight so encounters are dense without fake geometry.
fn select_combat_spawn(
    world: &SpatialWorld,
    anchor: &PlayerSim,
    default_id: u32,
    default_team: u8,
    tie: usize,
    rng: &mut XorRng,
) -> ([f64; 3], f64) {
    let a_pos = [anchor.x, anchor.y, anchor.z];
    let a_eye = anchor.eye_pos();

    // 1. Prefer real map spawn points within 14-60u with clear LOS.
    let mut best_los: Vec<[f64; 3]> = Vec::new();
    let mut best_near: Vec<[f64; 3]> = Vec::new();
    for &sp in &world.spawns {
        let d = (sp[0] - a_pos[0]).hypot(sp[2] - a_pos[2]);
        if (14.0..=62.0).contains(&d) {
            let sp_eye = [sp[0], sp[1] + 9.0, sp[2]];
            if has_line_of_sight(world, a_eye, sp_eye) {
                best_los.push(sp);
            } else {
                best_near.push(sp);
            }
        }
    }
    if !best_los.is_empty() {
        let sp = best_los[(rng.next_u64() as usize) % best_los.len()];
        let yaw = (-(a_pos[0] - sp[0])).atan2(-(a_pos[2] - sp[2]));
        return (sp, wrap_pi(yaw + (rng.next_f64() - 0.5) * 0.9));
    }

    // 2. Otherwise probe walkable offsets around `anchor` along 12 rays, verified with real collision & LOS.
    let mut probe = anchor.clone();
    probe.id = default_id;
    probe.team = default_team;
    let base_angle = rng.next_f64() * 2.0 * PI;
    for step in 0..12 {
        let ang = base_angle + (step as f64) * (2.0 * PI / 12.0);
        for &dist in &[26.0, 36.0, 18.0, 46.0] {
            let cand = [a_pos[0] + ang.cos() * dist, a_pos[1], a_pos[2] + ang.sin() * dist];
            let cand_eye = [cand[0], cand[1] + 9.0, cand[2]];
            probe.x = cand[0];
            probe.y = cand[1];
            probe.z = cand[2];
            if has_line_of_sight(world, a_eye, cand_eye)
                && !blocked_horizontally(world, &mut probe, cand[0] + 1.5, cand[2], CLIMB_HEIGHT)
                && !blocked_horizontally(world, &mut probe, cand[0] - 1.5, cand[2], CLIMB_HEIGHT)
                && !blocked_horizontally(world, &mut probe, cand[0], cand[2] + 1.5, CLIMB_HEIGHT)
                && !blocked_horizontally(world, &mut probe, cand[0], cand[2] - 1.5, CLIMB_HEIGHT)
            {
                let yaw = (-(a_pos[0] - cand[0])).atan2(-(a_pos[2] - cand[2]));
                return (cand, wrap_pi(yaw + (rng.next_f64() - 0.5) * 0.9));
            }
        }
    }

    if !best_near.is_empty() {
        let sp = best_near[(rng.next_u64() as usize) % best_near.len()];
        let yaw = (-(a_pos[0] - sp[0])).atan2(-(a_pos[2] - sp[2]));
        return (sp, wrap_pi(yaw));
    }

    world.select_spawn_point_with_yaw(default_id, default_team, std::slice::from_ref(anchor), false, tie)
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    let dt = 1.0 / f64::from(DEFAULT_TICK_RATE_HZ);
    let weapon_table = default_weapon_table();
    let profile = BotSkillTier::Pro.profile();

    let student_net = if let Some(ref p) = cfg.weights_path {
        let net = BotPolicyNet::load_from_file(p)
            .map_err(|e| format!("failed to load weights {}: {e}", p.display()))?;
        eprintln!("Loaded student weights from {} (beta={:.2})", p.display(), cfg.beta);
        Some(net)
    } else {
        eprintln!("Pure teacher collection (beta=1.00)");
        None
    };

    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    let file = File::create(&cfg.out_path).map_err(|e| format!("create out failed: {e}"))?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&KRDEMO_MAGIC).map_err(|e| e.to_string())?;

    let mut total_frames = 0usize;
    let mut total_vis_frames = 0usize;
    let mut total_shots_teacher = 0usize;
    let mut total_jumps_teacher = 0usize;
    let mut total_crouches_teacher = 0usize;
    let mut total_kills_student = 0usize;
    let mut total_kills_opp = 0usize;
    let loaded_maps: Vec<SpatialWorld> = cfg
        .maps
        .iter()
        .map(|map_name| {
            SpatialWorld::load_map(map_name)
                .map_err(|e| format!("failed to load map '{map_name}': {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut jobs: Vec<(usize, usize, u64, AgentKind)> =
        Vec::with_capacity(loaded_maps.len() * cfg.seeds.len() * cfg.opponents.len());
    let mut ep_seq = 0usize;
    for map_idx in 0..loaded_maps.len() {
        for &seed in &cfg.seeds {
            for &opp_kind in &cfg.opponents {
                ep_seq += 1;
                jobs.push((ep_seq, map_idx, seed, opp_kind));
            }
        }
    }
    let base_rng_seed = 0xC011_EC70_0007_u64 ^ (cfg.seeds.first().copied().unwrap_or(1));
    let total_episodes = jobs.len();

    #[derive(Default)]
    struct EpOut {
        bytes: Vec<u8>,
        frames: usize,
        vis_frames: usize,
        shots_teacher: usize,
        jumps_teacher: usize,
        crouches_teacher: usize,
        kills_student: usize,
        kills_opp: usize,
        is_hard: bool,
        ep_kills_s: usize,
        ep_kills_o: usize,
    }

    let ep_results: Vec<EpOut> = jobs
        .par_iter()
        .map(|&(total_episodes, map_idx, seed, opp_kind)| {
            let world = &loaded_maps[map_idx];
            let mut rng = XorRng::new(
                base_rng_seed
                    .wrapping_add((total_episodes as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut out_ep = EpOut {
                bytes: Vec::with_capacity(cfg.ticks * (OBS_DIM + ACT_DIM) * 4),
                is_hard: opp_kind == AgentKind::Cs2ProxyHard,
                ..EpOut::default()
            };
            let mut frame_buf = [0u8; (OBS_DIM + ACT_DIM) * 4];
            {
                let is_combat_ep = rng.next_f64() < cfg.combat_spawn_frac;
                let tie = (seed as usize).wrapping_add(total_episodes);
                let (s_spawn, s_yaw) = world.select_spawn_point_with_yaw(STUDENT_ID, 1, &[], false, tie);
                let mut student = PlayerSim::new_with_yaw(STUDENT_ID, "dagger_student".into(), 1, s_spawn, s_yaw);
                set_player_loadout(&mut student, &weapon_table, None, false, 0, &[Some(1)]);
                student.class_index = 0;

                let (mut opp_player, mut opp_driver) = spawn_driver(
                    opp_kind,
                    OPPONENT_ID,
                    2,
                    0,
                    seed.wrapping_add(total_episodes as u64),
                    world,
                    &weapon_table,
                    std::slice::from_ref(&student),
                );
                if is_combat_ep {
                    let (csp, cyaw) = select_combat_spawn(world, &student, OPPONENT_ID, 2, tie, &mut rng);
                    opp_player.x = csp[0];
                    opp_player.y = csp[1];
                    opp_player.z = csp[2];
                    opp_player.yaw = cyaw;
                }
                let mut players = vec![student, opp_player];
                let mut nav = TeacherNav::new(s_spawn);
                let mut humanizer = HumanizerState::new(seed.wrapping_add(total_episodes as u64 * 31));
                let mut reaction_state = ReactionLatencyState::default();
                let react_cfg = ReactionLatencyConfig {
                    base_s: (profile.reaction_delay_s as f32).max(0.130),
                    ..ReactionLatencyConfig::default()
                };
                let mut s_respawn = 0.0f64;
                let mut o_respawn = 0.0f64;
                let mut seq = 1u32;
                let mut ep_kills_s = 0usize;
                let mut ep_kills_o = 0usize;

                for tick in 0..cfg.ticks {
                    seq = seq.wrapping_add(1);

                    // Respawn dead players cleanly.
                    if !players[0].alive {
                        s_respawn += dt;
                        if s_respawn >= RESPAWN_DELAY_S {
                            let opp_copy = players[1].clone();
                            let (sp, sy) = if is_combat_ep && opp_copy.alive {
                                select_combat_spawn(world, &opp_copy, STUDENT_ID, 1, tie.wrapping_add(tick), &mut rng)
                            } else {
                                world.select_spawn_point_with_yaw(
                                    STUDENT_ID, 1, &[opp_copy], false, tie.wrapping_add(tick),
                                )
                            };
                            let p = &mut players[0];
                            p.x = sp[0]; p.y = sp[1]; p.z = sp[2];
                            p.vel_x = 0.0; p.vel_y = 0.0; p.vel_z = 0.0;
                            p.yaw = sy; p.pitch = 0.0;
                            p.health = p.max_health; p.alive = true;
                            p.on_ground = true; p.did_jump = false;
                            p.crouching = false; p.crouch_val = 0.0;
                            p.slide_timer = 0.0; p.reload_timer = 0.0;
                            reset_player_ammo(p, &weapon_table, None);
                            nav.reset(sp);
                            reaction_state = ReactionLatencyState::default();
                            s_respawn = 0.0;
                        }
                    }
                    if !players[1].alive {
                        o_respawn += dt;
                        if o_respawn >= RESPAWN_DELAY_S {
                            let s_copy = players[0].clone();
                            let (sp, sy) = if is_combat_ep && s_copy.alive {
                                select_combat_spawn(world, &s_copy, OPPONENT_ID, 2, tie.wrapping_add(tick + 7), &mut rng)
                            } else {
                                world.select_spawn_point_with_yaw(
                                    OPPONENT_ID, 2, &[s_copy], false, tie.wrapping_add(tick + 7),
                                )
                            };
                            let p = &mut players[1];
                            p.x = sp[0]; p.y = sp[1]; p.z = sp[2];
                            p.vel_x = 0.0; p.vel_y = 0.0; p.vel_z = 0.0;
                            p.yaw = sy; p.pitch = 0.0;
                            p.health = p.max_health; p.alive = true;
                            p.on_ground = true; p.did_jump = false;
                            p.crouching = false; p.crouch_val = 0.0;
                            p.slide_timer = 0.0; p.reload_timer = 0.0;
                            reset_player_ammo(p, &weapon_table, None);
                            opp_driver.reset_on_respawn();
                            o_respawn = 0.0;
                        }
                    }

                    // Random-situation domain randomization (~15% of episodes): sudden
                    // mid-round teleport to another spawn, random ammo/HP, forced nav replan.
                    if total_episodes % 7 == 0 && tick == cfg.ticks / 2 && players[0].alive && !world.spawns.is_empty() {
                        let ridx = (rng.next_u64() as usize) % world.spawns.len();
                        let rsp = world.spawns[ridx];
                        players[0].x = rsp[0];
                        players[0].y = rsp[1];
                        players[0].z = rsp[2];
                        players[0].yaw = wrap_pi(rng.next_f64() * 2.0 * PI);
                        players[0].health = 30 + ((rng.next_u64() % 71) as i32);
                        nav.path.clear();
                        nav.path_refresh_s = 0.0;
                    }

                    // Step opponent driver first.
                    let s_hp_before = players[0].health;
                    if players[1].alive {
                        let out = opp_driver.step_tick(&mut players, world, &weapon_table, dt, seq);
                        if out.fired_this_tick && players[0].alive {
                            let wid = players[1].active_weapon_id();
                            if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                                let origin = players[1].eye_pos();
                                let dir = weapon_fire_direction(players[1].yaw, players[1].pitch);
                                if let Some(hit) = resolve_hitscan_at(OPPONENT_ID, origin, dir, w, world, &players, None) {
                                    if hit.target_id == STUDENT_ID {
                                        players[0].health = (players[0].health - hit.damage).max(0);
                                        if players[0].health <= 0 && players[0].alive {
                                            players[0].alive = false;
                                            out_ep.kills_opp += 1;
                                            ep_kills_o += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if players[0].alive && players[0].health < s_hp_before {
                        nav.last_damaged_from = Some([players[1].x, players[1].y, players[1].z]);
                        nav.damage_memory_s = DAMAGE_MEMORY_S;
                    }
                    if nav.damage_memory_s > 0.0 {
                        nav.damage_memory_s = (nav.damage_memory_s - dt).max(0.0);
                        if nav.damage_memory_s <= 0.0 {
                            nav.last_damaged_from = None;
                        }
                    }

                    if !players[0].alive {
                        continue;
                    }

                    let self_pos = [players[0].x, players[0].y, players[0].z];
                    let self_vel = [players[0].vel_x, players[0].vel_y, players[0].vel_z];
                    let self_yaw = players[0].yaw;
                    let self_pitch = players[0].pitch;
                    let self_on_ground = players[0].on_ground;
                    let self_crouching = players[0].crouching;
                    let self_slide_timer = players[0].slide_timer;
                    let self_can_slide = players[0].can_slide;
                    let self_ammo_ratio = active_ammo_ratio(&players[0], &weapon_table);
                    let self_hp_ratio = (f64::from(players[0].health) / f64::from(players[0].max_health.max(1))).clamp(0.0, 1.0);
                    let self_reload_timer = players[0].reload_timer;
                    let self_air_time = players[0].air_time;
                    let self_class = players[0].class_index;
                    let self_weapon_range = weapon_table
                        .get(players[0].active_weapon_id().max(0) as usize)
                        .map(|w| w.range)
                        .unwrap_or(180.0);
                    let hspd = self_vel[0].hypot(self_vel[2]);

                    nav.fire_cooldown_s = (nav.fire_cooldown_s - dt).max(0.0);
                    nav.path_refresh_s = (nav.path_refresh_s - dt).max(0.0);
                    nav.strafe_phase = (nav.strafe_phase + dt * 2.8) % (2.0 * PI);
                    nav.strafe_timer_s -= dt;
                    if nav.strafe_timer_s <= 0.0 {
                        nav.strafe_dir = -nav.strafe_dir;
                        nav.strafe_timer_s = 0.45 + rng.next_f64() * 0.65;
                    }

                    let moved = (self_pos[0] - nav.last_pos[0]).hypot(self_pos[2] - nav.last_pos[2]);
                    if moved < 0.15 {
                        nav.stuck_s = (nav.stuck_s + dt).min(STUCK_TRIGGER_S * 2.0);
                    } else {
                        nav.stuck_s = (nav.stuck_s - dt * 2.0).max(0.0);
                    }
                    nav.last_pos = self_pos;

                    let self_eye = players[0].eye_pos();
                    let rays_8 = probe_horizontal_rays(&world, self_eye, self_yaw, RAY_PROBE_MAX_DIST);
                    let enemy_alive = players[1].alive;
                    let enemy_pos = [players[1].x, players[1].y, players[1].z];
                    let enemy_speed = players[1].vel_x.hypot(players[1].vel_z);
                    let aim_height_frac = if profile.headshot_bias && players[1].on_ground && enemy_speed < 15.0 {
                        0.86
                    } else if profile.headshot_bias {
                        0.78
                    } else {
                        0.65
                    };
                    let enemy_eye = [
                        players[1].x,
                        players[1].y + players[1].adjusted_height() * aim_height_frac,
                        players[1].z,
                    ];
                    let has_los = enemy_alive && has_line_of_sight(&world, self_eye, enemy_eye);
                    let dist = (enemy_pos[0] - self_pos[0]).hypot(enemy_pos[2] - self_pos[2]);
                    let aim_yaw = (-(enemy_pos[0] - self_pos[0])).atan2(-(enemy_pos[2] - self_pos[2]));
                    let aim_pitch = (enemy_eye[1] - self_eye[1]).atan2(dist.max(0.1)).clamp(-0.78, 0.78);
                    // Predictive velocity lead for teacher tracking (clamped by simbots fire gate on current tick).
                    let lead_dt = cfg.lead_ticks * dt;
                    let lead_x = enemy_pos[0] + players[1].vel_x * lead_dt;
                    let lead_y = enemy_eye[1] + players[1].vel_y * lead_dt;
                    let lead_z = enemy_pos[2] + players[1].vel_z * lead_dt;
                    let lead_dist = (lead_x - self_pos[0]).hypot(lead_z - self_pos[2]);
                    let lead_yaw = (-(lead_x - self_pos[0])).atan2(-(lead_z - self_pos[2]));
                    let lead_pitch = (lead_y - self_eye[1]).atan2(lead_dist.max(0.1)).clamp(-0.78, 0.78);
                    let enemy_hp_ratio = (f64::from(players[1].health) / f64::from(players[1].max_health.max(1))).clamp(0.0, 1.0);

                    if has_los {
                        nav.last_seen_enemy_pos = Some(enemy_pos);
                        nav.last_seen_age_s = 0.0;
                    } else {
                        nav.last_seen_age_s = (nav.last_seen_age_s + dt).min(999.0);
                    }
                    let just_lost_los = nav.prev_has_los && !has_los;
                    nav.prev_has_los = has_los;

                    let pursuit_target = if enemy_alive {
                        if has_los || nav.last_seen_age_s > 2.5 {
                            Some(enemy_pos)
                        } else {
                            nav.last_seen_enemy_pos.or(Some(enemy_pos))
                        }
                    } else {
                        None
                    };
                    let refresh_s = if has_los || nav.last_seen_age_s < 2.0 {
                        0.25
                    } else {
                        0.45
                    };
                    if just_lost_los || nav.path_refresh_s <= 0.0 || nav.path.is_empty() || nav.stuck_s > STUCK_TRIGGER_S {
                        nav.pick_goal(&world, self_pos, pursuit_target, &mut rng, refresh_s);
                    }
                    let (active_wp, next_turn_angle) = nav.active_waypoint(self_pos);
                    let gdx = active_wp[0] - self_pos[0];
                    let gdz = active_wp[2] - self_pos[2];
                    let goal_dist = gdx.hypot(gdz);
                    let goal_yaw = if goal_dist > 1e-3 { (-gdx).atan2(-gdz) } else { self_yaw };
                    let goal_yaw_err = wrap_pi(goal_yaw - self_yaw);

                    let reacted = reaction_state.update(
                        has_los,
                        if enemy_alive { Some(OPPONENT_ID) } else { None },
                        dt as f32,
                        &react_cfg,
                        &mut humanizer.rng,
                    );
                    let perceived = has_los && reacted;
                    let behavior_code = if self_ammo_ratio <= 0.0
                        || self_reload_timer > 0.0
                        || (self_ammo_ratio <= LOW_AMMO_SAFE_RELOAD_RATIO && !has_los)
                    {
                        0.85
                    } else if self_hp_ratio <= LOW_HP_RETREAT_RATIO {
                        1.0
                    } else if perceived {
                        0.5
                    } else {
                        0.0
                    };
                    let threat_yaw_err = nav
                        .last_damaged_from
                        .map(|dp| wrap_pi((-(dp[0] - self_pos[0])).atan2(-(dp[2] - self_pos[2])) - self_yaw) as f32)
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
                            [(enemy_pos[0] - self_pos[0]) as f32, (enemy_pos[1] - self_pos[1]) as f32, (enemy_pos[2] - self_pos[2]) as f32]
                        } else {
                            [0.0; 3]
                        },
                        enemy_rel_vel: if perceived {
                            [(players[1].vel_x - self_vel[0]) as f32, (players[1].vel_y - self_vel[1]) as f32, (players[1].vel_z - self_vel[2]) as f32]
                        } else {
                            [0.0; 3]
                        },
                        enemy_dist: if perceived { dist as f32 } else { 100.0 },
                        enemy_los: perceived,
                        enemy_yaw_err: if perceived { wrap_pi(aim_yaw - self_yaw) as f32 } else { 0.0 },
                        enemy_pitch_err: if perceived { (aim_pitch - self_pitch) as f32 } else { 0.0 },
                        enemy_hp_ratio: if perceived { enemy_hp_ratio as f32 } else { 1.0 },
                        rays_8,
                        weapon_class: self_class as f32,
                        weapon_range: self_weapon_range as f32,
                        bhop_chain: nav.bhop_chain as f32,
                        arc_clearance,
                        threat_yaw_err,
                        goal_dist: goal_dist as f32,
                        goal_yaw_err: goal_yaw_err as f32,
                        next_turn_angle: next_turn_angle as f32,
                        stuck_ratio: (nav.stuck_s / STUCK_TRIGGER_S).clamp(0.0, 1.0) as f32,
                        behavior_code,
                        air_time: self_air_time as f32,
                        strafe_phase: nav.strafe_phase as f32,
                    };
                    let obs_arr: [f32; OBS_DIM] = build_feature_vector(&features);

                    // Compute expert teacher action in exact KRBOT1 14-dim action space.
                    let mut t_act = [0.0f32; ACT_DIM];
                    let yaw_rate_tick = (profile.aim_yaw_rate * dt).max(1e-3);
                    let pitch_rate_tick = (profile.aim_pitch_rate * dt).max(1e-3);
                    let clear_ahead = rays_8[0] > 0.22;
                    let headroom = has_standing_headroom(&world, &players[0], HOP_HEAD_MARGIN);

                    let low_hp = self_hp_ratio <= LOW_HP_RETREAT_RATIO;
                    let safe_reload_window = !has_los && self_ammo_ratio <= LOW_AMMO_SAFE_RELOAD_RATIO && self_reload_timer <= 0.0;
                    if perceived {
                        let yerr_now = wrap_pi(aim_yaw - self_yaw);
                        let perr_now = aim_pitch - self_pitch;
                        let yerr_lead = wrap_pi(lead_yaw - self_yaw);
                        let perr_lead = lead_pitch - self_pitch;
                        // Match simbots.rs FLICK_YAW_MULT (1.45x when |dyaw| > 0.75) so large snaps
                        // trigger fast flicks without overshooting medium corrections.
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
                        t_act[6] = ((1.0 * perr_lead) / pitch_rate_tick).clamp(-1.0, 1.0) as f32;
                        let fire_ok = self_reload_timer <= 0.0
                            && self_ammo_ratio > 0.0
                            && yerr_now.abs() <= cfg.fire_yaw_gate
                            && perr_now.abs() <= cfg.fire_pitch_gate;
                        t_act[4] = if fire_ok { 1.0 } else { 0.0 };
                        t_act[7] = if self_ammo_ratio <= 0.0 { 1.0 } else { 0.0 };

                        // Deterministic ADAD strafe tied to obs[47] = sin(strafe_phase) so the NN learns crisp dodging.
                        let mut sdir = if nav.strafe_phase.sin() >= 0.0 { 1.0 } else { -1.0 };
                        if low_hp {
                            // Low HP: bias strafe toward the more open escape side while returning fire.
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
                        // Slidehop to close fast when healthy and > 34u; hold crisp counter-strafe inside 34u.
                        if !low_hp && dist > 34.0 {
                            if clear_ahead && headroom && self_on_ground && !players[0].did_jump {
                                t_act[2] = 1.0;
                            }
                            if !self_on_ground && self_vel[1] <= 0.0 && self_can_slide {
                                t_act[3] = 1.0;
                            }
                        } else if low_hp && dist > 26.0 && rays_8[4] > 0.25 && self_on_ground && !players[0].did_jump {
                            t_act[2] = 1.0;
                        } else {
                            t_act[2] = 0.0;
                            t_act[3] = 0.0;
                        }
                    } else {
                        let threat_active = nav.damage_memory_s > 0.0 && threat_yaw_err.abs() > 0.22;
                        let mut steer = goal_yaw_err;
                        if threat_active {
                            // Immediate 180-turn / snap toward attacker when damaged from behind without LOS.
                            steer = f64::from(threat_yaw_err);
                        } else if let (Some(lpos), true) = (nav.last_seen_enemy_pos, nav.last_seen_age_s < 1.2) {
                            let lp_yaw = (-(lpos[0] - self_pos[0])).atan2(-(lpos[2] - self_pos[2]));
                            let lp_err = wrap_pi(lp_yaw - self_yaw);
                            if lp_err.abs() < 1.2 && clear_ahead && !low_hp {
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
                        t_act[4] = 0.0;
                        t_act[7] = if safe_reload_window || (self_ammo_ratio <= 0.0 && self_reload_timer <= 0.0) {
                            1.0
                        } else {
                            0.0
                        };

                        if threat_active {
                            // Strafe perpendicular toward more open space while whipping around to acquire attacker.
                            let sdir = if rays_8[2] >= rays_8[6] { 1.0 } else { -1.0 };
                            t_act[0] = if low_hp && rays_8[4] > 0.18 { -0.60 } else { 0.15 };
                            t_act[1] = (0.90 * sdir) as f32;
                            t_act[8] = sdir as f32;
                            t_act[2] = 0.0;
                            t_act[3] = 0.0;
                        } else if low_hp || self_reload_timer > 0.0 {
                            // Retreat / safe reload toward open cover lane instead of blindly charging.
                            let sdir = if rays_8[2] >= rays_8[6] { 1.0 } else { -1.0 };
                            t_act[0] = if clear_ahead { 0.85 } else { -0.35 };
                            t_act[1] = (0.75 * sdir) as f32;
                            t_act[8] = sdir as f32;
                            if clear_ahead && headroom && self_on_ground && !players[0].did_jump {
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
                            if clear_ahead && headroom && !players[0].did_jump {
                                t_act[2] = 1.0;
                            }
                        }
                    }

                    // Write (obs, teacher_act) frame in KRDEMO1 format as a single batched memcpy.
                    let mut off = 0usize;
                    for &v in &obs_arr {
                        frame_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        off += 4;
                    }
                    for &v in &t_act {
                        frame_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        off += 4;
                    }
                    out_ep.bytes.extend_from_slice(&frame_buf);
                    out_ep.frames += 1;
                    if perceived { out_ep.vis_frames += 1; }
                    if t_act[4] > 0.5 { out_ep.shots_teacher += 1; }
                    if t_act[2] > 0.5 { out_ep.jumps_teacher += 1; }
                    if t_act[3] > 0.5 { out_ep.crouches_teacher += 1; }

                    // Execute DAgger mix: teacher with prob beta, student with prob (1 - beta).
                    let use_teacher = student_net.is_none() || rng.next_f64() < cfg.beta;
                    let (exec_fwd, exec_right, exec_jump, exec_crouch, exec_reload, exec_dyaw, exec_dpitch, exec_fire) =
                        if use_teacher {
                            (
                                t_act[0], t_act[1], t_act[2] > 0.5, t_act[3] > 0.5, t_act[7] > 0.5,
                                t_act[5], t_act[6], t_act[4] > 0.5,
                            )
                        } else {
                            let net = student_net.as_ref().unwrap();
                            let raw_out = net.forward(&obs_arr);
                            let proposed = DecodedAction::from_raw(raw_out);
                            let act_ctx = ActionContext {
                                alive: true,
                                on_ground: self_on_ground,
                                did_jump: players[0].did_jump,
                                can_slide: self_can_slide,
                                vel_y: self_vel[1] as f32,
                                has_los,
                                ammo_ratio: self_ammo_ratio as f32,
                                horiz_speed: hspd as f32,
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
                            let dec = apply_humanizer(&proposed, &act_ctx, &h_cfg, &mut humanizer, dt as f32);
                            (
                                dec.move_z, dec.move_x, dec.jump, dec.crouch, dec.reload,
                                dec.aim_dyaw, dec.aim_dpitch, dec.fire,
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
                        yaw: wrap_pi(self_yaw + f64::from(exec_dyaw) * profile.aim_yaw_rate * yaw_mult * dt) as f32,
                        pitch: (self_pitch + f64::from(exec_dpitch) * profile.aim_pitch_rate * dt)
                            .clamp(-0.78, 0.78) as f32,
                        scope: false,
                        jump: exec_jump,
                        crouch: exec_crouch,
                        reload: exec_reload,
                        scroll: 0,
                        weapon_slot: Some(players[0].weapon_slot),
                        slowdown: 0.0,
                        reset: 0,
                        interact: false,
                    };
                    proc_inputs_step(&mut players[0], &step, &world, &weapon_table, dt);
                    if exec_jump {
                        nav.bhop_chain = nav.bhop_chain.saturating_add(1);
                    } else if players[0].on_ground && !players[0].did_jump {
                        nav.bhop_chain = 0;
                    }

                    let nn_yerr = wrap_pi(aim_yaw - players[0].yaw).abs();
                    let nn_perr = (aim_pitch - players[0].pitch).abs();
                    if exec_fire
                        && perceived
                        && nav.fire_cooldown_s <= 0.0
                        && players[0].reload_timer <= 0.0
                        && active_ammo_ratio(&players[0], &weapon_table) > 0.0
                        && nn_yerr < profile.aim_fire_gate_rad
                        && nn_perr < (profile.aim_fire_gate_rad * 1.35)
                    {
                        let wid = players[0].active_weapon_id();
                        if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                            let slot = players[0].weapon_slot as usize;
                            if let Some(ammo_cell) = players[0].ammos.get_mut(slot) {
                                if ammo_cell.is_finite() && *ammo_cell > 0.0 {
                                    *ammo_cell = (*ammo_cell - 1.0).max(0.0);
                                }
                            }
                            let origin = players[0].eye_pos();
                            let dir = weapon_fire_direction(players[0].yaw, players[0].pitch);
                            if let Some(hit) = resolve_hitscan_at(STUDENT_ID, origin, dir, w, &world, &players, None) {
                                if hit.target_id == OPPONENT_ID {
                                    players[1].health = (players[1].health - hit.damage).max(0);
                                    if players[1].health <= 0 && players[1].alive {
                                        players[1].alive = false;
                                        out_ep.kills_student += 1;
                                        ep_kills_s += 1;
                                    }
                                }
                            }
                            nav.fire_cooldown_s = w.fire_cooldown_s;
                        }
                    }
                }
                out_ep.ep_kills_s = ep_kills_s;
                out_ep.ep_kills_o = ep_kills_o;
            }
            out_ep
        })
        .collect();

    let mut hard_wins = 0usize;
    let mut hard_draws = 0usize;
    let mut hard_losses = 0usize;
    let mut hard_kills_s = 0usize;
    let mut hard_kills_o = 0usize;
    for ep in ep_results {
        writer.write_all(&ep.bytes).map_err(|e| e.to_string())?;
        total_frames += ep.frames;
        total_vis_frames += ep.vis_frames;
        total_shots_teacher += ep.shots_teacher;
        total_jumps_teacher += ep.jumps_teacher;
        total_crouches_teacher += ep.crouches_teacher;
        total_kills_student += ep.kills_student;
        total_kills_opp += ep.kills_opp;
        if ep.is_hard {
            hard_kills_s += ep.ep_kills_s;
            hard_kills_o += ep.ep_kills_o;
            if ep.ep_kills_s > ep.ep_kills_o {
                hard_wins += 1;
            } else if ep.ep_kills_s == ep.ep_kills_o {
                hard_draws += 1;
            } else {
                hard_losses += 1;
            }
        }
    }

    writer.flush().map_err(|e| e.to_string())?;
    let vis_pct = if total_frames > 0 { 100.0 * (total_vis_frames as f64) / (total_frames as f64) } else { 0.0 };
    println!(
        "KRDEMO1_OK out={} episodes={} frames={} vis={} ({:.1}%) teacher_fire={} teacher_jump={} teacher_crouch={} kills_student={} kills_opp={} vs_hard={}-{}-{} ({}v{})",
        cfg.out_path.display(),
        total_episodes,
        total_frames,
        total_vis_frames,
        vis_pct,
        total_shots_teacher,
        total_jumps_teacher,
        total_crouches_teacher,
        total_kills_student,
        total_kills_opp,
        hard_wins,
        hard_draws,
        hard_losses,
        hard_kills_s,
        hard_kills_o,
    );
    Ok(())
}
