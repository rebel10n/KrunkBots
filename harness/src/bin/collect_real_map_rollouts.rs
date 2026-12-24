#[path = "../agents.rs"]
mod agents;

use agents::{spawn_driver, AgentKind};
use kr_bots::{
    apply_humanizer, build_feature_vector, ActionContext, BotFeatures, DecodedAction,
    HumanizerConfig, HumanizerState, ReactionLatencyConfig, ReactionLatencyState,
};
use kr_server::protocol::DEFAULT_TICK_RATE_HZ;
use kr_server::sim::{
    default_weapon_table, proc_inputs_step, reset_player_ammo, resolve_hitscan_at,
    set_player_loadout, weapon_fire_direction, PlayerInputStep, PlayerSim, SpatialWorld,
    WeaponDef,
};
use kr_server::simbots::{
    air_strafe_inputs, find_nav_path, has_line_of_sight, has_standing_headroom,
    probe_horizontal_rays, BotSkillTier,
};
use kr_server::bot_nn::{BotPolicyNet, ACT_DIM, KRDEMO_MAGIC, OBS_DIM};
use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const RESPAWN_DELAY_S: f64 = 3.0;
const STUDENT_ID: u32 = 900_001;
const OPPONENT_ID: u32 = 900_002;
const HOP_HEAD_MARGIN: f64 = 1.0;
const TEACHER_FIRE_YAW_GATE: f64 = 0.068;
const TEACHER_FIRE_PITCH_GATE: f64 = 0.095;
const STUCK_TRIGGER_S: f64 = 0.75;

#[derive(Clone)]
struct Config {
    maps: Vec<String>,
    seeds: Vec<u64>,
    ticks: usize,
    opponents: Vec<AgentKind>,
    weights_path: Option<PathBuf>,
    beta: f64,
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
    last_hp: f64,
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
            last_hp: 100.0,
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
        self.last_hp = 100.0;
    }

    fn pick_goal(&mut self, world: &SpatialWorld, self_pos: [f64; 3], enemy_pos: Option<[f64; 3]>, rng: &mut XorRng) {
        if let Some(ep) = enemy_pos {
            self.goal = ep;
        } else if !world.spawns.is_empty() {
            let idx = (rng.next_u64() as usize) % world.spawns.len();
            self.goal = world.spawns[idx];
        }
        self.path = find_nav_path(world, self_pos, self.goal);
        self.path_idx = 0;
        self.path_refresh_s = 0.6;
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
    let mut total_shots_teacher = 0usize;
    let mut total_jumps_teacher = 0usize;
    let mut total_crouches_teacher = 0usize;
    let mut total_kills_student = 0usize;
    let mut total_kills_opp = 0usize;
    let mut total_episodes = 0usize;
    let mut rng = XorRng::new(0xC011_EC70_0007_u64 ^ (cfg.seeds.first().copied().unwrap_or(1)));

    for map_name in &cfg.maps {
        let world = SpatialWorld::load_map(map_name)
            .map_err(|e| format!("failed to load map '{map_name}': {e}"))?;

        for &seed in &cfg.seeds {
            for &opp_kind in &cfg.opponents {
                total_episodes += 1;
                let tie = (seed as usize).wrapping_add(total_episodes);
                let (s_spawn, s_yaw) = world.select_spawn_point_with_yaw(STUDENT_ID, 1, &[], false, tie);
                let mut student = PlayerSim::new_with_yaw(STUDENT_ID, "dagger_student".into(), 1, s_spawn, s_yaw);
                set_player_loadout(&mut student, &weapon_table, None, false, 0, &[Some(1)]);
                student.class_index = 0;

                let (opp_player, mut opp_driver) = spawn_driver(
                    opp_kind,
                    OPPONENT_ID,
                    2,
                    0,
                    seed.wrapping_add(total_episodes as u64),
                    &world,
                    &weapon_table,
                    std::slice::from_ref(&student),
                );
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

                for tick in 0..cfg.ticks {
                    seq = seq.wrapping_add(1);

                    // Respawn dead players cleanly.
                    if !players[0].alive {
                        s_respawn += dt;
                        if s_respawn >= RESPAWN_DELAY_S {
                            let opp_copy = players[1].clone();
                            let (sp, sy) = world.select_spawn_point_with_yaw(
                                STUDENT_ID, 1, &[opp_copy], false, tie.wrapping_add(tick),
                            );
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
                            let (sp, sy) = world.select_spawn_point_with_yaw(
                                OPPONENT_ID, 2, &[s_copy], false, tie.wrapping_add(tick + 7),
                            );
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
                        let out = opp_driver.step_tick(&mut players, &world, &weapon_table, dt, seq);
                        if out.fired_this_tick && players[0].alive {
                            let wid = players[1].active_weapon_id();
                            if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                                let origin = players[1].eye_pos();
                                let dir = weapon_fire_direction(players[1].yaw, players[1].pitch);
                                if let Some(hit) = resolve_hitscan_at(OPPONENT_ID, origin, dir, w, &world, &players, None) {
                                    if hit.target_id == STUDENT_ID {
                                        players[0].health = (players[0].health - hit.damage).max(0);
                                        if players[0].health <= 0 && players[0].alive {
                                            players[0].alive = false;
                                            total_kills_opp += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if players[0].alive && players[0].health < s_hp_before {
                        nav.last_damaged_from = Some([players[1].x, players[1].y, players[1].z]);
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
                    nav.strafe_phase = wrap_pi(nav.strafe_phase + dt * 2.4);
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

                    let rays_8 = probe_horizontal_rays(&world, self_pos, self_yaw, 40.0);
                    let enemy_alive = players[1].alive;
                    let enemy_pos = [players[1].x, players[1].y, players[1].z];
                    let enemy_eye = players[1].eye_pos();
                    let self_eye = players[0].eye_pos();
                    let has_los = enemy_alive && has_line_of_sight(&world, self_eye, enemy_eye);
                    let dist = (enemy_pos[0] - self_pos[0]).hypot(enemy_pos[2] - self_pos[2]);
                    let aim_yaw = (-(enemy_pos[0] - self_pos[0])).atan2(-(enemy_pos[2] - self_pos[2]));
                    let aim_pitch = (enemy_eye[1] - self_eye[1]).atan2(dist.max(0.1)).clamp(-0.78, 0.78);
                    let enemy_hp_ratio = (f64::from(players[1].health) / f64::from(players[1].max_health.max(1))).clamp(0.0, 1.0);

                    if nav.path_refresh_s <= 0.0 || nav.path.is_empty() || nav.stuck_s > STUCK_TRIGGER_S {
                        nav.pick_goal(&world, self_pos, if enemy_alive { Some(enemy_pos) } else { None }, &mut rng);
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
                    let behavior_code = if perceived {
                        if self_ammo_ratio <= 0.0 { 0.85 } else { 0.5 }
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

                    if perceived {
                        let yerr = wrap_pi(aim_yaw - self_yaw);
                        let perr = aim_pitch - self_pitch;
                        t_act[5] = ((0.92 * yerr) / yaw_rate_tick).clamp(-1.0, 1.0) as f32;
                        t_act[6] = ((0.92 * perr) / pitch_rate_tick).clamp(-1.0, 1.0) as f32;
                        let fire_ok = self_reload_timer <= 0.0
                            && self_ammo_ratio > 0.0
                            && yerr.abs() <= TEACHER_FIRE_YAW_GATE
                            && perr.abs() <= TEACHER_FIRE_PITCH_GATE;
                        t_act[4] = if fire_ok { 1.0 } else { 0.0 };
                        t_act[7] = if self_ammo_ratio <= 0.0 { 1.0 } else { 0.0 };

                        let mut sdir = nav.strafe_dir;
                        if sdir > 0.0 && rays_8[2] < 0.16 {
                            sdir = -1.0;
                        } else if sdir < 0.0 && rays_8[6] < 0.16 {
                            sdir = 1.0;
                        }
                        t_act[1] = (0.85 * sdir) as f32;
                        t_act[8] = sdir as f32;
                        t_act[0] = if dist > 35.0 && clear_ahead {
                            0.75
                        } else if dist < 10.0 {
                            -0.45
                        } else {
                            0.0
                        };
                        // Hold ground / counter-strafe inside 35u so shots stay crisp; slidehop when closing > 35u.
                        if dist > 35.0 {
                            if clear_ahead && headroom && self_on_ground && !players[0].did_jump {
                                t_act[2] = 1.0;
                            }
                            if !self_on_ground && self_vel[1] <= 0.0 && self_can_slide {
                                t_act[3] = 1.0;
                            }
                        } else {
                            t_act[2] = 0.0;
                            t_act[3] = 0.0;
                        }
                    } else {
                        let mut steer = goal_yaw_err;
                        if !clear_ahead || rays_8[1].min(rays_8[7]) < 0.16 {
                            let right_open = rays_8[2] + 0.7 * rays_8[1];
                            let left_open = rays_8[6] + 0.7 * rays_8[7];
                            steer = if right_open >= left_open { 0.9 } else { -0.9 };
                        }
                        t_act[5] = ((0.75 * steer) / yaw_rate_tick).clamp(-1.0, 1.0) as f32;
                        t_act[6] = ((-0.60 * self_pitch) / pitch_rate_tick).clamp(-1.0, 1.0) as f32;
                        t_act[4] = 0.0;
                        t_act[7] = if self_ammo_ratio <= 0.25 && self_reload_timer <= 0.0 { 1.0 } else { 0.0 };

                        if !self_on_ground {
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

                    // Write (obs, teacher_act) frame in KRDEMO1 format.
                    for v in &obs_arr {
                        writer.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                    for v in &t_act {
                        writer.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                    total_frames += 1;
                    if t_act[4] > 0.5 { total_shots_teacher += 1; }
                    if t_act[2] > 0.5 { total_jumps_teacher += 1; }
                    if t_act[3] > 0.5 { total_crouches_teacher += 1; }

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

                    let step = PlayerInputStep {
                        seq,
                        forward: exec_fwd,
                        right: exec_right,
                        yaw: wrap_pi(self_yaw + f64::from(exec_dyaw) * profile.aim_yaw_rate * dt) as f32,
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
                                        total_kills_student += 1;
                                    }
                                }
                            }
                            nav.fire_cooldown_s = w.fire_cooldown_s;
                        }
                    }
                }
            }
        }
    }

    writer.flush().map_err(|e| e.to_string())?;
    println!(
        "KRDEMO1_OK out={} episodes={} frames={} teacher_fire={} teacher_jump={} teacher_crouch={} kills_student={} kills_opp={}",
        cfg.out_path.display(),
        total_episodes,
        total_frames,
        total_shots_teacher,
        total_jumps_teacher,
        total_crouches_teacher,
        total_kills_student,
        total_kills_opp,
    );
    Ok(())
}
