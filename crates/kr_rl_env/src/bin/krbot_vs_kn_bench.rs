//! Pure-Rust + C11 head-to-head benchmark comparing:
//!   - A faithful KrunkNative-style reference controller (smooth nav + slidehop
//!     + air-strafe + velocity-lead combat matching bot_move.c / bot_policy.c)
//!   - Baseline /var/tmp/krunk-data/aim_training/champion.krbot
//!   - /var/tmp/krunk-data/aim_training/champion_bhop_rl.krbot
//!   - /var/tmp/krunk-data/aim_training/champion_beats_kn.krbot (when present)
//!
//! Runs across official maps [0..7] inside `kn_rl_env` via FFI and prints a
//! side-by-side table of navigation, traversal, and combat metrics.

use kr_rl_env::ffi::{self, KnBotFeatures, KnRlActor, KnRlColGrid};
use kr_rl_env::{EpisodeStats, RewardBreakdown, ACT_DIM, DEFAULT_CHAMPION_WEIGHTS, GRID_CELLS, OBS_DIM};
use std::env;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::time::Instant;

/// Exact C-ABI mirror of `kn_map_t` in `c/kn_map_los.h` (including `nav`).
/// Note: `kr_rl_env::ffi::KnMap` currently omits `nav`, shifting all later
/// `KnRlEnv` fields by 8 bytes. We use this local mirror so `krbot_vs_kn_bench`
/// reads `self_actor`, `stuck_s`, and `last_features` at exact C offsets
/// without modifying `lib.rs`.
#[repr(C)]
#[derive(Clone, Copy)]
struct BenchKnMap {
    boxes: *mut c_void,
    count: c_int,
    bvh: *mut c_void,
    nav: *mut c_void,
    name: [c_char; 512],
}

/// Exact C-ABI mirror of `kn_rl_env_t` in `c/kn_rl_env.h` (5096 bytes on x86_64).
#[repr(C)]
struct BenchKnRlEnv {
    map_dir: [c_char; 512],
    map: BenchKnMap,
    col_grid: KnRlColGrid,
    map_loaded: c_int,
    loaded_map_index: c_int,
    map_center: [f64; 3],
    map_half_extents: [f64; 3],
    floor_y: f64,

    rng_state: u64,
    seed: u64,
    dt_s: f64,
    max_steps: u32,
    step_count: u32,
    done: c_int,

    mode_id: i32,
    mode_category: i32,
    team_score: i32,
    enemy_team_score: i32,

    self_actor: KnRlActor,
    enemies: [KnRlActor; 4],
    enemy_count: c_int,

    obj_pos: [f64; 3],
    obj_secondary_pos: [f64; 3],
    dom_zones: [[f64; 3]; 3],
    dom_owner: [i32; 3],
    dom_active_idx: i32,
    obj_radius: f64,
    obj_capture_s: f64,
    obj_capture_target_s: f64,
    prev_obj_dist: f64,
    obj_carrying_flag: i32,
    obj_tokens_held: i32,
    obj_contested: i32,
    obj_bomb_planted: i32,
    obj_mode_timer_s: f64,

    air_time: f64,
    ground_time: f64,
    prev_on_ground: c_int,
    bhop_chain: f32,
    strafe_phase: f64,
    stuck_s: f64,
    stuck_window_s: f64,
    stuck_anchor: [f64; 3],
    last_damaged_from: [f64; 3],
    has_damaged_from: c_int,
    damage_memory_s: f64,
    prev_goal_yaw: f64,
    speed_accum: f64,

    visited_grid: [u8; GRID_CELLS],
    navigable_grid: [u8; GRID_CELLS],
    navigable_cell_count: u32,
    prev_stuck_active: i32,
    prev_enemy_los: i32,
    time_since_contact_s: f64,
    prev_self_pos: [f64; 3],
    prev_move_dir: [f64; 2],
    aim_err_rad_accum: f64,
    prev_aim_err_rad: f64,

    reward_terms: RewardBreakdown,
    stats: EpisodeStats,
    last_features: KnBotFeatures,
    last_obs: [f32; OBS_DIM],
}

const DEFAULT_MAPS: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
const DEFAULT_SEEDS: [u64; 2] = [101, 202];
const DEFAULT_STEPS: u32 = 600;
const DEFAULT_MODE_ID: i32 = 2;

const BHOP_RL_WEIGHTS: &str = "/var/tmp/krunk-data/aim_training/champion_bhop_rl.krbot";
const BEATS_KN_WEIGHTS: &str = "/var/tmp/krunk-data/aim_training/champion_beats_kn.krbot";

// Physics constants matching c/kn_rl_env.c.
const PI: f64 = std::f64::consts::PI;
const KN_RL_AIM_YAW_RATE: f64 = 3.4;
const KN_RL_AIM_PITCH_RATE: f64 = 2.6;
const KN_RL_STUCK_TRIGGER_S: f64 = 0.45;
const FLICK_YAW_THRESHOLD: f64 = 0.75;
const FLICK_YAW_MULT: f64 = 1.45;

#[derive(Clone, Copy)]
enum Controller<'a> {
    KrunkNativeRef,
    KrbotModel(&'a str),
}

struct BenchConfig {
    maps: Vec<i32>,
    seeds: Vec<u64>,
    steps: u32,
    mode_id: i32,
    map_dir: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct BenchResult {
    label: String,
    episodes: usize,
    total_steps: u64,
    cov_pct: f64,
    stuck_pct: f64,
    ended_stuck_pct: f64,
    wall_grind_pct: f64,
    mean_speed: f64,
    top_speed: f64,
    max_bhop_chain: f64,
    kills: u32,
    deaths: u32,
    kd: f64,
    shots_fired: u32,
    shots_hit: u32,
    aim_lock_pct: f64,
    hit_rate_pct: f64,
    mean_reward: f64,
    elapsed_ms: u128,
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
fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    x.clamp(lo, hi)
}

#[inline]
fn safe_atanh(x: f64) -> f32 {
    clamp_f64(x, -0.985, 0.985).atanh() as f32
}

/// Faithful KrunkNative-style reference controller operating strictly on
/// perceived state (`env.last_features` + `env.self_actor`), mirroring:
///   - `bot_move.c`: first-frame grounded slidehop, crouch slide-boost when
///     landing run is clear, ceiling/wall arc clearance gating, air-strafe
///     with lateral ray safety checks.
///   - `bot_policy.c`: smooth goal pursuit with multi-ray wall avoidance,
///     stuck recovery, velocity-lead aim with smooth turn saturation, ADS
///     sensitivity scaling, and angular LOF fire gate.
fn krunknative_ref_action(env: &BenchKnRlEnv) -> [f32; ACT_DIM] {
    let f = &env.last_features;
    let s = &env.self_actor;
    let dt = if env.dt_s > 1e-6 { env.dt_s } else { 0.05 };
    let hspd = (s.vx * s.vx + s.vz * s.vz).sqrt();

    // Ray indices in kn_rl_env.c:
    // 0: fwd, 1: fwd-right, 2: right, 3: back-right,
    // 4: back, 5: back-left, 6: left, 7: fwd-left.
    let fwd_ray = f.rays_8[0] as f64;
    let right_front = f.rays_8[1] as f64;
    let right_ray = f.rays_8[2] as f64;
    let left_ray = f.rays_8[6] as f64;
    let left_front = f.rays_8[7] as f64;
    let arc_clear = f.arc_clearance as f64;

    let mut desired_yaw_err = f.goal_yaw_err as f64;
    let mut desired_pitch_err = -(s.pitch);
    let mut move_z = 1.0_f64;
    let mut move_x = 0.0_f64;
    let mut strafe_cmd = 0.0_f64;
    let mut fire = false;
    let mut ads = false;
    let mut reload = false;
    let mut melee = false;

    let has_visible_enemy = f.has_enemy != 0 && f.enemy_los != 0;
    let in_retreat = f.hp_ratio < 0.25 && env.damage_memory_s > 0.0 && env.has_damaged_from != 0;

    if in_retreat {
        // Disengage away from recent damage source while keeping speed up.
        desired_yaw_err = wrap_pi(f.threat_yaw_err as f64 + PI);
        move_z = 1.0;
        move_x = if env.strafe_phase.sin() >= 0.0 {
            0.55
        } else {
            -0.55
        };
        if f.ammo_ratio < 0.75 && f.reload_active == 0 {
            reload = true;
        }
    } else if has_visible_enemy {
        // Velocity-lead tracking (matching bot_policy.c perceived threat lead).
        let dist = (f.enemy_dist as f64).max(1.0);
        let lead_t = clamp_f64(dist / 650.0, 0.0, 0.18);
        let lead_dx = f.enemy_rel_pos[0] as f64 + f.enemy_rel_vel[0] as f64 * lead_t;
        let lead_dz = f.enemy_rel_pos[2] as f64 + f.enemy_rel_vel[2] as f64 * lead_t;
        let lead_yaw = (-lead_dx).atan2(-lead_dz);

        // Compensate for enemy vertical offset using perceived pitch error.
        desired_yaw_err = wrap_pi(lead_yaw - s.yaw);
        desired_pitch_err = f.enemy_pitch_err as f64;
        ads = dist > 14.0;

        // Angular line-of-fire gate (0.03 rad + target body radius).
        let lof_gate = 0.03 + (4.0_f64).atan2(dist);
        if desired_yaw_err.abs() <= lof_gate && desired_pitch_err.abs() <= lof_gate * 1.35 {
            fire = true;
        }
        if dist <= 13.5 {
            melee = true;
        }

        // Combat strafe + forward pressure while respecting side clearance.
        let phase_sign = if env.strafe_phase.sin() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let desired_strafe = if phase_sign > 0.0 && right_ray < 0.22 {
            -1.0
        } else if phase_sign < 0.0 && left_ray < 0.22 {
            1.0
        } else {
            phase_sign
        };
        move_x = 0.85 * desired_strafe;
        strafe_cmd = 0.90 * desired_strafe;
        move_z = if dist > 30.0 {
            0.95
        } else if dist < 14.0 {
            -0.25
        } else {
            0.40
        };
        if fwd_ray < 0.22 {
            move_z = -0.30;
        }
    } else if env.has_damaged_from != 0 && env.damage_memory_s > 0.0 {
        // React to incoming damage outside current LOS.
        desired_yaw_err = f.threat_yaw_err as f64;
        move_z = 0.85;
        move_x = if env.strafe_phase.sin() >= 0.0 {
            0.65
        } else {
            -0.65
        };
    } else {
        // Smooth objective navigation with proactive multi-ray steering.
        let right_open = right_front + right_ray;
        let left_open = left_front + left_ray;

        // In kn_rl_env.c, +yaw turns left and -yaw turns right.
        if fwd_ray < 0.36 || arc_clear < 0.28 || f.stuck_ratio > 0.25 {
            let turn_mag = if f.stuck_ratio > 0.50 { 1.85 } else { 1.25 };
            desired_yaw_err = if right_open >= left_open {
                -turn_mag
            } else {
                turn_mag
            };
            move_x = if right_open >= left_open { 0.85 } else { -0.85 };
            strafe_cmd = move_x;
            move_z = if fwd_ray < 0.16 { -0.15 } else { 0.65 };
        } else {
            // Subtle steering bias away from closer side wall.
            let steer_bias = clamp_f64((left_front - right_front) * 0.75, -0.45, 0.45);
            desired_yaw_err = wrap_pi(desired_yaw_err + steer_bias);
            // Smooth air-strafe oscillation when airborne and laterally clear.
            if s.on_ground == 0 {
                let s_dir = if env.strafe_phase.sin() >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                if (s_dir > 0.0 && right_ray > 0.28) || (s_dir < 0.0 && left_ray > 0.28) {
                    strafe_cmd = 0.80 * s_dir;
                    move_x = 0.35 * s_dir;
                }
            }
        }
        if f.ammo_ratio < 0.35 && f.reload_active == 0 {
            reload = true;
        }
    }

    // Solve yaw/pitch action taking into account kn_rl_env.c's exact
    // FLICK_YAW_MULT and ADS sensitivity scaling so turn tracking is exact.
    let ads_sens = if ads && s.reload_timer_s <= 0.0 {
        0.78
    } else {
        1.0
    };
    let max_base_yaw = KN_RL_AIM_YAW_RATE * ads_sens * dt;
    let mut yaw_norm = desired_yaw_err / max_base_yaw;
    if yaw_norm.abs() > FLICK_YAW_THRESHOLD {
        yaw_norm = desired_yaw_err / (max_base_yaw * FLICK_YAW_MULT);
    }
    yaw_norm = clamp_f64(yaw_norm, -0.98, 0.98);
    let pitch_norm = clamp_f64(
        desired_pitch_err / (KN_RL_AIM_PITCH_RATE * ads_sens * dt),
        -0.98,
        0.98,
    );

    // bot_move.c-style slidehop:
    // - hop on grounded frames when run/arc is clear and moving forward
    // - crouch-slide on ground when can_slide is ready and not jumping this tick
    let path_clear_for_hop = fwd_ray > 0.30 && arc_clear > 0.26;
    let path_clear_for_slide = fwd_ray > 0.38 && arc_clear > 0.34;
    let want_hop = s.on_ground != 0 && move_z > 0.35 && path_clear_for_hop && hspd > 20.0;
    let want_slide =
        s.on_ground != 0 && !want_hop && s.can_slide != 0 && hspd > 26.0 && path_clear_for_slide;
    // Slight jump initiation when stuck or navigating to kick off a slidehop chain.
    let kickoff_hop = s.on_ground != 0
        && !has_visible_enemy
        && move_z > 0.50
        && path_clear_for_hop
        && env.ground_time > 0.10
        && hspd > 15.0;
    let jump = want_hop || kickoff_hop;
    let crouch = want_slide && !jump;

    let mut out = [0.0f32; ACT_DIM];
    out[0] = safe_atanh(move_z);
    out[1] = safe_atanh(move_x);
    out[2] = if jump { 3.5 } else { -3.5 };
    out[3] = if crouch { 3.5 } else { -3.5 };
    out[4] = if fire { 4.5 } else { -4.5 };
    out[5] = safe_atanh(yaw_norm);
    out[6] = safe_atanh(pitch_norm);
    out[7] = if reload { 3.5 } else { -3.5 };
    out[8] = safe_atanh(strafe_cmd);
    out[9] = if ads { 3.5 } else { -3.5 };
    out[10] = -3.5; // switch
    out[11] = if melee { 3.5 } else { -3.5 };
    out[12] = 2.0; // interact
    out[13] = 2.0; // ability
    out
}

fn evaluate_controller(
    label: &str,
    ctrl: Controller<'_>,
    cfg: &BenchConfig,
) -> Result<BenchResult, String> {
    let t0 = Instant::now();
    if let Controller::KrbotModel(path) = ctrl {
        ffi::load_policy_file(path).map_err(|rc| format!("failed to load {path} (rc={rc})"))?;
    }

    let mut env: Box<BenchKnRlEnv> = unsafe { Box::new(std::mem::zeroed()) };
    let env_ptr = (&mut *env) as *mut BenchKnRlEnv as *mut ffi::KnRlEnv;
    let c_dir = match &cfg.map_dir {
        Some(d) => Some(CString::new(d.as_str()).map_err(|_| "invalid --map-dir".to_string())?),
        None => None,
    };
    let dir_ptr: *const c_char = c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
    let rc = unsafe { ffi::kn_rl_env_init(env_ptr, dir_ptr) };
    if rc != 0 {
        return Err(format!("kn_rl_env_init failed (rc={rc})"));
    }

    let mut res = BenchResult {
        label: label.to_string(),
        ..BenchResult::default()
    };

    let mut cov_sum = 0.0_f64;
    let mut speed_sum = 0.0_f64;
    let mut bhop_sum = 0.0_f64;
    let mut reward_sum = 0.0_f64;
    let mut ended_stuck_cnt = 0_u64;
    let mut alive_ticks_total = 0_u64;
    let mut stuck_ticks_total = 0_u64;
    let mut wall_grind_ticks_total = 0_u64;
    let mut vis_ticks_total = 0_u64;
    let mut lock_ticks_total = 0_u64;

    let mut obs = [0.0f32; OBS_DIM];
    let mut next_obs = [0.0f32; OBS_DIM];

    for &map_idx in &cfg.maps {
        for &seed in &cfg.seeds {
            unsafe {
                let rc = ffi::kn_rl_env_reset_mode(
                    env_ptr,
                    seed,
                    map_idx as c_int,
                    cfg.mode_id as c_int,
                    obs.as_mut_ptr(),
                );
                if rc != 0 {
                    ffi::kn_rl_env_destroy(env_ptr);
                    return Err(format!(
                        "kn_rl_env_reset_mode failed (map={map_idx}, seed={seed}, rc={rc})"
                    ));
                }
            }

            for _step in 0..cfg.steps {
                let alive_before = env.self_actor.alive != 0;
                let fwd_ray_before = env.last_features.rays_8[0] as f64;
                let prev_x = env.self_actor.x;
                let prev_z = env.self_actor.z;

                let act = match ctrl {
                    Controller::KrunkNativeRef => krunknative_ref_action(&env),
                    Controller::KrbotModel(_) => ffi::infer_policy_action(&obs)
                        .map_err(|rc| format!("kn_rl_policy_infer_action failed (rc={rc})"))?,
                };

                let mut reward = 0.0f32;
                let mut done: c_int = 0;
                let rc = unsafe {
                    ffi::kn_rl_env_step(
                        env_ptr,
                        act.as_ptr(),
                        next_obs.as_mut_ptr(),
                        &mut reward,
                        &mut done,
                    )
                };
                if rc != 0 {
                    unsafe {
                        ffi::kn_rl_env_destroy(env_ptr);
                    }
                    return Err(format!("kn_rl_env_step failed (rc={rc})"));
                }

                if alive_before && env.self_actor.alive != 0 {
                    alive_ticks_total += 1;
                    if env.stuck_s >= KN_RL_STUCK_TRIGGER_S {
                        stuck_ticks_total += 1;
                    }
                    let move_fwd = (act[0] as f64).tanh();
                    let dx = env.self_actor.x - prev_x;
                    let dz = env.self_actor.z - prev_z;
                    let moved = (dx * dx + dz * dz).sqrt();
                    if move_fwd > 0.25 && fwd_ray_before < 0.18 && moved < 0.65 {
                        wall_grind_ticks_total += 1;
                    }
                }

                obs = next_obs;
                res.total_steps += 1;
                if done != 0 {
                    break;
                }
            }

            let mut stats = EpisodeStats::default();
            let mut rt = RewardBreakdown::default();
            unsafe {
                ffi::kn_rl_env_get_stats(env_ptr, &mut stats);
                ffi::kn_rl_env_get_reward_terms(env_ptr, &mut rt);
            }

            res.episodes += 1;
            cov_sum += stats.map_coverage_pct;
            speed_sum += stats.mean_speed;
            if stats.top_speed > res.top_speed {
                res.top_speed = stats.top_speed;
            }
            bhop_sum += stats.max_bhop_chain;
            reward_sum += rt.total;
            if stats.ended_stuck != 0 {
                ended_stuck_cnt += 1;
            }
            res.kills += stats.kills;
            res.deaths += stats.deaths;
            res.shots_fired += stats.shots_fired;
            res.shots_hit += stats.shots_hit;
            vis_ticks_total += stats.visible_enemy_ticks as u64;
            lock_ticks_total += stats.aim_lock_ticks as u64;
        }
    }

    unsafe {
        ffi::kn_rl_env_destroy(env_ptr);
    }

    let n = res.episodes.max(1) as f64;
    res.cov_pct = cov_sum / n;
    res.stuck_pct = if alive_ticks_total > 0 {
        100.0 * (stuck_ticks_total as f64) / (alive_ticks_total as f64)
    } else {
        0.0
    };
    res.ended_stuck_pct = 100.0 * (ended_stuck_cnt as f64) / n;
    res.wall_grind_pct = if alive_ticks_total > 0 {
        100.0 * (wall_grind_ticks_total as f64) / (alive_ticks_total as f64)
    } else {
        0.0
    };
    res.mean_speed = speed_sum / n;
    res.max_bhop_chain = bhop_sum / n;
    res.kd = (res.kills as f64) / (res.deaths.max(1) as f64);
    res.aim_lock_pct = if vis_ticks_total > 0 {
        100.0 * (lock_ticks_total as f64) / (vis_ticks_total as f64)
    } else {
        0.0
    };
    res.hit_rate_pct = if res.shots_fired > 0 {
        100.0 * (res.shots_hit as f64) / (res.shots_fired as f64)
    } else {
        0.0
    };
    res.mean_reward = reward_sum / n;
    res.elapsed_ms = t0.elapsed().as_millis();
    Ok(res)
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_i32_csv(csv: &str) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for tok in csv.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: i32 = t.parse().map_err(|_| format!("invalid integer '{t}'"))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err("empty list".to_string());
    }
    Ok(out)
}

fn parse_u64_csv(csv: &str) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for tok in csv.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: u64 = t.parse().map_err(|_| format!("invalid seed '{t}'"))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err("empty seed list".to_string());
    }
    Ok(out)
}

fn parse_config(args: &[String]) -> Result<BenchConfig, String> {
    let maps = match arg_val(args, "--maps") {
        Some(csv) => parse_i32_csv(&csv)?,
        None => DEFAULT_MAPS.to_vec(),
    };
    let seeds = match arg_val(args, "--seeds") {
        Some(csv) => parse_u64_csv(&csv)?,
        None => DEFAULT_SEEDS.to_vec(),
    };
    let steps = arg_val(args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_STEPS)
        .max(50);
    let mode_id = arg_val(args, "--mode")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MODE_ID);
    let map_dir = arg_val(args, "--map-dir");
    Ok(BenchConfig {
        maps,
        seeds,
        steps,
        mode_id,
        map_dir,
    })
}

fn print_table(results: &[BenchResult]) {
    println!();
    println!(
        "{:<24} {:>7} {:>7} {:>7} {:>8} {:>8} {:>8} {:>6} {:>6} {:>6} {:>8} {:>8} {:>10}",
        "Controller",
        "cov%",
        "stuck%",
        "wgrind%",
        "m_spd",
        "t_spd",
        "bhop",
        "kills",
        "deaths",
        "K/D",
        "lock%",
        "hit%",
        "reward"
    );
    println!("{}", "-".repeat(128));
    for r in results {
        println!(
            "{:<24} {:>6.1}% {:>6.2}% {:>6.2}% {:>8.2} {:>8.2} {:>8.2} {:>6} {:>6} {:>6.2} {:>7.1}% {:>7.1}% {:>10.2}",
            r.label,
            r.cov_pct,
            r.stuck_pct,
            r.wall_grind_pct,
            r.mean_speed,
            r.top_speed,
            r.max_bhop_chain,
            r.kills,
            r.deaths,
            r.kd,
            r.aim_lock_pct,
            r.hit_rate_pct,
            r.mean_reward
        );
    }
    println!("{}", "-".repeat(128));
    for r in results {
        println!(
            "  {:<22} episodes={} steps={} ended_stuck={:.1}% shots={}/{} time={}ms",
            r.label,
            r.episodes,
            r.total_steps,
            r.ended_stuck_pct,
            r.shots_hit,
            r.shots_fired,
            r.elapsed_ms
        );
    }
}

fn main() {
    debug_assert_eq!(std::mem::size_of::<BenchKnRlEnv>(), 5096);
    assert_eq!(
        std::mem::size_of::<BenchKnRlEnv>(),
        5096,
        "BenchKnRlEnv size mismatch with C kn_rl_env_t"
    );
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("krbot_vs_kn_bench: head-to-head benchmark inside kn_rl_env");
        println!("  --maps <csv>      Official map indices (default 0,1,2,3,4,5,6,7)");
        println!("  --seeds <csv>     Episode seeds (default 101,202)");
        println!("  --steps <N>       Steps per episode (default 600)");
        println!("  --mode <id>       Krunker mode_id 0..37 (default 2 = Hardpoint)");
        println!("  --map-dir <path>  Optional map geometry dir (default KN_MAP_DIR)");
        return;
    }

    let cfg = match parse_config(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    println!(
        "krbot_vs_kn_bench: maps={:?} seeds={:?} steps={} mode={}",
        cfg.maps, cfg.seeds, cfg.steps, cfg.mode_id
    );

    let mut contenders: Vec<(String, Controller<'_>)> =
        vec![("krunknative-ref".to_string(), Controller::KrunkNativeRef)];

    if Path::new(DEFAULT_CHAMPION_WEIGHTS).exists() {
        contenders.push((
            "champion.krbot".to_string(),
            Controller::KrbotModel(DEFAULT_CHAMPION_WEIGHTS),
        ));
    } else {
        println!("skip missing: {DEFAULT_CHAMPION_WEIGHTS}");
    }

    if Path::new(BHOP_RL_WEIGHTS).exists() {
        contenders.push((
            "champion_bhop_rl.krbot".to_string(),
            Controller::KrbotModel(BHOP_RL_WEIGHTS),
        ));
    } else {
        println!("skip missing: {BHOP_RL_WEIGHTS}");
    }

    if Path::new(BEATS_KN_WEIGHTS).exists() {
        contenders.push((
            "champion_beats_kn.krbot".to_string(),
            Controller::KrbotModel(BEATS_KN_WEIGHTS),
        ));
    }

    let mut results = Vec::with_capacity(contenders.len());
    for (label, ctrl) in contenders {
        match evaluate_controller(&label, ctrl, &cfg) {
            Ok(r) => results.push(r),
            Err(e) => {
                eprintln!("error evaluating {label}: {e}");
                std::process::exit(1);
            }
        }
    }

    print_table(&results);
}
