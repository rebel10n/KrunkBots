//! Pure Rust 8-drill aim composite evaluator matching `docs/aim_curriculum.md`
//! and `docs/aim_benchmark.md` (30 Hz, KrunkRust PlayerSim hitbox geometry).
//!
//! Composite score is the unweighted mean across the 7 hit-accuracy drill
//! metrics:
//!   d1_acquire_rest.acc_200ms
//!   d2_flick_static.hit_acc
//!   d3_track_strafe.track_hit_acc
//!   d4_reaction_pop.hit_acc
//!   d6_spray_burst.spray_acc
//!   d7_miss_recovery.recovery_hit_acc
//!   d8_target_transfer.acc_500ms
//! Reference benchmarks (`docs/aim_benchmark.md`, 200 eps/drill):
//!   c11_normal = 84.82%, c11_max = 100.00%, oracle_aimbot = 100.00%, random_aimer = 0.98%.

use crate::{ffi, OBS_DIM};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const AIM_TICK_RATE_HZ: f64 = 30.0;
pub const AIM_DT_S: f64 = 1.0 / AIM_TICK_RATE_HZ;
pub const AIM_DT_MS: f64 = 1000.0 / AIM_TICK_RATE_HZ;
pub const AIM_PLAYER_RADIUS: f64 = 2.45;
pub const AIM_PLAYER_HEIGHT: f64 = 11.0;
pub const AIM_PLAYER_EYE_HEIGHT: f64 = 9.5;
pub const AIM_WEAPON_COOLDOWN_S: f64 = 0.11;
pub const AIM_BASE_SEED: u64 = 20261224;
pub const AIM_DEFAULT_EPISODES: usize = 200;

/// Deterministic xorshift64* PRNG (plain Rust, zero external crates).
#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            0x9E3779B97F4A7C15
        } else {
            seed ^ 0xBF58476D1CE4E5B9
        };
        Self { state: s }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    fn sign(&mut self) -> f64 {
        if self.f64() < 0.5 {
            -1.0
        } else {
            1.0
        }
    }
}

#[inline]
fn wrap_pi(mut d: f64) -> f64 {
    while d > PI {
        d -= TAU;
    }
    while d < -PI {
        d += TAU;
    }
    d
}

#[inline]
fn approach_angle(current: f64, target: f64, max_step: f64) -> f64 {
    let delta = wrap_pi(target - current);
    if delta.abs() <= max_step {
        current + delta
    } else if delta > 0.0 {
        current + max_step
    } else {
        current - max_step
    }
}

#[inline]
fn angular_error_deg(yaw_a: f64, pitch_a: f64, yaw_b: f64, pitch_b: f64) -> f64 {
    let ax = -yaw_a.sin() * pitch_a.cos();
    let ay = pitch_a.sin();
    let az = -yaw_a.cos() * pitch_a.cos();
    let bx = -yaw_b.sin() * pitch_b.cos();
    let by = pitch_b.sin();
    let bz = -yaw_b.cos() * pitch_b.cos();
    let dot = (ax * bx + ay * by + az * bz).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

#[inline]
fn pos_from_angles(yaw: f64, dist: f64, y: f64) -> (f64, f64, f64) {
    (-yaw.sin() * dist, y, -yaw.cos() * dist)
}

#[inline]
fn safe_tanh(x: f32) -> f64 {
    if !x.is_finite() {
        0.0
    } else {
        (x.clamp(-10.0, 10.0).tanh()) as f64
    }
}

#[inline]
fn safe_sigmoid(x: f32) -> f64 {
    if !x.is_finite() {
        0.0
    } else {
        1.0 / (1.0 + (-(x.clamp(-12.0, 12.0) as f64)).exp())
    }
}

#[derive(Clone, Copy)]
struct TargetState {
    target_id: i32,
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
}

impl TargetState {
    fn aim_angles(&self) -> (f64, f64, f64) {
        let target_y = self.y + AIM_PLAYER_HEIGHT * 0.65;
        let dx = self.x;
        let dy = target_y - AIM_PLAYER_EYE_HEIGHT;
        let dz = self.z;
        let horiz = dx.hypot(dz).max(1e-6);
        let yaw = (-dx).atan2(-dz);
        let pitch = dy.atan2(horiz).clamp(-1.4, 1.4);
        (yaw, pitch, horiz)
    }

    fn check_hit(&self, shot_yaw: f64, shot_pitch: f64) -> bool {
        let (t_yaw, _, horiz) = self.aim_angles();
        let half_yaw = AIM_PLAYER_RADIUS.atan2(horiz);
        let yaw_err = wrap_pi(shot_yaw - t_yaw).abs();
        if yaw_err > half_yaw {
            return false;
        }
        let pitch_min = (self.y - AIM_PLAYER_EYE_HEIGHT).atan2(horiz);
        let pitch_max = (self.y + AIM_PLAYER_HEIGHT - AIM_PLAYER_EYE_HEIGHT).atan2(horiz);
        shot_pitch >= pitch_min && shot_pitch <= pitch_max
    }
}

#[derive(Clone, Copy)]
struct AimInput {
    dt_s: f64,
    has_los: bool,
    target_yaw: f64,
    target_pitch: f64,
    target_dist: f64,
    target_x: f64,
    target_y: f64,
    target_z: f64,
    target_vx: f64,
    target_id: i32,
    recoil_anim_y: f64,
    weapon_fire_cooldown_s: f64,
}

#[derive(Clone, Copy)]
struct AimOutput {
    yaw: f64,
    pitch: f64,
    fire: bool,
}

trait AimController {
    fn reset(&mut self, initial_yaw: f64, initial_pitch: f64);
    fn yaw(&self) -> f64;
    fn add_yaw_kick(&mut self, kick_rad: f64);
    fn step(&mut self, inp: AimInput) -> AimOutput;
}

/// Oracle upper-bound sanity controller (must score >= 90%).
struct OracleAimbotController {
    yaw: f64,
    pitch: f64,
    fire_cooldown_s: f64,
}

impl OracleAimbotController {
    fn new() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            fire_cooldown_s: 0.0,
        }
    }
}

impl AimController for OracleAimbotController {
    fn reset(&mut self, initial_yaw: f64, initial_pitch: f64) {
        self.yaw = initial_yaw;
        self.pitch = initial_pitch;
        self.fire_cooldown_s = 0.0;
    }

    fn yaw(&self) -> f64 {
        self.yaw
    }

    fn add_yaw_kick(&mut self, kick_rad: f64) {
        self.yaw = wrap_pi(self.yaw + kick_rad);
    }

    fn step(&mut self, inp: AimInput) -> AimOutput {
        self.fire_cooldown_s = (self.fire_cooldown_s - inp.dt_s).max(0.0);
        if !inp.has_los {
            return AimOutput {
                yaw: self.yaw,
                pitch: self.pitch,
                fire: false,
            };
        }
        self.yaw = inp.target_yaw;
        self.pitch = (inp.target_pitch - inp.recoil_anim_y).clamp(-FRAC_PI_2, FRAC_PI_2);
        let fire = self.fire_cooldown_s <= 0.0;
        if fire {
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s;
        }
        AimOutput {
            yaw: self.yaw,
            pitch: self.pitch,
            fire,
        }
    }
}

/// Random lower-bound sanity controller (must score <= 10%).
struct RandomAimerController {
    rng: Rng,
    yaw: f64,
    pitch: f64,
    fire_cooldown_s: f64,
}

impl RandomAimerController {
    fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            yaw: 0.0,
            pitch: 0.0,
            fire_cooldown_s: 0.0,
        }
    }
}

impl AimController for RandomAimerController {
    fn reset(&mut self, initial_yaw: f64, initial_pitch: f64) {
        self.yaw = initial_yaw;
        self.pitch = initial_pitch;
        self.fire_cooldown_s = 0.0;
    }

    fn yaw(&self) -> f64 {
        self.yaw
    }

    fn add_yaw_kick(&mut self, kick_rad: f64) {
        self.yaw = wrap_pi(self.yaw + kick_rad);
    }

    fn step(&mut self, inp: AimInput) -> AimOutput {
        self.fire_cooldown_s = (self.fire_cooldown_s - inp.dt_s).max(0.0);
        self.yaw = self.rng.uniform(-PI, PI);
        self.pitch = self.rng.uniform(-0.8, 0.8);
        let fire = self.fire_cooldown_s <= 0.0 && self.rng.f64() < 0.5;
        if fire {
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s;
        }
        AimOutput {
            yaw: self.yaw,
            pitch: self.pitch,
            fire,
        }
    }
}

/// Faithful port of KrunkNative C11 live bot aim controller (`bot_sense.c` + `bots.c`).
/// Presets match `_C11_ANCHORS` in `docs/aim_benchmark.md` (`c11_normal` = 84.82%, `c11_max` = 100.00%).
struct C11LiveBotController {
    rng: Rng,
    yaw: f64,
    pitch: f64,
    fire_cooldown_s: f64,
    reaction_ms: f64,
    aim_error: f64,
    aim_error_locked: f64,
    aim_decay: f64,
    aim_interval_ms: f64,
    lead: f64,
    track_rate_rad_ms: f64,
    burst_shots_cap: i32,
    burst_rest_ms: f64,
    recoil_pull: f64,
    recoil_settle: f64,
    yaw_tolerance: f64,

    time_ms: f64,
    aim_uid: i32,
    lock_ms: f64,
    unseen_ms: f64,
    reaction_left_ms: f64,
    engaged_at_ms: f64,
    has_engaged: bool,
    aim_valid: bool,
    prev_aim_yaw: f64,
    err_yaw: f64,
    err_pitch: f64,
    err_goal_yaw: f64,
    err_goal_pitch: f64,
    err_timer_ms: f64,
    burst_count: i32,
    burst_rest_ms_left: f64,
}

#[derive(Clone, Copy)]
pub enum C11Preset {
    Normal,
    Max,
}

impl C11LiveBotController {
    fn new(preset: C11Preset, seed: u64) -> Self {
        let (
            accuracy,
            reaction_ms,
            aim_error_raw,
            aim_error_locked_raw,
            aim_decay,
            aim_interval_ms,
            lead,
            track_rate_rad_ms,
            burst_shots_cap,
            burst_rest_ms,
            recoil_pull,
            recoil_settle,
            yaw_tolerance,
        ): (f64, f64, f64, f64, f64, f64, f64, f64, i32, f64, f64, f64, f64) = match preset {
            C11Preset::Normal => (
                50.0, 550.0, 0.10, 0.040, 3.0, 600.0, 0.60, 0.016, 5, 250.0, 0.60, 0.045, 0.45,
            ),
            C11Preset::Max => (
                100.0, 50.0, 0.016, 0.004, 6.0, 400.0, 1.00, 0.035, 0, 0.0, 1.00, 0.020, 0.08,
            ),
        };
        let acc_norm = accuracy.clamp(0.0, 100.0) / 100.0;
        let mlt = 2.0 - acc_norm * 1.5;
        Self {
            rng: Rng::new(seed),
            yaw: 0.0,
            pitch: 0.0,
            fire_cooldown_s: 0.0,
            reaction_ms,
            aim_error: aim_error_raw * mlt,
            aim_error_locked: aim_error_locked_raw * mlt,
            aim_decay,
            aim_interval_ms,
            lead,
            track_rate_rad_ms,
            burst_shots_cap,
            burst_rest_ms,
            recoil_pull,
            recoil_settle,
            yaw_tolerance,
            time_ms: 0.0,
            aim_uid: -1,
            lock_ms: 0.0,
            unseen_ms: 0.0,
            reaction_left_ms: 0.0,
            engaged_at_ms: -1e9,
            has_engaged: false,
            aim_valid: false,
            prev_aim_yaw: 0.0,
            err_yaw: 0.0,
            err_pitch: 0.0,
            err_goal_yaw: 0.0,
            err_goal_pitch: 0.0,
            err_timer_ms: 0.0,
            burst_count: 0,
            burst_rest_ms_left: 0.0,
        }
    }

    fn profile_aim_error(&self) -> f64 {
        let t = self.lock_ms.max(0.0) / 1000.0;
        (self.aim_error - self.aim_error_locked) * (-self.aim_decay * t).exp()
            + self.aim_error_locked
    }

    fn engage(&mut self, uid: i32) {
        if self.aim_uid != uid {
            self.aim_uid = uid;
            self.lock_ms = 0.0;
            self.unseen_ms = 0.0;
            self.aim_valid = false;
            let a = self.rng.uniform(-PI, PI);
            let r = self.rng.uniform(0.4, 1.0) * self.aim_error;
            self.err_yaw = a.cos() * r;
            self.err_goal_yaw = self.err_yaw;
            self.err_pitch = a.sin() * r * 0.6;
            self.err_goal_pitch = self.err_pitch;
            self.err_timer_ms = 0.0;
        }
        let hot = self.has_engaged && (self.time_ms - self.engaged_at_ms) < 2500.0;
        self.reaction_left_ms = self.reaction_ms * if hot { 0.35 } else { 1.0 };
        self.engaged_at_ms = self.time_ms;
        self.has_engaged = true;
        self.burst_count = 0;
        self.burst_rest_ms_left = 0.0;
    }
}

impl AimController for C11LiveBotController {
    fn reset(&mut self, initial_yaw: f64, initial_pitch: f64) {
        self.yaw = initial_yaw;
        self.pitch = initial_pitch;
        self.fire_cooldown_s = 0.0;
        self.time_ms = 0.0;
        self.aim_uid = -1;
        self.lock_ms = 0.0;
        self.unseen_ms = 0.0;
        self.reaction_left_ms = 0.0;
        self.engaged_at_ms = -1e9;
        self.has_engaged = false;
        self.aim_valid = false;
        self.prev_aim_yaw = 0.0;
        self.err_yaw = 0.0;
        self.err_pitch = 0.0;
        self.err_goal_yaw = 0.0;
        self.err_goal_pitch = 0.0;
        self.err_timer_ms = 0.0;
        self.burst_count = 0;
        self.burst_rest_ms_left = 0.0;
    }

    fn yaw(&self) -> f64 {
        self.yaw
    }

    fn add_yaw_kick(&mut self, kick_rad: f64) {
        self.yaw = wrap_pi(self.yaw + kick_rad);
    }

    fn step(&mut self, inp: AimInput) -> AimOutput {
        let dt_ms = inp.dt_s * 1000.0;
        self.time_ms += dt_ms;
        self.fire_cooldown_s = (self.fire_cooldown_s - inp.dt_s).max(0.0);
        self.reaction_left_ms = (self.reaction_left_ms - dt_ms).max(0.0);
        self.burst_rest_ms_left = (self.burst_rest_ms_left - dt_ms).max(0.0);

        if !inp.has_los {
            self.unseen_ms += dt_ms;
            if self.unseen_ms > 300.0 {
                self.lock_ms = 0.0;
            }
            self.burst_count = 0;
            return AimOutput {
                yaw: self.yaw,
                pitch: self.pitch,
                fire: false,
            };
        }

        if self.aim_uid != inp.target_id {
            self.engage(inp.target_id);
        }

        self.lock_ms += dt_ms;
        self.unseen_ms = 0.0;

        let angular = if self.aim_valid {
            wrap_pi(inp.target_yaw - self.prev_aim_yaw).abs() / dt_ms.max(1.0) * 1000.0
        } else {
            0.0
        };
        self.prev_aim_yaw = inp.target_yaw;
        self.aim_valid = true;

        self.err_timer_ms -= dt_ms;
        if self.err_timer_ms <= 0.0 {
            let fresh = if self.lock_ms < 500.0 { 0.5 } else { 1.0 };
            self.err_timer_ms = self.aim_interval_ms * fresh;
            let mut mag = self.profile_aim_error();
            mag *= 1.0 + angular.min(3.0) * 0.35 * (1.0 - self.lead);
            let a = self.rng.uniform(-PI, PI);
            let r = self.rng.uniform(0.4, 1.0) * mag;
            self.err_goal_yaw = a.cos() * r;
            self.err_goal_pitch = a.sin() * r * 0.6;
        }

        let ease = 1.0 - (-dt_ms / 120.0).exp();
        self.err_yaw += (self.err_goal_yaw - self.err_yaw) * ease;
        self.err_pitch += (self.err_goal_pitch - self.err_pitch) * ease;

        let want_yaw = inp.target_yaw + self.err_yaw;
        let want_pitch = (inp.target_pitch + self.err_pitch - inp.recoil_anim_y * self.recoil_pull)
            .clamp(-FRAC_PI_2, FRAC_PI_2);
        let slew_step = self.track_rate_rad_ms * dt_ms;
        self.yaw = approach_angle(self.yaw, want_yaw, slew_step);
        self.pitch = approach_angle(self.pitch, want_pitch, slew_step);

        let yaw_err = wrap_pi(want_yaw - self.yaw).abs();
        let aimed = yaw_err < self.yaw_tolerance;
        let climb_uncomp = inp.recoil_anim_y * (1.0 - self.recoil_pull);
        let recoil_ok = climb_uncomp <= self.recoil_settle;
        let burst_ok = self.burst_rest_ms_left <= 0.0;
        let fire = aimed
            && self.reaction_left_ms <= 0.0
            && recoil_ok
            && burst_ok
            && self.fire_cooldown_s <= 0.0;
        if fire {
            self.burst_count += 1;
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s;
            if self.burst_shots_cap > 0 && self.burst_count >= self.burst_shots_cap {
                self.burst_count = 0;
                self.burst_rest_ms_left = self.burst_rest_ms * self.rng.uniform(0.7, 1.3);
            }
        }
        AimOutput {
            yaw: self.yaw,
            pitch: self.pitch,
            fire,
        }
    }
}

/// Real KRBOT1 `champion.krbot` controller driven via canonical
/// `kn_policy_build_feature_vector` + `kr_bot_core_infer_raw`.
struct ChampionKrbotController {
    yaw: f64,
    pitch: f64,
    fire_cooldown_s: f64,
}

impl ChampionKrbotController {
    fn new() -> Self {
        Self {
            yaw: 0.0,
            pitch: 0.0,
            fire_cooldown_s: 0.0,
        }
    }
}

impl AimController for ChampionKrbotController {
    fn reset(&mut self, initial_yaw: f64, initial_pitch: f64) {
        self.yaw = initial_yaw;
        self.pitch = initial_pitch;
        self.fire_cooldown_s = 0.0;
    }

    fn yaw(&self) -> f64 {
        self.yaw
    }

    fn add_yaw_kick(&mut self, kick_rad: f64) {
        self.yaw = wrap_pi(self.yaw + kick_rad);
    }

    fn step(&mut self, inp: AimInput) -> AimOutput {
        self.fire_cooldown_s = (self.fire_cooldown_s - inp.dt_s).max(0.0);

        let mut f: ffi::KnBotFeatures = unsafe { std::mem::zeroed() };
        f.on_ground = 1;
        f.can_slide = 1;
        f.ammo_ratio = 1.0;
        f.hp_ratio = 1.0;
        f.yaw = self.yaw as f32;
        f.pitch = self.pitch as f32;
        f.weapon_class = 1.0;
        f.weapon_range = 700.0;
        f.rays_8 = [1.0; 8];
        f.arc_clearance = 1.0;
        if inp.has_los {
            f.has_enemy = 1;
            f.enemy_los = 1;
            f.enemy_rel_pos = [inp.target_x as f32, inp.target_y as f32, inp.target_z as f32];
            f.enemy_rel_vel = [inp.target_vx as f32, 0.0, 0.0];
            f.enemy_dist = inp.target_dist as f32;
            f.enemy_yaw_err = wrap_pi(inp.target_yaw - self.yaw) as f32;
            f.enemy_pitch_err =
                wrap_pi((inp.target_pitch - inp.recoil_anim_y) - self.pitch) as f32;
            f.enemy_hp_ratio = 1.0;
            f.behavior_code = 0.5;
        } else {
            f.enemy_dist = 100.0;
            f.enemy_hp_ratio = 1.0;
            f.behavior_code = 0.0;
        }

        let mut obs = [0.0f32; OBS_DIM];
        unsafe {
            ffi::kn_policy_build_feature_vector(&f, obs.as_mut_ptr());
        }
        let act = ffi::infer_policy_action(&obs).unwrap_or([0.0f32; crate::ACT_DIM]);

        let yaw_delta = safe_tanh(act[5]);
        let pitch_delta = safe_tanh(act[6]);
        let ads = safe_sigmoid(act[9]) > 0.5;
        let fire_cmd = safe_sigmoid(act[4]) > 0.5;

        let yaw_mult = if yaw_delta.abs() > 0.75 { 1.45 } else { 1.0 };
        let ads_sens = if ads { 0.78 } else { 1.0 };
        self.yaw = wrap_pi(self.yaw + yaw_delta * 3.4 * yaw_mult * ads_sens * inp.dt_s);
        self.pitch = (self.pitch + pitch_delta * 2.6 * ads_sens * inp.dt_s).clamp(-0.78, 0.78);

        let fire = fire_cmd && self.fire_cooldown_s <= 0.0;
        if fire {
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s;
        }
        AimOutput {
            yaw: self.yaw,
            pitch: self.pitch,
            fire,
        }
    }
}

fn run_d1_acquire_rest(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64, f64) {
    let sign = rng.sign();
    let t_yaw = sign * rng.uniform(15.0, 90.0).to_radians();
    let t_dist = rng.uniform(18.0, 60.0);
    let t_y = rng.uniform(-2.0, 4.0);
    let (tx, ty, tz) = pos_from_angles(t_yaw, t_dist, t_y);
    let tgt = TargetState {
        target_id: 1,
        x: tx,
        y: ty,
        z: tz,
        vx: 0.0,
    };
    ctrl.reset(0.0, 0.0);

    let duration_ms = 2000.0;
    let mut ttfa_ms: Option<f64> = None;
    let mut hits_200_sum = 0.0f64;
    let mut hits_200_cnt = 0u32;
    let mut total_shots = 0u32;
    let mut total_hits = 0u32;
    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: 0.0,
            target_id: 1,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        let on_tgt = tgt.check_hit(out.yaw, out.pitch);
        if ttfa_ms.is_none() && on_tgt {
            ttfa_ms = Some(t_ms);
        }
        if out.fire {
            total_shots += 1;
            let hit = if on_tgt { 1.0 } else { 0.0 };
            if on_tgt {
                total_hits += 1;
            }
            if let Some(t0) = ttfa_ms {
                let since = t_ms - t0;
                if (0.0..=200.0).contains(&since) {
                    hits_200_sum += hit;
                    hits_200_cnt += 1;
                }
            }
        }
        t_ms += AIM_DT_MS;
    }
    let acc_200ms = if hits_200_cnt > 0 {
        hits_200_sum / (hits_200_cnt as f64)
    } else {
        0.0
    };
    let hit_acc = if total_shots > 0 {
        (total_hits as f64) / (total_shots as f64)
    } else {
        0.0
    };
    (acc_200ms, hit_acc, ttfa_ms.unwrap_or(duration_ms))
}

fn run_d2_flick_static(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64) {
    const ANGLES: [f64; 4] = [30.0, 60.0, 90.0, 120.0];
    let angle_deg = ANGLES[(rng.next_u64() as usize) % ANGLES.len()];
    let sign = rng.sign();
    let t_yaw = sign * angle_deg.to_radians();
    let t_dist = rng.uniform(25.0, 45.0);
    let (tx, ty, tz) = pos_from_angles(t_yaw, t_dist, 0.0);
    let tgt = TargetState {
        target_id: 2,
        x: tx,
        y: ty,
        z: tz,
        vx: 0.0,
    };
    ctrl.reset(0.0, 0.0);

    let duration_ms = 2000.0;
    let mut first_shot_hit: Option<f64> = None;
    let mut total_shots = 0u32;
    let mut total_hits = 0u32;
    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: 0.0,
            target_id: 2,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        let on_tgt = tgt.check_hit(out.yaw, out.pitch);
        if out.fire {
            total_shots += 1;
            let hit = if on_tgt { 1.0 } else { 0.0 };
            if on_tgt {
                total_hits += 1;
            }
            if first_shot_hit.is_none() {
                first_shot_hit = Some(hit);
            }
        }
        t_ms += AIM_DT_MS;
    }
    let hit_acc = if total_shots > 0 {
        (total_hits as f64) / (total_shots as f64)
    } else {
        0.0
    };
    (hit_acc, first_shot_hit.unwrap_or(0.0))
}

fn run_d3_track_strafe(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64) {
    let dist = rng.uniform(22.0, 45.0);
    let speed = rng.uniform(16.0, 38.0);
    let freq = rng.uniform(0.55, 1.15);
    let phase = rng.uniform(0.0, TAU);
    let x0 = phase.sin() * 8.0;
    let mut tgt = TargetState {
        target_id: 3,
        x: x0,
        y: 0.0,
        z: -dist,
        vx: speed,
    };
    let (tyaw0, tpitch0, _) = tgt.aim_angles();
    ctrl.reset(tyaw0, tpitch0);

    let duration_ms = 3000.0;
    let mut err_sum = 0.0f64;
    let mut err_cnt = 0u32;
    let mut total_shots = 0u32;
    let mut total_hits = 0u32;
    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        let t_s = t_ms / 1000.0;
        tgt.vx = speed * (TAU * freq * t_s + phase).cos();
        tgt.x += tgt.vx * AIM_DT_S;
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: tgt.vx,
            target_id: 3,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        err_sum += angular_error_deg(out.yaw, out.pitch, tyaw, tpitch);
        err_cnt += 1;
        let on_tgt = tgt.check_hit(out.yaw, out.pitch);
        if out.fire {
            total_shots += 1;
            if on_tgt {
                total_hits += 1;
            }
        }
        t_ms += AIM_DT_MS;
    }
    let track_hit_acc = if total_shots > 0 {
        (total_hits as f64) / (total_shots as f64)
    } else {
        0.0
    };
    let mean_err = if err_cnt > 0 {
        err_sum / (err_cnt as f64)
    } else {
        0.0
    };
    (track_hit_acc, mean_err)
}

fn run_d4_reaction_pop(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64) {
    let pop_ms = rng.uniform(300.0, 1000.0);
    let sign = rng.sign();
    let t_yaw = sign * rng.uniform(20.0, 110.0).to_radians();
    let t_dist = rng.uniform(20.0, 50.0);
    let (tx, ty, tz) = pos_from_angles(t_yaw, t_dist, 0.0);
    let tgt = TargetState {
        target_id: 4,
        x: tx,
        y: ty,
        z: tz,
        vx: 0.0,
    };
    ctrl.reset(0.0, 0.0);

    let duration_ms = 2500.0;
    let mut reaction_ms: Option<f64> = None;
    let mut total_shots = 0u32;
    let mut total_hits = 0u32;
    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        let visible = t_ms >= pop_ms;
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: visible,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: 0.0,
            target_id: 4,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        if visible {
            let moved_deg = wrap_pi(out.yaw).abs().to_degrees();
            if reaction_ms.is_none() && moved_deg >= 1.5 {
                reaction_ms = Some(t_ms - pop_ms);
            }
            let on_tgt = tgt.check_hit(out.yaw, out.pitch);
            if out.fire {
                total_shots += 1;
                if on_tgt {
                    total_hits += 1;
                }
            }
        }
        t_ms += AIM_DT_MS;
    }
    let hit_acc = if total_shots > 0 {
        (total_hits as f64) / (total_shots as f64)
    } else {
        0.0
    };
    (hit_acc, reaction_ms.unwrap_or(duration_ms - pop_ms))
}

fn run_d5_speed_overshoot(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64) {
    const STEPS_DEG: [f64; 3] = [15.0, -45.0, 90.0];
    let t_dist = rng.uniform(25.0, 40.0);
    ctrl.reset(0.0, 0.0);
    let duration_ms = 2500.0;
    let step_ms = duration_ms / (STEPS_DEG.len() as f64);
    let mut overshoot_sum = 0.0f64;
    let mut settle_sum = 0.0f64;
    let mut step_cnt = 0u32;
    let mut prev_step_idx: i32 = -1;
    let mut step_start_yaw = 0.0;
    let mut step_max_over = 0.0f64;
    let mut step_settled_ms: Option<f64> = None;
    let mut step_t0 = 0.0;

    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        let idx = ((t_ms / step_ms).floor() as usize).min(STEPS_DEG.len() - 1);
        let t_yaw = STEPS_DEG[idx].to_radians();
        if (idx as i32) != prev_step_idx {
            if prev_step_idx >= 0 {
                overshoot_sum += step_max_over;
                settle_sum += step_settled_ms.unwrap_or(step_ms);
                step_cnt += 1;
            }
            prev_step_idx = idx as i32;
            step_start_yaw = ctrl.yaw();
            step_max_over = 0.0;
            step_settled_ms = None;
            step_t0 = t_ms;
        }
        let (tx, ty, tz) = pos_from_angles(t_yaw, t_dist, 0.0);
        let tgt = TargetState {
            target_id: 10 + idx as i32,
            x: tx,
            y: ty,
            z: tz,
            vx: 0.0,
        };
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: 0.0,
            target_id: tgt.target_id,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        let span = wrap_pi(tyaw - step_start_yaw).to_degrees();
        if span.abs() > 1.0 {
            let sign = if span > 0.0 { 1.0 } else { -1.0 };
            let prog = sign * wrap_pi(out.yaw - step_start_yaw).to_degrees();
            if prog > span.abs() {
                step_max_over = step_max_over.max((prog - span.abs()) / span.abs());
            }
        }
        let err = angular_error_deg(out.yaw, out.pitch, tyaw, tpitch);
        if step_settled_ms.is_none() && err <= 2.5 {
            step_settled_ms = Some(t_ms - step_t0);
        }
        t_ms += AIM_DT_MS;
    }
    overshoot_sum += step_max_over;
    settle_sum += step_settled_ms.unwrap_or(step_ms);
    step_cnt += 1;
    let inv = 1.0 / (step_cnt as f64);
    (overshoot_sum * inv, settle_sum * inv)
}

fn run_d6_spray_burst(ctrl: &mut dyn AimController, rng: &mut Rng) -> f64 {
    let t_dist = rng.uniform(28.0, 42.0);
    let t_yaw = rng.uniform(-6.0, 6.0).to_radians();
    let (tx, ty, tz) = pos_from_angles(t_yaw, t_dist, 0.0);
    let tgt = TargetState {
        target_id: 6,
        x: tx,
        y: ty,
        z: tz,
        vx: 0.0,
    };
    let (tyaw0, tpitch0, _) = tgt.aim_angles();
    ctrl.reset(tyaw0, tpitch0);

    let duration_ms = 2500.0;
    let mut recoil_anim_y = 0.0f64;
    let recoil_per_shot = 0.022;
    let decay = 0.994f64.powf(AIM_DT_MS);
    let mut shots = 0u32;
    let mut hits = 0u32;
    let mut t_ms = 0.0;
    while t_ms < duration_ms && shots < 12 {
        recoil_anim_y *= decay;
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: 0.0,
            target_id: 6,
            recoil_anim_y,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        let shot_pitch = out.pitch + recoil_anim_y;
        if out.fire {
            shots += 1;
            if tgt.check_hit(out.yaw, shot_pitch) {
                hits += 1;
            }
            recoil_anim_y += recoil_per_shot;
        }
        t_ms += AIM_DT_MS;
    }
    if shots > 0 {
        (hits as f64) / (shots as f64)
    } else {
        0.0
    }
}

fn run_d7_miss_recovery(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64) {
    let t_dist = rng.uniform(22.0, 42.0);
    let t_yaw = rng.uniform(-10.0, 10.0).to_radians();
    let (tx, ty, tz) = pos_from_angles(t_yaw, t_dist, 0.0);
    let tgt = TargetState {
        target_id: 7,
        x: tx,
        y: ty,
        z: tz,
        vx: 0.0,
    };
    let (tyaw0, tpitch0, _) = tgt.aim_angles();
    ctrl.reset(tyaw0, tpitch0);

    let kick_rad = rng.sign() * 12.0f64.to_radians();
    let mut kicked = false;
    let mut kick_ms: Option<f64> = None;
    let mut recovery_ms: Option<f64> = None;
    let mut total_shots = 0u32;
    let mut total_hits = 0u32;
    let duration_ms = 2000.0;
    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        let (tyaw, tpitch, tdist) = tgt.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: tgt.x,
            target_y: tgt.y,
            target_z: tgt.z,
            target_vx: 0.0,
            target_id: 7,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        if !kicked && t_ms >= 200.0 {
            ctrl.add_yaw_kick(kick_rad);
            kicked = true;
            kick_ms = Some(t_ms);
        } else if let Some(km) = kick_ms {
            let on_tgt = tgt.check_hit(out.yaw, out.pitch);
            if recovery_ms.is_none() && on_tgt {
                recovery_ms = Some(t_ms - km);
            }
            if out.fire {
                total_shots += 1;
                if on_tgt {
                    total_hits += 1;
                }
            }
        }
        t_ms += AIM_DT_MS;
    }
    let recovery_hit_acc = if total_shots > 0 {
        (total_hits as f64) / (total_shots as f64)
    } else {
        0.0
    };
    (
        recovery_hit_acc,
        recovery_ms.unwrap_or(duration_ms - kick_ms.unwrap_or(200.0)),
    )
}

fn run_d8_target_transfer(ctrl: &mut dyn AimController, rng: &mut Rng) -> (f64, f64) {
    let sep_deg = rng.uniform(35.0, 85.0);
    let sign = rng.sign();
    let t_dist = rng.uniform(22.0, 44.0);
    let (tx1, ty1, tz1) = pos_from_angles(0.0, t_dist, 0.0);
    let (tx2, ty2, tz2) = pos_from_angles(sign * sep_deg.to_radians(), t_dist, 0.0);
    let t1 = TargetState {
        target_id: 80,
        x: tx1,
        y: ty1,
        z: tz1,
        vx: 0.0,
    };
    let t2 = TargetState {
        target_id: 81,
        x: tx2,
        y: ty2,
        z: tz2,
        vx: 0.0,
    };
    ctrl.reset(0.0, 0.0);

    let duration_ms = 2500.0;
    let mut on_t2_active = false;
    let mut switched_ms: Option<f64> = None;
    let mut transfer_ms: Option<f64> = None;
    let mut hits_500_sum = 0.0f64;
    let mut hits_500_cnt = 0u32;
    let mut t_ms = 0.0;
    while t_ms < duration_ms {
        if !on_t2_active && t_ms >= 350.0 {
            on_t2_active = true;
            switched_ms = Some(t_ms);
        }
        let active = if on_t2_active { &t2 } else { &t1 };
        let (tyaw, tpitch, tdist) = active.aim_angles();
        let out = ctrl.step(AimInput {
            dt_s: AIM_DT_S,
            has_los: true,
            target_yaw: tyaw,
            target_pitch: tpitch,
            target_dist: tdist,
            target_x: active.x,
            target_y: active.y,
            target_z: active.z,
            target_vx: 0.0,
            target_id: active.target_id,
            recoil_anim_y: 0.0,
            weapon_fire_cooldown_s: AIM_WEAPON_COOLDOWN_S,
        });
        if let Some(sm) = switched_ms {
            let on_t2 = t2.check_hit(out.yaw, out.pitch);
            if transfer_ms.is_none() && on_t2 {
                transfer_ms = Some(t_ms - sm);
            }
            if out.fire {
                let hit = if on_t2 { 1.0 } else { 0.0 };
                let since = t_ms - sm;
                if (0.0..=500.0).contains(&since) {
                    hits_500_sum += hit;
                    hits_500_cnt += 1;
                }
            }
        }
        t_ms += AIM_DT_MS;
    }
    let acc_500ms = if hits_500_cnt > 0 {
        hits_500_sum / (hits_500_cnt as f64)
    } else {
        0.0
    };
    (
        acc_500ms,
        transfer_ms.unwrap_or(duration_ms - switched_ms.unwrap_or(350.0)),
    )
}

/// Complete 8-drill aim composite result for one controller.
#[derive(Debug, Clone, Copy, Default)]
pub struct AimDrillReport {
    pub episodes_per_drill: usize,
    pub d1_acc_200ms_pct: f64,
    pub d2_hit_acc_pct: f64,
    pub d3_track_hit_acc_pct: f64,
    pub d4_hit_acc_pct: f64,
    pub d5_overshoot_ratio: f64,
    pub d5_settle_time_ms: f64,
    pub d6_spray_acc_pct: f64,
    pub d7_recovery_hit_acc_pct: f64,
    pub d8_acc_500ms_pct: f64,
    pub d1_ttfa_ms: f64,
    pub d2_first_shot_acc_pct: f64,
    pub d3_track_err_mean_deg: f64,
    pub d4_reaction_latency_ms: f64,
    pub d7_recovery_ms: f64,
    pub d8_transfer_ms: f64,
    pub aim_composite_pct: f64,
}

impl AimDrillReport {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"episodes_per_drill\":{},\"aim_composite_pct\":{:.2},",
                "\"d1_acc_200ms_pct\":{:.2},\"d2_hit_acc_pct\":{:.2},",
                "\"d3_track_hit_acc_pct\":{:.2},\"d4_hit_acc_pct\":{:.2},",
                "\"d5_overshoot_ratio\":{:.4},\"d5_settle_time_ms\":{:.2},",
                "\"d6_spray_acc_pct\":{:.2},\"d7_recovery_hit_acc_pct\":{:.2},",
                "\"d8_acc_500ms_pct\":{:.2},\"d1_ttfa_ms\":{:.2},",
                "\"d2_first_shot_acc_pct\":{:.2},\"d3_track_err_mean_deg\":{:.2},",
                "\"d4_reaction_latency_ms\":{:.2},\"d7_recovery_ms\":{:.2},",
                "\"d8_transfer_ms\":{:.2}}}"
            ),
            self.episodes_per_drill,
            self.aim_composite_pct,
            self.d1_acc_200ms_pct,
            self.d2_hit_acc_pct,
            self.d3_track_hit_acc_pct,
            self.d4_hit_acc_pct,
            self.d5_overshoot_ratio,
            self.d5_settle_time_ms,
            self.d6_spray_acc_pct,
            self.d7_recovery_hit_acc_pct,
            self.d8_acc_500ms_pct,
            self.d1_ttfa_ms,
            self.d2_first_shot_acc_pct,
            self.d3_track_err_mean_deg,
            self.d4_reaction_latency_ms,
            self.d7_recovery_ms,
            self.d8_transfer_ms
        )
    }
}

fn eval_controller_8drills<F>(
    episodes_per_drill: usize,
    base_seed: u64,
    model_idx: u64,
    make_ctrl: F,
) -> AimDrillReport
where
    F: Fn(u64) -> Box<dyn AimController> + Sync,
{
    let n = episodes_per_drill.max(1);
    let nf = n as f64;
    let num_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .clamp(1, n);
    let chunk_size = n.div_ceil(num_threads);

    let partials: Vec<[f64; 15]> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let start = tid * chunk_size;
            if start >= n {
                break;
            }
            let end = (start + chunk_size).min(n);
            let make_ctrl = &make_ctrl;
            handles.push(s.spawn(move || {
                let mut acc = [0.0f64; 15];
                let mut ctrl = make_ctrl(base_seed + model_idx * 1_000_000 + tid as u64);
                for ep in start..end {
                    let ep_u = ep as u64;
                    let mut r1 = Rng::new(base_seed + ep_u);
                    let (a200, _, ttfa) = run_d1_acquire_rest(&mut *ctrl, &mut r1);
                    acc[0] += a200;
                    acc[1] += ttfa;

                    let mut r2 = Rng::new(base_seed + 100_000 + ep_u);
                    let (h2, fs2) = run_d2_flick_static(&mut *ctrl, &mut r2);
                    acc[2] += h2;
                    acc[3] += fs2;

                    let mut r3 = Rng::new(base_seed + 200_000 + ep_u);
                    let (h3, e3) = run_d3_track_strafe(&mut *ctrl, &mut r3);
                    acc[4] += h3;
                    acc[5] += e3;

                    let mut r4 = Rng::new(base_seed + 300_000 + ep_u);
                    let (h4, re4) = run_d4_reaction_pop(&mut *ctrl, &mut r4);
                    acc[6] += h4;
                    acc[7] += re4;

                    let mut r5 = Rng::new(base_seed + 400_000 + ep_u);
                    let (ov5, st5) = run_d5_speed_overshoot(&mut *ctrl, &mut r5);
                    acc[8] += ov5;
                    acc[9] += st5;

                    let mut r6 = Rng::new(base_seed + 500_000 + ep_u);
                    acc[10] += run_d6_spray_burst(&mut *ctrl, &mut r6);

                    let mut r7 = Rng::new(base_seed + 600_000 + ep_u);
                    let (h7, rec7) = run_d7_miss_recovery(&mut *ctrl, &mut r7);
                    acc[11] += h7;
                    acc[12] += rec7;

                    let mut r8 = Rng::new(base_seed + 700_000 + ep_u);
                    let (a500, xfer8) = run_d8_target_transfer(&mut *ctrl, &mut r8);
                    acc[13] += a500;
                    acc[14] += xfer8;
                }
                acc
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("aim_eval worker thread panicked"))
            .collect()
    });

    let mut totals = [0.0f64; 15];
    for p in partials {
        for i in 0..15 {
            totals[i] += p[i];
        }
    }
    let [d1_acc200, d1_ttfa, d2_hit, d2_fs, d3_hit, d3_err, d4_hit, d4_react, d5_over, d5_settle, d6_spray, d7_hit, d7_rec, d8_acc500, d8_xfer] =
        totals;

    let m1 = d1_acc200 / nf;
    let m2 = d2_hit / nf;
    let m3 = d3_hit / nf;
    let m4 = d4_hit / nf;
    let m6 = d6_spray / nf;
    let m7 = d7_hit / nf;
    let m8 = d8_acc500 / nf;
    let composite = 100.0 * (m1 + m2 + m3 + m4 + m6 + m7 + m8) / 7.0;

    AimDrillReport {
        episodes_per_drill: n,
        d1_acc_200ms_pct: m1 * 100.0,
        d2_hit_acc_pct: m2 * 100.0,
        d3_track_hit_acc_pct: m3 * 100.0,
        d4_hit_acc_pct: m4 * 100.0,
        d5_overshoot_ratio: d5_over / nf,
        d5_settle_time_ms: d5_settle / nf,
        d6_spray_acc_pct: m6 * 100.0,
        d7_recovery_hit_acc_pct: m7 * 100.0,
        d8_acc_500ms_pct: m8 * 100.0,
        d1_ttfa_ms: d1_ttfa / nf,
        d2_first_shot_acc_pct: (d2_fs / nf) * 100.0,
        d3_track_err_mean_deg: d3_err / nf,
        d4_reaction_latency_ms: d4_react / nf,
        d7_recovery_ms: d7_rec / nf,
        d8_transfer_ms: d8_xfer / nf,
        aim_composite_pct: composite,
    }
}

/// Evaluate the currently loaded KRBOT1 `champion.krbot` policy on all 8 aim drills.
pub fn evaluate_champion_aim_8drills(episodes_per_drill: usize) -> AimDrillReport {
    eval_controller_8drills(episodes_per_drill, AIM_BASE_SEED, 1, |_seed| {
        Box::new(ChampionKrbotController::new())
    })
}

/// Evaluate a C11 live bot preset (`c11_normal` or `c11_max`) on all 8 aim drills.
pub fn evaluate_c11_preset_aim_8drills(
    preset: C11Preset,
    episodes_per_drill: usize,
) -> AimDrillReport {
    let model_idx = match preset {
        C11Preset::Normal => 2,
        C11Preset::Max => 3,
    };
    eval_controller_8drills(episodes_per_drill, AIM_BASE_SEED, model_idx, move |seed| {
        Box::new(C11LiveBotController::new(preset, seed))
    })
}

/// Evaluate sanity bounds (`oracle_aimbot` >= 90%, `random_aimer` <= 10%).
pub fn evaluate_sanity_aim_8drills(episodes_per_drill: usize) -> (AimDrillReport, AimDrillReport) {
    let oracle = eval_controller_8drills(episodes_per_drill, AIM_BASE_SEED, 0, |_seed| {
        Box::new(OracleAimbotController::new())
    });
    let random = eval_controller_8drills(episodes_per_drill, AIM_BASE_SEED, 9, |seed| {
        Box::new(RandomAimerController::new(seed))
    });
    (oracle, random)
}
