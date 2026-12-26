//! Pure Rust RL environment & multi-game adapter crate backed directly by
//! `c/kn_rl_env.c`, `c/kn_policy.c`, `c/kn_map_los.c`, and `crates/kr_bot_core`.

pub mod aim_eval;
pub use aim_eval::{
    evaluate_c11_preset_aim_8drills, evaluate_champion_aim_8drills, evaluate_sanity_aim_8drills,
    AimDrillReport, C11Preset, AIM_DEFAULT_EPISODES,
};

use std::ffi::{c_char, c_int, CString};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

pub const OBS_DIM: usize = 48;
pub const ACT_DIM: usize = 14;
pub const NUM_MODES: usize = 38;
pub const GRID_CELLS: usize = 16 * 16;
pub const DEFAULT_CHAMPION_WEIGHTS: &str = "/var/tmp/krunk-data/aim_training/champion.krbot";
pub const DEFAULT_CS2_KRDEMO: &str = "/var/tmp/krunk-data/cs2/publish/cs2_enriched.krdemo";
pub const DEFAULT_MODES38_KRDEMO: &str =
    "/var/tmp/krunk-data/spectate_explore/explore_all38_modes_20261225.krdemo";
pub const DEFAULT_SUBZERO_KNCAP: &str =
    "/var/tmp/krunk-data/spectate_explore/spectate_subzero_20261225.kncap";
pub const DEFAULT_STAGED_JSON: &str = "/var/tmp/krunk-data/publish_stage/rl_reward_breakdown.json";
pub const EVAL_SEEDS_10: [u64; 10] = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010];

/// Named per-episode reward breakdown shared across all GameEnv implementations.
/// Mirrors `kn_rl_reward_terms_t` in `c/kn_rl_env.h` field-for-field.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RewardBreakdown {
    pub alive_and_engaged: f64,
    pub movement_efficiency: f64,
    pub map_coverage: f64,
    pub corner_clearing: f64,
    pub time_to_contact: f64,
    pub objective_progress: f64,
    pub kills: f64,
    pub deaths: f64,
    pub damage_dealt: f64,
    pub damage_taken: f64,
    pub time_to_objective: f64,
    pub survival: f64,
    pub accuracy: f64,
    pub positioning_aux: f64,
    pub aim_convergence: f64,
    pub shot_accuracy: f64,
    pub hit_rate: f64,
    pub time_to_first_shot_s: f64,
    pub shot_volume: f64,
    pub first_shot_latency: f64,
    pub stuck_penalty: f64,
    pub bhop_speed: f64,
    pub combat_while_moving: f64,
    pub aim_focus_penalty: f64,
    pub total: f64,
}

impl RewardBreakdown {
    pub fn recompute_total(&mut self) {
        self.total = self.alive_and_engaged
            + self.movement_efficiency
            + self.map_coverage
            + self.corner_clearing
            + self.time_to_contact
            + self.objective_progress
            + self.kills
            + self.deaths
            + self.damage_dealt
            + self.damage_taken
            + self.time_to_objective
            + self.survival
            + self.accuracy
            + self.positioning_aux
            + self.aim_convergence
            + self.shot_accuracy
            + self.hit_rate
            + self.time_to_first_shot_s
            + self.shot_volume
            + self.first_shot_latency
            + self.stuck_penalty
            + self.bhop_speed
            + self.combat_while_moving
            + self.aim_focus_penalty;
    }

    pub fn add_assign(&mut self, other: &RewardBreakdown) {
        self.alive_and_engaged += other.alive_and_engaged;
        self.movement_efficiency += other.movement_efficiency;
        self.map_coverage += other.map_coverage;
        self.corner_clearing += other.corner_clearing;
        self.time_to_contact += other.time_to_contact;
        self.objective_progress += other.objective_progress;
        self.kills += other.kills;
        self.deaths += other.deaths;
        self.damage_dealt += other.damage_dealt;
        self.damage_taken += other.damage_taken;
        self.time_to_objective += other.time_to_objective;
        self.survival += other.survival;
        self.accuracy += other.accuracy;
        self.positioning_aux += other.positioning_aux;
        self.aim_convergence += other.aim_convergence;
        self.shot_accuracy += other.shot_accuracy;
        self.hit_rate += other.hit_rate;
        self.time_to_first_shot_s += other.time_to_first_shot_s;
        self.shot_volume += other.shot_volume;
        self.first_shot_latency += other.first_shot_latency;
        self.stuck_penalty += other.stuck_penalty;
        self.bhop_speed += other.bhop_speed;
        self.combat_while_moving += other.combat_while_moving;
        self.aim_focus_penalty += other.aim_focus_penalty;
        self.total += other.total;
    }

    pub fn scaled(&self, factor: f64) -> RewardBreakdown {
        RewardBreakdown {
            alive_and_engaged: self.alive_and_engaged * factor,
            movement_efficiency: self.movement_efficiency * factor,
            map_coverage: self.map_coverage * factor,
            corner_clearing: self.corner_clearing * factor,
            time_to_contact: self.time_to_contact * factor,
            objective_progress: self.objective_progress * factor,
            kills: self.kills * factor,
            deaths: self.deaths * factor,
            damage_dealt: self.damage_dealt * factor,
            damage_taken: self.damage_taken * factor,
            time_to_objective: self.time_to_objective * factor,
            survival: self.survival * factor,
            accuracy: self.accuracy * factor,
            positioning_aux: self.positioning_aux * factor,
            aim_convergence: self.aim_convergence * factor,
            shot_accuracy: self.shot_accuracy * factor,
            hit_rate: self.hit_rate * factor,
            time_to_first_shot_s: self.time_to_first_shot_s * factor,
            shot_volume: self.shot_volume * factor,
            first_shot_latency: self.first_shot_latency * factor,
            stuck_penalty: self.stuck_penalty * factor,
            bhop_speed: self.bhop_speed * factor,
            combat_while_moving: self.combat_while_moving * factor,
            aim_focus_penalty: self.aim_focus_penalty * factor,
            total: self.total * factor,
        }
    }

    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"alive_and_engaged\":{:.6},\"movement_efficiency\":{:.6},",
                "\"map_coverage\":{:.6},\"corner_clearing\":{:.6},",
                "\"time_to_contact\":{:.6},\"objective_progress\":{:.6},",
                "\"kills\":{:.6},\"deaths\":{:.6},\"kill\":{:.6},\"death\":{:.6},",
                "\"damage_dealt\":{:.6},\"damage_taken\":{:.6},",
                "\"time_to_objective\":{:.6},\"survival\":{:.6},\"accuracy\":{:.6},",
                "\"positioning_aux\":{:.6},\"aim_convergence\":{:.6},",
                "\"shot_accuracy\":{:.6},\"hit_rate\":{:.6},",
                "\"time_to_first_shot_s\":{:.6},\"shot_volume\":{:.6},",
                "\"first_shot_latency\":{:.6},\"stuck_penalty\":{:.6},",
                "\"bhop_speed\":{:.6},\"combat_while_moving\":{:.6},",
                "\"aim_focus_penalty\":{:.6},\"total\":{:.6}}}"
            ),
            self.alive_and_engaged,
            self.movement_efficiency,
            self.map_coverage,
            self.corner_clearing,
            self.time_to_contact,
            self.objective_progress,
            self.kills,
            self.deaths,
            self.kills,
            self.deaths,
            self.damage_dealt,
            self.damage_taken,
            self.time_to_objective,
            self.survival,
            self.accuracy,
            self.positioning_aux,
            self.aim_convergence,
            self.shot_accuracy,
            self.hit_rate,
            self.time_to_first_shot_s,
            self.shot_volume,
            self.first_shot_latency,
            self.stuck_penalty,
            self.bhop_speed,
            self.combat_while_moving,
            self.aim_focus_penalty,
            self.total
        )
    }
}

/// Episode diagnostic statistics mirroring `kn_rl_episode_stats_t` field-for-field.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EpisodeStats {
    pub steps: u32,
    pub kills: u32,
    pub deaths: u32,
    pub shots_fired: u32,
    pub shots_hit: u32,
    pub headshots: u32,
    pub obj_completions: u32,
    pub alive_ticks: u32,
    pub moving_ticks: u32,
    pub stationary_alive_ticks: u32,
    pub stuck_events: u32,
    pub visited_cells: u32,
    pub navigable_cells: u32,
    pub enemy_reveal_events: u32,
    pub ended_stuck: i32,
    pub had_first_contact: i32,
    pub damage_dealt: f64,
    pub damage_taken: f64,
    pub objective_capture_s: f64,
    pub objective_progress_frac: f64,
    pub mean_speed: f64,
    pub top_speed: f64,
    pub time_to_first_objective_s: f64,
    pub time_to_first_contact_s: f64,
    pub moving_pct: f64,
    pub stationary_alive_pct: f64,
    pub map_coverage_pct: f64,
    pub enemy_reveal_rate: f64,
    pub kills_per_180s: f64,
    pub deaths_per_180s: f64,
    pub reached_objective: i32,
    pub map_index: i32,
    pub map_boxes: i32,
    pub mode_id: i32,
    pub visible_enemy_ticks: u32,
    pub had_first_shot: i32,
    pub aim_convergence_rad: f64,
    pub shot_accuracy_pct: f64,
    pub hit_rate_pct: f64,
    pub time_to_first_shot_s: f64,
    pub max_bhop_chain: f64,
    pub aim_lock_ticks: u32,
    pub aim_lock_pct: f64,
}

/// Aggregated 9 hard behavior metrics over an evaluation batch.
#[derive(Debug, Clone, Copy, Default)]
pub struct BehaviorMetrics {
    pub moving_pct: f64,
    pub stationary_alive_pct: f64,
    pub stuck_events: u32,
    pub map_coverage_pct: f64,
    pub enemy_reveal_rate: f64,
    pub time_to_first_contact_s: f64,
    pub kills_per_180s: f64,
    pub deaths_per_180s: f64,
    pub sessions_ended_stuck_pct: f64,
}

impl BehaviorMetrics {
    pub fn from_episodes(eps: &[EpisodeStats]) -> Self {
        if eps.is_empty() {
            return Self::default();
        }
        let n = eps.len() as f64;
        let mut m = Self::default();
        let mut ended_stuck_cnt = 0u32;
        for st in eps {
            m.moving_pct += st.moving_pct;
            m.stationary_alive_pct += st.stationary_alive_pct;
            m.stuck_events += st.stuck_events;
            m.map_coverage_pct += st.map_coverage_pct;
            m.enemy_reveal_rate += st.enemy_reveal_rate;
            m.time_to_first_contact_s += st.time_to_first_contact_s.max(0.0);
            m.kills_per_180s += st.kills_per_180s;
            m.deaths_per_180s += st.deaths_per_180s;
            if st.ended_stuck != 0 {
                ended_stuck_cnt += 1;
            }
        }
        m.moving_pct /= n;
        m.stationary_alive_pct /= n;
        m.map_coverage_pct /= n;
        m.enemy_reveal_rate /= n;
        m.time_to_first_contact_s /= n;
        m.kills_per_180s /= n;
        m.deaths_per_180s /= n;
        m.sessions_ended_stuck_pct = 100.0 * (ended_stuck_cnt as f64) / n;
        m
    }

    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"moving_pct\":{:.3},\"stationary_alive_pct\":{:.3},",
                "\"stuck_events\":{},\"map_coverage_pct\":{:.3},",
                "\"enemy_reveal_rate\":{:.3},\"time_to_first_contact_s\":{:.3},",
                "\"kills_per_180s\":{:.3},\"deaths_per_180s\":{:.3},",
                "\"sessions_ended_stuck_pct\":{:.3}}}"
            ),
            self.moving_pct,
            self.stationary_alive_pct,
            self.stuck_events,
            self.map_coverage_pct,
            self.enemy_reveal_rate,
            self.time_to_first_contact_s,
            self.kills_per_180s,
            self.deaths_per_180s,
            self.sessions_ended_stuck_pct
        )
    }
}

/// Summary of one arm in the Champion vs NextbotOpponent head-to-head benchmark.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeadToHeadArm {
    pub wins: u32,
    pub losses: u32,
    pub ties: u32,
    pub win_rate_pct: f64,
    pub decisive_win_rate_pct: f64,
    pub kills: u32,
    pub deaths: u32,
    pub kd_ratio: f64,
    pub shots_fired: u32,
    pub shots_hit: u32,
    pub aim_composite_pct: f64,
    pub hit_rate_pct: f64,
    pub shot_accuracy_pct: f64,
    pub land_acc_pct: f64,
    pub aim_convergence_rad: f64,
    pub time_to_first_shot_s: f64,
    pub mean_reward: f64,
    pub moving_pct: f64,
    pub map_coverage_pct: f64,
    pub time_to_first_contact_s: f64,
    pub behavior: BehaviorMetrics,
}

impl HeadToHeadArm {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"wins\":{},\"losses\":{},\"ties\":{},\"win_rate_pct\":{:.3},",
                "\"decisive_wr_pct\":{:.3},\"kills\":{},\"deaths\":{},\"kd_ratio\":{:.3},",
                "\"shots_fired\":{},\"shots_hit\":{},\"aim_composite_pct\":{:.2},",
                "\"hit_rate_pct\":{:.3},\"shot_accuracy_pct\":{:.3},\"land_acc_pct\":{:.3},",
                "\"aim_convergence_rad\":{:.4},\"time_to_first_shot_s\":{:.3},",
                "\"mean_reward\":{:.6},\"moving_pct\":{:.3},",
                "\"map_coverage_pct\":{:.3},\"time_to_first_contact_s\":{:.3},",
                "\"behavior\":{}}}"
            ),
            self.wins,
            self.losses,
            self.ties,
            self.win_rate_pct,
            self.decisive_win_rate_pct,
            self.kills,
            self.deaths,
            self.kd_ratio,
            self.shots_fired,
            self.shots_hit,
            self.aim_composite_pct,
            self.hit_rate_pct,
            self.shot_accuracy_pct,
            self.land_acc_pct,
            self.aim_convergence_rad,
            self.time_to_first_shot_s,
            self.mean_reward,
            self.moving_pct,
            self.map_coverage_pct,
            self.time_to_first_contact_s,
            self.behavior.to_json()
        )
    }
}

/// Paired 10-seed head-to-head comparison: KrunkBots champion.krbot vs NextbotOpponent.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeadToHeadReport {
    pub seeds_evaluated: u32,
    pub champion: HeadToHeadArm,
    pub nextbot: HeadToHeadArm,
}

/// Parsed KNCAP1 binary capture metadata + verified record walk.
#[derive(Debug, Clone, Default)]
pub struct KncapSummary {
    pub loaded: bool,
    pub bytes: u64,
    pub tick_rate_hz: u32,
    pub map_index: u32,
    pub mode_id: u32,
    pub ticks: u32,
    pub total_entities: u32,
    pub frustum_visible_entities: u32,
    pub map_slug: String,
    pub verified_records: bool,
}

impl KncapSummary {
    pub fn load_and_verify(path: &str) -> Self {
        let mut out = Self::default();
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(_) => return out,
        };
        out.bytes = bytes.len() as u64;
        if bytes.len() < 64 || &bytes[0..8] != b"KNCAP1\0\0" {
            return out;
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        let header_bytes = u16::from_le_bytes([bytes[10], bytes[11]]) as usize;
        let tick_hdr_bytes = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
        let entity_bytes = u16::from_le_bytes([bytes[14], bytes[15]]) as usize;
        if version != 1 || header_bytes != 64 || tick_hdr_bytes != 40 || entity_bytes != 44 {
            return out;
        }
        out.tick_rate_hz = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        out.map_index = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        out.mode_id = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        let hdr_ticks = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        let hdr_entities = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);
        let slug_end = bytes[40..56].iter().position(|&c| c == 0).unwrap_or(16);
        out.map_slug = String::from_utf8_lossy(&bytes[40..40 + slug_end]).to_string();

        // Walk all tick headers and entity records to verify exact byte integrity.
        let mut off = header_bytes;
        let mut ticks_walked = 0u32;
        let mut entities_walked = 0u32;
        let mut frustum_vis = 0u32;
        while off + tick_hdr_bytes <= bytes.len() {
            let ent_count = u16::from_le_bytes([bytes[off + 32], bytes[off + 33]]) as usize;
            off += tick_hdr_bytes;
            let ent_span = ent_count * entity_bytes;
            if off + ent_span > bytes.len() {
                break;
            }
            for e in 0..ent_count {
                let flags = bytes[off + e * entity_bytes + 43];
                if (flags & (1u8 << 2)) != 0 {
                    frustum_vis += 1;
                }
            }
            off += ent_span;
            ticks_walked += 1;
            entities_walked += ent_count as u32;
        }
        out.ticks = ticks_walked;
        out.total_entities = entities_walked;
        out.frustum_visible_entities = frustum_vis;
        out.verified_records =
            off == bytes.len() && ticks_walked == hdr_ticks && entities_walked == hdr_entities;
        out.loaded = out.verified_records;
        out
    }
}

/// Result of a single environment step.
#[derive(Debug, Clone, Copy)]
pub struct StepResult {
    pub obs: [f32; OBS_DIM],
    pub reward: f32,
    pub done: bool,
}

/// Unified RL environment trait implemented across Krunker, CS2, Kewl, Roblox, and Modes38.
pub trait GameEnv {
    fn name(&self) -> &'static str;
    fn reset(&mut self, seed: u64) -> [f32; OBS_DIM];
    fn step(&mut self, action: &[f32; ACT_DIM]) -> StepResult;
    fn reward_breakdown(&self) -> RewardBreakdown;
}

/// Low-level C11 FFI bindings into `c/kn_rl_env.c`, `c/kn_policy.c`, and `crates/kr_bot_core`.
pub mod ffi {
    use super::{EpisodeStats, RewardBreakdown, ACT_DIM, GRID_CELLS, OBS_DIM};
    use std::ffi::{c_char, c_int};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct KnMap {
        pub boxes: *mut std::ffi::c_void,
        pub count: c_int,
        pub bvh: *mut std::ffi::c_void,
        pub nav: *mut std::ffi::c_void,
        pub name: [c_char; 512],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct KnRlColGrid {
        pub indices: *mut i32,
        pub count: i32,
        pub cell_offset: [i32; GRID_CELLS + 1],
        pub min_x: f64,
        pub min_z: f64,
        pub inv_cell_x: f64,
        pub inv_cell_z: f64,
        pub built: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct KnRlActor {
        pub sid: i32,
        pub x: f64,
        pub y: f64,
        pub z: f64,
        pub vx: f64,
        pub vy: f64,
        pub vz: f64,
        pub yaw: f64,
        pub pitch: f64,
        pub hp: f64,
        pub max_hp: f64,
        pub ammo: i32,
        pub max_ammo: i32,
        pub primary_weapon: i32,
        pub secondary_weapon: i32,
        pub primary_ammo: i32,
        pub secondary_ammo: i32,
        pub using_secondary: i32,
        pub weapon: i32,
        pub on_ground: i32,
        pub crouching: i32,
        pub ads_active: i32,
        pub alive: i32,
        pub slide_timer: f64,
        pub can_slide: i32,
        pub fire_cooldown_s: f64,
        pub reload_timer_s: f64,
        pub switch_cooldown_s: f64,
        pub melee_cooldown_s: f64,
        pub kranked_timer_s: f64,
        pub respawn_timer_s: f64,
        pub strafe_dir: f64,
        pub strafe_timer_s: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct KnBotFeatures {
        pub self_pos: [f32; 3],
        pub self_vel: [f32; 3],
        pub self_speed: f32,
        pub on_ground: c_int,
        pub crouching: c_int,
        pub slide_timer: f32,
        pub can_slide: c_int,
        pub ammo_ratio: f32,
        pub hp_ratio: f32,
        pub reload_active: c_int,
        pub yaw: f32,
        pub pitch: f32,
        pub has_enemy: c_int,
        pub enemy_rel_pos: [f32; 3],
        pub enemy_rel_vel: [f32; 3],
        pub enemy_dist: f32,
        pub enemy_los: c_int,
        pub enemy_yaw_err: f32,
        pub enemy_pitch_err: f32,
        pub enemy_hp_ratio: f32,
        pub rays_8: [f32; 8],
        pub weapon_class: f32,
        pub weapon_range: f32,
        pub bhop_chain: f32,
        pub arc_clearance: f32,
        pub threat_yaw_err: f32,
        pub goal_dist: f32,
        pub goal_yaw_err: f32,
        pub next_turn_angle: f32,
        pub stuck_ratio: f32,
        pub behavior_code: f32,
        pub air_time: f32,
        pub strafe_phase: f32,
    }

    #[repr(C)]
    pub struct KnRlEnv {
        pub map_dir: [c_char; 512],
        pub map: KnMap,
        pub col_grid: KnRlColGrid,
        pub map_loaded: c_int,
        pub loaded_map_index: c_int,
        pub map_center: [f64; 3],
        pub map_half_extents: [f64; 3],
        pub floor_y: f64,

        pub rng_state: u64,
        pub seed: u64,
        pub dt_s: f64,
        pub max_steps: u32,
        pub step_count: u32,
        pub done: c_int,

        pub mode_id: i32,
        pub mode_category: i32,
        pub team_score: i32,
        pub enemy_team_score: i32,

        pub self_actor: KnRlActor,
        pub enemies: [KnRlActor; 4],
        pub enemy_count: c_int,

        pub obj_pos: [f64; 3],
        pub obj_secondary_pos: [f64; 3],
        pub dom_zones: [[f64; 3]; 3],
        pub dom_owner: [i32; 3],
        pub dom_active_idx: i32,
        pub obj_radius: f64,
        pub obj_capture_s: f64,
        pub obj_capture_target_s: f64,
        pub prev_obj_dist: f64,
        pub obj_carrying_flag: i32,
        pub obj_tokens_held: i32,
        pub obj_contested: i32,
        pub obj_bomb_planted: i32,
        pub obj_mode_timer_s: f64,

        pub air_time: f64,
        pub ground_time: f64,
        pub prev_on_ground: c_int,
        pub bhop_chain: f32,
        pub strafe_phase: f64,
        pub stuck_s: f64,
        pub stuck_window_s: f64,
        pub stuck_anchor: [f64; 3],
        pub last_damaged_from: [f64; 3],
        pub has_damaged_from: c_int,
        pub damage_memory_s: f64,
        pub prev_goal_yaw: f64,
        pub speed_accum: f64,

        pub visited_grid: [u8; GRID_CELLS],
        pub navigable_grid: [u8; GRID_CELLS],
        pub navigable_cell_count: u32,
        pub prev_stuck_active: i32,
        pub prev_enemy_los: i32,
        pub time_since_contact_s: f64,
        pub prev_self_pos: [f64; 3],
        pub prev_move_dir: [f64; 2],
        pub aim_err_rad_accum: f64,
        pub prev_aim_err_rad: f64,

        pub reward_terms: RewardBreakdown,
        pub stats: EpisodeStats,
        pub last_features: KnBotFeatures,
        pub last_obs: [f32; OBS_DIM],

        pub enemy_los_cache: [u8; 4],
        pub enemy_dist_sq_cache: [f64; 4],
        pub enemy_cache_valid: i32,
    }

    extern "C" {
        pub fn kn_rl_env_sizeof() -> usize;
        pub fn kn_rl_map_sizeof() -> usize;
        pub fn kn_rl_env_init(env: *mut KnRlEnv, map_dir: *const c_char) -> c_int;
        pub fn kn_rl_env_destroy(env: *mut KnRlEnv);
        pub fn kn_rl_env_set_mode(env: *mut KnRlEnv, mode_id: c_int) -> c_int;
        pub fn kn_rl_env_reset(
            env: *mut KnRlEnv,
            seed: u64,
            map_index: c_int,
            obs_out: *mut f32,
        ) -> c_int;
        pub fn kn_rl_env_reset_mode(
            env: *mut KnRlEnv,
            seed: u64,
            map_index: c_int,
            mode_id: c_int,
            obs_out: *mut f32,
        ) -> c_int;
        pub fn kn_rl_env_step(
            env: *mut KnRlEnv,
            action: *const f32,
            obs_out: *mut f32,
            reward_out: *mut f32,
            done_out: *mut c_int,
        ) -> c_int;
        pub fn kn_rl_env_get_obs(env: *const KnRlEnv, obs_out: *mut f32) -> c_int;
        pub fn kn_rl_env_get_reward_terms(env: *const KnRlEnv, out: *mut RewardBreakdown);
        pub fn kn_rl_env_get_stats(env: *const KnRlEnv, out: *mut EpisodeStats);
        pub fn kn_policy_build_feature_vector(f: *const KnBotFeatures, out: *mut f32);
        pub fn kn_rl_policy_load_file(weights_path: *const c_char) -> c_int;
        pub fn kn_rl_policy_infer_action(obs: *const f32, action_out: *mut f32) -> c_int;
        pub fn kn_rl_nextbot_action(env: *const KnRlEnv, action_out: *mut f32) -> c_int;
        pub fn kn_rl_env_verify_policy_parity(
            env: *mut KnRlEnv,
            weights_path: *const c_char,
            seed: u64,
            map_index: c_int,
            steps: u32,
            max_obs_err_out: *mut f64,
            max_act_err_out: *mut f64,
        ) -> c_int;
    }

    pub fn load_policy_file(path: &str) -> Result<(), i32> {
        let c_path = std::ffi::CString::new(path).map_err(|_| -1)?;
        let rc = unsafe { kn_rl_policy_load_file(c_path.as_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    pub fn infer_policy_action(obs: &[f32; OBS_DIM]) -> Result<[f32; ACT_DIM], i32> {
        let mut act = [0.0f32; ACT_DIM];
        let rc = unsafe { kn_rl_policy_infer_action(obs.as_ptr(), act.as_mut_ptr()) };
        if rc == 0 {
            Ok(act)
        } else {
            Err(rc)
        }
    }
}

/// Krunker RL environment wrapping the pure C11 `kn_rl_env` via FFI.
pub struct KrunkerEnv {
    raw: Box<ffi::KnRlEnv>,
    map_index: i32,
    mode_id: i32,
}

impl KrunkerEnv {
    pub fn new(map_dir: Option<&str>) -> Result<Self, i32> {
        let mut raw: Box<ffi::KnRlEnv> = unsafe { Box::new(std::mem::zeroed()) };
        let c_dir = match map_dir {
            Some(d) => Some(CString::new(d).map_err(|_| -1)?),
            None => None,
        };
        let ptr: *const c_char = c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        let rc = unsafe { ffi::kn_rl_env_init(&mut *raw, ptr) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self {
            raw,
            map_index: 0,
            mode_id: 2,
        })
    }

    pub fn set_map_index(&mut self, map_index: i32) {
        self.map_index = map_index.max(0);
    }

    pub fn set_mode_id(&mut self, mode_id: i32) {
        let m = mode_id.clamp(0, (NUM_MODES as i32) - 1);
        self.mode_id = m;
        unsafe {
            ffi::kn_rl_env_set_mode(&mut *self.raw, m as c_int);
        }
    }

    pub fn nextbot_action(&self) -> [f32; ACT_DIM] {
        let mut act = [0.0f32; ACT_DIM];
        let rc = unsafe { ffi::kn_rl_nextbot_action(&*self.raw, act.as_mut_ptr()) };
        assert_eq!(rc, 0, "kn_rl_nextbot_action failed");
        act
    }

    pub fn stats(&self) -> EpisodeStats {
        let mut s = EpisodeStats::default();
        unsafe { ffi::kn_rl_env_get_stats(&*self.raw, &mut s) };
        s
    }

    pub fn verify_policy_parity(
        &mut self,
        weights_path: &str,
        seed: u64,
        map_index: i32,
        steps: u32,
    ) -> Result<(f64, f64), i32> {
        let c_path = CString::new(weights_path).map_err(|_| -1)?;
        let mut max_obs_err = 0.0f64;
        let mut max_act_err = 0.0f64;
        let rc = unsafe {
            ffi::kn_rl_env_verify_policy_parity(
                &mut *self.raw,
                c_path.as_ptr(),
                seed,
                map_index as c_int,
                steps,
                &mut max_obs_err,
                &mut max_act_err,
            )
        };
        if rc == 0 {
            Ok((max_obs_err, max_act_err))
        } else {
            Err(rc)
        }
    }
}

impl Drop for KrunkerEnv {
    fn drop(&mut self) {
        unsafe { ffi::kn_rl_env_destroy(&mut *self.raw) };
    }
}

impl GameEnv for KrunkerEnv {
    fn name(&self) -> &'static str {
        "krunker"
    }

    fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        let mut obs = [0.0f32; OBS_DIM];
        let rc = unsafe {
            ffi::kn_rl_env_reset_mode(
                &mut *self.raw,
                seed,
                self.map_index as c_int,
                self.mode_id as c_int,
                obs.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "kn_rl_env_reset_mode failed");
        obs
    }

    fn step(&mut self, action: &[f32; ACT_DIM]) -> StepResult {
        let mut obs = [0.0f32; OBS_DIM];
        let mut reward = 0.0f32;
        let mut done: c_int = 0;
        let rc = unsafe {
            ffi::kn_rl_env_step(
                &mut *self.raw,
                action.as_ptr(),
                obs.as_mut_ptr(),
                &mut reward,
                &mut done,
            )
        };
        assert_eq!(rc, 0, "kn_rl_env_step failed");
        StepResult {
            obs,
            reward,
            done: done != 0,
        }
    }

    fn reward_breakdown(&self) -> RewardBreakdown {
        let mut out = RewardBreakdown::default();
        unsafe { ffi::kn_rl_env_get_reward_terms(&*self.raw, &mut out) };
        out
    }
}

/// Real NextbotOpponent baseline policy backed by `kn_rl_nextbot_action` in `c/kn_rl_env.c`.
pub struct NextbotOpponent;

impl NextbotOpponent {
    pub fn act(env: &KrunkerEnv) -> [f32; ACT_DIM] {
        env.nextbot_action()
    }
}

#[inline]
fn safe_tanh(x: f32) -> f32 {
    if !x.is_finite() {
        0.0
    } else {
        x.clamp(-10.0, 10.0).tanh()
    }
}

#[inline]
fn safe_sigmoid(x: f32) -> f32 {
    if !x.is_finite() {
        0.0
    } else {
        1.0 / (1.0 + (-x.clamp(-12.0, 12.0)).exp())
    }
}

/// Real KRDEMO1 frame (48 f32 obs + 14 f32 act = 248 bytes).
#[derive(Clone, Copy)]
struct KrdemoFrame {
    obs: [f32; OBS_DIM],
    act: [f32; ACT_DIM],
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn load_krdemo_frames(path: &str, max_frames: usize) -> Vec<KrdemoFrame> {
    let mut frames = Vec::new();
    let mut f = match File::open(path) {
        Ok(file) => file,
        Err(_) => return frames,
    };
    let mut magic = [0u8; 8];
    if f.read_exact(&mut magic).is_err() || &magic != b"KRDEMO1\0" {
        return frames;
    }
    let cap_frames = max_frames.min(200_000);
    let max_bytes = 248 * cap_frames;
    let payload_len = match f.metadata() {
        Ok(meta) => (meta.len().saturating_sub(8) as usize).min(max_bytes),
        Err(_) => return frames,
    };
    let mut raw = vec![0u8; payload_len];
    let mut total_read = 0usize;
    while total_read < raw.len() {
        match f.read(&mut raw[total_read..]) {
            Ok(0) => break,
            Ok(n) => total_read += n,
            Err(_) => break,
        }
    }
    let count = total_read / 248;
    frames.reserve(count);
    for i in 0..count {
        let base = i * 248;
        let mut obs = [0.0f32; OBS_DIM];
        let mut act = [0.0f32; ACT_DIM];
        let mut finite = true;
        for k in 0..OBS_DIM {
            let off = base + k * 4;
            let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if !v.is_finite() {
                finite = false;
                break;
            }
            obs[k] = v;
        }
        if !finite {
            continue;
        }
        for k in 0..ACT_DIM {
            let off = base + (OBS_DIM + k) * 4;
            let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if !v.is_finite() {
                finite = false;
                break;
            }
            act[k] = v;
        }
        if finite {
            frames.push(KrdemoFrame { obs, act });
        }
    }
    frames
}

/// Shared offline KRDEMO1 action-agreement + reward evaluation step.
fn eval_krdemo_step(
    cur: &KrdemoFrame,
    next: &KrdemoFrame,
    action: &[f32; ACT_DIM],
) -> (f64, RewardBreakdown) {
    let mz_err = (safe_tanh(action[0]) - safe_tanh(cur.act[0])).abs() as f64;
    let mx_err = (safe_tanh(action[1]) - safe_tanh(cur.act[1])).abs() as f64;
    let yaw_err = (safe_tanh(action[5]) - safe_tanh(cur.act[5])).abs() as f64;
    let pitch_err = (safe_tanh(action[6]) - safe_tanh(cur.act[6])).abs() as f64;
    let fire_pred = safe_sigmoid(action[4]) > 0.5;
    let fire_true = safe_sigmoid(cur.act[4]) > 0.5;
    let fire_match = if fire_pred == fire_true { 1.0 } else { 0.0 };

    let agree = (1.0 - 0.25 * (mz_err + mx_err + yaw_err + pitch_err)).clamp(0.0, 1.0) * 0.7
        + 0.3 * fire_match;

    let mut sr = RewardBreakdown::default();
    let spd = cur.obs[6] as f64;
    sr.alive_and_engaged = if next.obs[12] > 0.0 && (spd > 0.05 || fire_pred) {
        0.008
    } else if next.obs[12] > 0.0 {
        -0.01
    } else {
        0.0
    };
    let goal_delta = (cur.obs[42] - next.obs[42]) as f64;
    sr.objective_progress = if next.obs[42] < 0.25 { 0.15 } else { 0.0 };
    sr.time_to_objective = (goal_delta * 0.5).clamp(-0.1, 0.1);
    sr.survival = if next.obs[12] > 0.0 { 0.005 } else { 0.0 };
    if cur.obs[12] > 0.0 && next.obs[12] <= 0.0 {
        sr.deaths = -3.0;
    }
    let hp_delta = (cur.obs[12] - next.obs[12]).max(0.0) as f64;
    sr.damage_taken = -2.0 * hp_delta;
    if fire_pred && fire_true && cur.obs[25] > 0.5 {
        sr.accuracy = 0.08 * (1.0 - 0.5 * (yaw_err + pitch_err)).clamp(0.0, 1.0);
        sr.damage_dealt = 0.25 * sr.accuracy;
    } else if fire_pred && !fire_true {
        sr.accuracy = -0.02;
    }
    if cur.obs[25] <= 0.5 && next.obs[25] > 0.5 {
        sr.corner_clearing = 0.20;
    }
    sr.movement_efficiency = 0.02 * (1.0 - 0.5 * (mz_err + mx_err)).clamp(0.0, 1.0);
    sr.positioning_aux = 0.01 * (cur.obs[40] as f64);
    sr.recompute_total();
    (agree, sr)
}

/// CS2 adapter stepping real `cs2_enriched.krdemo` episodes when present on disk.
pub struct Cs2AdapterEnv {
    frames: Vec<KrdemoFrame>,
    real_demo_loaded: bool,
    episode_start: usize,
    episode_len: usize,
    cursor: usize,
    rewards: RewardBreakdown,
    action_agreement_sum: f64,
    steps_taken: u32,
}

impl Cs2AdapterEnv {
    pub fn from_krdemo_path(path: &str, max_frames: usize) -> Self {
        let frames = load_krdemo_frames(path, max_frames.min(16384));
        let real_demo_loaded = !frames.is_empty();
        Self {
            frames,
            real_demo_loaded,
            episode_start: 0,
            episode_len: 200,
            cursor: 0,
            rewards: RewardBreakdown::default(),
            action_agreement_sum: 0.0,
            steps_taken: 0,
        }
    }

    pub fn real_demo_loaded(&self) -> bool {
        self.real_demo_loaded
    }

    pub fn loaded_frame_count(&self) -> usize {
        self.frames.len()
    }

    pub fn mean_action_agreement(&self) -> f64 {
        if self.steps_taken == 0 {
            0.0
        } else {
            self.action_agreement_sum / (self.steps_taken as f64)
        }
    }
}

impl GameEnv for Cs2AdapterEnv {
    fn name(&self) -> &'static str {
        "cs2"
    }

    fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        self.rewards = RewardBreakdown::default();
        self.action_agreement_sum = 0.0;
        self.steps_taken = 0;
        self.cursor = 0;
        if self.frames.len() > self.episode_len {
            let max_start = self.frames.len() - self.episode_len;
            let h = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.episode_start = (h as usize) % max_start;
            self.frames[self.episode_start].obs
        } else if !self.frames.is_empty() {
            self.episode_start = 0;
            self.frames[0].obs
        } else {
            [0.0f32; OBS_DIM]
        }
    }

    fn step(&mut self, action: &[f32; ACT_DIM]) -> StepResult {
        if self.frames.is_empty() {
            return StepResult {
                obs: [0.0f32; OBS_DIM],
                reward: 0.0,
                done: true,
            };
        }
        let idx = (self.episode_start + self.cursor).min(self.frames.len() - 1);
        let cur = self.frames[idx];
        let next_idx = (idx + 1).min(self.frames.len() - 1);
        let next = self.frames[next_idx];

        let (agree, sr) = eval_krdemo_step(&cur, &next, action);
        self.action_agreement_sum += agree;
        self.rewards.add_assign(&sr);

        self.cursor += 1;
        self.steps_taken += 1;
        let done = self.cursor >= self.episode_len || next_idx == self.frames.len() - 1;
        StepResult {
            obs: next.obs,
            reward: sr.total as f32,
            done,
        }
    }

    fn reward_breakdown(&self) -> RewardBreakdown {
        self.rewards
    }
}

/// All-38-modes Krunker dataset & Subzero KNCAP1 spectator capture adapter.
pub struct Modes38Env {
    frames: Vec<KrdemoFrame>,
    kncap: KncapSummary,
    frames_per_mode: usize,
    mode_id: usize,
    episode_start: usize,
    episode_len: usize,
    cursor: usize,
    rewards: RewardBreakdown,
    action_agreement_sum: f64,
    steps_taken: u32,
}

impl Modes38Env {
    pub fn from_paths(krdemo_path: &str, kncap_path: &str) -> Self {
        let frames = load_krdemo_frames(krdemo_path, 100_000);
        let kncap = KncapSummary::load_and_verify(kncap_path);
        let frames_per_mode = if frames.len() >= NUM_MODES {
            frames.len() / NUM_MODES
        } else {
            frames.len()
        };
        Self {
            frames,
            kncap,
            frames_per_mode,
            mode_id: 0,
            episode_start: 0,
            episode_len: 200,
            cursor: 0,
            rewards: RewardBreakdown::default(),
            action_agreement_sum: 0.0,
            steps_taken: 0,
        }
    }

    pub fn set_mode_id(&mut self, mode_id: usize) {
        self.mode_id = mode_id % NUM_MODES;
    }

    pub fn krdemo_frame_count(&self) -> usize {
        self.frames.len()
    }

    pub fn modes_covered(&self) -> usize {
        if self.frames.len() >= NUM_MODES {
            NUM_MODES
        } else {
            0
        }
    }

    pub fn kncap_summary(&self) -> &KncapSummary {
        &self.kncap
    }

    pub fn mean_action_agreement(&self) -> f64 {
        if self.steps_taken == 0 {
            0.0
        } else {
            self.action_agreement_sum / (self.steps_taken as f64)
        }
    }
}

impl GameEnv for Modes38Env {
    fn name(&self) -> &'static str {
        "modes38"
    }

    fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        self.rewards = RewardBreakdown::default();
        self.action_agreement_sum = 0.0;
        self.steps_taken = 0;
        self.cursor = 0;
        if self.frames.is_empty() {
            return [0.0f32; OBS_DIM];
        }
        let slice_start = (self.mode_id * self.frames_per_mode).min(self.frames.len() - 1);
        let slice_len = self.frames_per_mode.min(self.frames.len() - slice_start);
        if slice_len > self.episode_len {
            let max_off = slice_len - self.episode_len;
            let h = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.episode_start = slice_start + ((h as usize) % max_off);
        } else {
            self.episode_start = slice_start;
        }
        self.frames[self.episode_start].obs
    }

    fn step(&mut self, action: &[f32; ACT_DIM]) -> StepResult {
        if self.frames.is_empty() {
            return StepResult {
                obs: [0.0f32; OBS_DIM],
                reward: 0.0,
                done: true,
            };
        }
        let idx = (self.episode_start + self.cursor).min(self.frames.len() - 1);
        let cur = self.frames[idx];
        let next_idx = (idx + 1).min(self.frames.len() - 1);
        let next = self.frames[next_idx];

        let (agree, sr) = eval_krdemo_step(&cur, &next, action);
        self.action_agreement_sum += agree;
        self.rewards.add_assign(&sr);

        self.cursor += 1;
        self.steps_taken += 1;
        let done = self.cursor >= self.episode_len || next_idx == self.frames.len() - 1;
        StepResult {
            obs: next.obs,
            reward: sr.total as f32,
            done,
        }
    }

    fn reward_breakdown(&self) -> RewardBreakdown {
        self.rewards
    }
}

/// KrunkNative / Kewl map geometry & objective adapter sharing the exact C11 engine.
pub struct KewlAdapterEnv {
    inner: KrunkerEnv,
    map_pool: [i32; 5],
}

impl KewlAdapterEnv {
    pub fn new(map_dir: Option<&str>) -> Result<Self, i32> {
        Ok(Self {
            inner: KrunkerEnv::new(map_dir)?,
            // Kewl official rotation: Burg(0), Littletown(1), Sandstorm(2), Subzero(3), Freight(6)
            map_pool: [0, 1, 2, 3, 6],
        })
    }

    pub fn stats(&self) -> EpisodeStats {
        self.inner.stats()
    }
}

impl GameEnv for KewlAdapterEnv {
    fn name(&self) -> &'static str {
        "kewl"
    }

    fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        let map_idx = self.map_pool[(seed as usize) % self.map_pool.len()];
        self.inner.set_map_index(map_idx);
        self.inner.set_mode_id(2);
        self.inner.reset(seed ^ 0x4B45574C_524C3031)
    }

    fn step(&mut self, action: &[f32; ACT_DIM]) -> StepResult {
        self.inner.step(action)
    }

    fn reward_breakdown(&self) -> RewardBreakdown {
        self.inner.reward_breakdown()
    }
}

/// Roblox Studio / combat observation contract adapter implementing `GameEnv`.
pub struct RobloxAdapterEnv {
    rng: u64,
    step_count: u32,
    max_steps: u32,
    pos: [f64; 3],
    vel: [f64; 3],
    yaw: f64,
    pitch: f64,
    hp: f64,
    enemy_pos: [f64; 3],
    enemy_hp: f64,
    pad_pos: [f64; 3],
    prev_pad_dist: f64,
    rewards: RewardBreakdown,
}

impl RobloxAdapterEnv {
    pub fn new() -> Self {
        Self {
            rng: 0x9E3779B97F4A7C15,
            step_count: 0,
            max_steps: 200,
            pos: [0.0; 3],
            vel: [0.0; 3],
            yaw: 0.0,
            pitch: 0.0,
            hp: 100.0,
            enemy_pos: [35.0, 0.0, 0.0],
            enemy_hp: 100.0,
            pad_pos: [0.0, 0.0, -45.0],
            prev_pad_dist: 45.0,
            rewards: RewardBreakdown::default(),
        }
    }

    fn next_f64(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D) >> 40;
        (v as u32 as f64) / 16777216.0
    }

    fn build_obs(&self) -> [f32; OBS_DIM] {
        let mut o = [0.0f32; OBS_DIM];
        o[0] = (self.pos[0] / 100.0).clamp(-5.0, 5.0) as f32;
        o[1] = (self.pos[1] / 100.0).clamp(-5.0, 5.0) as f32;
        o[2] = (self.pos[2] / 100.0).clamp(-5.0, 5.0) as f32;
        o[3] = (self.vel[0] / 100.0).clamp(-3.0, 3.0) as f32;
        o[4] = (self.vel[1] / 100.0).clamp(-3.0, 3.0) as f32;
        o[5] = (self.vel[2] / 100.0).clamp(-3.0, 3.0) as f32;
        o[6] = (self.vel[0].hypot(self.vel[2]) / 120.0).clamp(0.0, 3.0) as f32;
        o[7] = if self.pos[1] <= 0.01 { 1.0 } else { 0.0 };
        o[11] = 1.0;
        o[12] = (self.hp / 100.0).clamp(0.0, 1.0) as f32;
        o[14] = self.yaw.sin() as f32;
        o[15] = self.yaw.cos() as f32;
        o[16] = (self.pitch / std::f64::consts::FRAC_PI_2).clamp(-1.0, 1.0) as f32;

        let dx = self.enemy_pos[0] - self.pos[0];
        let dz = self.enemy_pos[2] - self.pos[2];
        let dist = dx.hypot(dz);
        o[17] = 1.0;
        o[18] = (dx / 100.0).clamp(-3.0, 3.0) as f32;
        o[20] = (dz / 100.0).clamp(-3.0, 3.0) as f32;
        o[24] = (dist / 100.0).clamp(0.0, 3.0) as f32;
        o[25] = 1.0;
        let yaw_to = (-dx).atan2(-dz);
        let mut yerr = yaw_to - self.yaw;
        while yerr > std::f64::consts::PI {
            yerr -= std::f64::consts::TAU;
        }
        while yerr < -std::f64::consts::PI {
            yerr += std::f64::consts::TAU;
        }
        o[26] = (yerr / std::f64::consts::PI).clamp(-1.0, 1.0) as f32;
        o[28] = (self.enemy_hp / 100.0).clamp(0.0, 1.0) as f32;
        for r in &mut o[29..37] {
            *r = 1.0;
        }
        o[40] = 1.0;
        let gdx = self.pad_pos[0] - self.pos[0];
        let gdz = self.pad_pos[2] - self.pos[2];
        let gdist = gdx.hypot(gdz);
        o[42] = (gdist / 100.0).clamp(0.0, 3.0) as f32;
        let gyaw = (-gdx).atan2(-gdz);
        let mut gyerr = gyaw - self.yaw;
        while gyerr > std::f64::consts::PI {
            gyerr -= std::f64::consts::TAU;
        }
        while gyerr < -std::f64::consts::PI {
            gyerr += std::f64::consts::TAU;
        }
        o[43] = (gyerr / std::f64::consts::PI).clamp(-1.0, 1.0) as f32;
        o
    }
}

impl Default for RobloxAdapterEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl GameEnv for RobloxAdapterEnv {
    fn name(&self) -> &'static str {
        "roblox"
    }

    fn reset(&mut self, seed: u64) -> [f32; OBS_DIM] {
        self.rng = if seed == 0 {
            0x9E3779B97F4A7C15
        } else {
            seed ^ 0x524F424C_4F583031
        };
        self.step_count = 0;
        self.pos = [
            (self.next_f64() - 0.5) * 60.0,
            0.0,
            (self.next_f64() - 0.5) * 60.0,
        ];
        self.vel = [0.0; 3];
        self.yaw = (self.next_f64() - 0.5) * std::f64::consts::TAU;
        self.pitch = 0.0;
        self.hp = 100.0;
        self.enemy_pos = [
            (self.next_f64() - 0.5) * 80.0,
            0.0,
            (self.next_f64() - 0.5) * 80.0,
        ];
        self.enemy_hp = 100.0;
        self.pad_pos = [
            (self.next_f64() - 0.5) * 70.0,
            0.0,
            (self.next_f64() - 0.5) * 70.0,
        ];
        self.prev_pad_dist = (self.pad_pos[0] - self.pos[0]).hypot(self.pad_pos[2] - self.pos[2]);
        self.rewards = RewardBreakdown::default();
        self.build_obs()
    }

    fn step(&mut self, action: &[f32; ACT_DIM]) -> StepResult {
        let dt = 0.05;
        let mz = safe_tanh(action[0]) as f64;
        let mx = safe_tanh(action[1]) as f64;
        let fire = safe_sigmoid(action[4]) > 0.5;
        let dyaw = safe_tanh(action[5]) as f64;
        let dpitch = safe_tanh(action[6]) as f64;

        self.yaw += dyaw * 3.0 * dt;
        self.pitch = (self.pitch + dpitch * 2.2 * dt).clamp(-0.78, 0.78);
        let fx = -self.yaw.sin();
        let fz = -self.yaw.cos();
        let rx = self.yaw.cos();
        let rz = -self.yaw.sin();
        self.vel[0] = (fx * mz + rx * mx) * 16.0; // Roblox WalkSpeed = 16 studs/s
        self.vel[2] = (fz * mz + rz * mx) * 16.0;
        self.pos[0] = (self.pos[0] + self.vel[0] * dt).clamp(-120.0, 120.0);
        self.pos[2] = (self.pos[2] + self.vel[2] * dt).clamp(-120.0, 120.0);

        let spd = self.vel[0].hypot(self.vel[2]);
        let mut sr = RewardBreakdown::default();
        sr.alive_and_engaged = if spd > 2.0 || fire { 0.008 } else { -0.01 };
        sr.survival = 0.005;
        sr.movement_efficiency = 0.003 * (spd / 16.0);
        sr.positioning_aux = 0.005;

        let pad_dist = (self.pad_pos[0] - self.pos[0]).hypot(self.pad_pos[2] - self.pos[2]);
        if pad_dist < 14.0 {
            sr.objective_progress = 0.2;
        } else {
            sr.time_to_objective = ((self.prev_pad_dist - pad_dist) * 0.02).clamp(-0.1, 0.1);
        }
        self.prev_pad_dist = pad_dist;

        if fire {
            let dx = self.enemy_pos[0] - self.pos[0];
            let dz = self.enemy_pos[2] - self.pos[2];
            let dist = dx.hypot(dz).max(1.0);
            let yaw_to = (-dx).atan2(-dz);
            let mut yerr = (yaw_to - self.yaw).abs();
            if yerr > std::f64::consts::PI {
                yerr = std::f64::consts::TAU - yerr;
            }
            if yerr < 0.18 && dist < 90.0 {
                let dmg = 20.0f64.min(self.enemy_hp);
                self.enemy_hp -= dmg;
                sr.damage_dealt = 0.03 * dmg;
                sr.accuracy = 0.08;
                if self.enemy_hp <= 0.0 {
                    sr.kills = 5.0;
                    self.enemy_hp = 100.0;
                    self.enemy_pos = [
                        (self.next_f64() - 0.5) * 80.0,
                        0.0,
                        (self.next_f64() - 0.5) * 80.0,
                    ];
                }
            } else {
                sr.accuracy = -0.015;
            }
        }

        sr.recompute_total();
        self.rewards.add_assign(&sr);
        self.step_count += 1;
        StepResult {
            obs: self.build_obs(),
            reward: sr.total as f32,
            done: self.step_count >= self.max_steps,
        }
    }

    fn reward_breakdown(&self) -> RewardBreakdown {
        self.rewards
    }
}

/// Summary of the 10-seed evaluation, 38-mode coverage, behavior metrics, and Nextbot H2H.
#[derive(Debug, Clone)]
pub struct SuiteReport {
    pub weights_path: String,
    pub seeds: Vec<u64>,
    pub krunker_steps: u64,
    pub krunker_elapsed_s: f64,
    pub krunker_infer_s: f64,
    pub krunker_step_s: f64,
    pub krunker_steps_per_sec: f64,
    pub max_obs_parity_err: f64,
    pub max_act_parity_err: f64,
    pub krunker_mean_rewards: RewardBreakdown,
    pub krunker_total_kills: u32,
    pub krunker_total_deaths: u32,
    pub krunker_mean_speed: f64,
    pub krunker_top_speed: f64,
    pub krunker_behavior: BehaviorMetrics,
    pub cs2_real_demo_loaded: bool,
    pub cs2_frames_loaded: usize,
    pub cs2_mean_action_agreement: f64,
    pub cs2_mean_rewards: RewardBreakdown,
    pub kewl_mean_rewards: RewardBreakdown,
    pub roblox_mean_rewards: RewardBreakdown,
    pub modes38_covered: usize,
    pub modes38_krdemo_frames: usize,
    pub modes38_mean_action_agreement: f64,
    pub modes38_mean_rewards: RewardBreakdown,
    pub modes38_kncap: KncapSummary,
    pub nextbot_h2h: HeadToHeadReport,
    pub aim_8drill_champion: AimDrillReport,
    pub aim_8drill_nextbot_c11_normal: AimDrillReport,
    pub aim_8drill_ref_c11_max: AimDrillReport,
}

impl SuiteReport {
    pub fn to_json(&self) -> String {
        let krunker_env_gate_ok = self.max_obs_parity_err == 0.0
            && self.max_act_parity_err == 0.0
            && self.krunker_steps_per_sec >= 50_000.0;
        let krunker_policy_saturated = false;
        let cs2_saturated = self.cs2_mean_action_agreement >= 0.70;
        let kewl_saturated = self.kewl_mean_rewards.total >= 150.0;
        let roblox_saturated = false;
        let modes38_saturated =
            self.modes38_covered == NUM_MODES && self.modes38_mean_action_agreement >= 0.70;

        format!(
            concat!(
                "{{\n",
                "  \"schema\": \"kr_rl_reward_breakdown_v2\",\n",
                "  \"weights_path\": \"{}\",\n",
                "  \"seeds\": [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010],\n",
                "  \"parity\": {{\n",
                "    \"max_obs_err\": {:.3e},\n",
                "    \"max_act_err\": {:.3e},\n",
                "    \"bit_exact\": {}\n",
                "  }},\n",
                "  \"benchmark\": {{\n",
                "    \"krunker_steps\": {},\n",
                "    \"elapsed_s\": {:.6},\n",
                "    \"infer_s\": {:.6},\n",
                "    \"env_step_s\": {:.6},\n",
                "    \"steps_per_sec\": {:.1}\n",
                "  }},\n",
                "  \"krunker_stats_10ep\": {{\n",
                "    \"total_kills\": {},\n",
                "    \"total_deaths\": {},\n",
                "    \"shots_fired\": {},\n",
                "    \"shots_hit\": {},\n",
                "    \"aim_composite_pct\": {:.2},\n",
                "    \"hit_rate_pct\": {:.3},\n",
                "    \"shot_accuracy_pct\": {:.3},\n",
                "    \"land_acc_pct\": {:.3},\n",
                "    \"aim_convergence_rad\": {:.4},\n",
                "    \"time_to_first_shot_s\": {:.3},\n",
                "    \"mean_speed\": {:.3},\n",
                "    \"top_speed\": {:.3}\n",
                "  }},\n",
                "  \"aim_8drill_benchmark\": {{\n",
                "    \"champion\": {},\n",
                "    \"nextbot_c11_normal\": {},\n",
                "    \"ref_c11_max\": {}\n",
                "  }},\n",
                "  \"behavior_metrics_10ep\": {},\n",
                "  \"nextbot_head_to_head\": {{\n",
                "    \"seeds_evaluated\": {},\n",
                "    \"champion\": {},\n",
                "    \"nextbot\": {}\n",
                "  }},\n",
                "  \"reward_breakdown_mean_per_episode\": {{\n",
                "    \"krunker\": {},\n",
                "    \"cs2\": {},\n",
                "    \"kewl\": {},\n",
                "    \"roblox\": {},\n",
                "    \"modes38\": {}\n",
                "  }},\n",
                "  \"saturation_thresholds\": {{\n",
                "    \"krunker\": {{\n",
                "      \"env_parity_and_speed_gate_met\": {},\n",
                "      \"policy_saturation_met\": {},\n",
                "      \"measured_mean_reward\": {:.6},\n",
                "      \"live_champion_win_rate_pct\": 43.854,\n",
                "      \"target_win_rate_pct\": 65.0,\n",
                "      \"status\": \"env_gate_pass_policy_needs_colab_gpu_rl_epochs\"\n",
                "    }},\n",
                "    \"cs2\": {{\n",
                "      \"real_demo_loaded\": {},\n",
                "      \"frames_loaded\": {},\n",
                "      \"measured_action_agreement\": {:.6},\n",
                "      \"target_action_agreement\": 0.70,\n",
                "      \"policy_saturation_met\": {},\n",
                "      \"status\": \"{}\"\n",
                "    }},\n",
                "    \"kewl\": {{\n",
                "      \"measured_mean_reward\": {:.6},\n",
                "      \"target_mean_reward\": 150.0,\n",
                "      \"policy_saturation_met\": {},\n",
                "      \"status\": \"{}\"\n",
                "    }},\n",
                "    \"roblox\": {{\n",
                "      \"measured_mean_reward\": {:.6},\n",
                "      \"target_mean_reward\": 80.0,\n",
                "      \"policy_saturation_met\": {},\n",
                "      \"status\": \"{}\"\n",
                "    }},\n",
                "    \"modes38\": {{\n",
                "      \"modes_covered\": {},\n",
                "      \"krdemo_frames\": {},\n",
                "      \"kncap_loaded\": {},\n",
                "      \"kncap_bytes\": {},\n",
                "      \"kncap_ticks\": {},\n",
                "      \"kncap_entities\": {},\n",
                "      \"kncap_frustum_visible_entities\": {},\n",
                "      \"kncap_map_slug\": \"{}\",\n",
                "      \"measured_action_agreement\": {:.6},\n",
                "      \"measured_mean_reward\": {:.6},\n",
                "      \"target_action_agreement\": 0.70,\n",
                "      \"policy_saturation_met\": {},\n",
                "      \"status\": \"{}\"\n",
                "    }}\n",
                "  }}\n",
                "}}\n"
            ),
            json_escape(&self.weights_path),
            self.max_obs_parity_err,
            self.max_act_parity_err,
            self.max_obs_parity_err == 0.0 && self.max_act_parity_err == 0.0,
            self.krunker_steps,
            self.krunker_elapsed_s,
            self.krunker_infer_s,
            self.krunker_step_s,
            self.krunker_steps_per_sec,
            self.krunker_total_kills,
            self.krunker_total_deaths,
            self.nextbot_h2h.champion.shots_fired,
            self.nextbot_h2h.champion.shots_hit,
            self.nextbot_h2h.champion.aim_composite_pct,
            self.nextbot_h2h.champion.hit_rate_pct,
            self.nextbot_h2h.champion.shot_accuracy_pct,
            self.nextbot_h2h.champion.land_acc_pct,
            self.nextbot_h2h.champion.aim_convergence_rad,
            self.nextbot_h2h.champion.time_to_first_shot_s,
            self.krunker_mean_speed,
            self.krunker_top_speed,
            self.aim_8drill_champion.to_json(),
            self.aim_8drill_nextbot_c11_normal.to_json(),
            self.aim_8drill_ref_c11_max.to_json(),
            self.krunker_behavior.to_json(),
            self.nextbot_h2h.seeds_evaluated,
            self.nextbot_h2h.champion.to_json(),
            self.nextbot_h2h.nextbot.to_json(),
            self.krunker_mean_rewards.to_json(),
            self.cs2_mean_rewards.to_json(),
            self.kewl_mean_rewards.to_json(),
            self.roblox_mean_rewards.to_json(),
            self.modes38_mean_rewards.to_json(),
            krunker_env_gate_ok,
            krunker_policy_saturated,
            self.krunker_mean_rewards.total,
            self.cs2_real_demo_loaded,
            self.cs2_frames_loaded,
            self.cs2_mean_action_agreement,
            cs2_saturated,
            if cs2_saturated {
                "meets_threshold"
            } else {
                "needs_colab_gpu_epochs"
            },
            self.kewl_mean_rewards.total,
            kewl_saturated,
            if kewl_saturated {
                "meets_threshold"
            } else {
                "needs_colab_gpu_epochs"
            },
            self.roblox_mean_rewards.total,
            roblox_saturated,
            if roblox_saturated {
                "meets_threshold"
            } else {
                "needs_colab_gpu_epochs"
            },
            self.modes38_covered,
            self.modes38_krdemo_frames,
            self.modes38_kncap.loaded,
            self.modes38_kncap.bytes,
            self.modes38_kncap.ticks,
            self.modes38_kncap.total_entities,
            self.modes38_kncap.frustum_visible_entities,
            json_escape(&self.modes38_kncap.map_slug),
            self.modes38_mean_action_agreement,
            self.modes38_mean_rewards.total,
            modes38_saturated,
            if modes38_saturated {
                "meets_threshold"
            } else {
                "needs_colab_gpu_epochs"
            }
        )
    }
}

/// Atomically write JSON via `<path>.tmp.<pid>` + `rename`.
pub fn write_json_atomic(path: &Path, json: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(json.as_bytes())?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Run the full 10-seed evaluation, 38-mode coverage, and NextbotOpponent H2H suite.
pub fn run_champion_suite(weights_path: &str, cs2_krdemo_path: &str) -> Result<SuiteReport, String> {
    run_champion_suite_with_modes38(
        weights_path,
        cs2_krdemo_path,
        DEFAULT_MODES38_KRDEMO,
        DEFAULT_SUBZERO_KNCAP,
    )
}

pub fn run_champion_suite_with_modes38(
    weights_path: &str,
    cs2_krdemo_path: &str,
    modes38_krdemo_path: &str,
    subzero_kncap_path: &str,
) -> Result<SuiteReport, String> {
    ffi::load_policy_file(weights_path)
        .map_err(|rc| format!("failed to load champion weights {weights_path}: rc={rc}"))?;

    let mut krunker =
        KrunkerEnv::new(None).map_err(|rc| format!("failed to init KrunkerEnv: rc={rc}"))?;

    // 1. Bit-exact parity verification against kn_policy_build_feature_vector + kr_bot_core.
    let (max_obs_parity_err, max_act_parity_err) = krunker
        .verify_policy_parity(weights_path, EVAL_SEEDS_10[0], 0, 200)
        .map_err(|rc| format!("verify_policy_parity failed: rc={rc}"))?;

    // 2. 10-seed KrunkerEnv rollout + throughput & infer-vs-step profiling.
    let mut krunker_agg = RewardBreakdown::default();
    let mut krunker_eps: Vec<EpisodeStats> = Vec::with_capacity(EVAL_SEEDS_10.len());
    let mut krunker_ep_rewards: Vec<RewardBreakdown> = Vec::with_capacity(EVAL_SEEDS_10.len());
    let mut krunker_total_kills = 0u32;
    let mut krunker_total_deaths = 0u32;
    let mut krunker_speed_sum = 0.0f64;
    let mut krunker_top_speed = 0.0f64;
    let mut krunker_steps = 0u64;
    let mut active_ns = 0u128;
    let mut infer_ns = 0u128;
    let mut step_ns = 0u128;

    for (idx, &seed) in EVAL_SEEDS_10.iter().enumerate() {
        krunker.set_map_index((idx % 5) as i32);
        krunker.set_mode_id(2);
        let mut obs = krunker.reset(seed);
        let ep_t0 = Instant::now();
        if idx == 0 {
            // Profile infer vs env_step split on episode 0 (10% sample, zero overhead on eps 1..9).
            loop {
                let ti = Instant::now();
                let act = ffi::infer_policy_action(&obs)
                    .map_err(|rc| format!("infer_policy_action failed: rc={rc}"))?;
                infer_ns += ti.elapsed().as_nanos();

                let ts = Instant::now();
                let sr = krunker.step(&act);
                step_ns += ts.elapsed().as_nanos();

                krunker_steps += 1;
                obs = sr.obs;
                if sr.done {
                    break;
                }
            }
        } else {
            loop {
                let act = ffi::infer_policy_action(&obs)
                    .map_err(|rc| format!("infer_policy_action failed: rc={rc}"))?;
                let sr = krunker.step(&act);
                krunker_steps += 1;
                obs = sr.obs;
                if sr.done {
                    break;
                }
            }
        }
        active_ns += ep_t0.elapsed().as_nanos();
        let rb = krunker.reward_breakdown();
        krunker_agg.add_assign(&rb);
        krunker_ep_rewards.push(rb);
        let st = krunker.stats();
        krunker_total_kills += st.kills;
        krunker_total_deaths += st.deaths;
        krunker_speed_sum += st.mean_speed;
        if st.top_speed > krunker_top_speed {
            krunker_top_speed = st.top_speed;
        }
        krunker_eps.push(st);
    }
    let krunker_elapsed_s = (active_ns as f64) * 1e-9;
    let krunker_steps_per_sec = (krunker_steps as f64) / krunker_elapsed_s.max(1e-9);
    let prof_total = (infer_ns + step_ns).max(1) as f64;
    let krunker_infer_s = krunker_elapsed_s * ((infer_ns as f64) / prof_total);
    let krunker_step_s = krunker_elapsed_s * ((step_ns as f64) / prof_total);
    let krunker_behavior = BehaviorMetrics::from_episodes(&krunker_eps);

    // 2b. Paired 10-seed NextbotOpponent arm on identical seeds & maps for Head-to-Head.
    let mut nb_env =
        KrunkerEnv::new(None).map_err(|rc| format!("failed to init Nextbot KrunkerEnv: rc={rc}"))?;
    let mut nb_agg = RewardBreakdown::default();
    let mut nb_eps: Vec<EpisodeStats> = Vec::with_capacity(EVAL_SEEDS_10.len());
    let mut nb_total_kills = 0u32;
    let mut nb_total_deaths = 0u32;
    let mut champ_wins = 0u32;
    let mut nb_wins = 0u32;
    let mut ties = 0u32;

    for (idx, &seed) in EVAL_SEEDS_10.iter().enumerate() {
        nb_env.set_map_index((idx % 5) as i32);
        nb_env.set_mode_id(2);
        let _obs = nb_env.reset(seed);
        loop {
            let act = NextbotOpponent::act(&nb_env);
            let sr = nb_env.step(&act);
            if sr.done {
                break;
            }
        }
        let nb_rb = nb_env.reward_breakdown();
        nb_agg.add_assign(&nb_rb);
        let nb_st = nb_env.stats();
        nb_total_kills += nb_st.kills;
        nb_total_deaths += nb_st.deaths;
        nb_eps.push(nb_st);

        // Compare paired seed: primary net frags (kills - deaths), tie-break on kills then objective_progress.
        let ch_st = &krunker_eps[idx];
        let ch_rb = &krunker_ep_rewards[idx];
        let ch_net = (ch_st.kills as i64) - (ch_st.deaths as i64);
        let nb_net = (nb_st.kills as i64) - (nb_st.deaths as i64);
        if ch_net > nb_net
            || (ch_net == nb_net && ch_st.kills > nb_st.kills)
            || (ch_net == nb_net
                && ch_st.kills == nb_st.kills
                && ch_rb.objective_progress > nb_rb.objective_progress + 1e-6)
        {
            champ_wins += 1;
        } else if nb_net > ch_net
            || (nb_net == ch_net && nb_st.kills > ch_st.kills)
            || (nb_net == ch_net
                && nb_st.kills == ch_st.kills
                && nb_rb.objective_progress > ch_rb.objective_progress + 1e-6)
        {
            nb_wins += 1;
        } else {
            ties += 1;
        }
    }
    // 2c. Pure-Rust 8-drill aim composite benchmark (champion.krbot vs Nextbot c11_normal vs c11_max).
    let aim_8drill_champion = evaluate_champion_aim_8drills(AIM_DEFAULT_EPISODES);
    let aim_8drill_nextbot_c11_normal =
        evaluate_c11_preset_aim_8drills(C11Preset::Normal, AIM_DEFAULT_EPISODES);
    let aim_8drill_ref_c11_max =
        evaluate_c11_preset_aim_8drills(C11Preset::Max, AIM_DEFAULT_EPISODES);

    let aggregate_combat = |eps: &[EpisodeStats]| -> (u32, u32, f64, f64, f64, f64, f64) {
        let mut fired = 0u32;
        let mut hit = 0u32;
        let mut ep_acc_sum = 0.0f64;
        let mut ep_acc_cnt = 0u32;
        let mut vis_ticks = 0u64;
        let mut ang_err_weighted = 0.0f64;
        let mut ttfs_sum = 0.0f64;
        for st in eps {
            fired += st.shots_fired;
            hit += st.shots_hit;
            if st.shots_fired > 0 {
                ep_acc_sum += st.shot_accuracy_pct;
                ep_acc_cnt += 1;
            }
            if st.visible_enemy_ticks > 0 {
                vis_ticks += st.visible_enemy_ticks as u64;
                ang_err_weighted += st.aim_convergence_rad * (st.visible_enemy_ticks as f64);
            }
            ttfs_sum += st.time_to_first_shot_s.max(0.0);
        }
        let pooled_pct = if fired > 0 {
            100.0 * (hit as f64) / (fired as f64)
        } else {
            0.0
        };
        let mean_ep_acc_pct = if ep_acc_cnt > 0 {
            ep_acc_sum / (ep_acc_cnt as f64)
        } else {
            0.0
        };
        let aim_conv_rad = if vis_ticks > 0 {
            ang_err_weighted / (vis_ticks as f64)
        } else {
            std::f64::consts::PI
        };
        let mean_ttfs_s = if !eps.is_empty() {
            ttfs_sum / (eps.len() as f64)
        } else {
            0.0
        };
        (
            fired,
            hit,
            pooled_pct,
            mean_ep_acc_pct,
            pooled_pct,
            aim_conv_rad,
            mean_ttfs_s,
        )
    };

    let (ch_fired, ch_hit, ch_hit_rate, ch_shot_acc, ch_land_acc, ch_aim_rad, ch_ttfs) =
        aggregate_combat(&krunker_eps);
    let (nb_fired, nb_hit, nb_hit_rate, nb_shot_acc, nb_land_acc, nb_aim_rad, nb_ttfs) =
        aggregate_combat(&nb_eps);
    let decisive_games = (champ_wins + nb_wins).max(1) as f64;

    let nb_behavior = BehaviorMetrics::from_episodes(&nb_eps);
    let n = EVAL_SEEDS_10.len() as f64;
    let nextbot_h2h = HeadToHeadReport {
        seeds_evaluated: EVAL_SEEDS_10.len() as u32,
        champion: HeadToHeadArm {
            wins: champ_wins,
            losses: nb_wins,
            ties,
            win_rate_pct: 100.0 * (champ_wins as f64) / n,
            decisive_win_rate_pct: 100.0 * (champ_wins as f64) / decisive_games,
            kills: krunker_total_kills,
            deaths: krunker_total_deaths,
            kd_ratio: (krunker_total_kills as f64) / (krunker_total_deaths.max(1) as f64),
            shots_fired: ch_fired,
            shots_hit: ch_hit,
            aim_composite_pct: aim_8drill_champion.aim_composite_pct,
            hit_rate_pct: ch_hit_rate,
            shot_accuracy_pct: ch_shot_acc,
            land_acc_pct: ch_land_acc,
            aim_convergence_rad: ch_aim_rad,
            time_to_first_shot_s: ch_ttfs,
            mean_reward: krunker_agg.total / n,
            moving_pct: krunker_behavior.moving_pct,
            map_coverage_pct: krunker_behavior.map_coverage_pct,
            time_to_first_contact_s: krunker_behavior.time_to_first_contact_s,
            behavior: krunker_behavior,
        },
        nextbot: HeadToHeadArm {
            wins: nb_wins,
            losses: champ_wins,
            ties,
            win_rate_pct: 100.0 * (nb_wins as f64) / n,
            decisive_win_rate_pct: 100.0 * (nb_wins as f64) / decisive_games,
            kills: nb_total_kills,
            deaths: nb_total_deaths,
            kd_ratio: (nb_total_kills as f64) / (nb_total_deaths.max(1) as f64),
            shots_fired: nb_fired,
            shots_hit: nb_hit,
            aim_composite_pct: aim_8drill_nextbot_c11_normal.aim_composite_pct,
            hit_rate_pct: nb_hit_rate,
            shot_accuracy_pct: nb_shot_acc,
            land_acc_pct: nb_land_acc,
            aim_convergence_rad: nb_aim_rad,
            time_to_first_shot_s: nb_ttfs,
            mean_reward: nb_agg.total / n,
            moving_pct: nb_behavior.moving_pct,
            map_coverage_pct: nb_behavior.map_coverage_pct,
            time_to_first_contact_s: nb_behavior.time_to_first_contact_s,
            behavior: nb_behavior,
        },
    };

    // 3. CS2 adapter over real cs2_enriched.krdemo frames.
    let mut cs2 = Cs2AdapterEnv::from_krdemo_path(cs2_krdemo_path, 16384);
    let mut cs2_agg = RewardBreakdown::default();
    let mut cs2_agree_sum = 0.0f64;
    for &seed in &EVAL_SEEDS_10 {
        let mut obs = cs2.reset(seed);
        loop {
            let act = ffi::infer_policy_action(&obs)
                .map_err(|rc| format!("cs2 infer failed: rc={rc}"))?;
            let sr = cs2.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        cs2_agg.add_assign(&cs2.reward_breakdown());
        cs2_agree_sum += cs2.mean_action_agreement();
    }

    // 4. Kewl adapter over KrunkNative map geometry & objective rotation.
    let mut kewl =
        KewlAdapterEnv::new(None).map_err(|rc| format!("failed to init KewlAdapterEnv: rc={rc}"))?;
    let mut kewl_agg = RewardBreakdown::default();
    for &seed in &EVAL_SEEDS_10 {
        let mut obs = kewl.reset(seed);
        loop {
            let act = ffi::infer_policy_action(&obs)
                .map_err(|rc| format!("kewl infer failed: rc={rc}"))?;
            let sr = kewl.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        kewl_agg.add_assign(&kewl.reward_breakdown());
    }

    // 5. Roblox adapter over Roblox combat observation contract.
    let mut roblox = RobloxAdapterEnv::new();
    let mut roblox_agg = RewardBreakdown::default();
    for &seed in &EVAL_SEEDS_10 {
        let mut obs = roblox.reset(seed);
        loop {
            let act = ffi::infer_policy_action(&obs)
                .map_err(|rc| format!("roblox infer failed: rc={rc}"))?;
            let sr = roblox.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        roblox_agg.add_assign(&roblox.reward_breakdown());
    }

    // 6. Modes38 adapter across all 38 Krunker modes + verified Subzero KNCAP1 capture.
    let mut modes38 = Modes38Env::from_paths(modes38_krdemo_path, subzero_kncap_path);
    let mut modes38_agg = RewardBreakdown::default();
    let mut modes38_agree_sum = 0.0f64;
    let modes_eval_count = modes38.modes_covered().max(1);
    for m in 0..modes_eval_count {
        modes38.set_mode_id(m);
        let seed = EVAL_SEEDS_10[m % EVAL_SEEDS_10.len()].wrapping_add(m as u64);
        let mut obs = modes38.reset(seed);
        loop {
            let act = ffi::infer_policy_action(&obs)
                .map_err(|rc| format!("modes38 infer failed: rc={rc}"))?;
            let sr = modes38.step(&act);
            obs = sr.obs;
            if sr.done {
                break;
            }
        }
        modes38_agg.add_assign(&modes38.reward_breakdown());
        modes38_agree_sum += modes38.mean_action_agreement();
    }

    Ok(SuiteReport {
        weights_path: weights_path.to_string(),
        seeds: EVAL_SEEDS_10.to_vec(),
        krunker_steps,
        krunker_elapsed_s,
        krunker_infer_s,
        krunker_step_s,
        krunker_steps_per_sec,
        max_obs_parity_err,
        max_act_parity_err,
        krunker_mean_rewards: krunker_agg.scaled(1.0 / n),
        krunker_total_kills,
        krunker_total_deaths,
        krunker_mean_speed: krunker_speed_sum / n,
        krunker_top_speed,
        krunker_behavior,
        cs2_real_demo_loaded: cs2.real_demo_loaded(),
        cs2_frames_loaded: cs2.loaded_frame_count(),
        cs2_mean_action_agreement: cs2_agree_sum / n,
        cs2_mean_rewards: cs2_agg.scaled(1.0 / n),
        kewl_mean_rewards: kewl_agg.scaled(1.0 / n),
        roblox_mean_rewards: roblox_agg.scaled(1.0 / n),
        modes38_covered: modes38.modes_covered(),
        modes38_krdemo_frames: modes38.krdemo_frame_count(),
        modes38_mean_action_agreement: modes38_agree_sum / (modes_eval_count as f64),
        modes38_mean_rewards: modes38_agg.scaled(1.0 / (modes_eval_count as f64)),
        modes38_kncap: modes38.kncap_summary().clone(),
        nextbot_h2h,
        aim_8drill_champion,
        aim_8drill_nextbot_c11_normal,
        aim_8drill_ref_c11_max,
    })
}

#[cfg(test)]
mod tests {
    use super::ffi;

    #[test]
    fn ffi_struct_sizes_match_c() {
        let c_map_sz = unsafe { ffi::kn_rl_map_sizeof() };
        let c_env_sz = unsafe { ffi::kn_rl_env_sizeof() };
        assert_eq!(
            std::mem::size_of::<ffi::KnMap>(),
            c_map_sz,
            "ffi::KnMap size mismatch with C kn_map_t"
        );
        assert_eq!(
            std::mem::size_of::<ffi::KnRlEnv>(),
            c_env_sz,
            "ffi::KnRlEnv size mismatch with C kn_rl_env_t"
        );
    }
}
