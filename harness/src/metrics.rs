use kr_server::sim::PlayerSim;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

/// Single authoritative jump-dwell imperfection window (matches python/trainer.py and docs/metrics_spec.md).
/// At 30 Hz (dt = 33.333 ms): 1 tick (33.33 ms) and 2 ticks (66.67 ms) are human-paced (not imperfect);
/// 0 ticks (0.00 ms, robotic instant-hop) and >= 3 ticks (>= 100.00 ms, late hop) are imperfect.
pub const IMPERFECTION_DWELL_MIN_MS: f64 = 15.0;
pub const IMPERFECTION_DWELL_MAX_MS: f64 = 85.0;

pub fn is_imperfect_jump_dwell(dwell_ms: f64) -> bool {
    dwell_ms < IMPERFECTION_DWELL_MIN_MS || dwell_ms > IMPERFECTION_DWELL_MAX_MS
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScoringScales {
    pub w_jump_w1: f64,
    pub w_strafe_w1: f64,
    pub w_speed_curve: f64,
    pub w_imperfection: f64,
    pub w_timing_err: f64,
    pub sigma_jump_ms: f64,
    pub sigma_strafe_deg: f64,
    pub sigma_speed_rel: f64,
    pub sigma_imp: f64,
    pub sigma_err_ms: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReferenceDistribution {
    pub reference_id: String,
    pub provisional: bool,
    pub created_date: String,
    pub tick_rate_hz: u32,
    pub class_index: i64,
    pub warning: String,
    pub ideal_flat_bhop_ms: f64,
    pub ref_jump_interval_error_ms: f64,
    pub ref_imperfection_rate: f64,
    pub jump_interval_ms_samples: Vec<f64>,
    pub strafe_angle_deg_samples: Vec<f64>,
    pub speed_curve_bins_1s_ups: Vec<f64>,
    pub scoring_scales: ScoringScales,
}

impl ReferenceDistribution {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read reference {}: {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse reference {}: {e}", path.display()))
    }
}

/// Exact 1D Wasserstein-1 (Earth Mover's Distance) between two empirical distributions.
pub fn wasserstein_1d(samples_a: &[f64], samples_b: &[f64]) -> f64 {
    if samples_a.is_empty() || samples_b.is_empty() {
        return f64::NAN;
    }
    let mut a: Vec<f64> = samples_a.iter().copied().filter(|v| v.is_finite()).collect();
    let mut b: Vec<f64> = samples_b.iter().copied().filter(|v| v.is_finite()).collect();
    if a.is_empty() || b.is_empty() {
        return f64::NAN;
    }
    a.sort_by(|x, y| x.total_cmp(y));
    b.sort_by(|x, y| x.total_cmp(y));

    let na = a.len() as f64;
    let nb = b.len() as f64;
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut cdf_a: f64 = 0.0;
    let mut cdf_b: f64 = 0.0;
    let mut prev_x = a[0].min(b[0]);
    let mut area = 0.0;

    while ia < a.len() || ib < b.len() {
        let next_x = match (a.get(ia), b.get(ib)) {
            (Some(&va), Some(&vb)) => va.min(vb),
            (Some(&va), None) => va,
            (None, Some(&vb)) => vb,
            (None, None) => break,
        };
        area += (cdf_a - cdf_b).abs() * (next_x - prev_x);
        while ia < a.len() && a[ia] <= next_x {
            ia += 1;
        }
        while ib < b.len() && b[ib] <= next_x {
            ib += 1;
        }
        cdf_a = (ia as f64) / na;
        cdf_b = (ib as f64) / nb;
        prev_x = next_x;
    }
    area
}

#[derive(Debug, Clone)]
struct PendingLanding {
    land_tick: usize,
    v_pre: f64,
    had_slide: bool,
    min_speed_after: f64,
    rejumped_within_150ms: bool,
    resolved: bool,
}

#[derive(Debug, Clone)]
pub struct EpisodeTracker {
    dt_s: f64,
    dt_ms: f64,
    total_ticks: usize,
    alive_ticks: usize,
    life_ticks: usize,
    was_alive: bool,
    was_grounded: bool,
    prev_yaw: f64,
    prev_hspeed: f64,

    // Active jump arc state
    in_jump: bool,
    takeoff_tick: usize,
    takeoff_x: f64,
    takeoff_y: f64,
    takeoff_z: f64,
    apex_y: f64,

    // Last completed jump state (for chained interval and ground dwell)
    last_takeoff_tick: Option<usize>,
    last_land_tick: Option<usize>,
    last_land_v_pre: f64,
    last_land_had_slide: bool,
    last_land_min_speed: f64,

    pending_landing: Option<PendingLanding>,

    // Collected raw samples
    pub jump_intervals_ms: Vec<f64>,
    pub jump_interval_errors_ms: Vec<f64>,
    pub strafe_angles_deg: Vec<f64>,
    pub strafe_turn_ticks: usize,
    pub strafe_aligned_ticks: usize,
    pub dist_per_jump_samples: Vec<f64>,
    pub apex_height_samples: Vec<f64>,
    pub speed_retention_samples: Vec<f64>,
    pub landings_total: usize,
    pub landings_controlled: usize,
    pub chained_hops_total: usize,
    pub chained_hops_imperfect: usize,
    pub top_speed_ups: f64,
    pub speed_bin_sum: [f64; 10],
    pub speed_bin_cnt: [usize; 10],
    pub kills: u32,
    pub deaths: u32,
    pub damage_dealt: i64,
    pub first_death_tick: Option<usize>,

    // Combat accuracy, contact, engagement, and team trade instrumentation.
    pub shots_fired: u32,
    pub shots_hit: u32,
    pub first_contact_tick: Option<usize>,
    pub engagements_total: u32,
    pub engagement_damage_sum: i64,
    engagement_active: bool,
    engagement_last_tick: usize,
    pub trade_eligible_events: u32,
    pub trade_kills: u32,
    pub objective_events: u32,
}

/// 3.0 s engagement gap timeout at 30 Hz (90 ticks).
pub const ENGAGEMENT_GAP_TICKS: usize = 90;

impl EpisodeTracker {
    pub fn new(dt_s: f64) -> Self {
        Self {
            dt_s,
            dt_ms: dt_s * 1000.0,
            total_ticks: 0,
            alive_ticks: 0,
            life_ticks: 0,
            was_alive: false,
            was_grounded: true,
            prev_yaw: 0.0,
            prev_hspeed: 0.0,
            in_jump: false,
            takeoff_tick: 0,
            takeoff_x: 0.0,
            takeoff_y: 0.0,
            takeoff_z: 0.0,
            apex_y: 0.0,
            last_takeoff_tick: None,
            last_land_tick: None,
            last_land_v_pre: 0.0,
            last_land_had_slide: false,
            last_land_min_speed: 0.0,
            pending_landing: None,
            jump_intervals_ms: Vec::new(),
            jump_interval_errors_ms: Vec::new(),
            strafe_angles_deg: Vec::new(),
            strafe_turn_ticks: 0,
            strafe_aligned_ticks: 0,
            dist_per_jump_samples: Vec::new(),
            apex_height_samples: Vec::new(),
            speed_retention_samples: Vec::new(),
            landings_total: 0,
            landings_controlled: 0,
            chained_hops_total: 0,
            chained_hops_imperfect: 0,
            top_speed_ups: 0.0,
            speed_bin_sum: [0.0; 10],
            speed_bin_cnt: [0; 10],
            kills: 0,
            deaths: 0,
            damage_dealt: 0,
            first_death_tick: None,
            shots_fired: 0,
            shots_hit: 0,
            first_contact_tick: None,
            engagements_total: 0,
            engagement_damage_sum: 0,
            engagement_active: false,
            engagement_last_tick: 0,
            trade_eligible_events: 0,
            trade_kills: 0,
            objective_events: 0,
        }
    }

    pub fn record_los_contact(&mut self, tick: usize) {
        if self.first_contact_tick.is_none() {
            self.first_contact_tick = Some(tick);
        }
    }

    pub fn record_shot(&mut self, tick: usize, hit: bool, damage: i32) {
        self.shots_fired += 1;
        if hit {
            self.shots_hit += 1;
            let dmg = i64::from(damage.max(0));
            if self.first_contact_tick.is_none() {
                self.first_contact_tick = Some(tick);
            }
            if !self.engagement_active || tick.saturating_sub(self.engagement_last_tick) > ENGAGEMENT_GAP_TICKS {
                self.engagements_total += 1;
                self.engagement_active = true;
            }
            self.engagement_last_tick = tick;
            self.engagement_damage_sum += dmg;
        }
    }

    pub fn record_damage_taken(&mut self, tick: usize) {
        if self.first_contact_tick.is_none() {
            self.first_contact_tick = Some(tick);
        }
        if !self.engagement_active || tick.saturating_sub(self.engagement_last_tick) > ENGAGEMENT_GAP_TICKS {
            self.engagements_total += 1;
            self.engagement_active = true;
        }
        self.engagement_last_tick = tick;
    }

    pub fn record_tick(&mut self, tick: usize, p: &PlayerSim, strafe_right_input: f64) {
        self.total_ticks += 1;
        if !p.alive {
            if self.was_alive && self.first_death_tick.is_none() {
                self.first_death_tick = Some(tick);
            }
            self.was_alive = false;
            self.in_jump = false;
            self.pending_landing = None;
            self.last_takeoff_tick = None;
            self.last_land_tick = None;
            self.engagement_active = false;
            self.life_ticks = 0;
            return;
        }
        if self.engagement_active && tick.saturating_sub(self.engagement_last_tick) > ENGAGEMENT_GAP_TICKS {
            self.engagement_active = false;
        }

        self.alive_ticks += 1;
        let hspeed = p.vel_x.hypot(p.vel_z);
        if hspeed > self.top_speed_ups {
            self.top_speed_ups = hspeed;
        }

        if !self.was_alive {
            self.was_alive = true;
            self.was_grounded = p.on_ground;
            self.prev_yaw = p.yaw;
            self.prev_hspeed = hspeed;
            self.life_ticks = 0;
            self.in_jump = false;
            self.pending_landing = None;
            self.last_takeoff_tick = None;
            self.last_land_tick = None;
            return;
        }

        // Speed retention over time bins (10 x 1.0 s since spawn).
        let life_s = (self.life_ticks as f64) * self.dt_s;
        let bin = (life_s.floor() as usize).min(9);
        if life_s < 10.0 {
            self.speed_bin_sum[bin] += hspeed;
            self.speed_bin_cnt[bin] += 1;
        }
        self.life_ticks += 1;

        // Track slide & speed during ground dwell after last landing.
        if p.on_ground && self.last_land_tick.is_some() {
            if p.slide_timer > 0.0 || p.crouching {
                self.last_land_had_slide = true;
            }
            if hspeed < self.last_land_min_speed {
                self.last_land_min_speed = hspeed;
            }
        }

        // Resolve pending landing after 3 ticks (~100 ms) or upon early re-jump.
        if let Some(mut pend) = self.pending_landing.take() {
            if p.slide_timer > 0.0 {
                pend.had_slide = true;
            }
            if hspeed < pend.min_speed_after {
                pend.min_speed_after = hspeed;
            }
            let elapsed_ticks = tick.saturating_sub(pend.land_tick);
            let elapsed_ms = (elapsed_ticks as f64) * self.dt_ms;
            let rejumped = self.was_grounded && !p.on_ground && p.vel_y > 10.0;
            if rejumped && elapsed_ms <= 150.0 {
                pend.rejumped_within_150ms = true;
            }
            if elapsed_ticks >= 3 || rejumped {
                let ratio = hspeed / pend.v_pre.max(1e-6);
                self.speed_retention_samples.push(ratio);
                self.landings_total += 1;
                let controlled = ratio >= 0.85
                    && pend.min_speed_after >= 15.0
                    && (pend.rejumped_within_150ms || pend.had_slide || elapsed_ms <= 150.0 && hspeed >= 0.85 * pend.v_pre);
                if controlled {
                    self.landings_controlled += 1;
                }
                pend.resolved = true;
            }
            if !pend.resolved {
                self.pending_landing = Some(pend);
            }
        }

        // Detect jump takeoff.
        let jumped_now = self.was_grounded && !p.on_ground && p.vel_y > 10.0;
        if jumped_now {
            if let (Some(prev_to), Some(prev_land)) = (self.last_takeoff_tick, self.last_land_tick) {
                // Subtract the 1-tick transition required by self.was_grounded so a robotic
                // HoldToHop jump on the very next tick after landing measures 0 idle dwell ticks (0.0 ms)
                // and triggers is_imperfect_jump_dwell(0.0).
                let raw_dwell_ticks = tick.saturating_sub(prev_land);
                let idle_dwell_ticks = raw_dwell_ticks.saturating_sub(1);
                let dwell_ms = (idle_dwell_ticks as f64) * self.dt_ms;
                if dwell_ms <= 1500.0 {
                    let interval_ms = (tick.saturating_sub(prev_to) as f64) * self.dt_ms;
                    // Local ideal interval is landing - takeoff (0 extra dwell ticks).
                    let ideal_local_ms = (prev_land.saturating_sub(prev_to) as f64) * self.dt_ms;
                    let err_ms = (interval_ms - ideal_local_ms).abs();
                    self.jump_intervals_ms.push(interval_ms);
                    self.jump_interval_errors_ms.push(err_ms);

                    self.chained_hops_total += 1;
                    let bad_dwell = is_imperfect_jump_dwell(dwell_ms);
                    let missed_slide = self.last_land_v_pre >= 60.0
                        && !self.last_land_had_slide
                        && self.last_land_min_speed < 0.95 * self.last_land_v_pre;
                    if bad_dwell || missed_slide {
                        self.chained_hops_imperfect += 1;
                    }
                }
            }
            self.in_jump = true;
            self.takeoff_tick = tick;
            self.takeoff_x = p.x;
            self.takeoff_y = p.y;
            self.takeoff_z = p.z;
            self.apex_y = p.y;
        }

        // Airborne tracking: apex and strafe angle fidelity.
        if !p.on_ground {
            if self.in_jump && p.y > self.apex_y {
                self.apex_y = p.y;
            }
            if hspeed >= 20.0 {
                let (sin_y, cos_y) = p.yaw.sin_cos();
                let look_x = -sin_y;
                let look_z = -cos_y;
                let vx_n = p.vel_x / hspeed;
                let vz_n = p.vel_z / hspeed;
                let dot = (look_x * vx_n + look_z * vz_n).clamp(-1.0, 1.0);
                let angle_deg = dot.acos() * (180.0 / PI);
                self.strafe_angles_deg.push(angle_deg);

                let yaw_delta = ((p.yaw - self.prev_yaw + PI).rem_euclid(2.0 * PI)) - PI;
                if yaw_delta.abs() > 0.002 && strafe_right_input.abs() > 0.1 {
                    self.strafe_turn_ticks += 1;
                    // Turning left (yaw_delta > 0) pairs with left strafe (right < 0) in Krunker coords.
                    let aligned = (yaw_delta > 0.0 && strafe_right_input < 0.0)
                        || (yaw_delta < 0.0 && strafe_right_input > 0.0);
                    if aligned {
                        self.strafe_aligned_ticks += 1;
                    }
                }
            }
        }

        // Detect landing.
        let landed_now = !self.was_grounded && p.on_ground;
        if landed_now && self.in_jump {
            let apex_h = (self.apex_y - self.takeoff_y).max(0.0);
            let dist = (p.x - self.takeoff_x).hypot(p.z - self.takeoff_z);
            self.apex_height_samples.push(apex_h);
            self.dist_per_jump_samples.push(dist);
            self.last_takeoff_tick = Some(self.takeoff_tick);
            self.last_land_tick = Some(tick);
            self.last_land_v_pre = self.prev_hspeed;
            self.last_land_had_slide = p.slide_timer > 0.0 || p.crouching;
            self.last_land_min_speed = hspeed;
            self.in_jump = false;

            if self.prev_hspeed >= 20.0 && apex_h >= 4.0 {
                self.pending_landing = Some(PendingLanding {
                    land_tick: tick,
                    v_pre: self.prev_hspeed,
                    had_slide: p.slide_timer > 0.0 || p.crouching,
                    min_speed_after: hspeed,
                    rejumped_within_150ms: false,
                    resolved: false,
                });
            }
        }

        self.was_grounded = p.on_ground;
        self.prev_yaw = p.yaw;
        self.prev_hspeed = hspeed;
    }

    pub fn merge_from(&mut self, other: &EpisodeTracker) {
        self.total_ticks += other.total_ticks;
        self.alive_ticks += other.alive_ticks;
        self.jump_intervals_ms.extend_from_slice(&other.jump_intervals_ms);
        self.jump_interval_errors_ms.extend_from_slice(&other.jump_interval_errors_ms);
        self.strafe_angles_deg.extend_from_slice(&other.strafe_angles_deg);
        self.strafe_turn_ticks += other.strafe_turn_ticks;
        self.strafe_aligned_ticks += other.strafe_aligned_ticks;
        self.dist_per_jump_samples.extend_from_slice(&other.dist_per_jump_samples);
        self.apex_height_samples.extend_from_slice(&other.apex_height_samples);
        self.speed_retention_samples.extend_from_slice(&other.speed_retention_samples);
        self.landings_total += other.landings_total;
        self.landings_controlled += other.landings_controlled;
        self.chained_hops_total += other.chained_hops_total;
        self.chained_hops_imperfect += other.chained_hops_imperfect;
        if other.top_speed_ups > self.top_speed_ups {
            self.top_speed_ups = other.top_speed_ups;
        }
        for i in 0..10 {
            self.speed_bin_sum[i] += other.speed_bin_sum[i];
            self.speed_bin_cnt[i] += other.speed_bin_cnt[i];
        }
        self.kills += other.kills;
        self.deaths += other.deaths;
        self.damage_dealt += other.damage_dealt;
        if let Some(ft) = other.first_death_tick {
            self.first_death_tick = Some(self.first_death_tick.map_or(ft, |cur| cur.min(ft)));
        }
        self.shots_fired += other.shots_fired;
        self.shots_hit += other.shots_hit;
        if let Some(fc) = other.first_contact_tick {
            self.first_contact_tick = Some(self.first_contact_tick.map_or(fc, |cur| cur.min(fc)));
        }
        self.engagements_total += other.engagements_total;
        self.engagement_damage_sum += other.engagement_damage_sum;
        self.trade_eligible_events += other.trade_eligible_events;
        self.trade_kills += other.trade_kills;
        self.objective_events += other.objective_events;
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputedMetrics {
    pub reference_id: String,
    pub reference_provisional: bool,
    pub jumps_completed: usize,
    pub chained_hops: usize,
    pub jump_interval_error_ms: f64,
    pub jump_interval_w1_ms: f64,
    pub strafe_angle_w1_deg: f64,
    pub strafe_alignment_rate: f64,
    pub speed_retention_ratio: f64,
    pub speed_curve_l1_rel: f64,
    pub speed_curve_rel_ratio: f64,
    pub dist_per_jump_u: f64,
    pub top_speed_ups: f64,
    pub apex_height_u: f64,
    pub landing_accuracy: f64,
    pub imperfection_rate: f64,
    pub imperfection_dev: f64,
    pub human_likeness_score: f64,
    pub movement_likeness_score: f64,
    pub movement_likeness_includes_combat: bool,
    pub combined_authenticity_score: f64,
    pub combined_authenticity_includes_combat: bool,
    pub objective_events: u32,
    pub imperfection_dwell_min_ms: f64,
    pub imperfection_dwell_max_ms: f64,
    pub survivability_ratio: f64,
    pub mean_life_s: f64,
    pub kills: u32,
    pub deaths: u32,
    pub damage_dealt: i64,
    pub damage_per_round: f64,
    pub kd_ratio: f64,
    pub time_to_first_death_s: f64,
    pub died_in_episode: bool,
    pub shots_fired: u32,
    pub shots_hit: u32,
    pub aim_accuracy: f64,
    pub time_to_first_contact_s: f64,
    pub contact_in_episode: bool,
    pub engagements_total: u32,
    pub damage_per_engagement: f64,
    pub trade_eligible_events: u32,
    pub trade_kills: u32,
    pub trade_rate: Option<f64>,
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / (xs.len() as f64)
    }
}

pub fn compute_metrics(tracker: &EpisodeTracker, reference: &ReferenceDistribution) -> ComputedMetrics {
    let jump_interval_error_ms = if tracker.jump_interval_errors_ms.is_empty() {
        reference.scoring_scales.sigma_err_ms * 5.0
    } else {
        mean(&tracker.jump_interval_errors_ms)
    };

    let jump_interval_w1_ms = if tracker.jump_intervals_ms.is_empty() {
        reference.scoring_scales.sigma_jump_ms * 5.0
    } else {
        wasserstein_1d(&tracker.jump_intervals_ms, &reference.jump_interval_ms_samples)
    };

    let strafe_angle_w1_deg = if tracker.strafe_angles_deg.is_empty() {
        reference.scoring_scales.sigma_strafe_deg * 4.0
    } else {
        wasserstein_1d(&tracker.strafe_angles_deg, &reference.strafe_angle_deg_samples)
    };

    let strafe_alignment_rate = if tracker.strafe_turn_ticks == 0 {
        0.0
    } else {
        (tracker.strafe_aligned_ticks as f64) / (tracker.strafe_turn_ticks as f64)
    };

    let speed_retention_ratio = mean(&tracker.speed_retention_samples);

    let mut curve_l1_sum = 0.0;
    let mut curve_rel_sum = 0.0;
    let mut curve_bins = 0usize;
    for (i, &v_ref) in reference.speed_curve_bins_1s_ups.iter().enumerate().take(10) {
        if tracker.speed_bin_cnt[i] > 0 {
            let v_bar = tracker.speed_bin_sum[i] / (tracker.speed_bin_cnt[i] as f64);
            let denom = v_ref.max(1.0);
            curve_l1_sum += (v_bar - v_ref).abs() / denom;
            curve_rel_sum += v_bar / denom;
            curve_bins += 1;
        }
    }
    let (speed_curve_l1_rel, speed_curve_rel_ratio) = if curve_bins == 0 {
        (1.0, 0.0)
    } else {
        (
            curve_l1_sum / (curve_bins as f64),
            curve_rel_sum / (curve_bins as f64),
        )
    };

    let dist_per_jump_u = mean(&tracker.dist_per_jump_samples);
    let apex_height_u = mean(&tracker.apex_height_samples);

    let landing_accuracy = if tracker.landings_total == 0 {
        0.0
    } else {
        (tracker.landings_controlled as f64) / (tracker.landings_total as f64)
    };

    let imperfection_rate = if tracker.chained_hops_total == 0 {
        1.0
    } else {
        (tracker.chained_hops_imperfect as f64) / (tracker.chained_hops_total as f64)
    };
    let imperfection_dev = (imperfection_rate - reference.ref_imperfection_rate).abs();

    let s = &reference.scoring_scales;
    let d_total = s.w_jump_w1 * (jump_interval_w1_ms / s.sigma_jump_ms)
        + s.w_strafe_w1 * (strafe_angle_w1_deg / s.sigma_strafe_deg)
        + s.w_speed_curve * (speed_curve_l1_rel / s.sigma_speed_rel)
        + s.w_imperfection * (imperfection_dev / s.sigma_imp)
        + s.w_timing_err * ((jump_interval_error_ms - reference.ref_jump_interval_error_ms).abs() / s.sigma_err_ms);
    let human_likeness_score = (-d_total).exp();

    let survivability_ratio = if tracker.total_ticks == 0 {
        0.0
    } else {
        (tracker.alive_ticks as f64) / (tracker.total_ticks as f64)
    };
    let total_alive_s = (tracker.alive_ticks as f64) * tracker.dt_s;
    let mean_life_s = total_alive_s / ((tracker.deaths + 1) as f64);

    let episode_duration_s = (tracker.total_ticks as f64) * tracker.dt_s;
    let (time_to_first_death_s, died_in_episode) = match tracker.first_death_tick {
        Some(ft) => ((ft as f64) * tracker.dt_s, true),
        None => (episode_duration_s, false),
    };
    let kd_ratio = (tracker.kills as f64) / (tracker.deaths.max(1) as f64);
    let aim_accuracy = if tracker.shots_fired == 0 {
        0.0
    } else {
        (tracker.shots_hit as f64) / (tracker.shots_fired as f64)
    };
    let (time_to_first_contact_s, contact_in_episode) = match tracker.first_contact_tick {
        Some(fc) => ((fc as f64) * tracker.dt_s, true),
        None => (episode_duration_s, false),
    };
    let damage_per_engagement = if tracker.engagements_total == 0 {
        0.0
    } else {
        (tracker.engagement_damage_sum as f64) / (tracker.engagements_total as f64)
    };
    let trade_rate = if tracker.trade_eligible_events == 0 {
        None
    } else {
        Some((tracker.trade_kills as f64) / (tracker.trade_eligible_events as f64))
    };

    // Separate combat-aware authenticity score (CAP-12).
    // Keeps movement_likeness_score pure movement; a do-nothing bot (0 shots, 0 damage)
    // receives combat_score = 0.0 and cannot hide behind survivability or reference match.
    let combat_score = if tracker.shots_fired == 0 && tracker.damage_dealt == 0 {
        0.0
    } else {
        let dmg_term = ((tracker.damage_dealt as f64) / 300.0).clamp(0.0, 1.0);
        let acc_term = aim_accuracy.clamp(0.0, 1.0);
        let surv_term = survivability_ratio.clamp(0.0, 1.0);
        0.45 * dmg_term + 0.35 * acc_term + 0.20 * surv_term
    };
    let combined_authenticity_score = 0.50 * human_likeness_score + 0.50 * combat_score;

    ComputedMetrics {
        reference_id: reference.reference_id.clone(),
        reference_provisional: reference.provisional,
        jumps_completed: tracker.dist_per_jump_samples.len(),
        chained_hops: tracker.chained_hops_total,
        jump_interval_error_ms,
        jump_interval_w1_ms,
        strafe_angle_w1_deg,
        strafe_alignment_rate,
        speed_retention_ratio,
        speed_curve_l1_rel,
        speed_curve_rel_ratio,
        dist_per_jump_u,
        top_speed_ups: tracker.top_speed_ups,
        apex_height_u,
        landing_accuracy,
        imperfection_rate,
        imperfection_dev,
        human_likeness_score,
        movement_likeness_score: human_likeness_score,
        movement_likeness_includes_combat: false,
        combined_authenticity_score,
        combined_authenticity_includes_combat: true,
        objective_events: tracker.objective_events,
        imperfection_dwell_min_ms: IMPERFECTION_DWELL_MIN_MS,
        imperfection_dwell_max_ms: IMPERFECTION_DWELL_MAX_MS,
        survivability_ratio,
        mean_life_s,
        kills: tracker.kills,
        deaths: tracker.deaths,
        damage_dealt: tracker.damage_dealt,
        damage_per_round: tracker.damage_dealt as f64,
        kd_ratio,
        time_to_first_death_s,
        died_in_episode,
        shots_fired: tracker.shots_fired,
        shots_hit: tracker.shots_hit,
        aim_accuracy,
        time_to_first_contact_s,
        contact_in_episode,
        engagements_total: tracker.engagements_total,
        damage_per_engagement,
        trade_eligible_events: tracker.trade_eligible_events,
        trade_kills: tracker.trade_kills,
        trade_rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasserstein_zero_for_identical_and_exact_for_shift() {
        let a = vec![10.0, 20.0, 30.0];
        let b = vec![10.0, 20.0, 30.0];
        assert!((wasserstein_1d(&a, &b)).abs() < 1e-9);

        let c = vec![15.0, 25.0, 35.0];
        assert!((wasserstein_1d(&a, &c) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn human_likeness_is_one_on_exact_reference_match() {
        let ref_dist = ReferenceDistribution {
            reference_id: "test".into(),
            provisional: true,
            created_date: "2026-12-24".into(),
            tick_rate_hz: 30,
            class_index: 0,
            warning: String::new(),
            ideal_flat_bhop_ms: 966.6667,
            ref_jump_interval_error_ms: 50.0,
            ref_imperfection_rate: 0.20,
            jump_interval_ms_samples: vec![966.7, 1000.0, 1033.3, 1066.7, 1100.0],
            strafe_angle_deg_samples: vec![10.0, 20.0, 30.0, 40.0],
            speed_curve_bins_1s_ups: vec![70.0, 100.0, 120.0, 130.0, 140.0, 145.0, 150.0, 150.0, 150.0, 150.0],
            scoring_scales: ScoringScales {
                w_jump_w1: 0.30,
                w_strafe_w1: 0.20,
                w_speed_curve: 0.20,
                w_imperfection: 0.15,
                w_timing_err: 0.15,
                sigma_jump_ms: 120.0,
                sigma_strafe_deg: 25.0,
                sigma_speed_rel: 0.35,
                sigma_imp: 0.20,
                sigma_err_ms: 100.0,
            },
        };

        let mut tr = EpisodeTracker::new(1.0 / 30.0);
        tr.jump_intervals_ms = ref_dist.jump_interval_ms_samples.clone();
        tr.jump_interval_errors_ms = vec![50.0; 5];
        tr.strafe_angles_deg = ref_dist.strafe_angle_deg_samples.clone();
        tr.chained_hops_total = 10;
        tr.chained_hops_imperfect = 2; // 0.20 == ref_imperfection_rate
        for (i, &v) in ref_dist.speed_curve_bins_1s_ups.iter().enumerate() {
            tr.speed_bin_sum[i] = v;
            tr.speed_bin_cnt[i] = 1;
        }
        let m = compute_metrics(&tr, &ref_dist);
        assert!((m.human_likeness_score - 1.0).abs() < 1e-9, "got {}", m.human_likeness_score);
        assert!(!m.movement_likeness_includes_combat);
        assert!(m.combined_authenticity_includes_combat);
        // Do-nothing bot (0 shots, 0 damage) scores 0.50 on combined_authenticity_score despite 1.0 movement match.
        assert!((m.combined_authenticity_score - 0.50).abs() < 1e-9, "got {}", m.combined_authenticity_score);
    }

    #[test]
    fn imperfection_dwell_matches_trainer_at_30hz() {
        let dt_ms = 1000.0 / 30.0;
        assert!(is_imperfect_jump_dwell(0.0 * dt_ms)); // 0 ticks = robotic instant-hop
        assert!(!is_imperfect_jump_dwell(1.0 * dt_ms)); // 1 tick = 33.33 ms = human-paced
        assert!(!is_imperfect_jump_dwell(2.0 * dt_ms)); // 2 ticks = 66.67 ms = human-paced
        assert!(is_imperfect_jump_dwell(3.0 * dt_ms)); // 3 ticks = 100.00 ms = late hop
        assert!(is_imperfect_jump_dwell(5.0 * dt_ms)); // 5 ticks = 166.67 ms = late hop
    }

    #[test]
    fn instant_hop_triggers_imperfect_dwell_in_tracker() {
        use kr_server::sim::PlayerSim;
        let dt_s = 1.0 / 30.0;
        let mut tr = EpisodeTracker::new(dt_s);
        let mut p = PlayerSim::new_with_yaw(1, "hop".into(), 1, [0.0, 0.0, 0.0], 0.0);
        p.alive = true;
        // Tick 0: grounded init
        p.on_ground = true;
        tr.record_tick(0, &p, 0.0);
        // Tick 1: takeoff 1
        p.on_ground = false;
        p.vel_y = 30.0;
        tr.record_tick(1, &p, 0.0);
        // Tick 2: land 1
        p.on_ground = true;
        p.vel_y = 0.0;
        tr.record_tick(2, &p, 0.0);
        // Tick 3: robotic instant re-jump (0 idle grounded ticks after landing tick 2)
        p.on_ground = false;
        p.vel_y = 30.0;
        tr.record_tick(3, &p, 0.0);
        assert_eq!(tr.chained_hops_total, 1);
        assert_eq!(tr.chained_hops_imperfect, 1);
    }

    #[test]
    fn combat_accuracy_contact_and_engagement_tracking() {
        let mut tr = EpisodeTracker::new(1.0 / 30.0);
        tr.record_los_contact(15);
        tr.record_shot(20, true, 30);
        tr.record_shot(25, false, 0);
        tr.record_shot(30, true, 40);
        // Gap > 90 ticks opens a second engagement.
        tr.record_shot(150, true, 25);
        tr.record_shot(155, false, 0);
        assert_eq!(tr.shots_fired, 5);
        assert_eq!(tr.shots_hit, 3);
        assert_eq!(tr.first_contact_tick, Some(15));
        assert_eq!(tr.engagements_total, 2);
        assert_eq!(tr.engagement_damage_sum, 95);
        assert_eq!(tr.trade_eligible_events, 0);
    }
}
