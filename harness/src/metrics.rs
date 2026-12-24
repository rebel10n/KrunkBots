use kr_server::sim::PlayerSim;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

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
}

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
        }
    }

    pub fn record_tick(&mut self, tick: usize, p: &PlayerSim, strafe_right_input: f64) {
        self.total_ticks += 1;
        if !p.alive {
            self.was_alive = false;
            self.in_jump = false;
            self.pending_landing = None;
            self.last_takeoff_tick = None;
            self.last_land_tick = None;
            self.life_ticks = 0;
            return;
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
                let dwell_ticks = tick.saturating_sub(prev_land);
                let dwell_ms = (dwell_ticks as f64) * self.dt_ms;
                if dwell_ms <= 1500.0 {
                    let interval_ms = (tick.saturating_sub(prev_to) as f64) * self.dt_ms;
                    // Local ideal interval is landing - takeoff (0 extra dwell ticks).
                    let ideal_local_ms = (prev_land.saturating_sub(prev_to) as f64) * self.dt_ms;
                    let err_ms = (interval_ms - ideal_local_ms).abs();
                    self.jump_intervals_ms.push(interval_ms);
                    self.jump_interval_errors_ms.push(err_ms);

                    self.chained_hops_total += 1;
                    let late_hop = dwell_ms > self.dt_ms + 0.5;
                    let missed_slide = self.last_land_v_pre >= 60.0
                        && !self.last_land_had_slide
                        && self.last_land_min_speed < 0.95 * self.last_land_v_pre;
                    if late_hop || missed_slide {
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
    pub survivability_ratio: f64,
    pub mean_life_s: f64,
    pub kills: u32,
    pub deaths: u32,
    pub damage_dealt: i64,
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
        survivability_ratio,
        mean_life_s,
        kills: tracker.kills,
        deaths: tracker.deaths,
        damage_dealt: tracker.damage_dealt,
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
    }
}
