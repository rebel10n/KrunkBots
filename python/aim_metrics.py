#!/usr/bin/env python3
"""Canonical aim metric computation library (Aim Metrics Spec v1.0.0).

Implements the exact formulas, warmup exclusion, reset rules, mid-sample target
death handling, and anti-cheat-aim invariant checks documented in:
  - /home/dev/src/krunkbots/docs/metrics_spec.md (Section 5, v1.0.0)
  - /home/dev/src/krunkbots/docs/aim_curriculum.md

Pure Python 3 standard library (zero external dependencies, deterministic).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

AIM_METRICS_SPEC_VERSION = "1.0.0"

# Canonical 30 Hz server tick constants matching kr-server/src/protocol.rs:29
TICK_RATE_HZ = 30.0
DT_S = 1.0 / TICK_RATE_HZ
DT_MS = 1000.0 / TICK_RATE_HZ

# Warmup and sample window rules (Section 5.1 of metrics_spec.md)
WARMUP_TICKS = 15  # 500 ms at 30 Hz excluded from steady-state tracking/pre-aim
MIN_TRACK_TICKS = 6  # 200 ms minimum continuous visible segment for tracking RMS
HITBOX_HALF_WIDTH_U = 4.0  # Krunker player torso half-width (u)
HITBOX_HALF_HEIGHT_U = 6.5  # Krunker player torso/head half-height (u)
MIN_ANGULAR_RADIUS_DEG = 1.2  # Minimum angular hitbox radius clamp at long range
MAX_ANGULAR_RADIUS_DEG = 18.0  # Maximum angular hitbox radius clamp at point-blank

# Detection thresholds
REST_SPEED_DEG_S = 15.0  # Crosshair considered at rest below 15 deg/s
REACTION_DEFLECT_DEG = 1.0  # Minimum deliberate aim deflection (deg)
SETTLE_HOLD_TICKS = 2  # Consecutive on-target ticks required to count as settled
OVERSHOOT_MIN_DEG = 0.75  # Minimum past-target crossing (deg) to count as overshoot

# Anti-cheat-aim human envelope bounds (Section 6 of aim_curriculum.md)
HUMAN_MIN_REACTION_MS = 150.0  # 5 ticks at 30 Hz
HUMAN_MAX_YAW_SPEED_DEG_S = 900.0  # Max sustained 1-tick yaw speed for human flicks
HUMAN_MAX_PITCH_SPEED_DEG_S = 600.0  # Max sustained 1-tick pitch speed (closes C11-08)
HUMAN_MIN_TRACK_RMS_DEG = 0.35  # Floor preventing zero-error aimlock bots


def wrap_pi(angle_rad: float) -> float:
    return ((angle_rad + math.pi) % (2.0 * math.pi)) - math.pi


def rad_to_deg(rad: float) -> float:
    return rad * (180.0 / math.pi)


def deg_to_rad(deg: float) -> float:
    return deg * (math.pi / 180.0)


def target_angular_radius_deg(distance_u: float) -> float:
    """Angular half-width of a Krunker player hitbox at distance_u (degrees)."""
    d = max(distance_u, 1.0)
    r_deg = rad_to_deg(math.atan2(HITBOX_HALF_WIDTH_U, d))
    return max(MIN_ANGULAR_RADIUS_DEG, min(MAX_ANGULAR_RADIUS_DEG, r_deg))


@dataclass
class AimTickSample:
    """Single 30 Hz tick sample recorded by an aim drill or harness episode."""

    tick: int
    bot_yaw: float  # radians
    bot_pitch: float  # radians
    recoil_pitch: float  # radians (recoil_anim_y * recoil_mlt)
    fired: bool
    hit: bool
    headshot: bool = False
    target_id: int = -1  # -1 if no perceived target
    target_perceived: bool = False  # True iff bot_sense perceives target (FOV+LOS)
    target_alive: bool = False
    target_killed_this_tick: bool = False
    target_dist_u: float = 100.0
    true_yaw: float = 0.0  # radians to target aim point
    true_pitch: float = 0.0  # radians to target aim point
    target_speed_u_s: float = 0.0  # target lateral speed (u/s)
    corner_yaw: Optional[float] = None  # expected peek angle yaw (rad) for pre-aim drills
    corner_pitch: Optional[float] = None  # expected peek angle pitch (rad)


@dataclass
class MetricSummary:
    """Mean, standard deviation, median, p95, and 95% normal CI for a scalar metric."""

    n: int
    mean: Optional[float]
    std: Optional[float]
    median: Optional[float]
    p95: Optional[float]
    ci95_low: Optional[float]
    ci95_high: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n,
            "mean": None if self.mean is None else round(self.mean, 4),
            "std": None if self.std is None else round(self.std, 4),
            "median": None if self.median is None else round(self.median, 4),
            "p95": None if self.p95 is None else round(self.p95, 4),
            "ci95_low": None if self.ci95_low is None else round(self.ci95_low, 4),
            "ci95_high": None if self.ci95_high is None else round(self.ci95_high, 4),
        }


def summarize(values: Sequence[float]) -> MetricSummary:
    n = len(values)
    if n == 0:
        return MetricSummary(0, None, None, None, None, None, None)
    xs = sorted(float(v) for v in values)
    mean = sum(xs) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in xs) / (n - 1)
        std = math.sqrt(var)
        half = 1.96 * std / math.sqrt(n)
    else:
        std = 0.0
        half = 0.0
    mid = n // 2
    median = xs[mid] if (n % 2 == 1) else 0.5 * (xs[mid - 1] + xs[mid])
    p95_idx = min(n - 1, int(math.floor(0.95 * (n - 1))))
    p95 = xs[p95_idx]
    return MetricSummary(
        n=n,
        mean=mean,
        std=std,
        median=median,
        p95=p95,
        ci95_low=mean - half,
        ci95_high=mean + half,
    )


def effective_errors_deg(s: AimTickSample) -> Tuple[float, float, float]:
    """Return (yaw_err_deg, pitch_err_deg, combined_err_deg) including recoil climb."""
    eyaw = rad_to_deg(wrap_pi(s.true_yaw - s.bot_yaw))
    epitch = rad_to_deg(s.true_pitch - (s.bot_pitch + s.recoil_pitch))
    ecomb = math.hypot(eyaw, epitch)
    return eyaw, epitch, ecomb


def raw_errors_deg(s: AimTickSample) -> Tuple[float, float, float]:
    """Return (yaw_err_deg, pitch_err_deg, combined_err_deg) excluding recoil climb."""
    eyaw = rad_to_deg(wrap_pi(s.true_yaw - s.bot_yaw))
    epitch = rad_to_deg(s.true_pitch - s.bot_pitch)
    ecomb = math.hypot(eyaw, epitch)
    return eyaw, epitch, ecomb


@dataclass
class AimMetricsReport:
    """Decomposed aim metrics computed across a sequence of drill episodes."""

    spec_version: str = AIM_METRICS_SPEC_VERSION
    shots_fired: int = 0
    shots_hit: int = 0
    headshots: int = 0
    aim_accuracy: float = 0.0
    headshot_rate: float = 0.0
    target_acquisition_ms: MetricSummary = field(default_factory=lambda: summarize([]))
    flick_time_ms: MetricSummary = field(default_factory=lambda: summarize([]))
    tracking_rms_deg: MetricSummary = field(default_factory=lambda: summarize([]))
    tracking_time_on_target: MetricSummary = field(default_factory=lambda: summarize([]))
    reaction_latency_ms: MetricSummary = field(default_factory=lambda: summarize([]))
    peak_yaw_speed_deg_s: MetricSummary = field(default_factory=lambda: summarize([]))
    peak_pitch_speed_deg_s: MetricSummary = field(default_factory=lambda: summarize([]))
    overshoot_rate: float = 0.0
    overshoot_mag_deg: MetricSummary = field(default_factory=lambda: summarize([]))
    recoil_comp_error_deg: MetricSummary = field(default_factory=lambda: summarize([]))
    preaim_error_deg: MetricSummary = field(default_factory=lambda: summarize([]))
    aim_recovery_ms: MetricSummary = field(default_factory=lambda: summarize([]))
    target_transfer_ms: MetricSummary = field(default_factory=lambda: summarize([]))
    censored_events: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "shots_fired": self.shots_fired,
            "shots_hit": self.shots_hit,
            "headshots": self.headshots,
            "aim_accuracy": round(self.aim_accuracy, 4),
            "headshot_rate": round(self.headshot_rate, 4),
            "target_acquisition_ms": self.target_acquisition_ms.to_dict(),
            "flick_time_ms": self.flick_time_ms.to_dict(),
            "tracking_rms_deg": self.tracking_rms_deg.to_dict(),
            "tracking_time_on_target": self.tracking_time_on_target.to_dict(),
            "reaction_latency_ms": self.reaction_latency_ms.to_dict(),
            "peak_yaw_speed_deg_s": self.peak_yaw_speed_deg_s.to_dict(),
            "peak_pitch_speed_deg_s": self.peak_pitch_speed_deg_s.to_dict(),
            "overshoot_rate": round(self.overshoot_rate, 4),
            "overshoot_mag_deg": self.overshoot_mag_deg.to_dict(),
            "recoil_comp_error_deg": self.recoil_comp_error_deg.to_dict(),
            "preaim_error_deg": self.preaim_error_deg.to_dict(),
            "aim_recovery_ms": self.aim_recovery_ms.to_dict(),
            "target_transfer_ms": self.target_transfer_ms.to_dict(),
            "censored_events": self.censored_events,
        }


def compute_aim_metrics(
    episodes: Sequence[Sequence[AimTickSample]],
    warmup_ticks: int = WARMUP_TICKS,
) -> AimMetricsReport:
    """Compute all decomposed aim metrics over one or more 30 Hz tick episodes.

    Reset and mid-sample death rules (metrics_spec.md Section 5.1):
    - Warmup exclusion: ticks < warmup_ticks are excluded from steady-state
      tracking and pre-aim averages, while still updating previous-tick angles.
    - Mid-sample target death: if a target dies before an acquisition/flick/
      recovery event finishes, that incomplete event is right-censored
      (counted in `censored_events`, excluded from the completed-event mean).
      For tracking segments, ticks up to and including the tick before death
      are retained if the segment length >= MIN_TRACK_TICKS (6 ticks / 200 ms).
    """
    shots_fired = 0
    shots_hit = 0
    headshots = 0

    acq_ms_vals: List[float] = []
    flick_ms_vals: List[float] = []
    track_rms_vals: List[float] = []
    track_tot_vals: List[float] = []
    react_ms_vals: List[float] = []
    peak_yaw_vals: List[float] = []
    peak_pitch_vals: List[float] = []
    overshoot_trials = 0
    overshoot_hits = 0
    overshoot_mags: List[float] = []
    recoil_err_vals: List[float] = []
    preaim_err_vals: List[float] = []
    recovery_ms_vals: List[float] = []
    transfer_ms_vals: List[float] = []
    censored_events = 0

    for ep in episodes:
        if not ep:
            continue

        # Per-episode state
        prev_yaw = ep[0].bot_yaw
        prev_pitch = ep[0].bot_pitch
        prev_target_id = -1
        prev_perceived = False

        # Event state machines
        acq_active = False
        acq_start_tick = 0
        acq_from_rest = False
        acq_init_sign_yaw = 0.0
        acq_init_err_deg = 0.0
        acq_settled_streak = 0
        acq_reacted = False
        acq_overshot = False
        acq_max_overshoot_deg = 0.0
        acq_peak_yaw_vel = 0.0
        acq_peak_pitch_vel = 0.0

        # Tracking segment accumulator
        seg_sq_errs: List[float] = []
        seg_on_target = 0
        seg_peak_yaw_vel = 0.0
        seg_peak_pitch_vel = 0.0

        # Spray / recoil burst counter
        burst_shots_in_row = 0

        # Aim recovery state (after a miss while target perceived)
        miss_active = False
        miss_tick = 0
        miss_target_id = -1

        # Cross-target transfer state (after kill of target A, waiting for hit on target B)
        transfer_active = False
        transfer_kill_tick = 0
        transfer_killed_id = -1

        def flush_tracking_segment() -> None:
            nonlocal seg_sq_errs, seg_on_target, seg_peak_yaw_vel, seg_peak_pitch_vel
            if len(seg_sq_errs) >= MIN_TRACK_TICKS:
                rms = math.sqrt(sum(seg_sq_errs) / len(seg_sq_errs))
                track_rms_vals.append(rms)
                track_tot_vals.append(seg_on_target / len(seg_sq_errs))
                peak_yaw_vals.append(seg_peak_yaw_vel)
                peak_pitch_vals.append(seg_peak_pitch_vel)
            seg_sq_errs = []
            seg_on_target = 0
            seg_peak_yaw_vel = 0.0
            seg_peak_pitch_vel = 0.0

        def close_acquisition(completed: bool, end_tick: int) -> None:
            nonlocal acq_active, overshoot_trials, overshoot_hits, censored_events
            if not acq_active:
                return
            if completed:
                elapsed_ms = (end_tick - acq_start_tick) * DT_MS
                acq_ms_vals.append(elapsed_ms)
                if acq_from_rest:
                    flick_ms_vals.append(elapsed_ms)
                if acq_init_err_deg >= 5.0:
                    overshoot_trials += 1
                    if acq_overshot:
                        overshoot_hits += 1
                        overshoot_mags.append(acq_max_overshoot_deg)
                peak_yaw_vals.append(acq_peak_yaw_vel)
                peak_pitch_vals.append(acq_peak_pitch_vel)
            else:
                censored_events += 1
            acq_active = False

        for idx, s in enumerate(ep):
            # Angular velocities on this tick (deg/s)
            if idx == 0:
                yaw_vel_deg_s = 0.0
                pitch_vel_deg_s = 0.0
            else:
                yaw_vel_deg_s = abs(rad_to_deg(wrap_pi(s.bot_yaw - prev_yaw))) / DT_S
                pitch_vel_deg_s = abs(rad_to_deg(s.bot_pitch - prev_pitch)) / DT_S
            comb_vel_deg_s = math.hypot(yaw_vel_deg_s, pitch_vel_deg_s)

            # Shot accounting (always counted after warmup=0 for drill episodes)
            if s.fired:
                shots_fired += 1
                burst_shots_in_row += 1
                if s.hit:
                    shots_hit += 1
                    if s.headshot:
                        headshots += 1
            else:
                if burst_shots_in_row > 0 and s.recoil_pitch < 1e-4:
                    burst_shots_in_row = 0

            # Pre-aim placement: measured when corner_yaw is defined and target is NOT yet perceived
            if (
                s.tick >= warmup_ticks
                and s.corner_yaw is not None
                and not s.target_perceived
            ):
                cy_err = rad_to_deg(wrap_pi(s.corner_yaw - s.bot_yaw))
                cp_err = (
                    rad_to_deg(s.corner_pitch - s.bot_pitch)
                    if s.corner_pitch is not None
                    else 0.0
                )
                preaim_err_vals.append(math.hypot(cy_err, cp_err))

            # Target perception / identity transitions
            new_target = (
                s.target_perceived
                and s.target_alive
                and (not prev_perceived or s.target_id != prev_target_id)
            )
            lost_target = prev_perceived and (
                not s.target_perceived or not s.target_alive or s.target_id != prev_target_id
            )

            if lost_target:
                flush_tracking_segment()
                if acq_active:
                    close_acquisition(completed=False, end_tick=s.tick)
                if miss_active and s.target_id != miss_target_id:
                    censored_events += 1
                    miss_active = False

            if new_target:
                eyaw_r, epitch_r, ecomb_r = raw_errors_deg(s)
                rad_deg = target_angular_radius_deg(s.target_dist_u)
                if ecomb_r > rad_deg:
                    acq_active = True
                    acq_start_tick = s.tick
                    acq_from_rest = comb_vel_deg_s <= REST_SPEED_DEG_S
                    acq_init_sign_yaw = 1.0 if eyaw_r >= 0.0 else -1.0
                    acq_init_err_deg = ecomb_r
                    acq_settled_streak = 0
                    acq_reacted = False
                    acq_overshot = False
                    acq_max_overshoot_deg = 0.0
                    acq_peak_yaw_vel = yaw_vel_deg_s
                    acq_peak_pitch_vel = pitch_vel_deg_s
                else:
                    # Target appeared already under crosshair: record 0 ms reaction on first shot
                    acq_active = False

            # Active perceived target processing
            if s.target_perceived and s.target_alive:
                eyaw_e, epitch_e, ecomb_e = effective_errors_deg(s)
                eyaw_r, epitch_r, ecomb_r = raw_errors_deg(s)
                rad_deg = target_angular_radius_deg(s.target_dist_u)
                on_target = ecomb_e <= rad_deg

                # Reaction latency & acquisition progress
                if acq_active:
                    acq_peak_yaw_vel = max(acq_peak_yaw_vel, yaw_vel_deg_s)
                    acq_peak_pitch_vel = max(acq_peak_pitch_vel, pitch_vel_deg_s)

                    if not acq_reacted:
                        deflected = (
                            abs(rad_to_deg(wrap_pi(s.bot_yaw - prev_yaw))) >= REACTION_DEFLECT_DEG
                            or abs(rad_to_deg(s.bot_pitch - prev_pitch)) >= REACTION_DEFLECT_DEG
                            or s.fired
                        )
                        if deflected and s.tick > acq_start_tick:
                            acq_reacted = True
                            react_ms_vals.append((s.tick - acq_start_tick) * DT_MS)

                    # Overshoot detection: yaw error crossed sign past target by >= OVERSHOOT_MIN_DEG
                    if (
                        acq_init_err_deg >= 5.0
                        and (eyaw_r * acq_init_sign_yaw) < -OVERSHOOT_MIN_DEG
                    ):
                        acq_overshot = True
                        acq_max_overshoot_deg = max(acq_max_overshoot_deg, abs(eyaw_r))

                    if on_target:
                        acq_settled_streak += 1
                        if acq_settled_streak >= SETTLE_HOLD_TICKS:
                            close_acquisition(completed=True, end_tick=s.tick)
                    else:
                        acq_settled_streak = 0

                # Steady-state tracking (after warmup and not in initial acquisition)
                if s.tick >= warmup_ticks and not acq_active and s.target_speed_u_s > 1.0:
                    seg_sq_errs.append(ecomb_e * ecomb_e)
                    if on_target:
                        seg_on_target += 1
                    seg_peak_yaw_vel = max(seg_peak_yaw_vel, yaw_vel_deg_s)
                    seg_peak_pitch_vel = max(seg_peak_pitch_vel, pitch_vel_deg_s)

                # Spray / recoil compensation error (shots 2+ in a burst or active recoil > 0.25 deg)
                if s.fired and (burst_shots_in_row >= 2 or rad_to_deg(abs(s.recoil_pitch)) >= 0.25):
                    recoil_err_vals.append(abs(epitch_e))

                # Aim recovery after miss
                if s.fired and not s.hit:
                    if not miss_active:
                        miss_active = True
                        miss_tick = s.tick
                        miss_target_id = s.target_id
                elif s.fired and s.hit and miss_active and s.target_id == miss_target_id:
                    recovery_ms_vals.append((s.tick - miss_tick) * DT_MS)
                    miss_active = False

                # Cross-target transfer completion (first hit on a different target after kill)
                if transfer_active and s.fired and s.hit and s.target_id != transfer_killed_id:
                    transfer_ms_vals.append((s.tick - transfer_kill_tick) * DT_MS)
                    transfer_active = False

                # Handle target death on this tick
                if s.target_killed_this_tick:
                    flush_tracking_segment()
                    if acq_active:
                        # Target died while we were acquiring it (e.g. lucky shot before settle)
                        if s.fired and s.hit:
                            close_acquisition(completed=True, end_tick=s.tick)
                        else:
                            close_acquisition(completed=False, end_tick=s.tick)
                    if miss_active and s.target_id == miss_target_id:
                        censored_events += 1
                        miss_active = False
                    transfer_active = True
                    transfer_kill_tick = s.tick
                    transfer_killed_id = s.target_id

            prev_yaw = s.bot_yaw
            prev_pitch = s.bot_pitch
            prev_target_id = s.target_id
            prev_perceived = s.target_perceived and s.target_alive and not s.target_killed_this_tick

        # End of episode flush
        flush_tracking_segment()
        if acq_active:
            close_acquisition(completed=False, end_tick=ep[-1].tick)
        if miss_active:
            censored_events += 1
        if transfer_active:
            censored_events += 1

    aim_acc = (shots_hit / shots_fired) if shots_fired > 0 else 0.0
    hs_rate = (headshots / shots_hit) if shots_hit > 0 else 0.0
    os_rate = (overshoot_hits / overshoot_trials) if overshoot_trials > 0 else 0.0

    return AimMetricsReport(
        spec_version=AIM_METRICS_SPEC_VERSION,
        shots_fired=shots_fired,
        shots_hit=shots_hit,
        headshots=headshots,
        aim_accuracy=aim_acc,
        headshot_rate=hs_rate,
        target_acquisition_ms=summarize(acq_ms_vals),
        flick_time_ms=summarize(flick_ms_vals),
        tracking_rms_deg=summarize(track_rms_vals),
        tracking_time_on_target=summarize(track_tot_vals),
        reaction_latency_ms=summarize(react_ms_vals),
        peak_yaw_speed_deg_s=summarize(peak_yaw_vals),
        peak_pitch_speed_deg_s=summarize(peak_pitch_vals),
        overshoot_rate=os_rate,
        overshoot_mag_deg=summarize(overshoot_mags),
        recoil_comp_error_deg=summarize(recoil_err_vals),
        preaim_error_deg=summarize(preaim_err_vals),
        aim_recovery_ms=summarize(recovery_ms_vals),
        target_transfer_ms=summarize(transfer_ms_vals),
        censored_events=censored_events,
    )


def evaluate_anticheat_aim(
    report: AimMetricsReport,
    occluded_max_delta: float,
) -> Dict[str, Any]:
    """Check the 5 enforceable anti-cheat-aim invariants against a drill report."""
    checks: Dict[str, Dict[str, Any]] = {}

    # AC-01: Perception-only invariance (moving an occluded enemy causes 0.0 aim delta)
    checks["ac01_perception_only_invariance"] = {
        "pass": occluded_max_delta == 0.0,
        "measured": occluded_max_delta,
        "threshold": "== 0.0 rad",
    }

    # AC-02: Human reaction latency floor (>= 150 ms median)
    rl_med = report.reaction_latency_ms.median
    checks["ac02_reaction_latency_floor"] = {
        "pass": (rl_med is None) or (rl_med >= HUMAN_MIN_REACTION_MS),
        "measured": rl_med,
        "threshold": f">= {HUMAN_MIN_REACTION_MS} ms (or N/A)",
    }

    # AC-03: Bounded yaw angular speed (p95 <= 900 deg/s)
    yp95 = report.peak_yaw_speed_deg_s.p95
    checks["ac03_yaw_speed_bound"] = {
        "pass": (yp95 is None) or (yp95 <= HUMAN_MAX_YAW_SPEED_DEG_S),
        "measured": yp95,
        "threshold": f"<= {HUMAN_MAX_YAW_SPEED_DEG_S} deg/s",
    }

    # AC-04: Bounded pitch angular speed (p95 <= 600 deg/s, enforces C11-08 fix)
    pp95 = report.peak_pitch_speed_deg_s.p95
    checks["ac04_pitch_speed_bound"] = {
        "pass": (pp95 is None) or (pp95 <= HUMAN_MAX_PITCH_SPEED_DEG_S),
        "measured": pp95,
        "threshold": f"<= {HUMAN_MAX_PITCH_SPEED_DEG_S} deg/s",
    }

    # AC-05: Non-zero human tracking error floor (mean RMS >= 0.35 deg)
    tr_mean = report.tracking_rms_deg.mean
    checks["ac05_tracking_error_floor"] = {
        "pass": (tr_mean is None) or (tr_mean >= HUMAN_MIN_TRACK_RMS_DEG),
        "measured": tr_mean,
        "threshold": f">= {HUMAN_MIN_TRACK_RMS_DEG} deg",
    }

    all_pass = all(c["pass"] for c in checks.values())
    return {"all_pass": all_pass, "checks": checks}
