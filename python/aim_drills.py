"""Deterministic, seeded 8-drill aim benchmark suite for KrunkNative.

Runs at 30 Hz (dt = 1/30 s) to match the authoritative krunkbots-harness tick rate.
Hitbox geometry uses KrunkRust PlayerSim dimensions (PLAYER_HEIGHT=11.0, PLAYER_EYE_HEIGHT=9.5,
PLAYER_RADIUS=2.45 * 1.0 = 2.45 u).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from aim_models import AimInput, BaseAimController, angular_error_deg, wrap_angle_delta

TICK_RATE_HZ = 30
DT_S = 1.0 / TICK_RATE_HZ
DT_MS = 1000.0 / TICK_RATE_HZ

PLAYER_RADIUS = 2.45
PLAYER_HEIGHT = 11.0
PLAYER_EYE_HEIGHT = 9.5
WEAPON_COOLDOWN_S = 0.11  # AK-class Triggerman cadence


@dataclass
class TargetState:
    target_id: int
    x: float
    y: float
    z: float
    vx: float = 0.0
    vz: float = 0.0
    visible: bool = True

    def aim_angles(self, eye_y: float = PLAYER_EYE_HEIGHT) -> Tuple[float, float, float]:
        """Center-chest (0.65 * PLAYER_HEIGHT) yaw, pitch, and horizontal distance."""
        target_y = self.y + PLAYER_HEIGHT * 0.65
        dx = self.x
        dy = target_y - eye_y
        dz = self.z
        horiz = max(1e-6, math.hypot(dx, dz))
        yaw = math.atan2(-dx, -dz)
        pitch = max(-1.4, min(1.4, math.atan2(dy, horiz)))
        return yaw, pitch, horiz

    def check_hit(self, shot_yaw: float, shot_pitch: float, eye_y: float = PLAYER_EYE_HEIGHT) -> bool:
        """Angular bounding-box hit test matching PlayerSim capsule/AABB at distance."""
        t_yaw, _, horiz = self.aim_angles(eye_y)
        half_yaw = math.atan2(PLAYER_RADIUS, horiz)
        yaw_err = abs(wrap_angle_delta(shot_yaw - t_yaw))
        if yaw_err > half_yaw:
            return False
        pitch_min = math.atan2(self.y - eye_y, horiz)
        pitch_max = math.atan2(self.y + PLAYER_HEIGHT - eye_y, horiz)
        return pitch_min <= shot_pitch <= pitch_max


def _pos_from_angles(yaw: float, dist: float, y: float = 0.0) -> Tuple[float, float, float]:
    return (-math.sin(yaw) * dist, y, -math.cos(yaw) * dist)


def _percentile(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _mean(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return sum(vals) / len(vals)


@dataclass
class DrillMeta:
    drill_id: str
    title: str
    primary_metric: str
    primary_direction: str  # "higher" or "lower"
    skill_name: str
    duration_s: float


DRILLS: Tuple[DrillMeta, ...] = (
    DrillMeta("d1_acquire_rest", "Target acquisition from rest", "acc_200ms", "higher", "acquisition", 2.0),
    DrillMeta("d2_flick_static", "Static flick at known angle", "ttfa_ms", "lower", "flick", 2.0),
    DrillMeta("d3_track_strafe", "Tracking strafing target", "track_hit_acc", "higher", "tracking", 3.0),
    DrillMeta("d4_reaction_pop", "Reaction latency to pop target", "reaction_latency_ms", "lower", "reaction", 2.5),
    DrillMeta("d5_speed_overshoot", "Angular speed and overshoot", "overshoot_ratio", "lower", "speed_control", 2.5),
    DrillMeta("d6_spray_burst", "Spray control over 12-round burst", "spray_acc", "higher", "recoil_spray", 2.5),
    DrillMeta("d7_miss_recovery", "Aim recovery after forced miss", "recovery_ms", "lower", "recovery", 2.0),
    DrillMeta("d8_target_transfer", "Cross-target transfer", "transfer_ms", "lower", "transfer", 2.5),
)


def _run_acquire_rest(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    sign = -1.0 if rng.random() < 0.5 else 1.0
    t_yaw = sign * math.radians(rng.uniform(15.0, 90.0))
    t_dist = rng.uniform(18.0, 60.0)
    t_y = rng.uniform(-2.0, 4.0)
    tx, ty, tz = _pos_from_angles(t_yaw, t_dist, t_y)
    tgt = TargetState(1, tx, ty, tz, visible=True)
    ctrl.reset(0.0, 0.0)

    duration_ms = 2000.0
    ttfa_ms: Optional[float] = None
    first_shot_hit: Optional[float] = None
    hits_200: List[float] = []
    hits_500: List[float] = []
    errs: List[float] = []
    total_shots = 0
    total_hits = 0

    t_ms = 0.0
    prev_yaw = ctrl.yaw
    ang_speeds: List[float] = []
    while t_ms < duration_ms:
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(AimInput(DT_S, True, tyaw, tpitch, tdist, 0.0, 1, 0.0, True, WEAPON_COOLDOWN_S))
        err = angular_error_deg(out.yaw, out.pitch, tyaw, tpitch)
        errs.append(err)
        ang_speeds.append(abs(math.degrees(wrap_angle_delta(out.yaw - prev_yaw))) / DT_S)
        prev_yaw = out.yaw
        on_tgt = tgt.check_hit(out.yaw, out.pitch)
        if ttfa_ms is None and on_tgt:
            ttfa_ms = t_ms
        if out.fire:
            total_shots += 1
            hit = 1.0 if on_tgt else 0.0
            total_hits += int(hit)
            if first_shot_hit is None:
                first_shot_hit = hit
            if ttfa_ms is not None:
                since = t_ms - ttfa_ms
                if 0.0 <= since <= 200.0:
                    hits_200.append(hit)
                if 0.0 <= since <= 500.0:
                    hits_500.append(hit)
        t_ms += DT_MS

    hit_acc = (total_hits / total_shots) if total_shots > 0 else 0.0
    return {
        "ttfa_ms": ttfa_ms if ttfa_ms is not None else duration_ms,
        "first_shot_acc": first_shot_hit if first_shot_hit is not None else 0.0,
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
        "track_err_mean_deg": _mean(errs),
        "track_err_p95_deg": _percentile(errs, 95.0),
        "ang_speed_p95_dps": _percentile(ang_speeds, 95.0),
        "hit_acc": hit_acc,
    }


def _run_flick_static(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    angle_deg = rng.choice((30.0, 60.0, 90.0, 120.0))
    sign = -1.0 if rng.random() < 0.5 else 1.0
    t_yaw = sign * math.radians(angle_deg)
    t_dist = rng.uniform(25.0, 45.0)
    tx, ty, tz = _pos_from_angles(t_yaw, t_dist, 0.0)
    tgt = TargetState(2, tx, ty, tz, visible=True)
    ctrl.reset(0.0, 0.0)

    duration_ms = 2000.0
    ttfa_ms: Optional[float] = None
    first_shot_hit: Optional[float] = None
    hits_200: List[float] = []
    hits_500: List[float] = []
    ang_speeds: List[float] = []
    overshoot = 0.0
    prev_yaw = ctrl.yaw
    t_ms = 0.0
    total_shots = 0
    total_hits = 0

    while t_ms < duration_ms:
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(AimInput(DT_S, True, tyaw, tpitch, tdist, 0.0, 2, 0.0, True, WEAPON_COOLDOWN_S))
        ang_speeds.append(abs(math.degrees(wrap_angle_delta(out.yaw - prev_yaw))) / DT_S)
        # Signed angle from start (0) in direction of target (sign).
        signed_progress = sign * math.degrees(wrap_angle_delta(out.yaw))
        if signed_progress > angle_deg:
            overshoot = max(overshoot, (signed_progress - angle_deg) / angle_deg)
        prev_yaw = out.yaw
        on_tgt = tgt.check_hit(out.yaw, out.pitch)
        if ttfa_ms is None and on_tgt:
            ttfa_ms = t_ms
        if out.fire:
            total_shots += 1
            hit = 1.0 if on_tgt else 0.0
            total_hits += int(hit)
            if first_shot_hit is None:
                first_shot_hit = hit
            if ttfa_ms is not None:
                since = t_ms - ttfa_ms
                if 0.0 <= since <= 200.0:
                    hits_200.append(hit)
                if 0.0 <= since <= 500.0:
                    hits_500.append(hit)
        t_ms += DT_MS

    return {
        "ttfa_ms": ttfa_ms if ttfa_ms is not None else duration_ms,
        "first_shot_acc": first_shot_hit if first_shot_hit is not None else 0.0,
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
        "ang_speed_mean_dps": _mean(ang_speeds),
        "ang_speed_p95_dps": _percentile(ang_speeds, 95.0),
        "overshoot_ratio": overshoot,
        "hit_acc": (total_hits / total_shots) if total_shots > 0 else 0.0,
    }


def _run_track_strafe(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    dist = rng.uniform(22.0, 45.0)
    speed = rng.uniform(16.0, 38.0)
    freq = rng.uniform(0.55, 1.15)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    x0 = math.sin(phase) * 8.0
    tgt = TargetState(3, x0, 0.0, -dist, vx=speed, vz=0.0, visible=True)
    tyaw0, tpitch0, _ = tgt.aim_angles()
    ctrl.reset(tyaw0, tpitch0)

    duration_ms = 3000.0
    errs: List[float] = []
    ang_speeds: List[float] = []
    hits_200: List[float] = []
    hits_500: List[float] = []
    total_shots = 0
    total_hits = 0
    ttfa_ms: Optional[float] = None
    first_shot_hit: Optional[float] = None
    prev_yaw = ctrl.yaw
    overshoot_events = 0
    prev_err_sign = 0

    t_ms = 0.0
    while t_ms < duration_ms:
        t_s = t_ms / 1000.0
        tgt.vx = speed * math.cos(2.0 * math.pi * freq * t_s + phase)
        tgt.x += tgt.vx * DT_S
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(
            AimInput(DT_S, True, tyaw, tpitch, tdist, abs(tgt.vx), 3, 0.0, True, WEAPON_COOLDOWN_S)
        )
        err = angular_error_deg(out.yaw, out.pitch, tyaw, tpitch)
        errs.append(err)
        ang_speeds.append(abs(math.degrees(wrap_angle_delta(out.yaw - prev_yaw))) / DT_S)
        err_sign = 1 if wrap_angle_delta(out.yaw - tyaw) > 0.0 else -1
        if prev_err_sign != 0 and err_sign != prev_err_sign and err > 1.5:
            overshoot_events += 1
        prev_err_sign = err_sign
        prev_yaw = out.yaw
        on_tgt = tgt.check_hit(out.yaw, out.pitch)
        if ttfa_ms is None and on_tgt:
            ttfa_ms = t_ms
        if out.fire:
            total_shots += 1
            hit = 1.0 if on_tgt else 0.0
            total_hits += int(hit)
            if first_shot_hit is None:
                first_shot_hit = hit
            if ttfa_ms is not None:
                since = t_ms - ttfa_ms
                if 0.0 <= since <= 200.0:
                    hits_200.append(hit)
                if 0.0 <= since <= 500.0:
                    hits_500.append(hit)
        t_ms += DT_MS

    return {
        "track_err_mean_deg": _mean(errs),
        "track_err_p95_deg": _percentile(errs, 95.0),
        "track_hit_acc": (total_hits / total_shots) if total_shots > 0 else 0.0,
        "first_shot_acc": first_shot_hit if first_shot_hit is not None else 0.0,
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
        "ang_speed_p95_dps": _percentile(ang_speeds, 95.0),
        "overshoot_ratio": overshoot_events / max(1.0, duration_ms / 1000.0),
    }


def _run_reaction_pop(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    pop_ms = rng.uniform(300.0, 1000.0)
    sign = -1.0 if rng.random() < 0.5 else 1.0
    t_yaw = sign * math.radians(rng.uniform(20.0, 110.0))
    t_dist = rng.uniform(20.0, 50.0)
    tx, ty, tz = _pos_from_angles(t_yaw, t_dist, 0.0)
    tgt = TargetState(4, tx, ty, tz, visible=False)
    ctrl.reset(0.0, 0.0)

    duration_ms = 2500.0
    reaction_latency_ms: Optional[float] = None
    ttfa_ms: Optional[float] = None
    first_shot_hit: Optional[float] = None
    hits_200: List[float] = []
    hits_500: List[float] = []
    total_shots = 0
    total_hits = 0

    t_ms = 0.0
    while t_ms < duration_ms:
        visible = t_ms >= pop_ms
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(AimInput(DT_S, visible, tyaw, tpitch, tdist, 0.0, 4, 0.0, True, WEAPON_COOLDOWN_S))
        if visible:
            moved_deg = abs(math.degrees(wrap_angle_delta(out.yaw)))
            if reaction_latency_ms is None and moved_deg >= 1.5:
                reaction_latency_ms = t_ms - pop_ms
            on_tgt = tgt.check_hit(out.yaw, out.pitch)
            if ttfa_ms is None and on_tgt:
                ttfa_ms = t_ms - pop_ms
            if out.fire:
                total_shots += 1
                hit = 1.0 if on_tgt else 0.0
                total_hits += int(hit)
                if first_shot_hit is None:
                    first_shot_hit = hit
                if ttfa_ms is not None:
                    since = (t_ms - pop_ms) - ttfa_ms
                    if 0.0 <= since <= 200.0:
                        hits_200.append(hit)
                    if 0.0 <= since <= 500.0:
                        hits_500.append(hit)
        t_ms += DT_MS

    rem = duration_ms - pop_ms
    return {
        "reaction_latency_ms": reaction_latency_ms if reaction_latency_ms is not None else rem,
        "ttfa_ms": ttfa_ms if ttfa_ms is not None else rem,
        "first_shot_acc": first_shot_hit if first_shot_hit is not None else 0.0,
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
        "hit_acc": (total_hits / total_shots) if total_shots > 0 else 0.0,
    }


def _run_speed_overshoot(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    steps_deg = (15.0, -45.0, 90.0)
    t_dist = rng.uniform(25.0, 40.0)
    ctrl.reset(0.0, 0.0)
    duration_ms = 2500.0
    step_ms = duration_ms / len(steps_deg)
    ang_speeds: List[float] = []
    overshoots: List[float] = []
    settle_times: List[float] = []
    prev_yaw = ctrl.yaw
    prev_step_idx = -1
    step_start_yaw = 0.0
    step_max_over = 0.0
    step_settled_ms: Optional[float] = None
    step_t0 = 0.0

    t_ms = 0.0
    while t_ms < duration_ms:
        idx = min(len(steps_deg) - 1, int(t_ms // step_ms))
        t_yaw = math.radians(steps_deg[idx])
        if idx != prev_step_idx:
            if prev_step_idx >= 0:
                overshoots.append(step_max_over)
                settle_times.append(step_settled_ms if step_settled_ms is not None else step_ms)
            prev_step_idx = idx
            step_start_yaw = ctrl.yaw
            step_max_over = 0.0
            step_settled_ms = None
            step_t0 = t_ms
        tx, ty, tz = _pos_from_angles(t_yaw, t_dist, 0.0)
        tgt = TargetState(10 + idx, tx, ty, tz, visible=True)
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(AimInput(DT_S, True, tyaw, tpitch, tdist, 0.0, 10 + idx, 0.0, True, WEAPON_COOLDOWN_S))
        ang_speeds.append(abs(math.degrees(wrap_angle_delta(out.yaw - prev_yaw))) / DT_S)
        span = math.degrees(wrap_angle_delta(tyaw - step_start_yaw))
        if abs(span) > 1.0:
            sign = 1.0 if span > 0 else -1.0
            prog = sign * math.degrees(wrap_angle_delta(out.yaw - step_start_yaw))
            if prog > abs(span):
                step_max_over = max(step_max_over, (prog - abs(span)) / abs(span))
        err = angular_error_deg(out.yaw, out.pitch, tyaw, tpitch)
        if step_settled_ms is None and err <= 2.5:
            step_settled_ms = t_ms - step_t0
        prev_yaw = out.yaw
        t_ms += DT_MS

    overshoots.append(step_max_over)
    settle_times.append(step_settled_ms if step_settled_ms is not None else step_ms)
    return {
        "ang_speed_mean_dps": _mean(ang_speeds),
        "ang_speed_p95_dps": _percentile(ang_speeds, 95.0),
        "overshoot_ratio": _mean(overshoots),
        "settle_time_ms": _mean(settle_times),
    }


def _run_spray_burst(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    t_dist = rng.uniform(28.0, 42.0)
    t_yaw = math.radians(rng.uniform(-6.0, 6.0))
    tx, ty, tz = _pos_from_angles(t_yaw, t_dist, 0.0)
    tgt = TargetState(6, tx, ty, tz, visible=True)
    tyaw0, tpitch0, _ = tgt.aim_angles()
    ctrl.reset(tyaw0, tpitch0)

    duration_ms = 2500.0
    recoil_anim_y = 0.0
    recoil_per_shot = 0.022  # ~1.26 deg vertical kick per shot
    shots = 0
    hits = 0
    errs: List[float] = []
    first_shot_hit: Optional[float] = None
    hits_200: List[float] = []
    hits_500: List[float] = []
    first_shot_ms: Optional[float] = None

    t_ms = 0.0
    while t_ms < duration_ms and shots < 12:
        # Exponential recoil recovery matching bot_sense.c bs_recoil_step.
        recoil_anim_y *= 0.994 ** DT_MS
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(
            AimInput(DT_S, True, tyaw, tpitch, tdist, 0.0, 6, recoil_anim_y, True, WEAPON_COOLDOWN_S)
        )
        # Actual bullet leaves at pitch + recoil_anim_y.
        shot_pitch = out.pitch + recoil_anim_y
        err = angular_error_deg(out.yaw, shot_pitch, tyaw, tpitch)
        errs.append(err)
        if out.fire:
            shots += 1
            hit = 1.0 if tgt.check_hit(out.yaw, shot_pitch) else 0.0
            hits += int(hit)
            if first_shot_hit is None:
                first_shot_hit = hit
                first_shot_ms = t_ms
            if first_shot_ms is not None:
                since = t_ms - first_shot_ms
                if 0.0 <= since <= 200.0:
                    hits_200.append(hit)
                if 0.0 <= since <= 500.0:
                    hits_500.append(hit)
            recoil_anim_y += recoil_per_shot
        t_ms += DT_MS

    return {
        "spray_acc": (hits / shots) if shots > 0 else 0.0,
        "first_shot_acc": first_shot_hit if first_shot_hit is not None else 0.0,
        "burst_mean_err_deg": _mean(errs),
        "burst_p95_err_deg": _percentile(errs, 95.0),
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
        "shots_fired": float(shots),
    }


def _run_miss_recovery(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    t_dist = rng.uniform(22.0, 42.0)
    t_yaw = math.radians(rng.uniform(-10.0, 10.0))
    tx, ty, tz = _pos_from_angles(t_yaw, t_dist, 0.0)
    tgt = TargetState(7, tx, ty, tz, visible=True)
    tyaw0, tpitch0, _ = tgt.aim_angles()
    ctrl.reset(tyaw0, tpitch0)

    kick_sign = -1.0 if rng.random() < 0.5 else 1.0
    kick_rad = kick_sign * math.radians(12.0)
    kicked = False
    kick_ms: Optional[float] = None
    recovery_ms: Optional[float] = None
    hits_200: List[float] = []
    hits_500: List[float] = []
    total_shots = 0
    total_hits = 0

    t_ms = 0.0
    duration_ms = 2000.0
    while t_ms < duration_ms:
        tyaw, tpitch, tdist = tgt.aim_angles()
        out = ctrl.step(AimInput(DT_S, True, tyaw, tpitch, tdist, 0.0, 7, 0.0, True, WEAPON_COOLDOWN_S))
        if not kicked and t_ms >= 200.0:
            # Forced 12 deg perturbation simulating a miss/flinch.
            ctrl.yaw += kick_rad
            kicked = True
            kick_ms = t_ms
        elif kicked and kick_ms is not None:
            on_tgt = tgt.check_hit(out.yaw, out.pitch)
            if recovery_ms is None and on_tgt:
                recovery_ms = t_ms - kick_ms
            if out.fire:
                total_shots += 1
                hit = 1.0 if on_tgt else 0.0
                total_hits += int(hit)
                since = t_ms - kick_ms
                if 0.0 <= since <= 200.0:
                    hits_200.append(hit)
                if 0.0 <= since <= 500.0:
                    hits_500.append(hit)
        t_ms += DT_MS

    rem = duration_ms - (kick_ms if kick_ms is not None else 200.0)
    return {
        "recovery_ms": recovery_ms if recovery_ms is not None else rem,
        "recovery_hit_acc": (total_hits / total_shots) if total_shots > 0 else 0.0,
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
    }


def _run_target_transfer(ctrl: BaseAimController, rng: random.Random) -> Dict[str, Optional[float]]:
    sep_deg = rng.uniform(35.0, 85.0)
    sign = -1.0 if rng.random() < 0.5 else 1.0
    t_dist = rng.uniform(22.0, 44.0)
    tx1, ty1, tz1 = _pos_from_angles(0.0, t_dist, 0.0)
    tx2, ty2, tz2 = _pos_from_angles(sign * math.radians(sep_deg), t_dist, 0.0)
    t1 = TargetState(80, tx1, ty1, tz1, visible=True)
    t2 = TargetState(81, tx2, ty2, tz2, visible=True)
    ctrl.reset(0.0, 0.0)

    duration_ms = 2500.0
    active = t1
    switched_ms: Optional[float] = None
    transfer_ms: Optional[float] = None
    transfer_first_hit: Optional[float] = None
    hits_200: List[float] = []
    hits_500: List[float] = []
    t2_errs: List[float] = []
    t_ms = 0.0

    while t_ms < duration_ms:
        if active is t1 and t_ms >= 350.0:
            active = t2
            switched_ms = t_ms
        tyaw, tpitch, tdist = active.aim_angles()
        out = ctrl.step(
            AimInput(DT_S, True, tyaw, tpitch, tdist, 0.0, active.target_id, 0.0, True, WEAPON_COOLDOWN_S)
        )
        if switched_ms is not None:
            t2_errs.append(angular_error_deg(out.yaw, out.pitch, tyaw, tpitch))
            on_t2 = t2.check_hit(out.yaw, out.pitch)
            if transfer_ms is None and on_t2:
                transfer_ms = t_ms - switched_ms
            if out.fire:
                hit = 1.0 if on_t2 else 0.0
                if transfer_first_hit is None:
                    transfer_first_hit = hit
                since = t_ms - switched_ms
                if 0.0 <= since <= 200.0:
                    hits_200.append(hit)
                if 0.0 <= since <= 500.0:
                    hits_500.append(hit)
        t_ms += DT_MS

    rem = duration_ms - (switched_ms if switched_ms is not None else 350.0)
    return {
        "transfer_ms": transfer_ms if transfer_ms is not None else rem,
        "transfer_first_shot_acc": transfer_first_hit if transfer_first_hit is not None else 0.0,
        "transfer_err_p95_deg": _percentile(t2_errs, 95.0),
        "acc_200ms": _mean(hits_200) if hits_200 else 0.0,
        "acc_500ms": _mean(hits_500) if hits_500 else 0.0,
    }


DRILL_RUNNERS: Dict[str, Callable[[BaseAimController, random.Random], Dict[str, Optional[float]]]] = {
    "d1_acquire_rest": _run_acquire_rest,
    "d2_flick_static": _run_flick_static,
    "d3_track_strafe": _run_track_strafe,
    "d4_reaction_pop": _run_reaction_pop,
    "d5_speed_overshoot": _run_speed_overshoot,
    "d6_spray_burst": _run_spray_burst,
    "d7_miss_recovery": _run_miss_recovery,
    "d8_target_transfer": _run_target_transfer,
}
