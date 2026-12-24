"""Faithful aim controller models for KrunkNative aim drill benchmarks.

Every parameter is copied directly from the authoritative source files:
- Rust harness baselines: /home/dev/src/krunkbots/harness/src/agents.rs
- Rust simbots NN controllers: /home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs
- C11 live bot aim model: /home/dev/src/KrunkNative/shared/src/bot_sense.c
  and /home/dev/src/KrunkNative/shared/src/bots.c

Pure Python 3 stdlib, deterministic with explicit per-instance PRNG seeds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple

PI = math.pi
TWO_PI = 2.0 * PI


def wrap_angle_delta(delta: float) -> float:
    """Wrap angle delta in radians into [-PI, PI]."""
    while delta > PI:
        delta -= TWO_PI
    while delta < -PI:
        delta += TWO_PI
    return delta


def approach_angle(current: float, target: float, max_step: float) -> float:
    delta = wrap_angle_delta(target - current)
    if abs(delta) <= max_step:
        return current + delta
    return current + (max_step if delta > 0.0 else -max_step)


def aim_curve_step(
    current: float, target: float, base_rate: float, dt: float, flick_mult: float = 1.45
) -> float:
    """Exact copy of kr-server::simbots::aim_curve_step."""
    delta = wrap_angle_delta(target - current)
    abs_err = abs(delta)
    if abs_err > 0.35:
        max_step = base_rate * flick_mult * dt
    elif abs_err < 0.12:
        max_step = max(abs_err * 0.65, base_rate * 0.25 * dt)
    else:
        max_step = base_rate * dt
    return approach_angle(current, target, max_step)


def angular_error_deg(yaw_a: float, pitch_a: float, yaw_b: float, pitch_b: float) -> float:
    """Great-circle angular distance in degrees between two (yaw, pitch) directions."""
    dy = wrap_angle_delta(yaw_b - yaw_a)
    dp = pitch_b - pitch_a
    # Small-angle accurate formula using dot product of unit direction vectors.
    ax = -math.sin(yaw_a) * math.cos(pitch_a)
    ay = math.sin(pitch_a)
    az = -math.cos(yaw_a) * math.cos(pitch_a)
    bx = -math.sin(yaw_b) * math.cos(pitch_b)
    by = math.sin(pitch_b)
    bz = -math.cos(yaw_b) * math.cos(pitch_b)
    dot = max(-1.0, min(1.0, ax * bx + ay * by + az * bz))
    _ = (dy, dp)
    return math.degrees(math.acos(dot))


@dataclass
class AimInput:
    """Per-tick observation handed to an aim controller."""

    dt_s: float
    has_los: bool
    target_yaw: float
    target_pitch: float
    target_dist: float
    target_lat_speed: float  # units/s horizontal speed of target
    target_id: int
    recoil_anim_y: float  # radians of vertical recoil climb
    fire_cooldown_ready: bool
    # Weapon cooldown after firing (seconds).
    weapon_fire_cooldown_s: float = 0.11


@dataclass
class AimOutput:
    yaw: float
    pitch: float
    fire: bool


class BaseAimController:
    name: str = "base"
    group: str = "unknown"
    source_ref: str = ""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.yaw = 0.0
        self.pitch = 0.0
        self.fire_cooldown_s = 0.0

    def reset(self, initial_yaw: float = 0.0, initial_pitch: float = 0.0) -> None:
        self.yaw = initial_yaw
        self.pitch = initial_pitch
        self.fire_cooldown_s = 0.0

    def step(self, inp: AimInput) -> AimOutput:
        raise NotImplementedError


class OracleAimbotController(BaseAimController):
    """Sanity upper-bound control: zero reaction, instant snap, full recoil comp."""

    name = "oracle_aimbot"
    group = "sanity"
    source_ref = "synthetic upper bound"

    def step(self, inp: AimInput) -> AimOutput:
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - inp.dt_s)
        if inp.has_los:
            self.yaw = inp.target_yaw
            self.pitch = max(-1.4, min(1.4, inp.target_pitch - inp.recoil_anim_y))
            fire = inp.fire_cooldown_ready and self.fire_cooldown_s <= 0.0
            if fire:
                self.fire_cooldown_s = inp.weapon_fire_cooldown_s
            return AimOutput(self.yaw, self.pitch, fire)
        return AimOutput(self.yaw, self.pitch, False)


class RandomAimerController(BaseAimController):
    """Sanity lower-bound control: uniform random yaw/pitch in forward hemisphere."""

    name = "random_aimer"
    group = "sanity"
    source_ref = "synthetic lower bound"

    def step(self, inp: AimInput) -> AimOutput:
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - inp.dt_s)
        self.yaw = self.rng.uniform(-PI, PI)
        self.pitch = self.rng.uniform(-0.78, 0.78)
        fire = inp.has_los and inp.fire_cooldown_ready and self.fire_cooldown_s <= 0.0
        if fire:
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s
        return AimOutput(self.yaw, self.pitch, fire)


class SimbotsNnController(BaseAimController):
    """Faithful model of kr-server::simbots Pro/Casual + BotPolicyNet aim term.

    Source: KrunkRust/engine/kr-server/src/simbots.rs
    - Pro: aim_yaw_rate=7.5, aim_pitch_rate=5.5, jitter=0.0, react=0.08, gate=0.38
    - Casual: aim_yaw_rate=5.2, aim_pitch_rate=4.0, jitter=0.075, react=0.28, gate=0.32
    - BotPolicyNet default_tactical() maps enemy_yaw_err -> aim_dyaw (gain 1.8)
      and enemy_pitch_err -> aim_dpitch (gain 1.4), blended at *0.06 / *0.04.
    - Note: simbots has no recoil_anim_y compensation in Engage.
    """

    group = "rust_simbots_nn"
    source_ref = "KrunkRust/engine/kr-server/src/simbots.rs"

    def __init__(self, seed: int, tier: str) -> None:
        super().__init__(seed)
        self.tier = tier
        if tier == "pro":
            self.name = "simbots_pro_nn"
            self.yaw_rate = 7.5
            self.pitch_rate = 5.5
            self.jitter_rad = 0.0
            self.reaction_delay_s = 0.08
            self.fire_gate_rad = 0.38
            self.headshot_bias = True
        else:
            self.name = "simbots_casual_nn"
            self.yaw_rate = 5.2
            self.pitch_rate = 4.0
            self.jitter_rad = 0.075
            self.reaction_delay_s = 0.28
            self.fire_gate_rad = 0.32
            self.headshot_bias = False
        self.strafe_phase = 0.0
        self.think_in_s = 0.0
        self.acquired_id = -1
        self.burst_shots = 0
        self.had_los_prev = False

    def reset(self, initial_yaw: float = 0.0, initial_pitch: float = 0.0) -> None:
        super().reset(initial_yaw, initial_pitch)
        self.strafe_phase = self.rng.uniform(0.0, TWO_PI)
        self.think_in_s = 0.0
        self.acquired_id = -1
        self.burst_shots = 0
        self.had_los_prev = False

    def step(self, inp: AimInput) -> AimOutput:
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - inp.dt_s)
        self.strafe_phase += inp.dt_s * 3.8
        self.think_in_s = max(0.0, self.think_in_s - inp.dt_s)

        if inp.has_los:
            if not self.had_los_prev or self.acquired_id != inp.target_id:
                # think() runs on reaction_delay_s + uniform(0, 0.16)
                self.think_in_s = self.reaction_delay_s + self.rng.uniform(0.0, 0.16)
                self.acquired_id = inp.target_id
                self.burst_shots = 0
        else:
            self.acquired_id = -1
            self.burst_shots = 0
        self.had_los_prev = inp.has_los

        if not inp.has_los or self.think_in_s > 0.0:
            return AimOutput(self.yaw, self.pitch, False)

        # BotPolicyNet::default_tactical() linear signed pair contribution:
        # tanh(1.8 * enemy_yaw_err) * 0.06, tanh(1.4 * enemy_pitch_err) * 0.04
        yaw_err_raw = wrap_angle_delta(inp.target_yaw - self.yaw)
        pitch_err_raw = inp.target_pitch - self.pitch
        nn_dyaw = math.tanh(1.8 * yaw_err_raw)
        nn_dpitch = math.tanh(1.4 * pitch_err_raw)

        jitter = math.sin(self.strafe_phase) * self.jitter_rad if self.jitter_rad > 0.0 else 0.0
        desired_yaw = inp.target_yaw + nn_dyaw * 0.06 + jitter
        desired_pitch = max(-0.78, min(0.78, inp.target_pitch + nn_dpitch * 0.04 + jitter * 0.5))

        self.yaw = aim_curve_step(self.yaw, desired_yaw, self.yaw_rate, inp.dt_s)
        self.pitch = max(
            -0.78,
            min(0.78, aim_curve_step(self.pitch, desired_pitch, self.pitch_rate, inp.dt_s)),
        )

        # simbots fires when wrap_angle_delta(aim_yaw - self_yaw).abs() < aim_fire_gate_rad.
        yaw_err_after = abs(wrap_angle_delta(inp.target_yaw - self.yaw))
        burst_pause = self.burst_shots >= 5
        gate = self.fire_gate_rad * 0.6 if burst_pause else self.fire_gate_rad
        fire = (
            inp.fire_cooldown_ready
            and self.fire_cooldown_s <= 0.0
            and yaw_err_after < gate
        )
        if fire:
            self.burst_shots += 1
            if self.burst_shots >= 6:
                self.fire_cooldown_s = inp.weapon_fire_cooldown_s + 0.12
                self.burst_shots = 0
            else:
                self.fire_cooldown_s = inp.weapon_fire_cooldown_s
        return AimOutput(self.yaw, self.pitch, fire)


class Cs2ProxyController(BaseAimController):
    """Exact copy of harness/src/agents.rs::Cs2ProxyDriver aim logic."""

    group = "cs2_proxy"
    source_ref = "krunkbots/harness/src/agents.rs"

    def __init__(self, seed: int, profile: str) -> None:
        super().__init__(seed)
        if profile == "expert":
            self.name = "cs2_proxy_expert"
            self.reaction_time_s = 0.05
            self.attack_delay_s = 0.02
            self.aim_focus_initial_deg = 0.5
            self.aim_focus_decay_per_s = 0.20
            self.aim_focus_offset_scale = 0.05
            self.aim_focus_interval_s = 0.05
            self.max_turn_rate_rad_s = 9.5
            self.burst_max_shots = 3
            self.burst_reset_s = 0.18
        else:
            self.name = "cs2_proxy_hard"
            self.reaction_time_s = 0.25
            self.attack_delay_s = 0.12
            self.aim_focus_initial_deg = 3.0
            self.aim_focus_decay_per_s = 0.25
            self.aim_focus_offset_scale = 0.16
            self.aim_focus_interval_s = 0.25
            self.max_turn_rate_rad_s = 5.5
            self.burst_max_shots = 4
            self.burst_reset_s = 0.26
        self.reaction_timer_s = 0.0
        self.attack_delay_timer_s = 0.0
        self.had_los_prev = False
        self.focus_deg = self.aim_focus_initial_deg
        self.focus_interval_timer_s = 0.0
        self.focus_err_yaw = 0.0
        self.focus_err_pitch = 0.0
        self.burst_shots = 0
        self.burst_reset_timer_s = 0.0
        self.prev_target_id = -1

    def reset(self, initial_yaw: float = 0.0, initial_pitch: float = 0.0) -> None:
        super().reset(initial_yaw, initial_pitch)
        self.reaction_timer_s = 0.0
        self.attack_delay_timer_s = 0.0
        self.had_los_prev = False
        self.focus_deg = self.aim_focus_initial_deg
        self.focus_interval_timer_s = 0.0
        self.focus_err_yaw = 0.0
        self.focus_err_pitch = 0.0
        self.burst_shots = 0
        self.burst_reset_timer_s = 0.0
        self.prev_target_id = -1

    def step(self, inp: AimInput) -> AimOutput:
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - inp.dt_s)
        self.burst_reset_timer_s = max(0.0, self.burst_reset_timer_s - inp.dt_s)
        if self.burst_reset_timer_s <= 0.0 and self.burst_shots >= self.burst_max_shots:
            self.burst_shots = 0

        if inp.has_los:
            if not self.had_los_prev or self.prev_target_id != inp.target_id:
                self.reaction_timer_s = self.reaction_time_s
                self.attack_delay_timer_s = self.attack_delay_s
                self.focus_deg = self.aim_focus_initial_deg
                self.focus_interval_timer_s = 0.0
                self.prev_target_id = inp.target_id
            self.reaction_timer_s = max(0.0, self.reaction_timer_s - inp.dt_s)
            if self.reaction_timer_s <= 0.0:
                self.attack_delay_timer_s = max(0.0, self.attack_delay_timer_s - inp.dt_s)
            self.focus_deg *= self.aim_focus_decay_per_s ** inp.dt_s
            self.focus_interval_timer_s -= inp.dt_s
            if self.focus_interval_timer_s <= 0.0:
                self.focus_interval_timer_s = self.aim_focus_interval_s
                track_err_deg = (inp.target_lat_speed * 0.02) * self.aim_focus_offset_scale
                total_deg = self.focus_deg + track_err_deg
                self.focus_err_yaw = self.rng.uniform(-1.0, 1.0) * math.radians(total_deg)
                self.focus_err_pitch = self.rng.uniform(-1.0, 1.0) * math.radians(total_deg * 0.5)
        else:
            self.reaction_timer_s = 0.0
            self.attack_delay_timer_s = 0.0
            self.focus_deg = self.aim_focus_initial_deg
            self.focus_err_yaw = 0.0
            self.focus_err_pitch = 0.0
            self.prev_target_id = -1
        self.had_los_prev = inp.has_los

        reacted = inp.has_los and self.reaction_timer_s <= 0.0
        if not reacted:
            return AimOutput(self.yaw, self.pitch, False)

        aim_yaw = inp.target_yaw + self.focus_err_yaw
        aim_pitch = max(-1.4, min(1.4, inp.target_pitch + self.focus_err_pitch))
        self.yaw = approach_angle(self.yaw, aim_yaw, self.max_turn_rate_rad_s * inp.dt_s)
        self.pitch = approach_angle(
            self.pitch, aim_pitch, self.max_turn_rate_rad_s * 0.8 * inp.dt_s
        )
        yaw_err = abs(wrap_angle_delta(aim_yaw - self.yaw))
        burst_ready = self.burst_shots < self.burst_max_shots
        fire = (
            inp.fire_cooldown_ready
            and self.attack_delay_timer_s <= 0.0
            and self.fire_cooldown_s <= 0.0
            and burst_ready
            and yaw_err < 0.16
        )
        if fire:
            self.burst_shots += 1
            if self.burst_shots >= self.burst_max_shots:
                self.burst_reset_timer_s = self.burst_reset_s
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s + 0.02
        return AimOutput(self.yaw, self.pitch, fire)


class SimpleRateAimController(BaseAimController):
    """Exact copy of NativeAutoBhopDriver and GreedyWalkDriver aim logic."""

    group = "harness_baseline"
    source_ref = "krunkbots/harness/src/agents.rs"

    def __init__(
        self,
        seed: int,
        name: str,
        yaw_rate: float,
        pitch_rate: float,
        fire_gate_rad: float,
        extra_cooldown_s: float,
    ) -> None:
        super().__init__(seed)
        self.name = name
        self.yaw_rate = yaw_rate
        self.pitch_rate = pitch_rate
        self.fire_gate_rad = fire_gate_rad
        self.extra_cooldown_s = extra_cooldown_s

    def step(self, inp: AimInput) -> AimOutput:
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - inp.dt_s)
        if not inp.has_los:
            return AimOutput(self.yaw, self.pitch, False)
        self.yaw = approach_angle(self.yaw, inp.target_yaw, self.yaw_rate * inp.dt_s)
        self.pitch = approach_angle(self.pitch, inp.target_pitch, self.pitch_rate * inp.dt_s)
        yaw_err = abs(wrap_angle_delta(inp.target_yaw - self.yaw))
        fire = inp.fire_cooldown_ready and self.fire_cooldown_s <= 0.0 and yaw_err < self.fire_gate_rad
        if fire:
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s + self.extra_cooldown_s
        return AimOutput(self.yaw, self.pitch, fire)


# C11 anchor profiles from /home/dev/src/KrunkNative/shared/src/bot_sense.c lines 142-151
# (fov_half, periph_half, periph_range, recognize_ms, reaction_ms, aim_error,
#  aim_error_locked, aim_decay, aim_interval_ms, lead, track_rate_rad_ms,
#  burst_shots, burst_rest_ms, recoil_pull, recoil_settle, default_accuracy)
_C11_ANCHORS: Dict[str, Tuple[float, ...]] = {
    "easy": (0.65, 25.0, 900.0, 0.14, 0.065, 2.0, 800.0, 0.30, 0.012, 3, 350.0, 0.35, 0.055, 0.45),
    "normal": (1.0, 50.0, 550.0, 0.10, 0.040, 3.0, 600.0, 0.60, 0.016, 5, 250.0, 0.60, 0.045, 0.45),
    "hard": (1.8, 85.0, 300.0, 0.065, 0.022, 4.0, 500.0, 0.85, 0.021, 8, 180.0, 0.85, 0.035, 0.45),
    "max": (3.0, 100.0, 50.0, 0.016, 0.004, 6.0, 400.0, 1.00, 0.035, 0, 0.0, 1.00, 0.020, 0.08),
}


class C11LiveBotAimController(BaseAimController):
    """Faithful port of KrunkNative C11 bot aim model (bot_sense.c + bots.c)."""

    group = "c11_live_bot"
    source_ref = "KrunkNative/shared/src/bot_sense.c + bots.c"

    def __init__(self, seed: int, tier: str) -> None:
        super().__init__(seed)
        (
            self.difficulty,
            accuracy,
            self.reaction_ms,
            aim_error,
            aim_error_locked,
            self.aim_decay,
            self.aim_interval_ms,
            self.lead,
            self.track_rate_rad_ms,
            self.burst_shots_cap,
            self.burst_rest_ms,
            self.recoil_pull,
            self.recoil_settle,
            self.yaw_tolerance,
        ) = _C11_ANCHORS[tier]
        self.name = f"c11_{tier}"
        acc_norm = max(0.0, min(100.0, accuracy)) / 100.0
        mlt = 2.0 - acc_norm * 1.5
        self.aim_error = aim_error * mlt
        self.aim_error_locked = aim_error_locked * mlt
        self.reset()

    def reset(self, initial_yaw: float = 0.0, initial_pitch: float = 0.0) -> None:
        super().reset(initial_yaw, initial_pitch)
        self.time_ms = 0.0
        self.aim_uid = -1
        self.lock_ms = 0.0
        self.unseen_ms = 0.0
        self.reaction_left_ms = 0.0
        self.engaged_at_ms = -1e9
        self.has_engaged = False
        self.aim_valid = False
        self.prev_aim_yaw = 0.0
        self.err_yaw = 0.0
        self.err_pitch = 0.0
        self.err_goal_yaw = 0.0
        self.err_goal_pitch = 0.0
        self.err_timer_ms = 0.0
        self.burst_count = 0
        self.burst_rest_ms_left = 0.0

    def _profile_aim_error(self) -> float:
        t = max(0.0, self.lock_ms) / 1000.0
        return (self.aim_error - self.aim_error_locked) * math.exp(-self.aim_decay * t) + self.aim_error_locked

    def _engage(self, uid: int) -> None:
        if self.aim_uid != uid:
            self.aim_uid = uid
            self.lock_ms = 0.0
            self.unseen_ms = 0.0
            self.aim_valid = False
            a = self.rng.uniform(-PI, PI)
            r = self.rng.uniform(0.4, 1.0) * self.aim_error
            self.err_yaw = self.err_goal_yaw = math.cos(a) * r
            self.err_pitch = self.err_goal_pitch = math.sin(a) * r * 0.6
            self.err_timer_ms = 0.0
        hot = self.has_engaged and (self.time_ms - self.engaged_at_ms) < 2500.0
        self.reaction_left_ms = self.reaction_ms * (0.35 if hot else 1.0)
        self.engaged_at_ms = self.time_ms
        self.has_engaged = True
        self.burst_count = 0
        self.burst_rest_ms_left = 0.0

    def step(self, inp: AimInput) -> AimOutput:
        dt_ms = inp.dt_s * 1000.0
        self.time_ms += dt_ms
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - inp.dt_s)
        self.reaction_left_ms = max(0.0, self.reaction_left_ms - dt_ms)
        self.burst_rest_ms_left = max(0.0, self.burst_rest_ms_left - dt_ms)

        if not inp.has_los:
            self.unseen_ms += dt_ms
            if self.unseen_ms > 300.0:
                self.lock_ms = 0.0
            self.burst_count = 0
            return AimOutput(self.yaw, self.pitch, False)

        if self.aim_uid != inp.target_id:
            self._engage(inp.target_id)

        self.lock_ms += dt_ms
        self.unseen_ms = 0.0

        # Angular speed of target across view.
        angular = 0.0
        if self.aim_valid:
            angular = abs(wrap_angle_delta(inp.target_yaw - self.prev_aim_yaw)) / max(1.0, dt_ms) * 1000.0
        self.prev_aim_yaw = inp.target_yaw
        self.aim_valid = True

        self.err_timer_ms -= dt_ms
        if self.err_timer_ms <= 0.0:
            fresh = 0.5 if self.lock_ms < 500.0 else 1.0
            self.err_timer_ms = self.aim_interval_ms * fresh
            mag = self._profile_aim_error()
            mag *= 1.0 + min(3.0, angular) * 0.35 * (1.0 - self.lead)
            a = self.rng.uniform(-PI, PI)
            r = self.rng.uniform(0.4, 1.0) * mag
            self.err_goal_yaw = math.cos(a) * r
            self.err_goal_pitch = math.sin(a) * r * 0.6

        ease = 1.0 - math.exp(-dt_ms / 120.0)
        self.err_yaw += (self.err_goal_yaw - self.err_yaw) * ease
        self.err_pitch += (self.err_goal_pitch - self.err_pitch) * ease

        want_yaw = inp.target_yaw + self.err_yaw
        want_pitch = max(
            -PI * 0.5,
            min(PI * 0.5, inp.target_pitch + self.err_pitch - inp.recoil_anim_y * self.recoil_pull),
        )
        slew_step = self.track_rate_rad_ms * dt_ms
        self.yaw = approach_angle(self.yaw, want_yaw, slew_step)
        self.pitch = approach_angle(self.pitch, want_pitch, slew_step)

        yaw_err = abs(wrap_angle_delta(want_yaw - self.yaw))
        aimed = yaw_err < self.yaw_tolerance
        climb_uncomp = inp.recoil_anim_y * (1.0 - self.recoil_pull)
        recoil_ok = climb_uncomp <= self.recoil_settle
        burst_ok = self.burst_rest_ms_left <= 0.0
        fire = (
            aimed
            and self.reaction_left_ms <= 0.0
            and recoil_ok
            and burst_ok
            and inp.fire_cooldown_ready
            and self.fire_cooldown_s <= 0.0
        )
        if fire:
            self.burst_count += 1
            self.fire_cooldown_s = inp.weapon_fire_cooldown_s
            if self.burst_shots_cap > 0 and self.burst_count >= self.burst_shots_cap:
                self.burst_count = 0
                self.burst_rest_ms_left = self.burst_rest_ms * self.rng.uniform(0.7, 1.3)
        return AimOutput(self.yaw, self.pitch, fire)


ALL_MODEL_NAMES = (
    "oracle_aimbot",
    "cs2_proxy_expert",
    "c11_max",
    "c11_hard",
    "native_autobhop",
    "cs2_proxy_hard",
    "greedy_walk_baseline",
    "c11_normal",
    "simbots_pro_nn",
    "simbots_casual_nn",
    "c11_easy",
    "random_aimer",
)


def make_model(name: str, seed: int) -> BaseAimController:
    if name == "oracle_aimbot":
        return OracleAimbotController(seed)
    if name == "random_aimer":
        return RandomAimerController(seed)
    if name == "simbots_pro_nn":
        return SimbotsNnController(seed, "pro")
    if name == "simbots_casual_nn":
        return SimbotsNnController(seed, "casual")
    if name == "cs2_proxy_expert":
        return Cs2ProxyController(seed, "expert")
    if name == "cs2_proxy_hard":
        return Cs2ProxyController(seed, "hard")
    if name == "native_autobhop":
        return SimpleRateAimController(
            seed, "native_autobhop", yaw_rate=6.4, pitch_rate=4.8, fire_gate_rad=0.25, extra_cooldown_s=0.04
        )
    if name == "greedy_walk_baseline":
        return SimpleRateAimController(
            seed, "greedy_walk_baseline", yaw_rate=4.5, pitch_rate=3.8, fire_gate_rad=0.22, extra_cooldown_s=0.08
        )
    if name.startswith("c11_"):
        return C11LiveBotAimController(seed, name[4:])
    raise ValueError(f"Unknown aim model: {name}")
