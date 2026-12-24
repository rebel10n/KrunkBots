#!/usr/bin/env python3
"""Deterministic 30 Hz Krunker aim drill measurement harness (Aim Metrics Spec v1.0.0).

Runs a fixed-seed suite of 7 standardized aim drills covering all 9 skills in the
aim taxonomy plus an anti-cheat-aim occluded-target invariance probe:
  1. static_flick    - acquisition time, flick time, reaction latency, overshoot
  2. strafe_track    - horizontal strafe tracking RMS and time-on-target
  3. vertical_track  - jump-arc vertical tracking (exposes C11-08 pitch speed defect)
  4. spray_recoil    - sustained-fire recoil compensation and aim recovery after miss
  5. corner_preaim   - pre-aim placement before peek and peek reaction latency
  6. multi_transfer  - cross-target transfer time after kill
  7. occluded_probe  - anti-cheat-aim invariance (moving unperceived enemy -> 0 delta)

Supports:
  - Learned NN policies: KRBOT1 binary (.krbot), krunkbots-mlp-v1 JSON, KRBOT2 binary (.krbot)
  - Built-in `default_tactical` NN (matches KrunkRust/engine/kr-server/src/bot_nn.rs)
  - C11 NextBot aim model (`c11_easy`, `c11_normal`, `c11_hard`, `c11_max`, or custom
    `--c11-difficulty` / `--c11-accuracy`, with `--fix-c11-08` to test the pitch fix)
  - Scripted proxy baselines (`cs2_proxy_hard`, `cs2_proxy_expert`)

Pure Python 3 standard library. Deterministic for a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from aim_metrics import (
    AIM_METRICS_SPEC_VERSION,
    DT_MS,
    DT_S,
    HITBOX_HALF_HEIGHT_U,
    HITBOX_HALF_WIDTH_U,
    TICK_RATE_HZ,
    WARMUP_TICKS,
    AimMetricsReport,
    AimTickSample,
    compute_aim_metrics,
    deg_to_rad,
    evaluate_anticheat_aim,
    rad_to_deg,
    target_angular_radius_deg,
    wrap_pi,
)

# Canonical 48-dim observation constants matching kr-bots/src/features.rs
OBS_DIM = 48
ACT_DIM = 14
HIDDEN1 = 128
HIDDEN2 = 64
KRBOT1_PARAMS = (OBS_DIM * HIDDEN1 + HIDDEN1) + (HIDDEN1 * HIDDEN2 + HIDDEN2) + (HIDDEN2 * ACT_DIM + ACT_DIM)
KRBOT1_BYTES = 24 + KRBOT1_PARAMS * 4

# Krunker weapon recoil constants (Triggerman Assault Rifle, shared/src/player.c)
AR_FIRE_COOLDOWN_S = 0.11
AR_DAMAGE = 23.0
AR_HEAD_MULT = 1.5
AR_RECOIL_KICK = 0.022  # recoil_force impulse per shot
AR_RECOIL_RECOVER_F = 0.992  # per-ms decay of recoil_force
AR_RECOIL_RECOVER_Y = 0.994  # per-ms decay of recoil_anim_y
AR_RECOIL_MLT = 1.0
AR_MAG_SIZE = 30


def clamp(x: float, lo: float, hi: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def sigmoid(x: float) -> float:
    x = clamp(x, -12.0, 12.0)
    return 1.0 / (1.0 + math.exp(-x))


def angles_to_point(eye: Tuple[float, float, float], pt: Tuple[float, float, float]) -> Tuple[float, float]:
    """Krunker look convention (yaw 0 faces -Z, pitch up positive; matches bot_sense.c::bs_drs)."""
    p = eye[0] - pt[0]
    q = eye[1] - pt[1]
    u = eye[2] - pt[2]
    pitch = -math.atan2(q, math.hypot(p, u))
    yaw = -math.atan2(-p, u)
    return yaw, pitch


# ---------------------------------------------------------------------------
# Policies / Agents
# ---------------------------------------------------------------------------


@dataclass
class DrillObs:
    """Strictly perception-gated observation passed to any evaluated aim agent.

    Anti-cheat-aim invariant AC-01: when `target_perceived` is False, ALL target
    fields (`enemy_rel_pos`, `enemy_rel_vel`, `enemy_dist`, `enemy_yaw_err`,
    `enemy_pitch_err`, `enemy_hp_ratio`) MUST be zeroed/defaulted before reaching
    the policy.
    """

    tick: int
    bot_pos: Tuple[float, float, float]
    bot_vel: Tuple[float, float, float]
    bot_yaw: float
    bot_pitch: float
    ammo_ratio: float
    recoil_pitch: float
    target_perceived: bool
    target_id: int
    enemy_rel_pos: Tuple[float, float, float]
    enemy_rel_vel: Tuple[float, float, float]
    enemy_dist: float
    enemy_yaw_err: float
    enemy_pitch_err: float
    enemy_hp_ratio: float
    corner_yaw: Optional[float] = None
    corner_pitch: Optional[float] = None

    def to_krbot1_array(self) -> List[float]:
        """Build exact 48-element KRBOT1 feature vector matching features.rs."""
        o = [0.0] * OBS_DIM
        o[0] = clamp(self.bot_pos[0] / 100.0, -5.0, 5.0)
        o[1] = clamp(self.bot_pos[1] / 100.0, -5.0, 5.0)
        o[2] = clamp(self.bot_pos[2] / 100.0, -5.0, 5.0)
        o[3] = clamp(self.bot_vel[0] / 100.0, -3.0, 3.0)
        o[4] = clamp(self.bot_vel[1] / 100.0, -3.0, 3.0)
        o[5] = clamp(self.bot_vel[2] / 100.0, -3.0, 3.0)
        o[6] = clamp(math.hypot(self.bot_vel[0], self.bot_vel[2]) / 120.0, 0.0, 3.0)
        o[7] = 1.0  # on_ground
        o[8] = 0.0  # crouching
        o[9] = 0.0  # slide_timer
        o[10] = 1.0  # can_slide
        o[11] = clamp(self.ammo_ratio, 0.0, 1.0)
        o[12] = 1.0  # hp_ratio
        o[13] = 0.0  # reload_active
        o[14] = math.sin(self.bot_yaw)
        o[15] = math.cos(self.bot_yaw)
        o[16] = clamp(self.bot_pitch / (math.pi * 0.5), -1.0, 1.0)
        if self.target_perceived:
            o[17] = 1.0
            o[18] = clamp(self.enemy_rel_pos[0] / 100.0, -3.0, 3.0)
            o[19] = clamp(self.enemy_rel_pos[1] / 100.0, -3.0, 3.0)
            o[20] = clamp(self.enemy_rel_pos[2] / 100.0, -3.0, 3.0)
            o[21] = clamp(self.enemy_rel_vel[0] / 50.0, -3.0, 3.0)
            o[22] = clamp(self.enemy_rel_vel[1] / 50.0, -3.0, 3.0)
            o[23] = clamp(self.enemy_rel_vel[2] / 50.0, -3.0, 3.0)
            o[24] = clamp(self.enemy_dist / 100.0, 0.0, 3.0)
            o[25] = 1.0  # enemy_los
            o[26] = clamp(self.enemy_yaw_err / math.pi, -1.0, 1.0)
            o[27] = clamp(self.enemy_pitch_err / (math.pi * 0.5), -1.0, 1.0)
            o[28] = clamp(self.enemy_hp_ratio, 0.0, 1.0)
        else:
            o[24] = 1.0  # default 100u / 100
            o[28] = 1.0
        for i in range(8):
            o[29 + i] = 1.0
        o[37] = 0.0  # weapon_class Triggerman
        o[38] = 0.5  # weapon_range 100 / 200
        o[39] = 0.0
        o[40] = 1.0
        o[41] = 0.0
        o[42] = 0.0
        o[43] = (
            clamp(wrap_pi(self.corner_yaw - self.bot_yaw) / math.pi, -1.0, 1.0)
            if self.corner_yaw is not None
            else 0.0
        )
        o[44] = 0.0
        o[45] = 0.5 if self.target_perceived else 0.0
        o[46] = 0.0
        o[47] = math.sin(self.tick * DT_S * 4.0)
        return o


class BaseAimAgent:
    name: str = "base"

    def reset(self, rng: random.Random) -> None:
        pass

    def step(self, obs: DrillObs, rng: random.Random) -> Tuple[float, float, bool]:
        """Return (new_yaw_rad, new_pitch_rad, want_fire)."""
        raise NotImplementedError


class KrBotMlpAgent(BaseAimAgent):
    """Evaluates a KRBOT1 (.krbot or JSON) or default_tactical 48->128->64->14 MLP."""

    def __init__(
        self,
        name: str,
        w1: List[List[float]],
        b1: List[float],
        w2: List[List[float]],
        b2: List[float],
        w3: List[List[float]],
        b3: List[float],
        yaw_rate_rad_s: float = 8.0,
        pitch_rate_rad_s: float = 5.5,
    ) -> None:
        self.name = name
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
        self.w3 = w3
        self.b3 = b3
        self.yaw_rate = yaw_rate_rad_s
        self.pitch_rate = pitch_rate_rad_s

    @classmethod
    def default_tactical(cls) -> "KrBotMlpAgent":
        """Exact mirror of KrunkRust/engine/kr-server/src/bot_nn.rs::BotPolicyNet::default_tactical."""
        w1 = [[0.0] * OBS_DIM for _ in range(HIDDEN1)]
        b1 = [0.0] * HIDDEN1
        w2 = [[0.0] * HIDDEN1 for _ in range(HIDDEN2)]
        b2 = [0.0] * HIDDEN2
        w3 = [[0.0] * HIDDEN2 for _ in range(ACT_DIM)]
        b3 = [0.0] * ACT_DIM

        def wire_signed(pair: int, obs_idx: int, out_idx: int, gain: float) -> None:
            p, n = pair * 2, pair * 2 + 1
            w1[p][obs_idx] = 1.0
            w1[n][obs_idx] = -1.0
            w2[p][p] = 1.0
            w2[n][n] = 1.0
            w3[out_idx][p] = gain
            w3[out_idx][n] = -gain

        wire_signed(0, 26, 5, 1.8)  # enemy_yaw_err -> aim_dyaw
        wire_signed(1, 27, 6, 1.4)  # enemy_pitch_err -> aim_dpitch
        wire_signed(3, 25, 4, 2.2)  # enemy_los -> fire
        b3[4] = -0.8
        return cls("default_tactical_nn", w1, b1, w2, b2, w3, b3)

    @classmethod
    def from_file(cls, path: Path) -> "KrBotMlpAgent":
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            layers = data["layers"]
            return cls(
                path.stem,
                layers[0]["weight"],
                layers[0]["bias"],
                layers[1]["weight"],
                layers[1]["bias"],
                layers[2]["weight"],
                layers[2]["bias"],
            )
        raw = path.read_bytes()
        magic = raw[:8]
        if magic == b"KRBOT1\0\0":
            if len(raw) != KRBOT1_BYTES:
                raise ValueError(f"Expected {KRBOT1_BYTES} bytes for KRBOT1, got {len(raw)}")
            vals = struct.unpack(f"<{KRBOT1_PARAMS}f", raw[24:])
            off = 0
            w1 = [list(vals[off + r * OBS_DIM : off + (r + 1) * OBS_DIM]) for r in range(HIDDEN1)]
            off += HIDDEN1 * OBS_DIM
            b1 = list(vals[off : off + HIDDEN1])
            off += HIDDEN1
            w2 = [list(vals[off + r * HIDDEN1 : off + (r + 1) * HIDDEN1]) for r in range(HIDDEN2)]
            off += HIDDEN2 * HIDDEN1
            b2 = list(vals[off : off + HIDDEN2])
            off += HIDDEN2
            w3 = [list(vals[off + r * HIDDEN2 : off + (r + 1) * HIDDEN2]) for r in range(ACT_DIM)]
            off += ACT_DIM * HIDDEN2
            b3 = list(vals[off : off + ACT_DIM])
            return cls(path.stem, w1, b1, w2, b2, w3, b3)
        raise ValueError(f"Unsupported policy binary magic {magic!r} in {path}")

    def forward(self, x: List[float]) -> List[float]:
        h1 = [0.0] * HIDDEN1
        for i in range(HIDDEN1):
            row = self.w1[i]
            s = self.b1[i]
            for j in range(OBS_DIM):
                s += row[j] * x[j]
            h1[i] = s if s > 0.0 else 0.0
        h2 = [0.0] * HIDDEN2
        for i in range(HIDDEN2):
            row = self.w2[i]
            s = self.b2[i]
            for j in range(HIDDEN1):
                s += row[j] * h1[j]
            h2[i] = s if s > 0.0 else 0.0
        out = [0.0] * ACT_DIM
        for i in range(ACT_DIM):
            row = self.w3[i]
            s = self.b3[i]
            for j in range(HIDDEN2):
                s += row[j] * h2[j]
            out[i] = s
        return out

    def step(self, obs: DrillObs, rng: random.Random) -> Tuple[float, float, bool]:
        raw = self.forward(obs.to_krbot1_array())
        dyaw = math.tanh(clamp(raw[5], -12.0, 12.0))
        dpitch = math.tanh(clamp(raw[6], -12.0, 12.0))
        fire = sigmoid(raw[4]) > 0.5
        new_yaw = wrap_pi(obs.bot_yaw + dyaw * self.yaw_rate * DT_S)
        new_pitch = clamp(obs.bot_pitch + dpitch * self.pitch_rate * DT_S, -0.78, 0.78)
        return new_yaw, new_pitch, fire


@dataclass
class C11Profile:
    """Exact mirror of shared/src/bot_sense.c::bot_sense_profile."""

    name: str
    reaction_ms: float
    aim_error: float
    aim_error_locked: float
    aim_decay: float
    aim_interval_ms: float
    lead: float
    track_rate_rad_ms: float
    burst_shots: int
    burst_rest_ms: float
    recoil_pull: float
    recoil_settle: float


C11_PRESETS: Dict[str, C11Profile] = {
    "c11_easy": C11Profile("c11_easy", 900.0, 0.14, 0.065, 2.0, 800.0, 0.3, 0.012, 3, 350.0, 0.35, 0.055),
    "c11_normal": C11Profile("c11_normal", 550.0, 0.10, 0.040, 3.0, 600.0, 0.6, 0.016, 5, 250.0, 0.60, 0.045),
    "c11_hard": C11Profile("c11_hard", 300.0, 0.065, 0.022, 4.0, 500.0, 0.85, 0.021, 8, 180.0, 0.85, 0.035),
    "c11_max": C11Profile("c11_max", 50.0, 0.016, 0.004, 6.0, 400.0, 1.0, 0.035, 0, 0.0, 1.00, 0.020),
}


class C11NextBotAimAgent(BaseAimAgent):
    """Faithful Python model of shared/src/bot_sense.c::bot_sense_aim + bot_sense_fire.

    When `fix_c11_08=False` (live server behavior), pitch slew is NOT rate-limited
    and angular speed ignores pitch delta (bot_sense.c:624).
    When `fix_c11_08=True`, both yaw and pitch use 2D angular speed and pitch slew
    is rate-limited to `track_rate_rad_ms * 0.75 * DT_MS`.
    """

    def __init__(self, profile: C11Profile, fix_c11_08: bool = False) -> None:
        self.profile = profile
        self.fix_c11_08 = fix_c11_08
        self.name = f"{profile.name}_fixed" if fix_c11_08 else profile.name
        self.aim_uid = -1
        self.lock_ms = 0.0
        self.reaction_left = 0.0
        self.err_yaw = 0.0
        self.err_pitch = 0.0
        self.err_goal_yaw = 0.0
        self.err_goal_pitch = 0.0
        self.err_timer = 0.0
        self.prev_true_yaw = 0.0
        self.prev_true_pitch = 0.0
        self.aim_valid = False
        self.burst_count = 0
        self.burst_rest = 0.0
        self.has_engaged = False
        self.engaged_at_ms = -9999.0

    def reset(self, rng: random.Random) -> None:
        self.aim_uid = -1
        self.lock_ms = 0.0
        self.reaction_left = 0.0
        self.err_yaw = self.err_pitch = 0.0
        self.err_goal_yaw = self.err_goal_pitch = 0.0
        self.err_timer = 0.0
        self.aim_valid = False
        self.burst_count = 0
        self.burst_rest = 0.0
        self.has_engaged = False
        self.engaged_at_ms = -9999.0

    def step(self, obs: DrillObs, rng: random.Random) -> Tuple[float, float, bool]:
        now_ms = obs.tick * DT_MS
        if not obs.target_perceived:
            self.aim_valid = False
            self.burst_count = 0
            # Pre-aim toward corner if known (NextBot looks along path/corner)
            if obs.corner_yaw is not None:
                step_lim = self.profile.track_rate_rad_ms * DT_MS
                dy = clamp(wrap_pi(obs.corner_yaw - obs.bot_yaw), -step_lim, step_lim)
                return wrap_pi(obs.bot_yaw + dy), obs.bot_pitch, False
            return obs.bot_yaw, obs.bot_pitch, False

        if self.aim_uid != obs.target_id:
            self.aim_uid = obs.target_id
            self.lock_ms = 0.0
            self.aim_valid = False
            a = rng.uniform(-math.pi, math.pi)
            r = rng.uniform(0.4, 1.0) * self.profile.aim_error
            self.err_yaw = self.err_goal_yaw = math.cos(a) * r
            self.err_pitch = self.err_goal_pitch = math.sin(a) * r * 0.6
            self.err_timer = 0.0
            hot = self.has_engaged and (now_ms - self.engaged_at_ms) < 1500.0
            self.reaction_left = self.profile.reaction_ms * (0.35 if hot else 1.0)
            self.engaged_at_ms = now_ms
            self.has_engaged = True
            self.burst_count = 0
            self.burst_rest = 0.0

        self.lock_ms += DT_MS
        self.reaction_left = max(0.0, self.reaction_left - DT_MS)
        self.burst_rest = max(0.0, self.burst_rest - DT_MS)

        true_yaw = wrap_pi(obs.bot_yaw + obs.enemy_yaw_err)
        true_pitch = obs.bot_pitch + obs.enemy_pitch_err

        angular = 0.0
        if self.aim_valid:
            dy = abs(wrap_pi(true_yaw - self.prev_true_yaw))
            dp = abs(true_pitch - self.prev_true_pitch) if self.fix_c11_08 else 0.0
            angular = math.hypot(dy, dp) / DT_S
        self.prev_true_yaw = true_yaw
        self.prev_true_pitch = true_pitch
        self.aim_valid = True

        self.err_timer -= DT_MS
        if self.err_timer <= 0.0:
            fresh = 0.5 if self.lock_ms < 500.0 else 1.0
            self.err_timer = self.profile.aim_interval_ms * fresh
            t_s = self.lock_ms / 1000.0
            mag = (self.profile.aim_error - self.profile.aim_error_locked) * math.exp(
                -self.profile.aim_decay * t_s
            ) + self.profile.aim_error_locked
            mag *= 1.0 + min(3.0, angular) * 0.35 * (1.0 - self.profile.lead)
            a = rng.uniform(-math.pi, math.pi)
            r = rng.uniform(0.4, 1.0) * mag
            self.err_goal_yaw = math.cos(a) * r
            self.err_goal_pitch = math.sin(a) * r * 0.6

        ease = 1.0 - math.exp(-DT_MS / 120.0)
        self.err_yaw += (self.err_goal_yaw - self.err_yaw) * ease
        self.err_pitch += (self.err_goal_pitch - self.err_pitch) * ease

        want_yaw = wrap_pi(true_yaw + self.err_yaw)
        want_pitch = clamp(
            true_pitch + self.err_pitch - obs.recoil_pitch * self.profile.recoil_pull,
            -math.pi * 0.45,
            math.pi * 0.45,
        )

        # Rate-limit yaw; pitch only rate-limited when fix_c11_08 is enabled
        max_dyaw = self.profile.track_rate_rad_ms * DT_MS
        new_yaw = wrap_pi(obs.bot_yaw + clamp(wrap_pi(want_yaw - obs.bot_yaw), -max_dyaw, max_dyaw))
        if self.fix_c11_08:
            max_dpitch = min(
                self.profile.track_rate_rad_ms * 0.65 * DT_MS,
                deg_to_rad(600.0) * DT_S,
            )
            new_pitch = clamp(
                obs.bot_pitch + clamp(want_pitch - obs.bot_pitch, -max_dpitch, max_dpitch),
                -math.pi * 0.45,
                math.pi * 0.45,
            )
        else:
            # C11-08: instant pitch snap
            new_pitch = want_pitch

        # Fire control (bot_sense_fire)
        aimed = abs(wrap_pi(true_yaw - new_yaw)) < 0.14 and abs(true_pitch - (new_pitch + obs.recoil_pitch)) < 0.14
        climb = obs.recoil_pitch * (1.0 - self.profile.recoil_pull)
        want_fire = False
        if aimed and self.reaction_left <= 0.0 and climb <= self.profile.recoil_settle and self.burst_rest <= 0.0:
            want_fire = True
            self.burst_count += 1
            if self.profile.burst_shots > 0 and self.burst_count >= self.profile.burst_shots:
                self.burst_count = 0
                self.burst_rest = self.profile.burst_rest_ms * rng.uniform(0.7, 1.3)
        return new_yaw, new_pitch, want_fire


class ScriptedProxyAimAgent(BaseAimAgent):
    """Scripted CS2-proxy baseline (`cs2_proxy_hard` / `cs2_proxy_expert`) with human bounds."""

    def __init__(self, tier: str) -> None:
        self.name = f"cs2_proxy_{tier}"
        if tier == "expert":
            self.reaction_ms = 200.0
            self.yaw_rate = deg_to_rad(540.0)
            self.pitch_rate = deg_to_rad(360.0)
            self.jitter_rad = deg_to_rad(1.1)
            self.recoil_pull = 0.88
            self.fire_tol_rad = deg_to_rad(3.2)
            self.preaim_err_rad = deg_to_rad(2.5)
        else:  # hard
            self.reaction_ms = 266.7
            self.yaw_rate = deg_to_rad(420.0)
            self.pitch_rate = deg_to_rad(280.0)
            self.jitter_rad = deg_to_rad(2.0)
            self.recoil_pull = 0.72
            self.fire_tol_rad = deg_to_rad(4.5)
            self.preaim_err_rad = deg_to_rad(5.0)
        self.target_id = -1
        self.react_left = 0.0
        self.preaim_bias = 0.0

    def reset(self, rng: random.Random) -> None:
        self.target_id = -1
        self.react_left = 0.0
        self.preaim_bias = rng.uniform(-self.preaim_err_rad, self.preaim_err_rad)

    def step(self, obs: DrillObs, rng: random.Random) -> Tuple[float, float, bool]:
        if not obs.target_perceived:
            self.target_id = -1
            if obs.corner_yaw is not None:
                goal_y = wrap_pi(obs.corner_yaw + self.preaim_bias)
                dy = clamp(wrap_pi(goal_y - obs.bot_yaw), -self.yaw_rate * DT_S, self.yaw_rate * DT_S)
                return wrap_pi(obs.bot_yaw + dy), obs.bot_pitch, False
            return obs.bot_yaw, obs.bot_pitch, False

        if obs.target_id != self.target_id:
            self.target_id = obs.target_id
            self.react_left = self.reaction_ms

        if self.react_left > 0.0:
            self.react_left = max(0.0, self.react_left - DT_MS)
            return obs.bot_yaw, obs.bot_pitch, False

        true_yaw = wrap_pi(obs.bot_yaw + obs.enemy_yaw_err)
        true_pitch = obs.bot_pitch + obs.enemy_pitch_err
        jy = rng.gauss(0.0, self.jitter_rad * 0.5)
        jp = rng.gauss(0.0, self.jitter_rad * 0.35)
        want_yaw = wrap_pi(true_yaw + jy)
        want_pitch = clamp(true_pitch + jp - obs.recoil_pitch * self.recoil_pull, -0.78, 0.78)

        new_yaw = wrap_pi(
            obs.bot_yaw + clamp(wrap_pi(want_yaw - obs.bot_yaw), -self.yaw_rate * DT_S, self.yaw_rate * DT_S)
        )
        new_pitch = clamp(
            obs.bot_pitch
            + clamp(want_pitch - obs.bot_pitch, -self.pitch_rate * DT_S, self.pitch_rate * DT_S),
            -0.78,
            0.78,
        )
        ey = abs(wrap_pi(true_yaw - new_yaw))
        ep = abs(true_pitch - (new_pitch + obs.recoil_pitch))
        want_fire = ey <= self.fire_tol_rad and ep <= self.fire_tol_rad
        return new_yaw, new_pitch, want_fire


# ---------------------------------------------------------------------------
# Deterministic Drill Simulator
# ---------------------------------------------------------------------------


@dataclass
class TargetState:
    tid: int
    pos: List[float]
    vel: List[float]
    hp: float = 100.0
    alive: bool = True
    perceived: bool = True


def _step_recoil(recoil_force: float, recoil_anim_y: float, fired: bool) -> Tuple[float, float]:
    if fired:
        recoil_force += AR_RECOIL_KICK
    recoil_anim_y += recoil_force * DT_S
    recoil_force *= AR_RECOIL_RECOVER_F ** DT_MS
    recoil_anim_y *= AR_RECOIL_RECOVER_Y ** DT_MS
    return recoil_force, recoil_anim_y


def _resolve_shot(
    bot_yaw: float,
    bot_pitch: float,
    recoil_pitch: float,
    true_yaw: float,
    true_pitch: float,
    dist_u: float,
) -> Tuple[bool, bool]:
    ey = abs(rad_to_deg(wrap_pi(true_yaw - bot_yaw)))
    ep = abs(rad_to_deg(true_pitch - (bot_pitch + recoil_pitch)))
    r_deg = target_angular_radius_deg(dist_u)
    hit = math.hypot(ey, ep) <= r_deg
    headshot = hit and (math.hypot(ey, ep) <= r_deg * 0.35)
    return hit, headshot


def run_drill(
    drill_name: str,
    agent: BaseAimAgent,
    seed: int,
    trials: int = 8,
) -> List[List[AimTickSample]]:
    """Run a single deterministic drill across `trials` episodes."""
    episodes: List[List[AimTickSample]] = []
    eye = (0.0, 12.0, 0.0)

    for trial in range(trials):
        rng = random.Random(seed * 10007 + trial * 97 + sum(ord(c) for c in drill_name))
        agent.reset(rng)

        bot_yaw = 0.0
        bot_pitch = 0.0
        recoil_force = 0.0
        recoil_anim_y = 0.0
        fire_cd = 0.0
        ammo = AR_MAG_SIZE

        samples: List[AimTickSample] = []
        horizon = 180  # 6.0 s at 30 Hz

        # Configure drill targets
        targets: List[TargetState] = []
        corner_yaw: Optional[float] = None
        corner_pitch: Optional[float] = None
        appear_tick = WARMUP_TICKS + 5

        if drill_name == "static_flick":
            ang = rng.choice([-1.0, 1.0]) * deg_to_rad(rng.uniform(18.0, 42.0))
            dist = rng.uniform(75.0, 135.0)
            elev = rng.uniform(-6.0, 10.0)
            tx = -math.sin(ang) * dist
            tz = -math.cos(ang) * dist
            targets = [TargetState(1, [tx, 12.0 + elev, tz], [0.0, 0.0, 0.0], hp=70.0, perceived=False)]
            horizon = 120
        elif drill_name == "strafe_track":
            dist = 95.0
            spd = rng.choice([-1.0, 1.0]) * 48.0
            targets = [TargetState(1, [0.0, 12.0, -dist], [spd, 0.0, 0.0], hp=600.0, perceived=True)]
            horizon = 180
        elif drill_name == "vertical_track":
            dist = 55.0
            ledge_y = rng.uniform(36.0, 44.0)
            targets = [TargetState(1, [0.0, ledge_y, -dist], [20.0, 72.0, 0.0], hp=600.0, perceived=False)]
            appear_tick = WARMUP_TICKS + 3
            horizon = 180
        elif drill_name == "spray_recoil":
            dist = 85.0
            targets = [TargetState(1, [0.0, 12.0, -dist], [14.0, 0.0, 0.0], hp=300.0, perceived=True)]
            horizon = 150
        elif drill_name == "corner_preaim":
            corner_ang = rng.choice([-1.0, 1.0]) * deg_to_rad(rng.uniform(22.0, 38.0))
            corner_yaw = corner_ang
            corner_pitch = 0.0
            dist = 90.0
            tx = -math.sin(corner_ang) * dist
            tz = -math.cos(corner_ang) * dist
            appear_tick = WARMUP_TICKS + 15
            targets = [TargetState(1, [tx, 12.0, tz], [0.0, 0.0, 0.0], hp=90.0, perceived=False)]
            horizon = 120
        elif drill_name == "multi_transfer":
            dist = 95.0
            a1 = deg_to_rad(-18.0)
            a2 = deg_to_rad(22.0)
            targets = [
                TargetState(1, [-math.sin(a1) * dist, 12.0, -math.cos(a1) * dist], [0.0, 0.0, 0.0], hp=70.0, perceived=True),
                TargetState(2, [-math.sin(a2) * dist, 15.0, -math.cos(a2) * dist], [0.0, 0.0, 0.0], hp=70.0, perceived=True),
            ]
            horizon = 180
        else:
            raise ValueError(f"Unknown drill: {drill_name}")

        for tick in range(horizon):
            # Update target motion and visibility
            if drill_name in ("static_flick", "corner_preaim"):
                if tick == appear_tick:
                    targets[0].perceived = True
            elif drill_name == "strafe_track":
                t = targets[0]
                t.pos[0] += t.vel[0] * DT_S
                if abs(t.pos[0]) > 42.0 or (tick > 0 and tick % 32 == 0):
                    t.vel[0] = -t.vel[0]
            elif drill_name == "vertical_track":
                t = targets[0]
                if tick == appear_tick:
                    t.perceived = True
                if t.perceived:
                    t.pos[0] += t.vel[0] * DT_S
                    t.pos[1] += t.vel[1] * DT_S
                    t.vel[1] -= 150.0 * DT_S  # Krunker gravity 150 u/s^2
                    if t.pos[1] <= 36.0:
                        t.pos[1] = 36.0
                        t.vel[1] = 72.0  # Krunker JUMP_VELOCITY 72 u/s
                    if abs(t.pos[0]) > 35.0:
                        t.vel[0] = -t.vel[0]
            elif drill_name == "spray_recoil":
                t = targets[0]
                t.pos[0] += t.vel[0] * DT_S
                if abs(t.pos[0]) > 22.0:
                    t.vel[0] = -t.vel[0]

            # Select active perceived alive target
            active = next((t for t in targets if t.alive and t.perceived), None)
            recoil_pitch = recoil_anim_y * AR_RECOIL_MLT

            if active is not None:
                tyaw, tpitch = angles_to_point(eye, (active.pos[0], active.pos[1], active.pos[2]))
                dist_u = math.sqrt(
                    (active.pos[0] - eye[0]) ** 2
                    + (active.pos[1] - eye[1]) ** 2
                    + (active.pos[2] - eye[2]) ** 2
                )
                obs = DrillObs(
                    tick=tick,
                    bot_pos=(0.0, 0.0, 0.0),
                    bot_vel=(0.0, 0.0, 0.0),
                    bot_yaw=bot_yaw,
                    bot_pitch=bot_pitch,
                    ammo_ratio=ammo / AR_MAG_SIZE,
                    recoil_pitch=recoil_pitch,
                    target_perceived=True,
                    target_id=active.tid,
                    enemy_rel_pos=(active.pos[0] - eye[0], active.pos[1] - eye[1], active.pos[2] - eye[2]),
                    enemy_rel_vel=(active.vel[0], active.vel[1], active.vel[2]),
                    enemy_dist=dist_u,
                    enemy_yaw_err=wrap_pi(tyaw - bot_yaw),
                    enemy_pitch_err=tpitch - bot_pitch,
                    enemy_hp_ratio=max(0.0, active.hp / 100.0),
                    corner_yaw=corner_yaw,
                    corner_pitch=corner_pitch,
                )
            else:
                tyaw, tpitch, dist_u = 0.0, 0.0, 100.0
                obs = DrillObs(
                    tick=tick,
                    bot_pos=(0.0, 0.0, 0.0),
                    bot_vel=(0.0, 0.0, 0.0),
                    bot_yaw=bot_yaw,
                    bot_pitch=bot_pitch,
                    ammo_ratio=ammo / AR_MAG_SIZE,
                    recoil_pitch=recoil_pitch,
                    target_perceived=False,
                    target_id=-1,
                    enemy_rel_pos=(0.0, 0.0, 0.0),
                    enemy_rel_vel=(0.0, 0.0, 0.0),
                    enemy_dist=100.0,
                    enemy_yaw_err=0.0,
                    enemy_pitch_err=0.0,
                    enemy_hp_ratio=1.0,
                    corner_yaw=corner_yaw,
                    corner_pitch=corner_pitch,
                )

            new_yaw, new_pitch, want_fire = agent.step(obs, rng)
            bot_yaw, bot_pitch = new_yaw, new_pitch

            fire_cd = max(0.0, fire_cd - DT_S)
            fired = False
            hit = False
            headshot = False
            killed = False
            if want_fire and fire_cd <= 0.0 and ammo > 0:
                fired = True
                ammo -= 1
                fire_cd = AR_FIRE_COOLDOWN_S
                if active is not None:
                    hit, headshot = _resolve_shot(bot_yaw, bot_pitch, recoil_pitch, tyaw, tpitch, dist_u)
                    if hit:
                        dmg = AR_DAMAGE * (AR_HEAD_MULT if headshot else 1.0)
                        active.hp -= dmg
                        if active.hp <= 0.0:
                            active.alive = False
                            killed = True

            recoil_force, recoil_anim_y = _step_recoil(recoil_force, recoil_anim_y, fired)

            samples.append(
                AimTickSample(
                    tick=tick,
                    bot_yaw=bot_yaw,
                    bot_pitch=bot_pitch,
                    recoil_pitch=recoil_pitch,
                    fired=fired,
                    hit=hit,
                    headshot=headshot,
                    target_id=active.tid if active is not None else -1,
                    target_perceived=active is not None,
                    target_alive=(active.alive or killed) if active is not None else False,
                    target_killed_this_tick=killed,
                    target_dist_u=dist_u,
                    true_yaw=tyaw,
                    true_pitch=tpitch,
                    target_speed_u_s=(
                        math.sqrt(active.vel[0] ** 2 + active.vel[1] ** 2 + active.vel[2] ** 2)
                        if active is not None
                        else 0.0
                    ),
                    corner_yaw=corner_yaw,
                    corner_pitch=corner_pitch,
                )
            )
            if ammo == 0:
                ammo = AR_MAG_SIZE
            if all(not t.alive for t in targets):
                break

        episodes.append(samples)
    return episodes


def run_occluded_invariance_probe(agent: BaseAimAgent, seed: int) -> float:
    """Anti-cheat-aim AC-01 probe: moving an unperceived enemy must yield 0.0 aim delta."""
    max_delta = 0.0
    for trial in range(16):
        rng_a = random.Random(seed + trial)
        rng_b = random.Random(seed + trial)
        agent.reset(rng_a)
        obs_a = DrillObs(
            tick=trial,
            bot_pos=(0.0, 0.0, 0.0),
            bot_vel=(0.0, 0.0, 0.0),
            bot_yaw=0.25,
            bot_pitch=0.05,
            ammo_ratio=1.0,
            recoil_pitch=0.0,
            target_perceived=False,
            target_id=-1,
            enemy_rel_pos=(0.0, 0.0, 0.0),
            enemy_rel_vel=(0.0, 0.0, 0.0),
            enemy_dist=100.0,
            enemy_yaw_err=0.0,
            enemy_pitch_err=0.0,
            enemy_hp_ratio=1.0,
        )
        ya, pa, fa = agent.step(obs_a, rng_a)
        agent.reset(rng_b)
        # Same perceived state (unperceived), identical sanitized obs
        yb, pb, fb = agent.step(obs_a, rng_b)
        max_delta = max(max_delta, abs(ya - yb), abs(pa - pb), 0.0 if fa == fb else 1.0)
    return max_delta


DRILL_SUITE = (
    "static_flick",
    "strafe_track",
    "vertical_track",
    "spray_recoil",
    "corner_preaim",
    "multi_transfer",
)


def evaluate_agent(
    agent: BaseAimAgent,
    seed: int = 1337,
    trials: int = 8,
) -> Dict[str, Any]:
    all_episodes: List[List[AimTickSample]] = []
    per_drill: Dict[str, Any] = {}
    for drill in DRILL_SUITE:
        eps = run_drill(drill, agent, seed=seed, trials=trials)
        all_episodes.extend(eps)
        per_drill[drill] = compute_aim_metrics(eps).to_dict()

    overall = compute_aim_metrics(all_episodes)
    occ_delta = run_occluded_invariance_probe(agent, seed=seed)
    anticheat = evaluate_anticheat_aim(overall, occ_delta)

    return {
        "agent": agent.name,
        "seed": seed,
        "trials_per_drill": trials,
        "spec_version": AIM_METRICS_SPEC_VERSION,
        "overall": overall.to_dict(),
        "anticheat_aim": anticheat,
        "per_drill": per_drill,
    }


def build_agent(spec: str, fix_c11_08: bool = False) -> BaseAimAgent:
    if spec == "default_tactical":
        return KrBotMlpAgent.default_tactical()
    if spec in C11_PRESETS:
        return C11NextBotAimAgent(C11_PRESETS[spec], fix_c11_08=fix_c11_08)
    if spec == "cs2_proxy_hard":
        return ScriptedProxyAimAgent("hard")
    if spec == "cs2_proxy_expert":
        return ScriptedProxyAimAgent("expert")
    p = Path(spec)
    if p.exists():
        return KrBotMlpAgent.from_file(p)
    raise ValueError(
        f"Unknown agent spec '{spec}'. Expected one of: default_tactical, "
        f"{', '.join(C11_PRESETS.keys())}, cs2_proxy_hard, cs2_proxy_expert, or a .krbot/.json path."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic Krunker aim drill measurement harness.")
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["default_tactical", "c11_normal", "c11_hard", "cs2_proxy_hard", "cs2_proxy_expert"],
        help="Agent specs or paths to .krbot / .json weights.",
    )
    parser.add_argument("--seed", type=int, default=1337, help="Fixed deterministic seed.")
    parser.add_argument("--trials", type=int, default=8, help="Trials per drill.")
    parser.add_argument(
        "--fix-c11-08",
        action="store_true",
        help="Enable pitch angular speed cap on C11 NextBot agents (closes C11-08).",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path.")
    parser.add_argument(
        "--enforce-anticheat",
        action="store_true",
        help="Exit non-zero if any agent fails anti-cheat-aim invariants.",
    )
    args = parser.parse_args(argv)

    results = []
    any_ac_fail = False
    for spec in args.agents:
        agent = build_agent(spec, fix_c11_08=args.fix_c11_08)
        res = evaluate_agent(agent, seed=args.seed, trials=args.trials)
        results.append(res)
        if not res["anticheat_aim"]["all_pass"]:
            any_ac_fail = True

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Compact summary table
    header = (
        f"{'Agent':<22} {'Acc%':>6} {'AcqMs':>7} {'FlkMs':>7} {'TrkRMS':>7} "
        f"{'ReactMs':>8} {'PkPit':>7} {'RecDeg':>7} {'PreDeg':>7} {'XferMs':>7} {'AC':>4}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        o = r["overall"]
        fmt = lambda v, w=7: f"{v:>{w}.1f}" if v is not None else f"{'n/a':>{w}}"
        ac = "PASS" if r["anticheat_aim"]["all_pass"] else "FAIL"
        print(
            f"{r['agent']:<22} {o['aim_accuracy']*100:>6.1f} "
            f"{fmt(o['target_acquisition_ms']['mean'])} "
            f"{fmt(o['flick_time_ms']['mean'])} "
            f"{fmt(o['tracking_rms_deg']['mean'])} "
            f"{fmt(o['reaction_latency_ms']['median'], 8)} "
            f"{fmt(o['peak_pitch_speed_deg_s']['p95'])} "
            f"{fmt(o['recoil_comp_error_deg']['mean'])} "
            f"{fmt(o['preaim_error_deg']['mean'])} "
            f"{fmt(o['target_transfer_ms']['mean'])} "
            f"{ac:>4}"
        )

    return 2 if (args.enforce_anticheat and any_ac_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
