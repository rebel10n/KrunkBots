#!/usr/bin/env python3
"""Human reaction latency wrapper and 30 Hz combat+aim trainer for KrunkBots.

Distinct module; does not overwrite aim_trainer.py, aim_models.py,
aim_drills.py, aim_bench.py, or aim_curriculum_drills.py.

Two responsibilities:
1. Parameterized shifted log-normal human reaction latency model
   (`HumanReactionConfig` + `HumanReactionBuffer` + `ReactionWrappedKrBotAgent`)
   matching KrunkRust/engine/kr-bots/src/humanize.rs (`ReactionLatencyConfig`
   and `ReactionLatencyState`). Never uses a constant delay and never edits
   AC-02 (`HUMAN_MIN_REACTION_MS = 150.0`).
2. `CombatAimEnv`: 30 Hz combat + movement training episodes featuring moving
   player velocity, strafing/jump-peeking enemies, weapon recoil kick and decay,
   Krunker hitbox angular geometry (`PLAYER_RADIUS = 2.45 u`), occlusion peeks,
   and active human reaction latency during rollouts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from aim_curriculum_drills import (
    AR_DAMAGE,
    AR_FIRE_COOLDOWN_S,
    AR_MAG_SIZE,
    AR_RECOIL_KICK,
    AR_RECOIL_RECOVER_Y,
    BaseAimAgent,
    DrillObs,
    KrBotMlpAgent,
    angles_to_point,
    evaluate_agent,
)
from aim_metrics import DT_S, TICK_RATE_HZ
from aim_trainer import (
    AIM_CURRICULUM_STAGES,
    AimDrillEnv,
    AimRewardWeights,
    _collect_aim_bc_batch,
    eval_transfer_probe,
    evaluate_all_stages,
    load_krbot1_model,
)
from trainer import (
    ACT_DIM,
    BINARY_ACTION_IDXS,
    CANONICAL_PARAM_COUNT,
    CONT_ACTION_IDXS,
    OBS_DIM,
    KrBotPolicyNet,
    build_feature_vector,
    export_krbot1_binary,
    export_krbot1_json,
    policy_kl_divergence,
    sha256_file,
    wrap_pi,
)

# Exact KrunkRust constants (engine/kr-server/src/simbots.rs)
SIMBOTS_MAX_AIM_YAW_RATE = 7.5
SIMBOTS_MAX_AIM_PITCH_RATE = 5.5
SIMBOTS_PRO_FIRE_GATE_RAD = 0.075  # 4.3 deg, matching 3.1-5.6 deg hitbox half-angle
PLAYER_RADIUS_U = 2.45
PLAYER_HEIGHT_U = 11.0
PLAYER_EYE_HEIGHT_U = 9.5
PLAYER_AIM_Y_OFFSET = 0.65 * PLAYER_HEIGHT_U - PLAYER_EYE_HEIGHT_U  # -2.35 u
DEFAULT_HUMAN_REF_PATH = SCRIPT_DIR.parent / "docs" / "human_aim_reference.json"


def _clamp_finite(x: float, lo: float, hi: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@dataclass(frozen=True)
class HumanReactionConfig:
    """Parameterized shifted log-normal human visual-motor reaction distribution.

    Delay drawn per target acquisition:
        d = clamp(base_s + exp(log_mu + log_sigma * Z), min_s, max_s)
    With defaults (base_s=0.130, median_offset_s=0.085, log_sigma=0.32):
      - theoretical median ~ 0.215 s (215 ms)
      - p10 ~ 0.186 s (186 ms)
      - p90 ~ 0.258 s (258 ms)
      - min_s = 0.150 s (AC-02 floor, never a constant)
      - max_s = 0.420 s
    Matches KrunkRust/engine/kr-bots/src/humanize.rs::ReactionLatencyConfig.
    """

    enabled: bool = True
    base_s: float = 0.130
    log_mu: float = math.log(0.085)
    log_sigma: float = 0.32
    min_s: float = 0.150
    max_s: float = 0.420
    reacquire_grace_s: float = 0.250
    source_reference_id: str = "shifted_lognormal_human_default_v1"
    reference_provisional: bool = True

    @classmethod
    def from_reference_json(cls, ref_path: Path) -> "HumanReactionConfig":
        """Load parameterized target metadata from human_aim_reference.json.

        If the reference file is provisional or lacks an attested reaction_latency_ms
        distribution, falls back cleanly to the parameterized human defaults while
        preserving provenance metadata so it is never baked in silently.
        """
        if not ref_path.exists():
            return cls()
        data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_id = str(data.get("reference_id", "unknown_ref"))
        provisional = bool(data.get("provisional", True))
        # Check if an attested reaction latency block is present in future re-measurements.
        metrics = data.get("metrics", {}) or {}
        rt_block = metrics.get("reaction_latency_ms") or {}
        med_ms = rt_block.get("median")
        if (not provisional) and isinstance(med_ms, (int, float)) and med_ms >= 150.0:
            med_s = float(med_ms) / 1000.0
            base_s = max(0.080, min(0.160, med_s - 0.085))
            offset_s = max(0.040, med_s - base_s)
            return cls(
                enabled=True,
                base_s=base_s,
                log_mu=math.log(offset_s),
                log_sigma=0.32,
                min_s=0.150,
                max_s=max(0.420, med_s + 0.200),
                reacquire_grace_s=0.250,
                source_reference_id=ref_id,
                reference_provisional=False,
            )
        return cls(
            source_reference_id=ref_id,
            reference_provisional=provisional,
        )

    def sample_delay_s(self, rng: random.Random) -> float:
        if not self.enabled:
            return 0.0
        # Box-Muller transform for deterministic seeded standard normal
        u1 = max(rng.random(), 1e-7)
        u2 = rng.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        z = _clamp_finite(z, -3.0, 3.0)
        offset = math.exp(_clamp_finite(self.log_mu + self.log_sigma * z, -6.0, 2.0))
        return _clamp_finite(self.base_s + offset, self.min_s, self.max_s)


class HumanReactionBuffer:
    """Stateful target-acquisition reaction gate mirroring Rust ReactionLatencyState."""

    def __init__(self, cfg: HumanReactionConfig) -> None:
        self.cfg = cfg
        self.active_has_target: bool = False
        self.last_target_id: int = -1
        self.lost_target_elapsed_s: float = 0.0
        self.reaction_remaining_s: float = 0.0
        self.drawn_delays_s: List[float] = []

    def reset(self) -> None:
        self.active_has_target = False
        self.last_target_id = -1
        self.lost_target_elapsed_s = 0.0
        self.reaction_remaining_s = 0.0

    def update(
        self,
        has_los_target: bool,
        target_id: int,
        dt: float,
        rng: random.Random,
    ) -> bool:
        """Advance timer and return True iff the bot has reacted to the current target."""
        if not self.cfg.enabled:
            return has_los_target

        dt = _clamp_finite(dt, 0.0, 0.1)
        if not has_los_target:
            if self.active_has_target:
                self.lost_target_elapsed_s += dt
                if self.lost_target_elapsed_s > self.cfg.reacquire_grace_s:
                    self.active_has_target = False
                    self.last_target_id = -1
                    self.reaction_remaining_s = 0.0
            return False

        # Target is currently visible in LOS.
        new_acquire = (not self.active_has_target) or (
            target_id >= 0 and self.last_target_id >= 0 and target_id != self.last_target_id
        )
        if new_acquire:
            delay = self.cfg.sample_delay_s(rng)
            self.reaction_remaining_s = delay
            self.drawn_delays_s.append(delay)
            self.active_has_target = True
            self.last_target_id = target_id
            self.lost_target_elapsed_s = 0.0
            return self.reaction_remaining_s <= 0.0

        self.lost_target_elapsed_s = 0.0
        if target_id >= 0:
            self.last_target_id = target_id
        self.reaction_remaining_s = max(0.0, self.reaction_remaining_s - dt)
        return self.reaction_remaining_s <= 0.0


def _sanitize_unreacted_obs(obs: DrillObs) -> DrillObs:
    """Zero out target-perception fields while inside human reaction window."""
    return DrillObs(
        tick=obs.tick,
        bot_pos=obs.bot_pos,
        bot_vel=obs.bot_vel,
        bot_yaw=obs.bot_yaw,
        bot_pitch=obs.bot_pitch,
        ammo_ratio=obs.ammo_ratio,
        recoil_pitch=obs.recoil_pitch,
        target_perceived=False,
        target_id=-1,
        enemy_rel_pos=(0.0, 0.0, 0.0),
        enemy_rel_vel=(0.0, 0.0, 0.0),
        enemy_dist=100.0,
        enemy_yaw_err=0.0,
        enemy_pitch_err=0.0,
        enemy_hp_ratio=1.0,
        corner_yaw=obs.corner_yaw,
        corner_pitch=obs.corner_pitch,
    )


class ReactionWrappedKrBotAgent(BaseAimAgent):
    """Wraps a KRBOT1 MLP policy with human reaction latency and optional fire gate."""

    def __init__(
        self,
        inner: KrBotMlpAgent,
        reaction_cfg: Optional[HumanReactionConfig] = None,
        fire_gate_rad: Optional[float] = SIMBOTS_PRO_FIRE_GATE_RAD,
        yaw_rate_rad_s: float = SIMBOTS_MAX_AIM_YAW_RATE,
        pitch_rate_rad_s: float = SIMBOTS_MAX_AIM_PITCH_RATE,
        label_suffix: str = "_human_rt",
    ) -> None:
        self.inner = inner
        self.inner.yaw_rate = yaw_rate_rad_s
        self.inner.pitch_rate = pitch_rate_rad_s
        self.reaction_cfg = reaction_cfg or HumanReactionConfig.from_reference_json(DEFAULT_HUMAN_REF_PATH)
        self.fire_gate_rad = fire_gate_rad
        self.name = f"{inner.name}{label_suffix}"
        self.buffer = HumanReactionBuffer(self.reaction_cfg)

    def reset(self, rng: random.Random) -> None:
        self.inner.reset(rng)
        self.buffer.reset()

    def step(self, obs: DrillObs, rng: random.Random) -> Tuple[float, float, bool]:
        reacted = self.buffer.update(
            has_los_target=obs.target_perceived,
            target_id=obs.target_id,
            dt=DT_S,
            rng=rng,
        )
        if not obs.target_perceived:
            return obs.bot_yaw, obs.bot_pitch, False
        if not reacted:
            # Inside human reaction window: do not move crosshair toward target or fire.
            return obs.bot_yaw, obs.bot_pitch, False

        new_yaw, new_pitch, want_fire = self.inner.step(obs, rng)
        if want_fire and self.fire_gate_rad is not None:
            if abs(obs.enemy_yaw_err) > self.fire_gate_rad or abs(obs.enemy_pitch_err) > self.fire_gate_rad * 1.35:
                want_fire = False
        return new_yaw, new_pitch, want_fire


class CombatAimEnv:
    """30 Hz Krunker-geometry combat + movement + recoil training environment.

    Exposes the exact 48-element KRBOT1 feature vector via `trainer.build_feature_vector`.
    Trains the policy to aim, recoil-compensate, track moving/peeking targets,
    and fire strictly inside the real player hitbox angular cone while respecting
    a stochastic human reaction latency buffer.
    """

    def __init__(
        self,
        horizon_ticks: int = 240,
        reaction_cfg: Optional[HumanReactionConfig] = None,
        fire_gate_rad: float = SIMBOTS_PRO_FIRE_GATE_RAD,
        enable_occlusion: bool = True,
        enable_recoil: bool = True,
        enable_bot_motion: bool = True,
    ) -> None:
        self.horizon_ticks = horizon_ticks
        self.reaction_cfg = reaction_cfg or HumanReactionConfig()
        self.fire_gate_rad = fire_gate_rad
        self.enable_occlusion = enable_occlusion
        self.enable_recoil = enable_recoil
        self.enable_bot_motion = enable_bot_motion
        self.buffer = HumanReactionBuffer(self.reaction_cfg)

        # Dynamic state
        self.tick = 0
        self.bot_pos = [0.0, 0.0, 0.0]
        self.bot_vel = [0.0, 0.0, 0.0]
        self.bot_yaw = 0.0
        self.bot_pitch = 0.0
        self.on_ground = True
        self.ammo = AR_MAG_SIZE
        self.reload_timer_s = 0.0
        self.fire_cooldown_s = 0.0
        self.recoil_pitch = 0.0
        self.bot_hp = 100.0

        self.target_id = 1
        self.target_pos = [0.0, 0.0, -45.0]
        self.target_vel = [0.0, 0.0, 0.0]
        self.target_hp = 100.0
        self.target_yaw_dir = 1.0
        self.target_base_y = 0.0
        self.target_speed = 24.0
        self.target_reversal_s = 1.0
        self.target_occluded_s = 0.0
        self.target_visible_s = 2.0
        self.target_has_los = True
        self.prev_ang_err = 0.0
        self.shots = 0
        self.hits = 0
        self.kills = 0
        self.bad_fires = 0

    def _spawn_target(self, rng: random.Random, wide_angle: bool = True) -> None:
        self.target_id += 1
        dist = rng.uniform(25.0, 85.0)
        yaw_span = 1.10 if wide_angle else 0.70
        yaw_off = rng.uniform(-yaw_span, yaw_span)
        pitch_off = rng.uniform(-0.18, 0.22)
        tyaw = wrap_pi(self.bot_yaw + yaw_off)
        self.target_pos = [
            self.bot_pos[0] - math.sin(tyaw) * dist,
            self.bot_pos[1] + math.sin(pitch_off) * dist * 0.35,
            self.bot_pos[2] - math.cos(tyaw) * dist,
        ]
        self.target_base_y = self.target_pos[1]
        self.target_speed = rng.uniform(0.0, 38.0)
        self.target_yaw_dir = 1.0 if rng.random() >= 0.5 else -1.0
        right_x = math.cos(tyaw)
        right_z = -math.sin(tyaw)
        self.target_vel = [
            right_x * self.target_speed * self.target_yaw_dir,
            0.0,
            right_z * self.target_speed * self.target_yaw_dir,
        ]
        self.target_hp = 100.0
        self.target_reversal_s = rng.uniform(0.55, 1.35)
        self.target_occluded_s = 0.0
        self.target_visible_s = rng.uniform(1.8, 3.8)
        self.target_has_los = True

    def _aim_angles(self) -> Tuple[float, float, float, float, float]:
        eye = (self.bot_pos[0], self.bot_pos[1] + PLAYER_EYE_HEIGHT_U, self.bot_pos[2])
        aim_pt = (
            self.target_pos[0],
            self.target_pos[1] + PLAYER_EYE_HEIGHT_U + PLAYER_AIM_Y_OFFSET,
            self.target_pos[2],
        )
        true_yaw, true_pitch = angles_to_point(eye, aim_pt)
        yaw_err = wrap_pi(true_yaw - self.bot_yaw)
        pitch_err = true_pitch - self.bot_pitch
        dist = math.sqrt(
            (aim_pt[0] - eye[0]) ** 2
            + (aim_pt[1] - eye[1]) ** 2
            + (aim_pt[2] - eye[2]) ** 2
        )
        return yaw_err, pitch_err, dist, true_yaw, true_pitch

    def _hitbox_half_angles(self, dist: float) -> Tuple[float, float]:
        d = max(dist, 5.0)
        yaw_half = max(0.045, min(0.22, math.atan2(PLAYER_RADIUS_U * 1.15, d)))
        pitch_half = max(0.075, min(0.32, math.atan2(PLAYER_HEIGHT_U * 0.45, d)))
        return yaw_half, pitch_half

    def _obs(self, reacted: bool) -> np.ndarray:
        yaw_err, pitch_err, dist, _, _ = self._aim_angles()
        visible = self.target_has_los and reacted
        if visible:
            rel_pos = [
                self.target_pos[0] - self.bot_pos[0],
                self.target_pos[1] - self.bot_pos[1],
                self.target_pos[2] - self.bot_pos[2],
            ]
            rel_vel = [
                self.target_vel[0] - self.bot_vel[0],
                self.target_vel[1] - self.bot_vel[1],
                self.target_vel[2] - self.bot_vel[2],
            ]
            e_dist = dist
            e_yaw = yaw_err
            e_pitch = pitch_err
            e_hp = self.target_hp / 100.0
        else:
            rel_pos = [0.0, 0.0, 0.0]
            rel_vel = [0.0, 0.0, 0.0]
            e_dist = 100.0
            e_yaw = 0.0
            e_pitch = 0.0
            e_hp = 1.0

        hspd = math.hypot(self.bot_vel[0], self.bot_vel[2])
        return np.asarray(
            build_feature_vector(
                self_pos=self.bot_pos,
                self_vel=self.bot_vel,
                self_speed=hspd,
                on_ground=self.on_ground,
                crouching=False,
                slide_timer=0.0,
                can_slide=True,
                ammo_ratio=self.ammo / AR_MAG_SIZE,
                hp_ratio=self.bot_hp / 100.0,
                reload_active=self.reload_timer_s > 0.0,
                yaw=self.bot_yaw,
                pitch=self.bot_pitch,
                has_enemy=visible,
                enemy_rel_pos=rel_pos,
                enemy_rel_vel=rel_vel,
                enemy_dist=e_dist,
                enemy_los=visible,
                enemy_yaw_err=e_yaw,
                enemy_pitch_err=e_pitch,
                enemy_hp_ratio=e_hp,
                rays_8=[1.0] * 8,
                weapon_class=0.0,
                weapon_range=100.0,
                bhop_chain=1.0 if hspd > 28.0 else 0.0,
                arc_clearance=1.0,
                threat_yaw_err=0.0,
                goal_dist=40.0,
                goal_yaw_err=0.0,
                next_turn_angle=0.0,
                stuck_ratio=0.0,
                behavior_code=0.5 if visible else 0.0,
                air_time=0.0 if self.on_ground else 0.25,
                strafe_phase=math.sin(self.tick * DT_S * 4.0),
            ),
            dtype=np.float32,
        )

    def reset(self, rng: random.Random) -> np.ndarray:
        self.tick = 0
        self.bot_pos = [0.0, 0.0, 0.0]
        self.bot_vel = [0.0, 0.0, 0.0]
        self.bot_yaw = rng.uniform(-math.pi, math.pi)
        self.bot_pitch = rng.uniform(-0.08, 0.08)
        self.on_ground = True
        self.ammo = AR_MAG_SIZE
        self.reload_timer_s = 0.0
        self.fire_cooldown_s = 0.0
        self.recoil_pitch = 0.0
        self.bot_hp = 100.0
        self.shots = 0
        self.hits = 0
        self.kills = 0
        self.bad_fires = 0
        self.buffer.reset()
        self._spawn_target(rng, wide_angle=True)
        yaw_err, pitch_err, _, _, _ = self._aim_angles()
        self.prev_ang_err = math.hypot(yaw_err, pitch_err)
        reacted = self.buffer.update(self.target_has_los, self.target_id, DT_S, rng)
        return self._obs(reacted)

    def step(
        self,
        move_z: float,
        move_x: float,
        dyaw_norm: float,
        dpitch_norm: float,
        want_fire: bool,
        want_reload: bool,
        rng: random.Random,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.tick += 1
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - DT_S)
        if self.reload_timer_s > 0.0:
            self.reload_timer_s = max(0.0, self.reload_timer_s - DT_S)
            if self.reload_timer_s <= 0.0:
                self.ammo = AR_MAG_SIZE
        elif want_reload and self.ammo < AR_MAG_SIZE:
            self.reload_timer_s = 1.2

        # Decay weapon recoil matching shared/src/player.c
        if self.enable_recoil:
            self.recoil_pitch *= AR_RECOIL_RECOVER_Y ** (DT_S * 1000.0)
        else:
            self.recoil_pitch = 0.0

        # Apply bot movement (simplified horizontal strafe momentum)
        if self.enable_bot_motion:
            fwd_x = -math.sin(self.bot_yaw)
            fwd_z = -math.cos(self.bot_yaw)
            rgt_x = math.cos(self.bot_yaw)
            rgt_z = -math.sin(self.bot_yaw)
            target_vx = (fwd_x * move_z + rgt_x * move_x) * 34.0
            target_vz = (fwd_z * move_z + rgt_z * move_x) * 34.0
            self.bot_vel[0] = self.bot_vel[0] * 0.72 + target_vx * 0.28
            self.bot_vel[2] = self.bot_vel[2] * 0.72 + target_vz * 0.28
            self.bot_pos[0] += self.bot_vel[0] * DT_S
            self.bot_pos[2] += self.bot_vel[2] * DT_S

        # Update enemy motion & peek/occlusion cycle
        if self.target_occluded_s > 0.0:
            self.target_occluded_s -= DT_S
            self.target_has_los = False
            if self.target_occluded_s <= 0.0:
                self.target_has_los = True
                self.target_visible_s = rng.uniform(1.8, 3.6)
        else:
            self.target_visible_s -= DT_S
            if self.enable_occlusion and self.target_visible_s <= 0.0:
                self.target_occluded_s = rng.uniform(0.35, 0.85)
                self.target_has_los = False

        self.target_reversal_s -= DT_S
        if self.target_reversal_s <= 0.0:
            self.target_reversal_s = rng.uniform(0.55, 1.35)
            self.target_yaw_dir *= -1.0
            self.target_vel[0] = -self.target_vel[0]
            self.target_vel[2] = -self.target_vel[2]

        self.target_pos[0] += self.target_vel[0] * DT_S
        self.target_pos[2] += self.target_vel[2] * DT_S
        # Periodic jump peek
        self.target_pos[1] = self.target_base_y + max(0.0, math.sin(self.tick * DT_S * 3.1)) * 5.0

        # Apply bot aim delta with exact KrunkRust MAX_AIM_* rates
        self.bot_yaw = wrap_pi(self.bot_yaw + _clamp_finite(dyaw_norm, -1.0, 1.0) * SIMBOTS_MAX_AIM_YAW_RATE * DT_S)
        self.bot_pitch = _clamp_finite(
            self.bot_pitch + _clamp_finite(dpitch_norm, -1.0, 1.0) * SIMBOTS_MAX_AIM_PITCH_RATE * DT_S,
            -0.78,
            0.78,
        )

        # Reaction latency gate
        reacted = self.buffer.update(self.target_has_los, self.target_id, DT_S, rng)
        yaw_err, pitch_err, dist, _, _ = self._aim_angles()
        eff_pitch_err = pitch_err - self.recoil_pitch
        ang_err = math.hypot(yaw_err, eff_pitch_err)
        yaw_half, pitch_half = self._hitbox_half_angles(dist)

        reward = 0.0
        killed = False
        if self.target_has_los and reacted:
            progress = max(-0.4, min(0.4, self.prev_ang_err - ang_err))
            reward += 2.2 * progress
            if ang_err < max(yaw_half, pitch_half) * 1.5:
                reward += 0.25 * math.cos(min(1.5, yaw_err)) * math.cos(min(1.5, eff_pitch_err))
            if self.prev_ang_err > 0.02 and ang_err > 0.02:
                # Slight overshoot discouragement
                reward -= 0.02 * max(0.0, ang_err - self.prev_ang_err)
        self.prev_ang_err = ang_err

        # Firing logic matching real Krunker hitbox + AR recoil
        if want_fire and self.fire_cooldown_s <= 0.0 and self.reload_timer_s <= 0.0 and self.ammo > 0:
            self.ammo -= 1
            self.shots += 1
            self.fire_cooldown_s = AR_FIRE_COOLDOWN_S
            if self.enable_recoil:
                self.recoil_pitch += AR_RECOIL_KICK
            if self.target_has_los and reacted and abs(yaw_err) <= yaw_half and abs(eff_pitch_err) <= pitch_half:
                self.hits += 1
                self.target_hp -= AR_DAMAGE
                reward += 1.4
                if self.target_hp <= 0.0:
                    self.kills += 1
                    killed = True
                    reward += 3.0
                    self._spawn_target(rng, wide_angle=True)
                    yaw_err, pitch_err, _, _, _ = self._aim_angles()
                    self.prev_ang_err = math.hypot(yaw_err, pitch_err)
            else:
                self.bad_fires += 1
                reward -= 0.30 if (not self.target_has_los or not reacted) else 0.18

        if self.ammo == 0 and want_reload and self.reload_timer_s <= 0.0:
            reward += 0.20

        done = self.tick >= self.horizon_ticks
        next_obs = self._obs(reacted)
        return next_obs, reward, done, {
            "shots": self.shots,
            "hits": self.hits,
            "kills": self.kills,
            "bad_fires": self.bad_fires,
            "killed": killed,
            "ang_err": ang_err,
            "on_target": abs(yaw_err) <= yaw_half and abs(eff_pitch_err) <= pitch_half,
        }


def _collect_combat_bc(
    n_episodes: int,
    seed: int,
    reaction_cfg: HumanReactionConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate human-paced combat BC targets with tight hitbox fire gating."""
    rng = random.Random(seed)
    env = CombatAimEnv(horizon_ticks=180, reaction_cfg=reaction_cfg)
    obs_list: List[np.ndarray] = []
    cont_list: List[np.ndarray] = []
    bin_list: List[np.ndarray] = []
    for _ in range(n_episodes):
        obs = env.reset(rng)
        for _t in range(env.horizon_ticks):
            yaw_err, pitch_err, dist, _, _ = env._aim_angles()
            eff_pitch = pitch_err - env.recoil_pitch
            yaw_half, pitch_half = env._hitbox_half_angles(dist)
            visible = env.target_has_los and env.buffer.reaction_remaining_s <= 0.0
            if visible:
                dyaw = _clamp_finite(yaw_err / (SIMBOTS_MAX_AIM_YAW_RATE * DT_S) + rng.gauss(0.0, 0.04), -1.0, 1.0)
                dpitch = _clamp_finite(eff_pitch / (SIMBOTS_MAX_AIM_PITCH_RATE * DT_S) + rng.gauss(0.0, 0.04), -1.0, 1.0)
                fire = 1.0 if (abs(yaw_err) <= yaw_half * 0.92 and abs(eff_pitch) <= pitch_half * 0.92) else 0.0
                strafe = 0.7 if ((env.tick // 25) % 2 == 0) else -0.7
            else:
                dyaw = 0.0
                dpitch = 0.0
                fire = 0.0
                strafe = 0.0
            move_z = 0.35 if visible else 0.0
            reload_b = 1.0 if env.ammo == 0 else 0.0

            obs_list.append(obs.copy())
            cont = np.zeros(len(CONT_ACTION_IDXS), dtype=np.float32)
            # CONT_ACTION_IDXS order in trainer.py: move_z, move_x, aim_dyaw, aim_dpitch, ...
            cont[0] = move_z
            cont[1] = strafe
            cont[2] = dyaw
            cont[3] = dpitch
            cont_list.append(cont)

            b = np.zeros(len(BINARY_ACTION_IDXS), dtype=np.float32)
            # BINARY_ACTION_IDXS: jump, crouch, fire, reload (fire is idx 2, reload idx 3)
            b[2] = fire
            b[3] = reload_b
            bin_list.append(b)

            obs, _, done, _ = env.step(move_z, strafe, dyaw, dpitch, fire > 0.5, reload_b > 0.5, rng)
            if done:
                break
    return np.asarray(obs_list), np.asarray(cont_list), np.asarray(bin_list)


def _train_mixed_combat(
    init_weights: Path,
    out_dir: Path,
    seed: int = 20261224,
    bc_epochs: int = 24,
    ppo_epochs: int = 40,
    episodes_per_epoch: int = 8,
    eval_seed: int = 991100,
    eval_episodes_per_stage: int = 12,
    lr: float = 3e-4,
    kl_coef: float = 0.12,
) -> Dict[str, Any]:
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    device = torch.device("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    reaction_cfg = HumanReactionConfig.from_reference_json(DEFAULT_HUMAN_REF_PATH)
    policy = load_krbot1_model(init_weights).to(device)
    anchor = load_krbot1_model(init_weights).to(device)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    # Evaluate BEFORE on the exact same drill suite & seed as run3
    before_drill = evaluate_all_stages(policy, device, episodes_per_stage=eval_episodes_per_stage, horizon=180, seed=eval_seed)
    before_xfer = eval_transfer_probe(policy, device, seed=eval_seed + 50000, episodes=40)

    t0 = time.monotonic()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    # 1. Mixed BC warmup (aim drills + real combat episodes with recoil & reaction delay)
    drill_obs_parts = []
    drill_act_parts = []
    for st in AIM_CURRICULUM_STAGES:
        do, da = _collect_aim_bc_batch(st, episodes=6, horizon=180, seed=seed + 101 + st.stage_id)
        drill_obs_parts.append(do)
        drill_act_parts.append(da)
    obs_drill = np.concatenate(drill_obs_parts, axis=0)
    act_drill = np.concatenate(drill_act_parts, axis=0)
    cont_drill = act_drill[:, CONT_ACTION_IDXS]
    bin_drill = act_drill[:, BINARY_ACTION_IDXS]
    obs_comb, cont_comb, bin_comb = _collect_combat_bc(
        n_episodes=36, seed=seed + 202, reaction_cfg=reaction_cfg
    )
    bc_obs = torch.from_numpy(np.concatenate([obs_drill, obs_comb], axis=0))
    bc_cont = torch.from_numpy(np.concatenate([cont_drill, cont_comb], axis=0))
    bc_bin = torch.from_numpy(np.concatenate([bin_drill, bin_comb], axis=0))
    pos_weight = torch.tensor([1.0, 1.0, 6.0, 2.0], dtype=torch.float32)

    policy.train()
    n_bc = bc_obs.shape[0]
    bc_batch = 256
    for _ep in range(bc_epochs):
        perm = torch.randperm(n_bc)
        for i in range(0, n_bc, bc_batch):
            idx = perm[i : i + bc_batch]
            raw = policy.actor_forward(bc_obs[idx])
            cont_pred = torch.tanh(raw[:, CONT_ACTION_IDXS])
            bin_logits = raw[:, BINARY_ACTION_IDXS]
            loss_cont = F.mse_loss(cont_pred, bc_cont[idx])
            loss_bin = F.binary_cross_entropy_with_logits(bin_logits, bc_bin[idx], pos_weight=pos_weight)
            loss = loss_cont + 0.5 * loss_bin
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

    post_bc_drill = evaluate_all_stages(policy, device, episodes_per_stage=eval_episodes_per_stage, horizon=180, seed=eval_seed)
    post_bc_xfer = eval_transfer_probe(policy, device, seed=eval_seed + 50000, episodes=40)

    # 2. Mixed AWR fine-tuning on CombatAimEnv (with recoil, occlusion, tight hitbox, reaction latency)
    # Mix teacher combat demonstrations inside each epoch to prevent policy collapse.
    env = CombatAimEnv(horizon_ticks=240, reaction_cfg=reaction_cfg)
    curve_rows: List[Dict[str, Any]] = []
    total_combat_eps = 0

    for ep in range(ppo_epochs):
        ep_obs: List[np.ndarray] = []
        ep_act_raw: List[np.ndarray] = []
        ep_rew: List[float] = []
        ep_shots = 0
        ep_hits = 0
        ep_kills = 0
        ep_bad = 0

        policy.eval()
        for _ in range(episodes_per_epoch):
            total_combat_eps += 1
            obs = env.reset(rng)
            for _t in range(env.horizon_ticks):
                with torch.no_grad():
                    raw = policy.actor_forward(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
                dyaw = float(np.clip(np.tanh(raw[5]) + rng.gauss(0.0, 0.05), -1.0, 1.0))
                dpitch = float(np.clip(np.tanh(raw[6]) + rng.gauss(0.0, 0.04), -1.0, 1.0))
                move_z = float(np.tanh(raw[0]))
                move_x = float(np.tanh(raw[1]))
                fire_p = 1.0 / (1.0 + math.exp(-float(np.clip(raw[4], -12.0, 12.0))))
                want_fire = rng.random() < fire_p
                want_reload = raw[7] > 0.0

                next_obs, rew, done, info = env.step(
                    move_z, move_x, dyaw, dpitch, want_fire, want_reload, rng
                )
                ep_obs.append(obs)
                ep_act_raw.append(np.array([move_z, move_x, dyaw, dpitch, 1.0 if want_fire else 0.0], dtype=np.float32))
                ep_rew.append(rew)
                obs = next_obs
                if done:
                    break
            ep_shots += env.shots
            ep_hits += env.hits
            ep_kills += env.kills
            ep_bad += env.bad_fires

        # Returns (simple discounted advantage)
        gamma = 0.98
        rets = np.zeros(len(ep_rew), dtype=np.float32)
        g = 0.0
        for i in range(len(ep_rew) - 1, -1, -1):
            g = ep_rew[i] + gamma * g
            rets[i] = g
        adv = (rets - rets.mean()) / (rets.std() + 1e-6)

        obs_t = torch.from_numpy(np.asarray(ep_obs, dtype=np.float32))
        act_t = torch.from_numpy(np.asarray(ep_act_raw, dtype=np.float32))
        adv_t = torch.from_numpy(adv)

        policy.train()
        n_s = obs_t.shape[0]
        bs = 256
        for _ in range(2):
            perm = torch.randperm(n_s)
            for i in range(0, n_s, bs):
                idx = perm[i : i + bs]
                raw = policy.actor_forward(obs_t[idx])
                with torch.no_grad():
                    ref_raw = anchor.actor_forward(obs_t[idx])
                cont_pred = torch.tanh(raw[:, [0, 1, 5, 6]])
                aim_mse = ((cont_pred - act_t[idx, :4]) ** 2).mean(dim=1)
                fire_bce = F.binary_cross_entropy_with_logits(
                    raw[:, 4], act_t[idx, 4], reduction="none"
                )
                # Locomotion-only KL tether (preserve bhop/strafe without suppressing fire)
                loco_kl = ((torch.tanh(raw[:, [0, 1]]) - torch.tanh(ref_raw[:, [0, 1]])) ** 2).mean()
                # Advantage-Weighted Regression (AWR): strictly positive weights so MSE
                # can never invert gradient and blow up aim logits.
                awr_w = torch.exp(adv_t[idx].clamp(-2.0, 2.0)).clamp(0.1, 4.0)
                awr_w = awr_w / (awr_w.mean() + 1e-6)
                pg_loss = ((aim_mse + 0.35 * fire_bce) * awr_w).mean()
                # Also keep a small anchor on fire logit only when reward was positive.
                loss = pg_loss + kl_coef * loco_kl
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()

        hit_acc = (ep_hits / ep_shots) if ep_shots > 0 else 0.0
        curve_rows.append({
            "epoch": ep + 1,
            "combat_episodes_total": total_combat_eps,
            "combat_shots": ep_shots,
            "combat_hits": ep_hits,
            "combat_hit_acc": round(hit_acc, 4),
            "combat_kills": ep_kills,
            "combat_bad_fires": ep_bad,
            "mean_step_reward": round(float(np.mean(ep_rew)), 4),
        })

    wall_s = time.monotonic() - t0

    after_drill = evaluate_all_stages(policy, device, episodes_per_stage=eval_episodes_per_stage, horizon=180, seed=eval_seed)
    after_xfer = eval_transfer_probe(policy, device, seed=eval_seed + 50000, episodes=40)

    # Export KRBOT1 binary + JSON
    bin_path = out_dir / "policy_weights.krbot"
    json_path = out_dir / "policy_weights.json"
    export_krbot1_binary(policy, bin_path)
    export_krbot1_json(policy, json_path, str(out_dir.name), int(seed), {})
    bin_sha = sha256_file(bin_path)
    bin_size = bin_path.stat().st_size

    # Write CSV curve
    curve_path = out_dir / "combat_curve.csv"
    if curve_rows:
        with curve_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(curve_rows[0].keys()))
            w.writeheader()
            w.writerows(curve_rows)

    # Run independent aim_curriculum_drills.py check WITH and WITHOUT human reaction wrapper
    raw_agent = KrBotMlpAgent.from_file(bin_path)
    wrapped_agent = ReactionWrappedKrBotAgent(
        KrBotMlpAgent.from_file(bin_path),
        reaction_cfg=reaction_cfg,
        fire_gate_rad=SIMBOTS_PRO_FIRE_GATE_RAD,
    )
    drill_unwrapped = evaluate_agent(raw_agent, seed=seed, trials=20)
    drill_wrapped = evaluate_agent(wrapped_agent, seed=seed, trials=20)

    delays_ms = [round(d * 1000.0, 2) for d in wrapped_agent.buffer.drawn_delays_s]
    delays_arr = np.asarray(delays_ms, dtype=np.float64) if delays_ms else np.asarray([])
    rt_stats = {
        "n_draws": int(len(delays_ms)),
        "min_ms": round(float(delays_arr.min()), 2) if len(delays_arr) else None,
        "p10_ms": round(float(np.percentile(delays_arr, 10)), 2) if len(delays_arr) else None,
        "median_ms": round(float(np.median(delays_arr)), 2) if len(delays_arr) else None,
        "p90_ms": round(float(np.percentile(delays_arr, 90)), 2) if len(delays_arr) else None,
        "max_ms": round(float(delays_arr.max()), 2) if len(delays_arr) else None,
        "std_ms": round(float(delays_arr.std()), 2) if len(delays_arr) else None,
    }

    report = {
        "run_id": out_dir.name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "eval_seed": eval_seed,
        "bc_epochs": bc_epochs,
        "bc_drill_episodes": 24,
        "bc_combat_episodes": 36,
        "ppo_epochs": ppo_epochs,
        "ppo_combat_episodes": total_combat_eps,
        "wall_s": round(wall_s, 2),
        "init_weights": str(init_weights),
        "reaction_cfg": asdict(reaction_cfg),
        "fire_gate_rad": SIMBOTS_PRO_FIRE_GATE_RAD,
        "drawn_rt_stats": rt_stats,
        "exported_krbot": {
            "path": str(bin_path),
            "size_bytes": bin_size,
            "sha256": bin_sha,
            "param_count": CANONICAL_PARAM_COUNT,
        },
        "before_drill": before_drill,
        "before_xfer": before_xfer,
        "post_bc_drill": post_bc_drill,
        "post_bc_xfer": post_bc_xfer,
        "after_drill": after_drill,
        "after_xfer": after_xfer,
        "curriculum_drills_unwrapped": drill_unwrapped,
        "curriculum_drills_wrapped": drill_wrapped,
        "curve": curve_rows,
    }
    report_path = out_dir / "combat_train_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Human reaction wrapper & combat+aim trainer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval-ac02", help="Compare unwrapped vs reaction-wrapped .krbot on aim_curriculum_drills.")
    p_eval.add_argument("--weights", type=Path, required=True)
    p_eval.add_argument("--seed", type=int, default=20261224)
    p_eval.add_argument("--trials", type=int, default=20)
    p_eval.add_argument("--json-out", type=Path, default=None)

    p_train = sub.add_parser("train-combat", help="Train mixed aim+combat policy with reaction latency.")
    p_train.add_argument("--init-weights", type=Path, required=True)
    p_train.add_argument("--out-dir", type=Path, required=True)
    p_train.add_argument("--seed", type=int, default=20261224)
    p_train.add_argument("--bc-epochs", type=int, default=24)
    p_train.add_argument("--ppo-epochs", type=int, default=40)
    p_train.add_argument("--episodes-per-epoch", type=int, default=8)
    p_train.add_argument("--eval-seed", type=int, default=991100)

    args = parser.parse_args()
    if args.cmd == "eval-ac02":
        ref_cfg = HumanReactionConfig.from_reference_json(DEFAULT_HUMAN_REF_PATH)
        raw = KrBotMlpAgent.from_file(args.weights)
        wrapped = ReactionWrappedKrBotAgent(KrBotMlpAgent.from_file(args.weights), reaction_cfg=ref_cfg)
        res_raw = evaluate_agent(raw, seed=args.seed, trials=args.trials)
        res_wrap = evaluate_agent(wrapped, seed=args.seed, trials=args.trials)
        delays_ms = [round(d * 1000.0, 2) for d in wrapped.buffer.drawn_delays_s]
        arr = np.asarray(delays_ms, dtype=np.float64) if delays_ms else np.asarray([])
        out = {
            "weights": str(args.weights),
            "reaction_cfg": asdict(ref_cfg),
            "drawn_rt_stats": {
                "n_draws": int(len(delays_ms)),
                "min_ms": round(float(arr.min()), 2) if len(arr) else None,
                "p10_ms": round(float(np.percentile(arr, 10)), 2) if len(arr) else None,
                "median_ms": round(float(np.median(arr)), 2) if len(arr) else None,
                "p90_ms": round(float(np.percentile(arr, 90)), 2) if len(arr) else None,
                "max_ms": round(float(arr.max()), 2) if len(arr) else None,
                "std_ms": round(float(arr.std()), 2) if len(arr) else None,
            },
            "unwrapped": res_raw,
            "wrapped": res_wrap,
        }
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(
            f"unwrapped: react_med={res_raw['overall']['reaction_latency_ms']['median']} "
            f"ac02={res_raw['anticheat_aim']['checks']['ac02_reaction_latency_floor']['pass']} "
            f"all_ac={res_raw['anticheat_aim']['all_pass']}"
        )
        print(
            f"wrapped:   react_med={res_wrap['overall']['reaction_latency_ms']['median']} "
            f"ac02={res_wrap['anticheat_aim']['checks']['ac02_reaction_latency_floor']['pass']} "
            f"all_ac={res_wrap['anticheat_aim']['all_pass']} "
            f"rt_std_ms={out['drawn_rt_stats']['std_ms']}"
        )
        return 0 if res_wrap["anticheat_aim"]["all_pass"] else 2

    if args.cmd == "train-combat":
        rep = _train_mixed_combat(
            init_weights=args.init_weights,
            out_dir=args.out_dir,
            seed=args.seed,
            bc_epochs=args.bc_epochs,
            ppo_epochs=args.ppo_epochs,
            episodes_per_epoch=args.episodes_per_epoch,
            eval_seed=args.eval_seed,
        )
        print(
            f"done run={rep['run_id']} wall={rep['wall_s']}s "
            f"krbot_sha={rep['exported_krbot']['sha256'][:16]} "
            f"wrapped_ac02={rep['curriculum_drills_wrapped']['anticheat_aim']['checks']['ac02_reaction_latency_floor']['measured']} "
            f"wrapped_all_pass={rep['curriculum_drills_wrapped']['anticheat_aim']['all_pass']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
