#!/usr/bin/env python3
"""Aim drill environment, decomposable aim reward, curriculum PPO trainer,
and KRBOT1 exporter for KrunkBots.

Keeps FEATURE_NAMES (48) and MODE_FEATURE_NAMES (16) order untouched by
delegating observation construction and export directly to trainer.py.
Metric names use the `aim_drill_*` prefix until docs/aim_curriculum.md and
docs/aim_benchmark.md are published by the curriculum seat.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from trainer import (
    ACT_DIM,
    BINARY_ACTION_IDXS,
    CANONICAL_PARAM_COUNT,
    CONT_ACTION_IDXS,
    HIDDEN_1,
    HIDDEN_2,
    OBS_DIM,
    KrBotPolicyNet,
    build_feature_vector,
    export_krbot1_binary,
    export_krbot1_json,
    policy_kl_divergence,
    sha256_file,
    wrap_pi,
)


@dataclass(frozen=True)
class AimStage:
    stage_id: int
    name: str
    dist_min: float
    dist_max: float
    target_speed_min: float
    target_speed_max: float
    yaw_offset_rad: float
    pitch_offset_rad: float
    appear_delay_s: float
    hit_cone_rad: float
    bad_fire_cone_rad: float
    target_lifetime_s: float
    vertical_bob_amp: float
    reversal_min_s: float
    reversal_max_s: float


AIM_CURRICULUM_STAGES: Tuple[AimStage, ...] = (
    AimStage(
        stage_id=0,
        name="static_close",
        dist_min=35.0,
        dist_max=55.0,
        target_speed_min=0.0,
        target_speed_max=0.0,
        yaw_offset_rad=0.35,
        pitch_offset_rad=0.10,
        appear_delay_s=0.14,
        hit_cone_rad=0.10,
        bad_fire_cone_rad=0.14,
        target_lifetime_s=4.0,
        vertical_bob_amp=0.0,
        reversal_min_s=1.5,
        reversal_max_s=2.5,
    ),
    AimStage(
        stage_id=1,
        name="slow_mid",
        dist_min=50.0,
        dist_max=80.0,
        target_speed_min=10.0,
        target_speed_max=20.0,
        yaw_offset_rad=0.65,
        pitch_offset_rad=0.18,
        appear_delay_s=0.16,
        hit_cone_rad=0.09,
        bad_fire_cone_rad=0.13,
        target_lifetime_s=4.0,
        vertical_bob_amp=0.0,
        reversal_min_s=1.1,
        reversal_max_s=1.8,
    ),
    AimStage(
        stage_id=2,
        name="strafe_mid_fast",
        dist_min=65.0,
        dist_max=105.0,
        target_speed_min=22.0,
        target_speed_max=38.0,
        yaw_offset_rad=0.95,
        pitch_offset_rad=0.25,
        appear_delay_s=0.18,
        hit_cone_rad=0.085,
        bad_fire_cone_rad=0.12,
        target_lifetime_s=3.8,
        vertical_bob_amp=0.6,
        reversal_min_s=0.9,
        reversal_max_s=1.5,
    ),
    AimStage(
        stage_id=3,
        name="strafe_far_fast",
        dist_min=85.0,
        dist_max=135.0,
        target_speed_min=32.0,
        target_speed_max=52.0,
        yaw_offset_rad=1.25,
        pitch_offset_rad=0.32,
        appear_delay_s=0.20,
        hit_cone_rad=0.075,
        bad_fire_cone_rad=0.11,
        target_lifetime_s=3.5,
        vertical_bob_amp=1.2,
        reversal_min_s=0.7,
        reversal_max_s=1.2,
    ),
)


@dataclass(frozen=True)
class AimRewardWeights:
    progress: float = 2.40
    overshoot: float = 1.60
    acquire_time: float = 0.25
    tracking: float = 0.20
    hit: float = 0.90
    kill: float = 2.50
    bad_fire: float = 0.22
    center_hack: float = 0.18
    spam_hack: float = 0.25
    reload_bonus: float = 0.20


@dataclass
class AimDrillEnv:
    """Deterministic aim drill environment exposing the canonical 48-dim obs vector."""

    stage: AimStage = field(default_factory=lambda: AIM_CURRICULUM_STAGES[0])
    weights: AimRewardWeights = field(default_factory=AimRewardWeights)
    dt: float = 1.0 / 30.0
    max_dyaw: float = 0.35
    max_dpitch: float = 0.15
    max_ammo: int = 30
    fire_cooldown_s: float = 0.10
    reload_duration_s: float = 1.20
    damage_per_hit: float = 28.0
    center_lock_rad: float = 0.008
    center_lock_ticks: int = 4
    spam_fire_ticks: int = 5

    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    yaw: float = 0.0
    pitch: float = 0.0
    enemy_pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -50.0], dtype=np.float64))
    enemy_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    enemy_base_y: float = 0.0
    enemy_hp: float = 100.0
    appear_timer: float = 0.0
    target_age_s: float = 0.0
    target_visible_age_s: float = 0.0
    target_acquired: bool = False
    reversal_timer: float = 1.5
    bob_phase: float = 0.0
    ammo: int = 30
    fire_cooldown: float = 0.0
    reload_timer: float = 0.0
    consec_center_lock: int = 0
    consec_bad_fire: int = 0
    prev_yaw_err: float = 0.0
    prev_pitch_err: float = 0.0
    prev_ang_err: float = 0.0
    kills: int = 0
    shots_fired: int = 0
    shots_hit: int = 0
    bad_shots: int = 0
    tick: int = 0

    def _spawn_target(self, rng: random.Random) -> None:
        st = self.stage
        ang = self.yaw + rng.uniform(-st.yaw_offset_rad, st.yaw_offset_rad)
        dist = rng.uniform(st.dist_min, st.dist_max)
        pitch_off = rng.uniform(-st.pitch_offset_rad, st.pitch_offset_rad)
        horiz = dist * math.cos(pitch_off)
        y_off = dist * math.sin(pitch_off)
        self.enemy_pos = np.array(
            [
                self.pos[0] - math.sin(ang) * horiz,
                self.pos[1] + y_off,
                self.pos[2] - math.cos(ang) * horiz,
            ],
            dtype=np.float64,
        )
        self.enemy_base_y = float(self.enemy_pos[1])
        spd = rng.uniform(st.target_speed_min, st.target_speed_max)
        sign = -1.0 if rng.random() < 0.5 else 1.0
        strafe_ang = ang + math.pi * 0.5
        self.enemy_vel = np.array(
            [
                -math.sin(strafe_ang) * spd * sign,
                0.0,
                -math.cos(strafe_ang) * spd * sign,
            ],
            dtype=np.float64,
        )
        self.enemy_hp = 100.0
        self.appear_timer = st.appear_delay_s
        self.target_age_s = 0.0
        self.target_visible_age_s = 0.0
        self.target_acquired = False
        self.reversal_timer = rng.uniform(st.reversal_min_s, st.reversal_max_s)
        self.bob_phase = rng.uniform(0.0, math.tau)
        self.consec_center_lock = 0
        _, _, _, yerr, perr = self._target_state()
        self.prev_yaw_err = yerr
        self.prev_pitch_err = perr
        self.prev_ang_err = math.hypot(yerr, perr)

    def reset(self, rng: random.Random) -> np.ndarray:
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.yaw = rng.uniform(-0.25, 0.25)
        self.pitch = rng.uniform(-0.08, 0.08)
        self.ammo = self.max_ammo
        self.fire_cooldown = 0.0
        self.reload_timer = 0.0
        self.consec_center_lock = 0
        self.consec_bad_fire = 0
        self.kills = 0
        self.shots_fired = 0
        self.shots_hit = 0
        self.bad_shots = 0
        self.tick = 0
        self._spawn_target(rng)
        return self._obs()

    def _target_state(self) -> Tuple[np.ndarray, float, bool, float, float]:
        rel = self.enemy_pos - self.pos
        horiz = math.hypot(rel[0], rel[2])
        dist = math.sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
        target_yaw = math.atan2(-rel[0], -rel[2]) if horiz > 1e-5 else self.yaw
        target_pitch = math.atan2(rel[1], max(horiz, 1e-5))
        yerr = wrap_pi(target_yaw - self.yaw)
        perr = target_pitch - self.pitch
        visible = self.appear_timer <= 0.0 and dist <= 220.0
        return rel, dist, visible, yerr, perr

    def _obs(self) -> np.ndarray:
        rel, dist, visible, yerr, perr = self._target_state()
        has_enemy = visible
        return build_feature_vector(
            self_pos=(float(self.pos[0]), float(self.pos[1]), float(self.pos[2])),
            self_vel=(float(self.vel[0]), float(self.vel[1]), float(self.vel[2])),
            on_ground=True,
            crouching=False,
            slide_timer=0.0,
            can_slide=True,
            ammo_ratio=self.ammo / float(self.max_ammo),
            hp_ratio=1.0,
            reload_active=self.reload_timer > 0.0,
            yaw=self.yaw,
            pitch=self.pitch,
            has_enemy=has_enemy,
            enemy_rel_pos=(float(rel[0]), float(rel[1]), float(rel[2])) if has_enemy else (0.0, 0.0, 0.0),
            enemy_rel_vel=(float(self.enemy_vel[0]), float(self.enemy_vel[1]), float(self.enemy_vel[2])) if has_enemy else (0.0, 0.0, 0.0),
            enemy_dist=dist if has_enemy else 100.0,
            enemy_los=visible,
            enemy_yaw_err=yerr if has_enemy else 0.0,
            enemy_pitch_err=perr if has_enemy else 0.0,
            enemy_hp_ratio=(self.enemy_hp / 100.0) if has_enemy else 1.0,
            weapon_class=2.0,
            weapon_range=180.0,
            bhop_chain=0.0,
            goal_dist=dist if has_enemy else 0.0,
            goal_yaw_err=yerr if has_enemy else 0.0,
            air_time=0.0,
            strafe_phase=float(self.tick) * self.dt * 4.0,
        )

    def step(self, act: np.ndarray, rng: Optional[random.Random] = None) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        if rng is None:
            rng = random.Random(self.tick + 17)
        st = self.stage
        rw = self.weights

        fire = float(act[4]) >= 0.5
        dyaw = max(-1.0, min(1.0, float(act[5]))) * self.max_dyaw
        dpitch = max(-1.0, min(1.0, float(act[6]))) * self.max_dpitch
        reload_req = float(act[7]) >= 0.5

        prev_yerr = self.prev_yaw_err
        prev_perr = self.prev_pitch_err
        prev_ang_err = self.prev_ang_err
        was_visible = self.appear_timer <= 0.0

        # Apply player aim change
        self.yaw = wrap_pi(self.yaw + dyaw)
        self.pitch = max(-1.5708, min(1.5708, self.pitch + dpitch))

        # Update timers and target motion
        if self.appear_timer > 0.0:
            self.appear_timer = max(0.0, self.appear_timer - self.dt)
        self.target_age_s += self.dt
        if self.appear_timer <= 0.0:
            self.target_visible_age_s += self.dt

        if st.target_speed_max > 0.0:
            self.enemy_pos[0] += self.enemy_vel[0] * self.dt
            self.enemy_pos[2] += self.enemy_vel[2] * self.dt
            self.reversal_timer -= self.dt
            if self.reversal_timer <= 0.0:
                self.enemy_vel[0] = -self.enemy_vel[0]
                self.enemy_vel[2] = -self.enemy_vel[2]
                self.reversal_timer = rng.uniform(st.reversal_min_s, st.reversal_max_s)
        if st.vertical_bob_amp > 0.0:
            self.bob_phase += self.dt * 2.6
            self.enemy_pos[1] = self.enemy_base_y + math.sin(self.bob_phase) * st.vertical_bob_amp

        self.fire_cooldown = max(0.0, self.fire_cooldown - self.dt)
        if self.reload_timer > 0.0:
            self.reload_timer = max(0.0, self.reload_timer - self.dt)
            if self.reload_timer <= 0.0:
                self.ammo = self.max_ammo

        _, dist, visible, yerr, perr = self._target_state()
        ang_err = math.hypot(yerr, perr)
        on_target = visible and abs(yerr) <= st.hit_cone_rad and abs(perr) <= st.hit_cone_rad

        # Reward decomposition
        r_progress = 0.0
        r_overshoot = 0.0
        r_acquire = 0.0
        r_tracking = 0.0
        r_fire_align = 0.0
        r_center_hack = 0.0
        r_spam_hack = 0.0
        r_reload = 0.0

        overshot = False
        acquired_now_s = -1.0
        hit_now = False
        killed_now = False
        bad_fire_now = False

        if visible and was_visible:
            delta_err = max(-0.5, min(0.5, prev_ang_err - ang_err))
            r_progress = rw.progress * delta_err

            # Zero-crossing overshoot detection on yaw and pitch
            os_mag = 0.0
            if (prev_yerr * yerr < 0.0) and abs(prev_yerr) > 0.005 and abs(yerr) > 0.02:
                os_mag += abs(yerr)
                overshot = True
            if (prev_perr * perr < 0.0) and abs(prev_perr) > 0.005 and abs(perr) > 0.02:
                os_mag += abs(perr)
                overshot = True
            if overshot:
                r_overshoot = -rw.overshoot * min(0.5, os_mag)

        if visible:
            if not self.target_acquired:
                if on_target:
                    self.target_acquired = True
                    acquired_now_s = self.target_visible_age_s
                else:
                    r_acquire = -rw.acquire_time * self.dt
            if abs(yerr) <= st.hit_cone_rad * 2.0 and abs(perr) <= st.hit_cone_rad * 2.0:
                align = max(0.0, math.cos(yerr)) * max(0.0, math.cos(perr))
                r_tracking = rw.tracking * align

            target_speed = float(math.hypot(self.enemy_vel[0], self.enemy_vel[2]))
            if target_speed > 1.0 and ang_err < self.center_lock_rad:
                self.consec_center_lock += 1
                if self.consec_center_lock >= self.center_lock_ticks:
                    r_center_hack = -rw.center_hack
            else:
                self.consec_center_lock = 0

        # Fire and reload resolution
        if reload_req and self.ammo == 0 and self.reload_timer <= 0.0:
            self.reload_timer = self.reload_duration_s
            r_reload = rw.reload_bonus
            self.consec_bad_fire = 0
        elif fire:
            if self.reload_timer > 0.0 or self.ammo <= 0:
                self.consec_bad_fire += 1
                r_spam_hack -= rw.spam_hack * 0.5
            elif self.fire_cooldown <= 0.0:
                self.ammo -= 1
                self.fire_cooldown = self.fire_cooldown_s
                self.shots_fired += 1
                if on_target:
                    self.shots_hit += 1
                    hit_now = True
                    self.consec_bad_fire = 0
                    self.enemy_hp -= self.damage_per_hit
                    r_fire_align += rw.hit
                    if self.enemy_hp <= 0.0:
                        self.kills += 1
                        killed_now = True
                        r_fire_align += rw.kill
                        self._spawn_target(rng)
                else:
                    bad_fire_now = True
                    self.bad_shots += 1
                    if (not visible) or ang_err > st.bad_fire_cone_rad:
                        r_fire_align -= rw.bad_fire
                    else:
                        r_fire_align -= rw.bad_fire * 0.4
                    self.consec_bad_fire += 1
                    if self.consec_bad_fire >= self.spam_fire_ticks:
                        r_spam_hack -= rw.spam_hack
        else:
            self.consec_bad_fire = 0

        if (not killed_now) and self.target_age_s >= st.target_lifetime_s:
            self._spawn_target(rng)

        # Refresh error memory for next tick
        if killed_now or self.target_age_s == 0.0:
            _, _, _, nyerr, nperr = self._target_state()
            self.prev_yaw_err = nyerr
            self.prev_pitch_err = nperr
            self.prev_ang_err = math.hypot(nyerr, nperr)
        else:
            self.prev_yaw_err = yerr
            self.prev_pitch_err = perr
            self.prev_ang_err = ang_err

        self.tick += 1
        total = (
            r_progress
            + r_overshoot
            + r_acquire
            + r_tracking
            + r_fire_align
            + r_center_hack
            + r_spam_hack
            + r_reload
        )
        breakdown = {
            "progress": float(r_progress),
            "overshoot": float(r_overshoot),
            "acquire_time": float(r_acquire),
            "tracking": float(r_tracking),
            "fire_align": float(r_fire_align),
            "anti_hack_center": float(r_center_hack),
            "anti_hack_spam": float(r_spam_hack),
            "reload_bonus": float(r_reload),
            "total": float(total),
        }
        info: Dict[str, Any] = {
            "aim_stage_id": st.stage_id,
            "aim_stage_name": st.name,
            "aim_yaw_err_rad": float(yerr),
            "aim_pitch_err_rad": float(perr),
            "aim_ang_err_rad": float(ang_err),
            "aim_target_dist": float(dist),
            "aim_target_speed": float(math.hypot(self.enemy_vel[0], self.enemy_vel[2])),
            "aim_target_los": bool(visible),
            "aim_target_hp_ratio": float(self.enemy_hp / 100.0),
            "aim_time_since_spawn_s": float(self.target_age_s),
            "aim_on_target": bool(on_target),
            "aim_overshot": bool(overshot),
            "aim_acquired_s": float(acquired_now_s),
            "aim_hit": bool(hit_now),
            "aim_killed": bool(killed_now),
            "aim_bad_fire": bool(bad_fire_now),
            "reward_breakdown": breakdown,
        }
        return self._obs(), float(total), info


def load_krbot1_model(path: Path) -> KrBotPolicyNet:
    """Load a KRBOT1 .krbot or .json checkpoint into KrBotPolicyNet."""
    model = KrBotPolicyNet()
    if path.suffix == ".krbot":
        raw = path.read_bytes()
        expected = 24 + CANONICAL_PARAM_COUNT * 4
        if len(raw) != expected or raw[:8] != b"KRBOT1\x00\x00":
            raise ValueError(f"Invalid KRBOT1 binary: {path} (len={len(raw)}, expected={expected})")
        arr = np.frombuffer(raw[24:], dtype="<f4")
        o = 0
        with torch.no_grad():
            for lin, in_d, out_d in (
                (model.fc1, OBS_DIM, HIDDEN_1),
                (model.fc2, HIDDEN_1, HIDDEN_2),
                (model.fc3, HIDDEN_2, ACT_DIM),
            ):
                w = arr[o : o + out_d * in_d].reshape(out_d, in_d)
                o += out_d * in_d
                b = arr[o : o + out_d]
                o += out_d
                lin.weight.copy_(torch.from_numpy(np.array(w, copy=True)))
                lin.bias.copy_(torch.from_numpy(np.array(b, copy=True)))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        with torch.no_grad():
            for lin, layer in zip((model.fc1, model.fc2, model.fc3), data["layers"]):
                lin.weight.copy_(torch.tensor(layer["weight"], dtype=torch.float32))
                lin.bias.copy_(torch.tensor(layer["bias"], dtype=torch.float32))
    return model


def _mean_breakdown(items: List[Dict[str, float]]) -> Dict[str, float]:
    keys = [
        "progress",
        "overshoot",
        "acquire_time",
        "tracking",
        "fire_align",
        "anti_hack_center",
        "anti_hack_spam",
        "reload_bonus",
        "total",
    ]
    if not items:
        return {k: 0.0 for k in keys}
    n = float(len(items))
    return {k: float(sum(d[k] for d in items) / n) for k in keys}


def evaluate_aim_stage(
    model: KrBotPolicyNet,
    stage: AimStage,
    device: torch.device,
    episodes: int = 8,
    horizon: int = 180,
    seed: int = 20261224,
) -> Dict[str, Any]:
    model.eval()
    rng = random.Random(seed + stage.stage_id * 1009)
    env = AimDrillEnv(stage=stage)

    ang_errs: List[float] = []
    on_target_ticks = 0
    visible_ticks = 0
    overshoot_ticks = 0
    ttas: List[float] = []
    ep_rewards: List[float] = []
    ep_breakdowns: List[Dict[str, float]] = []
    total_shots = 0
    total_hits = 0
    total_bad = 0
    total_kills = 0

    with torch.no_grad():
        for _ in range(episodes):
            obs = env.reset(rng)
            ep_rew = 0.0
            ep_bd = {
                "progress": 0.0,
                "overshoot": 0.0,
                "acquire_time": 0.0,
                "tracking": 0.0,
                "fire_align": 0.0,
                "anti_hack_center": 0.0,
                "anti_hack_spam": 0.0,
                "reload_bonus": 0.0,
                "total": 0.0,
            }
            for _t in range(horizon):
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                raw = model.actor_forward(x)
                b_logits, c_means, _ = model.decode_heads(raw)
                b_probs = torch.sigmoid(b_logits)
                act = np.zeros(ACT_DIM, dtype=np.float32)
                for idx_i, act_i in enumerate(BINARY_ACTION_IDXS):
                    act[act_i] = 1.0 if b_probs[0, idx_i].item() >= 0.5 else 0.0
                for idx_i, act_i in enumerate(CONT_ACTION_IDXS):
                    act[act_i] = float(c_means[0, idx_i].item())
                obs, rew, info = env.step(act, rng=rng)
                ep_rew += rew
                bd = info["reward_breakdown"]
                for k in ep_bd:
                    ep_bd[k] += bd[k]
                if info["aim_target_los"]:
                    visible_ticks += 1
                    ang_errs.append(info["aim_ang_err_rad"])
                    if info["aim_on_target"]:
                        on_target_ticks += 1
                if info["aim_overshot"]:
                    overshoot_ticks += 1
                if info["aim_acquired_s"] >= 0.0:
                    ttas.append(info["aim_acquired_s"])
            ep_rewards.append(ep_rew)
            ep_breakdowns.append(ep_bd)
            total_shots += env.shots_fired
            total_hits += env.shots_hit
            total_bad += env.bad_shots
            total_kills += env.kills

    return {
        "stage_id": stage.stage_id,
        "stage_name": stage.name,
        "episodes": episodes,
        "horizon": horizon,
        "seed": seed + stage.stage_id * 1009,
        "aim_drill_hit_acc": float(total_hits / total_shots) if total_shots > 0 else 0.0,
        "aim_drill_mean_ang_err_rad": float(np.mean(ang_errs)) if ang_errs else float("nan"),
        "aim_drill_tracking_rate": float(on_target_ticks / visible_ticks) if visible_ticks > 0 else 0.0,
        "aim_drill_mean_tta_s": float(np.mean(ttas)) if ttas else float("nan"),
        "aim_drill_overshoot_rate": float(overshoot_ticks / max(visible_ticks, 1)),
        "aim_drill_kills_per_ep": float(total_kills / max(episodes, 1)),
        "aim_drill_bad_fire_rate": float(total_bad / total_shots) if total_shots > 0 else 0.0,
        "aim_drill_shots": int(total_shots),
        "aim_drill_hits": int(total_hits),
        "aim_drill_kills": int(total_kills),
        "aim_drill_mean_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
        "reward_breakdown_mean_per_ep": _mean_breakdown(ep_breakdowns),
    }


def evaluate_all_stages(
    model: KrBotPolicyNet,
    device: torch.device,
    episodes_per_stage: int = 8,
    horizon: int = 180,
    seed: int = 20261224,
) -> Dict[str, Any]:
    per_stage = [
        evaluate_aim_stage(model, st, device, episodes=episodes_per_stage, horizon=horizon, seed=seed)
        for st in AIM_CURRICULUM_STAGES
    ]
    total_shots = sum(s["aim_drill_shots"] for s in per_stage)
    total_hits = sum(s["aim_drill_hits"] for s in per_stage)
    total_kills = sum(s["aim_drill_kills"] for s in per_stage)
    total_eps = sum(s["episodes"] for s in per_stage)
    valid_tta = [s["aim_drill_mean_tta_s"] for s in per_stage if math.isfinite(s["aim_drill_mean_tta_s"])]
    return {
        "aggregate": {
            "aim_drill_hit_acc": float(total_hits / total_shots) if total_shots > 0 else 0.0,
            "aim_drill_mean_ang_err_rad": float(np.mean([s["aim_drill_mean_ang_err_rad"] for s in per_stage])),
            "aim_drill_tracking_rate": float(np.mean([s["aim_drill_tracking_rate"] for s in per_stage])),
            "aim_drill_mean_tta_s": float(np.mean(valid_tta)) if valid_tta else float("nan"),
            "aim_drill_overshoot_rate": float(np.mean([s["aim_drill_overshoot_rate"] for s in per_stage])),
            "aim_drill_kills_per_ep": float(total_kills / max(total_eps, 1)),
            "aim_drill_bad_fire_rate": float(
                sum(s["aim_drill_bad_fire_rate"] * s["aim_drill_shots"] for s in per_stage) / total_shots
            )
            if total_shots > 0
            else 0.0,
            "aim_drill_shots": int(total_shots),
            "aim_drill_hits": int(total_hits),
            "aim_drill_kills": int(total_kills),
            "aim_drill_mean_reward": float(np.mean([s["aim_drill_mean_reward"] for s in per_stage])),
            "reward_breakdown_mean_per_ep": _mean_breakdown([s["reward_breakdown_mean_per_ep"] for s in per_stage]),
        },
        "per_stage": per_stage,
    }


def _ppo_aim_epoch(
    model: KrBotPolicyNet,
    anchor: KrBotPolicyNet,
    optimizer: torch.optim.Optimizer,
    stage: AimStage,
    device: torch.device,
    episodes: int,
    horizon: int,
    kl_coef: float,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    env = AimDrillEnv(stage=stage)

    obs_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []
    logp_buf: List[float] = []
    rew_buf: List[float] = []
    val_buf: List[float] = []
    trunc_buf: List[bool] = []
    trunc_val_buf: List[float] = []
    ep_rewards: List[float] = []
    ep_bds: List[Dict[str, float]] = []

    model.eval()
    with torch.no_grad():
        for _ in range(episodes):
            obs = env.reset(rng)
            ep_rew = 0.0
            ep_bd = {k: 0.0 for k in ("progress", "overshoot", "acquire_time", "tracking", "fire_align", "anti_hack_center", "anti_hack_spam", "reload_bonus", "total")}
            for t in range(horizon):
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                raw, val = model(x)
                b_logits, c_means, _ = model.decode_heads(raw.float())
                b_act = torch.distributions.Bernoulli(logits=b_logits).sample()
                std = torch.exp(torch.clamp(model.log_std.float(), -4.0, 0.5))
                c_act_raw = torch.distributions.Normal(c_means, std).sample()
                act_t = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=device)
                act_t[:, BINARY_ACTION_IDXS] = b_act
                act_t[:, CONT_ACTION_IDXS] = c_act_raw
                logp, _ = model.log_prob_and_entropy(raw, act_t)
                act_np = act_t.squeeze(0).cpu().numpy()
                act_env = act_np.copy()
                act_env[CONT_ACTION_IDXS] = np.clip(act_env[CONT_ACTION_IDXS], -1.0, 1.0)
                nxt, rew, info = env.step(act_env, rng=rng)
                ep_rew += rew
                bd = info["reward_breakdown"]
                for k in ep_bd:
                    ep_bd[k] += bd[k]
                is_trunc = t == horizon - 1
                trunc_v = float(model(torch.from_numpy(nxt).unsqueeze(0).to(device))[1].item()) if is_trunc else 0.0
                obs_buf.append(obs)
                act_buf.append(act_np)
                logp_buf.append(float(logp.item()))
                rew_buf.append(rew)
                val_buf.append(float(val.item()))
                trunc_buf.append(is_trunc)
                trunc_val_buf.append(trunc_v)
                obs = nxt
            ep_rewards.append(ep_rew)
            ep_bds.append(ep_bd)

    n = len(rew_buf)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for i in reversed(range(n)):
        is_trunc = trunc_buf[i]
        nxt_v = trunc_val_buf[i] if is_trunc else val_buf[i + 1]
        delta = rew_buf[i] + 0.99 * nxt_v - val_buf[i]
        last_gae = delta + 0.99 * 0.95 * (0.0 if is_trunc else 1.0) * last_gae
        adv[i] = last_gae
    ret = adv + np.array(val_buf, dtype=np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    x_t = torch.from_numpy(np.stack(obs_buf, axis=0)).to(device)
    a_t = torch.from_numpy(np.stack(act_buf, axis=0)).to(device)
    old_lp = torch.tensor(logp_buf, dtype=torch.float32, device=device)
    adv_t = torch.from_numpy(adv).to(device)
    ret_t = torch.from_numpy(ret).to(device)

    model.train()
    losses: List[float] = []
    kls: List[float] = []
    mb = min(128, n)
    for _ in range(3):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, mb):
            idx = perm[s : s + mb]
            mb_weight = idx.numel() / float(mb)
            optimizer.zero_grad(set_to_none=True)
            raw, vals = model(x_t[idx].float())
            lp, ent = model.log_prob_and_entropy(raw, a_t[idx])
            ratio = torch.exp(torch.clamp(lp - old_lp[idx], -10.0, 10.0))
            surr1 = ratio * adv_t[idx]
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx]
            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * F.mse_loss(vals.float(), ret_t[idx].float())
            # KL tether on movement/locomotion heads only so the aim/fire heads are free to learn
            # while preserving bhop/strafe behavior from the anchor checkpoint.
            with torch.no_grad():
                araw_t, _ = anchor(x_t[idx].float())
                ab_t, ac_t, _ = anchor.decode_heads(araw_t.float())
            cb_t, cc_t, _ = model.decode_heads(raw.float())
            p_m = torch.sigmoid(cb_t[:, [0, 1]]).clamp(1e-6, 1.0 - 1e-6)
            q_m = torch.sigmoid(ab_t[:, [0, 1]]).clamp(1e-6, 1.0 - 1e-6)
            kl_b_m = (p_m * torch.log(p_m / q_m) + (1.0 - p_m) * torch.log((1.0 - p_m) / (1.0 - q_m))).sum(dim=-1)
            kl_c_m = (cc_t[:, [0, 1, 4]] - ac_t[:, [0, 1, 4]]).pow(2).sum(dim=-1)
            kl = (kl_b_m + kl_c_m).mean()
            loss = pi_loss + 0.5 * v_loss + kl_coef * kl - 0.005 * ent.mean()
            (loss * mb_weight).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            kls.append(float(kl.item()))

    return {
        "loss": float(np.mean(losses)),
        "kl": float(np.mean(kls)),
        "mean_reward": float(np.mean(ep_rewards)),
        "reward_breakdown": _mean_breakdown(ep_bds),
    }


def _collect_aim_bc_batch(
    stage: AimStage,
    episodes: int,
    horizon: int,
    seed: int,
    human_reaction_s: float = 0.16,
    human_ang_noise_rad: float = 0.022,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic human-paced PD-tracker demos on AimDrillEnv."""
    rng = random.Random(seed)
    env = AimDrillEnv(stage=stage)
    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    for _ in range(episodes):
        obs = env.reset(rng)
        for _t in range(horizon):
            _, _, visible, yerr, perr = env._target_state()
            act = np.zeros(ACT_DIM, dtype=np.float32)
            # Human reaction latency before initiating aim/fire on newly visible target
            if visible and env.target_visible_age_s >= human_reaction_s:
                ny = yerr + rng.gauss(0.0, human_ang_noise_rad)
                np_e = perr + rng.gauss(0.0, human_ang_noise_rad * 0.7)
                act[5] = float(max(-1.0, min(1.0, (ny / env.max_dyaw) * 0.72)))
                act[6] = float(max(-1.0, min(1.0, (np_e / env.max_dpitch) * 0.72)))
                # Tight fire gate matching 3.1-5.6 deg player hitbox half-angle
                if abs(yerr) <= stage.hit_cone_rad and abs(perr) <= stage.hit_cone_rad and env.ammo > 0 and env.reload_timer <= 0.0:
                    act[4] = 1.0
                if env.ammo == 0 and env.reload_timer <= 0.0:
                    act[7] = 1.0
            obs_list.append(obs)
            act_list.append(act)
            obs, _, _ = env.step(act, rng=rng)
    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


def eval_transfer_probe(
    model: KrBotPolicyNet,
    device: torch.device,
    episodes: int = 40,
    seed: int = 991100,
) -> Dict[str, Any]:
    """Deterministic 2-target transfer probe aligned with d8_target_transfer (30 Hz)."""
    model.eval()
    rng = random.Random(seed + 800000)
    st = AIM_CURRICULUM_STAGES[1]
    env = AimDrillEnv(stage=st)
    first_hits = 0
    first_shots = 0
    shots_500 = 0
    hits_500 = 0
    transfer_ms_list: List[float] = []
    horizon = 75  # 2.5 s at 30 Hz
    switch_tick = 11  # ~350 ms

    with torch.no_grad():
        for _ in range(episodes):
            obs = env.reset(rng)
            # Start aligned on Target 1 straight ahead
            env.appear_timer = 0.0
            env.yaw = 0.0
            env.pitch = 0.0
            env.enemy_pos = np.array([0.0, 0.0, -34.0], dtype=np.float64)
            env.enemy_vel = np.zeros(3, dtype=np.float64)
            env.prev_yaw_err = 0.0
            env.prev_pitch_err = 0.0
            env.prev_ang_err = 0.0
            obs = env._obs()
            switched = False
            acquired_t2 = False
            t2_acq_ms = 2500.0
            fired_after_switch = False
            for t in range(horizon):
                if t == switch_tick:
                    switched = True
                    sign = -1.0 if rng.random() < 0.5 else 1.0
                    ang = sign * math.radians(rng.uniform(35.0, 85.0))
                    dist = rng.uniform(22.0, 44.0)
                    env.enemy_pos = np.array([-math.sin(ang) * dist, 0.0, -math.cos(ang) * dist], dtype=np.float64)
                    env.enemy_vel = np.zeros(3, dtype=np.float64)
                    env.enemy_hp = 100.0
                    env.appear_timer = 0.0
                    env.target_age_s = 0.0
                    env.target_visible_age_s = 0.0
                    env.target_acquired = False
                    _, _, _, py, pp = env._target_state()
                    env.prev_yaw_err = py
                    env.prev_pitch_err = pp
                    env.prev_ang_err = math.hypot(py, pp)
                    obs = env._obs()
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                raw = model.actor_forward(x)
                b_logits, c_means, _ = model.decode_heads(raw)
                b_probs = torch.sigmoid(b_logits)
                act = np.zeros(ACT_DIM, dtype=np.float32)
                for idx_i, act_i in enumerate(BINARY_ACTION_IDXS):
                    act[act_i] = 1.0 if b_probs[0, idx_i].item() >= 0.5 else 0.0
                for idx_i, act_i in enumerate(CONT_ACTION_IDXS):
                    act[act_i] = float(c_means[0, idx_i].item())
                prev_shots = env.shots_fired
                prev_hits = env.shots_hit
                obs, _, info = env.step(act, rng=rng)
                if switched:
                    dt_from_switch_ms = (t - switch_tick) * env.dt * 1000.0
                    if not acquired_t2 and info["aim_on_target"]:
                        acquired_t2 = True
                        t2_acq_ms = dt_from_switch_ms
                    if env.shots_fired > prev_shots:
                        hit = env.shots_hit > prev_hits
                        if not fired_after_switch:
                            fired_after_switch = True
                            first_shots += 1
                            if hit:
                                first_hits += 1
                        if dt_from_switch_ms <= 500.0:
                            shots_500 += 1
                            if hit:
                                hits_500 += 1
            transfer_ms_list.append(t2_acq_ms)

    return {
        "episodes": episodes,
        "transfer_ms": float(np.mean(transfer_ms_list)),
        "first_shot_acc": float(first_hits / first_shots) if first_shots > 0 else 0.0,
        "acc_500ms": float(hits_500 / shots_500) if shots_500 > 0 else 0.0,
        "first_shots": int(first_shots),
        "shots_500ms": int(shots_500),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train KrBotPolicyNet aim skill with curriculum PPO")
    p.add_argument("--init-weights", type=Path, default=None, help="Optional KRBOT1 .krbot or .json checkpoint")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--eval-seed", type=int, default=991100)
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--horizon", type=int, default=180)
    p.add_argument("--epochs-per-stage", type=int, default=10)
    p.add_argument("--episodes-per-epoch", type=int, default=8)
    p.add_argument("--bc-warmup-epochs", type=int, default=6)
    p.add_argument("--bc-lr", type=float, default=1.5e-3)
    p.add_argument("--ppo-lr", type=float, default=3e-4)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--threads", type=int, default=4)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(max(1, args.threads))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.init_weights is not None:
        model = load_krbot1_model(args.init_weights).to(device)
        init_tag = str(args.init_weights)
        init_sha = sha256_file(args.init_weights)
    else:
        model = KrBotPolicyNet().to(device)
        init_tag = "random_init"
        init_sha = "none"

    anchor = KrBotPolicyNet().to(device)
    anchor.load_state_dict(model.state_dict())
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    before = evaluate_all_stages(
        model,
        device=device,
        episodes_per_stage=args.eval_episodes,
        horizon=args.horizon,
        seed=args.eval_seed,
    )
    before_transfer = eval_transfer_probe(model, device=device, episodes=40, seed=args.eval_seed)
    print(
        f"[before] hit_acc={before['aggregate']['aim_drill_hit_acc']*100:.1f}% "
        f"ang_err={before['aggregate']['aim_drill_mean_ang_err_rad']:.4f}rad "
        f"track={before['aggregate']['aim_drill_tracking_rate']*100:.1f}% "
        f"kills/ep={before['aggregate']['aim_drill_kills_per_ep']:.2f} "
        f"rew={before['aggregate']['aim_drill_mean_reward']:.2f} "
        f"xfer_fs={before_transfer['first_shot_acc']*100:.1f}% "
        f"xfer_500={before_transfer['acc_500ms']*100:.1f}% "
        f"xfer_ms={before_transfer['transfer_ms']:.1f}"
    )

    curve: List[Dict[str, Any]] = []
    stage_summaries: List[Dict[str, Any]] = []
    total_episodes_trained = 0

    # Stage A: Optional supervised aim-head warm-up across all 4 curriculum stages
    if args.bc_warmup_epochs > 0:
        bc_obs_parts, bc_act_parts = [], []
        for st in AIM_CURRICULUM_STAGES:
            o, a = _collect_aim_bc_batch(st, episodes=10, horizon=args.horizon, seed=args.seed + 500 + st.stage_id * 31)
            bc_obs_parts.append(o)
            bc_act_parts.append(a)
        bx = torch.from_numpy(np.concatenate(bc_obs_parts, axis=0)).to(device)
        ba = torch.from_numpy(np.concatenate(bc_act_parts, axis=0)).to(device)
        bc_opt = torch.optim.AdamW(model.parameters(), lr=args.bc_lr, weight_decay=1e-4)
        mb = 256
        n_bc = bx.shape[0]
        for ep in range(args.bc_warmup_epochs):
            model.train()
            perm = torch.randperm(n_bc, device=device)
            ep_losses: List[float] = []
            for s in range(0, n_bc, mb):
                idx = perm[s : s + mb]
                bc_opt.zero_grad(set_to_none=True)
                raw = model.actor_forward(bx[idx])
                b_logits, c_means, _ = model.decode_heads(raw)
                # Focus BC loss on aim/fire/reload heads with pos_weight so tight-gate fire learns reliably
                loss_aim_c = F.smooth_l1_loss(c_means[:, 2:4], ba[idx][:, [5, 6]])
                pos_w = torch.tensor([6.0, 2.0], dtype=torch.float32, device=device)
                loss_aim_b = F.binary_cross_entropy_with_logits(b_logits[:, [2, 3]], ba[idx][:, [4, 7]], pos_weight=pos_w)
                with torch.no_grad():
                    araw = anchor.actor_forward(bx[idx])
                    ab_logits, ac_means, _ = anchor.decode_heads(araw)
                loss_keep_c = F.mse_loss(c_means[:, [0, 1, 4]], ac_means[:, [0, 1, 4]])
                loss_keep_b = F.mse_loss(torch.sigmoid(b_logits[:, [0, 1]]), torch.sigmoid(ab_logits[:, [0, 1]]))
                loss = 3.0 * loss_aim_c + 1.5 * loss_aim_b + 0.5 * (loss_keep_c + loss_keep_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                bc_opt.step()
                ep_losses.append(float(loss.item()))
            if (ep + 1) == args.bc_warmup_epochs or ep == 0:
                print(f"[bc_warmup] epoch={ep+1}/{args.bc_warmup_epochs} loss={np.mean(ep_losses):.4f}")
        bc_eval = evaluate_all_stages(model, device=device, episodes_per_stage=args.eval_episodes, horizon=args.horizon, seed=args.eval_seed)
        bc_xfer = eval_transfer_probe(model, device=device, episodes=40, seed=args.eval_seed)
        print(
            f"[post_bc] hit_acc={bc_eval['aggregate']['aim_drill_hit_acc']*100:.1f}% "
            f"ang_err={bc_eval['aggregate']['aim_drill_mean_ang_err_rad']:.4f}rad "
            f"track={bc_eval['aggregate']['aim_drill_tracking_rate']*100:.1f}% "
            f"kills/ep={bc_eval['aggregate']['aim_drill_kills_per_ep']:.2f} "
            f"rew={bc_eval['aggregate']['aim_drill_mean_reward']:.2f} "
            f"xfer_fs={bc_xfer['first_shot_acc']*100:.1f}% "
            f"xfer_500={bc_xfer['acc_500ms']*100:.1f}% "
            f"xfer_ms={bc_xfer['transfer_ms']:.1f}"
        )

    # Stage B: Fresh AdamW optimizer for curriculum PPO (per D5 discipline)
    ppo_opt = torch.optim.AdamW(model.parameters(), lr=args.ppo_lr, weight_decay=1e-4)
    # Slightly tighten initial exploration std so PPO refines cleanly around warm-started aim
    with torch.no_grad():
        model.log_std.fill_(-2.0)

    global_epoch = 0
    for st in AIM_CURRICULUM_STAGES:
        for e in range(args.epochs_per_stage):
            global_epoch += 1
            ep_seed = args.seed + global_epoch * 131 + st.stage_id * 17
            stats = _ppo_aim_epoch(
                model=model,
                anchor=anchor,
                optimizer=ppo_opt,
                stage=st,
                device=device,
                episodes=args.episodes_per_epoch,
                horizon=args.horizon,
                kl_coef=args.kl_coef,
                seed=ep_seed,
            )
            total_episodes_trained += args.episodes_per_epoch
            row = {
                "global_epoch": global_epoch,
                "stage_id": st.stage_id,
                "stage_name": st.name,
                "stage_epoch": e + 1,
                "episodes_cum": total_episodes_trained,
                "loss": stats["loss"],
                "kl": stats["kl"],
                "mean_reward": stats["mean_reward"],
                **{f"rb_{k}": v for k, v in stats["reward_breakdown"].items()},
            }
            curve.append(row)
        st_eval = evaluate_aim_stage(
            model,
            st,
            device=device,
            episodes=args.eval_episodes,
            horizon=args.horizon,
            seed=args.eval_seed,
        )
        stage_summaries.append(st_eval)
        print(
            f"[stage {st.stage_id}:{st.name}] episodes_cum={total_episodes_trained} "
            f"hit_acc={st_eval['aim_drill_hit_acc']*100:.1f}% "
            f"ang_err={st_eval['aim_drill_mean_ang_err_rad']:.4f}rad "
            f"track={st_eval['aim_drill_tracking_rate']*100:.1f}% "
            f"kills/ep={st_eval['aim_drill_kills_per_ep']:.2f} "
            f"rew={st_eval['aim_drill_mean_reward']:.2f}"
        )

    after = evaluate_all_stages(
        model,
        device=device,
        episodes_per_stage=args.eval_episodes,
        horizon=args.horizon,
        seed=args.eval_seed,
    )
    after_transfer = eval_transfer_probe(model, device=device, episodes=40, seed=args.eval_seed)
    print(
        f"[after ] hit_acc={after['aggregate']['aim_drill_hit_acc']*100:.1f}% "
        f"ang_err={after['aggregate']['aim_drill_mean_ang_err_rad']:.4f}rad "
        f"track={after['aggregate']['aim_drill_tracking_rate']*100:.1f}% "
        f"kills/ep={after['aggregate']['aim_drill_kills_per_ep']:.2f} "
        f"rew={after['aggregate']['aim_drill_mean_reward']:.2f} "
        f"xfer_fs={after_transfer['first_shot_acc']*100:.1f}% "
        f"xfer_500={after_transfer['acc_500ms']*100:.1f}% "
        f"xfer_ms={after_transfer['transfer_ms']:.1f}"
    )

    krbot_path = args.out_dir / "policy_weights.krbot"
    json_path = args.out_dir / "policy_weights.json"
    krbot_bytes = export_krbot1_binary(model, krbot_path)
    export_krbot1_json(
        model,
        json_path,
        fixture_only_not_trained=False,
        dataset_tier="synthetic_aim_drill",
        authenticity_status="[PROV] synthetic_aim_drill",
    )
    krbot_sha = sha256_file(krbot_path)
    wall_s = time.time() - t0

    curve_csv = args.out_dir / "aim_curve.csv"
    if curve:
        with open(curve_csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
            w.writeheader()
            w.writerows(curve)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "eval_episodes_per_stage": args.eval_episodes,
        "horizon": args.horizon,
        "bc_warmup_epochs": args.bc_warmup_epochs,
        "epochs_per_stage": args.epochs_per_stage,
        "episodes_per_epoch": args.episodes_per_epoch,
        "total_ppo_episodes": total_episodes_trained,
        "init_weights": init_tag,
        "init_weights_sha256": init_sha,
        "exported_krbot": str(krbot_path),
        "exported_krbot_bytes": krbot_bytes,
        "exported_krbot_sha256": krbot_sha,
        "exported_json": str(json_path),
        "wall_sec": round(wall_s, 3),
        "curriculum": [asdict(s) for s in AIM_CURRICULUM_STAGES],
        "reward_weights": asdict(AimRewardWeights()),
        "before": before,
        "before_transfer": before_transfer,
        "stage_progression_eval": stage_summaries,
        "after": after,
        "after_transfer": after_transfer,
        "curve": curve,
    }
    report_path = args.out_dir / "aim_train_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    meta_path = krbot_path.with_suffix(".krbot.meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "arch": "krbot1",
                "param_count": CANONICAL_PARAM_COUNT,
                "sha256": krbot_sha,
                "bytes": krbot_bytes,
                "seed": args.seed,
                "eval_seed": args.eval_seed,
                "total_ppo_episodes": total_episodes_trained,
                "init_weights_sha256": init_sha,
                "aim_drill_hit_acc_before": before["aggregate"]["aim_drill_hit_acc"],
                "aim_drill_hit_acc_after": after["aggregate"]["aim_drill_hit_acc"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[export] krbot={krbot_path} bytes={krbot_bytes} sha256={krbot_sha[:16]} wall={wall_s:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
