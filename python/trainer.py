#!/usr/bin/env python3
"""KrunkBots PyTorch trainer (KRBOT1 canonical 48 -> 128 -> 64 -> 14 = 15,438 params).

Matches `/home/dev/src/KrunkRust/engine/kr-bots/src/{features.rs,policy.rs,json.rs}`
and `/home/dev/src/krunkbots/docs/trajectory_schema.md`.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

OBS_DIM = 48
ACT_DIM = 14
HIDDEN_1 = 128
HIDDEN_2 = 64
CANONICAL_PARAM_COUNT = (OBS_DIM * HIDDEN_1 + HIDDEN_1) + (HIDDEN_1 * HIDDEN_2 + HIDDEN_2) + (HIDDEN_2 * ACT_DIM + ACT_DIM)
WEIGHTS_SCHEMA_V1 = "krunkbots-mlp-v1"

# Canonical KRBOT2 constants matching engine/kr-bots/src/krbot2.rs
WEIGHTS_SCHEMA_V2 = "krunkbots-mlp-v2"
KRBOT2_MODE_OBS_DIM = 16
KRBOT2_NUM_MODES = 38
KRBOT2_MODE_EMBED_DIM = 8
KRBOT2_INPUT_DIM = OBS_DIM + KRBOT2_MODE_OBS_DIM + KRBOT2_MODE_EMBED_DIM  # 72
KRBOT2_EMBED_PARAMS = KRBOT2_NUM_MODES * KRBOT2_MODE_EMBED_DIM  # 304
KRBOT2_PARAM_COUNT = (
    KRBOT2_EMBED_PARAMS
    + (KRBOT2_INPUT_DIM * HIDDEN_1 + HIDDEN_1)
    + (HIDDEN_1 * HIDDEN_2 + HIDDEN_2)
    + (HIDDEN_2 * ACT_DIM + ACT_DIM)
)  # 18,814
KRBOT2_FILE_BYTES = 36 + KRBOT2_PARAM_COUNT * 4  # 75,292

MODE_FEATURE_NAMES: List[str] = [
    "time_remaining_ratio",
    "score_diff_ratio",
    "lives_remaining_ratio",
    "is_team_mode",
    "obj_active",
    "obj_rel_x",
    "obj_rel_y",
    "obj_rel_z",
    "obj_dist",
    "obj_yaw_err",
    "obj_owner_state",
    "obj_progress_or_timer",
    "carry_or_role_state",
    "ally_flag_or_site_at_risk",
    "mode_resource_ratio",
    "ally_nearest_dist",
]

# Exact order matching engine/kr-bots/src/features.rs::FEATURE_NAMES
FEATURE_NAMES: List[str] = [
    "self_pos_x",
    "self_pos_y",
    "self_pos_z",
    "self_vel_x",
    "self_vel_y",
    "self_vel_z",
    "self_speed",
    "on_ground",
    "crouching",
    "slide_timer",
    "can_slide",
    "ammo_ratio",
    "hp_ratio",
    "reload_active",
    "yaw_sin",
    "yaw_cos",
    "pitch",
    "has_enemy",
    "enemy_rel_pos_x",
    "enemy_rel_pos_y",
    "enemy_rel_pos_z",
    "enemy_rel_vel_x",
    "enemy_rel_vel_y",
    "enemy_rel_vel_z",
    "enemy_dist",
    "enemy_los",
    "enemy_yaw_err",
    "enemy_pitch_err",
    "enemy_hp_ratio",
    "ray_0_fwd",
    "ray_1_fwd_right",
    "ray_2_right",
    "ray_3_back_right",
    "ray_4_back",
    "ray_5_back_left",
    "ray_6_left",
    "ray_7_fwd_left",
    "weapon_class",
    "weapon_range",
    "bhop_chain",
    "arc_clearance",
    "threat_yaw_err",
    "goal_dist",
    "goal_yaw_err_with_turn",
    "stuck_ratio",
    "behavior_code",
    "air_time",
    "strafe_phase_sin",
]

OUTPUT_NAMES: List[str] = [
    "move_z",
    "move_x",
    "jump",
    "crouch",
    "fire",
    "aim_dyaw",
    "aim_dpitch",
    "reload",
    "strafe_bias",
    "reserved_9",
    "reserved_10",
    "reserved_11",
    "reserved_12",
    "reserved_13",
]

# Normalization constants matching engine/kr-bots/src/features.rs
POS_SCALE = np.float32(100.0)
VEL_SCALE = np.float32(100.0)
SPEED_SCALE = np.float32(120.0)
SLIDE_TIMER_SCALE = np.float32(0.35)
PITCH_SCALE = np.float32(math.pi / 2.0)
ENEMY_REL_POS_SCALE = np.float32(100.0)
ENEMY_REL_VEL_SCALE = np.float32(50.0)
ENEMY_DIST_SCALE = np.float32(100.0)
ENEMY_YAW_ERR_SCALE = np.float32(math.pi)
ENEMY_PITCH_ERR_SCALE = np.float32(math.pi / 2.0)
WEAPON_CLASS_SCALE = np.float32(15.0)
WEAPON_RANGE_SCALE = np.float32(200.0)
BHOP_CHAIN_SCALE = np.float32(10.0)
THREAT_YAW_ERR_SCALE = np.float32(math.pi)
GOAL_DIST_SCALE = np.float32(100.0)
GOAL_YAW_ERR_SCALE = np.float32(math.pi)
NEXT_TURN_WEIGHT = np.float32(0.25)
AIR_TIME_SCALE = np.float32(2.0)

# Action index groups matching DecodedAction::from_raw
BINARY_ACTION_IDXS = [2, 3, 4, 7]  # jump, crouch, fire, reload
CONT_ACTION_IDXS = [0, 1, 5, 6, 8]  # move_z, move_x, aim_dyaw, aim_dpitch, strafe_bias
RESERVED_ACTION_IDXS = [9, 10, 11, 12, 13]

METRICS_COLUMNS: List[str] = [
    "stage",
    "epoch",
    "wall_sec",
    "loss",
    "policy_kl",
    "entropy",
    "mean_jump_interval",
    "mean_speed",
    "jump_timing_error",
    "imperfection_rate",
    "authenticity_dist",
    "authenticity_status",
]


def wrap_pi(angle: float) -> float:
    return ((angle + math.pi) % (2.0 * math.pi)) - math.pi


def clamp_finite_f32(x: float, lo: float, hi: float) -> np.float32:
    xf = np.float32(x)
    if not np.isfinite(xf):
        return np.float32(0.0)
    if xf < np.float32(lo):
        return np.float32(lo)
    if xf > np.float32(hi):
        return np.float32(hi)
    return xf


def build_feature_vector(
    self_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    self_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    self_speed: Optional[float] = None,
    on_ground: bool = True,
    crouching: bool = False,
    slide_timer: float = 0.0,
    can_slide: bool = True,
    ammo_ratio: float = 1.0,
    hp_ratio: float = 1.0,
    reload_active: bool = False,
    yaw: float = 0.0,
    pitch: float = 0.0,
    has_enemy: bool = False,
    enemy_rel_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    enemy_rel_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    enemy_dist: float = 100.0,
    enemy_los: bool = False,
    enemy_yaw_err: float = 0.0,
    enemy_pitch_err: float = 0.0,
    enemy_hp_ratio: float = 1.0,
    rays_8: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    weapon_class: float = 0.0,
    weapon_range: float = 100.0,
    bhop_chain: float = 0.0,
    arc_clearance: float = 1.0,
    threat_yaw_err: float = 0.0,
    goal_dist: float = 0.0,
    goal_yaw_err: float = 0.0,
    next_turn_angle: float = 0.0,
    stuck_ratio: float = 0.0,
    behavior_code: float = 0.0,
    air_time: float = 0.0,
    strafe_phase: float = 0.0,
) -> np.ndarray:
    """Build canonical [48] float32 feature vector matching engine/kr-bots/src/features.rs."""
    o = np.zeros(OBS_DIM, dtype=np.float32)
    spd = math.hypot(self_vel[0], self_vel[2]) if self_speed is None else self_speed
    o[0] = clamp_finite_f32(np.float32(self_pos[0]) / POS_SCALE, -5.0, 5.0)
    o[1] = clamp_finite_f32(np.float32(self_pos[1]) / POS_SCALE, -5.0, 5.0)
    o[2] = clamp_finite_f32(np.float32(self_pos[2]) / POS_SCALE, -5.0, 5.0)
    o[3] = clamp_finite_f32(np.float32(self_vel[0]) / VEL_SCALE, -3.0, 3.0)
    o[4] = clamp_finite_f32(np.float32(self_vel[1]) / VEL_SCALE, -3.0, 3.0)
    o[5] = clamp_finite_f32(np.float32(self_vel[2]) / VEL_SCALE, -3.0, 3.0)
    o[6] = clamp_finite_f32(np.float32(spd) / SPEED_SCALE, 0.0, 3.0)
    o[7] = np.float32(1.0 if on_ground else 0.0)
    o[8] = np.float32(1.0 if crouching else 0.0)
    o[9] = clamp_finite_f32(np.float32(slide_timer) / SLIDE_TIMER_SCALE, 0.0, 1.0)
    o[10] = np.float32(1.0 if can_slide else 0.0)
    o[11] = clamp_finite_f32(ammo_ratio, 0.0, 1.0)
    o[12] = clamp_finite_f32(hp_ratio, 0.0, 1.0)
    o[13] = np.float32(1.0 if reload_active else 0.0)
    yf = np.float32(yaw)
    o[14] = np.sin(yf) if np.isfinite(yf) else np.float32(0.0)
    o[15] = np.cos(yf) if np.isfinite(yf) else np.float32(1.0)
    o[16] = clamp_finite_f32(np.float32(pitch) / PITCH_SCALE, -1.0, 1.0)
    o[17] = np.float32(1.0 if has_enemy else 0.0)
    o[18] = clamp_finite_f32(np.float32(enemy_rel_pos[0]) / ENEMY_REL_POS_SCALE, -3.0, 3.0)
    o[19] = clamp_finite_f32(np.float32(enemy_rel_pos[1]) / ENEMY_REL_POS_SCALE, -3.0, 3.0)
    o[20] = clamp_finite_f32(np.float32(enemy_rel_pos[2]) / ENEMY_REL_POS_SCALE, -3.0, 3.0)
    o[21] = clamp_finite_f32(np.float32(enemy_rel_vel[0]) / ENEMY_REL_VEL_SCALE, -3.0, 3.0)
    o[22] = clamp_finite_f32(np.float32(enemy_rel_vel[1]) / ENEMY_REL_VEL_SCALE, -3.0, 3.0)
    o[23] = clamp_finite_f32(np.float32(enemy_rel_vel[2]) / ENEMY_REL_VEL_SCALE, -3.0, 3.0)
    o[24] = clamp_finite_f32(np.float32(enemy_dist) / ENEMY_DIST_SCALE, 0.0, 3.0)
    o[25] = np.float32(1.0 if enemy_los else 0.0)
    o[26] = clamp_finite_f32(np.float32(enemy_yaw_err) / ENEMY_YAW_ERR_SCALE, -1.0, 1.0)
    o[27] = clamp_finite_f32(np.float32(enemy_pitch_err) / ENEMY_PITCH_ERR_SCALE, -1.0, 1.0)
    o[28] = clamp_finite_f32(enemy_hp_ratio, 0.0, 1.0)
    for i in range(8):
        o[29 + i] = clamp_finite_f32(rays_8[i] if i < len(rays_8) else 1.0, 0.0, 1.0)
    o[37] = clamp_finite_f32(np.float32(weapon_class) / WEAPON_CLASS_SCALE, 0.0, 1.0)
    o[38] = clamp_finite_f32(np.float32(weapon_range) / WEAPON_RANGE_SCALE, 0.0, 2.0)
    o[39] = clamp_finite_f32(np.float32(bhop_chain) / BHOP_CHAIN_SCALE, 0.0, 2.0)
    o[40] = clamp_finite_f32(arc_clearance, 0.0, 1.0)
    o[41] = clamp_finite_f32(np.float32(threat_yaw_err) / THREAT_YAW_ERR_SCALE, -1.0, 1.0)
    o[42] = clamp_finite_f32(np.float32(goal_dist) / GOAL_DIST_SCALE, 0.0, 3.0)
    o[43] = clamp_finite_f32(
        (np.float32(goal_yaw_err) + np.float32(next_turn_angle) * NEXT_TURN_WEIGHT) / GOAL_YAW_ERR_SCALE,
        -1.0,
        1.0,
    )
    o[44] = clamp_finite_f32(stuck_ratio, 0.0, 1.0)
    o[45] = clamp_finite_f32(behavior_code, 0.0, 1.0)
    o[46] = clamp_finite_f32(np.float32(air_time) / AIR_TIME_SCALE, 0.0, 1.0)
    sf = np.float32(strafe_phase)
    o[47] = np.sin(sf) if np.isfinite(sf) else np.float32(0.0)
    return o


def axes_from_input_mask(mask: int) -> Tuple[float, float]:
    fwd = (1.0 if (mask & 0x0001) else 0.0) - (1.0 if (mask & 0x0002) else 0.0)
    right = (1.0 if (mask & 0x0008) else 0.0) - (1.0 if (mask & 0x0004) else 0.0)
    return fwd, right


def load_dataset_with_modes(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    """Load compiled .npz or v2 .jsonl/.jsonl.gz into (obs[N,48], act[N,14], mode_ids[N], is_synthetic, is_real_human)."""
    if path.suffix == ".npz":
        return _load_npz(path)
    return _load_jsonl(path)


def load_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """Load compiled .npz or v2 .jsonl/.jsonl.gz into (obs[N,48], act[N,14], is_synthetic, is_real_human)."""
    obs, act, _, is_synthetic, is_real_human = load_dataset_with_modes(path)
    return obs, act, is_synthetic, is_real_human


def _load_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}
    is_synthetic = bool(meta.get("synthetic", False))
    is_real_human = (not is_synthetic) and bool(meta.get("human_only_filter", False))

    ep_starts = data["episode_starts"]
    ep_lengths = data["episode_lengths"]
    ep_mode_ids = data["episode_mode_id"] if "episode_mode_id" in data else np.zeros(len(ep_starts), dtype=np.uint16)
    pos = data["pos"]
    vel = data["vel"]
    yaw = data["yaw"]
    pitch = data["pitch"]
    input_mask = data["input_mask"]
    on_ground = data["on_ground"]
    crouch_val = data["crouch_val"]
    slide_timer = data["slide_timer"]
    hp = data["hp"]
    client_dt_ms = data["client_dt_ms"]
    jump_occurred = data["jump_occurred"]

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    mode_list: List[int] = []
    for start, length, ep_mid in zip(ep_starts.tolist(), ep_lengths.tolist(), ep_mode_ids.tolist()):
        mid = int(ep_mid) if (0 <= int(ep_mid) < KRBOT2_NUM_MODES) else 0
        air_t = 0.0
        ground_t = 0.0
        bhop_chain = 0.0
        strafe_phase = 0.0
        for offset in range(length):
            i = start + offset
            dt = max(0.001, float(client_dt_ms[i]) / 1000.0)
            og = bool(on_ground[i])
            if og:
                air_t = 0.0
                ground_t += dt
                if ground_t > 0.25:
                    bhop_chain = 0.0
            else:
                ground_t = 0.0
                air_t += dt
            if bool(jump_occurred[i]):
                bhop_chain = min(20.0, bhop_chain + 1.0)
            strafe_phase += dt * 4.0

            o = build_feature_vector(
                self_pos=(float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])),
                self_vel=(float(vel[i, 0]), float(vel[i, 1]), float(vel[i, 2])),
                on_ground=og,
                crouching=float(crouch_val[i]) > 0.5,
                slide_timer=float(slide_timer[i]),
                can_slide=float(slide_timer[i]) <= 0.0,
                hp_ratio=float(hp[i]) / 100.0,
                yaw=float(yaw[i]),
                pitch=float(pitch[i]),
                bhop_chain=bhop_chain,
                air_time=air_t,
                strafe_phase=strafe_phase,
            )
            obs_list.append(o)
            mode_list.append(mid)

            mask = int(input_mask[i])
            mz, mx = axes_from_input_mask(mask)
            next_i = min(start + length - 1, i + 1)
            dyaw = max(-1.0, min(1.0, wrap_pi(float(yaw[next_i]) - float(yaw[i])) / 0.35))
            dpitch = max(-1.0, min(1.0, (float(pitch[next_i]) - float(pitch[i])) / 0.15))
            a = np.zeros(ACT_DIM, dtype=np.float32)
            a[0] = mz
            a[1] = mx
            a[2] = 1.0 if (mask & 0x0010) else 0.0
            a[3] = 1.0 if (mask & 0x0020) else 0.0
            a[4] = 1.0 if (mask & 0x0040) else 0.0
            a[5] = dyaw
            a[6] = dpitch
            a[7] = 1.0 if (mask & 0x0100) else 0.0
            a[8] = mx
            act_list.append(a)

    if not obs_list:
        raise ValueError(f"Dataset {path} contains 0 usable rows (empty .npz)")
    obs_mat = np.stack(obs_list, axis=0)
    act_mat = np.stack(act_list, axis=0)
    mode_arr = np.array(mode_list, dtype=np.int64)
    if not (np.all(np.isfinite(obs_mat)) and np.all(np.isfinite(act_mat))):
        raise ValueError(f"Dataset {path} contains non-finite values")
    return obs_mat, act_mat, mode_arr, is_synthetic, is_real_human


def _load_jsonl(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    from compile_dataset import _is_verified_human, _validate_episode_stream, _validate_record_integrity

    opener = gzip.open if path.suffix == ".gz" else open
    grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    any_synthetic = False
    all_human = True
    with opener(path, "rt", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            _validate_record_integrity(r, path, lineno)
            if r.get("synthetic", False):
                any_synthetic = True
            if not _is_verified_human(r):
                all_human = False
            key = (
                str(r.get("match_id", r.get("episode_id", "m0"))),
                str(r.get("round_id", "round-0")),
                int(r.get("player_id", r.get("player_sid", 1))),
            )
            grouped.setdefault(key, []).append(r)

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    mode_list: List[int] = []
    seen_nonces_by_match: Dict[str, str] = {}
    for key in sorted(grouped.keys()):
        recs = sorted(grouped[key], key=lambda r: (int(r.get("tick", 0)), int(r.get("input_seq", 0))))
        _validate_episode_stream(key, recs, seen_nonces_by_match, require_human_proof=(all_human and not any_synthetic))
        ep_mid = int(recs[0].get("mode_id", 0))
        mid = ep_mid if (0 <= ep_mid < KRBOT2_NUM_MODES) else 0
        air_t = 0.0
        ground_t = 0.0
        bhop_chain = 0.0
        strafe_phase = 0.0
        for idx, r in enumerate(recs):
            dt = max(0.001, float(r.get("client_dt_ms", 16.6667)) / 1000.0)
            og = bool(r.get("on_ground", True))
            if og:
                air_t = 0.0
                ground_t += dt
                if ground_t > 0.25:
                    bhop_chain = 0.0
            else:
                ground_t = 0.0
                air_t += dt
            if r.get("jump_event") is not None:
                bhop_chain = min(20.0, bhop_chain + 1.0)
            strafe_phase += dt * 4.0

            p3 = r.get("pos", [0.0, 0.0, 0.0])
            v3 = r.get("vel", [0.0, 0.0, 0.0])
            o = build_feature_vector(
                self_pos=(float(p3[0]), float(p3[1]), float(p3[2])),
                self_vel=(float(v3[0]), float(v3[1]), float(v3[2])),
                on_ground=og,
                crouching=float(r.get("crouch_val", 0.0)) > 0.5,
                slide_timer=float(r.get("slide_timer", 0.0)),
                can_slide=bool(r.get("can_slide", True)),
                hp_ratio=float(r.get("hp", 100)) / 100.0,
                yaw=float(r.get("yaw", 0.0)),
                pitch=float(r.get("pitch", 0.0)),
                bhop_chain=bhop_chain,
                air_time=float(r.get("air_time", air_t)),
                strafe_phase=strafe_phase,
            )
            obs_list.append(o)
            mode_list.append(mid)

            mask = int(r.get("input_mask", 0))
            mz, mx = axes_from_input_mask(mask)
            nxt = recs[min(len(recs) - 1, idx + 1)]
            dyaw = max(-1.0, min(1.0, wrap_pi(float(nxt.get("yaw", 0.0)) - float(r.get("yaw", 0.0))) / 0.35))
            dpitch = max(-1.0, min(1.0, (float(nxt.get("pitch", 0.0)) - float(r.get("pitch", 0.0))) / 0.15))
            a = np.zeros(ACT_DIM, dtype=np.float32)
            a[0] = mz
            a[1] = mx
            a[2] = 1.0 if (mask & 0x0010) else 0.0
            a[3] = 1.0 if (mask & 0x0020) else 0.0
            a[4] = 1.0 if (mask & 0x0040) else 0.0
            a[5] = dyaw
            a[6] = dpitch
            a[7] = 1.0 if (mask & 0x0100) else 0.0
            a[8] = mx
            act_list.append(a)

    if not obs_list:
        raise ValueError(f"Dataset {path} contains 0 usable rows")
    obs_mat = np.stack(obs_list, axis=0)
    act_mat = np.stack(act_list, axis=0)
    mode_arr = np.array(mode_list, dtype=np.int64)
    if not (np.all(np.isfinite(obs_mat)) and np.all(np.isfinite(act_mat))):
        raise ValueError(f"Dataset {path} contains non-finite values")
    return obs_mat, act_mat, mode_arr, any_synthetic, (all_human and not any_synthetic)


class KrBotPolicyNet(nn.Module):
    """Canonical KRBOT1 MLP: 48 -> 128 (relu) -> 64 (relu) -> 14 (identity) = 15,438 actor params."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(OBS_DIM, HIDDEN_1)
        self.fc2 = nn.Linear(HIDDEN_1, HIDDEN_2)
        self.fc3 = nn.Linear(HIDDEN_2, ACT_DIM)
        # Training-only PPO heads (never exported to policy_weights.json)
        self.value_head = nn.Linear(HIDDEN_2, 1)
        self.log_std = nn.Parameter(torch.full((len(CONT_ACTION_IDXS),), -1.6, dtype=torch.float32))

    def actor_forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        raw = self.fc3(h)
        val = self.value_head(h).squeeze(-1)
        return raw, val

    def actor_param_count(self) -> int:
        return sum(p.numel() for m in (self.fc1, self.fc2, self.fc3) for p in m.parameters())

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def decode_heads(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bin_logits = raw[..., BINARY_ACTION_IDXS]
        cont_means = torch.tanh(raw[..., CONT_ACTION_IDXS])
        reserved = raw[..., RESERVED_ACTION_IDXS]
        return bin_logits, cont_means, reserved

    def log_prob_and_entropy(self, raw: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Always compute distributions in float32 to prevent fp16 overflow under CUDA AMP
        raw_f = raw.float()
        act_f = act.float()
        bin_logits, cont_means, _ = self.decode_heads(raw_f)
        b_dist = torch.distributions.Bernoulli(logits=bin_logits)
        std = torch.exp(torch.clamp(self.log_std.float(), -4.0, 0.5))
        c_dist = torch.distributions.Normal(cont_means, std)
        logp = b_dist.log_prob(act_f[..., BINARY_ACTION_IDXS]).sum(dim=-1) + c_dist.log_prob(act_f[..., CONT_ACTION_IDXS]).sum(dim=-1)
        ent = b_dist.entropy().sum(dim=-1) + c_dist.entropy().sum(dim=-1)
        return logp, ent


class KrBot2PolicyNet(nn.Module):
    """Canonical KRBOT2 MLP: 48 core + 16 mode + [38,8] mode_embed = 72 -> 128 -> 64 -> 14 (18,814 actor params)."""

    def __init__(self) -> None:
        super().__init__()
        self.mode_embed = nn.Embedding(KRBOT2_NUM_MODES, KRBOT2_MODE_EMBED_DIM)
        self.fc1 = nn.Linear(KRBOT2_INPUT_DIM, HIDDEN_1)
        self.fc2 = nn.Linear(HIDDEN_1, HIDDEN_2)
        self.fc3 = nn.Linear(HIDDEN_2, ACT_DIM)
        self.value_head = nn.Linear(HIDDEN_2, 1)
        self.log_std = nn.Parameter(torch.full((len(CONT_ACTION_IDXS),), -1.6, dtype=torch.float32))

    def _concat_input(self, x: torch.Tensor, mode_ctx: Optional[torch.Tensor] = None, mode_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = x.shape[0]
        if mode_ctx is None:
            mc = torch.zeros((bsz, KRBOT2_MODE_OBS_DIM), dtype=x.dtype, device=x.device)
        else:
            mc = torch.clamp(torch.nan_to_num(mode_ctx.to(dtype=x.dtype, device=x.device), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        if mode_id is None:
            mid = torch.zeros((bsz,), dtype=torch.long, device=x.device)
        else:
            mid = mode_id.to(dtype=torch.long, device=x.device)
            mid = torch.where((mid >= 0) & (mid < KRBOT2_NUM_MODES), mid, torch.zeros_like(mid))
        emb = self.mode_embed(mid).to(dtype=x.dtype)
        return torch.cat([x, mc, emb], dim=-1)

    def actor_forward(self, x: torch.Tensor, mode_ctx: Optional[torch.Tensor] = None, mode_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        inp = self._concat_input(x, mode_ctx, mode_id)
        h = F.relu(self.fc1(inp))
        h = F.relu(self.fc2(h))
        return self.fc3(h)

    def forward(self, x: torch.Tensor, mode_ctx: Optional[torch.Tensor] = None, mode_id: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = self._concat_input(x, mode_ctx, mode_id)
        h = F.relu(self.fc1(inp))
        h = F.relu(self.fc2(h))
        raw = self.fc3(h)
        val = self.value_head(h).squeeze(-1)
        return raw, val

    def actor_param_count(self) -> int:
        return sum(p.numel() for m in (self.mode_embed, self.fc1, self.fc2, self.fc3) for p in m.parameters())

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def decode_heads(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bin_logits = raw[..., BINARY_ACTION_IDXS]
        cont_means = torch.tanh(raw[..., CONT_ACTION_IDXS])
        reserved = raw[..., RESERVED_ACTION_IDXS]
        return bin_logits, cont_means, reserved

    def log_prob_and_entropy(self, raw: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_f = raw.float()
        act_f = act.float()
        bin_logits, cont_means, _ = self.decode_heads(raw_f)
        b_dist = torch.distributions.Bernoulli(logits=bin_logits)
        std = torch.exp(torch.clamp(self.log_std.float(), -4.0, 0.5))
        c_dist = torch.distributions.Normal(cont_means, std)
        logp = b_dist.log_prob(act_f[..., BINARY_ACTION_IDXS]).sum(dim=-1) + c_dist.log_prob(act_f[..., CONT_ACTION_IDXS]).sum(dim=-1)
        ent = b_dist.entropy().sum(dim=-1) + c_dist.entropy().sum(dim=-1)
        return logp, ent

    def warm_start_from_krbot1_file(self, path: Path) -> None:
        """Load KRBOT1 (.json or .krbot) into fc1[:, 0:48], b1, fc2, fc3; zero-init fc1[:, 48:72] and mode_embed."""
        if path.suffix == ".krbot":
            raw = path.read_bytes()
            if len(raw) != 24 + CANONICAL_PARAM_COUNT * 4 or raw[:8] != b"KRBOT1\x00\x00":
                raise ValueError(f"Invalid KRBOT1 binary for warm-start: {path}")
            arr = np.frombuffer(raw[24:], dtype="<f4")
            o = 0
            w1 = arr[o : o + HIDDEN_1 * OBS_DIM].reshape(HIDDEN_1, OBS_DIM); o += HIDDEN_1 * OBS_DIM
            b1 = arr[o : o + HIDDEN_1]; o += HIDDEN_1
            w2 = arr[o : o + HIDDEN_2 * HIDDEN_1].reshape(HIDDEN_2, HIDDEN_1); o += HIDDEN_2 * HIDDEN_1
            b2 = arr[o : o + HIDDEN_2]; o += HIDDEN_2
            w3 = arr[o : o + ACT_DIM * HIDDEN_2].reshape(ACT_DIM, HIDDEN_2); o += ACT_DIM * HIDDEN_2
            b3 = arr[o : o + ACT_DIM]
        else:
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("schema") != WEIGHTS_SCHEMA_V1:
                raise ValueError(f"Expected {WEIGHTS_SCHEMA_V1} for warm-start, got {d.get('schema')}")
            w1 = np.array(d["layers"][0]["weight"], dtype=np.float32)
            b1 = np.array(d["layers"][0]["bias"], dtype=np.float32)
            w2 = np.array(d["layers"][1]["weight"], dtype=np.float32)
            b2 = np.array(d["layers"][1]["bias"], dtype=np.float32)
            w3 = np.array(d["layers"][2]["weight"], dtype=np.float32)
            b3 = np.array(d["layers"][2]["bias"], dtype=np.float32)

        # Seed mode_embed deterministically to match engine/kr-bots/src/krbot2.rs::warm_start_from_krbot1.
        # Keeps step-0 output bit-exact vs KRBOT1 (since fc1[:, 48:72] == 0) while breaking symmetry
        # so fc1[:, 64:72] receives non-zero distinct gradient on step 0.
        emb = np.zeros((KRBOT2_NUM_MODES, KRBOT2_MODE_EMBED_DIM), dtype=np.float32)
        for m in range(KRBOT2_NUM_MODES):
            for d in range(KRBOT2_MODE_EMBED_DIM):
                angle = np.float32(m * KRBOT2_MODE_EMBED_DIM + d + 1) * np.float32(0.71319) + np.float32(m) * np.float32(1.137)
                val = np.float32(math.sin(float(angle))) * np.float32(0.1)
                if abs(float(val)) < 1e-3:
                    val = np.float32(0.01 if (m + d) % 2 == 0 else -0.01)
                emb[m, d] = val

        with torch.no_grad():
            self.mode_embed.weight.copy_(torch.from_numpy(emb))
            self.fc1.weight.zero_()
            self.fc1.weight[:, :OBS_DIM].copy_(torch.from_numpy(np.array(w1, copy=True)))
            self.fc1.bias.copy_(torch.from_numpy(np.array(b1, copy=True)))
            self.fc2.weight.copy_(torch.from_numpy(np.array(w2, copy=True)))
            self.fc2.bias.copy_(torch.from_numpy(np.array(b2, copy=True)))
            self.fc3.weight.copy_(torch.from_numpy(np.array(w3, copy=True)))
            self.fc3.bias.copy_(torch.from_numpy(np.array(b3, copy=True)))


def _forward_policy(
    model: nn.Module,
    x: torch.Tensor,
    mode_ctx: Optional[torch.Tensor] = None,
    mode_id: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model, KrBot2PolicyNet):
        return model(x, mode_ctx=mode_ctx, mode_id=mode_id)
    return model(x)


def policy_kl_divergence(
    model: nn.Module,
    anchor: nn.Module,
    x: torch.Tensor,
    mode_ctx: Optional[torch.Tensor] = None,
    mode_id: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    raw_c, _ = _forward_policy(model, x, mode_ctx=mode_ctx, mode_id=mode_id)
    with torch.no_grad():
        raw_r, _ = _forward_policy(anchor, x, mode_ctx=mode_ctx, mode_id=mode_id)
    bc, cc, _ = model.decode_heads(raw_c.float())
    br, cr, _ = anchor.decode_heads(raw_r.float())

    p = torch.sigmoid(bc).clamp(1e-6, 1.0 - 1e-6)
    q = torch.sigmoid(br).clamp(1e-6, 1.0 - 1e-6)
    kl_b = (p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))).sum(dim=-1)

    sc = torch.exp(torch.clamp(model.log_std.float(), -4.0, 0.5))
    sr = torch.exp(torch.clamp(anchor.log_std.float(), -4.0, 0.5)).detach()
    kl_c = (torch.log(sr / sc) + (sc.pow(2) + (cc - cr).pow(2)) / (2.0 * sr.pow(2)) - 0.5).sum(dim=-1)
    return (kl_b + kl_c).mean()


# Single authoritative chained-hop imperfection definition shared with
# harness/src/metrics.rs and /home/dev/src/krunkbots/docs/metrics_spec.md:
# At 30 Hz (dt=33.333ms): 0 ticks (0ms) = imperfect (robotic), 1-2 ticks (33.33/66.67ms) = clean, 3+ ticks (>=100ms) = imperfect.
IMPERFECTION_DWELL_MIN_MS = 15.0
IMPERFECTION_DWELL_MAX_MS = 85.0


def is_imperfect_jump_dwell(dwell_ms: float) -> bool:
    """Authoritative landing-dwell imperfection check matching harness/src/metrics.rs."""
    return bool(dwell_ms < IMPERFECTION_DWELL_MIN_MS or dwell_ms > IMPERFECTION_DWELL_MAX_MS)


@dataclass
class BhopSimEnv:
    """Deterministic Krunker bhop/slide-hop + combat target kinematics env for PPO/DAgger & eval."""

    dt: float = 1.0 / 30.0
    gravity: float = 280.0
    jump_vel: float = 72.0
    ground_accel: float = 420.0
    air_accel: float = 140.0
    ground_friction: float = 6.5
    slide_friction: float = 1.1
    base_max_speed: float = 78.0
    slide_boost: float = 24.0
    max_speed: float = 190.0

    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    yaw: float = 0.0
    pitch: float = 0.0
    on_ground: bool = True
    crouching: bool = False
    slide_timer: float = 0.0
    can_slide: bool = True
    air_time: float = 0.0
    ground_time: float = 0.0
    time_since_land: float = 2.0
    has_landed_since_reset: bool = False
    last_land_v_pre: float = 0.0
    last_land_had_slide: bool = False
    last_land_min_speed: float = 0.0
    bhop_chain: float = 0.0
    strafe_phase: float = 0.0
    goal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -150.0], dtype=np.float64))
    # Combat target state (feeds obs slots 11-13 and 17-28)
    enemy_pos: np.ndarray = field(default_factory=lambda: np.array([25.0, 0.0, -90.0], dtype=np.float64))
    enemy_vel: np.ndarray = field(default_factory=lambda: np.array([18.0, 0.0, 0.0], dtype=np.float64))
    enemy_hp: float = 100.0
    self_hp: float = 100.0
    ammo: int = 30
    max_ammo: int = 30
    reload_timer: float = 0.0
    fire_cooldown: float = 0.0
    tick: int = 0

    def _spawn_enemy(self, rng: random.Random) -> None:
        ang = self.yaw + rng.uniform(-0.7, 0.7)
        dist = rng.uniform(55.0, 125.0)
        self.enemy_pos = np.array(
            [self.pos[0] - math.sin(ang) * dist, 0.0, self.pos[2] - math.cos(ang) * dist],
            dtype=np.float64,
        )
        strafe_ang = ang + math.pi * 0.5
        espd = rng.uniform(-32.0, 32.0)
        self.enemy_vel = np.array([-math.sin(strafe_ang) * espd, 0.0, -math.cos(strafe_ang) * espd], dtype=np.float64)
        self.enemy_hp = 100.0

    def reset(self, rng: random.Random) -> np.ndarray:
        self.pos = np.zeros(3, dtype=np.float64)
        self.yaw = rng.uniform(-0.3, 0.3)
        self.pitch = rng.uniform(-0.08, 0.08)
        spd = rng.uniform(45.0, 75.0)
        self.vel = np.array([-math.sin(self.yaw) * spd, 0.0, -math.cos(self.yaw) * spd], dtype=np.float64)
        self.on_ground = True
        self.crouching = False
        self.slide_timer = 0.0
        self.can_slide = True
        self.air_time = 0.0
        self.ground_time = 0.0
        self.time_since_land = 2.0
        self.has_landed_since_reset = False
        self.last_land_v_pre = 0.0
        self.last_land_had_slide = False
        self.last_land_min_speed = spd
        self.bhop_chain = 0.0
        self.strafe_phase = 0.0
        ang = self.yaw + rng.uniform(-0.4, 0.4)
        self.goal = np.array([-math.sin(ang) * 160.0, 0.0, -math.cos(ang) * 160.0], dtype=np.float64)
        self.self_hp = 100.0
        self.ammo = self.max_ammo
        self.reload_timer = 0.0
        self.fire_cooldown = 0.0
        self._spawn_enemy(rng)
        self.tick = 0
        return self._obs()

    def _enemy_errors(self) -> Tuple[np.ndarray, float, float, float]:
        rel = self.enemy_pos - self.pos
        horiz = math.hypot(rel[0], rel[2])
        dist = math.sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2])
        target_yaw = math.atan2(-rel[0], -rel[2]) if horiz > 1e-5 else self.yaw
        target_pitch = math.atan2(rel[1], max(horiz, 1e-5))
        return rel, dist, wrap_pi(target_yaw - self.yaw), target_pitch - self.pitch

    def _obs(self) -> np.ndarray:
        dx = self.goal[0] - self.pos[0]
        dz = self.goal[2] - self.pos[2]
        gdist = math.hypot(dx, dz)
        target_yaw = math.atan2(-dx, -dz)
        goal_yaw_err = wrap_pi(target_yaw - self.yaw)
        rel, edist, eyaw_err, epitch_err = self._enemy_errors()
        enemy_los = edist <= 180.0
        return build_feature_vector(
            self_pos=(float(self.pos[0]), float(self.pos[1]), float(self.pos[2])),
            self_vel=(float(self.vel[0]), float(self.vel[1]), float(self.vel[2])),
            on_ground=self.on_ground,
            crouching=self.crouching,
            slide_timer=self.slide_timer,
            can_slide=self.can_slide,
            ammo_ratio=self.ammo / float(self.max_ammo),
            hp_ratio=self.self_hp / 100.0,
            reload_active=self.reload_timer > 0.0,
            yaw=self.yaw,
            pitch=self.pitch,
            has_enemy=True,
            enemy_rel_pos=(float(rel[0]), float(rel[1]), float(rel[2])),
            enemy_rel_vel=(float(self.enemy_vel[0]), float(self.enemy_vel[1]), float(self.enemy_vel[2])),
            enemy_dist=edist,
            enemy_los=enemy_los,
            enemy_yaw_err=eyaw_err,
            enemy_pitch_err=epitch_err,
            enemy_hp_ratio=self.enemy_hp / 100.0,
            bhop_chain=self.bhop_chain,
            goal_dist=gdist,
            goal_yaw_err=goal_yaw_err,
            air_time=self.air_time,
            strafe_phase=self.strafe_phase,
        )

    def step(self, act: np.ndarray, rng: Optional[random.Random] = None) -> Tuple[np.ndarray, float, Dict[str, float]]:
        move_z = max(-1.0, min(1.0, float(act[0])))
        move_x = max(-1.0, min(1.0, float(act[1])))
        jump = float(act[2]) >= 0.5
        crouch = float(act[3]) >= 0.5
        fire = float(act[4]) >= 0.5
        dyaw = max(-1.0, min(1.0, float(act[5]))) * 0.35
        dpitch = max(-1.0, min(1.0, float(act[6]))) * 0.15
        reload_req = float(act[7]) >= 0.5

        self.yaw = wrap_pi(self.yaw + dyaw)
        self.pitch = max(-1.5708, min(1.5708, self.pitch + dpitch))

        fwd_x, fwd_z = -math.sin(self.yaw), -math.cos(self.yaw)
        right_x, right_z = math.cos(self.yaw), -math.sin(self.yaw)
        wx = move_z * fwd_x + move_x * right_x
        wz = move_z * fwd_z + move_x * right_z
        wlen = math.hypot(wx, wz)
        if wlen > 1e-6:
            wx /= wlen
            wz /= wlen

        was_on_ground = self.on_ground
        jumped_now = False
        timing_err = -1.0
        hop_imperfect = 0.0

        if self.on_ground:
            spd = math.hypot(self.vel[0], self.vel[2])
            if spd < self.last_land_min_speed:
                self.last_land_min_speed = spd
            if crouch and self.can_slide and spd > 55.0:
                self.slide_timer = 0.35
                self.can_slide = False
                self.last_land_had_slide = True
                self.vel[0] += fwd_x * self.slide_boost
                self.vel[2] += fwd_z * self.slide_boost
            fric = self.slide_friction if (crouch and self.slide_timer > 0.0) else self.ground_friction
            new_spd = max(0.0, spd - spd * fric * self.dt)
            if spd > 1e-6:
                s = new_spd / spd
                self.vel[0] *= s
                self.vel[2] *= s
            if wlen > 1e-6:
                proj = self.vel[0] * wx + self.vel[2] * wz
                accel = min(max(0.0, self.base_max_speed - proj), self.ground_accel * self.dt)
                self.vel[0] += wx * accel
                self.vel[2] += wz * accel
            self.slide_timer = max(0.0, self.slide_timer - self.dt)
            if jump:
                self.vel[1] = self.jump_vel
                self.on_ground = False
                self.can_slide = True
                jumped_now = True
                if self.has_landed_since_reset:
                    timing_err = abs(self.time_since_land)
                    dwell_ms = timing_err * 1000.0
                    if is_imperfect_jump_dwell(dwell_ms):
                        hop_imperfect = 1.0
                    if dwell_ms <= 1500.0:
                        self.bhop_chain = min(20.0, self.bhop_chain + 1.0)
        else:
            if wlen > 1e-6:
                proj = self.vel[0] * wx + self.vel[2] * wz
                accel = min(max(0.0, 22.0 - proj), self.air_accel * self.dt)
                self.vel[0] += wx * accel
                self.vel[2] += wz * accel
            self.vel[1] -= self.gravity * self.dt

        self.crouching = crouch
        h_spd = math.hypot(self.vel[0], self.vel[2])
        if h_spd > self.max_speed:
            s = self.max_speed / h_spd
            self.vel[0] *= s
            self.vel[2] *= s
            h_spd = self.max_speed

        self.pos += self.vel * self.dt
        if self.pos[1] <= 0.0:
            self.pos[1] = 0.0
            self.vel[1] = 0.0
            if not self.on_ground:
                self.time_since_land = 0.0
                self.has_landed_since_reset = True
                self.last_land_v_pre = h_spd
                self.last_land_had_slide = self.slide_timer > 0.0
                self.last_land_min_speed = h_spd
            self.on_ground = True
        if self.on_ground:
            self.air_time = 0.0
            self.ground_time += self.dt
            self.time_since_land = min(2.0, self.time_since_land + self.dt)
            if self.ground_time > 0.25:
                self.bhop_chain = 0.0
        else:
            self.ground_time = 0.0
            self.air_time = min(3.0, self.air_time + self.dt)

        if math.hypot(self.goal[0] - self.pos[0], self.goal[2] - self.pos[2]) < 25.0:
            self.goal[0] += fwd_x * 160.0
            self.goal[2] += fwd_z * 160.0

        # Step moving combat target & resolve firing/reloading
        self.enemy_pos += self.enemy_vel * self.dt
        if self.tick % 45 == 0:
            self.enemy_vel = -self.enemy_vel
        self.fire_cooldown = max(0.0, self.fire_cooldown - self.dt)
        if self.reload_timer > 0.0:
            self.reload_timer = max(0.0, self.reload_timer - self.dt)
            if self.reload_timer <= 0.0:
                self.ammo = self.max_ammo

        _, edist, eyaw_err, epitch_err = self._enemy_errors()
        enemy_los = edist <= 180.0
        combat_reward = 0.0
        if enemy_los:
            combat_reward += 0.15 * max(0.0, math.cos(eyaw_err)) * max(0.0, math.cos(epitch_err))
        if reload_req and self.ammo == 0 and self.reload_timer <= 0.0:
            self.reload_timer = 1.2
            combat_reward += 0.20
        elif fire and self.reload_timer <= 0.0 and self.fire_cooldown <= 0.0 and self.ammo > 0:
            self.ammo -= 1
            self.fire_cooldown = 0.10
            if enemy_los and abs(eyaw_err) < 0.14 and abs(epitch_err) < 0.14:
                self.enemy_hp -= 28.0
                combat_reward += 0.80
                if self.enemy_hp <= 0.0:
                    combat_reward += 2.50
                    self._spawn_enemy(rng if rng is not None else random.Random(self.tick + 7))
            elif (not enemy_los) or abs(eyaw_err) > 0.14 or abs(epitch_err) > 0.14:
                combat_reward -= 0.16

        self.strafe_phase += self.dt * 4.0
        self.tick += 1
        obs = self._obs()

        # Movement + authoritative imperfection-aligned jump reward + combat reward
        reward = 0.01 * h_spd - 0.05 * abs(dyaw) - 0.05 * abs(dpitch) + combat_reward
        if jumped_now and was_on_ground:
            reward += 0.10 if hop_imperfect > 0.5 else 0.50
        return obs, float(reward), {
            "speed": h_spd,
            "jumped": 1.0 if jumped_now else 0.0,
            "jump_timing_error": timing_err,
            "hop_imperfect": hop_imperfect,
        }


def evaluate_policy(
    model: nn.Module,
    device: torch.device,
    human_ref_obs: Optional[np.ndarray],
    provenance_tag: str = "[PROV] provisional_no_human_ref",
    episodes: int = 3,
    horizon: int = 90,
    seed: int = 1234,
    mode_id: int = 0,
) -> Dict[str, Any]:
    model.eval()
    rng = random.Random(seed)
    env = BhopSimEnv()
    mid_t = torch.tensor([mode_id], dtype=torch.long, device=device)
    speeds: List[float] = []
    jump_intervals: List[float] = []
    timing_errors: List[float] = []
    imperfect_jumps = 0
    total_jumps = 0
    entropies: List[float] = []
    rollout_obs: List[np.ndarray] = []

    with torch.no_grad():
        for _ in range(episodes):
            obs = env.reset(rng)
            last_jump: Optional[int] = None
            for t in range(horizon):
                rollout_obs.append(obs)
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                raw, _ = _forward_policy(model, x, mode_id=mid_t)
                b_logits, c_means, _ = model.decode_heads(raw)
                b_probs = torch.sigmoid(b_logits)
                act = np.zeros(ACT_DIM, dtype=np.float32)
                for idx_i, act_i in enumerate(BINARY_ACTION_IDXS):
                    act[act_i] = 1.0 if b_probs[0, idx_i].item() >= 0.5 else 0.0
                for idx_i, act_i in enumerate(CONT_ACTION_IDXS):
                    act[act_i] = float(c_means[0, idx_i].item())
                _, ent = model.log_prob_and_entropy(raw, torch.from_numpy(act).unsqueeze(0).to(device))
                entropies.append(float(ent.item()))
                obs, _, info = env.step(act, rng=rng)
                speeds.append(info["speed"])
                if info["jumped"] > 0.5:
                    total_jumps += 1
                    if info["hop_imperfect"] > 0.5:
                        imperfect_jumps += 1
                    if last_jump is not None:
                        jump_intervals.append((t - last_jump) * env.dt)
                    last_jump = t
                if info["jump_timing_error"] >= 0.0:
                    timing_errors.append(info["jump_timing_error"])

    # Only compute authenticity distance when a REAL human reference set is provided
    if human_ref_obs is not None and len(human_ref_obs) > 0 and rollout_obs:
        r_mat = np.stack(rollout_obs, axis=0)
        mean_diff = np.linalg.norm(r_mat.mean(axis=0) - human_ref_obs.mean(axis=0))
        std_diff = np.linalg.norm(r_mat.std(axis=0) - human_ref_obs.std(axis=0))
        auth_dist = float(0.5 * (mean_diff + std_diff) / math.sqrt(OBS_DIM))
        auth_status = "real_human_ref"
    else:
        auth_dist = float("nan")
        auth_status = provenance_tag

    imperf_rate = (imperfect_jumps / float(total_jumps)) if total_jumps > 0 else float("nan")
    return {
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
        "mean_jump_interval": float(np.mean(jump_intervals)) if jump_intervals else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "jump_timing_error": float(np.mean(timing_errors)) if timing_errors else 0.0,
        "imperfection_rate": imperf_rate,
        "authenticity_dist": auth_dist,
        "authenticity_status": auth_status,
    }


def export_krbot1_json(
    model: KrBotPolicyNet,
    out_path: Path,
    fixture_only_not_trained: bool,
    dataset_tier: str = "unverified",
    authenticity_status: str = "[PROV] provisional_no_human_ref",
) -> int:
    """Export exact `krunkbots-mlp-v1` JSON accepted by `kr_bots::PolicyNet::from_json_str`.

    Weights and biases are serialized at full float32 precision so Python and Rust
    forward passes match within <= 5.6e-8 max absolute error.
    """
    layer_defs = [
        (model.fc1, "relu"),
        (model.fc2, "relu"),
        (model.fc3, "identity"),
    ]
    layers_json: List[Dict[str, Any]] = []
    for lin, act_name in layer_defs:
        w = lin.weight.detach().cpu().to(torch.float32).numpy()
        b = lin.bias.detach().cpu().to(torch.float32).numpy()
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError("Non-finite weights detected during export")
        layers_json.append(
            {
                "in_dim": int(lin.in_features),
                "out_dim": int(lin.out_features),
                "activation": act_name,
                "weight": [[float(v) for v in row] for row in w],
                "bias": [float(v) for v in b],
            }
        )

    payload = {
        "schema": WEIGHTS_SCHEMA_V1,
        "fixture_only_not_trained": bool(fixture_only_not_trained),
        "dataset_tier": dataset_tier,
        "authenticity_status": authenticity_status,
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "features": FEATURE_NAMES,
        "layers": layers_json,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp, out_path)
    return out_path.stat().st_size


def export_krbot2_json(
    model: KrBot2PolicyNet,
    out_path: Path,
    fixture_only_not_trained: bool,
    dataset_tier: str = "unverified",
    authenticity_status: str = "[PROV] provisional_no_human_ref",
) -> int:
    """Export exact `krunkbots-mlp-v2` JSON accepted by `kr_bots::krbot2::Krbot2Policy::from_json_str`."""
    emb = model.mode_embed.weight.detach().cpu().to(torch.float32).numpy()
    if not np.all(np.isfinite(emb)):
        raise ValueError("Non-finite mode_embed weights detected during KRBOT2 export")
    layers_json: List[Dict[str, Any]] = []
    for lin, act_name in ((model.fc1, "relu"), (model.fc2, "relu"), (model.fc3, "identity")):
        w = lin.weight.detach().cpu().to(torch.float32).numpy()
        b = lin.bias.detach().cpu().to(torch.float32).numpy()
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError("Non-finite layer weights detected during KRBOT2 export")
        layers_json.append(
            {
                "in_dim": int(lin.in_features),
                "out_dim": int(lin.out_features),
                "activation": act_name,
                "weight": [[float(v) for v in row] for row in w],
                "bias": [float(v) for v in b],
            }
        )

    payload = {
        "schema": WEIGHTS_SCHEMA_V2,
        "fixture_only_not_trained": bool(fixture_only_not_trained),
        "dataset_tier": dataset_tier,
        "authenticity_status": authenticity_status,
        "core_obs_dim": OBS_DIM,
        "mode_obs_dim": KRBOT2_MODE_OBS_DIM,
        "num_modes": KRBOT2_NUM_MODES,
        "mode_embed_dim": KRBOT2_MODE_EMBED_DIM,
        "obs_dim": KRBOT2_INPUT_DIM,
        "act_dim": ACT_DIM,
        "features": FEATURE_NAMES,
        "mode_features": MODE_FEATURE_NAMES,
        "mode_embed": [[float(v) for v in row] for row in emb],
        "layers": layers_json,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp, out_path)
    return out_path.stat().st_size


def export_krbot2_binary(model: KrBot2PolicyNet, out_path: Path) -> int:
    """Export canonical KRBOT2 binary (75,292 bytes) matching `engine/kr-bots/src/krbot2.rs`."""
    buf = bytearray()
    buf.extend(b"KRBOT2\x00\x00")
    buf.extend(
        struct.pack(
            "<7I",
            OBS_DIM,
            KRBOT2_MODE_OBS_DIM,
            KRBOT2_NUM_MODES,
            KRBOT2_MODE_EMBED_DIM,
            HIDDEN_1,
            HIDDEN_2,
            ACT_DIM,
        )
    )
    emb = np.ascontiguousarray(model.mode_embed.weight.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
    if not np.all(np.isfinite(emb)):
        raise ValueError("Non-finite mode_embed weights during KRBOT2 binary export")
    buf.extend(emb.tobytes())
    for lin in (model.fc1, model.fc2, model.fc3):
        w = np.ascontiguousarray(lin.weight.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
        b = np.ascontiguousarray(lin.bias.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError("Non-finite weights during KRBOT2 binary export")
        buf.extend(w.tobytes())
        buf.extend(b.tobytes())
    if len(buf) != KRBOT2_FILE_BYTES:
        raise ValueError(f"KRBOT2 binary size {len(buf)} != expected {KRBOT2_FILE_BYTES}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".krbot.tmp")
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, out_path)
    return out_path.stat().st_size


def export_krbot1_binary(model: KrBotPolicyNet, out_path: Path) -> int:
    """Export canonical KRBOT1 binary (61,776 bytes) for `harness --weights <path.krbot>` and `kr-server::bot_nn`."""
    buf = bytearray()
    buf.extend(b"KRBOT1\x00\x00")
    buf.extend(struct.pack("<4I", OBS_DIM, HIDDEN_1, HIDDEN_2, ACT_DIM))
    for lin in (model.fc1, model.fc2, model.fc3):
        w = np.ascontiguousarray(lin.weight.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
        b = np.ascontiguousarray(lin.bias.detach().cpu().to(torch.float32).numpy(), dtype="<f4")
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            raise ValueError("Non-finite weights detected during KRBOT1 binary export")
        buf.extend(w.tobytes())
        buf.extend(b.tobytes())
    expected = 24 + CANONICAL_PARAM_COUNT * 4
    if len(buf) != expected:
        raise ValueError(f"KRBOT1 binary size {len(buf)} != expected {expected}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".krbot.tmp")
    with open(tmp, "wb") as fh:
        fh.write(buf)
    os.replace(tmp, out_path)
    return out_path.stat().st_size


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    anchor: Optional[nn.Module],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    stage: str,
    bc_done: int,
    refine_done: int,
    best_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "anchor_state": anchor.state_dict() if anchor is not None else None,
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "stage": stage,
            "bc_epoch_done": bc_done,
            "refine_epoch_done": refine_done,
            "best_loss": best_loss,
            "py_rng_state": random.getstate(),
            "np_rng_state": np.random.get_state(),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        tmp,
    )
    os.replace(tmp, path)


def append_metrics_row(csv_path: Path, row: Dict[str, Any]) -> None:
    write_header = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=METRICS_COLUMNS)
        if write_header:
            w.writeheader()
        out: Dict[str, Any] = {}
        for col in METRICS_COLUMNS:
            val = row[col]
            if isinstance(val, float):
                out[col] = "" if math.isnan(val) else f"{val:.6f}"
            else:
                out[col] = val
        w.writerow(out)


def bc_loss_fn(model: KrBotPolicyNet, raw: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    b_logits, c_means, res = model.decode_heads(raw)
    loss_bin = F.binary_cross_entropy_with_logits(b_logits, target[:, BINARY_ACTION_IDXS])
    loss_cont = F.smooth_l1_loss(c_means, target[:, CONT_ACTION_IDXS])
    loss_res = F.mse_loss(res, torch.zeros_like(res))
    return loss_bin + 2.0 * loss_cont + 0.1 * loss_res


def run_ppo_epoch(
    model: nn.Module,
    anchor: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
    episodes_per_epoch: int,
    horizon: int,
    kl_coef: float,
    seed: int,
    imperf_low: float = 0.03,
    imperf_high: float = 0.10,
    imperf_penalty: float = 0.4,
    mode_id: int = 0,
) -> Tuple[float, float]:
    rng = random.Random(seed)
    env = BhopSimEnv()
    obs_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []
    logp_buf: List[float] = []
    rew_buf: List[float] = []
    val_buf: List[float] = []
    terminated_buf: List[bool] = []
    truncated_buf: List[bool] = []
    trunc_val_buf: List[float] = []
    clean_jump_steps: List[int] = []
    imperfect_jump_steps: List[int] = []
    mid_t = torch.tensor([mode_id], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        for _ in range(episodes_per_epoch):
            obs = env.reset(rng)
            for t in range(horizon):
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                raw, val = _forward_policy(model, x, mode_id=mid_t)
                b_logits, c_means, _ = model.decode_heads(raw.float())
                b_act = torch.distributions.Bernoulli(logits=b_logits).sample()
                std = torch.exp(torch.clamp(model.log_std.float(), -4.0, 0.5))
                # Keep raw unclamped continuous sample in act_buf so log_prob_and_entropy
                # matches the exact sampling distribution; clamp only the action sent to env.
                c_act_raw = torch.distributions.Normal(c_means, std).sample()
                act_t = torch.zeros((1, ACT_DIM), dtype=torch.float32, device=device)
                act_t[:, BINARY_ACTION_IDXS] = b_act
                act_t[:, CONT_ACTION_IDXS] = c_act_raw
                logp, _ = model.log_prob_and_entropy(raw, act_t)
                act_np = act_t.squeeze(0).cpu().numpy()
                act_env = act_np.copy()
                act_env[CONT_ACTION_IDXS] = np.clip(act_env[CONT_ACTION_IDXS], -1.0, 1.0)
                nxt, rew, info = env.step(act_env, rng=rng)
                step_idx = len(rew_buf)
                if info["jumped"] > 0.5:
                    if info["hop_imperfect"] > 0.5:
                        imperfect_jump_steps.append(step_idx)
                    else:
                        clean_jump_steps.append(step_idx)
                is_trunc = t == horizon - 1
                if is_trunc:
                    nxt_t = torch.from_numpy(nxt).unsqueeze(0).to(device)
                    _, nxt_val = _forward_policy(model, nxt_t, mode_id=mid_t)
                    trunc_v = float(nxt_val.item())
                else:
                    trunc_v = 0.0
                obs_buf.append(obs)
                act_buf.append(act_np)
                logp_buf.append(float(logp.item()))
                rew_buf.append(rew)
                val_buf.append(float(val.item()))
                terminated_buf.append(False)
                truncated_buf.append(is_trunc)
                trunc_val_buf.append(trunc_v)
                obs = nxt

    n = len(rew_buf)
    if n == 0:
        return 0.0, 0.0

    # Per-step attributable imperfection-band shaping (no uniform batch constant smearing):
    # if too robotic (< imperf_low), penalize clean jump steps strongly enough to overcome
    # the +0.40 clean-over-imperfect jump bonus at imperf_rate == 0; if too sloppy (> imperf_high),
    # penalize imperfect jump steps.
    total_jumps = len(clean_jump_steps) + len(imperfect_jump_steps)
    if total_jumps > 0 and imperf_penalty > 0.0:
        imperf_rate = len(imperfect_jump_steps) / float(total_jumps)
        if imperf_rate < imperf_low and clean_jump_steps:
            gap = (imperf_low - imperf_rate) / max(imperf_low, 1e-6)
            pen = max(imperf_penalty, 0.50) * gap * (total_jumps / float(len(clean_jump_steps)))
            for s_idx in clean_jump_steps:
                rew_buf[s_idx] -= pen
        elif imperf_rate > imperf_high and imperfect_jump_steps:
            pen = imperf_penalty * (imperf_rate - imperf_high) * (total_jumps / float(len(imperfect_jump_steps)))
            for s_idx in imperfect_jump_steps:
                rew_buf[s_idx] -= pen

    # Proper GAE separating terminal death from time-limit truncation:
    # bootstrap with V(nxt) on truncation, reset GAE recursion across episode boundaries.
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for i in reversed(range(n)):
        is_term = terminated_buf[i]
        is_trunc = truncated_buf[i]
        if is_term:
            next_val = 0.0
        elif is_trunc:
            next_val = trunc_val_buf[i]
        else:
            next_val = val_buf[i + 1]
        delta = rew_buf[i] + 0.99 * next_val - val_buf[i]
        cont = 0.0 if (is_term or is_trunc) else 1.0
        last_gae = delta + 0.99 * 0.95 * cont * last_gae
        adv[i] = last_gae
    ret = adv + np.array(val_buf, dtype=np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    x_t = torch.from_numpy(np.stack(obs_buf, axis=0)).to(device)
    a_t = torch.from_numpy(np.stack(act_buf, axis=0)).to(device)
    old_lp = torch.tensor(logp_buf, dtype=torch.float32, device=device)
    adv_t = torch.from_numpy(adv).to(device)
    ret_t = torch.from_numpy(ret).to(device)
    mid_all = torch.full((n,), mode_id, dtype=torch.long, device=device)

    model.train()
    losses: List[float] = []
    kls: List[float] = []
    mb = min(128, n)
    # Run PPO updates in strict float32 on CUDA/CPU: fp16 autocast overflows Bernoulli/Normal log-probs
    # and importance ratios on T4, while fp32 is fast and exact for 15,438/18,814 parameters.
    for _ in range(3):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, mb):
            idx = perm[s : s + mb]
            mb_weight = idx.numel() / float(mb)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw, vals = _forward_policy(model, x_t[idx].float(), mode_id=mid_all[idx])
                lp, ent = model.log_prob_and_entropy(raw, a_t[idx])
                ratio = torch.exp(torch.clamp(lp - old_lp[idx], -10.0, 10.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[idx]
                pi_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * F.mse_loss(vals.float(), ret_t[idx].float())
                kl = policy_kl_divergence(model, anchor, x_t[idx].float(), mode_id=mid_all[idx])
                loss = pi_loss + 0.5 * v_loss + kl_coef * kl - 0.005 * ent.mean()
            (loss * mb_weight).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            kls.append(float(kl.item()))
    return float(np.mean(losses)), float(np.mean(kls))


def run_dagger_epoch(
    model: nn.Module,
    anchor: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    scaler: Optional[torch.amp.GradScaler],
    episodes_per_epoch: int,
    horizon: int,
    seed: int,
    mode_id: int = 0,
) -> Tuple[float, float]:
    rng = random.Random(seed)
    env = BhopSimEnv()
    obs_buf: List[np.ndarray] = []
    mid_t = torch.tensor([mode_id], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(episodes_per_epoch):
            obs = env.reset(rng)
            for _ in range(horizon):
                obs_buf.append(obs)
                x = torch.from_numpy(obs).unsqueeze(0).to(device)
                raw, _ = _forward_policy(model, x, mode_id=mid_t)
                b_logits, c_means, _ = model.decode_heads(raw)
                b_probs = torch.sigmoid(b_logits)
                act = np.zeros(ACT_DIM, dtype=np.float32)
                for ii, ai in enumerate(BINARY_ACTION_IDXS):
                    act[ai] = 1.0 if b_probs[0, ii].item() >= 0.5 else 0.0
                for ii, ai in enumerate(CONT_ACTION_IDXS):
                    act[ai] = float(c_means[0, ii].item())
                obs, _, _ = env.step(act, rng=rng)

    x_t = torch.from_numpy(np.stack(obs_buf, axis=0)).to(device)
    mid_all = torch.full((x_t.shape[0],), mode_id, dtype=torch.long, device=device)
    with torch.no_grad():
        ref_raw, _ = _forward_policy(anchor, x_t, mode_id=mid_all)
        rb, rc, _ = anchor.decode_heads(ref_raw)
        ref_tgt = torch.zeros((x_t.shape[0], ACT_DIM), dtype=torch.float32, device=device)
        ref_tgt[:, BINARY_ACTION_IDXS] = torch.sigmoid(rb)
        ref_tgt[:, CONT_ACTION_IDXS] = rc

    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        raw, _ = _forward_policy(model, x_t, mode_id=mid_all)
        loss = bc_loss_fn(model, raw, ref_tgt)
        kl = policy_kl_divergence(model, anchor, x_t, mode_id=mid_all)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return float(loss.item()), float(kl.item())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KrunkBots KRBOT1 (48-128-64-14) trainer")
    p.add_argument("--dataset", type=Path, required=True, help="Input .npz, .jsonl, or .jsonl.gz")
    p.add_argument("--reference", type=Path, default=None, help="Optional REAL human reference .npz/.jsonl for authenticity distance")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory (under /home/dev/.cache/krunkbots or Drive)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--bc-epochs", type=int, default=20)
    p.add_argument("--refine-mode", choices=["ppo", "dagger", "none"], default="ppo")
    p.add_argument("--refine-epochs", type=int, default=8)
    p.add_argument("--refine-episodes", type=int, default=6)
    p.add_argument("--refine-horizon", type=int, default=90)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--refine-lr", type=float, default=3e-4)
    p.add_argument("--arch", choices=["krbot1", "krbot2"], default="krbot1", help="Policy architecture: krbot1 (default) or krbot2")
    p.add_argument("--warm-start-krbot1", type=Path, default=None, help="Optional KRBOT1 .krbot or .json path to warm-start krbot2")
    p.add_argument("--mode-id", type=int, default=0, help="Mode ID (0..37) for krbot2 mode-conditioned training")
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--target-imperfection-low", type=float, default=0.03, help="Lower bound of target jump imperfection band")
    p.add_argument("--target-imperfection-high", type=float, default=0.10, help="Upper bound of target jump imperfection band")
    p.add_argument("--imperfection-penalty", type=float, default=0.40, help="PPO hinge penalty weight outside imperfection band")
    p.add_argument("--provenance-tag", type=str, default="", help="Explicit dataset provenance tag for metrics CSV")
    p.add_argument("--amp", action="store_true", help="Enable CUDA AMP (auto-disabled on CPU)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--resume", type=str, default="none", help="'auto', 'none', or path to .pt checkpoint")
    p.add_argument("--time-budget-sec", type=float, default=0.0, help="Graceful stop budget in seconds (0 = unlimited)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.monotonic()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cuda" if args.device == "cuda" else "cpu"))
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_latest = args.output_dir / "checkpoint_latest.pt"
    ckpt_best = args.output_dir / "checkpoint_best.pt"
    metrics_csv = args.output_dir / "metrics.csv"
    weights_json = args.output_dir / "policy_weights.json"

    if not (0 <= args.mode_id < KRBOT2_NUM_MODES):
        print(f"[error] --mode-id must be in 0..{KRBOT2_NUM_MODES - 1}, got {args.mode_id}", file=sys.stderr)
        return 1

    try:
        obs, act, ds_mode_ids, is_synthetic, is_real_human = load_dataset_with_modes(args.dataset)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    dataset_sha256 = sha256_file(args.dataset)
    if args.mode_id != 0 and int(np.all(ds_mode_ids == 0)):
        ds_mode_ids = np.full(len(obs), args.mode_id, dtype=np.int64)

    human_ref_obs: Optional[np.ndarray] = None
    reference_sha256: Optional[str] = None
    if args.reference is not None:
        if not args.reference.exists():
            raise FileNotFoundError(f"--reference file not found: {args.reference}")
        reference_sha256 = sha256_file(args.reference)
        if reference_sha256 == dataset_sha256:
            raise ValueError(
                f"Train/eval leakage detected: --dataset and --reference have identical sha256 {dataset_sha256[:16]}"
            )
        r_obs, _, r_syn, r_hum = load_dataset(args.reference)
        if r_hum and not r_syn:
            human_ref_obs = r_obs
        else:
            print("[warn] --reference is synthetic or non-human; authenticity_dist stays provisional", flush=True)

    if args.arch == "krbot2":
        model: nn.Module = KrBot2PolicyNet().to(device)
        assert model.actor_param_count() == KRBOT2_PARAM_COUNT, (
            f"Expected {KRBOT2_PARAM_COUNT} KRBOT2 actor params, got {model.actor_param_count()}"
        )
        if args.warm_start_krbot1 is not None:
            model.warm_start_from_krbot1_file(args.warm_start_krbot1)
            print(f"[warm-start] loaded KRBOT1 weights from {args.warm_start_krbot1} into KRBOT2", flush=True)
    else:
        model = KrBotPolicyNet().to(device)
        assert model.actor_param_count() == CANONICAL_PARAM_COUNT, (
            f"Expected {CANONICAL_PARAM_COUNT} actor params, got {model.actor_param_count()}"
        )
    anchor: Optional[nn.Module] = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    bc_start = 1
    refine_start = 1
    best_loss = float("inf")
    resumed_stage = "bc"

    resume_path: Optional[Path] = None
    if args.resume == "auto" and ckpt_latest.exists():
        resume_path = ckpt_latest
    elif args.resume not in ("none", "auto"):
        resume_path = Path(args.resume)

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("anchor_state") is not None:
            anchor = (KrBot2PolicyNet() if args.arch == "krbot2" else KrBotPolicyNet()).to(device)
            anchor.load_state_dict(ckpt["anchor_state"])
            anchor.eval()
            for p in anchor.parameters():
                p.requires_grad_(False)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        if ckpt.get("py_rng_state") is not None:
            random.setstate(ckpt["py_rng_state"])
        if ckpt.get("np_rng_state") is not None:
            np.random.set_state(ckpt["np_rng_state"])
        if ckpt.get("rng_state") is not None:
            torch.set_rng_state(ckpt["rng_state"].cpu())
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng_state"]])
        resumed_stage = str(ckpt.get("stage", "bc"))
        bc_start = int(ckpt.get("bc_epoch_done", 0)) + 1
        refine_start = int(ckpt.get("refine_epoch_done", 0)) + 1
        best_loss = float(ckpt.get("best_loss", float("inf")))
        print(f"[resume] loaded {resume_path} (stage={resumed_stage}, bc_done={bc_start - 1}, refine_done={refine_start - 1})", flush=True)

    # Tamper-resistant provenance: never allow a proxy or synthetic dataset to claim human provenance
    if is_synthetic:
        dataset_tier = "synthetic_smoke"
        prov_tag = "[PROV] synthetic_smoke_no_human_ref"
    elif is_real_human:
        dataset_tier = "server_auth_human"
        prov_tag = "real_human_ref" if human_ref_obs is not None else "[PROV] server_auth_human_no_holdout_ref"
    else:
        dataset_tier = "scripted_proxy_v1"
        prov_tag = "[PROV] scripted_proxy_v1_fallback"

    print(
        f"[init] arch={args.arch} mode_id={args.mode_id} device={device} amp={use_amp} records={len(obs)} "
        f"synthetic={is_synthetic} real_human={is_real_human} tier={dataset_tier} provenance={prov_tag} "
        f"actor_params={model.actor_param_count()} total_params={model.total_param_count()}",
        flush=True,
    )

    loader = DataLoader(
        TensorDataset(torch.from_numpy(obs), torch.from_numpy(act), torch.from_numpy(ds_mode_ids)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    bc_done = bc_start - 1
    refine_done = refine_start - 1
    budget_hit = False

    for epoch in range(bc_start, args.bc_epochs + 1):
        if args.time_budget_sec > 0 and (time.monotonic() - t0) >= args.time_budget_sec:
            budget_hit = True
            print(f"[budget] reached {args.time_budget_sec}s before BC epoch {epoch}", flush=True)
            break
        model.train()
        ep_losses: List[float] = []
        for bx, ba, bm in loader:
            bx = bx.to(device)
            ba = ba.to(device)
            bm = bm.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                raw, _ = _forward_policy(model, bx, mode_id=bm)
                loss = bc_loss_fn(model, raw, ba)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            ep_losses.append(float(loss.item()))

        mean_loss = float(np.mean(ep_losses))
        ev = evaluate_policy(
            model, device, human_ref_obs, provenance_tag=prov_tag,
            episodes=3, horizon=90, seed=args.seed + epoch, mode_id=args.mode_id,
        )
        wall = time.monotonic() - t0
        append_metrics_row(
            metrics_csv,
            {
                "stage": "bc",
                "epoch": epoch,
                "wall_sec": wall,
                "loss": mean_loss,
                "policy_kl": 0.0,
                "entropy": ev["entropy"],
                "mean_jump_interval": ev["mean_jump_interval"],
                "mean_speed": ev["mean_speed"],
                "jump_timing_error": ev["jump_timing_error"],
                "imperfection_rate": ev["imperfection_rate"],
                "authenticity_dist": ev["authenticity_dist"],
                "authenticity_status": ev["authenticity_status"],
            },
        )
        print(
            f"[bc] epoch={epoch:02d}/{args.bc_epochs} loss={mean_loss:.4f} speed={ev['mean_speed']:.2f} "
            f"jump_int={ev['mean_jump_interval']:.3f}s timing_err={ev['jump_timing_error']:.4f}s "
            f"imperf={ev['imperfection_rate']:.3f} auth={ev['authenticity_status']} wall={wall:.2f}s",
            flush=True,
        )
        bc_done = epoch
        save_checkpoint(ckpt_latest, model, anchor, optimizer, scaler, "bc", bc_done, refine_done, best_loss)
        if mean_loss < best_loss:
            best_loss = mean_loss
            save_checkpoint(ckpt_best, model, anchor, optimizer, scaler, "bc", bc_done, refine_done, best_loss)

    if (not budget_hit) and args.refine_mode != "none" and args.refine_epochs > 0:
        if anchor is None:
            anchor = (KrBot2PolicyNet() if args.arch == "krbot2" else KrBotPolicyNet()).to(device)
            anchor.load_state_dict(model.state_dict())
            anchor.eval()
            for p in anchor.parameters():
                p.requires_grad_(False)
        # Create a fresh optimizer when entering the refine stage from BC so stale BC
        # AdamW moments/step counters do not skew PPO/DAgger updates. When resuming inside
        # the refine stage, preserve the restored refine optimizer state.
        if resumed_stage == "bc" and refine_start == 1:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.refine_lr, weight_decay=1e-4)

        for epoch in range(refine_start, args.refine_epochs + 1):
            if args.time_budget_sec > 0 and (time.monotonic() - t0) >= args.time_budget_sec:
                budget_hit = True
                print(f"[budget] reached {args.time_budget_sec}s before {args.refine_mode} epoch {epoch}", flush=True)
                break
            if args.refine_mode == "ppo":
                rloss, rkl = run_ppo_epoch(
                    model, anchor, optimizer, device, use_amp, scaler,
                    args.refine_episodes, args.refine_horizon, args.kl_coef, args.seed + 1000 + epoch,
                    imperf_low=args.target_imperfection_low,
                    imperf_high=args.target_imperfection_high,
                    imperf_penalty=args.imperfection_penalty,
                    mode_id=args.mode_id,
                )
            else:
                rloss, rkl = run_dagger_epoch(
                    model, anchor, optimizer, device, use_amp, scaler,
                    args.refine_episodes, args.refine_horizon, args.seed + 1000 + epoch,
                    mode_id=args.mode_id,
                )
            ev = evaluate_policy(
                model, device, human_ref_obs, provenance_tag=prov_tag,
                episodes=3, horizon=90, seed=args.seed + 2000 + epoch, mode_id=args.mode_id,
            )
            wall = time.monotonic() - t0
            append_metrics_row(
                metrics_csv,
                {
                    "stage": args.refine_mode,
                    "epoch": epoch,
                    "wall_sec": wall,
                    "loss": rloss,
                    "policy_kl": rkl,
                    "entropy": ev["entropy"],
                    "mean_jump_interval": ev["mean_jump_interval"],
                    "mean_speed": ev["mean_speed"],
                    "jump_timing_error": ev["jump_timing_error"],
                    "imperfection_rate": ev["imperfection_rate"],
                    "authenticity_dist": ev["authenticity_dist"],
                    "authenticity_status": ev["authenticity_status"],
                },
            )
            print(
                f"[{args.refine_mode}] epoch={epoch:02d}/{args.refine_epochs} loss={rloss:.4f} kl={rkl:.4f} "
                f"speed={ev['mean_speed']:.2f} jump_int={ev['mean_jump_interval']:.3f}s "
                f"imperf={ev['imperfection_rate']:.3f} auth={ev['authenticity_status']} wall={wall:.2f}s",
                flush=True,
            )
            refine_done = epoch
            save_checkpoint(ckpt_latest, model, anchor, optimizer, scaler, args.refine_mode, bc_done, refine_done, best_loss)

    fixture_only = bool(is_synthetic or (bc_done == 0 and refine_done == 0))
    krbot_path = args.output_dir / "policy_weights.krbot"
    if args.arch == "krbot2":
        nbytes = export_krbot2_json(model, weights_json, fixture_only_not_trained=fixture_only, dataset_tier=dataset_tier, authenticity_status=prov_tag)
        krbot_bytes = export_krbot2_binary(model, krbot_path)
        schema_name = WEIGHTS_SCHEMA_V2
        bin_tag = "KRBOT2_binary"
    else:
        nbytes = export_krbot1_json(model, weights_json, fixture_only_not_trained=fixture_only, dataset_tier=dataset_tier, authenticity_status=prov_tag)
        krbot_bytes = export_krbot1_binary(model, krbot_path)
        schema_name = WEIGHTS_SCHEMA_V1
        bin_tag = "KRBOT1_binary"
    print(
        f"[export] wrote {weights_json} ({nbytes} bytes, schema={schema_name}, tier={dataset_tier}, "
        f"actor_params={model.actor_param_count()}, fixture_only_not_trained={fixture_only})",
        flush=True,
    )
    # Write companion cryptographic provenance sidecar for .krbot binary (RT-10)
    krbot_sha = hashlib.sha256(krbot_path.read_bytes()).hexdigest()
    meta_sidecar = args.output_dir / "policy_weights.krbot.meta.json"
    meta_sidecar.write_text(
        json.dumps(
            {
                "krbot_file": krbot_path.name,
                "krbot_bytes": krbot_bytes,
                "krbot_sha256": krbot_sha,
                "schema": schema_name,
                "format": bin_tag,
                "arch": args.arch,
                "mode_id": int(args.mode_id),
                "seed": int(args.seed),
                "param_count": int(model.actor_param_count()),
                "dataset_sha256": dataset_sha256,
                "reference_sha256": reference_sha256,
                "fixture_only_not_trained": fixture_only,
                "dataset_tier": dataset_tier,
                "authenticity_status": prov_tag,
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[export] wrote {krbot_path} ({krbot_bytes} bytes, format={bin_tag}, sha256={krbot_sha[:16]}...) "
        f"+ sidecar {meta_sidecar.name}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
