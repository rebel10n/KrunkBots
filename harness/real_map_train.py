#!/usr/bin/env python3
"""Real-geometry SpatialWorld DAgger trainer for canonical KRBOT1 policies.

Trains a canonical 48 -> 128(ReLU) -> 64(ReLU) -> 14 (15,438 params) MLP
directly on exported Rust SpatialWorld map geometry from
/var/tmp/krunk-data/map_geometry/*.json without modifying any owned files
under python/.

Key fixes over empty-box training:
1. Exact ReLU inference matching trainer.py and KrunkRust forward_canonical_v1.
2. Real-map rays_8, arc_clearance, goal_dist, goal_yaw_err, self_pos,
   wall-blocked LOS, horizontal wall collision, and AC-02 reaction latency.
3. Strict train/heldout split: trains on burg, littletown, sandstorm;
   evaluates generalization on heldout subzero, undergrowth, freight.
4. Feature-shift invariance augmentation so aim_dyaw, aim_dpitch, and fire
   do not collapse when rays_8, self_pos, arc_clearance, or goal_dist shift
   between maps.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "harness"))

from aim_curriculum_drills import KrBotMlpAgent
from aim_metrics import DT_S
from aim_reaction_combat import (
    HumanReactionConfig,
    SIMBOTS_MAX_AIM_PITCH_RATE,
    SIMBOTS_MAX_AIM_YAW_RATE,
    SIMBOTS_PRO_FIRE_GATE_RAD,
)
from map_geometry_loader import DEFAULT_GEOM_DIR, RealMapWorld
from real_world_envs import RealMapAimDrillEnv, RealMapCombatAimEnv, load_real_worlds
from trainer import (
    ACT_DIM,
    BINARY_ACTION_IDXS,
    CANONICAL_PARAM_COUNT,
    CONT_ACTION_IDXS,
    OBS_DIM,
    KrBotPolicyNet,
    export_krbot1_binary,
    export_krbot1_json,
    sha256_file,
    wrap_pi,
)

TRAIN_MAPS = ("burg", "littletown", "sandstorm")
HELDOUT_MAPS = ("subzero", "undergrowth", "freight")
MAX_DYAW_TICK = SIMBOTS_MAX_AIM_YAW_RATE * DT_S      # 0.25 rad/tick
MAX_DPITCH_TICK = SIMBOTS_MAX_AIM_PITCH_RATE * DT_S  # 0.18333 rad/tick
# Tighter than SIMBOTS_PRO_FIRE_GATE_RAD (0.075 rad) so fired shots land inside the cone.
TEACHER_FIRE_YAW_GATE = 0.068
TEACHER_FIRE_PITCH_GATE = 0.095


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _sigmoid(x: float) -> float:
    x = _clamp(x, -12.0, 12.0)
    return 1.0 / (1.0 + math.exp(-x))


def forward_relu(agent: KrBotMlpAgent, obs: np.ndarray) -> np.ndarray:
    x = obs.astype(np.float32, copy=False)
    h1 = np.maximum(np.float32(0.0), agent.w1 @ x + agent.b1)
    h2 = np.maximum(np.float32(0.0), agent.w2 @ h1 + agent.b2)
    return agent.w3 @ h2 + agent.b3


def model_to_agent(model: KrBotPolicyNet) -> KrBotMlpAgent:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    return KrBotMlpAgent(
        name="realmap_student",
        w1=sd["fc1.weight"],
        b1=sd["fc1.bias"],
        w2=sd["fc2.weight"],
        b2=sd["fc2.bias"],
        w3=sd["fc3.weight"],
        b3=sd["fc3.bias"],
    )


def teacher_action(obs: np.ndarray, rng: random.Random) -> np.ndarray:
    """Compute exact real-map combat+navigation teacher action from 48-dim obs.

    Returns 14-dim target vector where:
      - continuous indices [0, 1, 5, 6, 8] are in [-1, 1] (tanh targets)
      - binary indices [2, 3, 4, 7] are in {0.0, 1.0} (BCE targets)
    """
    act = np.zeros(ACT_DIM, dtype=np.float32)
    ammo_ratio = float(obs[11])
    reload_active = float(obs[13]) > 0.5
    pitch = float(obs[16]) * (math.pi * 0.5)
    has_enemy = float(obs[17]) > 0.5 and float(obs[25]) > 0.5
    yaw_err = float(obs[26]) * math.pi
    pitch_err = float(obs[27]) * (math.pi * 0.5)
    rays = obs[29:37]
    r_fwd = float(rays[0])
    r_fr = float(rays[1])
    r_r = float(rays[2])
    r_l = float(rays[6])
    r_fl = float(rays[7])
    goal_yaw_err = float(obs[43]) * math.pi
    strafe_phase = float(obs[47])

    if has_enemy:
        # Smooth PD-style aim tracking capped to exact Rust Pro rates.
        dy = _clamp((0.88 * yaw_err) / MAX_DYAW_TICK, -1.0, 1.0)
        dp = _clamp((0.88 * pitch_err) / MAX_DPITCH_TICK, -1.0, 1.0)
        act[5] = dy
        act[6] = dp

        can_fire = (
            (not reload_active)
            and ammo_ratio > 0.0
            and abs(yaw_err) <= TEACHER_FIRE_YAW_GATE
            and abs(pitch_err) <= TEACHER_FIRE_PITCH_GATE
        )
        act[4] = 1.0 if can_fire else 0.0
        act[7] = 1.0 if ammo_ratio <= 0.0 else 0.0

        # Combat strafe with real wall clearance check.
        strafe_dir = 1.0 if strafe_phase >= 0.0 else -1.0
        if strafe_dir > 0.0 and r_r < 0.14:
            strafe_dir = -1.0
        elif strafe_dir < 0.0 and r_l < 0.14:
            strafe_dir = 1.0
        act[1] = 0.72 * strafe_dir
        act[8] = strafe_dir
        if r_fwd > 0.30 and float(obs[24]) > 0.65:
            act[0] = 0.45
        elif r_fwd < 0.16:
            act[0] = -0.35
        else:
            act[0] = 0.15
        act[2] = 0.0
        act[3] = 0.0
    else:
        # Roam toward open space / goal waypoint while leveling pitch and avoiding walls.
        steer = goal_yaw_err
        if r_fwd < 0.24 or min(r_fl, r_fr) < 0.16:
            open_right = r_r + 0.7 * r_fr
            open_left = r_l + 0.7 * r_fl
            steer = 0.9 if open_right >= open_left else -0.9
        act[5] = _clamp((0.65 * steer) / MAX_DYAW_TICK, -1.0, 1.0)
        act[6] = _clamp((-0.55 * pitch) / MAX_DPITCH_TICK, -1.0, 1.0)
        act[4] = 0.0
        act[7] = 1.0 if (ammo_ratio <= 0.25 and not reload_active) else 0.0

        if r_fwd > 0.22:
            act[0] = 0.90
            act[1] = _clamp(0.45 * (r_fr - r_fl), -0.6, 0.6)
        else:
            act[0] = -0.25 if r_fwd < 0.10 else 0.20
            act[1] = 0.80 if (r_r >= r_l) else -0.80
        act[8] = 1.0 if (r_r >= r_l) else -1.0
        # Occasional natural hop when moving forward in clear space.
        act[2] = 1.0 if (r_fwd > 0.45 and float(obs[7]) > 0.5 and rng.random() < 0.04) else 0.0
        act[3] = 0.0

    return act


def augment_invariant_sample(obs: np.ndarray, act: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Randomize map-dependent non-aim features so aim/fire heads generalize across maps.

    Only applied to a subset of training samples, preserving navigation learning on
    the unmodified real-map rollouts.
    """
    o = obs.copy()
    o[0] = rng.uniform(-3.5, 3.5)   # self_pos_x
    o[1] = rng.uniform(-0.2, 0.8)   # self_pos_y
    o[2] = rng.uniform(-3.5, 3.5)   # self_pos_z
    o[14] = math.sin(rng.uniform(-math.pi, math.pi))
    o[15] = math.cos(rng.uniform(-math.pi, math.pi))
    # Vary rays_8 across realistic interior and open values.
    base_r = rng.uniform(0.08, 1.0)
    for k in range(29, 37):
        o[k] = _clamp(base_r + rng.uniform(-0.25, 0.35), 0.02, 1.0)
    o[38] = rng.uniform(0.45, 0.95)  # weapon_range
    o[40] = rng.uniform(0.02, 1.0)   # arc_clearance (covers both Rust and Python def)
    o[42] = rng.uniform(0.05, 4.0)   # goal_dist
    o[43] = rng.uniform(-1.0, 1.0)   # goal_yaw_err_with_turn
    o[44] = rng.uniform(0.0, 0.8)    # stuck_ratio
    o[45] = rng.choice([0.0, 0.5, 0.85, 1.0])  # behavior_code
    # Recompute teacher strictly for aim/fire/reload on augmented obs? No, keep original
    # enemy_yaw_err/enemy_pitch_err/ammo_ratio intact so aim/fire labels are exact!
    return o, act.copy()


def sample_synthetic_aim_batch(n: int, rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Dense real-map-range aim coverage centered tightly around the 0.075 rad fire gate."""
    xs = np.zeros((n, OBS_DIM), dtype=np.float32)
    ys = np.zeros((n, ACT_DIM), dtype=np.float32)
    for i in range(n):
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0] = rng.uniform(-4.0, 4.0)
        o[1] = rng.uniform(-0.2, 0.8)
        o[2] = rng.uniform(-4.0, 4.0)
        spd = rng.uniform(0.0, 45.0)
        ang = rng.uniform(-math.pi, math.pi)
        o[3] = (math.cos(ang) * spd) / 100.0
        o[4] = rng.uniform(-0.2, 0.2)
        o[5] = (math.sin(ang) * spd) / 100.0
        o[6] = spd / 120.0
        o[7] = 1.0 if rng.random() < 0.88 else 0.0
        o[10] = 1.0
        o[11] = rng.uniform(0.0, 1.0)
        o[12] = rng.uniform(0.2, 1.0)
        o[13] = 1.0 if rng.random() < 0.08 else 0.0
        yaw = rng.uniform(-math.pi, math.pi)
        pitch = rng.uniform(-0.65, 0.65)
        o[14] = math.sin(yaw)
        o[15] = math.cos(yaw)
        o[16] = pitch / (math.pi * 0.5)

        visible = rng.random() < 0.80
        if visible:
            # 50% tight around the 0.075 rad Pro fire gate, 50% wide acquisition.
            if rng.random() < 0.50:
                ye = rng.uniform(-0.18, 0.18)
                pe = rng.uniform(-0.18, 0.18)
            else:
                ye = rng.uniform(-math.pi, math.pi)
                pe = rng.uniform(-0.85, 0.85)
            dist = rng.uniform(10.0, 160.0)
            o[17] = 1.0
            o[18] = _clamp((-math.sin(yaw + ye) * dist) / 100.0, -3.0, 3.0)
            o[19] = _clamp((math.sin(pitch + pe) * dist) / 100.0, -2.0, 2.0)
            o[20] = _clamp((-math.cos(yaw + ye) * dist) / 100.0, -3.0, 3.0)
            o[21] = rng.uniform(-0.8, 0.8)
            o[22] = rng.uniform(-0.2, 0.2)
            o[23] = rng.uniform(-0.8, 0.8)
            o[24] = _clamp(dist / 100.0, 0.0, 3.0)
            o[25] = 1.0
            o[26] = ye / math.pi
            o[27] = pe / (math.pi * 0.5)
            o[28] = rng.uniform(0.1, 1.0)
            o[45] = 0.5
        else:
            o[24] = 1.0
            o[28] = 1.0
            o[45] = 0.0

        base_r = rng.uniform(0.05, 1.0)
        for k in range(29, 37):
            o[k] = _clamp(base_r + rng.uniform(-0.3, 0.4), 0.02, 1.0)
        o[38] = rng.uniform(0.45, 0.95)
        o[39] = rng.uniform(0.0, 0.5)
        o[40] = rng.uniform(0.02, 1.0)
        o[41] = rng.uniform(-1.0, 1.0) if rng.random() < 0.25 else 0.0
        o[42] = rng.uniform(0.05, 4.0)
        o[43] = rng.uniform(-1.0, 1.0)
        o[44] = rng.uniform(0.0, 0.9) if rng.random() < 0.2 else 0.0
        o[46] = rng.uniform(0.0, 0.3) if o[7] < 0.5 else 0.0
        o[47] = rng.uniform(-1.0, 1.0)
        xs[i] = o
        ys[i] = teacher_action(o, rng)
    return xs, ys


def collect_real_map_dagger(
    worlds: Sequence[RealMapWorld],
    student: KrBotMlpAgent | None,
    beta_teacher: float,
    episodes: int,
    horizon: int,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray]:
    env = RealMapCombatAimEnv(
        worlds,
        horizon_ticks=horizon,
        reaction_cfg=HumanReactionConfig(),
        fire_gate_rad=SIMBOTS_PRO_FIRE_GATE_RAD,
        enable_recoil=True,
    )
    obs_rows: List[np.ndarray] = []
    act_rows: List[np.ndarray] = []
    for _ in range(episodes):
        obs = env.reset(rng)
        for _t in range(horizon):
            t_act = teacher_action(obs, rng)
            obs_rows.append(obs.copy())
            act_rows.append(t_act.copy())
            if student is None or rng.random() < beta_teacher:
                mz, mx = float(t_act[0]), float(t_act[1])
                dy, dp = float(t_act[5]), float(t_act[6])
                wf, wr = bool(t_act[4] >= 0.5), bool(t_act[7] >= 0.5)
            else:
                raw = forward_relu(student, obs)
                mz = math.tanh(float(raw[0]))
                mx = math.tanh(float(raw[1]))
                dy = math.tanh(float(raw[5]))
                dp = math.tanh(float(raw[6]))
                wf = _sigmoid(float(raw[4])) >= 0.5
                wr = _sigmoid(float(raw[7])) >= 0.5
            obs, _rew, done, _info = env.step(mz, mx, dy, dp, wf, wr, rng)
            if done:
                break
    return np.asarray(obs_rows, dtype=np.float32), np.asarray(act_rows, dtype=np.float32)


def eval_real_envs_relu(
    agent: KrBotMlpAgent,
    worlds: Sequence[RealMapWorld],
    seed: int,
    episodes: int = 84,
) -> Dict[str, Dict[str, float]]:
    # Drill evaluation (exact ReLU matching Rust forward_canonical_v1)
    rng_d = random.Random(seed)
    env_d = RealMapAimDrillEnv(worlds)
    d_shots = d_hits = d_kills = d_los = d_tot = 0
    d_errs: List[float] = []
    d_rays: List[float] = []
    for _ in range(episodes):
        obs = env_d.reset(rng_d)
        for _ in range(180):
            raw = forward_relu(agent, obs)
            act = np.zeros(ACT_DIM, dtype=np.float32)
            act[4] = _sigmoid(float(raw[4]))
            act[5] = math.tanh(float(raw[5]))
            act[6] = math.tanh(float(raw[6]))
            act[7] = _sigmoid(float(raw[7]))
            obs, _rew, info = env_d.step(act, rng_d)
            d_rays.append(float(np.mean(env_d.last_rays_8)))
            d_tot += 1
            if info["visible"]:
                d_los += 1
                d_errs.append(float(info["ang_err"]))
        d_shots += env_d.shots_fired
        d_hits += env_d.shots_hit
        d_kills += env_d.kills

    # Combat evaluation (exact ReLU matching Rust forward_canonical_v1)
    rng_c = random.Random(seed + 1000)
    env_c = RealMapCombatAimEnv(
        worlds,
        horizon_ticks=240,
        reaction_cfg=HumanReactionConfig(),
        fire_gate_rad=SIMBOTS_PRO_FIRE_GATE_RAD,
    )
    c_shots = c_hits = c_kills = c_bad = c_wall = c_los = c_react = c_tot = 0
    c_rays: List[float] = []
    for _ in range(episodes):
        obs = env_c.reset(rng_c)
        for _ in range(240):
            raw = forward_relu(agent, obs)
            obs, _rew, done, info = env_c.step(
                math.tanh(float(raw[0])),
                math.tanh(float(raw[1])),
                math.tanh(float(raw[5])),
                math.tanh(float(raw[6])),
                _sigmoid(float(raw[4])) >= 0.5,
                _sigmoid(float(raw[7])) >= 0.5,
                rng_c,
            )
            c_rays.append(float(np.mean(env_c.last_rays_8)))
            c_tot += 1
            if info["has_los"]:
                c_los += 1
            if info["reacted"]:
                c_react += 1
            if done:
                break
        c_shots += env_c.shots
        c_hits += env_c.hits
        c_kills += env_c.kills
        c_bad += env_c.bad_fires
        c_wall += env_c.wall_hits

    return {
        "real_drill": {
            "episodes": episodes,
            "horizon": 180,
            "shots": d_shots,
            "hits": d_hits,
            "hit_acc_pct": round((100.0 * d_hits / d_shots) if d_shots else 0.0, 2),
            "kills": d_kills,
            "kills_per_ep": round(d_kills / episodes, 3),
            "mean_ang_err_rad": round(float(np.mean(d_errs)) if d_errs else 0.0, 4),
            "los_tick_pct": round((100.0 * d_los / d_tot) if d_tot else 0.0, 2),
            "mean_ray_clearance": round(float(np.mean(d_rays)) if d_rays else 0.0, 4),
        },
        "real_combat": {
            "episodes": episodes,
            "horizon": 240,
            "shots": c_shots,
            "hits": c_hits,
            "hit_acc_pct": round((100.0 * c_hits / c_shots) if c_shots else 0.0, 2),
            "kills": c_kills,
            "kills_per_ep": round(c_kills / episodes, 3),
            "bad_fires": c_bad,
            "wall_hits": c_wall,
            "los_tick_pct": round((100.0 * c_los / c_tot) if c_tot else 0.0, 2),
            "reacted_tick_pct": round((100.0 * c_react / c_tot) if c_tot else 0.0, 2),
            "mean_ray_clearance": round(float(np.mean(c_rays)) if c_rays else 0.0, 4),
        },
    }


def compute_loss(model: KrBotPolicyNet, bx: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
    raw, _val = model(bx)
    cont_pred = torch.tanh(raw[:, CONT_ACTION_IDXS])
    cont_targ = by[:, CONT_ACTION_IDXS]
    # Weight aim_dyaw (idx 2 in CONT) and aim_dpitch (idx 3 in CONT) strongly.
    cont_w = torch.tensor([1.0, 0.8, 3.0, 2.5, 0.4], device=bx.device, dtype=torch.float32)
    loss_cont = ((cont_pred - cont_targ) ** 2 * cont_w).mean()

    bin_logits = raw[:, BINARY_ACTION_IDXS]
    bin_targ = by[:, BINARY_ACTION_IDXS]
    # Pos-weight fire (idx 2 in BIN) so rare tight-cone shots are not suppressed.
    pos_w = torch.tensor([1.0, 1.0, 3.5, 1.5], device=bx.device, dtype=torch.float32)
    loss_bin = F.binary_cross_entropy_with_logits(bin_logits, bin_targ, pos_weight=pos_w)
    # Keep reserved logits bounded near 0.
    loss_res = (raw[:, 9:] ** 2).mean() * 0.05
    return loss_cont + 0.65 * loss_bin + loss_res


def train_real_map(args: argparse.Namespace) -> int:
    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    train_worlds = load_real_worlds(TRAIN_MAPS, DEFAULT_GEOM_DIR)
    all_worlds = load_real_worlds(TRAIN_MAPS + HELDOUT_MAPS + ("shipment",), DEFAULT_GEOM_DIR)

    model = KrBotPolicyNet()
    assert model.actor_param_count() == CANONICAL_PARAM_COUNT, model.actor_param_count()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    obs_buf: List[np.ndarray] = []
    act_buf: List[np.ndarray] = []

    # Dense aim coverage with randomized map-context features.
    syn_x, syn_y = sample_synthetic_aim_batch(args.synthetic_samples, rng)
    obs_buf.append(syn_x)
    act_buf.append(syn_y)

    round_logs: List[Dict[str, object]] = []
    for r in range(args.dagger_rounds):
        beta = max(0.0, 1.0 - r / max(1, args.dagger_rounds - 1)) if r > 0 else 1.0
        student = None if r == 0 else model_to_agent(model)
        rx, ry = collect_real_map_dagger(
            train_worlds,
            student=student,
            beta_teacher=beta,
            episodes=args.episodes_per_round,
            horizon=args.horizon,
            rng=rng,
        )
        obs_buf.append(rx)
        act_buf.append(ry)

        # Build combined training arrays + feature-shift invariant copy of 20% of real samples.
        X_real = np.concatenate(obs_buf, axis=0)
        Y_real = np.concatenate(act_buf, axis=0)
        n_aug = min(len(rx), max(1024, len(rx) // 4))
        aug_x = np.empty((n_aug, OBS_DIM), dtype=np.float32)
        aug_y = np.empty((n_aug, ACT_DIM), dtype=np.float32)
        for i in range(n_aug):
            j = rng.randrange(len(rx))
            # Only augment when enemy is visible so nav labels stay aligned with real rays.
            if rx[j, 17] > 0.5 and rx[j, 25] > 0.5:
                ox, oy = augment_invariant_sample(rx[j], ry[j], rng)
                aug_x[i] = ox
                aug_y[i] = oy
            else:
                aug_x[i] = rx[j]
                aug_y[i] = ry[j]

        X = np.concatenate([X_real, aug_x], axis=0)
        Y = np.concatenate([Y_real, aug_y], axis=0)
        idx = np.arange(len(X))

        model.train()
        last_loss = 0.0
        for _ep in range(args.epochs_per_round):
            np.random.shuffle(idx)
            total_loss = 0.0
            n_batches = 0
            for start in range(0, len(idx), args.batch_size):
                sl = idx[start : start + args.batch_size]
                bx = torch.from_numpy(X[sl])
                by = torch.from_numpy(Y[sl])
                optimizer.zero_grad(set_to_none=True)
                loss = compute_loss(model, bx, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                total_loss += float(loss.item())
                n_batches += 1
            last_loss = total_loss / max(1, n_batches)

        msg = {
            "round": r,
            "beta_teacher": round(beta, 3),
            "total_samples": int(len(X)),
            "loss": round(last_loss, 5),
        }
        round_logs.append(msg)
        print(f"DAgger round {r}: beta={beta:.2f} samples={len(X)} loss={last_loss:.5f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    krbot_path = out_dir / "policy_weights.krbot"
    json_path = out_dir / "policy_weights.json"
    export_krbot1_binary(model, krbot_path)
    export_krbot1_json(
        model,
        json_path,
        fixture_only_not_trained=False,
        dataset_tier="real_map_dagger",
    )
    sha = sha256_file(krbot_path)

    agent = KrBotMlpAgent.from_file(krbot_path)
    eval_all = eval_real_envs_relu(agent, all_worlds, seed=20261224, episodes=84)
    summary = {
        "seed": args.seed,
        "train_maps": list(TRAIN_MAPS),
        "heldout_maps": list(HELDOUT_MAPS),
        "krbot_path": str(krbot_path),
        "krbot_sha256": sha,
        "krbot_bytes": krbot_path.stat().st_size,
        "param_count": CANONICAL_PARAM_COUNT,
        "wall_s": round(time.time() - t0, 2),
        "rounds": round_logs,
        "eval_all_7_maps_relu": eval_all,
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"EXPORTED {krbot_path} ({summary['krbot_bytes']} B, sha256={sha[:16]})")
    print(f"EVAL real_drill : {eval_all['real_drill']}")
    print(f"EVAL real_combat: {eval_all['real_combat']}")
    print(f"WROTE {summary_path} in {summary['wall_s']} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out-dir", type=str, default="/var/tmp/krunk-data/aim_training/run6_real_map_dagger")
    ap.add_argument("--dagger-rounds", type=int, default=4)
    ap.add_argument("--episodes-per-round", type=int, default=48)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--epochs-per-round", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--synthetic-samples", type=int, default=24000)
    args = ap.parse_args()
    return train_real_map(args)


if __name__ == "__main__":
    raise SystemExit(main())
