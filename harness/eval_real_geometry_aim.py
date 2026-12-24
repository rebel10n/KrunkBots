#!/usr/bin/env python3
"""Evaluate KRBOT1 policies in real-geometry SpatialWorld AimDrill and CombatAim envs."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "python"))

from aim_curriculum_drills import KrBotMlpAgent
from aim_reaction_combat import HumanReactionConfig, SIMBOTS_PRO_FIRE_GATE_RAD
from map_geometry_loader import DEFAULT_GEOM_DIR, OFFICIAL_MAP_SLUGS
from real_world_envs import RealMapAimDrillEnv, RealMapCombatAimEnv, load_real_worlds

OUT_JSON = Path("/var/tmp/krunk-data/map_geometry/real_geom_aim_eval.json")


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _forward_raw(agent: KrBotMlpAgent, obs: np.ndarray) -> np.ndarray:
    x = obs.astype(np.float32)
    h1 = np.tanh(agent.w1 @ x + agent.b1)
    h2 = np.tanh(agent.w2 @ h1 + agent.b2)
    return agent.w3 @ h2 + agent.b3


def eval_real_drill(
    agent: KrBotMlpAgent,
    worlds: List,
    seed: int,
    episodes: int,
    horizon: int,
) -> Dict[str, float]:
    rng = random.Random(seed)
    env = RealMapAimDrillEnv(worlds)
    shots = 0
    hits = 0
    kills = 0
    ang_errs: List[float] = []
    los_ticks = 0
    total_ticks = 0
    ray_means: List[float] = []

    for _ in range(episodes):
        obs = env.reset(rng)
        for _t in range(horizon):
            raw = _forward_raw(agent, obs)
            act = np.zeros(14, dtype=np.float32)
            act[4] = _sigmoid(float(raw[4]))
            act[5] = math.tanh(float(raw[5]))
            act[6] = math.tanh(float(raw[6]))
            act[7] = _sigmoid(float(raw[7]))
            obs, _rew, info = env.step(act, rng)
            ray_means.append(float(np.mean(env.last_rays_8)))
            total_ticks += 1
            if info["visible"]:
                los_ticks += 1
                ang_errs.append(float(info["ang_err"]))
        shots += env.shots_fired
        hits += env.shots_hit
        kills += env.kills

    return {
        "episodes": episodes,
        "horizon": horizon,
        "shots": shots,
        "hits": hits,
        "hit_acc_pct": round((100.0 * hits / shots) if shots else 0.0, 2),
        "kills": kills,
        "kills_per_ep": round(kills / episodes, 3),
        "mean_ang_err_rad": round(float(np.mean(ang_errs)) if ang_errs else 0.0, 4),
        "los_tick_pct": round((100.0 * los_ticks / total_ticks) if total_ticks else 0.0, 2),
        "mean_ray_clearance": round(float(np.mean(ray_means)) if ray_means else 0.0, 4),
    }


def eval_real_combat(
    agent: KrBotMlpAgent,
    worlds: List,
    seed: int,
    episodes: int,
    horizon: int,
) -> Dict[str, float]:
    rng = random.Random(seed)
    env = RealMapCombatAimEnv(
        worlds,
        horizon_ticks=horizon,
        reaction_cfg=HumanReactionConfig(),
        fire_gate_rad=SIMBOTS_PRO_FIRE_GATE_RAD,
    )
    shots = 0
    hits = 0
    kills = 0
    bad_fires = 0
    wall_hits = 0
    los_ticks = 0
    reacted_ticks = 0
    total_ticks = 0
    ray_means: List[float] = []

    for _ in range(episodes):
        obs = env.reset(rng)
        for _t in range(horizon):
            raw = _forward_raw(agent, obs)
            move_z = math.tanh(float(raw[0]))
            move_x = math.tanh(float(raw[1]))
            dyaw = math.tanh(float(raw[5]))
            dpitch = math.tanh(float(raw[6]))
            want_fire = _sigmoid(float(raw[4])) >= 0.5
            want_reload = _sigmoid(float(raw[7])) >= 0.5
            obs, _rew, done, info = env.step(
                move_z, move_x, dyaw, dpitch, want_fire, want_reload, rng
            )
            ray_means.append(float(np.mean(env.last_rays_8)))
            total_ticks += 1
            if info["has_los"]:
                los_ticks += 1
            if info["reacted"]:
                reacted_ticks += 1
            if done:
                break
        shots += env.shots
        hits += env.hits
        kills += env.kills
        bad_fires += env.bad_fires
        wall_hits += env.wall_hits

    return {
        "episodes": episodes,
        "horizon": horizon,
        "shots": shots,
        "hits": hits,
        "hit_acc_pct": round((100.0 * hits / shots) if shots else 0.0, 2),
        "kills": kills,
        "kills_per_ep": round(kills / episodes, 3),
        "bad_fires": bad_fires,
        "wall_hits": wall_hits,
        "los_tick_pct": round((100.0 * los_ticks / total_ticks) if total_ticks else 0.0, 2),
        "reacted_tick_pct": round((100.0 * reacted_ticks / total_ticks) if total_ticks else 0.0, 2),
        "mean_ray_clearance": round(float(np.mean(ray_means)) if ray_means else 0.0, 4),
    }


def main() -> int:
    seed = 20261224
    worlds = load_real_worlds(OFFICIAL_MAP_SLUGS, DEFAULT_GEOM_DIR)
    policies = {
        "run3_fixed_kl": Path("/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot"),
        "run5_ac02_combat": Path("/var/tmp/krunk-data/aim_training/run5_ac02_combat/policy_weights.krbot"),
    }
    results = {"seed": seed, "maps": list(OFFICIAL_MAP_SLUGS), "policies": {}}
    for name, path in policies.items():
        agent = KrBotMlpAgent.from_file(path)
        drill = eval_real_drill(agent, worlds, seed=seed, episodes=84, horizon=180)
        combat = eval_real_combat(agent, worlds, seed=seed + 1000, episodes=84, horizon=240)
        results["policies"][name] = {"path": str(path), "real_drill": drill, "real_combat": combat}
        print(f"POLICY {name}:")
        print(f"  real_drill : {drill}")
        print(f"  real_combat: {combat}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
