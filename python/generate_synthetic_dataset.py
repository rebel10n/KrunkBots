#!/usr/bin/env python3
"""Generate a clearly labelled SYNTHETIC v2 trajectory shard for local pipeline smoke tests.

NOT human telemetry. Every row has `synthetic: true`, `is_human: false`,
and `source: "headless_sim"`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

from trainer import ACT_DIM, BhopSimEnv, wrap_pi


def synthetic_policy_action(env: BhopSimEnv, rng: random.Random) -> np.ndarray:
    dx = env.goal[0] - env.pos[0]
    dz = env.goal[2] - env.pos[2]
    target_yaw = math.atan2(-dx, -dz)
    yaw_err = wrap_pi(target_yaw - env.yaw)
    strafe = 1.0 if ((env.tick // 16) % 2 == 0) else -1.0

    act = np.zeros(ACT_DIM, dtype=np.float32)
    if env.on_ground:
        act[0] = 1.0
        act[1] = 0.0
        act[2] = 1.0 if env.ground_time >= rng.uniform(0.0, 0.06) else 0.0
        act[3] = 1.0 if (math.hypot(env.vel[0], env.vel[2]) > 55.0 and env.ground_time < 0.08) else 0.0
        act[5] = max(-1.0, min(1.0, (0.20 * yaw_err + rng.gauss(0.0, 0.015)) / 0.35))
    else:
        act[0] = 1.0
        act[1] = strafe
        act[2] = 0.0
        act[3] = 1.0 if env.vel[1] < -10.0 else 0.0
        act[5] = max(-1.0, min(1.0, (0.10 * yaw_err + 0.04 * strafe + rng.gauss(0.0, 0.01)) / 0.35))
    act[6] = max(-1.0, min(1.0, (-0.12 * env.pitch + rng.gauss(0.0, 0.005)) / 0.15))
    act[8] = act[1]
    return act


def pack_input_mask(act: np.ndarray) -> int:
    mask = 0
    if act[0] > 0.33:
        mask |= 0x0001
    elif act[0] < -0.33:
        mask |= 0x0002
    if act[1] < -0.33:
        mask |= 0x0004
    elif act[1] > 0.33:
        mask |= 0x0008
    if act[2] >= 0.5:
        mask |= 0x0010
    if act[3] >= 0.5:
        mask |= 0x0020
    if act[4] >= 0.5:
        mask |= 0x0040
    if act[7] >= 0.5:
        mask |= 0x0100
    return mask


def generate_v2_shard(out_path: Path, episodes: int, ticks_per_ep: int, seed: int) -> int:
    rng = random.Random(seed)
    env = BhopSimEnv()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.suffix == ".gz" else open
    base_ms = 1798090000000
    count = 0
    with opener(out_path, "wt", encoding="utf-8") as fh:
        for ep in range(episodes):
            env.reset(rng)
            match_id = f"synthetic_smoke_{seed}_m{ep:04d}"
            for t in range(ticks_per_ep):
                act = synthetic_policy_action(env, rng)
                mask = pack_input_mask(act)
                was_og = env.on_ground
                pre_spd = math.hypot(env.vel[0], env.vel[2])
                dwell_ms = env.time_since_land * 1000.0
                _, _, info = env.step(act)
                post_spd = info["speed"]
                jump_ev = None
                if info["jumped"] > 0.5 and was_og:
                    jump_ev = {
                        "tick": t,
                        "t_ms": base_ms + t * 33,
                        "input_seq": t + 1,
                        "kind": "ground",
                        "takeoff_y": 0.0,
                        "vel_y_post": env.jump_vel,
                        "horiz_speed_pre": round(pre_spd, 3),
                        "horiz_speed_post": round(post_spd, 3),
                        "crouch_val": 1.0 if env.crouching else 0.0,
                        "ground_dwell_ms": round(dwell_ms, 2),
                        "slide_boost_recent": env.slide_timer > 0.0,
                    }
                rec: Dict[str, Any] = {
                    "schema_version": 2,
                    "synthetic": True,
                    "tick": t,
                    "t_ms": base_ms + t * 33,
                    "tick_rate_hz": 30,
                    "send_rate_hz": 20,
                    "client_dt_ms": 33.3333,
                    "match_id": match_id,
                    "room_id": "SYN:00001",
                    "round_id": "round-1",
                    "map_index": 0,
                    "map_name": "Burg",
                    "player_id": 1,
                    "player_sid": 1,
                    "session_id": f"syn-sess-{ep}",
                    "is_human": False,
                    "source": "headless_sim",
                    "pos": [round(float(v), 5) for v in env.pos.tolist()],
                    "vel": [round(float(v), 5) for v in env.vel.tolist()],
                    "yaw": round(float(env.yaw), 6),
                    "pitch": round(float(env.pitch), 6),
                    "input_seq": t + 1,
                    "move_dir": 0 if (mask & 0x0001) else -1,
                    "input_mask": mask,
                    "cmd": [t + 1, 33, int(env.pitch * 1000), int(env.yaw * 1000), 0, 0, 0, int(act[2] >= 0.5), 0, int(act[3] >= 0.5), 0, 0, 0, 0, 0],
                    "on_ground": bool(env.on_ground),
                    "did_jump": bool(act[2] >= 0.5),
                    "crouch_val": 1.0 if env.crouching else 0.0,
                    "slide_timer": round(float(env.slide_timer), 5),
                    "can_slide": bool(env.can_slide),
                    "aim_val": 1.0,
                    "weapon": 0,
                    "class_index": 0,
                    "hp": 100,
                    "air_time": round(float(env.air_time), 5),
                    "god_mode": False,
                    "noclip": False,
                    "jump_event": jump_ev,
                    "damage_events": [],
                    "events": [],
                }
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                count += 1
    return count


def main() -> int:
    p = argparse.ArgumentParser(description="Generate synthetic v2 KrunkBots JSONL shard for smoke tests")
    p.add_argument("--out", type=Path, default=Path("/home/dev/.cache/krunkbots/smoke/synthetic_v2.jsonl.gz"))
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--ticks-per-episode", type=int, default=80)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    n = generate_v2_shard(args.out, args.episodes, args.ticks_per_episode, args.seed)
    print(f"[synthetic] wrote {n} synthetic v2 rows to {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
