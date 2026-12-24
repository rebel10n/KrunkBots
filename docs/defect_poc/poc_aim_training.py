#!/usr/bin/env python3
"""PoC for KrunkBots aim training environment, reward decomposition,
anti-reward-hacking penalties, curriculum staging, and export parity.

Fails before python/aim_trainer.py exists (exit non-zero).
Passes after python/aim_trainer.py is implemented (exit 0).
"""

from __future__ import annotations

import math
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path("/home/dev/src/krunkbots")
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
import torch


def main() -> int:
    try:
        import aim_trainer as at
        import trainer as tr
    except ModuleNotFoundError as exc:
        print(f"[FAIL] missing module: {exc}")
        return 1

    failures: list[str] = []

    # 1. Check curriculum has 4 ordered stages from static+close to strafing+far, slow to fast
    stages = at.AIM_CURRICULUM_STAGES
    if len(stages) < 4:
        failures.append(f"expected >= 4 curriculum stages, got {len(stages)}")
    else:
        s0, s3 = stages[0], stages[-1]
        if not (s0.target_speed_max == 0.0 and s3.target_speed_max > s0.target_speed_max):
            failures.append("curriculum does not progress from static (0 speed) to moving targets")
        if not (s3.dist_max > s0.dist_max and s3.dist_min > s0.dist_min):
            failures.append("curriculum does not progress from close to far targets")
        if not (s3.hit_cone_rad < s0.hit_cone_rad):
            failures.append("curriculum does not tighten hit cone across stages")
        print(f"[PASS] curriculum progression verified ({len(stages)} stages: {s0.name} -> {s3.name})")

    # 2. Check deterministic env reset + observation shape & parity with trainer.build_feature_vector
    env1 = at.AimDrillEnv(stage=stages[0])
    env2 = at.AimDrillEnv(stage=stages[0])
    obs1 = env1.reset(random.Random(777))
    obs2 = env2.reset(random.Random(777))
    if obs1.shape != (tr.OBS_DIM,) or not np.array_equal(obs1, obs2):
        failures.append(f"env reset not deterministic or wrong shape: {obs1.shape}")
    else:
        print(f"[PASS] AimDrillEnv deterministic reset, obs shape=({tr.OBS_DIM},)")

    # 3. Check reward decomposition exact sum, progress reward, overshoot penalty,
    #    bad-fire penalty, and anti-hacking center-lock + spam penalties
    env = at.AimDrillEnv(stage=stages[2])
    env.reset(random.Random(42))
    env.appear_timer = 0.0
    env.enemy_pos = np.array([20.0, 0.0, -80.0], dtype=np.float64)
    env.enemy_vel = np.array([30.0, 0.0, 0.0], dtype=np.float64)
    env.yaw = 0.0
    env.pitch = 0.0
    _, _, _, prev_yerr, prev_perr = env._target_state()

    # 3a. Good progress step (turn toward target, do not fire off-target)
    act_good = np.zeros(tr.ACT_DIM, dtype=np.float32)
    act_good[5] = math.copysign(0.5, prev_yerr)
    _, rew_good, info_good = env.step(act_good, rng=random.Random(42))
    bd_good = info_good["reward_breakdown"]
    comp_sum = sum(v for k, v in bd_good.items() if k != "total")
    if abs(comp_sum - bd_good["total"]) > 1e-6 or abs(rew_good - bd_good["total"]) > 1e-6:
        failures.append(f"reward breakdown sum mismatch: sum={comp_sum} total={bd_good['total']} rew={rew_good}")
    if bd_good["progress"] <= 0.0:
        failures.append(f"expected positive progress reward when turning toward target, got {bd_good['progress']}")
    print(f"[PASS] progress reward={bd_good['progress']:.4f}, breakdown exact sum={bd_good['total']:.4f}")

    # 3b. Overshoot penalty check
    env_os = at.AimDrillEnv(stage=stages[0])
    env_os.reset(random.Random(9))
    env_os.appear_timer = 0.0
    env_os.enemy_pos = np.array([-4.0, 0.0, -60.0], dtype=np.float64)  # small positive yaw err (~+0.067 rad)
    env_os.enemy_vel = np.zeros(3, dtype=np.float64)
    env_os.yaw = 0.0
    env_os.pitch = 0.0
    _, _, _, py, pp = env_os._target_state()
    env_os.prev_yaw_err = py
    env_os.prev_pitch_err = pp
    env_os.prev_ang_err = math.hypot(py, pp)
    act_os = np.zeros(tr.ACT_DIM, dtype=np.float32)
    act_os[5] = 1.0  # +0.35 rad, huge overshoot past +0.067 rad
    _, _, info_os = env_os.step(act_os, rng=random.Random(9))
    if info_os["reward_breakdown"]["overshoot"] >= 0.0:
        failures.append(f"expected negative overshoot penalty, got {info_os['reward_breakdown']['overshoot']}")
    else:
        print(f"[PASS] overshoot penalty triggered ({info_os['reward_breakdown']['overshoot']:.4f})")

    # 3c. Poor-alignment fire & spam hack check
    env_sp = at.AimDrillEnv(stage=stages[1])
    env_sp.reset(random.Random(11))
    env_sp.appear_timer = 0.0
    env_sp.enemy_pos = np.array([50.0, 0.0, -40.0], dtype=np.float64)
    env_sp.yaw = 0.0
    env_sp.pitch = 0.0
    act_spam = np.zeros(tr.ACT_DIM, dtype=np.float32)
    act_spam[4] = 1.0  # fire wildly off target
    saw_bad_fire = False
    saw_spam_hack = False
    for _ in range(18):
        env_sp.fire_cooldown = 0.0
        _, _, info_sp = env_sp.step(act_spam, rng=random.Random(11))
        bd_sp = info_sp["reward_breakdown"]
        if bd_sp["fire_align"] < 0.0:
            saw_bad_fire = True
        if bd_sp["anti_hack_spam"] < 0.0:
            saw_spam_hack = True
    if not saw_bad_fire or not saw_spam_hack:
        failures.append(f"bad_fire={saw_bad_fire} spam_hack={saw_spam_hack} (both must be True)")
    else:
        print("[PASS] poor-alignment fire penalty and spam anti-hack penalty triggered")

    # 3d. Robotic center-lock anti-hack check on moving target
    env_cl = at.AimDrillEnv(stage=stages[2])
    env_cl.reset(random.Random(13))
    env_cl.appear_timer = 0.0
    env_cl.enemy_vel = np.array([25.0, 0.0, 0.0], dtype=np.float64)
    env_cl.reversal_timer = 10.0
    saw_center_hack = False
    for _ in range(10):
        # Predict post-step target position and aim with exact robotic 0.000 rad lock
        nxt_pos = env_cl.enemy_pos + env_cl.enemy_vel * env_cl.dt
        rel = nxt_pos - env_cl.pos
        horiz = math.hypot(rel[0], rel[2])
        target_yaw = math.atan2(-rel[0], -rel[2])
        target_pitch = math.atan2(rel[1], max(horiz, 1e-5))
        yerr = tr.wrap_pi(target_yaw - env_cl.yaw)
        perr = target_pitch - env_cl.pitch
        act_zero = np.zeros(tr.ACT_DIM, dtype=np.float32)
        act_zero[5] = max(-1.0, min(1.0, yerr / env_cl.max_dyaw))
        act_zero[6] = max(-1.0, min(1.0, perr / env_cl.max_dpitch))
        _, _, info_cl = env_cl.step(act_zero, rng=random.Random(13))
        if info_cl["reward_breakdown"]["anti_hack_center"] < 0.0:
            saw_center_hack = True
    if not saw_center_hack:
        failures.append("center-lock anti-hack penalty did not trigger on sustained 0-err moving target")
    else:
        print("[PASS] center-lock anti-hack penalty triggered on moving target")

    # 4. Target spawn -> appear -> strafe -> die -> respawn lifecycle
    env_lc = at.AimDrillEnv(stage=stages[1])
    env_lc.reset(random.Random(21))
    initial_appear = env_lc.appear_timer
    env_lc.appear_timer = 0.0
    pos_before = env_lc.enemy_pos.copy()
    kills_before = env_lc.kills
    for _ in range(20):
        _, _, _, yerr, perr = env_lc._target_state()
        act_hit = np.zeros(tr.ACT_DIM, dtype=np.float32)
        act_hit[5] = max(-1.0, min(1.0, yerr / env_lc.max_dyaw))
        act_hit[6] = max(-1.0, min(1.0, perr / env_lc.max_dpitch))
        if abs(yerr) < stages[1].hit_cone_rad and abs(perr) < stages[1].hit_cone_rad:
            act_hit[4] = 1.0
        env_lc.step(act_hit, rng=random.Random(21))
    if initial_appear <= 0.0:
        failures.append("stage 1 target did not have appear delay")
    if env_lc.kills <= kills_before:
        failures.append("perfect tracker failed to kill and respawn a target")
    if float(np.linalg.norm(env_lc.enemy_pos - pos_before)) < 1.0:
        failures.append("target did not move/respawn during drill")
    else:
        print(f"[PASS] target lifecycle verified (appear_delay={initial_appear:.2f}s, kills={env_lc.kills})")

    # 5. Export parity round-trip (KRBOT1 61,776 B)
    model = tr.KrBotPolicyNet()
    with tempfile.TemporaryDirectory() as td:
        out_bin = Path(td) / "aim_poc.krbot"
        size = tr.export_krbot1_binary(model, out_bin)
        if size != 61_776:
            failures.append(f"KRBOT1 export size {size} != 61776")
        else:
            print(f"[PASS] KRBOT1 binary export size={size} B")

    if failures:
        print(f"\nTOTAL FAILURES: {len(failures)}")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("\nALL AIM TRAINING POC CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
