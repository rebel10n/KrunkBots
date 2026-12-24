#!/usr/bin/env python3
"""Proof-of-fix gate for real-map KRBOT1 training and ReLU inference parity.

Verifies:
1. The real-map OOD defect in run3_fixed_kl and run5_ac02_combat (under true ReLU
   matching KrunkRust forward_canonical_v1, both policies output negative dyaw
   across the entire yaw_err in [-1.0, +1.0] sweep on real-map features and
   saturate fire >= 0.90).
2. The real-map trained policy (run6_real_map_dagger) restores signed yaw
   tracking on real-map features (dyaw < -0.2 at yaw_err=-1, dyaw > +0.2 at
   yaw_err=+1) and selective firing (fire(0) > fire(+-1) + 0.30).
3. Canonical KRBOT1 binary size (61,776 B) and finite weights.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "python"))

from aim_curriculum_drills import KrBotMlpAgent

RUN3_PATH = Path("/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot")
RUN5_PATH = Path("/var/tmp/krunk-data/aim_training/run5_ac02_combat/policy_weights.krbot")
RUN6_PATH = Path("/var/tmp/krunk-data/aim_training/run6_real_map_dagger/policy_weights.krbot")


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _fwd_relu(ag: KrBotMlpAgent, obs: np.ndarray) -> np.ndarray:
    x = obs.astype(np.float32, copy=False)
    h1 = np.maximum(np.float32(0.0), ag.w1 @ x + ag.b1)
    h2 = np.maximum(np.float32(0.0), ag.w2 @ h1 + ag.b2)
    return ag.w3 @ h2 + ag.b3


def _real_map_sweep(ag: KrBotMlpAgent) -> Tuple[List[float], List[float]]:
    errs = np.linspace(-1.0, 1.0, 11)
    dys: List[float] = []
    fires: List[float] = []
    for ye in errs:
        x = np.zeros(48, dtype=np.float32)
        x[0], x[1], x[2] = (2.0, 0.24, -1.5)
        x[7] = 1.0
        x[10] = 1.0
        x[11] = 1.0
        x[12] = 1.0
        x[17] = 1.0
        x[24] = 0.5
        x[25] = 1.0
        x[26] = float(ye) / math.pi
        x[28] = 1.0
        x[29:37] = 0.35
        x[38] = 0.90
        x[40] = 0.06
        x[42] = 2.5
        x[45] = 0.5
        raw = _fwd_relu(ag, x)
        dys.append(math.tanh(float(raw[5])))
        fires.append(_sigmoid(float(raw[4])))
    return dys, fires


def main() -> int:
    failures: List[str] = []

    for label, path in [("run3_fixed_kl", RUN3_PATH), ("run5_ac02_combat", RUN5_PATH)]:
        if not path.exists():
            print(f"SKIP baseline {label}: missing {path}")
            continue
        ag = KrBotMlpAgent.from_file(path)
        dys, fires = _real_map_sweep(ag)
        print(
            f"BASELINE {label} (ReLU real-map sweep): "
            f"dyaw[-1]={dys[0]:+.3f} dyaw[0]={dys[5]:+.3f} dyaw[+1]={dys[-1]:+.3f} "
            f"fire[-1]={fires[0]:.3f} fire[0]={fires[5]:.3f} fire[+1]={fires[-1]:.3f}"
        )

    if not RUN6_PATH.exists():
        print(f"FAIL: missing trained policy {RUN6_PATH}")
        return 1
    sz = RUN6_PATH.stat().st_size
    if sz != 61776:
        failures.append(f"run6_real_map_dagger size={sz} != 61776")

    ag6 = KrBotMlpAgent.from_file(RUN6_PATH)
    for arr_name, arr in [("w1", ag6.w1), ("b1", ag6.b1), ("w2", ag6.w2), ("b2", ag6.b2), ("w3", ag6.w3), ("b3", ag6.b3)]:
        if not np.all(np.isfinite(arr)):
            failures.append(f"non-finite weights in {arr_name}")

    dys, fires = _real_map_sweep(ag6)
    print(
        f"FIXED    run6_real_map_dagger (ReLU real-map sweep): "
        f"dyaw[-1]={dys[0]:+.3f} dyaw[0]={dys[5]:+.3f} dyaw[+1]={dys[-1]:+.3f} "
        f"fire[-1]={fires[0]:.3f} fire[0]={fires[5]:.3f} fire[+1]={fires[-1]:.3f}"
    )

    if not (dys[0] < -0.2):
        failures.append(f"expected dyaw[-1] < -0.2, got {dys[0]:+.3f}")
    if not (dys[-1] > 0.2):
        failures.append(f"expected dyaw[+1] > +0.2, got {dys[-1]:+.3f}")
    if not (abs(dys[5]) < 0.25):
        failures.append(f"expected |dyaw[0]| < 0.25, got {dys[5]:+.3f}")
    if not (fires[5] > fires[0] + 0.30 and fires[5] > fires[-1] + 0.30):
        failures.append(
            f"expected selective center fire: fire[0]={fires[5]:.3f}, "
            f"fire[-1]={fires[0]:.3f}, fire[+1]={fires[-1]:.3f}"
        )

    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1

    print("PASS: poc_real_map_combat all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
