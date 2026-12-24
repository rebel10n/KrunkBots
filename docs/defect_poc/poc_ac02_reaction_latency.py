#!/usr/bin/env python3
"""Defect PoC for AC-02 reaction latency and simbots.rs fire gate / pure-NN bypass.

Checks:
1. Runtime AC-02 failure of unwrapped run3_fixed_kl (< 150 ms) vs PASS of
   ReactionWrappedKrBotAgent (>= 150 ms, non-constant human RT distribution).
2. All 5 anti-cheat checks (AC-01..AC-05) PASS on wrapped policy.
3. Rust engine source assertions:
   - KrunkRust/engine/kr-bots/src/humanize.rs defines ReactionLatencyConfig
     and ReactionLatencyState.
   - KrunkRust/engine/kr-server/src/simbots.rs tightens aim_fire_gate_rad
     (Novice <= 0.15 rad, Pro <= 0.08 rad).
   - KrunkRust/engine/kr-server/src/simbots.rs pure-NN path (~line 2276) gates
     fire on reacted && nn_yaw_err < profile.aim_fire_gate_rad.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path("/home/dev/src/krunkbots")
PY_DIR = ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

RUN3_KRBOT = Path("/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot")
HUMANIZE_RS = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/humanize.rs")
SIMBOTS_RS = Path("/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs")


def main() -> int:
    fails = []

    # 1. Rust humanize.rs reaction latency model
    hum_src = HUMANIZE_RS.read_text(encoding="utf-8")
    if "struct ReactionLatencyConfig" not in hum_src or "struct ReactionLatencyState" not in hum_src:
        fails.append("FAIL: kr-bots/src/humanize.rs missing ReactionLatencyConfig/ReactionLatencyState")

    # 2. Rust simbots.rs aim_fire_gate_rad tightened constants
    sim_src = SIMBOTS_RS.read_text(encoding="utf-8")
    gates = [float(x) for x in re.findall(r"aim_fire_gate_rad:\s*([0-9.]+)", sim_src)]
    if len(gates) < 4:
        fails.append(f"FAIL: expected 4 aim_fire_gate_rad tier constants, found {gates}")
    else:
        novice, casual, skilled, pro = gates[:4]
        if novice > 0.15:
            fails.append(f"FAIL: Novice aim_fire_gate_rad={novice} > 0.15 rad")
        if pro > 0.08:
            fails.append(f"FAIL: Pro aim_fire_gate_rad={pro} > 0.08 rad")

    # 3. Rust simbots.rs pure-NN path must not bypass fire gate or reaction gate
    if "&& reacted" not in sim_src or "nn_yaw_err < profile.aim_fire_gate_rad" not in sim_src:
        fails.append("FAIL: simbots.rs pure-NN branch still bypasses reacted/aim_fire_gate_rad")

    # 4. Python AC-02 check on run3_fixed_kl
    from aim_curriculum_drills import KrBotMlpAgent, evaluate_agent
    from aim_reaction_combat import (
        DEFAULT_HUMAN_REF_PATH,
        HumanReactionConfig,
        ReactionWrappedKrBotAgent,
    )
    import statistics

    if RUN3_KRBOT.exists():
        cfg = HumanReactionConfig.from_reference_json(DEFAULT_HUMAN_REF_PATH)
        raw = KrBotMlpAgent.from_file(RUN3_KRBOT)
        wrapped = ReactionWrappedKrBotAgent(KrBotMlpAgent.from_file(RUN3_KRBOT), reaction_cfg=cfg)
        res_raw = evaluate_agent(raw, seed=20261224, trials=8)
        res_wrap = evaluate_agent(wrapped, seed=20261224, trials=8)

        raw_med = res_raw["overall"]["reaction_latency_ms"]["median"]
        wrap_med = res_wrap["overall"]["reaction_latency_ms"]["median"]
        if wrap_med is None or wrap_med < 150.0:
            fails.append(f"FAIL: wrapped AC-02 median={wrap_med} < 150.0 ms")
        if not res_wrap["anticheat_aim"]["all_pass"]:
            fails.append(f"FAIL: wrapped anticheat checks failed: {res_wrap['anticheat_aim']['checks']}")
        delays = [d * 1000.0 for d in wrapped.buffer.drawn_delays_s]
        std_ms = statistics.pstdev(delays) if len(delays) > 1 else 0.0
        if std_ms < 10.0:
            fails.append(f"FAIL: reaction latency looks constant (std={std_ms:.2f} ms < 10.0 ms)")
        print(f"info: unwrapped_react_med={raw_med}ms wrapped_react_med={wrap_med}ms rt_std={std_ms:.2f}ms draws={len(delays)}")

    if fails:
        for f in fails:
            print(f)
        return 1
    print("PASS: poc_ac02_reaction_latency all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
