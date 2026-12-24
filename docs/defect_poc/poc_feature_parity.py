#!/usr/bin/env python3
"""PoC: Feature parity and NaN/Inf sanitization check across:
1. /home/dev/src/krunkbots/python/trainer.py (build_feature_vector, FEATURE_NAMES, MODE_FEATURE_NAMES)
2. /home/dev/src/KrunkRust/engine/kr-bots/src/features.rs (build_feature_vector, FEATURE_NAMES)
3. /home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs (MODE_FEATURE_NAMES)
4. /home/dev/src/KrunkRust/engine/kr-server/src/bot_nn.rs (BotObservation::to_array)

Exits non-zero when any mismatch or NaN/Inf divergence is found.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/dev/src/krunkbots/python")
import numpy as np
import trainer


def extract_rust_str_array(path: Path, const_name: str) -> list[str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"pub const {const_name}:.*?=\s*\[(.*?)\];", text, re.S)
    if not m:
        raise RuntimeError(f"Could not find {const_name} in {path}")
    return re.findall(r'"([^"]+)"', m.group(1))


def main() -> int:
    failures: list[str] = []

    features_rs = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/features.rs")
    krbot2_rs = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs")
    bot_nn_rs = Path("/home/dev/src/KrunkRust/engine/kr-server/src/bot_nn.rs")

    # 1. Check FEATURE_NAMES order parity
    rs_feat_names = extract_rust_str_array(features_rs, "FEATURE_NAMES")
    if rs_feat_names != trainer.FEATURE_NAMES:
        failures.append(
            f"FEATURE_NAMES mismatch: rust len={len(rs_feat_names)} py len={len(trainer.FEATURE_NAMES)}"
        )
    else:
        print(f"[PASS] FEATURE_NAMES exact order match ({len(rs_feat_names)} features)")

    # 2. Check MODE_FEATURE_NAMES order parity
    rs_mode_names = extract_rust_str_array(krbot2_rs, "MODE_FEATURE_NAMES")
    if rs_mode_names != trainer.MODE_FEATURE_NAMES:
        failures.append(
            f"MODE_FEATURE_NAMES mismatch: rust len={len(rs_mode_names)} py len={len(trainer.MODE_FEATURE_NAMES)}"
        )
    else:
        print(f"[PASS] MODE_FEATURE_NAMES exact order match ({len(rs_mode_names)} mode features)")

    # 3. Check BR-06: BotObservation::to_array NaN/Inf sanitization parity
    bot_nn_text = bot_nn_rs.read_text(encoding="utf-8")
    m = re.search(r"pub fn to_array\(&self\) -> \[f32; OBS_DIM\] \{(.*?)\n    \}", bot_nn_text, re.S)
    if not m:
        failures.append("Could not find BotObservation::to_array in bot_nn.rs")
    else:
        body = m.group(1)
        delegates = "build_feature_vector" in body or "clamp_finite" in body
        if not delegates and ".clamp(" in body:
            failures.append(
                "BR-06 FAIL: bot_nn.rs::BotObservation::to_array uses raw .clamp()/.sin()/.cos() "
                "without NaN/Inf sanitization (diverges from kr_bots::build_feature_vector and trainer.py)"
            )
            print("[FAIL] BR-06: BotObservation::to_array lacks NaN/Inf sanitization")
        else:
            print("[PASS] BR-06: BotObservation::to_array sanitizes NaN/Inf via shared builder")

    # 4. Check BR-07: BotAction::from_raw NaN-safety parity
    m_act = re.search(r"pub fn from_raw\(raw: \[f32; ACT_DIM\]\) -> Self \{(.*?)\n    \}", bot_nn_text, re.S)
    if not m_act:
        failures.append("Could not find BotAction::from_raw in bot_nn.rs")
    else:
        act_body = m_act.group(1)
        if "DecodedAction::from_raw" not in act_body and "safe_tanh" not in act_body:
            failures.append(
                "BR-07 FAIL: bot_nn.rs::BotAction::from_raw uses raw .tanh() (propagates NaN)"
            )
            print("[FAIL] BR-07: BotAction::from_raw lacks NaN guards")
        else:
            print("[PASS] BR-07: BotAction::from_raw is NaN-safe")

    if failures:
        print(f"\nTOTAL FAILURES: {len(failures)}")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
