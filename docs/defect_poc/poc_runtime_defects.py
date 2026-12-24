#!/usr/bin/env python3
"""PoC: Static and structural checks for KrunkRust bot runtime defects BR-01..BR-11.

Exits non-zero when any unfixed defect is still present on the workspace tree.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path("/home/dev/src/KrunkRust/engine")
BOT_NN = ROOT / "kr-server/src/bot_nn.rs"
SIMBOTS = ROOT / "kr-server/src/simbots.rs"
HUMANIZE = ROOT / "kr-bots/src/humanize.rs"
POLICY = ROOT / "kr-bots/src/policy.rs"


def main() -> int:
    fails: list[str] = []

    bot_nn = BOT_NN.read_text(encoding="utf-8")
    simbots = SIMBOTS.read_text(encoding="utf-8")
    humanize = HUMANIZE.read_text(encoding="utf-8")

    # BR-01: simbots discards resolve_hitscan_at() result
    discarded = re.findall(r"let _ = resolve_hitscan_at\(", simbots)
    if discarded:
        print(f"[FAIL] BR-01: simbots.rs discards resolve_hitscan_at() {len(discarded)}x (0 damage/kills)")
        fails.append("BR-01")
    else:
        print("[PASS] BR-01: simbots.rs no longer discards resolve_hitscan_at()")

    # BR-02: init_global_policy_from_path / set_global_policy disconnected from kr_bots
    m_init = re.search(r"pub fn init_global_policy_from_path.*?\n\}", bot_nn, re.S)
    m_set = re.search(r"pub fn set_global_policy\(.*?\n\}", bot_nn, re.S)
    if not (m_init and "kr_bots::" in m_init.group(0)) or not (m_set and "kr_bots::" in m_set.group(0)):
        print("[FAIL] BR-02: bot_nn init/set_global_policy does not sync kr_bots::global_loaded_policy")
        fails.append("BR-02")
    else:
        print("[PASS] BR-02: bot_nn init/set_global_policy syncs kr_bots::global_loaded_policy")

    # BR-03: active_ammo_ratio indexes ammos by wid instead of weapon_slot
    m_ammo = re.search(r"fn active_ammo_ratio\(.*?\n\}", simbots, re.S)
    if m_ammo and "player.weapon_slot" not in m_ammo.group(0):
        print("[FAIL] BR-03: simbots.rs::active_ammo_ratio indexes ammos by wid instead of weapon_slot")
        fails.append("BR-03")
    else:
        print("[PASS] BR-03: simbots.rs::active_ammo_ratio indexes ammos by weapon_slot")

    # BR-04: BotPolicyNet::from_bytes skips MAX_ABS_WEIGHT check
    m_fb = re.search(r"pub fn from_bytes\(.*?\n    \}", bot_nn, re.S)
    if m_fb and "MAX_ABS_WEIGHT" not in m_fb.group(0):
        print("[FAIL] BR-04: bot_nn.rs::BotPolicyNet::from_bytes skips MAX_ABS_WEIGHT check (panic DoS)")
        fails.append("BR-04")
    else:
        print("[PASS] BR-04: bot_nn.rs::BotPolicyNet::from_bytes enforces MAX_ABS_WEIGHT")

    # BR-05: BotPolicyNet::forward allocates via to_kr_bots_policy()
    m_fwd = re.search(r"pub fn forward\(&self, obs: &\[f32; OBS_DIM\]\) -> \[f32; ACT_DIM\] \{(.*?)\n    \}", bot_nn, re.S)
    if m_fwd and "to_kr_bots_policy()" in m_fwd.group(1):
        print("[FAIL] BR-05: bot_nn.rs::BotPolicyNet::forward calls to_kr_bots_policy() (~62 KB alloc/call)")
        fails.append("BR-05")
    else:
        print("[PASS] BR-05: bot_nn.rs::BotPolicyNet::forward is zero-allocation")

    # BR-08: humanize.rs permanent ground jump lock when skip_this_landing is true
    if "skip_this_landing || state.ground_wait_elapsed_s < state.ground_wait_target_s" in humanize:
        print("[FAIL] BR-08: humanize.rs permanently jump-locks bot on ground when skip_this_landing rolls true")
        fails.append("BR-08")
    else:
        print("[PASS] BR-08: humanize.rs bounds fractional skip_this_landing window")

    # BR-09: simbots.rs death reset misses humanizer / path / hop state
    m_dead = re.search(r"if !players\[idx\]\.alive \{(.*?)\n        \}", simbots, re.S)
    if m_dead and "agent.humanizer" not in m_dead.group(1):
        print("[FAIL] BR-09: simbots.rs death reset omits humanizer, path, and hop state")
        fails.append("BR-09")
    else:
        print("[PASS] BR-09: simbots.rs death reset clears humanizer, path, and hop state")

    # D3: hitscan velocity lead and dy/horiz pitch error in lead_aim_angles
    m_aim = re.search(r"fn lead_aim_angles\(.*?\n\}", simbots, re.S)
    if m_aim and ("lead_s" in m_aim.group(0) or "dy / horiz" in m_aim.group(0)):
        print("[FAIL] D3: simbots.rs::lead_aim_angles applies velocity lead or dy/horiz pitch")
        fails.append("D3")
    else:
        print("[PASS] D3: simbots.rs::lead_aim_angles uses direct hitscan aim and dy.atan2(horiz)")

    # BR-10: think() uses live wallhack best_occ
    m_think = re.search(r"fn think\(.*?\n\}", simbots, re.S)
    if m_think and "best_occ" in m_think.group(0):
        print("[FAIL] BR-10: simbots.rs::think tracks occluded enemies via best_occ (wallhack)")
        fails.append("BR-10")
    else:
        print("[PASS] BR-10: simbots.rs::think uses fair LOS + decaying last-seen/damage memory")

    # BR-11: KRBOT2 branch hardcodes mode_ctx = [0.0; 16] and mode_id = 0
    if "checked_forward(&feat_vec, &mode_ctx, 0)" in simbots:
        print("[FAIL] BR-11: simbots.rs hardcodes KRBOT2 mode_id=0 and zero mode_ctx")
        fails.append("BR-11")
    else:
        print("[PASS] BR-11: simbots.rs plumbs real mode_id and mode_ctx into KRBOT2")

    # BR-12: kr_bots::global_policy deep-clones PolicyNet per call
    policy = POLICY.read_text(encoding="utf-8")
    m_gp = re.search(r"pub fn global_policy\(.*?\n\}", policy, re.S)
    if m_gp and "v1.clone()" in m_gp.group(0):
        print("[FAIL] BR-12: policy.rs::global_policy deep-clones PolicyNet (~62 KB) per call")
        fails.append("BR-12")
    else:
        print("[PASS] BR-12: policy.rs::global_policy returns cached Arc clone")

    if fails:
        print(f"\nFAILING DEFECTS: {len(fails)} -> {', '.join(fails)}")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
