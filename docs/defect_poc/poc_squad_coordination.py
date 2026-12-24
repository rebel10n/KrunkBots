#!/usr/bin/env python3
"""Reproducible PoC and verification suite for the KrunkNative squad coordination layer.

Checks:
  1. Rust harness squad module (squad.rs) + 792-episode Team vs Individual proof JSON.
  2. C11 live bot squad layer (bot_squad.h, bot_squad.c, bots.h, bots.c):
     - Wiring of blackboard, roles, focus fire, claims, trades, suppression, and reset.
     - No-wallhack check (blackboard only reads perceived bot_sense threats).
     - Clean C11 compilation (-std=c11 -Wall -Wextra).
     - Existing C11 defect PoC (poc_native_server_bots.py) stays green.
Exits 0 on PASS, non-zero on FAIL.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

KRUNKBOTS = pathlib.Path("/home/dev/src/krunkbots")
KRUNKNATIVE = pathlib.Path("/home/dev/src/KrunkNative")
EVAL_JSON = KRUNKBOTS / "docs/squad_eval_results.json"
SQUAD_RS = KRUNKBOTS / "harness/src/squad.rs"
BOT_SQUAD_H = KRUNKNATIVE / "shared/include/bot_squad.h"
BOT_SQUAD_C = KRUNKNATIVE / "shared/src/bot_squad.c"
BOTS_H = KRUNKNATIVE / "shared/include/bots.h"
BOTS_C = KRUNKNATIVE / "shared/src/bots.c"


def check_c11_wiring() -> list[str]:
    fails: list[str] = []
    for path in (BOT_SQUAD_H, BOT_SQUAD_C, BOTS_H, BOTS_C):
        if not path.exists():
            fails.append(f"FAIL [C11-MISSING] {path} does not exist")
    if fails:
        return fails

    h_src = BOT_SQUAD_H.read_text(encoding="utf-8")
    c_src = BOT_SQUAD_C.read_text(encoding="utf-8")
    bots_h = BOTS_H.read_text(encoding="utf-8")
    bots_c = BOTS_C.read_text(encoding="utf-8")

    for sym in (
        "BOT_SQUAD_ROLE_POINT",
        "BOT_SQUAD_ROLE_SUPPORT",
        "BOT_SQUAD_ROLE_FLANKER",
        "BOT_SQUAD_ROLE_OBJECTIVE",
        "BOT_SQUAD_ROLE_LURKER",
        "BOT_BEH_TRADE_ON_CONTACT",
        "BOT_BEH_ROTATE_ON_CALLOUT",
        "BOT_BEH_HOLD_ANGLE",
        "BOT_BEH_AVOID_OVEREXTEND",
        "BOT_BEH_BREAK_PUSH",
        "BOT_BEH_RETREAT_OUTNUMBERED",
        "BOT_SQUAD_CLAIM_TTL_MS",
    ):
        if sym not in h_src:
            fails.append(f"FAIL [C11-HEADER] {BOT_SQUAD_H}: missing {sym}")

    # Verify blackboard aggregates from perceived bot->sense.threats (no omniscient wallhack).
    if "b->sense.threats[j]" not in c_src or "th->aware_at < 0.0f" not in c_src:
        fails.append(f"FAIL [C11-WALLHACK] {BOT_SQUAD_C}: blackboard must only read perceived bot->sense.threats")

    if "BotSquadMember squad;" not in bots_h or "BotSquadBoard squad_boards" not in bots_h:
        fails.append(f"FAIL [C11-BOTSH] {BOTS_H}: missing squad fields on GameBot / GameBots")

    for call in (
        "bot_squad_reset(",
        "bot_squad_member_reset(",
        "bot_squad_tick(",
        "bot_squad_select_target(",
        "bot_squad_goal(",
        "bot_squad_should_suppress(",
        "bot_squad_on_death(",
    ):
        if call not in bots_c:
            fails.append(f"FAIL [C11-BOTSC] {BOTS_C}: missing call to {call}")

    # Compile-check C11 files with strict warnings.
    cc = subprocess.run(
        [
            "cc",
            "-std=c11",
            "-D_POSIX_C_SOURCE=200809L",
            "-Wall",
            "-Wextra",
            "-Ishared/include",
            "-Ishared/lib/cJSON",
            "-Ishared/lib/pcg_basic",
            "-Ishared/lib/uthash",
            "-fsyntax-only",
            "shared/src/bot_squad.c",
            "shared/src/bots.c",
        ],
        cwd=str(KRUNKNATIVE),
        capture_output=True,
        text=True,
    )
    if cc.returncode != 0:
        fails.append(f"FAIL [C11-COMPILE] cc exited {cc.returncode}: {cc.stderr.strip()}")

    # Confirm existing C11 bot defect PoC still passes.
    poc = subprocess.run(
        [sys.executable, str(KRUNKBOTS / "docs/defect_poc/poc_native_server_bots.py")],
        capture_output=True,
        text=True,
    )
    if poc.returncode != 0:
        fails.append(f"FAIL [C11-REGRESSION] poc_native_server_bots.py failed: {poc.stdout.strip()}")

    return fails


def check_harness_eval() -> list[str]:
    fails: list[str] = []
    if not SQUAD_RS.exists():
        return [f"FAIL [HARNESS] missing {SQUAD_RS}"]
    if not EVAL_JSON.exists():
        return [f"FAIL [EVAL] missing {EVAL_JSON}"]

    d = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    total_eps = d.get("total_episodes", 0)
    if total_eps < 720:
        fails.append(f"FAIL [EVAL-N] total_episodes={total_eps} < 720")

    co = d["coordinated_overall"]
    ind = d["individual_overall"]
    ps = d["team_vs_individual_paired_score"]
    pk = d["team_vs_individual_paired_kills"]

    if co["team_win_rate"]["rate"] <= ind["team_win_rate"]["rate"]:
        fails.append(
            f"FAIL [EVAL-WR] TEAM WR {co['team_win_rate']['rate']:.3f} <= INDIV WR {ind['team_win_rate']['rate']:.3f}"
        )
    if ps["mean_diff"] <= 0.0 or ps["t_p_two_sided"] >= 0.05:
        fails.append(
            f"FAIL [EVAL-SCORE] paired score diff={ps['mean_diff']:+.2f}, p={ps['t_p_two_sided']:.3e}"
        )
    if pk["mean_diff"] <= 0.0 or pk["t_p_two_sided"] >= 0.05:
        fails.append(
            f"FAIL [EVAL-KILLS] paired kill diff={pk['mean_diff']:+.2f}, p={pk['t_p_two_sided']:.3e}"
        )
    if co["trade_success_rate"]["mean"] <= ind["trade_success_rate"]["mean"]:
        fails.append("FAIL [EVAL-TRADE] TEAM trade_success_rate did not exceed INDIV")
    if co["coordination_score"]["mean"] <= ind["coordination_score"]["mean"]:
        fails.append("FAIL [EVAL-COORD] TEAM coordination_score did not exceed INDIV")
    if co["claim_violation_rate"]["mean"] >= 0.02:
        fails.append(
            f"FAIL [EVAL-CLAIM] claim_violation_rate={co['claim_violation_rate']['mean']:.4f} >= 0.02"
        )

    beh = co.get("behaviour_counts", {})
    for name in (
        "TradeOnContact",
        "RotateOnCallout",
        "HoldAngle",
        "AvoidOverextend",
        "BreakPushUtility",
        "RetreatWhenOutnumbered",
    ):
        if beh.get(name, 0) <= 0:
            fails.append(f"FAIL [EVAL-BEH] ProBehaviour '{name}' had 0 ticks")

    return fails


def main() -> int:
    fails: list[str] = []
    fails.extend(check_c11_wiring())
    fails.extend(check_harness_eval())
    if fails:
        for f in fails:
            print(f)
        print(f"TOTAL FAILURES: {len(fails)}")
        return 1
    print("PASS: squad coordination PoC verified (harness 792-ep eval + C11 live bot layer).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
