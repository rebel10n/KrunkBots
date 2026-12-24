#!/usr/bin/env python3
"""Reproducible PoC checks for defects in KrunkNative C11 bots.

Exits non-zero while defects are present in /home/dev/src/KrunkNative.
Exits 0 once all targeted defects are fixed.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path("/home/dev/src/KrunkNative")
BOTS_C = ROOT / "shared/src/bots.c"
BOT_SENSE_C = ROOT / "shared/src/bot_sense.c"
ZOMBIES_C = ROOT / "shared/src/zombies.c"


def check_c11_02_search_uid_use_after_clear(src: str) -> list[str]:
    """C11-02: t->uid is set to -1 before comparing sense->search_uid == t->uid."""
    m = re.search(
        r"t->uid\s*=\s*-1;\s*\n\s*if\s*\(\s*sense->search_uid\s*==\s*t->uid\s*\)",
        src,
    )
    if m:
        line = src[: m.start()].count("\n") + 1
        return [
            f"FAIL [C11-02] bot_sense.c:{line}: t->uid = -1 runs before checking sense->search_uid == t->uid"
        ]
    return []


def check_c11_03_pick_roam_wallhack(src: str) -> list[str]:
    """C11-03: bot_pick_roam reads live game->players positions without perception/LOS."""
    m = re.search(r"static void bot_pick_roam\(.*?\n\}", src, re.S)
    if not m:
        return ["FAIL [C11-03] bot_pick_roam not found"]
    body = m.group(0)
    if "game->players[i]" in body and "bot_sense_los" not in body and "bot->sense.threats" not in body:
        line = src[: m.start()].count("\n") + 1
        return [
            f"FAIL [C11-03] bots.c:{line}: bot_pick_roam reads unperceived enemy game->players[i]->position directly"
        ]
    return []


def check_c11_04_reset_ai_incomplete(src: str) -> list[str]:
    """C11-04: bot_reset_ai and game_bots_on_init omit hold_uid/hold_ms/hold_health/sense reset."""
    fails: list[str] = []
    m = re.search(r"static void bot_reset_ai\(.*?\n\}", src, re.S)
    if not m:
        return ["FAIL [C11-04] bot_reset_ai not found"]
    body = m.group(0)
    line = src[: m.start()].count("\n") + 1
    for field in ("bot->hold_uid", "bot->hold_ms", "bot->hold_health", "bot->coward", "bot->have_seen"):
        if field not in body:
            fails.append(f"FAIL [C11-04] bots.c:{line}: bot_reset_ai does not reset {field}")

    m2 = re.search(r"void game_bots_on_init\(.*?\n\}", src, re.S)
    if not m2:
        return fails + ["FAIL [C11-04] game_bots_on_init not found"]
    body2 = m2.group(0)
    line2 = src[: m2.start()].count("\n") + 1
    for field in ("bot->hold_uid", "bot->hold_ms", "bot->ignore_uid", "bot_sense_reset(&bot->sense)"):
        if field not in body2:
            fails.append(f"FAIL [C11-04] bots.c:{line2}: game_bots_on_init does not reset {field}")
    return fails


def check_c11_05_tfue_blind_fire(src: str) -> list[str]:
    """C11-05: bot_update_tfue shoots without re-checking LOS or aim alignment."""
    m = re.search(r"static void bot_update_tfue\(.*?\n\}", src, re.S)
    if not m:
        return ["FAIL [C11-05] bot_update_tfue not found"]
    body = m.group(0)
    shoot_line = re.search(r"f->shoot\s*=\s*([^;]+);", body)
    if not shoot_line:
        return ["FAIL [C11-05] f->shoot assignment not found in bot_update_tfue"]
    expr = shoot_line.group(1)
    if "bot_line_of_sight" not in expr or "bot_angle_delta" not in expr:
        line = src[: m.start() + shoot_line.start()].count("\n") + 1
        return [
            f"FAIL [C11-05] bots.c:{line}: tfue fires without LOS/aim check: f->shoot = {expr.strip()}"
        ]
    return []


def check_c11_06_config_unclamped(src: str) -> list[str]:
    """C11-06: bot_apply_config copies numeric values without clamping difficulty/accuracy/target_distance."""
    m = re.search(r"static void bot_apply_config\(.*?\n\}", src, re.S)
    if not m:
        return ["FAIL [C11-06] bot_apply_config not found"]
    body = m.group(0)
    line = src[: m.start()].count("\n") + 1
    if "BOT_DIFFICULTY_MAX" not in body or "NB_MAX_AWARENESS_DISTANCE" not in body:
        return [
            f"FAIL [C11-06] bots.c:{line}: bot_apply_config does not clamp difficulty/accuracy/target_distance"
        ]
    return []


def main() -> int:
    bots_src = BOTS_C.read_text(encoding="utf-8")
    sense_src = BOT_SENSE_C.read_text(encoding="utf-8")
    failures: list[str] = []
    failures.extend(check_c11_02_search_uid_use_after_clear(sense_src))
    failures.extend(check_c11_03_pick_roam_wallhack(bots_src))
    failures.extend(check_c11_04_reset_ai_incomplete(bots_src))
    failures.extend(check_c11_05_tfue_blind_fire(bots_src))
    failures.extend(check_c11_06_config_unclamped(bots_src))

    if failures:
        for f in failures:
            print(f)
        print(f"TOTAL FAILURES: {len(failures)}")
        return 1
    print("PASS: all targeted C11 bot defects are fixed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
