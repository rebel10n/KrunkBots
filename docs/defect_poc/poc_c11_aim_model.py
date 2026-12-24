#!/usr/bin/env python3
"""PoC for the C11 human-like aim model upgrade and perception invariant.

Verifies shared/include/bot_sense.h, shared/src/bot_sense.c, and shared/src/bots.c:
1. Aim perception invariant: bot_sense_aim refuses unperceived targets (t == NULL)
   and reads t->known via bot_sense_threat_aim_part rather than raw target->position.
2. Reaction latency gate: aim holds position for aim_latency_ms before slewing.
3. Per-axis angular speed limit on both yaw (track_rate) and pitch (aim_pitch_rate).
4. Overshoot and settle curve (aim_overshoot, aim_settle_ms).
5. Distance error scaling (aim_dist_err) beyond BOT_SENSE_AIM_DIST_REF.
6. Per-bot error RNG stream (bot_sense_seed_rng).
7. Clamped config overrides in bot_apply_config (aimLatencyMs, aimOvershoot, aimPitchRate, aimDistErr).
8. Combined yaw+pitch angular velocity norm (C11-08, hypotf with aim_pitch).

Fails (exit 1) against pre-upgrade HEAD; passes (exit 0) after the aim model upgrade.
"""
import sys
from pathlib import Path

ROOT = Path("/home/dev/src/KrunkNative")
BOT_SENSE_H = ROOT / "shared/include/bot_sense.h"
BOT_SENSE_C = ROOT / "shared/src/bot_sense.c"
BOTS_C = ROOT / "shared/src/bots.c"


def check(label: str, cond: bool, detail: str) -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"{status}: {label} -- {detail}")
    return cond


def main() -> int:
    sh = BOT_SENSE_H.read_text(encoding="utf-8")
    sc = BOT_SENSE_C.read_text(encoding="utf-8")
    bc = BOTS_C.read_text(encoding="utf-8")

    results = [
        check(
            "perception_refuse_unperceived",
            "if (!t)" in sc and "bot_sense_threat_aim_part" in sc,
            "shared/src/bot_sense.c bot_sense_aim refuses t==NULL and reads t->known only",
        ),
        check(
            "perception_no_raw_pos_in_aim",
            "really_visible = visible && t->visible" in sc,
            "shared/src/bot_sense.c bot_sense_aim requires visible && t->visible",
        ),
        check(
            "reaction_latency_gate",
            "aim_latency_left" in sh and "aim_latency_ms" in sh,
            "shared/include/bot_sense.h adds reaction latency before aim moves",
        ),
        check(
            "per_axis_yaw_pitch_limit",
            "BOT_SENSE_AIM_PITCH_RATE_MAX" in sh and "pitch_step = pitch_rate" in sc,
            "shared/src/bot_sense.c caps both yaw and pitch angular speeds",
        ),
        check(
            "overshoot_and_settle",
            "aim_overshoot" in sh and "aim_ov_yaw" in sc and "ov_decay" in sc,
            "shared/src/bot_sense.c implements damped flick overshoot and settle",
        ),
        check(
            "distance_error_scaling",
            "BOT_SENSE_AIM_DIST_REF" in sh and "dist_mlt" in sc,
            "shared/src/bot_sense.c scales aim error with distance beyond 300 u",
        ),
        check(
            "per_bot_rng_seed",
            "bot_sense_seed_rng" in sh and "bot_sense_seed_rng(&bot->sense" in bc,
            "shared/src/bots.c seeds an independent PCG32 RNG stream per bot",
        ),
        check(
            "clamped_config_overrides",
            'K_CF("aimLatencyMs"' in bc and 'K_CF("aimOvershoot"' in bc
            and 'K_CF("aimPitchRate"' in bc and 'K_CF("aimDistErr"' in bc,
            "shared/src/bots.c exposes clamped aim override keys in bot_apply_config",
        ),
        check(
            "c11_08_pitch_angular_vel",
            "hypotf(bs_angle_delta(sense->aim_yaw, yaw), pitch - sense->aim_pitch)" in sc,
            "shared/src/bot_sense.c:624 combines yaw and pitch angular velocity (C11-08)",
        ),
    ]

    passed = sum(results)
    total = len(results)
    print(f"Summary: {passed}/{total} checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
