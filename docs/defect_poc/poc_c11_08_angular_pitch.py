#!/usr/bin/env python3
"""PoC for C11-08: bot_sense_aim ignores vertical (pitch) angular speed.

Reads /home/dev/src/KrunkNative/shared/src/bot_sense.c and asserts that
bot_sense_aim computes `angular` using both yaw and pitch delta (hypotf or
sqrt of squared yaw+pitch deltas) rather than yaw delta alone.
"""
import re
import sys
from pathlib import Path

BOT_SENSE = Path("/home/dev/src/KrunkNative/shared/src/bot_sense.c")


def main() -> int:
    text = BOT_SENSE.read_text(encoding="utf-8")
    m = re.search(r"float angular = 0\.0f;\s*\n([^\n]+)", text)
    if not m:
        print("FAIL: could not locate `float angular = 0.0f;` in bot_sense.c")
        return 1
    line = m.group(1)
    print(f"CHECKED LINE: {line.strip()}")
    if "aim_pitch" not in line:
        print("FAIL: C11-08 present: angular tracking speed uses yaw delta only and ignores pitch delta.")
        return 1
    if "hypotf" not in line and "sqrtf" not in line:
        print("FAIL: C11-08 partial: pitch referenced without 2D angular norm.")
        return 1
    print("PASS: C11-08 fixed: angular tracking speed combines yaw and pitch deltas.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
