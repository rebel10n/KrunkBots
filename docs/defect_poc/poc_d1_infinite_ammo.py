#!/usr/bin/env python3
"""PoC D1: Infinite ammo and dead reload logic in harness/src/main.rs.

Fails (exit 1) when run_h2h_episode resolves hitscan shots without decrementing
players[shooter_slot].ammos[slot].
"""
from pathlib import Path
import sys

main_rs = Path("/home/dev/src/krunkbots/harness/src/main.rs").read_text()
# Extract the shots resolution block in run_h2h_episode.
start = main_rs.find("for (shooter_slot, fired) in shots")
if start == -1:
    print("FAIL: shots loop not found in main.rs")
    sys.exit(1)
block = main_rs[start : start + 2200]

has_ammo_dec = "ammos.get_mut(" in block or ("ammos[" in block and ("-= 1.0" in block or "- 1.0" in block))
if not has_ammo_dec:
    print("FAIL (defect confirmed): run_h2h_episode never decrements players[shooter_slot].ammos when firing.")
    sys.exit(1)
print("PASS: run_h2h_episode decrements ammo on fire.")
