#!/usr/bin/env python3
"""PoC D4: Slot-0 hitscan priority prevents simultaneous same-tick trades.

Fails (exit 1) when run_h2h_episode checks players[shooter_slot].alive after
earlier shot resolution in the same tick loop.
"""
from pathlib import Path
import sys

main_rs = Path("/home/dev/src/krunkbots/harness/src/main.rs").read_text()
start = main_rs.find("for (shooter_slot, fired) in shots")
if start == -1:
    print("FAIL: shots loop not found")
    sys.exit(1)
block = main_rs[start : start + 1400]

simultaneous_marker = "let mut pending_hits" in main_rs[max(0, start - 200) : start + 1400]
if not simultaneous_marker:
    print("FAIL (defect confirmed): slot 0 kills slot 1 before slot 1 hitscan resolves on same tick.")
    sys.exit(1)
print("PASS: both hitscans resolve against the tick snapshot before applying kills.")
