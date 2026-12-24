#!/usr/bin/env python3
"""PoC D2: Zero-dwell robotic instant-hop is unreachable in EpisodeTracker.

Fails (exit 1) when metrics.rs computes dwell_ticks = tick - prev_land without
subtracting the 1-tick transition required by self.was_grounded, making
dwell_ms == 0.0 impossible at 30 Hz (native_autobhop reports 0.0% imperfection
across 17,008 chained hops).
"""
import json
from pathlib import Path
import sys

metrics_rs = Path("/home/dev/src/krunkbots/harness/src/metrics.rs").read_text()
val_path = Path("/home/dev/src/krunkbots/docs/validation_results.json")
imp_native = None
chained_native = None
if val_path.exists():
    val = json.loads(val_path.read_text())
    for row in val["leaderboard"]:
        if row["agent"] == "native_autobhop":
            imp_native = row["intervals"]["imperfection_rate"]["mean"]
            chained_native = row["overall"]["chained_hops"]

uses_raw_diff = "let dwell_ticks = tick.saturating_sub(prev_land);" in metrics_rs
if uses_raw_diff:
    print(
        f"FAIL (defect confirmed): dwell_ticks = tick.saturating_sub(prev_land) prevents 0-tick "
        f"instant-hop detection. validation_results.json shows native_autobhop imperfection="
        f"{imp_native} across {chained_native} chained hops."
    )
    sys.exit(1)
print("PASS: EpisodeTracker measures idle dwell ticks excluding the 1-tick landing transition.")
