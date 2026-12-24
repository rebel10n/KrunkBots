#!/usr/bin/env python3
"""PoC D6: Per-episode K/D mean inflates cs2_proxy_hard by >40% vs pooled K/D.

Checks docs/validation_results.json for Jensen's inequality / deaths.max(1) inflation
and verifies whether harness reports kd_ratio_pooled.
"""
import json
from pathlib import Path
import sys

val = json.loads(Path("/home/dev/src/krunkbots/docs/validation_results.json").read_text())
main_rs = Path("/home/dev/src/krunkbots/harness/src/main.rs").read_text()

for row in val["leaderboard"]:
    if row["agent"] == "cs2_proxy_hard":
        kd_ep = row["intervals"]["kd_ratio"]["mean"]
        kd_pool = row["overall"]["kills"] / max(1, row["overall"]["deaths"])
        pct = (kd_ep / kd_pool - 1.0) * 100.0
        has_pooled_field = "pub kd_ratio_pooled" in main_rs or "kd_ratio_pooled:" in main_rs
        if not has_pooled_field:
            print(
                f"FAIL (defect confirmed): cs2_proxy_hard KD_ep={kd_ep:.3f} vs KD_pool={kd_pool:.3f} "
                f"(+{pct:.1f}% inflation), and LeaderboardRow does not emit kd_ratio_pooled."
            )
            sys.exit(1)
print("PASS: LeaderboardRow emits kd_ratio_pooled alongside per-episode MeanInterval.")
