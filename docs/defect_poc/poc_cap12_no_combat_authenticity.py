#!/usr/bin/env python3
"""PoC CAP-12: MovementLikeness has zero combat terms and no separate combat-aware metric.

Fails (exit 1) when metrics.rs lacks combined_authenticity_score / combined_authenticity_includes_combat.
"""
from pathlib import Path
import sys

metrics_rs = Path("/home/dev/src/krunkbots/harness/src/metrics.rs").read_text()
if "pub combined_authenticity_score: f64" not in metrics_rs:
    print("FAIL (CAP-12 confirmed): metrics.rs lacks a separate combat-aware combined_authenticity_score.")
    sys.exit(1)
print("PASS: combined_authenticity_score added alongside pure movement_likeness_score.")
