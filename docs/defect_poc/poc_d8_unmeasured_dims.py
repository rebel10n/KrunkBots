#!/usr/bin/env python3
"""PoC D8: Measurable 1v1 combat dimensions left uninstrumented in metrics.rs / main.rs.

Fails (exit 1) until aim_accuracy, time_to_first_contact_s, and damage_per_engagement
are instrumented in EpisodeTracker and ComputedMetrics.
"""
from pathlib import Path
import sys

metrics_rs = Path("/home/dev/src/krunkbots/harness/src/metrics.rs").read_text()
needed = ["pub shots_fired:", "pub shots_hit:", "pub first_contact_tick:", "pub engagements_total:"]
missing = [k for k in needed if k not in metrics_rs]
if missing:
    print(f"FAIL (defect confirmed): EpisodeTracker missing instrumentation fields: {missing}")
    sys.exit(1)
print("PASS: 1v1 combat dimensions instrumented in EpisodeTracker.")
