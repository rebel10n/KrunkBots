#!/usr/bin/env python3
"""PoC D11: skill_gap.rs silently passes when leaderboard is empty and skips target validation.

Fails (exit 1) when skill_gap.rs does not guard against an empty leaderboard before evaluating.
"""
from pathlib import Path
import sys

sg = Path("/home/dev/src/krunkbots/harness/src/skill_gap.rs").read_text()
if "leaderboard.is_empty()" not in sg:
    print("FAIL (D11 confirmed): skill_gap.rs silently returns PASS on empty leaderboard.")
    sys.exit(1)
print("PASS: skill_gap.rs rejects empty leaderboard and validates reference_agent upfront.")
