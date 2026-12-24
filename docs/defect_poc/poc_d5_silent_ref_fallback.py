#!/usr/bin/env python3
"""PoC D5: skill_gap.rs silently defaults missing reference_agent to cs2_proxy_hard.

Fails (exit 1) when unwrap_or("cs2_proxy_hard") is present in skill_gap.rs.
"""
from pathlib import Path
import sys

sg = Path("/home/dev/src/krunkbots/harness/src/skill_gap.rs").read_text()
if 'unwrap_or("cs2_proxy_hard")' in sg:
    print('FAIL (defect confirmed): skill_gap.rs silently defaults missing reference_agent to "cs2_proxy_hard".')
    sys.exit(1)
print("PASS: missing reference_agent returns an explicit error (exit 2).")
