#!/usr/bin/env python3
"""PoC D7: Reference pinning mismatch between skill_gap.json and validation_results.json.

Fails (exit 1) when main.rs lacks --expected-reference-sha256 enforcement.
"""
import json
from pathlib import Path
import sys

sg = json.loads(Path("/home/dev/src/krunkbots/docs/skill_gap.json").read_text())
val = json.loads(Path("/home/dev/src/krunkbots/docs/validation_results.json").read_text())
main_rs = Path("/home/dev/src/krunkbots/harness/src/main.rs").read_text()

val_ref = val["manifest"]["dataset_reference_path"]
sg_note = sg["references"]["scripted_proxy_reference"]["note"]
has_pin_flag = "--expected-reference-sha256" in main_rs

if not has_pin_flag:
    print(
        f"FAIL (defect confirmed): validation_results.json used '{val_ref}' "
        f"while skill_gap.json note says '{sg_note[:60]}...', and main.rs has no "
        f"--expected-reference-sha256 enforcement."
    )
    sys.exit(1)
print("PASS: main.rs enforces --expected-reference-sha256 when provided.")
