#!/usr/bin/env python3
"""PoC CAP-05: Demonstrate consumer-side gaps (read-only evidence).

Tests the real source files:
  - /home/dev/src/krunkbots/python/build_reference_from_shards.py
  - /home/dev/src/krunkbots/python/compile_dataset.py
  - /home/dev/src/krunkbots/harness/src/metrics.rs
"""
from __future__ import annotations

import re
from pathlib import Path

BUILD_REF = Path("/home/dev/src/krunkbots/python/build_reference_from_shards.py")
COMPILE_PY = Path("/home/dev/src/krunkbots/python/compile_dataset.py")
METRICS_RS = Path("/home/dev/src/krunkbots/harness/src/metrics.rs")


def main() -> int:
    defects: list[str] = []

    ref_src = BUILD_REF.read_text(encoding="utf-8")
    for desc, pat in [
        ("schema_version == 2 check", r"schema_version"),
        ("human_proof check", r"human_proof"),
        ("dropped_samples check", r"dropped_samples"),
        ("isfinite float check", r"isfinite"),
    ]:
        if not re.search(pat, ref_src):
            defects.append(f"build_reference_from_shards.py missing {desc}")
            print(f"FAIL: build_reference_from_shards.py missing {desc}")

    comp_src = COMPILE_PY.read_text(encoding="utf-8")
    for desc, pat in [
        ("dropped_samples inspection", r"dropped_samples"),
        ("input_seq deduplication", r"seen_seq|duplicate.*seq"),
        ("t_ms monotonicity check", r"t_ms.*<|prev_t_ms"),
        ("crypto_verified check in _is_verified_human", r"crypto_verified"),
        ("session_nonce check in _is_verified_human", r"session_nonce"),
    ]:
        if not re.search(pat, comp_src):
            defects.append(f"compile_dataset.py missing {desc}")
            print(f"FAIL: compile_dataset.py missing {desc}")

    met_src = METRICS_RS.read_text(encoding="utf-8")
    d_total_match = re.search(r"let d_total = .*?;", met_src, re.DOTALL)
    if d_total_match:
        expr = d_total_match.group(0)
        if not re.search(r"kill|damage|kd_ratio|hit|combat", expr, re.IGNORECASE):
            defects.append("metrics.rs MovementLikeness d_total contains zero combat terms (confirmed)")
            print("INFO: metrics.rs d_total has zero combat terms (disclosed via movement_likeness_includes_combat=false)")

    print(f"\nCAP-05 found {len(defects)} consumer-side/metric gap(s) (outside owned files; documented in report)")
    return 1 if defects else 0


if __name__ == "__main__":
    raise SystemExit(main())
