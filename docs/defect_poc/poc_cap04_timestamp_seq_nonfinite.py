#!/usr/bin/env python3
"""PoC CAP-04: Verify timestamp monotonicity, input_seq dedup, and full non-finite checks.

Reads the real source files:
  - /home/dev/src/KrunkNative/server/bridge/v10_bridge.c
  - /home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs
"""
from __future__ import annotations

import re
from pathlib import Path

BRIDGE = Path("/home/dev/src/KrunkNative/server/bridge/v10_bridge.c")
RS_TRACE = Path("/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs")


def main() -> int:
    failures: list[str] = []
    bridge_src = BRIDGE.read_text(encoding="utf-8")
    rs_src = RS_TRACE.read_text(encoding="utf-8")

    print("=== Check 1: v10_bridge.c monotonicity, dedup, and recon isfinite ===")
    for desc, pat in [
        ("trace_last_t_ms monotonicity clamp", r"trace_last_t_ms"),
        ("trace_last_seq dedup", r"trace_last_seq"),
        ("isfinite(aim/crouch/slide_ms) in trace_on_recon", r"isfinite\(\(double\)aim\).*isfinite\(\(double\)crouch\).*isfinite\(slide_ms\)"),
    ]:
        if not re.search(pat, bridge_src, re.DOTALL):
            failures.append(f"v10_bridge.c missing {desc}")
            print(f"FAIL: missing {desc}")
        else:
            print(f"PASS: found {desc}")

    print("\n=== Check 2: human_trace.rs monotonicity, dedup, and full is_finite ===")
    for desc, pat in [
        ("last_t_ms monotonicity clamp", r"last_t_ms:\s*Option<u64>"),
        ("last_seen_input_seq dedup", r"last_seen_input_seq:\s*Option<u32>"),
        ("crouch_val/slide_timer/aim_val/slowdown/air_time is_finite", r"crouch_val\.is_finite\(\).*slide_timer\.is_finite\(\).*aim_val\.is_finite\(\).*slowdown\.is_finite\(\).*air_time\.is_finite\(\)"),
    ]:
        if not re.search(pat, rs_src, re.DOTALL):
            failures.append(f"human_trace.rs missing {desc}")
            print(f"FAIL: missing {desc}")
        else:
            print(f"PASS: found {desc}")

    if failures:
        print(f"\nCAP-04 FAILED ({len(failures)} defects):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nCAP-04 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
