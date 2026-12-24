#!/usr/bin/env python3
"""PoC CAP-03: Verify dropped-sample persistence, global disk cap, and write-error handling.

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

    m_close = re.search(r"static void trace_close_session\(V10Session \*s\)\s*\{.*?\n\}", bridge_src, re.DOTALL)
    b_close = m_close.group(0) if m_close else ""
    print("=== Check 1: v10_bridge.c disk cap, sticky error flag, dropped_samples in shard ===")
    for desc, pat, text in [
        ("TRACE_MAX_TOTAL_BYTES global cap", r"TRACE_MAX_TOTAL_BYTES", bridge_src),
        ("sticky trace_failed flag", r"trace_failed", bridge_src),
        ("dropped_samples field written into JSONL", r'\\"dropped_samples\\"', bridge_src),
        ("trace_dropped logged in trace_close_session", r"trace_dropped", b_close),
    ]:
        if not re.search(pat, text, re.DOTALL):
            failures.append(f"v10_bridge.c missing {desc}")
            print(f"FAIL: missing {desc}")
        else:
            print(f"PASS: found {desc}")

    print("\n=== Check 2: human_trace.rs session cap, error accounting, dropped_samples in shard ===")
    for desc, pat in [
        ("TRACE_MAX_SESSION_BYTES cap", r"TRACE_MAX_SESSION_BYTES"),
        ("dropped_samples field written into JSONL", r'\\"dropped_samples\\"'),
        ("write_all error increments dropped", r"write_all\(line\.as_bytes\(\)\).*?Err\(e\)\s*=>\s*\{.*?dropped\.fetch_add"),
        ("gzip exit status checked", r"status\.success\(\)"),
        ("0o750 dir mode in new_with_attestation", r"0o750"),
    ]:
        if not re.search(pat, rs_src, re.DOTALL):
            failures.append(f"human_trace.rs missing {desc}")
            print(f"FAIL: missing {desc}")
        else:
            print(f"PASS: found {desc}")

    if failures:
        print(f"\nCAP-03 FAILED ({len(failures)} defects):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nCAP-03 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
