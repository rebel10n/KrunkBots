#!/usr/bin/env python3
"""PoC CAP-02: Verify symlink/hardlink/TOCTOU/permission hardening on shard open.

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

    m_open = re.search(r"static void trace_open_if_needed\(.*?\n\}", bridge_src, re.DOTALL)
    b_open = m_open.group(0) if m_open else ""

    print("=== Check 1: v10_bridge.c trace_open_if_needed hardening ===")
    for desc, pat in [
        ("O_DIRECTORY | O_NOFOLLOW on shards_dir", r"O_DIRECTORY\s*\|\s*O_NOFOLLOW"),
        ("openat() for shard creation", r"\bopenat\s*\("),
        ("O_EXCL to refuse pre-existing file/collision", r"\bO_EXCL\b"),
        ("fstat regular-file & single-link check", r"S_ISREG.*st_nlink\s*==\s*1|st_nlink\s*!=\s*1"),
        ("0750 directory mode", r"mkdir\([^)]*0750"),
    ]:
        if not re.search(pat, b_open, re.DOTALL):
            failures.append(f"v10_bridge.c trace_open_if_needed missing {desc}")
            print(f"FAIL: missing {desc}")
        else:
            print(f"PASS: found {desc}")

    m_rs = re.search(r"fn open_shard\(.*?\n\}", rs_src, re.DOTALL)
    r_open = m_rs.group(0) if m_rs else ""

    print("\n=== Check 2: human_trace.rs open_shard hardening ===")
    for desc, pat in [
        ("uses OpenOptions instead of File::create", r"OpenOptions::new\(\)"),
        ("create_new(true) (O_EXCL)", r"create_new\(true\)"),
        ("O_NOFOLLOW flag", r"O_NOFOLLOW|0x20000"),
        ("0o640 file mode", r"0o640"),
        ("symlink/regular/nlink check on opened fd", r"is_file\(\)|nlink"),
    ]:
        if not re.search(pat, r_open, re.DOTALL):
            failures.append(f"human_trace.rs open_shard missing {desc}")
            print(f"FAIL: missing {desc}")
        else:
            print(f"PASS: found {desc}")

    if failures:
        print(f"\nCAP-02 FAILED ({len(failures)} defects):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nCAP-02 PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
