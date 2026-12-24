#!/usr/bin/env python3
"""
PoC verifier for MEM-09 and MEM-10 in /home/dev/src/KrunkRust.

MEM-09: engine/kr-server/src/simbots.rs:1066
  Unbounded static NavGraph CACHE with no size cap, no eviction policy, and
  no live cache metrics (size / hits / misses / evictions).

MEM-10: engine/kr-server/src/human_trace.rs:524 (previously cited at :450)
  input_seq == 0 bypasses duplicate-sequence filtering because the check is
  gated on `player.last_input_seq > 0`, allowing replayed/forged seq=0 packets
  to enter the human trajectory dataset.

This script checks both source invariants and compiles/runs a standalone Rust
unit/integration probe against kr-server using CARGO_TARGET_DIR under
/var/tmp/krunk-data/krunk-memdefect-target (never /tmp or /home/dev).

Exit code 0 when both defects are fixed; exit code 1 when either reproduces.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

KR_ROOT = Path("/home/dev/src/KrunkRust")
SIMBOTS = KR_ROOT / "engine/kr-server/src/simbots.rs"
HUMAN_TRACE = KR_ROOT / "engine/kr-server/src/human_trace.rs"
CARGO_TARGET = Path(
    os.environ.get("CARGO_TARGET_DIR", "/var/tmp/krunk-data/krunk-memdefect-target")
)


def check_mem09() -> list[str]:
    failures: list[str] = []
    src = SIMBOTS.read_text(encoding="utf-8")

    if "NAVGRAPH_CACHE_MAX_ENTRIES" not in src:
        failures.append(
            "MEM-09 [simbots.rs]: missing NAVGRAPH_CACHE_MAX_ENTRIES bound constant"
        )

    if "navgraph_cache_stats" not in src:
        failures.append(
            "MEM-09 [simbots.rs]: missing navgraph_cache_stats() metric getter"
        )

    m = re.search(
        r"pub fn get_or_build_navgraph\(.*?\n(.*?)\n\}\s*\n/// Convenience wrapper",
        src,
        re.DOTALL,
    )
    if not m:
        failures.append("MEM-09 [simbots.rs]: could not locate get_or_build_navgraph body")
    else:
        body = m.group(1)
        if "swap_remove" not in body and "evict" not in body.lower():
            failures.append(
                "MEM-09 [simbots.rs]: get_or_build_navgraph pushes to static CACHE with no eviction"
            )
        if "evictions" not in body.lower() and "EVICTIONS" not in body:
            failures.append(
                "MEM-09 [simbots.rs]: get_or_build_navgraph does not increment an eviction counter"
            )

    return failures


def check_mem10() -> list[str]:
    failures: list[str] = []
    src = HUMAN_TRACE.read_text(encoding="utf-8")

    if re.search(
        r"if\s+player\.last_input_seq\s*>\s*0\s*&&\s*st\.last_seen_input_seq\s*==\s*Some\(player\.last_input_seq\)",
        src,
    ):
        failures.append(
            "MEM-10 [human_trace.rs]: dedup is still gated by `player.last_input_seq > 0`, "
            "allowing seq=0 replays to bypass replay protection"
        )

    if not re.search(r"if\s+player\.last_input_seq\s*==\s*0\s*\{", src):
        failures.append(
            "MEM-10 [human_trace.rs]: missing explicit rejection of input_seq == 0"
        )

    return failures


def run_runtime_tests() -> list[str]:
    failures: list[str] = []
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(CARGO_TARGET)
    env["CARGO_BUILD_JOBS"] = "8"

    for test_filter, label in [
        ("simbots::tests::navgraph_cache_bounded_lru_and_metrics", "MEM-09 runtime LRU flood test"),
        ("human_trace::tests::mem10_rejects_zero_and_duplicate_input_seq", "MEM-10 runtime seq=0 replay test"),
    ]:
        cmd = [
            "cargo",
            "test",
            "-p",
            "kr-server",
            "--lib",
            test_filter,
            "--",
            "--exact",
            "--nocapture",
        ]
        res = subprocess.run(
            cmd,
            cwd=str(KR_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            failures.append(f"{label} failed (rc={res.returncode})")
        else:
            out = res.stdout + res.stderr
            if "running 0 tests" in out:
                failures.append(f"{label} did not run (0 tests matched '{test_filter}')")
    return failures


def main() -> int:
    run_cargo = "--static-only" not in sys.argv
    failures = []
    failures.extend(check_mem09())
    failures.extend(check_mem10())
    if run_cargo and not failures:
        failures.extend(run_runtime_tests())

    if failures:
        print(f"FAIL ({len(failures)} findings):")
        for f in failures:
            print(f"  - {f}")
        return 1

    mode = "static+runtime" if run_cargo else "static-only"
    print(f"PASS ({mode}): MEM-09 and MEM-10 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
