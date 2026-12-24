#!/usr/bin/env python3
"""PoC CAP-01: Verify human_proof authenticity metadata and replayability.

Reads the real source files:
  - /home/dev/src/KrunkNative/server/bridge/v10_bridge.c
  - /home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs
  - /home/dev/src/krunkbots/python/compile_dataset.py

Checks:
  1. v10_bridge.c emits crypto_verified:false, attestation_kind, and session_nonce in human_proof.
  2. human_trace.rs does NOT hardcode origin_verified = self.is_human without verifying Origin.
  3. Demonstrates that a replayed/forged human_proof JSON object still passes compile_dataset.py --human-only.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

BRIDGE = Path("/home/dev/src/KrunkNative/server/bridge/v10_bridge.c")
RS_TRACE = Path("/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs")
COMPILE_PY = Path("/home/dev/src/krunkbots/python/compile_dataset.py")


def _load_is_verified_human():
    """Load _is_verified_human from compile_dataset.py without requiring numpy."""
    import ast
    src = COMPILE_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(COMPILE_PY))
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_is_verified_human")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict = {"Dict": dict, "Any": object}
    exec(compile(mod, str(COMPILE_PY), "exec"), ns)
    return ns["_is_verified_human"]


def main() -> int:
    failures: list[str] = []
    bridge_src = BRIDGE.read_text(encoding="utf-8")
    rs_src = RS_TRACE.read_text(encoding="utf-8")

    print("=== Check 1: v10_bridge.c human_proof binding & honest crypto_verified flag ===")
    for needle in ('"crypto_verified\\":false', '"attestation_kind\\":\\"origin_header_only\\"', '"session_nonce\\"'):
        if needle not in bridge_src:
            failures.append(f"v10_bridge.c missing {needle} in human_proof")
            print(f"FAIL: missing {needle}")
        else:
            print(f"PASS: found {needle}")

    print("\n=== Check 2: human_trace.rs must NOT lie about origin_verified ===")
    bad_pattern = re.search(
        r'origin_verified.*?s\.is_human,\s*s\.is_human',
        rs_src,
        re.DOTALL,
    )
    if bad_pattern:
        failures.append("human_trace.rs sets human_proof.origin_verified = s.is_human without verifying Origin")
        print("FAIL: human_trace.rs hardcodes origin_verified = s.is_human")
    else:
        print("PASS: human_trace.rs does not equate origin_verified with env-only s.is_human")

    for needle in ('"crypto_verified\\":false', '"attestation_kind\\"', '"session_nonce\\"'):
        if needle not in rs_src:
            failures.append(f"human_trace.rs missing {needle} in human_proof")
            print(f"FAIL: human_trace.rs missing {needle}")
        else:
            print(f"PASS: human_trace.rs found {needle}")

    print("\n=== Check 3 (Residual Limit Demo): forged/replayed human_proof passes compile_dataset.py ===")
    forged_row = {
        "schema_version": 2,
        "tick": 0,
        "t_ms": 1700000000000,
        "tick_rate_hz": 30,
        "send_rate_hz": 20,
        "client_dt_ms": 33.3333,
        "match_id": "SYNTH_REPLAY_1",
        "room_id": "VA:1",
        "round_id": "round-1",
        "map_index": 0,
        "map_name": "map-0",
        "player_id": 1,
        "session_id": "forged-sid",
        "is_human": True,
        "source": "server_auth",
        "synthetic": False,
        "human_proof": {
            "attested_env": True,
            "origin_verified": True,
            "source": "server_auth",
            "synthetic": False,
        },
        "pos": [0.0, 0.0, 0.0],
        "vel": [0.0, 0.0, 0.0],
        "yaw": 0.0,
        "pitch": 0.0,
        "input_mask": 0,
        "on_ground": True,
    }
    is_verified_human = _load_is_verified_human()
    accepted = is_verified_human(forged_row)
    print(
        f"RESIDUAL: compile_dataset._is_verified_human(forged_row) returned {accepted!r} "
        f"(no cryptographic signature, no session/nonce/timestamp/shard-hash binding)"
    )

    if failures:
        print(f"\nCAP-01 FAILED ({len(failures)} defects):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nCAP-01 PASSED (source defects fixed; residual replay limit documented above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
