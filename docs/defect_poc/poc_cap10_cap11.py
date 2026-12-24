#!/usr/bin/env python3
"""Per-reason PoCs for CAP-10 (build_reference_from_shards.py) and CAP-11 (compile_dataset.py + trainer.py).

Each check returns PASS when the invalid shard is REJECTED (or unverified human claim is
NOT counted as real_human_rows), and FAIL if the bad shard slips through.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/home/dev/src/krunkbots")
PY = "/home/dev/.venvs/krunkbots/bin/python"
sys.path.insert(0, str(ROOT / "python"))

import compile_dataset as cd  # noqa: E402


def _base_row(tick: int, *, match_id: str = "m1", seq: int | None = None, t_ms: int | None = None, nonce: str = "nonce_abc12345") -> dict:
    return {
        "schema_version": 2,
        "tick": tick,
        "t_ms": (1000 + tick * 33) if t_ms is None else t_ms,
        "tick_rate_hz": 30,
        "client_dt_ms": 33.3333,
        "match_id": match_id,
        "round_id": "r1",
        "player_id": 1,
        "input_seq": (tick + 1) if seq is None else seq,
        "pos": [0.0, 0.0, 0.0],
        "vel": [0.0, 0.0, -50.0],
        "yaw": 0.0,
        "pitch": 0.0,
        "input_mask": 1,
        "on_ground": True,
        "is_human": True,
        "source": "server_auth",
        "synthetic": False,
        "dropped_samples": 0,
        "session_nonce": nonce,
        "human_proof": {
            "attested_env": True,
            "origin_verified": True,
            "crypto_verified": True,
            "session_nonce": nonce,
        },
    }


def _expect_reject(label: str, rows: list[dict], *, human_only: bool = True) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p = d / "shard.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        try:
            cd.compile_shards([p], d / "out.npz", human_only=human_only)
        except ValueError as exc:
            return True, f"rejected ({exc})"
        return False, "ACCEPTED invalid shard!"


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    # 1. Valid shard MUST be accepted (positive control)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p = d / "good.jsonl"
        p.write_text("\n".join(json.dumps(_base_row(t)) for t in range(3)) + "\n", encoding="utf-8")
        meta = cd.compile_shards([p], d / "good.npz", human_only=True)
        checks.append(("CAP11-CTRL-VALID", meta["rows"] == 3, f"rows={meta['rows']}"))

    # 2. Missing session_nonce
    r = _base_row(0)
    del r["session_nonce"]
    del r["human_proof"]["session_nonce"]
    ok, msg = _expect_reject("CAP11-NO-NONCE", [r])
    checks.append(("CAP11-NO-NONCE", ok, msg))

    # 3. crypto_verified == False
    r = _base_row(0)
    r["human_proof"]["crypto_verified"] = False
    ok, msg = _expect_reject("CAP11-CRYPTO-FALSE", [r])
    checks.append(("CAP11-CRYPTO-FALSE", ok, msg))

    # 4. Non-zero dropped_samples
    r = _base_row(0)
    r["dropped_samples"] = 12
    ok, msg = _expect_reject("CAP11-DROPPED-SAMPLES", [r])
    checks.append(("CAP11-DROPPED-SAMPLES", ok, msg))

    # 5. Non-monotonic t_ms
    r0 = _base_row(0, t_ms=2000)
    r1 = _base_row(1, t_ms=1500)
    ok, msg = _expect_reject("CAP11-NON-MONOTONIC-TMS", [r0, r1])
    checks.append(("CAP11-NON-MONOTONIC-TMS", ok, msg))

    # 6. Duplicate input_seq
    r0 = _base_row(0, seq=7)
    r1 = _base_row(1, seq=7)
    ok, msg = _expect_reject("CAP11-DUP-INPUT-SEQ", [r0, r1])
    checks.append(("CAP11-DUP-INPUT-SEQ", ok, msg))

    # 7. Mismatched human_proof.session_nonce vs row.session_nonce
    r = _base_row(0, nonce="nonce_aaa11111")
    r["human_proof"]["session_nonce"] = "nonce_bbb22222"
    ok, msg = _expect_reject("CAP11-NONCE-MISMATCH", [r])
    checks.append(("CAP11-NONCE-MISMATCH", ok, msg))

    # 8. Replayed session_nonce across two distinct match_ids
    r0 = _base_row(0, match_id="match_1", nonce="nonce_replay_99")
    r1 = _base_row(0, match_id="match_2", nonce="nonce_replay_99")
    ok, msg = _expect_reject("CAP11-NONCE-REPLAY", [r0, r1])
    checks.append(("CAP11-NONCE-REPLAY", ok, msg))

    # 9. CAP-10: build_reference_from_shards must NOT count unverified human claim as real_human_rows
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        shards = d / "shards"
        shards.mkdir()
        r = _base_row(0)
        r["human_proof"]["crypto_verified"] = False
        (shards / "unv.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
        out_ref = d / "ref.json"
        subprocess.run(
            [PY, str(ROOT / "python" / "build_reference_from_shards.py"), "--shards-dir", str(shards), "--output", str(out_ref)],
            check=True, capture_output=True, text=True,
        )
        ref = json.loads(out_ref.read_text(encoding="utf-8"))
        rh = ref["provenance"]["real_human_rows"]
        checks.append(("CAP10-NO-UNVERIFIED-HUMAN", rh == 0 and ref["provisional"] is True, f"real_human_rows={rh}, provisional={ref['provisional']}"))

    # 10. CAP-10: build_reference_from_shards rejects non-zero dropped_samples
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        shards = d / "shards"
        shards.mkdir()
        r = _base_row(0)
        r["dropped_samples"] = 5
        (shards / "drop.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [PY, str(ROOT / "python" / "build_reference_from_shards.py"), "--shards-dir", str(shards), "--output", str(d / "ref.json")],
            capture_output=True, text=True,
        )
        checks.append(("CAP10-REJECT-DROPPED", proc.returncode != 0, f"rc={proc.returncode}"))

    failed = 0
    for cid, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {cid}: {detail}")
        if not ok:
            failed += 1
    print(f"Summary: {len(checks) - failed}/{len(checks)} passed, {failed} failed")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
