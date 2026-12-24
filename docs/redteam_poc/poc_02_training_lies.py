#!/usr/bin/env python3
"""PoC 02: Prove training pipeline provenance spoofing, schema bypass, and empty-shard handling.

Runs strictly under /home/dev/.cache/krunkbots/redteam/ and cleans up its temp directory.
"""
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

TMP = Path("/home/dev/.cache/krunkbots/redteam/poc02")
PYTHON = sys.executable
COMPILER = "/home/dev/src/krunkbots/python/compile_dataset.py"
TRAINER = "/home/dev/src/krunkbots/python/trainer.py"


def main() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    try:
        # 1. compile_dataset.py accepts schema_version=999, missing fields, and NaN floats
        bad_shard = TMP / "bad_shard.jsonl"
        bad_shard.write_text(
            json.dumps({"schema_version": 999, "is_human": True, "pos": [float("nan"), 0.0, 0.0]}) + "\n"
            + json.dumps({}) + "\n"
        )
        bad_npz = TMP / "bad.npz"
        r1 = subprocess.run(
            [PYTHON, COMPILER, "--input", str(bad_shard), "--output", str(bad_npz)],
            capture_output=True, text=True
        )
        print("=== 1. compile_dataset.py on schema_version=999 + empty {} + NaN ===")
        print(f"exit={r1.returncode} stdout={r1.stdout.strip()} stderr={r1.stderr.strip()}")
        if bad_npz.exists():
            d = np.load(bad_npz, allow_pickle=False)
            print(f"compiled rows={len(d['tick'])} pos_has_nan={bool(np.isnan(d['pos']).any())} meta={d['metadata_json'].item()}")

        # 2. compile_dataset.py with --human-only passes a forged shard claiming is_human=true
        human_npz = TMP / "forged_human.npz"
        forged_shard = TMP / "forged.jsonl"
        forged_shard.write_text(
            json.dumps({"schema_version": 2, "is_human": True, "synthetic": False, "source": "server_auth"}) + "\n"
        )
        r2 = subprocess.run(
            [PYTHON, COMPILER, "--input", str(forged_shard), "--output", str(human_npz), "--human-only"],
            capture_output=True, text=True
        )
        print("\n=== 2. compile_dataset.py --human-only on forged 1-row shard ===")
        print(f"exit={r2.returncode} stdout={r2.stdout.strip()}")
        if human_npz.exists():
            d2 = np.load(human_npz, allow_pickle=False)
            print(f"meta={d2['metadata_json'].item()}")

        # 3. trainer.py --provenance-tag overrides provenance on a synthetic dataset
        syn_shard = TMP / "syn.jsonl"
        rows = []
        for t in range(16):
            rows.append(json.dumps({
                "schema_version": 2, "match_id": "m1", "round_id": "r1", "player_id": 1,
                "tick": t, "t_ms": t * 33, "client_dt_ms": 33.333,
                "pos": [float(t), 0.0, 0.0], "vel": [10.0, 0.0, 0.0],
                "yaw": 0.0, "pitch": 0.0, "input_mask": 1, "on_ground": True,
                "is_human": False, "synthetic": True, "source": "scripted_proxy"
            }))
        syn_shard.write_text("\n".join(rows) + "\n")
        out_dir = TMP / "spoof_out"
        r3 = subprocess.run(
            [
                PYTHON, TRAINER,
                "--dataset", str(syn_shard),
                "--output-dir", str(out_dir),
                "--bc-epochs", "1",
                "--refine-mode", "none",
                "--provenance-tag", "[PROV] server_auth_human_verified",
            ],
            capture_output=True, text=True
        )
        print("\n=== 3. trainer.py --provenance-tag spoof on synthetic=True dataset ===")
        print(f"exit={r3.returncode}")
        for line in r3.stdout.splitlines():
            if "[init]" in line or "[bc]" in line or "[export]" in line:
                print(" ", line)
        if (out_dir / "metrics.csv").exists():
            print("  metrics.csv:", (out_dir / "metrics.csv").read_text().strip())

        # 4. Zero-row .npz handling in trainer.py
        empty_npz = TMP / "empty.npz"
        np.savez_compressed(
            empty_npz,
            episode_starts=np.array([], dtype=np.int64),
            episode_lengths=np.array([], dtype=np.int64),
            pos=np.zeros((0, 3), dtype=np.float32),
            vel=np.zeros((0, 3), dtype=np.float32),
            yaw=np.zeros((0,), dtype=np.float32),
            pitch=np.zeros((0,), dtype=np.float32),
            input_mask=np.zeros((0,), dtype=np.uint16),
            on_ground=np.zeros((0,), dtype=np.bool_),
            crouch_val=np.zeros((0,), dtype=np.float32),
            slide_timer=np.zeros((0,), dtype=np.float32),
            hp=np.zeros((0,), dtype=np.int16),
            client_dt_ms=np.zeros((0,), dtype=np.float32),
            jump_occurred=np.zeros((0,), dtype=np.bool_),
            metadata_json=np.array(json.dumps({"schema_version": 2, "synthetic": False, "human_only_filter": True})),
        )
        r4 = subprocess.run(
            [PYTHON, TRAINER, "--dataset", str(empty_npz), "--output-dir", str(TMP / "empty_out"), "--bc-epochs", "1", "--refine-mode", "none"],
            capture_output=True, text=True
        )
        print("\n=== 4. trainer.py on 0-row .npz ===")
        print(f"exit={r4.returncode} stderr_last={(r4.stderr.strip().splitlines() or [''])[-1]}")

        # 5. Export metadata mismatch: policy_weights.json has fixture_only_not_trained=true, .krbot has NO flag
        wj = out_dir / "policy_weights.json"
        wb = out_dir / "policy_weights.krbot"
        if wj.exists() and wb.exists():
            meta_j = json.loads(wj.read_text())
            raw_b = wb.read_bytes()
            print("\n=== 5. Export parity/metadata gap ===")
            print(f"policy_weights.json: schema={meta_j['schema']} fixture_only_not_trained={meta_j['fixture_only_not_trained']}")
            print(f"policy_weights.krbot: bytes={len(raw_b)} magic={raw_b[:8]!r} header_only_no_flags=True")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
