#!/usr/bin/env python3
"""Compile integrity-checked shards with the hardened CAP-11 compiler and emit stats."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from compile_dataset import compile_shards


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_from_manifest(
    manifest_path: Path,
    output_npz: Path,
    human_only: bool = False,
) -> Dict[str, Any]:
    eligible_paths: List[Path] = []
    skipped_shards: List[Dict[str, Any]] = []
    label_rows_eligible: Dict[str, int] = {}
    label_shards_eligible: Dict[str, int] = {}
    dropped_total = 0
    dropped_missing = 0
    raw_bytes = 0

    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            flag_key = "human_only_eligible" if human_only else "compile_eligible"
            reason_key = "human_only_reject_reason" if human_only else "compile_reject_reason"
            if entry.get(flag_key):
                eligible_paths.append(Path(entry["path"]))
                lbl = str(entry.get("label", "unverified"))
                label_rows_eligible[lbl] = label_rows_eligible.get(lbl, 0) + int(entry.get("record_count", 0))
                label_shards_eligible[lbl] = label_shards_eligible.get(lbl, 0) + 1
                raw_bytes += int(entry.get("size_bytes", 0))
                if entry.get("has_dropped_field") and isinstance(entry.get("dropped_samples"), int):
                    dropped_total += int(entry["dropped_samples"])
                else:
                    dropped_missing += 1
            else:
                skipped_shards.append(
                    {
                        "filename": entry.get("filename"),
                        "records": entry.get("record_count"),
                        "reason": entry.get(reason_key),
                    }
                )

    if not eligible_paths:
        raise ValueError(
            f"0 eligible shards in {manifest_path} for human_only={human_only} "
            f"({len(skipped_shards)} rejected)"
        )

    t0 = time.monotonic()
    meta = compile_shards(eligible_paths, output_npz, human_only=human_only)
    elapsed_s = max(time.monotonic() - t0, 1e-6)
    dataset_sha = sha256_file(output_npz)
    result = {
        "output_npz": str(output_npz.resolve()),
        "output_bytes": int(meta["output_bytes"]),
        "dataset_sha256": dataset_sha,
        "schema_version": int(meta["schema_version"]),
        "rows": int(meta["rows"]),
        "episodes": int(meta["episodes"]),
        "skipped_rows": int(meta["skipped_rows"]),
        "synthetic": bool(meta["synthetic"]),
        "human_only": human_only,
        "eligible_shards": len(eligible_paths),
        "rejected_shards": len(skipped_shards),
        "rejected_details": skipped_shards,
        "label_shard_counts": label_shards_eligible,
        "label_row_counts": label_rows_eligible,
        "dropped_samples_reported_total": dropped_total,
        "dropped_samples_missing_shards": dropped_missing,
        "raw_bytes": raw_bytes,
        "compile_elapsed_s": round(elapsed_s, 4),
        "compile_rows_per_sec": round(meta["rows"] / elapsed_s, 1),
    }
    report_path = output_npz.with_suffix(".report.json")
    report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["report_path"] = str(report_path.resolve())
    return result


def main() -> int:
    p = argparse.ArgumentParser(description="Compile KrunkNative shards listed in manifest.jsonl")
    p.add_argument("--manifest", type=Path, required=True, help="Path to manifest.jsonl")
    p.add_argument("--output", type=Path, required=True, help="Output .npz path (e.g. /var/tmp/krunk-data/...)")
    p.add_argument("--human-only", action="store_true", help="Enforce CAP-11 strict human-only mode")
    args = p.parse_args()

    res = build_from_manifest(args.manifest, args.output, human_only=args.human_only)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
