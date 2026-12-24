#!/usr/bin/env python3
"""Emit a machine-readable manifest of captured shards for the Drive upload seat.

Outputs:
  - manifest.jsonl (one JSON object per shard)
  - manifest_summary.json (aggregate counts, bytes, label breakdown, sha256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from capture_labels import ServerStateSnapshot, verify_shard_labels


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    shard_paths: List[Path],
    output_dir: Path,
    server_state: Optional[ServerStateSnapshot] = None,
    captured_at_utc: Optional[str] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = captured_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries: List[Dict[str, Any]] = []
    label_counts: Dict[str, int] = {}
    label_rows: Dict[str, int] = {}
    total_bytes = 0
    total_rows = 0
    eligible_shards = 0
    eligible_rows = 0
    human_only_shards = 0
    dropped_reported_total = 0
    dropped_missing_shards = 0

    for p in sorted(shard_paths):
        if not p.is_file():
            continue
        info = verify_shard_labels(p, server_state)
        size_bytes = p.stat().st_size
        digest = sha256_file(p)
        meta = info["meta"]
        label = info["label"]

        entry = {
            "path": str(p.resolve()),
            "filename": p.name,
            "size_bytes": size_bytes,
            "sha256": digest,
            "session_id": meta.get("session_id"),
            "lobby_id": meta.get("room_id"),
            "match_id": meta.get("match_id"),
            "round_id": meta.get("round_id"),
            "player_id": meta.get("player_id"),
            "label": label,
            "label_basis": info["label_basis"],
            "record_count": info["rows"],
            "schema_version": meta.get("schema_version"),
            "dropped_samples": info["dropped_samples"],
            "has_dropped_field": info["has_dropped_field"],
            "has_session_nonce": info["has_session_nonce"],
            "has_crypto_verified_true": info["has_crypto_verified_true"],
            "non_monotonic_t_ms": info["non_monotonic_t_ms"],
            "duplicate_input_seq": info["duplicate_input_seq"],
            "first_t_ms": info["first_t_ms"],
            "last_t_ms": info["last_t_ms"],
            "duration_ms": info["duration_ms"],
            "captured_at_utc": ts,
            "compile_eligible": info["compile_eligible"],
            "compile_reject_reason": info["compile_reject_reason"],
            "human_only_eligible": info["human_only_eligible"],
            "human_only_reject_reason": info["human_only_reject_reason"],
        }
        entries.append(entry)

        total_bytes += size_bytes
        total_rows += info["rows"]
        label_counts[label] = label_counts.get(label, 0) + 1
        label_rows[label] = label_rows.get(label, 0) + info["rows"]
        if info["compile_eligible"]:
            eligible_shards += 1
            eligible_rows += info["rows"]
        if info["human_only_eligible"]:
            human_only_shards += 1
        if info["has_dropped_field"] and isinstance(info["dropped_samples"], int) and info["dropped_samples"] >= 0:
            dropped_reported_total += info["dropped_samples"]
        else:
            dropped_missing_shards += 1

    manifest_path = output_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n")

    summary: Dict[str, Any] = {
        "manifest_schema_version": 1,
        "generated_at_utc": ts,
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "shard_count": len(entries),
        "total_bytes": total_bytes,
        "total_rows": total_rows,
        "compile_eligible_shards": eligible_shards,
        "compile_eligible_rows": eligible_rows,
        "human_only_eligible_shards": human_only_shards,
        "label_shard_counts": label_counts,
        "label_row_counts": label_rows,
        "dropped_samples_reported_total": dropped_reported_total,
        "dropped_samples_missing_shards": dropped_missing_shards,
    }
    if extra_meta:
        summary["extra"] = extra_meta

    summary_path = output_dir / "manifest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["summary_path"] = str(summary_path.resolve())
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Build machine-readable shard manifest")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing .jsonl or .jsonl.gz shards")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write manifest.jsonl and summary")
    p.add_argument("--server-state", type=Path, default=None, help="Optional JSON ServerStateSnapshot")
    args = p.parse_args()

    shards = sorted(list(args.input_dir.glob("*.jsonl")) + list(args.input_dir.glob("*.jsonl.gz")))
    state = ServerStateSnapshot.from_json_file(args.server_state) if args.server_state else None
    summary = build_manifest(shards, args.output_dir, server_state=state)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
