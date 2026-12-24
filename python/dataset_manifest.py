#!/usr/bin/env python3
"""Extend capture_manifest.py's manifest.jsonl schema for Drive upload, quarantine routing, and index tracking.

Consumes `manifest.jsonl` emitted by `/home/dev/src/krunkbots/python/capture_manifest.py`
and adds upload-pipeline fields without mutating the source manifest:
  - validation_verdict: "accepted_strict" | "accepted_structural" | "quarantined"
  - validation_reason: exact CAP-11 / CAP-04 rejection reason (or null)
  - server_build: producer build tag (e.g. "c11_v10_bridge_pre_fix", "c11_v10_bridge_hardened", "rust_kr_server")
  - canonical_name: <YYYYMMDDTHHMMSSZ>__<lobby_id>__<session_id>__<label>__<sha256_12>.jsonl[.gz]
  - upload_route: accepted/strict/... | accepted/unattested/... | quarantine/<reason_code>/...
  - dataset_sha256: content-addressed SHA-256 of compiled .npz (null for quarantined shards)
  - expected_reference_sha256: pinned reference digest (default 91b3c0fab2aedd04 against docs/skill_gap.json)

Also maintains `<data_root>/manifest/index.json` (manifest of manifests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

UPLOAD_MANIFEST_SCHEMA_VERSION = 1
INDEX_SCHEMA_VERSION = 1
DEFAULT_DATA_ROOT = Path("/var/tmp/krunk-data")
DEFAULT_EXPECTED_REFERENCE_SHA256 = "91b3c0fab2aedd04"

SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

VERDICT_ACCEPTED_STRICT = "accepted_strict"
VERDICT_ACCEPTED_STRUCTURAL = "accepted_structural"
VERDICT_QUARANTINED = "quarantined"

REQUIRED_BASE_FIELDS = (
    "path",
    "filename",
    "size_bytes",
    "sha256",
    "session_id",
    "lobby_id",
    "player_id",
    "label",
    "record_count",
    "compile_eligible",
    "human_only_eligible",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def sanitize_slug(value: Any, fallback: str = "unknown") -> str:
    raw = str(value or "").strip()
    cleaned = SAFE_SLUG_RE.sub("-", raw).strip("-_")
    return cleaned[:48] if cleaned else fallback


def ms_to_utc_parts(first_t_ms: Optional[int], fallback_iso: Optional[str]) -> Tuple[str, str, str]:
    if isinstance(first_t_ms, (int, float)) and not isinstance(first_t_ms, bool) and first_t_ms > 0:
        dt = datetime.fromtimestamp(first_t_ms / 1000.0, tz=timezone.utc)
    elif fallback_iso:
        dt = datetime.strptime(fallback_iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    else:
        dt = datetime.now(timezone.utc)
    return (
        dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        dt.strftime("%Y%m%dT%H%M%SZ"),
        dt.strftime("%Y-%m-%d"),
    )


def infer_server_build(entry: Dict[str, Any], override: Optional[str] = None) -> str:
    if override:
        return override
    if entry.get("server_build"):
        return str(entry["server_build"])
    basis = entry.get("label_basis") or []
    if any("pre_fix_bridge" in str(b) for b in basis):
        return "c11_v10_bridge_pre_fix"
    if entry.get("has_session_nonce") and entry.get("has_crypto_verified_true") and entry.get("has_dropped_field"):
        return "c11_v10_bridge_hardened"
    if not entry.get("has_dropped_field") and not entry.get("has_session_nonce"):
        return "c11_v10_bridge_pre_fix"
    return "unknown_server_build"


def primary_reject_code(reason: Optional[str]) -> str:
    if not reason:
        return "unknown_reject"
    first = reason.split(";", 1)[0].strip()
    code = first.split("(", 1)[0].strip()
    return sanitize_slug(code, "unknown_reject")


def classify_verdict(entry: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    if entry.get("human_only_eligible") is True:
        return VERDICT_ACCEPTED_STRICT, None
    if entry.get("compile_eligible") is True:
        reason = entry.get("human_only_reject_reason") or "not_human_only_eligible"
        return VERDICT_ACCEPTED_STRUCTURAL, str(reason)
    compile_reason = entry.get("compile_reject_reason")
    human_reason = entry.get("human_only_reject_reason")
    reason = compile_reason or human_reason or "compile_rejected"
    return VERDICT_QUARANTINED, str(reason)


def enrich_shard_entry(
    entry: Dict[str, Any],
    dataset_sha256: Optional[str] = None,
    server_build: Optional[str] = None,
    expected_reference_sha256: str = DEFAULT_EXPECTED_REFERENCE_SHA256,
) -> Dict[str, Any]:
    missing = [k for k in REQUIRED_BASE_FIELDS if k not in entry]
    if missing:
        raise ValueError(f"Manifest entry missing required fields: {missing}")
    if not HEX64_RE.match(str(entry["sha256"])):
        raise ValueError(f"Invalid sha256 in manifest entry: {entry.get('sha256')!r}")

    verdict, reason = classify_verdict(entry)
    build_tag = infer_server_build(entry, override=server_build)
    iso_utc, compact_utc, date_dir = ms_to_utc_parts(
        entry.get("first_t_ms"), entry.get("captured_at_utc")
    )
    fn = str(entry["filename"])
    ext = ".jsonl.gz" if fn.endswith(".jsonl.gz") else ".jsonl"
    canonical_name = (
        f"{compact_utc}__{sanitize_slug(entry.get('lobby_id'), 'lobby')}"
        f"__{sanitize_slug(entry.get('session_id'), 'session')}"
        f"__{sanitize_slug(entry.get('label'), 'unverified')}"
        f"__{str(entry['sha256'])[:12]}{ext}"
    )

    if verdict == VERDICT_ACCEPTED_STRICT:
        upload_route = f"accepted/strict/{date_dir}/{canonical_name}"
        linked_ds = dataset_sha256
    elif verdict == VERDICT_ACCEPTED_STRUCTURAL:
        upload_route = f"accepted/unattested/{date_dir}/{canonical_name}"
        linked_ds = dataset_sha256
    else:
        rcode = primary_reject_code(entry.get("compile_reject_reason") or reason)
        upload_route = f"quarantine/{rcode}/{date_dir}/{canonical_name}"
        linked_ds = None

    enriched = dict(entry)
    enriched.update(
        {
            "capture_time": iso_utc,
            "canonical_name": canonical_name,
            "validation_verdict": verdict,
            "validation_reason": reason,
            "server_build": build_tag,
            "upload_route": upload_route,
            "dataset_sha256": linked_ds,
            "expected_reference_sha256": expected_reference_sha256,
        }
    )
    return enriched


def build_upload_manifest(
    source_manifest_jsonl: Path,
    data_root: Path,
    dataset_npz: Optional[Path] = None,
    server_build: Optional[str] = None,
    expected_reference_sha256: str = DEFAULT_EXPECTED_REFERENCE_SHA256,
    output_jsonl: Optional[Path] = None,
    update_index: bool = True,
) -> Dict[str, Any]:
    data_root = data_root.resolve()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    dataset_sha256: Optional[str] = None
    dataset_artifact: Optional[Dict[str, Any]] = None
    if dataset_npz is not None:
        dataset_sha256 = sha256_file(dataset_npz)
        staged_npz = data_root / "datasets" / dataset_sha256 / "dataset.npz"
        staged_npz.parent.mkdir(parents=True, exist_ok=True)
        if dataset_npz.resolve() != staged_npz.resolve():
            if not staged_npz.exists() or sha256_file(staged_npz) != dataset_sha256:
                shutil.copy2(dataset_npz, staged_npz)
        dataset_artifact = {
            "path": str(staged_npz),
            "remote_rel": f"datasets/{dataset_sha256}/dataset.npz",
            "size_bytes": staged_npz.stat().st_size,
            "sha256": dataset_sha256,
            "source_npz": str(dataset_npz.resolve()),
            "expected_reference_sha256": expected_reference_sha256,
        }

    enriched_rows: List[Dict[str, Any]] = []
    with open(source_manifest_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            enriched_rows.append(
                enrich_shard_entry(
                    raw,
                    dataset_sha256=dataset_sha256,
                    server_build=server_build,
                    expected_reference_sha256=expected_reference_sha256,
                )
            )

    if not enriched_rows:
        raise ValueError(f"Source manifest is empty: {source_manifest_jsonl}")

    enriched_rows.sort(
        key=lambda r: (r["capture_time"], str(r.get("lobby_id")), str(r.get("session_id")), r["sha256"])
    )

    out_path = output_jsonl or (source_manifest_jsonl.parent / "upload_manifest.jsonl")
    atomic_write_jsonl(out_path, enriched_rows)
    out_sha = sha256_file(out_path)

    verdict_shards: Dict[str, int] = {
        VERDICT_ACCEPTED_STRICT: 0,
        VERDICT_ACCEPTED_STRUCTURAL: 0,
        VERDICT_QUARANTINED: 0,
    }
    verdict_rows: Dict[str, int] = {
        VERDICT_ACCEPTED_STRICT: 0,
        VERDICT_ACCEPTED_STRUCTURAL: 0,
        VERDICT_QUARANTINED: 0,
    }
    verdict_bytes: Dict[str, int] = {
        VERDICT_ACCEPTED_STRICT: 0,
        VERDICT_ACCEPTED_STRUCTURAL: 0,
        VERDICT_QUARANTINED: 0,
    }
    server_builds: Dict[str, int] = {}
    quarantine_reasons: Dict[str, int] = {}

    for r in enriched_rows:
        v = r["validation_verdict"]
        verdict_shards[v] = verdict_shards.get(v, 0) + 1
        verdict_rows[v] = verdict_rows.get(v, 0) + int(r["record_count"])
        verdict_bytes[v] = verdict_bytes.get(v, 0) + int(r["size_bytes"])
        sb = r["server_build"]
        server_builds[sb] = server_builds.get(sb, 0) + 1
        if v == VERDICT_QUARANTINED:
            code = primary_reject_code(r.get("compile_reject_reason") or r.get("validation_reason"))
            quarantine_reasons[code] = quarantine_reasons.get(code, 0) + 1

    total_rows = sum(verdict_rows.values())
    quarantined_row_pct = (
        round(100.0 * verdict_rows[VERDICT_QUARANTINED] / total_rows, 2) if total_rows > 0 else 0.0
    )

    summary: Dict[str, Any] = {
        "upload_manifest_schema_version": UPLOAD_MANIFEST_SCHEMA_VERSION,
        "generated_at_utc": now_utc,
        "data_root": str(data_root),
        "source_manifest_path": str(source_manifest_jsonl.resolve()),
        "source_manifest_sha256": sha256_file(source_manifest_jsonl),
        "upload_manifest_path": str(out_path.resolve()),
        "upload_manifest_sha256": out_sha,
        "shard_count": len(enriched_rows),
        "total_bytes": sum(verdict_bytes.values()),
        "total_rows": total_rows,
        "verdict_shard_counts": verdict_shards,
        "verdict_row_counts": verdict_rows,
        "verdict_byte_counts": verdict_bytes,
        "quarantined_row_pct": quarantined_row_pct,
        "quarantine_reason_counts": quarantine_reasons,
        "server_build_counts": server_builds,
        "dataset_sha256": dataset_sha256,
        "dataset_artifact": dataset_artifact,
        "expected_reference_sha256": expected_reference_sha256,
    }

    summary_path = out_path.with_suffix(".summary.json")
    atomic_write_json(summary_path, summary)
    summary["summary_path"] = str(summary_path.resolve())

    if dataset_sha256 is not None:
        ds_summary = data_root / "datasets" / dataset_sha256 / "manifest_summary.json"
        atomic_write_json(ds_summary, summary)

    if update_index:
        update_manifest_index(data_root, summary)

    return summary


def update_manifest_index(data_root: Path, summary: Dict[str, Any]) -> Path:
    index_path = data_root / "manifest" / "index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        index_data = {
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "data_root": str(data_root.resolve()),
            "updated_utc": summary["generated_at_utc"],
            "batches": [],
        }

    entry = {
        "upload_manifest_path": summary["upload_manifest_path"],
        "upload_manifest_sha256": summary["upload_manifest_sha256"],
        "source_manifest_path": summary["source_manifest_path"],
        "source_manifest_sha256": summary["source_manifest_sha256"],
        "dataset_sha256": summary["dataset_sha256"],
        "expected_reference_sha256": summary["expected_reference_sha256"],
        "shard_count": summary["shard_count"],
        "total_bytes": summary["total_bytes"],
        "total_rows": summary["total_rows"],
        "verdict_shard_counts": summary["verdict_shard_counts"],
        "verdict_row_counts": summary["verdict_row_counts"],
        "quarantined_row_pct": summary["quarantined_row_pct"],
        "server_build_counts": summary["server_build_counts"],
        "generated_at_utc": summary["generated_at_utc"],
    }

    existing = [
        b for b in index_data.get("batches", [])
        if b.get("upload_manifest_path") != entry["upload_manifest_path"]
        and b.get("upload_manifest_sha256") != entry["upload_manifest_sha256"]
    ]
    existing.append(entry)
    existing.sort(key=lambda b: (b["generated_at_utc"], b["upload_manifest_path"]))
    index_data["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index_data["batches"] = existing
    atomic_write_json(index_path, index_data)
    return index_path


def main() -> int:
    p = argparse.ArgumentParser(
        description="Enrich capture_manifest.py manifest.jsonl with validation verdicts, routes, and dataset SHA-256"
    )
    p.add_argument("--manifest", type=Path, required=True, help="Input manifest.jsonl from capture_manifest.py")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--dataset-npz", type=Path, default=None, help="Compiled .npz dataset to content-address")
    p.add_argument("--server-build", type=str, default=None, help="Explicit server build override")
    p.add_argument(
        "--expected-reference-sha256",
        type=str,
        default=DEFAULT_EXPECTED_REFERENCE_SHA256,
        help="Pinned reference digest against docs/skill_gap.json",
    )
    p.add_argument("--output", type=Path, default=None, help="Output enriched upload_manifest.jsonl path")
    p.add_argument("--no-index", action="store_true")
    args = p.parse_args()

    summary = build_upload_manifest(
        source_manifest_jsonl=args.manifest,
        data_root=args.data_root,
        dataset_npz=args.dataset_npz,
        server_build=args.server_build,
        expected_reference_sha256=args.expected_reference_sha256,
        output_jsonl=args.output,
        update_index=not args.no_index,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
