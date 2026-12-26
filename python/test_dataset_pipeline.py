#!/usr/bin/env python3
"""Unit tests for KrunkBots manifest extension, quarantine routing, resumable upload, and cleanup."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from capture_manifest import build_manifest
from dataset_manifest import (
    VERDICT_ACCEPTED_STRICT,
    VERDICT_ACCEPTED_STRUCTURAL,
    VERDICT_QUARANTINED,
    build_upload_manifest,
)
try:
    import upload_dataset
    from upload_dataset import (
        LocalTargetBackend,
        RateLimiter,
        UploadStateStore,
        cleanup_verified_local,
        collect_upload_items_from_jsonl,
        upload_object,
    )
    _HAS_UPLOAD_DATASET = True
except ImportError:
    upload_dataset = None  # type: ignore[assignment]
    LocalTargetBackend = object  # type: ignore[assignment,misc]
    _HAS_UPLOAD_DATASET = False

_UPLOAD_SKIP_REASON = (
    "python/upload_dataset.py is intentionally untracked (personal email in .gitignore)"
)


def write_jsonl_shard(
    path: Path,
    t_ms: int,
    lobby_id: str,
    session_id: str,
    rows: int,
    attested: bool,
    dup_seq: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(rows):
            seq = 1 if (dup_seq and i > 0) else (i + 1)
            rec = {
                "schema_version": 2,
                "tick": i,
                "t_ms": t_ms + i * 33,
                "tick_rate_hz": 30,
                "client_dt_ms": 33.3333,
                "match_id": f"{lobby_id}_{t_ms}",
                "room_id": lobby_id,
                "round_id": "round-1",
                "map_index": 0,
                "map_name": "Burg",
                "player_id": 1500,
                "session_id": session_id,
                "is_human": True,
                "source": "server_auth",
                "synthetic": False,
                "pos": [1.0 + i * 0.1, 0.0, 2.0],
                "vel": [10.0, 0.0, 0.0],
                "yaw": 0.5,
                "pitch": 0.0,
                "input_seq": seq,
                "move_dir": 0,
                "input_mask": 1,
                "on_ground": True,
                "did_jump": False,
            }
            if attested:
                rec["dropped_samples"] = 0
                rec["crypto_verified"] = True
                rec["session_nonce"] = f"nonce-{session_id}-12345678"
                rec["human_proof"] = {
                    "attested_env": True,
                    "origin_verified": True,
                    "crypto_verified": True,
                    "session_nonce": f"nonce-{session_id}-12345678",
                }
            fh.write(json.dumps(rec) + "\n")


class FlakyLocalBackend(LocalTargetBackend):
    def __init__(self, target_dir: Path, fail_times: int = 2) -> None:
        super().__init__(target_dir)
        self.remaining_failures = fail_times

    def put_chunk(self, remote_rel: str, chunk_idx: int, data: bytes, chunk_sha256: str) -> str:
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise RuntimeError("429 Too Many Requests (simulated)")
        return super().put_chunk(remote_rel, chunk_idx, data, chunk_sha256)


@unittest.skipUnless(_HAS_UPLOAD_DATASET, _UPLOAD_SKIP_REASON)
class DatasetPipelineTests(unittest.TestCase):
    def test_verdict_routing_resume_idempotency_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="krunk-pipe-test-") as td:
            root = Path(td) / "data"
            raw_dir = root / "raw"
            s_strict = raw_dir / "strict.jsonl"
            s_unattested = raw_dir / "unattested.jsonl"
            s_dup = raw_dir / "dup.jsonl"
            write_jsonl_shard(s_strict, 1798094000000, "VA:s1", "sess-strict", 25, attested=True, dup_seq=False)
            write_jsonl_shard(s_unattested, 1798094100000, "VA:u1", "sess-unatt", 25, attested=False, dup_seq=False)
            write_jsonl_shard(s_dup, 1798094200000, "VA:q1", "sess-dup", 25, attested=False, dup_seq=True)

            # 1. Build base manifest using capture_manifest.py
            base_summary = build_manifest([s_strict, s_unattested, s_dup], root / "manifest")
            base_manifest = Path(base_summary["manifest_path"])

            # Fake small dataset file for content-addressing check
            fake_npz = root / "datasets" / "batch.npz"
            fake_npz.parent.mkdir(parents=True, exist_ok=True)
            fake_npz.write_bytes(b"NPZDATA" * 600)

            # 2. Enrich with dataset_manifest.py
            up_summary = build_upload_manifest(base_manifest, root, dataset_npz=fake_npz)
            self.assertEqual(up_summary["verdict_shard_counts"][VERDICT_ACCEPTED_STRICT], 1)
            self.assertEqual(up_summary["verdict_shard_counts"][VERDICT_ACCEPTED_STRUCTURAL], 1)
            self.assertEqual(up_summary["verdict_shard_counts"][VERDICT_QUARANTINED], 1)
            self.assertEqual(up_summary["quarantine_reason_counts"]["duplicate_input_seq"], 1)
            self.assertTrue((root / "manifest" / "index.json").exists())

            up_manifest = Path(up_summary["upload_manifest_path"])
            items, split_meta = collect_upload_items_from_jsonl(up_manifest, root, dataset_npz=fake_npz)
            self.assertEqual(split_meta["manifest_accepted_shards"], 2)
            self.assertEqual(split_meta["manifest_quarantined_shards"], 1)

            routes = {it["validation_verdict"]: it["remote_rel"] for it in items if it["kind"] == "shard"}
            self.assertTrue(routes[VERDICT_ACCEPTED_STRICT].startswith("accepted/strict/"))
            self.assertTrue(routes[VERDICT_ACCEPTED_STRUCTURAL].startswith("accepted/unattested/"))
            self.assertTrue(routes[VERDICT_QUARANTINED].startswith("quarantine/duplicate_input_seq/"))

            # 3. Crash after 1 chunk on multi-chunk file, reload state, and resume
            backend = LocalTargetBackend(root / "target")
            state = UploadStateStore(root / "state" / "upload_state.json")
            limiter = RateLimiter(0.0, 0.0)
            receipts_dir = root / "state" / "receipts"

            stats1 = {"objects_verified": 0, "objects_skipped": 0, "chunks_uploaded": 0, "chunks_skipped": 0, "bytes_uploaded": 0, "retries": 0}
            with self.assertRaises(KeyboardInterrupt):
                upload_object(
                    items[0], backend, state, limiter, receipts_dir, 1024, 2, 0.01, 0.05, str(root / "target"), stats1, stop_after_chunks=1
                )
            self.assertEqual(stats1["chunks_uploaded"], 1)

            state_reloaded = UploadStateStore(root / "state" / "upload_state.json")
            stats2 = {"objects_verified": 0, "objects_skipped": 0, "chunks_uploaded": 0, "chunks_skipped": 0, "bytes_uploaded": 0, "retries": 0}
            for it in items:
                upload_object(it, backend, state_reloaded, limiter, receipts_dir, 1024, 2, 0.01, 0.05, str(root / "target"), stats2)
            self.assertGreaterEqual(stats2["chunks_skipped"], 1)
            self.assertEqual(stats2["objects_verified"], len(items))

            # 4. Idempotent re-run
            stats3 = {"objects_verified": 0, "objects_skipped": 0, "chunks_uploaded": 0, "chunks_skipped": 0, "bytes_uploaded": 0, "retries": 0}
            for it in items:
                upload_object(it, backend, state_reloaded, limiter, receipts_dir, 1024, 2, 0.01, 0.05, str(root / "target"), stats3)
            self.assertEqual(stats3["chunks_uploaded"], 0)
            self.assertEqual(stats3["objects_skipped"], len(items))

            # 5. Verified-only cleanup (keeps manifest, deletes verified shards + dataset)
            dry = cleanup_verified_local(up_manifest, root, receipts_dir, dataset_npz=fake_npz, dry_run=True)
            self.assertEqual(dry["removed_count"], 4)
            real = cleanup_verified_local(up_manifest, root, receipts_dir, dataset_npz=fake_npz, dry_run=False)
            self.assertEqual(real["removed_count"], 4)
            self.assertFalse(s_strict.exists())
            self.assertTrue(up_manifest.exists())

    def test_retry_backoff_and_readback_corruption(self) -> None:
        with tempfile.TemporaryDirectory(prefix="krunk-retry-test-") as td:
            root = Path(td) / "data"
            s = root / "raw" / "one.jsonl"
            write_jsonl_shard(s, 1798095000000, "VA:retry", "sess-retry", 15, attested=True, dup_seq=False)
            base_summary = build_manifest([s], root / "manifest")
            up_summary = build_upload_manifest(Path(base_summary["manifest_path"]), root)
            items, _ = collect_upload_items_from_jsonl(Path(up_summary["upload_manifest_path"]), root)

            flaky = FlakyLocalBackend(root / "target", fail_times=2)
            state = UploadStateStore(root / "state" / "upload_state.json")
            limiter = RateLimiter(0.0, 0.0)
            receipts_dir = root / "state" / "receipts"
            stats = {"objects_verified": 0, "objects_skipped": 0, "chunks_uploaded": 0, "chunks_skipped": 0, "bytes_uploaded": 0, "retries": 0}
            rec = upload_object(items[0], flaky, state, limiter, receipts_dir, 1024, 3, 0.005, 0.02, str(root / "target"), stats)
            self.assertTrue(rec["verified"])
            self.assertEqual(stats["retries"], 2)

            Path(rec["remote_path"]).write_bytes(b"corrupted")
            total, actual_sha = flaky.verify_readback(rec["remote_id"], rec["remote_path"])
            self.assertNotEqual(actual_sha, items[0]["sha256"])
            self.assertEqual(total, len(b"corrupted"))

    def test_unauthorized_preflight_is_non_destructive(self) -> None:
        import io
        from contextlib import redirect_stderr
        from unittest import mock

        with tempfile.TemporaryDirectory(prefix="krunk-unauth-test-") as td:
            root = Path(td) / "data"
            s = root / "raw" / "keep_me.jsonl"
            write_jsonl_shard(s, 1798096000000, "VA:unauth", "sess-unauth", 5, attested=True, dup_seq=False)
            before_bytes = s.read_bytes()
            base_summary = build_manifest([s], root / "manifest")
            up_summary = build_upload_manifest(Path(base_summary["manifest_path"]), root)
            up_manifest = Path(up_summary["upload_manifest_path"])

            stderr_buf = io.StringIO()
            argv = [
                "upload_dataset.py",
                "upload",
                "--manifest",
                str(up_manifest),
                "--data-root",
                str(root),
                "--backend",
                "rclone",
                "--remote-root",
                "gdrive:krunkbots-datasets/v2",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                upload_dataset.RcloneBackend,
                "preflight",
                side_effect=RuntimeError("couldn't fetch token: invalid_grant: maybe token expired?"),
            ), redirect_stderr(stderr_buf):
                rc = upload_dataset.main()

            self.assertEqual(rc, 2)
            payload = json.loads(stderr_buf.getvalue())
            self.assertEqual(payload["error"], "unauthorized_remote")
            self.assertFalse(payload["local_data_modified"])
            self.assertIn("rclone config reconnect gdrive:", payload["remediation"])
            self.assertTrue(s.exists())
            self.assertEqual(s.read_bytes(), before_bytes)
            self.assertFalse((root / "state" / "upload_state.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
