#!/usr/bin/env python3
"""Hardened v2 JSONL shard writer for the sleeper collector.

Follows the integrity guarantees from `docs/defects_capture_integrity.md`:
- Directory created with mode 0o750.
- Shard opened with O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY (mode 0o640).
- fstat verifies regular file with st_nlink == 1.
- Enforces max_session_bytes (16 MiB default) and max_total_bytes (256 MiB default).
- Sticky failure flag on write/flush error; never silently re-opens and appends.
- Emits session_nonce (128-bit hex), attestation_kind, crypto_verified=False,
  origin_verified=False, attested_env=False, and dropped_samples.
- Drops any record containing non-finite floats instead of writing 0.0.
- Enforces strictly monotonic t_ms and unique input_seq per (match_id, round_id, player_id).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import stat
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def _is_finite_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _is_finite_vec3(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_is_finite_num(x) for x in v)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class HardenedShardWriter:
    def __init__(
        self,
        staging_dir: Path,
        shard_name: str,
        max_session_bytes: int = 16 * 1024 * 1024,
        max_total_bytes: int = 256 * 1024 * 1024,
        gzip_on_close: bool = True,
        attestation_kind: str = "sleeper_ws_client",
    ) -> None:
        self.staging_dir = staging_dir
        self.shard_name = shard_name
        self.max_session_bytes = max_session_bytes
        self.max_total_bytes = max_total_bytes
        self.gzip_on_close = gzip_on_close
        self.attestation_kind = attestation_kind
        self.session_nonce = os.urandom(16).hex()

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.staging_dir, 0o750)
        except OSError:
            pass

        self.raw_path = self.staging_dir / f"{shard_name}.jsonl"
        self.final_path = self.raw_path
        self.fd: Optional[int] = None
        self.failed = False
        self.fail_reason: Optional[str] = None

        self.bytes_written = 0
        self.total_dir_bytes = self._existing_dir_bytes()
        self.records = 0
        self.dropped_samples = 0
        self.players_seen: Set[int] = set()
        self.label_counts: Dict[str, int] = {}

        self._last_t_ms: Dict[Tuple[str, str, int], int] = {}
        self._seen_seqs: Dict[Tuple[str, str, int], Set[int]] = {}

        self._open_exclusive()

    def _existing_dir_bytes(self) -> int:
        total = 0
        try:
            for p in self.staging_dir.iterdir():
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
        except OSError:
            pass
        return total

    def _open_exclusive(self) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        dir_flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            dir_flags |= os.O_DIRECTORY
        if hasattr(os, "O_NOFOLLOW"):
            dir_flags |= os.O_NOFOLLOW

        dir_fd = os.open(str(self.staging_dir), dir_flags)
        try:
            fd = os.open(self.raw_path.name, flags, 0o640, dir_fd=dir_fd)
        finally:
            os.close(dir_fd)

        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            os.close(fd)
            raise RuntimeError(
                f"shard security check failed for {self.raw_path}: mode={st.st_mode:#o} nlink={st.st_nlink}"
            )
        self.fd = fd

    def write_record(self, rec: Dict[str, Any]) -> bool:
        """Validate and append one v2 record. Returns True if written, False if dropped/failed."""
        if self.failed or self.fd is None:
            self.dropped_samples += 1
            return False

        # Drop any record with non-finite floats instead of substituting 0.0.
        if not _is_finite_vec3(rec.get("pos")) or not _is_finite_vec3(rec.get("vel")):
            self.dropped_samples += 1
            return False
        for key in ("yaw", "pitch", "client_dt_ms"):
            if not _is_finite_num(rec.get(key)):
                self.dropped_samples += 1
                return False
        for opt in ("hp", "crouch_val", "slide_timer", "aim_val"):
            if opt in rec and rec[opt] is not None and not _is_finite_num(rec[opt]):
                self.dropped_samples += 1
                return False

        ep_key = (str(rec["match_id"]), str(rec["round_id"]), int(rec["player_id"]))
        t_val = int(rec["t_ms"])
        prev_t = self._last_t_ms.get(ep_key)
        if prev_t is not None and t_val <= prev_t:
            t_val = prev_t + 1
        self._last_t_ms[ep_key] = t_val

        seq_val = int(rec["input_seq"])
        seen = self._seen_seqs.setdefault(ep_key, set())
        if seq_val in seen:
            self.dropped_samples += 1
            return False
        seen.add(seq_val)

        out_rec = dict(rec)
        out_rec["schema_version"] = 2
        out_rec["t_ms"] = t_val
        out_rec["session_nonce"] = self.session_nonce
        out_rec["dropped_samples"] = self.dropped_samples
        out_rec["human_proof"] = {
            "attested_env": False,
            "origin_verified": False,
            "crypto_verified": False,
            "attestation_kind": self.attestation_kind,
            "session_nonce": self.session_nonce,
        }

        line = (json.dumps(out_rec, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        if self.bytes_written + len(line) > self.max_session_bytes:
            self.failed = True
            self.fail_reason = f"max_session_bytes exceeded ({self.max_session_bytes})"
            self.dropped_samples += 1
            return False
        if self.total_dir_bytes + self.bytes_written + len(line) > self.max_total_bytes:
            self.failed = True
            self.fail_reason = f"max_total_bytes exceeded ({self.max_total_bytes})"
            self.dropped_samples += 1
            return False

        try:
            view = memoryview(line)
            sent = 0
            while sent < len(line):
                n = os.write(self.fd, view[sent:])
                if n <= 0:
                    raise OSError("short os.write returned 0")
                sent += n
        except OSError as exc:
            self.failed = True
            self.fail_reason = f"write failed: {exc}"
            self.dropped_samples += 1
            return False

        self.bytes_written += len(line)
        self.records += 1
        pid = int(rec["player_id"])
        self.players_seen.add(pid)
        lbl = str(out_rec.get("label", "UNKNOWN"))
        self.label_counts[lbl] = self.label_counts.get(lbl, 0) + 1
        return True

    def close(self) -> Dict[str, Any]:
        if self.fd is not None:
            try:
                os.fsync(self.fd)
            except OSError as exc:
                self.failed = True
                self.fail_reason = self.fail_reason or f"fsync failed: {exc}"
            finally:
                os.close(self.fd)
                self.fd = None

        if self.gzip_on_close and self.raw_path.exists() and not self.failed:
            gz_path = self.staging_dir / f"{self.shard_name}.jsonl.gz"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            gz_fd = os.open(str(gz_path), flags, 0o640)
            try:
                with os.fdopen(gz_fd, "wb") as raw_gz:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_gz, mtime=0) as gzf:
                        with open(self.raw_path, "rb") as src:
                            for chunk in iter(lambda: src.read(65536), b""):
                                gzf.write(chunk)
                self.raw_path.unlink()
                self.final_path = gz_path
            except Exception as exc:
                self.failed = True
                self.fail_reason = self.fail_reason or f"gzip failed: {exc}"
                self.final_path = self.raw_path

        size_bytes = self.final_path.stat().st_size if self.final_path.exists() else 0
        digest = sha256_file(self.final_path) if self.final_path.exists() else ""
        return {
            "path": str(self.final_path),
            "bytes": size_bytes,
            "raw_bytes": self.bytes_written,
            "sha256": digest,
            "records": self.records,
            "dropped_samples": self.dropped_samples,
            "players_seen": sorted(self.players_seen),
            "label_counts": dict(sorted(self.label_counts.items())),
            "session_nonce": self.session_nonce,
            "failed": self.failed,
            "fail_reason": self.fail_reason,
        }
