#!/usr/bin/env python3
"""Compile v2 trajectory JSONL (.jsonl or .jsonl.gz) shards into compressed NumPy .npz bundles.

Matches `/home/dev/src/krunkbots/docs/trajectory_schema.md` section 2.2 exactly.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, "rt", encoding="utf-8")


REQUIRED_FIELDS = (
    "schema_version",
    "tick",
    "t_ms",
    "tick_rate_hz",
    "client_dt_ms",
    "match_id",
    "round_id",
    "player_id",
    "pos",
    "vel",
    "yaw",
    "pitch",
    "input_mask",
    "on_ground",
    "is_human",
    "source",
    "synthetic",
)


def _check_finite_float(val: Any, name: str, path: Path, lineno: int) -> float:
    t = type(val)
    if t is float:
        if not math.isfinite(val) or abs(val) > 1e30:
            raise ValueError(f"{path}:{lineno}: field '{name}' is non-finite or out of float32 range ({val!r})")
        return val
    if t is int:
        fv = float(val)
        if not math.isfinite(fv) or abs(fv) > 1e30:
            raise ValueError(f"{path}:{lineno}: field '{name}' is non-finite or out of float32 range ({val!r})")
        return fv
    if t is bool or not isinstance(val, (int, float)):
        raise ValueError(f"{path}:{lineno}: field '{name}' must be numeric, got {t.__name__}")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > 1e30:
        raise ValueError(f"{path}:{lineno}: field '{name}' is non-finite or out of float32 range ({val!r})")
    return fv


def _check_vec3(val: Any, name: str, path: Path, lineno: int) -> List[float]:
    if type(val) is not list or len(val) != 3:
        if not isinstance(val, list) or len(val) != 3:
            raise ValueError(f"{path}:{lineno}: field '{name}' must be a 3-element list")
    v0, v1, v2 = val[0], val[1], val[2]
    if type(v0) is float and type(v1) is float and type(v2) is float:
        if math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2):
            if abs(v0) <= 1e30 and abs(v1) <= 1e30 and abs(v2) <= 1e30:
                return val
    return [
        _check_finite_float(v0, f"{name}[0]", path, lineno),
        _check_finite_float(v1, f"{name}[1]", path, lineno),
        _check_finite_float(v2, f"{name}[2]", path, lineno),
    ]


def _is_verified_human(rec: Dict[str, Any]) -> Tuple[bool, str]:
    if rec.get("is_human") is not True:
        return False, "is_human_not_true"
    if rec.get("synthetic") is not False:
        return False, "synthetic_not_false"
    if rec.get("source") != "server_auth":
        return False, "source_not_server_auth"
    proof = rec.get("human_proof")
    if not isinstance(proof, dict):
        return False, "missing_human_proof"
    if proof.get("attestation_kind") == "origin_header_only":
        return False, "unverified_origin_header_only"
    if proof.get("human_attestation") in ("unverified_origin_header_only", "unverified"):
        return False, "unverified_origin_header_only"
    if proof.get("attested_env") is not True or proof.get("origin_verified") is not True:
        return False, "unverified_human_proof"
    if proof.get("crypto_verified") is not True:
        return False, "crypto_verified_not_true"
    nonce = proof.get("session_nonce")
    if not isinstance(nonce, str) or len(nonce.strip()) < 8:
        return False, "invalid_session_nonce"
    # If the row also carries a top-level session_nonce, it must match human_proof.session_nonce.
    row_nonce = rec.get("session_nonce")
    if row_nonce is not None and row_nonce != nonce:
        return False, "session_nonce_mismatch"
    return True, ""


def _row_claims_signed(rec: Dict[str, Any]) -> bool:
    proof = rec.get("human_proof")
    if not isinstance(proof, dict):
        return False
    return (
        proof.get("attestation_kind") == "hmac_sha256_v1"
        or "row_sig" in proof
        or proof.get("crypto_verified") is True
    )


def _validate_record_integrity(rec: Dict[str, Any], path: Path, lineno: int) -> Tuple[str | None, int, int]:
    """Validate per-row integrity. Returns (quarantine_reason_or_None, dropped_samples, dedup_skipped)."""
    reported_ds = 0
    reported_dedup = 0
    if "dropped_samples" in rec and rec["dropped_samples"] is not None:
        ds = rec["dropped_samples"]
        if isinstance(ds, bool) or not isinstance(ds, int) or ds < 0:
            return "invalid_dropped_samples", 0, 0
        reported_ds = ds
    if "dedup_skipped" in rec and rec["dedup_skipped"] is not None:
        dd = rec["dedup_skipped"]
        if isinstance(dd, bool) or not isinstance(dd, int) or dd < 0:
            return "invalid_dedup_skipped", reported_ds, 0
        reported_dedup = dd
    if "crypto_verified" in rec and rec["crypto_verified"] is not True and rec.get("is_human") is True and rec.get("synthetic") is False:
        raise ValueError(f"{path}:{lineno}: crypto_verified must be true for non-synthetic human row")
    return None, reported_ds, reported_dedup


def _bump_reason(reasons: Dict[str, int], reason: str) -> None:
    reasons[reason] = reasons.get(reason, 0) + 1


def _validate_episode_stream(
    key: Tuple[str, str, int],
    recs: List[Dict[str, Any]],
    seen_nonces_by_match: Dict[str, str],
    require_human_proof: bool = False,
    quarantine_reasons: Dict[str, int] | None = None,
) -> List[Dict[str, Any]]:
    prev_t_ms: int | None = None
    seen_seqs: set[int] = set()
    ep_nonce: str | None = None
    match_id = key[0]
    kept: List[Dict[str, Any]] = []
    for r in recs:
        if require_human_proof:
            proof = r.get("human_proof")
            if not isinstance(proof, dict) or proof.get("crypto_verified") is not True:
                raise ValueError(f"episode {key}: human_proof missing or crypto_verified != true")
            nonce = proof.get("session_nonce")
            if not isinstance(nonce, str) or len(nonce.strip()) < 8:
                raise ValueError(f"episode {key}: missing or invalid session_nonce")
            row_nonce = r.get("session_nonce")
            if row_nonce is not None and row_nonce != nonce:
                raise ValueError(f"episode {key}: session_nonce mismatch between row ({row_nonce!r}) and human_proof ({nonce!r})")
            if ep_nonce is None:
                ep_nonce = nonce
                prev_match = seen_nonces_by_match.get(nonce)
                if prev_match is not None and prev_match != match_id:
                    raise ValueError(f"episode {key}: replayed session_nonce {nonce!r} already used by match {prev_match!r}")
                seen_nonces_by_match[nonce] = match_id
            elif nonce != ep_nonce:
                raise ValueError(f"episode {key}: session_nonce changed mid-episode ({nonce!r} != {ep_nonce!r})")
        t_val = r.get("t_ms")
        if t_val is not None:
            ti = int(t_val)
            if prev_t_ms is not None and ti < prev_t_ms:
                if quarantine_reasons is not None:
                    _bump_reason(quarantine_reasons, "non_monotonic_t_ms")
                continue
            prev_t_ms = ti
        seq_val = r.get("input_seq")
        if seq_val is not None:
            si = int(seq_val)
            if si in seen_seqs:
                if quarantine_reasons is not None:
                    _bump_reason(quarantine_reasons, "duplicate_input_seq")
                continue
            seen_seqs.add(si)
        kept.append(r)
    return kept


_ROW_SIG_RE = re.compile(r'"row_sig":"([0-9a-f]{64})"')


def _parse_hmac_key_bytes(raw: bytes) -> bytes:
    raw = raw.rstrip(b"\r\n \t")
    if not raw:
        raise ValueError("HMAC key is empty")
    if 32 <= len(raw) <= 128 and len(raw) % 2 == 0:
        try:
            text = raw.decode("ascii")
            parsed = bytes.fromhex(text)
            if len(parsed) >= 16:
                return parsed
        except (UnicodeDecodeError, ValueError):
            pass
    if len(raw) < 16:
        raise ValueError("HMAC key must be at least 16 bytes (or 32 hex chars)")
    if len(raw) > 64:
        return hashlib.sha256(raw).digest()
    return raw


def load_hmac_key(key_file: Path | None = None) -> bytes | None:
    path = key_file
    if path is None:
        env_file = os.environ.get("KR_HUMAN_TRACE_KEY_FILE", "").strip()
        if env_file:
            path = Path(env_file)
    if path is not None:
        return _parse_hmac_key_bytes(path.read_bytes())
    env_key = os.environ.get("KR_HUMAN_TRACE_HMAC_KEY", "")
    if env_key:
        return _parse_hmac_key_bytes(env_key.encode("utf-8"))
    return None


def verify_row_hmac(raw_line: str, rec: Dict[str, Any], key: bytes, path: Path, lineno: int) -> None:
    proof = rec.get("human_proof")
    if not isinstance(proof, dict):
        raise ValueError(f"{path}:{lineno}: missing human_proof for HMAC verification")
    if proof.get("attestation_kind") != "hmac_sha256_v1":
        raise ValueError(f"{path}:{lineno}: unsupported attestation_kind={proof.get('attestation_kind')!r} (expected hmac_sha256_v1)")
    m = _ROW_SIG_RE.search(raw_line)
    if not m:
        raise ValueError(f"{path}:{lineno}: missing or malformed 64-hex row_sig")
    actual = m.group(1)
    if proof.get("row_sig") != actual:
        raise ValueError(f"{path}:{lineno}: row_sig mismatch between raw line and parsed human_proof")
    canonical = raw_line[: m.start(1)] + ("0" * 64) + raw_line[m.end(1) :]
    expected = hmac.new(key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, actual):
        raise ValueError(f"{path}:{lineno}: invalid HMAC-SHA256 row_sig (tampered row or wrong key)")


def load_nonce_ledger(ledger_path: Path | None) -> Dict[str, str]:
    seen: Dict[str, str] = {}
    if ledger_path is None or not ledger_path.exists():
        return seen
    with ledger_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2 and parts[0]:
                seen[parts[0]] = parts[1]
    return seen


def append_nonce_ledger(ledger_path: Path, new_entries: Dict[str, str]) -> None:
    if not new_entries:
        return
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        for nonce, match_id in sorted(new_entries.items()):
            fh.write(f"{nonce}\t{match_id}\n")
        fh.flush()
        os.fsync(fh.fileno())


def _validate_episode_stream_slim(
    key: Tuple[str, str, int],
    recs: List[tuple],
    seen_nonces_by_match: Dict[str, str],
    require_human_proof: bool = False,
    quarantine_reasons: Dict[str, int] | None = None,
) -> List[tuple]:
    """Same semantics as _validate_episode_stream but on slim IPC tuples."""
    prev_t_ms: int | None = None
    seen_seqs: set[int] = set()
    ep_nonce: str | None = None
    match_id = key[0]
    kept: List[tuple] = []
    # Tuple layout:
    # 0:tick, 1:input_seq_or_None, 2:t_ms_or_None, 3:map_idx, 4:tick_rate, 5:mode_id,
    # 6:client_dt_ms, 7:px, 8:py, 9:pz, 10:vx, 11:vy, 12:vz, 13:yaw, 14:pitch,
    # 15:move_dir, 16:input_mask, 17:on_ground, 18:did_jump, 19:jump_occ, 20:dwell_ms,
    # 21:crouch_val, 22:slide_timer, 23:aim_val, 24:hp, 25:dmg_taken, 26:dmg_dealt,
    # 27:proof_ok, 28:proof_nonce, 29:row_nonce
    for r in recs:
        if require_human_proof:
            if not r[27]:
                raise ValueError(f"episode {key}: human_proof missing or crypto_verified != true")
            nonce = r[28]
            if not isinstance(nonce, str) or len(nonce.strip()) < 8:
                raise ValueError(f"episode {key}: missing or invalid session_nonce")
            row_nonce = r[29]
            if row_nonce is not None and row_nonce != nonce:
                raise ValueError(f"episode {key}: session_nonce mismatch between row ({row_nonce!r}) and human_proof ({nonce!r})")
            if ep_nonce is None:
                ep_nonce = nonce
                prev_match = seen_nonces_by_match.get(nonce)
                if prev_match is not None and prev_match != match_id:
                    raise ValueError(f"episode {key}: replayed session_nonce {nonce!r} already used by match {prev_match!r}")
                seen_nonces_by_match[nonce] = match_id
            elif nonce != ep_nonce:
                raise ValueError(f"episode {key}: session_nonce changed mid-episode ({nonce!r} != {ep_nonce!r})")
        t_val = r[2]
        if t_val is not None:
            if prev_t_ms is not None and t_val < prev_t_ms:
                if quarantine_reasons is not None:
                    _bump_reason(quarantine_reasons, "non_monotonic_t_ms")
                continue
            prev_t_ms = t_val
        seq_val = r[1]
        if seq_val is not None:
            if seq_val in seen_seqs:
                if quarantine_reasons is not None:
                    _bump_reason(quarantine_reasons, "duplicate_input_seq")
                continue
            seen_seqs.add(seq_val)
        kept.append(r)
    return kept


def _parse_single_shard(
    p: Path,
    human_only: bool,
    hmac_key: bytes | None,
    allow_unsigned_insecure: bool,
) -> Tuple[Dict[str, Any], Dict[Tuple[str, str, int], List[tuple]], bool, int, int, int, Dict[str, int]]:
    """Parse, validate, verify HMAC, extract slim row tuples, and SHA-256 hash in one pass."""
    grouped: Dict[Tuple[str, str, int], List[tuple]] = {}
    shard_rows = 0
    shard_raw_rows = 0
    shard_hmac_verified = 0
    shard_max_dropped = 0
    shard_max_dedup = 0
    shard_ds_flagged_rows = 0
    shard_skipped = 0
    shard_any_synthetic = False
    shard_reasons: Dict[str, int] = {}

    hasher = hashlib.sha256()
    is_gz = p.suffix == ".gz"
    _loads = json.loads
    _req = REQUIRED_FIELDS
    _opt_fields = ("crouch_val", "slide_timer", "aim_val")

    with open(p, "rb") as raw_fh:
        if is_gz:
            data = raw_fh.read()
            hasher.update(data)
            import io

            fh = gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb")
        else:
            fh = raw_fh
        try:
            for lineno, raw_line in enumerate(fh, start=1):
                if not is_gz:
                    hasher.update(raw_line)
                raw_stripped = raw_line.strip()
                if not raw_stripped:
                    continue
                shard_raw_rows += 1
                try:
                    line = raw_stripped.decode("utf-8")
                    rec = _loads(line)
                except (UnicodeDecodeError, ValueError):
                    _bump_reason(shard_reasons, "malformed_json")
                    shard_skipped += 1
                    continue
                if type(rec) is not dict:
                    _bump_reason(shard_reasons, "non_object_json")
                    shard_skipped += 1
                    continue
                if rec.get("schema_version") != 2:
                    raise ValueError(f"{p}:{lineno}: invalid schema_version {rec.get('schema_version')!r} (expected 2)")
                if not all(k in rec for k in _req):
                    _bump_reason(shard_reasons, "missing_required_fields")
                    shard_skipped += 1
                    continue
                try:
                    p3 = _check_vec3(rec["pos"], "pos", p, lineno)
                    v3 = _check_vec3(rec["vel"], "vel", p, lineno)
                    yaw_v = _check_finite_float(rec["yaw"], "yaw", p, lineno)
                    pitch_v = _check_finite_float(rec["pitch"], "pitch", p, lineno)
                    dt_v = _check_finite_float(rec["client_dt_ms"], "client_dt_ms", p, lineno)
                    im = rec["input_mask"]
                    if type(im) is not int:
                        raise ValueError(f"{p}:{lineno}: field 'input_mask' must be an int, got {type(im).__name__}")
                    hp_v = rec.get("hp")
                    if hp_v is not None:
                        _check_finite_float(hp_v, "hp", p, lineno)
                    mid = rec.get("mode_id")
                    if mid is not None:
                        if type(mid) is not int or not (0 <= mid < 38):
                            raise ValueError(f"{p}:{lineno}: mode_id out of range (expected int 0..37, got {mid!r})")
                    for opt in _opt_fields:
                        ov = rec.get(opt)
                        if ov is not None:
                            _check_finite_float(ov, opt, p, lineno)
                    je = rec.get("jump_event")
                    if isinstance(je, dict):
                        gd = je.get("ground_dwell_ms")
                        if gd is not None:
                            _check_finite_float(gd, "jump_event.ground_dwell_ms", p, lineno)
                except ValueError:
                    _bump_reason(shard_reasons, "non_finite_or_invalid_numeric")
                    shard_skipped += 1
                    continue
                if rec.get("synthetic", True) is not False:
                    shard_any_synthetic = True
                if rec.get("god_mode", False) or rec.get("noclip", False):
                    _bump_reason(shard_reasons, "god_mode_or_noclip")
                    shard_skipped += 1
                    continue
                q_reason, rep_ds, rep_dedup = _validate_record_integrity(rec, p, lineno)
                if rep_ds > shard_max_dropped:
                    shard_max_dropped = rep_ds
                if rep_ds > 0:
                    shard_ds_flagged_rows += 1
                if rep_dedup > shard_max_dedup:
                    shard_max_dedup = rep_dedup
                if q_reason is not None:
                    _bump_reason(shard_reasons, q_reason)
                    shard_skipped += 1
                    continue
                claims_signed = _row_claims_signed(rec)
                if not allow_unsigned_insecure and (human_only or claims_signed):
                    if hmac_key is None:
                        raise ValueError(
                            f"{p}:{lineno}: shard claims signed data (or --human-only is set) "
                            "but no HMAC key was provided; pass --hmac-key-file or --allow-unsigned-insecure"
                        )
                    if claims_signed:
                        verify_row_hmac(line, rec, hmac_key, p, lineno)
                        shard_hmac_verified += 1
                if human_only:
                    ok_human, h_reason = _is_verified_human(rec)
                    if not ok_human:
                        _bump_reason(shard_reasons, h_reason)
                        shard_skipped += 1
                        continue
                if not allow_unsigned_insecure and human_only and not claims_signed:
                    verify_row_hmac(line, rec, hmac_key, p, lineno)
                    shard_hmac_verified += 1

                pid = int(rec["player_id"])
                key = (str(rec["match_id"]), str(rec["round_id"]), pid)
                taken = 0
                dealt = 0
                evs = rec.get("damage_events") or rec.get("events")
                if evs:
                    for ev in evs:
                        if isinstance(ev, dict) and ev.get("type") in ("damage", "hit"):
                            amt = int(ev.get("amount", 0))
                            if int(ev.get("target_id", -1)) == pid:
                                taken += amt
                            if int(ev.get("source_id", -1)) == pid:
                                dealt += amt
                if isinstance(je, dict):
                    j_occ = True
                    dwell = je.get("ground_dwell_ms")
                    dwell_f = float("nan") if dwell is None else float(dwell)
                else:
                    j_occ = False
                    dwell_f = float("nan")
                proof = rec.get("human_proof")
                proof_ok = isinstance(proof, dict) and proof.get("crypto_verified") is True
                proof_nonce = proof.get("session_nonce") if isinstance(proof, dict) else None
                row_nonce = rec.get("session_nonce")
                seq_raw = rec.get("input_seq")
                t_raw = rec.get("t_ms")

                slim = (
                    int(rec.get("tick", 0)),
                    int(seq_raw) if seq_raw is not None else None,
                    int(t_raw) if t_raw is not None else None,
                    int(rec.get("map_index", 0)),
                    int(rec.get("tick_rate_hz", 30)),
                    int(rec.get("mode_id", 0)),
                    float(dt_v),
                    float(p3[0]),
                    float(p3[1]),
                    float(p3[2]),
                    float(v3[0]),
                    float(v3[1]),
                    float(v3[2]),
                    float(yaw_v),
                    float(pitch_v),
                    int(rec.get("move_dir", -1)),
                    int(im),
                    bool(rec.get("on_ground", True)),
                    bool(rec.get("did_jump", False)),
                    j_occ,
                    dwell_f,
                    float(rec.get("crouch_val", 1.0 if rec.get("crouching", False) else 0.0)),
                    float(rec.get("slide_timer", 0.0)),
                    float(rec.get("aim_val", 1.0)),
                    int(rec.get("hp", 100)),
                    taken,
                    dealt,
                    proof_ok,
                    proof_nonce,
                    row_nonce,
                )
                bucket = grouped.get(key)
                if bucket is None:
                    grouped[key] = [slim]
                else:
                    bucket.append(slim)
                shard_rows += 1
        finally:
            if is_gz:
                fh.close()

    meta = {
        "path": str(p),
        "raw_rows": shard_raw_rows,
        "rows": shard_rows,
        "quarantined_rows": shard_raw_rows - shard_rows,
        "quarantine_reasons": shard_reasons,
        "hmac_verified_rows": shard_hmac_verified,
        "dropped_samples_reported": shard_max_dropped,
        "dropped_samples_flagged_rows": shard_ds_flagged_rows,
        "dedup_skipped_reported": shard_max_dedup,
        "sha256": hasher.hexdigest(),
    }
    return meta, grouped, shard_any_synthetic, shard_skipped, shard_raw_rows, shard_hmac_verified, shard_reasons


def _compile_worker(
    args: Tuple[str, bool, bytes | None, bool],
) -> Tuple[Dict[str, Any], Dict[Tuple[str, str, int], List[tuple]], bool, int, int, int, Dict[str, int]]:
    p_str, human_only, hmac_key, allow_unsigned = args
    return _parse_single_shard(Path(p_str), human_only, hmac_key, allow_unsigned)


def compile_shards(
    input_paths: List[Path],
    output_npz: Path,
    human_only: bool = False,
    hmac_key: bytes | None = None,
    nonce_ledger: Path | None = None,
    allow_unsigned_insecure: bool = False,
    workers: int = 0,
) -> Dict[str, Any]:
    if allow_unsigned_insecure:
        print(
            "[WARNING] INSECURE: signature verification bypassed via --allow-unsigned-insecure; "
            "output must be treated as unverified and provisional only",
            file=sys.stderr,
            flush=True,
        )
    if human_only and hmac_key is None and not allow_unsigned_insecure:
        raise ValueError(
            "HMAC key is mandatory for --human-only compilation "
            "(pass --hmac-key-file, set KR_HUMAN_TRACE_KEY_FILE/KR_HUMAN_TRACE_HMAC_KEY, "
            "or explicitly pass --allow-unsigned-insecure to bypass)"
        )

    grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    shard_meta: List[Dict[str, Any]] = []
    skipped_rows = 0
    total_raw_rows = 0
    total_hmac_verified = 0
    global_quarantine_reasons: Dict[str, int] = {}
    any_synthetic = False
    ledger_nonces = load_nonce_ledger(nonce_ledger)

    if workers > 0:
        n_workers = min(workers, len(input_paths))
    else:
        cpu = os.cpu_count() or 1
        n_workers = 1 if len(input_paths) <= 1 else min(len(input_paths), max(1, min(8, cpu // 2)))

    if n_workers <= 1:
        parsed_results = [
            _parse_single_shard(p, human_only, hmac_key, allow_unsigned_insecure)
            for p in input_paths
        ]
    else:
        tasks = [(str(p), human_only, hmac_key, allow_unsigned_insecure) for p in input_paths]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            parsed_results = list(pool.map(_compile_worker, tasks))

    for meta_i, grp_i, syn_i, skip_i, raw_i, hmac_i, reasons_i in parsed_results:
        shard_meta.append(meta_i)
        if syn_i:
            any_synthetic = True
        skipped_rows += skip_i
        total_raw_rows += raw_i
        total_hmac_verified += hmac_i
        for rk, rv in reasons_i.items():
            global_quarantine_reasons[rk] = global_quarantine_reasons.get(rk, 0) + rv
        for gk, gv in grp_i.items():
            bucket = grouped.get(gk)
            if bucket is None:
                grouped[gk] = gv
            else:
                bucket.extend(gv)

    if not grouped:
        raise ValueError(
            f"No valid trajectory rows remained after filtering "
            f"(quarantine_reasons={global_quarantine_reasons})"
        )

    ep_starts: List[int] = []
    ep_lengths: List[int] = []
    ep_map_idx: List[int] = []
    ep_tick_rate: List[int] = []
    ep_mode_id: List[int] = []

    ticks: List[int] = []
    t_ms: List[int] = []
    client_dt_ms: List[float] = []
    pos_list: List[List[float]] = []
    vel_list: List[List[float]] = []
    yaws: List[float] = []
    pitches: List[float] = []
    move_dirs: List[int] = []
    input_masks: List[int] = []
    on_grounds: List[bool] = []
    did_jumps: List[bool] = []
    jump_occurred: List[bool] = []
    ground_dwell_ms: List[float] = []
    crouch_vals: List[float] = []
    slide_timers: List[float] = []
    aim_vals: List[float] = []
    hps: List[int] = []
    dmg_taken: List[int] = []
    dmg_dealt: List[int] = []

    cursor = 0
    seen_nonces_by_match: Dict[str, str] = dict(ledger_nonces)
    new_ledger_nonces: Dict[str, str] = {}
    for key in sorted(grouped.keys()):
        recs = sorted(grouped[key], key=lambda r: (r[0], r[1] if r[1] is not None else 0))
        if human_only and nonce_ledger is not None:
            ep_n = recs[0][28]
            if isinstance(ep_n, str) and ep_n in ledger_nonces:
                raise ValueError(f"episode {key}: replayed session_nonce {ep_n!r} already recorded in nonce ledger (match {ledger_nonces[ep_n]!r})")
        recs = _validate_episode_stream_slim(
            key,
            recs,
            seen_nonces_by_match,
            require_human_proof=human_only,
            quarantine_reasons=global_quarantine_reasons,
        )
        if not recs:
            continue
        if human_only and nonce_ledger is not None:
            ep_n = recs[0][28]
            if isinstance(ep_n, str) and ep_n not in ledger_nonces:
                new_ledger_nonces[ep_n] = key[0]
        ep_starts.append(cursor)
        ep_lengths.append(len(recs))
        ep_map_idx.append(recs[0][3])
        ep_tick_rate.append(recs[0][4])
        ep_mode_id.append(recs[0][5])

        for r in recs:
            ticks.append(r[0])
            t_ms.append(r[2] if r[2] is not None else 0)
            client_dt_ms.append(r[6])
            pos_list.append([r[7], r[8], r[9]])
            vel_list.append([r[10], r[11], r[12]])
            yaws.append(r[13])
            pitches.append(r[14])
            move_dirs.append(r[15])
            input_masks.append(r[16])
            on_grounds.append(r[17])
            did_jumps.append(r[18])
            jump_occurred.append(r[19])
            ground_dwell_ms.append(r[20])
            crouch_vals.append(r[21])
            slide_timers.append(r[22])
            aim_vals.append(r[23])
            hps.append(r[24])
            dmg_taken.append(r[25])
            dmg_dealt.append(r[26])
            cursor += 1

    meta = {
        "schema_version": 2,
        "build_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "synthetic": any_synthetic,
        "human_only_filter": human_only,
        "signature_verification_bypassed": allow_unsigned_insecure,
        "provisional_only": bool(allow_unsigned_insecure or any_synthetic),
        "episodes": len(ep_starts),
        "raw_rows": total_raw_rows,
        "rows": cursor,
        "skipped_rows": total_raw_rows - cursor,
        "hmac_verified_rows": total_hmac_verified,
        "quarantine_reasons": global_quarantine_reasons,
        "source_shards": shard_meta,
    }

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        episode_starts=np.array(ep_starts, dtype=np.int64),
        episode_lengths=np.array(ep_lengths, dtype=np.int64),
        episode_map_index=np.array(ep_map_idx, dtype=np.uint32),
        episode_tick_rate=np.array(ep_tick_rate, dtype=np.uint32),
        episode_mode_id=np.array(ep_mode_id, dtype=np.uint16),
        tick=np.array(ticks, dtype=np.uint64),
        t_ms=np.array(t_ms, dtype=np.uint64),
        client_dt_ms=np.array(client_dt_ms, dtype=np.float32),
        pos=np.array(pos_list, dtype=np.float32),
        vel=np.array(vel_list, dtype=np.float32),
        yaw=np.array(yaws, dtype=np.float32),
        pitch=np.array(pitches, dtype=np.float32),
        move_dir=np.array(move_dirs, dtype=np.int8),
        input_mask=np.array(input_masks, dtype=np.uint16),
        on_ground=np.array(on_grounds, dtype=np.bool_),
        did_jump=np.array(did_jumps, dtype=np.bool_),
        jump_occurred=np.array(jump_occurred, dtype=np.bool_),
        ground_dwell_ms=np.array(ground_dwell_ms, dtype=np.float32),
        crouch_val=np.array(crouch_vals, dtype=np.float32),
        slide_timer=np.array(slide_timers, dtype=np.float32),
        aim_val=np.array(aim_vals, dtype=np.float32),
        hp=np.array(hps, dtype=np.int16),
        damage_taken=np.array(dmg_taken, dtype=np.int16),
        damage_dealt=np.array(dmg_dealt, dtype=np.int16),
        metadata_json=np.array(json.dumps(meta, separators=(",", ":"))),
    )
    meta["output_npz"] = str(output_npz)
    meta["output_bytes"] = output_npz.stat().st_size
    if human_only and nonce_ledger is not None and new_ledger_nonces:
        append_nonce_ledger(nonce_ledger, new_ledger_nonces)
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description="Compile KrunkBots v2 JSONL shards into .npz")
    p.add_argument("--input", type=Path, nargs="+", required=True, help="One or more .jsonl or .jsonl.gz shards")
    p.add_argument("--output", type=Path, required=True, help="Output .npz path (under /home/dev/.cache/krunkbots/)")
    p.add_argument("--human-only", action="store_true", help="Drop rows where is_human != true")
    p.add_argument("--hmac-key-file", type=Path, default=None, help="Path to server-held HMAC-SHA256 key file")
    p.add_argument("--nonce-ledger", type=Path, default=None, help="Path to cross-run session_nonce replay ledger")
    p.add_argument(
        "--allow-unsigned-insecure",
        action="store_true",
        help="INSECURE: bypass mandatory HMAC-SHA256 signature verification (marks output provisional only)",
    )
    p.add_argument("--workers", type=int, default=0, help="Worker processes for parallel shard parsing (0=auto)")
    args = p.parse_args()

    hmac_key = load_hmac_key(args.hmac_key_file)
    meta = compile_shards(
        args.input,
        args.output,
        human_only=args.human_only,
        hmac_key=hmac_key,
        nonce_ledger=args.nonce_ledger,
        allow_unsigned_insecure=args.allow_unsigned_insecure,
        workers=args.workers,
    )
    print(
        f"[compile] wrote {meta['output_npz']} ({meta['output_bytes']} bytes, "
        f"episodes={meta['episodes']}, rows={meta['rows']}, raw_rows={meta['raw_rows']}, "
        f"quarantined={meta['skipped_rows']}, hmac_verified={meta['hmac_verified_rows']}, "
        f"reasons={meta['quarantine_reasons']}, synthetic={meta['synthetic']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
