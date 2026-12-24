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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{path}:{lineno}: field '{name}' must be numeric, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > 1e30:
        raise ValueError(f"{path}:{lineno}: field '{name}' is non-finite or out of float32 range ({val!r})")
    return fv


def _check_vec3(val: Any, name: str, path: Path, lineno: int) -> List[float]:
    if not isinstance(val, list) or len(val) != 3:
        raise ValueError(f"{path}:{lineno}: field '{name}' must be a 3-element list")
    return [_check_finite_float(val[i], f"{name}[{i}]", path, lineno) for i in range(3)]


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


def compile_shards(
    input_paths: List[Path],
    output_npz: Path,
    human_only: bool = False,
    hmac_key: bytes | None = None,
    nonce_ledger: Path | None = None,
    allow_unsigned_insecure: bool = False,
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

    for p in input_paths:
        shard_rows = 0
        shard_raw_rows = 0
        shard_hmac_verified = 0
        shard_max_dropped = 0
        shard_max_dedup = 0
        shard_ds_flagged_rows = 0
        shard_reasons: Dict[str, int] = {}
        with open_jsonl(p) as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                total_raw_rows += 1
                shard_raw_rows += 1
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    _bump_reason(shard_reasons, "non_object_json")
                    _bump_reason(global_quarantine_reasons, "non_object_json")
                    skipped_rows += 1
                    continue
                if rec.get("schema_version") != 2:
                    raise ValueError(f"{p}:{lineno}: invalid schema_version {rec.get('schema_version')!r} (expected 2)")
                missing = [k for k in REQUIRED_FIELDS if k not in rec]
                if missing:
                    _bump_reason(shard_reasons, "missing_required_fields")
                    _bump_reason(global_quarantine_reasons, "missing_required_fields")
                    skipped_rows += 1
                    continue
                try:
                    _check_vec3(rec["pos"], "pos", p, lineno)
                    _check_vec3(rec["vel"], "vel", p, lineno)
                    _check_finite_float(rec["yaw"], "yaw", p, lineno)
                    _check_finite_float(rec["pitch"], "pitch", p, lineno)
                    _check_finite_float(rec["client_dt_ms"], "client_dt_ms", p, lineno)
                    if isinstance(rec["input_mask"], bool) or not isinstance(rec["input_mask"], int):
                        raise ValueError(f"{p}:{lineno}: field 'input_mask' must be an int, got {type(rec['input_mask']).__name__}")
                    if "hp" in rec and rec["hp"] is not None:
                        _check_finite_float(rec["hp"], "hp", p, lineno)
                    if "mode_id" in rec and rec["mode_id"] is not None:
                        mid = rec["mode_id"]
                        if isinstance(mid, bool) or not isinstance(mid, int) or not (0 <= mid < 38):
                            raise ValueError(f"{p}:{lineno}: mode_id out of range (expected int 0..37, got {mid!r})")
                    for opt in ("crouch_val", "slide_timer", "aim_val"):
                        if opt in rec and rec[opt] is not None:
                            _check_finite_float(rec[opt], opt, p, lineno)
                    je = rec.get("jump_event")
                    if isinstance(je, dict) and je.get("ground_dwell_ms") is not None:
                        _check_finite_float(je["ground_dwell_ms"], "jump_event.ground_dwell_ms", p, lineno)
                except ValueError:
                    _bump_reason(shard_reasons, "non_finite_or_invalid_numeric")
                    _bump_reason(global_quarantine_reasons, "non_finite_or_invalid_numeric")
                    skipped_rows += 1
                    continue
                if rec.get("synthetic", True) is not False:
                    any_synthetic = True
                if rec.get("god_mode", False) or rec.get("noclip", False):
                    _bump_reason(shard_reasons, "god_mode_or_noclip")
                    _bump_reason(global_quarantine_reasons, "god_mode_or_noclip")
                    skipped_rows += 1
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
                    _bump_reason(global_quarantine_reasons, q_reason)
                    skipped_rows += 1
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
                        total_hmac_verified += 1
                if human_only:
                    ok_human, h_reason = _is_verified_human(rec)
                    if not ok_human:
                        _bump_reason(shard_reasons, h_reason)
                        _bump_reason(global_quarantine_reasons, h_reason)
                        skipped_rows += 1
                        continue
                if not allow_unsigned_insecure and human_only and not claims_signed:
                    verify_row_hmac(line, rec, hmac_key, p, lineno)
                    shard_hmac_verified += 1
                    total_hmac_verified += 1
                match_id = str(rec["match_id"])
                round_id = str(rec["round_id"])
                player_id = int(rec["player_id"])
                grouped.setdefault((match_id, round_id, player_id), []).append(rec)
                shard_rows += 1
        shard_meta.append(
            {
                "path": str(p),
                "raw_rows": shard_raw_rows,
                "rows": shard_rows,
                "quarantined_rows": shard_raw_rows - shard_rows,
                "quarantine_reasons": shard_reasons,
                "hmac_verified_rows": shard_hmac_verified,
                "dropped_samples_reported": shard_max_dropped,
                "dropped_samples_flagged_rows": shard_ds_flagged_rows,
                "dedup_skipped_reported": shard_max_dedup,
                "sha256": sha256_file(p),
            }
        )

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
        recs = sorted(grouped[key], key=lambda r: (int(r.get("tick", 0)), int(r.get("input_seq", 0))))
        if human_only and nonce_ledger is not None:
            ep_n = (recs[0].get("human_proof") or {}).get("session_nonce")
            if isinstance(ep_n, str) and ep_n in ledger_nonces:
                raise ValueError(f"episode {key}: replayed session_nonce {ep_n!r} already recorded in nonce ledger (match {ledger_nonces[ep_n]!r})")
        recs = _validate_episode_stream(
            key,
            recs,
            seen_nonces_by_match,
            require_human_proof=human_only,
            quarantine_reasons=global_quarantine_reasons,
        )
        if not recs:
            continue
        if human_only and nonce_ledger is not None:
            ep_n = (recs[0].get("human_proof") or {}).get("session_nonce")
            if isinstance(ep_n, str) and ep_n not in ledger_nonces:
                new_ledger_nonces[ep_n] = key[0]
        ep_starts.append(cursor)
        ep_lengths.append(len(recs))
        ep_map_idx.append(int(recs[0].get("map_index", 0)))
        ep_tick_rate.append(int(recs[0].get("tick_rate_hz", 30)))
        ep_mode_id.append(int(recs[0].get("mode_id", 0)))
        pid = key[2]

        for r in recs:
            ticks.append(int(r.get("tick", 0)))
            t_ms.append(int(r.get("t_ms", 0)))
            client_dt_ms.append(float(r.get("client_dt_ms", 16.6667)))
            p3 = r.get("pos", [0.0, 0.0, 0.0])
            v3 = r.get("vel", [0.0, 0.0, 0.0])
            pos_list.append([float(p3[0]), float(p3[1]), float(p3[2])])
            vel_list.append([float(v3[0]), float(v3[1]), float(v3[2])])
            yaws.append(float(r.get("yaw", 0.0)))
            pitches.append(float(r.get("pitch", 0.0)))
            move_dirs.append(int(r.get("move_dir", -1)))
            input_masks.append(int(r.get("input_mask", 0)))
            on_grounds.append(bool(r.get("on_ground", True)))
            did_jumps.append(bool(r.get("did_jump", False)))

            je = r.get("jump_event")
            if isinstance(je, dict):
                jump_occurred.append(True)
                dwell = je.get("ground_dwell_ms")
                ground_dwell_ms.append(float("nan") if dwell is None else float(dwell))
            else:
                jump_occurred.append(False)
                ground_dwell_ms.append(float("nan"))

            crouch_vals.append(float(r.get("crouch_val", 1.0 if r.get("crouching", False) else 0.0)))
            slide_timers.append(float(r.get("slide_timer", 0.0)))
            aim_vals.append(float(r.get("aim_val", 1.0)))
            hps.append(int(r.get("hp", 100)))

            taken = 0
            dealt = 0
            for ev in r.get("damage_events") or r.get("events") or []:
                if not isinstance(ev, dict):
                    continue
                if ev.get("type") in ("damage", "hit"):
                    amt = int(ev.get("amount", 0))
                    if int(ev.get("target_id", -1)) == pid:
                        taken += amt
                    if int(ev.get("source_id", -1)) == pid:
                        dealt += amt
            dmg_taken.append(taken)
            dmg_dealt.append(dealt)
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
    args = p.parse_args()

    hmac_key = load_hmac_key(args.hmac_key_file)
    meta = compile_shards(
        args.input,
        args.output,
        human_only=args.human_only,
        hmac_key=hmac_key,
        nonce_ledger=args.nonce_ledger,
        allow_unsigned_insecure=args.allow_unsigned_insecure,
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
