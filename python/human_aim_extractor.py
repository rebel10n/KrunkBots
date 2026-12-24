#!/usr/bin/env python3
"""Extract raw per-tick human aim trajectories from v2 KrunkNative shards.

Design rules:
- Raw finite-difference values only (no smoothing, no interpolation, no synthetic fill).
- Drop any non-finite value (NaN, inf, -inf) instead of writing 0.0, and count drops.
- Verify shard provenance against compile_dataset._is_verified_human and optional
  HMAC-SHA256 / nonce-ledger verification.
- Separate accepted_strict, accepted_structural, and quarantined shards explicitly.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from compile_dataset import (  # noqa: E402
        _is_verified_human,
        _validate_record_integrity,
        load_hmac_key as _load_hmac_key,
        verify_row_hmac as _compile_verify_row_hmac,
    )

    def _verify_row_hmac(raw_line: str, key: bytes, path: Path, lineno: int, rec: Optional[Dict[str, Any]] = None) -> None:
        parsed = rec if rec is not None else json.loads(raw_line)
        _compile_verify_row_hmac(raw_line, parsed, key, path, lineno)
except ModuleNotFoundError:
    # Pure-stdlib mirror of compile_dataset.py helpers so this extractor works
    # even when numpy is not installed in the active Python interpreter.
    _ROW_SIG_RE = re.compile(r'"row_sig":"([0-9a-f]{64})"')

    def _is_verified_human(rec: Dict[str, Any]) -> bool:
        if rec.get("is_human") is not True or rec.get("synthetic") is not False:
            return False
        if rec.get("source") != "server_auth":
            return False
        proof = rec.get("human_proof")
        if not isinstance(proof, dict):
            return False
        if proof.get("attested_env") is not True or proof.get("origin_verified") is not True:
            return False
        if proof.get("crypto_verified") is not True:
            return False
        nonce = proof.get("session_nonce")
        if not isinstance(nonce, str) or len(nonce.strip()) < 8:
            return False
        row_nonce = rec.get("session_nonce")
        if row_nonce is not None and row_nonce != nonce:
            return False
        return True

    def _validate_record_integrity(rec: Dict[str, Any], path: Path, lineno: int) -> None:
        if "dropped_samples" in rec and rec["dropped_samples"] is not None:
            ds = rec["dropped_samples"]
            if isinstance(ds, bool) or not isinstance(ds, int) or ds != 0:
                raise ValueError(f"{path}:{lineno}: non-zero or invalid dropped_samples={ds!r}")
        if (
            "crypto_verified" in rec
            and rec["crypto_verified"] is not True
            and rec.get("is_human") is True
            and rec.get("synthetic") is False
        ):
            raise ValueError(f"{path}:{lineno}: crypto_verified must be true for non-synthetic human row")

    def _load_hmac_key(path: Path) -> bytes:
        raw = path.read_bytes().rstrip(b"\r\n \t")
        if not raw:
            raise ValueError("HMAC key is empty")
        if 32 <= len(raw) <= 128 and len(raw) % 2 == 0:
            try:
                parsed = bytes.fromhex(raw.decode("ascii"))
                if len(parsed) >= 16:
                    return parsed
            except (UnicodeDecodeError, ValueError):
                pass
        return raw

    def _verify_row_hmac(raw_line: str, key: bytes, path: Path, lineno: int, rec: Optional[Dict[str, Any]] = None) -> None:
        _ = rec
        m = _ROW_SIG_RE.search(raw_line)
        if not m:
            raise ValueError(f"{path}:{lineno}: missing row_sig")
        sig_hex = m.group(1)
        canonical = raw_line[: m.start(1)] + ("0" * 64) + raw_line[m.end(1) :]
        expected = hmac.new(key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig_hex):
            raise ValueError(f"{path}:{lineno}: row_sig HMAC mismatch")

INPUT_SHOOT_MASK = 0x0040
INPUT_SCOPE_MASK = 0x0080


def open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, "rt", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wrap_angle_delta(delta: float) -> float:
    return math.atan2(math.sin(delta), math.cos(delta))


MAX_POS_ABS = 100000.0
MAX_VEL_ABS = 10000.0
MAX_ANGLE_ABS = 100.0
MAX_DIST_U = 100000.0


def finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def finite_bounded(val: Any, abs_max: float) -> Optional[float]:
    fv = finite_float(val)
    if fv is None or abs(fv) > abs_max:
        return None
    return fv


def finite_vec3(val: Any, abs_max: float = MAX_POS_ABS) -> Optional[List[float]]:
    if not isinstance(val, list) or len(val) != 3:
        return None
    out: List[float] = []
    for item in val:
        fv = finite_bounded(item, abs_max)
        if fv is None:
            return None
        out.append(fv)
    return out


def compute_aim_angles_to_target(origin: List[float], target: List[float]) -> Optional[Tuple[float, float]]:
    """Compute Krunker (yaw, pitch) radians from origin eye/pos to target pos.

    Matches KrunkNative/shared/src/bot_sense.c::bs_drs:
      p = self.x - target.x, q = self.y - target.y, u = self.z - target.z
      pitch = -atan2(q, sqrt(p*p + u*u))
      yaw   = -atan2(-p, u)
    """
    p = origin[0] - target[0]
    q = origin[1] - target[1]
    u = origin[2] - target[2]
    horiz = math.hypot(p, u)
    if not (math.isfinite(horiz) and math.isfinite(q)):
        return None
    if horiz < 1e-6 and abs(q) < 1e-6:
        return None
    pitch = -math.atan2(q, horiz)
    yaw = -math.atan2(-p, u)
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        return None
    return yaw, pitch


def classify_shard(
    path: Path,
    manifest_verdicts: Dict[str, Dict[str, Any]],
    hmac_key: Optional[bytes],
    seen_nonces_global: Dict[str, str],
) -> Dict[str, Any]:
    """Read one shard, validate integrity/provenance, and extract raw aim samples."""
    file_sha = sha256_file(path)
    meta = manifest_verdicts.get(path.name, {})
    rows: List[Dict[str, Any]] = []
    dropped_nonfinite = 0
    dropped_malformed = 0
    hmac_failures = 0
    verified_human_rows = 0
    unattested_human_rows = 0
    non_human_rows = 0
    duplicate_seq_count = 0
    non_monotonic_t_ms = 0
    seen_seqs: set[int] = set()
    prev_t_ms: Optional[int] = None
    ep_nonce: Optional[str] = None
    nonce_replay = False

    with open_jsonl(path) as fh:
        for lineno, line in enumerate(fh, start=1):
            raw_line = line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                dropped_malformed += 1
                continue
            if not isinstance(rec, dict):
                dropped_malformed += 1
                continue

            # Ignore cheat-mode ticks if explicitly marked.
            if rec.get("god_mode") or rec.get("noclip"):
                continue

            # Check HMAC signature if a key was provided.
            if hmac_key is not None:
                try:
                    _verify_row_hmac(raw_line, hmac_key, path, lineno, rec)
                except ValueError:
                    hmac_failures += 1
                    continue

            try:
                _validate_record_integrity(rec, path, lineno)
            except ValueError:
                dropped_malformed += 1
                continue

            if rec.get("is_human") is not True or rec.get("synthetic") is True:
                non_human_rows += 1
                continue

            if _is_verified_human(rec):
                verified_human_rows += 1
                proof = rec.get("human_proof") or {}
                nonce = str(proof.get("session_nonce", ""))
                match_id = str(rec.get("match_id", ""))
                if ep_nonce is None:
                    ep_nonce = nonce
                    prev_match = seen_nonces_global.get(nonce)
                    if prev_match is not None and prev_match != match_id:
                        nonce_replay = True
                    else:
                        seen_nonces_global[nonce] = match_id
                elif nonce != ep_nonce:
                    nonce_replay = True
            else:
                unattested_human_rows += 1

            # Check required numeric aim fields strictly; drop non-finite or out-of-range values.
            yaw = finite_bounded(rec.get("yaw"), MAX_ANGLE_ABS)
            pitch = finite_bounded(rec.get("pitch"), math.pi + 1e-4)
            aim_val = finite_float(rec.get("aim_val"))
            dt_ms = finite_float(rec.get("client_dt_ms"))
            tick = rec.get("tick")
            t_ms = rec.get("t_ms")
            if yaw is None or pitch is None or dt_ms is None or dt_ms <= 0.0 or dt_ms > 1000.0:
                dropped_nonfinite += 1
                continue
            if aim_val is None:
                # Track missing/non-finite aim_val as dropped instead of substituting 0.0.
                dropped_nonfinite += 1
                continue
            if isinstance(tick, bool) or not isinstance(tick, int):
                dropped_malformed += 1
                continue
            if isinstance(t_ms, bool) or not isinstance(t_ms, int):
                dropped_malformed += 1
                continue

            seq = rec.get("input_seq")
            if isinstance(seq, int) and not isinstance(seq, bool):
                if seq in seen_seqs:
                    duplicate_seq_count += 1
                seen_seqs.add(seq)
            if prev_t_ms is not None and t_ms < prev_t_ms:
                non_monotonic_t_ms += 1
            prev_t_ms = t_ms

            rows.append(rec)

    # Determine effective verdict for this shard.
    verdict = meta.get("validation_verdict")
    reason = meta.get("validation_reason")
    if verdict is None:
        if hmac_failures > 0 or nonce_replay:
            verdict = "quarantined"
            reason = "hmac_or_nonce_failure"
        elif duplicate_seq_count > 0:
            verdict = "quarantined"
            reason = f"duplicate_input_seq({duplicate_seq_count})"
        elif verified_human_rows > 0 and unattested_human_rows == 0:
            verdict = "accepted_strict"
            reason = "verified_human_hmac_and_proof"
        elif len(rows) > 0:
            verdict = "accepted_structural"
            reason = "unattested_human_claim"
        else:
            verdict = "quarantined"
            reason = "no_valid_human_rows"

    # Sort deterministically by (tick, input_seq) only for delta calculation within episode.
    # Duplicate input_seq rows are excluded from delta pairs when computing clean deltas.
    rows.sort(key=lambda r: (int(r["tick"]), int(r.get("input_seq", 0)), int(r["t_ms"])))

    samples: List[Dict[str, Any]] = []
    prev_sample: Optional[Dict[str, Any]] = None
    target_visible_since_ms: Optional[int] = None
    first_acq_ms_events: List[float] = []
    pending_acq = False
    has_damage_channel = False
    has_nearest_enemy = False
    last_acq_ms: Optional[float] = None

    for rec in rows:
        yaw = finite_bounded(rec.get("yaw"), MAX_ANGLE_ABS)
        pitch = finite_bounded(rec.get("pitch"), math.pi + 1e-4)
        aim_val = finite_float(rec.get("aim_val"))
        dt_ms = finite_float(rec.get("client_dt_ms"))
        if yaw is None or pitch is None or aim_val is None or dt_ms is None or dt_ms <= 0.0:
            continue

        tick = int(rec["tick"])
        t_ms = int(rec["t_ms"])
        input_seq = int(rec["input_seq"]) if isinstance(rec.get("input_seq"), int) and not isinstance(rec.get("input_seq"), bool) else None
        input_mask = int(rec.get("input_mask", 0))
        shoot = bool(input_mask & INPUT_SHOOT_MASK)
        scope = bool(input_mask & INPUT_SCOPE_MASK)
        pos = finite_vec3(rec.get("pos"), MAX_POS_ABS)
        weapon_id = rec.get("weapon") if isinstance(rec.get("weapon"), int) and not isinstance(rec.get("weapon"), bool) else None
        recoil_anim_y = finite_bounded(rec.get("recoil_anim_y"), 10.0)
        recoil_mlt = finite_bounded(rec.get("recoil_mlt"), 100.0)

        dmg_events = rec.get("damage_events") or []
        player_id = int(rec.get("player_id", -1))
        hit = False
        headshot = False
        dmg_amount: Optional[float] = None
        dmg_target_id: Optional[int] = None
        if isinstance(dmg_events, list):
            for ev in dmg_events:
                if not isinstance(ev, dict):
                    continue
                ev_type = str(ev.get("type", ""))
                if ev_type in ("hit", "damage", "kill") and int(ev.get("source_id", -2)) == player_id:
                    hit = True
                    has_damage_channel = True
                    if ev.get("headshot") is True or ev.get("crit") is True:
                        headshot = True
                    raw_dmg = finite_bounded(ev.get("damage", ev.get("amount")), 10000.0)
                    if raw_dmg is not None and raw_dmg >= 0.0:
                        dmg_amount = raw_dmg
                    tid = ev.get("target_id")
                    if isinstance(tid, int) and not isinstance(tid, bool):
                        dmg_target_id = tid
        kill_ev = False
        events = rec.get("events") or []
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                if str(ev.get("type", "")) == "kill" and int(ev.get("killer_id", ev.get("source_id", -2))) == player_id:
                    kill_ev = True
                    has_damage_channel = True
        miss: Optional[bool] = None
        if shoot:
            if hit:
                miss = False
            elif has_damage_channel:
                miss = True

        # Inferred target from nearest_enemy if replicated in shard.
        ne = rec.get("nearest_enemy")
        target_info: Optional[Dict[str, Any]] = None
        aim_err_rad: Optional[float] = None
        target_dist_u: Optional[float] = None
        target_ang_vel_rad_s: Optional[float] = None
        time_since_vis_ms: Optional[float] = None
        if isinstance(ne, dict):
            ne_pos = finite_vec3(ne.get("pos"), MAX_POS_ABS)
            ne_vel = finite_vec3(ne.get("vel"), MAX_VEL_ABS)
            raw_los = ne.get("line_of_sight")
            raw_fov = ne.get("in_fov")
            ne_los_verified = isinstance(raw_los, bool)
            ne_los = bool(raw_los) if ne_los_verified else bool(raw_fov) if isinstance(raw_fov, bool) else False
            ne_vis_since = ne.get("visible_since_ms")
            if isinstance(ne_vis_since, bool) or not isinstance(ne_vis_since, int) or ne_vis_since < 0:
                ne_vis_since = None
            if ne_pos is not None:
                has_nearest_enemy = True
                raw_dist = finite_bounded(ne.get("dist_u"), MAX_DIST_U)
                if raw_dist is None and pos is not None:
                    d = math.sqrt((ne_pos[0] - pos[0]) ** 2 + (ne_pos[1] - pos[1]) ** 2 + (ne_pos[2] - pos[2]) ** 2)
                    if math.isfinite(d) and d <= MAX_DIST_U:
                        raw_dist = d
                target_dist_u = raw_dist
                raw_ye = finite_bounded(ne.get("yaw_err_rad"), math.pi + 1e-4)
                raw_pe = finite_bounded(ne.get("pitch_err_rad"), math.pi + 1e-4)
                if raw_ye is not None and raw_pe is not None:
                    err = math.hypot(raw_ye, raw_pe)
                    if math.isfinite(err):
                        aim_err_rad = err
                elif pos is not None:
                    ang = compute_aim_angles_to_target(pos, ne_pos)
                    if ang is not None:
                        dy = wrap_angle_delta(ang[0] - yaw)
                        dp = ang[1] - pitch
                        err = math.hypot(dy, dp)
                        if math.isfinite(err):
                            aim_err_rad = err
                if ne_vel is not None and target_dist_u is not None and target_dist_u > 1e-3:
                    spd = math.sqrt(ne_vel[0] ** 2 + ne_vel[1] ** 2 + ne_vel[2] ** 2)
                    if math.isfinite(spd):
                        target_ang_vel_rad_s = spd / target_dist_u
                target_info = {
                    "target_id": ne.get("target_id") if isinstance(ne.get("target_id"), int) and not isinstance(ne.get("target_id"), bool) else None,
                    "is_ai": bool(ne.get("is_ai", False)),
                    "pos": ne_pos,
                    "vel": ne_vel,
                    "hp": ne.get("hp"),
                    "dist_u": target_dist_u,
                    "in_fov": bool(raw_fov) if isinstance(raw_fov, bool) else ne_los,
                    "line_of_sight": raw_los if ne_los_verified else None,
                    "los_verified": ne_los_verified,
                    "visible_since_ms": ne_vis_since,
                }
                if ne_vis_since is not None and t_ms >= ne_vis_since:
                    time_since_vis_ms = float(t_ms - ne_vis_since)
                if ne_los and target_visible_since_ms is None:
                    target_visible_since_ms = ne_vis_since if ne_vis_since is not None else t_ms
                    pending_acq = True
                elif not ne_los:
                    target_visible_since_ms = None
                    pending_acq = False
                    last_acq_ms = None
                if pending_acq and target_visible_since_ms is not None and (shoot or (aim_err_rad is not None and aim_err_rad < 0.08)):
                    acq_ms = float(t_ms - target_visible_since_ms)
                    if math.isfinite(acq_ms) and acq_ms >= 0.0:
                        first_acq_ms_events.append(acq_ms)
                        last_acq_ms = acq_ms
                    pending_acq = False

        # Raw finite-difference angular velocity (never smoothed).
        dyaw_rad: Optional[float] = None
        dpitch_rad: Optional[float] = None
        vel_yaw: Optional[float] = None
        vel_pitch: Optional[float] = None
        vel_mag: Optional[float] = None
        if prev_sample is not None:
            # Prefer wall-clock dt if strictly positive and within plausible tick range;
            # otherwise fall back to client_dt_ms for same-batch ticks.
            wall_dt_ms = t_ms - prev_sample["t_ms"]
            step_dt_ms = float(wall_dt_ms) if 1 <= wall_dt_ms <= 500 else dt_ms
            if step_dt_ms > 0.0 and math.isfinite(step_dt_ms):
                dt_s = step_dt_ms / 1000.0
                dy = wrap_angle_delta(yaw - prev_sample["yaw"])
                dp = pitch - prev_sample["pitch"]
                vy = dy / dt_s
                vp = dp / dt_s
                vm = math.hypot(vy, vp)
                if math.isfinite(dy) and math.isfinite(dp) and math.isfinite(vy) and math.isfinite(vp) and math.isfinite(vm):
                    dyaw_rad = dy
                    dpitch_rad = dp
                    vel_yaw = vy
                    vel_pitch = vp
                    vel_mag = vm

        sample = {
            "tick": tick,
            "t_ms": t_ms,
            "input_seq": input_seq,
            "dt_ms": dt_ms,
            "yaw": yaw,
            "pitch": pitch,
            "aim_val": aim_val,
            "dyaw_rad": dyaw_rad,
            "dpitch_rad": dpitch_rad,
            "angular_vel_yaw_rad_s": vel_yaw,
            "angular_vel_pitch_rad_s": vel_pitch,
            "angular_vel_rad_s": vel_mag,
            "shoot": shoot,
            "scope": scope,
            "hit": hit,
            "headshot": headshot,
            "kill": kill_ev,
            "damage": dmg_amount,
            "miss": miss,
            "weapon_id": weapon_id,
            "recoil_anim_y": recoil_anim_y,
            "recoil_mlt": recoil_mlt,
            "dmg_target_id": dmg_target_id,
            "nearest_enemy": target_info,
            "target_dist_u": target_dist_u,
            "target_ang_vel_rad_s": target_ang_vel_rad_s,
            "time_since_vis_ms": time_since_vis_ms,
            "last_acq_ms": last_acq_ms,
            "aim_error_rad": aim_err_rad,
        }
        samples.append(sample)
        prev_sample = sample

    return {
        "shard_file": path.name,
        "shard_sha256": file_sha,
        "validation_verdict": verdict,
        "validation_reason": reason,
        "server_build": meta.get("server_build", "unknown"),
        "match_id": rows[0].get("match_id") if rows else None,
        "round_id": rows[0].get("round_id") if rows else None,
        "player_id": rows[0].get("player_id") if rows else None,
        "map_name": rows[0].get("map_name") if rows else None,
        "raw_human_rows": len(rows),
        "verified_human_rows": verified_human_rows,
        "unattested_human_rows": unattested_human_rows,
        "non_human_rows_skipped": non_human_rows,
        "dropped_nonfinite": dropped_nonfinite,
        "dropped_malformed": dropped_malformed,
        "hmac_failures": hmac_failures,
        "duplicate_input_seq_count": duplicate_seq_count,
        "non_monotonic_t_ms_count": non_monotonic_t_ms,
        "nonce_replay": nonce_replay,
        "has_nearest_enemy": has_nearest_enemy,
        "has_damage_channel": has_damage_channel,
        "time_to_first_acquisition_ms": first_acq_ms_events,
        "samples": samples,
    }


def load_manifest_verdicts(manifest_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if manifest_path is None or not manifest_path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with open(manifest_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            fn = rec.get("filename") or rec.get("shard_file")
            if not fn:
                rp = rec.get("remote_path") or rec.get("local_path") or ""
                fn = Path(rp).name if rp else None
            if fn:
                out[str(fn)] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract raw human aim trajectories from v2 shards")
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None, help="Optional upload_manifest.jsonl for verdict metadata")
    ap.add_argument("--output", type=Path, required=True, help="Output extracted trajectories JSON path")
    ap.add_argument(
        "--mode",
        choices=("strict", "structural", "all"),
        default="strict",
        help="strict: accepted_strict only; structural: accepted_strict+accepted_structural; all: include quarantined (tagged)",
    )
    ap.add_argument("--hmac-key", type=Path, default=None, help="Optional HMAC-SHA256 key file for row_sig verification")
    args = ap.parse_args()

    shard_files = sorted(args.shards_dir.glob("*.jsonl.gz")) + sorted(args.shards_dir.glob("*.jsonl"))
    if not shard_files:
        print(f"error: no shards found in {args.shards_dir}", file=sys.stderr)
        return 1

    manifest_verdicts = load_manifest_verdicts(args.manifest)
    hmac_key = _load_hmac_key(args.hmac_key) if args.hmac_key is not None else None
    seen_nonces_global: Dict[str, str] = {}

    extracted: List[Dict[str, Any]] = []
    verdict_counts = {"accepted_strict": 0, "accepted_structural": 0, "quarantined": 0}
    total_samples = 0
    total_nonfinite = 0
    for sf in shard_files:
        ep = classify_shard(sf, manifest_verdicts, hmac_key, seen_nonces_global)
        v = ep["validation_verdict"]
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        total_nonfinite += ep["dropped_nonfinite"]

        include = (
            (args.mode == "strict" and v == "accepted_strict")
            or (args.mode == "structural" and v in ("accepted_strict", "accepted_structural"))
            or (args.mode == "all")
        )
        if include:
            extracted.append(ep)
            total_samples += len(ep["samples"])

    payload = {
        "schema_version": "2.0.0",
        "mode": args.mode,
        "shards_dir": str(args.shards_dir),
        "manifest_path": str(args.manifest) if args.manifest else None,
        "manifest_sha256": sha256_file(args.manifest) if (args.manifest and args.manifest.exists()) else None,
        "shards_scanned": len(shard_files),
        "shards_included": len(extracted),
        "verdict_shard_counts": verdict_counts,
        "total_samples_included": total_samples,
        "total_dropped_nonfinite": total_nonfinite,
        "episodes": extracted,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    print(
        f"[human_aim_extractor] mode={args.mode} scanned={len(shard_files)} included={len(extracted)} "
        f"verdicts={verdict_counts} samples={total_samples} dropped_nonfinite={total_nonfinite} out={args.output}"
    )
    if args.mode == "strict" and total_samples == 0:
        print("error: no accepted_strict human aim samples available", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
