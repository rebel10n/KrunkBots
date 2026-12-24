#!/usr/bin/env python3
"""Build a KrunkBots reference distribution JSON from v2 .jsonl.gz shards.

Computes exact empirical distributions for:
  - jump_interval_ms_samples
  - strafe_angle_deg_samples
  - speed_curve_bins_1s_ups
  - ref_jump_interval_error_ms
  - ref_imperfection_rate
And records exact provenance counts (real human vs scripted_human_proxy).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np


from compile_dataset import _is_verified_human, _validate_episode_stream, _validate_record_integrity
from trainer import is_imperfect_jump_dwell

IDEAL_FLAT_BHOP_MS = 966.6667


def open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, "rt", encoding="utf-8")


def subsample_sorted(vals: List[float], max_n: int = 500) -> List[float]:
    if not vals:
        return []
    arr = np.sort(np.array(vals, dtype=np.float64))
    if len(arr) <= max_n:
        return [round(float(x), 3) for x in arr]
    idx = np.linspace(0, len(arr) - 1, max_n).round().astype(int)
    return [round(float(arr[i]), 3) for i in idx]


def main() -> int:
    p = argparse.ArgumentParser(description="Build reference JSON from v2 JSONL.gz shards")
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-id", type=str, default="scripted_proxy_v1")
    args = p.parse_args()

    shard_files = sorted(args.shards_dir.glob("*.jsonl.gz")) + sorted(args.shards_dir.glob("*.jsonl"))
    if not shard_files:
        print(f"no shards found in {args.shards_dir}", file=sys.stderr)
        return 1

    episodes: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    maps_seen: Set[str] = set()
    real_human_rows = 0
    scripted_proxy_rows = 0
    bot_rows = 0
    total_rows = 0
    airborne_ticks = 0
    damage_events_count = 0
    tick_rate_hz = 30

    for sf in shard_files:
        with open_jsonl(sf) as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                total_rows += 1
                if r.get("god_mode") or r.get("noclip"):
                    continue
                _validate_record_integrity(r, sf, lineno)
                src = str(r.get("source", "unknown"))
                is_syn = bool(r.get("synthetic", False)) or src == "scripted_human_proxy"
                if not bool(r.get("is_human", False)):
                    bot_rows += 1
                    continue
                if is_syn:
                    scripted_proxy_rows += 1
                elif _is_verified_human(r):
                    real_human_rows += 1
                else:
                    # Do not count unverified human claims as real human rows.
                    scripted_proxy_rows += 1

                maps_seen.add(str(r.get("map_name", "unknown")))
                tick_rate_hz = int(r.get("tick_rate_hz", 30))
                if not bool(r.get("on_ground", True)):
                    airborne_ticks += 1
                damage_events_count += len(r.get("damage_events") or [])

                key = (str(r.get("match_id", "")), str(r.get("round_id", "")), int(r.get("player_id", 1)))
                episodes.setdefault(key, []).append(r)

    jump_intervals_ms: List[float] = []
    jump_errors_ms: List[float] = []
    strafe_angles_deg: List[float] = []
    speed_bin_sum = [0.0] * 10
    speed_bin_cnt = [0] * 10
    chained_hops_total = 0
    chained_hops_imperfect = 0
    total_jump_events = 0

    seen_nonces_by_match: Dict[str, str] = {}
    for key in sorted(episodes.keys()):
        recs = sorted(episodes[key], key=lambda x: (int(x.get("tick", 0)), int(x.get("input_seq", 0))))
        _validate_episode_stream(key, recs, seen_nonces_by_match, require_human_proof=False)
        prev_jump_tick: int | None = None
        for idx, r in enumerate(recs):
            dt_s = float(r.get("client_dt_ms", 33.3333)) / 1000.0
            life_s = idx * dt_s
            vel = r.get("vel", [0.0, 0.0, 0.0])
            hspd = math.hypot(float(vel[0]), float(vel[2]))
            if life_s < 10.0:
                b = min(int(math.floor(life_s)), 9)
                speed_bin_sum[b] += hspd
                speed_bin_cnt[b] += 1

            # Airborne strafe angle relative to Krunker forward vector (-sin(yaw), -cos(yaw)).
            on_ground = bool(r.get("on_ground", True))
            mask = int(r.get("input_mask", 0))
            strafe_active = bool(mask & (0x0004 | 0x0008))
            if not on_ground and strafe_active and hspd > 10.0:
                yaw = float(r.get("yaw", 0.0))
                fx, fz = -math.sin(yaw), -math.cos(yaw)
                vx, vz = float(vel[0]), float(vel[2])
                cross = fx * vz - fz * vx
                dot = fx * vx + fz * vz
                ang_deg = abs(math.degrees(math.atan2(cross, dot)))
                strafe_angles_deg.append(ang_deg)

            je = r.get("jump_event")
            if isinstance(je, dict):
                total_jump_events += 1
                t_idx = int(r.get("tick", idx))
                if prev_jump_tick is not None:
                    dt_jump_ms = (t_idx - prev_jump_tick) * (1000.0 / tick_rate_hz)
                    if 0.0 < dt_jump_ms <= 2000.0:
                        chained_hops_total += 1
                        jump_intervals_ms.append(dt_jump_ms)
                        jump_errors_ms.append(abs(dt_jump_ms - IDEAL_FLAT_BHOP_MS))
                        dwell = je.get("ground_dwell_ms")
                        vpre = float(je.get("horiz_speed_pre", hspd))
                        vpost = float(je.get("horiz_speed_post", hspd))
                        speed_ratio = vpost / max(vpre, 1e-6)
                        if (dwell is not None and is_imperfect_jump_dwell(float(dwell))) or speed_ratio < 0.90:
                            chained_hops_imperfect += 1
                prev_jump_tick = t_idx

    speed_curve = [
        round(speed_bin_sum[i] / speed_bin_cnt[i], 3) if speed_bin_cnt[i] > 0 else 0.0
        for i in range(10)
    ]
    ref_err = float(np.median(jump_errors_ms)) if jump_errors_ms else 0.0
    ref_imp = (chained_hops_imperfect / chained_hops_total) if chained_hops_total > 0 else 0.0
    is_real_human = real_human_rows > 0 and scripted_proxy_rows == 0

    ref = {
        "reference_id": args.reference_id,
        "provisional": not is_real_human,
        "reference_type": "real_human" if is_real_human else "scripted_human_proxy",
        "created_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "tick_rate_hz": tick_rate_hz,
        "class_index": 0,
        "warning": (
            "Real human server telemetry reference."
            if is_real_human
            else "SCRIPTED HUMAN PROXY reference captured through the real Room::handle_packet ClientPacket::Input path. NOT real human-played telemetry; replace with real human sessions when available."
        ),
        "provenance": {
            "shards_count": len(shard_files),
            "rounds": len(episodes),
            "maps": sorted(maps_seen),
            "total_rows": total_rows,
            "real_human_rows": real_human_rows,
            "scripted_proxy_rows": scripted_proxy_rows,
            "bot_rows_excluded": bot_rows,
            "airborne_ticks": airborne_ticks,
            "total_jump_events": total_jump_events,
            "chained_hops": chained_hops_total,
            "chained_hops_imperfect": chained_hops_imperfect,
            "damage_events": damage_events_count,
        },
        "ideal_flat_bhop_ms": IDEAL_FLAT_BHOP_MS,
        "ref_jump_interval_error_ms": round(ref_err, 3),
        "ref_imperfection_rate": round(ref_imp, 4),
        "jump_interval_ms_samples": subsample_sorted(jump_intervals_ms, 500),
        "strafe_angle_deg_samples": subsample_sorted(strafe_angles_deg, 500),
        "speed_curve_bins_1s_ups": speed_curve,
        "scoring_scales": {
            "w_jump_w1": 0.30,
            "w_strafe_w1": 0.20,
            "w_speed_curve": 0.20,
            "w_imperfection": 0.15,
            "w_timing_err": 0.15,
            "sigma_jump_ms": 120.0,
            "sigma_strafe_deg": 25.0,
            "sigma_speed_rel": 0.35,
            "sigma_imp": 0.20,
            "sigma_err_ms": 100.0,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ref["provenance"], indent=2))
    print(f"[ref] wrote {args.output} (err={ref['ref_jump_interval_error_ms']}ms imp={ref['ref_imperfection_rate']*100:.2f}% real_human={is_real_human})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
