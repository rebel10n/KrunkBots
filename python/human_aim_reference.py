#!/usr/bin/env python3
"""Build the empirical human aim reference JSON from extracted raw trajectories.

Outputs a reference JSON compatible with the KrunkBots harness reference format,
with sample sizes, 95% confidence intervals, exact shard provenance, and explicit
status tags for any dimension missing required telemetry fields (for example
nearest_enemy or damage_events). Never fabricates missing data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_list(vals: List[float]) -> List[float]:
    return [float(x) for x in vals if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]


def _percentile_sorted(svals: List[float], q: float) -> float:
    n = len(svals)
    if n == 1:
        return svals[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return svals[lo] + (svals[hi] - svals[lo]) * frac


def _median_sorted(svals: List[float]) -> float:
    n = len(svals)
    mid = n // 2
    if n % 2 == 1:
        return svals[mid]
    return 0.5 * (svals[mid - 1] + svals[mid])


def mean_ci95(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_low": None, "ci95_high": None}
    mean = sum(vals) / n
    if n == 1:
        return {"n": 1, "mean": round(mean, 6), "sd": 0.0, "ci95_low": round(mean, 6), "ci95_high": round(mean, 6)}
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    # Normal approximation for large n; conservative Student-t multiplier for n < 30.
    z = 1.959963984540054
    if n < 30:
        t_table = {
            2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
            9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145,
            16: 2.131, 17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093, 21: 2.086, 22: 2.080,
            23: 2.074, 24: 2.069, 25: 2.064, 26: 2.060, 27: 2.056, 28: 2.052, 29: 2.048,
        }
        z = t_table.get(n, 2.045)
    half = z * (sd / math.sqrt(n))
    return {
        "n": n,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "ci95_low": round(mean - half, 6),
        "ci95_high": round(mean + half, 6),
    }


def median_bootstrap_ci95(vals: List[float], n_boot: int = 400, seed: int = 20261224) -> Dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "median": None, "ci95_low": None, "ci95_high": None}
    svals = sorted(vals)
    med = _median_sorted(svals)
    if n == 1:
        return {"n": 1, "median": round(med, 6), "ci95_low": round(med, 6), "ci95_high": round(med, 6)}
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        sample.sort()
        boots.append(_median_sorted(sample))
    boots.sort()
    lo = _percentile_sorted(boots, 2.5)
    hi = _percentile_sorted(boots, 97.5)
    return {
        "n": n,
        "median": round(med, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
    }


def percentiles(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {k: None for k in ("p10", "p25", "p50", "p75", "p90", "p95", "p99", "max")}
    svals = sorted(vals)
    keys_qs = (("p10", 10.0), ("p25", 25.0), ("p50", 50.0), ("p75", 75.0), ("p90", 90.0), ("p95", 95.0), ("p99", 99.0), ("max", 100.0))
    return {k: round(_percentile_sorted(svals, q), 6) for k, q in keys_qs}


def summarize_distribution(vals: List[float], status_if_empty: str) -> Dict[str, Any]:
    arr = finite_list(vals)
    if not arr:
        return {
            "status": status_if_empty,
            "n": 0,
            "mean_interval": mean_ci95(arr),
            "median_interval": median_bootstrap_ci95(arr),
            "percentiles": percentiles(arr),
        }
    return {
        "status": "measured",
        "n": len(arr),
        "mean_interval": mean_ci95(arr),
        "median_interval": median_bootstrap_ci95(arr),
        "percentiles": percentiles(arr),
    }


def detect_flicks_and_overshoots(
    episodes: List[Dict[str, Any]],
    flick_start_rad_s: float = 1.5,
    flick_settle_rad_s: float = 0.5,
    overshoot_window_ms: float = 200.0,
) -> Tuple[List[float], List[float]]:
    """Detect contiguous high-speed aim turns (flicks) and post-flick reversals (overshoots).

    This operates on raw finite-difference angular velocities without smoothing.
    A flick starts when angular_vel_rad_s >= flick_start_rad_s and ends at the first
    subsequent tick where angular_vel_rad_s < flick_settle_rad_s.
    """
    flick_times_ms: List[float] = []
    overshoot_ratios: List[float] = []

    for ep in episodes:
        samples = ep.get("samples") or []
        i = 0
        n = len(samples)
        while i < n:
            s = samples[i]
            v = s.get("angular_vel_rad_s")
            if v is None or not math.isfinite(v) or v < flick_start_rad_s:
                i += 1
                continue
            start_idx = i
            start_t = int(s["t_ms"])
            net_dyaw = 0.0
            net_dpitch = 0.0
            j = i
            while j < n:
                sj = samples[j]
                vj = sj.get("angular_vel_rad_s")
                if vj is None or not math.isfinite(vj) or vj < flick_settle_rad_s:
                    break
                dy = sj.get("dyaw_rad")
                dp = sj.get("dpitch_rad")
                if dy is not None and math.isfinite(dy):
                    net_dyaw += dy
                if dp is not None and math.isfinite(dp):
                    net_dpitch += dp
                j += 1
            if j > start_idx and j < n:
                end_t = int(samples[j]["t_ms"])
                dur_ms = float(end_t - start_t)
                flick_mag = math.hypot(net_dyaw, net_dpitch)
                if dur_ms > 0.0 and dur_ms <= 2000.0 and flick_mag >= 0.05:
                    flick_times_ms.append(dur_ms)
                    # Measure opposite-direction correction within overshoot_window_ms.
                    rev_proj = 0.0
                    ux = net_dyaw / flick_mag
                    uy = net_dpitch / flick_mag
                    k = j
                    while k < n and (int(samples[k]["t_ms"]) - end_t) <= overshoot_window_ms:
                        dyk = samples[k].get("dyaw_rad")
                        dpk = samples[k].get("dpitch_rad")
                        if dyk is not None and dpk is not None and math.isfinite(dyk) and math.isfinite(dpk):
                            proj = dyk * ux + dpk * uy
                            if proj < 0.0:
                                rev_proj += -proj
                        k += 1
                    ratio = rev_proj / flick_mag
                    if math.isfinite(ratio) and ratio <= 2.0:
                        overshoot_ratios.append(ratio)
            i = max(j + 1, i + 1)

    return flick_times_ms, overshoot_ratios


def build_calibration_mapping() -> Dict[str, Any]:
    """Map human aim distribution metrics to exact bot aim parameters in C11 and Rust."""
    return {
        "krunknative_c11": {
            "files": [
                "/home/dev/src/KrunkNative/shared/src/bot_sense.c",
                "/home/dev/src/KrunkNative/shared/src/bots.c",
            ],
            "parameters": [
                {
                    "human_metric": "tracking_error_rad (p50 / p90)",
                    "target_param": "BotSenseProfile.aim_error_locked / aim_error",
                    "file": "KrunkNative/shared/src/bot_sense.c",
                    "lines": "143-150, 553-556",
                    "mapping": "Set aim_error_locked = tracking_error_rad.p50 and aim_error = tracking_error_rad.p90 (requires nearest_enemy telemetry; currently unmeasured).",
                },
                {
                    "human_metric": "reaction_latency_ms (p50)",
                    "target_param": "BotSenseProfile.reaction_ms",
                    "file": "KrunkNative/shared/src/bot_sense.c",
                    "lines": "143-150, 584-585",
                    "mapping": "Set reaction_ms = reaction_latency_ms.p50; keep hot-switch multiplier 0.35x until hot-switch samples are measured (requires nearest_enemy LOS onset).",
                },
                {
                    "human_metric": "aim_error_vs_target_angular_velocity (slope)",
                    "target_param": "angular error multiplier (currently hardcoded 0.35f)",
                    "file": "KrunkNative/shared/src/bot_sense.c",
                    "lines": "624-637",
                    "mapping": "Replace constant 0.35f with empirical OLS slope of tracking_error_rad / baseline vs target angular speed (rad/s) clamped to [0, 3.0] rad/s.",
                },
                {
                    "human_metric": "angular_speed_rad_s (p95 nonzero)",
                    "target_param": "BotSenseProfile.track_rate / slew cap",
                    "file": "KrunkNative/shared/src/bot_sense.c",
                    "lines": "143-150",
                    "mapping": "Calibrate per-tier track_rate against human nonzero angular speed percentiles (p50 normal, p75 hard, p95 max).",
                },
                {
                    "human_metric": "accuracy_vs_time_since_acquisition",
                    "target_param": "BotSenseProfile.aim_decay",
                    "file": "KrunkNative/shared/src/bot_sense.c",
                    "lines": "553-556",
                    "mapping": "Fit exponential decay aim_decay from tracking error / hit rate vs lock_ms curve.",
                },
                {
                    "human_metric": "overshoot_ratio (p50)",
                    "target_param": "err_ease time constant (currently 120.0f ms)",
                    "file": "KrunkNative/shared/src/bot_sense.c",
                    "lines": "642-644",
                    "mapping": "Replace overdamped exponential ease with underdamped second-order step response when overshoot_ratio > 0.05.",
                },
                {
                    "human_metric": "BotProfile reaction + attack_delay",
                    "target_param": "bot_profile() / bot->reaction",
                    "file": "KrunkNative/shared/src/bots.c",
                    "lines": "1592-1596, 1789-1790",
                    "mapping": "Align k_easy/k_normal/k_hard/k_max reaction sums with human reaction_latency_ms quartiles once measured.",
                },
            ],
        },
        "krunkrust": {
            "files": [
                "/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs",
            ],
            "parameters": [
                {
                    "human_metric": "angular_speed_yaw_rad_s / pitch (p95 nonzero)",
                    "target_param": "MAX_AIM_YAW_RATE (7.5), MAX_AIM_PITCH_RATE (5.5), BotSkillProfile.aim_yaw_rate / aim_pitch_rate",
                    "file": "KrunkRust/engine/kr-server/src/simbots.rs",
                    "lines": "50-52, 244-245, 278-336",
                    "mapping": "Set Novice=p50, Casual=p75, Skilled=p90, Pro=p95 of measured nonzero yaw/pitch angular speed.",
                },
                {
                    "human_metric": "flick_time_ms / angular_speed_rad_s (p99 vs p75)",
                    "target_param": "FLICK_YAW_MULT (1.45), aim_curve_step()",
                    "file": "KrunkRust/engine/kr-server/src/simbots.rs",
                    "lines": "54, 1379-1391",
                    "mapping": "Set FLICK_YAW_MULT = flick_peak_speed / steady_track_speed once target-referenced flicks are available.",
                },
                {
                    "human_metric": "tracking_error_rad (p50)",
                    "target_param": "BotSkillProfile.aim_jitter_rad",
                    "file": "KrunkRust/engine/kr-server/src/simbots.rs",
                    "lines": "246, 280-337",
                    "mapping": "Replace hardcoded uniform/gaussian jitter (0.14/0.075/0.03/0.0) with empirical tracking error distribution quantiles.",
                },
                {
                    "human_metric": "reaction_latency_ms (p50)",
                    "target_param": "BotSkillProfile.reaction_delay_s",
                    "file": "KrunkRust/engine/kr-server/src/simbots.rs",
                    "lines": "247, 281-338",
                    "mapping": "Replace hardcoded 0.45/0.28/0.16/0.08 s with human reaction_latency_ms quartiles / 1000.0.",
                },
            ],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build human aim reference JSON from extracted trajectories")
    ap.add_argument("--extracted", type=Path, required=True, help="Output JSON from human_aim_extractor.py")
    ap.add_argument("--output", type=Path, required=True, help="Output human_aim_reference.json path")
    ap.add_argument("--reference-id", type=str, default="human_aim_v0_prefix_unattested")
    args = ap.parse_args()

    data = json.loads(args.extracted.read_text(encoding="utf-8"))
    episodes = data.get("episodes") or []

    all_speed: List[float] = []
    nz_speed: List[float] = []
    nz_yaw_speed: List[float] = []
    nz_pitch_speed: List[float] = []
    tracking_errors: List[float] = []
    target_dists: List[float] = []
    recoil_climbs: List[float] = []
    acq_times_ms: List[float] = []
    aim_vals: List[float] = []
    shoot_count = 0
    hit_count = 0
    headshot_count = 0
    kill_count = 0
    ads_count = 0
    err_vs_vel_pairs: List[Tuple[float, float]] = []
    weapon_stats: Dict[str, Dict[str, int]] = {}
    acq_bin_edges = [(0.0, 200.0, "0_200"), (200.0, 400.0, "200_400"), (400.0, 700.0, "400_700"), (700.0, 1500.0, "700_1500"), (1500.0, 1e12, "1500_plus")]
    acq_bins: Dict[str, Dict[str, int]] = {label: {"shots": 0, "hits": 0} for _, _, label in acq_bin_edges}
    has_any_damage_channel = False
    has_any_nearest_enemy = False

    shard_provenance: List[Dict[str, Any]] = []
    for ep in episodes:
        if ep.get("has_damage_channel"):
            has_any_damage_channel = True
        if ep.get("has_nearest_enemy"):
            has_any_nearest_enemy = True
        shard_provenance.append(
            {
                "shard_file": ep.get("shard_file"),
                "shard_sha256": ep.get("shard_sha256"),
                "validation_verdict": ep.get("validation_verdict"),
                "validation_reason": ep.get("validation_reason"),
                "server_build": ep.get("server_build"),
                "samples": len(ep.get("samples") or []),
                "dropped_nonfinite": ep.get("dropped_nonfinite", 0),
                "has_nearest_enemy": bool(ep.get("has_nearest_enemy", False)),
                "has_damage_channel": bool(ep.get("has_damage_channel", False)),
            }
        )
        for t_acq in ep.get("time_to_first_acquisition_ms") or []:
            if isinstance(t_acq, (int, float)) and math.isfinite(float(t_acq)):
                acq_times_ms.append(float(t_acq))

        for s in ep.get("samples") or []:
            wid = s.get("weapon_id")
            wkey = str(wid) if isinstance(wid, int) and not isinstance(wid, bool) else "unknown"
            ws = weapon_stats.setdefault(wkey, {"ticks": 0, "shots": 0, "hits": 0, "headshots": 0, "kills": 0})
            ws["ticks"] += 1
            av = s.get("aim_val")
            if isinstance(av, (int, float)) and math.isfinite(float(av)):
                aim_vals.append(float(av))
                if float(av) < 0.99:
                    ads_count += 1
            if s.get("shoot"):
                shoot_count += 1
                ws["shots"] += 1
                tsv = s.get("time_since_vis_ms")
                if tsv is None:
                    tsv = s.get("last_acq_ms")
                if isinstance(tsv, (int, float)) and math.isfinite(float(tsv)) and float(tsv) >= 0.0:
                    for lo, hi, label in acq_bin_edges:
                        if lo <= float(tsv) < hi:
                            acq_bins[label]["shots"] += 1
                            if s.get("hit"):
                                acq_bins[label]["hits"] += 1
                            break
            if s.get("hit"):
                hit_count += 1
                ws["hits"] += 1
                if s.get("headshot"):
                    headshot_count += 1
                    ws["headshots"] += 1
            if s.get("kill"):
                kill_count += 1
                ws["kills"] += 1
            ry = s.get("recoil_anim_y")
            rm = s.get("recoil_mlt")
            if isinstance(ry, (int, float)) and math.isfinite(float(ry)):
                mult = float(rm) if isinstance(rm, (int, float)) and math.isfinite(float(rm)) else 1.0
                climb = float(ry) * mult
                if math.isfinite(climb):
                    recoil_climbs.append(climb)
            td = s.get("target_dist_u")
            if isinstance(td, (int, float)) and math.isfinite(float(td)):
                target_dists.append(float(td))
            vm = s.get("angular_vel_rad_s")
            vy = s.get("angular_vel_yaw_rad_s")
            vp = s.get("angular_vel_pitch_rad_s")
            if isinstance(vm, (int, float)) and math.isfinite(float(vm)):
                all_speed.append(float(vm))
                if float(vm) > 0.0:
                    nz_speed.append(float(vm))
                    if isinstance(vy, (int, float)) and math.isfinite(float(vy)):
                        nz_yaw_speed.append(abs(float(vy)))
                    if isinstance(vp, (int, float)) and math.isfinite(float(vp)):
                        nz_pitch_speed.append(abs(float(vp)))
            ae = s.get("aim_error_rad")
            if isinstance(ae, (int, float)) and math.isfinite(float(ae)):
                tracking_errors.append(float(ae))
                tav = s.get("target_ang_vel_rad_s")
                if isinstance(tav, (int, float)) and math.isfinite(float(tav)):
                    err_vs_vel_pairs.append((float(tav), float(ae)))
                else:
                    ne = s.get("nearest_enemy")
                    if isinstance(ne, dict) and isinstance(ne.get("vel"), list):
                        ne_vel = ne["vel"]
                        spd = math.sqrt(sum(float(x) ** 2 for x in ne_vel))
                        if math.isfinite(spd):
                            err_vs_vel_pairs.append((spd, float(ae)))

    flick_times_ms, overshoot_ratios = detect_flicks_and_overshoots(episodes)

    acq_bins_out = []
    if hit_count > 0 or (has_any_damage_channel and shoot_count > 0):
        for lo, hi, label in acq_bin_edges:
            b = acq_bins[label]
            if b["shots"] > 0:
                acq_bins_out.append({
                    "window_ms": label,
                    "shots": b["shots"],
                    "hits": b["hits"],
                    "hit_rate": round(b["hits"] / b["shots"], 6),
                })

    verdict_counts = data.get("verdict_shard_counts") or {}
    has_strict = verdict_counts.get("accepted_strict", 0) > 0 and data.get("mode") == "strict"

    ref = {
        "schema_version": "2.0.0",
        "reference_id": args.reference_id,
        "generated_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provisional": not has_strict,
        "accepted_strict_only": has_strict,
        "warning": (
            "Cryptographically signed human reference."
            if has_strict
            else "PROVISIONAL: built from pre-fix unattested shards (0 accepted_strict shards available). Re-run with --mode strict once signed v10_bridge shards are collected."
        ),
        "provenance": {
            "extraction_mode": data.get("mode"),
            "shards_scanned": data.get("shards_scanned", 0),
            "shards_included": len(episodes),
            "verdict_shard_counts": verdict_counts,
            "manifest_path": data.get("manifest_path"),
            "manifest_sha256": data.get("manifest_sha256"),
            "total_samples_included": data.get("total_samples_included", 0),
            "total_dropped_nonfinite": data.get("total_dropped_nonfinite", 0),
            "has_nearest_enemy_shards": has_any_nearest_enemy,
            "has_damage_channel_shards": has_any_damage_channel,
            "shoot_ticks": shoot_count,
            "hit_events": hit_count,
            "headshot_events": headshot_count,
            "kill_events": kill_count,
            "ads_ticks_lt_099": ads_count,
            "weapon_stratification": weapon_stats,
            "shards": shard_provenance,
        },
        "distributions": {
            "angular_speed_rad_s_all": summarize_distribution(all_speed, "insufficient_data"),
            "angular_speed_rad_s_nonzero": summarize_distribution(nz_speed, "insufficient_data_no_camera_motion"),
            "angular_speed_yaw_abs_rad_s_nonzero": summarize_distribution(nz_yaw_speed, "insufficient_data_no_yaw_motion"),
            "angular_speed_pitch_abs_rad_s_nonzero": summarize_distribution(nz_pitch_speed, "insufficient_data_no_pitch_motion"),
            "tracking_error_rad": summarize_distribution(tracking_errors, "insufficient_data_missing_nearest_enemy"),
            "target_dist_u": summarize_distribution(target_dists, "insufficient_data_missing_nearest_enemy"),
            "recoil_climb_rad": summarize_distribution(recoil_climbs, "insufficient_data_missing_recoil_telemetry"),
            "flick_time_ms": summarize_distribution(flick_times_ms, "insufficient_data_no_flick_bursts"),
            "reaction_latency_ms": summarize_distribution(acq_times_ms, "insufficient_data_missing_nearest_enemy"),
            "overshoot_ratio": summarize_distribution(overshoot_ratios, "insufficient_data_no_flick_bursts"),
            "hit_rate": {
                "status": "measured" if (has_any_damage_channel and shoot_count > 0) else "insufficient_data_missing_hit_events",
                "n_shots": shoot_count,
                "n_hits": hit_count,
                "value": round(hit_count / shoot_count, 6) if (has_any_damage_channel and shoot_count > 0) else None,
            },
            "headshot_rate": {
                "status": "measured" if hit_count > 0 else "insufficient_data_missing_hit_events",
                "n_hits": hit_count,
                "n_headshots": headshot_count,
                "value": round(headshot_count / hit_count, 6) if hit_count > 0 else None,
            },
            "accuracy_vs_time_since_acquisition": {
                "status": "measured" if acq_bins_out else "insufficient_data_missing_target_and_hit_events",
                "n_shots": shoot_count,
                "n_hits": hit_count,
                "bins_ms": acq_bins_out,
            },
            "aim_error_vs_target_angular_velocity": {
                "status": "measured" if err_vs_vel_pairs else "insufficient_data_missing_nearest_enemy",
                "n": len(err_vs_vel_pairs),
                "bins": [],
            },
            "aim_val_ads": summarize_distribution(aim_vals, "insufficient_data"),
        },
        "calibration_mapping": build_calibration_mapping(),
        "honest_limit": (
            "Signed human shards are a strong behavioral signal, not cryptographic proof of human identity. "
            "The Origin header is spoofable by a non-browser WebSocket client, environment variables are forgeable by the process owner, "
            "there is no account binding, and TRACE_MAX_TOTAL_BYTES is per-process rather than an OS quota. "
            "This reference is versioned and must be re-measured as new signed shards arrive."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")
    ref_sha = sha256_file(args.output)
    print(f"[human_aim_reference] wrote {args.output}")
    print(f"[human_aim_reference] sha256={ref_sha}")
    print(
        f"[human_aim_reference] shards={len(episodes)} samples={data.get('total_samples_included', 0)} "
        f"nz_speed_n={len(nz_speed)} flicks_n={len(flick_times_ms)} overshoots_n={len(overshoot_ratios)} "
        f"tracking_err_n={len(tracking_errors)} strict={has_strict}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
