"""Run the KrunkNative 8-drill aim benchmark across all policies and emit JSON + summary.

Usage:
    python3 /home/dev/src/krunkbots/python/aim_bench.py --episodes 200 --seed 20261224
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional

from aim_drills import DRILL_RUNNERS, DRILLS, TICK_RATE_HZ
from aim_models import ALL_MODEL_NAMES, make_model


def aggregate(rows: List[Dict[str, Optional[float]]]) -> Dict[str, Dict[str, float]]:
    keys = sorted({k for r in rows for k, v in r.items() if v is not None})
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if not vals:
            continue
        s = sorted(vals)
        p95_idx = min(len(s) - 1, int(math.floor((len(s) - 1) * 0.95)))
        out[k] = {
            "n": len(vals),
            "mean": round(statistics.fmean(vals), 4),
            "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "p95": round(s[p95_idx], 4),
        }
    return out


def compute_composite_score(per_drill: Dict[str, Dict[str, Dict[str, float]]]) -> float:
    """0-100 composite accuracy score averaged across the 7 hit-accuracy drills."""
    acc_keys = [
        ("d1_acquire_rest", "acc_200ms"),
        ("d2_flick_static", "hit_acc"),
        ("d3_track_strafe", "track_hit_acc"),
        ("d4_reaction_pop", "hit_acc"),
        ("d6_spray_burst", "spray_acc"),
        ("d7_miss_recovery", "recovery_hit_acc"),
        ("d8_target_transfer", "acc_500ms"),
    ]
    vals = []
    for d_id, m_key in acc_keys:
        m = per_drill.get(d_id, {}).get(m_key, {})
        if "mean" in m:
            vals.append(float(m["mean"]))
    return round(100.0 * statistics.fmean(vals), 2) if vals else 0.0


def find_weakest_skill(per_drill: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, object]:
    """Identify the lowest-scoring accuracy drill for a given model."""
    candidates = [
        ("acquisition", "d1_acquire_rest", "acc_200ms"),
        ("flick", "d2_flick_static", "hit_acc"),
        ("tracking", "d3_track_strafe", "track_hit_acc"),
        ("reaction", "d4_reaction_pop", "hit_acc"),
        ("recoil_spray", "d6_spray_burst", "spray_acc"),
        ("recovery", "d7_miss_recovery", "recovery_hit_acc"),
        ("transfer", "d8_target_transfer", "acc_500ms"),
    ]
    best_weak = None
    for skill, d_id, m_key in candidates:
        val = per_drill.get(d_id, {}).get(m_key, {}).get("mean")
        if val is None:
            continue
        item = (float(val), skill, d_id, m_key)
        if best_weak is None or item[0] < best_weak[0]:
            best_weak = item
    if best_weak is None:
        return {"skill": "unknown", "drill": "unknown", "metric": "unknown", "value_pct": 0.0}
    return {
        "skill": best_weak[1],
        "drill": best_weak[2],
        "metric": best_weak[3],
        "value_pct": round(best_weak[0] * 100.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="KrunkNative aim drill benchmark")
    parser.add_argument("--episodes", type=int, default=200, help="Episodes per drill per model")
    parser.add_argument("--seed", type=int, default=20261224, help="Base deterministic PRNG seed")
    parser.add_argument(
        "--out",
        type=str,
        default="/var/tmp/krunk-data/aim_benchmark_results.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    models_out: Dict[str, dict] = {}
    for model_idx, model_name in enumerate(ALL_MODEL_NAMES):
        per_drill: Dict[str, Dict[str, Dict[str, float]]] = {}
        for drill_idx, meta in enumerate(DRILLS):
            runner = DRILL_RUNNERS[meta.drill_id]
            rows: List[Dict[str, Optional[float]]] = []
            for ep in range(args.episodes):
                ep_seed = args.seed + drill_idx * 100_000 + ep
                ctrl_seed = args.seed + model_idx * 1_000_000 + drill_idx * 100_000 + ep
                rng = random.Random(ep_seed)
                ctrl = make_model(model_name, ctrl_seed)
                rows.append(runner(ctrl, rng))
            per_drill[meta.drill_id] = aggregate(rows)
        score = compute_composite_score(per_drill)
        weakest = find_weakest_skill(per_drill)
        models_out[model_name] = {
            "group": make_model(model_name, 0).group,
            "source_ref": make_model(model_name, 0).source_ref,
            "composite_aim_score_pct": score,
            "weakest_component": weakest,
            "drills": per_drill,
        }

    ranking = sorted(
        (
            {
                "model": name,
                "group": data["group"],
                "composite_aim_score_pct": data["composite_aim_score_pct"],
                "weakest_skill": data["weakest_component"]["skill"],
                "weakest_value_pct": data["weakest_component"]["value_pct"],
            }
            for name, data in models_out.items()
        ),
        key=lambda r: r["composite_aim_score_pct"],
        reverse=True,
    )
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank

    # Range check assertions: oracle must be >= 90%, random must be <= 10%.
    oracle_score = models_out["oracle_aimbot"]["composite_aim_score_pct"]
    random_score = models_out["random_aimer"]["composite_aim_score_pct"]
    range_check_pass = (oracle_score >= 90.0) and (random_score <= 10.0)

    payload = {
        "schema_version": "1.0.0",
        "generated_date": "2026-12-24",
        "tick_rate_hz": TICK_RATE_HZ,
        "episodes_per_drill": args.episodes,
        "total_episodes": args.episodes * len(DRILLS) * len(ALL_MODEL_NAMES),
        "base_seed": args.seed,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "range_check": {
            "oracle_aimbot_pct": oracle_score,
            "random_aimer_pct": random_score,
            "oracle_threshold_pct": 90.0,
            "random_threshold_pct": 10.0,
            "pass": range_check_pass,
        },
        "ranking": ranking,
        "models": models_out,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"aim_bench complete: models={len(ALL_MODEL_NAMES)} drills={len(DRILLS)} "
        f"ep/drill={args.episodes} total_ep={payload['total_episodes']} "
        f"elapsed={payload['elapsed_s']}s range_check={'PASS' if range_check_pass else 'FAIL'}"
    )
    print(f"oracle_aimbot={oracle_score:.2f}% random_aimer={random_score:.2f}%")
    for row in ranking:
        print(
            f"  #{row['rank']:2d} {row['model']:22s} score={row['composite_aim_score_pct']:6.2f}% "
            f"weakest={row['weakest_skill']} ({row['weakest_value_pct']:.2f}%)"
        )
    print(f"wrote {out_path}")
    return 0 if range_check_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
