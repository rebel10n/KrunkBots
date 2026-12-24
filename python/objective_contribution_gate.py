#!/usr/bin/env python3
"""D8 objective_contribution gate evaluator.

Evaluates real measured objective_contribution from:
  1. C11 authoritative multi-mode CSV (/var/tmp/krunk-data/obj_contrib_c11_144ep.csv)
     covering 6 official maps x 4 official modes (point, dom, ctf, kc) at 30 Hz.
  2. Rust 4v4 Hardpoint/Objective JSON (/home/dev/src/krunkbots/docs/squad_eval_results.json)
     covering 6 official maps at 30 Hz (n=360 paired episodes per arm).

Returns exit 0 if all enforced D8 thresholds pass, exit 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_C11_CSV = Path("/var/tmp/krunk-data/obj_contrib_c11_144ep.csv")
DEFAULT_RUST_JSON = Path("/home/dev/src/krunkbots/docs/squad_eval_results.json")

# Enforced D8 thresholds (95% CI lower bound).
C11_OVERALL_SHARE_CI95_LOW_MIN = 0.65
C11_OVERALL_WR_CI95_LOW_MIN = 0.60
C11_POINT_SHARE_CI95_LOW_MIN = 0.70
C11_DOM_SHARE_CI95_LOW_MIN = 0.70
C11_KC_SHARE_CI95_LOW_MIN = 0.55

RUST_HOLD_RATE_CI95_LOW_MIN = 0.25
RUST_CAPTURES_CI95_LOW_MIN = 1.80


def t_crit_95(n: int) -> float:
    df = max(1, n - 1)
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        10: 2.228, 15: 2.131, 20: 2.086, 23: 2.069, 24: 2.064,
        30: 2.042, 35: 2.030, 40: 2.021, 60: 2.000, 120: 1.980,
    }
    if df in table:
        return table[df]
    if df > 120:
        return 1.960
    keys = sorted(table)
    for i in range(len(keys) - 1):
        if keys[i] <= df <= keys[i + 1]:
            f = (df - keys[i]) / (keys[i + 1] - keys[i])
            return table[keys[i]] * (1.0 - f) + table[keys[i + 1]] * f
    return 1.960


def mean_ci95(vals: list[float]) -> tuple[float, float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    m = sum(vals) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / max(1, n - 1))
    hw = t_crit_95(n) * sd / math.sqrt(n)
    return m, sd, m - hw, m + hw


def wilson_ci95(wins: int, draws: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = (wins + 0.5 * draws) / n
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def min_n_for_margin(sd: float, margin: float) -> int:
    if margin <= 0.0 or sd <= 0.0:
        return 1
    z_sum = 1.959964 + 0.841621  # alpha=0.05 two-sided, 80% power
    return int(math.ceil((z_sum * sd / margin) ** 2))


def evaluate_c11(csv_path: Path, arm: str, opp_arm: str) -> list[dict]:
    if not csv_path.is_file():
        return [{
            "check": "d8_c11_data_present",
            "pass": False,
            "measured": f"missing {csv_path}",
            "threshold": "file exists",
            "note": "run obj_contrib_c11 sweep first",
        }]
    eps: dict[tuple[str, str, int], dict[str, dict]] = defaultdict(dict)
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            key = (r["map"], r["mode"], int(r["seed"]))
            for k in (
                "team_score", "obj_score", "player_score", "kills",
                "caps", "confirms", "denies", "active_ticks",
            ):
                r[k] = int(r[k])
            eps[key][r["arm"]] = r

    def slice_stats(keys: list[tuple[str, str, int]]) -> dict:
        shares: list[float] = []
        wins = draws = losses = zero_both = 0
        for k in keys:
            a = eps[k].get(arm)
            b = eps[k].get(opp_arm)
            if not a or not b:
                continue
            va, vb = a["team_score"], b["team_score"]
            if va + vb > 0:
                shares.append(va / (va + vb))
            else:
                zero_both += 1
            if va > vb:
                wins += 1
            elif va == vb:
                draws += 1
            else:
                losses += 1
        sm, ssd, slo, shi = mean_ci95(shares)
        wr, wlo, whi = wilson_ci95(wins, draws, wins + draws + losses)
        return {
            "n_total": wins + draws + losses,
            "n_nonzero": len(shares),
            "zero_both": zero_both,
            "wins": wins, "draws": draws, "losses": losses,
            "wr": wr, "wr_lo": wlo, "wr_hi": whi,
            "share": sm, "share_sd": ssd, "share_lo": slo, "share_hi": shi,
        }

    all_keys = sorted(eps.keys())
    ov = slice_stats(all_keys)
    pt = slice_stats([k for k in all_keys if k[1] == "point"])
    dm = slice_stats([k for k in all_keys if k[1] == "dom"])
    kc = slice_stats([k for k in all_keys if k[1] == "kc"])
    ctf = slice_stats([k for k in all_keys if k[1] == "ctf"])

    return [
        {
            "check": "d8_c11_overall_share",
            "pass": ov["n_nonzero"] >= 60 and ov["share_lo"] >= C11_OVERALL_SHARE_CI95_LOW_MIN,
            "measured": f"{ov['share']:.3f} [{ov['share_lo']:.3f},{ov['share_hi']:.3f}] n={ov['n_nonzero']}/{ov['n_total']}",
            "threshold": f"ci95_low >= {C11_OVERALL_SHARE_CI95_LOW_MIN:.2f}",
            "note": f"n_req(80% pwr)={min_n_for_margin(ov['share_sd'], ov['share']-0.5)}",
        },
        {
            "check": "d8_c11_overall_wr",
            "pass": ov["n_total"] >= 120 and ov["wr_lo"] >= C11_OVERALL_WR_CI95_LOW_MIN,
            "measured": f"{ov['wr']:.3f} [{ov['wr_lo']:.3f},{ov['wr_hi']:.3f}] W-D-L={ov['wins']}-{ov['draws']}-{ov['losses']}",
            "threshold": f"ci95_low >= {C11_OVERALL_WR_CI95_LOW_MIN:.2f}",
            "note": "6 maps x 4 modes x 6 seeds",
        },
        {
            "check": "d8_c11_point_share",
            "pass": pt["n_nonzero"] >= 24 and pt["share_lo"] >= C11_POINT_SHARE_CI95_LOW_MIN,
            "measured": f"{pt['share']:.3f} [{pt['share_lo']:.3f},{pt['share_hi']:.3f}] n={pt['n_nonzero']}/{pt['n_total']}",
            "threshold": f"ci95_low >= {C11_POINT_SHARE_CI95_LOW_MIN:.2f}",
            "note": "Hardpoint (zero_both=0)",
        },
        {
            "check": "d8_c11_dom_share",
            "pass": dm["n_nonzero"] >= 18 and dm["share_lo"] >= C11_DOM_SHARE_CI95_LOW_MIN,
            "measured": f"{dm['share']:.3f} [{dm['share_lo']:.3f},{dm['share_hi']:.3f}] n={dm['n_nonzero']}/{dm['n_total']}",
            "threshold": f"ci95_low >= {C11_DOM_SHARE_CI95_LOW_MIN:.2f}",
            "note": f"Domination (zero_both={dm['zero_both']})",
        },
        {
            "check": "d8_c11_kc_share",
            "pass": kc["n_nonzero"] >= 24 and kc["share_lo"] >= C11_KC_SHARE_CI95_LOW_MIN,
            "measured": f"{kc['share']:.3f} [{kc['share_lo']:.3f},{kc['share_hi']:.3f}] n={kc['n_nonzero']}/{kc['n_total']}",
            "threshold": f"ci95_low >= {C11_KC_SHARE_CI95_LOW_MIN:.2f}",
            "note": f"Kill Confirmed (zero_both={kc['zero_both']})",
        },
        {
            "check": "d8_c11_ctf_advisory",
            "pass": True,
            "measured": f"{ctf['wins']}-{ctf['draws']}-{ctf['losses']} zero_both={ctf['zero_both']}/{ctf['n_total']}",
            "threshold": "advisory (60s too short)",
            "note": "use >=180s rounds for CTF gate",
        },
    ]


def evaluate_rust(json_path: Path, arm_key: str) -> list[dict]:
    if not json_path.is_file():
        return [{
            "check": "d8_rust_data_present",
            "pass": False,
            "measured": f"missing {json_path}",
            "threshold": "file exists",
            "note": "run krunkbots-harness --squad-eval first",
        }]
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if arm_key not in data:
        return [{
            "check": "d8_rust_arm_present",
            "pass": False,
            "measured": f"missing {arm_key}",
            "threshold": "present in JSON",
            "note": f"available: {list(data.keys())}",
        }]
    m = data[arm_key]
    hr = m["objective_hold_rate"]
    cp = m["objective_captures_per_ep"]
    return [
        {
            "check": f"d8_rust_hold_rate({arm_key})",
            "pass": hr["ci95_low"] >= RUST_HOLD_RATE_CI95_LOW_MIN,
            "measured": f"{hr['mean']:.4f} [{hr['ci95_low']:.4f},{hr['ci95_high']:.4f}] n={m['episodes']}",
            "threshold": f"ci95_low >= {RUST_HOLD_RATE_CI95_LOW_MIN:.2f}",
            "note": "Hardpoint/Objective only",
        },
        {
            "check": f"d8_rust_captures({arm_key})",
            "pass": cp["ci95_low"] >= RUST_CAPTURES_CI95_LOW_MIN,
            "measured": f"{cp['mean']:.3f} [{cp['ci95_low']:.3f},{cp['ci95_high']:.3f}] n={m['episodes']}",
            "threshold": f"ci95_low >= {RUST_CAPTURES_CI95_LOW_MIN:.2f}",
            "note": "Hardpoint/Objective only",
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate D8 objective_contribution gate.")
    ap.add_argument("--c11-csv", type=Path, default=DEFAULT_C11_CSV)
    ap.add_argument("--rust-json", type=Path, default=DEFAULT_RUST_JSON)
    ap.add_argument("--c11-arm", default="c11_obj_on")
    ap.add_argument("--c11-opp", default="c11_obj_off")
    ap.add_argument("--rust-arm", default="coordinated_overall")
    ap.add_argument("--skip-c11", action="store_true")
    ap.add_argument("--skip-rust", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    results: list[dict] = []
    if not args.skip_c11:
        results.extend(evaluate_c11(args.c11_csv, args.c11_arm, args.c11_opp))
    if not args.skip_rust:
        results.extend(evaluate_rust(args.rust_json, args.rust_arm))

    all_pass = bool(results) and all(r["pass"] for r in results)
    print(f"{'CHECK':<38} {'VERDICT':<7} {'MEASURED':<36} {'THRESHOLD':<26} NOTE")
    print("-" * 128)
    for r in results:
        v = "PASS" if r["pass"] else "FAIL"
        print(f"{r['check']:<38} {v:<7} {r['measured']:<36} {r['threshold']:<26} {r['note']}")
    print("-" * 128)
    print(f"D8 OBJECTIVE_CONTRIBUTION GATE: {'PASS' if all_pass else 'FAIL'} ({sum(r['pass'] for r in results)}/{len(results)})")

    if args.json_out:
        args.json_out.write_text(json.dumps({"all_pass": all_pass, "checks": results}, indent=2), encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
