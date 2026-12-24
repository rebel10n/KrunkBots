#!/usr/bin/env python3
"""PoC 06: Construct an in-band-but-bad policy (0.06 imperfection, 0% win rate).

Proves that hitting the 0.03-0.10 imperfection band (0.000000 PPO band_excess penalty)
does NOT imply combat effectiveness or human authenticity. Uses the exact formulas from:
  - /home/dev/src/krunkbots/harness/src/metrics.rs:267-273, 495-505
  - /home/dev/src/krunkbots/python/trainer.py:914-919
"""
import json
import math
from pathlib import Path

DATA_DIR = Path("/home/dev/src/krunkbots/data")


def wasserstein_1d(samples_a: list[float], samples_b: list[float]) -> float:
    a = sorted(x for x in samples_a if math.isfinite(x))
    b = sorted(x for x in samples_b if math.isfinite(x))
    na, nb = float(len(a)), float(len(b))
    ia = ib = 0
    cdf_a = cdf_b = 0.0
    prev_x = min(a[0], b[0])
    area = 0.0
    while ia < len(a) or ib < len(b):
        if ia < len(a) and ib < len(b):
            next_x = min(a[ia], b[ib])
        elif ia < len(a):
            next_x = a[ia]
        else:
            next_x = b[ib]
        area += abs(cdf_a - cdf_b) * (next_x - prev_x)
        while ia < len(a) and a[ia] <= next_x:
            ia += 1
        while ib < len(b) and b[ib] <= next_x:
            ib += 1
        cdf_a = ia / na
        cdf_b = ib / nb
        prev_x = next_x
    return area


def human_likeness(ref: dict, intervals: list[float], strafes: list[float], speeds: list[float], imp_rate: float, err_ms: float) -> float:
    s = ref["scoring_scales"]
    jw1 = wasserstein_1d(intervals, ref["jump_interval_ms_samples"])
    sw1 = wasserstein_1d(strafes, ref["strafe_angle_deg_samples"])
    speed_l1 = sum(abs(speeds[i] - v) / max(v, 1.0) for i, v in enumerate(ref["speed_curve_bins_1s_ups"][:10])) / 10.0
    imp_dev = abs(imp_rate - ref["ref_imperfection_rate"])
    err_dev = abs(err_ms - ref["ref_jump_interval_error_ms"])
    d = (
        s["w_jump_w1"] * (jw1 / s["sigma_jump_ms"])
        + s["w_strafe_w1"] * (sw1 / s["sigma_strafe_deg"])
        + s["w_speed_curve"] * (speed_l1 / s["sigma_speed_rel"])
        + s["w_imperfection"] * (imp_dev / s["sigma_imp"])
        + s["w_timing_err"] * (err_dev / s["sigma_err_ms"])
    )
    return math.exp(-d)


def main() -> None:
    dt_ms = 1000.0 / 30.0
    ideal_air_ms = 966.6667
    total_hops = 100

    # Policy construction: never shoots (0 kills, 0 dmg, 0% WR).
    # Hops in an open loop: 94 hops with 0-tick dwell (perfect in harness),
    # 6 hops with 2-tick dwell (66.67 ms > 33.83 ms, imperfect in harness).
    dwell_ticks = [0] * 94 + [2] * 6
    intervals_ms = [ideal_air_ms + t * dt_ms for t in dwell_ticks]
    errors_ms = [t * dt_ms for t in dwell_ticks]
    harness_imperfect = sum(1 for e in errors_ms if e > dt_ms + 0.5)
    harness_imp_rate = harness_imperfect / total_hops
    mean_err_ms = sum(errors_ms) / total_hops

    # Trainer band penalty (0.03 to 0.10, weight 0.40)
    imperf_low, imperf_high, imperf_penalty = 0.03, 0.10, 0.40
    band_excess = max(0.0, imperf_low - harness_imp_rate) + max(0.0, harness_imp_rate - imperf_high)
    trainer_step_pen = imperf_penalty * band_excess

    # Same bot evaluated under trainer's OWN imperfection predicate (terr < 15 ms or terr > 85 ms)
    trainer_imperfect = sum(1 for e in errors_ms if e < 15.0 or e > 85.0)
    trainer_imp_rate = trainer_imperfect / total_hops

    ref_prov = json.loads((DATA_DIR / "reference_provisional.json").read_text())
    ref_proxy = json.loads((DATA_DIR / "reference_scripted_proxy_v1.json").read_text())

    # Uses exact speed curve of proxy ref or flat 120 u/s strafe-less hop
    strafes_bad = [0.0] * 100
    speeds_bad = [120.0] * 10
    hl_prov = human_likeness(ref_prov, intervals_ms, strafes_bad, speeds_bad, harness_imp_rate, mean_err_ms)
    hl_proxy = human_likeness(ref_proxy, intervals_ms, strafes_bad, speeds_bad, harness_imp_rate, mean_err_ms)

    # Compare to a baseline robotic bot (0% imp) with the same 0% win rate
    hl_proxy_0pct = human_likeness(ref_proxy, [ideal_air_ms] * 100, strafes_bad, speeds_bad, 0.0, 0.0)

    print("=== In-Band-But-Bad Policy (never aims, never fires, 0 kills, 0% WR) ===")
    print(f"chained_hops              = {total_hops}")
    print(f"harness_imperfection_rate = {harness_imp_rate:.4f} (target band: 0.03..0.10 -> IN BAND)")
    print(f"trainer_band_excess       = {band_excess:.6f} (penalty={trainer_step_pen:.6f})")
    print(f"trainer_imperfection_rate = {trainer_imp_rate:.4f} (because 94/100 hops have 0 ms dwell)")
    print(f"mean_jump_err_ms          = {mean_err_ms:.2f}")
    print(f"win_rate                  = 0.0% (0 kills, 0 damage)")
    print(f"HumanLikeness vs prov_v0  = {hl_prov:.6f} (ref_imp=0.2200)")
    print(f"HumanLikeness vs proxy_v1 = {hl_proxy:.6f} (ref_imp=0.3317)")
    print(f"HumanLikeness 0%-imp bot  = {hl_proxy_0pct:.6f} (delta={hl_proxy - hl_proxy_0pct:+.6f})")


if __name__ == "__main__":
    main()
