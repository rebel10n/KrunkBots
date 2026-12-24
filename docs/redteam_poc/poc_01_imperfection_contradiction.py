#!/usr/bin/env python3
"""PoC 01: Prove imperfection-metric contradiction and HumanLikeness reference sensitivity.

Reads the real reference JSON files from /home/dev/src/krunkbots/data/ and compares
the exact formulas from:
  - /home/dev/src/krunkbots/python/trainer.py:657-664, 901-903
  - /home/dev/src/krunkbots/harness/src/metrics.rs:267-273, 495-505
"""
import json
import math
import re
from pathlib import Path

DATA_DIR = Path("/home/dev/src/krunkbots/data")


def _read_const_ms(path: Path, name: str) -> float:
    text = path.read_text()
    m = re.search(rf"{name}\s*(?::\s*f64)?\s*=\s*([0-9.]+)", text)
    if not m:
        raise RuntimeError(f"constant {name} not found in {path}")
    return float(m.group(1))


def trainer_imperfection_and_reward(dwell_s: float) -> tuple[bool, float]:
    # Read real constants from python/trainer.py
    t_path = Path("/home/dev/src/krunkbots/python/trainer.py")
    min_ms = _read_const_ms(t_path, "IMPERFECTION_DWELL_MIN_MS")
    max_ms = _read_const_ms(t_path, "IMPERFECTION_DWELL_MAX_MS")
    dwell_ms = dwell_s * 1000.0
    if min_ms <= dwell_ms <= max_ms:
        rew = 0.60
    elif dwell_ms < min_ms:
        rew = 0.25
    elif dwell_ms > 150.0:
        rew = -0.20
    else:
        rew = 0.0
    is_imperfect = dwell_ms < min_ms or dwell_ms > max_ms
    return is_imperfect, rew


def harness_imperfection(dwell_ms: float, dt_ms: float = 1000.0 / 30.0) -> bool:
    # Read real constants from harness/src/metrics.rs
    m_path = Path("/home/dev/src/krunkbots/harness/src/metrics.rs")
    min_ms = _read_const_ms(m_path, "IMPERFECTION_DWELL_MIN_MS")
    max_ms = _read_const_ms(m_path, "IMPERFECTION_DWELL_MAX_MS")
    return dwell_ms < min_ms or dwell_ms > max_ms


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


def human_likeness(
    ref: dict,
    jump_intervals_ms: list[float],
    strafe_angles_deg: list[float],
    speed_curve: list[float],
    imperf_rate: float,
    timing_err_ms: float,
) -> float:
    s = ref["scoring_scales"]
    jw1 = wasserstein_1d(jump_intervals_ms, ref["jump_interval_ms_samples"])
    sw1 = wasserstein_1d(strafe_angles_deg, ref["strafe_angle_deg_samples"])
    l1_sum = 0.0
    n_bins = 0
    for i, v_ref in enumerate(ref["speed_curve_bins_1s_ups"][:10]):
        if i < len(speed_curve):
            l1_sum += abs(speed_curve[i] - v_ref) / max(v_ref, 1.0)
            n_bins += 1
    speed_l1 = l1_sum / n_bins if n_bins else 1.0
    imp_dev = abs(imperf_rate - ref["ref_imperfection_rate"])
    err_dev = abs(timing_err_ms - ref["ref_jump_interval_error_ms"])
    d = (
        s["w_jump_w1"] * (jw1 / s["sigma_jump_ms"])
        + s["w_strafe_w1"] * (sw1 / s["sigma_strafe_deg"])
        + s["w_speed_curve"] * (speed_l1 / s["sigma_speed_rel"])
        + s["w_imperfection"] * (imp_dev / s["sigma_imp"])
        + s["w_timing_err"] * (err_dev / s["sigma_err_ms"])
    )
    return math.exp(-d)


def main() -> None:
    print("=== 1. Trainer vs Harness Imperfection Definition Contradiction (30 Hz, dt=33.333 ms) ===")
    print(f"{'dwell_ticks':>11} {'dwell_ms':>9} {'trainer_imp':>12} {'trainer_rew':>12} {'harness_imp':>12}")
    for ticks in (0, 1, 2, 3, 4, 5):
        dms = ticks * (1000.0 / 30.0)
        t_imp, t_rew = trainer_imperfection_and_reward(dms / 1000.0)
        h_imp = harness_imperfection(dms)
        print(f"{ticks:11d} {dms:9.2f} {str(t_imp):>12} {t_rew:12.2f} {str(h_imp):>12}")

    print("\n=== 2. HumanLikeness Sensitivity to Reference Choice (same fixed bot trajectory) ===")
    ref_prov = json.loads((DATA_DIR / "reference_provisional.json").read_text())
    ref_proxy = json.loads((DATA_DIR / "reference_scripted_proxy_v1.json").read_text())
    # Construct a fixed bot matching the scripted proxy exactly
    hl_vs_proxy = human_likeness(
        ref_proxy,
        ref_proxy["jump_interval_ms_samples"],
        ref_proxy["strafe_angle_deg_samples"],
        ref_proxy["speed_curve_bins_1s_ups"],
        ref_proxy["ref_imperfection_rate"],
        ref_proxy["ref_jump_interval_error_ms"],
    )
    hl_vs_prov = human_likeness(
        ref_prov,
        ref_proxy["jump_interval_ms_samples"],
        ref_proxy["strafe_angle_deg_samples"],
        ref_proxy["speed_curve_bins_1s_ups"],
        ref_proxy["ref_imperfection_rate"],
        ref_proxy["ref_jump_interval_error_ms"],
    )
    # Degenerate robotic 0% imperfection bot with ideal flat hops
    hl_robot_vs_proxy = human_likeness(
        ref_proxy,
        [ref_proxy["ideal_flat_bhop_ms"]],
        [0.0],
        [150.0] * 10,
        0.0,
        0.0,
    )
    # Degenerate bot that ONLY fakes imperfection_rate=0.065 (center of 0.03-0.10 band)
    # vs ref_proxy (ref_imperfection_rate=0.3317)
    hl_band_bot_vs_proxy = human_likeness(
        ref_proxy,
        [ref_proxy["ideal_flat_bhop_ms"]],
        [0.0],
        [150.0] * 10,
        0.065,
        0.0,
    )
    print(f"ref_provisional.ref_imperfection_rate = {ref_prov['ref_imperfection_rate']}")
    print(f"ref_proxy.ref_imperfection_rate       = {ref_proxy['ref_imperfection_rate']}")
    print(f"exact proxy bot vs proxy ref          = {hl_vs_proxy:.6f}")
    print(f"exact proxy bot vs provisional ref    = {hl_vs_prov:.6f} (delta = {hl_vs_prov - hl_vs_proxy:+.6f})")
    print(f"robotic 0% imp bot vs proxy ref       = {hl_robot_vs_proxy:.6f}")
    print(f"band-hacked 6.5% imp bot vs proxy ref = {hl_band_bot_vs_proxy:.6f} (delta = {hl_band_bot_vs_proxy - hl_robot_vs_proxy:+.6f})")

    # Check degenerate bot where imperfection_rate = 0.0 vs 0.3317 purely from random delay
    print("\n=== 3. Zero-Skill Random-Delay Bot Matching Proxy Reference ===")
    hl_rand_vs_proxy = human_likeness(
        ref_proxy,
        ref_proxy["jump_interval_ms_samples"],
        [15.0],
        [80.0] * 10,
        ref_proxy["ref_imperfection_rate"],
        ref_proxy["ref_jump_interval_error_ms"],
    )
    print(f"zero-skill bot matching timing/imp    = {hl_rand_vs_proxy:.6f} (no combat check in HumanLikeness)")


if __name__ == "__main__":
    main()
