#!/usr/bin/env python3
"""Standing single-command release gate for KrunkNative bots.

Modes:
  local (default): runs all local checks without touching edge (172.16.5.10).
                   Wallhack/lethal/hit-rate checks read cached baseline JSONs
                   under /var/tmp/krunk-data and label them [CACHED].
  live:            runs read-only checks on edge (172.16.5.10) via SSH
                   ControlPath /home/dev/.ssh/cm/root@172.16.5.10.
                   Never deploys, never restarts any service, and never writes
                   to /var/log/krunk-human-trace-v10/.

Exits 0 only if every check passes; exits 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

KRUNKNATIVE = Path("/home/dev/src/KrunkNative")
KN_BUILD = KRUNKNATIVE / "cmake-build-release"
KRUNKBOTS = Path("/home/dev/src/krunkbots")
VENV_PY = Path("/home/dev/.venvs/krunkbots/bin/python3")
DATA_DIR = Path("/var/tmp/krunk-data")
SSH_CM = Path("/home/dev/.ssh/cm/root@172.16.5.10")
EDGE_HOST = "root@172.16.5.10"

C11_TESTS = [
    "bot_test",
    "bot_aim_test",
    "bot_move_test",
    "bot_objective_test",
    "bot_stuck_test",
    "bot_chat_test",
    "bot_diversity_test",
]

HIT_RATE_MIN_PCT = 26.0
HIT_RATE_MAX_PCT = 54.0
LETHAL_MIN_KILLS_90S = 33.0


def run_cmd(cmd: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str, float]:
    t0 = time.monotonic()
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, time.monotonic() - t0
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s", time.monotonic() - t0
    except FileNotFoundError as exc:
        return 127, str(exc), time.monotonic() - t0


def add(results: list[dict], name: str, ok: bool, measured: str, threshold: str, source: str, note: str = "") -> None:
    results.append({
        "check": name,
        "pass": bool(ok),
        "measured": measured,
        "threshold": threshold,
        "source": source,
        "note": note,
    })


def load_json_safe(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def check_c11_suite(results: list[dict], skip_c11: bool) -> None:
    if skip_c11:
        add(results, "c11_bot_suite", False, "skipped (--skip-c11)", "7/7 RC=0", "LOCAL", "skipped checks do not pass")
        return
    for name in C11_TESTS:
        bin_path = KN_BUILD / name
        if not bin_path.is_file():
            add(results, f"c11:{name}", False, f"missing {bin_path}", "RC=0", "LOCAL")
            continue
        # Run bot_test and bot_objective_test from repo root so map/path JSONs resolve.
        rc, out, dt = run_cmd([str(bin_path)], cwd=KRUNKNATIVE, timeout=240)
        ok = (rc == 0) and ("Test OK" in out)
        last_line = [ln.strip() for ln in out.splitlines() if ln.strip()][-1:] or [""]
        add(results, f"c11:{name}", ok, f"RC={rc} ({dt:.1f}s)", "RC=0 + Test OK", "LOCAL", last_line[0][:56])


def check_wallhack_and_lobby_bands(results: list[dict], mode: str) -> None:
    if mode == "live":
        if not SSH_CM.exists():
            add(results, "live:ssh_control_path", False, f"missing {SSH_CM}", "exists", "LIVE")
            return
        # Read-only inspection on edge: never writes, never restarts, never touches /var/log/krunk-human-trace-v10/.
        remote_cmd = (
            "set -e; "
            "cur=$(readlink -f /opt/krunknative-svc/current); "
            "bad=0; for i in $(seq 1 47); do "
            "  u=kn-gameserver@${i}.service; "
            "  st=$(systemctl show \"$u\" -p ActiveState --value); "
            "  nr=$(systemctl show \"$u\" -p NRestarts --value); "
            "  [ \"$st\" = active ] && [ \"$nr\" = 0 ] || bad=$((bad+1)); "
            "done; "
            "health=$(curl -sS -m 5 http://127.0.0.1:8085/health || echo FAIL); "
            "echo \"CURRENT=$cur\"; echo \"BAD_UNITS=$bad\"; echo \"HEALTH=$health\""
        )
        rc, out, dt = run_cmd(
            ["ssh", "-o", "BatchMode=yes", "-o", f"ControlPath={SSH_CM}", EDGE_HOST, remote_cmd],
            cwd=KRUNKBOTS,
            timeout=30,
        )
        bad_m = re.search(r"BAD_UNITS=(\d+)", out)
        bad = int(bad_m.group(1)) if bad_m else -1
        ok_units = (rc == 0 and bad == 0)
        add(results, "live:47_gameservers", ok_units, f"bad={bad} ({dt:.1f}s)", "47 active, 0 restarts", "LIVE-RO")
        ok_health = '"ok":true' in out
        add(results, "live:bridge_health", ok_health, "ok=true" if ok_health else out.strip()[:40], "HTTP 200 ok:true", "LIVE-RO")
        src_tag = "LIVE-CACHED"
    else:
        src_tag = "CACHED"

    # Wallhack baseline check (live_verify_21015_burg_kc.json).
    lv = load_json_safe(DATA_DIR / "live_verify_21015_burg_kc.json")
    if isinstance(lv, dict):
        wb = lv.get("wallbangs", -1)
        tk = lv.get("team_kills", -1)
        hm = lv.get("hits_to_me", -1)
        ok = (wb == 0 and tk == 0 and hm == 0)
        add(
            results,
            "wallhack:zero_baseline",
            ok,
            f"wb={wb} tk={tk} probe_hits={hm}",
            "wb=0 tk=0 probe_hits=0",
            src_tag,
            "gs@1 Burg KC (90s)",
        )
    else:
        add(results, "wallhack:zero_baseline", False, "missing JSON", "wb=0 tk=0 probe_hits=0", src_tag)

    # Lethal band check (Subzero FFA 90s >= 33 kills).
    sz = load_json_safe(DATA_DIR / "summary_21018_subzero_hp.json")
    if isinstance(sz, dict):
        s = sz.get("summary", sz)
        k90 = float(s.get("kills_per_90s", s.get("kills_total", 0)))
        add(
            results,
            "lethal_band:subzero_90s",
            k90 >= LETHAL_MIN_KILLS_90S,
            f"{k90:.2f} kills/90s",
            f">= {LETHAL_MIN_KILLS_90S:.0f} kills/90s",
            src_tag,
            "gs@4 Subzero FFA",
        )
    else:
        add(results, "lethal_band:subzero_90s", False, "missing JSON", f">= {LETHAL_MIN_KILLS_90S:.0f}", src_tag)

    # Hit rate human-plausible band (26.0% to 54.0%).
    band_files = [
        ("hit_rate:littletown_r2", DATA_DIR / "summary_21016_littletown_90s.json"),
        ("hit_rate:burg_kc_pre", DATA_DIR / "summary_21015_burg_kc.json"),
        ("hit_rate:burg_kc_live", DATA_DIR / "live_verify_21015_burg_kc.json"),
    ]
    for label, path in band_files:
        doc = load_json_safe(path)
        if not isinstance(doc, dict):
            add(results, label, False, "missing JSON", f"{HIT_RATE_MIN_PCT:.1f}-{HIT_RATE_MAX_PCT:.1f}%", src_tag)
            continue
        s = doc.get("summary", doc)
        shots = float(s.get("bot_shots_first", 0))
        hits = float(s.get("hit_events_total", s.get("hit_events_on_bots", 0)))
        pct = (100.0 * hits / shots) if shots > 0 else 0.0
        ok = HIT_RATE_MIN_PCT <= pct <= HIT_RATE_MAX_PCT
        add(
            results,
            label,
            ok,
            f"{pct:.2f}% ({int(hits)}/{int(shots)})",
            f"{HIT_RATE_MIN_PCT:.1f}%-{HIT_RATE_MAX_PCT:.1f}%",
            src_tag,
        )


def check_ac_aim_gates(results: list[dict], agent: str) -> None:
    data = load_json_safe(DATA_DIR / "aim_drills_baseline.json")
    if not isinstance(data, list):
        add(results, "ac_aim:baseline_json", False, "missing JSON", "present", "LOCAL")
        return
    row = next((r for r in data if r.get("agent") == agent), None)
    if not row:
        add(results, "ac_aim:agent_row", False, f"missing {agent}", "present", "LOCAL")
        return
    checks = row["anticheat_aim"]["checks"]
    mapping = [
        ("ac01_perception_only_invariance", "AC-01:occluded_delta", "rad"),
        ("ac02_reaction_latency_floor", "AC-02:reaction_median", "ms"),
        ("ac03_yaw_speed_bound", "AC-03:yaw_p95", "deg/s"),
        ("ac04_pitch_speed_bound", "AC-04:pitch_p95", "deg/s"),
        ("ac05_tracking_error_floor", "AC-05:tracking_rms", "deg"),
    ]
    for key, label, unit in mapping:
        c = checks[key]
        val = c["measured"]
        ok = bool(c["pass"])
        add(results, label, ok, f"{val:.2f} {unit}", c["threshold"], "LOCAL", f"agent={agent}")


def check_pocs(results: list[dict]) -> None:
    py = str(VENV_PY if VENV_PY.is_file() else sys.executable)
    # 1. Feature parity
    rc, out, dt = run_cmd([py, "docs/defect_poc/poc_feature_parity.py"], cwd=KRUNKBOTS, timeout=60)
    add(results, "poc:feature_parity", rc == 0, f"RC={rc} ({dt:.1f}s)", "RC=0", "LOCAL", "48+16 exact order")

    # 2. Trainer math (14/14)
    rc, out, dt = run_cmd([py, "docs/defect_poc/poc_trainer_math.py"], cwd=KRUNKBOTS, timeout=240)
    m = re.search(r"(\d+)/(\d+)\s+(?:passed|PASS)", out)
    detail = f"{m.group(0)} RC={rc}" if m else f"RC={rc}"
    add(results, "poc:trainer_math", rc == 0, f"{detail} ({dt:.1f}s)", "14/14 RC=0", "LOCAL")

    # 3. HMAC replay proof (5/5)
    rc, out, dt = run_cmd([py, "docs/defect_poc/poc_cap_hmac_replay.py"], cwd=KRUNKBOTS, timeout=60)
    m = re.search(r"(\d+)/(\d+)", out)
    detail = f"{m.group(0)} RC={rc}" if m else f"RC={rc}"
    add(results, "poc:hmac_replay", rc == 0, f"{detail} ({dt:.1f}s)", "5/5 RC=0", "LOCAL")

    # 4. D8 objective_contribution gate
    rc, out, dt = run_cmd([py, "python/objective_contribution_gate.py"], cwd=KRUNKBOTS, timeout=30)
    add(results, "gate:d8_objective_contribution", rc == 0, f"RC={rc} ({dt:.1f}s)", "RC=0", "LOCAL")


def main() -> int:
    ap = argparse.ArgumentParser(description="Standing KrunkNative bot release gate.")
    ap.add_argument("--mode", choices=("local", "live"), default="local")
    ap.add_argument("--aim-agent", default="default_tactical_nn")
    ap.add_argument("--skip-c11", action="store_true", help="Skip C11 binary execution (marks suite FAIL).")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    print(f"RELEASE GATE MODE: {args.mode.upper()} "
          f"({'no SSH/network calls to edge' if args.mode == 'local' else 'READ-ONLY edge 172.16.5.10, no deploys/restarts/writes'})")
    print("=" * 124)

    results: list[dict] = []
    check_c11_suite(results, args.skip_c11)
    check_wallhack_and_lobby_bands(results, args.mode)
    check_ac_aim_gates(results, args.aim_agent)
    check_pocs(results)

    passed = sum(1 for r in results if r["pass"])
    failed = len(results) - passed
    all_pass = (failed == 0)

    print(f"{'CHECK':<32} {'VERDICT':<7} {'SOURCE':<11} {'MEASURED':<26} {'THRESHOLD':<24} NOTE")
    print("-" * 124)
    for r in results:
        v = "PASS" if r["pass"] else "FAIL"
        print(f"{r['check']:<32} {v:<7} {r['source']:<11} {r['measured']:<26} {r['threshold']:<24} {r['note']}")
    print("-" * 124)
    print(f"SUMMARY [{args.mode.upper()}]: {'PASS' if all_pass else 'FAIL'} ({passed}/{len(results)} passed, {failed} failed)")

    if args.json_out:
        payload = {
            "mode": args.mode,
            "all_pass": all_pass,
            "passed": passed,
            "failed": failed,
            "checks": results,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
