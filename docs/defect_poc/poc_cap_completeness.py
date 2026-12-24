#!/usr/bin/env python3
"""PoC CAP-COMPLETENESS: verify new v10_bridge aim/entity/damage fields end-to-end.

Checks:
  1. Signed shard with new fields compiles cleanly via compile_dataset.py (rc=0, damage_dealt > 0).
  2. human_aim_extractor.py (--mode strict) + human_aim_reference.py compute newly unblocked metrics
     (tracking_error_rad, target_dist_u, reaction_latency_ms, flick_time_ms, overshoot_ratio,
     hit_rate, headshot_rate, accuracy_vs_time_since_acquisition, weapon_stratification), while
     recoil_climb_rad stays honestly insufficient_data_missing_recoil_telemetry.
  3. Tampered nearest_enemy.target_id -> REJECTED (invalid HMAC-SHA256 row_sig).
  4. Tampered nearest_enemy.yaw_err_rad -> REJECTED (invalid HMAC-SHA256 row_sig).
  5. Tampered damage_events[0].damage -> REJECTED (invalid HMAC-SHA256 row_sig).
  6. Tampered events[0].headshot -> REJECTED (invalid HMAC-SHA256 row_sig).
  7. Poisoned rows (yaw=1e308, pitch=99.0, dt_ms=5000.0) are dropped by extractor (not coerced to 0.0).
  8. Real C11 trace_finite_bounded() rejects NaN, Inf, -Inf, and 1e308.
  9. Existing poc_cap_hmac_replay.py remains 5/5 PASS.
 10. Live docs/human_aim_reference.json has schema_version == "2.0.0" and provisional == True.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BRIDGE = Path("/home/dev/src/KrunkNative/server/bridge/v10_bridge.c")
AUTH_JOIN_C = Path("/home/dev/src/KrunkNative/shared/src/auth_join.c")
SHARED_INC = Path("/home/dev/src/KrunkNative/shared/include")
COMPILE_PY = Path("/home/dev/src/krunkbots/python/compile_dataset.py")
EXTRACTOR_PY = Path("/home/dev/src/krunkbots/python/human_aim_extractor.py")
REFERENCE_PY = Path("/home/dev/src/krunkbots/python/human_aim_reference.py")
HMAC_POC_PY = Path("/home/dev/src/krunkbots/docs/defect_poc/poc_cap_hmac_replay.py")
LIVE_REF = Path("/home/dev/src/krunkbots/docs/human_aim_reference.json")
STAGE_BASE = Path("/var/tmp/krunk-data")


def extract_c_func(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise RuntimeError(f"Could not find {signature_prefix!r} in {BRIDGE}")
    brace = src.find("{", idx)
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    raise RuntimeError(f"Unbalanced braces extracting {signature_prefix!r}")


def sign_row(harness_bin: Path, key_hex: str, row: dict, placeholder: str) -> str:
    canonical = json.dumps(row, separators=(",", ":"))
    proc = subprocess.run([str(harness_bin), key_hex, canonical], capture_output=True, text=True, check=True)
    sig = proc.stdout.strip()
    assert len(sig) == 64
    return canonical.replace(placeholder, sig, 1)


def run_compile(shard: Path, out_npz: Path, key_file: Path, ledger: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(COMPILE_PY),
            "--input",
            str(shard),
            "--output",
            str(out_npz),
            "--human-only",
            "--hmac-key-file",
            str(key_file),
            "--nonce-ledger",
            str(ledger),
        ],
        capture_output=True,
        text=True,
    )


def main() -> int:
    src = BRIDGE.read_text(encoding="utf-8")
    fn_hex = extract_c_func(src, "static int trace_hex_val(")
    fn_parse = extract_c_func(src, "static int trace_parse_key_bytes(")
    fn_hmac = extract_c_func(src, "static void trace_hmac_sha256(")
    fn_bounded = extract_c_func(src, "static int trace_finite_bounded(")

    STAGE_BASE.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="poc_cap_comp_", dir=str(STAGE_BASE)))
    try:
        key_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        key_file = work / "hmac.key"
        key_file.write_text(key_hex + "\n", encoding="utf-8")

        harness_c = work / "harness.c"
        harness_bin = work / "harness"
        harness_c.write_text(
            f"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "auth_join.h"

{fn_bounded}
{fn_hex}
{fn_parse}
{fn_hmac}

int main(int argc, char **argv) {{
    if (argc == 2 && strcmp(argv[1], "--test-bounds") == 0) {{
        if (trace_finite_bounded(NAN, 100.0)) return 10;
        if (trace_finite_bounded(INFINITY, 100.0)) return 11;
        if (trace_finite_bounded(-INFINITY, 100.0)) return 12;
        if (trace_finite_bounded(1e308, 100.0)) return 13;
        if (trace_finite_bounded(-100.1, 100.0)) return 14;
        if (!trace_finite_bounded(1.25, 100.0)) return 15;
        puts("BOUNDS_OK");
        return 0;
    }}
    if (argc != 3) return 2;
    uint8_t key[64];
    size_t key_len = 0;
    if (!trace_parse_key_bytes((const uint8_t *)argv[1], strlen(argv[1]), key, &key_len)) return 3;
    char sig[65];
    trace_hmac_sha256(key, key_len, argv[2], strlen(argv[2]), sig);
    puts(sig);
    return 0;
}}
""",
            encoding="utf-8",
        )
        subprocess.run(
            ["cc", "-std=c11", "-O2", "-I", str(SHARED_INC), str(harness_c), str(AUTH_JOIN_C), "-lm", "-o", str(harness_bin)],
            check=True,
        )

        placeholder = "0" * 64
        base_t = 1798097000000
        # 10-tick sequence: target enters FOV at tick 0, fast flick on ticks 2-4, settle/reverse on tick 5,
        # shoot+headshot+kill on tick 6.
        yaws = [0.00, 0.00, 0.12, 0.28, 0.40, 0.36, 0.35, 0.35, 0.35, 0.35]
        pitches = [0.00, 0.00, 0.01, 0.02, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02]
        signed_lines = []
        for idx in range(10):
            t_ms = base_t + idx * 33
            shoot = idx == 6
            mask = 0x0041 if shoot else 0x0001
            dmg_events = (
                [
                    {
                        "type": "hit",
                        "source_id": 1,
                        "target_id": 42,
                        "amount": 100.0,
                        "damage": 100.0,
                        "headshot": True,
                        "crit": True,
                        "kill": True,
                        "is_ai": True,
                        "weapon_id": 2,
                        "t_ms": t_ms,
                    }
                ]
                if shoot
                else []
            )
            events = (
                [
                    {
                        "type": "kill",
                        "source_id": 1,
                        "killer_id": 1,
                        "target_id": 42,
                        "victim_id": 42,
                        "headshot": True,
                        "wallbang": False,
                        "weapon_id": 2,
                        "t_ms": t_ms,
                    }
                ]
                if shoot
                else []
            )
            row = {
                "schema_version": 2,
                "tick": idx,
                "t_ms": t_ms,
                "tick_rate_hz": 30,
                "send_rate_hz": 10,
                "client_dt_ms": 33.0,
                "match_id": "VA:test_1798097000",
                "room_id": "VA:test",
                "round_id": "round-1",
                "map_index": 0,
                "map_name": "map-0",
                "player_id": 1,
                "player_sid": 1,
                "session_id": "TestSess0001",
                "is_human": True,
                "source": "server_auth",
                "synthetic": False,
                "dropped_samples": 0,
                "human_proof": {
                    "attested_env": True,
                    "origin_verified": True,
                    "crypto_verified": True,
                    "attestation_kind": "hmac_sha256_v1",
                    "session_nonce": "11223344556677889900aabbccddeeff",
                    "row_sig": placeholder,
                    "source": "server_auth",
                    "synthetic": False,
                },
                "pos": [0.0, 0.0, 0.0],
                "vel": [0.0, 0.0, 0.0],
                "yaw": yaws[idx],
                "pitch": pitches[idx],
                "input_seq": 100 + idx,
                "move_dir": 0,
                "input_mask": mask,
                "on_ground": True,
                "did_jump": False,
                "crouch_val": 0.0,
                "slide_timer": 0.0,
                "can_slide": False,
                "aim_val": 0.0,
                "weapon": 2,
                "class_index": 0,
                "mode_id": 0,
                "hp": 100,
                "recoil_anim_y": None,
                "recoil_mlt": None,
                "god_mode": False,
                "noclip": False,
                "air_time": 0.0,
                "jump_event": None,
                "nearest_enemy": {
                    "target_id": 42,
                    "is_ai": True,
                    "pos": [10.0, 0.5, 25.0],
                    "vel": [4.0, 0.0, 0.0],
                    "hp": 100,
                    "height": 11.0,
                    "dist_u": round(math.sqrt(10.0**2 + 0.5**2 + 25.0**2), 5),
                    "yaw_err_rad": round(0.35 - yaws[idx], 6),
                    "pitch_err_rad": round(0.02 - pitches[idx], 6),
                    "in_fov": True,
                    "line_of_sight": None,
                    "visible_since_ms": base_t,
                },
                "damage_events": dmg_events,
                "events": events,
            }
            signed_lines.append(sign_row(harness_bin, key_hex, row, placeholder))

        shard_dir = work / "shards"
        shard_dir.mkdir()
        good_shard = shard_dir / "VA_test_completeness.jsonl"
        good_shard.write_text("\n".join(signed_lines) + "\n", encoding="utf-8")

        # Check 1: compile_dataset.py accepts signed shard with new fields
        out_npz = work / "out.npz"
        r1 = run_compile(good_shard, out_npz, key_file, work / "ledger1")
        assert r1.returncode == 0, f"Check 1 failed: {r1.stderr}"
        import numpy as np

        z = np.load(out_npz)
        assert int(np.sum(z["damage_dealt"])) == 100, f"Expected damage_dealt sum 100, got {np.sum(z['damage_dealt'])}"
        print(f"PASS 1: compile_dataset.py ACCEPTED new-field signed shard (rows=10, damage_dealt=100)")

        # Check 2: extractor + reference compute newly unblocked metrics
        ext_out = work / "extracted.json"
        ref_out = work / "ref.json"
        rext = subprocess.run(
            [
                sys.executable,
                str(EXTRACTOR_PY),
                "--shards-dir",
                str(shard_dir),
                "--output",
                str(ext_out),
                "--mode",
                "strict",
                "--hmac-key",
                str(key_file),
            ],
            capture_output=True,
            text=True,
        )
        assert rext.returncode == 0, f"Check 2 extractor failed: {rext.stderr}"
        rref = subprocess.run(
            [
                sys.executable,
                str(REFERENCE_PY),
                "--extracted",
                str(ext_out),
                "--output",
                str(ref_out),
                "--reference-id",
                "poc_completeness_synthetic_test",
            ],
            capture_output=True,
            text=True,
        )
        assert rref.returncode == 0, f"Check 2 reference failed: {rref.stderr}"
        ref = json.loads(ref_out.read_text(encoding="utf-8"))
        d = ref["distributions"]
        assert ref["schema_version"] == "2.0.0"
        assert d["tracking_error_rad"]["status"] == "measured" and d["tracking_error_rad"]["n"] == 10
        assert d["target_dist_u"]["status"] == "measured" and d["target_dist_u"]["n"] == 10
        assert d["reaction_latency_ms"]["status"] == "measured" and d["reaction_latency_ms"]["n"] == 1
        assert d["flick_time_ms"]["status"] == "measured" and d["flick_time_ms"]["n"] == 1
        assert d["overshoot_ratio"]["status"] == "measured" and d["overshoot_ratio"]["n"] == 1
        assert d["hit_rate"]["status"] == "measured" and d["hit_rate"]["value"] == 1.0
        assert d["headshot_rate"]["status"] == "measured" and d["headshot_rate"]["value"] == 1.0
        assert d["accuracy_vs_time_since_acquisition"]["status"] == "measured"
        assert d["aim_error_vs_target_angular_velocity"]["status"] == "measured"
        assert d["recoil_climb_rad"]["status"] == "insufficient_data_missing_recoil_telemetry"
        assert "2" in ref["provenance"]["weapon_stratification"]
        print(
            "PASS 2: extractor+reference v2.0.0 measured tracking_error_rad(n=10), target_dist_u(n=10), "
            "reaction_latency_ms(n=1), flick_time_ms(n=1), overshoot_ratio(n=1), hit_rate=1.0, headshot_rate=1.0; "
            "recoil_climb_rad honestly insufficient_data"
        )

        # Checks 3-6: tamper each new field -> REJECTED by HMAC
        tampers = [
            (3, "nearest_enemy.target_id", '"target_id":42', '"target_id":99'),
            (4, "nearest_enemy.yaw_err_rad", '"yaw_err_rad":0.35', '"yaw_err_rad":0.01'),
            (5, "damage_events[0].damage", '"damage":100.0', '"damage":1.0'),
            (6, "events[0].headshot", '"headshot":true', '"headshot":false'),
        ]
        for num, label, old, new in tampers:
            t_shard = work / f"tamper_{num}.jsonl"
            replaced = False
            out_lines = []
            for ln in signed_lines:
                if not replaced and old in ln:
                    out_lines.append(ln.replace(old, new, 1))
                    replaced = True
                else:
                    out_lines.append(ln)
            assert replaced, f"Tamper target {old!r} not found in signed shard"
            t_shard.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            rt = run_compile(t_shard, work / f"out_t{num}.npz", key_file, work / f"ledger_t{num}")
            assert rt.returncode != 0 and "invalid HMAC-SHA256 row_sig" in rt.stderr, (
                f"Check {num} ({label}) not rejected: rc={rt.returncode} stderr={rt.stderr}"
            )
            print(f"PASS {num}: tampered {label} REJECTED (invalid HMAC-SHA256 row_sig)")

        # Check 7: poison rows dropped by extractor
        poison_dir = work / "poison"
        poison_dir.mkdir()
        poison_shard = poison_dir / "poison.jsonl"
        poison_lines = []
        for idx, (yv, pv, dtv) in enumerate([(1e308, 0.0, 33.0), (0.0, 99.0, 33.0), (0.0, 0.0, 5000.0)]):
            pr = {
                "schema_version": 2,
                "tick": idx,
                "t_ms": base_t + idx * 33,
                "tick_rate_hz": 30,
                "client_dt_ms": dtv,
                "match_id": "VA:poison",
                "room_id": "VA:poison",
                "round_id": "round-1",
                "player_id": 1,
                "pos": [0.0, 0.0, 0.0],
                "vel": [0.0, 0.0, 0.0],
                "yaw": yv,
                "pitch": pv,
                "input_seq": 1 + idx,
                "input_mask": 0,
                "on_ground": True,
                "aim_val": 1.0,
                "is_human": True,
                "source": "server_auth",
                "synthetic": False,
            }
            poison_lines.append(json.dumps(pr, separators=(",", ":")))
        poison_shard.write_text("\n".join(poison_lines) + "\n", encoding="utf-8")
        p_ext = work / "poison_ext.json"
        rp = subprocess.run(
            [sys.executable, str(EXTRACTOR_PY), "--shards-dir", str(poison_dir), "--output", str(p_ext), "--mode", "all"],
            capture_output=True,
            text=True,
        )
        assert rp.returncode == 0
        pdata = json.loads(p_ext.read_text(encoding="utf-8"))
        assert pdata["total_samples_included"] == 0 and pdata["total_dropped_nonfinite"] == 3, pdata
        print("PASS 7: poison rows (yaw=1e308, pitch=99.0, dt_ms=5000.0) DROPPED (3/3)")

        # Check 8: C11 trace_finite_bounded rejects NaN/Inf/-Inf/1e308
        rb = subprocess.run([str(harness_bin), "--test-bounds"], capture_output=True, text=True, check=True)
        assert rb.stdout.strip() == "BOUNDS_OK"
        print("PASS 8: real C11 trace_finite_bounded() rejected NaN, Inf, -Inf, 1e308, and -100.1")

        # Check 9: replay PoC still 5/5
        rh = subprocess.run([sys.executable, str(HMAC_POC_PY)], capture_output=True, text=True)
        assert rh.returncode == 0 and "CAP-HMAC PASSED: 5/5 checks passed" in rh.stdout, rh.stdout + rh.stderr
        print("PASS 9: poc_cap_hmac_replay.py remained 5/5 PASS")

        # Check 10: live reference JSON v2.0.0 remains provisional=True
        live_ref = json.loads(LIVE_REF.read_text(encoding="utf-8"))
        assert live_ref["schema_version"] == "2.0.0" and live_ref["provisional"] is True
        print("PASS 10: docs/human_aim_reference.json is schema_version=2.0.0 and provisional=True")

        print("CAP-COMPLETENESS PASSED: 10/10 checks passed")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
