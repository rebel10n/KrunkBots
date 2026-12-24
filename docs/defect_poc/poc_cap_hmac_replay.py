#!/usr/bin/env python3
"""PoC CAP-HMAC: Verify real C11 HMAC-SHA256 signing, tamper rejection, and replay rejection.

Extracts trace_hex_val, trace_parse_key_bytes, and trace_hmac_sha256 from
/home/dev/src/KrunkNative/server/bridge/v10_bridge.c, compiles them against
/home/dev/src/KrunkNative/shared/src/auth_join.c, signs a real v2 JSONL shard,
and tests compile_dataset.py --human-only --hmac-key-file --nonce-ledger for:
  1. Properly signed shard -> ACCEPTED (exit 0).
  2. Tampered pos value -> REJECTED (exit != 0).
  3. Wrong HMAC key -> REJECTED (exit != 0).
  4. Forged row claiming crypto_verified=true without valid row_sig -> REJECTED (exit != 0).
  5. Replayed shard (same session_nonce in cross-run ledger) -> REJECTED (exit != 0).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BRIDGE = Path("/home/dev/src/KrunkNative/server/bridge/v10_bridge.c")
AUTH_JOIN_C = Path("/home/dev/src/KrunkNative/shared/src/auth_join.c")
SHARED_INC = Path("/home/dev/src/KrunkNative/shared/include")
COMPILE_PY = Path("/home/dev/src/krunkbots/python/compile_dataset.py")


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

    work = Path(tempfile.mkdtemp(prefix="poc_cap_hmac_"))
    try:
        key_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        wrong_key_hex = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
        key_file = work / "hmac.key"
        wrong_key_file = work / "wrong.key"
        key_file.write_text(key_hex + "\n", encoding="utf-8")
        wrong_key_file.write_text(wrong_key_hex + "\n", encoding="utf-8")
        ledger = work / "nonce.ledger"

        harness_c = work / "sign_harness.c"
        harness_bin = work / "sign_harness"
        harness_c.write_text(
            f"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "auth_join.h"

{fn_hex}
{fn_parse}
{fn_hmac}

int main(int argc, char **argv) {{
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
            ["cc", "-std=c11", "-O2", "-I", str(SHARED_INC), str(harness_c), str(AUTH_JOIN_C), "-o", str(harness_bin)],
            check=True,
        )

        placeholder = "0" * 64
        base_row = {
            "schema_version": 2,
            "tick": 0,
            "t_ms": 1798097000000,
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
                "session_nonce": "aabbccddeeff00112233445566778899",
                "row_sig": placeholder,
                "source": "server_auth",
                "synthetic": False,
            },
            "pos": [1.0, 2.0, 3.0],
            "vel": [0.0, 0.0, 0.0],
            "yaw": 0.5,
            "pitch": 0.1,
            "input_seq": 10,
            "move_dir": 0,
            "input_mask": 1,
            "on_ground": True,
            "did_jump": False,
            "crouch_val": 0.0,
            "slide_timer": 0.0,
            "can_slide": False,
            "aim_val": 0.0,
            "weapon": 0,
            "class_index": 0,
            "hp": 100,
            "god_mode": False,
            "noclip": False,
            "air_time": 0.0,
            "jump_event": None,
            "damage_events": [],
            "events": [],
        }
        canonical = json.dumps(base_row, separators=(",", ":"))
        sig_proc = subprocess.run([str(harness_bin), key_hex, canonical], capture_output=True, text=True, check=True)
        real_sig = sig_proc.stdout.strip()
        assert len(real_sig) == 64
        signed_line = canonical.replace(placeholder, real_sig, 1)

        good_shard = work / "good.jsonl"
        good_shard.write_text(signed_line + "\n", encoding="utf-8")

        tampered_shard = work / "tampered.jsonl"
        tampered_shard.write_text(signed_line.replace('"pos":[1.0,2.0,3.0]', '"pos":[9.0,2.0,3.0]', 1) + "\n", encoding="utf-8")

        forged_shard = work / "forged.jsonl"
        forged_row = dict(base_row)
        forged_proof = dict(base_row["human_proof"])
        del forged_proof["row_sig"]
        forged_proof["attestation_kind"] = "origin_header_only"
        forged_row["human_proof"] = forged_proof
        forged_shard.write_text(json.dumps(forged_row, separators=(",", ":")) + "\n", encoding="utf-8")

        passed = 0
        # 1. Valid signed shard -> ACCEPTED
        r1 = run_compile(good_shard, work / "out1.npz", key_file, ledger)
        if r1.returncode != 0:
            raise AssertionError(f"Expected valid signed shard accepted, got rc={r1.returncode}: {r1.stderr}")
        print(f"PASS 1: signed shard ACCEPTED (rc=0): {r1.stdout.strip()}")
        passed += 1

        # 2. Tampered shard -> REJECTED
        r2 = run_compile(tampered_shard, work / "out2.npz", key_file, work / "ledger2")
        if r2.returncode == 0 or "invalid HMAC-SHA256 row_sig" not in r2.stderr:
            raise AssertionError(f"Expected tampered shard rejected, got rc={r2.returncode}: {r2.stderr}")
        print("PASS 2: tampered shard REJECTED (invalid HMAC-SHA256 row_sig)")
        passed += 1

        # 3. Wrong key -> REJECTED
        r3 = run_compile(good_shard, work / "out3.npz", wrong_key_file, work / "ledger3")
        if r3.returncode == 0 or "invalid HMAC-SHA256 row_sig" not in r3.stderr:
            raise AssertionError(f"Expected wrong-key shard rejected, got rc={r3.returncode}: {r3.stderr}")
        print("PASS 3: wrong-key shard REJECTED (invalid HMAC-SHA256 row_sig)")
        passed += 1

        # 4. Unsigned forged shard -> REJECTED
        r4 = run_compile(forged_shard, work / "out4.npz", key_file, work / "ledger4")
        if r4.returncode == 0 or "attestation_kind" not in r4.stderr:
            raise AssertionError(f"Expected forged shard rejected, got rc={r4.returncode}: {r4.stderr}")
        print("PASS 4: unsigned forged shard REJECTED (unsupported attestation_kind)")
        passed += 1

        # 5. Replayed shard against cross-run ledger -> REJECTED
        r5 = run_compile(good_shard, work / "out5.npz", key_file, ledger)
        if r5.returncode == 0 or "replayed session_nonce" not in r5.stderr:
            raise AssertionError(f"Expected replayed shard rejected, got rc={r5.returncode}: {r5.stderr}")
        print("PASS 5: replayed shard REJECTED (replayed session_nonce in cross-run ledger)")
        passed += 1

        print(f"CAP-HMAC PASSED: {passed}/5 checks passed")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
