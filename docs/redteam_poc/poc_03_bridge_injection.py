#!/usr/bin/env python3
"""PoC 03: Verify real v10_bridge.c JSONL escaping, gameId allowlist, and non-finite checks.

Reads the REAL /home/dev/src/KrunkNative/server/bridge/v10_bridge.c source directly
(no inline copy of pre-fix code), extracts `trace_is_safe_lobby_id`, `fputs_json_str`,
and `trace_finite_or_zero` verbatim, compiles them into a C11 test harness under
/home/dev/.cache/krunkbots/redteam/poc03, and asserts:
  1. `gameId` with quotes/injection is rejected by `trace_is_safe_lobby_id`.
  2. `fputs_json_str` escapes quotes, backslashes, and control characters so strict RFC 8259
     JSON parsing preserves the exact payload without key injection.
  3. `trace_on_input_frames` in v10_bridge.c calls `fputs_json_str` for dynamic strings and
     checks `isfinite(...)` before emitting floats.
  4. `trace_on_recon` checks `isfinite(...)` on pos, vel, yaw, aim, crouch, and slide_ms.
Cleans up its scratch directory afterward.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

BRIDGE = Path("/home/dev/src/KrunkNative/server/bridge/v10_bridge.c")
TMP = Path("/home/dev/.cache/krunkbots/redteam/poc03")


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


def main() -> int:
    src = BRIDGE.read_text(encoding="utf-8")
    fn_safe_lobby = extract_c_func(src, "static int trace_is_safe_lobby_id(")
    fn_json_str = extract_c_func(src, "static void fputs_json_str(")
    fn_finite = extract_c_func(src, "static double trace_finite_or_zero(")
    fn_recon = extract_c_func(src, "static void trace_on_recon(")
    fn_input = extract_c_func(src, "static void trace_on_input_frames(")

    # Static assertions against the real writer functions.
    assert "fputs_json_str(row_fp, match_id)" in fn_input or "fputs_json_str(s->trace_fp, match_id)" in fn_input, "match_id not escaped via fputs_json_str"
    assert "fputs_json_str(row_fp, s->lobby_id)" in fn_input or "fputs_json_str(s->trace_fp, s->lobby_id)" in fn_input, "room_id not escaped via fputs_json_str"
    assert "fputs_json_str(row_fp, src)" in fn_input or "fputs_json_str(s->trace_fp, src)" in fn_input, "source not escaped via fputs_json_str"
    assert "fputs_json_str(row_fp, s->trace_nonce)" in fn_input or "fputs_json_str(s->trace_fp, s->trace_nonce)" in fn_input, "session_nonce not escaped via fputs_json_str"
    assert "isfinite(dt_ms)" in fn_input and "isfinite(f_yaw)" in fn_input and "isfinite(f_pitch)" in fn_input, (
        "trace_on_input_frames missing isfinite guards"
    )
    for field in ("(double)fx", "(double)fy", "(double)fz", "(double)vx", "(double)vy", "(double)vz", "(double)yaw", "(double)aim", "(double)crouch", "slide_ms"):
        assert f"isfinite({field})" in fn_recon, f"trace_on_recon missing isfinite({field})"

    harness = f"""
#include <math.h>
#include <stdio.h>
#include <stddef.h>

{fn_safe_lobby}
{fn_json_str}
{fn_finite}

int main(void) {{
    const char *evil_gid = "VA:x\\",\\"is_human\\":false,\\"injected\\":1,\\"a\\":\\"";
    const char *good_gid = "VA:room-1_ok";
    printf("SAFE_EVIL=%d\\n", trace_is_safe_lobby_id(evil_gid));
    printf("SAFE_GOOD=%d\\n", trace_is_safe_lobby_id(good_gid));
    printf("JSON_LINE={{\\"room_id\\":");
    fputs_json_str(stdout, evil_gid);
    printf(",\\"source\\":");
    fputs_json_str(stdout, "bad\\"\\n\\t\\\\src");
    printf(",\\"v\\":%.1f}}\\n", trace_finite_or_zero(NAN));
    return 0;
}}
"""
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    try:
        c_file = TMP / "poc03_real.c"
        exe = TMP / "poc03_real"
        c_file.write_text(harness, encoding="utf-8")
        subprocess.run(["cc", "-std=c11", "-O2", str(c_file), "-lm", "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True).splitlines()
        kv = dict(line.split("=", 1) for line in out)

        assert kv["SAFE_EVIL"] == "0", f"evil gameId accepted: {kv['SAFE_EVIL']}"
        assert kv["SAFE_GOOD"] == "1", f"good gameId rejected: {kv['SAFE_GOOD']}"
        parsed = json.loads(
            kv["JSON_LINE"],
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-RFC8259 constant: {c}")),
        )
        assert set(parsed.keys()) == {"room_id", "source", "v"}, f"key injection detected: {parsed}"
        assert parsed["room_id"] == 'VA:x","is_human":false,"injected":1,"a":"'
        assert parsed["source"] == 'bad"\n\t\\src'
        assert parsed["v"] == 0.0

        print("PASS: poc_03 verified REAL v10_bridge.c functions:")
        print("  - trace_is_safe_lobby_id rejected injection gameId (0) and accepted VA:room-1_ok (1)")
        print("  - fputs_json_str escaped quotes/newlines/tabs/backslashes under strict RFC 8259 parse")
        print("  - trace_on_input_frames & trace_on_recon contain all isfinite(...) and fputs_json_str checks")
        return 0
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
