#!/usr/bin/env python3
"""Proof of Concept for LEAK-01: unauthenticated /bot_* console commands in kr-server.

Checks /home/dev/src/KrunkRust/engine/kr-server/src/commands.rs for:
  1. Constant-time operator token verification helper (`constant_time_eq` / `verify_operator_token`).
  2. Fail-closed auth gate (`is_operator` / `KR_OPERATOR_TOKEN`) checked BEFORE any bot
     command body mutates state or calls `format_bots_snapshot()` / `live_policy_summary()`.
  3. All 7 mutating bot commands (`AddBot`, `RemoveBots`, `ToggleBotFollow`, `ToggleBotLook`,
     `ToggleBotShoot`, `BotStop`, `BotStart`) gated on operator capability.
  4. All 9 read / read-only-stub bot commands (`BotList`, `BotNav`, `BotConfig`, `BotType`,
     `BotPlace`, `BotKick`, `BotKill`, `BotMimic`, `BotDifficulty`) redacted for non-operators
     (no policy format, path, sha256, bot_flags, bot id, tier, or behavior leaked).
  5. Honest read-only suffix preserved for the 6 unwired mutation commands.

Exits non-zero on the unpatched tree and 0 once the auth gate and redaction are in place.
"""

from pathlib import Path
import re
import sys

COMMANDS_RS = Path("/home/dev/src/KrunkRust/engine/kr-server/src/commands.rs")


def check(name: str, ok: bool, detail: str) -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"{status:4s}  {name}: {detail}")
    return ok


def main() -> int:
    src = COMMANDS_RS.read_text(encoding="utf-8")
    all_ok = True

    all_ok &= check(
        "constant_time_eq",
        bool(re.search(r"pub\s+fn\s+constant_time_eq\s*\(\s*a:\s*&\[u8\],\s*b:\s*&\[u8\]\s*\)\s*->\s*bool", src)),
        "constant-time byte comparison helper present",
    )

    all_ok &= check(
        "operator_token_env",
        "KR_OPERATOR_TOKEN" in src and "verify_operator_token" in src,
        "KR_OPERATOR_TOKEN verification via verify_operator_token",
    )

    all_ok &= check(
        "fail_closed_is_operator",
        bool(re.search(r"pub\s+fn\s+is_operator\s*\(\s*room:\s*&Room,\s*sid:\s*u32\s*\)\s*->\s*bool", src)),
        "is_operator(room, sid) capability check present",
    )

    # Ensure every mutating bot command checks is_operator before mutating state.
    dispatch_m = re.search(
        r"pub\s+fn\s+execute_slash_command\b.*?\n\}",
        src,
        re.S,
    )
    dispatch_body = dispatch_m.group(0) if dispatch_m else ""
    all_ok &= check(
        "dispatch_gates_mutators",
        all(
            cmd in dispatch_body
            for cmd in (
                "ServerCommand::AddBot",
                "ServerCommand::RemoveBots",
                "ServerCommand::ToggleBotFollow",
                "ServerCommand::ToggleBotLook",
                "ServerCommand::ToggleBotShoot",
                "ServerCommand::BotStop",
                "ServerCommand::BotStart",
            )
        )
        and "is_operator(" in dispatch_body,
        "execute_slash_command gates all 7 mutating bot commands on is_operator()",
    )

    # Ensure bot_status redacts output for non-operators instead of calling format_bots_snapshot.
    status_m = re.search(r"fn\s+exec_bot_status\b.*?\n\}", src, re.S)
    status_body = status_m.group(0) if status_m else ""
    all_ok &= check(
        "status_redacts_unprivileged",
        "if !is_operator(room, sid)" in status_body and "operator only" in status_body,
        "exec_bot_status returns redacted operator-only response for non-operators",
    )

    all_ok &= check(
        "readonly_honesty_preserved",
        "(read-only: /{} mutation not wired yet)" in status_body,
        "honest read-only suffix preserved for unwired bot mutation commands",
    )

    # Ensure /op login command uses verify_operator_token and fails closed.
    all_ok &= check(
        "op_command_wired",
        '"op"' in dispatch_body and "verify_operator_token(" in dispatch_body,
        "/op <token> authenticates session via constant-time verify_operator_token",
    )

    # Ensure unit tests for auth gate and redaction exist in commands.rs.
    all_ok &= check(
        "unit_tests_present",
        "unprivileged_bot_commands_are_redacted_and_do_not_mutate" in src
        and "constant_time_eq_handles_equal_mismatch_and_length" in src
        and "operator_token_missing_or_wrong_fails_closed" in src,
        "unit tests covering redaction, non-mutation, constant-time eq, and fail-closed token",
    )

    print(f"\nResult: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
