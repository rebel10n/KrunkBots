#!/usr/bin/env python3
"""Regression check (failing PoC) for bot client leaks across KrunkNative and KrunkRust.

Checks:
  LEAK-01 (CRITICAL, KrunkRust read-only): unauthenticated /bot_* commands in commands.rs
          return policy format, filesystem path, SHA-256, room.bot_flags, bot id, tier, behavior.
  LEAK-02 (HIGH, KrunkNative fixable): bot_send_info() unconditionally broadcasts
          NET_PLAYER_INFO_BOT (flags |= 1<<6) to every human player.
  LEAK-03 (HIGH, KrunkNative design/upstream): bot_send_info() assigns sequential
          account_id = GAME_BOT_ACCOUNT_BASE + bot->id (2,000,000+).
  LEAK-04 (HIGH, KrunkRust read-only): SIM_PLAYER_ID_BASE = 900_000 marks every bot sid.
  LEAK-05 (HIGH, KrunkRust read-only): exec_add_bot() passes empty socket_id "" in ADD_PLAYERS.
  LEAK-06 (MEDIUM, KrunkNative fixable): hud_ui.c emits data-kind="bot" on #chatList DOM rows.
  LEAK-07 (MEDIUM, KrunkRust read-only): real_overlay.rs prints "BOT" in the scoreboard PING column.
  LEAK-08 (LOW, KrunkNative design/upstream): demo.c scrub preserves NET_PLAYER_INFO_BOT.

Exit code is 0 only when all fixable KrunkNative checks pass and no unexpected leak remains.
Pass --strict to also fail on read-only KrunkRust / design-choice findings.
"""

from pathlib import Path
import re
import sys

KN = Path("/home/dev/src/KrunkNative")
KR = Path("/home/dev/src/KrunkRust")
STRICT = "--strict" in sys.argv

results = []


def check(cid: str, severity: str, scope: str, ok: bool, detail: str) -> None:
    status = "PASS" if ok else "FAIL"
    results.append((cid, severity, scope, ok, detail))
    print(f"{status:4s}  {cid} [{severity:8s}] ({scope}) {detail}")


# LEAK-01: KrunkRust unauthenticated /bot_* commands returning policy path, sha256, tier, behavior
kr_cmd = (KR / "engine/kr-server/src/commands.rs").read_text(encoding="utf-8")
has_snapshot_leak = bool(
    re.search(r"policy=\{fmt\}\s+path=\{path\}\s+sha256=\{sha\}", kr_cmd)
    and re.search(r"id=\{\}\s+tier=\{\:\?\}\s+behavior=\{\:\?\}", kr_cmd)
)
has_auth_gate = "is_admin" in kr_cmd or "is_dev" in kr_cmd or "require_dev" in kr_cmd or "is_operator" in kr_cmd
check(
    "LEAK-01",
    "CRITICAL",
    "krunkrust-ro",
    not (has_snapshot_leak and not has_auth_gate),
    "commands.rs format_bots_snapshot leaks policy/path/sha256/flags/id/tier/behavior without auth gate",
)

# LEAK-02: KrunkNative bot_send_info unconditionally sets NET_PLAYER_INFO_BOT
kn_bots = (KN / "shared/src/bots.c").read_text(encoding="utf-8")
m_info = re.search(r"static void bot_send_info\([^)]*\)\s*\{(.*?)\n\}", kn_bots, re.S)
bots_body = m_info.group(1) if m_info else ""
# Check whether NET_PLAYER_INFO_BOT is emitted unconditionally (not gated on bots_as_ai)
uncond_bot_flag = bool(
    "NET_PLAYER_INFO_BOT" in bots_body
    and "bots_as_ai" not in bots_body
)
check(
    "LEAK-02",
    "HIGH",
    "krunknative",
    not uncond_bot_flag,
    "shared/src/bots.c bot_send_info sets NET_PLAYER_INFO_BOT unconditionally"
    if uncond_bot_flag
    else "shared/src/bots.c bot_send_info gates/omits NET_PLAYER_INFO_BOT",
)

# LEAK-03: KrunkNative GAME_BOT_ACCOUNT_BASE sequential account IDs
seq_acct = "info.account_id = GAME_BOT_ACCOUNT_BASE + bot->id;" in bots_body
check(
    "LEAK-03",
    "HIGH",
    "krunknative-design",
    not seq_acct,
    "shared/src/bots.c bot_send_info uses sequential GAME_BOT_ACCOUNT_BASE + bot->id (2,000,000+)"
    if seq_acct
    else "shared/src/bots.c bot_send_info no longer uses sequential GAME_BOT_ACCOUNT_BASE",
)

# LEAK-04: KrunkRust SIM_PLAYER_ID_BASE = 900_000
kr_sim = (KR / "engine/kr-server/src/simbots.rs").read_text(encoding="utf-8")
high_sid_base = bool(re.search(r"pub const SIM_PLAYER_ID_BASE:\s*u32\s*=\s*900_000;", kr_sim))
check(
    "LEAK-04",
    "HIGH",
    "krunkrust-ro",
    not high_sid_base,
    "engine/kr-server/src/simbots.rs uses distinguishable SIM_PLAYER_ID_BASE = 900_000"
    if high_sid_base
    else "SIM_PLAYER_ID_BASE changed",
)

# LEAK-05: KrunkRust exec_add_bot empty socket id ""
empty_sock = 'encode_add_players(&[("", &player)])' in kr_cmd
check(
    "LEAK-05",
    "HIGH",
    "krunkrust-ro",
    not empty_sock,
    'engine/kr-server/src/commands.rs exec_add_bot sends empty socket_id "" in ADD_PLAYERS'
    if empty_sock
    else "exec_add_bot sends non-empty socket_id",
)

# LEAK-06: KrunkNative hud_ui.c data-kind="bot" DOM attribute leak
kn_hud = (KN / "client/src/ui/hud_ui.c").read_text(encoding="utf-8")
dom_bot_attr = bool(re.search(r'human\s*\?\s*"human"\s*:\s*"bot"', kn_hud))
check(
    "LEAK-06",
    "MEDIUM",
    "krunknative",
    not dom_bot_attr,
    'client/src/ui/hud_ui.c sets data-kind="bot" on #chatList rows'
    if dom_bot_attr
    else "client/src/ui/hud_ui.c no longer emits data-kind=\"bot\"",
)

# LEAK-07: KrunkRust real_overlay.rs scoreboard PING column prints "BOT"
kr_ov = (KR / "engine/kr-hud/src/overlay/real_overlay.rs").read_text(encoding="utf-8")
ping_bot = 'if r.is_bot { "BOT" }' in kr_ov
check(
    "LEAK-07",
    "MEDIUM",
    "krunkrust-ro",
    not ping_bot,
    'engine/kr-hud/src/overlay/real_overlay.rs prints "BOT" in scoreboard PING column'
    if ping_bot
    else "real_overlay.rs no longer prints BOT in PING column",
)

# LEAK-08: KrunkNative demo.c retains NET_PLAYER_INFO_BOT after scrubbing
kn_demo = (KN / "shared/src/demo.c").read_text(encoding="utf-8")
demo_retains = "info.flags &= NET_PLAYER_INFO_BOT;" in kn_demo
check(
    "LEAK-08",
    "LOW",
    "krunknative-design",
    not demo_retains,
    "shared/src/demo.c demo scrub retains NET_PLAYER_INFO_BOT"
    if demo_retains
    else "shared/src/demo.c strips NET_PLAYER_INFO_BOT",
)

fixable_fails = [r for r in results if not r[3] and r[2] == "krunknative"]
all_fails = [r for r in results if not r[3]]
print(
    f"\nSummary: {len(results) - len(all_fails)}/{len(results)} passed; "
    f"{len(fixable_fails)} fixable KrunkNative FAIL(s); "
    f"{len(all_fails) - len(fixable_fails)} read-only/design OPEN."
)
if STRICT:
    sys.exit(1 if all_fails else 0)
sys.exit(1 if fixable_fails else 0)
