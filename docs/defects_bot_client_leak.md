# Bot client leak audit

Date: 2026-12-24
Scope: `/home/dev/src/KrunkNative` (C11/TS, writable), `/home/dev/src/KrunkRust` (Rust engine, read-only), edge frontend `172.16.5.10:/var/www/krunker-frontend/` (read-only), and `kn-gameserver@1..47` configs (read-only).
PoC script: `/home/dev/src/krunkbots/docs/defect_poc/poc_bot_client_leak.py`

## Summary

Regular clients should not be told which players are bots, how bots are configured, or what policy file drives them. This audit checked replication packets, client-side use, rendering parity, spectator/killcam paths, console commands, lobby pinning, and the deployed frontend bundle on `172.16.5.10`.

Two fixable leaks in `/home/dev/src/KrunkNative` were patched and verified against `poc_bot_client_leak.py`:
- `LEAK-02` (`shared/src/bots.c:795-801`): `NET_PLAYER_INFO_BOT` is now sent only when `game->mode && game->mode->config.bots_as_ai`.
- `LEAK-06` (`client/src/ui/hud_ui.c:2676,2739-2755`): `#chatList` rows now use `data-kind="human"` for both human and bot player lines instead of exposing `data-kind="bot"`.

Six findings remain open because they live in read-only `/home/dev/src/KrunkRust` or are upstream design choices guarded by existing unit tests.

## Field-by-field replication verdict table

| Surface | Field / slot | Server write side | Client read side | Verdict | Notes |
| --- | --- | --- | --- | --- | --- |
| KrunkNative | `uid` (`NetSpawnPacket`, `NetPlayerInfoPacket`) | `shared/src/bots.c:794,816` | `client/src/net/player_accounts.c:20` | NEEDED | Entity identity for rendering, hits, kills, and chat. |
| KrunkNative | `position[3]` | `shared/src/bots.c:827-829` | Player state update path | NEEDED | World position for rendering. |
| KrunkNative | `direction[2]` (yaw, pitch) | `shared/src/bots.c:830-831` | Player state update path | NEEDED | Character facing and weapon model orientation. |
| KrunkNative | `health`, `max_health` | `shared/src/bots.c:825-826` | Player state update path | NEEDED | Respawn/damage sync; same schema as humans. |
| KrunkNative | `class_index`, `secondary_index`, `attach_index`, `head_mlt`, `cosmetics`, `cosmetics_v7`, `skins` | `shared/src/bots.c:812,818-823` | Spawn/skin handler | NEEDED | Visual parity with humans; bots roll cosmetics and skins. |
| KrunkNative | `team`, `name`, `level`, `clan` | `shared/src/bots.c:796,799,824,832` | Scoreboard and nametag | NEEDED | Rolled levels 1-60 and clans from `k_bot_clans`. |
| KrunkNative | `NET_PLAYER_INFO_PREMIUM`, `NET_PLAYER_INFO_VERIFIED` | `shared/src/bots.c:797` | Scoreboard badge render | NEEDED | Visual parity with human account flags. |
| KrunkNative | `NET_PLAYER_INFO_BOT` (`1 << 6`) | `shared/src/bots.c:798` (fixed) | `client/src/net/player_accounts.c:78-81` | LEAK | Exposed bot identity to every human client. Now gated on `bots_as_ai`. |
| KrunkNative | `account_id` (`GAME_BOT_ACCOUNT_BASE + bot->id`) | `shared/src/bots.c:795`, `shared/include/bots.h:31` | `client/src/net/player_accounts.c:49` | LEAK | Sequential synthetic IDs `2,000,001+` fingerprint bots. Design choice ported from v7.1.4; asserted by `shared/tests/bot_test.c:241`. |
| KrunkNative | `bot_difficulty`, `bot_tier`, `state`, `target_uid`, `aim_offset` | Server-only (`GameBot`) | Not replicated | NEEDED (server-only) | Not written to wire packets in KrunkNative. |
| KrunkNative | `NET_EXT_BOT_CONFIG` / `NET_EXT_BOT_DEBUG` | `server/src/votekick.c:502-514` | `client/src/net/game_events.c:1544-1547` | SAFE (gated) | Checked against `CHAT_PERM_DEV` in `shared/src/chat_commands.c:666,673,694`. |
| KrunkRust | `ADD_PLAYERS[44]` (`KRUNKER_ADD_IS_BOT`) | `engine/kr-server/src/replication.rs:290` | `client/src/net/krunker_link.c:527` | SAFE | Hardcoded `MpValue::Bool(false)` on the wire. |
| KrunkRust | `ADD_PLAYERS[1]` (`KRUNKER_ADD_SID`) | `engine/kr-server/src/simbots.rs:212`, `replication.rs:244` | `client/src/net/krunker_link.c:484` | LEAK | Bots always get `sid >= 900_000` (`SIM_PLAYER_ID_BASE`). |
| KrunkRust | `ADD_PLAYERS[0]` (`KRUNKER_ADD_ID`, socket id) | `engine/kr-server/src/commands.rs:400` | `client/src/net/krunker_link.c:486` | LEAK | `exec_add_bot` passes empty string `""` instead of a random socket ID. |
| KrunkRust | `ADD_PLAYERS[10..52]` defaults (`level=1`, `clan=""`, cosmetics `-1`, `sec_index=2`) | `engine/kr-server/src/replication.rs:253-298` | `client/src/net/krunker_link.c:489-536` | LEAK (weak) | Identical hardcoded defaults make bots distinguishable from customized humans. |
| KrunkRust | `UPDATE_PLAYERS[0..11]` (`sid`, `x`, `y`, `z`, `xDire`, `yDire`, `stepVal`, `onGround`, `crouchVal`, `weapon`, `aimVal`, `grapple`) | `engine/kr-server/src/replication.rs:315-326` | Player renderer | NEEDED | Required to render movement, aim, crouch, weapon, and walk cycle. |
| KrunkRust | `UPDATE_PLAYERS[12]` (`ping`) | `engine/kr-server/src/replication.rs:327` | Scoreboard | SAFE (uniform) | Hardcoded `0` for all players, not unique to bots. |
| KrunkRust | `ScoreboardRow.ping` string | `engine/kr-hud/src/overlay/real_overlay.rs:97` | Scoreboard DOM | LEAK | Prints literal `"BOT"` instead of a numeric ping. |

## Severity table

| ID | Severity | Repo | File and line | Issue | Status |
| --- | --- | --- | --- | --- | --- |
| LEAK-01 | CRITICAL | KrunkRust (RO) | `engine/kr-server/src/commands.rs:260-294,747-854` | `execute_slash_command` has no permission gate. Any player can run `/bot_list`, `/bot_nav`, `/bot_config`, `/bot_type`, `/bot_place`, `/bot_kick`, `/bot_kill`, `/bot_mimic`, `/bot_difficulty`, `/bot_stop`, or `/bot_start`. `format_bots_snapshot` returns `policy`, server filesystem `path`, `sha256`, `room.bot_flags`, and every live bot's `id`, `tier`, and `behavior`. `/bot_stop`, `/bot_start`, `/addbot`, `/removebots`, and `/togglebot*` mutate live bots with no auth. | OPEN (read-only) |
| LEAK-02 | HIGH | KrunkNative | `shared/src/bots.c:795-801` | `bot_send_info` broadcast `NET_PLAYER_INFO_BOT` (`1 << 6`) unconditionally to every human client. The comment citing `showMessages` bypass was obsolete because `hud_ui.c:2741,2753` already gates bot lines on `show_messages`. | FIXED |
| LEAK-03 | HIGH | KrunkNative | `shared/src/bots.c:795`, `shared/include/bots.h:31` | `bot_send_info` assigns sequential `account_id = GAME_BOT_ACCOUNT_BASE + bot->id` (`2,000,001+`), which fingerprints bots even without `NET_PLAYER_INFO_BOT`. Design choice from Krunker v7.1.4; `shared/tests/bot_test.c:241` asserts `info->account_id > GAME_BOT_ACCOUNT_BASE`. Recommend changing to `0` (guest) or non-contiguous IDs and updating `bot_test.c`. | OPEN (design choice) |
| LEAK-04 | HIGH | KrunkRust (RO) | `engine/kr-server/src/simbots.rs:212` | `SIM_PLAYER_ID_BASE = 900_000` puts every simulated bot in an obvious high SID band. Recommend allocating bot SIDs from the same counter as human connections. | OPEN (read-only) |
| LEAK-05 | HIGH | KrunkRust (RO) | `engine/kr-server/src/commands.rs:400` | `exec_add_bot` passes `""` as `socket_id` in `encode_add_players(&[("", &player)])`. Real players carry non-empty socket IDs. Recommend generating a random socket ID matching connection IDs. | OPEN (read-only) |
| LEAK-06 | MEDIUM | KrunkNative | `client/src/ui/hud_ui.c:2676,2739-2755` | `hud_ui_add_player_chat` and `hud_ui_add_chat_channel` set DOM attribute `data-kind="bot"` on `#chatList` rows for bots vs `data-kind="human"` for humans. | FIXED |
| LEAK-07 | MEDIUM | KrunkRust (RO) | `engine/kr-hud/src/overlay/real_overlay.rs:97` | Scoreboard HTML prints `"BOT"` in the PING column when `r.is_bot` is true. Recommend rendering a realistic latency string. | OPEN (read-only) |
| LEAK-08 | LOW | KrunkNative | `shared/src/demo.c:342` | Demo scrubber keeps `NET_PLAYER_INFO_BOT` (`info.flags &= NET_PLAYER_INFO_BOT;`). Asserted by `shared/tests/demo_test.c:353`. Recommend clearing `info.flags = 0` for non-AI-mode demos. | OPEN (design choice) |

## Console command info-leak classification (`KrunkRust`)

In `engine/kr-server/src/commands.rs:747-854`, the `bot_*` commands expose the following fields in server chat with no role check:

| Field | Classification | Reason |
| --- | --- | --- |
| `policy={fmt}` (`KRBOT1`, `KRBOT2`, `fallback-default`) | INFO LEAK | Reveals the policy architecture/version running on the instance. |
| `path={path}` (from `POLICY_BIN_ENV` / `POLICY_JSON_ENV` / `POLICY_LEGACY_ENV`) | INFO LEAK | Exposes server filesystem layout and weights filename. |
| `sha256={sha}` | INFO LEAK | Identifies the exact deployed brain weights binary for targeted counter-play. |
| `flags=(look,follow,shoot)` (`room.bot_flags`) | INFO LEAK | Reveals live server-side bot control toggles to players. |
| `id={player_id}` | INFO LEAK | Lists every live bot entity ID in the lobby. |
| `tier={BotSkillTier}` | INFO LEAK | Tells players each bot's configured skill tier. |
| `behavior={SimBehavior}` | INFO LEAK | Reveals each bot's live FSM state (`Roam`, `Engage`, `Reload`, `Retreat`). |

All of those fields should be restricted to authenticated dev/admin callers only.

## Client use, rendering, spectator, and edge frontend checks

- Client aim assist, ESP, wallhack, outline, hitbox size, tracers, footstep volume, animation rate: none of `KrunkNative/client/src/`, `KrunkNative/shared/src/player.c`, or `KrunkRust/engine/kr-render/` branch on `is_bot` to alter hitboxes, outlines, shadows, audio, or animations.
- Spectator and killcam: `KrunkNative/client/src/spectate.c:202` only skips bots when `mode.config.bots_as_ai` is enabled. No target list, tier, or policy state is sent to spectators or killcams.
- Edge frontend `172.16.5.10:/var/www/krunker-frontend/` (checked read-only on 2026-12-24):
  - `frvr-hooks.js` (9,786 B): no bot leak references.
  - `main-0f61622aee39.js` (32,806 B; current deployed hash replacing `main-75daa033c5ea.js`): no bot leak references.
  - `worker-3c66e412e245.js` (39,034 B; current deployed hash replacing `worker-03b9caa289c0.js`): parses stride-53 `"0"` frames only for own `sid` and position; does not read or expose `isBot` (slot 44).
  - `kr-sidecar.js` (29,772 B): no bot leak references (`render_tier` only).
  - `pkg-gl/kr_app-add87be5acf3.js` (146,773 B) and `sidecar/kr_frvr_sidecar.js` (17,574 B): no bot leak hits in grep.
- `kn-gameserver@1..47` (`systemctl cat kn-gameserver@1` and `/etc/krunknative/server-1.cfg`): unit file passes no `KR_BOT_WEIGHTS` or `SSS:` env vars to clients. `server-1.cfg` sets `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal`, `maps burg_new`.

## Verification

Before fixes (`python3 /home/dev/src/krunkbots/docs/defect_poc/poc_bot_client_leak.py`):
- Exit code 1: `0/8 passed; 2 fixable KrunkNative FAIL(s); 6 read-only/design OPEN.`

After fixes in `KrunkNative` (`shared/src/bots.c`, `client/src/ui/hud_ui.c`, `client/src/net/game_events.c`):
- Exit code 0: `2/8 passed; 0 fixable KrunkNative FAIL(s); 6 read-only/design OPEN.`
- `LEAK-02` PASS, `LEAK-06` PASS.
- `cmake --build cmake-build-release --target bot_test client_bin server_bin` exited 0; `./cmake-build-release/bot_test` printed `Test OK`.
