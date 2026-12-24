# Native server bot path audit and defect report

Date: 2026-12-24

## Plain answer

Master's live game runs the **C11 NextBot implementation** in `/home/dev/src/KrunkNative/shared/src/bots.c` (plus its companion files totaling 7,834 lines), **not** the Rust `kr-server` implementation under `/home/dev/src/KrunkRust/engine/kr-server/`.

All 47 active `kn-gameserver@1..47.service` units on edge (`172.16.5.10`) execute `/opt/krunknative-svc/current/bin/server_bin`, which resolves to `/opt/krunknative-svc/releases/trixie-b66c56e4350d/bin/server_bin`. All 47 configs (`/etc/krunknative/server-*.cfg`) set `bot_quota 8`, `bot_quota_grace 10`, and `bot_difficulty normal`.

A separate Rust process, `/opt/abulxt-wisp/kr-server` (PID `1724621`), is running on `127.0.0.1:8084`, but it is launched with `--no-lobby-bots` and does not contain the strings from the Rust bot-fix wave (`resolve_hitscan_at`, `MAX_ABS_WEIGHT`, `forward_canonical_v1`, `UNKNOWN_MODE_ID_FALLBACKS`, `session_nonce`). None of the Rust bot fixes apply to the 47 live game lobbies.

## Live binary version table

| Field | `kn-gameserver@1..47` (live lobbies) | `/opt/abulxt-wisp/kr-server` (side process) |
| --- | --- | --- |
| Systemd / process | `kn-gameserver@1..47.service` (47/47 active) | PID `1724621` |
| Command line | `/opt/krunknative-svc/current/bin/server_bin --headless --no-cli --cfg /etc/krunknative/server-%i.cfg` | `/opt/abulxt-wisp/kr-server --bind 127.0.0.1:8084 --public-host coordinator.krunk.io --public-port 443 --region sss --tick-rate 30 --no-lobby-bots` |
| Resolved binary path | `/opt/krunknative-svc/releases/trixie-b66c56e4350d/bin/server_bin` | `/opt/abulxt-wisp/kr-server` |
| Size (bytes) | `3954576` | `1260776` |
| Timestamp (UTC) | `2026-12-24 01:05:37.327085985 +0000` | `2026-12-24 06:47:36.550637330 +0000` |
| SHA256 | `62651fb66201a3c1177ca01ad08a76518ed6e6592df419893592a251c7ecab88` | `193123e1c954567fe89b0a84dda36fb0c00d4270f5ce764b2d2074e5658d0202` |
| ELF Build ID (SHA1) | `8f3f2eabbd8d402b32289b69c62359da1b3d7d23` | not queried |
| Stripped | No (`nm` exposes `bot_attack`, `bot_nav_find_path`, `bot_chat_*`, etc.) | not queried |
| Linked libraries | `libcurl.so.4`, `libm.so.6`, `libssl.so.3`, `libcrypto.so.3`, `libcrypt.so.1`, `libstdc++.so.6`, `libgcc_s.so.1`, `libc.so.6` (plus curl/gnutls/krb5 transitive libs) | not queried |
| Active bot config | `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal` (all 47 cfgs) | `--no-lobby-bots` |

### Symbol and string presence on edge

| Pattern | Live `server_bin` count | `/opt/abulxt-wisp/kr-server` count |
| --- | ---: | ---: |
| `resolve_hitscan_at` | 0 | 0 |
| `MAX_ABS_WEIGHT` | 0 | 0 |
| `forward_canonical_v1` | 0 | 0 |
| `UNKNOWN_MODE_ID_FALLBACKS` | 0 | 0 |
| `session_nonce` | 0 | 0 |
| `kr_server` | 0 | n/a |
| `kr-server` | 0 | n/a |
| `server_bin` | 3 | n/a |
| `bot_flags` | 1 | n/a |
| `sim_agents` | 0 | n/a |
| `auto_aim` | 0 | n/a |
| `bot_tier` | 0 | n/a |
| `bot_skill` | 0 | n/a |

## Side-by-side bot implementation comparison

| Dimension | C11 `KrunkNative` (`shared/src/bots.c` + 8 files, 7,834 lines) | Rust `KrunkRust` (`engine/kr-server/src/simbots.rs` + `bot_nn.rs`, 4,227 lines) |
| --- | --- | --- |
| Live in 47 `kn-gameserver@*` lobbies | Yes (all 47 instances) | No (`--no-lobby-bots` side process only) |
| Bot AI types | NextBot (`BOT_TYPE_NEXTBOT`, default) and legacy TFUE (`BOT_TYPE_TFUE`) | `simbots` state/navigation agent + optional `KRBOT2` neural policy (`bot_nn.rs`) |
| Classes supported | All allowed classes except Rocketeer (`7`), Runner (`9`), Survivor (`14`), filtered by `flavor_class_allowed` | Default list of 8 classes: `[0, 1, 2, 4, 5, 9, 10, 12]` (`simbots.rs:1321`) |
| Modes supported | FFA, Team, Point, KOTH, CTF, KC, DOM, Defuse, LMS via `shared/src/bot_objective.c` | `BotModeInput` with `mode_id`, `time_remaining_ratio`, `team_scores`, `objective_active` |
| Shooting decision | NextBot: reaction gate, ADS readiness, yaw/pitch tolerance, 9-ray spread-box LOS gate (`bot_sense_clear_shot`), burst/recoil rest (`bot_sense_fire`). TFUE: previously blind after target pick (fixed in C11-05) | Requires `p_fire && ammo_after > 0.0 && player.reload_timer <= 0.0 && agent.target_has_los` (`simbots.rs:2308`, `2707`) |
| Velocity lead on hitscan | Yes: `0.06f * profile->lead` seconds in `bot_sense_lead` (`shared/src/bot_sense.c:481-489`) | No: explicitly zero velocity lead for hitscan (`simbots.rs:1705`, `3447`) |
| Infinite ammo | No for normal modes (uses normal `Player.ammo` and `bot_weapon_upkeep` reloads/swaps). Exception: Zombies `finite_ammo` skips bots (`shared/src/zombies.c:350`) | No (uses normal `player.ammos` and `active_ammo_ratio`) |
| Occluded enemy knowledge | NextBot perception uses FOV + peripheral cone + LOS + hearing + damage stimulus. Defect C11-03 allowed `bot_pick_roam` to read live enemy positions without LOS (fixed). `bs_hit_stimulus` seeds exact attacker position when hurt | Raycast occlusion check (`world.colliders`) sets `target_has_los`; no omniscient roam |
| Human vs bot scoring path | Same `Player` struct, input queue, physics, and kill path; excluded from account progression/rewards/turf wars/raid drops via `is_bot` | Same `PlayerSim` damage/ammo/kill/scoring path |
| Config surface | `bot_config`, `bot_difficulty`, `bot_add`, `bot_mimic`, `bot_stop` gated by `CHAT_PERM_HOST_DEV` (`shared/src/chat_commands.c:2872-2886`) | Server flags (`--no-lobby-bots`, etc.) |

## C11 bot source inventory

Core files in `/home/dev/src/KrunkNative` (authority only):
- `shared/src/bots.c` (2,242 lines): bot manager, spawn/remove, quota fill, NextBot and TFUE AI ticks, input queueing.
- `shared/src/bot_sense.c` (655 lines): threat memory, FOV/peripheral LOS scan, hearing, damage stimulus, target search, aim lead, fire control.
- `shared/src/bot_nav.c` (1,133 lines): walkable grid and A* pathfinding with jump/drop links.
- `shared/src/bot_path.c` (588 lines): route following, wall/ledge sweeps, stuck recovery, void-edge guard.
- `shared/src/bot_objective.c` (793 lines): mode objectives (flags, hills, zones, tags, bomb sites).
- `shared/src/bot_move.c` (584 lines): slide hopping, jump/crouch gating, ceiling checks.
- `shared/src/bot_chat.c` (674 lines): bot chat templates and filtering.
- `shared/src/bot_names.c` (112 lines): generated bot handles and names.
- `shared/src/bot_path_net.c` (77 lines): spectated bot route packet serialization.
- `server/src/bot_banter.c` (58 lines): optional `kn_brain` banter hook.

Server wiring in `/home/dev/src/KrunkNative/server/src/`:
- `main.c:161-181`, `main.c:843`: reads `bots`, `bot_quota`, `bot_quota_grace`, `bot_difficulty`, `bot_chat`.
- `server_core.c:72-89`: disables quota bots in ranked and unforced custom lobbies via `server_bot_slots`.
- `accounts.c:240`, `294-296`, `4642`: keeps bots out of human lobby counts; reports `meta.bots` separately; handles `bot-banter-reply`.
- `info_query.c:72`, `94`: reports `info.bots` separately from `players` and adds `autofill` tag.
- `net.c:2641-2651`, `2829-2847`, `2957`: hooks `alloc_uid`, `bot_banter`, and spectated bot path packets.
- `cli.c:312`, `431-432`, `498-526`: `kick @bots` / selector support and lobby status printing.
- `config.c:78-81`, `592-600`: defaults and parsing for `bots`, `bot_quota`, `bot_quota_grace`, `bot_difficulty`, `bot_chat`.
- `votekick.c:7`, `500-513`: blocks votekicking bots; routes DEV bot debug popup codes.
- `demo_rec.c:409`: skips bots when counting connection players.
- `sandbox.c:309`: frees bot players on sandbox teardown.

## Findings and severity table

| ID | Severity | File and line | Summary | PoC | Status |
| --- | --- | --- | --- | --- | --- |
| C11-01 | Critical | Edge `172.16.5.10` `kn-gameserver@1..47` | All 47 live lobbies execute C11 `server_bin` (SHA256 `62651fb6...`), not Rust `kr-server`. All Rust wave fixes are absent from live play. | Live SSH inspection above | Confirmed (architecture finding) |
| C11-02 | High | `shared/src/bot_sense.c:355-359` | `bs_scan` sets `t->uid = -1` before checking `if (sense->search_uid == t->uid)`, so `search_uid` is never cleared when a threat dies or expires. | `docs/defect_poc/poc_native_server_bots.py` | Fixed in `bot_sense.c` |
| C11-03 | High | `shared/src/bots.c:1363-1373` | `bot_pick_roam` iterates live `game->players` with a 45% chance and walks to unperceived/occluded enemies within `2 * target_distance` (10,000 units at `max`), bypassing `bot_sense.c`. | `docs/defect_poc/poc_native_server_bots.py` | Fixed in `bots.c` (restricted to aware `bot->sense.threats[]`) |
| C11-04 | High | `shared/src/bots.c:845`, `1211` | `bot_reset_ai` omits `hold_uid`, `hold_ms`, `hold_health`, `have_seen`, `crouch_hold`, `should_dodge`, `coward`, `coward_at`, `first_dodge`, `dodge`, `dodge_until`, `ads`, and `last_known`. `game_bots_on_init` omits `hold_*`, `ignore_*`, `bot_sense_reset`, and `objective`. | `docs/defect_poc/poc_native_server_bots.py` | Fixed in `bots.c` |
| C11-05 | Medium | `shared/src/bots.c:1961` | `bot_update_tfue` fires whenever `cfg->attack_target && target && dist < range * 0.5f` without re-checking LOS or aim alignment for up to 2,000 ms after acquiring a target. | `docs/defect_poc/poc_native_server_bots.py` | Fixed in `bots.c` |
| C11-06 | Medium | `shared/src/bots.c:585` | `bot_apply_config` copies `difficulty`, `accuracy`, and `target_distance` without clamping (unlike `bot_difficulty_assignments`). | `docs/defect_poc/poc_native_server_bots.py` | Fixed in `bots.c` |
| C11-07 | Low | `shared/src/zombies.c:350` | In Zombies mode with `finite_ammo`, bots bypass ammo decrement (`!player->is_bot`). | Source inspection | Open (likely intentional for Zombies; left untouched) |
| C11-08 | Low | `shared/src/bot_sense.c:552` | `bot_sense_aim` computes angular tracking speed from yaw delta only, ignoring pitch delta. | Source inspection | Open |
| C11-09 | Low | `shared/src/bots.c:199-201` | Global static `g_items` / `g_item_count` / `g_items_loaded` caches immutable `skins.json` catalog without `pthread_once` (no mutable gameplay state leaks across rooms). | Source inspection | Open (safe for single-lobby `server_bin`) |

## PoC verification

Before patching:
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_native_server_bots.py` exited `1` with `TOTAL FAILURES: 13`.

After patching:
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_native_server_bots.py` exited `0` (`PASS: all targeted C11 bot defects are fixed.`).
- Build and C11 bot unit tests:
  - `cmake --build /home/dev/src/KrunkNative/cmake-build-release --target bot_test bot_move_test bot_objective_test bot_stuck_test bot_chat_test server_bin -j 8`: exited `0` (36s).
  - `bot_test`: `Test OK`, `RC=0` (`skytemple_v2` fighting: 0 stuck, 0 forced replans, 0 unreachable; 10 bots Sandstorm: 0.120 ms per 30 Hz tick, 102 kills).
  - `bot_move_test`: `Test OK`, `RC=0` (0 falls, 0 head bumps).
  - `bot_objective_test`: `Test OK`, `RC=0` (8 runs: 222 shots/min, 1880 damage/min, 22.8 kills/min, 0 runs without a kill).
  - `bot_stuck_test`: `Test OK`, `RC=0` (34 maps, 0 spawns without a route; 18 runs of 6 bots x 60 s, 0 stuck).
  - `bot_chat_test`: `Test OK`, `RC=0`.

## Changes made (not deployed, not pushed)

- `/home/dev/src/KrunkNative/shared/src/bot_sense.c`: cleared `sense->search_uid` and `sense->search_active` before setting `t->uid = -1` in `bs_scan`.
- `/home/dev/src/KrunkNative/shared/src/bots.c`:
  - clamped `difficulty` (`[0.05, BOT_DIFFICULTY_MAX]`), `accuracy` (`[0, 100]`), and `target_distance` (`[0, NB_MAX_AWARENESS_DISTANCE]`) in `bot_apply_config`;
  - reset `hold_*`, `have_seen`, `crouch_hold`, `should_dodge`, `coward`, `coward_at`, `first_dodge`, `dodge`, `dodge_until`, `ads`, and `last_known` in `bot_reset_ai`;
  - reset `ignore_*`, `hold_*`, `bot_sense_reset`, and `objective` in `game_bots_on_init`;
  - restricted `bot_pick_roam` enemy-seeking to aware entries in `bot->sense.threats[]`;
  - required `bot_angle_delta(bot->yaw, yaw_t) <= NB_ATTACK_YAW_TOLERANCE` and `bot_line_of_sight(game, self, target)` before `bot_update_tfue` fires.
- `/home/dev/src/krunkbots/docs/defect_poc/poc_native_server_bots.py`: reproducible PoC script.
- No files under `/home/dev/src/KrunkRust` were modified. Nothing was deployed or restarted on edge.
