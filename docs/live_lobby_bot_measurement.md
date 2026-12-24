# KrunkNative live lobby bot measurement report

Date: 2026-12-24
Target host: edge (`172.16.5.10`), units `kn-gameserver@1..47.service` (ports `21015..21061`)
Live release measured: `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z/bin/server_bin`
- Size: `3955960` bytes
- SHA256: `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30`
- ELF Build ID: `0503ca5eeb928c62be4dcabd32e47ba5ad0ce23f`
- Previous release preserved: `/opt/krunknative-svc/releases/trixie-b66c56e4350d`
- Bot config across all 47 lobbies: `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal`
- Bridge health: `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}`

## Method and protocol paths

Two protocol paths were inspected:
1. WebSocket MsgPack path: `/home/dev/.gemini/antigravity/brain/37503f8f-78f8-4ea3-926d-a601a7814c78/scratch/live_ws_accept.mjs` connects to `ws://127.0.0.1:18084/ws?gameId=SSS%3Afyz64-m0` with a 2-byte `ah` trailer per C2S frame (used for `kr-server` / v10 bridge testing).
2. Direct native TCP game protocol path: `/var/tmp/krunk-data/live_lobby_measure.py` connects directly to `172.16.5.10:<port>` over SSH from edge (the servers bind to `172.16.5.10`, not `127.0.0.1`), sends `HELLO` v1 (`[1, 0, 0]`), `JOIN` as guest `probe_audit`, and `ENT` (`class_index=0`, `spectate=0`), and decodes packed `shared.h` frames byte-for-byte:
   - `SPAWN` (4), `STATE` V1 57B (6), `KILL` 35B (10), `HEALTH` 17B (12), `LEADERBOARD` (14), `TIMER` (15), `END` (16), `LEAVE` (20), `SHOT` 34B (21), `PROJECTILE` (22), `PROJECTILE_END` (23), `PLAYER_INFO` 21B (34), `ERROR` (30).
   - Bot actor identification: `PLAYER_INFO.account_id >= GAME_BOT_ACCOUNT_BASE` (`2000000`, `shared/include/bots.h:32`). In all 6 live sessions, `any_bot_flag_set` (`NET_PLAYER_INFO_BOT`, `0x10`) was `false` as required for non-`bots_as_ai` modes.
   - Pre-join and post-grace `KNINFO` UDP queries (`\xff\xff\xff\xffKNINFO\x00probe`) confirmed `players` and `bots` across all 47 lobbies.

In the first 3 multi-map runs without `NET_PACKET_INPUT`, the server's `kickIdleSocket` (`server/src/net.c:2661`) kicked the idle probe at `65.0 s` (`"Kicked for inactivity"`). Sending a keepalive `NET_PACKET_INPUT` (type 5, 24 bytes, `move_dir=-1`, slow yaw turn every `0.5 s`) kept the probe connected for the full `90.01 s` in the follow-up runs on `gs@2` and `gs@3`.

## Live lobby session results

Total live play measured: **505.1 seconds** across **5 maps** and **4 modes** (plus 15.07 s initial smoke test):

| Unit / Port | Map / Mode | Duration (s) | Bots | Kills (on bots / on probe) | K/D vs all | Shots (rays) | Hit events | Hit rate | Damage | Headshots | Wallbangs | Team kills | Fall/world kills | Stuck events | Clump 3+/20u | Avg nearest bot (u) | End events |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gs@1` 21015 (smoke) | Burg / Kill Confirmed | 15.07 | 7 | 2 (2 / 0) | 1.000 | 26 (26) | 7 | 26.9% | 150.0 | 0 | 0 | 0 | 0 | 0 | 0/10 | 83.2 | 0 |
| `gs@1` 21015 | Burg / Kill Confirmed | 65.02 | 7+1* | 17 (17 / 0) | 1.000 | 292 (292) | 157 | 53.8% | 2399.0 | 6 | 0 | 0 | 0 | 0 | 5/58 | 63.1 | 0 |
| `gs@6` 21020 | Shipment / Domination | 65.00 | 7 | 14 (14 / 0) | 1.000 | 168 (245) | 68 | 40.5% | 1502.0 | 7 | 0 | 0 | 0 | 0 | 0/58 | 100.2 | 0 |
| `gs@2` 21016 (run 1) | Littletown / CTF | 65.00 | 7 | 16 (16 / 0) | 1.000 | 97 (97) | 55 | 56.7% | 1399.0 | 6 | 0 | 0 | 0 | 4 | 2/57 | 106.7 | 0 |
| `gs@4` 21018 | Subzero / FFA | 90.01 | 7 | 33 (32 / 1) | 1.031 | 368 (368) | 141 | 38.3% | 3607.0 | 9 | 0 | 0 | 0 | 1 | 0/81 | 116.3 | 0 |
| `gs@2` 21016 (run 2) | Littletown / CTF | 90.01 | 7 | 10 (10 / 0) | 1.000 | 204 (212) | 53 | 26.0% | 1151.0 | 1 | 0 | 0 | 0 | 0 | 0/77 | 93.5 | 1 |
| `gs@3` 21017 | Sandstorm / Domination | 90.01 | 7 | 9 (9 / 0) | 1.000 | 284 (356) | 79 | 27.8% | 1308.0 | 2 | 0 | 0 | 0 | 0 | 0/78 | 94.0 | 1 |

`*` On `gs@1` run 2, 1 bot (`Cancatervate`) remained from the smoke test's 10 s `bot_quota_grace` window and left immediately (`walked=0.0`), leaving 7 active bots. All 7 bots had unique names and `account_id >= 2000000` in every session.

Normalized 90-second rates vs local `bot_test` (`90 s: 42 kills, 394 shots, 146 hits, 37.1% hit rate`):

| Source | Kills / 90 s | Ratio vs `bot_test` | Shots / 90 s | Ratio vs `bot_test` | Hits / 90 s | Ratio vs `bot_test` | Hit rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local `bot_test` (90 s fight) | 42.00 | 1.00x | 394.00 | 1.00x | 146.00 | 1.00x | 37.1% |
| Live `Subzero / FFA` (`gs@4`, 90.01 s) | 33.00 | 0.79x | 367.97 | 0.93x | 140.99 | 0.97x | 38.3% |
| Live `Burg / KC` (`gs@1`, 65.02 s) | 23.53 | 0.56x | 404.18 | 1.03x | 217.32 | 1.49x | 53.8% |
| Live `Littletown / CTF` run 1 (`gs@2`, 65.00 s) | 22.15 | 0.53x | 134.30 | 0.34x | 76.15 | 0.52x | 56.7% |
| Live `Shipment / Dom` (`gs@6`, 65.00 s) | 19.39 | 0.46x | 232.62 | 0.59x | 94.16 | 0.64x | 40.5% |
| Live `Littletown / CTF` run 2 (`gs@2`, 90.01 s, incl. round end) | 10.00 | 0.24x | 203.98 | 0.52x | 53.00 | 0.36x | 26.0% |
| Live `Sandstorm / Dom` (`gs@3`, 90.01 s, incl. round end) | 9.00 | 0.21x | 283.97 | 0.72x | 78.99 | 0.54x | 27.8% |

Individual bot K/D spread on live `Subzero / FFA` (`gs@4`, 90.01 s):
- `doblons`: 13 kills / 4 deaths (`K/D 3.25`, score 1325)
- `Melomania`: 5 / 3 (`K/D 1.67`, score 500)
- `asfsafa`: 5 / 5 (`K/D 1.00`, score 385)
- `Cockatoo`: 4 / 5 (`K/D 0.80`, score 525)
- `xconnox22`: 3 / 6 (`K/D 0.50`, score 350)
- `Ampersand`: 2 / 4 (`K/D 0.50`, score 200)
- `EncroacEnow`: 1 / 5 (`K/D 0.20`, score 75)

Round-end and map-change checks:
- Both `gs@2` (Littletown CTF) and `gs@3` (Sandstorm Dom) emitted `END` (16), a second `INIT` (2), and reset timers to `223 s` / `224 s` with zero hangs, zero errors, and bots resuming play immediately.
- Post-disconnect `KNINFO` checks confirmed `players=0 bots=0` on `gs@1`, `gs@2`, `gs@4`, and `gs@6` after the `10 s` grace window.

## C11-03 wallhack regression check

Across all 6 live sessions (**505.1 s total**):
- **`wallbangs`: `0`** out of **101 total live kills**.
- Silent probe (`probe_audit`, 0 shots fired, no movement) took **0 hits and 0 damage** in 5 of 6 sessions, including `Shipment / Dom` (`gs@6`) and `Sandstorm / Dom` (`gs@3`) where the probe spawned on a capture zone and earned `200` score without bots hunting it down.
- In the 1 session where a bot found the probe (`Subzero / FFA`, `gs@4`):
  - First hit arrived at **`28.94 s`** at **`38.5 u`** distance (close-range sightline).
  - Subsequent hits arrived at `40.7, 43.9, 47.0, 48.3, 48.3 u` (kill at `29.607 s`, `TTK = 0.667 s`, `6` hits, `100.0` damage).
- No evidence of omniscient wallhack roaming or shooting through walls.

## Edge unit health and journal audit

- `KNINFO` sweep across all 47 ports (`21015..21061`): `total=47 errs=0`.
- `systemctl show 'kn-gameserver@*'`: `units=47 bad=0 total_restarts=0 total_mem_mb=549 max_mem_mb=26`.
- Journald for exercised units (`gs@1, gs@2, gs@4, gs@6`): zero panics, zero segfaults, zero assertions. Only normal connect, guest join, idle kick (on non-input runs), disconnect, and map load lines.
- Non-fatal side observation logged as `LIVE-06` below: repeated `[brain]` WebSocket reconnects.

## Defects found

| ID | Severity | Location | Observation | Status |
| --- | --- | --- | --- | --- |
| `LIVE-01` | Medium | `Littletown / CTF` (`gs@2:21016`), map/nav | Bot `Diphthong` (`uid 3`) logged 4 stuck events (~20.3 s total): `5.1 s` at `[-192.5, 0.0, 27.1]`, then `5.1 + 5.0 + 5.1 = 15.2 s` at `[-192.7..-187.9, 0.0, 37.0..38.9]`. Did not recur in the 90.01 s round-2 re-run. | Open (map corner/nav) |
| `LIVE-02` | Low | `Subzero / FFA` (`gs@4:21018`), map/nav | Bot `asfsafa` (`uid 3`) stayed within `10 u` for `5.1 s` at `[95.8, 0.0, -267.6]`. | Open (brief stall) |
| `LIVE-03` | Low | `Burg / KC` (`gs@1:21015`), bot spacing | `3+` bots within `20 u` in `5/58` (`8.6%`) samples (mean nearest-bot distance `63.1 u`). `Littletown / CTF` run 1 had `2/57` (`3.5%`, `106.7 u`). Other runs had `0%`. | Open (minor clumping on Burg) |
| `LIVE-04` | Low | `KNINFO` / live build metadata | `KNINFO` reports `"version": "8837b131ac2f"`, `"build_time": "2026-12-24T07:43:08Z"` (built before commit `c1cd4599`), and `"online_mode": false` despite `online_mode 1` in `/etc/krunknative/server-1.cfg`. | Open |
| `LIVE-05` | Low | Shared working tree `shared/src/bots.c` (uncommitted edits from another seat) | Running `bot_test` in the current dirty working tree (356 uncommitted lines in `bots.c`, 56 in `bot_sense.c`) failed 1 check: `shared/tests/bot_test.c:1220: kanji: 4 stuck recoveries` (limit `<= 2`). All combat checks passed. | Open (other seat's uncommitted `bots.c`) |
| `LIVE-06` | Low | `kn-gameserver@1` journal / coordinator link | Repeated `[brain] disconnected (code=1001, reason=going away)` followed by immediate reconnect and welcome every ~30-150 s. Game lobbies remained healthy (`NRestarts=0`). | Open (ops/coordinator) |
| `C11-08` | Medium | `/home/dev/src/KrunkNative/shared/src/bot_sense.c:624` | `bot_sense_aim` computed `angular` tracking speed from yaw delta only (`fabsf(bs_angle_delta(sense->aim_yaw, yaw))`), ignoring pitch delta even though `sense->aim_pitch` was stored two lines below. | Fixed locally + PoC |
| `MEM-09` | Medium | `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:1066` | `get_or_build_navgraph` uses an unbounded static `OnceLock<RwLock<Vec<NavCacheEntry>>>` cache with no eviction. Not active in the 47 C11 lobbies. | Open (not edited; needs board coordination) |

## Fix made: C11-08

- File: `/home/dev/src/KrunkNative/shared/src/bot_sense.c:622-625`
- Change: replaced `fabsf(bs_angle_delta(sense->aim_yaw, yaw))` with `hypotf(bs_angle_delta(sense->aim_yaw, yaw), pitch - sense->aim_pitch)` so vertical movement (jumping, high ground) contributes to tracking difficulty.
- PoC: `/home/dev/src/krunkbots/docs/defect_poc/poc_c11_08_angular_pitch.py`
  - Before patch: `FAIL: C11-08 present`, `POC_BEFORE_RC=1`
  - After patch: `PASS: C11-08 fixed`, `POC_C11_08_RC=0`
- Regression PoC: `/home/dev/src/krunkbots/docs/defect_poc/poc_native_server_bots.py` -> `PASS`, `POC_NATIVE_RC=0`
- Build: `cmake --build /home/dev/src/KrunkNative/cmake-build-release --target bot_test bot_move_test bot_objective_test bot_stuck_test bot_chat_test server_bin -j 8` -> exit `0`.
- C11 bot test suite results:
  - `bot_move_test`: `Test OK`, `RC=0`
  - `bot_objective_test`: `Test OK`, `RC=0` (`8 runs: 214 shots/min, 1767 damage/min, 23.4 kills/min, 0 runs without a kill`)
  - `bot_stuck_test`: `Test OK`, `RC=0` (`34 maps, 0 spawns without a route; 18 runs of 6 bots x 60 s, 0 stuck`)
  - `bot_chat_test`: `Test OK`, `RC=0`
  - `bot_test`: `RC=1`: all combat checks passed (`90 s: 42 kills, shots 394, hits 146`; `60 s TDM: 43 kills, 0 team kills`; `10 bots Sandstorm: 0.119 ms/tick, 104 kills`; `line of fire: 94 shots, 0 through wall`), 1 non-combat check failed (`bot_test.c:1220: kanji: 4 stuck recoveries`, limit `<= 2`, in the dirty working tree).

## MEM-09 recommended fix (not applied)

`/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:1066` is outside the live 47-lobby C11 path and was left untouched per coordination rules. Recommended fix when the Rust seat owns `simbots.rs`:
- Cap `CACHE` at `const MAX_NAV_CACHE_ENTRIES: usize = 32;`.
- On read hit, promote the entry (or switch `RwLock` read path to track access order on write).
- On insert, if `guard.len() >= MAX_NAV_CACHE_ENTRIES`, remove index `0` before pushing.

## Deploy handoff note

No deploy, restart, commit, or push was performed by this seat.
Before shipping `C11-08` to edge `172.16.5.10`:
1. Resolve or isolate the other seat's uncommitted edits in `shared/src/bots.c` and `shared/src/bot_sense.c` so `bot_test` (`kanji` nav follow) returns `Test OK` with `RC=0`.
2. Cherry-pick / commit the 1-line `hypotf` fix at `shared/src/bot_sense.c:624` and rebuild `server_bin` in `/home/dev/src/KrunkNative/cmake-build-release`.
3. Deploy via the atomic symlink release flow documented in `/home/dev/src/krunkbots/docs/c11_native_deploy.md` (stage new `/opt/krunknative-svc/releases/<new_rel>`, swap `/opt/krunknative-svc/current`, restart `kn-gameserver@1` and verify, then `2..47`).
4. Preserve `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z` for rollback.
