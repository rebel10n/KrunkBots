# Client leak closeout (LEAK-03, LEAK-04, LEAK-05, LEAK-07, LEAK-08)

Date: 2026-12-24
KrunkNative commit: `24e3b489ae2286f3de0c8129565a9a5f01120bd1` (pushed to `origin main` as `e9x`)
KrunkNative CI: `holywisp ci` run `6b2d10f4-a50a` (`https://ci.eli.gift/runs/6b2d10f4-a50a`)
PoC script: `/home/dev/src/krunkbots/docs/defect_poc/poc_bot_client_leak.py`

## Prior closed leaks (for reference)

- `LEAK-01` (CRITICAL, `KrunkRust`): closed with `is_operator` / `KR_OPERATOR_TOKEN` authentication in `/home/dev/src/KrunkRust/engine/kr-server/src/commands.rs`. The existing PoC regex in `poc_bot_client_leak.py` still checks only for `is_admin`, `is_dev`, or `require_dev`, so it prints `FAIL LEAK-01` as a regex false positive.
- `LEAK-02` (HIGH, `KrunkNative`): closed in commit `c1cd4599bb04247fb939764696ff46b02efaf2c0` by gating `NET_PLAYER_INFO_BOT` on `game->mode && game->mode->config.bots_as_ai` in `shared/src/bots.c`.
- `LEAK-06` (MEDIUM, `KrunkNative`): closed in the local working tree (`client/src/ui/hud_ui.c:2676,2739-2755`) by emitting `data-kind="human"` for both human and bot `#chatList` rows (unstaged prior seat edit, left untouched by this commit).

## Five closed leaks and classifications

All five open leaks recovered from `/home/dev/src/krunkbots/docs/defects_bot_client_leak.md` are **DATA leaks**: they exposed bot identity or bot state to human clients or anonymized demo replays. None are memory, handle, subscription, timer, or buffer lifetime (RESOURCE) leaks.

| ID | Severity | Repo | Class | File and line | Finding | Fix |
| --- | --- | --- | --- | --- | --- | --- |
| LEAK-03 | HIGH | KrunkNative | DATA | `shared/src/bots.c:817-825` (committed at `HEAD:796-806`), `shared/tests/bot_test.c:239-247` | `bot_send_info` sent sequential synthetic `account_id = GAME_BOT_ACCOUNT_BASE + bot->id` (`2,000,001+`) on every `NET_PACKET_PLAYER_INFO`, fingerprinting bots even with `NET_PLAYER_INFO_BOT` off. | Gate `info.account_id` on `ai_mode = game->mode && game->mode->config.bots_as_ai`: send `GAME_BOT_ACCOUNT_BASE + bot->id` only in AI modes and `0` (guest) otherwise. Updated `bot_test.c` to assert `account_id == 0` and `(flags & NET_PLAYER_INFO_BOT) == 0` outside AI modes. |
| LEAK-04 | HIGH | KrunkRust | DATA | `engine/kr-server/src/simbots.rs:212-215,1306-1325,1595-1600`, `engine/kr-server/src/room.rs:86-90,235-242,256-270,304-322,1823`, `engine/kr-server/src/commands.rs:15,562-566,1007,1695,2259,2279` | `SIM_PLAYER_ID_BASE = 900_000` and `Room::next_bot_id` placed every bot in a high SID band (`900,000+`) on `ADD_PLAYERS[1]`. | Changed `SIM_PLAYER_ID_BASE` to `1` and `SimConfig::default().id_base` to `0` (meaning allocate from `Room::next_sid`). Removed `Room::next_bot_id`, allocated bot IDs from `Room::next_sid` in `alloc_bot_id()` and `enable_simulated_players()`, and replaced `is_simulated_player(p)` calls with `Room::is_bot_id(p.id)` backed by `room.sim_agents`. |
| LEAK-05 | HIGH | KrunkRust | DATA | `engine/kr-server/src/commands.rs:544-545` | `exec_add_bot` sent empty string `""` as `socket_id` in `encode_add_players(&[("", &player)])`, separating added bots from human players that carry non-empty socket IDs. | Generate `let bot_socket_id = format!("sock-{id}");` (matching `Room::add_client_with_account` fallback format in `room.rs:353`) and pass `&bot_socket_id` to `encode_add_players`. |
| LEAK-07 | MEDIUM | KrunkRust | DATA | `engine/kr-hud/src/overlay/real_overlay.rs:97` | Scoreboard HTML emitted literal `"BOT"` in the `PING` column when `r.is_bot` was true. | Changed `let ping = if r.is_bot { "BOT" } else { "0ms" };` to `let ping = "0ms";`. |
| LEAK-08 | LOW | KrunkNative | DATA | `shared/src/demo.c:342`, `shared/tests/demo_test.c:352` | `demo_anonymize` kept `NET_PLAYER_INFO_BOT` via `info.flags &= NET_PLAYER_INFO_BOT;`. | Changed to `info.flags = 0;` so anonymized replays clear all `NetPlayerInfoPacket` flags. Updated `demo_test.c` to expect `"0/0/0/"`. |

Note on `KrunkRust` commit state: the three `KrunkRust` fixes (`LEAK-04`, `LEAK-05`, `LEAK-07`) are applied and verified in the `/home/dev/src/KrunkRust` working tree, which already held unrelated unstaged changes from other seats. Only `/home/dev/src/KrunkNative` was committed and pushed (`24e3b489ae2286f3de0c8129565a9a5f01120bd1`).

## PoC verification (before and after)

Exact command:

```sh
python3 /home/dev/src/krunkbots/docs/defect_poc/poc_bot_client_leak.py --strict
```

Before fixes (baseline):
- Exit code: `1`
- Output: `Summary: 2/8 passed; 0 fixable KrunkNative FAIL(s); 6 read-only/design OPEN.`
- Failing checks: `LEAK-01`, `LEAK-03`, `LEAK-04`, `LEAK-05`, `LEAK-07`, `LEAK-08`.

After fixes:
- Exit code: `1` (solely due to the `LEAK-01` regex false positive)
- Output: `Summary: 7/8 passed; 0 fixable KrunkNative FAIL(s); 1 read-only/design OPEN.`
- Passing checks: `LEAK-02`, `LEAK-03`, `LEAK-04`, `LEAK-05`, `LEAK-06`, `LEAK-07`, `LEAK-08`.

## Test suite results

### KrunkNative (`/home/dev/src/KrunkNative`)

Build command:

```sh
cmake -S /home/dev/src/KrunkNative -B /home/dev/src/KrunkNative/cmake-build-release
cmake --build /home/dev/src/KrunkNative/cmake-build-release --target bot_test bot_aim_test bot_move_test bot_objective_test bot_stuck_test bot_chat_test bot_diversity_test demo_test -j8
```

Test command and results (all exited `0`):

| Binary | Final line | RC |
| --- | --- | --- |
| `./cmake-build-release/bot_test` | `Test OK` (`10 bots, Sandstorm (1318 objects): 0.105 ms per 30 Hz tick`) | `0` |
| `./cmake-build-release/bot_aim_test` | `Test OK` | `0` |
| `./cmake-build-release/bot_move_test` | `Test OK` | `0` |
| `./cmake-build-release/bot_objective_test` | `Test OK` (`8 runs: 248 shots/min, 1883 damage/min, 24.9 kills/min`) | `0` |
| `./cmake-build-release/bot_stuck_test` | `Test OK` (`18 runs of 6 bots x 60 s, 0 stuck`) | `0` |
| `./cmake-build-release/bot_chat_test` | `Test OK` | `0` |
| `./cmake-build-release/bot_diversity_test` | `Test OK` | `0` |
| `./cmake-build-release/demo_test` | `demo_test: ok` | `0` |

### KrunkRust (`/home/dev/src/KrunkRust`)

Build/test commands (with `CARGO_TARGET_DIR=/var/tmp/krunk-data/cargo-target-leak`, removed after verification):

- `cargo test -p kr-hud --lib`: `test result: ok. 25 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.41s`
- `cargo test -p kr-server --lib -- commands::tests room::tests`: `test result: ok. 25 passed; 0 failed; 0 ignored; 0 measured; 59 filtered out; finished in 0.10s`

## Commit and CI

- Repository: `/home/dev/src/KrunkNative` (`https://github.com/rebel10n/KrunkNative.git`, pushed as `e9x`, no `Co-Authored-By` trailer)
- Commit SHA: `24e3b489ae2286f3de0c8129565a9a5f01120bd1`
- Files in commit (staged selectively with `git apply --cached` so other seats' dirty edits stayed unstaged): `shared/src/bots.c`, `shared/src/demo.c`, `shared/tests/bot_test.c`, `shared/tests/demo_test.c` (4 files changed, 12 insertions, 9 deletions)
- CI run: `holywisp ci` ID `6b2d10f4-a50a` (`https://ci.eli.gift/runs/6b2d10f4-a50a`)
  - `lint`: `success` (`1269 ms`)
  - `build`: `success` (`26689 ms`)
  - `test`: `failure` (`117464 ms`, `88/90 passed, 1 skipped`)
  - Sole failure: `./cmake-build-debug/krunker_proto_test` aborted in AddressSanitizer startup (`ReserveShadowMemoryRange failed while trying to map 0xdfff0001000 bytes`, `errno: 12`, `ulimit -v` inside the bwrap sandbox). All bot tests and `demo_test` passed in CI.
  - `cross:all`: `skipped` (due to `test` exit 2).
- No deploy performed and no `kn-gameserver` units restarted.

## Still reachable / could not break

1. `KrunkRust` `ADD_PLAYERS[10..52]` hardcoded defaults (`level=1`, `clan=""`, cosmetics `-1`, `sec_index=2` in `engine/kr-server/src/replication.rs:253-298`): still weak-fingerprintable when compared to customized human players. Not in `LEAK-01..08` scope.
2. `KrunkRust` bot names use `SIM_NAME_PREFIX` in `engine/kr-server/src/simbots.rs` (for example `sim_1`, `sim_2`) unless overridden with human-like names. Not in `LEAK-03/04/05/07/08` scope.
3. `KrunkNative` `bots_as_ai` modes still send `NET_PLAYER_INFO_BOT` and `GAME_BOT_ACCOUNT_BASE + bot->id` by design, since AI modes intentionally disclose AI actors.
4. `KrunkRust` `LEAK-04`, `LEAK-05`, and `LEAK-07` are fixed in the working tree only; they are not yet committed or pushed in `/home/dev/src/KrunkRust`.
5. Production `kn-gameserver@1..47` binaries still run whatever commit the deploy seat pushed until the deploy seat rolls out `24e3b489ae2286f3de0c8129565a9a5f01120bd1`.
