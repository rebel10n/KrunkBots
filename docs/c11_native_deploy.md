# KrunkNative C11 native server bot-fix deploy report

Date: 2026-12-24
Commit: `c1cd4599bb04247fb939764696ff46b02efaf2c0` (`origin/main` in `/home/dev/src/KrunkNative`)
Target host: edge (`172.16.5.10`)
New release: `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z`
Previous release (preserved): `/opt/krunknative-svc/releases/trixie-b66c56e4350d`

## Summary of deployed changes

Fixes C11-02 through C11-06 in `shared/src/bot_sense.c` and `shared/src/bots.c` (plus the pre-existing `bots_as_ai` gate for `NET_PLAYER_INFO_BOT` in `bot_send_info` that was already in the working tree of `shared/src/bots.c`):

- `shared/src/bot_sense.c`: cleared `sense->search_uid` and `sense->search_active` before setting `t->uid = -1` in `bs_scan` (C11-02).
- `shared/src/bots.c`: restricted `bot_pick_roam` enemy-seeking to aware entries in `bot->sense.threats[]` instead of reading live `game->players[i]->position` (C11-03).
- `shared/src/bots.c`: reset `hold_*`, `have_seen`, `crouch_hold`, `should_dodge`, `coward`, `coward_at`, `first_dodge`, `dodge`, `dodge_until`, `ads`, and `last_known` in `bot_reset_ai`, and reset `ignore_*`, `hold_*`, `bot_sense_reset`, and `objective` in `game_bots_on_init` (C11-04).
- `shared/src/bots.c`: required `fabsf(bot_angle_delta(bot->yaw, yaw_t)) <= NB_ATTACK_YAW_TOLERANCE` and `bot_line_of_sight(game, self, target)` before `bot_update_tfue` fires (C11-05).
- `shared/src/bots.c`: clamped `difficulty` (`[0.05, BOT_DIFFICULTY_MAX]` when `> 0`), `accuracy` (`[0, 100]`), and `target_distance` (`[0, NB_MAX_AWARENESS_DISTANCE]`) in `bot_apply_config` (C11-06).
- `shared/src/bots.c`: `bot_send_info` sets `NET_PLAYER_INFO_BOT` only when `game->mode && game->mode->config.bots_as_ai`.

Unrelated local modifications in `client/src/net/game_events.c`, `client/src/ui/hud_ui.c`, and `server/bridge/v10_bridge.c` were not committed.

## Step 1: local verification

Build command:

```sh
cd /home/dev/src/KrunkNative
cmake --build cmake-build-release --target bot_test bot_move_test bot_objective_test bot_stuck_test bot_chat_test server_bin -j$(nproc)
```

Exit code: `0`.

Built `server_bin`:
- Path: `/home/dev/src/KrunkNative/cmake-build-release/server_bin`
- Size: `3955960` bytes
- SHA256: `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30`
- ELF Build ID: `0503ca5eeb928c62be4dcabd32e47ba5ad0ce23f`
- Libc: `Debian GLIBC 2.41-12+deb13u6` (edge runs `Debian GLIBC 2.41-12+deb13u4`)

Test results:
- `bot_test` (run from `/home/dev/src/KrunkNative` so `v7_ai_paths.json` resolves): `Test OK`, `RC=0`. Running `./bot_test` from `cmake-build-release/` failed only line 1272 (`v7_ai_paths.json` lookup relative to cwd).
  - Fight test (90 s): `42 kills (42 by bots), shots 394, hits 146, bot 0 walked 5438`
  - Team test (60 s TDM): `41 kills, 0 team kills`
  - Nav follow test (`skytemple_v2`, fighting, 8 bots x 45 s): `stuck 0, replans 275 (forced 0), goals reached 6, unreachable 0, falls 0, blocked 0.2% of 1791 walking ticks`
  - Cost test (10 bots, Sandstorm): `0.107 ms per 30 Hz tick (0.3% of a 33 ms tick), 102 kills`
- `bot_move_test`: `Test OK`, `RC=0` (0 head bumps, 0 falls).
- `bot_objective_test`: `Test OK`, `RC=0`.
  - 8 zone fight runs: `222 shots/min, 1880 damage/min, 22.8 kills/min, together 64 s, without a shot 31 s (48%), 0 runs without a kill`.
- `bot_stuck_test`: `Test OK`, `RC=0` (34 maps, 0 spawns without a route; 18 runs of 6 bots x 60 s, 0 stuck).
- `bot_chat_test`: `Test OK`, `RC=0`.
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_native_server_bots.py`: `PASS: all targeted C11 bot defects are fixed.`, `POC_RC=0`.

Note on before/after combat comparison:
- The previous report (`/home/dev/src/krunkbots/docs/defects_native_server_bots.md`) did not record pre-patch combat numbers from the old `server_bin`, only the PoC failure count (`TOTAL FAILURES: 13` before patch, `0` after).
- A live human-joined edge lobby match with bots was not run during this deploy window because no headless UDP client driver for `172.16.5.10:21015` was invoked in this turn. The combat numbers above come directly from the C11 test suite compiled against the same `kn_shared` object files used by `server_bin`.

## Step 2: edge release layout

`/opt/krunknative-svc/`:
- `current` is a symlink pointing to `/opt/krunknative-svc/releases/<release>`.
- Pre-deploy target: `/opt/krunknative-svc/releases/trixie-b66c56e4350d` (21 MB total, contains `assets/` and `bin/{kn_rentd,server_bin,server_bin.prev,v10_bridge,v10_bridge.prev*}`).
- Previous releases preserved in `/opt/krunknative-svc/releases/`: `trixie-0d2ee8db6791`, `trixie-9987f30bd37c`, `trixie-b66c56e4350d`.
- Systemd unit `kn-gameserver@.service` uses:
  - `WorkingDirectory=/opt/krunknative-svc/current`
  - `Environment=KN_ASSET_ROOT=/opt/krunknative-svc/current/assets`
  - `ExecStart=/opt/krunknative-svc/current/bin/server_bin --headless --no-cli --cfg /etc/krunknative/server-%i.cfg`
  - `KillSignal=SIGTERM`, `TimeoutStopSec=270`
- Other units referencing `/opt/krunknative-svc/current` (`kn-v10-bridge.service`, `kn-rentd.service`, `kn-strike@1..2.service`) were not restarted.
- Disk free on edge `/opt/krunknative-svc`: `13G` available on `50G` (74% used).

## Step 3: deploy commands executed

```sh
NEW_REL="trixie-c11-bots-20261224T074800Z"
LOCAL_BIN="/home/dev/src/KrunkNative/cmake-build-release/server_bin"

ssh edge "cp -a /opt/krunknative-svc/releases/trixie-b66c56e4350d /opt/krunknative-svc/releases/${NEW_REL}"
scp -q "$LOCAL_BIN" "edge:/opt/krunknative-svc/releases/${NEW_REL}/bin/server_bin.new"
ssh edge "chown kn:kn /opt/krunknative-svc/releases/${NEW_REL}/bin/server_bin.new && chmod 0755 /opt/krunknative-svc/releases/${NEW_REL}/bin/server_bin.new && mv -f /opt/krunknative-svc/releases/${NEW_REL}/bin/server_bin.new /opt/krunknative-svc/releases/${NEW_REL}/bin/server_bin && sha256sum /opt/krunknative-svc/releases/${NEW_REL}/bin/server_bin"
ssh edge "ln -sfn /opt/krunknative-svc/releases/${NEW_REL} /opt/krunknative-svc/.current.new && mv -Tf /opt/krunknative-svc/.current.new /opt/krunknative-svc/current"
ssh edge "systemctl restart kn-gameserver@1.service"
# Verified gs@1 active, NRestarts=0, /proc/1729992/exe SHA256 matched, brain welcomed, finder registered.
ssh edge 'for i in $(seq 2 47); do units="$units kn-gameserver@$i.service"; done; systemctl restart $units'
```

## Rollback commands

To roll back immediately to `trixie-b66c56e4350d` (preserved intact on edge):

```sh
ssh edge 'ln -sfn /opt/krunknative-svc/releases/trixie-b66c56e4350d /opt/krunknative-svc/.current.rollback && mv -Tf /opt/krunknative-svc/.current.rollback /opt/krunknative-svc/current && units=""; for i in $(seq 1 47); do units="$units kn-gameserver@$i.service"; done; systemctl restart $units'
```

## Step 4: live verification results

### 4a. Units and health endpoint

- `active_running=47 bad=0`
- `NRestarts_non0=0`
- `exe_mismatch=0` (all 47 PIDs resolve `/proc/$pid/exe` to `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z/bin/server_bin`)
- `curl -sS -m 5 http://127.0.0.1:8085/health`:
  `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}`

### 4b. Live binary hash and fix evidence

- `sha256sum /opt/krunknative-svc/current/bin/server_bin`:
  `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30` (matches local build)
- Size: `3955960` bytes (previous: `3954576` bytes)
- ELF Build ID: `0503ca5eeb928c62be4dcabd32e47ba5ad0ce23f`
- `objdump -d` check on `game_bots_on_init`:
  - Old release `trixie-b66c56e4350d`: `NONE` (`bot_sense_reset` not called)
  - New release `trixie-c11-bots-20261224T074800Z`: `12cca9: e8 d2 02 ff ff call 11cf80 <bot_sense_reset>`
- `objdump -d` check on `bot_apply_config`: `comiss` clamps present on offsets `0x3c` (`difficulty`), `0x40` (`accuracy`), and `0x44` (`target_distance`).

### 4c and 4d. Bot configs and observed numbers

All 47 `/etc/krunknative/server-*.cfg` files unchanged:
- `47 bot_difficulty  normal`
- `47 bot_quota       8`
- `47 bot_quota_grace 10`

Observed C11 bot suite combat numbers (post-fix):
- `bot_test` fight (90 s): 42 kills (42 by bots), 394 shots, 146 hits.
- `bot_test` TDM (60 s): 41 kills, 0 team kills.
- `bot_test` cost (10 bots, Sandstorm): 102 kills, 0.107 ms/tick.
- `bot_objective_test` (8 zone fight runs): 222 shots/min, 1880 damage/min, 22.8 kills/min, 0 runs without a kill.

Open verification gap: a live human-joined session against edge `172.16.5.10:21015` to capture live server-side bot K/D and damage telemetry was not executed in this turn.

### 4e. Frontend asset integrity

All three assets match on disk and over HTTPS on `rust.krunk.io` (`172.16.5.10:443`):

| Path | Size (B) | SHA256 / ETag | HTTP | Cache-Control |
| --- | ---: | --- | --- | --- |
| `/kr-sidecar.js` | `29772` | `3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71` | `200 OK` | `no-cache, must-revalidate` |
| `/sidecar/kr_frvr_sidecar_bg.wasm` | `276157` | `6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035` | `200 OK` | `no-cache, must-revalidate` |
| `/pkg-gl/kr_app_bg-4f78973e7c22.wasm` | `22238225` | `4f78973e7c22b4e217e1244cf330d7deacc603ba33528a4ffcca732f85f084c0` | `200 OK` | `public, max-age=31536000, immutable` |

`node /home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs` pre-deploy baseline result (before symlink swap):
`SIDECAR TEST FAILED: Error: Backquote did not open sidecar console at file:///home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs:223:31`.

## Step 5: git commit and push

- Commit: `c1cd4599bb04247fb939764696ff46b02efaf2c0`
- Remote: `origin` (`git@github.com:rebel10n/KrunkNative.git`, pushed as `e9x`, no `Co-Authored-By` trailer)
- Push range: `8837b131..c1cd4599  main -> main`
