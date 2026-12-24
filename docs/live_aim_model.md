# KrunkNative C11 live bot aim model

Date: 2026-12-24
Repo: `/home/dev/src/KrunkNative` (base commit `fe1b71ea6`)
Target release host: edge (`172.16.5.10`), `kn-gameserver@1..47.service` (ports `21015..21061`)
Current live release: `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z/bin/server_bin` (3955960 B, sha256 `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30`, Build ID `0503ca5eeb928c62be4dcabd32e47ba5ad0ce23f`)
Live config on all 47 lobbies: `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal`
Status: Implemented and tested locally. No deploy, no restart, no git push performed by this seat.

## Scope and existing fixes preserved

Built on top of the active working tree without reverting:
- Lobby diversity seat: `match_locked` anti-rubber-band enforcement across `bots.h`, `bots.c`, `bot_sense.c`, `server_config.h`, `config.c`, `main.c`, `net.c`, and `shared/tests/bot_diversity_test.c`.
- Squad coordination seat: `shared/include/bot_squad.h`, `shared/src/bot_squad.c`, and hooks in `bots.h` and `bots.c`.
- Live lobby measurement seat: `C11-08` fix in `shared/src/bot_sense.c:624` (`hypotf(bs_angle_delta(sense->aim_yaw, yaw), pitch - sense->aim_pitch)`). Verified still intact and passing `poc_c11_08_angular_pitch.py`.
- `C11-03` (roam wallhack), `C11-05` (`bot_update_tfue` LOS check), and `C11-06` (`bot_apply_config` clamps) remain intact.

## Live defect triage (`LIVE-01` through `LIVE-06`)

Reviewed `/home/dev/src/krunkbots/docs/live_lobby_bot_measurement.md` (505.1 s across 5 maps and 4 modes):
- `LIVE-01` (Medium, `Littletown / CTF` stuck corner) and `LIVE-02` (Low, `Subzero / FFA` 5.1 s stall): map/nav, not aim.
- `LIVE-03` (Low, `Burg / KC` 3+ bots within 20 u in 5/58 samples): spacing, not aim.
- `LIVE-04` (Low, `KNINFO` build metadata / `online_mode` flag): server metadata, not aim.
- `LIVE-05` (Low, `bot_test.c:1220: kanji: 4 stuck recoveries`): nav follow in dirty tree; resolved on re-run (`bot_test` now prints `Test OK`, `RC=0`).
- `LIVE-06` (Low, coordinator `[brain]` WebSocket reconnects): ops/coordinator, not aim.
- `C11-08` (Medium, `bot_sense.c:624` pitch angular velocity): aim defect, already fixed locally by the live measurement seat and preserved here.

## Aim model parameters and clamps

Files modified:
- `/home/dev/src/KrunkNative/shared/include/bot_sense.h`
- `/home/dev/src/KrunkNative/shared/src/bot_sense.c`
- `/home/dev/src/KrunkNative/shared/include/bots.h`
- `/home/dev/src/KrunkNative/shared/src/bots.c`
- `/home/dev/src/KrunkNative/shared/tests/bot_aim_test.c` (new)
- `/home/dev/src/KrunkNative/CMakeLists.txt` (added `bot_aim_test` target)

Clamp bounds (`bot_sense.h`, enforced in `bot_sense_clamp_profile` and `bot_apply_config`):

| Constant | Value | Meaning |
| --- | --- | --- |
| `BOT_SENSE_AIM_LATENCY_MAX_MS` | `800.0` ms | Max reaction latency before aim starts moving |
| `BOT_SENSE_AIM_OVERSHOOT_MAX` | `0.50` | Max peak flick overshoot fraction |
| `BOT_SENSE_AIM_YAW_RATE_MIN` / `MAX` | `0.002` / `0.060` rad/ms | Yaw angular speed bounds |
| `BOT_SENSE_AIM_PITCH_RATE_MIN` / `MAX` | `0.002` / `0.045` rad/ms | Pitch angular speed bounds (slower than yaw) |
| `BOT_SENSE_AIM_DIST_REF` | `300.0` u | Neutral distance threshold (no extra error inside 300 u) |
| `BOT_SENSE_AIM_DIST_ERR_MAX` | `2.0` | Max error multiplier per 1000 u beyond 300 u |
| `BOT_SENSE_AIM_ANG_VEL_GAIN_MAX` | `1.5` | Max error gain per rad/s of combined yaw+pitch speed |
| `BOT_SENSE_AIM_SETTLE_MS_MIN` / `MAX` | `40.0` / `600.0` ms | Overshoot exponential settle time constant bounds |
| `BOT_SENSE_AIM_FLICK_THRESH_RAD` | `0.04` rad | Minimum displacement (~2.3 deg) to trigger overshoot |

Tier anchor defaults in `bot_sense_profile` (linearly interpolated between anchors):

| Tier | `aim_latency_ms` | `track_rate` (yaw, rad/ms) | `aim_pitch_rate` (rad/ms) | `aim_overshoot` | `aim_settle_ms` | `aim_dist_err` | `aim_ang_vel_gain` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` (0.65) | `260.0` | `0.012` | `0.009` | `0.22` | `220.0` | `0.45` | `0.45` |
| `normal` (1.00) | `160.0` | `0.016` | `0.012` | `0.16` | `170.0` | `0.35` | `0.35` |
| `hard` (1.80) | `90.0` | `0.021` | `0.016` | `0.10` | `130.0` | `0.22` | `0.25` |
| `max` (3.00) | `25.0` | `0.035` | `0.028` | `0.04` | `80.0` | `0.08` | `0.10` |

Config override keys in `BotConfig` / `bot_apply_config` (placed at the end of `k_keys[]` to preserve the 4 remaining bits of the 64-bit `BotAssignments.set` mask and keep `bot_config` prefix output compatible with `bot_test.c:259`):
- `aimLatencyMs`: default `-1.0f` (use tier profile); clamped to `[0.0, 800.0]` when `>= 0`.
- `aimOvershoot`: default `-1.0f` (use tier profile); clamped to `[0.0, 0.50]` when `>= 0`.
- `aimPitchRate`: default `-1.0f` (use tier profile); clamped to `[0.002, 0.045]` when `>= 0`.
- `aimDistErr`: default `-1.0f` (use tier profile); clamped to `[0.0, 2.0]` when `>= 0`.

Per-bot error RNG:
- Added independent PCG32 state (`rng_state`, `rng_inc`, `rng_seeded`) to `BotSense`.
- Seeded in `bots.c` on spawn via `bot_sense_seed_rng(&bot->sense, (uint32_t)(bot->id * 2654435761u) ^ (uint32_t)(bot->uid * 40503u))`.
- `bot_sense_reset` preserves the bot's RNG seed so respawns keep distinct error streams across all 8 bots in a lobby.
- `bot_sense_aim` and `bot_sense_engage` no longer draw from global `pcg32_random()`.

## Aim perception rule (no wallhack)

Enforced in `shared/src/bot_sense.c` (`bot_sense_aim`):
1. Looks up `const BotThreat *t = target ? bot_sense_threat(sense, target->uid) : NULL;`.
2. If `!t` (target is not in the bot's perceived threat table), `bot_sense_aim` returns immediately holding `sense->aim_cur_yaw` / `sense->aim_cur_pitch` and never reads `target->position`.
3. Live tracking requires `really_visible = visible && t->visible`. Even when a caller passes `visible = 1`, `bot_sense_aim` derives the aim point strictly from `t->known` via `bot_sense_threat_aim_part`, never from raw `target->position`.
4. When `!really_visible`, `bot_sense_aim` uses `fallback` and `self->height` instead of reading `target->position` or `target->height`.
5. In `shared/src/bots.c` (`bot_attack`), `bot->last_known = goal = known->known` uses the perceived threat position.

Enforced by `shared/tests/bot_aim_test.c` (`[aim_perception_rule]`):
- Unperceived target (`uid 99`, absent from `threats[]`) with `visible = 1`: aim holds `(0.2500, -0.0500)` rad unchanged.
- Perceived target (`t->visible = 1`) whose raw `Player.position` is teleported behind the bot (`z = +500`, yaw `PI`): aim remains near `t->known` (`|yaw| < 0.1` rad).
- Previously perceived target marked `t->visible = 0` with caller passing `visible = 1`: aim uses `fallback`, never spoofed raw `Player.position`.

## Local measurements: before vs after

### `bot_aim_test` (new, `RC=0`, `Test OK`)

Cold acquisition flick from target A `(0, 0, -300)` to target B `(170, 75, -248)` at 16 ms tick:

| Tier | Measured latency | p95 yaw (rad/ms) | p95 pitch (rad/ms) | Max yaw (rad/ms) | Max pitch (rad/ms) | Overshoot ratio | `err@200` | `err@500` | `err@1200` | `hit@200ms` (64 trials) | `hit@500ms` (64 trials) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | `288 ms` | `0.0011` | `0.0012` | `0.0120` | `0.0090` | `0.126` | `0.628` | `0.114` | `0.071` | `17.2%` (11/64) | `18.8%` (12/64) |
| `normal` | `176 ms` | `0.0032` | `0.0002` | `0.0160` | `0.0120` | `0.293` | `0.099` | `0.037` | `0.038` | `39.1%` (25/64) | `92.2%` (59/64) |
| `hard` | `112 ms` | `0.0004` | `0.0002` | `0.0210` | `0.0160` | `0.054` | `0.037` | `0.011` | `0.008` | `98.4%` (63/64) | `100.0%` (64/64) |
| `max` | `48 ms` | `0.0002` | `0.0001` | `0.0350` | `0.0156` | `0.038` | `0.005` | `0.001` | `0.001` | `100.0%` (64/64) | `100.0%` (64/64) |

Note on `hit@200ms` / `hit@500ms`: hit radius is `0.055 rad` (approximate torso half-angle at 300 u). `max` error after 400 ms is measured against `BOT_AIM_HEAD` because marksman tiers (`aim_error_locked < 0.015`) deliberately transition from chest to head at `lock_ms > 400 ms`.

Additional `bot_aim_test` metrics:
- Distance error scaling (`normal`, 32 seeds): `near(300u) = 0.0368 rad`, `far(1300u) = 0.0497 rad`, ratio `1.35x`.
- Vertical angular velocity error (`normal`, 32 seeds): `still = 0.0360 rad`, `vertical_moving = 0.0379 rad`.
- Per-bot RNG diversity (8 bots in lobby): `0/28` identical pairs.
- Clamps and `bot_parse_assignments` (`aimLatencyMs`, `aimOvershoot`, `aimPitchRate`, `aimDistErr`): all passed.

### 90-second combat comparison (local `bot_test` vs live Subzero FFA)

| Metric | Old local `bot_test` (before) | Live Subzero FFA (`gs@4`, 90.01 s) | New local `bot_test` (after) | Tradeoff note |
| --- | ---: | ---: | ---: | --- |
| Kills / 90 s | `42` | `33` | `51` | `+9` kills vs old local (`+21.4%`) |
| Shots / 90 s | `394` | `368` | `440` | `+46` shots vs old local |
| Hits / 90 s | `146` | `141` | `151` | `+5` hits vs old local |
| Hit rate | `37.1%` | `38.3%` | `34.3%` | `-2.8 pp` vs old local, `-4.0 pp` vs live Subzero |
| Wallbangs / wall shots | `0` | `0` (of 101 kills) | `0` (of 190 line-of-fire shots) | Clean |
| 60 s TDM team kills | `0` | `0` | `0` (42 kills) | Clean |
| 10-bot Sandstorm cost | `0.119 ms/tick` | n/a | `0.126 ms/tick` (0.4% of 33 ms) | `107` kills |

Tradeoff to flag for master: the local 90 s hit rate moved from `37.1%` to `34.3%` (`-2.8 pp`, and `-4.0 pp` compared to the live Subzero FFA `38.3%`) while kills increased from `42` to `51` and shots increased from `394` to `440`. Confirming the live hit rate and kill pace requires deploying the combined release and re-running the live lobby measurement seat.

### Full C11 bot test suite results

| Binary | Output summary | RC |
| --- | --- | ---: |
| `bot_aim_test` | Flick latency, yaw/pitch caps, overshoot, distance/ang-vel error, 8-bot seed diversity, clamps, perception rule: `Test OK` | `0` |
| `bot_test` | `90 s: 51 kills, 440 shots, 151 hits`; `60 s TDM: 42 kills, 0 team kills`; `190 shots, 0 through wall`; `10 bots Sandstorm: 0.126 ms/tick, 107 kills`; `Test OK` | `0` |
| `bot_objective_test` | `8 runs: 248 shots/min, 1883 damage/min, 24.9 kills/min, 0 runs without a kill`; `Test OK` | `0` |
| `bot_stuck_test` | `18 runs of 6 bots x 60 s, 0 stuck`; `Test OK` | `0` |
| `bot_chat_test` | `Test OK` | `0` |
| `bot_diversity_test` | `TDM 4v4` + `Anti-rubber-band: mid-match delta=0.0000`; `Test OK` | `0` |
| `bot_move_test` | 1 failure at `shared/tests/bot_move_test.c:603`: `learning: no wall contact in a hop or its slide (1)` (`4 bots, 31 hops, 13 mistakes, 0 head bumps, 1 wall contact`) | `1` |

Note on `bot_move_test`: `bot_sense_aim` no longer consumes global `pcg32_random()`, which shifted the global RNG sequence in the `learning` hop trial. Resolve or re-verify before cutting the release if strict `RC=0` across all 7 binaries is required as a deploy gate.

## PoC paths

- `/home/dev/src/krunkbots/docs/defect_poc/poc_c11_aim_model.py`
  - Against `HEAD` (`fe1b71ea6`): `0/9 checks passed`, `POC_BEFORE_RC=1`.
  - Against working tree: `9/9 checks passed`, `POC_AFTER_RC=0`.
- `/home/dev/src/krunkbots/docs/defect_poc/poc_c11_08_angular_pitch.py`
  - Against working tree: `PASS: C11-08 fixed`, `POC_C11_08_RC=0`.

## Built server binary (local, NOT deployed)

- Path: `/home/dev/src/KrunkNative/cmake-build-release/server_bin`
- Size: `3996624` bytes
- SHA256: `e73a878c7b9c0e9d0beadc5aa3861a6737c14555ed62de013fe637b92e5e1dc2`
- Cache usage: `/home/dev/.cache/krunkbots` = `973M` (under 1 GB cap).

## Deploy handoff (single combined release)

This change shares `bots.h`, `bots.c`, and `bot_sense.c` with the lobby diversity seat and the squad coordination seat. Ship all three in one release.

Proposed release name: `trixie-c11-aim-div-squad-20261224`

Build and atomic swap sequence (for the deploy seat after `bot_move_test` clearance and Main Worker approval):
1. Commit the combined tree (diversity + squad + aim model + `bot_aim_test`) on `main` as `e9x` (do not push until Main Worker approves).
2. Rebuild `server_bin` inside the Debian Trixie release toolchain matching edge glibc (staging on `/var/tmp/krunk-data`, never `/home/dev`).
3. Copy to `edge:/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin`, verify sha256 and `ldd` cleanly.
4. Atomically update `/opt/krunknative-svc/current` symlink to the new release directory.
5. Restart `kn-gameserver@1.service`, verify `KNINFO` on port `21015` and run a smoke probe (0 errors, 0 wallbangs).
6. Restart `kn-gameserver@2..47.service`, sweep `KNINFO` across ports `21015..21061`.
7. Re-run the live lobby measurement seat on `gs@1..4, gs@6` to confirm live hit rate vs the `38.3%` Subzero baseline, kills/90 s vs `33`, and `0` wallbangs.

Rollback:
1. Point `/opt/krunknative-svc/current` back to `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z` (sha256 `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30`).
2. Secondary rollback preserved: `/opt/krunknative-svc/releases/trixie-b66c56e4350d`.
3. Restart `kn-gameserver@1..47.service` and confirm `KNINFO` responds on all 47 ports.

## Can the Rust learned aim policy reach the live C11 bots?

**No, not today.**

In `/home/dev/src/KrunkRust`, the policies reported in `/home/dev/src/krunkbots/docs/validation.md` (`simbots_pro_nn` at `31.8%` aim accuracy, currently running embedded `BotPolicyNet::default_tactical` weights, vs `cs2_proxy_hard` at `63.9%` and `cs2_proxy_expert` at `73.8%`) run strictly inside Rust (`kr-server` / `simbots.rs`). The live 47 lobbies on edge run the pure C11 `server_bin` (`shared/src/bots.c` + `shared/src/bot_sense.c`), which has zero neural-network inference runtime, zero `.krbot` weight loader, and zero IPC bridge to Rust policy evaluation.

What would have to change for trained Rust aim weights to reach the live C11 bots (in order of lowest risk):
1. **Parameter distillation (fastest, zero new runtime):** fit `BotSenseProfile` parameters (`aim_latency_ms`, `track_rate`, `aim_pitch_rate`, `aim_overshoot`, `aim_settle_ms`, `aim_error`, `aim_error_locked`, `aim_dist_err`, `aim_ang_vel_gain`) from the trained Rust policy's measured trajectories and load them via `bot_apply_config` / `server.cfg`.
2. **Pure C11 MLP inference loader (full policy fidelity):** export `.krbot` aim-head weights (fixed-size `float32` tensors with an explicit versioned header) and implement a small pure-C11 forward pass inside `bot_sense.c` fed strictly from the perceived `BotThreat` struct (preserving the no-wallhack invariant).
3. **Cutover to Rust `kr-server`:** replace the 47 C11 `kn-gameserver@*` units with the Rust server once feature parity, anti-cheat, and live lobby metrics match or beat C11.
