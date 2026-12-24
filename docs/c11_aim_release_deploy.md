# C11 aim release test fix and deploy report

Date: 2026-12-24
Target host: edge (`172.16.5.10`), units `kn-gameserver@1..47.service` (ports `21015..21061`)
Release deployed: `/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224`
Previous release preserved: `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z`

## 1. Step 1: `bot_move_test` failure root cause and fix

Failure before fix:
- `shared/tests/bot_move_test.c:603`: `learning: no wall contact in a hop or its slide (1)` (`RC=1`).
- Diagnostic trace of the failing run (`BOT_MOVE_TEST_SEEDS=3`, frame `299`, bot `Pedmed13`, skill `learning`):
  - `prev_hop=0`, `hopping=0`, `guard=1`, `slide_timer=0.23`, `pos=(307.45, 0.00, -18.73)`, `pvel=(-0.0490, 0.0000, -0.0202)`, `vel=(0.0000, 0.0000, -0.0182)`, `target=15`.
  - On frame `292`, `Pedmed13` landed at `(312.06, 0.00, -14.59)` with `yaw=6.214` (facing `-Z` through the doorway) after `bm_flight` verified `slide_clear`.
  - On frames `293..298`, while sliding (`slide_timer` `0.35 -> 0.25`), the bot spun its look yaw (`0.198 -> 1.214`) toward enemy `target=15`. Because Krunker v7 slides turn velocity toward the look direction every frame, the slide curved into the cross-wall edge at `x=305, z=-20` and stopped `vel.x` on frame `299`.
- Moving the aim error RNG onto per-bot PCG32 in `shared/src/bot_sense.c` shifted the global `pcg32_random()` stream used by `bot_move.c`, which exposed a latent bug in `test_ai_skills`: line `584` passed `targetBots=false` without `attackTarget=false watchTarget=false followTarget=false`. `test_ai_corridor` (`shared/tests/bot_move_test.c:424`) already disabled fights with those three flags for the same reason.
- Fix in `/home/dev/src/KrunkNative/shared/tests/bot_move_test.c:584-586`:
  ```c
  // no fights: a NextBot targets bots whatever targetBots says (bots.c bot_perceive), and a
  // bot spinning its look yaw at another bot during a slide bends the slide into a wall
  run("/bot_add 6 difficulty=normal targetBots=false attackTarget=false watchTarget=false followTarget=false slideHop=on");
  ```
- Assertion at line `605` (`s->hop_contacts == 0`) was not weakened or changed.
- Verified across `BOT_MOVE_TEST_SEEDS=2..6`: all passed with `0` wall contacts in a hop or slide (`SEEDS=6` ran `303` learning hops and `254` clean hops with `0` wall contacts). `SEEDS=1` had `0` wall contacts and failed only the 3-seed plateau hop count threshold (`11 < 15`).

## 2. Step 2: Restored `python/aim_drills.py`

- `python/aim_drills.py` was absent on disk (only `python/__pycache__/aim_drills.cpython-313.pyc` from the curriculum seat remained).
- Restored `/home/dev/src/krunkbots/python/aim_drills.py` byte-for-byte from the Aim Benchmark seat (`d6355422-72dd-4dad-9c9f-2624ce029f49`) transcript line `47`:
  - Size: `22286` bytes
  - SHA256: `e585b7eab6b2d2e8278f6fe66dc3e62985a134ecfb1f54b1ca5e31f4b2cb578d`
- `/home/dev/src/krunkbots/python/aim_curriculum_drills.py` was not modified (SHA256 `6601831e9a5e81f624432a597fd4c59d7d2267e51ff573b32061dc2064da08f6`).
- Verification: `python3 /home/dev/src/krunkbots/python/aim_bench.py --episodes 200 --seed 20261224 --out /var/tmp/krunk-data/aim_benchmark_repro.json` completed in `4.597s` (`19200` episodes, `oracle_aimbot=100.00%`, `random_aimer=0.98%`, `range_check=PASS`). `ranking`, `range_check`, and all `12 x 8` model drill metrics matched `/var/tmp/krunk-data/aim_benchmark_results.json` identically.

## 3. Step 3: Local C11 test suite and PoCs

All 7 C11 tests built cleanly from `/home/dev/src/KrunkNative/cmake-build-release` and returned `Test OK` with `RC=0`:

| Test | Working dir | Key output | RC |
| --- | --- | --- | ---: |
| `bot_test` | `/home/dev/src/KrunkNative` | `90 s: 51 kills (51 by bots), shots 440, hits 151` (`34.3%`), `60 s TDM: 42 kills, 0 team kills`, `190 shots, 0 through the wall`, `Test OK` | 0 |
| `bot_aim_test` | `cmake-build-release` | `[aim_clamps_and_config]`, `[aim_perception_rule]`, `Test OK` | 0 |
| `bot_move_test` | `cmake-build-release` | `Test OK` (0 wall contacts in hop/slide) | 0 |
| `bot_objective_test` | `cmake-build-release` | `8 runs: 248 shots/min, 1883 damage/min, 24.9 kills/min`, `Test OK` | 0 |
| `bot_stuck_test` | `cmake-build-release` | `18 runs of 6 bots x 60 s, 0 stuck`, `Test OK` | 0 |
| `bot_chat_test` | `cmake-build-release` | `Test OK` | 0 |
| `bot_diversity_test` | `cmake-build-release` | `Anti-rubber-band: mid-match delta=0.0000`, `Test OK` | 0 |

Note: running `bot_test` from `cmake-build-release` fails to locate `shared/tests/maps/v7_ai_paths.json`; running from `/home/dev/src/KrunkNative` passes `RC=0`.

Defect PoCs:
- `poc_c11_aim_model.py`: `Summary: 9/9 checks passed`, `RC=0`.
- `poc_c11_08_angular_pitch.py`: `PASS: C11-08 fixed: angular tracking speed combines yaw and pitch deltas.`, `RC=0`.
- `poc_feature_parity.py` (using `/home/dev/.venvs/krunkbots/bin/python3`): `ALL CHECKS PASSED`, `RC=0`.

## 4. Step 4: Build and deploy

Because Step 1 modified only `shared/tests/bot_move_test.c`, the compiled `server_bin` was unchanged:
- Local build: `/home/dev/src/KrunkNative/cmake-build-release/server_bin`
- Size: `3996624` bytes
- SHA256: `e73a878c7b9c0e9d0beadc5aa3861a6737c14555ed62de013fe637b92e5e1dc2`
- Prior live `server_bin` on edge (`trixie-c11-bots-20261224T074800Z`): `3955960` bytes, SHA256 `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30`

Deploy actions on `edge` (`172.16.5.10`):
1. Hardlink-copied `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z` to `/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224` and removed the copied `bin/server_bin` link so the old release stayed intact.
2. Uploaded `server_bin` to `bin/server_bin.new`, set `chown kn:kn` and `chmod 0755`, moved to `bin/server_bin`, and confirmed both hashes (`e73a878c...` new, `bf5f6bb9...` old).
3. Atomically switched `/opt/krunknative-svc/current` via `ln -sfn "$NEW" current.new && mv -Tf current.new current`.
4. Restarted `kn-gameserver@1..47.service`. Did not restart `kn-v10-bridge.service` (still active since `Thu 2026-12-24 07:54:12 UTC`).
5. Verified lobby configs unchanged across all 47 units:
   - `47 bot_difficulty  normal`
   - `47 bot_quota       8`
   - `47 bot_quota_grace 10`

Exact rollback command:
```bash
ssh root@172.16.5.10 'ln -sfn /opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z /opt/krunknative-svc/current.new && mv -Tf /opt/krunknative-svc/current.new /opt/krunknative-svc/current && systemctl restart $(printf "kn-gameserver@%s.service " $(seq 1 47))'
```

## 5. Step 5: Live verification

Unit and bridge checks after deploy:
- `kn-gameserver@1..47.service`: `active=47/47`, `bad_restart=0` (`NRestarts=0` on every unit).
- `kn-v10-bridge.service`: `active` (untouched since `2026-12-24 07:54:12 UTC`).
- `http://127.0.0.1:8085/health`:
  `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}`

Live lobby session (`live_lobby_measure.py` run on edge against `172.16.5.10:21015`, `Burg / Kill Confirmed`, `90.01 s`, commit `fe1b71ea63ee`, `build_time: 2026-12-24T07:56:09Z`):
- Saved JSON: `/var/tmp/krunk-data/summary_21015_post_aim_deploy.json`
- Bots spawned: `7` unique names (`all_bots_acc_ge_base: true`, `any_bot_flag_set: false`)
- Kills: `23` (`23` bot-on-bot, `0` on silent probe)
- Shots (`bot_shots_first`): `352` (`bot_shot_rays`: `543`)
- Hit events: `159` (`damage_total: 3089.0`, `headshots: 8`)
- Hit rate: **`45.2%` per shot (`159/352`)**, **`29.3%` per ray (`159/543`)**
- Wallhack regression check: `wallbangs: 0`, `team_kills: 0`, `world_or_fall_kills: 0`, `hits_to_me: 0`, `damage_to_me: 0`
- Errors: `[]`, `end_events: 0`, `bot_leaves: 0`, `stuck_events_count: 1`

Baseline comparison:

| Run | Duration (s) | Kills | Shots (rays) | Hits | Hit rate (per shot / per ray) | Wallbangs |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Local `bot_test` (pre-change) | 90.00 | 42 | 394 | 146 | 37.1% | 0 |
| Local `bot_test` (post-change) | 90.00 | 51 | 440 | 151 | 34.3% (-2.8 pp) | 0 |
| Live `Subzero / FFA` (`gs@4`, pre-change) | 90.01 | 33 | 368 (368) | 141 | 38.3% / 38.3% | 0 |
| Live `Burg / KC` (`gs@1` 21015, pre-change) | 65.02 | 17 (23.5/90 s) | 292 (292) | 157 | 53.8% / 53.8% | 0 |
| Live `Burg / KC` (`gs@1` 21015, post-change) | 90.01 | 23 (23.0/90 s) | 352 (543) | 159 | 45.2% / 29.3% | 0 |

Flag: on `gs@1` (`172.16.5.10:21015`, `Burg / KC`), the per-shot hit rate (`45.2%`) is above the `Subzero / FFA` `38.3%` band. On the same map/mode/port (`Burg / KC` `21015`), the hit rate dropped from `53.8%` to `45.2%` per shot (`-8.6 pp`) and `29.3%` per ray (`-24.5 pp`). Local `bot_test` moved in the expected direction: kills up (`42 -> 51`), hit rate down (`37.1% -> 34.3%`).

## 6. Step 6: Aim profile strings and C11-08 machine code evidence

`strings /home/dev/src/KrunkNative/cmake-build-release/server_bin` confirmed the new config override strings:
- `aimDistErr`
- `aimLatencyMs`
- `aimOvershoot`
- `aimPitchRate`

`objdump -d /home/dev/src/KrunkNative/cmake-build-release/server_bin` inside `<bot_sense_aim>` confirmed:
- Per-bot PCG32 RNG calls:
  - `1226b9: call 11dce0 <bs_pcg32_next>`
  - `1226ce: call 11dce0 <bs_pcg32_next>`
  - `122711: call 11dce0 <bs_pcg32_next>`
  - `122726: call 11dce0 <bs_pcg32_next>`
- C11-08 `hypotf(bs_angle_delta(sense->aim_yaw, yaw), pitch - sense->aim_pitch)` at `bot_sense.c:624`:
  ```text
  121ce4: f3 0f 5c f5        subss  %xmm5,%xmm6
  121ce8: f3 0f 11 54 24 30  movss  %xmm2,0x30(%rsp)
  121cee: 0f 28 ce           movaps %xmm6,%xmm1
  121cf1: f3 0f 11 74 24 3c  movss  %xmm6,0x3c(%rsp)
  121cf7: e8 34 d9 fa ff     call   cf630 <hypotf$plt>
  ```
- Additional `hypotf$plt` calls in `<bot_sense_aim>` at `12253d` and `122792`.
