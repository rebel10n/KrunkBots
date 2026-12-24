# KrunkNative C11 KRBOT1 policy load path

Date: 2026-12-24
Repo: `/home/dev/src/KrunkNative` (HEAD `0a179777e`, `origin/main`)
Live release untouched: `/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224` (`server_bin` 3,996,624 B, sha256 `e73a878c7b9c0e9d0beadc5aa3861a6737c14555ed62de013fe637b92e5e1dc2`, 47 units `kn-gameserver@1..47.service` on `172.16.5.10`)
Status: Implemented and verified locally. Not deployed to the 47 live units.

## Chosen path: PATH B (LOAD)

Implemented pure C11 `KRBOT1` binary loading and dense MLP forward pass inside `kn_shared`, with an explicit runtime toggle that defaults to OFF so live lobby behavior is unchanged.

- **PATH B (LOAD): DONE locally.**
  - New header: `/home/dev/src/KrunkNative/shared/include/bot_policy.h`
  - New source: `/home/dev/src/KrunkNative/shared/src/bot_policy.c`
  - New test/parity CLI: `/home/dev/src/KrunkNative/shared/tests/bot_policy_test.c`
  - Hooked in `/home/dev/src/KrunkNative/shared/src/bots.c` (line 1934): calls `bot_policy_aim(...)` only when `bot_policy_is_enabled()` returns 1; otherwise calls `bot_sense_aim(...)` unchanged.
  - Preserved `C11-08` `hypotf` pitch angular velocity fix in `/home/dev/src/KrunkNative/shared/src/bot_sense.c` untouched.
- **PATH A (DISTILL): NOT DONE.**
  - No parameter distillation from the learned Rust policy into `BotSenseProfile` was implemented or evaluated in this seat.

Why PATH B: the `KRBOT1` format is compact (`61,776` bytes, `48 -> 128 (relu) -> 64 (relu) -> 14 (identity)`, `15,438` little-endian `float32` parameters). A pure C11 loader with `-ffp-contract=off` and `#pragma STDC FP_CONTRACT OFF` reproduces Rust `engine/kr-bots` `PolicyNet::forward` bit-for-bit with zero external dependencies and zero runtime overhead when disabled.

## Config option and default

Added to `GsConfig` in `/home/dev/src/KrunkNative/server/include/server_config.h`, defaulted in `/home/dev/src/KrunkNative/server/src/config.c`, and loaded in `/home/dev/src/KrunkNative/server/src/main.c`:

- `bot_policy_enabled`: default `0` (OFF)
- `bot_policy_path`: default `""` (empty)

When `bot_policy_enabled` is `0` or `bot_policy_path` is empty, `g_bot_policy.loaded` stays `0`, `bot_policy_is_enabled()` returns `0`, and `shared/src/bots.c` executes the exact existing `bot_sense_aim` path. The 47 live `kn-gameserver@1..47.service` units require no config edits. On load failure (missing file, bad size, bad magic, wrong dims, NaN/Inf, or `|w| > 100.0`), `server_bin` logs an error, clears `g_bot_policy`, and stays on `bot_sense_aim`.

## Parity proof (C11 vs Rust `engine/kr-bots`)

Reference checkpoint: `/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot` (61,776 bytes)
Rust crate: `/home/dev/src/KrunkRust/engine/kr-bots/src/lib.rs` (`PolicyNet::load_krbot_file`, `PolicyNet::forward`, `build_feature_vector`)
C11 binary: `/home/dev/src/KrunkNative/cmake-build-release/bot_policy_test` (`--parity` and `--feature-sample`)
Random seed: `20261224`, uniform `float32` in `[-1, 1]`
Scratch directory: `/var/tmp/krunk-data/c11_policy_parity`

| Metric | Value | Requirement |
| --- | ---: | --- |
| Input samples | `1,024` | large random set |
| Output scalars compared | `14,336` (`1,024 x 14`) | all outputs |
| `feature_max_err` | `0.000e+00` (`48/48` bit-exact) | `<= 5.6e-8` |
| `scalar_f32_max_err` | `0.000e+00` (`14,336/14,336` bit-exact) | `<= 5.6e-8` |
| `scalar_f32_mean_err` | `0.000e+00` | report real error |
| `policy_kl_divergence` | `0.000e+00` | `0.000e+00` |

## Anti-cheat-aim gates (`AC-01` through `AC-05`)

Evaluated `/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot` with `/home/dev/src/krunkbots/python/aim_curriculum_drills.py --trials 8` (`seed=1337`). Because the C11 forward pass matches Rust bit-for-bit (`0.000e+00`, `14,336/14,336`), the raw policy metrics are identical:

| Gate | Measured | Threshold | Verdict |
| --- | ---: | --- | --- |
| `AC-01` (`ac01_perception_only_invariance`) | `0.0` rad | `== 0.0` rad | PASS |
| `AC-02` (`ac02_reaction_latency_floor`) | `33.333` ms | `>= 150.0` ms | **FAIL** |
| `AC-03` (`ac03_yaw_speed_bound`) | `165.79` deg/s | `<= 900.0` deg/s | PASS |
| `AC-04` (`ac04_pitch_speed_bound`) | `44.47` deg/s | `<= 600.0` deg/s | PASS |
| `AC-05` (`ac05_tracking_error_floor`) | `12.44` deg | `>= 0.35` deg | PASS |

The `AC-02` failure is real and expected: the raw trained MLP reacts on the first visible tick (33.33 ms at 30 Hz) without a runtime reaction buffer. No synthetic latency buffer was hidden inside `bot_policy_aim`. The toggle stays OFF by default until the Rust/policy training side clears `AC-02`.

## Perception invariant and negative tests

`bot_policy_build_perceived_features` accepts only `const BotThreat *threat` (never a `const Player *target` pointer), so it cannot read raw enemy `Player.position`. `bot_policy_aim` looks up `bot_sense_threat(sense, target->uid)`, holds current aim if `threat == NULL`, and passes `visible && threat->visible`.

Attempts to break `bot_policy_test` (all rejected cleanly):
- Default global policy enabled check: `bot_policy_is_enabled() == 0`.
- Bad magic (`'X'` in byte 0): rejected, `net.loaded == 0`.
- Wrong architecture dim (`obs_dim = 49`): rejected.
- Truncated payload (`61,772` bytes): rejected.
- Non-finite weights (`NAN`, `INFINITY`) and extreme weight (`100.5f > 100.0f`): rejected.
- Null target passed with `visible = 1`: aim held unchanged.
- Unperceived target (`uid 99` absent from `threats[]`) with `visible = 1`, then raw `Player.position` moved from `(0, 0, -300)` to `(0, 0, 500)`: `0.0` aim delta.
- Perceived target (`t->visible = 1`) with raw `Player.position` spoofed from `(120, 0, -200)` to `(-999, 200, 999)`: `0.0` delta on both `bot_policy_forward` outputs and `bot_policy_aim`.

## C11 bot test suite results

All 8 binaries rebuilt in `/home/dev/src/KrunkNative/cmake-build-release` and run locally:

| Binary | Result | RC |
| --- | --- | ---: |
| `bot_policy_test` | `bot_policy_test: Test OK` | `0` |
| `bot_aim_test` | `Test OK` (`0/28` identical RNG pairs, clamps, perception rule) | `0` |
| `bot_test` | `Test OK` (`0.122 ms/tick`, `107` kills on Sandstorm 10 bots) | `0` |
| `bot_move_test` | `Test OK` | `0` |
| `bot_objective_test` | `Test OK` (`8 runs: 248 shots/min, 1883 damage/min, 24.9 kills/min, 0 runs without a kill`) | `0` |
| `bot_stuck_test` | `Test OK` (`18 runs of 6 bots x 60 s, 0 stuck`, `34 maps, 0 spawns without a route`) | `0` |
| `bot_chat_test` | `Test OK` | `0` |
| `bot_diversity_test` | `Test OK` (`Anti-rubber-band: mid-match delta=0.0000`) | `0` |

Built local `server_bin` (not deployed):
- Path: `/home/dev/src/KrunkNative/cmake-build-release/server_bin`
- Size: `4,008,944` bytes
- SHA256: `2d51409e6b1807aec5c8700ac6b7f3541a97dc8414c21fcbb11183b77e408d1f`

## PoC results

| Script | Result | RC |
| --- | --- | ---: |
| `/home/dev/src/krunkbots/docs/defect_poc/poc_c11_aim_model.py` | `9/9 checks passed` | `0` |
| `/home/dev/src/krunkbots/docs/defect_poc/poc_c11_08_angular_pitch.py` | `PASS: C11-08 fixed` | `0` |
| `/home/dev/src/krunkbots/docs/defect_poc/poc_feature_parity.py` | `ALL CHECKS PASSED` (with `/home/dev/.venvs/krunkbots/bin/python3`) | `0` |
| `/home/dev/src/krunkbots/docs/defect_poc/poc_trainer_math.py` | `14/14 [PASS]` (with `/home/dev/.venvs/krunkbots/bin/python3`) | canceled during Python atexit after printing all 14 `[PASS]` lines |

## Git and CI state

- Pushed commit: `275aee7931cc98a77c616ad5c43016eddc88b98b` (`275aee7`, `origin/main` as `e9x`, zero `Co-Authored-By` trailers).
- Commit scope (full default-OFF wiring, zero foreign files touched): `shared/include/bot_policy.h`, `shared/src/bot_policy.c`, `shared/tests/bot_policy_test.c`, `shared/src/bots.c` (line 1934), `server/include/server_config.h`, `server/src/config.c`, `server/src/main.c`, `CMakeLists.txt`.
- Removed dependency on uncommitted `bot_sense_threat_aim_part` (replaced with local `bp_threat_aim_part` reading `t->known` strictly) and uncommitted `sense->aim_cur_*` (uses `HEAD`'s `sense->aim_yaw`, `sense->aim_pitch`, `sense->aim_valid`).
- CI run: `6b2d11e2-1fd8` (`https://ci.eli.gift/runs/6b2d11e2-1fd8`), `state=success`, `conclusion=success`, `99,167 ms`: `lint` success (758 ms), `build` success (19,234 ms), `test` success (71,693 ms, `89/90 passed, 1 skipped`, `html-engine` 14/14 passed), `cross:all` success (5,191 ms: `linux-x64`, `windows-x64`, `windows-arm64`, `linux-arm64`, `macos-x64`, `macos-arm64`).
- Isolated clone parity re-check (`1,024` samples, `14,336` outputs): `feature_max_err=0.000e+00`, `scalar_f32_max_err=0.000e+00`, `bit_exact=14,336/14,336`.
- Cache usage: `/home/dev/.cache/krunkbots` = `973M` (under 1 GB cap). Scratch clone `/var/tmp/krunk-data/c11_policy_push` removed after push; parity vectors remain in `/var/tmp/krunk-data/c11_policy_parity`.

## Deploy and toggle runbook (reversible, single-config change)

Do not enable on the 47 live units (`kn-gameserver@1..47.service` on `172.16.5.10`) until the policy clears `AC-02` (`>= 150.0 ms` reaction latency median). When cleared, test on one isolated lobby or canary unit (`kn-gameserver@1.service`, port `21015`) before rolling wider.

### 1. Stage the validated `.krbot` artifact

Copy the exact 61,776-byte `KRBOT1` file to the target host and verify its size and SHA256:

```bash
scp -i /home/dev/.ssh/cm/root@172.16.5.10 \
  /var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot \
  root@172.16.5.10:/opt/krunknative-svc/policies/policy_weights.krbot
ssh -i /home/dev/.ssh/cm/root@172.16.5.10 root@172.16.5.10 \
  'ls -l /opt/krunknative-svc/policies/policy_weights.krbot && sha256sum /opt/krunknative-svc/policies/policy_weights.krbot'
```

### 2. Enable via config keys (default OFF)

In the target unit's `config.json` (`"gameserver"` section) or `server.cfg`, set:

- `bot_policy_enabled`: `1` (or `true`; default is `0` / OFF)
- `bot_policy_path`: `"/opt/krunknative-svc/policies/policy_weights.krbot"` (default is `""`)

Restart only the target unit (no hot reload required; `bot_policy_load_file` runs at server startup in `server/src/main.c`):

```bash
ssh -i /home/dev/.ssh/cm/root@172.16.5.10 root@172.16.5.10 \
  'systemctl restart kn-gameserver@1.service && journalctl -u kn-gameserver@1.service -n 30 --no-pager'
```

Expected startup log line on success:

```
Bot policy loaded: /opt/krunknative-svc/policies/policy_weights.krbot
```

If load fails (missing file, bad size, bad magic, wrong dims, NaN/Inf, or `|w| > 100.0`), the server logs `Bot policy load failed (...): ...; staying on bot_sense_aim`, clears `g_bot_policy`, and continues on `bot_sense_aim`.

### 3. Rollback (instant, single key)

Set `bot_policy_enabled` back to `0` (or remove both keys), then restart the target unit:

```bash
ssh -i /home/dev/.ssh/cm/root@172.16.5.10 root@172.16.5.10 \
  'systemctl restart kn-gameserver@1.service && journalctl -u kn-gameserver@1.service -n 20 --no-pager'
```

Confirm the log no longer prints `Bot policy loaded:` (the server is back on `bot_sense_aim` with zero behavioral change).

### 4. Re-verify C11 vs Rust parity after any toggle or checkpoint swap

```bash
/home/dev/src/KrunkNative/cmake-build-release/bot_policy_test
/home/dev/src/KrunkNative/cmake-build-release/bot_policy_test --parity \
  /var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot \
  /var/tmp/krunk-data/c11_policy_parity/obs_1024.f32 \
  /var/tmp/krunk-data/c11_policy_parity/c11_out_1024.f32 \
  1024
/home/dev/src/KrunkNative/cmake-build-release/bot_policy_test --feature-sample
```

Required thresholds: `feature_max_err <= 5.6e-8` (measured `0.000e+00`, `48/48` bit-exact), `scalar_f32_max_err <= 5.6e-8` (measured `0.000e+00`, `14,336/14,336` bit-exact), and `policy_kl_divergence == 0.000e+00`.

### 5. Re-measure anti-cheat-aim gates (`AC-01` through `AC-05`) with the policy ON

```bash
/home/dev/.venvs/krunkbots/bin/python3 \
  /home/dev/src/krunkbots/python/aim_curriculum_drills.py \
  --agents /opt/krunknative-svc/policies/policy_weights.krbot \
  --trials 8
```

Pass criteria for production rollout: `AC-01 == 0.0 rad`, `AC-02 >= 150.0 ms`, `AC-03 <= 900.0 deg/s`, `AC-04 <= 600.0 deg/s`, and `AC-05 >= 0.35 deg`.

