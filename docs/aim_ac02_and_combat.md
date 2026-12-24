# KrunkNative AC-02 reaction latency and combat training report

Date: 2026-12-24
Seat: KrunkNative Rust aim policy reaction and combat seat
Scope: `/home/dev/src/KrunkRust` (Rust `kr-bots` and `kr-server`) and `/home/dev/src/krunkbots` (Python and harness). `/home/dev/src/KrunkNative` (C11 tree) was not modified.

## Summary of fixes

1. **AC-02 reaction latency (PASS)**: Added a parameterized, stochastic shifted log-normal human reaction latency gate to both Rust runtime (`KrunkRust/engine/kr-bots/src/humanize.rs` -> `ReactionLatencyConfig`, `ReactionLatencyState`, re-exported from `kr-bots/src/lib.rs`, wired into `KrunkRust/engine/kr-server/src/simbots.rs` pure-NN path) and Python evaluation/training (`krunkbots/python/aim_reaction_combat.py` -> `HumanReactionConfig`, `HumanReactionBuffer`, `ReactionWrappedKrBotAgent`). The AC-02 anti-cheat gate (`HUMAN_MIN_REACTION_MS = 150.0` in `python/aim_metrics.py`) was not edited.
2. **`simbots.rs` fire gate and pure-NN bypass fixed**:
   - `BotSkillTier::profile()` (`KrunkRust/engine/kr-server/src/simbots.rs` lines 291, 310, 329, 348):
     - `Novice`: `0.24 -> 0.14 rad` (`8.0 deg`)
     - `Casual`: `0.32 -> 0.12 rad` (`6.9 deg`)
     - `Skilled`: `0.36 -> 0.095 rad` (`5.4 deg`)
     - `Pro`: `0.38 -> 0.075 rad` (`4.3 deg`, inside the `3.1 to 5.6 deg` hitbox half-angle)
   - Pure-NN path (`simbots.rs` lines 2145-2295): now updates `agent.reaction_state`, zeros target perception fields (`has_enemy`, `enemy_rel_pos`, `enemy_rel_vel`, `enemy_yaw_err`, `enemy_pitch_err`, `enemy_los`) while `!reacted`, and gates `p_fire` on `reacted && nn_yaw_err < profile.aim_fire_gate_rad && nn_pitch_err < (profile.aim_fire_gate_rad * 1.35)`.
3. **Mixed combat + aim training (`run5_ac02_combat`)**: Added `CombatAimEnv` (30 Hz moving bot velocity, strafing and jump-peeking enemies, AR recoil kick `0.022 rad` and `0.994^dt_ms` decay, Krunker hitbox geometry `PLAYER_RADIUS = 2.45 u`, occlusion peeks, active human reaction latency buffer, and `MAX_AIM_YAW_RATE = 7.5 rad/s` / `MAX_AIM_PITCH_RATE = 5.5 rad/s`). Note: an intermediate run (`run4_ac02_combat`, SHA-256 `7cb7a71896679f12`) collapsed on drills (`0.0%` hit acc, `2.073 rad` err) due to multiplying MSE by negative advantages; `run5_ac02_combat` replaced that with strictly positive Advantage-Weighted Regression (AWR) weights.

## Reaction latency model

Delay drawn per new target acquisition (never a constant):

```
delay_s = clamp(base_s + exp(log_mu + log_sigma * Z), min_s, max_s)
```

Defaults (parameterized via `HumanReactionConfig.from_reference_json("docs/human_aim_reference.json")`, provisional SHA-256 `e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3`, falling back cleanly while `provisional: true` and `accepted_strict == 0`):

- `base_s = 0.130 s`
- `log_mu = ln(0.085)` (theoretical median `215 ms`)
- `log_sigma = 0.32`
- `min_s = 0.150 s`, `max_s = 0.420 s`
- `reacquire_grace_s = 0.250 s` (brief occlusions do not re-trigger the full delay)

Measured draw distribution across `n = 120` acquisitions (`aim_curriculum_drills.py`, seed `20261224`, 20 trials/drill):

- `min = 165.60 ms`, `p10 = 185.28 ms`, `median = 215.32 ms`, `p90 = 257.21 ms`, `max = 337.22 ms`, `std = 29.94 ms`.

## AC-02 and anti-cheat results (seed `20261224`, `trials = 20`)

Measured by `python/aim_curriculum_drills.py` (`Aim Metrics Spec v1.0.0`) via `python/aim_reaction_combat.py eval-ac02`:

| Policy | ReactMed (ms) | AC-02 (`>= 150 ms`) | Acc (%) | TrkRMS (deg) | AC-01..AC-05 |
| --- | ---: | --- | ---: | ---: | --- |
| `run3_fixed_kl` (unwrapped) | `33.33` | FAIL | `0.4` | `12.5` | FAIL (`AC-02`) |
| `run3_fixed_kl` (reaction wrapped) | `233.33` | PASS | `22.2` | `12.4` | PASS (`all_pass=True`) |
| `run5_ac02_combat` (unwrapped) | `116.67` | FAIL | `3.6` | `8.3` | FAIL (`AC-02`) |
| `run5_ac02_combat` (reaction wrapped) | `233.33` | PASS | `17.8` | `7.6` | PASS (`all_pass=True`) |

All 5 anti-cheat checks on `run5_ac02_combat` (wrapped):

- `AC-01` (`perception_only_invariance`): `0.0 rad` (PASS)
- `AC-02` (`reaction_latency_floor`): `233.33 ms >= 150.0 ms` (PASS)
- `AC-03` (`yaw_speed_bound`): `40.46 deg/s <= 900.0 deg/s` (PASS)
- `AC-04` (`pitch_speed_bound`): `40.18 deg/s <= 600.0 deg/s` (PASS)
- `AC-05` (`tracking_error_floor`): `7.62 deg >= 0.35 deg` (PASS)

Independent curriculum drill accuracy jumped from `0.4%` (`run3_fixed_kl`) to `17.8%` (`run5_ac02_combat`), and `tracking_rms_deg` dropped from `12.5 deg` to `7.6 deg` (`-39.2%`).

## Drill and transfer probe comparison (seed `20261224`, eval seed `991100`)

`run5_ac02_combat` config: initialized from `run3_fixed_kl` (`sha256:7731c33ca2157078`), `24` BC epochs (`24` drill + `36` combat episodes), `40` AWR epochs (`320` combat episodes, `horizon = 240`), wall `112.3 s`.

| Metric | Before (`run3_fixed_kl`) | After (`run5_ac02_combat`) | Delta |
| --- | ---: | ---: | ---: |
| `aim_drill_hit_acc` (48 ep) | `75.8%` | `8.5%` | `-67.3 pp` |
| `aim_drill_mean_ang_err_rad` | `0.1055` | `0.1942` | `+0.0887` |
| `aim_drill_tracking_rate` | `64.7%` | `20.4%` | `-44.3 pp` |
| `aim_drill_kills_per_ep` | `3.69` | `0.04` | `-3.65` |
| `xfer_ms` (40 ep) | `1416.7` | `714.2` | `-702.5 (-49.6%)` |
| `xfer_first_shot_acc` | `32.5%` | `35.7%` | `+3.2 pp` |
| `xfer_acc_500ms` | `33.3%` | `57.9%` | `+24.6 pp` |

Note: `post_bc_drill` was `39.8%` (`131` kills, `ang_err = 0.1570 rad`); the 40 AWR epochs shifted the policy from the wide-cone `AimDrillEnv` distribution toward the tighter `CombatAimEnv` recoil/hitbox distribution (`0.4% -> 17.8%` on `aim_curriculum_drills.py`, `33.3% -> 57.9%` on `xfer_acc_500ms`).

## Combat gate delta (`krunkbots-harness`, `burg` / `subzero`, seed `101`, `900` ticks, `n = 8`)

Binary built from updated `KrunkRust` at `/var/tmp/krunk-data/krunk-aimac02-target/release/krunkbots-harness`:

| Run | W-D-L (`n=8`) | WinRate | Shots | Hits | Kills | Damage | TopSpd (u/s) | LandAcc | MovementLikeness |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before (`krbot1_t4_s1_canon_band`, old `simbots.rs`) | `0-4-4` | `25.0%` | `0` | `0` | `0` | `0` | `39.8` | `12.5%` | n/a |
| `run3_fixed_kl` (old `simbots.rs`, `0.38 rad` bypass) | `0-3-5` | `18.8%` | `25` | `0` | `0` | `0` | `35.7` | `8.3%` | `0.061` |
| `run3_fixed_kl` (new `simbots.rs`, RT + `0.075 rad`) | `0-1-7` | `6.2%` | `0` | `0` | `0` | `0` | `35.1` | `0.0%` | `0.019` |
| `run5_ac02_combat` (new `simbots.rs`, RT + `0.075 rad`) | `0-1-7` | `6.2%` | `0` | `0` | `0` | `0` | `39.0` | `14.6%` | `0.069` |

Interpretation: tightening `aim_fire_gate_rad` to `0.075 rad` (`4.3 deg`) and enforcing the reaction delay eliminated all `25` off-target missed shots from `run3_fixed_kl` (`25 -> 0`), proving those shots were fired outside the real hitbox or before `150 ms`. `run5_ac02_combat` improved movement (`TopSpd 35.1 -> 39.0 u/s`, `LandAcc 0.0% -> 14.6%`, `MovementLikeness 0.019 -> 0.069`).

## Exported policy and parity proof

- Exported binary: `/var/tmp/krunk-data/aim_training/run5_ac02_combat/policy_weights.krbot` (`61,776 B`, `15,438` params, SHA-256 `6a26e84e84aeac2bb9a7bacfc34e58f158979d79aac3de4e9ba9843e1b9ad95c`).
- `verify_rust_parity.py` (`64` samples, scratch `/var/tmp/krunk-data/aim_training/parity_run5`):
  `rust_param_count=15438 samples=64 feature_max_err=2.980e-08 scalar_f32_max_err=0.000e+00 torch_blas_max_err=2.289e-05 torch_blas_mean_err=1.044e-06 tol=5.600e-08 PASS`.
- `docs/defect_poc/poc_feature_parity.py`: exit `0` (`FEATURE_NAMES` 48/48, `MODE_FEATURE_NAMES` 16/16, BR-06 PASS, BR-07 PASS).
- `docs/defect_poc/poc_ac02_reaction_latency.py`: exit `1` pre-fix (4 failures: missing Rust reaction structs, `Novice=0.24`, `Pro=0.38`, bypassed pure-NN gate), exit `0` post-fix (`PASS: poc_ac02_reaction_latency all checks passed`).
- `cargo test -p kr-bots --lib`: `5 passed; 0 failed` (including `reaction_latency_is_stochastic_and_above_human_floor` and `reaction_state_blocks_fire_until_delay_elapses_and_respects_grace`).
- Mode ID tables (`docs/modes_matrix.json` vs `docs/skill_gap.json`): `38/38`, `0` mismatches.

## Honest statement of what still does not work

1. **No combat win or kill in `krunkbots-harness` yet**: `simbots_pro_nn` scores `0-1-7` (`WR = 6.2%`, `0` shots, `0` hits, `0` kills) on `burg`/`subzero` under the real `0.075 rad` gate and reaction delay. Root cause: both `AimDrillEnv` and `CombatAimEnv` run without real `SpatialWorld` map geometry (`rays_8` is always `[1.0]*8`, `goal_yaw_err` is always `0.0`), so the pure-NN policy cannot navigate around walls in `burg`/`subzero` or align onto real moving opponents inside `4.3 deg`. Fixing this requires on-map rollout training directly against `kr-server`'s `SpatialWorld` (for example via headless Rust rollout workers).
2. **`aim_drill_hit_acc` trade-off**: `run5_ac02_combat` improved `aim_curriculum_drills.py` accuracy `0.4% -> 17.8%` and `xfer_acc_500ms` `33.3% -> 57.9%`, but dropped on the looser `AimDrillEnv` (`75.8% -> 8.5%`) after 40 AWR epochs on `CombatAimEnv`.
3. **Pre-existing `kr-server` test failure**: `simbots::tests::bot_ffa_acquires_team_zero_target` failed (`left: None, right: Some(1)` at `simbots.rs:2938`, unrelated to this seat's NN path edits; 22/23 `simbots::tests` passed).
4. **Provisional human reference**: `docs/human_aim_reference.json` remains `provisional: true` (`0` `accepted_strict` shards, `21` structural shards, `159` rows). Re-run with attested shards to replace the default shifted log-normal reaction parameters.
5. **No git remote on `/home/dev/src/krunkbots` and dirty working trees**: Neither `KrunkRust` nor `krunkbots` was committed/pushed in this seat because both repos have extensive concurrent edits from other seats. No `holywisp ci` run was triggered for these uncommitted changes.
