# KrunkNative aim training implementation and verification

Date: 2026-12-24
Author seat: KrunkNative aim training implementation seat
Implementation: `/home/dev/src/krunkbots/python/aim_trainer.py` (distinct filename; does not touch `aim_drills.py`, `aim_curriculum_drills.py`, `aim_models.py`, or `aim_bench.py`)
PoC: `/home/dev/src/krunkbots/docs/defect_poc/poc_aim_training.py`
Trainer fix: `/home/dev/src/krunkbots/python/trainer.py:958-959`
Artifacts directory: `/var/tmp/krunk-data/aim_training/` (0 bytes added to `/home/dev/.cache/krunkbots`)

## Runtime scope and `aim_fire_gate_rad` root cause

Trained `.krbot` policies land in the Rust path (`KrunkRust/engine/kr-bots`, `KrunkRust/engine/kr-server/src/simbots.rs`, and `krunkbots-harness --weights <path.krbot>`). The live C11 server (`/home/dev/src/KrunkNative/shared/src/bots.c` and `shared/src/bot_sense.c`, owned by Live Aim Behavior seat `76bdb6e0`) does not load `.krbot` neural weights and was not modified by this seat.

Exact location of `aim_fire_gate_rad` in `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs`:

- Struct field definition: line `257` (`pub aim_fire_gate_rad: f64`).
- Hardcoded tier constants in `BotSkillTier::profile()`:
  - `Novice`: line `291` (`aim_fire_gate_rad: 0.24`, 13.8 deg)
  - `Casual`: line `310` (`aim_fire_gate_rad: 0.32`, 18.3 deg)
  - `Skilled`: line `329` (`aim_fire_gate_rad: 0.36`, 20.6 deg)
  - `Pro`: line `348` (`aim_fire_gate_rad: 0.38`, 21.8 deg)
- Consumption in the blended `Engage` branch: lines `2530-2534`:
  `let aim_gate = if burst_pause { profile.aim_fire_gate_rad * 0.6 } else { profile.aim_fire_gate_rad };`
  `can_shoot = agent.fire_cooldown_s <= 0.0 && yaw_err < aim_gate;`

Classification: `aim_fire_gate_rad` is a hardcoded policy constant (fire heuristic threshold) in `BotSkillTier::profile()`, not a neural network output or action mask. In the pure-NN branch (`simbots.rs:2276`), `p_fire = flags.shoot && decision.fire && agent.fire_cooldown_s <= 0.0` bypasses it. Because `Pro` has the widest gate (`0.38 rad` = `21.8 deg` against a `3.1 to 5.6 deg` hitbox half-angle), `simbots_pro_nn` fires before entering the hitbox (`d2_flick_static` `first_shot_acc = 0.00%` in `docs/aim_benchmark.md`). Tightening that gate in `simbots.rs` is a parameter change separate from training.

In parallel, `python/trainer.py:958-959` previously contained a zero-penalty firing deadzone between `0.14 rad` and `0.35 rad` (`elif abs(eyaw_err) > 0.35: combat_reward -= 0.08`). This seat changed lines `958-959` to:

```python
elif (not enemy_los) or abs(eyaw_err) > 0.14 or abs(epitch_err) > 0.14:
    combat_reward -= 0.16
```

## Feature parity and human reference alignment

- `FEATURE_NAMES` (48 entries) and `MODE_FEATURE_NAMES` (16 entries) order is unchanged.
- `python/aim_trainer.py` imports `build_feature_vector`, `KrBotPolicyNet`, `export_krbot1_binary`, `export_krbot1_json`, `sha256_file`, and `wrap_pi` directly from `python/trainer.py`.
- `docs/defect_poc/poc_feature_parity.py` exits `0` (`48/48` and `16/16` exact order match, BR-06 and BR-07 PASS).
- Provisional human aim reference: `docs/human_aim_reference.json` (SHA-256 `e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3`, `provisional: true`, `0` `accepted_strict` shards, `21` structural shards, `159` rows). All reward weights and target cones are parameterized in `AimRewardWeights` and `AimStage` so they can be re-measured when HMAC-SHA256 verified shards arrive.
- Metric names in `aim_trainer.py` use the `aim_drill_*` prefix alongside `first_shot_acc`, `acc_500ms`, and `transfer_ms` aligned with `docs/aim_benchmark.md`. Cross-seat verification also ran `python/aim_curriculum_drills.py` (Aim Metrics Spec v1.0.0) directly.
- Target band from live production measurement (`edge 172.16.5.10`, 505.1 s across 5 maps/4 modes): Subzero FFA `38.3%`, Burg KC `53.8%`, Shipment Dom `40.5%`, Littletown CTF r1 `56.7%` / r2 `26.0%`, Sandstorm Dom `27.8%` (human-plausible hit band roughly `26% to 54%`).

## Aim drill environment (`AimDrillEnv`)

File: `/home/dev/src/krunkbots/python/aim_trainer.py`

- Deterministic PRNG seeding (`reset(rng)` and `step(act, rng=rng)`).
- Exposes the exact 48-element observation vector matching `engine/kr-bots/src/features.rs::FEATURE_NAMES`.
- Target lifecycle: spawn -> appear delay (`appear_delay_s`) -> horizontal strafe with direction reversals (`reversal_min_s..reversal_max_s`) and optional vertical bob (`vertical_bob_amp`) -> damage (`28.0` per hit, `100.0` HP) -> death and respawn (or timeout respawn at `target_lifetime_s`).
- Weapon mechanics: `dt = 1/30 s`, `ammo = 30`, `fire_cooldown_s = 0.10 s`, `reload_duration_s = 1.20 s`, `max_dyaw = 0.35 rad/tick`, `max_dpitch = 0.15 rad/tick`.
- Human-paced BC warmup demonstrations use `human_reaction_s = 0.16 s` and `human_ang_noise_rad = 0.022 rad` so the warmup does not imitate zero-latency aimbot lock.

## Decomposable aim reward (`AimRewardWeights`)

Every step returns `info["reward_breakdown"]` with exact additive sum equal to the step reward (`abs(sum(components) - total) <= 1e-6`, verified in `poc_aim_training.py`):

| Component | Default weight | Rule |
| --- | ---: | --- |
| `progress` | `2.40` | Rewards `clamp(prev_ang_err - curr_ang_err, -0.5, 0.5)` while target is visible. |
| `overshoot` | `1.60` | Penalizes yaw or pitch zero-crossing past the target (`abs(err) > 0.02 rad`). |
| `acquire_time` | `0.25` | Per-tick penalty `-0.25 * dt` while visible target has not yet been acquired inside `hit_cone_rad`. |
| `tracking` | `0.20` | Rewards `max(0, cos(yaw_err)) * max(0, cos(pitch_err))` within `2 * hit_cone_rad`. |
| `fire_align` | `+0.90` hit, `+2.50` kill, `-0.22` bad fire | Rewards aligned hits and kills; penalizes firing off-target or outside LOS (`-0.22` outside `bad_fire_cone_rad`, `-0.088` between `hit_cone_rad` and `bad_fire_cone_rad`). |
| `anti_hack_center` | `0.18` | Penalizes sustained robotic lock (`ang_err < 0.008 rad` for `>= 4` consecutive ticks on a moving target). |
| `anti_hack_spam` | `0.25` | Penalizes firing while reloading/empty (`-0.125`) or `>= 5` consecutive off-target firing ticks (`-0.25`). |
| `reload_bonus` | `0.20` | Rewards requesting reload at `ammo == 0`. |

## Curriculum stages (`AIM_CURRICULUM_STAGES`)

| Stage | Name | Dist (u) | Speed (u/s) | Yaw off (rad) | Pitch off (rad) | Appear delay (s) | Hit cone (rad) | Bad-fire cone (rad) | Vertical bob (u) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `static_close` | 35-55 | 0-0 | 0.35 | 0.10 | 0.14 | 0.100 | 0.140 | 0.0 |
| 1 | `slow_mid` | 50-80 | 10-20 | 0.65 | 0.18 | 0.16 | 0.090 | 0.130 | 0.0 |
| 2 | `strafe_mid_fast` | 65-105 | 22-38 | 0.95 | 0.25 | 0.18 | 0.085 | 0.120 | 0.6 |
| 3 | `strafe_far_fast` | 85-135 | 32-52 | 1.25 | 0.32 | 0.20 | 0.075 | 0.110 | 1.2 |

## Training runs and GPU/Colab note

For the 15,438-param KRBOT1 MLP (`48 -> 128 -> 64 -> 14`), CPU training completes in 50.52 s on devbox (`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, 4 PyTorch threads, well under 4 GiB RAM). Colab GPU scale was not needed for this run; no Colab run was started or claimed. The existing Colab bundle remains at `colab/bootstrap_single_cell.py` (`44,247 B`) and `colab/krunkbots_train.ipynb` (`49,035 B`) for multi-seed full-scale sweeps.

### Run history (all initialized from `/home/dev/.cache/krunkbots/outputs/krbot1_t4_s1_canon_band/policy_weights.krbot`, seed `20261224`, eval seed `991100`, `12` eval episodes/stage = `48` total, horizon `180`)

1. **Run 1 (`task-72`, wide cones, unweighted BCE, full KL tether)**: `ang_err` improved `0.8562 -> 0.1982 rad`, `track` improved `2.7% -> 32.1%`, `rew` improved `-0.09 -> +28.29`, but `hit_acc` stayed `0.0%` and export hit a `TypeError` on `export_krbot1_json` keyword arguments.
2. **Run 2 (`run2_tight_gate`, tight cones, `pos_weight=[6, 2]`, full KL tether `kl_coef=0.05`)**: `ang_err` improved `0.8593 -> 0.0987 rad` (-88.5%), `track` improved `1.1% -> 66.7%` (+65.6 pp), `rew` improved `-2.31 -> +31.77`, `anti_hack_center` triggered (`-0.105/ep`), but `hit_acc` stayed `0.0%`. Diagnosis: on-target raw fire logit was `-8.003` (`prob=0.00033`) because the full-head KL tether pulled `fire` back toward the bhop-only anchor.
3. **Run 3 (`run3_fixed_kl`, tight cones, `pos_weight=[6, 2]`, locomotion-only KL tether `kl_coef=0.15`, 24 BC warmup epochs + 40 PPO epochs = 320 PPO episodes, wall `50.52 s`)**: succeeded in learning both aiming and tight-gate firing. Exported to `/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot` (`61,776 B`, SHA-256 `7731c33ca2157078`).

### Run 3 before and after (same drill set, same seed `991100`, 48 eval episodes + 40 transfer probe episodes)

| Checkpoint | `aim_drill_hit_acc` | `aim_drill_mean_ang_err_rad` | `aim_drill_tracking_rate` | `aim_drill_kills_per_ep` | `aim_drill_mean_reward` | `xfer_fs` | `xfer_500` | `xfer_ms` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before (`krbot1_t4_s1_canon_band`) | `0.0%` | `0.8593` | `1.1%` | `0.00` | `-2.31` | `0.0%` | `0.0%` | `2500.0` |
| Post-BC (24 epochs) | `25.2%` | `0.1489` | `23.0%` | `1.52` | `27.35` | `0.0%` | `26.2%` | `598.3` |
| Stage 0 eval (`static_close`, 80 ep) | `85.4%` | `0.1055` | `54.3%` | `3.75` | `55.84` | n/a | n/a | n/a |
| Stage 1 eval (`slow_mid`, 160 ep) | `73.6%` | `0.1143` | `62.0%` | `5.08` | `59.30` | n/a | n/a | n/a |
| Stage 2 eval (`strafe_mid_fast`, 240 ep) | `59.2%` | `0.1197` | `52.3%` | `3.17` | `49.14` | n/a | n/a | n/a |
| Stage 3 eval (`strafe_far_fast`, 320 ep) | `58.0%` | `0.1422` | `41.6%` | `2.17` | `43.30` | n/a | n/a | n/a |
| After (aggregate, 320 ep) | `75.8%` | `0.1055` | `64.7%` | `3.69` | `54.26` | `37.5%` | `34.0%` | `1552.5` |
| Delta (after - before) | `+75.8 pp` | `-0.7538 (-87.7%)` | `+63.6 pp` | `+3.69` | `+56.57` | `+37.5 pp` | `+34.0 pp` | `-947.5` |

Run 3 aggregate counts: `1,014` shots, `769` hits, `177` kills, `aim_drill_bad_fire_rate = 0.2416`, `aim_drill_mean_tta_s = 0.2824 s`, `aim_drill_overshoot_rate = 0.00013`. Transfer probe counts: `40` first shots (`37.5%`), `53` shots within 500 ms (`34.0%`).

Note on live calibration: `75.8%` on the isolated drill (with no weapon spread or map occlusion) is above the `26% to 54%` live human-plausible hit band; on the tighter `aim_curriculum_drills.py` suite below, it scores `0.4%` with recoil and tighter hitboxes enabled. Both extremes show that the next step is training directly on the real `aim_curriculum_drills.py` physics with recoil and weapon spread, plus tightening `aim_fire_gate_rad` in `simbots.rs`.

### Run 3 reward decomposition (mean per episode across 48 eval episodes)

| Component | Before | After | Delta |
| --- | ---: | ---: | ---: |
| `progress` | `-2.5177` | `+4.0535` | `+6.5712` |
| `overshoot` | `0.0000` | `-0.0008` | `-0.0008` |
| `acquire_time` | `-1.2253` | `-0.2837` | `+0.9417` |
| `tracking` | `+1.4294` | `+28.0574` | `+26.6280` |
| `fire_align` | `0.0000` | `+22.9271` | `+22.9271` |
| `anti_hack_center` | `0.0000` | `-0.0638` | `-0.0638` |
| `anti_hack_spam` | `0.0000` | `-0.4297` | `-0.4297` |
| `reload_bonus` | `0.0000` | `0.0000` | `0.0000` |
| `total` | `-2.3137` | `+54.2600` | `+56.5737` |

## Cross-seat `aim_curriculum_drills.py` (v1.0.0) check

Command: `python3 /home/dev/src/krunkbots/python/aim_curriculum_drills.py --agents default_tactical <before.krbot> <run3.krbot> --seed 20261224 --trials 20 --json-out /var/tmp/krunk-data/aim_training/run3_aim_curriculum_drills.json`

| Agent | Acc% | AcqMs | FlkMs | TrkRMS (deg) | ReactMs | PkPit (deg/s) | RecDeg | PreDeg | XferMs | AC Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `default_tactical_nn` | `35.9` | `784.7` | `433.3` | `3.2` | `33.3` | `137.5` | `1.2` | `31.2` | `666.7` | FAIL (`AC-02`) |
| `krbot1_t4_s1_canon_band` (before) | `0.0` | `n/a` | `n/a` | `42.8` | `n/a` | `17.4` | `n/a` | `35.7` | `n/a` | PASS |
| `run3_fixed_kl` (after) | `0.4` | `145.2` | `n/a` | `12.5` | `33.3` | `43.7` | `0.7` | `12.2` | `n/a` | FAIL (`AC-02`) |

Real improvements on the independent suite: `TrkRMS` dropped `42.8 -> 12.5 deg` (-70.8%), `PreDeg` dropped `35.7 -> 12.2 deg` (-65.8%), `AcqMs` became measurable at `145.2 ms` (down from unacquired `n/a`), and `RecDeg` reached `0.7 deg`.

Honest failure on the independent suite: `run3_fixed_kl` fails `AC-02` (`ac02_reaction_latency_floor`: measured `33.33 ms`, required `>= 150.0 ms`) because the MLP reacts immediately on the first visible tick at inference time without a runtime reaction buffer. It passes `AC-01` (`0.0 rad`), `AC-03` (`135.7 deg/s <= 900.0`), `AC-04` (`43.7 deg/s <= 600.0`), and `AC-05` (`12.5 deg >= 0.35`).

## Combat gate delta (`krunkbots-harness`)

Command slice: `--train-maps burg --heldout-maps subzero --seeds 101 --ticks 900 --agents simbots_pro_nn,cs2_proxy_hard,cs2_proxy_expert --no-archive` (`n = 8` rounds per agent, side-swapped).

| Metric (`simbots_pro_nn`) | Before (`krbot1_t4_s1_canon_band`) | After (`run3_fixed_kl`) | Delta |
| --- | ---: | ---: | ---: |
| `W-D-L` | `0-4-4` | `0-3-5` | `-1` draw, `+1` loss |
| `WinRate` | `25.0%` | `18.8%` | `-6.2 pp` |
| `shots_fired` | `0` | `25` | `+25` |
| `shots_hit` | `0` | `0` | `0` |
| `aim_accuracy` | `0.0%` | `0.0%` | `0.0 pp` |
| `kills` | `0` | `0` | `0` |
| `damage_per_round` | `0.0` | `0.0` | `0.0` |
| `top_speed_ups` | `39.79` | `35.69` | `-4.10` |
| `landing_accuracy` | `12.5%` | `8.3%` | `-4.2 pp` |
| `imperfection_rate` | `87.5%` | `98.2%` | `+10.7 pp` |

Honest verdict: isolated aim training improved drill tracking, acquisition, and firing, and caused `simbots_pro_nn` to start firing (`0 -> 25` shots), but it did not produce a combat win yet and regressed `top_speed_ups` by `-4.10 u/s` and `WinRate` by `-6.2 pp`. Both checkpoints start from a synthetic bhop-only policy with zero map navigation combat training, and `simbots.rs` still holds `aim_fire_gate_rad = 0.38 rad`.

## Export and parity proof

- Exported binary: `/var/tmp/krunk-data/aim_training/run3_fixed_kl/policy_weights.krbot` (`61,776 B`, SHA-256 `7731c33ca2157078`).
- `verify_rust_parity.py` on `run3_fixed_kl/policy_weights.json` (64 samples, scratch dir `/var/tmp/krunk-data/aim_training/parity_scratch`):
  `rust_param_count=15438 samples=64 feature_max_err=2.980e-08 scalar_f32_max_err=0.000e+00 torch_blas_max_err=2.289e-05 torch_blas_mean_err=1.025e-06 tol=5.600e-08 PASS`
- `poc_feature_parity.py`: exit `0` (`FEATURE_NAMES` 48/48 exact order, `MODE_FEATURE_NAMES` 16/16 exact order, BR-06 PASS, BR-07 PASS).
- `poc_aim_training.py`: exit `1` pre-change (`No module named 'aim_trainer'`), exit `0` post-change (`8/8` checks PASS).
- Mode ID tables (`docs/modes_matrix.json` vs `docs/skill_gap.json`): `38/38`, `0` mismatches.

## Files created and changed

- Created `/home/dev/src/krunkbots/python/aim_trainer.py`
- Created `/home/dev/src/krunkbots/docs/defect_poc/poc_aim_training.py`
- Created `/home/dev/src/krunkbots/docs/aim_training.md` (this file)
- Modified `/home/dev/src/krunkbots/python/trainer.py` (lines `958-959` only: closed `0.14 to 0.35 rad` zero-penalty firing deadzone)
- Outputs written to `/var/tmp/krunk-data/aim_training/` (`run2_tight_gate/`, `run3_fixed_kl/`, `run3_aim_curriculum_drills.json`, `gate_before.{json,md}`, `gate_after.{json,md}`, `parity_scratch/`)
