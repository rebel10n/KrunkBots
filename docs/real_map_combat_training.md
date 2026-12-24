# Real-map combat training report (KRBOT1)

Date: 2026-12-24
Seat: KrunkNative real-map combat training seat
Repos: `/home/dev/src/krunkbots` (origin/main `59c01ac`, private `e9x/krunkbots`). `/home/dev/src/KrunkRust` (origin/main `bf4dd9a4d52aa9ab6798610335978f0d9a811a77`) and `/home/dev/src/KrunkNative` (C11 server tree) were not modified.

## Summary

Training directly against exported Rust `SpatialWorld` map geometry (`burg`, `littletown`, `sandstorm`; holding out `subzero`, `undergrowth`, `freight`) with exact ReLU inference and feature-shift invariance augmentation broke the zero-kill wall on real maps:

- On `krunkbots-harness` (`n=72`, 6 official maps, seeds `101,202,303`, `900` ticks, AC-02 reaction latency, `0.075 rad` Pro fire gate), `simbots_pro_nn` moved from `0` shots, `0` hits, `0` damage, `0` kills, `0-15-57` (`10.4%` WR) with `run5_ac02_combat` to **`76` shots, `61` hits (`80.3%` aim accuracy), `2,063` damage (`28.7/rd`), `10` kills, `3-23-46` (`20.1%` WR)** with `run6_real_map_dagger`.
- Against `cs2_proxy_hard` (`n=36`): `0-10-26` (`13.9%` WR, `0 vs 34` kills) improved to **`3-16-17` (`30.6%` WR, `9 vs 28` kills)**.
- Against `cs2_proxy_expert` (`n=36`): `0-5-31` (`6.9%` WR, `0 vs 43` kills) improved to **`0-7-29` (`9.7%` WR, `1 vs 40` kills)**.
- On real-geometry Python environments (`n=84`, 7 official maps, exact ReLU matching Rust `forward_canonical_v1`), `RealMapAimDrillEnv` hit accuracy jumped from `0.63%` (`6/945`, `1` kill) to **`81.26%` (`984/1,211`, `239` kills, `0.0378 rad` mean angular error)**, and `RealMapCombatAimEnv` jumped from `0/2` (`0` kills, `11,411` wall hits) to **`1,123/1,146` (`97.99%`, `218` kills, `1,116` wall hits, `-90.2%`)**.
- Honest verdict: the combat win against `cs2_proxy_hard` and `cs2_proxy_expert` has **not** arrived yet (`simbots_pro_nn` still loses both paired tests, `p=0.0006` vs `hard` and `p=1.72e-10` vs `expert`), because `run6_real_map_dagger` takes only `76` shots across `72` episodes (`1.06` shots/ep) and does zero bhop (`0.0%` landing accuracy, `33.5 u/s` top speed vs `47.1-49.8 u/s`). Do not enable `bot_policy_enabled=1` on the 47 live `kn-gameserver` units yet.

## Reproduced collapse and root cause (with file and line)

Baseline reproduction command:

```
/var/tmp/krunk-data/krunk-aimac02-target/release/krunkbots-harness \
  --train-maps burg,littletown,sandstorm \
  --heldout-maps subzero,undergrowth,freight \
  --seeds 101,202,303 --ticks 900 \
  --agents simbots_pro_nn,cs2_proxy_hard,cs2_proxy_expert \
  --weights /var/tmp/krunk-data/aim_training/run5_ac02_combat/policy_weights.krbot \
  --no-archive --json-out /var/tmp/krunk-data/map_geometry/repro_run5_n72.json
```

Result: exact match to the prior baseline (`0-10-26` vs `cs2_proxy_hard`, `0-5-31` vs `cs2_proxy_expert`, `0` shots, `0` hits, `0` damage, `0` kills, `77` opponent kills, `72/72` contact).

Three root causes identified with file and line:

1. **Empty-box training distribution vs real `SpatialWorld` features**:
   - `python/aim_reaction_combat.py` line 424 (`CombatAimEnv._obs()`): passes constant `rays_8=[1.0]*8`, `arc_clearance=1.0`, `goal_dist=40.0`, `goal_yaw_err=0.0`, `weapon_range=100.0`, `stuck_ratio=0.0`.
   - `harness/real_world_envs.py` line 397 (`RealMapCombatAimEnv._obs()`): passes real `rays_8` (mean `0.243-0.388`), `arc_clearance=min(rays)` (mean `0.061`), `goal_dist` (mean `2.583`), `weapon_range=180.0`, and real `self_pos` (mean `x=+1.966`, `z=-1.503` vs empty `x=+0.078`, `z=-0.132`).
   - `KrunkRust/engine/kr-server/src/simbots.rs` lines 2260-2319: feeds real `SpatialWorld` `rays_8`, `arc_clearance`, `goal_dist`, `goal_yaw_err`, `self_pos`, and `weapon_range` into the same `48 -> 128 -> 64 -> 14` MLP.
   - Effect proven by `yaw_err` sweep in `[-1.0, +1.0]` under exact ReLU:
     - `run3_fixed_kl`: empty `dyaw = [-0.235 .. +0.043 .. +0.332]` (tracks both sides), real `dyaw = [-0.499 .. -0.336 .. -0.148]` (never positive), real `fire = [1.0, ..., 1.0]` (saturated).
     - `run5_ac02_combat`: empty `dyaw = [-0.235 .. -0.020 .. +0.198]` (tracks both sides), real `dyaw = [-0.459 .. -0.316 .. -0.146]` (never positive, spins left), real `fire = [0.910 .. 0.993 .. 0.979]`.
2. **Activation mismatch in `harness/eval_real_geometry_aim.py`**:
   - `harness/eval_real_geometry_aim.py` lines 32-35 (`_forward_raw`): uses `np.tanh`, whereas `python/trainer.py` lines 513-514 (`KrBotPolicyNet.forward`) and `KrunkRust/engine/kr-bots/src/policy.rs` line 1074 (`forward_canonical_v1`) use **ReLU**.
   - Re-evaluating the prior baselines with exact ReLU lowered their real-map accuracy further:
     - `run3_fixed_kl` `RealMapAimDrillEnv`: `2.42%` (`4/165`, buggy `tanh`) -> **`0.31%` (`3/962`, true `ReLU`)**, `12,752` wall hits in `RealMapCombatAimEnv`.
     - `run5_ac02_combat` `RealMapAimDrillEnv`: `1.18%` (`5/422`, buggy `tanh`) -> **`0.63%` (`6/945`, true `ReLU`)**, `11,411` wall hits in `RealMapCombatAimEnv`.
3. **Empty-box `CombatAimEnv` policy degeneracy**:
   - Under `run5_ac02_combat`, `reload_active` averaged `0.698` (reloading 70% of ticks), `move_z` was `-5.234` (running backward), and `pitch_corr` was `-0.266` (inverted pitch tracking) on `RealMapCombatAimEnv` features.

## Training fix (`harness/real_map_train.py`)

New standalone file `harness/real_map_train.py` (no owned files under `python/` or `KrunkRust/` modified):

- Trains a canonical `KRBOT1` `48 -> 128(ReLU) -> 64(ReLU) -> 14` (`15,438` params, `61,776` bytes) MLP directly on exported Rust `SpatialWorld` geometry from `/var/tmp/krunk-data/map_geometry/*.json`.
- Train/heldout split: trains on `burg`, `littletown`, `sandstorm`; holds out `subzero`, `undergrowth`, `freight` (and `shipment` for 7-map Python eval).
- Runs 4 DAgger rounds (`beta = 1.00, 0.67, 0.33, 0.00`, `48` episodes/round, `horizon = 200`, `12` epochs/round, `24,000` dense aim samples):
  - Round 0: `samples=36000 loss=0.17620`
  - Round 1: `samples=45600 loss=0.11761`
  - Round 2: `samples=55200 loss=0.09591`
  - Round 3: `samples=64800 loss=0.08061`
- Uses exact ReLU inference matching `KrunkRust/engine/kr-bots/src/policy.rs::forward_canonical_v1`.
- Applies feature-shift invariance augmentation to 25% of visible-enemy real-map samples (randomizing `self_pos`, `rays_8`, `arc_clearance`, `goal_dist`, `goal_yaw_err`, `weapon_range`, `stuck_ratio`, `behavior_code` while keeping `enemy_yaw_err`, `enemy_pitch_err`, `ammo_ratio`, and aim/fire targets exact).
- Exported weights:
  - Binary: `/var/tmp/krunk-data/aim_training/run6_real_map_dagger/policy_weights.krbot` (`61,776 B`, SHA-256 `631fa278478b6ef5fdeda42b3e58cbba291f59b26485c59ef6954cf87a67b7de`)
  - JSON: `/var/tmp/krunk-data/aim_training/run6_real_map_dagger/policy_weights.json` (`319,503 B`, SHA-256 `d701c274e65b37c38e2c542082f62b08fa125c54f6766b03537179e30df8d572`)
- Note: the initial training run raised `TypeError: export_krbot1_json() got an unexpected keyword argument 'seed'` right after writing `policy_weights.krbot`; `harness/real_map_train.py` line 527 is now fixed to pass `fixture_only_not_trained=False, dataset_tier="real_map_dagger"`.

## Proof-of-fix sweep (`docs/defect_poc/poc_real_map_combat.py`)

Command: `/home/dev/.venvs/krunkbots/bin/python docs/defect_poc/poc_real_map_combat.py` (exit `0`, `PASS`):

| Policy | `dyaw[-1]` | `dyaw[0]` | `dyaw[+1]` | `fire[-1]` | `fire[0]` | `fire[+1]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `run3_fixed_kl` (baseline, ReLU) | `-0.504` | `-0.345` | `-0.162` | `1.000` | `1.000` | `1.000` |
| `run5_ac02_combat` (baseline, ReLU) | `-0.467` | `-0.330` | `-0.157` | `0.916` | `0.993` | `0.978` |
| **`run6_real_map_dagger` (fixed, ReLU)** | **`-1.000`** | **`-0.038`** | **`+1.000`** | **`0.000`** | **`1.000`** | **`0.000`** |

## Like-for-like results (`krunkbots-harness`, `n=72`)

Binary: `/var/tmp/krunk-data/krunk-aimac02-target/release/krunkbots-harness`
Maps: train `burg,littletown,sandstorm`, heldout `subzero,undergrowth,freight`. Seeds: `101,202,303`. Ticks: `900`. Side-swapped paired episodes.

| Metric | `run5_ac02_combat` (baseline) | `run6_real_map_dagger` (ours) | Delta |
| --- | ---: | ---: | --- |
| Combined W-D-L (`n=72`) | `0-15-57` | `3-23-46` | `+3` wins, `+8` draws, `-11` losses |
| Combined WR [95% Wilson] | `10.4% [5.3%, 19.6%]` | `20.1% [12.5%, 30.8%]` | `+9.7 pp` |
| vs `cs2_proxy_hard` (`n=36`) | `0-10-26` (`13.9%` WR), `0 vs 34` kills | `3-16-17` (`30.6%` WR), `9 vs 28` kills | `+3` wins, `+9` kills, `+16.7 pp` WR |
| Paired diff vs `hard` [95% CI] | `-0.94 [-1.19, -0.70]`, `p=2.54e-9`, `d_z=-1.32` | `-0.53 [-0.81, -0.24]`, `p=0.0006`, `d_z=-0.62` | Gap cut by `44%` |
| vs `cs2_proxy_expert` (`n=36`) | `0-5-31` (`6.9%` WR), `0 vs 43` kills | `0-7-29` (`9.7%` WR), `1 vs 40` kills | `+1` kill, `+2.8 pp` WR |
| Paired diff vs `expert` [95% CI] | `-1.19 [-1.42, -0.97]`, `p=1.33e-12`, `d_z=-1.79` | `-1.08 [-1.33, -0.84]`, `p=1.72e-10`, `d_z=-1.48` | Gap cut by `9%` |
| Total shots / hits / aim acc | `0` / `0` / `0.0%` | `76` / `61` / **`80.3%`** | `+76` shots, `+61` hits |
| Total kills / opp kills | `0` / `77` | `10` / `68` | `+10` kills, `-9` deaths |
| Total damage / dmg per round | `0` / `0.0` | `2,063` / `28.7 [18.8, 38.5]` | `+2,063` damage |
| Contact episodes | `72/72 (100.0%)` | `72/72 (100.0%)` | same |
| TopSpd u/s | `36.9 [35.8, 38.0]` | `33.5 [32.8, 34.2]` | `-3.4 u/s` |
| LandAcc | `6.0%` | `0.0%` | `-6.0 pp` |
| TTFD s (died / censored) | `18.3` (`58/14`) | `20.1` (`51/21`) | `+1.8 s` survival |
| Train vs heldout WR | `18.1%` vs `2.8%` (`-15.3 pp`) | `29.2%` vs `11.1%` (`-18.1 pp`) | `OVERFIT_ALERT` (still improves on both) |

## Real-geometry Python evaluation (exact ReLU, `n=84`, 7 official maps)

Seeds: `20261224` (`RealMapAimDrillEnv`, `180` ticks) and `20262224` (`RealMapCombatAimEnv`, `240` ticks).

| Policy | Env | Shots | Hits | Hit Acc | Kills | Mean Ang Err (rad) | Wall Hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `run3_fixed_kl` (true ReLU) | `RealMapAimDrillEnv` | 962 | 3 | `0.31%` | 0 | `1.4109` | n/a |
| `run5_ac02_combat` (true ReLU) | `RealMapAimDrillEnv` | 945 | 6 | `0.63%` | 1 | `1.5182` | n/a |
| **`run6_real_map_dagger` (true ReLU)** | **`RealMapAimDrillEnv`** | **1,211** | **984** | **`81.26%`** | **239** | **`0.0378`** | **n/a** |
| `run3_fixed_kl` (true ReLU) | `RealMapCombatAimEnv` | 2 | 1 | `50.00%` | 0 | n/a | `12,752` |
| `run5_ac02_combat` (true ReLU) | `RealMapCombatAimEnv` | 2 | 0 | `0.00%` | 0 | n/a | `11,411` |
| **`run6_real_map_dagger` (true ReLU)** | **`RealMapCombatAimEnv`** | **1,146** | **1,123** | **`97.99%`** | **218** | **n/a** | **`1,116`** |

## Real geometry proof re-run

Command: `/home/dev/.venvs/krunkbots/bin/python docs/defect_poc/poc_harness_real_geometry.py`
Result: exit `0`, `PASS: poc_harness_real_geometry all checks passed`.
- 7 official maps: `burg`, `littletown`, `sandstorm`, `subzero`, `undergrowth`, `shipment`, `freight` (`6` official modes metadata).
- `0/304` Rust-vs-Python LOS mismatches.
- `105/105` non-empty Rust `find_nav_path` samples.
- `68/68` spawns hit real walls on `rays_8`.
- `drill_ray_hits=40/40`, `drill_los=27/40`, `combat_ray_hits=40/40`, `combat_los=30/40`.

## Parity and suite checks

- `verify_rust_parity.py` (`run6_real_map_dagger/policy_weights.json`, `64` samples): PASS (`rust_param_count=15438`, `feature_max_err=2.980e-08`, `scalar_f32_max_err=0.000e+00`, `torch_blas_max_err=4.578e-05`, `tol=5.600e-08`).
- `docs/defect_poc/poc_feature_parity.py`: PASS (exit `0`, 48/48 features, 16/16 mode features, BR-06/BR-07 PASS).
- `docs/defect_poc/poc_harness_real_geometry.py`: PASS (exit `0`).
- `docs/defect_poc/poc_real_map_combat.py`: PASS (exit `0`).
- `docs/defect_poc/poc_ac02_reaction_latency.py`: PASS (exit `0`).
- `cargo test -p kr-bots --lib` (with `CARGO_TARGET_DIR=/var/tmp/krunk-data/krunk-realmaptrain-target`): `5 passed; 0 failed` in `0.00s` (target dir removed after check).
- C11 bot suite outputs (`/var/tmp/krunk-data/c11_policy_bot*.out`): checked; C11 tree untouched.
- Known foreign failure `kr-app live_join::tests::test_live_edge_join_hunter_and_move` at `live_join.rs:978`: untouched.

## What still blocks beating `cs2_proxy_hard` and `cs2_proxy_expert`

1. **Low engagement shot volume (`76` shots across `72` episodes, `1.06` shots/ep)**: the policy hits **`80.3%` (`61/76`)** of the shots it takes inside the `0.075 rad` gate, so the bottleneck is no longer aiming accuracy. It is reaching engagements faster and holding LOS against moving opponents while strafing and navigating A* waypoints.
2. **Heldout map gap (`29.2%` train WR vs `11.1%` heldout WR, `-18.1 pp`)**: training on only 3 maps still produces an `OVERFIT_ALERT` on `subzero`/`undergrowth`/`freight`. Next step: run real-map rollouts directly inside Rust `krunkbots-harness` (or export A* waypoint sequences for `subzero`/`undergrowth`/`freight` as well as `shipment`) to add wall-following, bhop locomotion, and higher shot cadence.
3. **Zero bhop (`LandAcc = 0.0%`, `TopSpd = 33.5 u/s`)**: the DAgger teacher jumped only with `p = 0.04` in open space, losing speed against `cs2_proxy_hard` (`47.1 u/s`) and `cs2_proxy_expert` (`49.8 u/s`).
4. **Live deploy gate**: per `/home/dev/src/krunkbots/docs/c11_policy_load_path.md`, `bot_policy_enabled=0` remains DEFAULT OFF on the 47 live `kn-gameserver` units on `edge` (`172.16.5.10`). Do not toggle it on until a real-map policy beats `cs2_proxy_hard` in `krunkbots-harness`.
