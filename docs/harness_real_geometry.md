# Real SpatialWorld geometry bridge for the KrunkNative harness

Date: 2026-12-24
Seat: KrunkNative harness geometry seat
Repos: `/home/dev/src/krunkbots` (new bridge files and PoC), `/home/dev/src/KrunkRust` (read-only). `/home/dev/src/KrunkNative` (C11 tree) was not modified.

## Geometry source and bridge design

The Python training/evaluation environments (`AimDrillEnv` in `python/aim_trainer.py` and `CombatAimEnv` in `python/aim_reaction_combat.py`) previously ran in an empty world with `rays_8 = [1.0] * 8`, zero colliders, zero line-of-sight occlusion, and `goal_yaw_err = 0.0`.

To supply real geometry without re-implementing `kr-assets` prefab expansion in Python and without touching files owned by other seats, this seat added:

- `harness/src/bin/export_map_geometry.rs`: loads each official map directly through `kr_server::sim::SpatialWorld::load_map(slug)` and exports every `WorldCollider` (including rotated OBB angles and cylinder flags), collidable `MapRamp`, `spawn`, `spawn_meta`, `ObjectiveZone`, `death_y`, the Rust ground-truth `spawn_los_matrix` (`kr_server::simbots::has_line_of_sight`), and deterministic A* + string-pulled `nav_samples` (`kr_server::simbots::find_nav_path`) to `/var/tmp/krunk-data/map_geometry/<slug>.json` plus `index.json`.
- `harness/map_geometry_loader.py`: loads those exported JSON files (`RealMapWorld`), ports `ray_aabb_hitscan` and `ray_collider_hitscan` (rotated OBB and AABB), implements `has_line_of_sight`, `cast_rays_8`, `is_blocked_horizontally`, `move_with_collision`, and `sample_spawn_pair`. Fails closed (`ValueError`) if a world has zero colliders or fewer than two spawns.
- `harness/real_world_envs.py`: wraps `AimDrillEnv` (`RealMapAimDrillEnv`) and `CombatAimEnv` (`RealMapCombatAimEnv`) on top of `RealMapWorld`, preserving the canonical 48-element `KRBOT1` observation vector (`trainer.build_feature_vector`) while using real spawns, real `rays_8`, real wall-blocked LOS, real objective `goal_dist`/`goal_yaw_err`, and real horizontal wall collision.
- `harness/eval_real_geometry_aim.py`: evaluates `run3_fixed_kl` and `run5_ac02_combat` across all exported official maps in both real-geometry Python environments.
- `docs/defect_poc/poc_harness_real_geometry.py`: proof-of-real-world gate verifying geometry counts, exact Rust-to-Python LOS parity, non-empty Rust nav paths, non-trivial `rays_8`, and empty-world rejection.

No existing files (`python/aim_trainer.py`, `python/aim_models.py`, `python/aim_drills.py`, `python/aim_bench.py`, `python/aim_curriculum_drills.py`, `python/aim_reaction_combat.py`, `python/objective_contribution_gate.py`, `python/release_gate.py`, `kr-server/src/simbots.rs`, `kr-server/src/human_trace.rs`) were modified.

## Official map and mode coverage

Note on map list: `ashburn` is an edge server host prefix (`ashburn-<n>.krunk.io`, Virginia), not a map under `KrunkNative/assets/maps/official/00..46`. All 7 core official arena maps from `kr-assets` (`00_burg` through `06_freight`) were exported:

| Map (`slug`) | `map_index` | Colliders (rot / cyl) | Ramps | Spawns | Objectives | Open spawn LOS pairs | Rust-Py LOS mismatches | Rust nav samples OK | Spawns hitting walls on `rays_8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `burg` | 0 | 327 (4 / 1) | 19 | 9 | 4 | 2 / 36 (5.6%) | 0 | 15 / 15 | 9 / 9 |
| `littletown` | 1 | 431 (2 / 6) | 3 | 10 | 3 | 1 / 45 (2.2%) | 0 | 15 / 15 | 10 / 10 |
| `sandstorm` | 2 | 290 (6 / 0) | 13 | 9 | 4 | 2 / 36 (5.6%) | 0 | 15 / 15 | 9 / 9 |
| `subzero` | 3 | 265 (1 / 0) | 14 | 12 | 4 | 4 / 66 (6.1%) | 0 | 15 / 15 | 12 / 12 |
| `undergrowth` | 4 | 657 (3 / 0) | 6 | 10 | 4 | 1 / 45 (2.2%) | 0 | 15 / 15 | 10 / 10 |
| `shipment` | 5 | 211 (5 / 0) | 9 | 7 | 4 | 0 / 21 (0.0%) | 0 | 15 / 15 | 7 / 7 |
| `freight` | 6 | 456 (1 / 12) | 10 | 11 | 4 | 2 / 55 (3.6%) | 0 | 15 / 15 | 11 / 11 |

On `shipment`, direct spawn-to-spawn LOS is `0/21` because shipping containers block every raw spawn pair; nav connectivity is still `15/15` and every spawn hits real walls on `rays_8` (`7/7`).

Mode metadata in `harness/map_geometry_loader.py` (`OFFICIAL_MODES`) covers `ffa`, `tdm`, `point` (Hardpoint / Objective), `dom` (Domination), `kc` (Kill Confirmed), and `ctf` (Capture the Flag). Note that `krunkbots-harness` currently runs the `ffa_1v1_analogue` combat mode.

## Proof that the environment is real

Command: `/home/dev/.venvs/krunkbots/bin/python docs/defect_poc/poc_harness_real_geometry.py`
Result: exit `0`, `PASS: poc_harness_real_geometry all checks passed`.

- Total spawn pairs verified against Rust `SpatialWorld::has_line_of_sight`: `304`, mismatches: `0`.
- Total Rust `find_nav_path` samples across all 7 maps: `105/105` non-empty.
- Every spawn across all 7 maps (`68/68`) hit real wall geometry within `150.0 u` on `rays_8`.
- `RealMapAimDrillEnv`: `drill_ray_hits = 40/40`, `drill_los = 27/40`.
- `RealMapCombatAimEnv`: `combat_ray_hits = 40/40`, `combat_los = 30/40`.
- Negative guard: passing 0 colliders and 0 spawns raised `ValueError`.

## Real-geometry Rust combat harness (`krunkbots-harness`)

Binary: `/var/tmp/krunk-data/krunk-aimac02-target/release/krunkbots-harness` (already built against real `SpatialWorld::load_map`, with AC-02 reaction latency and `0.075 rad` Pro fire gate).

Maps: train `burg,littletown,sandstorm`, heldout `subzero,undergrowth,freight`. Ticks: `900`. Side-swapped paired episodes.

| Run | Maps / Seeds | `n` (total `simbots_pro_nn` ep) | W-D-L vs `hard` | W-D-L vs `expert` | Total Shots | Total Hits | Total Kills | Opp Kills | Contact Episodes | TopSpd mean (max) u/s | LandAcc | MovementLikeness |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `run3_fixed_kl` (prior) | `burg,subzero` / `101` | 8 | n/a (combined `0-1-7`) | n/a (`6.2%` WR) | 0 | 0 | 0 | 10 | n/a | n/a | 0.0% | 0.019 |
| `run5_ac02_combat` (prior) | `burg,subzero` / `101` | 8 | n/a (combined `0-1-7`) | n/a (`6.2%` WR) | 0 | 0 | 0 | 12 | n/a | n/a | 14.6% | 0.069 |
| `run3_fixed_kl` (this run) | 6 maps / `101,202,303` | 72 | `0-9-27` (`12.5%` WR) | `0-6-30` (`8.3%` WR) | 0 | 0 | 0 | 76 | 60 / 72 (83.3%) | 35.8 (47.8) | 0.0% | 0.0287 |
| `run5_ac02_combat` (this run) | 6 maps / `101,202,303` | 72 | `0-10-26` (`13.9%` WR) | `0-5-31` (`6.9%` WR) | 0 | 0 | 0 | 77 | 58 / 72 (80.6%) | 36.9 (56.4) | 6.0% | 0.0291 |

Paired kill differences at `n=36` per opponent (`run5_ac02_combat`):

- vs `cs2_proxy_hard`: `0` vs `34` kills, diff `-0.94 [-1.19, -0.70]`, `t p = 2.54e-9`, `d_z = -1.32`, `sign p = 2.98e-8`.
- vs `cs2_proxy_expert`: `0` vs `43` kills, diff `-1.19 [-1.42, -0.97]`, `t p = 1.33e-12`, `d_z = -1.79`, `sign p = 9.31e-10`.

## Real-geometry Python aim evaluation

Command: `/home/dev/.venvs/krunkbots/bin/python harness/eval_real_geometry_aim.py`
Seed: `20261224` (`RealMapAimDrillEnv`: `84` ep, `180` ticks) and `20262224` (`RealMapCombatAimEnv`: `84` ep, `240` ticks, `HumanReactionConfig`, `0.075 rad` Pro fire gate). Output: `/var/tmp/krunk-data/map_geometry/real_geom_aim_eval.json`.

| Policy | Env | Shots | Hits | Hit Acc | Kills | Mean Ang Err (rad) | Bad Fires | Wall Hits | LOS Tick % | Mean `rays_8` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `run3_fixed_kl` | `RealMapAimDrillEnv` | 165 | 4 | 2.42% | 0 | 1.3573 | n/a | n/a | 64.29% | 0.3391 |
| `run5_ac02_combat` | `RealMapAimDrillEnv` | 422 | 5 | 1.18% | 0 | 1.8654 | n/a | n/a | 64.29% | 0.3421 |
| `run3_fixed_kl` | `RealMapCombatAimEnv` | 4 | 3 | 75.00% | 0 | n/a | 1 | 9,923 | 46.86% | 0.3876 |
| `run5_ac02_combat` | `RealMapCombatAimEnv` | 7 | 4 | 57.14% | 0 | n/a | 3 | 6,988 | 49.88% | 0.3767 |

## Honest verdict: the combat win is not here yet

With real `SpatialWorld` geometry, the combat win does **not** arrive: `run5_ac02_combat` scores `0` shots, `0` hits, and `0` kills across `72` episodes on the 6 official maps in `krunkbots-harness` (`13.9%` WR vs `cs2_proxy_hard`, `6.9%` WR vs `cs2_proxy_expert`).

Diagnosis:

1. The bot is NOT failing to find the opponent: it achieves real contact in `58/72` (`80.6%`) episodes.
2. The policy is failing under real-world perception and occlusion: `mean_ray_clearance` on real maps is `0.34 to 0.39` (not `1.00`), and in `RealMapCombatAimEnv` the policies slam into walls `9,923` times (`run3_fixed_kl`) and `6,988` times (`run5_ac02_combat`) across `84` episodes.
3. On `RealMapAimDrillEnv`, the previously contradictory `75.8%` vs `8.5%` empty-world accuracy collapses to `2.42%` (`run3_fixed_kl`) and `1.18%` (`run5_ac02_combat`), with mean angular error `1.36 rad` and `1.87 rad`, confirming that both policies were overfit to empty-box `rays_8 = [1.0]*8` observations.
4. Reaching a real combat win requires training (BC/DAgger/PPO/AWR) directly on real `SpatialWorld` rollouts with wall-avoiding navigation and real raycast observations, not further reward tuning on empty worlds.

## Parity and suite checks

- `verify_rust_parity.py` (`run5_ac02_combat/policy_weights.json`, `64` samples): PASS (`feature_max_err=2.980e-08`, `scalar_f32_max_err=0.000e+00`, `torch_blas_max_err=2.289e-05`, `tol=5.600e-08`).
- `docs/defect_poc/poc_feature_parity.py`: PASS (exit `0`, 48/48 features, 16/16 mode features, BR-06/BR-07 PASS).
- `docs/defect_poc/poc_ac02_reaction_latency.py`: PASS (exit `0`, `unwrapped_react_med=33.3333ms`, `wrapped_react_med=233.3333ms`, `rt_std=28.47ms`, `draws=48`).
- `docs/defect_poc/poc_harness_real_geometry.py`: PASS (exit `0`, 7/7 maps, 0/304 LOS mismatches, 105/105 nav paths non-empty).
- `docs/defect_poc/poc_trainer_math.py`: 14/14 static defect checks (`D1..D15`) printed `[PASS]`; its final end-to-end determinism subprocess (`trainer.py --dataset /tmp/.../syn.jsonl.gz`) exited with code `1` in this environment.
- `cargo test -p kr-bots --lib`: `5 passed; 0 failed`.
- `KrunkNative` C11 bot suite (pre-existing outputs in `/var/tmp/krunk-data/c11_policy_bot*.out`; C11 tree untouched): `bot_move_test`, `bot_objective_test`, `bot_stuck_test`, and `bot_test` ended with `Test OK`.
- `simbots::tests::bot_ffa_acquires_team_zero_target`: known foreign pre-existing failure owned by another seat; untouched and not re-run.

## Limits and repository state

- `/home/dev/src/krunkbots` has no git remote configured, so commits in `krunkbots` cannot be pushed from here and no CI run was triggered on `krunkbots`.
- Only the 6 files created by this seat are staged/committed in `krunkbots` (never `git add -A`, never stashing or touching the 71 pre-existing dirty files from concurrent seats).
