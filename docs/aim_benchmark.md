# KrunkNative aim drill benchmark

Generated date: 2026-12-24
Base seed: `20261224`
Tick rate: `30 Hz` (`dt = 1/30 s = 33.3333 ms`)
Episodes: `200` per drill per model (`19,200` total episodes across 12 models and 8 drills)
Raw results JSON: `/var/tmp/krunk-data/aim_benchmark_results.json`
Runner: `/home/dev/src/krunkbots/python/aim_bench.py`
Drill suite: `/home/dev/src/krunkbots/python/aim_drills.py`
Model ports: `/home/dev/src/krunkbots/python/aim_models.py`

## Executive verdict

The learned neural policies (`simbots_pro_nn` and `simbots_casual_nn`) have roughly **half the live combat aim accuracy** of the scripted CS2 proxies in the authoritative 30 Hz `krunkbots-harness` (`validation_results.json`, 720 episodes, `krunkrust_commit=ea2fae4`, `krunkbots_commit=9261923`):

- `cs2_proxy_expert`: `aim_acc` mean `73.8%` (pooled `86.2%`, 2,628/3,050 shots), WR `81.0%`
- `cs2_proxy_hard`: `aim_acc` mean `63.9%` (pooled `75.8%`, 1,416/1,867 shots), WR `33.5%`
- `greedy_walk_baseline`: `aim_acc` mean `62.5%` (pooled `73.2%`, 2,055/2,807 shots), WR `65.2%`
- `native_autobhop`: `aim_acc` mean `56.2%` (pooled `68.7%`, 2,142/3,116 shots), WR `67.9%`
- `simbots_pro_nn`: `aim_acc` mean `31.8%` (pooled `45.3%`, 694/1,532 shots), WR `29.0%`
- `simbots_casual_nn`: `aim_acc` mean `31.4%` (pooled `44.1%`, 742/1,683 shots), WR `23.3%`

The isolated 8-drill aim benchmark exposes the exact root cause: **`simbots_pro_nn` scores `0.00%` first-shot accuracy on static flicks (`d2_flick_static`) and `simbots_casual_nn` scores `1.00%`**. Their `aim_fire_gate_rad` (`0.38 rad = 21.8 deg` for Pro, `0.32 rad = 18.3 deg` for Casual in `KrunkRust/engine/kr-server/src/simbots.rs`) allows firing far outside the player hitbox (`PLAYER_RADIUS = 2.45 u`, half-angle `3.1 to 5.6 deg` at `25 to 45 u` range). On top of that, `simbots_casual_nn` scores only `4.25%` at 500 ms on `d8_target_transfer` due to its `0.28 + U(0, 0.16) s` `think()` delay and `0.075 rad` (`4.3 deg`) sinusoidal aim jitter.

## Checksum verification

| File | Observed SHA-256 | Expected prefix / note |
|---|---|---|
| `/home/dev/src/krunkbots/data/reference_scripted_proxy_v1.json` | `91b3c0fab2aedd045a682ddad3190eebff7096aa82de29266ed78913eea35849` | Matches `91b3c0fab2aedd04` |
| `/home/dev/src/krunkbots/docs/skill_gap.json` | `2edb580421d5bdc8c2a51cdaee6ae9275f2c107188dc28d9e46ea0b9f75a8c3b` | Note: `91b3c0fab2aedd04` pins `reference_scripted_proxy_v1.json`, not `skill_gap.json` |
| `/var/tmp/krunk-data/manifest/upload_manifest.jsonl` | `4259cb92e3a8f7514d078954510d545d8fb00398086d5450897b6b3b7d04416c` | Matches `4259cb92` |

## Harness baseline cross-check

From `/home/dev/src/krunkbots/docs/validation_results.json` (`tick_rate_hz=30`, `modes=38`, `episodes=720`, `krunkrust_commit=ea2fae4`, `krunkbots_commit=9261923`):

| Agent | Rounds | Win rate | `aim_acc` mean | `aim_acc` pooled | Shots fired | Shots hit | Pooled K/D |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cs2_proxy_expert` | 240 | 81.0% | 73.8% | 86.2% | 3050 | 2628 | 2.50 |
| `native_autobhop` | 240 | 67.9% | 56.2% | 68.7% | 3116 | 2142 | 1.37 |
| `greedy_walk_baseline` | 240 | 65.2% | 62.5% | 73.2% | 2807 | 2055 | 1.52 |
| `cs2_proxy_hard` | 240 | 33.5% | 63.9% | 75.8% | 1867 | 1416 | 0.56 |
| `simbots_pro_nn` | 240 | 29.0% | 31.8% | 45.3% | 1532 | 694 | 0.35 |
| `simbots_casual_nn` | 240 | 23.3% | 31.4% | 44.1% | 1683 | 742 | 0.27 |

All 6 harness aim numbers match the reference post-D1/D4 numbers to the tenth of a percent.

## Drill definitions

All drills run at `30 Hz` (`dt = 1/30 s`) against KrunkRust `PlayerSim` hitbox geometry (`PLAYER_HEIGHT = 11.0 u`, `PLAYER_EYE_HEIGHT = 9.5 u`, `PLAYER_RADIUS = 2.45 u`, aim point at `0.65 * PLAYER_HEIGHT`, weapon fire cooldown `0.11 s`). Per-episode seed is `base_seed + drill_idx * 100000 + ep`. Controller seed is `base_seed + model_idx * 1000000 + drill_idx * 100000 + ep`.

| Drill ID | Duration | Setup | Skill isolated |
|---|---:|---|---|
| `d1_acquire_rest` | 2.0 s | Static target spawned at `+/-15..90 deg` yaw, `18..60 u` distance, `-2..4 u` elevation; crosshair starts at `(0, 0)` | Initial target acquisition from rest |
| `d2_flick_static` | 2.0 s | Static target at exact `{30, 60, 90, 120} deg` yaw (random sign), `25..45 u` distance | Large-angle flick speed and first-shot hit |
| `d3_track_strafe` | 3.0 s | Target strafes sinusoidally at `16..38 u/s`, frequency `0.55..1.15 Hz`, `22..45 u` distance; starts aligned | Continuous moving-target tracking |
| `d4_reaction_pop` | 2.5 s | Target pops into LOS at `300..1000 ms` at `+/-20..110 deg` yaw, `20..50 u` distance | Reaction latency and post-pop acquisition |
| `d5_speed_overshoot` | 2.5 s | Alternating step targets `(15, -45, 90) deg` at `25..40 u` distance | Angular velocity profile, overshoot, settle time |
| `d6_spray_burst` | 2.5 s | Up to 12 shots on static target (`28..42 u`); recoil adds `0.022 rad` vertical climb per shot, recovers `0.994^dt_ms` | Recoil compensation and burst control |
| `d7_miss_recovery` | 2.0 s | Starts on target; forced `+/-12 deg` yaw kick at `200 ms` | Recovery speed and follow-up accuracy after miss |
| `d8_target_transfer` | 2.5 s | Target 1 at `0 deg` for `350 ms`, switches to Target 2 at `+/-35..85 deg` (`22..44 u`) | Cross-target flick transfer |

## Metric formulas

- `ttfa_ms`: First timestamp `t - t_visible` in ms where `(yaw, pitch)` enters target angular bounding box. Caps at remaining drill duration if never acquired.
- `reaction_latency_ms`: First timestamp `t - t_pop` in ms where `|yaw(t) - yaw_start| >= 1.5 deg`.
- `track_err_mean_deg` and `track_err_p95_deg`: Mean and 95th percentile great-circle angular distance (degrees) between crosshair unit vector and target aim-point unit vector across ticks.
- `ang_speed_mean_dps` and `ang_speed_p95_dps`: Mean and p95 of `|wrap(yaw_t - yaw_{t-1})| / dt_s` in degrees per second.
- `overshoot_ratio`: Maximum overshoot past target angle divided by step span (`d2`, `d5`), or sign-reversal count per second while `err > 1.5 deg` (`d3`).
- `settle_time_ms`: First time after step change when great-circle error stays `<= 2.5 deg`.
- `first_shot_acc`: Hit rate (0..1) of the first shot fired after target appearance/switch.
- `acc_200ms` and `acc_500ms`: Shot hit rate within `[0, 200] ms` and `[0, 500] ms` after `ttfa_ms` (or after kick/switch/first shot where applicable). Separates fast aim from slow aim that eventually lands.
- `spray_acc`: `hits / shots_fired` over the 12-round burst in `d6_spray_burst`.
- `recovery_ms`: Time from forced `12 deg` yaw kick to re-entering the target hitbox (`d7`).
- `transfer_ms`: Time from target switch to entering Target 2's hitbox (`d8`).

## Sanity range check

- `oracle_aimbot`: `100.00%` composite (threshold `>= 90.0%`)
- `random_aimer`: `0.98%` composite (threshold `<= 10.0%`)
- Verdict: `PASS`

The benchmark spans `99.02` percentage points between the upper and lower sanity bounds.

## Composite ranking

Composite score is the unweighted mean across the 7 hit-accuracy drill metrics: `d1.acc_200ms`, `d2.hit_acc`, `d3.track_hit_acc`, `d4.hit_acc`, `d6.spray_acc`, `d7.recovery_hit_acc`, and `d8.acc_500ms`. `n = 200` episodes per drill per model, seed `20261224`.

| Rank | Model | Group | Composite (%) | Weakest skill | Weakest value (%) |
|---:|---|---|---:|---|---:|
| 1 | `oracle_aimbot` | sanity | 100.00 | acquisition | 100.00 |
| 2 | `c11_max` | c11_live_bot | 100.00 | acquisition | 100.00 |
| 3 | `cs2_proxy_expert` | cs2_proxy | 98.93 | transfer | 96.83 |
| 4 | `native_autobhop` | harness_baseline | 95.58 | transfer | 84.83 |
| 5 | `cs2_proxy_hard` | cs2_proxy | 94.28 | transfer | 69.75 |
| 6 | `simbots_pro_nn` | rust_simbots_nn | 92.85 | transfer | 65.08 |
| 7 | `greedy_walk_baseline` | harness_baseline | 90.85 | transfer | 55.58 |
| 8 | `c11_hard` | c11_live_bot | 85.71 | acquisition | 0.00 |
| 9 | `c11_normal` | c11_live_bot | 84.82 | acquisition | 5.00 |
| 10 | `simbots_casual_nn` | rust_simbots_nn | 74.30 | transfer | 4.25 |
| 11 | `c11_easy` | c11_live_bot | 64.36 | acquisition | 9.75 |
| 12 | `random_aimer` | sanity | 0.98 | tracking | 0.37 |

## Full drill results tables

All values are means across `n = 200` seeded episodes per drill.

### `d1_acquire_rest`

| Model | `ttfa_ms` | `first_shot_acc` | `acc_200ms` | `acc_500ms` | `hit_acc` | `err_mean_deg` | `err_p95_deg` | `speed_p95_dps` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_aimbot` | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| `c11_max` | 8.83 | 1.00 | 1.00 | 1.00 | 1.00 | 0.13 | 0.17 | 1.30 |
| `cs2_proxy_expert` | 104.33 | 0.73 | 1.00 | 1.00 | 0.98 | 1.98 | 8.69 | 195.90 |
| `native_autobhop` | 113.83 | 0.17 | 1.00 | 1.00 | 0.93 | 1.74 | 11.31 | 224.44 |
| `cs2_proxy_hard` | 370.33 | 0.72 | 1.00 | 1.00 | 0.97 | 8.50 | 52.40 | 228.33 |
| `simbots_pro_nn` | 235.50 | 0.22 | 1.00 | 1.00 | 0.94 | 5.37 | 49.30 | 158.12 |
| `greedy_walk_baseline` | 170.00 | 0.07 | 1.00 | 1.00 | 0.90 | 2.65 | 20.44 | 204.48 |
| `c11_hard` | 22.83 | 1.00 | 0.00 | 1.00 | 1.00 | 0.86 | 1.19 | 8.95 |
| `c11_normal` | 84.83 | 0.90 | 0.05 | 0.39 | 0.97 | 2.36 | 3.56 | 27.20 |
| `simbots_casual_nn` | 503.00 | 0.02 | 0.90 | 0.80 | 0.70 | 13.14 | 52.40 | 228.44 |
| `c11_easy` | 297.33 | 0.79 | 0.10 | 0.30 | 0.71 | 4.97 | 7.39 | 145.15 |
| `random_aimer` | 1813.50 | 0.00 | 0.04 | 0.02 | 0.01 | 90.22 | 155.06 | 5084.02 |

### `d2_flick_static`

| Model | `ttfa_ms` | `first_shot_acc` | `acc_200ms` | `acc_500ms` | `hit_acc` | `speed_mean_dps` | `speed_p95_dps` | `overshoot_ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_aimbot` | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 37.70 | 0.00 | 0.00 |
| `c11_max` | 16.67 | 1.00 | 1.00 | 1.00 | 1.00 | 37.99 | 1.31 | 0.00 |
| `cs2_proxy_expert` | 153.50 | 0.70 | 1.00 | 1.00 | 0.98 | 38.81 | 325.11 | 0.00 |
| `native_autobhop` | 184.33 | 0.08 | 1.00 | 1.00 | 0.92 | 37.70 | 295.19 | 0.00 |
| `cs2_proxy_hard` | 453.50 | 0.29 | 1.00 | 1.00 | 0.93 | 39.18 | 261.35 | 0.01 |
| `simbots_pro_nn` | 277.00 | 0.00 | 1.00 | 1.00 | 0.92 | 38.77 | 330.44 | 0.02 |
| `greedy_walk_baseline` | 266.67 | 0.17 | 1.00 | 1.00 | 0.91 | 37.70 | 232.22 | 0.00 |
| `c11_hard` | 43.50 | 1.00 | 0.00 | 1.00 | 1.00 | 39.30 | 10.13 | 0.01 |
| `c11_normal` | 59.17 | 0.97 | 0.01 | 0.50 | 0.99 | 42.63 | 232.77 | 0.04 |
| `simbots_casual_nn` | 555.83 | 0.01 | 0.94 | 0.89 | 0.79 | 44.66 | 327.26 | 0.06 |
| `c11_easy` | 281.83 | 0.80 | 0.08 | 0.24 | 0.77 | 45.91 | 352.69 | 0.08 |
| `random_aimer` | 1691.17 | 0.01 | 0.04 | 0.02 | 0.01 | 2680.56 | 5029.09 | 1.85 |

### `d3_track_strafe`

| Model | `err_mean_deg` | `err_p95_deg` | `track_hit_acc` | `first_shot_acc` | `acc_200ms` | `acc_500ms` | `speed_p95_dps` | `overshoot_ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_aimbot` | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 48.12 | 0.00 |
| `c11_max` | 0.07 | 0.16 | 1.00 | 1.00 | 1.00 | 1.00 | 48.11 | 0.00 |
| `cs2_proxy_expert` | 0.08 | 0.26 | 1.00 | 1.00 | 1.00 | 1.00 | 48.46 | 0.00 |
| `native_autobhop` | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 48.12 | 0.00 |
| `cs2_proxy_hard` | 0.70 | 2.97 | 1.00 | 1.00 | 0.00 | 1.00 | 48.89 | 0.12 |
| `simbots_pro_nn` | 0.30 | 1.37 | 1.00 | 1.00 | 0.54 | 1.00 | 48.26 | 0.00 |
| `greedy_walk_baseline` | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 48.12 | 0.00 |
| `c11_hard` | 0.57 | 1.14 | 1.00 | 1.00 | 0.00 | 1.00 | 48.93 | 0.00 |
| `c11_normal` | 1.86 | 3.38 | 1.00 | 0.96 | 0.03 | 0.10 | 53.57 | 0.18 |
| `simbots_casual_nn` | 3.18 | 7.13 | 0.88 | 0.68 | 0.00 | 0.73 | 55.69 | 0.12 |
| `c11_easy` | 4.33 | 7.46 | 0.74 | 0.72 | 0.07 | 0.21 | 64.20 | 0.53 |
| `random_aimer` | 89.85 | 155.98 | 0.00 | 0.01 | 0.04 | 0.02 | 5094.40 | 14.90 |

### `d4_reaction_pop`

| Model | `reaction_latency_ms` | `ttfa_ms` | `first_shot_acc` | `acc_200ms` | `acc_500ms` | `hit_acc` |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_aimbot` | 17.52 | 17.52 | 1.00 | 1.00 | 1.00 | 1.00 |
| `c11_max` | 17.52 | 29.02 | 1.00 | 1.00 | 1.00 | 1.00 |
| `cs2_proxy_expert` | 51.02 | 122.02 | 0.71 | 1.00 | 1.00 | 0.98 |
| `native_autobhop` | 17.52 | 157.86 | 0.10 | 1.00 | 1.00 | 0.92 |
| `cs2_proxy_hard` | 251.19 | 428.86 | 0.34 | 1.00 | 1.00 | 0.93 |
| `simbots_pro_nn` | 164.02 | 294.69 | 0.01 | 1.00 | 1.00 | 0.92 |
| `greedy_walk_baseline` | 17.52 | 241.19 | 0.09 | 1.00 | 1.00 | 0.89 |
| `c11_hard` | 17.52 | 52.69 | 1.00 | 0.00 | 1.00 | 1.00 |
| `c11_normal` | 17.52 | 95.86 | 0.96 | 0.03 | 0.44 | 0.98 |
| `simbots_casual_nn` | 403.69 | 553.69 | 0.03 | 0.88 | 0.85 | 0.75 |
| `c11_easy` | 17.52 | 272.36 | 0.79 | 0.08 | 0.22 | 0.74 |
| `random_aimer` | 17.52 | 1585.86 | 0.01 | 0.03 | 0.02 | 0.01 |

### `d5_speed_overshoot`

| Model | `speed_mean_dps` | `speed_p95_dps` | `overshoot_ratio` | `settle_time_ms` |
|---|---:|---:|---:|---:|
| `oracle_aimbot` | 84.00 | 0.00 | 0.00 | 0.00 |
| `c11_max` | 84.46 | 162.59 | 0.00 | 11.11 |
| `cs2_proxy_expert` | 85.92 | 544.31 | 0.01 | 144.44 |
| `native_autobhop` | 84.00 | 366.69 | 0.00 | 166.67 |
| `cs2_proxy_hard` | 85.52 | 315.13 | 0.02 | 433.33 |
| `simbots_pro_nn` | 86.65 | 623.09 | 0.01 | 264.61 |
| `greedy_walk_baseline` | 84.00 | 257.83 | 0.00 | 244.44 |
| `c11_hard` | 86.79 | 777.83 | 0.03 | 44.44 |
| `c11_normal` | 92.12 | 916.73 | 0.07 | 227.50 |
| `simbots_casual_nn` | 87.21 | 432.01 | 0.06 | 649.61 |
| `c11_easy` | 95.26 | 687.55 | 0.13 | 587.72 |
| `random_aimer` | 2708.26 | 5055.63 | 5.76 | 828.50 |

### `d6_spray_burst`

| Model | `spray_acc` | `first_shot_acc` | `burst_mean_err_deg` | `burst_p95_err_deg` | `acc_200ms` | `acc_500ms` | `shots_fired` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle_aimbot` | 1.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 12.00 |
| `c11_max` | 1.00 | 1.00 | 0.08 | 0.18 | 1.00 | 1.00 | 12.00 |
| `cs2_proxy_expert` | 1.00 | 1.00 | 1.13 | 1.75 | 1.00 | 1.00 | 12.00 |
| `native_autobhop` | 1.00 | 1.00 | 1.06 | 1.63 | 1.00 | 1.00 | 12.00 |
| `cs2_proxy_hard` | 1.00 | 1.00 | 1.11 | 1.95 | 1.00 | 1.00 | 12.00 |
| `simbots_pro_nn` | 1.00 | 1.00 | 1.09 | 1.84 | 1.00 | 1.00 | 12.00 |
| `greedy_walk_baseline` | 1.00 | 1.00 | 0.90 | 1.47 | 1.00 | 1.00 | 12.00 |
| `c11_hard` | 1.00 | 1.00 | 0.62 | 1.22 | 1.00 | 1.00 | 12.00 |
| `c11_normal` | 1.00 | 0.97 | 1.92 | 3.49 | 0.99 | 0.99 | 12.00 |
| `simbots_casual_nn` | 0.91 | 1.00 | 2.51 | 4.93 | 0.94 | 0.92 | 12.00 |
| `c11_easy` | 0.79 | 0.80 | 4.11 | 7.20 | 0.78 | 0.77 | 8.65 |
| `random_aimer` | 0.01 | 0.00 | 90.22 | 154.48 | 0.01 | 0.01 | 12.00 |

### `d7_miss_recovery`

| Model | `recovery_ms` | `recovery_hit_acc` | `acc_200ms` | `acc_500ms` |
|---|---:|---:|---:|---:|
| `oracle_aimbot` | 33.33 | 1.00 | 1.00 | 1.00 |
| `c11_max` | 33.33 | 1.00 | 1.00 | 1.00 |
| `cs2_proxy_expert` | 33.33 | 1.00 | 1.00 | 1.00 |
| `native_autobhop` | 33.33 | 1.00 | 1.00 | 1.00 |
| `cs2_proxy_hard` | 33.33 | 1.00 | 1.00 | 1.00 |
| `simbots_pro_nn` | 34.67 | 1.00 | 1.00 | 1.00 |
| `greedy_walk_baseline` | 35.17 | 1.00 | 1.00 | 1.00 |
| `c11_hard` | 33.33 | 1.00 | 1.00 | 1.00 |
| `c11_normal` | 52.67 | 1.00 | 0.00 | 0.98 |
| `simbots_casual_nn` | 177.00 | 0.93 | 0.74 | 0.95 |
| `c11_easy` | 252.17 | 0.83 | 0.00 | 0.00 |
| `random_aimer` | 1562.67 | 0.01 | 0.01 | 0.01 |

### `d8_target_transfer`

| Model | `transfer_ms` | `transfer_first_shot_acc` | `transfer_err_p95_deg` | `acc_200ms` | `acc_500ms` |
|---|---:|---:|---:|---:|---:|
| `oracle_aimbot` | 0.00 | 1.00 | 0.00 | 1.00 | 1.00 |
| `c11_max` | 9.50 | 1.00 | 0.17 | 1.00 | 1.00 |
| `cs2_proxy_expert` | 119.17 | 0.91 | 8.56 | 0.91 | 0.97 |
| `native_autobhop` | 134.83 | 0.64 | 12.03 | 0.64 | 0.85 |
| `cs2_proxy_hard` | 393.00 | 0.65 | 59.66 | 0.00 | 0.70 |
| `simbots_pro_nn` | 243.50 | 0.16 | 55.56 | 0.09 | 0.65 |
| `greedy_walk_baseline` | 198.00 | 0.09 | 24.21 | 0.06 | 0.56 |
| `c11_hard` | 27.17 | 1.00 | 1.20 | 1.00 | 1.00 |
| `c11_normal` | 66.50 | 0.81 | 3.58 | 0.81 | 0.92 |
| `simbots_casual_nn` | 504.00 | 0.03 | 59.83 | 0.00 | 0.04 |
| `c11_easy` | 205.83 | 0.41 | 7.40 | 0.00 | 0.54 |
| `random_aimer` | 1794.00 | 0.01 | 155.21 | 0.00 | 0.01 |

## Weak component analysis

| Model | Weakest skill | Evidence | Root cause / training fix |
|---|---|---|---|
| `simbots_pro_nn` | **first-shot flick / fire gating** and **target transfer** | `d2.first_shot_acc = 0.00`, `d4.first_shot_acc = 0.01`, `d8.acc_200ms = 0.09`, `d8.acc_500ms = 0.65`, `d8.transfer_ms = 243.50 ms` | `aim_fire_gate_rad = 0.38 rad` (`21.8 deg`) in `simbots.rs` fires before crosshair reaches the hitbox. `think()` re-runs with `0.08 + U(0, 0.16) s` delay. Tighten fire gate to `< 0.08 rad` (or angular hitbox width) and train NN to minimize `first_shot_acc` error and `transfer_ms`. |
| `simbots_casual_nn` | **target transfer** and **acquisition latency** | `d8.acc_500ms = 0.04`, `d8.transfer_ms = 504.00 ms`, `d2.first_shot_acc = 0.01`, `d1.ttfa_ms = 503.00 ms`, `d3.track_err_p95_deg = 7.13 deg` | `reaction_delay_s = 0.28 + U(0, 0.16) s` plus `aim_jitter_rad = 0.075 rad` (`4.3 deg`) and `aim_fire_gate_rad = 0.32 rad`. Reduce reaction dead time on target switch and damp sinusoidal jitter. |
| `cs2_proxy_expert` | **target transfer** (mild) | `d8.acc_200ms = 0.91`, `d8.acc_500ms = 0.97`, `d6.burst_mean_err_deg = 1.13 deg` | No recoil pull compensation (`recoil_anim_y` ignored) and `0.05 s` reaction timer resets on target switch. |
| `cs2_proxy_hard` | **acquisition / transfer latency** | `d8.acc_200ms = 0.00`, `d8.acc_500ms = 0.70`, `d1.ttfa_ms = 370.33 ms`, `d4.reaction_latency_ms = 251.19 ms` | `reaction_time_s = 0.25 s` + `attack_delay_s = 0.12 s` + `max_turn_rate_rad_s = 5.5 rad/s` creates `370 to 453 ms` acquisition lag. |
| `native_autobhop` | **first-shot flick** and **transfer** | `d2.first_shot_acc = 0.08`, `d4.first_shot_acc = 0.10`, `d8.acc_200ms = 0.64` | `fire_gate_rad = 0.25 rad` (`14.3 deg`) fires early during `6.4 rad/s` turn. Zero recoil compensation. |
| `greedy_walk_baseline` | **transfer** and **first-shot flick** | `d8.acc_200ms = 0.06`, `d8.acc_500ms = 0.56`, `d2.first_shot_acc = 0.17` | Slow `4.5 rad/s` yaw turn rate and `0.22 rad` fire gate. |
| `c11_max` | **none on static/moderate drills** | `100.00%` composite, `0.08 deg` spray error, `9.50 ms` transfer | `track_rate = 0.035 rad/ms` (`2005 deg/s`) and `recoil_pull = 1.00` make `c11_max` indistinguishable from an aimbot on these drills. Needs humanization calibration against real human shard data. |
| `c11_hard` | **trigger hold on fresh acquisition** | `d1.acc_200ms = 0.00`, `d1.acc_500ms = 1.00`, `d1.first_shot_acc = 1.00` | Look rotation tracks immediately (`22.83 ms`), while `reaction_ms = 300 ms` holds the trigger past 200 ms. On hot target switch (`d8`), `0.35 * reaction_ms = 105 ms` lets it hit `1.00`. |
| `c11_normal` | **trigger hold and recovery** | `d1.acc_200ms = 0.05`, `d1.acc_500ms = 0.39`, `d7.acc_200ms = 0.00`, `d3.track_err_mean_deg = 1.86 deg` | `reaction_ms = 550 ms` holds fire too long after acquiring target. |
| `c11_easy` | **acquisition, recoil spray, tracking** | `d1.acc_200ms = 0.10`, `d6.spray_acc = 0.79` (`4.11 deg` mean error), `d3.track_hit_acc = 0.74` | `reaction_ms = 900 ms`, `recoil_pull = 0.35`, `aim_error = 0.14 * 1.625 = 0.2275 rad` (`13.0 deg`). |

## Required human reference fields

Signed human shards land in `/var/tmp/krunk-data` (manifest `/var/tmp/krunk-data/manifest/upload_manifest.jsonl`, sha256 `4259cb92e3a8f7514d078954510d545d8fb00398086d5450897b6b3b7d04416c`). To compare bots against real humans rather than scripted proxies, the human aim extractor must produce the following fields per engagement segment (only from `human_only_eligible == true` / HMAC-SHA256 verified shards once live post-fix shards accumulate):

| Field name | Unit | Definition / drill mapping |
|---|---|---|
| `segment_id` | string | Unique ID linking `match_id`, `round_id`, `player_id`, `target_id` |
| `tick_rate_hz` | Hz | Sampling rate of the source trace (must be recorded for resampling to 30 Hz) |
| `t_los_start_ms` | ms | First monotonic timestamp when target entered player LOS (`d1`, `d4`) |
| `t_first_aim_move_ms` | ms | First timestamp when `|delta_yaw| >= 1.5 deg` after `t_los_start_ms` (`d4`) |
| `reaction_latency_ms` | ms | `t_first_aim_move_ms - t_los_start_ms` (`d4`) |
| `ttfa_ms` | ms | First timestamp when crosshair entered target angular hitbox minus `t_los_start_ms` (`d1`, `d2`) |
| `initial_angle_deg` | deg | Great-circle angle to target at `t_los_start_ms` (bucketed into `0-15`, `15-45`, `45-90`, `90-180`) |
| `target_dist_u` | u | Horizontal distance to target at acquisition (bucketed `<20`, `20-40`, `40+`) |
| `target_lat_speed_ups` | u/s | Target speed perpendicular to line of sight during tracking (`d3`) |
| `track_err_mean_deg` | deg | Mean great-circle error during active LOS engagement (`d3`) |
| `track_err_p95_deg` | deg | 95th percentile great-circle error during active LOS engagement (`d3`) |
| `ang_speed_mean_dps` | deg/s | Mean yaw angular velocity during flick segments (`d2`, `d5`) |
| `ang_speed_p95_dps` | deg/s | 95th percentile yaw angular velocity during flick segments (`d2`, `d5`) |
| `overshoot_ratio` | ratio | Peak angular overshoot past target divided by initial flick angle (`d2`, `d5`) |
| `settle_time_ms` | ms | Time from flick start until great-circle error remains `<= 2.5 deg` (`d5`) |
| `first_shot_hit` | bool | Whether the first shot fired in the engagement hit (`d1`, `d2`, `d4`) |
| `acc_200ms` | ratio (0..1) | Hit rate of shots fired in `[ttfa_ms, ttfa_ms + 200]` (`d1`-`d4`, `d7`, `d8`) |
| `acc_500ms` | ratio (0..1) | Hit rate of shots fired in `[ttfa_ms, ttfa_ms + 500]` (`d1`-`d4`, `d7`, `d8`) |
| `burst_len_shots` | count | Consecutive shots with inter-shot gap `<= 250 ms` (`d6`) |
| `burst_acc` | ratio (0..1) | Hit rate within each burst (`d6`) |
| `recoil_comp_ratio` | ratio | Vertical pitch pull-down divided by weapon recoil climb during burst (`d6`) |
| `recovery_ms` | ms | Time from a missed shot to the next on-target crosshair sample (`d7`) |
| `transfer_ms` | ms | Time between target kill/switch and entering next target hitbox (`d8`) |
| `weapon_id` | int | Weapon ID so hitscan rifles, snipers, and shotguns are never pooled |
| `headshot_rate` | ratio (0..1) | Headshots divided by total hits in segment |
| `n_samples` | int | Number of valid ticks in the segment |
| `crypto_verified` | bool | Must be `true` for human reference promotion |

## Limits and what could not be broken or tested directly

1. **Isolated controller model vs full in-game physics**: `aim_models.py` runs the exact aim math from `simbots.rs`, `agents.rs`, `bot_sense.c`, and `bots.c` without weapon bullet spread, player movement bob, jumping targets, or wall occlusion. That explains why `simbots_pro_nn` scores `92.85%` on clean drills yet `31.8%` in the full `krunkbots-harness` 1v1. The `0.00%` `d2.first_shot_acc` proves the premature fire gate (`0.38 rad`) is real even without spread.
2. **C11 live bot binary not driven in-process**: `KrunkNative/shared/src/bots.c` requires a full `Game` struct and map state. Its aim equations (`bot_sense_profile`, `bot_sense_aim`, `bot_sense_fire`, `k_easy..k_max`) were ported directly into `aim_models.py::C11LiveBotAimController`.
3. **Human shards currently unattested**: The first two records in `/var/tmp/krunk-data/manifest/upload_manifest.jsonl` have `label: "human_unattested"` and `has_crypto_verified_true: false` (`server_build: "c11_v10_bridge_pre_fix"`). No bot aim target should be finalized until HMAC-SHA256 verified human shards supply the fields above.
4. **`c11_max` exceeds drill ceiling**: Because `c11_max` scores `100.00%` with `0.08 deg` spray error and `9.50 ms` transfer time, it cannot be distinguished from `oracle_aimbot` by these 8 drills alone. Harder moving-jump/flick-jitter drills are required if `c11_max` needs differentiation from a perfect aimbot.
