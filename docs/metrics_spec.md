# KrunkNative Bot Metrics Specification

Date: 2026-12-24
Applies to: `krunkbots` evaluation harness (`harness/`) running against authoritative `kr-server` simulation (`KrunkRust/engine/kr-server/src/sim.rs`).

## 1. Physics and tick constants

All metrics are computed on ticks produced by `kr_server::sim::proc_inputs_step` on official Krunker map geometry loaded from `/home/dev/src/KrunkNative/assets/maps/official/`.

| Constant | Value | Source |
| --- | --- | --- |
| Server tick rate `f_tick` | `30 Hz` (`dt = 33.333 ms`) | `kr-server/src/protocol.rs:29` (`DEFAULT_TICK_RATE_HZ`) |
| Gravity `g` | `150.0 u/s^2` | `kr-server/src/sim.rs:64` (`GRAVITY`) |
| Standing jump velocity `v_jump` | `72.0 u/s` | `kr-server/src/sim.rs:65` (`JUMP_VELOCITY`) |
| Crouch jump factor | `0.25` | `kr-server/src/sim.rs:67` (`CROUCH_JUMP`) |
| Jump horizontal push | `0.1` | `kr-server/src/sim.rs:66` (`JUMP_PUSH`) |
| Slide velocity multiplier | `1.2` | `kr-server/src/sim.rs:76` (`PLAYER_SLIDE_VEL_MLT`) |
| Ground / air / slide / vertical decel | `0.99` / `0.9996` / `0.999` / `0.9993` | `kr-server/src/sim.rs:69-74` |
| Ideal flat-ground standing apex | `~14.25 u` | `kr-server/src/sim.rs:2081` |
| Ideal flat-ground bhop cadence `T_ideal` | `966.67 ms` (`29` ticks at `30 Hz`, `0` extra ground dwell ticks) | Empirical flat-ground standing hop in `proc_inputs_step` (`2 * v_jump / g = 960 ms` continuous; quantized to `30 Hz` tick grid) |

For non-flat landings (stairs, ramps, ledges), the physics-local ideal next-jump timestamp for jump `i` is the exact landing tick timestamp `t_land(i)` (0 ms ground dwell). The jump interval `Delta_t(i)` is `t_takeoff(i+1) - t_takeoff(i)`, and the ground dwell `d_ground(i)` is `t_takeoff(i+1) - t_land(i)` (in milliseconds).

## 2. Metric definitions

Let an episode consist of `N_ticks` fixed ticks (`dt = 1 / 30 s`) for an agent. Let `J` be the set of jump arcs completed while alive (each arc has takeoff tick `k_0`, apex tick `k_apex`, landing tick `k_land`, and next takeoff tick `k_next` if chained within `1500 ms`).

### 2.1 Jump interval error (`jump_interval_error_ms`)

- **Definition**: Mean absolute error between each chained bhop interval and the ideal zero-dwell cadence (equivalently, mean absolute ground dwell delay on chained hops, plus penalty for missed re-hop windows on flat-ground chains):
  `E_jump = (1 / |C|) * sum_{i in C} |Delta_t(i) - T_local_ideal(i)|`
  where `T_local_ideal(i) = t_land(i) - t_takeoff(i) + dt_ms` is the minimum valid re-jump interval (landing tick plus 1-tick `did_jump` reset in `proc_inputs_step` if jump was held, or `0` extra dwell ticks when jump is released prior to landing), and `C` is the set of consecutive hops with `t_takeoff(i+1) - t_land(i) <= 1500 ms`.
- **Unit**: milliseconds (`ms`).
- **Direction of better**: lower is better for pure mechanical cadence; for human authenticity, compare against the human reference distribution via Section 2.2.
- **Status**: Ground-truth physics metric (valid without human telemetry).

### 2.2 Jump-interval distribution distance (`jump_interval_w1_ms`)

- **Choice of metric**: 1D Wasserstein-1 distance (Earth Mover's Distance, `W_1`), chosen over Kolmogorov-Smirnov (`KS`).
- **Why W1 instead of KS**:
  1. `W_1` has direct physical units (`ms`), measuring the average timing mass shift required to turn the bot's jump-interval distribution into the human distribution.
  2. `KS` only reports the single worst point difference in CDFs (`sup |F - G|`), so a bot that is consistently `30 ms` off and a bot that is `300 ms` off both saturate `KS = 1.0` when distributions do not overlap. `W_1` preserves exact ordering (`30 ms` vs `300 ms`).
  3. Human bhop timings have heavy right tails (late hops, combat pauses, missed slide-cancels); `W_1` accounts for tail mass linearly rather than ignoring it.
- **Formula**: Given sorted empirical bot samples `x_(1) <= ... <= x_(n)` and reference distribution `R_jump` (quantiles or empirical samples `y_(1) <= ... <= y_(m)`):
  `W_1(P, R_jump) = integral_0^1 |F_P^{-1}(u) - F_{R_jump}^{-1}(u)| du`
  computed exactly by sorting the combined quantile grid of the two empirical CDFs.
- **Reference distribution definition**: Empirical distribution of `Delta_t(i)` (chained jump intervals `<= 1500 ms`, in `ms`) from real human gameplay on official Krunker maps at `30 Hz` server tick rate, segmented by class (`class_index = 0` Triggerman for standard benchmark). Until real human telemetry is collected, `R_jump` uses `data/reference_provisional.json` (`provisional_v0`, see Section 3).
- **Unit**: milliseconds (`ms`).
- **Direction of better**: lower is better (`0.0 ms` = identical distribution to human reference).
- **Status**: **PROVISIONAL** (meaningless for authenticity claims until replaced by real human telemetry).

### 2.3 Strafe angle fidelity (`strafe_angle_w1_deg`, `strafe_alignment_rate`)

- **Definition**: On every airborne tick where horizontal speed `v_h = hypot(vel_x, vel_z) >= 20.0 u/s`, compute:
  1. The signed angle `theta_strafe(k)` (in degrees, `[-180, 180]`) between the player's horizontal look heading `(-sin(yaw), -cos(yaw))` and horizontal velocity vector `(vel_x, vel_z)`.
  2. The air-strafe alignment indicator `a(k) in {0, 1}`: `1` when `|yaw_delta(k)| > 0.002 rad` and the horizontal strafe input sign matches the turn direction (turning left with left strafe or turning right with right strafe, matching `simbots::air_strafe_inputs`), `0` otherwise.
- **Formulas**:
  - `strafe_angle_w1_deg = W_1(|theta_strafe|, R_strafe)` where `R_strafe` is the reference distribution of `|theta_strafe|` in degrees.
  - `strafe_alignment_rate = (1 / |A_turn|) * sum_{k in A_turn} a(k)` where `A_turn` is the set of airborne turning ticks.
- **Units**: `deg` for `strafe_angle_w1_deg`; ratio `[0, 1]` for `strafe_alignment_rate`.
- **Direction of better**: lower `strafe_angle_w1_deg` is better; higher `strafe_alignment_rate` is better (within human range).
- **Status**: `strafe_alignment_rate` is ground-truth physics; `strafe_angle_w1_deg` is **PROVISIONAL** until real human telemetry exists.

### 2.4 Speed retention curve (`speed_retention_ratio`, `speed_curve_l1_rel`)

- **Per-landing speed retention ratio**: For every landing `i` with pre-landing horizontal speed `v_pre(i) >= 20.0 u/s` (measured 1 tick before landing) and post-landing speed `v_post(i)` (measured 3 ticks / `100 ms` after landing):
  `R_speed = (1 / |L|) * sum_{i in L} (v_post(i) / v_pre(i))`
- **Speed retention curve over time**: Partition each alive life into `B = 10` time bins of `1.0 s` each (`0-1 s, 1-2 s, ..., 9-10 s` since spawn) and compute the mean horizontal speed `v_bar(b)` in each bin. Compare against the reference curve `v_ref(b)`:
  `S_curve_l1 = (1 / B) * sum_{b=1}^B |v_bar(b) - v_ref(b)| / max(v_ref(b), 1.0)`
  Also report mean relative speed ratio `S_rel = (1 / B) * sum_{b=1}^B (v_bar(b) / max(v_ref(b), 1.0))`.
- **Units**: dimensionless ratio (`R_speed`, `S_rel`, `S_curve_l1`).
- **Direction of better**: higher `R_speed` is better (above `1.0` indicates net acceleration from slidehops); lower `S_curve_l1` is better (`0.0` = matches reference speed-over-time profile).
- **Status**: `R_speed` is ground-truth physics; `S_curve_l1` and `S_rel` are **PROVISIONAL** until real human telemetry exists.

### 2.5 Distance per jump, top speed, apex height

- **Distance per jump (`dist_per_jump_u`)**:
  `D_jump = (1 / |J|) * sum_{i in J} hypot(x_land(i) - x_takeoff(i), z_land(i) - z_takeoff(i))`
  Unit: world units (`u`). Direction: higher is better. Status: ground-truth physics.
- **Top speed (`top_speed_ups`)**:
  `V_max = max_{k in alive_ticks} hypot(vel_x(k), vel_z(k))` (reported as episode mean and 95th percentile `V_p95` across episodes).
  Unit: world units per second (`u/s`). Direction: higher is better (within physics bounds). Status: ground-truth physics.
- **Apex height (`apex_height_u`)**:
  `H_apex = (1 / |J|) * sum_{i in J} (max_{k in [k_0(i), k_land(i)]} y(k) - y(k_0(i)))`
  Unit: world units (`u`). Direction: closer to valid Krunker jump arc (`~14.25 u` standing, `~10.7-14.25 u` with crouch/slidehop); unusually low values (`< 6 u`) indicate ceiling bonks or clipped hops. Status: ground-truth physics.

### 2.6 Landing accuracy (`landing_accuracy`)

- **Definition**: Fraction of landings (from hops with `v_pre >= 20.0 u/s` and `H_apex >= 4.0 u`) that end in a controlled landing rather than a stumble.
- **Controlled landing condition**:
  1. Speed preserved: `v_post / v_pre >= 0.85` (measured `100 ms` / 3 ticks after landing, or at re-takeoff if re-hop occurs earlier).
  2. No wall-stop stall: horizontal speed does not drop below `15.0 u/s` within `100 ms` of landing.
  3. Continuation: either re-jumps within `150 ms` or maintains slide (`slide_timer > 0`).
- **Formula**:
  `A_land = |L_controlled| / max(|L|, 1)`
- **Unit**: ratio in `[0, 1]`.
- **Direction of better**: higher is better (`1.0` = zero stumbles).
- **Status**: Ground-truth physics metric.

### 2.7 Imperfection rate (`imperfection_rate`)

- **Definition**: Fraction of chained hops where the agent is late or mistimes the hop/slide-cancel on purpose (or naturally, like a human). A bot with `imperfection_rate = 0.000` across hundreds of hops is trivially distinguishable as robotic.
- **Formula**: A chained hop `i in C` is counted as imperfect if either:
  1. Ground dwell exceeds 1 tick (`d_ground(i) > 33.34 ms`, i.e., missed frame-0/frame-1 re-hop), OR
  2. The agent landed while moving fast (`v_pre >= 60 u/s`) without initiating a slide (`slide_timer == 0` during landing window) and lost `> 5%` speed before re-hopping.
  `P_imp = |C_imperfect| / max(|C|, 1)`
- **Deviation from human reference**:
  `D_imp = |P_imp - p_ref_imp|`
- **Unit**: ratio in `[0, 1]`.
- **Direction of better**: `P_imp` closer to human reference band `p_ref_imp` (lower `D_imp` is better). Both `0.0` (robotic perfection) and `1.0` (never bhops cleanly) are penalized by `D_imp`.
- **Status**: Raw `P_imp` is ground-truth physics; `D_imp` is **PROVISIONAL** until `p_ref_imp` is measured from real human telemetry.

### 2.8 Human-likeness score (`human_likeness_score`)

- **Definition**: Headline composite score combining distribution distances, speed curve error, imperfection deviation, and timing error, normalized against reference scale constants so that an exact match to the human reference scores `1.0`.
- **Formula**:
  ```
  D_total = w_1 * (jump_interval_w1_ms / sigma_jump_ms)
          + w_2 * (strafe_angle_w1_deg / sigma_strafe_deg)
          + w_3 * (speed_curve_l1_rel / sigma_speed_rel)
          + w_4 * (|imperfection_rate - p_ref_imp| / sigma_imp)
          + w_5 * (|jump_interval_error_ms - E_ref_jump_ms| / sigma_err_ms)

  human_likeness_score = exp(-D_total)
  ```
  Weights (sum to `1.0`):
  - `w_1 = 0.30` (jump-interval W1 distance, `sigma_jump_ms = 120.0 ms`)
  - `w_2 = 0.20` (strafe-angle W1 distance, `sigma_strafe_deg = 25.0 deg`)
  - `w_3 = 0.20` (speed retention curve L1 error, `sigma_speed_rel = 0.35`)
  - `w_4 = 0.15` (imperfection rate deviation, `sigma_imp = 0.20`)
  - `w_5 = 0.15` (timing error match to human timing error, `sigma_err_ms = 100.0 ms`)
- **Normalization property**: When an agent's distributions and error rates equal the human reference (`jump_interval_w1_ms = 0`, `strafe_angle_w1_deg = 0`, `speed_curve_l1_rel = 0`, `imperfection_rate = p_ref_imp`, `jump_interval_error_ms = E_ref_jump_ms`), `D_total = 0` and `human_likeness_score = 1.0`. Any divergence (either too sloppy OR robotically perfect with zero imperfection) increases `D_total` and lowers the score toward `0.0`.
- **Unit**: dimensionless in `(0, 1]`, human baseline = `1.0`.
- **Direction of better**: higher is better (closer to `1.0`).
- **Status**: **PROVISIONAL** (meaningless for authenticity claims until real human reference data replaces `provisional_v0`).

### 2.9 Survivability and round win rate

- **Survivability (`survivability_ratio`, `mean_life_s`)**:
  - `survivability_ratio = N_alive_ticks / N_ticks` (ratio in `[0, 1]`, higher is better).
  - `mean_life_s = total_alive_s / (deaths + 1)` (seconds, higher is better).
- **Round win rate (`win_rate`)**:
  - In a head-to-head round (two agents on opposite teams, same map, same seed, same tick budget `N_ticks`), the winner is the agent with more kills (draws count as `0.5` wins; tie-breaker on damage dealt is reported separately, not folded into draws).
  - `win_rate = (wins + 0.5 * draws) / total_rounds` (ratio in `[0, 1]`, higher is better).
- **Status**: Ground-truth combat metrics (valid today).

## 3. The reference problem (honest status as of 2026-12-24)

Real human telemetry from master's server is being mapped by the Krunk Bots Telemetry Seat and is **not yet available** in `/home/dev/src/krunkbots/data/`.

Until real human match recordings are captured and aggregated into `data/reference_human_v1.json`, the harness loads `data/reference_provisional.json` (`provisional_v0`). That provisional reference encodes a documented synthetic target band for a skilled human Krunker Triggerman (`Delta_t` centered near `980-1060 ms` with realistic right-skewed ground dwell, `|theta_strafe|` centered near `14-32 deg`, speed ramp from `65` to `155 u/s`, and `p_ref_imp = 0.22`).

**Metrics that are MEANINGLESS for human-authenticity claims until real human data arrives**:
1. `jump_interval_w1_ms` (depends directly on `R_jump`)
2. `strafe_angle_w1_deg` (depends directly on `R_strafe`)
3. `speed_curve_l1_rel` and `S_rel` (depend directly on `v_ref(b)`)
4. `imperfection_dev` (depends directly on `p_ref_imp`)
5. `human_likeness_score` (weighted combination of the four provisional metrics above)

Every table and JSON output produced with `provisional_v0` tags these five fields with `provisional: true` / `[PROV]` so no agent can be dishonestly flattered against a synthetic target.

**Dataset required from Telemetry Seat to enable real human-likeness metrics**:
- Minimum `50` real human rounds (`>= 500` chained bhop arcs and `>= 15,000` airborne ticks) across at least `4` official maps (`burg`, `sandstorm`, `littletown`, `subzero`) at `30 Hz` server tick rate, labeled with `class_index`, `on_ground`, `x/y/z`, `vel_x/vel_y/vel_z`, `yaw`, `pitch`, `crouch`, `jump`, `slide_timer`, and `alive`.
- Exported as `data/reference_human_v1.json` in the exact schema of `data/reference_provisional.json` and passed to the harness via `--reference data/reference_human_v1.json`.

## 4. Anti-overfit protocol (train vs held-out maps)

Every evaluation splits official Krunker maps into two disjoint sets:
- **Train maps**: `burg`, `sandstorm`, `littletown`
- **Held-out maps**: `subzero`, `undergrowth`, `freight`

Every agent is evaluated on identical seeds across both splits with the same tick budget. The harness computes:
- `delta = metric(held_out) - metric(train)`
- `shift_pct = 100.0 * (metric(held_out) - metric(train)) / max(|metric(train)|, 1e-6)`

A policy that degrades sharply on held-out maps (for example, `win_rate` drop `> 10 percentage points`, `landing_accuracy` drop `> 10%`, or `human_likeness_score` drop `> 0.10`) is flagged as overfit in both the JSON output and `docs/leaderboard.md`.

## Canonical 30 Hz Imperfection Rule (RT-03 Fix, 2026-12-24)

Both `python/trainer.py` and `harness/src/metrics.rs` share a single authoritative landing-dwell imperfection predicate:

- `IMPERFECTION_DWELL_MIN_MS = 15.0`
- `IMPERFECTION_DWELL_MAX_MS = 85.0`
- `is_imperfect_jump_dwell(dwell_ms) = (dwell_ms < 15.0) || (dwell_ms > 85.0)`

At 30 Hz (`dt = 33.333 ms`), landing dwell is quantized to integer ticks:

| `dwell_ticks` | `dwell_ms` | `trainer.py` imperfect | `harness/src/metrics.rs` imperfect | Classification |
| ---: | ---: | --- | --- | --- |
| 0 | 0.00 | `true` | `true` | robotic instant-hop (imperfect) |
| 1 | 33.33 | `false` | `false` | human-paced |
| 2 | 66.67 | `false` | `false` | human-paced |
| 3 | 100.00 | `true` | `true` | late hop (imperfect) |
| 4 | 133.33 | `true` | `true` | late hop (imperfect) |
| 5 | 166.67 | `true` | `true` | late hop (imperfect) |

## MovementLikeness Disclosure (RT-04 Fix, 2026-12-24)

`human_likeness_score` (retained as a JSON key for backward compatibility alongside `movement_likeness_score` and `movement_likeness_includes_combat: false`) measures **movement and jump-timing distribution similarity only**, relative to the pinned reference file (`reference_id` and `dataset_reference_sha256`).

- It contains **zero combat terms** (no aim accuracy, damage, K/D, TTK, or objective contribution).
- It is **reference-dependent** and must never be compared across different reference JSON files (for example, `reference_scripted_proxy_v1.json` at `ref_imperfection_rate=0.3317` vs `reference_provisional.json` at `0.22`).
- Combat skill is measured separately via head-to-head win rate (95% Wilson CI), paired kill/damage/score diffs (95% CI, paired t-test, Cohen's `d_z`, exact sign test), K/D, damage per round, and time to first death.

## 5. Aim metrics specification (v1.1.0, 2026-12-24)

Version: `1.1.0` (2026-12-24, aligned with the 27-field spec in `docs/aim_benchmark.md` and extractor output in `docs/human_aim_reference.json`, `sha256: e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3`).
Reference implementations:
- Benchmark suite (8 drills x 12 models, 19,200 episodes): `/home/dev/src/krunkbots/python/aim_bench.py`, `/home/dev/src/krunkbots/python/aim_models.py`
- Human shard extractor: `/home/dev/src/krunkbots/python/human_aim_extractor.py`, `/home/dev/src/krunkbots/python/human_aim_reference.py`
- Curriculum metric library & anti-cheat probe: `/home/dev/src/krunkbots/python/aim_metrics.py`, `/home/dev/src/krunkbots/python/aim_curriculum_drills.py`

Scalar `aim_accuracy = shots_hit / max(shots_fired, 1)` conflates target acquisition, fire-gate timing, ballistic flicking, continuous tracking, recoil control, and cross-target transfer. All aim evaluations use the decomposed metric set below on `30 Hz` ticks (`dt = 1 / 30 s = 33.3333 ms`).

### 5.1 Sample window, warmup exclusion, reset rules, and mid-sample target death

- **Tick grid**: `f_tick = 30 Hz`, `dt_s = 1 / 30`, `dt_ms = 33.3333`.
- **Warmup exclusion**: `WARMUP_TICKS = 15` (`500 ms`). Ticks `k < 15` update previous-tick yaw/pitch state but are excluded from steady-state tracking (`track_err_mean_deg`, `track_err_p95_deg`, `tracking_rms_deg`) and pre-aim (`preaim_error_deg`) accumulators.
- **Angular hitbox radius**: `PlayerSim` (`PLAYER_RADIUS = 2.45 u`, `PLAYER_HEIGHT = 11.0 u`, aim point `0.65 * PLAYER_HEIGHT`, half-angle `3.1 to 5.6 deg` at `25 to 45 u`) for `aim_bench.py`; Krunker C11 torso half-width `4.0 u` clamped to `[1.2, 18.0] deg` for `aim_curriculum_drills.py`.
- **Effective vs raw angular error**:
  - Raw error: `e_yaw_raw(k) = deg(wrap_pi(true_yaw(k) - bot_yaw(k)))`, `e_pitch_raw(k) = deg(true_pitch(k) - bot_pitch(k))`.
  - Effective shot error (including recoil climb `recoil_pitch = recoil_anim_y * recoil_mlt`):
    `e_yaw(k) = e_yaw_raw(k)`, `e_pitch(k) = deg(true_pitch(k) - (bot_pitch(k) + recoil_pitch(k)))`, `e_comb(k) = hypot(e_yaw(k), e_pitch(k))`.
- **Reset rules**:
  - Episode boundary resets all event state machines (`acq_active`, `miss_active`, `transfer_active`, `burst_len_shots`, tracking buffers).
  - Target identity change or loss of perception flushes open tracking segments and closes open acquisition events.
- **Mid-sample target death handling**:
  - Incomplete acquisition, flick, recovery, or transfer events interrupted by target death (without a killing hit on that tick) are right-censored (`censored_events += 1`) and excluded from completed-event means.
  - Tracking segments flush on the death tick and are retained iff length `>= MIN_TRACK_TICKS = 6` (`200 ms`).

### 5.2 Decomposed aim metric formulas (aligned to 27-field spec and extractor)

**Shard provenance status (2026-12-24)**: Across all 33 pre-fix shards (`18,703` rows, `21` `accepted_structural` shards / `159` rows), `nearest_enemy = 0`, `damage_events = 0`, and `events = 0`. Only raw look-angle speed (`angular_speed_rad_s_*`) and ADS state (`aim_val_ads`) are currently measurable from real shards (`provisional: true` until post-07:54:12 UTC signed `v10_bridge` shards emit target and hit fields).

| Metric ID (aligned to `aim_benchmark.md`) | Extractor / JSON key | Formula | Unit | Shard status (2026-12-24) |
| --- | --- | --- | --- | --- |
| `ttfa_ms` | `time_to_first_acquisition_ms` | `(k_hit_box - k_los_start) * dt_ms` (first tick entering target angular hitbox) | `ms` | `PROVISIONAL` (needs `nearest_enemy`) |
| `reaction_latency_ms` | `reaction_latency_ms` | `(k_first_move - k_los_start) * dt_ms` (`|Delta_yaw| >= 1.5 deg` in `aim_bench.py`, `>= 1.0 deg` in `aim_metrics.py`) | `ms` | `PROVISIONAL` (needs `nearest_enemy`) |
| `flick_time_ms` | `flick_time_ms` | `ttfa_ms` restricted to static-rest onset (`hypot(yaw_vel, pitch_vel) <= 15.0 deg/s`) | `ms` | `PROVISIONAL` (`insufficient_data_no_flick_bursts`) |
| `track_err_mean_deg` / `track_err_p95_deg` | `tracking_error_rad` (convert `* 180 / pi`) | Mean and p95 great-circle angular error over active LOS moving-target ticks (`|S| >= 6`) | `deg` | `PROVISIONAL` (needs `nearest_enemy`) |
| `ang_speed_mean_dps` / `ang_speed_p95_dps` | `angular_speed_rad_s_nonzero` (`* 180 / pi`) | Mean and p95 of `hypot(Delta_yaw, Delta_pitch) / dt_s` (and separate yaw/pitch axes) | `deg/s` | **MEASURED** (`n=14` nonzero, median `0.098039 rad/s = 5.62 deg/s`, `provisional: true` unattested) |
| `ang_speed_pitch_p95_dps` | `angular_speed_pitch_abs_rad_s_nonzero` (`* 180 / pi`) | p95 of `|Delta_pitch| / dt_s` (enforces C11-08 pitch cap `<= 600 deg/s`) | `deg/s` | **MEASURED** (`n=14`, median `0.0 rad/s`, `provisional: true` unattested) |
| `aim_val_ads` | `aim_val_ads` | Raw ADS interpolation value `[0, 1]` | ratio | **MEASURED** (`n=159`, mean `0.654088`, median `1.0`, `provisional: true` unattested) |
| `overshoot_ratio` | `overshoot_ratio` | Peak angular overshoot past target divided by initial step angle (`d2`, `d5`) | ratio | `PROVISIONAL` (`insufficient_data_no_flick_bursts`) |
| `settle_time_ms` | `settle_time_ms` | First time after step change when great-circle error remains `<= 2.5 deg` | `ms` | `PROVISIONAL` (needs `nearest_enemy`) |
| `first_shot_acc` (`first_shot_hit`) | `first_shot_hit` | Hit rate of first shot fired after target appearance/switch (diagnoses fire gate) | ratio `[0, 1]` | `PROVISIONAL` (needs `nearest_enemy` + `damage_events`) |
| `acc_200ms` / `acc_500ms` | `accuracy_vs_time_since_acquisition` | Shot hit rate within `[ttfa_ms, ttfa_ms + 200]` and `[ttfa_ms, ttfa_ms + 500]` | ratio `[0, 1]` | `PROVISIONAL` (needs `nearest_enemy` + `damage_events`) |
| `burst_acc` (`spray_acc`) / `recoil_comp_ratio` | `burst_acc` / `recoil_comp_ratio` | `hits / shots_fired` in burst (`gap <= 250 ms`); pitch pull-down divided by recoil climb | ratio | `PROVISIONAL` (needs `damage_events` + `recoil_anim_y`) |
| `preaim_error_deg` | `preaim_error_deg` | Mean 2D angular distance (`deg`) to upcoming corner angle on ticks `k >= 15` before LOS | `deg` | `PROVISIONAL` (needs map corner / LOS geometry) |
| `recovery_ms` | `recovery_ms` | `(k_next_hit - k_miss) * dt_ms` from missed shot or kick to re-entering hitbox / next hit | `ms` | `PROVISIONAL` (needs `nearest_enemy` + `damage_events`) |
| `transfer_ms` | `transfer_ms` | `(k_hit_B - k_kill_A) * dt_ms` from target A kill/switch to Target B hitbox / hit | `ms` | `PROVISIONAL` (needs `nearest_enemy` + `damage_events`) |
| `headshot_rate` | `headshot_rate` | `headshots / max(shots_hit, 1)` | ratio `[0, 1]` | `PROVISIONAL` (needs `damage_events`) |

### 5.3 Anti-cheat-aim and anti-rubber-band invariants (v1.1.0)

Every aim evaluation enforces 5 anti-cheat-aim invariants (`aim_metrics.py::evaluate_anticheat_aim`) plus 1 anti-rubber-band invariant:
1. `AC-01` (`ac01_perception_only_invariance`): moving an occluded/unperceived enemy produces `0.0 rad` delta in policy aim outputs.
2. `AC-02` (`ac02_reaction_latency_floor`): median `reaction_latency_ms >= 150.0 ms` (5 ticks at `30 Hz`) for human-plausible tiers (`normal` / `easy`); `hard` tier `>= 90 ms` per `live_aim_model.md`.
3. `AC-03` (`ac03_yaw_speed_bound`): `ang_speed_p95_dps <= 900.0 deg/s` (`0.016 rad/ms` normal, `0.021 rad/ms` hard).
4. `AC-04` (`ac04_pitch_speed_bound`): `ang_speed_pitch_p95_dps <= 600.0 deg/s` (slower than yaw; enforces `C11-08` `hypotf` fix at `shared/src/bot_sense.c:624`).
5. `AC-05` (`ac05_tracking_error_floor`): mean `track_err_mean_deg >= 0.35 deg` (prevents `oracle_aimbot` / `c11_max` `0.07 deg` aimlock).
6. `ARB-01` (Anti-rubber-band): aim tier and error parameters are locked at round start (`match_locked == 1` in `game_bots_on_init`) and never degraded or boosted mid-match (`mid_match_delta == 0.0`).
