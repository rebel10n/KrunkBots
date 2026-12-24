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
