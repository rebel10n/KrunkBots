# KrunkNative Bot Aim Training Curriculum and Metrics Specification

Date: 2026-12-24
Spec version: `1.1.0` (aligned with `docs/aim_benchmark.md` 27-field spec, `docs/human_aim_reference.json`, `docs/live_aim_model.md`, and `docs/metrics_spec.md` Section 5)
Pinned references:
- Human aim reference JSON: `/home/dev/src/krunkbots/docs/human_aim_reference.json` (`sha256: e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3`, `provisional: true`, `accepted_structural` 21 shards / 159 rows)
- Aim benchmark results: `/var/tmp/krunk-data/aim_benchmark_results.json` (19,200 isolated 30 Hz episodes, 8 drills x 12 models, 200 eps/drill, 5.029 s; sanity check PASS: `oracle_aimbot` `100.00%`, `random_aimer` `0.98%`)
- Live lobby measurement: `/home/dev/src/krunkbots/docs/live_lobby_bot_measurement.md` (505.1 s across 5 maps / 4 modes on edge `172.16.5.10`, live production hit rate `26.0%` to `53.8%`)
- C11 live aim model (seat `76bdb6e0`): `/home/dev/src/krunkbots/docs/live_aim_model.md` (`C11-08` `hypotf` fix preserved at `shared/src/bot_sense.c:624`)
- Curriculum metric library & anti-cheat probe: `/home/dev/src/krunkbots/python/aim_metrics.py`, `/home/dev/src/krunkbots/python/aim_curriculum_drills.py`, `/home/dev/src/krunkbots/python/aim_test.py`

## Executive summary: two opposite aim gaps

The 8-drill isolated aim benchmark (`docs/aim_benchmark.md`, 19,200 episodes) and live lobby audit (`docs/live_lobby_bot_measurement.md`) show that KrunkNative has **two opposite aim defects** across its learned Rust policies and its live C11 NextBot lobbies:

1. **Learned Rust NN side (broken fire gate, not a weak network)**: In `krunkbots-harness`, `simbots_pro_nn` scores `31.8%` `aim_acc` (`simbots_casual_nn` `31.4%`) versus `63.9%` for `cs2_proxy_hard` and `73.8%` for `cs2_proxy_expert`. The isolated 8-drill benchmark isolates the root cause: `aim_fire_gate_rad = 0.38 rad` (`21.8 deg`) for Pro and `0.32 rad` (`18.3 deg`) for Casual in `KrunkRust/engine/kr-server/src/simbots.rs` fires long before the crosshair enters the `3.1 to 5.6 deg` player hitbox (`PLAYER_RADIUS = 2.45 u` at `25 to 45 u`). As a result, `simbots_pro_nn` posts `0.00%` `first_shot_acc` on `d2_flick_static` and `1.0%` on `d4_reaction_pop`, while `simbots_casual_nn` adds `0.28 + U(0, 0.16) s` reaction delay and `0.075 rad` (`4.3 deg`) sinusoidal jitter, yielding `d8_target_transfer` `acc_500ms = 4.25%` at `transfer_ms = 504.00 ms`.
2. **Live C11 NextBot side (superhuman aimbot ceiling + missing reaction/error model)**: All 47 live lobbies on edge (`172.16.5.10`, `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal`) run the C11 NextBot AI (`shared/src/bots.c` + 8 files, 7,834 lines). On the 8-drill benchmark, `c11_max` scores `100.00%` composite with `9.50 ms` transfer and `0.08 deg` burst error (indistinguishable from `oracle_aimbot` at `100.00%`), while `c11_hard` (`85.71%`), `c11_normal` (`84.82%`), and `c11_easy` (`64.36%`) post `d1.acc_200ms` of `0.00%`, `5.00%`, and `9.75%` because their look rotation tracks on tick 1 while triggers hold `300`, `550`, and `900 ms`. Live production combat hit rates sit in the `26.0%` to `53.8%` band (`Littletown CTF r2` `26.0%`, `Sandstorm Dom` `27.8%`, `Subzero FFA` `38.3%`, `Shipment Dom` `40.5%`, `Burg KC` `53.8%`).

Therefore, the curriculum has **two halves**:
- **Half A (Learned NN)**: teach fire-gate discipline (`first_shot_acc`, `acc_200ms`, `acc_500ms`), flick braking, tracking, recoil compensation, pre-aim, and fast transfer.
- **Half B (Live C11 / humanization)**: stage from superhuman (`100%` aimbot) **down** to human-plausible tier bands (`easy`, `normal`, `hard`, `pro`) aligned with seat `76bdb6e0`'s `live_aim_model.md` parameters (`aim_latency_ms`, `track_rate`, `aim_pitch_rate`, `aim_overshoot`, `aim_settle_ms`, `aim_dist_err`, `aim_ang_vel_gain`) and the `26% to 54%` live production hit-rate band, strictly governed by the anti-rubber-band rule (`match_locked`).

---

## 1. Aim skill taxonomy and shard provenance alignment

Every skill is mapped to: (a) the canonical metric ID aligned to the 27-field spec in `docs/aim_benchmark.md`, (b) the extractor key in `docs/human_aim_reference.json`, (c) whether it is computable from existing shards today or `provisional: true`, (d) existing `FEATURE_NAMES[0..47]` coverage, and (e) the new observation feature needed.

| # | Skill | Aligned metric ID (`aim_benchmark.md`) | Extractor key (`human_aim_reference.json`) | Shard status (2026-12-24) | Existing feature coverage (`FEATURE_NAMES`) | New feature needed (`AIM_FEATURE_NAMES`) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Target acquisition time | `ttfa_ms` (`d1`, `d2`) | `time_to_first_acquisition_ms` | `PROVISIONAL` (`nearest_enemy = 0/18,703`) | `has_enemy` [17], `enemy_los` [25], `enemy_yaw_err` [26], `enemy_pitch_err` [27], `enemy_dist` [24] | `target_perceived_age` |
| 2 | Static flick and fire-gate discipline | `flick_time_ms`, `first_shot_acc`, `acc_200ms`, `acc_500ms` (`d1`, `d2`) | `flick_time_ms`, `accuracy_vs_time_since_acquisition` | `PROVISIONAL` (`insufficient_data_no_flick_bursts`; 3 shots, 0 hits in clean set) | `enemy_yaw_err` [26], `enemy_pitch_err` [27], `enemy_dist` [24] | `prev_aim_dyaw`, `prev_aim_dpitch` |
| 3 | Strafe and vertical tracking error | `track_err_mean_deg`, `track_err_p95_deg` (`d3`) | `tracking_error_rad`, `aim_error_vs_target_angular_velocity` | `PROVISIONAL` (`nearest_enemy = 0/18,703`) | `enemy_rel_vel_x/y/z` [21..23], `enemy_yaw_err` [26], `enemy_pitch_err` [27] | `target_ang_vel_yaw`, `target_ang_vel_pitch` |
| 4 | Reaction latency | `reaction_latency_ms` (`d4`) | `reaction_latency_ms` | `PROVISIONAL` (`nearest_enemy = 0/18,703`) | `has_enemy` [17], `enemy_los` [25] (no onset timer) | `target_perceived_age`, `reaction_gate_ready` |
| 5 | Angular speed profile and overshoot | `ang_speed_mean_dps`, `ang_speed_p95_dps`, `ang_speed_pitch_p95_dps`, `overshoot_ratio`, `settle_time_ms` (`d5`) | `angular_speed_rad_s_nonzero`, `angular_speed_yaw_abs_rad_s_nonzero`, `angular_speed_pitch_abs_rad_s_nonzero`, `overshoot_ratio` | **MEASURED** (speeds only: `n=14` nonzero, median `0.098039 rad/s`, `aim_val_ads` `n=159` median `1.0`, `provisional: true` unattested); `overshoot_ratio` `PROVISIONAL` | `yaw_sin` [14], `yaw_cos` [15], `pitch` [16] | `prev_aim_dyaw`, `prev_aim_dpitch` |
| 6 | Spray control and recoil compensation | `burst_acc` (`spray_acc`), `burst_len_shots`, `recoil_comp_ratio` (`d6`) | `burst_acc`, `recoil_comp_ratio` | `PROVISIONAL` (`damage_events = 0/18,703`, no `recoil_anim_y`) | `ammo_ratio` [11], `weapon_class` [37] | `recoil_climb_rad`, `burst_shot_count`, `fire_cooldown_ratio` |
| 7 | Pre-aim placement at an angle | `preaim_error_deg` | `preaim_error_deg` (not yet in extractor) | `PROVISIONAL` (needs map corner / LOS edge in trace) | `goal_yaw_err_with_turn` [43], `rays_8` [29..36] | `peek_corner_yaw_err` |
| 8 | Aim recovery after a miss | `recovery_ms` (`d7`) | `recovery_ms` | `PROVISIONAL` (`nearest_enemy = 0`, `damage_events = 0`) | None (last shot outcome absent) | `last_shot_missed`, `fire_cooldown_ratio` |
| 9 | Cross-target transfer | `transfer_ms`, `acc_500ms` (`d8`) | `transfer_ms` | `PROVISIONAL` (`nearest_enemy = 0`, `damage_events = 0`) | `enemy_hp_ratio` [28], `threat_yaw_err` [41] | `secondary_threat_yaw_err` |

### Naming conflict flagged for Main Worker

`docs/aim_benchmark.md` (27-field spec) uses **degrees** (`track_err_mean_deg`, `track_err_p95_deg`, `ang_speed_mean_dps`, `ang_speed_p95_dps`), whereas `python/human_aim_extractor.py` and `docs/human_aim_reference.json` use **radians** (`tracking_error_rad`, `angular_speed_rad_s_nonzero`, `angular_speed_yaw_abs_rad_s_nonzero`, `angular_speed_pitch_abs_rad_s_nonzero`). There is also a minor reaction threshold difference: `aim_bench.py` uses `|Delta_yaw| >= 1.5 deg`, while `aim_metrics.py` uses `>= 1.0 deg`.

**Recommendation for Main Worker**: standardize raw shard extraction and C11/Rust runtime parameters on **radians** (`rad`, `rad/s`, `rad/ms`), standardize benchmark/curriculum reporting on **degrees** (`deg`, `deg/s`, `180 / pi` conversion), and pin the reaction deflection threshold to **`1.5 deg`** across both `aim_bench.py` and `aim_metrics.py`.

### Actionable bridge / C11 trace fields required to promote reference from `provisional: true` to real

Across all 33 pre-fix shards (`18,703` rows; `21` `accepted_structural` shards / `159` rows, `12` quarantined for `CAP-04` `duplicate_input_seq`), the hardened signed `v10_bridge` (`sha256: 3962523b...`, active since `2026-12-24 07:54:12 UTC`) has emitted `0` post-fix signed shards so far, and pre-fix shards have `nearest_enemy = 0`, `damage_events = 0`, and `events = 0`. To turn `human_aim_reference.json` from `provisional: true` into a non-provisional human calibration target, the bridge / C11 trace seat must emit:

1. `nearest_enemy` per tick (only when perceived in FOV + LOS): `{ target_id: int, pos: [f32; 3], vel: [f32; 3], dist_u: f32, los: bool, visible_since_ms: f32 }`. Unblocks: `t_los_start_ms`, `reaction_latency_ms`, `ttfa_ms`, `initial_angle_deg`, `target_dist_u`, `target_lat_speed_ups`, `track_err_mean_deg`, `track_err_p95_deg`, `aim_error_vs_target_angular_velocity`, `transfer_ms`.
2. `damage_events` / `hit_events` per shot: `{ tick: int, shooter_id: int, target_id: int, hit: bool, headshot: bool, damage: f32, weapon_id: int }`. Unblocks: `first_shot_hit`, `acc_200ms`, `acc_500ms`, `burst_len_shots`, `burst_acc`, `recovery_ms`, `headshot_rate`, `accuracy_vs_time_since_acquisition`.
3. Weapon recoil state per tick: `weapon_id: int`, `recoil_anim_y: f32`, `recoil_mlt: f32`. Unblocks: `recoil_comp_ratio` and weapon stratification (never pool rifles, snipers, and shotguns).
4. Cryptographic attestation: post-07:54:12 UTC shards with `crypto_verified == true`, valid HMAC-SHA256 `row_sig`, and unique `session_nonce` (`accepted_strict > 0`), re-extracted via `human_aim_extractor.py --mode strict --hmac-key <keyfile>`.

---

## 2. Metric definitions (v1.1.0)

Authoritative formulas, units, sample windows, warmup exclusion (`WARMUP_TICKS = 15` / `500 ms`), reset rules, and mid-sample target death right-censoring (`MIN_TRACK_TICKS = 6` / `200 ms`, `censored_events`) are versioned as `v1.1.0` in `/home/dev/src/krunkbots/docs/metrics_spec.md` (Section 5) and implemented in `/home/dev/src/krunkbots/python/aim_metrics.py`.

---

## 3. Two-half aim training curriculum

### Literature basis

1. **Motor acuity vs raw accuracy**: Listman et al. (2021), "Long-Term Motor Learning in the 'Wild' With High Volume Video Game Data," *Frontiers in Human Neuroscience* 15:777779 (`https://doi.org/10.3389/fnhum.2021.777779`, `https://pmc.ncbi.nlm.nih.gov/articles/PMC8720934/`). Raw accuracy plateaus early while motor acuity (speed-accuracy frontier) improves across sustained practice, justifying fire-gate/accuracy discipline (Stage 1) before transfer speed (Stage 5).
2. **Task-specific kinematics beyond Fitts's Law**: Donovan et al. (2022-11-29), "Assessment of human expertise and movement kinematics in first-person shooter games," *Frontiers in Human Neuroscience* 16:979293 (`https://doi.org/10.3389/fnhum.2022.979293`, `https://pmc.ncbi.nlm.nih.gov/articles/PMC9744923/`). Performance across target sizes deviates from a single Fitts's Law curve, requiring separate flick, tracking, and switching stages.
3. **Primary sub-movement accuracy predicts skill**: Warburton et al. (2023), "Kinematic markers of skill in first-person shooter video games," *PNAS Nexus* 2(8):pgad249 (`https://doi.org/10.1093/pnasnexus/pgad249`, `https://pmc.ncbi.nlm.nih.gov/articles/PMC10411933/`). Primary ballistic sub-movement mean and variability predict shooting skill, justifying explicit `overshoot_ratio` and `settle_time_ms` gating.
4. **High test-retest reliability of isolated drills**: Rogers et al. (2024), "KovaaK's aim trainer as a reliable metrics platform for assessing shooting proficiency in esports players: a pilot study," *Frontiers in Sports and Active Living* 6:1309991 (`https://doi.org/10.3389/fspor.2024.1309991`). Micro-flick, macro-flick, strafe tracking, and wall-peeking achieve ICC `0.947` to `0.995`.
5. **External target focus improves response**: Lamers James & O'Connor (2023), "Impact of focus of attention on aiming performance in the first-person shooter videogame Aim Lab," *PLOS ONE* 18(7):e0288937 (`https://doi.org/10.1371/journal.pone.0288937`). External target cueing lowers shot time without sacrificing accuracy, motivating pre-aim corner cueing in Stage 4.
6. **[Anecdotal / practitioner consensus, not peer-reviewed]**: Competitive aim-training communities (Voltaic Benchmarks, KovaaK's / Aim Lab playlists) sequence training as Static Clicking -> Smooth/Reactive Tracking -> Target Switching, prioritizing low overshoot and clean trigger confirmation before speed. All numeric thresholds below are calibrated to our measured Krunker `aim_bench.py`, `live_aim_model.md`, and `live_lobby_bot_measurement.md` runs.

### Half A: Learned NN progression (fixing the broken fire gate and transfer lag)

Every stage requires `AC-01..05` PASS (`occluded_delta == 0.0`, `reaction_latency_ms >= 150 ms` for normal/human-plausible, `ang_speed_p95_dps <= 900 deg/s`, `ang_speed_pitch_p95_dps <= 600 deg/s`, `track_err_mean_deg >= 0.35 deg`).

| Stage | Name | Drills (`aim_bench.py` / `aim_curriculum_drills.py`) | Entry condition | Exit condition (all required) |
| --- | --- | --- | --- | --- |
| A0 | Perception-gated stabilization | `occluded_probe`, `d1_acquire_rest` | Fresh or BC-initialized policy (`simbots_pro_nn` baseline: `31.8%` harness acc, `0.00%` `d2.first_shot_acc`) | `AC-01 == PASS`; `reaction_latency_ms` in `[150, 350] ms`; `ang_speed_p95_dps <= 900`; `ang_speed_pitch_p95_dps <= 600`; `d1.hit_acc >= 0.50` |
| A1 | Fire-gate discipline and static flick | `d1_acquire_rest`, `d2_flick_static`, `d4_reaction_pop` | Stage A0 exit met | `d2.first_shot_acc >= 0.55` (up from `0.00%`); `d4.first_shot_acc >= 0.50` (up from `1.0%`); `d2.ttfa_ms <= 350 ms`; `d5.overshoot_ratio <= 0.25`; `d5.settle_time_ms <= 300 ms` |
| A2 | Smooth and vertical strafe tracking | `d3_track_strafe`, `vertical_track` | Stage A1 exit met | `d3.track_err_mean_deg` in `[0.35, 2.2] deg`; `d3.track_err_p95_deg <= 5.0 deg`; `d3.track_hit_acc >= 0.80`; `ang_speed_pitch_p95_dps <= 600 deg/s` |
| A3 | Recoil control and miss recovery | `d6_spray_burst`, `d7_miss_recovery` | Stage A2 exit met | `d6.burst_acc >= 0.85`; `d6.burst_mean_err_deg <= 1.5 deg`; `d7.recovery_ms <= 150 ms`; `d7.recovery_hit_acc >= 0.85` |
| A4 | Pre-aim placement and peek discipline | `corner_preaim`, `d4_reaction_pop` | Stage A3 exit met | `preaim_error_deg <= 6.0 deg` (down from `30.7 deg` on `default_tactical_nn`); `d4.reaction_latency_ms` in `[150, 300] ms`; `d4.acc_500ms >= 0.75` |
| A5 | Cross-target transfer and live combat band | Full 8-drill suite + `krunkbots-harness` 1v1 (`ffa`) | Stage A4 exit met | `d8.transfer_ms <= 300 ms` (down from `504 ms` on `casual_nn`); `d8.acc_500ms >= 0.70` (up from `4.25%`); full-harness `aim_acc` in `[0.40, 0.58]` (human-plausible combat band, matching live `26% to 54%` ceiling); `AC-01..05 == PASS` |

### Half B: Live C11 calibration (staging from superhuman down to human-plausible)

Aligned directly with seat `76bdb6e0` (`docs/live_aim_model.md`) and `docs/live_lobby_bot_measurement.md` (`26.0%` Littletown CTF r2 to `53.8%` Burg KC; `38.3%` Subzero FFA; `34.3%` local `bot_test`):

| Target tier | `aim_latency_ms` (`bot_sense.c`) | `track_rate` yaw (`rad/ms` / `deg/s`) | `aim_pitch_rate` (`rad/ms` / `deg/s`) | `aim_overshoot` / `settle_ms` | `d3.track_err_mean_deg` target | `d8.transfer_ms` target | Live combat hit-rate target band |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` (0.65) | `260 ms` (`[220, 320]`) | `0.012` (`688 deg/s`) | `0.009` (`516 deg/s`) | `0.22` / `220 ms` | `2.5 to 4.5 deg` | `250 to 400 ms` | `24% to 32%` |
| `normal` (1.00, default live) | `160 ms` (`[150, 220]`) | `0.016` (`917 deg/s`) | `0.012` (`688 deg/s`) | `0.16` / `170 ms` | `1.2 to 2.4 deg` | `160 to 280 ms` | `32% to 44%` (matches live `38.3%` Subzero, `34.3%` local) |
| `hard` (1.80) | `90 ms` (`[90, 150]`) | `0.021` (`1203 deg/s`) | `0.016` (`917 deg/s`) | `0.10` / `130 ms` | `0.6 to 1.3 deg` | `110 to 200 ms` | `42% to 54%` (matches `53.8%` Burg KC) |
| `max` (3.00, cap) | `>= 50 ms` (raise from `25 ms` if human-plausible required) | `<= 0.028` (`1604 deg/s`) | `<= 0.022` (`1260 deg/s`) | `>= 0.04` / `80 ms` | `>= 0.35 deg` (prevent `0.07 deg` aimlock) | `>= 80 ms` (prevent `9.50 ms` snap) | `<= 60%` (strictly below `oracle_aimbot` `100%`) |

### Anti-rubber-band rule (`ARB-01`, mandatory)

Per `docs/adaptive_mechanics_study.md` and `docs/live_aim_model.md` (`match_locked`, verified by `bot_diversity_test: Anti-rubber-band: mid-match delta=0.0000`), a bot's aim tier and error parameters (`aim_latency_ms`, `aim_error`, `aim_overshoot`, `track_rate`, `aim_pitch_rate`) are **locked at round initialization (`game_bots_on_init`)** and MUST NEVER be degraded or boosted mid-match based on player score, deaths, kill streaks, or human joins. Deliberately making a bot aim worse mid-match to let a player win (rubber-banding) is prohibited. Skill staging occurs only across offline training stages or pre-round lobby tier selection.

---

## 4. Feature and reward plan

### 4.1 New aim features (`AIM_FEATURE_NAMES`, 12 entries)

Append-only 12-element aim observation block (`AIM_OBS_DIM = 12`) leaving `FEATURE_NAMES[0..47]` and `MODE_FEATURE_NAMES[0..15]` untouched:

| Offset | Name | Formula | Clamp | Skill(s) served |
| --- | --- | --- | --- | --- |
| 0 | `target_perceived_age` | `perceived_ms / 5000.0` (`0.0` if unperceived) | `[0.0, 1.0]` | `ttfa_ms`, `reaction_latency_ms` |
| 1 | `reaction_gate_ready` | `1.0` if `perceived_ms >= reaction_delay_ms` else `0.0` | `{0.0, 1.0}` | `AC-02` reaction floor |
| 2 | `prev_aim_dyaw` | `wrap_pi(yaw(k) - yaw(k-1)) / 0.35` | `[-1.0, 1.0]` | `overshoot_ratio`, `settle_time_ms` |
| 3 | `prev_aim_dpitch` | `(pitch(k) - pitch(k-1)) / 0.15` | `[-1.0, 1.0]` | `ang_speed_pitch_p95_dps` |
| 4 | `target_ang_vel_yaw` | `wrap_pi(true_yaw(k) - true_yaw(k-1)) / (dt_s * 6.0)` | `[-1.0, 1.0]` | `track_err_mean_deg` |
| 5 | `target_ang_vel_pitch` | `(true_pitch(k) - true_pitch(k-1)) / (dt_s * 4.0)` | `[-1.0, 1.0]` | Vertical tracking (`C11-08`) |
| 6 | `recoil_climb_rad` | `(recoil_anim_y * recoil_mlt) / 0.25` | `[0.0, 1.0]` | `recoil_comp_ratio`, `burst_acc` |
| 7 | `burst_shot_count` | `burst_shots / 10.0` | `[0.0, 1.0]` | `burst_len_shots` |
| 8 | `fire_cooldown_ratio` | `fire_cooldown_s / max(weapon_rate_s, 0.01)` | `[0.0, 1.0]` | `first_shot_acc`, `acc_200ms` |
| 9 | `last_shot_missed` | `1.0` if last shot missed while target perceived else `0.0` | `{0.0, 1.0}` | `recovery_ms` |
| 10 | `peek_corner_yaw_err` | `wrap_pi(corner_yaw - bot_yaw) / pi` (`0.0` if none) | `[-1.0, 1.0]` | `preaim_error_deg` |
| 11 | `secondary_threat_yaw_err` | `wrap_pi(sec_threat_yaw - bot_yaw) / pi` (`0.0` if none) | `[-1.0, 1.0]` | `transfer_ms` |

### 4.2 Reward shaping plan (fixing `trainer.py` degeneracies)

Current `python/trainer.py` (`BhopSimEnv.step`, lines 943-969) has three aim-learning defects:
1. **Center-staring degeneracy (`trainer.py:945`)**: `0.15 * max(0.0, cos(eyaw_err)) * max(0.0, cos(epitch_err))` pays `+4.5/s` for passively staring at target center without firing.
2. **Always-firing deadzone (`trainer.py:958-959`)**: misses between `0.14` and `0.35 rad` (`8.0` to `20.1 deg`) or pitch-only misses incur `0.0` penalty, reinforcing the broken `0.38 rad` fire gate.
3. **Anti-flick slew tax (`trainer.py:966`)**: `-0.05 * (|dyaw| + |dpitch|)` penalizes fast flicks linearly with angle moved.

Replacement aim reward `r_aim(k)` (active only when `target_perceived == true`, except pre-aim):
1. **Potential-based error reduction**: `Phi(k) = -1.2 * min(e_comb(k), 45.0) / 45.0`; `r_acquire(k) = 0.99 * Phi(k) - Phi(k-1)`. Staring at `e_comb = 0` yields `0.0` net reward per tick.
2. **Fire-gate and miss tax**: on `fired && hit`: `+0.80` (`+1.20` headshot), `+2.50` kill, `+0.35` recovery bonus if `last_shot_missed == 1` within `300 ms`. On `fired && !hit`: `-0.12 - 0.25 * min(e_comb(k) / 15.0, 1.0)` (strictly negative EV for every off-target shot, closing the `0.14..0.35 rad` deadzone). Firing while `!reaction_gate_ready` or `!target_perceived`: `-0.30`.
3. **Jerk and human-envelope penalty**: replace linear slew tax with `-0.03 * (|Delta_dyaw| + |Delta_dpitch|)` plus `-0.50` on any tick violating `AC-03`/`AC-04` angular speed bounds.
4. **Pre-aim bonus**: potential-based reduction on `|peek_corner_yaw_err|` (`scale = 0.25`) while `!target_perceived`.

---

## 5. Feature order constraint and Main Worker handoff

**Absolute invariant**: `FEATURE_NAMES` has 48 entries (`0..47`) and `MODE_FEATURE_NAMES` has 16 entries (`0..15`), matching in exact order across `python/trainer.py`, `KrunkRust/engine/kr-bots/src/features.rs`, `krbot2.rs`, `bot_nn.rs`, and `docs/defect_poc/poc_feature_parity.py` (exiting `0`).

**This seat did NOT edit `trainer.py`.** Request Main Worker to add versioned `KRBOT3` (`krunkbots-mlp-v3`, `48 + 16 + 12 + 8 = 84` inputs):
1. `/home/dev/src/krunkbots/python/trainer.py`:
   - Lines 39-50: add `WEIGHTS_SCHEMA_V3 = "krunkbots-mlp-v3"`, `KRBOT3_AIM_OBS_DIM = 12`, `KRBOT3_INPUT_DIM = 84`.
   - After line 70: append `AIM_FEATURE_NAMES: List[str]` (12 entries from Section 4.1); do NOT modify `FEATURE_NAMES[0..47]` or `MODE_FEATURE_NAMES[0..15]`.
   - Lines 943-969 (`BhopSimEnv.step`): replace lines 945, 958-959, and 966 with Section 4.2 reward shaping + recoil + perception gating.
2. `/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs` (or `krbot3.rs`): add `AIM_FEATURE_NAMES: [&str; 12]` and NaN-safe builder.
3. `/home/dev/src/krunkbots/docs/defect_poc/poc_feature_parity.py`: add check 5 asserting Rust `AIM_FEATURE_NAMES == trainer.AIM_FEATURE_NAMES` (len `12`) and NaN/Inf clamping parity.

---

## 6. Anti-cheat-aim rule (`AC-01`..`AC-05`) and C11-03 / C11-08 enforcement

- **C11-03 non-regression**: `bot_pick_roam` (`shared/src/bots.c:1651-1670`, previously lines 1363-1373) reads only aware entries in `bot->sense.threats[]`. In `shared/src/bot_sense.c`, `bot_sense_aim` derives targets strictly from `t->known` and returns unchanged if `!t` (verified by `bot_aim_test` `[aim_perception_rule]` and `aim_curriculum_drills.py` `occluded_probe`).
- **C11-08 closed**: `shared/src/bot_sense.c:624` computes 2D angular speed via `hypotf(bs_angle_delta(sense->aim_yaw, yaw), pitch - sense->aim_pitch)` and `aim_pitch_rate` caps pitch slew below yaw slew.
- **Automated invariants** (`aim_metrics.py::evaluate_anticheat_aim`, `aim_curriculum_drills.py --enforce-anticheat`):
  - `AC-01`: `occluded_max_delta == 0.0 rad`
  - `AC-02`: `reaction_latency_ms.median >= 150.0 ms` (normal/easy human-plausible band)
  - `AC-03`: `ang_speed_p95_dps <= 900.0 deg/s`
  - `AC-04`: `ang_speed_pitch_p95_dps <= 600.0 deg/s`
  - `AC-05`: `track_err_mean_deg >= 0.35 deg`
  - `ARB-01`: `match_locked == 1` (`mid_match_delta == 0.0`, zero mid-match aim rubber-banding)

---

## 7. Measurement harness usage

- Curriculum metric library & anti-cheat probe:
  - `/home/dev/src/krunkbots/python/aim_metrics.py`
  - `/home/dev/src/krunkbots/python/aim_curriculum_drills.py`
  - `/home/dev/src/krunkbots/python/aim_test.py` (5/5 unit + determinism tests passing)
- Full 8-drill x 12-model benchmark (19,200 episodes): `/home/dev/src/krunkbots/python/aim_bench.py`, `/home/dev/src/krunkbots/python/aim_models.py`, raw JSON `/var/tmp/krunk-data/aim_benchmark_results.json`.

```bash
# Run curriculum unit & determinism tests
python3 /home/dev/src/krunkbots/python/aim_test.py -v

# Run curriculum drill suite + anti-cheat gate (stage output on /var/tmp/krunk-data)
python3 /home/dev/src/krunkbots/python/aim_curriculum_drills.py \
  --seed 1337 --trials 8 \
  --json-out /var/tmp/krunk-data/aim_drills_baseline.json
```
