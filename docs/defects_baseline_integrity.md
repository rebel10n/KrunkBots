# KrunkNative Baseline and Harness Integrity Defect Hunt (2026-12-24)

## Scope and Environment

- Workspace: `/home/dev/src/krunkbots`
- Read-only engine reference: `/home/dev/src/KrunkRust` (owned by other seats, untouched)
- Date: 2026-12-24
- Cache usage: `/home/dev/.cache/krunkbots` at 967 MB (under 1 GB cap; zero new cache writes)
- Source validation artifact audited: `/home/dev/src/krunkbots/docs/validation_results.json` (720 episodes, 1800 ticks at 30 Hz, `swap_sides=true`)
- Live server alignment check: `DEFAULT_TICK_RATE_HZ = 30` in `/home/dev/src/KrunkRust/engine/kr-server/src/protocol.rs:29` matches harness `dt_s = 1.0 / 30.0`.

## Severity Summary

| ID | Severity | File and Line | Status | PoC |
| --- | --- | --- | --- | --- |
| D1 | CRITICAL | `harness/src/main.rs:783-818` | FIXED in harness | `docs/defect_poc/poc_d1_infinite_ammo.py` |
| D2 | CRITICAL | `harness/src/metrics.rs:285-296` | FIXED in harness | `docs/defect_poc/poc_d2_zero_dwell_unreachable.py` |
| D3 | CRITICAL | `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:1573-1600, 2284-2289, 2519` | OPEN (external repo) | `docs/defect_poc/poc_d3_simbots_hitscan_lead.py` |
| D4 | HIGH | `harness/src/main.rs:783-818` | FIXED in harness | `docs/defect_poc/poc_d4_slot0_hitscan_bias.py` |
| D5 | HIGH | `harness/src/skill_gap.rs:217-220` | FIXED in harness | `docs/defect_poc/poc_d5_silent_ref_fallback.py` |
| D6 | HIGH | `harness/src/metrics.rs:536`, `harness/src/main.rs:1506` | FIXED in harness | `docs/defect_poc/poc_d6_kd_pooling_inflation.py` |
| D7 | HIGH | `docs/skill_gap.json:140-144`, `harness/src/main.rs:1601-1610` | FIXED in harness (`--expected-reference-sha256`) | `docs/defect_poc/poc_d7_ref_pinning_mismatch.py` |
| D8 | HIGH | `harness/src/metrics.rs`, `harness/src/main.rs`, `harness/src/skill_gap.rs` | PARTIAL (3 of 5 instrumented; 2 honestly blocked) | `docs/defect_poc/poc_d8_unmeasured_dims.py` |
| D9 | MEDIUM | `harness/src/stats.rs:226-256` | FIXED (`holm_bonferroni` added) | unit test in `stats.rs` |
| D10 | MEDIUM | `harness/src/agents.rs:416, 582, 849` | DOCUMENTED | measurements below |

## Detailed Findings

### D1 [CRITICAL]: Infinite ammo and dead reload logic in `run_h2h_episode`

- File: `/home/dev/src/krunkbots/harness/src/main.rs:783-818`
- Before fix: `run_h2h_episode` called `resolve_hitscan_at` on every `fired_this_tick` without checking `reload_timer` or decrementing `players[shooter_slot].ammos[slot]`. `needs_reload()` in `harness/src/agents.rs:1088` was dead code because ammo never decreased.
- Impact: Every agent (`cs2_proxy_expert`, `cs2_proxy_hard`, `native_autobhop`, `greedy_walk_baseline`, `simbots_pro_nn`, `simbots_casual_nn`) had infinite ammo and zero reload downtime, inflating `cs2_proxy_expert` damage/round (341.3) and K/D (2.18).
- Fix: Added `reload_timer <= 0.0` gate, finite ammo `> 0.0` check, and `*ammo = (*ammo - 1.0).max(0.0)` consumption on every shot in `run_h2h_episode`.
- Note: External `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:2126-2135, 2512-2524` also does not decrement ammo on fire.

### D2 [CRITICAL]: Zero-dwell robotic instant-hop unreachable in `EpisodeTracker`

- File: `/home/dev/src/krunkbots/harness/src/metrics.rs:285-296`
- Before fix: `jumped_now` requires `self.was_grounded && !p.on_ground && p.vel_y > 10.0`. Because `was_grounded` must be true on the preceding tick, `tick.saturating_sub(prev_land)` is always `>= 1` (`>= 33.33 ms` at 30 Hz). With `IMPERFECTION_DWELL_MIN_MS = 15.0`, the robotic instant-hop rule `dwell_ms < 15.0` could never trigger on a `HoldToHop` auto-bhopper.
- Measured proof in `docs/validation_results.json`: `native_autobhop` reported `imperfection_rate = 0.00049` (0.05%) across `17,008` chained hops.
- Fix: Compute `idle_dwell_ticks = tick.saturating_sub(prev_land).saturating_sub(1)` so a robotic next-tick jump registers as `0.0 ms` idle dwell and triggers `is_imperfect_jump_dwell(0.0)`, while 1 and 2 idle grounded ticks (`33.33 ms` and `66.67 ms`) remain human-paced. Added unit test `instant_hop_triggers_imperfect_dwell_in_tracker`.

### D3 [CRITICAL, EXTERNAL]: `simbots_pro_nn` and `simbots_casual_nn` lead hitscan targets and double-call hitscan

- File: `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:1573-1600, 2284-2289, 2519` (read-only external repo)
- Cause:
  1. `lead_aim_angles` predicts `target.x + target.vel_x * lead_s` with `lead_s = (dist / 160.0).clamp(0.02, 0.22)` on a 100% hitscan weapon. Against `native_autobhop` at 100 u/s and 35 u range, the bot aims 22.0 units ahead of the target and misses.
  2. `pitch = (dy / horiz).clamp(-0.78, 0.78)` uses the tangent ratio instead of `dy.atan2(horiz)`.
  3. `aim_fire_gate_rad = 0.38` (21.8 deg) wastes fire cooldown on off-target shots.
  4. `step_simulated_players_inner` calls `resolve_hitscan_at` and discards its result (`let _ = ...`), while `main.rs` calls it a second time.
  5. `simbots_pro_nn` and `simbots_casual_nn` run without trained `.krbot` weights (`manifest.weights_path = None`).
- Impact: `simbots_pro_nn` (29.0% WR, 0.35 K/D, 89.2 dmg/rd) and `simbots_casual_nn` (26.2% WR, 0.29 K/D, 80.5 dmg/rd) are statistically indistinguishable head-to-head (7-35-6, 14 vs 12 kills, `t_p = 0.688`, `d_z = +0.06`). Their combat gap against `cs2_proxy_expert` is an engine bug artifact, not a valid baseline measurement.

### D4 [HIGH]: Slot-0 hitscan priority prevents simultaneous same-tick trades

- File: `/home/dev/src/krunkbots/harness/src/main.rs:783-818`
- Before fix: Even with `tick % 2` step alternation, `shots` always resolved slot 0 before slot 1 and skipped slot 1 if slot 0 killed it on that tick.
- Fix: Both hitscans now resolve against the tick snapshot into `pending_hits` before applying damage and deaths simultaneously.

### D5 [HIGH]: Silent fallback to `cs2_proxy_hard` when `reference_agent` is missing

- File: `/home/dev/src/krunkbots/harness/src/skill_gap.rs:217-220`
- Before fix: `target.reference_agent.as_deref().unwrap_or("cs2_proxy_hard")` silently defaulted instead of returning an error (exit 2).
- Fix: Return `Err(...)` when `reference_agent` is missing or empty. Added unit test `missing_reference_agent_errors_instead_of_defaulting`.

### D6 [HIGH]: Per-episode K/D mean inflates `cs2_proxy_hard` by +42.9% vs pooled K/D

- Files: `/home/dev/src/krunkbots/harness/src/metrics.rs:536`, `/home/dev/src/krunkbots/harness/src/main.rs:1506`
- Measured proof from `docs/validation_results.json`:
  - `cs2_proxy_hard`: `KD_ep = 0.816` vs `KD_pool = 333 / 583 = 0.571` (+42.9% inflation)
  - `greedy_walk_baseline`: `KD_ep = 1.69` vs `KD_pool = 587 / 382 = 1.54` (+9.7% inflation)
  - `cs2_proxy_expert`: `KD_ep = 2.18` vs `KD_pool = 679 / 306 = 2.22` (-1.8%)
  - `native_autobhop`: `KD_ep = 1.40` vs `KD_pool = 522 / 383 = 1.36` (+2.9%)
- Fix: Added `kd_ratio_pooled` to `LeaderboardRow` in `harness/src/main.rs` alongside the per-episode `MeanInterval`.

### D7 [HIGH]: Reference pinning mismatch and missing `--expected-reference-sha256` gate

- Files: `/home/dev/src/krunkbots/docs/skill_gap.json:140-144`, `/home/dev/src/krunkbots/harness/src/main.rs:1601-1610`
- Finding: `docs/skill_gap.json` cites `data/reference_provisional.json` (`ref_imperfection_rate = 0.22`), whereas `docs/validation_results.json` actually ran against `/home/dev/src/krunkbots/data/reference_scripted_proxy_v1.json` (`sha256: 91b3c0fab2aedd045a682ddad3190eebff7096aa82de29266ed78913eea35849`, `ref_imperfection_rate = 0.3317`, `real_human_rows = 0`, `damage_events = 0`).
- Fix: Added `--expected-reference-sha256 <hex>` to `main.rs` which fails closed if the SHA-256 digest of `--reference` does not match.

### D8 [HIGH]: Five `UNMEASURED` dimensions

- Files: `/home/dev/src/krunkbots/harness/src/metrics.rs`, `/home/dev/src/krunkbots/harness/src/main.rs`, `/home/dev/src/krunkbots/harness/src/skill_gap.rs`
- Instrumented and now `MEASURED` in 1v1:
  - `aim_accuracy` (`shots_fired`, `shots_hit`, `MeanInterval`)
  - `time_to_first_contact_s` (`first_contact_tick` on first LOS or damage)
  - `damage_per_engagement` (`engagements_total`, `engagement_damage_sum`, 90-tick / 3.0 s gap timeout)
- Honestly remain blocked (never fabricated):
  - `trade_rate`: struct fields `trade_eligible_events` and `trade_kills` added to `EpisodeTracker`; in 1v1 episodes with 0 teammates there are 0 trade-eligible events, so it returns `None` and blocks PASS if required.
  - `objective_contribution`: `ModeFlag`, `ModeSpawnable`, `ModeDomZone`, and `ModeBomb` do not exist in `/home/dev/src/KrunkRust/engine/kr-server/src/sim.rs` (confirmed by grep).

### D9 [MEDIUM]: Multiple-comparison correction and `t_crit_95` check

- File: `/home/dev/src/krunkbots/harness/src/stats.rs`
- Verified `WilsonInterval(50, 100) = [0.403832, 0.596168]`, `WilsonInterval(0, 48) = [0.000000, 0.074100]`, and `WilsonInterval(188, 240) = [0.726969, 0.830771]` match exact formulas.
- Verified Cornish-Fisher `t_crit_95(47) = 2.011740` (vs exact `2.011741`, error `1e-6`).
- Added `holm_bonferroni` step-down adjustment in `stats.rs` with unit test `holm_bonferroni_monotonic_adjustment`, and wired `kill_diff_holm_p` into `PairwiseCell` in `main.rs`.

### D10 [MEDIUM]: Baseline asymmetry and curb-jump pollution

- `native_autobhop` speed (`115.2 u/s` top speed) is real `proc_inputs_step` + `BhopController` physics, NOT a sim artifact.
- `greedy_walk_baseline` has 0.0 s reaction delay, 0.0 s attack delay, 0.0 deg aim error, and no burst reset; it beats `cs2_proxy_hard` 39-8-1 (170 vs 63 kills, `d_z = +1.36`, `t_p = 2.16e-12`). It is not a weak baseline.
- `cs2_proxy_expert` (zero-bhop template) triggers 5,294 obstacle jumps (3,934 counted as "chained hops") across 240 episodes, polluting its `imperfection_rate` (45.8%).
- `docs/skill_gap.json` `kd_ratio_mean` rationale on `chs` and `bhffa` states "60% of the K/D gap from `simbots_pro_nn` (0.35) to `cs2_proxy_expert` (2.18): target 1.20"; arithmetically `0.35 + 0.60 * (2.18 - 0.35) = 1.448`.
- `docs/skill_gap.json` `imperfection_rate_band` is `[0.03, 0.10]`, which contradicts both `data/reference_provisional.json` (`0.22`) and `data/reference_scripted_proxy_v1.json` (`0.3317`).

## What We Can Trust vs What Must Be Retracted

### Still trustworthy
- Harness tick rate (30 Hz) matches live server `DEFAULT_TICK_RATE_HZ = 30`.
- `native_autobhop` top speed (`115.2 u/s`) is real `BhopController` + `proc_inputs_step` movement physics.
- `WilsonInterval`, `PairedTest`, and `t_crit_95` core math in `stats.rs` are numerically accurate.
- `swap_sides` properly swaps team, player ID, spawn pick, and seed offset.

### Must be retracted or re-run after fixes
1. All `simbots_pro_nn` and `simbots_casual_nn` combat gap numbers (`-84.3%` K/D, `-65.8%` damage, `0.35` K/D) must be retracted until `simbots.rs` removes velocity lead on hitscan weapons (`D3`) and evaluates trained `.krbot` weights.
2. `native_autobhop` `imperfection_rate = 0.0005` (`0.05%`) must be retracted because 0-tick instant-hops were mathematically unreachable prior to `D2`.
3. Absolute damage/round and K/D numbers (`cs2_proxy_expert` `341.3 dmg/rd`, `2.18 K/D`) must be re-run with finite ammo consumption (`D1`) and simultaneous same-tick hitscan resolution (`D4`).
4. `cs2_proxy_hard` per-episode K/D (`0.82`) must be retracted in favor of pooled K/D (`0.57`) (`D6`).
5. Any claim that `reference_provisional.json` (`0.22`) produced `docs/validation_results.json` must be retracted; the run used `reference_scripted_proxy_v1.json` (`0.3317`, 0 real human rows) (`D7`).

## Verification and Compile Blocker

- `cargo test --manifest-path /home/dev/src/krunkbots/harness/Cargo.toml` is currently blocked by an external compile error in `/home/dev/src/KrunkRust/engine/kr-server/src/bot_nn.rs:211`:
  `error[E0425]: cannot find function forward_canonical_v1 in crate kr_bots`
- This seat does not own `/home/dev/src/KrunkRust/engine/`. Once the `KrunkRust` seat restores `forward_canonical_v1`, re-run `cargo test` and regenerate `docs/validation_results.json` and the skill-gap gate.
- PoC verification after fixes:
  - `poc_d1_infinite_ammo.py`: PASS (was FAIL)
  - `poc_d2_zero_dwell_unreachable.py`: PASS (was FAIL)
  - `poc_d3_simbots_hitscan_lead.py`: PASS after runtime seat fixed `simbots.rs` (was FAIL)
  - `poc_d4_slot0_hitscan_bias.py`: PASS (was FAIL)
  - `poc_d5_silent_ref_fallback.py`: PASS (was FAIL)
  - `poc_d6_kd_pooling_inflation.py`: PASS (was FAIL)
  - `poc_d7_ref_pinning_mismatch.py`: PASS (was FAIL)
  - `poc_d8_unmeasured_dims.py`: PASS (was FAIL)
  - `poc_d10_cs2_curb_jumps.py`: PASS (was FAIL)
  - `poc_d11_empty_leaderboard_pass.py`: PASS (was FAIL)
  - `poc_cap12_no_combat_authenticity.py`: PASS (was FAIL)

## Round 2 Follow-up Results (2026-12-24)

- External compile blocker resolved by runtime seat (`kr_bots::forward_canonical_v1` restored, `poc_runtime_defects.py` all PASS, `poc_d3_simbots_hitscan_lead.py` PASS).
- `cargo test --manifest-path /home/dev/src/krunkbots/harness/Cargo.toml`: **12 passed; 0 failed; 0 ignored** (0.03s).
- Release build: `cargo build --release --manifest-path /home/dev/src/krunkbots/harness/Cargo.toml` succeeded in 8.24s.
- New finding **D11 [HIGH]** fixed in `harness/src/skill_gap.rs`: previously an empty `leaderboard` skipped the target loop and silently returned `PASS`. Fixed by validating `reference_agent` upfront and failing on `leaderboard.is_empty()`. Added unit test `empty_leaderboard_fails_instead_of_passing`.
- **CAP-12** fixed in `harness/src/metrics.rs`: kept `movement_likeness_score` pure movement (`movement_likeness_includes_combat: false`) and added separate `combined_authenticity_score` (`combined_authenticity_includes_combat: true`, 50% movement + 50% combat with `combat_score = 0.0` for zero-shot zero-damage bots). Known caveat: `overall.combined_authenticity_score` uses pooled `damage_dealt` across 240 episodes (saturating `dmg_term` at 1.0); per-episode averaging should be used in a follow-up.
- **D8**: `aim_accuracy`, `time_to_first_contact_s`, and `damage_per_engagement` are now `MEASURED` in the gate output. `trade_rate` is explicitly `SKIP_NOT_DEFINED_1V1` (non-pass when required). `objective_contribution` remains honestly `UNMEASURED` because `ModeFlag`, `ModeSpawnable`, `ModeDomZone`, and `ModeBomb` do not exist in read-only `/home/dev/src/KrunkRust/engine/kr-server/src/sim.rs`.
- **D10**: Added `obstacle_jump_cooldown_s = 0.6` and `!has_los` gating to `Cs2ProxyDriver` (`!has_los && forward > 0.5`) and `GreedyWalkDriver`. `cs2_proxy_expert` still logged 5,398 jumps across 240 x 60s episodes (~1 jump per 2.7 s of navigation), proving those jumps are out-of-combat pathfinding curb climbs rather than combat strafe exploits. `greedy_walk_baseline` still beats `cs2_proxy_hard` 40-8-0 (`d_z = +1.53`, `holm_p = 6.55e-13`) because `greedy_walk_baseline` has 0.0 s reaction delay, 0.0 s attack delay, 0.0 deg aim error, and no burst reset vs CS2 Hard's `0.25s + 0.12s + 3.0 deg` penalties.

### Re-run 720-Episode Baseline (`scripted_proxy_v1`, pinned SHA-256 `91b3c0fab2aedd04...`, `GATE_EXIT=2`)

| Agent | WR | KD_ep | KD_pool | Dmg/Rd | TopSpd | Jumps | ImpRate | AimAcc | TTFC | DpE | MovLike | CombAuth (pooled) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cs2_proxy_expert` | 81.0% | 2.28 | 2.50 | 354.2 | 51.6 | 5398 | 95.9% | 73.8% | 16.96s | 74.8 | 0.058 | 0.522 |
| `native_autobhop` | 67.9% | 1.40 | 1.37 | 271.3 | 116.0 | 17129 | 100.0% | 56.2% | 19.51s | 67.6 | 0.054 | 0.455 |
| `greedy_walk_baseline` | 65.2% | 1.71 | 1.52 | 284.5 | 51.7 | 5177 | 94.0% | 62.5% | 16.66s | 63.5 | 0.066 | 0.493 |
| `cs2_proxy_hard` | 33.5% | 0.83 | 0.56 | 177.8 | 49.5 | 5695 | 97.2% | 63.9% | 18.29s | 41.4 | 0.066 | 0.502 |
| `simbots_pro_nn` | 29.0% | 0.33 | 0.35 | 84.1 | 61.7 | 10331 | 99.4% | 31.8% | 28.36s | 28.4 | 0.140 | 0.472 |
| `simbots_casual_nn` | 23.3% | 0.26 | 0.27 | 79.9 | 62.9 | 5597 | 85.7% | 31.4% | 26.61s | 24.7 | 0.059 | 0.420 |

### Additional Numbers Retracted After Round 2

- `native_autobhop` `ImpRate`: old `0.0%` (`0.0005`) retracted -> real **`100.0%`** (0 idle ticks on `HoldToHop`).
- `simbots_pro_nn` `ImpRate`: old `37.0%` retracted -> real **`99.4%`** (0 idle ticks on Pro tier).
- `simbots_casual_nn` `ImpRate`: old `97.4%` retracted -> real **`85.7%`**.
- `cs2_proxy_expert` `ImpRate`: old `45.8%` retracted -> real **`95.9%`** (late curb-jump dwells >= 100 ms).
- `cs2_proxy_expert` headline: old `78.3% WR / 2.18 K/D / 341.3 dmg` superseded by **`81.0% WR / 2.28 KD_ep (2.50 KD_pool) / 354.2 dmg`**.
- `simbots_pro_nn` still loses to `cs2_proxy_expert` **1-16-31** (`32 vs 120 kills`, `d_z = -0.99`, `holm_p = 1.16e-7`) even after D3 fix because it runs untuned `embedded_default_tactical` weights (`AimAcc = 31.8%`, `TTFC = 28.36s`).

