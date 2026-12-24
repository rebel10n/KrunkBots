# KrunkNative Bot Skill Gap Report and Enforced Targets

Date: 2026-12-24
Machine-readable companion: `/home/dev/src/krunkbots/docs/skill_gap.json`.
Source run: `/home/dev/src/krunkbots/docs/validation_results.json` (720 side-swapped episodes, 6 maps with 3 held-out, 4 seeds `101,202,303,404`, 1800 ticks at 30 Hz, loadavg `92.53 86.57 73.07 58/7813 569202`).
Enforced via: `krunkbots-harness --skill-gap /home/dev/src/krunkbots/docs/skill_gap.json` (uses `harness/src/stats.rs` `WilsonInterval`, `MeanInterval`, `PairedTest`).

## 1. Reference Baselines and Disclosure

- `cs2_proxy_expert` (Option B CS2-behaviour proxy, NOT Valve CS2): `78.3%` WR (`ci95_low=0.727, ci95_high=0.831`), `2.18` K/D, `341.3` damage/round, `47.1%` imperfection rate.
- `cs2_proxy_hard` (Option B CS2-behaviour proxy, NOT Valve CS2): `33.8%` WR (`ci95_low=0.281, ci95_high=0.399`), `0.82` K/D, `178.5` damage/round, `47.7%` imperfection rate.
- `scripted_proxy_reference` (`data/reference_provisional.json`): `provisional: true`, `ref_imperfection_rate = 0.22` in the file (0 real human rows). All `human_likeness_prov` values are tagged `PROV`.
- Current KrunkNative bots (240 episodes each): `native_autobhop` `67.9%` WR (`1.40` K/D, `0.0%` imperfection), `greedy_walk_baseline` `64.8%` WR (`1.69` K/D), `simbots_pro_nn` `29.0%` WR (`0.35` K/D, embedded default weights), `simbots_casual_nn` `26.2%` WR (`0.29` K/D).

## 2. Per-Dimension Skill Gap vs `cs2_proxy_expert` (n=48 Side-Swapped Pairs)

Dimensions are computed directly from the 48 matched side-swapped head-to-head episodes in `docs/validation_results.json` using the exact formulas of `harness/src/stats.rs::PairedTest` (`t_p_two_sided`, `sign_p_two_sided`, `cohens_dz`).

| Bot | Dimension | Bot Mean | Ref Mean | Abs Gap | Rel Gap | `t_p_two_sided` | `cohens_dz` | `sign_p_two_sided` | Sig (p<0.05) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_autobhop` | `kd_ratio` | 0.616 | 1.040 | -0.424 | -40.7% | 5.389e-04 | -0.54 | 4.551e-03 | YES |
| `native_autobhop` | `damage_per_round` | 237.979 | 288.708 | -50.729 | -17.6% | 1.584e-04 | -0.59 | 1.822e-04 | YES |
| `native_autobhop` | `time_to_first_death_s` | 19.368 | 26.690 | -7.322 | -27.4% | 1.411e-02 | -0.37 | 1.173e-01 | YES |
| `native_autobhop` | `mean_life_s` | 20.829 | 26.603 | -5.774 | -21.7% | 4.164e-03 | -0.43 | 1.951e-04 | YES |
| `native_autobhop` | `survivability_ratio` | 0.861 | 0.907 | -0.046 | -5.0% | 3.242e-04 | -0.56 | 1.951e-04 | YES |
| `native_autobhop` | `top_speed_ups` | 112.922 | 51.296 | +61.626 | +120.1% | 1.335e-20 | +2.30 | 8.363e-12 | YES |
| `native_autobhop` | `landing_accuracy` | 0.878 | 0.576 | +0.301 | +52.2% | 7.399e-07 | +0.82 | 1.832e-06 | YES |
| `native_autobhop` | `speed_retention_ratio` | 1.102 | 0.869 | +0.234 | +26.9% | 7.403e-05 | +0.63 | 2.781e-09 | YES |
| `native_autobhop` | `strafe_alignment_rate` | 0.743 | 0.235 | +0.508 | +216.3% | 8.387e-14 | +1.50 | 5.116e-12 | YES |
| `native_autobhop` | `jump_interval_error_ms` | 33.364 | 375.187 | -341.823 | -91.1% | 4.155e-09 | -1.04 | 1.455e-11 | YES |
| `native_autobhop` | `imperfection_rate` | 0.000 | 0.419 | -0.419 | -99.9% | 4.981e-10 | -1.13 | 1.455e-11 | YES |
| `native_autobhop` | `human_likeness_score` | 0.070 | 0.080 | -0.010 | -12.1% | 2.684e-01 | -0.16 | 1.000e+00 | no |
| `greedy_walk_baseline` | `kd_ratio` | 0.803 | 1.260 | -0.458 | -36.3% | 4.406e-04 | -0.55 | 5.335e-04 | YES |
| `greedy_walk_baseline` | `damage_per_round` | 265.375 | 342.125 | -76.750 | -22.4% | 6.034e-06 | -0.74 | 8.241e-04 | YES |
| `greedy_walk_baseline` | `time_to_first_death_s` | 15.859 | 18.986 | -3.127 | -16.5% | 1.491e-01 | -0.21 | 6.587e-01 | no |
| `greedy_walk_baseline` | `mean_life_s` | 16.146 | 19.801 | -3.655 | -18.5% | 1.915e-03 | -0.47 | 5.351e-04 | YES |
| `greedy_walk_baseline` | `survivability_ratio` | 0.861 | 0.891 | -0.031 | -3.5% | 2.697e-04 | -0.57 | 5.351e-04 | YES |
| `greedy_walk_baseline` | `top_speed_ups` | 52.153 | 51.862 | +0.290 | +0.6% | 8.192e-01 | +0.03 | 1.000e+00 | no |
| `greedy_walk_baseline` | `landing_accuracy` | 0.594 | 0.651 | -0.058 | -8.8% | 2.645e-01 | -0.16 | 3.570e-02 | no |
| `greedy_walk_baseline` | `speed_retention_ratio` | 0.916 | 0.914 | +0.001 | +0.1% | 9.776e-01 | +0.00 | 1.328e-02 | no |
| `greedy_walk_baseline` | `strafe_alignment_rate` | 0.000 | 0.257 | -0.257 | -100.0% | 6.845e-07 | -0.83 | 1.490e-08 | YES |
| `greedy_walk_baseline` | `jump_interval_error_ms` | 393.088 | 417.176 | -24.088 | -5.8% | 7.181e-01 | -0.05 | 1.000e+00 | no |
| `greedy_walk_baseline` | `imperfection_rate` | 0.501 | 0.473 | +0.028 | +5.9% | 6.470e-01 | +0.07 | 6.271e-01 | no |
| `greedy_walk_baseline` | `human_likeness_score` | 0.072 | 0.073 | -0.001 | -1.7% | 8.916e-01 | -0.02 | 4.709e-01 | no |
| `cs2_proxy_hard` | `kd_ratio` | 0.206 | 3.771 | -3.565 | -94.5% | 2.148e-18 | -2.02 | 1.137e-13 | YES |
| `cs2_proxy_hard` | `damage_per_round` | 121.646 | 452.833 | -331.188 | -73.1% | 1.181e-18 | -2.05 | 1.137e-13 | YES |
| `cs2_proxy_hard` | `time_to_first_death_s` | 13.995 | 39.140 | -25.144 | -64.2% | 8.571e-15 | -1.61 | 5.116e-12 | YES |
| `cs2_proxy_hard` | `mean_life_s` | 14.172 | 34.417 | -20.244 | -58.8% | 2.436e-16 | -1.78 | 1.137e-13 | YES |
| `cs2_proxy_hard` | `survivability_ratio` | 0.807 | 0.958 | -0.151 | -15.8% | 1.734e-18 | -2.03 | 1.137e-13 | YES |
| `cs2_proxy_hard` | `top_speed_ups` | 48.489 | 51.866 | -3.377 | -6.5% | 2.492e-02 | -0.33 | 5.946e-02 | YES |
| `cs2_proxy_hard` | `landing_accuracy` | 0.518 | 0.581 | -0.064 | -10.9% | 3.219e-01 | -0.14 | 5.424e-01 | no |
| `cs2_proxy_hard` | `speed_retention_ratio` | 0.805 | 0.874 | -0.069 | -7.9% | 1.330e-01 | -0.22 | 5.601e-01 | no |
| `cs2_proxy_hard` | `strafe_alignment_rate` | 0.190 | 0.293 | -0.103 | -35.3% | 9.249e-02 | -0.25 | 5.010e-02 | no |
| `cs2_proxy_hard` | `jump_interval_error_ms` | 340.792 | 342.807 | -2.015 | -0.6% | 9.714e-01 | -0.01 | 2.912e-01 | no |
| `cs2_proxy_hard` | `imperfection_rate` | 0.484 | 0.432 | +0.052 | +12.0% | 4.211e-01 | +0.12 | 1.000e+00 | no |
| `cs2_proxy_hard` | `human_likeness_score` | 0.079 | 0.082 | -0.003 | -3.2% | 7.900e-01 | -0.04 | 4.709e-01 | no |
| `simbots_pro_nn` | `kd_ratio` | 0.337 | 2.146 | -1.809 | -84.3% | 1.612e-08 | -0.98 | 2.463e-07 | YES |
| `simbots_pro_nn` | `damage_per_round` | 95.688 | 279.562 | -183.875 | -65.8% | 3.161e-09 | -1.05 | 2.272e-07 | YES |
| `simbots_pro_nn` | `time_to_first_death_s` | 25.753 | 42.376 | -16.623 | -39.2% | 1.954e-06 | -0.78 | 1.911e-04 | YES |
| `simbots_pro_nn` | `mean_life_s` | 25.502 | 39.427 | -13.924 | -35.3% | 4.002e-06 | -0.75 | 2.463e-07 | YES |
| `simbots_pro_nn` | `survivability_ratio` | 0.885 | 0.962 | -0.077 | -8.0% | 5.600e-08 | -0.93 | 2.463e-07 | YES |
| `simbots_pro_nn` | `top_speed_ups` | 64.351 | 51.621 | +12.730 | +24.7% | 2.332e-09 | +1.06 | 1.514e-09 | YES |
| `simbots_pro_nn` | `landing_accuracy` | 0.923 | 0.609 | +0.314 | +51.5% | 1.530e-08 | +0.98 | 1.522e-05 | YES |
| `simbots_pro_nn` | `speed_retention_ratio` | 1.172 | 0.894 | +0.278 | +31.2% | 1.813e-08 | +0.98 | 8.363e-12 | YES |
| `simbots_pro_nn` | `strafe_alignment_rate` | 1.000 | 0.297 | +0.703 | +236.9% | 2.701e-20 | +2.26 | 5.684e-14 | YES |
| `simbots_pro_nn` | `jump_interval_error_ms` | 176.048 | 455.287 | -279.240 | -61.3% | 1.101e-05 | -0.71 | 2.930e-02 | YES |
| `simbots_pro_nn` | `imperfection_rate` | 0.370 | 0.521 | -0.151 | -29.0% | 2.171e-02 | -0.34 | 1.114e-01 | YES |
| `simbots_pro_nn` | `human_likeness_score` | 0.220 | 0.075 | +0.145 | +194.1% | 1.164e-11 | +1.29 | 1.368e-08 | YES |
| `simbots_casual_nn` | `kd_ratio` | 0.241 | 2.677 | -2.437 | -91.0% | 9.964e-11 | -1.19 | 1.077e-09 | YES |
| `simbots_casual_nn` | `damage_per_round` | 91.500 | 343.062 | -251.562 | -73.3% | 8.298e-12 | -1.30 | 2.838e-10 | YES |
| `simbots_casual_nn` | `time_to_first_death_s` | 22.975 | 48.940 | -25.965 | -53.0% | 1.218e-10 | -1.19 | 6.678e-08 | YES |
| `simbots_casual_nn` | `mean_life_s` | 22.095 | 42.750 | -20.655 | -48.3% | 5.490e-09 | -1.03 | 1.077e-09 | YES |
| `simbots_casual_nn` | `survivability_ratio` | 0.860 | 0.969 | -0.109 | -11.2% | 2.472e-10 | -1.16 | 1.077e-09 | YES |
| `simbots_casual_nn` | `top_speed_ups` | 63.521 | 51.037 | +12.485 | +24.5% | 4.425e-09 | +1.04 | 6.240e-07 | YES |
| `simbots_casual_nn` | `landing_accuracy` | 0.731 | 0.657 | +0.073 | +11.1% | 8.670e-02 | +0.25 | 3.123e-01 | no |
| `simbots_casual_nn` | `speed_retention_ratio` | 0.991 | 0.881 | +0.110 | +12.5% | 1.056e-02 | +0.38 | 2.088e-03 | YES |
| `simbots_casual_nn` | `strafe_alignment_rate` | 1.000 | 0.243 | +0.757 | +311.2% | 4.659e-23 | +2.65 | 1.421e-14 | YES |
| `simbots_casual_nn` | `jump_interval_error_ms` | 343.838 | 405.503 | -61.665 | -15.2% | 2.546e-01 | -0.17 | 8.854e-01 | no |
| `simbots_casual_nn` | `imperfection_rate` | 0.999 | 0.509 | +0.489 | +96.0% | 1.731e-11 | +1.27 | 2.910e-11 | YES |
| `simbots_casual_nn` | `human_likeness_score` | 0.057 | 0.080 | -0.022 | -28.3% | 6.567e-02 | -0.27 | 8.854e-01 | no |

## 3. Dimensions Not Yet Measurable in the 1v1 Harness

These dimensions are explicitly NOT fabricated. They require instrumentation in `harness/` or `engine/kr-server/`:

| Dimension | Status | Missing Instrumentation |
| --- | --- | --- |
| `aim_accuracy` | `not_measured_in_1v1_harness` | shots_fired and shots_hit counters in harness/src/metrics.rs::EpisodeTracker |
| `time_to_first_contact_s` | `not_measured_in_1v1_harness` | first_damage_or_los_tick in harness/src/main.rs::run_h2h_episode |
| `trade_rate` | `not_applicable_1v1` | multi-player team harness (NvN) and 3 s revenge-kill window |
| `damage_per_engagement` | `not_measured_in_1v1_harness` | engagement segmentation by damage gap in harness/src/metrics.rs |
| `objective_contribution` | `blocked_missing_sim_entities` | ModeFlag, ModeSpawnable, ModeDomZone, ModeBomb in engine/kr-server/src/sim.rs |

## 4. Per-Mode Enforced Targets (38-Row `KRBOT2` Mode Table)

Active targets apply to the 10 `harness_ready` modes. The remaining 28 modes cannot be simulated with full objective rules yet and are marked `blocked_missing_sim_entities` or `excluded_non_combat` with zero fabricated targets.

| ID | Key | Status | Wave | Eps | `win_rate_wilson.ci95_low` | `kd_ratio.ci95_low` | `damage_per_round.ci95_low` | `top_speed_ups.ci95_low` | `kill_diff_paired` vs `cs2_proxy_hard` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | `ffa` | `active` | 1 | 100000 | >= 0.55 | >= 1.40 | >= 280.0 | >= 60.0 | t_p<0.01, sign_p<0.01, d_z>=0.50 |
| 1 | `tdm` | `active` | 1 | 100000 | >= 0.55 | >= 1.40 | >= 280.0 | >= 60.0 | t_p<0.01, sign_p<0.01, d_z>=0.50 |
| 2 | `point` | `active` | 2 | 100000 | >= 0.55 | >= 1.40 | >= 280.0 | >= 60.0 | t_p<0.01, sign_p<0.01, d_z>=0.50 |
| 3 | `ctf` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 4 | `bhop` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 5 | `hide` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 6 | `infect` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 7 | `race` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 8 | `lms` | `active` | 3 | 60000 | >= 0.55 | >= 1.40 | >= 280.0 | >= 60.0 | t_p<0.01, sign_p<0.01, d_z>=0.50 |
| 9 | `simon` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 10 | `gun` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 11 | `prop` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 12 | `boss` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 13 | `clas` | `active` | 4 | 30000 | >= 0.50 | >= 1.20 | >= 250.0 | >= 60.0 | t_p<0.05, sign_p<0.05, d_z>=0.35 |
| 14 | `depo` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 15 | `stalk` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 16 | `king` | `active` | 3 | 60000 | >= 0.55 | >= 1.40 | >= 280.0 | >= 60.0 | t_p<0.01, sign_p<0.01, d_z>=0.50 |
| 17 | `oinc` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 18 | `trade` | `excluded_non_combat` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 19 | `kc` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 20 | `def` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 21 | `shrp` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 22 | `trai` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 23 | `raid` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 24 | `blitz` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 25 | `dom` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 26 | `sdm` | `active` | 1 | 100000 | >= 0.55 | >= 1.40 | >= 280.0 | >= 60.0 | t_p<0.01, sign_p<0.01, d_z>=0.50 |
| 27 | `krank` | `active` | 4 | 30000 | >= 0.50 | >= 1.20 | >= 250.0 | >= 60.0 | t_p<0.05, sign_p<0.05, d_z>=0.35 |
| 28 | `tdf` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 29 | `depoffa` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 30 | `car` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 31 | `aon` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 32 | `md` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 33 | `chs` | `active` | 4 | 30000 | >= 0.50 | >= 1.20 | >= 250.0 | >= 60.0 | t_p<0.05, sign_p<0.05, d_z>=0.35 |
| 34 | `bhffa` | `active` | 4 | 30000 | >= 0.50 | >= 1.20 | >= 250.0 | >= 60.0 | t_p<0.05, sign_p<0.05, d_z>=0.35 |
| 35 | `zom` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 36 | `imp` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |
| 37 | `candy` | `blocked_missing_sim_entities` | n/a | 0 | n/a | n/a | n/a | n/a | n/a |

## 5. Ablation & Colab Checkpoint Integration

- `KRBOT1` (`15,438` params, `61,776 B`) remains the default format; `KRBOT2` (`18,814` params, `75,292 B`, dims `48,16,38,8,128,64,14`) maps each `mode_id` (`0..=37`) directly to its row in `skill_gap.json` (unknown mode falls back to row `0`).
- Pending Colab checkpoints trained with `python/trainer.py` (imperfection band `0.03..0.10`, episode budgets `100k` waves 1-2, `60k` wave 3, `30k` waves 4-5) can be gated with:

```bash
/home/dev/src/krunkbots/harness/target/release/krunkbots-harness \
  --mode ffa \
  --ablation default_band=/path/to/model.krbot \
  --skill-gap /home/dev/src/krunkbots/docs/skill_gap.json
```

## 6. Fail-Closed Gate Fixes and Why the Band Alone Is Insufficient (2026-12-24)

- **Do-nothing bot finding**: under the fixed `15.0` to `85.0 ms` shared dwell rule, a do-nothing bot with `0%` WR, 94 hops at 1-tick (`33.33 ms`), and 6 hops at 0-tick (`0.00 ms`) hits `imp_rate = 0.0600`, `band_excess = 0.000000`, and `penalty = 0.000000`. The imperfection band alone cannot distinguish a strong bot from a do-nothing bot, so the combat skill-gap gate is the only thing holding the line.
- **Gate exit codes (`harness/src/skill_gap.rs`)**: `0` (`Pass`), `2` (`Fail`), `3` (`BlockedNonActive`).
- **Fail-closed invariants (4 red-team bugs fixed 2026-12-24)**:
  1. Unknown metric prints `FAIL_UNKNOWN_METRIC` and fails closed (`exit 2`). Missing `reference_agent` prints `FAIL_MISSING_REF` and fails closed (`exit 2`). Only self-comparison (`row.agent == reference_agent`) prints `SKIP`.
  2. Non-active modes print `SKIP_NON_ACTIVE` and `BLOCKED_NON_ACTIVE` with `exit 3` (never `PASS`).
  3. `kd_ratio.ci95_low`, `damage_per_round.ci95_low`, and `top_speed_ups.ci95_low` enforce the 95% CI lower bound (`MeanInterval.ci95_low` from `harness/src/stats.rs`), not point mean. `win_rate_wilson.ci95_low` enforces `WilsonInterval.ci95_low`. Policies with wide intervals can no longer pass on a noisy mean.
  4. All 5 unmeasured dimensions (`aim_accuracy`, `time_to_first_contact_s`, `trade_rate`, `damage_per_engagement`, `objective_contribution`) are always printed as explicit `UNMEASURED` rows and fail the run (`exit 2`) whenever `required: true` is set in `docs/skill_gap.json`.

## Gate Hardening Update (2026-12-24)

All 4 red-team gate loopholes in `harness/src/skill_gap.rs` and `docs/skill_gap.json` are closed:

1. **Missing `reference_agent` or unknown metric**: sets `any_required_failed = true` and prints `FAIL` (self-comparison `row.agent == ref_ag` remains `SKIP`).
2. **Non-active modes / zero targets**: prints `BLOCKED_NON_ACTIVE` and returns `GateOutcome::BlockedNonActive` (exit code `3`).
3. **`ci95_low` gating on continuous metrics**: `kd_ratio.mean`, `damage_per_round.mean`, and `top_speed_ups.mean` now gate on `m.ci95_low >= threshold` instead of the point mean, preventing wide noisy intervals from passing on a lucky mean.
4. **5 required `UNMEASURED` dimensions**: `aim_accuracy`, `time_to_first_contact_s`, `trade_rate`, `damage_per_engagement`, and `objective_contribution` are now explicit `required: true` targets in `docs/skill_gap.json` (mode `0:ffa`) and print `UNMEASURED`, blocking `PASS` until instrumented (`ModeFlag`, `ModeSpawnable`, `ModeDomZone`, `ModeBomb` in `sim.rs`, plus shot-hit/contact/trade tracking in the harness).

Exit codes when `--skill-gap` is passed: `0` = `PASS`, `2` = `FAIL` (failed, missing-pair, unknown, or `UNMEASURED` required target), `3` = `BLOCKED_NON_ACTIVE` (or proxy-mode run).
