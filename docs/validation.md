# KrunkNative Bot Validation Report

- Proxy mode: `false` (`allow_proxy_mode=false`, `mode_harness_ready=true`)
- Imperfection dwell rule: `dwell_ms < 15.0 || dwell_ms > 85.0 (matches trainer.py; at 30 Hz, 1-2 ticks = human-paced, 0 ticks or >=3 ticks = imperfect)`
- MovementLikeness (formerly HumanLikeness): movement/timing match ONLY vs `scripted_proxy_v1` (sha256: `91b3c0fab2aedd045a682ddad3190eebff7096aa82de29266ed78913eea35849`), `includes_combat=false` — NOT comparable across different reference files and NOT a combat score.
- Timestamp (UTC): `2026-12-24T07:41:33Z`
- KrunkRust commit: `ea2fae4c17f95b22c9f762d1e535153373636d75`
- krunkbots commit: `9261923e108c95d5aca860c8c60a0439ed922d53`
- Reference distribution: `scripted_proxy_v1` (provisional: `true`, sha256: `91b3c0fab2aedd045a682ddad3190eebff7096aa82de29266ed78913eea35849`)
- Weights: `embedded_default_tactical` (sha256: `embedded`)
- Tick budget: `1800` ticks per episode (`60.0 s` at `30 Hz`), swap sides: `true`
- Train maps: `burg, sandstorm, littletown`
- Held-out maps: `subzero, undergrowth, freight`
- Seeds: `101, 202, 303, 404`
- Host: `devbox` (`x86_64`), build: `release`, loadavg: `64.81 72.67 73.84 35/7402 2526953`
- Trained policy status: Waiting on trained .krbot weights from Colab Training Seat (python/) and kr-bots runtime crate; simbots_pro_nn currently runs embedded BotPolicyNet default_tactical weights. Pass --weights <path.krbot> to evaluate trained checkpoints.

## CS2 Baseline Disclosure

- Method: Option B (CS2-behaviour proxy, NOT Valve's CS2 bots)
- This comparison is not apples to apples: cs2_proxy_hard and cs2_proxy_expert encode documented Source/CS2 botprofile.db parameters (ReactionTime, AttackDelay, AimFocusInitial/Decay/OffsetScale/Interval, ADAD counter-strafing, 3-4 round burst discipline, zero bhop) inside KrunkRust's 30 Hz physics and weapon table rather than Valve's CS2 engine.

## Proof Scoreboard (vs `cs2_proxy_expert`)

| Agent | W-D-L (n) | WinRate [95% Wilson] | Beats `cs2_proxy_expert`? | Paired Kill Diff [95% CI] | Paired t p-val | Cohen d_z | Sign p-val | MovementLikeness (no combat) | Tag |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `cs2_proxy_expert` | 163-63-14 (240) | 81.0% [75.6%, 85.5%] | BASELINE | n/a | n/a | n/a | n/a | 0.058 [0.051, 0.065] | `PROV` |
| `native_autobhop` | 121-84-35 (240) | 67.9% [61.8%, 73.5%] | NO (loses, p<0.05) | -0.35 [-0.59, -0.12] | 0.0041 | -0.44 | 0.0125 | 0.054 [0.049, 0.059] | `PROV` |
| `greedy_walk_baseline` | 122-69-49 (240) | 65.2% [59.0%, 71.0%] | NO (loses, p<0.05) | -1.02 [-1.40, -0.64] | 1.77e-6 | -0.79 | 6.96e-5 | 0.066 [0.059, 0.073] | `PROV` |
| `cs2_proxy_hard` | 47-67-126 (240) | 33.5% [27.9%, 39.7%] | NO (loses, p<0.05) | -3.06 [-3.53, -2.59] | 2.48e-17 | -1.89 | 2.27e-13 | 0.066 [0.058, 0.074] | `PROV` |
| `simbots_pro_nn` | 18-103-119 (240) | 29.0% [23.6%, 35.0%] | NO (loses, p<0.05) | -1.83 [-2.37, -1.30] | 1.29e-8 | -0.99 | 1.54e-8 | 0.140 [0.135, 0.146] | `PROV` |
| `simbots_casual_nn` | 14-84-142 (240) | 23.3% [18.4%, 29.1%] | NO (loses, p<0.05) | -2.62 [-3.19, -2.06] | 3.03e-12 | -1.34 | 7.28e-12 | 0.059 [0.055, 0.062] | `PROV` |

## Per-Metric Breakdown (95% Confidence Intervals)

| Agent | n | K/D [95% CI] | Damage/Rd [95% CI] | TopSpd u/s [95% CI] | JumpErr ms [95% CI] | LandAcc [95% CI] | ImpRate [95% CI] | TTFD s [95% CI] (died/cens) | MovementLike (no combat) [95% CI] | Tag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cs2_proxy_expert` | 240 | 2.28 [2.06, 2.51] | 354.2 [328.7, 379.7] | 51.6 [50.7, 52.5] | 462.4 [413.7, 511.1] | 62.5% [59.1%, 65.9%] | 95.9% [94.4%, 97.3%] | 35.9 [33.3, 38.5] (159/81) | 0.058 [0.051, 0.065] | `PROV` |
| `native_autobhop` | 240 | 1.40 [1.22, 1.58] | 271.3 [246.8, 295.8] | 116.0 [111.7, 120.3] | 33.6 [33.4, 33.8] | 84.8% [81.3%, 88.2%] | 100.0% [100.0%, 100.0%] | 33.0 [30.1, 35.8] (157/83) | 0.054 [0.049, 0.059] | `PROV` |
| `greedy_walk_baseline` | 240 | 1.71 [1.51, 1.90] | 284.5 [263.0, 306.0] | 51.7 [50.9, 52.5] | 353.5 [312.0, 395.0] | 57.5% [53.8%, 61.2%] | 94.0% [92.1%, 96.0%] | 30.8 [28.2, 33.4] (180/60) | 0.066 [0.059, 0.073] | `PROV` |
| `cs2_proxy_hard` | 240 | 0.83 [0.68, 0.98] | 177.8 [160.8, 194.7] | 49.5 [48.5, 50.5] | 417.7 [372.1, 463.3] | 56.0% [51.5%, 60.5%] | 97.2% [95.9%, 98.5%] | 24.8 [22.1, 27.4] (191/49) | 0.066 [0.058, 0.074] | `PROV` |
| `simbots_pro_nn` | 240 | 0.33 [0.25, 0.40] | 84.1 [73.1, 95.2] | 61.7 [60.1, 63.2] | 180.4 [169.6, 191.1] | 90.7% [88.3%, 93.1%] | 99.4% [99.2%, 99.6%] | 33.1 [30.2, 36.0] (148/92) | 0.140 [0.135, 0.146] | `PROV` |
| `simbots_casual_nn` | 240 | 0.26 [0.21, 0.31] | 79.9 [69.7, 90.1] | 62.9 [61.8, 63.9] | 366.1 [352.3, 379.9] | 71.7% [69.8%, 73.6%] | 85.7% [84.5%, 87.0%] | 31.0 [28.1, 33.9] (159/81) | 0.059 [0.055, 0.062] | `PROV` |

## Anti-Overfit Check (Train Maps vs Held-Out Maps)

| Agent | WR Train | WR Held-Out | Delta (pp) | LandAcc Train | LandAcc Held-Out | Delta (pp) | TopSpd Train | TopSpd Held-Out | Delta (%) | HumanLike Train | HumanLike Held-Out | Tag | Flag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cs2_proxy_expert` | 74.6% | 87.5% | +12.9 | 63.9% | 65.7% | +1.7 | 73.2 | 60.5 | -17.4% | 0.112 | 0.062 | `PROV` | PASS |
| `native_autobhop` | 64.2% | 71.7% | +7.5 | 93.0% | 93.2% | +0.2 | 202.1 | 178.0 | -12.0% | 0.042 | 0.035 | `PROV` | PASS |
| `greedy_walk_baseline` | 60.4% | 70.0% | +9.6 | 58.5% | 58.2% | -0.3 | 67.3 | 60.5 | -10.2% | 0.104 | 0.065 | `PROV` | PASS |
| `cs2_proxy_hard` | 34.6% | 32.5% | -2.1 | 49.9% | 70.8% | +20.9 | 67.3 | 60.4 | -10.3% | 0.131 | 0.051 | `PROV` | PASS |
| `simbots_pro_nn` | 37.5% | 20.4% | -17.1 | 94.4% | 95.5% | +1.1 | 83.7 | 94.7 | +13.1% | 0.167 | 0.144 | `PROV` | OVERFIT_ALERT |
| `simbots_casual_nn` | 28.7% | 17.9% | -10.8 | 72.3% | 73.9% | +1.6 | 79.9 | 93.4 | +16.9% | 0.057 | 0.055 | `PROV` | OVERFIT_ALERT |

## Head-to-Head Pairwise Matrix (Side-Swapped Paired Episodes)

| Matchup (A vs B) | n | A-D-B | A WinRate [95% Wilson] | Kills (A vs B) | Paired Kill Diff (A-B) [95% CI] | t p-val | Cohen d_z | Sign p-val |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `simbots_pro_nn` vs `simbots_casual_nn` | 48 | 7-33-8 | 49.0% [35.4%, 62.6%] | 12 vs 13 | -0.02 [-0.21, +0.17] | 0.8299 | -0.03 | 1.0000 |
| `simbots_pro_nn` vs `native_autobhop` | 48 | 2-15-31 | 19.8% [11.0%, 33.1%] | 15 vs 91 | -1.58 [-2.08, -1.09] | 6.44e-8 | -0.93 | 1.31e-7 |
| `simbots_pro_nn` vs `greedy_walk_baseline` | 48 | 4-14-30 | 22.9% [13.3%, 36.5%] | 38 vs 101 | -1.31 [-1.80, -0.83] | 1.74e-6 | -0.79 | 6.16e-6 |
| `simbots_pro_nn` vs `cs2_proxy_expert` | 48 | 1-16-31 | 18.8% [10.2%, 31.9%] | 32 vs 120 | -1.83 [-2.37, -1.30] | 1.29e-8 | -0.99 | 1.54e-8 |
| `simbots_pro_nn` vs `cs2_proxy_hard` | 48 | 4-25-19 | 34.4% [22.6%, 48.5%] | 46 vs 82 | -0.75 [-1.25, -0.25] | 0.0041 | -0.44 | 0.0026 |
| `simbots_casual_nn` vs `native_autobhop` | 48 | 0-13-35 | 13.5% [6.5%, 25.9%] | 13 vs 111 | -2.04 [-2.54, -1.54] | 1.05e-10 | -1.19 | 5.82e-11 |
| `simbots_casual_nn` vs `greedy_walk_baseline` | 48 | 2-11-35 | 15.6% [8.0%, 28.4%] | 36 vs 119 | -1.73 [-2.20, -1.26] | 1.69e-9 | -1.08 | 1.02e-8 |
| `simbots_casual_nn` vs `cs2_proxy_expert` | 48 | 0-10-38 | 10.4% [4.5%, 22.2%] | 19 vs 145 | -2.62 [-3.19, -2.06] | 3.03e-12 | -1.34 | 7.28e-12 |
| `simbots_casual_nn` vs `cs2_proxy_hard` | 48 | 4-17-27 | 26.0% [15.7%, 39.9%] | 51 vs 100 | -1.02 [-1.40, -0.64] | 2.24e-6 | -0.78 | 3.40e-5 |
| `native_autobhop` vs `greedy_walk_baseline` | 48 | 13-24-11 | 52.1% [38.3%, 65.5%] | 102 vs 97 | +0.10 [-0.18, +0.39] | 0.4716 | +0.10 | 0.8388 |
| `native_autobhop` vs `cs2_proxy_expert` | 48 | 7-20-21 | 35.4% [23.4%, 49.6%] | 92 vs 109 | -0.35 [-0.59, -0.12] | 0.0041 | -0.44 | 0.0125 |
| `native_autobhop` vs `cs2_proxy_hard` | 48 | 35-12-1 | 85.4% [72.8%, 92.8%] | 138 vs 52 | +1.79 [+1.34, +2.24] | 2.19e-10 | +1.16 | 1.08e-9 |
| `greedy_walk_baseline` vs `cs2_proxy_expert` | 48 | 6-12-30 | 25.0% [14.9%, 38.8%] | 98 vs 147 | -1.02 [-1.40, -0.64] | 1.77e-6 | -0.79 | 6.96e-5 |
| `greedy_walk_baseline` vs `cs2_proxy_hard` | 48 | 40-8-0 | 91.7% [80.4%, 96.7%] | 164 vs 55 | +2.27 [+1.84, +2.70] | 4.68e-14 | +1.53 | 1.82e-12 |
| `cs2_proxy_expert` vs `cs2_proxy_hard` | 48 | 43-5-0 | 94.8% [84.6%, 98.4%] | 190 vs 43 | +3.06 [+2.59, +3.53] | 2.48e-17 | +1.89 | 2.27e-13 |

## Imperfection-Band Ablations

| Ablation | Status | Weights SHA-256 |
| --- | --- | --- |
| `no_band (--target-imperfection-low 0.0 --target-imperfection-high 1.0 --imperfection-penalty 0.0)` | `pending_colab_checkpoint` | `pending` |
| `default_band (--target-imperfection-low 0.03 --target-imperfection-high 0.10 --imperfection-penalty 0.40)` | `pending_colab_checkpoint` | `pending` |
| `higher_band (--target-imperfection-low 0.15 --target-imperfection-high 0.25 --imperfection-penalty 0.40)` | `pending_colab_checkpoint` | `pending` |
| `wider_band (--target-imperfection-low 0.01 --target-imperfection-high 0.20 --imperfection-penalty 0.40)` | `pending_colab_checkpoint` | `pending` |

## Modes Coverage

| Mode | Harness Supported | Note |
| --- | --- | --- |
| `0:ffa` | `true` | tier=full: evaluated via krunkbots-harness |
| `1:tdm` | `true` | tier=full: evaluated via krunkbots-harness |
| `2:point` | `true` | tier=partial: missing [60s_hill_rotation_timer, contested_hill_lock] |
| `3:ctf` | `false` | tier=missing_entities: missing [flag_entities, flag_carry_drop_return, flag_capture_zone] |
| `4:bhop` | `false` | tier=partial: missing [checkpoint_triggers, own_time_speedrun_clock, reset_key] |
| `5:hide` | `false` | tier=missing_entities: missing [wait_timers_seeker_lock, touch_conversion, no_weapons_runner] |
| `6:infect` | `false` | tier=missing_entities: missing [wait_timer_infect, team_conversion_on_kill, infected_class_speed] |
| `7:race` | `false` | tier=missing_entities: missing [score_zone_finish_line, wait_timer_unlock, race_clock_sort] |
| `8:lms` | `true` | tier=partial: missing [lives_1_elimination, no_regen, wait_timer_12s] |
| `9:simon` | `false` | tier=missing_entities: missing [simon_role_selection, social_commands] |
| `10:gun` | `false` | tier=missing_entities: missing [21_weapon_tier_progression, melee_setback, keep_loadout] |
| `11:prop` | `false` | tier=missing_entities: missing [prop_disguise_entities, prop_switches, taunt_timer] |
| `12:boss` | `false` | tier=missing_entities: missing [boss_role_selection_hp_scaling, team2_win_condition] |
| `13:clas` | `true` | tier=partial: missing [no_sliding_flag, no_walljump_flag, real_movement_flag] |
| `14:depo` | `false` | tier=missing_entities: missing [kr_tag_spawnables, tag_hold_stack, deposit_zone_tick] |
| `15:stalk` | `false` | tier=missing_entities: missing [stalker_v10_leap_wallstick, stalker_invisibility, living_dizzy_anticamp] |
| `16:king` | `true` | tier=partial: missing [random_hill_rotation, lone_occupant_scoring, hill_kill_multiplier] |
| `17:oinc` | `false` | tier=missing_entities: missing [lives_3, ammo_limit_1_no_reload, kill_grants_bullet, 10_hp_forced_class] |
| `18:trade` | `false` | tier=non_combat: missing [friendly_trade_lobby, no_combat_objective] |
| `19:kc` | `false` | tier=missing_entities: missing [dog_tag_spawnables_8s_ttl, confirm_deny_pickup, tag_limit_65] |
| `20:def` | `false` | tier=missing_entities: missing [bomb_weapon_17_pickup, bomb_sites, 2s_plant_4s_defuse_40s_fuse, lives_1_multi_round] |
| `21:shrp` | `false` | tier=missing_entities: missing [20s_global_weapon_rotation, forced_class_9] |
| `22:trai` | `false` | tier=missing_entities: missing [hidden_traitor_roles, fake_names, friendly_fire_deduction] |
| `23:raid` | `false` | tier=missing_entities: missing [pve_ai_enemies_bosses, raid_map_triggers, 25min_coop_run] |
| `24:blitz` | `false` | tier=missing_entities: missing [flag_entities, rush_capture_while_own_flag_away] |
| `25:dom` | `false` | tier=missing_entities: missing [multi_dom_zones, 10s_capture_progress, lockout_1.5x_multiplier] |
| `26:sdm` | `true` | tier=full: missing [4_team_spawn_assignment_in_harness] |
| `27:krank` | `true` | tier=partial: missing [15s_kranked_suicide_timer, kranked_speed_reload_firerate_bonuses] |
| `28:tdf` | `false` | tier=missing_entities: missing [neutral_oneflag_entity, carrier_score_multipliers] |
| `29:depoffa` | `false` | tier=missing_entities: missing [kr_tag_spawnables, tag_hold_stack, deposit_zone_ffa_750ms] |
| `30:car` | `false` | tier=missing_entities: missing [neutral_oneflag_entity, ffa_carrier_scoring] |
| `31:aon` | `false` | tier=missing_entities: missing [zero_ammo_start, melee_or_kill_refill, forced_class_9] |
| `32:md` | `false` | tier=missing_entities: missing [no_reload_weapon_box_pickups, forced_class_9] |
| `33:chs` | `true` | tier=partial: missing [chaos_movement_physics_overrides, 10_hp_1_ammo_sniper] |
| `34:bhffa` | `true` | tier=partial: missing [bighead_hitbox_scaling_per_kill] |
| `35:zom` | `false` | tier=missing_entities: missing [zombie_ai_waves, points_economy_buy_stations, finite_ammo_powerups] |
| `36:imp` | `false` | tier=missing_entities: missing [impulse_knockback_3x_non_obj, explosive_loadout_5_22, chaos_movement] |
| `37:candy` | `false` | tier=missing_entities: missing [krunkscript_hollowmere_doors_cauldron_hollowmen] |

## Agent Implementations

- `cs2_proxy_expert`: CS2-behaviour proxy (Option B, NOT Valve CS2): botprofile.db Expert template (Skill=95, ReactionTime=0.05s, AttackDelay=0.02s, AimFocusInitial=0.5deg, AimFocusDecay=0.20/s, OffsetScale=0.05, Interval=0.05s, ADAD counter-strafe, 3-round burst, zero bhop)
- `native_autobhop`: kr-console::bhop::BhopController (HoldToHop) + navgraph + air-strafe + hitscan
- `greedy_walk_baseline`: Greedy nav/LOS baseline (single-jump obstacle only, zero bhop/slidehop)
- `cs2_proxy_hard`: CS2-behaviour proxy (Option B, NOT Valve CS2): botprofile.db Hard template (Skill=80, ReactionTime=0.25s, AttackDelay=0.12s, AimFocusInitial=3.0deg, AimFocusDecay=0.25/s, OffsetScale=0.16, Interval=0.25s, ADAD counter-strafe, 4-round burst, zero bhop)
- `simbots_pro_nn`: kr-server::simbots Pro tier + BotPolicyNet (48->128->64->14 MLP)
- `simbots_casual_nn`: kr-server::simbots Casual tier (0.06-0.20s dwell, 35% missed slide) + BotPolicyNet
