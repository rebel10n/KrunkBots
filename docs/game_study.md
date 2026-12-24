# KrunkNative Game Study: Maps, Modes, Geometry, and Combat Timing

Date: 2026-12-24
Machine-readable companion: `/home/dev/src/krunkbots/docs/game_study.json`.

## 1. Scope and Measured Coverage

- Total modes enumerated (from `/home/dev/src/krunkbots/docs/modes_matrix.json`, IDs `0..=37`): **38**.
- Harness-ready modes evaluated via 1v1 combat analogue: **10** (`0:ffa, 1:tdm, 2:point, 8:lms, 13:clas, 16:king, 26:sdm, 27:krank, 33:chs, 34:bhffa`).
- Modes blocked from full simulation (missing objective entities or non-combat): **28**.
- Official map JSONs measured (from `/home/dev/src/KrunkNative/assets/maps/official/*.json`): **47**.
- Harness validation run used for timing: `docs/validation_results.json` (720 side-swapped episodes, 6 maps: `burg, sandstorm, littletown` train and `subzero, undergrowth, freight` held-out; seeds `101,202,303,404`; 1800 ticks at 30 Hz).
- Host and loadavg during validation: `devbox` (`x86_64`, AMD Ryzen 9 7950X, 28 threads, avx2 non-FMA), loadavg `92.53 86.57 73.07 58/7813 569202`.
- Release throughput baseline (`simbots.rs` `world.grid` + `sin_cos` optimization): `90.09 eps/s`, `162,170 ticks/s`, `11.1 ms` per 1800-tick episode (`simbots_pro_nn` `20.22 us/t`, `simbots_casual_nn` `8.45 us/t`, `cs2_proxy_expert` `2.22 us/t`, `native_autobhop` `1.86 us/t`).

## 2. Measurement Methodology

- **Size pool decoding**: matches `engine/kr-assets/src/map_loader.rs:830-841` (`s = [xyz[si*3], xyz[si*3+1], xyz[si*3+2]]`) and `from_krunker_box` bottom-center coordinates.
- **Solid filter**: excludes objects where `l` or `col` is truthy (`map_loader.rs:977`) and non-solid prefabs.
- **Cover density (`cov`)**: fraction of a 24x24 XZ grid over spawn-padded playable bounds occupied by solid geometry intersecting `median_spawn_y + 9.5` (eye height).
- **Sightline distribution**: 16 evenly spaced horizontal azimuths cast at eye height (`spawn.y + 9.5`) from up to 40 spawns per map against solid AABBs, clamped at `1000.0 u` (Sniper Rifle max range). Because official spawns sit tucked behind protective cover, median sightlines measure immediate spawn cover distance while `p90` reflects lane openings.
- **Choke cells**: open grid cells on the 24x24 eye-height occupancy map flanked by solid blockers on opposing X or Z axes.
- **Rotation and spawn-to-objective times**: pairwise spawn distance (median and p90) divided by measured bot speeds from `validation_results.json`: walk speed `51.5 u/s` (`cs2_proxy_expert` top speed) and bhop speed `115.2 u/s` (`native_autobhop` top speed).
- **Trade routes and time-to-first-contact**: the current 1v1 harness does not log teammates or first-damage tick, so true trade routes and measured time-to-first-contact are explicitly marked pending multi-player/event-log instrumentation rather than fabricated.

## 3. Dominant Weapons and Optimal Engagement Ranges

Source: `default_weapon_table()` in `/home/dev/src/KrunkRust/engine/kr-server/src/sim.rs:135-151`.

| ID | Weapon | Damage | HS Mult | Range (u) | Fire CD (s) | Reload (s) | Mag | Body DPS | Optimal Range |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Sniper Rifle | 100 | 1.50x | 1000 | 1.000 | 1.90 | 3 | 100.0 | long (>=400 u) |
| 1 | Assault Rifle | 23 | 1.50x | 700 | 0.115 | 1.50 | 30 | 200.0 | mid (160-400 u) |
| 3 | Submachine Gun | 18 | 1.50x | 700 | 0.095 | 1.00 | 24 | 189.5 | close (<160 u) |
| 4 | Revolver | 66 | 1.50x | 700 | 0.450 | 0.90 | 6 | 146.7 | mid (160-400 u) |
| 5 | Shotgun | 50 | 1.25x | 160 | 0.450 | 1.10 | 2 | 111.1 | close (<160 u) |
| 6 | Machine Gun | 17 | 1.50x | 700 | 0.130 | 3.30 | 60 | 130.8 | mid (160-400 u) |
| 7 | Semi Auto | 35 | 1.50x | 1000 | 0.150 | 1.20 | 8 | 233.3 | mid-long (160-700 u) |
| 14 | Famas | 28 | 1.50x | 900 | 0.330 | 1.50 | 24 | 84.8 | mid-long (160-500 u) |

## 4. Per-Map Geometry Profiles (47 Official Maps)

Source: `/home/dev/src/KrunkNative/assets/maps/official/*.json` (`objects`, `xyz`, `si`, `p`, `l`, `col`, `i`, `spawns`, `modes`).

| Map File | Spawns | Solid Boxes | Cover (eye24) | Sight p50 (u) | Sight p90 (u) | Close <160u | Chokes | Spawn Dist p50 (u) | Rot Walk (s) | Rot Bhop (s) | Obj Entities | Spawn->Obj Walk/Bhop (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `00_burg.json` | 9 | 346 | 0.44 | 26.8 | 135.5 | 93% | 10 | 331.4 | 6.4 | 2.9 | ai_spawner:13,flag:3,objective:4 | 1.6/0.7 |
| `01_littletown.json` | 10 | 432 | 0.13 | 35.8 | 147.7 | 91% | 0 | 441.6 | 8.6 | 3.8 | bomb_site:2,dom_zone:3,flag:3,objective:3,weapon_pickup:1 | 1.2/0.5 |
| `02_sandstorm.json` | 9 | 303 | 0.58 | 21.2 | 105.9 | 97% | 9 | 368.6 | 7.2 | 3.2 | ai_spawner:8,dom_zone:3,flag:3,objective:4 | 1.6/0.7 |
| `03_subzero.json` | 12 | 278 | 0.49 | 29.0 | 138.1 | 91% | 18 | 325.7 | 6.3 | 2.8 | bomb_site:2,dom_zone:3,flag:3,objective:4,weapon_pickup:1 | 1.0/0.5 |
| `04_undergrowth.json` | 10 | 663 | 0.53 | 23.4 | 98.2 | 97% | 14 | 306.8 | 6.0 | 2.7 | ai_spawner:9,bomb_site:2,dom_zone:3,flag:3,objective:4,weapon_pickup:1 | 1.1/0.5 |
| `05_shipment.json` | 7 | 216 | 0.40 | 15.8 | 106.5 | 94% | 9 | 487.0 | 9.5 | 4.2 | ai_spawner:4,dom_zone:3,flag:2,objective:4 | 2.2/1.0 |
| `06_freight.json` | 11 | 463 | 0.43 | 22.1 | 113.8 | 97% | 14 | 305.1 | 5.9 | 2.6 | bomb_site:2,flag:3,objective:4,weapon_pickup:1 | 1.8/0.8 |
| `07_lostworld.json` | 14 | 336 | 0.34 | 21.1 | 144.4 | 92% | 13 | 306.3 | 6.0 | 2.7 | bomb_site:2,flag:3,objective:4,weapon_pickup:1 | 1.7/0.8 |
| `08_citadel.json` | 9 | 373 | 0.61 | 16.9 | 91.6 | 96% | 25 | 342.1 | 6.6 | 3.0 | bomb_site:2,dom_zone:3,flag:3,objective:4,weapon_pickup:1 | 1.3/0.6 |
| `09_oasis.json` | 8 | 344 | 0.52 | 14.5 | 115.2 | 98% | 3 | 267.7 | 5.2 | 2.3 | dom_zone:3,flag:3,objective:4 | 2.4/1.1 |
| `10_kanji.json` | 12 | 307 | 0.28 | 48.2 | 1000.0 | 71% | 7 | 295.1 | 5.7 | 2.6 | bomb_site:2,dom_zone:3,flag:3,objective:4,weapon_pickup:1 | 2.6/1.2 |
| `11_industry.json` | 7 | 521 | 0.36 | 13.0 | 86.2 | 97% | 9 | 390.3 | 7.6 | 3.4 | ai_spawner:9,bomb_site:2,dom_zone:3,flag:3,objective:4,weapon_pickup:1 | 1.0/0.5 |
| `12_lumber.json` | 9 | 941 | 0.29 | 24.7 | 158.0 | 90% | 6 | 394.7 | 7.7 | 3.4 | ai_spawner:6,bomb_site:2,dom_zone:3,flag:3,objective:4,weapon_pickup:1 | 1.9/0.8 |
| `13_evacuation.json` | 10 | 535 | 0.36 | 16.8 | 130.4 | 96% | 8 | 399.4 | 7.8 | 3.5 | flag:3,objective:4 | 1.9/0.8 |
| `14_site.json` | 9 | 575 | 0.32 | 15.7 | 130.6 | 95% | 4 | 303.4 | 5.9 | 2.6 | ai_spawner:9,flag:3,objective:4 | 1.5/0.7 |
| `15_skytemple.json` | 8 | 355 | 0.68 | 28.3 | 159.1 | 90% | 15 | 314.0 | 6.1 | 2.7 | dom_zone:3,flag:3,objective:4 | 2.3/1.0 |
| `16_lagoon.json` | 10 | 345 | 0.40 | 13.0 | 164.8 | 88% | 16 | 361.0 | 7.0 | 3.1 | dom_zone:3,flag:3,objective:4 | 1.9/0.8 |
| `17_bureau.json` | 6 | 515 | 0.35 | 14.1 | 149.9 | 94% | 22 | 535.5 | 10.4 | 4.7 | ai_spawner:8,dom_zone:3,flag:3,objective:4 | 1.3/0.6 |
| `18_tortuga.json` | 1 | 535 | 0.03 | 75.7 | 93.6 | 94% | 4 | 0.0 | 0.0 | 0.0 | ai_spawner:11,score_zone:1,weapon_pickup:10 | n/a |
| `19_tropicano.json` | 7 | 272 | 0.39 | 18.2 | 87.3 | 98% | 10 | 388.2 | 7.5 | 3.4 | dom_zone:3,flag:3,objective:4 | 3.1/1.4 |
| `20_krunk_plaza.json` | 1 | 1320 | 0.03 | 286.5 | 456.4 | 6% | 3 | 0.0 | 0.0 | 0.0 | checkpoint:1,score_zone:15 | n/a |
| `21_arena.json` | 9 | 249 | 0.41 | 17.6 | 190.6 | 85% | 11 | 675.9 | 13.1 | 5.9 | none | n/a |
| `22_habitat.json` | 8 | 288 | 0.47 | 36.8 | 123.9 | 95% | 13 | 388.4 | 7.5 | 3.4 | flag:2,objective:4 | 1.5/0.7 |
| `23_atomic.json` | 9 | 242 | 0.39 | 32.8 | 97.2 | 94% | 6 | 347.9 | 6.8 | 3.0 | dom_zone:3,flag:3,objective:4 | 0.8/0.4 |
| `24_old_burg.json` | 9 | 195 | 0.47 | 26.9 | 75.7 | 97% | 32 | 472.8 | 9.2 | 4.1 | none | n/a |
| `25_throwback.json` | 7 | 210 | 0.22 | 25.7 | 76.7 | 96% | 5 | 316.0 | 6.1 | 2.7 | none | n/a |
| `26_stockade.json` | 7 | 252 | 0.44 | 28.3 | 79.8 | 98% | 15 | 353.5 | 6.9 | 3.1 | none | n/a |
| `27_facility.json` | 1 | 292 | 0.15 | 166.7 | 357.4 | 50% | 7 | 0.0 | 0.0 | 0.0 | ai_spawner:1,weapon_pickup:8 | n/a |
| `28_clockwork.json` | 11 | 311 | 0.53 | 12.4 | 121.0 | 93% | 13 | 361.4 | 7.0 | 3.1 | objective:4 | 2.1/1.0 |
| `29_laboratory.json` | 1 | 477 | 0.00 | 75.0 | 171.4 | 88% | 0 | 0.0 | 0.0 | 0.0 | ai_spawner:25,score_zone:1,weapon_pickup:17 | n/a |
| `30_shipyard.json` | 18 | 99 | 0.05 | 49.7 | 1000.0 | 66% | 0 | 167.8 | 3.3 | 1.5 | bomb_site:2,dom_zone:1,objective:4,weapon_pickup:1 | 1.2/0.5 |
| `31_soul_sanctum.json` | 1 | 553 | 0.16 | 102.8 | 120.9 | 94% | 7 | 0.0 | 0.0 | 0.0 | ai_spawner:20,score_zone:1,weapon_pickup:27 | n/a |
| `32_bazaar.json` | 10 | 868 | 0.41 | 27.0 | 113.8 | 94% | 34 | 491.4 | 9.5 | 4.3 | flag:2 | 4.0/1.8 |
| `33_erupt.json` | 8 | 472 | 0.46 | 14.0 | 105.3 | 98% | 5 | 402.5 | 7.8 | 3.5 | dom_zone:3,flag:2,objective:4 | 1.7/0.8 |
| `34_hq.json` | 10 | 349 | 0.53 | 22.0 | 133.8 | 93% | 5 | 328.8 | 6.4 | 2.9 | flag:3,objective:4 | 1.7/0.8 |
| `35_khepri.json` | 1 | 801 | 0.00 | 1000.0 | 1000.0 | 19% | 0 | 0.0 | 0.0 | 0.0 | ai_spawner:16,weapon_pickup:14 | n/a |
| `36_lush.json` | 10 | 364 | 0.47 | 15.6 | 94.3 | 98% | 13 | 336.2 | 6.5 | 2.9 | dom_zone:3,flag:2,objective:4 | 1.0/0.5 |
| `37_vivo.json` | 13 | 311 | 0.40 | 19.1 | 150.1 | 91% | 7 | 314.7 | 6.1 | 2.7 | flag:2,objective:4 | 1.5/0.7 |
| `38_slide_moonlight.json` | 1 | 691 | 0.06 | 75.2 | 108.8 | 100% | 1 | 0.0 | 0.0 | 0.0 | checkpoint:23,score_zone:21 | n/a |
| `39_eterno_simulator.json` | 9 | 249 | 0.23 | 42.1 | 151.5 | 90% | 14 | 501.8 | 9.7 | 4.4 | dom_zone:3,flag:3,objective:4 | 1.0/0.5 |
| `40_stalk_factory.json` | 13 | 397 | 0.18 | 14.1 | 109.8 | 94% | 13 | 315.2 | 6.1 | 2.7 | flag:2,objective:4 | 2.6/1.2 |
| `41_eterno_jump.json` | 1 | 456 | 0.05 | 79.7 | 313.3 | 88% | 10 | 0.0 | 0.0 | 0.0 | checkpoint:11,score_zone:10 | n/a |
| `42_frontier.json` | 10 | 661 | 0.39 | 19.0 | 103.8 | 96% | 13 | 444.1 | 8.6 | 3.9 | dom_zone:3,flag:2,objective:4 | 1.1/0.5 |
| `43_bastion.json` | 1 | 1161 | 0.00 | 81.5 | 208.6 | 81% | 0 | 0.0 | 0.0 | 0.0 | ai_spawner:24,score_zone:1,weapon_pickup:22 | n/a |
| `44_piazza.json` | 12 | 411 | 0.32 | 9.9 | 115.8 | 95% | 5 | 301.1 | 5.8 | 2.6 | flag:2,objective:4 | 2.5/1.1 |
| `45_barnyard.json` | 6 | 392 | 0.22 | 20.8 | 117.2 | 92% | 4 | 424.1 | 8.2 | 3.7 | dom_zone:3,flag:2,objective:4 | 3.5/1.6 |
| `46_candy_heist.json` | 8 | 738 | 0.06 | 159.0 | 363.8 | 51% | 0 | 56.6 | 1.1 | 0.5 | none | n/a |

## 5. Per-Mode Profiles (All 38 Modes, IDs 0-37)

| ID | Key | Name | Sim Tier | Ready | Wave | Eps Target | Eval Maps | Mean Cover | Sight p50/p90 (u) | Rot Walk/Bhop (s) | Missing Mechanics |
| ---: | --- | --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| 0 | `ffa` | Free for All | `full` | `yes` | 1 | 100000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | none |
| 1 | `tdm` | Team Deathmatch | `full` | `yes` | 1 | 100000 | `burg,sandstorm,littletown,subzero,undergrowth,lostworld` | 0.42 | 26.2/128.3 | 6.7/3.0 | none |
| 2 | `point` | Hardpoint | `partial` | `yes` | 2 | 100000 | `sandstorm,littletown,shipment,subzero,undergrowth,freight` | 0.42 | 24.6/118.4 | 7.2/3.2 | 60s_hill_rotation_timer, contested_hill_lock |
| 3 | `ctf` | Capture the Flag | `missing_entities` | `no` | 2 | 100000 | `littletown,citadel,kanji,undergrowth,industry,lumber` | 0.36 | 27.0/263.6 | 7.0/3.1 | flag_entities, flag_carry_drop_return, flag_capture_zone |
| 4 | `bhop` | Parkour | `partial` | `no` | 5 | 30000 | `eterno_jump` | 0.04 | 79.7/313.3 | 0.0/0.0 | checkpoint_triggers, own_time_speedrun_clock, reset_key |
| 5 | `hide` | Hide & Seek | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | wait_timers_seeker_lock, touch_conversion, no_weapons_runner |
| 6 | `infect` | Infected | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | wait_timer_infect, team_conversion_on_kill, infected_class_speed |
| 7 | `race` | Race | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | score_zone_finish_line, wait_timer_unlock, race_clock_sort |
| 8 | `lms` | Last Man Standing | `partial` | `yes` | 3 | 60000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | lives_1_elimination, no_regen, wait_timer_12s |
| 9 | `simon` | Simon Says | `missing_entities` | `no` | 6 | 0 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | simon_role_selection, social_commands |
| 10 | `gun` | Gun Game | `missing_entities` | `no` | 4 | 30000 | `sandstorm,littletown,shipment,subzero,undergrowth,bureau` | 0.41 | 23.2/124.4 | 8.0/3.6 | 21_weapon_tier_progression, melee_setback, keep_loadout |
| 11 | `prop` | Prop Hunt | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | prop_disguise_entities, prop_switches, taunt_timer |
| 12 | `boss` | Boss Hunt | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | boss_role_selection_hp_scaling, team2_win_condition |
| 13 | `clas` | Classic FFA | `partial` | `yes` | 4 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | no_sliding_flag, no_walljump_flag, real_movement_flag |
| 14 | `depo` | Deposit | `missing_entities` | `no` | 3 | 60000 | `sandstorm,littletown,citadel,subzero,undergrowth,freight` | 0.46 | 24.7/115.9 | 6.8/3.0 | kr_tag_spawnables, tag_hold_stack, deposit_zone_tick |
| 15 | `stalk` | Stalker | `missing_entities` | `no` | 5 | 30000 | `stalk_factory` | 0.18 | 14.1/109.8 | 6.1/2.7 | stalker_v10_leap_wallstick, stalker_invisibility, living_dizzy_anticamp |
| 16 | `king` | King of the Hill | `partial` | `yes` | 3 | 60000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | random_hill_rotation, lone_occupant_scoring, hill_kill_multiplier |
| 17 | `oinc` | One in the Chamber | `missing_entities` | `no` | 4 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | lives_3, ammo_limit_1_no_reload, kill_grants_bullet, 10_hp_forced_class |
| 18 | `trade` | Trade | `non_combat` | `no` | 6 | 0 | `krunk_plaza` | 0.03 | 286.5/456.4 | 0.0/0.0 | friendly_trade_lobby, no_combat_objective |
| 19 | `kc` | Kill Confirmed | `missing_entities` | `no` | 2 | 100000 | `sandstorm,littletown,shipment,subzero,undergrowth,freight` | 0.42 | 24.6/118.4 | 7.2/3.2 | dog_tag_spawnables_8s_ttl, confirm_deny_pickup, tag_limit_65 |
| 20 | `def` | Defuse | `missing_entities` | `no` | 3 | 60000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | bomb_weapon_17_pickup, bomb_sites, 2s_plant_4s_defuse_40s_fuse, lives_1_multi_round |
| 21 | `shrp` | Sharp Shooter | `missing_entities` | `no` | 4 | 30000 | `littletown,shipment,kanji,undergrowth,bureau,hq` | 0.37 | 26.6/272.7 | 7.8/3.5 | 20s_global_weapon_rotation, forced_class_9 |
| 22 | `trai` | Traitor | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | hidden_traitor_roles, fake_names, friendly_fire_deduction |
| 23 | `raid` | Raid | `missing_entities` | `no` | 5 | 30000 | `laboratory,soul_sanctum,khepri,bastion` | 0.04 | 314.8/375.2 | 0.0/0.0 | pve_ai_enemies_bosses, raid_map_triggers, 25min_coop_run |
| 24 | `blitz` | Blitz | `missing_entities` | `no` | 3 | 60000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | flag_entities, rush_capture_while_own_flag_away |
| 25 | `dom` | Domination | `missing_entities` | `no` | 2 | 100000 | `sandstorm,littletown,shipment,subzero,undergrowth,citadel` | 0.45 | 23.7/114.7 | 7.4/3.3 | multi_dom_zones, 10s_capture_progress, lockout_1.5x_multiplier |
| 26 | `sdm` | Squad Deathmatch | `full` | `yes` | 1 | 100000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | 4_team_spawn_assignment_in_harness |
| 27 | `krank` | Kranked FFA | `partial` | `yes` | 4 | 30000 | `sandstorm,littletown,shipment,subzero,undergrowth,freight` | 0.42 | 24.6/118.4 | 7.2/3.2 | 15s_kranked_suicide_timer, kranked_speed_reload_firerate_bonuses |
| 28 | `tdf` | Team Defender | `missing_entities` | `no` | 3 | 60000 | `littletown,citadel,kanji,subzero,undergrowth,industry` | 0.40 | 27.7/260.3 | 6.8/3.0 | neutral_oneflag_entity, carrier_score_multipliers |
| 29 | `depoffa` | Deposit FFA | `missing_entities` | `no` | 3 | 60000 | `sandstorm,littletown,citadel,subzero,undergrowth,freight` | 0.46 | 24.7/115.9 | 6.8/3.0 | kr_tag_spawnables, tag_hold_stack, deposit_zone_ffa_750ms |
| 30 | `car` | Carrier | `missing_entities` | `no` | 3 | 60000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | neutral_oneflag_entity, ffa_carrier_scoring |
| 31 | `aon` | All or Nothing | `missing_entities` | `no` | 4 | 30000 | `sandstorm,littletown,subzero,kanji` | 0.37 | 33.5/347.9 | 6.9/3.1 | zero_ammo_start, melee_or_kill_refill, forced_class_9 |
| 32 | `md` | Mag Dump | `missing_entities` | `no` | 4 | 30000 | `sandstorm,littletown,subzero,kanji` | 0.37 | 33.5/347.9 | 6.9/3.1 | no_reload_weapon_box_pickups, forced_class_9 |
| 33 | `chs` | Chaos Snipers | `partial` | `yes` | 4 | 30000 | `arena` | 0.41 | 17.6/190.6 | 13.1/5.9 | chaos_movement_physics_overrides, 10_hp_1_ammo_sniper |
| 34 | `bhffa` | Bighead FFA | `partial` | `yes` | 4 | 30000 | `hq,eterno_simulator,piazza` | 0.36 | 24.7/133.7 | 7.3/3.3 | bighead_hitbox_scaling_per_kill |
| 35 | `zom` | Zombies | `missing_entities` | `no` | 5 | 30000 | `facility` | 0.15 | 166.7/357.4 | 0.0/0.0 | zombie_ai_waves, points_economy_buy_stations, finite_ammo_powerups |
| 36 | `imp` | Impulsed | `missing_entities` | `no` | 4 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | impulse_knockback_3x_non_obj, explosive_loadout_5_22, chaos_movement |
| 37 | `candy` | Candy Heist | `missing_entities` | `no` | 5 | 30000 | `burg,sandstorm,littletown,subzero,undergrowth,freight` | 0.43 | 26.4/123.2 | 6.7/3.0 | krunkscript_hollowmere_doors_cauldron_hollowmen |
