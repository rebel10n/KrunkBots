# KrunkBots feature specification (KRBOT1 canonical 48-dim)

Date: 2026-12-24
Reference runtime: `/home/dev/src/KrunkRust/engine/kr-bots/src/features.rs` and `engine/kr-server/src/bot_nn.rs::BotObservation::to_array()`
Feature count (`OBS_DIM`): `48`
Output count (`ACT_DIM`): `14`
Dtype: `float32` (IEEE 754 single precision, finite, no NaN or Inf)

Whenever this document and `engine/kr-bots/src/features.rs` disagree, `engine/kr-bots/src/features.rs` is authoritative.

## Normalization constants

All scaling uses fixed physical divisors and clamps (no dataset z-score mean/std). Non-finite inputs map to `0.0` (except `yaw_cos`, which defaults to `1.0`).

| Constant | Value |
| --- | --- |
| `POS_SCALE` | `100.0` |
| `VEL_SCALE` | `100.0` |
| `SPEED_SCALE` | `120.0` |
| `SLIDE_TIMER_SCALE` | `0.35` |
| `PITCH_SCALE` | `pi / 2` (`1.5707964`) |
| `ENEMY_REL_POS_SCALE` | `100.0` |
| `ENEMY_REL_VEL_SCALE` | `50.0` |
| `ENEMY_DIST_SCALE` | `100.0` |
| `ENEMY_YAW_ERR_SCALE` | `pi` (`3.1415927`) |
| `ENEMY_PITCH_ERR_SCALE` | `pi / 2` (`1.5707964`) |
| `WEAPON_CLASS_SCALE` | `15.0` |
| `WEAPON_RANGE_SCALE` | `200.0` |
| `BHOP_CHAIN_SCALE` | `10.0` |
| `THREAT_YAW_ERR_SCALE` | `pi` (`3.1415927`) |
| `GOAL_DIST_SCALE` | `100.0` |
| `GOAL_YAW_ERR_SCALE` | `pi` (`3.1415927`) |
| `NEXT_TURN_WEIGHT` | `0.25` |
| `AIR_TIME_SCALE` | `2.0` |

## Exact ordered 48-element feature vector

| Index | Name | Dtype | Formula | Clamp |
| --- | --- | --- | --- | --- |
| 0 | `self_pos_x` | `f32` | `pos[0] / 100.0` | `[-5.0, 5.0]` |
| 1 | `self_pos_y` | `f32` | `pos[1] / 100.0` | `[-5.0, 5.0]` |
| 2 | `self_pos_z` | `f32` | `pos[2] / 100.0` | `[-5.0, 5.0]` |
| 3 | `self_vel_x` | `f32` | `vel[0] / 100.0` | `[-3.0, 3.0]` |
| 4 | `self_vel_y` | `f32` | `vel[1] / 100.0` | `[-3.0, 3.0]` |
| 5 | `self_vel_z` | `f32` | `vel[2] / 100.0` | `[-3.0, 3.0]` |
| 6 | `self_speed` | `f32` | `hypot(vel[0], vel[2]) / 120.0` | `[0.0, 3.0]` |
| 7 | `on_ground` | `f32` | `1.0` if `on_ground` else `0.0` | `{0.0, 1.0}` |
| 8 | `crouching` | `f32` | `1.0` if `crouching` (`crouch_val > 0.5`) else `0.0` | `{0.0, 1.0}` |
| 9 | `slide_timer` | `f32` | `slide_timer / 0.35` | `[0.0, 1.0]` |
| 10 | `can_slide` | `f32` | `1.0` if `can_slide` else `0.0` | `{0.0, 1.0}` |
| 11 | `ammo_ratio` | `f32` | `ammo_ratio` | `[0.0, 1.0]` |
| 12 | `hp_ratio` | `f32` | `hp_ratio` (`hp / 100.0`) | `[0.0, 1.0]` |
| 13 | `reload_active` | `f32` | `1.0` if `reload_active` else `0.0` | `{0.0, 1.0}` |
| 14 | `yaw_sin` | `f32` | `sin(yaw)` | `[-1.0, 1.0]` |
| 15 | `yaw_cos` | `f32` | `cos(yaw)` | `[-1.0, 1.0]` |
| 16 | `pitch` | `f32` | `pitch / (pi / 2)` | `[-1.0, 1.0]` |
| 17 | `has_enemy` | `f32` | `1.0` if `has_enemy` else `0.0` | `{0.0, 1.0}` |
| 18 | `enemy_rel_pos_x` | `f32` | `enemy_rel_pos[0] / 100.0` | `[-3.0, 3.0]` |
| 19 | `enemy_rel_pos_y` | `f32` | `enemy_rel_pos[1] / 100.0` | `[-3.0, 3.0]` |
| 20 | `enemy_rel_pos_z` | `f32` | `enemy_rel_pos[2] / 100.0` | `[-3.0, 3.0]` |
| 21 | `enemy_rel_vel_x` | `f32` | `enemy_rel_vel[0] / 50.0` | `[-3.0, 3.0]` |
| 22 | `enemy_rel_vel_y` | `f32` | `enemy_rel_vel[1] / 50.0` | `[-3.0, 3.0]` |
| 23 | `enemy_rel_vel_z` | `f32` | `enemy_rel_vel[2] / 50.0` | `[-3.0, 3.0]` |
| 24 | `enemy_dist` | `f32` | `enemy_dist / 100.0` | `[0.0, 3.0]` |
| 25 | `enemy_los` | `f32` | `1.0` if `enemy_los` else `0.0` | `{0.0, 1.0}` |
| 26 | `enemy_yaw_err` | `f32` | `enemy_yaw_err / pi` | `[-1.0, 1.0]` |
| 27 | `enemy_pitch_err` | `f32` | `enemy_pitch_err / (pi / 2)` | `[-1.0, 1.0]` |
| 28 | `enemy_hp_ratio` | `f32` | `enemy_hp_ratio` | `[0.0, 1.0]` |
| 29 | `ray_0_fwd` | `f32` | `rays_8[0]` | `[0.0, 1.0]` |
| 30 | `ray_1_fwd_right` | `f32` | `rays_8[1]` | `[0.0, 1.0]` |
| 31 | `ray_2_right` | `f32` | `rays_8[2]` | `[0.0, 1.0]` |
| 32 | `ray_3_back_right` | `f32` | `rays_8[3]` | `[0.0, 1.0]` |
| 33 | `ray_4_back` | `f32` | `rays_8[4]` | `[0.0, 1.0]` |
| 34 | `ray_5_back_left` | `f32` | `rays_8[5]` | `[0.0, 1.0]` |
| 35 | `ray_6_left` | `f32` | `rays_8[6]` | `[0.0, 1.0]` |
| 36 | `ray_7_fwd_left` | `f32` | `rays_8[7]` | `[0.0, 1.0]` |
| 37 | `weapon_class` | `f32` | `weapon_class / 15.0` | `[0.0, 1.0]` |
| 38 | `weapon_range` | `f32` | `weapon_range / 200.0` | `[0.0, 2.0]` |
| 39 | `bhop_chain` | `f32` | `bhop_chain / 10.0` | `[0.0, 2.0]` |
| 40 | `arc_clearance` | `f32` | `arc_clearance` | `[0.0, 1.0]` |
| 41 | `threat_yaw_err` | `f32` | `threat_yaw_err / pi` | `[-1.0, 1.0]` |
| 42 | `goal_dist` | `f32` | `goal_dist / 100.0` | `[0.0, 3.0]` |
| 43 | `goal_yaw_err_with_turn` | `f32` | `(goal_yaw_err + next_turn_angle * 0.25) / pi` | `[-1.0, 1.0]` |
| 44 | `stuck_ratio` | `f32` | `stuck_ratio` | `[0.0, 1.0]` |
| 45 | `behavior_code` | `f32` | `behavior_code` | `[0.0, 1.0]` |
| 46 | `air_time` | `f32` | `air_time / 2.0` | `[0.0, 1.0]` |
| 47 | `strafe_phase_sin` | `f32` | `sin(strafe_phase)` | `[-1.0, 1.0]` |

## Exact ordered 14-element action output

Matches `engine/kr-bots/src/policy.rs::DecodedAction::from_raw`:

| Index | Name | Post-processing | Range / Decoding |
| --- | --- | --- | --- |
| 0 | `move_z` | `tanh(raw[0])` | `[-1.0, 1.0]` forward/back |
| 1 | `move_x` | `tanh(raw[1])` | `[-1.0, 1.0]` strafe right/left |
| 2 | `jump` | `sigmoid(raw[2]) > 0.5` | boolean |
| 3 | `crouch` | `sigmoid(raw[3]) > 0.5` | boolean |
| 4 | `fire` | `sigmoid(raw[4]) > 0.5` | boolean |
| 5 | `aim_dyaw` | `tanh(raw[5])` | `[-1.0, 1.0]` |
| 6 | `aim_dpitch` | `tanh(raw[6])` | `[-1.0, 1.0]` |
| 7 | `reload` | `sigmoid(raw[7]) > 0.5` | boolean |
| 8 | `strafe_bias` | `tanh(raw[8])` | `[-1.0, 1.0]` |
| 9 | `reserved_9` | identity (`0.0` target) | reserved |
| 10 | `reserved_10` | identity (`0.0` target) | reserved |
| 11 | `reserved_11` | identity (`0.0` target) | reserved |
| 12 | `reserved_12` | identity (`0.0` target) | reserved |
| 13 | `reserved_13` | identity (`0.0` target) | reserved |

`sigmoid(x) = 1.0 / (1.0 + exp(-clamp(x, -12.0, 12.0)))`.
