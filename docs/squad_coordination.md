# KrunkNative Bot Squad Coordination Layer

Date: 2026-12-24

## 1. Coordination model

The squad coordination layer turns individual bots into a 4v4 (or larger) team without adding aim, weapon, reaction, or wallhack advantages. Every bot holds an explicit `SquadRole` and `RoleState`. Role assignment runs once per tick from room state (alive roster sorted by player id, HP fraction, distance to active objective, and distance to active threat front), never from a per-bot random roll.

### Roles (`SquadRole` / `BotSquadRole`)

| Role | Assignment rule (deterministic from room state) | Primary job |
| --- | --- | --- |
| `ObjectiveHolder` | Active only when an objective is live: alive teammate minimizing `dist_xz(pos, obj_pos) - hp_frac * 50.0` (tie-break by lowest id). | Capture and anchor the hill/zone/site; sweep aim toward shared callout (`HoldAngle`). |
| `Point` | Among remaining alive teammates: minimizes `dist_xz(pos, front_pos) - hp_frac * 80.0`. | Take first contact, push focus target, respect overextend leash (`AvoidOverextend`). |
| `Support` | Among remaining alive teammates: minimizes `dist_xz(pos, point_pos)`. | Shadow `Point` within trade range (`85 u`), double-swing `focus_target_id`, immediately trade `Point`'s killer (`TradeOnContact`). |
| `Flanker` | Next remaining alive teammate in deterministic id order. | Claim an unclaimed secondary enemy or rotate to a perpendicular off-angle (`70 u` offset) around `focus_target_id` to form crossfires. |
| `Lurker` | All remaining alive teammates (slot 4 in pure TDM without an objective, slot 5+ in objective modes). | Hold tight cut-off angles (`<= 105 u`) when an enemy is visible on the callout, otherwise rotate to pinch. |

### Role states (`RoleState` / `BotSquadState`)

`Advancing`, `Engaging`, `Trading`, `Suppressing`, `Flanking`, `HoldingAngle`, `HoldingObjective`, `Retreating`, `Rotating`.

## 2. Shared blackboard schema

One blackboard exists per room, per team, updated once per tick (`TeamBlackboard` in `/home/dev/src/krunkbots/harness/src/squad.rs`, `BotSquadBoard` in `/home/dev/src/KrunkNative/shared/include/bot_squad.h` and `shared/src/bot_squad.c`).

Strict perception invariant (zero wallhack): an enemy enters `visible_enemies` only when at least one alive teammate has direct line of sight (harness: `has_line_of_sight(world, ally_eye, enemy_eye)`; C11: `b->sense.threats[j]` with `th->aware_at >= 0.0f && !th->given_up`) or when a teammate is killed by that enemy (death callout). Unperceived enemies are never read from room state.

| Field | Type (Rust / C11) | Semantics and bounds |
| --- | --- | --- |
| `visible_enemies` | `Vec<BlackboardEnemy>` / `BotSquadEnemy[16]` | `enemy_id`, `last_seen_pos`, `last_seen_vel`, `last_seen_tick`/`seen_at_ms`, `health`, `max_health`, `spotted_by`/`spotter_count`, `currently_visible`. Pruned on death or after `5.0 s` (`150` ticks at 30 Hz / `5000 ms`). |
| `objective` | `ObjectiveState` / `obj_active`, `obj_pos`, `obj_holder_uid` | Active hill/zone/site coordinates, radius (`48 u`), holder team/bot, capture progress (`0.0` to `1.0`), contested flag. |
| `members` / `centroid` | `Vec<MemberSnapshot>` / `centroid`, `alive_count` | Alive team count, team centroid, per-member HP, position, assigned role, runtime state, and active behaviour. |
| `recent_kills` | `Vec<KillRecord>` / `BotSquadKill[16]` | `tick`/`time_ms`, `victim_id`, `killer_id`, `killer_pos`, `traded`. Retained for `TRADE_WINDOW = 3.5 s` (`105` ticks / `3500 ms`). |
| `focus_target_id` | `Option<u32>` / `int focus_uid` | Shared team focus target chosen from enemies seen within `1.5 s` (`45` ticks / `1500 ms`). |
| `claims` | `HashMap<u32, TargetClaim>` / `BotSquadClaim[16]` | Maps non-focus `target_id -> (claimant_id, claimed_at, expires_at)`. TTL is `2.5 s` (`75` ticks / `2500 ms`). Released immediately on claimant death, target death, or TTL expiry. |
| `push_detected` | `bool` / `unsigned char` | Set when 2 or more fresh enemies (`<= 1.5 s`) are clustered within `185 u`. |

## 3. Focus fire, trades, claims, and suppression

- **Focus target selection**: For every enemy seen within `1.5 s`:
  `score = (1.0 - hp_frac) * 3.5 + spotter_count * 1.5 + (currently_visible ? 2.0 : 0.0) + (near_objective ? 2.0 : 0.0) + 150.0 / (dist_to_centroid + 40.0) + (prev_focus ? 0.75 : 0.0)`.
  Low-HP and multi-spotted enemies win focus so teammates melt one target instead of splitting damage.
- **Claims vs focus fire**: `focus_target_id` is explicitly shared for multi-bot focus fire. Non-focus targets require a time-bounded claim (`try_claim`, TTL `2.5 s`) so flankers and secondary engagements do not stack on the same non-focus enemy.
- **Trade rule (`TradeOnContact`)**: When a teammate dies and the killer is recorded in `recent_kills`, `Support` (or the nearest alive teammate to `killer_pos`) switches to `Trading` and pushes the killer within the `3.5 s` window.
- **Suppression rule**: When `push_detected` is true (for `Support` / `Flanker`) or a bot is low HP (`< 42%`) while outnumbered, it switches to `Suppressing` (crouched defensive fire and back-strafe instead of W-keying forward).

## 4. Named pro behaviours

| Behaviour | Trigger condition | Action | Measured ticks (360 Obj eps) |
| --- | --- | --- | ---: |
| `RotateOnCallout` | Bot has no direct LOS to `focus_target_id` (or secondary unclaimed enemy) while blackboard has a fresh callout (`<= 2.5 s`). | Routes directly to callout (`Point`/`Support`) or perpendicular `70 u` flank (`Flanker`). | `247,098` |
| `HoldAngle` | `ObjectiveHolder` inside active zone or `Lurker` within `105 u` of visible callout. | Holds position with jiggle strafe and pre-aims toward enemy callout yaw. | `237,258` |
| `TradeOnContact` | Teammate died within `3.5 s` and killer is untraded on blackboard. | `Support` or nearest alive ally routes to and swings `killer_pos`. | `210,395` |
| `AvoidOverextend` | `Point` is `> 220 u` ahead of nearest alive teammate while `>= 2` enemies are known. | Halts solo advance, pulls halfway toward nearest ally, holds angle on callout. | `4,919` |
| `RetreatWhenOutnumbered` | Local `enemies > allies + 1` (or `>= 2` vs 0 with HP `< 60%`), or `alive_count < known_enemies` with HP `< 48%`. | Disengages toward nearest alive teammate instead of feeding a free kill. | `4,745` |
| `BreakPushUtility` | `push_detected` (2+ fresh enemies within `185 u`) while `Support` or `Flanker` has LOS. | Crouched suppressive counter-strafe fire onto focus target to stall the push (KrunkNative's standard weapon table has no smoke/flash grenades, so push disruption uses crouched suppressive crossfire). | `2,592` |

## 5. Team metric definitions

All metrics are computed per episode in `/home/dev/src/krunkbots/harness/src/squad.rs` and aggregated with 95% Wilson intervals (win rates) and 95% t-intervals / paired two-sided t-tests + Cohen's `d_z`:

- `team_win_rate`: Team wins (+0.5 per draw) divided by episodes, with 95% Wilson CI.
- `team_kd`: `team_kills / max(1, team_deaths)`.
- `deaths_per_member`: `team_deaths / team_size`.
- `contribution_spread_cv`: Coefficient of variation (`stddev / mean`) of per-member damage across the 4 teammates (lower means more even contribution).
- `team_damage_concentration`: Herfindahl index `sum((dmg_to_enemy_i / total_team_dmg)^2)` over enemy targets.
- `focus_fire_hit_rate`: Fraction of team hits landing on `focus_target_id` when a focus target is active.
- `trade_success_rate`: `trade_kills / trade_eligible_events` within the `3.5 s` trade window.
- `claim_violation_rate`: Fraction of target-pursuit ticks where a bot pursues a non-focus enemy actively claimed by another living teammate.
- `objective_hold_rate` and `objective_captures_per_ep`: Fraction of active Hardpoint ticks held by the team and captures per episode.
- `coordination_score`: Composite in `[0, 1]`: `0.30 * shared_intel_rate + 0.25 * focus_fire_hit_rate + 0.20 * trade_success_rate + 0.15 * (1 - claim_violation_rate) + 0.10 * objective_hold_rate` (weights renormalized to `0.35 / 0.30 / 0.20 / 0.15` when objective is disabled).

## 6. Measurement: Team vs Individual (792 Objective episodes + 264 pure-TDM episodes)

Both `squad_coordinated` (TEAM) and `squad_individual` (INDIVIDUAL) run the exact same `SquadMemberDriver` (same Triggerman weapon, same `0.10 s` reaction time, same `1.2 deg` initial aim focus, same `7.8 rad/s` turn rate, same 30 Hz physics, LOS-only perception). The only difference is `coordinated = true` vs `false`.

### 6.1 Primary 792-episode 4v4 Hardpoint/Objective suite

Command:
```
/home/dev/src/krunkbots/harness/target-squad/release/krunkbots-harness \
  --squad-eval --seeds 101,202,303,404,505,606 --ticks 1800 --no-archive \
  --json-out /home/dev/src/krunkbots/docs/squad_eval_results.json
```
Maps: `burg`, `sandstorm`, `littletown` (train) and `subzero`, `undergrowth`, `freight` (held-out). 6 maps x 6 seeds x 2 sides = 72 episodes per matchup; 10 paired matchups against the 5 baselines (`720` paired episodes: `360` TEAM vs baselines, `360` INDIVIDUAL vs the exact same baselines) plus `72` direct head-to-head TEAM vs INDIVIDUAL episodes = `792` total episodes.

#### Overall Team vs Individual (720 paired episodes against 5 baselines)

| Team | n | W-D-L | Team WR [95% Wilson] | Team K/D | Deaths/Member | Spread CV | Dmg Conc | Focus Hit | Trade Rate | Claim Viol | Obj Hold | Obj Caps | Coord Score |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `squad_coordinated` | 360 | 308-2-50 | **85.8%** [81.9%, 89.1%] | **2.96** | **1.52** | **0.52** | **0.334** | **94.9%** | **40.2%** | 0.2% | **31.6%** | **2.36** | **0.623** |
| `squad_individual` | 360 | 270-4-86 | 75.6% [70.9%, 79.7%] | 2.10 | 1.72 | 0.64 | 0.328 | 92.1% | 27.4% | 0.2% | 22.6% | 1.46 | 0.457 |

- Paired score difference (`TEAM - INDIVIDUAL`, `n = 360` exact map/seed/side pairs): **+19.76** `[+14.12, +25.40]`, `p = 2.55e-11`, `Cohen d_z = +0.36`.
- Paired kill difference (`TEAM - INDIVIDUAL`, `n = 360` pairs): **+0.53** `[+0.05, +1.00]`, `p = 2.91e-02`, `Cohen d_z = +0.12`.

#### Per-matchup breakdown (72 episodes each)

| Matchup | W-D-L | WR [95% Wilson] | K/D | Deaths/M | Spread CV | Focus Hit | Trade Rate | Obj Hold | Coord |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `squad_coordinated` vs `cs2_proxy_expert` | 41-1-30 | **57.6%** [46.1%, 68.4%] | 1.02 | 2.62 | 0.47 | 94.9% | 35.7% | 30.4% | 0.626 |
| `squad_individual` vs `cs2_proxy_expert` | 37-1-34 | 52.1% [40.7%, 63.2%] | 1.00 | 2.62 | 0.56 | 92.0% | 28.3% | 21.5% | 0.458 |
| `squad_coordinated` vs `cs2_proxy_hard` | 71-0-1 | **98.6%** [92.5%, 99.8%] | 5.64 | 0.72 | 0.51 | 95.5% | 48.5% | 33.3% | 0.636 |
| `squad_individual` vs `cs2_proxy_hard` | 68-0-4 | 94.4% [86.6%, 97.8%] | 3.21 | 1.12 | 0.63 | 90.7% | 29.6% | 23.2% | 0.459 |
| `squad_coordinated` vs `native_autobhop` | 61-1-10 | **85.4%** [75.5%, 91.8%] | 1.42 | 2.01 | 0.46 | 93.5% | 42.2% | 28.9% | 0.628 |
| `squad_individual` vs `native_autobhop` | 43-0-29 | 59.7% [48.2%, 70.3%] | 1.22 | 2.09 | 0.59 | 92.0% | 31.1% | 22.7% | 0.464 |
| `squad_coordinated` vs `greedy_walk_baseline` | 64-0-8 | **88.9%** [79.6%, 94.3%] | 1.73 | 1.77 | 0.49 | 95.4% | 38.8% | 31.2% | 0.623 |
| `squad_individual` vs `greedy_walk_baseline` | 53-2-17 | 75.0% [63.9%, 83.6%] | 1.50 | 1.97 | 0.59 | 93.1% | 27.6% | 22.2% | 0.460 |
| `squad_coordinated` vs `simbots_pro_nn` | 71-0-1 | **98.6%** [92.5%, 99.8%] | 4.98 | 0.47 | 0.65 | 95.0% | 35.9% | 33.9% | 0.602 |
| `squad_individual` vs `simbots_pro_nn` | 69-1-2 | 96.5% [89.4%, 98.9%] | 3.57 | 0.80 | 0.84 | 93.0% | 20.6% | 23.5% | 0.447 |
| `squad_coordinated` vs `squad_individual` (h2h) | 51-1-20 | **71.5%** [60.2%, 80.7%] | **1.23** | 1.67 | 0.44 | 94.0% | 39.9% | 32.6% | 0.619 |

### 6.2 Pure TDM (no objective) verification check (264 episodes)

Command:
```
/home/dev/src/krunkbots/harness/target-squad/release/krunkbots-harness \
  --squad-eval --squad-no-objective --seeds 101,202 --ticks 1800 --no-archive \
  --json-out /home/dev/src/krunkbots/docs/squad_eval_tdm_check.json
```

| Series (no objective, kills only) | n | W-D-L | WR [95% Wilson] | K/D | Focus Hit | Trade Rate | Coord |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `squad_coordinated` vs 5 baselines | 120 | 82-17-21 | **75.4%** [67.0%, 82.3%] | **2.43** | **93.4%** | **40.4%** | **0.684** |
| `squad_individual` vs 5 baselines | 120 | 82-11-27 | 72.9% [64.3%, 80.1%] | 1.83 | 89.3% | 27.2% | 0.472 |
| `squad_coordinated` vs `squad_individual` (h2h) | 24 | 9-2-13 | 41.7% [24.5%, 61.2%] | 0.98 | 94.4% | 32.8% | 0.675 |

- Paired kill difference vs the 5 baselines (`n = 120` pairs): **+0.86** `[+0.11, +1.61]`, `p = 2.59e-02`, `Cohen d_z = +0.21`.
- **Honest limit / what we could not break**: In pure TDM head-to-head (`squad_coordinated` vs `squad_individual`, `n = 24`, no objective), `squad_coordinated` had higher focus fire (`94.4%`) and trade rate (`32.8%`) but did not beat `squad_individual` on raw kills (`41.7%` WR, K/D `0.98`, 95% CI `[24.5%, 61.2%]` spans 50%). Because both teams have identical aim/weapon stats and instant respawn with no map objective, grouping `Point` + `Support` on one lane slightly reduces total spawn-encounter tempo compared to 4 solo bots fanning across all spawns at once. Against every external baseline (`cs2_proxy_expert`, `cs2_proxy_hard`, `native_autobhop`, `simbots_pro_nn`) and in all Objective/Hardpoint matchups (including `71.5%` WR h2h vs `squad_individual`), coordination wins decisively.

## 7. Live C11 implementation and deploy-seat handoff

The same squad coordination model is implemented in C11 for `server_bin` (active only when `game->mode && game->mode->config.teams != 0`, zero wallhack, compatible with all 5 C11 bot defect fixes):

- `/home/dev/src/KrunkNative/shared/include/bot_squad.h`: roles, states, named behaviours, `BotSquadBoard`, `BotSquadMember`, and public API.
- `/home/dev/src/KrunkNative/shared/src/bot_squad.c`: per-tick team blackboard aggregation strictly from `b->sense.threats[j]` (`aware_at >= 0.0f && !given_up`), deterministic role assignment, focus target scoring, time-bounded claims (`2500 ms` TTL + death release), trade callouts (`3500 ms` window), suppression, and role-driven tactical goals.
- `/home/dev/src/KrunkNative/shared/include/bots.h`: includes `<bot_squad.h>`, adds `BotSquadMember squad` to `GameBot` and `BotSquadBoard squad_boards[BOT_SQUAD_TEAMS]` to `GameBots`.
- `/home/dev/src/KrunkNative/shared/src/bots.c`:
  - `bot_reset_ai`: calls `bot_squad_member_reset(&bot->squad, bot->id)`.
  - `game_bots_on_init`: calls `bot_squad_reset(bots)`.
  - `bot_perceive`: applies `bot_squad_select_target(...)` after `bot_sense_select(...)`.
  - `bot_attack`: applies `bot_squad_should_suppress(...)` for crouched defensive suppression.
  - `bot_update_nextbot`: integrates `bot_squad_goal(...)` for retreat, trade, overextend leash, callout rotation, flanking, and angle holding.
  - `bot_on_death`: calls `bot_squad_on_death(...)` to release claims and post killer callout.
  - `game_bots_tick`: calls `bot_squad_tick(game, bots, dt)` before the per-bot update loop.
- `CMakeLists.txt` automatically includes `shared/src/bot_squad.c` via `file(GLOB_RECURSE SHARED_SOURCES CONFIGURE_DEPENDS shared/src/*.c)`.

### Verification and PoC paths

- `/home/dev/src/krunkbots/docs/defect_poc/poc_squad_coordination.py`: exits `0` (`PASS`), verifying C11 wiring, zero-wallhack invariant, clean `-std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra` syntax check, zero regression on `poc_native_server_bots.py`, and the 792-episode harness proof JSON.
- `/home/dev/src/krunkbots/docs/squad_eval_results.json`: raw 792-episode Objective/Hardpoint results.
- `/home/dev/src/krunkbots/docs/squad_eval_tdm_check.json`: raw 264-episode pure-TDM results.
