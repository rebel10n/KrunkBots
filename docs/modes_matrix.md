# KrunkNative Game Modes Training Matrix and Schema Specification

Date: 2026-12-24
Scope: `KrunkNative` (C11 dedicated server `server_bin`), `KrunkRust` (`engine/kr-bots`, `engine/kr-server`), `krunker-frontend`, and `krunkbots` training and validation pipeline.
Machine-readable companion: `/home/dev/src/krunkbots/docs/modes_matrix.json`.

## 1. Source Reconciliation (Live vs C11 Server vs Frontend vs Rust Sim)

Every mode ID, key, name, team count, timer, and map pool in this document was verified directly on 2026-12-24 against four authoritative sources:

1. **Live server list (`https://game.rust.krunk.io/game-list`)**:
   - Served 47 active Ashburn lobbies (`kn-gameserver@1..47` on `172.16.5.10`, ports `21015..21061`, `max_players = 8`, `bot_quota = 8`, `bot_quota_grace = 10`, `bot_difficulty = normal`, `modes rotation`).
   - Active modes on live lobbies: `0` Free for All (19 lobbies), `2` Hardpoint (8 lobbies), `3` Capture the Flag (8 lobbies), `19` Kill Confirmed (8 lobbies), `25` Domination (4 lobbies).
   - Matches `g_rotation_modes[5] = {0, 2, 3, 19, 25}` in `/home/dev/src/KrunkNative/shared/src/modes/modes.c:35`.
2. **C11 dedicated server (`server_bin`)**:
   - `/home/dev/src/KrunkNative/shared/include/modes.h` and `/home/dev/src/KrunkNative/shared/src/modes/modes.c` define **38 modes (`id = 0..=37`)**: 37 v7/v10 table entries (`0..=36`) plus `37` Candy Heist (v10.0.4 event mode).
   - Mode ID `38` (`MODE_ID_RESERVED_RANKED_38`) is reserved for former KrunkNative Ranked and never assigned (`mode_config(38)` returns `NULL`).
   - Default server tick rate is `30 Hz` (`server/src/config.c:51`, configurable `1..240 Hz`; Prop Hunt sets `tickR = 20` in `modes.json`). Default round length is `config.gameTime = 4` minutes (`240 s`, `shared/src/game.c:37`), default `max_players = 8` (`game.c:35`), default respawn delay is `GAME_DEATH_DELAY = 2.8 s` (`shared.h:2155`), overtime is `60 s` (`modes.h:95`), intermission is `25 s` (`shared.h:2154`).
   - Official maps under `/home/dev/src/KrunkNative/assets/maps/official/*.json`: 47 maps (`00_burg.json` through `46_candy_heist.json`), 45 of which declare explicit `modes` arrays (`Shipyard` and `slide_moonlight` omit the `modes` field).
3. **Frontend UI (`/home/dev/src/krunker-frontend/dist/data/modes.json`)**:
   - Exact 1:1 agreement with `modes.c` on all 38 mode IDs (`0..=37`), keys, names, team flags, timers, and special rules.
4. **Rust simulation (`KrunkRust/engine/kr-server` and `krunkbots/harness`)**:
   - `engine/kr-server/src/scoring.rs::mode_rules_for()` explicitly recognizes 7 mode IDs: `0` (FFA default), `1` (TDM), `2` (Hardpoint), `3` (CTF), `19` (Kill Confirmed), `25` (Domination), and `26` (Squad Deathmatch, `multi_team = 4`). All other IDs fall back to FFA rules.
   - `engine/kr-server/src/sim.rs` runs authoritative 30 Hz physics, hitscan combat, spawn selection, and basic `ObjectiveZone` capture (`room.rs:1589`). It does **not** yet simulate flags (`ModeFlag`), dog tags / KR tags (`ModeSpawnable`), multi-zone Domination (`ModeDomZone`), Defuse bomb/sites (`ModeBomb`), weapon-tier progression, prop disguises, Stalker v10 leap/invisibility, PvE AI waves, or KrunkScript triggers.
   - Disagreement summary: live `game-list` exposes 5 rotation modes; `server_bin` and `modes.json` implement 38 modes; `kr-server` can express 3 modes natively (`0`, `1`, `26`) and 6 modes partially as combat/zone proxies (`2`, `8`, `13`, `16`, `27`, `33`, `34`), while 28 modes require additional sim entities or are non-combat.

## 2. Complete 38-Mode Enumeration

All modes use `30 Hz` server tick rate unless noted (`tickR = 20` for Prop Hunt). Default lobby cap is `8` players (`4v4` in 2-team modes, `2v2v2v2` in 4-team SDM).

| ID | Key | Display Name | Live Rot | Teams / Composition | Round Length | Respawn / Lives | Win Condition and Objective Mechanics | Official Maps | Current Rust Sim Support |
| ---: | --- | --- | --- | --- | --- | --- | --- | ---: | --- |
| 0 | `ffa` | Free for All | Yes (19) | FFA (up to 8) | 240 s | 2.8 s respawn | Highest score at timer end (or score limit). Pure deathmatch. | 35 | Full (`harness_ready`) |
| 1 | `tdm` | Team Deathmatch | No | 2 teams (4v4) | 240 s | 2.8 s respawn | Highest team score at timer end. Kills feed team score. | 19 | Full (`harness_ready`) |
| 2 | `point` | Hardpoint | Yes (8) | 2 teams (4v4) | 240 s | 2.8 s respawn | Rotating active objective zone every 60 s; +10 team pts per 1.5 s tick while held uncontested. | 25 | Partial (`harness_ready`; missing 60 s rotation + contested lock) |
| 3 | `ctf` | Capture the Flag | Yes (8) | 2 teams (4v4) | 240 s | 2.8 s respawn | Steal enemy flag and touch home base while own flag is at base; dropped flag returns after 45 s; carrier ping every 2.5 s. | 16 | Missing entities (`ModeFlag`, carry/drop/cap) |
| 4 | `bhop` | Parkour | No | FFA friendly | 240 s / ownTime | Instant / reset key | Speed-run checkpoints (`logTime`, `ownTime`, `sendR = 5`, `allowReset`). | 1 | Partial (missing checkpoints, ownTime, reset) |
| 5 | `hide` | Hide & Seek | No | 2 teams (Hiders vs Seekers) | 240 s | Touch converts | 10 s pick + 45 s lock timers; Hiders 0.8x speed, no weapons, friendly; Seeker touch converts Hider to Seeker; Hiders win if any survive. | 0 (custom) | Missing entities (wait timers, touch convert) |
| 6 | `infect` | Infected | No | 2 teams (Survivors vs Infected) | 240 s | Kill converts | 20 s pick timer; Infected forced class 9 (Runner) at 1.15x speed; kills convert Survivors to Infected; Survivors win if any survive. | 0 (custom) | Missing entities (wait timer, kill convert, class/speed) |
| 7 | `race` | Race | No | FFA friendly | Untimed (count up) | Checkpoint / finish | 15 s start lock; reach all `PREFAB_SCORE_ZONE` targets fastest (`sendR = 5`, no weapons). | 0 (custom) | Missing entities (score zones, race clock) |
| 8 | `lms` | Last Man Standing | No | 2 teams | 300 s | 1 life (no regen) | Eliminate opposing team; last team with living players wins. | 0 (custom) | Partial (`harness_ready` proxy; missing 1-life + no regen) |
| 9 | `simon` | Simon Says | No | 2 teams (Followers vs Simon) | 240 s | Simon rules | 10 s pick timer, `minPlayers = 3`; social/host-driven mode. | 0 (custom) | Missing entities (social mode, excluded from combat training) |
| 10 | `gun` | Gun Game | No | FFA (party) | 240 s | 2.8 s respawn | Progress through 21-weapon `weaponOrder` (1 kill per tier; melee demotes victim); first to finish tier 21 wins. | 12 | Missing entities (21-weapon tier state, melee setback) |
| 11 | `prop` | Prop Hunt | No | 2 teams (Prop vs Seekers) | 240 s (`tickR = 20`) | 1 life (no regen) | 10 s + 30 s seeker lock; Props disguise as map objects (3 switches, periodic taunts); Props win if any survive. | 0 (custom) | Missing entities (prop disguise, switches, taunts) |
| 12 | `boss` | Boss Hunt | No | 2 teams (Heros vs Boss) | 240 s | Standard | 15 s pick timer; 1 high-HP Boss vs Heros; Boss wins on timer or elimination, Heros win on Boss kill. | 0 (custom) | Missing entities (boss pick + HP scaling) |
| 13 | `clas` | Classic FFA | No | FFA (party) | 240 s | 2.8 s respawn | FFA with `noSliding`, `noWallJ`, `noKnives`, `noMelee`, `noStreaks`, `impulseMlt = 0`, `realMov`. | 0 (custom) | Partial (`harness_ready` proxy; missing movement restriction flags) |
| 14 | `depo` | Deposit | No | 2 teams (4v4) | 240 s | 2.8 s respawn | Kills drop victim's KR Tags + 1 (max 20 held, clusters of 3); deposit 1 tag per 500 ms on active objective; first team to 65 tags wins. | 18 | Missing entities (KR tag spawnables, hold stack, deposit tick) |
| 15 | `stalk` | Stalker | No | 2 teams (Living vs Stalker) | 240 s | 1 life | 15 s pick; v10 Stalker has opacity 0.1, leap, wall-stick, HP `200 + 50*(N-1)`, heal 50 on kill; Living at 0.65x speed with anti-camp Dizzy. | 1 | Missing entities (Stalker v10 kit, invisibility, Dizzy) |
| 16 | `king` | King of the Hill | No | FFA | 240 s | 2.8 s respawn | Random rotating hills; +10 pts only for lone occupant; `killMlt = 0.15`, `hillMlt = 0.05` defender bonus. | 0 (custom) | Partial (`harness_ready` proxy; missing random hill + lone-occupant) |
| 17 | `oinc` | One in the Chamber | No | FFA (party) | 240 s | 3 lives, 3 s forceSpawn | 10 HP, forced class 10, `ammoLimit = 1`, `noReloads`; each kill grants 1 bullet; last player with lives wins. | 0 (custom) | Missing entities (3 lives, 1-ammo rule, kill bullet grant) |
| 18 | `trade` | Trade | No | FFA friendly | Untimed (0 s) | Friendly | Social item trading lobby (`canTrade`, `noHPbars`, `maxNoMov = 180 s`, `sendR = 5`). | 1 | Non-combat (excluded from combat training) |
| 19 | `kc` | Kill Confirmed | Yes (8) | 2 teams (4v4) | 240 s | 2.8 s respawn | Kills drop dog tags (8 s TTL); enemy tag pickup confirms (+1 team), ally tag pickup denies; first team to 65 confirms wins. | 21 | Missing entities (dog-tag spawnables, confirm/deny) |
| 20 | `def` | Defuse | No | 2 teams (Defenders vs Attackers) | 240 s (multi-round) | 1 life (no regen) | 10 s comp warmup; Attackers (team 2) pick up bomb weapon 17, hold M1 2 s on `BOMB_SITE` to plant (40 s fuse); Defenders (team 1) hold M1 4 s to defuse. `realMov`, `hitBoxPad = 0.5`. | 0 (custom) | Missing entities (bomb pickup 17, sites, plant/defuse/fuse, rounds) |
| 21 | `shrp` | Sharp Shooter | No | FFA (party) | 240 s | 2.8 s respawn | Forced class 9; global active weapon rotates every 20 s (`MODE_WEAPON_ROTATE`). | 8 | Missing entities (20 s global weapon rotation) |
| 22 | `trai` | Traitor | No | 2 teams (Innocent vs Traitor) | 240 s | 1 life (no regen) | 15 s pick, `minPlayers = 3`, `fakeNames`, `dmgTeam`, `noKillFeed`, `noDeadChat`; social deduction elimination. | 0 (custom) | Missing entities (hidden roles, fake names, friendly fire) |
| 23 | `raid` | Raid | No | Co-op friendly | 1500 s (25 min) | 1 life (no regen) | PvE co-op (`botsAsAI`, `sendR = 5`, `minPlayers = 1`); clear AI enemies and bosses to finish run. | 4 | Missing entities (PvE AI, raid triggers, boss encounters) |
| 24 | `blitz` | Blitz | No | 2 teams (4v4) | 240 s | 2.8 s respawn | Fast CTF (`rush = 1`): can capture even while own flag is away; capper respawns immediately. | 0 (custom) | Missing entities (flag entities, rush cap rule) |
| 25 | `dom` | Domination | Yes (4) | 2 teams (4v4) | 240 s | 2.8 s respawn | Multiple `DOMINATION_ZONE` areas; 10 s base capture (`+0.2` per extra ally, `1.5x` lockout break); owned zones score +10 every 1.5 s. | 15 | Missing entities (`ModeDomZone`, 10 s capture, lockout) |
| 26 | `sdm` | Squad Deathmatch | No | 4 teams (2v2v2v2) | 240 s | 2.8 s respawn | 4-team deathmatch (`multiTeam = 4`); highest team score wins. | 0 (custom) | Full (`kr-server` supports 4 teams; harness is 1v1 until N-player mode) |
| 27 | `krank` | Kranked FFA | No | FFA | 240 s | 5 s forceSpawn | Kill arms 15 s timer with 1.25x speed, 0.35x reload time, 0.85x fire interval; timer expiry kills player. | 23 | Partial (`harness_ready` proxy; missing 15 s timer + bonuses) |
| 28 | `tdf` | Team Defender | No | 2 teams (4v4) | 240 s | 2.8 s respawn | Single neutral flag (`oneflag`); carrier scores +20/tick; kill score multipliers (`1.25x` carrier, `1.0x` team, `0.5x` non-carrier). | 14 | Missing entities (neutral oneflag, carrier multipliers) |
| 29 | `depoffa` | Deposit FFA | No | FFA (party) | 240 s | 2.8 s respawn | FFA Deposit: drop KR Tags on death, deposit 1 tag per 750 ms on active objective (`objScore = 75`, `tagLimit = 65`). | 20 | Missing entities (KR tag spawnables, deposit zone) |
| 30 | `car` | Carrier | No | FFA (event/no custom) | 240 s | 2.8 s respawn | FFA version of Team Defender (`oneflag`, `objScore = 20`, same carrier multipliers). | 0 (custom) | Missing entities (neutral oneflag) |
| 31 | `aon` | All or Nothing | No | FFA (event 4) | 240 s | 3 s forceSpawn | Forced class 9, starting weapon 16, `ammoLimit = 0`, `noReloads`, `noKnives`; melee/kill refills ammo. | 4 | Missing entities (0-ammo start, kill refill) |
| 32 | `md` | Mag Dump | No | FFA (event 5) | 240 s | 3 s forceSpawn | Forced class 9, starting weapon 2, `noReloads`; pick up dropped weapon boxes to reload/swap. | 4 | Missing entities (weapon-box spawnables) |
| 33 | `chs` | Chaos Snipers | No | FFA (party) | 240 s | 3 s forceSpawn | Forced class 0 (Sniper), 10 HP, 1 ammo, `gravMlt = 0.92`, `jumpMlt = 1.5`, `groundAccel = 2.0`, walljump enabled. | 1 | Partial (`harness_ready` proxy; missing chaos physics multipliers) |
| 34 | `bhffa` | Bighead FFA | No | FFA (party) | 240 s | 2.8 s respawn | FFA where `headMlt` grows by `+0.1` per kill up to `3.0x`. | 3 | Partial (`harness_ready` proxy; missing head hitbox scaling) |
| 35 | `zom` | Zombies | No | Co-op friendly (event) | Untimed (0 s) | 1 life (`regenMlt = 0.1`) | Endless PvE waves; `starterScore = 150`, `pointsPerHit = 0.085`, `finiteAmmo`, `noSliding`, `noWallJ`, powerups and buyables. | 1 | Missing entities (AI waves, points economy, finite ammo, powerups) |
| 36 | `imp` | Impulsed | No | FFA (party/event) | 240 s | 3 s forceSpawn | Forced class 0, starting weapons `[5, 22]`, `explMlt = 5.0`, `explSMlt = 2.0`, `impulseMlt = 3.0`, `nonObjImpulse`, chaos movement. | 0 (custom) | Missing entities (impulse knockback, chaos movement) |
| 37 | `candy` | Candy Heist | No | FFA (event 10) | 360 s | Standard | Official map 46 (`46_candy_heist.json`) KrunkScript event: knock lit doors for candy, bank at Cauldron, dodge Hollowmen. | 1 | Missing entities (KrunkScript map logic) |

## 3. Feature Gap Analysis (48-Dim `KRBOT1` Core vs Mode Requirements)

The canonical 48 features in `/home/dev/src/KrunkRust/engine/kr-bots/src/features.rs` cover self kinematics (`0..16`), nearest enemy tracking (`17..28`), 8 horizontal clearance rays (`29..36`), weapon/bhop/nav/behavior context (`37..47`).

### 3.1 Per-Family Audit of Existing 48 Features

| Mode Family (Mode IDs) | Populated `KRBOT1` Indices | Meaningless / Constant / Under-Specified Indices | Critical Missing State (Mode-Specific) |
| --- | --- | --- | --- |
| **Deathmatch Core** (`0, 1, 13, 26, 27, 34`) | `0..47` all active (except `42..43` only track roam waypoints; `9..10` constant `0` in Classic FFA `13`) | `45` (`behavior_code`) is heuristic-only; no team awareness in `1, 26`; no Kranked timer in `27`; no `head_mlt` in `34` | `time_remaining_ratio`, `score_diff_ratio`, `is_team_mode`, `ally_nearest_dist`, `obj_progress_or_timer` (Kranked 15 s countdown), `mode_resource_ratio` (`head_mlt`) |
| **Zone / Hardpoint / KOTH** (`2, 16`) | `0..41, 44..47` active; `42..43` overloaded for hill waypoint | `42..43` cannot distinguish roam waypoint vs active hill; zero signal for hill ownership, contestation, or 60 s rotation countdown | `obj_active`, `obj_rel_x/y/z`, `obj_dist`, `obj_yaw_err`, `obj_owner_state`, `obj_progress_or_timer` (60 s hill timer), `ally_nearest_dist`, `score_diff_ratio` |
| **Flag Carry** (`3, 24, 28, 30`) | `0..41, 44..47` active | No signal for whether self/ally/enemy carries flag, own flag at base vs away, or carrier/base coordinates | `obj_active`, `obj_rel_x/y/z`, `obj_dist`, `obj_yaw_err`, `obj_owner_state`, `carry_or_role_state`, `ally_flag_or_site_at_risk`, `ally_nearest_dist` |
| **Tag Pickup & Deposit** (`19, 14, 29`) | `0..41, 44..47` active | No signal for nearest dropped tag, tag team (confirm vs deny), tag TTL (`8 s`), carried `dog_tags` count (`0..20`), or deposit zone | `obj_active`, `obj_rel_x/y/z`, `obj_dist`, `obj_yaw_err`, `obj_owner_state` (enemy confirm vs ally deny), `obj_progress_or_timer` (8 s tag TTL), `carry_or_role_state` (`dog_tags / 20`) |
| **Domination Multi-Zone** (`25`) | `0..41, 44..47` active | Single `goal_dist`/`goal_yaw_err` cannot represent 3+ zones, capture bar (`0..10 s`), contested freeze, or lockout (`1.5x`) | `obj_active`, `obj_rel_x/y/z`, `obj_dist`, `obj_yaw_err`, `obj_owner_state`, `obj_progress_or_timer` (`capture_t / 10`), `ally_flag_or_site_at_risk` (enemy lockout), `ally_nearest_dist` |
| **Bomb Defuse** (`20`) | `0..41, 44..47` active (`9..10` reduced under `realMov`) | Zero signal for bomb carrier, site A/B location, planted state, 40 s fuse, 2 s plant / 4 s defuse bar, 1-life elimination, or interact output | `lives_remaining_ratio`, `time_remaining_ratio`, `obj_active`, `obj_rel_x/y/z`, `obj_dist`, `obj_yaw_err`, `obj_owner_state`, `obj_progress_or_timer` (40 s fuse / plant-defuse bar), `carry_or_role_state` (bomb carrier), `ally_flag_or_site_at_risk` (bomb planted), `ally_nearest_dist`, action `reserved_9` = `interact` |
| **Loadout / Lives Variants** (`8, 10, 17, 21, 31, 32, 33, 36`) | `0..47` active (`11, 13` constant `0` in `17, 31, 32` when `noReloads`) | No lives counter (`8, 17`), no Gun Game tier (`10`), no 20 s weapon rotation timer (`21`), no weapon box location (`32`) | `lives_remaining_ratio`, `mode_resource_ratio` (weapon tier / reserve ammo), `obj_progress_or_timer` (20 s Sharp Shooter timer), `obj_rel_x/y/z` (Mag Dump weapon box) |
| **Asymmetric / Stealth** (`5, 6, 11, 12, 15, 22`) | `0..16, 29..36, 39..47` active; `11, 13, 37, 38` constant in `5` (`noWeap`) | No role flag (Seeker/Infected/Boss/Stalker/Traitor), no prop switch count (`11`), no Stalker leap cooldown (`15`) | `carry_or_role_state` (asymmetric role), `lives_remaining_ratio`, `mode_resource_ratio` (prop switches / leap charge), `time_remaining_ratio` |
| **Movement Speedrun** (`4, 7`) | `0..10, 14..16, 29..36, 39..40, 42..47` active | `11..13, 17..28, 37..38, 41` constant/unused (friendly, no combat) | `obj_active`, `obj_rel_x/y/z`, `obj_dist`, `obj_yaw_err` (next checkpoint / score zone), `obj_progress_or_timer` (split progress) |
| **PvE Co-op / Event** (`23, 35, 37`) | `0..47` active (`9..10` constant `0` in `35` `noSliding`) | No Zombies points economy (`35`), no finite reserve ammo, no downed ally or Cauldron bank target (`37`) | `lives_remaining_ratio`, `mode_resource_ratio` (points / candy / reserve ammo), `obj_rel_x/y/z` (buy station / Cauldron / boss), `ally_flag_or_site_at_risk` (ally downed), action `reserved_9` = `interact` |

### 3.2 Proposed 16 Mode-Context Features (Indices `48..63`)

All 16 new features are finite `f32` values normalized with fixed constants via `clamp_finite` (matching `engine/kr-bots/src/features.rs`).

| Index | Name | Formula / Semantics | Clamp Range |
| ---: | --- | --- | --- |
| 48 | `time_remaining_ratio` | `round_timer / max(started_timer, 1.0)` (`0.0` for untimed modes) | `[0.0, 1.0]` |
| 49 | `score_diff_ratio` | `(my_or_team_score - best_other_score) / max(score_norm, 1.0)` | `[-1.0, 1.0]` |
| 50 | `lives_remaining_ratio` | `lives / max_lives` (`1.0` when unlimited) | `[0.0, 1.0]` |
| 51 | `is_team_mode` | `1.0` if `mode.teams` else `0.0` | `{0.0, 1.0}` |
| 52 | `obj_active` | `1.0` if an active mode objective/flag/tag/zone/site/checkpoint exists | `{0.0, 1.0}` |
| 53 | `obj_rel_x` | `(obj_x - self_x) / 100.0` | `[-3.0, 3.0]` |
| 54 | `obj_rel_y` | `(obj_y - self_y) / 100.0` | `[-3.0, 3.0]` |
| 55 | `obj_rel_z` | `(obj_z - self_z) / 100.0` | `[-3.0, 3.0]` |
| 56 | `obj_dist` | `hypot(obj_dx, obj_dz) / 100.0` | `[0.0, 3.0]` |
| 57 | `obj_yaw_err` | `wrap_pi(obj_yaw - self_yaw) / pi` | `[-1.0, 1.0]` |
| 58 | `obj_owner_state` | `-1.0` enemy-owned/enemy-carry/enemy-bomb, `0.0` neutral, `+0.5` contested, `+1.0` friendly-owned/self-carry | `[-1.0, 1.0]` |
| 59 | `obj_progress_or_timer` | Dom capture `capture_t / 10.0`, Hardpoint rotation `obj_time / 60.0`, Defuse fuse `bomb_timer / 40.0` or `interact_progress`, Kranked `timer / 15.0`, KC tag `timer / 8.0` | `[0.0, 1.0]` |
| 60 | `carry_or_role_state` | `1.0` carrying flag/bomb/oneflag, `dog_tags / 20.0` in Deposit, `1.0` if asymmetric hunter/boss/stalker/traitor | `[0.0, 1.0]` |
| 61 | `ally_flag_or_site_at_risk` | `1.0` if own flag away (CTF/Blitz), bomb planted (Defuse), enemy lockout (Dom), or ally downed (Zombies/Raid) | `{0.0, 1.0}` |
| 62 | `mode_resource_ratio` | `weapon_tier / 21.0` (Gun), `points / 5000.0` (Zombies), `prop_switches / 3.0` (Prop), `head_mlt / 3.0` (Bighead), or reserve ammo ratio | `[0.0, 1.0]` |
| 63 | `ally_nearest_dist` | `nearest_alive_ally_dist / 100.0` (`3.0` in FFA or when solo) | `[0.0, 3.0]` |

## 4. Backward-Compatible Schema Extension: `KRBOT2` (`krunkbots-mlp-v2`, Approved 2026-12-24)

Approved on 2026-12-24 and coordinated across the Bots Runtime Seat (`engine/kr-bots`), Colab Training Seat (`python/`, `colab/`), Metrics Seat, and Combat Validation Seat.

### 4.1 Invariant: `KRBOT1` Remains Untouched Default

- `KRBOT1` (`"schema": "krunkbots-mlp-v1"`, `48 -> 128 -> 64 -> 14`, `15,438` `f32` params, `61,776`-byte `.krbot`) is **not modified** and remains the default loader path in `engine/kr-bots`, `engine/kr-server/src/simbots.rs`, `python/trainer.py`, and `krunkbots/harness`.
- `engine/kr-bots` will add `KRBOT2` via an explicit `PolicyFormat` / `Krbot2Policy` enum path (without changing `OBS_DIM = 48` or `PolicyNet::from_layers` for v1).

### 4.2 `KRBOT2` Architecture and Exact Parameter Count

- **Core observation**: `core_obs[48]` (exact `KRBOT1` `FEATURE_NAMES`).
- **Mode context**: `mode_obs[16]` (exact `MODE_FEATURE_NAMES`, indices `48..63`).
- **Mode ID embedding**: `mode_embed[38][8]` (`304` `f32` params; `mode_id in 0..=37`; unknown `mode_id >= 38` falls back to row `0` = FFA).
- **Concatenated MLP input**: `48 + 16 + 8 = 72` (fits inside existing `[f32; 256]` zero-allocation stack buffers in `engine/kr-bots`).
- **Dense layers**:
  - `fc1`: `72 -> 128` (`relu`): `72 * 128 + 128 = 9,344` params
  - `fc2`: `128 -> 64` (`relu`): `128 * 64 + 64 = 8,256` params
  - `fc3`: `64 -> 14` (`identity`): `64 * 14 + 14 = 910` params
- **Exact total actor parameter count**: `304 + 9,344 + 8,256 + 910 = 18,814` `f32` params (`+3,376` params / `+21.9%` over `KRBOT1`).
- **Action outputs (`ACT_DIM = 14`, unchanged)**: `0..8` match `KRBOT1` bit-for-bit; `9` (`reserved_9`) decodes `interact` (`sigmoid > 0.5`, for bomb pickup, Zombies buy, Candy door); `10` (`reserved_10`) decodes `weapon_swap` (`sigmoid > 0.5`); `11..13` stay reserved (`0.0`).
- **Bit-exact warm-start from `KRBOT1`**: Copy `KRBOT1` weights into `fc1[:, 0..48]`, `b1`, `fc2`, `b2`, `fc3`, `b3`, and zero-initialize `fc1[:, 48..72]` and `mode_embed`. Because `clamp_finite` guarantees finite inputs, `0.0 * x == 0.0` yields bit-exact `KRBOT1` parity at step 0.

### 4.3 `KRBOT2` Binary `.krbot` Layout (`75,292` Bytes)

| Byte Offset | Length | Type | Contents |
| --- | ---: | --- | --- |
| `[0..8]` | 8 | ASCII | Magic `b"KRBOT2\0\0"` (loader dispatches `KRBOT1\0\0` vs `KRBOT2\0\0`) |
| `[8..36]` | 28 | `7 x u32` LE | `[48, 16, 38, 8, 128, 64, 14]` (`core_obs_dim`, `mode_obs_dim`, `num_modes`, `mode_embed_dim`, `hidden1`, `hidden2`, `act_dim`) |
| `[36..75292]` | 75,256 | `18,814 x f32` LE | `[mode_embed (304), w1 (9216), b1 (128), w2 (8192), b2 (64), w3 (896), b3 (14)]` row-major `[out_dim][in_dim]` |

### 4.4 `KRBOT2` JSON Layout (`krunkbots-mlp-v2`)

```json
{
  "schema": "krunkbots-mlp-v2",
  "fixture_only_not_trained": false,
  "core_obs_dim": 48,
  "mode_obs_dim": 16,
  "num_modes": 38,
  "mode_embed_dim": 8,
  "obs_dim": 72,
  "act_dim": 14,
  "features": ["self_pos_x", "... (48 KRBOT1 names)"],
  "mode_features": ["time_remaining_ratio", "... (16 mode names)"],
  "mode_embed": [[0.0, "... (8 floats)"], "... (38 rows)"],
  "layers": [
    {"in_dim": 72, "out_dim": 128, "activation": "relu", "weight": [], "bias": []},
    {"in_dim": 128, "out_dim": 64, "activation": "relu", "weight": [], "bias": []},
    {"in_dim": 64, "out_dim": 14, "activation": "identity", "weight": [], "bias": []}
  ]
}
```

## 5. Per-Mode Training, Dataset, Reward, and Validation Specification

### 5.1 Dataset Reuse and Google Drive Naming Convention

- All modes reuse `/home/dev/src/krunkbots/python/compile_dataset.py` and the v2 trajectory schema (`/home/dev/src/krunkbots/docs/trajectory_schema.md`).
- Backward-compatible v2 addition: optional top-level `mode_id` (`u16`, default `0`) in `.jsonl.gz` shards, compiled into optional `episode_mode_id` (`uint16 [E]`) alongside the existing 24 `.npz` arrays.
- Stable Drive layout (zero collision with existing root datasets):
  - Existing root paths stay untouched: `MyDrive/krunkbots/datasets/{human_train.npz,human_shards/*.jsonl.gz,train.npz,human_ref_holdout.npz,scripted_proxy_v1.npz}`.
  - Per-mode paths mirror the exact 3-tier filenames: `MyDrive/krunkbots/datasets/modes/<mode_key>/{human_train.npz,human_shards/*.jsonl.gz,train.npz,human_ref_holdout.npz}`, selected in Colab via `KRUNKBOTS_MODE_KEY`.
  - Runs write to `MyDrive/krunkbots/runs/<mode_key>_<run_id>/`.

### 5.2 Per-Mode Reward Specification

Every mode keeps the canonical anti-robotic movement base from `python/trainer.py`:
- **Target jump imperfection band `[PROV]`**: `0.03..0.10` (`--target-imperfection-low 0.03`, `--target-imperfection-high 0.10`).
- **Landing dwell reward `[PROV]`**: `+0.60` for `15..85 ms` dwell, `+0.25` for `< 15 ms` (prevents 0-tick autobhop collapse), `-0.20` for `> 150 ms`.
- **Band hinge penalty `[PROV]`**: `0.40` per step scaled by excess outside `[0.03, 0.10]`.
- **Base kinematics & BC anchor**: `+0.01 * horiz_speed`, `-0.05 * (|dyaw| + |dpitch|)`, KL anchor `kl_coef = 0.05`.
- Parameters marked `[PROV]` remain provisional until real human server telemetry from `kn-v10-bridge` (`127.0.0.1:8085` -> `172.16.5.10:21015`) replaces `reference_provisional.json` with `data/reference_human_v1.json`.

| Mode Family | Mode-Specific Reward Terms and Weights |
| --- | --- |
| **Deathmatch Core** (`ffa, tdm, clas, sdm, krank, bhffa`) | `+0.015 * dmg_dealt`, `+1.50` kill, `+0.60` trade kill within 3 s, `-1.20` death, `+0.03 / s` survival, `+0.35` headshot |
| **Zone / Hardpoint / KOTH** (`point, king`) | `+0.012 * dmg_dealt`, `+1.20` kill, `-1.00` death, `+0.45 / s` on active zone, `+0.008 / u` hill rotation approach, `+0.60` objective kill |
| **Flag Carry** (`ctf, blitz, tdf, car`) | `+0.010 * dmg_dealt`, `+1.00` kill, `-1.00` death, `+2.00` flag pickup, `+0.025 / u` carry progress to base, `+5.00` capture, `+2.20` return or carrier kill, `+0.15 / s` carrier escort |
| **Tag Pickup & Deposit** (`kc, depo, depoffa`) | `+0.010 * dmg_dealt`, `+1.00` kill, `-1.20` death, `+1.40` tag confirm/pickup, `+0.90` tag deny, `+1.25 / tag` deposit, `-0.35 / tag` dropped on death |
| **Domination** (`dom`) | `+0.010 * dmg_dealt`, `+1.10` kill, `-1.00` death, `+0.55 / s` capture progress, `+3.00` zone capture complete, `+0.75` defender/attacker zone kill, `1.5x` lockout break |
| **Bomb Defuse** (`def`) | `+0.015 * dmg_dealt`, `+1.80` kill, `-2.50` death, `+4.00` bomb plant, `+5.00` bomb defuse, `+0.20 / s` post-plant site hold, `+0.80` time-pressure urgency, `+0.80` trade kill within 3 s |
| **Combat Variants** (`lms, gun, oinc, shrp, aon, md, chs, imp`) | `+0.015 * dmg_dealt`, `+1.60` kill, `-1.60` death, `+1.20` weapon tier promotion or ammo refill, `+0.05 / s` survival |
| **Asymmetric / Stealth** (`hide, infect, prop, boss, stalk, trai`) | `+0.12 / s` survival, `+2.50` conversion or role elimination, `-2.00` death, `+0.01` hunt/evade distance shaping |
| **Movement Speedrun** (`bhop, race`) | `+4.00` checkpoint/finish, `+0.03 / u` forward progress, `-1.00` fall or reset |
| **PvE Co-op / Event** (`raid, zom, candy`) | `+1.00` AI kill or candy bank, `+3.50` boss/wave clear, `-2.50` death, `+0.04 / s` survival |

### 5.3 Statistical Validation Bars and Anti-Overfit Gates

A mode is marked **TRAINED** only when evaluated in `krunkbots-harness` (`stats.rs::WilsonInterval`, `MeanInterval`, `PairedTest`) on its held-out map split (3 held-out maps x 6 held-out seeds with `swap_sides = true`, or 6 held-out seeds x 2 sides for 1-map modes) at `1800` ticks (`60 s` at `30 Hz`) and passing every statistical gate:

1. **Wilson score 95% win-rate bar (`WilsonInterval`)**:
   - `win_rate_wilson.ci95_low >= 0.65` vs `greedy_walk_baseline` and `win_rate_wilson.ci95_low >= 0.55` vs `native_autobhop` (combat modes; for Defuse `20`, `ci95_low >= 0.55` on both Attack and Defense sides).
   - Held-out `kd_ratio.mean >= 1.50`.
2. **Paired episode significance and effect size (`PairedTest`, side-swapped matched pairs)**:
   - `score_diff_paired.t_p_two_sided < 0.01`, `score_diff_paired.sign_p_two_sided < 0.01`, and `score_diff_paired.cohens_dz >= 0.50` (same gate on `kill_diff_paired` for combat modes and `objective_diff_paired` once objective sim entities land).
3. **Objective mastery** (objective modes): `>= 60.0%` held-out objective score share (hill time, captures, confirms, deposits, or plant/defuse round win rate) against scripted baseline.
4. **Anti-overfit gate**: held-out minus train `WinRate` delta `>= -8.0 pp`, `LandAcc` delta `>= -8.0 pp`, `TopSpd` delta `>= -12.0%` (matching `harness/src/main.rs` overfit flags).
5. **Human authenticity (`[PROV]` until `reference_human_v1.json`)**: `imperfection_rate` 95% CI inside `[0.03, 0.10]` (no `0.1%` autobhop collapse), `human_likeness_prov.mean >= 0.75` against `reference_human_v1.json` once captured, and `JumpW1 <= 25 ms`.
6. **CPU runtime budget and parity**: matches verified release CPU headroom (`4.920 us`/bot-tick scalar = `0.0148%` of 30 Hz tick; `0.533 us`/bot-tick on 16 bots via 8-wide AVX2 batching = `0.0256%` of 30 Hz tick, `1,874,670` bot-ticks/s, `1,041.5` episodes/s) with zero heap allocations and Python-to-Rust max abs error `<= 5.6e-8`.
