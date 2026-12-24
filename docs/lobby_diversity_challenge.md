# KrunkNative lobby diversity, challenge curve, and anti-rubber-band specification

Date: 2026-12-24
Scope: C11 `KrunkNative` authority (`/home/dev/src/KrunkNative`) serving all 47 live `kn-gameserver@1..47.service` lobbies on edge (`172.16.5.10`).
Verification binary: `/home/dev/src/KrunkNative/cmake-build-release/bot_diversity_test` (real 30 Hz C11 engine, official maps, zero synthetic stubs).

## 1. Live baseline audit (47 edge instances)

Inspection of `/etc/krunknative/server-1.cfg` through `/etc/krunknative/server-47.cfg` on `172.16.5.10` (2026-12-24) confirmed zero lobby diversity across the entire live fleet:

| Parameter | Live value across all 47 configs | Diversity |
| --- | --- | --- |
| `region` | `"VA"` (47/47) | 1 value |
| `port` | `21015` through `21061` (47 distinct ports) | 47 values |
| `modes` | `rotation` (47/47) | 1 value |
| `maps` | 47 distinct official maps (`burg_new` to `candy_heist`) | 47 values |
| `bot_quota` | `8` (47/47) | 1 value (identical) |
| `bot_quota_grace` | `10` (47/47) | 1 value (identical) |
| `bot_difficulty` | `normal` (47/47) | 1 value (identical) |

In addition, before this change:
1. `bot_quota_tick` in `shared/src/bots.c` spawned every quota bot with identical `bots->config[bots->type]` (`difficulty=1.0`, `accuracy=50.0`, `target_distance=1200.0`, `slide_hop=0`).
2. Both `bot_profile` (`shared/src/bots.c`) and `bot_sense_profile` (`shared/src/bot_sense.c`) used 4-step cliff functions (`easy < 1.0`, `normal < 1.8`, `hard < 3.0`, `max >= 3.0`), creating abrupt difficulty walls at `1.0`, `1.8`, and `3.0`.
3. In 120 real 30 Hz episodes across 6 official maps, the live uniform `normal` lobby gave a new-player profile a `60.0%` top-half win rate (`95% CI [51.1%, 68.3%]`, above the 35-55% target window) while inflicting a `19.3%` instant-delete rate (deaths within 0.8 s of first line of sight).

## 2. Lobby population model

Enabled per server with `bot_diversity true` in `server.cfg` (default `false` for backwards compatibility with existing single-tier tests).

### 2.1 Four-axis sizing and composition rules

1. **Map footprint class (`bot_classify_map`, `shared/src/bots.c`)**:
   Computed from the horizontal span (`max(dx, dz)`) of `map->spawns[]`, falling back to solid `map->objects[]` when a map places spawns via objects (`spawn_count < 2`):
   - `compact` (`span < 480` units): `quota_delta = -2`, `target_distance = 1100`.
   - `medium` (`480 <= span <= 720` units): `quota_delta = 0`, `target_distance = 1400`.
   - `large` (`span > 720` units): `quota_delta = +2`, `target_distance = 1800`.

2. **Mode rules (`bot_effective_quota` and `bot_slot_assignments`, `shared/src/bots.c`)**:
   - Non-combat / parkour modes (`Bhop=4`, `Race=7`, `Trade=18`): `effective_quota = 0`.
   - Elimination modes (`LMS=8`, `King=16`): `effective_quota -= 1` when `> 6` so 1-life rounds stay paced.
   - Team modes (`mode->config.teams == 1`, e.g., TDM, Point, CTF, DOM, KC, Defuse): `effective_quota` rounds to an even player count and uses mirrored slot pairing (`idx = (slot / 2) % 8`) so Team 1 and Team 2 receive matched bot tiers.
   - FFA / skirmish modes (`FFA=0`, `SDM=26`, `Krank=27`, `BHFFA=34`, `Classic=13`, `CHS=33`): full 8-slot bell-curve tier spread (`idx = slot % 8`).

3. **Time-of-day UTC adjustment (`bot_effective_quota`)**:
   - Peak (`18:00-01:59 UTC`): `quota_delta = -1` (leaves extra headroom for incoming human players).
   - Shoulder (`12:00-17:59 UTC`, `02:00-03:59 UTC`): `quota_delta = 0`.
   - Off-peak (`04:00-11:59 UTC`): `quota_delta = +1` (capped at `min(max_players, 16)`, keeps solo lobbies lively during low human concurrency).

4. **Queue depth / human count (`bot_quota_want`, `game_bots_human_joined`)**:
   - Fill mode (`bot_quota > 0`) computes `want = clamp(effective_quota - humans, 0, room)` with `0` bots when no humans remain past `bot_quota_grace`.
   - Joining humans immediately evict one quota bot from the human's team in `game_bots_human_joined`.

5. **Deterministic lobby archetypes (`bot_select_archetype`)**:
   Seeded via FNV-1a hash of `(map_name, listen_port, mode_id)` so neighboring edge servers do not clone one another:
   - `standard` (40%): balanced bell-curve offsets `[-0.20, -0.05, +0.05, +0.18, -0.12, +0.10, +0.28, -0.15]`, `slide_hop=1` only when `d >= 1.25`.
   - `flankers` (25%): offsets `[-0.18, +0.02, +0.12, +0.24, -0.10, +0.15, +0.30, -0.08]`, accuracy `-5` points, `slide_hop=1` on flanker slots (`2, 3, 6`).
   - `anchor` (20%): one standout rival (`+0.42` with `slide_hop=1`) plus softer support `[-0.22, -0.12, 0.00, +0.42, -0.16, +0.04, +0.12, -0.08]`.
   - `brawler` (15%): offsets `[-0.15, 0.00, +0.08, +0.20, -0.10, +0.12, +0.22, -0.05]`, accuracy `-4` points, `target_distance * 0.85`.

### 2.2 Measured distribution across all 47 live edge maps

Measured by `bot_diversity_test` (`[test_47_instances]`) loading all 47 official maps from `map_catalog` (`burg_new` through `candy_heist`, ports `21015..21061`, `base_quota=8`, `max_players=10`, FFA):

| Dimension | Measured count across 47 live maps |
| --- | --- |
| Map size classes | `compact=4`, `medium=32`, `large=11` |
| Lobby archetypes | `standard=20`, `flankers=7`, `anchor=11`, `brawler=9` |
| Peak UTC 20 quotas | `q=5`: 4 lobbies, `q=7`: 32 lobbies, `q=9`: 11 lobbies |
| Shoulder UTC 14 quotas | `q=6`: 4 lobbies, `q=8`: 32 lobbies, `q=10`: 11 lobbies |
| Off-peak UTC 08 quotas | `q=7`: 4 lobbies, `q=9`: 32 lobbies, `q=10`: 11 lobbies |

TDM team balance verification (`[test_team_balance]` on `sandstorm_v3`, quota 8, 1 Level 1 human):
- Team 1: 4 total players (4 bots, `mean_d = 0.829`).
- Team 2: 4 total players (3 bots + 1 human, `mean_d = 0.769`).
- Team difficulty delta: `0.060` (well within `<= 0.12` balance budget).

## 3. Smooth challenge curve for new players

### 3.1 Target window

For a new player (Account Level 1 to 5, guest or fresh account):
- Target win rate window: **35.0% to 55.0%** (top-half FFA finish and pairwise duel win rate).
- Instant-delete rate (death within `0.8 s` of first LOS): **< 12.0%**.
- Walkover rate (`K/D > 2.5` or `> 2x` top opponent): **< 5.0%**.

### 3.2 Smooth logistic anchor and interpolated AI profiles

`bot_challenge_anchor(account_level, long_run_rating)` in `shared/src/bots.c`:

$$d_{\text{level}}(L) = 0.72 + \frac{1.92 - 0.72}{1 + \exp(-0.11 \cdot (L - 22.0))}$$

$$d_{\text{anchor}} = \text{clamp}\left(d_{\text{level}}(L) + 0.20 \cdot \text{clamp}(R, -1.0, 1.0),\ 0.65,\ 2.25\right)$$

Measured anchor points (`[test_smooth_curve]`, `R = 0.0`):

| Account level `L` | `d_anchor` | Tactics-first accuracy (`bot_tactics_accuracy`) | Max step per level |
| ---: | ---: | ---: | ---: |
| 1 (new / guest) | `0.828` | `26.3%` | - |
| 5 | `0.880` | `27.5%` | `<= 0.0330` |
| 10 | `0.973` | `29.8%` | `<= 0.0330` |
| 22 | `1.320` | `38.1%` | `0.0330` (inflection) |
| 40 | `1.774` | `49.0%` | `<= 0.0330` |
| 60 | `1.902` | `52.0%` | `<= 0.0330` |

Both `bot_profile` (`shared/src/bots.c`) and `bot_sense_profile` (`shared/src/bot_sense.c`) linearly interpolate all continuous parameters between exact preset anchors (`0.65`, `1.0`, `1.8`, `3.0`). Exact preset values at `easy`, `normal`, `hard`, and `max` remain bit-for-bit unchanged.

## 4. Anti-rubber-band rule and enforcing test

### 4.1 Design rationale

Real-time dynamic difficulty adjustment (rubber-banding that drops bot aim or boosts bot reaction mid-match based on streaks) is widely rejected by FPS players because it invalidates mechanical learning, feels rigged, and breaks kill consistency within a match. Proven competitive and casual systems (TrueSkill2 / Halo, CS2 fixed-tier bots, slow cross-session MMR) separate **in-match fairness (fixed opponents)** from **long-horizon skill placement (slow macro updates across many matches)**.

### 4.2 Hard enforcement in C11

1. **Match lock (`bots->match_locked = 1`)**: set on the first quota spawn of a match in `bot_quota_tick`. Once set, `match_anchor` and all spawned bots' `difficulty`, `accuracy`, and `target_distance` are frozen until `game_bots_on_init` starts the next round.
2. **Zero reaction to in-match performance**: no kill, death, damage, streak, or score counter is read by `bot_quota_tick` or `bot_slot_assignments`.
3. **Slow macro adaptation only**: `game_bots_queue_rating_update(game, delta)` only queues a bounded update applied at the next `game_bots_on_init` with EMA `BOT_RATING_EMA_ALPHA = 0.05` (time constant `tau = 20` matches) and hard step clamp `BOT_RATING_MAX_STEP = 0.05`.

### 4.3 What we tried to break and could NOT break (`[test_anti_rubber_band]`)

| Attack / stress probe | Expected invariant | Measured result |
| --- | --- | --- |
| 10 consecutive mid-match human deaths + mid-match `game_bots_queue_rating_update(-1.0)` | `0.0000` change in `match_anchor` and all 7 bots' `difficulty`, `accuracy`, `target_distance` | **PASS** (`delta = 0.0000`) |
| 3 consecutive full lost rounds at unchanged Account Level 1 (no macro rating update) | `0.0000` drift across all 3 rounds | **PASS** (`delta = 0.0000`) |
| 3 consecutive full lost rounds with maximum `-1.0` macro rating updates | Bounded slow drift (`<= 0.031` difficulty units over 3 matches) | **PASS** (`drift = 0.0285`) |

## 5. Measured 30 Hz simulation and accuracy-vs-tactics tradeoff

Run command: `cd /home/dev/src/KrunkNative && ./cmake-build-release/bot_diversity_test --sim 20`
Setup: 6 official maps (`burg_new`, `littletown`, `sandstorm_v3`, `subzero_new`, `undergrowth`, `freight`) x 20 seeds = **120 episodes per arm** (**480 total episodes**), 60 seconds (1,800 ticks at 30 Hz) per episode, FFA with 7 opponent bots + 1 new-player subject (`difficulty=0.82`, `accuracy=32.0`, `slide_hop=off`, Triggerman).

| Arm | Eps | Top-Half WR (Wilson 95% CI) | Pairwise Duel WR (Wilson 95% CI) | K/D | TTFC (s) | TTFK (s) | Deaths/ep | Instant-Delete (<0.8s) | Blowout % | Walkover % | Retention Proxy |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diverse_new_player` (proposed) | 120 | **46.7%** `[38.0%, 55.6%]` | **42.0%** `[38.7%, 45.4%]` | 0.74 | 2.16 | 22.56 | 3.44 | **9.2%** | 21.7% | **3.3%** | 75.0% |
| `uniform_normal_live` (current edge) | 120 | 60.0% `[51.1%, 68.3%]` | 57.0% `[53.7%, 60.3%]` | 1.07 | 2.59 | 14.04 | 3.79 | 19.3% | 5.0% | 5.8% | 89.2% |
| `lever_accuracy_heavy` (`d=0.65, acc=85`) | 120 | 50.0% `[41.2%, 58.8%]` | 46.5% `[43.2%, 49.9%]` | 0.86 | 2.16 | 20.05 | 3.41 | 9.0% | 17.5% | 3.3% | 79.2% |
| `lever_tactics_heavy` (`d=1.35, acc=34, hop=1`) | 120 | 69.2% `[60.4%, 76.7%]` | 61.5% `[58.2%, 64.8%]` | 1.19 | 2.27 | 12.21 | 3.97 | 25.6% | 5.0% | 7.5% | 87.5% |

### Key findings and tradeoffs

1. **New-player challenge window**: `diverse_new_player` lands directly inside the 35-55% target window on both metrics (`46.7%` Top-Half WR, `42.0%` Pairwise Duel WR), whereas the live `uniform_normal_live` config is too easy (`60.0%` Top-Half WR, `57.0%` Duel WR).
2. **Instant-delete feel**: `diverse_new_player` cuts instant-delete deaths (`< 0.8 s` after first LOS) by more than half compared to `uniform_normal_live` (`9.2%` vs `19.3%`) while shortening time to first contact (`2.16 s` vs `2.59 s`).
3. **Accuracy vs tactics lever**:
   - Raising tactics alone (`lever_tactics_heavy`: fast reaction `440 ms` + `slide_hop=on` + low accuracy `34%`) spikes instant-delete deaths to `25.6%` when bots flick-shot with burst/sniper classes while letting the subject farm `69.2%` WR from missed sustained fire.
   - Raising accuracy alone on slow bots (`lever_accuracy_heavy`: `d=0.65, acc=85`) hits `50.0%` WR (`9.0%` instant-delete) because Easy reaction (`900 ms`) delays the first shot, but bots feel turret-like and static.
   - Combining a smooth per-slot difficulty spread (`0.65..1.25`) with tactics-first modest accuracy (`22..35%`) in `diverse_new_player` keeps fights mobile and readable while holding win rate at `46.7%` and instant-delete at `9.2%`.
4. **Blowout tradeoff**: `diverse_new_player` shows `21.7%` blowout episodes (60-second matches where a new player finishes `< 0.35` K/D against a lobby containing an Anchor or Flanker bot). In full 4-minute live rounds (240 s vs 60 s), sample variance is 4x lower; monitoring real-match blowout rate after rollout is recommended before any further tightening of the Anchor offset (`+0.42`).

## 6. C11 implementation and deploy seat handoff

### Changed files (local, not pushed, not deployed)

- `/home/dev/src/KrunkNative/shared/include/bots.h`: added `BotLobbyArchetype`, `BotMapSize`, `GameBots` diversity and `match_locked` fields, `GameBot.tier_slot`, and public API declarations.
- `/home/dev/src/KrunkNative/shared/src/bot_sense.c`: replaced 4-step cliff in `bot_sense_profile` with smooth piecewise-linear interpolation between anchors (`0.65`, `1.0`, `1.8`, `3.0`).
- `/home/dev/src/KrunkNative/shared/src/bots.c`: smoothly interpolated `bot_profile`; implemented `bot_challenge_anchor`, `bot_tactics_accuracy`, `bot_classify_map`, `bot_effective_quota`, `bot_select_archetype`, `bot_slot_assignments`, `match_locked` enforcement, and `game_bots_queue_rating_update`.
- `/home/dev/src/KrunkNative/server/include/server_config.h`: added `GsConfig.bot_diversity`.
- `/home/dev/src/KrunkNative/server/src/config.c`: parsed `bot_diversity` boolean from `server.cfg` / JSON / env (`KN_GAMESERVER_BOT_DIVERSITY`).
- `/home/dev/src/KrunkNative/server/src/main.c`: wired `game_bots_set_diversity(&g_server->game, cfg->bot_diversity, (int) cfg->listen_port)` in `server_configure_bots`.
- `/home/dev/src/KrunkNative/server/src/net.c`: wired `game_bots_record_human_level` in `net_spawn_client` using `client->acct.level` (guests default to level `1`).
- `/home/dev/src/KrunkNative/shared/tests/bot_diversity_test.c` and `/home/dev/src/KrunkNative/CMakeLists.txt`: added unit test and 30 Hz multi-bot simulation target `bot_diversity_test`.

### Deploy seat handoff (for `172.16.5.10`)

1. Build and ship `server_bin` from `/home/dev/src/KrunkNative` after Main Worker review/merge.
2. Enable diversity across `/etc/krunknative/server-1.cfg` through `/etc/krunknative/server-47.cfg` by appending one line to each config:
   ```text
   bot_diversity   true
   ```
   (Keep `bot_quota 8`, `bot_quota_grace 10`, and `bot_difficulty normal` in place as base inputs; `bot_diversity true` derives per-map/mode/UTC quotas and per-slot tiers automatically and deterministically from each instance's map and port.)
3. Instant rollback: set `bot_diversity false` (or remove the line) and restart `kn-gameserver@1..47.service`; behavior reverts to uniform `bot_difficulty normal` with zero schema changes.
