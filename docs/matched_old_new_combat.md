# Matched old-vs-new combat comparison

Date: 2026-12-24
Target host: `edge` (`172.16.5.10`), SSH ControlPath `/home/dev/.ssh/cm/root@172.16.5.10`
Deliverable path: `/home/dev/src/krunkbots/docs/matched_old_new_combat.md`

## Verdict

1. On matched maps, modes, and configs (`bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal`, `n=3` interleaved 60 s sessions per arm), the NEW binary (`trixie-c11-aim-div-squad-20261224`) did **not** reduce bot lethality compared to the OLD baseline (`trixie-c11-bots-20261224T074800Z`).
   - Burg KC hit rate per shot: OLD `39.35% +/- 11.96%` vs NEW `39.67% +/- 13.26%` (delta `+0.32 pp`, Welch `t = +0.03`).
   - Subzero FFA hit rate per shot: OLD `41.77% +/- 8.52%` vs NEW `41.93% +/- 9.85%` (delta `+0.17 pp`, Welch `t = +0.02`).
   - Bot-on-bot kills trended slightly higher on NEW on both maps (`+3.33` on Burg KC, `+3.67` on Subzero FFA), and total damage on Subzero FFA was `+303.3` higher on NEW (`t = +2.15`, outside `max(sd_OLD, sd_NEW)` of `176.4`, below the two-sided `t_0.05 = 2.78` threshold for `df = 4`).
   - Wallbangs and team kills were `0` in all 12 sessions on both arms.
2. Live `server-1..47.cfg` do not set `bot_diversity`, and `server/src/config.c:70-85` leaves `cfg->bot_diversity` at `0`. The NEW server startup log confirmed `diversity off`.
3. The 11 to 12 point gap between live Burg KC (`45.2%` to `45.5%` per shot) and local `bot_test` (`34.3%`) is primarily a **metric mismatch** (per-shot vs per-ray):
   - `shared/tests/bot_test.c:552` computes `151 / 440 = 34.3%` using `g_type_count[NET_PACKET_SHOT]`, which counts every emitted ray including all 5 shotgun pellets (`shared/src/weapons/shotgun.c:19`, `shared/src/player.c:4103`).
   - Live Burg KC per-ray (`live_verify_21015_burg_kc.json`) is `122 / 417 = 29.3%` per ray (`45.5%` per shot at `rays_per_shot = 1.56`).
   - Matched Burg KC per-ray (`n=3` per arm) is `35.56% +/- 14.64%` (OLD) and `37.05% +/- 9.21%` (NEW). Local `bot_test` (`34.3%` per ray) sits inside that range.

## Binaries compared

| Arm | Release path on `edge` | `bin/server_bin` size (bytes) | SHA256 | Build stamp |
| --- | --- | ---: | --- | --- |
| OLD | `/opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z` | `3955960` | `bf5f6bb97fdc7e796939f547db87845fab58e499d3b1d9257978bf7c81d22c30` | `8837b131ac2f`, `2026-12-24T07:43:08Z` |
| NEW | `/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224` | `3996624` | `e73a878c7b9c0e9d0beadc5aa3861a6737c14555ed62de013fe637b92e5e1dc2` | `fe1b71ea63ee`, `2026-12-24T07:56:09Z` |

`trixie-b66c56e4350d` was excluded as instructed (contains the wallhack bug).

Symbol diff between OLD and NEW binaries (`nm -n`) confirmed the added aim, diversity, and squad symbols in NEW: `bot_sense_apply_overrides`, `bot_sense_clamp_profile`, `bot_sense_seed_rng`, `bot_sense_threat_aim_part`, `bot_select_archetype`, `bot_slot_assignments`, `bot_squad_tick`, `bot_squad_select_target`, `bot_squad_should_suppress`, `bot_squad_goal`, `bot_tactics_accuracy`.

## Method and isolation

- None of the 47 live `kn-gameserver@1..47.service` units were restarted, modified, or probed.
- Existing listeners on `172.16.5.10:21115` (PID `588495`) and `172.16.5.10:21116` (PID `588496`) were left untouched.
- Isolated test instances bound to loopback `127.0.0.1` on ports `21215` (OLD), `21216` (NEW), and `21218` (NEW retry for `subzero_ffa` rep 3 after a transient `Address already in use` on `21216`).
- Config directory staged at `/var/tmp/krunk-matched-ab` on `edge` (deleted after the run) with `online_mode 0`, no `finder_url`, no `coordinator_url`, no `join_secret`, `max_players 8`, `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal`, matching `/etc/krunknative/server-1..47.cfg` lines 13 and 20-22.
- No writes were made to `/var/log/krunk-human-trace-v10/`.
- **Seed reproducibility limit**: `server/src/main.c:710,853` seeds `pcg32_srandom` with `time(NULL)`, `cfg->listen_port`, and stack address `&args`. No cfg option pins the server RNG seed. Interleaving (`OLD#1, NEW#1, OLD#2, NEW#2, OLD#3, NEW#3`) with 3 sessions per arm controls for temporal drift and quantifies run-to-run variance.
- Local measurement scripts: `/var/tmp/krunk-data/matched_measure.py` (streamed over SSH stdin), `/var/tmp/krunk-data/run_matched_ab.py`, `/var/tmp/krunk-data/run_subzero_new3.py`, and `/var/tmp/krunk-data/summarize_ab.py`.
- Raw per-session JSONs: `/var/tmp/krunk-data/matched_ab/{burg_kc,subzero_ffa}_{OLD,NEW}_{1,2,3}.json`.
- Cleanup verified after the run: `NO_STRAY_TEST_PROCS`, `PORTS_CLEAN`, `/var/tmp/krunk-matched-ab` removed, and `47` `kn-gameserver@*` units active.

### Exact commands

```sh
python3 /var/tmp/krunk-data/run_matched_ab.py > /var/tmp/krunk-data/matched_ab.log 2>&1
python3 /var/tmp/krunk-data/run_subzero_new3.py
python3 /var/tmp/krunk-data/summarize_ab.py
```

Startup log confirmation for NEW (`burg_kc_NEW_1.log`):

```text
Bots: fill to 8 players while a human plays (none in an empty lobby after 10 s), difficulty 1 (normal), diversity off
Build fe1b71ea63ee, built 2026-12-24T07:56:09Z, protocol 1.4, local changes
Loaded map Burg (0), mode Kill Confirmed (19)
```

## Burg / Kill Confirmed results (`burg_new`, `modes kc`)

### Per-session rows

| Arm | Rep | Dur (s) | Bots | Bot-bot kills | Probe hits | Probe dmg | Shots (`first!=0`) | Rays | Rays/shot | Hit events | Hit/shot (%) | Hit/ray (%) | Damage | HS | WB | TK | Stuck bots | Stuck dur (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLD | 1 | 60.08 | 7 | 18 | 0 | 0.0 | 345 | 445 | 1.29 | 127 | 36.81 | 28.54 | 2284.0 | 9 | 0 | 0 | 0 | 0.00 |
| NEW | 1 | 60.10 | 7 | 20 | 4 | 100.0 | 219 | 219 | 1.00 | 82 | 37.44 | 37.44 | 2200.0 | 7 | 0 | 0 | 1 | 10.10 |
| OLD | 2 | 60.04 | 7 | 16 | 0 | 0.0 | 147 | 147 | 1.00 | 77 | 52.38 | 52.38 | 1850.0 | 4 | 0 | 0 | 0 | 0.00 |
| NEW | 2 | 60.07 | 7 | 14 | 1 | 19.0 | 141 | 165 | 1.17 | 76 | 53.90 | 46.06 | 1902.0 | 5 | 0 | 0 | 0 | 0.00 |
| OLD | 3 | 60.07 | 7 | 9 | 0 | 0.0 | 298 | 334 | 1.12 | 86 | 28.86 | 25.75 | 1733.0 | 4 | 0 | 0 | 2 | 10.13 |
| NEW | 3 | 60.00 | 7 | 19 | 0 | 0.0 | 376 | 376 | 1.00 | 104 | 27.66 | 27.66 | 2071.0 | 6 | 0 | 0 | 1 | 5.13 |

### Per-arm summary (`mean +/- sample sd [min..max]`)

| Metric | OLD (`n=3`) | NEW (`n=3`) | Delta (NEW - OLD) | Welch `t` | Outside `max(sd)` & `|t|>=2` |
| --- | --- | --- | ---: | ---: | --- |
| Wall clock (s) | `60.06 +/- 0.02 [60.04..60.08]` | `60.06 +/- 0.05 [60.00..60.10]` | `-0.01` | `-0.21` | No |
| Bot count | `7.00 +/- 0.00 [7..7]` | `7.00 +/- 0.00 [7..7]` | `0.00` | `0.00` | No |
| Bot-on-bot kills | `14.33 +/- 4.73 [9..18]` | `17.67 +/- 3.21 [14..20]` | `+3.33` | `+1.01` | No |
| Probe hits | `0.00 +/- 0.00 [0..0]` | `1.67 +/- 2.08 [0..4]` | `+1.67` | `+1.39` | No |
| Probe damage | `0.00 +/- 0.00 [0..0]` | `39.67 +/- 53.11 [0..100]` | `+39.67` | `+1.29` | No |
| Shots (`first!=0`) | `263.33 +/- 103.45 [147..345]` | `245.33 +/- 119.69 [141..376]` | `-18.00` | `-0.20` | No |
| Rays (all `SHOT`) | `308.67 +/- 150.61 [147..445]` | `253.33 +/- 109.61 [165..376]` | `-55.33` | `-0.51` | No |
| Rays per shot | `1.14 +/- 0.15 [1.00..1.29]` | `1.06 +/- 0.10 [1.00..1.17]` | `-0.08` | `-0.79` | No |
| Hit events | `96.67 +/- 26.65 [77..127]` | `87.33 +/- 14.74 [76..104]` | `-9.33` | `-0.53` | No |
| Hit rate / shot (%) | `39.35 +/- 11.96 [28.86..52.38]` | `39.67 +/- 13.26 [27.66..53.90]` | `+0.32` | `+0.03` | No |
| Hit rate / ray (%) | `35.56 +/- 14.64 [25.75..52.38]` | `37.05 +/- 9.21 [27.66..46.06]` | `+1.50` | `+0.15` | No |
| Damage total | `1955.67 +/- 290.30 [1733..2284]` | `2057.67 +/- 149.45 [1902..2200]` | `+102.00` | `+0.54` | No |
| Headshots | `5.67 +/- 2.89 [4..9]` | `6.00 +/- 1.00 [5..7]` | `+0.33` | `+0.19` | No |
| Wallbangs | `0.00 +/- 0.00` | `0.00 +/- 0.00` | `0.00` | `0.00` | No |
| Team kills | `0.00 +/- 0.00` | `0.00 +/- 0.00` | `0.00` | `0.00` | No |
| Stuck bots (unique) | `0.67 +/- 1.15 [0..2]` | `0.67 +/- 0.58 [0..1]` | `0.00` | `0.00` | No |
| Stuck duration (s) | `3.38 +/- 5.85 [0.00..10.13]` | `5.08 +/- 5.05 [0.00..10.10]` | `+1.70` | `+0.38` | No |

Pooled totals across the 3 Burg KC sessions:
- OLD: `43` bot-on-bot kills, `790` shots, `926` rays (`r/s = 1.172`), `290` hits, `36.71%` per shot, `31.32%` per ray, `5867.0` damage.
- NEW: `53` bot-on-bot kills, `736` shots, `760` rays (`r/s = 1.033`), `262` hits, `35.60%` per shot, `34.47%` per ray, `6173.0` damage.

## Subzero / FFA results (`subzero_new`, `modes ffa`)

### Per-session rows

| Arm | Rep | Dur (s) | Bots | Bot-bot kills | Probe hits | Probe dmg | Shots (`first!=0`) | Rays | Rays/shot | Hit events | Hit/shot (%) | Hit/ray (%) | Damage | HS | WB | TK | Stuck bots | Stuck dur (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLD | 1 | 60.00 | 7 | 25 | 0 | 0.0 | 268 | 268 | 1.00 | 106 | 39.55 | 39.55 | 2383.0 | 9 | 0 | 0 | 0 | 0.00 |
| NEW | 1 | 60.09 | 7 | 22 | 3 | 170.0 | 228 | 228 | 1.00 | 87 | 38.16 | 38.16 | 2384.0 | 6 | 0 | 0 | 0 | 0.00 |
| OLD | 2 | 60.08 | 7 | 19 | 12 | 160.0 | 297 | 689 | 2.32 | 152 | 51.18 | 22.06 | 2363.0 | 3 | 0 | 0 | 0 | 0.00 |
| NEW | 2 | 60.07 | 7 | 22 | 11 | 200.0 | 418 | 586 | 1.40 | 222 | 53.11 | 37.88 | 2705.0 | 7 | 0 | 0 | 0 | 0.00 |
| OLD | 3 | 60.01 | 7 | 15 | 0 | 0.0 | 350 | 511 | 1.46 | 121 | 34.57 | 23.68 | 2068.0 | 4 | 0 | 0 | 3 | 15.10 |
| NEW | 3 | 60.04 | 7 | 26 | 0 | 0.0 | 333 | 357 | 1.07 | 115 | 34.53 | 32.21 | 2635.0 | 10 | 0 | 0 | 0 | 0.00 |

### Per-arm summary (`mean +/- sample sd [min..max]`)

| Metric | OLD (`n=3`) | NEW (`n=3`) | Delta (NEW - OLD) | Welch `t` | Outside `max(sd)` & `|t|>=2` |
| --- | --- | --- | ---: | ---: | --- |
| Wall clock (s) | `60.03 +/- 0.04 [60.00..60.08]` | `60.07 +/- 0.03 [60.04..60.09]` | `+0.04` | `+1.26` | No |
| Bot count | `7.00 +/- 0.00 [7..7]` | `7.00 +/- 0.00 [7..7]` | `0.00` | `0.00` | No |
| Bot-on-bot kills | `19.67 +/- 5.03 [15..25]` | `23.33 +/- 2.31 [22..26]` | `+3.67` | `+1.15` | No |
| Probe hits | `4.00 +/- 6.93 [0..12]` | `4.67 +/- 5.69 [0..11]` | `+0.67` | `+0.13` | No |
| Probe damage | `53.33 +/- 92.38 [0..160]` | `123.33 +/- 107.86 [0..200]` | `+70.00` | `+0.85` | No |
| Shots (`first!=0`) | `305.00 +/- 41.58 [268..350]` | `326.33 +/- 95.18 [228..418]` | `+21.33` | `+0.36` | No |
| Rays (all `SHOT`) | `489.33 +/- 211.33 [268..689]` | `390.33 +/- 181.31 [228..586]` | `-99.00` | `-0.62` | No |
| Rays per shot | `1.59 +/- 0.67 [1.00..2.32]` | `1.16 +/- 0.21 [1.00..1.40]` | `-0.44` | `-1.07` | No |
| Hit events | `126.33 +/- 23.46 [106..152]` | `141.33 +/- 71.25 [87..222]` | `+15.00` | `+0.35` | No |
| Hit rate / shot (%) | `41.77 +/- 8.52 [34.57..51.18]` | `41.93 +/- 9.85 [34.53..53.11]` | `+0.17` | `+0.02` | No |
| Hit rate / ray (%) | `28.43 +/- 9.66 [22.06..39.55]` | `36.08 +/- 3.36 [32.21..38.16]` | `+7.65` | `+1.30` | No |
| Damage total | `2271.33 +/- 176.38 [2068..2383]` | `2574.67 +/- 168.79 [2384..2705]` | `+303.33` | `+2.15` | Yes (below `t_0.05 = 2.78`) |
| Headshots | `5.33 +/- 3.21 [3..9]` | `7.67 +/- 2.08 [6..10]` | `+2.33` | `+1.06` | No |
| Wallbangs | `0.00 +/- 0.00` | `0.00 +/- 0.00` | `0.00` | `0.00` | No |
| Team kills | `0.00 +/- 0.00` | `0.00 +/- 0.00` | `0.00` | `0.00` | No |
| Stuck bots (unique) | `1.00 +/- 1.73 [0..3]` | `0.00 +/- 0.00 [0..0]` | `-1.00` | `-1.00` | No |
| Stuck duration (s) | `5.03 +/- 8.72 [0.00..15.10]` | `0.00 +/- 0.00 [0.00..0.00]` | `-5.03` | `-1.00` | No |

Pooled totals across the 3 Subzero FFA sessions:
- OLD: `59` bot-on-bot kills, `915` shots, `1468` rays (`r/s = 1.604`), `379` hits, `41.42%` per shot, `25.82%` per ray, `6814.0` damage.
- NEW: `70` bot-on-bot kills, `979` shots, `1171` rays (`r/s = 1.196`), `424` hits, `43.31%` per shot, `36.21%` per ray, `7724.0` damage.

## Why live (`45.2%` to `45.5%`) differs from local `bot_test` (`34.3%`)

| Factor | Local `bot_test` (`test_fight`) | Live / matched `server_bin` | Effect on hit rate |
| --- | --- | --- | --- |
| Metric denominator | `g_type_count[NET_PACKET_SHOT]` (`shared/tests/bot_test.c:552`), counts every ray | `bot_shots_first` (`first != 0`, `shared/src/player.c:4085`) and `bot_shot_rays` (all `NET_PACKET_SHOT`, line `4103`) | **Primary cause.** `34.3%` (`151/440`) is per-ray, matching live per-ray (`29.3%`) and matched Burg KC per-ray (`35.6%`-`37.1%`) rather than live per-shot (`45.5%`). |
| Metric numerator | `g_type_count[NET_PACKET_HIT]` (`shared/src/player.c:3741`) | `NET_PACKET_HEALTH` decrease events (`shared/src/player.c:3763`) | 1:1 equivalent in `player_change_health` (both emitted on every damaging hit with `damage > 0` and `victim->active`). |
| Multi-ray weapons (`rays_per_shot`) | Unknown from `test_bot_test.out` because `bot_test.c` does not separate `first != 0` | `shotgun.c:19` fires `5` rays; `kn_money_spread.c:36` fires `8` rays; other guns fire `1`. Live verifier had `r/s = 1.56` (`417/268`); matched sessions swung `1.00` to `2.32` | Random shotgun rolls swing hit/shot vs hit/ray widely (`subzero_ffa OLD#2`: `51.18%` per shot vs `22.06%` per ray at `r/s = 2.32`). |
| Bot difficulty | `difficulty=hard` (`1.8`, `accuracy=85`, `targetDistance=1800`; `shared/tests/bot_test.c:540`, `shared/src/bots.c:575-577`) | `difficulty=normal` (`1.0`, `accuracy=50`, `targetDistance=1200`; `/etc/krunknative/server-1..47.cfg:22`, `shared/src/bots.c:578-580`) | Opposite direction of the naive gap (hard has lower `aim_error` and lower `reaction_ms` than normal in `shared/src/bot_sense.c:202-207`). |
| Player count | `4` bots + `1` stationary human (`5` total; `bot_test.c:538-540`) | `7` bots + `1` probe (`8` total) | Higher target density increases firing opportunities and kill rate. |
| Map geometry and spawn spread | `k_arena` (`bot_test.c:216-222`): `6` spawns, `3` objects (`1200x1200` floor, `2` boxes), pair dist min `255.0` / mean `411.3` / max `604.2` | `00_burg.json`: `9` spawns, `1627` objects, pair dist min `123.2` / mean `357.1` / max `728.2`. `03_subzero.json`: `12` spawns, `1288` objects, pair dist min `25.1` / mean `350.2` / max `709.7` | Shorter mean spawn distances on Burg/Subzero vs `k_arena`, balanced by heavier cover (`1288`-`1627` objects vs `3`). |
| RNG seeding | `KN_BOT_SEED` env (`bot_test.c:1527`), deterministic default when unset | `time(NULL)` + `cfg->listen_port` + `&args` (`server/src/main.c:710,853`) | Drives session-to-session class/weapon roll variance (`sd = 8.5` to `13.3 pp`). |
| Aim / fire heuristic | Same `bot_sense.c` and `bots.c:1994-2019` (`BOT_LOF_CONE_MAX = 0.03f`, `bots.c:70`) | Same `bot_sense.c` and `bots.c:1994-2019` (`diversity off` in both) | Identical code path. |

Unmeasured item (next measurement): instrument `shared/tests/bot_test.c:552` to print `first != 0` shots alongside total `NET_PACKET_SHOT` rays so `bot_test`'s exact `rays_per_shot` and per-shot hit rate are recorded directly, and fix bot classes per arm (or increase `n >= 15` per arm) to remove the shotgun-roll variance (`sd ~ 10 pp`) when testing aim-parameter tuning.

## Bottom line

1. The human-like aim profile in `trixie-c11-aim-div-squad-20261224` did not lower hit rate per shot, hit rate per ray, kills, or damage relative to `trixie-c11-bots-20261224T074800Z` on either Burg KC or Subzero FFA.
2. Live vs local `bot_test` (`45.5%` vs `34.3%`) is explained by `bot_test.c:552` reporting per-ray hits (`NET_PACKET_SHOT`) while live reports per-shot hits (`first != 0`); on a per-ray basis they align (`29.3%` live, `35.6%-37.1%` matched Burg KC, `34.3%` local `bot_test`).
3. Both arms produced `0` wallbangs and `0` team kills across all 12 matched sessions.
