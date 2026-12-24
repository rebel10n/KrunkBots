# D8 objective_contribution measurement and standing release gate

Date: 2026-12-24
Repo: `/home/dev/src/krunkbots` (measurements against `/home/dev/src/KrunkNative` `libkn_shared.a` and `/home/dev/src/krunkbots/docs/squad_eval_results.json`)
Mode note: all local checks run without touching `edge` (`172.16.5.10`). No deploys, restarts, git pushes, or writes to `/var/log/krunk-human-trace-v10/` occurred.

## 1. Recovered D8 `objective_contribution` definition

- **Field name**: `objective_contribution`.
- **Ledger locations**:
  - `/home/dev/src/krunkbots/docs/skill_gap.json:172` and `1453-1454` (`status: "blocked_missing_sim_entities"`, missing `ModeFlag`, `ModeSpawnable`, `ModeDomZone`, `ModeBomb` in `/home/dev/src/KrunkRust/engine/kr-server/src/sim.rs`, `required: false`).
  - `/home/dev/src/krunkbots/docs/skill_gap.md:92, 159, 168`.
  - `/home/dev/src/krunkbots/harness/src/skill_gap.rs:51`.
- **Naming disambiguation**:
  - `docs/defect_poc/poc_d8_unmeasured_dims.py` checks 1v1 combat fields (`shots_fired`, `shots_hit`, `first_contact_tick`, `engagements_total`) in `harness/src/metrics.rs`.
  - `docs/defects_trainer_math.md:31` uses `D8` for PPO partial minibatch weighting in `python/trainer.py`.
  - The objective metric itself is `objective_contribution`.
- **Current engine support**:
  - **Rust `kr-server` (`engine/kr-server/src/sim.rs:510, 516`)**: has `ObjectiveZone` (`objectives: Vec<ObjectiveZone>`), which supports Hardpoint/Objective inside `harness/src/squad.rs` (`objective_hold_ticks`, `objective_active_ticks`, `objective_hold_rate`, `objective_captures`). `ModeFlag`, `ModeSpawnable`, `ModeDomZone`, and `ModeBomb` are still absent from `sim.rs`, so Rust `ctf`, `dom`, and `kc` remain blocked.
  - **C11 `KrunkNative` (`shared/src/bot_objective.c`, `shared/src/bots.c:1949, 2165, 2206, 2209, 2402`, `shared/include/modes.h:344-365`)**: implements authoritative scoring and bot objective AI for Hardpoint (`point`), Domination (`dom`), Capture the Flag (`ctf`), Kill Confirmed (`kc`), King of the Hill (`king`), and Defuse (`def`).
- **Operational definition measured here**:
  - **C11 multi-mode**: paired team share of authoritative mode objective points `obj_score_share = team_score / (team_score + enemy_score)` (in `[0, 1]`, conditional on `team_score + enemy_score > 0`), alongside raw `team_score`, `caps`, `confirms`, `kills`, and head-to-head `team_score` win rate.
  - **Rust Hardpoint/Objective**: `objective_hold_rate = objective_hold_ticks / objective_active_ticks` and `objective_captures_per_ep` per 4v4 episode.

## 2. Measured distributions (30 Hz, 6 official maps)

### 2.1 C11 authoritative multi-mode ablation (`n = 144` paired episodes)

- Harness: `/var/tmp/krunk-data/obj_contrib_c11.c` compiled against `/home/dev/src/KrunkNative/cmake-build-release/libkn_shared.a` with `-Wl,--wrap=bot_objective_update -Wl,--wrap=bot_objective_over_combat` (zero edits to `KrunkNative`).
- Design: 6 official maps (`burg_new`, `littletown`, `sandstorm_v3`, `subzero_new`, `undergrowth`, `freight`) x 4 official modes (`point`, `dom`, `ctf`, `kc`) x 6 seeds = `144` paired 3v3 episodes (`60 s`, `1800` ticks at `30 Hz`, mirrored sides so each arm plays team 1 and team 2 equally).
- Arms: `c11_obj_on` (shipped `bot_objective.c` enabled) vs `c11_obj_off` (objective AI wrapped to return `0`, roam and combat only).
- Raw CSV: `/var/tmp/krunk-data/obj_contrib_c11_144ep.csv` (`289` lines: header + `288` team-episode rows). Summary JSON: `/var/tmp/krunk-data/obj_contrib_summary.json`.

| Slice | n (nonzero) | `zero_both` | `team_score` W-D-L | WR [95% Wilson] | `obj_on` score (mean, sd, [95% CI]) | `obj_off` score (mean, sd, [95% CI]) | Paired diff (on - off) [95% CI] | `d_z` | `p` (two-sided) | `obj_score_share` (on vs off) | Kills (on vs off) |
| --- | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| Overall | 144 (101) | 43 | 93-47-4 | 0.809 [0.737, 0.865] | 198.18, 289.57, [150.88, 245.48] | 10.81, 33.00, [5.42, 16.19] | +187.38 [+140.57, +234.18] | +0.65 | 4.44e-15 | 0.852 [0.812, 0.892] vs 0.148 | 6.63 vs 7.28 (p=9.39e-03) |
| `point` | 36 (36) | 0 | 35-0-1 | 0.972 [0.858, 0.995] | 431.94, 223.80, [356.23, 507.66] | 40.28, 56.64, [21.11, 59.44] | +391.67 [+308.16, +475.17] | +1.59 | <1e-15 | 0.895 [0.837, 0.953] vs 0.105 | 6.17 vs 6.56 (p=0.522) |
| `dom` | 36 (22) | 14 | 22-14-0 | 0.806 [0.650, 0.902] | 356.67, 362.37, [234.06, 479.27] | 1.11, 6.67, [-1.14, 3.37] | +355.56 [+233.00, +478.11] | +0.98 | 3.88e-09 | 0.996 [0.988, 1.004] vs 0.004 | 6.89 vs 6.86 (p=0.948) |
| `kc` | 36 (36) | 0 | 29-4-3 | 0.861 [0.713, 0.939] | 3.92, 2.09, [3.21, 4.62] | 1.83, 1.52, [1.32, 2.35] | +2.08 [+1.33, +2.84] | +0.93 | 2.22e-08 | 0.693 [0.622, 0.763] vs 0.307 | 7.17 vs 8.83 (p=5.36e-04) |
| `ctf` | 36 (7) | 29 | 7-29-0 | 0.597 [0.435, 0.740] | 0.19, 0.40, [0.06, 0.33] | 0.00, 0.00, [0.00, 0.00] | +0.19 [+0.06, +0.33] | +0.48 | 3.65e-03 | 1.000 [1.000, 1.000] vs 0.000 | 6.31 vs 6.89 (p=0.200) |

Per-map C11 summary (`n = 24` paired episodes per map):

| Map | `zero_both` | W-D-L | WR [95% Wilson] | Paired diff (on - off) [95% CI] | `d_z` | `p` | `obj_score_share` (cond) |
| --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `burg_new` | 12 | 12-12-0 | 0.750 [0.551, 0.880] | +111.46 [+16.31, +206.61] | +0.49 | 1.54e-02 | 0.872 [0.780, 0.963] (n=12) |
| `littletown` | 7 | 16-8-0 | 0.833 [0.641, 0.933] | +197.50 [+79.33, +315.67] | +0.71 | 5.45e-04 | 0.959 [0.893, 1.025] (n=17) |
| `sandstorm_v3` | 7 | 17-7-0 | 0.854 [0.665, 0.945] | +230.46 [+99.49, +361.42] | +0.74 | 2.72e-04 | 0.831 [0.742, 0.920] (n=17) |
| `subzero_new` | 4 | 16-5-3 | 0.771 [0.573, 0.894] | +184.79 [+59.99, +309.59] | +0.63 | 2.19e-03 | 0.742 [0.599, 0.885] (n=20) |
| `undergrowth` | 3 | 19-4-1 | 0.875 [0.690, 0.957] | +323.92 [+171.37, +476.46] | +0.90 | 1.12e-05 | 0.886 [0.809, 0.963] (n=21) |
| `freight` | 10 | 13-11-0 | 0.771 [0.573, 0.894] | +76.12 [+6.58, +145.67] | +0.46 | 2.35e-02 | 0.837 [0.740, 0.935] (n=14) |

Does `objective_contribution` separate the arms? Yes, cleanly and in the opposite direction from raw kills:
- On overall C11, `c11_obj_on` got **fewer kills** (`6.63` vs `7.28`, `-0.65`, `p = 9.39e-03`) and on `kc` got `-1.67` fewer kills (`7.17` vs `8.83`, `p = 5.36e-04`), yet won **`93-4`** on objective score (`obj_score_share = 0.852` vs `0.148`, `d_z = +1.73`, `p = 4.44e-15`).
- Honest caveat on `ctf` at `60 s`: `29/36` (`80.6%`) episodes ended `0-0`. It still separated the arms (`7-29-0`, sign test `p = 0.0156`), but `60 s` is too short for a high-power CTF gate. Use `>= 180 s` rounds (matching `shared/tests/bot_objective_test.c`) before promoting CTF from advisory to enforced.
- Honest caveat on `dom` at `60 s`: `14/36` episodes had `zero_both` (no completed capture within 60 s).
- Honest caveat on `on_zone_ticks`: `p->mode.on_zone` stayed `0` at end-of-tick in the C11 sweep because the mode updates reset/overwrite it during `game_tick`; authoritative `team_score`, `obj_score`, `caps`, and `confirms` carried the signal.

### 2.2 Rust 4v4 Hardpoint/Objective (`n = 360` per arm)

Source: `/home/dev/src/krunkbots/docs/squad_eval_results.json` (6 official maps, 6 seeds, 2 sides, `1800` ticks at `30 Hz`).

| Arm | n | `objective_hold_rate` [95% CI] | `objective_captures_per_ep` [95% CI] |
| --- | ---: | --- | --- |
| `squad_coordinated` | 360 | 0.3156 [0.3022, 0.3290] | 2.364 [2.271, 2.457] |
| `squad_individual` | 360 | 0.2260 [0.2102, 0.2418] | 1.464 [1.369, 1.559] |
| `squad_coordinated` vs `squad_individual` (h2h) | 72 | 0.3263 [0.2955, 0.3570] | 2.417 |

The 95% CIs do not overlap (`+8.96 pp` hold rate, `+0.900` captures/ep). Rust `sim.rs` still lacks `ModeFlag`, `ModeSpawnable`, `ModeDomZone`, and `ModeBomb`, so Rust `ctf`, `dom`, and `kc` remain unmeasured.

## 3. Proposed D8 gate threshold and sample size

Wired into `/home/dev/src/krunkbots/python/objective_contribution_gate.py` (returns `exit 0` on PASS, `exit 1` on FAIL):

| Check | Threshold (95% CI low) | Reasoning | Min `n` (80% power, alpha=0.05) |
| --- | --- | --- | ---: |
| `d8_c11_overall_share` | `>= 0.65` (`n_nonzero >= 60`) | Measured `0.852 [0.812, 0.892]`; rejects random `0.50` and `c11_obj_off` (`0.148`). | `3` vs `0.50`; `14` for margin `0.15` at `sd=0.20` |
| `d8_c11_overall_wr` | `>= 0.60` (`n >= 120`) | Measured `0.809 [0.737, 0.865]`; keeps 6 maps x 4 modes covered. | `120` floor for mode/map balance |
| `d8_c11_point_share` | `>= 0.70` (`n_nonzero >= 24`) | Measured `0.895 [0.837, 0.953]`, `zero_both=0`. | `2` vs `0.50`; `24+` recommended |
| `d8_c11_dom_share` | `>= 0.70` (`n_nonzero >= 18`) | Measured `0.996 [0.988, 1.004]`, `zero_both=14`. | `1` vs `0.50`; `18+` nonzero recommended |
| `d8_c11_kc_share` | `>= 0.55` (`n_nonzero >= 24`) | Measured `0.693 [0.622, 0.763]`, `zero_both=0`. | `10` vs `0.50`; `32` for margin `0.10` at `sd=0.20` |
| `d8_c11_ctf_advisory` | advisory at `60 s` | `29/36` zero-zero at `60 s`; promote after `>= 180 s` sweep. | n/a |
| `d8_rust_hold_rate` | `>= 0.25` | Separates `squad_coordinated` (`0.3156 [0.3022, 0.3290]`) from `squad_individual` (`0.2260 [0.2102, 0.2418]`). | `360` used |
| `d8_rust_captures` | `>= 1.80` | Separates `squad_coordinated` (`2.364 [2.271, 2.457]`) from `squad_individual` (`1.464 [1.369, 1.559]`). | `360` used |

Gate verification (real runs):
- `python3 /home/dev/src/krunkbots/python/objective_contribution_gate.py` (`c11_obj_on` + `coordinated_overall`): **PASS (8/8), `RC=0`**.
- Negative control (`--c11-arm c11_obj_off --c11-opp c11_obj_on --rust-arm individual_overall`): **FAIL (1/8, only advisory CTF passes), `RC=1`**.

## 4. Standing release gate tool

Script: `/home/dev/src/krunkbots/python/release_gate.py`
Modes:
- `--mode local` (default): runs all local checks without touching `edge`. Wallhack, lethal band, and hit-rate checks read cached baseline JSONs under `/var/tmp/krunk-data/` and tag source as `CACHED`.
- `--mode live`: read-only SSH check on `edge` (`172.16.5.10`) using ControlPath `/home/dev/.ssh/cm/root@172.16.5.10` (`47` gameserver units active with `NRestarts=0` and `http://127.0.0.1:8085/health` `ok:true`). Never deploys, never restarts any service, and never writes to `/var/log/krunk-human-trace-v10/`.

Exact command executed:
```sh
python3 /home/dev/src/krunkbots/python/release_gate.py --mode local --json-out /var/tmp/krunk-data/release_gate_local.json
```

Exact output (`RELEASE_GATE_RC=1`, wall `1m23s`):
```text
RELEASE GATE MODE: LOCAL (no SSH/network calls to edge)
============================================================================================================================
CHECK                            VERDICT SOURCE      MEASURED                   THRESHOLD                NOTE
----------------------------------------------------------------------------------------------------------------------------
c11:bot_test                     PASS    LOCAL       RC=0 (3.7s)                RC=0 + Test OK           Test OK
c11:bot_aim_test                 PASS    LOCAL       RC=0 (0.0s)                RC=0 + Test OK           Test OK
c11:bot_move_test                PASS    LOCAL       RC=0 (1.8s)                RC=0 + Test OK           Test OK
c11:bot_objective_test           PASS    LOCAL       RC=0 (8.5s)                RC=0 + Test OK           Test OK
c11:bot_stuck_test               PASS    LOCAL       RC=0 (16.1s)               RC=0 + Test OK           Test OK
c11:bot_chat_test                PASS    LOCAL       RC=0 (3.7s)                RC=0 + Test OK           Test OK
c11:bot_diversity_test           PASS    LOCAL       RC=0 (4.8s)                RC=0 + Test OK           Test OK
wallhack:zero_baseline           PASS    CACHED      wb=0 tk=0 probe_hits=0     wb=0 tk=0 probe_hits=0   gs@1 Burg KC (90s)
lethal_band:subzero_90s          PASS    CACHED      33.00 kills/90s            >= 33 kills/90s          gs@4 Subzero FFA
hit_rate:littletown_r2           FAIL    CACHED      26.0% (53/204)             26.0%-54.0%              
hit_rate:burg_kc_pre             PASS    CACHED      53.8% (157/292)            26.0%-54.0%              
hit_rate:burg_kc_live            PASS    CACHED      45.5% (122/268)            26.0%-54.0%              
AC-01:occluded_delta             PASS    LOCAL       0.00 rad                   == 0.0 rad               agent=default_tactical_nn
AC-02:reaction_median            FAIL    LOCAL       33.33 ms                   >= 150.0 ms (or N/A)     agent=default_tactical_nn
AC-03:yaw_p95                    PASS    LOCAL       171.97 deg/s               <= 900.0 deg/s           agent=default_tactical_nn
AC-04:pitch_p95                  PASS    LOCAL       130.21 deg/s               <= 600.0 deg/s           agent=default_tactical_nn
AC-05:tracking_rms               PASS    LOCAL       3.20 deg                   >= 0.35 deg              agent=default_tactical_nn
poc:feature_parity               PASS    LOCAL       RC=0 (4.2s)                RC=0                     48+16 exact order
poc:trainer_math                 PASS    LOCAL       14/14 passed RC=0 (36.8s)  14/14 RC=0               
poc:hmac_replay                  PASS    LOCAL       5/5 RC=0 (3.2s)            5/5 RC=0                 
gate:d8_objective_contribution   PASS    LOCAL       RC=0 (0.0s)                RC=0                     
----------------------------------------------------------------------------------------------------------------------------
SUMMARY [LOCAL]: FAIL (19/21 passed, 2 failed)
RELEASE_GATE_RC=1
```

Two honest failures surfaced by the gate:
1. `AC-02:reaction_median`: `default_tactical_nn` reacts at `33.33 ms` (1 tick at `30 Hz`), below the `>= 150.0 ms` human-plausible floor.
2. `hit_rate:littletown_r2`: `53/204 = 25.9804%` (printed as `26.0%` at 1 decimal in the earlier report), which is `0.02 pp` below the strict `26.00%` floor. `release_gate.py` was updated after this run to print two decimals (`{pct:.2f}%`) so the boundary is explicit.

## 5. Wiring into `holywisp ci`

`/home/dev/src/KrunkNative/.holywisp-ci.json` currently runs `lint`, `build`, `test`, and `cross:all` with `sandbox: true` and `autoShip: false`. To wire the standing gate without changing live deploys:

1. Add a `release-gate` command entry to `.holywisp-ci.json` under `commands`:
   ```json
   "release-gate": "python3 /home/dev/src/krunkbots/python/release_gate.py --mode local --json-out /var/tmp/krunk-data/release_gate_ci.json"
   ```
2. Keep `autoShip: false` and add `"release-gate"` to `"steps"` only after `default_tactical_nn` passes `AC-02` (`>= 150.0 ms`) and the `littletown_r2` hit-rate boundary policy is chosen (`25.9%` vs rounded `26.0%`), or run it as an advisory step until then.
3. For post-deploy verification on `edge`, run `python3 /home/dev/src/krunkbots/python/release_gate.py --mode live` from devbox (outside the bwrap CI sandbox, since bwrap has no SSH ControlPath access to `172.16.5.10`).
