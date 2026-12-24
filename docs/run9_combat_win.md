# Rust real-map DAgger combat report (run9_combat_win)

Date: 2026-12-24
Repo: `/home/dev/src/krunkbots` (local uncommitted edits; parent commits and pushes)
Artifacts:
- `/var/tmp/krunk-data/aim_training/run9_combat_win/policy_weights.krbot` (sha256: `4051df296ce2563fc3a85e7545b390385d368d78475b612b5c90f944e1df04b8`)
- `/var/tmp/krunk-data/aim_training/run9_combat_win/policy_weights.json` (sha256: `8cc2461a2a75872f965a0fb907c862a2a7b2d3c05f912a556046beef4af0909a`)
- `/var/tmp/krunk-data/aim_training/run9_combat_win/eval_n72.{json,md}`
- Collector: `/home/dev/src/krunkbots/harness/src/bin/collect_real_map_rollouts.rs`
- Trainer: `/home/dev/src/krunkbots/harness/train_run9_combat_win.py`

## Changes in run9

1. **Real-map combat-rich spawn selection (`--combat-spawn-frac 0.85`):** On combat episodes and respawns, `select_combat_spawn` picks a real map spawn from `world.spawns` within 14-62u with line of sight (or a collision- and LOS-checked walkable offset around the opponent). No synthetic uniform-angle samples were added (`grounded_n = 0`).
2. **Predictive velocity lead (`--lead-ticks 0.80`):** Teacher aim leads the target by `0.8 * dt` using the opponent's real velocity while keeping fire gating on current-tick `yaw_err` (`<= 0.072 rad`) and `pitch_err` (`<= 0.098 rad`).
3. **Tighter LOS pursuit and re-peeking:** Tracks `last_seen_enemy_pos` and `last_seen_age_s`, replans immediately when LOS drops (`0.25s` refresh while engaged), and pre-aims toward the last seen enemy position when LOS briefly breaks.
4. **Runtime feature alignment with `kr-server::simbots`:**
   - Matched `enemy_eye` height to `y + adjusted_height() * 0.78`.
   - Matched `behavior_code` (`obs[45]`) to `simbots.rs` (`0.85` Reload, `1.0` Retreat when `hp_ratio <= 0.35`, `0.5` Engage, `0.0` Roam). Previously `Retreat` (`1.0`) never appeared in collector rollouts.
   - Tied combat ADAD `strafe_dir` deterministically to `obs[47]` (`strafe_phase >= 0.0`) so the MLP learns crisp strafing instead of averaging random unobservable flips to zero (`vis right MAE` dropped from `0.6350` to `0.1657`).

## Training summary (4 DAgger rounds, 16.7s, CPU)

All 107,228 frames are real `kr-server::sim` + `kr-server::simbots` rollouts on `burg, littletown, sandstorm` with 6 seeds per round against `cs2_proxy_hard, cs2_proxy_expert, native_autobhop`.

| Round | Beta | New frames | Cum frames | Cum vis (pct) | Teacher `vs_hard` (W-D-L, kills) | Loss |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | `1.00` | `28,411` | `28,411` | `4,104` (`14.4%`) | `9-3-6` (`63v58`) | `0.28173` |
| 1 | `0.65` | `25,280` | `53,691` | `7,735` (`14.4%`) | `6-5-7` (`67v67`) | `0.25711` |
| 2 | `0.35` | `25,873` | `79,564` | `11,941` (`15.0%`) | `6-5-7` (`76v73`) | `0.25273` |
| 3 | `0.15` | `27,664` | `107,228` | `16,117` (`15.0%`) | `5-8-5` (`55v55`) | `0.27098` |

Student-vs-teacher fit on collected frames:
- Visible enemy (`16,117`, `15.0%`): `dyaw MAE=0.0594` (corr `0.985`), `dpitch MAE=0.0446` (corr `0.989`), `fwd MAE=0.1751`, `right MAE=0.1657`, `fire recall=99.7%`, `fire precision=89.0%`.
- Non-visible (`91,111`): `jump` target `3.63%` vs predicted `3.65%`, `dyaw MAE=0.2894`.

Note: round 0 teacher beat `cs2_proxy_hard` (`9-3-6`, `63v58`). Earlier ablation `run9a` (without deterministic `strafe_phase` and `Retreat` code alignment) scored `12-2-4` (`78v57`) for the teacher but only `0-17-19` (`8v32`) for the student in harness eval. Ablation `run9c` (with `sin(2 * strafe_phase)` and `obs[0:3]` jitter, 5 rounds x 10 seeds) scored `3-16-17` (`9v31`) vs `hard` and `0-7-29` (`1v52`) vs `expert` and was discarded.

## Like-for-like comparison (`krunkbots-harness`, `n=72`, 6 maps, seeds `101,202,303`, `900` ticks)

| Checkpoint | Combined W-D-L | WR | vs `cs2_proxy_hard` | vs `cs2_proxy_expert` | K/D | Dmg/Rd | TopSpd u/s | LandAcc | JumpErr ms | ImpRate | Anti-overfit |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `run7_rust_dagger` | `1-24-47` | `18.1%` | `1-16-19` (`25.0%`, `7v37`, `-0.83`) | `0-8-28` (`11.1%`, `1v52`, `-1.42`) | `0.11` | `28.4` | `63.9` | `91.3%` | `48.9` | `95.7%` | `PASS` (`-8.3 pp`) |
| `run8_combat_balanced` | `1-12-59` | `9.7%` | `1-8-27` (`13.9%`, `2v44`, `-1.17`) | `0-4-32` (`5.6%`, `0v53`, `-1.47`) | `0.03` | `13.6` | `65.9` | `94.7%` | `69.0` | `92.6%` | `OVERFIT_ALERT` (`-11.1 pp`) |
| `run9a` (lead+spawns only) | `0-26-46` | `18.1%` | `0-17-19` (`23.6%`, `8v32`, `-0.67`) | `0-9-27` (`12.5%`, `1v44`, `-1.19`) | `0.12` | `32.9` | `60.5` | `77.8%` | `107.9` | `96.8%` | `OVERFIT_ALERT` (`-16.7 pp`) |
| `run9_combat_win` (`run9b`) | **`7-24-41`** | **`26.4%`** | **`5-15-16` (`34.7%`, `10v26`, `-0.44`)** | **`2-9-25` (`18.1%`, `5v41`, `-1.00`)** | **`0.21`** | **`31.4`** | **`65.4`** | **`84.5%`** | **`89.8`** | **`95.7%`** | `OVERFIT_ALERT` (`-13.9 pp`) |

## Head-to-head details for `run9_combat_win` (`n=36` side-swapped pairs each)

- `simbots_pro_nn` vs `cs2_proxy_hard`: `5-15-16`, `34.7%` WR `[21.3%, 51.1%]`, kills `10 vs 26`, paired kill diff `-0.44 [-0.75, -0.14]` (`t p=0.0059`, `d_z=-0.49`, `sign p=0.0266`).
- `simbots_pro_nn` vs `cs2_proxy_expert`: `2-9-25`, `18.1%` WR `[8.8%, 33.5%]`, kills `5 vs 41`, paired kill diff `-1.00 [-1.31, -0.69]` (`t p=1.81e-7`, `d_z=-1.08`, `sign p=5.65e-6`).
- `TTFD`: `20.2 s` (`49` died / `23` censored), longer than `cs2_proxy_hard` (`18.6 s`).
- `Train vs held-out`: WR `33.3%` vs `19.4%` (`-13.9 pp`, `OVERFIT_ALERT`), LandAcc `91.7%` vs `94.6%` (`+2.9 pp`), TopSpd `83.0` vs `101.1` (`+21.8%`).

## Gates and checks

- **Target status:** Improved over `run7` on combined WR (`18.1% -> 26.4%`), wins (`1 -> 7`), K/D (`0.11 -> 0.21`), kills vs `hard` (`7v37 -> 10v26`, deficit `-0.83 -> -0.44`), and kills vs `expert` (`1v52 -> 5v41`, first `2` wins). Did NOT yet flip `simbots_pro_nn` vs `cs2_proxy_hard` to a positive paired win rate (`5-15-16`, `p=0.0059` favoring `hard`). Locomotion targets passed (`LandAcc=84.5% > 75%`, `TopSpd=65.4 u/s > 50 u/s`).
- **Rust parity (`verify_rust_parity.py`):** `PASS` (`rust_param_count=15438`, `samples=64`, `feature_max_err=2.980e-08`, `scalar_f32_max_err=0.000e+00`, `torch_blas_max_err=2.289e-05`, `torch_blas_mean_err=9.689e-07`, `tol=5.600e-08`).
- **AC-02 reaction latency (`docs/defect_poc/poc_ac02_reaction_latency.py`):** `PASS` (`unwrapped_react_med=33.3333ms`, `wrapped_react_med=233.3333ms`, `rt_std=28.47ms`, `draws=48`).
- **Cleanup:** Removed `/var/tmp/krunk-data/krunk-run9-target` and `/var/tmp/krunk-data/aim_training/run9c_candidate`.
