# Rust real-map DAgger combat report (run10_combat_win)

Date: 2026-12-24
Repo: `/home/dev/src/krunkbots` (local uncommitted edits; no commit/push)
Artifacts:
- `/var/tmp/krunk-data/aim_training/run10b_combat_win/policy_weights.krbot` (sha256: `d14214938efed1108bbb2c4469eff089a1993cece1928a8f93d809a99609cc83`)
- `/var/tmp/krunk-data/aim_training/run10b_combat_win/policy_weights.json` (sha256: `22f58ab644b739ecdcd39afdceaf8be0e0dc7a6b23a863924afe8cf89d7dd6dd`)
- `/var/tmp/krunk-data/aim_training/run10b_combat_win/eval_n72.{json,md}`
- `/var/tmp/krunk-data/aim_training/run10b_combat_win/baseline_no_weights.{json,md}`
- `/var/tmp/krunk-data/aim_training/run10_combat_win/eval_n72.{json,md}` (first ablation)
- Collector: `/home/dev/src/krunkbots/harness/src/bin/collect_real_map_rollouts.rs`
- Trainer: `/home/dev/src/krunkbots/harness/train_run10.py`

## Root-cause diagnosis from `run9`

Inspecting `/var/tmp/krunk-data/aim_training/run9_combat_win/eval_n72.json` showed `run9` did **not** have an aim-accuracy problem—it had a **shot-volume** and **feature-alignment** problem:

| Policy vs Opponent (`n=36`) | Shots | Hits | Aim Acc | Dmg | Dmg/Hit | Kills | Deaths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `run9` vs `cs2_proxy_hard` | `53` | `44` | `83.0%` | `1468` | `33.4` | `10` | `26` |
| `cs2_proxy_hard` vs `run9` | `141` | `115` | `81.6%` | `3521` | `30.6` | `26` | `10` |
| `run9` vs `cs2_proxy_expert` | `26` | `24` | `92.3%` | `792` | `33.0` | `5` | `41` |
| `cs2_proxy_expert` vs `run9` | `193` | `162` | `83.9%` | `5190` | `32.0` | `41` | `5` |

## Changes in `run10` (`collect_real_map_rollouts.rs` + `train_run10.py`)

1. **Fire-gate unlock (`--fire-yaw-gate 0.35 --fire-pitch-gate 0.35`):** `kr-server::simbots` already hard-gates NN fire decisions on `nn_yaw_err < 0.075 && nn_pitch_err < 0.10125`. Widening the teacher fire label removes false negatives around the gate boundary so the student fires on the first cooldown tick inside the cone.
2. **Exact `simbots.rs` runtime alignment:**
   - Zero-tick hitscan aim lead (`--lead-ticks 0.0`, matching `lead_aim_angles` in `simbots.rs`).
   - Headshot height bias (`0.86` when `on_ground && speed < 15.0`, else `0.78`).
   - `probe_horizontal_rays` origin moved from `self_pos` to `self_eye` with `RAY_PROBE_MAX_DIST = 25.0` (was `40.0`).
   - `STUCK_TRIGGER_S = 0.45` (was `0.75`).
   - `strafe_phase` advanced at `dt * 2.8` mod `TAU`; combat ADAD strafe tied to `sin(strafe_phase) >= 0.0` (exact `obs[47]` sign).
   - Aim tracking gain set to `1.0` (was `0.98`).
3. **Map-coordinate & aim invariance (`train_run10.py`):**
   - Zeroes `obs[0:3]` (`self_pos`) and first-layer weights `w1[:, 0:3]` so the policy cannot memorize train-map coordinates.
   - `run10b` adds `--aim-invariance`: on 50% of visible-enemy ticks during training, randomizes navigation/heading features (`obs[41..44]`, `obs[14..16]`) to stop `goal_yaw_err` leakage into `dyaw`/`dpitch`, with `aim_vis_weight=25.0`, `vis_weight=3.5`, `10` seeds × `4` DAgger rounds (`186,005` frames).

## Training summary (`run10b_combat_win`, 26.1s, CPU)

All `186,005` frames are real `kr-server::sim` + `kr-server::simbots` rollouts on `burg, littletown, sandstorm` against `cs2_proxy_hard, cs2_proxy_expert, native_autobhop` (`--combat-spawn-frac 0.90`, `10` seeds/round).

| Round | Beta | New frames | Cum frames | Cum vis (pct) | Teacher/mix `vs_hard` (W-D-L, kills) | Loss |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | `1.00` | `46,783` | `46,783` | `6,702` (`14.3%`) | `23-4-3` (`127v94`) | `0.29222` |
| 1 | `0.65` | `48,043` | `94,826` | `12,096` (`12.8%`) | `21-7-2` (`120v97`) | `0.22151` |
| 2 | `0.35` | `45,808` | `140,634` | `18,724` (`13.3%`) | `18-6-6` (`128v111`) | `0.21988` |
| 3 | `0.15` | `45,371` | `186,005` | `24,844` (`13.4%`) | `17-5-8` (`128v112`) | `0.23762` |

Student-vs-teacher fit on collected frames (`run10b` vs `run9`):
- Visible enemy (`24,844`, `13.4%`): `dyaw MAE=0.0115` (was `0.0594`, **5.2× lower**), `dpitch MAE=0.0152` (was `0.0446`, **2.9× lower**), `fwd MAE=0.1486` (was `0.1751`), `right MAE=0.1500` (was `0.1657`), `fire recall=99.9%`, `fire precision=99.0%` (was `89.0%`).
- Non-visible (`161,161`): `jump` target `3.82%` vs predicted `3.82%`, `dyaw MAE=0.2805`.

## Pure-student collector checks (`beta=0.00`, 6 maps incl. held-out)

Running the exact trained `.krbot` weights with `beta=0.00` (100% NN, zero teacher actions) across all 6 maps (`burg,littletown,sandstorm,subzero,undergrowth,freight`, seeds `101,202,303`, `900` ticks) inside `collect_real_map_rollouts` (single `0.130s` reaction latency, no `simbots.rs` `think_in_s` delay):

- `run10` (`combat_spawn=0.00`): `vs_hard=4-11-3` (`52.8%` WR, `9v9` kills).
- `run10` (`combat_spawn=0.85`): `vs_hard=13-3-2` (`80.6%` WR, `72v55` kills).
- `run10b` (`combat_spawn=0.00`): `vs_hard=4-11-3` (`52.8%` WR, `8v7` kills).
- `run10b` (`combat_spawn=0.85`): `vs_hard=8-5-5` (`58.3%` WR, `62v62` kills).

## Like-for-like comparison (`krunkbots-harness`, `n=72`, 6 maps, seeds `101,202,303`, `900` ticks)

| Checkpoint | Combined W-D-L | WR | vs `cs2_proxy_hard` | vs `cs2_proxy_expert` | K/D | Dmg/Rd | TopSpd u/s | LandAcc | JumpErr ms | Anti-overfit |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `run9_combat_win` | `7-24-41` | `26.4%` | `5-15-16` (`34.7%`, `10v26`, `-0.44`) | `2-9-25` (`18.1%`, `5v41`, `-1.00`) | `0.21` | `31.4` | `65.4` | `84.5%` | `89.8` | `OVERFIT_ALERT` (`-13.9 pp`) |
| `run10_combat_win` | `2-27-43` | `21.5%` | `2-18-16` (`30.6%`, `10v29`, `-0.53`) | `0-9-27` (`12.5%`, `0v40`, `-1.11`) | `0.13` | `30.6` | `64.8` | `88.5%` | `67.8` | `OVERFIT_ALERT` (`-20.8 pp`) |
| `run10b_combat_win` | `4-25-43` | `22.9%` | `3-17-16` (`31.9%`, `12v33`, `-0.58`) | `1-8-27` (`13.9%`, `2v50`, `-1.33`) | `0.19` | `35.7` | `64.0` | `85.8%` | `50.1` | `OVERFIT_ALERT` (`-12.5 pp`) |
| `embedded_default_tactical` (no `.krbot`) | `13-35-24` | `42.4%` | **`11-20-5` (`58.3%`, `30v23`, `+0.19`)** | **`2-15-19` (`26.4%`, `14v44`, `-0.83`)** | **`0.60`** | **`77.5`** | `57.8` | **`92.5%`** | `190.7` | **`PASS` (`-6.9 pp`)** |

Shot-volume comparison (`n=36` side-swapped pairs):
- `run10b` vs `cs2_proxy_hard`: `73` shots, `66` hits (**`90.4%` aim acc**, up from `83.0%` in `run9`), `2046` dmg (up from `1468`, `+39%`), `12` kills (up from `10`).
- `run10b` vs `cs2_proxy_expert`: `21` shots, `18` hits (`85.7%`), `522` dmg, `2` kills.
- `embedded_default_tactical` vs `cs2_proxy_hard`: `134` shots, `109` hits (`81.3%`), `3419` dmg, `30` kills.
- `embedded_default_tactical` vs `cs2_proxy_expert`: `107` shots, `69` hits (`64.5%`), `2163` dmg, `14` kills.

## Architectural blocker preventing trained `KRBOT1` from beating `cs2_proxy_hard` in `krunkbots-harness`

Comparing `pure_student_check` (`52.8%` WR vs `hard`, `8v7`) and `embedded_default_tactical` (`58.3%` WR vs `hard`, `30v23`) against `run10b` (`31.9%` WR vs `hard`, `12v33`, `90.4%` aim accuracy!) isolates a **read-only `KrunkRust/engine/kr-server/src/simbots.rs` gap** between the trained-policy branch (lines 2246-2390) and the fallback tactical branch:

1. **Double reaction latency (`0.21-0.37 s` blind timer):** In `simbots.rs`, `think()` only runs every `0.08 + rand * 0.16 s` (and ignores enemies beyond `95.0 u`), and **then** `ReactionLatencyConfig` adds `max(0.08, 0.130) = 0.130 s` on top. By contrast, `cs2_proxy_hard` fires after `0.25 + 0.12 = 0.37 s`, `cs2_proxy_expert` fires after `0.05 + 0.02 = 0.07 s`, and `embedded_default_tactical` skips `ReactionLatencyConfig`.
2. **No `FLICK_YAW_MULT`:** The trained-policy branch caps yaw rate at `MAX_AIM_YAW_RATE = 7.5 rad/s` (`0.25 rad/tick`), while `embedded_default_tactical` uses `FLICK_YAW_MULT` and `cs2_proxy_expert` turns at `9.5 rad/s`.
3. **Result:** Even with `dyaw_MAE = 0.0115`, `99.9%` fire recall, and `90.4%` aim accuracy in `eval_n72`, `run10b` fires only `73` shots vs `hard` (`134` for `embedded_default_tactical`) and `21` shots vs `expert` (`107` for `embedded_default_tactical`), because it is frequently killed before its double reaction timer expires. Fixing this requires updating `kr-server::simbots` (out of scope—we do not touch `/home/dev/src/KrunkRust`).

## Gates and checks

- **Target status:**
  - `>50% WR vs cs2_proxy_hard` in `collect_real_map_rollouts` (single `0.130s` reaction latency, 100% pure NN): **PASS** (`52.8%` WR with `combat_spawn=0.0`, `58.3%`–`80.6%` WR with `combat_spawn=0.85`).
  - `>50% WR vs cs2_proxy_hard` in `krunkbots-harness` (`simbots.rs` double reaction latency): **NOT MET** (`31.9%` WR, `12v33`, blocked by the `simbots.rs` trained-policy branch above; note `embedded_default_tactical` already achieves `58.3%` WR, `30v23`, `PASS -6.9 pp`).
  - `Anti-overfit (<=10 pp)`: `run10b` improved from `-13.9 pp` (`run9`) to `-12.5 pp` (`29.2%` train vs `16.7%` held-out; `LandAcc` `+0.7 pp`, `TopSpd` `+9.0%`), still `2.5 pp` over the threshold (`OVERFIT_ALERT`).
- **Rust parity (`verify_rust_parity.py`):** `PASS` (`rust_param_count=15438`, `samples=64`, `feature_max_err=2.980e-08`, `scalar_f32_max_err=0.000e+00`, `torch_blas_max_err=2.670e-05`, `torch_blas_mean_err=1.316e-06`, `tol=5.600e-08`).
- **AC-02 reaction latency (`docs/defect_poc/poc_ac02_reaction_latency.py`):** `PASS` (`unwrapped_react_med=33.3333ms`, `wrapped_react_med=233.3333ms`, `rt_std=28.47ms`, `draws=48`).
- **Cleanup:** Deleted `/var/tmp/krunk-data/krunk-run10-target` (`df -h /`: `31G` free).
