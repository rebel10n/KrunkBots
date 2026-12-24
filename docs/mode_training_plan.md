# KrunkNative Multi-Mode Bot Training Execution Plan

Date: 2026-12-24
Companion spec: `/home/dev/src/krunkbots/docs/modes_matrix.md` and `/home/dev/src/krunkbots/docs/modes_matrix.json`.
GPU budget assumption: 5 Google Colab T4 sessions x 3.0 hours per notebook run = 15.0 T4 GPU-hours per wave (`TIME_BUDGET_SEC = 10800`).
Verified CPU rollout headroom (2026-12-24): `4.920 us`/bot-tick scalar (`0.0148%` of 30 Hz tick), `0.533 us`/bot-tick for 16 bots via 8-wide AVX2 batching (`0.0256%` of 30 Hz tick, `1,874,670` bot-ticks/s, `1,041.5` episodes/s). Episode volume is therefore bounded by Colab T4 wall-clock and dataset volume, not CPU inference.

## 1. Execution Ordering and Dependencies

Training proceeds in 5 ordered waves so live public lobbies get strong bots first while `kr-server` simulation support and the `KRBOT2` loader land in parallel without blocking Wave 1.

| Wave | Modes (IDs) | Policy Schema | Sim / Code Dependency | Target Episodes / Mode | Est. T4 Hours (Wave Total) | Colab Sessions Needed |
| --- | --- | --- | --- | ---: | ---: | --- |
| **Wave 1: Core Deathmatch** | `ffa` (0), `tdm` (1), `sdm` (26) | `KRBOT1` (default) -> warm-start `KRBOT2` | None (`kr-server` + `harness` already run `0, 1, 26`) | 100,000 | 8.4 h (2.8 h x 3) | 3 of 5 T4 sessions |
| **Wave 2: Live Ashburn Rotation** | `point` (2), `ctf` (3), `kc` (19), `dom` (25) | `KRBOT2` (`18,814` params) | `engine/kr-bots` `KRBOT2` loader + `kr-server` entities (`ModeFlag`, `ModeSpawnable` tags, `ModeDomZone`, 60 s Hardpoint rotation) | 100,000 | 11.2 h (2.8 h x 4) | 4 of 5 T4 sessions |
| **Wave 3: Competitive & Tactical** | `def` (20), `lms` (8), `king` (16), `depo` (14), `depoffa` (29), `blitz` (24), `tdf` (28), `car` (30) | `KRBOT2` | `kr-server` Defuse bomb/sites (`defuse.c` port), 1-life round state, neutral `oneflag`, KR Tag deposit | 60,000 | 17.6 h (2.2 h x 8) | 2 batches x 4 T4 sessions |
| **Wave 4: Party & Combat Variants** | `gun` (10), `clas` (13), `oinc` (17), `shrp` (21), `krank` (27), `aon` (31), `md` (32), `chs` (33), `bhffa` (34), `imp` (36) | `KRBOT2` | `kr-server` weapon-tier/rotation hooks, physics override multipliers (`gravMlt`, `jumpMlt`, `noSliding`, `impulseMlt`), Kranked 15 s timer | 30,000 | 14.0 h (1.4 h x 10) | 1 batch x 5 T4 sessions (2 modes/session) |
| **Wave 5: Asymmetric, Speedrun, PvE** | `bhop` (4), `hide` (5), `infect` (6), `race` (7), `prop` (11), `boss` (12), `stalk` (15), `trai` (22), `raid` (23), `zom` (35), `candy` (37) | `KRBOT2` | Dedicated sim engines: wait timers, touch/kill conversion, prop disguises, Stalker v10 kit, PvE AI waves, KrunkScript triggers | 30,000 | 15.4 h (1.4 h x 11) | 2 batches x 5 T4 sessions |
| **Excluded (Non-Combat)** | `simon` (9), `trade` (18) | None | Social / host-driven lobbies; excluded from combat bot training | 0 | 0.0 h | 0 |

## 2. Why This Order

1. **Wave 1 (`ffa`, `tdm`, `sdm`) runs immediately with zero blockers**:
   - `KRBOT1` (`48 -> 128 -> 64 -> 14`, `15,438` params) and `krunkbots-harness` already execute on `burg`, `sandstorm`, `littletown` (train) and `subzero`, `undergrowth`, `freight` (held-out).
   - Produces the verified movement + hitscan combat backbone that warm-starts `KRBOT2` (`fc1[:, 0..48]` copy, zero-init `48..72`) with bit-exact parity at step 0.
2. **Wave 2 (`point`, `ctf`, `kc`, `dom`) covers 100% of live Ashburn public lobbies**:
   - On 2026-12-24, all 47 live `kn-gameserver` instances run `modes rotation` (`0, 2, 3, 19, 25`). Completing Waves 1 and 2 gives trained policies for every single public lobby currently live on `game.rust.krunk.io`.
   - Hardpoint (`2`) can run immediately in proxy mode while `ctf`, `kc`, and `dom` wait on their 3 sim entity structs in `kr-server`.
3. **Wave 3 (`def`, `lms`, `king`, `depo`, `depoffa`, `blitz`, `tdf`, `car`) delivers CS2-class tactical play**:
   - Defuse (`20`) is the flagship tactical mode (1 life, 2 s plant, 4 s defuse, 40 s fuse, no regen, trade kills, post-plant holds). It reuses the team-coordination features (`ally_nearest_dist`, `ally_flag_or_site_at_risk`, `obj_progress_or_timer`) validated in Wave 2.
4. **Wave 4 and Wave 5 expand coverage to all remaining playable combat/movement/PvE modes**:
   - Because `KRBOT2` shares the `48`-dim core and `mode_embed[38][8]`, Wave 4 and Wave 5 modes fine-tune from the Wave 2/3 checkpoint in 1.0-1.2 T4 hours each instead of training from scratch.

## 3. Concrete Pipeline Commands per Mode

1. **Human trajectory capture and compilation** (no notebook changes required):
   - Capture shards from `kn-v10-bridge` (`127.0.0.1:8085` -> `172.16.5.10:21015`) tagged with `mode_id`.
   - Compile per-mode `.npz` bundles on devbox under `/home/dev/.cache/krunkbots/`:
     ```bash
     python3 /home/dev/src/krunkbots/python/compile_dataset.py \
       --human-only \
       --input /home/dev/.cache/krunkbots/shards/<mode_key>/*.jsonl.gz \
       --output /home/dev/.cache/krunkbots/datasets/<mode_key>/human_train.npz
     ```
   - Sync to Google Drive: `rclone copy /home/dev/.cache/krunkbots/datasets/<mode_key> gdrive:krunkbots/datasets/modes/<mode_key>/`.
2. **Colab T4 training run**:
   - Set `KRUNKBOTS_MODE_KEY=<mode_key>`, `KRUNKBOTS_RUN_NAME=<mode_key>_r01`, `KRUNKBOTS_TIME_BUDGET_SEC=10800`.
   - Stage 1: Behavioral cloning (30 epochs) on human shards (or explicit scripted proxy tagged `[PROV]` until human shards land).
   - Stage 2: PPO refinement (12+ epochs) with imperfection band `0.03..0.10`, dwell window `15..85 ms` (`+0.60`), hinge penalty `0.40`, KL anchor `0.05`, plus mode-specific terms from `modes_matrix.json`.
   - Export both `policy_weights.json` and `policy_weights.krbot`, verify Python-to-Rust parity `<= 5.6e-8` via `python/verify_rust_parity.py`.
3. **Authoritative local validation via `krunkbots-harness`**:
   ```bash
   TMPDIR=/var/tmp/krunkbots/tmp CARGO_TARGET_DIR=/var/tmp/krunkbots/target \
     cargo run --release --manifest-path /home/dev/src/krunkbots/harness/Cargo.toml -- \
     --mode <mode_key> \
     --weights /home/dev/.cache/krunkbots/pulled/<mode_key>/policy_weights.krbot \
     --json-out /home/dev/.cache/krunkbots/reports/<mode_key>.json \
     --md-out /home/dev/.cache/krunkbots/reports/<mode_key>.md
   ```

## 4. Acceptance Criteria per Wave (Statistical Gates)

All gates use `krunkbots-harness` (`stats.rs::WilsonInterval`, `MeanInterval`, `PairedTest`) with `swap_sides = true` on each mode's held-out maps and held-out seeds (`1800` ticks at `30 Hz`).

- **Wave 1 (`ffa`, `tdm`, `sdm`)**: `win_rate_wilson.ci95_low >= 0.65` vs `greedy_walk_baseline` and `>= 0.55` vs `native_autobhop`; `score_diff_paired` and `kill_diff_paired` reach `t_p_two_sided < 0.01`, `sign_p_two_sided < 0.01`, `cohens_dz >= 0.50`; held-out `kd_ratio.mean >= 1.50`; `imperfection_rate` 95% CI inside `[0.03, 0.10]`; zero `OVERFIT_ALERT` flags; Rust parity `<= 5.6e-8`.
- **Wave 2 (`point`, `ctf`, `kc`, `dom`)**: Wave 1 statistical combat bars plus `>= 60%` held-out objective score share vs scripted baseline; `KRBOT2` CPU latency within verified headroom (`<= 4.920 us` scalar / `<= 0.533 us` AVX2 batched); `KRBOT1` regression suite 100% green.
- **Wave 3 (`def`, `lms`, `king`, `depo`, `depoffa`, `blitz`, `tdf`, `car`)**: Defuse achieves `win_rate_wilson.ci95_low >= 0.55` on both Attack and Defense sides on held-out maps with `t_p_two_sided < 0.01`, `cohens_dz >= 0.50`, and non-zero plant and defuse completion rates; other modes meet Wave 2 objective and anti-overfit bars.
- **Wave 4 & Wave 5**: `win_rate_wilson.ci95_low >= 0.55` vs scripted baseline on held-out maps/seeds with `t_p_two_sided < 0.01`; zero crashes, NaN outputs, or stuck loops over 1800-tick episodes.
- **Human authenticity sign-off (global gate)**: Once `data/reference_human_v1.json` is built from live `kn-v10-bridge` human captures, every mode re-evaluates against the real human reference and must reach `human_likeness_prov.mean >= 0.75` and `JumpW1 <= 25 ms` before removing `[PROV]` tags or shipping to `kn-gameserver`.
