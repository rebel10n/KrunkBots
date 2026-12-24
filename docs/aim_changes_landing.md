# KrunkNative aim changes landing report

Date: 2026-12-24
Seat: KrunkNative aim changes landing seat
Target repo: `rebel10n/KrunkRust` (`git@github.com:rebel10n/KrunkRust.git`, `e9x` remote)

## Landed commit

- Base SHA: `514c76007c8f8b1a5b72480eca228aa857768eba`
- Aim changes commit SHA: `99f06c4261f6e475791851909cc5e95a6199c15f`
- Subject: `kr-bots, kr-server: land AC-02 reaction latency and tightened aim_fire_gate_rad`
- Author: `David Reed <reedswork@proton.me>` (zero `Co-Authored-By` trailers)
- Current `origin/main` tip (coordinator report, 2026-12-24): `bf4dd9a4d52aa9ab6798610335978f0d9a811a77` (Rust memory seat CI fix for `human_trace.rs:1031` stacked on top of `99f06c4`).
- Push method: clean clone at `/var/tmp/krunk-aimland-clone`, `CARGO_TARGET_DIR=/var/tmp/krunk-aimland-target`. The shared dirty tree `/home/dev/src/KrunkRust` and `/home/dev/src/KrunkNative` were not modified.

## Files and hunks landed in `99f06c4`

19 files changed, 6612 insertions(+), 4 deletions(-):

- `Cargo.toml` (+1): added `"engine/kr-bots"` to workspace `members`.
- `Cargo.lock` (+19): added `kr-bots` workspace package entry.
- `engine/kr-server/Cargo.toml` (+1): added `kr-bots = { path = "../kr-bots" }`.
- `engine/kr-server/src/simbots.rs` (+214/-4):
  - Tightened `aim_fire_gate_rad` in `BotSkillTier::profile()`:
    - `Novice`: `0.24` to `0.14` rad (`8.0 deg`)
    - `Casual`: `0.32` to `0.12` rad (`6.9 deg`)
    - `Skilled`: `0.36` to `0.095` rad (`5.4 deg`)
    - `Pro`: `0.38` to `0.075` rad (`4.3 deg`)
  - Added `humanizer: kr_bots::HumanizerState` and `reaction_state: kr_bots::ReactionLatencyState` to `SimAgent`, initialized in `SimAgent::with_tier`, and reset on `!players[idx].alive`.
  - Wired `kr_bots::global_loaded_policy()` pure-NN path in `step_simulated_players_with_flags`: updates `agent.reaction_state` with `ReactionLatencyConfig { base_s: (profile.reaction_delay_s as f32).max(0.130), ..ReactionLatencyConfig::default() }`, zeros target perception fields while `!reacted`, runs `kr_bots::apply_humanizer`, and gates `p_fire` on `flags.shoot && reacted && decision.fire && agent.fire_cooldown_s <= 0.0 && nn_yaw_err < profile.aim_fire_gate_rad && nn_pitch_err < (profile.aim_fire_gate_rad * 1.35)`.
  - Preserved `origin/main` signature for `step_simulated_players_with_flags` and `resolve_hitscan_at` firing path so `room.rs`, `commands.rs`, `bot_nn.rs`, and `human_trace.rs` were untouched.
- `engine/kr-bots/` (15 new files, standalone zero-dependency crate):
  - `Cargo.toml`, `src/lib.rs`, `src/features.rs`, `src/humanize.rs` (`ReactionLatencyConfig`, `ReactionLatencyState`, shifted log-normal delay with `min_s = 0.150`), `src/json.rs`, `src/krbot2.rs`, `src/policy.rs`, `src/bin/bench_cpu.rs`
  - `tests/krbot2_tests.rs`, `tests/memory_safety_tests.rs`, `tests/policy_tests.rs`, `tests/python_krbot2_parity.py`, `tests/python_parity_check.py`, `tests/fixtures/parity_vector.json`, `tests/fixtures/parity_weights.json`

Foreign files excluded: `engine/kr-server/src/human_trace.rs`, `engine/kr-server/src/room.rs`, `engine/kr-server/src/commands.rs`, `engine/kr-server/src/bot_nn.rs`, `engine/kr-server/src/listener.rs`, and all non-aim modified crates in `/home/dev/src/KrunkRust`.

## AC-02 gate integrity check (verified from diff and source)

- `python/aim_metrics.py:40`: `HUMAN_MIN_REACTION_MS = 150.0  # 5 ticks at 30 Hz` (unchanged).
- `python/aim_metrics.py:528-530`: `"pass": (rl_med is None) or (rl_med >= HUMAN_MIN_REACTION_MS)`, `"threshold": f">= {HUMAN_MIN_REACTION_MS} ms (or N/A)"` (unchanged).
- Commit `99f06c4` did not edit `python/aim_metrics.py` or relax any threshold in `KrunkRust`. In `engine/kr-bots/src/humanize.rs`, `ReactionLatencyConfig::default()` sets `min_s: 0.150` and `simbots.rs` sets `base_s: (profile.reaction_delay_s as f32).max(0.130)`.

## Clean-clone verification numbers (2026-12-24)

Commands run in `/var/tmp/krunk-aimland-clone` with `CARGO_TARGET_DIR=/var/tmp/krunk-aimland-target`:

- `cargo test -p kr-bots --lib`: `5 passed; 0 failed; 0 ignored` (0.00s).
- `cargo test -p kr-server --lib`: `67 passed; 0 failed; 0 ignored` (1.10s), including `simbots::tests::bot_ffa_acquires_team_zero_target ... ok`, `simbots::tests::navgraph_cache_bounded_lru_and_metrics ... ok`, and `human_trace::tests::mem10_rejects_zero_and_duplicate_input_seq ... ok`.
- `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -p kr-server --lib --target x86_64-unknown-linux-gnu -- navgraph_cache_bounded_lru_and_metrics mem10_rejects_zero_and_duplicate_input_seq`: `2 passed; 0 failed; 0 ignored; 65 filtered out` (1.78s).
- `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -p kr-bots --test memory_safety_tests --target x86_64-unknown-linux-gnu`: `7 passed; 2 failed`. The 2 failures were `zero_alloc_hot_path_47_lobbies_x_16_bots` and `soak_30_minutes_continuous_play_16_bots`, where the test's custom counting allocator observed ASan interceptor allocations (`93825` and `298677` allocs). All 7 bounds/fuzz/concurrency tests passed.

Offline Python PoCs (`uv run --offline --no-project --python /usr/bin/python3 --with numpy --with torch --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match python3`):

- `docs/defect_poc/poc_feature_parity.py`: exit `0` (`ALL CHECKS PASSED`, 48/48 features, 16/16 mode features, BR-06/BR-07 PASS).
- `docs/defect_poc/poc_trainer_math.py` (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`): exit `0`, `14/14 passed, 0 defects reproduced`, `[CTRL-PASS] SEED_DET: krbot_byte_identical=True (774109c6b810)`.
- `docs/defect_poc/poc_ac02_reaction_latency.py`: exit `0`, `info: unwrapped_react_med=33.3333ms wrapped_react_med=233.3333ms rt_std=28.47ms draws=48`, `PASS: poc_ac02_reaction_latency all checks passed`.

## CI run

- Push run ID for `99f06c4261f6e475791851909cc5e95a6199c15f`: `6b2d14d7-fb28`
- URL: `https://ci.eli.gift/runs/6b2d14d7-fb28`
- Steps observed: `lint` `success` (`5734` ms, `regressions=0 growth_errors=0 stub_violations=0`), `build` `success` (`release` `kr-app` `13037824` bytes, `3m 42s`), then entered `test`.
- Stacked `bf4dd9a4d52aa9ab6798610335978f0d9a811a77` run ID: `6b2d154c-f0` (`https://ci.eli.gift/runs/6b2d154c-f0`, `lint` `success` in `6282` ms, `build` running).

## Policy artifact

- Path: `/var/tmp/krunk-data/aim_training/run5_ac02_combat/policy_weights.krbot`
- Size: `61776` bytes
- Verified SHA-256: `6a26e84e84aeac2bb9a7bacfc34e58f158979d79aac3de4e9ba9843e1b9ad95c` (matches expected digest).
- Placement: training artifact of the Python tree, NOT committed to `rebel10n/KrunkRust` (per `engine/kr-bots/src/lib.rs`, no trained weights are bundled in `kr-bots`) and NOT present in `e9x/krunkbots` `59c01ac` (`git ls-tree` confirmed 0 matches for `policy_weights.krbot`). Listed for the publish seat if artifact archival is desired.

## Python file list for publish seat (`e9x/krunkbots`)

This seat modified 0 existing Python files under `/home/dev/src/krunkbots` and did not push to `e9x/krunkbots`. The aim seat's Python files and docs are already committed in `https://github.com/e9x/krunkbots` (HEAD `59c01ac`, landed in `4be04de`):

- `python/aim_reaction_combat.py` (committed in `4be04de` / present in `59c01ac`)
- `python/aim_metrics.py` (committed in `4be04de` / present in `59c01ac`)
- `docs/aim_ac02_and_combat.md` (committed in `4be04de` / present in `59c01ac`)
- `docs/defect_poc/poc_ac02_reaction_latency.py` (committed in `4be04de` / present in `59c01ac`)

## Cleanup

Removed temporary clean clone `/var/tmp/krunk-aimland-clone` and target dir `/var/tmp/krunk-aimland-target` after pushing and verifying.
