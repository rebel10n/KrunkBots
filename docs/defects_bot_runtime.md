# KrunkNative bot runtime defect hunt report

Date: 2026-12-24
Workspace: `/home/dev/src/KrunkRust`
Owned files:
- `engine/kr-bots/src/policy.rs`
- `engine/kr-bots/src/humanize.rs`
- `engine/kr-bots/src/krbot2.rs`
- `engine/kr-server/src/simbots.rs`
- `engine/kr-server/src/bot_nn.rs`

PoCs:
- `/home/dev/src/krunkbots/docs/defect_poc/poc_feature_parity.py`
- `/home/dev/src/krunkbots/docs/defect_poc/poc_runtime_defects.py`

## Findings summary

| ID | Severity | File and line | Title | Status |
| --- | --- | --- | --- | --- |
| BR-01 | CRITICAL | `engine/kr-server/src/simbots.rs:2127, 2501`; `engine/kr-server/src/room.rs:1572-1597` | `simbots.rs` discarded every `resolve_hitscan_at()` result, so bots dealt 0 damage, never killed, never scored, and had infinite ammo in `kr-server` | Fixed (`step_simulated_players_with_context` emits `Vec<BotShot>`, decrements active slot ammo, and `Room::tick` calls `self.resolve_shot`) |
| D3 | CRITICAL | `engine/kr-server/src/simbots.rs:1588-1615` | Hitscan velocity lead (`0.02-0.22 s`) offset aim up to 22 u against fast strafers, pitch used `dy / horiz` instead of `dy.atan2(horiz)`, and `simbots.rs` ran a discarded double hitscan | Fixed (direct target aim, `dy.atan2(horiz)`, single authoritative hitscan in `Room::tick`) |
| BR-02 | CRITICAL | `engine/kr-server/src/bot_nn.rs:640, 650`; `engine/kr-server/src/main.rs:154`; `engine/kr-server/src/simbots.rs:1736, 1758` | `bot_nn::init_global_policy_from_path()` and `set_global_policy()` only updated `bot_nn::GLOBAL_POLICY`, completely ignored by `simbots.rs` (`kr_bots::global_loaded_policy()`) | Fixed |
| BR-03 | HIGH | `engine/kr-server/src/simbots.rs:1376-1389` | `active_ammo_ratio()` indexed `player.ammos`/`max_ammos` by weapon ID instead of `player.weapon_slot` and divided by reserve `max_ammos` instead of magazine `weapon.ammo` | Fixed |
| BR-04 | HIGH | `engine/kr-server/src/bot_nn.rs:264, 173-210` | `BotPolicyNet::from_bytes()` skipped `MAX_ABS_WEIGHT` (100.0) validation, causing a panic inside `to_kr_bots_policy()` on first `forward()` call | Fixed |
| BR-05 | HIGH | `engine/kr-server/src/bot_nn.rs:208-210` | `BotPolicyNet::forward()` called `to_kr_bots_policy().forward(obs)`, allocating 3 `Vec<f32>` weight arrays (~62 KB) on every call | Fixed |
| BR-06 | HIGH | `engine/kr-server/src/bot_nn.rs:375-425` | `BotObservation::to_array()` used raw `.clamp()`/`.sin()`/`.cos()` without `NaN`/`Inf` sanitization, diverging from `kr_bots::build_feature_vector` and `trainer.py::build_feature_vector` | Fixed |
| BR-07 | HIGH | `engine/kr-server/src/bot_nn.rs:444-458` | `BotAction::from_raw()` propagated `NaN` via raw `.tanh()` instead of delegating to `kr_bots::DecodedAction::from_raw()` | Fixed |
| BR-08 | MEDIUM | `engine/kr-bots/src/humanize.rs:187-208, 218-221` | `apply_humanizer()` permanently jump-locked grounded bots when `skip_this_landing` rolled true (8% default, 15% Casual); `NaN` config fields bypassed `.clamp(0.0, 1.0)` | Fixed |
| BR-09 | MEDIUM | `engine/kr-server/src/simbots.rs:1765-1778` | Death reset in `step_simulated_players_inner()` omitted `agent.humanizer`, `agent.path`/`path_idx`/`path_refresh_s`, `agent.hop_*`, `agent.burst_shots`, `agent.fire_cooldown_s`, and `agent.last_hp` | Fixed |
| BR-10 | MEDIUM | `engine/kr-server/src/simbots.rs:1525-1575, 2345-2360` | Bot privilege asymmetry: `think()` tracked wall-occluded enemies (`best_occ`) within 95.0 units and `Engage` ran A* to their live hidden coordinates | Fixed (`best_occ` removed; uses decaying 5.0 s `last_seen_pos` and `last_damaged_from` cue) |
| BR-11 | MEDIUM | `engine/kr-server/src/simbots.rs:2038-2046`; `engine/kr-server/src/room.rs:1572-1597` | `KRBOT2` inference path hardcoded `mode_ctx = [0.0; 16]` and `mode_id = 0` regardless of the room's actual mode, clock, score, or objective state | Fixed (`BotModeInput` plumbed from `Room::tick` into `build_mode_context` and `checked_forward`) |
| BR-12 | LOW | `engine/kr-bots/src/policy.rs:1080-1085`; `engine/kr-bots/src/krbot2.rs:36-78` | `kr_bots::global_policy()` deep-cloned all 15,438 floats (~62 KB) into a fresh `Arc<PolicyNet>` on every call | Fixed (cached `GLOBAL_V1_POLICY_CACHE` returns cheap `Arc` clone) |

Severity totals: 3 CRITICAL, 5 HIGH, 4 MEDIUM, 1 LOW (13 findings total; 13 fixed, 0 open).

## Fixes applied

- `engine/kr-bots/src/policy.rs`: Added zero-allocation `forward_canonical_v1()` using the same 4-output-neuron unrolled left-to-right IEEE-754 summation as `DenseLayer::forward_into`.
- `engine/kr-bots/src/humanize.rs`: Added `HumanizerState::reset_for_death()`; sanitized all `HumanizerConfig` probabilities and delays with `clamp_finite`; bounded fractional `skip_this_landing` (`skip_bhop_prob < 1.0`) to a 0.25 s fresh-landing window while preserving `skip_bhop_prob >= 1.0` as always-skip. Added 3 unit tests.
- `engine/kr-server/src/bot_nn.rs`:
  - Synced `init_global_policy_from_path()` and `set_global_policy()` with `kr_bots::set_global_loaded_policy()` / `kr_bots::set_global_policy()` (`init_global_policy_from_path` now accepts both `KRBOT1` and `KRBOT2`).
  - Enforced `kr_bots::MAX_ABS_WEIGHT` (100.0) in `BotPolicyNet::from_bytes()`.
  - Replaced `to_kr_bots_policy().forward(obs)` in `BotPolicyNet::forward()` with `kr_bots::forward_canonical_v1(...)`.
  - Delegated `BotObservation::to_array()` to `kr_bots::build_feature_vector()` and `BotAction::from_raw()` to `kr_bots::DecodedAction::from_raw()`.
  - Removed unused `sigmoid()` helper.
  - Added 4 unit tests covering `MAX_ABS_WEIGHT`, bit-exact forward parity, `NaN`/`Inf` sanitization, and global policy sync.
- `engine/kr-server/src/simbots.rs`:
  - Fixed `active_ammo_ratio(player, weapon_table)` to index `player.ammos` by `player.weapon_slot` and divide by magazine capacity (`weapon.ammo`), falling back to `player.max_ammos[slot]`.
  - Expanded death reset in `step_simulated_players_inner()` to clear `agent.humanizer`, `agent.path`, `agent.path_idx`, `agent.path_refresh_s`, `agent.fire_cooldown_s`, `agent.burst_shots`, `agent.hop_*`, and `agent.last_hp`.
  - Clamped `think_in_s`, `fire_cooldown_s`, `strafe_timer_s`, and `jump_peek_cooldown_s` decrements at `0.0` to avoid long-session negative drift.
  - Added 2 unit tests covering slot-based ammo ratio and death state reset.

## Feature parity and clean surfaces checked

- `FEATURE_NAMES` (48 elements) in `engine/kr-bots/src/features.rs` matches `/home/dev/src/krunkbots/python/trainer.py::FEATURE_NAMES` in exact order.
- `MODE_FEATURE_NAMES` (16 elements) in `engine/kr-bots/src/krbot2.rs` matches `/home/dev/src/krunkbots/python/trainer.py::MODE_FEATURE_NAMES` in exact order.
- `Krbot2Policy::from_json_str` delegates float validation to `Krbot2Policy::new` and `DenseLayer::new`, so `MAX_ABS_WEIGHT` (100.0) is already enforced for JSON loads as well as binary loads.
- `kr_bots::global_loaded_policy()` stores `RwLock<Option<Arc<LoadedPolicy>>>`; failed reloads return `Err` without overwriting the active policy.
- `agent.strafe_phase` is wrapped modulo `TAU`, preventing long-session float drift.

## PoC verification

Before fixes:
- `/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/docs/defect_poc/poc_feature_parity.py`: exit 1 (`BR-06`, `BR-07`).
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_runtime_defects.py`: exit 1 (`BR-01`, `BR-02`, `BR-03`, `BR-04`, `BR-05`, `BR-08`, `BR-09`).

After fixes:
- `poc_feature_parity.py`: exit 0 (`FEATURE_NAMES`, `MODE_FEATURE_NAMES`, `BR-06`, `BR-07` pass).
- `poc_runtime_defects.py`: exit 0 (`BR-01`, `BR-02`, `BR-03`, `BR-04`, `BR-05`, `BR-08`, `BR-09`, `D3`, `BR-10`, `BR-11`, `BR-12` all pass).

## Test counts

Measured on 2026-12-24 using `/home/dev/src/KrunkRust/target` (`/dev/loop2` mounted at `/`, 32G free; direct `/dev/loop2/krunk-bots-target` failed with `Permission denied`):

- `cargo test --manifest-path /home/dev/src/KrunkRust/Cargo.toml -p kr-bots`: `19 passed; 0 failed` (`3` unit in `humanize::tests`, `5` in `krbot2_tests`, `11` in `policy_tests`; baseline was `16/16`).
- `cargo test --manifest-path /home/dev/src/KrunkRust/Cargo.toml -p kr-server simbots`: `22 passed; 0 failed` (baseline was `16/16`, wave 1 was `18/18`).
- `cargo test --manifest-path /home/dev/src/KrunkRust/Cargo.toml -p kr-server bot_nn`: `7 passed; 0 failed` (baseline was `3/3`).

## CAP-11 note

`simbots.rs` emits none of the `CAP-11` fields (`dropped_samples`, `input_seq`, `t_ms`, `crypto_verified`, `session_nonce`); it only increments `player.last_input_seq.wrapping_add(1)` for `PlayerInputStep.seq`.

## K/D re-benchmark note

The Combat Validation Seat (`harness`) should rerun the `simbots_pro_nn` and `simbots_casual_nn` matchups now that `BR-01`, `D3`, and `BR-10` are fixed. No K/D delta is reported here because this seat did not run the multi-round `harness` binary.
