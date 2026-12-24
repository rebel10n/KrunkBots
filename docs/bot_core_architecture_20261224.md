# Shared Bot Core Architecture (`krunk.io` and `krunker.io`)

Date: 2026-12-24
Status: Proposed (design only; Rust FFI implementation not started)
C Header: `/home/dev/src/krunkbots/include/kr_bot_core.h`
Owner: Bot Core Architecture Seat (`arch-seat`)

## 1. Decision Summary

Master's own titles `krunk.io` and `krunker.io` will run per-title bots on:
- ONE shared policy, feature, humanizer, and reaction-latency core written in Rust.
- ONE stable C11 ABI (`kr_bot_core.h`) compiled as both `staticlib` and `cdylib`.
- ONE shared observation/action/weight schema (`KRBOT1`, with `KRBOT2` mode conditioning optional).
- ONE shared training, shard capture, evaluation, parity, and Google Drive pipeline.

Per-title differences (movement speed, jump/bhop rules, weapon table, map geometry source, mode set, and per-title trained weight files) sit behind a thin adapter trait on the Rust side and a plain `kr_bot_title_profile_t` struct on the C side.

### Why Rust Core + C ABI

1. Existing canonical code is already Rust: `/home/dev/src/KrunkRust/engine/kr-bots/` is zero-dependency pure Rust with exact `KRBOT1` and `KRBOT2` loaders, 48-feature builder, non-FMA scalar/unrolled/AVX2-batch8 inference, seeded humanizer, and AC-02 shifted log-normal reaction latency.
2. Zero FFI glue for C11 callers: `KrunkNative` (C11 server) and `/home/dev/src/krunkbots/c/kn_sleeper.c` (C11 headless client) can link `libkr_bot_ffi.a` or `libkr_bot_ffi.so` directly against `/home/dev/src/krunkbots/include/kr_bot_core.h`.
3. Eliminates drift across three parallel implementations: today `kr_bots` (Rust), `KrunkNative/shared/src/bot_policy.c` (C11), and `KrunkRust/engine/kr-server/src/bot_nn.rs` (Rust) each maintain duplicate constants, loaders, feature builders, and forward passes.
4. Safety and predictability: Rust enforces bounds checks, finite float validation, and `MAX_ABS_WEIGHT = 100.0` at load time; zero heap allocation per tick for canonical hidden widths `<= 256`; no GC pauses; deterministic `SeededRng` (`xorshift64*`).
5. Why not C11 core: `KrunkRust`, `krunkbots/harness`, and the collectors are Rust, and `kr_bots` already implements `KRBOT2`, AVX2 batch8, and AC-02 reaction latency. Rewriting those in C11 duplicates tested code and increases memory-safety risk (see `docs/defects_bot_memory_safety.md`).
6. Why not Python runtime: Python is reserved for offline training (`train_run11.py`, Colab bundles), shard compilation, and parity checks. Live servers and `kn_sleeper.c` cannot take a Python runtime dependency.

## 2. Current State Grounding (Three Existing Stacks)

1. `KrunkRust` (Rust, authoritative reference):
   - `/home/dev/src/KrunkRust/engine/kr-bots/Cargo.toml`: zero dependencies (`[dependencies]` empty).
   - `/home/dev/src/KrunkRust/engine/kr-bots/src/features.rs`: `OBS_DIM = 48`, `ACT_DIM = 14`, `FEATURE_NAMES`, `OUTPUT_NAMES`, normalization scales, `BotFeatures`, `build_feature_vector`, `build_feature_vector_into`.
   - `/home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs`: `KRBOT1` (`48 -> 128(relu) -> 64(relu) -> 14(identity)`, `15,438` params, `61,776` bytes), `DenseLayer::forward_into_scalar`, 4-neuron unrolled `forward_into`, 8-lane SoA `forward_batch8_into` (AVX2 non-FMA on x86_64), `forward_canonical_v1`, `DecodedAction`, JSON + binary loaders.
   - `/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs`: `KRBOT2` (`48 + 16 + 8 = 72 -> 128 -> 64 -> 14`, `38x8` mode embedding, `18,814` params, `75,292` bytes, `36`-byte header), `LoadedPolicy::{V1, V2}`, `GLOBAL_LOADED_POLICY` (`OnceLock<RwLock<...>>`), `unknown_mode_id_fallbacks`.
   - `/home/dev/src/KrunkRust/engine/kr-bots/src/humanize.rs`: `SeededRng` (`xorshift64*`), `ReactionLatencyConfig` (shifted log-normal, default `base_s = 0.130`, `log_mu = ln(0.085)`, `log_sigma = 0.32`, `min_s = 0.150`, `max_s = 0.420`, `reacquire_grace_s = 0.250`), `ReactionLatencyState`, `HumanizerConfig`, `HumanizerState`, `ActionContext`, `HumanizedDecision`, `apply_humanizer`.
   - `/home/dev/src/KrunkRust/engine/kr-server/src/bot_nn.rs`: duplicate `KRBOT1` constants (`OBS_DIM = 48`, `HIDDEN1 = 128`, `HIDDEN2 = 64`, `ACT_DIM = 14`, `TOTAL_PARAMS = 15,438`) plus `KRDEMO1` recorder (`248` bytes/frame).
   - `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs`: 3,719-line server bot loop, `BotSkillTier::{Novice, Casual, Skilled, Pro}`, `NavGraph` + A*, predictive 18-sample jump-arc sweep, `FLICK_YAW_MULT = 1.45`, `DAMAGE_REACT_YAW_MULT = 2.2`, `LOW_HP_RETREAT_RATIO = 0.35`, `LOW_AMMO_SAFE_RELOAD_RATIO = 0.25`, `DAMAGE_MEMORY_S = 2.5`, `LAST_SEEN_MEMORY_S = 5.0`.

2. `KrunkNative` (C11 server, read-only):
   - `/home/dev/src/KrunkNative/shared/include/bot_policy.h` and `/home/dev/src/KrunkNative/shared/src/bot_policy.c`: pure C11 port of `KRBOT1` (`#pragma STDC FP_CONTRACT OFF`, `BotPolicyFeatures`, `BotPolicyNet`, `g_bot_policy`, `bot_policy_load_bytes`, `bot_policy_load_file`, `bot_policy_build_features`, `bot_policy_build_perceived_features`, `bot_policy_forward`, `bot_policy_aim`). Disabled by default (`g_bot_policy.loaded == 0`).
   - `/home/dev/src/KrunkNative/shared/tests/bot_policy_test.c`: validates load failures, perceived-only threat isolation (never reads raw `Player.position` when absent from `sense->threats`), and forward pass.
   - Other C11 bot modules: `bot_sense.c`, `bot_move.c`, `bot_nav.c`, `bot_path.c`, `bot_path_net.c`, `bot_objective.c`, `bot_squad.c`, `bot_chat.c`, `bot_names.c`, `bots.c`, `server/src/bot_banter.c`.

3. `krunkbots` (Rust harness + C11 sleeper + Python training/pipeline):
   - `/home/dev/src/krunkbots/harness/Cargo.toml`: `krunkbots-harness` depending on `kr-server`, `kr-console`, `kr-bots` via path deps.
   - `/home/dev/src/krunkbots/harness/src/main.rs`: 1,866-line head-to-head eval harness (`burg, sandstorm, littletown` train; `subzero, undergrowth, freight` held-out; 30 Hz tick rate).
   - `/home/dev/src/krunkbots/harness/src/bin/collect_real_map_rollouts.rs`: DAgger collector matched to `simbots.rs`.
   - `/home/dev/src/krunkbots/harness/train_run11.py`: latest CPU DAgger trainer (`run11_combat_mastery`, `192,217` frames, 23.4 s, `54.2%` WR vs `cs2_proxy_hard`, `25.0%` vs `cs2_proxy_expert`, `PASS` parity at `0.000e+00` scalar error).
   - `/home/dev/src/krunkbots/c/kn_sleeper.c`: pure C11 headless sleeper client (1,518 lines, binary TCP lobby + HTTP CONNECT/WS modes, `--self-test`, JSONL shard output).
   - `/home/dev/src/krunkbots/python/sleeper_shard.py`: `HardenedShardWriter` (0750 dir, 0640 `O_CREAT|O_EXCL|O_NOFOLLOW`, 16 MiB/session, 256 MiB total, strict monotonic `t_ms`, finite-float rejection).
   - `/home/dev/src/krunkbots/python/verify_rust_parity.py`: Python-vs-Rust parity check (`<= 5.6e-8` tolerance).

## 3. Target Crate and Layer Layout

```text
Layer 4: Offline Training & Verification (Python + Rust binaries)
  krunkbots/harness/train_run*.py
  krunkbots/harness/src/bin/collect_real_map_rollouts.rs
  krunkbots/python/{sleeper_shard.py, verify_rust_parity.py, upload_dataset.py}

Layer 3: Title Engines & Clients (thin adapters only)
  KrunkRust/engine/kr-server/src/simbots.rs  (Rust, direct crate dep)
  KrunkNative/shared/src/bot_policy.c        (C11, links libkr_bot_ffi)
  krunkbots/c/kn_sleeper.c                   (C11, links libkr_bot_ffi)

Layer 2: Stable C ABI Boundary (zero game logic)
  kr-bot-ffi (crate-type = ["staticlib", "cdylib"])
  include/kr_bot_core.h

Layer 1: Shared Rust Bot Core (zero runtime deps)
  kr-bots (evolving into kr-bot-core, workspace crate in KrunkRust)
    features.rs   - 48-feature schema, scales, build_feature_vector
    policy.rs     - KRBOT1 loader, non-FMA scalar/unrolled/AVX2 batch8 forward
    krbot2.rs     - KRBOT2 mode-conditioned loader and forward
    humanize.rs   - SeededRng, AC-02 ReactionLatency, apply_humanizer
    profile.rs    - (new) TitleProfile, TitleAdapter trait, krunk/krunker defaults
    decision.rs   - (new) shared post-processing helpers (retreat, reload, flick clamp)
```

Design rule: `kr-bots` stays zero-dependency (`no serde`, `no tokio`, `no libc`). `kr-bot-ffi` wraps `kr-bots` with `#[no_mangle] extern "C"` shims and `catch_unwind`, keeping panic-safety and C pointer checks out of core math.

## 4. Per-Title Adapter Trait

Per-title differences are isolated behind a thin trait in Rust (`profile.rs`) and mirrored as a POD struct (`kr_bot_title_profile_t`) across the C ABI:

```rust
pub enum TitleId {
    Krunk,
    Krunker,
}

pub struct TitleProfile {
    pub title_id: TitleId,
    pub flags: u32, // bhop, slidehop, air_strafe, headshot_bias, jump_peek
    pub move_speed: f32,
    pub jump_velocity: f32,
    pub gravity: f32,
    pub air_accel: f32,
    pub air_decel: f32,
    pub climb_height: f32,
    pub slide_timer_max_s: f32,
    pub max_aim_yaw_rate: f32,
    pub max_aim_pitch_rate: f32,
    pub flick_yaw_mult: f32,
    pub damage_react_yaw_mult: f32,
    pub damage_memory_s: f32,
    pub low_hp_retreat_ratio: f32,
    pub low_ammo_reload_ratio: f32,
    pub weapon_count: u32,
    pub mode_count: u32,
}

pub trait TitleAdapter {
    fn profile(&self) -> &TitleProfile;
    fn weapon_class_norm(&self, weapon_id: i64) -> (f32, f32); // (class, range)
    fn sample_rays_8(&self, pos: [f32; 3], yaw: f32, max_dist: f32) -> [f32; 8];
    fn mode_context(&self, mode_id: u32) -> [f32; 16];
    fn default_weights_env(&self) -> &'static str;
}
```

What is per-title:
- `TitleProfile` constants (physics, jump/bhop rules, slide timer, aim rate caps).
- Weapon table lookup (`weapon_id -> (weapon_class, weapon_range)`).
- Map geometry source and raycast backend (`SpatialWorld` in `kr-server`, BSP/AABB in `KrunkNative`, wire snapshot approximations in `kn_sleeper.c`).
- Mode set and mode-to-id mapping (`mode_context` for `KRBOT2`).
- Trained weight artifact path (separate `policy_weights.krbot` per title, same binary schema).

What is shared:
- 48-element observation vector and normalization constants.
- 14-element action vector and `DecodedAction` decoding.
- `48 -> 128 -> 64 -> 14` MLP math (`KRBOT1`) and optional `72 -> 128 -> 64 -> 14` (`KRBOT2`).
- Human-likeness layer (`SeededRng`, skip-bhop window, slide forget, aim jitter, corner lag).
- AC-02 shifted log-normal reaction latency gate.
- Shard format, DAgger training script, parity harness, and Google Drive layout.

## 5. Shared Observation, Action, and Weight Contracts

### 5.1 Observation Vector (`OBS_DIM = 48`)

Exact order from `/home/dev/src/KrunkRust/engine/kr-bots/src/features.rs`:
- `[0..3]`: `self_pos_{x,y,z}` (`/ 100.0`, clamp `[-5, 5]`; zeroed in `train_run11.py`)
- `[3..6]`: `self_vel_{x,y,z}` (`/ 100.0`, clamp `[-3, 3]`)
- `[6]`: `self_speed` (`/ 120.0`, clamp `[0, 3]`)
- `[7..11]`: `on_ground`, `crouching`, `slide_timer / 0.35`, `can_slide`
- `[11..14]`: `ammo_ratio`, `hp_ratio`, `reload_active`
- `[14..17]`: `yaw_sin`, `yaw_cos`, `pitch / (pi/2)`
- `[17..29]`: `has_enemy`, `enemy_rel_pos` (`/ 100`), `enemy_rel_vel` (`/ 50`), `enemy_dist` (`/ 100`), `enemy_los`, `enemy_yaw_err` (`/ pi`), `enemy_pitch_err` (`/ (pi/2)`), `enemy_hp_ratio`
- `[29..37]`: `ray_0_fwd` through `ray_7_fwd_left` (clamp `[0, 1]`)
- `[37..41]`: `weapon_class / 15.0`, `weapon_range / 200.0`, `bhop_chain / 10.0`, `arc_clearance`
- `[41..48]`: `threat_yaw_err / pi`, `goal_dist / 100.0`, `(goal_yaw_err + 0.25 * next_turn_angle) / pi`, `stuck_ratio`, `behavior_code`, `air_time / 2.0`, `sin(strafe_phase)`

Non-finite inputs are replaced with `0.0` (`clamp_finite`).

### 5.2 Action Vector (`ACT_DIM = 14`)

`[0]` `move_z` (tanh), `[1]` `move_x` (tanh), `[2]` `jump` (sigmoid > 0.5), `[3]` `crouch` (sigmoid > 0.5), `[4]` `fire` (sigmoid > 0.5), `[5]` `aim_dyaw` (tanh), `[6]` `aim_dpitch` (tanh), `[7]` `reload` (sigmoid > 0.5), `[8]` `strafe_bias` (tanh), `[9..14]` reserved.

### 5.3 Weight Formats

- `KRBOT1` (default): magic `b"KRBOT1\0\0"`, 24-byte header (`[48, 128, 64, 14]` LE `u32`), `15,438` LE `f32` params, exact size `61,776` bytes. JSON schema: `"krunkbots-mlp-v1"`.
- `KRBOT2` (optional mode-conditioned): magic `b"KRBOT2\0\0"`, 36-byte header, `38x8` mode embedding (`304` params), `72 -> 128 -> 64 -> 14`, `18,814` LE `f32` params, exact size `75,292` bytes. JSON schema: `"krunkbots-mlp-v2"`.
- Load-time validation rejects wrong magic, wrong dimensions, truncated/oversized payload, non-finite floats, and `|w| > 100.0`.

## 6. C ABI Surface Summary

Full declaration: `/home/dev/src/krunkbots/include/kr_bot_core.h` (`KR_BOT_CORE_ABI_VERSION = 1`).

Groups:
1. Metadata and errors: `kr_bot_abi_version`, `kr_bot_status_str`, status codes `KR_BOT_OK (0)` and `KR_BOT_ERR_* (-1..-11)`.
2. Default initializers: `kr_bot_features_default`, `kr_bot_humanizer_cfg_default`, `kr_bot_reaction_cfg_default`, `kr_bot_title_profile_default`.
3. Policy lifecycle: `kr_bot_policy_load_krbot_bytes`, `kr_bot_policy_load_krbot_file`, `kr_bot_policy_load_json_str`, `kr_bot_policy_load_json_file`, `kr_bot_policy_info`, `kr_bot_policy_free`.
4. Features and inference: `kr_bot_build_features`, `kr_bot_policy_forward_v1`, `kr_bot_policy_forward_v1_scalar`, `kr_bot_policy_forward_v1_batch`, `kr_bot_policy_forward_v2`, `kr_bot_decode_action`.
5. Humanizer and AC-02 reaction latency: `kr_bot_humanizer_new`, `kr_bot_humanizer_reset_for_death`, `kr_bot_humanizer_free`, `kr_bot_reaction_update`, `kr_bot_apply_humanizer`.
6. Single-call tick helper: `kr_bot_step_v1`.
7. Diagnostics: `kr_bot_unknown_mode_id_fallbacks`, `kr_bot_reset_unknown_mode_id_fallbacks`.

Safety contracts:
- Immutable policy handle (`Send + Sync`), safe for lock-free concurrent inference.
- Mutable per-bot humanizer handle (one per bot, never shared unsynchronized).
- Booleans encoded as `int32_t` (0 = false, non-zero = true) to avoid C/Rust `bool` UB.
- `_Static_assert` checks lock `kr_bot_features_t`, `kr_bot_decoded_action_t`, `kr_bot_decision_t`, and model size constants.
- Every exported function must catch Rust panics and return `KR_BOT_ERR_PANIC`.

## 7. Shared Training, Shard, and Google Drive Pipeline

1. Collection:
   - Offline sim rollouts via `harness/src/bin/collect_real_map_rollouts.rs` (DAgger rounds with decaying teacher beta, e.g., `1.00 -> 0.65 -> 0.35 -> 0.15` in `run11_combat_mastery`).
   - Live/sleeper telemetry via `kn_sleeper.c` and Python `sleeper_collector.py` using `HardenedShardWriter` (`python/sleeper_shard.py`): mode `0750` dir, `0640` exclusive `O_CREAT|O_EXCL|O_NOFOLLOW`, 16 MiB/session cap, 256 MiB total cap, strict monotonic `t_ms`, unique `input_seq`, non-finite float rejection.
2. Training:
   - Shared CPU DAgger script (`harness/train_run11.py` baseline; title-specific config flags for weights/maps/teachers, identical `48 -> 128 -> 64 -> 14` exporter).
   - Exports both `policy_weights.json` (IEEE-754 full precision) and `policy_weights.krbot` (`61,776` bytes).
3. Storage (`rclone` to `gdrive:krunk-bots/`):
   - Shards: `gdrive:krunk-bots/shards/<source>_<YYYYMMDD>/` (never upload `peer_bot_registry.json`, mode `0600`).
   - Checkpoints: `gdrive:krunk-bots/checkpoints/<run_id>/` (`policy_weights.krbot`, `policy_weights.json`, `eval_n72.{json,md}`).
   - Verified with `rclone size` and `rclone check --one-way` (125 files, 75,161,184 bytes verified on 2026-12-24).

## 8. Parity Strategy (`0.000e+00` Guarantee)

1. Summation rule: Every forward pass (scalar, 4-neuron unrolled, AVX2 batch8, and C ABI) uses strict left-to-right IEEE-754 `f32` accumulation `acc = acc + w * x` with FMA disabled (`_mm256_add_ps` + `_mm256_mul_ps` in Rust; `#pragma STDC FP_CONTRACT OFF` in C11).
2. Gate 1 (Rust internal): `forward_batch8` vs `forward_scalar` and `forward` vs `forward_scalar` must report `0.000e+00` max abs error.
3. Gate 2 (C ABI vs Rust): New C test links `libkr_bot_ffi` and verifies `kr_bot_policy_forward_v1`, `kr_bot_policy_forward_v1_batch`, and `kr_bot_build_features` match Rust `kr_bots` with `0.000e+00` max abs error on `tests/fixtures/parity_vector.json` and `parity_weights.json`.
4. Gate 3 (Python vs Rust): `python/verify_rust_parity.py --weights <policy_weights.json>` must pass `scalar_f32_max_err = 0.000e+00` and `feature_max_err <= 5.6e-8` (observed `run11_combat_mastery`: `feature_max_err = 2.980e-08`, `scalar_f32_max_err = 0.000e+00`).
5. Gate 4 (Behavioral): `docs/defect_poc/poc_ac02_reaction_latency.py` must pass (`>= 150 ms` floor, stochastic variance; observed `233.3333 ms` median, `28.47 ms` std).
6. Perceived-state isolation: `bot_policy_aim` and any title adapter must feed only perceived `BotThreat` state, never raw enemy coordinates without LOS/memory.

## 9. Migration Order from Today's Three Stacks

Phase 0 (complete by this doc):
- Freeze `include/kr_bot_core.h` ABI v1 and parity rules.

Phase 1 (add `kr-bot-ffi` crate in `KrunkRust`, zero caller impact):
- Add `engine/kr-bot-ffi` (`staticlib` + `cdylib`) wrapping `kr-bots`.
- Add `profile.rs` (`TitleProfile` + `TitleAdapter`) to `kr-bots` with `krunk` and `krunker` defaults.
- Run C11 test harness against `libkr_bot_ffi.a` asserting `0.000e+00` parity vs `kr_bots` and `bot_policy.c`.

Phase 2 (deduplicate `KrunkRust` `kr-server::bot_nn`):
- Replace duplicate math in `engine/kr-server/src/bot_nn.rs` with direct calls into `kr_bots::{features, policy, krbot2}` (keeping `KRDEMO1` recorder in `bot_nn.rs`).
- Re-run `krunkbots-harness` (`n=72`) and `verify_rust_parity.py` to confirm zero regression.

Phase 3 (wire `KrunkNative` C11 server behind existing config flag):
- Replace `shared/src/bot_policy.c` implementation internals with calls to `kr_bot_*` from `libkr_bot_ffi.a` while keeping the `bot_policy.h` public API unchanged and OFF by default (`bot_policy_enabled = 0`).
- Cross-compile check via `holywisp ci` (`lint,build,test,cross:all`) for `linux-x64`, `linux-arm64`, `windows-x64`, `macos-x64`, `macos-arm64`.
- Rollback path: revert build flag to pure-C11 `bot_policy.c` until all 5 targets pass.

Phase 4 (wire `kn_sleeper.c` and unify training config):
- Optionally link `libkr_bot_ffi` into `kn_sleeper.c` for policy-driven sleeper probes (keeping `--self-test` standalone).
- Parameterize `train_run11.py` with `--title {krunk,krunker}` so both titles share one trainer and emit separate per-title `policy_weights.krbot` artifacts.

Phase 5 (remove duplicate C11 math):
- Once Phase 3 is green on CI and live-verified, retire the duplicate MLP/feature builder code in `shared/src/bot_policy.c` and leave only the thin `BotThreat -> kr_bot_features_t` adapter.

## 10. Non-Goals and Risks

Non-goals:
- Does not change live server defaults (`bot_policy_enabled` remains OFF until explicitly enabled).
- Does not merge title-specific physics engines, maps, or anti-cheat code.
- Does not add network or filesystem side effects to `kr-bots` core math beyond explicit file-load entry points.

Key risks:
- Cross-compilation toolchain for Rust `staticlib` across 5 `holywisp ci` targets (mitigated by Phase 3 build-flag fallback).
- Rust panic unwinding across C ABI (mitigated by mandatory `catch_unwind` at every `extern "C"` entry point).
- FMA re-association from compiler flags breaking `0.000e+00` parity (mitigated by explicit non-FMA intrinsics and CI parity test).
