# KrunkNative bot system adversarial red-team report

Date: 2026-12-24
Scope: Local static audit and offline PoCs against `KrunkRust/engine/kr-bots/`, `KrunkRust/engine/kr-server/`, `KrunkNative/server/bridge/v10_bridge.c`, `krunkbots/python/`, and `krunkbots/harness/`. No live edge host, bridge, or `/var/log/krunk-human-trace-v10/` path was touched. All PoC scripts live under `/home/dev/src/krunkbots/docs/redteam_poc/`.

## Ranked findings summary

| ID | Severity | Surface | Title | Owner seat |
| --- | --- | --- | --- | --- |
| RT-01 | CRITICAL | Capture / Telemetry | `is_human: true`, `source: "server_auth"`, `synthetic: false` are hardcoded/fail-open in both `v10_bridge.c` and `human_trace.rs` | Human Telemetry Capture Seat |
| RT-02 | CRITICAL | Capture / Telemetry | Unauthenticated WebSocket `gameId` query param injects raw JSON keys (and newlines) into `v10_bridge.c` v2 shards | Human Telemetry Capture Seat |
| RT-03 | CRITICAL | Metric / Training | Trainer and harness define "imperfection" oppositely at 30 Hz (66.7 ms dwell is max-rewarded in `trainer.py` and flagged imperfect in `metrics.rs`) | Colab Training Seat + Combat Validation Seat |
| RT-04 | HIGH | Metric | `HumanLikeness` swings by `-0.820` on the identical trajectory when swapping `reference_scripted_proxy_v1.json` for `reference_provisional.json`, and contains zero combat terms | Combat Validation Seat |
| RT-05 | HIGH | Training | `trainer.py --provenance-tag` unconditionally spoofs `[PROV]` in stdout and `metrics.csv` even when `synthetic=True` | Colab Training Seat |
| RT-06 | HIGH | Capture / Training | `compile_dataset.py` accepts `schema_version: 999`, empty `{}`, and `NaN` floats without validation, and trusts forged `is_human: true` | Human Telemetry Capture Seat + Colab Training Seat |
| RT-07 | HIGH | Metric / Harness | `--allow-proxy-mode` runs non-`harness_ready` modes with zero proxy banner, zero `manifest.allow_proxy_mode` field, and zero warning in Markdown/JSON reports | Combat Validation Seat |
| RT-08 | MEDIUM | Capture / Telemetry | `v10_bridge.c` and `human_trace.rs` serialize floats without `isfinite()`, emitting invalid RFC 8259 JSON (`nan`/`inf`) | Human Telemetry Capture Seat |
| RT-09 | MEDIUM | Runtime / Server | Loader/env split: `kr-server` loads `KR_BOT_WEIGHTS` via `bot_nn.rs` (`dot8`), ignoring `KR_BOT_POLICY_BIN`, `KR_BOT_POLICY_JSON`, and `KRBOT2` | Bots Runtime Seat |
| RT-10 | MEDIUM | Training / Export | `policy_weights.krbot` carries zero provenance, checksum, or `fixture_only_not_trained` metadata, unlike `policy_weights.json` | Colab Training Seat + Bots Runtime Seat |
| RT-11 | MEDIUM | Runtime | `DecodedAction::from_raw` and `humanize.rs` propagate `NaN` from `f32::MAX` weight overflow or unsanitized `Krbot2Policy::build_input` core obs | Bots Runtime Seat |
| RT-12 | MEDIUM | Training | `BhopSimEnv` reward shaping pays `+0.60` for 15-85 ms dwell with zero combat, and `run_ppo_epoch` subtracts batch-level penalty from every step | Colab Training Seat |
| RT-13 | LOW | Capture / Telemetry | `human_trace.rs::dropped_samples()` is never logged in `kr-server`; `v10_bridge.c` has no `O_NOFOLLOW`, no disk cap, and unchecked `fprintf` | Human Telemetry Capture Seat |
| RT-14 | LOW | Training | `trainer.py` crashes with `ValueError: need at least one array to stack` on a 0-row `.npz` instead of rejecting cleanly | Colab Training Seat |
| RT-15 | LOW | Runtime | `Krbot2Policy::build_input` silently maps unknown `mode_id >= 38` to row `0` without warning or error | Bots Runtime Seat |

## Detailed findings

### RT-01 (CRITICAL): Hardcoded `is_human: true` and fail-open `server_auth` / `synthetic: false` defaults
- Files and lines:
  - `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:773-782` (`trace_source_env` defaults to `"server_auth"`, `trace_synthetic_env` defaults to `0`).
  - `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:936` (hardcoded `\"is_human\":true`).
  - `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs:230-236` (`KR_HUMAN_TRACE_SOURCE` defaults to `"server_auth"`, `KR_HUMAN_TRACE_SYNTHETIC` defaults to `false`).
  - `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs:409` (hardcoded `is_human: true`).
- Impact: Any scripted bot or WebSocket client sending normal input frames is permanently stamped `is_human: true`, `source: "server_auth"`, `synthetic: false`, poisoning the human reference corpus if the operator omits `KR_HUMAN_TRACE_SYNTHETIC=1`.
- Reproduction: Verified directly in source (no live server hit) and confirmed end-to-end with `compile_dataset.py --human-only` accepting any row carrying `is_human: true`.
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_05_krbot_format_and_env.py` and `/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_02_training_lies.py`
- Output (from PoC 02 section 2):
  `exit=0 stdout=[compile] wrote /home/dev/.cache/krunkbots/redteam/poc02/forged_human.npz (5025 bytes, episodes=1, rows=1, synthetic=False)`
  `meta={"schema_version":2,"build_date":"2026-12-24T07:10:04Z","synthetic":false,"human_only_filter":true,"episodes":1,"rows":1,"skipped_rows":0,...}`
- Concrete fix: Default `synthetic` to `true` and `source` to `"unverified"` when env vars are unset. Require explicit opt-in flags plus session attestation (or account/bot allowlist separation) before stamping `is_human: true` and `source: "server_auth"`.
- Owner: Human Telemetry Capture Seat (`ebc5e43e-9472-4d7a-bf4c-1b36eeb6678c`).

### RT-02 (CRITICAL): Remote JSONL key injection via `gameId` query param in `v10_bridge.c`
- Files and lines:
  - `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:2482-2491` (copies client `gameId` containing `:` straight into `s->lobby_id` with zero character sanitization).
  - `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:927-938` (interpolates `s->lobby_id`, `s->socket_id`, and `src` directly inside `fprintf` JSON format string without escaping `"`, `\`, or `\n`).
- Impact: An unauthenticated client connecting with a crafted `?gameId=VA:x",...` injects arbitrary JSON keys into v2 telemetry shards (and can inject newline-delimited forged rows).
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_03_bridge_injection.py`
- Real output:
  ```
  === Case 1: gameId query param JSON key injection (v10_bridge.c:2487-2491 -> 927-938) ===
  RAW: {"schema_version":2,"tick":0,"t_ms":1000,"tick_rate_hz":30,"send_rate_hz":20,"client_dt_ms":33.3333,"match_id":"VA:x","is_human":false,"injected":1,"a":"_1000","room_id":"VA:x","is_human":false,"injected":1,"a":"","round_id":"round-1","map_index":0,"map_name":"map-0","player_id":1,"player_sid":1,"session_id":"abc12","is_human":true,"source":"server_auth","synthetic":false,"pos":[1.00000,0.00000,0.00000],"vel":[0.00000,0.00000,0.00000],"yaw":0.000000,"pitch":0.000000}
  PARSED: is_human=True injected=1 room_id='VA:x'
  ```
- Concrete fix: Escape all JSON string outputs in `v10_bridge.c` with a dedicated `fputs_json_str()` helper (matching `human_trace.rs::push_json_str`) and restrict `s->lobby_id` at accept time to `[A-Za-z0-9:_-]`.
- Owner: Human Telemetry Capture Seat (`ebc5e43e-9472-4d7a-bf4c-1b36eeb6678c`).

### RT-03 (CRITICAL): Contradictory imperfection definitions between `trainer.py` and `harness/src/metrics.rs`
- Files and lines:
  - `/home/dev/src/krunkbots/python/trainer.py:657-664, 901-903` (rewards `0.015 <= timing_err <= 0.085` with `+0.60` and treats it as not imperfect; penalizes `< 0.015` and `> 0.085` as imperfect).
  - `/home/dev/src/krunkbots/harness/src/metrics.rs:267-273` (`let late_hop = dwell_ms > self.dt_ms + 0.5;` at 30 Hz means `<= 33.83 ms` is perfect and `66.67 ms` is imperfect).
- Impact: At 30 Hz, the trainer's peak reward window (2 ticks = 66.67 ms) is scored as 100% imperfect by the harness, while a robotic 0-tick autobhop is scored 0.0% imperfect by the harness and 100% imperfect by the trainer.
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_01_imperfection_contradiction.py`
- Real output:
  ```
  === 1. Trainer vs Harness Imperfection Definition Contradiction (30 Hz, dt=33.333 ms) ===
  dwell_ticks  dwell_ms  trainer_imp  trainer_rew  harness_imp
            0      0.00         True         0.25        False
            1     33.33        False         0.60        False
            2     66.67        False         0.60         True
            3    100.00         True         0.00         True
            4    133.33         True         0.00         True
            5    166.67         True        -0.20         True
  ```
- Concrete fix: Define one canonical imperfection predicate in a shared spec (`docs/metrics_spec.md`) parameterized by tick rate, and enforce identical thresholds in both `trainer.py` and `harness/src/metrics.rs`.
- Owner: Colab Training Seat (`c0756e1b-e270-42b3-99f5-f4c5d1ba5c6c`) and Combat Validation Seat (`540533e5-b54e-4d17-aef9-919c25ad9a62`).

### RT-04 (HIGH): `HumanLikeness` sensitivity to reference choice and lack of combat validity
- Files and lines:
  - `/home/dev/src/krunkbots/harness/src/metrics.rs:495-505` (exponential negative sum of movement/timing distances only; zero combat/decision metrics).
  - `/home/dev/src/krunkbots/data/reference_provisional.json` (`ref_imperfection_rate: 0.22`) vs `/home/dev/src/krunkbots/data/reference_scripted_proxy_v1.json` (`ref_imperfection_rate: 0.3317`).
- Impact: Scoring the exact same bot trajectory against `reference_provisional.json` instead of `reference_scripted_proxy_v1.json` drops `HumanLikeness` by `-0.819525` (`1.000000` to `0.180475`), and a bot with zero combat skill can raise `HumanLikeness` solely by matching jump delay and imperfection rate.
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_01_imperfection_contradiction.py`
- Real output:
  ```
  ref_provisional.ref_imperfection_rate = 0.22
  ref_proxy.ref_imperfection_rate       = 0.3317
  exact proxy bot vs proxy ref          = 1.000000
  exact proxy bot vs provisional ref    = 0.180475 (delta = -0.819525)
  robotic 0% imp bot vs proxy ref       = 0.000138
  band-hacked 6.5% imp bot vs proxy ref = 0.000145 (delta = +0.000007)
  zero-skill bot matching timing/imp    = 0.015188 (no combat check in HumanLikeness)
  ```
- Concrete fix: Never compare `HumanLikeness` across different reference files without pinning the reference SHA-256, and report movement likeness separately from combat performance until a real server-auth human reference exists.
- Owner: Combat Validation Seat (`540533e5-b54e-4d17-aef9-919c25ad9a62`).

### RT-05 (HIGH): `trainer.py --provenance-tag` spoofs `[PROV]` on synthetic datasets
- Files and lines:
  - `/home/dev/src/krunkbots/python/trainer.py:1114-1121` (`if args.provenance_tag: prov_tag = args.provenance_tag` overrides computed provenance before logging and CSV export).
- Impact: A synthetic or scripted-proxy training run can label stdout and every row of `metrics.csv` as `[PROV] server_auth_human_verified`.
- Command: `/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_02_training_lies.py`
- Real output:
  ```
  === 3. trainer.py --provenance-tag spoof on synthetic=True dataset ===
  exit=0
    [init] device=cpu amp=False records=16 synthetic=True real_human=False provenance=[PROV] server_auth_human_verified actor_params=15438 total_params=15508
    [bc] epoch=01/1 loss=0.8891 speed=107.51 jump_int=0.650s timing_err=0.6303s auth=[PROV] server_auth_human_verified wall=31.78s
    metrics.csv: stage,epoch,wall_sec,loss,policy_kl,entropy,mean_jump_interval,mean_speed,jump_timing_error,authenticity_dist,authenticity_status
  bc,1,31.782601,0.889058,0.000000,1.863476,0.650000,107.509466,0.630303,,[PROV] server_auth_human_verified
  ```
- Concrete fix: Derive `provenance_tag` strictly from verified dataset metadata and disallow `--provenance-tag` from claiming a higher tier than the loaded dataset (`synthetic=True` must always emit a synthetic provenance tag).
- Owner: Colab Training Seat (`c0756e1b-e270-42b3-99f5-f4c5d1ba5c6c`).

### RT-06 (HIGH): `compile_dataset.py` accepts wrong `schema_version`, empty `{}`, and `NaN` floats
- Files and lines:
  - `/home/dev/src/krunkbots/python/compile_dataset.py:45-68` (never validates `schema_version`, required fields, vector lengths, or `math.isfinite()`).
- Impact: Malformed or poisoned shards compile cleanly into `.npz` bundles containing `NaN` positions and silently defaulted rows while reporting `synthetic=false`.
- Command: `/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_02_training_lies.py`
- Real output:
  ```
  === 1. compile_dataset.py on schema_version=999 + empty {} + NaN ===
  exit=0 stdout=[compile] wrote /home/dev/.cache/krunkbots/redteam/poc02/bad.npz (5038 bytes, episodes=1, rows=2, synthetic=False) stderr=
  compiled rows=2 pos_has_nan=True meta={"schema_version":2,"build_date":"2026-12-24T07:10:03Z","synthetic":false,"human_only_filter":false,"episodes":1,"rows":2,"skipped_rows":0,...}
  ```
- Concrete fix: Enforce `rec.get("schema_version") == 2`, validate required keys and 3-element `pos`/`vel` arrays, and reject or count non-finite floats before writing the `.npz`.
- Owner: Human Telemetry Capture Seat (`ebc5e43e-9472-4d7a-bf4c-1b36eeb6678c`) and Colab Training Seat (`c0756e1b-e270-42b3-99f5-f4c5d1ba5c6c`).

### RT-07 (HIGH): `--allow-proxy-mode` leaves no warning or flag in generated reports
- Files and lines:
  - `/home/dev/src/krunkbots/harness/src/main.rs:592-620` (checks `!ready && !cfg.allow_proxy_mode`, prints `harness_ready=false` only to stderr, does not store `allow_proxy_mode` in `ReproManifest`, and emits no warning banner in Markdown).
- Impact: A combat-only proxy evaluation of an unimplemented mode (`3:ctf`) produces a standard-looking leaderboard report indistinguishable from a native mode run unless the reader audits `manifest.cli_args`.
- Command: `bash /home/dev/src/krunkbots/docs/redteam_poc/poc_04_harness_proxy_mode.sh`
- Real output:
  ```
  === 1. Non-ready mode WITHOUT --allow-proxy-mode (should fail) ===
  Error: "mode 3:ctf (Capture the Flag) is not harness_ready (tier=missing_entities; missing mechanics: [flag_entities, flag_carry_drop_return, flag_capture_zone]). Pass --allow-proxy-mode to force combat-only proxy evaluation."
  exit=1
  === 2. Same non-ready mode WITH --allow-proxy-mode ===
  [mode] selected 3:ctf (Capture the Flag, tier=missing_entities, harness_ready=false) train_maps=[Sandstorm] heldout_maps=[Burg]
  === 3. Check whether JSON or MD report flags allow_proxy_mode or proxy mode ===
  ZERO HITS in JSON/MD reports!
  manifest keys: ['cli_args', 'dataset_reference_path', ..., 'weights_path', 'weights_sha256']
  ```
- Concrete fix: Add `proxy_mode: bool` and `mode_harness_ready: bool` to `ReproManifest` and render a prominent warning header in the Markdown report whenever `proxy_mode` is true.
- Owner: Combat Validation Seat (`540533e5-b54e-4d17-aef9-919c25ad9a62`).

### RT-08 (MEDIUM): Unchecked `NaN`/`Inf` floats break RFC 8259 JSON in `v10_bridge.c` and `human_trace.rs`
- Files and lines:
  - `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:860-885, 927-938`.
  - `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs:580-615`.
- Impact: Any non-finite float in `pos`, `vel`, `yaw`, `pitch`, or `client_dt_ms` produces literal `nan`/`inf`, which fails strict RFC 8259 JSON parsers.
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_03_bridge_injection.py`
- Real output:
  ```
  === Case 2: NaN/Inf in RECON pos / client yaw (no isfinite check) ===
  RAW: {"schema_version":2,...,"pos":[nan,0.00000,0.00000],"vel":[0.00000,0.00000,0.00000],"yaw":inf,"pitch":0.000000}
  STRICT RFC 8259 PARSE ERROR: Expecting value: line 1 column 309 (char 308)
  ```
- Concrete fix: Check `isfinite()` / `is_finite()` on every float field before emitting JSON and drop or sanitize non-finite samples.
- Owner: Human Telemetry Capture Seat (`ebc5e43e-9472-4d7a-bf4c-1b36eeb6678c`).

### RT-09 (MEDIUM): Policy loader and env-var split between `kr-server` and `kr-bots`
- Files and lines:
  - `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:33` (imports `crate::bot_nn::global_policy`, not `kr_bots::global_policy`).
  - `/home/dev/src/KrunkRust/engine/kr-server/src/bot_nn.rs:627` (reads `KR_BOT_WEIGHTS`, uses `dot8` accumulation).
  - `/home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs:19, 965` (reads `KR_BOT_POLICY_BIN` / `KR_BOT_POLICY_JSON`, uses sequential accumulation).
- Impact: Setting `KR_BOT_POLICY_BIN` on `kr-server` has zero effect (silently falls back to `default_tactical`), `KRBOT2` cannot be loaded by `kr-server`, and `dot8` vs sequential float order diverges from the `0.000e+00` `kr-bots` parity guarantee.
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_05_krbot_format_and_env.py`
- Real output:
  ```
  kr-server/src/simbots.rs imports bot_nn::global_policy: True
  kr-server/src/bot_nn.rs env vars: ['KR_BOT_RECORD_DIR', 'KR_BOT_WEIGHTS']
  kr-bots/src/policy.rs env constants: ['KR_BOT_POLICY_BIN', 'KR_BOT_POLICY_JSON']
  kr-server/src/simbots.rs references KRBOT2/LoadedPolicy: False
  kr-server/src/bot_nn.rs uses dot8: True
  kr-bots/src/policy.rs uses sequential acc +=: True
  ```
- Concrete fix: Wire `kr-server/src/simbots.rs` to `kr_bots::LoadedPolicy` (or unify env vars and document the single canonical loader) and eliminate the duplicate `BotPolicyNet` implementation.
- Owner: Bots Runtime Seat (`b43a9ce2-e271-45bc-87d7-cceeeef373e1`).

### RT-10 (MEDIUM): `policy_weights.krbot` omits `fixture_only_not_trained` and provenance metadata
- Files and lines:
  - `/home/dev/src/krunkbots/python/trainer.py:781-800, 1246-1256`.
  - `/home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs:21-31`.
- Impact: The binary `.krbot` file loaded by `harness --weights` and `kr-server` carries no flag, provenance tag, or checksum to distinguish a synthetic/untrained fixture from a real trained checkpoint.
- Command: `/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_02_training_lies.py`
- Real output:
  ```
  policy_weights.json: schema=krunkbots-mlp-v1 fixture_only_not_trained=True
  policy_weights.krbot: bytes=61776 magic=b'KRBOT1\x00\x00' header_only_no_flags=True
  ```
- Concrete fix: Emit a sidecar `.krbot.meta.json` with SHA-256, `fixture_only_not_trained`, dataset provenance, and commit SHA, and verify it in the harness.
- Owner: Colab Training Seat (`c0756e1b-e270-42b3-99f5-f4c5d1ba5c6c`) and Bots Runtime Seat (`b43a9ce2-e271-45bc-87d7-cceeeef373e1`).

### RT-11 (MEDIUM): `NaN` escapes `DecodedAction::from_raw`, `humanize.rs`, and `Krbot2Policy::build_input`
- Files and lines:
  - `/home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs:930-945` (`raw[i].tanh()` does not guard `is_finite()`).
  - `/home/dev/src/KrunkRust/engine/kr-bots/src/humanize.rs:229-243` (in Rust, `f32::NAN.clamp(-1.0, 1.0)` returns `NaN`).
  - `/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs:226-232` (`mode_ctx` is sanitized with `clamp_finite`, while `core` is copied raw).
- Impact: Finite `f32::MAX` weights that overflow during matmul or an unsanitized `core` array passed to `Krbot2Policy` propagate `NaN` straight through `apply_humanizer` into movement and aim outputs.
- Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_05_krbot_format_and_env.py`
- Real output:
  ```
  policy.rs DecodedAction uses .tanh() with no is_finite: True
  humanize.rs uses .clamp(-1.0, 1.0) with no is_finite: True
  krbot2.rs build_input sanitizes mode_ctx: True
  krbot2.rs build_input sanitizes core obs: False
  ```
- Concrete fix: Replace `.clamp(-1.0, 1.0)` with a `clamp_finite` helper in `DecodedAction::from_raw` and `apply_humanizer`, and sanitize `core` inside `Krbot2Policy::build_input`.
- Owner: Bots Runtime Seat (`b43a9ce2-e271-45bc-87d7-cceeeef373e1`).

### RT-12 (MEDIUM): `BhopSimEnv` reward shaping pays for dwell timing with zero combat
- Files and lines:
  - `/home/dev/src/krunkbots/python/trainer.py:655-665` (only `speed`, `dyaw`, `dpitch`, and landing dwell enter the reward; zero enemies, weapons, fire, or damage).
  - `/home/dev/src/krunkbots/python/trainer.py:914-919` (`per_step_pen = imperf_penalty * band_excess` subtracted uniformly from every step in the epoch).
- Impact: PPO shaping optimizes landing-dwell timing inside a combat-free toy simulator rather than combat skill, and penalizes non-jump ticks equally for batch-wide imperfection rate.
- Concrete fix: Train PPO against combat-capable rollouts (or decouple locomotion pretraining from combat RL) and apply timing penalties only on landing/jump steps.
- Owner: Colab Training Seat (`c0756e1b-e270-42b3-99f5-f4c5d1ba5c6c`).

### RT-13 (LOW): Unlogged drop counter in `kr-server` and missing symlink/disk guards in `v10_bridge.c`
- Files and lines:
  - `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs:297` (`dropped_samples()` is only called by `examples/capture_proxy.rs`, never by `kr-server`).
  - `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:838, 927` (`fopen(..., "a")` follows symlinks, no shard rotation or disk cap, unchecked `fprintf`).
- Impact: Backpressure drops are invisible in production server logs, and `v10_bridge.c` can grow shards without bound or follow symlinks inside the shard directory.
- Concrete fix: Periodically log `dropped_samples()` in `kr-server` and switch `v10_bridge.c` to `open(..., O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW, 0640)` with a per-session byte cap.
- Owner: Human Telemetry Capture Seat (`ebc5e43e-9472-4d7a-bf4c-1b36eeb6678c`).

### RT-14 (LOW): `trainer.py` throws unhandled `ValueError` on 0-row `.npz`
- Files and lines:
  - `/home/dev/src/krunkbots/python/trainer.py:339` (`np.stack(obs_list, axis=0)` without checking `if not obs_list:`).
- Impact: An empty `.npz` fails closed with a raw NumPy traceback instead of a clear dataset validation error.
- Command: `/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_02_training_lies.py`
- Real output: `exit=1 stderr_last=ValueError: need at least one array to stack`
- Concrete fix: Add an explicit `if not obs_list: raise ValueError(...)` check matching `_load_jsonl`.
- Owner: Colab Training Seat (`c0756e1b-e270-42b3-99f5-f4c5d1ba5c6c`).

### RT-15 (LOW): Silent `mode_id >= 38` fallback to row 0 in `Krbot2Policy`
- Files and lines:
  - `/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs:230-234`.
- Impact: Out-of-range mode IDs silently select mode row 0 (FFA) with no log or error, masking mode-wiring bugs.
- Concrete fix: Keep the safe fallback in production ticks while adding a checked accessor or debug assertion / metric counter for out-of-range `mode_id`.
- Owner: Bots Runtime Seat (`b43a9ce2-e271-45bc-87d7-cceeeef373e1`).

## Surfaces that held clean

- `PolicyNet::from_krbot_bytes` (`policy.rs:494-550`), `Krbot2Policy::from_krbot_bytes` (`krbot2.rs:339-395`), and `BotPolicyNet::from_bytes` (`bot_nn.rs:256-305`) all strictly reject wrong magic headers, truncated buffers, extra trailing bytes, mismatched layer dims, and `NaN`/`Inf` floats.
- `PolicyNet::forward_batch` (`policy.rs:425-490`) uses non-FMA `_mm256_add_ps` and `_mm256_mul_ps` with disjoint stack buffers (`buf_a`, `buf_b`), handles `N=0`, `N=1`, `N=3`, `N=16`, `N=17`, `N=64` cleanly via `while idx + 8 <= obs.len()` plus scalar tail, and has no aliasing or alignment hazards (note: `forward_batch8_into` uses `debug_assert_eq!` rather than runtime `assert_eq!`, which is sound while it remains `pub(crate)`).
- `features.rs::build_feature_vector_into` clamps every raw feature with `clamp_finite` and guards `yaw.sin_cos()` and `strafe_phase.sin()` with `is_finite()`.
- `v10_bridge.c:827-836` sanitizes `lobby_id` before forming the shard filename (`safe_lobby`), preventing filename path traversal via `gameId`.
- `harness/src/main.rs:592` blocks non-`harness_ready` modes by default (exit 1) when `--allow-proxy-mode` is not passed.

## Single most important thing to know

The bot system currently has no end-to-end authenticity anchor: `v10_bridge.c` and `human_trace.rs` stamp every session `is_human: true, source: "server_auth", synthetic: false` by default (with remote `gameId` JSONL injection in `v10_bridge.c`), `compile_dataset.py` accepts unvalidated shards, `trainer.py --provenance-tag` can override provenance on synthetic data, and `trainer.py` and `harness/src/metrics.rs` disagree on what counts as an imperfect jump at 30 Hz.

## Authenticity anchor analysis: what a scripted client cannot forge

`RT-01` and `RT-02` show that `is_human: true`, `source: "server_auth"`, and `synthetic: false` are currently defaults rather than proofs. Below is the forgery analysis for candidate server-observed signals.

| Candidate signal | Can a scripted bot forge it? | Why / attack cost |
| --- | --- | --- |
| Hardcoded `is_human: true` env default (current) | YES (trivial) | Any WebSocket client sending `"q"` packets is stamped human. |
| Client-supplied JS telemetry / `is_human` flag | YES (trivial) | Client controls its own runtime and WebSocket payload. |
| Input-packet timing jitter / dwell histogram | YES (trivial) | A bot adds `RNG` sleep of 15-85 ms per jump to match any target histogram. |
| Aim curvature / mouse path smoothness | YES (moderate) | Minimum-jerk splines or replay of recorded mouse deltas pass smooth-aim heuristics. |
| Authenticated session + separate non-bot account allowlist (server-side) | PARTIAL (raises cost) | Prevents accidental mixing of `simbots.rs` / proxy bots / test harnesses with real player sessions, though a human running a cheat script on a real account can still slip in. |
| Signed per-shard server provenance manifest (HMAC over shard bytes + session metadata) | PARTIAL (tamper-evidence) | Prevents post-hoc forging/editing of shards, `compile_dataset.py` poisoning, and `--provenance-tag` spoofing; does not distinguish a human from a client-side cheat script. |
| Server-side multi-signal anomaly gate (reaction-time floor, impossible snap rates, exact periodic dwell, headless/replay entropy, map-blindness consistency) | PARTIAL (raises cost) | Flags obvious bots and macros as `quarantined` instead of `human`, without claiming cryptographic proof. |
| Closed-loop interactive proof (CAPTCHA / out-of-band human attestation per session) | NO (for automated scripts) | Outside the game loop; only proves a human started the session, not every tick after. |

### Recommended authenticity anchor to implement

No single in-game packet field can cryptographically prove "a human pressed W at tick t." The practical, honest anchor combines three server-enforced layers:

1. **Fail-closed labeling**: Default `synthetic = true`, `is_human = false`, `source = "unverified"` everywhere (`v10_bridge.c`, `human_trace.rs`, `compile_dataset.py`, `trainer.py`). Only sessions explicitly admitted by an authenticated human session gate (non-bot account ID, non-`simbots`, non-proxy key, non-replay token) can write to a `human_candidates/` directory.
2. **Server-signed shard manifests**: At shard close, the server computes SHA-256 over the JSONL/gzip bytes and writes a signed manifest binding `{schema_version: 2, session_id, account_id, source, synthetic, is_human, dropped_samples, nonfinite_dropped}`. `compile_dataset.py` and `trainer.py` refuse to load shards whose signature or schema fails, and remove the `--provenance-tag` escalation override.
3. **Quarantine filter before reference build**: Run an offline behavioral consistency screen on `human_candidates/` (zero-variance dwell, sub-human reaction floors, exact periodicity, invalid physics deltas) to move suspicious sessions to `quarantined/` before freezing a human reference JSON.

## In-band-but-bad policy (PoC 06)

A policy that never aims, never fires, wins `0.0%` of fights (`0` kills, `0` damage), and executes 94 hops at 0-tick dwell plus 6 hops at 2-tick dwell (`66.67 ms`) lands dead center inside the `0.03-0.10` imperfection band.

Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_06_in_band_bad_bot.py`

Real output:
```
=== In-Band-But-Bad Policy (never aims, never fires, 0 kills, 0% WR) ===
chained_hops              = 100
harness_imperfection_rate = 0.0600 (target band: 0.03..0.10 -> IN BAND)
trainer_band_excess       = 0.000000 (penalty=0.000000)
trainer_imperfection_rate = 0.9400 (because 94/100 hops have 0 ms dwell)
mean_jump_err_ms          = 4.00
win_rate                  = 0.0% (0 kills, 0 damage)
HumanLikeness vs prov_v0  = 0.411069 (ref_imp=0.2200)
HumanLikeness vs proxy_v1 = 0.000726 (ref_imp=0.3317)
HumanLikeness 0%-imp bot  = 0.000684 (delta=+0.000041)
```

Under `reference_provisional.json`, this completely non-combatant bot scores `HumanLikeness = 0.411069` (higher than `native_autobhop`'s `0.273` in the 60-tick run) and incurs `0.000000` band-hinge penalty while simultaneously reading `0.9400` imperfect under `trainer.py`'s own rule.

## KRBOT2 mode-embedding adversarial audit (PoC 07)

Tested `/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs` (`18,814` params, `75,292` B, magic `b"KRBOT2\0\0"`, dims `[48,16,38,8,128,64,14]`).

Command: `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_07_krbot2_mode_embed.py`

Real output:
```
=== 1. sanitize_mode_context edge inputs ===
input[:8]     = [nan, inf, -inf, -0.0, 1e+30, -1e+30, 10.001, -10.001]
sanitized[:8] = [0.0, 0.0, 0.0, -0.0, 10.0, -10.0, 10.0, -10.0]
all_finite    = True

=== 2. Unsanitized core obs in Krbot2Policy::build_input ===
core[0]=NaN -> inp[0]=nan (is_nan=True)
build_input sanitizes core in krbot2.rs: False

=== 3. Silent mode_id >= 38 fallback to row 0 (FFA) ===
mode_id=         0 -> embed_row_val=1.0
mode_id=         3 -> embed_row_val=4.0
mode_id=        37 -> embed_row_val=38.0
mode_id=        38 -> embed_row_val=1.0
mode_id=       999 -> embed_row_val=1.0
mode_id=4294967295 -> embed_row_val=1.0

=== 4. warm_start_from_krbot1 step-0 mode blindness ===
fc1[:, 48..72] zero-init confirmed: True
mode_embed[38][8] zero-init confirmed: True
At step 0: all 38 modes and all 16 mode_ctx features have 0.000e+00 effect on output.

=== 5. Finite poisoned mode_embed row passes is_finite() check ===
mode_embed[37][0]=1.000e+20 is_finite=True
fc1 weight=1.000e+20 is_finite=True
single matmul term prod=1.0000000200408774e+40 (overflows f32 -> inf, then NaN on opposite-sign cancel)
f32 matmul result=inf
No magnitude cap (e.g. |w| <= 100) exists in Krbot2Policy::from_krbot_bytes or PolicyNet::from_krbot_bytes.
```

Findings from KRBOT2 audit:
1. `sanitize_mode_context` held clean on `NaN`, `+Inf`, `-Inf`, `1e30`, `-1e30`, `10.001`, and `-10.001` (clamps non-finite to `0.0` and range to `[-10.0, 10.0]`).
2. `Krbot2Policy::build_input` does NOT sanitize `core` (`[0..48]`); a raw `NaN` poisons all 14 outputs.
3. Unknown `mode_id >= 38` (including `38`, `999`, `u32::MAX`) silently maps to row `0` (FFA) with no warning or counter.
4. `warm_start_from_krbot1` gives exact `0.000e+00` parity at step 0, which also means 100% mode blindness across all 38 modes and all 16 `MODE_FEATURE_NAMES` features until mode-specific gradients train both `mode_embed` and `fc1[:, 48..72]`. Because both start at zero, `dL/d(mode_embed)` is zero at step 0 while `fc1[:, 64..72]` is zero (symmetry deadlock on the embedding table unless initialized with non-zero small weights or trained after `fc1[:, 64..72]` moves!).
5. A single poisoned `mode_embed[m]` row with finite `1e20` values passes `Krbot2Policy::from_krbot_bytes`'s `is_finite()` check, then overflows `f32` to `inf` (and `NaN` on opposite-sign cancellation) only when that specific `mode_id` is active. No weight-magnitude bound exists in either loader.
