# Human aim reference and calibration bridge

Date: 2026-12-24
Scope: `krunkbots` human aim extraction, empirical reference distributions, and bot aim parameter calibration for `KrunkNative` (C11) and `KrunkRust` (Rust).

## Summary of available shards

As of 2026-12-24 08:01 UTC, both `/var/tmp/krunk-data/raw/` and `edge:/var/log/krunk-human-trace-v10/shards/` contain the same 33 pre-fix shards (`c11_v10_bridge_pre_fix`, timestamps 06:52 to 07:23 UTC). The hardened signed `v10_bridge` binary (`sha256: 3962523b0a9f97c3b1a866b1eb2dece3b8942c93f69cc8c85c7e369bb4a87439`, MainPID `1734930`, health `127.0.0.1:8085/health` returning `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}`) became active at 2026-12-24 07:54:12 UTC and has produced 0 new signed shards so far.

Upload manifest: `/var/tmp/krunk-data/manifest/upload_manifest.jsonl` (`sha256: 4259cb92e3a8f7514d078954510d545d8fb00398086d5450897b6b3b7d04416c`, `expected_reference_sha256: 91b3c0fab2aedd04`).

| Verdict | Shards | Raw rows | Bytes | Notes |
| --- | --- | --- | --- | --- |
| `accepted_strict` | 0 | 0 | 0 | No post-07:54:12 UTC signed shards exist yet |
| `accepted_structural` | 21 | 159 | 124,470 | Valid structure, unique `input_seq`, unattested human claim |
| `quarantined` | 12 | 18,544 | 14,673,751 | `CAP-04` `duplicate_input_seq` |
| Total | 33 | 18,703 | 14,798,221 | 0 non-finite `yaw`/`pitch`/`aim_val` values |

Telemetry gaps present across all 33 shards:
- `nearest_enemy`: 0 of 18,703 rows populated.
- `damage_events` and `events`: 0 of 18,703 rows populated.
- `input_mask & 0x0040` (`shoot`): 6 ticks total (3 in `accepted_structural`, 3 in `quarantined`).
- `input_mask & 0x0080` (`scope`): 0 ticks total.
- `aim_val < 0.99` (partial or full ADS): 86 ticks total (55 in `accepted_structural`, 31 in `quarantined`).

## Reference JSON and SHA-256 pinning

- Harness human aim reference (clean `accepted_structural` only, provisional): `/home/dev/src/krunkbots/docs/human_aim_reference.json`
  - `sha256`: `e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3`
  - `reference_id`: `human_aim_v0_structural_prefix_unattested`
  - `provisional`: `true`
  - `accepted_strict_only`: `false`
- Diagnostic reference (all 33 shards including quarantined, staged off `/home/dev`): `/var/tmp/krunk-data/aim/human_aim_reference_all_diagnostic.json`
  - `sha256`: `598f7b9e6344accfcd03f122fe09474806880aa4849006cca015f94bad05092a`
- Existing skill gap reference for comparison: `/home/dev/src/krunkbots/docs/skill_gap.json`
  - `sha256`: `2edb580421d5bdc8c2a51cdaee6ae9275f2c107188dc28d9e46ea0b9f75a8c3b`

Once signed shards land from `v10_bridge`, re-run with `--mode strict --hmac-key <keyfile>` to replace `human_aim_reference.json` with a non-provisional signed reference.

## Extractor and reference builder usage

Both scripts use Python stdlib only (no `numpy` required) and fall back cleanly when `compile_dataset.py` cannot be imported in a minimal interpreter.

```bash
# Strict mode: fails closed (exit 1) when 0 accepted_strict shards exist.
python3 /home/dev/src/krunkbots/python/human_aim_extractor.py \
  --shards-dir /var/tmp/krunk-data/raw \
  --manifest /var/tmp/krunk-data/manifest/upload_manifest.jsonl \
  --mode strict \
  --hmac-key /path/to/hmac.key \
  --output /var/tmp/krunk-data/aim/extracted_strict.json

# Structural mode: accepted_strict + accepted_structural (excludes quarantined).
python3 /home/dev/src/krunkbots/python/human_aim_extractor.py \
  --shards-dir /var/tmp/krunk-data/raw \
  --manifest /var/tmp/krunk-data/manifest/upload_manifest.jsonl \
  --mode structural \
  --output /var/tmp/krunk-data/aim/extracted_structural.json

# Build the pinned reference JSON.
python3 /home/dev/src/krunkbots/python/human_aim_reference.py \
  --extracted /var/tmp/krunk-data/aim/extracted_structural.json \
  --reference-id human_aim_v0_structural_prefix_unattested \
  --output /home/dev/src/krunkbots/docs/human_aim_reference.json
```

Raw extraction rules in `/home/dev/src/krunkbots/python/human_aim_extractor.py`:
- Raw finite-difference deltas only: wrapped `dyaw = atan2(sin(y1 - y0), cos(y1 - y0))`, `dpitch = p1 - p0`, no smoothing or interpolation.
- Any row with missing or non-finite `yaw`, `pitch`, `aim_val`, or `client_dt_ms <= 0` is dropped and counted in `dropped_nonfinite` instead of writing `0.0`.
- When `wall_dt_ms = t_ms[i] - t_ms[i-1]` is in `[1, 500]`, it is used as `step_dt_ms`; otherwise `client_dt_ms` is used for same-batch ticks.
- When `nearest_enemy` is absent, target-relative fields (`aim_error_rad`, `time_to_first_acquisition_ms`, `miss`) stay `null` instead of being fabricated.
- When `--hmac-key` is supplied, every line is verified with constant-time `hmac.compare_digest` against `row_sig`, and any mismatch or cross-match `session_nonce` replay quarantines the shard.

## Measured distributions (clean `accepted_structural`: 21 shards, 159 rows)

These values are recorded in `/home/dev/src/krunkbots/docs/human_aim_reference.json`. All 21 shards have `server_build = c11_v10_bridge_pre_fix` and `dropped_nonfinite = 0`.

| Distribution | Status | n | Mean (95% CI) | Median (95% bootstrap CI) | p25 / p50 / p75 / p90 / p95 / p99 / max |
| --- | --- | --- | --- | --- | --- |
| `angular_speed_rad_s_all` | measured | 138 | 0.009681 (0.004851, 0.014511) | 0.0 (0.0, 0.0) | 0.0 / 0.0 / 0.0 / 0.025424 / 0.098039 / 0.099275 / 0.1 |
| `angular_speed_rad_s_nonzero` | measured | 14 | 0.095429 (0.092936, 0.097923) | 0.098039 (0.092593, 0.098039) | 0.092593 / 0.098039 / 0.098039 / 0.099412 / 0.1 / 0.1 / 0.1 |
| `angular_speed_yaw_abs_rad_s_nonzero` | measured | 14 | 0.095429 (0.092936, 0.097923) | 0.098039 (0.092593, 0.098039) | 0.092593 / 0.098039 / 0.098039 / 0.099412 / 0.1 / 0.1 / 0.1 |
| `angular_speed_pitch_abs_rad_s_nonzero` | measured | 14 | 0.0 (0.0, 0.0) | 0.0 (0.0, 0.0) | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| `aim_val_ads` | measured | 159 | 0.654088 (0.579919, 0.728257) | 1.0 (1.0, 1.0) | 0.0 / 1.0 / 1.0 / 1.0 / 1.0 / 1.0 / 1.0 |
| `tracking_error_rad` | `insufficient_data_missing_nearest_enemy` | 0 | null | null | null |
| `flick_time_ms` | `insufficient_data_no_flick_bursts` | 0 | null | null | null |
| `reaction_latency_ms` | `insufficient_data_missing_nearest_enemy` | 0 | null | null | null |
| `overshoot_ratio` | `insufficient_data_no_flick_bursts` | 0 | null | null | null |
| `accuracy_vs_time_since_acquisition` | `insufficient_data_missing_target_and_hit_events` | 3 shots, 0 hits | null | null | null |
| `aim_error_vs_target_angular_velocity` | `insufficient_data_missing_nearest_enemy` | 0 | null | null | null |

## Diagnostic distributions (`all` mode: 33 shards, 18,703 rows, includes 12 quarantined shards)

These values are stored only in `/var/tmp/krunk-data/aim/human_aim_reference_all_diagnostic.json` and must NOT be used as a calibration target because 18,544 of 18,703 rows (99.15%) come from shards quarantined for `duplicate_input_seq`. Notice the `max = 224.285714 rad/s` and `p99 = 42.489581 rad/s` spikes caused by small `t_ms` gaps across yaw jumps in pre-fix batched input rows.

| Distribution | Status | n | Mean (95% CI) | Median (95% bootstrap CI) | p25 / p50 / p75 / p90 / p95 / p99 / max |
| --- | --- | --- | --- | --- | --- |
| `angular_speed_rad_s_all` | measured | 18,670 | 0.0473 (0.019696, 0.074905) | 0.0 (0.0, 0.0) | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.728869 / 224.285714 |
| `angular_speed_rad_s_nonzero` | measured | 424 | 2.082781 (0.88178, 3.283783) | 0.625 (0.555556, 0.687052) | 0.25 / 0.625 / 1.205143 / 2.3625 / 3.177604 / 42.489581 / 224.285714 |
| `angular_speed_yaw_abs_rad_s_nonzero` | measured | 424 | 1.941739 (0.739818, 3.143659) | 0.481707 (0.375, 0.555556) | 0.222222 / 0.481707 / 1.0 / 2.125 / 3.0 / 42.489581 / 224.285714 |
| `angular_speed_pitch_abs_rad_s_nonzero` | measured | 424 | 0.300249 (0.254117, 0.34638) | 0.04878 (0.0, 0.131579) | 0.0 / 0.04878 / 0.375 / 0.875 / 1.25 / 2.125 / 3.0 |
| `flick_time_ms` | measured | 9 | 68.555556 (35.918637, 101.192474) | 43.0 (41.0, 76.0) | 41.0 / 43.0 / 76.0 / 122.0 / 140.0 / 154.4 / 158.0 |
| `overshoot_ratio` | measured | 9 | 0.077416 (-0.040777, 0.195608) | 0.0 (0.0, 0.0) | 0.0 / 0.0 / 0.0 / 0.340312 / 0.351056 / 0.359651 / 0.3618 |
| `aim_val_ads` | measured | 18,703 | 0.995402 (0.994432, 0.996371) | 1.0 (1.0, 1.0) | 1.0 / 1.0 / 1.0 / 1.0 / 1.0 / 1.0 / 1.0 |

## Calibration bridge (human distribution to bot aim parameters)

### C11 bots (`KrunkNative`)

| Human distribution metric | Bot parameter | File and lines | Calibration mapping |
| --- | --- | --- | --- |
| `tracking_error_rad` (`p50` / `p90`) | `BotSenseProfile.aim_error_locked`, `aim_error` | `KrunkNative/shared/src/bot_sense.c:143-150`, `553-556` | Set `aim_error_locked = p50`, `aim_error = p90` once `nearest_enemy` is recorded |
| `reaction_latency_ms` (`p50`) | `BotSenseProfile.reaction_ms` | `KrunkNative/shared/src/bot_sense.c:143-150`, `584-585` | Set `reaction_ms = p50`; keep hot-switch factor `0.35f` until hot-switch samples exist |
| `aim_error_vs_target_angular_velocity` (slope) | angular speed error multiplier (currently `0.35f`) | `KrunkNative/shared/src/bot_sense.c:624-637` | Replace `0.35f` with OLS slope of normalized error vs target angular speed clamped to `[0, 3.0]` rad/s |
| `angular_speed_rad_s_nonzero` (`p50`, `p75`, `p95`) | `BotSenseProfile.track_rate` | `KrunkNative/shared/src/bot_sense.c:143-150` | Scale per-tier `track_rate` against nonzero speed quantiles |
| `accuracy_vs_time_since_acquisition` | `BotSenseProfile.aim_decay` | `KrunkNative/shared/src/bot_sense.c:553-556` | Fit exponential decay rate to error/hit-rate vs `lock_ms` |
| `overshoot_ratio` (`p50`) | `err_ease` time constant (currently `120.0f` ms) | `KrunkNative/shared/src/bot_sense.c:642-644` | Switch from overdamped ease to underdamped second-order response when `overshoot_ratio.p50 > 0.05` |
| `reaction_latency_ms` quartiles | `BotProfile` (`k_easy`..`k_max`) `reaction + attack_delay` | `KrunkNative/shared/src/bots.c:1592-1596`, `1789-1790` | Align reaction sums to human `reaction_latency_ms` quartiles |

### Rust bots (`KrunkRust`)

| Human distribution metric | Bot parameter | File and lines | Calibration mapping |
| --- | --- | --- | --- |
| `angular_speed_yaw_abs_rad_s_nonzero`, `pitch` | `MAX_AIM_YAW_RATE` (`7.5`), `MAX_AIM_PITCH_RATE` (`5.5`), `BotSkillProfile.aim_yaw_rate`, `aim_pitch_rate` | `KrunkRust/engine/kr-server/src/simbots.rs:50-52`, `244-245`, `278-336` | Map Novice=`p50`, Casual=`p75`, Skilled=`p90`, Pro=`p95` of clean nonzero speeds |
| `flick_time_ms`, `angular_speed_rad_s_nonzero` (`p99`/`p75`) | `FLICK_YAW_MULT` (`1.45`), `aim_curve_step()` | `KrunkRust/engine/kr-server/src/simbots.rs:54`, `1379-1391` | Set `FLICK_YAW_MULT = flick_peak_speed / steady_track_speed` |
| `tracking_error_rad` (`p50`) | `BotSkillProfile.aim_jitter_rad` | `KrunkRust/engine/kr-server/src/simbots.rs:246`, `280-337` | Replace hardcoded `0.14`/`0.075`/`0.03`/`0.0` with empirical tracking error quantiles |
| `reaction_latency_ms` (`p50`) | `BotSkillProfile.reaction_delay_s` | `KrunkRust/engine/kr-server/src/simbots.rs:247`, `281-338` | Replace hardcoded `0.45`/`0.28`/`0.16`/`0.08` s with `reaction_latency_ms` quartiles / `1000.0` |

Do NOT update any numeric bot parameter in `bot_sense.c`, `bots.c`, or `simbots.rs` from these 33 pre-fix shards. Wait for signed `v10_bridge` shards that also carry `nearest_enemy` and `damage_events`.

## Verification and negative tests

1. `human_aim_extractor.py --mode strict` on `/var/tmp/krunk-data/raw/` exited `1` with `error: no accepted_strict human aim samples available` (`scanned=33 included=0 verdicts={'accepted_strict': 0, 'accepted_structural': 21, 'quarantined': 12} samples=0`).
2. `human_aim_extractor.py --mode structural` exited `0`, extracted `21` shards / `159` samples / `0` dropped non-finite values, and produced `/home/dev/src/krunkbots/docs/human_aim_reference.json` (`sha256: e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3`).
3. Adversarial synthetic self-test (temporary shard with 1 valid signed row, 1 signed row with `yaw=NaN`, 1 signed row with `pitch=inf`, and 1 unsigned forged row with `crypto_verified=true`): extractor reported `dropped_nonfinite=2`, `hmac_failures=1`, `samples_kept=1`, `verdict=quarantined (hmac_or_nonce_failure)`.
4. What could not be tested on real shards yet: `nearest_enemy`-based tracking error, reaction latency, accuracy-vs-acquisition, aim-error-vs-target-velocity, and live HMAC signature verification against real post-07:54:12 UTC shards (none exist on `edge` yet).

## Honest limit

Signed human shards are a strong behavioral signal, not cryptographic proof of human identity. The `Origin` header is spoofable by a non-browser WebSocket client, environment variables are forgeable by the process owner, there is no account binding, and `TRACE_MAX_TOTAL_BYTES` is per-process rather than an OS quota. A player who is unusually skilled will shift the empirical reference, so this reference is versioned, pinned by SHA-256, and re-measured as new signed cohorts arrive.
