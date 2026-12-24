# KrunkNative and KrunkRust capture path integrity defects (2026-12-24)

Scope: local-only audit and fixes on `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c`, `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs`, and `/home/dev/src/krunkbots/docs/redteam_poc/poc_03_bridge_injection.py`. Read-only findings are also reported for `/home/dev/src/krunkbots/python/build_reference_from_shards.py`, `/home/dev/src/krunkbots/python/compile_dataset.py`, and `/home/dev/src/krunkbots/harness/src/metrics.rs` (outside owned files for this wave).

No writes were made to `/var/log/krunk-human-trace-v10/`, no live servers were touched, and no deploys were run.

## Summary by severity

| Severity | Fixed in this wave | Open (outside owned files) | Total |
|---|---|---|---|
| Critical | 1 | 0 | 1 |
| High | 5 | 0 | 5 |
| Medium | 3 | 3 | 6 |
| Total | 9 | 3 | 12 |

## Findings table

| ID | Severity | File and line | Defect | PoC | Status |
|---|---|---|---|---|---|
| CAP-01 | High | `v10_bridge.c:1030-1042` | `human_proof` had no `session_nonce`, no `attestation_kind`, and no explicit `crypto_verified: false` flag. Any replayed proof could be copied onto synthetic rows. | `docs/defect_poc/poc_cap01_proof_forgery.py` | Fixed in writer (replayable until signed; see residual section) |
| CAP-02 | High | `v10_bridge.c:899-958` | `trace_open_if_needed` created dirs with `0755`, did not open `shards_dir` with `O_DIRECTORY \| O_NOFOLLOW`, used `open(..., O_APPEND)` instead of `openat(..., O_EXCL \| O_NOFOLLOW)`, and did not verify `fstat` regular file with `st_nlink == 1`. | `docs/defect_poc/poc_cap02_symlink_toctou.py` | Fixed |
| CAP-03 | High | `v10_bridge.c:878-901, 1015-1155` | No global byte cap across sessions (`TRACE_MAX_TOTAL_BYTES`), no sticky `trace_failed` flag after write/flush failure (next frame re-opened and appended), `dropped_samples` was not persisted into JSONL rows, and `trace_close_session` did not log `trace_dropped`. | `docs/defect_poc/poc_cap03_disk_and_dropped.py` | Fixed |
| CAP-04 | Medium | `v10_bridge.c:1031-1065` | `t_ms` was read once per batch from `CLOCK_REALTIME` with no monotonic clamp, and duplicate `input_seq` frames were written verbatim. | `docs/defect_poc/poc_cap04_timestamp_seq_nonfinite.py` | Fixed |
| CAP-05 | Medium | `v10_bridge.c:985-1002` | `trace_on_recon` substituted `0.0` via `trace_finite_or_zero` for non-finite `aim`, `crouch`, and `slide_ms` instead of dropping the packet. | `docs/defect_poc/poc_cap04_timestamp_seq_nonfinite.py` | Fixed |
| CAP-06 | Critical | `human_trace.rs:698-704` (pre-fix) | `human_proof.origin_verified` was hardcoded to `s.is_human`, which came solely from environment variables (`KR_HUMAN_TRACE_ALLOW_HUMAN=1`, `KR_HUMAN_TRACE_SYNTHETIC=false`, `KR_HUMAN_TRACE_SOURCE=server_auth`). No HTTP `Origin` check ever ran. | `docs/defect_poc/poc_cap01_proof_forgery.py` | Fixed (`origin_verified` defaults to `false`, `crypto_verified: false`, `attestation_kind: "env_only"`, 128-bit `session_nonce`) |
| CAP-07 | High | `human_trace.rs:545-553` (pre-fix) | `open_shard` called `File::create(path)`, which follows symlinks, truncates existing files, omits `O_EXCL`, and ignores `0640` permissions. `shards_dir` did not use `0o750`. | `docs/defect_poc/poc_cap02_symlink_toctou.py` | Fixed (`OpenOptions::create_new(true)`, `O_NOFOLLOW`, `0o640`, `is_file() && nlink() == 1`, `0o750` dir mode) |
| CAP-08 | High | `human_trace.rs:555-610` (pre-fix) | No `TRACE_MAX_SESSION_BYTES` cap, `write_all` and `flush` errors silently dropped rows without incrementing `dropped` or setting a sticky `round_failed` flag, `gzip` exit status was ignored, and `dropped_samples` was not persisted in shards. | `docs/defect_poc/poc_cap03_disk_and_dropped.py` | Fixed |
| CAP-09 | Medium | `human_trace.rs:396-405` (pre-fix) | `record_input_step` checked finiteness on `client_dt_ms`, `pos`, `vel`, `yaw`, `pitch` only; non-finite `crouch_val`, `slide_timer`, `aim_val`, `slowdown`, or `air_time` emitted invalid JSON. No `last_t_ms` clamp or `last_seen_input_seq` dedup. | `docs/defect_poc/poc_cap04_timestamp_seq_nonfinite.py` | Fixed |
| CAP-10 | Medium | `python/build_reference_from_shards.py:68-78` | Does not check `schema_version == 2`, `human_proof`, `dropped_samples`, or `isfinite` on floats. Counts a `schema_version: 99` row without `human_proof` as `real_human_rows`. | `docs/defect_poc/poc_cap05_consumer_gaps.py` | Open (outside owned files) |
| CAP-11 | Medium | `python/compile_dataset.py:138` | Does not inspect `dropped_samples`, does not deduplicate `input_seq`, does not check `t_ms` monotonicity, and `_is_verified_human` does not check `crypto_verified` or `session_nonce`. | `docs/defect_poc/poc_cap05_consumer_gaps.py` | Open (outside owned files) |
| CAP-12 | Medium | `harness/src/metrics.rs:520-526` | `MovementLikeness` (`d_total`) has zero combat terms (disclosed via `movement_likeness_includes_combat: false`). Score swings based solely on the chosen reference file (`jump_interval_ms_samples`, `strafe_angle_deg_samples`, `speed_curve_bins_1s_ups`, `ref_imperfection_rate`, `ref_jump_interval_error_ms`). | `docs/defect_poc/poc_cap05_consumer_gaps.py` | Open (by design until real human combat reference exists) |

## Evidence update: poc_03_bridge_injection.py

`/home/dev/src/krunkbots/docs/redteam_poc/poc_03_bridge_injection.py` previously embedded an inline copy of the pre-fix `v10_bridge.c` format string. It was rewritten on 2026-12-24 to extract `trace_is_safe_lobby_id`, `fputs_json_str`, `trace_finite_or_zero`, `trace_on_recon`, and `trace_on_input_frames` directly from `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c`, compile the extracted C11 functions into `/home/dev/.cache/krunkbots/redteam/poc03`, assert strict RFC 8259 JSON parsing and `gameId` rejection, and remove its scratch directory.

## What is still forgeable after these fixes

1. **HTTP `Origin` header spoofing in `v10_bridge.c`.** Any non-browser WebSocket client can send `Origin: https://krunk.io`. Because `v10_bridge.c` has no server-side cryptographic session token or signed client challenge, `origin_verified: true` proves only that the handshake included an allowed `Origin` header string (`attestation_kind: "origin_header_only"`, `crypto_verified: false`).
2. **Offline `human_proof` replay against `compile_dataset.py`.** `poc_cap01_proof_forgery.py` demonstrates that `compile_dataset._is_verified_human(forged_row)` returns `True` for a synthetic row carrying a copied `{"attested_env": true, "origin_verified": true}` object. Without an HMAC or Ed25519 signature over `(canonical_row_or_shard_sha256, session_nonce, started_ms, match_id, account_id)` verified against a server-held key outside the trace writer env, any local writer with filesystem access can manufacture a shard that passes `--human-only`.
3. **Environment-variable attestation.** Any operator or process able to set `KR_HUMAN_TRACE_ALLOW_HUMAN=1`, `KR_HUMAN_TRACE_SYNTHETIC=false`, and `KR_HUMAN_TRACE_SOURCE=server_auth` can activate `attested_env: true`.
4. **No account/identity binding in shards.** Neither `v10_bridge.c` nor `human_trace.rs` binds a shard to an authenticated account ID or signed session receipt. `session_nonce` is a per-session random 128-bit value that detects naive cross-session copy-paste only when consumers validate uniqueness across shards.
5. **Cross-process disk quota.** `TRACE_MAX_TOTAL_BYTES` (256 MiB) in `v10_bridge.c` is per bridge process, not a filesystem-level quota. Multiple processes or restarts can exceed it unless constrained by container/OS disk quotas.
6. **Consumer gaps in `build_reference_from_shards.py` and `compile_dataset.py`.** Neither script currently rejects high `dropped_samples` counts, duplicate `input_seq` values, or non-monotonic `t_ms` timestamps.

## Verification results

- `cmake --build /home/dev/src/KrunkNative/cmake-build-release --target v10_bridge v10_bridge_test -j4 && /home/dev/src/KrunkNative/cmake-build-release/v10_bridge_test`: `v10_bridge_test: 419 checks, 0 failed`.
- `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_03_bridge_injection.py`: PASS (reads real `v10_bridge.c`).
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap01_proof_forgery.py`: failed pre-fix (7 defects), PASS post-fix (residual replay limit still printed honestly).
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap02_symlink_toctou.py`: failed pre-fix (10 defects), PASS post-fix.
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap03_disk_and_dropped.py`: failed pre-fix (9 defects), PASS post-fix.
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap04_timestamp_seq_nonfinite.py`: failed pre-fix (6 defects), PASS post-fix.
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap05_consumer_gaps.py`: documents 10 open consumer/metric checks outside owned files (exit 1 expected).
- `cargo test --manifest-path /home/dev/src/KrunkRust/Cargo.toml -p kr-server --lib human_trace`: `1 passed; 0 failed` (`human_trace::tests::pack_input_mask_bits_match_schema`, 72 filtered out).
