# Capture pipeline integrity audit and fixes (2026-12-24)

This document records the four capture pipeline defects discovered on 2026-12-24 after commit `0a179777e` went live on edge `172.16.5.10`, the fixes applied in `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c` and `/home/dev/src/krunkbots/python/compile_dataset.py`, the 10-vector poisoning test results, and the per-shard compile results over the 5 known shards in `/var/tmp/krunk-data/post_fix_shards/`.

The synthetic proof shards are not human data and were never folded into `/home/dev/src/krunkbots/docs/human_aim_reference.json` (sha256 unchanged: `4815c753fcf5b609a6b72353369695fa987ff0aaf7fada1b2259cad3ad4be070`, `schema_version: "2.0.0"`, `provisional: true`). None of the 33 historical shards in `/var/tmp/krunk-data` or `/var/log/krunk-human-trace-v10/` were modified.

## Root cause of Defect 4: 8 and 483 dropped rows

The 2 newer shards (`Ql0ZdbCyXzBW` and `pnBCYoU4MR38`) reported `dropped_samples=8` and `dropped_samples=483`. Neither value represents lost rows, oversized `row_buf`, queue overflows, or malformed floats:

- `VA_fyz64_2736921069_Ql0ZdbCyXzBW_r1.jsonl`: 1480 rows, 1480 unique contiguous `input_seq` (`0..1479`), 0 sequence gaps, `max_line_len=1739` bytes (limit 8192), `damage_events=4` and `events=7` (queue limit 32). `dropped_samples` jumped from `0` to `8` on line 9 (`tick=8`, `input_seq=8`, after a 125 ms `t_ms` gap from `1798115633753` to `1798115633878`), matching the exact count of `input_seq 0..7` replayed by the client input window.
- `VA_fyz64_2736953011_pnBCYoU4MR38_r1.jsonl`: 1700 rows, 1700 unique contiguous `input_seq` (`0..1699`), 0 sequence gaps, `max_line_len=2288` bytes (limit 8192), `damage_events=10` and `events=17` (queue limit 32). `dropped_samples` jumped from `0` to `483` on line 484 (`tick=483`, `input_seq=483`, after a 10.193 s `t_ms` gap from `1798115672258` to `1798115682451`), matching the exact count of `input_seq 0..482` replayed by the client input window.

The 3 older pre-CAP-04 shards (`4lOt1xsSHyGJ`, `GeCBCjmoyfsb`, `zoNYxrE0YRQb`) had the exact same client input-window replay, which wrote duplicate rows starting at `input_seq=0` (`gaps=1`, `684`, `625`, and `934` duplicated rows respectively). When CAP-04 deduplication was added at `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:1575-1578`, it stopped writing the duplicate frames to disk, which prevented duplicate rows, but it incremented the single cumulative `s->trace_dropped` counter.

Fix (`v10_bridge.c`):

- Added `uint64_t trace_dedup_skipped` to `V10Session` (`v10_bridge.c:189`).
- Incremented `s->trace_dedup_skipped++` instead of `s->trace_dropped++` for negative, duplicate, or regressing `input_seq` frames (`v10_bridge.c:1580-1583`).
- Emitted `"dedup_skipped":%llu` alongside `"dropped_samples":%llu` in each JSONL row (`v10_bridge.c:1653-1656`) and in `trace_close_session()` stderr summary (`v10_bridge.c:1387-1391`).
- `dropped_samples` now tracks only genuine data loss (queue overflow, non-finite/out-of-range values, `fmemopen`/write failure, byte-cap exhaustion).

## Defect 1: Compiler hard-aborted on cumulative `dropped_samples` and duplicate `input_seq`

Previously, `/home/dev/src/krunkbots/python/compile_dataset.py:98-102` raised `ValueError` on any non-zero `dropped_samples`, aborting the entire shard compile, and `compile_dataset.py:117-125` raised `ValueError` on duplicate `input_seq` and non-monotonic `t_ms`.

Fix (`/home/dev/src/krunkbots/python/compile_dataset.py`):

- `_validate_record_integrity()` records `dropped_samples_reported` (max cumulative counter per shard), `dropped_samples_flagged_rows`, and `dedup_skipped_reported` without aborting on `dropped_samples > 0`. Invalid types or negative values are quarantined as `invalid_dropped_samples` or `invalid_dedup_skipped`.
- `_validate_episode_stream()` keeps the first valid row for each `input_seq` and monotonic `t_ms`, quarantining duplicates as `duplicate_input_seq` and out-of-order rows as `non_monotonic_t_ms`.
- Per-row numeric validation (`_check_finite_float()`), `missing_required_fields`, `god_mode_or_noclip`, and non-verified human rows quarantine the offending row with an explicit reason count instead of aborting valid siblings.
- Tightened `_check_finite_float()` to reject `abs(fv) > 1e30` in addition to `not math.isfinite(fv)`. Without that bound, `yaw=1e308` passed `math.isfinite()` in float64 and overflowed to `inf` when cast to `np.float32` (caught by poisoning test 8a).
- Hard-abort (`raise ValueError`) remains in force for all security and integrity failures: missing HMAC key, invalid HMAC-SHA256 `row_sig`, unsupported `attestation_kind`, `crypto_verified != true` on non-synthetic human rows, missing/mismatched/mid-episode-changing `session_nonce`, and replayed `session_nonce` (in-run or cross-run ledger).

## Defect 2: HMAC check was optional when key was omitted

Previously, `/home/dev/src/krunkbots/python/compile_dataset.py:293-294` checked `if human_only and hmac_key is not None: verify_row_hmac(...)`, so omitting the key silently skipped all signature checks.

Fix (`/home/dev/src/krunkbots/python/compile_dataset.py`):

- Added `_row_claims_signed()` checking `attestation_kind == "hmac_sha256_v1"`, presence of `row_sig`, or `crypto_verified is True`.
- Made HMAC verification mandatory by default when `human_only=True` or when any row claims to be signed. Omitting the key raises `ValueError`.
- Added explicit `--allow-unsigned-insecure` CLI flag (default `False`). Using it prints a loud `[WARNING] INSECURE` line to `stderr` and marks output metadata `signature_verification_bypassed: true` and `provisional_only: true`.
- Verified `verify_row_hmac()` runs on rows claiming `crypto_verified=true` before `_is_verified_human()` quarantine so forged `origin_header_only` rows hard-fail with `unsupported attestation_kind`.

## Defect 3: `is_human` attestation relied solely on HTTP `Origin` header

Previously, `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c:3324-3325` set `s->trace_origin_verified = trace_origin_is_allowed(origin)` from the client-settable HTTP `Origin` header, and `v10_bridge.c:1555` emitted `is_human: true` whenever `KR_HUMAN_TRACE_ALLOW_HUMAN=1`, `KR_HUMAN_TRACE_SYNTHETIC=0`, `KR_HUMAN_TRACE_SOURCE=server_auth`, and `Origin` matched `rust.krunk.io` / `beta.krunk.io` / `krunk.io`. On edge `172.16.5.10`, `/etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf` sets all three env vars, so any client sending that header was stamped `is_human: true`.

Fix:

- `v10_bridge.c:1555-1563`: fail closed. `Origin` header match is recorded as `human_proof.origin_header_matched` (`true`/`false`), `human_proof.origin_verified` is emitted as `false`, `human_proof.human_attestation` is `"unverified_origin_header_only"` (when header matched) or `"unverified"`, and `is_human` is emitted as `false` until a real server-verified human attestation exists. Unsigned fallback `attestation_kind` changed from `"origin_header_only"` to `"unverified"`.
- `compile_dataset.py`: `_is_verified_human()` explicitly rejects `attestation_kind == "origin_header_only"` and `human_attestation in ("unverified_origin_header_only", "unverified")` with quarantine reason `unverified_origin_header_only`.

## Per-shard compile results (real HMAC-SHA256 verification)

All 5 shards in `/var/tmp/krunk-data/post_fix_shards/` were compiled individually using `/home/dev/.venvs/krunkbots/bin/python /home/dev/src/krunkbots/python/compile_dataset.py --human-only --hmac-key-file <tmp_0600_key> --nonce-ledger <tmp_ledger>`. The edge key was fetched into a `0600` temp directory under `/var/tmp/krunk-data/` and deleted via `trap` on exit.

| Shard | Raw rows | Kept rows | Quarantined | HMAC verified | Quarantine reasons | Output `.npz` |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `VA_fyz64_2724658251_4lOt1xsSHyGJ_r1.jsonl` | 2919 | 2235 | 684 | 2919 | `duplicate_input_seq: 684` | 16527 B |
| `VA_fyz64_2734981196_GeCBCjmoyfsb_r1.jsonl` | 4205 | 3580 | 625 | 4205 | `duplicate_input_seq: 625` | 19275 B |
| `VA_fyz64_2736504055_zoNYxrE0YRQb_r1.jsonl` | 4664 | 3730 | 934 | 4664 | `duplicate_input_seq: 934` | 18666 B |
| `VA_fyz64_2736921069_Ql0ZdbCyXzBW_r1.jsonl` | 1480 | 1480 | 0 | 1480 | `{}` (`dropped_samples_reported=8` from CAP-04 replay skip) | 12985 B |
| `VA_fyz64_2736953011_pnBCYoU4MR38_r1.jsonl` | 1700 | 1700 | 0 | 1700 | `{}` (`dropped_samples_reported=483` from CAP-04 replay skip) | 16196 B |

Note: these 5 shards were produced before the bridge fail-closed `is_human` deploy, so they carry the legacy `is_human: true` header stamp; they are synthetic proof shards and are not human calibration data.

## PoC and poisoning test results

Existing PoCs (run with `/home/dev/.venvs/krunkbots/bin/python`):

- `poc_cap_hmac_replay.py`: `CAP-HMAC PASSED: 5/5 checks passed`
- `poc_cap_completeness.py`: `CAP-COMPLETENESS PASSED: 10/10 checks passed`

10-vector poisoning suite (all passed):

1. Unsigned shard (`attestation_kind="unverified"`, no `row_sig`): REJECTED (`rc != 0`).
2. Signed shard with omitted HMAC key (both `--human-only` and default): REJECTED (`HMAC key is mandatory` / `no HMAC key was provided`).
3. Wrong-key shard: REJECTED (`invalid HMAC-SHA256`).
4. Tampered `nearest_enemy.yaw_err_rad`: REJECTED (`invalid HMAC-SHA256`).
5. Tampered `damage_events[0].damage`: REJECTED (`invalid HMAC-SHA256`).
6. Replayed `session_nonce` against cross-run ledger: REJECTED (`replayed session_nonce`).
7. Forged `Origin` header claiming human:
   - New-bridge row (`origin_header_matched=true`, `is_human=false`, `origin_verified=false`): QUARANTINED (`is_human_not_true`, `rc != 0`).
   - Forged row (`is_human=true`, `human_attestation="unverified_origin_header_only"`): QUARANTINED (`unverified_origin_header_only`, `rc != 0`).
8. Poisoned float row (`yaw=1e308`): QUARANTINED as `non_finite_or_invalid_numeric` while valid sibling row compiled (`rows=1`, `raw_rows=2`, `quarantined=1`). C11 `trace_finite_bounded()` rejected `NAN`, `INFINITY`, and `1e308`.
9. Oversized row (> 8192 bytes) into C11 `fmemopen(buf, 8190, "w")`: `ferror=1 fclose=-1` caught cleanly without emitting truncated JSON.
10. 32-entry queue overflow guards in `v10_bridge.c`: `s->trace_dmg_n >= TRACE_MAX_PENDING_DMG` and `s->trace_ev_n >= TRACE_MAX_PENDING_EV` verified bounds-checked with `s->trace_dropped++`.

## Deploy, rollback, commit, and CI

- Edge host: `172.16.5.10`, service: `kn-v10-bridge.service` (restarted only the bridge; all 47 `kn-gameserver@1..47.service` units untouched).
- Binary deployed: `/opt/krunknative-svc/current/bin/v10_bridge` (`kn:kn`, `0755`, 598288 bytes, sha256 `d911c13bb5e1b9ffae9f7c2af4a5f1a0f61ea8e7b8a1439e42f5bdc0b1cc9673`).
- Previous binary backup: `/opt/krunknative-svc/current/bin/v10_bridge.prev-20261224T124050Z` (sha256 `47340ef92909606e90bb71296304e469e1e3e548d3c3527b15cf87febf8a7bba`).
- Rollback command:
  `ssh root@172.16.5.10 'cp -a /opt/krunknative-svc/current/bin/v10_bridge.prev-20261224T124050Z /opt/krunknative-svc/current/bin/v10_bridge && systemctl restart kn-v10-bridge.service'`
- Post-deploy health check:
  - `kn-v10-bridge.service`: `active`
  - `http://127.0.0.1:8085/health`: `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}`
  - `kn-gameserver@1..47.service`: 47 active before deploy, 47 active after deploy, 0 units with non-zero `NRestarts`.
- Local build and unit test: `cmake --build /var/tmp/krunk-data/bridge_build --target v10_bridge v10_bridge_test` (exit 0), `v10_bridge_test` passed (1/1, 1.43 s). Build dir removed after deploy.
- Commit (`rebel10n/KrunkNative` `main`, pushed as `e9x`): `86d989e91a38d977010b52ca2d151bfcd337215f`
- CI run: `6b2d12eb-86f8` (`https://ci.eli.gift/runs/6b2d12eb-86f8`, queued on devbox at push time).
- Unchanged reference check: `/home/dev/src/krunkbots/docs/human_aim_reference.json` sha256 `4815c753fcf5b609a6b72353369695fa987ff0aaf7fada1b2259cad3ad4be070`.
