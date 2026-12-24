# Own lobby capture pipeline (2026-12-24)

Read-only capture, server-state labeling, manifest generation, and CAP-11 hardened dataset compilation for our own KrunkNative lobbies on edge `172.16.5.10`.

## Components

All new pipeline files live under `/home/dev/src/krunkbots/python/` with the `capture_` prefix:

- `python/capture_labels.py`: server-state label derivation and consistency checker. Raises `LabelMismatchError` when a shard claims human while server state identifies a bot.
- `python/capture_manifest.py`: emits `manifest.jsonl` and `manifest_summary.json` for the Drive upload seat.
- `python/capture_build.py`: compiles eligible shards from `manifest.jsonl` via `python/compile_dataset.py` (CAP-11 hardened) and writes `<output>.report.json`.
- `python/capture_runner.py`: bounded-concurrency SSH read-only pull runner using `/home/dev/.ssh/cm/root@172.16.5.10`. Records edge CPU, RAM, load average, and `http://127.0.0.1:8084/health` before, during, and after the pull. Refuses to stage under `/home/dev`.

Python interpreter with `numpy` (`2.5.5`): `/home/dev/.venvs/krunkbots/bin/python3`.

Staging root on `/dev/loop2` (mounted at `/`, 30G free): `/var/tmp/krunk-data/`. Note that `/dev/loop2` is the block device path, not a mountpoint; `/` is root-owned while `/var/tmp` is writable by `dev`. `/home/dev/.cache/krunkbots` remained at `967M` (zero writes).

## Usage

```bash
# 1. Prove mislabelled shard rejection
python3 /home/dev/src/krunkbots/python/capture_labels.py --self-test

# 2. Pull live shards (read-only), write manifest, and compile eligible shards
/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/python/capture_runner.py \
  --host 172.16.5.10 \
  --ssh-socket /home/dev/.ssh/cm/root@172.16.5.10 \
  --remote-dir /var/log/krunk-human-trace-v10/shards \
  --stage-root /var/tmp/krunk-data \
  --concurrency 8 \
  --max-rss-mib 2048

# 3. Rebuild dataset from manifest (optional --human-only enforces CAP-11 strict mode)
/home/dev/.venvs/krunkbots/bin/python3 /home/dev/src/krunkbots/python/capture_build.py \
  --manifest /var/tmp/krunk-data/manifest/manifest.jsonl \
  --output /var/tmp/krunk-data/datasets/own_lobby_batch1.npz
```

Optional `--server-state <snapshot.json>` passes `sim_agent_ids`, `bot_session_ids`, `room_client_ids`, `bot_flags`, and `bot_roster` from server state into `capture_labels.py` and `capture_runner.py`.

## Label rules (server state only)

No behavior heuristics are used. Every row is classified strictly from server state in `capture_labels.classify_record`:

1. `bot`: any of `player_id >= 900000` (`SIM_PLAYER_ID_BASE` in `/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs:212`), `player_id` in `sim_agent_ids` or `bot_roster`, `session_id` in `bot_session_ids`, `is_bot == true`, `source == "simbot"`, or `synthetic == true`.
2. Consistency failure (`LabelMismatchError`): if a row claims `is_human == true` or `label in ("human", "human_verified", "human_unattested")` while any rule in (1) fires, or while `room_client_ids` is provided and excludes `player_id`.
3. `human_verified`: `is_human == true`, `synthetic == false`, `source == "server_auth"`, `human_proof.attested_env == true`, `human_proof.origin_verified == true`, `human_proof.crypto_verified == true`, and matching `session_nonce` (length >= 8).
4. `human_unattested`: `is_human == true`, `synthetic == false`, `source == "server_auth"`, without `crypto_verified == true` and `session_nonce`. Applies to shards written by the currently running pre-fix `v10_bridge` binary (`pid 1702589`).
5. `unverified`: all other rows.

Self-test output (`python3 python/capture_labels.py --self-test`): 5/5 passed (3 mislabelled bot/sim_agent/roster cases rejected with `LabelMismatchError`, 1 valid bot row classified `bot`, 1 pre-fix bridge row classified `human_unattested`).

## Manifest schema (`manifest.jsonl`)

Each line in `/var/tmp/krunk-data/manifest/manifest.jsonl` (`manifest_schema_version: 1`) contains:

- `path`, `filename`, `size_bytes`, `sha256`
- `session_id`, `lobby_id`, `match_id`, `round_id`, `player_id`
- `label`, `label_basis`
- `record_count`, `schema_version`
- `dropped_samples`, `has_dropped_field`
- `has_session_nonce`, `has_crypto_verified_true`
- `non_monotonic_t_ms`, `duplicate_input_seq`
- `first_t_ms`, `last_t_ms`, `duration_ms`, `captured_at_utc`
- `compile_eligible`, `compile_reject_reason`
- `human_only_eligible`, `human_only_reject_reason`

Summary file: `/var/tmp/krunk-data/manifest/manifest_summary.json`.
Manifest path: `/var/tmp/krunk-data/manifest/manifest.jsonl`.
Manifest sha256: `96ec89f417244e8d6d673fada28d744b9c589be88b8f87f47856b67b1db9e764`.

## First collection batch (2026-12-24T07:45:30Z)

Source: `172.16.5.10:/var/log/krunk-human-trace-v10/shards/` (read-only SSH pull, concurrency 8).
No writes to `/var/log/krunk-human-trace-v10/`, no service restarts, no deploys.

### Volume and throughput

- Shards pulled: `33`
- Raw bytes pulled: `14,798,221` bytes (`14.11 MiB`)
- Total raw rows: `18,703`
- Pull elapsed: `0.8413 s`
- Pull throughput: `17,589,084.5 bytes/s` (projected ceiling `59.0 GiB/hour` at same SSH rate)
- Runner peak `VmRSS`: `34.87 MiB` (cap `2,048 MiB`; note Linux LXC `ru_maxrss` reports inherited `30,074,860 KB`, so `capture_runner.py` reads `VmRSS` from `/proc/self/status`)
- On-disk footprint under `/var/tmp/krunk-data`: `15M`
- Compile throughput: `10,871.2 rows/s` (`0.0146 s` for 159 eligible rows)

### Label breakdown and CAP-11 gate results

- Raw shard labels: `human_unattested`: `33` shards (`18,703` rows); `human_verified`: `0`; `bot`: `0`; `unverified`: `0`.
- `dropped_samples`: `0` reported across `0` shards; `33/33` shards omit the `dropped_samples` field (pre-fix `v10_bridge`).
- `human_only_eligible_shards`: `0` of `33`. Running `capture_build.py --human-only` exited `1` with `0 eligible shards in /var/tmp/krunk-data/manifest/manifest.jsonl for human_only=True (33 rejected)`.
- Structural compile eligibility (non-strict): `21` eligible shards (`159` rows, `124,470` raw bytes); `12` rejected shards (`18,544` rows, 99.1% of raw rows) due to `duplicate_input_seq` (CAP-04 defect in live pre-fix `v10_bridge`):
  - `VA_fyz64_2716967747_dxNjalgFmBGL_r1.jsonl`: `7,109` rows, `duplicate_input_seq(1574)`
  - `VA_fyz64_2716778900_2r68o449N3p5_r1.jsonl`: `7,193` rows, `duplicate_input_seq(2)`
  - `VA_fyz64_2716546954_Ib0HwvHOvg6n_r1.jsonl`: `2,139` rows, `duplicate_input_seq(941)`
  - `VA_fyz64_2716755216_jqvI2PzNsDrX_r1.jsonl`: `1,818` rows, `duplicate_input_seq(49)`
  - `VA_fyz64_2716569285_YhgH5rFwdUI6_r1.jsonl`: `149` rows, `duplicate_input_seq(2)`
  - `VA_fyz64_2716853625_J8B0WAEGs7Tr_r1.jsonl`: `34` rows, `duplicate_input_seq(4)`
  - `VA_fyz64_2716968089_ge62YWjeXdPX_r1.jsonl`: `30` rows, `duplicate_input_seq(2)`
  - `VA_fyz64_2716805097_sxArD6gtXQBm_r1.jsonl`: `28` rows, `duplicate_input_seq(10)`
  - `VA_fyz64_2717026292_EYYPBybIZHkK_r1.jsonl`: `14` rows, `duplicate_input_seq(2)`
  - `VA_fyz64_2717070418_nXukcFw1UCu4_r1.jsonl`: `10` rows, `duplicate_input_seq(4)`
  - `VA_fyz64_2717176752_doCWX23V0KHg_r1.jsonl`: `10` rows, `duplicate_input_seq(2)`
  - `VA_fyz64_2718027674_VuLoq0GjMqu9_r1.jsonl`: `10` rows, `duplicate_input_seq(2)`

### Compiled dataset (`own_lobby_batch1.npz`)

- Path: `/var/tmp/krunk-data/datasets/own_lobby_batch1.npz`
- Bytes: `8,020`
- `schema_version`: `2`
- `rows`: `159`
- `episodes`: `21`
- `skipped_rows`: `0`
- `synthetic`: `false`
- `human_only`: `false`
- `dataset_sha256`: `97fe08b1bbfd0addbe6ad08192019e4f38265063832e7254bc6ada0a59c9e61c`

### Edge server load (before, during, after)

| Phase | Timestamp (UTC) | Health `127.0.0.1:8084` | Load (1m/5m/15m) | Mem used / avail (MiB) | `server_bin` (49 procs) CPU / RSS | `v10_bridge` CPU / RSS | `kr-server` CPU / RSS |
|---|---|---|---|---|---|---|---|
| Before | `2026-12-24T07:45:28Z` | `ok:true, rooms:19, players:0` | `89.01 / 78.63 / 75.84` | `3664 / 10671` | `33.8% / 1282.1 MiB` | `0.0% / 12.0 MiB` | `0.5% / 12.1 MiB` |
| During | `2026-12-24T07:45:29Z` | `ok:true, rooms:19, players:0` | `89.01 / 78.63 / 75.84` | `3687 / 10648` | `33.8% / 1282.1 MiB` | `0.0% / 12.0 MiB` | `0.5% / 12.1 MiB` |
| After | `2026-12-24T07:45:30Z` | `ok:true, rooms:19, players:0` | `89.01 / 78.63 / 75.84` | `3670 / 10665` | `33.8% / 1282.1 MiB` | `0.0% / 12.0 MiB` | `0.5% / 12.1 MiB` |

## Volume plan and ceiling

- Current edge bottleneck: `v10_bridge` (`TRACE_MAX_TOTAL_BYTES = 256 MiB`, `TRACE_MAX_SESSION_BYTES = 16 MiB`) and the live pre-fix binary (missing `session_nonce`, `crypto_verified`, `dropped_samples`, and `input_seq` dedup).
- Local disk ceiling on `/dev/loop2`: `30G` free at `90%` full (`252G / 295G`). Keep raw staging under `20G` until the Drive upload seat drains completed manifests.
- SSH pull ceiling measured on batch 1: `17.59 MB/s` (`~59 GiB/hour`) at concurrency `8` and `34.87 MiB` runner RSS.
- To unblock `human_verified` shards and recover the 99.1% of rows currently rejected for `duplicate_input_seq`, the maintainer needs to deploy the hardened `v10_bridge` build (with CAP-01 through CAP-05 fixes) and add a server-held HMAC/Ed25519 signing key so `crypto_verified` can be `true`.
