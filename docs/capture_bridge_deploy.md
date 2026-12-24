# Capture bridge live deploy and HMAC signing report (2026-12-24)

## Summary

Deployed the hardened, HMAC-SHA256-signing `v10_bridge` binary to `edge` (`172.16.5.10`) for `kn-v10-bridge.service` without overwriting the running binary or restarting any of the 47 `kn-gameserver@1..47` units. Added server-held HMAC-SHA256 row signing in `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c`, constant-time signature verification and cross-run `session_nonce` replay ledger support in `/home/dev/src/krunkbots/python/compile_dataset.py`, and a live C11 + Python verification PoC in `/home/dev/src/krunkbots/docs/defect_poc/poc_cap_hmac_replay.py`.

## Step 1: Local verification results

- `cmake --build /home/dev/src/KrunkNative/cmake-build-release --target v10_bridge v10_bridge_test -j4`: exit 0 (zero new warnings).
- `/home/dev/src/KrunkNative/cmake-build-release/v10_bridge_test`: `v10_bridge_test: 419 checks, 0 failed`.
- `cargo test --manifest-path /home/dev/src/KrunkRust/Cargo.toml -p kr-server --lib human_trace`: `1 passed; 0 failed; 0 ignored; 0 measured; 81 filtered out`.
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap01_proof_forgery.py`: exit 0 (`CAP-01 PASSED`).
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap02_symlink_toctou.py`: exit 0 (`CAP-02 PASSED`).
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap03_disk_and_dropped.py`: exit 0 (`CAP-03 PASSED`).
- `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap04_timestamp_seq_nonfinite.py`: exit 0 (`CAP-04 PASSED`).
- `python3 /home/dev/src/krunkbots/docs/redteam_poc/poc_03_bridge_injection.py`: exit 0 (`PASS: poc_03 verified REAL v10_bridge.c functions`).
- `uv run --offline --with numpy python3 -c "import subprocess, sys; sys.exit(subprocess.call([sys.executable, '/home/dev/src/krunkbots/docs/defect_poc/poc_cap_hmac_replay.py']))"`: exit 0 (`CAP-HMAC PASSED: 5/5 checks passed`).

Note: `v10_bridge.c` lives in `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c` (not `/home/dev/src/KrunkRust/`). `human_trace.rs` lives in `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs`.

## Step 2: Deploy mechanism discovered on edge

- Unit: `/etc/systemd/system/kn-v10-bridge.service`
- Drop-in: `/etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf`
- Release symlink: `/opt/krunknative-svc/current -> /opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z`
- Running binary path: `/opt/krunknative-svc/current/bin/v10_bridge`
- Previous binary (PID `1702589`, started `2026-12-24 06:51:31 UTC`): 576,616 B, sha256 `0d074934e1aa10182f5b6fcf9e096e9185bf78b45b03cd015588988a4651c2bf`
- ExecStart: `/opt/krunknative-svc/current/bin/v10_bridge --bind=127.0.0.1 --v10-listen=8085 --native=172.16.5.10:21015 --native-count=47 --lobby=VA:1`
- Health endpoint: `http://127.0.0.1:8085/health` (port 8085, not 8090)
- ABI check: local `v10_bridge` max required symbol version is `GLIBC_2.38`; `edge` runs `Debian GLIBC 2.41-12+deb13u4` with identical shared libs (`libm`, `libssl.so.3`, `libcrypto.so.3`, `libcrypt.so.1`, `libc.so.6`, `libz.so.1`, `libzstd.so.1`).
- Drop-in gap fixed during deploy: the previous `human-trace.conf` omitted `KR_HUMAN_TRACE_ALLOW_HUMAN=1` and `KR_HUMAN_TRACE_KEY_FILE`. Without those two vars, `trace_attested_human_env()` returned `0` and `crypto_verified` stayed `false`.

## Step 3: Deploy details and rollback

Timestamp tag: `20261224T075500Z`

- New binary uploaded to `/opt/krunknative-svc/current/bin/v10_bridge.new-20261224T075500Z`, verified sha256, `chown kn:kn`, `chmod 0755`, then swapped atomically over `/opt/krunknative-svc/current/bin/v10_bridge`.
- New binary sha256: `3962523b0a9f97c3b1a866b1eb2dece3b8942c93f69cc8c85c7e369bb4a87439` (589,296 B)
- Backup binary: `/opt/krunknative-svc/current/bin/v10_bridge.prev-20261224T075500Z` (sha256 `0d074934e1aa10182f5b6fcf9e096e9185bf78b45b03cd015588988a4651c2bf`)
- Drop-in backup: `/etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf.prev-20261224T075500Z`
- HMAC key provisioned on edge only (never printed or committed): `/etc/krunknative/human-trace-hmac.key` (`0640 root:kn`, 65 bytes = 64 lowercase hex chars + trailing newline).

Updated `/etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf`:

```ini
[Service]
ReadWritePaths=/var/log/krunk-human-trace-v10
Environment=KR_HUMAN_TRACE_DIR=/var/log/krunk-human-trace-v10
Environment=KR_HUMAN_TRACE_SOURCE=server_auth
Environment=KR_HUMAN_TRACE_SYNTHETIC=false
Environment=KR_HUMAN_TRACE_ALLOW_HUMAN=1
Environment=KR_HUMAN_TRACE_KEY_FILE=/etc/krunknative/human-trace-hmac.key
```

Rollback command:

```bash
ssh -o BatchMode=yes -o ControlPath=/home/dev/.ssh/cm/root@172.16.5.10 root@172.16.5.10 'cp -p /opt/krunknative-svc/current/bin/v10_bridge.prev-20261224T075500Z /opt/krunknative-svc/current/bin/v10_bridge.rollback && mv -f /opt/krunknative-svc/current/bin/v10_bridge.rollback /opt/krunknative-svc/current/bin/v10_bridge && cp -p /etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf.prev-20261224T075500Z /etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf && systemctl daemon-reload && systemctl restart kn-v10-bridge.service'
```

## Step 4: Live verification

- Unit state: `MainPID=1734930`, `ActiveState=active`, `SubState=running`, `NRestarts=0`, `ActiveEnterTimestamp=Thu 2026-12-24 07:54:12 UTC`.
- Health response: `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}`.
- Active environment verified on `/proc/1734930/environ` (no secret values printed):
  - `KR_HUMAN_TRACE_DIR=/var/log/krunk-human-trace-v10`
  - `KR_HUMAN_TRACE_SOURCE=server_auth`
  - `KR_HUMAN_TRACE_SYNTHETIC=false`
  - `KR_HUMAN_TRACE_ALLOW_HUMAN=1`
  - `KR_HUMAN_TRACE_KEY_FILE=/etc/krunknative/human-trace-hmac.key`
- Game servers unaffected: 47 of 47 `kn-gameserver@1..47` units reported `ActiveState=active` and `NRestarts=0`.
- Frontend assets unchanged on `https://rust.krunk.io`:
  - `kr-sidecar.js`: `29772` B, sha256 `3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71`, `Cache-Control: no-cache, must-revalidate`
  - `sidecar/kr_frvr_sidecar_bg.wasm`: `276157` B, sha256 `6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035`, `Cache-Control: no-cache, must-revalidate`
  - `pkg-gl/kr_app_bg-4f78973e7c22.wasm`: `22238225` B, sha256 `4f78973e7c22b4e217e1244cf330d7deacc603ba33528a4ffcca732f85f084c0`, `Cache-Control: public, max-age=31536000, immutable`

### Before and after shard status

Pre-fix shard split on `edge:/var/log/krunk-human-trace-v10/shards/` at 2026-12-24 07:55 UTC:

- Total shards on disk: `33` (`18,703` raw rows)
- Pre-fix shards (no `human_proof`, no `row_sig`): `33` (`18,703` rows)
- Shards containing `duplicate_input_seq`: `12` (`18,544` rows, `99.15%` of all raw rows)
- Post-fix shards written since restart: `0` (`0` rows; `sessions=0` during the post-restart window, no live client connected yet)

Newest pre-fix shard sample (`VA_fyz64_2718253390_PhAjHvyYFqi8_r1.jsonl`, line 1):

- Missing fields: `human_proof`, `session_nonce`, `attestation_kind`, `crypto_verified`, `row_sig`, `dropped_samples`.
- Strict compile result (`compile_dataset.py --human-only`): exit code `1`, `ValueError: No valid trajectory rows remained after filtering`.

Post-fix writer format (active in PID `1734930`, verified via `poc_cap_hmac_replay.py` against the compiled C11 signing functions from `v10_bridge.c`):

- `dropped_samples`: integer count (starts at `0`)
- `human_proof.attested_env`: `true` (when `KR_HUMAN_TRACE_ALLOW_HUMAN=1`, `KR_HUMAN_TRACE_SYNTHETIC=false`, `KR_HUMAN_TRACE_SOURCE=server_auth`)
- `human_proof.origin_verified`: `true` only when the WebSocket `Origin` header matches an allowed Krunk origin
- `human_proof.crypto_verified`: `true` only when the server-held HMAC key is loaded and `row_sig` is computed; otherwise `false`
- `human_proof.attestation_kind`: `"hmac_sha256_v1"` when signed, `"origin_header_only"` when no key is loaded
- `human_proof.session_nonce`: 32-hex 128-bit random value from `kn_random_bytes`
- `human_proof.row_sig`: 64-hex RFC 2104 HMAC-SHA256 over the exact UTF-8 JSONL row bytes with the 64-hex signature field replaced by 64 `'0'` chars

Live post-fix shard capture and live strict-compile confirmation remain pending the first real WebSocket client session after `2026-12-24 07:54:12 UTC`. Do not write synthetic files into `/var/log/krunk-human-trace-v10/`.

## Step 5: Signing and replay rejection design

1. **Key loading (`v10_bridge.c` and `compile_dataset.py`)**: reads `KR_HUMAN_TRACE_KEY_FILE` (with `O_NOFOLLOW` in C) or fallback `KR_HUMAN_TRACE_HMAC_KEY`. Accepts 32-128 hex chars (decoded to 16-64 bytes) or raw bytes >= 16 bytes (hashed with SHA-256 if > 64 bytes). Fails closed if missing, unreadable, or too short.
2. **Row signing (`v10_bridge.c`)**: formats each JSONL row into a stack buffer via `fmemopen` with a 64-zero `row_sig` placeholder, computes RFC 2104 HMAC-SHA256 using existing `kn_sha256_init`/`update`/`final`/`hex` from `shared/src/auth_join.c` (no new external dependencies), overwrites the placeholder in place, and writes the line with `fwrite` error checking.
3. **Constant-time verification (`compile_dataset.py`)**: `verify_row_hmac()` checks `attestation_kind == "hmac_sha256_v1"`, extracts `"row_sig":"<64 hex>"`, verifies it matches parsed `human_proof.row_sig`, replaces the 64 hex chars with 64 `'0'` chars, recomputes HMAC-SHA256 over the exact UTF-8 bytes, and compares with `hmac.compare_digest`.
4. **Cross-run nonce ledger (`compile_dataset.py`)**: `--nonce-ledger <path>` loads previously accepted `<session_nonce>\t<match_id>` entries, rejects any shard whose `session_nonce` already appears in the ledger, and appends newly accepted nonces with `flush()` + `os.fsync()` on successful compile.
5. **Known trade-off for client retransmits**: `v10_bridge.c` deduplicates repeated `input_seq` and increments `dropped_samples`. Because `compile_dataset.py` rejects rows with `dropped_samples != 0`, a real session with client `input_seq` retransmits will still be flagged until a separate `deduped_input_seq` counter is approved or `compile_dataset.py` relaxes that check explicitly.

### PoC proof (`poc_cap_hmac_replay.py`)

- Check 1 (valid signed shard): ACCEPTED, exit `0`, `[compile] wrote .../out1.npz (5230 bytes, episodes=1, rows=1, synthetic=False)`.
- Check 2 (tampered `pos` value): REJECTED (`invalid HMAC-SHA256 row_sig`).
- Check 3 (wrong HMAC key): REJECTED (`invalid HMAC-SHA256 row_sig`).
- Check 4 (unsigned forged row with `crypto_verified: true`): REJECTED (`unsupported attestation_kind`).
- Check 5 (replayed `session_nonce` against cross-run ledger): REJECTED (`replayed session_nonce`).
- Total: `CAP-HMAC PASSED: 5/5 checks passed`.
