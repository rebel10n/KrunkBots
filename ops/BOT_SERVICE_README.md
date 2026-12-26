# krunkbots Production Service (Native holyWisp App Module `libhw_krunkbots.so`)

Primary artifact: a native C11 `holyWisp` dynamic app module
(`c/libhw_krunkbots.c` -> `c/libhw_krunkbots.so`, ABI `hw_app_module_v1` +
`hw_app_health_v1`) loaded directly inside the `holyWisp` process with a single
config line:

```nginx
use krunkbots /home/dev/src/krunkbots/ops/krunkbots-pool.conf;
```

No separate supervisor daemon process, no extra listen port, no reverse-proxy
hop, and no extra systemd unit when mounted inside an existing `holyWisp`
instance (or run standalone via `ops/krunkbots-holywisp.conf`). No edge files
were modified by this change.

## 1. holyWisp Integration Options Compared (Evidence from Source)

| Option | Mechanism in holyWisp | Verdict | Why (Hops, Memory, Supervision) |
| --- | --- | --- | --- |
| **1. Native `.so` App Module (`hw_app_module_v1`)** | `holyWisp/include/holywisp/app.h:204-230`, `src/server/nginx_conf.c:3108`, `src/server/app_registry.c:192` (`hw_app_registry_load_so` loads `$HOLYWISP_APP_DIR/libhw_<name>.so`, default `/usr/lib/holywisp/apps/libhw_<name>.so`, via `dlopen`). Precedents: `libhw_holt.so`, `libhw_flyinggorilla.so`, `libhw_fracital_bot.so`. | **SELECTED** | Runs directly inside `holyWisp`: +299 kB PSS (+380 kB VmRSS), 0 extra daemon, 0 proxy hop, 0.316-0.444 ms control poll via `on_http`, native `hw_app_health_v1` probe for `hw_libs_health`, native `SIGHUP` reload and `destroy` lifecycle, direct access to `host->warp_mark_socket`. |
| **1b. `hw_ext_*` / `libstomp_edge.so`** | `src/server/runtime_ctrl.c:392-575` (`hw_ext_*` is browser DNR rule registry in `ext_runtime.h`); `src/server/stomp_edge.h` is stomp-specific. | Not applicable | `hw_ext_*` manages browser DNR rules, not general C11 `.so` services. General native `.so` modules use `hw_app_module_v1`. |
| **2. Service Registry (`hw_service_add kind="registry"`)** | `~/.gemini/antigravity/mcp/holywisp-mcp/hw_service_add.json`: writes a metadata catalog entry in `~/.config/holywisp-mcp/services.json`. `kind="systemd"` installs a unit on `edge`; `kind="site"` writes a vhost `.conf`. | Catalog only | Does not load or supervise processes itself. Useful only to register build/test/deploy metadata alongside `libhw_krunkbots.so`. |
| **3. Package Manager (`pm.eli.gift`, `hw_pm_*`)** | `src/apps/npm_registry.c`: versioned tarball/package registry. | Distribution only | Distributes versioned artifacts/configs; does not execute or supervise live bot loops. |
| **4. Dev Server / Worktree (`hw_dev_*`, `hw_worktree_*`)** | Isolated local process-group runner for git worktrees. | Dev only | For local dev loops, not production supervision. |

### Exact Process Boundary for Bot Workers (File and Line Proof)

`libhw_krunkbots.so` runs the supervisor, region/lobby rotator, sticky-rejoin
state machine, `CaptchaRequired` token-refresh handler, `/proc` RSS tracker,
and HTTP control plane **in-process inside `holyWisp`**.

The bot workers (`c/kn_krunker_policy`) currently stay as thin child processes
(3.12 MB PSS each) supervised directly by `libhw_krunkbots.so` because:
1. `c/kn_policy.c:98-140` stores `g_ready`, `g_self_sid`, `g_peers[64]`,
   `g_last_jump`, `g_last_crouch`, `g_want_yaw`, `g_want_pitch`, `g_map`,
   `g_rng`, `g_react`, and `g_target_sid` in **file-scope `static` globals**
   (not per-bot instance structs), and `crates/kr_bot_core` exposes a
   process-global singleton policy core (`kr_bot_core_init`).
2. `c/kn_krunker.c:4304` is a standalone executable (`main` + blocking
   `run_session` / `SSL_read` / `nanosleep`) owned by another lane and must not
   be rewritten here.

Once `c/kn_policy.c:98-140` is refactored from file-statics to a per-instance
`kn_policy_ctx_t *` and `c/kn_krunker.c` exposes a non-blocking session step,
the exact same `libhw_krunkbots.so` can host all N bots in-thread inside the
`holyWisp` address space (~1 MB marginal RSS/bot).

## 2. Files in Repo

- `c/libhw_krunkbots.c` / `c/libhw_krunkbots.so`: Native `holyWisp` app module
  (47 KB `.so`, exports `hw_app_module_v1` and `hw_app_health_v1`).
- `ops/krunkbots-holywisp.conf`: `holyWisp` site config (`use krunkbots ...;`).
- `ops/krunkbots-pool.conf`: Pool config (4 WARP egress slots + optional
  `krunk.io` slot template).
- `ops/krunkbots-ctl.sh`: Pure POSIX shell helper for build, check, run,
  inspect, and rollback.
- `c/kn_botd.c`, `ops/krunkbots-pool.service`, `ops/holywisp-bot-control.conf`,
  `ops/holywisp-bot-control.service`: Standalone daemon fallback if ever needed
  outside `holyWisp`.

## 3. Build, Validate, Run, Stop, Inspect

```sh
# Build the native holyWisp app module
cd /home/dev/src/krunkbots
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared \
  -I/home/dev/src/holyWisp/include \
  -o c/libhw_krunkbots.so c/libhw_krunkbots.c -lpthread

# Verify exported ABI symbols
nm -D c/libhw_krunkbots.so | grep -E 'hw_app_module_v1|hw_app_health_v1'

# Validate config through holyWisp CLI (loads .so, checks config, exits without spawning bots)
HOLYWISP_APP_DIR=/home/dev/src/krunkbots/c \
  holywisp --host 127.0.0.1 --port 18911 --workers 2 \
  --nginx-config /home/dev/src/krunkbots/ops/krunkbots-holywisp.conf --check-config

# Run locally inside holyWisp (or mount `use krunkbots ...;` in an existing holyWisp vhost)
HOLYWISP_APP_DIR=/home/dev/src/krunkbots/c \
  holywisp --host 127.0.0.1 --port 18911 --workers 2 \
  --nginx-config /home/dev/src/krunkbots/ops/krunkbots-holywisp.conf

# Inspect control endpoints (served directly by holyWisp, zero proxy hop)
curl -sS http://127.0.0.1:18911/krunkbots/healthz
curl -sS http://127.0.0.1:18911/krunkbots/status
curl -sS http://127.0.0.1:18911/krunkbots/metrics
curl -sS http://127.0.0.1:18911/_hw/krunkbots/status

# Verify module is live-mapped inside holyWisp
grep libhw_krunkbots /proc/$(pgrep -n holywisp)/maps

# Stop cleanly (SIGTERM triggers mod_destroy -> SIGTERM/wait all child bots)
kill -TERM $(pgrep -n holywisp)
```

To install the `.so` into an existing `holyWisp` instance's default app dir on
devbox or edge (only after approval):
```sh
install -m 0755 /home/dev/src/krunkbots/c/libhw_krunkbots.so /usr/lib/holywisp/apps/libhw_krunkbots.so
# Add `use krunkbots /home/dev/src/krunkbots/ops/krunkbots-pool.conf;` to target vhost
# Validate with `holywisp -t`, then SIGHUP reload.
```

## 4. Config Format (`ops/krunkbots-pool.conf`)

ASCII `key = value` lines (`#` comments ignored):
- `binary`: Bot client path (`/home/dev/src/krunkbots/c/kn_krunker_policy`).
- `weights`: Exported as `KN_POLICY_WEIGHTS` (`/var/tmp/krunk-data/aim_training/champion.krbot`).
- `out_dir`: Shard directory (`/var/tmp/krunk-data/sleeper/prod_pool`).
- `state_dir`: Per-slot summary JSON directory (`/var/tmp/krunk-data/bot_service`).
- `duration_s`: Session duration in seconds (`60`).
- `restart_backoff_s` / `max_backoff_s`: Base and ceiling restart backoff (`2` / `30`).
- `class_index`: In-game class index (`1`).
- `rotate_regions` / `regions`: Rotate unpinned slots across regions (`us-nj,us-ca-sv,us-tx,eu-fra`).
- `slot = id|title|egress_ip|proxy_url|ws_url|http_base|region|pinned_game`

Supervisor invariants:
- Rejects duplicate `id`, duplicate `(egress_ip, title)`, or duplicate `pinned_game`.
- On `CaptchaRequired`: keeps the SAME egress IP and proxy, increments
  `captcha_refreshes`, and retries after `restart_backoff_s` so the client
  refreshes the token chain on that same egress.
- On `pinned_game` slots: server close or clean exit triggers a fast sticky
  rejoin (`sticky_rejoin` / `rejoins++`) to the SAME `game_id` without
  rotating regions or escalating crash backoff.
- On unpinned slots: completed sessions rotate `region` across `regions`.

## 5. Control Surface and Secret Hygiene

Mounted directly in `holyWisp` on `/krunkbots/*` and `/_hw/krunkbots/*`:
- `GET /krunkbots/healthz`: `ok`, `mode`, `uptime_s`, `active_bots`, `configured_slots`.
- `GET /krunkbots/status` (and `/_hw/krunkbots/status`): Aggregate throughput
  (`total_sessions`, `total_records`, `total_bytes`, `records_per_hr`,
  `bytes_per_record`, `holywisp_rss_kb`, `pool_rss_kb`, `total_rss_kb`,
  `shard_dir`, `weights_path`) and per-bot `bots[]` (`slot_id`, `pid`, `state`,
  `title`, `egress_ip`, `proxy`, `game_id`, `region`, `self_sid`, `peer_count`,
  `span_ms`, `end_reason`, `pinned_game`, `sessions`, `rejoins`, `restarts`,
  `captcha_refreshes`, `shard_records`, `shard_bytes`, `rss_kb`, `shard_path`).
- `GET /krunkbots/metrics`: Line-based metrics.
- `hw_app_health_v1`: Native health callback for `hw_libs_health`.

Measured poll latency (10 samples on `127.0.0.1:18922`):
- In-process `libhw_krunkbots.so` `/krunkbots/status`: **0.293 ms to 0.849 ms (mean 0.444 ms)**, `/krunkbots/healthz`: **0.350 ms**.
- Compare to standalone `kn_botd` behind `holyWisp` proxy: **1.789 ms** (4x slower).

Secret hygiene:
- Never exposes `accessToken`, `validationToken`, `dataQuery`, `clientKey`,
  `at=`, or `Bearer` headers. `sanitize_url()` strips `user:pass@` and `?query`.

## 6. Measured Memory Efficiency and Capacity

Measured live on devbox (`nproc=28`, 90 GiB RAM / 53 GiB available; edge has
`nproc=10`, 32 GiB RAM / 29 GiB available):

| Component | VmRSS | RssAnon | PSS |
| --- | --- | --- | --- |
| `holyWisp` baseline (2 workers, no module) | 10,688 kB (10.44 MB) | 2,664 kB | 5,241 kB (5.12 MB) |
| `holyWisp` + `libhw_krunkbots.so` loaded in-process | 11,068 kB (10.81 MB) | 2,852 kB | 5,540 kB (5.41 MB) |
| **Marginal cost of `libhw_krunkbots.so` inside `holyWisp`** | **+380 kB (0.37 MB)** | **+188 kB** | **+299 kB (0.29 MB)** |
| Standalone `kn_botd` daemon (eliminated by `.so`) | 2,312 kB (2.26 MB) | 516 kB | 560 kB (0.55 MB) |
| Per live `kn_krunker_policy` bot (mean of 3 live bots) | 10,507 kB (10.26 MB) | 2,761 kB | 3,193 kB (3.12 MB) |
| Policy core delta (`libkr_bot_core.a` + `champion.krbot` + `00_burg.json`, 327 boxes) | +860 kB | +284 kB | +541 kB (0.53 MB) |
| Full policy-linked bot (transport + policy core) | ~11,367 kB (11.10 MB) | ~3,045 kB | ~3,734 kB (3.65 MB) |
| **4-bot pool hosted by `holyWisp` + `libhw_krunkbots.so`** | **~53.1 MB sum-RSS** | **~13.9 MB** | **~18.3 MB (20.4 MB full policy)** |

Per-record disk cost and throughput:
- Baseline sustained 30s public lobbies: **1,354.05 B/record**, ~37,800 records/hr/IP
  (~48.8 MB/hr/IP), up to ~151,200 records/hr (~195.2 MB/hr) across 4 IPs
  (short-cut rate: 4,920 to 20,592 records/hr).
- Across all 159 existing non-empty shards under `/var/tmp/krunk-data/sleeper/`
  (83,640 records, 127,717,603 bytes): **1,526.99 B/record** (`c11_krunker_v3`
  with meta/event rows).

Box carrying capacity (3.65 MB PSS/bot, 0.15% core policy CPU + ~0.45% TLS/msgpack = ~0.6% core/bot):
- Devbox RAM ceiling (53 GiB avail, 80% = 42.4 GiB): **~11,890 bots** by PSS (~3,910 by VmRSS).
- Devbox CPU ceiling (28 cores, 80%): **~3,700 bots**.
- Edge RAM ceiling (29 GiB avail, 80% = 23.2 GiB): **~6,500 bots** by PSS.
- Public `krunker.io` ceiling is egress-IP bound (4 distinct WARP IPs = 4 concurrent public bots).

## 7. Low-Hop S2C Frame-to-Policy Data Path

Inside each policy-linked bot (`make -C c kn_krunker_policy`), frames reach the
policy core with ZERO extra network hops, ZERO IPC hops, and ZERO serialization:

1. Socket -> OpenSSL `SSL_read` -> `ws_read_frame()` writes decrypted payload
   into a single session-owned buffer `frame[WS_MAX_FRAME]` (4 MiB, 1 copy).
2. `handle_s2c()` -> `mp_tree_read()` parses MessagePack in-place; strings/bins
   are `const uint8_t *` pointers directly into `frame` (0 payload copies).
3. `handle_s2c()` updates `st->peers[i]` scalar fields in-place.
4. `policy_feed_peer()` copies 176-byte `kn_policy_peer_t` into `g_peers[i]` via
   `kn_policy_update_peer()`. Measured: **7.0 ns/call** (100,000 calls).
5. At 60 Hz (`INPUT_INTERVAL_S = 1/60 s`), `kn_policy_input()` builds 48-float
   obs (192 B stack), casts 8 rays + LOS over in-process `g_map` (327 AABBs for
   Burg), and calls `kr_bot_core_step()` via direct C ABI. Measured:
   **25.75 us/tick** (25,745.5 ns/call over 10,000 calls, 0.15% of 1 core).

## 8. Rollback

No edge files were modified. To remove local artifacts and any installed units:

```sh
/home/dev/src/krunkbots/ops/krunkbots-ctl.sh rollback
rm -f /home/dev/src/krunkbots/c/libhw_krunkbots.so /home/dev/src/krunkbots/c/kn_botd
```

If later installed into `/usr/lib/holywisp/apps/`:
```sh
rm -f /usr/lib/holywisp/apps/libhw_krunkbots.so
# Remove `use krunkbots ...;` from the vhost conf, run `holywisp -t`, then SIGHUP reload.
```
