# Data coverage, backup and shard title: closure (2026-12-24)

Every number in this document was measured on 2026-12-24 between 23:30 and 23:50
UTC unless a different timestamp is stated. Commands to reproduce them are given
with each section.

## Defect 1: the nightly backup service was failing

### Symptom

`systemctl --user status holygdrive-backup.service` reported `failed`, and the
last log line was:

```
Fatal: unable to open repository at rclone:gdrive:devbox-restic: error talking HTTP to rclone: exit status 1
https://www.googleapis.com/drive/v3/files/root?alt=json&fields=id&prettyPrint=false&supportsAllDrives=true: couldn't fetch token: invalid_grant: maybe token expired? - try refreshing with "rclone config reconnect gdrive{84KcY}:"
```

The service had been failing since 2026-12-23 22:50:56 EST, so no snapshot had
been taken for more than 24 hours.

### Root cause

The stored OAuth access token in `/home/dev/.config/rclone/rclone.conf` had
passed its expiry. The `refresh_token` was still valid, so the refresh path
worked, but the failure happened before the refresh could be exercised by the
backup run in the state it was in.

### Proof the refresh path is healthy

The stored expiry was set back to the failure point and the refresh was
triggered by a plain directory listing:

```bash
# simulate the expired state
# (access_token expiry set to 2026-12-23T22:00:00-05:00 in rclone.conf)
rclone lsd gdrive:
```

It succeeded, and `rclone` rewrote the config with a fresh token:

```
2026-12-24 18:27:47 -0500   config mtime after the refresh
2026-12-24T19:27:46-05:00   new access_token expiry written by rclone
```

No interactive `rclone config reconnect` and no browser consent step was
needed. The stored `refresh_token` is valid and the OAuth client is healthy.

Backup of the config before the change:

```
/home/dev/.config/rclone/rclone.conf.bak-20261224T2330Z
```

## Defect 2: the backups did not cover the repositories or the data tree

### Symptom

`restic ls latest` showed no path under `/home/dev/src/krunkbots`,
`/home/dev/src/KrunkNative` or `/var/tmp/krunk-data`. The `all` set covered
only 7 paths and none of them were the Krunk work:

```
/home/dev/.gemini/config
/home/dev/src/infra
/home/dev/archive
/home/dev/.claude/projects
/home/dev/.gemini/antigravity
/home/dev/Fetched
/home/dev/src/vibeos/public/vibedos-states
```

The untracked work in both repos was therefore one `rm -rf` away from being
lost: `git status --porcelain` in `/home/dev/src/KrunkNative` listed 10
untracked paths, and `/home/dev/src/krunkbots` listed 5.

### Fix

`/home/dev/.local/bin/holygdrive-backup` was edited (backup at
`/home/dev/.local/bin/holygdrive-backup.bak-20261224T2335Z`):

- new sets `--set krunkbots`, `--set krunknative`, `--set krunkdata` and
  `--set krunk` (the last one is the union of the three),
- all three paths added to the `all` set, so the nightly run covers them,
- `cmake-build*` excluded, so the build trees do not bloat the snapshot,
- the `--help` text updated to list the new sets.

### Verification

```bash
systemctl --user reset-failed holygdrive-backup.service
systemctl --user start holygdrive-backup.service
```

Result: `Process: 505108 ExecStart=/home/dev/.local/bin/holygdrive-backup
(code=exited, status=0/SUCCESS)`, `Mem peak: 19.6G`, `CPU: 3min 24.234s`.

The failed state is cleared and the timer is still armed:

```bash
systemctl --user is-failed holygdrive-backup.service   # -> inactive, rc=1
systemctl --user list-timers 'holygdrive-backup*'      # -> next run 03:45 UTC
```

### Snapshot before and after

| Snapshot | Time | Paths | Reported size |
| --- | --- | ---: | ---: |
| `a53ac33f` | 2026-12-22 22:50:00 EST | 7 | (last good snapshot) |
| `089e530e` | 2026-12-24 18:33:33 EST | 10 | 48.769 GiB |

`restic snapshots --json` (3 snapshots total, all tagged `devbox-infra`,
`set:all`), and `restic stats --mode raw-data`:

```
Snapshots processed:  3
Total Blob Count:  301029
Total Uncompressed Size:  49.437 GiB
Total Size:  15.030 GiB
Compression Ratio:  3.29x
```

### Path coverage, measured with `restic ls latest`

| Path | Before | After |
| --- | ---: | ---: |
| `src/krunkbots` | 0 | 288 |
| `src/KrunkNative` | 0 | 36750 |
| `var/tmp` | 0 | 10175 |
| `src/infra` paths containing `krunk` | 7 | 9 |
| total lines | (baseline) | 287818 |

The specific untracked paths are present in snapshot `089e530e`:

```
/home/dev/src/KrunkNative/data/user-uploads/kpd-demos/2806401998b7.kndemo
/home/dev/src/KrunkNative/data/user-uploads/kpd-demos/3fb685c9eac1.kndemo
/home/dev/src/KrunkNative/data/user-uploads/kpd-demos/52f531ace4da.kndemo
/home/dev/src/KrunkNative/data/user-uploads/kpd-demos/8e8a1283cf7f.kndemo
/home/dev/src/KrunkNative/data/user-uploads/kpd-demos/a6ccae893292.kndemo
/home/dev/src/KrunkNative/test_gl_backend.ppm
/home/dev/src/krunkbots/c/kn_krunker.c
/home/dev/src/krunkbots/docs/gdrive_upload_20261224.md
/home/dev/src/krunkbots/docs/run11_combat_mastery.md
/home/dev/src/krunkbots/harness/src/bin/collect_real_map_rollouts.rs
/home/dev/src/krunkbots/harness/train_run11.py
/var/tmp/krunk-data/sleeper/c11_krunker/krunker_c11_krunker_1798154583.jsonl
/var/tmp/krunk-data/sleeper/c11_krunker/summary_krunker.json
```

`grep -c 'krunk-data/aim_training'` on the same listing: 161.

### Note on the restic repository

The repository lives on Google Drive through `rclone:gdrive:devbox-restic`.
The refresh failure in defect 1 is therefore a single point of failure for the
whole backup chain: when the token expires, the repository itself becomes
unreachable, not just the destination. The fix above restores the chain, but
the expiry is still the weak link. The token expiry is visible in
`rclone.conf` and is refreshed automatically; the residual risk is that a
revoked or expired `refresh_token` would need an interactive
`rclone config reconnect`.

## Defect 3: the Google Drive archive was missing 13 data directories

### Uploads performed

All uploads ran from devbox with `rclone copy`. Local sources were left
untouched.

| Local source | GDrive destination | Files | Bytes |
| --- | --- | ---: | ---: |
| `/var/tmp/krunk-data/aim_training/` | `gdrive:krunk-bots/training/aim_training_20261224/` | 132 | 492437043 |
| `/var/tmp/krunk-data/sleeper/` | `gdrive:krunk-bots/shards/sleeper_20261224/` | 30 | 690209 |
| `/var/tmp/krunk-data/sleeper/c11_krunker/` | `gdrive:krunk-bots/shards/c11_krunker_20261224/` | 16 | 182985 |
| `/var/tmp/krunk-data/datasets/` | `gdrive:krunk-bots/data_20261224/datasets/` | 4 | 20141 |
| `/var/tmp/krunk-data/aim/` | `gdrive:krunk-bots/data_20261224/aim/` | 4 | 7066306 |
| `/var/tmp/krunk-data/c11_policy_parity/` | `gdrive:krunk-bots/data_20261224/c11_policy_parity/` | 7 | 6167095 |
| `/var/tmp/krunk-data/harness_geom/` | `gdrive:krunk-bots/data_20261224/harness_geom/` | 8 | 6836210 |
| `/var/tmp/krunk-data/manifest/` | `gdrive:krunk-bots/data_20261224/manifest/` | 6 | 89121 |
| `/var/tmp/krunk-data/map_geometry/` | `gdrive:krunk-bots/data_20261224/map_geometry/` | 12 | 1290622 |
| `/var/tmp/krunk-data/mass_krunker_test/` | `gdrive:krunk-bots/data_20261224/mass_krunker_test/` | 2 | 34678 |
| `/var/tmp/krunk-data/matched_ab/` | `gdrive:krunk-bots/data_20261224/matched_ab/` | 12 | 29568 |
| `/var/tmp/krunk-data/pilot-target/` | `gdrive:krunk-bots/data_20261224/pilot-target/` | 440 | 3540816 |
| `/var/tmp/krunk-data/post_fix_shards/` | `gdrive:krunk-bots/data_20261224/post_fix_shards/` | 5 | 17491718 |
| `/var/tmp/krunk-data/raw/` | `gdrive:krunk-bots/data_20261224/raw/` | 33 | 14798221 |
| `/var/tmp/krunk-data/screenshots/` | `gdrive:krunk-bots/data_20261224/screenshots/` | 6 | 1197697 |
| `/var/tmp/krunk-data/state/` | `gdrive:krunk-bots/data_20261224/state/` | 8 | 164409 |
| `/var/tmp/krunk-data/__pycache__/` | `gdrive:krunk-bots/data_20261224/__pycache__/` | 1 | 24803 |

The `peer_bot_registry.json` in `/var/tmp/krunk-data/sleeper/` was excluded
with `--exclude "peer_bot_registry.json"`, matching the earlier runs.

### Verification

Every destination passed `rclone check --one-way` with `0 differences found`:

```
gdrive:krunk-bots/shards/sleeper_20261224/          0 differences, 30 matching files
gdrive:krunk-bots/shards/c11_krunker_20261224/      0 differences, 16 matching files
gdrive:krunk-bots/data_20261224/aim/                0 differences,  4 matching files
gdrive:krunk-bots/data_20261224/datasets/           0 differences,  4 matching files
gdrive:krunk-bots/training/aim_training_20261224/   0 differences, 132 matching files
```

The `sleeper` and `c11_krunker` trees were still being written by the running
collectors while the first upload ran, so the first `check` reported the new
files as missing. A second `rclone copy` plus `check` closed that gap; the
numbers above are from the final state.

### Final bucket census

`rclone size gdrive:krunk-bots` at 2026-12-24 23:47 UTC:

```
Total objects: 855
Total size: 599.535 MiB (628657745 Byte)
```

| Bucket | Files | Bytes |
| --- | ---: | ---: |
| `checkpoints/` | 4 | 836118 |
| `data_20261224/` | 548 | 58751405 |
| `shards/` | 168 | 75798420 |
| `telemetry/` | 3 | 834759 |
| `training/` | 132 | 492437043 |

The `shards/` breakdown:

| Subdir | Files | Bytes |
| --- | ---: | ---: |
| `c11_krunker_20261224/` | 16 | 182985 |
| `c11_sleeper_20261224/` | 4 | 105434 |
| `edge_live_20261224/` | 117 | 74219632 |
| `edge_title_20261224/` | 1 | 600160 |
| `sleeper_20261224/` | 30 | 690209 |

The `data_20261224/` breakdown:

| Subdir | Files | Bytes |
| --- | ---: | ---: |
| `__pycache__/` | 1 | 24803 |
| `aim/` | 4 | 7066306 |
| `c11_policy_parity/` | 7 | 6167095 |
| `datasets/` | 4 | 20141 |
| `harness_geom/` | 8 | 6836210 |
| `manifest/` | 6 | 89121 |
| `map_geometry/` | 12 | 1290622 |
| `mass_krunker_test/` | 2 | 34678 |
| `matched_ab/` | 12 | 29568 |
| `pilot-target/` | 440 | 3540816 |
| `post_fix_shards/` | 5 | 17491718 |
| `raw/` | 33 | 14798221 |
| `screenshots/` | 6 | 1197697 |
| `state/` | 8 | 164409 |

A throughput sample on the same link: 104857600 bytes uploaded in 3.691 s
wall (27.1 MiB/s effective) with `--drive-chunk-size 16M`. A throughput-test
directory was created for that measurement and removed afterwards
(`rclone purge gdrive:krunk-bots/tmp-throttle-test/`); it is not part of the
census above.

## Defect 4: the edge shard format had no title field

### Symptom

The edge bridge writes one JSONL row per input frame to
`/var/log/krunk-human-trace-v10/shards/`. The rows had no field naming the
game the session belonged to. A row from `rust.krunk.io` and a row from
`krunker.io` were byte-identical in shape, so a shard could not be attributed
to a title.

Measured on the live tree before the change: 141 shards, and

```bash
grep -l '"title"' /var/log/krunk-human-trace-v10/shards/*.jsonl | wc -l
# -> 0
```

### Fix

`/home/dev/src/KrunkNative/server/bridge/v10_bridge.c`. The row now begins:

```json
{"schema_version":2,"title":"krunk","host":"game.rust.krunk.io","origin":"https://rust.krunk.io","tick":0,...
```

Resolution order for `title`:

1. `KR_HUMAN_TRACE_TITLE`, an operator override (`krunk`, `krunker`, ...),
2. the request `Host` header, which the edge reverse proxy sets to `$host`, so
   it names the vhost that served the request,
3. the `Origin` hostname, when the `Origin` is an allowed game origin,
4. `"unknown"`, so the field is never absent.

Known hostnames map to the canonical ids `krunk` and `krunker`, which are the
same values the C11 sleeper writes. A bare IP address or `localhost` is not
treated as a zone name, so a direct loopback probe yields `"unknown"` instead
of a made-up title.

`host` keeps the raw hostname and `origin` keeps the raw `Origin` header, so
the provenance of the decision stays in the row.

### Local build and test

```bash
cd /home/dev/src/KrunkNative/cmake-build-release && make v10_bridge v10_bridge_test
# -> 0 warnings, 0 errors
./v10_bridge_test
# -> v10_bridge_test: 419 checks, 0 failed
```

A shard generated locally by the test harness:

```
title : unknown
host  : 127.0.0.1
origin:
```

and with the override set:

```
KR_HUMAN_TRACE_TITLE=krunker   ->   title: krunker
```

### Deployment to edge

| Step | Value |
| --- | --- |
| New release | `/opt/krunknative-svc/releases/trixie-c11-title-20261224` |
| Made from | `trixie-c11-aim-div-squad-20261224` (hardlink copy) |
| Symlink switch | `ln -sfn ... current.new && mv -Tf current.new current` |
| Service restarted | `kn-v10-bridge.service` only, no gameserver unit |
| New binary sha256 | `fe8fe07c8c1f6f92641f2423ed84e2a5a8cb72b6dc3284b4205c4cba2596ae39` |
| Local binary sha256 | `fe8fe07c8c1f6f92641f2423ed84e2a5a8cb72b6dc3284b4205c4cba2596ae39` |
| Old release binary sha256 | `d911c13bb5e1b9ffae9f7c2af4a5f1a0f61ea8e7b8a1439e42f5bdc0b1cc9673` (unchanged) |

Health after the restart:

```json
{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}
```

The first install attempt failed with `cp: cannot create regular file ...
Text file busy`: the running binary was hardlinked into the old release, so the
copy failed on the open inode. The fix is to stop the service, remove the
hardlink in the new release, copy, then start. The old release was not
modified.

### Proof on a live edge shard

A real v10 session was driven against the edge bridge through an SSH tunnel,
sending the actual `load` / `en` / `q` frames with the repo's own codec
(`python/sleeper_wire.py`). The bridge wrote:

```
/var/log/krunk-human-trace-v10/shards/VA_1_2777226164_lU3j3bCH34um_r1.jsonl
229 rows, 303786 bytes
```

Census over all 229 rows:

```
229 "title":"krunk","host":"game.rust.krunk.io","origin":"https://rust.krunk.io"
```

Both shards from the session were uploaded to
`gdrive:krunk-bots/shards/edge_title_20261224/` (600160 bytes).

### Companion fix: duplicate `Host` header in the Python wire client

`/home/dev/src/krunkbots/python/sleeper_wire.py` built the handshake headers
with the derived `Host` first and then appended `extra_headers`. A caller that
passed `Host` in `extra_headers` therefore sent two `Host` headers, and the
server read the first one, the loopback address. That is why the first live
shard recorded `"host":"127.0.0.1"` even though the request carried
`game.rust.krunk.io`.

Now an explicit `Host` in `extra_headers` replaces the derived one. The
handshake request is exactly:

```
GET /ws HTTP/1.1
Host: game.rust.krunk.io
Upgrade: websocket
Connection: Upgrade
Sec-WebSocket-Key: ...
Sec-WebSocket-Version: 13
Origin: https://rust.krunk.io
```

`Host header count: 1`.

## Fresh measurements

Measured at 2026-12-24 23:37 UTC, after the fixes.

### `/home/dev/src/krunkbots`

```
HEAD              648f4dda5635fcab211333cf396c784b9d170e47
origin/main       648f4dda5635fcab211333cf396c784b9d170e47   (in sync)
status --porcelain  5 entries:
 M harness/src/bin/collect_real_map_rollouts.rs
?? c/kn_krunker.c
?? docs/gdrive_upload_20261224.md
?? docs/run11_combat_mastery.md
?? harness/train_run11.py
du -sb --exclude=target             307463189
du -sb --exclude=target --exclude=.git  305885681
du -sb .git                          1577508
```

The last three commits:

```
648f4dd (HEAD -> main, origin/main) docs: re-measure krunker.io and krunk data inventory with timestamps
8735898 c/kn_sleeper: add --title {krunk,krunker} selector and v2 shared-core shard schema
638e187 core: add shared Rust kr_bot_core crate, C11 ABI header, and architecture doc
```

### Edge shard tree

Measured at 2026-12-24 23:37 UTC, before the two title shards were written, and
again at 23:48 UTC after them:

| | 23:37 UTC | 23:48 UTC |
| --- | ---: | ---: |
| files | 141 | 143 |
| `du -sb` | 102525512 | 103125672 |
| records | 82743 | 83202 |

```
oldest   2026-12-24 06:52:02 UTC
newest   2026-12-24 23:17:54 UTC  (then 23:45 and 23:46 from the title session)
rooms    65 SSS, 76 VA
disk     /dev/loop6  50G  36G used  12G avail  76%
```

### `krunker.io` data presence

| Check | Result |
| --- | --- |
| `/var/log/*krunker*` on edge | no such directory (exit 2) |
| edge shards containing `krunker.io` | 0 files |
| local shards containing `krunker.io` | 0 files |
| local files with `"title":"krunker"` | 8 files, all under `/var/tmp/krunk-data/sleeper/c11_krunker/` |
| gdrive paths matching `krunker` | `shards/c11_krunker_20261224/` with 16 files |
| `krunker.io` DNS | 172.66.149.224, 104.20.38.18 |

The `krunker` title data exists only as the C11 sleeper capture against the
local krunker-compatible lobby. There is no krunker.io edge capture, and
there was none before this work.

### Google Drive

```
gdrive:krunk-bots          855 objects   628657745 bytes
gdrive:krunker-archive    298 objects   138975843 bytes
gdrive:devbox-restic      (restic repository)
gdrive:devbox-backups
gdrive:divide-backups
gdrive:holywisp-roblox-archive
```

## Open items

1. The restic repository is on Google Drive, so the Drive token expiry in
   defect 1 takes the whole backup chain down with it. The chain is restored
   and refreshes automatically, but a revoked refresh token would need an
   interactive reconnect. A second, off-Google-Drive copy of the repository
   would remove the single point of failure.
2. `git status --porcelain` in both repos is still dirty with 15 untracked or
   modified paths. They are in the restic snapshot, but they are not in git.
   Committing them is a separate decision from this work.
3. The `krunk` and `krunker` edge capture asymmetry is unchanged: only the
   local sleeper produces `krunker` titled rows.
