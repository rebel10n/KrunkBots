# krunker.io and Krunk Data Status (2026-12-24)

## 1. Scope and method

- Local host: `devbox` (user `dev`), timezone `-0500`
- Remote edge host: `root@172.16.5.10` (`ssh -o BatchMode=yes`), timezone `+0000`
- Cloud remote: `gdrive:` via read-only `rclone lsd` / `rclone size` / `rclone check --one-way`
- Earlier reading: board msgs `#620` and `#622` by `krunker-inventory`, stamped `2026-12-24 22:48:20Z`
- Fresh reading: local `2026-12-24 23:12:48Z` to `23:21:14Z`, edge `2026-12-24 23:12:54Z` to `23:19:16Z`, gdrive `2026-12-24 23:12:54Z` to `23:13:04Z`
- Method: read-only (`du -sb`, `find`, `stat`, `ls`, `git`, `grep`, `dig`, `curl`, `holywisp list`, `holywisp stats`, `rclone lsd`, `rclone size`, `rclone check`, `restic ls`, `restic snapshots`)
- Excluded: no file edits outside this doc, no service restarts, no `npm`/`npx`, no `rclone` mutations, no `rclone config reconnect`, no writes to `/home/dev/src/infra`

Every number below carries the reading it came from. The `#620`/`#622` values are labeled `earlier (22:48Z)`; the values taken on this pass are labeled `fresh` with the timestamp. Where a value did not move, that is stated, so a flat number reads as flat and not as a contradiction.

## 2. Direct answer: do we have any krunker.io data yet?

**No. Zero krunker.io telemetry exists anywhere right now, on any host, in any bucket.** The count of krunker.io records is `0`. Everything that exists today is krunk.io data, a local C11 test lobby, and KrunkNative server-side capture from edge. Hard evidence:

| check | command | result at fresh reading |
| --- | --- | --- |
| krunker.io shard dir on edge | `ls -d /var/log/*krunker*` (edge) | none, only `krunk-human-trace`, `krunk-human-trace-v10`, `krunknative` |
| krunker.io inside any edge shard | `grep -l "krunker\.io" /var/log/krunk-human-trace-v10/shards/*.jsonl` | `0` files |
| krunker.io inside any local shard | `grep -rl "krunker\.io" /var/tmp/krunk-data --include='*.jsonl'` | `0` files |
| krunker.io dir for the C11 sleeper | `test -d /var/tmp/krunk-data/sleeper/c11_krunker` | `c11_krunker MISSING` |
| krunker.io bucket path | `rclone lsd gdrive:krunk-bots/shards` | `c11_sleeper_20261224`, `edge_live_20261224` only, no krunker path |
| krunker.io served from edge | `grep -rn "krunker\.io" /etc/holywisp/sites-enabled/` (edge) | no `server_name krunker.io`, no `proxy_pass` for it. The single hit in `krunk.io.conf` is `return 307 https://krunker.io/;`, a redirect target, not a served zone |

Supporting facts:

- `krunker.io` DNS resolves to Cloudflare (`172.66.149.224`, `104.20.38.18`), same as `krunker.party` and `matchmaker.krunker.io`. Edge serves `krunk.io` and `wisp.baby` at `91.199.82.174`, so krunker.io traffic does not land on edge.
- The C11 sleeper already carries the plumbing for it: `kn_sleeper.c` parses `--title krunk` and `--title krunker` into `TITLE_PROFILE_KRUNK` and `TITLE_PROFILE_KRUNKER`, writes `title` into the shard header and into the `state` and `stuck` records, and `--self-test` asserts the krunker title path. What is missing is a real krunker.io session, so no shard has been produced for that title.
- The shared-core v2 shard schema the C11 writer emits carries `title` as a field. The edge server-side shards do **not** have a `title` field at all: `grep -oh '"title":"[a-z]*"'` over every edge shard returns nothing. Edge shards are therefore not attributable to krunker.io or krunk.io by title; they come from the KrunkNative game server units on edge (`kn-gameserver@1` through `kn-gameserver@16`, all `active running`).

What does exist, by title:

| dataset | where | count | format | title |
| --- | --- | ---: | --- | --- |
| Edge server capture | edge `/var/log/krunk-human-trace-v10/shards/`, mirror `/var/tmp/krunk-data/edge_shards_live/`, copy `gdrive:krunk-bots/shards/edge_live_20261224/` | 141 shards / 82743 records on edge, 117 shards / 64216 records mirrored locally | `schema_version` 2, `source` `server_auth`, `is_human` false, room prefixes `SSS` (65) and `VA` (76) | no `title` field present |
| C11 local test lobby | `/var/tmp/krunk-data/sleeper/c11/sleeper_c11_21355_1798148842.jsonl` | 1 file, 1053 records (`meta` 1, `spawn` 9, `player_info` 7, `state` 1032, `stuck` 3, `summary` 1) | `schema` `c11_sleeper_v1`, host `127.0.0.1` port `21355`, lobby `candy_heist-dom-c11` | not the v2 schema, no title field |
| Verified episode archive | `/var/tmp/krunk-data/sleeper/sleeper_1798098438267.jsonl.verified.npz` | 25 arrays (`tick`, `t_ms`, `pos`, `vel`, `yaw`, `pitch`, `hp`, `damage_taken`, `damage_dealt`, `episode_*`, `metadata_json`, and more) | npz | no title field |
| Trained policy weights | `/var/tmp/krunk-data/aim_training/` | 132 files | `.krbot` KRBOT1 and json | n/a |

## 3. /var/tmp/krunk-data/ breakdown

Fresh reading: `2026-12-24 23:19:24Z`. Local wall clock below is `-0500`, so `2026-12-24+16:03:55` is `21:03:55Z`.

Earlier reading (`#620`, `22:48:20Z`) listed 20 subdirectories and 37 loose files. Fresh reading shows **21 subdirectories and 39 loose files**. The new directory is `kr_bot_core_target/`, and the 2 new loose files are `c_abi_test` (5379080 B) and `kn_sleeper` (56512 B), both build outputs of the shared core work.

| dir | files earlier (22:48Z) | du -sb earlier (22:48Z) | files fresh (23:19Z) | du -sb fresh (23:19Z) | oldest mtime (fresh) | newest mtime (fresh) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `__pycache__/` | 1 | 24803 | 1 | 24803 | 2026-12-24 16:03:55 | 2026-12-24 16:03:55 |
| `aim/` | 4 | 7066306 | 4 | 7066306 | 2026-12-24 03:03:01 | 2026-12-24 03:03:09 |
| `aim_training/` | 132 | 492437043 | 132 | 492437043 | 2026-12-24 03:04:49 | 2026-12-24 17:15:14 |
| `c11_policy_parity/` | 7 | 6167095 | 7 | 6167095 | 2026-12-24 07:32:57 | 2026-12-24 07:36:40 |
| `datasets/` | 4 | 20141 | 4 | 20141 | 2026-12-24 02:49:11 | 2026-12-24 02:51:33 |
| `edge_shards_live/` | 117 | 74219632 | 117 | 74219632 | 2026-12-24 01:52:02 | 2026-12-24 15:05:00 |
| `harness_geom/` | 8 | 6836210 | 8 | 6836210 | 2026-12-24 07:45:14 | 2026-12-24 07:47:41 |
| `kr_bot_core_target/` | (not present) | - | 123 | 35764754 | 2026-12-24 18:04:47 | 2026-12-24 18:04:48 |
| `krunknative-deploy/` | 11919 | 646525219 | 11919 | 646525219 | 2026-12-24 16:42:19 | 2026-12-24 16:42:46 |
| `manifest/` | 6 | 89121 | 6 | 89121 | 2026-12-24 02:49:11 | 2026-12-24 02:51:33 |
| `map_geometry/` | 12 | 1290622 | 12 | 1290622 | 2026-12-24 07:46:34 | 2026-12-24 08:52:16 |
| `mass_krunker_test/` | 2 | 34678 | 2 | 34678 | 2026-12-24 15:54:39 | 2026-12-24 15:54:39 |
| `matched_ab/` | 12 | 29568 | 12 | 29568 | 2026-12-24 07:32:00 | 2026-12-24 07:43:49 |
| `pilot-target/` | 440 | 3540816 | 440 | 3540816 | 2026-12-24 02:51:33 | 2026-12-24 02:51:38 |
| `post_fix_shards/` | 5 | 17491718 | 5 | 17491718 | 2026-12-24 07:32:03 | 2026-12-24 07:35:21 |
| `raw/` | 33 | 14798221 | 33 | 14798221 | 2026-12-24 02:49:09 | 2026-12-24 02:49:10 |
| `screenshots/` | 6 | 1197697 | 6 | 1197697 | 2026-12-24 07:33:09 | 2026-12-24 07:34:55 |
| `shards/` | 0 | 0 | 0 | 0 | (empty) | (empty) |
| `sleeper/` | 9 | 181139 | 9 | 181139 | 2026-12-24 02:47:28 | 2026-12-24 16:48:07 |
| `state/` | 8 | 164409 | 8 | 164409 | 2026-12-24 02:51:33 | 2026-12-24 02:51:38 |
| `tmp/` | 0 | 0 | 0 | 0 | (empty) | (empty) |
| (top-level loose files) | 37 | 6652472 | 39 | 12088064 | 2026-12-24 02:47:29 | 2026-12-24 18:07:51 |

Totals:

| metric | earlier (22:48Z) | fresh (23:19Z) |
| --- | ---: | ---: |
| `du -sb /var/tmp/krunk-data` | not recorded | `1319967256` |
| total files | not recorded | `12887` |
| subdirectories (maxdepth 1, excl. self) | 20 | 21 |
| top-level loose files | 37 | 39 |
| local mirror `edge_shards_live` records | not recorded | `64216` (`cat *.jsonl | wc -l`) |

Note: `find -printf '%T+'` emits local wall-clock time (`-0500` on devbox), so the local mtimes above are `2026-12-24` local timestamps and match `#620` verbatim for every directory that did not change.

## 4. /var/tmp/krunk-data/sleeper/ detail (fresh 2026-12-24 23:12:48Z)

`c11_krunker/` does **not** exist under `/var/tmp/krunk-data/sleeper/` at measurement time. Only `c11/` and `live/` exist. This is unchanged from `#620`/`#622`.

| path | bytes | mtime (local -0500) |
| --- | ---: | --- |
| `c11/candy_heist.cfg` | 210 | 2026-12-24 16:47:22.211921488 |
| `c11/peer_bot_registry.json` | 2167 | 2026-12-24 16:48:07.598389964 |
| `c11/server_21355.log` | 1197 | 2026-12-24 16:48:07.602221885 |
| `c11/sleeper_c11_21355_1798148842.jsonl` | 102983 | 2026-12-24 16:48:07.597221932 |
| `c11/summary_21355.json` | 1044 | 2026-12-24 16:48:07.598434918 |
| `live/config.json` | 1543 | 2026-12-24 15:42:14.402544001 |
| `live/sleeper_1798144934502.jsonl.gz` | 20 | 2026-12-24 15:42:39.538302179 |
| `sleeper_1798098438267.jsonl.gz` | 55379 | 2026-12-24 02:47:28.342322548 |
| `sleeper_1798098438267.jsonl.verified.npz` | 16596 | 2026-12-24 02:47:28.617320072 |

Subtotals (fresh): `c11/` = 5 files / 107601 B; `live/` = 2 files / 1563 B; top-level loose = 2 files / 71975 B; `sleeper/` total = 9 files / 181139 B. Identical to the `#620` and `#622` readings, so this area is static.

## 5. Repositories (fresh 2026-12-24 23:19:25Z)

### /home/dev/src/krunkbots/

- Git HEAD: `873589892c4b4894fd7cd4f0dc4b8d1d495f9b54` (branch `main`). Earlier reading had `dc419093f5c16e7ae2ef1770462996613bddf32d`, so two commits landed since `22:48Z`: `638e187 core: add shared Rust kr_bot_core crate, C11 ABI header, and architecture doc` and `8735898 c/kn_sleeper: add --title {krunk,krunker} selector and v2 shared-core shard schema`
- `git rev-parse origin/main` = `873589892c4b4894fd7cd4f0dc4b8d1d495f9b54`, so local HEAD is in sync with the pushed remote and `git log --oneline origin/main..HEAD` is empty
- `git status --porcelain | wc -l` = `5`. The earlier `22:48Z` value was `4`; the new line is this doc, `?? docs/krunker_io_data_status_20261224.md`
- Remote: `origin git@github.com:rebel10n/KrunkBots.git` for both fetch and push. `github2` is a separate SSH host alias with a different key (`~/.ssh/haveajew_ed25519`) and is not used here.
- Signing: `commit.gpgsign=true`, `gpg.format=ssh`, `user.signingkey=~/.ssh/id_projects_rsa`, `user.name=David Reed`, `user.email=reedswork@proton.me`. The last commit verifies as `G` (good signature) by `reedswork@proton.me`.

| metric | earlier (22:48Z) | fresh (23:19Z) |
| --- | ---: | ---: |
| `du -sb --exclude=target .` (incl. `.git`) | 307216217 | `307342502` |
| `du -sb --exclude=target --exclude=.git .` | 305705026 | `305784264` |
| `.git` `du -sb` | 1511191 | `1558238` |

| subdir | files earlier (22:48Z) | du -sb earlier (22:48Z) | files fresh (23:19Z) | du -sb fresh (23:19Z) |
| --- | ---: | ---: | ---: | ---: |
| `docs/` | 114 | 4380997 | 116 | 4414387 |
| `harness/` (all-in, incl. `target`) | 3861 | 1986341999 (file-size sum) | 3861 | 1882581460 |
| `harness/target/` | 3083 | 1583370696 | 3083 | 1583370696 |
| `python/` | 69 | 1892795 | 69 | 1892795 |
| `c/` | 3 | 67195 | 3 | 76546 |
| `data/` | 2 | 14916 | 2 | 14916 |
| `outputs/` | 0 | 0 | 0 | 0 |
| `colab/` | 3 | 137448 | 3 | 137448 |
| `crates/` | (not present) | - | 5 | 20586 |
| `include/` | (not present) | - | 1 | 15911 |

`harness/target/` is `3083` of the `3861` files in `harness/`. The `harness/` figure changed because build artifacts were rewritten; `harness/target/` itself is byte-identical to the earlier reading.

### /home/dev/src/KrunkNative/

- Local HEAD `86d989e91a38d977010b52ca2d151bfcd337215f`, `origin/main` `88a661fb07221127e9269ec8eeaf9430263c9e24`
- `git rev-list --left-right --count HEAD...origin/main` = `0	4`, so the local checkout is **4 commits behind** origin/main and 0 ahead. `git log --oneline HEAD..origin/main` shows `88a661fb bots: unify bot_diversity, bot_squad, and human-like aim onto main`, `0ce3d1e7 bots: keep roaming when weapon attack is locked by map scripts`, `e0ca2a22 bots: smoother hop/path fluency and team callout/escort coordination`, `598fcf3a bots: generic pickup/mode fallback for event maps and per-shot bot_test metrics`
- `git status --porcelain | wc -l` = `24`, same count as the earlier `22:48Z` reading
- `origin` fetch URL is `git@github.com:rebel10n/KrunkNative.git`, push URL is `https://github.com:rebel10n/KrunkNative.git`. Not changed by this pass.
- `du -sb` = `5022153713`. Earlier values: `5023948031` at `#620`, `5023050872` at `23:03Z`. Excluding `cmake-build-release`, `cmake-build-web`, `dist`, `assets`: `786263553`, earlier `788057871` at `#620` and `787160712` at `23:03Z`.
- Deployment clone `/var/tmp/krunk-data/krunknative-deploy/` is a clean checkout of `git@github.com:rebel10n/KrunkNative.git` at `0ce3d1e7543a8f2a0b099e3737c5206362720920`, `git status --porcelain` = `0` lines.

## 6. Edge 172.16.5.10 (fresh 2026-12-24 23:12:54Z to 23:19:16Z)

### /var/log/krunk-human-trace-v10/shards/

This is a live counter. It moved three times during this pass, so all readings are recorded.

| reading | files | `du -sb` | oldest file | newest file |
| --- | ---: | ---: | --- | --- |
| earlier `#622` at `22:48:20Z` | 123 | 86055576 | `VA_1_2716405984_nDUqRNvYdQBQ_r1.jsonl` (11545 B) @ `2026-12-24T06:52:02+00:00` | `VA_fyz64_2773273464_7ld9UGfEOxZn_r1.jsonl` (3629098 B) @ `2026-12-24T22:40:08+00:00` |
| earlier `23:03:52Z` | 126 | 101962882 | same oldest | `VA_fyz64_2774711795_JSlpTWIsqM8d_r1.jsonl` (16384 B) @ `2026-12-24T23:03:51+00:00` |
| fresh `23:12:54Z` | 135 | 102277950 | same oldest | `VA_fyz64_2775249389_RIAT858wAqRy_r1.jsonl` (24576 B) @ `2026-12-24T23:12:54+00:00` |
| fresh `23:15:42Z` | 138 | 102414001 | same oldest | `VA_fyz64_2775364350_oRIK8oJ2vKHN_r1.jsonl` @ `2026-12-24T23:15:42+00:00` |
| fresh `23:18:11Z` | 141 | 102525512 | same oldest | `VA_fyz64_2775530967_AW8iOuEmrmJn_r1.jsonl` (58632 B) @ `2026-12-24T23:17:54+00:00` |

- Total records across all edge shards at `23:18:11Z`: `82743` (`cat *.jsonl | wc -l`); `82671` at `23:15:41Z`
- Room prefix census at `23:18:37Z`: `65 SSS`, `76 VA`, total `141`. The local mirror `/var/tmp/krunk-data/edge_shards_live/` holds `65 SSS`, `52 VA`, total `117`, so the VA rooms are the ones still arriving.
- Edge disk: `/dev/loop6` 50 G, 36 G used, 12 G avail, 76 percent. The trace tree is `102525512` B total, so edge is not disk-constrained yet.
- Edge has no `rclone` binary and no `/root/.config/rclone`, so the edge host cannot push to gdrive by itself. Any upload has to run from devbox.
- `find /var/log/krunk-human-trace-v10/shards/ -newermt "2026-12-24 15:05:01"` returned `25` files / `41386810` B at `23:13:40Z`: shards produced after the local mirror snapshot was taken.

### /etc/holywisp/sites-enabled/ krunk entries (fresh 2026-12-24 23:12:54Z)

| file | type | bytes | mtime (UTC) |
| --- | --- | ---: | --- |
| `beta-krunk-io.conf` | regular | 7400 | 2026-12-24 07:19 |
| `beta-krunk-io.conf.bak-20261224T010554Z` | regular | 5922 | 2026-12-24 00:04 |
| `beta-krunk-io.conf.prev` | symlink -> `sites-available/beta-krunk-io.conf` | 48 | 2026-12-23 15:43 |
| `beta-krunk-io.conf.prev-v10bridge` | regular | 5433 | 2026-12-23 23:16 |
| `krunk.io.conf` | symlink -> `sites-available/krunk.io.conf` | 43 | 2026-12-23 07:37 |
| `krunkrust.conf` | symlink -> `sites-available/krunkrust.conf` | 44 | 2026-12-24 05:27 |

Unchanged from `23:03:51Z`. `holyunblocker.conf` (holyunb.locker) is also present in `sites-enabled/`. `estro.help` is **not** served from edge. `grep -rn "krunker\.io" /etc/holywisp/sites-enabled/` returns nothing at `23:19:14Z`.

Server names actually served (fresh, `krunk.io.conf` and `beta-krunk-io.conf`):

- `beta-krunk-io.conf`: `rust.krunk.io` (line 5), `game.rust.krunk.io` (124), `gapi.krunk.io api.krunk.io` (159), `auth.krunk.io staging.krunk.io social.krunk.io` (196), `assets.krunk.io` (218). `proxy_pass` targets `127.0.0.1:18791`, `127.0.0.1:8085`, `127.0.0.1:8084`.
- `krunk.io.conf`: `krunk.io www.krunk.io` (20), `coordinator.krunk.io coordinator.krunker.party` (54), `matchmaker.krunk.io matchmaker.krunker.party` (122), `play.krunk.io` (218), `dl.krunk.io` (237), `krunker.party` (267), `kru.eli.gift` (276), `krunker.zip` (284), `ashburn-1.krunk.io` .. `ashburn-9.krunk.io` (310).

### holywisp list (fresh 2026-12-24 23:16:01Z)

`Host: edge | Services: 17/18 online (1 down: estrogen-email) | Sites: 24 | Links: 104 total (20 private, 84 public)`. The earlier readings in this doc said `5/5 online`; the count changed because the newer holywisp build reports every registered service, not just the five it used to report. The krunk rows are the same set:

- `beta-krunk-io` `[PUBLIC]`: `rust.krunk.io`, `game.rust.krunk.io`, `gapi.krunk.io`, `api.krunk.io`, `auth.krunk.io`, `staging.krunk.io`, `social.krunk.io`, `assets.krunk.io`
- `krunk.io` `[PUBLIC]`: `krunk.io`, `www.krunk.io`, `coordinator.krunk.io`, `coordinator.krunker.party`, `matchmaker.krunk.io`, `matchmaker.krunker.party`, `play.krunk.io`, `dl.krunk.io`, `krunker.party`, `kru.eli.gift`, `krunker.zip`, `ashburn-1.krunk.io` .. `ashburn-5.krunk.io`
- `krunkrust` `[PRIVATE]`: `krunkrust.int.eli.gift`
- `int.eli.gift` `[PRIVATE]`: `krunk.int.eli.gift`, `wispbaby.int.eli.gift`, `holyunb.int.eli.gift`
- `holyununblocker` `[PUBLIC]`: `holyunb.locker`, `www.holyunb.locker`, `byod.holyunb.locker`, `*.holyunb.locker`

### holywisp stats

All counters are relative to the holywisp process start, not machine boot. The edge holywisp restarted at `2026-12-24 22:51:57` (`ps -o lstart=`), so the `23:03:51Z` and `23:16:23Z` samples share one epoch.

| reading | uptime | Conns | Streams | Bytes | Defense |
| --- | --- | --- | --- | --- | --- |
| `#622` at `22:48:20Z` (epoch `22:28:31`) | 19m 48s | 392 active / 9721 total (WS 285/2057, WT 7/29) | 1928 active / 30809 total | in 568.16 MB / out 54.84 GB (55.39 GB) | refused 0, blocked 7 (filter 0, egress 7) |
| fresh `23:03:51Z` (epoch `22:51:57`) | 11m 53s | 514 active / 6119 total (WS 289/1407, WT 11/31) | 2104 active / 19651 total | in 343.83 MB / out 33.37 GB (33.70 GB) | refused 0, blocked 0 |
| fresh `23:16:23Z` (edge, `--url http://127.0.0.1:6001/stats`) | 24m 25s | 561 active / 10924 total (WS 302/2417, WT 7/51) | 1803 active / 36128 total | in 714.70 MB / out 54.95 GB (55.65 GB) | refused 0, blocked 0 |
| fresh `23:18:39Z` (`--url https://wisp.baby`, 37 ms ping) | 26m 41s | 713 active / 12130 total (WS 309/2604, WT 8/52) | 1858 active / 38962 total | in 779.93 MB / out 58.34 GB (59.10 GB) | refused 0, blocked 0 |

Edge holywisp memory `14.1 percent (1.98 GB / 14.00 GB)`, WARP `ok`. The devbox local holywisp is a different instance on `127.0.0.1:8790` (4 workers, uptime `3h 0m`, WARP `off`, `1 active / 58 total` conns).

The `holywisp stats --url https://wisp.baby` failure recorded in `#620`/`#622` is **no longer reproducing**: at `23:18:39Z` the same command returned live stats from `https://wisp.baby` with a 37 ms ping.

### devbox local ports

`ss -ltnp` at `23:16:01Z`: the local holywisp instance listens on `127.0.0.1:8790`. Nothing listens on `51680` or `5168` from this shell's point of view, and `curl` to ports `6000` through `6005` and `6060` on `127.0.0.1` all returned `000`.

## 7. gdrive read-only (fresh 2026-12-24 23:12:54Z to 23:13:04Z)

Both target buckets are **byte-identical to the `#620` reading** (`krunk-bots` 128 objects / 75995943 B, `krunker-archive` 298 objects / 138975843 B). Nothing has been uploaded since `2026-12-24 17:21:17`.

| bucket | path | objects | bytes | dir mtime |
| --- | --- | ---: | ---: | --- |
| `krunk-bots` | `shards/c11_sleeper_20261224` | 4 | 105434 | 2026-12-24 17:07:56 |
| `krunk-bots` | `shards/edge_live_20261224` | 117 | 74219632 | 2026-12-24 17:07:39 |
| `krunk-bots` | `telemetry/shards` | 3 | 834759 | 2026-12-23 11:55:57 |
| `krunk-bots` | `checkpoints/run10b_20261224` | 4 | 836118 | 2026-12-24 17:07:58 |
| `krunk-bots` | **bucket total** | **128** | **75995943** (72.475 MiB) | 2026-12-24 17:07:58 |
| `krunker-archive` | `main/P2UQp` | 38 | 4897697 | 2026-12-23 10:43:29 |
| `krunker-archive` | `beta/3ab2443a53bad633` | 85 | 44710988 | 2026-12-23 15:44:56 |
| `krunker-archive` | `beta/6122581b8d1921c4` | 86 | 44767635 | 2026-12-24 17:21:17 |
| `krunker-archive` | `beta/85308aed51249f03` | 84 | 44598548 | 2026-12-23 10:44:04 |
| `krunker-archive` | **bucket total** | **298** | **138975843** (132.538 MiB) | 2026-12-24 10:44:03 |

Full bucket list on the account at `23:14:27Z`: `devbox-backups`, `devbox-restic`, `divide-backups`, `holywisp-roblox-archive`, `krunk-bots`, `krunker-archive`.

Integrity check of the shard mirror, `rclone check --one-way /var/tmp/krunk-data/edge_shards_live/ gdrive:krunk-bots/shards/edge_live_20261224/` at `23:13:36Z`:

```
2026/12/24 18:13:36 NOTICE: Google drive root 'krunk-bots/shards/edge_live_20261224': 0 differences found
2026/12/24 18:13:36 NOTICE: Google drive root 'krunk-bots/shards/edge_live_20261224': 117 matching files
```

The 117 files in gdrive match the local mirror on name and size exactly (the joined name+size comparison reports `0` mismatches). The edge itself has `141` shards, so `24` shards / `28271824` B exist on edge and have **never** been uploaded.

## 8. Archive check: what survives a wiped box

### Survives

| what | where it lives | size | verified how |
| --- | --- | ---: | --- |
| Krunk bot shards, c11 sleeper output, telemetry, run10b checkpoints | `gdrive:krunk-bots/` | 128 objects / 75995943 B | `rclone size`, `rclone check --one-way` 0 differences |
| Game archives | `gdrive:krunker-archive/`, also mounted read-only at `/mnt/krunker-archive` | 298 objects / 138975843 B | `rclone size`; `du -sb /mnt/krunker-archive` = 138975843 |
| Archive index with per-row sha256 | `/mnt/krunker-archive/index.tsv` | 488 B, 4 rows | `cat` shows `main P2UQp` plus 3 `beta` rows, each with a sha256 |
| krunkbots source and history | `git@github.com:rebel10n/KrunkBots.git`, `origin/main` = `8735898` | - | `git rev-parse origin/main` equals local HEAD; `git log origin/main..HEAD` empty |
| KrunkNative source and history | `git@github.com:rebel10n/KrunkNative.git`, `origin/main` = `88a661fb` | - | `git rev-list --left-right --count HEAD...origin/main` = `0 4`, origin is ahead |
| Krunk edge and infra config | `gdrive:devbox-restic` snapshot `a53ac33f` | 7 krunk-related paths under `/home/dev/src/infra` | `restic ls latest | grep src/infra | grep krunk` |

The `/mnt/krunker-archive` mount is a live systemd unit `mnt-krunker\\x2darchive.mount`, `active mounted`, source `gdrive:krunker-archive`, fstype `fuse.rclone`, options `ro,nosuid,nodev,relatime,user_id=1000,group_id=1000`. It is read-only by construction.

### Does not survive a wiped devbox

| what | size at risk | why |
| --- | ---: | --- |
| `/var/tmp/krunk-data` as a whole | `1319967256` B across `12887` files | only `75995943` B of it is in gdrive, that is `5.76 percent`. `1243971313` B would be lost. `aim_training` alone is `492437043` B (37 percent of the tree) and exists only on this box. |
| `/var/tmp/krunk-data/aim_training/` (132 files, trained policy weights) | 492437043 B | not in gdrive, not in restic |
| `/var/tmp/krunk-data/datasets/`, `pilot-target/`, `harness_geom/`, `map_geometry/`, `post_fix_shards/`, `raw/`, `state/`, `screenshots/`, `matched_ab/`, `aim/`, `c11_policy_parity/`, `manifest/`, `mass_krunker_test/` (13 dirs) | 58726602 | not in gdrive, not in restic. Excludes `aim_training` (own row) and the `krunknative-deploy/` (646525219) and `kr_bot_core_target/` (35764754) build trees, which are a git clone and cargo output. |
| `/var/tmp/krunk-data/sleeper/sleeper_1798098438267.jsonl.verified.npz` (25 arrays) | 16596 B | not in gdrive, not in restic |
| sleeper data not in gdrive | 75705 B | gdrive holds only 4 of the 9 sleeper files; the `.gz`, the `.npz`, and `live/config.json` are local only |
| `/var/tmp/krunk-data/krunknative-deploy/` (11919 files, clean git clone of KrunkNative at `0ce3d1e7`) | 646525219 | not in gdrive, not in restic. Recoverable from git at `origin/main` = `88a661fb`, but the exact deploy tree at `0ce3d1e7` is only local. |
| `/var/tmp/krunk-data/kr_bot_core_target/` (123 files, cargo output) | 35764754 | not in gdrive, not in restic. Rebuildable from `crates/kr_bot_core/`. |
| krunkbots uncommitted work | 4 paths | `harness/src/bin/collect_real_map_rollouts.rs` modified; `docs/gdrive_upload_20261224.md`, `docs/run11_combat_mastery.md`, `harness/train_run11.py` untracked |
| KrunkNative local-only paths | 2 paths | untracked `data/` and untracked `test_gl_backend.ppm` (a render artifact). Every modified tracked path already exists in `origin/main`. |
| 24 edge shards never uploaded | 28271824 B | edge has no `rclone`; the gdrive copy is 117 of 141 shards |

Restic coverage proof (`restic ls latest`, repository `rclone:gdrive:devbox-restic`, snapshot `a53ac33f` of `2026-12-22 22:50:00`):

- paths matching `src/krunkbots`: `0`
- paths matching `src/KrunkNative`: `0`
- paths matching `var/tmp`: `0`
- paths matching `src/infra` with `krunk`: `7`

So the nightly restic backup does **not** cover the bot data tree or either repo. It covers `/home/dev/.claude/projects`, `/home/dev/.gemini/antigravity`, `/home/dev/.gemini/config`, `/home/dev/Fetched`, `/home/dev/archive`, `/home/dev/src/infra`, `/home/dev/src/vibeos/public/vibedos-states`.

### Two live problems found in the archive path

1. **The nightly devbox backup is failing and has been for 19 hours.** `systemctl --user status holygdrive-backup.service` shows `Active: failed (Result: exit-code) since Wed 2026-12-23 22:50:56 EST; 19h ago`, `Main PID: 3551838 (code=exited, status=1/FAILURE)`. The exact error from `/home/dev/.local/state/holygdrive-backup/backup.log`:
```
rclone: 2026/12/23 22:50:56 CRITICAL: Failed to create file system for "gdrive:devbox-restic": couldn't find root directory ID: Get "https://www.googleapis.com/drive/v3/files/root?alt=json&fields=id&prettyPrint=false&supportsAllDrives=true": couldn't fetch token: invalid_grant: maybe token expired? - try refreshing with "rclone config reconnect gdrive{84KcY}:"
{"message_type":"exit_error","code":1,"message":"Fatal: unable to open repository at rclone:gdrive:devbox-restic: error talking HTTP to rclone: exit status 1"}
```
   The last successful snapshot is `a53ac33f` from `2026-12-22 22:50:00`, so the newest restic snapshot is about 2 days stale. `holygdrive-backup.timer` is still armed for `2026-12-24 22:46:06 EST`. The `gdrive` token in `/home/dev/.config/rclone/rclone.conf` still served reads for `krunk-bots` and `krunker-archive` during this pass, so the `22:50:56` failure was token-side, not bucket-side. `rclone config reconnect` was **not** run: it is a state change outside the read-only scope of this pass.
2. **The gdrive bucket `krunk-bots` is not mounted locally**, only `krunker-archive` is. There is no `krunk-bots` mount unit, so the bot data in gdrive is reachable only through `rclone` commands.

### Retention rules that matter

- `/usr/lib/tmpfiles.d/tmp.conf`: `q /var/tmp 1777 root root 30d`. systemd-tmpfiles will clear `/var/tmp` entries older than 30 days. Everything in `/var/tmp/krunk-data` is dated `2026-12-24`, so nothing is at risk yet, but there is no backup that would replace it.
- `/var/log/krunk-human-trace-v10/` on edge has no logrotate rule (`/etc/logrotate.d/` has no krunk entry), so edge shards accumulate until the disk fills. Edge root is at 76 percent with 12 G free.

## 9. Gaps and blockers

- No krunker.io telemetry exists: 0 records, 0 shards, no bucket path, no edge vhost, no `c11_krunker/` output dir. The code path for it exists (`--title krunker` in `kn_sleeper.c`, `KR_BOT_PROFILE_KRUNKER_IO=2` in `include/kr_bot_core.h`), but nothing has been run against a real krunker.io session.
- Edge shards are not attributable by title: the server-side writer emits no `title` field, so krunk.io and krunker.io records would look identical in those shards.
- `krunker.io` is not in master's Cloudflare account `stupid projects` (`b8f73a75c87e179944b503ca5450860c`), which owns exactly `eli.gift`, `estro.help`, `holyunb.locker`, `krunker.party`, `wisp.baby`. `krunker.io` resolves to Cloudflare IPs but is served by the upstream product, not by master's edge.
- `krunker.io` matchmaker is Cloudflare Turnstile gated: `HTTP/2 400 {"error":"CaptchaRequired"}` (`cf-ray a6f269da2eb92913-IAD`) on `https://matchmaker.krunker.io/seek-game`.
- `holywisp stats --url https://wisp.baby` no longer fails. It worked at `23:18:39Z` with a 37 ms ping. The earlier `Connection timed out` was transient.
- `holywisp list --remote-only` still returns nothing useful: scope `remote`, `Services: 0/0 online`, `Sites: 0`, `Links: none found in /etc/holywisp/sites-enabled`. The krunk rows only resolve under plain `holywisp list` (scope all).
- Devbox disk is at 90 percent: `/dev/loop2` 295 G, 252 G used, 30 G avail. Edge disk is at 76 percent: `/dev/loop6` 50 G, 36 G used, 12 G avail.
- Devbox swap is full: `12Gi` total, `12Gi` used, `130Mi` free. RAM is `90Gi` total, `66Gi` available. The local holywisp instance reports `6.75 GB` cgroup memory.
- Edge cannot upload by itself: no `rclone` binary, no rclone config on `root@172.16.5.10`.

## 10. What changed on this pass

Doc only: `/home/dev/src/krunkbots/docs/krunker_io_data_status_20261224.md`. No other file was created, modified, or deleted. No `rclone` mutation, no service restart, no `npm`, no writes to `/home/dev/src/infra`, no `rclone config reconnect`.

<!-- CAPTURE_SECTION -->
