# KrunkNative CI disk and temp hygiene report (2026-12-24)

## Incident

`rebel10n/KrunkNative` `main` run `6b2d12eb-86f8` (sha `86d989e91a38d977010b52ca2d151bfcd337215f`) failed the `build` step with exit code `2` after 14,988 ms:

```text
/tmp/holywisp-ci/work/warm-krunk-86d989e91a38d977010b52ca2d151bfcd337215f/shared/src/bots.c:2279:1: fatal error: closing dependency file CMakeFiles/gltf_test.dir/shared/src/bots.c.o.d: No space left on device
/tmp/holywisp-ci/work/warm-krunk-86d989e91a38d977010b52ca2d151bfcd337215f/shared/src/chat_commands.c:3065:1: fatal error: closing dependency file CMakeFiles/gltf_test.dir/shared/src/chat_commands.c.o.d: No space left on device
/tmp/holywisp-ci/work/warm-krunk-86d989e91a38d977010b52ca2d151bfcd337215f/shared/src/game_config.c:2249:1: fatal error: closing dependency file CMakeFiles/gltf_test.dir/shared/src/game_config.c.o.d: No space left on device
```

Root causes found on 2026-12-24:

1. `/tmp` (tmpfs, 24G) held 39 stale `/tmp/krunk-*` test directories totaling 3,922,380 KB (3.8G) plus `/tmp/holywisp-ci` at 7.0G (4.8G live `out/6b2d1249-4cf9` + 2.2G `work/warm-*` + 83 empty finished `out/*` dirs).
2. In `/home/dev/src/holyWisp/src/mcp/hw_ci.c`, `run_cross_target()` removed `/tmp/holywisp-ci/out/<runId>/<target>` and `/tmp/holywisp-ci/wine/<runId>` without removing the parent `/tmp/holywisp-ci/out/<runId>` directory.
3. `ci_prune_worktrees_now()` only pruned `work/`. It never pruned orphaned `out/` or `wine/` directories, and `hw_ci_engine_start()` ran no startup prune.
4. No free-space check ran before CI build steps, so a full `/tmp` failed deep inside compiler `.o.d` writes.

## Disk usage before and after cleanup

Before cleanup (`df -h` at start of inspection):

```text
Filesystem              Size  Used Avail Use% Mounted on
/dev/loop2              295G  259G   23G  92% /
tmpfs                    24G   18G  6.1G  75% /tmp
```

Immediately before deleting the `/tmp/krunk-*` dirs:

```text
Filesystem      Size  Used Avail Use% Mounted on
tmpfs            24G   18G  6.6G  73% /tmp
/dev/loop2      295G  259G   22G  93% /
```

Immediately after deleting the 39 stale `/tmp/krunk-*` dirs and 83 empty `/tmp/holywisp-ci/out/*` dirs:

```text
Filesystem      Size  Used Avail Use% Mounted on
tmpfs            24G   14G   11G  58% /tmp
/dev/loop2      295G  259G   22G  93% /
```

After live `krunkrust` run `6b2d1249-4cf9` finished and released its 4.8G `out/` target dir, `/tmp` reached 15G free (42% used). During the two subsequent concurrent `krunkrust` runs (`6b2d14d7-fb28` and `6b2d154c-f0`), `/tmp` stood at 12G used and 13G free (48% used).

`/home/dev/.cache/krunkbots` remained at `973M` (under the 1 GB cap).

### Top `/home/dev` and `/home/dev/.cache` consumers (observed, not deleted)

| Path | Size |
| --- | --- |
| `/home/dev/src` | 90G |
| `/home/dev/.gemini` | 51G |
| `/home/dev/.cache` | 45G |
| `/home/dev/.local` | 12G |
| `/home/dev/.claude` | 8.5G |
| `/home/dev/.config` | 6.0G |
| `/home/dev/.rustup` | 5.0G |
| `/home/dev/.cache/vibeos-cargo-target` | 13G |
| `/home/dev/.cache/krunk-rust-target` | 9.4G |
| `/home/dev/.cache/vibebox` | 3.7G |
| `/home/dev/.cache/vibeos-vpack` | 2.8G |
| `/home/dev/.cache/krunkbuild` | 2.8G |
| `/home/dev/.cache/krunkbots` | 973M |

## What was deleted

All deleted paths were verified unused via `lsof` and `ps` before removal.

Total freed from stale `/tmp/krunk-*` test directories: **3,922,380 KB (3.74 GiB)**.

```text
DELETED 151M /tmp/krunk-frvr-hooks-test-1r39l2
DELETED 163M /tmp/krunk-frvr-hooks-test-4MCE1V
DELETED 171M /tmp/krunk-frvr-hooks-test-5oG7Jv
DELETED 147M /tmp/krunk-frvr-hooks-test-80HKMR
DELETED 143M /tmp/krunk-frvr-hooks-test-9z72ly
DELETED 137M /tmp/krunk-frvr-hooks-test-TPGytR
DELETED 146M /tmp/krunk-frvr-hooks-test-XoYuEG
DELETED 163M /tmp/krunk-frvr-hooks-test-c7TwJy
DELETED 151M /tmp/krunk-frvr-hooks-test-jrpQ7y
DELETED 8.0K /tmp/krunk-frvr-hooks-test-nAw73U
DELETED 120M /tmp/krunk-frvr-hooks-test-pmYTb1
DELETED 151M /tmp/krunk-frvr-hooks-test-xEXVDF
DELETED 172M /tmp/krunk-frvr-hooks-test-yji0Yk
DELETED 131M /tmp/krunk-gl2-test-Cp4it0
DELETED 134M /tmp/krunk-gl2-test-Ez5IcY
DELETED 134M /tmp/krunk-gl2-test-OflXeW
DELETED 118M /tmp/krunk-gl2-test-fPsNpe
DELETED 106M /tmp/krunk-gl2-test-vISxeH
DELETED 136M /tmp/krunk-gl2-test-vgNeIP
DELETED 134M /tmp/krunk-gl2-test-ylINQP
DELETED 165M /tmp/krunk-prof-KWnJgq
DELETED 4.1M /tmp/krunk-prof-SKV7uE
DELETED 4.1M /tmp/krunk-prof-W1vc6T
DELETED 153M /tmp/krunk-prof-nTm7E4
DELETED 40K /tmp/krunk-prof-p1
DELETED 40K /tmp/krunk-prof-p2
DELETED 144M /tmp/krunk-soak-4lXocc
DELETED 140M /tmp/krunk-menu-cap-Mw49oj
DELETED 138M /tmp/krunk-clean-bench-qaNnDr
DELETED 135M /tmp/krunk-rp-src-QLEYpR
DELETED 132M /tmp/krunk-rp-probe-T1Y3QX
DELETED 115M /tmp/krunk-tier-probe-fzZP3r
DELETED 5.7M /tmp/krunk-melee-repro-5rispf5k
DELETED 52K /tmp/krunk-probe-W99cfC
DELETED 52K /tmp/krunk-patched-1MLZuZ
DELETED 44K /tmp/krunk-repro-NX6wgr
DELETED 12K /tmp/krunk-cdp-after-_86nmp3d
DELETED 16K /tmp/krunk-cdp-cold_before-3wyhj_b1
DELETED 4.0K /tmp/krunk-cdp-prof-1798074949689
```

Also removed:
- 83 empty finished directories under `/tmp/holywisp-ci/out/*` (skipping live `6b2d1249-4cf9`).
- 1 empty directory `/tmp/holywisp-ci/out/6b2d153b-76ff` left behind by the old daemon after `6b2d153b-76ff` concluded.

## What was deliberately NOT deleted

- `/tmp/holywisp-ci/out/6b2d1249-4cf9` (4.8G) and `/tmp/holywisp-ci/work/warm-krunkrust-514c7600...` (82M): open by live `bwrap`/`cargo`/`rustdoc` PIDs 83839/315210 at cleanup time.
- `/tmp/holywisp-ci/out/6b2d14d7-fb28` and `/tmp/holywisp-ci/out/6b2d154c-f0`: open by live `krunkrust` CI jobs during final check.
- `/tmp/appimage_extracted_022bed87e1b258381da8aa9a13335628` (473M): open by live `chat-on-steroids` PID 2182058.
- `/tmp/stomp-mcp-profile-YGFjaB` (394M) and `/tmp/stomp-mcp-profile-uA7RKr` (159M): open by live `brave` PIDs 157481 and 265607.
- `/tmp/stomp-mobile-retest-1` (185M): modified at 2026-12-24 07:48:47.
- `/tmp/vibeos-wt-probe-chrome-36ZAlY` (143M) and other vibeos/holywisp temp dirs (`/tmp/hwv-src`, `/tmp/hw-perf-base`, `/tmp/tmpte038idx`, `/tmp/snap-MG6tYG`, `/tmp/h3br`, `/tmp/zs`, `/tmp/kr-server-hunt`): owned by other seats or ambiguous.
- `/tmp/krunk-gapi-*`, `/tmp/krunk-api-*`, `/tmp/krunk-bots-smoke`: small (under 2M total) data/smoke artifacts.
- Everything under `/var/tmp/krunk-data`, `/var/log`, and all 33 raw shards.
- Everything under `/home/dev/.cache` (other seats' active cargo/build caches).

## holyWisp CI changes

Repository: `/home/dev/src/holyWisp` (pure C11, remote `git@github.com:Fracital/holyWisp.git`).
Commit: `0c082c7` on `master`, pushed to `origin/master` as `e9x` (zero `Co-Authored-By` trailers).
No edits were made to `/home/dev/src/KrunkNative` or `/home/dev/src/KrunkRust`.

### Files and lines changed

- `src/mcp/hw_ci.h:30-33`: added `HW_CI_DEFAULT_TMP_ROOT` (`"/tmp/holywisp-ci"`), `HW_CI_DEFAULT_OUT_DIR`, and `HW_CI_DEFAULT_WINE_DIR`, and derived `HW_CI_DEFAULT_WORK_DIR` from `HW_CI_DEFAULT_TMP_ROOT`.
- `src/mcp/hw_ci.c:35`: included `<sys/statvfs.h>`.
- `src/mcp/hw_ci.c:525-575`: added `HW_CI_MIN_FREE_MB` (default `2048UL`, env override `HW_CI_MIN_FREE_MB`), `HW_CI_OUT_GRACE_S` (`3600`), `ci_tmp_root()` (env override `HW_CI_TMP_ROOT`), `ci_work_dir()`, `ci_out_root()`, `ci_wine_root()`, `ci_min_free_mb()`, and `ci_check_free_space_mb()`.
- `src/mcp/hw_ci.c:699-725`: added `ci_prune_dir_stale(dir, live_ids, n_live, grace_s)` to delete non-live run directories older than `grace_s`.
- `src/mcp/hw_ci.c`: replaced hardcoded `/tmp/holywisp-ci` literals in `hw_ci_targets_json()`, `CCACHE_BASEDIR`, `run_cross_target()`, warm/worktree creation, and cargo target isolation with `ci_tmp_root()`, `ci_work_dir()`, `ci_out_root()`, and `ci_wine_root()`.
- `src/mcp/hw_ci.c` (`ci_prune_worktrees_now()`): now prunes `out/` and `wine/` in addition to `work/` on the periodic 300 s timer.
- `src/mcp/hw_ci.c` (`run_cross_target()`): removes parent `run_out_parent` (`<tmp_root>/out/<runId>`) with `rmdir()` after cleaning `<target>`.
- `src/mcp/hw_ci.c` (`run_ci_pipeline()`, concluded path): removes both `<tmp_root>/out/<runId>` and `<tmp_root>/wine/<runId>` when any run concludes.
- `src/mcp/hw_ci.c` (`run_ci_pipeline()`, before step loop): checks free space on `ci_tmp_root()` before executing steps. If below `ci_min_free_mb()`, marks the run failed and all steps skipped with the exact error:

```text
[holywisp-ci] ERROR: insufficient free disk space on <path>: <free_mb> MB free, need at least <min_mb> MB before build
```

- `src/mcp/hw_ci.c` (`hw_ci_engine_start()`): creates `work/`, `out/`, and `wine/` under `ci_tmp_root()` and runs startup pruning on all three directories (`HW_CI_OUT_GRACE_S` = 3600 s for `out/` and `wine/`).

### Local build and unit test proof

- `cmake --build build/release --target holywisp-server holywisp test_hw_ci -j28`: exited 0 with zero warnings under `-Werror -Wpedantic -Wshadow`.
- `./build/release/test_hw_ci`: 8/8 tests passed (`test_hmac_signature`, `test_webhook_allowlist_and_fork_rejection`, `test_targets_repos_and_redaction`, `test_runner_config_parser`, `test_approval_and_sha256sums`, `test_resolve_jobs_bounds_and_env_overrides`, `test_transient_obj_race_detection`, `test_single_run_poll_reconciles_orphans`).

### Pruning and free-space check proof

Standalone C11 harness compiled and executed from `/var/tmp/krunk-data` (removed immediately after):

```text
old-run exists=0 (expect 0)
live-run exists=1 (expect 1)
fresh-run exists=1 (expect 1)
free_space_check rc=-1 err=[holywisp-ci] ERROR: insufficient free disk space on /tmp/holywisp-ci: 12682 MB free, need at least 99999999 MB before build
```

### Daemon binary status

- CLI installed: `/home/dev/.local/bin/holywisp` (updated from `build/release/holywisp`).
- Daemon staged: `/home/dev/.local/libexec/holywisp.bin.new` (ready for atomic `mv` + `systemctl --user restart holywisp-ci-app.service`).
- Restart deferred because two live `krunkrust` CI jobs (`6b2d14d7-fb28` and `6b2d154c-f0`) were actively running under `holywisp-ci-app.service` PID 4033614.

## KrunkNative CI verification

Triggered fresh run on `rebel10n/KrunkNative` `main` via `holywisp ci trigger krunk`.

- Run ID: `6b2d153b-76ff`
- Commit SHA: `86d989e91a38d977010b52ca2d151bfcd337215f`
- Conclusion: `success`
- Total duration: `57,085 ms` (down from 99,167 ms baseline `6b2d11e2-1fd8`)
- `lint`: `success` (exit 0, 694 ms)
- `build`: `success` (exit 0, 3,050 ms)
- `test`: `success` (exit 0, 48,053 ms, `89/90 passed, 1 skipped`, `html-engine`: `14/14 passed`)
- `cross:all`: `success` (exit 0, 4,734 ms, `6/6` targets: `linux-x64`, `windows-x64`, `windows-arm64`, `linux-arm64`, `macos-x64`, `macos-arm64`)
- URL: `https://ci.eli.gift/runs/6b2d153b-76ff`
