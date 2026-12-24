# CI triage report: rebel10n/KrunkNative run 6b2d10f4-a50a

Date: 2026-12-24
Repo: `/home/dev/src/KrunkNative` (`origin` push: `https://github.com/rebel10n/KrunkNative.git`, fetch: `git@github.com:rebel10n/KrunkNative.git`)
Red run: `6b2d10f4-a50a` at `24e3b489ae2286f3de0c8129565a9a5f01120bd1` (https://ci.eli.gift/runs/6b2d10f4-a50a)

## Failure summary

In run `6b2d10f4-a50a`, the `test` step exited 2 (inner `make test` returned Error 1) with `88/90 passed, 1 skipped` in 116.07s (`jobs=28`). Only one test binary failed:

```text
FAIL (134, 0.02s): ./cmake-build-debug/krunker_proto_test
==84==ERROR: AddressSanitizer failed to allocate 0xdfff0001000 (15392894357504) bytes at address 2008fff7000 (errno: 12)
==84==ReserveShadowMemoryRange failed while trying to map 0xdfff0001000 bytes. Perhaps you're using ulimit -v
Aborted
```

## Reproduction command and output

Tested against the ASan-instrumented binary built by CI at `/tmp/holywisp-ci/work/warm-krunk-275aee7931cc98a77c616ad5c43016eddc88b98b/cmake-build-debug/krunker_proto_test`:

Command under the old 24 GiB `ulimit -v` cap (`24576 * 1024 = 25165824` KiB):

```bash
(ulimit -v 25165824 && /tmp/holywisp-ci/work/warm-krunk-275aee7931cc98a77c616ad5c43016eddc88b98b/cmake-build-debug/krunker_proto_test)
```

Output (exit code 134):

```text
==4105508==ERROR: AddressSanitizer failed to allocate 0xdfff0001000 (15392894357504) bytes at address 2008fff7000 (errno: 12)
==4105508==ReserveShadowMemoryRange failed while trying to map 0xdfff0001000 bytes. Perhaps you're using ulimit -v
bash: line 2: 4105508 Aborted                 ( ulimit -v 25165824 && "$BIN" )
REPRO_24G_EXIT=134
```

Command with `ulimit -v unlimited` (matching the fixed CI runner):

```bash
(ulimit -v unlimited && /tmp/holywisp-ci/work/warm-krunk-275aee7931cc98a77c616ad5c43016eddc88b98b/cmake-build-debug/krunker_proto_test)
```

Output (exit code 0):

```text
  fuzz: 183 random frames decoded ok
Test OK
RUN_UNLIMITED_EXIT=0
```

## Root cause

1. `holywisp-ci` enforced a default `RLIMIT_AS` ceiling in its `bwrap` sandbox via `/bin/sh -c "ulimit -v <limit_mb * 1024> && exec \"$@\""` (`/home/dev/src/holyWisp/src/mcp/hw_ci.c:931-952`).
2. Before commit `3711a1f`, `HW_CI_SANDBOX_AS_LIMIT_MB` was set to `24576` (24 GiB) in `/home/dev/src/holyWisp/src/mcp/hw_ci.c:522` (commit `c4d74c4`, 2026-12-24 07:27:44 -0500; previously `12288`, 12 GiB).
3. On startup, AddressSanitizer tries to `mmap` `0xdfff0001000` bytes (15,392,894,357,504 bytes, ~14 TiB) of virtual address space for its shadow memory range. Under a 24 GiB `RLIMIT_AS` cap, `mmap` fails immediately with `errno 12` (`ENOMEM`), causing `SIGABRT` (exit 134).
4. Only `krunker_proto_test` failed while 88 of 90 tests passed (1 skipped) because in `/home/dev/src/KrunkNative/CMakeLists.txt:850-859`, `krunker_proto_test` is the only test in `make test` compiled unconditionally (on non-WIN32) with `-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer`. The only other two ASan targets in `CMakeLists.txt` (`ks_vm_test` at line 2363 and `ks_bytecode_test` at line 2373) are gated behind `option(KRUNKNATIVE_KS_SANITIZE ... OFF)` at line 2358.

## Fix

The fix belongs in the CI runner (`holyWisp`), not in `KrunkNative`. No files in `/home/dev/src/KrunkNative` were modified or committed, and the sanitizer remains enabled.

- Repo: `/home/dev/src/holyWisp`
- File and line: `src/mcp/hw_ci.c:522`
- Commit SHA: `3711a1f1949f4a29ad2f939e912002c51decc928` (`fix(ci): disable default RLIMIT_AS so ASan, Wasm, and V8 sandboxes run`, 2026-12-24 07:36:27 -0500, already on `origin/master`)
- Change: `#define HW_CI_SANDBOX_AS_LIMIT_MB 24576` -> `#define HW_CI_SANDBOX_AS_LIMIT_MB 0` (operators can still set `HW_CI_SANDBOX_AS_LIMIT_MB` in the environment when a positive cap is wanted).
- Live daemon check: `holywisp.bin` PID `4033614` (started 2026-12-24 07:36) and its child `tools/run_tests_parallel.py` PID `4085729` both show `Max address space unlimited` in `/proc/<pid>/limits`, and the `bwrap` argv no longer wraps steps in `ulimit -v`.

## Proof that ASan and UBSan remain enabled

1. `CMakeLists.txt:856-857` still passes `-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer` unconditionally on non-WIN32 builds.
2. `ldd` on the CI-built `krunker_proto_test` binary links both runtime libraries:
   - `libasan.so.8 => /lib/x86_64-linux-gnu/libasan.so.8 (0x00007fd1a0800000)`
   - `libubsan.so.1 => /lib/x86_64-linux-gnu/libubsan.so.1 (0x00007fd1a0000000)`
3. `nm` confirms sanitizer instrumentation symbols are present: `__asan_init`, `__asan_report_load1`, `__asan_report_load16`.
4. Running the binary under `ulimit -v 25165824` aborts inside ASan `ReserveShadowMemoryRange` (exit 134), while running it under `ulimit -v unlimited` prints `fuzz: 183 random frames decoded ok` and `Test OK` (exit 0).

## Follow-up CI run status

- Run id: `6b2d11e2-1fd8` at `275aee7931cc98a77c616ad5c43016eddc88b98b` (https://ci.eli.gift/runs/6b2d11e2-1fd8)
- `lint`: success (exit 0, 758 ms)
- `build`: success (exit 0, 19234 ms)
- `test`: running inside `bwrap` with `Max address space unlimited` (verified on PID `4085729`) at the time this report was written.
- `KrunkNative` working tree: untouched by this seat (concurrent seats have dirty edits in `CMakeLists.txt`, `shared/`, `server/`, and `client/`).
