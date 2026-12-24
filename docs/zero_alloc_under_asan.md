# kr-bots zero-alloc under ASan investigation and fix

Date: 2026-12-24
Seat: KrunkNative zero-alloc under ASan seat
Target repo: `rebel10n/KrunkRust` (`git@github.com:rebel10n/KrunkRust.git`, `e9x` remote)
Base HEAD: `bf4dd9a4d52aa9ab6798610335978f0d9a811a77`
Fix commit SHA: `7b304b6a2cdd3e4e42eeef3079aa3f788cd34e97`
CI run: `6b2d16ae-a7ba` (`https://ci.eli.gift/runs/6b2d16ae-a7ba`, `success` in `549707` ms)

## Summary

Neither of the two original hypotheses (ASan interceptor allocations vs. a hot-path allocation in `kr-bots`) was the root cause. The two failing tests (`zero_alloc_hot_path_47_lobbies_x_16_bots` and `soak_30_minutes_continuous_play_16_bots`) failed because `CountingAlloc` in `engine/kr-bots/tests/memory_safety_tests.rs` used process-global `AtomicUsize` counters (`ALLOC_COUNT` and `ALLOC_BYTES`). When `cargo test` ran tests in parallel (default behavior), sibling tests executing on other threads (`fuzz_krbot1_krbot2_and_json_parsers_no_panic`, `mem04_concurrent_reload_stress_zero_torn_reads`, `mem05_json_utf8_linear_time_caps_and_control_escaping`) performed legitimate heap allocations that were counted against the zero-alloc and soak tests.

The Rust Memory Defect Seat passed `--test-threads=1` (`docs/mem_09_mem_10_fixes.md`), which serialized the tests and hid the race. The Aim Changes Landing Seat ran without `--test-threads=1`, saw 93,825 and 298,677 allocations, and attributed them to ASan interceptors.

The fix switches `CountingAlloc` to thread-local `Cell<usize>` counters initialized with `const { Cell::new(0) }` and updated via `try_with`. No production code in `kr-bots` needed changes because the bot hot path performs zero heap allocations both with and without ASan.

## Reproduction and discriminator proof

Clean clone: `/var/tmp/krunk-zeroalloc-clone` at `bf4dd9a4d52aa9ab6798610335978f0d9a811a77`.
`CARGO_TARGET_DIR`: `/var/tmp/krunk-zeroalloc-target` (`/dev/loop2` is the root block device mounted at `/`, with 24G free; no `/dev/loop2` directory exists).

Discriminator table across the four test configurations before the fix:

| Configuration | `zero_alloc_hot_path_47_lobbies_x_16_bots` | `soak_30_minutes_continuous_play_16_bots` | Result |
| --- | --- | --- | --- |
| ASan, parallel (Aim Changes Landing Seat) | FAIL: `93,825` allocs | FAIL: `298,677` allocs | 7 passed, 2 failed |
| ASan, parallel (repro, `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -p kr-bots --test memory_safety_tests --target x86_64-unknown-linux-gnu`) | FAIL: `103,944` allocs (`85,328,972` B) | FAIL: `304,096` allocs | 7 passed, 2 failed (`20.11s`) |
| Non-ASan, parallel (`cargo test -p kr-bots --test memory_safety_tests`) | FAIL: `106,493` allocs (`82,576,656` B) | FAIL: `304,136` allocs | 7 passed, 2 failed (`14.44s`) |
| ASan, single-threaded (`--test-threads=1 --exact`) | PASS: `0` allocs (`0.24s`) | PASS: `0` allocs (`20.84s`) | 2 passed, 0 failed |

The non-ASan parallel run produced almost identical allocation counts and byte totals (`106,493` allocs / `82.6` MB without ASan vs. `103,944` allocs / `85.3` MB with ASan; `304,136` vs. `304,096` in the soak test). Running the exact same ASan binary with `--test-threads=1` passed both tests with `0` allocations.

### Allocation sites

The ~85 MB across ~104k allocations came from real Rust heap allocations in sibling test threads running concurrently with the two measurement tests:

- `fuzz_krbot1_krbot2_and_json_parsers_no_panic`: 2,000 `KRBOT1` mutations (`61,776` B each), 2,000 `KRBOT2` mutations (`75,292` B each), and 5,000 JSON mutations cloning buffers and calling `parse_json` / `from_json_str`.
- `mem05_json_utf8_linear_time_caps_and_control_escaping`: 40 KB UTF-8 string, `MAX_JSON_BYTES + 1` whitespace string, and `MAX_JSON_NODES + 5` JSON array.
- `mem04_concurrent_reload_stress_zero_torn_reads`: spawns 4 reader threads and constructs `Arc<LoadedPolicy>` policies.

The hot path measured by `zero_alloc_hot_path_47_lobbies_x_16_bots` (`build_feature_vector_into`, `forward_canonical_v1`, `v1.forward`, `v2.forward`, `DecodedAction::from_raw`, `apply_humanizer`) uses stack-allocated `[f32; N]` buffers and performs 0 heap allocations.

## Fix

File: `engine/kr-bots/tests/memory_safety_tests.rs` (lines 17-58, 369-396, 408-452; `+32 / -12`).

Replaced the process-global atomics:

```rust
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
```

with thread-local counters:

```rust
thread_local! {
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}
```

Updated inside `CountingAlloc::alloc` and `CountingAlloc::realloc` via `record_alloc(bytes)`, which uses `try_with` to stay safe during thread-local teardown at thread exit. Both `zero_alloc_hot_path_47_lobbies_x_16_bots` and `soak_30_minutes_continuous_play_16_bots` still assert exact equality `delta_allocs == 0`. No threshold was loosened, no test was skipped, and ASan was not disabled.

## Verification

### Both-configurations proof (default parallel threads)

- ASan enabled (`RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -p kr-bots --test memory_safety_tests --target x86_64-unknown-linux-gnu`):
  - Binary: `/var/tmp/krunk-zeroalloc-target/x86_64-unknown-linux-gnu/debug/build/kr-bots/12a6824f8e7d0a54/out/memory_safety_tests-12a6824f8e7d0a54`
  - Static ASan runtime verified via `nm`:
    - `000000000015d430 T __asan_init`
    - `000000000015d477 T __asan_version_mismatch_check_v8`
  - Note: Rust nightly links ASan statically into the test executable on Linux x86_64, so `ldd` does not list a shared `libasan.so`.
  - Result: `test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 34.73s`
- Non-ASan (`cargo test -p kr-bots --test memory_safety_tests`):
  - Result: `test result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 21.67s`

### Other required checks

- `cargo test -p kr-bots --lib`: `5 passed; 0 failed; 0 ignored` (`0.01s`).
- `cargo test -p kr-server --lib`: `67 passed; 0 failed; 0 ignored` (`1.38s`), including `simbots::tests::bot_ffa_acquires_team_zero_target`, `simbots::tests::navgraph_cache_bounded_lru_and_metrics`, and `human_trace::tests::mem10_rejects_zero_and_duplicate_input_seq`.
- `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test -p kr-server --lib --target x86_64-unknown-linux-gnu -- navgraph_cache_bounded_lru_and_metrics mem10_rejects_zero_and_duplicate_input_seq`: `2 passed; 0 failed; 0 ignored; 65 filtered out` (`1.90s`).
- `docs/defect_poc/poc_feature_parity.py`: exit `0` (`ALL CHECKS PASSED`, 48/48 features, 16/16 mode features, BR-06/BR-07).
- `docs/defect_poc/poc_trainer_math.py`: exit `0` (`14/14 passed, 0 defects reproduced`, `SEED_DET: krbot_byte_identical=True (774109c6b810)`).
- `docs/defect_poc/poc_ac02_reaction_latency.py`: exit `0` (`info: unwrapped_react_med=33.3333ms wrapped_react_med=233.3333ms rt_std=28.47ms draws=48`, `PASS: poc_ac02_reaction_latency all checks passed`).
- Foreign failure (not modified): `kr-app live_join::tests::test_live_edge_join_hunter_and_move` at `live_join.rs:978`.

## C11 side check (`/home/dev/src/KrunkNative`)

Audited `shared/src/bots.c`, `shared/src/bot_policy.c`, `shared/src/bot_squad.c`, `shared/src/bot_path.c`, `shared/src/bot_path_net.c`, `shared/src/bot_chat.c`, `shared/src/bot_move.c`, `shared/src/bot_nav.c`, `shared/src/bot_objective.c`, `shared/src/bot_sense.c`, and `shared/tests/bot_*_test.c`:

- Counting allocators in `shared/tests/bot_*_test.c`: none found. All `malloc`/`calloc`/`free` calls in the C11 bot tests are normal test setup and teardown.
- `bot_policy.c`, `bot_squad.c`, `bot_path.c`, `bot_path_net.c`, `bot_move.c`, `bot_objective.c`, and `bot_sense.c`: 0 heap allocation calls (`malloc`/`calloc`/`realloc`/`free`).
- `shared/src/bots.c`: startup/lifecycle only (`g_items = calloc(...)` at line 222 with `malloc_trim(0)` at line 243, `game->bots = calloc(1, sizeof(GameBots))` at line 671, `bot_free_player` at lines 1006-1021, `game_bots_free` at lines 1051-1054, `bot_alloc_uid` hook at lines 697-698 and 1091). No per-tick hot-path allocations.
- `shared/src/bot_chat.c`: one lazy `calloc(1, sizeof(*bc))` at line 350, freed at line 379.
- `shared/src/bot_nav.c`: allocations occur in `bot_nav_build` (lines 339-680) plus one on-demand doubling `realloc` in `heap_push` (lines 782-783) when the A* open heap exceeds `nav->heap_cap`. Freed in `bot_nav_free` (lines 278-279). Note: if only one of the two `realloc` calls in `heap_push` succeeds under OOM, the succeeded pointer is stored without updating `nav->heap_cap` (freed on teardown, not a hot-path allocation bug; C11 repo was not modified).

## Commit and CI

- Commit: `7b304b6a2cdd3e4e42eeef3079aa3f788cd34e97`
- Subject: `kr-bots: use thread-local counters in memory_safety_tests CountingAlloc`
- Author: `David Reed <reedswork@proton.me>` (zero `Co-Authored-By` trailers)
- Pushed to: `git@github.com:rebel10n/KrunkRust.git` `main` as `e9x` (`bf4dd9a..7b304b6`)
- `holywisp ci` run ID: `6b2d16ae-a7ba` (`https://ci.eli.gift/runs/6b2d16ae-a7ba`, `state: success`, `conclusion: success`, `549707` ms at 2026-12-24):
  - `lint`: `success` (`5622` ms)
  - `build`: `success` (`209429` ms)
  - `test`: `success` (`327999` ms; `cargo test --workspace --no-fail-fast` in bwrap sandbox, parallel default threads, no ASan)
    - `kr-bots --test memory_safety_tests`: `9 passed; 0 failed; 0 ignored` (`11.78s`), including `zero_alloc_hot_path_47_lobbies_x_16_bots ... ok` and `soak_30_minutes_continuous_play_16_bots ... ok`
    - `kr-server --lib`: `67 passed; 0 failed; 0 ignored` (`0.92s`), including `human_trace::tests::mem10_rejects_zero_and_duplicate_input_seq ... ok`, `simbots::tests::bot_ffa_acquires_team_zero_target ... ok`, and `simbots::tests::navgraph_cache_bounded_lru_and_metrics ... ok`
  - `cross:all`: `success` (`4580` ms across `linux-x64`, `windows-x64`, `windows-arm64`, `linux-arm64`, `macos-x64`, `macos-arm64`)
- Earlier stale-SHA reds superseded by `7b304b6a`:
  - `6b2d14d7-fb28` (`99f06c4`): failed `memory_safety_tests` (`65008` / `267409` allocs) and `kr-server --lib` (`mem10_rejects_zero_and_duplicate_input_seq` read-only `/var/tmp/krunk-data` sandbox error).
  - `6b2d154c-f0` (`bf4dd9a`): `kr-server --lib` green, failed only `memory_safety_tests`.
- Shared trees `/home/dev/src/KrunkRust` and `/home/dev/src/KrunkNative`: untouched.
