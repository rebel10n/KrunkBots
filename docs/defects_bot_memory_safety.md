# Bot memory safety, concurrency, and panic audit

Date: 2026-12-24
Scope: `/home/dev/src/KrunkRust/engine/kr-bots/src/*`, `/home/dev/src/KrunkRust/engine/kr-server/src/human_trace.rs`, and the policy summary reader in `/home/dev/src/KrunkRust/engine/kr-server/src/commands.rs`.
Read-only files inspected (owned by another seat, not modified): `engine/kr-server/src/simbots.rs`, `engine/kr-server/src/room.rs`, `engine/kr-server/src/bot_nn.rs`.
PoC runner: [poc_bot_memory_safety.py](file:///home/dev/src/krunkbots/docs/defect_poc/poc_bot_memory_safety.py).
Regression/fuzz/alloc/soak suite: [memory_safety_tests.rs](file:///home/dev/src/KrunkRust/engine/kr-bots/tests/memory_safety_tests.rs).

## Severity summary

| ID | Severity | File and line | Defect | Status |
|---|---|---|---|---|
| MEM-01 | High | `engine/kr-bots/src/policy.rs:936` (was `:924`) | Division-by-zero panic (`flat.len() % out_dim`) when JSON layer has `bias: []` and non-empty 1D `weight` | Fixed, PoC passing |
| MEM-02 | High | `engine/kr-bots/src/policy.rs:216,448`, `engine/kr-bots/src/krbot2.rs:422` | `assert_eq!` panics on mismatched batch slice lengths; `forward_batch8_into` lacked runtime bounds checks before `unsafe` AVX2 pointer arithmetic | Fixed, PoC passing |
| MEM-03 | High | `engine/kr-bots/src/policy.rs:614,782`, `engine/kr-bots/src/krbot2.rs:195,547,782`, `engine/kr-server/src/commands.rs:771` | Unbounded `fs::read` / `fs::read_to_string` on policy paths enables OOM/hang on huge files or FIFOs | Fixed, PoC passing |
| MEM-04 | High | `engine/kr-bots/src/krbot2.rs:36-114` | Split `RwLock` across `GLOBAL_LOADED_POLICY` and `GLOBAL_V1_POLICY_CACHE` allowed torn snapshots during swaps; `.expect()` panicked on poisoned lock | Fixed, PoC passing |
| MEM-05 | Medium | `engine/kr-bots/src/json.rs:63,215,285` | `O(N^2)` UTF-8 validation in `parse_string`, missing input byte and AST node caps, unescaped control bytes `< 0x20` in `escape_json_string` | Fixed, PoC passing |
| MEM-06 | Medium | `engine/kr-bots/src/policy.rs:716`, `engine/kr-bots/src/krbot2.rs:662` | Malformed declared dimensions (`"obs_dim":"garbage"`, negative, fractional) silently ignored by `and_then(JsonValue::as_usize)` | Fixed, PoC passing |
| MEM-07 | Medium | `engine/kr-server/src/human_trace.rs:254,307,365,646,716` | No `TRACE_MAX_TOTAL_BYTES` (256 MiB) cap across round rotations; unbounded `players` and `pending_damage` growth; blocking `tx.send(Shutdown)` in `Drop`; missing `--` in `gzip`; no symlink check on `shards_dir` | Fixed, PoC passing |
| MEM-08 | Low | `engine/kr-bots/src/humanize.rs:226` | Unbounded `ground_wait_elapsed_s` `f32` accumulation across long grounded sessions | Fixed, PoC passing |
| MEM-09 | Low (read-only) | `engine/kr-server/src/simbots.rs:1066` | Static `NavGraph` `CACHE` grows without eviction for distinct `(map_name, colliders.len(), ramps.len())` tuples | Reported (other seat owns file) |
| MEM-10 | Low (note) | `engine/kr-server/src/human_trace.rs:450` | Packets with `last_input_seq == 0` bypass duplicate-sequence filtering | Documented |

## Reproducible PoCs (before vs after)

Command: `python3 /home/dev/src/krunkbots/docs/defect_poc/poc_bot_memory_safety.py`

Before fixes: `Summary: 0/8 passed, failed=['MEM-01', 'MEM-02', 'MEM-03', 'MEM-04', 'MEM-05', 'MEM-06', 'MEM-07', 'MEM-08']`

Key runtime reproductions before fixes:
- MEM-01: `thread 'main' panicked at /home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs:924:20: attempt to calculate the remainder with a divisor of zero`
- MEM-05: `escape_json_string("a\x08b\x00c")` returned raw bytes `[34, 97, 8, 98, 0, 99, 34]`
- MEM-06: `PolicyNet::from_json_str` returned `Ok` for `"obs_dim":"garbage"`

After fixes: `Summary: 8/8 passed, failed=[]`

## Fixes applied

1. `engine/kr-bots/src/policy.rs`:
   - Added `read_file_bounded(path, max_bytes)` using `File::open` + `.take(max_bytes + 1)` and applied it to `load_krbot_file`, `load_json_file`, and `load_global_policy_json`.
   - Rejected `out_dim == 0` and `in_dim == 0` before `%`/`/` and replaced unchecked `out_dim * in_dim` with `checked_mul` in `parse_weight_matrix`.
   - Added `PolicyNet::try_forward_batch` returning `Result<(), String>`, changed `forward_batch` to evaluate `obs.len().min(out.len())` without panicking, and added runtime length checks in `DenseLayer::forward_batch8_into` before entering `unsafe` AVX2 code.
   - Required present `obs_dim` and `act_dim` fields to parse as non-negative integers.
   - Removed unused `fs` import.
2. `engine/kr-bots/src/krbot2.rs`:
   - Unified `GLOBAL_LOADED_POLICY` and `GLOBAL_V1_POLICY_CACHE` into a single `RwLock<Option<GlobalPolicyEntry>>` so `global_loaded_policy()` and `global_v1_policy()` are updated atomically, with poison recovery via `.unwrap_or_else(|e| e.into_inner())`.
   - Applied `read_file_bounded` to `LoadedPolicy::load_krbot_file`, `Krbot2Policy::load_krbot_file`, `Krbot2Policy::load_json_file`, and env-var startup loading.
   - Added `Krbot2Policy::try_forward_batch` and made `forward_batch` clamp to the minimum slice length instead of asserting.
   - Rejected malformed declared dimension keys in `Krbot2Policy::from_json_str`.
3. `engine/kr-bots/src/json.rs`:
   - Added `MAX_JSON_BYTES = 16 * 1024 * 1024` and `MAX_JSON_NODES = 250_000`.
   - Replaced full-tail `std::str::from_utf8(&self.bytes[start..])` with `O(1)` leading-byte width decode on `&self.bytes[start..end]`.
   - Escaped control bytes `< 0x20` as `\uXXXX` in `escape_json_string`.
4. `engine/kr-bots/src/humanize.rs`:
   - Clamped `state.ground_wait_elapsed_s` to `10.0` seconds.
5. `engine/kr-server/src/human_trace.rs`:
   - Added `TRACE_MAX_TOTAL_BYTES = 256 * 1024 * 1024` tracked across `RotateRound` with `saturating_add`.
   - Added `MAX_PENDING_DAMAGE_EVENTS = 64`, `MAX_TRACKED_PLAYERS = 256`, `remove_player(&mut self, player_id: u32)`, and `pending_damage.clear()` when skipping dead, `god_mode`, or `noclip` players.
   - Added `shutdown_flag: Arc<AtomicBool>` and changed `Drop::drop` from blocking `tx.send(Shutdown)` to `try_send(Shutdown)`.
   - Checked `fs::symlink_metadata(&shards_dir)` before and after creation to refuse symlinks and non-directories.
   - Passed `"--"` before `path` in `Command::new("gzip")`.
6. `engine/kr-server/src/commands.rs`:
   - Bounded file reads in `live_policy_summary` with `File::open` + `.take(max_bytes + 1)`.

## Test counts

- `cargo test -p kr-bots --lib`: 3 passed, 0 failed
- `cargo test -p kr-bots --test krbot2_tests`: 5 passed, 0 failed
- `cargo test -p kr-bots --test policy_tests`: 11 passed, 0 failed
- `cargo test -p kr-bots --test memory_safety_tests -- --test-threads=1`: 9 passed, 0 failed (debug, 20.03s)
- `cargo test -p kr-bots --release --test memory_safety_tests -- --test-threads=1`: 9 passed, 0 failed (release, 9.49s)
- `cargo test -p kr-server --lib simbots`: 22 passed, 0 failed
- `cargo test -p kr-server --lib bot_nn`: 7 passed, 0 failed
- `cargo test -p kr-server --lib human_trace`: 1 passed, 0 failed

Note on parallel counting allocator run: the initial run of `memory_safety_tests` without `--test-threads=1` failed `zero_alloc_hot_path_47_lobbies_x_16_bots` and `soak_30_minutes_continuous_play_16_bots` because the global `CountingAlloc` measured allocations from sibling test threads running concurrently in the same process. With `--test-threads=1`, both debug and release measured 0 allocations.

## Fuzz, zero-allocation, and 30-minute soak results

- Fuzz (`fuzz_krbot1_krbot2_and_json_parsers_no_panic`): 2,000 `KRBOT1` mutations + 2,000 `KRBOT2` mutations + 5,000 adversarial JSON mutations (9,000 total). Result: 0 crashes, 0 panics, 0 hangs.
- Zero-allocation proof (`zero_alloc_hot_path_47_lobbies_x_16_bots`): full tick path (`build_feature_vector_into`, `forward_canonical_v1`, `PolicyNet::forward`, `Krbot2Policy::forward`, `DecodedAction::from_raw`, `apply_humanizer`) across `47 * 16 = 752` bots. Result: 0 heap allocations, 0 bytes allocated.
- 30-minute soak (`soak_30_minutes_continuous_play_16_bots`, release): 108,000 ticks at 60 Hz across 16 bots (1,728,000 bot ticks). Result: 0 heap allocations, 0 bytes allocated, all action outputs finite and within `[-1, 1]`, finished in under 9.49s total binary runtime.
- Reload stress (`mem04_concurrent_reload_stress_zero_torn_reads`, debug and release): 4 reader threads synchronized on a `ready` counter calling `global_loaded_policy()`, `global_v1_policy()`, and `forward()` while the main thread performed 500 swaps between `KRBOT1`, `KRBOT2`, and `None`. Result: 0 torn reads, 0 non-finite outputs, 0 panics.

## Sanitizer results (nightly `rustc 1.102.0-nightly`)

- AddressSanitizer (`RUSTFLAGS="-Z sanitizer=address -Cunsafe-allow-abi-mismatch=sanitizer"`): `ASAN_RC=0`, 0 errors, 0 leaks (3 lib + 5 `krbot2_tests` + 11 `policy_tests`).
- ThreadSanitizer (`RUSTFLAGS="-Z sanitizer=thread -Cunsafe-allow-abi-mismatch=sanitizer"`): `TSAN_RC=66`, 3 warnings, all inside uninstrumented Rust `std`/`test` harness (`test::run_test` `Arc<Mutex<Option<...>>>` drop), 0 warnings in `kr-bots` source frames. Prebuilt `std` is not TSan-instrumented on this toolchain.
- Temporary build directory `/home/dev/.cache/krunk-bots-san` was removed immediately after the sanitizer run.

## Surfaces tested that held clean

- `engine/kr-bots/src/features.rs`: `clamp_finite` sanitizes `NaN`/`Inf` across all 48 slots and `sin_cos()` falls back to `(0.0, 1.0)` on non-finite yaw.
- `engine/kr-bots/src/policy.rs`: `MAX_ABS_WEIGHT = 100.0` is enforced in `DenseLayer::new` and `PolicyNet::from_krbot_bytes`; `DecodedAction::from_raw` clamps sigmoid input to `[-12.0, 12.0]` and guards `NaN` in `safe_tanh` and `sigmoid`.
- `engine/kr-bots/src/krbot2.rs`: `sanitize_mode_context` clamps all 16 mode features to `[-10.0, 10.0]`; `build_input` clamps out-of-range `mode_id >= 38` to row `0` and increments `UNKNOWN_MODE_ID_FALLBACKS`; `checked_forward` returns `Err`.
- `engine/kr-server/src/bot_nn.rs` (read-only): `BotPolicyNet::from_bytes` now enforces `MAX_ABS_WEIGHT = 100.0` and `forward` delegates to zero-alloc `kr_bots::forward_canonical_v1`.
