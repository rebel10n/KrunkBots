# KrunkRust live_join CI fix (2026-12-24)

## Summary

Fixed the flaky `live_join::tests::test_live_edge_join_hunter_and_move` failure in `rebel10n/KrunkRust` at `engine/kr-app/src/live_join.rs` and pushed commit `a99c7c4e46706e4c7de65616e91843ea3a99b6ce` to `origin/main` (base `7b304b6a2cdd3e4e42eeef3079aa3f788cd34e97`). Triggered `holywisp ci` run `6b2d1cfb-c0a1` (`https://ci.eli.gift/runs/6b2d1cfb-c0a1`).

No live edge unit configs (`172.16.5.10`) or shared trees (`/home/dev/src/KrunkRust`, `/home/dev/src/KrunkNative`) were modified. All work ran in a clean clone at `/var/tmp/krunk-livejoin-clone` with `CARGO_TARGET_DIR=/var/tmp/krunk-livejoin-target` (note: `/dev/loop2` is the block device mounted at `/`, so `/var/tmp/krunk-livejoin-target` resides on `/dev/loop2`).

## Actual CI failure output

From `holywisp ci logs 6b2d1249-4cf9` (commit `514c76007c`):

```text
test live_join::tests::test_live_boot_snapshot_3262787acff73bc4 ... ok
test live_join::tests::test_live_edge_join_hunter_and_move ... FAILED

failures:

---- live_join::tests::test_live_edge_join_hunter_and_move stdout ----

thread 'live_join::tests::test_live_edge_join_hunter_and_move' (5975) panicked at engine/kr-app/src/live_join.rs:978:28:
must receive initial self position in ['k']


failures:
    live_join::tests::test_live_edge_join_hunter_and_move

test result: FAILED. 44 passed; 1 failed; 6 ignored; 0 measured; 0 filtered out; finished in 44.45s
```

Related CI runs checked on 2026-12-24:
- `6b2d1249-4cf9` (`514c76007c`): failed on `live_join::tests::test_live_edge_join_hunter_and_move` at `engine/kr-app/src/live_join.rs:978:28` (`44 passed; 1 failed; 6 ignored`, 44.45s).
- `6b2d14d7-fb28` (`99f06c4261`): `test_live_edge_join_hunter_and_move` passed (`45 passed; 0 failed; 6 ignored`, 24.06s); unrelated tests failed (`zero_alloc_hot_path_47_lobbies_x_16_bots`, `soak_30_minutes_continuous_play_16_bots`, `mem10_rejects_zero_and_duplicate_input_seq`).
- `6b2d154c-f0` (`bf4dd9a4d5`): `test_live_edge_join_hunter_and_move` passed (`45 passed; 0 failed; 6 ignored`, 41.75s).
- `6b2d16ae-a7ba` (`7b304b6a2c`): `success` (`45 passed; 0 failed; 6 ignored`, 18.87s).

## Local reproduction (before fix)

Binary: `/var/tmp/krunk-livejoin-target/debug/deps/kr_app-e27e694ad810e5b3` built from clean clone of `7b304b6a2cdd3e4e42eeef3079aa3f788cd34e97`.

- Single-test repeat (10 consecutive runs): 10/10 passed, 11s-13s each, `k_updates=105..122`, `delta=23.576..40.179`.
- Full parallel `kr-app --lib` (5 consecutive runs): 4/5 passed, 1/5 failed:
  - Run 1: passed (`45 passed; 0 failed; 6 ignored`, 43.77s, `LIVE JOIN SKIP` after 35.1s in `EndGame` intermission).
  - Run 2: passed (`45 passed; 0 failed; 6 ignored`, 22.77s, `k_updates=117`, `delta=8.424`).
  - Run 3: passed (`45 passed; 0 failed; 6 ignored`, 21.97s, `k_updates=102`, `delta=23.576`).
  - Run 4: failed (`44 passed; 1 failed; 6 ignored`, 28.13s): `thread 'live_join::tests::test_live_edge_join_hunter_and_move' (1334417) panicked at engine/kr-app/src/live_join.rs:937:18:` (`send C2S q input frame` failed mid-loop with no retry on transient WebSocket drop).
  - Run 5: passed (`45 passed; 0 failed; 6 ignored`, 25.07s, `k_updates=118`, `delta=8.424`).

Every captured `s2c` trace during handshake contained 28-30+ packets (`io-init`, `inst-id`, `init`, `ro`/`do`, `rsnd`, `ts`, `ufi`, `ufl`, `gmsg`, `gsc`, `gameAnnouncement`, `frs`, `ai`) and never included `"ready"`.

## Root cause

Four interacting defects in `engine/kr-app/src/live_join.rs` (plus the `kr-live` contract at `engine/kr-live/src/match.rs:562`):

1. `engine/kr-app/src/live_join.rs:543-570`: `connect_and_join_live_with_map` capped the `load` -> `ready` poll loop at `32` frames and only matched `MatchEvent::Other { wire: "ready", .. }`, not numeric opcode `0x11` (`engine/kr-live/src/protocol.rs:835-858` leaves `0x11` as `S2cPacketId::Numeric(0x11)`). Because live joins emit 28-30+ burst packets before `frs`/`ai`, the 32-frame cap was routinely exhausted without seeing `ready`.
2. `engine/kr-live/src/match.rs:547,562`: `self_sid` is set only by `S2cPacketId::AddPlayers` (`"0"`), and `S2cPacketId::UpdatePlayers` (`"k"`) skips `self_sid` because `"k"` carries no velocity. `test_live_edge_join_hunter_and_move` only recorded `first_pos` / `last_pos` inside `MatchEvent::PlayersUpdated` (`"k"`), ignoring `MatchEvent::SelfSynced` (`"l"`).
3. `engine/kr-app/src/live_join.rs:967`: `Err(_) => break;` silently swallowed `poll_once()` errors and continued incrementing `frame_idx` to 200, turning transient transport errors or missing spawn updates into a misleading panic at line 978 with zero diagnostics.
4. `engine/kr-app/src/live_join.rs:937`: `client.send_packet(&C2sPacketId::Input, &q_args).expect("send C2S q input frame")` had no retry on transient WebSocket closes after initial connect (reproduced in full parallel run 4 at `live_join.rs:937:18`).

Note: `test_live_edge_join_hunter_and_move` uses `client_key = "11111111-2222-4333-8444-555555555555"`, while `crash_recovery.rs:649` uses `22222222-3333-4444-8555-666666666666`, so there was no `client_key` collision between the two tests.

## Fix

Edited only `engine/kr-app/src/live_join.rs` (commit `a99c7c4e46706e4c7de65616e91843ea3a99b6ce`, `+198 / -122`):

1. `connect_and_join_live_with_map`: raised the `load` -> `ready` poll cap from `32` to `64` frames with a 5s wall-clock deadline, and accepted `MatchEvent::Numeric { opcode: 0x11, .. }` alongside `wire == "ready"`.
2. `test_live_edge_join_hunter_and_move`:
   - Kept all strict assertions (`class_index == 1`, `load` and `en(35)` in `c2s_trace`, `first_pos.is_some()`, `last_pos.is_some()`, `delta > 0.1`) and added `assert!(k_updates > 0, ...)`.
   - Also updated `first_pos` / `last_pos` on `MatchEvent::SelfSynced` (`"l"`), matching `kr-live`'s contract that local player position comes from `"0"` and `"l"`.
   - Replaced silent `Err(_) => break` with `last_poll_err` tracking and transient error classification via `is_transient_ws_error`.
   - Wrapped the join + 200-frame live loop in a bounded retry (`MAX_LIVE_ATTEMPTS = 3`, 2000ms backoff) that retries only on transient WebSocket drops (including `send_packet` failures) or missing initial self position, and emits full diagnostics (`c2s`, `s2c`, `k_updates`, `self_sid`, `players`, `saw_end_game`, `last_poll_err`) on final failure.

## Verification

- 20 consecutive runs of `test_live_edge_join_hunter_and_move` against the live edge (`kr_app-e27e694ad810e5b3`):
  - `SUMMARY: pass=20 fail=0 total=20`.
  - 18 runs logged `LIVE JOIN OK` (13.42s-17.52s, `k_updates=100..122`, `delta=8.424..40.242`).
  - 2 runs (run 5 at 39.12s, run 20 at 39.37s) logged `LIVE JOIN SKIP` after staying in `EndGame` intermission for 35.1s and 35.2s.
- Full workspace suite (`cargo test --workspace --no-fail-fast`):
  - Exit code 0.
  - 84 test binaries reported `test result: ok.`, 0 reported `test result: FAILED.`.
  - `kr-app --lib`: `test result: ok. 45 passed; 0 failed; 6 ignored; 0 measured; 0 filtered out; finished in 21.61s`.
- Push and CI:
  - Commit: `a99c7c4e46706e4c7de65616e91843ea3a99b6ce` pushed to `git@github.com:rebel10n/KrunkRust.git` (`main`).
  - CI run: `6b2d1cfb-c0a1` (`https://ci.eli.gift/runs/6b2d1cfb-c0a1`), `lint` succeeded in 5524ms, `build` in progress at time of report.
