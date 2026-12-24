# Console authorization gate for `kr-server` (LEAK-01)

Date: 2026-12-24
Scope: `/home/dev/src/KrunkRust/engine/kr-server/src/commands.rs`
PoC: `/home/dev/src/krunkbots/docs/defect_poc/poc_console_auth_gate.py`

## Defect summary

Before this change, every `/bot_*`, `/addbot`, `/removebots`, and `/togglebot*` slash command in `commands.rs` ran with no authorization check. Any connected player could:

- Read the live policy format (`KRBOT1` / `KRBOT2` / `fallback-default`), server filesystem path, SHA-256 digest, `room.bot_flags`, bot ids, skill tiers, and live behaviors via `/bot_list`, `/bot_nav`, `/bot_config`, `/bot_type`, `/bot_place`, `/bot_kick`, `/bot_kill`, `/bot_mimic`, `/bot_difficulty`, and `/bot_diff`.
- Mutate live bots via `/addbot`, `/bot_add`, `/bot`, `/removebots`, `/togglebotfollow`, `/togglebotlook`, `/togglebotshoot`, `/bot_stop`, `/bot_start`, and `/bot_resume`.

`simbots.rs`, `room.rs`, and `bot_nn.rs` were left untouched as requested.

## Auth model

`kr-server` had no operator capability or admin entitlement on `Room` or `ClientSlot`. Added a fail-closed, constant-time operator session gate directly inside `commands.rs`:

- Environment variable: `OPERATOR_TOKEN_ENV = "KR_OPERATOR_TOKEN"`.
- Constant-time comparison: `pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool` scans `max(a.len(), b.len())` bytes with XOR accumulation and no early return on length or byte mismatch.
- Token verification: `pub fn verify_operator_token(candidate: &str) -> bool` trims both expected and candidate strings, returns `false` when `KR_OPERATOR_TOKEN` is unset or empty, and compares bytes with `constant_time_eq`.
- Session capability store: `OPERATOR_SESSIONS` (`OnceLock<Mutex<HashSet<(String, u32, String)>>>`) keyed by `(room.game_id, sid, slot.socket_id)`.
- Public helpers: `grant_operator(room: &Room, sid: u32) -> bool`, `revoke_operator(room: &Room, sid: u32)`, and `is_operator(room: &Room, sid: u32) -> bool`.
- Fail-closed behavior: missing client slot (`room.clients.get(&sid)` is `None`), unset/empty `KR_OPERATOR_TOKEN`, empty/wrong token, or poisoned mutex all evaluate to unauthorized (`false`).
- In-session auth command: `/op <token>` authenticates the caller via `verify_operator_token` and replies only to `sid` (`operator session enabled` on success, `operator only` on failure without leaking configuration state). `/op off` or `/op logout` clears the grant.
- Client console path: `engine/kr-console/src/console.rs` queues `pending_server_actions` and forwards slash commands over chat / dev-tools RPC; it does not read bot policy state directly.

## Redaction table per command

| Command | Aliases | Category | Unprivileged response | Authorized operator response |
| --- | --- | --- | --- | --- |
| `/addbot` | `/bot_add`, `/bot` | Mutating | `ok: false`, `operator only` (no mutation) | Spawns bot, broadcasts `ADD_PLAYERS` |
| `/removebots` | - | Mutating | `ok: false`, `operator only` (no mutation) | Removes bots, broadcasts `REMOVE_PLAYER` |
| `/togglebotfollow` | - | Mutating | `ok: false`, `operator only` (no mutation) | Toggles `room.bot_flags.follow` |
| `/togglebotlook` | - | Mutating | `ok: false`, `operator only` (no mutation) | Toggles `room.bot_flags.look` |
| `/togglebotshoot` | - | Mutating | `ok: false`, `operator only` (no mutation) | Toggles `room.bot_flags.shoot` |
| `/bot_stop` | - | Mutating | `ok: false`, `operator only` (no mutation) | Disables look/follow/shoot, returns full snapshot |
| `/bot_start` | `/bot_resume` | Mutating | `ok: false`, `operator only` (no mutation) | Enables look/follow/shoot, returns full snapshot |
| `/bot_list` | - | Read | `ok: false`, `/bot_list operator only (bots present)` or `(no bots present)` | Full snapshot (policy, path, sha256, flags, bots) |
| `/bot_nav` | - | Read | `ok: false`, `/bot_nav operator only (bots present)` or `(no bots present)` | Full snapshot |
| `/bot_config` | - | Read | `ok: false`, `/bot_config operator only (bots present)` or `(no bots present)` | Full snapshot |
| `/bot_type` | - | Read-only stub | `ok: false`, `/bot_type operator only (read-only: /bot_type mutation not wired yet)` | Full snapshot + `(read-only: /bot_type mutation not wired yet)` |
| `/bot_place` | - | Read-only stub | `ok: false`, `/bot_place operator only (read-only: /bot_place mutation not wired yet)` | Full snapshot + `(read-only: /bot_place mutation not wired yet)` |
| `/bot_kick` | - | Read-only stub | `ok: false`, `/bot_kick operator only (read-only: /bot_kick mutation not wired yet)` | Full snapshot + `(read-only: /bot_kick mutation not wired yet)` |
| `/bot_kill` | - | Read-only stub | `ok: false`, `/bot_kill operator only (read-only: /bot_kill mutation not wired yet)` | Full snapshot + `(read-only: /bot_kill mutation not wired yet)` |
| `/bot_mimic` | - | Read-only stub | `ok: false`, `/bot_mimic operator only (read-only: /bot_mimic mutation not wired yet)` | Full snapshot + `(read-only: /bot_mimic mutation not wired yet)` |
| `/bot_difficulty` | `/bot_diff` | Read-only stub | `ok: false`, `/bot_difficulty operator only (read-only: /bot_difficulty mutation not wired yet)` | Full snapshot + `(read-only: /bot_difficulty mutation not wired yet)` |
| `/score` | - | Player | Unchanged (`score=... kills=... deaths=... team=... player=...`) | Unchanged |

For unprivileged callers, none of `policy=`, `path=`, `sha256=`, `flags=`, `look=`, `follow=`, `shoot=`, `tier=`, `behavior=`, `id=`, `count=`, or `KRBOT` appear in any response.

## Build and target note

`/dev/loop2` is the block mount source for `/`, not a directory, so `CARGO_TARGET_DIR=/dev/loop2/krunk-server-target` could not be created. Tests ran using the existing warm cache `CARGO_TARGET_DIR=/home/dev/.cache/krunk-rust-target`. `/home/dev/.cache/krunkbots` remained at 967M.

## Test verification

### PoC (`poc_console_auth_gate.py`)

- Before patch: exit 1 (7 FAIL, 1 PASS: `readonly_honesty_preserved`).
- After patch: exit 0 (8 PASS, 0 FAIL).

### Filtered `commands::tests`

Command: `CARGO_TARGET_DIR=/home/dev/.cache/krunk-rust-target cargo test -p kr-server --lib commands::tests -- --nocapture`

Result: `18 passed; 0 failed; 0 ignored; 64 filtered out; finished in 0.04s`.

Added unit tests:

- `constant_time_eq_handles_equal_mismatch_and_length`
- `operator_token_missing_or_wrong_fails_closed`
- `unprivileged_bot_commands_are_redacted_and_do_not_mutate`
- `privileged_operator_via_op_command_retains_full_bot_access`
- `unknown_sid_cannot_gain_or_use_operator_capability`

Also updated `test_room_with_player()` to assign a unique `game_id` (`VA:cmdtest-<seq>`) so parallel tests do not share `OPERATOR_SESSIONS` entries, and added `grant_operator(&room, sid)` to the 5 existing tests that exercise privileged bot mutations/status.

### Full `cargo test -p kr-server`

Command: `CARGO_TARGET_DIR=/home/dev/.cache/krunk-rust-target cargo test -p kr-server`

- `src/lib.rs`: 82 passed, 0 failed, 0 ignored
- `tests/kill_plane.rs`: 2 passed, 0 failed
- `tests/loopback.rs`: 24 passed, 0 failed
- `tests/map_sync.rs`: 4 passed, 0 failed
- `tests/resume_and_login.rs`: 3 passed, 0 failed
- `tests/scoring_and_modes.rs`: 7 passed, 0 failed
- Bin targets and doc-tests: 0 passed, 0 failed
- Total: 122 passed, 0 failed, 0 ignored
