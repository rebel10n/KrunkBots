# Sleeper capture agent design and verification (2026-12-24)

Scope: `/home/dev/src/krunkbots/python/sleeper_*.py` and `/home/dev/src/krunkbots/docs/sleeper_capture_design.md`.
No edits were made to `engine/kr-server/src/simbots.rs`, `room.rs`, or `bot_nn.rs`. No writes were made to `/var/log/krunk-human-trace-v10/`. No edge services were restarted and no third-party endpoints (`krunk.io` or others) were contacted.

## 1. Files created

| File | Role |
| --- | --- |
| `/home/dev/src/krunkbots/python/sleeper_config.py` | Dataclass config schema, JSON loader, range checks, and loopback/private-host safety guard (`allow_external=false` by default). |
| `/home/dev/src/krunkbots/python/sleeper_wire.py` | Pure-Python MessagePack codec, `AhNumEncoder` (`0x02` or `0xe1`), S2C 2-byte trailer decoder, and RFC 6455 `ws://` / `wss://` client (`TCP_NODELAY`, masked client frames, ping/pong). Zero external dependencies. |
| `/home/dev/src/krunkbots/python/sleeper_behavior.py` | Human-plausible session controller with reaction-delay queue, bounded turn speed, exponential aim smoothing, Gaussian aim error, randomized strafe switches, jump dwell, fire bursts, reload, ADS, and idle pauses. `no_aim_assist` and `no_wallhack` are enforced true. |
| `/home/dev/src/krunkbots/python/sleeper_shard.py` | Hardened v2 JSONL writer using `0o750` directory, `open(..., O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY, 0o640)` via `dir_fd`, `fstat` regular file + `st_nlink == 1`, `16 MiB` session cap, `256 MiB` dir cap, sticky failure flag, non-finite sample drop, strictly monotonic `t_ms`, and unique `input_seq` per episode. |
| `/home/dev/src/krunkbots/python/sleeper_collector.py` | Lobby-agnostic collector CLI and `--verify` / `--verify-only` runner invoking `/home/dev/.venvs/krunkbots/bin/python` with `python/compile_dataset.py`. |
| `/home/dev/src/krunkbots/python/sleeper_config.example.json` | Example config pointing at `ws://127.0.0.1:21015/ws` with `game_id: "SSS:fyz64-m0"`. |

## 2. Config schema

Example configuration (point `target.ws_url`, `target.http_base`, `target.origin`, and `target.game_id` at another endpoint later; set `allow_external: true` only for explicitly authorized non-local endpoints):

```json
{
  "target": {
    "ws_url": "ws://127.0.0.1:21015/ws",
    "http_base": "http://127.0.0.1:21015",
    "game_id": "SSS:fyz64-m0",
    "map_pin": null,
    "origin": "http://127.0.0.1:21015",
    "region": "SSS",
    "timeout_s": 10.0,
    "allow_external": false
  },
  "maps": ["Burg", "Littletown", "Sandstorm"],
  "session": {
    "max_duration_s": 60.0,
    "max_ticks": 0,
    "max_reconnects": 5,
    "reconnect_backoff_s": 0.5,
    "reconnect_max_backoff_s": 8.0,
    "tick_rate_hz": 30,
    "send_rate_hz": 10,
    "class_index": 1,
    "player_name": "Guest",
    "ahnum_step": 2
  },
  "behavior": {
    "profile": "casual_human",
    "seed": 1337,
    "reaction_time_ms": [180.0, 340.0],
    "aim_error_deg": [2.0, 6.5],
    "aim_smooth_tau_ms": 140.0,
    "max_turn_deg_per_s": 240.0,
    "move_jitter": 0.18,
    "jump_prob": 0.04,
    "jump_dwell_ms": [45.0, 220.0],
    "strafe_switch_s": [0.7, 2.4],
    "shoot_burst_ms": [120.0, 520.0],
    "ads_prob": 0.25,
    "idle_pause_prob": 0.01,
    "idle_pause_s": [0.3, 1.2],
    "no_aim_assist": true,
    "no_wallhack": true
  },
  "label": {
    "mode": "server_state",
    "server_bot_table_path": null,
    "known_bot_sids": [],
    "known_human_sids": []
  },
  "output": {
    "staging_dir": "/var/tmp/krunk-data/sleeper",
    "shard_prefix": "sleeper",
    "max_session_bytes": 16777216,
    "max_total_bytes": 268435456,
    "gzip_on_close": true
  }
}
```

Note on staging path: on devbox, `/dev/loop2` is the root block device mounted at `/` (30G free on 2026-12-24), not a directory. Shards are staged in `/var/tmp/krunk-data/sleeper` instead of `/home/dev/.cache/krunkbots` (967M / 1G cap).

## 3. Shard schema (v2 JSONL)

Each line is a JSON object written with `allow_nan=False` and compatible with `docs/trajectory_schema.md` section 1 and `python/compile_dataset.py`:

- Required v2 fields: `schema_version` (`2`), `tick`, `t_ms`, `tick_rate_hz`, `send_rate_hz`, `client_dt_ms`, `match_id`, `room_id`, `round_id`, `map_index`, `map_name`, `player_id`, `player_sid`, `session_id`, `pos`, `vel`, `yaw`, `pitch`, `input_seq`, `move_dir`, `input_mask`, `cmd`, `on_ground`, `did_jump`, `crouch_val`, `slide_timer`, `aim_val`, `weapon`, `class_index`, `hp`, `score`, `kills`, `deaths`, `is_human`, `source`, `synthetic`, `jump_event`, `damage_events`, `events`.
- Hardened integrity fields:
  - `session_nonce`: 128-bit random hex from `os.urandom(16)`, identical across the shard.
  - `dropped_samples`: running count of dropped records (non-finite float, duplicate `input_seq`, or write failure).
  - `human_proof`: `{"attested_env": false, "origin_verified": false, "crypto_verified": false, "attestation_kind": "sleeper_ws_client", "session_nonce": "<hex>"}`. Client-side captures never claim `crypto_verified: true`.
- Raw provenance fields:
  - `vel_source`: `"sync_l"` for the sleeper agent when an `l` frame has arrived, `"add_0_absent"` before the first `l`, and `"wire_k_absent"` for remote co-players (because S2C `"k"` omits velocity).
  - `input_source`: `"local_sent"` for the sleeper agent's sent C2S `"q"` frame, and `"wire_k_absent"` for remote co-players (because S2C `"k"` omits remote inputs).
  - Non-finite floats in any numeric field cause the entire record to be dropped and increment `dropped_samples`; `0.0` is never substituted.

## 4. Label rules and server-side gap

`LabelTable.resolve` assigns `(label, is_human, label_source)` strictly from known or server-provided state:

| Condition | `label` | `is_human` | `label_source` |
| --- | --- | --- | --- |
| `player.sid == self_sid` | `SLEEPER_BOT` | `false` | `self_agent` |
| `label.mode == "unknown"` | `UNKNOWN` | `false` | `label_mode_unknown` |
| `sid` in configured `server_bot_table_path` / `known_bot_sids` | `BOT` | `false` | `server_bot_table` |
| `sid` in configured `server_bot_table_path` / `known_human_sids` | `HUMAN` | `true` | `server_bot_table` |
| Wire `ADD_PLAYERS[44]` (`KRUNKER_ADD_IS_BOT`) is `true` | `BOT` | `false` | `wire_add_is_bot_true` |
| Wire `ADD_PLAYERS[44]` is `false` without a server table | `UNKNOWN` | `false` | `unproven_wire_is_bot_false` |

### Server-side hook needed for live proven bot/human labels

`/home/dev/src/KrunkRust/engine/kr-server/src/replication.rs:290` hardcodes:

```rust
slot[44] = MpValue::Bool(false); // KRUNKER_ADD_IS_BOT
```

To let clients prove bot vs human directly from server state without an out-of-band table, `encode_add_players` needs a per-player `is_bot: bool` derived from `Room.sim_agents` / `Room.clients` (`engine/kr-server/src/room.rs:81,85`) at the 5 call sites `room.rs:605`, `1061`, `1483`, `1549`, and `1711`.

## 5. Verification steps and real capture output

Command run on devbox against local `/home/dev/src/KrunkRust/target/release/kr-server` (`127.0.0.1:22118`, `--tick-rate 30 --lobby-bots 6`):

```bash
python3 /home/dev/src/krunkbots/python/sleeper_collector.py \
  --ws-url ws://127.0.0.1:22118/ws \
  --http-base http://127.0.0.1:22118 \
  --duration 10 \
  --staging-dir /var/tmp/krunk-data/sleeper \
  --label-mode server_state \
  --verify
```

Observed output (2026-12-24, `task-71`, exit code `0`):

- Shard path: `/var/tmp/krunk-data/sleeper/sleeper_1798098438267.jsonl.gz`
- Compressed bytes: `55379` (`raw_bytes`: `2276187`)
- SHA-256: `338a602d33f5149ca9a71f5f873b45316f01ac63a6967ded2fd5bacad7e3c3df`
- Session nonce: `1d5dc003b922cc077e624dbeabe32441`
- Room / map: `VA:fyz64` (`match_id`: `VA_fyz64_1798098438295`, `map_index`: `0`, `map_name`: `Burg`)
- Duration: `10.062 s`, `ticks`: `290`, `close_code`: `1000`, `reconnect_count`: `0`, `decode_errors`: `[]`
- Players seen: `[1, 900000, 900001, 900002, 900003, 900004, 900005]` (1 sleeper agent + 6 co-players)
- Records: `2030` (`SLEEPER_BOT`: `290`, `UNKNOWN`: `1740`)
- Integrity checks: `dropped_samples: 0`, `dropped_nonzero: 0`, `non_monotonic_t_ms: 0`, `duplicate_input_seq: 0`
- S2C frame counts: `0: 3`, `3: 2`, `7: 300`, `frs: 1`, `init: 1`, `io-init: 1`, `k: 100`, `l: 11`, `load: 1`, `pi: 2`, `ready: 1`, `start: 1`, `t: 11`, `uamo: 1`
- `compile_dataset.py` (standard): exit `0`, wrote `/var/tmp/krunk-data/sleeper/sleeper_1798098438267.jsonl.verified.npz` (`16596` bytes, `episodes=7`, `rows=2030`, `synthetic=True`)
- `compile_dataset.py --human-only`: exit `1` (`human_only_rejected: true`, confirming CAP-11 rejects shards with `crypto_verified: false`)
