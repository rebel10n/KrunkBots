# Human trajectory schema and reference-distribution plan

Date: 2026-12-24
Scope: `KrunkRust` (`engine/kr-server`) and `krunkbots` training and authenticity evaluation pipeline.

This specification defines:
1. The per-sample schema for human player trajectories (schema version 2, backward-compatible with `KrunkBotTelemetryTickV1` in `/home/dev/src/krunk-bots/schema/telemetry_schema.json`).
2. The on-disk dataset formats (`.jsonl.gz` archival shards and `.npz` compiled tensor bundles).
3. The server-side and wire-level capture procedures from master's `kr-server` instance.
4. The reference-distribution authenticity plan for comparing neural bot policies against real human telemetry.

## 1. Per-sample trajectory schema (v2)

Each record represents one authoritative movement sample for one alive player on one server tick (or one unpacked C2S `"q"` input substep within that tick). Records are keyed by `(match_id, round_id, player_id, tick, input_seq)`.

### Required fields

| Field | Type | Units / Range | Source in `kr-server` | Description |
| --- | --- | --- | --- | --- |
| `schema_version` | `u8` | `2` | constant | Schema revision (`2` extends v1 `#210` contract). |
| `tick` | `u64` | monotonic `>= 0` | `Room.tick_count` (`room.rs:58`) | Authoritative room tick counter (widened from `u32` to `u64` in recorder to avoid wrap). |
| `t_ms` | `u64` | epoch ms | `room::now_ms()` | Wall-clock timestamp when the sample was recorded. |
| `tick_rate_hz` | `u32` | Hz (e.g. `20` or `30`) | `Room.tick_rate` (`room.rs:56`) | Authoritative server simulation tick rate. |
| `send_rate_hz` | `u32` | Hz (e.g. `10` or `20`) | `Room.send_frequency` (`room.rs:57`) | Server `"k"` broadcast rate (`snf`). |
| `client_dt_ms` | `f64` | ms (`1.0..=33.0`) | `UnpackedInputFrame.delta_ms` (`protocol.rs:427`) | Clamped per-substep input delta (`dt = delta_ms / 1000.0`). Reciprocal `1000.0 / client_dt_ms` is the client frame rate. |
| `match_id` | `string` | non-empty | `<game_id>_<start_ms>_m<NNNN>` | Unique match identifier for the shard. |
| `room_id` | `string` | non-empty | `Room.game_id` (`room.rs:51`) | Room code (for example `SSS:fyz64`). |
| `round_id` | `string` | non-empty | `format!("round-{}", Room.round_number)` (`room.rs:977`) | Round identifier within the match. |
| `map_index` | `u32` | `>= 0` | `Room.world.map_index` (`sim.rs:560`) | Official map index (`0` = Burg). |
| `map_name` | `string` | non-empty | `Room.world.map_name` (`room.rs:189`) | Human-readable map name. |
| `player_id` | `u32` | `>= 1` | `PlayerSim.id` (`sim.rs:158`) | Server-assigned player `sid` (also written as `player_sid` for v1 loader compatibility). |
| `session_id` | `string` | non-empty | `ClientSlot.socket_id` or bot id | Per-connection session token (anonymized hash allowed for public sharing, stable within a match). |
| `is_human` | `bool` | `true`/`false` | `Room.clients.contains_key(&p.id)` (`room.rs:1481`) | Distinguishes real WebSocket human players from `simbots.rs` agents. |
| `source` | `string` | enum | recorder tag | One of `"server_auth"`, `"live_match"`, `"server_replay"`, `"headless_sim"`. |
| `pos` | `[f64; 3]` | world units `[x, y, z]` | `PlayerSim.{x, y, z}` (`sim.rs:178-180`) | Post-step authoritative world feet position. |
| `vel` | `[f64; 3]` | world units/s `[vx, vy, vz]` | `PlayerSim.{vel_x, vel_y, vel_z}` (`sim.rs:186-188`) | Post-step authoritative velocity vector. Note: wire `"l"` divides by `1000.0` (units/ms); schema always stores units/s. |
| `yaw` | `f64` | radians `[-pi, pi)` | `PlayerSim.yaw` (`sim.rs:190`) | Horizontal look angle (Krunker heading: forward is `(-sin(yaw), -cos(yaw))`). |
| `pitch` | `f64` | radians `[-pi/2, pi/2]` | `PlayerSim.pitch` (`sim.rs:192`) | Vertical look angle. |
| `input_seq` | `u32` | monotonic | `PlayerSim.last_input_seq` (`sim.rs:251`) | C2S `"q"` input sequence number (`isn`). |
| `move_dir` | `i8` | `-1` or `0..=7` | `UnpackedInputFrame.move_dir` (`protocol.rs:430`) | 8-way Krunker movement code (`-1` = idle). |
| `input_mask` | `u16` | bitmask | packed from `UnpackedInputFrame` | Bitmask of boolean input keys (layout below). |
| `cmd` | `number[15]` | C2S `"q"` tuple | `UnpackedInputFrame` | Exact 15-field C2S `"q"` vector `[isn, dt_ms, pitch_mrad, yaw_mrad, move_dir, shoot, ads, jump, reload, crouch, scroll, wSwap, slowdown, reset, interact]` for backward compatibility with `/home/dev/src/krunk-bots/python/dataset.py`. |
| `on_ground` | `bool` | `true`/`false` | `PlayerSim.on_ground` (`sim.rs:226`) | Post-step ground contact flag. |
| `did_jump` | `bool` | `true`/`false` | `PlayerSim.did_jump` (`sim.rs:222`) | Jump latch (true until jump key is released). |
| `crouch_val` | `f64` | `0.0..=1.0` | `PlayerSim.crouch_val` (`sim.rs:206`) | Continuous crouch interpolation value. |
| `slide_timer` | `f64` | seconds `>= 0.0` | `PlayerSim.slide_timer` (`sim.rs:200`) | Remaining active slide duration (`0.35 s` max). |
| `can_slide` | `bool` | `true`/`false` | `PlayerSim.can_slide` (`sim.rs:202`) | Whether next crouch-landing can trigger slidehop boost (`1.2x`). |
| `aim_val` | `f64` | `0.0..=1.0` | `PlayerSim.aim_val` (`sim.rs:230`) | ADS value (`1.0` = hipfire, `0.0` = fully aimed, matching `PlayerSim`). |
| `weapon` | `i64` | weapon id | `PlayerSim.active_weapon_id()` (`sim.rs:430`) | Active weapon ID (`0..=14`, default `12` melee). |
| `class_index` | `i64` | class id | `PlayerSim.class_index` (`sim.rs:176`) | Equipped class index. |
| `hp` | `i32` | `0..=max_health` | `PlayerSim.health` (`sim.rs:240`) | Current health. |
| `jump_event` | `object\|null` | nullable | `proc_inputs_step` (`sim.rs:2072-2084`) | Non-null only on the exact tick a jump impulse fired. |
| `damage_events` | `array` | `DamageEvent[]` | `Room::resolve_shot` / `ScoringState::apply_damage` | Combat damage/hit/kill/death/respawn events occurring on this tick for this player (also mirrored into `events` for v1 compatibility). |

### `input_mask` bit layout (`u16`)

| Bit | Mask | Key / Signal | Source field |
| --- | --- | --- | --- |
| 0 | `0x0001` | `forward` (`W`) | `axes_from_move_dir(move_dir).0 > 0` |
| 1 | `0x0002` | `backward` (`S`) | `axes_from_move_dir(move_dir).0 < 0` |
| 2 | `0x0004` | `left` (`A`) | `axes_from_move_dir(move_dir).1 < 0` |
| 3 | `0x0008` | `right` (`D`) | `axes_from_move_dir(move_dir).1 > 0` |
| 4 | `0x0010` | `jump` (`Space`) | `UnpackedInputFrame.jump` |
| 5 | `0x0020` | `crouch` (`Shift`) | `UnpackedInputFrame.crouch` |
| 6 | `0x0040` | `shoot` (`LMB`) | `UnpackedInputFrame.shoot` |
| 7 | `0x0080` | `scope` (`RMB`/ADS) | `UnpackedInputFrame.scope` |
| 8 | `0x0100` | `reload` (`R`) | `UnpackedInputFrame.reload` |
| 9 | `0x0200` | `interact` (`F`) | `UnpackedInputFrame.interact` |
| 10 | `0x0400` | `weapon_swap` | `UnpackedInputFrame.weapon_swap > 0 || scroll != 0` |
| 11 | `0x0800` | `reset` | `UnpackedInputFrame.reset > 0` |
| 12-15 | `0xF000` | reserved (`0`) | future flags |

### `jump_event` object schema

Emitted when `!was_did_jump && input.jump && was_on_ground` evaluates true in `sim.rs:2072-2084` (or when a walljump fires in `srm_walljump_reflect_full`, `sim.rs:1133-1141`):

```json
{
  "tick": 1420,
  "t_ms": 1798044912350,
  "input_seq": 884,
  "kind": "ground",
  "takeoff_y": 0.0,
  "vel_y_post": 72.0,
  "horiz_speed_pre": 98.4,
  "horiz_speed_post": 108.2,
  "crouch_val": 0.0,
  "ground_dwell_ms": 33.3,
  "slide_boost_recent": true
}
```

- `kind`: `"ground"` or `"wall"`.
- `ground_dwell_ms`: elapsed time in ms between the most recent airborne-to-ground landing transition (`!prev_on_ground && on_ground`) and this takeoff. `null` for the first jump after spawn.

### `damage_events` / `events` item schema

Aligned with `KrunkBotTelemetryTickV1` and S2C frame IDs (`3=KILL_PLAYER`, `4=DO_DAMAGE`, `5=GET_SCORE`, `6=GET_KILL`):

```json
{
  "type": "damage",
  "tick": 1422,
  "t_ms": 1798044912450,
  "amount": 35,
  "headshot": true,
  "weapon_id": 1,
  "source_id": 101,
  "target_id": 104,
  "frame_id": 4
}
```

Valid `type` values: `"hit"`, `"damage"`, `"kill"`, `"death"`, `"respawn"`.

### Optional enrichment fields

- `god_mode` (`bool`), `noclip` (`bool`): recorded so data hygiene filters can drop cheat-mode ticks (`!god_mode && !noclip`).
- `air_time` (`f64`, seconds): `PlayerSim.air_time` (`sim.rs:236`).
- `nearest_enemy`: `{ "pos": [f64; 3], "vel": [f64; 3], "hp": i32, "line_of_sight": bool }` when computed.

## 2. Dataset file formats

Two complementary formats are specified: JSONL for lossless archival/streaming capture and `.npz` for fast vectorized training and distribution-distance evaluation.

### 2.1 Primary archival format: gzip-compressed JSONL (`.jsonl.gz`)

- **Path layout** (stored locally on `/dev/loop2` under `/var/tmp/krunkbots-data/` or `/dev/loop2` mount, never under `/home/dev/src`; durable copy synced via `rclone` to `gdrive:krunk-bots/telemetry/v2/`):
  - `shards/<match_id>_r<round_number>.jsonl.gz` (written as `.jsonl` while active, gzipped on round end).
  - `shards/index.json` (manifest listing every shard's `match_id`, `room_id`, `round_id`, `map_index`, `map_name`, `tick_rate_hz`, `bytes`, `rows`, `human_rows`, `distinct_humans`, `jump_events`, `damage_events`, `sha256`, and `schema_version`).
- **Row order**: sorted by `(tick, input_seq, player_id)`.
- **Backward compatibility**: every required key from `KrunkBotTelemetryTickV1` (`tick`, `t_ms`, `match_id`, `room_id`, `session_id`, `pos`, `vel`, `yaw`, `pitch`, `cmd`, `hp`, `events`) is present at the top level so existing tooling in `/home/dev/src/krunk-bots/python/dataset.py` reads v2 shards without modification.

### 2.2 Compiled tensor format: NumPy `.npz`

For PyTorch training (Colab GPUs) and SciPy/NumPy reference-distribution computation, JSONL shards are compiled into compressed `.npz` archives per split (`train`, `val`, `human_ref_holdout`), containing flat contiguous arrays partitioned by trajectory episode boundaries:

| Array key | Dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `episode_starts` | `int64` | `[E]` | Start row index of each continuous `(match_id, round_id, player_id)` alive life segment. |
| `episode_lengths` | `int64` | `[E]` | Number of rows in each episode. |
| `episode_map_index` | `uint32` | `[E]` | Map index per episode. |
| `episode_tick_rate` | `uint32` | `[E]` | Server tick rate (Hz) per episode. |
| `tick` | `uint64` | `[N]` | Authoritative server tick. |
| `t_ms` | `uint64` | `[N]` | Timestamp in ms. |
| `client_dt_ms` | `float32` | `[N]` | Per-substep client `dt_ms`. |
| `pos` | `float32` | `[N, 3]` | `[x, y, z]` world position. |
| `vel` | `float32` | `[N, 3]` | `[vx, vy, vz]` velocity (units/s). |
| `yaw` | `float32` | `[N]` | Yaw (radians). |
| `pitch` | `float32` | `[N]` | Pitch (radians). |
| `move_dir` | `int8` | `[N]` | 8-way move direction (`-1..=7`). |
| `input_mask` | `uint16` | `[N]` | Packed input bitmask (`0x0001..0x0800`). |
| `on_ground` | `bool` | `[N]` | Ground contact flag. |
| `did_jump` | `bool` | `[N]` | Jump latch flag. |
| `jump_occurred` | `bool` | `[N]` | True on exact jump takeoff ticks. |
| `ground_dwell_ms` | `float32` | `[N]` | Dwell time before takeoff (`NaN` when not a jump tick). |
| `crouch_val` | `float32` | `[N]` | Crouch value `0..1`. |
| `slide_timer` | `float32` | `[N]` | Active slide timer (s). |
| `aim_val` | `float32` | `[N]` | ADS value (`1.0` hip, `0.0` ADS). |
| `hp` | `int16` | `[N]` | Health. |
| `damage_taken` | `int16` | `[N]` | Sum of incoming damage on this tick. |
| `damage_dealt` | `int16` | `[N]` | Sum of outgoing damage on this tick. |
| `metadata_json` | `str` (scalar) | `()` | UTF-8 JSON string with `schema_version`, `source_shards`, `build_date`, and `sha256` list. |

## 3. Capturing a human reference set from master's server

### 3.1 Authoritative server-side capture (recommended primary path)

Server-side capture on master's `kr-server` (`https://coordinator.krunk.io/`, `/home/dev/src/KrunkRust/engine/kr-server`) records exact human inputs, exact sub-tick `client_dt_ms`, exact jump triggers, and exact unquantized velocities without modifying physics or wire framing.

Tap points in `/home/dev/src/KrunkRust/engine/kr-server/src/`:
1. **Input application and jump trigger**: `room.rs:628-660` (`ClientPacket::InputBatch` loop) and `room.rs:765-780` (`ClientPacket::Input`), immediately around `proc_inputs_step(p, &step, &self.world, &self.weapon_table, dt)` (`sim.rs:1907`).
   - Capture `was_did_jump = p.did_jump` and `was_on_ground = p.on_ground` before `proc_inputs_step`, and compare after: a ground jump occurred on this step iff `!was_did_jump && step.jump && was_on_ground && p.did_jump` (matching `sim.rs:2072-2079`).
   - Record only when `self.clients.contains_key(&p.id)` (human player), `self.scoring.phase == MatchPhase::Active`, `p.alive`, and `!p.god_mode && !p.noclip`.
2. **Damage and kill events**: `room.rs:1078-1115` (`Room::resolve_shot`) and `room.rs:1214` (kill/damage paths calling `self.scoring.apply_damage` at `scoring.rs:351`). Buffer per-player `damage_events` for the current `self.tick_count` and flush into the player's tick record.
3. **Round and map transitions**: `room.rs:1260-1395` (`Room::apply_round_event`), where `self.round_number` increments (`room.rs:1306`, `1350`) and `self.world.map_index` / `self.world.map_name` identify the active map. Rotate and gzip the active `.jsonl` shard on round end.
4. **Non-blocking I/O**: push fixed-size `TrajectorySample` structs into a bounded `std::sync::mpsc::sync_channel` drained by a dedicated writer thread writing to `/dev/loop2` (controlled by an opt-in env var such as `KR_HUMAN_TRACE_DIR`). Drop samples with a counter increment if the channel fills so the 20/30 Hz room tick loop never blocks.

### 3.2 Wire-level capture fallback (client-observed reconstruction)

When server-side tracing is disabled, the existing WS recorder (`/home/dev/src/krunk-bots/crates/recorder`, `krunk-recorder`) joins a live room on `wss://coordinator.krunk.io/ws` and reconstructs trajectories from S2C packets:
- `"init"` (`replication.rs:105-169`): gives `map_index`, `map_name`, `tick_rate`, `send_frequency`, `round_id`.
- `"0"` (`encode_add_players`, `replication.rs:239-304`): gives player `sid`, `name`, `team`, `class_index`, `skins`.
- `"k"` (`encode_update_players`, `replication.rs:308-337`, stride 13): gives `sid`, `x`, `y`, `z`, `yaw_deg`, `pitch_deg`, `stepVal`, `on_ground`, `crouchVal`, `weapon`, `aimVal` for every alive player at `send_frequency` Hz (`ReplicationTracker::select_delta`, `replication.rs:774-805`).
- `"l"` (`encode_sync_player_v27`, `replication.rs:373-404`): gives the local player's authoritative `inputSN`, `x, y, z`, `vel_y/x/z` (in units/ms; multiply by `1000.0`), `yaw`, `on_ground`, `did_jump`, `crouch_val`, `slide_timer` (ms), `can_slide`.
- `"3"` (`encode_kill_player`, `replication.rs:488`), `"4"` (`encode_do_damage`, `replication.rs:439`), `"h"` (`encode_change_health`, `replication.rs:461`), `"5"` (`encode_get_score`, `replication.rs:524`), `"6"` (`encode_get_kill`, `replication.rs:538`): provide combat event labels.

Limitations of wire-level fallback for remote players:
- Remote players' `"k"` frames omit velocity (must be finite-differenced from `pos`), omit `did_jump` (must be inferred from `on_ground: true -> false` with `dy > 0`), and omit exact `shoot`/`reload` inputs.
- Therefore, wire-level capture is suitable for movement distribution benchmarking of remote humans (jump intervals, apex height, finite-difference speed retention) and full action labels for the recorder's own session, while authoritative server-side capture is required for exact human behavioral cloning labels and sub-tick timing analysis.

### 3.3 Dataset hygiene and split discipline

1. Filter to `is_human == true`, `alive == true`, `god_mode == false`, `noclip == false`, and `phase == Active`.
2. Split into `train`, `val`, and `human_ref_holdout` by `match_id` (and by `session_id` where multiple human players exist) so no round leaks between training and authenticity evaluation.
3. Exclude idle/AFK segments (more than 2.0 s with `horiz_speed < 1.0` and zero yaw/pitch change) from movement-distribution histograms, while recording the idle fraction separately.
4. Archive shards under `/dev/loop2` locally and sync to Google Drive (`rclone sync <local_dir> gdrive:krunk-bots/telemetry/v2/`).

## 4. Reference-distribution authenticity plan

A bot that executes frame-perfect 0 ms bhop jumps and constant optimal strafe angles is trivially detectable and feels unnatural. Policy authenticity is evaluated by comparing empirical distributions from bot rollouts (on the same maps, classes, and tick rate) against the held-out human reference set (`human_ref_holdout`).

### 4.1 Target movement distributions

| Metric | Symbol | Extraction formula from trajectory | What it catches |
| --- | --- | --- | --- |
| **Jump interval** | `dt_jump_ms` | `t_ms[j_{k+1}] - t_ms[j_k]` for consecutive `jump_event` triggers within the same alive episode where `dt_jump_ms <= 2000 ms` (active bhop/slidehop chains). Also track `ground_dwell_ms` (landing-to-takeoff delay). | Detects robotic constant-period hopping (zero variance at exact landing tick) or sluggish bots that pause too long on the ground. |
| **Strafe angle** | `theta_strafe` | For airborne ticks (`!on_ground` and `horiz_speed > 10.0`), signed angle in radians between horizontal velocity `v_h = (vel_x, vel_z)` and look forward vector `f = (-sin(yaw), -cos(yaw))`: `atan2(f_x * v_z - f_z * v_x, f_x * v_x + f_z * v_z)`, conditioned on active `A`/`D` strafe input. | Detects bots that either never air-strafe (`theta_strafe ~ 0`) or lock to a fixed mechanical angle instead of human curving arcs. |
| **Speed retention** | `r_speed` | Per landing-to-next-takeoff cycle in a chain (`ground_dwell_ms <= 250 ms`): `r_speed = horiz_speed_post_takeoff / max(horiz_speed_pre_land, 1e-3)`. Also compare the marginal distribution of sustained `horiz_speed` during chains. | Detects bots that lose momentum on every landing (failed slidehop timing, `r_speed < 0.7`) or exploit superhuman zero-loss chains (`r_speed` tightly peaked above human p95). |
| **Apex height** | `h_apex` | For each jump arc starting at `takeoff_y` and ending at the next `on_ground == true` (excluding ledge climbs/drops where `|land_y - takeoff_y| > 2.0`), `h_apex = max_{t in arc}(y[t]) - takeoff_y`. | Verifies crouch-jump and ADS-jump usage distribution against the Krunker v10 flat-ground baseline (`~14.25` units standing hipfire) and detects physics/ceiling clipping anomalies. |

All four distributions are stratified by `map_index` and `class_index` (since `class_speed_mlt` and map geometry affect jump chains) when sample counts permit (`>= 200` events per stratum), with an overall macro-average across strata.

### 4.2 Distribution distance choice: Wasserstein-1 (primary) and KS (secondary)

**Primary metric: 1D Wasserstein-1 distance (`W_1`, Earth Mover's Distance)**
Computed via `scipy.stats.wasserstein_distance(bot_samples, human_samples)` (or exact sorted-quantile L1 integral in pure NumPy/Rust):

$$W_1(P, Q) = \int_{-\infty}^{+\infty} |F_P(x) - F_Q(x)| \, dx$$

Reasons for choosing Wasserstein-1 as the primary authenticity distance:
1. **Interpretable physical units**: `W_1` is directly in ms (`dt_jump_ms`), radians (`theta_strafe`), dimensionless ratio (`r_speed`), and world units (`h_apex`).
2. **Smooth sensitivity to support shifts and spread**: A robotic policy with a narrow spike at `ground_dwell_ms = 0` vs a human distribution spread over `15-80 ms` yields a meaningful, graded `W_1` that improves continuously as human-like rhythm jitter is tuned. By contrast, Kolmogorov-Smirnov (`KS`) saturates at `1.0` whenever supports barely overlap and gives no gradient for how far apart two disjoint distributions are.
3. **Tail sensitivity**: `W_1` integrates the full CDF area, so heavy tails (occasional human missed hops or late slides) are reflected accurately rather than dominated by a single worst-case quantile.

**Secondary diagnostic: two-sample Kolmogorov-Smirnov statistic (`D_KS`)**
Computed via `scipy.stats.ks_2samp(bot_samples, human_samples)`:

$$D_{\text{KS}}(P, Q) = \sup_x |F_P(x) - F_Q(x)|$$

Reasons for pairing `D_KS` as a secondary check:
1. **Mode-spike detection**: `D_KS` immediately flags quantized macro artifacts (for example, 60% of jumps landing on the exact same tick) even if the overall mean and spread look close.
2. **Scale-free pass/fail diagnostic**: `D_KS` is bounded in `[0, 1]` and gives a standard nonparametric check across runs.

### 4.3 Composite human-likeness score

To compare candidate checkpoints on a single leaderboard without mixing units, each metric's `W_1` is normalized by the held-out human reference interquartile range (`IQR_ref = Q75 - Q25`, clamped below by a small physical floor `eps_m` to avoid division by zero):

$$z_m = \frac{W_1(P_{\text{bot}, m}, P_{\text{human}, m})}{\max(\text{IQR}_{\text{human}, m}, \epsilon_m)}$$

The composite authenticity score in `(0, 1]` is:

$$S_{\text{human}} = \exp\left(-\frac{1}{4}\sum_{m \in \{\text{jump}, \text{strafe}, \text{speed}, \text{apex}\}} z_m\right)$$

- `S_human = 1.0` indicates exact distribution match (`W_1 = 0` across all four metrics).
- Human-vs-human split-half evaluation (comparing two disjoint halves of `human_ref_holdout`) establishes the empirical ceiling `S_human_ceil` once real human shards are captured. No baseline numbers are fabricated in advance; all reference thresholds will be populated from the first real human holdout capture.
