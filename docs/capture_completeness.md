# Capture completeness report (2026-12-24)

## Summary

Extended `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c` (commit `0a179777e`, pushed to `origin/main` as `e9x`) to track live enemy entities, self state, hit/damage events, and kill events directly from existing S->C packets, and to emit them inside the signed v2 JSONL row payload before RFC 2104 HMAC-SHA256 signing runs. Updated `/home/dev/src/krunkbots/python/human_aim_extractor.py` and `/home/dev/src/krunkbots/python/human_aim_reference.py` to consume the new fields and emit reference schema `2.0.0` at `/home/dev/src/krunkbots/docs/human_aim_reference.json` (`sha256: 4815c753fcf5b609a6b72353369695fa987ff0aaf7fada1b2259cad3ad4be070`, `provisional: true`). Deployed the new `v10_bridge` binary to `edge` (`172.16.5.10`), restarting only `kn-v10-bridge.service` (`MainPID=1820053`); all 47 `kn-gameserver@1..47` units remained active with `0` restarts.

## Current shard schema (pre-fix vs post-fix)

Pre-fix v2 shards (33 shards, 18,703 rows prior to `2026-12-24 07:54:12 UTC`) had:
- `nearest_enemy`: absent (`0/18,703` rows)
- `damage_events`: always `[]` (`0/18,703` rows)
- `events`: always `[]` (`0/18,703` rows)
- `class_index`: hardcoded `0`, `hp`: hardcoded `100`, `mode_id`: omitted
- `recoil_anim_y`, `recoil_mlt`: omitted

Post-fix `v10_bridge` row format (signed in full via `row_sig` over exact UTF-8 JSONL bytes with 64 `'0'` placeholder):
- Existing fields retained unchanged: `schema_version`, `tick`, `t_ms`, `tick_rate_hz`, `send_rate_hz`, `client_dt_ms`, `match_id`, `room_id`, `round_id`, `map_index`, `map_name`, `player_id`, `player_sid`, `session_id`, `is_human`, `source`, `synthetic`, `dropped_samples`, `human_proof`, `pos`, `vel`, `yaw`, `pitch`, `input_seq`, `move_dir`, `input_mask`, `cmd`, `on_ground`, `did_jump`, `crouch_val`, `slide_timer`, `can_slide`, `aim_val`, `weapon`, `god_mode`, `noclip`, `air_time`, `jump_event`.
- New / updated fields inside the HMAC-signed buffer (`row_buf[8192]`):
  - `class_index`: server-reported `spawn.class_index` (from `NET_PACKET_SPAWN` when `spawn.is_you`).
  - `mode_id`: `s->mode_index` clamped to `0..37` (defaults to `0` if out of range).
  - `hp`: server-reported self HP from `NET_PACKET_SPAWN` / `NET_PACKET_HEALTH`, bounded to `[0, 10000]` (defaults to `100` before first spawn/health packet).
  - `recoil_anim_y`: `null` (honest: not carried on the wire in `NetReconPacket` or `NetStatePacket`).
  - `recoil_mlt`: `null` (honest: not carried on the wire in `NetReconPacket` or `NetStatePacket`).
  - `nearest_enemy`: `null` when no active enemy is tracked, otherwise:
    - `target_id` (int): player UID or AI `sid`
    - `is_ai` (bool)
    - `pos` (`[x, y, z]`): raw server position, bounded `[-100000.0, 100000.0]`
    - `vel` (`[vx, vy, vz]`): raw finite-difference velocity in units/s (only when `1 <= dt_ms <= 2000`), bounded `[-10000.0, 10000.0]`
    - `hp` (int): bounded `[0, 10000]`
    - `height` (float): bounded `[0.0, 100.0]`
    - `dist_u` (float): Euclidean distance in units
    - `yaw_err_rad` (float): wrapped raw angle delta `[-pi, pi]` from current input `f_yaw` to target (`bs_drs` convention)
    - `pitch_err_rad` (float): wrapped raw angle delta `[-pi, pi]` from current input `f_pitch` to target
    - `in_fov` (bool): `hypot(yaw_err_rad, pitch_err_rad) <= 1.0471975512` (60 deg half-angle)
    - `line_of_sight`: `null` (honest: bridge has no 3D physics raycaster)
    - `visible_since_ms` (uint64 or `null`): timestamp when `target_id` entered forward FOV continuously
  - `damage_events`: array drained from bounded 32-entry queue per session:
    - Dealt hits (`NET_PACKET_HIT`, preceded optionally by `NET_EXT_KN_HIT_DAMAGE` for fractional `damage_tenths / 10.0`): `{"type":"hit","source_id":self_id,"target_id":int,"amount":float,"damage":float,"headshot":bool,"crit":bool,"kill":bool,"is_ai":bool,"weapon_id":int,"t_ms":uint64}`
    - Taken damage (`NET_PACKET_HEALTH` when `h.uid == self_id && h.has_source && new_hp < prev_hp`): `{"type":"damage","source_id":0,"target_id":self_id,"amount":float,"damage":float,"headshot":false,"crit":false,"kill":bool,"is_ai":false,"weapon_id":-1,"t_ms":uint64}`
  - `events`: array drained from bounded 32-entry queue per session:
    - Kills (`NET_PACKET_KILL`): `{"type":"kill","source_id":killer_id,"killer_id":killer_id,"target_id":victim_id,"victim_id":victim_id,"headshot":bool,"wallbang":bool,"weapon_id":int,"t_ms":uint64}`

## Bounds and poisoning defense

All guards are in `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c` (`trace_finite_bounded`, `trace_on_recon`, `trace_on_input_frames`, `trace_entity_upsert`, `trace_on_hit`, `trace_on_health`):
- `TRACE_MAX_POS_ABS = 100000.0` (position outside range -> dropped, `trace_dropped++`)
- `TRACE_MAX_VEL_ABS = 10000.0` (velocity outside range -> dropped, `trace_dropped++`)
- `TRACE_MAX_ANGLE_ABS = 100.0` (`f_yaw` or recon `yaw` outside range -> dropped, `trace_dropped++`)
- `TRACE_MAX_PITCH_ABS = 3.1415927` (`f_pitch` outside range -> dropped, `trace_dropped++`)
- `TRACE_MAX_DT_MS = 1000.0` (`dt_ms <= 0.0` or `dt_ms > 1000.0` -> dropped, `trace_dropped++`)
- `TRACE_MAX_HP = 10000`, `TRACE_MAX_DAMAGE = 10000.0`
- `TRACE_MAX_ENTITIES = 64` (stale entities expired after `5000 ms`, dead entities deactivated on `KILL`/`HIT.kill`/`LEAVE`/`AI_REMOVE`/`SPAWN(!active)`)
- `TRACE_MAX_PENDING_DMG = 32`, `TRACE_MAX_PENDING_EV = 32` (overflow increments `trace_dropped`)
- Sequence guard: `f->seq < 0 || (s->trace_have_seq && f->seq <= s->trace_last_seq)` drops negative, duplicate, and regressing `input_seq` values.
- Non-finite values (`NaN`, `Inf`, `-Inf`) are dropped everywhere and never coerced to `0.0`.
- Explicit `isfinite(...)` checks kept in both `trace_on_input_frames` and `trace_on_recon` for `poc_03_bridge_injection.py` compatibility.
- Client-side `nearest_enemy` spoofing: `nearest_enemy` is computed solely on the bridge from server-sent `SPAWN`/`STATE`/`AI_SYNC_V7` packets; the client cannot inject or alter `nearest_enemy`, `damage_events`, or `events`.

## Extractor bug fixed

During PoC execution, `/home/dev/src/krunkbots/python/human_aim_extractor.py` failed when `numpy` was installed because it tried `from compile_dataset import _load_hmac_key, _verify_row_hmac`, whereas `compile_dataset.py` exports `load_hmac_key` and `verify_row_hmac` (taking `(raw_line, rec, key, path, lineno)`). Fixed the import alias and wrapper, and fixed the stdlib fallback HMAC verification to replace the 64-hex `row_sig` value with 64 `'0'` chars (matching `v10_bridge.c` and `compile_dataset.py`).

## PoC results (before and after)

Acceptance PoC: `/home/dev/src/krunkbots/docs/defect_poc/poc_cap_completeness.py`

Before (pre-fix shards in `/var/tmp/krunk-data/aim/extracted_structural.json`, 21 shards / 159 rows):
- `tracking_error_rad`: `insufficient_data_missing_nearest_enemy` (`n=0`)
- `reaction_latency_ms`: `insufficient_data_missing_nearest_enemy` (`n=0`)
- `target_dist_u`: `insufficient_data_missing_nearest_enemy` (`n=0`)
- `hit_rate`: `insufficient_data_missing_hit_events` (`n_hits=0`)
- `headshot_rate`: `insufficient_data_missing_hit_events` (`n_hits=0`)
- `recoil_climb_rad`: `insufficient_data_missing_recoil_telemetry` (`n=0`)

After (`uv run --offline --with numpy python3 /home/dev/src/krunkbots/docs/defect_poc/poc_cap_completeness.py`):
- `PASS 1`: `compile_dataset.py` ACCEPTED new-field signed shard (`rows=10, damage_dealt=100`).
- `PASS 2`: `human_aim_extractor.py --mode strict` + `human_aim_reference.py` v2.0.0 measured `tracking_error_rad (n=10)`, `target_dist_u (n=10)`, `reaction_latency_ms (n=1)`, `flick_time_ms (n=1)`, `overshoot_ratio (n=1)`, `hit_rate=1.0`, `headshot_rate=1.0`, `accuracy_vs_time_since_acquisition`, `aim_error_vs_target_angular_velocity`, `weapon_stratification`; `recoil_climb_rad` stayed `insufficient_data_missing_recoil_telemetry`.
- `PASS 3`: tampered `nearest_enemy.target_id` REJECTED (`invalid HMAC-SHA256 row_sig`).
- `PASS 4`: tampered `nearest_enemy.yaw_err_rad` REJECTED (`invalid HMAC-SHA256 row_sig`).
- `PASS 5`: tampered `damage_events[0].damage` REJECTED (`invalid HMAC-SHA256 row_sig`).
- `PASS 6`: tampered `events[0].headshot` REJECTED (`invalid HMAC-SHA256 row_sig`).
- `PASS 7`: poisoned rows (`yaw=1e308`, `pitch=99.0`, `dt_ms=5000.0`) DROPPED (`3/3`).
- `PASS 8`: real C11 `trace_finite_bounded()` rejected `NaN`, `Inf`, `-Inf`, `1e308`, and `-100.1`.
- `PASS 9`: `poc_cap_hmac_replay.py` remained `5/5 PASS`.
- `PASS 10`: `docs/human_aim_reference.json` is `schema_version=2.0.0` and `provisional=True`.
- Total: `CAP-COMPLETENESS PASSED: 10/10 checks passed`.

Other suites run locally:
- `cmake --build /home/dev/src/KrunkNative/cmake-build-release --target v10_bridge v10_bridge_test -j8`: exit `0`, zero warnings.
- `/home/dev/src/KrunkNative/cmake-build-release/v10_bridge_test`: `419 checks, 0 failed`.
- `poc_cap01_proof_forgery.py`, `poc_cap02_symlink_toctou.py`, `poc_cap03_disk_and_dropped.py`, `poc_cap04_timestamp_seq_nonfinite.py`: all PASS.
- `poc_03_bridge_injection.py`: PASS.

## Reference schema v2

- Path: `/home/dev/src/krunkbots/docs/human_aim_reference.json`
- SHA-256: `4815c753fcf5b609a6b72353369695fa987ff0aaf7fada1b2259cad3ad4be070`
- `schema_version`: `"2.0.0"`
- `provisional`: `true` (honest: regenerated from 21 clean structural shards / 159 rows, `nz_speed_n=14`, `0 accepted_strict` shards until live post-deploy play occurs).

## Edge deploy and rollback

- Host: `edge` (`172.16.5.10`)
- Target path: `/opt/krunknative-svc/current/bin/v10_bridge`
- Backup path: `/opt/krunknative-svc/current/bin/v10_bridge.prev-20261224T123200Z` (previous sha256 `3962523b0a9f97c3b1a866b1eb2dece3b8942c93f69cc8c85c7e369bb4a87439`)
- New binary sha256: `47340ef92909606e90bb71296304e469e1e3e548d3c3527b15cf87febf8a7bba` (598,000 B)
- Service restarted: `kn-v10-bridge.service` only (`MainPID=1820053`, `ActiveState=active`, `SubState=running`, `NRestarts=0`, `ActiveEnterTimestamp=Thu 2026-12-24 12:33:12 UTC`)
- Health check: `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":1}`
- Game servers untouched: `kn-gameserver active=47`, `kn-gameserver total_restarts=0`
- Active env verified on `/proc/1820053/environ`: `KR_HUMAN_TRACE_ALLOW_HUMAN=1`, `KR_HUMAN_TRACE_DIR=/var/log/krunk-human-trace-v10`, `KR_HUMAN_TRACE_KEY_FILE=/etc/krunknative/human-trace-hmac.key`, `KR_HUMAN_TRACE_SOURCE=server_auth`, `KR_HUMAN_TRACE_SYNTHETIC=false`.
- No files written to `/var/log/krunk-human-trace-v10/` outside the bridge writer.

Rollback command:

```bash
ssh -o BatchMode=yes root@172.16.5.10 'cp -p /opt/krunknative-svc/current/bin/v10_bridge.prev-20261224T123200Z /opt/krunknative-svc/current/bin/v10_bridge.rollback && mv -f /opt/krunknative-svc/current/bin/v10_bridge.rollback /opt/krunknative-svc/current/bin/v10_bridge && systemctl restart kn-v10-bridge.service'
```

## Git push and CI

- Repo: `/home/dev/src/KrunkNative` (`rebel10n/KrunkNative`, pushed as `e9x`, no `Co-Authored-By` trailer, only `server/bridge/v10_bridge.c` committed)
- Commit: `0a179777eaa268cbdfb249c3a325c3878a7859fd` (`v10_bridge: emit bounded nearest_enemy, damage_events, events, and real hp/class/mode under HMAC`)
- CI run: `6b2d1114-a03b` (`https://ci.eli.gift/runs/6b2d1114-a03b`), queued on push.

## Residual honest limits

1. `recoil_anim_y` and `recoil_mlt` are emitted as `null` because `NetReconPacket` and `NetStatePacket` do not carry recoil state on the wire yet.
2. `nearest_enemy.line_of_sight` is emitted as `null` because `v10_bridge` does not run a 3D physics raycaster; `in_fov` and `visible_since_ms` reflect geometric forward-FOV presence only.
3. Live post-deploy signed shard verification awaits the first completed match played by master on the new `v10_bridge` (PID `1820053`).
