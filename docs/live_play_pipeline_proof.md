# Live play and capture pipeline proof

Date: 2026-12-24
Target site: https://rust.krunk.io/ (`?game=VA:fyz64`, Free For All on Burg)
Edge host: `172.16.5.10` (`kn-v10-bridge.service`, `/var/log/krunk-human-trace-v10/shards/`, read-only)

## Explicit synthetic exclusion statement

No synthetic session or unauthenticated shard from this run was folded into `/home/dev/src/krunkbots/docs/human_aim_reference.json`. All shards analyzed below are excluded from human aim calibration. The on-disk SHA-256 of `/home/dev/src/krunkbots/docs/human_aim_reference.json` at the start and end of this run was `4815c753fcf5b609a6b72353369695fa987ff0aaf7fada1b2259cad3ad4be070` (differs from the `e365d32e37123c106b44e55600ae21cededd1336b8eb64b6833540b9f0fc63f3` cited in the handoff brief; this seat did not modify the file).

## Track 1: Capture pipeline proof on edge

The live `kn-v10-bridge.service` drop-in (`/etc/systemd/system/kn-v10-bridge.service.d/human-trace.conf`) sets:

- `KR_HUMAN_TRACE_DIR=/var/log/krunk-human-trace-v10`
- `KR_HUMAN_TRACE_SOURCE=server_auth`
- `KR_HUMAN_TRACE_SYNTHETIC=false`
- `KR_HUMAN_TRACE_ALLOW_HUMAN=1`
- `KR_HUMAN_TRACE_KEY_FILE=/etc/krunknative/human-trace-hmac.key` (`-rw-r----- 1 root kn`, 65 bytes)

### Two deployed binary generations observed on 2026-12-24

1. **PID 1734930 (active 07:54:12 UTC until ~12:33 UTC)**
   - Release path: `/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/v10_bridge` (589,296 bytes, Dec 24 07:54 UTC).
   - Emits `hmac_sha256_v1` signatures verified 100% on edge against `/etc/krunknative/human-trace-hmac.key`.
   - Does NOT emit `mode_id`, `recoil_anim_y`, or `nearest_enemy`.
   - All completed shards verified cleanly with `sig_bad=0`, `sig_missing=0`, `is_human=true`, `synthetic=false`, `origin_verified=true`:
     - `VA_fyz64_2724658251_4lOt1xsSHyGJ_r1.jsonl`: 3,204,477 B, 2,919 rows, `sig_ok=2919`, `nearest_enemy=0`, `damage_events=0`, `events=0`, `jump_event=4`, nonce `6b68f1364920de882a6f94bc060e1986`, 684 duplicate seqs (reset at row 684, tick 683 seq 683 -> tick 684 seq 0, dt_ms 49).
     - `VA_fyz64_2734981196_GeCBCjmoyfsb_r1.jsonl`: 4,621,853 B, 4,205 rows, `sig_ok=4205`, `nearest_enemy=0`, `damage_events=0`, `events=0`, nonce `f6a561f5e84a76b2ee306e2932c85082`, 625 duplicate seqs (reset at row 625, tick 624 seq 624 -> tick 625 seq 0, dt_ms 61).
     - `VA_fyz64_2736504055_zoNYxrE0YRQb_r1.jsonl`: 5,120,377 B, 4,664 rows, `sig_ok=4664`, `nearest_enemy=0`, `damage_events=0`, `events=0`, nonce `2c275075edac73bdd44b5f820695ba8c`, 934 duplicate seqs (reset at row 934, tick 933 seq 933 -> tick 934 seq 0, dt_ms 54).
     - `VA_fyz64_2736784156_2U2Hi5eyvnjg_r1.jsonl`: 2,679,223 B mid-write (grew to 6,155,262 B by 12:32 UTC), 2,435 complete rows parsed, `sig_ok=2435`, `nearest_enemy=0`, `damage_events=0`, `events=0`, nonce `d69b8052adeaaef17faca630052c9c1f`.

2. **PID 1820053 (active ~12:33 UTC onward)**
   - Journal lines confirm full schema v2 writer with `mode_id`, `nearest_enemy`, `damage_events`, and `events` active:
     - `VA_fyz64_2736921069_Ql0ZdbCyXzBW_r1.jsonl`: 2,115,067 B, 1,480 rows, `dropped=8`, `sig_ok=1480`, `sig_bad=0`, `has_mode_id=1480`, `nearest_enemy_nonnull=1480`, `damage_events_nonempty=4`, `events_nonempty=7`.
     - `VA_fyz64_2736944231_CeEsA5yICH8w_r1.jsonl`: 21,230 B, 15 rows, `dropped=456`.
     - `VA_fyz64_2736953011_pnBCYoU4MR38_r1.jsonl`: 2,429,944 B, 1,700 rows, `dropped=483`, `sig_ok=1700`, `sig_bad=0`, `has_mode_id=1700`, `nearest_enemy_nonnull=1700`, `damage_events_nonempty=10`, `events_nonempty=12`.
   - Additional shards observed on edge at 12:34 UTC: `VA_fyz64_2736821388_7Ig1NCKXhXLU_r1.jsonl` (4,160,278 B), `VA_fyz64_2736829388_YUzuv3p30rzK_r1.jsonl` (1,295,942 B), `VA_fyz64_2736879927_gV6hkKMx5K21_r1.jsonl` (22,381 B), `VA_fyz64_2736881589_vzB50aSn52KZ_r1.jsonl` (2,155,611 B), `VA_fyz64_2736924315_BBYJfQfYxrGR_r1.jsonl` (9,192 B), `VA_fyz64_2736950414_jPFPudwgMChb_r1.jsonl` (22,001 B).

## Compile results (`compile_dataset.py --human-only`)

Interpreter: `/home/dev/.venvs/krunkbots/bin/python3`
Script: `/home/dev/src/krunkbots/python/compile_dataset.py`
Staging directory: `/var/tmp/krunk-data/post_fix_shards/`

All five pulled post-fix shards exited non-zero under `--human-only`:

- `VA_fyz64_2724658251_4lOt1xsSHyGJ_r1.jsonl`: `ValueError: episode ('VA:fyz64_2724658251', 'round-1', 24): duplicate input_seq 0`
- `VA_fyz64_2734981196_GeCBCjmoyfsb_r1.jsonl`: `ValueError: episode ('VA:fyz64_2734981196', 'round-1', 32): duplicate input_seq 0`
- `VA_fyz64_2736504055_zoNYxrE0YRQb_r1.jsonl`: `ValueError: episode ('VA:fyz64_2736504055', 'round-1', 40): duplicate input_seq 0`
- `VA_fyz64_2736921069_Ql0ZdbCyXzBW_r1.jsonl`: `ValueError: ...:9: non-zero or invalid dropped_samples=8`
- `VA_fyz64_2736953011_pnBCYoU4MR38_r1.jsonl`: `ValueError: ...:484: non-zero or invalid dropped_samples=483`

## Defects discovered

1. **Synthetic/origin-only attestation (`server/bridge/v10_bridge.c:1335-1348`, `1647`)**: `is_human` is computed from `KR_HUMAN_TRACE_ALLOW_HUMAN=1`, `KR_HUMAN_TRACE_SYNTHETIC=false`, `KR_HUMAN_TRACE_SOURCE=server_auth`, and the HTTP `Origin` header (`https://rust.krunk.io`, `https://beta.krunk.io`, `https://krunk.io`). A synthetic client sending a matching `Origin` header gets `is_human: true`, `synthetic: false`, `source: "server_auth"`, `crypto_verified: true`, and a valid HMAC-SHA256 `row_sig`.
2. **Optional HMAC check in `compile_dataset.py:408`**: when `--hmac-key-file` and env vars are absent, `--human-only` skips `verify_row_hmac()` and trusts the JSON `human_proof.crypto_verified` boolean.
3. **Cumulative `dropped_samples` hard-abort (`compile_dataset.py:101`)**: `v10_bridge.c` increments `s->trace_dropped` monotonically for the rest of a session whenever any frame is dropped, so every subsequent valid signed row carries `dropped_samples > 0` and causes `compile_dataset.py` to reject the entire shard.
4. **Mid-round `input_seq` reset to 0**: in the three PID 1734930 shards, `input_seq` reset to `0` at ticks 684, 625, and 934 with zero position change and 49-61 ms `dt_ms`, causing duplicate `input_seq` rejections in `compile_dataset.py:127`. In PID 1820053, CAP-04 (`v10_bridge.c:1566`) drops regressing seqs, which triggers `dropped_samples > 0` and blocks compilation.

## Track 2: Browser probe, WebGL2 finding, and screenshots

### Browser setup

- `host-desktop-mcp` `firefox_list_tabs` returned: `Error: Firefox WebDriver BiDi not reachable at http://127.0.0.1:9222. Start Firefox with: firefox --remote-debugging-port 9222`. Port `9222` was already bound by Brave (`Chrome/158.0.8127.42`).
- Opened a fresh temporary tab in Brave CDP (`AB4DEEB95406E422A2CC9F31177C3DD7`) to `https://rust.krunk.io/`, captured screenshots, probed WebGL2, and closed the tab after capture.

### Login gate and gameplay status

- No login gate blocked entry. The page redirected to `https://rust.krunk.io/?game=VA:fyz64` showing `Now Playing: Free For All on Burg | New York | INVITE - JOIN | 1ms` and `CLICK TO PLAY` (`Login or Register` is optional in the top-left bar).
- 20 minutes of active in-game movement/shooting could not be completed over headless CDP because synthetic clicks triggered `pointerlockerror` four times (`document.pointerLockElement` stayed `null`). No browser security check or challenge was bypassed.

### WebGL2 finding

- No WebGL2 context refusal error occurred in Brave `Chrome/158.0.8127.42`.
- `webgl2_ok`: `true`
- `gl_version`: `WebGL 2.0 (OpenGL ES 3.0 Chromium)`
- `unmasked_vendor`: `Google Inc. (Google)`
- `unmasked_renderer`: `ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)` (software rendering)
- Console output: `kr-tier software (cached) res=0.75 lighting=1 shadows=off renderer=`, `[sw] registered with scope https://rust.krunk.io/`, `krunker worker ready Gl single worker ./pkg-gl`. Zero JS exceptions.

### Screenshots saved (`/var/tmp/krunk-data/screenshots/`)

- `00_loading.png` (84,740 B): `Loading (WebGL2, single-threaded)...` with logo and spinner.
- `01_landing.png` (62,162 B): initial menu overlay while `Logging in...`, solid black background behind UI, faint radial vignette, empty black `Live Streams` thumbnail box.
- `02_after_load.png` (225,820 B): Burg main menu (`CLICK TO PLAY`), shadowed alley camera angle with dark grey sky/walls.
- `03_ingame_hud.png` (268,462 B): Burg main menu after camera shift, showing brighter blue-grey sky, castle tower, stairs, wood-framed house, trees, player model, and assault rifle viewmodel.
- `04_spawn_attempt.png` (261,901 B): Burg main menu after click attempt (`CLICK TO PLAY` fading).
- `05_after_focus_click.png` (294,612 B): Burg main menu after `Page.bringToFront` click (`pointerlockerror` prevented active HUD lock).

### Worst-looking screen

- `/var/tmp/krunk-data/screenshots/01_landing.png` (62,162 B). Before the map finishes loading during `Logging in...`, the entire 3D viewport behind the menu is flat black with a faint circular vignette, no sky or geometry, and an empty black `Live Streams` thumbnail box. Among the rendered 3D frames, `02_after_load.png` is darker and lower-contrast than `03_ingame_hud.png` because the camera sits in a shadowed alley looking at unlit grey walls.
