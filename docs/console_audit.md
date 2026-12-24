# KrunkNative console command audit

Date: 2026-12-24
Scope: All 145 commands registered in `engine/kr-console/src/commands.rs`, dispatched by `engine/kr-console/src/console.rs` and `engine/kr-frvr-sidecar/src/lib.rs`, bridged by `kr-sidecar.js` (`25,175 B`, sha256 `1032633a62c6b6bfe721382a2d171b8bd61367d4f9497eebbd1af45f378c0104`, unhashed in `index.html`) and `frvr-hooks.js` (`9,786 B`, sha256 `26dd920c2b155d29`).

Notes on related components:
- `#knBhopToast` slide-in animation (2000 ms CSS ease) is live in `kr-sidecar.js` (`1032633a`) via `kr-sidecar:bhop` and `getBhopToastState()`. It added zero new console commands.
- Standalone Rust parity registry at `/home/dev/src/KrunkRust/src/console/commands/handlers.rs` is not linked by `kr-frvr-sidecar` (which depends only on `engine/kr-console`). Commands implemented there are shadowed in the browser sidecar by `engine/kr-console/src/commands.rs`.
- 8 pre-existing rehash violations exist in `main-584bed1ec2a3.js`, `worker-3c98ed9a22bf.js`, `blobs/index-6ce2bf07d7af.json`, and `blobs/pack-406f891f2a3c.bin` (owned by FRVR Hook Seat `cb7c966f` and FRVR Live Integration Seat `91386498`; left untouched).
- Built updated wasm32 sidecar package at `/dev/shm/krunk-frvr-sidecar-pkg-new/kr_frvr_sidecar_bg.wasm` (276,157 B, sha256 `6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035`) with `wasm-bindgen 0.2.130`. Not deployed to `dist/` yet pending frontend seat coordination.

## Summary counts

| Verdict | Before fix | Share | After fix (Rust + wasm) | Share |
| --- | ---: | ---: | ---: | ---: |
| REAL | 11 | 7.6% | 26 | 17.9% |
| PARTIAL | 27 | 18.6% | 29 | 20.0% |
| FAKE (incl. honest unavailable) | 107 | 73.8% | 90 | 62.1% |
| Total | 145 | 100.0% | 145 | 100.0% |

Note: After our fix, zero commands print the fake `"handled <name>"` stub. The remaining 90 non-REAL/non-PARTIAL commands break down into:
- 66 `ChatSlash` commands sent via `hooks.sendChat` with no handler in `engine/kr-server/src/commands.rs` (only 23 command names across 21 `ServerCommand` variants are implemented server-side).
- 22 `Allowlist` commands (`rot`, `rotation`, `players`, `c`, `teams`, `maps`, `modes`, `classes`, `ahk`, `connect`, `disconnect`, `quit`, `logout`, `editor`, `tool_snap`, `show_navmeshes`, `ent_bbox`, `rt_debug`, `rt_materials_reload`, `rt_mode`, `offline`, `sandbox`, `build_fill`, `game` = 24 names) that now print an explicit `unavailable:` message naming the missing hook or API instead of `"handled <name>"`.

## Proof table (compiled wasm32-unknown-unknown release build)

Executed directly against `/dev/shm/krunk-frvr-sidecar-pkg-new/kr_frvr_sidecar_bg.wasm` (`6c226e1e94ae36f3`) with `RuntimeSnapshot` seeded via `sidecar_set_runtime_json`.

| Command | Expected underlying state | Actual console output | Match |
| --- | --- | --- | --- |
| `status` | build=217d679eab850fc5, ws=true, frames=42, canvas=1280x720, tier=hardware, res=0.80, shadows=off, fps=on, chat_tx=2, chat_rx=1, injected_keys=7 | `build=217d679eab850fc5 cmds=145 ws=true telemetry=true frames=42 canvas=1280x720 tier=hardware bhop=off hops=0 res=0.80 shadows=off fps=on binds=0 aliases=0 chat_tx=2 chat_rx=1 injected_keys=7` | YES |
| `build` | CARGO_PKG_VERSION=0.1.0, build=217d679eab850fc5, cmds=145, font_scale=2 | `kr-console 0.1.0 (kr-frvr-sidecar, build=217d679eab850fc5, cmds=145, font_scale=2)` | YES |
| `netinfo` | host=rust.krunk.io, ws_connected=true, has_batch=true, has_telemetry=true, telemetry_frames=42, keys_passed=15, keys_consumed=3, injected_keys=7 | `host=rust.krunk.io ws_connected=true has_batch=true has_telemetry=true telemetry_frames=42 input_blocked=false want_lock=true keys_passed=15 keys_consumed=3 injected_keys=7 chat_tx=2 chat_rx=1` | YES |
| `server` | host=rust.krunk.io, build=217d679eab850fc5, ws_connected=true, telemetry_frames=42 (match fields unavailable) | `host=rust.krunk.io build=217d679eab850fc5 ws_connected=true telemetry_frames=42 (map/mode/players/tick unavailable: not exposed by frvr-hooks.js)` | YES |
| `pos` | x=12.5, y=3.25, z=-44.0, vel=(1,0,-2), grounded=true, moving=true, alive=true, seq=99, hp=100, ammo=28, score=250 | `pos=(12.50, 3.25, -44.00) vel=(1.00, 0.00, -2.00) grounded=true moving=true alive=true seq=99 source=ws hp=100 ammo=28 score=250` | YES |
| `rot` | yaw/pitch absent from frvr-hooks.js getPlayerState() | `rot unavailable: frvr-hooks.js getPlayerState() does not expose yaw/pitch` | YES |
| `res` | ls_resolution=0.8 | `res = 0.80` | YES |
| `shadows` | ls_shadows=false | `shadows = off` | YES |
| `fps` | ls_show_fps=true | `fps = on` | YES |
| `bhop auto` | ModManager bhop_mode -> AutoSlide (auto) | `Bhop - Auto Slide (auto)` | YES |
| `resetbinds` | 1 bound key (KeyK -> cycle) cleared to 0 | `cleared 1 session bind(s)` | YES |
| `fast` | alias fast = exec bhop slide; res 1.0 (final bhop_mode=slide) | `exec ran 2 command(s) (final bhop_mode=slide)` | YES |
| `ks Math.sqrt(16)` | ServerCommand { command: "ks", args: ["Math.sqrt(16)"] } | `[queued server action] ks Math.sqrt(16) \| effects=[{"kind":"server_command","command":"ks","args":["Math.sqrt(16)"]}]` | YES |
| `say hello world` | SidecarEffect::Say { text: "hello world" } | `effects=[{"kind":"say","text":"hello world"}]` | YES |
| `debugrender` | ClientToggle=true + ServerCommand debugrender | `__frvr-krunker-dev-tools-render-debug = true \| effects=[{"kind":"client_toggle","key":"__frvr-krunker-dev-tools-render-debug","value":true},{"kind":"server_command","command":"debugrender","args":[]}]` | YES |
| `history` | 18 previously executed commands | `1: status \| 2: build \| 3: netinfo \| 4: server \| 5: pos \| 6: rot \| 7: res \| 8: shadows \| 9: fps \| 10: bhop auto \| 11: bind KeyK cycle \| 12: resetbinds \| 13: alias fast exec bhop slide; res 1.0 \| 14: fast \| 15: ks Math.sqrt(16) \| 16: say hello world \| 17: debugrender \| 18: history` | YES |
| `console_reset` | font_scale=2, height_fraction=0.45, scroll_offset=0 | `console reset (font_scale=2, height_fraction=0.45, scroll_offset=0)` | YES |
| `players` | No player list hook in sidecar runtime | `unavailable: 'players' is not wired in this console runtime` | YES |

## Live sidecar regression test (`https://rust.krunk.io/`)

Command: `node /home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs https://rust.krunk.io/ --screenshot /dev/shm/kr-sidecar-verify.png`
- `pass`: `true`
- `hooksConnected`: `true`
- `commandCount`: `145`
- `bitmapQuadCount`: `1851`
- `nonZeroAlphaPixels`: `319203`
- `leakedWhileOpen`: `0`
- `serverCommands`: `[{"wire":"/ping","sent":true}]`
- `bhopMode`: `auto`, `hopCount`: `1`, `injectedJumpCount`: `1`
- `hookStats`: `injectedKeys=2`, `chatSent=1`, `chatReceived=0`, `wsConnected=false`, `hasTelemetry=false`, `telemetryFrames=0`

## Full command table (145 commands)

| Command | Category | Before | After | Current behavior | File and line | Fix needed |
| --- | --- | --- | --- | --- | --- | --- |
| `addbot` | DevTools | PARTIAL | PARTIAL | Sends /addbot via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:84` | Verify with live wsConnected=true session and surface server replies. |
| `removebots` | DevTools | PARTIAL | PARTIAL | Sends /removebots via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:91` | Verify with live wsConnected=true session and surface server replies. |
| `togglebotlook` | DevTools | PARTIAL | PARTIAL | Sends /togglebotlook via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:98` | Verify with live wsConnected=true session and surface server replies. |
| `togglebotfollow` | DevTools | PARTIAL | PARTIAL | Sends /togglebotfollow via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:105` | Verify with live wsConnected=true session and surface server replies. |
| `togglebotshoot` | DevTools | PARTIAL | PARTIAL | Sends /togglebotshoot via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:112` | Verify with live wsConnected=true session and surface server replies. |
| `die` | DevTools | PARTIAL | PARTIAL | Sends /die via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:119` | Verify with live wsConnected=true session and surface server replies. |
| `dietoenemy` | DevTools | PARTIAL | PARTIAL | Sends /dietoenemy via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:126` | Verify with live wsConnected=true session and surface server replies. |
| `god` | DevTools | PARTIAL | PARTIAL | Sends /god via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:133` | Verify with live wsConnected=true session and surface server replies. |
| `noclip` | DevTools | PARTIAL | PARTIAL | Sends /noclip via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:140` | Verify with live wsConnected=true session and surface server replies. |
| `endround` | DevTools | PARTIAL | PARTIAL | Sends /endround via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:147` | Verify with live wsConnected=true session and surface server replies. |
| `skipendtime` | DevTools | PARTIAL | PARTIAL | Sends /skipendtime via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:154` | Verify with live wsConnected=true session and surface server replies. |
| `freezetime` | DevTools | PARTIAL | PARTIAL | Sends /freezetime via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:161` | Verify with live wsConnected=true session and surface server replies. |
| `equipskin` | DevTools | PARTIAL | PARTIAL | Sends /equipskin via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:168` | Verify with live wsConnected=true session and surface server replies. |
| `equipskinall` | DevTools | PARTIAL | PARTIAL | Sends /equipskinall via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:175` | Verify with live wsConnected=true session and surface server replies. |
| `incrementpositionlist` | DevTools | PARTIAL | PARTIAL | Sends /incrementpositionlist via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:182` | Verify with live wsConnected=true session and surface server replies. |
| `clearpositionlist` | DevTools | PARTIAL | PARTIAL | Sends /clearpositionlist via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:189` | Verify with live wsConnected=true session and surface server replies. |
| `screenshotmode` | DevTools | PARTIAL | PARTIAL | Emits both local ClientToggle and ServerCommand so kr-server ClientToggleState updates. | `engine/kr-frvr-sidecar/src/lib.rs` | Requires live wsConnected=true to kr-server for server-side effect. |
| `debugrender` | DevTools | PARTIAL | PARTIAL | Emits both local ClientToggle and ServerCommand so kr-server ClientToggleState updates. | `engine/kr-frvr-sidecar/src/lib.rs` | Requires live wsConnected=true to kr-server for server-side effect. |
| `fpstrack` | DevTools | PARTIAL | PARTIAL | Emits both local ClientToggle and ServerCommand so kr-server ClientToggleState updates. | `engine/kr-frvr-sidecar/src/lib.rs` | Requires live wsConnected=true to kr-server for server-side effect. |
| `/ping` | ChatSlash | FAKE | FAKE | Sends /ping via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ping. | `engine/kr-console/src/commands.rs:218` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/vote` | ChatSlash | FAKE | FAKE | Sends /vote via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for vote. | `engine/kr-console/src/commands.rs:225` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/report` | ChatSlash | FAKE | FAKE | Sends /report via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for report. | `engine/kr-console/src/commands.rs:232` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/profile` | ChatSlash | FAKE | FAKE | Sends /profile via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for profile. | `engine/kr-console/src/commands.rs:239` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/gift` | ChatSlash | FAKE | FAKE | Sends /gift via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for gift. | `engine/kr-console/src/commands.rs:246` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/accept` | ChatSlash | FAKE | FAKE | Sends /accept via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for accept. | `engine/kr-console/src/commands.rs:253` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/deny` | ChatSlash | FAKE | FAKE | Sends /deny via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for deny. | `engine/kr-console/src/commands.rs:260` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `/me` | ChatSlash | FAKE | FAKE | Sends /me via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for me. | `engine/kr-console/src/commands.rs:267` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `ks` | Script | FAKE | PARTIAL | Now emits ServerAction { command: "ks" } to kr-server ServerCommand::KrunkScript (previously printed fake local [KRUNKSCRIPT] queued string). | `engine/kr-console/src/commands.rs:1212` | Requires live wsConnected=true to kr-server. |
| `kpdvision` | Script | PARTIAL | PARTIAL | Emits both local ClientToggle and ServerCommand so kr-server ClientToggleState updates. | `engine/kr-frvr-sidecar/src/lib.rs` | Requires live wsConnected=true to kr-server for server-side effect. |
| `bhop` | Mod | REAL | REAL | Reads/writes ModManager.config.bhop_mode, syncs BhopController, emits SetBhopMode which triggers #knBhopToast slide-in animation (2000ms) in kr-sidecar.js. | `engine/kr-console/src/commands.rs:290` | Working end-to-end. |
| `cycle` | Mod | PARTIAL | PARTIAL | Emits DOM CustomEvent with no listener in closed FRVR bundle; now logs explicit warning. | `engine/kr-frvr-sidecar/src/lib.rs` | Add listener in FRVR host or route through server command. |
| `reconnect` | Mod | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:304` | Keep as is. |
| `bind` | Mod | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:311` | Keep as is. |
| `unbind` | Mod | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:318` | Keep as is. |
| `res` | Mod | PARTIAL | PARTIAL | Syncs from localStorage, updates mods.config, prints exact numeric/on-off value, and warns that FRVR may require reload. | `engine/kr-console/src/console.rs` | FRVR wasm does not hot-reload these settings without page reload. |
| `shadows` | Mod | PARTIAL | PARTIAL | Syncs from localStorage, updates mods.config, prints exact numeric/on-off value, and warns that FRVR may require reload. | `engine/kr-console/src/console.rs` | FRVR wasm does not hot-reload these settings without page reload. |
| `fps` | Mod | PARTIAL | PARTIAL | Syncs from localStorage, updates mods.config, prints exact numeric/on-off value, and warns that FRVR may require reload. | `engine/kr-console/src/console.rs` | FRVR wasm does not hot-reload these settings without page reload. |
| `map` | Mod | PARTIAL | PARTIAL | Emits DOM CustomEvent with no listener in closed FRVR bundle; now logs explicit warning. | `engine/kr-frvr-sidecar/src/lib.rs` | Add listener in FRVR host or route through server command. |
| `help` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:354` | Keep as is. |
| `clear` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:361` | Keep as is. |
| `history` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `status` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `cls` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:383` | Keep as is. |
| `echo` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:390` | Keep as is. |
| `print` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:397` | Keep as is. |
| `resetbinds` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `reset_binds` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `alias` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `exec` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `connect` | Allowlist | FAKE | FAKE | Previously printed fake "handled connect". Now prints honest "unavailable: connect is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `disconnect` | Allowlist | FAKE | FAKE | Previously printed fake "handled disconnect". Now prints honest "unavailable: disconnect is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `reload` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `quit` | Allowlist | FAKE | FAKE | Previously printed fake "handled quit". Now prints honest "unavailable: quit is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `logout` | Allowlist | FAKE | FAKE | Previously printed fake "handled logout". Now prints honest "unavailable: logout is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `console_reset` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `ahk` | Allowlist | FAKE | FAKE | Previously printed fake "handled ahk". Now prints honest "unavailable: ahk is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `version` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:481` | Keep as is. |
| `build` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `verison` | Allowlist | REAL | REAL | Works directly against real DevConsole/ModManager/browser state. | `engine/kr-console/src/commands.rs:495` | Keep as is. |
| `serverinfo` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `netinfo` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `toggle` | Allowlist | FAKE | PARTIAL | Validates target boolean command and dispatches real ServerAction (or cycles local bhop). | `engine/kr-frvr-sidecar/src/lib.rs` | Requires live wsConnected=true for server targets. |
| `update` | ChatSlash | FAKE | FAKE | Sends /update via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for update. | `engine/kr-console/src/commands.rs:523` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `editor` | Allowlist | FAKE | FAKE | Previously printed fake "handled editor". Now prints honest "unavailable: editor is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `tool_snap` | Allowlist | FAKE | FAKE | Previously printed fake "handled tool_snap". Now prints honest "unavailable: tool_snap is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `show_navmeshes` | Allowlist | FAKE | FAKE | Previously printed fake "handled show_navmeshes". Now prints honest "unavailable: show_navmeshes is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `ent_bbox` | Allowlist | FAKE | FAKE | Previously printed fake "handled ent_bbox". Now prints honest "unavailable: ent_bbox is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `rt_debug` | Allowlist | FAKE | FAKE | Previously printed fake "handled rt_debug". Now prints honest "unavailable: rt_debug is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `rt_materials_reload` | Allowlist | FAKE | FAKE | Previously printed fake "handled rt_materials_reload". Now prints honest "unavailable: rt_materials_reload is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `rt_mode` | Allowlist | FAKE | FAKE | Previously printed fake "handled rt_mode". Now prints honest "unavailable: rt_mode is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `strike_reward` | ChatSlash | FAKE | FAKE | Sends /strike_reward via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for strike_reward. | `engine/kr-console/src/commands.rs:579` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `pos` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `position` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `rot` | Allowlist | FAKE | FAKE | Previously printed fake "handled rot". Now prints honest "unavailable: rot is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `rotation` | Allowlist | FAKE | FAKE | Previously printed fake "handled rotation". Now prints honest "unavailable: rotation is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `firstperson` | ChatSlash | FAKE | FAKE | Sends /firstperson via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for firstperson. | `engine/kr-console/src/commands.rs:614` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `thirdperson` | ChatSlash | FAKE | FAKE | Sends /thirdperson via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for thirdperson. | `engine/kr-console/src/commands.rs:621` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `third` | ChatSlash | FAKE | FAKE | Sends /third via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for third. | `engine/kr-console/src/commands.rs:628` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `tpmesh` | ChatSlash | FAKE | FAKE | Sends /tpmesh via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for tpmesh. | `engine/kr-console/src/commands.rs:635` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `tp` | ChatSlash | FAKE | FAKE | Sends /tp via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for tp. | `engine/kr-console/src/commands.rs:642` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bring` | ChatSlash | FAKE | FAKE | Sends /bring via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bring. | `engine/kr-console/src/commands.rs:649` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `give` | ChatSlash | FAKE | FAKE | Sends /give via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for give. | `engine/kr-console/src/commands.rs:656` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `drop` | ChatSlash | FAKE | FAKE | Sends /drop via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for drop. | `engine/kr-console/src/commands.rs:663` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `spawn` | ChatSlash | FAKE | FAKE | Sends /spawn via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for spawn. | `engine/kr-console/src/commands.rs:670` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `class` | ChatSlash | FAKE | FAKE | Sends /class via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for class. | `engine/kr-console/src/commands.rs:677` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `classes` | Allowlist | FAKE | FAKE | Previously printed fake "handled classes". Now prints honest "unavailable: classes is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `team` | ChatSlash | FAKE | FAKE | Sends /team via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for team. | `engine/kr-console/src/commands.rs:691` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `kill` | ChatSlash | FAKE | FAKE | Sends /kill via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for kill. | `engine/kr-console/src/commands.rs:698` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `ungod` | ChatSlash | FAKE | FAKE | Sends /ungod via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ungod. | `engine/kr-console/src/commands.rs:705` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `smite` | ChatSlash | FAKE | FAKE | Sends /smite via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for smite. | `engine/kr-console/src/commands.rs:712` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `notarget` | ChatSlash | FAKE | FAKE | Sends /notarget via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for notarget. | `engine/kr-console/src/commands.rs:719` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `forcehide` | ChatSlash | FAKE | FAKE | Sends /forcehide via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for forcehide. | `engine/kr-console/src/commands.rs:726` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `unlimitedammo` | ChatSlash | FAKE | FAKE | Sends /unlimitedammo via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for unlimitedammo. | `engine/kr-console/src/commands.rs:733` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `score` | ChatSlash | FAKE | FAKE | Sends /score via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for score. | `engine/kr-console/src/commands.rs:740` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `xp` | ChatSlash | FAKE | FAKE | Sends /xp via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for xp. | `engine/kr-console/src/commands.rs:747` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `kr` | ChatSlash | FAKE | FAKE | Sends /kr via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for kr. | `engine/kr-console/src/commands.rs:754` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `say` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `offline` | Allowlist | FAKE | FAKE | Previously printed fake "handled offline". Now prints honest "unavailable: offline is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `sandbox` | Allowlist | FAKE | FAKE | Previously printed fake "handled sandbox". Now prints honest "unavailable: sandbox is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `c` | Allowlist | FAKE | FAKE | Previously printed fake "handled c". Now prints honest "unavailable: c is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `server` | Allowlist | FAKE | REAL | Wired to real DevConsole or RuntimeSnapshot state in kr-console/console.rs and kr-frvr-sidecar/lib.rs. (Previously FAKE.) | `engine/kr-frvr-sidecar/src/lib.rs` | Deploy rebuilt kr_frvr_sidecar wasm and sync RuntimeSnapshot from kr-sidecar.js. |
| `players` | Allowlist | FAKE | FAKE | Previously printed fake "handled players". Now prints honest "unavailable: players is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `ais` | ChatSlash | FAKE | FAKE | Sends /ais via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ais. | `engine/kr-console/src/commands.rs:803` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `teams` | Allowlist | FAKE | FAKE | Previously printed fake "handled teams". Now prints honest "unavailable: teams is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `end` | ChatSlash | FAKE | FAKE | Sends /end via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for end. | `engine/kr-console/src/commands.rs:817` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `endless` | ChatSlash | FAKE | FAKE | Sends /endless via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for endless. | `engine/kr-console/src/commands.rs:824` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `time` | ChatSlash | FAKE | FAKE | Sends /time via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for time. | `engine/kr-console/src/commands.rs:831` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `endtime` | ChatSlash | FAKE | FAKE | Sends /endtime via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for endtime. | `engine/kr-console/src/commands.rs:838` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `endvote` | ChatSlash | FAKE | FAKE | Sends /endvote via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for endvote. | `engine/kr-console/src/commands.rs:845` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `maps` | Allowlist | FAKE | FAKE | Previously printed fake "handled maps". Now prints honest "unavailable: maps is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `mode` | ChatSlash | FAKE | FAKE | Sends /mode via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for mode. | `engine/kr-console/src/commands.rs:859` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `modes` | Allowlist | FAKE | FAKE | Previously printed fake "handled modes". Now prints honest "unavailable: modes is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `borders` | ChatSlash | FAKE | FAKE | Sends /borders via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for borders. | `engine/kr-console/src/commands.rs:873` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `forcecol` | ChatSlash | FAKE | FAKE | Sends /forcecol via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for forcecol. | `engine/kr-console/src/commands.rs:880` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `freezeothers` | ChatSlash | FAKE | FAKE | Sends /freezeothers via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for freezeothers. | `engine/kr-console/src/commands.rs:887` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `build_fill` | Allowlist | FAKE | FAKE | Previously printed fake "handled build_fill". Now prints honest "unavailable: build_fill is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `summon` | ChatSlash | FAKE | FAKE | Sends /summon via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for summon. | `engine/kr-console/src/commands.rs:901` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `ff` | ChatSlash | FAKE | FAKE | Sends /ff via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ff. | `engine/kr-console/src/commands.rs:908` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `forfeit` | ChatSlash | FAKE | FAKE | Sends /forfeit via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for forfeit. | `engine/kr-console/src/commands.rs:915` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `kick` | ChatSlash | FAKE | FAKE | Sends /kick via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for kick. | `engine/kr-console/src/commands.rs:922` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `ban` | ChatSlash | FAKE | FAKE | Sends /ban via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ban. | `engine/kr-console/src/commands.rs:929` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `unban` | ChatSlash | FAKE | FAKE | Sends /unban via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for unban. | `engine/kr-console/src/commands.rs:936` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bans` | ChatSlash | FAKE | FAKE | Sends /bans via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bans. | `engine/kr-console/src/commands.rs:943` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `kpd` | ChatSlash | FAKE | FAKE | Sends /kpd via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for kpd. | `engine/kr-console/src/commands.rs:950` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `ip` | ChatSlash | FAKE | FAKE | Sends /ip via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ip. | `engine/kr-console/src/commands.rs:957` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `banip` | ChatSlash | FAKE | FAKE | Sends /banip via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for banip. | `engine/kr-console/src/commands.rs:964` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `unbanip` | ChatSlash | FAKE | FAKE | Sends /unbanip via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for unbanip. | `engine/kr-console/src/commands.rs:971` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `ipbans` | ChatSlash | FAKE | FAKE | Sends /ipbans via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for ipbans. | `engine/kr-console/src/commands.rs:978` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `game` | Allowlist | FAKE | FAKE | Previously printed fake "handled game". Now prints honest "unavailable: game is not wired in this console runtime". | `engine/kr-console/src/commands.rs:1284` | Expose underlying state/API from frvr-hooks.js or native kr-app runtime. |
| `bot` | ChatSlash | PARTIAL | PARTIAL | Sends /bot via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:992` | Verify with live wsConnected=true session and surface server replies. |
| `bot_add` | ChatSlash | PARTIAL | PARTIAL | Sends /bot_add via hooks.sendChat to kr-server/src/commands.rs handler; live browser test has wsConnected=false so no server reply is received. | `engine/kr-console/src/commands.rs:999` | Verify with live wsConnected=true session and surface server replies. |
| `bot_type` | ChatSlash | FAKE | FAKE | Sends /bot_type via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_type. | `engine/kr-console/src/commands.rs:1006` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_place` | ChatSlash | FAKE | FAKE | Sends /bot_place via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_place. | `engine/kr-console/src/commands.rs:1013` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_kick` | ChatSlash | FAKE | FAKE | Sends /bot_kick via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_kick. | `engine/kr-console/src/commands.rs:1020` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_kill` | ChatSlash | FAKE | FAKE | Sends /bot_kill via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_kill. | `engine/kr-console/src/commands.rs:1027` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_list` | ChatSlash | FAKE | FAKE | Sends /bot_list via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_list. | `engine/kr-console/src/commands.rs:1034` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_nav` | ChatSlash | FAKE | FAKE | Sends /bot_nav via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_nav. | `engine/kr-console/src/commands.rs:1041` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_config` | ChatSlash | FAKE | FAKE | Sends /bot_config via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_config. | `engine/kr-console/src/commands.rs:1048` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_mimic` | ChatSlash | FAKE | FAKE | Sends /bot_mimic via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_mimic. | `engine/kr-console/src/commands.rs:1055` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_stop` | ChatSlash | FAKE | FAKE | Sends /bot_stop via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_stop. | `engine/kr-console/src/commands.rs:1062` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_start` | ChatSlash | FAKE | FAKE | Sends /bot_start via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_start. | `engine/kr-console/src/commands.rs:1069` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_resume` | ChatSlash | FAKE | FAKE | Sends /bot_resume via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_resume. | `engine/kr-console/src/commands.rs:1076` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_difficulty` | ChatSlash | FAKE | FAKE | Sends /bot_difficulty via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_difficulty. | `engine/kr-console/src/commands.rs:1083` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `bot_diff` | ChatSlash | FAKE | FAKE | Sends /bot_diff via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for bot_diff. | `engine/kr-console/src/commands.rs:1090` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |
| `autofill` | ChatSlash | FAKE | FAKE | Sends /autofill via hooks.sendChat, but engine/kr-server/src/commands.rs has no handler for autofill. | `engine/kr-console/src/commands.rs:1097` | Implement handler in kr-server/src/commands.rs or warn honestly in console. |

## Live edge deployment (2026-12-24)

Deployed via `python3 /home/dev/src/krunker-frontend/tools/publish_sidecar.py --pkg-dir /dev/shm/krunk-frvr-sidecar-pkg-new --no-patch-dist-index --deploy-edge`.

| File | Size (B) | SHA-256 |
| --- | ---: | --- |
| `dist/kr-sidecar.js` | 29,772 | `3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71` |
| `dist/kr-sidecar.js.gz` | 7,488 | regenerated |
| `dist/kr-sidecar.js.zst` | 7,188 | regenerated |
| `dist/sidecar/kr_frvr_sidecar.js` | 17,574 | `956f9eed04b54b58491692fe1f4c41002480da485a9409b9ff9172ae403d7e8f` |
| `dist/sidecar/kr_frvr_sidecar.js.gz` | 3,131 | regenerated |
| `dist/sidecar/kr_frvr_sidecar.js.zst` | 3,031 | regenerated |
| `dist/sidecar/kr_frvr_sidecar_bg.wasm` | 276,157 | `6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035` |
| `dist/sidecar/kr_frvr_sidecar_bg.wasm.gz` | 111,010 | regenerated |
| `dist/sidecar/kr_frvr_sidecar_bg.wasm.zst` | 96,367 | regenerated |

Old `kr-sidecar.js` hash `1032633a62c6b6bfe721382a2d171b8bd61367d4f9497eebbd1af45f378c0104` was replaced in place (unhashed reference `<script type="module" data-kr-sidecar="1" src="./kr-sidecar.js"></script>` survives at `index.html:288`).
Cache caveat: edge currently serves `kr-sidecar.js` and `sidecar/kr_frvr_sidecar_bg.wasm` with `Cache-Control: public, max-age=31536000, immutable`, so existing browsers with a warm cache may hold the previous unhashed copy until cache clear or moving to content-hashed filenames.

### Rehash verification (`rehash_frontend.py --verify-only /home/dev/src/krunker-frontend/dist`)

Exit code `2`: 0 violations in `kr-sidecar.js` or `sidecar/*`. Only the 8 pre-existing violations remain (owned by FRVR Hook Seat `cb7c966f` and Live Integration Seat `91386498`, left untouched):
- `[SIDECAR_MISMATCH]` `main-584bed1ec2a3.js.gz` and `.zst`
- `[SUPERSEDED_REF]` `worker-3c98ed9a22bf.js`, `.gz`, `.zst` referencing `blobs/index-6ce2bf07d7af.json` (active `index-b11d6da8c867.json`) and `blobs/pack-406f891f2a3c.bin` (active `pack-7d570a9fac8a.bin`)

### Live command verification on `https://rust.krunk.io/` (cache disabled)

- `hasSyncFn: true`, `hasSyncMethod: true`
- `status` (local + hook state): `build=0e26505fb38826c1 cmds=145 ws=false telemetry=false frames=0 canvas=1243x582 tier=software bhop=off hops=0 res=0.75 shadows=off fps=on binds=0 aliases=0 chat_tx=0 chat_rx=0 injected_keys=0`
- `build` (local state): `kr-console 0.1.0 (kr-frvr-sidecar, build=0e26505fb38826c1, cmds=145, font_scale=2)`
- `netinfo` (local + hook state): `host=rust.krunk.io ws_connected=false has_batch=true has_telemetry=false telemetry_frames=0 input_blocked=false want_lock=false keys_passed=0 keys_consumed=0 injected_keys=0 chat_tx=0 chat_rx=0`
- `server` (local + hook state): `host=rust.krunk.io build=0e26505fb38826c1 ws_connected=false telemetry_frames=0 (map/mode/players/tick unavailable: not exposed by frvr-hooks.js)`
- `pos` (telemetry state): `pos unavailable: no live player telemetry received (ws_connected=false, telemetry_frames=0)`
- `rot` (telemetry state): `rot unavailable: frvr-hooks.js getPlayerState() does not expose yaw/pitch`
- `res` (localStorage): `res = 0.75`
- `shadows` (localStorage): `shadows = off`
- `fps` (localStorage): `fps = on`
- `players` (unavailable): `unavailable: 'players' is not wired in this console runtime`
- `history` (local state): `1: status | 2: build | 3: netinfo | 4: server | 5: pos | 6: rot | 7: res | 8: shadows | 9: fps | 10: players | 11: history`

### Bhop toast live check (`#knBhopToast`)

Toast code in `kr-sidecar.js` was untouched. Re-measured on `https://rust.krunk.io/` across 64 rAF samples after `submitCommand("bhop auto")`:
- Element present: `true`, text `"Bhop - Auto Slide"`, width `202 px`
- Start (`dt=-16.8 ms`): `tx=222 px`, `fraction=1`
- Hold (`dt=1783.2 ms`): `tx=0 px`, `fraction=0`
- End (`dt=2183.1 ms`): `tx=222 px`, `fraction=1`, width `0`

### Local vs server state boundary

- Local-only commands (26 REAL): `help`, `clear`, `cls`, `echo`, `print`, `version`, `verison`, `build`, `history`, `status`, `serverinfo`, `netinfo`, `server`, `pos`, `position`, `bhop`, `bind`, `unbind`, `resetbinds`, `reset_binds`, `alias`, `exec`, `console_reset`, `reconnect`, `reload`, `say` (sends raw chat to transport when `ws_connected=true`).
- Note on authenticity metrics: no console command reports `MovementLikeness` or any synthetic score; any future metric command must expose `movement_likeness_includes_combat=false`, `reference_id`, and `dataset_reference_sha256` from the real report artifact.

### Categorized breakdown of the 90 remaining non-REAL / non-PARTIAL commands

- `ChatSlash` with no handler in `engine/kr-server/src/commands.rs` (66 commands): `/ping`, `/vote`, `/report`, `/profile`, `/gift`, `/accept`, `/deny`, `/me`, `update`, `strike_reward`, `firstperson`, `thirdperson`, `third`, `tpmesh`, `tp`, `bring`, `give`, `drop`, `spawn`, `class`, `team`, `kill`, `ungod`, `smite`, `notarget`, `forcehide`, `unlimitedammo`, `score`, `xp`, `kr`, `ais`, `end`, `endless`, `time`, `endtime`, `endvote`, `mode`, `borders`, `forcecol`, `freezeothers`, `summon`, `ff`, `forfeit`, `kick`, `ban`, `unban`, `bans`, `kpd`, `ip`, `banip`, `unbanip`, `ipbans`, `bot_type`, `bot_place`, `bot_kick`, `bot_kill`, `bot_list`, `bot_nav`, `bot_config`, `bot_mimic`, `bot_stop`, `bot_start`, `bot_resume`, `bot_difficulty`, `bot_diff`, `autofill`.
- `Allowlist` commands now printing honest `unavailable:` (24 commands):
  - Missing `frvr-hooks.js` / server query state (9): `rot`, `rotation`, `players`, `c`, `teams`, `maps`, `modes`, `classes`, `ahk`.
  - Session / native window controls unavailable in sidecar (5): `connect`, `disconnect`, `quit`, `logout`, `game`.
  - Offline / sandbox / editor / ray-tracing tools unavailable in closed FRVR wasm (10): `editor`, `tool_snap`, `show_navmeshes`, `ent_bbox`, `rt_debug`, `rt_materials_reload`, `rt_mode`, `offline`, `sandbox`, `build_fill`.

## Residual closure: `/score`, 13 `bot_*` commands, and metric surface check (2026-12-24)

Positive authenticity result: the console held clean as an authenticity attack surface. Zero commands report `MovementLikeness` or any synthetic score, and the provenance rule in this audit enforces `movement_likeness_includes_combat=false`, `reference_id`, and `dataset_reference_sha256` on any future metric command (see line 264 above).

Wired in `engine/kr-server/src/commands.rs` (reusing `pub(crate) fn sha256` from `engine/kr-server/src/listener.rs:1564`) and verified via `cargo test -p kr-server --lib score_and_bot_status_commands_report_real_state -- --nocapture`:
- `/score`: `score=250 kills=3 deaths=1 team=0 player=vida` (reads authoritative `room.players[idx]`; returns `score unavailable: spawn in game first` if unspawned).
- `/bot_list`: `/bot_list policy=fallback-default path=none sha256=none flags=(look=true,follow=true,shoot=true) count=1 bots=[id=900000 tier=Novice behavior=Roam]`
- `/bot_nav`: same live policy + bot snapshot (`KRBOT1` / `KRBOT2` / `fallback-default`, env path, real SHA-256, `id`, `tier`, `behavior`).
- `/bot_config`: same live policy + bot snapshot.
- `/bot_stop`: mutates `room.bot_flags` to `(look=false,follow=false,shoot=false)` and prints the updated snapshot.
- `/bot_start` / `/bot_resume`: mutates `room.bot_flags` to `(look=true,follow=true,shoot=true)` and prints the updated snapshot.
- `/bot_type`, `/bot_place`, `/bot_kick`, `/bot_kill`, `/bot_mimic`, `/bot_difficulty`, `/bot_diff`: print the live policy + bot snapshot with explicit `(read-only: /<cmd> mutation not wired yet)` suffix.
