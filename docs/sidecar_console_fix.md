# KrunkNative sidecar console Backquote regression investigation (2026-12-24)

## Summary

The reported failure at `/home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs:223` (`Backquote did not open sidecar console`) did **not** reproduce in 7 of 7 controlled runs on 2026-12-24 against both local builds and live `https://rust.krunk.io/`. All three live frontend assets on `edge:/var/www/krunker-frontend` match their expected sizes, SHA256 hashes, ETags, and `Cache-Control` headers. No code change or redeploy was performed because no regression in `kr-sidecar.js`, `frvr-hooks.js`, or `kr_frvr_sidecar_bg.wasm` was reproduced, and all pinned hashes remain intact.

One minor real code gap was identified during inspection (not the cause of a single CDP `sendKey` failure): `onGameKeyDown` in `/home/dev/src/krunker-frontend/dist/kr-sidecar.js` does not ignore `ev.repeat` on `Backquote` or `F10`, so physically holding the key down will toggle the console repeatedly.

## Recorded baseline failure

From `/home/dev/src/krunkbots/docs/c11_native_deploy.md:140-141` (2026-12-24, C11 Native Deploy Seat):

```
node /home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs
SIDECAR TEST FAILED: Error: Backquote did not open sidecar console at file:///home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs:223:31
```

Line 221-223 of `/home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs`:

```js
  // 2. Toggle console open with Backquote; verify Backquote did not leak.
  await sendKey(cdp, "Backquote", "`", 192, "`");
  const openAfterToggle = await cdp.evalJson("window.__krSidecar.isConsoleOpen()");
  if (!openAfterToggle) throw new Error("Backquote did not open sidecar console");
```

Note on default URL: when invoked with no URL argument, `test_sidecar_bridge.mjs:14` defaults to `http://127.0.0.1:8796/`. When no server listens on `127.0.0.1:8796`, it fails earlier at line 182 (`window.__krSidecar did not become ready within 15s`). Similarly, `https://beta.krunk.io/` does not resolve from devbox (curl exit 6) and fails at line 182. The C11 deploy report's failure at line 223 therefore happened against a live page where `window.__krSidecar.ready` was `true` and the preceding `KeyW` passthrough check (line 214) had already passed.

## Root cause analysis of the Backquote path

Traced files and lines:

- `/home/dev/src/krunker-frontend/dist/kr-sidecar.js:907-913`: sets `this.wasm = mod; this.ready = true;` and synchronously registers capture-phase `keydown`, `keyup`, and `keypress` listeners on `window` in the same microtask.
- `/home/dev/src/krunker-frontend/dist/kr-sidecar.js:253-325` (`onGameKeyDown`):
  - Deduplicates event objects via `this.handledEvents` (`WeakSet`) so capture-phase and `frvr-hooks.js` bubble-phase calls cannot double-toggle the same `KeyboardEvent`.
  - Editable-target guard at line 266 explicitly exempts `Backquote` and `F10`: `if (!wasOpen && isEditableTarget(ev.target) && ev.code !== "Backquote" && ev.code !== "F10") return false;`.
  - Calls `this.wasm.console_key_down(ev.code || "", ev.key || "", !!ev.ctrlKey, !!ev.shiftKey, !!ev.altKey, !!ev.metaKey)`.
  - Calls `this.onConsoleOpenChanged(!!report.open)` when `report.open !== wasOpen`, then `ev.preventDefault()`, `ev.stopImmediatePropagation()`, and `ev.stopPropagation()` when `report.consumed` is `true`.
- `/home/dev/src/krunker-frontend/dist/frvr-hooks.js:6` and `97-118` (`_handleKey`):
  - `TOGGLE_CODES = new Set(['Backquote', 'F10'])`.
  - Runs only in bubble phase from `main-*.js` (`window.addEventListener('keydown', d => onKey(d, true))`).
  - No other file in `/home/dev/src/krunker-frontend/dist/*.js` registers a capture-phase `keydown` listener that could swallow `Backquote` before `kr-sidecar.js`.
- `/home/dev/src/KrunkRust/engine/kr-frvr-sidecar/src/lib.rs:293-302` (`SidecarState::handle_key_down`):
  - Unconditionally toggles `self.console.open` when `code == "Backquote" || code == "F10"` and returns `KeyReport { consumed: true, open, .. }`.
- Observed minor defect (not a fix deployed here): `/home/dev/src/krunker-frontend/dist/kr-sidecar.js:253` does not check `ev.repeat` for `Backquote`/`F10`, so holding the key down repeats toggles.

File parity between local `/home/dev/src/krunker-frontend/dist/` and live `edge:/var/www/krunker-frontend/`:

- `kr-sidecar.js`: identical (`3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71`, 29,772 B)
- `sidecar/kr_frvr_sidecar.js`: identical (`956f9eed04b54b58491692fe1f4c41002480da485a9409b9ff9172ae403d7e8f`, 17,574 B)
- `sidecar/kr_frvr_sidecar_bg.wasm`: identical (`6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035`, 276,157 B)
- `frvr-hooks.js`: identical (`26dd920c2b155d297050f400df55adf474f01acf5e0a417c3f3aebca260aff2d`, 9,786 B)
- `index.html`: differs between local `dist/index.html` (`c2675e56...`) and live `edge:/var/www/krunker-frontend/index.html` (`a1214ae7...`); live adds `__KRUNK_PERF_RESET__`, Linux WebGL2 default, `__KRUNK_LOADER_WATCHDOG_V1__`, and `main-0f61622aee39.js` instead of `main-b377f0b5c2de.js`. Both load `./kr-sidecar.js` as a module script at the end of `<body>`, and both passed `test_sidecar_bridge.mjs`.

## Local and live verification runs (2026-12-24)

### 1. Negative baseline checks (no server / unresolvable host)

- `node /home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs` (default `http://127.0.0.1:8796/`):
  `SIDECAR TEST FAILED: Error: window.__krSidecar did not become ready within 15s at file:///home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs:182:21`
- `node /home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs https://beta.krunk.io/`:
  `SIDECAR TEST FAILED: Error: window.__krSidecar did not become ready within 15s at file:///home/dev/src/krunker-frontend/tools/test_sidecar_bridge.mjs:182:21`

### 2. Local `dist/` (`http://127.0.0.1:18796/`, COOP/COEP headers)

```json
{
  "url": "http://127.0.0.1:18796/",
  "screenshot": "/dev/shm/kr-sidecar-proof.png",
  "commandCount": 145,
  "bitmapQuadCount": 2064,
  "nonZeroAlphaPixels": 319203,
  "leakedWhileOpen": 0,
  "resSetting": "0.8",
  "shadowsSetting": "false",
  "serverCommands": [
    {
      "wire": "/ping",
      "sent": true,
      "at": 1798098773909
    }
  ],
  "bhopMode": "auto",
  "hopCount": 2,
  "injectedJumpCount": 2,
  "hookStats": {
    "keysConsumed": 0,
    "keysPassed": 5,
    "injectedKeys": 6,
    "canvasMounts": 1,
    "canvasResizes": 2,
    "telemetryFrames": 0,
    "chatSent": 1,
    "chatReceived": 0,
    "inputBlocked": false,
    "wantLock": false,
    "wsConnected": false,
    "hasBatch": true,
    "hasCanvas": true,
    "hasTelemetry": false
  },
  "synthSpaceEvents": 0,
  "hooksConnected": true,
  "pass": true
}
```

### 3. Local mirror of live `index.html` + `main-0f61622aee39.js` (`http://127.0.0.1:18797/`)

Passed with `commandCount: 145`, `bitmapQuadCount: 2064`, `nonZeroAlphaPixels: 319203`, `leakedWhileOpen: 0`, `/ping` `sent: true`, `bhopMode: "auto"`, `hopCount: 2`, `injectedJumpCount: 2`, `injectedKeys: 6`, `hooksConnected: true`, `pass: true`.

### 4. Live `https://rust.krunk.io/` (5/5 consecutive runs)

Every run exited 0 with identical core metrics (timestamps and `keysPassed` varied by 3 vs 5 on run 3 depending on when `main-0f61622aee39.js` called `installInput()`):

- `commandCount`: `145` (5/5)
- `bitmapQuadCount`: `2064` (5/5)
- `nonZeroAlphaPixels`: `319203` (5/5)
- `leakedWhileOpen`: `0` (5/5)
- `resSetting`: `"0.8"`, `shadowsSetting`: `"false"` (5/5)
- `serverCommands`: `[{"wire":"/ping","sent":true,...}]` (5/5)
- `bhopMode`: `"auto"`, `hopCount`: `1`, `injectedJumpCount`: `1`, `injectedKeys`: `3` (5/5; 950 ms hold under remote/SwiftShader frame timing completed 1 fallback 24-tick air cycle vs 2 locally)
- `hooksConnected`: `true`, `pass`: `true` (5/5)

Visual inspection of `/dev/shm/kr-sidecar-proof.png` confirmed:
- 8x8 bitmap console overlay rendered with title `KrunkRust Dev Console [Backquote]`.
- Console lines show `res = 0.80`, `shadows off`, `/ping` (`[server] sent via live transport: /ping`), and `bhop auto` (`Bhop - Auto Slide (auto)`).
- `#knBhopToast` slide-in badge `Bhop - Auto Slide` rendered in the top-right corner.

## Edge asset integrity and cache headers (unchanged)

Verified directly on `edge` (`172.16.5.10:/var/www/krunker-frontend`) and via `curl -sI https://rust.krunk.io/...`:

| Path | Size (B) | SHA256 / ETag | HTTP | Cache-Control |
| --- | ---: | --- | --- | --- |
| `/kr-sidecar.js` | `29772` | `3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71` | `200 OK` | `no-cache, must-revalidate` |
| `/sidecar/kr_frvr_sidecar_bg.wasm` | `276157` | `6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035` | `200 OK` | `no-cache, must-revalidate` |
| `/pkg-gl/kr_app_bg-4f78973e7c22.wasm` | `22238225` | `4f78973e7c22b4e217e1244cf330d7deacc603ba33528a4ffcca732f85f084c0` | `200 OK` | `public, max-age=31536000, immutable` |

## Deploy and rollback

No file was modified or deployed to `edge:/var/www/krunker-frontend` because the failure did not reproduce in 7/7 runs (2 local, 5 live) and all pinned hashes already match. No rollback is needed.

Temporary copies `/var/tmp/krunk-data/live-index.html` and `/var/tmp/krunk-data/live-main-0f61622aee39.js` were deleted after local verification.

## Neighbouring surface checks

- `/ping` dispatch: `serverCommands: [{"wire":"/ping","sent":true}]` and `hookStats.chatSent: 1` confirmed locally and on live `https://rust.krunk.io/`.
- `bhop auto` toggle and jump injection: `bhopMode: "auto"`, `hopCount: 2` / `injectedJumpCount: 2` locally (2/2) and `hopCount: 1` / `injectedJumpCount: 1` on live `https://rust.krunk.io/` (5/5), with `hookStats.injectedKeys: 6` locally and `3` live, and `#knBhopToast` rendered.
- WASM sidecar bitmap overlay: `bitmapQuadCount: 2064` and `nonZeroAlphaPixels: 319203` across all 7 runs.
- Keyboard isolation while open: `leakedWhileOpen: 0` across all 7 runs; `Escape` closed the console cleanly afterward.
- `kr-sidecar.js` `ev.repeat` note: if master wants physical key-hold protection on `Backquote`/`F10`, add an `if (ev.repeat && (ev.code === "Backquote" || ev.code === "F10"))` guard in `onGameKeyDown` and re-pin `kr-sidecar.js` hash.
