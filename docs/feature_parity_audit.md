# Feature parity audit: KrunkRust wasm vs closed FRVR wasm

Date: 2026-12-24
Scope: Option B evaluation for `https://rust.krunk.io/` (swapping closed upstream FRVR wasm for our own `kr-app` wasm build).

## Artifacts compared

| Artifact | Path | Size (bytes) | SHA-256 (prefix) | Exports | Deferred module |
| --- | --- | --- | --- | --- | --- |
| Closed upstream FRVR wasm | `/home/dev/src/krunker-frontend/dist/pkg-gl/kr_app_bg-7257fffe446c.wasm` | 22,238,225 | `7257fffe446c309a` | 4,679 | `kr_app_bg.deferred-e82157ba4886.wasm` (4,498,752 B) |
| Our KrunkRust wasm | `/home/dev/.cache/krunkrust-site/pkg/kr_app_bg.wasm` | 2,472,594 | `22828cca63e92e2d` | 44 (22 app exports + glue) | None |

Reference sources read:
- `/home/dev/src/KrunkRust/engine/kr-app/src/wasm_exports.rs` (2,362 lines, 85,110 B)
- `/home/dev/src/KrunkRust/engine/kr-app/Cargo.toml`
- `/home/dev/src/krunker-frontend/dist/worker-3c98ed9a22bf.js` (20,027 B)
- `/home/dev/src/krunker-frontend/dist/data/*.json` (`weapons.json`, `classes.json`, `modes.json`, `maps.json`, `commands.json`, `settings.json`, `streaks.json`)
- `/home/dev/jails/kru/src/Krunker_v10.0.3/deob/game.deob.js` (9,459,615 B)

## Direct answer: would a swap break https://rust.krunk.io/?

Yes. Swapping `/home/dev/.cache/krunkrust-site/pkg/kr_app_bg.wasm` into `https://rust.krunk.io/` would immediately break the live game.

It would preserve only a standalone asset-free 3D box-arena demo (`burg`, `sandstorm`, `littletown`) with a minimal `wgpu` HUD (`MAP`, `BHOP`, `FPS`, `SPD`, `SEQ`, crosshair), the `kr-console` overlay (145 commands registered via `CommandRegistry`, `147` `name:` entries in `engine/kr-console/src/commands.rs`), and the `ModManager` / `AutoBhopState` hooks.

It would break every core Krunker feature on the live site: real multiplayer matchmaking and gameplay rooms, all 16 classes except 2 stubs, all 31 weapons except 3 stubs, all 38 modes, all 51 official and custom map loaders, the full `.kst` / `ui/body.html` menu and HUD engine, all 293 settings, killstreaks, shop/social/challenges/ranked UI, and Web Audio sound playback.

## Feature matrix

### 1. Weapons and classes

- Closed FRVR wasm (backed by `dist/data/weapons.json` and `dist/data/classes.json`):
  - `31` weapons in `weapons.json` (`list: 31`, `onlyWeapons: 23`, `onlyGoodWeapons: 22`, `mysteryBoxRarities: 5`).
  - `17/18` core weapon names verified directly inside the closed wasm binary strings (`Assault Rifle`, `Sniper Rifle`, `Submachine Gun`, `Shotgun`, `Revolver`, `Semi Auto`, `Rocket Launcher`, `Akimbo Uzi`, `Famas`, `Crossbow`, `Blaster`, `Charge Rifle`, `Desert Eagle`, `Sawed Off`, `Auto Pistol`, `Alien Blaster`, `Combat Knife`).
  - `16` classes in `classes.json`.
- Our KrunkRust wasm (`wasm_default_game_data()` at `engine/kr-app/src/wasm_exports.rs:591-728`):
  - `3` hardcoded `WeaponDef` entries: `Assault Rifle` (id 2), `Sniper Rifle` (id 1), `Pistol` (id 9).
  - `2` hardcoded `ClassDef` entries: `Triggerman` (id 0), `Hunter` (id 1).
  - Missing `28` weapons and `14` classes, plus skins, attachments, weapon models, and projectile/melee physics definitions in the wasm bundle.

### 2. Game modes and maps

- Closed FRVR wasm (`dist/data/modes.json`, `dist/data/maps.json`):
  - `38` modes in `modes.json` (`names: 38`, `list: 38`). `13/13` probed mode strings confirmed directly inside the closed wasm (`Free for All`, `Team Deathmatch`, `Hardpoint`, `Capture the Flag`, `Parkour`, `Infected`, `Gun Game`, `Prop Hunt`, `Kill Confirmed`, `Defuse`, `Kranked FFA`, `Sharp Shooter`, `Boss Hunt`). `game.deob.js` contains `33` matched mode names.
  - `51` maps in `maps.json`, loaded dynamically via `window.KR_CONFIG.gapi` (`/mapdata/<id>`) with full geometry, textures, lighting, sky dome, fog, and custom map support.
- Our KrunkRust wasm (`wasm_arena_map()` at `engine/kr-app/src/wasm_exports.rs:732-835`):
  - `0` mode definitions (`modes: Vec::new()` at line 708).
  - `0` dynamic map definitions (`maps: Vec::new()` at line 707).
  - `3` hardcoded procedural box arenas (`burg`, `sandstorm`, `littletown`) consisting of a ground slab, 4 perimeter walls, 6 cover boxes, 2 ramps, and 3 spawn points.

### 3. HUD elements and menus

- Closed FRVR wasm:
  - Full HTML/CSS/KST layout engine decoding `blobs/pack-406f891f2a3c.bin` (`ui/body.html`, `ui/io.kst`, `css/frvr.kst`, `css/ua.kst`, `ui/fonts.bin`).
  - Renders main menu, class preview, Quick Match / Ranked / Host / Find / Custom buttons, Customize, Store, Challenges, Social, Settings (`293` entries in `dist/data/settings.json`), Server Browser, Match Info Bar (`matchInfoHolder`), footer, chat, end-of-round screen, scoreboard, killfeed, timer, health, ammo, weapon slots, and crosshair.
- Our KrunkRust wasm (`build_wasm_hud_ui()` at `engine/kr-app/src/wasm_exports.rs:873-920`):
  - 4-rect centered crosshair.
  - Top-left box showing `MAP: <name>  BHOP: <mode>` and optional `FPS`, `SPD`, `SEQ`.
  - Optional `DevConsole` overlay drawn as bitmap quads (`console_overlay_json`, `console_bitmap_quad_count`).
  - No main menu, class selector, server browser, store, challenges, social, settings UI, scoreboard, killfeed, health/ammo widgets, or chat UI.

### 4. Netcode and live game protocol

- Closed FRVR wasm:
  - Full live multiplayer client using `WebSocket`, `fetch`, and `sendBeacon` (all 3 present in binary).
  - Connects to `game.rust.krunk.io` / matchmaking / `gapi` endpoints, handles real-time room state, player replication, projectiles, hits, spawns, deaths, leaderboards, and chat.
  - Speaks the full worker message protocol driven by `dist/worker-3c98ed9a22bf.js`.
- Our KrunkRust wasm:
  - Local `SimEngine` stepping with `ClientPredictionIntent` and `sync_network` prediction counters exposed in `sim_state_json`.
  - No live FRVR worker message parity for matchmaking, auth, map loading, room join, or full replicated game state inside the `worker-3c98ed9a22bf.js` host.

### 5. Console commands, mod hooks, and sidecar

- Closed FRVR wasm:
  - `72` game chat/server commands in `dist/data/commands.json`.
  - No built-in `kr-console` overlay or `AutoBhopState` mod manager; those are injected on `rust.krunk.io` by `dist/kr-sidecar.js` + `dist/frvr-hooks.js`.
- Our KrunkRust wasm:
  - Full native `kr-console` `DevConsole` (`145` registered commands, `console_toggle`, `console_submit`, `console_complete`, `console_logs_json`, `console_overlay_json`, `console_bitmap_quad_count`, `console_drain_intents_json`).
  - Full `ModManager` / `AutoBhopState` (`mod_set_bhop`, `mod_get_bhop`, `mod_bhop_tick`, `mod_key_press`).
  - `installKrRustHooks()` (`kr-patch`) wired natively via `wasm_bindgen`.
  - Unified `wasm_key_event(code, key, down)` routing (`ModManager` -> `DevConsole` -> `SimEngine`).

### 6. Audio

- Closed FRVR wasm:
  - References `AudioContext` and integrates with `dist/audio-744dc3e4841a.js` for weapon fire, footsteps, hitmarkers, UI, and ambient sounds.
- Our KrunkRust wasm:
  - `kr-audio` is in `Cargo.toml`, but `wasm_exports.rs` has no Web Audio asset loading or sound event playback wired for the 31 weapon sounds or map ambience.

### 7. 3D renderer sky and sRGB behavior

- Closed FRVR wasm:
  - Uses `wgpu` WebGL2 backend with `fs_blit_tone` containing `override SRGB_OUT: bool = false;` at byte offset `21451750`. At runtime the closed wasm enables `SRGB_OUT` into a non-sRGB `Rgba8Unorm` canvas target, calling `srgb_to_linear` and darkening/desaturating the entire 3D pass while leaving the 2D UI pass at full sRGB.
- Our KrunkRust wasm (`engine/kr-render/src/wgpu_renderer.rs`):
  - Renders sunlit blue sky (`sky_top: [0.22, 0.48, 0.84]`, `sky_horizon: [0.72, 0.82, 0.92]` for `burg`) and lit 3D geometry on native and WebGL2 without the `SRGB_OUT` double-linearization bug.

## Features only in closed FRVR wasm

1. Full 31-weapon arsenal, 16 classes, 38 game modes, 51 map definitions, and 7 killstreaks.
2. Live map asset/geometry/texture/skin loading from `gapi` and `assets`.
3. Full `.kst` / `ui/body.html` menu, HUD, server browser, store, challenges, social, ranked, customize, and settings UI (293 settings).
4. Live multiplayer WebSocket protocol and full `worker-3c98ed9a22bf.js` message handling.
5. Weapon/game audio via `AudioContext` and `dist/audio-744dc3e4841a.js`.
6. Complete server command and chat flow (72 commands in `commands.json`).

## Features only in our KrunkRust wasm

1. Built-in `kr-console` overlay (`145` commands, bitmap quad font renderer, tab completion, intent drain).
2. Built-in `ModManager` / `AutoBhopState` (`off|jump|slide|auto`).
3. Built-in `installKrRustHooks` (`kr-patch`) export.
4. Correct linear/sRGB sky and lighting output on WebGL2 (`burg`, `sandstorm`, `littletown` box arenas) with 0 console errors.
5. 9x smaller binary (`2,472,594` B vs `22,238,225` B + `4,498,752` B deferred).

## Decision

Option B (swap in `kr_app_bg.wasm` from KrunkRust) is rejected for `https://rust.krunk.io/` because it breaks live gameplay, menus, weapons, modes, maps, netcode, and audio. Proceed to Step 2 (Option D: fix the `SRGB_OUT` / `srgb_to_linear` path in the closed FRVR wasm or its WebGL2 surface format).
