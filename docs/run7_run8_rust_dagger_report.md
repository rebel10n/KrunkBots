# Rust real-map DAgger combat and bhop report (run7 and run8)

Date: 2026-12-24
Repo: `/home/dev/src/krunkbots` (`origin`: `git@github.com:rebel10n/KrunkBots.git`, `PUBLIC`)
Companion commits:
- `rebel10n/KrunkRust` `aeda227` (`LEAK-04`, `LEAK-05`, `LEAK-07`; `kr-server --lib` `67/67`, `kr-hud --lib` `21/21`)
- `rebel10n/KrunkNative` `598fcf3` (generic Halloween/event/custom pickup fallback in `shared/src/bot_objective.c` + per-shot/per-ray `shared/tests/bot_test.c`; `6/6` C11 bot tests `Test OK`)

## Summary

Adding an in-engine Rust rollout collector (`harness/src/bin/collect_real_map_rollouts.rs`) over real `kr-server::sim` + `kr-server::simbots` physics with A* navigation, slidehop/bhop cadence, and 15% mid-round random-situation perturbation (teleport, HP shift, forced replan) turned bhop locomotion from `0.0%` to `91.3%-94.7%` landing accuracy and pushed top speed past both CS2 proxies:

- `run7_rust_dagger` (`ebb0dfa92c32455f`, `182,594` real Rust frames, 4 DAgger rounds `beta=1.00,0.65,0.35,0.15`, `26.2s`):
  - `LandAcc`: `0.0%` (`run6`) -> **`91.3%`** (`96.7%` train / `96.9%` held-out, `PASS`).
  - `TopSpd`: `33.5 u/s` (`run6`) -> **`63.9 u/s`** (vs `47.5 u/s` `cs2_proxy_hard`, `50.0 u/s` `cs2_proxy_expert`).
  - `JumpErr`: **`48.9 ms`** (vs `407.3 ms` `cs2_proxy_hard`, `508.7 ms` `cs2_proxy_expert`).
  - Anti-overfit: **`PASS`** (WR train `22.2%` vs held-out `13.9%`, delta `-8.3 pp`; improved from `run6` `-18.1 pp` `OVERFIT_ALERT`).
  - Combat (`n=72` vs `cs2_proxy_hard` / `cs2_proxy_expert`): `1-24-47` (`18.1%` WR), `1-16-19` (`25.0%` WR, `7 vs 37` kills) vs `hard`, `0-8-28` (`11.1%` WR, `1 vs 52` kills) vs `expert`.
- `run8_combat_balanced` (`717bb799ba550321`, `183,716` real Rust frames, 10x visible-enemy oversampling + `20,000` synthetic uniform-`yaw_err` aim samples, `34.4s`):
  - Parity: `PASS` (`rust_param_count=15438`, `feature_max_err=2.980e-08`, `scalar_f32_max_err=0.000e+00`, `torch_blas_max_err=6.104e-05`).
  - `LandAcc`: **`94.7%`**, `TopSpd`: **`65.9 u/s`**, `JumpErr`: **`69.0 ms`**.
  - Combat regressed (`1-12-59`, `9.7%` WR; `1-8-27`, `13.9%` WR, `2 vs 44` kills vs `hard`; `0-4-32`, `5.6%` WR, `0 vs 53` kills vs `expert`; `OVERFIT_ALERT` `-11.1 pp`) because the `20,000` synthetic uniform-angle samples pushed training loss from `0.12545` up to `0.23876` and diluted the closed-loop DAgger distribution.
- Live deploy verdict: neither `run7` nor `run8` beats `cs2_proxy_hard` in paired combat tests yet. `bot_policy_enabled=0` remains OFF on the 47 live C11 `kn-gameserver@1..47.service` units on `edge` (`172.16.5.10`), while `bot_diversity 1` is now live on all 47/47 units (`BAD_UNITS=0`, `NRestarts=0`, backup `/var/backups/krunknative-cfg-20261224.tar.gz`).

## Like-for-like comparison (`krunkbots-harness`, `n=72`, 6 official maps, seeds `101,202,303`, `900` ticks)

| Checkpoint | Combined W-D-L | WR | vs `cs2_proxy_hard` | vs `cs2_proxy_expert` | TopSpd u/s | LandAcc | JumpErr ms | ImpRate | Anti-overfit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `run5_ac02_combat` | `0-15-57` | `10.4%` | `0-10-26` (`13.9%`) | `0-5-31` (`6.9%`) | `36.9` | `6.0%` | n/a | n/a | n/a |
| `run6_real_map_dagger` | `3-23-46` | `20.1%` | `3-16-17` (`30.6%`) | `0-7-29` (`9.7%`) | `33.5` | `0.0%` | n/a | n/a | `OVERFIT_ALERT` (`-18.1 pp`) |
| `run7_rust_dagger` | `1-24-47` | `18.1%` | `1-16-19` (`25.0%`) | `0-8-28` (`11.1%`) | **`63.9`** | **`91.3%`** | **`48.9`** | **`95.7%`** | **`PASS` (`-8.3 pp`)** |
| `run8_combat_balanced` | `1-12-59` | `9.7%` | `1-8-27` (`13.9%`) | `0-4-32` (`5.6%`) | `65.9` | `94.7%` | `69.0` | `92.6%` | `OVERFIT_ALERT` (`-11.1 pp`) |

## Artifacts

- `run7_rust_dagger`:
  - `/var/tmp/krunk-data/aim_training/run7_rust_dagger/policy_weights.krbot` (sha256 prefix `ebb0dfa92c32455f`)
  - `/var/tmp/krunk-data/aim_training/run7_rust_dagger/policy_weights.json` (sha256 prefix `bafdfba168608559`)
  - `/var/tmp/krunk-data/aim_training/run7_rust_dagger/eval_n72.{json,md}`
- `run8_combat_balanced`:
  - `/var/tmp/krunk-data/aim_training/run8_combat_balanced/policy_weights.krbot` (sha256 prefix `717bb799ba550321`)
  - `/var/tmp/krunk-data/aim_training/run8_combat_balanced/policy_weights.json` (sha256 prefix `bcda62a3268b02df`)
  - `/var/tmp/krunk-data/aim_training/run8_combat_balanced/eval_n72.{json,md}`

## Other verified results (2026-12-24)

- **AC-02 reaction latency (`docs/defect_poc/poc_ac02_reaction_latency.py`):** `PASS` (`wrapped_react_med=233.3333ms`, `rt_std=28.47ms`, `draws=48`).
- **Bot client leak PoC (`docs/defect_poc/poc_bot_client_leak.py`):** `8/8 passed; EXIT=0`.
- **C11 `bot_test.c` per-shot vs per-ray instrumentation (`598fcf3`):** `90 s: 42 kills (42 by bots), shots 394, rays 394 (1.00/shot), hits 146 (37.1%/ray, 37.1%/shot), bot 0 walked 5438` (`Test OK`).
- **Project Sleeper Agent & live shards:**
  - Loopback msgpack collector verified (`sleeper_1798098438267.jsonl.gz`, `2,030` rows, verified `.npz`).
  - Live `wss://rust.krunk.io/ws` speaks the v10 binary protocol (`030000000000040000`), not msgpack; `v10_bridge` captures live `rust.krunk.io` shards natively (`117` files, `72M`, `64,216` rows synced to `/var/tmp/krunk-data/edge_shards_live/`: `27,080` pre-`86d989e9` `Origin`-only `is_human=True` rows and `18,433` post-`86d989e9` `is_human=False` rows).
  - Official `https://matchmaker.krunker.io/seek-game` returned Cloudflare `HTTP/2 400 {"error":"CaptchaRequired"}` (`cf-ray: a6f269da2eb92913-IAD`); gate not bypassed.
