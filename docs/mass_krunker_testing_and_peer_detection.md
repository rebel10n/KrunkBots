# Mass krunker.io lobby testing and peer-bot detection

Date: 2026-12-24
Repo: `/home/dev/src/krunkbots` (`origin`: `git@github.com:rebel10n/KrunkBots.git`, `PUBLIC`)
Target host: `edge` (`172.16.5.10`, 10 cores, 14 GiB RAM, 47 live `kn-gameserver@1..47.service` units untouched)

## Summary

Launched 8 concurrent isolated loopback `server_bin` lobbies (`127.0.0.1:21301..21308`, `bot_diversity 1`, `bot_quota 8`, `bot_difficulty normal`, `online_mode 0`) for 45 seconds to test mass bot behavior under `krunker.io` conditions and validate authoritative fellow-bot detection:

- **Host footprint (`edge`):** 8 full lobbies added only `135.7 MB` RAM delta (`MemAvailable` `9,764.5 MB` -> `9,628.8 MB` peak -> `9,666.6 MB` after). Load average stayed flat (`49.89 -> 45.59 -> 47.74`). Live `kn-gameserver@1..47.service`: `live_bad_units=0`.
- **Combat & fairness across the 6 active standard lobbies:** `64` kills, `1,110` shots (`first != 0`), `1,322` rays, `7,666.0` damage, **`0` wallbangs**, **`0` team kills**, `diversity on` confirmed in every booted lobby log.
- **Fellow-bot detection (`python/peer_bot_registry.py` + `python/capture_labels.py`):**
  - Updated `SIM_PLAYER_ID_BASE` from `900_000` to `10_000` matching `rebel10n/KrunkRust` `aeda227`.
  - Private `0600` server-side registry (`/var/tmp/krunk-data/mass_krunker_test/peer_bot_registry.json`, never broadcast to clients) tracked `53` entries (`45` server NextBots + `8` fleet observers).
  - `docs/defect_poc/poc_peer_bot_detection.py`: **`PASS` (`EXIT=0`, 100% precision/recall, fail-closed on spoofed `is_human=True`, `0600` perms)**.
  - `python/capture_labels.py --self-test`: **`5/5 PASS`**.
  - `python/test_dataset_pipeline.py`: **`3/3 OK`** (`0.068s`).
- **Two real defects surfaced by the mass test:**
  1. **`mass-5-candyheist-dom` (Halloween map `candy_heist`, `dom`):** `5` bots spawned, `4/5` became stuck, `0` shots, `0` kills, `0` damage in 45 s.
  2. **`mass-4-subzero-tdm` (`subzero_new`, `tdm`):** `ConnectionRefusedError` on port `21304` (`diversity_on=false`, server exited before binding).

## Per-lobby results (45 s concurrent on `edge`)

| Lobby | Map | Mode | Diversity | Bots | Kills | Shots | Rays | Hit/Shot | Hit/Ray | Damage | WB | TK | Stuck |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mass-1-burg-kc` | `burg_new` | `kc` | `True` | 7 | 12 | 140 | 208 | `40.0%` | `26.92%` | `1425.0` | 0 | 0 | 0 |
| `mass-2-littletown-ffa` | `littletown` | `ffa` | `True` | 6 | 9 | 153 | 209 | `24.18%` | `17.7%` | `983.0` | 0 | 0 | 1 |
| `mass-3-sandstorm-point` | `sandstorm_v3` | `point` | `True` | 7 | 9 | 182 | 266 | `40.11%` | `27.44%` | `1182.0` | 0 | 0 | 2 |
| `mass-4-subzero-tdm` | `subzero_new` | `tdm` | `False` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | `ConnectionRefusedError` |
| `mass-5-candyheist-dom` | `candy_heist` | `dom` | `True` | 5 | 0 | 0 | 0 | n/a | n/a | `0` | 0 | 0 | **4** |
| `mass-6-freight-ctf` | `freight` | `ctf` | `True` | 7 | 14 | 202 | 202 | `38.61%` | `38.61%` | `1678.0` | 0 | 0 | 2 |
| `mass-7-kanji-kc` | `kanji` | `kc` | `True` | 7 | 9 | 177 | 181 | `31.64%` | `30.94%` | `1057.0` | 0 | 0 | 1 |
| `mass-8-industry-ffa` | `industry` | `ffa` | `True` | 6 | 11 | 256 | 256 | `24.22%` | `24.22%` | `1341.0` | 0 | 0 | 0 |

## Human attestation contract (`server/bridge/v10_bridge.c:1557-1563`)

`v10_bridge.c` fails closed on HTTP `Origin` headers:
- `int human_attestation_verified = 0;`
- `int is_human = (attested && human_attestation_verified) ? 1 : 0;`
- `origin_verified` is always `false` (`origin_header_matched` is logged separately as `unverified_origin_header_only`).
- `peer_bot_registry.py` enforces a second fail-closed server-side boundary: any actor listed in `bot_server` or `bot_fleet` (or with `player_uid >= SIM_PLAYER_ID_BASE`) raises `LabelMismatchError` if it ever claims `is_human=True`.

## Cleanup and third-party gate note

- Remote `/var/tmp/krunk-mass-test` removed after the run; `live_bad_units=0`.
- Official `https://matchmaker.krunker.io/seek-game` returned Cloudflare `HTTP/2 400 {"error":"CaptchaRequired"}` (`cf-ray: a6f269da2eb92913-IAD`); mass testing stayed strictly on our own `edge` (`172.16.5.10`) infrastructure.
