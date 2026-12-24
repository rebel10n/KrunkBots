# KrunkNative live end-state verification

Date: 2026-12-24
Target host: `edge` (`172.16.5.10`), SSH ControlPath `/home/dev/.ssh/cm/root@172.16.5.10`
Mode: read-only on `edge` (no writes, no deploys, no restarts, no config edits, `/var/log/krunk-human-trace-v10/` untouched, HMAC key contents not read)

## Critical findings

None. The live 90-second lobby check on `172.16.5.10:21015` (Burg / Kill Confirmed) recorded `wallbangs: 0`, `team_kills: 0`, `hits_to_me: 0`, and `damage_to_me: 0`.

## Summary table

| Claim | Check | Verdict | Key observed result |
| --- | --- | --- | --- |
| 1 | Live release, binary size/sha256, previous release | PASS | `current -> /opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224`, `3996624` bytes, sha256 `e73a878c7b9c0e9d0beadc5aa3861a6737c14555ed62de013fe637b92e5e1dc2`, previous release `trixie-c11-bots-20261224T074800Z` present |
| 2 | 47 `kn-gameserver@1..47.service` units, NRestarts, running exe | PASS | `total=47 bad_state=0 bad_restart=0 bad_exe=0`, 0 failed/activating/reloading `kn-*` units |
| 3 | `kn-v10-bridge.service` and HMAC key metadata | PASS | `ActiveState=active`, `SubState=running`, `NRestarts=0`, `MainPID=1734930`; `/etc/krunknative/human-trace-hmac.key` mode `640`, owner `root:kn`, `65` bytes |
| 4 | Health endpoint `http://127.0.0.1:8085/health` | PASS | HTTP `200`, `{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}` |
| 5 | Live lobby bot configs | PASS | All 47 `/etc/krunknative/server-1.cfg` .. `/etc/krunknative/server-47.cfg` lines 20-22 have `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal` (separate `strike-1.cfg` and `strike-2.cfg` have `bot_quota 10`, lines 17-19) |
| 6 | Shipped binary disassembly (`bs_pcg32_next`, `hypotf`) | PASS | `bs_pcg32_next` at `0x11dce0`, 4 calls inside `<bot_sense_aim>` (`0x1217f0`); 3 `hypotf$plt` (`0xcf630`) calls inside `<bot_sense_aim>` including `0x121cf7` |
| 7 | 90 s live lobby wallhack check on `172.16.5.10:21015` (Burg KC) | PASS | `wallbangs: 0`, `team_kills: 0`, `hits_to_me: 0`, `damage_to_me: 0`; 20 kills, 268 shots, 417 rays, 122 hits (45.5% per shot, 29.3% per ray), 2413.0 damage, 7 headshots |
| 8 | `rust.krunk.io` frontend assets and `Cache-Control` | PASS | All 3 assets match size, sha256/ETag, HTTP `200 OK`, and `Cache-Control` on both `edge` disk and live HTTPS |

## Claim 1: live release

Command (via SSH to `root@172.16.5.10` using `-o BatchMode=yes -o ControlPath=/home/dev/.ssh/cm/root@172.16.5.10`):

```sh
readlink -f /opt/krunknative-svc/current
ls -la /opt/krunknative-svc/releases/
stat -c "%s %n" /opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin
sha256sum /opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin
ls -ld /opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z
```

Raw output:

```text
/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224
total 28
drwxr-xr-x 7 root root 4096 Dec 24 08:14 .
drwxr-xr-x 3 root root 4096 Dec 24 08:14 ..
drwxr-xr-x 4 root root 4096 Dec 15 05:39 trixie-0d2ee8db6791
drwxr-xr-x 4 root root 4096 Dec 15 05:54 trixie-9987f30bd37c
drwxr-xr-x 4 root root 4096 Dec 15 21:03 trixie-b66c56e4350d
drwxr-xr-x 4 root root 4096 Dec 15 21:03 trixie-c11-aim-div-squad-20261224
drwxr-xr-x 4 root root 4096 Dec 15 21:03 trixie-c11-bots-20261224T074800Z
3996624 /opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin
e73a878c7b9c0e9d0beadc5aa3861a6737c14555ed62de013fe637b92e5e1dc2  /opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin
drwxr-xr-x 4 root root 4096 Dec 15 21:03 /opt/krunknative-svc/releases/trixie-c11-bots-20261224T074800Z
```

Verdict: PASS.

## Claim 2: systemd units and running executable

Command:

```sh
systemctl list-units "kn-*" --state=failed,activating,reloading --no-pager --no-legend
bad_exe=0; bad_state=0; bad_restart=0; total=0
for i in $(seq 1 47); do
  u="kn-gameserver@${i}.service"
  total=$((total+1))
  active=$(systemctl show "$u" -p ActiveState --value)
  sub=$(systemctl show "$u" -p SubState --value)
  nr=$(systemctl show "$u" -p NRestarts --value)
  pid=$(systemctl show "$u" -p MainPID --value)
  exe=$(readlink -f "/proc/${pid}/exe" 2>/dev/null || echo "NO_EXE")
  if [ "$active" != "active" ] || [ "$sub" != "running" ]; then bad_state=$((bad_state+1)); echo "BAD_STATE $u $active/$sub"; fi
  if [ "$nr" != "0" ]; then bad_restart=$((bad_restart+1)); echo "BAD_RESTART $u NRestarts=$nr"; fi
  if [ "$exe" != "/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin" ]; then bad_exe=$((bad_exe+1)); echo "BAD_EXE $u exe=$exe"; fi
done
echo "total=$total bad_state=$bad_state bad_restart=$bad_restart bad_exe=$bad_exe"
```

Raw output:

```text
--- failed/activating ---
(empty)
total=47 bad_state=0 bad_restart=0 bad_exe=0
```

All 47 units (`kn-gameserver@1.service` through `kn-gameserver@47.service`) reported `ActiveState=active`, `SubState=running`, `NRestarts=0`, and `/proc/<MainPID>/exe -> /opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin`.

Verdict: PASS.

## Claim 3: bridge service and HMAC key metadata

Command:

```sh
systemctl show kn-v10-bridge.service -p Id -p ActiveState -p SubState -p NRestarts -p MainPID --no-pager
stat -c "%a %U:%G %s %n" /etc/krunknative/human-trace-hmac.key
```

Raw output:

```text
MainPID=1734930
NRestarts=0
Id=kn-v10-bridge.service
ActiveState=active
SubState=running
640 root:kn 65 /etc/krunknative/human-trace-hmac.key
```

Key contents were not read or printed.

Verdict: PASS.

## Claim 4: health endpoint

Command:

```sh
curl -sS -w "\nHTTP_CODE=%{http_code}\n" http://127.0.0.1:8085/health
```

Raw output:

```text
{"ok":true,"bridge":"v10_bridge","native_host":"172.16.5.10","native_port":21015,"native_count":47,"sessions":0}
HTTP_CODE=200
```

Verdict: PASS.

## Claim 5: live bot configs

Each `kn-gameserver@%i.service` loads `/etc/krunknative/server-%i.cfg` (confirmed via `systemctl cat kn-gameserver@1.service`: `ExecStart=/opt/krunknative-svc/current/bin/server_bin --headless --no-cli --cfg /etc/krunknative/server-%i.cfg`).

Command:

```sh
ls -1 /etc/krunknative/*.cfg | wc -l
for f in /etc/krunknative/*.cfg; do
  vals=$(grep -nE "^[[:space:]]*(bot_quota|bot_quota_grace|bot_difficulty)[[:space:]]" "$f" | tr "\n" " | ")
  echo "$f :: $vals"
done
```

Raw output (summary across all 50 `.cfg` files):
- 47 gameserver files (`/etc/krunknative/server-1.cfg` through `/etc/krunknative/server-47.cfg`): every file matched identically:
  ```text
  20:bot_quota       8 | 21:bot_quota_grace 10 | 22:bot_difficulty  normal |
  ```
- 2 separate Strike config files (not used by `kn-gameserver@1..47.service`):
  ```text
  /etc/krunknative/strike-1.cfg :: 17:bot_quota       10 | 18:bot_quota_grace 10 | 19:bot_difficulty  normal |
  /etc/krunknative/strike-2.cfg :: 17:bot_quota       10 | 18:bot_quota_grace 10 | 19:bot_difficulty  normal |
  ```
- `/etc/krunknative/rentd.cfg`: no `bot_quota` / `bot_difficulty` entries.

Verdict: PASS (all 47 gameserver lobbies have `bot_quota 8`, `bot_quota_grace 10`, `bot_difficulty normal` on lines 20-22).

## Claim 6: shipped binary disassembly

Command (on `edge`, against `/opt/krunknative-svc/releases/trixie-c11-aim-div-squad-20261224/bin/server_bin`):

```sh
nm -n "$BIN" | grep -E "bot_sense_aim|bs_pcg32_next|hypotf"
objdump -d "$BIN" | grep -A 35 "<bs_pcg32_next>:"
objdump -d --start-address=0x121500 --stop-address=0x123000 "$BIN" | grep -B 1 -A 1 "bs_pcg32_next"
objdump -d --start-address=0x121500 --stop-address=0x123000 "$BIN" | grep -B 4 -A 2 "hypotf"
strings "$BIN" | grep -E "^(aimDistErr|aimLatencyMs|aimOvershoot|aimPitchRate)$" | sort -u
```

Raw output (symbols):

```text
                 U hypotf
00000000000cf630 t hypotf$plt
000000000011dce0 t bs_pcg32_next
000000000011e6f0 t bot_sense_aim_part
0000000000121350 t bot_sense_aim_error
00000000001217f0 t bot_sense_aim
```

Raw output (`bs_pcg32_next` call sites inside `<bot_sense_aim>`):

```text
  1226b9:	e8 22 b6 ff ff       	call   11dce0 <bs_pcg32_next>
  1226ce:	e8 0d b6 ff ff       	call   11dce0 <bs_pcg32_next>
  122711:	e8 ca b5 ff ff       	call   11dce0 <bs_pcg32_next>
  122726:	e8 b5 b5 ff ff       	call   11dce0 <bs_pcg32_next>
```

Raw output (`hypotf$plt` call sites inside `<bot_sense_aim>`):

```text
  121ce4:	f3 0f 5c f5          	subss  %xmm5,%xmm6
  121ce8:	f3 0f 11 54 24 30    	movss  %xmm2,0x30(%rsp)
  121cee:	0f 28 ce             	movaps %xmm6,%xmm1
  121cf1:	f3 0f 11 74 24 3c    	movss  %xmm6,0x3c(%rsp)
  121cf7:	e8 34 d9 fa ff       	call   cf630 <hypotf$plt>
--
  122533:	e8 e8 ce fa ff       	call   cf420 <atan2f$plt>
  122538:	66 41 0f 6e cd       	movd   %r13d,%xmm1
  12253d:	e8 ee d0 fa ff       	call   cf630 <hypotf$plt>
--
  12278c:	f3 0f 11 5c 24 40    	movss  %xmm3,0x40(%rsp)
  122792:	e8 99 ce fa ff       	call   cf630 <hypotf$plt>
```

Raw output (aim override strings):

```text
aimDistErr
aimLatencyMs
aimOvershoot
aimPitchRate
```

Verdict: PASS.

## Claim 7: 90-second live lobby session on `172.16.5.10:21015` (Burg KC)

Port `21015` is not directly reachable from devbox (TCP connect timed out after 5 s). The session was executed read-only on `edge` by streaming `/var/tmp/krunk-data/live_lobby_measure.py` over SSH stdin and writing JSONL output to `/dev/null` on `edge`, capturing the JSON summary on devbox at `/var/tmp/krunk-data/live_verify_21015_burg_kc.json`.

Command:

```sh
ssh -o BatchMode=yes -o ControlPath=/home/dev/.ssh/cm/root@172.16.5.10 root@172.16.5.10 'python3 - 172.16.5.10 21015 90 /dev/null' < /var/tmp/krunk-data/live_lobby_measure.py > /var/tmp/krunk-data/live_verify_21015_burg_kc.json
```

Observed results (`elapsed_s: 90.03`, `Burg / Kill Confirmed`, `modeId: 19`, `commit: fe1b71ea63ee`, `build_time: 2026-12-24T07:56:09Z`):

| Metric | Value |
| --- | ---: |
| `kills_total` (`bot_kills` / `bot_kills_on_bots`) | `20` |
| `bot_kills_on_me` | `0` |
| `world_or_fall_kills` | `0` |
| `bot_shots_first` | `268` |
| `bot_shot_rays` | `417` |
| `hit_events_total` (`hit_events_on_bots`) | `122` |
| Hit rate per shot (`122 / 268`) | `45.5%` |
| Hit rate per ray (`122 / 417`) | `29.3%` |
| `damage_total` (`damage_to_bots`) | `2413.0` |
| `headshots` | `7` |
| `wallbangs` | `0` |
| `team_kills` | `0` |
| `hits_to_me` | `0` |
| `damage_to_me` | `0` |
| `errors` | `[]` |
| `end_events` | `0` |
| `stuck_events_count` | `2` (both on real player `Aisha`) |

Note on participants: during the 90 s window, a real player (`Aisha`, `account_id=888`, `info_flags=1`) joined the lobby and replaced one bot (`bot_leaves=1`, `info_after.players=2`, `info_after.bots=6`). The 7 bots had `account_id` `2000008..2000014` and `info_flags=0`. Because `live_lobby_measure.py` records every non-probe player in `bot_account_ids`, it reported `all_bots_acc_ge_base: false`.

Verdict: PASS (`0` wallbangs, `0` team kills, `0` hits on probe, `0` damage to probe).

## Claim 8: `rust.krunk.io` frontend assets and headers

Commands:

1. Disk check on `edge:/var/www/krunker-frontend`:
```sh
for p in kr-sidecar.js sidecar/kr_frvr_sidecar_bg.wasm pkg-gl/kr_app_bg-4f78973e7c22.wasm; do
  stat -c "%s %n" "/var/www/krunker-frontend/$p"
  sha256sum "/var/www/krunker-frontend/$p"
done
```

2. Live HTTPS check from devbox:
```sh
for p in kr-sidecar.js sidecar/kr_frvr_sidecar_bg.wasm pkg-gl/kr_app_bg-4f78973e7c22.wasm; do
  curl -sI --max-time 15 "https://rust.krunk.io/$p" | grep -iE "^(HTTP/|content-length:|etag:|cache-control:)"
done
```

Raw output (edge disk):

```text
29772 /var/www/krunker-frontend/kr-sidecar.js
3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71  /var/www/krunker-frontend/kr-sidecar.js
276157 /var/www/krunker-frontend/sidecar/kr_frvr_sidecar_bg.wasm
6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035  /var/www/krunker-frontend/sidecar/kr_frvr_sidecar_bg.wasm
22238225 /var/www/krunker-frontend/pkg-gl/kr_app_bg-4f78973e7c22.wasm
4f78973e7c22b4e217e1244cf330d7deacc603ba33528a4ffcca732f85f084c0  /var/www/krunker-frontend/pkg-gl/kr_app_bg-4f78973e7c22.wasm
```

Raw output (live HTTPS):

```text
--- https://rust.krunk.io/kr-sidecar.js ---
HTTP/1.1 200 OK
Content-Length: 29772
ETag: "3293e1c8ca9843bd6b51edb78ec024696ddd6640be43927ee11a364f72e98e71"
Cache-Control: no-cache, must-revalidate
--- https://rust.krunk.io/sidecar/kr_frvr_sidecar_bg.wasm ---
HTTP/1.1 200 OK
Content-Length: 276157
ETag: "6c226e1e94ae36f3dfc33f9e71e398ee475217efc9ca8ecc988f9950d97f2035"
Cache-Control: no-cache, must-revalidate
--- https://rust.krunk.io/pkg-gl/kr_app_bg-4f78973e7c22.wasm ---
HTTP/1.1 200 OK
Content-Length: 22238225
ETag: "4f78973e7c22b4e217e1244cf330d7deacc603ba33528a4ffcca732f85f084c0"
Cache-Control: public, max-age=31536000, immutable
```

Compared against `/home/dev/src/krunkbots/docs/c11_native_deploy.md` lines 134-138 and `/home/dev/src/krunkbots/docs/capture_bridge_deploy.md` lines 73-75: all 3 assets match on size, SHA256/ETag, HTTP status, and `Cache-Control`.

Verdict: PASS.
