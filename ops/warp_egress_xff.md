# WARP Egress as the Client Identity (X-Forwarded-For)

Date: 2026-12-24
Target host: `edge` (`172.16.5.10`, the holyWisp edge)
Owners: `@warp-xff`

Master's words: "make the egress ip in x-forwarded-for set to the cloudflare warp one since it gonna be a private subnet or some bullshit. we should just always make it come from warp".

## 1. What the chain looks like now

A browser (or a bot) connects to `game.rust.krunk.io/ws`. holyWisp terminates TLS and
proxies to the v10 bridge on `127.0.0.1:8085`. The bridge opens a TCP connection to
the game server on `172.16.5.10:21015` and sends the client's address first, as the
`NET_PACKET_FORWARDED` frame (type 85). The game server uses that address for IP bans
and for "is this player on the server's own machine".

Before this change the chain ended in a dead end:

```
browser -> holywisp (127.0.0.1) -> v10_bridge (127.0.0.1) -> gameserver
```

`$remote_addr` at the vhost is the loopback proxy hop, never a public address, so
the client identity was `127.0.0.1` at best. And the forwarded address was refused
outright: the game server logged only

```
[gameserver] ignored FORWARDED from 152 (172.16.5.10)
```

873 times in 7 days, with 0 accepted.

## 2. Why the address was refused (the real blocker)

`server/src/net.c:2010`, `net_handle_forwarded`:

```c
if (client->first_packet_seen || !client->local || !packet->length || packet->length > NET_FORWARDED_ADDRESS_SIZE) {
    server_log("[gameserver] ignored FORWARDED from %d (%s)", client->id, client->address);
    return 1;
}
```

`client->local` is set once, at accept time (`net.c:1676`):

```c
client->local = (ntohl(client->addr.sin_addr.s_addr) >> 24) == 127; // until a FORWARDED says otherwise
```

So the game server trusts a forwarded address only when the TCP peer's source
address is in `127/8`. The bridge's unit connected to the routable `172.16.5.10`, so
the peer was never loopback and every forwarded address was refused. No value of
`X-Forwarded-For` could pass this gate.

Fix: the bridge binds the source address of the native connection, so the game
server sees a `127.x` peer, exactly like the TypeScript original's loopback bridge.

## 3. What the WARP tunnels are on this box

The WARP tunnels are kernel WireGuard interfaces (infra `roles/edge_warp`, kernel
mode), not `warp-cli`. Facts measured on edge:

- The box carries 13 `warp*` interfaces. Every one of them has the SAME address
  `172.16.0.2/32`, so source-binding an interface address cannot select a tunnel
  (it fails with `EADDRNOTAVAIL`).
- The selector is `SO_MARK`. `ip rule show` maps mark `0x7701` to table `30465`,
  `0x7702` to `30466`, and so on; table `30467` is `default dev warp2`. The
  allocation is `mark = edge_warp_mark_base + 1 + index` with
  `edge_warp_mark_base = 30464` (`0x7700`), from
  `ansible/roles/edge_warp/tasks/kernel.yml:24`.
- The edge router (`/etc/abulxt/edge-router.json`) is configured with only
  `warp0..warp3`, and its live healthy set is `/run/abulxt-edge-router/warp.json`:
  `warp2` (mark 30467) and `warp3` (mark 30468). Only those are the tunnels
  traffic can leave through.
- Measured egress per mark (`/cdn-cgi/trace` over a marked socket): warp0 and
  warp1 timed out (stale handshakes), warp2 `104.28.196.78`, warp3 `104.28.196.77`,
  all `warp=on`, colo `IAD`.

### The tunnel is picked per site

`edge-wisp/edge-router.py` picks the tunnel by rendezvous hashing of the site's
registrable domain (`site_key`) over the healthy tunnels, with
`blake2b(key + "\0" + name, digest_size=8)`. So the exit address differs per site:
`krunker.io` -> `warp3` -> `104.28.196.77`, while `krunk.io` and
`game.rust.krunk.io` -> `warp2` -> `104.28.196.78`.

Verified against the router's own SOCKS5 (`127.0.0.1:1081`): the publisher's pick
and the router's pick gave the same IP for both sites.

## 4. holyWisp appends, it does not override

`holyWisp/src/server/upstream.c:684-702` stamps the verified client IP as
`X-Real-IP` and `X-Forwarded-For`, but only when the location has no
`proxy_set_header` for that name (`has_override` compares the name
case-insensitively). It then emits every `proxy_set_header` override.

So the include must be the ONLY `X-Forwarded-For` in the location. Measured on edge
with both:

```
X-Real-IP: 127.0.0.1
X-Forwarded-For: 127.0.0.1
X-Forwarded-For: 5.5.5.5
```

Two headers. `kn_http_header_get` and `kn_ws_header` (`services/common/src/http.c:234`,
`services/common/src/ws.c:403`) return the FIRST match, so the bridge would have read
the proxy hop, not the WARP address. With the include alone, exactly one header:

```
X-Real-IP: 127.0.0.1
X-Forwarded-For: 5.5.5.5
```

## 5. What is deployed on edge

| Path | What it is |
| --- | --- |
| `/usr/local/sbin/edge-warp-egress-publish` | the publisher (this repo, `ops/`) |
| `/etc/systemd/system/edge-warp-egress-publish.service` | the oneshot |
| `/etc/systemd/system/edge-warp-egress-publish.timer` | every 10 min |
| `/etc/holywisp/snippets/warp-egress-xff.conf` | the generated snippet (`root:abulxt-wisp` 0640) |
| `/etc/holywisp/sites-enabled/beta-krunk-io.conf` | the vhost; the game `/ws` location includes the snippet |
| `/etc/systemd/system/kn-v10-bridge.service.d/warp-xff.conf` | the bridge unit, with `--native-source=127.0.0.1` |
| `/opt/krunknative-svc/releases/trixie-c11-title-20261224/bin/v10_bridge` | the new bridge binary (the old one is beside it as `.pre-warp-xff`) |

The vhost patch, in the `server_name game.rust.krunk.io` block, `location = /ws`:

```
-        proxy_set_header X-Forwarded-For $remote_addr;
+        # The WARP egress IP, published by edge-warp-egress-publish.timer.
+        # It must be the ONLY X-Forwarded-For here: holywisp stamps its own
+        # client IP as X-Forwarded-For when the location sets none, and two
+        # headers would make the bridge read the first one (the proxy hop).
+        include /etc/holywisp/snippets/warp-egress-xff.conf;
```

The snippet content is one line:

```
proxy_set_header X-Forwarded-For 104.28.196.78;
```

## 6. Fail-safe

The publisher writes `$remote_addr` instead of an address when no tunnel answers or
the measured value is not a plain IPv4 address. That is byte-identical to what the
vhost did before, so a broken probe degrades to the old behaviour instead of
stamping a wrong or empty address. Measured with the router's healthy set emptied:

```
edge-warp-egress-publish: wrote /tmp/fb1.conf (no live WARP tunnel (none found); falling back to $remote_addr)
proxy_set_header X-Forwarded-For $remote_addr;
```

The file is written atomically (temp file in the same directory, then rename) and
holyWisp is reloaded with SIGHUP only when the content actually changed.

## 7. The proof

A real client through the real vhost, into the real game server:

```
$ journalctl -u kn-gameserver@1.service --since "1 min ago" | grep bridged
Dec 25 00:44:27 edge server_bin[1923606]: [gameserver] 154 is bridged for 104.28.196.78
```

That is the first `is bridged for` line in the game server's history on this box.

## 8. The repo change

`/home/dev/src/KrunkNative`, commit `1574940b`:

- `server/bridge/v10_bridge.h`: `V10BridgeConfig.native_source_host`.
- `server/bridge/v10_bridge.c`: `connect_native()` binds the source address before
  `connect()`; `struct V10Bridge` carries the value; the constructor copies it.
- `server/bridge/v10_bridge_main.c`: the `--native-source=<addr>` flag.

Empty by default, so a deployment that does not ask for it keeps the old behaviour.

Measured with a real socket pair (control included, which caught a bug in the flag
parsing: the prefix is 16 characters, and with 15 the flag silently never matched):

```
WITHOUT --native-source:      native peer source: 172.16.5.217:59894
WITH --native-source=127.0.0.1: native peer source: 127.0.0.1:39885
forwarded payload in both: '104.28.196.78'
```

`v10_bridge_test`: 419 checks, 0 failed.

## 9. Commands

```sh
# the publisher, by hand
/usr/local/sbin/edge-warp-egress-publish --site krunk.io

# what it published
grep proxy_set_header /etc/holywisp/snippets/warp-egress-xff.conf

# the timer
systemctl list-timers edge-warp-egress-publish.timer

# what the game server accepted
journalctl -u kn-gameserver@1.service --since "10 min ago" | grep -E "bridged for|ignored FORWARDED"

# the config validates
holywisp -t --config /etc/abulxt/holywisp.conf
```

## 10. Known limits

- One published address serves every location that includes the snippet. The
  router picks a different exit per site, so a site that is not `krunk.io` leaves
  through a different tunnel than the address the snippet carries. Making that
  exact would mean one snippet per site, and the vhost does not have a per-site
  header mechanism that holyWisp would not append to.
- The publisher reads the router's healthy set. If the router is not running, the
  publisher falls back to `$remote_addr`, not to a tunnel of its own.
- The edge router's own egress is unaffected: the bots' transport hop still goes
  through the devbox proxy (`127.0.0.1:51680` -> edge SOCKS5 -> WARP).
