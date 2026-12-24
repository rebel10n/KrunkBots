# Defensive Routing, X-Forwarded-For Trust, and ip-api.com Caching Audit

Date: 2026-12-24
Target host: `edge` (`172.16.5.10`)
Primary source inspected locally:
- `/home/dev/src/KrunkNative/server/bridge/v10_bridge.c` (`is_loopback`, `trim_span`, `peer_address` lines 757–809; `on_ws_open` lines 3199–3225; `V10_FORWARDED_MAX` line 58)
- `/home/dev/src/KrunkNative/deploy/ansible/roles/openresty/templates/nginx.conf.j2` (lines 45–91)
- `/home/dev/src/KrunkNative/deploy/ansible/roles/kn_dl_origin/templates/dl.nginx.conf.j2` (lines 39–40)
- `/home/dev/src/KrunkNative/deploy/pages/owned-edge.openresty.conf` (lines 28–29)
- `/home/dev/src/KrunkNative/deploy/nginx/krunknative-proxy.conf` (lines 6–7)
- `/home/dev/src/KrunkNative/services/common/include/knsvc/http.h` (lines 8, 50)

> **Direct-read note (`edge:/etc/holywisp/sites-enabled/beta-krunk-io.conf`):** Live SSH to `edge` (`172.16.5.10:22`) timed out during banner exchange in this environment, and `/home/dev/.ssh/cm/` had no active ControlPath socket. Section 1 therefore documents the exact `proxy_set_header X-Forwarded-For $remote_addr;` contract from the `KrunkNative` edge templates that configure `beta.krunk.io` and flags the live file for verification once SSH connectivity returns.

---

## 1. Edge proxy `X-Forwarded-For` handling (`beta-krunk-io.conf`)

At the edge proxy, client-supplied `X-Forwarded-For` headers must **not** be trusted or appended directly when forwarding to loopback upstreams. Instead, the proxy overwrites the header with the TCP socket peer (`$remote_addr`):

```nginx
proxy_set_header X-Real-IP $remote_addr;
proxy_set_header X-Forwarded-For $remote_addr;
```

In `KrunkNative`, this exact overwrite pattern appears in:
- `deploy/ansible/roles/openresty/templates/nginx.conf.j2` lines 52, 59, and 84–85 (`edge_proxy` macro, which also sets `CF-Connecting-IP $remote_addr` and `X-Forwarded-Proto https`)
- `deploy/ansible/roles/kn_dl_origin/templates/dl.nginx.conf.j2` lines 39–40

By contrast, two legacy/non-edge templates still use `$proxy_add_x_forwarded_for`:
- `deploy/pages/owned-edge.openresty.conf` line 29
- `deploy/nginx/krunknative-proxy.conf` line 7

Why overwriting with `$remote_addr` matters:
- Any attacker-supplied `X-Forwarded-For: 203.0.113.10` is discarded at the trust boundary before the request reaches `v10_bridge` or other local services.
- When `beta-krunk-io.conf` sets `proxy_set_header X-Forwarded-For $remote_addr;` (with `real_ip` configured only for trusted upstream hops where applicable), the downstream loopback proxy receives a single, edge-observed client IP.
- Verification command to run on `edge` when SSH is reachable:
  ```bash
  grep -nE "proxy_set_header (X-Forwarded-For|X-Real-IP)|real_ip_header|set_real_ip_from" /etc/holywisp/sites-enabled/beta-krunk-io.conf
  ```

---

## 2. `v10_bridge` `peer_address()` trust boundary (`v10_bridge.c:757–809`)

`server/bridge/v10_bridge.c` implements a strict loopback-only, rightmost-entry parser for forwarded client addresses:

1. **Loopback gate (`is_loopback`, line 757):**
   ```c
   static int is_loopback(const char *a) {
       return !strcmp(a, "::1") || !strncmp(a, "127.", 4) || !strncmp(a, "::ffff:127.", 11);
   }
   ```
   `X-Forwarded-For` and `X-Real-IP` are **completely ignored** unless `kn_ws_remote_addr(ws)` is loopback (`::1`, `127.*`, or IPv4-mapped `::ffff:127.*`). Direct non-loopback clients cannot spoof forwarded headers.

2. **Rightmost `X-Forwarded-For` extraction (`peer_address`, lines 773–788):**
   - Calls `strrchr(xff, ',')` to take only the **rightmost** comma-separated segment (the hop appended or overwritten by our own local reverse proxy).
   - Trims leading/trailing ASCII spaces and tabs via `trim_span`.
   - Copies only if `0 < sl < sizeof last` (80 bytes).
   - If a client somehow injected `X-Forwarded-For: 1.2.3.4` before a proxy that appends `$remote_addr`, the rightmost entry is still the proxy-observed IP rather than `1.2.3.4`.

3. **Fallback and normalization (lines 789–808):**
   - If `X-Forwarded-For` is absent or empty after trimming, falls back to trimmed `X-Real-IP`.
   - Strips an IPv4-mapped IPv6 prefix (`::ffff:`).
   - Truncates to `V10_FORWARDED_MAX` (`48` bytes, line 58) and writes `"?"` if the final string is empty.

4. **Forwarding to the native game server (`on_ws_open`, lines 3206–3220):**
   - `peer_address(ws, s->forwarded_addr)` runs on WebSocket open.
   - The bridge writes `NET_PACKET_FORWARDED` with the resolved `forwarded_addr` as the very first frame on the TCP connection to the native server; per line 3216, the native server accepts this frame only from the bridge's loopback peer.

### Residual hardening notes
- If `beta-krunk-io.conf` uses `proxy_set_header X-Forwarded-For $remote_addr;`, `v10_bridge` receives a single token and takes it directly as `last`.
- Note the subtle difference with `services/common/include/knsvc/http.h:50`: `knsvc` checks `X-Real-IP` *first* and falls back to rightmost `X-Forwarded-For`, whereas `v10_bridge.c` checks rightmost `X-Forwarded-For` *first* and falls back to `X-Real-IP`. Keeping both headers set to `$remote_addr` on the edge keeps both services consistent.

---

## 3. `ip-api.com` TTL cache design (staying under 45 req/min)

The free tier of `ip-api.com` enforces **45 HTTP requests/minute per source IP** (and no HTTPS on the free endpoint; paid/self-hosted GeoIP databases avoid both the quota and egress dependency). No direct `ip-api.com` calls currently exist in `KrunkNative/server/` or `KrunkNative/deploy/`.

To ensure a matchmaker or edge service that resolves client region via `ip-api.com` stays safely below 45 req/min:

### Cache architecture
- **In-process TTL LRU + negative cache** (or shared local store if multiple matchmaker workers run behind one egress IP):
  - **Key:** normalized IP (IPv4 `/32` or IPv4 `/24` prefix; IPv6 `/48` or `/56` prefix) to collapse residential/NAT churn into fewer lookups.
  - **Positive TTL:** `24h` (GeoIP region assignments rarely move hour-to-hour). Add ±10% jitter to prevent synchronized expiry spikes.
  - **Negative / error TTL:** `15m` for invalid/bogon/timeout responses (`status != "success"`).
  - **Bypass list:** RFC 1918, loopback, link-local, and CGNAT addresses (`127.0.0.0/8`, `::1`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `100.64.0.0/10`, `fe80::/10`, `fc00::/7`) return a static local region immediately without hitting the upstream API.
  - **Capacity:** e.g. `100_000` entries (~10–15 MB RAM in memory) with LRU eviction.

### Rate-limit guard and coalescing
- **Singleflight deduplication:** concurrent lookups for the same IP/prefix share one in-flight request.
- **Hard token bucket:** cap outbound calls at **36–40 req/min** (leaving headroom below the 45 req/min ceiling) with a burst of at most `5`.
- **Fail-open default:** when the token bucket is exhausted or `ip-api.com` returns HTTP `429` / timeout, serve stale cache if present, else fall back to the matchmaker's default region (or `CF-IPCountry` header when behind Cloudflare).
- **Batch endpoint option:** `POST http://ip-api.com/batch` accepts up to `100` IPs per request (15 req/min free limit) and can be used for periodic background warming if bursty joins are expected.
- **Long-term replacement:** bundle a local MMDB database (e.g., DB-IP Lite or MaxMind GeoLite2) refreshed weekly, eliminating the 45 req/min external limit and keeping client IPs off a third-party HTTP endpoint.

---

## 4. Cloudflare Enterprise WAF custom-rule / service-token allowlisting for internal test runners

When internal CI or synthetic test runners need to exercise **our own** Cloudflare-fronted staging/production origins without tripping managed bot/challenge rules, use explicit, authenticated, scoped allowlisting instead of weakening global rules:

1. **Cloudflare Access Service Tokens (preferred for HTTP/API test runners):**
   - Create a dedicated service token in Zero Trust (`Access -> Service Auth -> Service Tokens`) for the test runner fleet.
   - Store `CF-Access-Client-Id` and `CF-Access-Client-Secret` in the runner's secret store (never committed to git).
   - Rotate tokens periodically and scope the Access policy strictly to the test hostname(s) and path(s) (e.g., `/healthz`, `/api/test/*`).

2. **WAF Custom Rule (`Skip` action, scoped strictly):**
   - Match on:
     - **Hostname** (e.g., `beta.krunk.io` or staging hostname only), **and**
     - **Path prefix** (only the endpoints required by the test suite), **and**
     - **Authenticated signal**: a verified mTLS client certificate (`cf.tls_client_auth.cert_verified eq true`) **or** a secret request header rotated from CI secrets (`http.request.headers["x-kn-test-token"][0] eq "<secret>"`) **or** a pinned static egress IP / IP List (`ip.src in $kn_internal_runners`).
   - Action: **Skip** only the specific WAF feature causing false positives (e.g., `All remaining custom rules` or specific managed/rate-limit rules), while keeping DDoS protection enabled.
   - Prefer combining **mTLS or secret header + static egress IP list** rather than IP alone.

3. **Rate-limiting rule carve-out:**
   - Add an exclusion clause for the same authenticated expression (or give internal runners their own higher-threshold rate limit rule) so load tests do not cause global `429` noise or disable protection for untrusted traffic.

4. **Observability and hygiene:**
   - Log skipped/allowlisted requests with the rule ID in Cloudflare Security Events to verify only expected test runners match.
   - Audit and prune stale IP entries and expired service tokens on a regular schedule.
   - Keep bot/challenge rules fully active for unauthenticated public traffic.
