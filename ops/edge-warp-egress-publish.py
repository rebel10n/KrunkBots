#!/usr/bin/env python3
"""Publish this box's live Cloudflare WARP egress IP into the holyWisp edge config.

    edge-warp-egress-publish [--site HOST] [--tunnel warp2] [--out PATH]

The WARP tunnels are kernel WireGuard interfaces (infra roles/edge_warp, kernel
mode). Each one carries its own egress IP, and Cloudflare rotates that IP when
the tunnel reconnects, so the value cannot be hardcoded in a vhost.

The tunnels all share the same interface address (172.16.0.2/32), so the egress
is selected with SO_MARK, exactly like edge-router.py does: the mark picks the
routing table, and that table's default route leaves through the tunnel.
Source-binding the interface address would NOT work here: every tunnel carries
the same address, and binding it fails with EADDRNOTAVAIL.

The tunnel set is the router's own, not the interface list: the box may carry
more kernel WARP interfaces than edge-router.py is configured with, and only
the router's tunnels are the ones traffic can leave through. The set is read
from the router's healthy state file (/run/abulxt-edge-router/warp.json), with
its config (/etc/abulxt/edge-router.json) as the fallback.

This measures the egress IP of each live tunnel (the same /cdn-cgi/trace probe
edge-warp-check runs, over a socket carrying the tunnel's mark) and writes one
holyWisp snippet:

    /etc/holywisp/snippets/warp-egress-xff.conf
        proxy_set_header X-Forwarded-For <ip>;

The vhost includes that snippet inside the location that proxies the game
WebSocket, so the identity the bots carry is the WARP egress address.

With --site HOST the tunnel is chosen the way edge-router.py chooses it for
that host (rendezvous hashing of the registrable domain over the healthy
tunnels), so the published address is the same exit the site's own traffic
leaves through. Without --site the first preferred tunnel that answers wins.

Fail-safe: when no tunnel answers, when the probe fails, or when the measured
value is not a plain IPv4 address, the snippet is written with $remote_addr,
which is exactly what the vhost did before this existed. A broken probe
therefore degrades to the old behaviour instead of stamping a wrong or empty
address.

Only the value changes between runs, so the file is rewritten atomically (write
to a temp file in the same directory, then rename) and holywisp is reloaded
with SIGHUP only when the content actually changed.
"""

import argparse
import concurrent.futures
import grp
import hashlib
import ipaddress
import json
import os
import socket
import ssl
import subprocess
import sys
import tempfile

TIMEOUT = 8.0
READ_MAX = 8192
TRACE_HOST = "1.1.1.1"
TRACE_PATH = "/cdn-cgi/trace"
SO_MARK = getattr(socket, "SO_MARK", 36)

# The first mark is base + 1, so warpN carries base + 1 + N (edge_warp_mark_base
# is 0x7700 and the fail-closed rule covers base+1..base+tunnel_count).
MARK_BASE = 0x7700

# The snippet holyWisp reads. The vhost includes it inside the location that
# proxies the game WebSocket, so proxy_set_header lands there.
DEFAULT_OUT = "/etc/holywisp/snippets/warp-egress-xff.conf"

# The group the holyWisp service user reads the snippet through. The atomic
# rewrite replaces the file, so the group has to be set on every write.
SNIPPET_GROUP = "abulxt-wisp"

# The edge router's own view of the WARP tunnels: the healthy set it publishes
# (the state file edge-router.py writes) and its configuration.
ROUTER_STATE = "/run/abulxt-edge-router/warp.json"
ROUTER_CONFIG = "/etc/abulxt/edge-router.json"

# The fallback: the address holyWisp saw. Identical to the vhost's own
# "proxy_set_header X-Forwarded-For $remote_addr", so a failed probe changes
# nothing about how the traffic is handled.
FALLBACK = "$remote_addr"

# The registrable-domain approximation edge-router.py uses to pick a tunnel
# per site. Kept identical here so the published address is the exit the
# site's own traffic leaves through.
SLD_SUFFIXES = frozenset(("co", "com", "net", "org", "gov", "edu", "ac", "or", "ne", "go", "gob",
                          "nic", "mil", "ltd", "plc"))


def site_key(host):
    """The approximate registrable domain of a name: what picks its WARP tunnel."""
    labels = host.lower().rstrip(".").split(".")
    if len(labels) <= 2:
        return ".".join(labels)
    if len(labels[-1]) == 2 and labels[-2] in SLD_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def rendezvous_score(key, name):
    """Stable across restarts and hosts, unlike hash()."""
    return int.from_bytes(hashlib.blake2b((key + "\0" + name).encode(), digest_size=8).digest(), "big")


def tunnel_names():
    """The WARP tunnels this box's router actually uses, with their marks.

    The mark comes from the router, not from the name: the name and the mark
    are two separate lists, and only the mark routes the packet.
    """
    names = []
    for path in (ROUTER_STATE, ROUTER_CONFIG):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if path == ROUTER_STATE:
            # The state file exists, so the router is the authority: an empty
            # healthy set means no tunnel is usable, which must reach the
            # fail-safe (not the interface fallback below).
            for family in data.values():
                if isinstance(family, list):
                    for entry in family:
                        if isinstance(entry, dict) and entry.get("name"):
                            names.append((entry["name"], entry.get("mark")))
        else:
            for entry in data.get("warp_tunnels", []):
                if isinstance(entry, dict) and entry.get("name"):
                    names.append((entry["name"], entry.get("mark")))
        if names or path == ROUTER_STATE:
            break
    # No interface fallback on purpose: the box carries more kernel WARP
    # interfaces than the router is configured with (13 here, the router knows
    # 4), and only the router's tunnels are the ones traffic may leave
    # through. Falling back to the interface list would publish an address the
    # router never uses, and it would defeat the fail-safe: with the router
    # reporting no usable tunnel the publisher must fall back to $remote_addr,
    # not to some other interface.
    return names


def mark_of(name):
    """The routing mark of a tunnel: base + 1 + index (warp2 -> 0x7702).

    This is the same allocation roles/edge_warp/tasks/kernel.yml makes, and
    the same mark edge-router.py sets, so the probe lands on the same tunnel
    the router would pick for the site.
    """
    try:
        index = int(name[4:])
    except ValueError:
        return None
    return MARK_BASE + 1 + index


def trace_egress(mark):
    """The public egress IP this box has when it speaks through the marked tunnel."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(TIMEOUT)
        if mark:
            sock.setsockopt(socket.SOL_SOCKET, SO_MARK, mark)
        sock.connect((TRACE_HOST, 443))
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=TRACE_HOST)
        sock.sendall(
            ("GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: edge-warp-egress-publish\r\n"
             "Connection: close\r\n\r\n" % (TRACE_PATH, TRACE_HOST)).encode()
        )
        data = b""
        while len(data) < READ_MAX:
            chunk = sock.recv(READ_MAX - len(data))
            if not chunk:
                break
            data += chunk
    except (OSError, ValueError) as e:
        return None, str(e) or type(e).__name__
    finally:
        sock.close()
    ip = ""
    warp = ""
    for line in data.decode("ascii", "replace").splitlines():
        key, sep, value = line.partition("=")
        if not sep:
            continue
        if key == "ip":
            ip = value.strip()
        elif key == "warp":
            warp = value.strip()
    if not ip:
        return None, "no ip in trace"
    if warp not in ("on", "plus"):
        return None, "warp=%s" % (warp or "missing")
    return ip, ""


def pick_egress(preferred, site=None):
    """The egress IP to publish.

    Every live tunnel is probed at once (a dead one costs a timeout, not a
    serial wait). When `site` is given, the tunnel the router would pick for
    that site wins; otherwise the first preferred tunnel that answers wins.
    """
    names = tunnel_names()
    candidates = []
    for name, mark in names:
        if mark is None:
            continue
        rank = preferred.index(name) if name in preferred else len(preferred)
        candidates.append((rank, name, mark))
    candidates.sort(key=lambda c: (c[0], c[1]))

    results = {}
    if candidates:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
            futures = {pool.submit(trace_egress, mark): name for _, name, mark in candidates}
            for fut in concurrent.futures.as_completed(futures):
                results[futures[fut]] = fut.result()

    errors = []
    healthy = []
    for _, name, mark in candidates:
        ip, err = results.get(name, (None, "not probed"))
        if not ip:
            errors.append("%s: %s" % (name, err))
            continue
        try:
            ipaddress.IPv4Address(ip)
        except ipaddress.AddressValueError:
            errors.append("%s: %r is not an IPv4 address" % (name, ip))
            continue
        healthy.append((name, ip))

    if not healthy:
        return None, None, errors

    if site:
        key = site_key(site)
        name, ip = max(healthy, key=lambda t: (rendezvous_score(key, t[0]), t[0]))
        return name, ip, errors

    for _, name, _ in candidates:
        for hname, ip in healthy:
            if hname == name:
                return name, ip, errors
    return healthy[0][0], healthy[0][1], errors


def render(value):
    return (
        "# Managed by edge-warp-egress-publish (krunkbots/ops, roles/edge_warp kernel mode).\n"
        "# The live Cloudflare WARP egress IP for this box, measured at publish time.\n"
        "# The vhost includes this file, so the bots' identity carries the WARP\n"
        "# address instead of the loopback proxy hop. When the probe fails the\n"
        "# value falls back to $remote_addr, which is what the vhost used before.\n"
        "# Rewritten atomically by edge-warp-egress-publish.timer; do not edit.\n"
        "proxy_set_header X-Forwarded-For %s;\n" % value
    )


def set_group(path):
    """Put the holyWisp service group on path, best effort.

    A missing group must not stop the publisher: the snippet is still written,
    and the setgid snippets directory covers the group in that case.
    """
    try:
        gid = grp.getgrnam(SNIPPET_GROUP).gr_gid
    except KeyError:
        return
    try:
        os.chown(path, -1, gid)
    except OSError as exc:
        print("edge-warp-egress-publish: chown group %s failed on %s: %s" % (SNIPPET_GROUP, path, exc),
              file=sys.stderr)


def write_atomic(path, content):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".warp-egress-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(content)
        os.chmod(tmp, 0o640)
        # The rename keeps the temp file's group, and the temp file only
        # inherits the group when the snippets directory is setgid. Set it
        # here too, so the snippet stays readable by the service user.
        set_group(tmp)
        os.rename(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv):
    ap = argparse.ArgumentParser(description="Publish the live WARP egress IP into the holyWisp edge config.")
    ap.add_argument("--tunnel", action="append", default=[], help="preferred tunnel name (repeatable)")
    ap.add_argument("--site", default=None, help="pick the tunnel the router would pick for this host")
    ap.add_argument("--out", default=DEFAULT_OUT, help="snippet path to write")
    ap.add_argument("--no-reload", action="store_true", help="write the file but do not SIGHUP holywisp")
    ap.add_argument("--quiet", action="store_true", help="only report when something changed")
    args = ap.parse_args(argv)

    name, ip, errors = pick_egress(args.tunnel, args.site)
    if ip:
        value = ip
        status = "warp egress %s via %s" % (ip, name)
    else:
        value = FALLBACK
        status = "no live WARP tunnel (%s); falling back to %s" % (", ".join(errors) or "none found", FALLBACK)

    pending_reload = args.out + ".reload-pending"
    needs_reload = os.path.exists(pending_reload)
    content = render(value)
    try:
        with open(args.out, "r") as fh:
            current = fh.read()
    except OSError:
        current = None

    if current == content and (args.no_reload or not needs_reload):
        if not args.quiet:
            print("edge-warp-egress-publish: unchanged (%s)" % status)
        return 0

    if current != content:
        # Persist the reload marker before replacing the snippet so a crash
        # between write and SIGHUP (or a --no-reload write followed by a
        # reload-enabled run) still triggers a reload when content matches.
        try:
            fd = os.open(pending_reload, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
            os.close(fd)
        except OSError as exc:
            print("edge-warp-egress-publish: failed to write %s: %s" % (pending_reload, exc),
                  file=sys.stderr)
        write_atomic(args.out, content)
        print("edge-warp-egress-publish: wrote %s (%s)" % (args.out, status))
        needs_reload = True
    elif not args.quiet:
        print("edge-warp-egress-publish: unchanged (%s); retrying pending reload" % status)

    if args.no_reload or not needs_reload:
        return 0

    # holyWisp re-reads the snippet on SIGHUP; it needs the config root to be
    # readable by the service user. The file is root:abulxt-wisp 0640, like
    # every other snippet.
    try:
        subprocess.run(["systemctl", "kill", "-s", "HUP", "abulxt-edge-wisp.service"],
                       check=True, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as e:
        print("edge-warp-egress-publish: SIGHUP failed: %s" % e, file=sys.stderr)
        return 1
    try:
        os.unlink(pending_reload)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
