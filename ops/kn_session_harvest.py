#!/usr/bin/env python3
"""Harvest a kn_krunker session from the visible Chrome profile on 9222.

Read-only against the live session: it reads the browser's own cookies,
its own localStorage token and asks the matchmaker origin for a fresh
validation ticket. It never solves a challenge and never mints a token.

Output: KEY=VALUE lines that c/kn_krunker.c load_session_file() parses.
"""
import asyncio
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kn_cdp import Session, list_targets  # noqa: E402

OUT = "/home/dev/src/krunkbots/c/kn_session.env"
CDP = "http://127.0.0.1:9222"


def pick_page(tgts, pred):
    for t in tgts:
        if t.get("type") == "page" and pred(t.get("url", "")):
            return t
    return None


async def main():
    tgts = list_targets()
    kr = pick_page(tgts, lambda u: u.startswith("https://krunker.io/"))
    mm = pick_page(tgts, lambda u: "matchmaker.krunker.io" in u)
    if not kr:
        raise SystemExit("no krunker.io tab on the CDP endpoint")
    if not mm:
        raise SystemExit("no matchmaker.krunker.io tab on the CDP endpoint")

    # 1. session cookies straight from the browser.
    cookie_js = "document.cookie"
    async with Session(kr["webSocketDebuggerUrl"]) as s:
        kr_cookie = await s.evaluate(cookie_js)
        ls_js = "localStorage.getItem('__FRVR_auth_access_token')"
        ls_at = await s.evaluate(ls_js)
        # CLIENT_BUILD: first build= in the raw HTML, same rule as the C client.
        html_js = "fetch('/').then(r=>r.text()).then(t=>t)"
        html = await s.evaluate(html_js, await_promise=True)
    async with Session(mm["webSocketDebuggerUrl"]) as s:
        mm_cookie = await s.evaluate(cookie_js)
        # 2. fresh validation ticket from the matchmaker origin.
        vt_js = "fetch('/generate-token',{credentials:'include'}).then(r=>r.text())"
        validation = (await s.evaluate(vt_js, await_promise=True) or "").strip()
        # 3. live client version id from the matchmaker game list.
        gl_js = "fetch('/game-list?hostname=krunker.io',{credentials:'include'}).then(r=>r.text())"
        game_list = await s.evaluate(gl_js, await_promise=True) or ""

    access = ls_at or ""
    access = access.strip()
    if access.startswith('"') and access.endswith('"') and len(access) >= 2:
        access = json.loads(access)
    elif access.startswith("'") and access.endswith("'") and len(access) >= 2:
        access = access[1:-1]

    build = ""
    m = re.search(r"build=([A-Za-z0-9_-]+)", html or "")
    if m:
        build = m.group(1)

    version_id = ""
    m = re.search(r'"v":"([^"]+)"', game_list)
    if m:
        version_id = m.group(1)

    if not (kr_cookie and validation and access and version_id):
        raise SystemExit(
            "incomplete harvest: cookie=%d vt=%d at=%d version=%d"
            % (len(kr_cookie or ""), len(validation), len(access), len(version_id))
        )

    data_query = json.dumps({"v": version_id}, separators=(",", ":"))

    def q(v):
        if "'" in v:
            return '"%s"' % v.replace('"', '\\"')
        return "'%s'" % v

    lines = [
        "# kn_krunker session, harvested read-only from the visible Chrome profile (CDP 9222).",
        "# Source page: https://krunker.io/?game=NY:t3bo2",
        "# Tokens rotate; the cookies carry the CF clearance and are bound to this egress IP.",
        "# CLIENT_KEY is absent on purpose: it only exists in a seek-game response.",
        "COOKIE=%s" % q(kr_cookie),
        "MATCHMAKER_COOKIE=%s" % q(mm_cookie or kr_cookie),
        "ACCESS_TOKEN=%s" % q(access),
        "VALIDATION_TOKEN=%s" % q(validation),
        "DATA_QUERY=%s" % q(data_query),
        "CLIENT_VERSION_ID=%s" % q(version_id),
        "CLIENT_BUILD=%s" % q(build),
        "EGRESS_HINT=direct",
        "",
    ]
    body = "\n".join(lines)
    tmp = OUT + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(body)
    os.chmod(tmp, 0o600)
    os.replace(tmp, OUT)
    os.chmod(OUT, 0o600)

    report = {
        "out": OUT,
        "mode": oct(os.stat(OUT).st_mode & 0o777),
        "sizes": {
            "COOKIE": len(kr_cookie),
            "MATCHMAKER_COOKIE": len(mm_cookie or kr_cookie),
            "ACCESS_TOKEN": len(access),
            "VALIDATION_TOKEN": len(validation),
            "DATA_QUERY": len(data_query),
            "CLIENT_VERSION_ID": len(version_id),
            "CLIENT_BUILD": len(build),
        },
        "cookie_names": sorted(
            {p.split("=")[0].strip() for p in kr_cookie.split(";") if "=" in p}
        ),
    }
    print(json.dumps(report, indent=1))


asyncio.run(main())
