#!/usr/bin/env python3
"""Minimal CDP client for driving the persistent visible browser profile.

Attaches to an existing page target on the local Chrome/Brave DevTools endpoint
(127.0.0.1:9222) and exposes the handful of primitives needed for the
Turnstile clearance + session capture job:

  * evaluate JS in the page
  * list frames (including OOPIF targets for Cloudflare challenge frames)
  * screenshot the viewport
  * dispatch a real mouse click at viewport coordinates

Only the already-open visible browser is used. No new headless profile, no
request forgery, no solver.
"""

from __future__ import annotations

import asyncio
import base64
import json
import urllib.request
from typing import Any

CDP_HTTP = "http://127.0.0.1:9222"


def http_json(path: str, timeout: float = 6.0) -> Any:
    with urllib.request.urlopen(f"{CDP_HTTP}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_targets() -> list[dict]:
    return http_json("/json/list")


def find_page(url_substr: str) -> dict | None:
    for t in list_targets():
        if t.get("type") == "page" and url_substr in (t.get("url") or ""):
            return t
    return None


class Session:
    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self.ws: Any = None
        self._id = 0
        self._pending: dict[int, asyncio.Future] = {}

    async def __aenter__(self) -> "Session":
        import websockets

        self.ws = await websockets.connect(self.ws_url, max_size=40_000_000)
        self._reader = asyncio.create_task(self._read_loop())
        return self

    async def __aexit__(self, *exc: Any) -> None:
        try:
            self._reader.cancel()
            await self.ws.close()
        except Exception:
            pass

    async def _read_loop(self) -> None:
        async for raw in self.ws:
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            mid = msg.get("id")
            if mid is not None and mid in self._pending:
                fut = self._pending.pop(mid)
                if not fut.done():
                    fut.set_result(msg)

    async def send(self, method: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        self._id += 1
        mid = self._id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        msg = await asyncio.wait_for(fut, timeout=timeout)
        if "error" in msg:
            raise RuntimeError(f"{method} failed: {msg['error']}")
        return msg.get("result", {})

    async def evaluate(self, expression: str, await_promise: bool = False) -> Any:
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
                "userGesture": True,
            },
            timeout=45.0,
        )
        if res.get("exceptionDetails"):
            return {"__exception__": res["exceptionDetails"].get("text", "exception")}
        return res.get("result", {}).get("value")

    async def screenshot(self, path: str) -> str:
        res = await self.send("Page.captureScreenshot", {"format": "png"}, timeout=45.0)
        data = res.get("data")
        if not data:
            raise RuntimeError("no screenshot data")
        with open(path, "wb") as fh:
            fh.write(base64.b64decode(data))
        return path

    async def mouse_click(self, x: float, y: float, button: str = "left") -> None:
        await self.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": x, "y": y, "button": "none", "buttons": 0},
        )
        await self.send(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": x, "y": y, "button": button, "clickCount": 1},
        )
        await self.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": x, "y": y, "button": button, "clickCount": 1},
        )


async def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--url-substr", default="krunker.io")
    ap.add_argument("--expr")
    ap.add_argument("--shot")
    ap.add_argument("--click")
    ap.add_argument("--settle", type=float, default=3.0)
    args = ap.parse_args()

    tgt = find_page(args.url_substr)
    if not tgt:
        print(json.dumps({"error": "page not found", "url_substr": args.url_substr}))
        return
    async with Session(tgt["webSocketDebuggerUrl"]) as s:
        if args.settle:
            await asyncio.sleep(args.settle)
        out: dict[str, Any] = {"target": tgt.get("url"), "title": tgt.get("title")}
        if args.expr:
            out["value"] = await s.evaluate(args.expr)
        if args.shot:
            out["screenshot"] = await s.screenshot(args.shot)
        if args.click:
            x, y = (float(v) for v in args.click.split(","))
            await s.mouse_click(x, y)
            out["clicked"] = [x, y]
        print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
