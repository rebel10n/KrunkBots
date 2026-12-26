#!/usr/bin/env bash
# Launch a Google Colab notebook via Chrome DevTools Protocol (CDP):
#   Usage: colab_launch.sh <FILE_ID> <CDP_PORT> [TIMEOUT_SEC]
# Opens https://colab.research.google.com/drive/<FILE_ID>, sets Runtime -> Change
# runtime type -> GPU, runs all cells, handles "Run anyway" if prompted, and logs
# visible cell output proving a GPU runtime connected and training began.
# Plain ASCII only. Never types credentials or bypasses any auth/CAPTCHA gate.

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <FILE_ID> <CDP_PORT> [TIMEOUT_SEC]" >&2
  exit 2
fi

FILE_ID="$1"
CDP_PORT="$2"
TIMEOUT_SEC="${3:-${COLAB_LAUNCH_TIMEOUT_SEC:-180}}"
GPU_PREF="${COLAB_GPU_TYPE:-}"

exec python3 - "$FILE_ID" "$CDP_PORT" "$TIMEOUT_SEC" "$GPU_PREF" <<'PY'
import asyncio
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import websockets

FILE_ID = sys.argv[1].strip()
CDP_PORT = int(sys.argv[2])
TIMEOUT_SEC = float(sys.argv[3])
GPU_PREF = sys.argv[4].strip()
TARGET_URL = f"https://colab.research.google.com/drive/{FILE_ID}"
CDP_BASE = f"http://127.0.0.1:{CDP_PORT}"


def http_json(path: str, method: str = "GET"):
    req = urllib.request.Request(CDP_BASE + path, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def open_or_select_target() -> str:
    tabs = http_json("/json/list")
    for t in tabs:
        if t.get("type") == "page" and FILE_ID in (t.get("url") or ""):
            print(f"[cdp] reusing existing tab id={t.get('id')} url={t.get('url')}", flush=True)
            return t["webSocketDebuggerUrl"]
    enc = urllib.parse.quote(TARGET_URL, safe=":/?&=%-_.")
    for method in ("PUT", "GET"):
        try:
            created = http_json(f"/json/new?{enc}", method=method)
            if isinstance(created, dict) and created.get("webSocketDebuggerUrl"):
                print(f"[cdp] opened new tab id={created.get('id')} url={TARGET_URL}", flush=True)
                return created["webSocketDebuggerUrl"]
        except Exception:
            pass
    for t in tabs:
        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
            print(f"[cdp] navigating existing tab id={t.get('id')} -> {TARGET_URL}", flush=True)
            return t["webSocketDebuggerUrl"]
    raise RuntimeError(f"No usable Chrome page target found on {CDP_BASE}")


class CDPClient:
    def __init__(self, ws):
        self.ws = ws
        self._id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self.contexts: dict[int, dict] = {}
        self._reader_task = asyncio.create_task(self._reader())

    async def _reader(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(str(msg["error"])))
                        else:
                            fut.set_result(msg.get("result", {}))
                else:
                    method = msg.get("method")
                    params = msg.get("params", {})
                    if method == "Runtime.executionContextCreated":
                        ctx = params.get("context", {})
                        if "id" in ctx:
                            self.contexts[ctx["id"]] = ctx
                    elif method == "Runtime.executionContextDestroyed":
                        cid = params.get("executionContextId")
                        self.contexts.pop(cid, None)
                    elif method == "Runtime.executionContextsCleared":
                        self.contexts.clear()
        except Exception:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RuntimeError("CDP websocket closed"))
            self._pending.clear()

    async def send(self, method: str, params: dict | None = None, timeout: float = 20.0):
        self._id += 1
        cid = self._id
        fut = asyncio.get_running_loop().create_future()
        self._pending[cid] = fut
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        return await asyncio.wait_for(fut, timeout=timeout)

    async def eval_js(self, expr: str, context_id: int | None = None, timeout: float = 15.0):
        params = {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": True,
        }
        if context_id is not None:
            params["contextId"] = context_id
        res = await self.send("Runtime.evaluate", params, timeout=timeout)
        if "exceptionDetails" in res:
            return None
        return res.get("result", {}).get("value")

    async def close(self):
        self._reader_task.cancel()


DEEP_HELPERS = r"""
function queryAllDeep(root, selector, out) {
  out = out || [];
  if (!root) return out;
  try {
    if (root.querySelectorAll) {
      for (const el of root.querySelectorAll(selector)) out.push(el);
    }
  } catch (e) {}
  const kids = root.querySelectorAll ? root.querySelectorAll('*') : [];
  for (const el of kids) {
    if (el.shadowRoot) queryAllDeep(el.shadowRoot, selector, out);
  }
  return out;
}
function isVisible(el) {
  if (!el) return false;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return false;
  const cs = window.getComputedStyle(el);
  return cs && cs.visibility !== 'hidden' && cs.display !== 'none' && cs.opacity !== '0';
}
function clickByText(patterns, selectors) {
  const els = queryAllDeep(document, selectors || 'button, [role="menuitem"], [role="button"], mwc-button, md-text-button, md-filled-button, paper-button, div.goog-menuitem, label, [role="radio"]');
  for (const pat of patterns) {
    const rx = new RegExp(pat, 'i');
    for (const el of els) {
      if (!isVisible(el)) continue;
      const txt = (el.innerText || el.textContent || el.getAttribute('aria-label') || '').trim();
      if (!txt || txt.length > 120) continue;
      if (rx.test(txt)) {
        const disabled = el.disabled || el.getAttribute('aria-disabled') === 'true' || (el.className && String(el.className).includes('disabled'));
        if (disabled) return {clicked: false, disabled: true, text: txt};
        el.click();
        return {clicked: true, disabled: false, text: txt};
      }
    }
  }
  return {clicked: false, disabled: false, text: ''};
}
"""


async def collect_outputs(cdp: CDPClient) -> list[str]:
    texts = []
    # Main document visible cell outputs
    main_out = await cdp.eval_js(
        DEEP_HELPERS
        + r"""
        (() => {
          const chunks = [];
          const sels = ['colab-static-output-renderer', '.output_text', '.output_subarea', 'pre'];
          for (const el of queryAllDeep(document, sels.join(','))) {
            const t = (el.innerText || el.textContent || '').trim();
            if (t && t.length > 2) chunks.push(t);
          }
          return chunks;
        })()
        """
    )
    if isinstance(main_out, list):
        texts.extend(main_out)

    # Output iframes (Colab renders cell outputs in sandboxed output frames)
    for cid, ctx in list(cdp.contexts.items()):
        origin = ctx.get("origin", "")
        if "colab" not in origin and "googleusercontent" not in origin and origin != "null":
            continue
        try:
            val = await cdp.eval_js(
                "(() => (document.body ? (document.body.innerText || '').trim() : ''))()",
                context_id=cid,
                timeout=3.0,
            )
            if isinstance(val, str) and val.strip():
                texts.append(val.strip())
        except Exception:
            pass
    return texts


async def main() -> int:
    ws_url = open_or_select_target()
    print(f"[colab_launch] connecting file_id={FILE_ID} cdp_port={CDP_PORT}", flush=True)
    async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
        cdp = CDPClient(ws)
        try:
            await cdp.send("Page.enable")
            await cdp.send("Runtime.enable")
            cur_url = await cdp.eval_js("window.location.href") or ""
            if FILE_ID not in cur_url:
                await cdp.send("Page.navigate", {"url": TARGET_URL})

            # Wait for Colab UI
            deadline = time.monotonic() + min(60.0, TIMEOUT_SEC)
            ui_ready = False
            while time.monotonic() < deadline:
                cur_url = await cdp.eval_js("window.location.href") or ""
                if "accounts.google.com" in cur_url:
                    print(f"[colab_launch] BLOCKED auth redirect: {cur_url}", flush=True)
                    return 3
                ready = await cdp.eval_js(
                    DEEP_HELPERS
                    + r"""
                    (() => {
                      const rt = document.querySelector('#runtime-menu-button') || queryAllDeep(document, '[id="runtime-menu-button"]')[0];
                      const cells = queryAllDeep(document, 'colab-run-button, .cell');
                      return Boolean(rt || cells.length > 0);
                    })()
                    """
                )
                if ready:
                    ui_ready = True
                    break
                await asyncio.sleep(1.0)

            if not ui_ready:
                print(f"[colab_launch] ERROR Colab UI did not load in time url={cur_url}", flush=True)
                return 1
            print(f"[colab_launch] Colab UI ready url={cur_url}", flush=True)

            # Set Runtime -> Change runtime type -> GPU
            rt_click = await cdp.eval_js(
                DEEP_HELPERS
                + r"""
                (() => {
                  const btn = document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0];
                  if (btn) { btn.click(); return {clicked: true, text: 'Runtime'}; }
                  return clickByText(['^Runtime$']);
                })()
                """
            )
            print(f"[colab_launch] open Runtime menu -> {rt_click}", flush=True)
            await asyncio.sleep(0.8)

            chg = await cdp.eval_js(DEEP_HELPERS + "clickByText(['Change runtime type'])")
            print(f"[colab_launch] click Change runtime type -> {chg}", flush=True)
            await asyncio.sleep(1.2)

            gpu_patterns = [f"^{re.escape(GPU_PREF)}"] if GPU_PREF else []
            gpu_patterns.extend(["T4 GPU", "L4 GPU", "A100 GPU", "\\bGPU\\b"])
            gpu_pick = await cdp.eval_js(
                DEEP_HELPERS
                + f"clickByText({json.dumps(gpu_patterns)}, 'md-radio, mwc-radio, [role=\"radio\"], label, button, option')"
            )
            print(f"[colab_launch] select GPU -> {gpu_pick}", flush=True)
            await asyncio.sleep(0.6)

            save_res = await cdp.eval_js(
                DEEP_HELPERS + "clickByText(['^Save$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')"
            )
            print(f"[colab_launch] save runtime dialog -> {save_res}", flush=True)
            await asyncio.sleep(1.5)

            # Runtime -> Run all
            await cdp.eval_js(
                DEEP_HELPERS
                + r"""
                (() => {
                  const btn = document.querySelector('#runtime-menu-button') || queryAllDeep(document, '#runtime-menu-button')[0];
                  if (btn) btn.click();
                })()
                """
            )
            await asyncio.sleep(0.8)
            run_all = await cdp.eval_js(DEEP_HELPERS + "clickByText(['^Run all$'])")
            print(f"[colab_launch] Runtime -> Run all -> {run_all}", flush=True)
            if isinstance(run_all, dict) and run_all.get("disabled"):
                print("[colab_launch] ERROR 'Run all' is disabled in Colab UI", flush=True)
                return 4
            if not (isinstance(run_all, dict) and run_all.get("clicked")):
                # Fallback: Ctrl+F9
                await cdp.send("Input.dispatchKeyEvent", {"type": "keyDown", "modifiers": 2, "key": "F9", "code": "F9", "windowsVirtualKeyCode": 120})
                await cdp.send("Input.dispatchKeyEvent", {"type": "keyUp", "modifiers": 2, "key": "F9", "code": "F9", "windowsVirtualKeyCode": 120})
                print("[colab_launch] sent Ctrl+F9 fallback", flush=True)

            # Poll for Run anyway modal, GPU connection, and training start
            gpu_rx = re.compile(r"(cuda\s+True|device=cuda|gpu=(Tesla|NVIDIA|A100|L4|T4|H100|V100)|\[hw\]\s+torch=.*cuda=True)", re.I)
            train_rx = re.compile(r"(\[round\s+\d+\]|LAUNCHING\s+\d+\s+parallel\s+workers|START\s+tag=|\[session\]\s+workers=|\[data\]\s+fetched|trainer\.py)", re.I)
            block_rx = re.compile(r"(Too many sessions|cannot connect to GPU backend|shared for writing with more than one user|verify you are human|captcha)", re.I)

            seen_lines: set[str] = set()
            gpu_seen = False
            train_seen = False
            poll_end = time.monotonic() + TIMEOUT_SEC

            while time.monotonic() < poll_end:
                # Dismiss "Run anyway" warning modal if present
                anyway = await cdp.eval_js(
                    DEEP_HELPERS + "clickByText(['^Run anyway$'], 'button, md-text-button, md-filled-button, mwc-button, paper-button')"
                )
                if isinstance(anyway, dict) and anyway.get("clicked"):
                    print("[colab_launch] dismissed warning dialog -> Run anyway", flush=True)

                # Check for blocking dialog text
                dialog_txt = await cdp.eval_js(
                    DEEP_HELPERS
                    + r"""
                    (() => {
                      const ds = queryAllDeep(document, 'mwc-dialog[open], md-dialog[open], [role="dialog"], [role="alertdialog"]');
                      return ds.map(d => (d.innerText || '').trim()).filter(Boolean).join('\n');
                    })()
                    """
                )
                if isinstance(dialog_txt, str) and dialog_txt and block_rx.search(dialog_txt):
                    print(f"[colab_launch] BLOCKED dialog: {dialog_txt[:300]}", flush=True)
                    return 5

                outputs = await collect_outputs(cdp)
                for blob in outputs:
                    for line in blob.splitlines():
                        s = line.strip()
                        if not s or s in seen_lines:
                            continue
                        seen_lines.add(s)
                        if any(k in s for k in ("[session]", "[worker", "[hw]", "[bootstrap]", "[data]", "[round", "[ckpt", "Ready: torch", "cuda", "epoch", "loss")):
                            print(f"[output] {s}", flush=True)
                        if gpu_rx.search(s):
                            gpu_seen = True
                        if train_rx.search(s):
                            train_seen = True

                if gpu_seen and train_seen:
                    print(f"[colab_launch] SUCCESS gpu_connected={gpu_seen} training_started={train_seen}", flush=True)
                    return 0

                await asyncio.sleep(3.0)

            print(f"[colab_launch] TIMEOUT after {TIMEOUT_SEC}s gpu_connected={gpu_seen} training_started={train_seen}", flush=True)
            return 1
        finally:
            await cdp.close()


sys.exit(asyncio.run(main()))
PY
