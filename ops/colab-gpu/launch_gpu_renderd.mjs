// Pure Node 22 CDP driver to launch kn_gpu_renderd on a live Colab GPU tab.
// Zero Python, zero npm/npx. Token is passed via KR_GPU_RENDER_TOKEN env var
// and NEVER stored in public /data/.
import http from "node:http";

const PORT = Number(process.env.COLAB_CDP_PORT || 9222);
const TOKEN = (process.env.KR_GPU_RENDER_TOKEN || "").trim();
const BASE_URL = process.env.KR_GPU_BASE_URL || "https://krunkbots.int.eli.gift";
const CMD_OVERRIDE = process.env.COLAB_CMD || "";

if (!TOKEN && !CMD_OVERRIDE) {
  console.error("KR_GPU_RENDER_TOKEN env var required");
  process.exit(1);
}

function getTargets() {
  return new Promise((resolve, reject) => {
    http.get(`http://127.0.0.1:${PORT}/json/list`, (res) => {
      let d = "";
      res.on("data", (c) => (d += c));
      res.on("end", () => resolve(JSON.parse(d)));
    }).on("error", reject);
  });
}

function cdpSend(ws, method, params, id) {
  return new Promise((resolve, reject) => {
    const onMsg = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id === id) {
        ws.removeEventListener("message", onMsg);
        if (m.error) reject(new Error(JSON.stringify(m.error)));
        else resolve(m.result);
      }
    };
    ws.addEventListener("message", onMsg);
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function typeIntoXterm(send, text) {
  for (const ch of text) {
    await send("Input.dispatchKeyEvent", { type: "char", text: ch });
  }
  await send("Input.dispatchKeyEvent", {
    type: "keyDown",
    key: "Enter",
    code: "Enter",
    windowsVirtualKeyCode: 13,
  });
  await send("Input.dispatchKeyEvent", {
    type: "keyUp",
    key: "Enter",
    code: "Enter",
    windowsVirtualKeyCode: 13,
  });
}

async function readXterm(evalJs) {
  return await evalJs(`(() => {
    function findAll(r, s, o=[]) {
      for (const e of r.querySelectorAll(s)) o.push(e);
      for (const e of r.querySelectorAll("*")) if (e.shadowRoot) findAll(e.shadowRoot, s, o);
      return o;
    }
    return findAll(document, ".xterm-rows").map(e => (e.innerText || "")).join("\\n");
  })()`);
}

async function main() {
  const targets = await getTargets();
  const t = targets.find((x) => x.type === "page" && (x.url || "").includes("colab.research.google.com"));
  if (!t) throw new Error(`No Colab tab found on CDP port ${PORT}`);
  console.log(`Using Colab tab: ${t.title} (${t.id})`);

  const ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener("open", res, { once: true });
    ws.addEventListener("error", rej, { once: true });
  });
  let id = 1;
  const send = (method, params) => cdpSend(ws, method, params, id++);
  const evalJs = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }))?.result?.value;

  const findXtermRect = async () => await evalJs(`(() => {
    function findDeep(r, s) {
      const h = r.querySelector(s);
      if (h) return h;
      for (const e of r.querySelectorAll("*")) {
        if (e.shadowRoot) { const i = findDeep(e.shadowRoot, s); if (i) return i; }
      }
      return null;
    }
    const el = findDeep(document, ".xterm-screen");
    if (!el) return null;
    const rc = el.getBoundingClientRect();
    return rc.width > 10 ? { x: rc.left + rc.width / 2, y: rc.top + rc.height / 2, w: rc.width, h: rc.height } : null;
  })()`);

  let rect = await findXtermRect();
  if (!rect) {
    await evalJs(`(() => {
      const btn = [...document.querySelectorAll("md-text-button, button, [role=button]")].find(el => (el.innerText || el.getAttribute("aria-label") || "").includes("Terminal"));
      if (btn) btn.click();
    })()`);
    for (let i = 0; i < 20; i++) {
      await new Promise((r) => setTimeout(r, 400));
      rect = await findXtermRect();
      if (rect) break;
    }
  }
  if (!rect) throw new Error("Could not find/open Colab xterm-screen");
  console.log("xterm rect:", rect);

  await send("Input.dispatchMouseEvent", { type: "mousePressed", x: rect.x, y: rect.y, button: "left", clickCount: 1 });
  await send("Input.dispatchMouseEvent", { type: "mouseReleased", x: rect.x, y: rect.y, button: "left", clickCount: 1 });
  await new Promise((r) => setTimeout(r, 400));

  const cmd = CMD_OVERRIDE ||
    `export KR_GPU_BASE_URL="${BASE_URL}" KR_GPU_RENDER_TOKEN="${TOKEN}"; curl -fsSL "${BASE_URL}/data/run_gpu_renderd.sh" | bash > /tmp/kn_gpu_renderd.log 2>&1 & echo "GPU_PID=$!"`;

  await typeIntoXterm(send, cmd);
  const waitMs = Number(process.env.COLAB_WAIT_MS || 3000);
  await new Promise((r) => setTimeout(r, waitMs));
  console.log("=== XTERM ===\n" + (await readXterm(evalJs)).slice(-2500));
  ws.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
