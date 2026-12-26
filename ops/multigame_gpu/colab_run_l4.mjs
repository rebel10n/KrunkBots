// Pure Node 22 CDP driver for running our pure-Rust+CUDA multigame-gpu trainer
// on Colab L4 (9226 au=2, NEVER touching 9222). Zero Python, zero npm/npx.
import http from "node:http";

const PORT = 9226;
const TARGET_ID = "48E384940185D98507BB8816AD4BC29E"; // au=2 L4 High-RAM
const CELL_CMD = `%%bash
set -euo pipefail
curl -fsSL https://krunkbots.int.eli.gift/data/run_multigame_l4.sh | bash
`;

function getTargets() {
  return new Promise((resolve, reject) => {
    http.get(`http://127.0.0.1:${PORT}/json/list`, (res) => {
      let d = "";
      res.on("data", (c) => (d += c));
      res.on("end", () => resolve(JSON.parse(d)));
    }).on("error", reject);
  });
}

function cdpEval(ws, expr, id) {
  return new Promise((resolve, reject) => {
    const onMsg = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id === id) {
        ws.removeEventListener("message", onMsg);
        if (m.error) reject(new Error(JSON.stringify(m.error)));
        else resolve(m.result?.result?.value);
      }
    };
    ws.addEventListener("message", onMsg);
    ws.send(JSON.stringify({ id, method: "Runtime.evaluate", params: { expression: expr, returnByValue: true, awaitPromise: true } }));
  });
}

async function main() {
  const targets = await getTargets();
  const t = targets.find((x) => x.id === TARGET_ID);
  if (!t) throw new Error(`Target ${TARGET_ID} not found on port ${PORT}`);

  const ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener("open", res, { once: true });
    ws.addEventListener("error", rej, { once: true });
  });
  let id = 1;

  // 1. Check connection and trigger Reconnect L4 if needed
  const st0 = JSON.parse(await cdpEval(ws, `(() => {
    const nb = window.colab?.global?.notebook;
    const cb = document.querySelector("colab-connect-button");
    return JSON.stringify({ connected: !!nb?.kernel?.isConnected?.(), busy: !!nb?.kernel?.isBusy?.(), cb: (cb?.shadowRoot?.textContent||"").replace(/\\s+/g," ").trim() });
  })()`, id++));
  console.log("[colab] initial state:", st0);

  if (!st0.connected) {
    const clicked = await cdpEval(ws, `(() => {
      const cb = document.querySelector("colab-connect-button");
      const btn = cb?.shadowRoot?.querySelector("#connect") || cb?.shadowRoot?.querySelector("button") || cb;
      if (btn) { btn.click(); return "clicked:" + (btn.id || btn.tagName); }
      return "no-btn";
    })()`, id++);
    console.log("[colab] reconnect click:", clicked);
    for (let i = 0; i < 36; i++) {
      await new Promise((r) => setTimeout(r, 2500));
      const st = JSON.parse(await cdpEval(ws, `(() => {
        const nb = window.colab?.global?.notebook;
        const cb = document.querySelector("colab-connect-button");
        return JSON.stringify({ connected: !!nb?.kernel?.isConnected?.(), state: nb?.kernel?.state, cb: (cb?.shadowRoot?.textContent||"").replace(/\\s+/g," ").trim().slice(0,60) });
      })()`, id++));
      console.log(`[colab] wait connect ${i + 1}:`, st);
      if (st.connected) break;
    }
  }

  // 2. Replace cell 1 text and execute
  const setRes = await cdpEval(ws, `(() => {
    const nb = window.colab.global.notebook;
    const cells = nb.getCells();
    const cell = cells[cells.length - 1];
    cell.setText(${JSON.stringify(CELL_CMD)});
    if (typeof cell.manualExecute === "function") {
      cell.manualExecute();
      return "cell.manualExecute";
    }
    const rb = (cell.getElement ? cell.getElement() : cell.element)?.querySelector("colab-run-button");
    const btn = rb?.shadowRoot?.querySelector("button") || rb;
    if (btn) { btn.click(); return "run-button.click"; }
    return "no-exec";
  })()`, id++);
  console.log("[colab] launch:", setRes);

  // 3. Poll cell output until done (also checks edge /ckpt/list!)
  let lastLen = 0;
  for (let i = 0; i < 120; i++) {
    await new Promise((r) => setTimeout(r, 5000));
    const rawPoll = await cdpEval(ws, `(() => {
      try {
        const nb = window.colab?.global?.notebook;
        const cell = nb?.getCells?.().slice(-1)[0];
        let text = "";
        try {
          const oa = cell?.outputArea;
          if (oa?.getOutputs) {
            for (const o of oa.getOutputs()) {
              const t = o?.data?.text || o?.text;
              if (t) text += Array.isArray(t) ? t.join("") : String(t);
            }
          }
        } catch {}
        try {
          const el = cell?.getElement ? cell.getElement() : cell?.element;
          const dt = el?.innerText || "";
          if (dt.length > text.length) text = dt;
        } catch {}
        const busy = !!nb?.kernel?.isBusy?.();
        const running = !!cell?.isRunning?.();
        return JSON.stringify({ busy, running, outLen: text.length, tail: text.slice(-1800), hasDone: text.includes("MULTIGAME_SF_V1_L4_DONE"), hasErr: text.includes("CalledProcessError") || text.includes("[ERROR]") });
      } catch (e) {
        return JSON.stringify({ busy: true, running: true, outLen: 0, tail: String(e), hasDone: false, hasErr: false });
      }
    })()`, id++);
    const poll = JSON.parse(rawPoll || '{"busy":true,"running":true,"outLen":0,"tail":""}');
    if (poll.outLen !== lastLen || i % 3 === 0) {
      lastLen = poll.outLen;
      console.log(`[colab poll ${i + 1}] busy=${poll.busy} running=${poll.running} len=${poll.outLen}`);
      console.log(poll.tail);
    }
    if (poll.hasDone) {
      console.log("[colab] SUCCESS: MULTIGAME_SF_V1_L4_DONE");
      ws.close();
      process.exit(0);
    }
    if (poll.hasErr && !poll.busy && !poll.running) {
      console.log("[colab] FAILED");
      ws.close();
      process.exit(1);
    }
    if (!poll.busy && !poll.running && i > 6 && poll.outLen > 20) {
      console.log("[colab] cell stopped running without DONE marker");
      ws.close();
      process.exit(1);
    }
  }
  console.log("[colab] timed out waiting for L4 run");
  ws.close();
  process.exit(1);
}

main().catch((e) => {
  console.error("[FATAL]", e);
  process.exit(1);
});
