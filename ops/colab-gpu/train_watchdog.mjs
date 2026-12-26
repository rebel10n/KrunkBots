// Pure Node 22 24/7 Colab training watchdog. Zero Python, zero npm/npx.
// Checks CDP ports 9222 and 9226; for every authenticated Colab tab whose
// runtime terminal is reachable, verifies `kr-train` is running and restarts it
// inside a resilient `while true` loop if it ever stops.
import http from "node:http";

const PORTS = [9222, 9226];
const DATA_URL = "https://krunkbots.int.eli.gift/data/";
const CKPT_URL = "https://krunkbots.int.eli.gift/ckpt";

function getTargets(port) {
  return new Promise((resolve) => {
    const req = http.get(`http://127.0.0.1:${port}/json/list`, { timeout: 2000 }, (res) => {
      let d = "";
      res.on("data", (c) => (d += c));
      res.on("end", () => {
        try { resolve(JSON.parse(d)); } catch { resolve([]); }
      });
    });
    req.on("error", () => resolve([]));
    req.on("timeout", () => { req.destroy(); resolve([]); });
  });
}

async function checkTab(port, t) {
  const ws = new WebSocket(t.webSocketDebuggerUrl);
  try {
    await new Promise((res, rej) => {
      const timer = setTimeout(() => rej(new Error("ws timeout")), 3000);
      ws.addEventListener("open", () => { clearTimeout(timer); res(); }, { once: true });
      ws.addEventListener("error", (e) => { clearTimeout(timer); rej(e); }, { once: true });
    });
    let id = 1;
    const evalJs = (expression) => new Promise((resolve) => {
      const my = id++;
      const timer = setTimeout(() => resolve(null), 4000);
      const onMsg = (ev) => {
        const m = JSON.parse(ev.data);
        if (m.id === my) {
          clearTimeout(timer);
          ws.removeEventListener("message", onMsg);
          resolve(m.result?.result?.value ?? null);
        }
      };
      ws.addEventListener("message", onMsg);
      ws.send(JSON.stringify({ id: my, method: "Runtime.evaluate", params: { expression, returnByValue: true } }));
    });

    const hasCt = await evalJs(`!!document.querySelector("colab-xterm-terminal")`);
    if (!hasCt) {
      await evalJs(`(() => { const b = [...document.querySelectorAll("md-text-button, button")].find(e => (e.innerText || "").includes("Terminal")); if (b) b.click(); })()`);
      await new Promise((r) => setTimeout(r, 2500));
    }
    const hasCt2 = await evalJs(`!!document.querySelector("colab-xterm-terminal")`);
    if (!hasCt2) {
      console.log(`[watchdog] port=${port} ${t.id}: no xterm terminal available`);
      return;
    }

    // Verify GPU via nvidia-smi and gpu= tail from /tmp/kr_train.log before claiming alive or starting.
    // Never swallow kr-train failures with `|| true` or retry blindly on missing GPU / CPU fallback.
    const sh = [
      `P=WD_STATE`,
      `GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | tr -d '\\r')"`,
      `LOG_GPU="$(tail -n 200 /tmp/kr_train.log 2>/dev/null | grep -oE 'gpu=[^[:space:],]+' | tail -n1)"`,
      `if [ -z "$GPU_NAME" ]; then echo "\${P}=no_gpu"`,
      `elif pgrep -x kr-train >/dev/null; then if printf '%s' "$LOG_GPU" | grep -qiE '^gpu=(cpu|none|false|0|no)$'; then echo "\${P}=cpu_fallback"; else echo "\${P}=cuda_ok"; fi`,
      `else if printf '%s' "$LOG_GPU" | grep -qiE '^gpu=(cpu|none|false|0|no)$'; then echo "[watchdog] cleared stale cpu fallback log" > /tmp/kr_train.log; fi; echo "\${P}=restarted"; nohup bash -c 'export KRUNKBOTS_DATA_URL="${DATA_URL}" KRUNKBOTS_CKPT_URL="${CKPT_URL}" KRUNKBOTS_WORKERS=5 KRUNKBOTS_WORKER_INDEX=0 KRUNKBOTS_CONTINUOUS=1 KRUNKBOTS_MAX_ROUNDS=0 LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu"; while true; do if [ -z "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1)" ]; then echo "[watchdog] no_gpu detected; refusing to run" >> /tmp/kr_train.log; exit 1; fi; curl -fSL "${DATA_URL}kr-train" -o /tmp/kr-train.new && mv -f /tmp/kr-train.new /tmp/kr-train && chmod +x /tmp/kr-train || { echo "[watchdog] curl failed; aborting retry" >> /tmp/kr_train.log; exit 1; }; stdbuf -oL -eL /tmp/kr-train >> /tmp/kr_train.log 2>&1; rc=$?; if [ "$rc" -ne 0 ]; then echo "[watchdog] kr-train exited rc=$rc; aborting retry" >> /tmp/kr_train.log; exit "$rc"; fi; sleep 3; done' >/dev/null 2>&1 & fi`,
    ].join("; ") + "\n";
    await evalJs(`document.querySelector("colab-xterm-terminal")?.runCommand(${JSON.stringify(sh)})`);
    await new Promise((r) => setTimeout(r, 1200));
    const txt = await evalJs(`(() => {
      function f(r,s,o=[]){ for(const e of r.querySelectorAll(s))o.push(e); for(const e of r.querySelectorAll("*"))if(e.shadowRoot)f(e.shadowRoot,s,o); return o; }
      return f(document,".xterm-rows").map(e=>e.innerText||"").join("\\n");
    })()`) || "";
    const matches = [...txt.matchAll(/^WD_STATE=(cuda_ok|cpu_fallback|no_gpu|restarted)\b/gm)];
    const rawState = matches.length ? matches[matches.length - 1][1] : "unknown";
    let state;
    if (rawState === "cuda_ok") {
      state = "cuda_ok (alive)";
    } else if (rawState === "cpu_fallback") {
      state = "cpu_fallback (refusing alive)";
    } else if (rawState === "no_gpu") {
      state = "no_gpu (refusing alive)";
    } else if (rawState === "restarted") {
      state = "restarted (cuda)";
    } else {
      state = "unknown (not confirmed alive)";
    }
    console.log(`[watchdog] port=${port} ${t.title}: ${state}`);
  } finally {
    try { ws.close(); } catch {}
  }
}

async function main() {
  for (const port of PORTS) {
    const targets = await getTargets(port);
    const colabs = targets.filter((x) => x.type === "page" && (x.url || "").includes("colab.research.google.com"));
    if (colabs.length === 0) {
      console.log(`[watchdog] port=${port}: 0 colab tabs`);
      continue;
    }
    for (const t of colabs) {
      try { await checkTab(port, t); } catch (e) { console.log(`[watchdog] port=${port} ${t.id} err: ${e.message}`); }
    }
  }
}

main();
