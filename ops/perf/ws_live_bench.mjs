#!/usr/bin/env node
// Real live /ws/live throughput, frame size, rate, and latency profiler.
// Plain Node.js (uses built-in WebSocket on Node 22+, no npm dependencies).

const rawArgs = process.argv.slice(2);
let insecure = false;
const positional = [];
for (const a of rawArgs) {
  if (a === "--insecure") insecure = true;
  else positional.push(a);
}

const URL = positional[0] || "wss://krunkbots.int.eli.gift/ws/live";
const DURATION_MS = Number(positional[1] || 10000);
const CONNECT_TIMEOUT_MS = 10000;
const IDLE_TIMEOUT_MS = Math.max(5000, Math.min(10000, DURATION_MS));

if (insecure) {
  process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
}

const stats = {
  url: URL,
  duration_ms: DURATION_MS,
  connect_ms: 0,
  total_msgs: 0,
  total_bytes: 0,
  bots_msgs: 0,
  bots_bytes: 0,
  batch_msgs: 0,
  batch_bytes: 0,
  tick_msgs: 0,
  tick_bytes: 0,
  total_ticks_delivered: 0,
  unique_matches: new Set(),
  ticks_per_match: new Map(),
  bytes_per_match: new Map(),
  msg_sizes: [],
  inter_msg_ms: [],
  tick_ages_ms: [],
  parse_ms_samples: [],
  field_bytes: {
    peers: 0,
    leaderboard: 0,
    chat: 0,
    events: 0,
    raw_frames: 0,
    human_proof: 0,
    other: 0,
  },
  sample_tick: null,
  sample_bots_bytes: 0,
  unchanged_chat_ticks: 0,
  total_chat_ticks: 0,
  unchanged_lb_ticks: 0,
  total_lb_ticks: 0,
};

const lastChatByMatch = new Map();
const lastLbByMatch = new Map();

function pct(arr, p) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.floor((p / 100) * s.length));
  return s[idx];
}

function arrMin(arr) {
  if (!arr.length) return 0;
  let m = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] < m) m = arr[i];
  return m;
}

function arrMax(arr) {
  if (!arr.length) return 0;
  let m = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  return m;
}

function accountTick(matchId, tick, approxBytes) {
  stats.total_ticks_delivered++;
  stats.unique_matches.add(matchId);
  stats.ticks_per_match.set(matchId, (stats.ticks_per_match.get(matchId) || 0) + 1);
  stats.bytes_per_match.set(matchId, (stats.bytes_per_match.get(matchId) || 0) + approxBytes);

  if (!stats.sample_tick) {
    stats.sample_tick = { match_id: matchId, bytes: approxBytes, keys: Object.keys(tick), tick };
  }
  if (typeof tick.t_ms === "number" && tick.t_ms > 1e12) {
    // Note: devbox/edge clock may be in 2026-12-25; measure Date.now() - t_ms
    stats.tick_ages_ms.push(Date.now() - tick.t_ms);
  }

  let accounted = 0;
  for (const k of ["peers", "leaderboard", "chat", "events", "raw_frames", "human_proof"]) {
    if (tick[k] !== undefined) {
      const sz = Buffer.byteLength(JSON.stringify(tick[k]));
      stats.field_bytes[k] += sz;
      accounted += sz;
    }
  }
  stats.field_bytes.other += Math.max(0, approxBytes - accounted);

  if (tick.chat !== undefined) {
    stats.total_chat_ticks++;
    const cs = JSON.stringify(tick.chat);
    if (lastChatByMatch.get(matchId) === cs) stats.unchanged_chat_ticks++;
    lastChatByMatch.set(matchId, cs);
  }
  if (tick.leaderboard !== undefined) {
    stats.total_lb_ticks++;
    const ls = JSON.stringify(tick.leaderboard);
    if (lastLbByMatch.get(matchId) === ls) stats.unchanged_lb_ticks++;
    lastLbByMatch.set(matchId, ls);
  }
}

const tStart = performance.now();
let tOpen = 0;
let lastMsgAt = 0;
let durationTimer = null;
let idleTimer = null;
let timedOutReason = null;

const ws = new WebSocket(URL);

function clearTimers() {
  if (connectTimer) { clearTimeout(connectTimer); connectTimer = null; }
  if (durationTimer) { clearTimeout(durationTimer); durationTimer = null; }
  if (idleTimer) { clearTimeout(idleTimer); idleTimer = null; }
}

function resetIdleTimer() {
  if (idleTimer) clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    timedOutReason = `idle timeout after ${IDLE_TIMEOUT_MS}ms`;
    console.error("WS timeout:", timedOutReason);
    try { ws.close(); } catch {}
  }, IDLE_TIMEOUT_MS);
}

let connectTimer = setTimeout(() => {
  timedOutReason = `connect timeout after ${CONNECT_TIMEOUT_MS}ms`;
  console.error("WS timeout:", timedOutReason);
  try { ws.close(); } catch {}
  process.exit(1);
}, CONNECT_TIMEOUT_MS);

ws.addEventListener("open", () => {
  if (connectTimer) { clearTimeout(connectTimer); connectTimer = null; }
  tOpen = performance.now();
  stats.connect_ms = Number((tOpen - tStart).toFixed(2));
  lastMsgAt = tOpen;
  resetIdleTimer();
  durationTimer = setTimeout(() => {
    try { ws.close(); } catch {}
  }, DURATION_MS);
});

ws.addEventListener("message", (ev) => {
  resetIdleTimer();
  const now = performance.now();
  const data = typeof ev.data === "string" ? ev.data : Buffer.from(ev.data).toString("utf8");
  const byteLen = Buffer.byteLength(data, "utf8");
  stats.total_msgs++;
  stats.total_bytes += byteLen;
  stats.msg_sizes.push(byteLen);
  if (lastMsgAt > 0) stats.inter_msg_ms.push(now - lastMsgAt);
  lastMsgAt = now;

  const p0 = performance.now();
  let msg;
  try {
    msg = JSON.parse(data);
  } catch {
    return;
  }
  stats.parse_ms_samples.push(performance.now() - p0);

  if (msg.type === "bots") {
    stats.bots_msgs++;
    stats.bots_bytes += byteLen;
    stats.sample_bots_bytes = byteLen;
  } else if (msg.type === "batch" && Array.isArray(msg.ticks)) {
    stats.batch_msgs++;
    stats.batch_bytes += byteLen;
    const perItem = msg.ticks.length > 0 ? byteLen / msg.ticks.length : 0;
    for (const item of msg.ticks) {
      if (item && item.match_id && item.tick) {
        accountTick(item.match_id, item.tick, Math.round(perItem));
      }
    }
  } else if (msg.type === "tick" && msg.match_id && msg.tick) {
    stats.tick_msgs++;
    stats.tick_bytes += byteLen;
    accountTick(msg.match_id, msg.tick, byteLen);
  }
});

ws.addEventListener("error", (err) => {
  clearTimers();
  console.error("WS error:", err.message || err);
  process.exit(1);
});

ws.addEventListener("close", () => {
  clearTimers();
  const elapsedSec = Math.max(0.001, (performance.now() - (tOpen || tStart)) / 1000);
  const perMatch = {};
  for (const [m, c] of stats.ticks_per_match.entries()) {
    perMatch[m] = {
      ticks: c,
      hz: Number((c / elapsedSec).toFixed(2)),
      bytes: stats.bytes_per_match.get(m) || 0,
      avg_tick_bytes: Math.round((stats.bytes_per_match.get(m) || 0) / Math.max(1, c)),
    };
  }
  const report = {
    url: stats.url,
    elapsed_sec: Number(elapsedSec.toFixed(2)),
    connect_ms: stats.connect_ms,
    total_msgs: stats.total_msgs,
    msgs_per_sec: Number((stats.total_msgs / elapsedSec).toFixed(2)),
    total_bytes: stats.total_bytes,
    bytes_per_sec: Math.round(stats.total_bytes / elapsedSec),
    kbps: Number(((stats.total_bytes * 8) / 1000 / elapsedSec).toFixed(2)),
    breakdown: {
      bots_msgs: stats.bots_msgs,
      bots_bytes: stats.bots_bytes,
      batch_msgs: stats.batch_msgs,
      batch_bytes: stats.batch_bytes,
      tick_msgs: stats.tick_msgs,
      tick_bytes: stats.tick_bytes,
    },
    total_ticks_delivered: stats.total_ticks_delivered,
    ticks_per_sec: Number((stats.total_ticks_delivered / elapsedSec).toFixed(2)),
    active_matches: stats.unique_matches.size,
    msg_size_bytes: {
      min: arrMin(stats.msg_sizes),
      p50: Math.round(pct(stats.msg_sizes, 50)),
      p95: Math.round(pct(stats.msg_sizes, 95)),
      max: arrMax(stats.msg_sizes),
    },
    inter_msg_ms: {
      p50: Number(pct(stats.inter_msg_ms, 50).toFixed(2)),
      p95: Number(pct(stats.inter_msg_ms, 95).toFixed(2)),
      max: Number(arrMax(stats.inter_msg_ms).toFixed(2)),
    },
    json_parse_ms: {
      p50: Number(pct(stats.parse_ms_samples, 50).toFixed(3)),
      p95: Number(pct(stats.parse_ms_samples, 95).toFixed(3)),
      max: Number(arrMax(stats.parse_ms_samples).toFixed(3)),
    },
    tick_age_ms: {
      p50: Math.round(pct(stats.tick_ages_ms, 50)),
      p95: Math.round(pct(stats.tick_ages_ms, 95)),
      max: arrMax(stats.tick_ages_ms),
    },
    timed_out: timedOutReason,
    field_bytes: stats.field_bytes,
    redundancy: {
      total_chat_ticks: stats.total_chat_ticks,
      unchanged_chat_ticks: stats.unchanged_chat_ticks,
      total_lb_ticks: stats.total_lb_ticks,
      unchanged_lb_ticks: stats.unchanged_lb_ticks,
    },
    per_match: perMatch,
    sample_tick_keys: stats.sample_tick ? stats.sample_tick.keys : [],
    sample_tick_bytes: stats.sample_tick ? stats.sample_tick.bytes : 0,
    sample_tick: stats.sample_tick ? stats.sample_tick.tick : null,
  };
  console.log(JSON.stringify(report, null, 2));
});
