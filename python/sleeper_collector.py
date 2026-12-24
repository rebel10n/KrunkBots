#!/usr/bin/env python3
"""Lobby-agnostic Krunker sleeper capture collector and shard verifier.

Connects to any configured Krunker/KrunkRust endpoint (default: loopback only),
completes the WebSocket handshake, runs a human-plausible session policy with
no aim assist or wallhack, records raw per-tick state for every player in the
lobby into a hardened v2 JSONL shard, and optionally verifies the shard through
`python/compile_dataset.py`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode, urlparse

from sleeper_behavior import ActionCommand, SleeperBehavior
from sleeper_config import SleeperConfig, load_config
from sleeper_shard import HardenedShardWriter, sha256_file
from sleeper_wire import (
    ADD_PLAYERS_STRIDE,
    UPDATE_PLAYERS_STRIDE,
    AhNumEncoder,
    WsClient,
    decode_s2c,
    encode_c2s,
)


COMPILER_PYTHON = "/home/dev/.venvs/krunkbots/bin/python"
COMPILE_SCRIPT = Path(__file__).resolve().parent / "compile_dataset.py"


@dataclass
class TrackedPlayer:
    sid: int
    socket_id: str = ""
    name: str = ""
    class_index: int = 0
    team: int = 0
    health: int = 100
    max_health: int = 100
    is_bot_wire: Optional[bool] = None
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    on_ground: bool = True
    did_jump: bool = False
    crouch_val: float = 0.0
    slide_timer: float = 0.0
    aim_val: float = 1.0
    weapon: int = 0
    score: int = 0
    kills: int = 0
    deaths: int = 0
    has_k_state: bool = False
    has_l_state: bool = False
    last_seen_ms: int = 0
    input_seq: int = 0


@dataclass
class LabelTable:
    mode: str
    bot_sids: Set[int] = field(default_factory=set)
    human_sids: Set[int] = field(default_factory=set)
    has_server_table: bool = False

    @classmethod
    def from_config(cls, cfg: SleeperConfig) -> "LabelTable":
        bot_sids = set(cfg.label.known_bot_sids)
        human_sids = set(cfg.label.known_human_sids)
        has_table = bool(bot_sids or human_sids)
        if cfg.label.server_bot_table_path:
            p = Path(cfg.label.server_bot_table_path)
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                for s in data.get("bot_sids") or []:
                    bot_sids.add(int(s))
                for s in data.get("human_sids") or []:
                    human_sids.add(int(s))
                has_table = True
        return cls(
            mode=cfg.label.mode,
            bot_sids=bot_sids,
            human_sids=human_sids,
            has_server_table=has_table,
        )

    def resolve(self, p: TrackedPlayer, self_sid: Optional[int]) -> Tuple[str, bool, str]:
        """Return (label, is_human, label_source). Never guess HUMAN from behavior."""
        if self_sid is not None and p.sid == self_sid:
            return ("SLEEPER_BOT", False, "self_agent")
        if self.mode != "server_state":
            return ("UNKNOWN", False, "label_mode_unknown")
        if p.sid in self.bot_sids:
            return ("BOT", False, "server_bot_table")
        if p.sid in self.human_sids:
            return ("HUMAN", True, "server_bot_table")
        # replication.rs:290 hardcodes slot[44] = false for every player.
        # Only trust slot[44] when it is True (explicit bot flag) or when a
        # separate server table proves which non-bot SIDs are human.
        if p.is_bot_wire is True:
            return ("BOT", False, "wire_add_is_bot_true")
        return ("UNKNOWN", False, "unproven_wire_is_bot_false")


def _http_get_json(
    url: str,
    timeout_s: float,
    proxy_url: Optional[str] = None,
    x_forwarded_for: Optional[str] = None,
) -> Any:
    headers = {"Accept": "application/json"}
    if x_forwarded_for is not None:
        if "\r" in x_forwarded_for or "\n" in x_forwarded_for:
            raise ValueError("x_forwarded_for must not contain CR or LF")
        headers["X-Forwarded-For"] = x_forwarded_for
    req = urllib.request.Request(url, headers=headers)
    if proxy_url:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
        with opener.open(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_game_id(cfg: SleeperConfig) -> str:
    if cfg.target.game_id:
        return cfg.target.game_id
    base = cfg.target.http_base.rstrip("/")
    parsed = urlparse(cfg.target.ws_url)
    host = parsed.hostname or "127.0.0.1"
    try:
        data = _http_get_json(
            f"{base}/game-list?hostname={host}",
            cfg.target.timeout_s,
            proxy_url=cfg.target.proxy_url,
            x_forwarded_for=cfg.target.x_forwarded_for,
        )
        games = data.get("games") if isinstance(data, dict) else None
        if isinstance(games, list) and games:
            first = games[0]
            if isinstance(first, list) and first:
                return str(first[0])
            if isinstance(first, dict) and first.get("gameId"):
                return str(first["gameId"])
    except Exception:
        pass
    try:
        data = _http_get_json(
            f"{base}/seek-game?hostname={host}",
            cfg.target.timeout_s,
            proxy_url=cfg.target.proxy_url,
            x_forwarded_for=cfg.target.x_forwarded_for,
        )
        if isinstance(data, dict) and data.get("gameId"):
            return str(data["gameId"])
    except Exception:
        pass
    return f"{cfg.target.region}:default"


def _build_ws_url(cfg: SleeperConfig, game_id: str) -> str:
    base = cfg.target.ws_url
    sep = "&" if "?" in base else "?"
    params = {"gameId": game_id, "luau": "2"}
    if cfg.target.map_pin:
        params["map"] = cfg.target.map_pin
    return f"{base}{sep}{urlencode(params)}"


def _num_or_none(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


class SleeperCollector:
    def __init__(self, cfg: SleeperConfig) -> None:
        self.cfg = cfg
        self.behavior = SleeperBehavior(cfg.behavior)
        self.labels = LabelTable.from_config(cfg)
        self.ah = AhNumEncoder(cfg.session.ahnum_step)

        self.self_socket_id: Optional[str] = None
        self.self_sid: Optional[int] = None
        self.room_id: str = cfg.target.game_id or "unknown"
        self.round_id: str = "round-1"
        self.map_index: int = 0
        self.map_name: str = cfg.maps[0] if cfg.maps else "Burg"
        self.tick_rate_hz: int = cfg.session.tick_rate_hz
        self.send_rate_hz: int = cfg.session.send_rate_hz
        self.match_id: str = f"sleeper_{int(time.time() * 1000)}"

        self.players: Dict[int, TrackedPlayer] = {}
        self.pending_damage_events: Dict[int, List[Dict[str, Any]]] = {}
        self.frame_counts: Dict[str, int] = {}
        self.decode_errors: List[str] = []
        self.reconnect_count = 0
        self.map_changes = 0
        self.local_input_seq = 0
        self.server_ready = False
        self.loaded = False
        self.entered = False
        self.started = False
        self.tick = 0

    def _reset_conn_state(self) -> None:
        self.ah.reset()
        self.loaded = False
        self.entered = False
        self.started = False
        self.server_ready = False

    def _handle_s2c(self, ws: WsClient, wire: str, args: List[Any], now_ms: int) -> None:
        self.frame_counts[wire] = self.frame_counts.get(wire, 0) + 1

        if wire == "io-init":
            if args and isinstance(args[0], str):
                self.self_socket_id = args[0]

        elif wire == "init":
            if len(args) >= 1:
                new_map_idx = int(args[0]) if isinstance(args[0], (int, float)) else self.map_index
                if self.started and new_map_idx != self.map_index:
                    self.map_changes += 1
                    self.players.clear()
                self.map_index = new_map_idx
            if len(args) >= 13 and isinstance(args[12], dict):
                net = args[12]
                if isinstance(net.get("tf"), (int, float)):
                    self.tick_rate_hz = max(1, int(net["tf"]))
                if isinstance(net.get("snf"), (int, float)):
                    self.send_rate_hz = max(1, int(net["snf"]))
            if len(args) >= 18 and isinstance(args[17], str) and args[17]:
                self.room_id = args[17]
            if len(args) >= 19 and isinstance(args[18], str) and args[18]:
                self.round_id = args[18]
            self.match_id = f"{self.room_id.replace(':', '_')}_{now_ms}"
            if not self.entered:
                self.entered = True
                # Compact format: ["en", class_index, team_or_nil, spectate, password, name]
                ws.send_binary(
                    encode_c2s(
                        "en",
                        [
                            self.cfg.session.class_index,
                            None,
                            False,
                            None,
                            self.cfg.session.player_name,
                        ],
                        self.ah,
                    )
                )

        elif wire == "load":
            if not self.loaded:
                self.loaded = True
                ws.send_binary(encode_c2s("load", [], self.ah))

        elif wire == "ready":
            self.server_ready = True

        elif wire == "start":
            self.started = True

        elif wire == "pi":
            ws.send_binary(encode_c2s("po", [], self.ah))

        elif wire == "0" and args and isinstance(args[0], list):
            flat = args[0]
            for i in range(0, len(flat) - ADD_PLAYERS_STRIDE + 1, ADD_PLAYERS_STRIDE):
                sock_id = str(flat[i] or "")
                sid = flat[i + 1]
                if not isinstance(sid, int):
                    continue
                tp = self.players.setdefault(sid, TrackedPlayer(sid=sid))
                tp.socket_id = sock_id
                tp.x = float(flat[i + 2]) if _num_or_none(flat[i + 2]) is not None else float("nan")
                tp.y = float(flat[i + 3]) if _num_or_none(flat[i + 3]) is not None else float("nan")
                tp.z = float(flat[i + 4]) if _num_or_none(flat[i + 4]) is not None else float("nan")
                tp.name = str(flat[i + 5] or "")
                tp.class_index = int(flat[i + 6]) if isinstance(flat[i + 6], (int, float)) else 0
                tp.health = int(flat[i + 7]) if isinstance(flat[i + 7], (int, float)) else 100
                tp.max_health = int(flat[i + 8]) if isinstance(flat[i + 8], (int, float)) else 100
                tp.team = int(flat[i + 9]) if isinstance(flat[i + 9], (int, float)) else 0
                if isinstance(flat[i + 18], (int, float)):
                    tp.yaw = float(flat[i + 18])
                if isinstance(flat[i + 44], bool):
                    tp.is_bot_wire = flat[i + 44]
                tp.last_seen_ms = now_ms
                if self.self_socket_id and sock_id == self.self_socket_id:
                    self.self_sid = sid

        elif wire == "k" and args and isinstance(args[0], list):
            flat = args[0]
            for i in range(0, len(flat) - UPDATE_PLAYERS_STRIDE + 1, UPDATE_PLAYERS_STRIDE):
                sid = flat[i]
                if not isinstance(sid, int):
                    continue
                tp = self.players.setdefault(sid, TrackedPlayer(sid=sid))
                tp.x = float(flat[i + 1]) if _num_or_none(flat[i + 1]) is not None else float("nan")
                tp.y = float(flat[i + 2]) if _num_or_none(flat[i + 2]) is not None else float("nan")
                tp.z = float(flat[i + 3]) if _num_or_none(flat[i + 3]) is not None else float("nan")
                yaw_deg = _num_or_none(flat[i + 4])
                pitch_deg = _num_or_none(flat[i + 5])
                tp.yaw = math.radians(yaw_deg) if yaw_deg is not None else float("nan")
                tp.pitch = math.radians(pitch_deg) if pitch_deg is not None else float("nan")
                tp.on_ground = bool(flat[i + 7])
                crouch = _num_or_none(flat[i + 8])
                tp.crouch_val = crouch if crouch is not None else float("nan")
                if isinstance(flat[i + 9], (int, float)):
                    tp.weapon = int(flat[i + 9])
                aim = _num_or_none(flat[i + 10])
                tp.aim_val = aim if aim is not None else float("nan")
                tp.has_k_state = True
                tp.last_seen_ms = now_ms

        elif wire == "l" and args and isinstance(args[0], list):
            st = args[0]
            if self.self_sid is not None and len(st) >= 20:
                tp = self.players.setdefault(self.self_sid, TrackedPlayer(sid=self.self_sid))
                tp.x = float(st[2]) if _num_or_none(st[2]) is not None else float("nan")
                tp.y = float(st[3]) if _num_or_none(st[3]) is not None else float("nan")
                tp.z = float(st[4]) if _num_or_none(st[4]) is not None else float("nan")
                # replication.rs encodes vel in units/ms; schema stores units/s.
                vy = _num_or_none(st[5])
                vx = _num_or_none(st[6])
                vz = _num_or_none(st[7])
                tp.vy = vy * 1000.0 if vy is not None else float("nan")
                tp.vx = vx * 1000.0 if vx is not None else float("nan")
                tp.vz = vz * 1000.0 if vz is not None else float("nan")
                yaw = _num_or_none(st[8])
                tp.yaw = yaw if yaw is not None else float("nan")
                tp.on_ground = bool(st[9])
                tp.did_jump = bool(st[10])
                aim = _num_or_none(st[15])
                tp.aim_val = (1.0 - aim) if aim is not None else float("nan")
                crouch = _num_or_none(st[16])
                tp.crouch_val = crouch if crouch is not None else float("nan")
                if isinstance(st[17], (int, float)):
                    tp.weapon = int(st[17])
                slide_ms = _num_or_none(st[18])
                tp.slide_timer = (slide_ms / 1000.0) if slide_ms is not None else float("nan")
                tp.has_l_state = True
                tp.last_seen_ms = now_ms

        elif wire == "2" and args:
            sid = args[0]
            if isinstance(sid, int):
                self.players.pop(sid, None)

        elif wire == "h" and args and self.self_sid is not None:
            hp = _num_or_none(args[0])
            if hp is not None and self.self_sid in self.players:
                self.players[self.self_sid].health = int(hp)

        elif wire == "3" and len(args) >= 3:
            victim, _, killer = args[0], args[1], args[2]
            if isinstance(victim, int) and victim in self.players:
                self.players[victim].deaths += 1
                self.pending_damage_events.setdefault(victim, []).append(
                    {
                        "type": "kill",
                        "tick": self.tick,
                        "t_ms": now_ms,
                        "amount": 0,
                        "headshot": False,
                        "weapon_id": 0,
                        "source_id": int(killer) if isinstance(killer, int) else -1,
                        "target_id": victim,
                        "frame_id": 3,
                    }
                )
            if isinstance(killer, int) and killer in self.players:
                self.players[killer].kills += 1

        elif wire == "4" and len(args) >= 3:
            target, dmg, crit = args[0], args[1], args[2]
            if isinstance(target, int) and isinstance(dmg, (int, float)):
                self.pending_damage_events.setdefault(target, []).append(
                    {
                        "type": "damage",
                        "tick": self.tick,
                        "t_ms": now_ms,
                        "amount": int(dmg),
                        "headshot": bool(crit),
                        "weapon_id": 0,
                        "source_id": self.self_sid if self.self_sid is not None else -1,
                        "target_id": target,
                        "frame_id": 4,
                    }
                )

        elif wire == "5" and args and self.self_sid is not None and self.self_sid in self.players:
            delta = args[0]
            if isinstance(delta, (int, float)):
                self.players[self.self_sid].score += int(delta)

    def run(self) -> Dict[str, Any]:
        staging = Path(self.cfg.output.staging_dir)
        shard_name = f"{self.cfg.output.shard_prefix}_{int(time.time() * 1000)}"
        writer = HardenedShardWriter(
            staging_dir=staging,
            shard_name=shard_name,
            max_session_bytes=self.cfg.output.max_session_bytes,
            max_total_bytes=self.cfg.output.max_total_bytes,
            gzip_on_close=self.cfg.output.gzip_on_close,
        )

        game_id = _resolve_game_id(self.cfg)
        self.room_id = game_id
        ws_url = _build_ws_url(self.cfg, game_id)
        start_wall = time.monotonic()
        backoff_s = self.cfg.session.reconnect_backoff_s
        ws: Optional[WsClient] = None
        last_close_code: Optional[int] = None
        error_msg: Optional[str] = None

        try:
            while True:
                elapsed = time.monotonic() - start_wall
                if self.cfg.session.max_duration_s > 0 and elapsed >= self.cfg.session.max_duration_s:
                    break
                if self.cfg.session.max_ticks > 0 and self.tick >= self.cfg.session.max_ticks:
                    break

                if ws is None or ws.closed:
                    if self.reconnect_count > self.cfg.session.max_reconnects:
                        break
                    self._reset_conn_state()
                    extra_headers = (
                        {"X-Forwarded-For": self.cfg.target.x_forwarded_for}
                        if self.cfg.target.x_forwarded_for
                        else None
                    )
                    ws = WsClient(
                        ws_url,
                        origin=self.cfg.target.origin,
                        timeout_s=self.cfg.target.timeout_s,
                        proxy_url=self.cfg.target.proxy_url,
                        extra_headers=extra_headers,
                    )
                    try:
                        ws.connect()
                        backoff_s = self.cfg.session.reconnect_backoff_s
                    except Exception as exc:
                        error_msg = str(exc)
                        self.reconnect_count += 1
                        time.sleep(backoff_s)
                        backoff_s = min(self.cfg.session.reconnect_max_backoff_s, backoff_s * 2.0)
                        ws = None
                        continue

                tick_dt_s = 1.0 / float(self.tick_rate_hz)
                tick_start = time.monotonic()

                # Drain available S2C frames for this tick window.
                deadline = tick_start + tick_dt_s * 0.85
                while time.monotonic() < deadline and ws is not None and not ws.closed:
                    rem = max(0.001, min(0.01, deadline - time.monotonic()))
                    frame = ws.recv_frame(timeout_s=rem)
                    if frame is None:
                        continue
                    opcode, payload = frame
                    if opcode == 0x08:
                        last_close_code = ws.close_code
                        break
                    if opcode == 0x02:
                        try:
                            wire, args = decode_s2c(payload)
                            self._handle_s2c(ws, wire, args, int(time.time() * 1000))
                        except Exception as exc:
                            if len(self.decode_errors) < 10:
                                self.decode_errors.append(f"{type(exc).__name__}: {exc} (len={len(payload)}, head={payload[:16].hex()})")

                if ws is None or ws.closed:
                    self.reconnect_count += 1
                    continue

                if not self.started or self.self_sid is None:
                    continue

                self.tick += 1
                now_ms = int(time.time() * 1000)
                dt_ms = tick_dt_s * 1000.0
                self_p = self.players.get(self.self_sid)
                if self_p is None:
                    continue

                co_pos: Dict[int, Tuple[float, float, float]] = {}
                for sid, tp in self.players.items():
                    if sid == self.self_sid:
                        continue
                    if math.isfinite(tp.x) and math.isfinite(tp.y) and math.isfinite(tp.z):
                        co_pos[sid] = (tp.x, tp.y, tp.z)

                cmd: ActionCommand = self.behavior.step(
                    now_s=time.monotonic() - start_wall,
                    dt_s=tick_dt_s,
                    self_pos=(self_p.x, self_p.y, self_p.z),
                    on_ground=self_p.on_ground,
                    co_players=co_pos,
                )
                self.local_input_seq += 1
                ws.send_binary(encode_c2s("q", [cmd.to_q_frame(self.local_input_seq, dt_ms)], self.ah))

                # Record raw state for every player currently tracked in the lobby.
                for sid, tp in sorted(self.players.items()):
                    label, is_human, label_source = self.labels.resolve(tp, self.self_sid)
                    is_self = sid == self.self_sid
                    if is_self:
                        seq = self.local_input_seq
                        move_dir = cmd.move_dir
                        input_mask = cmd.input_mask()
                        q_cmd = cmd.to_q_frame(seq, dt_ms)
                        vel = [tp.vx, tp.vy, tp.vz]
                        vel_source = "sync_l" if tp.has_l_state else "add_0_absent"
                        input_source = "local_sent"
                        source = "sleeper_agent"
                        synthetic = True
                    else:
                        tp.input_seq += 1
                        seq = tp.input_seq
                        move_dir = -1
                        input_mask = 0
                        q_cmd = [seq, round(dt_ms, 3), 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0.0, 0, 0]
                        vel = [tp.vx, tp.vy, tp.vz]
                        vel_source = "wire_k_absent"
                        input_source = "wire_k_absent"
                        source = "ws_co_player"
                        synthetic = False

                    dmg_events = self.pending_damage_events.pop(sid, [])
                    rec = {
                        "schema_version": 2,
                        "tick": self.tick,
                        "t_ms": now_ms,
                        "tick_rate_hz": self.tick_rate_hz,
                        "send_rate_hz": self.send_rate_hz,
                        "client_dt_ms": round(dt_ms, 4),
                        "match_id": self.match_id,
                        "room_id": self.room_id,
                        "round_id": self.round_id,
                        "map_index": self.map_index,
                        "map_name": self.map_name,
                        "player_id": tp.sid,
                        "player_sid": tp.sid,
                        "session_id": tp.socket_id or f"sid-{tp.sid}",
                        "is_human": is_human,
                        "label": label,
                        "label_source": label_source,
                        "source": source,
                        "synthetic": synthetic,
                        "vel_source": vel_source,
                        "input_source": input_source,
                        "pos": [tp.x, tp.y, tp.z],
                        "vel": vel,
                        "yaw": tp.yaw,
                        "pitch": tp.pitch,
                        "input_seq": seq,
                        "move_dir": move_dir,
                        "input_mask": input_mask,
                        "cmd": q_cmd,
                        "on_ground": tp.on_ground,
                        "did_jump": tp.did_jump,
                        "crouch_val": tp.crouch_val,
                        "slide_timer": tp.slide_timer,
                        "aim_val": tp.aim_val,
                        "weapon": tp.weapon,
                        "class_index": tp.class_index,
                        "hp": tp.health,
                        "score": tp.score,
                        "kills": tp.kills,
                        "deaths": tp.deaths,
                        "jump_event": None,
                        "damage_events": dmg_events,
                        "events": dmg_events,
                    }
                    writer.write_record(rec)

                rem_sleep = tick_dt_s - (time.monotonic() - tick_start)
                if rem_sleep > 0:
                    time.sleep(rem_sleep)
        finally:
            if ws is not None:
                ws.close(1000)
                last_close_code = ws.close_code
            summary = writer.close()

        summary.update(
            {
                "ws_url": ws_url,
                "game_id": game_id,
                "match_id": self.match_id,
                "room_id": self.room_id,
                "map_index": self.map_index,
                "map_name": self.map_name,
                "ticks": self.tick,
                "self_sid": self.self_sid,
                "duration_s": round(time.monotonic() - start_wall, 3),
                "reconnect_count": self.reconnect_count,
                "map_changes": self.map_changes,
                "close_code": last_close_code,
                "error": error_msg,
                "frame_counts": dict(sorted(self.frame_counts.items())),
                "decode_errors": self.decode_errors,
            }
        )
        return summary


def verify_shard(shard_path: Path, out_npz: Optional[Path] = None) -> Dict[str, Any]:
    """Run shard integrity checks plus compile_dataset.py (standard and --human-only)."""
    if out_npz is None:
        out_npz = shard_path.parent / f"{shard_path.stem}.verified.npz"

    opener = gzip.open if shard_path.suffix == ".gz" else open
    dropped_nonzero = 0
    non_monotonic = 0
    dup_seq = 0
    total_rows = 0
    last_t: Dict[Tuple[str, str, int], int] = {}
    seen_seq: Dict[Tuple[str, str, int], Set[int]] = {}
    label_counts: Dict[str, int] = {}

    with opener(shard_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            total_rows += 1
            if r.get("dropped_samples", 0) != 0:
                dropped_nonzero += 1
            key = (str(r["match_id"]), str(r["round_id"]), int(r["player_id"]))
            t_val = int(r["t_ms"])
            if key in last_t and t_val < last_t[key]:
                non_monotonic += 1
            last_t[key] = t_val
            seq_val = int(r["input_seq"])
            ss = seen_seq.setdefault(key, set())
            if seq_val in ss:
                dup_seq += 1
            ss.add(seq_val)
            lbl = str(r.get("label", "UNKNOWN"))
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

    py_bin = COMPILER_PYTHON if Path(COMPILER_PYTHON).exists() else sys.executable
    compile_res = subprocess.run(
        [py_bin, str(COMPILE_SCRIPT), "--input", str(shard_path), "--output", str(out_npz)],
        capture_output=True,
        text=True,
    )
    human_only_npz = shard_path.parent / f"{shard_path.stem}.human_only.npz"
    human_only_res = subprocess.run(
        [
            py_bin,
            str(COMPILE_SCRIPT),
            "--input",
            str(shard_path),
            "--output",
            str(human_only_npz),
            "--human-only",
        ],
        capture_output=True,
        text=True,
    )
    if human_only_npz.exists():
        human_only_npz.unlink()

    return {
        "shard_path": str(shard_path),
        "bytes": shard_path.stat().st_size,
        "sha256": sha256_file(shard_path),
        "records": total_rows,
        "dropped_nonzero": dropped_nonzero,
        "non_monotonic_t_ms": non_monotonic,
        "duplicate_input_seq": dup_seq,
        "label_counts": dict(sorted(label_counts.items())),
        "compile_exit": compile_res.returncode,
        "compile_stdout": compile_res.stdout.strip(),
        "compile_stderr": compile_res.stderr.strip(),
        "compile_npz": str(out_npz) if compile_res.returncode == 0 else None,
        "human_only_exit": human_only_res.returncode,
        "human_only_rejected": human_only_res.returncode != 0,
        "accepted": (
            compile_res.returncode == 0
            and dropped_nonzero == 0
            and non_monotonic == 0
            and dup_seq == 0
        ),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="KrunkBots lobby-agnostic sleeper collector")
    p.add_argument("--config", type=Path, default=None, help="JSON config path")
    p.add_argument("--ws-url", type=str, default=None, help="Override target.ws_url")
    p.add_argument("--http-base", type=str, default=None, help="Override target.http_base")
    p.add_argument("--game-id", type=str, default=None, help="Override target.game_id")
    p.add_argument("--duration", type=float, default=None, help="Override session.max_duration_s")
    p.add_argument("--staging-dir", type=str, default=None, help="Override output.staging_dir")
    p.add_argument("--proxy", type=str, default=None, help="Override target.proxy_url (pass empty string to disable)")
    p.add_argument("--x-forwarded-for", type=str, default=None, help="Override target.x_forwarded_for header")
    p.add_argument("--label-mode", type=str, choices=("server_state", "unknown"), default=None)
    p.add_argument("--verify", action="store_true", help="Verify produced shard via compile_dataset.py")
    p.add_argument("--verify-only", type=Path, default=None, help="Verify an existing shard and exit")
    args = p.parse_args()

    if args.verify_only is not None:
        report = verify_shard(args.verify_only)
        print(json.dumps(report, indent=2))
        return 0 if report["accepted"] else 1

    cfg = load_config(args.config)
    if args.ws_url:
        cfg.target.ws_url = args.ws_url
    if args.http_base:
        cfg.target.http_base = args.http_base
    if args.game_id:
        cfg.target.game_id = args.game_id
    if args.duration is not None:
        cfg.session.max_duration_s = args.duration
    if args.staging_dir:
        cfg.output.staging_dir = args.staging_dir
    if args.proxy is not None:
        cfg.target.proxy_url = args.proxy or None
    if args.x_forwarded_for is not None:
        cfg.target.x_forwarded_for = args.x_forwarded_for or None
    if args.label_mode:
        cfg.label.mode = args.label_mode
    cfg.validate()

    collector = SleeperCollector(cfg)
    result = collector.run()
    if args.verify and result.get("path") and Path(result["path"]).exists():
        result["verify"] = verify_shard(Path(result["path"]))
    print(json.dumps(result, indent=2))
    if result.get("failed"):
        return 1
    if args.verify and not result.get("verify", {}).get("accepted", False):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
