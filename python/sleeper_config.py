#!/usr/bin/env python3
"""Configuration schema, loader, and safety validator for the KrunkBots sleeper collector."""

from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


DEFAULT_STAGING_DIR = "/var/tmp/krunk-data/sleeper"
DEFAULT_MAX_SESSION_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 256 * 1024 * 1024


def _is_private_or_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower().strip("[]")
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def _as_range(val: Any, name: str, lo_default: float, hi_default: float) -> Tuple[float, float]:
    if val is None:
        return (lo_default, hi_default)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return (f, f)
    if isinstance(val, list) and len(val) == 2:
        a, b = float(val[0]), float(val[1])
        if a > b:
            raise ValueError(f"config range '{name}' has min > max: {val}")
        return (a, b)
    raise ValueError(f"config field '{name}' must be a number or [min, max] list")


DEFAULT_PROXY_URL = "http://127.0.0.1:51680"


@dataclass
class TargetConfig:
    ws_url: str = "ws://127.0.0.1:21015/ws"
    http_base: str = "http://127.0.0.1:21015"
    game_id: Optional[str] = None
    map_pin: Optional[str] = None
    origin: str = "http://127.0.0.1:21015"
    region: str = "SSS"
    timeout_s: float = 10.0
    allow_external: bool = False
    proxy_url: Optional[str] = DEFAULT_PROXY_URL
    x_forwarded_for: Optional[str] = None


@dataclass
class SessionConfig:
    max_duration_s: float = 30.0
    max_ticks: int = 0
    max_reconnects: int = 5
    reconnect_backoff_s: float = 0.5
    reconnect_max_backoff_s: float = 8.0
    tick_rate_hz: int = 30
    send_rate_hz: int = 10
    class_index: int = 1
    player_name: str = "Guest"
    ahnum_step: int = 0x02


@dataclass
class BehaviorConfig:
    profile: str = "casual_human"
    seed: Optional[int] = None
    reaction_time_ms: Tuple[float, float] = (180.0, 340.0)
    aim_error_deg: Tuple[float, float] = (2.0, 6.5)
    aim_smooth_tau_ms: float = 140.0
    max_turn_deg_per_s: float = 240.0
    move_jitter: float = 0.18
    jump_prob: float = 0.04
    jump_dwell_ms: Tuple[float, float] = (45.0, 220.0)
    strafe_switch_s: Tuple[float, float] = (0.7, 2.4)
    shoot_burst_ms: Tuple[float, float] = (120.0, 520.0)
    ads_prob: float = 0.25
    idle_pause_prob: float = 0.01
    idle_pause_s: Tuple[float, float] = (0.3, 1.2)
    no_aim_assist: bool = True
    no_wallhack: bool = True


@dataclass
class LabelConfig:
    mode: str = "server_state"
    server_bot_table_path: Optional[str] = None
    known_bot_sids: List[int] = field(default_factory=list)
    known_human_sids: List[int] = field(default_factory=list)


@dataclass
class OutputConfig:
    staging_dir: str = DEFAULT_STAGING_DIR
    shard_prefix: str = "sleeper"
    max_session_bytes: int = DEFAULT_MAX_SESSION_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    gzip_on_close: bool = True


@dataclass
class SleeperConfig:
    target: TargetConfig = field(default_factory=TargetConfig)
    maps: List[str] = field(default_factory=lambda: ["Burg"])
    session: SessionConfig = field(default_factory=SessionConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    label: LabelConfig = field(default_factory=LabelConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        parsed_ws = urlparse(self.target.ws_url)
        if parsed_ws.scheme not in ("ws", "wss"):
            raise ValueError(f"target.ws_url must use ws:// or wss://, got {self.target.ws_url!r}")
        if not parsed_ws.hostname:
            raise ValueError(f"target.ws_url missing hostname: {self.target.ws_url!r}")
        if not self.target.allow_external and not _is_private_or_loopback_host(parsed_ws.hostname):
            raise ValueError(
                f"refusing to connect to non-local host {parsed_ws.hostname!r} without allow_external=true"
            )
        if self.target.proxy_url:
            parsed_proxy = urlparse(self.target.proxy_url)
            if parsed_proxy.scheme not in ("http", "https"):
                raise ValueError(
                    f"target.proxy_url must use http:// or https://, got {self.target.proxy_url!r}"
                )
            if not parsed_proxy.hostname:
                raise ValueError(f"target.proxy_url missing hostname: {self.target.proxy_url!r}")
            _ = parsed_proxy.port  # raises ValueError if invalid port
        if self.target.x_forwarded_for is not None:
            xff = self.target.x_forwarded_for
            if "\r" in xff or "\n" in xff:
                raise ValueError("target.x_forwarded_for must not contain CR or LF")
        if self.session.tick_rate_hz <= 0 or self.session.tick_rate_hz > 120:
            raise ValueError(f"session.tick_rate_hz out of range: {self.session.tick_rate_hz}")
        if self.session.max_duration_s <= 0 and self.session.max_ticks <= 0:
            raise ValueError("session requires max_duration_s > 0 or max_ticks > 0")
        if self.label.mode not in ("server_state", "unknown"):
            raise ValueError(f"label.mode must be 'server_state' or 'unknown', got {self.label.mode!r}")
        if not self.behavior.no_aim_assist or not self.behavior.no_wallhack:
            raise ValueError("behavior.no_aim_assist and behavior.no_wallhack must remain true")
        if self.output.max_session_bytes <= 0 or self.output.max_total_bytes <= 0:
            raise ValueError("output byte caps must be positive")
        if self.output.max_session_bytes > self.output.max_total_bytes:
            raise ValueError("output.max_session_bytes cannot exceed output.max_total_bytes")
        if self.session.ahnum_step not in (0x02, 0xE1):
            raise ValueError(f"session.ahnum_step must be 0x02 or 0xe1, got {self.session.ahnum_step:#x}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": {
                "ws_url": self.target.ws_url,
                "http_base": self.target.http_base,
                "game_id": self.target.game_id,
                "map_pin": self.target.map_pin,
                "origin": self.target.origin,
                "region": self.target.region,
                "timeout_s": self.target.timeout_s,
                "allow_external": self.target.allow_external,
                "proxy_url": self.target.proxy_url,
                "x_forwarded_for": self.target.x_forwarded_for,
            },
            "maps": list(self.maps),
            "session": {
                "max_duration_s": self.session.max_duration_s,
                "max_ticks": self.session.max_ticks,
                "max_reconnects": self.session.max_reconnects,
                "reconnect_backoff_s": self.session.reconnect_backoff_s,
                "reconnect_max_backoff_s": self.session.reconnect_max_backoff_s,
                "tick_rate_hz": self.session.tick_rate_hz,
                "send_rate_hz": self.session.send_rate_hz,
                "class_index": self.session.class_index,
                "player_name": self.session.player_name,
                "ahnum_step": self.session.ahnum_step,
            },
            "behavior": {
                "profile": self.behavior.profile,
                "seed": self.behavior.seed,
                "reaction_time_ms": list(self.behavior.reaction_time_ms),
                "aim_error_deg": list(self.behavior.aim_error_deg),
                "aim_smooth_tau_ms": self.behavior.aim_smooth_tau_ms,
                "max_turn_deg_per_s": self.behavior.max_turn_deg_per_s,
                "move_jitter": self.behavior.move_jitter,
                "jump_prob": self.behavior.jump_prob,
                "jump_dwell_ms": list(self.behavior.jump_dwell_ms),
                "strafe_switch_s": list(self.behavior.strafe_switch_s),
                "shoot_burst_ms": list(self.behavior.shoot_burst_ms),
                "ads_prob": self.behavior.ads_prob,
                "idle_pause_prob": self.behavior.idle_pause_prob,
                "idle_pause_s": list(self.behavior.idle_pause_s),
                "no_aim_assist": self.behavior.no_aim_assist,
                "no_wallhack": self.behavior.no_wallhack,
            },
            "label": {
                "mode": self.label.mode,
                "server_bot_table_path": self.label.server_bot_table_path,
                "known_bot_sids": list(self.label.known_bot_sids),
                "known_human_sids": list(self.label.known_human_sids),
            },
            "output": {
                "staging_dir": self.output.staging_dir,
                "shard_prefix": self.output.shard_prefix,
                "max_session_bytes": self.output.max_session_bytes,
                "max_total_bytes": self.output.max_total_bytes,
                "gzip_on_close": self.output.gzip_on_close,
            },
        }


def load_config(path: Optional[Path] = None) -> SleeperConfig:
    if path is None:
        cfg = SleeperConfig()
        cfg.validate()
        return cfg
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} must be a JSON object")

    t = raw.get("target") or {}
    s = raw.get("session") or {}
    b = raw.get("behavior") or {}
    lb = raw.get("label") or {}
    o = raw.get("output") or {}

    cfg = SleeperConfig(
        target=TargetConfig(
            ws_url=str(t.get("ws_url", TargetConfig.ws_url)),
            http_base=str(t.get("http_base", TargetConfig.http_base)),
            game_id=t.get("game_id"),
            map_pin=t.get("map_pin"),
            origin=str(t.get("origin", TargetConfig.origin)),
            region=str(t.get("region", TargetConfig.region)),
            timeout_s=float(t.get("timeout_s", TargetConfig.timeout_s)),
            allow_external=bool(t.get("allow_external", False)),
            proxy_url=(str(t["proxy_url"]) if t.get("proxy_url") else None) if "proxy_url" in t else TargetConfig.proxy_url,
            x_forwarded_for=str(t["x_forwarded_for"]) if t.get("x_forwarded_for") is not None else None,
        ),
        maps=[str(m) for m in (raw.get("maps") or ["Burg"])],
        session=SessionConfig(
            max_duration_s=float(s.get("max_duration_s", SessionConfig.max_duration_s)),
            max_ticks=int(s.get("max_ticks", SessionConfig.max_ticks)),
            max_reconnects=int(s.get("max_reconnects", SessionConfig.max_reconnects)),
            reconnect_backoff_s=float(s.get("reconnect_backoff_s", SessionConfig.reconnect_backoff_s)),
            reconnect_max_backoff_s=float(s.get("reconnect_max_backoff_s", SessionConfig.reconnect_max_backoff_s)),
            tick_rate_hz=int(s.get("tick_rate_hz", SessionConfig.tick_rate_hz)),
            send_rate_hz=int(s.get("send_rate_hz", SessionConfig.send_rate_hz)),
            class_index=int(s.get("class_index", SessionConfig.class_index)),
            player_name=str(s.get("player_name", SessionConfig.player_name)),
            ahnum_step=int(s.get("ahnum_step", SessionConfig.ahnum_step)),
        ),
        behavior=BehaviorConfig(
            profile=str(b.get("profile", BehaviorConfig.profile)),
            seed=int(b["seed"]) if b.get("seed") is not None else None,
            reaction_time_ms=_as_range(b.get("reaction_time_ms"), "behavior.reaction_time_ms", 180.0, 340.0),
            aim_error_deg=_as_range(b.get("aim_error_deg"), "behavior.aim_error_deg", 2.0, 6.5),
            aim_smooth_tau_ms=float(b.get("aim_smooth_tau_ms", BehaviorConfig.aim_smooth_tau_ms)),
            max_turn_deg_per_s=float(b.get("max_turn_deg_per_s", BehaviorConfig.max_turn_deg_per_s)),
            move_jitter=float(b.get("move_jitter", BehaviorConfig.move_jitter)),
            jump_prob=float(b.get("jump_prob", BehaviorConfig.jump_prob)),
            jump_dwell_ms=_as_range(b.get("jump_dwell_ms"), "behavior.jump_dwell_ms", 45.0, 220.0),
            strafe_switch_s=_as_range(b.get("strafe_switch_s"), "behavior.strafe_switch_s", 0.7, 2.4),
            shoot_burst_ms=_as_range(b.get("shoot_burst_ms"), "behavior.shoot_burst_ms", 120.0, 520.0),
            ads_prob=float(b.get("ads_prob", BehaviorConfig.ads_prob)),
            idle_pause_prob=float(b.get("idle_pause_prob", BehaviorConfig.idle_pause_prob)),
            idle_pause_s=_as_range(b.get("idle_pause_s"), "behavior.idle_pause_s", 0.3, 1.2),
            no_aim_assist=bool(b.get("no_aim_assist", True)),
            no_wallhack=bool(b.get("no_wallhack", True)),
        ),
        label=LabelConfig(
            mode=str(lb.get("mode", LabelConfig.mode)),
            server_bot_table_path=lb.get("server_bot_table_path"),
            known_bot_sids=[int(x) for x in (lb.get("known_bot_sids") or [])],
            known_human_sids=[int(x) for x in (lb.get("known_human_sids") or [])],
        ),
        output=OutputConfig(
            staging_dir=str(o.get("staging_dir", DEFAULT_STAGING_DIR)),
            shard_prefix=str(o.get("shard_prefix", OutputConfig.shard_prefix)),
            max_session_bytes=int(o.get("max_session_bytes", DEFAULT_MAX_SESSION_BYTES)),
            max_total_bytes=int(o.get("max_total_bytes", DEFAULT_MAX_TOTAL_BYTES)),
            gzip_on_close=bool(o.get("gzip_on_close", True)),
        ),
    )
    cfg.validate()
    return cfg
