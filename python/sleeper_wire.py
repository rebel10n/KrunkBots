#!/usr/bin/env python3
"""Zero-dependency pure-Python MessagePack codec and RFC 6455 WebSocket client
for the Krunker/KrunkRust wire protocol.

Matches `/home/dev/src/KrunkRust/engine/kr-server/src/protocol.rs` and `replication.rs`:
- S2C frames carry a 2-byte trailing pad stripped before MessagePack decode.
- C2S frames carry a 2-byte ahNum nibble trailer `[hi, lo]` (step 0x02 or 0xe1).
- Binary frames (opcode 0x02), client-masked per RFC 6455.
"""

from __future__ import annotations

import base64
import hashlib
import os
import select
import socket
import ssl
import struct
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


ADD_PLAYERS_STRIDE = 53
UPDATE_PLAYERS_STRIDE = 13
SYNC_PLAYER_MIN_FIELDS = 26


def mp_encode(obj: Any) -> bytes:
    """Encode a Python value into MessagePack bytes."""
    out = bytearray()
    _mp_enc(obj, out)
    return bytes(out)


def _mp_enc(obj: Any, out: bytearray) -> None:
    if obj is None:
        out.append(0xC0)
    elif isinstance(obj, bool):
        out.append(0xC3 if obj else 0xC2)
    elif isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            out.append(obj)
        elif -32 <= obj < 0:
            out.append(obj & 0xFF)
        elif 0 <= obj <= 0xFF:
            out.extend((0xCC, obj))
        elif 0 <= obj <= 0xFFFF:
            out.append(0xCD)
            out.extend(struct.pack(">H", obj))
        elif 0 <= obj <= 0xFFFFFFFF:
            out.append(0xCE)
            out.extend(struct.pack(">I", obj))
        elif obj >= 0:
            out.append(0xCF)
            out.extend(struct.pack(">Q", obj))
        elif -128 <= obj < 0:
            out.append(0xD0)
            out.extend(struct.pack(">b", obj))
        elif -32768 <= obj < 0:
            out.append(0xD1)
            out.extend(struct.pack(">h", obj))
        elif -2147483648 <= obj < 0:
            out.append(0xD2)
            out.extend(struct.pack(">i", obj))
        else:
            out.append(0xD3)
            out.extend(struct.pack(">q", obj))
    elif isinstance(obj, float):
        out.append(0xCB)
        out.extend(struct.pack(">d", obj))
    elif isinstance(obj, str):
        raw = obj.encode("utf-8")
        n = len(raw)
        if n <= 31:
            out.append(0xA0 | n)
        elif n <= 0xFF:
            out.extend((0xD9, n))
        elif n <= 0xFFFF:
            out.append(0xDA)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xDB)
            out.extend(struct.pack(">I", n))
        out.extend(raw)
    elif isinstance(obj, (bytes, bytearray)):
        raw = bytes(obj)
        n = len(raw)
        if n <= 0xFF:
            out.extend((0xC4, n))
        elif n <= 0xFFFF:
            out.append(0xC5)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xC6)
            out.extend(struct.pack(">I", n))
        out.extend(raw)
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            out.append(0x90 | n)
        elif n <= 0xFFFF:
            out.append(0xDC)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xDD)
            out.extend(struct.pack(">I", n))
        for item in obj:
            _mp_enc(item, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            out.append(0x80 | n)
        elif n <= 0xFFFF:
            out.append(0xDE)
            out.extend(struct.pack(">H", n))
        else:
            out.append(0xDF)
            out.extend(struct.pack(">I", n))
        for k, v in obj.items():
            _mp_enc(k, out)
            _mp_enc(v, out)
    else:
        raise TypeError(f"unsupported MessagePack type: {type(obj).__name__}")


def mp_decode(buf: bytes) -> Tuple[Any, int]:
    """Decode one MessagePack value from buf; returns (value, bytes_consumed)."""
    return _mp_dec(buf, 0)


def _mp_dec(buf: bytes, pos: int) -> Tuple[Any, int]:
    if pos >= len(buf):
        raise ValueError("truncated MessagePack buffer")
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 0x100, pos
    if 0x80 <= b <= 0x8F:
        return _mp_dec_map(buf, pos, b & 0x0F)
    if 0x90 <= b <= 0x9F:
        return _mp_dec_array(buf, pos, b & 0x0F)
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        end = pos + n
        if end > len(buf):
            raise ValueError("truncated fixstr")
        return buf[pos:end].decode("utf-8", errors="replace"), end
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        n = buf[pos]
        pos += 1
        return buf[pos : pos + n], pos + n
    if b == 0xC5:
        (n,) = struct.unpack_from(">H", buf, pos)
        pos += 2
        return buf[pos : pos + n], pos + n
    if b == 0xC6:
        (n,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        return buf[pos : pos + n], pos + n
    if b == 0xCA:
        (v,) = struct.unpack_from(">f", buf, pos)
        return v, pos + 4
    if b == 0xCB:
        (v,) = struct.unpack_from(">d", buf, pos)
        return v, pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        (v,) = struct.unpack_from(">H", buf, pos)
        return v, pos + 2
    if b == 0xCE:
        (v,) = struct.unpack_from(">I", buf, pos)
        return v, pos + 4
    if b == 0xCF:
        (v,) = struct.unpack_from(">Q", buf, pos)
        return v, pos + 8
    if b == 0xD0:
        (v,) = struct.unpack_from(">b", buf, pos)
        return v, pos + 1
    if b == 0xD1:
        (v,) = struct.unpack_from(">h", buf, pos)
        return v, pos + 2
    if b == 0xD2:
        (v,) = struct.unpack_from(">i", buf, pos)
        return v, pos + 4
    if b == 0xD3:
        (v,) = struct.unpack_from(">q", buf, pos)
        return v, pos + 8
    if b == 0xD9:
        n = buf[pos]
        pos += 1
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xDA:
        (n,) = struct.unpack_from(">H", buf, pos)
        pos += 2
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xDB:
        (n,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        return buf[pos : pos + n].decode("utf-8", errors="replace"), pos + n
    if b == 0xDC:
        (n,) = struct.unpack_from(">H", buf, pos)
        return _mp_dec_array(buf, pos + 2, n)
    if b == 0xDD:
        (n,) = struct.unpack_from(">I", buf, pos)
        return _mp_dec_array(buf, pos + 4, n)
    if b == 0xDE:
        (n,) = struct.unpack_from(">H", buf, pos)
        return _mp_dec_map(buf, pos + 2, n)
    if b == 0xDF:
        (n,) = struct.unpack_from(">I", buf, pos)
        return _mp_dec_map(buf, pos + 4, n)
    raise ValueError(f"unsupported MessagePack tag {b:#x} at offset {pos - 1}")


def _mp_dec_array(buf: bytes, pos: int, n: int) -> Tuple[List[Any], int]:
    arr: List[Any] = []
    for _ in range(n):
        v, pos = _mp_dec(buf, pos)
        arr.append(v)
    return arr, pos


def _mp_dec_map(buf: bytes, pos: int, n: int) -> Tuple[dict, int]:
    mp = {}
    for _ in range(n):
        k, pos = _mp_dec(buf, pos)
        v, pos = _mp_dec(buf, pos)
        if isinstance(k, bytes):
            k = k.decode("utf-8", errors="replace")
        mp[k] = v
    return mp, pos


class AhNumEncoder:
    """Matches AdaptiveAhNumVerifier in protocol.rs (step 0x02 or 0xe1)."""

    def __init__(self, step: int = 0x02) -> None:
        self.step = step & 0xFF
        self.cur = self.step

    def reset(self) -> None:
        self.cur = self.step

    def next_trailer(self, wire: str) -> bytes:
        if wire == "cptR":
            return b""
        val = self.cur
        self.cur = (self.cur + self.step) & 0xFF
        return bytes(((val >> 4) & 0x0F, val & 0x0F))


def encode_c2s(wire: str, args: List[Any], ah: AhNumEncoder) -> bytes:
    """Encode a C2S packet [wire, ...args] + 2-byte ahNum nibble trailer."""
    return mp_encode([wire, *args]) + ah.next_trailer(wire)


def decode_s2c(payload: bytes) -> Tuple[str, List[Any]]:
    """Strip the mandatory 2-byte S2C trailer and decode [wire, ...args]."""
    if len(payload) < 2:
        raise ValueError(f"S2C frame too short: {len(payload)} bytes")
    body = payload[:-2]
    val, _ = mp_decode(body)
    if not isinstance(val, list) or not val or not isinstance(val[0], str):
        raise ValueError(f"unexpected S2C payload shape: {type(val).__name__}")
    return val[0], val[1:]


class WsClient:
    """Minimal blocking/timeout RFC 6455 WebSocket client (ws:// and wss://)."""

    _GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(
        self,
        url: str,
        origin: Optional[str] = None,
        timeout_s: float = 10.0,
        proxy_url: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.url = url
        self.origin = origin
        self.timeout_s = timeout_s
        self.proxy_url = proxy_url
        self.extra_headers: Dict[str, str] = dict(extra_headers) if extra_headers else {}
        self.sock: Optional[socket.socket] = None
        self.buf = bytearray()
        self.closed = False
        self.close_code: Optional[int] = None

    def connect(self) -> None:
        parsed = urlparse(self.url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        if self.proxy_url:
            p_parsed = urlparse(self.proxy_url)
            if p_parsed.scheme not in ("http", "https") or not p_parsed.hostname:
                raise ValueError(f"invalid proxy_url: {self.proxy_url!r}")
            p_port = p_parsed.port or (443 if p_parsed.scheme == "https" else 80)
            raw = socket.create_connection((p_parsed.hostname, p_port), timeout=self.timeout_s)
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if p_parsed.scheme == "https":
                p_ctx = ssl.create_default_context()
                raw = p_ctx.wrap_socket(raw, server_hostname=p_parsed.hostname)
            c_headers = [
                f"CONNECT {host}:{port} HTTP/1.1",
                f"Host: {host}:{port}",
            ]
            if p_parsed.username is not None:
                creds = f"{p_parsed.username}:{p_parsed.password or ''}".encode("utf-8")
                c_headers.append(f"Proxy-Authorization: Basic {base64.b64encode(creds).decode('ascii')}")
            raw.sendall(("\r\n".join(c_headers) + "\r\n\r\n").encode("ascii"))
            p_buf = bytearray()
            while b"\r\n\r\n" not in p_buf:
                chunk = raw.recv(4096)
                if not chunk:
                    raw.close()
                    raise ConnectionError("EOF during HTTP CONNECT proxy handshake")
                p_buf.extend(chunk)
                if len(p_buf) > 65536:
                    raw.close()
                    raise ConnectionError("HTTP CONNECT proxy response header too large")
            p_idx = p_buf.index(b"\r\n\r\n")
            status_line = bytes(p_buf[:p_idx]).decode("latin-1").split("\r\n", 1)[0]
            parts = status_line.split(" ", 2)
            if len(parts) < 2 or parts[1] != "200":
                raw.close()
                raise ConnectionError(f"HTTP CONNECT proxy rejected {host}:{port}: {status_line}")
            self.buf.extend(p_buf[p_idx + 4 :])
        else:
            raw = socket.create_connection((host, port), timeout=self.timeout_s)
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if use_tls:
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(raw, server_hostname=host)
        else:
            self.sock = raw

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + self._GUID).encode("ascii")).digest()
        ).decode("ascii")
        host_hdr = f"{host}:{port}" if port not in (80, 443) else host
        # A caller that routes through a tunnel or a reverse proxy needs the
        # Host header to name the vhost, not the loopback address it dialled.
        # An explicit Host in extra_headers replaces the derived one: a second
        # Host header would be read as the first one by most servers.
        host_hdr = self.extra_headers.get("Host", host_hdr)
        headers = [
            f"GET {target} HTTP/1.1",
            f"Host: {host_hdr}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if self.origin:
            headers.append(f"Origin: {self.origin}")
        for h_name, h_val in self.extra_headers.items():
            if h_name.lower() == "host":
                continue  # already emitted above
            if "\r" in h_name or "\n" in h_name or "\r" in h_val or "\n" in h_val:
                raise ValueError(f"invalid CRLF in WebSocket header {h_name!r}")
            headers.append(f"{h_name}: {h_val}")
        req = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii")
        self.sock.sendall(req)

        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("EOF during WebSocket handshake")
            self.buf.extend(chunk)
            if len(self.buf) > 65536:
                raise ConnectionError("WebSocket handshake header too large")

        idx = self.buf.index(b"\r\n\r\n")
        raw_hdr = bytes(self.buf[:idx]).decode("latin-1")
        del self.buf[: idx + 4]
        lines = raw_hdr.split("\r\n")
        if " 101 " not in lines[0]:
            raise ConnectionError(f"WebSocket upgrade rejected: {lines[0]}")
        hdr_map = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                hdr_map[k.strip().lower()] = v.strip()
        got_accept = hdr_map.get("sec-websocket-accept", "")
        if got_accept != expected_accept:
            raise ConnectionError(
                f"Sec-WebSocket-Accept mismatch: got {got_accept!r}, expected {expected_accept!r}"
            )
        self.closed = False
        self.close_code = None

    def _recv_exact(self, n: int, timeout_s: Optional[float] = None) -> bytes:
        assert self.sock is not None
        if len(self.buf) >= n:
            out = bytes(self.buf[:n])
            del self.buf[:n]
            return out
        self.sock.settimeout(timeout_s if timeout_s is not None else self.timeout_s)
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise ConnectionError("WebSocket EOF")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def recv_frame(self, timeout_s: float = 0.01) -> Optional[Tuple[int, bytes]]:
        """Read one frame if available within timeout_s; returns None on timeout."""
        if self.sock is None or self.closed:
            return None
        if len(self.buf) < 2:
            r, _, _ = select.select([self.sock], [], [], timeout_s)
            if not r:
                return None
            self.sock.settimeout(self.timeout_s)
            try:
                chunk = self.sock.recv(65536)
            except (socket.timeout, BlockingIOError):
                return None
            if not chunk:
                self.closed = True
                return None
            self.buf.extend(chunk)
        if len(self.buf) < 2:
            return None
        hdr = self._recv_exact(2, timeout_s=self.timeout_s)
        opcode = hdr[0] & 0x0F
        masked = (hdr[1] & 0x80) != 0
        length = hdr[1] & 0x7F
        if length == 126:
            (length,) = struct.unpack(">H", self._recv_exact(2))
        elif length == 127:
            (length,) = struct.unpack(">Q", self._recv_exact(8))
        mask = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length) if length > 0 else b""
        if masked:
            payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        if opcode == 0x08:
            if len(payload) >= 2:
                (self.close_code,) = struct.unpack(">H", payload[:2])
            self.closed = True
            return (0x08, payload)
        if opcode == 0x09:
            self.send_frame(0x0A, payload)
            return None
        return (opcode, payload)

    def send_frame(self, opcode: int, payload: bytes) -> None:
        if self.sock is None or self.closed:
            return
        hdr = bytearray()
        hdr.append(0x80 | (opcode & 0x0F))
        n = len(payload)
        if n < 126:
            hdr.append(0x80 | n)
        elif n <= 0xFFFF:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack(">H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack(">Q", n))
        mask = os.urandom(4)
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def send_binary(self, payload: bytes) -> None:
        self.send_frame(0x02, payload)

    def close(self, code: int = 1000) -> None:
        if self.sock is None:
            return
        if not self.closed:
            try:
                self.send_frame(0x08, struct.pack(">H", code))
            except OSError:
                pass
        self.closed = True
        self.close_code = code
        try:
            self.sock.close()
        except OSError:
            pass
        self.sock = None
