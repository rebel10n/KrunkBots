#!/usr/bin/env python3
"""Private server-side peer-bot registry for separating bots from real humans.

Tracks both:
  - bot_server: server-managed NextBots / sim agents
  - bot_fleet:  our own fleet/sleeper/probe test bots running in live or mass-test lobbies

Never broadcast to game clients (zero NET_PLAYER_INFO_BOT / DOM / scoreboard leak).
Persisted with mode 0600 so client-side code cannot read the roster.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from capture_labels import (
    LABEL_HUMAN_UNATTESTED,
    LABEL_HUMAN_VERIFIED,
    LabelMismatchError,
    SIM_PLAYER_ID_BASE,
    ServerStateSnapshot,
)

ROLE_BOT_SERVER = "bot_server"
ROLE_BOT_FLEET = "bot_fleet"
ROLE_HUMAN_VERIFIED = LABEL_HUMAN_VERIFIED
ROLE_HUMAN_UNATTESTED = LABEL_HUMAN_UNATTESTED


@dataclass
class PeerBotEntry:
    lobby_id: str
    port: int
    player_uid: int
    session_id: str
    bot_kind: str  # "server" | "fleet"
    name: str = ""
    player_class: int = -1
    archetype: str = ""


@dataclass
class PeerBotRegistry:
    schema_version: int = 1
    entries: List[PeerBotEntry] = field(default_factory=list)

    def register(
        self,
        *,
        lobby_id: str,
        port: int,
        player_uid: int,
        session_id: str,
        bot_kind: str,
        name: str = "",
        player_class: int = -1,
        archetype: str = "",
    ) -> None:
        if bot_kind not in ("server", "fleet"):
            raise ValueError(f"invalid bot_kind: {bot_kind!r}")
        for e in self.entries:
            if e.lobby_id == lobby_id and e.player_uid == player_uid and e.session_id == session_id:
                return
        self.entries.append(
            PeerBotEntry(
                lobby_id=lobby_id,
                port=int(port),
                player_uid=int(player_uid),
                session_id=str(session_id),
                bot_kind=bot_kind,
                name=str(name),
                player_class=int(player_class),
                archetype=str(archetype),
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "entry_count": len(self.entries),
            "server_bot_count": sum(1 for e in self.entries if e.bot_kind == "server"),
            "fleet_bot_count": sum(1 for e in self.entries if e.bot_kind == "fleet"),
            "entries": [
                {
                    "lobby_id": e.lobby_id,
                    "port": e.port,
                    "player_uid": e.player_uid,
                    "session_id": e.session_id,
                    "bot_kind": e.bot_kind,
                    "name": e.name,
                    "player_class": e.player_class,
                    "archetype": e.archetype,
                }
                for e in self.entries
            ],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "PeerBotRegistry":
        data = json.loads(path.read_text(encoding="utf-8"))
        reg = cls(schema_version=int(data.get("schema_version", 1)))
        for row in data.get("entries", []):
            reg.register(
                lobby_id=str(row["lobby_id"]),
                port=int(row["port"]),
                player_uid=int(row["player_uid"]),
                session_id=str(row["session_id"]),
                bot_kind=str(row["bot_kind"]),
                name=str(row.get("name", "")),
                player_class=int(row.get("player_class", -1)),
                archetype=str(row.get("archetype", "")),
            )
        return reg

    def to_server_state_snapshot(self, lobby_id: Optional[str] = None) -> ServerStateSnapshot:
        sim_ids = set()
        bot_sids = set()
        fleet_ids = set()
        fleet_sids = set()
        roster: Dict[int, Dict[str, Any]] = {}
        for e in self.entries:
            if lobby_id is not None and e.lobby_id != lobby_id:
                continue
            roster[e.player_uid] = {
                "player_id": e.player_uid,
                "session_id": e.session_id,
                "bot_kind": e.bot_kind,
                "lobby_id": e.lobby_id,
                "archetype": e.archetype,
            }
            if e.bot_kind == "fleet":
                fleet_ids.add(e.player_uid)
                if e.session_id:
                    fleet_sids.add(e.session_id)
            else:
                sim_ids.add(e.player_uid)
                if e.session_id:
                    bot_sids.add(e.session_id)
        return ServerStateSnapshot(
            sim_agent_ids=sim_ids,
            bot_session_ids=bot_sids,
            fleet_bot_ids=fleet_ids,
            fleet_bot_sessions=fleet_sids,
            bot_roster=roster,
            source_desc="peer_bot_registry",
        )


def classify_actor(
    registry: PeerBotRegistry,
    lobby_id: str,
    player_uid: int,
    session_id: str,
    *,
    is_human_claim: bool = False,
    crypto_verified: bool = False,
    fail_closed: bool = True,
) -> Tuple[str, str]:
    """Classify one actor strictly from the private registry + attestation."""
    for e in registry.entries:
        if e.lobby_id != lobby_id:
            continue
        if (player_uid >= 0 and e.player_uid == player_uid) or (session_id and e.session_id == session_id):
            role = ROLE_BOT_FLEET if e.bot_kind == "fleet" else ROLE_BOT_SERVER
            if is_human_claim and fail_closed:
                raise LabelMismatchError(
                    f"actor spoofed is_human=true in lobby={lobby_id} uid={player_uid} "
                    f"session_id={session_id!r} but registry marks {role}"
                )
            return role, f"registry:{role}"

    if player_uid >= SIM_PLAYER_ID_BASE:
        if is_human_claim and fail_closed:
            raise LabelMismatchError(
                f"actor spoofed is_human=true in lobby={lobby_id} uid={player_uid} "
                f"with uid>={SIM_PLAYER_ID_BASE}"
            )
        return ROLE_BOT_SERVER, f"player_uid>={SIM_PLAYER_ID_BASE}"

    if is_human_claim and crypto_verified:
        return ROLE_HUMAN_VERIFIED, "not_in_bot_registry+crypto_verified"
    return ROLE_HUMAN_UNATTESTED, "not_in_bot_registry+unattested"


def split_records_human_vs_bot(
    registry: PeerBotRegistry,
    records: Iterable[Dict[str, Any]],
    *,
    fail_closed: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split raw trajectory rows into isolated buckets so bots never contaminate human data."""
    buckets: Dict[str, List[Dict[str, Any]]] = {
        ROLE_BOT_SERVER: [],
        ROLE_BOT_FLEET: [],
        ROLE_HUMAN_VERIFIED: [],
        ROLE_HUMAN_UNATTESTED: [],
    }
    for rec in records:
        lobby_id = str(rec.get("lobby_id") or rec.get("room_id") or "")
        pid = int(rec.get("player_id", rec.get("player_uid", -1)))
        sid = str(rec.get("session_id", ""))
        proof = rec.get("human_proof") if isinstance(rec.get("human_proof"), dict) else {}
        crypto_ok = bool(proof.get("crypto_verified") is True and proof.get("origin_verified") is True)
        role, basis = classify_actor(
            registry,
            lobby_id,
            pid,
            sid,
            is_human_claim=bool(rec.get("is_human") is True),
            crypto_verified=crypto_ok,
            fail_closed=fail_closed,
        )
        tagged = dict(rec)
        tagged["_peer_role"] = role
        tagged["_peer_basis"] = basis
        buckets[role].append(tagged)
    return buckets
