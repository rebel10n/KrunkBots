#!/usr/bin/env python3
"""Server-state label derivation and consistency verification for KrunkNative shards.

Derives per-player and per-session labels strictly from server state (never behavior
heuristics):
  - player_id >= SIM_PLAYER_ID_BASE (900_000, engine/kr-server/src/simbots.rs:212)
  - explicit server sim_agent_ids / bot_session_ids / bot_list roster
  - server Room.clients membership
  - synthetic / source / human_proof attestation fields

Fails closed with LabelMismatchError whenever a shard claims human while server
state identifies the actor as a bot.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# Exact constant from rebel10n/KrunkRust aeda227 (engine/kr-server/src/simbots.rs:98)
SIM_PLAYER_ID_BASE = 10_000

LABEL_BOT = "bot"
LABEL_BOT_FLEET = "bot_fleet"
LABEL_HUMAN_VERIFIED = "human_verified"
LABEL_HUMAN_UNATTESTED = "human_unattested"
LABEL_UNVERIFIED = "unverified"


class LabelMismatchError(ValueError):
    """Raised when a shard claims human but server state identifies a bot."""


@dataclass
class ServerStateSnapshot:
    """Authoritative server-side actor table used to prove labels."""

    sim_agent_ids: Set[int] = field(default_factory=set)
    bot_session_ids: Set[str] = field(default_factory=set)
    fleet_bot_ids: Set[int] = field(default_factory=set)
    fleet_bot_sessions: Set[str] = field(default_factory=set)
    room_client_ids: Set[int] = field(default_factory=set)
    bot_flags: Dict[str, Any] = field(default_factory=dict)
    bot_roster: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    source_desc: str = "sim_player_id_base_only"

    @classmethod
    def from_json_file(cls, path: Path) -> "ServerStateSnapshot":
        data = json.loads(path.read_text(encoding="utf-8"))
        sim_ids = {int(x) for x in data.get("sim_agent_ids", [])}
        bot_sids = {str(x) for x in data.get("bot_session_ids", [])}
        fleet_ids = {int(x) for x in data.get("fleet_bot_ids", [])}
        fleet_sids = {str(x) for x in data.get("fleet_bot_sessions", [])}
        client_ids = {int(x) for x in data.get("room_client_ids", [])}
        roster: Dict[int, Dict[str, Any]] = {}
        for entry in data.get("bot_roster", []):
            if isinstance(entry, dict) and "player_id" in entry:
                pid = int(entry["player_id"])
                roster[pid] = entry
                if entry.get("bot_kind") == "fleet":
                    fleet_ids.add(pid)
                else:
                    sim_ids.add(pid)
        return cls(
            sim_agent_ids=sim_ids,
            bot_session_ids=bot_sids,
            fleet_bot_ids=fleet_ids,
            fleet_bot_sessions=fleet_sids,
            room_client_ids=client_ids,
            bot_flags=dict(data.get("bot_flags", {})),
            bot_roster=roster,
            source_desc=str(data.get("source_desc", f"file:{path.name}")),
        )


def open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "rt", encoding="utf-8")


def _has_crypto_human_proof(rec: Dict[str, Any]) -> bool:
    proof = rec.get("human_proof")
    if not isinstance(proof, dict):
        return False
    if proof.get("attested_env") is not True or proof.get("origin_verified") is not True:
        return False
    if proof.get("crypto_verified") is not True:
        return False
    nonce = proof.get("session_nonce")
    if not isinstance(nonce, str) or len(nonce.strip()) < 8:
        return False
    row_nonce = rec.get("session_nonce")
    if row_nonce is not None and row_nonce != nonce:
        return False
    return True


def classify_record(
    rec: Dict[str, Any],
    server_state: ServerStateSnapshot,
    source_path: str = "<memory>",
    lineno: int = 0,
) -> Tuple[str, str]:
    """Classify one trajectory record strictly from server state.

    Returns (label, basis). Raises LabelMismatchError if the record claims human
    while server state marks the actor as a bot.
    """
    pid_raw = rec.get("player_id")
    pid = int(pid_raw) if isinstance(pid_raw, (int, float)) and not isinstance(pid_raw, bool) else -1
    session_id = str(rec.get("session_id", ""))
    claims_human = rec.get("is_human") is True or rec.get("label") in (
        LABEL_HUMAN_VERIFIED,
        LABEL_HUMAN_UNATTESTED,
        "human",
    )
    source = str(rec.get("source", ""))
    synthetic = rec.get("synthetic")

    bot_reasons: List[str] = []
    if pid in server_state.fleet_bot_ids:
        bot_reasons.append("in_peer_fleet_bot_ids")
    if session_id and session_id in server_state.fleet_bot_sessions:
        bot_reasons.append("in_peer_fleet_bot_sessions")
    if pid >= SIM_PLAYER_ID_BASE:
        bot_reasons.append(f"player_id>={SIM_PLAYER_ID_BASE}")
    if pid in server_state.sim_agent_ids:
        bot_reasons.append("in_server_sim_agent_ids")
    if pid in server_state.bot_roster:
        bot_reasons.append("in_server_bot_roster")
    if session_id and session_id in server_state.bot_session_ids:
        bot_reasons.append("in_server_bot_session_ids")
    if rec.get("is_bot") is True:
        bot_reasons.append("record_is_bot_true")
    if source in ("simbot", "fleet_bot"):
        bot_reasons.append(f"source=={source}")

    if bot_reasons:
        reason = ",".join(bot_reasons)
        if claims_human:
            raise LabelMismatchError(
                f"{source_path}:{lineno}: shard claims human (is_human={rec.get('is_human')!r}, "
                f"label={rec.get('label')!r}) but server state marks bot ({reason}) "
                f"for player_id={pid}, session_id={session_id!r}"
            )
        return LABEL_BOT, reason

    if synthetic is True:
        if claims_human:
            raise LabelMismatchError(
                f"{source_path}:{lineno}: shard claims human while synthetic=true "
                f"for player_id={pid}, session_id={session_id!r}"
            )
        return LABEL_BOT, "synthetic_true"

    in_room_clients = pid in server_state.room_client_ids if server_state.room_client_ids else None
    if claims_human and synthetic is False and source == "server_auth":
        if in_room_clients is False:
            raise LabelMismatchError(
                f"{source_path}:{lineno}: shard claims human but player_id={pid} is absent from server room_client_ids"
            )
        if _has_crypto_human_proof(rec):
            return LABEL_HUMAN_VERIFIED, "server_auth+crypto_verified+session_nonce"
        return LABEL_HUMAN_UNATTESTED, "server_auth_pre_fix_bridge_missing_crypto_proof"

    return LABEL_UNVERIFIED, f"source={source or 'missing'},synthetic={synthetic!r}"


def verify_shard_labels(
    shard_path: Path,
    server_state: Optional[ServerStateSnapshot] = None,
) -> Dict[str, Any]:
    """Scan an entire shard, prove every row label, and enforce consistency."""
    state = server_state or ServerStateSnapshot()
    counts: Dict[str, int] = {
        LABEL_BOT: 0,
        LABEL_HUMAN_VERIFIED: 0,
        LABEL_HUMAN_UNATTESTED: 0,
        LABEL_UNVERIFIED: 0,
    }
    bases: Set[str] = set()
    rows = 0
    dropped_values: List[Optional[int]] = []
    non_monotonic_t_ms = 0
    duplicate_input_seq = 0
    prev_t_ms: Optional[int] = None
    seen_seqs: Set[int] = set()
    first_t_ms: Optional[int] = None
    last_t_ms: Optional[int] = None
    first_meta: Dict[str, Any] = {}
    has_nonce = False
    has_crypto_verified_true = False
    has_dropped_field = False

    with open_jsonl(shard_path) as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"{shard_path}:{lineno}: expected JSON object")
            rows += 1
            if rows == 1:
                first_meta = {
                    "schema_version": rec.get("schema_version"),
                    "session_id": rec.get("session_id"),
                    "room_id": rec.get("room_id"),
                    "match_id": rec.get("match_id"),
                    "round_id": rec.get("round_id"),
                    "player_id": rec.get("player_id"),
                    "map_name": rec.get("map_name"),
                    "source": rec.get("source"),
                    "synthetic": rec.get("synthetic"),
                }
            label, basis = classify_record(rec, state, str(shard_path), lineno)
            counts[label] += 1
            bases.add(basis)

            if "dropped_samples" in rec:
                has_dropped_field = True
                ds = rec["dropped_samples"]
                if isinstance(ds, int) and not isinstance(ds, bool):
                    dropped_values.append(ds)
                else:
                    dropped_values.append(-1)

            if rec.get("session_nonce") or (
                isinstance(rec.get("human_proof"), dict) and rec["human_proof"].get("session_nonce")
            ):
                has_nonce = True
            if rec.get("crypto_verified") is True or (
                isinstance(rec.get("human_proof"), dict) and rec["human_proof"].get("crypto_verified") is True
            ):
                has_crypto_verified_true = True

            t_val = rec.get("t_ms")
            if isinstance(t_val, (int, float)) and not isinstance(t_val, bool):
                ti = int(t_val)
                if first_t_ms is None:
                    first_t_ms = ti
                last_t_ms = ti
                if prev_t_ms is not None and ti < prev_t_ms:
                    non_monotonic_t_ms += 1
                prev_t_ms = ti

            seq_val = rec.get("input_seq")
            if isinstance(seq_val, int) and not isinstance(seq_val, bool):
                if seq_val in seen_seqs:
                    duplicate_input_seq += 1
                seen_seqs.add(seq_val)

    # Pick dominant label; mixed labels inside a single shard are flagged.
    nonzero_labels = [k for k, v in counts.items() if v > 0]
    if len(nonzero_labels) == 1:
        shard_label = nonzero_labels[0]
    elif not nonzero_labels:
        shard_label = LABEL_UNVERIFIED
    else:
        shard_label = "mixed"

    max_dropped: Optional[int] = max(dropped_values) if dropped_values else None
    reject_reasons: List[str] = []
    if rows == 0:
        reject_reasons.append("empty_shard")
    if non_monotonic_t_ms > 0:
        reject_reasons.append(f"non_monotonic_t_ms({non_monotonic_t_ms})")
    if duplicate_input_seq > 0:
        reject_reasons.append(f"duplicate_input_seq({duplicate_input_seq})")
    if max_dropped is not None and max_dropped != 0:
        reject_reasons.append(f"nonzero_dropped_samples({max_dropped})")

    human_only_reasons = list(reject_reasons)
    if not has_nonce:
        human_only_reasons.append("missing_session_nonce")
    if not has_crypto_verified_true:
        human_only_reasons.append("crypto_verified_not_true")
    if shard_label != LABEL_HUMAN_VERIFIED:
        human_only_reasons.append(f"label_is_{shard_label}")

    return {
        "path": str(shard_path),
        "rows": rows,
        "label": shard_label,
        "label_counts": counts,
        "label_basis": sorted(bases),
        "meta": first_meta,
        "first_t_ms": first_t_ms,
        "last_t_ms": last_t_ms,
        "duration_ms": (last_t_ms - first_t_ms) if (first_t_ms is not None and last_t_ms is not None) else 0,
        "non_monotonic_t_ms": non_monotonic_t_ms,
        "duplicate_input_seq": duplicate_input_seq,
        "has_dropped_field": has_dropped_field,
        "dropped_samples": max_dropped,
        "has_session_nonce": has_nonce,
        "has_crypto_verified_true": has_crypto_verified_true,
        "compile_eligible": len(reject_reasons) == 0,
        "compile_reject_reason": ";".join(reject_reasons) if reject_reasons else None,
        "human_only_eligible": len(human_only_reasons) == 0,
        "human_only_reject_reason": ";".join(human_only_reasons) if human_only_reasons else None,
    }


def _run_self_test() -> int:
    """Prove the consistency check catches deliberately mislabelled shards."""
    cases: List[Tuple[str, Dict[str, Any], ServerStateSnapshot, bool]] = [
        (
            "bot_id_claiming_human",
            {"player_id": SIM_PLAYER_ID_BASE + 7, "session_id": "s1", "is_human": True, "source": "server_auth", "synthetic": False},
            ServerStateSnapshot(),
            True,
        ),
        (
            "sim_agent_table_claiming_human",
            {"player_id": 42, "session_id": "s2", "is_human": True, "source": "server_auth", "synthetic": False},
            ServerStateSnapshot(sim_agent_ids={42}),
            True,
        ),
        (
            "bot_roster_claiming_human",
            {"player_id": 99, "session_id": "s3", "label": "human", "source": "server_auth", "synthetic": False},
            ServerStateSnapshot(bot_roster={99: {"player_id": 99, "tier": "normal"}}),
            True,
        ),
        (
            "valid_bot_row",
            {"player_id": SIM_PLAYER_ID_BASE + 1, "session_id": "s4", "is_human": False, "source": "simbot", "synthetic": True},
            ServerStateSnapshot(),
            False,
        ),
        (
            "pre_fix_bridge_human_unattested",
            {"player_id": 1548, "session_id": "s5", "is_human": True, "source": "server_auth", "synthetic": False},
            ServerStateSnapshot(),
            False,
        ),
    ]
    for name, rec, state, expect_fail in cases:
        try:
            label, basis = classify_record(rec, state, "selftest", 1)
            if expect_fail:
                print(f"[FAIL] {name}: expected LabelMismatchError, got ({label}, {basis})", file=sys.stderr)
                return 1
            print(f"[PASS] {name}: label={label} basis={basis}")
        except LabelMismatchError as exc:
            if not expect_fail:
                print(f"[FAIL] {name}: unexpected LabelMismatchError: {exc}", file=sys.stderr)
                return 1
            print(f"[PASS] {name}: caught mismatch ({exc})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Verify server-state labels for KrunkNative shards")
    p.add_argument("--shards", type=Path, nargs="*", default=[], help="Shard files to verify")
    p.add_argument("--server-state", type=Path, default=None, help="Optional JSON ServerStateSnapshot")
    p.add_argument("--self-test", action="store_true", help="Run mislabelled-shard rejection self-test")
    args = p.parse_args()

    if args.self_test:
        return _run_self_test()

    if not args.shards:
        p.error("provide --shards or --self-test")

    state = ServerStateSnapshot.from_json_file(args.server_state) if args.server_state else ServerStateSnapshot()
    for sp in args.shards:
        info = verify_shard_labels(sp, state)
        print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
