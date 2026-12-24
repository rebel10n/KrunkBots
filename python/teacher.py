#!/usr/bin/env python3
"""KrunkNative 5-account parallel Gemini teacher and judge scheduler.

Dispatches structured-output teacher and authenticity-judge jobs across up to
five Gemini API accounts with round-robin selection, per-key rate limiting,
quota-aware exponential backoff with jitter, strict JSON schema validation with
repair retries, prompt versioning, and a resumable SQLite job queue under
/home/dev/.cache/krunkbots.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

try:
    import httpx
except ImportError:  # pragma: no cover - fallback when httpx is absent
    httpx = None  # type: ignore[assignment]

try:
    import websockets
except ImportError:  # pragma: no cover - fallback when websockets is absent
    websockets = None  # type: ignore[assignment]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "accounts.example.json"
DEFAULT_CREDENTIALS_PATH = Path("/home/dev/.cache/krunkbots/gemini_keys.json")
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent.parent / "docs" / "teacher_report.md"
VALID_ACCOUNT_KINDS = ("api_key", "cli_profile", "browser_profile")
FIVE_SLOT_NAMES = ("ultra_1", "ultra_2", "ultra_3", "ultra_4", "ultra_5")
GEMINI_CLI_BIN = shutil.which("gemini") or "/home/dev/.local/opt/node/bin/gemini"
IDEAL_FLAT_BHOP_MS = 966.6667
VALID_MOVE_KEYS = ("W", "WA", "WD", "A", "D", "S", "SA", "SD", "NONE")
VALID_GEOMETRY_CLASSES = (
    "open_lane",
    "corner_90_left",
    "corner_90_right",
    "ramp_up",
    "ramp_down",
    "low_ceiling",
    "narrow_doorway",
    "ledge_drop",
    "hazard_zone",
)
VALID_VERDICTS = ("human_like", "borderline", "machine_optimal")
VALID_SEVERITIES = ("low", "medium", "high")
VALID_SHIFT_DIRECTIONS = ("too_low", "too_high", "too_narrow", "too_wide", "aligned")

# Default human bhop reference distribution for KrunkNative slide-hopping.
DEFAULT_HUMAN_REFERENCE_STATS: dict[str, Any] = {
    "source": "krunknative_human_bhop_ref_v1",
    "tick_rate_hz": 60,
    "ground_dwell_ms_p50": 33.0,
    "ground_dwell_ms_p90": 84.0,
    "ground_dwell_ms_std": 26.0,
    "yaw_rate_std_deg_s": 145.0,
    "yaw_jerk_max_deg_s2": 3200.0,
    "slide_miss_rate": 0.08,
    "hesitation_rate": 0.06,
    "air_strafe_sync_ratio": 0.78,
    "mean_speed_ups": 168.0,
    "speed_std_ups": 24.0,
}

# Verified current Gemini API model IDs (checked via gemini-api-docs MCP on 2026-12-24).
VERIFIED_CURRENT_MODELS: dict[str, str] = {
    "gemini-4-carbon": "Frontier reasoning model (trajectory critique and reward shaping).",
    "gemini-4-neon": "Frontier intelligence with fast completion (synthetic demonstrations).",
    "gemini-helium": "Fast, token-efficient default (high-volume authenticity judging).",
    "gemini-4-hydrogen": "Fast general-purpose model (available on all plans including Free).",
    "gemini-3.5-flash-lite": "Lowest-cost high-throughput 3.5 model.",
    "gemini-decision-2": "Calibrated yes/no, choice, and rubric scoring via v1beta Decisions API.",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


# ---------------------------------------------------------------------------
# Prompt specifications and JSON schemas (versioned for dataset reproducibility)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PromptSpec:
    job_type: str
    version: str
    system_instruction: str
    response_schema: dict[str, Any]

    @property
    def digest(self) -> str:
        canonical = json.dumps(
            {
                "job_type": self.job_type,
                "version": self.version,
                "system_instruction": self.system_instruction,
                "response_schema": self.response_schema,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256_hex(canonical)[:16]


SYNTHETIC_DEMO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "object",
            "properties": {
                "intent_plan": {"type": "string"},
                "human_imperfection_notes": {"type": "string"},
                "risk_assessment": {"type": "string"},
            },
            "required": ["intent_plan", "human_imperfection_notes", "risk_assessment"],
        },
        "action_sequence": {
            "type": "array",
            "minItems": 4,
            "maxItems": 40,
            "items": {
                "type": "object",
                "properties": {
                    "dt_ms": {"type": "integer", "minimum": 8, "maximum": 100},
                    "move_key": {"type": "string", "enum": list(VALID_MOVE_KEYS)},
                    "jump": {"type": "boolean"},
                    "crouch": {"type": "boolean"},
                    "yaw_delta_deg": {"type": "number", "minimum": -45.0, "maximum": 45.0},
                    "imperfection_tag": {"type": "string"},
                },
                "required": [
                    "dt_ms",
                    "move_key",
                    "jump",
                    "crouch",
                    "yaw_delta_deg",
                    "imperfection_tag",
                ],
            },
        },
        "expected_exit_speed_ups": {"type": "number", "minimum": 0.0, "maximum": 400.0},
    },
    "required": ["reasoning", "action_sequence", "expected_exit_speed_ups"],
}

TRAJECTORY_CRITIQUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "realism_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "verdict": {"type": "string", "enum": list(VALID_VERDICTS)},
        "artifacts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "artifact_type": {"type": "string"},
                    "tick_range": {"type": "string"},
                    "severity": {"type": "string", "enum": list(VALID_SEVERITIES)},
                    "evidence": {"type": "string"},
                },
                "required": ["artifact_type", "tick_range", "severity", "evidence"],
            },
        },
        "reward_shaping": {
            "type": "array",
            "minItems": 1,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "term_name": {"type": "string"},
                    "weight": {"type": "number", "minimum": -10.0, "maximum": 10.0},
                    "formula_hint": {"type": "string"},
                    "target_range": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": [
                    "term_name",
                    "weight",
                    "formula_hint",
                    "target_range",
                    "rationale",
                ],
            },
        },
    },
    "required": ["realism_score", "verdict", "artifacts", "reward_shaping"],
}

AUTHENTICITY_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "accepted": {"type": "boolean"},
        "authenticity_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "distribution_shifts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string"},
                    "reference_band": {"type": "string"},
                    "observed_value": {"type": "string"},
                    "shift_direction": {"type": "string", "enum": list(VALID_SHIFT_DIRECTIONS)},
                    "severity": {"type": "string", "enum": list(VALID_SEVERITIES)},
                    "explanation": {"type": "string"},
                },
                "required": [
                    "metric",
                    "reference_band",
                    "observed_value",
                    "shift_direction",
                    "severity",
                    "explanation",
                ],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["accepted", "authenticity_score", "distribution_shifts", "summary"],
}

PROMPT_SPECS: dict[str, PromptSpec] = {
    "synthetic_demo": PromptSpec(
        job_type="synthetic_demo",
        version="synth_demo_v1.0",
        system_instruction=(
            "You are a KrunkNative movement teacher generating human-like slide-hopping "
            "(bhop) demonstrations for imitation learning. Do NOT generate frame-perfect "
            "TAS or zero-jitter machine-optimal inputs. Include realistic human timing "
            "variance: 16-66 ms ground dwell before jump, imperfect crouch-slide entry or "
            "early release, smooth bell-shaped mouse yaw sweeps with slight over/under-steer, "
            "and occasional micro-hesitations near corners or low ceilings. Keep all "
            "reasoning inside the reasoning object and keep action_sequence strictly "
            "machine-parseable. Output only JSON matching the schema."
        ),
        response_schema=SYNTHETIC_DEMO_SCHEMA,
    ),
    "trajectory_critique": PromptSpec(
        job_type="trajectory_critique",
        version="traj_critique_v1.0",
        system_instruction=(
            "You are a KrunkNative bhop realism critic and RL reward engineer. Inspect "
            "the given movement trajectory for machine-optimal artifacts such as constant "
            "0-16 ms ground dwell, identical tick-to-tick yaw deltas, instantaneous "
            "strafe-key reversals without overlap, zero slide misses, or robotic cadence. "
            "Score realism in [0, 1], list concrete artifacts with tick ranges and evidence, "
            "and propose actionable RL reward-shaping terms with numeric weights and "
            "formulas. Output only JSON matching the schema."
        ),
        response_schema=TRAJECTORY_CRITIQUE_SCHEMA,
    ),
    "authenticity_judge": PromptSpec(
        job_type="authenticity_judge",
        version="auth_judge_v1.1",
        system_instruction=(
            "You are an authenticity judge comparing a candidate KrunkNative bhop "
            "trajectory against human player reference distribution statistics. "
            "Calibration anchor from the 144-episode KrunkNative leaderboard: "
            "native_autobhop has a 0.1% imperfection rate (robotic, machine-optimal, reject), "
            "and simbots_casual_nn has a 99.8% imperfection rate (chaotic, uncontrolled, reject). "
            "The target human-like band is a few percent of deliberate, natural error "
            "(roughly 2% to 12% imperfection rate: variable ground dwell, occasional mistimed "
            "slide or hesitation, smooth curving air-strafe arcs). Decide whether the "
            "trajectory is accepted as human-plausible (accepted=true requires "
            "authenticity_score >= 0.65 and no high-severity machine-optimal or chaotic shift). "
            "Identify every metric whose distribution shifted relative to the human "
            "reference band and explain why. Output only JSON matching the schema."
        ),
        response_schema=AUTHENTICITY_JUDGE_SCHEMA,
    ),
}


def build_prompt_input(job_type: str, payload: dict[str, Any], repair_error: str | None = None) -> str:
    if job_type == "synthetic_demo":
        prompt = (
            "Generate a human-like KrunkNative slide-hop (bhop) action sequence for this "
            "state and intent.\n\n"
            f"GAME_STATE_AND_INTENT:\n{json.dumps(payload, indent=2, sort_keys=True)}\n\n"
            "Requirements:\n"
            "- Use 6 to 24 timed steps (dt_ms typically 16, 33, or 50 ms).\n"
            "- Reflect the skill_tier (learning has more ground dwell and missed slides; "
            "clean still has natural mouse curvature and non-zero timing jitter).\n"
            "- Separate all prose explanation inside reasoning; action_sequence must contain "
            "only structured tick inputs."
        )
    elif job_type == "trajectory_critique":
        prompt = (
            "Critique this KrunkNative bhop trajectory for human realism and propose "
            "reward-shaping terms to push a policy away from machine-optimal artifacts.\n\n"
            f"TRAJECTORY_PAYLOAD:\n{json.dumps(payload, indent=2, sort_keys=True)}"
        )
    elif job_type == "authenticity_judge":
        prompt = (
            "Judge whether this candidate KrunkNative bhop trajectory matches the human "
            "reference distribution.\n\n"
            f"CANDIDATE_AND_REFERENCE:\n{json.dumps(payload, indent=2, sort_keys=True)}"
        )
    else:
        raise ValueError(f"Unsupported job_type: {job_type}")

    if repair_error:
        prompt += (
            "\n\nPREVIOUS_OUTPUT_FAILED_SCHEMA_VALIDATION:\n"
            f"{repair_error}\n"
            "Fix every violation and return strictly valid JSON matching the schema."
        )
    return prompt


# ---------------------------------------------------------------------------
# Strict runtime JSON validation (no external jsonschema dependency required)
# ---------------------------------------------------------------------------


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_job_output(job_type: str, data: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["root output must be a JSON object"]

    if job_type == "synthetic_demo":
        reasoning = data.get("reasoning")
        if not isinstance(reasoning, dict):
            errors.append("reasoning must be an object")
        else:
            for key in ("intent_plan", "human_imperfection_notes", "risk_assessment"):
                val = reasoning.get(key)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"reasoning.{key} must be a non-empty string")

        seq = data.get("action_sequence")
        if not isinstance(seq, list) or not (4 <= len(seq) <= 40):
            errors.append("action_sequence must be a list with 4 to 40 items")
        else:
            for idx, item in enumerate(seq):
                if not isinstance(item, dict):
                    errors.append(f"action_sequence[{idx}] must be an object")
                    continue
                dt_ms = item.get("dt_ms")
                if not isinstance(dt_ms, int) or isinstance(dt_ms, bool) or not (8 <= dt_ms <= 100):
                    errors.append(f"action_sequence[{idx}].dt_ms must be int in [8, 100]")
                if item.get("move_key") not in VALID_MOVE_KEYS:
                    errors.append(f"action_sequence[{idx}].move_key invalid: {item.get('move_key')!r}")
                for bkey in ("jump", "crouch"):
                    if not isinstance(item.get(bkey), bool):
                        errors.append(f"action_sequence[{idx}].{bkey} must be bool")
                yd = item.get("yaw_delta_deg")
                if not _is_number(yd) or not (-45.0 <= float(yd) <= 45.0):
                    errors.append(f"action_sequence[{idx}].yaw_delta_deg must be in [-45, 45]")
                tag = item.get("imperfection_tag")
                if not isinstance(tag, str) or not tag.strip():
                    errors.append(f"action_sequence[{idx}].imperfection_tag must be non-empty string")

        exit_speed = data.get("expected_exit_speed_ups")
        if not _is_number(exit_speed) or not (0.0 <= float(exit_speed) <= 400.0):
            errors.append("expected_exit_speed_ups must be a number in [0, 400]")

    elif job_type == "trajectory_critique":
        score = data.get("realism_score")
        if not _is_number(score) or not (0.0 <= float(score) <= 1.0):
            errors.append("realism_score must be a number in [0, 1]")
        if data.get("verdict") not in VALID_VERDICTS:
            errors.append(f"verdict must be one of {VALID_VERDICTS}")
        artifacts = data.get("artifacts")
        if not isinstance(artifacts, list):
            errors.append("artifacts must be a list")
        else:
            for idx, art in enumerate(artifacts):
                if not isinstance(art, dict):
                    errors.append(f"artifacts[{idx}] must be an object")
                    continue
                for skey in ("artifact_type", "tick_range", "evidence"):
                    if not isinstance(art.get(skey), str) or not art[skey].strip():
                        errors.append(f"artifacts[{idx}].{skey} must be non-empty string")
                if art.get("severity") not in VALID_SEVERITIES:
                    errors.append(f"artifacts[{idx}].severity must be in {VALID_SEVERITIES}")

        rewards = data.get("reward_shaping")
        if not isinstance(rewards, list) or not (1 <= len(rewards) <= 10):
            errors.append("reward_shaping must be a list with 1 to 10 items")
        else:
            for idx, rw in enumerate(rewards):
                if not isinstance(rw, dict):
                    errors.append(f"reward_shaping[{idx}] must be an object")
                    continue
                for skey in ("term_name", "formula_hint", "target_range", "rationale"):
                    if not isinstance(rw.get(skey), str) or not rw[skey].strip():
                        errors.append(f"reward_shaping[{idx}].{skey} must be non-empty string")
                w = rw.get("weight")
                if not _is_number(w) or not (-10.0 <= float(w) <= 10.0):
                    errors.append(f"reward_shaping[{idx}].weight must be in [-10, 10]")

    elif job_type == "authenticity_judge":
        if not isinstance(data.get("accepted"), bool):
            errors.append("accepted must be bool")
        score = data.get("authenticity_score")
        if not _is_number(score) or not (0.0 <= float(score) <= 1.0):
            errors.append("authenticity_score must be a number in [0, 1]")
        shifts = data.get("distribution_shifts")
        if not isinstance(shifts, list):
            errors.append("distribution_shifts must be a list")
        else:
            for idx, sh in enumerate(shifts):
                if not isinstance(sh, dict):
                    errors.append(f"distribution_shifts[{idx}] must be an object")
                    continue
                for skey in ("metric", "reference_band", "observed_value", "explanation"):
                    if not isinstance(sh.get(skey), str) or not sh[skey].strip():
                        errors.append(f"distribution_shifts[{idx}].{skey} must be non-empty string")
                if sh.get("shift_direction") not in VALID_SHIFT_DIRECTIONS:
                    errors.append(f"distribution_shifts[{idx}].shift_direction invalid")
                if sh.get("severity") not in VALID_SEVERITIES:
                    errors.append(f"distribution_shifts[{idx}].severity invalid")
        summary = data.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            errors.append("summary must be a non-empty string")
    else:
        errors.append(f"unknown job_type: {job_type}")

    return errors


# ---------------------------------------------------------------------------
# Pluggable authentication layer (never prints, logs, or commits secrets)
# ---------------------------------------------------------------------------


class CredentialStoreError(Exception):
    """Raised when gemini_keys.json is missing, malformed, or unusable."""


@dataclasses.dataclass(frozen=True)
class AccountConfig:
    slot: str
    label: str
    kind: str  # "api_key" or "cli_profile"
    env_var: str | None = None
    rpm_limit: int = 30
    tpm_limit: int = 1_000_000
    enabled: bool = True


class ResolvedCredential:
    """Holds an API key or CLI profile without ever exposing secrets in repr/str."""

    def __init__(self, slot: str, kind: str, source: str, secret: str) -> None:
        self.slot = slot
        self.kind = kind
        self.source = source
        self._secret = secret
        self.fingerprint = sha256_hex(secret)[:8] if secret else ""

    def secret_value(self) -> str:
        return self._secret

    def __repr__(self) -> str:
        return (
            f"ResolvedCredential(slot={self.slot!r}, kind={self.kind!r}, "
            f"source={self.source!r}, fingerprint={self.fingerprint!r})"
        )

    __str__ = __repr__


def _looks_like_placeholder(value: str) -> bool:
    upper = value.strip().upper()
    return (
        not upper
        or upper.startswith("PASTE_")
        or upper.startswith("REPLACE_")
        or upper.startswith("YOUR_")
        or upper in ("CHANGEME", "TODO", "NONE", "NULL", "...")
    )


def default_credentials_template() -> dict[str, Any]:
    return {
        "accounts": [
            {"name": slot, "kind": "api_key", "api_key": f"PASTE_{slot.upper()}_API_KEY"}
            for slot in FIVE_SLOT_NAMES
        ]
    }


def ensure_credentials_file(cred_path: Path) -> bool:
    """Create parent dir and chmod 600 template file if missing. Returns True if newly created."""
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    if cred_path.exists():
        return False
    fd = os.open(str(cred_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(default_credentials_template(), fh, indent=2)
            fh.write("\n")
    finally:
        os.chmod(cred_path, 0o600)
    return True


def load_credentials_store(cred_path: Path, *, auto_create: bool = True) -> tuple[dict[str, dict[str, Any]], bool, list[str]]:
    """Load and strictly validate /home/dev/.cache/krunkbots/gemini_keys.json.

    Raises CredentialStoreError on missing (when auto_create=False) or malformed JSON/shape.
    Never includes secret values in error messages or warnings.
    """
    warnings: list[str] = []
    created = False
    if not cred_path.exists():
        if auto_create:
            created = ensure_credentials_file(cred_path)
            warnings.append(f"created template credentials file at {cred_path} (chmod 600)")
        else:
            raise CredentialStoreError(f"credentials file missing: {cred_path}")

    if not cred_path.is_file():
        raise CredentialStoreError(f"credentials path is not a regular file: {cred_path}")

    mode = stat.S_IMODE(cred_path.stat().st_mode)
    if mode & 0o077:
        warnings.append(f"{cred_path} has permissive mode {oct(mode)}; expected 0600")

    try:
        raw_text = cred_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise CredentialStoreError(f"malformed credentials JSON at {cred_path}: {type(exc).__name__}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("accounts"), list):
        raise CredentialStoreError(
            f"malformed credentials schema at {cred_path}: expected object with 'accounts' list"
        )

    entries_by_name: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(data["accounts"]):
        if not isinstance(entry, dict):
            raise CredentialStoreError(f"malformed credentials entry at index {idx}: expected object")
        name = entry.get("name")
        kind = entry.get("kind")
        if not isinstance(name, str) or not name.strip():
            raise CredentialStoreError(f"malformed credentials entry at index {idx}: missing string 'name'")
        if kind not in VALID_ACCOUNT_KINDS:
            raise CredentialStoreError(
                f"malformed credentials entry for {name!r}: 'kind' must be one of {VALID_ACCOUNT_KINDS}"
            )
        if name in entries_by_name:
            raise CredentialStoreError(f"duplicate account name {name!r} in {cred_path}")
        if kind == "api_key":
            val = entry.get("api_key")
            if val is not None and not isinstance(val, str):
                raise CredentialStoreError(f"malformed 'api_key' for {name!r}: expected string")
        elif kind == "cli_profile":
            val = entry.get("profile_path") or entry.get("profile")
            if val is not None and not isinstance(val, str):
                raise CredentialStoreError(f"malformed cli_profile field for {name!r}: expected string")
        elif kind == "browser_profile":
            for fkey in ("profile_path", "cdp_url", "account_email"):
                val = entry.get(fkey)
                if val is not None and not isinstance(val, str):
                    raise CredentialStoreError(f"malformed {fkey!r} for {name!r}: expected string")
        entries_by_name[name] = entry

    return entries_by_name, created, warnings


class AuthResolver:
    """Single pluggable auth point for all 5 account slots."""

    @staticmethod
    def resolve(
        account: AccountConfig,
        store_entry: dict[str, Any] | None,
        cred_path: Path,
    ) -> tuple[ResolvedCredential | None, list[str]]:
        warnings: list[str] = []
        if not account.enabled:
            return None, ["slot disabled in config"]

        effective_kind = str(store_entry["kind"]) if store_entry and "kind" in store_entry else account.kind

        if effective_kind == "api_key":
            if account.env_var:
                env_val = os.environ.get(account.env_var, "").strip()
                if env_val and not _looks_like_placeholder(env_val):
                    return (
                        ResolvedCredential(
                            slot=account.slot,
                            kind="api_key",
                            source=f"env:{account.env_var}",
                            secret=env_val,
                        ),
                        warnings,
                    )

            if store_entry is not None:
                raw_key = str(store_entry.get("api_key") or "").strip()
                if raw_key and not _looks_like_placeholder(raw_key):
                    return (
                        ResolvedCredential(
                            slot=account.slot,
                            kind="api_key",
                            source=f"file:{cred_path}#accounts[{account.slot}]",
                            secret=raw_key,
                        ),
                        warnings,
                    )
                warnings.append(f"slot {account.slot} in {cred_path} is empty or placeholder")
            else:
                warnings.append(f"slot {account.slot} not present in {cred_path}")
            return None, warnings

        if effective_kind == "cli_profile":
            if not Path(GEMINI_CLI_BIN).is_file() and not shutil.which("gemini"):
                warnings.append("gemini CLI binary not installed")
                return None, warnings
            profile_ref = ""
            if store_entry is not None:
                profile_ref = str(store_entry.get("profile_path") or store_entry.get("profile") or "").strip()
            p = Path(profile_ref) if profile_ref else Path("")
            if profile_ref and not _looks_like_placeholder(profile_ref) and p.is_dir() and (p / "oauth_creds.json").is_file():
                acct_email = ""
                ga_file = p / "google_accounts.json"
                if ga_file.is_file():
                    try:
                        acct_email = str(json.loads(ga_file.read_text(encoding="utf-8")).get("active") or "")
                    except Exception:
                        acct_email = ""
                source = f"cli_profile:{p}" + (f" ({acct_email})" if acct_email else "")
                return (
                    ResolvedCredential(
                        slot=account.slot,
                        kind="cli_profile",
                        source=source,
                        secret=str(p),
                    ),
                    warnings,
                )
            warnings.append(f"cli_profile dir or oauth_creds.json missing for slot {account.slot}")
            return None, warnings

        if effective_kind == "browser_profile":
            if store_entry is None:
                warnings.append(f"slot {account.slot} not present in {cred_path}")
                return None, warnings
            cdp_url = str(store_entry.get("cdp_url") or "").strip()
            profile_path = str(store_entry.get("profile_path") or "").strip()
            acct_email = str(store_entry.get("account_email") or "").strip()
            if cdp_url or (profile_path and Path(profile_path).is_dir()):
                meta = json.dumps(
                    {"cdp_url": cdp_url, "profile_path": profile_path, "account_email": acct_email},
                    sort_keys=True,
                )
                src = f"browser_profile:{cdp_url or profile_path}" + (f" ({acct_email})" if acct_email else "")
                return (
                    ResolvedCredential(
                        slot=account.slot,
                        kind="browser_profile",
                        source=src,
                        secret=meta,
                    ),
                    warnings,
                )
            warnings.append(f"browser_profile requires cdp_url or existing profile_path for slot {account.slot}")
            return None, warnings

        warnings.append(f"unsupported account kind: {effective_kind}")
        return None, warnings


# ---------------------------------------------------------------------------
# Transport layer (official Gemini Interactions REST API v1)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TransportResponse:
    output_text: str
    interaction_id: str
    model: str
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    total_tokens: int
    latency_ms: float


class TransportError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        quota_exceeded: bool = False,
        auth_failed: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.quota_exceeded = quota_exceeded
        self.auth_failed = auth_failed
        self.retry_after_s = retry_after_s


class GeminiTransport(Protocol):
    async def generate_structured(
        self,
        *,
        credential: ResolvedCredential,
        model: str,
        system_instruction: str,
        prompt_input: str,
        response_schema: dict[str, Any],
        timeout_s: float,
    ) -> TransportResponse: ...

    async def aclose(self) -> None: ...


class InteractionsRestTransport:
    """Calls POST https://generativelanguage.googleapis.com/{api_version}/interactions."""

    def __init__(self, base_url: str = "https://generativelanguage.googleapis.com", api_version: str = "v1") -> None:
        if httpx is None:
            raise RuntimeError("httpx is required for InteractionsRestTransport")
        self.base_url = base_url.rstrip("/")
        self.api_version = api_version
        self._client = httpx.AsyncClient(http2=False)

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _extract_output_text(body: dict[str, Any]) -> str:
        steps = body.get("steps")
        if not isinstance(steps, list):
            return ""
        chunks: list[str] = []
        for step in steps:
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            content = step.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
        return "".join(chunks).strip()

    async def generate_structured(
        self,
        *,
        credential: ResolvedCredential,
        model: str,
        system_instruction: str,
        prompt_input: str,
        response_schema: dict[str, Any],
        timeout_s: float,
    ) -> TransportResponse:
        url = f"{self.base_url}/{self.api_version}/interactions"
        payload = {
            "model": model,
            "system_instruction": system_instruction,
            "input": prompt_input,
            "store": False,
            "generation_config": {
                "temperature": 0.45,
            },
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": response_schema,
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": credential.secret_value(),
        }

        t0 = time.perf_counter()
        try:
            resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout_s)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise TransportError(f"network error: {type(exc).__name__}", retryable=True) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        retry_after_s: float | None = None
        ra_header = resp.headers.get("retry-after")
        if ra_header:
            try:
                retry_after_s = max(0.5, float(ra_header))
            except ValueError:
                retry_after_s = None

        if resp.status_code in (401, 403):
            raise TransportError(
                f"authentication rejected (HTTP {resp.status_code})",
                status_code=resp.status_code,
                auth_failed=True,
            )
        if resp.status_code == 429:
            raise TransportError(
                "quota or rate limit exceeded (HTTP 429)",
                status_code=429,
                retryable=True,
                quota_exceeded=True,
                retry_after_s=retry_after_s,
            )
        if resp.status_code >= 500:
            raise TransportError(
                f"upstream server error (HTTP {resp.status_code})",
                status_code=resp.status_code,
                retryable=True,
                retry_after_s=retry_after_s,
            )
        if resp.status_code >= 400:
            # Never include headers or API key; truncate upstream error detail.
            snippet = resp.text[:300].replace("\n", " ")
            raise TransportError(
                f"client request error (HTTP {resp.status_code}): {snippet}",
                status_code=resp.status_code,
                retryable=False,
            )

        body = resp.json()
        usage = body.get("usage") or {}
        output_text = self._extract_output_text(body)
        if not output_text:
            raise TransportError("empty model_output text in interaction response", retryable=True)

        return TransportResponse(
            output_text=output_text,
            interaction_id=str(body.get("id") or ""),
            model=str(body.get("model") or model),
            input_tokens=int(usage.get("total_input_tokens") or 0),
            output_tokens=int(usage.get("total_output_tokens") or 0),
            thought_tokens=int(usage.get("total_thought_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            latency_ms=latency_ms,
        )


def extract_json_text(raw: str) -> str:
    """Extract the first complete JSON object from raw model output."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fence.group(1).strip() if fence else text
    decoder = json.JSONDecoder()
    start = candidate.find("{")
    if start != -1:
        try:
            obj, end_idx = decoder.raw_decode(candidate, start)
            if isinstance(obj, dict):
                return candidate[start:end_idx].strip()
        except json.JSONDecodeError:
            pass
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        return candidate[start : end + 1].strip()
    return candidate


class CliProfileTransport:
    """Invokes the Gemini CLI headlessly with an isolated per-profile OAuth HOME."""

    def __init__(self, scratch_dir: Path, cli_bin: str = GEMINI_CLI_BIN) -> None:
        self.scratch_dir = scratch_dir / "cli_homes"
        self.cli_bin = cli_bin

    async def aclose(self) -> None:
        return None

    def _prepare_home(self, slot: str, profile_dir: Path) -> Path:
        home_dir = self.scratch_dir / slot
        gdir = home_dir / ".gemini"
        gdir.mkdir(parents=True, exist_ok=True)
        os.chmod(home_dir, 0o700)
        os.chmod(gdir, 0o700)
        for fn in ("oauth_creds.json", "google_accounts.json"):
            src = profile_dir / fn
            if src.is_file():
                dst = gdir / fn
                shutil.copy2(src, dst)
                os.chmod(dst, 0o600)
        settings_path = gdir / "settings.json"
        if not settings_path.is_file():
            settings_path.write_text(
                json.dumps({"security": {"auth": {"selectedType": "oauth-personal"}}}),
                encoding="utf-8",
            )
        return home_dir

    async def generate_structured(
        self,
        *,
        credential: ResolvedCredential,
        model: str,
        system_instruction: str,
        prompt_input: str,
        response_schema: dict[str, Any],
        timeout_s: float,
    ) -> TransportResponse:
        profile_dir = Path(credential.secret_value())
        home_dir = self._prepare_home(credential.slot, profile_dir)
        combined_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_instruction}\n\n"
            f"REQUIRED JSON SCHEMA:\n{json.dumps(response_schema, separators=(',', ':'))}\n\n"
            f"USER TASK:\n{prompt_input}\n\n"
            "Return ONLY a single valid JSON object matching the schema, with no extra text."
        )
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["GEMINI_CLI_HOME"] = str(home_dir)
        env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
        env["TERM"] = "xterm-256color"

        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            self.cli_bin,
            "--skip-trust",
            "-m",
            model,
            "-p",
            combined_prompt,
            "-o",
            "json",
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise TransportError("gemini CLI timed out", retryable=True) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        out_text = stdout_b.decode("utf-8", errors="replace").strip()
        err_lines = [
            ln.strip()
            for ln in stderr_b.decode("utf-8", errors="replace").splitlines()
            if ln.strip() and not ln.strip().startswith("Warning:")
        ]
        err_msg = " | ".join(err_lines)[:300]

        if proc.returncode != 0:
            lower = (err_msg + " " + out_text).lower()
            if "429" in lower or "resource has been exhausted" in lower or "quota" in lower:
                raise TransportError(
                    f"gemini CLI quota exhausted (HTTP 429): {err_msg}",
                    status_code=429,
                    retryable=True,
                    quota_exceeded=True,
                )
            if "403" in lower or "terms of service" in lower or "manual authorization" in lower or proc.returncode == 41:
                raise TransportError(
                    f"gemini CLI auth/account rejected (rc={proc.returncode}): {err_msg}",
                    status_code=403,
                    auth_failed=True,
                )
            if "no longer supported" in lower:
                raise TransportError(
                    f"gemini CLI client unsupported for personal OAuth: {err_msg}",
                    status_code=400,
                    retryable=False,
                )
            raise TransportError(
                f"gemini CLI failed (rc={proc.returncode}): {err_msg or out_text[:200]}",
                retryable=True,
            )

        try:
            payload = json.loads(out_text)
        except json.JSONDecodeError as exc:
            raise TransportError(f"gemini CLI returned non-JSON envelope: {exc}", retryable=True) from exc

        response_text = extract_json_text(str(payload.get("response") or ""))
        if not response_text:
            raise TransportError("gemini CLI returned empty response text", retryable=True)

        in_tok = out_tok = thought_tok = 0
        models_stats = (payload.get("stats") or {}).get("models") or {}
        for mstat in models_stats.values():
            toks = mstat.get("tokens") or {}
            in_tok += int(toks.get("prompt") or toks.get("input") or 0)
            out_tok += int(toks.get("candidates") or toks.get("output") or 0)
            thought_tok += int(toks.get("thoughts") or 0)
        tot_tok = in_tok + out_tok + thought_tok

        return TransportResponse(
            output_text=response_text,
            interaction_id=str(payload.get("session_id") or ""),
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thought_tokens=thought_tok,
            total_tokens=tot_tok,
            latency_ms=latency_ms,
        )


class BrowserProfileTransport:
    """Drives Google AI Studio web UI via CDP on a signed-in browser profile.

    AI Ultra daily quota applies in the AI Studio web UI. Each slot attaches to
    its own cdp_url (or isolated browser profile), opens a clean prompt tab,
    selects the requested model, runs the structured prompt, extracts the JSON
    reply, and closes the tab.
    """

    def __init__(self) -> None:
        if httpx is None or websockets is None:
            raise RuntimeError("httpx and websockets are required for BrowserProfileTransport")
        self._client = httpx.AsyncClient(http2=False)

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    async def _eval_js(ws: Any, call_id: int, expression: str) -> Any:
        await ws.send(
            json.dumps(
                {
                    "id": call_id,
                    "method": "Runtime.evaluate",
                    "params": {"expression": expression, "returnByValue": True, "awaitPromise": True},
                }
            )
        )
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("id") == call_id:
                res = msg.get("result") or {}
                if "exceptionDetails" in res:
                    raise TransportError(f"AI Studio JS error: {res['exceptionDetails']}", retryable=True)
                return (res.get("result") or {}).get("value")

    async def generate_structured(
        self,
        *,
        credential: ResolvedCredential,
        model: str,
        system_instruction: str,
        prompt_input: str,
        response_schema: dict[str, Any],
        timeout_s: float,
    ) -> TransportResponse:
        meta = json.loads(credential.secret_value())
        cdp_url = str(meta.get("cdp_url") or "").rstrip("/")
        if not cdp_url:
            raise TransportError(
                f"browser_profile slot {credential.slot} has no live cdp_url configured",
                auth_failed=True,
            )

        combined_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_instruction}\n\n"
            f"REQUIRED JSON SCHEMA:\n{json.dumps(response_schema, separators=(',', ':'))}\n\n"
            f"TASK:\n{prompt_input}\n\n"
            "Output ONLY a single valid JSON object matching the schema. Do not add prose outside the JSON."
        )

        target_url = f"https://aistudio.google.com/prompts/new_chat?model={model}"
        t0 = time.perf_counter()
        try:
            new_tab_resp = await self._client.put(f"{cdp_url}/json/new?{target_url}", timeout=15.0)
            new_tab_resp.raise_for_status()
            tab = new_tab_resp.json()
        except Exception as exc:
            raise TransportError(f"CDP open tab failed at {cdp_url}: {type(exc).__name__}", retryable=True) from exc

        tid = tab["id"]
        ws_url = tab["webSocketDebuggerUrl"]
        try:
            async with websockets.connect(ws_url, max_size=20_000_000) as ws:
                # Wait for AI Studio prompt textarea to mount.
                ready = False
                for step in range(25):
                    await asyncio.sleep(0.8)
                    state = await self._eval_js(
                        ws,
                        10 + step,
                        """(() => {
                            const url = location.href;
                            if (url.includes("accounts.google.com")) return {auth_redirect: true, url};
                            const ta = document.querySelector("textarea, [contenteditable='true']");
                            return {ready: !!ta, url};
                        })()""",
                    )
                    if isinstance(state, dict) and state.get("auth_redirect"):
                        raise TransportError(
                            f"browser profile {credential.slot} redirected to Google sign-in",
                            status_code=401,
                            auth_failed=True,
                        )
                    if isinstance(state, dict) and state.get("ready"):
                        ready = True
                        break
                if not ready:
                    raise TransportError("AI Studio prompt input did not load before timeout", retryable=True)

                # Fill prompt input and click Run.
                prompt_json = json.dumps(combined_prompt)
                submit_js = f"""(() => {{
                    const ta = document.querySelector("textarea");
                    if (!ta) return {{ok: false, reason: "no_textarea"}};
                    ta.focus();
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
                    setter.call(ta, {prompt_json});
                    ta.dispatchEvent(new Event("input", {{bubbles: true}}));
                    ta.dispatchEvent(new Event("change", {{bubbles: true}}));
                    return {{ok: true, len: ta.value.length}};
                }})()"""
                sub = await self._eval_js(ws, 100, submit_js)
                if not isinstance(sub, dict) or not sub.get("ok"):
                    raise TransportError(f"AI Studio prompt input failed: {sub}", retryable=True)

                await asyncio.sleep(0.5)
                run_js = """(() => {
                    const btns = Array.from(document.querySelectorAll("button"));
                    for (const b of btns) {
                        const aria = (b.getAttribute("aria-label") || "").toLowerCase();
                        const txt = (b.innerText || "").trim().toLowerCase();
                        if ((aria === "run" || txt.startsWith("run")) && !b.disabled) {
                            b.click();
                            return {clicked: true, label: aria || txt.slice(0, 30)};
                        }
                    }
                    return {clicked: false};
                })()"""
                clicked = await self._eval_js(ws, 101, run_js)
                if not isinstance(clicked, dict) or not clicked.get("clicked"):
                    raise TransportError("AI Studio Run button not found or disabled", retryable=True)

                # Poll until model turn finishes streaming and Stop button disappears.
                deadline = time.perf_counter() + timeout_s
                poll_id = 200
                final_text = ""
                saw_model_turn = False
                stable_ticks = 0
                last_text = ""
                while time.perf_counter() < deadline:
                    await asyncio.sleep(1.2)
                    poll_id += 1
                    snap = await self._eval_js(
                        ws,
                        poll_id,
                        """(() => {
                            const body = document.body ? document.body.innerText : "";
                            if (/quota exceeded|rate limit|too many requests|429/i.test(body)) {
                                return {quota: true};
                            }
                            const stopBtn = Array.from(document.querySelectorAll("button")).find(b => {
                                const t = ((b.getAttribute("aria-label") || "") + " " + (b.innerText || "")).toLowerCase();
                                return t.includes("stop") && !b.disabled && b.offsetParent !== null;
                            });
                            const turns = Array.from(document.querySelectorAll(
                                "ms-chat-turn[data-turn-role='Model'], ms-chat-turn .model-prompt-container, .chat-turn-container.model"
                            ));
                            let modelText = "";
                            if (turns.length > 0) {
                                const last = turns[turns.length - 1];
                                const codeEls = Array.from(last.querySelectorAll("pre code")).filter(el => !el.closest("ms-thought-chunk"));
                                if (codeEls.length > 0) {
                                    modelText = codeEls[codeEls.length - 1].innerText || "";
                                } else {
                                    const chunks = Array.from(last.querySelectorAll("ms-text-chunk")).filter(el => !el.closest("ms-thought-chunk"));
                                    modelText = chunks.length ? chunks.map(c => c.innerText || "").join("\\n") : (last.innerText || "");
                                }
                            }
                            return {
                                generating: !!stopBtn,
                                turn_count: turns.length,
                                model_text: modelText.trim()
                            };
                        })()""",
                    )
                    if not isinstance(snap, dict):
                        continue
                    if snap.get("quota"):
                        raise TransportError(
                            "AI Studio web UI reported quota/rate limit",
                            status_code=429,
                            retryable=True,
                            quota_exceeded=True,
                        )
                    mtxt = str(snap.get("model_text") or "").strip()
                    if mtxt:
                        saw_model_turn = True
                    if saw_model_turn and not snap.get("generating"):
                        if mtxt == last_text and mtxt:
                            stable_ticks += 1
                        else:
                            stable_ticks = 0
                        last_text = mtxt
                        if stable_ticks >= 2:
                            final_text = mtxt
                            break
                    else:
                        last_text = mtxt
                        stable_ticks = 0

                if not final_text:
                    raise TransportError("AI Studio model response timed out or was empty", retryable=True)

                latency_ms = (time.perf_counter() - t0) * 1000.0
                return TransportResponse(
                    output_text=extract_json_text(final_text),
                    interaction_id=f"aistudio_cdp_{tid[:12]}",
                    model=model,
                    input_tokens=0,
                    output_tokens=0,
                    thought_tokens=0,
                    total_tokens=0,
                    latency_ms=latency_ms,
                )
        finally:
            try:
                await self._client.get(f"{cdp_url}/json/close/{tid}", timeout=5.0)
            except Exception:
                pass


class MultiKindTransport:
    """Dispatches requests to REST API, Gemini CLI OAuth, or AI Studio browser CDP."""

    def __init__(self, *, base_url: str, api_version: str, scratch_dir: Path) -> None:
        self._rest: InteractionsRestTransport | None = None
        self._cli: CliProfileTransport | None = None
        self._browser: BrowserProfileTransport | None = None
        self._base_url = base_url
        self._api_version = api_version
        self._scratch_dir = scratch_dir

    async def aclose(self) -> None:
        if self._rest is not None:
            await self._rest.aclose()
        if self._cli is not None:
            await self._cli.aclose()
        if self._browser is not None:
            await self._browser.aclose()

    async def generate_structured(
        self,
        *,
        credential: ResolvedCredential,
        model: str,
        system_instruction: str,
        prompt_input: str,
        response_schema: dict[str, Any],
        timeout_s: float,
    ) -> TransportResponse:
        if credential.kind == "api_key":
            if self._rest is None:
                self._rest = InteractionsRestTransport(base_url=self._base_url, api_version=self._api_version)
            return await self._rest.generate_structured(
                credential=credential,
                model=model,
                system_instruction=system_instruction,
                prompt_input=prompt_input,
                response_schema=response_schema,
                timeout_s=timeout_s,
            )
        if credential.kind == "cli_profile":
            if self._cli is None:
                self._cli = CliProfileTransport(scratch_dir=self._scratch_dir)
            return await self._cli.generate_structured(
                credential=credential,
                model=model,
                system_instruction=system_instruction,
                prompt_input=prompt_input,
                response_schema=response_schema,
                timeout_s=timeout_s,
            )
        if credential.kind == "browser_profile":
            if self._browser is None:
                self._browser = BrowserProfileTransport()
            return await self._browser.generate_structured(
                credential=credential,
                model=model,
                system_instruction=system_instruction,
                prompt_input=prompt_input,
                response_schema=response_schema,
                timeout_s=timeout_s,
            )
        raise TransportError(f"unsupported credential kind: {credential.kind}", auth_failed=True)


# ---------------------------------------------------------------------------
# Per-account rate limiter and round-robin account pool
# ---------------------------------------------------------------------------


class AccountState:
    def __init__(self, config: AccountConfig, credential: ResolvedCredential) -> None:
        self.config = config
        self.credential = credential
        self.req_timestamps: deque[float] = deque()
        self.tok_events: deque[tuple[float, int]] = deque()
        self.cooldown_until: float = 0.0
        self.consecutive_429: int = 0
        self.auth_failed: bool = False
        self.in_flight: int = 0

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self.req_timestamps and self.req_timestamps[0] < cutoff:
            self.req_timestamps.popleft()
        while self.tok_events and self.tok_events[0][0] < cutoff:
            self.tok_events.popleft()

    def wait_seconds(self, now: float, max_concurrency: int) -> float:
        if self.auth_failed:
            return float("inf")
        if self.in_flight >= max_concurrency:
            return 0.05
        self._prune(now)
        wait = 0.0
        if self.cooldown_until > now:
            wait = max(wait, self.cooldown_until - now)
        if len(self.req_timestamps) >= self.config.rpm_limit:
            wait = max(wait, (self.req_timestamps[0] + 60.0) - now)
        used_tokens = sum(t for _, t in self.tok_events)
        if used_tokens >= self.config.tpm_limit and self.tok_events:
            wait = max(wait, (self.tok_events[0][0] + 60.0) - now)
        return max(0.0, wait)

    def mark_dispatched(self, now: float) -> None:
        self._prune(now)
        self.req_timestamps.append(now)
        self.in_flight += 1

    def mark_finished(self, now: float, tokens: int) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        if tokens > 0:
            self.tok_events.append((now, tokens))
        self.consecutive_429 = 0

    def mark_backoff(self, now: float, base_backoff_s: float, max_backoff_s: float, retry_after_s: float | None) -> float:
        self.in_flight = max(0, self.in_flight - 1)
        self.consecutive_429 += 1
        if retry_after_s is not None:
            delay = min(max_backoff_s, retry_after_s)
        else:
            exp = min(max_backoff_s, base_backoff_s * (2 ** (self.consecutive_429 - 1)))
            delay = random.uniform(exp * 0.5, exp)
        self.cooldown_until = max(self.cooldown_until, now + delay)
        return delay

    def mark_auth_failed(self) -> None:
        self.in_flight = max(0, self.in_flight - 1)
        self.auth_failed = True


class AccountPool:
    """Strict round-robin pool with per-key rate limiting and quota failover."""

    def __init__(self, accounts: list[AccountState], concurrency_per_account: int = 1) -> None:
        self.accounts = accounts
        self.concurrency_per_account = max(1, concurrency_per_account)
        self._cursor = 0
        self._lock = asyncio.Lock()

    def healthy_count(self) -> int:
        return sum(1 for a in self.accounts if not a.auth_failed)

    async def acquire(self) -> AccountState:
        while True:
            async with self._lock:
                n = len(self.accounts)
                if n == 0 or self.healthy_count() == 0:
                    raise RuntimeError("No healthy Gemini accounts available")
                now = time.monotonic()
                best_wait = float("inf")
                for offset in range(n):
                    idx = (self._cursor + offset) % n
                    acct = self.accounts[idx]
                    wait = acct.wait_seconds(now, self.concurrency_per_account)
                    if wait == 0.0:
                        acct.mark_dispatched(now)
                        self._cursor = (idx + 1) % n
                        return acct
                    if wait < best_wait:
                        best_wait = wait
            await asyncio.sleep(min(best_wait, 1.0))


# ---------------------------------------------------------------------------
# Resumable SQLite job queue and telemetry store
# ---------------------------------------------------------------------------


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_key TEXT NOT NULL UNIQUE,
    job_type TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    prompt_digest TEXT NOT NULL,
    model TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    validation_retries INTEGER NOT NULL DEFAULT 0,
    assigned_slot TEXT,
    lease_expires_at REAL,
    result_json TEXT,
    last_error TEXT,
    parent_job_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    slot TEXT NOT NULL,
    model TEXT NOT NULL,
    outcome TEXT NOT NULL,
    http_status INTEGER,
    latency_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    thought_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES jobs(id)
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_attempts_slot ON attempts(slot);
"""


class JobQueue:
    def __init__(self, db_path: Path, output_dir: Path) -> None:
        self.db_path = db_path
        self.output_dir = output_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def enqueue(
        self,
        *,
        job_type: str,
        model: str,
        payload: dict[str, Any],
        parent_job_id: int | None = None,
    ) -> tuple[int, bool]:
        spec = PROMPT_SPECS[job_type]
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        job_key = sha256_hex(f"{job_type}|{spec.version}|{spec.digest}|{model}|{payload_json}")
        now = utc_now_iso()
        cur = self.conn.execute("SELECT id FROM jobs WHERE job_key = ?", (job_key,))
        row = cur.fetchone()
        if row is not None:
            return int(row["id"]), False
        cur = self.conn.execute(
            """
            INSERT INTO jobs (
                job_key, job_type, prompt_version, prompt_digest, model,
                payload_json, status, parent_job_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
            """,
            (job_key, job_type, spec.version, spec.digest, model, payload_json, parent_job_id, now, now),
        )
        self.conn.commit()
        return int(cur.lastrowid), True

    def reclaim_stale(self, now_epoch: float | None = None) -> int:
        ts = time.time() if now_epoch is None else now_epoch
        cur = self.conn.execute(
            """
            UPDATE jobs
            SET status = 'pending', assigned_slot = NULL, lease_expires_at = NULL, updated_at = ?
            WHERE status = 'in_progress' AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
            """,
            (utc_now_iso(), ts),
        )
        self.conn.commit()
        return cur.rowcount

    def claim_next(self, lease_timeout_s: float) -> sqlite3.Row | None:
        now_iso = utc_now_iso()
        lease_exp = time.time() + lease_timeout_s
        cur = self.conn.execute(
            """
            SELECT * FROM jobs
            WHERE status = 'pending'
            ORDER BY id ASC
            LIMIT 1
            """
        )
        row = cur.fetchone()
        if row is None:
            return None
        self.conn.execute(
            """
            UPDATE jobs
            SET status = 'in_progress', lease_expires_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (lease_exp, now_iso, row["id"]),
        )
        self.conn.commit()
        return row

    def record_attempt(
        self,
        *,
        job_id: int,
        slot: str,
        model: str,
        outcome: str,
        latency_ms: float,
        http_status: int | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thought_tokens: int = 0,
        total_tokens: int = 0,
        error_message: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO attempts (
                job_id, slot, model, outcome, http_status, latency_ms,
                input_tokens, output_tokens, thought_tokens, total_tokens,
                error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                slot,
                model,
                outcome,
                http_status,
                latency_ms,
                input_tokens,
                output_tokens,
                thought_tokens,
                total_tokens,
                error_message,
                utc_now_iso(),
            ),
        )
        self.conn.commit()

    def mark_completed(
        self,
        *,
        job_id: int,
        slot: str,
        attempts: int,
        validation_retries: int,
        result: dict[str, Any],
    ) -> None:
        result_json = json.dumps(result, sort_keys=True)
        self.conn.execute(
            """
            UPDATE jobs
            SET status = 'completed', assigned_slot = ?, attempts = ?,
                validation_retries = ?, lease_expires_at = NULL,
                result_json = ?, last_error = NULL, updated_at = ?
            WHERE id = ?
            """,
            (slot, attempts, validation_retries, result_json, utc_now_iso(), job_id),
        )
        self.conn.commit()

        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is not None:
            out_file = self.output_dir / f"{row['job_type']}.jsonl"
            record = {
                "job_id": row["id"],
                "job_key": row["job_key"],
                "job_type": row["job_type"],
                "prompt_version": row["prompt_version"],
                "prompt_digest": row["prompt_digest"],
                "model": row["model"],
                "slot": slot,
                "parent_job_id": row["parent_job_id"],
                "completed_at": row["updated_at"],
                "payload": json.loads(row["payload_json"]),
                "result": result,
            }
            with out_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")

    def mark_requeue(self, job_id: int, attempts: int, validation_retries: int, error: str) -> None:
        self.conn.execute(
            """
            UPDATE jobs
            SET status = 'pending', attempts = ?, validation_retries = ?,
                lease_expires_at = NULL, last_error = ?, updated_at = ?
            WHERE id = ?
            """,
            (attempts, validation_retries, error[:500], utc_now_iso(), job_id),
        )
        self.conn.commit()

    def mark_dead_letter(self, job_id: int, attempts: int, validation_retries: int, error: str) -> None:
        self.conn.execute(
            """
            UPDATE jobs
            SET status = 'dead_letter', attempts = ?, validation_retries = ?,
                lease_expires_at = NULL, last_error = ?, updated_at = ?
            WHERE id = ?
            """,
            (attempts, validation_retries, error[:500], utc_now_iso(), job_id),
        )
        self.conn.commit()

    def pending_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM jobs WHERE status = 'pending'").fetchone()
        return int(row["c"]) if row else 0

    def compute_metrics(self) -> dict[str, Any]:
        jobs_by_status: dict[str, int] = {}
        for r in self.conn.execute("SELECT status, COUNT(*) AS c FROM jobs GROUP BY status"):
            jobs_by_status[str(r["status"])] = int(r["c"])

        jobs_by_type: dict[str, dict[str, int]] = {}
        for r in self.conn.execute("SELECT job_type, status, COUNT(*) AS c FROM jobs GROUP BY job_type, status"):
            jt = str(r["job_type"])
            jobs_by_type.setdefault(jt, {})[str(r["status"])] = int(r["c"])

        per_account: dict[str, dict[str, Any]] = {}
        all_latencies: list[float] = []
        total_tokens = {"input": 0, "output": 0, "thought": 0, "total": 0}
        total_attempts = 0
        total_failures = 0
        total_validation_retries = 0

        for r in self.conn.execute("SELECT * FROM attempts ORDER BY id ASC"):
            slot = str(r["slot"])
            bucket = per_account.setdefault(
                slot,
                {
                    "attempts": 0,
                    "completed": 0,
                    "failures": 0,
                    "quota_429": 0,
                    "schema_failures": 0,
                    "latencies_ms": [],
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thought_tokens": 0,
                    "total_tokens": 0,
                },
            )
            bucket["attempts"] += 1
            total_attempts += 1
            lat = float(r["latency_ms"])
            if lat > 0:
                bucket["latencies_ms"].append(lat)
                all_latencies.append(lat)
            bucket["input_tokens"] += int(r["input_tokens"])
            bucket["output_tokens"] += int(r["output_tokens"])
            bucket["thought_tokens"] += int(r["thought_tokens"])
            bucket["total_tokens"] += int(r["total_tokens"])
            total_tokens["input"] += int(r["input_tokens"])
            total_tokens["output"] += int(r["output_tokens"])
            total_tokens["thought"] += int(r["thought_tokens"])
            total_tokens["total"] += int(r["total_tokens"])

            outcome = str(r["outcome"])
            if outcome == "ok":
                bucket["completed"] += 1
            else:
                bucket["failures"] += 1
                total_failures += 1
                if outcome == "quota_429":
                    bucket["quota_429"] += 1
                elif outcome == "schema_error":
                    bucket["schema_failures"] += 1
                    total_validation_retries += 1

        account_summaries: dict[str, dict[str, Any]] = {}
        for slot, b in sorted(per_account.items()):
            lats = b["latencies_ms"]
            account_summaries[slot] = {
                "attempts": b["attempts"],
                "completed": b["completed"],
                "failures": b["failures"],
                "retries": max(0, b["attempts"] - b["completed"]),
                "quota_429": b["quota_429"],
                "schema_failures": b["schema_failures"],
                "latency_p50_ms": round(percentile(lats, 50.0), 2),
                "latency_p95_ms": round(percentile(lats, 95.0), 2),
                "latency_p99_ms": round(percentile(lats, 99.0), 2),
                "input_tokens": b["input_tokens"],
                "output_tokens": b["output_tokens"],
                "thought_tokens": b["thought_tokens"],
                "total_tokens": b["total_tokens"],
            }

        # Synthetic demo acceptance by authenticity_judge
        synth_judged = 0
        synth_accepted = 0
        for r in self.conn.execute(
            """
            SELECT result_json FROM jobs
            WHERE job_type = 'authenticity_judge' AND status = 'completed' AND parent_job_id IS NOT NULL
            """
        ):
            synth_judged += 1
            parsed = json.loads(r["result_json"])
            if parsed.get("accepted") is True:
                synth_accepted += 1

        # Also count standalone authenticity_judge completions
        all_judged = 0
        all_accepted = 0
        for r in self.conn.execute(
            "SELECT result_json FROM jobs WHERE job_type = 'authenticity_judge' AND status = 'completed'"
        ):
            all_judged += 1
            parsed = json.loads(r["result_json"])
            if parsed.get("accepted") is True:
                all_accepted += 1

        return {
            "generated_at": utc_now_iso(),
            "jobs_by_status": jobs_by_status,
            "jobs_by_type": jobs_by_type,
            "total_attempts": total_attempts,
            "total_failures": total_failures,
            "total_validation_retries": total_validation_retries,
            "latency_p50_ms": round(percentile(all_latencies, 50.0), 2),
            "latency_p95_ms": round(percentile(all_latencies, 95.0), 2),
            "latency_p99_ms": round(percentile(all_latencies, 99.0), 2),
            "tokens": total_tokens,
            "per_account": account_summaries,
            "synthetic_demos_judged": synth_judged,
            "synthetic_demos_accepted": synth_accepted,
            "synthetic_demo_accept_rate": round(synth_accepted / synth_judged, 4) if synth_judged else None,
            "all_judged": all_judged,
            "all_accepted": all_accepted,
        }


# ---------------------------------------------------------------------------
# Parallel 5-account scheduler
# ---------------------------------------------------------------------------


class TeacherScheduler:
    def __init__(
        self,
        *,
        config: dict[str, Any],
        queue: JobQueue,
        pool: AccountPool,
        transport: GeminiTransport,
        chain_judge: bool = True,
    ) -> None:
        self.config = config
        self.queue = queue
        self.pool = pool
        self.transport = transport
        self.chain_judge = chain_judge
        sched = config.get("scheduler", {})
        self.max_retries = int(sched.get("max_retries", 4))
        self.validation_retries = int(sched.get("validation_retries", 2))
        self.base_backoff_s = float(sched.get("base_backoff_s", 1.5))
        self.max_backoff_s = float(sched.get("max_backoff_s", 60.0))
        self.request_timeout_s = float(sched.get("request_timeout_s", 90.0))
        self.lease_timeout_s = float(sched.get("lease_timeout_s", 180.0))
        self._queue_lock = asyncio.Lock()

    async def _claim_job(self) -> sqlite3.Row | None:
        async with self._queue_lock:
            return self.queue.claim_next(self.lease_timeout_s)

    async def _process_job(self, row: sqlite3.Row) -> None:
        job_id = int(row["id"])
        job_type = str(row["job_type"])
        model = str(row["model"])
        payload = json.loads(row["payload_json"])
        spec = PROMPT_SPECS[job_type]

        attempts = int(row["attempts"])
        val_retries = int(row["validation_retries"])
        repair_error: str | None = None

        while True:
            acct = await self.pool.acquire()
            slot = acct.config.slot
            attempts += 1
            prompt_input = build_prompt_input(job_type, payload, repair_error=repair_error)

            try:
                resp = await self.transport.generate_structured(
                    credential=acct.credential,
                    model=model,
                    system_instruction=spec.system_instruction,
                    prompt_input=prompt_input,
                    response_schema=spec.response_schema,
                    timeout_s=self.request_timeout_s,
                )
            except TransportError as exc:
                now = time.monotonic()
                if exc.auth_failed:
                    acct.mark_auth_failed()
                    outcome = "auth_failed"
                elif exc.quota_exceeded:
                    acct.mark_backoff(now, self.base_backoff_s, self.max_backoff_s, exc.retry_after_s)
                    outcome = "quota_429"
                elif exc.retryable:
                    acct.mark_backoff(now, self.base_backoff_s, self.max_backoff_s, exc.retry_after_s)
                    outcome = "transient_error"
                else:
                    acct.mark_finished(now, 0)
                    outcome = "client_error"

                async with self._queue_lock:
                    self.queue.record_attempt(
                        job_id=job_id,
                        slot=slot,
                        model=model,
                        outcome=outcome,
                        http_status=exc.status_code,
                        latency_ms=0.0,
                        error_message=str(exc),
                    )
                    if exc.auth_failed and self.pool.healthy_count() > 0:
                        self.queue.mark_requeue(job_id, attempts, val_retries, str(exc))
                        return
                    if not exc.retryable or attempts >= self.max_retries:
                        self.queue.mark_dead_letter(job_id, attempts, val_retries, str(exc))
                        return
                continue

            acct.mark_finished(time.monotonic(), resp.total_tokens)

            # Parse and strictly validate structured JSON output.
            parse_error: str | None = None
            parsed_obj: Any = None
            try:
                parsed_obj = json.loads(resp.output_text)
            except json.JSONDecodeError as exc:
                parse_error = f"JSONDecodeError: {exc}"
            else:
                schema_errors = validate_job_output(job_type, parsed_obj)
                if schema_errors:
                    parse_error = "; ".join(schema_errors)

            if parse_error is not None:
                val_retries += 1
                async with self._queue_lock:
                    self.queue.record_attempt(
                        job_id=job_id,
                        slot=slot,
                        model=resp.model,
                        outcome="schema_error",
                        http_status=200,
                        latency_ms=resp.latency_ms,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        thought_tokens=resp.thought_tokens,
                        total_tokens=resp.total_tokens,
                        error_message=parse_error,
                    )
                    if val_retries > self.validation_retries or attempts >= self.max_retries:
                        self.queue.mark_dead_letter(job_id, attempts, val_retries, parse_error)
                        return
                repair_error = parse_error
                continue

            # Success!
            async with self._queue_lock:
                self.queue.record_attempt(
                    job_id=job_id,
                    slot=slot,
                    model=resp.model,
                    outcome="ok",
                    http_status=200,
                    latency_ms=resp.latency_ms,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    thought_tokens=resp.thought_tokens,
                    total_tokens=resp.total_tokens,
                )
                self.queue.mark_completed(
                    job_id=job_id,
                    slot=slot,
                    attempts=attempts,
                    validation_retries=val_retries,
                    result=parsed_obj,
                )
                if self.chain_judge and job_type == "synthetic_demo":
                    judge_model = self.config.get("models", {}).get("authenticity_judge", "gemini-helium")
                    judge_payload = {
                        "candidate_source": "synthetic_demo",
                        "source_state": payload,
                        "action_sequence": parsed_obj["action_sequence"],
                        "expected_exit_speed_ups": parsed_obj["expected_exit_speed_ups"],
                        "human_reference_stats": DEFAULT_HUMAN_REFERENCE_STATS,
                    }
                    self.queue.enqueue(
                        job_type="authenticity_judge",
                        model=judge_model,
                        payload=judge_payload,
                        parent_job_id=job_id,
                    )
            return

    async def run(self, max_jobs: int | None = None) -> dict[str, Any]:
        reclaimed = self.queue.reclaim_stale()
        worker_count = max(1, len(self.pool.accounts) * self.pool.concurrency_per_account)
        processed = 0
        processed_lock = asyncio.Lock()

        async def worker_loop() -> None:
            nonlocal processed
            while True:
                if self.pool.healthy_count() == 0:
                    return
                if max_jobs is not None:
                    async with processed_lock:
                        if processed >= max_jobs:
                            return
                row = await self._claim_job()
                if row is None:
                    return
                async with processed_lock:
                    processed += 1
                await self._process_job(row)

        workers = [asyncio.create_task(worker_loop()) for _ in range(worker_count)]
        await asyncio.gather(*workers)
        return {"reclaimed": reclaimed, "processed": processed, "workers": worker_count}


# ---------------------------------------------------------------------------
# v2 trajectory loader (docs/trajectory_schema.md) and starter seeding
# ---------------------------------------------------------------------------


def load_v2_trajectory_shard(path: Path, max_rows: int = 360) -> list[dict[str, Any]]:
    """Read v2 trajectory samples from .jsonl, .jsonl.gz, or a JSON list."""
    if path.suffix == ".gz":
        opener = lambda p: gzip.open(p, "rt", encoding="utf-8")
    else:
        opener = lambda p: open(p, "rt", encoding="utf-8")

    records: list[dict[str, Any]] = []
    with opener(path) as fh:
        if path.suffix == ".json":
            raw = json.load(fh)
            if isinstance(raw, list):
                records = [r for r in raw[:max_rows] if isinstance(r, dict)]
        else:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("god_mode") or rec.get("noclip"):
                    continue
                records.append(rec)
                if len(records) >= max_rows:
                    break
    return records


def summarize_v2_trajectory(records: list[dict[str, Any]], source_label: str = "v2_shard") -> dict[str, Any]:
    """Convert raw v2 trajectory_schema.md ticks into a compact critique/judge payload."""
    if not records:
        raise ValueError("v2 trajectory has 0 records")

    ordered = sorted(records, key=lambda r: (int(r.get("tick", 0)), int(r.get("input_seq", 0))))
    first = ordered[0]
    tick_rate_hz = int(first.get("tick_rate_hz") or 30)
    horiz_speeds: list[float] = []
    dwells_ms: list[float] = []
    jump_intervals_ms: list[float] = []
    strafe_angles_deg: list[float] = []
    chained_hops = 0
    imperfect_hops = 0
    damage_events_count = 0
    prev_jump_t_ms: float | None = None
    compact_ticks: list[dict[str, Any]] = []

    for idx, r in enumerate(ordered):
        vel = r.get("vel") or [0.0, 0.0, 0.0]
        vx, _, vz = float(vel[0]), float(vel[1]), float(vel[2])
        hspd = math.hypot(vx, vz)
        horiz_speeds.append(hspd)
        damage_events_count += len(r.get("damage_events") or [])

        on_ground = bool(r.get("on_ground", True))
        mask = int(r.get("input_mask") or 0)
        yaw = float(r.get("yaw") or 0.0)
        if not on_ground and hspd > 10.0 and (mask & (0x0004 | 0x0008)):
            fx, fz = -math.sin(yaw), -math.cos(yaw)
            ang = math.degrees(math.atan2(fx * vz - fz * vx, fx * vx + fz * vz))
            strafe_angles_deg.append(ang)

        je = r.get("jump_event")
        if isinstance(je, dict):
            gd = je.get("ground_dwell_ms")
            if gd is not None and _is_number(gd):
                dwells_ms.append(float(gd))
            t_ms = float(je.get("t_ms") or r.get("t_ms") or 0.0)
            if prev_jump_t_ms is not None:
                dt_j = t_ms - prev_jump_t_ms
                if 50.0 <= dt_j <= 2000.0:
                    jump_intervals_ms.append(dt_j)
                    chained_hops += 1
                    if abs(dt_j - IDEAL_FLAT_BHOP_MS) > 40.0 or (gd is not None and float(gd) > 45.0):
                        imperfect_hops += 1
            prev_jump_t_ms = t_ms

        if idx < 32:
            compact_ticks.append(
                {
                    "tick": int(r.get("tick") or 0),
                    "dt_ms": round(float(r.get("client_dt_ms") or (1000.0 / max(1, tick_rate_hz))), 2),
                    "input_mask": mask,
                    "on_ground": on_ground,
                    "crouch_val": round(float(r.get("crouch_val") or 0.0), 3),
                    "slide_timer": round(float(r.get("slide_timer") or 0.0), 3),
                    "yaw_rad": round(yaw, 4),
                    "horiz_speed_ups": round(hspd, 2),
                    "jump_event": je is not None,
                }
            )

    def _std(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        mean = sum(vals) / len(vals)
        return math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))

    return {
        "schema_version": int(first.get("schema_version") or 2),
        "trajectory_id": f"{first.get('match_id', source_label)}_{first.get('round_id', 'r0')}_p{first.get('player_id', 0)}",
        "source": str(first.get("source") or source_label),
        "is_human": bool(first.get("is_human", False)),
        "map_name": str(first.get("map_name") or "unknown"),
        "tick_rate_hz": tick_rate_hz,
        "total_ticks": len(ordered),
        "summary_stats": {
            "ground_dwell_ms_p50": round(percentile(dwells_ms, 50.0), 2),
            "ground_dwell_ms_p90": round(percentile(dwells_ms, 90.0), 2),
            "ground_dwell_ms_std": round(_std(dwells_ms), 2),
            "dt_jump_ms_p50": round(percentile(jump_intervals_ms, 50.0), 2),
            "dt_jump_ms_std": round(_std(jump_intervals_ms), 2),
            "strafe_angle_deg_std": round(_std(strafe_angles_deg), 2),
            "mean_horiz_speed_ups": round(sum(horiz_speeds) / len(horiz_speeds), 2),
            "chained_hops": chained_hops,
            "imperfection_rate": round(imperfect_hops / chained_hops, 4) if chained_hops else 0.0,
            "damage_events_count": damage_events_count,
        },
        "sample_ticks": compact_ticks,
    }


def seed_starter_jobs(
    queue: JobQueue,
    models: dict[str, str],
    v2_shard_path: Path | None = None,
) -> dict[str, int]:
    demo_model = models.get("synthetic_demo", "gemini-4-neon")
    critique_model = models.get("trajectory_critique", "gemini-4-carbon")
    judge_model = models.get("authenticity_judge", "gemini-helium")

    demo_scenarios = [
        {
            "state": {
                "speed_ups": 172.0,
                "yaw_deg": 14.5,
                "grounded": True,
                "ground_ms": 22.0,
                "geometry_class": "corner_90_left",
                "headroom_units": 96.0,
                "corner_angle_deg": 90.0,
                "skill_tier": "clean",
            },
            "intent": "keep the speed through this corner",
        },
        {
            "state": {
                "speed_ups": 148.0,
                "yaw_deg": -6.0,
                "grounded": False,
                "ground_ms": 0.0,
                "geometry_class": "narrow_doorway",
                "headroom_units": 68.0,
                "corner_angle_deg": 12.0,
                "skill_tier": "learning",
            },
            "intent": "clear the doorway without clipping the frame and keep momentum",
        },
        {
            "state": {
                "speed_ups": 195.0,
                "yaw_deg": 42.0,
                "grounded": True,
                "ground_ms": 18.0,
                "geometry_class": "low_ceiling",
                "headroom_units": 44.0,
                "corner_angle_deg": 0.0,
                "skill_tier": "clean",
            },
            "intent": "delay the hop under the low beam then resume slide-hopping",
        },
        {
            "state": {
                "speed_ups": 134.0,
                "yaw_deg": 88.0,
                "grounded": False,
                "ground_ms": 0.0,
                "geometry_class": "corner_90_right",
                "headroom_units": 120.0,
                "corner_angle_deg": -90.0,
                "skill_tier": "learning",
            },
            "intent": "swing wide around the right corner and recover after a late crouch",
        },
        {
            "state": {
                "speed_ups": 182.0,
                "yaw_deg": 175.0,
                "grounded": True,
                "ground_ms": 31.0,
                "geometry_class": "ramp_down",
                "headroom_units": 140.0,
                "corner_angle_deg": 18.0,
                "skill_tier": "clean",
            },
            "intent": "chain two slide-hops down the ramp without overshooting the landing",
        },
    ]

    sample_machine_trajectory = {
        "trajectory_id": "policy_rollout_001",
        "map_segment": "sandstorm_mid_corner",
        "summary_stats": {
            "ground_dwell_ms_p50": 16.0,
            "ground_dwell_ms_p90": 16.0,
            "ground_dwell_ms_std": 0.0,
            "yaw_rate_std_deg_s": 0.0,
            "slide_miss_rate": 0.0,
            "hesitation_rate": 0.0,
            "mean_speed_ups": 224.0,
        },
        "ticks": [
            {"tick": 0, "dt_ms": 16, "move_key": "WD", "jump": True, "crouch": False, "yaw_delta_deg": 6.0, "grounded": True, "speed_ups": 218.0},
            {"tick": 1, "dt_ms": 16, "move_key": "WD", "jump": False, "crouch": True, "yaw_delta_deg": 6.0, "grounded": False, "speed_ups": 221.0},
            {"tick": 2, "dt_ms": 16, "move_key": "WD", "jump": False, "crouch": True, "yaw_delta_deg": 6.0, "grounded": False, "speed_ups": 223.0},
            {"tick": 3, "dt_ms": 16, "move_key": "WA", "jump": True, "crouch": False, "yaw_delta_deg": -6.0, "grounded": True, "speed_ups": 225.0},
            {"tick": 4, "dt_ms": 16, "move_key": "WA", "jump": False, "crouch": True, "yaw_delta_deg": -6.0, "grounded": False, "speed_ups": 227.0},
            {"tick": 5, "dt_ms": 16, "move_key": "WA", "jump": False, "crouch": True, "yaw_delta_deg": -6.0, "grounded": False, "speed_ups": 229.0},
        ],
    }

    counts = {"synthetic_demo": 0, "trajectory_critique": 0, "authenticity_judge": 0}
    for scenario in demo_scenarios:
        _, inserted = queue.enqueue(job_type="synthetic_demo", model=demo_model, payload=scenario)
        if inserted:
            counts["synthetic_demo"] += 1

    if v2_shard_path is not None and v2_shard_path.is_file():
        v2_records = load_v2_trajectory_shard(v2_shard_path)
        trajectory_payload = summarize_v2_trajectory(v2_records, source_label=v2_shard_path.name)
    else:
        trajectory_payload = sample_machine_trajectory

    _, inserted = queue.enqueue(
        job_type="trajectory_critique",
        model=critique_model,
        payload=trajectory_payload,
    )
    if inserted:
        counts["trajectory_critique"] += 1

    _, inserted = queue.enqueue(
        job_type="authenticity_judge",
        model=judge_model,
        payload={
            "candidate_source": trajectory_payload["trajectory_id"],
            "trajectory": trajectory_payload,
            "human_reference_stats": DEFAULT_HUMAN_REFERENCE_STATS,
        },
    )
    if inserted:
        counts["authenticity_judge"] += 1

    return counts


# ---------------------------------------------------------------------------
# Report generation (strictly from real SQLite state, zero fabrication)
# ---------------------------------------------------------------------------


def write_teacher_report(
    *,
    report_path: Path,
    config: dict[str, Any],
    accounts_status: list[dict[str, Any]],
    metrics: dict[str, Any],
    run_note: str,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    active_slots = sum(1 for a in accounts_status if a["configured"])
    lines: list[str] = [
        "# KrunkNative Gemini teacher and judge report",
        "",
        f"Generated: {metrics['generated_at']}",
        f"Queue database: `{config.get('queue_db')}`",
        f"Output directory: `{config.get('output_dir')}`",
        f"Active credential slots: {active_slots} / {len(accounts_status)}",
        f"Run status: {run_note}",
        "",
        "## Verified model configuration",
        "",
        "| Job type | Model ID | Prompt version | Prompt digest |",
        "| --- | --- | --- | --- |",
    ]
    models = config.get("models", {})
    for jt in ("synthetic_demo", "trajectory_critique", "authenticity_judge"):
        spec = PROMPT_SPECS[jt]
        lines.append(f"| `{jt}` | `{models.get(jt, '')}` | `{spec.version}` | `{spec.digest}` |")

    lines.extend(
        [
            "",
            "## Account slot status",
            "",
            "| Slot | Auth mode | Configured | Source | Fingerprint | RPM limit | TPM limit |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for acc in accounts_status:
        lines.append(
            f"| `{acc['slot']}` | `{acc['auth_mode']}` | {'yes' if acc['configured'] else 'no'} "
            f"| `{acc['source']}` | `{acc['fingerprint'] or '-'}` | {acc['rpm_limit']} | {acc['tpm_limit']} |"
        )

    lines.extend(
        [
            "",
            "## Queue summary",
            "",
            "| Status | Count |",
            "| --- | --- |",
        ]
    )
    if metrics["jobs_by_status"]:
        for st, cnt in sorted(metrics["jobs_by_status"].items()):
            lines.append(f"| `{st}` | {cnt} |")
    else:
        lines.append("| (empty) | 0 |")

    accept_rate = metrics["synthetic_demo_accept_rate"]
    accept_rate_str = "n/a (0 judged)" if accept_rate is None else f"{accept_rate * 100:.1f}%"
    lines.extend(
        [
            "",
            "## Teacher telemetry metrics",
            "",
            f"- Total attempts: {metrics['total_attempts']}",
            f"- Total failures: {metrics['total_failures']}",
            f"- Schema validation retries: {metrics['total_validation_retries']}",
            f"- Overall latency p50 / p95 / p99 (ms): "
            f"{metrics['latency_p50_ms']} / {metrics['latency_p95_ms']} / {metrics['latency_p99_ms']}",
            f"- Tokens (input / output / thought / total): "
            f"{metrics['tokens']['input']} / {metrics['tokens']['output']} / "
            f"{metrics['tokens']['thought']} / {metrics['tokens']['total']}",
            f"- Synthetic demos judged by authenticity_judge: {metrics['synthetic_demos_judged']}",
            f"- Synthetic demos accepted by authenticity_judge: {metrics['synthetic_demos_accepted']}",
            f"- Synthetic demo acceptance rate: {accept_rate_str}",
            "",
            "### Per-account breakdown",
            "",
            "| Slot | Completed | Attempts | Failures | Retries | 429s | Schema retries | p50 ms | p95 ms | p99 ms | Total tokens |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if metrics["per_account"]:
        for slot, s in metrics["per_account"].items():
            lines.append(
                f"| `{slot}` | {s['completed']} | {s['attempts']} | {s['failures']} | {s['retries']} "
                f"| {s['quota_429']} | {s['schema_failures']} | {s['latency_p50_ms']} "
                f"| {s['latency_p95_ms']} | {s['latency_p99_ms']} | {s['total_tokens']} |"
            )
    else:
        lines.append("| (no live API attempts recorded) | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0 |")

    lines.extend(
        [
            "",
            "## Credential setup (5 Gemini Ultra accounts)",
            "",
            "Google AI Ultra subscription quota applies only inside the Google AI Studio web UI.",
            "External API traffic uses paid API keys (each primary AI Ultra subscriber account can",
            "claim monthly Google Cloud API credits on its own Cloud Billing project and issue an",
            "API key in Google AI Studio). Paste the 5 keys into",
            f"`{config.get('credentials_file', str(DEFAULT_CREDENTIALS_PATH))}` (mode `0600`, gitignored,",
            "never printed or committed) using this exact JSON shape:",
            "",
            "```json",
            json.dumps(default_credentials_template(), indent=2),
            "```",
            "",
            "Each slot supports `kind: \"api_key\"` (with `api_key`) or `kind: \"cli_profile\"`",
            "(with `profile_path` when the `gemini-api` CLI is installed). Optional env overrides:",
            "`GEMINI_API_KEY_ULTRA_1` through `GEMINI_API_KEY_ULTRA_5`.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Config loading and CLI entry point
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_accounts(
    config: dict[str, Any],
    *,
    auto_create_creds: bool = True,
) -> tuple[list[AccountState], list[dict[str, Any]], list[str]]:
    cred_path = Path(config.get("credentials_file") or DEFAULT_CREDENTIALS_PATH)
    entries_by_name, _, store_warnings = load_credentials_store(cred_path, auto_create=auto_create_creds)

    active: list[AccountState] = []
    status_rows: list[dict[str, Any]] = []
    for raw in config.get("accounts", [])[:5]:
        slot_name = str(raw.get("name") or raw.get("slot"))
        acct_cfg = AccountConfig(
            slot=slot_name,
            label=str(raw.get("label", slot_name)),
            kind=str(raw.get("kind") or raw.get("auth_mode") or "api_key"),
            env_var=raw.get("env_var"),
            rpm_limit=int(raw.get("rpm_limit", 30)),
            tpm_limit=int(raw.get("tpm_limit", 1_000_000)),
            enabled=bool(raw.get("enabled", True)),
        )
        store_entry = entries_by_name.get(slot_name)
        cred, warnings = AuthResolver.resolve(acct_cfg, store_entry, cred_path)
        if cred is not None:
            active.append(AccountState(acct_cfg, cred))
        effective_kind = str(store_entry["kind"]) if store_entry and "kind" in store_entry else acct_cfg.kind
        status_rows.append(
            {
                "slot": acct_cfg.slot,
                "label": acct_cfg.label,
                "auth_mode": effective_kind,
                "kind": effective_kind,
                "configured": cred is not None,
                "source": cred.source if cred else f"missing ({cred_path}#accounts[{acct_cfg.slot}])",
                "fingerprint": cred.fingerprint if cred else "",
                "rpm_limit": acct_cfg.rpm_limit,
                "tpm_limit": acct_cfg.tpm_limit,
                "warnings": warnings,
            }
        )
    return active, status_rows, store_warnings


def cmd_doctor(config: dict[str, Any]) -> int:
    cred_path = Path(config.get("credentials_file") or DEFAULT_CREDENTIALS_PATH)
    try:
        active, status_rows, store_warnings = resolve_accounts(config, auto_create_creds=True)
    except CredentialStoreError as exc:
        print(json.dumps({"status": "credential_store_error", "error": str(exc), "credentials_file": str(cred_path)}, indent=2))
        return 3

    info = {
        "checked_at": utc_now_iso(),
        "python_version": sys.version.split()[0],
        "httpx_installed": httpx is not None,
        "gemini_api_cli": shutil.which("gemini-api"),
        "credentials_file": str(cred_path),
        "queue_db": config.get("queue_db"),
        "output_dir": config.get("output_dir"),
        "scratch_dir": config.get("scratch_dir"),
        "store_warnings": store_warnings,
        "active_accounts": len(active),
        "total_slots": len(status_rows),
        "accounts": status_rows,
        "verified_models": VERIFIED_CURRENT_MODELS,
    }
    print(json.dumps(info, indent=2))
    return 0 if active else 3


def cmd_seed(config: dict[str, Any], v2_shard: Path | None = None) -> int:
    queue = JobQueue(Path(config["queue_db"]), Path(config["output_dir"]))
    try:
        counts = seed_starter_jobs(queue, config.get("models", {}), v2_shard_path=v2_shard)
        print(
            json.dumps(
                {
                    "seeded": counts,
                    "v2_shard": str(v2_shard) if v2_shard else None,
                    "pending_total": queue.pending_count(),
                },
                indent=2,
            )
        )
    finally:
        queue.close()
    return 0


def cmd_run(config: dict[str, Any], report_path: Path, max_jobs: int | None, chain_judge: bool) -> int:
    cred_path = Path(config.get("credentials_file") or DEFAULT_CREDENTIALS_PATH)
    try:
        active, status_rows, store_warnings = resolve_accounts(config, auto_create_creds=True)
    except CredentialStoreError as exc:
        print(json.dumps({"status": "credential_store_error", "error": str(exc), "credentials_file": str(cred_path)}, indent=2))
        return 3

    queue = JobQueue(Path(config["queue_db"]), Path(config["output_dir"]))
    try:
        if not active:
            metrics = queue.compute_metrics()
            note = (
                f"blocked: 0 of {len(status_rows)} Gemini API account slots configured in "
                f"{cred_path}; no API calls executed"
            )
            write_teacher_report(
                report_path=report_path,
                config=config,
                accounts_status=status_rows,
                metrics=metrics,
                run_note=note,
            )
            print(
                json.dumps(
                    {
                        "status": "no_credentials",
                        "credentials_file": str(cred_path),
                        "store_warnings": store_warnings,
                        "active_accounts": 0,
                        "pending_jobs": queue.pending_count(),
                        "report_path": str(report_path),
                        "slot_names": [a.get("name") or a.get("slot") for a in config.get("accounts", [])[:5]],
                    },
                    indent=2,
                )
            )
            return 3

        pool = AccountPool(
            active,
            concurrency_per_account=int(config.get("scheduler", {}).get("concurrency_per_account", 1)),
        )
        transport = MultiKindTransport(
            base_url=str(config.get("api_base_url", "https://generativelanguage.googleapis.com")),
            api_version=str(config.get("api_version", "v1")),
            scratch_dir=Path(config.get("scratch_dir") or "/home/dev/.cache/krunkbots/scratch"),
        )
        scheduler = TeacherScheduler(
            config=config,
            queue=queue,
            pool=pool,
            transport=transport,
            chain_judge=chain_judge,
        )

        async def _execute() -> dict[str, Any]:
            try:
                return await scheduler.run(max_jobs=max_jobs)
            finally:
                await transport.aclose()

        summary = asyncio.run(_execute())
        metrics = queue.compute_metrics()
        write_teacher_report(
            report_path=report_path,
            config=config,
            accounts_status=status_rows,
            metrics=metrics,
            run_note=f"live run completed ({summary['processed']} jobs processed across {len(active)} accounts)",
        )
        print(json.dumps({"run": summary, "metrics": metrics, "report_path": str(report_path)}, indent=2))
        return 0
    finally:
        queue.close()


def cmd_report(config: dict[str, Any], report_path: Path) -> int:
    try:
        active, status_rows, _ = resolve_accounts(config, auto_create_creds=True)
    except CredentialStoreError as exc:
        print(json.dumps({"status": "credential_store_error", "error": str(exc)}, indent=2))
        return 3

    queue = JobQueue(Path(config["queue_db"]), Path(config["output_dir"]))
    try:
        metrics = queue.compute_metrics()
        note = (
            f"snapshot from SQLite ({len(active)} active slots configured)"
            if active
            else "offline snapshot (0 of 5 credential slots configured; no live API calls run)"
        )
        write_teacher_report(
            report_path=report_path,
            config=config,
            accounts_status=status_rows,
            metrics=metrics,
            run_note=note,
        )
        print(json.dumps({"report_path": str(report_path), "metrics": metrics}, indent=2))
        return 0
    finally:
        queue.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KrunkNative 5-account Gemini teacher and judge scheduler.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to accounts JSON config.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="Output path for teacher_report.md.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check 5 account slots, CLI/SDK availability, and runtime paths.")
    seed_p = sub.add_parser("seed", help="Enqueue deterministic KrunkNative starter jobs into the SQLite queue.")
    seed_p.add_argument("--v2-shard", type=Path, default=None, help="Optional v2 .jsonl or .jsonl.gz shard to critique/judge.")
    run_p = sub.add_parser("run", help="Run the 5-account parallel teacher scheduler.")
    run_p.add_argument("--max-jobs", type=int, default=None, help="Optional cap on jobs processed in this invocation.")
    run_p.add_argument("--no-chain-judge", action="store_true", help="Do not auto-enqueue authenticity_judge for synthetic demos.")
    sub.add_parser("report", help="Render docs/teacher_report.md from real SQLite queue state.")

    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "doctor":
        return cmd_doctor(config)
    if args.command == "seed":
        return cmd_seed(config, v2_shard=args.v2_shard)
    if args.command == "run":
        return cmd_run(config, args.report, args.max_jobs, not args.no_chain_judge)
    if args.command == "report":
        return cmd_report(config, args.report)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
