#!/usr/bin/env python3
"""Pull exported KRBOT1 weights (`krunkbots-mlp-v1`) and metrics from Google Drive or HTTPS onto /dev/loop2."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict

from trainer import ACT_DIM, CANONICAL_PARAM_COUNT, FEATURE_NAMES, HIDDEN_1, HIDDEN_2, OBS_DIM, WEIGHTS_SCHEMA_V1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_krbot1_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("schema") != WEIGHTS_SCHEMA_V1:
        raise ValueError(f"Unexpected schema: {data.get('schema')} (expected {WEIGHTS_SCHEMA_V1})")
    if data.get("obs_dim") != OBS_DIM or data.get("act_dim") != ACT_DIM:
        raise ValueError(f"Dimension mismatch: obs_dim={data.get('obs_dim')} act_dim={data.get('act_dim')}")
    feats = data.get("features")
    if feats != FEATURE_NAMES:
        raise ValueError("features array does not match canonical kr-bots::features::FEATURE_NAMES")

    layers = data.get("layers", [])
    expected_shapes = [(OBS_DIM, HIDDEN_1, "relu"), (HIDDEN_1, HIDDEN_2, "relu"), (HIDDEN_2, ACT_DIM, "identity")]
    if len(layers) != len(expected_shapes):
        raise ValueError(f"Expected {len(expected_shapes)} layers, got {len(layers)}")

    total_params = 0
    for idx, (layer, (exp_in, exp_out, exp_act)) in enumerate(zip(layers, expected_shapes)):
        li = int(layer["in_dim"])
        lo = int(layer["out_dim"])
        la = str(layer["activation"])
        if (li, lo, la) != (exp_in, exp_out, exp_act):
            raise ValueError(f"Layer {idx} mismatch: got {(li, lo, la)}, expected {(exp_in, exp_out, exp_act)}")
        w = layer["weight"]
        b = layer["bias"]
        if len(w) != lo or any(len(row) != li for row in w) or len(b) != lo:
            raise ValueError(f"Layer {idx} matrix/bias shape mismatch")
        if any(not math.isfinite(float(v)) for row in w for v in row) or any(not math.isfinite(float(v)) for v in b):
            raise ValueError(f"Layer {idx} has non-finite weight/bias")
        total_params += lo * li + lo

    if total_params != CANONICAL_PARAM_COUNT:
        raise ValueError(f"Param count {total_params} != {CANONICAL_PARAM_COUNT}")

    return {
        "schema": data["schema"],
        "fixture_only_not_trained": bool(data.get("fixture_only_not_trained", False)),
        "param_count": total_params,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def fetch_rclone(remote_path: str, dest_dir: Path, include_checkpoints: bool) -> None:
    rclone = shutil.which("rclone")
    if not rclone:
        raise RuntimeError("rclone not found on PATH")
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [rclone, "copy", remote_path, str(dest_dir), "--progress"]
    if not include_checkpoints:
        cmd.extend(["--exclude", "*.pt", "--exclude", "*.pth"])
    print("[fetch] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def fetch_gdown(source: str, dest_dir: Path) -> None:
    gdown = shutil.which("gdown")
    if not gdown:
        raise RuntimeError("gdown not found on PATH; install with `uv pip install gdown` or use --backend rclone")
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = (
        [gdown, "--folder", source, "-O", str(dest_dir)]
        if "folders/" in source
        else [gdown, "--fuzzy", source, "-O", str(dest_dir / "policy_weights.json")]
    )
    print("[fetch] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def fetch_https(url: str, dest_dir: Path, filename: str) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    print(f"[fetch] downloading {url} -> {target}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as resp, open(target, "wb") as out:
        shutil.copyfileobj(resp, out)


def main() -> int:
    p = argparse.ArgumentParser(description="Pull KRBOT1 weights and metrics onto /dev/loop2")
    p.add_argument("--backend", choices=["rclone", "gdown", "https", "validate-only"], default="rclone")
    p.add_argument("--source", type=str, default="gdrive:krunkbots/runs/latest")
    p.add_argument("--dest-dir", type=Path, default=Path("/home/dev/.cache/krunkbots/pulled/latest"))
    p.add_argument("--filename", type=str, default="policy_weights.json")
    p.add_argument("--include-checkpoints", action="store_true")
    args = p.parse_args()

    if args.backend == "rclone":
        fetch_rclone(args.source, args.dest_dir, args.include_checkpoints)
    elif args.backend == "gdown":
        fetch_gdown(args.source, args.dest_dir)
    elif args.backend == "https":
        fetch_https(args.source, args.dest_dir, args.filename)

    weights_path = args.dest_dir / "policy_weights.json"
    if not weights_path.exists():
        print(f"[error] {weights_path} not found", file=sys.stderr)
        return 1

    info = validate_krbot1_json(weights_path)
    print(
        f"[ok] validated {weights_path}: schema={info['schema']} params={info['param_count']} "
        f"fixture_only={info['fixture_only_not_trained']} bytes={info['bytes']} sha256={info['sha256'][:16]}...",
        flush=True,
    )
    metrics_path = args.dest_dir / "metrics.csv"
    if metrics_path.exists():
        print(f"[ok] metrics present: {metrics_path} ({metrics_path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
