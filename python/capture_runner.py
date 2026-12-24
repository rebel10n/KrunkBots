#!/usr/bin/env python3
"""Concurrent read-only capture pipeline runner for our own KrunkNative lobbies.

Supports bounded-concurrency pulls from the edge host trace directory
(/var/log/krunk-human-trace-v10/shards/) using the existing SSH ControlMaster
socket, while recording server-side CPU, RAM, load average, and health endpoint
output before, during, and after the run.

Never writes to /var/log/krunk-human-trace-v10/, never restarts services, never
deploys, and never stages data under /home/dev.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from capture_build import build_from_manifest
from capture_labels import ServerStateSnapshot
from capture_manifest import build_manifest

DEFAULT_EDGE_HOST = "172.16.5.10"
DEFAULT_SSH_SOCKET = "/home/dev/.ssh/cm/root@172.16.5.10"
DEFAULT_REMOTE_SHARD_DIR = "/var/log/krunk-human-trace-v10/shards"
DEFAULT_STAGE_ROOT = Path("/var/tmp/krunk-data")


def _ssh_cmd(host: str, socket_path: str, remote_cmd: str) -> List[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "-S",
        socket_path,
        f"root@{host}",
        remote_cmd,
    ]


def sample_edge_telemetry(host: str, socket_path: str) -> Dict[str, Any]:
    """Read CPU, memory, load average, and health endpoint from edge (read-only)."""
    remote = (
        "health=$(curl -sS -m 5 http://127.0.0.1:8084/health || echo '{\"ok\":false}'); "
        "load=$(cat /proc/loadavg); "
        "mem=$(free -m | awk '/^Mem:/ {print $2,$3,$7}'); "
        "sb=$(ps -C server_bin -o pcpu=,rss= | awk '{c+=$1; r+=$2; n++} END {printf \"%d %.2f %.1f\", n+0, c+0, r/1024}'); "
        "vb=$(ps -C v10_bridge -o pcpu=,rss= | awk '{c+=$1; r+=$2} END {printf \"%.2f %.1f\", c+0, r/1024}'); "
        "kr=$(ps -C kr-server -o pcpu=,rss= | awk '{c+=$1; r+=$2} END {printf \"%.2f %.1f\", c+0, r/1024}'); "
        "printf 'HEALTH=%s\\nLOAD=%s\\nMEM=%s\\nSB=%s\\nVB=%s\\nKR=%s\\n' "
        "\"$health\" \"$load\" \"$mem\" \"$sb\" \"$vb\" \"$kr\""
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        _ssh_cmd(host, socket_path, remote),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    kv: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k] = v.strip()
    load_parts = kv.get("LOAD", "").split()
    mem_parts = kv.get("MEM", "0 0 0").split()
    sb_parts = kv.get("SB", "0 0 0").split()
    vb_parts = kv.get("VB", "0 0").split()
    kr_parts = kv.get("KR", "0 0").split()
    try:
        health_obj = json.loads(kv.get("HEALTH", "{}"))
    except json.JSONDecodeError:
        health_obj = {"raw": kv.get("HEALTH", "")}
    return {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "probe_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "health": health_obj,
        "load_1m": float(load_parts[0]) if len(load_parts) >= 1 else None,
        "load_5m": float(load_parts[1]) if len(load_parts) >= 2 else None,
        "load_15m": float(load_parts[2]) if len(load_parts) >= 3 else None,
        "mem_total_mib": int(mem_parts[0]) if len(mem_parts) >= 1 else None,
        "mem_used_mib": int(mem_parts[1]) if len(mem_parts) >= 2 else None,
        "mem_avail_mib": int(mem_parts[2]) if len(mem_parts) >= 3 else None,
        "server_bin_count": int(sb_parts[0]) if len(sb_parts) >= 1 else 0,
        "server_bin_cpu_pct": float(sb_parts[1]) if len(sb_parts) >= 2 else 0.0,
        "server_bin_rss_mib": float(sb_parts[2]) if len(sb_parts) >= 3 else 0.0,
        "v10_bridge_cpu_pct": float(vb_parts[0]) if len(vb_parts) >= 1 else 0.0,
        "v10_bridge_rss_mib": float(vb_parts[1]) if len(vb_parts) >= 2 else 0.0,
        "kr_server_cpu_pct": float(kr_parts[0]) if len(kr_parts) >= 1 else 0.0,
        "kr_server_rss_mib": float(kr_parts[1]) if len(kr_parts) >= 2 else 0.0,
    }


def list_remote_shards(host: str, socket_path: str, remote_dir: str) -> List[str]:
    remote = f"ls -1 {remote_dir}/*.jsonl {remote_dir}/*.jsonl.gz 2>/dev/null || true"
    proc = subprocess.run(
        _ssh_cmd(host, socket_path, remote),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def pull_one_shard(
    host: str,
    socket_path: str,
    remote_path: str,
    dest_dir: Path,
) -> Dict[str, Any]:
    name = Path(remote_path).name
    dest = dest_dir / name
    tmp = dest_dir / f".{name}.part"
    t0 = time.monotonic()
    with open(tmp, "wb") as fh:
        proc = subprocess.run(
            _ssh_cmd(host, socket_path, f"cat -- '{remote_path}'"),
            stdout=fh,
            stderr=subprocess.PIPE,
            timeout=60,
        )
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"failed to pull {remote_path}: {proc.stderr.decode('utf-8', 'replace')}")
    tmp.replace(dest)
    size_bytes = dest.stat().st_size
    return {
        "filename": name,
        "dest": str(dest),
        "size_bytes": size_bytes,
        "elapsed_s": round(time.monotonic() - t0, 4),
    }


def _current_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_edge_pull(
    host: str,
    socket_path: str,
    remote_dir: str,
    stage_root: Path,
    concurrency: int,
    max_rss_mib: int,
    server_state_path: Optional[Path] = None,
    build_dataset: bool = True,
) -> Dict[str, Any]:
    if str(stage_root.resolve()).startswith("/home/dev"):
        raise ValueError(f"refusing to stage under /home/dev: {stage_root}")

    raw_dir = stage_root / "raw"
    manifest_dir = stage_root / "manifest"
    dataset_dir = stage_root / "datasets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    telemetry_before = sample_edge_telemetry(host, socket_path)
    remote_files = list_remote_shards(host, socket_path, remote_dir)
    if not remote_files:
        raise RuntimeError(f"no shards found in {host}:{remote_dir}")

    pulled: List[Dict[str, Any]] = []
    t0 = time.monotonic()
    telemetry_during: Optional[Dict[str, Any]] = None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(pull_one_shard, host, socket_path, rf, raw_dir) for rf in remote_files]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            pulled.append(fut.result())
            if telemetry_during is None and idx >= max(1, len(remote_files) // 2):
                telemetry_during = sample_edge_telemetry(host, socket_path)
            rss = _current_rss_mib()
            if rss > max_rss_mib:
                raise MemoryError(f"runner RSS {rss:.1f} MiB exceeded cap {max_rss_mib} MiB")

    pull_elapsed_s = max(time.monotonic() - t0, 1e-6)
    telemetry_after = sample_edge_telemetry(host, socket_path)

    total_bytes = sum(x["size_bytes"] for x in pulled)
    local_shards = [Path(x["dest"]) for x in pulled]
    state = ServerStateSnapshot.from_json_file(server_state_path) if server_state_path else None
    manifest_summary = build_manifest(
        local_shards,
        manifest_dir,
        server_state=state,
        extra_meta={
            "edge_host": host,
            "remote_dir": remote_dir,
            "concurrency": concurrency,
            "pull_elapsed_s": round(pull_elapsed_s, 4),
            "pull_bytes_per_sec": round(total_bytes / pull_elapsed_s, 1),
            "runner_max_rss_mib": round(_current_rss_mib(), 2),
        },
    )

    dataset_report: Optional[Dict[str, Any]] = None
    if build_dataset and manifest_summary["compile_eligible_shards"] > 0:
        out_npz = dataset_dir / "own_lobby_batch1.npz"
        dataset_report = build_from_manifest(
            Path(manifest_summary["manifest_path"]),
            out_npz,
            human_only=False,
        )

    run_report = {
        "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage_root": str(stage_root.resolve()),
        "concurrency": concurrency,
        "shards_pulled": len(pulled),
        "bytes_pulled": total_bytes,
        "pull_elapsed_s": round(pull_elapsed_s, 4),
        "pull_bytes_per_sec": round(total_bytes / pull_elapsed_s, 1),
        "runner_max_rss_mib": round(_current_rss_mib(), 2),
        "telemetry_before": telemetry_before,
        "telemetry_during": telemetry_during,
        "telemetry_after": telemetry_after,
        "manifest_summary": manifest_summary,
        "dataset_report": dataset_report,
    }
    report_path = manifest_dir / "capture_run_report.json"
    report_path.write_text(json.dumps(run_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    run_report["run_report_path"] = str(report_path.resolve())
    return run_report


def main() -> int:
    p = argparse.ArgumentParser(description="High-throughput read-only capture runner for own lobbies")
    p.add_argument("--host", default=DEFAULT_EDGE_HOST, help="Edge SSH host")
    p.add_argument("--ssh-socket", default=DEFAULT_SSH_SOCKET, help="SSH ControlMaster socket")
    p.add_argument("--remote-dir", default=DEFAULT_REMOTE_SHARD_DIR, help="Remote shard directory (read-only)")
    p.add_argument("--stage-root", type=Path, default=DEFAULT_STAGE_ROOT, help="Local staging root (not /home/dev)")
    p.add_argument("--concurrency", type=int, default=8, help="Concurrent shard pull workers")
    p.add_argument("--max-rss-mib", type=int, default=2048, help="Runner RSS abort threshold (MiB)")
    p.add_argument("--server-state", type=Path, default=None, help="Optional ServerStateSnapshot JSON")
    p.add_argument("--no-build", action="store_true", help="Skip dataset compilation")
    args = p.parse_args()

    report = run_edge_pull(
        host=args.host,
        socket_path=args.ssh_socket,
        remote_dir=args.remote_dir,
        stage_root=args.stage_root,
        concurrency=args.concurrency,
        max_rss_mib=args.max_rss_mib,
        server_state_path=args.server_state,
        build_dataset=not args.no_build,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
