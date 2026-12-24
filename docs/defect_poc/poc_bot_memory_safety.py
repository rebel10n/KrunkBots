#!/usr/bin/env python3
"""Reproducible PoC runner for kr-bots / human_trace memory safety & concurrency defects.

Runs targeted Rust unit tests / probes against /home/dev/src/KrunkRust to verify each
finding before and after fixes.
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KR_ROOT = Path("/home/dev/src/KrunkRust")
POLICY_RS = KR_ROOT / "engine/kr-bots/src/policy.rs"
KRBOT2_RS = KR_ROOT / "engine/kr-bots/src/krbot2.rs"
JSON_RS = KR_ROOT / "engine/kr-bots/src/json.rs"
HUMANIZE_RS = KR_ROOT / "engine/kr-bots/src/humanize.rs"
HUMAN_TRACE_RS = KR_ROOT / "engine/kr-server/src/human_trace.rs"
COMMANDS_RS = KR_ROOT / "engine/kr-server/src/commands.rs"


def run_rust_probe(name: str, code: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="kr_poc_") as td:
        src_dir = Path(td) / "src"
        src_dir.mkdir()
        main_rs = src_dir / "main.rs"
        cargo_toml = Path(td) / "Cargo.toml"
        cargo_toml.write_text(
            f"""[package]
name = "kr_poc_{name}"
version = "0.1.0"
edition = "2021"

[dependencies]
kr-bots = {{ path = "{KR_ROOT / 'engine/kr-bots'}" }}
""",
            encoding="utf-8",
        )
        main_rs.write_text(code, encoding="utf-8")
        return subprocess.run(
            ["cargo", "run", "--quiet"],
            cwd=td,
            env={**os.environ, "CARGO_TARGET_DIR": str(KR_ROOT / "target")},
            capture_output=True,
            text=True,
            timeout=60,
        )


def check_mem01_div_zero():
    print("=== MEM-01: PolicyNet::from_json_str div-by-zero panic (bias=[], 1D weight) ===")
    code = r'''
fn main() {
    let bad = r#"{"schema":"krunkbots-mlp-v1","layers":[{"bias":[],"weight":[1.0,2.0]}]}"#;
    let res = kr_bots::PolicyNet::from_json_str(bad);
    match res {
        Ok(_) => { eprintln!("UNEXPECTED Ok"); std::process::exit(2); }
        Err(e) => { println!("REJECTED cleanly: {e}"); }
    }
}
'''
    p = run_rust_probe("mem01", code)
    if p.returncode != 0:
        print(f"FAIL (reproduced panic): exit={p.returncode}\n{p.stderr.strip()}")
        return False
    print(f"PASS: {p.stdout.strip()}")
    return True


def check_mem02_batch_bounds():
    print("=== MEM-02: forward_batch slice mismatch panic & AVX2 bounds check ===")
    policy = POLICY_RS.read_text(encoding="utf-8")
    krbot2 = KRBOT2_RS.read_text(encoding="utf-8")
    issues = []
    if "fn try_forward_batch" not in policy:
        issues.append("policy.rs missing try_forward_batch (only panicking assert_eq! forward_batch)")
    if "fn try_forward_batch" not in krbot2:
        issues.append("krbot2.rs missing try_forward_batch (only panicking assert_eq! forward_batch)")
    avx_block = policy.split("unsafe fn forward_batch8_avx2")[1][:600] if "unsafe fn forward_batch8_avx2" in policy else ""
    if "input_soa.len() <" not in avx_block and "in_dim.checked_mul(8)" not in policy:
        issues.append("policy.rs forward_batch8_into lacks runtime bounds check before unsafe AVX2")
    if issues:
        for i in issues:
            print(f"FAIL: {i}")
        return False
    print("PASS: try_forward_batch and AVX2 bounds guards present")
    return True


def check_mem03_unbounded_file_reads():
    print("=== MEM-03: Unbounded fs::read / fs::read_to_string on policy loaders ===")
    issues = []
    for label, path in [("policy.rs", POLICY_RS), ("krbot2.rs", KRBOT2_RS)]:
        src = path.read_text(encoding="utf-8")
        if "read_file_bounded" not in src and ".take(" not in src:
            issues.append(f"{label} uses unbounded fs::read/fs::read_to_string")
    cmd = COMMANDS_RS.read_text(encoding="utf-8")
    if "live_policy_summary" in cmd:
        seg = cmd.split("fn live_policy_summary")[1][:1400]
        if "std::fs::read(p)" in seg:
            issues.append("commands.rs live_policy_summary uses unbounded std::fs::read(p)")
    if issues:
        for i in issues:
            print(f"FAIL: {i}")
        return False
    print("PASS: bounded file reads in place")
    return True


def check_mem04_split_lock_and_poison():
    print("=== MEM-04: Split-lock torn read & poison panic on global policy ===")
    src = KRBOT2_RS.read_text(encoding="utf-8")
    issues = []
    if "GLOBAL_V1_POLICY_CACHE" in src:
        issues.append("krbot2.rs splits GLOBAL_LOADED_POLICY and GLOBAL_V1_POLICY_CACHE across two RwLocks")
    if '.expect("kr-bots global' in src:
        issues.append("krbot2.rs panics on poisoned RwLock via .expect()")
    if issues:
        for i in issues:
            print(f"FAIL: {i}")
        return False
    print("PASS: unified atomic RwLock with poison recovery")
    return True


def check_mem05_json_dos_and_escape():
    print("=== MEM-05: json.rs O(N^2) UTF-8 scan, unbounded nodes, unescaped control chars ===")
    src = JSON_RS.read_text(encoding="utf-8")
    issues = []
    if "std::str::from_utf8(&self.bytes[start..])" in src:
        issues.append("json.rs parse_string validates full tail slice on every non-ASCII byte (O(N^2))")
    if "MAX_JSON_BYTES" not in src:
        issues.append("json.rs missing MAX_JSON_BYTES cap")
    if "MAX_JSON_NODES" not in src:
        issues.append("json.rs missing MAX_JSON_NODES cap")
    code = r'''
fn main() {
    let out = kr_bots::json::escape_json_string("a\x08b\x00c");
    if out.as_bytes().iter().any(|&b| b < 0x20) {
        eprintln!("CONTROL BYTE LEAKED: {:?}", out.as_bytes());
        std::process::exit(1);
    }
    println!("ESCAPED: {out}");
}
'''
    p = run_rust_probe("mem05_esc", code)
    if p.returncode != 0:
        issues.append(f"escape_json_string leaked raw control byte: {p.stderr.strip()}")
    if issues:
        for i in issues:
            print(f"FAIL: {i}")
        return False
    print("PASS: O(1) UTF-8 decode, size/node caps, and control-char escaping verified")
    return True


def check_mem06_malformed_dims():
    print("=== MEM-06: Malformed declared dimensions silently ignored ===")
    code = r'''
fn main() {
    let mut net_v1 = kr_bots::PolicyNet::from_layers(
        kr_bots::WEIGHTS_SCHEMA_V1.to_string(),
        vec![kr_bots::DenseLayer::new(
            kr_bots::OBS_DIM,
            kr_bots::ACT_DIM,
            vec![0.0; kr_bots::OBS_DIM * kr_bots::ACT_DIM],
            vec![0.0; kr_bots::ACT_DIM],
            kr_bots::Activation::Identity,
        ).unwrap()],
        true,
    ).unwrap();
    let j = net_v1.to_json_string().replace("\"obs_dim\":48", "\"obs_dim\":\"garbage\"");
    match kr_bots::PolicyNet::from_json_str(&j) {
        Ok(_) => { eprintln!("ACCEPTED garbage obs_dim!"); std::process::exit(1); }
        Err(e) => { println!("REJECTED garbage obs_dim: {e}"); }
    }
    let _ = &mut net_v1;
}
'''
    p = run_rust_probe("mem06", code)
    if p.returncode != 0:
        print(f"FAIL: {p.stderr.strip()}")
        return False
    print(f"PASS: {p.stdout.strip()}")
    return True


def check_mem07_human_trace():
    print("=== MEM-07: human_trace.rs total disk cap, pending_damage leak, drop deadlock, gzip --, symlink dir ===")
    src = HUMAN_TRACE_RS.read_text(encoding="utf-8")
    issues = []
    if "TRACE_MAX_TOTAL_BYTES" not in src:
        issues.append("human_trace.rs missing TRACE_MAX_TOTAL_BYTES cap across round rotations")
    if "MAX_PENDING_DAMAGE_EVENTS" not in src:
        issues.append("human_trace.rs pending_damage Vec is unbounded")
    if "fn remove_player" not in src:
        issues.append("human_trace.rs missing remove_player() eviction for departed players")
    if 'Command::new("gzip").arg("-f").arg(path)' in src:
        issues.append("human_trace.rs gzip invocation missing '--' end-of-options separator")
    if "symlink_metadata" not in src:
        issues.append("human_trace.rs does not reject symlink shards_dir")
    if "let _ = self.tx.send(WriterCmd::Shutdown);" in src:
        issues.append("human_trace.rs Drop::drop uses blocking tx.send(Shutdown) on bounded channel")
    if issues:
        for i in issues:
            print(f"FAIL: {i}")
        return False
    print("PASS: human_trace.rs caps, eviction, non-blocking shutdown, gzip --, and symlink check present")
    return True


def check_mem08_ground_wait_drift():
    print("=== MEM-08: humanize.rs ground_wait_elapsed_s unbounded f32 accumulation ===")
    src = HUMANIZE_RS.read_text(encoding="utf-8")
    if "state.ground_wait_elapsed_s += dt;" in src:
        print("FAIL: humanize.rs accumulates ground_wait_elapsed_s without upper clamp")
        return False
    print("PASS: ground_wait_elapsed_s clamped")
    return True


def main():
    checks = [
        ("MEM-01", check_mem01_div_zero),
        ("MEM-02", check_mem02_batch_bounds),
        ("MEM-03", check_mem03_unbounded_file_reads),
        ("MEM-04", check_mem04_split_lock_and_poison),
        ("MEM-05", check_mem05_json_dos_and_escape),
        ("MEM-06", check_mem06_malformed_dims),
        ("MEM-07", check_mem07_human_trace),
        ("MEM-08", check_mem08_ground_wait_drift),
    ]
    failed = []
    for cid, fn in checks:
        ok = fn()
        if not ok:
            failed.append(cid)
        print()
    print(f"Summary: {len(checks) - len(failed)}/{len(checks)} passed, failed={failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
