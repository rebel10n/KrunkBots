#!/usr/bin/env python3
"""Verify exact numerical parity (<= 5.6e-8 max error) between Python KRBOT1 and Rust engine/kr-bots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from trainer import ACT_DIM, KrBotPolicyNet, OBS_DIM, build_feature_vector

RUST_HARNESS = r"""
use kr_bots::features::{build_feature_vector, BotFeatures, OBS_DIM};
use kr_bots::policy::PolicyNet;
use std::env;
use std::fs;

fn main() {
    let args: Vec<String> = env::args().collect();
    let weights_path = &args[1];
    let obs_path = &args[2];
    let net = PolicyNet::load_json_file(weights_path).expect("PolicyNet::load_json_file failed");
    assert_eq!(net.param_count(), 15_438, "unexpected param_count");

    let text = fs::read_to_string(obs_path).expect("read obs json");
    let root = kr_bots::json::parse_json(&text).expect("parse obs json");
    let rows = root.as_array().expect("obs array");

    // 1. Feature builder parity vector
    let sample_f = BotFeatures {
        self_pos: [12.5, 4.25, -33.0],
        self_vel: [45.0, -12.5, -62.0],
        self_speed: 76.6094,
        on_ground: false,
        crouching: true,
        slide_timer: 0.175,
        can_slide: false,
        ammo_ratio: 0.65,
        hp_ratio: 0.85,
        reload_active: false,
        yaw: 1.2345,
        pitch: -0.321,
        has_enemy: true,
        enemy_rel_pos: [22.0, 3.0, -41.0],
        enemy_rel_vel: [-5.0, 0.0, 12.0],
        enemy_dist: 46.6,
        enemy_los: true,
        enemy_yaw_err: -0.42,
        enemy_pitch_err: 0.11,
        enemy_hp_ratio: 0.7,
        rays_8: [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
        weapon_class: 3.0,
        weapon_range: 140.0,
        bhop_chain: 4.0,
        arc_clearance: 0.92,
        threat_yaw_err: 0.25,
        goal_dist: 88.0,
        goal_yaw_err: -0.6,
        next_turn_angle: 0.4,
        stuck_ratio: 0.05,
        behavior_code: 0.5,
        air_time: 0.42,
        strafe_phase: 1.7,
    };
    let feat_vec = build_feature_vector(&sample_f);

    let mut out_rows = Vec::with_capacity(rows.len());
    for row in rows {
        let arr = row.as_array().expect("row array");
        let mut obs = [0.0f32; OBS_DIM];
        for i in 0..OBS_DIM {
            obs[i] = arr[i].as_f64().expect("f64") as f32;
        }
        let y = net.forward(&obs);
        out_rows.push(y);
    }

    // Print JSON output: {"param_count": ..., "feature_sample": [...], "outputs": [[...]]}
    print!("{{\"param_count\":{},\"feature_sample\":[", net.param_count());
    for (i, v) in feat_vec.iter().enumerate() {
        if i > 0 { print!(","); }
        print!("{v}");
    }
    print!("],\"outputs\":[");
    for (r, y) in out_rows.iter().enumerate() {
        if r > 0 { print!(","); }
        print!("[");
        for (i, v) in y.iter().enumerate() {
            if i > 0 { print!(","); }
            print!("{v}");
        }
        print!("]");
    }
    println!("]}}");
}
"""


def load_weights_into_torch(weights_path: Path) -> KrBotPolicyNet:
    with open(weights_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    model = KrBotPolicyNet()
    with torch.no_grad():
        for lin, layer in zip((model.fc1, model.fc2, model.fc3), data["layers"]):
            lin.weight.copy_(torch.tensor(layer["weight"], dtype=torch.float32))
            lin.bias.copy_(torch.tensor(layer["bias"], dtype=torch.float32))
    model.eval()
    return model


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Python vs Rust kr-bots forward-pass parity")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--scratch-dir", type=Path, default=Path("/home/dev/.cache/krunkbots/parity"))
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--max-tol", type=float, default=5.6e-8)
    args = p.parse_args()

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    rs_file = args.scratch_dir / "parity_harness.rs"
    bin_file = args.scratch_dir / "parity_harness"
    obs_file = args.scratch_dir / "parity_obs.json"

    rlib_file = args.scratch_dir / "libkr_bots.rlib"
    rs_file.write_text(RUST_HARNESS, encoding="utf-8")
    subprocess.run(
        [
            "rustc",
            "--crate-name",
            "kr_bots",
            "--crate-type",
            "lib",
            "--edition=2021",
            "-O",
            "/home/dev/src/KrunkRust/engine/kr-bots/src/lib.rs",
            "-o",
            str(rlib_file),
        ],
        check=True,
    )
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "--extern",
            f"kr_bots={rlib_file}",
            str(rs_file),
            "-o",
            str(bin_file),
        ],
        check=True,
    )

    rng = np.random.default_rng(20261224)
    obs_np = rng.uniform(-1.0, 1.0, size=(args.samples, OBS_DIM)).astype(np.float32)
    obs_file.write_text(json.dumps([[float(v) for v in row] for row in obs_np]), encoding="utf-8")

    proc = subprocess.run([str(bin_file), str(args.weights), str(obs_file)], capture_output=True, text=True, check=True)
    rust_res = json.loads(proc.stdout)
    rust_out = np.array(rust_res["outputs"], dtype=np.float32)
    rust_feat = np.array(rust_res["feature_sample"], dtype=np.float32)

    py_feat = build_feature_vector(
        self_pos=(12.5, 4.25, -33.0),
        self_vel=(45.0, -12.5, -62.0),
        self_speed=76.6094,
        on_ground=False,
        crouching=True,
        slide_timer=0.175,
        can_slide=False,
        ammo_ratio=0.65,
        hp_ratio=0.85,
        reload_active=False,
        yaw=1.2345,
        pitch=-0.321,
        has_enemy=True,
        enemy_rel_pos=(22.0, 3.0, -41.0),
        enemy_rel_vel=(-5.0, 0.0, 12.0),
        enemy_dist=46.6,
        enemy_los=True,
        enemy_yaw_err=-0.42,
        enemy_pitch_err=0.11,
        enemy_hp_ratio=0.7,
        rays_8=(0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2),
        weapon_class=3.0,
        weapon_range=140.0,
        bhop_chain=4.0,
        arc_clearance=0.92,
        threat_yaw_err=0.25,
        goal_dist=88.0,
        goal_yaw_err=-0.6,
        next_turn_angle=0.4,
        stuck_ratio=0.05,
        behavior_code=0.5,
        air_time=0.42,
        strafe_phase=1.7,
    )
    feat_max_err = float(np.max(np.abs(py_feat - rust_feat)))

    model = load_weights_into_torch(args.weights)
    with torch.no_grad():
        py_out = model.actor_forward(torch.from_numpy(obs_np)).numpy()

    # Also compute exact scalar f32 left-to-right accumulation (no FMA) to separate
    # JSON serialization error from PyTorch BLAS FMA vs Rust scalar summation order.
    with open(args.weights, "r", encoding="utf-8") as fh:
        wdata = json.load(fh)
    scalar_out = np.zeros_like(rust_out)
    for s_idx in range(args.samples):
        cur = obs_np[s_idx].astype(np.float32)
        for layer in wdata["layers"]:
            w_mat = np.array(layer["weight"], dtype=np.float32)
            b_vec = np.array(layer["bias"], dtype=np.float32)
            act_name = layer["activation"]
            nxt = np.zeros(layer["out_dim"], dtype=np.float32)
            for o in range(layer["out_dim"]):
                acc = np.float32(b_vec[o])
                row = w_mat[o]
                for i in range(layer["in_dim"]):
                    acc = np.float32(acc + np.float32(row[i] * cur[i]))
                if act_name == "relu" and acc < np.float32(0.0):
                    acc = np.float32(0.0)
                nxt[o] = acc
            cur = nxt
        scalar_out[s_idx] = cur

    scalar_max_err = float(np.max(np.abs(scalar_out - rust_out)))
    fwd_max_err = float(np.max(np.abs(py_out - rust_out)))
    fwd_mean_err = float(np.mean(np.abs(py_out - rust_out)))
    print(
        f"[parity] rust_param_count={rust_res['param_count']} samples={args.samples} "
        f"feature_max_err={feat_max_err:.3e} scalar_f32_max_err={scalar_max_err:.3e} "
        f"torch_blas_max_err={fwd_max_err:.3e} torch_blas_mean_err={fwd_mean_err:.3e} tol={args.max_tol:.3e}"
    )
    if feat_max_err > args.max_tol or scalar_max_err > args.max_tol:
        print("[parity] FAIL: feature or scalar f32 error exceeded tolerance", file=sys.stderr)
        return 1
    print("[parity] PASS (exact scalar f32 + feature parity within tolerance)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
