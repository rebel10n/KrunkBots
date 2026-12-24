#!/usr/bin/env python3
"""Train canonical KRBOT1 (48 -> 128(ReLU) -> 64(ReLU) -> 14) via real Rust DAgger rollouts.

Collects real kr-server::sim + kr-server::simbots rollouts using
collect_real_map_rollouts on training maps (burg, littletown, sandstorm),
strictly holding out subzero, undergrowth, freight for harness evaluation.
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from trainer import (
    ACT_DIM,
    BINARY_ACTION_IDXS,
    CONT_ACTION_IDXS,
    OBS_DIM,
    KrBotPolicyNet,
    export_krbot1_binary,
    export_krbot1_json,
    sha256_file,
)


def load_krdemo(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:8] != b"KRDEMO1\0":
        raise ValueError(f"bad KRDEMO1 magic in {path}")
    arr = np.frombuffer(raw[8:], dtype=np.float32)
    stride = OBS_DIM + ACT_DIM
    n = len(arr) // stride
    arr = arr[: n * stride].reshape(n, stride)
    return arr[:, :OBS_DIM].copy(), arr[:, OBS_DIM:].copy()


def build_grounded_aim_samples(
    obs: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 20000,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize dense aim-tracking samples grounded on real rollout geometry/rays/positions."""
    src_idx = rng.integers(0, len(obs), size=n_samples)
    o = obs[src_idx].copy()
    a = np.zeros((n_samples, ACT_DIM), dtype=np.float32)

    yaw_err = rng.uniform(-1.0, 1.0, size=n_samples).astype(np.float32)
    pitch_err = rng.uniform(-0.45, 0.45, size=n_samples).astype(np.float32)
    # Mix tight on-target samples so the 0.068 rad fire cone is sharply learned.
    tight_n = n_samples // 3
    yaw_err[:tight_n] = rng.uniform(-0.14, 0.14, size=tight_n).astype(np.float32)
    pitch_err[:tight_n] = rng.uniform(-0.14, 0.14, size=tight_n).astype(np.float32)

    dist_u = rng.uniform(10.0, 95.0, size=n_samples).astype(np.float32)
    o[:, 11] = rng.uniform(0.15, 1.0, size=n_samples).astype(np.float32)  # ammo_ratio > 0
    o[:, 13] = 0.0                                                         # not reloading
    o[:, 17] = 1.0                                                         # has_enemy
    o[:, 24] = np.clip(dist_u / 60.0, 0.0, 3.0)
    o[:, 25] = 1.0                                                         # enemy_los
    o[:, 26] = np.clip(yaw_err / np.float32(math.pi), -1.0, 1.0)
    o[:, 27] = np.clip(pitch_err / np.float32(math.pi * 0.5), -1.0, 1.0)
    o[:, 28] = rng.uniform(0.1, 1.0, size=n_samples).astype(np.float32)
    o[:, 45] = 0.5                                                         # Engage behavior

    # Exact PD aim targets matching Pro rate (yaw 7.5 rad/s, pitch 5.5 rad/s at 30 Hz).
    yaw_rate_tick = 7.5 / 30.0
    pitch_rate_tick = 5.5 / 30.0
    a[:, 5] = np.clip((0.92 * yaw_err) / yaw_rate_tick, -1.0, 1.0)
    a[:, 6] = np.clip((0.92 * pitch_err) / pitch_rate_tick, -1.0, 1.0)
    a[:, 4] = ((np.abs(yaw_err) <= 0.068) & (np.abs(pitch_err) <= 0.095)).astype(np.float32)
    sdir = np.where(o[:, 47] >= 0.0, 1.0, -1.0).astype(np.float32)
    a[:, 1] = 0.85 * sdir
    a[:, 8] = sdir
    a[:, 0] = np.where(dist_u > 35.0, 0.75, 0.0).astype(np.float32)
    a[:, 2] = 0.0
    a[:, 3] = 0.0
    a[:, 7] = 0.0
    return o, a


def augment_batch(obs: np.ndarray, act: np.ndarray, rng: np.random.Generator, oversample_vis: int = 10, grounded_n: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """Oversample visible-enemy frames and add real-map-grounded aim samples to prevent combat starvation."""
    vis = np.where((obs[:, 17] > 0.5) & (obs[:, 25] > 0.5))[0]
    parts_o = [obs]
    parts_a = [act]
    if len(vis) > 0:
        for _ in range(oversample_vis):
            o_aug = obs[vis].copy()
            a_aug = act[vis].copy()
            k = len(vis)
            o_aug[:, 0] = rng.uniform(-3.5, 3.5, size=k)
            o_aug[:, 1] = rng.uniform(-0.2, 0.8, size=k)
            o_aug[:, 2] = rng.uniform(-3.5, 3.5, size=k)
            ang = rng.uniform(-math.pi, math.pi, size=k)
            o_aug[:, 14] = np.sin(ang)
            o_aug[:, 15] = np.cos(ang)
            base_r = rng.uniform(0.15, 1.0, size=(k, 1))
            o_aug[:, 29:37] = np.clip(base_r + rng.uniform(-0.2, 0.3, size=(k, 8)), 0.05, 1.0)
            o_aug[:, 38] = rng.uniform(0.45, 0.95, size=k)
            o_aug[:, 40] = rng.uniform(0.05, 1.0, size=k)
            o_aug[:, 42] = rng.uniform(0.05, 4.0, size=k)
            o_aug[:, 43] = rng.uniform(-1.0, 1.0, size=k)
            parts_o.append(o_aug)
            parts_a.append(a_aug)
    go, ga = build_grounded_aim_samples(obs, rng, n_samples=grounded_n)
    parts_o.append(go)
    parts_a.append(ga)
    return np.concatenate(parts_o, axis=0), np.concatenate(parts_a, axis=0)


def train_epoch_set(
    model: KrBotPolicyNet,
    opt: torch.optim.Optimizer,
    obs_np: np.ndarray,
    act_np: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> float:
    x_all = torch.from_numpy(obs_np).to(device)
    y_all = torch.from_numpy(act_np).to(device)
    n = x_all.shape[0]
    cont_idx = list(CONT_ACTION_IDXS)
    bin_idx = list(BINARY_ACTION_IDXS)
    # Upweight visible-enemy frames slightly so aim/fire stay crisp alongside bhop nav.
    sample_w = torch.ones(n, dtype=torch.float32, device=device)
    vis_mask = (x_all[:, 17] > 0.5) & (x_all[:, 25] > 0.5)
    sample_w[vis_mask] = 2.5

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_all[idx]
            yb = y_all[idx]
            wb = sample_w[idx]

            raw_out = model(xb)
            logits = raw_out[0] if isinstance(raw_out, tuple) else raw_out
            # Continuous tanh targets: [0,1,5,6,8]
            c_pred = torch.tanh(logits[:, cont_idx])
            c_targ = yb[:, cont_idx]
            c_loss = ((c_pred - c_targ) ** 2 * wb.unsqueeze(1)).mean()
            # Extra aim precision weight on indices 5 (dyaw) and 6 (dpitch).
            aim_err = ((torch.tanh(logits[:, [5, 6]]) - yb[:, [5, 6]]) ** 2) * wb.unsqueeze(1)
            aim_loss = aim_err.mean() * 4.0

            # Binary BCE targets: [2=jump, 3=crouch, 4=fire, 7=reload]
            b_logits = logits[:, bin_idx]
            b_targ = yb[:, bin_idx]
            # Emphasize fire precision alongside bhop jump/crouch.
            pos_w = torch.tensor([1.5, 2.0, 4.0, 2.0], dtype=torch.float32, device=device)
            b_loss = F.binary_cross_entropy_with_logits(b_logits, b_targ, pos_weight=pos_w, reduction="none")
            b_loss = (b_loss * wb.unsqueeze(1)).mean()

            loss = c_loss + aim_loss + b_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss.item())
            steps += 1
        last_loss = tot / max(1, steps)
    return last_loss


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collector", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("/var/tmp/krunk-data/aim_training/run7_rust_dagger"))
    ap.add_argument("--maps", default="burg,littletown,sandstorm")
    ap.add_argument("--seeds", default="101,202,303,404,505,606")
    ap.add_argument("--ticks", type=int, default=900)
    ap.add_argument("--opponents", default="cs2_proxy_hard,native_autobhop,greedy_walk_baseline")
    ap.add_argument("--epochs-per-round", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    rollout_dir = args.out_dir / "rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    krbot_path = args.out_dir / "policy_weights.krbot"
    json_path = args.out_dir / "policy_weights.json"

    model = KrBotPolicyNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    betas = [1.0, 0.65, 0.35, 0.15]
    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []

    t0 = time.monotonic()
    for r, beta in enumerate(betas):
        out_demo = rollout_dir / f"round{r}.krdemo"
        cmd = [
            str(args.collector),
            "--maps", args.maps,
            "--seeds", args.seeds if r == 0 else ",".join(str(int(s) + r * 1000) for s in args.seeds.split(",")),
            "--ticks", str(args.ticks),
            "--opponents", args.opponents,
            "--beta", f"{beta:.2f}",
            "--out", str(out_demo),
        ]
        if r > 0:
            cmd += ["--weights", str(krbot_path)]
        print(f"[round {r}] collecting: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"[round {r}] {proc.stdout.strip()}", flush=True)

        obs_r, act_r = load_krdemo(out_demo)
        all_obs.append(obs_r)
        all_act.append(act_r)
        obs_cat = np.concatenate(all_obs, axis=0)
        act_cat = np.concatenate(all_act, axis=0)
        obs_tr, act_tr = augment_batch(obs_cat, act_cat, rng, oversample_vis=10, grounded_n=20000)

        vis_n = int(((obs_cat[:, 17] > 0.5) & (obs_cat[:, 25] > 0.5)).sum())
        jump_n = int((act_cat[:, 2] > 0.5).sum())
        crouch_n = int((act_cat[:, 3] > 0.5).sum())
        fire_n = int((act_cat[:, 4] > 0.5).sum())

        loss = train_epoch_set(
            model, opt, obs_tr, act_tr,
            epochs=args.epochs_per_round,
            batch_size=512,
            device=device,
        )
        export_krbot1_binary(model, krbot_path)
        print(
            f"[round {r}] beta={beta:.2f} raw_frames={len(obs_cat)} train_frames={len(obs_tr)} "
            f"vis={vis_n} jump={jump_n} crouch={crouch_n} fire={fire_n} loss={loss:.5f}",
            flush=True,
        )

    export_krbot1_json(
        model,
        json_path,
        fixture_only_not_trained=False,
        dataset_tier="run7_rust_dagger",
    )
    dt = time.monotonic() - t0
    print(
        f"DONE run7_rust_dagger in {dt:.1f}s "
        f"krbot={krbot_path} ({sha256_file(krbot_path)[:16]}) "
        f"json={json_path} ({sha256_file(json_path)[:16]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
