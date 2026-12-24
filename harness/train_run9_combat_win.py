#!/usr/bin/env python3
"""Train canonical KRBOT1 (48 -> 128(ReLU) -> 64(ReLU) -> 14) for run9 combat win.

Uses 100% real Rust kr-server::sim + kr-server::simbots DAgger rollouts from
collect_real_map_rollouts with predictive velocity lead, tighter LOS pursuit,
and combat-rich real-map spawn mixes (zero synthetic uniform-angle samples).
Strictly holds out subzero, undergrowth, and freight for harness evaluation.
"""

from __future__ import annotations

import argparse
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


def train_epoch_set(
    model: KrBotPolicyNet,
    opt: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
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

    vis_mask = (x_all[:, 17] > 0.5) & (x_all[:, 25] > 0.5)
    sample_w = torch.ones(n, dtype=torch.float32, device=device)
    sample_w[vis_mask] = 2.0

    # Extra aim precision multiplier on visible-enemy ticks so crosshair stays locked.
    aim_w = torch.full((n, 1), 1.5, dtype=torch.float32, device=device)
    aim_w[vis_mask] = 8.0

    # Moderate positive weights for sparse binary heads ([2=jump, 3=crouch, 4=fire, 7=reload]).
    pos_w = torch.tensor([2.0, 2.0, 3.0, 2.0], dtype=torch.float32, device=device)

    last_loss = 0.0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        steps = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_all[idx].clone()
            yb = y_all[idx]
            wb = sample_w[idx]
            aw = aim_w[idx]

            # Map-coordinate invariance: jitter absolute self_pos (obs[0..3]) so the MLP
            # generalizes to held-out maps (subzero, undergrowth, freight) instead of memorizing coordinates.
            pos_mask = torch.rand(xb.shape[0], 1, device=device) < 0.7
            pos_jitter = (torch.rand(xb.shape[0], 3, device=device) * 2.0 - 1.0) * 3.0
            xb[:, 0:3] = torch.where(pos_mask, pos_jitter, xb[:, 0:3])

            raw_out = model(xb)
            logits = raw_out[0] if isinstance(raw_out, tuple) else raw_out

            c_pred = torch.tanh(logits[:, cont_idx])
            c_targ = yb[:, cont_idx]
            c_loss = (((c_pred - c_targ) ** 2) * wb.unsqueeze(1)).mean()

            aim_err = (torch.tanh(logits[:, [5, 6]]) - yb[:, [5, 6]]) ** 2
            aim_loss = (aim_err * aw).mean()

            b_logits = logits[:, bin_idx]
            b_targ = yb[:, bin_idx]
            b_loss = F.binary_cross_entropy_with_logits(
                b_logits, b_targ, pos_weight=pos_w, reduction="none"
            )
            b_loss = (b_loss * wb.unsqueeze(1)).mean()

            loss = c_loss + aim_loss + b_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss.item())
            steps += 1
        scheduler.step()
        last_loss = tot / max(1, steps)
    return last_loss


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collector", type=Path, required=True)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/var/tmp/krunk-data/aim_training/run9_combat_win"),
    )
    ap.add_argument("--maps", default="burg,littletown,sandstorm")
    ap.add_argument("--seeds", default="101,202,303,404,505,606")
    ap.add_argument("--ticks", type=int, default=900)
    ap.add_argument(
        "--opponents",
        default="cs2_proxy_hard,cs2_proxy_expert,native_autobhop",
    )
    ap.add_argument("--combat-spawn-frac", type=float, default=0.65)
    ap.add_argument("--lead-ticks", type=float, default=0.8)
    ap.add_argument("--betas", default="1.0,0.65,0.35,0.15")
    ap.add_argument("--epochs-per-round", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")

    rollout_dir = args.out_dir / "rollouts"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    krbot_path = args.out_dir / "policy_weights.krbot"
    json_path = args.out_dir / "policy_weights.json"

    model = KrBotPolicyNet().to(device)
    betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]
    total_epochs = len(betas) * args.epochs_per_round
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, total_epochs), eta_min=args.lr * 0.1
    )

    all_obs: list[np.ndarray] = []
    all_act: list[np.ndarray] = []

    t0 = time.monotonic()
    for r, beta in enumerate(betas):
        out_demo = rollout_dir / f"round{r}.krdemo"
        seeds_str = (
            args.seeds
            if r == 0
            else ",".join(str(int(s) + r * 1000) for s in args.seeds.split(","))
        )
        cmd = [
            str(args.collector),
            "--maps", args.maps,
            "--seeds", seeds_str,
            "--ticks", str(args.ticks),
            "--opponents", args.opponents,
            "--beta", f"{beta:.2f}",
            "--combat-spawn-frac", f"{args.combat_spawn_frac:.2f}",
            "--lead-ticks", f"{args.lead_ticks:.2f}",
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

        vis_n = int(((obs_cat[:, 17] > 0.5) & (obs_cat[:, 25] > 0.5)).sum())
        vis_pct = 100.0 * vis_n / max(1, len(obs_cat))
        jump_n = int((act_cat[:, 2] > 0.5).sum())
        crouch_n = int((act_cat[:, 3] > 0.5).sum())
        fire_n = int((act_cat[:, 4] > 0.5).sum())

        loss = train_epoch_set(
            model,
            opt,
            scheduler,
            obs_cat,
            act_cat,
            epochs=args.epochs_per_round,
            batch_size=512,
            device=device,
        )
        export_krbot1_binary(model, krbot_path)
        print(
            f"[round {r}] beta={beta:.2f} raw_frames={len(obs_cat)} "
            f"vis={vis_n} ({vis_pct:.1f}%) jump={jump_n} crouch={crouch_n} "
            f"fire={fire_n} lr={scheduler.get_last_lr()[0]:.6f} loss={loss:.5f}",
            flush=True,
        )

    export_krbot1_json(
        model,
        json_path,
        fixture_only_not_trained=False,
        dataset_tier="run9_combat_win",
    )
    dt = time.monotonic() - t0
    print(
        f"DONE run9_combat_win in {dt:.1f}s "
        f"krbot={krbot_path} ({sha256_file(krbot_path)[:16]}) "
        f"json={json_path} ({sha256_file(json_path)[:16]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
