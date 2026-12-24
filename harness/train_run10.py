#!/usr/bin/env python3
"""Train canonical KRBOT1 (48 -> 128(ReLU) -> 64(ReLU) -> 14) for run10 combat win.

Builds on run9_combat_win with three targeted fixes grounded in eval_n72 diagnostics:
1. Fire-volume unlock: run9 already beat cs2_proxy_hard on accuracy (83.0% vs 81.6%) and
   dmg/hit (33.4 vs 30.6), but fired 2.7x fewer shots (53 vs 141). Since simbots.rs
   already gates firing on nn_yaw_err < 0.075 && nn_pitch_err < 0.10125, the teacher
   emits fire=1.0 across a wider angular gate (--fire-yaw-gate/--fire-pitch-gate) so the
   NN never drops a cooldown tick once the crosshair enters the hitscan cone.
2. Exact simbots.rs runtime alignment: 0-tick hitscan aim lead, headshot height bias
   (0.86 steady / 0.78 moving), RAY_PROBE_MAX_DIST=25.0 from eye height, STUCK_TRIGGER_S=0.45,
   and strafe_phase wrapped mod TAU at 2.8 rad/s with sin(strafe_phase) >= 0.0.
3. Map-coordinate invariance: zeroes absolute self_pos (obs[0:3]) inputs/weights so the
   policy cannot memorize train-map coordinates and generalizes to held-out maps.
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


def zero_pos_input_weights(model: KrBotPolicyNet) -> None:
    """Zero first-layer weights reading obs[0:3] (absolute self_pos) for map invariance."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 2 and param.shape[1] == OBS_DIM:
                param[:, 0:3].zero_()
                return


def train_epoch_set(
    model: KrBotPolicyNet,
    opt: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    obs_np: np.ndarray,
    act_np: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
    fire_pos_weight: float,
    vis_weight: float,
    aim_vis_weight: float,
    zero_self_pos: bool,
    aim_invariance: bool,
) -> float:
    x_all = torch.from_numpy(obs_np).to(device)
    y_all = torch.from_numpy(act_np).to(device)
    if zero_self_pos:
        x_all[:, 0:3] = 0.0
    n = x_all.shape[0]
    cont_idx = list(CONT_ACTION_IDXS)
    bin_idx = list(BINARY_ACTION_IDXS)

    vis_mask = (x_all[:, 17] > 0.5) & (x_all[:, 25] > 0.5)
    sample_w = torch.ones(n, dtype=torch.float32, device=device)
    sample_w[vis_mask] = vis_weight

    # Heavy aim weight on visible-enemy ticks, extra sharp when target is near center.
    near_center = vis_mask & (x_all[:, 26].abs() < 0.25) & (x_all[:, 27].abs() < 0.25)
    aim_w = torch.full((n, 1), 1.5, dtype=torch.float32, device=device)
    aim_w[vis_mask] = aim_vis_weight
    aim_w[near_center] = aim_vis_weight * 2.0

    # Sparse binary heads ([2=jump, 3=crouch, 4=fire, 7=reload]).
    pos_w = torch.tensor([2.0, 2.0, fire_pos_weight, 2.0], dtype=torch.float32, device=device)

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
            aw = aim_w[idx]

            if aim_invariance:
                vm = (xb[:, 17] > 0.5) & (xb[:, 25] > 0.5)
                if vm.any():
                    xb = xb.clone()
                    # Decouple combat aiming from navigation goal/threat/yaw-heading leakage.
                    drop = vm & (torch.rand(xb.shape[0], device=device) < 0.5)
                    if drop.any():
                        xb[drop, 42] = torch.rand(int(drop.sum()), device=device) * 2.0
                        xb[drop, 43] = torch.rand(int(drop.sum()), device=device) * 2.0 - 1.0
                        xb[drop, 41] = torch.rand(int(drop.sum()), device=device) * 2.0 - 1.0
                        ang = torch.rand(int(drop.sum()), device=device) * (2.0 * np.pi)
                        xb[drop, 14] = torch.sin(ang)
                        xb[drop, 15] = torch.cos(ang)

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
    if zero_self_pos:
        zero_pos_input_weights(model)
    return last_loss


def report_fit(model: KrBotPolicyNet, obs_np: np.ndarray, act_np: np.ndarray, device: torch.device) -> None:
    model.eval()
    x = torch.from_numpy(obs_np).to(device)
    with torch.no_grad():
        raw_out = model(x)
        logits = (raw_out[0] if isinstance(raw_out, tuple) else raw_out).cpu().numpy()
    cont = np.tanh(logits[:, [0, 1, 5, 6]])
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits[:, [2, 3, 4, 7]], -30.0, 30.0)))
    vis = (obs_np[:, 17] > 0.5) & (obs_np[:, 25] > 0.5)
    if vis.any():
        dy_mae = float(np.abs(cont[vis, 2] - act_np[vis, 5]).mean())
        dp_mae = float(np.abs(cont[vis, 3] - act_np[vis, 6]).mean())
        fw_mae = float(np.abs(cont[vis, 0] - act_np[vis, 0]).mean())
        rt_mae = float(np.abs(cont[vis, 1] - act_np[vis, 1]).mean())
        ft = act_np[vis, 4] > 0.5
        fp = prob[vis, 2] > 0.5
        tp = int((ft & fp).sum())
        rec = tp / max(1, int(ft.sum()))
        prec = tp / max(1, int(fp.sum()))
        print(
            f"[fit] vis={int(vis.sum())} ({100.0 * vis.mean():.1f}%) "
            f"dyaw_MAE={dy_mae:.4f} dpitch_MAE={dp_mae:.4f} "
            f"fwd_MAE={fw_mae:.4f} right_MAE={rt_mae:.4f} "
            f"fire_rec={100.0 * rec:.1f}% fire_prec={100.0 * prec:.1f}%",
            flush=True,
        )
    nonvis = ~vis
    if nonvis.any():
        jt = 100.0 * float((act_np[nonvis, 2] > 0.5).mean())
        jp = 100.0 * float((prob[nonvis, 0] > 0.5).mean())
        dy_nv = float(np.abs(cont[nonvis, 2] - act_np[nonvis, 5]).mean())
        print(f"[fit] nonvis={int(nonvis.sum())} jump={jt:.2f}%/{jp:.2f}% dyaw_MAE={dy_nv:.4f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collector", type=Path, required=True)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/var/tmp/krunk-data/aim_training/run10_combat_win"),
    )
    ap.add_argument("--maps", default="burg,littletown,sandstorm")
    ap.add_argument("--seeds", default="101,202,303,404,505,606")
    ap.add_argument("--ticks", type=int, default=900)
    ap.add_argument(
        "--opponents",
        default="cs2_proxy_hard,cs2_proxy_expert,native_autobhop",
    )
    ap.add_argument("--combat-spawn-frac", type=float, default=0.85)
    ap.add_argument("--lead-ticks", type=float, default=0.0)
    ap.add_argument("--fire-yaw-gate", type=float, default=0.35)
    ap.add_argument("--fire-pitch-gate", type=float, default=0.35)
    ap.add_argument("--fire-pos-weight", type=float, default=4.0)
    ap.add_argument("--vis-weight", type=float, default=2.5)
    ap.add_argument("--aim-vis-weight", type=float, default=10.0)
    ap.add_argument("--zero-self-pos", action="store_true", default=True)
    ap.add_argument("--no-zero-self-pos", action="store_false", dest="zero_self_pos")
    ap.add_argument("--aim-invariance", action="store_true", default=True)
    ap.add_argument("--no-aim-invariance", action="store_false", dest="aim_invariance")
    ap.add_argument("--betas", default="1.0,0.65,0.35,0.15")
    ap.add_argument("--epochs-per-round", type=int, default=18)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=20261225)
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
    if args.zero_self_pos:
        zero_pos_input_weights(model)
    betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]
    total_epochs = len(betas) * args.epochs_per_round
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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
            "--fire-yaw-gate", f"{args.fire_yaw_gate:.3f}",
            "--fire-pitch-gate", f"{args.fire_pitch_gate:.3f}",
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
            fire_pos_weight=args.fire_pos_weight,
            vis_weight=args.vis_weight,
            aim_vis_weight=args.aim_vis_weight,
            zero_self_pos=args.zero_self_pos,
            aim_invariance=args.aim_invariance,
        )
        export_krbot1_binary(model, krbot_path)
        print(
            f"[round {r}] beta={beta:.2f} raw_frames={len(obs_cat)} "
            f"vis={vis_n} ({vis_pct:.1f}%) jump={jump_n} crouch={crouch_n} "
            f"fire={fire_n} lr={scheduler.get_last_lr()[0]:.6f} loss={loss:.5f}",
            flush=True,
        )

    obs_eval = np.concatenate(all_obs, axis=0)
    if args.zero_self_pos:
        obs_eval = obs_eval.copy()
        obs_eval[:, 0:3] = 0.0
    report_fit(model, obs_eval, np.concatenate(all_act, axis=0), device)

    export_krbot1_json(
        model,
        json_path,
        fixture_only_not_trained=False,
        dataset_tier="run10_combat_win",
    )
    dt = time.monotonic() - t0
    print(
        f"DONE run10_combat_win in {dt:.1f}s "
        f"krbot={krbot_path} ({sha256_file(krbot_path)[:16]}) "
        f"json={json_path} ({sha256_file(json_path)[:16]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
