#!/usr/bin/env python3
"""Reproducible PoCs for KrunkBots trainer/pipeline math and integrity defects.

Run against the current tree with:
  /home/dev/.venvs/krunkbots/bin/python /home/dev/src/krunkbots/docs/defect_poc/poc_trainer_math.py

Each check returns PASS when the defect is ABSENT (fixed) and FAIL when the
defect is REPRODUCED.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/dev/src/krunkbots")
PY = "/home/dev/.venvs/krunkbots/bin/python"
sys.path.insert(0, str(ROOT / "python"))

import build_reference_from_shards as brfs  # noqa: E402
import compile_dataset as cd  # noqa: E402
import trainer as tr  # noqa: E402


def check_d1_krbot2_mode_conditioning() -> tuple[bool, str]:
    sig_ppo = inspect.signature(tr.run_ppo_epoch)
    sig_eval = inspect.signature(tr.evaluate_policy)
    src = (ROOT / "python" / "trainer.py").read_text(encoding="utf-8")
    uses_mode_id = "args.mode_id" in src and src.count("args.mode_id") > 1
    loads_ep_mode = "episode_mode_id" in src
    ok = (
        ("mode_id" in sig_ppo.parameters)
        and ("mode_id" in sig_eval.parameters)
        and uses_mode_id
        and loads_ep_mode
    )
    detail = (
        f"run_ppo_epoch has mode_id={'mode_id' in sig_ppo.parameters}, "
        f"evaluate_policy has mode_id={'mode_id' in sig_eval.parameters}, "
        f"args.mode_id refs={src.count('args.mode_id')}, "
        f"loads episode_mode_id={loads_ep_mode}"
    )
    return ok, detail


def check_d2_krbot2_warm_start_deadlock() -> tuple[bool, str]:
    torch.manual_seed(0)
    v1 = tr.KrBotPolicyNet()
    v2 = tr.KrBot2PolicyNet()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v1.krbot"
        tr.export_krbot1_binary(v1, p)
        v2.warm_start_from_krbot1_file(p)
    x = torch.randn(4, tr.OBS_DIM)
    mc = torch.zeros(4, tr.KRBOT2_MODE_OBS_DIM)
    mid = torch.tensor([0, 1, 20, 3], dtype=torch.long)
    out = v2.actor_forward(x, mc, mid)
    out.sum().backward()
    g_fc1_emb = float(v2.fc1.weight.grad[:, 64:72].abs().max().item())
    g_emb = float(v2.mode_embed.weight.grad.abs().max().item())
    # Check step-0 parity vs v1 AND non-zero gradient on fc1[:, 64:72]
    with torch.no_grad():
        out_v1 = v1.actor_forward(x)
        parity = float((out - out_v1).abs().max().item())
    ok = (parity == 0.0) and (g_fc1_emb > 0.0)
    detail = f"step0_parity={parity:.3e}, max_grad_fc1_emb={g_fc1_emb:.3e}, max_grad_mode_embed={g_emb:.3e}"
    return ok, detail


def check_d3_ppo_truncation_bootstrap() -> tuple[bool, str]:
    src = inspect.getsource(tr.run_ppo_epoch)
    has_trunc_bootstrap = ("truncated" in src) and ("last_val" in src or "bootstrap" in src)
    has_hard_zero = "nv = 0.0 if done_buf[i] else val_buf[i + 1]" in src
    ok = has_trunc_bootstrap and (not has_hard_zero)
    detail = f"has_trunc_bootstrap={has_trunc_bootstrap}, hard_zeros_nv_on_horizon_end={has_hard_zero}"
    return ok, detail


def check_d4_ref_builder_imperfection_rule() -> tuple[bool, str]:
    src = (ROOT / "python" / "build_reference_from_shards.py").read_text(encoding="utf-8")
    uses_stale_67 = "float(dwell) > 67.0" in src
    uses_auth_fn = "is_imperfect_jump_dwell" in src
    # Concrete disagreement cases at 30 Hz:
    d0_ref = 0.0 > 67.0
    d0_auth = tr.is_imperfect_jump_dwell(0.0)
    d70_ref = 70.0 > 67.0
    d70_auth = tr.is_imperfect_jump_dwell(70.0)
    ok = (not uses_stale_67) and uses_auth_fn
    detail = (
        f"uses_stale_67={uses_stale_67}, uses_is_imperfect_jump_dwell={uses_auth_fn}, "
        f"dwell=0ms(ref={d0_ref},auth={d0_auth}), dwell=70ms(ref={d70_ref},auth={d70_auth})"
    )
    return ok, detail


def check_d5_bc_to_ppo_optimizer_reset() -> tuple[bool, str]:
    src = (ROOT / "python" / "trainer.py").read_text(encoding="utf-8")
    reuses_in_place = 'pg["lr"] = args.refine_lr' in src
    ok = not reuses_in_place
    detail = f"reuses_bc_adamw_state_for_ppo={reuses_in_place}"
    return ok, detail


def check_d6_checkpoint_resume_rng_fidelity() -> tuple[bool, str]:
    src = inspect.getsource(tr.save_checkpoint)
    saves_rng = all(k in src for k in ("rng_state", "py_rng_state", "np_rng_state"))
    ok = saves_rng
    detail = f"save_checkpoint_stores_rng_states={saves_rng}"
    return ok, detail


def check_d7_ppo_clamped_action_logprob() -> tuple[bool, str]:
    src = inspect.getsource(tr.run_ppo_epoch)
    clamps_before_logp = (
        "c_act = torch.clamp(torch.distributions.Normal(c_means, std).sample(), -1.0, 1.0)" in src
    )
    # Quantify bias when mean=0.95, std=0.20 (approx 40% of samples exceed 1.0)
    torch.manual_seed(0)
    dist = torch.distributions.Normal(torch.tensor([0.95]), torch.tensor([0.20]))
    raw_s = dist.sample((10000,)).squeeze(-1)
    clamped_frac = float((raw_s > 1.0).float().mean().item())
    lp_unclamped_at_clamp = float(dist.log_prob(torch.tensor([1.0])).item())
    ok = not clamps_before_logp
    detail = (
        f"clamps_before_logp={clamps_before_logp}, clamped_frac_at_mean0.95={clamped_frac:.3f}, "
        f"normal_logp_at_1.0={lp_unclamped_at_clamp:.3f} (missing tail mass)"
    )
    return ok, detail


def check_d8_ppo_partial_minibatch_weight() -> tuple[bool, str]:
    src = inspect.getsource(tr.run_ppo_epoch)
    # With n=6*90=540, mb=128, tail batch is 28 samples -> 4.57x per-sample gradient weight
    has_weighted_or_drop = ("drop_last" in src) or ("idx.numel() / float(mb)" in src) or ("idx.numel() / float(n)" in src)
    n, mb = 540, 128
    tail = n % mb
    ratio = mb / tail if tail else 1.0
    ok = has_weighted_or_drop
    detail = f"weighted_or_drop_partial_mb={has_weighted_or_drop}, n={n}, mb={mb}, tail={tail}, tail_sample_weight_ratio={ratio:.2f}x"
    return ok, detail


def check_d9_reference_integrity() -> tuple[bool, str]:
    src = (ROOT / "python" / "trainer.py").read_text(encoding="utf-8")
    checks_overlap = ("reference_sha256" in src) and ("dataset_sha256" in src)
    checks_missing_ref = "FileNotFoundError" in src and "--reference" in src
    meta_has_mode = '"mode_id":' in src
    ok = checks_overlap and checks_missing_ref and meta_has_mode
    detail = (
        f"records_dataset_and_ref_sha256={checks_overlap}, "
        f"fails_closed_missing_ref={checks_missing_ref}, "
        f"sidecar_has_mode_id={meta_has_mode}"
    )
    return ok, detail


def check_d10_imperf_penalty_and_first_jump() -> tuple[bool, str]:
    # 1) Check tick-0 jump imperfection flag
    env = tr.BhopSimEnv()
    env.reset(random.Random(1))
    act = np.zeros(tr.ACT_DIM, dtype=np.float32)
    act[2] = 1.0  # jump immediately on tick 0
    _, rew, info = env.step(act)
    first_jump_imperfect = info["hop_imperfect"] > 0.5

    # 2) Check actual penalty formula at imperf_rate=0.0 with defaults
    src = inspect.getsource(tr.run_ppo_epoch)
    imperf_low = 0.03
    imperf_penalty = 0.40
    if "gap = (imperf_low - imperf_rate)" in src:
        pen_at_zero = max(imperf_penalty, 0.50) * ((imperf_low - 0.0) / max(imperf_low, 1e-6)) * 1.0
    else:
        pen_at_zero = imperf_penalty * (imperf_low - 0.0) * 1.0
    clean_bonus = 0.50 - 0.10
    net_clean_adv = clean_bonus - pen_at_zero

    ok = (not first_jump_imperfect) and (net_clean_adv <= 0.0)
    detail = (
        f"tick0_first_jump_flagged_imperfect={first_jump_imperfect} (time_since_land=2.0s), "
        f"pen_at_0pct={pen_at_zero:.4f} vs clean_bonus={clean_bonus:.2f} -> net_clean_adv={net_clean_adv:+.4f}"
    )
    return ok, detail


def check_d11_dagger_clip_and_rng() -> tuple[bool, str]:
    src = inspect.getsource(tr.run_dagger_epoch)
    has_clip = "clip_grad_norm_" in src
    passes_rng = "env.step(act, rng=rng)" in src
    ok = has_clip and passes_rng
    detail = f"dagger_has_grad_clip={has_clip}, dagger_passes_rng_to_step={passes_rng}"
    return ok, detail


def check_d13_compile_dataset_validation() -> tuple[bool, str]:
    src = (ROOT / "python" / "compile_dataset.py").read_text(encoding="utf-8")
    checks_mode_id = "0 <= mode_id < 38" in src or "KRBOT2_NUM_MODES" in src or "mode_id out of range" in src
    checks_hp = '"hp"' in src and "_check_finite_float" in src and 'rec["hp"]' in src
    ok = checks_mode_id and checks_hp
    detail = f"validates_mode_id_range={checks_mode_id}, validates_hp_finite={checks_hp}"
    return ok, detail


def check_d14_trainer_test_suite() -> tuple[bool, str]:
    p = ROOT / "python" / "test_trainer.py"
    ok = p.exists()
    detail = f"test_trainer.py exists={ok}"
    return ok, detail


def check_d15_colab_krbot2_parity_check() -> tuple[bool, str]:
    src = (ROOT / "python" / "build_colab_bundle.py").read_text(encoding="utf-8")
    # Look specifically at the krbot2 branch
    idx = src.find('if POLICY_ARCH == "krbot2":')
    branch = src[idx : idx + 2600] if idx >= 0 else ""
    ok = "json_vs_bin_max_err" in branch or "eval_scalar_f32" in branch
    detail = f"colab_krbot2_verifies_json_vs_bin_parity={ok}"
    return ok, detail


def check_seed_determinism_and_export() -> tuple[bool, str]:
    # Not a defect check; verifies what DOES hold (control checks)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        syn = d / "syn.jsonl.gz"
        out1 = d / "r1"
        out2 = d / "r2"
        subprocess.run(
            [PY, str(ROOT / "python" / "generate_synthetic_dataset.py"), "--out", str(syn), "--episodes", "2", "--ticks-per-episode", "30", "--seed", "7"],
            check=True, capture_output=True,
        )
        for out in (out1, out2):
            subprocess.run(
                [PY, str(ROOT / "python" / "trainer.py"), "--dataset", str(syn), "--output-dir", str(out), "--bc-epochs", "2", "--refine-mode", "ppo", "--refine-epochs", "2", "--refine-episodes", "2", "--refine-horizon", "30", "--seed", "42", "--device", "cpu"],
                check=True, capture_output=True,
            )
        b1 = (out1 / "policy_weights.krbot").read_bytes()
        b2 = (out2 / "policy_weights.krbot").read_bytes()
        # Strip wall_sec (col 2) when comparing metrics.csv
        def strip_wall(p: Path) -> list[str]:
            lines = p.read_text(encoding="utf-8").splitlines()
            out = [lines[0]]
            for ln in lines[1:]:
                parts = ln.split(",")
                parts[2] = "0"
                out.append(",".join(parts))
            return out
        m_eq = strip_wall(out1 / "metrics.csv") == strip_wall(out2 / "metrics.csv")
        b_eq = b1 == b2
        return (m_eq and b_eq), f"krbot_byte_identical={b_eq} ({hashlib.sha256(b1).hexdigest()[:12]}), metrics_excl_wall_identical={m_eq}"


def main() -> int:
    checks = [
        ("D1", "CRITICAL", check_d1_krbot2_mode_conditioning),
        ("D2", "CRITICAL", check_d2_krbot2_warm_start_deadlock),
        ("D3", "CRITICAL", check_d3_ppo_truncation_bootstrap),
        ("D4", "CRITICAL", check_d4_ref_builder_imperfection_rule),
        ("D5", "HIGH", check_d5_bc_to_ppo_optimizer_reset),
        ("D6", "HIGH", check_d6_checkpoint_resume_rng_fidelity),
        ("D7", "HIGH", check_d7_ppo_clamped_action_logprob),
        ("D8", "HIGH", check_d8_ppo_partial_minibatch_weight),
        ("D9", "HIGH", check_d9_reference_integrity),
        ("D10", "HIGH", check_d10_imperf_penalty_and_first_jump),
        ("D11", "MEDIUM", check_d11_dagger_clip_and_rng),
        ("D13", "MEDIUM", check_d13_compile_dataset_validation),
        ("D14", "MEDIUM", check_d14_trainer_test_suite),
        ("D15", "LOW", check_d15_colab_krbot2_parity_check),
    ]
    failed = 0
    for did, sev, fn in checks:
        ok, detail = fn()
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"[{status}] {did} ({sev}): {detail}")

    ctrl_ok, ctrl_detail = check_seed_determinism_and_export()
    print(f"[CTRL-{'PASS' if ctrl_ok else 'FAIL'}] SEED_DET: {ctrl_detail}")
    print(f"Summary: {len(checks) - failed}/{len(checks)} passed, {failed} defects reproduced")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
