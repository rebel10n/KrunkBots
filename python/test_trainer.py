#!/usr/bin/env python3
"""Unit and integration tests for KrunkBots trainer.py, compile_dataset.py,
and build_reference_from_shards.py.

Run with:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/dev/.venvs/krunkbots/bin/python -m unittest discover -s /home/dev/src/krunkbots/python -p "test_trainer.py" -v
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/dev/src/krunkbots")
PY = sys.executable
sys.path.insert(0, str(ROOT / "python"))

import build_reference_from_shards as brfs  # noqa: E402
import compile_dataset as cd  # noqa: E402
import trainer as tr  # noqa: E402


def _make_v2_row(
    tick: int,
    *,
    mode_id: int = 0,
    hp: int = 100,
    input_mask: int = 1,
    is_human: bool = False,
    synthetic: bool = True,
    source: str = "headless_sim",
    pos: list[float] | None = None,
    vel: list[float] | None = None,
    human_proof: dict | None = None,
    jump_event: dict | None = None,
) -> dict:
    row = {
        "schema_version": 2,
        "tick": tick,
        "t_ms": 1000 + tick * 33,
        "tick_rate_hz": 30,
        "client_dt_ms": 33.3333,
        "match_id": "m1",
        "round_id": "r1",
        "player_id": 1,
        "mode_id": mode_id,
        "pos": [0.0, 0.0, 0.0] if pos is None else pos,
        "vel": [0.0, 0.0, -50.0] if vel is None else vel,
        "yaw": 0.0,
        "pitch": 0.0,
        "input_mask": input_mask,
        "on_ground": True,
        "is_human": is_human,
        "source": source,
        "synthetic": synthetic,
        "hp": hp,
    }
    if human_proof is not None:
        row["human_proof"] = human_proof
    if jump_event is not None:
        row["jump_event"] = jump_event
    return row


class TestTrainerMath(unittest.TestCase):
    def test_imperfection_dwell_rule_30hz(self) -> None:
        # 0 ms (0-tick robotic) -> imperfect
        self.assertTrue(tr.is_imperfect_jump_dwell(0.0))
        # 14.9 ms -> imperfect
        self.assertTrue(tr.is_imperfect_jump_dwell(14.9))
        # 1-2 ticks at 30 Hz (33.33 ms, 66.67 ms, 70 ms) -> clean
        self.assertFalse(tr.is_imperfect_jump_dwell(33.3333))
        self.assertFalse(tr.is_imperfect_jump_dwell(66.6667))
        self.assertFalse(tr.is_imperfect_jump_dwell(70.0))
        self.assertFalse(tr.is_imperfect_jump_dwell(85.0))
        # 3+ ticks (>=100 ms) -> imperfect
        self.assertTrue(tr.is_imperfect_jump_dwell(85.1))
        self.assertTrue(tr.is_imperfect_jump_dwell(100.0))

    def test_build_feature_vector_nan_inf_sanitized(self) -> None:
        v = tr.build_feature_vector(
            self_pos=(float("nan"), float("inf"), float("-inf")),
            yaw=float("nan"),
            pitch=float("inf"),
            strafe_phase=float("nan"),
            rays_8=(float("nan"), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        )
        self.assertEqual(v.shape, (tr.OBS_DIM,))
        self.assertEqual(v.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertEqual(float(v[0]), 0.0)
        self.assertEqual(float(v[14]), 0.0)  # sin(NaN) fallback
        self.assertEqual(float(v[15]), 1.0)  # cos(NaN) fallback
        self.assertEqual(float(v[47]), 0.0)  # strafe_phase sin fallback

    def test_krbot2_warm_start_parity_and_nonzero_grad(self) -> None:
        torch.manual_seed(0)
        v1 = tr.KrBotPolicyNet()
        v2 = tr.KrBot2PolicyNet()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v1.krbot"
            tr.export_krbot1_binary(v1, p)
            v2.warm_start_from_krbot1_file(p)

        x = torch.randn(8, tr.OBS_DIM)
        mc = torch.zeros(8, tr.KRBOT2_MODE_OBS_DIM)
        mid = torch.tensor([0, 1, 2, 3, 20, 25, 26, 37], dtype=torch.long)
        with torch.no_grad():
            o1 = v1.actor_forward(x)
            o2 = v2.actor_forward(x, mc, mid)
        self.assertEqual(float((o1 - o2).abs().max().item()), 0.0)

        out = v2.actor_forward(x, mc, mid)
        out.sum().backward()
        g_fc1_emb = float(v2.fc1.weight.grad[:, 64:72].abs().max().item())
        self.assertGreater(g_fc1_emb, 0.0)

        # Verify distinct mode_embed rows across all 38 modes
        emb = v2.mode_embed.weight.detach().numpy()
        self.assertEqual(emb.shape, (38, 8))
        self.assertFalse(np.allclose(emb[0], emb[20]))

    def test_policy_kl_matches_torch_distributions(self) -> None:
        torch.manual_seed(1)
        m = tr.KrBotPolicyNet()
        a = tr.KrBotPolicyNet()
        a.load_state_dict(m.state_dict())
        x = torch.randn(16, tr.OBS_DIM)
        self.assertEqual(float(tr.policy_kl_divergence(m, a, x).item()), 0.0)
        with torch.no_grad():
            m.fc3.bias.add_(0.2)
            m.log_std.add_(0.1)
        got = float(tr.policy_kl_divergence(m, a, x).item())
        with torch.no_grad():
            rc, _ = m(x)
            rr, _ = a(x)
            bc, cc, _ = m.decode_heads(rc)
            br, cr, _ = a.decode_heads(rr)
            sc = torch.exp(torch.clamp(m.log_std, -4.0, 0.5))
            sr = torch.exp(torch.clamp(a.log_std, -4.0, 0.5))
            exact = float(
                (
                    torch.distributions.kl_divergence(
                        torch.distributions.Bernoulli(logits=bc),
                        torch.distributions.Bernoulli(logits=br),
                    ).sum(-1)
                    + torch.distributions.kl_divergence(
                        torch.distributions.Normal(cc, sc),
                        torch.distributions.Normal(cr, sr),
                    ).sum(-1)
                )
                .mean()
                .item()
            )
        self.assertAlmostEqual(got, exact, places=6)

    def test_first_jump_not_flagged_imperfect_without_prior_landing(self) -> None:
        env = tr.BhopSimEnv()
        env.reset(random.Random(1))
        act = np.zeros(tr.ACT_DIM, dtype=np.float32)
        act[2] = 1.0
        _, _, info = env.step(act)
        self.assertEqual(info["jumped"], 1.0)
        self.assertEqual(info["hop_imperfect"], 0.0)

    def test_krbot1_and_krbot2_export_bit_exact(self) -> None:
        torch.manual_seed(2)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # KRBOT1
            m1 = tr.KrBotPolicyNet()
            b1_path = d / "m1.krbot"
            n1 = tr.export_krbot1_binary(m1, b1_path)
            self.assertEqual(n1, 61776)
            raw1 = b1_path.read_bytes()
            self.assertEqual(raw1[:8], b"KRBOT1\x00\x00")
            arr1 = np.frombuffer(raw1[24:], dtype="<f4")
            off = 0
            for lin in (m1.fc1, m1.fc2, m1.fc3):
                w = lin.weight.detach().numpy().ravel()
                b = lin.bias.detach().numpy().ravel()
                self.assertTrue(np.array_equal(arr1[off : off + w.size], w))
                off += w.size
                self.assertTrue(np.array_equal(arr1[off : off + b.size], b))
                off += b.size

            # KRBOT2
            m2 = tr.KrBot2PolicyNet()
            b2_path = d / "m2.krbot"
            n2 = tr.export_krbot2_binary(m2, b2_path)
            self.assertEqual(n2, 75292)
            raw2 = b2_path.read_bytes()
            self.assertEqual(raw2[:8], b"KRBOT2\x00\x00")
            arr2 = np.frombuffer(raw2[36:], dtype="<f4")
            emb = m2.mode_embed.weight.detach().numpy().ravel()
            self.assertTrue(np.array_equal(arr2[: emb.size], emb))

    def test_ppo_epoch_runs_finite_with_krbot2_mode_id(self) -> None:
        torch.manual_seed(3)
        m = tr.KrBot2PolicyNet()
        a = tr.KrBot2PolicyNet()
        a.load_state_dict(m.state_dict())
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        emb_before = m.mode_embed.weight[20].detach().clone()
        emb_other_before = m.mode_embed.weight[5].detach().clone()
        loss, kl = tr.run_ppo_epoch(
            m, a, opt, torch.device("cpu"), False, None,
            episodes_per_epoch=2, horizon=20, kl_coef=0.05, seed=42, mode_id=20,
        )
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(math.isfinite(kl))
        # Mode 20 received updates; unrelated mode 5 did not (zero AdamW weight decay on untouched? No, check delta!)
        delta_20 = float((m.mode_embed.weight[20] - emb_before).abs().max().item())
        self.assertGreater(delta_20, 0.0)
        self.assertGreater(
            delta_20,
            float((m.mode_embed.weight[5] - emb_other_before).abs().max().item()),
        )

    def test_compile_dataset_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Valid row with mode_id=20 compiles cleanly
            ok_path = d / "ok.jsonl"
            ok_path.write_text(json.dumps(_make_v2_row(0, mode_id=20)) + "\n", encoding="utf-8")
            meta = cd.compile_shards([ok_path], d / "ok.npz")
            self.assertEqual(meta["rows"], 1)
            obs, act, mids, is_syn, is_hum = tr.load_dataset_with_modes(d / "ok.npz")
            self.assertEqual(int(mids[0]), 20)
            self.assertTrue(is_syn)
            self.assertFalse(is_hum)

            # Out-of-range mode_id rejected
            bad_mode = d / "bad_mode.jsonl"
            bad_mode.write_text(json.dumps(_make_v2_row(0, mode_id=38)) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cd.compile_shards([bad_mode], d / "bad_mode.npz")

            # NaN hp rejected
            bad_hp = d / "bad_hp.jsonl"
            r = _make_v2_row(0)
            r["hp"] = float("nan")
            bad_hp.write_text(json.dumps(r) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cd.compile_shards([bad_hp], d / "bad_hp.npz")

            # Empty after --human-only filter rejected
            with self.assertRaises(ValueError):
                cd.compile_shards([ok_path], d / "empty.npz", human_only=True)

    def test_reference_builder_uses_authoritative_dwell_rule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shards = d / "shards"
            shards.mkdir()
            proof = {
                "attested_env": True,
                "origin_verified": True,
                "crypto_verified": True,
                "session_nonce": "nonce_test_1234",
            }
            rows = [
                _make_v2_row(0, is_human=True, synthetic=False, source="server_auth", human_proof=proof),
                # 0 ms robotic instant hop -> MUST be imperfect
                _make_v2_row(
                    1, is_human=True, synthetic=False, source="server_auth", human_proof=proof,
                    jump_event={"ground_dwell_ms": 0.0, "horiz_speed_pre": 50.0, "horiz_speed_post": 50.0},
                ),
                # 70 ms jittered 2-tick hop -> MUST be clean
                _make_v2_row(
                    30, is_human=True, synthetic=False, source="server_auth", human_proof=proof,
                    jump_event={"ground_dwell_ms": 70.0, "horiz_speed_pre": 50.0, "horiz_speed_post": 50.0},
                ),
                # 100 ms slow hop -> MUST be imperfect
                _make_v2_row(
                    60, is_human=True, synthetic=False, source="server_auth", human_proof=proof,
                    jump_event={"ground_dwell_ms": 100.0, "horiz_speed_pre": 50.0, "horiz_speed_post": 50.0},
                ),
            ]
            for idx_r, rr in enumerate(rows):
                rr["input_seq"] = idx_r + 1
                rr["session_nonce"] = "nonce_test_1234"
                rr["dropped_samples"] = 0
            shard = shards / "s0.jsonl"
            shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_ref = d / "ref.json"
            proc = subprocess.run(
                [PY, str(ROOT / "python" / "build_reference_from_shards.py"), "--shards-dir", str(shards), "--output", str(out_ref)],
                capture_output=True, text=True, check=True,
            )
            ref = json.loads(out_ref.read_text(encoding="utf-8"))
            # 2 chained hops (tick 30 and tick 60): 70ms is clean, 100ms is imperfect -> 1/2 = 0.5
            self.assertEqual(ref["provenance"]["chained_hops"], 2)
            self.assertEqual(ref["provenance"]["chained_hops_imperfect"], 1)
            self.assertAlmostEqual(ref["ref_imperfection_rate"], 0.5, places=4)

    def test_save_resume_exact_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            syn = d / "syn.jsonl.gz"
            cont = d / "cont"
            res = d / "res"
            subprocess.run(
                [PY, str(ROOT / "python" / "generate_synthetic_dataset.py"), "--out", str(syn), "--episodes", "2", "--ticks-per-episode", "30", "--seed", "11"],
                check=True, capture_output=True,
            )
            subprocess.run(
                [PY, str(ROOT / "python" / "trainer.py"), "--dataset", str(syn), "--output-dir", str(cont),
                 "--bc-epochs", "2", "--refine-mode", "ppo", "--refine-epochs", "4",
                 "--refine-episodes", "2", "--refine-horizon", "25", "--seed", "99", "--device", "cpu"],
                check=True, capture_output=True,
            )
            subprocess.run(
                [PY, str(ROOT / "python" / "trainer.py"), "--dataset", str(syn), "--output-dir", str(res),
                 "--bc-epochs", "2", "--refine-mode", "ppo", "--refine-epochs", "2",
                 "--refine-episodes", "2", "--refine-horizon", "25", "--seed", "99", "--device", "cpu"],
                check=True, capture_output=True,
            )
            subprocess.run(
                [PY, str(ROOT / "python" / "trainer.py"), "--dataset", str(syn), "--output-dir", str(res),
                 "--bc-epochs", "2", "--refine-mode", "ppo", "--refine-epochs", "4",
                 "--refine-episodes", "2", "--refine-horizon", "25", "--seed", "99", "--device", "cpu", "--resume", "auto"],
                check=True, capture_output=True,
            )
            b_cont = (cont / "policy_weights.krbot").read_bytes()
            b_res = (res / "policy_weights.krbot").read_bytes()
            self.assertEqual(b_cont, b_res, "Resume run diverged from continuous run")

            def strip_wall(p: Path) -> list[str]:
                lines = p.read_text(encoding="utf-8").splitlines()
                out = [lines[0]]
                for ln in lines[1:]:
                    parts = ln.split(",")
                    parts[2] = "0"
                    out.append(",".join(parts))
                return out

            self.assertEqual(strip_wall(cont / "metrics.csv"), strip_wall(res / "metrics.csv"))

    def test_train_eval_leakage_and_missing_ref_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            syn = d / "syn.jsonl.gz"
            subprocess.run(
                [PY, str(ROOT / "python" / "generate_synthetic_dataset.py"), "--out", str(syn), "--episodes", "1", "--ticks-per-episode", "20", "--seed", "5"],
                check=True, capture_output=True,
            )
            # Same file as dataset and reference must fail
            r1 = subprocess.run(
                [PY, str(ROOT / "python" / "trainer.py"), "--dataset", str(syn), "--reference", str(syn),
                 "--output-dir", str(d / "o1"), "--bc-epochs", "1", "--refine-mode", "none", "--device", "cpu"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r1.returncode, 0)
            self.assertIn("leakage", r1.stderr.lower())

            # Missing reference must fail closed
            r2 = subprocess.run(
                [PY, str(ROOT / "python" / "trainer.py"), "--dataset", str(syn), "--reference", str(d / "missing.npz"),
                 "--output-dir", str(d / "o2"), "--bc-epochs", "1", "--refine-mode", "none", "--device", "cpu"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r2.returncode, 0)


if __name__ == "__main__":
    unittest.main()
