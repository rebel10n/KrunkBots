#!/usr/bin/env python3
"""Unit tests for the KrunkNative 5-account Gemini teacher scheduler.

All tests run offline using isolated directories under
/home/dev/.cache/krunkbots/scratch/ and an in-process mock transport for
scheduler mechanics (round-robin, 429 failover, schema-repair retry, crash
recovery, and secret redaction).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import time
import unittest
from pathlib import Path
from typing import Any

import teacher

SCRATCH_ROOT = Path("/home/dev/.cache/krunkbots/scratch/unit_tests")


class MockTeacherTransport:
    """In-process transport used ONLY by unit tests to exercise scheduler logic."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.in_flight = 0
        self.max_concurrent = 0
        self._injected_429 = False
        self._injected_bad_schema = False

    async def aclose(self) -> None:
        return None

    async def generate_structured(
        self,
        *,
        credential: teacher.ResolvedCredential,
        model: str,
        system_instruction: str,
        prompt_input: str,
        response_schema: dict[str, Any],
        timeout_s: float,
    ) -> teacher.TransportResponse:
        self.calls.append((credential.slot, model))
        self.in_flight += 1
        self.max_concurrent = max(self.max_concurrent, self.in_flight)
        try:
            await asyncio.sleep(0.03)
            if credential.slot == "ultra_1" and not self._injected_429:
                self._injected_429 = True
                raise teacher.TransportError(
                    "simulated HTTP 429",
                    status_code=429,
                    retryable=True,
                    quota_exceeded=True,
                    retry_after_s=0.05,
                )

            if "GAME_STATE_AND_INTENT" in prompt_input:
                if not self._injected_bad_schema:
                    self._injected_bad_schema = True
                    # Missing required action_sequence items -> triggers schema repair retry.
                    bad = {"reasoning": {"intent_plan": "ok"}, "action_sequence": []}
                    return teacher.TransportResponse(
                        output_text=json.dumps(bad),
                        interaction_id="test_bad_1",
                        model=model,
                        input_tokens=100,
                        output_tokens=20,
                        thought_tokens=10,
                        total_tokens=130,
                        latency_ms=30.0,
                    )
                demo = {
                    "reasoning": {
                        "intent_plan": "Carry momentum through corner with a wide strafe arc.",
                        "human_imperfection_notes": "Adds 33 ms ground dwell and slight yaw overshoot.",
                        "risk_assessment": "Moderate wall clip risk if strafe starts early.",
                    },
                    "action_sequence": [
                        {"dt_ms": 33, "move_key": "WA", "jump": True, "crouch": False, "yaw_delta_deg": 4.2, "imperfection_tag": "ground_dwell_33ms"},
                        {"dt_ms": 16, "move_key": "WA", "jump": False, "crouch": True, "yaw_delta_deg": 6.8, "imperfection_tag": "smooth_sweep"},
                        {"dt_ms": 16, "move_key": "A", "jump": False, "crouch": True, "yaw_delta_deg": 5.1, "imperfection_tag": "late_key_release"},
                        {"dt_ms": 33, "move_key": "WA", "jump": True, "crouch": False, "yaw_delta_deg": 3.0, "imperfection_tag": "slight_understeer"},
                    ],
                    "expected_exit_speed_ups": 176.5,
                }
                text = json.dumps(demo)
            elif "TRAJECTORY_PAYLOAD" in prompt_input:
                critique = {
                    "realism_score": 0.22,
                    "verdict": "machine_optimal",
                    "artifacts": [
                        {
                            "artifact_type": "zero_dwell_jitter",
                            "tick_range": "0-5",
                            "severity": "high",
                            "evidence": "ground_dwell_ms_std is 0.0 across consecutive landings",
                        }
                    ],
                    "reward_shaping": [
                        {
                            "term_name": "ground_dwell_entropy",
                            "weight": 0.35,
                            "formula_hint": "exp(-abs(dwell_ms - 33.0) / 18.0)",
                            "target_range": "16-66 ms",
                            "rationale": "Breaks frame-perfect single-tick jump cadence.",
                        }
                    ],
                }
                text = json.dumps(critique)
            else:
                judge = {
                    "accepted": "synthetic_demo" in prompt_input,
                    "authenticity_score": 0.81 if "synthetic_demo" in prompt_input else 0.19,
                    "distribution_shifts": [
                        {
                            "metric": "ground_dwell_ms_p50",
                            "reference_band": "24-45 ms",
                            "observed_value": "33 ms" if "synthetic_demo" in prompt_input else "16 ms",
                            "shift_direction": "aligned" if "synthetic_demo" in prompt_input else "too_low",
                            "severity": "low" if "synthetic_demo" in prompt_input else "high",
                            "explanation": "Matches human landing dwell variance." if "synthetic_demo" in prompt_input else "Constant 1-tick ground contact.",
                        }
                    ],
                    "summary": "Plausible human timing." if "synthetic_demo" in prompt_input else "Machine-optimal cadence.",
                }
                text = json.dumps(judge)

            return teacher.TransportResponse(
                output_text=text,
                interaction_id="test_ok",
                model=model,
                input_tokens=200,
                output_tokens=150,
                thought_tokens=40,
                total_tokens=390,
                latency_ms=32.5,
            )
        finally:
            self.in_flight -= 1


class TeacherSchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_ROOT / f"case_{self._testMethodName}_{int(time.time() * 1000)}"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def _make_config(self, cred_path: Path) -> dict[str, Any]:
        cfg = json.loads(teacher.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        cfg["credentials_file"] = str(cred_path)
        cfg["queue_db"] = str(self.work_dir / "queue" / "teacher_queue.sqlite3")
        cfg["output_dir"] = str(self.work_dir / "outputs")
        cfg["scratch_dir"] = str(self.work_dir / "scratch")
        cfg["scheduler"]["base_backoff_s"] = 0.05
        cfg["scheduler"]["max_backoff_s"] = 0.2
        return cfg

    def test_auto_creates_credentials_file_chmod_600_and_refuses_placeholders(self) -> None:
        cred_path = self.work_dir / "nested" / "gemini_keys.json"
        cfg = self._make_config(cred_path)
        active, status_rows, warnings = teacher.resolve_accounts(cfg, auto_create_creds=True)

        self.assertTrue(cred_path.is_file())
        self.assertEqual(stat.S_IMODE(cred_path.stat().st_mode), 0o600)
        self.assertEqual(len(active), 0)
        self.assertEqual(len(status_rows), 5)
        self.assertTrue(any("created template" in w for w in warnings))

        parsed = json.loads(cred_path.read_text(encoding="utf-8"))
        self.assertEqual([a["name"] for a in parsed["accounts"]], list(teacher.FIVE_SLOT_NAMES))
        self.assertTrue(all(a["kind"] == "api_key" for a in parsed["accounts"]))

    def test_refuses_missing_and_malformed_credentials_file(self) -> None:
        missing = self.work_dir / "missing.json"
        with self.assertRaises(teacher.CredentialStoreError):
            teacher.load_credentials_store(missing, auto_create=False)

        malformed = self.work_dir / "bad.json"
        malformed.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(teacher.CredentialStoreError):
            teacher.load_credentials_store(malformed, auto_create=False)

        bad_kind = self.work_dir / "bad_kind.json"
        bad_kind.write_text(
            json.dumps({"accounts": [{"name": "ultra_1", "kind": "oauth_magic", "api_key": "abc"}]}),
            encoding="utf-8",
        )
        with self.assertRaises(teacher.CredentialStoreError):
            teacher.load_credentials_store(bad_kind, auto_create=False)

    def test_secret_redaction_and_five_account_parallel_run(self) -> None:
        cred_path = self.work_dir / "gemini_keys.json"
        secrets = [f"TEST_SECRET_TOKEN_SLOT_{i}_DO_NOT_LEAK" for i in range(1, 6)]
        cred_path.write_text(
            json.dumps(
                {
                    "accounts": [
                        {"name": f"ultra_{i}", "kind": "api_key", "api_key": secrets[i - 1]}
                        for i in range(1, 6)
                    ]
                }
            ),
            encoding="utf-8",
        )
        os.chmod(cred_path, 0o600)

        cfg = self._make_config(cred_path)
        active, status_rows, _ = teacher.resolve_accounts(cfg, auto_create_creds=False)
        self.assertEqual(len(active), 5)

        for acct, sec in zip(active, secrets):
            self.assertNotIn(sec, repr(acct.credential))
            self.assertNotIn(sec, str(acct.credential))

        queue = teacher.JobQueue(Path(cfg["queue_db"]), Path(cfg["output_dir"]))
        try:
            seeded = teacher.seed_starter_jobs(queue, cfg["models"])
            self.assertEqual(seeded, {"synthetic_demo": 5, "trajectory_critique": 1, "authenticity_judge": 1})

            transport = MockTeacherTransport()
            pool = teacher.AccountPool(active, concurrency_per_account=1)
            scheduler = teacher.TeacherScheduler(
                config=cfg,
                queue=queue,
                pool=pool,
                transport=transport,
                chain_judge=True,
            )
            summary = asyncio.run(scheduler.run())
            self.assertEqual(summary["workers"], 5)
            # 5 demos + 1 critique + 1 standalone judge + 5 chained judges = 12 jobs
            self.assertEqual(summary["processed"], 12)
            self.assertGreaterEqual(transport.max_concurrent, 2)

            used_slots = {slot for slot, _ in transport.calls}
            self.assertEqual(used_slots, set(teacher.FIVE_SLOT_NAMES))

            metrics = queue.compute_metrics()
            self.assertEqual(metrics["jobs_by_status"].get("completed"), 12)
            self.assertEqual(metrics["synthetic_demos_judged"], 5)
            self.assertEqual(metrics["synthetic_demos_accepted"], 5)
            self.assertEqual(metrics["synthetic_demo_accept_rate"], 1.0)
            self.assertGreaterEqual(metrics["total_validation_retries"], 1)

            report_path = self.work_dir / "teacher_report.md"
            teacher.write_teacher_report(
                report_path=report_path,
                config=cfg,
                accounts_status=status_rows,
                metrics=metrics,
                run_note="unit test run",
            )
            report_text = report_path.read_text(encoding="utf-8")
            for sec in secrets:
                self.assertNotIn(sec, report_text)
        finally:
            queue.close()

    def test_resumable_queue_crash_recovery(self) -> None:
        cred_path = self.work_dir / "gemini_keys.json"
        cred_path.write_text(
            json.dumps({"accounts": [{"name": "ultra_1", "kind": "api_key", "api_key": "FAKE_TEST_KEY_1"}]}),
            encoding="utf-8",
        )
        os.chmod(cred_path, 0o600)
        cfg = self._make_config(cred_path)
        queue = teacher.JobQueue(Path(cfg["queue_db"]), Path(cfg["output_dir"]))
        try:
            jid, inserted = queue.enqueue(
                job_type="trajectory_critique",
                model="gemini-4-carbon",
                payload={"trajectory_id": "crash_test", "ticks": []},
            )
            self.assertTrue(inserted)
            # Simulate a crashed worker holding an expired lease.
            queue.conn.execute(
                "UPDATE jobs SET status = 'in_progress', lease_expires_at = ? WHERE id = ?",
                (time.time() - 10.0, jid),
            )
            queue.conn.commit()
            reclaimed = queue.reclaim_stale()
            self.assertEqual(reclaimed, 1)
            self.assertEqual(queue.pending_count(), 1)
        finally:
            queue.close()

    def test_v2_trajectory_shard_loader_and_summarizer(self) -> None:
        shard = Path("/home/dev/.cache/krunkbots/telemetry/v2/shards/PROXY_burg_1798094722050_r1_r1.jsonl.gz")
        if not shard.is_file():
            self.skipTest("v2 shard fixture not present")
        records = teacher.load_v2_trajectory_shard(shard, max_rows=200)
        self.assertGreater(len(records), 10)
        summary = teacher.summarize_v2_trajectory(records, source_label=shard.name)
        self.assertEqual(summary["schema_version"], 2)
        self.assertIn("summary_stats", summary)
        self.assertIn("imperfection_rate", summary["summary_stats"])
        self.assertGreater(summary["total_ticks"], 10)


if __name__ == "__main__":
    unittest.main()
