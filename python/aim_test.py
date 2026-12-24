#!/usr/bin/env python3
"""Unit and determinism tests for aim_metrics.py and aim_curriculum_drills.py."""

from __future__ import annotations

import json
import math
import unittest

from aim_curriculum_drills import (
    C11_PRESETS,
    C11NextBotAimAgent,
    KrBotMlpAgent,
    ScriptedProxyAimAgent,
    evaluate_agent,
)
from aim_metrics import (
    AimTickSample,
    compute_aim_metrics,
    deg_to_rad,
    evaluate_anticheat_aim,
)


class AimHarnessTests(unittest.TestCase):
    def test_determinism_byte_identical(self) -> None:
        a1 = evaluate_agent(KrBotMlpAgent.default_tactical(), seed=4242, trials=4)
        a2 = evaluate_agent(KrBotMlpAgent.default_tactical(), seed=4242, trials=4)
        self.assertEqual(json.dumps(a1, sort_keys=True), json.dumps(a2, sort_keys=True))

        c1 = evaluate_agent(C11NextBotAimAgent(C11_PRESETS["c11_normal"]), seed=4242, trials=4)
        c2 = evaluate_agent(C11NextBotAimAgent(C11_PRESETS["c11_normal"]), seed=4242, trials=4)
        self.assertEqual(json.dumps(c1, sort_keys=True), json.dumps(c2, sort_keys=True))

    def test_mid_sample_death_censors_incomplete_acquisition(self) -> None:
        # Target appears at tick 0 far off crosshair, dies at tick 3 without bot settling
        ep = [
            AimTickSample(
                tick=t,
                bot_yaw=0.0,
                bot_pitch=0.0,
                recoil_pitch=0.0,
                fired=False,
                hit=False,
                target_id=1,
                target_perceived=True,
                target_alive=True,
                target_killed_this_tick=(t == 3),
                target_dist_u=100.0,
                true_yaw=deg_to_rad(30.0),
                true_pitch=0.0,
            )
            for t in range(4)
        ]
        rep = compute_aim_metrics([ep], warmup_ticks=0)
        self.assertEqual(rep.target_acquisition_ms.n, 0)
        self.assertGreaterEqual(rep.censored_events, 1)

    def test_anticheat_flags_c11_08_unbounded_pitch_and_passes_fixed(self) -> None:
        unfixed = evaluate_agent(
            C11NextBotAimAgent(C11_PRESETS["c11_normal"], fix_c11_08=False),
            seed=1337,
            trials=6,
        )
        fixed = evaluate_agent(
            C11NextBotAimAgent(C11_PRESETS["c11_normal"], fix_c11_08=True),
            seed=1337,
            trials=6,
        )
        # Unfixed C11 has instant pitch snaps > 600 deg/s; fixed caps pitch speed
        self.assertFalse(unfixed["anticheat_aim"]["checks"]["ac04_pitch_speed_bound"]["pass"])
        self.assertTrue(fixed["anticheat_aim"]["checks"]["ac04_pitch_speed_bound"]["pass"])

    def test_anticheat_flags_aimbot_zero_error_and_fast_reaction(self) -> None:
        rep = compute_aim_metrics(
            [
                [
                    AimTickSample(
                        tick=t,
                        bot_yaw=0.0,
                        bot_pitch=0.0,
                        recoil_pitch=0.0,
                        fired=(t == 1),
                        hit=(t == 1),
                        target_id=1,
                        target_perceived=True,
                        target_alive=True,
                        target_dist_u=100.0,
                        true_yaw=0.0 if t > 0 else deg_to_rad(10.0),
                        true_pitch=0.0,
                        target_speed_u_s=40.0,
                    )
                    for t in range(25)
                ]
            ],
            warmup_ticks=5,
        )
        ac = evaluate_anticheat_aim(rep, occluded_max_delta=0.0)
        self.assertFalse(ac["all_pass"])
        self.assertFalse(ac["checks"]["ac05_tracking_error_floor"]["pass"])

    def test_scripted_proxy_passes_anticheat(self) -> None:
        res = evaluate_agent(ScriptedProxyAimAgent("expert"), seed=1337, trials=6)
        self.assertTrue(res["anticheat_aim"]["all_pass"], res["anticheat_aim"])
        self.assertGreater(res["overall"]["aim_accuracy"], 0.45)


if __name__ == "__main__":
    unittest.main()
