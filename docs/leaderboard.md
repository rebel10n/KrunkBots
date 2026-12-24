# KrunkNative Bot Head-to-Head Leaderboard

- Timestamp (UTC): `2026-12-24T06:37:07Z`
- KrunkRust commit: `ea2fae4`
- krunkbots commit: `7e4c334`
- Tick budget: `1800` ticks per episode (`60.0 s` at `30 Hz`)
- Train maps: `burg, sandstorm, littletown`
- Held-out maps: `subzero, undergrowth, freight`
- Seeds: `101, 202, 303, 404`
- Reference distribution: `provisional_v0` (provisional: `true`)
- Trained policy status: Waiting on trained .krbot weights from Colab Training Seat (python/) and kr-bots runtime crate; simbots_pro_nn currently runs embedded BotPolicyNet default_tactical weights. Pass --weights <path.krbot> to evaluate trained checkpoints.

## Provisional Reference Warning

PROVISIONAL synthetic reference only. Replace with real human server telemetry (reference_human_v1.json) before making human-authenticity claims.

Columns marked `[PROV]` (`HumanLikeness`, `JumpW1`, `StrafeW1`, `SpeedL1`, `ImpDev`) depend on the provisional synthetic reference and **cannot be used to claim real human authenticity** until real human telemetry (`data/reference_human_v1.json`) from master's server replaces `provisional_v0`. All other columns (`WinRate`, `JumpErr`, `Dist/Jump`, `TopSpd`, `Apex`, `LandAcc`, `ImpRate`, `Surv`, `K/D`) are real authoritative physics and combat measurements.

## Overall Leaderboard (Sorted by Win Rate, then Human-Likeness)

| Agent | Version / Weights | W-D-L | WinRate | JumpErr (ms) | JumpW1 [PROV] (ms) | StrafeW1 [PROV] (deg) | StrafeAlign | SpeedRet | Dist/Jump (u) | TopSpd (u/s) | Apex (u) | LandAcc | ImpRate | HumanLikeness [PROV] | Surv | K/D |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greedy_walk_baseline` | `kb:7e4c334/greedy_v1` | 37-26-9 | 69.4% | 109.9 | 246.2 | 6.3 | 0.0% | 0.91x | 8.3 | 61.6 | 11.0 | 56.8% | 13.2% | 0.290 | 93.7% | 1.69 (157/93) |
| `native_autobhop` | `kr:ea2fae4/bhop.rs` | 36-28-8 | 69.4% | 33.4 | 421.6 | 12.9 | 79.9% | 1.17x | 19.0 | 192.7 | 7.7 | 93.2% | 0.1% | 0.176 | 94.0% | 1.61 (142/88) |
| `simbots_pro_nn` | `kr:ea2fae4/embedded_default_tactical` | 6-32-34 | 30.6% | 174.3 | 203.1 | 24.2 | 100.0% | 1.20x | 20.7 | 82.5 | 9.3 | 95.5% | 36.5% | 0.239 | 93.2% | 0.35 (35/99) |
| `simbots_casual_nn` | `kr:ea2fae4/embedded_default_tactical` | 6-32-34 | 30.6% | 366.5 | 129.5 | 23.3 | 100.0% | 0.99x | 28.9 | 95.2 | 11.4 | 71.3% | 99.8% | 0.138 | 92.8% | 0.25 (26/105) |

## Anti-Overfit Check (Train Maps vs Held-Out Maps)

| Agent | WinRate Train | WinRate Held-Out | Delta (pp) | LandAcc Train | LandAcc Held-Out | Delta (pp) | TopSpd Train | TopSpd Held-Out | Delta (%) | HumanLike Train [PROV] | HumanLike Held-Out [PROV] | Delta | Overfit Flag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `greedy_walk_baseline` | 68.1% | 70.8% | +2.8 | 62.3% | 50.0% | -12.3 | 61.6 | 59.1 | -4.0% | 0.321 | 0.190 | -0.131 | OVERFIT_ALERT |
| `native_autobhop` | 61.1% | 77.8% | +16.7 | 91.9% | 93.8% | +1.9 | 192.7 | 160.4 | -16.8% | 0.139 | 0.242 | +0.104 | PASS |
| `simbots_pro_nn` | 36.1% | 25.0% | -11.1 | 94.0% | 96.7% | +2.7 | 80.2 | 82.5 | +2.9% | 0.224 | 0.250 | +0.026 | OVERFIT_ALERT |
| `simbots_casual_nn` | 34.7% | 26.4% | -8.3 | 69.9% | 72.8% | +3.0 | 95.2 | 77.4 | -18.7% | 0.134 | 0.142 | +0.008 | PASS |

## Head-to-Head Pairwise Matrix

| Matchup (A vs B) | A Wins | B Wins | Draws | Total Kills (A vs B) |
| --- | ---: | ---: | ---: | ---: |
| `simbots_pro_nn` vs `simbots_casual_nn` | 3 | 4 | 17 | 7 vs 7 |
| `simbots_pro_nn` vs `native_autobhop` | 1 | 15 | 8 | 8 vs 42 |
| `simbots_pro_nn` vs `greedy_walk_baseline` | 2 | 15 | 7 | 20 vs 49 |
| `simbots_casual_nn` vs `native_autobhop` | 0 | 16 | 8 | 1 vs 46 |
| `simbots_casual_nn` vs `greedy_walk_baseline` | 2 | 15 | 7 | 18 vs 52 |
| `native_autobhop` vs `greedy_walk_baseline` | 5 | 7 | 12 | 54 vs 56 |

## Agent Implementations

- `greedy_walk_baseline`: Greedy nav/LOS baseline (single-jump obstacle only, zero bhop/slidehop)
- `native_autobhop`: kr-console::bhop::BhopController (HoldToHop) + navgraph + air-strafe + hitscan
- `simbots_pro_nn`: kr-server::simbots Pro tier + BotPolicyNet (48->128->64->14 MLP)
- `simbots_casual_nn`: kr-server::simbots Casual tier (0.06-0.20s dwell, 35% missed slide) + BotPolicyNet
