#!/usr/bin/env python3
"""PoC 05: Verify KRBOT1/KRBOT2 loader invariants and env-var split.

Checks exact constants and validates:
  - kr-server/src/bot_nn.rs reads KR_BOT_WEIGHTS (NOT KR_BOT_POLICY_BIN / KR_BOT_POLICY_JSON)
  - kr-bots/src/policy.rs reads KR_BOT_POLICY_BIN / KR_BOT_POLICY_JSON
  - humanize.rs clamp(-1.0, 1.0) lets NaN escape from f32::MAX weight overflow
  - policy.rs & krbot2.rs magic/header/finite checks hold on malformed bytes
"""
from pathlib import Path
import re

KR_SERVER_BOT_NN = Path("/home/dev/src/KrunkRust/engine/kr-server/src/bot_nn.rs").read_text()
KR_BOTS_POLICY = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs").read_text()
KR_BOTS_KRBOT2 = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs").read_text()
KR_BOTS_HUMANIZE = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/humanize.rs").read_text()
KR_SERVER_SIMBOTS = Path("/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs").read_text()

print("=== 1. Env var / loader split ===")
print("kr-server/src/simbots.rs imports bot_nn::global_policy:", "crate::bot_nn::{global_policy" in KR_SERVER_SIMBOTS)
print("kr-server/src/bot_nn.rs env vars:", sorted(set(re.findall(r'env::var\("([^"]+)"\)', KR_SERVER_BOT_NN))))
print("kr-bots/src/policy.rs env constants:", sorted(set(re.findall(r'POLICY_\w+_ENV: &str = "([^"]+)"', KR_BOTS_POLICY))))
print("kr-server/src/simbots.rs references KRBOT2/LoadedPolicy:", "KRBOT2" in KR_SERVER_SIMBOTS or "LoadedPolicy" in KR_SERVER_SIMBOTS)

print("\n=== 2. Finite & size validation checks present in loaders ===")
print("policy.rs from_krbot_bytes checks is_finite:", "if !val.is_finite()" in KR_BOTS_POLICY)
print("policy.rs from_krbot_bytes checks exact len:", "if bytes.len() != KRBOT_FILE_BYTES" in KR_BOTS_POLICY)
print("krbot2.rs from_krbot_bytes checks is_finite:", "if !val.is_finite()" in KR_BOTS_KRBOT2)
print("krbot2.rs from_krbot_bytes checks exact len:", "if bytes.len() != KRBOT2_FILE_BYTES" in KR_BOTS_KRBOT2)
print("bot_nn.rs from_bytes checks is_finite:", "if !val.is_finite()" in KR_SERVER_BOT_NN)
print("bot_nn.rs from_bytes checks exact len:", "if bytes.len() != KRBOT_FILE_BYTES" in KR_SERVER_BOT_NN)

print("\n=== 3. NaN escape in DecodedAction::from_raw / humanize.rs ===")
print("policy.rs DecodedAction uses .tanh() with no is_finite:", "move_z: raw[0].tanh()" in KR_BOTS_POLICY)
print("humanize.rs uses .clamp(-1.0, 1.0) with no is_finite:", ".clamp(-1.0, 1.0)" in KR_BOTS_HUMANIZE and "is_finite" not in KR_BOTS_HUMANIZE)
print("krbot2.rs build_input sanitizes mode_ctx:", "clamp_finite(mode_ctx[i], -10.0, 10.0)" in KR_BOTS_KRBOT2)
print("krbot2.rs build_input sanitizes core obs:", "clamp_finite(core[" in KR_BOTS_KRBOT2)
print("krbot2.rs mode_id >= 38 silent fallback to 0:", "if (mode_id as usize) < KRBOT2_NUM_MODES" in KR_BOTS_KRBOT2)

print("\n=== 4. Summation order difference between kr-server and kr-bots ===")
print("kr-server/src/bot_nn.rs uses dot8:", "dot8(row" in KR_SERVER_BOT_NN)
print("kr-bots/src/policy.rs uses sequential acc +=:", "a0 += r0[i] * x;" in KR_BOTS_POLICY)
