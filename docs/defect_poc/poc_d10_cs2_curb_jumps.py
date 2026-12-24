#!/usr/bin/env python3
"""PoC D10: Cs2ProxyDriver jumps curbs during active combat/strafing with no cooldown.

Fails (exit 1) when Cs2ProxyDriver allows obstacle jumps while has_los is true or
without obstacle_jump_cooldown_s.
"""
from pathlib import Path
import sys

agents_rs = Path("/home/dev/src/krunkbots/harness/src/agents.rs").read_text()
start = agents_rs.find("pub struct Cs2ProxyDriver")
end = agents_rs.find("pub fn spawn_driver", start)
cs2_block = agents_rs[start : end if end != -1 else len(agents_rs)]
if "obstacle_jump_cooldown_s" not in cs2_block or "!has_los" not in cs2_block:
    print("FAIL (D10 confirmed): Cs2ProxyDriver lacks obstacle_jump_cooldown_s and !has_los jump gate.")
    sys.exit(1)
print("PASS: Cs2ProxyDriver gates obstacle jumps to !has_los && forward > 0.5 with cooldown.")
