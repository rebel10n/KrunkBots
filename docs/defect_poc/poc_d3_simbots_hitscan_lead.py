#!/usr/bin/env python3
"""PoC D3: simbots.rs leads hitscan targets by 0.02-0.22 s and uses dy/horiz pitch.

External repo (/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs) is read-only
for this seat. This PoC stays FAIL to prove the live engine defect.
"""
from pathlib import Path
import sys

simbots = Path("/home/dev/src/KrunkRust/engine/kr-server/src/simbots.rs").read_text()
has_hitscan_lead = "let lead_s = (dist / 160.0).clamp(0.02, 0.22);" in simbots
has_linear_pitch = "let pitch = (dy / horiz).clamp(-0.78, 0.78);" in simbots
has_double_hitscan = "let _ = resolve_hitscan_at(player.id, origin, dir, weapon, world, players, None);" in simbots

# Quantitative offset at 35 u against a 100 u/s bhopping target:
offset_u = 100.0 * 0.22
if has_hitscan_lead or has_linear_pitch or has_double_hitscan:
    print(
        f"FAIL (external engine defect confirmed): hitscan_lead={has_hitscan_lead} "
        f"(aims {offset_u:.1f} u ahead of 100 u/s target at 35 u), "
        f"linear_pitch={has_linear_pitch}, double_hitscan={has_double_hitscan}."
    )
    sys.exit(1)
print("PASS: simbots.rs aim math clean.")
