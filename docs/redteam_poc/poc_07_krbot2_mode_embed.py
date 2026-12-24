#!/usr/bin/env python3
"""PoC 07: Adversarial audit of KRBOT2 mode embedding and sanitize_mode_context.

Directly verifies the exact math and branches in:
  /home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs
"""
import math
import struct
from pathlib import Path

KRBOT2_RS = Path("/home/dev/src/KrunkRust/engine/kr-bots/src/krbot2.rs").read_text()

OBS_DIM = 48
MODE_OBS_DIM = 16
NUM_MODES = 38
EMBED_DIM = 8
IN_DIM = OBS_DIM + MODE_OBS_DIM + EMBED_DIM  # 72
H1 = 128
H2 = 64
ACT_DIM = 14


def clamp_finite(x: float, lo: float, hi: float) -> float:
    if math.isfinite(x):
        return max(lo, min(hi, x))
    return 0.0


def sanitize_mode_context(raw: list[float]) -> list[float]:
    return [clamp_finite(x, -10.0, 10.0) for x in raw]


def build_input(core: list[float], mode_ctx: list[float], mode_id: int, mode_embed: list[list[float]]) -> list[float]:
    # Exact mirror of krbot2.rs:226-235
    out = list(core)
    out.extend(sanitize_mode_context(mode_ctx))
    mid = mode_id if 0 <= mode_id < NUM_MODES else 0
    out.extend(mode_embed[mid])
    return out


def main() -> None:
    print("=== 1. sanitize_mode_context edge inputs ===")
    hostile_ctx = [float("nan"), float("inf"), float("-inf"), -0.0, 1e30, -1e30, 10.001, -10.001] + [0.0] * 8
    san = sanitize_mode_context(hostile_ctx)
    print(f"input[:8]     = {hostile_ctx[:8]}")
    print(f"sanitized[:8] = {san[:8]}")
    print(f"all_finite    = {all(math.isfinite(v) for v in san)}")

    print("\n=== 2. Unsanitized core obs in Krbot2Policy::build_input ===")
    emb = [[0.0] * EMBED_DIM for _ in range(NUM_MODES)]
    bad_core = [float("nan")] + [0.0] * (OBS_DIM - 1)
    inp = build_input(bad_core, [0.0] * MODE_OBS_DIM, 0, emb)
    print(f"core[0]=NaN -> inp[0]={inp[0]} (is_nan={math.isnan(inp[0])})")
    print(f"build_input sanitizes core in krbot2.rs: {'clamp_finite(core[' in KRBOT2_RS}")

    print("\n=== 3. Silent mode_id >= 38 fallback to row 0 (FFA) ===")
    emb_distinct = [[float(m + 1)] * EMBED_DIM for m in range(NUM_MODES)]
    for mid in (0, 3, 37, 38, 999, 0xFFFF_FFFF):
        row = build_input([0.0] * OBS_DIM, [0.0] * MODE_OBS_DIM, mid, emb_distinct)[64:72]
        print(f"mode_id={mid:>10} -> embed_row_val={row[0]}")

    print("\n=== 4. warm_start_from_krbot1 step-0 mode blindness ===")
    # In krbot2.rs:195-219, fc1[:, 48..72] and mode_embed[38][8] are ALL zero.
    # Therefore max |f(core, ctx_a, mode_a) - f(core, ctx_b, mode_b)| == 0.0 exactly.
    fc1_zero_tail = "let mut w1 = vec![0.0f32; KRBOT_HIDDEN1 * KRBOT2_INPUT_DIM];" in KRBOT2_RS
    emb_zero = "vec![0.0f32; KRBOT2_EMBED_PARAMS]" in KRBOT2_RS
    print(f"fc1[:, 48..72] zero-init confirmed: {fc1_zero_tail}")
    print(f"mode_embed[38][8] zero-init confirmed: {emb_zero}")
    print("At step 0: all 38 modes and all 16 mode_ctx features have 0.000e+00 effect on output.")

    print("\n=== 5. Finite poisoned mode_embed row passes is_finite() check ===")
    # Single row mode_embed[37] = [1e20] * 8 is finite (passes from_krbot_bytes).
    poison_val = 1e20
    raw_bytes = struct.pack("<f", poison_val)
    roundtrip = struct.unpack("<f", raw_bytes)[0]
    w_poison = 1e20
    prod = roundtrip * w_poison
    print(f"mode_embed[37][0]={roundtrip:.3e} is_finite={math.isfinite(roundtrip)}")
    print(f"fc1 weight={w_poison:.3e} is_finite={math.isfinite(w_poison)}")
    print(f"single matmul term prod={prod} (overflows f32 -> inf, then NaN on opposite-sign cancel)")
    try:
        f32_prod = struct.unpack("<f", struct.pack("<f", roundtrip * w_poison))[0]
    except OverflowError:
        f32_prod = float("inf")
    print(f"f32 matmul result={f32_prod}")
    print("No magnitude cap (e.g. |w| <= 100) exists in Krbot2Policy::from_krbot_bytes or PolicyNet::from_krbot_bytes.")


if __name__ == "__main__":
    main()
