#!/usr/bin/env python3
"""Proof-of-concept gate verifying real SpatialWorld geometry in the Python harness.

Fails if:
1. Any official map is missing or has 0 colliders, < 2 spawns, or 0 blocked LOS pairs.
2. Python ray-OBB/AABB `has_line_of_sight` disagrees with Rust's exported `spawn_los_matrix`.
3. Rust's exported `nav_samples` contain no valid paths between spawns.
4. Bots spawned in `RealMapAimDrillEnv` or `RealMapCombatAimEnv` see degenerate
   `rays_8 == [1.0] * 8` across all spawns (which would prove walls are absent).
5. Bots spawned in the real-world env cannot see any target or fail to load objectives.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "python"))

from map_geometry_loader import (
    DEFAULT_GEOM_DIR,
    OFFICIAL_MAP_SLUGS,
    OFFICIAL_MODES,
    RealMapWorld,
)
from real_world_envs import RealMapAimDrillEnv, RealMapCombatAimEnv


def main() -> int:
    failures = []
    geom_dir = DEFAULT_GEOM_DIR
    index_path = geom_dir / "index.json"
    if not index_path.is_file():
        print(f"FAIL: missing index file {index_path}")
        return 1

    with index_path.open("r", encoding="utf-8") as fh:
        idx = json.load(fh)
    print(f"source={idx.get('source')} maps={len(idx.get('maps', []))}")

    worlds = []
    for slug in OFFICIAL_MAP_SLUGS:
        try:
            w = RealMapWorld.load(slug, geom_dir)
        except Exception as exc:
            failures.append(f"{slug}: load failed: {exc}")
            continue
        worlds.append(w)

        s = w.stats
        if len(w.colliders) == 0:
            failures.append(f"{slug}: 0 colliders")
        if len(w.spawns) < 2:
            failures.append(f"{slug}: < 2 spawns ({len(w.spawns)})")
        if not w.blocked_spawn_pairs:
            failures.append(f"{slug}: 0 blocked spawn LOS pairs (looks like empty box)")
        if not w.open_spawn_pairs:
            failures.append(f"{slug}: 0 open spawn LOS pairs (bot cannot see anything)")
        if s.get("nav_sample_nonempty", 0) == 0:
            failures.append(f"{slug}: 0 non-empty Rust nav paths")

        # Verify Python LOS matches Rust's exported spawn_los_matrix exactly.
        mismatches = 0
        total_pairs = 0
        n = len(w.spawns)
        for i in range(n):
            ei = (w.spawns[i].pos[0], w.spawns[i].pos[1] + w.player_eye_height, w.spawns[i].pos[2])
            for j in range(i + 1, n):
                ej = (w.spawns[j].pos[0], w.spawns[j].pos[1] + w.player_eye_height, w.spawns[j].pos[2])
                py_los = w.has_line_of_sight(ei, ej)
                rs_los = bool(w.spawn_los_matrix[i][j])
                total_pairs += 1
                if py_los != rs_los:
                    mismatches += 1
        if mismatches > 0:
            failures.append(f"{slug}: LOS parity mismatch {mismatches}/{total_pairs} vs Rust SpatialWorld")

        # Verify rays_8 actually hit real geometry across spawns.
        occluded_ray_hits = 0
        for sp in w.spawns:
            eye = (sp.pos[0], sp.pos[1] + w.player_eye_height, sp.pos[2])
            rays = w.cast_rays_8(eye, sp.yaw, max_dist=150.0)
            if any(r < 0.999 for r in rays):
                occluded_ray_hits += 1
        if occluded_ray_hits == 0:
            failures.append(f"{slug}: all spawns saw rays_8 == [1.0]*8 (no geometry hit)")

        print(
            f"  map={slug:12s} colliders={len(w.colliders):4d} spawns={len(w.spawns):2d} "
            f"obj={len(w.objectives):2d} los_open={len(w.open_spawn_pairs):3d}/{total_pairs:3d} "
            f"los_mismatches={mismatches} nav_ok={s.get('nav_sample_nonempty')}/{s.get('nav_sample_count')} "
            f"ray_hit_spawns={occluded_ray_hits}/{len(w.spawns)}"
        )

    # Confirm negative test: empty world must be rejected.
    try:
        RealMapWorld({
            "schema_version": 1,
            "source": "fake",
            "slug": "empty",
            "map_index": 999,
            "map_name": "empty",
            "death_y": -100.0,
            "colliders": [],
            "spawns": [],
        })
        failures.append("empty-world guard did NOT raise ValueError")
    except ValueError:
        pass

    # Verify RealMapAimDrillEnv and RealMapCombatAimEnv produce real non-trivial rays_8
    # and observe both visible and occluded enemy states.
    if worlds:
        rng = random.Random(20261224)
        drill_env = RealMapAimDrillEnv(worlds)
        drill_occluded_rays = 0
        drill_saw_los = 0
        for _ in range(40):
            obs = drill_env.reset(rng)
            if obs.shape != (48,):
                failures.append(f"RealMapAimDrillEnv bad obs shape {obs.shape}")
                break
            if any(r < 0.999 for r in drill_env.last_rays_8):
                drill_occluded_rays += 1
            if drill_env.has_real_los:
                drill_saw_los += 1
        if drill_occluded_rays == 0:
            failures.append("RealMapAimDrillEnv never hit any wall with rays_8")
        if drill_saw_los == 0:
            failures.append("RealMapAimDrillEnv never achieved real LOS to target")

        combat_env = RealMapCombatAimEnv(worlds)
        combat_occluded_rays = 0
        combat_saw_los = 0
        for _ in range(40):
            obs = combat_env.reset(rng)
            if obs.shape != (48,):
                failures.append(f"RealMapCombatAimEnv bad obs shape {obs.shape}")
                break
            if any(r < 0.999 for r in combat_env.last_rays_8):
                combat_occluded_rays += 1
            if combat_env.target_has_los:
                combat_saw_los += 1
        if combat_occluded_rays == 0:
            failures.append("RealMapCombatAimEnv never hit any wall with rays_8")
        if combat_saw_los == 0:
            failures.append("RealMapCombatAimEnv never achieved real LOS to target")

        print(
            f"  env_check: drill_ray_hits={drill_occluded_rays}/40 drill_los={drill_saw_los}/40 "
            f"combat_ray_hits={combat_occluded_rays}/40 combat_los={combat_saw_los}/40 "
            f"modes={len(OFFICIAL_MODES)}"
        )

    if failures:
        print("FAIL:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("PASS: poc_harness_real_geometry all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
