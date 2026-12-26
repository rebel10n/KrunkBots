#!/usr/bin/env python3
"""Enrich server trajectory shards with the geometry-aware KRBOT1 features.

WHY THIS EXISTS
---------------
The master-owned krunker server records a full, HMAC signed trajectory for every
player tick, but the record does NOT carry the 48 dimensional KRBOT1 observation
vector. The observation vector needs the enemy context and the map geometry
rays that only the client knows at serve time:

    obs[17..28]  enemy context (has_enemy, relative pos/vel, distance, LOS,
                  yaw/pitch error, enemy hp ratio)
    obs[29..36]  rays_8, the eight horizontal map probes around the yaw axis
    obs[37..38]  weapon class and weapon range

This tool recomputes those features from the authoritative map geometry
(exported by harness/src/bin/export_map_geometry.rs from the real
kr-server::sim::SpatialWorld) and from causal peer positions, then writes the
enriched shard back out in the same v2 schema so python/compile_dataset.py and
python/trainer.py consume it unchanged.

Usage:
    python/enrich_shard_features.py --input shard.jsonl --output enriched.jsonl
    python/enrich_shard_features.py --input 'shards/*.jsonl' --output out.jsonl --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT / "python"))

from map_geometry_loader import DEFAULT_GEOM_DIR, RealMapWorld, WorldCollider  # noqa: E402

from compile_dataset import _parse_hmac_key_bytes  # noqa: E402

# Mirrors engine/kr-bots/src/features.rs and c/kn_policy.c.
POS_SCALE = 100.0
VEL_SCALE = 100.0
SPEED_SCALE = 120.0
ENEMY_REL_POS_SCALE = 100.0
ENEMY_REL_VEL_SCALE = 50.0
ENEMY_DIST_SCALE = 100.0
ENEMY_YAW_ERR_SCALE = math.pi
ENEMY_PITCH_ERR_SCALE = math.pi / 2.0
WEAPON_CLASS_SCALE = 15.0
WEAPON_RANGE_SCALE = 200.0
RAY_MAX_DIST = 25.0
EYE_HEIGHT = 9.5
# `PlayerSim::adjusted_height` for the standard player height (11.0).
TARGET_EYE_HEIGHT = 11.0
# Casual profile aim height fraction (no headshot bias), from
# `lead_aim_angles` in kr-server/src/simbots.rs.
TARGET_HEIGHT_FRAC = 0.65
# `probe_horizontal_rays` ignores hits closer than this, so a probe whose
# origin sits inside a collider still reports the clear distance.
RAY_MIN_HIT = 0.05
# Causal peer staleness window when falling back from rec["peers"].
PEER_MAX_AGE_MS = 500
# Bump when enrichment semantics change to invalidate --cache-dir entries.
ENRICH_CACHE_VERSION = "v3-vec-causal"

_ZERO_SIG = "0" * 64
_ROW_SIG_RE = re.compile(r'"row_sig":"([0-9a-f]{64})"')
_RAY_ANGLES = -np.arange(8, dtype=np.float64) * (math.pi / 4.0)

# Official map index -> geometry slug. Keep synced with exported *.json maps.
MAP_INDEX_TO_SLUG: Dict[int, str] = {
    0: "burg",
    1: "littletown",
    2: "sandstorm",
    3: "subzero",
    4: "undergrowth",
    5: "shipment",
    6: "freight",
}

# Extended Krunker official map indices resolved dynamically if JSON exists.
EXTRA_MAP_INDEX_TO_SLUG: Dict[int, str] = {
    7: "lostworld",
    8: "citadel",
    9: "oasis",
    10: "kanji",
    11: "industry",
    12: "lumber",
    13: "evacuation",
    14: "site",
    15: "lagoon",
}


class _CompiledWorld:
    """Precomputed NumPy arrays for vectorized ray casting and LOS checks."""

    __slots__ = (
        "world",
        "min_x",
        "min_y",
        "min_z",
        "max_x",
        "max_y",
        "max_z",
        "n_aa",
        "rot_cols",
    )

    def __init__(self, world: RealMapWorld) -> None:
        self.world = world
        aa_min_x: List[float] = []
        aa_min_y: List[float] = []
        aa_min_z: List[float] = []
        aa_max_x: List[float] = []
        aa_max_y: List[float] = []
        aa_max_z: List[float] = []
        rot_cols: List[WorldCollider] = []
        for col in world.colliders:
            if not col.has_rot or col.rot_mat is None:
                eff_hy = col.half_y if col.col_half_y == 0.0 else col.col_half_y
                aa_min_x.append(col.x - col.half_x)
                aa_min_y.append(col.y - eff_hy)
                aa_min_z.append(col.z - col.half_z)
                aa_max_x.append(col.x + col.half_x)
                aa_max_y.append(col.y + eff_hy)
                aa_max_z.append(col.z + col.half_z)
            else:
                rot_cols.append(col)
        self.min_x = np.asarray(aa_min_x, dtype=np.float64)
        self.min_y = np.asarray(aa_min_y, dtype=np.float64)
        self.min_z = np.asarray(aa_min_z, dtype=np.float64)
        self.max_x = np.asarray(aa_max_x, dtype=np.float64)
        self.max_y = np.asarray(aa_max_y, dtype=np.float64)
        self.max_z = np.asarray(aa_max_z, dtype=np.float64)
        self.n_aa = len(aa_min_x)
        self.rot_cols: Tuple[WorldCollider, ...] = tuple(rot_cols)

    def cast_rays_8_batch(
        self,
        eyes: np.ndarray,
        yaws: np.ndarray,
        max_dist: float = RAY_MAX_DIST,
        chunk_rows: int = 128,
    ) -> np.ndarray:
        """Vectorized horizontal 8-ray cast matching cast_ray_rust semantics.

        eyes: (N, 3) float64
        yaws: (N,) float64
        returns: (N, 8) float64 normalized distances in [0.0, 1.0]
        """
        n = eyes.shape[0]
        out = np.full((n, 8), max_dist, dtype=np.float64)
        if n == 0:
            return out

        min_x, max_x = self.min_x, self.max_x
        min_y, max_y = self.min_y, self.max_y
        min_z, max_z = self.min_z, self.max_z
        n_aa = self.n_aa
        rot_cols = self.rot_cols
        inv_max = 1.0 / max_dist

        for start in range(0, n, chunk_rows):
            end = min(start + chunk_rows, n)
            m = end - start
            e_chunk = eyes[start:end]  # (m, 3)
            y_chunk = yaws[start:end]  # (m,)

            angs = y_chunk[:, None] + _RAY_ANGLES[None, :]  # (m, 8)
            dx = -np.sin(angs).reshape(-1)  # (R,)
            dz = -np.cos(angs).reshape(-1)  # (R,)
            r_cnt = m * 8

            ox = np.repeat(e_chunk[:, 0], 8)
            oy = np.repeat(e_chunk[:, 1], 8)
            oz = np.repeat(e_chunk[:, 2], 8)

            best = np.full(r_cnt, max_dist, dtype=np.float64)

            if n_aa > 0:
                # Horizontal ray (dy == 0): pre-filter colliders in Y slab per row.
                oy_row = e_chunk[:, 1:2]  # (m, 1)
                y_ok_row = (oy_row >= min_y[None, :]) & (oy_row <= max_y[None, :])  # (m, C)
                active_cols = np.flatnonzero(np.any(y_ok_row, axis=0))
                if active_cols.size > 0:
                    c_min_x = min_x[active_cols][None, :]
                    c_max_x = max_x[active_cols][None, :]
                    c_min_z = min_z[active_cols][None, :]
                    c_max_z = max_z[active_cols][None, :]
                    y_ok = np.repeat(y_ok_row[:, active_cols], 8, axis=0)  # (R, Ca)

                    ox_2 = ox[:, None]
                    oz_2 = oz[:, None]
                    dx_2 = dx[:, None]
                    dz_2 = dz[:, None]

                    tmin = np.zeros((r_cnt, active_cols.size), dtype=np.float64)
                    tmax = np.full((r_cnt, active_cols.size), max_dist, dtype=np.float64)
                    hit = y_ok

                    # X slab
                    dx_small = np.abs(dx_2) < 1e-9
                    hit &= (~dx_small) | ((ox_2 >= c_min_x) & (ox_2 <= c_max_x))
                    safe_dx = np.where(dx_small, 1.0, dx_2)
                    inv_dx = 1.0 / safe_dx
                    tx1 = (c_min_x - ox_2) * inv_dx
                    tx2 = (c_max_x - ox_2) * inv_dx
                    tx_lo = np.minimum(tx1, tx2)
                    tx_hi = np.maximum(tx1, tx2)
                    tmin = np.where(dx_small, tmin, np.maximum(tmin, tx_lo))
                    tmax = np.where(dx_small, tmax, np.minimum(tmax, tx_hi))
                    hit &= tmin <= tmax

                    # Z slab
                    dz_small = np.abs(dz_2) < 1e-9
                    hit &= (~dz_small) | ((oz_2 >= c_min_z) & (oz_2 <= c_max_z))
                    safe_dz = np.where(dz_small, 1.0, dz_2)
                    inv_dz = 1.0 / safe_dz
                    tz1 = (c_min_z - oz_2) * inv_dz
                    tz2 = (c_max_z - oz_2) * inv_dz
                    tz_lo = np.minimum(tz1, tz2)
                    tz_hi = np.maximum(tz1, tz2)
                    tmin = np.where(dz_small, tmin, np.maximum(tmin, tz_lo))
                    tmax = np.where(dz_small, tmax, np.minimum(tmax, tz_hi))
                    hit &= (tmin <= tmax) & (tmin >= RAY_MIN_HIT)

                    cand = np.where(hit, tmin, max_dist)
                    best = np.min(cand, axis=1)

            if rot_cols:
                for col in rot_cols:
                    rm = col.rot_mat
                    eff_hy = col.half_y if col.col_half_y == 0.0 else col.col_half_y
                    rx = ox - col.x
                    ry = oy - col.y
                    rz = oz - col.z
                    lo0 = rx * rm[0][0] + ry * rm[1][0] + rz * rm[2][0]
                    lo1 = rx * rm[0][1] + ry * rm[1][1] + rz * rm[2][1]
                    lo2 = rx * rm[0][2] + ry * rm[1][2] + rz * rm[2][2]
                    ld0 = dx * rm[0][0] + dz * rm[2][0]
                    ld1 = dx * rm[0][1] + dz * rm[2][1]
                    ld2 = dx * rm[0][2] + dz * rm[2][2]

                    rtmin = np.zeros(r_cnt, dtype=np.float64)
                    rtmax = best.copy()
                    rhit = np.ones(r_cnt, dtype=np.bool_)
                    for lo, ld, hsz in ((lo0, ld0, col.half_x), (lo1, ld1, eff_hy), (lo2, ld2, col.half_z)):
                        small = np.abs(ld) < 1e-9
                        rhit &= (~small) | ((lo >= -hsz) & (lo <= hsz))
                        safe_ld = np.where(small, 1.0, ld)
                        inv_ld = 1.0 / safe_ld
                        t1 = (-hsz - lo) * inv_ld
                        t2 = (hsz - lo) * inv_ld
                        t_lo = np.minimum(t1, t2)
                        t_hi = np.maximum(t1, t2)
                        rtmin = np.where(small, rtmin, np.maximum(rtmin, t_lo))
                        rtmax = np.where(small, rtmax, np.minimum(rtmax, t_hi))
                        rhit &= rtmin <= rtmax
                    rhit &= (rtmin >= RAY_MIN_HIT) & (rtmin < best)
                    best = np.where(rhit, rtmin, best)

            out[start:end] = np.clip(best.reshape(m, 8) * inv_max, 0.0, 1.0)
        return out

    def has_los_batch(
        self,
        origins: np.ndarray,
        targets: np.ndarray,
        chunk_rows: int = 256,
    ) -> np.ndarray:
        """Vectorized LOS check matching RealMapWorld.has_line_of_sight.

        origins, targets: (M, 3) float64
        returns: (M,) bool
        """
        m_total = origins.shape[0]
        res = np.ones(m_total, dtype=np.bool_)
        if m_total == 0:
            return res

        min_x, max_x = self.min_x, self.max_x
        min_y, max_y = self.min_y, self.max_y
        min_z, max_z = self.min_z, self.max_z
        n_aa = self.n_aa
        rot_cols = self.rot_cols

        for start in range(0, m_total, chunk_rows):
            end = min(start + chunk_rows, m_total)
            o = origins[start:end]
            t = targets[start:end]
            diff = t - o
            dist = np.sqrt(np.sum(diff * diff, axis=1))
            max_d = np.maximum(0.0, dist - 0.15)
            check_idx = np.flatnonzero((dist > 1e-4) & (max_d > 0.0))
            if check_idx.size == 0:
                continue

            oc = o[check_idx]
            tc = t[check_idx]
            inv_d = 1.0 / dist[check_idx]
            dc = diff[check_idx] * inv_d[:, None]
            mdc = max_d[check_idx]
            los = np.ones(check_idx.size, dtype=np.bool_)

            if n_aa > 0:
                s_min_x = np.minimum(oc[:, 0], tc[:, 0])[:, None]
                s_max_x = np.maximum(oc[:, 0], tc[:, 0])[:, None]
                s_min_y = np.minimum(oc[:, 1], tc[:, 1])[:, None]
                s_max_y = np.maximum(oc[:, 1], tc[:, 1])[:, None]
                s_min_z = np.minimum(oc[:, 2], tc[:, 2])[:, None]
                s_max_z = np.maximum(oc[:, 2], tc[:, 2])[:, None]

                hit = (
                    (max_y[None, :] >= s_min_y)
                    & (min_y[None, :] <= s_max_y)
                    & (max_x[None, :] >= s_min_x)
                    & (min_x[None, :] <= s_max_x)
                    & (max_z[None, :] >= s_min_z)
                    & (min_z[None, :] <= s_max_z)
                )
                tmin = np.zeros_like(hit, dtype=np.float64)
                tmax = np.broadcast_to(mdc[:, None], hit.shape).copy()

                for axis, (cmin, cmax) in enumerate(((min_x, max_x), (min_y, max_y), (min_z, max_z))):
                    oa = oc[:, axis : axis + 1]
                    da = dc[:, axis : axis + 1]
                    d_small = np.abs(da) < 1e-9
                    hit &= (~d_small) | ((oa >= cmin[None, :]) & (oa <= cmax[None, :]))
                    safe_da = np.where(d_small, 1.0, da)
                    inv_da = 1.0 / safe_da
                    t1 = (cmin[None, :] - oa) * inv_da
                    t2 = (cmax[None, :] - oa) * inv_da
                    t_lo = np.minimum(t1, t2)
                    t_hi = np.maximum(t1, t2)
                    tmin = np.where(d_small, tmin, np.maximum(tmin, t_lo))
                    tmax = np.where(d_small, tmax, np.minimum(tmax, t_hi))
                    hit &= tmin <= tmax

                los = ~np.any(hit, axis=1)

            if rot_cols and np.any(los):
                open_rows = np.flatnonzero(los)
                for r in open_rows:
                    org = (float(oc[r, 0]), float(oc[r, 1]), float(oc[r, 2]))
                    dr = (float(dc[r, 0]), float(dc[r, 1]), float(dc[r, 2]))
                    md = float(mdc[r])
                    for col in rot_cols:
                        if col.ray_hit(org, dr, md) is not None:
                            los[r] = False
                            break

            res[start + check_idx] = los
        return res


_COMPILED_CACHE: Dict[int, _CompiledWorld] = {}


def _get_compiled(world: RealMapWorld) -> _CompiledWorld:
    wid = id(world)
    cw = _COMPILED_CACHE.get(wid)
    if cw is None or cw.world is not world:
        cw = _CompiledWorld(world)
        _COMPILED_CACHE[wid] = cw
    return cw


def wrap_pi(angle: float) -> float:
    return ((angle + math.pi) % (2.0 * math.pi)) - math.pi


def wrap_angle_delta(delta: float) -> float:
    """Port of kr-server::simbots::wrap_angle_delta: signed wrap into [-PI, PI]."""
    while delta > math.pi:
        delta -= 2.0 * math.pi
    while delta < -math.pi:
        delta += 2.0 * math.pi
    return delta


def cast_ray_rust(
    world: RealMapWorld,
    origin: Tuple[float, float, float],
    direction: Tuple[float, float, float],
    max_dist: float,
) -> float:
    """Cast one horizontal ray with the exact semantics of the Rust probe."""
    best = max_dist
    for col in world.colliders:
        t = col.ray_hit(origin, direction, best)
        if t is not None and RAY_MIN_HIT <= t < best:
            best = t
    return best


def clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return 0.0
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _extract_weapon_range(rec: Dict[str, Any]) -> float:
    wr = rec.get("weapon_range")
    if isinstance(wr, (int, float)) and not isinstance(wr, bool) and math.isfinite(wr) and wr > 0.0:
        return float(wr)
    feats = rec.get("features")
    if isinstance(feats, dict):
        fwr = feats.get("weapon_range")
        if isinstance(fwr, (int, float)) and not isinstance(fwr, bool) and math.isfinite(fwr) and fwr > 0.0:
            return float(fwr)
    # Matches dump_feature_probe.rs and trainer.py default so verify_feature_parity passes at 0.000e+00.
    return 100.0


def sign_line(rec: Dict[str, Any], key: Optional[bytes]) -> str:
    """Serialize a record once and splice the recomputed HMAC-SHA256 row_sig in place."""
    line = json.dumps(rec, separators=(",", ":"))
    proof = rec.get("human_proof")
    if not isinstance(proof, dict) or key is None:
        return line
    m = _ROW_SIG_RE.search(line)
    if not m:
        return line
    s1, e1 = m.start(1), m.end(1)
    canonical = line[:s1] + _ZERO_SIG + line[e1:]
    sig = hmac.new(key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    proof["row_sig"] = sig
    return line[:s1] + sig + line[e1:]


def load_worlds(geom_dir: Path, slugs: Iterable[str]) -> Dict[str, RealMapWorld]:
    worlds: Dict[str, RealMapWorld] = {}
    for slug in slugs:
        try:
            w = RealMapWorld.load(slug, geom_dir)
            worlds[slug] = w
            _get_compiled(w)
        except Exception as exc:  # noqa: BLE001
            print(f"[enrich] map {slug} unavailable: {exc}", file=sys.stderr)
    return worlds


def _resolve_slug(rec: Dict[str, Any], worlds: Dict[str, RealMapWorld]) -> Optional[str]:
    map_index = rec.get("map_index", 0)
    try:
        midx = int(map_index)
    except (TypeError, ValueError):
        midx = 0
    slug = MAP_INDEX_TO_SLUG.get(midx) or EXTRA_MAP_INDEX_TO_SLUG.get(midx)
    if slug and slug in worlds:
        return slug
    mname = rec.get("map_name")
    if isinstance(mname, str):
        key = mname.strip().lower()
        if key in worlds:
            return key
    return None


def _pick_causal_enemy(
    rec: Dict[str, Any],
    pid: int,
    self_pos: Tuple[float, float, float],
    t_ms: Optional[int],
    causal_peers: Dict[int, Tuple[Optional[int], Tuple[float, float, float], List[float], float]],
) -> Optional[Dict[str, Any]]:
    """Choose the nearest living enemy using ONLY causal (non-future) data.

    Priority:
      1. rec["nearest_enemy"] when it contains a valid pos.
      2. rec["peers"] from the exact current tick.
      3. Previously seen peers in causal_peers within PEER_MAX_AGE_MS.
    """
    recorded = rec.get("nearest_enemy")
    if isinstance(recorded, dict) and recorded.get("pos"):
        rpos = recorded["pos"]
        rvel = recorded.get("vel") or (0.0, 0.0, 0.0)
        return {
            "pos": [float(rpos[0]), float(rpos[1]), float(rpos[2])],
            "vel": [float(rvel[0]), float(rvel[1]), float(rvel[2])],
            "hp": float(recorded.get("hp", 100.0)),
            "in_fov": bool(recorded.get("in_fov", False)),
        }

    sx, sy, sz = self_pos
    peers = rec.get("peers")
    if isinstance(peers, list) and peers:
        best_d2 = float("inf")
        best_enemy: Optional[Dict[str, Any]] = None
        for pr in peers:
            if not isinstance(pr, dict):
                continue
            psid_raw = pr.get("sid", pr.get("player_id", -1))
            try:
                opid = int(psid_raw)
            except (TypeError, ValueError):
                continue
            if opid == pid:
                continue
            hp = float(pr.get("hp", 100.0))
            if hp <= 0.0:
                continue
            if isinstance(pr.get("pos"), (list, tuple)) and len(pr["pos"]) >= 3:
                px, py, pz = float(pr["pos"][0]), float(pr["pos"][1]), float(pr["pos"][2])
            elif "x" in pr and "y" in pr and "z" in pr:
                px, py, pz = float(pr["x"]), float(pr["y"]), float(pr["z"])
            else:
                continue
            dx = px - sx
            dy = py - sy
            dz = pz - sz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < best_d2:
                best_d2 = d2
                if isinstance(pr.get("vel"), (list, tuple)) and len(pr["vel"]) >= 3:
                    pvel = [float(pr["vel"][0]), float(pr["vel"][1]), float(pr["vel"][2])]
                elif "vx" in pr or "vy" in pr or "vz" in pr:
                    pvel = [float(pr.get("vx", 0.0)), float(pr.get("vy", 0.0)), float(pr.get("vz", 0.0))]
                else:
                    pvel = [0.0, 0.0, 0.0]
                best_enemy = {"pos": [px, py, pz], "vel": pvel, "hp": hp}
        if best_enemy is not None:
            return best_enemy

    if pid >= 0 and causal_peers:
        best_d2 = float("inf")
        best_enemy = None
        for other_pid, (pt_ms, opos, ovel, ohp) in causal_peers.items():
            if other_pid == pid or ohp <= 0.0:
                continue
            if t_ms is not None and pt_ms is not None:
                age = t_ms - pt_ms
                if age < 0 or age > PEER_MAX_AGE_MS:
                    continue
            dx = opos[0] - sx
            dy = opos[1] - sy
            dz = opos[2] - sz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < best_d2:
                best_d2 = d2
                best_enemy = {"pos": [opos[0], opos[1], opos[2]], "vel": list(ovel), "hp": ohp}
        return best_enemy
    return None


def build_feature_block(
    world: Optional[RealMapWorld],
    self_rec: Dict[str, Any],
    enemy: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute the feature block for one record (parity-checked by verify_feature_parity.py)."""
    sp = self_rec.get("pos", (0.0, 0.0, 0.0))
    sv = self_rec.get("vel", (0.0, 0.0, 0.0))
    sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
    vx, vy, vz = float(sv[0]), float(sv[1]), float(sv[2])
    self_yaw = float(self_rec.get("yaw", 0.0))
    self_hp = float(self_rec.get("hp", 100.0))
    eye = (sx, sy + EYE_HEIGHT, sz)

    if world is not None:
        cw = _get_compiled(world)
        rays_arr = cw.cast_rays_8_batch(
            np.array([[eye[0], eye[1], eye[2]]], dtype=np.float64),
            np.array([self_yaw], dtype=np.float64),
            RAY_MAX_DIST,
            chunk_rows=1,
        )
        rays = [float(v) for v in rays_arr[0]]
    else:
        rays = [1.0] * 8

    enemy_los = False
    enemy_rel_pos = [0.0, 0.0, 0.0]
    enemy_rel_vel = [0.0, 0.0, 0.0]
    enemy_dist = 100.0
    enemy_yaw_err = 0.0
    enemy_pitch_err = 0.0
    enemy_hp_ratio = 1.0
    has_enemy = False

    if enemy is not None:
        has_enemy = True
        ep = enemy.get("pos", (0.0, 0.0, 0.0))
        ev = enemy.get("vel", (0.0, 0.0, 0.0))
        ex, ey, ez = float(ep[0]), float(ep[1]), float(ep[2])
        evx, evy, evz = float(ev[0]), float(ev[1]), float(ev[2])
        enemy_rel_pos = [ex - sx, ey - sy, ez - sz]
        enemy_rel_vel = [evx - vx, evy - vy, evz - vz]

        target_y = ey + TARGET_HEIGHT_FRAC * TARGET_EYE_HEIGHT
        dx = ex - eye[0]
        dy = target_y - eye[1]
        dz = ez - eye[2]
        horiz = math.sqrt(dx * dx + dz * dz)
        aim_yaw = math.atan2(-dx, -dz)
        aim_pitch = clamp(math.atan2(dy, max(horiz, 0.001)), -0.78, 0.78)
        enemy_dist = horiz
        enemy_yaw_err = wrap_angle_delta(aim_yaw - self_yaw)
        enemy_pitch_err = aim_pitch - float(self_rec.get("pitch", 0.0))
        enemy_hp_ratio = clamp(float(enemy.get("hp", 100.0)) / 100.0, 0.0, 1.0)
        if world is not None:
            enemy_los = world.has_line_of_sight(eye, (ex, ey + TARGET_EYE_HEIGHT, ez))
        else:
            enemy_los = bool(enemy.get("in_fov", False))

    weapon = int(self_rec.get("weapon", 0))
    weapon_range = _extract_weapon_range(self_rec)

    return {
        "has_enemy": 1.0 if has_enemy else 0.0,
        "enemy_rel_pos": enemy_rel_pos,
        "enemy_rel_vel": enemy_rel_vel,
        "enemy_dist": enemy_dist,
        "enemy_los": 1.0 if enemy_los else 0.0,
        "enemy_yaw_err": enemy_yaw_err,
        "enemy_pitch_err": enemy_pitch_err,
        "enemy_hp_ratio": enemy_hp_ratio,
        "rays_8": [clamp(r, 0.0, 1.0) for r in rays],
        "weapon_class": float(weapon),
        "weapon_range": float(weapon_range),
        "hp_ratio": clamp(self_hp / 100.0, 0.0, 1.0),
        "self_speed": math.hypot(vx, vz),
    }


def enrich_records_batched(
    records: List[Dict[str, Any]],
    worlds: Dict[str, RealMapWorld],
) -> int:
    """Populate rec['features'] and rec['feature_source'] using vectorized batch geometry."""
    n = len(records)
    if n == 0:
        return 0

    # Ensure causal order if t_ms is available and non-monotonic across input lines.
    causal_peers: Dict[int, Tuple[Optional[int], Tuple[float, float, float], List[float], float]] = {}

    eyes = np.empty((n, 3), dtype=np.float64)
    yaws = np.empty(n, dtype=np.float64)
    slugs: List[Optional[str]] = [None] * n
    enemies: List[Optional[Dict[str, Any]]] = [None] * n
    self_data: List[Tuple[float, float, float, float, float, float, float, float, float, int, float]] = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 0, 100.0)
    ] * n

    by_slug_indices: Dict[str, List[int]] = {}
    los_by_slug: Dict[str, Tuple[List[int], List[Tuple[float, float, float]], List[Tuple[float, float, float]]]] = {}

    for i, rec in enumerate(records):
        sp = rec.get("pos", (0.0, 0.0, 0.0))
        sv = rec.get("vel", (0.0, 0.0, 0.0))
        sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])
        vx, vy, vz = float(sv[0]), float(sv[1]), float(sv[2])
        yaw = float(rec.get("yaw", 0.0))
        pitch = float(rec.get("pitch", 0.0))
        hp = float(rec.get("hp", 100.0))
        weapon = int(rec.get("weapon", 0))
        weapon_range = _extract_weapon_range(rec)
        pid_raw = rec.get("player_id", -1)
        try:
            pid = int(pid_raw)
        except (TypeError, ValueError):
            pid = -1
        t_raw = rec.get("t_ms")
        t_ms: Optional[int] = None
        if t_raw is not None:
            try:
                t_ms = int(t_raw)
            except (TypeError, ValueError):
                t_ms = None

        ey = sy + EYE_HEIGHT
        eyes[i, 0] = sx
        eyes[i, 1] = ey
        eyes[i, 2] = sz
        yaws[i] = yaw
        self_data[i] = (sx, sy, sz, vx, vy, vz, yaw, pitch, hp, weapon, weapon_range)

        # Pick enemy from current tick or strictly past ticks (no future leakage).
        enemy = _pick_causal_enemy(rec, pid, (sx, sy, sz), t_ms, causal_peers)
        enemies[i] = enemy

        # Update causal peer table AFTER resolving current row's enemy.
        if pid >= 0:
            causal_peers[pid] = (t_ms, (sx, sy, sz), [vx, vy, vz], hp)
        peers = rec.get("peers")
        if isinstance(peers, list):
            for pr in peers:
                if not isinstance(pr, dict):
                    continue
                psid_raw = pr.get("sid", pr.get("player_id", -1))
                try:
                    opid = int(psid_raw)
                except (TypeError, ValueError):
                    continue
                if opid < 0:
                    continue
                if isinstance(pr.get("pos"), (list, tuple)) and len(pr["pos"]) >= 3:
                    opx, opy, opz = float(pr["pos"][0]), float(pr["pos"][1]), float(pr["pos"][2])
                elif "x" in pr and "y" in pr and "z" in pr:
                    opx, opy, opz = float(pr["x"]), float(pr["y"]), float(pr["z"])
                else:
                    continue
                if isinstance(pr.get("vel"), (list, tuple)) and len(pr["vel"]) >= 3:
                    ovel = [float(pr["vel"][0]), float(pr["vel"][1]), float(pr["vel"][2])]
                elif "vx" in pr or "vy" in pr or "vz" in pr:
                    ovel = [float(pr.get("vx", 0.0)), float(pr.get("vy", 0.0)), float(pr.get("vz", 0.0))]
                else:
                    ovel = [0.0, 0.0, 0.0]
                causal_peers[opid] = (t_ms, (opx, opy, opz), ovel, float(pr.get("hp", 100.0)))

        slug = _resolve_slug(rec, worlds)
        slugs[i] = slug
        if slug is not None:
            by_slug_indices.setdefault(slug, []).append(i)
            if enemy is not None:
                ep = enemy["pos"]
                bucket = los_by_slug.get(slug)
                if bucket is None:
                    bucket = ([], [], [])
                    los_by_slug[slug] = bucket
                bucket[0].append(i)
                bucket[1].append((sx, ey, sz))
                bucket[2].append((float(ep[0]), float(ep[1]) + TARGET_EYE_HEIGHT, float(ep[2])))

    # Vectorized ray casting grouped by map slug.
    all_rays = np.ones((n, 8), dtype=np.float64)
    for slug, idx_list in by_slug_indices.items():
        cw = _get_compiled(worlds[slug])
        idx_arr = np.asarray(idx_list, dtype=np.intp)
        all_rays[idx_arr] = cw.cast_rays_8_batch(eyes[idx_arr], yaws[idx_arr], RAY_MAX_DIST)

    # Vectorized LOS checks grouped by map slug.
    all_los = np.zeros(n, dtype=np.bool_)
    for slug, (idx_list, orgs, tgts) in los_by_slug.items():
        cw = _get_compiled(worlds[slug])
        idx_arr = np.asarray(idx_list, dtype=np.intp)
        all_los[idx_arr] = cw.has_los_batch(
            np.asarray(orgs, dtype=np.float64),
            np.asarray(tgts, dtype=np.float64),
        )

    rays_py = all_rays.tolist()
    los_py = all_los.tolist()
    _hypot = math.hypot
    _sqrt = math.sqrt
    _atan2 = math.atan2

    for i in range(n):
        rec = records[i]
        sx, sy, sz, vx, vy, vz, yaw, pitch, hp, weapon, weapon_range = self_data[i]
        enemy = enemies[i]
        if enemy is not None:
            has_enemy = 1.0
            ep = enemy["pos"]
            ev = enemy["vel"]
            ex, ey_p, ez = ep[0], ep[1], ep[2]
            enemy_rel_pos = [ex - sx, ey_p - sy, ez - sz]
            enemy_rel_vel = [ev[0] - vx, ev[1] - vy, ev[2] - vz]
            target_y = ey_p + TARGET_HEIGHT_FRAC * TARGET_EYE_HEIGHT
            dx = ex - sx
            dy = target_y - (sy + EYE_HEIGHT)
            dz = ez - sz
            horiz = _sqrt(dx * dx + dz * dz)
            aim_yaw = _atan2(-dx, -dz)
            aim_pitch = clamp(_atan2(dy, horiz if horiz > 0.001 else 0.001), -0.78, 0.78)
            enemy_dist = horiz
            enemy_yaw_err = wrap_angle_delta(aim_yaw - yaw)
            enemy_pitch_err = aim_pitch - pitch
            enemy_hp_ratio = clamp(enemy["hp"] / 100.0, 0.0, 1.0)
            enemy_los = 1.0 if (los_py[i] if slugs[i] is not None else bool(enemy.get("in_fov", False))) else 0.0
        else:
            has_enemy = 0.0
            enemy_rel_pos = [0.0, 0.0, 0.0]
            enemy_rel_vel = [0.0, 0.0, 0.0]
            enemy_dist = 100.0
            enemy_los = 0.0
            enemy_yaw_err = 0.0
            enemy_pitch_err = 0.0
            enemy_hp_ratio = 1.0

        rec["features"] = {
            "has_enemy": has_enemy,
            "enemy_rel_pos": enemy_rel_pos,
            "enemy_rel_vel": enemy_rel_vel,
            "enemy_dist": enemy_dist,
            "enemy_los": enemy_los,
            "enemy_yaw_err": enemy_yaw_err,
            "enemy_pitch_err": enemy_pitch_err,
            "enemy_hp_ratio": enemy_hp_ratio,
            "rays_8": rays_py[i],
            "weapon_class": float(weapon),
            "weapon_range": weapon_range,
            "hp_ratio": clamp(hp / 100.0, 0.0, 1.0),
            "self_speed": _hypot(vx, vz),
        }
        rec["feature_source"] = "enrich_shard_features"
    return n


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _enrich_file_impl(
    path: Path,
    worlds: Dict[str, RealMapWorld],
    out_path: Optional[Path],
    key: Optional[bytes] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[int, int, int, str, bool]:
    """Enrich one shard. Returns (rows, enriched, dropped_malformed, payload_or_path, cache_hit)."""
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        digest = _sha256_file(path)
        key_tag = "nosig" if key is None else hashlib.sha256(key).hexdigest()[:12]
        cache_path = cache_dir / f"{digest}_{key_tag}_{ENRICH_CACHE_VERSION}.jsonl"
        if cache_path.is_file():
            if out_path is not None:
                shutil.copyfile(cache_path, out_path)
            with cache_path.open("rb") as fh:
                rows = sum(1 for _ in fh)
            return rows, rows, 0, str(cache_path), True

    records: List[Dict[str, Any]] = []
    dropped_malformed = 0
    _loads = json.loads
    with path.open("rb") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = _loads(raw)
            except (ValueError, UnicodeDecodeError):
                dropped_malformed += 1
                continue
            if not isinstance(rec, dict):
                dropped_malformed += 1
                continue
            records.append(rec)

    if not records:
        if out_path is not None:
            out_path.write_text("", encoding="utf-8")
        return 0, 0, dropped_malformed, "", False

    enriched = enrich_records_batched(records, worlds)
    _sign = sign_line
    out_text = "\n".join(_sign(rec, key) for rec in records) + "\n"

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = cache_path.with_suffix(".tmp")
        tmp_c.write_text(out_text, encoding="utf-8")
        os.replace(tmp_c, cache_path)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text, encoding="utf-8")
        return len(records), enriched, dropped_malformed, str(out_path), False
    return len(records), enriched, dropped_malformed, out_text, False


def enrich_file(
    path: Path,
    worlds: Dict[str, RealMapWorld],
    out_path: Path,
    key: Optional[bytes] = None,
) -> Tuple[int, int]:
    """Rewrite one shard with the computed feature block. Returns (rows, enriched)."""
    rows, enriched, _, _, _ = _enrich_file_impl(path, worlds, out_path, key)
    return rows, enriched


# Worker-process globals initialized once per pool process.
_WORKER_WORLDS: Dict[str, RealMapWorld] = {}
_WORKER_KEY: Optional[bytes] = None
_WORKER_CACHE_DIR: Optional[Path] = None


def _init_worker(geom_dir_str: str, key: Optional[bytes], cache_dir_str: Optional[str]) -> None:
    global _WORKER_WORLDS, _WORKER_KEY, _WORKER_CACHE_DIR
    _WORKER_WORLDS = load_worlds(Path(geom_dir_str), sorted(set(MAP_INDEX_TO_SLUG.values())))
    _WORKER_KEY = key
    _WORKER_CACHE_DIR = Path(cache_dir_str) if cache_dir_str else None


def _worker_enrich(args: Tuple[str, Optional[str]]) -> Tuple[str, int, int, int, str, bool]:
    path_str, out_str = args
    out_p = Path(out_str) if out_str else None
    rows, enriched, dropped, payload, hit = _enrich_file_impl(
        Path(path_str),
        _WORKER_WORLDS,
        out_p,
        _WORKER_KEY,
        _WORKER_CACHE_DIR,
    )
    return path_str, rows, enriched, dropped, payload, hit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, nargs="+", required=True, help="Shard .jsonl files")
    ap.add_argument("--output", type=Path, required=True, help="Output .jsonl")
    ap.add_argument("--geom-dir", type=Path, default=DEFAULT_GEOM_DIR)
    ap.add_argument(
        "--hmac-key-file",
        type=Path,
        default=None,
        help="Key used to re-sign the enriched rows (the same key the server used).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Worker processes for parallel shard enrichment (0=auto).",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional content-addressed cache directory for enriched shards.",
    )
    args = ap.parse_args()

    inputs: List[Path] = []
    for item in args.input:
        if item.is_dir():
            inputs.extend(sorted(item.glob("*.jsonl")))
        else:
            inputs.append(item)
    inputs = [p for p in inputs if p.is_file()]
    if not inputs:
        print(f"[enrich] no input shards found: {args.input}", file=sys.stderr)
        return 1

    key: Optional[bytes] = None
    if args.hmac_key_file is not None:
        if not args.hmac_key_file.is_file():
            print(f"[enrich] hmac key file not found: {args.hmac_key_file}", file=sys.stderr)
            return 1
        key = _parse_hmac_key_bytes(args.hmac_key_file.read_bytes())
        if not key:
            print(f"[enrich] hmac key file is empty: {args.hmac_key_file}", file=sys.stderr)
            return 1
        print("[enrich] re-signing rows with the server HMAC key")

    if args.workers > 0:
        workers = min(args.workers, len(inputs))
    else:
        cpu = os.cpu_count() or 1
        workers = 1 if len(inputs) <= 1 else min(len(inputs), max(1, min(8, cpu // 2)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    total_dropped = 0

    if workers <= 1:
        worlds = load_worlds(args.geom_dir, sorted(set(MAP_INDEX_TO_SLUG.values())))
        print(f"[enrich] loaded {len(worlds)} maps from {args.geom_dir} (workers=1)")
        with args.output.open("w", encoding="utf-8") as out_fh:
            for path in inputs:
                rows, n, dropped, payload, hit = _enrich_file_impl(
                    path, worlds, None, key, args.cache_dir
                )
                total += rows
                total_dropped += dropped
                if hit and payload:
                    with Path(payload).open("r", encoding="utf-8") as cfh:
                        shutil.copyfileobj(cfh, out_fh)
                elif payload:
                    out_fh.write(payload)
                print(
                    f"[enrich] {path.name}: rows={rows} enriched={n} "
                    f"dropped_malformed={dropped} cache_hit={int(hit)}"
                )
    else:
        print(f"[enrich] enriching {len(inputs)} shards with workers={workers}")
        # Write each shard to a temp dir inside output.parent only when cache_dir is absent,
        # or stream directly from cache files / worker payloads.
        tmp_dir = args.output.parent / f".enrich_tmp_{os.getpid()}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            tasks = [(str(p), str(tmp_dir / f"{i:05d}.jsonl")) for i, p in enumerate(inputs)]
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(args.geom_dir), key, str(args.cache_dir) if args.cache_dir else None),
            ) as pool:
                results = list(pool.map(_worker_enrich, tasks))
            with args.output.open("wb") as out_fh:
                for (path_str, rows, n, dropped, payload, hit), (_, tmp_str) in zip(results, tasks):
                    total += rows
                    total_dropped += dropped
                    src = Path(tmp_str)
                    if src.is_file():
                        with src.open("rb") as sfh:
                            shutil.copyfileobj(sfh, out_fh)
                        src.unlink()
                    print(
                        f"[enrich] {Path(path_str).name}: rows={rows} enriched={n} "
                        f"dropped_malformed={dropped} cache_hit={int(hit)}"
                    )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"[enrich] wrote {args.output} rows={total} dropped_malformed={total_dropped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
