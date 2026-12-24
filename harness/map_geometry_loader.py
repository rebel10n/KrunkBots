"""Real SpatialWorld map geometry loader for the KrunkNative Python harness.

Loads JSON files exported by `harness/src/bin/export_map_geometry.rs` directly
from `kr-server::sim::SpatialWorld::load_map`. No synthetic or random geometry
is ever generated here.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_GEOM_DIR = Path("/var/tmp/krunk-data/map_geometry")

# Core official maps in KrunkRust/kr-assets and krunkbots-harness.
# Note: "ashburn" is a regional edge host (ashburn-<n>.krunk.io), not a map in maps/official/.
OFFICIAL_MAP_SLUGS: Tuple[str, ...] = (
    "burg",
    "littletown",
    "sandstorm",
    "subzero",
    "undergrowth",
    "shipment",
    "freight",
)

# Official modes requested in this wave (ids from docs/modes_matrix.json / shared/include/modes.h).
OFFICIAL_MODES: Tuple[Dict[str, object], ...] = (
    {"id": "ffa", "name": "Free for All", "team_mode": False, "uses_objectives": False},
    {"id": "tdm", "name": "Team Deathmatch", "team_mode": True, "uses_objectives": False},
    {"id": "point", "name": "Hardpoint / Objective", "team_mode": True, "uses_objectives": True},
    {"id": "dom", "name": "Domination", "team_mode": True, "uses_objectives": True},
    {"id": "kc", "name": "Kill Confirmed", "team_mode": True, "uses_objectives": True},
    {"id": "ctf", "name": "Capture the Flag", "team_mode": True, "uses_objectives": True},
)

PLAYER_EYE_HEIGHT_DEFAULT = 9.0
PLAYER_RADIUS_DEFAULT = 2.45
PLAYER_HEIGHT_DEFAULT = 11.0


def _ray_aabb_hitscan(
    origin: Sequence[float],
    direction: Sequence[float],
    mn: Sequence[float],
    mx: Sequence[float],
    max_dist: float,
) -> Optional[float]:
    """Exact port of `kr-server::sim::ray_aabb_hitscan`."""
    tmin = 0.0
    tmax = max_dist
    for axis in range(3):
        o = origin[axis]
        d = direction[axis]
        if abs(d) < 1e-9:
            if o < mn[axis] or o > mx[axis]:
                return None
        else:
            inv = 1.0 / d
            t1 = (mn[axis] - o) * inv
            t2 = (mx[axis] - o) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return None
    return tmin


@dataclass(frozen=True)
class WorldCollider:
    x: float
    y: float
    z: float
    half_x: float
    half_y: float
    half_z: float
    col_half_y: float
    is_cylinder: bool
    rot: Tuple[float, float, float]
    aabb_min: Tuple[float, float, float]
    aabb_max: Tuple[float, float, float]
    has_rot: bool
    rot_mat: Optional[Tuple[Tuple[float, float, float], ...]]

    @classmethod
    def from_dict(cls, d: dict) -> "WorldCollider":
        x = float(d["x"])
        y = float(d["y"])
        z = float(d["z"])
        hx = float(d["half_x"])
        hy = float(d["half_y"])
        hz = float(d["half_z"])
        chy = float(d.get("col_half_y", 0.0))
        eff_hy = hy if chy == 0.0 else chy
        rot_raw = d.get("rot", [0.0, 0.0, 0.0])
        rot = (float(rot_raw[0]), float(rot_raw[1]), float(rot_raw[2]))
        has_rot = abs(rot[0]) > 1e-6 or abs(rot[1]) > 1e-6 or abs(rot[2]) > 1e-6
        if has_rot:
            sx, cx = math.sin(rot[0]), math.cos(rot[0])
            sy, cy = math.sin(rot[1]), math.cos(rot[1])
            sz, cz = math.sin(rot[2]), math.cos(rot[2])
            rm = (
                (cy * cz, -cy * sz, sy),
                (cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy),
                (sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy),
            )
            ehx = abs(rm[0][0]) * hx + abs(rm[0][1]) * eff_hy + abs(rm[0][2]) * hz
            ehy = abs(rm[1][0]) * hx + abs(rm[1][1]) * eff_hy + abs(rm[1][2]) * hz
            ehz = abs(rm[2][0]) * hx + abs(rm[2][1]) * eff_hy + abs(rm[2][2]) * hz
        else:
            rm = None
            ehx, ehy, ehz = hx, eff_hy, hz
        return cls(
            x=x,
            y=y,
            z=z,
            half_x=hx,
            half_y=hy,
            half_z=hz,
            col_half_y=chy,
            is_cylinder=bool(d.get("is_cylinder", False)),
            rot=rot,
            aabb_min=(x - ehx, y - ehy, z - ehz),
            aabb_max=(x + ehx, y + ehy, z + ehz),
            has_rot=has_rot,
            rot_mat=rm,
        )

    def ray_hit(
        self,
        origin: Sequence[float],
        direction: Sequence[float],
        max_dist: float,
    ) -> Optional[float]:
        """Exact port of `kr-server::sim::ray_collider_hitscan`."""
        eff_hy = self.half_y if self.col_half_y == 0.0 else self.col_half_y
        if not self.has_rot or self.rot_mat is None:
            return _ray_aabb_hitscan(
                origin,
                direction,
                (self.x - self.half_x, self.y - eff_hy, self.z - self.half_z),
                (self.x + self.half_x, self.y + eff_hy, self.z + self.half_z),
                max_dist,
            )
        rm = self.rot_mat
        rx = origin[0] - self.x
        ry = origin[1] - self.y
        rz = origin[2] - self.z
        local_o = (
            rx * rm[0][0] + ry * rm[1][0] + rz * rm[2][0],
            rx * rm[0][1] + ry * rm[1][1] + rz * rm[2][1],
            rx * rm[0][2] + ry * rm[1][2] + rz * rm[2][2],
        )
        local_d = (
            direction[0] * rm[0][0] + direction[1] * rm[1][0] + direction[2] * rm[2][0],
            direction[0] * rm[0][1] + direction[1] * rm[1][1] + direction[2] * rm[2][1],
            direction[0] * rm[0][2] + direction[1] * rm[1][2] + direction[2] * rm[2][2],
        )
        return _ray_aabb_hitscan(
            local_o,
            local_d,
            (-self.half_x, -eff_hy, -self.half_z),
            (self.half_x, eff_hy, self.half_z),
            max_dist,
        )


@dataclass(frozen=True)
class SpawnPoint:
    pos: Tuple[float, float, float]
    team: int
    comp: bool
    team_only: bool
    yaw: float


@dataclass(frozen=True)
class ObjectiveZone:
    id: int
    pos: Tuple[float, float, float]
    radius: float


class RealMapWorld:
    """Loaded SpatialWorld geometry for one official Krunker map."""

    def __init__(self, data: dict) -> None:
        self.schema_version = int(data["schema_version"])
        self.source = str(data["source"])
        self.slug = str(data["slug"])
        self.map_index = int(data["map_index"])
        self.map_name = str(data["map_name"])
        self.death_y = float(data["death_y"])
        self.player_eye_height = float(data.get("player_eye_height", PLAYER_EYE_HEIGHT_DEFAULT))
        self.colliders: List[WorldCollider] = [
            WorldCollider.from_dict(c) for c in data["colliders"]
        ]
        self.ramps: List[dict] = list(data.get("ramps", []))
        self.spawns: List[SpawnPoint] = [
            SpawnPoint(
                pos=(float(s["pos"][0]), float(s["pos"][1]), float(s["pos"][2])),
                team=int(s.get("team", 0)),
                comp=bool(s.get("comp", False)),
                team_only=bool(s.get("team_only", False)),
                yaw=float(s.get("yaw", 0.0)),
            )
            for s in data["spawns"]
        ]
        self.objectives: List[ObjectiveZone] = [
            ObjectiveZone(
                id=int(o["id"]),
                pos=(float(o["pos"][0]), float(o["pos"][1]), float(o["pos"][2])),
                radius=float(o["radius"]),
            )
            for o in data.get("objectives", [])
        ]
        self.spawn_los_matrix: List[List[bool]] = list(data.get("spawn_los_matrix", []))
        self.nav_samples: List[dict] = list(data.get("nav_samples", []))
        self.stats: dict = dict(data.get("stats", {}))

        # Fail closed if the exported world is empty or degenerate.
        if not self.colliders:
            raise ValueError(f"map '{self.slug}' has 0 colliders; refusing empty world")
        if len(self.spawns) < 2:
            raise ValueError(f"map '{self.slug}' has < 2 spawns; refusing empty world")

        # Build fast lookup for Rust-exported open/blocked spawn pairs.
        self.open_spawn_pairs: List[Tuple[int, int]] = []
        self.blocked_spawn_pairs: List[Tuple[int, int]] = []
        n = len(self.spawns)
        for i in range(n):
            row = self.spawn_los_matrix[i] if i < len(self.spawn_los_matrix) else []
            for j in range(i + 1, n):
                if j < len(row) and row[j]:
                    self.open_spawn_pairs.append((i, j))
                else:
                    self.blocked_spawn_pairs.append((i, j))

    @classmethod
    def load(cls, slug: str, geom_dir: Path = DEFAULT_GEOM_DIR) -> "RealMapWorld":
        path = Path(geom_dir) / f"{slug}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"map geometry file not found: {path}. "
                "Run export_map_geometry from harness/src/bin/export_map_geometry.rs first."
            )
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data)

    def has_line_of_sight(
        self,
        origin: Sequence[float],
        target: Sequence[float],
    ) -> bool:
        """Port of `kr-server::simbots::has_line_of_sight`."""
        dx = target[0] - origin[0]
        dy = target[1] - origin[1]
        dz = target[2] - origin[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= 1e-4:
            return True
        max_d = max(0.0, dist - 0.15)
        if max_d <= 0.0:
            return True
        inv_d = 1.0 / dist
        direction = (dx * inv_d, dy * inv_d, dz * inv_d)
        seg_min_x = min(origin[0], target[0])
        seg_max_x = max(origin[0], target[0])
        seg_min_y = min(origin[1], target[1])
        seg_max_y = max(origin[1], target[1])
        seg_min_z = min(origin[2], target[2])
        seg_max_z = max(origin[2], target[2])

        for col in self.colliders:
            amin = col.aabb_min
            amax = col.aabb_max
            if (
                amax[1] < seg_min_y
                or amin[1] > seg_max_y
                or amax[0] < seg_min_x
                or amin[0] > seg_max_x
                or amax[2] < seg_min_z
                or amin[2] > seg_max_z
            ):
                continue
            if col.ray_hit(origin, direction, max_d) is not None:
                return False
        return True

    def cast_ray(
        self,
        origin: Sequence[float],
        direction: Sequence[float],
        max_dist: float = 150.0,
    ) -> float:
        """Return distance to closest collider hit in [0, max_dist], or max_dist."""
        best = max_dist
        ox, oy, oz = origin
        dx, dy, dz = direction
        ex = ox + dx * max_dist
        ey = oy + dy * max_dist
        ez = oz + dz * max_dist
        seg_min_x = min(ox, ex)
        seg_max_x = max(ox, ex)
        seg_min_y = min(oy, ey)
        seg_max_y = max(oy, ey)
        seg_min_z = min(oz, ez)
        seg_max_z = max(oz, ez)

        for col in self.colliders:
            amin = col.aabb_min
            amax = col.aabb_max
            if (
                amax[1] < seg_min_y
                or amin[1] > seg_max_y
                or amax[0] < seg_min_x
                or amin[0] > seg_max_x
                or amax[2] < seg_min_z
                or amin[2] > seg_max_z
            ):
                continue
            t = col.ray_hit(origin, direction, best)
            if t is not None and t < best:
                best = t
        return best

    def cast_rays_8(
        self,
        eye_pos: Sequence[float],
        yaw: float,
        max_dist: float = 150.0,
    ) -> List[float]:
        """Cast 8 horizontal rays around yaw matching the 48-dim KRBOT1 observation."""
        rays: List[float] = []
        for k in range(8):
            ang = yaw + (k * math.tau / 8.0)
            direction = (-math.sin(ang), 0.0, -math.cos(ang))
            d = self.cast_ray(eye_pos, direction, max_dist)
            rays.append(max(0.0, min(1.0, d / max_dist)))
        return rays

    def is_blocked_horizontally(
        self,
        pos: Sequence[float],
        radius: float = PLAYER_RADIUS_DEFAULT,
        height: float = PLAYER_HEIGHT_DEFAULT,
    ) -> bool:
        """Check whether an upright player cylinder overlaps any world collider."""
        px, py, pz = pos
        pmin_y = py + 1.5  # ignore small ground steps/lips
        pmax_y = py + height
        for col in self.colliders:
            amin = col.aabb_min
            amax = col.aabb_max
            if amax[1] <= pmin_y or amin[1] >= pmax_y:
                continue
            if (
                px + radius > amin[0]
                and px - radius < amax[0]
                and pz + radius > amin[2]
                and pz - radius < amax[2]
            ):
                return True
        return False

    def move_with_collision(
        self,
        pos: Sequence[float],
        dx: float,
        dz: float,
        radius: float = PLAYER_RADIUS_DEFAULT,
        height: float = PLAYER_HEIGHT_DEFAULT,
    ) -> Tuple[List[float], bool]:
        """Slide-move horizontally against real colliders; returns (new_pos, hit_wall)."""
        nx, ny, nz = float(pos[0]), float(pos[1]), float(pos[2])
        hit = False
        if not self.is_blocked_horizontally((nx + dx, ny, nz), radius, height):
            nx += dx
        else:
            hit = True
        if not self.is_blocked_horizontally((nx, ny, nz + dz), radius, height):
            nz += dz
        else:
            hit = True
        return [nx, ny, nz], hit

    def sample_spawn_pair(
        self,
        rng: random.Random,
        prefer_los: bool = True,
    ) -> Tuple[int, int]:
        """Sample a pair of distinct real spawn indices."""
        if prefer_los and self.open_spawn_pairs:
            i, j = rng.choice(self.open_spawn_pairs)
            return (i, j) if rng.random() < 0.5 else (j, i)
        if not prefer_los and self.blocked_spawn_pairs:
            i, j = rng.choice(self.blocked_spawn_pairs)
            return (i, j) if rng.random() < 0.5 else (j, i)
        i = rng.randrange(len(self.spawns))
        j = (i + 1 + rng.randrange(len(self.spawns) - 1)) % len(self.spawns)
        return i, j


def load_all_official_maps(geom_dir: Path = DEFAULT_GEOM_DIR) -> Dict[str, RealMapWorld]:
    worlds: Dict[str, RealMapWorld] = {}
    for slug in OFFICIAL_MAP_SLUGS:
        worlds[slug] = RealMapWorld.load(slug, geom_dir)
    return worlds
