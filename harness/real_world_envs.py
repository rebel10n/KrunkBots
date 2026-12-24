"""Real-geometry wrappers for AimDrillEnv and CombatAimEnv.

Does NOT modify python/aim_trainer.py or python/aim_reaction_combat.py.
Uses exported Rust SpatialWorld map geometry from harness/map_geometry_loader.py
so rays_8, line-of-sight occlusion, spawns, objectives, and collision all reflect
the real official Krunker maps.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "harness") not in sys.path:
    sys.path.insert(0, str(ROOT / "harness"))

from aim_curriculum_drills import (
    AR_DAMAGE,
    AR_FIRE_COOLDOWN_S,
    AR_MAG_SIZE,
    AR_RECOIL_KICK,
    AR_RECOIL_RECOVER_Y,
    angles_to_point,
)
from aim_metrics import DT_S
from aim_reaction_combat import (
    PLAYER_AIM_Y_OFFSET,
    PLAYER_EYE_HEIGHT_U,
    PLAYER_HEIGHT_U,
    PLAYER_RADIUS_U,
    SIMBOTS_MAX_AIM_PITCH_RATE,
    SIMBOTS_MAX_AIM_YAW_RATE,
    SIMBOTS_PRO_FIRE_GATE_RAD,
    HumanReactionBuffer,
    HumanReactionConfig,
)
AR_RELOAD_S = 1.20
from aim_trainer import AimRewardWeights, AimStage, AIM_CURRICULUM_STAGES
from map_geometry_loader import DEFAULT_GEOM_DIR, OFFICIAL_MAP_SLUGS, RealMapWorld
from trainer import build_feature_vector, wrap_pi


class RealMapAimDrillEnv:
    """AimDrillEnv backed by real Krunker SpatialWorld map geometry."""

    def __init__(
        self,
        worlds: Sequence[RealMapWorld],
        stage: Optional[AimStage] = None,
        weights: Optional[AimRewardWeights] = None,
        dt: float = DT_S,
        max_dyaw: float = 0.35,
        max_dpitch: float = 0.15,
        max_ammo: int = AR_MAG_SIZE,
        fire_cooldown_s: float = 0.10,
        reload_duration_s: float = 1.20,
        damage_per_hit: float = 28.0,
    ) -> None:
        if not worlds:
            raise ValueError("RealMapAimDrillEnv requires at least one RealMapWorld")
        self.worlds = list(worlds)
        self.world = self.worlds[0]
        self.stage = stage or AIM_CURRICULUM_STAGES[0]
        self.weights = weights or AimRewardWeights()
        self.dt = dt
        self.max_dyaw = max_dyaw
        self.max_dpitch = max_dpitch
        self.max_ammo = max_ammo
        self.fire_cooldown_s = fire_cooldown_s
        self.reload_duration_s = reload_duration_s
        self.damage_per_hit = damage_per_hit

        self.pos = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.pitch = 0.0
        self.enemy_pos = [0.0, 0.0, 0.0]
        self.enemy_vel = [0.0, 0.0, 0.0]
        self.enemy_hp = 100.0
        self.ammo = max_ammo
        self.fire_cooldown = 0.0
        self.reload_timer = 0.0
        self.kills = 0
        self.shots_fired = 0
        self.shots_hit = 0
        self.tick = 0
        self.has_real_los = False
        self.last_rays_8 = [1.0] * 8
        self.last_goal_dist = 0.0
        self.last_goal_yaw_err = 0.0

    def _eye(self, p: Sequence[float]) -> Tuple[float, float, float]:
        return (p[0], p[1] + self.world.player_eye_height, p[2])

    def _spawn_pair(self, rng: random.Random) -> None:
        # Prefer real spawn pairs with clear LOS so aim drills test aiming on real geometry,
        # while still occasionally sampling blocked pairs for occlusion awareness.
        prefer_los = rng.random() < 0.85
        i, j = self.world.sample_spawn_pair(rng, prefer_los=prefer_los)
        sp_a = self.world.spawns[i]
        sp_b = self.world.spawns[j]
        self.pos = [sp_a.pos[0], sp_a.pos[1], sp_a.pos[2]]
        self.enemy_pos = [sp_b.pos[0], sp_b.pos[1], sp_b.pos[2]]
        true_yaw, _ = angles_to_point(self._eye(self.pos), self._eye(self.enemy_pos))
        self.yaw = wrap_pi(true_yaw + rng.uniform(-self.stage.yaw_offset_rad, self.stage.yaw_offset_rad))
        self.pitch = rng.uniform(-0.08, 0.08)
        spd = rng.uniform(self.stage.target_speed_min, self.stage.target_speed_max)
        sign = -1.0 if rng.random() < 0.5 else 1.0
        right_x = math.cos(true_yaw)
        right_z = -math.sin(true_yaw)
        self.enemy_vel = [right_x * spd * sign, 0.0, right_z * spd * sign]
        self.enemy_hp = 100.0

    def reset(self, rng: random.Random) -> np.ndarray:
        self.world = rng.choice(self.worlds)
        self.vel = [0.0, 0.0, 0.0]
        self.ammo = self.max_ammo
        self.fire_cooldown = 0.0
        self.reload_timer = 0.0
        self.kills = 0
        self.shots_fired = 0
        self.shots_hit = 0
        self.tick = 0
        self._spawn_pair(rng)
        return self._obs()

    def _target_state(self) -> Tuple[Tuple[float, float, float], float, bool, float, float]:
        eye = self._eye(self.pos)
        aim_pt = (
            self.enemy_pos[0],
            self.enemy_pos[1] + self.world.player_eye_height + PLAYER_AIM_Y_OFFSET,
            self.enemy_pos[2],
        )
        rel = (
            self.enemy_pos[0] - self.pos[0],
            self.enemy_pos[1] - self.pos[1],
            self.enemy_pos[2] - self.pos[2],
        )
        dist = math.sqrt(
            (aim_pt[0] - eye[0]) ** 2
            + (aim_pt[1] - eye[1]) ** 2
            + (aim_pt[2] - eye[2]) ** 2
        )
        tyaw, tpitch = angles_to_point(eye, aim_pt)
        yerr = wrap_pi(tyaw - self.yaw)
        perr = tpitch - self.pitch
        los = dist <= 260.0 and self.world.has_line_of_sight(eye, aim_pt)
        self.has_real_los = los
        return rel, dist, los, yerr, perr

    def _goal_info(self) -> Tuple[float, float]:
        if self.world.objectives:
            obj = self.world.objectives[0]
            dx = obj.pos[0] - self.pos[0]
            dz = obj.pos[2] - self.pos[2]
            dist = math.hypot(dx, dz)
            gyaw = math.atan2(-dx, -dz) if dist > 1e-4 else self.yaw
            return dist, wrap_pi(gyaw - self.yaw)
        rel, dist, _, yerr, _ = self._target_state()
        return dist, yerr

    def _obs(self) -> np.ndarray:
        rel, dist, visible, yerr, perr = self._target_state()
        eye = self._eye(self.pos)
        rays = self.world.cast_rays_8(eye, self.yaw)
        gdist, gyaw_err = self._goal_info()
        self.last_rays_8 = rays
        self.last_goal_dist = gdist
        self.last_goal_yaw_err = gyaw_err
        return np.asarray(
            build_feature_vector(
                self_pos=self.pos,
                self_vel=self.vel,
                self_speed=math.hypot(self.vel[0], self.vel[2]),
                on_ground=True,
                crouching=False,
                slide_timer=0.0,
                can_slide=True,
                ammo_ratio=self.ammo / float(self.max_ammo),
                hp_ratio=1.0,
                reload_active=self.reload_timer > 0.0,
                yaw=self.yaw,
                pitch=self.pitch,
                has_enemy=visible,
                enemy_rel_pos=rel if visible else (0.0, 0.0, 0.0),
                enemy_rel_vel=self.enemy_vel if visible else (0.0, 0.0, 0.0),
                enemy_dist=dist if visible else 100.0,
                enemy_los=visible,
                enemy_yaw_err=yerr if visible else 0.0,
                enemy_pitch_err=perr if visible else 0.0,
                enemy_hp_ratio=(self.enemy_hp / 100.0) if visible else 1.0,
                rays_8=rays,
                weapon_class=0.0,
                weapon_range=180.0,
                bhop_chain=0.0,
                goal_dist=gdist,
                goal_yaw_err=gyaw_err,
                air_time=0.0,
                strafe_phase=math.sin(self.tick * self.dt * 4.0),
            ),
            dtype=np.float32,
        )

    def step(self, act: np.ndarray, rng: Optional[random.Random] = None) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        if rng is None:
            rng = random.Random(self.tick + 17)
        fire = float(act[4]) >= 0.5
        dyaw = max(-1.0, min(1.0, float(act[5]))) * self.max_dyaw
        dpitch = max(-1.0, min(1.0, float(act[6]))) * self.max_dpitch
        reload_req = float(act[7]) >= 0.5

        self.yaw = wrap_pi(self.yaw + dyaw)
        self.pitch = max(-1.5708, min(1.5708, self.pitch + dpitch))

        # Move enemy with real map collision; bounce velocity when hitting a wall.
        new_e, hit_wall = self.world.move_with_collision(
            self.enemy_pos,
            self.enemy_vel[0] * self.dt,
            self.enemy_vel[2] * self.dt,
        )
        self.enemy_pos = new_e
        if hit_wall:
            self.enemy_vel[0] = -self.enemy_vel[0]
            self.enemy_vel[2] = -self.enemy_vel[2]

        self.fire_cooldown = max(0.0, self.fire_cooldown - self.dt)
        if self.reload_timer > 0.0:
            self.reload_timer = max(0.0, self.reload_timer - self.dt)
            if self.reload_timer == 0.0:
                self.ammo = self.max_ammo
        elif reload_req and self.ammo < self.max_ammo:
            self.reload_timer = self.reload_duration_s

        _, dist, visible, yerr, perr = self._target_state()
        yaw_half = max(0.045, min(0.22, math.atan2(PLAYER_RADIUS_U * 1.15, max(dist, 5.0))))
        pitch_half = max(0.075, min(0.32, math.atan2(PLAYER_HEIGHT_U * 0.45, max(dist, 5.0))))

        hit = False
        kill = False
        reward = 0.0
        if fire and self.reload_timer <= 0.0 and self.fire_cooldown <= 0.0 and self.ammo > 0:
            self.ammo -= 1
            self.fire_cooldown = self.fire_cooldown_s
            self.shots_fired += 1
            if visible and abs(yerr) <= yaw_half and abs(perr) <= pitch_half:
                hit = True
                self.shots_hit += 1
                self.enemy_hp -= self.damage_per_hit
                reward += self.weights.hit
                if self.enemy_hp <= 0.0:
                    kill = True
                    self.kills += 1
                    reward += self.weights.kill
                    self._spawn_pair(rng)
            else:
                reward -= self.weights.bad_fire

        self.tick += 1
        return self._obs(), reward, {
            "hit": hit,
            "kill": kill,
            "visible": visible,
            "ang_err": math.hypot(yerr, perr),
            "map": self.world.slug,
        }


class RealMapCombatAimEnv:
    """CombatAimEnv backed by real Krunker SpatialWorld map geometry, LOS, and collision."""

    def __init__(
        self,
        worlds: Sequence[RealMapWorld],
        horizon_ticks: int = 240,
        reaction_cfg: Optional[HumanReactionConfig] = None,
        fire_gate_rad: float = SIMBOTS_PRO_FIRE_GATE_RAD,
        enable_recoil: bool = True,
    ) -> None:
        if not worlds:
            raise ValueError("RealMapCombatAimEnv requires at least one RealMapWorld")
        self.worlds = list(worlds)
        self.world = self.worlds[0]
        self.horizon_ticks = horizon_ticks
        self.reaction_cfg = reaction_cfg or HumanReactionConfig()
        self.fire_gate_rad = fire_gate_rad
        self.enable_recoil = enable_recoil
        self.buffer = HumanReactionBuffer(self.reaction_cfg)

        self.tick = 0
        self.bot_pos = [0.0, 0.0, 0.0]
        self.bot_vel = [0.0, 0.0, 0.0]
        self.bot_yaw = 0.0
        self.bot_pitch = 0.0
        self.ammo = AR_MAG_SIZE
        self.reload_timer_s = 0.0
        self.fire_cooldown_s = 0.0
        self.recoil_pitch = 0.0
        self.target_id = 1
        self.target_pos = [0.0, 0.0, 0.0]
        self.target_vel = [0.0, 0.0, 0.0]
        self.target_hp = 100.0
        self.target_has_los = False
        self.shots = 0
        self.hits = 0
        self.kills = 0
        self.bad_fires = 0
        self.wall_hits = 0
        self.last_rays_8 = [1.0] * 8

    def _eye(self, p: Sequence[float]) -> Tuple[float, float, float]:
        return (p[0], p[1] + self.world.player_eye_height, p[2])

    def _spawn_pair(self, rng: random.Random) -> None:
        self.target_id += 1
        i, j = self.world.sample_spawn_pair(rng, prefer_los=rng.random() < 0.80)
        sp_a = self.world.spawns[i]
        sp_b = self.world.spawns[j]
        self.bot_pos = [sp_a.pos[0], sp_a.pos[1], sp_a.pos[2]]
        self.target_pos = [sp_b.pos[0], sp_b.pos[1], sp_b.pos[2]]
        true_yaw, _ = angles_to_point(self._eye(self.bot_pos), self._eye(self.target_pos))
        self.bot_yaw = wrap_pi(true_yaw + rng.uniform(-0.85, 0.85))
        self.bot_pitch = rng.uniform(-0.08, 0.08)
        spd = rng.uniform(10.0, 36.0)
        sign = 1.0 if rng.random() >= 0.5 else -1.0
        right_x = math.cos(true_yaw)
        right_z = -math.sin(true_yaw)
        self.target_vel = [right_x * spd * sign, 0.0, right_z * spd * sign]
        self.target_hp = 100.0
        self.target_has_los = self.world.has_line_of_sight(
            self._eye(self.bot_pos),
            self._eye(self.target_pos),
        )

    def _aim_angles(self) -> Tuple[float, float, float]:
        eye = self._eye(self.bot_pos)
        aim_pt = (
            self.target_pos[0],
            self.target_pos[1] + self.world.player_eye_height + PLAYER_AIM_Y_OFFSET,
            self.target_pos[2],
        )
        tyaw, tpitch = angles_to_point(eye, aim_pt)
        dist = math.sqrt(
            (aim_pt[0] - eye[0]) ** 2
            + (aim_pt[1] - eye[1]) ** 2
            + (aim_pt[2] - eye[2]) ** 2
        )
        return wrap_pi(tyaw - self.bot_yaw), tpitch - self.bot_pitch, dist

    def _hitbox_half_angles(self, dist: float) -> Tuple[float, float]:
        d = max(dist, 5.0)
        return (
            max(0.045, min(0.22, math.atan2(PLAYER_RADIUS_U * 1.15, d))),
            max(0.075, min(0.32, math.atan2(PLAYER_HEIGHT_U * 0.45, d))),
        )

    def _goal_info(self) -> Tuple[float, float]:
        if self.world.objectives:
            obj = self.world.objectives[0]
            dx = obj.pos[0] - self.bot_pos[0]
            dz = obj.pos[2] - self.bot_pos[2]
            dist = math.hypot(dx, dz)
            gyaw = math.atan2(-dx, -dz) if dist > 1e-4 else self.bot_yaw
            return dist, wrap_pi(gyaw - self.bot_yaw)
        dx = self.target_pos[0] - self.bot_pos[0]
        dz = self.target_pos[2] - self.bot_pos[2]
        dist = math.hypot(dx, dz)
        gyaw = math.atan2(-dx, -dz) if dist > 1e-4 else self.bot_yaw
        return dist, wrap_pi(gyaw - self.bot_yaw)

    def _obs(self, reacted: bool) -> np.ndarray:
        yaw_err, pitch_err, dist = self._aim_angles()
        visible = self.target_has_los and reacted
        rays = self.world.cast_rays_8(self._eye(self.bot_pos), self.bot_yaw)
        self.last_rays_8 = rays
        gdist, gyaw_err = self._goal_info()
        hspd = math.hypot(self.bot_vel[0], self.bot_vel[2])
        if visible:
            rel_pos = [
                self.target_pos[0] - self.bot_pos[0],
                self.target_pos[1] - self.bot_pos[1],
                self.target_pos[2] - self.bot_pos[2],
            ]
            rel_vel = [
                self.target_vel[0] - self.bot_vel[0],
                self.target_vel[1] - self.bot_vel[1],
                self.target_vel[2] - self.bot_vel[2],
            ]
        else:
            rel_pos = [0.0, 0.0, 0.0]
            rel_vel = [0.0, 0.0, 0.0]

        return np.asarray(
            build_feature_vector(
                self_pos=self.bot_pos,
                self_vel=self.bot_vel,
                self_speed=hspd,
                on_ground=True,
                crouching=False,
                slide_timer=0.0,
                can_slide=True,
                ammo_ratio=self.ammo / AR_MAG_SIZE,
                hp_ratio=1.0,
                reload_active=self.reload_timer_s > 0.0,
                yaw=self.bot_yaw,
                pitch=self.bot_pitch,
                has_enemy=visible,
                enemy_rel_pos=rel_pos,
                enemy_rel_vel=rel_vel,
                enemy_dist=dist if visible else 100.0,
                enemy_los=visible,
                enemy_yaw_err=yaw_err if visible else 0.0,
                enemy_pitch_err=pitch_err if visible else 0.0,
                enemy_hp_ratio=(self.target_hp / 100.0) if visible else 1.0,
                rays_8=rays,
                weapon_class=0.0,
                weapon_range=180.0,
                bhop_chain=1.0 if hspd > 28.0 else 0.0,
                arc_clearance=min(rays),
                threat_yaw_err=0.0,
                goal_dist=gdist,
                goal_yaw_err=gyaw_err,
                next_turn_angle=0.0,
                stuck_ratio=0.0,
                behavior_code=0.5 if visible else 0.0,
                air_time=0.0,
                strafe_phase=math.sin(self.tick * DT_S * 4.0),
            ),
            dtype=np.float32,
        )

    def reset(self, rng: random.Random) -> np.ndarray:
        self.world = rng.choice(self.worlds)
        self.tick = 0
        self.bot_vel = [0.0, 0.0, 0.0]
        self.ammo = AR_MAG_SIZE
        self.reload_timer_s = 0.0
        self.fire_cooldown_s = 0.0
        self.recoil_pitch = 0.0
        self.shots = 0
        self.hits = 0
        self.kills = 0
        self.bad_fires = 0
        self.wall_hits = 0
        self.buffer.reset()
        self._spawn_pair(rng)
        reacted = self.buffer.update(self.target_has_los, self.target_id, DT_S, rng)
        return self._obs(reacted)

    def step(
        self,
        move_z: float,
        move_x: float,
        dyaw_norm: float,
        dpitch_norm: float,
        want_fire: bool,
        want_reload: bool,
        rng: random.Random,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.tick += 1
        max_dy = SIMBOTS_MAX_AIM_YAW_RATE * DT_S
        max_dp = SIMBOTS_MAX_AIM_PITCH_RATE * DT_S
        self.bot_yaw = wrap_pi(self.bot_yaw + max(-1.0, min(1.0, dyaw_norm)) * max_dy)
        self.bot_pitch = max(-1.45, min(1.45, self.bot_pitch + max(-1.0, min(1.0, dpitch_norm)) * max_dp))

        # Apply horizontal movement with real map collision
        spd = 32.0
        fwd_x = -math.sin(self.bot_yaw)
        fwd_z = -math.cos(self.bot_yaw)
        right_x = math.cos(self.bot_yaw)
        right_z = -math.sin(self.bot_yaw)
        vx = (fwd_x * move_z + right_x * move_x) * spd
        vz = (fwd_z * move_z + right_z * move_x) * spd
        new_bot, b_hit = self.world.move_with_collision(self.bot_pos, vx * DT_S, vz * DT_S)
        self.bot_pos = new_bot
        if b_hit:
            self.wall_hits += 1
            self.bot_vel = [0.0, 0.0, 0.0]
        else:
            self.bot_vel = [vx, 0.0, vz]

        # Move enemy with real map collision
        new_t, t_hit = self.world.move_with_collision(
            self.target_pos,
            self.target_vel[0] * DT_S,
            self.target_vel[2] * DT_S,
        )
        self.target_pos = new_t
        if t_hit:
            self.target_vel[0] = -self.target_vel[0]
            self.target_vel[2] = -self.target_vel[2]

        # Real SpatialWorld LOS check
        self.target_has_los = self.world.has_line_of_sight(
            self._eye(self.bot_pos),
            self._eye(self.target_pos),
        )
        reacted = self.buffer.update(self.target_has_los, self.target_id, DT_S, rng)

        if self.enable_recoil and self.recoil_pitch > 0.0:
            self.recoil_pitch *= AR_RECOIL_RECOVER_Y ** (DT_S * 1000.0)
        self.fire_cooldown_s = max(0.0, self.fire_cooldown_s - DT_S)
        if self.reload_timer_s > 0.0:
            self.reload_timer_s = max(0.0, self.reload_timer_s - DT_S)
            if self.reload_timer_s == 0.0:
                self.ammo = AR_MAG_SIZE
        elif want_reload and self.ammo < AR_MAG_SIZE:
            self.reload_timer_s = AR_RELOAD_S

        yaw_err, pitch_err, dist = self._aim_angles()
        yaw_half, pitch_half = self._hitbox_half_angles(dist)
        fire_allowed = (
            want_fire
            and reacted
            and self.target_has_los
            and self.reload_timer_s <= 0.0
            and self.fire_cooldown_s <= 0.0
            and self.ammo > 0
            and abs(yaw_err) <= self.fire_gate_rad
            and abs(pitch_err) <= self.fire_gate_rad * 1.35
        )
        hit = False
        kill = False
        reward = 0.0
        if fire_allowed:
            self.ammo -= 1
            self.fire_cooldown_s = AR_FIRE_COOLDOWN_S
            self.shots += 1
            if self.enable_recoil:
                self.recoil_pitch += AR_RECOIL_KICK
                self.bot_pitch = min(1.45, self.bot_pitch + AR_RECOIL_KICK * 0.5)
            if abs(yaw_err) <= yaw_half and abs(pitch_err) <= pitch_half:
                hit = True
                self.hits += 1
                self.target_hp -= AR_DAMAGE
                reward += 1.0
                if self.target_hp <= 0.0:
                    kill = True
                    self.kills += 1
                    reward += 3.0
                    self._spawn_pair(rng)
            else:
                self.bad_fires += 1
                reward -= 0.25

        done = self.tick >= self.horizon_ticks
        return self._obs(reacted), reward, done, {
            "hit": hit,
            "kill": kill,
            "has_los": self.target_has_los,
            "reacted": reacted,
            "map": self.world.slug,
        }


def load_real_worlds(
    slugs: Sequence[str] = OFFICIAL_MAP_SLUGS,
    geom_dir: Path = DEFAULT_GEOM_DIR,
) -> List[RealMapWorld]:
    return [RealMapWorld.load(s, geom_dir) for s in slugs]
