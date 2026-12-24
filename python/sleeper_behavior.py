#!/usr/bin/env python3
"""Human-plausible sleeper session behavior policy.

Design rules:
- No aim assist, no lock-on, no wallhack.
- Finite reaction delay queue before responding to newly observed positions.
- Bounded turn speed, exponential aim smoothing, and randomized aim error.
- Randomized strafe switches, jump dwell, fire bursts, reload, and short idle pauses.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from sleeper_config import BehaviorConfig


INPUT_BIT_FORWARD = 0x0001
INPUT_BIT_BACKWARD = 0x0002
INPUT_BIT_LEFT = 0x0004
INPUT_BIT_RIGHT = 0x0008
INPUT_BIT_JUMP = 0x0010
INPUT_BIT_CROUCH = 0x0020
INPUT_BIT_SHOOT = 0x0040
INPUT_BIT_SCOPE = 0x0080
INPUT_BIT_RELOAD = 0x0100
INPUT_BIT_INTERACT = 0x0200
INPUT_BIT_WEAPON_SWAP = 0x0400
INPUT_BIT_RESET = 0x0800


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def axes_from_move_dir(move_dir: int) -> Tuple[float, float]:
    d = math.sqrt(0.5)
    table = {
        1: (1.0, 0.0),
        2: (d, d),
        3: (0.0, 1.0),
        4: (-d, d),
        5: (-1.0, 0.0),
        6: (-d, -d),
        7: (0.0, -1.0),
        0: (d, -d),
    }
    return table.get(move_dir, (0.0, 0.0))


def pack_input_mask(
    move_dir: int,
    jump: bool,
    crouch: bool,
    shoot: bool,
    scope: bool,
    reload_key: bool,
    interact: bool = False,
    weapon_swap: int = 0,
    scroll: int = 0,
    reset: int = 0,
) -> int:
    fwd, right = axes_from_move_dir(move_dir)
    mask = 0
    if fwd > 0.0:
        mask |= INPUT_BIT_FORWARD
    elif fwd < 0.0:
        mask |= INPUT_BIT_BACKWARD
    if right < 0.0:
        mask |= INPUT_BIT_LEFT
    elif right > 0.0:
        mask |= INPUT_BIT_RIGHT
    if jump:
        mask |= INPUT_BIT_JUMP
    if crouch:
        mask |= INPUT_BIT_CROUCH
    if shoot:
        mask |= INPUT_BIT_SHOOT
    if scope:
        mask |= INPUT_BIT_SCOPE
    if reload_key:
        mask |= INPUT_BIT_RELOAD
    if interact:
        mask |= INPUT_BIT_INTERACT
    if weapon_swap > 0 or scroll != 0:
        mask |= INPUT_BIT_WEAPON_SWAP
    if reset > 0:
        mask |= INPUT_BIT_RESET
    return mask


@dataclass
class ActionCommand:
    move_dir: int
    yaw: float
    pitch: float
    shoot: bool
    scope: bool
    jump: bool
    reload: bool
    crouch: bool
    scroll: int = 0
    weapon_swap: int = 0
    slowdown: float = 0.0
    reset: int = 0
    interact: bool = False

    def to_q_frame(self, seq: int, dt_ms: float) -> list:
        """Format B 15-field C2S 'q' array matching protocol.rs."""
        return [
            int(seq),
            float(round(max(1.0, min(50.0, dt_ms)), 3)),
            int(round(self.pitch * 1000.0)),
            int(round(self.yaw * 1000.0)),
            int(self.move_dir),
            1 if self.shoot else 0,
            1 if self.scope else 0,
            1 if self.jump else 0,
            1 if self.reload else 0,
            1 if self.crouch else 0,
            int(self.scroll),
            int(self.weapon_swap),
            float(self.slowdown),
            int(self.reset),
            1 if self.interact else 0,
        ]

    def input_mask(self) -> int:
        return pack_input_mask(
            self.move_dir,
            self.jump,
            self.crouch,
            self.shoot,
            self.scope,
            self.reload,
            self.interact,
            self.weapon_swap,
            self.scroll,
            self.reset,
        )


class SleeperBehavior:
    """Stateful randomized session controller with reaction delay and aim noise."""

    def __init__(self, cfg: BehaviorConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.yaw = self.rng.uniform(-math.pi, math.pi)
        self.pitch = self.rng.uniform(-0.08, 0.08)
        self.target_yaw = self.yaw
        self.target_pitch = self.pitch
        self.move_dir = 1
        self.strafe_until_s = 0.0
        self.idle_until_s = 0.0
        self.shoot_until_s = 0.0
        self.reload_until_s = 0.0
        self.jump_ready_at_s = 0.0
        self.was_on_ground = True
        self.landed_at_s = 0.0
        self.obs_queue: Deque[Tuple[float, Optional[Tuple[float, float, float]]]] = deque()
        self.aim_bias_yaw = 0.0
        self.aim_bias_pitch = 0.0
        self.next_bias_update_s = 0.0

    def _sample_range(self, r: Tuple[float, float]) -> float:
        return self.rng.uniform(r[0], r[1])

    def step(
        self,
        now_s: float,
        dt_s: float,
        self_pos: Tuple[float, float, float],
        on_ground: bool,
        co_players: Dict[int, Tuple[float, float, float]],
    ) -> ActionCommand:
        # Reaction-delay queue: never react instantaneously to newly received positions.
        nearest: Optional[Tuple[float, float, float]] = None
        best_d2 = 1e18
        sx, sy, sz = self_pos
        for pos in co_players.values():
            dx = pos[0] - sx
            dy = pos[1] - sy
            dz = pos[2] - sz
            d2 = dx * dx + dy * dy + dz * dz
            if 1.0 < d2 < best_d2:
                best_d2 = d2
                nearest = pos
        react_s = self._sample_range(self.cfg.reaction_time_ms) / 1000.0
        self.obs_queue.append((now_s + react_s, nearest))
        delayed_target: Optional[Tuple[float, float, float]] = None
        while self.obs_queue and self.obs_queue[0][0] <= now_s:
            _, delayed_target = self.obs_queue.popleft()

        if now_s >= self.next_bias_update_s:
            err_rad = math.radians(self._sample_range(self.cfg.aim_error_deg))
            self.aim_bias_yaw = self.rng.gauss(0.0, err_rad)
            self.aim_bias_pitch = self.rng.gauss(0.0, err_rad * 0.55)
            self.next_bias_update_s = now_s + self.rng.uniform(0.35, 1.1)

        if delayed_target is not None:
            dx = delayed_target[0] - sx
            dy = delayed_target[1] - sy
            dz = delayed_target[2] - sz
            horiz = math.hypot(dx, dz)
            if horiz > 1e-3:
                # Krunker heading forward is (-sin(yaw), -cos(yaw)).
                self.target_yaw = math.atan2(-dx, -dz) + self.aim_bias_yaw
                self.target_pitch = max(-0.9, min(0.9, math.atan2(dy, horiz) + self.aim_bias_pitch))
        elif self.rng.random() < 0.04:
            self.target_yaw = _wrap_angle(self.yaw + self.rng.uniform(-0.8, 0.8))
            self.target_pitch = max(-0.25, min(0.25, self.rng.uniform(-0.12, 0.12)))

        # Exponential smoothing plus bounded human turn rate.
        tau_s = max(0.02, self.cfg.aim_smooth_tau_ms / 1000.0)
        alpha = 1.0 - math.exp(-max(0.001, dt_s) / tau_s)
        max_step = math.radians(self.cfg.max_turn_deg_per_s) * max(0.001, dt_s)
        dyaw = max(-max_step, min(max_step, _wrap_angle(self.target_yaw - self.yaw) * alpha))
        dpitch = max(-max_step, min(max_step, (self.target_pitch - self.pitch) * alpha))
        self.yaw = _wrap_angle(self.yaw + dyaw)
        self.pitch = max(-1.2, min(1.2, self.pitch + dpitch))

        # Idle pauses and strafe changes.
        if now_s >= self.idle_until_s and self.rng.random() < self.cfg.idle_pause_prob:
            self.idle_until_s = now_s + self._sample_range(self.cfg.idle_pause_s)
        if now_s < self.idle_until_s:
            move_dir = -1
        else:
            if now_s >= self.strafe_until_s:
                if self.rng.random() < self.cfg.move_jitter:
                    self.move_dir = self.rng.choice([0, 1, 2, 3, 5, 7])
                else:
                    self.move_dir = self.rng.choice([1, 2, 0])
                self.strafe_until_s = now_s + self._sample_range(self.cfg.strafe_switch_s)
            move_dir = self.move_dir

        # Jump timing with randomized ground dwell.
        if not self.was_on_ground and on_ground:
            self.landed_at_s = now_s
            self.jump_ready_at_s = now_s + self._sample_range(self.cfg.jump_dwell_ms) / 1000.0
        self.was_on_ground = on_ground
        jump = False
        if on_ground and move_dir != -1 and now_s >= self.jump_ready_at_s:
            if self.rng.random() < self.cfg.jump_prob:
                jump = True

        crouch = (not on_ground) and (self.rng.random() < 0.15)

        # Occasional burst firing when a delayed target exists and aim is roughly close.
        reload_key = False
        if now_s < self.reload_until_s:
            shoot = False
            scope = False
            reload_key = True
        else:
            if delayed_target is not None and now_s >= self.shoot_until_s:
                ang_err = abs(_wrap_angle(self.target_yaw - self.yaw))
                if ang_err < math.radians(18.0) and self.rng.random() < 0.12:
                    self.shoot_until_s = now_s + self._sample_range(self.cfg.shoot_burst_ms) / 1000.0
            shoot = now_s < self.shoot_until_s
            scope = shoot and (self.rng.random() < self.cfg.ads_prob)
            if not shoot and self.rng.random() < 0.004:
                self.reload_until_s = now_s + 0.15

        return ActionCommand(
            move_dir=move_dir,
            yaw=self.yaw,
            pitch=self.pitch,
            shoot=shoot,
            scope=scope,
            jump=jump,
            reload=reload_key,
            crouch=crouch,
        )
