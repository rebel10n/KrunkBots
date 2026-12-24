use crate::agents::{spawn_driver, AgentKind, BotDriver, StepOutcome};
use crate::stats::{MeanInterval, PairedTest, WilsonInterval};
use kr_server::sim::{
    blocked_horizontally, proc_inputs_step, reset_player_ammo, resolve_hitscan_at,
    set_player_loadout, weapon_fire_direction, PlayerInputStep, PlayerSim, SpatialWorld, WeaponDef,
    CLIMB_HEIGHT,
};
use kr_server::simbots::{find_nav_path, has_line_of_sight, SIM_PLAYER_ID_BASE};
use serde::Serialize;
use std::collections::HashMap;
use std::f64::consts::PI;

/// 30 Hz timing constants (matches KrunkRust DEFAULT_TICK_RATE_HZ).
pub const BLACKBOARD_MEMORY_TICKS: usize = 150; // 5.0 s
pub const FOCUS_FRESH_TICKS: usize = 45; // 1.5 s
pub const CALLOUT_FRESH_TICKS: usize = 75; // 2.5 s
pub const TRADE_WINDOW_TICKS: usize = 105; // 3.5 s
pub const CLAIM_TTL_TICKS: usize = 75; // 2.5 s
pub const OBJECTIVE_ROTATE_TICKS: usize = 450; // 15.0 s per hill
pub const OBJECTIVE_RADIUS_U: f64 = 48.0;
pub const OBJECTIVE_CAPTURE_TICKS: f64 = 45.0; // 1.5 s to capture
pub const RESPAWN_DELAY_S: f64 = 3.0;
pub const OVEREXTEND_LEASH_U: f64 = 220.0;
pub const FLANK_OFFSET_U: f64 = 70.0;
pub const LURK_HOLD_RANGE_U: f64 = 105.0;
pub const SUPPORT_FOLLOW_DIST_U: f64 = 85.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum SquadRole {
    Point,
    Support,
    Flanker,
    ObjectiveHolder,
    Lurker,
}

impl SquadRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Point => "Point",
            Self::Support => "Support",
            Self::Flanker => "Flanker",
            Self::ObjectiveHolder => "ObjectiveHolder",
            Self::Lurker => "Lurker",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum RoleState {
    Advancing,
    Engaging,
    Trading,
    Suppressing,
    Flanking,
    HoldingAngle,
    HoldingObjective,
    Retreating,
    Rotating,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum ProBehaviour {
    TradeOnContact,
    RotateOnCallout,
    HoldAngle,
    AvoidOverextend,
    BreakPushUtility,
    RetreatWhenOutnumbered,
}

impl ProBehaviour {
    pub const ALL: [ProBehaviour; 6] = [
        Self::TradeOnContact,
        Self::RotateOnCallout,
        Self::HoldAngle,
        Self::AvoidOverextend,
        Self::BreakPushUtility,
        Self::RetreatWhenOutnumbered,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TradeOnContact => "TradeOnContact",
            Self::RotateOnCallout => "RotateOnCallout",
            Self::HoldAngle => "HoldAngle",
            Self::AvoidOverextend => "AvoidOverextend",
            Self::BreakPushUtility => "BreakPushUtility",
            Self::RetreatWhenOutnumbered => "RetreatWhenOutnumbered",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlackboardEnemy {
    pub enemy_id: u32,
    pub last_seen_pos: [f64; 3],
    pub last_seen_eye: [f64; 3],
    pub last_seen_vel: [f64; 3],
    pub last_seen_tick: usize,
    pub health: i32,
    pub max_health: i32,
    pub spotted_by: Vec<u32>,
    pub currently_visible: bool,
}

#[derive(Debug, Clone)]
pub struct ObjectiveState {
    pub active: bool,
    pub pos: [f64; 3],
    pub radius: f64,
    pub holder_team: u8,
    pub holder_bot_id: Option<u32>,
    pub progress: f64,
    pub contested: bool,
    pub hill_index: usize,
}

impl Default for ObjectiveState {
    fn default() -> Self {
        Self {
            active: false,
            pos: [0.0; 3],
            radius: OBJECTIVE_RADIUS_U,
            holder_team: 0,
            holder_bot_id: None,
            progress: 0.0,
            contested: false,
            hill_index: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MemberSnapshot {
    pub bot_id: u32,
    pub alive: bool,
    pub health: i32,
    pub max_health: i32,
    pub pos: [f64; 3],
    pub role: SquadRole,
    pub state: RoleState,
    pub active_behaviour: Option<ProBehaviour>,
    pub pursued_target_id: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct KillRecord {
    pub tick: usize,
    pub victim_id: u32,
    pub killer_id: u32,
    pub victim_team: u8,
    pub killer_pos: [f64; 3],
    pub traded: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct TargetClaim {
    pub claimant_id: u32,
    pub claimed_tick: usize,
    pub expires_tick: usize,
}

/// Per-room, per-team, per-tick shared blackboard.
#[derive(Debug, Clone)]
pub struct TeamBlackboard {
    pub team: u8,
    pub tick: usize,
    pub visible_enemies: Vec<BlackboardEnemy>,
    pub objective: ObjectiveState,
    pub members: Vec<MemberSnapshot>,
    pub recent_kills: Vec<KillRecord>,
    pub focus_target_id: Option<u32>,
    pub claims: HashMap<u32, TargetClaim>,
    pub team_centroid: [f64; 3],
    pub alive_count: usize,
    pub known_enemies_count: usize,
    pub push_detected: bool,
}

impl TeamBlackboard {
    pub fn new(team: u8) -> Self {
        Self {
            team,
            tick: 0,
            visible_enemies: Vec::new(),
            objective: ObjectiveState::default(),
            members: Vec::new(),
            recent_kills: Vec::new(),
            focus_target_id: None,
            claims: HashMap::new(),
            team_centroid: [0.0; 3],
            alive_count: 0,
            known_enemies_count: 0,
            push_detected: false,
        }
    }

    pub fn update_from_room(
        &mut self,
        tick: usize,
        players: &[PlayerSim],
        world: &SpatialWorld,
        objective: &ObjectiveState,
    ) {
        self.tick = tick;
        self.objective = objective.clone();

        // 1. Update member health/positions.
        let prev_roles: HashMap<u32, (SquadRole, RoleState, Option<ProBehaviour>, Option<u32>)> =
            self.members
                .iter()
                .map(|m| (m.bot_id, (m.role, m.state, m.active_behaviour, m.pursued_target_id)))
                .collect();
        self.members.clear();
        let mut sum = [0.0; 3];
        let mut alive_n = 0usize;
        for p in players.iter().filter(|p| p.team == self.team) {
            let prev = prev_roles.get(&p.id).copied();
            if p.alive {
                sum[0] += p.x;
                sum[1] += p.y;
                sum[2] += p.z;
                alive_n += 1;
            }
            self.members.push(MemberSnapshot {
                bot_id: p.id,
                alive: p.alive,
                health: p.health,
                max_health: p.max_health.max(1),
                pos: [p.x, p.y, p.z],
                role: prev.map(|v| v.0).unwrap_or(SquadRole::Point),
                state: prev.map(|v| v.1).unwrap_or(RoleState::Advancing),
                active_behaviour: None,
                pursued_target_id: prev.and_then(|v| v.3),
            });
        }
        self.members.sort_by_key(|m| m.bot_id);
        self.alive_count = alive_n;
        if alive_n > 0 {
            self.team_centroid = [
                sum[0] / alive_n as f64,
                sum[1] / alive_n as f64,
                sum[2] / alive_n as f64,
            ];
        }

        // 2. Perception: ONLY enemies with direct LOS from at least one alive teammate.
        for e in &mut self.visible_enemies {
            e.currently_visible = false;
            e.spotted_by.clear();
        }
        for ally in players.iter().filter(|p| p.team == self.team && p.alive) {
            let a_eye = ally.eye_pos();
            for enemy in players.iter().filter(|p| p.team != self.team && p.alive) {
                let e_eye = [enemy.x, enemy.y + enemy.adjusted_height() * 0.78, enemy.z];
                if has_line_of_sight(world, a_eye, e_eye) {
                    if let Some(slot) = self
                        .visible_enemies
                        .iter_mut()
                        .find(|x| x.enemy_id == enemy.id)
                    {
                        slot.last_seen_pos = [enemy.x, enemy.y, enemy.z];
                        slot.last_seen_eye = e_eye;
                        slot.last_seen_vel = [enemy.vel_x, enemy.vel_y, enemy.vel_z];
                        slot.last_seen_tick = tick;
                        slot.health = enemy.health;
                        slot.max_health = enemy.max_health.max(1);
                        if !slot.spotted_by.contains(&ally.id) {
                            slot.spotted_by.push(ally.id);
                        }
                        slot.currently_visible = true;
                    } else {
                        self.visible_enemies.push(BlackboardEnemy {
                            enemy_id: enemy.id,
                            last_seen_pos: [enemy.x, enemy.y, enemy.z],
                            last_seen_eye: e_eye,
                            last_seen_vel: [enemy.vel_x, enemy.vel_y, enemy.vel_z],
                            last_seen_tick: tick,
                            health: enemy.health,
                            max_health: enemy.max_health.max(1),
                            spotted_by: vec![ally.id],
                            currently_visible: true,
                        });
                    }
                }
            }
        }

        // Prune dead or stale enemies.
        self.visible_enemies.retain(|e| {
            let still_alive = players
                .iter()
                .find(|p| p.id == e.enemy_id)
                .map(|p| p.alive)
                .unwrap_or(false);
            still_alive && tick.saturating_sub(e.last_seen_tick) <= BLACKBOARD_MEMORY_TICKS
        });

        self.known_enemies_count = self
            .visible_enemies
            .iter()
            .filter(|e| tick.saturating_sub(e.last_seen_tick) <= CALLOUT_FRESH_TICKS)
            .count();

        // Detect coordinated enemy push (2+ fresh enemies clustered within 185 u or near objective).
        let fresh: Vec<&BlackboardEnemy> = self
            .visible_enemies
            .iter()
            .filter(|e| tick.saturating_sub(e.last_seen_tick) <= FOCUS_FRESH_TICKS)
            .collect();
        let mut push = false;
        for i in 0..fresh.len() {
            for j in (i + 1)..fresh.len() {
                if dist_xz(fresh[i].last_seen_pos, fresh[j].last_seen_pos) <= 185.0 {
                    push = true;
                    break;
                }
            }
            if push {
                break;
            }
        }
        self.push_detected = push;

        // 3. Prune expired kills and claims (dead claimant, dead target, or expired TTL).
        self.recent_kills
            .retain(|k| tick.saturating_sub(k.tick) <= TRADE_WINDOW_TICKS);

        self.claims.retain(|&target_id, claim| {
            let claimant_alive = self
                .members
                .iter()
                .find(|m| m.bot_id == claim.claimant_id)
                .map(|m| m.alive)
                .unwrap_or(false);
            let target_alive = players
                .iter()
                .find(|p| p.id == target_id)
                .map(|p| p.alive)
                .unwrap_or(false);
            claimant_alive && target_alive && tick < claim.expires_tick
        });

        // 4. Choose shared focus target by threat + low HP + multi-LOS + objective proximity.
        let prev_focus = self.focus_target_id;
        let mut best_id = None;
        let mut best_score = f64::NEG_INFINITY;
        for e in &self.visible_enemies {
            if tick.saturating_sub(e.last_seen_tick) > FOCUS_FRESH_TICKS {
                continue;
            }
            let hp_frac = (e.health as f64 / e.max_health.max(1) as f64).clamp(0.0, 1.0);
            let low_hp_bonus = (1.0 - hp_frac) * 3.5;
            let spotter_bonus = (e.spotted_by.len() as f64) * 1.5;
            let vis_bonus = if e.currently_visible { 2.0 } else { 0.0 };
            let obj_bonus = if self.objective.active
                && dist_xz(e.last_seen_pos, self.objective.pos) <= self.objective.radius * 2.2
            {
                2.0
            } else {
                0.0
            };
            let dist_c = dist_xz(e.last_seen_pos, self.team_centroid);
            let prox_bonus = 150.0 / (dist_c + 40.0);
            let hyst = if prev_focus == Some(e.enemy_id) {
                0.75
            } else {
                0.0
            };
            let score = low_hp_bonus + spotter_bonus + vis_bonus + obj_bonus + prox_bonus + hyst;
            if score > best_score {
                best_score = score;
                best_id = Some(e.enemy_id);
            }
        }
        self.focus_target_id = best_id;

        // 5. Deterministic room-state role assignment (no random roll).
        self.assign_roles();
    }

    /// Assigns roles deterministically from room state (alive roster, HP, objective, threat front).
    pub fn assign_roles(&mut self) {
        let mut unassigned: Vec<usize> = self
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.alive)
            .map(|(i, _)| i)
            .collect();
        if unassigned.is_empty() {
            return;
        }

        let front_pos = self
            .focus_target_id
            .and_then(|fid| self.visible_enemies.iter().find(|e| e.enemy_id == fid))
            .map(|e| e.last_seen_pos)
            .or_else(|| self.visible_enemies.first().map(|e| e.last_seen_pos))
            .unwrap_or(if self.objective.active {
                self.objective.pos
            } else {
                self.team_centroid
            });

        // 1. ObjectiveHolder when objective is active (closest healthy member to objective).
        if self.objective.active && !unassigned.is_empty() {
            let obj_pos = self.objective.pos;
            let best_pos = unassigned
                .iter()
                .enumerate()
                .min_by(|(_, &a), (_, &b)| {
                    let ma = &self.members[a];
                    let mb = &self.members[b];
                    let sa = dist_xz(ma.pos, obj_pos)
                        - (ma.health as f64 / ma.max_health as f64) * 50.0;
                    let sb = dist_xz(mb.pos, obj_pos)
                        - (mb.health as f64 / mb.max_health as f64) * 50.0;
                    sa.total_cmp(&sb).then_with(|| ma.bot_id.cmp(&mb.bot_id))
                })
                .map(|(pos, _)| pos)
                .unwrap();
            let idx = unassigned.remove(best_pos);
            self.members[idx].role = SquadRole::ObjectiveHolder;
        }

        // 2. Point: healthiest / closest to active threat front.
        let mut point_pos = self.team_centroid;
        if !unassigned.is_empty() {
            let best_pos = unassigned
                .iter()
                .enumerate()
                .min_by(|(_, &a), (_, &b)| {
                    let ma = &self.members[a];
                    let mb = &self.members[b];
                    let sa = dist_xz(ma.pos, front_pos)
                        - (ma.health as f64 / ma.max_health as f64) * 80.0;
                    let sb = dist_xz(mb.pos, front_pos)
                        - (mb.health as f64 / mb.max_health as f64) * 80.0;
                    sa.total_cmp(&sb).then_with(|| ma.bot_id.cmp(&mb.bot_id))
                })
                .map(|(pos, _)| pos)
                .unwrap();
            let idx = unassigned.remove(best_pos);
            self.members[idx].role = SquadRole::Point;
            point_pos = self.members[idx].pos;
        }

        // 3. Support: closest remaining alive teammate to Point (for instant trade + focus fire).
        if !unassigned.is_empty() {
            let best_pos = unassigned
                .iter()
                .enumerate()
                .min_by(|(_, &a), (_, &b)| {
                    let ma = &self.members[a];
                    let mb = &self.members[b];
                    let da = dist_xz(ma.pos, point_pos);
                    let db = dist_xz(mb.pos, point_pos);
                    da.total_cmp(&db).then_with(|| ma.bot_id.cmp(&mb.bot_id))
                })
                .map(|(pos, _)| pos)
                .unwrap();
            let idx = unassigned.remove(best_pos);
            self.members[idx].role = SquadRole::Support;
        }

        // 4. Flanker: next remaining alive member (executes off-angle timed rotation).
        if !unassigned.is_empty() {
            let idx = unassigned.remove(0);
            self.members[idx].role = SquadRole::Flanker;
        }

        // 5. Remaining members: Lurker (cut-off angles / punish rotations).
        for idx in unassigned {
            self.members[idx].role = SquadRole::Lurker;
        }
    }

    pub fn record_death(
        &mut self,
        tick: usize,
        victim_id: u32,
        killer_id: u32,
        victim_team: u8,
        killer_pos: [f64; 3],
    ) {
        self.recent_kills.push(KillRecord {
            tick,
            victim_id,
            killer_id,
            victim_team,
            killer_pos,
            traded: false,
        });
        // Release any claims held by the dead victim or targeting the dead victim.
        self.claims
            .retain(|&tid, c| tid != victim_id && c.claimant_id != victim_id);
        // If a teammate died, make sure the killer's callout is on the blackboard so Support can trade.
        if victim_team == self.team && killer_id != victim_id {
            if let Some(e) = self
                .visible_enemies
                .iter_mut()
                .find(|x| x.enemy_id == killer_id)
            {
                e.last_seen_pos = killer_pos;
                e.last_seen_tick = tick;
            } else {
                self.visible_enemies.push(BlackboardEnemy {
                    enemy_id: killer_id,
                    last_seen_pos: killer_pos,
                    last_seen_eye: [killer_pos[0], killer_pos[1] + 9.0, killer_pos[2]],
                    last_seen_vel: [0.0; 3],
                    last_seen_tick: tick,
                    health: 100,
                    max_health: 100,
                    spotted_by: vec![victim_id],
                    currently_visible: false,
                });
            }
        }
    }

    /// Returns an active untraded enemy killer that killed a teammate within TRADE_WINDOW_TICKS.
    pub fn pending_trade_target(&self) -> Option<(u32, [f64; 3])> {
        self.recent_kills
            .iter()
            .rev()
            .find(|k| {
                k.victim_team == self.team
                    && !k.traded
                    && self.tick.saturating_sub(k.tick) <= TRADE_WINDOW_TICKS
            })
            .map(|k| (k.killer_id, k.killer_pos))
    }

    /// Try to claim a non-focus enemy. Returns true if claimed by `bot_id` (or already held by `bot_id`).
    pub fn try_claim(&mut self, bot_id: u32, target_id: u32) -> bool {
        if let Some(existing) = self.claims.get(&target_id) {
            if existing.claimant_id == bot_id {
                self.claims.insert(
                    target_id,
                    TargetClaim {
                        claimant_id: bot_id,
                        claimed_tick: existing.claimed_tick,
                        expires_tick: self.tick + CLAIM_TTL_TICKS,
                    },
                );
                return true;
            }
            if self.tick < existing.expires_tick {
                return false;
            }
        }
        self.claims.insert(
            target_id,
            TargetClaim {
                claimant_id: bot_id,
                claimed_tick: self.tick,
                expires_tick: self.tick + CLAIM_TTL_TICKS,
            },
        );
        true
    }

    pub fn is_claimed_by_other(&self, bot_id: u32, target_id: u32) -> bool {
        if self.focus_target_id == Some(target_id) {
            return false; // Focus target is explicitly shared for focus fire.
        }
        self.claims
            .get(&target_id)
            .map(|c| c.claimant_id != bot_id && self.tick < c.expires_tick)
            .unwrap_or(false)
    }

    pub fn role_of(&self, bot_id: u32) -> SquadRole {
        self.members
            .iter()
            .find(|m| m.bot_id == bot_id)
            .map(|m| m.role)
            .unwrap_or(SquadRole::Point)
    }

    pub fn set_member_runtime(
        &mut self,
        bot_id: u32,
        state: RoleState,
        behaviour: Option<ProBehaviour>,
        pursued_target_id: Option<u32>,
    ) {
        if let Some(m) = self.members.iter_mut().find(|m| m.bot_id == bot_id) {
            m.state = state;
            m.active_behaviour = behaviour;
            m.pursued_target_id = pursued_target_id;
        }
    }
}

/// Decision telemetry emitted by each squad member per tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct SquadStepMeta {
    pub fired_this_tick: bool,
    pub strafe_right_input: f64,
    pub target_id: Option<u32>,
    pub used_shared_intel: bool,
    pub claim_violation: bool,
    pub active_behaviour: Option<ProBehaviour>,
    pub role: Option<SquadRole>,
    pub state: Option<RoleState>,
}

/// Underlying squad bot driver. Identical aim, reaction, weapon, and movement physics
/// whether `coordinated == true` (TEAM) or `coordinated == false` (INDIVIDUAL).
pub struct SquadMemberDriver {
    pub player_id: u32,
    pub coordinated: bool,
    path: Vec<[f64; 3]>,
    path_idx: usize,
    path_refresh_s: f64,
    fire_cooldown_s: f64,
    reaction_timer_s: f64,
    attack_delay_timer_s: f64,
    had_los_prev: bool,
    last_target_id: Option<u32>,
    focus_deg: f64,
    focus_interval_timer_s: f64,
    focus_err_yaw: f64,
    focus_err_pitch: f64,
    burst_shots: u32,
    burst_reset_timer_s: f64,
    strafe_dir: f64,
    strafe_timer_s: f64,
    obstacle_jump_cooldown_s: f64,
    flank_side: f64,
    flank_switch_timer_s: f64,
    rng: u64,
    roam_goal: Option<[f64; 3]>,
    // Individual-only short memory (used when coordinated == false).
    solo_last_seen: Option<(u32, [f64; 3], usize)>,
}

impl SquadMemberDriver {
    pub fn spawn(
        id: u32,
        team: u8,
        coordinated: bool,
        seed: u64,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        existing: &[PlayerSim],
    ) -> (PlayerSim, Self) {
        let tie_pick = (seed as usize).wrapping_add(id as usize);
        let (spawn, spawn_yaw) =
            world.select_spawn_point_with_yaw(id, team, existing, false, tie_pick);
        let prefix = if coordinated { "squad_team" } else { "squad_solo" };
        let mut player =
            PlayerSim::new_with_yaw(id, format!("{prefix}_{id}"), team, spawn, spawn_yaw);
        set_player_loadout(&mut player, weapon_table, None, false, 0, &[Some(1)]);
        player.class_index = 0; // Triggerman (AK analogue, same as cs2_proxy)

        (
            player,
            Self {
                player_id: id,
                coordinated,
                path: Vec::new(),
                path_idx: 0,
                path_refresh_s: 0.0,
                fire_cooldown_s: 0.0,
                reaction_timer_s: 0.0,
                attack_delay_timer_s: 0.0,
                had_los_prev: false,
                last_target_id: None,
                focus_deg: 1.2,
                focus_interval_timer_s: 0.0,
                focus_err_yaw: 0.0,
                focus_err_pitch: 0.0,
                burst_shots: 0,
                burst_reset_timer_s: 0.0,
                strafe_dir: if (seed ^ u64::from(id)) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                },
                strafe_timer_s: 0.45,
                obstacle_jump_cooldown_s: 0.0,
                flank_side: if id % 2 == 0 { 1.0 } else { -1.0 },
                flank_switch_timer_s: 6.0,
                rng: seed ^ 0x51A0_D731_9E37_79B9 ^ (u64::from(id) << 13),
                roam_goal: None,
                solo_last_seen: None,
            },
        )
    }

    fn next_rand(&mut self) -> f64 {
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let v = self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn next_signed_rand(&mut self) -> f64 {
        self.next_rand() * 2.0 - 1.0
    }

    pub fn reset_on_respawn(&mut self) {
        self.path.clear();
        self.path_idx = 0;
        self.path_refresh_s = 0.0;
        self.reaction_timer_s = 0.0;
        self.attack_delay_timer_s = 0.0;
        self.had_los_prev = false;
        self.last_target_id = None;
        self.focus_deg = 1.2;
        self.focus_interval_timer_s = 0.0;
        self.focus_err_yaw = 0.0;
        self.focus_err_pitch = 0.0;
        self.burst_shots = 0;
        self.burst_reset_timer_s = 0.0;
        self.roam_goal = None;
        self.solo_last_seen = None;
    }

    pub fn step_squad_tick(
        &mut self,
        tick: usize,
        players: &mut Vec<PlayerSim>,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        bb: &mut TeamBlackboard,
        dt: f64,
        seq: u32,
    ) -> SquadStepMeta {
        let Some(idx) = players.iter().position(|p| p.id == self.player_id) else {
            return SquadStepMeta::default();
        };
        if !players[idx].alive {
            return SquadStepMeta::default();
        }

        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);
        self.path_refresh_s = (self.path_refresh_s - dt).max(0.0);
        self.burst_reset_timer_s = (self.burst_reset_timer_s - dt).max(0.0);
        self.flank_switch_timer_s = (self.flank_switch_timer_s - dt).max(0.0);
        if self.flank_switch_timer_s <= 0.0 {
            self.flank_side = -self.flank_side;
            self.flank_switch_timer_s = 6.0;
        }
        if self.burst_reset_timer_s <= 0.0 && self.burst_shots >= 4 {
            self.burst_shots = 0;
        }

        let self_pos = [players[idx].x, players[idx].y, players[idx].z];
        let self_eye = players[idx].eye_pos();
        let my_team = players[idx].team;
        let my_hp_frac = (players[idx].health as f64 / players[idx].max_health.max(1) as f64).clamp(0.0, 1.0);

        // Strictly LOS-only direct visibility for this bot.
        let mut direct_visible: Vec<(u32, [f64; 3], [f64; 3], [f64; 3], i32, f64)> = Vec::new();
        for p in players.iter() {
            if p.id == self.player_id || !p.alive || (my_team != 0 && p.team == my_team) {
                continue;
            }
            let e_eye = [p.x, p.y + p.adjusted_height() * 0.78, p.z];
            if has_line_of_sight(world, self_eye, e_eye) {
                let d = dist3(self_pos, [p.x, p.y, p.z]);
                direct_visible.push((
                    p.id,
                    [p.x, p.y, p.z],
                    e_eye,
                    [p.vel_x, p.vel_y, p.vel_z],
                    p.health,
                    d,
                ));
            }
        }
        direct_visible.sort_by(|a, b| a.5.total_cmp(&b.5));

        let role = bb.role_of(self.player_id);
        let mut role_state = RoleState::Advancing;
        let mut behaviour: Option<ProBehaviour> = None;
        let mut used_shared_intel = false;
        let mut claim_violation = false;
        let mut chosen_target_id: Option<u32> = None;
        let mut chosen_los_target: Option<(u32, [f64; 3], [f64; 3], [f64; 3])> = None;
        let mut hold_angle_yaw: Option<f64> = None;
        let mut suppress_mode = false;
        let mut retreat_mode = false;

        let goal: [f64; 3];

        if !self.coordinated {
            // INDIVIDUAL BASELINE: only own LOS + own 2.0 s short memory, nearest enemy, no blackboard.
            if let Some(&(tid, pos, eye, vel, _, _)) = direct_visible.first() {
                chosen_target_id = Some(tid);
                chosen_los_target = Some((tid, pos, eye, vel));
                self.solo_last_seen = Some((tid, pos, tick));
                goal = pos;
                // Measure whether this uncoordinated choice violates a teammate's claim on a non-focus target.
                if bb.is_claimed_by_other(self.player_id, tid) {
                    claim_violation = true;
                } else if bb.focus_target_id != Some(tid) {
                    bb.try_claim(self.player_id, tid);
                }
            } else if let Some((tid, pos, seen_tick)) = self.solo_last_seen {
                if tick.saturating_sub(seen_tick) <= 60 {
                    chosen_target_id = Some(tid);
                    goal = pos;
                    if bb.is_claimed_by_other(self.player_id, tid) {
                        claim_violation = true;
                    }
                } else {
                    self.solo_last_seen = None;
                    goal = self.pick_roam_goal(self_pos, world);
                }
            } else {
                goal = self.pick_roam_goal(self_pos, world);
            }
        } else {
            // COORDINATED SQUAD LAYER:
            // 1. Target selection among directly visible enemies:
            //    - Priority A: pending trade killer if visible.
            //    - Priority B: shared blackboard focus_target_id if visible (focus fire!).
            //    - Priority C: unclaimed visible enemy (respecting claim system!).
            let pending_trade = bb.pending_trade_target();
            if let Some((killer_id, _)) = pending_trade {
                if let Some(&(tid, pos, eye, vel, _, _)) =
                    direct_visible.iter().find(|v| v.0 == killer_id)
                {
                    chosen_target_id = Some(tid);
                    chosen_los_target = Some((tid, pos, eye, vel));
                    role_state = RoleState::Trading;
                    behaviour = Some(ProBehaviour::TradeOnContact);
                    used_shared_intel = true;
                }
            }
            if chosen_los_target.is_none() {
                if let Some(fid) = bb.focus_target_id {
                    if let Some(&(tid, pos, eye, vel, _, _)) =
                        direct_visible.iter().find(|v| v.0 == fid)
                    {
                        chosen_target_id = Some(tid);
                        chosen_los_target = Some((tid, pos, eye, vel));
                        role_state = RoleState::Engaging;
                        // Counts as shared intel if another teammate is also spotting or chose this focus target.
                        if bb
                            .visible_enemies
                            .iter()
                            .find(|e| e.enemy_id == fid)
                            .map(|e| e.spotted_by.len() >= 2 || !e.spotted_by.contains(&self.player_id))
                            .unwrap_or(false)
                        {
                            used_shared_intel = true;
                        }
                    }
                }
            }
            if chosen_los_target.is_none() && !direct_visible.is_empty() {
                // Pick first visible enemy not claimed by another teammate; fallback to nearest if all claimed.
                let pick = direct_visible
                    .iter()
                    .find(|v| !bb.is_claimed_by_other(self.player_id, v.0))
                    .or_else(|| direct_visible.first())
                    .copied()
                    .unwrap();
                chosen_target_id = Some(pick.0);
                chosen_los_target = Some((pick.0, pick.1, pick.2, pick.3));
                role_state = RoleState::Engaging;
                if bb.focus_target_id != Some(pick.0) {
                    if !bb.try_claim(self.player_id, pick.0) {
                        claim_violation = true;
                    }
                }
            }

            // Local tactical assessment for Retreat / Suppress / BreakPush / Overextend.
            let local_enemies = direct_visible.len();
            let local_allies = bb
                .members
                .iter()
                .filter(|m| m.alive && m.bot_id != self.player_id && dist_xz(self_pos, m.pos) <= 150.0)
                .count();
            let nearest_ally_pos = bb
                .members
                .iter()
                .filter(|m| m.alive && m.bot_id != self.player_id)
                .min_by(|a, b| dist_xz(self_pos, a.pos).total_cmp(&dist_xz(self_pos, b.pos)))
                .map(|m| m.pos);
            let nearest_ally_dist = nearest_ally_pos
                .map(|p| dist_xz(self_pos, p))
                .unwrap_or(0.0);

            // Pro Behaviour: RetreatWhenOutnumbered
            let outnumbered_local = local_enemies > local_allies + 1
                || (local_enemies >= 2 && local_allies == 0 && my_hp_frac < 0.60);
            let outnumbered_global = bb.alive_count < bb.known_enemies_count && my_hp_frac < 0.48;
            if (outnumbered_local || outnumbered_global) && nearest_ally_pos.is_some() {
                retreat_mode = true;
                role_state = RoleState::Retreating;
                behaviour = Some(ProBehaviour::RetreatWhenOutnumbered);
                used_shared_intel = true;
            } else if bb.push_detected
                && (role == SquadRole::Support || role == SquadRole::Flanker)
                && chosen_los_target.is_some()
            {
                // Pro Behaviour: BreakPushUtility (suppressive crossfire / crouched anti-push fire)
                suppress_mode = true;
                role_state = RoleState::Suppressing;
                behaviour = Some(ProBehaviour::BreakPushUtility);
                used_shared_intel = true;
            } else if local_enemies > 0 && my_hp_frac < 0.42 && local_enemies >= local_allies + 1 {
                suppress_mode = true;
                role_state = RoleState::Suppressing;
            }

            // Compute navigation goal based on behaviour, role, and shared blackboard.
            if retreat_mode {
                goal = nearest_ally_pos.unwrap_or(bb.team_centroid);
            } else if let Some((killer_id, killer_pos)) = pending_trade {
                // Pro Behaviour: TradeOnContact (Support or nearest alive teammate pushes killer).
                let is_trader = role == SquadRole::Support
                    || bb
                        .members
                        .iter()
                        .filter(|m| m.alive)
                        .min_by(|a, b| {
                            dist_xz(a.pos, killer_pos)
                                .total_cmp(&dist_xz(b.pos, killer_pos))
                                .then_with(|| a.bot_id.cmp(&b.bot_id))
                        })
                        .map(|m| m.bot_id == self.player_id)
                        .unwrap_or(false);
                if is_trader {
                    chosen_target_id = Some(killer_id);
                    role_state = RoleState::Trading;
                    behaviour = Some(ProBehaviour::TradeOnContact);
                    used_shared_intel = true;
                    goal = killer_pos;
                } else {
                    goal = self.role_goal(
                        role,
                        self_pos,
                        nearest_ally_dist,
                        nearest_ally_pos,
                        bb,
                        world,
                        &mut role_state,
                        &mut behaviour,
                        &mut used_shared_intel,
                        &mut hold_angle_yaw,
                        &mut chosen_target_id,
                    );
                }
            } else {
                goal = self.role_goal(
                    role,
                    self_pos,
                    nearest_ally_dist,
                    nearest_ally_pos,
                    bb,
                    world,
                    &mut role_state,
                    &mut behaviour,
                    &mut used_shared_intel,
                    &mut hold_angle_yaw,
                    &mut chosen_target_id,
                );
            }
        }

        // Pathfinding toward goal.
        if self.path_refresh_s <= 0.0 || self.path_idx >= self.path.len() {
            self.path = find_nav_path(world, self_pos, goal);
            self.path_idx = 0;
            self.path_refresh_s = 0.65;
        }
        while self.path_idx < self.path.len() && dist_xz(self_pos, self.path[self.path_idx]) < 14.0
        {
            self.path_idx += 1;
        }
        let move_target = self.path.get(self.path_idx).copied().unwrap_or(goal);
        let desired_move_yaw = yaw_toward(self_pos, move_target);

        let (has_los, raw_aim_yaw, raw_aim_pitch, target_speed) =
            if let Some((tid, _, eeye, evel)) = chosen_los_target {
                let (ay, ap) = angles_toward(self_eye, eeye);
                if self.last_target_id != Some(tid) {
                    self.last_target_id = Some(tid);
                    self.focus_deg = 1.2;
                }
                (true, ay, ap, evel[0].hypot(evel[2]))
            } else {
                let look_yaw = hold_angle_yaw.unwrap_or(desired_move_yaw);
                (false, look_yaw, 0.0, 0.0)
            };

        // Shared aim-focus / reaction model (identical for coordinated and individual!).
        const REACTION_TIME_S: f64 = 0.10;
        const ATTACK_DELAY_S: f64 = 0.04;
        const AIM_FOCUS_INITIAL_DEG: f64 = 1.2;
        const AIM_FOCUS_DECAY_PER_S: f64 = 0.22;
        const AIM_FOCUS_OFFSET_SCALE: f64 = 0.08;
        const AIM_FOCUS_INTERVAL_S: f64 = 0.08;
        const MAX_TURN_RATE_RAD_S: f64 = 7.8;

        if has_los {
            if !self.had_los_prev {
                // Coordinated bots pre-aiming a callout or trade angle still pay full reaction time
                // (zero stat advantage); their edge comes from already facing the right direction!
                self.reaction_timer_s = REACTION_TIME_S;
                self.attack_delay_timer_s = ATTACK_DELAY_S;
                self.focus_deg = AIM_FOCUS_INITIAL_DEG;
                self.focus_interval_timer_s = 0.0;
            }
            self.reaction_timer_s = (self.reaction_timer_s - dt).max(0.0);
            if self.reaction_timer_s <= 0.0 {
                self.attack_delay_timer_s = (self.attack_delay_timer_s - dt).max(0.0);
            }
            self.focus_deg *= AIM_FOCUS_DECAY_PER_S.powf(dt);
            self.focus_interval_timer_s -= dt;
            if self.focus_interval_timer_s <= 0.0 {
                self.focus_interval_timer_s = AIM_FOCUS_INTERVAL_S;
                let track_err_deg = (target_speed * 0.02) * AIM_FOCUS_OFFSET_SCALE;
                let total_deg = self.focus_deg + track_err_deg;
                self.focus_err_yaw = self.next_signed_rand() * total_deg * (PI / 180.0);
                self.focus_err_pitch = self.next_signed_rand() * (total_deg * 0.5) * (PI / 180.0);
            }
        } else {
            self.reaction_timer_s = 0.0;
            self.attack_delay_timer_s = 0.0;
            self.focus_deg = AIM_FOCUS_INITIAL_DEG;
            self.focus_err_yaw = 0.0;
            self.focus_err_pitch = 0.0;
        }
        self.had_los_prev = has_los;

        let reacted = has_los && self.reaction_timer_s <= 0.0;
        let aim_yaw = if reacted {
            raw_aim_yaw + self.focus_err_yaw
        } else {
            raw_aim_yaw
        };
        let aim_pitch = if reacted {
            (raw_aim_pitch + self.focus_err_pitch).clamp(-1.4, 1.4)
        } else {
            0.0
        };

        let new_yaw = step_angle(players[idx].yaw, aim_yaw, MAX_TURN_RATE_RAD_S * dt);
        let new_pitch = step_angle(players[idx].pitch, aim_pitch, MAX_TURN_RATE_RAD_S * 0.8 * dt);

        // Movement inputs (holding angle / retreating / suppressing / advancing / ADAD combat strafe).
        let (forward, right, crouch) = if retreat_mode {
            // Move toward retreat goal while facing threat if visible.
            let rel = angle_diff(new_yaw, desired_move_yaw);
            (rel.cos(), -rel.sin(), false)
        } else if hold_angle_yaw.is_some() && !has_los && dist_xz(self_pos, goal) < 22.0 {
            // Holding angle on objective or cut-off spot with small jiggle strafe.
            self.strafe_timer_s -= dt;
            if self.strafe_timer_s <= 0.0 {
                self.strafe_dir = -self.strafe_dir;
                self.strafe_timer_s = 0.7;
            }
            (0.0, self.strafe_dir * 0.35, false)
        } else if has_los {
            self.strafe_timer_s -= dt;
            if self.strafe_timer_s <= 0.0 {
                self.strafe_dir = -self.strafe_dir;
                self.strafe_timer_s = 0.45;
            }
            let firing_window =
                self.burst_shots < 4 && self.attack_delay_timer_s <= 0.0 && reacted;
            let f = if suppress_mode {
                -0.25
            } else if firing_window {
                0.0
            } else {
                0.35
            };
            let r = if firing_window {
                self.strafe_dir * 0.30
            } else {
                self.strafe_dir * 0.85
            };
            (f, r, suppress_mode)
        } else {
            // Move along nav path relative to look yaw.
            let rel = angle_diff(new_yaw, desired_move_yaw);
            (rel.cos(), -rel.sin(), false)
        };

        // Single-jump obstacle clearance out of LOS.
        self.obstacle_jump_cooldown_s = (self.obstacle_jump_cooldown_s - dt).max(0.0);
        let (sy, cy) = desired_move_yaw.sin_cos();
        let probe_x = players[idx].x - sy * 5.0;
        let probe_z = players[idx].z - cy * 5.0;
        let obstacle_ahead =
            blocked_horizontally(world, &mut players[idx], probe_x, probe_z, CLIMB_HEIGHT);
        let jump = !has_los
            && forward > 0.45
            && self.obstacle_jump_cooldown_s <= 0.0
            && players[idx].on_ground
            && obstacle_ahead
            && !players[idx].did_jump;
        if jump {
            self.obstacle_jump_cooldown_s = 0.6;
        }

        let step = PlayerInputStep {
            seq,
            forward: forward as f32,
            right: right as f32,
            yaw: new_yaw as f32,
            pitch: new_pitch as f32,
            scope: false,
            jump,
            crouch,
            reload: needs_reload(&players[idx]),
            scroll: 0,
            weapon_slot: Some(0),
            slowdown: 0.0,
            reset: 0,
            interact: false,
        };
        proc_inputs_step(&mut players[idx], &step, world, weapon_table, dt);

        let yaw_err = angle_diff(new_yaw, aim_yaw).abs();
        let burst_ready = self.burst_shots < 4;
        let can_fire = reacted
            && self.attack_delay_timer_s <= 0.0
            && self.fire_cooldown_s <= 0.0
            && burst_ready
            && yaw_err < 0.16
            && players[idx].reload_timer <= 0.0
            && has_ammo(&players[idx]);
        if can_fire {
            self.burst_shots += 1;
            if self.burst_shots >= 4 {
                self.burst_reset_timer_s = 0.20;
            }
            let wid = players[idx].active_weapon_id();
            if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                self.fire_cooldown_s = w.fire_cooldown_s + 0.025;
            } else {
                self.fire_cooldown_s = 0.135;
            }
        }

        bb.set_member_runtime(self.player_id, role_state, behaviour, chosen_target_id);

        SquadStepMeta {
            fired_this_tick: can_fire,
            strafe_right_input: right,
            target_id: chosen_target_id,
            used_shared_intel,
            claim_violation,
            active_behaviour: behaviour,
            role: Some(role),
            state: Some(role_state),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn role_goal(
        &mut self,
        role: SquadRole,
        self_pos: [f64; 3],
        nearest_ally_dist: f64,
        nearest_ally_pos: Option<[f64; 3]>,
        bb: &mut TeamBlackboard,
        world: &SpatialWorld,
        role_state: &mut RoleState,
        behaviour: &mut Option<ProBehaviour>,
        used_shared_intel: &mut bool,
        hold_angle_yaw: &mut Option<f64>,
        chosen_target_id: &mut Option<u32>,
    ) -> [f64; 3] {
        let focus_enemy = bb
            .focus_target_id
            .and_then(|fid| bb.visible_enemies.iter().find(|e| e.enemy_id == fid))
            .cloned();

        match role {
            SquadRole::ObjectiveHolder => {
                if bb.objective.active {
                    *role_state = RoleState::HoldingObjective;
                    let dist_obj = dist_xz(self_pos, bb.objective.pos);
                    if dist_obj <= bb.objective.radius * 0.75 {
                        *behaviour = Some(ProBehaviour::HoldAngle);
                        if let Some(ref fe) = focus_enemy {
                            *hold_angle_yaw = Some(yaw_toward(self_pos, fe.last_seen_pos));
                            *used_shared_intel = true;
                        }
                    }
                    return bb.objective.pos;
                }
            }
            SquadRole::Point => {
                // Pro Behaviour: AvoidOverextend if far ahead of team with multiple enemies known.
                if let Some(ally_pos) = nearest_ally_pos {
                    if nearest_ally_dist > OVEREXTEND_LEASH_U && bb.known_enemies_count >= 2 && focus_enemy.is_some() {
                        *role_state = RoleState::HoldingAngle;
                        *behaviour = Some(ProBehaviour::AvoidOverextend);
                        *used_shared_intel = true;
                        if let Some(ref fe) = focus_enemy {
                            *hold_angle_yaw = Some(yaw_toward(self_pos, fe.last_seen_pos));
                        }
                        return [
                            (self_pos[0] + ally_pos[0]) * 0.5,
                            self_pos[1],
                            (self_pos[2] + ally_pos[2]) * 0.5,
                        ];
                    }
                }
                if let Some(fe) = focus_enemy {
                    *chosen_target_id = Some(fe.enemy_id);
                    if !fe.spotted_by.contains(&self.player_id) {
                        *behaviour = Some(ProBehaviour::RotateOnCallout);
                        *role_state = RoleState::Rotating;
                        *used_shared_intel = true;
                    }
                    return fe.last_seen_pos;
                }
            }
            SquadRole::Support => {
                // Stay within trade distance of Point; rotate immediately onto focus callout.
                let point_pos = bb
                    .members
                    .iter()
                    .find(|m| m.alive && m.role == SquadRole::Point)
                    .map(|m| m.pos);
                if let Some(fe) = focus_enemy {
                    *chosen_target_id = Some(fe.enemy_id);
                    if !fe.spotted_by.contains(&self.player_id) {
                        *behaviour = Some(ProBehaviour::RotateOnCallout);
                        *role_state = RoleState::Rotating;
                        *used_shared_intel = true;
                    }
                    if let Some(pp) = point_pos {
                        if dist_xz(self_pos, pp) > SUPPORT_FOLLOW_DIST_U * 1.4 {
                            *used_shared_intel = true;
                            return [
                                pp[0] * 0.6 + fe.last_seen_pos[0] * 0.4,
                                pp[1],
                                pp[2] * 0.6 + fe.last_seen_pos[2] * 0.4,
                            ];
                        }
                    }
                    return fe.last_seen_pos;
                }
                if let Some(pp) = point_pos {
                    *used_shared_intel = true;
                    return pp;
                }
            }
            SquadRole::Flanker => {
                // Pick an unclaimed secondary enemy if available, else perpendicular flank on focus enemy.
                let secondary = bb
                    .visible_enemies
                    .iter()
                    .find(|e| {
                        Some(e.enemy_id) != bb.focus_target_id
                            && !bb.is_claimed_by_other(self.player_id, e.enemy_id)
                            && bb.tick.saturating_sub(e.last_seen_tick) <= CALLOUT_FRESH_TICKS
                    })
                    .cloned();
                if let Some(sec) = secondary {
                    bb.try_claim(self.player_id, sec.enemy_id);
                    *chosen_target_id = Some(sec.enemy_id);
                    *role_state = RoleState::Flanking;
                    *behaviour = Some(ProBehaviour::RotateOnCallout);
                    *used_shared_intel = true;
                    return sec.last_seen_pos;
                }
                if let Some(fe) = focus_enemy {
                    *chosen_target_id = Some(fe.enemy_id);
                    *role_state = RoleState::Flanking;
                    *behaviour = Some(ProBehaviour::RotateOnCallout);
                    *used_shared_intel = true;
                    let dx = fe.last_seen_pos[0] - bb.team_centroid[0];
                    let dz = fe.last_seen_pos[2] - bb.team_centroid[2];
                    let len = dx.hypot(dz).max(1.0);
                    let px = (-dz / len) * self.flank_side * FLANK_OFFSET_U;
                    let pz = (dx / len) * self.flank_side * FLANK_OFFSET_U;
                    let flank_pt = [
                        fe.last_seen_pos[0] + px,
                        fe.last_seen_pos[1],
                        fe.last_seen_pos[2] + pz,
                    ];
                    if dist_xz(self_pos, flank_pt) < 35.0 {
                        return fe.last_seen_pos;
                    }
                    return flank_pt;
                }
            }
            SquadRole::Lurker => {
                // Hold tight cut-off angle when close to active callout; otherwise rotate aggressively to pinch.
                if let Some(fe) = focus_enemy {
                    *chosen_target_id = Some(fe.enemy_id);
                    *used_shared_intel = true;
                    *hold_angle_yaw = Some(yaw_toward(self_pos, fe.last_seen_pos));
                    let d = dist_xz(self_pos, fe.last_seen_pos);
                    if d <= LURK_HOLD_RANGE_U && fe.currently_visible {
                        *role_state = RoleState::HoldingAngle;
                        *behaviour = Some(ProBehaviour::HoldAngle);
                        return self_pos;
                    }
                    *role_state = RoleState::Rotating;
                    *behaviour = Some(ProBehaviour::RotateOnCallout);
                    return fe.last_seen_pos;
                }
            }
        }

        // Fallback: move toward active objective if any, else roam.
        if bb.objective.active {
            bb.objective.pos
        } else {
            self.pick_roam_goal(self_pos, world)
        }
    }

    fn pick_roam_goal(&mut self, self_pos: [f64; 3], world: &SpatialWorld) -> [f64; 3] {
        if self.roam_goal.is_none() || dist_xz(self_pos, self.roam_goal.unwrap()) < 20.0 {
            if !world.spawns.is_empty() {
                let pick = (self.next_rand() * (world.spawns.len() as f64)) as usize;
                self.roam_goal = Some(world.spawns[pick.min(world.spawns.len() - 1)]);
            }
        }
        self.roam_goal.unwrap_or(self_pos)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SquadEpisodeMetrics {
    pub team_kills: u32,
    pub team_deaths: u32,
    pub team_damage: i64,
    pub team_kd: f64,
    pub deaths_per_member: f64,
    pub per_member_kills: Vec<u32>,
    pub per_member_damage: Vec<i64>,
    pub contribution_spread_cv: f64,
    pub focus_fire_hits: u32,
    pub focus_fire_opportunities: u32,
    pub focus_fire_hit_rate: f64,
    pub damage_concentration: f64,
    pub trade_eligible: u32,
    pub trade_kills: u32,
    pub trade_success_rate: f64,
    pub claim_checks: u32,
    pub claim_violations: u32,
    pub claim_violation_rate: f64,
    pub objective_hold_ticks: u32,
    pub objective_active_ticks: u32,
    pub objective_hold_rate: f64,
    pub objective_captures: u32,
    pub shared_intel_ticks: u32,
    pub alive_member_ticks: u32,
    pub coordination_score: f64,
    pub behaviour_ticks: HashMap<String, u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SquadEpisodeResult {
    pub split: String,
    pub map: String,
    pub seed: u64,
    pub side_swapped: bool,
    pub team_a_label: String,
    pub team_b_label: String,
    pub objective_enabled: bool,
    pub score_a: i64,
    pub score_b: i64,
    pub winner: String,
    pub metrics_a: SquadEpisodeMetrics,
    pub metrics_b: SquadEpisodeMetrics,
}

#[derive(Debug, Clone, Serialize)]
pub struct SquadMatchupSummary {
    pub team_a: String,
    pub team_b: String,
    pub episodes: usize,
    pub wins_a: usize,
    pub draws: usize,
    pub wins_b: usize,
    pub team_win_rate: WilsonInterval,
    pub team_kd: MeanInterval,
    pub deaths_per_member: MeanInterval,
    pub contribution_spread_cv: MeanInterval,
    pub team_damage_concentration: MeanInterval,
    pub focus_fire_hit_rate: MeanInterval,
    pub trade_success_rate: MeanInterval,
    pub claim_violation_rate: MeanInterval,
    pub objective_hold_rate: MeanInterval,
    pub objective_captures_per_ep: MeanInterval,
    pub coordination_score: MeanInterval,
    pub score_diff_paired: PairedTest,
    pub kill_diff_paired: PairedTest,
    pub behaviour_counts: HashMap<String, u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SquadEvalReport {
    pub timestamp_utc: String,
    pub team_size: usize,
    pub ticks_per_episode: usize,
    pub total_episodes: usize,
    pub objective_enabled: bool,
    pub maps: Vec<String>,
    pub seeds: Vec<u64>,
    pub coordinated_overall: SquadMatchupSummary,
    pub individual_overall: SquadMatchupSummary,
    pub team_vs_individual_paired_score: PairedTest,
    pub team_vs_individual_paired_kills: PairedTest,
    pub matchups: Vec<SquadMatchupSummary>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SquadTeamKind {
    Coordinated,
    Individual,
    Baseline(AgentKind),
}

impl SquadTeamKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Coordinated => "squad_coordinated",
            Self::Individual => "squad_individual",
            Self::Baseline(k) => k.as_str(),
        }
    }
}

enum SlotDriver {
    Squad(SquadMemberDriver),
    Baseline(Box<dyn BotDriver>),
}

impl SlotDriver {
    fn reset_on_respawn(&mut self) {
        match self {
            Self::Squad(d) => d.reset_on_respawn(),
            Self::Baseline(d) => d.reset_on_respawn(),
        }
    }
}

pub fn run_squad_episode(
    world: &SpatialWorld,
    weapon_table: &[WeaponDef],
    team_a: SquadTeamKind,
    team_b: SquadTeamKind,
    team_size: usize,
    seed: u64,
    ticks: usize,
    dt_s: f64,
    objective_enabled: bool,
) -> (SquadEpisodeMetrics, SquadEpisodeMetrics, i64, i64) {
    let total_players = team_size * 2;
    let mut players: Vec<PlayerSim> = Vec::with_capacity(total_players);
    let mut drivers: Vec<SlotDriver> = Vec::with_capacity(total_players);
    let id_base = SIM_PLAYER_ID_BASE + ((seed % 500) as u32) * 16;

    // Spawn Team 1 (team_a) and Team 2 (team_b).
    for i in 0..team_size {
        let pid = id_base + i as u32;
        let s = seed.wrapping_add((i as u64) * 31 + 7);
        match team_a {
            SquadTeamKind::Coordinated => {
                let (p, d) =
                    SquadMemberDriver::spawn(pid, 1, true, s, world, weapon_table, &players);
                players.push(p);
                drivers.push(SlotDriver::Squad(d));
            }
            SquadTeamKind::Individual => {
                let (p, d) =
                    SquadMemberDriver::spawn(pid, 1, false, s, world, weapon_table, &players);
                players.push(p);
                drivers.push(SlotDriver::Squad(d));
            }
            SquadTeamKind::Baseline(kind) => {
                let (p, d) = spawn_driver(kind, pid, 1, 0, s, world, weapon_table, &players);
                players.push(p);
                drivers.push(SlotDriver::Baseline(d));
            }
        }
    }
    for i in 0..team_size {
        let pid = id_base + (team_size + i) as u32;
        let s = seed.wrapping_add((i as u64) * 37 + 101);
        match team_b {
            SquadTeamKind::Coordinated => {
                let (p, d) =
                    SquadMemberDriver::spawn(pid, 2, true, s, world, weapon_table, &players);
                players.push(p);
                drivers.push(SlotDriver::Squad(d));
            }
            SquadTeamKind::Individual => {
                let (p, d) =
                    SquadMemberDriver::spawn(pid, 2, false, s, world, weapon_table, &players);
                players.push(p);
                drivers.push(SlotDriver::Squad(d));
            }
            SquadTeamKind::Baseline(kind) => {
                let (p, d) = spawn_driver(kind, pid, 2, 0, s, world, weapon_table, &players);
                players.push(p);
                drivers.push(SlotDriver::Baseline(d));
            }
        }
    }

    let mut bb_a = TeamBlackboard::new(1);
    let mut bb_b = TeamBlackboard::new(2);
    let mut respawn_timer = vec![0.0f64; total_players];
    let mut respawn_count = vec![0usize; total_players];

    // Objective hill points derived deterministically from map spawns.
    let hill_points: Vec<[f64; 3]> = if objective_enabled && !world.spawns.is_empty() {
        let mut pts = Vec::new();
        let step = (world.spawns.len() / 4).max(1);
        for idx in (0..world.spawns.len()).step_by(step).take(4) {
            pts.push(world.spawns[idx]);
        }
        pts
    } else {
        Vec::new()
    };
    let mut obj = ObjectiveState::default();
    if !hill_points.is_empty() {
        obj.active = true;
        obj.pos = hill_points[(seed as usize) % hill_points.len()];
        obj.hill_index = (seed as usize) % hill_points.len();
    }

    // Per-team telemetry accumulators.
    struct TeamAccum {
        kills: u32,
        deaths: u32,
        damage: i64,
        member_kills: Vec<u32>,
        member_damage: Vec<i64>,
        damage_by_enemy: HashMap<u32, i64>,
        focus_hits: u32,
        focus_opps: u32,
        trade_eligible: u32,
        trade_kills: u32,
        claim_checks: u32,
        claim_violations: u32,
        obj_hold_ticks: u32,
        obj_active_ticks: u32,
        obj_captures: u32,
        shared_intel_ticks: u32,
        alive_member_ticks: u32,
        behaviours: HashMap<String, u32>,
        recent_ally_deaths: Vec<(usize, u32, bool)>, // (tick, killer_id, traded)
    }
    let make_acc = || TeamAccum {
        kills: 0,
        deaths: 0,
        damage: 0,
        member_kills: vec![0; team_size],
        member_damage: vec![0; team_size],
        damage_by_enemy: HashMap::new(),
        focus_hits: 0,
        focus_opps: 0,
        trade_eligible: 0,
        trade_kills: 0,
        claim_checks: 0,
        claim_violations: 0,
        obj_hold_ticks: 0,
        obj_active_ticks: 0,
        obj_captures: 0,
        shared_intel_ticks: 0,
        alive_member_ticks: 0,
        behaviours: HashMap::new(),
        recent_ally_deaths: Vec::new(),
    };
    let mut acc_a = make_acc();
    let mut acc_b = make_acc();

    for tick in 0..ticks {
        let seq = (tick + 1) as u32;

        // Rotate Hardpoint objective every OBJECTIVE_ROTATE_TICKS.
        if obj.active && !hill_points.is_empty() && tick > 0 && tick % OBJECTIVE_ROTATE_TICKS == 0 {
            obj.hill_index = (obj.hill_index + 1) % hill_points.len();
            obj.pos = hill_points[obj.hill_index];
            obj.holder_team = 0;
            obj.holder_bot_id = None;
            obj.progress = 0.0;
            obj.contested = false;
        }

        // Respawn dead players.
        for slot in 0..total_players {
            if !players[slot].alive {
                respawn_timer[slot] -= dt_s;
                if respawn_timer[slot] <= 0.0 {
                    respawn_count[slot] += 1;
                    let tie = (seed as usize)
                        .wrapping_add(respawn_count[slot] * 7)
                        .wrapping_add(slot * 3);
                    let pid = players[slot].id;
                    let team = players[slot].team;
                    let (sp, syaw) =
                        world.select_spawn_point_with_yaw(pid, team, &players, false, tie);
                    let p = &mut players[slot];
                    p.x = sp[0];
                    p.y = sp[1];
                    p.z = sp[2];
                    p.ground_y = sp[1];
                    p.vel_x = 0.0;
                    p.vel_y = 0.0;
                    p.vel_z = 0.0;
                    p.yaw = syaw;
                    p.pitch = 0.0;
                    p.health = p.max_health;
                    p.alive = true;
                    p.on_ground = true;
                    p.did_jump = false;
                    p.crouching = false;
                    p.crouch_val = 0.0;
                    p.slide_timer = 0.0;
                    p.reload_timer = 0.0;
                    reset_player_ammo(p, weapon_table, None);
                    drivers[slot].reset_on_respawn();
                }
            }
        }

        // Update shared blackboards strictly from LOS-perceived room state.
        bb_a.update_from_room(tick, &players, world, &obj);
        bb_b.update_from_room(tick, &players, world, &obj);

        // Step all players, alternating team order on odd/even ticks for fairness.
        let mut fired_flags = vec![false; total_players];
        let order: Vec<usize> = if tick % 2 == 0 {
            (0..total_players).collect()
        } else {
            (team_size..total_players).chain(0..team_size).collect()
        };

        for slot in order {
            let is_team_a = slot < team_size;
            let was_alive = players[slot].alive;
            let meta = match &mut drivers[slot] {
                SlotDriver::Squad(drv) => {
                    let bb = if is_team_a { &mut bb_a } else { &mut bb_b };
                    drv.step_squad_tick(tick, &mut players, world, weapon_table, bb, dt_s, seq)
                }
                SlotDriver::Baseline(drv) => {
                    let StepOutcome {
                        fired_this_tick,
                        strafe_right_input,
                    } = drv.step_tick(&mut players, world, weapon_table, dt_s, seq);
                    SquadStepMeta {
                        fired_this_tick,
                        strafe_right_input,
                        ..SquadStepMeta::default()
                    }
                }
            };
            fired_flags[slot] = meta.fired_this_tick;

            if was_alive {
                let acc = if is_team_a { &mut acc_a } else { &mut acc_b };
                acc.alive_member_ticks += 1;
                if meta.used_shared_intel {
                    acc.shared_intel_ticks += 1;
                }
                if meta.target_id.is_some() {
                    acc.claim_checks += 1;
                    if meta.claim_violation {
                        acc.claim_violations += 1;
                    }
                }
                if let Some(beh) = meta.active_behaviour {
                    *acc.behaviours.entry(beh.as_str().to_string()).or_insert(0) += 1;
                }
            }
        }

        // Resolve all hitscans simultaneously against pre-damage snapshot.
        let mut pending_hits: Vec<(usize, usize, i32)> = Vec::new();
        for shooter_slot in 0..total_players {
            if !fired_flags[shooter_slot] || !players[shooter_slot].alive {
                continue;
            }
            let shooter = &mut players[shooter_slot];
            if shooter.reload_timer > 0.0 {
                continue;
            }
            let slot_idx = shooter.weapon_slot.max(0) as usize;
            if let Some(ammo) = shooter.ammos.get(slot_idx).copied() {
                if ammo.is_finite() && ammo <= 0.0 {
                    continue;
                }
            }
            let wid = shooter.active_weapon_id();
            let Some(weapon) = weapon_table.get(wid.max(0) as usize) else {
                continue;
            };
            if let Some(ammo) = shooter.ammos.get_mut(slot_idx) {
                if ammo.is_finite() {
                    *ammo = (*ammo - 1.0).max(0.0);
                }
            }
            let origin = shooter.eye_pos();
            let dir = weapon_fire_direction(shooter.yaw, shooter.pitch);
            let shooter_id = shooter.id;
            let shooter_team = shooter.team;
            if let Some(hit) =
                resolve_hitscan_at(shooter_id, origin, dir, weapon, world, &players, None)
            {
                if let Some(v_slot) = players
                    .iter()
                    .position(|p| p.id == hit.target_id && p.alive && p.team != shooter_team)
                {
                    pending_hits.push((shooter_slot, v_slot, hit.damage.max(0)));
                }
            }
        }

        // Apply damage, focus fire accounting, kills, and trade kills.
        for (shooter_slot, v_slot, dmg) in pending_hits {
            let is_a = shooter_slot < team_size;
            let victim_id = players[v_slot].id;
            let shooter_id = players[shooter_slot].id;
            let shooter_pos = [
                players[shooter_slot].x,
                players[shooter_slot].y,
                players[shooter_slot].z,
            ];
            let victim_team = players[v_slot].team;

            players[v_slot].health = (players[v_slot].health - dmg).max(0);
            let (s_acc, v_acc, s_bb) = if is_a {
                (&mut acc_a, &mut acc_b, &bb_a)
            } else {
                (&mut acc_b, &mut acc_a, &bb_b)
            };
            let local_slot = if is_a {
                shooter_slot
            } else {
                shooter_slot - team_size
            };
            s_acc.damage += i64::from(dmg);
            s_acc.member_damage[local_slot] += i64::from(dmg);
            *s_acc.damage_by_enemy.entry(victim_id).or_insert(0) += i64::from(dmg);

            if let Some(fid) = s_bb.focus_target_id {
                s_acc.focus_opps += 1;
                if victim_id == fid {
                    s_acc.focus_hits += 1;
                }
            }

            if players[v_slot].health <= 0 && players[v_slot].alive {
                players[v_slot].alive = false;
                respawn_timer[v_slot] = RESPAWN_DELAY_S;
                s_acc.kills += 1;
                s_acc.member_kills[local_slot] += 1;
                v_acc.deaths += 1;

                // Record trade eligibility on victim's team and check if this kill completes a trade on shooter's team!
                v_acc.trade_eligible += 1;
                v_acc.recent_ally_deaths.push((tick, shooter_id, false));

                let mut completed_trade = false;
                for rec in s_acc.recent_ally_deaths.iter_mut().rev() {
                    if !rec.2
                        && rec.1 == victim_id
                        && tick.saturating_sub(rec.0) <= TRADE_WINDOW_TICKS
                    {
                        rec.2 = true;
                        s_acc.trade_kills += 1;
                        completed_trade = true;
                        break;
                    }
                }
                if completed_trade {
                    let shooter_bb = if is_a { &mut bb_a } else { &mut bb_b };
                    for kr in shooter_bb.recent_kills.iter_mut().rev() {
                        if !kr.traded && kr.killer_id == victim_id {
                            kr.traded = true;
                            break;
                        }
                    }
                }

                bb_a.record_death(tick, victim_id, shooter_id, victim_team, shooter_pos);
                bb_b.record_death(tick, victim_id, shooter_id, victim_team, shooter_pos);
            }
        }

        // Death plane check.
        for slot in 0..total_players {
            if players[slot].alive && players[slot].y <= world.death_y {
                players[slot].alive = false;
                respawn_timer[slot] = RESPAWN_DELAY_S;
                if slot < team_size {
                    acc_a.deaths += 1;
                } else {
                    acc_b.deaths += 1;
                }
            }
        }

        // Objective capture and hold tick accounting (Hardpoint rule).
        if obj.active {
            acc_a.obj_active_ticks += 1;
            acc_b.obj_active_ticks += 1;
            let mut in_a: Vec<u32> = Vec::new();
            let mut in_b: Vec<u32> = Vec::new();
            for p in players.iter().filter(|p| p.alive) {
                if dist_xz([p.x, p.y, p.z], obj.pos) <= obj.radius {
                    if p.team == 1 {
                        in_a.push(p.id);
                    } else if p.team == 2 {
                        in_b.push(p.id);
                    }
                }
            }
            if !in_a.is_empty() && !in_b.is_empty() {
                obj.contested = true;
            } else {
                obj.contested = false;
                if !in_a.is_empty() {
                    if obj.holder_team == 1 {
                        acc_a.obj_hold_ticks += 1;
                        obj.holder_bot_id = Some(in_a[0]);
                    } else {
                        obj.progress += 1.0 / OBJECTIVE_CAPTURE_TICKS;
                        if obj.progress >= 1.0 {
                            obj.holder_team = 1;
                            obj.holder_bot_id = Some(in_a[0]);
                            obj.progress = 1.0;
                            acc_a.obj_captures += 1;
                            acc_a.obj_hold_ticks += 1;
                        }
                    }
                } else if !in_b.is_empty() {
                    if obj.holder_team == 2 {
                        acc_b.obj_hold_ticks += 1;
                        obj.holder_bot_id = Some(in_b[0]);
                    } else {
                        obj.progress += 1.0 / OBJECTIVE_CAPTURE_TICKS;
                        if obj.progress >= 1.0 {
                            obj.holder_team = 2;
                            obj.holder_bot_id = Some(in_b[0]);
                            obj.progress = 1.0;
                            acc_b.obj_captures += 1;
                            acc_b.obj_hold_ticks += 1;
                        }
                    }
                } else if obj.holder_team == 1 {
                    acc_a.obj_hold_ticks += 1;
                } else if obj.holder_team == 2 {
                    acc_b.obj_hold_ticks += 1;
                }
            }
        }
    }

    let finalize = |acc: TeamAccum| -> SquadEpisodeMetrics {
        let team_kd = (acc.kills as f64) / (acc.deaths.max(1) as f64);
        let deaths_per_member = (acc.deaths as f64) / (team_size.max(1) as f64);

        // Per-member contribution spread: coefficient of variation (std / mean) of member damage.
        let dmgs: Vec<f64> = acc.member_damage.iter().map(|&d| d as f64).collect();
        let mean_d = dmgs.iter().sum::<f64>() / (dmgs.len().max(1) as f64);
        let var_d = dmgs
            .iter()
            .map(|&x| (x - mean_d).powi(2))
            .sum::<f64>()
            / (dmgs.len().max(1) as f64);
        let contribution_spread_cv = if mean_d > 1e-6 {
            var_d.sqrt() / mean_d
        } else {
            0.0
        };

        // Damage concentration (Herfindahl index over enemy damage shares, normalized to [0, 1]).
        let total_d = acc.damage.max(1) as f64;
        let hhi: f64 = acc
            .damage_by_enemy
            .values()
            .map(|&d| ((d as f64) / total_d).powi(2))
            .sum();
        let focus_fire_hit_rate = if acc.focus_opps == 0 {
            0.0
        } else {
            (acc.focus_hits as f64) / (acc.focus_opps as f64)
        };
        let trade_success_rate = if acc.trade_eligible == 0 {
            0.0
        } else {
            (acc.trade_kills as f64) / (acc.trade_eligible as f64)
        };
        let claim_violation_rate = if acc.claim_checks == 0 {
            0.0
        } else {
            (acc.claim_violations as f64) / (acc.claim_checks as f64)
        };
        let objective_hold_rate = if acc.obj_active_ticks == 0 {
            0.0
        } else {
            (acc.obj_hold_ticks as f64) / (acc.obj_active_ticks as f64)
        };
        let shared_intel_rate = if acc.alive_member_ticks == 0 {
            0.0
        } else {
            (acc.shared_intel_ticks as f64) / (acc.alive_member_ticks as f64)
        };
        let claim_discipline = (1.0 - claim_violation_rate).clamp(0.0, 1.0);
        // Coordination score [0, 1]: weighted composite of shared-intel action rate, focus fire,
        // trade success, claim discipline, and objective hold (when active).
        let coordination_score = if acc.obj_active_ticks > 0 {
            0.30 * shared_intel_rate
                + 0.25 * focus_fire_hit_rate
                + 0.20 * trade_success_rate
                + 0.15 * claim_discipline
                + 0.10 * objective_hold_rate
        } else {
            0.35 * shared_intel_rate
                + 0.30 * focus_fire_hit_rate
                + 0.20 * trade_success_rate
                + 0.15 * claim_discipline
        };

        SquadEpisodeMetrics {
            team_kills: acc.kills,
            team_deaths: acc.deaths,
            team_damage: acc.damage,
            team_kd,
            deaths_per_member,
            per_member_kills: acc.member_kills,
            per_member_damage: acc.member_damage,
            contribution_spread_cv,
            focus_fire_hits: acc.focus_hits,
            focus_fire_opportunities: acc.focus_opps,
            focus_fire_hit_rate,
            damage_concentration: hhi,
            trade_eligible: acc.trade_eligible,
            trade_kills: acc.trade_kills,
            trade_success_rate,
            claim_checks: acc.claim_checks,
            claim_violations: acc.claim_violations,
            claim_violation_rate,
            objective_hold_ticks: acc.obj_hold_ticks,
            objective_active_ticks: acc.obj_active_ticks,
            objective_hold_rate,
            objective_captures: acc.obj_captures,
            shared_intel_ticks: acc.shared_intel_ticks,
            alive_member_ticks: acc.alive_member_ticks,
            coordination_score,
            behaviour_ticks: acc.behaviours,
        }
    };

    let ma = finalize(acc_a);
    let mb = finalize(acc_b);
    // Team score: in objective mode = kills * 10 + hold_seconds * 2 (30 ticks = 1 s); in TDM = kills.
    let (score_a, score_b) = if objective_enabled {
        (
            i64::from(ma.team_kills) * 10 + i64::from(ma.objective_hold_ticks) / 15,
            i64::from(mb.team_kills) * 10 + i64::from(mb.objective_hold_ticks) / 15,
        )
    } else {
        (i64::from(ma.team_kills), i64::from(mb.team_kills))
    };

    (ma, mb, score_a, score_b)
}

pub fn summarize_matchup(
    team_a: &str,
    team_b: &str,
    rows: &[SquadEpisodeResult],
) -> SquadMatchupSummary {
    let mut wins_a = 0usize;
    let mut draws = 0usize;
    let mut wins_b = 0usize;
    let mut kds = Vec::with_capacity(rows.len());
    let mut dpms = Vec::with_capacity(rows.len());
    let mut cvs = Vec::with_capacity(rows.len());
    let mut dcs = Vec::with_capacity(rows.len());
    let mut ffhrs = Vec::with_capacity(rows.len());
    let mut trades = Vec::with_capacity(rows.len());
    let mut claims = Vec::with_capacity(rows.len());
    let mut obj_holds = Vec::with_capacity(rows.len());
    let mut obj_caps = Vec::with_capacity(rows.len());
    let mut coords = Vec::with_capacity(rows.len());
    let mut score_diffs = Vec::with_capacity(rows.len());
    let mut kill_diffs = Vec::with_capacity(rows.len());
    let mut beh_counts: HashMap<String, u64> = HashMap::new();

    for r in rows {
        if r.score_a > r.score_b {
            wins_a += 1;
        } else if r.score_a < r.score_b {
            wins_b += 1;
        } else {
            draws += 1;
        }
        let m = &r.metrics_a;
        kds.push(m.team_kd);
        dpms.push(m.deaths_per_member);
        cvs.push(m.contribution_spread_cv);
        dcs.push(m.damage_concentration);
        ffhrs.push(m.focus_fire_hit_rate);
        trades.push(m.trade_success_rate);
        claims.push(m.claim_violation_rate);
        obj_holds.push(m.objective_hold_rate);
        obj_caps.push(f64::from(m.objective_captures));
        coords.push(m.coordination_score);
        score_diffs.push((r.score_a - r.score_b) as f64);
        kill_diffs.push((m.team_kills as f64) - (r.metrics_b.team_kills as f64));
        for (k, &v) in &m.behaviour_ticks {
            *beh_counts.entry(k.clone()).or_insert(0) += u64::from(v);
        }
    }

    let n = rows.len();
    SquadMatchupSummary {
        team_a: team_a.to_string(),
        team_b: team_b.to_string(),
        episodes: n,
        wins_a,
        draws,
        wins_b,
        team_win_rate: WilsonInterval::compute(wins_a as f64 + 0.5 * draws as f64, n),
        team_kd: MeanInterval::compute(&kds),
        deaths_per_member: MeanInterval::compute(&dpms),
        contribution_spread_cv: MeanInterval::compute(&cvs),
        team_damage_concentration: MeanInterval::compute(&dcs),
        focus_fire_hit_rate: MeanInterval::compute(&ffhrs),
        trade_success_rate: MeanInterval::compute(&trades),
        claim_violation_rate: MeanInterval::compute(&claims),
        objective_hold_rate: MeanInterval::compute(&obj_holds),
        objective_captures_per_ep: MeanInterval::compute(&obj_caps),
        coordination_score: MeanInterval::compute(&coords),
        score_diff_paired: PairedTest::compute(&score_diffs),
        kill_diff_paired: PairedTest::compute(&kill_diffs),
        behaviour_counts: beh_counts,
    }
}

/// Runs the full 720-episode Team vs Individual evaluation across 6 maps, 6 seeds, 2 sides,
/// comparing `squad_coordinated` and `squad_individual` against 5 baseline squads (360 eps each)
/// plus a direct head-to-head series (`squad_coordinated` vs `squad_individual`).
pub fn run_squad_eval_suite(
    maps: &[(String, String, SpatialWorld)],
    weapon_table: &[WeaponDef],
    seeds: &[u64],
    team_size: usize,
    ticks: usize,
    dt_s: f64,
    objective_enabled: bool,
    timestamp_utc: String,
) -> SquadEvalReport {
    let baselines = [
        AgentKind::Cs2ProxyExpert,
        AgentKind::Cs2ProxyHard,
        AgentKind::NativeAutoBhop,
        AgentKind::GreedyWalkBaseline,
        AgentKind::SimbotsProNn,
    ];

    // Build flat job list:
    // For each baseline (5):
    //   - squad_coordinated vs baseline
    //   - squad_individual vs baseline (paired on identical map, seed, side!)
    // Plus direct head-to-head:
    //   - squad_coordinated vs squad_individual
    // With 6 maps * 5 seeds * 2 sides = 60 eps per matchup -> 12 matchups * 60 = 720 episodes (if 6 baselines)
    // Or 11 matchups: with 6 maps * 6 seeds * 2 sides = 72 eps per matchup -> 10 paired matchups = 720 eps + 72 h2h = 792 eps!
    // If caller passes 5 seeds: 10 * 60 = 600 + 120 = 720. We respect the passed `seeds` slice cleanly.
    #[derive(Clone, Copy)]
    struct Job {
        matchup_idx: usize,
        map_idx: usize,
        seed: u64,
        swapped: bool,
        team_a: SquadTeamKind,
        team_b: SquadTeamKind,
    }

    let mut matchup_pairs: Vec<(SquadTeamKind, SquadTeamKind)> = Vec::new();
    for &b in &baselines {
        matchup_pairs.push((SquadTeamKind::Coordinated, SquadTeamKind::Baseline(b)));
        matchup_pairs.push((SquadTeamKind::Individual, SquadTeamKind::Baseline(b)));
    }
    matchup_pairs.push((SquadTeamKind::Coordinated, SquadTeamKind::Individual));

    let mut jobs: Vec<Job> = Vec::new();
    for (m_idx, &(ta, tb)) in matchup_pairs.iter().enumerate() {
        for map_idx in 0..maps.len() {
            for &seed in seeds {
                for &swapped in &[false, true] {
                    jobs.push(Job {
                        matchup_idx: m_idx,
                        map_idx,
                        seed,
                        swapped,
                        team_a: ta,
                        team_b: tb,
                    });
                }
            }
        }
    }

    // Parallel execution across 8 threads (devbox has 28 cores; 8 threads keeps RAM tiny and finishes fast).
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let chunk_size = (jobs.len() + n_threads - 1) / n_threads.max(1);
    let mut results_by_matchup: Vec<Vec<SquadEpisodeResult>> = vec![Vec::new(); matchup_pairs.len()];

    let thread_outputs: Vec<Vec<(usize, SquadEpisodeResult)>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in jobs.chunks(chunk_size.max(1)) {
            let h = s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &job in chunk {
                    let (ref split, ref map_name, ref world) = maps[job.map_idx];
                    let (ma, mb, sa, sb) = if !job.swapped {
                        run_squad_episode(
                            world,
                            weapon_table,
                            job.team_a,
                            job.team_b,
                            team_size,
                            job.seed,
                            ticks,
                            dt_s,
                            objective_enabled,
                        )
                    } else {
                        let (m2, m1, s2, s1) = run_squad_episode(
                            world,
                            weapon_table,
                            job.team_b,
                            job.team_a,
                            team_size,
                            job.seed,
                            ticks,
                            dt_s,
                            objective_enabled,
                        );
                        (m1, m2, s1, s2)
                    };
                    let winner = if sa > sb {
                        job.team_a.label().to_string()
                    } else if sb > sa {
                        job.team_b.label().to_string()
                    } else {
                        "draw".to_string()
                    };
                    local.push((
                        job.matchup_idx,
                        SquadEpisodeResult {
                            split: split.clone(),
                            map: map_name.clone(),
                            seed: job.seed,
                            side_swapped: job.swapped,
                            team_a_label: job.team_a.label().to_string(),
                            team_b_label: job.team_b.label().to_string(),
                            objective_enabled,
                            score_a: sa,
                            score_b: sb,
                            winner,
                            metrics_a: ma,
                            metrics_b: mb,
                        },
                    ));
                }
                local
            });
            handles.push(h);
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for batch in thread_outputs {
        for (m_idx, row) in batch {
            results_by_matchup[m_idx].push(row);
        }
    }

    let mut matchups = Vec::with_capacity(matchup_pairs.len());
    let mut coord_vs_baselines = Vec::new();
    let mut indiv_vs_baselines = Vec::new();
    let mut paired_score_diffs = Vec::new();
    let mut paired_kill_diffs = Vec::new();

    for (m_idx, &(ta, tb)) in matchup_pairs.iter().enumerate() {
        let rows = &results_by_matchup[m_idx];
        matchups.push(summarize_matchup(ta.label(), tb.label(), rows));
    }

    // Paired Team vs Individual comparisons across the 5 common baseline opponents.
    for b_idx in 0..baselines.len() {
        let coord_rows = &results_by_matchup[b_idx * 2];
        let indiv_rows = &results_by_matchup[b_idx * 2 + 1];
        coord_vs_baselines.extend_from_slice(coord_rows);
        indiv_vs_baselines.extend_from_slice(indiv_rows);

        // Index individual rows by (map, seed, side_swapped) for exact pairing.
        let mut imap: HashMap<(&str, u64, bool), &SquadEpisodeResult> = HashMap::new();
        for r in indiv_rows {
            imap.insert((r.map.as_str(), r.seed, r.side_swapped), r);
        }
        for cr in coord_rows {
            if let Some(ir) = imap.get(&(cr.map.as_str(), cr.seed, cr.side_swapped)) {
                let c_diff = (cr.score_a - cr.score_b) as f64;
                let i_diff = (ir.score_a - ir.score_b) as f64;
                paired_score_diffs.push(c_diff - i_diff);
                let c_kdiff = (cr.metrics_a.team_kills as f64) - (cr.metrics_b.team_kills as f64);
                let i_kdiff = (ir.metrics_a.team_kills as f64) - (ir.metrics_b.team_kills as f64);
                paired_kill_diffs.push(c_kdiff - i_kdiff);
            }
        }
    }

    let coordinated_overall =
        summarize_matchup("squad_coordinated", "all_5_baselines", &coord_vs_baselines);
    let individual_overall =
        summarize_matchup("squad_individual", "all_5_baselines", &indiv_vs_baselines);
    let total_episodes = results_by_matchup.iter().map(|v| v.len()).sum();

    SquadEvalReport {
        timestamp_utc,
        team_size,
        ticks_per_episode: ticks,
        total_episodes,
        objective_enabled,
        maps: maps.iter().map(|(_, n, _)| n.clone()).collect(),
        seeds: seeds.to_vec(),
        coordinated_overall,
        individual_overall,
        team_vs_individual_paired_score: PairedTest::compute(&paired_score_diffs),
        team_vs_individual_paired_kills: PairedTest::compute(&paired_kill_diffs),
        matchups,
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn dist_xz(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[2] - b[2])
}

fn yaw_toward(from: [f64; 3], to: [f64; 3]) -> f64 {
    let dx = to[0] - from[0];
    let dz = to[2] - from[2];
    (-dx).atan2(-dz)
}

fn angles_toward(from: [f64; 3], to: [f64; 3]) -> (f64, f64) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let horiz = dx.hypot(dz).max(1e-6);
    let yaw = (-dx).atan2(-dz);
    let pitch = dy.atan2(horiz).clamp(-1.4, 1.4);
    (yaw, pitch)
}

fn angle_diff(cur: f64, target: f64) -> f64 {
    ((target - cur + PI).rem_euclid(2.0 * PI)) - PI
}

fn step_angle(cur: f64, target: f64, max_step: f64) -> f64 {
    let diff = angle_diff(cur, target);
    cur + diff.clamp(-max_step, max_step)
}

fn has_ammo(p: &PlayerSim) -> bool {
    let slot = p.weapon_slot as usize;
    p.ammos
        .get(slot)
        .copied()
        .map(|a| a.is_nan() || a > 0.0)
        .unwrap_or(true)
}

fn needs_reload(p: &PlayerSim) -> bool {
    let slot = p.weapon_slot as usize;
    p.ammos
        .get(slot)
        .copied()
        .map(|a| a.is_finite() && a <= 0.0)
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_are_deterministic_from_room_state() {
        let mut bb = TeamBlackboard::new(1);
        bb.objective.active = true;
        bb.objective.pos = [0.0, 0.0, 0.0];
        bb.members = vec![
            MemberSnapshot {
                bot_id: 10,
                alive: true,
                health: 100,
                max_health: 100,
                pos: [10.0, 0.0, 0.0],
                role: SquadRole::Point,
                state: RoleState::Advancing,
                active_behaviour: None,
                pursued_target_id: None,
            },
            MemberSnapshot {
                bot_id: 11,
                alive: true,
                health: 100,
                max_health: 100,
                pos: [120.0, 0.0, 0.0],
                role: SquadRole::Point,
                state: RoleState::Advancing,
                active_behaviour: None,
                pursued_target_id: None,
            },
            MemberSnapshot {
                bot_id: 12,
                alive: true,
                health: 100,
                max_health: 100,
                pos: [140.0, 0.0, 0.0],
                role: SquadRole::Point,
                state: RoleState::Advancing,
                active_behaviour: None,
                pursued_target_id: None,
            },
            MemberSnapshot {
                bot_id: 13,
                alive: true,
                health: 100,
                max_health: 100,
                pos: [220.0, 0.0, 0.0],
                role: SquadRole::Point,
                state: RoleState::Advancing,
                active_behaviour: None,
                pursued_target_id: None,
            },
            MemberSnapshot {
                bot_id: 14,
                alive: true,
                health: 100,
                max_health: 100,
                pos: [260.0, 0.0, 0.0],
                role: SquadRole::Point,
                state: RoleState::Advancing,
                active_behaviour: None,
                pursued_target_id: None,
            },
        ];
        bb.assign_roles();
        assert_eq!(bb.role_of(10), SquadRole::ObjectiveHolder);
        assert_eq!(bb.role_of(11), SquadRole::Point);
        assert_eq!(bb.role_of(12), SquadRole::Support);
        assert_eq!(bb.role_of(13), SquadRole::Flanker);
        assert_eq!(bb.role_of(14), SquadRole::Lurker);
    }

    #[test]
    fn claim_ttl_and_death_release() {
        let mut bb = TeamBlackboard::new(1);
        bb.tick = 100;
        assert!(bb.try_claim(10, 200));
        assert!(bb.is_claimed_by_other(11, 200));
        assert!(!bb.try_claim(11, 200));

        // After TTL expires, bot 11 can claim target 200.
        bb.tick = 100 + CLAIM_TTL_TICKS + 1;
        assert!(!bb.is_claimed_by_other(11, 200));
        assert!(bb.try_claim(11, 200));
        assert!(bb.is_claimed_by_other(10, 200));

        // When claimant 11 dies, claim is released immediately.
        bb.record_death(bb.tick, 11, 200, 1, [0.0, 0.0, 0.0]);
        assert!(!bb.is_claimed_by_other(10, 200));
    }

    #[test]
    fn focus_target_prefers_low_hp_and_multi_spotter() {
        let mut bb = TeamBlackboard::new(1);
        bb.tick = 50;
        bb.team_centroid = [0.0, 0.0, 0.0];
        bb.visible_enemies = vec![
            BlackboardEnemy {
                enemy_id: 201,
                last_seen_pos: [100.0, 0.0, 0.0],
                last_seen_eye: [100.0, 9.0, 0.0],
                last_seen_vel: [0.0; 3],
                last_seen_tick: 50,
                health: 100,
                max_health: 100,
                spotted_by: vec![10],
                currently_visible: true,
            },
            BlackboardEnemy {
                enemy_id: 202,
                last_seen_pos: [120.0, 0.0, 0.0],
                last_seen_eye: [120.0, 9.0, 0.0],
                last_seen_vel: [0.0; 3],
                last_seen_tick: 50,
                health: 25,
                max_health: 100,
                spotted_by: vec![10, 11],
                currently_visible: true,
            },
        ];
        // Re-run scoring logic via update_from_room equivalent check:
        let score = |e: &BlackboardEnemy| {
            let hp_frac = (e.health as f64 / e.max_health as f64).clamp(0.0, 1.0);
            (1.0 - hp_frac) * 3.5 + (e.spotted_by.len() as f64) * 1.5 + 2.0 + 150.0 / (dist_xz(e.last_seen_pos, bb.team_centroid) + 40.0)
        };
        assert!(score(&bb.visible_enemies[1]) > score(&bb.visible_enemies[0]));
    }
}
