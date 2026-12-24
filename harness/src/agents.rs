use kr_console::bhop::{BhopConfig, BhopController, BhopFrameInput, BhopGate, BhopTriggerMode};
use kr_server::sim::{
    blocked_horizontally, proc_inputs_step, set_player_loadout, PlayerInputStep, PlayerSim,
    SpatialWorld, WeaponDef, CLIMB_HEIGHT,
};
use kr_server::simbots::{
    air_strafe_inputs, find_nav_path, has_line_of_sight, spawn_single_bot,
    step_simulated_players_with_flags, BotControlFlags, BotSkillTier, SimAgent,
};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AgentKind {
    SimbotsProNn,
    SimbotsCasualNn,
    NativeAutoBhop,
    GreedyWalkBaseline,
    Cs2ProxyHard,
    Cs2ProxyExpert,
}

impl AgentKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SimbotsProNn => "simbots_pro_nn",
            Self::SimbotsCasualNn => "simbots_casual_nn",
            Self::NativeAutoBhop => "native_autobhop",
            Self::GreedyWalkBaseline => "greedy_walk_baseline",
            Self::Cs2ProxyHard => "cs2_proxy_hard",
            Self::Cs2ProxyExpert => "cs2_proxy_expert",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "simbots_pro_nn" => Some(Self::SimbotsProNn),
            "simbots_casual_nn" => Some(Self::SimbotsCasualNn),
            "native_autobhop" => Some(Self::NativeAutoBhop),
            "greedy_walk_baseline" => Some(Self::GreedyWalkBaseline),
            "cs2_proxy_hard" => Some(Self::Cs2ProxyHard),
            "cs2_proxy_expert" => Some(Self::Cs2ProxyExpert),
            _ => None,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::SimbotsProNn => "kr-server::simbots Pro tier + BotPolicyNet (48->128->64->14 MLP)",
            Self::SimbotsCasualNn => "kr-server::simbots Casual tier (0.06-0.20s dwell, 35% missed slide) + BotPolicyNet",
            Self::NativeAutoBhop => "kr-console::bhop::BhopController (HoldToHop) + navgraph + air-strafe + hitscan",
            Self::GreedyWalkBaseline => "Greedy nav/LOS baseline (single-jump obstacle only, zero bhop/slidehop)",
            Self::Cs2ProxyHard => "CS2-behaviour proxy (Option B, NOT Valve CS2): botprofile.db Hard template (Skill=80, ReactionTime=0.25s, AttackDelay=0.12s, AimFocusInitial=3.0deg, AimFocusDecay=0.25/s, OffsetScale=0.16, Interval=0.25s, ADAD counter-strafe, 4-round burst, zero bhop)",
            Self::Cs2ProxyExpert => "CS2-behaviour proxy (Option B, NOT Valve CS2): botprofile.db Expert template (Skill=95, ReactionTime=0.05s, AttackDelay=0.02s, AimFocusInitial=0.5deg, AimFocusDecay=0.20/s, OffsetScale=0.05, Interval=0.05s, ADAD counter-strafe, 3-round burst, zero bhop)",
        }
    }
}

pub struct StepOutcome {
    pub fired_this_tick: bool,
    pub strafe_right_input: f64,
}

#[allow(dead_code)]
pub trait BotDriver {
    fn kind(&self) -> AgentKind;
    fn player_id(&self) -> u32;
    fn reset_on_respawn(&mut self);
    fn step_tick(
        &mut self,
        players: &mut Vec<PlayerSim>,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        dt: f64,
        seq: u32,
    ) -> StepOutcome;
}

/// Wrapper driving the real `kr-server::simbots` agent (`spawn_single_bot` + `step_simulated_players_with_flags`).
pub struct SimbotsDriver {
    #[allow(dead_code)]
    kind: AgentKind,
    agent: SimAgent,
    flags: BotControlFlags,
}

impl SimbotsDriver {
    pub fn spawn(
        kind: AgentKind,
        tier: BotSkillTier,
        id: u32,
        team: u8,
        class_index: u8,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        existing: &[PlayerSim],
    ) -> (PlayerSim, Self) {
        let (player, mut agent) =
            spawn_single_bot(id, team, class_index, world, weapon_table, existing);
        agent.set_skill_tier(tier);
        (
            player,
            Self {
                kind,
                agent,
                flags: BotControlFlags::default(),
            },
        )
    }
}

impl BotDriver for SimbotsDriver {
    fn kind(&self) -> AgentKind {
        self.kind
    }

    fn player_id(&self) -> u32 {
        self.agent.player_id
    }

    fn reset_on_respawn(&mut self) {
        self.agent.fired_last_tick = false;
    }

    fn step_tick(
        &mut self,
        players: &mut Vec<PlayerSim>,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        dt: f64,
        _seq: u32,
    ) -> StepOutcome {
        let prev_yaw = players
            .iter()
            .find(|p| p.id == self.agent.player_id)
            .map(|p| p.yaw)
            .unwrap_or(0.0);

        step_simulated_players_with_flags(
            std::slice::from_mut(&mut self.agent),
            players,
            world,
            weapon_table,
            dt,
            &self.flags,
        );

        let cur_yaw = players
            .iter()
            .find(|p| p.id == self.agent.player_id)
            .map(|p| p.yaw)
            .unwrap_or(prev_yaw);
        let yaw_delta = ((cur_yaw - prev_yaw + PI).rem_euclid(2.0 * PI)) - PI;
        let strafe_sign = if yaw_delta > 0.002 {
            -1.0
        } else if yaw_delta < -0.002 {
            1.0
        } else {
            0.0
        };

        StepOutcome {
            fired_this_tick: self.agent.fired_last_tick,
            strafe_right_input: strafe_sign,
        }
    }
}

/// Real agent driven by `kr_console::bhop::BhopController` (`HoldToHop`, `preserve_strafe: true`).
pub struct NativeAutoBhopDriver {
    player_id: u32,
    bhop: BhopController,
    path: Vec<[f64; 3]>,
    path_idx: usize,
    path_refresh_s: f64,
    fire_cooldown_s: f64,
    rng: u64,
    roam_goal: Option<[f64; 3]>,
}

impl NativeAutoBhopDriver {
    pub fn spawn(
        id: u32,
        team: u8,
        class_index: u8,
        seed: u64,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        existing: &[PlayerSim],
    ) -> (PlayerSim, Self) {
        let tie_pick = (seed as usize).wrapping_add(id as usize);
        let (spawn, spawn_yaw) =
            world.select_spawn_point_with_yaw(id, team, existing, false, tie_pick);
        let mut player = PlayerSim::new_with_yaw(
            id,
            format!("native_bhop_{id}"),
            team,
            spawn,
            spawn_yaw,
        );
        set_player_loadout(&mut player, weapon_table, None, false, i64::from(class_index), &[Some(1)]);
        player.class_index = i64::from(class_index);

        let bhop = BhopController::new(BhopConfig {
            enabled: true,
            mode: BhopTriggerMode::HoldToHop,
            preserve_strafe: true,
            ..BhopConfig::default()
        });

        (
            player,
            Self {
                player_id: id,
                bhop,
                path: Vec::new(),
                path_idx: 0,
                path_refresh_s: 0.0,
                fire_cooldown_s: 0.0,
                rng: seed ^ 0x9E37_79B9_7F4A_7C15 ^ (u64::from(id) << 17),
                roam_goal: None,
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
}

impl BotDriver for NativeAutoBhopDriver {
    fn kind(&self) -> AgentKind {
        AgentKind::NativeAutoBhop
    }

    fn player_id(&self) -> u32 {
        self.player_id
    }

    fn reset_on_respawn(&mut self) {
        self.bhop.reset();
        self.path.clear();
        self.path_idx = 0;
        self.path_refresh_s = 0.0;
        self.roam_goal = None;
    }

    fn step_tick(
        &mut self,
        players: &mut Vec<PlayerSim>,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        dt: f64,
        seq: u32,
    ) -> StepOutcome {
        let Some(idx) = players.iter().position(|p| p.id == self.player_id) else {
            return StepOutcome {
                fired_this_tick: false,
                strafe_right_input: 0.0,
            };
        };
        if !players[idx].alive {
            self.bhop.reset();
            return StepOutcome {
                fired_this_tick: false,
                strafe_right_input: 0.0,
            };
        }

        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);
        self.path_refresh_s = (self.path_refresh_s - dt).max(0.0);

        let self_pos = [players[idx].x, players[idx].y, players[idx].z];
        let self_eye = players[idx].eye_pos();
        let my_team = players[idx].team;

        let enemy = find_nearest_enemy(self.player_id, my_team, self_pos, players);
        let goal = if let Some((epos, _)) = enemy {
            epos
        } else {
            if self.roam_goal.is_none() || dist_xz(self_pos, self.roam_goal.unwrap()) < 18.0 {
                if !world.spawns.is_empty() {
                    let pick = (self.next_rand() * (world.spawns.len() as f64)) as usize;
                    self.roam_goal = Some(world.spawns[pick.min(world.spawns.len() - 1)]);
                }
            }
            self.roam_goal.unwrap_or(self_pos)
        };

        if self.path_refresh_s <= 0.0 || self.path_idx >= self.path.len() {
            self.path = find_nav_path(world, self_pos, goal);
            self.path_idx = 0;
            self.path_refresh_s = 0.75;
        }
        while self.path_idx < self.path.len() && dist_xz(self_pos, self.path[self.path_idx]) < 14.0 {
            self.path_idx += 1;
        }
        let move_target = self.path.get(self.path_idx).copied().unwrap_or(goal);

        let desired_move_yaw = yaw_toward(self_pos, move_target);
        let (aim_yaw, aim_pitch, has_los) = if let Some((_epos, eeye)) = enemy {
            let los = has_line_of_sight(world, self_eye, eeye);
            if los {
                let (ay, ap) = angles_toward(self_eye, eeye);
                (ay, ap, true)
            } else {
                (desired_move_yaw, 0.0, false)
            }
        } else {
            (desired_move_yaw, 0.0, false)
        };

        let cur_yaw = players[idx].yaw;
        let cur_pitch = players[idx].pitch;
        let new_yaw = step_angle(cur_yaw, aim_yaw, 6.4 * dt);
        let new_pitch = step_angle(cur_pitch, aim_pitch, 4.8 * dt);

        // Air-strafe direction from real simbots helper, fed through real kr_console::bhop::BhopController.
        let (fwd, strafe_raw) = if !players[idx].on_ground {
            air_strafe_inputs(new_yaw, desired_move_yaw)
        } else {
            (1.0, 0.0)
        };
        let move_left = strafe_raw < -0.2;
        let move_right = strafe_raw > 0.2;

        let bhop_out = self.bhop.step(&BhopFrameInput {
            grounded: players[idx].on_ground,
            jump_held: true,
            jump_pressed: false,
            move_left,
            move_right,
            forward: fwd as f32,
            gate: BhopGate {
                alive: true,
                in_menu: false,
                spectating: false,
                in_cutscene: false,
            },
        });

        // Crouch while descending to trigger slide on landing, release on jump frame.
        let hspeed = players[idx].vel_x.hypot(players[idx].vel_z);
        let crouch = !players[idx].on_ground && players[idx].vel_y < -8.0 && hspeed > 45.0;

        let step = PlayerInputStep {
            seq,
            forward: fwd as f32,
            right: bhop_out.right,
            yaw: new_yaw as f32,
            pitch: new_pitch as f32,
            scope: false,
            jump: bhop_out.jump,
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
        let can_fire = has_los
            && self.fire_cooldown_s <= 0.0
            && yaw_err < 0.25
            && players[idx].reload_timer <= 0.0
            && has_ammo(&players[idx]);
        if can_fire {
            let wid = players[idx].active_weapon_id();
            if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                self.fire_cooldown_s = w.fire_cooldown_s + 0.04;
            } else {
                self.fire_cooldown_s = 0.14;
            }
        }

        StepOutcome {
            fired_this_tick: can_fire,
            strafe_right_input: f64::from(bhop_out.right),
        }
    }
}

/// Simple greedy baseline: walks toward enemy/waypoint, single-jumps obstacles, never bhops/slidehops.
pub struct GreedyWalkDriver {
    player_id: u32,
    path: Vec<[f64; 3]>,
    path_idx: usize,
    path_refresh_s: f64,
    fire_cooldown_s: f64,
    obstacle_jump_cooldown_s: f64,
    rng: u64,
    roam_goal: Option<[f64; 3]>,
}

impl GreedyWalkDriver {
    pub fn spawn(
        id: u32,
        team: u8,
        class_index: u8,
        seed: u64,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        existing: &[PlayerSim],
    ) -> (PlayerSim, Self) {
        let tie_pick = (seed as usize).wrapping_add(id as usize);
        let (spawn, spawn_yaw) =
            world.select_spawn_point_with_yaw(id, team, existing, false, tie_pick);
        let mut player = PlayerSim::new_with_yaw(
            id,
            format!("greedy_walk_{id}"),
            team,
            spawn,
            spawn_yaw,
        );
        set_player_loadout(&mut player, weapon_table, None, false, i64::from(class_index), &[Some(1)]);
        player.class_index = i64::from(class_index);

        (
            player,
            Self {
                player_id: id,
                path: Vec::new(),
                path_idx: 0,
                path_refresh_s: 0.0,
                fire_cooldown_s: 0.0,
                obstacle_jump_cooldown_s: 0.0,
                rng: seed ^ 0xD1B5_4A32_D192_ED03 ^ (u64::from(id) << 11),
                roam_goal: None,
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
}

impl BotDriver for GreedyWalkDriver {
    fn kind(&self) -> AgentKind {
        AgentKind::GreedyWalkBaseline
    }

    fn player_id(&self) -> u32 {
        self.player_id
    }

    fn reset_on_respawn(&mut self) {
        self.path.clear();
        self.path_idx = 0;
        self.path_refresh_s = 0.0;
        self.roam_goal = None;
    }

    fn step_tick(
        &mut self,
        players: &mut Vec<PlayerSim>,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        dt: f64,
        seq: u32,
    ) -> StepOutcome {
        let Some(idx) = players.iter().position(|p| p.id == self.player_id) else {
            return StepOutcome {
                fired_this_tick: false,
                strafe_right_input: 0.0,
            };
        };
        if !players[idx].alive {
            return StepOutcome {
                fired_this_tick: false,
                strafe_right_input: 0.0,
            };
        }

        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);
        self.path_refresh_s = (self.path_refresh_s - dt).max(0.0);

        let self_pos = [players[idx].x, players[idx].y, players[idx].z];
        let self_eye = players[idx].eye_pos();
        let my_team = players[idx].team;

        let enemy = find_nearest_enemy(self.player_id, my_team, self_pos, players);
        let goal = if let Some((epos, _)) = enemy {
            epos
        } else {
            if self.roam_goal.is_none() || dist_xz(self_pos, self.roam_goal.unwrap()) < 18.0 {
                if !world.spawns.is_empty() {
                    let pick = (self.next_rand() * (world.spawns.len() as f64)) as usize;
                    self.roam_goal = Some(world.spawns[pick.min(world.spawns.len() - 1)]);
                }
            }
            self.roam_goal.unwrap_or(self_pos)
        };

        if self.path_refresh_s <= 0.0 || self.path_idx >= self.path.len() {
            self.path = find_nav_path(world, self_pos, goal);
            self.path_idx = 0;
            self.path_refresh_s = 1.0;
        }
        while self.path_idx < self.path.len() && dist_xz(self_pos, self.path[self.path_idx]) < 14.0 {
            self.path_idx += 1;
        }
        let move_target = self.path.get(self.path_idx).copied().unwrap_or(goal);
        let desired_move_yaw = yaw_toward(self_pos, move_target);

        let (aim_yaw, aim_pitch, has_los) = if let Some((_, eeye)) = enemy {
            let los = has_line_of_sight(world, self_eye, eeye);
            if los {
                let (ay, ap) = angles_toward(self_eye, eeye);
                (ay, ap, true)
            } else {
                (desired_move_yaw, 0.0, false)
            }
        } else {
            (desired_move_yaw, 0.0, false)
        };

        let new_yaw = step_angle(players[idx].yaw, aim_yaw, 4.5 * dt);
        let new_pitch = step_angle(players[idx].pitch, aim_pitch, 3.8 * dt);

        // Only single-jump when blocked horizontally out of combat, with a 0.6 s cooldown.
        self.obstacle_jump_cooldown_s = (self.obstacle_jump_cooldown_s - dt).max(0.0);
        let (sy, cy) = new_yaw.sin_cos();
        let probe_x = players[idx].x - sy * 5.0;
        let probe_z = players[idx].z - cy * 5.0;
        let obstacle_ahead =
            blocked_horizontally(world, &mut players[idx], probe_x, probe_z, CLIMB_HEIGHT);
        let jump = !has_los
            && self.obstacle_jump_cooldown_s <= 0.0
            && players[idx].on_ground
            && obstacle_ahead
            && !players[idx].did_jump;
        if jump {
            self.obstacle_jump_cooldown_s = 0.6;
        }

        let step = PlayerInputStep {
            seq,
            forward: 1.0,
            right: 0.0,
            yaw: new_yaw as f32,
            pitch: new_pitch as f32,
            scope: false,
            jump,
            crouch: false,
            reload: needs_reload(&players[idx]),
            scroll: 0,
            weapon_slot: Some(0),
            slowdown: 0.0,
            reset: 0,
            interact: false,
        };
        proc_inputs_step(&mut players[idx], &step, world, weapon_table, dt);

        let yaw_err = angle_diff(new_yaw, aim_yaw).abs();
        let can_fire = has_los
            && self.fire_cooldown_s <= 0.0
            && yaw_err < 0.22
            && players[idx].reload_timer <= 0.0
            && has_ammo(&players[idx]);
        if can_fire {
            let wid = players[idx].active_weapon_id();
            if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                self.fire_cooldown_s = w.fire_cooldown_s + 0.08;
            } else {
                self.fire_cooldown_s = 0.18;
            }
        }

        StepOutcome {
            fired_this_tick: can_fire,
            strafe_right_input: 0.0,
        }
    }
}

/// Option B CS2-behaviour proxy grounded in documented Source/CS2 botprofile.db parameters.
/// NOT Valve's actual CS2 bot binary; runs inside KrunkRust's 30 Hz physics and weapon table.
#[derive(Debug, Clone, Copy)]
struct Cs2Profile {
    reaction_time_s: f64,
    attack_delay_s: f64,
    aim_focus_initial_deg: f64,
    aim_focus_decay_per_s: f64,
    aim_focus_offset_scale: f64,
    aim_focus_interval_s: f64,
    max_turn_rate_rad_s: f64,
    burst_max_shots: u32,
    burst_reset_s: f64,
    strafe_switch_s: f64,
    weapon_class_index: i64,
}

impl Cs2Profile {
    fn hard() -> Self {
        Self {
            reaction_time_s: 0.25,
            attack_delay_s: 0.12,
            aim_focus_initial_deg: 3.0,
            aim_focus_decay_per_s: 0.25,
            aim_focus_offset_scale: 0.16,
            aim_focus_interval_s: 0.25,
            max_turn_rate_rad_s: 5.5,
            burst_max_shots: 4,
            burst_reset_s: 0.26,
            strafe_switch_s: 0.55,
            weapon_class_index: 0, // Triggerman (AK analogue)
        }
    }

    fn expert() -> Self {
        Self {
            reaction_time_s: 0.05,
            attack_delay_s: 0.02,
            aim_focus_initial_deg: 0.5,
            aim_focus_decay_per_s: 0.20,
            aim_focus_offset_scale: 0.05,
            aim_focus_interval_s: 0.05,
            max_turn_rate_rad_s: 9.5,
            burst_max_shots: 3,
            burst_reset_s: 0.18,
            strafe_switch_s: 0.42,
            weapon_class_index: 0, // Triggerman (AK analogue)
        }
    }
}

pub struct Cs2ProxyDriver {
    kind: AgentKind,
    profile: Cs2Profile,
    player_id: u32,
    path: Vec<[f64; 3]>,
    path_idx: usize,
    path_refresh_s: f64,
    fire_cooldown_s: f64,
    reaction_timer_s: f64,
    attack_delay_timer_s: f64,
    had_los_prev: bool,
    focus_deg: f64,
    focus_interval_timer_s: f64,
    focus_err_yaw: f64,
    focus_err_pitch: f64,
    burst_shots: u32,
    burst_reset_timer_s: f64,
    strafe_dir: f64,
    strafe_timer_s: f64,
    obstacle_jump_cooldown_s: f64,
    rng: u64,
    roam_goal: Option<[f64; 3]>,
}

impl Cs2ProxyDriver {
    pub fn spawn(
        kind: AgentKind,
        id: u32,
        team: u8,
        seed: u64,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        existing: &[PlayerSim],
    ) -> (PlayerSim, Self) {
        let profile = match kind {
            AgentKind::Cs2ProxyExpert => Cs2Profile::expert(),
            _ => Cs2Profile::hard(),
        };
        let tie_pick = (seed as usize).wrapping_add(id as usize);
        let (spawn, spawn_yaw) =
            world.select_spawn_point_with_yaw(id, team, existing, false, tie_pick);
        let mut player = PlayerSim::new_with_yaw(
            id,
            format!("{}_{id}", kind.as_str()),
            team,
            spawn,
            spawn_yaw,
        );
        set_player_loadout(
            &mut player,
            weapon_table,
            None,
            false,
            profile.weapon_class_index,
            &[Some(1)],
        );
        player.class_index = profile.weapon_class_index;

        let init_deg = profile.aim_focus_initial_deg;
        (
            player,
            Self {
                kind,
                profile,
                player_id: id,
                path: Vec::new(),
                path_idx: 0,
                path_refresh_s: 0.0,
                fire_cooldown_s: 0.0,
                reaction_timer_s: 0.0,
                attack_delay_timer_s: 0.0,
                had_los_prev: false,
                focus_deg: init_deg,
                focus_interval_timer_s: 0.0,
                focus_err_yaw: 0.0,
                focus_err_pitch: 0.0,
                burst_shots: 0,
                burst_reset_timer_s: 0.0,
                strafe_dir: if seed % 2 == 0 { 1.0 } else { -1.0 },
                strafe_timer_s: profile.strafe_switch_s,
                obstacle_jump_cooldown_s: 0.0,
                rng: seed ^ 0xC52B_0701_9E37_79B9 ^ (u64::from(id) << 13),
                roam_goal: None,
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
}

impl BotDriver for Cs2ProxyDriver {
    fn kind(&self) -> AgentKind {
        self.kind
    }

    fn player_id(&self) -> u32 {
        self.player_id
    }

    fn reset_on_respawn(&mut self) {
        self.path.clear();
        self.path_idx = 0;
        self.path_refresh_s = 0.0;
        self.reaction_timer_s = 0.0;
        self.attack_delay_timer_s = 0.0;
        self.had_los_prev = false;
        self.focus_deg = self.profile.aim_focus_initial_deg;
        self.focus_interval_timer_s = 0.0;
        self.focus_err_yaw = 0.0;
        self.focus_err_pitch = 0.0;
        self.burst_shots = 0;
        self.burst_reset_timer_s = 0.0;
        self.roam_goal = None;
    }

    fn step_tick(
        &mut self,
        players: &mut Vec<PlayerSim>,
        world: &SpatialWorld,
        weapon_table: &[WeaponDef],
        dt: f64,
        seq: u32,
    ) -> StepOutcome {
        let Some(idx) = players.iter().position(|p| p.id == self.player_id) else {
            return StepOutcome {
                fired_this_tick: false,
                strafe_right_input: 0.0,
            };
        };
        if !players[idx].alive {
            return StepOutcome {
                fired_this_tick: false,
                strafe_right_input: 0.0,
            };
        }

        self.fire_cooldown_s = (self.fire_cooldown_s - dt).max(0.0);
        self.path_refresh_s = (self.path_refresh_s - dt).max(0.0);
        self.burst_reset_timer_s = (self.burst_reset_timer_s - dt).max(0.0);
        if self.burst_reset_timer_s <= 0.0 && self.burst_shots >= self.profile.burst_max_shots {
            self.burst_shots = 0;
        }

        let self_pos = [players[idx].x, players[idx].y, players[idx].z];
        let self_eye = players[idx].eye_pos();
        let my_team = players[idx].team;

        let enemy = find_nearest_enemy_with_vel(self.player_id, my_team, self_pos, players);
        let goal = if let Some((epos, _, _)) = enemy {
            epos
        } else {
            if self.roam_goal.is_none() || dist_xz(self_pos, self.roam_goal.unwrap()) < 18.0 {
                if !world.spawns.is_empty() {
                    let pick = (self.next_rand() * (world.spawns.len() as f64)) as usize;
                    self.roam_goal = Some(world.spawns[pick.min(world.spawns.len() - 1)]);
                }
            }
            self.roam_goal.unwrap_or(self_pos)
        };

        if self.path_refresh_s <= 0.0 || self.path_idx >= self.path.len() {
            self.path = find_nav_path(world, self_pos, goal);
            self.path_idx = 0;
            self.path_refresh_s = 0.75;
        }
        while self.path_idx < self.path.len() && dist_xz(self_pos, self.path[self.path_idx]) < 14.0 {
            self.path_idx += 1;
        }
        let move_target = self.path.get(self.path_idx).copied().unwrap_or(goal);
        let desired_move_yaw = yaw_toward(self_pos, move_target);

        let (has_los, raw_aim_yaw, raw_aim_pitch, target_speed) =
            if let Some((_, eeye, evel)) = enemy {
                let los = has_line_of_sight(world, self_eye, eeye);
                if los {
                    let (ay, ap) = angles_toward(self_eye, eeye);
                    (true, ay, ap, evel[0].hypot(evel[2]))
                } else {
                    (false, desired_move_yaw, 0.0, 0.0)
                }
            } else {
                (false, desired_move_yaw, 0.0, 0.0)
            };

        if has_los {
            if !self.had_los_prev {
                self.reaction_timer_s = self.profile.reaction_time_s;
                self.attack_delay_timer_s = self.profile.attack_delay_s;
                self.focus_deg = self.profile.aim_focus_initial_deg;
                self.focus_interval_timer_s = 0.0;
            }
            self.reaction_timer_s = (self.reaction_timer_s - dt).max(0.0);
            if self.reaction_timer_s <= 0.0 {
                self.attack_delay_timer_s = (self.attack_delay_timer_s - dt).max(0.0);
            }
            // CS2 AimFocusDecay shrinks spread exponentially toward zero.
            self.focus_deg *= self.profile.aim_focus_decay_per_s.powf(dt);
            self.focus_interval_timer_s -= dt;
            if self.focus_interval_timer_s <= 0.0 {
                self.focus_interval_timer_s = self.profile.aim_focus_interval_s;
                // Moving-target tracking offset scaled by AimFocusOffsetScale.
                let track_err_deg = (target_speed * 0.02) * self.profile.aim_focus_offset_scale;
                let total_deg = self.focus_deg + track_err_deg;
                self.focus_err_yaw = self.next_signed_rand() * total_deg * (PI / 180.0);
                self.focus_err_pitch = self.next_signed_rand() * (total_deg * 0.5) * (PI / 180.0);
            }
        } else {
            self.reaction_timer_s = 0.0;
            self.attack_delay_timer_s = 0.0;
            self.focus_deg = self.profile.aim_focus_initial_deg;
            self.focus_err_yaw = 0.0;
            self.focus_err_pitch = 0.0;
        }
        self.had_los_prev = has_los;

        let reacted = has_los && self.reaction_timer_s <= 0.0;
        let aim_yaw = if reacted {
            raw_aim_yaw + self.focus_err_yaw
        } else {
            desired_move_yaw
        };
        let aim_pitch = if reacted {
            (raw_aim_pitch + self.focus_err_pitch).clamp(-1.4, 1.4)
        } else {
            0.0
        };

        let new_yaw = step_angle(players[idx].yaw, aim_yaw, self.profile.max_turn_rate_rad_s * dt);
        let new_pitch = step_angle(
            players[idx].pitch,
            aim_pitch,
            self.profile.max_turn_rate_rad_s * 0.8 * dt,
        );

        // Tactical movement: ADAD counter-strafe during engagement, forward advance otherwise, no bhop.
        let (forward, right) = if has_los {
            self.strafe_timer_s -= dt;
            if self.strafe_timer_s <= 0.0 {
                self.strafe_dir = -self.strafe_dir;
                self.strafe_timer_s = self.profile.strafe_switch_s;
            }
            // Brief counter-strafe settle during active burst fire.
            let firing_window = self.burst_shots < self.profile.burst_max_shots
                && self.attack_delay_timer_s <= 0.0
                && reacted;
            let f = if firing_window { 0.0 } else { 0.35 };
            let r = if firing_window {
                self.strafe_dir * 0.25
            } else {
                self.strafe_dir * 0.85
            };
            (f, r)
        } else {
            (1.0, 0.0)
        };

        // Only obstacle-jump when advancing forward out of LOS, with a 0.6 s cooldown so
        // walking CS2 proxies do not spam curb jumps during ADAD combat strafing.
        self.obstacle_jump_cooldown_s = (self.obstacle_jump_cooldown_s - dt).max(0.0);
        let (sy, cy) = new_yaw.sin_cos();
        let probe_x = players[idx].x - sy * 5.0;
        let probe_z = players[idx].z - cy * 5.0;
        let obstacle_ahead =
            blocked_horizontally(world, &mut players[idx], probe_x, probe_z, CLIMB_HEIGHT);
        let jump = !has_los
            && forward > 0.5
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
            crouch: false,
            reload: needs_reload(&players[idx]),
            scroll: 0,
            weapon_slot: Some(0),
            slowdown: 0.0,
            reset: 0,
            interact: false,
        };
        proc_inputs_step(&mut players[idx], &step, world, weapon_table, dt);

        let yaw_err = angle_diff(new_yaw, aim_yaw).abs();
        let burst_ready = self.burst_shots < self.profile.burst_max_shots;
        let can_fire = reacted
            && self.attack_delay_timer_s <= 0.0
            && self.fire_cooldown_s <= 0.0
            && burst_ready
            && yaw_err < 0.16
            && players[idx].reload_timer <= 0.0
            && has_ammo(&players[idx]);
        if can_fire {
            self.burst_shots += 1;
            if self.burst_shots >= self.profile.burst_max_shots {
                self.burst_reset_timer_s = self.profile.burst_reset_s;
            }
            // Small recoil compensation pause scaled slightly by focus error.
            let wid = players[idx].active_weapon_id();
            if let Some(w) = weapon_table.get(wid.max(0) as usize) {
                self.fire_cooldown_s = w.fire_cooldown_s + 0.02;
            } else {
                self.fire_cooldown_s = 0.13;
            }
        }

        StepOutcome {
            fired_this_tick: can_fire,
            strafe_right_input: right,
        }
    }
}

pub fn spawn_driver(
    kind: AgentKind,
    id: u32,
    team: u8,
    class_index: u8,
    seed: u64,
    world: &SpatialWorld,
    weapon_table: &[WeaponDef],
    existing: &[PlayerSim],
) -> (PlayerSim, Box<dyn BotDriver>) {
    match kind {
        AgentKind::SimbotsProNn => {
            let (p, d) = SimbotsDriver::spawn(
                kind,
                BotSkillTier::Pro,
                id,
                team,
                class_index,
                world,
                weapon_table,
                existing,
            );
            (p, Box::new(d))
        }
        AgentKind::SimbotsCasualNn => {
            let (p, d) = SimbotsDriver::spawn(
                kind,
                BotSkillTier::Casual,
                id,
                team,
                class_index,
                world,
                weapon_table,
                existing,
            );
            (p, Box::new(d))
        }
        AgentKind::NativeAutoBhop => {
            let (p, d) = NativeAutoBhopDriver::spawn(
                id,
                team,
                class_index,
                seed,
                world,
                weapon_table,
                existing,
            );
            (p, Box::new(d))
        }
        AgentKind::GreedyWalkBaseline => {
            let (p, d) = GreedyWalkDriver::spawn(
                id,
                team,
                class_index,
                seed,
                world,
                weapon_table,
                existing,
            );
            (p, Box::new(d))
        }
        AgentKind::Cs2ProxyHard | AgentKind::Cs2ProxyExpert => {
            let (p, d) = Cs2ProxyDriver::spawn(kind, id, team, seed, world, weapon_table, existing);
            (p, Box::new(d))
        }
    }
}

fn find_nearest_enemy(
    self_id: u32,
    my_team: u8,
    self_pos: [f64; 3],
    players: &[PlayerSim],
) -> Option<([f64; 3], [f64; 3])> {
    find_nearest_enemy_with_vel(self_id, my_team, self_pos, players).map(|(p, e, _)| (p, e))
}

fn find_nearest_enemy_with_vel(
    self_id: u32,
    my_team: u8,
    self_pos: [f64; 3],
    players: &[PlayerSim],
) -> Option<([f64; 3], [f64; 3], [f64; 3])> {
    players
        .iter()
        .filter(|p| p.id != self_id && p.alive && (my_team == 0 || p.team != my_team))
        .min_by(|a, b| {
            let da = dist3(self_pos, [a.x, a.y, a.z]);
            let db = dist3(self_pos, [b.x, b.y, b.z]);
            da.total_cmp(&db)
        })
        .map(|p| {
            (
                [p.x, p.y, p.z],
                [p.x, p.y + p.adjusted_height() * 0.78, p.z],
                [p.vel_x, p.vel_y, p.vel_z],
            )
        })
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
    p.ammos.get(slot).copied().map(|a| a.is_nan() || a > 0.0).unwrap_or(true)
}

fn needs_reload(p: &PlayerSim) -> bool {
    let slot = p.weapon_slot as usize;
    p.ammos.get(slot).copied().map(|a| a.is_finite() && a <= 0.0).unwrap_or(false)
}
