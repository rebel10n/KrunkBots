mod agents;
mod metrics;

use agents::{spawn_driver, AgentKind};
use kr_server::bot_nn::init_global_policy_from_path;
use kr_server::protocol::DEFAULT_TICK_RATE_HZ;
use kr_server::sim::{
    default_weapon_table, reset_player_ammo, resolve_hitscan_at, weapon_fire_direction, PlayerSim,
    SpatialWorld, WeaponDef,
};
use kr_server::simbots::SIM_PLAYER_ID_BASE;
use metrics::{compute_metrics, ComputedMetrics, EpisodeTracker, ReferenceDistribution};
use serde::Serialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_TRAIN_MAPS: &[&str] = &["burg", "sandstorm", "littletown"];
const DEFAULT_HELDOUT_MAPS: &[&str] = &["subzero", "undergrowth", "freight"];
const DEFAULT_SEEDS: &[u64] = &[101, 202, 303, 404];
const DEFAULT_TICKS: usize = 1800; // 60 seconds at 30 Hz
const RESPAWN_DELAY_S: f64 = 3.0;

struct CliConfig {
    train_maps: Vec<String>,
    heldout_maps: Vec<String>,
    seeds: Vec<u64>,
    ticks: usize,
    reference_path: PathBuf,
    weights_path: Option<PathBuf>,
    agents: Vec<AgentKind>,
    json_out: Option<PathBuf>,
    md_out: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
struct EpisodeRow {
    split: String,
    map: String,
    seed: u64,
    agent_a: String,
    agent_b: String,
    ticks: usize,
    kills_a: u32,
    kills_b: u32,
    damage_a: i64,
    damage_b: i64,
    winner: String,
    metrics_a: ComputedMetrics,
    metrics_b: ComputedMetrics,
}

#[derive(Debug, Clone, Serialize)]
struct OverfitDelta {
    win_rate_train: f64,
    win_rate_heldout: f64,
    win_rate_delta_pp: f64,
    landing_acc_train: f64,
    landing_acc_heldout: f64,
    landing_acc_delta_pp: f64,
    top_speed_train: f64,
    top_speed_heldout: f64,
    top_speed_delta_pct: f64,
    human_likeness_train_prov: f64,
    human_likeness_heldout_prov: f64,
    human_likeness_delta_prov: f64,
    overfit_flag: bool,
}

#[derive(Debug, Clone, Serialize)]
struct LeaderboardRow {
    agent: String,
    description: String,
    version_or_weights_hash: String,
    rounds_played: usize,
    wins: usize,
    draws: usize,
    losses: usize,
    win_rate: f64,
    overall: ComputedMetrics,
    train: ComputedMetrics,
    heldout: ComputedMetrics,
    overfit: OverfitDelta,
}

#[derive(Debug, Clone, Serialize)]
struct PairwiseCell {
    agent_a: String,
    agent_b: String,
    wins_a: usize,
    wins_b: usize,
    draws: usize,
    kills_a: u32,
    kills_b: u32,
}

#[derive(Debug, Clone, Serialize)]
struct RunReport {
    timestamp_utc: String,
    krunkrust_commit: String,
    krunkbots_commit: String,
    tick_rate_hz: u32,
    tick_budget: usize,
    episode_duration_s: f64,
    train_maps: Vec<String>,
    heldout_maps: Vec<String>,
    seeds: Vec<u64>,
    reference_id: String,
    reference_provisional: bool,
    reference_warning: String,
    waiting_on_trained_policy: String,
    leaderboard: Vec<LeaderboardRow>,
    pairwise: Vec<PairwiseCell>,
    episodes: Vec<EpisodeRow>,
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig {
        train_maps: DEFAULT_TRAIN_MAPS.iter().map(|s| s.to_string()).collect(),
        heldout_maps: DEFAULT_HELDOUT_MAPS.iter().map(|s| s.to_string()).collect(),
        seeds: DEFAULT_SEEDS.to_vec(),
        ticks: DEFAULT_TICKS,
        reference_path: PathBuf::from("/home/dev/src/krunkbots/data/reference_provisional.json"),
        weights_path: None,
        agents: vec![
            AgentKind::SimbotsProNn,
            AgentKind::SimbotsCasualNn,
            AgentKind::NativeAutoBhop,
            AgentKind::GreedyWalkBaseline,
        ],
        json_out: None,
        md_out: None,
    };

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--train-maps" => {
                i += 1;
                cfg.train_maps = args
                    .get(i)
                    .ok_or("missing value for --train-maps")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().to_string())
                    .collect();
            }
            "--heldout-maps" => {
                i += 1;
                cfg.heldout_maps = args
                    .get(i)
                    .ok_or("missing value for --heldout-maps")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().to_string())
                    .collect();
            }
            "--seeds" => {
                i += 1;
                cfg.seeds = args
                    .get(i)
                    .ok_or("missing value for --seeds")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<u64>().map_err(|e| format!("bad seed '{s}': {e}")))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--ticks" => {
                i += 1;
                cfg.ticks = args
                    .get(i)
                    .ok_or("missing value for --ticks")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --ticks: {e}"))?;
            }
            "--reference" => {
                i += 1;
                cfg.reference_path = PathBuf::from(args.get(i).ok_or("missing value for --reference")?);
            }
            "--weights" => {
                i += 1;
                cfg.weights_path = Some(PathBuf::from(args.get(i).ok_or("missing value for --weights")?));
            }
            "--agents" => {
                i += 1;
                cfg.agents = args
                    .get(i)
                    .ok_or("missing value for --agents")?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| AgentKind::parse(s).ok_or_else(|| format!("unknown agent '{s}'")))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--json-out" => {
                i += 1;
                cfg.json_out = Some(PathBuf::from(args.get(i).ok_or("missing value for --json-out")?));
            }
            "--md-out" => {
                i += 1;
                cfg.md_out = Some(PathBuf::from(args.get(i).ok_or("missing value for --md-out")?));
            }
            "--help" | "-h" => {
                println!(
                    "krunkbots-harness [--train-maps csv] [--heldout-maps csv] [--seeds csv] [--ticks N] [--reference path] [--weights path.krbot] [--agents csv] [--json-out path] [--md-out path]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    Ok(cfg)
}

fn run_h2h_episode(
    world: &SpatialWorld,
    weapon_table: &[WeaponDef],
    agent_a: AgentKind,
    agent_b: AgentKind,
    seed: u64,
    ticks: usize,
    dt_s: f64,
) -> (EpisodeTracker, EpisodeTracker) {
    let mut players: Vec<PlayerSim> = Vec::with_capacity(2);
    // Deterministic spawn offset derived from seed so each seed tests distinct starting positions.
    let id_a = SIM_PLAYER_ID_BASE + ((seed % 1000) as u32) * 2;
    let id_b = id_a + 1;

    let (p_a, mut drv_a) = spawn_driver(agent_a, id_a, 1, 0, seed, world, weapon_table, &players);
    players.push(p_a);
    let (p_b, mut drv_b) = spawn_driver(agent_b, id_b, 2, 0, seed.wrapping_add(17), world, weapon_table, &players);
    players.push(p_b);

    let mut tr_a = EpisodeTracker::new(dt_s);
    let mut tr_b = EpisodeTracker::new(dt_s);
    let mut respawn_timer = [0.0f64; 2];
    let mut respawn_count = [0usize; 2];

    for tick in 0..ticks {
        let seq = (tick + 1) as u32;

        // Handle respawns deterministically.
        for slot in 0..2 {
            if !players[slot].alive {
                respawn_timer[slot] -= dt_s;
                if respawn_timer[slot] <= 0.0 {
                    respawn_count[slot] += 1;
                    let tie = (seed as usize)
                        .wrapping_add(respawn_count[slot] * 7)
                        .wrapping_add(slot * 3);
                    let pid = players[slot].id;
                    let team = players[slot].team;
                    let (sp, syaw) = world.select_spawn_point_with_yaw(pid, team, &players, false, tie);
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
                    if slot == 0 {
                        drv_a.reset_on_respawn();
                    } else {
                        drv_b.reset_on_respawn();
                    }
                }
            }
        }

        // Alternate step order by tick parity so neither agent gets a first-mover advantage.
        let (out_a, out_b) = if tick % 2 == 0 {
            let oa = drv_a.step_tick(&mut players, world, weapon_table, dt_s, seq);
            let ob = drv_b.step_tick(&mut players, world, weapon_table, dt_s, seq);
            (oa, ob)
        } else {
            let ob = drv_b.step_tick(&mut players, world, weapon_table, dt_s, seq);
            let oa = drv_a.step_tick(&mut players, world, weapon_table, dt_s, seq);
            (oa, ob)
        };

        // Resolve real hitscan damage for shots fired this tick.
        let shots = [
            (0usize, out_a.fired_this_tick),
            (1usize, out_b.fired_this_tick),
        ];
        for (shooter_slot, fired) in shots {
            if !fired || !players[shooter_slot].alive {
                continue;
            }
            let shooter = &players[shooter_slot];
            let wid = shooter.active_weapon_id();
            let Some(weapon) = weapon_table.get(wid.max(0) as usize) else {
                continue;
            };
            let origin = shooter.eye_pos();
            let dir = weapon_fire_direction(shooter.yaw, shooter.pitch);
            let shooter_id = shooter.id;
            if let Some(hit) = resolve_hitscan_at(shooter_id, origin, dir, weapon, world, &players, None) {
                if let Some(v_slot) = players.iter().position(|p| p.id == hit.target_id && p.alive) {
                    let dmg = hit.damage.max(0);
                    players[v_slot].health = (players[v_slot].health - dmg).max(0);
                    if shooter_slot == 0 {
                        tr_a.damage_dealt += i64::from(dmg);
                    } else {
                        tr_b.damage_dealt += i64::from(dmg);
                    }
                    if players[v_slot].health <= 0 {
                        players[v_slot].alive = false;
                        respawn_timer[v_slot] = RESPAWN_DELAY_S;
                        if shooter_slot == 0 {
                            tr_a.kills += 1;
                            tr_b.deaths += 1;
                        } else {
                            tr_b.kills += 1;
                            tr_a.deaths += 1;
                        }
                    }
                }
            }
        }

        // Kill-plane death check.
        for slot in 0..2 {
            if players[slot].alive && players[slot].y <= world.death_y {
                players[slot].alive = false;
                respawn_timer[slot] = RESPAWN_DELAY_S;
                if slot == 0 {
                    tr_a.deaths += 1;
                } else {
                    tr_b.deaths += 1;
                }
            }
        }

        tr_a.record_tick(tick, &players[0], out_a.strafe_right_input);
        tr_b.record_tick(tick, &players[1], out_b.strafe_right_input);
    }

    (tr_a, tr_b)
}

fn git_short_rev(repo: &str) -> String {
    Command::new("git")
        .args(["-C", repo, "rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
            } else {
                None
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "uncommitted".to_string())
}

fn utc_timestamp() -> String {
    Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "2026-12-24T00:00:00Z".to_string())
}

fn fnv1a_file_hash(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    Some(format!("fnv1a64:{h:016x}"))
}

fn render_markdown(report: &RunReport) -> String {
    let mut md = String::new();
    md.push_str("# KrunkNative Bot Head-to-Head Leaderboard\n\n");
    md.push_str(&format!("- Timestamp (UTC): `{}`\n", report.timestamp_utc));
    md.push_str(&format!("- KrunkRust commit: `{}`\n", report.krunkrust_commit));
    md.push_str(&format!("- krunkbots commit: `{}`\n", report.krunkbots_commit));
    md.push_str(&format!(
        "- Tick budget: `{}` ticks per episode (`{:.1} s` at `{} Hz`)\n",
        report.tick_budget, report.episode_duration_s, report.tick_rate_hz
    ));
    md.push_str(&format!("- Train maps: `{}`\n", report.train_maps.join(", ")));
    md.push_str(&format!("- Held-out maps: `{}`\n", report.heldout_maps.join(", ")));
    md.push_str(&format!(
        "- Seeds: `{}`\n",
        report
            .seeds
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ));
    md.push_str(&format!(
        "- Reference distribution: `{}` (provisional: `{}`)\n",
        report.reference_id, report.reference_provisional
    ));
    md.push_str(&format!(
        "- Trained policy status: {}\n\n",
        report.waiting_on_trained_policy
    ));

    if report.reference_provisional {
        md.push_str("## Provisional Reference Warning\n\n");
        md.push_str(&format!("{}\n\n", report.reference_warning));
        md.push_str(
            "Columns marked `[PROV]` (`HumanLikeness`, `JumpW1`, `StrafeW1`, `SpeedL1`, `ImpDev`) depend on the provisional synthetic reference and **cannot be used to claim real human authenticity** until real human telemetry (`data/reference_human_v1.json`) from master's server replaces `provisional_v0`. All other columns (`WinRate`, `JumpErr`, `Dist/Jump`, `TopSpd`, `Apex`, `LandAcc`, `ImpRate`, `Surv`, `K/D`) are real authoritative physics and combat measurements.\n\n",
        );
    }

    md.push_str("## Overall Leaderboard (Sorted by Win Rate, then Human-Likeness)\n\n");
    md.push_str("| Agent | Version / Weights | W-D-L | WinRate | JumpErr (ms) | JumpW1 [PROV] (ms) | StrafeW1 [PROV] (deg) | StrafeAlign | SpeedRet | Dist/Jump (u) | TopSpd (u/s) | Apex (u) | LandAcc | ImpRate | HumanLikeness [PROV] | Surv | K/D |\n");
    md.push_str("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for row in &report.leaderboard {
        let m = &row.overall;
        let kd = (m.kills as f64) / (m.deaths.max(1) as f64);
        md.push_str(&format!(
            "| `{}` | `{}` | {}-{}-{} | {:.1}% | {:.1} | {:.1} | {:.1} | {:.1}% | {:.2}x | {:.1} | {:.1} | {:.1} | {:.1}% | {:.1}% | {:.3} | {:.1}% | {:.2} ({}/{}) |\n",
            row.agent,
            row.version_or_weights_hash,
            row.wins,
            row.draws,
            row.losses,
            row.win_rate * 100.0,
            m.jump_interval_error_ms,
            m.jump_interval_w1_ms,
            m.strafe_angle_w1_deg,
            m.strafe_alignment_rate * 100.0,
            m.speed_retention_ratio,
            m.dist_per_jump_u,
            m.top_speed_ups,
            m.apex_height_u,
            m.landing_accuracy * 100.0,
            m.imperfection_rate * 100.0,
            m.human_likeness_score,
            m.survivability_ratio * 100.0,
            kd,
            m.kills,
            m.deaths
        ));
    }

    md.push_str("\n## Anti-Overfit Check (Train Maps vs Held-Out Maps)\n\n");
    md.push_str("| Agent | WinRate Train | WinRate Held-Out | Delta (pp) | LandAcc Train | LandAcc Held-Out | Delta (pp) | TopSpd Train | TopSpd Held-Out | Delta (%) | HumanLike Train [PROV] | HumanLike Held-Out [PROV] | Delta | Overfit Flag |\n");
    md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n");
    for row in &report.leaderboard {
        let o = &row.overfit;
        md.push_str(&format!(
            "| `{}` | {:.1}% | {:.1}% | {:+.1} | {:.1}% | {:.1}% | {:+.1} | {:.1} | {:.1} | {:+.1}% | {:.3} | {:.3} | {:+.3} | {} |\n",
            row.agent,
            o.win_rate_train * 100.0,
            o.win_rate_heldout * 100.0,
            o.win_rate_delta_pp,
            o.landing_acc_train * 100.0,
            o.landing_acc_heldout * 100.0,
            o.landing_acc_delta_pp,
            o.top_speed_train,
            o.top_speed_heldout,
            o.top_speed_delta_pct,
            o.human_likeness_train_prov,
            o.human_likeness_heldout_prov,
            o.human_likeness_delta_prov,
            if o.overfit_flag { "OVERFIT_ALERT" } else { "PASS" }
        ));
    }

    md.push_str("\n## Head-to-Head Pairwise Matrix\n\n");
    md.push_str("| Matchup (A vs B) | A Wins | B Wins | Draws | Total Kills (A vs B) |\n");
    md.push_str("| --- | ---: | ---: | ---: | ---: |\n");
    for cell in &report.pairwise {
        md.push_str(&format!(
            "| `{}` vs `{}` | {} | {} | {} | {} vs {} |\n",
            cell.agent_a, cell.agent_b, cell.wins_a, cell.wins_b, cell.draws, cell.kills_a, cell.kills_b
        ));
    }

    md.push_str("\n## Agent Implementations\n\n");
    for row in &report.leaderboard {
        md.push_str(&format!("- `{}`: {}\n", row.agent, row.description));
    }

    md
}

fn main() -> Result<(), String> {
    let cfg = parse_args()?;
    let reference = ReferenceDistribution::load(&cfg.reference_path)?;
    let dt_s = 1.0 / f64::from(DEFAULT_TICK_RATE_HZ);

    let weights_tag = if let Some(ref wpath) = cfg.weights_path {
        init_global_policy_from_path(wpath)
            .map_err(|e| format!("failed to load weights {}: {e}", wpath.display()))?;
        fnv1a_file_hash(wpath).unwrap_or_else(|| "custom_weights".to_string())
    } else {
        "embedded_default_tactical".to_string()
    };

    let krunkrust_commit = git_short_rev("/home/dev/src/KrunkRust");
    let krunkbots_commit = git_short_rev("/home/dev/src/krunkbots");
    let weapon_table = default_weapon_table();

    // Load all official Krunker maps upfront.
    let mut loaded_maps: Vec<(String, String, SpatialWorld)> = Vec::new();
    for name in &cfg.train_maps {
        let world = SpatialWorld::load_map(name)
            .map_err(|e| format!("failed to load train map '{name}': {e}"))?;
        loaded_maps.push(("train".to_string(), name.clone(), world));
    }
    for name in &cfg.heldout_maps {
        let world = SpatialWorld::load_map(name)
            .map_err(|e| format!("failed to load held-out map '{name}': {e}"))?;
        loaded_maps.push(("heldout".to_string(), name.clone(), world));
    }

    // Track per-agent overall, train, heldout trackers and win/loss counts.
    struct AgentAccum {
        overall: EpisodeTracker,
        train: EpisodeTracker,
        heldout: EpisodeTracker,
        wins: usize,
        draws: usize,
        losses: usize,
        train_wins: usize,
        train_draws: usize,
        train_rounds: usize,
        heldout_wins: usize,
        heldout_draws: usize,
        heldout_rounds: usize,
    }

    let mut accums: HashMap<AgentKind, AgentAccum> = HashMap::new();
    for &a in &cfg.agents {
        accums.insert(
            a,
            AgentAccum {
                overall: EpisodeTracker::new(dt_s),
                train: EpisodeTracker::new(dt_s),
                heldout: EpisodeTracker::new(dt_s),
                wins: 0,
                draws: 0,
                losses: 0,
                train_wins: 0,
                train_draws: 0,
                train_rounds: 0,
                heldout_wins: 0,
                heldout_draws: 0,
                heldout_rounds: 0,
            },
        );
    }

    let mut episodes: Vec<EpisodeRow> = Vec::new();
    let mut pairwise: Vec<PairwiseCell> = Vec::new();

    for i in 0..cfg.agents.len() {
        for j in (i + 1)..cfg.agents.len() {
            let a = cfg.agents[i];
            let b = cfg.agents[j];
            let mut p_wins_a = 0usize;
            let mut p_wins_b = 0usize;
            let mut p_draws = 0usize;
            let mut p_kills_a = 0u32;
            let mut p_kills_b = 0u32;

            for (split, map_name, world) in &loaded_maps {
                for &seed in &cfg.seeds {
                    let (tr_a, tr_b) = run_h2h_episode(
                        world,
                        &weapon_table,
                        a,
                        b,
                        seed,
                        cfg.ticks,
                        dt_s,
                    );
                    let m_a = compute_metrics(&tr_a, &reference);
                    let m_b = compute_metrics(&tr_b, &reference);

                    let winner = if tr_a.kills > tr_b.kills {
                        p_wins_a += 1;
                        a.as_str().to_string()
                    } else if tr_b.kills > tr_a.kills {
                        p_wins_b += 1;
                        b.as_str().to_string()
                    } else {
                        p_draws += 1;
                        "draw".to_string()
                    };
                    p_kills_a += tr_a.kills;
                    p_kills_b += tr_b.kills;

                    let is_train = split == "train";
                    {
                        let acc = accums.get_mut(&a).unwrap();
                        acc.overall.merge_from(&tr_a);
                        if is_train {
                            acc.train.merge_from(&tr_a);
                            acc.train_rounds += 1;
                        } else {
                            acc.heldout.merge_from(&tr_a);
                            acc.heldout_rounds += 1;
                        }
                        if tr_a.kills > tr_b.kills {
                            acc.wins += 1;
                            if is_train { acc.train_wins += 1; } else { acc.heldout_wins += 1; }
                        } else if tr_a.kills < tr_b.kills {
                            acc.losses += 1;
                        } else {
                            acc.draws += 1;
                            if is_train { acc.train_draws += 1; } else { acc.heldout_draws += 1; }
                        }
                    }
                    {
                        let acc = accums.get_mut(&b).unwrap();
                        acc.overall.merge_from(&tr_b);
                        if is_train {
                            acc.train.merge_from(&tr_b);
                            acc.train_rounds += 1;
                        } else {
                            acc.heldout.merge_from(&tr_b);
                            acc.heldout_rounds += 1;
                        }
                        if tr_b.kills > tr_a.kills {
                            acc.wins += 1;
                            if is_train { acc.train_wins += 1; } else { acc.heldout_wins += 1; }
                        } else if tr_b.kills < tr_a.kills {
                            acc.losses += 1;
                        } else {
                            acc.draws += 1;
                            if is_train { acc.train_draws += 1; } else { acc.heldout_draws += 1; }
                        }
                    }

                    episodes.push(EpisodeRow {
                        split: split.clone(),
                        map: map_name.clone(),
                        seed,
                        agent_a: a.as_str().to_string(),
                        agent_b: b.as_str().to_string(),
                        ticks: cfg.ticks,
                        kills_a: tr_a.kills,
                        kills_b: tr_b.kills,
                        damage_a: tr_a.damage_dealt,
                        damage_b: tr_b.damage_dealt,
                        winner,
                        metrics_a: m_a,
                        metrics_b: m_b,
                    });
                }
            }

            pairwise.push(PairwiseCell {
                agent_a: a.as_str().to_string(),
                agent_b: b.as_str().to_string(),
                wins_a: p_wins_a,
                wins_b: p_wins_b,
                draws: p_draws,
                kills_a: p_kills_a,
                kills_b: p_kills_b,
            });
        }
    }

    let mut leaderboard: Vec<LeaderboardRow> = cfg
        .agents
        .iter()
        .map(|&a| {
            let acc = &accums[&a];
            let rounds = acc.wins + acc.draws + acc.losses;
            let win_rate = if rounds == 0 {
                0.0
            } else {
                (acc.wins as f64 + 0.5 * acc.draws as f64) / (rounds as f64)
            };
            let wr_train = if acc.train_rounds == 0 {
                0.0
            } else {
                (acc.train_wins as f64 + 0.5 * acc.train_draws as f64) / (acc.train_rounds as f64)
            };
            let wr_held = if acc.heldout_rounds == 0 {
                0.0
            } else {
                (acc.heldout_wins as f64 + 0.5 * acc.heldout_draws as f64) / (acc.heldout_rounds as f64)
            };

            let overall_m = compute_metrics(&acc.overall, &reference);
            let train_m = compute_metrics(&acc.train, &reference);
            let held_m = compute_metrics(&acc.heldout, &reference);

            let wr_delta_pp = (wr_held - wr_train) * 100.0;
            let land_delta_pp = (held_m.landing_accuracy - train_m.landing_accuracy) * 100.0;
            let top_delta_pct = 100.0 * (held_m.top_speed_ups - train_m.top_speed_ups)
                / train_m.top_speed_ups.abs().max(1e-6);
            let hl_delta = held_m.human_likeness_score - train_m.human_likeness_score;
            let overfit_flag = wr_delta_pp < -10.0 || land_delta_pp < -10.0 || hl_delta < -0.10;

            let version_hash = match a {
                AgentKind::SimbotsProNn | AgentKind::SimbotsCasualNn => {
                    format!("kr:{krunkrust_commit}/{weights_tag}")
                }
                AgentKind::NativeAutoBhop => format!("kr:{krunkrust_commit}/bhop.rs"),
                AgentKind::GreedyWalkBaseline => format!("kb:{krunkbots_commit}/greedy_v1"),
            };

            LeaderboardRow {
                agent: a.as_str().to_string(),
                description: a.description().to_string(),
                version_or_weights_hash: version_hash,
                rounds_played: rounds,
                wins: acc.wins,
                draws: acc.draws,
                losses: acc.losses,
                win_rate,
                overall: overall_m,
                train: train_m.clone(),
                heldout: held_m.clone(),
                overfit: OverfitDelta {
                    win_rate_train: wr_train,
                    win_rate_heldout: wr_held,
                    win_rate_delta_pp: wr_delta_pp,
                    landing_acc_train: train_m.landing_accuracy,
                    landing_acc_heldout: held_m.landing_accuracy,
                    landing_acc_delta_pp: land_delta_pp,
                    top_speed_train: train_m.top_speed_ups,
                    top_speed_heldout: held_m.top_speed_ups,
                    top_speed_delta_pct: top_delta_pct,
                    human_likeness_train_prov: train_m.human_likeness_score,
                    human_likeness_heldout_prov: held_m.human_likeness_score,
                    human_likeness_delta_prov: hl_delta,
                    overfit_flag,
                },
            }
        })
        .collect();

    leaderboard.sort_by(|x, y| {
        y.win_rate
            .total_cmp(&x.win_rate)
            .then_with(|| y.overall.human_likeness_score.total_cmp(&x.overall.human_likeness_score))
    });

    let waiting_msg = if cfg.weights_path.is_some() {
        format!("Custom trained weights loaded ({weights_tag}).")
    } else {
        "Waiting on trained .krbot weights from Colab Training Seat (python/) and kr-bots runtime crate; simbots_pro_nn currently runs embedded BotPolicyNet default_tactical weights. Pass --weights <path.krbot> to evaluate trained checkpoints.".to_string()
    };

    let report = RunReport {
        timestamp_utc: utc_timestamp(),
        krunkrust_commit,
        krunkbots_commit,
        tick_rate_hz: DEFAULT_TICK_RATE_HZ,
        tick_budget: cfg.ticks,
        episode_duration_s: (cfg.ticks as f64) * dt_s,
        train_maps: cfg.train_maps,
        heldout_maps: cfg.heldout_maps,
        seeds: cfg.seeds,
        reference_id: reference.reference_id,
        reference_provisional: reference.provisional,
        reference_warning: reference.warning,
        waiting_on_trained_policy: waiting_msg,
        leaderboard,
        pairwise,
        episodes,
    };

    let md = render_markdown(&report);
    let json_text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize json: {e}"))?;

    if let Some(ref p) = cfg.json_out {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(p, &json_text).map_err(|e| format!("failed to write {}: {e}", p.display()))?;
    }
    if let Some(ref p) = cfg.md_out {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(p, &md).map_err(|e| format!("failed to write {}: {e}", p.display()))?;
    }

    println!("{md}");
    Ok(())
}
