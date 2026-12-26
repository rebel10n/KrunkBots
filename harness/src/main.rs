mod agents;
mod metrics;
mod sha256;
mod skill_gap;
mod squad;
mod stats;

use agents::{spawn_driver, AgentKind};
use kr_server::bot_nn::init_global_policy_from_path;
use kr_server::protocol::DEFAULT_TICK_RATE_HZ;
use kr_server::sim::{
    default_weapon_table, reset_player_ammo, resolve_hitscan_at, weapon_fire_direction, PlayerSim,
    SpatialWorld, WeaponDef,
};
use kr_server::simbots::{has_line_of_sight, SIM_PLAYER_ID_BASE};
use metrics::{compute_metrics, ComputedMetrics, EpisodeTracker, ReferenceDistribution};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value;
use sha256::sha256_file;
use stats::{holm_bonferroni, MeanInterval, PairedTest, WilsonInterval};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const DEFAULT_TRAIN_MAPS: &[&str] = &["burg", "sandstorm", "littletown"];
const DEFAULT_HELDOUT_MAPS: &[&str] = &["subzero", "undergrowth", "freight"];
const DEFAULT_SEEDS: &[u64] = &[101, 202, 303, 404];
const DEFAULT_TICKS: usize = 1800; // 60 seconds at 30 Hz
const RESPAWN_DELAY_S: f64 = 3.0;
const DEFAULT_VALIDATION_ARCHIVE_DIR: &str = "/home/dev/.cache/krunkbots/validation";
const DEFAULT_MODES_MATRIX_PATH: &str = "/home/dev/src/krunkbots/docs/modes_matrix.json";

struct CliConfig {
    train_maps: Vec<String>,
    heldout_maps: Vec<String>,
    explicit_train_maps: bool,
    explicit_heldout_maps: bool,
    seeds: Vec<u64>,
    ticks: usize,
    reference_path: PathBuf,
    expected_reference_sha256: Option<String>,
    weights_path: Option<PathBuf>,
    agents: Vec<AgentKind>,
    json_out: Option<PathBuf>,
    md_out: Option<PathBuf>,
    archive_dir: Option<PathBuf>,
    modes_manifest: Option<PathBuf>,
    skill_gap_path: Option<PathBuf>,
    selected_mode: Option<String>,
    selected_mode_label: Option<String>,
    selected_mode_harness_ready: bool,
    selected_mode_missing: Vec<String>,
    list_modes: bool,
    allow_proxy_mode: bool,
    swap_sides: bool,
    bench_only: bool,
    bench_ticks: usize,
    squad_eval: bool,
    squad_size: usize,
    squad_objective: bool,
    ablations: Vec<(String, PathBuf)>,
}

#[derive(Debug, Clone, Serialize)]
struct ModeSummary {
    mode_id: String,
    harness_supported: bool,
    note: String,
}

#[derive(Debug, Clone, Serialize)]
struct HostInfo {
    hostname: String,
    arch: String,
    loadavg: String,
    mem_total_kb: Option<u64>,
    mem_available_kb: Option<u64>,
    build_profile: String,
}

#[derive(Debug, Clone, Serialize)]
struct ReproManifest {
    run_id: String,
    timestamp_utc: String,
    krunkbots_commit_full: String,
    krunkrust_commit_full: String,
    dataset_reference_path: String,
    dataset_reference_sha256: Option<String>,
    weights_path: Option<String>,
    weights_sha256: Option<String>,
    modes_manifest_path: Option<String>,
    modes_manifest_sha256: Option<String>,
    cli_args: Vec<String>,
    seeds: Vec<u64>,
    train_maps: Vec<String>,
    heldout_maps: Vec<String>,
    tick_rate_hz: u32,
    tick_budget: usize,
    swap_sides: bool,
    allow_proxy_mode: bool,
    proxy_mode: bool,
    mode_harness_ready: bool,
    mode_label: Option<String>,
    mode_missing_mechanics: Vec<String>,
    imperfection_dwell_rule: String,
    movement_likeness_includes_combat: bool,
    host: HostInfo,
    raw_output_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct EpisodeRow {
    split: String,
    map: String,
    seed: u64,
    side_swapped: bool,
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
struct AgentMetricIntervals {
    win_rate_wilson: WilsonInterval,
    decisive_win_rate_wilson: WilsonInterval,
    kd_ratio: MeanInterval,
    damage_per_round: MeanInterval,
    top_speed_ups: MeanInterval,
    jump_interval_error_ms: MeanInterval,
    landing_accuracy: MeanInterval,
    imperfection_rate: MeanInterval,
    human_likeness_prov: MeanInterval,
    time_to_first_death_s: MeanInterval,
    ttfd_died_episodes: usize,
    ttfd_censored_episodes: usize,
    aim_accuracy: MeanInterval,
    time_to_first_contact_s: MeanInterval,
    damage_per_engagement: MeanInterval,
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
    kd_ratio_pooled: f64,
    human_likeness_tag: String,
    intervals: AgentMetricIntervals,
    overall: ComputedMetrics,
    train: ComputedMetrics,
    heldout: ComputedMetrics,
    overfit: OverfitDelta,
}

#[derive(Debug, Clone, Serialize)]
struct PairwiseCell {
    agent_a: String,
    agent_b: String,
    episodes: usize,
    wins_a: usize,
    wins_b: usize,
    draws: usize,
    kills_a: u32,
    kills_b: u32,
    win_rate_a_wilson: WilsonInterval,
    score_diff_paired: PairedTest,
    kill_diff_paired: PairedTest,
    damage_diff_paired: PairedTest,
    kill_diff_holm_p: f64,
}

#[derive(Debug, Clone, Serialize)]
struct AgentBenchRow {
    agent: String,
    ticks_measured: usize,
    wall_ms: f64,
    us_per_tick: f64,
    ticks_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct BenchReport {
    timestamp_utc: String,
    build_profile: String,
    map: String,
    ticks_per_episode: usize,
    total_episodes: usize,
    total_ticks: usize,
    wall_s: f64,
    episodes_per_sec: f64,
    ticks_per_sec: f64,
    ms_per_1800_tick_episode: f64,
    host: HostInfo,
    per_agent: Vec<AgentBenchRow>,
}

#[derive(Debug, Clone, Serialize)]
struct AblationSpec {
    label: String,
    weights_path: Option<String>,
    weights_sha256: Option<String>,
    status: String,
    win_rate_wilson: Option<WilsonInterval>,
    imperfection_rate: Option<MeanInterval>,
    human_likeness_prov: Option<MeanInterval>,
}

#[derive(Debug, Clone, Serialize)]
struct RunReport {
    timestamp_utc: String,
    krunkrust_commit: String,
    krunkbots_commit: String,
    tick_rate_hz: u32,
    tick_budget: usize,
    episode_duration_s: f64,
    swap_sides: bool,
    train_maps: Vec<String>,
    heldout_maps: Vec<String>,
    seeds: Vec<u64>,
    reference_id: String,
    reference_provisional: bool,
    reference_warning: String,
    cs2_baseline_option: String,
    cs2_baseline_note: String,
    waiting_on_trained_policy: String,
    modes: Vec<ModeSummary>,
    manifest: ReproManifest,
    leaderboard: Vec<LeaderboardRow>,
    pairwise: Vec<PairwiseCell>,
    ablations: Vec<AblationSpec>,
    bench: Option<BenchReport>,
    episodes: Vec<EpisodeRow>,
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig {
        train_maps: DEFAULT_TRAIN_MAPS.iter().map(|s| s.to_string()).collect(),
        heldout_maps: DEFAULT_HELDOUT_MAPS.iter().map(|s| s.to_string()).collect(),
        explicit_train_maps: false,
        explicit_heldout_maps: false,
        seeds: DEFAULT_SEEDS.to_vec(),
        ticks: DEFAULT_TICKS,
        reference_path: PathBuf::from("/home/dev/src/krunkbots/data/reference_provisional.json"),
        expected_reference_sha256: None,
        weights_path: None,
        agents: vec![
            AgentKind::SimbotsProNn,
            AgentKind::SimbotsCasualNn,
            AgentKind::NativeAutoBhop,
            AgentKind::GreedyWalkBaseline,
            AgentKind::Cs2ProxyExpert,
            AgentKind::Cs2ProxyHard,
        ],
        json_out: None,
        md_out: None,
        archive_dir: Some(PathBuf::from(DEFAULT_VALIDATION_ARCHIVE_DIR)),
        modes_manifest: None,
        skill_gap_path: None,
        selected_mode: None,
        selected_mode_label: None,
        selected_mode_harness_ready: true,
        selected_mode_missing: Vec::new(),
        list_modes: false,
        allow_proxy_mode: false,
        swap_sides: true,
        bench_only: false,
        bench_ticks: DEFAULT_TICKS,
        squad_eval: false,
        squad_size: 4,
        squad_objective: true,
        ablations: Vec::new(),
    };

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--train-maps" => {
                i += 1;
                cfg.explicit_train_maps = true;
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
                cfg.explicit_heldout_maps = true;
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
            "--expected-reference-sha256" => {
                i += 1;
                cfg.expected_reference_sha256 = Some(
                    args.get(i)
                        .ok_or("missing value for --expected-reference-sha256")?
                        .trim()
                        .to_ascii_lowercase(),
                );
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
            "--archive-dir" => {
                i += 1;
                cfg.archive_dir = Some(PathBuf::from(args.get(i).ok_or("missing value for --archive-dir")?));
            }
            "--no-archive" => {
                cfg.archive_dir = None;
            }
            "--modes-manifest" => {
                i += 1;
                cfg.modes_manifest = Some(PathBuf::from(args.get(i).ok_or("missing value for --modes-manifest")?));
            }
            "--skill-gap" => {
                i += 1;
                cfg.skill_gap_path = Some(PathBuf::from(args.get(i).ok_or("missing value for --skill-gap")?));
            }
            "--mode" => {
                i += 1;
                cfg.selected_mode = Some(args.get(i).ok_or("missing value for --mode")?.trim().to_string());
            }
            "--list-modes" => {
                cfg.list_modes = true;
            }
            "--allow-proxy-mode" => {
                cfg.allow_proxy_mode = true;
            }
            "--no-swap-sides" => {
                cfg.swap_sides = false;
            }
            "--bench" => {
                cfg.bench_only = true;
            }
            "--bench-ticks" => {
                i += 1;
                cfg.bench_ticks = args
                    .get(i)
                    .ok_or("missing value for --bench-ticks")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --bench-ticks: {e}"))?;
            }
            "--squad-eval" => {
                cfg.squad_eval = true;
            }
            "--squad-size" => {
                i += 1;
                cfg.squad_size = args
                    .get(i)
                    .ok_or("missing value for --squad-size")?
                    .parse::<usize>()
                    .map_err(|e| format!("bad --squad-size: {e}"))?;
            }
            "--squad-no-objective" => {
                cfg.squad_objective = false;
            }
            "--ablation" => {
                i += 1;
                let spec = args.get(i).ok_or("missing value for --ablation")?;
                let (label, path) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("bad --ablation '{spec}', expected label=/path/to/model.krbot"))?;
                cfg.ablations.push((label.trim().to_string(), PathBuf::from(path.trim())));
            }
            "--help" | "-h" => {
                println!(
                    "krunkbots-harness [--mode key_or_id] [--list-modes] [--allow-proxy-mode] [--train-maps csv] [--heldout-maps csv] [--seeds csv] [--ticks N] [--reference path] [--weights path.krbot] [--agents csv] [--modes-manifest path] [--skill-gap path.json] [--no-swap-sides] [--ablation label=path.krbot] [--bench] [--bench-ticks N] [--json-out path] [--md-out path] [--archive-dir path | --no-archive]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    Ok(cfg)
}

fn load_modes_manifest(path: Option<&Path>) -> Vec<ModeSummary> {
    let Some(p) = path else {
        return vec![ModeSummary {
            mode_id: "ffa_1v1_analogue".to_string(),
            harness_supported: true,
            note: "Default 1v1 combat analogue (no --modes-manifest provided yet; waiting on modes_matrix.json from Game Modes Matrix Seat).".to_string(),
        }];
    };
    let Ok(raw) = fs::read_to_string(p) else {
        return vec![ModeSummary {
            mode_id: "manifest_unreadable".to_string(),
            harness_supported: false,
            note: format!("Failed to read modes manifest {}", p.display()),
        }];
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return vec![ModeSummary {
            mode_id: "manifest_invalid_json".to_string(),
            harness_supported: false,
            note: format!("Invalid JSON in modes manifest {}", p.display()),
        }];
    };
    let arr = val
        .as_array()
        .cloned()
        .or_else(|| val.get("modes").and_then(|m| m.as_array()).cloned())
        .unwrap_or_default();
    if arr.is_empty() {
        return vec![ModeSummary {
            mode_id: "manifest_empty".to_string(),
            harness_supported: false,
            note: format!("No modes found in {}", p.display()),
        }];
    }
    arr.into_iter()
        .map(|item| {
            let mode_id = item
                .as_str()
                .map(|s| s.to_string())
                .or_else(|| {
                    let key = item.get("key").and_then(|v| v.as_str());
                    let num_id = item.get("id").and_then(|v| v.as_u64());
                    match (num_id, key) {
                        (Some(n), Some(k)) => Some(format!("{n}:{k}")),
                        (None, Some(k)) => Some(k.to_string()),
                        _ => None,
                    }
                })
                .or_else(|| item.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .or_else(|| item.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown".to_string());
            if let Some(sim) = item.get("sim_support") {
                let supported = sim.get("harness_ready").and_then(|v| v.as_bool()).unwrap_or(false);
                let tier = sim.get("tier").and_then(|v| v.as_str()).unwrap_or("unknown");
                let missing: Vec<String> = sim
                    .get("missing_mechanics")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                let note = if missing.is_empty() {
                    format!("tier={tier}: evaluated via krunkbots-harness")
                } else {
                    format!("tier={tier}: missing [{}]", missing.join(", "))
                };
                return ModeSummary {
                    mode_id,
                    harness_supported: supported,
                    note,
                };
            }
            let low = mode_id.to_ascii_lowercase();
            let supported = matches!(low.as_str(), "ffa" | "tdm" | "free_for_all" | "team_deathmatch" | "duel");
            ModeSummary {
                mode_id,
                harness_supported: supported,
                note: if supported {
                    "Evaluated via 1v1 combat analogue in krunkbots-harness".to_string()
                } else {
                    "Mode-specific objective rules not yet implemented in krunkbots-harness".to_string()
                },
            }
        })
        .collect()
}

fn apply_mode_selection(cfg: &mut CliConfig) -> Result<(), String> {
    if !cfg.list_modes && cfg.selected_mode.is_none() {
        return Ok(());
    }
    let manifest_path = cfg
        .modes_manifest
        .clone()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODES_MATRIX_PATH));
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read modes matrix {}: {e}", manifest_path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in modes matrix {}: {e}", manifest_path.display()))?;
    let modes = val
        .get("modes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing 'modes' array in {}", manifest_path.display()))?;

    if cfg.list_modes {
        println!(
            "{:<4} {:<10} {:<20} {:<18} {:<7} {:<28} {}",
            "ID", "KEY", "NAME", "SIM_TIER", "READY", "TRAIN_MAPS", "HELDOUT_MAPS"
        );
        for m in modes {
            let id = m.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
            let key = m.get("key").and_then(|v| v.as_str()).unwrap_or("?");
            let name = m.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            let tier = m
                .get("sim_support")
                .and_then(|s| s.get("tier"))
                .and_then(|v| v.as_str())
                .unwrap_or("?");
            let ready = m
                .get("sim_support")
                .and_then(|s| s.get("harness_ready"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tmaps: Vec<&str> = m
                .get("train_maps")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            let hmaps: Vec<&str> = m
                .get("heldout_maps")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            println!(
                "{:<4} {:<10} {:<20} {:<18} {:<7} {:<28} {}",
                id,
                key,
                name,
                tier,
                if ready { "yes" } else { "no" },
                tmaps.join(","),
                hmaps.join(",")
            );
        }
        std::process::exit(0);
    }

    if let Some(ref query) = cfg.selected_mode {
        let qlow = query.to_ascii_lowercase();
        let found = modes.iter().find(|m| {
            let id_match = m
                .get("id")
                .and_then(|v| v.as_u64())
                .map(|n| n.to_string() == qlow)
                .unwrap_or(false);
            let key_match = m
                .get("key")
                .and_then(|v| v.as_str())
                .map(|k| k.to_ascii_lowercase() == qlow)
                .unwrap_or(false);
            let name_match = m
                .get("name")
                .and_then(|v| v.as_str())
                .map(|n| n.to_ascii_lowercase() == qlow)
                .unwrap_or(false);
            id_match || key_match || name_match
        });
        let Some(entry) = found else {
            return Err(format!(
                "unknown --mode '{query}' (not found in {}); run --list-modes to see valid ids/keys",
                manifest_path.display()
            ));
        };
        let id = entry.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let key = entry.get("key").and_then(|v| v.as_str()).unwrap_or("?");
        let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        let tier = entry
            .get("sim_support")
            .and_then(|s| s.get("tier"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let ready = entry
            .get("sim_support")
            .and_then(|s| s.get("harness_ready"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let missing: Vec<&str> = entry
            .get("sim_support")
            .and_then(|s| s.get("missing_mechanics"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        if !ready && !cfg.allow_proxy_mode {
            return Err(format!(
                "mode {id}:{key} ({name}) is not harness_ready (tier={tier}; missing mechanics: [{}]). Pass --allow-proxy-mode to force combat-only proxy evaluation.",
                missing.join(", ")
            ));
        }
        if cfg.modes_manifest.is_none() {
            cfg.modes_manifest = Some(manifest_path);
        }
        if !cfg.explicit_train_maps {
            let tmaps: Vec<String> = entry
                .get("train_maps")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();
            if !tmaps.is_empty() {
                cfg.train_maps = tmaps;
            }
        }
        if !cfg.explicit_heldout_maps {
            let hmaps: Vec<String> = entry
                .get("heldout_maps")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();
            if !hmaps.is_empty() {
                cfg.heldout_maps = hmaps;
            }
        }
        cfg.selected_mode_label = Some(format!("{id}:{key} ({name})"));
        cfg.selected_mode_harness_ready = ready;
        cfg.selected_mode_missing = missing.iter().map(|s| s.to_string()).collect();
        eprintln!(
            "[mode] selected {id}:{key} ({name}, tier={tier}, harness_ready={ready}) train_maps=[{}] heldout_maps=[{}]",
            cfg.train_maps.join(","),
            cfg.heldout_maps.join(",")
        );
        if !ready && cfg.allow_proxy_mode {
            eprintln!(
                "WARNING: PROXY MODE EVALUATION ENABLED for {id}:{key} ({name}). harness_ready=false, missing mechanics: [{}]. Result is NOT a real mode evaluation (exit code will be 3).",
                cfg.selected_mode_missing.join(", ")
            );
        }
    }
    Ok(())
}

fn collect_host_info() -> HostInfo {
    let hostname = Command::new("uname")
        .arg("-n")
        .output()
        .ok()
        .and_then(|o| if o.status.success() { Some(String::from_utf8_lossy(&o.stdout).trim().to_string()) } else { None })
        .unwrap_or_else(|| "unknown".to_string());
    let arch = Command::new("uname")
        .arg("-m")
        .output()
        .ok()
        .and_then(|o| if o.status.success() { Some(String::from_utf8_lossy(&o.stdout).trim().to_string()) } else { None })
        .unwrap_or_else(|| "unknown".to_string());
    let loadavg = fs::read_to_string("/proc/loadavg")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let mut mem_total_kb = None;
    let mut mem_available_kb = None;
    if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                mem_total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                mem_available_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
            }
        }
    }
    let build_profile = if cfg!(debug_assertions) {
        "debug".to_string()
    } else {
        "release".to_string()
    };
    HostInfo {
        hostname,
        arch,
        loadavg,
        mem_total_kb,
        mem_available_kb,
        build_profile,
    }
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
    let id_a = SIM_PLAYER_ID_BASE + ((seed % 1000) as u32) * 2;
    let id_b = id_a + 1;

    let (p_a, mut drv_a) = spawn_driver(agent_a, id_a, 1, 0, seed, world, weapon_table, &players);
    players.push(p_a);
    let (p_b, mut drv_b) = spawn_driver(
        agent_b,
        id_b,
        2,
        0,
        seed.wrapping_add(17),
        world,
        weapon_table,
        &players,
    );
    players.push(p_b);

    let mut tr_a = EpisodeTracker::new(dt_s);
    let mut tr_b = EpisodeTracker::new(dt_s);
    let mut respawn_timer = [0.0f64; 2];
    let mut respawn_count = [0usize; 2];

    for tick in 0..ticks {
        let seq = (tick + 1) as u32;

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

        let (out_a, out_b) = if tick % 2 == 0 {
            let oa = drv_a.step_tick(&mut players, world, weapon_table, dt_s, seq);
            let ob = drv_b.step_tick(&mut players, world, weapon_table, dt_s, seq);
            (oa, ob)
        } else {
            let ob = drv_b.step_tick(&mut players, world, weapon_table, dt_s, seq);
            let oa = drv_a.step_tick(&mut players, world, weapon_table, dt_s, seq);
            (oa, ob)
        };

        // Record first-LOS contact honestly between the two alive players.
        if players[0].alive && players[1].alive {
            let eye0 = players[0].eye_pos();
            let eye1 = players[1].eye_pos();
            if has_line_of_sight(world, eye0, eye1) {
                tr_a.record_los_contact(tick);
            }
            if has_line_of_sight(world, eye1, eye0) {
                tr_b.record_los_contact(tick);
            }
        }

        // Resolve BOTH hitscans against the tick's pre-damage snapshot so simultaneous same-tick
        // trades are preserved and slot 0 does not get priority over slot 1.
        let shots = [
            (0usize, out_a.fired_this_tick),
            (1usize, out_b.fired_this_tick),
        ];
        let mut pending_hits = [(0usize, 0usize, 0i32); 2];
        let mut pending_len = 0usize;
        for (shooter_slot, fired) in shots {
            if !fired || !players[shooter_slot].alive {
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
            // Consume one round from the active magazine.
            if let Some(ammo) = shooter.ammos.get_mut(slot_idx) {
                if ammo.is_finite() {
                    *ammo = (*ammo - 1.0).max(0.0);
                }
            }
            let origin = shooter.eye_pos();
            let dir = weapon_fire_direction(shooter.yaw, shooter.pitch);
            let shooter_id = shooter.id;
            if let Some(hit) = resolve_hitscan_at(shooter_id, origin, dir, weapon, world, &players, None) {
                if let Some(v_slot) = players.iter().position(|p| p.id == hit.target_id && p.alive) {
                    let dmg = hit.damage.max(0);
                    pending_hits[pending_len] = (shooter_slot, v_slot, dmg);
                    pending_len += 1;
                    if shooter_slot == 0 {
                        tr_a.record_shot(tick, true, dmg);
                    } else {
                        tr_b.record_shot(tick, true, dmg);
                    }
                } else if shooter_slot == 0 {
                    tr_a.record_shot(tick, false, 0);
                } else {
                    tr_b.record_shot(tick, false, 0);
                }
            } else if shooter_slot == 0 {
                tr_a.record_shot(tick, false, 0);
            } else {
                tr_b.record_shot(tick, false, 0);
            }
        }

        // Apply all pending hitscan damage and deaths simultaneously.
        for &(shooter_slot, v_slot, dmg) in &pending_hits[..pending_len] {
            players[v_slot].health = (players[v_slot].health - dmg).max(0);
            if shooter_slot == 0 {
                tr_a.damage_dealt += i64::from(dmg);
                tr_b.record_damage_taken(tick);
            } else {
                tr_b.damage_dealt += i64::from(dmg);
                tr_a.record_damage_taken(tick);
            }
            if players[v_slot].health <= 0 && players[v_slot].alive {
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

fn run_benchmark(
    world: &SpatialWorld,
    map_name: &str,
    weapon_table: &[WeaponDef],
    agents: &[AgentKind],
    bench_ticks: usize,
    dt_s: f64,
) -> BenchReport {
    let mut per_agent = Vec::new();
    let mut total_ticks = 0usize;
    let total_t0 = Instant::now();

    for &agent in agents {
        let mut players: Vec<PlayerSim> = Vec::with_capacity(2);
        let id_a = SIM_PLAYER_ID_BASE + 900;
        let id_b = id_a + 1;
        let (p_a, mut drv_a) = spawn_driver(agent, id_a, 1, 0, 777, world, weapon_table, &players);
        players.push(p_a);
        let (p_b, _drv_b) = spawn_driver(
            AgentKind::GreedyWalkBaseline,
            id_b,
            2,
            0,
            794,
            world,
            weapon_table,
            &players,
        );
        players.push(p_b);

        let t0 = Instant::now();
        for tick in 0..bench_ticks {
            let seq = (tick + 1) as u32;
            let _ = drv_a.step_tick(&mut players, world, weapon_table, dt_s, seq);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let wall_ms = elapsed_s * 1000.0;
        let us_per_tick = (elapsed_s * 1_000_000.0) / (bench_ticks.max(1) as f64);
        let ticks_per_sec = (bench_ticks as f64) / elapsed_s.max(1e-9);
        per_agent.push(AgentBenchRow {
            agent: agent.as_str().to_string(),
            ticks_measured: bench_ticks,
            wall_ms,
            us_per_tick,
            ticks_per_sec,
        });
        total_ticks += bench_ticks;
    }

    let wall_s = total_t0.elapsed().as_secs_f64().max(1e-9);
    let ticks_per_sec = (total_ticks as f64) / wall_s;
    let episodes_per_sec = ticks_per_sec / 1800.0;
    let ms_per_1800_tick_episode = (1800.0 / ticks_per_sec.max(1e-9)) * 1000.0;

    BenchReport {
        timestamp_utc: utc_timestamp(),
        build_profile: if cfg!(debug_assertions) { "debug".to_string() } else { "release".to_string() },
        map: map_name.to_string(),
        ticks_per_episode: bench_ticks,
        total_episodes: agents.len(),
        total_ticks,
        wall_s,
        episodes_per_sec,
        ticks_per_sec,
        ms_per_1800_tick_episode,
        host: collect_host_info(),
        per_agent,
    }
}

fn git_rev(repo: &str, short: bool) -> String {
    let mut cmd = Command::new("git");
    cmd.args(["-C", repo, "rev-parse"]);
    if short {
        cmd.arg("--short");
    }
    cmd.arg("HEAD");
    cmd.output()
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

fn build_ablation_specs(cli_ablations: &[(String, PathBuf)]) -> Vec<AblationSpec> {
    if !cli_ablations.is_empty() {
        return cli_ablations
            .iter()
            .map(|(label, path)| {
                let sha = sha256_file(path);
                let exists = path.exists();
                AblationSpec {
                    label: label.clone(),
                    weights_path: Some(path.display().to_string()),
                    weights_sha256: sha,
                    status: if exists {
                        "provided_pending_eval".to_string()
                    } else {
                        "missing_file".to_string()
                    },
                    win_rate_wilson: None,
                    imperfection_rate: None,
                    human_likeness_prov: None,
                }
            })
            .collect();
    }
    vec![
        AblationSpec {
            label: "no_band (--target-imperfection-low 0.0 --target-imperfection-high 1.0 --imperfection-penalty 0.0)".to_string(),
            weights_path: None,
            weights_sha256: None,
            status: "pending_colab_checkpoint".to_string(),
            win_rate_wilson: None,
            imperfection_rate: None,
            human_likeness_prov: None,
        },
        AblationSpec {
            label: "default_band (--target-imperfection-low 0.03 --target-imperfection-high 0.10 --imperfection-penalty 0.40)".to_string(),
            weights_path: None,
            weights_sha256: None,
            status: "pending_colab_checkpoint".to_string(),
            win_rate_wilson: None,
            imperfection_rate: None,
            human_likeness_prov: None,
        },
        AblationSpec {
            label: "higher_band (--target-imperfection-low 0.15 --target-imperfection-high 0.25 --imperfection-penalty 0.40)".to_string(),
            weights_path: None,
            weights_sha256: None,
            status: "pending_colab_checkpoint".to_string(),
            win_rate_wilson: None,
            imperfection_rate: None,
            human_likeness_prov: None,
        },
        AblationSpec {
            label: "wider_band (--target-imperfection-low 0.01 --target-imperfection-high 0.20 --imperfection-penalty 0.40)".to_string(),
            weights_path: None,
            weights_sha256: None,
            status: "pending_colab_checkpoint".to_string(),
            win_rate_wilson: None,
            imperfection_rate: None,
            human_likeness_prov: None,
        },
    ]
}

fn fmt_p(p: f64) -> String {
    if p < 1e-4 {
        format!("{p:.2e}")
    } else {
        format!("{p:.4}")
    }
}

fn render_markdown(report: &RunReport) -> String {
    let mut md = String::new();
    if report.manifest.proxy_mode {
        md.push_str("# WARNING: PROXY MODE EVALUATION (NOT A REAL MODE RESULT)\n\n");
        md.push_str(&format!(
            "> **PROXY MODE**: `{}` is **NOT `harness_ready`** (`allow_proxy_mode=true`, `proxy_mode=true`, exit code `3`). Missing mechanics: `[{}]`. This report is a combat-only proxy run and **MUST NOT** be presented as a real result for that mode.\n\n",
            report.manifest.mode_label.as_deref().unwrap_or("unknown"),
            report.manifest.mode_missing_mechanics.join(", ")
        ));
    }
    md.push_str("# KrunkNative Bot Validation Report\n\n");
    md.push_str(&format!(
        "- Proxy mode: `{}` (`allow_proxy_mode={}`, `mode_harness_ready={}`)\n",
        report.manifest.proxy_mode,
        report.manifest.allow_proxy_mode,
        report.manifest.mode_harness_ready
    ));
    md.push_str(&format!(
        "- Imperfection dwell rule: `{}`\n",
        report.manifest.imperfection_dwell_rule
    ));
    md.push_str(&format!(
        "- MovementLikeness (formerly HumanLikeness): movement/timing match ONLY vs `{}` (sha256: `{}`), `includes_combat={}` — NOT comparable across different reference files and NOT a combat score.\n",
        report.reference_id,
        report.manifest.dataset_reference_sha256.as_deref().unwrap_or("none"),
        report.manifest.movement_likeness_includes_combat
    ));
    md.push_str(&format!("- Timestamp (UTC): `{}`\n", report.timestamp_utc));
    md.push_str(&format!("- KrunkRust commit: `{}`\n", report.manifest.krunkrust_commit_full));
    md.push_str(&format!("- krunkbots commit: `{}`\n", report.manifest.krunkbots_commit_full));
    md.push_str(&format!(
        "- Reference distribution: `{}` (provisional: `{}`, sha256: `{}`)\n",
        report.reference_id,
        report.reference_provisional,
        report.manifest.dataset_reference_sha256.as_deref().unwrap_or("none")
    ));
    md.push_str(&format!(
        "- Weights: `{}` (sha256: `{}`)\n",
        report.manifest.weights_path.as_deref().unwrap_or("embedded_default_tactical"),
        report.manifest.weights_sha256.as_deref().unwrap_or("embedded")
    ));
    md.push_str(&format!(
        "- Tick budget: `{}` ticks per episode (`{:.1} s` at `{} Hz`), swap sides: `{}`\n",
        report.tick_budget, report.episode_duration_s, report.tick_rate_hz, report.swap_sides
    ));
    md.push_str(&format!("- Train maps: `{}`\n", report.train_maps.join(", ")));
    md.push_str(&format!("- Held-out maps: `{}`\n", report.heldout_maps.join(", ")));
    md.push_str(&format!(
        "- Seeds: `{}`\n",
        report.seeds.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")
    ));
    md.push_str(&format!(
        "- Host: `{}` (`{}`), build: `{}`, loadavg: `{}`\n",
        report.manifest.host.hostname,
        report.manifest.host.arch,
        report.manifest.host.build_profile,
        report.manifest.host.loadavg
    ));
    if let Some(ref raw) = report.manifest.raw_output_path {
        md.push_str(&format!("- Raw per-run JSON: `{}`\n", raw));
    }
    md.push_str(&format!("- Trained policy status: {}\n\n", report.waiting_on_trained_policy));

    md.push_str("## CS2 Baseline Disclosure\n\n");
    md.push_str(&format!("- Method: {}\n", report.cs2_baseline_option));
    md.push_str(&format!("- {}\n\n", report.cs2_baseline_note));

    md.push_str("## Proof Scoreboard (vs `cs2_proxy_expert`)\n\n");
    md.push_str("| Agent | W-D-L (n) | WinRate [95% Wilson] | Beats `cs2_proxy_expert`? | Paired Kill Diff [95% CI] | Paired t p-val | Cohen d_z | Sign p-val | MovementLikeness (no combat) | Tag |\n");
    md.push_str("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |\n");
    for row in &report.leaderboard {
        let wr = &row.intervals.win_rate_wilson;
        let hl = &row.intervals.human_likeness_prov;
        let (beats, kdiff, tp, dz, sp) = if row.agent == "cs2_proxy_expert" {
            ("BASELINE".to_string(), "n/a".to_string(), "n/a".to_string(), "n/a".to_string(), "n/a".to_string())
        } else {
            let cell = report.pairwise.iter().find(|c| {
                (c.agent_a == row.agent && c.agent_b == "cs2_proxy_expert")
                    || (c.agent_b == row.agent && c.agent_a == "cs2_proxy_expert")
            });
            if let Some(c) = cell {
                let sign = if c.agent_a == row.agent { 1.0 } else { -1.0 };
                let mean_d = sign * c.kill_diff_paired.mean_diff;
                let lo = if sign > 0.0 { c.kill_diff_paired.ci95_low } else { -c.kill_diff_paired.ci95_high };
                let hi = if sign > 0.0 { c.kill_diff_paired.ci95_high } else { -c.kill_diff_paired.ci95_low };
                let dz_v = sign * c.kill_diff_paired.cohens_dz;
                let verdict = if c.kill_diff_paired.t_p_two_sided < 0.05 && mean_d > 0.0 {
                    "YES (p<0.05)"
                } else if c.kill_diff_paired.t_p_two_sided < 0.05 && mean_d < 0.0 {
                    "NO (loses, p<0.05)"
                } else {
                    "NO (inconclusive)"
                };
                (
                    verdict.to_string(),
                    format!("{:+.2} [{:+.2}, {:+.2}]", mean_d, lo, hi),
                    fmt_p(c.kill_diff_paired.t_p_two_sided),
                    format!("{:+.2}", dz_v),
                    fmt_p(c.kill_diff_paired.sign_p_two_sided),
                )
            } else {
                ("NO (not paired)".to_string(), "n/a".to_string(), "n/a".to_string(), "n/a".to_string(), "n/a".to_string())
            }
        };
        md.push_str(&format!(
            "| `{}` | {}-{}-{} ({}) | {:.1}% [{:.1}%, {:.1}%] | {} | {} | {} | {} | {} | {:.3} [{:.3}, {:.3}] | `{}` |\n",
            row.agent,
            row.wins,
            row.draws,
            row.losses,
            row.rounds_played,
            wr.rate * 100.0,
            wr.ci95_low * 100.0,
            wr.ci95_high * 100.0,
            beats,
            kdiff,
            tp,
            dz,
            sp,
            hl.mean,
            hl.ci95_low,
            hl.ci95_high,
            row.human_likeness_tag
        ));
    }

    md.push_str("\n## Per-Metric Breakdown (95% Confidence Intervals)\n\n");
    md.push_str("| Agent | n | K/D [95% CI] | Damage/Rd [95% CI] | TopSpd u/s [95% CI] | JumpErr ms [95% CI] | LandAcc [95% CI] | ImpRate [95% CI] | TTFD s [95% CI] (died/cens) | MovementLike (no combat) [95% CI] | Tag |\n");
    md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n");
    for row in &report.leaderboard {
        let iv = &row.intervals;
        md.push_str(&format!(
            "| `{}` | {} | {:.2} [{:.2}, {:.2}] | {:.1} [{:.1}, {:.1}] | {:.1} [{:.1}, {:.1}] | {:.1} [{:.1}, {:.1}] | {:.1}% [{:.1}%, {:.1}%] | {:.1}% [{:.1}%, {:.1}%] | {:.1} [{:.1}, {:.1}] ({}/{}) | {:.3} [{:.3}, {:.3}] | `{}` |\n",
            row.agent,
            row.rounds_played,
            iv.kd_ratio.mean, iv.kd_ratio.ci95_low, iv.kd_ratio.ci95_high,
            iv.damage_per_round.mean, iv.damage_per_round.ci95_low, iv.damage_per_round.ci95_high,
            iv.top_speed_ups.mean, iv.top_speed_ups.ci95_low, iv.top_speed_ups.ci95_high,
            iv.jump_interval_error_ms.mean, iv.jump_interval_error_ms.ci95_low, iv.jump_interval_error_ms.ci95_high,
            iv.landing_accuracy.mean * 100.0, iv.landing_accuracy.ci95_low * 100.0, iv.landing_accuracy.ci95_high * 100.0,
            iv.imperfection_rate.mean * 100.0, iv.imperfection_rate.ci95_low * 100.0, iv.imperfection_rate.ci95_high * 100.0,
            iv.time_to_first_death_s.mean, iv.time_to_first_death_s.ci95_low, iv.time_to_first_death_s.ci95_high,
            iv.ttfd_died_episodes, iv.ttfd_censored_episodes,
            iv.human_likeness_prov.mean, iv.human_likeness_prov.ci95_low, iv.human_likeness_prov.ci95_high,
            row.human_likeness_tag
        ));
    }

    md.push_str("\n## Anti-Overfit Check (Train Maps vs Held-Out Maps)\n\n");
    md.push_str("| Agent | WR Train | WR Held-Out | Delta (pp) | LandAcc Train | LandAcc Held-Out | Delta (pp) | TopSpd Train | TopSpd Held-Out | Delta (%) | HumanLike Train | HumanLike Held-Out | Tag | Flag |\n");
    md.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |\n");
    for row in &report.leaderboard {
        let o = &row.overfit;
        md.push_str(&format!(
            "| `{}` | {:.1}% | {:.1}% | {:+.1} | {:.1}% | {:.1}% | {:+.1} | {:.1} | {:.1} | {:+.1}% | {:.3} | {:.3} | `{}` | {} |\n",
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
            row.human_likeness_tag,
            if o.overfit_flag { "OVERFIT_ALERT" } else { "PASS" }
        ));
    }

    md.push_str("\n## Head-to-Head Pairwise Matrix (Side-Swapped Paired Episodes)\n\n");
    md.push_str("| Matchup (A vs B) | n | A-D-B | A WinRate [95% Wilson] | Kills (A vs B) | Paired Kill Diff (A-B) [95% CI] | t p-val | Cohen d_z | Sign p-val |\n");
    md.push_str("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for c in &report.pairwise {
        md.push_str(&format!(
            "| `{}` vs `{}` | {} | {}-{}-{} | {:.1}% [{:.1}%, {:.1}%] | {} vs {} | {:+.2} [{:+.2}, {:+.2}] | {} | {:+.2} | {} |\n",
            c.agent_a, c.agent_b, c.episodes,
            c.wins_a, c.draws, c.wins_b,
            c.win_rate_a_wilson.rate * 100.0,
            c.win_rate_a_wilson.ci95_low * 100.0,
            c.win_rate_a_wilson.ci95_high * 100.0,
            c.kills_a, c.kills_b,
            c.kill_diff_paired.mean_diff,
            c.kill_diff_paired.ci95_low,
            c.kill_diff_paired.ci95_high,
            fmt_p(c.kill_diff_paired.t_p_two_sided),
            c.kill_diff_paired.cohens_dz,
            fmt_p(c.kill_diff_paired.sign_p_two_sided)
        ));
    }

    md.push_str("\n## Imperfection-Band Ablations\n\n");
    md.push_str("| Ablation | Status | Weights SHA-256 |\n");
    md.push_str("| --- | --- | --- |\n");
    for ab in &report.ablations {
        md.push_str(&format!(
            "| `{}` | `{}` | `{}` |\n",
            ab.label,
            ab.status,
            ab.weights_sha256.as_deref().unwrap_or("pending")
        ));
    }

    md.push_str("\n## Modes Coverage\n\n");
    md.push_str("| Mode | Harness Supported | Note |\n");
    md.push_str("| --- | --- | --- |\n");
    for m in &report.modes {
        md.push_str(&format!(
            "| `{}` | `{}` | {} |\n",
            m.mode_id, m.harness_supported, m.note
        ));
    }

    if let Some(ref b) = report.bench {
        md.push_str("\n## Harness Throughput Benchmark\n\n");
        md.push_str(&format!(
            "- Build: `{}` | Map: `{}` | Total ticks: `{}` | Wall: `{:.3} s` | `{:.2}` eps/s | `{:.0}` ticks/s | `{:.1} ms` per 1800-tick episode | Loadavg: `{}`\n\n",
            b.build_profile, b.map, b.total_ticks, b.wall_s, b.episodes_per_sec, b.ticks_per_sec, b.ms_per_1800_tick_episode, b.host.loadavg
        ));
        md.push_str("| Agent | Ticks | Wall (ms) | us/tick | ticks/s |\n");
        md.push_str("| --- | ---: | ---: | ---: | ---: |\n");
        for row in &b.per_agent {
            md.push_str(&format!(
                "| `{}` | {} | {:.1} | {:.2} | {:.0} |\n",
                row.agent, row.ticks_measured, row.wall_ms, row.us_per_tick, row.ticks_per_sec
            ));
        }
    }

    md.push_str("\n## Agent Implementations\n\n");
    for row in &report.leaderboard {
        md.push_str(&format!("- `{}`: {}\n", row.agent, row.description));
    }

    md
}

fn main() -> Result<(), String> {
    let mut cfg = parse_args()?;
    apply_mode_selection(&mut cfg)?;
    let dt_s = 1.0 / f64::from(DEFAULT_TICK_RATE_HZ);
    let weapon_table = default_weapon_table();

    if cfg.squad_eval {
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
        let report = squad::run_squad_eval_suite(
            &loaded_maps,
            &weapon_table,
            &cfg.seeds,
            cfg.squad_size,
            cfg.ticks,
            dt_s,
            cfg.squad_objective,
            utc_timestamp(),
        );
        let json_text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize squad report: {e}"))?;
        if let Some(ref p) = cfg.json_out {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(p, &json_text).map_err(|e| format!("failed to write {}: {e}", p.display()))?;
        }
        println!("{json_text}");
        return Ok(());
    }

    if cfg.bench_only {
        let map_name = cfg
            .train_maps
            .first()
            .cloned()
            .unwrap_or_else(|| "burg".to_string());
        let world = SpatialWorld::load_map(&map_name)
            .map_err(|e| format!("failed to load bench map '{map_name}': {e}"))?;
        let bench = run_benchmark(&world, &map_name, &weapon_table, &cfg.agents, cfg.bench_ticks, dt_s);
        let json_text = serde_json::to_string_pretty(&bench)
            .map_err(|e| format!("failed to serialize bench json: {e}"))?;
        if let Some(ref p) = cfg.json_out {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(p, &json_text).map_err(|e| format!("failed to write {}: {e}", p.display()))?;
        }
        println!("{json_text}");
        return Ok(());
    }

    let reference = ReferenceDistribution::load(&cfg.reference_path)?;
    let reference_sha256 = sha256_file(&cfg.reference_path);
    if let Some(ref expected) = cfg.expected_reference_sha256 {
        let actual = reference_sha256.as_deref().unwrap_or("");
        if actual != expected {
            return Err(format!(
                "reference SHA-256 mismatch for {}: expected '{expected}', got '{actual}'",
                cfg.reference_path.display()
            ));
        }
    }
    let weights_sha256 = cfg.weights_path.as_deref().and_then(sha256_file);
    let modes_manifest_sha256 = cfg.modes_manifest.as_deref().and_then(sha256_file);

    let weights_tag = if let Some(ref wpath) = cfg.weights_path {
        init_global_policy_from_path(wpath)
            .map_err(|e| format!("failed to load weights {}: {e}", wpath.display()))?;
        weights_sha256
            .as_deref()
            .map(|h| format!("sha256:{}", &h[..12]))
            .unwrap_or_else(|| "custom_weights".to_string())
    } else {
        "embedded_default_tactical".to_string()
    };

    let krunkrust_commit_full = git_rev("/home/dev/src/KrunkRust", false);
    let krunkbots_commit_full = git_rev("/home/dev/src/krunkbots", false);
    let krunkrust_commit = git_rev("/home/dev/src/KrunkRust", true);
    let krunkbots_commit = git_rev("/home/dev/src/krunkbots", true);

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
        ep_kd: Vec<f64>,
        ep_dmg: Vec<f64>,
        ep_top_spd: Vec<f64>,
        ep_jump_err: Vec<f64>,
        ep_land_acc: Vec<f64>,
        ep_imp: Vec<f64>,
        ep_hl: Vec<f64>,
        ep_ttfd: Vec<f64>,
        ttfd_died: usize,
        ttfd_censored: usize,
        ep_aim_acc: Vec<f64>,
        ep_ttfc: Vec<f64>,
        ep_dmg_eng: Vec<f64>,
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
                ep_kd: Vec::new(),
                ep_dmg: Vec::new(),
                ep_top_spd: Vec::new(),
                ep_jump_err: Vec::new(),
                ep_land_acc: Vec::new(),
                ep_imp: Vec::new(),
                ep_hl: Vec::new(),
                ep_ttfd: Vec::new(),
                ttfd_died: 0,
                ttfd_censored: 0,
                ep_aim_acc: Vec::new(),
                ep_ttfc: Vec::new(),
                ep_dmg_eng: Vec::new(),
            },
        );
    }

    let mut episodes: Vec<EpisodeRow> = Vec::new();
    let mut pairwise: Vec<PairwiseCell> = Vec::new();
    let sides: &[bool] = if cfg.swap_sides { &[false, true] } else { &[false] };

    let mut pairs: Vec<(AgentKind, AgentKind)> = Vec::new();
    for i in 0..cfg.agents.len() {
        for j in (i + 1)..cfg.agents.len() {
            pairs.push((cfg.agents[i], cfg.agents[j]));
        }
    }
    let mut jobs: Vec<(usize, usize, u64, bool)> = Vec::with_capacity(
        pairs.len() * loaded_maps.len() * cfg.seeds.len() * sides.len(),
    );
    for pair_idx in 0..pairs.len() {
        for map_idx in 0..loaded_maps.len() {
            for &seed in &cfg.seeds {
                for &swapped in sides {
                    jobs.push((pair_idx, map_idx, seed, swapped));
                }
            }
        }
    }
    let job_results: Vec<(EpisodeTracker, EpisodeTracker, ComputedMetrics, ComputedMetrics)> = jobs
        .par_iter()
        .map(|&(pair_idx, map_idx, seed, swapped)| {
            let (a, b) = pairs[pair_idx];
            let world = &loaded_maps[map_idx].2;
            let (tr_first, tr_second) = if !swapped {
                run_h2h_episode(world, &weapon_table, a, b, seed, cfg.ticks, dt_s)
            } else {
                let (tb, ta) = run_h2h_episode(world, &weapon_table, b, a, seed, cfg.ticks, dt_s);
                (ta, tb)
            };
            let m_a = compute_metrics(&tr_first, &reference);
            let m_b = compute_metrics(&tr_second, &reference);
            (tr_first, tr_second, m_a, m_b)
        })
        .collect();

    let jobs_per_pair = loaded_maps.len() * cfg.seeds.len() * sides.len();
    for (pair_idx, &(a, b)) in pairs.iter().enumerate() {
        let mut p_wins_a = 0usize;
        let mut p_wins_b = 0usize;
        let mut p_draws = 0usize;
        let mut p_kills_a = 0u32;
        let mut p_kills_b = 0u32;
        let mut score_diffs = Vec::with_capacity(jobs_per_pair);
        let mut kill_diffs = Vec::with_capacity(jobs_per_pair);
        let mut dmg_diffs = Vec::with_capacity(jobs_per_pair);

        let start = pair_idx * jobs_per_pair;
        for offset in 0..jobs_per_pair {
            let (_, map_idx, seed, swapped) = jobs[start + offset];
            let (split, map_name, _) = &loaded_maps[map_idx];
            let (tr_first, tr_second, m_a, m_b) = &job_results[start + offset];

            let (score_a, winner) = if tr_first.kills > tr_second.kills {
                p_wins_a += 1;
                (1.0, a.as_str().to_string())
            } else if tr_second.kills > tr_first.kills {
                p_wins_b += 1;
                (-1.0, b.as_str().to_string())
            } else {
                p_draws += 1;
                (0.0, "draw".to_string())
            };
            p_kills_a += tr_first.kills;
            p_kills_b += tr_second.kills;
            score_diffs.push(score_a);
            kill_diffs.push(f64::from(tr_first.kills) - f64::from(tr_second.kills));
            dmg_diffs.push((tr_first.damage_dealt - tr_second.damage_dealt) as f64);

            let is_train = split == "train";
            for (agent, tr, m, won, drew) in [
                (a, tr_first, m_a, tr_first.kills > tr_second.kills, tr_first.kills == tr_second.kills),
                (b, tr_second, m_b, tr_second.kills > tr_first.kills, tr_second.kills == tr_first.kills),
            ] {
                let acc = accums.get_mut(&agent).unwrap();
                acc.overall.merge_from(tr);
                if is_train {
                    acc.train.merge_from(tr);
                    acc.train_rounds += 1;
                } else {
                    acc.heldout.merge_from(tr);
                    acc.heldout_rounds += 1;
                }
                if won {
                    acc.wins += 1;
                    if is_train { acc.train_wins += 1; } else { acc.heldout_wins += 1; }
                } else if drew {
                    acc.draws += 1;
                    if is_train { acc.train_draws += 1; } else { acc.heldout_draws += 1; }
                } else {
                    acc.losses += 1;
                }
                acc.ep_kd.push(m.kd_ratio);
                acc.ep_dmg.push(m.damage_per_round);
                acc.ep_top_spd.push(m.top_speed_ups);
                acc.ep_jump_err.push(m.jump_interval_error_ms);
                acc.ep_land_acc.push(m.landing_accuracy);
                acc.ep_imp.push(m.imperfection_rate);
                acc.ep_hl.push(m.human_likeness_score);
                acc.ep_ttfd.push(m.time_to_first_death_s);
                acc.ep_aim_acc.push(m.aim_accuracy);
                acc.ep_ttfc.push(m.time_to_first_contact_s);
                acc.ep_dmg_eng.push(m.damage_per_engagement);
                if m.died_in_episode {
                    acc.ttfd_died += 1;
                } else {
                    acc.ttfd_censored += 1;
                }
            }

            episodes.push(EpisodeRow {
                split: split.clone(),
                map: map_name.clone(),
                seed,
                side_swapped: swapped,
                agent_a: a.as_str().to_string(),
                agent_b: b.as_str().to_string(),
                ticks: cfg.ticks,
                kills_a: tr_first.kills,
                kills_b: tr_second.kills,
                damage_a: tr_first.damage_dealt,
                damage_b: tr_second.damage_dealt,
                winner,
                metrics_a: m_a.clone(),
                metrics_b: m_b.clone(),
            });
        }

        let ep_count = p_wins_a + p_wins_b + p_draws;
        let wr_a = WilsonInterval::compute(p_wins_a as f64 + 0.5 * p_draws as f64, ep_count);
        pairwise.push(PairwiseCell {
            agent_a: a.as_str().to_string(),
            agent_b: b.as_str().to_string(),
            episodes: ep_count,
            wins_a: p_wins_a,
            wins_b: p_wins_b,
            draws: p_draws,
            kills_a: p_kills_a,
            kills_b: p_kills_b,
            win_rate_a_wilson: wr_a,
            score_diff_paired: PairedTest::compute(&score_diffs),
            kill_diff_paired: PairedTest::compute(&kill_diffs),
            damage_diff_paired: PairedTest::compute(&dmg_diffs),
            kill_diff_holm_p: 1.0,
        });
    }

    let raw_kill_ps: Vec<f64> = pairwise.iter().map(|c| c.kill_diff_paired.t_p_two_sided).collect();
    let holm_kill_ps = holm_bonferroni(&raw_kill_ps);
    for (c, hp) in pairwise.iter_mut().zip(holm_kill_ps.into_iter()) {
        c.kill_diff_holm_p = hp;
    }

    let hl_tag = if reference.provisional { "PROV" } else { "REAL" };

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
                AgentKind::Cs2ProxyHard => format!("kb:{krunkbots_commit}/cs2_proxy_hard_v1"),
                AgentKind::Cs2ProxyExpert => format!("kb:{krunkbots_commit}/cs2_proxy_expert_v1"),
            };

            let intervals = AgentMetricIntervals {
                win_rate_wilson: WilsonInterval::compute(acc.wins as f64 + 0.5 * acc.draws as f64, rounds),
                decisive_win_rate_wilson: WilsonInterval::compute(acc.wins as f64, acc.wins + acc.losses),
                kd_ratio: MeanInterval::compute(&acc.ep_kd),
                damage_per_round: MeanInterval::compute(&acc.ep_dmg),
                top_speed_ups: MeanInterval::compute(&acc.ep_top_spd),
                jump_interval_error_ms: MeanInterval::compute(&acc.ep_jump_err),
                landing_accuracy: MeanInterval::compute(&acc.ep_land_acc),
                imperfection_rate: MeanInterval::compute(&acc.ep_imp),
                human_likeness_prov: MeanInterval::compute(&acc.ep_hl),
                time_to_first_death_s: MeanInterval::compute(&acc.ep_ttfd),
                ttfd_died_episodes: acc.ttfd_died,
                ttfd_censored_episodes: acc.ttfd_censored,
                aim_accuracy: MeanInterval::compute(&acc.ep_aim_acc),
                time_to_first_contact_s: MeanInterval::compute(&acc.ep_ttfc),
                damage_per_engagement: MeanInterval::compute(&acc.ep_dmg_eng),
            };

            let kd_ratio_pooled = (acc.overall.kills as f64) / (acc.overall.deaths.max(1) as f64);

            LeaderboardRow {
                agent: a.as_str().to_string(),
                description: a.description().to_string(),
                version_or_weights_hash: version_hash,
                rounds_played: rounds,
                wins: acc.wins,
                draws: acc.draws,
                losses: acc.losses,
                win_rate,
                kd_ratio_pooled,
                human_likeness_tag: hl_tag.to_string(),
                intervals,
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

    let ts = utc_timestamp();
    let run_id = format!("run_{}_{}", ts.replace([':', '-'], ""), krunkbots_commit);
    let raw_output_path = cfg.archive_dir.as_ref().map(|d| d.join(format!("{run_id}.json")).display().to_string());

    let proxy_mode = cfg.allow_proxy_mode && !cfg.selected_mode_harness_ready;
    let manifest = ReproManifest {
        run_id,
        timestamp_utc: ts.clone(),
        krunkbots_commit_full,
        krunkrust_commit_full,
        dataset_reference_path: cfg.reference_path.display().to_string(),
        dataset_reference_sha256: reference_sha256,
        weights_path: cfg.weights_path.as_ref().map(|p| p.display().to_string()),
        weights_sha256,
        modes_manifest_path: cfg.modes_manifest.as_ref().map(|p| p.display().to_string()),
        modes_manifest_sha256,
        cli_args: env::args().collect(),
        seeds: cfg.seeds.clone(),
        train_maps: cfg.train_maps.clone(),
        heldout_maps: cfg.heldout_maps.clone(),
        tick_rate_hz: DEFAULT_TICK_RATE_HZ,
        tick_budget: cfg.ticks,
        swap_sides: cfg.swap_sides,
        allow_proxy_mode: cfg.allow_proxy_mode,
        proxy_mode,
        mode_harness_ready: cfg.selected_mode_harness_ready,
        mode_label: cfg.selected_mode_label.clone(),
        mode_missing_mechanics: cfg.selected_mode_missing.clone(),
        imperfection_dwell_rule: format!(
            "dwell_ms < {:.1} || dwell_ms > {:.1} (matches trainer.py; at 30 Hz, 1-2 ticks = human-paced, 0 ticks or >=3 ticks = imperfect)",
            metrics::IMPERFECTION_DWELL_MIN_MS,
            metrics::IMPERFECTION_DWELL_MAX_MS
        ),
        movement_likeness_includes_combat: false,
        host: collect_host_info(),
        raw_output_path: raw_output_path.clone(),
    };

    let waiting_msg = if cfg.weights_path.is_some() {
        format!("Custom trained weights loaded ({weights_tag}).")
    } else {
        "Waiting on trained .krbot weights from Colab Training Seat (python/) and kr-bots runtime crate; simbots_pro_nn currently runs embedded BotPolicyNet default_tactical weights. Pass --weights <path.krbot> to evaluate trained checkpoints.".to_string()
    };

    let modes = load_modes_manifest(cfg.modes_manifest.as_deref());
    let ablations = build_ablation_specs(&cfg.ablations);

    let report = RunReport {
        timestamp_utc: ts,
        krunkrust_commit,
        krunkbots_commit,
        tick_rate_hz: DEFAULT_TICK_RATE_HZ,
        tick_budget: cfg.ticks,
        episode_duration_s: (cfg.ticks as f64) * dt_s,
        swap_sides: cfg.swap_sides,
        train_maps: cfg.train_maps,
        heldout_maps: cfg.heldout_maps,
        seeds: cfg.seeds,
        reference_id: reference.reference_id,
        reference_provisional: reference.provisional,
        reference_warning: reference.warning,
        cs2_baseline_option: "Option B (CS2-behaviour proxy, NOT Valve's CS2 bots)".to_string(),
        cs2_baseline_note: "This comparison is not apples to apples: cs2_proxy_hard and cs2_proxy_expert encode documented Source/CS2 botprofile.db parameters (ReactionTime, AttackDelay, AimFocusInitial/Decay/OffsetScale/Interval, ADAD counter-strafing, 3-4 round burst discipline, zero bhop) inside KrunkRust's 30 Hz physics and weapon table rather than Valve's CS2 engine.".to_string(),
        waiting_on_trained_policy: waiting_msg,
        modes,
        manifest,
        leaderboard,
        pairwise,
        ablations,
        bench: None,
        episodes,
    };

    let md = render_markdown(&report);
    let json_text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("failed to serialize json: {e}"))?;

    if let Some(ref raw_path) = raw_output_path {
        let p = Path::new(raw_path);
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(p, &json_text).map_err(|e| format!("failed to write {}: {e}", p.display()))?;
    }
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
    if let Some(ref sg_path) = cfg.skill_gap_path {
        match skill_gap::evaluate_and_print(
            sg_path,
            cfg.selected_mode.as_deref(),
            &report.leaderboard,
            &report.pairwise,
        )? {
            skill_gap::GateOutcome::Pass => {}
            skill_gap::GateOutcome::Fail => std::process::exit(2),
            skill_gap::GateOutcome::BlockedNonActive => std::process::exit(3),
        }
    }
    if report.manifest.proxy_mode {
        eprintln!(
            "WARNING: exiting with code 3 because this run used --allow-proxy-mode on non-harness_ready mode '{}'.",
            report.manifest.mode_label.as_deref().unwrap_or("unknown")
        );
        std::process::exit(3);
    }
    Ok(())
}
