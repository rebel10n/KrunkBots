use kr_rl_env::{
    run_champion_suite_with_modes38, write_json_atomic, DEFAULT_CHAMPION_WEIGHTS,
    DEFAULT_CS2_KRDEMO, DEFAULT_MODES38_KRDEMO, DEFAULT_STAGED_JSON, DEFAULT_SUBZERO_KNCAP,
    NUM_MODES,
};
use std::env;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_CURVE_JSON: &str = "/var/tmp/krunk-data/publish_stage/rl_saturation_curve.json";

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn split_top_level_objects(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    let mut start: Option<usize> = None;
    for (i, ch) in inner.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start.take() {
                        out.push(inner[s..=i].to_string());
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn point_matches_epoch(obj: &str, epoch: u64) -> bool {
    let pat = format!("\"epoch\": {},", epoch);
    let pat2 = format!("\"epoch\":{},", epoch);
    obj.contains(&pat) || obj.contains(&pat2)
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", h)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("kr-rl-env-bench [weights] [cs2_krdemo] [out_json]");
        println!("  --weights <path>        KRBOT1 weights path (default champion.krbot)");
        println!("  --cs2-krdemo <path>     CS2 KRDEMO1 shard path");
        println!("  --modes38-krdemo <path> All-38-modes KRDEMO1 shard path");
        println!("  --subzero-kncap <path>  Subzero KNCAP1 capture path");
        println!("  --out <path>            Reward breakdown JSON output path");
        println!("  --append-curve <path>   Append epoch point to rl_saturation_curve.json");
        println!("  --epoch <N>             Epoch index for curve logging (default 0)");
        println!("  --round-id <ID>         Round identifier (default live-champion)");
        println!("  --krunker-wr <PCT>      Heldout Krunker WR pct (default: suite report win rate)");
        println!("  --gpu-epochs <N>        Completed Colab GPU epochs (default 0)");
        return;
    }

    let has_flags = args.get(1).map(|a| a.starts_with("--")).unwrap_or(false);
    let weights = arg_val(&args, "--weights").unwrap_or_else(|| {
        if !has_flags {
            args.get(1)
                .cloned()
                .unwrap_or_else(|| DEFAULT_CHAMPION_WEIGHTS.to_string())
        } else {
            DEFAULT_CHAMPION_WEIGHTS.to_string()
        }
    });
    let cs2_krdemo = arg_val(&args, "--cs2-krdemo").unwrap_or_else(|| {
        if !has_flags {
            args.get(2)
                .cloned()
                .unwrap_or_else(|| DEFAULT_CS2_KRDEMO.to_string())
        } else {
            DEFAULT_CS2_KRDEMO.to_string()
        }
    });
    let modes38_krdemo = arg_val(&args, "--modes38-krdemo")
        .unwrap_or_else(|| DEFAULT_MODES38_KRDEMO.to_string());
    let subzero_kncap =
        arg_val(&args, "--subzero-kncap").unwrap_or_else(|| DEFAULT_SUBZERO_KNCAP.to_string());
    let out_json = arg_val(&args, "--out").unwrap_or_else(|| {
        if !has_flags {
            args.get(3)
                .cloned()
                .unwrap_or_else(|| DEFAULT_STAGED_JSON.to_string())
        } else {
            DEFAULT_STAGED_JSON.to_string()
        }
    });

    let report = run_champion_suite_with_modes38(
        &weights,
        &cs2_krdemo,
        &modes38_krdemo,
        &subzero_kncap,
    )
    .expect("champion suite failed");
    let json = report.to_json();
    write_json_atomic(Path::new(&out_json), &json).expect("atomic JSON write failed");

    if let Some(curve_path) = arg_val(&args, "--append-curve").or_else(|| {
        if args.iter().any(|a| a == "--append-curve-default") {
            Some(DEFAULT_CURVE_JSON.to_string())
        } else {
            None
        }
    }) {
        let epoch: u64 = arg_val(&args, "--epoch")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let round_id = arg_val(&args, "--round-id").unwrap_or_else(|| "live-champion".to_string());
        let krunker_wr: f64 = arg_val(&args, "--krunker-wr")
            .and_then(|s| s.parse().ok())
            .unwrap_or(report.nextbot_h2h.champion.win_rate_pct);
        let gpu_epochs: u64 = arg_val(&args, "--gpu-epochs")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let ts_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let weights_tag = fs::read(&weights)
            .map(|b| fnv1a_hex(&b))
            .unwrap_or_else(|_| "missing".to_string());

        let modes38_met =
            report.modes38_covered == NUM_MODES && report.modes38_mean_action_agreement >= 0.70;

        let ch = &report.nextbot_h2h.champion;
        let nb = &report.nextbot_h2h.nextbot;
        let point = format!(
            concat!(
                "    {{\n",
                "      \"epoch\": {},\n",
                "      \"gpu_epochs\": {},\n",
                "      \"round_id\": \"{}\",\n",
                "      \"timestamp_unix\": {},\n",
                "      \"weights_fnv1a64\": \"{}\",\n",
                "      \"parity_obs\": {:.3e},\n",
                "      \"parity_act\": {:.3e},\n",
                "      \"steps_per_sec\": {:.1},\n",
                "      \"aim_composite_pct\": {:.2},\n",
                "      \"hit_rate_pct\": {:.3},\n",
                "      \"time_to_first_shot_s\": {:.3},\n",
                "      \"nextbot_h2h\": {{\n",
                "        \"seeds_evaluated\": {},\n",
                "        \"champion\": {{\"wr_pct\": {:.3}, \"decisive_wr_pct\": {:.3}, \"kd\": {:.3}, \"aim_composite_pct\": {:.2}, \"hit_rate_pct\": {:.3}, \"shot_accuracy_pct\": {:.3}, \"land_acc_pct\": {:.3}, \"aim_convergence_rad\": {:.4}, \"time_to_first_shot_s\": {:.3}}},\n",
                "        \"nextbot\": {{\"wr_pct\": {:.3}, \"decisive_wr_pct\": {:.3}, \"kd\": {:.3}, \"aim_composite_pct\": {:.2}, \"hit_rate_pct\": {:.3}, \"shot_accuracy_pct\": {:.3}, \"land_acc_pct\": {:.3}, \"aim_convergence_rad\": {:.4}, \"time_to_first_shot_s\": {:.3}}}\n",
                "      }},\n",
                "      \"games\": {{\n",
                "        \"krunker\": {{\"heldout_wr_pct\": {:.3}, \"mean_reward\": {:.6}, \"threshold_wr_pct\": 65.0, \"met\": {}}},\n",
                "        \"cs2\": {{\"action_agreement\": {:.6}, \"mean_reward\": {:.6}, \"frames\": {}, \"threshold_agreement\": 0.70, \"met\": {}}},\n",
                "        \"kewl\": {{\"mean_reward\": {:.6}, \"threshold_reward\": 150.0, \"met\": {}}},\n",
                "        \"roblox\": {{\"mean_reward\": {:.6}, \"gpu_epochs\": {}, \"threshold_reward\": 80.0, \"met\": {}}},\n",
                "        \"modes38\": {{\"action_agreement\": {:.6}, \"mean_reward\": {:.6}, \"modes_covered\": {}, \"krdemo_frames\": {}, \"kncap_bytes\": {}, \"kncap_ticks\": {}, \"kncap_entities\": {}, \"threshold_agreement\": 0.70, \"met\": {}}}\n",
                "      }}\n",
                "    }}"
            ),
            epoch,
            gpu_epochs,
            round_id,
            ts_sec,
            weights_tag,
            report.max_obs_parity_err,
            report.max_act_parity_err,
            report.krunker_steps_per_sec,
            ch.aim_composite_pct,
            ch.hit_rate_pct,
            ch.time_to_first_shot_s,
            report.nextbot_h2h.seeds_evaluated,
            ch.win_rate_pct,
            ch.decisive_win_rate_pct,
            ch.kd_ratio,
            ch.aim_composite_pct,
            ch.hit_rate_pct,
            ch.shot_accuracy_pct,
            ch.land_acc_pct,
            ch.aim_convergence_rad,
            ch.time_to_first_shot_s,
            nb.win_rate_pct,
            nb.decisive_win_rate_pct,
            nb.kd_ratio,
            nb.aim_composite_pct,
            nb.hit_rate_pct,
            nb.shot_accuracy_pct,
            nb.land_acc_pct,
            nb.aim_convergence_rad,
            nb.time_to_first_shot_s,
            krunker_wr,
            report.krunker_mean_rewards.total,
            krunker_wr >= 65.0,
            report.cs2_mean_action_agreement,
            report.cs2_mean_rewards.total,
            report.cs2_frames_loaded,
            report.cs2_mean_action_agreement >= 0.70,
            report.kewl_mean_rewards.total,
            report.kewl_mean_rewards.total >= 150.0,
            report.roblox_mean_rewards.total,
            gpu_epochs,
            gpu_epochs > 0 && report.roblox_mean_rewards.total >= 80.0,
            report.modes38_mean_action_agreement,
            report.modes38_mean_rewards.total,
            report.modes38_covered,
            report.modes38_krdemo_frames,
            report.modes38_kncap.bytes,
            report.modes38_kncap.ticks,
            report.modes38_kncap.total_entities,
            modes38_met
        );

        let mut existing_points: Vec<String> = Vec::new();
        let mut replaced = false;
        if let Ok(prev) = fs::read_to_string(&curve_path) {
            if let Some(start) = prev.find("\"points\": [") {
                let rest = &prev[start + 11..];
                if let Some(end) = rest.rfind(']') {
                    let inner = rest[..end].trim();
                    for obj in split_top_level_objects(inner) {
                        if point_matches_epoch(&obj, epoch) {
                            if !replaced {
                                existing_points.push(point.clone());
                                replaced = true;
                            }
                        } else {
                            existing_points.push(format!("    {}", obj.trim()));
                        }
                    }
                }
            }
        }
        if !replaced {
            existing_points.push(point);
        }

        let curve_json = format!(
            concat!(
                "{{\n",
                "  \"schema\": \"kr_rl_saturation_curve_v1\",\n",
                "  \"thresholds\": {{\n",
                "    \"krunker_wr_pct\": 65.0,\n",
                "    \"cs2_action_agreement\": 0.70,\n",
                "    \"kewl_mean_reward\": 150.0,\n",
                "    \"roblox_mean_reward\": 80.0,\n",
                "    \"roblox_requires_gpu_epochs\": true,\n",
                "    \"modes38_action_agreement\": 0.70,\n",
                "    \"modes38_required_modes\": 38\n",
                "  }},\n",
                "  \"points\": [\n",
                "{}\n",
                "  ]\n",
                "}}\n"
            ),
            existing_points.join(",\n")
        );
        write_json_atomic(Path::new(&curve_path), &curve_json)
            .expect("atomic curve JSON write failed");
        println!("curve_json: {}", curve_path);
    }

    println!("kr-rl-env-bench: weights={}", report.weights_path);
    println!(
        "parity: obs={:.3e} act={:.3e}",
        report.max_obs_parity_err, report.max_act_parity_err
    );
    println!(
        "throughput: steps={} elapsed_s={:.4} infer_s={:.4} env_step_s={:.4} steps_per_sec={:.1}",
        report.krunker_steps,
        report.krunker_elapsed_s,
        report.krunker_infer_s,
        report.krunker_step_s,
        report.krunker_steps_per_sec
    );
    println!(
        "modes38: covered={} krdemo_frames={} kncap_bytes={} kncap_ticks={} agree={:.6}",
        report.modes38_covered,
        report.modes38_krdemo_frames,
        report.modes38_kncap.bytes,
        report.modes38_kncap.ticks,
        report.modes38_mean_action_agreement
    );
    let ch = &report.nextbot_h2h.champion;
    let nb = &report.nextbot_h2h.nextbot;
    println!("=== COMBAT METRIC TABLE (champion.krbot vs NextbotOpponent vs c11_normal/c11_max) ===");
    println!(
        "{:<18} | {:>9} | {:>8} | {:>9} | {:>9} | {:>8} | {:>6} | {:>7} | {:>9} | {:>8}",
        "model",
        "aim_comp%",
        "hit_rt%",
        "shot_acc%",
        "aim_rad",
        "ttfs_s",
        "kd",
        "wr_pct",
        "dec_wr%",
        "land_ac%"
    );
    println!(
        "{:<18} | {:>9.2} | {:>8.2} | {:>9.2} | {:>9.4} | {:>8.3} | {:>6.3} | {:>7.2} | {:>9.2} | {:>8.2}",
        "champion.krbot",
        ch.aim_composite_pct,
        ch.hit_rate_pct,
        ch.shot_accuracy_pct,
        ch.aim_convergence_rad,
        ch.time_to_first_shot_s,
        ch.kd_ratio,
        ch.win_rate_pct,
        ch.decisive_win_rate_pct,
        ch.land_acc_pct
    );
    println!(
        "{:<18} | {:>9.2} | {:>8.2} | {:>9.2} | {:>9.4} | {:>8.3} | {:>6.3} | {:>7.2} | {:>9.2} | {:>8.2}",
        "NextbotOpponent",
        nb.aim_composite_pct,
        nb.hit_rate_pct,
        nb.shot_accuracy_pct,
        nb.aim_convergence_rad,
        nb.time_to_first_shot_s,
        nb.kd_ratio,
        nb.win_rate_pct,
        nb.decisive_win_rate_pct,
        nb.land_acc_pct
    );
    println!(
        "{:<18} | {:>9.2} | {:>8} | {:>9} | {:>9} | {:>8} | {:>6} | {:>7} | {:>9} | {:>8}",
        "c11_normal (ref)",
        report.aim_8drill_nextbot_c11_normal.aim_composite_pct,
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a"
    );
    println!(
        "{:<18} | {:>9.2} | {:>8} | {:>9} | {:>9} | {:>8} | {:>6} | {:>7} | {:>9} | {:>8}",
        "c11_max (ref)",
        report.aim_8drill_ref_c11_max.aim_composite_pct,
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a",
        "n/a"
    );
    println!(
        "nextbot_h2h (10 seeds): champion_wr={:.1}% (decisive={:.1}% K={} D={} KD={:.2} mv={:.1}% cov={:.1}% ttc={:.2}s) vs nextbot_wr={:.1}% (decisive={:.1}% K={} D={} KD={:.2} mv={:.1}% cov={:.1}% ttc={:.2}s)",
        ch.win_rate_pct,
        ch.decisive_win_rate_pct,
        ch.kills,
        ch.deaths,
        ch.kd_ratio,
        ch.moving_pct,
        ch.map_coverage_pct,
        ch.time_to_first_contact_s,
        nb.win_rate_pct,
        nb.decisive_win_rate_pct,
        nb.kills,
        nb.deaths,
        nb.kd_ratio,
        nb.moving_pct,
        nb.map_coverage_pct,
        nb.time_to_first_contact_s
    );
    println!("staged_json: {}", out_json);
}
