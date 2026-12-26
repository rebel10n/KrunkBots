use kr_rl_env::{
    evaluate_sanity_aim_8drills, ffi, run_champion_suite, write_json_atomic, Cs2AdapterEnv,
    GameEnv, KewlAdapterEnv, KrunkerEnv, Modes38Env, NextbotOpponent, RobloxAdapterEnv,
    AIM_DEFAULT_EPISODES, DEFAULT_CHAMPION_WEIGHTS, DEFAULT_CS2_KRDEMO, DEFAULT_MODES38_KRDEMO,
    DEFAULT_STAGED_JSON, DEFAULT_SUBZERO_KNCAP, NUM_MODES,
};
use std::path::Path;

#[test]
fn end_to_end_champion_parity_and_multi_game_suite() {
    assert!(
        Path::new(DEFAULT_CHAMPION_WEIGHTS).exists(),
        "missing real champion weights at {}",
        DEFAULT_CHAMPION_WEIGHTS
    );

    // 1. Determinism check: stepping seed 101 twice produces bit-identical obs and reward.
    ffi::load_policy_file(DEFAULT_CHAMPION_WEIGHTS).expect("load champion weights");
    let mut env_a = KrunkerEnv::new(None).expect("init env_a");
    let mut env_b = KrunkerEnv::new(None).expect("init env_b");
    let mut obs_a = env_a.reset(101);
    let mut obs_b = env_b.reset(101);
    assert_eq!(obs_a, obs_b, "initial obs must be bit-identical for same seed");
    for _ in 0..100 {
        let act_a = ffi::infer_policy_action(&obs_a).expect("infer a");
        let act_b = ffi::infer_policy_action(&obs_b).expect("infer b");
        assert_eq!(act_a, act_b, "policy action must be bit-identical");
        let sr_a = env_a.step(&act_a);
        let sr_b = env_b.step(&act_b);
        assert_eq!(sr_a.obs, sr_b.obs, "step obs must be bit-identical");
        assert_eq!(
            sr_a.reward.to_bits(),
            sr_b.reward.to_bits(),
            "step reward must be bit-identical"
        );
        obs_a = sr_a.obs;
        obs_b = sr_b.obs;
        if sr_a.done {
            break;
        }
    }
    assert_eq!(env_a.reward_breakdown(), env_b.reward_breakdown());

    // 2. Verify all 38 Krunker modes step cleanly with finite obs & rewards under NextbotOpponent.
    let mut mode_env = KrunkerEnv::new(None).expect("mode_env");
    for m in 0..(NUM_MODES as i32) {
        mode_env.set_map_index(m % 5);
        mode_env.set_mode_id(m);
        let obs0 = mode_env.reset(1000 + m as u64);
        assert!(obs0.iter().all(|v| v.is_finite()), "mode {m} init obs non-finite");
        for _ in 0..20 {
            let act = NextbotOpponent::act(&mode_env);
            let sr = mode_env.step(&act);
            assert!(sr.obs.iter().all(|v| v.is_finite()), "mode {m} step obs non-finite");
            assert!(sr.reward.is_finite(), "mode {m} reward non-finite");
        }
        assert_eq!(mode_env.stats().mode_id, m);
    }

    // 3. Verify all five adapters behind dyn GameEnv trait object.
    let mut adapters: Vec<Box<dyn GameEnv>> = vec![
        Box::new(KrunkerEnv::new(None).expect("krunker")),
        Box::new(Cs2AdapterEnv::from_krdemo_path(DEFAULT_CS2_KRDEMO, 2048)),
        Box::new(KewlAdapterEnv::new(None).expect("kewl")),
        Box::new(RobloxAdapterEnv::new()),
        Box::new(Modes38Env::from_paths(
            DEFAULT_MODES38_KRDEMO,
            DEFAULT_SUBZERO_KNCAP,
        )),
    ];
    for adapter in &mut adapters {
        let obs = adapter.reset(101);
        assert!(
            obs.iter().all(|v| v.is_finite()),
            "{} initial obs non-finite",
            adapter.name()
        );
        let act = ffi::infer_policy_action(&obs).expect("infer");
        let sr = adapter.step(&act);
        assert!(
            sr.obs.iter().all(|v| v.is_finite()),
            "{} step obs non-finite",
            adapter.name()
        );
        assert!(sr.reward.is_finite(), "{} reward non-finite", adapter.name());
    }

    // 4. Full 10-seed champion suite + 38-mode coverage + Nextbot H2H + atomic JSON staging.
    let report = run_champion_suite(DEFAULT_CHAMPION_WEIGHTS, DEFAULT_CS2_KRDEMO)
        .expect("run_champion_suite");

    assert_eq!(
        report.max_obs_parity_err, 0.0,
        "expected bit-exact 0.000e+00 obs parity, got {:.3e}",
        report.max_obs_parity_err
    );
    assert_eq!(
        report.max_act_parity_err, 0.0,
        "expected bit-exact 0.000e+00 act parity, got {:.3e}",
        report.max_act_parity_err
    );
    assert_eq!(report.krunker_steps, 6000);
    assert!(report.krunker_steps_per_sec > 10_000.0);
    assert!(
        report.cs2_real_demo_loaded && report.cs2_frames_loaded > 0,
        "expected real cs2_enriched.krdemo frames to load"
    );
    assert_eq!(report.modes38_covered, NUM_MODES);
    assert_eq!(report.modes38_krdemo_frames, 91_200);
    assert!(
        report.modes38_kncap.loaded && report.modes38_kncap.verified_records,
        "expected spectate_subzero_20261225.kncap to load and verify"
    );
    assert_eq!(report.modes38_kncap.bytes, 1_541_008);
    assert_eq!(report.modes38_kncap.ticks, 7_134);
    assert_eq!(report.modes38_kncap.total_entities, 28_536);

    // 5. Verify 8-drill aim composite sanity bounds + c11_normal / c11_max reference calibration.
    let (oracle_aim, random_aim) = evaluate_sanity_aim_8drills(AIM_DEFAULT_EPISODES);
    assert!(
        oracle_aim.aim_composite_pct >= 90.0,
        "oracle_aimbot composite {:.2}% < 90.0%",
        oracle_aim.aim_composite_pct
    );
    assert!(
        random_aim.aim_composite_pct <= 10.0,
        "random_aimer composite {:.2}% > 10.0%",
        random_aim.aim_composite_pct
    );
    assert!(
        report.aim_8drill_ref_c11_max.aim_composite_pct >= 99.0,
        "c11_max composite {:.2}% < 99.0%",
        report.aim_8drill_ref_c11_max.aim_composite_pct
    );
    assert!(
        (80.0..=90.0).contains(&report.aim_8drill_nextbot_c11_normal.aim_composite_pct),
        "c11_normal composite {:.2}% outside [80.0, 90.0]%",
        report.aim_8drill_nextbot_c11_normal.aim_composite_pct
    );

    assert!(
        report.krunker_mean_rewards.movement_efficiency > 0.0,
        "expected net-positive movement_efficiency, got {:.6}",
        report.krunker_mean_rewards.movement_efficiency
    );
    assert!(
        report.krunker_mean_rewards.corner_clearing > 0.0,
        "expected net-positive corner_clearing, got {:.6}",
        report.krunker_mean_rewards.corner_clearing
    );
    assert!(
        report.krunker_mean_rewards.shot_volume > 0.0,
        "expected positive shot_volume for active firing in LOS, got {:.6}",
        report.krunker_mean_rewards.shot_volume
    );
    assert!(
        report.krunker_mean_rewards.stuck_penalty < 0.0,
        "expected negative stuck_penalty when stuck events occur, got {:.6}",
        report.krunker_mean_rewards.stuck_penalty
    );

    let json = report.to_json();
    for key in [
        "\"aim_convergence\":",
        "\"shot_accuracy\":",
        "\"hit_rate\":",
        "\"time_to_first_shot_s\":",
        "\"shot_volume\":",
        "\"first_shot_latency\":",
        "\"stuck_penalty\":",
        "\"kill\":",
        "\"death\":",
        "\"aim_composite_pct\":",
        "\"decisive_wr_pct\":",
        "\"land_acc_pct\":",
    ] {
        assert!(json.contains(key), "missing required JSON key {key}");
    }
    let staged_default = Path::new(DEFAULT_STAGED_JSON);
    let fallback_path = std::env::temp_dir().join("rl_reward_breakdown.json");
    let out_path = match write_json_atomic(staged_default, &json) {
        Ok(()) => staged_default.to_path_buf(),
        Err(e) if e.kind() == std::io::ErrorKind::ReadOnlyFilesystem => {
            write_json_atomic(&fallback_path, &json).expect("write fallback rl_reward_breakdown.json");
            fallback_path
        }
        Err(e) => panic!("write rl_reward_breakdown.json: {e}"),
    };
    assert!(out_path.exists());

    println!("=== KR_RL_ENV CHAMPION INTEGRATION REPORT ===");
    println!(
        "aim_8drill_sanity: oracle={:.2}% random={:.2}% c11_normal={:.2}% c11_max={:.2}% champion={:.2}%",
        oracle_aim.aim_composite_pct,
        random_aim.aim_composite_pct,
        report.aim_8drill_nextbot_c11_normal.aim_composite_pct,
        report.aim_8drill_ref_c11_max.aim_composite_pct,
        report.aim_8drill_champion.aim_composite_pct
    );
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
    println!("behavior_metrics_10ep: {}", report.krunker_behavior.to_json());
    println!(
        "nextbot_h2h_champion: {}",
        report.nextbot_h2h.champion.to_json()
    );
    println!(
        "nextbot_h2h_nextbot: {}",
        report.nextbot_h2h.nextbot.to_json()
    );
    println!(
        "krunker_mean_rewards: {}",
        report.krunker_mean_rewards.to_json()
    );
    println!(
        "cs2_mean_rewards (frames={}): {}",
        report.cs2_frames_loaded,
        report.cs2_mean_rewards.to_json()
    );
    println!("kewl_mean_rewards: {}", report.kewl_mean_rewards.to_json());
    println!(
        "roblox_mean_rewards: {}",
        report.roblox_mean_rewards.to_json()
    );
    println!(
        "modes38_mean_rewards (modes={} frames={} kncap_bytes={} agree={:.6}): {}",
        report.modes38_covered,
        report.modes38_krdemo_frames,
        report.modes38_kncap.bytes,
        report.modes38_mean_action_agreement,
        report.modes38_mean_rewards.to_json()
    );
    println!("staged_json: {}", DEFAULT_STAGED_JSON);
}
