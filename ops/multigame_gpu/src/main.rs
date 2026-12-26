//! multigame-gpu: Pure-Rust + dynamic CUDA NVRTC multi-game & Stockfish-distilled
//! neural trainer with adapter-isolated transfer evaluation.
//!
//! Zero Python, zero npm/npx, zero devbox CPU training fallback.

mod cuda;
mod model;
mod shard;

use cuda::{train_krbot_gpu, train_multigame_gpu, CudaCtx};
use model::{KrbotModel, MultiGameNet, Rng, KRBOT_ACT_DIM, KRBOT_H1_DIM, KRBOT_H2_DIM, KRBOT_OBS_DIM};
use serde_json::json;
use shard::{
    append_dataset, load_c11_bgshard, load_chess_bgshard, load_krob, load_sf_arena_chess_pair,
    load_sfdist, write_krob, GameDataset, CHESS_ACT_DIM, CHESS_IN_DIM, GAME_CHESS,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn usage() -> ! {
    eprintln!(
        "Usage:\n\
         \tmultigame-gpu train-gpu <data_dir> <out_dir> <steps> [--mode dedicated|adapter_isolated] [--width D] [--blocks L] [--bs B] [--lr LR] [--tag NAME]\n\
         \tmultigame-gpu train-krbot-ab <mgnw_path> <champ_krbot> <krob_path> <out_dir> <steps> [--bs B] [--lr LR]\n\
         \tmultigame-gpu build-krob-teacher <champ_krbot> <out_krob> <num_samples>\n\
         \tmultigame-gpu inspect <mgnw_path>\n"
    );
    std::process::exit(2);
}

fn find_arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn load_datasets(data_dir: &Path, max_per_game: usize, dedicated_only: bool) -> Result<(Vec<GameDataset>, Vec<GameDataset>), String> {
    let mut train = Vec::new();
    let mut val = Vec::new();

    // Chess: prefer sf_arena bg_stockfish_v1 pairs (*.bgshard + *.sfeval) if present!
    let sf_train = data_dir.join("chess_sf_train.sfdist");
    let sf_val = data_dir.join("chess_sf_val.sfdist");
    let ch_train = data_dir.join("chess_train_0000.bgshard");
    let ch_val = data_dir.join("chess_val_0000.bgshard");

    let mut chess_tr = GameDataset {
        game_id: GAME_CHESS,
        in_dim: CHESS_IN_DIM,
        act_dim: CHESS_ACT_DIM,
        n_samples: 0,
        features: Vec::new(),
        hard_targets: Vec::new(),
        soft_targets: Vec::new(),
        values: Vec::new(),
    };
    let mut chess_va = GameDataset {
        game_id: GAME_CHESS,
        in_dim: CHESS_IN_DIM,
        act_dim: CHESS_ACT_DIM,
        n_samples: 0,
        features: Vec::new(),
        hard_targets: Vec::new(),
        soft_targets: Vec::new(),
        values: Vec::new(),
    };

    let mut arena_pairs = 0usize;
    if let Ok(entries) = fs::read_dir(data_dir) {
        let mut names: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        names.sort();
        for p in names {
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                if fname.starts_with("chess_sf_") && fname.ends_with(".bgshard") {
                    let ev = p.with_extension("sfeval");
                    if ev.exists() {
                        let (t, v) = load_sf_arena_chess_pair(&p, &ev, 0.15)?;
                        append_dataset(&mut chess_tr, &t);
                        append_dataset(&mut chess_va, &v);
                        arena_pairs += 1;
                    }
                }
            }
        }
    }

    if arena_pairs > 0 {
        println!(
            "[data] loaded {} real Stockfish 17.1 BGSHARD1+SFEVAL1 pairs: train={} val={}",
            arena_pairs, chess_tr.n_samples, chess_va.n_samples
        );
        train.push(chess_tr);
        val.push(chess_va);
    } else if sf_train.exists() {
        println!("[data] loading Stockfish-distilled chess train: {}", sf_train.display());
        train.push(load_sfdist(&sf_train, max_per_game, 0.15)?);
        if sf_val.exists() {
            val.push(load_sfdist(&sf_val, max_per_game.min(4096), 0.15)?);
        }
    } else if ch_train.exists() {
        println!("[data] loading Chess.com BGSHARD1 train: {}", ch_train.display());
        train.push(load_chess_bgshard(&ch_train, max_per_game)?);
        if ch_val.exists() {
            val.push(load_chess_bgshard(&ch_val, max_per_game.min(4096))?);
        }
    } else {
        return Err(format!("No chess training shard found in {}", data_dir.display()));
    }

    if !dedicated_only {
        // Support both explicit *_train.bgshard/*_val.bgshard and bg_stockfish_v1 *_ab_*.bgshard / go9_mcts*.bgshard
        let mut loaded_other = false;
        for (tname, vname) in [
            ("othello_train.bgshard", "othello_val.bgshard"),
            ("connect4_train.bgshard", "connect4_val.bgshard"),
            ("go9_train.bgshard", "go9_val.bgshard"),
        ] {
            let tp = data_dir.join(tname);
            let vp = data_dir.join(vname);
            if tp.exists() {
                let ds = load_c11_bgshard(&tp, max_per_game)?;
                println!("[data] loaded {} train n={}", shard::game_name(ds.game_id), ds.n_samples);
                train.push(ds);
                loaded_other = true;
            }
            if vp.exists() {
                let ds = load_c11_bgshard(&vp, max_per_game.min(4096))?;
                println!("[data] loaded {} val   n={}", shard::game_name(ds.game_id), ds.n_samples);
                val.push(ds);
            }
        }
        if !loaded_other {
            // Auto-split bg_stockfish_v1 boardgame shards (othello_ab_*, connect4_ab_*, go9_mcts*)
            if let Ok(entries) = fs::read_dir(data_dir) {
                let mut names: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
                names.sort();
                let mut by_game: [Option<GameDataset>; 4] = [None, None, None, None];
                for p in names {
                    if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                        if fname.ends_with(".bgshard") && !fname.starts_with("chess_") {
                            let ds = load_c11_bgshard(&p, max_per_game)?;
                            let gid = ds.game_id;
                            println!("[data] loaded arena shard {} ({}) n={}", fname, shard::game_name(gid), ds.n_samples);
                            if let Some(existing) = by_game[gid].as_mut() {
                                append_dataset(existing, &ds);
                            } else {
                                by_game[gid] = Some(ds);
                            }
                        }
                    }
                }
                for g in 1..4 {
                    if let Some(full) = by_game[g].take() {
                        let split = (full.n_samples * 4) / 5;
                        let idim = full.in_dim;
                        let adim = full.act_dim;
                        train.push(GameDataset {
                            game_id: g,
                            in_dim: idim,
                            act_dim: adim,
                            n_samples: split,
                            features: full.features[..split * idim].to_vec(),
                            hard_targets: full.hard_targets[..split].to_vec(),
                            soft_targets: full.soft_targets[..split * adim].to_vec(),
                            values: full.values[..split].to_vec(),
                        });
                        val.push(GameDataset {
                            game_id: g,
                            in_dim: idim,
                            act_dim: adim,
                            n_samples: full.n_samples - split,
                            features: full.features[split * idim..].to_vec(),
                            hard_targets: full.hard_targets[split..].to_vec(),
                            soft_targets: full.soft_targets[split * adim..].to_vec(),
                            values: full.values[split..].to_vec(),
                        });
                    }
                }
            }
        }
    }

    // Ensure Chess is at index 0
    train.sort_by_key(|d| d.game_id);
    val.sort_by_key(|d| d.game_id);
    Ok((train, val))
}

fn cmd_train_gpu(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        usage();
    }
    let data_dir = PathBuf::from(&args[0]);
    let out_dir = PathBuf::from(&args[1]);
    let steps: u32 = args[2].parse().map_err(|_| "bad steps".to_string())?;
    let mode = find_arg_val(args, "--mode").unwrap_or_else(|| "adapter_isolated".to_string());
    let width: usize = find_arg_val(args, "--width").and_then(|v| v.parse().ok()).unwrap_or(64);
    let blocks: usize = find_arg_val(args, "--blocks").and_then(|v| v.parse().ok()).unwrap_or(2);
    let bs: usize = find_arg_val(args, "--bs").and_then(|v| v.parse().ok()).unwrap_or(64);
    let lr: f32 = find_arg_val(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(2e-3);
    let max_samples: usize = find_arg_val(args, "--max-samples").and_then(|v| v.parse().ok()).unwrap_or(60000);
    let tag = find_arg_val(args, "--tag").unwrap_or_else(|| mode.clone());
    let dedicated_only = mode == "dedicated" || mode == "dedicated_chess";

    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let cu = CudaCtx::init()?;
    println!(
        "[gpu] initialized {} (sm_{}{}, {} MB VRAM) mode={} width={} blocks={} steps={} bs={} lr={}",
        cu.gpu_name, cu.sm_major, cu.sm_minor, cu.total_mb, mode, width, blocks, steps, bs, lr
    );

    let (train_sets, val_sets) = load_datasets(&data_dir, max_samples, dedicated_only)?;
    let mut model = MultiGameNet::new(width, blocks, 20261225);
    println!(
        "[model] MGNW1 total_params={} core_params={} games_loaded={}",
        model.num_params(),
        model.core_params(),
        train_sets.len()
    );

    // Save untrained baseline snapshot for fair before/after Stockfish Elo evaluation
    if tag == "dedicated_chess" || dedicated_only {
        let init_path = out_dir.join(format!("{}_init.mgnw", tag));
        if !init_path.exists() {
            model.save(&init_path)?;
        }
    }

    let report = train_multigame_gpu(&cu, &mut model, &train_sets, &val_sets, steps, bs, lr, dedicated_only)?;

    let model_path = out_dir.join(format!("{}.mgnw", tag));
    let metrics_path = out_dir.join(format!("{}_metrics.json", tag));
    model.save(&model_path)?;
    let json_txt = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    fs::write(&metrics_path, json_txt).map_err(|e| e.to_string())?;

    println!("[done] saved {} and {}", model_path.display(), metrics_path.display());
    for vm in &report.val_metrics {
        println!(
            "  VAL {:8}: pol_loss={:.4} val_mse={:.4} top1={:.4} (n={})",
            vm.game, vm.pol_loss, vm.val_mse, vm.top1_acc, vm.n_samples
        );
    }
    Ok(())
}

fn cmd_train_krbot_ab(args: &[String]) -> Result<(), String> {
    if args.len() < 5 {
        usage();
    }
    let mgnw_path = PathBuf::from(&args[0]);
    let champ_path = PathBuf::from(&args[1]);
    let krob_path = PathBuf::from(&args[2]);
    let out_dir = PathBuf::from(&args[3]);
    let steps: u32 = args[4].parse().map_err(|_| "bad steps".to_string())?;
    let bs: usize = find_arg_val(args, "--bs").and_then(|v| v.parse().ok()).unwrap_or(64);
    let lr: f32 = find_arg_val(args, "--lr").and_then(|v| v.parse().ok()).unwrap_or(1e-3);

    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let cu = CudaCtx::init()?;
    let mgnw = MultiGameNet::load(&mgnw_path)?;
    let champ = KrbotModel::load(&champ_path)?;
    let ds = load_krob(&krob_path)?;
    println!(
        "[krbot-ab] GPU={} krob_n={} steps={} bs={} lr={}",
        cu.gpu_name, ds.n_samples, steps, bs, lr
    );

    // Prepare two matched-compute arms from identical input/output adapters:
    //   ctrl_arm:     random-init W2 bottleneck (exact same norm scale)
    //   transfer_arm: W2 bottleneck initialized from Stockfish+Boardgame residual reasoning core!
    let mut ctrl = champ.clone();
    let mut rng = Rng(0xCAFE_BABE_DEAD_BEEF);
    let scale = (1.0 / (KRBOT_H1_DIM as f32)).sqrt() * 0.5;
    ctrl.w2 = (0..KRBOT_H2_DIM * KRBOT_H1_DIM)
        .map(|_| rng.next_normal() * scale)
        .collect();
    ctrl.b2 = vec![0.0; KRBOT_H2_DIM];

    let mut transfer = champ.clone();
    transfer.w2 = mgnw.core_effective_matrix_64();
    transfer.b2 = vec![0.0; KRBOT_H2_DIM];

    // Also evaluate a warm-blend variant (50% champ + 50% pretrained reasoning core)
    let mut warm_blend = champ.clone();
    for i in 0..warm_blend.w2.len() {
        warm_blend.w2[i] = 0.5 * champ.w2[i] + 0.5 * transfer.w2[i];
    }

    let (ctrl_l0, ctrl_l1) = train_krbot_gpu(&cu, &mut ctrl, &ds, steps, bs, lr)?;
    let (tr_l0, tr_l1) = train_krbot_gpu(&cu, &mut transfer, &ds, steps, bs, lr)?;
    let (wb_l0, wb_l1) = train_krbot_gpu(&cu, &mut warm_blend, &ds, steps, bs, lr)?;

    let ctrl_out = out_dir.join("krbot_ctrl.krbot");
    let tr_out = out_dir.join("krbot_transfer.krbot");
    let wb_out = out_dir.join("krbot_warm_blend.krbot");
    ctrl.save(&ctrl_out)?;
    transfer.save(&tr_out)?;
    warm_blend.save(&wb_out)?;

    let summary = json!({
        "gpu_name": cu.gpu_name,
        "mgnw_source": mgnw_path.display().to_string(),
        "champ_source": champ_path.display().to_string(),
        "krob_samples": ds.n_samples,
        "steps": steps,
        "batch_size": bs,
        "lr": lr,
        "ctrl": { "init_mse": ctrl_l0, "final_mse": ctrl_l1, "path": ctrl_out.display().to_string() },
        "transfer": { "init_mse": tr_l0, "final_mse": tr_l1, "path": tr_out.display().to_string() },
        "warm_blend": { "init_mse": wb_l0, "final_mse": wb_l1, "path": wb_out.display().to_string() },
    });
    let s_path = out_dir.join("krbot_ab_metrics.json");
    fs::write(&s_path, serde_json::to_string_pretty(&summary).unwrap()).map_err(|e| e.to_string())?;
    println!("[krbot-ab] ctrl:       {:.6} -> {:.6}", ctrl_l0, ctrl_l1);
    println!("[krbot-ab] transfer:   {:.6} -> {:.6}", tr_l0, tr_l1);
    println!("[krbot-ab] warm_blend: {:.6} -> {:.6}", wb_l0, wb_l1);
    println!("[krbot-ab] wrote {}", s_path.display());
    Ok(())
}

fn cmd_build_krob_teacher(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        usage();
    }
    let champ_path = PathBuf::from(&args[0]);
    let out_krob = PathBuf::from(&args[1]);
    let n: usize = args[2].parse().map_err(|_| "bad num_samples".to_string())?;
    let champ = KrbotModel::load(&champ_path)?;
    let mut rng = Rng(20261225_42);
    let mut obs = Vec::with_capacity(n * KRBOT_OBS_DIM);
    let mut tgt = Vec::with_capacity(n * KRBOT_ACT_DIM);
    let mut x = [0.0f32; KRBOT_OBS_DIM];
    for _ in 0..n {
        for j in 0..KRBOT_OBS_DIM {
            // Bounded realistic Krunker observation distribution in [-1.5, 1.5]
            x[j] = rng.next_normal().clamp(-1.5, 1.5);
        }
        let y = champ.forward_one(&x);
        obs.extend_from_slice(&x);
        tgt.extend_from_slice(&y);
    }
    write_krob(&out_krob, &obs, &tgt)?;
    println!("[krob] wrote {} samples to {}", n, out_krob.display());
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        usage();
    }
    let p = PathBuf::from(&args[0]);
    let m = MultiGameNet::load(&p)?;
    println!(
        "MGNW1 {}: d={} h={} blocks={} total_params={} core_params={} chess_in={}",
        p.display(),
        m.d,
        m.h,
        m.num_blocks,
        m.num_params(),
        m.core_params(),
        m.inputs[GAME_CHESS].in_dim
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let res = match args[1].as_str() {
        "train-gpu" => cmd_train_gpu(&args[2..]),
        "train-krbot-ab" => cmd_train_krbot_ab(&args[2..]),
        "build-krob-teacher" => cmd_build_krob_teacher(&args[2..]),
        "inspect" => cmd_inspect(&args[2..]),
        _ => usage(),
    };
    if let Err(e) = res {
        eprintln!("[ERROR] {}", e);
        std::process::exit(1);
    }
}
