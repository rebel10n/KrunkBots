# Training pipeline research and audit (2026-12-26)

Date: 2026-12-26 (devbox `CT 218`, `edge` `172.16.5.10`).

## 1. Fixes landed and measured before/after

| Component | Before | After | Receipt |
| --- | --- | --- | --- |
| `kn_arena_bench --serve` memory (`PID 1953791` -> `2786637`) | `VSZ 16.4 GB`, `RSS 3.2 GB`, `12.5 GB` swap after 2h 22m (`35.9%` CPU) | `Memory 69.5 MB` total cgroup (`krbot_rl_train` + `kn_arena_bench --serve`), `0` swap | `systemctl --user status krbot-native-train.service` |
| `kn_arena_bench` working dir | Failed from `/home/dev/src/krunkbots` with `cannot read ./assets/maps/official/00_burg.json` | `ensure_map_cwd()` resolves `KN_MAP_DIR` or `/home/dev/src/KrunkNative` from any CWD | `cd /tmp && env -u KN_MAP_DIR kn_arena_bench ...` exited `0` |
| `colab-checkpoint-promoter.service` | `0/68` promoted; every evaluated candidate logged `ERROR: arena-bin failed/rejected; refusing harness fallback -> FAST_REJECT WR=0.0%` | `WorkingDirectory=/home/dev/src/KrunkNative` + `KN_MAP_DIR` set; real 3-seed `kn_arena_bench` evaluations print in Greedy Selection Table with `0` error lines | `kn_promote --local-inbox ... --arena-bin ...` |
| Active champion (`edge` + trainer seed) | Both ran weaker `champion_beats_kn.krbot` (`26a78d56e517`, `1v1` K/D `1.0000`, `arena_score=26.200`) | Both run stronger `champion.krbot` (`ae1edea76615`, `1v1` K/D `1.6471`, `arena_score=33.656`) | `devbox == edge` SHA-256 `ae1edea76615...` |
| `champion.json` baseline | Stored old proxy-harness `win_rate: 43.85%` | Re-baselined to real 3-seed `kn_arena_bench` (`win_rate: 33.33%`, `dec_wr: 60.00%`, `kd: 1.6471`) | `champion.json.proxy_bak` preserves prior file |
| `krbot_rl_train.rs` epoch collapse | Fixed `sigma` and no rollback; `arena_wr` oscillated from `25.00%` to `0.00%` | Added elitist rollback (`0.80 * best + 0.20 * current`, momentum `* 0.25`) + adaptive `sigma_scale` (`0.35..1.25`) | Logged `r=1 e=2 ROLLBACK streak=1 score=12.392<best=26.200 sigma_scale=0.850` |
| `host-bench` inbox sync | Manual only (no outbound SSH key on `host-bench`) | `krbot-hostbench-sync.{service,timer}` pulls every 2 min with `ConnectTimeout=5` | `systemctl --user is-active krbot-hostbench-sync.timer` = `active` |

## 2. Real `kn_arena_bench` benchmark comparison (`opp_policy_loaded=0`)

### 1v1 (3 seeds: `101,202,303`, 6 maps, 2 tiers, 36 matches, `45.0s` each)

| Model | SHA-256 (12) | WR | DecWR | K/D | Kills/Deaths | Shots/Match | Train WR/K/D | Heldout WR/DecWR/K/D | Hard K/D | Expert K/D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `champion.krbot` | `ae1edea76615` | `33.33%` | `60.00%` | `1.6471` | `28/17` | `9.86` | `25.00% / 1.5000` | `50.00% / 75.00% / 1.7778` | `2.1250` | `1.2222` |
| `champion_beats_kn.krbot` | `26a78d56e517` | `22.22%` | `40.00%` | `1.0000` | `20/20` | `9.14` | `16.67% / 0.9167` | `33.33% / 57.14% / 1.1250` | `1.0000` | `1.0000` |
| `cand_...r009_e04` | `281fb2d66193` | `22.22%` | `50.00%` | `1.1364` | `25/22` | n/a | `20.83% / 1.0909` | `25.00% / 75.00% / 1.1818` | `1.4615` | `0.6667` |

### 4v4 Squad (1 seed, 6 maps, 2 tiers, 12 matches, `45.0s` each)

| Model | SHA-256 (12) | WR | DecWR | K/D | Team K/D | Shots/Match | Trades | Rotations | Crossfire Locks | Heldout K/D | Hard K/D | Expert K/D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `champion.krbot` | `ae1edea76615` | `16.67%` | `18.18%` | `0.5766` | `64/111` | `113.08` | `238` | `365` | `77` | `0.9412` | `0.6066` | `0.5400` |
| `champion_beats_kn.krbot` | `26a78d56e517` | `16.67%` | `18.18%` | `0.5413` | `59/109` | `108.33` | `218` | `375` | `83` | `0.7297` | `0.5000` | `0.5849` |

## 3. What is working right

- **Live `edge` fleet**: `22/22` bots running (`host_pid: 3384836`, `uptime_s: 1014.1`), `total_records: 81,648`, `289,851.2 records/hr`, `rss_mb: 4419`.
- **Combat unmuted and real**: `kn_policy.c` logs `vis=1 eng=1 shoot=1 ads=1 ads_blk=on` in both `kn_arena_bench` and `krbot_rl_train`.
- **Strong 1v1 duels**: `champion.krbot` (`ae1edea76615`) reaches `2.1250` K/D vs KrunkNative Hard, `1.2222` K/D vs Expert, and `1.7778` K/D (`75.00%` DecWR) on held-out maps.
- **Zero-wallhack 4v4 squad coordination**: `kn_squad_blackboard_t` actively drives `238` trade triggers, `365` callout rotations, and `77` crossfire locks in 12 4v4 matches.
- **Single-truth promotion gate**: `kn_promote` evaluates real 3-seed `kn_arena_bench` scores with no silent fallback and no scale-guess bugs.

## 4. Why we are still failing in places (and next research levers)

1. **Proxy `rl_rew` vs real arena anti-correlation (highest impact)**:
   - On `EPOCH 0` inside `native_train.log`, `ae1edea76615` scored `rl_rew=35.1352` while `26a78d56e517` scored `rl_rew=118.4513`, even though `ae1edea76615` dominates `26a78d56e517` in real `kn_arena_bench` (`arena_score=33.656` vs `26.200`, `1v1` K/D `1.6471` vs `1.0000`, `4v4` K/D `0.5766` vs `0.5413`).
   - Because NES perturbs weights using `rl_rew` (the Rust proxy environment) and only queries `kn_arena_bench` after each epoch, gradient steps optimize the wrong objective.
   - Next lever: weight `kn_arena_eval_batch` directly into the NES fitness or run short `10s` `kn_arena_bench` batches for candidate selection instead of optimizing `rl_rew`.
2. **1v1 strength does not yet transfer to 4v4 K/D (`1.6471` -> `0.5766`)**:
   - In 4v4 TDM, Team A takes `111` deaths against `64` kills even with `238` trade triggers and `365` callout rotations.
   - Likely causes: bots over-commit into crossfires (`RotateOnCallout` stacking multiple teammates in the same sightline) and `KRBOT1` (`128x64`, 15,438 params) has no team/ally threat features in its observation vector.
   - Next lever: co-evolve `--role point`, `--role support`, and `--role flank` specialists against `--team-size 4` and add spacing/anti-stacking penalty inside `kn_squad_board`.
3. **Residual `+1.7 MB/req` leak in `kn_arena_bench --serve`**:
   - Adding `map_fini` + `game_config_free` + `comp_lobby_free` + `ks_game_free` cut the leak from `~16.4 GB` VSZ down to `+1.7 MB/req` (`21.6 MB` at req 1, `72.2 MB` at req 30).
   - Remaining leak is inside `libkn_shared.a` (`object_manager`, `player->ramp_fix`, or `bot_nav`). Next lever: add an RSS ceiling recycle (exit after `> 512 MB` in `--serve` or fix inside `KrunkNative`).
4. **`host-bench` currently offline**:
   - SSH to `host-bench` (`172.16.8.8:22`) timed out during this audit; `krbot-hostbench-sync.timer` is enabled and fails safely (`|| true`) until the desktop wakes up.
