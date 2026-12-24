# KrunkBots Trainer Math and Dataset Integrity Defect Audit

Date: 2026-12-24
Workspace: `/home/dev/src/krunkbots` (`python/`, `colab/`, `docs/defect_poc/`)
Environment: Python 3.13.5, `/home/dev/.venvs/krunkbots/bin/python` (`numpy 2.5.5`, `torch 2.16.0+cpu`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`)

## Summary by severity

Total findings audited: 17 (14 trainer/pipeline defects D1-D11, D13-D15 fixed in owned files; 1 cross-crate observation note D12 in `kr-server/src/bot_nn.rs` outside owned files; 2 capture-integrity consumer defects CAP-10 and CAP-11 fixed in owned files).

| Severity | Count | Fixed | Open / Outside Scope | IDs |
| --- | ---: | ---: | ---: | --- |
| CRITICAL | 5 | 5 | 0 | D1, D2, D3, D4, CAP-11 |
| HIGH | 7 | 7 | 0 | D5, D6, D7, D8, D9, D10, CAP-10 |
| MEDIUM | 4 | 3 | 1 | D11, D12 (note), D13, D14 |
| LOW | 1 | 1 | 0 | D15 |
| Total | 17 | 16 | 1 | |

## Findings table

| ID | Severity | File and line | Defect | PoC | Fix | Status |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | CRITICAL | `python/trainer.py:1423,1538,1559,1599,1606,1612` (pre-fix) | `args.mode_id`, `mode_ctx`, and `episode_mode_id` were never passed to `model`, `anchor`, `run_ppo_epoch`, `run_dagger_epoch`, `evaluate_policy`, or `policy_kl_divergence`. Every `krbot2` run trained row 0 (`ffa`) only. | `docs/defect_poc/poc_trainer_math.py` (`D1`) | Added `load_dataset_with_modes`, `_forward_policy`, and wired `mode_id` through `DataLoader`, BC, PPO, DAgger, KL, and `evaluate_policy`. | FIXED |
| D2 | CRITICAL | `python/trainer.py:611-613` (pre-fix) | `KrBot2PolicyNet.warm_start_from_krbot1_file` zeroed both `mode_embed.weight` and `fc1.weight[:, 48:72]`, producing a permanent zero-gradient saddle point (`max_grad_fc1_emb=0.000e+00`). | `docs/defect_poc/poc_trainer_math.py` (`D2`) | Initialized `mode_embed` deterministically to match `engine/kr-bots/src/krbot2.rs::warm_start_from_krbot1` while keeping `fc1[:, 48:72]=0.0` (step-0 parity `0.000e+00`, `max_grad_fc1_emb=4.594e-02`). | FIXED |
| D3 | CRITICAL | `python/trainer.py:1278,1295-1299` (pre-fix) | `run_ppo_epoch` treated time-limit truncation (`t == horizon - 1`) as terminal death (`nv = 0.0`, `nt = 0.0`), zeroing the bootstrap value target on every episode boundary. | `docs/defect_poc/poc_trainer_math.py` (`D3`) | Split `terminated_buf` and `truncated_buf`; bootstrap `next_val` from `V(nxt)` on truncation while resetting GAE recursion across episode boundaries. | FIXED |
| D4 | CRITICAL | `python/build_reference_from_shards.py:128` (pre-fix) | Used stale `float(dwell) > 67.0` instead of `is_imperfect_jump_dwell(dwell_ms)` (`< 15.0 or > 85.0`), disagreeing with `trainer.py` and `harness/src/metrics.rs` on `dwell=0 ms` (0-tick robotic hop) and `dwell=70 ms` (2-tick jittered hop). | `docs/defect_poc/poc_trainer_math.py` (`D4`) | Imported and called `trainer.is_imperfect_jump_dwell(float(dwell))`. | FIXED |
| CAP-11 | CRITICAL | `python/compile_dataset.py:72-82` (pre-fix) | Ignored `dropped_samples`, duplicate `input_seq`, non-monotonic `t_ms`, missing/mismatched `session_nonce`, `crypto_verified != true`, and cross-match nonce replay. `trainer.py::_load_jsonl` also lacked these checks. | `docs/defect_poc/poc_cap10_cap11.py` | Enforced strict record and episode-stream integrity in `compile_dataset.py` (`_is_verified_human`, `_validate_record_integrity`, `_validate_episode_stream`) and reused the exact validators inside `trainer.py::_load_jsonl`. | FIXED |
| D5 | HIGH | `python/trainer.py:1581-1582` (pre-fix) | BC-to-PPO transition reused the BC `AdamW` optimizer state (`exp_avg`, `exp_avg_sq`, `step`) in place by mutating `pg["lr"]`, leaving actor layers with stale BC momentum and asymmetric step counts vs `value_head`/`log_std`. | `docs/defect_poc/poc_trainer_math.py` (`D5`) | Created a fresh `AdamW(model.parameters(), lr=args.refine_lr, weight_decay=1e-4)` when entering PPO/DAgger from BC; preserved restored optimizer state when resuming inside refine. | FIXED |
| D6 | HIGH | `python/trainer.py:1174-1190,1479-1495` (pre-fix) | `save_checkpoint` omitted `random`, `numpy`, and `torch` RNG states. Empirical save at PPO epoch 2 + resume to 4 diverged on PPO epoch 3 (`cont_loss=21.019529` vs `res_loss=15.190328`, 27.7% jump) and produced different `.krbot` bytes. | `docs/defect_poc/poc_trainer_math.py` (`D6`) | Saved and restored `py_rng_state`, `np_rng_state`, `rng_state`, and `cuda_rng_state`. Resume run now produces byte-identical `.krbot` and `metrics.csv` (excluding `wall_sec`). | FIXED |
| D7 | HIGH | `python/trainer.py:1254-1258` (pre-fix) | `run_ppo_epoch` clamped `c_act = clamp(Normal.sample(), -1, 1)` before `log_prob_and_entropy`, evaluating unclamped Normal density at the clamp boundary (`39.3%` of samples hit `1.0` when `mean=0.95, std=0.20`). | `docs/defect_poc/poc_trainer_math.py` (`D7`) | Stored the raw unclamped continuous sample in `act_buf` for exact log-prob evaluation and clipped only the copy passed to `env.step`. | FIXED |
| D8 | HIGH | `python/trainer.py:1309-1314` (pre-fix) | Trailing partial minibatch in `run_ppo_epoch` (`n=540, mb=128` -> `tail=28`) received full minibatch gradient weight (`4.57x` overweight per tail sample). | `docs/defect_poc/poc_trainer_math.py` (`D8`) | Scaled backward loss by `mb_weight = idx.numel() / float(mb)`. | FIXED |
| D9 | HIGH | `python/trainer.py:1455-1461` (pre-fix) | No train/eval overlap check (`--dataset X --reference X` allowed), silent fallback when `--reference` path did not exist, and `policy_weights.krbot.meta.json` omitted `arch`, `mode_id`, `seed`, `dataset_sha256`, and `reference_sha256`. | `docs/defect_poc/poc_trainer_math.py` (`D9`) | Failed closed with `FileNotFoundError` on missing `--reference`, rejected identical `dataset_sha256 == reference_sha256`, and recorded provenance fields in the sidecar. | FIXED |
| D10 | HIGH | `python/trainer.py:884-891,1283-1291` (pre-fix) | First jump of every episode at `t=0` was flagged imperfect (`time_since_land=2.0 s` before any prior landing). Default low-band penalty at `imperf_rate=0.0` was `0.012` vs `+0.40` clean-over-imperfect bonus (net `+0.388` still favoring robotic 0%). | `docs/defect_poc/poc_trainer_math.py` (`D10`) | Added `has_landed_since_reset` guard in `BhopSimEnv.step()` and scaled low-band hinge penalty (`max(imperf_penalty, 0.50) * (imperf_low - imperf_rate) / imperf_low`) so `imperf_rate=0.0` yields `-0.10` net clean advantage. | FIXED |
| CAP-10 | HIGH | `python/build_reference_from_shards.py:72-95` (pre-fix) | Counted unverified `is_human: true` rows (missing `crypto_verified: true` or `session_nonce`) as `real_human_rows` and skipped `dropped_samples` / `t_ms` / `input_seq` integrity checks. | `docs/defect_poc/poc_cap10_cap11.py` | Applied `compile_dataset._is_verified_human`, `_validate_record_integrity`, and `_validate_episode_stream`; unverified human claims stay provisional. | FIXED |
| D11 | MEDIUM | `python/trainer.py:996,1353,1365-1375` (pre-fix) | `run_dagger_epoch` omitted `scaler.unscale_` and `clip_grad_norm_(..., 1.0)`, and both `run_dagger_epoch` and `evaluate_policy` omitted `rng=rng` on `env.step(act)`. | `docs/defect_poc/poc_trainer_math.py` (`D11`) | Added `scaler.unscale_` + `clip_grad_norm_` in `run_dagger_epoch` and passed `rng=rng` in both loops. | FIXED |
| D12 | MEDIUM | `KrunkRust/engine/kr-server/src/bot_nn.rs:399-448` | Prior to the runtime seat's fix, `BotObservation::to_array` lacked `clamp_finite` and `is_finite()` guards on `yaw`/`strafe_phase`. `trainer.py` and `kr-bots/src/features.rs` already sanitize NaN/Inf to `0.0` (and `cos(NaN)=1.0`). | Static check in session log | Tracked under runtime seat (`BR-06`, outside owned files); no edit made to `bot_nn.rs`. | NOTE |
| D13 | MEDIUM | `python/compile_dataset.py:102-118` (pre-fix) | Did not validate `mode_id` range (`0..37`), `hp` finiteness, or `input_mask` integer type. | `docs/defect_poc/poc_trainer_math.py` (`D13`) | Added explicit range/type/finiteness checks in `compile_shards`. | FIXED |
| D14 | MEDIUM | `python/` (pre-fix) | No unit test suite existed for `trainer.py`, `compile_dataset.py`, or `build_reference_from_shards.py` (only `test_teacher.py` existed). | `docs/defect_poc/poc_trainer_math.py` (`D14`) | Added `python/test_trainer.py` (11 unit and integration tests). | FIXED |
| D15 | LOW | `python/build_colab_bundle.py:209-216` (pre-fix) | Colab verification branch for `POLICY_ARCH == "krbot2"` skipped the JSON-vs-binary scalar f32 parity self-check that `krbot1` already ran. | `docs/defect_poc/poc_trainer_math.py` (`D15`) | Added `eval_scalar_f32_v2` parity check (`<= 5.6e-8`) and rebuilt `colab/bootstrap_single_cell.py` and `colab/krunkbots_train.ipynb`. | FIXED |

## Residual cryptographic note (CAP-11)

The capture seat's residual threat model remains relevant: `compile_dataset.py` now rejects missing `session_nonce`, `crypto_verified != true`, non-zero `dropped_samples`, non-monotonic `t_ms`, duplicate `input_seq`, mismatched `human_proof.session_nonce`, and cross-match nonce replay within a compile run. However, a JSONL producer holding write access can still forge the boolean `crypto_verified: true` field itself unless the server emits an HMAC-SHA256 or Ed25519 signature over the canonical shard body verified against a public key or server-held secret, paired with a persistent cross-run nonce ledger.

## Files changed

- `/home/dev/src/krunkbots/python/trainer.py`
- `/home/dev/src/krunkbots/python/compile_dataset.py`
- `/home/dev/src/krunkbots/python/build_reference_from_shards.py`
- `/home/dev/src/krunkbots/python/build_colab_bundle.py`
- `/home/dev/src/krunkbots/colab/bootstrap_single_cell.py` (rebuilt: `44,247` bytes)
- `/home/dev/src/krunkbots/colab/krunkbots_train.ipynb` (rebuilt: `49,035` bytes)
- `/home/dev/src/krunkbots/python/test_trainer.py` (new, 11 tests)
- `/home/dev/src/krunkbots/docs/defect_poc/poc_trainer_math.py` (new, 14 checks + seed determinism control)
- `/home/dev/src/krunkbots/docs/defect_poc/poc_cap10_cap11.py` (new, 10 checks)
- `/home/dev/src/krunkbots/docs/defects_trainer_math.md` (this file)

## What was tested and could NOT be broken

- **Seed determinism on CPU**: running `trainer.py` twice with `--seed 42` (`bc_epochs=2, refine_mode=ppo, refine_epochs=2, horizon=30`) produced byte-identical `policy_weights.krbot` (`c2ffc8ec5115` post-fix; `d8a236c092e2` pre-fix) and identical `metrics.csv` excluding `wall_sec`.
- **Save/resume exactness (post-fix)**: continuous 4-epoch PPO run vs save at PPO epoch 2 + `--resume auto` to epoch 4 produced byte-identical `policy_weights.krbot` and identical `metrics.csv` excluding `wall_sec` (verified in `test_trainer.py::test_save_resume_exact_continuity`).
- **Python vs Rust `kr-bots` forward parity**: `verify_rust_parity.py` on 64 samples returned `rust_param_count=15438`, `feature_max_err=2.980e-08`, `scalar_f32_max_err=0.000e+00`, `torch_blas_max_err=7.451e-08`, `tol=5.600e-08` (PASS).
- **Analytical KL divergence**: `policy_kl_divergence` matched `torch.distributions.kl_divergence` to `0.000e+00` (`same=0.000e+00`, `diff=3.728776`, `exact=3.728776`).
- **KRBOT1 and KRBOT2 binary export**: `61,776` B (`KRBOT1\0\0`) and `75,292` B (`KRBOT2\0\0`) match in-memory PyTorch float32 weights bit-for-bit (`np.array_equal`).
- **38-mode ID tables**: `docs/mode_training_plan.md` (38/38 refs, 0 missing, 0 mismatches) and `docs/skill_gap.json` (`modes`, 38 rows, 0 mismatches) match `docs/modes_matrix.json`.
- **Authoritative imperfection rule at 30 Hz**: `is_imperfect_jump_dwell` rejects `0.0 ms`, `14.9 ms`, `85.1 ms`, `100.0 ms` and accepts `33.3333 ms`, `66.6667 ms`, `70.0 ms`, `85.0 ms`.

## Verification commands and results

- Pre-fix `poc_trainer_math.py`: `0/14 passed, 14 defects reproduced` (`CTRL-PASS SEED_DET`).
- Post-fix `poc_trainer_math.py`: `14/14 passed, 0 defects reproduced` (`CTRL-PASS SEED_DET`).
- Post-fix `poc_cap10_cap11.py`: `10/10 passed, 0 failed`.
- `python/test_trainer.py`: 11 tests run, `OK` (verified after CAP-10/CAP-11 edits).
- `python/test_teacher.py`: 5 tests run, `OK`.
- `/home/dev/.cache/krunkbots`: unchanged during tests (all PoC and test runs used `tempfile.TemporaryDirectory()`).
