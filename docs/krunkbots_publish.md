# krunkbots repository publish report

Date: 2026-12-24

## Repository and identity

- Local path: `/home/dev/src/krunkbots`
- Remote URL: `git@github.com:e9x/krunkbots.git`
- Web URL: `https://github.com/e9x/krunkbots`
- Visibility: `PRIVATE` (`isPrivate: true`)
- Default branch: `main`
- Published content commit SHA: `4be04de131b371ac89723213e6cabb212226f2cd` (`4be04de`)
- Previous local HEAD before publish: `9261923`
- GitHub identity check (`gh auth status`): active account `e9x` (scopes `gist`, `read:org`, `repo`, `workflow`), protocol `ssh`
- SSH identity check (`ssh -T git@github.com`): authenticated as `e9x`
- Commit author: `David Reed <reedswork@proton.me>` (zero `Co-Authored-By` trailers)
- `github2` / `jail-github2` used: no
- `gh auth switch` used: no
- CI config (`.github/workflows/`): absent, none added

## Tree size and file count

- Working tree before ignores: `1.8G` (driven by Rust build directories `harness/target/` at `1.5G` and `harness/target-squad/` at `289M`)
- Published tree (`4be04de`): `146` files, `5,375,662` bytes (`5.13 MiB`)
- Push transfer size: `978.08 KiB` compressed (`169` objects, `7` deltas)
- Largest tracked files in `4be04de`:
  - `docs/validation_results.json`: `2,908,994` bytes
  - `docs/game_study.json`: `142,072` bytes
  - `python/teacher.py`: `107,102` bytes
  - `docs/modes_matrix.json`: `105,242` bytes
  - `harness/src/squad.rs`: `92,461` bytes
  - `docs/skill_gap.json`: `85,287` bytes
  - `python/trainer.py`: `78,855` bytes
  - `harness/src/main.rs`: `74,330` bytes

Note: `git commit` initially failed on `/tmp` space exhaustion during SSH signing buffer allocation; retrying with `TMPDIR=/var/tmp/krunk-data/tmp` succeeded.

## Excluded categories and .gitignore updates

No secret values or personal email addresses are reproduced in this report. The pre-publish scan across `151` non-build files checked for: personal account email addresses, private keys, certificates, GitHub/Google/AWS/OpenAI tokens, service account JSON, OAuth client secrets, refresh/access tokens, password literals, cookie jars, HMAC/signing key literals, `.env` files, and large dataset/model artifacts.

Categories excluded via `/home/dev/src/krunkbots/.gitignore`:

- Personal account email references (5 local files kept untracked): `docs/dataset_pipeline.md`, `docs/drive_authorization.md`, `docs/teacher_report.md`, `python/accounts.example.json`, `python/upload_dataset.py`
- Secrets, credentials, keys, tokens, cookies, and sessions: `.env`, `.env.*` (except `.env.example`), `*.key`, `*.pem`, `*.p12`, `*.pfx`, `*.crt`, `*.cer`, `*.jks`, `*.keystore`, `hmac.key`, `signing.key`, `credentials.json`, `token.json`, `client_secret.json`, `client_secrets.json`, `secrets.json`, `service_account*.json`, `rclone.conf`, `*.cookie`, `*.cookies`, `cookies.txt`, `session.json`, `sessions/`
- Rust build outputs: `harness/target/`, `harness/target-squad/`, `target/`, `target-*/`
- Local datasets, model checkpoints, and binary archives: `data/`, `runs/`, `checkpoints/`, `*.jsonl`, `*.jsonl.gz`, `*.csv`, `*.parquet`, `*.bin`, `*.tar`, `*.tar.gz`, `*.tgz`, `*.zip`, `*.onnx`, `*.safetensors`, `*.ckpt`, `*.krbot`, `*.krbot2`, `policy_weights.json`
- Python caches and environments: `__pycache__/`, `*.py[cod]`, `*.pt`, `*.pth`, `.venv/`

Synthetic test-vector hex literals found in `docs/defect_poc/poc_cap_completeness.py:94` and `docs/defect_poc/poc_cap_hmac_replay.py:73-74` were verified to be sequential/reversed dummy vectors (not real signing keys) and remain in the repo.

The previously committed `data/reference_provisional.json` (`1.2K`, from commit `7e4c334`) remains tracked as historical provisional synthetic reference data.

## Verification

### git ls-remote origin

```text
4be04de131b371ac89723213e6cabb212226f2cd	HEAD
4be04de131b371ac89723213e6cabb212226f2cd	refs/heads/main
```

### git remote -v

```text
origin	git@github.com:e9x/krunkbots.git (fetch)
origin	git@github.com:e9x/krunkbots.git (push)
```

### Excluded-item check on pushed HEAD (`4be04de`)

- Excluded path check via `git ls-tree -r --name-only HEAD`: `NONE_FOUND`
- Secret and personal email regex check via `git grep -nEi` on `HEAD`: `ZERO_SECRET_HITS`
- Pre-commit scan across all `146` candidate files: `hits=0`
- Other repos touched (`/home/dev/src/KrunkNative`, `/home/dev/src/KrunkRust`): none
- Worktrees created: none
- Deployments executed: none
