#!/usr/bin/env python3
"""Build 5-worker Google Colab GPU training notebooks and single-cell bootstrap.

Generates:
  - colab/krunkbots_train.ipynb (generic notebook, defaults to WORKER_ID=0)
  - colab/krunkbots_worker_{0..4}.ipynb (5 pre-configured Ultra GPU worker notebooks)
  - colab/bootstrap_single_cell.py (self-contained single-cell bootstrap)

All notebooks run with zero Google Drive OAuth, pull datasets and warm-start
champion over HTTPS from KRUNKBOTS_DATA_URL (default https://krunkbots.int.eli.gift/data/),
embed trainer.py + compile_dataset.py + model_soup.py + epoch_arena_tournament.py
(zero repo checkout, zero /home/dev paths, zero npm), and HTTP POST checkpoints
every round to KRUNKBOTS_CKPT_URL (default https://krunkbots.int.eli.gift/ckpt)
so devbox's promoter can evaluate, gate, and deploy winners to edge.
"""

from __future__ import annotations

import base64
import gzip
import json
import sys
from pathlib import Path

ROOT = Path("/home/dev/src/krunkbots")
TRAINER_SRC = ROOT / "python" / "trainer.py"
COMPILER_SRC = ROOT / "python" / "compile_dataset.py"
SOUP_SRC = ROOT / "python" / "model_soup.py"
ARENA_SRC = ROOT / "python" / "epoch_arena_tournament.py"
OUT_IPYNB = ROOT / "colab" / "krunkbots_train.ipynb"
OUT_SINGLE = ROOT / "colab" / "bootstrap_single_cell.py"

WORKER_RECIPES = [
    {
        "worker_id": 0,
        "name": "combat_awbc_dagger",
        "desc": "Combat AWBC/DAgger fire & aim mastery (high combat_los_weight)",
        "bc_epochs": 24,
        "refine_mode": "none",
        "refine_epochs": 0,
        "lr": "2e-4",
        "anchor_coef": "0.02",
        "aux_weight": "0.02",
        "combat_los_weight": "12.0",
        "fire_pos_weight": "1.5",
        "aim_loss_weight": "1.5",
        "tier_weights": "S:2.0,A:1.5,B:0.75,C:0.35,D:0.20",
        "seed": 202600,
    },
    {
        "worker_id": 1,
        "name": "anti_overfit_5ag",
        "desc": "5-agent anti-overfit generalization (stronger KL anchor, conservative LR)",
        "bc_epochs": 20,
        "refine_mode": "none",
        "refine_epochs": 0,
        "lr": "1e-4",
        "anchor_coef": "0.08",
        "aux_weight": "0.03",
        "combat_los_weight": "6.0",
        "fire_pos_weight": "1.2",
        "aim_loss_weight": "1.2",
        "tier_weights": "S:2.0,A:1.5,B:0.75,C:0.35,D:0.20",
        "seed": 202611,
    },
    {
        "worker_id": 2,
        "name": "sa_human_movement",
        "desc": "S/A-tier human movement/rhythm regularization with combat backbone",
        "bc_epochs": 24,
        "refine_mode": "none",
        "refine_epochs": 0,
        "lr": "1.5e-4",
        "anchor_coef": "0.04",
        "aux_weight": "0.08",
        "combat_los_weight": "8.0",
        "fire_pos_weight": "1.3",
        "aim_loss_weight": "1.3",
        "tier_weights": "S:3.0,A:2.0,B:0.50,C:0.20,D:0.10",
        "seed": 202622,
    },
    {
        "worker_id": 3,
        "name": "high_aggression_combat",
        "desc": "High shot volume & aggressive tracking for hard/expert lobbies",
        "bc_epochs": 28,
        "refine_mode": "none",
        "refine_epochs": 0,
        "lr": "2.5e-4",
        "anchor_coef": "0.015",
        "aux_weight": "0.015",
        "combat_los_weight": "18.0",
        "fire_pos_weight": "2.0",
        "aim_loss_weight": "2.0",
        "tier_weights": "S:2.0,A:1.5,B:0.75,C:0.35,D:0.20",
        "seed": 202633,
    },
    {
        "worker_id": 4,
        "name": "selfplay_ppo_explore",
        "desc": "Anchored BC warm-start followed by PPO exploration refinement",
        "bc_epochs": 12,
        "refine_mode": "ppo",
        "refine_epochs": 16,
        "lr": "1e-4",
        "anchor_coef": "0.05",
        "aux_weight": "0.02",
        "combat_los_weight": "10.0",
        "fire_pos_weight": "1.4",
        "aim_loss_weight": "1.4",
        "tier_weights": "S:2.0,A:1.5,B:0.75,C:0.35,D:0.20",
        "seed": 202644,
    },
]


def encode_file(path: Path) -> str:
    raw = path.read_bytes()
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    return base64.b64encode(gz).decode("ascii")


def make_bootstrap_code(
    trainer_b64: str,
    compiler_b64: str,
    soup_b64: str,
    arena_b64: str,
    default_worker_id: int = 0,
) -> str:
    recipes_json = json.dumps(WORKER_RECIPES, indent=4)
    return f'''# KrunkBots 5-Worker Continuous Google Colab Ultra GPU Bootstrap
# (KRBOT1: 48->128->64->14, 15,438 params, Wave 1 o[38..47] + return-fire + 4 aux heads)
# Default KRUNKBOTS_WORKERS=5 (runs all 5 workers in parallel inside 1 Colab GPU session).
# Zero OAuth; uses HTTPS endpoints for data and checkpoints.
# Zero /home/dev paths, zero npm, zero repo checkout required.

import base64, concurrent.futures, gzip, hashlib, json, os, shutil, subprocess, sys, threading, time, urllib.error, urllib.request, uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

try:
    import requests as _requests
except ImportError:
    _requests = None

# --- 0. Worker configuration (override via env vars or edit here) ---
RECIPES = {recipes_json}
_DEFAULT_WORKERS = "8" if torch.cuda.is_available() else "5"
NUM_WORKERS = int(os.environ.get("KRUNKBOTS_WORKERS", _DEFAULT_WORKERS))
if NUM_WORKERS < 1:
    raise ValueError(f"KRUNKBOTS_WORKERS must be >= 1, got {{NUM_WORKERS}}")
WORKER_INDEX = int(
    os.environ.get(
        "KRUNKBOTS_WORKER_INDEX",
        os.environ.get("KRUNKBOTS_WORKER_ID", "{default_worker_id}"),
    )
)
if not (0 <= WORKER_INDEX < len(RECIPES)):
    raise ValueError(f"KRUNKBOTS_WORKER_INDEX must be 0..{{len(RECIPES)-1}}, got {{WORKER_INDEX}}")

_EXTRA_BC_RECIPE_CYCLE = [0, 2, 3, 1]
if NUM_WORKERS == 1:
    ACTIVE_SLOTS = [(0, WORKER_INDEX)]
else:
    _base = [(i, (WORKER_INDEX + i) % len(RECIPES)) for i in range(min(NUM_WORKERS, len(RECIPES)))]
    _extra = [
        (i, _EXTRA_BC_RECIPE_CYCLE[(i - len(RECIPES)) % len(_EXTRA_BC_RECIPE_CYCLE)])
        for i in range(len(RECIPES), NUM_WORKERS)
    ]
    ACTIVE_SLOTS = _base + _extra
ACTIVE_WORKER_IDS = [wid for _, wid in ACTIVE_SLOTS]

DATA_URL = (
    os.environ.get("KRUNKBOTS_DATA_URL")
    or globals().get("KRUNKBOTS_DATA_URL")
    or "https://krunkbots.int.eli.gift/data/"
).rstrip("/") + "/"
CKPT_URL = (
    os.environ.get("KRUNKBOTS_CKPT_URL")
    or globals().get("KRUNKBOTS_CKPT_URL")
    or "https://krunkbots.int.eli.gift/ckpt"
).rstrip("/")
AUTH_TOKEN = os.environ.get("KRUNKBOTS_AUTH_TOKEN", "").strip()
HTTP_TIMEOUT_SEC = float(os.environ.get("KRUNKBOTS_HTTP_TIMEOUT_SEC", "120"))
UPLOAD_THREADS = max(1, int(os.environ.get("KRUNKBOTS_UPLOAD_THREADS", "12")))
BC_EPOCH_MULT = max(1, int(os.environ.get("KRUNKBOTS_BC_EPOCH_MULT", "2" if torch.cuda.is_available() else "1")))
MIX_CS2 = os.environ.get("KRUNKBOTS_MIX_CS2", "1").strip().lower() not in ("0", "false", "no")
# Strictly clamp CS2 auxiliary combat/aim prior ratio/weight to [0.05, 0.15] (default 0.10).
CS2_RATIO = max(0.05, min(0.15, float(os.environ.get("KRUNKBOTS_CS2_RATIO", "0.10"))))
CS2_SOURCE_WEIGHTS = f"cs2_demo:{{CS2_RATIO:.3f}}"
CS2_WEIGHT = CS2_RATIO
CS2_SLOT_MASK_DESC = "neutral_sentinels_o9_o10_o29_36_o40_combat_prior_only"
DRIVE_SUBDIR = os.environ.get("KRUNKBOTS_DRIVE_SUBDIR", "krunk-bots")
CONTINUOUS = os.environ.get("KRUNKBOTS_CONTINUOUS", "1").strip().lower() not in ("0", "false", "no")
MAX_ROUNDS = int(os.environ.get("KRUNKBOTS_MAX_ROUNDS", "0"))  # 0 = run forever
ROUND_COOLDOWN_SEC = float(os.environ.get("KRUNKBOTS_ROUND_COOLDOWN_SEC", "2"))
TIME_BUDGET_SEC = float(os.environ.get("KRUNKBOTS_TIME_BUDGET_SEC", "3600"))
MAX_VRAM_GB = float(os.environ.get("KRUNKBOTS_MAX_VRAM_GB", "0"))  # 0 = full GPU VRAM
KEEP_LOCAL_RUNS = int(os.environ.get("KRUNKBOTS_KEEP_LOCAL_RUNS", "2"))

print(
    f"[session] workers={{NUM_WORKERS}} active_ids={{ACTIVE_WORKER_IDS}} "
    f"bc_epoch_mult={{BC_EPOCH_MULT}} upload_threads={{UPLOAD_THREADS}} "
    f"mix_cs2={{MIX_CS2}} cs2_ratio={{CS2_RATIO}} cs2_weight={{CS2_WEIGHT}} "
    f"continuous={{CONTINUOUS}} max_rounds={{MAX_ROUNDS}}"
)
print(f"[session] data_url={{DATA_URL}} ckpt_url={{CKPT_URL}}")
for slot_idx, wid in ACTIVE_SLOTS:
    print(f"[slot {{slot_idx}} w{{wid}}] name={{RECIPES[wid]['name']}} desc={{RECIPES[wid]['desc']}}")

# --- 1. Local workspace paths (no Drive OAuth) ---
if "KRUNKBOTS_LOCAL_ROOT" in os.environ:
    WORK_ROOT = Path(os.environ["KRUNKBOTS_LOCAL_ROOT"])
elif Path("/content").is_dir():
    WORK_ROOT = Path("/content/krunkbots")
else:
    WORK_ROOT = Path("/tmp/krunkbots_colab_local")

WORK_CODE = WORK_ROOT / "code"
LOCAL_DATA = WORK_ROOT / "data"
WORK_CODE.mkdir(parents=True, exist_ok=True)
LOCAL_DATA.mkdir(parents=True, exist_ok=True)

# --- 2. Materialize embedded trainer.py, compile_dataset.py, model_soup.py, epoch_arena_tournament.py ---
EMBEDDED_FILES = {{
    "trainer.py": "{trainer_b64}",
    "compile_dataset.py": "{compiler_b64}",
    "model_soup.py": "{soup_b64}",
    "epoch_arena_tournament.py": "{arena_b64}",
}}
for fname, payload_b64 in EMBEDDED_FILES.items():
    raw = gzip.decompress(base64.b64decode(payload_b64.encode("ascii")))
    target = WORK_CODE / fname
    target.write_bytes(raw)
    print(f"[bootstrap] wrote {{target}} ({{len(raw)}} B, sha256={{hashlib.sha256(raw).hexdigest()[:12]}})")

# Materialize shared-cache launcher so trainer.py reads pre-parsed .npy arrays
# instead of each worker re-parsing dagger.krdemo and enriched.jsonl.gz on CPU.
_CACHED_TRAINER_PY = """import json, os, sys
from pathlib import Path
import numpy as np
import trainer

_CACHE_MAP_JSON = os.environ.get("KRUNKBOTS_PARSED_CACHE_MAP", "")
_CACHE_MAP = json.loads(_CACHE_MAP_JSON) if _CACHE_MAP_JSON else {{}}
_CS2_MIX_DIR = os.environ.get("KRUNKBOTS_CS2_MIX_DIR", "")
_CS2_MIX_WEIGHT = float(os.environ.get("KRUNKBOTS_CS2_WEIGHT", "0.5"))
_PRIMARY_DS_RESOLVED = os.environ.get("KRUNKBOTS_PRIMARY_DS_RESOLVED", "")
_ORIG_LOAD = trainer.load_dataset_weighted

def _cached_load_dataset_weighted(
    path,
    tier_map=None,
    tier_weights=None,
    combat_los_weight=1.0,
    default_weight=1.0,
    source_weights=None,
):
    key = str(Path(path).resolve())
    cdir_str = _CACHE_MAP.get(key) or _CACHE_MAP.get(str(path))
    if cdir_str:
        cdir = Path(cdir_str)
        meta_p = cdir / "meta.json"
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            obs = np.load(cdir / "obs.npy")
            act = np.load(cdir / "act.npy")
            mode_arr = np.load(cdir / "mode_ids.npy")
            is_syn = bool(meta.get("is_synthetic", False))
            is_hum = bool(meta.get("is_real_human", False))
            tc_p = cdir / "tier_codes.npy"
            if tc_p.is_file() and (tier_map or tier_weights):
                tier_names = meta.get("tier_names") or [""]
                tw = tier_weights or {{}}
                lut = np.array(
                    [float(tw.get(t, default_weight)) if t else float(default_weight) for t in tier_names],
                    dtype=np.float32,
                )
                tier_codes = np.load(tc_p)
                weights = lut[tier_codes]
            else:
                weights = np.full(len(obs), float(default_weight), dtype=np.float32)
            if combat_los_weight > 1.0:
                los_mask = obs[:, 25] > 0.5
                weights = np.where(los_mask, weights * np.float32(combat_los_weight), weights).astype(np.float32)
            # Mix pre-sliced CS2 combat/aim prior rows (down-weighted 0.05..0.15, never movement-only)
            if _CS2_MIX_DIR and key == _PRIMARY_DS_RESOLVED:
                cs2_d = Path(_CS2_MIX_DIR)
                if (cs2_d / "obs.npy").is_file():
                    c_obs = np.load(cs2_d / "obs.npy")
                    c_act = np.load(cs2_d / "act.npy")
                    c_mode = np.load(cs2_d / "mode_ids.npy")
                    sw_mult = float((source_weights or {{}}).get("cs2_demo", _CS2_MIX_WEIGHT))
                    sw_mult = max(0.05, min(0.15, sw_mult))
                    c_w = np.full(len(c_obs), sw_mult, dtype=np.float32)
                    if combat_los_weight > 1.0:
                        c_los = c_obs[:, 25] > 0.5
                        c_w = np.where(c_los, c_w * np.float32(combat_los_weight), c_w).astype(np.float32)
                    obs = np.concatenate([obs, c_obs], axis=0)
                    act = np.concatenate([act, c_act], axis=0)
                    mode_arr = np.concatenate([mode_arr, c_mode], axis=0)
                    weights = np.concatenate([weights, c_w], axis=0)
            return obs, act, mode_arr, weights, is_syn, is_hum
    return _ORIG_LOAD(
        path,
        tier_map=tier_map,
        tier_weights=tier_weights,
        combat_los_weight=combat_los_weight,
        default_weight=default_weight,
        source_weights=source_weights,
    )

trainer.load_dataset_weighted = _cached_load_dataset_weighted

if __name__ == "__main__":
    sys.exit(trainer.main())
"""
(WORK_CODE / "cached_trainer.py").write_text(_CACHED_TRAINER_PY, encoding="utf-8")
if str(WORK_CODE) not in sys.path:
    sys.path.insert(0, str(WORK_CODE))
import trainer as _trainer_mod

# --- 3. Hardware detection & GPU batch-size auto-tuning (A100 / L4 / T4 / CPU) ---
def query_gpu_stats() -> dict:
    info = {{"gpu_name": "cpu", "vram_total_gb": 0.0, "vram_used_mb": 0.0, "gpu_util_pct": 0.0}}
    if not torch.cuda.is_available():
        return info
    props = torch.cuda.get_device_properties(0)
    info["gpu_name"] = props.name
    info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu_name"] = parts[0]
                info["vram_used_mb"] = float(parts[1])
                info["gpu_util_pct"] = float(parts[3])
    except Exception:
        pass
    return info

has_cuda = torch.cuda.is_available()
DEVICE = "cuda" if has_cuda else "cpu"
hw0 = query_gpu_stats()
if "KRUNKBOTS_BATCH_SIZE" in os.environ:
    BATCH_SIZE = int(os.environ["KRUNKBOTS_BATCH_SIZE"])
elif has_cuda and hw0["vram_total_gb"] >= 35.0:
    BATCH_SIZE = 8192  # A100 / H100
elif has_cuda and hw0["vram_total_gb"] >= 18.0:
    BATCH_SIZE = 8192  # L4 / A10 / V100
elif has_cuda:
    BATCH_SIZE = 8192  # T4 (14.56GB VRAM) with OOM backoff to 4096/2048/1024
else:
    BATCH_SIZE = 256   # CPU fallback

BATCH_BACKOFF_SCHEDULE = [b for b in (BATCH_SIZE, 4096, 2048, 1024) if b <= BATCH_SIZE] if has_cuda else [BATCH_SIZE]
BATCH_BACKOFF_SCHEDULE = list(dict.fromkeys(BATCH_BACKOFF_SCHEDULE))

PER_WORKER_VRAM_GB = round(MAX_VRAM_GB / len(ACTIVE_SLOTS), 2) if (MAX_VRAM_GB > 0 and len(ACTIVE_SLOTS) > 1) else MAX_VRAM_GB

print(
    f"[hw] torch={{torch.__version__}} cuda={{has_cuda}} device={{DEVICE}} "
    f"gpu={{hw0['gpu_name']}} vram={{hw0['vram_total_gb']}}GB batch_size={{BATCH_SIZE}} "
    f"backoff={{BATCH_BACKOFF_SCHEDULE}} parallel_workers={{len(ACTIVE_SLOTS)}} per_worker_vram_gb={{PER_WORKER_VRAM_GB}}"
)

# --- 4. Helper functions for HTTP data pull, shared dataset cache, parallel checkpoint POST ---
_HTTP_CACHE: dict[str, dict[str, str]] = {{}}
_WORKER_POST_FAILURES: dict[int, int] = {{wid: 0 for wid in range(len(RECIPES))}}
_POST_FAIL_LOCK = threading.Lock()
_THREAD_LOCAL_HTTP = threading.local()
PARSED_CACHE_ROOT = LOCAL_DATA / "parsed_cache"
PARSED_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

def _get_http_session():
    if _requests is None:
        return None
    sess = getattr(_THREAD_LOCAL_HTTP, "session", None)
    if sess is None:
        sess = _requests.Session()
        adapter = _requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL_HTTP.session = sess
    return sess

def prepare_dataset_cache(
    primary_ds: Path | None,
    aux_ds: Path | None,
    profiles_local: Path | None,
    primary_sha: str,
    aux_sha: str,
    prof_sha: str,
) -> dict[str, str]:
    cache_map: dict[str, str] = {{}}
    tier_map = _trainer_mod.load_skill_tier_map(profiles_local) if profiles_local is not None else {{}}

    def _ensure_one(ds_path: Path | None, ds_sha: str) -> None:
        if ds_path is None or not ds_path.is_file():
            return
        is_jsonl = ds_path.suffix in (".jsonl", ".gz")
        tag = f"{{ds_path.name}}_{{ds_sha}}_{{prof_sha if is_jsonl else 'notier'}}"
        cdir = PARSED_CACHE_ROOT / tag
        meta_p = cdir / "meta.json"
        if not meta_p.is_file():
            t_parse = time.monotonic()
            tmp_dir = PARSED_CACHE_ROOT / f"{{tag}}.tmp.{{uuid.uuid4().hex[:8]}}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            try:
                if is_jsonl and tier_map:
                    tier_names = [""] + sorted(set(tier_map.values()))
                    sentinel_w = {{t: float(i) for i, t in enumerate(tier_names) if t}}
                    obs, act, mode_arr, w_sent, is_syn, is_hum = _trainer_mod._load_jsonl_weighted(
                        ds_path,
                        tier_map=tier_map,
                        tier_weights=sentinel_w,
                        default_weight=0.0,
                    )
                    tier_codes = np.rint(w_sent).astype(np.uint8)
                    np.save(tmp_dir / "tier_codes.npy", tier_codes)
                else:
                    tier_names = [""]
                    obs, act, mode_arr, is_syn, is_hum = _trainer_mod.load_dataset_with_modes(ds_path)
                np.save(tmp_dir / "obs.npy", obs)
                np.save(tmp_dir / "act.npy", act)
                np.save(tmp_dir / "mode_ids.npy", mode_arr)
                (tmp_dir / "meta.json").write_text(
                    json.dumps({{
                        "source": ds_path.name,
                        "sha16": ds_sha,
                        "rows": int(len(obs)),
                        "is_synthetic": bool(is_syn),
                        "is_real_human": bool(is_hum),
                        "tier_names": tier_names,
                    }}) + "\\n",
                    encoding="utf-8",
                )
                if cdir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                else:
                    os.replace(tmp_dir, cdir)
                print(
                    f"[cache] parsed {{ds_path.name}} once (rows={{len(obs)}} elapsed={{time.monotonic()-t_parse:.2f}}s) -> {{cdir.name}}",
                    flush=True,
                )
            except Exception as exc:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                print(f"[cache] WARN failed to cache {{ds_path.name}}: {{exc}}", flush=True)
                return
        cache_map[str(ds_path.resolve())] = str(cdir)
        cache_map[str(ds_path)] = str(cdir)

    _ensure_one(primary_ds, primary_sha)
    _ensure_one(aux_ds, aux_sha)
    return cache_map

def prepare_cs2_splits(
    cs2_paths: list[Path],
    cs2_sha: str,
    krunk_rows: int,
    ratio: float,
) -> dict:
    info = {{"train_dir": "", "val_obs": None, "val_act": None, "train_rows": 0, "val_rows": 0, "total_rows": 0}}
    valid_paths = [p for p in cs2_paths if p is not None and p.is_file()]
    if not valid_paths or ratio <= 0.0:
        return info
    tag = f"cs2_split_{{cs2_sha}}_r{{int(round(ratio * 1000))}}_k{{krunk_rows}}"
    cdir = PARSED_CACHE_ROOT / tag
    val_dir = PARSED_CACHE_ROOT / f"cs2_val_{{cs2_sha}}"
    if not (cdir / "obs.npy").is_file() or not (val_dir / "obs.npy").is_file():
        t0 = time.monotonic()
        obs_parts, act_parts, mode_parts = [], [], []
        for p in valid_paths:
            o_p, a_p, m_p, _, _ = _trainer_mod.load_dataset_with_modes(p)
            obs_parts.append(o_p)
            act_parts.append(a_p)
            mode_parts.append(m_p)
        obs = np.concatenate(obs_parts, axis=0)
        act = np.concatenate(act_parts, axis=0)
        mode_arr = np.concatenate(mode_parts, axis=0)
        # Keep only CS2 combat/aim-active rows (enemy LOS or firing or active aim delta) so CS2
        # never pollutes Krunk slide-hop movement slots; enforce neutral sentinels on unmappable slots.
        obs[:, 9] = 0.0
        obs[:, 10] = 0.0
        obs[:, 29:37] = 1.0
        obs[:, 40] = 1.0
        n_total = len(obs)
        if n_total < 100:
            return info
        # Deterministic 90/10 train/val split (tail 10% held out for CS2-only validation)
        n_val = max(100, int(n_total * 0.10))
        n_train_avail = n_total - n_val
        val_obs = np.ascontiguousarray(obs[n_train_avail:], dtype=np.float32)
        val_act = np.ascontiguousarray(act[n_train_avail:], dtype=np.float32)
        val_dir.mkdir(parents=True, exist_ok=True)
        np.save(val_dir / "obs.npy", val_obs)
        np.save(val_dir / "act.npy", val_act)

        target_cs2 = int(round(krunk_rows * ratio / max(1.0 - ratio, 1e-6))) if krunk_rows > 0 else n_train_avail
        n_take = min(max(1, target_cs2), n_train_avail)
        if n_take < n_train_avail:
            rng = np.random.default_rng(20261225)
            sel = np.sort(rng.choice(n_train_avail, size=n_take, replace=False))
            tr_obs = np.ascontiguousarray(obs[sel], dtype=np.float32)
            tr_act = np.ascontiguousarray(act[sel], dtype=np.float32)
            tr_mode = np.ascontiguousarray(mode_arr[sel], dtype=np.int64)
        else:
            tr_obs = np.ascontiguousarray(obs[:n_train_avail], dtype=np.float32)
            tr_act = np.ascontiguousarray(act[:n_train_avail], dtype=np.float32)
            tr_mode = np.ascontiguousarray(mode_arr[:n_train_avail], dtype=np.int64)
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "obs.npy", tr_obs)
        np.save(cdir / "act.npy", tr_act)
        np.save(cdir / "mode_ids.npy", tr_mode)
        (cdir / "meta.json").write_text(
            json.dumps({{"train_rows": int(len(tr_obs)), "val_rows": int(len(val_obs)), "total_rows": int(n_total)}}) + "\\n",
            encoding="utf-8",
        )
        print(
            f"[cs2] cached split from {{[p.name for p in valid_paths]}} (total={{n_total}} train={{len(tr_obs)}} val={{len(val_obs)}} "
            f"elapsed={{time.monotonic()-t0:.2f}}s)",
            flush=True,
        )
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    info["train_dir"] = str(cdir)
    info["val_obs"] = np.load(val_dir / "obs.npy")
    info["val_act"] = np.load(val_dir / "act.npy")
    info["train_rows"] = int(meta["train_rows"])
    info["val_rows"] = int(meta["val_rows"])
    info["total_rows"] = int(meta["total_rows"])
    return info

def eval_krbot_cs2_val_loss(krbot_path: Path, val_obs: np.ndarray | None, val_act: np.ndarray | None) -> float | None:
    if val_obs is None or val_act is None or not krbot_path.is_file():
        return None
    try:
        dev = torch.device(DEVICE)
        model = _trainer_mod.KrBotPolicyNet().to(dev)
        model.warm_start_from_krbot1_file(krbot_path)
        model.eval()
        with torch.no_grad():
            t_obs = torch.from_numpy(val_obs).to(dev)
            t_act = torch.from_numpy(val_act).to(dev)
            raw = model(t_obs)
            loss = _trainer_mod.bc_loss_fn(model, raw, t_act)
            val = float(loss.item())
        del model, t_obs, t_act, raw, loss
        if has_cuda:
            torch.cuda.empty_cache()
        return val
    except Exception as exc:
        print(f"[cs2] WARN val eval failed for {{krbot_path.name}}: {{exc}}", flush=True)
        return None

def _base_headers(worker_id: int | None = None) -> dict[str, str]:
    ua = f"krunkbots-colab-worker/{{worker_id}}" if worker_id is not None else "krunkbots-colab-session"
    hdrs = {{"User-Agent": ua}}
    if AUTH_TOKEN:
        hdrs["Authorization"] = f"Bearer {{AUTH_TOKEN}}"
    return hdrs

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch_if_updated(name: str, dst: Path, optional: bool = False) -> tuple[Path | None, bool]:
    url = DATA_URL + name
    headers = _base_headers()
    meta = _HTTP_CACHE.get(name, {{}})
    if dst.is_file() and dst.stat().st_size > 0:
        if meta.get("etag"):
            headers["If-None-Match"] = meta["etag"]
        if meta.get("last_modified"):
            headers["If-Modified-Since"] = meta["last_modified"]
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        if _requests is not None:
            resp = _requests.get(url, headers=headers, stream=True, timeout=HTTP_TIMEOUT_SEC)
            if resp.status_code == 304 and dst.is_file():
                resp.close()
                return dst, False
            if resp.status_code in (403, 404):
                resp.close()
                if not optional or resp.status_code == 403:
                    print(f"[data] WARN HTTP {{resp.status_code}} for {{url}}", flush=True)
                return (dst if dst.is_file() else None), False
            resp.raise_for_status()
            nbytes = 0
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=131072):
                    if chunk:
                        fh.write(chunk)
                        nbytes += len(chunk)
            etag = resp.headers.get("ETag", "")
            last_mod = resp.headers.get("Last-Modified", "")
            resp.close()
        else:
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                    nbytes = 0
                    with tmp.open("wb") as fh:
                        while True:
                            chunk = resp.read(131072)
                            if not chunk:
                                break
                            fh.write(chunk)
                            nbytes += len(chunk)
                    etag = resp.headers.get("ETag", "")
                    last_mod = resp.headers.get("Last-Modified", "")
            except urllib.error.HTTPError as he:
                if he.code == 304 and dst.is_file():
                    return dst, False
                if he.code in (403, 404):
                    if not optional or he.code == 403:
                        print(f"[data] WARN HTTP {{he.code}} for {{url}}", flush=True)
                    return (dst if dst.is_file() else None), False
                raise
        if nbytes <= 0:
            tmp.unlink(missing_ok=True)
            return (dst if dst.is_file() else None), False
        os.replace(tmp, dst)
        _HTTP_CACHE[name] = {{"etag": etag, "last_modified": last_mod}}
        print(f"[data] fetched {{name}} ({{nbytes}} B) from {{url}}", flush=True)
        return dst, True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        if not optional:
            print(f"[data] WARN fetch failed for {{url}}: {{exc}}", flush=True)
        return (dst if dst.is_file() else None), False

def _build_multipart(fields: dict[str, str], file_field: str, filename: str, content_type: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----KrunkBotsBoundary" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(
            f"--{{boundary}}\\r\\n"
            f'Content-Disposition: form-data; name="{{k}}"\\r\\n\\r\\n'
            f"{{v}}\\r\\n".encode("utf-8")
        )
    parts.append(
        f"--{{boundary}}\\r\\n"
        f'Content-Disposition: form-data; name="{{file_field}}"; filename="{{filename}}"\\r\\n'
        f"Content-Type: {{content_type}}\\r\\n\\r\\n".encode("utf-8")
        + data
        + b"\\r\\n"
    )
    parts.append(f"--{{boundary}}--\\r\\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={{boundary}}"

def _post_ckpt_once(worker_id: int, src: Path, upload_name: str, wave_tag: str, file_sha: str) -> tuple[bool, str]:
    ctype = "application/json" if upload_name.endswith(".json") else "application/octet-stream"
    headers = _base_headers(worker_id)
    headers.update({{
        "X-Krunkbots-Worker": str(worker_id),
        "X-Krunkbots-Wave": wave_tag,
        "X-Krunkbots-Filename": upload_name,
        "X-Krunkbots-Sha256": file_sha,
    }})
    fields = {{
        "worker_id": str(worker_id),
        "wave_tag": wave_tag,
        "filename": upload_name,
        "sha256": file_sha,
    }}
    try:
        sess = _get_http_session()
        if sess is not None:
            with src.open("rb") as fh:
                resp = sess.post(
                    CKPT_URL,
                    headers=headers,
                    data=fields,
                    files={{"file": (upload_name, fh, ctype)}},
                    timeout=HTTP_TIMEOUT_SEC,
                )
            if 200 <= resp.status_code < 300:
                return True, f"HTTP {{resp.status_code}}"
            return False, f"HTTP {{resp.status_code}}: {{resp.text[:160]}}"
        else:
            raw = src.read_bytes()
            body, mp_ct = _build_multipart(fields, "file", upload_name, ctype, raw)
            headers["Content-Type"] = mp_ct
            headers["Content-Length"] = str(len(body))
            req = urllib.request.Request(CKPT_URL, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
                code = resp.getcode()
                if 200 <= code < 300:
                    return True, f"HTTP {{code}}"
                return False, f"HTTP {{code}}"
    except Exception as exc:
        return False, str(exc)

def _fallback_copy_ckpt(worker_id: int, src: Path, upload_name: str, wave_tag: str) -> Path:
    drive_mydrive = Path("/content/drive/MyDrive")
    if drive_mydrive.is_dir():
        fb_root = drive_mydrive / DRIVE_SUBDIR / "checkpoints" / f"worker_{{worker_id}}" / wave_tag
    else:
        fb_root = LOCAL_DATA / "fallback_checkpoints" / f"worker_{{worker_id}}" / wave_tag
    fb_root.mkdir(parents=True, exist_ok=True)
    dst = fb_root / upload_name
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dst

def upload_ckpt_file(worker_id: int, src: Path, upload_name: str, wave_tag: str, file_sha: str) -> tuple[bool, str]:
    last_err = ""
    for attempt in range(1, 5):
        ok, info = _post_ckpt_once(worker_id, src, upload_name, wave_tag, file_sha)
        if ok:
            with _POST_FAIL_LOCK:
                _WORKER_POST_FAILURES[worker_id] = 0
            return True, f"post:{{info}}"
        with _POST_FAIL_LOCK:
            _WORKER_POST_FAILURES[worker_id] = _WORKER_POST_FAILURES.get(worker_id, 0) + 1
            fail_cnt = _WORKER_POST_FAILURES[worker_id]
        last_err = info
        if fail_cnt > 3:
            break
        time.sleep(min(2.0 * attempt, 6.0))
    with _POST_FAIL_LOCK:
        fail_cnt = _WORKER_POST_FAILURES.get(worker_id, 0)
    if fail_cnt > 3:
        fb_dst = _fallback_copy_ckpt(worker_id, src, upload_name, wave_tag)
        print(
            f"[ckpt w{{worker_id}}] POST failed {{fail_cnt}}x in a row ({{last_err}}); "
            f"fallback saved -> {{fb_dst}}",
            flush=True,
        )
        return True, f"fallback:{{fb_dst}}"
    return False, last_err

def prune_local_runs(runs_dir: Path, keep: int) -> None:
    if not runs_dir.is_dir() or keep <= 0:
        return
    dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)

def run_single_worker_round(
    slot_idx: int,
    worker_id: int,
    round_idx: int,
    stamp: str,
    primary_ds: Path,
    aux_ds: Path | None,
    profiles_local: Path | None,
    champion_local: Path | None,
    primary_sha: str,
    aux_sha: str,
    champ_sha: str,
    runs_root: Path,
    cache_map: dict[str, str],
    cs2_train_dir: str = "",
) -> dict:
    recipe = RECIPES[worker_id]
    slot_suffix = f"_s{{slot_idx}}" if slot_idx >= len(RECIPES) else ""
    wave_tag = f"{{recipe['name']}}_r{{round_idx}}{{slot_suffix}}_{{stamp}}"
    worker_runs = runs_root / f"worker_{{worker_id}}_slot_{{slot_idx}}"
    local_out = worker_runs / wave_tag
    local_out.mkdir(parents=True, exist_ok=True)
    seed = int(recipe["seed"]) + round_idx * 97 + slot_idx * 1009
    bc_epochs = int(recipe["bc_epochs"]) * BC_EPOCH_MULT

    sub_env = {{
        **os.environ,
        "PYTHONPATH": str(WORK_CODE),
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "KRUNKBOTS_PARSED_CACHE_MAP": json.dumps(cache_map),
        "KRUNKBOTS_PRIMARY_DS_RESOLVED": str(primary_ds.resolve()),
        "KRUNKBOTS_CS2_MIX_DIR": cs2_train_dir if MIX_CS2 else "",
        "KRUNKBOTS_CS2_WEIGHT": str(CS2_WEIGHT),
    }}
    if has_cuda:
        sub_env["CUDA_VISIBLE_DEVICES"] = "0"

    def _build_trainer_cmd(bs: int) -> list[str]:
        c = [
            sys.executable, str(WORK_CODE / "cached_trainer.py"),
            "--arch", "krbot1",
            "--dataset", str(primary_ds),
            "--output-dir", str(local_out),
            "--batch-size", str(bs),
            "--bc-epochs", str(bc_epochs),
            "--refine-mode", str(recipe["refine_mode"]),
            "--refine-epochs", str(recipe["refine_epochs"]),
            "--lr", str(recipe["lr"]),
            "--bc-anchor-coef", str(recipe["anchor_coef"]),
            "--combat-los-weight", str(recipe["combat_los_weight"]),
            "--fire-pos-weight", str(recipe["fire_pos_weight"]),
            "--aim-loss-weight", str(recipe["aim_loss_weight"]),
            "--aux-head-weight", "0.1",
            "--tier-weights", str(recipe["tier_weights"]),
            "--source-weights", CS2_SOURCE_WEIGHTS,
            "--eval-every", "0",
            "--cosine-lr",
            "--export-every-epoch",
            "--device", DEVICE,
            "--max-vram-gb", str(PER_WORKER_VRAM_GB),
            "--time-budget-sec", str(TIME_BUDGET_SEC),
            "--seed", str(seed),
        ]
        if has_cuda:
            c.append("--amp")
        if aux_ds is not None:
            c.extend(["--aux-dataset", str(aux_ds), "--aux-weight", str(recipe["aux_weight"]), "--aux-movement-only"])
        if profiles_local is not None:
            c.extend(["--skill-profiles", str(profiles_local)])
        if champion_local is not None:
            c.extend(["--warm-start-krbot1", str(champion_local)])
        return c

    used_batch_size = BATCH_BACKOFF_SCHEDULE[0]
    print(
        f"[round {{round_idx}} s{{slot_idx}} w{{worker_id}}] START tag={{wave_tag}} recipe={{recipe['name']}} "
        f"batch_size={{used_batch_size}} bc_epochs={{bc_epochs}} primary={{primary_ds.name}}({{primary_sha}}) "
        f"aux={{aux_ds.name if aux_ds else 'none'}}({{aux_sha}}) champ={{champ_sha}}",
        flush=True,
    )
    t0 = time.monotonic()
    rc = -1
    for bs_try in BATCH_BACKOFF_SCHEDULE:
        used_batch_size = bs_try
        cmd = _build_trainer_cmd(bs_try)
        try:
            proc = subprocess.run(cmd, check=False, env=sub_env, cwd=str(WORK_CODE))
            rc = proc.returncode
        except Exception as exc:
            print(f"[round {{round_idx}} s{{slot_idx}} w{{worker_id}}] ERROR launching trainer: {{exc}}", flush=True)
            rc = -1
        if rc == 0:
            break
        if bs_try != BATCH_BACKOFF_SCHEDULE[-1]:
            print(
                f"[round {{round_idx}} s{{slot_idx}} w{{worker_id}}] WARN rc={{rc}} at batch_size={{bs_try}}; backing off",
                flush=True,
            )
    elapsed = time.monotonic() - t0
    hw_post = query_gpu_stats()

    if rc != 0:
        print(
            f"[round {{round_idx}} s{{slot_idx}} w{{worker_id}}] trainer exited rc={{rc}} after {{elapsed:.1f}}s "
            f"gpu_util={{hw_post['gpu_util_pct']}}% vram={{hw_post['vram_used_mb']:.0f}}MB",
            flush=True,
        )
        return {{"slot_idx": slot_idx, "worker_id": worker_id, "rc": rc, "elapsed_sec": round(elapsed, 2), "published": 0}}

    # Build weight-space uniform Model Soup over the last 3 exported epoch checkpoints.
    ep_krbots = sorted(local_out.glob("policy_weights_epoch*.krbot"))
    if len(ep_krbots) >= 2:
        soup_inputs = [str(p) for p in ep_krbots[-3:]]
        soup_cmd = [
            sys.executable, str(WORK_CODE / "model_soup.py"),
            *soup_inputs,
            "--mode", "uniform",
            "--out", str(local_out / "policy_weights_soup_last3.krbot"),
            "--out-json", str(local_out / "policy_weights_soup_last3.json"),
        ]
        subprocess.run(soup_cmd, check=False, env=sub_env, cwd=str(WORK_CODE))

    # Run Epoch Arena validation over all produced .krbot checkpoints in this round.
    all_krbots = sorted(local_out.glob("*.krbot"))
    if all_krbots:
        arena_cmd = [
            sys.executable, str(WORK_CODE / "epoch_arena_tournament.py"),
            *[str(p) for p in all_krbots],
            "--out-dir", str(local_out / "arena"),
            "--validate-only",
        ]
        subprocess.run(arena_cmd, check=False, env=sub_env, cwd=str(WORK_CODE))

    epochs_total = bc_epochs + int(recipe["refine_epochs"])
    ep_per_min = (epochs_total / max(elapsed / 60.0, 1e-6))

    # Generate .meta.json sidecars for every .krbot and upload concurrently via ThreadPoolExecutor + keep-alive Session.
    for f in sorted(local_out.iterdir()):
        if not (f.is_file() and f.suffix == ".krbot"):
            continue
        f_sha = sha256_file(f)
        cmeta = {{
            "worker_id": worker_id,
            "slot_idx": slot_idx,
            "recipe": recipe["name"],
            "round": round_idx,
            "wave_tag": wave_tag,
            "file": f.name,
            "sha256": f_sha,
            "bytes": f.stat().st_size,
            "seed": seed,
            "batch_size": used_batch_size,
            "elapsed_sec": round(elapsed, 2),
            "epochs_per_min": round(ep_per_min, 2),
            "gpu_name": hw_post["gpu_name"],
            "gpu_util_pct": hw_post["gpu_util_pct"],
            "vram_used_mb": hw_post["vram_used_mb"],
            "primary_dataset_sha16": primary_sha,
            "aux_dataset_sha16": aux_sha,
            "warm_start_sha16": champ_sha,
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }}
        meta_local = local_out / (f.stem + ".meta.json")
        meta_local.write_text(json.dumps(cmeta, indent=2) + "\\n", encoding="utf-8")

    # Primary checkpoint uses <wave_tag>_w<index>.krbot (+ .json, .meta.json)
    primary_stem = "policy_weights" if (local_out / "policy_weights.krbot").is_file() else (
        all_krbots[-1].stem if all_krbots else ""
    )
    upload_jobs: list[tuple[Path, str, str]] = []
    for f in sorted(local_out.iterdir()):
        if not (f.is_file() and f.suffix in (".krbot", ".json", ".csv")):
            continue
        if f.name == f"{{primary_stem}}.krbot":
            upload_name = f"{{wave_tag}}_w{{worker_id}}.krbot"
        elif f.name == f"{{primary_stem}}.json":
            upload_name = f"{{wave_tag}}_w{{worker_id}}.json"
        elif f.name == f"{{primary_stem}}.meta.json":
            upload_name = f"{{wave_tag}}_w{{worker_id}}.meta.json"
        else:
            upload_name = f"{{wave_tag}}_w{{worker_id}}__{{f.name}}"
        upload_jobs.append((f, upload_name, sha256_file(f)))

    t_up = time.monotonic()
    published = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=UPLOAD_THREADS) as up_pool:
        up_futs = {{
            up_pool.submit(upload_ckpt_file, worker_id, f, upload_name, wave_tag, f_sha): upload_name
            for f, upload_name, f_sha in upload_jobs
        }}
        for fut in concurrent.futures.as_completed(up_futs):
            upload_name = up_futs[fut]
            try:
                ok, status_msg = fut.result()
            except Exception as exc:
                ok, status_msg = False, str(exc)
            if ok:
                published += 1
            else:
                print(f"[round {{round_idx}} s{{slot_idx}} w{{worker_id}}] WARN upload failed for {{upload_name}}: {{status_msg}}", flush=True)
    up_elapsed = time.monotonic() - t_up

    round_meta = {{
        "worker_id": worker_id,
        "slot_idx": slot_idx,
        "recipe": recipe["name"],
        "round": round_idx,
        "wave_tag": wave_tag,
        "seed": seed,
        "batch_size": used_batch_size,
        "epochs_total": epochs_total,
        "elapsed_sec": round(elapsed, 2),
        "upload_sec": round(up_elapsed, 2),
        "epochs_per_min": round(ep_per_min, 2),
        "gpu_name": hw_post["gpu_name"],
        "gpu_util_pct": hw_post["gpu_util_pct"],
        "vram_used_mb": hw_post["vram_used_mb"],
        "vram_total_gb": hw_post["vram_total_gb"],
        "primary_dataset_sha16": primary_sha,
        "aux_dataset_sha16": aux_sha,
        "warm_start_sha16": champ_sha,
        "published_files": published,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }}
    rm_local = local_out / "worker_meta.json"
    rm_local.write_text(json.dumps(round_meta, indent=2) + "\\n", encoding="utf-8")
    upload_ckpt_file(worker_id, rm_local, f"{{wave_tag}}_w{{worker_id}}__worker_meta.json", wave_tag, sha256_file(rm_local))

    prune_local_runs(worker_runs, KEEP_LOCAL_RUNS)
    primary_krbot_path = str(local_out / f"{{primary_stem}}.krbot") if primary_stem else ""
    print(
        f"[round {{round_idx}} s{{slot_idx}} w{{worker_id}}] DONE elapsed={{elapsed:.1f}}s upload={{up_elapsed:.1f}}s "
        f"throughput={{ep_per_min:.2f}}ep/min batch_size={{used_batch_size}} "
        f"gpu={{hw_post['gpu_name']}} util={{hw_post['gpu_util_pct']}}% vram={{hw_post['vram_used_mb']:.0f}}MB "
        f"published={{published}} -> {{CKPT_URL}}",
        flush=True,
    )
    return {{
        "slot_idx": slot_idx,
        "worker_id": worker_id,
        "rc": 0,
        "elapsed_sec": round(elapsed, 2),
        "upload_sec": round(up_elapsed, 2),
        "ep_per_min": round(ep_per_min, 2),
        "epochs_total": epochs_total,
        "batch_size": used_batch_size,
        "published": published,
        "primary_krbot": primary_krbot_path,
        "wave_tag": wave_tag,
    }}

# --- 5. Continuous auto-looping multi-worker parallel GPU training loop ---
round_idx = 0
best_cs2_soup_val_loss: float | None = None
runs_root = LOCAL_DATA / "runs"
runs_root.mkdir(parents=True, exist_ok=True)

while True:
    if MAX_ROUNDS > 0 and round_idx >= MAX_ROUNDS:
        print(f"[session] reached MAX_ROUNDS={{MAX_ROUNDS}}, stopping.")
        break

    round_start = time.monotonic()
    print(f"[round {{round_idx}}] pulling latest wave inputs from {{DATA_URL}} ...", flush=True)

    dagger_local, d_upd = fetch_if_updated("dagger.krdemo", LOCAL_DATA / "dagger.krdemo", optional=False)
    enriched_gz_local, eg_upd = fetch_if_updated("enriched.jsonl.gz", LOCAL_DATA / "enriched.jsonl.gz", optional=False)
    enriched_local, e_upd = fetch_if_updated("enriched.jsonl", LOCAL_DATA / "enriched.jsonl", optional=True)
    profiles_local, _ = fetch_if_updated("player_skill_profiles.json", LOCAL_DATA / "player_skill_profiles.json", optional=True)
    champion_local, c_upd = fetch_if_updated("champion.krbot", LOCAL_DATA / "champion.krbot", optional=False)
    cs2_krdemo_local, cs2k_upd = fetch_if_updated("cs2_enriched.krdemo", LOCAL_DATA / "cs2_enriched.krdemo", optional=True)
    cs2_jsonl_local, cs2j_upd = fetch_if_updated("cs2_enriched.jsonl.gz", LOCAL_DATA / "cs2_enriched.jsonl.gz", optional=True)
    cs2_big_krdemo_local, cs2b_upd = fetch_if_updated("cs2_9216090725219723660.krdemo", LOCAL_DATA / "cs2_9216090725219723660.krdemo", optional=True)
    fetch_if_updated("cs2_aggregates.json", LOCAL_DATA / "cs2_aggregates.json", optional=True)
    fetch_if_updated("cs2_meta.json", LOCAL_DATA / "cs2_meta.json", optional=True)

    if dagger_local is None and enriched_gz_local is None and enriched_local is None:
        print(f"[round {{round_idx}}] no datasets available at {{DATA_URL}} yet; sleeping {{ROUND_COOLDOWN_SEC}}s", flush=True)
        if not CONTINUOUS:
            break
        time.sleep(max(10.0, ROUND_COOLDOWN_SEC))
        continue

    primary_ds = dagger_local if dagger_local is not None else (enriched_gz_local or enriched_local)
    aux_ds = (enriched_gz_local or enriched_local) if dagger_local is not None else None
    cs2_sources = [p for p in (cs2_krdemo_local, cs2_big_krdemo_local) if p is not None]
    if not cs2_sources and cs2_jsonl_local is not None:
        cs2_sources = [cs2_jsonl_local]
    primary_sha = sha256_file(primary_ds)[:16] if primary_ds is not None else "none"
    aux_sha = sha256_file(aux_ds)[:16] if aux_ds is not None else "none"
    prof_sha = sha256_file(profiles_local)[:16] if profiles_local is not None else "none"
    champ_sha = sha256_file(champion_local)[:16] if champion_local is not None else "none"
    cs2_sha = hashlib.sha256(",".join(sha256_file(p)[:16] for p in cs2_sources).encode("ascii")).hexdigest()[:16] if cs2_sources else "none"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    # Parse primary + aux datasets once and share cached .npy arrays across all parallel workers.
    cache_map = prepare_dataset_cache(primary_ds, aux_ds, profiles_local, primary_sha, aux_sha, prof_sha)
    krunk_rows = 0
    krunk_val_obs = None
    krunk_val_act = None
    if primary_ds is not None:
        p_cdir = cache_map.get(str(primary_ds.resolve()))
        if p_cdir and (Path(p_cdir) / "meta.json").is_file():
            krunk_rows = int(json.loads((Path(p_cdir) / "meta.json").read_text(encoding="utf-8")).get("rows", 0))
            _ko = np.load(Path(p_cdir) / "obs.npy")
            _ka = np.load(Path(p_cdir) / "act.npy")
            krunk_val_obs = np.ascontiguousarray(_ko[-min(5000, len(_ko)):], dtype=np.float32)
            krunk_val_act = np.ascontiguousarray(_ka[-min(5000, len(_ka)):], dtype=np.float32)
            del _ko, _ka
    cs2_info = prepare_cs2_splits(cs2_sources, cs2_sha, krunk_rows, CS2_RATIO) if (MIX_CS2 and cs2_sources) else {{
        "train_dir": "", "val_obs": None, "val_act": None, "train_rows": 0, "val_rows": 0, "total_rows": 0
    }}
    cs2_train_rows = cs2_info["train_rows"]
    cs2_val_rows = cs2_info["val_rows"]
    actual_cs2_ratio = (cs2_train_rows / max(krunk_rows + cs2_train_rows, 1)) if cs2_train_rows > 0 else 0.0

    print(
        f"[round {{round_idx}}] LAUNCHING {{len(ACTIVE_SLOTS)}} parallel workers {{ACTIVE_WORKER_IDS}} "
        f"updated=(d:{{d_upd}},eg:{{eg_upd}},e:{{e_upd}},c:{{c_upd}},cs2k:{{cs2k_upd}},cs2b:{{cs2b_upd}},cs2j:{{cs2j_upd}}) "
        f"mix=(krunk:{{krunk_rows}},cs2:{{cs2_train_rows}},val:{{cs2_val_rows}},ratio:{{actual_cs2_ratio:.3f}},sw:{{CS2_SOURCE_WEIGHTS}},mask:{{CS2_SLOT_MASK_DESC}})",
        flush=True,
    )

    results = []
    gpu_util_samples: list[float] = []
    gpu_vram_samples: list[float] = []
    stop_sampler = threading.Event()

    def _gpu_sampler() -> None:
        while not stop_sampler.is_set():
            st = query_gpu_stats()
            gpu_util_samples.append(float(st["gpu_util_pct"]))
            gpu_vram_samples.append(float(st["vram_used_mb"]))
            stop_sampler.wait(2.0)

    sampler_thread = threading.Thread(target=_gpu_sampler, daemon=True)
    sampler_thread.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ACTIVE_SLOTS)) as pool:
            futs = [
                pool.submit(
                    run_single_worker_round,
                    slot_idx, wid, round_idx, stamp, primary_ds, aux_ds, profiles_local, champion_local,
                    primary_sha, aux_sha, champ_sha, runs_root, cache_map, cs2_info["train_dir"],
                )
                for slot_idx, wid in ACTIVE_SLOTS
            ]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    results.append(fut.result())
                except Exception as exc:
                    print(f"[round {{round_idx}}] WORKER EXCEPTION: {{exc}}", flush=True)
    finally:
        stop_sampler.set()
        sampler_thread.join(timeout=5.0)

    round_elapsed = time.monotonic() - round_start
    hw_round = query_gpu_stats()
    ok_cnt = sum(1 for r in results if r.get("rc") == 0)
    pub_cnt = sum(r.get("published", 0) for r in results)
    tot_epochs = sum(r.get("epochs_total", 0) for r in results if r.get("rc") == 0)
    u_mean = (sum(gpu_util_samples) / len(gpu_util_samples)) if gpu_util_samples else hw_round["gpu_util_pct"]
    u_min = min(gpu_util_samples) if gpu_util_samples else hw_round["gpu_util_pct"]
    u_max = max(gpu_util_samples) if gpu_util_samples else hw_round["gpu_util_pct"]
    v_peak = max(gpu_vram_samples) if gpu_vram_samples else hw_round["vram_used_mb"]

    # Separate Krunk-only and CS2-only validation metrics + independent CS2-only Model Soup candidate line.
    cs2_scored: list[tuple[float, Path, dict]] = []
    krunk_val_losses: list[float] = []
    for r in results:
        pk = r.get("primary_krbot", "")
        if r.get("rc") == 0 and pk and Path(pk).is_file():
            if krunk_val_obs is not None:
                kvl = eval_krbot_cs2_val_loss(Path(pk), krunk_val_obs, krunk_val_act)
                if kvl is not None:
                    krunk_val_losses.append(kvl)
            if cs2_info["val_obs"] is not None:
                vl = eval_krbot_cs2_val_loss(Path(pk), cs2_info["val_obs"], cs2_info["val_act"])
                if vl is not None:
                    cs2_scored.append((vl, Path(pk), r))
    cs2_scored.sort(key=lambda x: x[0])
    krunk_val_best = min(krunk_val_losses) if krunk_val_losses else float("nan")

    cs2_val_best = cs2_scored[0][0] if cs2_scored else float("nan")
    cs2_soup_val = float("nan")
    cs2_verdict = "SKIP"
    if len(cs2_scored) >= 2:
        cs2_soup_dir = runs_root / "cs2_soup" / f"cs2_champion_r{{round_idx}}_{{stamp}}"
        cs2_soup_dir.mkdir(parents=True, exist_ok=True)
        soup_krbot = cs2_soup_dir / "cs2_champion_soup.krbot"
        soup_json = cs2_soup_dir / "cs2_champion_soup.json"
        top_inputs = [str(p) for _, p, _ in cs2_scored[:3]]
        subprocess.run(
            [
                sys.executable, str(WORK_CODE / "model_soup.py"),
                *top_inputs,
                "--mode", "uniform",
                "--out", str(soup_krbot),
                "--out-json", str(soup_json),
            ],
            check=False,
            env={{**os.environ, "PYTHONPATH": str(WORK_CODE)}},
            cwd=str(WORK_CODE),
        )
        if soup_krbot.is_file():
            svl = eval_krbot_cs2_val_loss(soup_krbot, cs2_info["val_obs"], cs2_info["val_act"])
            if svl is not None:
                cs2_soup_val = svl
                if best_cs2_soup_val_loss is None or svl <= best_cs2_soup_val_loss:
                    best_cs2_soup_val_loss = svl
                    cs2_verdict = "KEEP"
                else:
                    cs2_verdict = "REVERT"
                cs2_wave_tag = f"cs2_champion_soup_r{{round_idx}}_{{stamp}}"
                cs2_meta = {{
                    "candidate_line": "cs2_champion",
                    "round": round_idx,
                    "wave_tag": cs2_wave_tag,
                    "krunk_rows": krunk_rows,
                    "cs2_train_rows": cs2_train_rows,
                    "cs2_val_rows": cs2_val_rows,
                    "cs2_ratio_cfg": CS2_RATIO,
                    "cs2_ratio_actual": round(actual_cs2_ratio, 4),
                    "cs2_weight": CS2_WEIGHT,
                    "cs2_val_loss_best_worker": round(cs2_val_best, 6),
                    "cs2_soup_val_loss": round(cs2_soup_val, 6),
                    "cs2_verdict": cs2_verdict,
                    "ingredients": [Path(p).name for p in top_inputs],
                    "sha256": sha256_file(soup_krbot),
                    "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }}
                soup_meta_p = cs2_soup_dir / "cs2_champion_soup.meta.json"
                soup_meta_p.write_text(json.dumps(cs2_meta, indent=2) + "\\n", encoding="utf-8")
                if cs2_verdict == "KEEP":
                    for f_p, u_n in [
                        (soup_krbot, f"{{cs2_wave_tag}}_w0.krbot"),
                        (soup_json, f"{{cs2_wave_tag}}_w0.json"),
                        (soup_meta_p, f"{{cs2_wave_tag}}_w0.meta.json"),
                    ]:
                        if f_p.is_file():
                            ok_u, _ = upload_ckpt_file(0, f_p, u_n, cs2_wave_tag, sha256_file(f_p))
                            if ok_u:
                                pub_cnt += 1
        prune_local_runs(runs_root / "cs2_soup", KEEP_LOCAL_RUNS)

    print(
        f"[round {{round_idx}}] CS2 MIX enabled={{MIX_CS2}} krunk_rows={{krunk_rows}} "
        f"cs2_rows={{cs2_train_rows}} cs2_val_rows={{cs2_val_rows}} "
        f"source_weights={{CS2_SOURCE_WEIGHTS}} w_j_mean={{CS2_WEIGHT:.4f}} "
        f"ratio_cfg={{CS2_RATIO:.3f}} ratio_actual={{actual_cs2_ratio:.3f}} "
        f"mask={{CS2_SLOT_MASK_DESC}} total_epochs={{tot_epochs}} "
        f"krunk_val_loss_best={{krunk_val_best:.4f}} cs2_val_loss_best={{cs2_val_best:.4f}} "
        f"cs2_soup_val_loss={{cs2_soup_val:.4f}} cs2_verdict={{cs2_verdict}}",
        flush=True,
    )
    print(
        f"[round {{round_idx}}] SESSION DONE ok={{ok_cnt}}/{{len(ACTIVE_SLOTS)}} "
        f"total_epochs={{tot_epochs}} published={{pub_cnt}} wall={{round_elapsed:.1f}}s "
        f"batch_size={{BATCH_SIZE}} gpu={{hw_round['gpu_name']}} "
        f"util_mean={{u_mean:.1f}}% util_min={{u_min:.1f}}% util_max={{u_max:.1f}}% "
        f"vram_peak={{v_peak:.0f}}MB samples={{len(gpu_util_samples)}}",
        flush=True,
    )

    round_idx += 1
    if not CONTINUOUS:
        break
    time.sleep(max(1.0, ROUND_COOLDOWN_SEC))

print(f"[session] LOOP EXITED after {{round_idx}} round(s). Checkpoints posted to {{CKPT_URL}}.")
'''


def build_notebook(bootstrap_py: str, worker_id: int, title: str, desc: str) -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# {title}\n",
                    "\n",
                    f"{desc}\n",
                    "\n",
                    f"- **Default mode:** `KRUNKBOTS_WORKERS=5` (runs all 5 workers in parallel on 1 Colab GPU session; set `KRUNKBOTS_WORKERS=1` + `KRUNKBOTS_WORKER_INDEX={worker_id}` for single-worker mode)\n",
                    "- **Training:** Continuous auto-looping GPU training (`KRUNKBOTS_CONTINUOUS=1`, auto-tuned batch size for A100/L4/T4, Wave 1 `o[38..47]` + return-fire + 4 aux heads + Model Soup + Epoch Arena)\n",
                    "- **Inputs (HTTP GET, zero OAuth):** `KRUNKBOTS_DATA_URL` (default `https://krunkbots.int.eli.gift/data/`) -> `enriched.jsonl.gz`, `dagger.krdemo`, `champion.krbot`\n",
                    "- **Outputs (HTTP POST every round per worker):** `KRUNKBOTS_CKPT_URL` (default `https://krunkbots.int.eli.gift/ckpt`, headers `X-Krunkbots-Worker: <index>`, `X-Krunkbots-Wave: <tag>`, files `<tag>_w<index>.krbot`, `<tag>_w<index>.json`, `<tag>_w<index>.meta.json`)\n",
                    "- **Promoter:** `devbox` evaluates uploaded checkpoints via the 10-seed 5-agent Rust harness + greedy cross-worker Model Soup + 3-runtime parity gate and deploys winners to `edge`.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 1: Endpoint constants (edit here or override via env vars) + deps check\n",
                    "KRUNKBOTS_DATA_URL = 'https://krunkbots.int.eli.gift/data/'\n",
                    "KRUNKBOTS_CKPT_URL = 'https://krunkbots.int.eli.gift/ckpt'\n",
                    "\n",
                    "import importlib.util, subprocess, sys\n",
                    "for pkg in ('torch', 'numpy', 'requests'):\n",
                    "    if importlib.util.find_spec(pkg) is None:\n",
                    "        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)\n",
                    "import torch, numpy, requests\n",
                    "print('Ready: torch', torch.__version__, '| numpy', numpy.__version__, '| requests', requests.__version__, '| cuda', torch.cuda.is_available())\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in bootstrap_py.splitlines()],
            },
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main() -> int:
    trainer_b64 = encode_file(TRAINER_SRC)
    compiler_b64 = encode_file(COMPILER_SRC)
    soup_b64 = encode_file(SOUP_SRC)
    arena_b64 = encode_file(ARENA_SRC)
    OUT_SINGLE.parent.mkdir(parents=True, exist_ok=True)

    # Generic default (worker 0)
    boot0 = make_bootstrap_code(trainer_b64, compiler_b64, soup_b64, arena_b64, default_worker_id=0)
    OUT_SINGLE.write_text(boot0, encoding="utf-8")
    nb0 = build_notebook(
        boot0,
        0,
        "KrunkBots Colab GPU Training (Worker 0..4 Master Template)",
        "Self-contained multi-worker GPU notebook. Override `KRUNKBOTS_WORKER_ID=0..4` or open `krunkbots_worker_{0..4}.ipynb` directly.",
    )
    OUT_IPYNB.write_text(json.dumps(nb0, indent=1) + "\n", encoding="utf-8")
    print(f"[build] wrote {OUT_SINGLE} ({OUT_SINGLE.stat().st_size} bytes)")
    print(f"[build] wrote {OUT_IPYNB} ({OUT_IPYNB.stat().st_size} bytes)")

    for rec in WORKER_RECIPES:
        wid = rec["worker_id"]
        boot = make_bootstrap_code(trainer_b64, compiler_b64, soup_b64, arena_b64, default_worker_id=wid)
        out_nb = ROOT / "colab" / f"krunkbots_worker_{wid}.ipynb"
        nb = build_notebook(
            boot,
            wid,
            f"KrunkBots Colab Worker {wid}: {rec['name']}",
            rec["desc"],
        )
        out_nb.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
        print(f"[build] wrote {out_nb} ({out_nb.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
