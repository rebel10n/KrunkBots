#!/usr/bin/env python3
"""Build self-contained Colab notebook (`colab/krunkbots_train.ipynb`) and single-cell
clipboard bootstrap (`colab/bootstrap_single_cell.py`) embedding `trainer.py` and
`compile_dataset.py` with zero `/home/dev` assumptions.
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
OUT_IPYNB = ROOT / "colab" / "krunkbots_train.ipynb"
OUT_SINGLE = ROOT / "colab" / "bootstrap_single_cell.py"


def encode_file(path: Path) -> str:
    raw = path.read_bytes()
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    return base64.b64encode(gz).decode("ascii")


def make_bootstrap_code(trainer_b64: str, compiler_b64: str) -> str:
    return f'''# KrunkBots self-contained single-cell Colab T4 bootstrap (KRBOT1: 48->128->64->14, 15,438 params)
# Paste this entire cell into a Google Colab notebook (Runtime -> T4 GPU).
# Zero /home/dev paths, zero npm, zero local wheels required.

import base64, glob, gzip, hashlib, json, os, struct, subprocess, sys
from pathlib import Path
import numpy as np
import torch

# --- 0. Configuration (override via env vars or edit directly) ---
RUN_NAME = os.environ.get("KRUNKBOTS_RUN_NAME", "krbot1_run_01")
POLICY_ARCH = os.environ.get("KRUNKBOTS_POLICY_ARCH", "krbot1")  # "krbot1" (15,438p) or "krbot2" (18,814p)
MODE_KEY = os.environ.get("KRUNKBOTS_MODE_KEY", "")              # e.g. "", "ffa", "point", "ctf"
MODE_ID = int(os.environ.get("KRUNKBOTS_MODE_ID", "0"))          # 0..37
WARM_START_KRBOT1 = os.environ.get("KRUNKBOTS_WARM_START_KRBOT1", "")  # optional KRBOT1 .krbot/.json for krbot2 warm-start
DRIVE_SUBDIR = os.environ.get("KRUNKBOTS_DRIVE_SUBDIR", "krunkbots")
DRIVE_FOLDER_ID = os.environ.get("KRUNKBOTS_DRIVE_FOLDER_ID", "MyDrive/krunkbots")
DATASET_FILENAME = os.environ.get("KRUNKBOTS_DATASET_FILE", "train.npz")
REFERENCE_FILENAME = os.environ.get("KRUNKBOTS_REFERENCE_FILE", "human_ref_holdout.npz")
BATCH_SIZE = int(os.environ.get("KRUNKBOTS_BATCH_SIZE", "256"))
BC_EPOCHS = int(os.environ.get("KRUNKBOTS_BC_EPOCHS", "30"))
REFINE_MODE = os.environ.get("KRUNKBOTS_REFINE_MODE", "ppo")
REFINE_EPOCHS = int(os.environ.get("KRUNKBOTS_REFINE_EPOCHS", "12"))
TIME_BUDGET_SEC = float(os.environ.get("KRUNKBOTS_TIME_BUDGET_SEC", "10800"))

# --- 1. Mount Google Drive (or fallback directory when run outside Colab) ---
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_ROOT = Path("/content/drive/MyDrive") / DRIVE_SUBDIR
    WORK_CODE = Path("/content/krunkbots_code")
except ImportError:
    DRIVE_ROOT = Path(os.environ.get("KRUNKBOTS_LOCAL_ROOT", "/tmp/krunkbots_colab_local"))
    WORK_CODE = DRIVE_ROOT / "code"

WORK_CODE.mkdir(parents=True, exist_ok=True)
ROOT_DATASETS_DIR = DRIVE_ROOT / "datasets"
DATASETS_DIR = (ROOT_DATASETS_DIR / "modes" / MODE_KEY) if MODE_KEY else ROOT_DATASETS_DIR
SHARDS_DIR = DATASETS_DIR / "shards"
OUTPUT_DIR = DRIVE_ROOT / "runs" / RUN_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- 2. Materialize embedded trainer.py and compile_dataset.py (no repo checkout needed) ---
EMBEDDED_FILES = {{
    "trainer.py": "{trainer_b64}",
    "compile_dataset.py": "{compiler_b64}",
}}
for fname, payload_b64 in EMBEDDED_FILES.items():
    raw = gzip.decompress(base64.b64decode(payload_b64.encode("ascii")))
    target = WORK_CODE / fname
    target.write_bytes(raw)
    print(f"[bootstrap] wrote {{target}} ({{len(raw)}} bytes, sha256={{hashlib.sha256(raw).hexdigest()[:12]}})")

# --- 3. Hardware report (T4 GPU vs CPU fallback) ---
has_cuda = torch.cuda.is_available()
print(f"[hw] torch={{torch.__version__}} cuda={{has_cuda}}")
if has_cuda:
    print(f"[hw] gpu={{torch.cuda.get_device_name(0)}}")
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], capture_output=True, text=True).stdout.strip())
else:
    print("[hw] CPU fallback active (AMP disabled automatically)")

# --- 4. Resolve dataset from Drive: prefer real human shards, fall back explicitly to scripted proxy ---
# Priority 1: human_train.npz or human_shards/*.jsonl.gz (real server_auth human capture)
# Priority 2: train.npz or shards/*.jsonl.gz (generic; inspects metadata_json for provenance)
# Priority 3: scripted_proxy_v1.npz (explicit proxy fallback, never labeled human)
human_npz = DATASETS_DIR / "human_train.npz"
human_shards = sorted(glob.glob(str(DATASETS_DIR / "human_shards" / "*.jsonl.gz")) + glob.glob(str(DATASETS_DIR / "human_shards" / "*.jsonl")))
generic_npz = DATASETS_DIR / DATASET_FILENAME
generic_shards = sorted(glob.glob(str(SHARDS_DIR / "*.jsonl.gz")) + glob.glob(str(SHARDS_DIR / "*.jsonl")))
proxy_npz = DATASETS_DIR / "scripted_proxy_v1.npz"
if not proxy_npz.exists():
    proxy_npz = ROOT_DATASETS_DIR / "scripted_proxy_v1.npz"

if human_npz.exists():
    dataset_path = human_npz
    dataset_tier = "human_npz"
    provenance_tag = "[PROV] server_auth_human_no_holdout_ref"
elif human_shards:
    print(f"[data] compiling {{len(human_shards)}} real human shards -> {{human_npz}}")
    subprocess.run([sys.executable, str(WORK_CODE / "compile_dataset.py"), "--human-only", "--input", *human_shards, "--output", str(human_npz)], check=True)
    dataset_path = human_npz
    dataset_tier = "human_shards_compiled"
    provenance_tag = "[PROV] server_auth_human_no_holdout_ref"
elif generic_npz.exists():
    dataset_path = generic_npz
    dataset_tier = "generic_npz"
    provenance_tag = ""
elif generic_shards:
    print(f"[data] compiling {{len(generic_shards)}} shards -> {{generic_npz}}")
    subprocess.run([sys.executable, str(WORK_CODE / "compile_dataset.py"), "--input", *generic_shards, "--output", str(generic_npz)], check=True)
    dataset_path = generic_npz
    dataset_tier = "generic_shards_compiled"
    provenance_tag = ""
elif proxy_npz.exists():
    dataset_path = proxy_npz
    dataset_tier = "scripted_proxy_fallback"
    provenance_tag = "[PROV] scripted_proxy_v1_fallback"
else:
    raise FileNotFoundError(
        f"No dataset found under {{DATASETS_DIR}}. Expected one of: "
        f"human_train.npz, human_shards/*.jsonl.gz, {{DATASET_FILENAME}}, shards/*.jsonl.gz, or scripted_proxy_v1.npz."
    )

# --- 5. Print explicit Drive path, selected tier, row/airborne/chained-hop counts, and provenance ---
ref_path = DATASETS_DIR / REFERENCE_FILENAME
print(f"[drive] folder_id={{DRIVE_FOLDER_ID}}")
print(f"[drive] root={{DRIVE_ROOT}}")
print(f"[drive] selected_tier={{dataset_tier}} dataset_file={{dataset_path}} ({{dataset_path.stat().st_size}} bytes)")
if dataset_path.suffix == ".npz":
    z = np.load(dataset_path, allow_pickle=False)
    n_rows = int(len(z["tick"]))
    n_eps = int(len(z["episode_starts"]))
    airborne_ticks = int(np.sum(~z["on_ground"]))
    jump_occ = z["jump_occurred"]
    dwell = z["ground_dwell_ms"]
    chained_hops = int(np.sum(jump_occ & np.isfinite(dwell) & (dwell <= 250.0)))
    meta = json.loads(str(z["metadata_json"].item())) if "metadata_json" in z else {{}}
    if not provenance_tag:
        if meta.get("human_only_filter") and not meta.get("synthetic", False):
            provenance_tag = "[PROV] server_auth_human_no_holdout_ref"
        elif meta.get("synthetic", False):
            provenance_tag = "[PROV] synthetic_smoke_no_human_ref"
        else:
            provenance_tag = "[PROV] scripted_proxy_v1_fallback"
    print(f"[data] rows={{n_rows}} episodes={{n_eps}} airborne_ticks={{airborne_ticks}} total_jumps={{int(np.sum(jump_occ))}} chained_hops={{chained_hops}} synthetic={{meta.get('synthetic', False)}}")
    print(f"[data] provenance={{provenance_tag}}")
else:
    print(f"[data] raw JSONL dataset: {{dataset_path}} provenance={{provenance_tag}}")

if ref_path.exists():
    print(f"[ref] reference_file={{ref_path}} ({{ref_path.stat().st_size}} bytes)")
else:
    print(f"[ref] {{ref_path}} not present -> [PROV] provisional_v0 (authenticity_dist stays blank until real human holdout is supplied)")

# --- 6. Run trainer with AMP (BC only; PPO is strict fp32), imperfection-band shaping, and --resume auto ---
train_cmd = [
    sys.executable, str(WORK_CODE / "trainer.py"),
    "--arch", POLICY_ARCH,
    "--mode-id", str(MODE_ID),
    "--dataset", str(dataset_path),
    "--output-dir", str(OUTPUT_DIR),
    "--batch-size", str(BATCH_SIZE),
    "--bc-epochs", str(BC_EPOCHS),
    "--refine-mode", REFINE_MODE,
    "--refine-epochs", str(REFINE_EPOCHS),
    "--target-imperfection-low", "0.03",
    "--target-imperfection-high", "0.10",
    "--imperfection-penalty", "0.40",
    "--time-budget-sec", str(TIME_BUDGET_SEC),
    "--resume", "auto",
    "--amp",
]
if POLICY_ARCH == "krbot2" and WARM_START_KRBOT1:
    train_cmd.extend(["--warm-start-krbot1", WARM_START_KRBOT1])
if ref_path.exists():
    train_cmd.extend(["--reference", str(ref_path)])
print("[run]", " ".join(train_cmd))
proc = subprocess.run(train_cmd, check=False)
if proc.returncode != 0:
    raise RuntimeError(f"trainer.py exited with status {{proc.returncode}}")

# --- 7. Verify exported JSON + KRBOT1 binary and run f32 parity self-check (<= 5.6e-8) ---
weights_json = OUTPUT_DIR / "policy_weights.json"
weights_krbot = OUTPUT_DIR / "policy_weights.krbot"
metrics_csv = OUTPUT_DIR / "metrics.csv"
assert weights_json.exists(), f"Missing {{weights_json}}"
assert weights_krbot.exists(), f"Missing {{weights_krbot}}"

wdata = json.loads(weights_json.read_text(encoding="utf-8"))
krbot_raw = weights_krbot.read_bytes()
if POLICY_ARCH == "krbot2":
    assert wdata["schema"] == "krunkbots-mlp-v2"
    assert wdata["obs_dim"] == 72 and wdata["act_dim"] == 14
    param_count = sum(len(r) for r in wdata["mode_embed"]) + sum(len(l["bias"]) + sum(len(r) for r in l["weight"]) for l in wdata["layers"])
    assert param_count == 18814, f"Expected 18814 params, got {{param_count}}"
    assert krbot_raw[:8] == b"KRBOT2\\x00\\x00" and len(krbot_raw) == 75292

    rng = np.random.default_rng(20261224)
    core_batch = rng.uniform(-1.0, 1.0, size=(16, 48)).astype(np.float32)
    mctx_batch = rng.uniform(-1.0, 1.0, size=(16, 16)).astype(np.float32)
    mids = np.arange(16, dtype=np.int64) % 38

    def eval_scalar_f32_v2(emb_mat, layers_list):
        outs = np.zeros((len(core_batch), 14), dtype=np.float32)
        for idx in range(len(core_batch)):
            cur = np.concatenate([core_batch[idx], mctx_batch[idx], emb_mat[mids[idx]]]).astype(np.float32)
            for w_mat, b_vec, act_name in layers_list:
                nxt = np.zeros(len(b_vec), dtype=np.float32)
                for o in range(len(b_vec)):
                    acc = np.float32(b_vec[o])
                    row = w_mat[o]
                    for i in range(len(cur)):
                        acc = np.float32(acc + np.float32(row[i] * cur[i]))
                    if act_name == "relu" and acc < np.float32(0.0):
                        acc = np.float32(0.0)
                    nxt[o] = acc
                cur = nxt
            outs[idx] = cur
        return outs

    j_emb = np.array(wdata["mode_embed"], dtype=np.float32)
    j_layers = [(np.array(l["weight"], dtype=np.float32), np.array(l["bias"], dtype=np.float32), l["activation"]) for l in wdata["layers"]]
    floats = np.frombuffer(krbot_raw[36:], dtype="<f4")
    off = 0
    b_emb = floats[off : off + 38 * 8].reshape(38, 8)
    off += 38 * 8
    b_layers = []
    for (in_d, out_d, act_name) in [(72, 128, "relu"), (128, 64, "relu"), (64, 14, "identity")]:
        w_bin = floats[off : off + out_d * in_d].reshape(out_d, in_d)
        off += out_d * in_d
        b_bin = floats[off : off + out_d]
        off += out_d
        b_layers.append((w_bin, b_bin, act_name))
    json_vs_bin_max_err = float(np.max(np.abs(eval_scalar_f32_v2(j_emb, j_layers) - eval_scalar_f32_v2(b_emb, b_layers))))
    assert json_vs_bin_max_err <= 5.6e-8, f"JSON vs KRBOT2 binary mismatch: {{json_vs_bin_max_err}}"
    print(f"[verify] KRBOT2 OK: json={{weights_json.stat().st_size}} B | krbot={{len(krbot_raw)}} B | params={{param_count}} | json_vs_bin_max_err={{json_vs_bin_max_err:.3e}} | tier={{wdata.get('dataset_tier')}} | fixture_only={{wdata['fixture_only_not_trained']}}")
else:
    assert wdata["schema"] == "krunkbots-mlp-v1"
    assert wdata["obs_dim"] == 48 and wdata["act_dim"] == 14
    param_count = sum(len(l["bias"]) + sum(len(r) for r in l["weight"]) for l in wdata["layers"])
    assert param_count == 15438, f"Expected 15438 params, got {{param_count}}"
    assert krbot_raw[:8] == b"KRBOT1\\x00\\x00" and len(krbot_raw) == 61776

    rng = np.random.default_rng(20261224)
    obs_batch = rng.uniform(-1.0, 1.0, size=(32, 48)).astype(np.float32)

    def eval_scalar_f32(layers_list, obs_mat):
        outs = np.zeros((len(obs_mat), 14), dtype=np.float32)
        for idx in range(len(obs_mat)):
            cur = obs_mat[idx].astype(np.float32)
            for w_mat, b_vec, act_name in layers_list:
                nxt = np.zeros(len(b_vec), dtype=np.float32)
                for o in range(len(b_vec)):
                    acc = np.float32(b_vec[o])
                    row = w_mat[o]
                    for i in range(len(cur)):
                        acc = np.float32(acc + np.float32(row[i] * cur[i]))
                    if act_name == "relu" and acc < np.float32(0.0):
                        acc = np.float32(0.0)
                    nxt[o] = acc
                cur = nxt
            outs[idx] = cur
        return outs

    json_layers = [(np.array(l["weight"], dtype=np.float32), np.array(l["bias"], dtype=np.float32), l["activation"]) for l in wdata["layers"]]
    floats = np.frombuffer(krbot_raw[24:], dtype="<f4")
    off = 0
    bin_layers = []
    for (in_d, out_d, act_name) in [(48, 128, "relu"), (128, 64, "relu"), (64, 14, "identity")]:
        w_bin = floats[off : off + out_d * in_d].reshape(out_d, in_d)
        off += out_d * in_d
        b_bin = floats[off : off + out_d]
        off += out_d
        bin_layers.append((w_bin, b_bin, act_name))

    out_json = eval_scalar_f32(json_layers, obs_batch)
    out_bin = eval_scalar_f32(bin_layers, obs_batch)
    json_vs_bin_max_err = float(np.max(np.abs(out_json - out_bin)))

    sys.path.insert(0, str(WORK_CODE))
    from trainer import KrBotPolicyNet
    net = KrBotPolicyNet()
    with torch.no_grad():
        for lin, (wm, bv, _) in zip((net.fc1, net.fc2, net.fc3), json_layers):
            lin.weight.copy_(torch.from_numpy(wm))
            lin.bias.copy_(torch.from_numpy(bv))
        out_torch = net.actor_forward(torch.from_numpy(obs_batch)).numpy()

    torch_mean_err = float(np.mean(np.abs(out_torch - out_json)))
    torch_max_err = float(np.max(np.abs(out_torch - out_json)))
    assert json_vs_bin_max_err <= 5.6e-8, f"JSON vs KRBOT1 binary mismatch: {{json_vs_bin_max_err}}"
    print(f"[verify] policy_weights.json={{weights_json.stat().st_size}} B | policy_weights.krbot={{len(krbot_raw)}} B")
    print(f"[verify] schema={{wdata['schema']}} params={{param_count}} tier={{wdata.get('dataset_tier')}} fixture_only_not_trained={{wdata['fixture_only_not_trained']}}")
    print(f"[verify] parity json_vs_krbot_max_err={{json_vs_bin_max_err:.3e}} torch_mean_err={{torch_mean_err:.3e}} torch_max_err={{torch_max_err:.3e}}")
print("--- metrics.csv tail ---")
lines = metrics_csv.read_text(encoding="utf-8").splitlines()
for line in (lines[:1] + lines[1:][-10:]):
    print(line)
'''


def main() -> int:
    trainer_b64 = encode_file(TRAINER_SRC)
    compiler_b64 = encode_file(COMPILER_SRC)
    bootstrap_py = make_bootstrap_code(trainer_b64, compiler_b64)

    OUT_SINGLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_SINGLE.write_text(bootstrap_py, encoding="utf-8")

    # Build a clean 3-cell self-contained Colab notebook (Markdown overview + optional pip check + full self-contained cell)
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# KrunkBots Colab GPU Training (KRBOT1: 48 -> 128 -> 64 -> 14, 15,438 params)\n",
                    "\n",
                    "Self-contained notebook for one Google account / T4 GPU runtime. Zero `/home/dev` paths, zero `npm`, zero repo checkout required.\n",
                    "\n",
                    "Drive convention (`MyDrive/krunkbots/`):\n",
                    "- `MyDrive/krunkbots/datasets/train.npz` (or `MyDrive/krunkbots/datasets/shards/*.jsonl.gz`, auto-compiled)\n",
                    "- `MyDrive/krunkbots/datasets/human_ref_holdout.npz` (optional; if absent, authenticity metrics are tagged `[PROV] provisional_v0`)\n",
                    "- Outputs written to `MyDrive/krunkbots/runs/<RUN_NAME>/`: `checkpoint_latest.pt`, `checkpoint_best.pt`, `metrics.csv`, `policy_weights.json` (`krunkbots-mlp-v1`), `policy_weights.krbot` (61,776-byte `KRBOT1` binary for `harness --weights`).",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Cell 1: Verify Colab preinstalled torch/numpy (install via pip only if missing; never npm)\n",
                    "import importlib.util, subprocess, sys\n",
                    "for pkg in ('torch', 'numpy'):\n",
                    "    if importlib.util.find_spec(pkg) is None:\n",
                    "        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)\n",
                    "import torch, numpy\n",
                    "print('Ready: torch', torch.__version__, '| numpy', numpy.__version__, '| cuda', torch.cuda.is_available())\n",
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
    OUT_IPYNB.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"[build] wrote {OUT_SINGLE} ({OUT_SINGLE.stat().st_size} bytes)")
    print(f"[build] wrote {OUT_IPYNB} ({OUT_IPYNB.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
