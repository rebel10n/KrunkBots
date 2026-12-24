# KrunkBots self-contained single-cell Colab T4 bootstrap (KRBOT1: 48->128->64->14, 15,438 params)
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
EMBEDDED_FILES = {
    "trainer.py": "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",
    "compile_dataset.py": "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",
}
for fname, payload_b64 in EMBEDDED_FILES.items():
    raw = gzip.decompress(base64.b64decode(payload_b64.encode("ascii")))
    target = WORK_CODE / fname
    target.write_bytes(raw)
    print(f"[bootstrap] wrote {target} ({len(raw)} bytes, sha256={hashlib.sha256(raw).hexdigest()[:12]})")

# --- 3. Hardware report (T4 GPU vs CPU fallback) ---
has_cuda = torch.cuda.is_available()
print(f"[hw] torch={torch.__version__} cuda={has_cuda}")
if has_cuda:
    print(f"[hw] gpu={torch.cuda.get_device_name(0)}")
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
    print(f"[data] compiling {len(human_shards)} real human shards -> {human_npz}")
    subprocess.run([sys.executable, str(WORK_CODE / "compile_dataset.py"), "--human-only", "--input", *human_shards, "--output", str(human_npz)], check=True)
    dataset_path = human_npz
    dataset_tier = "human_shards_compiled"
    provenance_tag = "[PROV] server_auth_human_no_holdout_ref"
elif generic_npz.exists():
    dataset_path = generic_npz
    dataset_tier = "generic_npz"
    provenance_tag = ""
elif generic_shards:
    print(f"[data] compiling {len(generic_shards)} shards -> {generic_npz}")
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
        f"No dataset found under {DATASETS_DIR}. Expected one of: "
        f"human_train.npz, human_shards/*.jsonl.gz, {DATASET_FILENAME}, shards/*.jsonl.gz, or scripted_proxy_v1.npz."
    )

# --- 5. Print explicit Drive path, selected tier, row/airborne/chained-hop counts, and provenance ---
ref_path = DATASETS_DIR / REFERENCE_FILENAME
print(f"[drive] folder_id={DRIVE_FOLDER_ID}")
print(f"[drive] root={DRIVE_ROOT}")
print(f"[drive] selected_tier={dataset_tier} dataset_file={dataset_path} ({dataset_path.stat().st_size} bytes)")
if dataset_path.suffix == ".npz":
    z = np.load(dataset_path, allow_pickle=False)
    n_rows = int(len(z["tick"]))
    n_eps = int(len(z["episode_starts"]))
    airborne_ticks = int(np.sum(~z["on_ground"]))
    jump_occ = z["jump_occurred"]
    dwell = z["ground_dwell_ms"]
    chained_hops = int(np.sum(jump_occ & np.isfinite(dwell) & (dwell <= 250.0)))
    meta = json.loads(str(z["metadata_json"].item())) if "metadata_json" in z else {}
    if not provenance_tag:
        if meta.get("human_only_filter") and not meta.get("synthetic", False):
            provenance_tag = "[PROV] server_auth_human_no_holdout_ref"
        elif meta.get("synthetic", False):
            provenance_tag = "[PROV] synthetic_smoke_no_human_ref"
        else:
            provenance_tag = "[PROV] scripted_proxy_v1_fallback"
    print(f"[data] rows={n_rows} episodes={n_eps} airborne_ticks={airborne_ticks} total_jumps={int(np.sum(jump_occ))} chained_hops={chained_hops} synthetic={meta.get('synthetic', False)}")
    print(f"[data] provenance={provenance_tag}")
else:
    print(f"[data] raw JSONL dataset: {dataset_path} provenance={provenance_tag}")

if ref_path.exists():
    print(f"[ref] reference_file={ref_path} ({ref_path.stat().st_size} bytes)")
else:
    print(f"[ref] {ref_path} not present -> [PROV] provisional_v0 (authenticity_dist stays blank until real human holdout is supplied)")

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
    raise RuntimeError(f"trainer.py exited with status {proc.returncode}")

# --- 7. Verify exported JSON + KRBOT1 binary and run f32 parity self-check (<= 5.6e-8) ---
weights_json = OUTPUT_DIR / "policy_weights.json"
weights_krbot = OUTPUT_DIR / "policy_weights.krbot"
metrics_csv = OUTPUT_DIR / "metrics.csv"
assert weights_json.exists(), f"Missing {weights_json}"
assert weights_krbot.exists(), f"Missing {weights_krbot}"

wdata = json.loads(weights_json.read_text(encoding="utf-8"))
krbot_raw = weights_krbot.read_bytes()
if POLICY_ARCH == "krbot2":
    assert wdata["schema"] == "krunkbots-mlp-v2"
    assert wdata["obs_dim"] == 72 and wdata["act_dim"] == 14
    param_count = sum(len(r) for r in wdata["mode_embed"]) + sum(len(l["bias"]) + sum(len(r) for r in l["weight"]) for l in wdata["layers"])
    assert param_count == 18814, f"Expected 18814 params, got {param_count}"
    assert krbot_raw[:8] == b"KRBOT2\x00\x00" and len(krbot_raw) == 75292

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
    assert json_vs_bin_max_err <= 5.6e-8, f"JSON vs KRBOT2 binary mismatch: {json_vs_bin_max_err}"
    print(f"[verify] KRBOT2 OK: json={weights_json.stat().st_size} B | krbot={len(krbot_raw)} B | params={param_count} | json_vs_bin_max_err={json_vs_bin_max_err:.3e} | tier={wdata.get('dataset_tier')} | fixture_only={wdata['fixture_only_not_trained']}")
else:
    assert wdata["schema"] == "krunkbots-mlp-v1"
    assert wdata["obs_dim"] == 48 and wdata["act_dim"] == 14
    param_count = sum(len(l["bias"]) + sum(len(r) for r in l["weight"]) for l in wdata["layers"])
    assert param_count == 15438, f"Expected 15438 params, got {param_count}"
    assert krbot_raw[:8] == b"KRBOT1\x00\x00" and len(krbot_raw) == 61776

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
    assert json_vs_bin_max_err <= 5.6e-8, f"JSON vs KRBOT1 binary mismatch: {json_vs_bin_max_err}"
    print(f"[verify] policy_weights.json={weights_json.stat().st_size} B | policy_weights.krbot={len(krbot_raw)} B")
    print(f"[verify] schema={wdata['schema']} params={param_count} tier={wdata.get('dataset_tier')} fixture_only_not_trained={wdata['fixture_only_not_trained']}")
    print(f"[verify] parity json_vs_krbot_max_err={json_vs_bin_max_err:.3e} torch_mean_err={torch_mean_err:.3e} torch_max_err={torch_max_err:.3e}")
print("--- metrics.csv tail ---")
lines = metrics_csv.read_text(encoding="utf-8").splitlines()
for line in (lines[:1] + lines[1:][-10:]):
    print(line)
