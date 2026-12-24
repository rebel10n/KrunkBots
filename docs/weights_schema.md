# KrunkBots policy weights JSON schema (KRBOT1 / `krunkbots-mlp-v1`)

Date: 2026-12-24
Reference loader: `/home/dev/src/KrunkRust/engine/kr-bots/src/policy.rs` and `json.rs`
Canonical architecture: `48 -> 128 (relu) -> 64 (relu) -> 14 (identity)`
Parameter count: `48*128 + 128 + 128*64 + 64 + 64*14 + 14 = 15,438`

There is one canonical policy format across Python training and the Rust crate graph (`engine/kr-bots` and `engine/kr-server/src/bot_nn.rs`). The exporter in `python/trainer.py` writes the exact `krunkbots-mlp-v1` JSON accepted by `kr_bots::PolicyNet::from_json_str`.

## Top-level structure

```json
{
  "schema": "krunkbots-mlp-v1",
  "fixture_only_not_trained": false,
  "obs_dim": 48,
  "act_dim": 14,
  "features": ["self_pos_x", "... (48 exact strings matching kr_bots::features::FEATURE_NAMES)"],
  "layers": [
    {
      "in_dim": 48,
      "out_dim": 128,
      "activation": "relu",
      "weight": [[0.0, "... (48 floats)"], "... (128 rows)"],
      "bias": [0.0, "... (128 floats)"]
    },
    {
      "in_dim": 128,
      "out_dim": 64,
      "activation": "relu",
      "weight": [[0.0, "... (128 floats)"], "... (64 rows)"],
      "bias": [0.0, "... (64 floats)"]
    },
    {
      "in_dim": 64,
      "out_dim": 14,
      "activation": "identity",
      "weight": [[0.0, "... (64 floats)"], "... (14 rows)"],
      "bias": [0.0, "... (14 floats)"]
    }
  ]
}
```

## Field invariants

1. `schema`: `"krunkbots-mlp-v1"`.
2. `fixture_only_not_trained`: `true` for synthetic/smoke/untrained fixtures, `false` only for policies trained on real human telemetry.
3. `obs_dim`: `48`.
4. `act_dim`: `14`.
5. `features`: exact 48-element array matching `kr_bots::features::FEATURE_NAMES` in index order `0..48`. `PolicyNet::from_json_str` rejects any name or ordering mismatch.
6. `layers`: 3 dense layers with shapes `48 -> 128`, `128 -> 64`, `64 -> 14`, activations `"relu"`, `"relu"`, `"identity"`.
7. `weight`: row-major 2D array `[out_dim][in_dim]` serialized at full IEEE 754 `float32` precision (no decimal truncation) so Rust `f64 as f32` parsing reproduces the exact `float32` bit pattern and keeps forward-pass parity within `<= 5.6e-8` max absolute error.
8. `bias`: 1D array of length `out_dim`, full IEEE 754 `float32` precision.
9. All numbers must be finite RFC-8259 JSON numbers (no `NaN`, `Infinity`, or `-Infinity`).
10. The PPO critic head (`value_head`) and exploration `log_std` are stored only in `.pt` checkpoints, never in `policy_weights.json`.
11. Normalization uses the fixed constants in `kr_bots::features::build_feature_vector` (no external mean/std arrays).

## Parity requirement

Python float32 forward pass and `kr_bots::PolicyNet::forward(&obs)` must agree within `5.6e-8` maximum absolute error across all 14 outputs on identical normalized `f32` observation vectors.

## Companion binary format (`policy_weights.krbot`)

`python/trainer.py` also writes `policy_weights.krbot` (exact `61,776` bytes) in `kr-server::bot_nn` `KRBOT1` binary layout so `/home/dev/src/krunkbots/harness/` accepts it directly via `--weights <path.krbot>`:
- `[0..8]`: ASCII magic `b"KRBOT1\0\0"`
- `[8..24]`: four little-endian `u32` dimensions `[48, 128, 64, 14]`
- `[24..61776]`: `15,438` contiguous little-endian `f32` scalars in exact order `[w1, b1, w2, b2, w3, b3]` (row-major `[out_dim][in_dim]`).
