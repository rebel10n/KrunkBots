#ifndef KR_BOT_CORE_H
#define KR_BOT_CORE_H

/*
 * Stable C11 ABI for the shared Rust bot core (kr-bot-core / kr-bot-ffi).
 *
 * Compiles cleanly as pure C11:
 *   cc -std=c11 -Wall -Wextra -Werror -fsyntax-only kr_bot_core.h
 *
 * Build outputs from Rust crate `kr-bot-ffi`:
 *   - staticlib: libkr_bot_ffi.a
 *   - cdylib:    libkr_bot_ffi.so (Linux) / libkr_bot_ffi.dylib (macOS) / kr_bot_ffi.dll (Windows)
 *
 * Thread-safety rules:
 *   - `kr_bot_policy_t` is immutable after creation and safe to share across
 *     threads for concurrent inference. Destroy once when no thread uses it.
 *   - `kr_bot_humanizer_t` holds mutable per-bot RNG and reaction timer state.
 *     Use one instance per bot or protect externally with a mutex.
 *   - `kr_bot_build_features`, `kr_bot_decode_action`, and `*_default` are
 *     pure functions with no shared mutable state.
 *
 * Ownership rules:
 *   - Functions returning a pointer via `out_*` transfer ownership to the
 *     caller; release with the matching `kr_bot_*_free` function.
 *   - On any non-zero error return, `out_*` is set to NULL (when non-NULL).
 *   - Borrowed input pointers are valid only for the duration of the call.
 *   - Error strings written into `err_buf` are always NUL-terminated when
 *     `err_buf != NULL && err_buf_len > 0`.
 *
 * Panic safety:
 *   - Every exported function must wrap Rust execution in
 *     `std::panic::catch_unwind` and return `KR_BOT_ERR_PANIC` instead of
 *     unwinding across the C ABI boundary.
 *
 * Floating-point parity:
 *   - `kr_bot_policy_forward_v1`, `kr_bot_policy_forward_v1_scalar`, and
 *     `kr_bot_policy_forward_v1_batch` preserve exact left-to-right IEEE-754
 *     f32 `acc = acc + w * x` summation (non-FMA) for 0.000e+00 error parity
 *     across scalar, batch8, C11, and Rust backends.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI and canonical model constants */
#define KR_BOT_CORE_ABI_VERSION 1u

#define KR_BOT_OBS_DIM 48u
#define KR_BOT_HIDDEN1 128u
#define KR_BOT_HIDDEN2 64u
#define KR_BOT_ACT_DIM 14u
#define KR_BOT_PARAM_COUNT 15438u
#define KR_BOT_V1_HEADER_BYTES 24u
#define KR_BOT_V1_FILE_BYTES 61776u

#define KR_BOT_MODE_OBS_DIM 16u
#define KR_BOT_NUM_MODES 38u
#define KR_BOT_MODE_EMBED_DIM 8u
#define KR_BOT_V2_INPUT_DIM 72u
#define KR_BOT_V2_EMBED_PARAMS 304u
#define KR_BOT_V2_HEADER_BYTES 36u
#define KR_BOT_V2_PARAM_COUNT 18814u
#define KR_BOT_V2_FILE_BYTES 75292u

#define KR_BOT_MAX_ABS_WEIGHT 100.0f

/* Status / error codes returned by fallible ABI functions */
typedef enum kr_bot_status {
    KR_BOT_OK = 0,
    KR_BOT_ERR_NULL = -1,
    KR_BOT_ERR_INVALID_ARG = -2,
    KR_BOT_ERR_SIZE = -3,
    KR_BOT_ERR_MAGIC = -4,
    KR_BOT_ERR_ARCH_MISMATCH = -5,
    KR_BOT_ERR_BAD_FLOAT = -6,
    KR_BOT_ERR_IO = -7,
    KR_BOT_ERR_PARSE = -8,
    KR_BOT_ERR_UNSUPPORTED = -9,
    KR_BOT_ERR_OVERFLOW = -10,
    KR_BOT_ERR_PANIC = -11
} kr_bot_status_t;

/* Title identifier for per-title physics/mode profile defaults */
typedef enum kr_bot_title_id {
    KR_BOT_TITLE_KRUNK = 1,
    KR_BOT_TITLE_KRUNKER = 2
} kr_bot_title_id_t;

/* Loaded policy format kind */
typedef enum kr_bot_policy_kind {
    KR_BOT_POLICY_V1 = 1,
    KR_BOT_POLICY_V2 = 2
} kr_bot_policy_kind_t;

/* Capability flags for kr_bot_title_profile_t.flags */
#define KR_BOT_CAP_BHOP (1u << 0)
#define KR_BOT_CAP_SLIDEHOP (1u << 1)
#define KR_BOT_CAP_AIR_STRAFE (1u << 2)
#define KR_BOT_CAP_HEADSHOT_BIAS (1u << 3)
#define KR_BOT_CAP_JUMP_PEEK (1u << 4)

/* Opaque handles */
typedef struct kr_bot_policy kr_bot_policy_t;
typedef struct kr_bot_humanizer kr_bot_humanizer_t;

/* Metadata describing a loaded policy handle */
typedef struct kr_bot_policy_info {
    int32_t kind;            /* kr_bot_policy_kind_t */
    int32_t is_fixture;      /* 1 if marked fixture_only_not_trained, else 0 */
    uint32_t obs_dim;        /* 48 */
    uint32_t act_dim;        /* 14 */
    uint32_t hidden1;        /* 128 */
    uint32_t hidden2;        /* 64 */
    uint32_t mode_obs_dim;   /* 0 for V1, 16 for V2 */
    uint32_t param_count;    /* 15438 for V1, 18814 for V2 */
} kr_bot_policy_info_t;

/*
 * Per-title physics and combat profile constants.
 * Titles populate this struct (directly or via kr_bot_title_profile_default)
 * so the shared core remains independent of title-specific engines.
 */
typedef struct kr_bot_title_profile {
    int32_t title_id;              /* kr_bot_title_id_t */
    uint32_t flags;                /* KR_BOT_CAP_* bitmask */
    float move_speed;              /* base horizontal move speed (u/s) */
    float jump_velocity;           /* upward jump impulse (u/s) */
    float gravity;                 /* downward acceleration (u/s^2) */
    float air_accel;               /* air acceleration constant */
    float air_decel;               /* air deceleration constant */
    float climb_height;            /* step/climb height (u) */
    float slide_timer_max_s;       /* max crouch-slide duration (s) */
    float max_aim_yaw_rate;        /* tracking yaw rate cap (rad/s) */
    float max_aim_pitch_rate;      /* tracking pitch rate cap (rad/s) */
    float flick_yaw_mult;          /* flick yaw multiplier (e.g. 1.45) */
    float damage_react_yaw_mult;   /* behind-damage turn multiplier (e.g. 2.2) */
    float damage_memory_s;         /* threat direction memory duration (s) */
    float low_hp_retreat_ratio;    /* retreat threshold (e.g. 0.35) */
    float low_ammo_reload_ratio;   /* safe out-of-LOS reload threshold (e.g. 0.25) */
    uint32_t weapon_count;         /* number of weapons in title table */
    uint32_t mode_count;           /* number of game modes in title table */
} kr_bot_title_profile_t;

/*
 * Raw per-tick bot observation matching kr_bots::features::BotFeatures.
 * Booleans are represented as int32_t (0 = false, non-zero = true) for strict
 * C11/Rust ABI safety.
 */
typedef struct kr_bot_features {
    float self_pos[3];
    float self_vel[3];
    float self_speed;
    int32_t on_ground;
    int32_t crouching;
    float slide_timer;
    int32_t can_slide;
    float ammo_ratio;
    float hp_ratio;
    int32_t reload_active;
    float yaw;
    float pitch;
    int32_t has_enemy;
    float enemy_rel_pos[3];
    float enemy_rel_vel[3];
    float enemy_dist;
    int32_t enemy_los;
    float enemy_yaw_err;
    float enemy_pitch_err;
    float enemy_hp_ratio;
    float rays_8[8];
    float weapon_class;
    float weapon_range;
    float bhop_chain;
    float arc_clearance;
    float threat_yaw_err;
    float goal_dist;
    float goal_yaw_err;
    float next_turn_angle;
    float stuck_ratio;
    float behavior_code;
    float air_time;
    float strafe_phase;
} kr_bot_features_t;

/* Decoded raw policy output matching kr_bots::policy::DecodedAction */
typedef struct kr_bot_decoded_action {
    float move_z;
    float move_x;
    int32_t jump;
    int32_t crouch;
    int32_t fire;
    float aim_dyaw;
    float aim_dpitch;
    int32_t reload;
    float strafe_bias;
    float raw[KR_BOT_ACT_DIM];
} kr_bot_decoded_action_t;

/* Real game state constraints enforced unconditionally by the humanizer */
typedef struct kr_bot_action_ctx {
    int32_t alive;
    int32_t on_ground;
    int32_t did_jump;
    int32_t can_slide;
    float vel_y;
    int32_t has_los;
    float ammo_ratio;
    float horiz_speed;
} kr_bot_action_ctx_t;

/* Human-likeness layer config matching kr_bots::humanize::HumanizerConfig */
typedef struct kr_bot_humanizer_cfg {
    float skip_bhop_prob;
    float jump_delay_min_s;
    float jump_delay_max_s;
    float forget_slide_prob;
    float hesitation_prob;
    float aim_yaw_jitter;
    float aim_pitch_jitter;
    float corner_turn_lag;
    float strafe_speed_preserve_min;
} kr_bot_humanizer_cfg_t;

/*
 * Shifted log-normal target-acquisition reaction latency config (AC-02).
 * delay_s = clamp(base_s + exp(log_mu + log_sigma * Z), min_s, max_s)
 */
typedef struct kr_bot_reaction_cfg {
    int32_t enabled;
    float base_s;
    float log_mu;
    float log_sigma;
    float min_s;
    float max_s;
    float reacquire_grace_s;
} kr_bot_reaction_cfg_t;

/* Post-processed decision matching kr_bots::humanize::HumanizedDecision */
typedef struct kr_bot_decision {
    float move_z;
    float move_x;
    int32_t jump;
    int32_t crouch;
    int32_t fire;
    float aim_dyaw;
    float aim_dpitch;
    int32_t reload;
    float strafe_bias;
    int32_t hesitated;
} kr_bot_decision_t;

/* Compile-time layout sanity checks */
_Static_assert(sizeof(kr_bot_features_t) == 48u * sizeof(float),
               "kr_bot_features_t must pack 48 4-byte scalars with no padding");
_Static_assert(sizeof(kr_bot_decoded_action_t) == (9u + KR_BOT_ACT_DIM) * sizeof(float),
               "kr_bot_decoded_action_t layout mismatch");
_Static_assert(sizeof(kr_bot_decision_t) == 10u * sizeof(float),
               "kr_bot_decision_t layout mismatch");
_Static_assert(KR_BOT_PARAM_COUNT == 15438u, "KRBOT1 param count mismatch");
_Static_assert(KR_BOT_V1_FILE_BYTES == 61776u, "KRBOT1 file byte size mismatch");
_Static_assert(KR_BOT_V2_PARAM_COUNT == 18814u, "KRBOT2 param count mismatch");
_Static_assert(KR_BOT_V2_FILE_BYTES == 75292u, "KRBOT2 file byte size mismatch");

/* --- ABI metadata and error formatting --- */

uint32_t kr_bot_abi_version(void);

/* Returns a static NUL-terminated ASCII description of `status`. */
const char *kr_bot_status_str(int32_t status);

/* --- Default initializers (pure, no allocation) --- */

void kr_bot_features_default(kr_bot_features_t *out);
void kr_bot_humanizer_cfg_default(kr_bot_humanizer_cfg_t *out);
void kr_bot_reaction_cfg_default(kr_bot_reaction_cfg_t *out);
int32_t kr_bot_title_profile_default(int32_t title_id, kr_bot_title_profile_t *out);

/* --- Policy lifecycle (immutable handle, thread-safe for concurrent reads) --- */

/* Auto-detects KRBOT1 or KRBOT2 magic header from binary bytes. */
int32_t kr_bot_policy_load_krbot_bytes(const uint8_t *bytes,
                                       size_t len,
                                       kr_bot_policy_t **out_policy,
                                       char *err_buf,
                                       size_t err_buf_len);

/* Bounded read and load of a KRBOT1 or KRBOT2 binary file from disk. */
int32_t kr_bot_policy_load_krbot_file(const char *path,
                                      kr_bot_policy_t **out_policy,
                                      char *err_buf,
                                      size_t err_buf_len);

/* Auto-detects krunkbots-mlp-v1 or v2 from a UTF-8 JSON buffer. */
int32_t kr_bot_policy_load_json_str(const char *json_utf8,
                                    size_t json_len,
                                    kr_bot_policy_t **out_policy,
                                    char *err_buf,
                                    size_t err_buf_len);

/* Bounded read and load of a krunkbots-mlp-v1 or v2 JSON file from disk. */
int32_t kr_bot_policy_load_json_file(const char *path,
                                     kr_bot_policy_t **out_policy,
                                     char *err_buf,
                                     size_t err_buf_len);

int32_t kr_bot_policy_info(const kr_bot_policy_t *policy, kr_bot_policy_info_t *out_info);

/* Safe to pass NULL. */
void kr_bot_policy_free(kr_bot_policy_t *policy);

/* --- Feature construction --- */

/* Writes normalized 48-element observation vector matching kr_bots::features. */
int32_t kr_bot_build_features(const kr_bot_features_t *raw, float out_obs[KR_BOT_OBS_DIM]);

/* --- Inference (zero heap alloc for canonical shapes, bit-exact non-FMA) --- */

/* Single-bot KRBOT1 forward pass (4-neuron unrolled, exact left-to-right f32). */
int32_t kr_bot_policy_forward_v1(const kr_bot_policy_t *policy,
                                 const float obs[KR_BOT_OBS_DIM],
                                 float out_act[KR_BOT_ACT_DIM]);

/* Reference unrolled-free scalar KRBOT1 forward pass (0.000e+00 baseline). */
int32_t kr_bot_policy_forward_v1_scalar(const kr_bot_policy_t *policy,
                                        const float obs[KR_BOT_OBS_DIM],
                                        float out_act[KR_BOT_ACT_DIM]);

/*
 * Batched KRBOT1 forward pass for `count` bots (AoS layout).
 * Uses 8-lane SoA vertical batching (AVX2 non-FMA when available, portable
 * fallback otherwise) with 0.000e+00 parity vs scalar.
 */
int32_t kr_bot_policy_forward_v1_batch(const kr_bot_policy_t *policy,
                                       const float *obs_batch,
                                       float *out_act_batch,
                                       size_t count);

/*
 * Mode-conditioned KRBOT2 forward pass (72 -> 128 -> 64 -> 14).
 * Out-of-range mode_id (>= 38) falls back to embedding row 0 and increments
 * the diagnostic counter read by kr_bot_unknown_mode_id_fallbacks().
 */
int32_t kr_bot_policy_forward_v2(const kr_bot_policy_t *policy,
                                 const float obs[KR_BOT_OBS_DIM],
                                 const float mode_ctx[KR_BOT_MODE_OBS_DIM],
                                 uint32_t mode_id,
                                 float out_act[KR_BOT_ACT_DIM]);

/* Convert raw logits into bounded finite controls (NaN/Inf safe). */
int32_t kr_bot_decode_action(const float raw[KR_BOT_ACT_DIM],
                             kr_bot_decoded_action_t *out_action);

/* --- Per-bot humanizer & reaction latency state (not Sync; one per bot) --- */

kr_bot_humanizer_t *kr_bot_humanizer_new(uint64_t seed);

/* Resets transient ground/landing/reaction timers on death/respawn without resetting RNG. */
void kr_bot_humanizer_reset_for_death(kr_bot_humanizer_t *state);

/* Safe to pass NULL. */
void kr_bot_humanizer_free(kr_bot_humanizer_t *state);

/*
 * Advance the AC-02 shifted log-normal target-acquisition reaction gate.
 * Pass `has_target_id = 0` when target identity is unknown.
 * Sets `*out_reacted` to 1 once reacted, 0 while waiting or without LOS.
 * `out_last_delay_s` may be NULL.
 */
int32_t kr_bot_reaction_update(kr_bot_humanizer_t *state,
                               const kr_bot_reaction_cfg_t *cfg,
                               int32_t has_los_target,
                               int32_t has_target_id,
                               uint32_t target_id,
                               float dt_s,
                               int32_t *out_reacted,
                               float *out_last_delay_s);

/* Apply human-likeness variance and unconditional safety clamps. */
int32_t kr_bot_apply_humanizer(kr_bot_humanizer_t *state,
                               const kr_bot_decoded_action_t *proposed,
                               const kr_bot_action_ctx_t *ctx,
                               const kr_bot_humanizer_cfg_t *cfg,
                               float dt_s,
                               kr_bot_decision_t *out_decision);

/*
 * Convenience single-call tick for KRBOT1 callers:
 * build_features -> forward_v1 -> decode_action -> reaction_update (if
 * `reaction_cfg != NULL`) -> apply_humanizer.
 * `out_raw_act` may be NULL.
 */
int32_t kr_bot_step_v1(const kr_bot_policy_t *policy,
                       kr_bot_humanizer_t *state,
                       const kr_bot_features_t *raw_features,
                       const kr_bot_action_ctx_t *ctx,
                       const kr_bot_humanizer_cfg_t *humanizer_cfg,
                       const kr_bot_reaction_cfg_t *reaction_cfg,
                       int32_t has_target_id,
                       uint32_t target_id,
                       float dt_s,
                       float *out_raw_act,
                       kr_bot_decision_t *out_decision);

/* --- Diagnostics --- */

uint64_t kr_bot_unknown_mode_id_fallbacks(void);
void kr_bot_reset_unknown_mode_id_fallbacks(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KR_BOT_CORE_H */
